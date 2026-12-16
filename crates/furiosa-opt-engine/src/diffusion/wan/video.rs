//! Run the Wan causal decoder on the sampler's placement and download RGB frames in order.

use crate::forward_four;
use furiosa_opt_models::models::diffusion::wan::{
    Chips,
    sampling::Latent,
    video::{
        Cache, Channels, Decoder, EarlyFrame, Frame, FrameOffsets, Geometry, HEIGHT, Initialize,
        Input, JoinPatches, LocalPatches, MiddleFrame, OutputBand, RGB_CHANNELS, ResidualStage,
        RgbFrame, Rgbx, Stages, State, UnpackFrame, WIDTH, Work,
    },
};
use furiosa_opt_std::{Error, prelude::*};
use std::io;

/// Decode 3 or 21 packed latent frames into clamped BF16 RGB in `[frames, 480, 832, 3]` order.
/// The first latent produces one frame and each later latent produces four.
pub(super) async fn decode<const F: usize>(
    device: &mut Device,
    decoder: &Decoder,
    latent: &Latent<LocalPatches<F>>,
) -> io::Result<Vec<bf16>> {
    let offsets = FrameOffsets::<F>::upload(device).await?;
    let patches = device
        .launch(forward_four, (&JoinPatches, (), &mut (), latent))
        .await
        .map_err(io::Error::other)?;
    let mut frame = Input::alloc(device).map_err(io::Error::other)?;
    let stages = decoder.stages();
    // History belongs to this call. A failed or cancelled decode cannot resume a
    // partially advanced cache, and the runtime retains all accepted launch operands.
    let mut cache = None;
    let mut rgb = Vec::with_capacity(F * HEIGHT * WIDTH * RGB_CHANNELS);
    for (index, offsets) in offsets.into_iter().enumerate() {
        device
            .launch(forward_four, (&UnpackFrame, &offsets, &mut frame, &patches))
            .await
            .map_err(io::Error::other)?;
        drop(offsets);
        let state = match &mut cache {
            Some(state) => state,
            None => cache.insert(State::alloc(device).map_err(io::Error::other)?),
        };
        let chunk = decode_chunk(device, &stages, state, &frame, index == 0)
            .await
            .map_err(io::Error::other)?;
        download(device, &chunk, &mut rgb).await?;
    }
    Ok(rgb)
}

async fn decode_chunk(
    device: &mut Device,
    stages: &Stages<'_>,
    cache: &mut State,
    input: &Input,
    first: bool,
) -> Result<Vec<RgbFrame>, Error> {
    if first {
        device
            .launch(forward_four, (&Initialize, (), &mut *cache, ()))
            .await?;
    }
    let hidden = early(device, stages, cache, input).await?;
    if first {
        // Both temporal upsamplers bypass the first chunk and keep zero history.
        let middle = middle(device, stages, cache, &hidden).await?;
        drop(hidden);
        return Ok(vec![late(device, stages, cache, &middle).await?]);
    }

    let (a, b) = device
        .launch(forward_four, (&stages.time0, (), &mut cache.time0, &hidden))
        .await?;
    drop(hidden);
    let mut frames = Vec::with_capacity(4);
    for input in [a, b] {
        let hidden = middle(device, stages, cache, &input).await?;
        drop(input);
        let (even, odd) = device
            .launch(forward_four, (&stages.time1, (), &mut cache.time1, &hidden))
            .await?;
        drop(hidden);
        frames.push(late(device, stages, cache, &even).await?);
        drop(even);
        frames.push(late(device, stages, cache, &odd).await?);
    }
    Ok(frames)
}

async fn early(
    device: &mut Device,
    stages: &Stages<'_>,
    cache: &mut State,
    input: &Input,
) -> Result<EarlyFrame, Error> {
    let hidden = device
        .launch(
            forward_four,
            (&stages.entry, &cache.entry, &mut cache.entry_work, input),
        )
        .await?;
    cache.entry.advance(&mut cache.entry_work);
    let hidden = run_residual(
        device,
        &stages.mid_first,
        hidden,
        &mut cache.mid_first,
        &mut cache.latent_work,
    )
    .await?;
    let hidden = device
        .launch(forward_four, (&stages.mid_attention, (), &mut (), &hidden))
        .await?;
    let hidden = run_residual(
        device,
        &stages.mid_second,
        hidden,
        &mut cache.mid_second,
        &mut cache.latent_work,
    )
    .await?;
    residuals(
        device,
        &stages.up0,
        hidden,
        &mut cache.up0,
        &mut cache.latent_work,
    )
    .await
}

async fn middle(
    device: &mut Device,
    stages: &Stages<'_>,
    cache: &mut State,
    input: &EarlyFrame,
) -> Result<MiddleFrame, Error> {
    let upsampled = device
        .launch(
            forward_four,
            (&stages.spatial0, (), cache.latent_work.first_mut(), input),
        )
        .await?;
    let hidden = device
        .launch(
            forward_four,
            (
                &stages.up1_bridge,
                &cache.up1_bridge,
                &mut cache.bridge_work,
                &upsampled,
            ),
        )
        .await?;
    cache.bridge_work.advance(&mut cache.up1_bridge);
    drop(upsampled);
    residuals(
        device,
        &stages.up1,
        hidden,
        &mut cache.up1,
        &mut cache.up1_work,
    )
    .await
}

async fn late(
    device: &mut Device,
    stages: &Stages<'_>,
    cache: &mut State,
    input: &MiddleFrame,
) -> Result<RgbFrame, Error> {
    let hidden = device
        .launch(
            forward_four,
            (&stages.spatial1, (), cache.up1_work.first_mut(), input),
        )
        .await?;
    let hidden = residuals(
        device,
        &stages.up2,
        hidden,
        &mut cache.up2,
        &mut cache.up2_work,
    )
    .await?;
    let upsampled = device
        .launch(
            forward_four,
            (&stages.spatial2, (), cache.up2_work.first_mut(), &hidden),
        )
        .await?;
    drop(hidden);
    let hidden = residuals(
        device,
        &stages.up3,
        upsampled,
        &mut cache.up3,
        &mut cache.output_work,
    )
    .await?;
    let rgb = device
        .launch(
            forward_four,
            (
                &stages.head,
                &cache.head,
                cache.output_work.first_mut(),
                &hidden,
            ),
        )
        .await?;
    cache.head.advance(cache.output_work.first_mut());
    Ok(rgb)
}

async fn residuals<R: Geometry, C: Channels, const N: usize>(
    device: &mut Device,
    stages: &[ResidualStage<'_, R, C>; N],
    mut input: Frame<R, C>,
    caches: &mut [Cache<R, C, C>; N],
    work: &mut Work<R, C, C>,
) -> Result<Frame<R, C>, Error> {
    for (stage, cache) in stages.iter().zip(caches) {
        input = run_residual(device, stage, input, cache, work).await?;
    }
    Ok(input)
}

async fn run_residual<R: Geometry, C: Channels>(
    device: &mut Device,
    stage: &ResidualStage<'_, R, C>,
    input: Frame<R, C>,
    cache: &mut Cache<R, C, C>,
    work: &mut Work<R, C, C>,
) -> Result<Frame<R, C>, Error> {
    let output = device
        .launch(forward_four, (stage, &*cache, &mut *work, &input))
        .await?;
    work.advance(cache);
    Ok(output)
}

/// Append each band's live RGB pixels, skipping the fourth lane and trailing rows.
async fn download(device: &mut Device, frames: &[RgbFrame], rgb: &mut Vec<bf16>) -> io::Result<()> {
    for frame in frames {
        let banded = frame
            .to_host::<m![{ Chips }, OutputBand, Rgbx]>(&mut device.pdma)
            .await
            .map_err(io::Error::other)?
            .into_vec();
        for band in banded.chunks_exact(OutputBand::SIZE * Rgbx::SIZE) {
            for pixel in band[..OutputBand::LIVE * Rgbx::SIZE].chunks_exact(Rgbx::SIZE) {
                rgb.extend_from_slice(&pixel[..RGB_CHANNELS]);
            }
        }
    }
    Ok(())
}
