//! Video decoding on the pipeline's four-chip device.
//!
//! One four-chip launch decodes each tile group. Across the 49 groups, submit the next
//! group before downloading and stitching its predecessor.

mod stitch;
pub(crate) mod tiling;

use stitch::{FrameCount, Stitch};

use super::flight::{self, Flight};
use crate::Error;
use crate::checkpoint::{borrow, download, host_to_hbm, overwrite, replace};
use crate::model::forward;
use crate::tensor::{Delta, Dtype, Staged, Tensor, alias, host};
use crate::work::block_on;
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::{
    HeadWidth, Patch as PixelChannels, Rows as TileRows,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{embeddings::Chips, video};
use furiosa_opt_kernels::ops::attention::{flash::Span, single};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use half::f16;
use std::array;
use std::sync::Arc;

/// Checked framework video input owning one fixed-profile latent payload.
pub(super) struct Input {
    latents: tiling::Latents,
    frames: FrameCount,
}

impl Input {
    /// Validate raw layout and payload before device work.
    pub(super) fn new(latents: &Tensor<host::Dram>) -> Result<Self, Error> {
        let invalid = || {
            Error::InvalidInput("video decoding requires float32 [1,24,37,48,84] latents".into())
        };
        if latents.dtype() != Dtype::F32 || latents.shape() != tiling::LATENT_SHAPE {
            return Err(invalid());
        }
        Ok(Self {
            latents: tiling::Latents::new(bytemuck::pod_collect_to_vec(latents.bytes()?))
                .map_err(|_| invalid())?,
            frames: FrameCount::try_from(tiling::OUTPUT_SHAPE[2])
                .expect("compiled video output frame count is valid"),
        })
    }

    pub(super) fn output_shape(&self) -> [usize; 5] {
        tiling::OUTPUT_SHAPE
    }
}

type DecoderState = [video::LayerState; video::DEPTH];

/// Internal component view; an exposed view additionally retains the complete pipeline owner.
pub(super) struct Decoder {
    model: video::Decoder<Chips, Dram>,
    context: Arc<video::Context>,
}

impl Decoder {
    /// Primes the four-chip video decoder entry and uploads tile rotation metadata on `device`.
    pub(super) fn new(
        model: video::Decoder<Chips, Dram>,
        device: &mut Device,
    ) -> Result<Self, Error> {
        Loadable::<(
            &mut Device,
            &&video::Decoder<Chips, &Dram>,
            (&video::Latent, &video::LayerContext<'_>, &mut DecoderState),
        )>::load(forward, device)
        .map_err(Error::device("video decoder"))?;
        let context = Arc::new(load_context(device)?);
        Ok(Self { model, context })
    }

    /// Decode every tile group through two reusable slots and stitch the checked frames. Each
    /// group is submitted before its predecessor is downloaded, so the device stays busy. Returns
    /// the frames' FP32 values as bytes.
    pub(super) async fn decode(&self, device: &mut Device, input: Input) -> Result<Vec<u8>, Error> {
        self.context
            .rotation
            .low
            .ready()
            .await
            .map_err(Error::device("video decoder"))?;
        self.context
            .rotation
            .high
            .ready()
            .await
            .map_err(Error::device("video decoder"))?;
        self.context
            .visible
            .ready()
            .await
            .map_err(Error::device("video decoder"))?;
        let workspace = Arc::new(Workspace::allocate(device, Arc::clone(&self.context))?);
        let mut stitch = Stitch::with_frames(input.frames)?;
        // Reuse one host pixel-group target for the complete decode.
        let mut host = HostBuffer::zero(
            Chips::SIZE * TileRows::SIZE * PixelChannels::SIZE * std::mem::size_of::<f32>(),
        );
        let mut previous = None;
        for index in 0..tiling::GROUPS {
            let group = tiling::GroupIndex::try_from(index)?;
            let slot = index % 2;
            {
                let source = input.latents.pack(group).into_buffer();
                let mut target = workspace.inputs[slot]
                    .alias(..)
                    .map_err(Error::device("video decoder"))?;
                block_on(
                    source
                        .to_hbm(&mut device.pdma)
                        .output(&mut target)
                        .into_future(),
                )
                .map_err(Error::device("video decoder"))?;
            }
            let flight = self.submit(device, Arc::clone(&workspace), slot).await?;
            if let Some((group, flight)) = previous.replace((group, flight)) {
                Self::absorb(device, group, flight, &mut host, &mut stitch).await?;
            }
        }
        let (group, flight) = previous.expect("the fixed profile contains groups");
        Self::absorb(device, group, flight, &mut host, &mut stitch).await?;
        Ok(stitch.finish()?)
    }

    /// Downloads the decoder's weights into host memory.
    pub(super) fn to_host(
        &self,
        device: &mut Device,
    ) -> Result<video::Decoder<Chips, Staged>, Error> {
        download::<video::Decoder>(&self.model, device)
    }

    pub(super) fn replace(
        &self,
        delta: &video::Decoder<Chips, Delta>,
        device: &mut Device,
    ) -> Result<Self, Error> {
        Ok(Self {
            model: replace::<video::Decoder>(&self.model, delta, device)?,
            context: Arc::clone(&self.context),
        })
    }

    pub(super) fn overwrite(
        &mut self,
        delta: &video::Decoder<Chips, Delta>,
        device: &mut Device,
    ) -> Result<(), Error> {
        overwrite::<video::Decoder>(&mut self.model, delta, device)
    }

    /// Size the actual queued workspace or a chip's part of the frames, whichever is larger.
    pub(super) fn workspace_bytes(&self, device: &mut Device) -> Result<usize, Error> {
        let workspace = super::memory::measure(device, |device| {
            Workspace::allocate(device, Arc::clone(&self.context))
        })?;
        let output = tiling::OUTPUT_SHAPE.into_iter().product::<usize>() * size_of::<f32>();
        Ok(workspace.max(output / Chips::SIZE))
    }

    async fn submit(
        &self,
        device: &mut Device,
        workspace: Arc<Workspace>,
        slot: usize,
    ) -> Result<Flight<Arc<Workspace>>, Error> {
        let input: video::Latent = alias(&workspace.inputs[slot], ..)?;
        input
            .ready()
            .await
            .map_err(Error::device("video decoder"))?;
        let mut flight = Flight::new(workspace, 1);
        let (pixels, accepted) = {
            let model = borrow::<video::Decoder>(&self.model);
            let work = flight.held_mut();
            let mut output: video::Pixels = alias(&work.pixels[slot], ..)?;
            let mut state: DecoderState = [video::LayerState::default(); video::DEPTH];
            let accepted = flight::submit_into(
                device,
                &model,
                forward,
                (&input, &work.context.layer(), &mut state),
                &mut output,
            )?;
            (output.into_buffer(), accepted)
        };
        flight.accepted(pixels, accepted);
        Ok(flight)
    }

    async fn absorb(
        device: &mut Device,
        group: tiling::GroupIndex,
        flight: Flight<Arc<Workspace>>,
        host: &mut HostBuffer,
        stitch: &mut Stitch,
    ) -> Result<(), Error> {
        let [pixels]: [HbmBuffer; 1] = flight.finish().await?.try_into().map_err(|_| {
            Error::Internal("H3 video decoder returned an invalid output count".into())
        })?;
        let source = video::Pixels::<Chips>::try_from(pixels)
            .map_err(Error::device("video decoder"))?
            .into_buffer();
        // Retain the device pixel allocation until DMA completes. This synchronous
        // boundary cannot be cancelled between submission and completion.
        block_on(
            source
                .to_host(&mut device.pdma)
                .output(&mut *host)
                .into_future(),
        )
        .map_err(Error::device("video decoder"))?;
        let values = bytemuck::try_cast_slice::<u8, f32>(host)
            .map_err(|error| Error::Internal(format!("pinned H3 video pixels: {error:?}")))?;
        stitch.accept(group, values)
    }
}

struct Workspace {
    inputs: [HbmBuffer; 2],
    context: Arc<video::Context>,
    pixels: [HbmBuffer; 2],
}

impl Workspace {
    fn allocate(device: &mut Device, context: Arc<video::Context>) -> Result<Self, Error> {
        let input = || {
            video::Latent::<Chips>::alloc(device)
                .map(HbmTensor::into_buffer)
                .map_err(Error::device("video decoder"))
        };
        let pixels = || {
            video::Pixels::<Chips>::alloc(device)
                .map(HbmTensor::into_buffer)
                .map_err(Error::device("video decoder"))
        };
        Ok(Self {
            inputs: [input()?, input()?],
            context,
            pixels: [pixels()?, pixels()?],
        })
    }
}

/// The rotary base every checked video decoder declares.
const ROPE_THETA: f64 = 100.0;

/// Rotated pairs of each position axis.
const FREQUENCIES: usize = 8;

/// Latent frames, rows and columns of one tile.
const TIME: usize = video::TOKENS / (HEIGHT * WIDTH);
const HEIGHT: usize = 16;
const WIDTH: usize = 16;

/// Inverse frequencies `1 / ROPE_THETA^(j / 8)`, the power rounding to FP32 before the reciprocal.
fn inverse_frequencies() -> [f32; FREQUENCIES] {
    array::from_fn(|j| 1.0 / ROPE_THETA.powf(j as f64 / FREQUENCIES as f64) as f32)
}

fn load_context(device: &mut Device) -> Result<video::Context, Error> {
    const {
        assert!(TileRows::SIZE == Span::SIZE && TileRows::SIZE == 2048);
    }
    let axis = |size: usize| -> Vec<f16> {
        (0..size)
            .map(|index| {
                let center = f16::from_f32(index as f32 + 0.5);
                let fraction = f16::from_f32(center.to_f32() / size as f32);
                let doubled = f16::from_f32(2.0 * fraction.to_f32());
                f16::from_f32(doubled.to_f32() - 1.0)
            })
            .collect()
    };
    let (time, height, width) = (axis(TIME), axis(HEIGHT), axis(WIDTH));
    let inverse = inverse_frequencies();
    let head = video::HeadWidth::SIZE;
    let half = head / 2;
    let mut low = vec![bf16::from_f32(0.0); TileRows::SIZE * head];
    let mut high = vec![bf16::from_f32(0.0); TileRows::SIZE * head];
    for row in 0..TileRows::SIZE {
        low[row * head..][..half].fill(bf16::from_f32(1.0));
        high[row * head + half..][..half].fill(bf16::from_f32(1.0));
        if row >= video::LIVE {
            continue;
        }
        let ids = if row < video::TOKENS {
            [
                time[row / (HEIGHT * WIDTH)],
                height[row / WIDTH % HEIGHT],
                width[row % WIDTH],
            ]
        } else {
            [f16::from_f32(0.0); 3]
        };
        for (axis, id) in ids.iter().enumerate() {
            let scaled = f16::from_f32(id.to_f32() * core::f32::consts::TAU).to_f32();
            for (j, inverse) in inverse.iter().enumerate() {
                let angle = scaled * inverse;
                let pair = axis * FREQUENCIES + j;
                let (cos, sin) = (angle.cos(), angle.sin());
                low[row * head + pair] = bf16::from_f32(cos);
                low[row * head + half + pair] = bf16::from_f32(sin);
                high[row * head + pair] = bf16::from_f32(-sin);
                high[row * head + half + pair] = bf16::from_f32(cos);
            }
        }
    }
    let low = HostTensor::<bf16, m![{ Chips }, { m![TileRows, HeadWidth] }]>::from_vec(
        low.repeat(Chips::SIZE),
    );
    let high = HostTensor::<bf16, m![{ Chips }, { m![TileRows, HeadWidth] }]>::from_vec(
        high.repeat(Chips::SIZE),
    );
    let visible: Vec<bf16> = (0..Span::SIZE)
        .map(|row| bf16::from_f32(if row < video::LIVE { 1.0 } else { 0.0 }))
        .collect();
    let visible =
        HostTensor::<bf16, m![{ Chips }, { m![Span] }]>::from_vec(visible.repeat(Chips::SIZE));
    let low = host_to_hbm::<bf16, Chips, m![TileRows, HeadWidth]>(&low, device, "rotation.low")?;
    let high = host_to_hbm::<bf16, Chips, m![TileRows, HeadWidth]>(&high, device, "rotation.high")?;
    let visible = host_to_hbm::<bf16, Chips, m![Span]>(&visible, device, "visible")?;
    Ok(video::Context {
        rotation: single::Rotation { low, high },
        visible,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_video_decode_input_before_device_work() {
        let latents = |shape: [usize; 5], dtype: Dtype| {
            let bytes = vec![0; shape.into_iter().product::<usize>() * dtype.size()];
            Tensor::<host::Storage>::from_bytes(bytes, shape.to_vec(), dtype)
                .and_then(|latents| latents.to_host())
                .unwrap()
        };
        let valid = latents(tiling::LATENT_SHAPE, Dtype::F32);
        let input = Input::new(&valid).unwrap();
        assert_eq!(input.output_shape(), [1, 3, 124, 768, 1344]);
        let transposed = latents([1, 24, 37, 84, 48], Dtype::F32);
        let narrow = latents(tiling::LATENT_SHAPE, Dtype::Bf16);
        for bad in [&transposed, &narrow] {
            let error = Input::new(bad).err().unwrap();
            assert!(matches!(error, Error::InvalidInput(_)));
            assert_eq!(
                error.to_string(),
                "video decoding requires float32 [1,24,37,48,84] latents"
            );
        }
    }

    /// Rounding the power and then its reciprocal gives these FP32 bits.
    #[test]
    fn derives_the_reference_frequencies() {
        let bits = [
            0x3f80_0000,
            0x3f0f_f59a,
            0x3ea1_e89b,
            0x3e36_1887,
            0x3dcc_cccd,
            0x3d66_55c2,
            0x3d01_86e3,
            0x3c91_ad39,
        ];
        assert_eq!(inverse_frequencies().map(f32::to_bits), bits);
    }
}
