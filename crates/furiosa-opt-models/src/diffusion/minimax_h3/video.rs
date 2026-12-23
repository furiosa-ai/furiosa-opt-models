//! Video decoding on the pipeline's shared four-chip device context.
//!
//! One four-chip launch decodes each tile group. Across the 49 groups, submit the next
//! group before downloading and stitching its predecessor.

mod stitch;

use stitch::{FrameCount, Stitch};

use super::{flight::Flight, weights::Component};
use crate::checkpoint::host_to_hbm;
use crate::residency::{SharedDevice, block_on};
use crate::tensor::alias;
use crate::{Hbm, entry};
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::{
    HeadWidth, Patch as PixelChannels, Rows as TileRows,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{embeddings::Chips, video};
use furiosa_opt_kernels::ops::attention::{flash::Span, single};
use furiosa_opt_std::prelude::*;
use half::f16;
use std::{io, sync::Arc};

/// Checked framework video options owning one fixed-profile latent payload.
pub(super) struct Input {
    latents: video::tiling::Latents,
    frames: FrameCount,
}

impl Input {
    /// Validate raw layout, payload and options before admission or device work.
    pub(super) fn new(
        shape: &[usize],
        values: Vec<f32>,
        frame_num: Option<usize>,
        process_image: bool,
    ) -> io::Result<Self> {
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "decode_base requires float32 [1,24,37,48,84], frame_num in 1..=124 and process_image=False",
            )
        };
        if shape != video::tiling::LATENT_SHAPE || process_image {
            return Err(invalid());
        }
        Ok(Self {
            latents: video::tiling::Latents::new(values).map_err(|_| invalid())?,
            frames: FrameCount::try_from(frame_num.unwrap_or(video::tiling::OUTPUT_SHAPE[2]))
                .map_err(|_| invalid())?,
        })
    }

    /// The returned channel-first shape with the checked tail-frame count.
    pub(super) fn output_shape(&self) -> [usize; 5] {
        let mut shape = video::tiling::OUTPUT_SHAPE;
        shape[2] = self.frames.get();
        shape
    }
}

type DecoderState = [video::LayerState; video::DEPTH];

/// Internal component view; an exposed view additionally retains the complete pipeline owner.
pub(super) struct Decoder {
    owner: Component<video::Decoder>,
    context: Arc<video::Context>,
    device: SharedDevice,
}

impl Decoder {
    /// Load the decoder entry, including its persistent scratch, and the tile metadata
    /// before sizing the encoder's memory grant.
    /// The pipeline has already placed these weights on the shared device context.
    pub(super) async fn from_resident(
        owner: Component<video::Decoder>,
        device: SharedDevice,
    ) -> io::Result<Self> {
        device.admit(owner.resident())?.landed().await?;
        let context = device.with_device(|device| {
            Loadable::<(
                &mut Device,
                &&video::Decoder<Chips, &Hbm>,
                (&video::Latent, &video::LayerContext<'_>, &mut DecoderState),
            )>::load(entry::four, device)
            .map_err(io::Error::other)?;
            load_context(device).map(Arc::new)
        })?;
        Ok(Self {
            owner,
            context,
            device,
        })
    }

    /// Allocate the two-slot workspace and upload the checked first group. Later
    /// groups are packed and uploaded as the decoding stream consumes their predecessors.
    pub(super) async fn prepare(&self, input: Input) -> io::Result<Prepared> {
        self.context
            .rotation
            .low
            .ready()
            .await
            .map_err(io::Error::other)?;
        self.context
            .rotation
            .high
            .ready()
            .await
            .map_err(io::Error::other)?;
        self.context
            .visible
            .ready()
            .await
            .map_err(io::Error::other)?;
        let workspace = Arc::new(
            self.device
                .with_device(|device| Workspace::allocate(device, Arc::clone(&self.context)))?,
        );
        let stitch = Stitch::with_frames(input.frames)?;
        // Reuse one host pixel-group target for the complete decode. A failed
        // read ends this request, so its target is dropped before any later request can reuse it.
        let host = HostBuffer::zero(
            Chips::SIZE * TileRows::SIZE * PixelChannels::SIZE * std::mem::size_of::<f32>(),
        );
        let first = video::tiling::GroupIndex::try_from(0)?;
        self.upload(input.latents.pack(first)?, &workspace.inputs[0])?;
        Ok(Prepared {
            input,
            workspace,
            stitch,
            host,
        })
    }

    /// Submit the prepared first group. Remaining groups are explicitly prepared and submitted
    /// as the host consumes the stream; the two reusable slots cannot hold final video frames.
    pub(super) async fn decode(&self, prepared: Prepared) -> io::Result<Decoding> {
        let first = video::tiling::GroupIndex::try_from(0)?;
        let flight = self.submit(Arc::clone(&prepared.workspace), 0).await?;
        Ok(Decoding {
            previous: Some((first, flight)),
            prepared,
        })
    }

    fn upload(&self, packed: video::tiling::Packed, target: &HbmBuffer) -> io::Result<()> {
        let source = packed.into_buffer();
        let mut target = target.alias(..).map_err(io::Error::other)?;
        self.device.with_device(|device| {
            block_on(
                source
                    .to_hbm(&mut device.pdma)
                    .output(&mut target)
                    .into_future(),
            )
            .map_err(io::Error::other)
        })
    }

    async fn absorb(
        &self,
        group: video::tiling::GroupIndex,
        flight: Flight<Arc<Workspace>>,
        host: &mut HostBuffer,
        stitch: &mut Stitch,
    ) -> io::Result<()> {
        let [pixels]: [HbmBuffer; 1] =
            flight.finish().await?.try_into().map_err(|_| {
                io::Error::other("H3 video decoder returned an invalid output count")
            })?;
        let source = video::Pixels::<Chips>::try_from(pixels)
            .map_err(io::Error::other)?
            .into_buffer();
        self.device.with_device(|device| {
            // Retain the device pixel allocation until DMA completes. This synchronous
            // boundary cannot be cancelled between submission and completion. The next copy
            // starts only after this group's scoped unpacking and blending have finished.
            block_on(
                source
                    .to_host(&mut device.pdma)
                    .output(&mut *host)
                    .into_future(),
            )
            .map_err(io::Error::other)
        })?;
        let values = bytemuck::try_cast_slice::<u8, f32>(host)
            .map_err(|error| io::Error::other(format!("pinned H3 video pixels: {error:?}")))?;
        stitch.accept(group, values)
    }

    /// Size the actual queued workspace with both input slots and both pixel groups held.
    /// Those are the buffers that can coexist during decode's download/prefetch overlap.
    pub(super) fn workspace_bytes(&self) -> io::Result<usize> {
        self.device.with_device(|device| {
            super::memory::measure(device, |device| {
                Workspace::allocate(device, Arc::clone(&self.context))
            })
        })
    }

    async fn submit(
        &self,
        workspace: Arc<Workspace>,
        slot: usize,
    ) -> io::Result<Flight<Arc<Workspace>>> {
        let input: video::Latent = alias(&workspace.inputs[slot], ..)?;
        input.ready().await.map_err(io::Error::other)?;
        let ready = self.device.admit(self.owner.resident())?.landed().await?;
        let mut flight = Flight::new(workspace, 1);
        self.device.launch(ready, |launches, model| {
            let work = flight.held_mut();
            let mut output: video::Pixels = alias(&work.pixels[slot], ..)?;
            let mut state: DecoderState = [video::LayerState::default(); video::DEPTH];
            let accepted = launches.submit_into(
                model,
                entry::four,
                (&input, &work.context.layer(), &mut state),
                &mut output,
            )?;
            flight.accepted(output.into_buffer(), accepted);
            Ok(())
        })?;
        Ok(flight)
    }
}

/// Checked host latents, the original workspace and the uploaded first group's operands.
pub(super) struct Prepared {
    input: Input,
    workspace: Arc<Workspace>,
    stitch: Stitch,
    host: HostBuffer,
}

/// A two-slot decoding stream, not a tensor of final frames. Drain accepted readers before
/// releasing workspace storage, including a conversion failure after submitting a successor.
pub(super) struct Decoding {
    previous: Option<(video::tiling::GroupIndex, Flight<Arc<Workspace>>)>,
    prepared: Prepared,
}

impl Decoding {
    /// Wait for the currently submitted group without advancing or consuming the stream.
    pub(super) async fn wait(&self) -> io::Result<()> {
        self.previous
            .as_ref()
            .expect("submitted group")
            .1
            .wait()
            .await
    }

    pub(super) async fn to_host(mut self, decoder: &Decoder) -> io::Result<Vec<f32>> {
        for index in 1..video::tiling::GROUPS {
            let group = video::tiling::GroupIndex::try_from(index)?;
            let slot = index % 2;
            let work = &mut self.prepared;
            decoder.upload(
                work.input.latents.pack(group)?,
                &work.workspace.inputs[slot],
            )?;
            let flight = decoder.submit(Arc::clone(&work.workspace), slot).await?;
            let (prior_group, prior) = self.previous.take().expect("submitted predecessor");
            decoder
                .absorb(prior_group, prior, &mut work.host, &mut work.stitch)
                .await?;
            self.previous = Some((group, flight));
        }
        let (group, flight) = self
            .previous
            .take()
            .expect("the fixed profile contains groups");
        let work = &mut self.prepared;
        decoder
            .absorb(group, flight, &mut work.host, &mut work.stitch)
            .await?;
        self.prepared.stitch.finish()
    }
}

struct Workspace {
    inputs: [HbmBuffer; 2],
    context: Arc<video::Context>,
    pixels: [HbmBuffer; 2],
}

impl Workspace {
    fn allocate(device: &mut Device, context: Arc<video::Context>) -> io::Result<Self> {
        let input = || {
            video::Latent::<Chips>::alloc(device)
                .map(HbmTensor::into_buffer)
                .map_err(io::Error::other)
        };
        let pixels = || {
            video::Pixels::<Chips>::alloc(device)
                .map(HbmTensor::into_buffer)
                .map_err(io::Error::other)
        };
        Ok(Self {
            inputs: [input()?, input()?],
            context,
            pixels: [pixels()?, pixels()?],
        })
    }
}

const INVERSE: [u32; 8] = [
    0x3f80_0000,
    0x3f0f_f59a,
    0x3ea1_e89b,
    0x3e36_1887,
    0x3dcc_cccd,
    0x3d66_55c2,
    0x3d01_86e3,
    0x3c91_ad39,
];

fn load_context(device: &mut Device) -> io::Result<video::Context> {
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
    let (t, h, w) = (axis(7), axis(16), axis(16));
    let inverse = INVERSE.map(f32::from_bits);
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
            [t[row / 256], h[row / 16 % 16], w[row % 16]]
        } else {
            [f16::from_f32(0.0); 3]
        };
        for (axis, id) in ids.iter().enumerate() {
            let scaled = f16::from_f32(id.to_f32() * core::f32::consts::TAU).to_f32();
            for (j, inverse) in inverse.iter().enumerate() {
                let angle = scaled * inverse;
                let pair = axis * 8 + j;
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
    let low = host_to_hbm::<bf16, Chips, m![TileRows, HeadWidth]>(&low, device, "rotation.low")
        .map_err(io::Error::other)?;
    let high = host_to_hbm::<bf16, Chips, m![TileRows, HeadWidth]>(&high, device, "rotation.high")
        .map_err(io::Error::other)?;
    let visible = host_to_hbm::<bf16, Chips, m![Span]>(&visible, device, "visible")
        .map_err(io::Error::other)?;
    Ok(video::Context {
        rotation: single::Rotation { low, high },
        visible,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_video_decode_options_before_device_work() {
        let shape = video::tiling::LATENT_SHAPE;
        let values = vec![0.0; shape.into_iter().product()];
        for frames in [None, Some(1), Some(124)] {
            let input = Input::new(&shape, values.clone(), frames, false).unwrap();
            assert_eq!(
                input.output_shape(),
                [1, 3, frames.unwrap_or(124), 768, 1344]
            );
        }
        for (shape, values, frames, process_image) in [
            (&[1, 24, 37, 84, 48][..], &values[..], None, false),
            (&shape, &values[..values.len() - 1], None, false),
            (&shape, &values[..], Some(0), false),
            (&shape, &values[..], Some(125), false),
            (&shape, &values[..], None, true),
        ] {
            let error = Input::new(shape, values.to_vec(), frames, process_image)
                .err()
                .unwrap();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(
                error.to_string(),
                "decode_base requires float32 [1,24,37,48,84], frame_num in 1..=124 and process_image=False"
            );
        }
    }
}
