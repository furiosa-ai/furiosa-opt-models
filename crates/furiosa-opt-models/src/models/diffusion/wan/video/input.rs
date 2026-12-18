//! Apply the checkpoint's scale to one packed latent frame on RNGD.

use super::super::Chips;
use super::geometry::{Latent, Pixels, Tile, pixels, tile_mut, zero_pixels};
use super::{C16, Config, Frame, LatentChannels};
use crate::Op;
use crate::load::{Context, Load, LoadError};
use crate::ops::pointwise::cast::convert;
use furiosa_opt_std::prelude::*;

#[derive(DeviceSend)]
pub(super) struct Denormalize {
    mean: Parameter,
    reciprocal_std: Parameter,
}

axes![ChannelGroups = 8];

/// FP32 latent pixels in the decoder's four horizontal bands.
pub type Input = Frame<Latent, LatentChannels, f32>;

type Parameter = HbmTensor<f32, Chips, m![LatentChannels]>;
type Registers = VrfTensor<f32, Chips, m![1 # 2], m![Tile], m![LatentChannels]>;

impl Denormalize {
    pub(super) fn load(cx: &mut Context<'_>, config: &Config) -> Result<Self, LoadError> {
        Ok(Self {
            mean: cx.field("latents_mean", "", |cx| {
                Load::load(
                    cx,
                    HostTensor::<f32, m![LatentChannels]>::from_vec(config.mean),
                )
            })?,
            reciprocal_std: cx.field("latents_std", "", |cx| {
                Load::load(
                    cx,
                    HostTensor::<f32, m![LatentChannels]>::from_vec(config.reciprocal_std),
                )
            })?,
        })
    }
}

impl Op<&Input> for Denormalize {
    type Output = Frame<Latent, C16>;

    fn forward(&self, device: &mut Device, input: &Input) -> Self::Output {
        let divisor = registers(device, &self.reciprocal_std);
        let mean = registers(device, &self.mean);
        let mut output = Frame::new();

        for block in 0..Latent::SIZE / Tile::SIZE {
            // Diffusers rounds the latent before division and rounds the quotient before adding
            // the mean. Keep the casts as distinct device operations.
            let input = pixels(device, input, block);
            let rounded: Pixels<LatentChannels> = convert(device, input);
            let divided: Pixels<LatentChannels> = device
                .main
                .begin(rounded.view())
                .fetch::<m![1], m![LatentChannels]>()
                .fetch_cast::<f32>()
                .collect::<m![LatentChannels / 8], m![LatentChannels % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![LatentChannels / 4], m![LatentChannels % 4]>()
                .vector_fp_div(&divisor)
                .vector_widen_concat::<m![LatentChannels / 8], m![LatentChannels % 8]>()
                .vector_final()
                .cast::<bf16, m![LatentChannels % 8 # 16]>()
                .commit_trim::<m![LatentChannels % 8]>()
                .commit();
            let scaled: Pixels<LatentChannels> = device
                .main
                .begin(divided.view())
                .fetch::<m![1], m![LatentChannels]>()
                .fetch_cast::<f32>()
                .collect::<m![LatentChannels / 8], m![LatentChannels % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![LatentChannels / 4], m![LatentChannels % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &mean)
                .vector_widen_concat::<m![LatentChannels / 8], m![LatentChannels % 8]>()
                .vector_final()
                .cast::<bf16, m![LatentChannels % 8 # 16]>()
                .commit_trim::<m![LatentChannels % 8]>()
                .commit();
            let mut padded = zero_pixels::<C16>(device);
            // SAFETY: group zero contains the 16 live channels, and the remaining groups are zero.
            let groups = unsafe {
                padded
                    .view_mut()
                    .reshape::<Chips, m![1 # 2], m![Tile], m![ChannelGroups, LatentChannels]>()
            };
            scaled.view().to_dm_view(
                &mut device.tdma,
                groups.tile::<m![ChannelGroups], 1, m![
                    ChannelGroups = 1 #{!} ChannelGroups, LatentChannels
                ]>(0),
            );
            padded
                .view()
                .to_hbm_view(&mut device.tdma, tile_mut(&mut output, block));
        }
        output
    }
}

fn registers(device: &mut Device, data: &Parameter) -> Registers {
    let data: Pixels<LatentChannels, f32> = data.to_dm(&mut device.tdma);
    device
        .sub
        .begin(data.view())
        .fetch::<m![LatentChannels / 8], m![LatentChannels % 8]>()
        .collect::<m![LatentChannels / 8], m![LatentChannels % 8]>()
        .to_vrf()
}
