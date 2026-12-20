//! Wan's channel L2 normalization, scaled by sqrt(C), with the checkpoint's learned gamma.

use super::super::Chips;
use super::checkpoint;
use super::geometry::{Geometry, Pixels, Tile, pixels, tile_mut};
use super::{Channels, Frame};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::pointwise::activation::Silu;
use crate::{Op, Then};
use furiosa_opt_std::prelude::*;

/// Causal convolutions read the rounded output of normalization followed by SiLU.
pub(super) type Activated<C> = Then<Norm<C>, Silu>;

#[derive(DeviceSend)]
pub(super) struct Norm<C: Channels> {
    gamma: HbmTensor<bf16, Chips, m![C]>,
}

type Statistic = m![1 # 8];
type Register<E> = VrfTensor<f32, Chips, m![1 # 2], m![Tile], E>;

impl<C: Channels> Load<&Checkpoint> for Norm<C> {
    fn load(cx: &mut Context<'_>, source: &Checkpoint) -> Result<Self, LoadError> {
        let gamma = checkpoint::gain::<C>(cx, source, false)?;
        Ok(Self {
            gamma: Load::load(cx, gamma)?,
        })
    }
}

impl<C: Channels, R: Geometry> Op<&Frame<R, C>> for Norm<C> {
    type Output = Frame<R, C>;

    fn forward(&self, device: &mut Device, input: &Frame<R, C>) -> Self::Output {
        let gamma: Pixels<C> = self.gamma.to_dm(&mut device.tdma);
        let gamma: Register<m![C]> = device
            .sub
            .begin(gamma.view())
            .fetch::<m![C / 16], m![C % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![C / 8], m![C % 8]>()
            .to_vrf();
        let mut output = Frame::<R, C>::new();
        for block in 0..R::SIZE / Tile::SIZE {
            let input = pixels(device, input, block);
            let squared_norm: DmTensor<f32, Chips, m![1 # 2], m![Tile], Statistic> = device
                .main
                .begin(input.view())
                .fetch::<m![C / 16], m![C % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![C / 8], m![C % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![C / 4], m![C % 4]>()
                .vector_stash()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
                .vector_intra_slice_reduce::<C, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            // The vector square-root stage precedes the reducer, so issue it in a fresh pass.
            let norm: Register<Statistic> = device
                .main
                .begin(squared_norm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_unary(FpUnaryOp::Sqrt)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Max, 1e-12_f32)
                .vector_final()
                .to_vrf(&mut device.sub);
            let unit: Pixels<C> = device
                .main
                .begin(input.view())
                .fetch::<m![C / 16], m![C % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![C / 8], m![C % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![C / 4], m![C % 4]>()
                .vector_fp_div(&norm)
                .vector_widen_concat::<m![C / 8], m![C % 8]>()
                .vector_final()
                .cast::<bf16, m![C % 8 # 16]>()
                .commit_trim::<m![C % 8]>()
                .commit();
            let scaled: Pixels<C> = device
                .main
                .begin(unit.view())
                .fetch::<m![C / 16], m![C % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![C / 8], m![C % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![C / 4], m![C % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), C::RMS_SCALE)
                .vector_widen_concat::<m![C / 8], m![C % 8]>()
                .vector_final()
                .cast::<bf16, m![C % 8 # 16]>()
                .commit_trim::<m![C % 8]>()
                .commit();
            let learned: Pixels<C> = device
                .main
                .begin(scaled.view())
                .fetch::<m![C / 16], m![C % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![C / 8], m![C % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![C / 4], m![C % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gamma)
                .vector_widen_concat::<m![C / 8], m![C % 8]>()
                .vector_final()
                .cast::<bf16, m![C % 8 # 16]>()
                .commit_trim::<m![C % 8]>()
                .commit();
            learned
                .view()
                .to_hbm_view(&mut device.tdma, tile_mut(&mut output, block));
        }
        output
    }
}

/// The spatial attention gain has no time dimension.
pub(super) fn spatial_norm<C: Channels>(
    source: &Checkpoint,
    cx: &mut Context<'_>,
) -> Result<Norm<C>, LoadError> {
    let gamma = checkpoint::gain::<C>(cx, source, true)?;
    Ok(Norm {
        gamma: Load::load(cx, gamma)?,
    })
}
