//! Per-row affine modulation `bf16((x * (1 + scale) + shift) * keep)` in FP32 with one rounding.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::method::{Direct, Main, Sub};
use crate::specialize::VRF;

/// Per-row affine modulation `bf16(x * (1 + scale) + shift)` in FP32 over DM tensors. A fourth
/// operand multiplies every row by its `keep`, so a zero there clears a padding row.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Modulate<Exec = Direct<Main>>(PhantomData<Exec>);

impl<Exec> Modulate<Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, 'b, 'c, Chips: M, Cl: M, S: M, ModS: M, RowE: M, E: M>
    Module<(
        &'a DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>>,
        &'b DmTensor<bf16, Chips, Cl, ModS, E>,
        &'c DmTensor<bf16, Chips, Cl, ModS, E>,
    )> for Modulate<Direct<Main>>
{
    type Output = DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale, shift): (
            &'a DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>>,
            &'b DmTensor<bf16, Chips, Cl, ModS, E>,
            &'c DmTensor<bf16, Chips, Cl, ModS, E>,
        ),
    ) -> Self::Output {
        let (gain, bias) = stage_params::<Chips, Cl, S, ModS, E>(device, scale, shift);
        apply_modulate(&mut device.main, input, &gain, &bias)
    }
}

impl<'a, 'b, 'c, Chips: M, Cl: M, S: M, ModS: M, RowE: M, E: M>
    Module<(
        &'a DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>>,
        &'b DmTensor<bf16, Chips, Cl, ModS, E>,
        &'c DmTensor<bf16, Chips, Cl, ModS, E>,
    )> for Modulate<Direct<Sub>>
{
    type Output = DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale, shift): (
            &'a DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>>,
            &'b DmTensor<bf16, Chips, Cl, ModS, E>,
            &'c DmTensor<bf16, Chips, Cl, ModS, E>,
        ),
    ) -> Self::Output {
        let (gain, bias) = stage_params::<Chips, Cl, S, ModS, E>(device, scale, shift);
        apply_modulate(&mut device.sub, input, &gain, &bias)
    }
}

impl<'a, 'b, 'c, 'd, Chips: M, Cl: M, S: M, ModS: M, RowE: M, E: M, Keep: M>
    Module<(
        &'a DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>>,
        &'b DmTensor<bf16, Chips, Cl, ModS, E>,
        &'c DmTensor<bf16, Chips, Cl, ModS, E>,
        &'d VrfTensor<f32, Chips, Cl, S, Keep>,
    )> for Modulate<Direct<Main>>
{
    type Output = DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale, shift, keep): (
            &'a DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>>,
            &'b DmTensor<bf16, Chips, Cl, ModS, E>,
            &'c DmTensor<bf16, Chips, Cl, ModS, E>,
            &'d VrfTensor<f32, Chips, Cl, S, Keep>,
        ),
    ) -> Self::Output {
        let (gain, bias) = stage_params::<Chips, Cl, S, ModS, E>(device, scale, shift);
        modulate_kept(&mut device.main, input, (&gain, &bias), keep)
    }
}

impl<'a, 'b, 'c, 'd, Chips: M, Cl: M, S: M, ModS: M, RowE: M, E: M, Keep: M>
    Module<(
        &'a DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>>,
        &'b DmTensor<bf16, Chips, Cl, ModS, E>,
        &'c DmTensor<bf16, Chips, Cl, ModS, E>,
        &'d VrfTensor<f32, Chips, Cl, S, Keep>,
    )> for Modulate<Direct<Sub>>
{
    type Output = DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale, shift, keep): (
            &'a DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>>,
            &'b DmTensor<bf16, Chips, Cl, ModS, E>,
            &'c DmTensor<bf16, Chips, Cl, ModS, E>,
            &'d VrfTensor<f32, Chips, Cl, S, Keep>,
        ),
    ) -> Self::Output {
        let (gain, bias) = stage_params::<Chips, Cl, S, ModS, E>(device, scale, shift);
        modulate_kept(&mut device.sub, input, (&gain, &bias), keep)
    }
}

fn stage_params<Chips: M, Cl: M, S: M, ModS: M, E: M>(
    device: &mut Device,
    scale: &DmTensor<bf16, Chips, Cl, ModS, E>,
    shift: &DmTensor<bf16, Chips, Cl, ModS, E>,
) -> (
    VrfTensor<f32, Chips, Cl, S, E>,
    VrfTensor<f32, Chips, Cl, S, E>,
) {
    const {
        assert!(
            S::SIZE == ModS::SIZE,
            "Modulate slice counts must match between input and modulation vectors"
        );
        assert!(
            E::SIZE >= 8 && E::SIZE.is_multiple_of(8),
            "Modulate channel chunk must be a positive multiple of 8"
        );
        assert!(
            E::SIZE * 8 <= VRF - 1024,
            "Modulate FP32 scale and shift vectors exceed 7 KiB VRF budget"
        );
    }
    let gain_raw: VrfTensor<f32, Chips, Cl, ModS, E> = device
        .sub
        .begin(scale.view())
        .fetch::<m![{ E } / 8], m![{ E } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ E } / 8, { E } % 8 / 4], m![{ E } % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
        .vector_widen_concat::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_final()
        .to_vrf();
    let shift_raw: VrfTensor<f32, Chips, Cl, ModS, E> = device
        .sub
        .begin(shift.view())
        .fetch::<m![{ E } / 8], m![{ E } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ E } / 8], m![{ E } % 8]>()
        .to_vrf();
    // SAFETY: `ModS` and `S` hold equal physical slice counts with aligned channel slices.
    let gain = unsafe { gain_raw.reshape() };
    // SAFETY: `ModS` and `S` hold equal physical slice counts with aligned channel slices.
    let bias = unsafe { shift_raw.reshape() };
    (gain, bias)
}

fn apply_modulate<const T: Tu, Chips: M, Cl: M, S: M, RowE: M, E: M>(
    tu: &mut TuContext<T>,
    input: &DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>>,
    gain: &VrfTensor<f32, Chips, Cl, S, E>,
    bias: &VrfTensor<f32, Chips, Cl, S, E>,
) -> DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>> {
    tu.begin(input.view())
        .fetch::<m![{ RowE }, { E } / 8], m![{ E } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ RowE }, { E } / 8], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ RowE }, { E } / 8, { E } % 8 / 4], m![{ E } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), gain)
        .vector_fp_binary(FpBinaryOp::AddF, bias)
        .vector_widen_concat::<m![{ RowE }, { E } / 8], m![{ E } % 8]>()
        .vector_final()
        .cast::<bf16, m![{ E } % 8 # 16]>()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

fn modulate_kept<const T: Tu, Chips: M, Cl: M, S: M, RowE: M, E: M, Keep: M>(
    tu: &mut TuContext<T>,
    input: &DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>>,
    (gain, bias): (
        &VrfTensor<f32, Chips, Cl, S, E>,
        &VrfTensor<f32, Chips, Cl, S, E>,
    ),
    keep: &VrfTensor<f32, Chips, Cl, S, Keep>,
) -> DmTensor<bf16, Chips, Cl, S, Pair<RowE, E>> {
    tu.begin(input.view())
        .fetch::<m![{ RowE }, { E } / 8], m![{ E } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ RowE }, { E } / 8], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ RowE }, { E } / 8, { E } % 8 / 4], m![{ E } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), gain)
        .vector_fp_binary(FpBinaryOp::AddF, bias)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), keep)
        .vector_widen_concat::<m![{ RowE }, { E } / 8], m![{ E } % 8]>()
        .vector_final()
        .cast::<bf16, m![{ E } % 8 # 16]>()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}
