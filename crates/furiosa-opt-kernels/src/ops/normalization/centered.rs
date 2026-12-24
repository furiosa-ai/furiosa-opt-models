//! Pure-TU centered RMS scaling (`CenteredRmsNorm`) and centered DM gain adapters (`1 + w`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Centered, IntraGain, Learned, RmsNorm, SliceReduce};
use crate::Module;
use crate::ops::describe::{Describe, OpDesc, UnitTag};
use crate::ops::method::{Direct, Main, Sub, Target};
use crate::ops::pointwise::Float;
use crate::tensor::describe::TensorDesc;

/// Pure-TU centered RMS scaling `Out(f32(x) * inv_rms * gain)` with FP32 VRF `inv_rms` and gain.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct CenteredRmsNorm<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<Dst, Exec> CenteredRmsNorm<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> Describe<A> for CenteredRmsNorm<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        OpDesc::direct::<Dst, U>("CenteredRmsNorm", Vec::new())
    }
}

impl<'a, 'i, 'g, In: Float, Out: Float, X: M, C: M, S: M, E: M + 'static, InvV: M, GainV: M>
    Module<(
        &'a DmTensor<In, X, C, S, E>,
        &'i VrfTensor<f32, X, C, S, InvV>,
        &'g VrfTensor<f32, X, C, S, GainV>,
    )> for CenteredRmsNorm<DmTensor<Out, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<Out, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (input, inv_rms, gain): (
            &'a DmTensor<In, X, C, S, E>,
            &'i VrfTensor<f32, X, C, S, InvV>,
            &'g VrfTensor<f32, X, C, S, GainV>,
        ),
    ) -> Self::Output {
        scale_centered(&mut device.main, input, inv_rms, gain)
    }
}

impl<'a, 'i, 'g, In: Float, Out: Float, X: M, C: M, S: M, E: M + 'static, InvV: M, GainV: M>
    Module<(
        &'a DmTensor<In, X, C, S, E>,
        &'i VrfTensor<f32, X, C, S, InvV>,
        &'g VrfTensor<f32, X, C, S, GainV>,
    )> for CenteredRmsNorm<DmTensor<Out, X, C, S, E>, Direct<Sub>>
{
    type Output = DmTensor<Out, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (input, inv_rms, gain): (
            &'a DmTensor<In, X, C, S, E>,
            &'i VrfTensor<f32, X, C, S, InvV>,
            &'g VrfTensor<f32, X, C, S, GainV>,
        ),
    ) -> Self::Output {
        scale_centered(&mut device.sub, input, inv_rms, gain)
    }
}

impl<Width: AxisName, Chips: M, C: M, S: M, Part: Count> Learned<Width, Chips, C, S, Part>
    for Centered<DmTensor<bf16, Chips, C, S, m![Width % ({ Part })]>>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]> {
        Centered(self.0.view()).lanes(device)
    }
}

impl<Width: AxisName, Chips: M, C: M, S: M, Part: Count> Learned<Width, Chips, C, S, Part>
    for Centered<DmTensorView<'_, bf16, Chips, C, S, m![Width % ({ Part })]>>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]> {
        device
            .sub
            .begin(self.0.clone())
            .fetch::<m![Width % ({ Part }) / 8], m![Width % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % ({ Part }) / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Width % ({ Part }) / 8, Width % 8 / 4 % 2], m![Width % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
            .vector_widen_concat::<m![Width % ({ Part }) / 8], m![Width % 8]>()
            .vector_final()
            .to_vrf()
    }
}

impl<Width: AxisName, Chips: M, C: M, S: M, Part: Count> Learned<Width, Chips, C, S, Part>
    for Centered<DmTensor<f32, Chips, C, S, m![Width % ({ Part })]>>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]> {
        Centered(self.0.view()).lanes(device)
    }
}

impl<Width: AxisName, Chips: M, C: M, S: M, Part: Count> Learned<Width, Chips, C, S, Part>
    for Centered<DmTensorView<'_, f32, Chips, C, S, m![Width % ({ Part })]>>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]> {
        device
            .sub
            .begin(self.0.clone())
            .fetch::<m![Width % ({ Part }) / 8], m![Width % 8]>()
            .collect::<m![Width % ({ Part }) / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Width % ({ Part }) / 8, Width % 8 / 4 % 2], m![Width % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
            .vector_widen_concat::<m![Width % ({ Part }) / 8], m![Width % 8]>()
            .vector_final()
            .to_vrf()
    }
}

impl<Width: AxisName, Chips: M, C: M, S: M> IntraGain<Width, Chips, C, S>
    for Centered<DmTensor<bf16, Chips, C, S, m![Width]>>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width]> {
        Centered(self.0.view()).lanes(device)
    }
}

impl<Width: AxisName, Chips: M, C: M, S: M> IntraGain<Width, Chips, C, S>
    for Centered<DmTensorView<'_, bf16, Chips, C, S, m![Width]>>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width]> {
        device
            .sub
            .begin(self.0.clone())
            .fetch::<m![Width / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Width / 8, Width % 8 / 4 % 2], m![Width % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
            .vector_widen_concat::<m![Width / 8], m![Width % 8]>()
            .vector_final()
            .to_vrf()
    }
}

impl<Width: AxisName, Chips: M, C: M, S: M> IntraGain<Width, Chips, C, S>
    for Centered<DmTensor<f32, Chips, C, S, m![Width]>>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width]> {
        Centered(self.0.view()).lanes(device)
    }
}

impl<Width: AxisName, Chips: M, C: M, S: M> IntraGain<Width, Chips, C, S>
    for Centered<DmTensorView<'_, f32, Chips, C, S, m![Width]>>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width]> {
        device
            .sub
            .begin(self.0.clone())
            .fetch::<m![Width / 8], m![Width % 8]>()
            .collect::<m![Width / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Width / 8, Width % 8 / 4 % 2], m![Width % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
            .vector_widen_concat::<m![Width / 8], m![Width % 8]>()
            .vector_final()
            .to_vrf()
    }
}

impl<
    'x,
    'w,
    Width: AxisName,
    const EPSILON: usize,
    Chips: M,
    C: M,
    GC: M,
    S: SliceReduce<Width, Part>,
    RowTile: M + 'static,
    Part: Count + 'static,
    G: Float,
>
    Module<(
        &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>,
        Centered<&'w DmTensor<G, Chips, GC, S, m![Width % ({ Part })]>>,
    )> for RmsNorm<Width, EPSILON, Chips, ()>
where
    Centered<DmTensorView<'w, G, Chips, C, S, m![Width % ({ Part })]>>:
        Learned<Width, Chips, C, S, Part>,
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, gain): (
            &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>,
            Centered<&'w DmTensor<G, Chips, GC, S, m![Width % ({ Part })]>>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                C::SIZE == GC::SIZE,
                "RmsNorm gain cluster count must match input"
            );
        }
        // SAFETY: equivalent physical cluster count; broadcast gain carries identical values per cluster.
        let gain = Centered(unsafe {
            gain.0
                .view()
                .reshape::<Chips, C, S, m![Width % ({ Part })]>()
        });
        RmsNorm::<Width, EPSILON, Chips, _>::new(gain).forward(device, input)
    }
}

impl<
    'x,
    'w,
    Width: AxisName,
    const EPSILON: usize,
    Chips: M,
    C: M,
    GC: M,
    S: SliceReduce<Width, Part>,
    RowTile: M + 'static,
    Part: Count + 'static,
    G: Float,
>
    Module<(
        &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>,
        Centered<&'w DmTensor<G, Chips, GC, S, m![Width % ({ Part })]>>,
    )>
    for Target<
        RmsNorm<Width, EPSILON, Chips, ()>,
        DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>,
        Direct<Main>,
    >
where
    Centered<DmTensorView<'w, G, Chips, C, S, m![Width % ({ Part })]>>:
        Learned<Width, Chips, C, S, Part>,
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>;

    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width % ({ Part })]>,
            Centered<&'w DmTensor<G, Chips, GC, S, m![Width % ({ Part })]>>,
        ),
    ) -> Self::Output {
        self.op.forward(device, args)
    }
}

impl<
    'x,
    'w,
    C: M,
    S: M,
    RowTile: M + 'static,
    Width: AxisName,
    const EPSILON: usize,
    Chips: M,
    G: Float,
>
    Module<(
        &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>,
        Centered<&'w DmTensor<G, Chips, C, S, m![Width]>>,
    )> for RmsNorm<Width, EPSILON, Chips, ()>
where
    Centered<DmTensorView<'w, G, Chips, C, S, m![Width]>>: IntraGain<Width, Chips, C, S>,
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, gain): (
            &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>,
            Centered<&'w DmTensor<G, Chips, C, S, m![Width]>>,
        ),
    ) -> Self::Output {
        RmsNorm::<Width, EPSILON, Chips, _>::new(Centered(gain.0.view())).forward(device, input)
    }
}

impl<
    'x,
    'w,
    C: M,
    S: M,
    RowTile: M + 'static,
    Width: AxisName,
    const EPSILON: usize,
    Chips: M,
    G: Float,
>
    Module<(
        &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>,
        Centered<&'w DmTensor<G, Chips, C, S, m![Width]>>,
    )>
    for Target<
        RmsNorm<Width, EPSILON, Chips, ()>,
        DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>,
        Direct<Main>,
    >
where
    Centered<DmTensorView<'w, G, Chips, C, S, m![Width]>>: IntraGain<Width, Chips, C, S>,
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'x DmTensor<bf16, Chips, C, S, m![{ RowTile }, Width]>,
            Centered<&'w DmTensor<G, Chips, C, S, m![Width]>>,
        ),
    ) -> Self::Output {
        self.op.forward(device, args)
    }
}

fn scale_centered<
    const T: Tu,
    In: Float,
    Out: Float,
    X: M,
    C: M,
    S: M,
    E: M + 'static,
    InvV: M,
    GainV: M,
>(
    tu: &mut TuContext<T>,
    input: &DmTensor<In, X, C, S, E>,
    inv_rms: &VrfTensor<f32, X, C, S, InvV>,
    gain: &VrfTensor<f32, X, C, S, GainV>,
) -> DmTensor<Out, X, C, S, E> {
    const {
        assert!(
            E::SIZE > 0 && E::SIZE.is_multiple_of(8),
            "CenteredRmsNorm requires a positive multiple of 8 elements per slice"
        );
    }
    Out::commit(
        tu.begin(input.view())
            .fetch::<m![{ E } / 8], m![{ E } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ E } / 8], m![{ E } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ E } / 4], m![{ E } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv_rms)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain)
            .vector_widen_concat::<m![{ E } / 8], m![{ E } % 8]>()
            .vector_final(),
    )
}
