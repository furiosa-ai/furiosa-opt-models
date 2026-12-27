//! Atomic normalization moments (`SquareSum`) and inverse root (`InvNorm`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::functional::pointwise::Flat;
use crate::ops::method::{Direct, Main};
use crate::tensor::map::ConstMapping;

/// Sum of squares over axis `A` in FP32 without dividing by width or adding epsilon.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct SquareSum<A, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (A, Dst, Exec)>);

impl<A, Dst, Exec> SquareSum<A, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// `1 / sqrt(sum / DIVISOR + EPS)` in FP32 with positive compile-time `DIVISOR` and `EPS` FP32 bits.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct InvNorm<const DIVISOR: usize, const EPS: usize, Dst, Exec = Direct<Main>>(
    PhantomData<fn() -> (Dst, Exec)>,
);

impl<const DIVISOR: usize, const EPS: usize, Dst, Exec> InvNorm<DIVISOR, EPS, Dst, Exec> {
    pub const fn new() -> Self {
        const {
            assert!(DIVISOR > 0, "InvNorm requires a positive divisor");
        }
        Self(PhantomData)
    }
}

impl<'a, A: AxisName, X: M, C: M, S: M> Module<&'a DmTensor<bf16, X, C, S, Symbol<A>>>
    for SquareSum<A, DmTensor<f32, X, C, S, m![1 # 8]>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, m![1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<bf16, X, C, S, Symbol<A>>,
    ) -> Self::Output {
        const {
            assert!(A::SIZE > 0 && A::SIZE.is_multiple_of(8));
        }
        device
            .main
            .begin(input.view())
            .fetch::<m![A / 8], m![A % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![A / 8], m![A % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![A / 4], m![A % 4]>()
            .vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            .vector_intra_slice_reduce::<A, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    }
}

impl<'a, A: AxisName, X: M, C: M, S: M, Lead: M>
    Module<&'a DmTensor<bf16, X, C, S, Pair<Lead, Symbol<A>>>>
    for SquareSum<A, DmTensor<f32, X, C, S, m![{ Lead }, 1 # 8]>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, m![{ Lead }, 1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<bf16, X, C, S, Pair<Lead, Symbol<A>>>,
    ) -> Self::Output {
        square_pair::<A, _, _, _, _, _>(&mut device.main, input)
    }
}

impl<'a, A: AxisName, P: Count, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, Lead: M>
    Module<&'a DmTensor<bf16, X, C, SrcS, Pair<Lead, Modulo<Symbol<A>, P>>>>
    for SquareSum<A, DmTensor<f32, X, C, DstS, m![{ Lead }, 1 # 8]>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, DstS, m![{ Lead }, 1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<bf16, X, C, SrcS, Pair<Lead, Modulo<Symbol<A>, P>>>,
    ) -> Self::Output {
        square_pair_reduce::<A, _, _, _, _, _, _>(&mut device.main, input)
    }
}

impl<'a, A: AxisName, X: M, C: M, S: M, Lead: M>
    Module<&'a DmTensor<bf16, X, C, S, Pair<Lead, Symbol<A>>>>
    for SquareSum<A, DmTensor<f32, X, C, S, Lead>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<bf16, X, C, S, Pair<Lead, Symbol<A>>>,
    ) -> Self::Output {
        square_compact::<A, _, _, _, _, _>(&mut device.main, input)
    }
}

impl<'a, A: AxisName, P: Count, X: M, C: M, S: M, Lead: M>
    Module<&'a DmTensor<bf16, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>>
    for SquareSum<A, DmTensor<f32, X, C, S, Lead>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<bf16, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>,
    ) -> Self::Output {
        square_compact::<A, _, _, _, _, _>(&mut device.main, input)
    }
}

impl<'a, const DIVISOR: usize, const EPS: usize, X: M, C: M, S: M, E: M + 'static>
    Module<&'a DmTensor<f32, X, C, S, E>>
    for InvNorm<DIVISOR, EPS, DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<f32, X, C, S, E>) -> Self::Output {
        const {
            assert!(DIVISOR > 0, "InvNorm requires a positive divisor");
            assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        }
        type FlatE<E> = m![{ Symbol<Flat<E>> }];
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let flat = unsafe { input.view().reshape::<X, C, S, FlatE<E>>() };
        let inv_div = const { 1.0_f32 / (DIVISOR as f32) };
        let eps = const { f32::from_bits(EPS as u32) };
        let out: DmTensor<f32, X, C, S, FlatE<E>> = device
            .main
            .begin(flat)
            .fetch::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .collect::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ FlatE<E> } / 4], m![{ FlatE<E> } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv_div)
            .vector_fp_binary(FpBinaryOp::AddF, eps)
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
            .vector_widen_concat::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .vector_final()
            .commit_trim::<m![{ FlatE<E> } % 8]>()
            .commit();
        // SAFETY: inverse of the local flattening above.
        unsafe { out.reshape() }
    }
}

impl<
    'a,
    'b,
    const DIVISOR: usize,
    const EPS: usize,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    E: M + 'static,
    V: M,
>
    Module<(
        &'a DmTensor<f32, X, C, SrcS, E>,
        &'b VrfTensor<f32, X, C, SrcS, V>,
    )> for InvNorm<DIVISOR, EPS, DmTensor<f32, X, C, DstS, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, DstS, E>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale): (
            &'a DmTensor<f32, X, C, SrcS, E>,
            &'b VrfTensor<f32, X, C, SrcS, V>,
        ),
    ) -> Self::Output {
        const {
            assert!(DIVISOR > 0, "InvNorm requires a positive divisor");
            assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        }
        type FlatE<E> = m![{ Symbol<Flat<E>> }];
        // SAFETY: flattening preserves slice ownership and removes tail padding.
        let flat = unsafe { input.view().reshape::<X, C, SrcS, FlatE<E>>() };
        let inv_div = const { 1.0_f32 / (DIVISOR as f32) };
        let eps = const { f32::from_bits(EPS as u32) };
        let widened = device
            .main
            .begin(flat)
            .fetch::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .collect::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ FlatE<E> } / 4], m![{ FlatE<E> } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv_div)
            .vector_fp_binary(FpBinaryOp::AddF, eps)
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, scale)
            .vector_widen_concat::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>();
        let out: DmTensor<f32, X, C, DstS, FlatE<E>> = if const { SrcS::MAP.eq(DstS::MAP) } {
            let same: DmTensor<f32, X, C, SrcS, FlatE<E>> = widened
                .vector_final()
                .commit_trim::<m![{ FlatE<E> } % 8]>()
                .commit();
            // SAFETY: SrcS and DstS are verified identical above.
            unsafe { same.reshape() }
        } else {
            widened
                .vector_inter_slice_reduce::<DstS, m![{ FlatE<E> } / 8]>(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![{ FlatE<E> } % 8]>()
                .commit()
        };
        // SAFETY: inverse of the local flattening above.
        unsafe { out.reshape() }
    }
}

fn square_pair<A: AxisName, X: M, C: M, S: M, Lead: M, K: M>(
    main: &mut TuContext<{ Tu::Main }>,
    input: &DmTensor<bf16, X, C, S, Pair<Lead, K>>,
) -> DmTensor<f32, X, C, S, m![{ Lead }, 1 # 8]> {
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
    }
    main.begin(input.view())
        .fetch::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Lead }, { K } / 4], m![{ K } % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<A, Lead, m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn square_pair_reduce<
    A: AxisName,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    Lead: M,
    K: M,
>(
    main: &mut TuContext<{ Tu::Main }>,
    input: &DmTensor<bf16, X, C, SrcS, Pair<Lead, K>>,
) -> DmTensor<f32, X, C, DstS, m![{ Lead }, 1 # 8]> {
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
    }
    let widened = main
        .begin(input.view())
        .fetch::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Lead }, { K } / 4], m![{ K } % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<A, Lead, m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>();
    if const { SrcS::MAP.eq(DstS::MAP) } {
        let same: DmTensor<f32, X, C, SrcS, m![{ Lead }, 1 # 8]> =
            widened.vector_final().commit_trim::<m![1 # 8]>().commit();
        // SAFETY: SrcS and DstS are verified identical above.
        unsafe { same.reshape() }
    } else {
        widened
            .vector_inter_slice_reduce::<DstS, Lead>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    }
}

fn square_compact<A: AxisName, X: M, C: M, S: M, Lead: M, K: M>(
    main: &mut TuContext<{ Tu::Main }>,
    input: &DmTensor<bf16, X, C, S, Pair<Lead, K>>,
) -> DmTensor<f32, X, C, S, Lead> {
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
        assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(8));
    }
    main.begin(input.view())
        .fetch::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Lead }, { K } / 4], m![{ K } % 4]>()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<A, Lead, m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![{ Lead } / 2], m![{ Lead } % 2 # 8]>()
        .commit_trim::<m![{ Lead } % 2]>()
        .commit()
}
