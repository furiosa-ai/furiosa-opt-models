//! Explicit quantization leaves (`Magnitude`, `Scale`, `Encode`) with format-pinned scale laws.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::functional::pointwise::cast::Finite;
use crate::ops::method::{Direct, Main, Sub};
use crate::tensor::map::{AxisFactor, ConstMapping};
use crate::tensor::scaled::{Fp8Channel, ScaleFormat};

use pass::{
    FetchWidth, MAGNITUDE, encode_bf16, encode_chunks, encode_f32, magnitude_compact, scale_amax,
    scale_bf16,
};

mod pass;
mod quantize;

pub use quantize::Quantize;

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

type Marker<A, B, C> = PhantomData<fn() -> (A, B, C)>;

/// Explicit arithmetic rule computing FP32 scales from FP32 magnitude `amax`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScaleRule {
    MulReciprocal(f32),
    DivMax(f32),
}

/// Format-specific scale law tying normalization rule and floor to [`ScaleFormat`].
pub trait QuantLaw: ScaleFormat {
    const FLOOR: f32;
    const RULE: ScaleRule;
}

impl QuantLaw for Fp8Channel {
    const FLOOR: f32 = 1.0 / (<f8e4m3 as Finite>::LARGEST * 512.0);
    const RULE: ScaleRule = ScaleRule::DivMax(<f8e4m3 as Finite>::LARGEST);
}

/// Maximum absolute value `max_a |x[*, a]|` in FP32 over axis `A`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Magnitude<A, Dst, Exec = Direct<Main>>(Marker<A, Dst, Exec>);

impl<A, Dst, Exec> Magnitude<A, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Applies format `F`'s explicit scale law `max(amax * RECIPROCAL, FLOOR)` in FP32.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Scale<F: ScaleFormat, Dst, Exec = Direct<Main>>(Marker<F, Dst, Exec>);

impl<F: ScaleFormat, Dst, Exec> Scale<F, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Scales inputs by a caller-supplied VRF scale, or its reciprocal if `F` says so, and casts to
/// `F::Code`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Encode<F: ScaleFormat, Dst, Exec = Direct<Main>>(Marker<F, Dst, Exec>);

impl<F: ScaleFormat, Dst, Exec> Encode<F, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, A: AxisName, P: Count, X: M, C: M, S: M, Lead: M>
    Module<&'a Dm<bf16, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>>
    for Magnitude<A, Dm<f32, X, C, S, Lead>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>,
    ) -> Self::Output {
        magnitude_compact::<{ Tu::Main }, A, _, _, _, _, _>(&mut device.main, input.view())
    }
}

/// [`Magnitude`] of rows whose features lie in `Parts`, each part's rows in one run.
impl<'a, A: AxisName, P: Count + 'static, X: M, C: M, S: M, Parts: M + 'static, Lead: M + 'static>
    Module<&'a Dm<bf16, X, C, S, Pair<Parts, Pair<Lead, Modulo<Symbol<A>, P>>>>>
    for Magnitude<A, Dm<f32, X, C, S, Lead>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, S, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, S, Pair<Parts, Pair<Lead, Modulo<Symbol<A>, P>>>>,
    ) -> Self::Output {
        type Part<A, P> = Modulo<Symbol<A>, P>;
        const {
            assert!(Part::<A, P>::SIZE > 0 && Part::<A, P>::SIZE.is_multiple_of(8));
            assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(2));
        }
        device
            .sub
            .begin(input.view())
            .fetch::<m![{ Lead }, { Parts }, { Part<A, P> } / 8], m![{ Part<A, P> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Lead }, { Parts }, { Part<A, P> } / 8], m![{ Part<A, P> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
            .vector_narrow_split::<m![{ Lead }, { Parts }, { Part<A, P> } / 4], m![{ Part<A, P> } % 4]>()
            .vector_intra_slice_reduce::<A, Lead, m![1 # 4]>(IntraSliceReduceOpF32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .transpose::<m![{ Lead } / 2], m![{ Lead } % 2 # 8]>()
            .commit_trim::<m![{ Lead } % 2]>()
            .commit()
    }
}

impl<'a, F: QuantLaw, X: M, C: M, S: M, E: M + 'static> Module<&'a Dm<f32, X, C, S, E>>
    for Scale<F, Dm<f32, X, C, S, E>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, E>;

    fn forward(&self, device: &mut Device, amax: &'a Dm<f32, X, C, S, E>) -> Self::Output {
        scale_amax::<{ Tu::Main }, F, _, _, _, _>(&mut device.main, amax)
    }
}

impl<'a, F: QuantLaw, X: M, C: M, S: M, E: M + 'static> Module<&'a Dm<f32, X, C, S, E>>
    for Scale<F, Dm<f32, X, C, S, E>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, S, E>;

    fn forward(&self, device: &mut Device, amax: &'a Dm<f32, X, C, S, E>) -> Self::Output {
        scale_amax::<{ Tu::Sub }, F, _, _, _, _>(&mut device.sub, amax)
    }
}

impl<
    'a,
    F: QuantLaw,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    Lead: M,
    K: AxisFactor + 'static,
> Module<&'a Dm<bf16, X, C, SrcS, Pair<Lead, K>>>
    for Scale<F, Dm<f32, X, C, DstS, Lead>, Direct<Main>>
{
    type Output = Dm<f32, X, C, DstS, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, SrcS, Pair<Lead, K>>,
    ) -> Self::Output {
        scale_bf16::<{ Tu::Main }, F, _, _, _, _, _, _>(&mut device.main, input.view())
    }
}

impl<
    'a,
    F: QuantLaw,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    Lead: M,
    K: AxisFactor + 'static,
> Module<&'a Dm<bf16, X, C, SrcS, Pair<Lead, K>>>
    for Scale<F, Dm<f32, X, C, DstS, Lead>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, DstS, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, SrcS, Pair<Lead, K>>,
    ) -> Self::Output {
        scale_bf16::<{ Tu::Sub }, F, _, _, _, _, _, _>(&mut device.sub, input.view())
    }
}

impl<'a, 'b, F: QuantLaw<Code = f8e4m3>, X: M, C: M, S: M, A: AxisName, V: M>
    Module<(
        &'a Dm<bf16, X, C, S, Symbol<A>>,
        &'b VrfTensor<f32, X, C, S, V>,
    )> for Encode<F, Dm<f8e4m3, X, C, S, Symbol<A>>, Direct<Main>>
{
    type Output = Dm<f8e4m3, X, C, S, Symbol<A>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale): (
            &'a Dm<bf16, X, C, S, Symbol<A>>,
            &'b VrfTensor<f32, X, C, S, V>,
        ),
    ) -> Self::Output {
        // SAFETY: unit leading axis preserves slice ownership and element order.
        let view = unsafe { input.view().reshape::<X, C, S, m![1, A]>() };
        // SAFETY: inverse of the unit leading axis above.
        unsafe {
            encode_bf16::<{ Tu::Main }, F, X, C, S, m![1], Symbol<A>, V>(
                &mut device.main,
                view,
                scale,
            )
            .reshape()
        }
    }
}

impl<'a, 'b, F: QuantLaw<Code = f8e4m3>, X: M, C: M, S: M, A: AxisName, V: M>
    Module<(
        &'a Dm<bf16, X, C, S, Symbol<A>>,
        &'b VrfTensor<f32, X, C, S, V>,
    )> for Encode<F, Dm<f8e4m3, X, C, S, Symbol<A>>, Direct<Sub>>
{
    type Output = Dm<f8e4m3, X, C, S, Symbol<A>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale): (
            &'a Dm<bf16, X, C, S, Symbol<A>>,
            &'b VrfTensor<f32, X, C, S, V>,
        ),
    ) -> Self::Output {
        // SAFETY: unit leading axis preserves slice ownership and element order.
        let view = unsafe { input.view().reshape::<X, C, S, m![1, A]>() };
        // SAFETY: inverse of the unit leading axis above.
        unsafe {
            encode_bf16::<{ Tu::Sub }, F, X, C, S, m![1], Symbol<A>, V>(
                &mut device.sub,
                view,
                scale,
            )
            .reshape()
        }
    }
}

impl<'a, 'b, F: ScaleFormat<Code = f8e4m3>, X: M, C: M, S: M, Lead: M, Inner: M + 'static, V: M>
    Module<(
        &'a Dm<bf16, X, C, S, Pair<Lead, Inner>>,
        &'b VrfTensor<f32, X, C, S, V>,
    )> for Encode<F, Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>, Direct<Main>>
{
    type Output = Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale): (
            &'a Dm<bf16, X, C, S, Pair<Lead, Inner>>,
            &'b VrfTensor<f32, X, C, S, V>,
        ),
    ) -> Self::Output {
        encode_bf16::<{ Tu::Main }, F, _, _, _, _, _, _>(&mut device.main, input.view(), scale)
    }
}

impl<'a, 'b, F: ScaleFormat<Code = f8e4m3>, X: M, C: M, S: M, Lead: M, Inner: M + 'static, V: M>
    Module<(
        &'a Dm<bf16, X, C, S, Pair<Lead, Inner>>,
        &'b VrfTensor<f32, X, C, S, V>,
    )> for Encode<F, Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>, Direct<Sub>>
{
    type Output = Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale): (
            &'a Dm<bf16, X, C, S, Pair<Lead, Inner>>,
            &'b VrfTensor<f32, X, C, S, V>,
        ),
    ) -> Self::Output {
        encode_bf16::<{ Tu::Sub }, F, _, _, _, _, _, _>(&mut device.sub, input.view(), scale)
    }
}

impl<'a, 'b, F: QuantLaw<Code = f8e4m3>, X: M, C: M, S: M, A: AxisName, V: M>
    Module<(
        &'a Dm<f32, X, C, S, Symbol<A>>,
        &'b VrfTensor<f32, X, C, S, V>,
    )> for Encode<F, Dm<f8e4m3, X, C, S, Symbol<A>>, Direct<Main>>
{
    type Output = Dm<f8e4m3, X, C, S, Symbol<A>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale): (
            &'a Dm<f32, X, C, S, Symbol<A>>,
            &'b VrfTensor<f32, X, C, S, V>,
        ),
    ) -> Self::Output {
        // SAFETY: unit leading axis preserves slice ownership and element order.
        let view = unsafe { input.view().reshape::<X, C, S, m![1, A]>() };
        // SAFETY: inverse of the unit leading axis above.
        unsafe {
            encode_f32::<{ Tu::Main }, X, C, S, m![1], Symbol<A>, V>(&mut device.main, view, scale)
                .reshape()
        }
    }
}

impl<'a, 'b, F: QuantLaw<Code = f8e4m3>, X: M, C: M, S: M, A: AxisName, V: M>
    Module<(
        &'a Dm<f32, X, C, S, Symbol<A>>,
        &'b VrfTensor<f32, X, C, S, V>,
    )> for Encode<F, Dm<f8e4m3, X, C, S, Symbol<A>>, Direct<Sub>>
{
    type Output = Dm<f8e4m3, X, C, S, Symbol<A>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale): (
            &'a Dm<f32, X, C, S, Symbol<A>>,
            &'b VrfTensor<f32, X, C, S, V>,
        ),
    ) -> Self::Output {
        // SAFETY: unit leading axis preserves slice ownership and element order.
        let view = unsafe { input.view().reshape::<X, C, S, m![1, A]>() };
        // SAFETY: inverse of the unit leading axis above.
        unsafe {
            encode_f32::<{ Tu::Sub }, X, C, S, m![1], Symbol<A>, V>(&mut device.sub, view, scale)
                .reshape()
        }
    }
}

impl<'a, 'b, F: QuantLaw<Code = f8e4m3>, X: M, C: M, S: M, Lead: M, Inner: M + 'static, V: M>
    Module<(
        &'a Dm<f32, X, C, S, Pair<Lead, Inner>>,
        &'b VrfTensor<f32, X, C, S, V>,
    )> for Encode<F, Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>, Direct<Main>>
{
    type Output = Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale): (
            &'a Dm<f32, X, C, S, Pair<Lead, Inner>>,
            &'b VrfTensor<f32, X, C, S, V>,
        ),
    ) -> Self::Output {
        encode_f32(&mut device.main, input.view(), scale)
    }
}

impl<'a, 'b, F: QuantLaw<Code = f8e4m3>, X: M, C: M, S: M, Lead: M, Inner: M + 'static, V: M>
    Module<(
        &'a Dm<f32, X, C, S, Pair<Lead, Inner>>,
        &'b VrfTensor<f32, X, C, S, V>,
    )> for Encode<F, Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>, Direct<Sub>>
{
    type Output = Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale): (
            &'a Dm<f32, X, C, S, Pair<Lead, Inner>>,
            &'b VrfTensor<f32, X, C, S, V>,
        ),
    ) -> Self::Output {
        encode_f32(&mut device.sub, input.view(), scale)
    }
}

/// The scale is the product of two registers.
impl<
    'a,
    'b,
    'c,
    F: ScaleFormat<Code = f8e4m3>,
    X: M,
    C: M,
    S: M,
    Lead: M,
    Inner: M + 'static,
    V0: M,
    V1: M,
>
    Module<(
        &'a Dm<bf16, X, C, S, Pair<Lead, Inner>>,
        &'b VrfTensor<f32, X, C, S, V0>,
        &'c VrfTensor<f32, X, C, S, V1>,
    )> for Encode<F, Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>, Direct<Main>>
{
    type Output = Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, s0, s1): (
            &'a Dm<bf16, X, C, S, Pair<Lead, Inner>>,
            &'b VrfTensor<f32, X, C, S, V0>,
            &'c VrfTensor<f32, X, C, S, V1>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                F::RECIPROCAL && Inner::SIZE >= 8 && Inner::SIZE.is_multiple_of(8),
                "3-operand Encode requires a reciprocal scale and 8-aligned Inner"
            );
        }
        device
            .main
            .begin(input.view())
            .fetch::<
                m![{ Lead }, { Inner } / ({ Symbol<FetchWidth<Inner>> })],
                m![{ Inner } % ({ Symbol<FetchWidth<Inner>> })],
            >()
            .fetch_cast::<f32>()
            .collect::<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Lead }, { Inner } / 4], m![{ Inner } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), s0)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), s1)
            .vector_widen_concat::<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>()
            .vector_final()
            .cast::<f8e4m3, m![{ Inner } % 8 # 32]>()
            .commit_trim::<m![{ Inner } % 8]>()
            .commit()
    }
}

impl<
    'a,
    'b,
    F: ScaleFormat<Code = f8e4m3>,
    X: M,
    C: M,
    S: M,
    Lead: M,
    K: M,
    N: Count,
    Chunks: M,
    Chunk: M + 'static,
    V: M,
>
    Module<(
        &'a Dm<f32, X, C, S, Pair<Lead, Modulo<K, N>>>,
        &'b VrfTensor<f32, X, C, S, V>,
    )> for Encode<F, Dm<f8e4m3, X, C, S, Pair<Chunks, Pair<Lead, Chunk>>>, Direct<Main>>
{
    type Output = Dm<f8e4m3, X, C, S, Pair<Chunks, Pair<Lead, Chunk>>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale): (
            &'a Dm<f32, X, C, S, Pair<Lead, Modulo<K, N>>>,
            &'b VrfTensor<f32, X, C, S, V>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                F::RECIPROCAL,
                "repacking Encode requires a reciprocal scale"
            )
        };
        encode_chunks(&mut device.main, input, scale)
    }
}

impl<
    'a,
    'b,
    F: ScaleFormat<Code = f8e4m3>,
    X: M,
    C: M,
    S: M,
    Lead: M,
    K: M,
    N: Count,
    Chunks: M,
    Chunk: M + 'static,
    V: M,
>
    Module<(
        &'a Dm<f32, X, C, S, Pair<Lead, Modulo<K, N>>>,
        &'b VrfTensor<f32, X, C, S, V>,
    )> for Encode<F, Dm<f8e4m3, X, C, S, Pair<Chunks, Pair<Lead, Chunk>>>, Direct<Sub>>
{
    type Output = Dm<f8e4m3, X, C, S, Pair<Chunks, Pair<Lead, Chunk>>>;

    fn forward(
        &self,
        device: &mut Device,
        (input, scale): (
            &'a Dm<f32, X, C, S, Pair<Lead, Modulo<K, N>>>,
            &'b VrfTensor<f32, X, C, S, V>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                F::RECIPROCAL,
                "repacking Encode requires a reciprocal scale"
            )
        };
        encode_chunks(&mut device.sub, input, scale)
    }
}
