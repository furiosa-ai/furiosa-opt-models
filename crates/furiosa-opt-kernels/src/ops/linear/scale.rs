//! Explicit quantization leaves (`Magnitude`, `Scale`, `Encode`) with format-pinned scale laws.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::method::{Direct, Main, Sub};
use crate::ops::pointwise::{Flat, cast::Finite};
use crate::tensor::map::{AxisFactor, ConstMapping};
use crate::tensor::scaled::{Fp8Block, Fp8Channel, NvFp4, ScaleFormat};

/// Bitmask clearing the IEEE-754 FP32 sign bit.
const MAGNITUDE: f32 = f32::from_bits(0x7fff_ffff);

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

impl QuantLaw for Fp8Block {
    const FLOOR: f32 = 1e-10 * (1.0 / <f8e4m3 as Finite>::LARGEST);
    const RULE: ScaleRule = ScaleRule::MulReciprocal(1.0 / <f8e4m3 as Finite>::LARGEST);
}

impl QuantLaw for Fp8Channel {
    const FLOOR: f32 = 1.0 / (<f8e4m3 as Finite>::LARGEST * 512.0);
    const RULE: ScaleRule = ScaleRule::DivMax(<f8e4m3 as Finite>::LARGEST);
}

impl QuantLaw for NvFp4 {
    const FLOOR: f32 = 1e-10 * (1.0 / <f4e2m1 as Finite>::LARGEST);
    const RULE: ScaleRule = ScaleRule::MulReciprocal(1.0 / <f4e2m1 as Finite>::LARGEST);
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

/// Divides BF16 inputs by a caller-supplied VRF scale and casts to `F::Code`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Encode<F: ScaleFormat, Dst, Exec = Direct<Main>>(Marker<F, Dst, Exec>);

impl<F: ScaleFormat, Dst, Exec> Encode<F, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

struct FetchWidth<E>(PhantomData<fn() -> E>);

impl<E> Clone for FetchWidth<E> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<E> core::fmt::Debug for FetchWidth<E> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str("FetchWidth")
    }
}

impl<E: M + 'static> AxisName for FetchWidth<E> {
    const NAME: Ident = Ident::new("FetchWidth");
    const SIZE: usize = if E::SIZE.is_multiple_of(16) { 16 } else { 8 };
}

impl<'a, A: AxisName, X: M, C: M, S: M> Module<&'a Dm<bf16, X, C, S, Symbol<A>>>
    for Magnitude<A, Dm<f32, X, C, S, m![1 # 8]>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, m![1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, S, Symbol<A>>,
    ) -> Self::Output {
        // SAFETY: unit leading axis preserves slice ownership and element order.
        let view = unsafe { input.view().reshape::<X, C, S, m![1, A]>() };
        // SAFETY: inverse of the unit leading axis above.
        unsafe {
            magnitude_pair::<{ Tu::Main }, A, X, C, S, m![1], Symbol<A>>(&mut device.main, view)
                .reshape()
        }
    }
}

impl<'a, A: AxisName, X: M, C: M, S: M> Module<&'a Dm<bf16, X, C, S, Symbol<A>>>
    for Magnitude<A, Dm<f32, X, C, S, m![1 # 8]>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, S, m![1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, S, Symbol<A>>,
    ) -> Self::Output {
        // SAFETY: unit leading axis preserves slice ownership and element order.
        let view = unsafe { input.view().reshape::<X, C, S, m![1, A]>() };
        // SAFETY: inverse of the unit leading axis above.
        unsafe {
            magnitude_pair::<{ Tu::Sub }, A, X, C, S, m![1], Symbol<A>>(&mut device.sub, view)
                .reshape()
        }
    }
}

impl<'a, A: AxisName, X: M, C: M, S: M, Lead: M>
    Module<&'a Dm<bf16, X, C, S, Pair<Lead, Symbol<A>>>>
    for Magnitude<A, Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, S, Pair<Lead, Symbol<A>>>,
    ) -> Self::Output {
        magnitude_pair::<{ Tu::Main }, A, _, _, _, _, _>(&mut device.main, input.view())
    }
}

impl<'a, A: AxisName, X: M, C: M, S: M, Lead: M>
    Module<&'a Dm<bf16, X, C, S, Pair<Lead, Symbol<A>>>>
    for Magnitude<A, Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, S, Pair<Lead, Symbol<A>>>,
    ) -> Self::Output {
        magnitude_pair::<{ Tu::Sub }, A, _, _, _, _, _>(&mut device.sub, input.view())
    }
}

impl<'a, A: AxisName, P: Count, X: M, C: M, S: M, Lead: M>
    Module<&'a Dm<bf16, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>>
    for Magnitude<A, Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>,
    ) -> Self::Output {
        magnitude_pair::<{ Tu::Main }, A, _, _, _, _, _>(&mut device.main, input.view())
    }
}

impl<'a, A: AxisName, P: Count, X: M, C: M, S: M, Lead: M>
    Module<&'a Dm<bf16, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>>
    for Magnitude<A, Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>,
    ) -> Self::Output {
        magnitude_pair::<{ Tu::Sub }, A, _, _, _, _, _>(&mut device.sub, input.view())
    }
}

impl<'a, A: AxisName, X: M, C: M, S: M, Lead: M>
    Module<&'a Dm<bf16, X, C, S, Pair<Lead, Symbol<A>>>>
    for Magnitude<A, Dm<f32, X, C, S, Lead>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, S, Pair<Lead, Symbol<A>>>,
    ) -> Self::Output {
        magnitude_compact::<{ Tu::Main }, A, _, _, _, _, _>(&mut device.main, input.view())
    }
}

impl<'a, A: AxisName, X: M, C: M, S: M, Lead: M>
    Module<&'a Dm<bf16, X, C, S, Pair<Lead, Symbol<A>>>>
    for Magnitude<A, Dm<f32, X, C, S, Lead>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, S, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, S, Pair<Lead, Symbol<A>>>,
    ) -> Self::Output {
        magnitude_compact::<{ Tu::Sub }, A, _, _, _, _, _>(&mut device.sub, input.view())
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

impl<'a, A: AxisName, P: Count, X: M, C: M, S: M, Lead: M>
    Module<&'a Dm<bf16, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>>
    for Magnitude<A, Dm<f32, X, C, S, Lead>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, S, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>,
    ) -> Self::Output {
        magnitude_compact::<{ Tu::Sub }, A, _, _, _, _, _>(&mut device.sub, input.view())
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

impl<'a, F: QuantLaw, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, A: AxisName + 'static>
    Module<&'a Dm<bf16, X, C, SrcS, Symbol<A>>>
    for Scale<F, Dm<f32, X, C, DstS, m![1 # 8]>, Direct<Main>>
{
    type Output = Dm<f32, X, C, DstS, m![1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, SrcS, Symbol<A>>,
    ) -> Self::Output {
        scale_row_bf16::<{ Tu::Main }, F, _, _, _, _, _>(&mut device.main, input.view())
    }
}

impl<'a, F: QuantLaw, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, A: AxisName + 'static>
    Module<&'a Dm<bf16, X, C, SrcS, Symbol<A>>>
    for Scale<F, Dm<f32, X, C, DstS, m![1 # 8]>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, DstS, m![1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, SrcS, Symbol<A>>,
    ) -> Self::Output {
        scale_row_bf16::<{ Tu::Sub }, F, _, _, _, _, _>(&mut device.sub, input.view())
    }
}

impl<
    'a,
    F: QuantLaw,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    A: AxisName + 'static,
    P: Count + 'static,
> Module<&'a Dm<bf16, X, C, SrcS, Modulo<Symbol<A>, P>>>
    for Scale<F, Dm<f32, X, C, DstS, m![1 # 8]>, Direct<Main>>
{
    type Output = Dm<f32, X, C, DstS, m![1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, SrcS, Modulo<Symbol<A>, P>>,
    ) -> Self::Output {
        scale_row_bf16::<{ Tu::Main }, F, _, _, _, _, _>(&mut device.main, input.view())
    }
}

impl<
    'a,
    F: QuantLaw,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    A: AxisName + 'static,
    P: Count + 'static,
> Module<&'a Dm<bf16, X, C, SrcS, Modulo<Symbol<A>, P>>>
    for Scale<F, Dm<f32, X, C, DstS, m![1 # 8]>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, DstS, m![1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<bf16, X, C, SrcS, Modulo<Symbol<A>, P>>,
    ) -> Self::Output {
        scale_row_bf16::<{ Tu::Sub }, F, _, _, _, _, _>(&mut device.sub, input.view())
    }
}

impl<'a, F: QuantLaw, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, A: AxisName>
    Module<&'a Dm<f32, X, C, SrcS, Symbol<A>>>
    for Scale<F, Dm<f32, X, C, DstS, m![1 # 8]>, Direct<Main>>
{
    type Output = Dm<f32, X, C, DstS, m![1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<f32, X, C, SrcS, Symbol<A>>,
    ) -> Self::Output {
        scale_row_f32::<{ Tu::Main }, F, _, _, _, _, _>(&mut device.main, input.view())
    }
}

impl<'a, F: QuantLaw, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, A: AxisName>
    Module<&'a Dm<f32, X, C, SrcS, Symbol<A>>>
    for Scale<F, Dm<f32, X, C, DstS, m![1 # 8]>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, DstS, m![1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<f32, X, C, SrcS, Symbol<A>>,
    ) -> Self::Output {
        scale_row_f32::<{ Tu::Sub }, F, _, _, _, _, _>(&mut device.sub, input.view())
    }
}

impl<
    'a,
    F: QuantLaw,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    A: AxisName,
    P: Count + 'static,
> Module<&'a Dm<f32, X, C, SrcS, Modulo<Symbol<A>, P>>>
    for Scale<F, Dm<f32, X, C, DstS, m![1 # 8]>, Direct<Main>>
{
    type Output = Dm<f32, X, C, DstS, m![1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<f32, X, C, SrcS, Modulo<Symbol<A>, P>>,
    ) -> Self::Output {
        scale_row_f32::<{ Tu::Main }, F, _, _, _, _, _>(&mut device.main, input.view())
    }
}

impl<
    'a,
    F: QuantLaw,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    A: AxisName,
    P: Count + 'static,
> Module<&'a Dm<f32, X, C, SrcS, Modulo<Symbol<A>, P>>>
    for Scale<F, Dm<f32, X, C, DstS, m![1 # 8]>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, DstS, m![1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<f32, X, C, SrcS, Modulo<Symbol<A>, P>>,
    ) -> Self::Output {
        scale_row_f32::<{ Tu::Sub }, F, _, _, _, _, _>(&mut device.sub, input.view())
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

impl<'a, F: QuantLaw, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, Lead: M, K: AxisFactor>
    Module<&'a Dm<f32, X, C, SrcS, Pair<Lead, K>>>
    for Scale<F, Dm<f32, X, C, DstS, Lead>, Direct<Main>>
{
    type Output = Dm<f32, X, C, DstS, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<f32, X, C, SrcS, Pair<Lead, K>>,
    ) -> Self::Output {
        scale_f32::<{ Tu::Main }, F, _, _, _, _, _, _>(&mut device.main, input.view())
    }
}

impl<'a, F: QuantLaw, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, Lead: M, K: AxisFactor>
    Module<&'a Dm<f32, X, C, SrcS, Pair<Lead, K>>>
    for Scale<F, Dm<f32, X, C, DstS, Lead>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, DstS, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<f32, X, C, SrcS, Pair<Lead, K>>,
    ) -> Self::Output {
        scale_f32::<{ Tu::Sub }, F, _, _, _, _, _, _>(&mut device.sub, input.view())
    }
}

impl<
    'a,
    F: QuantLaw,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    OuterK: AxisFactor,
    Lead: M,
    InnerK: AxisFactor<Axis = OuterK::Axis>,
> Module<&'a Dm<f32, X, C, SrcS, Pair<OuterK, Pair<Lead, InnerK>>>>
    for Scale<F, Dm<f32, X, C, DstS, Lead>, Direct<Main>>
{
    type Output = Dm<f32, X, C, DstS, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<f32, X, C, SrcS, Pair<OuterK, Pair<Lead, InnerK>>>,
    ) -> Self::Output {
        scale_f32_split::<{ Tu::Main }, F, _, _, _, _, _, _, _>(&mut device.main, input.view())
    }
}

impl<
    'a,
    F: QuantLaw,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    OuterK: AxisFactor,
    Lead: M,
    InnerK: AxisFactor<Axis = OuterK::Axis>,
> Module<&'a Dm<f32, X, C, SrcS, Pair<OuterK, Pair<Lead, InnerK>>>>
    for Scale<F, Dm<f32, X, C, DstS, Lead>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, DstS, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Dm<f32, X, C, SrcS, Pair<OuterK, Pair<Lead, InnerK>>>,
    ) -> Self::Output {
        scale_f32_split::<{ Tu::Sub }, F, _, _, _, _, _, _, _>(&mut device.sub, input.view())
    }
}

impl<'a, 'b, F: ScaleFormat<Code = f8e4m3>, X: M, C: M, S: M, A: AxisName, V: M>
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

impl<'a, 'b, F: ScaleFormat<Code = f8e4m3>, X: M, C: M, S: M, A: AxisName, V: M>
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

/// Encodes rows of `Chunks * Chunk` elements chunk by chunk, so a chunk's rows end up adjacent.
fn encode_chunks<
    const T: Tu,
    X: M,
    C: M,
    S: M,
    Lead: M,
    Elem: M,
    Chunks: M,
    Chunk: M + 'static,
    V: M,
>(
    tu: &mut TuContext<T>,
    input: &Dm<f32, X, C, S, Pair<Lead, Elem>>,
    scale: &VrfTensor<f32, X, C, S, V>,
) -> Dm<f8e4m3, X, C, S, Pair<Chunks, Pair<Lead, Chunk>>> {
    const {
        assert!(
            Chunks::SIZE * Chunk::SIZE == Elem::SIZE && Chunk::SIZE.is_multiple_of(8),
            "chunks must cover the elements in multiples of 8"
        );
    }
    // SAFETY: `Chunks * Chunk == Elem::SIZE` factors the innermost axis in place.
    let view = unsafe {
        input
            .view()
            .reshape::<X, C, S, m![{ Lead }, { Chunks }, { Chunk }]>()
    };
    tu.begin(view)
        .fetch::<m![{ Chunks }, { Lead }, { Chunk } / 8], m![{ Chunk } % 8]>()
        .collect::<m![{ Chunks }, { Lead }, { Chunk } / 8], m![{ Chunk } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Chunks }, { Lead }, { Chunk } / 4], m![{ Chunk } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_widen_concat::<m![{ Chunks }, { Lead }, { Chunk } / 8], m![{ Chunk } % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![{ Chunk } % 8 # 32]>()
        .commit_trim::<m![{ Chunk } % 8]>()
        .commit()
}

impl<'a, 'b, F: ScaleFormat<Code = f8e4m3>, X: M, C: M, S: M, A: AxisName, V: M>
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
            encode_f32::<{ Tu::Main }, F, X, C, S, m![1], Symbol<A>, V>(
                &mut device.main,
                view,
                scale,
            )
            .reshape()
        }
    }
}

impl<'a, 'b, F: ScaleFormat<Code = f8e4m3>, X: M, C: M, S: M, A: AxisName, V: M>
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
            encode_f32::<{ Tu::Sub }, F, X, C, S, m![1], Symbol<A>, V>(&mut device.sub, view, scale)
                .reshape()
        }
    }
}

impl<'a, 'b, F: ScaleFormat<Code = f8e4m3>, X: M, C: M, S: M, Lead: M, Inner: M + 'static, V: M>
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
        encode_f32::<{ Tu::Main }, F, _, _, _, _, _, _>(&mut device.main, input.view(), scale)
    }
}

impl<'a, 'b, F: ScaleFormat<Code = f8e4m3>, X: M, C: M, S: M, Lead: M, Inner: M + 'static, V: M>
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
        encode_f32::<{ Tu::Sub }, F, _, _, _, _, _, _>(&mut device.sub, input.view(), scale)
    }
}

fn encode_bf16<
    const T: Tu,
    F: ScaleFormat<Code = f8e4m3>,
    X: M,
    C: M,
    S: M,
    Lead: M,
    Inner: M + 'static,
    V: M,
>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, bf16, X, C, S, Pair<Lead, Inner>>,
    scale: &VrfTensor<f32, X, C, S, V>,
) -> Dm<f8e4m3, X, C, S, Pair<Lead, Inner>> {
    const {
        assert!(Inner::SIZE >= 8 && Inner::SIZE.is_multiple_of(8));
    }
    let narrow = tu
        .begin(input)
        .fetch::<
            m![{ Lead }, { Inner } / ({ Symbol<FetchWidth<Inner>> })],
            m![{ Inner } % ({ Symbol<FetchWidth<Inner>> })],
        >()
        .fetch_cast::<f32>()
        .collect::<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Lead }, { Inner } / 4], m![{ Inner } % 4]>();
    if F::RECIPROCAL {
        narrow
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_widen_concat::<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>()
            .vector_final()
            .cast::<f8e4m3, m![{ Inner } % 8 # 32]>()
            .commit_trim::<m![{ Inner } % 8]>()
            .commit()
    } else {
        narrow
            .vector_fp_div(scale)
            .vector_widen_concat::<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>()
            .vector_final()
            .cast::<f8e4m3, m![{ Inner } % 8 # 32]>()
            .commit_trim::<m![{ Inner } % 8]>()
            .commit()
    }
}

fn encode_f32<
    const T: Tu,
    F: ScaleFormat<Code = f8e4m3>,
    X: M,
    C: M,
    S: M,
    Lead: M,
    Inner: M + 'static,
    V: M,
>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, f32, X, C, S, Pair<Lead, Inner>>,
    scale: &VrfTensor<f32, X, C, S, V>,
) -> Dm<f8e4m3, X, C, S, Pair<Lead, Inner>> {
    const {
        assert!(Inner::SIZE >= 8 && Inner::SIZE.is_multiple_of(8));
    }
    let narrow = tu
        .begin(input)
        .fetch::<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>()
        .collect::<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Lead }, { Inner } / 4], m![{ Inner } % 4]>();
    if F::RECIPROCAL {
        narrow
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_widen_concat::<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>()
            .vector_final()
            .cast::<f8e4m3, m![{ Inner } % 8 # 32]>()
            .commit_trim::<m![{ Inner } % 8]>()
            .commit()
    } else {
        narrow
            .vector_fp_div(scale)
            .vector_widen_concat::<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>()
            .vector_final()
            .cast::<f8e4m3, m![{ Inner } % 8 # 32]>()
            .commit_trim::<m![{ Inner } % 8]>()
            .commit()
    }
}

fn magnitude_compact<const T: Tu, A: AxisName, X: M, C: M, S: M, Lead: M, K: M>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, bf16, X, C, S, Pair<Lead, K>>,
) -> Dm<f32, X, C, S, Lead> {
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
        assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(2));
    }
    tu.begin(input)
        .fetch::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![{ Lead }, { K } / 4], m![{ K } % 4]>()
        .vector_intra_slice_reduce::<A, Lead, m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![{ Lead } / 2], m![{ Lead } % 2 # 8]>()
        .commit_trim::<m![{ Lead } % 2]>()
        .commit()
}

fn magnitude_pair<const T: Tu, A: AxisName, X: M, C: M, S: M, Lead: M, K: M>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, bf16, X, C, S, Pair<Lead, K>>,
) -> Dm<f32, X, C, S, m![{ Lead }, 1 # 8]> {
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
    }
    tu.begin(input)
        .fetch::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![{ Lead }, { K } / 4], m![{ K } % 4]>()
        .vector_intra_slice_reduce::<A, Lead, m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn scale_amax<const T: Tu, F: QuantLaw, X: M, C: M, S: M, E: M + 'static>(
    tu: &mut TuContext<T>,
    amax: &Dm<f32, X, C, S, E>,
) -> Dm<f32, X, C, S, E> {
    const {
        assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
    }
    type FlatE<E> = m![{ Symbol<Flat<E>> }];
    // SAFETY: flattening preserves slice ownership and contiguous element order.
    let flat = unsafe { amax.view().reshape::<X, C, S, FlatE<E>>() };
    let narrow = tu
        .begin(flat)
        .fetch::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
        .collect::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ FlatE<E> } / 4], m![{ FlatE<E> } % 4]>();
    let scaled: Dm<f32, X, C, S, FlatE<E>> = match const { F::RULE } {
        ScaleRule::MulReciprocal(recip) => narrow
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), recip)
            .vector_widen_concat::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR)
            .vector_final()
            .commit_trim::<m![{ FlatE<E> } % 8]>()
            .commit(),
        ScaleRule::DivMax(max_val) => narrow
            .vector_fp_div(max_val)
            .vector_widen_concat::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR)
            .vector_final()
            .commit_trim::<m![{ FlatE<E> } % 8]>()
            .commit(),
    };
    // SAFETY: inverse of the local flattening above.
    unsafe { scaled.reshape() }
}

fn scale_bf16<
    const T: Tu,
    F: QuantLaw,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    Lead: M,
    K: AxisFactor + 'static,
>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, bf16, X, C, SrcS, Pair<Lead, K>>,
) -> Dm<f32, X, C, DstS, Lead> {
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
        assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(2));
    }
    let narrow = tu
        .begin(input)
        .fetch::<
            m![{ Lead }, { K } / ({ Symbol<FetchWidth<K>> })],
            m![{ K } % ({ Symbol<FetchWidth<K>> })],
        >()
        .fetch_cast::<f32>()
        .collect::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![{ Lead }, { K } / 4], m![{ K } % 4]>();
    let reduced = match const { F::RULE } {
        ScaleRule::MulReciprocal(recip) => narrow
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), recip)
            .vector_intra_slice_reduce::<<K as AxisFactor>::Axis, Lead, m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR),
        ScaleRule::DivMax(max_val) => narrow
            .vector_intra_slice_reduce::<<K as AxisFactor>::Axis, Lead, m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_fp_div(max_val)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR),
    };
    if const { SrcS::MAP.eq(DstS::MAP) } {
        let out: Dm<f32, X, C, SrcS, Lead> = reduced
            .vector_final()
            .transpose::<m![{ Lead } / 2], m![{ Lead } % 2 # 8]>()
            .commit_trim::<m![{ Lead } % 2]>()
            .commit();
        // SAFETY: SrcS and DstS are verified identical above.
        unsafe { out.reshape() }
    } else {
        reduced
            .vector_inter_slice_reduce::<DstS, Lead>(InterSliceReduceOpF32::Max)
            .vector_final()
            .transpose::<m![{ Lead } / 2], m![{ Lead } % 2 # 8]>()
            .commit_trim::<m![{ Lead } % 2]>()
            .commit()
    }
}

fn scale_f32<
    const T: Tu,
    F: QuantLaw,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    Lead: M,
    K: AxisFactor,
>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, f32, X, C, SrcS, Pair<Lead, K>>,
) -> Dm<f32, X, C, DstS, Lead> {
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
        assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(2));
    }
    let narrow = tu
        .begin(input)
        .fetch::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .collect::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![{ Lead }, { K } / 4], m![{ K } % 4]>();
    let reduced = match const { F::RULE } {
        ScaleRule::MulReciprocal(recip) => narrow
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), recip)
            .vector_intra_slice_reduce::<<K as AxisFactor>::Axis, Lead, m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR),
        ScaleRule::DivMax(max_val) => narrow
            .vector_intra_slice_reduce::<<K as AxisFactor>::Axis, Lead, m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_fp_div(max_val)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR),
    };
    if const { SrcS::MAP.eq(DstS::MAP) } {
        let out: Dm<f32, X, C, SrcS, Lead> = reduced
            .vector_final()
            .transpose::<m![{ Lead } / 2], m![{ Lead } % 2 # 8]>()
            .commit_trim::<m![{ Lead } % 2]>()
            .commit();
        // SAFETY: SrcS and DstS are verified identical above.
        unsafe { out.reshape() }
    } else {
        reduced
            .vector_inter_slice_reduce::<DstS, Lead>(InterSliceReduceOpF32::Max)
            .vector_final()
            .transpose::<m![{ Lead } / 2], m![{ Lead } % 2 # 8]>()
            .commit_trim::<m![{ Lead } % 2]>()
            .commit()
    }
}

fn scale_f32_split<
    const T: Tu,
    F: QuantLaw,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    OuterK: AxisFactor,
    Lead: M,
    InnerK: AxisFactor<Axis = OuterK::Axis>,
>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, f32, X, C, SrcS, Pair<OuterK, Pair<Lead, InnerK>>>,
) -> Dm<f32, X, C, DstS, Lead> {
    const {
        assert!(OuterK::SIZE > 0);
        assert!(InnerK::SIZE > 0 && InnerK::SIZE.is_multiple_of(8));
        assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(2));
    }
    let narrow = tu
        .begin(input)
        .fetch::<m![{ OuterK }, { Lead }, { InnerK } / 8], m![{ InnerK } % 8]>()
        .collect::<m![{ OuterK }, { Lead }, { InnerK } / 8], m![{ InnerK } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![{ OuterK }, { Lead }, { InnerK } / 4], m![{ InnerK } % 4]>();
    let reduced = match const { F::RULE } {
        ScaleRule::MulReciprocal(recip) => narrow
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), recip)
            .vector_intra_slice_reduce::<<OuterK as AxisFactor>::Axis, Lead, m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR),
        ScaleRule::DivMax(max_val) => narrow
            .vector_intra_slice_reduce::<<OuterK as AxisFactor>::Axis, Lead, m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_fp_div(max_val)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR),
    };
    if const { SrcS::MAP.eq(DstS::MAP) } {
        let out: Dm<f32, X, C, SrcS, Lead> = reduced
            .vector_final()
            .transpose::<m![{ Lead } / 2], m![{ Lead } % 2 # 8]>()
            .commit_trim::<m![{ Lead } % 2]>()
            .commit();
        // SAFETY: SrcS and DstS are verified identical above.
        unsafe { out.reshape() }
    } else {
        reduced
            .vector_inter_slice_reduce::<DstS, Lead>(InterSliceReduceOpF32::Max)
            .vector_final()
            .transpose::<m![{ Lead } / 2], m![{ Lead } % 2 # 8]>()
            .commit_trim::<m![{ Lead } % 2]>()
            .commit()
    }
}

fn scale_row_bf16<
    const T: Tu,
    F: QuantLaw,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    K: AxisFactor + 'static,
>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, bf16, X, C, SrcS, K>,
) -> Dm<f32, X, C, DstS, m![1 # 8]> {
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
    }
    let narrow = tu
        .begin(input)
        .fetch::<m![{ K } / ({ Symbol<FetchWidth<K>> })], m![{ K } % ({ Symbol<FetchWidth<K>> })]>()
        .fetch_cast::<f32>()
        .collect::<m![{ K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![{ K } / 4], m![{ K } % 4]>();
    let reduced = match const { F::RULE } {
        ScaleRule::MulReciprocal(recip) => narrow
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), recip)
            .vector_intra_slice_reduce::<<K as AxisFactor>::Axis, m![1], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR),
        ScaleRule::DivMax(max_val) => narrow
            .vector_intra_slice_reduce::<<K as AxisFactor>::Axis, m![1], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_fp_div(max_val)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR),
    };
    if const { SrcS::MAP.eq(DstS::MAP) } {
        let out: Dm<f32, X, C, SrcS, m![1 # 8]> =
            reduced.vector_final().commit_trim::<m![1 # 8]>().commit();
        // SAFETY: SrcS and DstS are verified identical above.
        unsafe { out.reshape() }
    } else {
        reduced
            .vector_inter_slice_reduce::<DstS, m![1]>(InterSliceReduceOpF32::Max)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    }
}

fn scale_row_f32<
    const T: Tu,
    F: QuantLaw,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    K: AxisFactor,
>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, f32, X, C, SrcS, K>,
) -> Dm<f32, X, C, DstS, m![1 # 8]> {
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
    }
    let narrow = tu
        .begin(input)
        .fetch::<m![{ K } / 8], m![{ K } % 8]>()
        .collect::<m![{ K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![{ K } / 4], m![{ K } % 4]>();
    let reduced = match const { F::RULE } {
        ScaleRule::MulReciprocal(recip) => narrow
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), recip)
            .vector_intra_slice_reduce::<<K as AxisFactor>::Axis, m![1], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR),
        ScaleRule::DivMax(max_val) => narrow
            .vector_intra_slice_reduce::<<K as AxisFactor>::Axis, m![1], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_fp_div(max_val)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR),
    };
    if const { SrcS::MAP.eq(DstS::MAP) } {
        let out: Dm<f32, X, C, SrcS, m![1 # 8]> =
            reduced.vector_final().commit_trim::<m![1 # 8]>().commit();
        // SAFETY: SrcS and DstS are verified identical above.
        unsafe { out.reshape() }
    } else {
        reduced
            .vector_inter_slice_reduce::<DstS, m![1]>(InterSliceReduceOpF32::Max)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    }
}
