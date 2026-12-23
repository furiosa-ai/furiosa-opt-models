//! Atomic reductions (`Sum`, `Max`) and inclusive prefix scan (`PrefixSum`) over named axis `A`.

use core::any::type_name;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::describe::{Describe, OpDesc, Param, UnitTag};
use crate::ops::method::{Direct, Main, Sub, Target};
use crate::ops::pointwise::{
    Flat, Float,
    add::{Add, Term},
};
use crate::tensor::describe::TensorDesc;
use crate::tensor::map::ConstMapping;

const INTER_SLICE_VRF_MAX: usize = 48;
const INTER_SLICE_MAX_ELEMS: usize = INTER_SLICE_VRF_MAX * 8;

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

axes![Scan4 = 4, Scan8Out = 8, Scan8 = 8, Scan32 = 32];

/// Reduction summing elements along named axis `A` into destination layout `Dst`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Sum<A, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (A, Dst, Exec)>);

impl<A, Dst, Exec> Sum<A, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Reduction taking the maximum along named axis `A` into destination layout `Dst`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Max<A, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (A, Dst, Exec)>);

impl<A, Dst, Exec> Max<A, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Inclusive prefix sum along named axis `A` into destination layout `Dst`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct PrefixSum<A, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (A, Dst, Exec)>);

impl<A, Dst, Exec> PrefixSum<A, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

#[derive(Clone, Debug)]
struct ReduceChunk<E>(PhantomData<E>);

impl<E: M + 'static> AxisName for ReduceChunk<E> {
    const NAME: Ident = Ident::new("ReduceChunk");
    const SIZE: usize = {
        let chunk = slice_chunk(E::SIZE);
        assert!(
            chunk > 0 && chunk <= INTER_SLICE_MAX_ELEMS && chunk.is_multiple_of(8),
            "inter-slice reduction requires an 8-aligned VRF chunk <= 384"
        );
        chunk
    };
}

#[derive(Clone, Debug)]
struct ReduceChunks<E>(PhantomData<E>);

impl<E: M + 'static> AxisName for ReduceChunks<E> {
    const NAME: Ident = Ident::new("ReduceChunks");
    const SIZE: usize = E::SIZE / ReduceChunk::<E>::SIZE;
}

trait ScanScalar: MaterializableScalar + Copy {
    fn step<X: M, C: M, S: M, Lead: M>(
        main: &mut TuContext<{ Tu::Main }>,
        prev: DmTensorView<'_, Self, X, C, S, m![{ Lead }, 1 # 8]>,
        next: DmTensorView<'_, Self, X, C, S, m![{ Lead }, 1 # 8]>,
        dst: DmTensorViewMut<'_, Self, X, C, S, m![{ Lead }, 1 # 8]>,
    );

    fn scan_1d<A: AxisName, X: M, C: M, S: M>(
        main: &mut TuContext<{ Tu::Main }>,
        input: &Dm<Self, X, C, S, Symbol<A>>,
    ) -> Dm<Self, X, C, S, Symbol<A>> {
        // SAFETY: unit leading factor preserves slice ownership and element order.
        let view = unsafe { input.view().reshape::<X, C, S, m![1, A]>() };
        // SAFETY: inverse of the unit leading factor above.
        unsafe { prefix_nd::<Self, A, X, C, S, m![1]>(main, view).reshape() }
    }
}

impl ScanScalar for f32 {
    fn step<X: M, C: M, S: M, Lead: M>(
        main: &mut TuContext<{ Tu::Main }>,
        prev: DmTensorView<'_, Self, X, C, S, m![{ Lead }, 1 # 8]>,
        next: DmTensorView<'_, Self, X, C, S, m![{ Lead }, 1 # 8]>,
        dst: DmTensorViewMut<'_, Self, X, C, S, m![{ Lead }, 1 # 8]>,
    ) {
        main.begin_interleaved::<Term, _, _, _, _, _>(prev, next)
            .fetch::<m![{ Lead }, Term], m![1 # 8]>()
            .collect::<m![{ Lead }, Term], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, Lead>()
            .vector_clip_zip(ClipBinaryOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit_view(dst);
    }
}

impl ScanScalar for i32 {
    fn step<X: M, C: M, S: M, Lead: M>(
        main: &mut TuContext<{ Tu::Main }>,
        prev: DmTensorView<'_, Self, X, C, S, m![{ Lead }, 1 # 8]>,
        next: DmTensorView<'_, Self, X, C, S, m![{ Lead }, 1 # 8]>,
        dst: DmTensorViewMut<'_, Self, X, C, S, m![{ Lead }, 1 # 8]>,
    ) {
        main.begin_interleaved::<Term, _, _, _, _, _>(prev, next)
            .fetch::<m![{ Lead }, Term], m![1 # 8]>()
            .collect::<m![{ Lead }, Term], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, Lead>()
            .vector_fxp_zip(FxpBinaryOp::AddFxp)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit_view(dst);
    }

    fn scan_1d<A: AxisName, X: M, C: M, S: M>(
        main: &mut TuContext<{ Tu::Main }>,
        input: &Dm<Self, X, C, S, Symbol<A>>,
    ) -> Dm<Self, X, C, S, Symbol<A>> {
        scan_i32(main, input.view())
    }
}

impl<'a, A: AxisName, D: Float, X: M, C: M, S: M> Module<&'a Dm<D, X, C, S, Symbol<A>>>
    for Sum<A, Dm<f32, X, C, S, m![1 # 8]>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, m![1 # 8]>;

    fn forward(&self, device: &mut Device, x: &'a Dm<D, X, C, S, Symbol<A>>) -> Self::Output {
        intra_1d::<D, A, _, _, _>(&mut device.main, x, IntraSliceReduceOpF32::Add)
    }
}

impl<'a, A: AxisName, D: Float, X: M, C: M, S: M, Lead: M>
    Module<&'a Dm<D, X, C, S, Pair<Lead, Symbol<A>>>>
    for Sum<A, Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        x: &'a Dm<D, X, C, S, Pair<Lead, Symbol<A>>>,
    ) -> Self::Output {
        intra_nd::<D, A, _, _, _, _, _>(&mut device.main, x.view(), IntraSliceReduceOpF32::Add)
    }
}

impl<'a, A: AxisName, P: Count, D: Float, X: M, C: M, S: M, Lead: M>
    Module<&'a Dm<D, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>>
    for Sum<A, Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        x: &'a Dm<D, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>,
    ) -> Self::Output {
        intra_nd::<D, A, _, _, _, _, _>(&mut device.main, x.view(), IntraSliceReduceOpF32::Add)
    }
}

impl<'a, A: AxisName, D: Float, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, E: M + 'static>
    Module<&'a Dm<D, X, C, SrcS, E>> for Sum<A, Dm<f32, X, C, DstS, E>, Direct<Main>>
{
    type Output = Dm<f32, X, C, DstS, E>;

    fn forward(&self, device: &mut Device, x: &'a Dm<D, X, C, SrcS, E>) -> Self::Output {
        inter_f32::<{ Tu::Main }, A, _, _, _, _, _, _>(
            &mut device.main,
            x,
            InterSliceReduceOpF32::Add,
        )
    }
}

impl<'a, 'b, A: AxisName, X: M, SrcC: ConstMapping, DstC: ConstMapping, S: M, E: M + 'static>
    Module<(&'a Dm<f32, X, SrcC, S, E>, &'b Dm<f32, X, SrcC, S, E>)>
    for Sum<A, Dm<f32, X, DstC, S, E>, Direct<Main>>
{
    type Output = Dm<f32, X, DstC, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a Dm<f32, X, SrcC, S, E>, &'b Dm<f32, X, SrcC, S, E>),
    ) -> Self::Output {
        binary_reduce::<{ Tu::Main }, A, _, _, _, _, _>(
            &mut device.main,
            lhs,
            rhs,
            ClipBinaryOpF32::Add,
        )
    }
}

impl<'a, 'b, A: AxisName, X: M, SrcC: ConstMapping, DstC: ConstMapping, S: M, E: M + 'static>
    Module<(&'a Dm<f32, X, SrcC, S, E>, &'b Dm<f32, X, SrcC, S, E>)>
    for Sum<A, Dm<f32, X, DstC, S, E>, Direct<Sub>>
{
    type Output = Dm<f32, X, DstC, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a Dm<f32, X, SrcC, S, E>, &'b Dm<f32, X, SrcC, S, E>),
    ) -> Self::Output {
        binary_reduce::<{ Tu::Sub }, A, _, _, _, _, _>(
            &mut device.sub,
            lhs,
            rhs,
            ClipBinaryOpF32::Add,
        )
    }
}

impl<'a, 'b, A: AxisName, X: M, SrcC: ConstMapping, DstC: ConstMapping, S: M, E: M + 'static>
    Module<(&'a Dm<bf16, X, SrcC, S, E>, &'b Dm<bf16, X, SrcC, S, E>)>
    for Sum<A, Dm<bf16, X, DstC, S, E>, Direct<Main>>
{
    type Output = Dm<bf16, X, DstC, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a Dm<bf16, X, SrcC, S, E>, &'b Dm<bf16, X, SrcC, S, E>),
    ) -> Self::Output {
        const {
            assert!(
                SrcC::MAP.reduces_only_axis(DstC::MAP, type_name::<A>()),
                "binary cluster Sum must reduce only the named axis A"
            );
        }
        let sum = Module::forward(
            &Target::<Add, Dm<bf16, X, SrcC, S, E>, Direct<Main>>::new(Add),
            device,
            (lhs, rhs),
        );
        // SAFETY: validated SrcC -> DstC preserves physical cluster count.
        unsafe { sum.reshape() }
    }
}

impl<'a, 'b, A: AxisName, X: M, SrcC: ConstMapping, DstC: ConstMapping, S: M, E: M + 'static>
    Module<(&'a Dm<bf16, X, SrcC, S, E>, &'b Dm<bf16, X, SrcC, S, E>)>
    for Sum<A, Dm<bf16, X, DstC, S, E>, Direct<Sub>>
{
    type Output = Dm<bf16, X, DstC, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a Dm<bf16, X, SrcC, S, E>, &'b Dm<bf16, X, SrcC, S, E>),
    ) -> Self::Output {
        const {
            assert!(
                SrcC::MAP.reduces_only_axis(DstC::MAP, type_name::<A>()),
                "binary cluster Sum must reduce only the named axis A"
            );
        }
        let sum = Module::forward(
            &Target::<Add, Dm<bf16, X, SrcC, S, E>, Direct<Sub>>::default(),
            device,
            (lhs, rhs),
        );
        // SAFETY: validated SrcC -> DstC preserves physical cluster count.
        unsafe { sum.reshape() }
    }
}

impl<'a, A: AxisName, D: Float, X: M, C: M, S: M> Module<&'a Dm<D, X, C, S, Symbol<A>>>
    for Max<A, Dm<f32, X, C, S, m![1 # 8]>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, m![1 # 8]>;

    fn forward(&self, device: &mut Device, x: &'a Dm<D, X, C, S, Symbol<A>>) -> Self::Output {
        intra_1d::<D, A, _, _, _>(&mut device.main, x, IntraSliceReduceOpF32::Max)
    }
}

impl<'a, A: AxisName, D: Float, X: M, C: M, S: M, Lead: M>
    Module<&'a Dm<D, X, C, S, Pair<Lead, Symbol<A>>>>
    for Max<A, Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        x: &'a Dm<D, X, C, S, Pair<Lead, Symbol<A>>>,
    ) -> Self::Output {
        intra_nd::<D, A, _, _, _, _, _>(&mut device.main, x.view(), IntraSliceReduceOpF32::Max)
    }
}

impl<'a, A: AxisName, D: Float, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, E: M + 'static>
    Module<&'a Dm<D, X, C, SrcS, E>> for Max<A, Dm<f32, X, C, DstS, E>, Direct<Main>>
{
    type Output = Dm<f32, X, C, DstS, E>;

    fn forward(&self, device: &mut Device, x: &'a Dm<D, X, C, SrcS, E>) -> Self::Output {
        inter_f32::<{ Tu::Main }, A, _, _, _, _, _, _>(
            &mut device.main,
            x,
            InterSliceReduceOpF32::Max,
        )
    }
}

impl<'a, A: AxisName, D: Float, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, E: M + 'static>
    Module<&'a Dm<D, X, C, SrcS, E>> for Max<A, Dm<f32, X, C, DstS, E>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, DstS, E>;

    fn forward(&self, device: &mut Device, x: &'a Dm<D, X, C, SrcS, E>) -> Self::Output {
        inter_f32::<{ Tu::Sub }, A, _, _, _, _, _, _>(
            &mut device.sub,
            x,
            InterSliceReduceOpF32::Max,
        )
    }
}

impl<'a, 'b, A: AxisName, X: M, SrcC: ConstMapping, DstC: ConstMapping, S: M, E: M + 'static>
    Module<(&'a Dm<f32, X, SrcC, S, E>, &'b Dm<f32, X, SrcC, S, E>)>
    for Max<A, Dm<f32, X, DstC, S, E>, Direct<Main>>
{
    type Output = Dm<f32, X, DstC, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a Dm<f32, X, SrcC, S, E>, &'b Dm<f32, X, SrcC, S, E>),
    ) -> Self::Output {
        binary_reduce::<{ Tu::Main }, A, _, _, _, _, _>(
            &mut device.main,
            lhs,
            rhs,
            ClipBinaryOpF32::Max,
        )
    }
}

impl<'a, 'b, A: AxisName, X: M, SrcC: ConstMapping, DstC: ConstMapping, S: M, E: M + 'static>
    Module<(&'a Dm<f32, X, SrcC, S, E>, &'b Dm<f32, X, SrcC, S, E>)>
    for Max<A, Dm<f32, X, DstC, S, E>, Direct<Sub>>
{
    type Output = Dm<f32, X, DstC, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a Dm<f32, X, SrcC, S, E>, &'b Dm<f32, X, SrcC, S, E>),
    ) -> Self::Output {
        binary_reduce::<{ Tu::Sub }, A, _, _, _, _, _>(
            &mut device.sub,
            lhs,
            rhs,
            ClipBinaryOpF32::Max,
        )
    }
}

impl<'a, A: AxisName, X: M, C: M, S: M> Module<&'a Dm<i32, X, C, S, Symbol<A>>>
    for Max<A, Dm<i32, X, C, S, m![1 # 8]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, m![1 # 8]>;

    fn forward(&self, device: &mut Device, x: &'a Dm<i32, X, C, S, Symbol<A>>) -> Self::Output {
        // SAFETY: prepending a unit leading axis preserves slice ownership and element order.
        let view = unsafe { x.view().reshape::<X, C, S, m![1, A]>() };
        // SAFETY: inverse of the unit leading axis above.
        unsafe {
            intra_i32::<A, X, C, S, m![1], Symbol<A>>(
                &mut device.main,
                view,
                IntraSliceReduceOpI32::Max,
            )
            .reshape()
        }
    }
}

impl<'a, A: AxisName, X: M, C: M, S: M, Lead: M> Module<&'a Dm<i32, X, C, S, Pair<Lead, Symbol<A>>>>
    for Max<A, Dm<i32, X, C, S, m![{ Lead }, 1 # 8]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, m![{ Lead }, 1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        x: &'a Dm<i32, X, C, S, Pair<Lead, Symbol<A>>>,
    ) -> Self::Output {
        intra_i32::<A, _, _, _, _, _>(&mut device.main, x.view(), IntraSliceReduceOpI32::Max)
    }
}

impl<'a, A: AxisName, P: Count, X: M, C: M, S: M, Lead: M>
    Module<&'a Dm<i32, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>>
    for Max<A, Dm<i32, X, C, S, m![{ Lead }, 1 # 8]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, m![{ Lead }, 1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        x: &'a Dm<i32, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>,
    ) -> Self::Output {
        intra_i32::<A, _, _, _, _, _>(&mut device.main, x.view(), IntraSliceReduceOpI32::Max)
    }
}

impl<'a, A: AxisName, X: M, C: M, S: M, Lead: M> Module<&'a Dm<i32, X, C, S, Pair<Lead, Symbol<A>>>>
    for Max<A, Dm<i32, X, C, S, Lead>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        x: &'a Dm<i32, X, C, S, Pair<Lead, Symbol<A>>>,
    ) -> Self::Output {
        compact_i32::<A, _, _, _, _, _>(&mut device.main, x.view(), IntraSliceReduceOpI32::Max)
    }
}

impl<'a, A: AxisName, P: Count, X: M, C: M, S: M, Lead: M>
    Module<&'a Dm<i32, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>>
    for Max<A, Dm<i32, X, C, S, Lead>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, Lead>;

    fn forward(
        &self,
        device: &mut Device,
        x: &'a Dm<i32, X, C, S, Pair<Lead, Modulo<Symbol<A>, P>>>,
    ) -> Self::Output {
        compact_i32::<A, _, _, _, _, _>(&mut device.main, x.view(), IntraSliceReduceOpI32::Max)
    }
}

impl<'a, A: AxisName, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, E: M + 'static>
    Module<&'a Dm<i32, X, C, SrcS, E>> for Max<A, Dm<i32, X, C, DstS, E>, Direct<Main>>
{
    type Output = Dm<i32, X, C, DstS, E>;

    fn forward(&self, device: &mut Device, x: &'a Dm<i32, X, C, SrcS, E>) -> Self::Output {
        inter_i32::<A, _, _, _, _, _>(&mut device.main, x, InterSliceReduceOpI32::Max)
    }
}

impl<'a, T: ScanScalar, A: AxisName, X: M, C: M, S: M> Module<&'a Dm<T, X, C, S, Symbol<A>>>
    for PrefixSum<A, Dm<T, X, C, S, Symbol<A>>, Direct<Main>>
{
    type Output = Dm<T, X, C, S, Symbol<A>>;

    fn forward(&self, device: &mut Device, x: &'a Dm<T, X, C, S, Symbol<A>>) -> Self::Output {
        T::scan_1d(&mut device.main, x)
    }
}

impl<'a, T: ScanScalar, A: AxisName, X: M, C: M, S: M, Lead: M>
    Module<&'a Dm<T, X, C, S, Pair<Lead, Symbol<A>>>>
    for PrefixSum<A, Dm<T, X, C, S, Pair<Lead, Symbol<A>>>, Direct<Main>>
{
    type Output = Dm<T, X, C, S, Pair<Lead, Symbol<A>>>;

    fn forward(
        &self,
        device: &mut Device,
        x: &'a Dm<T, X, C, S, Pair<Lead, Symbol<A>>>,
    ) -> Self::Output {
        prefix_nd::<T, A, X, C, S, Lead>(&mut device.main, x.view())
    }
}

impl<Ax: AxisName, Dst: TensorDesc, U: UnitTag, A> Describe<A> for Sum<Ax, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        OpDesc::direct::<Dst, U>("Sum", vec![Param::axis::<Ax>()])
    }
}

impl<Ax: AxisName, Dst: TensorDesc, U: UnitTag, A> Describe<A> for Max<Ax, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        OpDesc::direct::<Dst, U>("Max", vec![Param::axis::<Ax>()])
    }
}

impl<Ax: AxisName, Dst: TensorDesc, U: UnitTag, A> Describe<A> for PrefixSum<Ax, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        OpDesc::direct::<Dst, U>("PrefixSum", vec![Param::axis::<Ax>()])
    }
}

fn intra_nd<D: Float, A: AxisName, X: M, C: M, S: M, Lead: M, K: M>(
    main: &mut TuContext<{ Tu::Main }>,
    input: DmTensorView<'_, D, X, C, S, Pair<Lead, K>>,
    op: IntraSliceReduceOpF32,
) -> Dm<f32, X, C, S, m![{ Lead }, 1 # 8]> {
    const { assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8)) };
    main.begin(input)
        .fetch::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Lead }, { K } / 4], m![{ K } % 4]>()
        .vector_intra_slice_reduce::<A, Lead, m![1 # 4]>(op)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn intra_1d<D: Float, A: AxisName, X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    input: &Dm<D, X, C, S, Symbol<A>>,
    op: IntraSliceReduceOpF32,
) -> Dm<f32, X, C, S, m![1 # 8]> {
    // SAFETY: prepending a unit leading axis preserves slice ownership and element order.
    let view = unsafe { input.view().reshape::<X, C, S, m![1, A]>() };
    // SAFETY: inverse of the unit leading axis above.
    unsafe { intra_nd::<D, A, X, C, S, m![1], Symbol<A>>(main, view, op).reshape() }
}

fn intra_i32<A: AxisName, X: M, C: M, S: M, Lead: M, K: M>(
    main: &mut TuContext<{ Tu::Main }>,
    input: DmTensorView<'_, i32, X, C, S, Pair<Lead, K>>,
    op: IntraSliceReduceOpI32,
) -> Dm<i32, X, C, S, m![{ Lead }, 1 # 8]> {
    const { assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8)) };
    main.begin(input)
        .fetch::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .collect::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Lead }, { K } / 4], m![{ K } % 4]>()
        .vector_intra_slice_reduce::<A, Lead, m![1 # 4]>(op)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn compact_i32<A: AxisName, X: M, C: M, S: M, Lead: M, K: M>(
    main: &mut TuContext<{ Tu::Main }>,
    input: DmTensorView<'_, i32, X, C, S, Pair<Lead, K>>,
    op: IntraSliceReduceOpI32,
) -> Dm<i32, X, C, S, Lead> {
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
        assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(8));
    }
    main.begin(input)
        .fetch::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .collect::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Lead }, { K } / 4], m![{ K } % 4]>()
        .vector_intra_slice_reduce::<A, Lead, m![1 # 4]>(op)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![{ Lead } / 2], m![{ Lead } % 2 # 8]>()
        .commit_trim::<m![{ Lead } % 2]>()
        .commit()
}

const fn slice_chunk(size: usize) -> usize {
    if size == 0 || !size.is_multiple_of(8) {
        return 0;
    }
    if size <= INTER_SLICE_MAX_ELEMS {
        return size;
    }
    let mut chunk = INTER_SLICE_MAX_ELEMS;
    while chunk >= 8 {
        if size.is_multiple_of(chunk) {
            return chunk;
        }
        chunk -= 8;
    }
    0
}

fn inter_i32<A: AxisName, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, E: M + 'static>(
    main: &mut TuContext<{ Tu::Main }>,
    input: &Dm<i32, X, C, SrcS, E>,
    op: InterSliceReduceOpI32,
) -> Dm<i32, X, C, DstS, E> {
    const {
        assert!(SrcS::SIZE > 0 && DstS::SIZE > 0);
        assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        assert!(
            slice_chunk(E::SIZE) > 0,
            "inter-slice reduction requires an 8-aligned VRF chunk <= 384"
        );
        assert!(
            SrcS::MAP.reduces_only_axis(DstS::MAP, type_name::<A>()),
            "inter-slice reduction must reduce only the named axis A"
        );
    }
    if const { E::SIZE <= INTER_SLICE_MAX_ELEMS } {
        return main
            .begin(input.view())
            .fetch::<m![{ E } / 8], m![{ E } % 8]>()
            .collect::<m![{ E } / 8], m![{ E } % 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<DstS, m![{ E } / 8]>(op)
            .vector_final()
            .commit_trim::<m![{ E } % 8]>()
            .commit();
    }
    type Chunks<E> = Symbol<ReduceChunks<E>>;
    type Chunk<E> = Symbol<ReduceChunk<E>>;
    type SrcChunk<E> = m![{ Chunks<E> } = 1 # ({ Chunks<E> }), { Chunk<E> }];
    type DstChunk<E> = m![{ Chunks<E> } = 1 #{!} ({ Chunks<E> }), { Chunk<E> }];

    // SAFETY: `ReduceChunks * ReduceChunk == E::SIZE`, preserving slice ownership and order.
    let src_tiled = unsafe {
        input
            .view()
            .reshape::<X, C, SrcS, m![{ Chunks<E> }, { Chunk<E> }]>()
    };
    let mut out: Dm<i32, X, C, DstS, m![{ Chunks<E> }, { Chunk<E> }]> = DmTensor::new();
    for i in 0..const { ReduceChunks::<E>::SIZE } {
        let src_tile = src_tiled.clone().tile::<Chunks<E>, 1, SrcChunk<E>>(i);
        let dst_tile = out.view_mut().tile::<Chunks<E>, 1, DstChunk<E>>(i);
        main.begin(src_tile)
            .fetch::<m![{ Chunk<E> } / 8], m![{ Chunk<E> } % 8]>()
            .collect::<m![{ Chunk<E> } / 8], m![{ Chunk<E> } % 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<DstS, m![{ Chunk<E> } / 8]>(op)
            .vector_final()
            .commit_trim::<m![{ Chunk<E> } % 8]>()
            .commit_view(dst_tile);
    }
    // SAFETY: inverse of `ReduceChunks * ReduceChunk == E::SIZE`.
    unsafe { out.reshape() }
}

fn inter_f32<
    const T: Tu,
    A: AxisName,
    D: Float,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    E: M + 'static,
>(
    tu: &mut TuContext<T>,
    input: &Dm<D, X, C, SrcS, E>,
    op: InterSliceReduceOpF32,
) -> Dm<f32, X, C, DstS, E> {
    const {
        assert!(SrcS::SIZE > 0 && DstS::SIZE > 0);
        assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        assert!(
            slice_chunk(E::SIZE) > 0,
            "inter-slice reduction requires an 8-aligned VRF chunk <= 384"
        );
        assert!(
            SrcS::MAP.reduces_only_axis(DstS::MAP, type_name::<A>()),
            "inter-slice reduction must reduce only the named axis A"
        );
    }
    if const { E::SIZE <= INTER_SLICE_MAX_ELEMS } {
        return tu
            .begin(input.view())
            .fetch::<m![{ E } / 8], m![{ E } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ E } / 8], m![{ E } % 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<DstS, m![{ E } / 8]>(op)
            .vector_final()
            .commit_trim::<m![{ E } % 8]>()
            .commit();
    }
    type Chunks<E> = Symbol<ReduceChunks<E>>;
    type Chunk<E> = Symbol<ReduceChunk<E>>;
    type SrcChunk<E> = m![{ Chunks<E> } = 1 # ({ Chunks<E> }), { Chunk<E> }];
    type DstChunk<E> = m![{ Chunks<E> } = 1 #{!} ({ Chunks<E> }), { Chunk<E> }];

    // SAFETY: `ReduceChunks * ReduceChunk == E::SIZE`, preserving slice ownership and order.
    let src_tiled = unsafe {
        input
            .view()
            .reshape::<X, C, SrcS, m![{ Chunks<E> }, { Chunk<E> }]>()
    };
    let mut out: Dm<f32, X, C, DstS, m![{ Chunks<E> }, { Chunk<E> }]> = DmTensor::new();
    for i in 0..const { ReduceChunks::<E>::SIZE } {
        let src_tile = src_tiled.clone().tile::<Chunks<E>, 1, SrcChunk<E>>(i);
        let dst_tile = out.view_mut().tile::<Chunks<E>, 1, DstChunk<E>>(i);
        tu.begin(src_tile)
            .fetch::<m![{ Chunk<E> } / 8], m![{ Chunk<E> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Chunk<E> } / 8], m![{ Chunk<E> } % 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<DstS, m![{ Chunk<E> } / 8]>(op)
            .vector_final()
            .commit_trim::<m![{ Chunk<E> } % 8]>()
            .commit_view(dst_tile);
    }
    // SAFETY: inverse of `ReduceChunks * ReduceChunk == E::SIZE`.
    unsafe { out.reshape() }
}

fn binary_reduce<
    const T: Tu,
    A: AxisName,
    X: M,
    SrcC: ConstMapping,
    DstC: ConstMapping,
    S: M,
    E: M + 'static,
>(
    tu: &mut TuContext<T>,
    lhs: &Dm<f32, X, SrcC, S, E>,
    rhs: &Dm<f32, X, SrcC, S, E>,
    op: ClipBinaryOpF32,
) -> Dm<f32, X, DstC, S, E> {
    const {
        assert!(
            E::SIZE > 0 && E::SIZE.is_multiple_of(8),
            "binary reduction requires a positive multiple of 8 elements per slice"
        );
        assert!(
            SrcC::MAP.eq(DstC::MAP)
                || (SrcC::SIZE == DstC::SIZE
                    && SrcC::MAP.reduces_only_axis(DstC::MAP, type_name::<A>())),
            "binary reduction cluster must match source or reduce only axis A"
        );
    }
    type Elements<E> = m![{ Symbol<Flat<E>> }];
    // SAFETY: flattening preserves cluster/slice ownership and contiguous element order.
    let left = unsafe { lhs.view().reshape::<X, SrcC, S, Elements<E>>() };
    let right = unsafe { rhs.view().reshape::<X, SrcC, S, Elements<E>>() };
    let out: Dm<f32, X, SrcC, S, Elements<E>> = tu
        .begin_interleaved::<Term, _, _, _, _, _>(left, right)
        .fetch::<m![{ Elements<E> } / 8, Term], m![{ Elements<E> } % 8]>()
        .collect::<m![{ Elements<E> } / 8, Term], m![{ Elements<E> } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ Elements<E> } / 8]>()
        .vector_clip_zip(op)
        .vector_final()
        .commit_trim::<m![{ Elements<E> } % 8]>()
        .commit();
    // SAFETY: inverse of flattening; validated SrcC -> DstC preserves physical cluster count.
    unsafe { out.reshape() }
}

fn zip_i32<X: M, C: M, S: M, E: M + 'static>(
    main: &mut TuContext<{ Tu::Main }>,
    a: DmTensorView<'_, i32, X, C, S, E>,
    b: DmTensorView<'_, i32, X, C, S, E>,
    op: FxpBinaryOp,
) -> Dm<i32, X, C, S, E> {
    type F<E> = m![{ Symbol<Flat<E>> }];
    // SAFETY: flattening preserves slice ownership and contiguous element order.
    let fa = unsafe { a.reshape::<X, C, S, F<E>>() };
    let fb = unsafe { b.reshape::<X, C, S, F<E>>() };
    let out: Dm<i32, X, C, S, F<E>> = main
        .begin_interleaved::<Term, _, _, _, _, _>(fa, fb)
        .fetch::<m![{ F<E> } / 8, Term], m![{ F<E> } % 8]>()
        .collect::<m![{ F<E> } / 8, Term], m![{ F<E> } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ F<E> } / 8]>()
        .vector_fxp_zip(op)
        .vector_final()
        .commit_trim::<m![{ F<E> } % 8]>()
        .commit();
    // SAFETY: inverse of flattening above.
    unsafe { out.reshape() }
}

fn copy_cell<X: M, C: M, S: M, Lead: M, E: M>(
    main: &mut TuContext<{ Tu::Main }>,
    src: DmTensorView<'_, i32, X, C, S, E>,
) -> Dm<i32, X, C, S, m![{ Lead }, 1 # 8]> {
    main.begin(src)
        .fetch::<Lead, m![1 # 8]>()
        .collect::<Lead, m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn step_i32<X: M, C: M, S: M, Lead: M>(
    main: &mut TuContext<{ Tu::Main }>,
    prev: &Dm<i32, X, C, S, m![{ Lead }, 1 # 8]>,
    next: &Dm<i32, X, C, S, m![{ Lead }, 1 # 8]>,
) -> Dm<i32, X, C, S, m![{ Lead }, 1 # 8]> {
    main.begin_interleaved::<Term, _, _, _, _, _>(prev.view(), next.view())
        .fetch::<m![{ Lead }, Term], m![1 # 8]>()
        .collect::<m![{ Lead }, Term], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, Lead>()
        .vector_fxp_zip(FxpBinaryOp::AddFxp)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn pack_pair<A: AxisName, X: M, C: M, S: M, Lead: M>(
    main: &mut TuContext<{ Tu::Main }>,
    even: &Dm<i32, X, C, S, m![{ Lead }, 1 # 8]>,
    odd: &Dm<i32, X, C, S, m![{ Lead }, 1 # 8]>,
    dst: DmTensorViewMut<'_, i32, X, C, S, m![{ Lead }, A / 2 = 1 #{!} (A / 2), A % 2]>,
) {
    let pair: Dm<i32, X, C, S, m![{ Lead }, Term]> = main
        .begin_interleaved::<Term, _, _, _, _, _>(even.view(), odd.view())
        .fetch::<m![{ Lead }, Term], m![1 # 8]>()
        .collect::<m![{ Lead }, Term], m![1 # 8]>()
        .transpose::<Lead, m![Term # 8]>()
        .commit_trim::<m![Term]>()
        .commit();
    // SAFETY: `Term` and `A % 2` both have extent 2.
    let relabeled: DmTensorView<'_, i32, X, C, S, m![{ Lead }, A % 2]> =
        unsafe { pair.view().reshape() };
    main.begin(relabeled)
        .fetch::<Lead, m![A % 2]>()
        .collect::<Lead, m![A % 2 # 8]>()
        .commit_trim::<m![A % 2]>()
        .commit_view(dst);
}

fn scan_axis<A: AxisName, X: M, C: M, S: M, Lead: M>(
    main: &mut TuContext<{ Tu::Main }>,
    input: DmTensorView<'_, i32, X, C, S, m![{ Lead }, A]>,
) -> Dm<i32, X, C, S, m![{ Lead }, A]> {
    const { assert!(A::SIZE >= 2 && A::SIZE.is_multiple_of(2)) };
    let mut out: Dm<i32, X, C, S, m![{ Lead }, A / 2, A % 2]> = DmTensor::new();
    let even0 = copy_cell::<_, _, _, Lead, _>(
        main,
        input.clone().tile::<m![A], 1, m![{ Lead }, A = 1 # A]>(0),
    );
    let cell1 = copy_cell::<_, _, _, Lead, _>(
        main,
        input.clone().tile::<m![A], 1, m![{ Lead }, A = 1 # A]>(1),
    );
    let mut odd = step_i32(main, &even0, &cell1);
    pack_pair::<A, _, _, _, _>(
        main,
        &even0,
        &odd,
        out.view_mut()
            .tile::<m![A / 2], 1, m![{ Lead }, A / 2 = 1 #{!} (A / 2), A % 2]>(0),
    );
    for pair in 1..const { A::SIZE / 2 } {
        let c0 = copy_cell::<_, _, _, Lead, _>(
            main,
            input
                .clone()
                .tile::<m![A], 1, m![{ Lead }, A = 1 # A]>(2 * pair),
        );
        let even = step_i32(main, &odd, &c0);
        let c1 = copy_cell::<_, _, _, Lead, _>(
            main,
            input
                .clone()
                .tile::<m![A], 1, m![{ Lead }, A = 1 # A]>(2 * pair + 1),
        );
        odd = step_i32(main, &even, &c1);
        pack_pair::<A, _, _, _, _>(
            main,
            &even,
            &odd,
            out.view_mut()
                .tile::<m![A / 2], 1, m![{ Lead }, A / 2 = 1 #{!} (A / 2), A % 2]>(pair),
        );
    }
    // SAFETY: `[A / 2, A % 2]` has identical layout to `[A]`.
    unsafe { out.reshape() }
}

fn broadcast_col8<Outer: AxisName, X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    col: &Dm<i32, X, C, S, m![Outer, 1 # 8]>,
) -> Dm<i32, X, C, S, m![Outer, Scan8]> {
    let out: Dm<i32, X, C, S, m![Outer, Scan8 / 2, Scan8 % 2]> = main
        .begin(col.view())
        .fetch::<m![Outer, Scan8 / 2, Scan8 % 2], m![1 # 8]>()
        .collect::<m![Outer, Scan8 / 2, Scan8 % 2], m![1 # 8]>()
        .transpose::<m![Outer, Scan8 / 2], m![Scan8 % 2 # 8]>()
        .commit_trim::<m![Scan8 % 2]>()
        .commit();
    // SAFETY: `[Outer, Scan8 / 2, Scan8 % 2]` has identical layout to `[Outer, Scan8]`.
    unsafe { out.reshape() }
}

fn pack_col<Outer: AxisName, X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    col: &Dm<i32, X, C, S, m![Outer, 1 # 8]>,
) -> Dm<i32, X, C, S, m![Outer]> {
    // SAFETY: factoring even `Outer` into `[Outer / 2, Outer % 2]` preserves element order.
    let pairs = unsafe {
        col.view()
            .reshape::<X, C, S, m![Outer / 2, Outer % 2, 1 # 8]>()
    };
    let out: Dm<i32, X, C, S, m![Outer / 2, Outer % 2]> = main
        .begin(pairs)
        .fetch::<m![Outer / 2, Outer % 2], m![1 # 8]>()
        .collect::<m![Outer / 2, Outer % 2], m![1 # 8]>()
        .transpose::<m![Outer / 2], m![Outer % 2 # 8]>()
        .commit_trim::<m![Outer % 2]>()
        .commit();
    // SAFETY: inverse of `[Outer / 2, Outer % 2]` factoring above.
    unsafe { out.reshape() }
}

fn unpack_col<Outer: AxisName, X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    vec: &Dm<i32, X, C, S, m![Outer]>,
) -> Dm<i32, X, C, S, m![Outer, 1 # 8]> {
    main.begin(vec.view())
        .fetch::<m![Outer / 8], m![Outer % 8]>()
        .collect::<m![Outer / 8], m![Outer % 8]>()
        .transpose::<m![Outer], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn scan_4x8<X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    input: DmTensorView<'_, i32, X, C, S, m![Scan4, Scan8]>,
) -> Dm<i32, X, C, S, m![Scan4, Scan8]> {
    let local = scan_axis::<Scan8, _, _, _, m![Scan4]>(main, input);
    let tots_col: Dm<i32, X, C, S, m![Scan4, 1 # 8]> = main
        .begin(
            local
                .view()
                .tile::<m![Scan8], 1, m![Scan4, Scan8 = 1 # Scan8]>(7),
        )
        .fetch::<m![Scan4], m![1 # 8]>()
        .collect::<m![Scan4], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let tots_vec = pack_col(main, &tots_col);
    // SAFETY: prepending a unit leading axis preserves contiguous element order.
    let tots_1d: DmTensorView<'_, i32, X, C, S, m![1, Scan4]> =
        unsafe { tots_vec.view().reshape() };
    let pfx_tot = scan_axis::<Scan4, _, _, _, m![1]>(main, tots_1d);
    // SAFETY: dropping unit leading axis preserves contiguous element order.
    let pfx_1d = unsafe { pfx_tot.view().reshape::<X, C, S, m![Scan4]>() };
    let pfx_col: Dm<i32, X, C, S, m![Scan4, 1 # 8]> = main
        .begin(pfx_1d)
        .fetch::<m![1], m![Scan4]>()
        .collect::<m![1], m![Scan4 # 8]>()
        .transpose::<m![Scan4], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let excl_col: Dm<i32, X, C, S, m![Scan4, 1 # 8]> = main
        .begin_interleaved::<Term, _, _, _, _, _>(pfx_col.view(), tots_col.view())
        .fetch::<m![Scan4, Term], m![1 # 8]>()
        .collect::<m![Scan4, Term], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![Scan4]>()
        .vector_fxp_zip(FxpBinaryOp::SubFxp)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let excl_bc = broadcast_col8(main, &excl_col);
    // SAFETY: `[Scan4, Scan8]` and `[Scan32]` both span 32 contiguous elements.
    let local_32 = unsafe { local.view().reshape::<X, C, S, m![Scan32]>() };
    let excl_32 = unsafe { excl_bc.view().reshape::<X, C, S, m![Scan32]>() };
    let summed = zip_i32(main, local_32, excl_32, FxpBinaryOp::AddFxp);
    // SAFETY: inverse of `[Scan4, Scan8]` flattening above.
    unsafe { summed.reshape() }
}

fn scan_8x8<X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    input: DmTensorView<'_, i32, X, C, S, m![Scan8Out, Scan8]>,
) -> Dm<i32, X, C, S, m![Scan8Out, Scan8]> {
    let local = scan_axis::<Scan8, _, _, _, m![Scan8Out]>(main, input);
    let tots_col: Dm<i32, X, C, S, m![Scan8Out, 1 # 8]> = main
        .begin(
            local
                .view()
                .tile::<m![Scan8], 1, m![Scan8Out, Scan8 = 1 # Scan8]>(7),
        )
        .fetch::<m![Scan8Out], m![1 # 8]>()
        .collect::<m![Scan8Out], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let tots_vec = pack_col(main, &tots_col);
    // SAFETY: prepending a unit leading axis preserves contiguous element order.
    let tots_1d = unsafe { tots_vec.view().reshape::<X, C, S, m![1, Scan8Out]>() };
    let pfx_tot = scan_axis::<Scan8Out, _, _, _, m![1]>(main, tots_1d);
    // SAFETY: dropping unit leading axis preserves contiguous element order.
    let pfx_vec: Dm<i32, X, C, S, m![Scan8Out]> = unsafe { pfx_tot.reshape() };
    let excl_vec = zip_i32(main, pfx_vec.view(), tots_vec.view(), FxpBinaryOp::SubFxp);
    let excl_col = unpack_col(main, &excl_vec);
    let excl_bc = broadcast_col8(main, &excl_col);
    zip_i32(main, local.view(), excl_bc.view(), FxpBinaryOp::AddFxp)
}

fn scan_32x8<X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    input: DmTensorView<'_, i32, X, C, S, m![Scan32, Scan8]>,
) -> Dm<i32, X, C, S, m![Scan32, Scan8]> {
    let local = scan_axis::<Scan8, _, _, _, m![Scan32]>(main, input);
    let tots_col: Dm<i32, X, C, S, m![Scan32, 1 # 8]> = main
        .begin(
            local
                .view()
                .tile::<m![Scan8], 1, m![Scan32, Scan8 = 1 # Scan8]>(7),
        )
        .fetch::<m![Scan32], m![1 # 8]>()
        .collect::<m![Scan32], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let tots_vec = pack_col(main, &tots_col);
    // SAFETY: `[Scan32]` and `[Scan4, Scan8]` both span 32 contiguous elements.
    let tots_grid = unsafe { tots_vec.view().reshape::<X, C, S, m![Scan4, Scan8]>() };
    let pfx_grid = scan_4x8(main, tots_grid);
    // SAFETY: inverse of `[Scan4, Scan8]` factoring above.
    let pfx_vec: Dm<i32, X, C, S, m![Scan32]> = unsafe { pfx_grid.reshape() };
    let excl_vec = zip_i32(main, pfx_vec.view(), tots_vec.view(), FxpBinaryOp::SubFxp);
    let excl_col = unpack_col(main, &excl_vec);
    let excl_bc = broadcast_col8(main, &excl_col);
    zip_i32(main, local.view(), excl_bc.view(), FxpBinaryOp::AddFxp)
}

fn scan_i32<A: AxisName, X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    input: DmTensorView<'_, i32, X, C, S, Symbol<A>>,
) -> Dm<i32, X, C, S, Symbol<A>> {
    const {
        assert!(
            A::SIZE >= 8 && A::SIZE.is_multiple_of(8),
            "PrefixSum i32 requires an axis size divisible by 8"
        );
    }
    if const { A::SIZE == Scan32::SIZE * Scan8::SIZE } {
        // SAFETY: `A::SIZE == 256`, so `[Scan32, Scan8]` preserves contiguous element order.
        let grid: DmTensorView<'_, i32, X, C, S, m![Scan32, Scan8]> = unsafe { input.reshape() };
        // SAFETY: inverse of `[Scan32, Scan8]` factoring above.
        return unsafe { scan_32x8(main, grid).reshape() };
    }
    if const { A::SIZE == Scan8Out::SIZE * Scan8::SIZE } {
        // SAFETY: `A::SIZE == 64`, so `[Scan8Out, Scan8]` preserves contiguous element order.
        let grid: DmTensorView<'_, i32, X, C, S, m![Scan8Out, Scan8]> = unsafe { input.reshape() };
        // SAFETY: inverse of `[Scan8Out, Scan8]` factoring above.
        return unsafe { scan_8x8(main, grid).reshape() };
    }
    if const { A::SIZE == Scan4::SIZE * Scan8::SIZE } {
        // SAFETY: `A::SIZE == 32`, so `[Scan4, Scan8]` preserves contiguous element order.
        let grid: DmTensorView<'_, i32, X, C, S, m![Scan4, Scan8]> = unsafe { input.reshape() };
        // SAFETY: inverse of `[Scan4, Scan8]` factoring above.
        return unsafe { scan_4x8(main, grid).reshape() };
    }
    // SAFETY: `A::SIZE % 8 == 0`, so `[A / 8, Scan8]` preserves contiguous element order.
    let grid: DmTensorView<'_, i32, X, C, S, m![A / 8, Scan8]> = unsafe { input.reshape() };
    let local = scan_axis::<Scan8, _, _, _, m![A / 8]>(main, grid);
    if const { A::SIZE == 8 } {
        // SAFETY: `[1, Scan8]` has identical layout to `[A]` when `A::SIZE == 8`.
        return unsafe { local.reshape() };
    }
    let tots_col: Dm<i32, X, C, S, m![A / 8, 1 # 8]> = main
        .begin(
            local
                .view()
                .tile::<m![Scan8], 1, m![A / 8, Scan8 = 1 # Scan8]>(7),
        )
        .fetch::<m![A / 8], m![1 # 8]>()
        .collect::<m![A / 8], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mut excl_col: Dm<i32, X, C, S, m![A / 8, 1 # 8]> = DmTensor::new();
    let t0 = tots_col
        .view()
        .tile::<m![A / 8], 1, m![A / 8 = 1 # (A / 8), 1 # 8]>(0);
    let zero_dst = excl_col
        .view_mut()
        .tile::<m![A / 8], 1, m![A / 8 = 1 #{!} (A / 8), 1 # 8]>(0);
    main.begin(t0.clone())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit_view(zero_dst);
    let mut running = copy_cell::<_, _, _, m![1], _>(main, t0);
    for g in 1..const { A::SIZE / 8 } {
        let dst = excl_col
            .view_mut()
            .tile::<m![A / 8], 1, m![A / 8 = 1 #{!} (A / 8), 1 # 8]>(g);
        main.begin(running.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .commit_trim::<m![1 # 8]>()
            .commit_view(dst);
        if g + 1 < const { A::SIZE / 8 } {
            let tg = copy_cell::<_, _, _, m![1], _>(
                main,
                tots_col
                    .view()
                    .tile::<m![A / 8], 1, m![A / 8 = 1 # (A / 8), 1 # 8]>(g),
            );
            running = step_i32(main, &running, &tg);
        }
    }
    let excl_bc: Dm<i32, X, C, S, m![A / 8, Scan8 / 2, Scan8 % 2]> = main
        .begin(excl_col.view())
        .fetch::<m![A / 8, Scan8 / 2, Scan8 % 2], m![1 # 8]>()
        .collect::<m![A / 8, Scan8 / 2, Scan8 % 2], m![1 # 8]>()
        .transpose::<m![A / 8, Scan8 / 2], m![Scan8 % 2 # 8]>()
        .commit_trim::<m![Scan8 % 2]>()
        .commit();
    // SAFETY: `[A / 8, Scan8 / 2, Scan8 % 2]` has identical layout to `[A / 8, Scan8]`.
    let excl_2d: DmTensorView<'_, i32, X, C, S, m![A / 8, Scan8]> =
        unsafe { excl_bc.view().reshape() };
    let summed = zip_i32(main, local.view(), excl_2d, FxpBinaryOp::AddFxp);
    // SAFETY: inverse of `[A / 8, Scan8]` factoring above.
    unsafe { summed.reshape() }
}

fn prefix_nd<T: ScanScalar, A: AxisName, X: M, C: M, S: M, Lead: M>(
    main: &mut TuContext<{ Tu::Main }>,
    input: DmTensorView<'_, T, X, C, S, m![{ Lead }, A]>,
) -> Dm<T, X, C, S, m![{ Lead }, A]> {
    const { assert!(A::SIZE >= 2 && A::SIZE.is_multiple_of(2)) };
    type Cell<T, X, C, S, L> = Dm<T, X, C, S, m![{ L }, 1 # 8]>;
    let mut out: Dm<T, X, C, S, m![{ Lead }, A]> = DmTensor::new();
    let (mut even, mut odd, mut cell): (
        Cell<T, X, C, S, Lead>,
        Cell<T, X, C, S, Lead>,
        Cell<T, X, C, S, Lead>,
    ) = (DmTensor::new(), DmTensor::new(), DmTensor::new());
    for pair in 0..const { A::SIZE / 2 } {
        let e0 = input
            .clone()
            .tile::<m![A], 1, m![{ Lead }, A = 1 # A]>(2 * pair);
        let dst0 = if pair == 0 {
            even.view_mut()
        } else {
            cell.view_mut()
        };
        main.begin(e0)
            .fetch::<Lead, m![1 # 8]>()
            .collect::<Lead, m![1 # 8]>()
            .commit_trim::<m![1 # 8]>()
            .commit_view(dst0);
        if pair > 0 {
            T::step(main, odd.view(), cell.view(), even.view_mut());
        }
        let e1 = input
            .clone()
            .tile::<m![A], 1, m![{ Lead }, A = 1 # A]>(2 * pair + 1);
        main.begin(e1)
            .fetch::<Lead, m![1 # 8]>()
            .collect::<Lead, m![1 # 8]>()
            .commit_trim::<m![1 # 8]>()
            .commit_view(cell.view_mut());
        T::step(main, even.view(), cell.view(), odd.view_mut());
        let dst = out
            .view_mut()
            .tile::<m![A], 2, m![{ Lead }, A = 2 #{!} A]>(2 * pair);
        main.begin_interleaved::<Term, _, _, _, _, _>(even.view(), odd.view())
            .fetch::<m![{ Lead }, Term], m![1 # 8]>()
            .collect::<m![{ Lead }, Term], m![1 # 8]>()
            .transpose::<Lead, m![Term # 8]>()
            .commit_trim::<m![Term]>()
            .commit_view(dst);
    }
    out
}
