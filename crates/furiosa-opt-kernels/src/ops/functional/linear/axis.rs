//! Atomic reductions (`Sum`, `Max`) over named axis `A`.

use core::any::type_name;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::activation::elementwise::{Flat, Float};
use crate::ops::primitives::method::{Direct, Main, Sub, Target, TensorUnit};
use crate::ops::primitives::{Along, Dense, Fold, Interleave, Monoid, Packets, Slices, ZipWith};
use crate::tensor::map::ConstMapping;

const INTER_SLICE_VRF_MAX: usize = 48;
const INTER_SLICE_MAX_ELEMS: usize = INTER_SLICE_VRF_MAX * 8;

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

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

impl<'a, A: AxisName, D: Float, X: M, C: M, S: M> Module<&'a Dm<D, X, C, S, Symbol<A>>>
    for Sum<A, Dm<f32, X, C, S, m![1 # 8]>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, m![1 # 8]>;

    fn forward(&self, device: &mut Device, x: &'a Dm<D, X, C, S, Symbol<A>>) -> Self::Output {
        intra_1d::<{ Monoid::Sum }, D, A, _, _, _>(device, x)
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
        intra_nd::<{ Monoid::Sum }, D, A, _, _, _, _, _>(device, x.view())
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
        intra_nd::<{ Monoid::Sum }, D, A, _, _, _, _, _>(device, x.view())
    }
}

impl<'a, A: AxisName, D: Float, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, E: M + 'static>
    Module<&'a Dm<D, X, C, SrcS, E>> for Sum<A, Dm<f32, X, C, DstS, E>, Direct<Main>>
{
    type Output = Dm<f32, X, C, DstS, E>;

    fn forward(&self, device: &mut Device, x: &'a Dm<D, X, C, SrcS, E>) -> Self::Output {
        inter_f32::<{ Monoid::Sum }, { Tu::Main }, Main, A, _, _, _, _, _, _>(device, x)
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
        binary_reduce::<{ Monoid::Sum }, { Tu::Main }, Main, A, _, _, _, _, _>(device, lhs, rhs)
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
        binary_reduce::<{ Monoid::Sum }, { Tu::Sub }, Sub, A, _, _, _, _, _>(device, lhs, rhs)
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
        intra_1d::<{ Monoid::Max }, D, A, _, _, _>(device, x)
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
        intra_nd::<{ Monoid::Max }, D, A, _, _, _, _, _>(device, x.view())
    }
}

impl<'a, A: AxisName, D: Float, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, E: M + 'static>
    Module<&'a Dm<D, X, C, SrcS, E>> for Max<A, Dm<f32, X, C, DstS, E>, Direct<Main>>
{
    type Output = Dm<f32, X, C, DstS, E>;

    fn forward(&self, device: &mut Device, x: &'a Dm<D, X, C, SrcS, E>) -> Self::Output {
        inter_f32::<{ Monoid::Max }, { Tu::Main }, Main, A, _, _, _, _, _, _>(device, x)
    }
}

impl<'a, A: AxisName, D: Float, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, E: M + 'static>
    Module<&'a Dm<D, X, C, SrcS, E>> for Max<A, Dm<f32, X, C, DstS, E>, Direct<Sub>>
{
    type Output = Dm<f32, X, C, DstS, E>;

    fn forward(&self, device: &mut Device, x: &'a Dm<D, X, C, SrcS, E>) -> Self::Output {
        inter_f32::<{ Monoid::Max }, { Tu::Sub }, Sub, A, _, _, _, _, _, _>(device, x)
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
        binary_reduce::<{ Monoid::Max }, { Tu::Main }, Main, A, _, _, _, _, _>(device, lhs, rhs)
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
        binary_reduce::<{ Monoid::Max }, { Tu::Sub }, Sub, A, _, _, _, _, _>(device, lhs, rhs)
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
        unsafe { intra_i32::<A, X, C, S, m![1], Symbol<A>>(device, view).reshape() }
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
        intra_i32::<A, _, _, _, _, _>(device, x.view())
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
        intra_i32::<A, _, _, _, _, _>(device, x.view())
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
        compact_i32::<A, _, _, _, _, _>(device, x.view())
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
        compact_i32::<A, _, _, _, _, _>(device, x.view())
    }
}

impl<'a, A: AxisName, X: M, C: M, SrcS: ConstMapping, DstS: ConstMapping, E: M + 'static>
    Module<&'a Dm<i32, X, C, SrcS, E>> for Max<A, Dm<i32, X, C, DstS, E>, Direct<Main>>
{
    type Output = Dm<i32, X, C, DstS, E>;

    fn forward(&self, device: &mut Device, x: &'a Dm<i32, X, C, SrcS, E>) -> Self::Output {
        inter_i32::<A, _, _, _, _, _>(device, x)
    }
}

/// `K` values of every `Lead`, eight a packet.
type Eights<Lead, K> = Packets<m![{ Lead }, { K } / 8], m![{ K } % 8]>;

fn intra_nd<const BY: Monoid, D: Float, A: AxisName, X: M, C: M, S: M, Lead: M, K: M>(
    device: &mut Device,
    input: DmTensorView<'_, D, X, C, S, Pair<Lead, K>>,
) -> Dm<f32, X, C, S, m![{ Lead }, 1 # 8]> {
    const { assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8)) };
    Fold::<BY, Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>, Along<A, Eights<Lead, K>, Lead>>::on(
        Main,
        |x| x.narrow(),
        |folded| folded.pad(),
    )
    .forward(device, input)
}

fn intra_1d<const BY: Monoid, D: Float, A: AxisName, X: M, C: M, S: M>(
    device: &mut Device,
    input: &Dm<D, X, C, S, Symbol<A>>,
) -> Dm<f32, X, C, S, m![1 # 8]> {
    // SAFETY: prepending a unit leading axis preserves slice ownership and element order.
    let view = unsafe { input.view().reshape::<X, C, S, m![1, A]>() };
    // SAFETY: inverse of the unit leading axis above.
    unsafe { intra_nd::<BY, D, A, X, C, S, m![1], Symbol<A>>(device, view).reshape() }
}

fn intra_i32<A: AxisName, X: M, C: M, S: M, Lead: M, K: M>(
    device: &mut Device,
    input: DmTensorView<'_, i32, X, C, S, Pair<Lead, K>>,
) -> Dm<i32, X, C, S, m![{ Lead }, 1 # 8]> {
    const { assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8)) };
    Fold::<
        { Monoid::Max },
        Dm<i32, X, C, S, m![{ Lead }, 1 # 8]>,
        Along<A, Eights<Lead, K>, Lead>,
    >::on(Main, |x| x.narrow(), |largest| largest.pad())
    .forward(device, input)
}

fn compact_i32<A: AxisName, X: M, C: M, S: M, Lead: M, K: M>(
    device: &mut Device,
    input: DmTensorView<'_, i32, X, C, S, Pair<Lead, K>>,
) -> Dm<i32, X, C, S, Lead> {
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
        assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(8));
    }
    Fold::<{ Monoid::Max }, Dm<i32, X, C, S, Lead>, Along<A, Eights<Lead, K>, Lead, Dense>>::on(
        Main,
        |x| x.narrow(),
        |largest| largest.pad(),
    )
    .forward(device, input)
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
    device: &mut Device,
    input: &Dm<i32, X, C, SrcS, E>,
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
        return Fold::<
            { Monoid::Max },
            Dm<i32, X, C, DstS, E>,
            Slices<Packets<m![{ E } / 8], m![{ E } % 8]>>,
        >::new(Main)
        .forward(device, input.view());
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
        Fold::<
            { Monoid::Max },
            Dm<i32, X, C, DstS, DstChunk<E>>,
            Slices<Packets<m![{ Chunk<E> } / 8], m![{ Chunk<E> } % 8]>>,
        >::new(Main)
        .forward(&mut *device, (src_tile, dst_tile));
    }
    // SAFETY: inverse of `ReduceChunks * ReduceChunk == E::SIZE`.
    unsafe { out.reshape() }
}

fn inter_f32<
    const BY: Monoid,
    const T: Tu,
    Unit,
    A: AxisName,
    D: Float,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    E: M + 'static,
>(
    device: &mut Device,
    input: &Dm<D, X, C, SrcS, E>,
) -> Dm<f32, X, C, DstS, E>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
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
        return Fold::<BY, Dm<f32, X, C, DstS, E>, Slices<Packets<m![{ E } / 8], m![{ E } % 8]>>>::new(Unit::default())
            .forward(device, input.view());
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
        Fold::<
            BY,
            Dm<f32, X, C, DstS, DstChunk<E>>,
            Slices<Packets<m![{ Chunk<E> } / 8], m![{ Chunk<E> } % 8]>>,
        >::new(Unit::default())
        .forward(&mut *device, (src_tile, dst_tile));
    }
    // SAFETY: inverse of `ReduceChunks * ReduceChunk == E::SIZE`.
    unsafe { out.reshape() }
}

fn binary_reduce<
    const BY: Monoid,
    const T: Tu,
    Unit,
    A: AxisName,
    X: M,
    SrcC: ConstMapping,
    DstC: ConstMapping,
    S: M,
    E: M + 'static,
>(
    device: &mut Device,
    lhs: &Dm<f32, X, SrcC, S, E>,
    rhs: &Dm<f32, X, SrcC, S, E>,
) -> Dm<f32, X, DstC, S, E>
where
    Unit: TensorUnit<Context = TuContext<T>>,
{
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
    let out =
        ZipWith::<Dm<f32, X, SrcC, S, Elements<E>>, Interleave<m![{ Elements<E> } / 8]>>::eights(
            Unit::default(),
            |pair, ()| {
                if const { matches!(BY, Monoid::Max) } {
                    pair.zip_max()
                } else {
                    pair.zip_add()
                }
            },
        )
        .forward(device, (left, right, ()));
    // SAFETY: inverse of flattening; validated SrcC -> DstC preserves physical cluster count.
    unsafe { out.reshape() }
}
