//! In-slice chunked DM -> DM/TRF/VRF transfers and outer-axis DM slot read/write on [`Transfer`].

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Transfer, check_dm_bounds, check_vrf};
use crate::Module;
use crate::ops::method::{Direct, Main, Sub};
use crate::specialize::TRF;
use crate::tensor::map::{AxisFactor, ConstMap, ConstMapping, SizeOf};
use crate::tensor::mapping::Packet;
use crate::tensor::scaled::{ScaleFormat, Scaled};

/// Splits a right-associated TRF element mapping into leading output axes and trailing reduction axis.
pub trait TrfElemSplit: ConstMapping + 'static {
    type Outer: ConstMapping + 'static;
    type Inner: ConstMapping + 'static;
}

impl<L: ConstMapping + 'static, R: AxisFactor + 'static> TrfElemSplit for Pair<L, R> {
    type Outer = L;
    type Inner = R;
}

impl<L: ConstMapping + 'static, R1: ConstMapping + 'static, R2: ConstMapping + 'static> TrfElemSplit
    for Pair<L, Pair<R1, R2>>
where
    Pair<R1, R2>: TrfElemSplit,
{
    type Outer = Pair<L, <Pair<R1, R2> as TrfElemSplit>::Outer>;
    type Inner = <Pair<R1, R2> as TrfElemSplit>::Inner;
}

impl<'a, D, Chips, SrcCluster, SrcSlice, SrcElem, DstCluster, DstSlice, Outer, Inner>
    Module<(&'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, usize)>
    for Transfer<DmTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>, Direct<Sub>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcElem: M + 'static,
    DstCluster: M,
    DstSlice: M,
    Outer: M + 'static,
    Inner: M + 'static,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (&'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, usize),
    ) -> Self::Output {
        copy_chunk(device, src, index)
    }
}

impl<'a, D, Chips, SrcCluster, SrcSlice, SrcOut, SrcIn, DstCluster, DstSlice, Lane, TrfOut, K>
    Module<(
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<SrcOut, SrcIn>>,
        usize,
    )> for Transfer<TrfTensor<D, Chips, DstCluster, DstSlice, Lane, Pair<TrfOut, K>>, Direct<Sub>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcOut: ConstMapping + 'static,
    SrcIn: ConstMapping + 'static,
    DstCluster: M,
    DstSlice: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: ConstMapping + 'static,
    Pair<TrfOut, K>: TrfElemSplit,
{
    type Output = TrfTensor<D, Chips, DstCluster, DstSlice, Lane, Pair<TrfOut, K>>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (
            &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<SrcOut, SrcIn>>,
            usize,
        ),
    ) -> Self::Output {
        type TrfElem<T, K> = Pair<T, K>;
        type SplitOut<T, K> = <Pair<T, K> as TrfElemSplit>::Outer;
        type SplitK<T, K> = <Pair<T, K> as TrfElemSplit>::Inner;
        type Ch<S, L, E> = DmChunks<S, Pair<L, E>>;
        type Time<D, L, E> = m![{ L }, { E } / ({ Symbol<Packet<D>> })];
        type Pkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
        const {
            let bytes = Lane::SIZE * TrfOut::SIZE * K::SIZE * D::BITS / 8;
            assert!(bytes <= TRF, "Direct TRF transfer exceeds 64 KiB per slice");
            assert!(
                (TrfOut::SIZE * K::SIZE).is_multiple_of(Packet::<D>::SIZE),
                "Direct TRF transfer must be flit-aligned"
            );
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE && SrcSlice::SIZE == DstSlice::SIZE,
                "DM chunk transfer must preserve cluster and slice counts"
            );
            assert!(
                trf_chunk_valid(
                    SrcOut::MAP,
                    SrcIn::MAP,
                    Lane::MAP,
                    SplitOut::<TrfOut, K>::MAP,
                    SplitK::<TrfOut, K>::MAP,
                ),
                "chunked Dm -> Trf layout disagrees with source row-major axis/stride order"
            );
        }
        let chunk =
            index % const { (SrcOut::SIZE * SrcIn::SIZE) / (Lane::SIZE * TrfOut::SIZE * K::SIZE) };
        if const { SrcIn::SIZE == SplitK::<TrfOut, K>::SIZE } {
            type ViewElem<S, L, T, K> = m![
                { Ch<S, L, TrfElem<T, K>> } = 1 # ({ Ch<S, L, TrfElem<T, K>> }),
                { SplitOut<T, K> },
                { L },
                { SplitK<T, K> }
            ];
            // SAFETY: `trf_chunk_valid` proved `SrcOut == Chunks * SplitOut * Lane` and `SrcIn == SplitK`.
            let view = unsafe {
                src.view().reshape::<Chips, DstCluster, DstSlice, m![
                    { Ch<Pair<SrcOut, SrcIn>, Lane, TrfElem<TrfOut, K>> },
                    { SplitOut<TrfOut, K> },
                    { Lane },
                    { SplitK<TrfOut, K> }
                ]>()
            }
            .tile::<Ch<Pair<SrcOut, SrcIn>, Lane, TrfElem<TrfOut, K>>, 1, ViewElem<Pair<SrcOut, SrcIn>, Lane, TrfOut, K>>(chunk);
            device
                .sub
                .begin(view)
                .fetch::<Time<D, Lane, TrfElem<TrfOut, K>>, Pkt<D, TrfElem<TrfOut, K>>>()
                .collect::<Time<D, Lane, TrfElem<TrfOut, K>>, Pkt<D, TrfElem<TrfOut, K>>>()
                .to_trf()
        } else {
            type ViewElem<S, L, T, K> = m![
                { SplitOut<T, K> },
                { L },
                { Ch<S, L, TrfElem<T, K>> } = 1 # ({ Ch<S, L, TrfElem<T, K>> }),
                { SplitK<T, K> }
            ];
            // SAFETY: `trf_chunk_valid` proved `SrcOut == SplitOut * Lane` and `SrcIn == Chunks * SplitK`.
            let view = unsafe {
                src.view().reshape::<Chips, DstCluster, DstSlice, m![
                    { SplitOut<TrfOut, K> },
                    { Lane },
                    { Ch<Pair<SrcOut, SrcIn>, Lane, TrfElem<TrfOut, K>> },
                    { SplitK<TrfOut, K> }
                ]>()
            }
            .tile::<Ch<Pair<SrcOut, SrcIn>, Lane, TrfElem<TrfOut, K>>, 1, ViewElem<Pair<SrcOut, SrcIn>, Lane, TrfOut, K>>(chunk);
            device
                .sub
                .begin(view)
                .fetch::<Time<D, Lane, TrfElem<TrfOut, K>>, Pkt<D, TrfElem<TrfOut, K>>>()
                .collect::<Time<D, Lane, TrfElem<TrfOut, K>>, Pkt<D, TrfElem<TrfOut, K>>>()
                .to_trf()
        }
    }
}

impl<'a, D, Chips, SrcCluster, SrcSlice, SrcOut, SrcIn, DstCluster, DstSlice, Outer, Inner>
    Module<(
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<SrcOut, SrcIn>>,
        usize,
    )> for Transfer<VrfTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>, Direct<Sub>>
where
    D: MaterializableScalar + VeScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcOut: M + 'static,
    SrcIn: M + 'static,
    DstCluster: M,
    DstSlice: M,
    Outer: M + 'static,
    Inner: M + 'static,
{
    type Output = VrfTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (
            &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<SrcOut, SrcIn>>,
            usize,
        ),
    ) -> Self::Output {
        check_vrf::<D, Pair<Outer, Inner>>();
        if const { SrcIn::SIZE == Inner::SIZE } {
            type Ch<S, D> = DmChunks<S, D>;
            type ViewElem<S, O, I> = m![
                { Ch<S, Pair<O, I>> } = 1 # ({ Ch<S, Pair<O, I>> }),
                { O },
                { I }
            ];
            let chunk =
                index % const { (SrcOut::SIZE * SrcIn::SIZE) / (Outer::SIZE * Inner::SIZE) };
            // SAFETY: `SrcOut == Chunks * Outer` and `SrcIn == Inner`.
            let view = unsafe {
                src.view().reshape::<Chips, DstCluster, DstSlice, m![
                    { Ch<Pair<SrcOut, SrcIn>, Pair<Outer, Inner>> },
                    { Outer },
                    { Inner }
                ]>()
            }
            .tile::<Ch<Pair<SrcOut, SrcIn>, Pair<Outer, Inner>>, 1, ViewElem<Pair<SrcOut, SrcIn>, Outer, Inner>>(chunk);
            type Time<D, E> = m![{ E } / ({ Symbol<Packet<D>> })];
            type Pkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
            device
                .sub
                .begin(view)
                .fetch::<Time<D, Pair<Outer, Inner>>, Pkt<D, Pair<Outer, Inner>>>()
                .collect::<Time<D, Pair<Outer, Inner>>, Pkt<D, Pair<Outer, Inner>>>()
                .to_vrf()
        } else {
            let staged = copy_chunk::<
                D,
                Chips,
                SrcCluster,
                SrcSlice,
                Pair<SrcOut, SrcIn>,
                DstCluster,
                DstSlice,
                Outer,
                Inner,
            >(device, src, index);
            Transfer::<VrfTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>, Direct<Sub>>::new()
                .forward(device, &staged)
        }
    }
}

impl<'a, C, D, Chips, SrcCluster, SrcSlice, SrcOut, SrcIn, DstCluster, DstSlice, Outer, Inner, F>
    Module<(
        &'a Scaled<C, DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<SrcOut, SrcIn>>, F>,
        usize,
    )> for Transfer<VrfTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>, Direct<Sub>>
where
    D: MaterializableScalar + VeScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcOut: M + 'static,
    SrcIn: M + 'static,
    DstCluster: M,
    DstSlice: M,
    Outer: M + 'static,
    Inner: M + 'static,
    F: ScaleFormat,
{
    type Output = VrfTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (
            &'a Scaled<C, DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<SrcOut, SrcIn>>, F>,
            usize,
        ),
    ) -> Self::Output {
        self.forward(device, (&src.scales, index))
    }
}

/// Writes one flit-aligned inner payload into slot `index` along outer axis `Cap` of an owned DM
/// tensor, returning the updated tensor.
impl<'a, D, X, C, S, Cap, Inner>
    Module<(
        DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>,
        usize,
        &'a DmTensor<D, X, C, S, Inner>,
    )> for Transfer<DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>, Direct<Main>>
where
    D: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    Cap: AxisName,
    Inner: M,
{
    type Output = DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, index, src): (
            DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>,
            usize,
            &'a DmTensor<D, X, C, S, Inner>,
        ),
    ) -> Self::Output {
        check_dm_bounds::<C, S>();
        const {
            assert!(Cap::SIZE > 0, "DM slot axis must be non-empty");
            assert!(
                Inner::SIZE > 0 && Inner::SIZE.is_multiple_of(Packet::<D>::SIZE),
                "DM slot write requires a flit-aligned inner payload"
            );
        }
        type Time<D, I> = m![{ I } / ({ Symbol<Packet<D>> })];
        type Pkt<D, I> = m![{ I } % ({ Symbol<Packet<D>> })];
        let view = dst
            .view_mut()
            .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { Inner }]>(index);
        device
            .main
            .begin(src.view())
            .fetch::<Time<D, Inner>, Pkt<D, Inner>>()
            .collect::<Time<D, Inner>, Pkt<D, Inner>>()
            .commit_trim::<Pkt<D, Inner>>()
            .commit_view(view);
        dst
    }
}

/// Reads slot `index` along outer axis `Cap` from a borrowed DM tensor on `Main`.
impl<'a, D, X, C, S, Cap, Inner> Module<(&'a DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>, usize)>
    for Transfer<DmTensor<D, X, C, S, Inner>, Direct<Main>>
where
    D: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    Cap: AxisName,
    Inner: M,
{
    type Output = DmTensor<D, X, C, S, Inner>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (&'a DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>, usize),
    ) -> Self::Output {
        check_dm_bounds::<C, S>();
        const {
            assert!(Cap::SIZE > 0, "DM slot axis must be non-empty");
            assert!(
                Inner::SIZE > 0 && Inner::SIZE.is_multiple_of(Packet::<D>::SIZE),
                "DM slot read requires a flit-aligned inner payload"
            );
        }
        type Time<D, I> = m![{ I } / ({ Symbol<Packet<D>> })];
        type Pkt<D, I> = m![{ I } % ({ Symbol<Packet<D>> })];
        let view = src
            .view()
            .tile::<m![Cap], 1, m![Cap = 1 # Cap, { Inner }]>(index)
            .unpad::<m![Cap = 1, { Inner }]>();
        device
            .main
            .begin(view)
            .fetch::<Time<D, Inner>, Pkt<D, Inner>>()
            .collect::<Time<D, Inner>, Pkt<D, Inner>>()
            .commit_trim::<Pkt<D, Inner>>()
            .commit()
    }
}

#[derive(Clone, Debug)]
struct FlitDiv<D, E>(PhantomData<(D, E)>);

impl<D: Scalar, E: M + 'static> AxisName for FlitDiv<D, E> {
    const NAME: Ident = Ident::new("FlitDiv");
    const SIZE: usize = if E::SIZE.is_multiple_of(Packet::<D>::SIZE) {
        Packet::<D>::SIZE
    } else {
        1
    };
}

#[derive(Clone, Debug)]
struct PackDiv<D, O, I>(PhantomData<(D, O, I)>);

impl<D: Scalar, O: M + 'static, I: M + 'static> AxisName for PackDiv<D, O, I> {
    const NAME: Ident = Ident::new("PackDiv");
    const SIZE: usize = {
        let inner_bits = I::SIZE * D::BITS;
        if I::SIZE == 1 && inner_bits < 64 && 64_usize.is_multiple_of(inner_bits) {
            let pack = 64 / inner_bits;
            if O::SIZE.is_multiple_of(pack * pack) {
                pack
            } else {
                1
            }
        } else {
            1
        }
    };
}

#[derive(Clone, Debug)]
struct PackWidth<D>(PhantomData<D>);

impl<D: Scalar> AxisName for PackWidth<D> {
    const NAME: Ident = Ident::new("PackWidth");
    const SIZE: usize = if D::BITS < 64 && 64_usize.is_multiple_of(D::BITS) {
        64 / D::BITS
    } else {
        Packet::<D>::SIZE
    };
}

type DmChunks<Src, Dst> = m![{ Symbol<SizeOf<Src>> } / ({ Symbol<SizeOf<Dst>> })];
type DmChunkView<Src, Outer, Inner> = m![
    { Outer },
    { DmChunks<Src, Pair<Outer, Inner>> } = 1 # ({ DmChunks<Src, Pair<Outer, Inner>> }),
    { Inner }
];

/// Verifies chunked DM -> TRF reshape geometry and row-major axis/stride compatibility.
pub const fn trf_chunk_valid(
    src_out: ConstMap,
    src_in: ConstMap,
    lane: ConstMap,
    trf_out: ConstMap,
    k: ConstMap,
) -> bool {
    let out_lane = trf_out.concat(lane);
    let out_lane_size = out_lane.size();
    let k_size = k.size();
    if out_lane_size == 0 || k_size == 0 {
        return false;
    }
    let outer_chunked = src_in.size() == k_size && src_out.size().is_multiple_of(out_lane_size);
    let inner_chunked = src_out.size() == out_lane_size && src_in.size().is_multiple_of(k_size);
    if !outer_chunked && !inner_chunked {
        return false;
    }
    if !trf_out.disjoint(lane) || !trf_out.disjoint(k) || !lane.disjoint(k) {
        return false;
    }
    if !src_out.descending_strides() || !out_lane.descending_strides() {
        return false;
    }
    if !src_out.preserves_order(out_lane) || !out_lane.preserves_order(src_out) {
        return false;
    }
    if !src_in.descending_strides() || !k.descending_strides() {
        return false;
    }
    src_in.preserves_order(k) && k.preserves_order(src_in)
}

pub(super) fn dm_chunk<
    'a,
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcElem: M + 'static,
    DstCluster: M,
    DstSlice: M,
    Outer: M + 'static,
    Inner: M + 'static,
>(
    src: &'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    index: usize,
) -> DmTensorView<'a, D, Chips, DstCluster, DstSlice, DmChunkView<SrcElem, Outer, Inner>> {
    const {
        assert!(
            SrcCluster::SIZE == DstCluster::SIZE && SrcSlice::SIZE == DstSlice::SIZE,
            "DM chunk transfer must preserve cluster and slice counts"
        );
        assert!(
            Pair::<Outer, Inner>::SIZE > 0
                && SrcElem::SIZE.is_multiple_of(Pair::<Outer, Inner>::SIZE),
            "DM source element count must divide evenly by chunk size"
        );
        assert!(
            SrcElem::SIZE / Pair::<Outer, Inner>::SIZE >= 1,
            "DM chunk count must be at least one"
        );
    }
    let chunk = index % const { SrcElem::SIZE / Pair::<Outer, Inner>::SIZE };
    // SAFETY: cluster/slice counts match and `SrcElem` divides evenly into `[Outer, Chunks, Inner]`.
    unsafe {
        src.view().reshape::<Chips, DstCluster, DstSlice, m![
            { Outer },
            { DmChunks<SrcElem, Pair<Outer, Inner>> },
            { Inner }
        ]>()
    }
    .tile::<DmChunks<SrcElem, Pair<Outer, Inner>>, 1, DmChunkView<SrcElem, Outer, Inner>>(chunk)
}

fn copy_chunk<
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcElem: M + 'static,
    DstCluster: M,
    DstSlice: M,
    Outer: M + 'static,
    Inner: M + 'static,
>(
    device: &mut Device,
    src: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    index: usize,
) -> DmTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>> {
    check_dm_bounds::<DstCluster, DstSlice>();
    const {
        let inner_bits = Inner::SIZE * D::BITS;
        let flit_aligned = Inner::SIZE.is_multiple_of(Packet::<D>::SIZE);
        let sub_flit_commit =
            inner_bits.is_multiple_of(64) && inner_bits >= 64 && inner_bits <= 192;
        let packable_scalar = Inner::SIZE == 1
            && D::BITS < 64
            && 64_usize.is_multiple_of(D::BITS)
            && Outer::SIZE.is_multiple_of(64 / D::BITS);
        assert!(
            flit_aligned || sub_flit_commit || packable_scalar,
            "DM chunk inner extent must be flit-aligned, 8/16/24 B, or a packable scalar"
        );
    }
    let view =
        dm_chunk::<D, Chips, SrcCluster, SrcSlice, SrcElem, DstCluster, DstSlice, Outer, Inner>(
            src, index,
        );
    if const { Inner::SIZE.is_multiple_of(Packet::<D>::SIZE) } {
        type Time<D, O, I> = m![{ O }, { I } / ({ Symbol<FlitDiv<D, I>> })];
        type Pkt<D, I> = m![{ I } % ({ Symbol<FlitDiv<D, I>> }) # ({ Symbol<Packet<D>> })];
        device
            .sub
            .begin(view)
            .fetch::<Time<D, Outer, Inner>, m![{ Inner } % ({ Symbol<FlitDiv<D, Inner>> })]>()
            .collect::<Time<D, Outer, Inner>, Pkt<D, Inner>>()
            .commit_trim::<Pkt<D, Inner>>()
            .commit()
    } else {
        type Pack<D, O, I> = Symbol<PackDiv<D, O, I>>;
        type Ch<Src, O, I> = DmChunks<Src, Pair<O, I>>;
        type Quad<D, O, I> = m![{ I }, { O } / ({ Pack<D, O, I> }) / ({ Pack<D, O, I> })];
        type B1<D, O, I> = m![{ O } / ({ Pack<D, O, I> }) % ({ Pack<D, O, I> })];
        type B0<D, O, I> = m![{ O } % ({ Pack<D, O, I> })];
        type TransElem<Src, D, O, I> =
            m![{ Quad<D, O, I> }, { B0<D, O, I> }, { Ch<Src, O, I> }, { B1<D, O, I> }];
        type PackedPkt<D, O, I> = m![{ B1<D, O, I> } # ({ Symbol<PackWidth<D>> })];
        type FinalPkt<D, O, I> = m![{ B0<D, O, I> } # ({ Symbol<PackWidth<D>> })];
        type TileElem<Src, D, O, I> = m![
            { Quad<D, O, I> },
            { B0<D, O, I> },
            { Ch<Src, O, I> } = 1 # ({ Ch<Src, O, I> }),
            { B1<D, O, I> }
        ];
        // SAFETY: `SrcElem == Inner * (Outer / Pack^2) * Pack * Pack * Chunks == Outer * Chunks * Inner`.
        let grouped = unsafe {
            src.view().reshape::<Chips, DstCluster, DstSlice, m![
                { Quad<D, Outer, Inner> },
                { B1<D, Outer, Inner> },
                { B0<D, Outer, Inner> },
                { Ch<SrcElem, Outer, Inner> }
            ]>()
        };
        let transposed: DmTensor<
            D,
            Chips,
            DstCluster,
            DstSlice,
            TransElem<SrcElem, D, Outer, Inner>,
        > = device
            .sub
            .begin(grouped)
            .fetch::<
                m![{ Quad<D, Outer, Inner> }, { B1<D, Outer, Inner> }],
                m![{ B0<D, Outer, Inner> }, { Ch<SrcElem, Outer, Inner> }],
            >()
            .collect::<
                m![{ Quad<D, Outer, Inner> }, { B1<D, Outer, Inner> }],
                m![({ B0<D, Outer, Inner> }, { Ch<SrcElem, Outer, Inner> }) # ({ Symbol<Packet<D>> })],
            >()
            .transpose::<
                m![{ Quad<D, Outer, Inner> }, { B0<D, Outer, Inner> }, { Ch<SrcElem, Outer, Inner> }],
                m![{ B1<D, Outer, Inner> } # ({ Symbol<Packet<D>> })],
            >()
            .commit_trim::<PackedPkt<D, Outer, Inner>>()
            .commit();
        let chunk = index % const { SrcElem::SIZE / Pair::<Outer, Inner>::SIZE };
        let tiled = transposed
            .view()
            .tile::<Ch<SrcElem, Outer, Inner>, 1, TileElem<SrcElem, D, Outer, Inner>>(chunk);
        device
            .sub
            .begin(tiled)
            .fetch::<
                m![{ Quad<D, Outer, Inner> }, { B0<D, Outer, Inner> }],
                B1<D, Outer, Inner>,
            >()
            .collect::<
                m![{ Quad<D, Outer, Inner> }, { B0<D, Outer, Inner> }],
                m![{ B1<D, Outer, Inner> } # ({ Symbol<Packet<D>> })],
            >()
            .transpose::<
                m![{ Quad<D, Outer, Inner> }, { B1<D, Outer, Inner> }],
                m![{ B0<D, Outer, Inner> } # ({ Symbol<Packet<D>> })],
            >()
            .commit_trim::<FinalPkt<D, Outer, Inner>>()
            .commit()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::scaled::Fp8Block;

    axes![Wide = 12288, Split = 4096, Dim = 4096];

    type Cl = m![2];
    type Sl = m![8, 32];

    fn check_chunk<Src, Dst>(device: &mut Device, src: &Src, index: usize) -> Dst
    where
        Transfer<Dst, Direct<Sub>>: for<'a> Module<(&'a Src, usize), Output = Dst>,
    {
        Transfer::<Dst, Direct<Sub>>::new().forward(device, (src, index))
    }

    fn verify_instantiations(
        device: &mut Device,
        wide_codes: &DmTensor<f8e4m3, m![1], Cl, Sl, m![Wide % 768, Dim % 128]>,
        wide_scales: &DmTensor<f32, m![1], Cl, Sl, m![Wide % 768, Dim % 128 / 128]>,
        tall_codes: &DmTensor<f8e4m3, m![1], Cl, Sl, m![Dim % 256, Wide % 384]>,
        tall_scales: &DmTensor<f32, m![1], Cl, Sl, m![Dim % 256, Wide % 384 / 128]>,
        wide_scaled: &Scaled<
            DmTensor<f8e4m3, m![1], Cl, Sl, m![Wide % 768, Dim % 128]>,
            DmTensor<f32, m![1], Cl, Sl, m![Wide % 768, Dim % 128 / 128]>,
            Fp8Block,
        >,
        tall_scaled: &Scaled<
            DmTensor<f8e4m3, m![1], Cl, Sl, m![Dim % 256, Wide % 384]>,
            DmTensor<f32, m![1], Cl, Sl, m![Dim % 256, Wide % 384 / 128]>,
            Fp8Block,
        >,
    ) {
        type WideCodesDst =
            DmTensor<f8e4m3, m![1], Cl, Sl, m![Split % 256 / 128, (Split % 128, Dim % 128)]>;
        type WideScalesDst = DmTensor<f32, m![1], Cl, Sl, m![Split % 256 / 128, Split % 128]>;
        type TallCodesDst = DmTensor<f8e4m3, m![1], Cl, Sl, m![Dim % 256, Split % 128]>;
        type TallScalesDst = DmTensor<f32, m![1], Cl, Sl, m![Dim % 256, Split % 128 / 128]>;
        type WideTrfDst =
            TrfTensor<f8e4m3, m![1], Cl, Sl, m![Split % 256 / 128], m![Split % 128, Dim % 128]>;
        type WideVrfDst = VrfTensor<f32, m![1], Cl, Sl, m![Split % 256 / 128, Split % 128]>;
        type TallVrfDst = VrfTensor<f32, m![1], Cl, Sl, m![Dim % 256, Split % 128 / 128]>;

        const {
            assert!(
                <DmChunks<
                    m![Wide % 768, Dim % 128],
                    m![Split % 256 / 128, (Split % 128, Dim % 128)],
                > as M>::SIZE
                    == 3
            );
            assert!(
                <DmChunks<m![Dim % 256, Wide % 384], m![Dim % 256, Split % 128]> as M>::SIZE == 3
            );
            assert!(
                <DmChunks<
                    m![Wide % 768, Dim % 128 / 128],
                    m![Split % 256 / 128, Split % 128],
                > as M>::SIZE
                    == 3
            );
            assert!(
                <DmChunks<
                    m![Dim % 256, Wide % 384 / 128],
                    m![Dim % 256, Split % 128 / 128],
                > as M>::SIZE
                    == 3
            );
            assert!(<PackDiv<f32, m![Dim % 256], m![Split % 128 / 128]> as AxisName>::SIZE == 2);
            assert!(<FlitDiv<f32, m![Split % 128 / 128]> as AxisName>::SIZE == 1);
            assert!(<FlitDiv<f32, m![Split % 128]> as AxisName>::SIZE == 8);
            assert!(<FlitDiv<f8e4m3, m![Split % 128]> as AxisName>::SIZE == 32);
        }

        let _: WideCodesDst = check_chunk(device, wide_codes, 0);
        let _: WideScalesDst = check_chunk(device, wide_scales, 0);
        let _: TallCodesDst = check_chunk(device, tall_codes, 0);
        let _: TallScalesDst = check_chunk(device, tall_scales, 0);
        let _: Scaled<WideCodesDst, WideScalesDst, Fp8Block> = check_chunk(device, wide_scaled, 0);
        let _: Scaled<TallCodesDst, TallScalesDst, Fp8Block> = check_chunk(device, tall_scaled, 0);
        let _: WideTrfDst = check_chunk(device, wide_codes, 0);
        let _: WideVrfDst = check_chunk(device, wide_scales, 0);
        let _: TallVrfDst = check_chunk(device, tall_scales, 0);
        let _: Scaled<WideTrfDst, WideVrfDst, Fp8Block> = check_chunk(device, wide_scaled, 0);
    }

    /// In-slice chunked DM/TRF/VRF and Scaled transfers instantiate for flit-aligned and scalar-inner layouts.
    #[test]
    fn instantiates_chunked_dm() {
        let _ = verify_instantiations;
    }
}
