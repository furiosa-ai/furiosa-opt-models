//! One chunk of a slice's elements to its vector register.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Contramap, check_dm_bounds, check_vrf};
use crate::Module;
use crate::ops::primitives::method::{Direct, Sub};
use crate::tensor::map::SizeOf;
use crate::tensor::mapping::Packet;

impl<'a, D, Chips, SrcCluster, SrcSlice, SrcOut, SrcIn, DstCluster, DstSlice, Outer, Inner>
    Module<(
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<SrcOut, SrcIn>>,
        usize,
    )> for Contramap<VrfTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>, Direct<Sub>>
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
            Contramap::<VrfTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>, Direct<Sub>>::new()
                .forward(device, &staged)
        }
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
