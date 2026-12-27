//! A read whose HBM rows run along part of an axis: the tile is the next run of elements in order.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::{Contramap, check_dm_bounds};
use crate::Module;
use crate::ops::primitives::method::Tdma;
use crate::tensor::map::{ConstMap, ConstMapping, SizeOf};

/// The runs of a tile's elements HBM holds; each cluster holds the same run if `BCAST_CLUSTER`.
#[derive(Clone, Debug)]
struct ExactChunks<Src, C, S, E, const BCAST_CLUSTER: bool>(PhantomData<(Src, C, S, E)>);

impl<
    Src: M + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    const BCAST_CLUSTER: bool,
> AxisName for ExactChunks<Src, C, S, E, BCAST_CLUSTER>
{
    const NAME: Ident = Ident::new("ExactChunks");
    const SIZE: usize = {
        let chunk = if BCAST_CLUSTER {
            S::Live::SIZE * E::Live::SIZE
        } else {
            C::Live::SIZE * S::Live::SIZE * E::Live::SIZE
        };
        if chunk > 0 && Src::SIZE.is_multiple_of(chunk) {
            Src::SIZE / chunk
        } else {
            1
        }
    };
}

impl<'a, D, Chips, A, B, Inner, Cluster, Slice, Elem>
    Module<(&'a HbmTensor<D, Chips, Pair<Stride<A, B>, Inner>>, usize)>
    for Contramap<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    A: ConstMapping + 'static,
    B: Count + 'static,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (&'a HbmTensor<D, Chips, Pair<Stride<A, B>, Inner>>, usize),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        read_pair(device, src, index)
    }
}

fn read_pair<
    D: MaterializableScalar,
    X: M,
    Outer: ConstMapping + 'static,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
>(
    device: &mut Device,
    src: &HbmTensor<D, X, Pair<Outer, Inner>>,
    index: usize,
) -> DmTensor<D, X, Cluster, Slice, Elem> {
    const {
        let src_map = Pair::<Outer, Inner>::MAP;
        let dst_all = Cluster::MAP.concat(Slice::MAP).concat(Elem::MAP);
        let bcast_cluster = !Cluster::MAP.shares_axis(src_map)
            && !Cluster::MAP.shares_axis(Slice::MAP)
            && !Cluster::MAP.shares_axis(Elem::MAP);
        let chunk_map = if bcast_cluster {
            Slice::MAP.concat(Elem::MAP)
        } else {
            dst_all
        };
        let covers = Inner::MAP.covers_named(chunk_map);
        let chunk = if bcast_cluster {
            Slice::Live::SIZE * Elem::Live::SIZE
        } else {
            Cluster::Live::SIZE * Slice::Live::SIZE * Elem::Live::SIZE
        };
        assert!(
            covers
                || (chunk > 0
                    && chunk <= Pair::<Outer, Inner>::SIZE
                    && (Pair::<Outer, Inner>::SIZE.is_multiple_of(chunk)
                        || Pair::<Outer, Inner>::SIZE / chunk == 1)),
            "tiled HBM read chunk must match Inner, evenly divide source HBM volume, or cover a single prefix"
        );
        assert!(
            covers || src_map.preserves_order(chunk_map),
            "tiled HBM read (Cluster, Slice, Elem) non-broadcast axes must preserve HBM row-major order"
        );
    }
    if const {
        let src_map = Pair::<Outer, Inner>::MAP;
        let bcast_cluster = !Cluster::MAP.shares_axis(src_map)
            && !Cluster::MAP.shares_axis(Slice::MAP)
            && !Cluster::MAP.shares_axis(Elem::MAP);
        let chunk_map = if bcast_cluster {
            Slice::MAP.concat(Elem::MAP)
        } else {
            Cluster::MAP.concat(Slice::MAP).concat(Elem::MAP)
        };
        Inner::MAP.covers_named(chunk_map)
    } {
        let tile = index % Outer::SIZE;
        src.view()
            .tile::<Outer, 1, m![1 # ({ Symbol<SizeOf<Outer>> }), { Inner }]>(tile)
            .to_dm(&mut device.tdma)
    } else if const {
        !Cluster::MAP.shares_axis(Pair::<Outer, Inner>::MAP)
            && !Cluster::MAP.shares_axis(Slice::MAP)
            && !Cluster::MAP.shares_axis(Elem::MAP)
    } {
        read_chunk::<
            D,
            X,
            Pair<Outer, Inner>,
            Cluster,
            Slice,
            Elem,
            Pair<Slice::Live, Elem::Live>,
            true,
        >(device, src, index)
    } else if const {
        ExactChunks::<Pair<Outer, Inner>, Cluster, Slice, Elem, false>::SIZE > 1
            && is_cluster_outer(Pair::<Outer, Inner>::MAP, Cluster::MAP)
    } {
        read_cluster_chunk::<D, X, Pair<Outer, Inner>, Cluster, Slice, Elem>(device, src, index)
    } else {
        read_chunk::<
            D,
            X,
            Pair<Outer, Inner>,
            Cluster,
            Slice,
            Elem,
            Pair<Cluster::Live, Pair<Slice::Live, Elem::Live>>,
            false,
        >(device, src, index)
    }
}

fn read_chunk<
    D: MaterializableScalar,
    X: M,
    Src: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
    Chunk: M,
    const BCAST_CLUSTER: bool,
>(
    device: &mut Device,
    src: &HbmTensor<D, X, Src>,
    index: usize,
) -> DmTensor<D, X, Cluster, Slice, Elem> {
    if const { Chunk::SIZE > 0 && Src::SIZE.is_multiple_of(Chunk::SIZE) } {
        type Chunks<Src, C, S, E, const B: bool> = Symbol<ExactChunks<Src, C, S, E, B>>;
        let tile = index % ExactChunks::<Src, Cluster, Slice, Elem, BCAST_CLUSTER>::SIZE;
        // SAFETY: `ExactChunks * Chunk == Src::SIZE`, preserving element count and row-major order.
        unsafe {
            src.view().reshape::<X, Padding<
                m![{ Chunks<Src, Cluster, Slice, Elem, BCAST_CLUSTER> }, { Chunk }],
                Symbol<SizeOf<Src>>,
                { PaddingKind::Top },
            >>()
        }
        .tile::<
            Chunks<Src, Cluster, Slice, Elem, BCAST_CLUSTER>,
            1,
            m![1 # ({ Chunks<Src, Cluster, Slice, Elem, BCAST_CLUSTER> }), { Chunk }],
        >(tile)
        .to_dm(&mut device.tdma)
    } else {
        // SAFETY: `Chunk::SIZE <= Src::SIZE` and `Src::SIZE / Chunk::SIZE == 1`, reading prefix `0..Chunk::SIZE`.
        unsafe {
            src.view()
                .reshape::<X, Padding<Chunk, Symbol<SizeOf<Src>>, { PaddingKind::Top }>>()
        }
        .to_dm(&mut device.tdma)
    }
}

fn read_cluster_chunk<
    D: MaterializableScalar,
    X: M,
    Src: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
>(
    device: &mut Device,
    src: &HbmTensor<D, X, Src>,
    index: usize,
) -> DmTensor<D, X, Cluster, Slice, Elem> {
    type Chunks<Src, C, S, E> = Symbol<ExactChunks<Src, C, S, E, false>>;
    type InnerChunk<S, E> = Pair<S, E>;
    let tile = index % ExactChunks::<Src, Cluster, Slice, Elem, false>::SIZE;
    // SAFETY: `Cluster::Live * ExactChunks * Slice::Live * Elem::Live == Src::SIZE`.
    unsafe {
        src.view().reshape::<X, Padding<
            m![
                { Cluster::Live },
                { Chunks<Src, Cluster, Slice, Elem> },
                { InnerChunk<Slice::Live, Elem::Live> }
            ],
            Symbol<SizeOf<Src>>,
            { PaddingKind::Top },
        >>()
    }
    .tile::<Chunks<Src, Cluster, Slice, Elem>, 1, m![
        { Cluster::Live },
        1 # ({ Chunks<Src, Cluster, Slice, Elem> }),
        { InnerChunk<Slice::Live, Elem::Live> }
    ]>(tile)
    .to_dm(&mut device.tdma)
}

const fn is_cluster_outer(src: ConstMap, cluster: ConstMap) -> bool {
    let cs = cluster.size();
    let ss = src.size();
    if cs <= 1 || !ss.is_multiple_of(cs) {
        return false;
    }
    match src.try_split_tail(ss / cs) {
        Some((head, _)) => head.eq(cluster),
        None => false,
    }
}
