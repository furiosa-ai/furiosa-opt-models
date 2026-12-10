//! Coefficient projections from RMS-normalized joined streams into collapse, branch, and
//! Sinkhorn mixing weights.

use super::{
    Dest, EPSILON, Groups, JoinChunk, JoinSlices, Joined, MatrixHbm, PrefixRows, RowVecHbm,
    SINKHORN_ITERS, Sinkhorn, StreamsHbm, TileCluster, TileDm, TileHalf, TileHeight, TileVrf,
    WeightPart, decode_eps,
};
use crate::Op;
use crate::load::Load;
use crate::tensor::axis::Eight;
use crate::tensor::live::Live;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

axes![Six = 6];

type PostHbm<Chips, Rows, Streams> = RowVecHbm<Chips, Rows, Dest<Streams>>;
type ResidualHbm<Chips, Rows, Streams> = MatrixHbm<Chips, Rows, Streams, Dest<Streams>>;
type JoinedElem<Rows, Streams, Hidden> = m![
    Rows % ({ Symbol<TileHalf<Rows>> }),
    { Symbol<Joined<Streams, Hidden>> } % ({ Symbol<JoinChunk<Streams, Hidden>> })
];
type JoinedDm<D, Chips, Rows, Streams, Hidden> =
    TileDm<D, Chips, Rows, JoinSlices<Streams, Hidden>, JoinedElem<Rows, Streams, Hidden>>;
type GroupWeightElem<Streams, Hidden> = m![
    { Symbol<Dest<Streams>> },
    { Symbol<Joined<Streams, Hidden>> } % ({ Symbol<JoinChunk<Streams, Hidden>> })
];
type GroupWeightDm<D, Chips, Rows, Streams, Hidden> =
    TileDm<D, Chips, Rows, JoinSlices<Streams, Hidden>, GroupWeightElem<Streams, Hidden>>;
type GroupWeightVrf<Chips, Rows, Streams, Hidden> =
    TileVrf<f32, Chips, Rows, JoinSlices<Streams, Hidden>, GroupWeightElem<Streams, Hidden>>;
type StatDm<Chips, Rows, Slices> =
    TileDm<f32, Chips, Rows, Slices, m![Rows % ({ Symbol<TileHalf<Rows>> }), 1 # 8]>;
type StatVrf<Chips, Rows, Streams, Hidden> = TileVrf<
    f32,
    Chips,
    Rows,
    JoinSlices<Streams, Hidden>,
    m![Rows % ({ Symbol<TileHalf<Rows>> }), 1 # 8],
>;
type PartialsDm<Chips, Rows, Streams, Slices> = TileDm<
    f32,
    Chips,
    Rows,
    Slices,
    m![Rows % ({ Symbol<TileHalf<Rows>> }), { Symbol<Dest<Streams>> }, 1 # 8],
>;
type AffineVrf<Chips, Rows, Streams> =
    TileVrf<f32, Chips, Rows, m![1 # 256], m![{ Symbol<Dest<Streams>> }, 1 # 8]>;
type TileVecDm<Chips, Rows, Streams> = TileDm<
    f32,
    Chips,
    Rows,
    m![1 # 256],
    m![Rows % ({ Symbol<TileHalf<Rows>> }), { Symbol<Dest<Streams>> }],
>;
type TilePreDm<Chips, Rows> =
    TileDm<f32, Chips, Rows, m![1 # 256], m![Rows % ({ Symbol<TileHalf<Rows>> }), Eight]>;
type PackedTileDm<Chips, Rows, Streams> = TileDm<
    f32,
    Chips,
    Rows,
    m![1 # 256],
    m![
        Rows % ({ Symbol<TileHalf<Rows>> }),
        { Symbol<Dest<Streams>> } / ({ Symbol<PackWidth<Streams>> }),
        { Symbol<Dest<Streams>> } % ({ Symbol<PackWidth<Streams>> })
    ],
>;
type PartsHbm<Chips, Streams, Hidden> = HbmTensor<
    bf16,
    Chips,
    m![
        { Symbol<Groups<Streams>> },
        { Symbol<Dest<Streams>> },
        WeightPart,
        { Symbol<Joined<Streams, Hidden>> }
    ],
>;
type GroupAffineHbm<Chips, Streams> =
    HbmTensor<f32, Chips, m![{ Symbol<Groups<Streams>> }, { Symbol<Dest<Streams>> }]>;
type HeadWeightHbm<Chips, Streams, Hidden> =
    HbmTensor<f32, Chips, m![{ Symbol<Dest<Streams>> }, { Symbol<Joined<Streams, Hidden>> }]>;
type HeadAffineHbm<Chips, Streams> = HbmTensor<f32, Chips, m![{ Symbol<Dest<Streams>> }]>;

/// Per-row hyper-connection coefficients produced by [`Coefficients`].
#[derive(DeviceSend)]
pub struct SiteWeights<Chips: M, Rows: AxisName, Streams: AxisName> {
    /// Collapse weights `sigmoid(l_pre) + eps` in the first `Streams` lanes of an 8-word flit.
    pub pre: RowVecHbm<Chips, Rows, Eight>,
    /// Branch output weights `2 * sigmoid(l_post)` per destination stream.
    pub post: PostHbm<Chips, Rows, Streams>,
    /// Doubly-stochastic Sinkhorn residual mixing matrix `H_res[source][dest]`.
    pub residual: ResidualHbm<Chips, Rows, Streams>,
}

/// Packing width for FP32 transpose output (`2` for even stream counts, `1` for odd).
#[derive(Clone, Debug)]
struct BatchHalf<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for BatchHalf<Rows> {
    const NAME: Ident = Ident::new("BatchHalf");
    const SIZE: usize = if Rows::SIZE > 8 && Rows::SIZE.is_multiple_of(2) {
        Rows::SIZE / 2
    } else {
        Rows::SIZE
    };
}

#[derive(Clone, Debug)]
struct MixGroups<Streams>(PhantomData<Streams>);

impl<Streams: AxisName> AxisName for MixGroups<Streams> {
    const NAME: Ident = Ident::new("MixGroups");
    const SIZE: usize = Streams::SIZE + 1;
}

#[derive(Clone, Debug)]
struct ContrJoinChunk<Streams, Hidden>(PhantomData<(Streams, Hidden)>);

impl<Streams: AxisName, Hidden: AxisName> AxisName for ContrJoinChunk<Streams, Hidden> {
    const NAME: Ident = Ident::new("ContrJoinChunk");
    const SIZE: usize = {
        let j = Joined::<Streams, Hidden>::SIZE;
        if j.is_multiple_of(64 * 32) {
            j / 64
        } else {
            JoinChunk::<Streams, Hidden>::SIZE
        }
    };
}

#[derive(Clone, Debug)]
struct ContrRowGroups<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for ContrRowGroups<Rows> {
    const NAME: Ident = Ident::new("ContrRowGroups");
    const SIZE: usize = {
        let ch = BatchHalf::<Rows>::SIZE;
        if ch >= 4 && ch.is_multiple_of(4) {
            4
        } else {
            1
        }
    };
}

#[derive(Clone, Debug)]
struct ContrLocalRows<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for ContrLocalRows<Rows> {
    const NAME: Ident = Ident::new("ContrLocalRows");
    const SIZE: usize = BatchHalf::<Rows>::SIZE / ContrRowGroups::<Rows>::SIZE;
}

#[derive(Clone, Debug)]
struct WeightOutputs<Ag, Streams>(PhantomData<(Ag, Streams)>);

impl<Ag: AxisName, Streams: AxisName> AxisName for WeightOutputs<Ag, Streams> {
    const NAME: Ident = Ident::new("WeightOutputs");
    const SIZE: usize = Ag::SIZE * Dest::<Streams>::SIZE * WeightPart::SIZE;
}

#[derive(Clone, Debug)]
struct PackWidth<Streams>(PhantomData<Streams>);

impl<Streams: AxisName> AxisName for PackWidth<Streams> {
    const NAME: Ident = Ident::new("PackWidth");
    const SIZE: usize = if Streams::SIZE.is_multiple_of(2) {
        2
    } else {
        1
    };
}

#[derive(Clone, Debug)]
struct BatchRows<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for BatchRows<Rows> {
    const NAME: Ident = Ident::new("BatchRows");
    const SIZE: usize = if Rows::SIZE <= 128 { Rows::SIZE } else { 128 };
}

/// Projects RMS-normalized joined streams with hi/lo BF16 weight parts into per-row `pre`, `post`,
/// and Sinkhorn-balanced `H_res` coefficients.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Parts, Scale, Base))]
pub struct Coefficients<
    Streams: AxisName,
    Hidden: AxisName,
    const ITERS: usize = SINKHORN_ITERS,
    const EPSILON: usize = { self::EPSILON },
    Chips: M = Chip,
    Parts = PartsHbm<Chips, Streams, Hidden>,
    Scale = GroupAffineHbm<Chips, Streams>,
    Base = GroupAffineHbm<Chips, Streams>,
> {
    pub parts: Parts,
    pub scale: Scale,
    pub base: Base,
    shape: PhantomData<(Streams, Hidden, Chips)>,
}

impl<
    Streams: AxisName,
    Hidden: AxisName,
    const ITERS: usize,
    const EPSILON: usize,
    Chips: M,
    Parts,
    Scale,
    Base,
> Coefficients<Streams, Hidden, ITERS, EPSILON, Chips, Parts, Scale, Base>
{
    /// Constructs a coefficient projection leaf from hi/lo BF16 weight parts and FP32 affine terms.
    pub const fn new(parts: Parts, scale: Scale, base: Base) -> Self {
        Self {
            parts,
            scale,
            base,
            shape: PhantomData,
        }
    }

    /// Returns the decoded FP32 stabilization epsilon.
    pub const fn epsilon() -> f32 {
        decode_eps::<EPSILON>()
    }
}

impl<
    Streams: AxisName,
    Hidden: AxisName,
    const ITERS: usize,
    const EPSILON: usize,
    Chips: M,
    Parts,
    Scale,
    Base,
> Coefficients<Streams, Hidden, ITERS, EPSILON, Chips, Parts, Scale, Base>
where
    Parts: Borrow<PartsHbm<Chips, Streams, Hidden>>,
    Scale: Borrow<GroupAffineHbm<Chips, Streams>>,
    Base: Borrow<GroupAffineHbm<Chips, Streams>>,
{
    fn run_tiles<Rows: AxisName>(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        tiles: usize,
    ) -> SiteWeights<Chips, Rows, Streams> {
        self.run_groups::<Rows, true>(device, streams.view(), tiles)
    }

    pub(super) fn run_mix_tiles<Rows: AxisName>(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        tiles: usize,
    ) -> SiteWeights<Chips, Rows, Streams> {
        self.run_groups::<Rows, false>(device, streams.view(), tiles)
    }

    pub(super) fn run_mix_view<Rows: AxisName>(
        &self,
        device: &mut Device,
        streams: HbmTensorView<'_, bf16, Chips, m![Rows, Streams, Hidden]>,
        tiles: usize,
    ) -> SiteWeights<Chips, Rows, Streams> {
        self.run_groups::<Rows, false>(device, streams, tiles)
    }

    fn run_groups<Rows: AxisName, const WITH_PRE: bool>(
        &self,
        device: &mut Device,
        streams: HbmTensorView<'_, bf16, Chips, m![Rows, Streams, Hidden]>,
        tiles: usize,
    ) -> SiteWeights<Chips, Rows, Streams> {
        if const { can_batch_groups::<Rows, Streams, Hidden>() }
            && (tiles == Rows::SIZE / TileHeight::<Rows>::SIZE || Rows::SIZE <= 128)
        {
            type Br<R> = Symbol<BatchRows<R>>;
            // SAFETY: `can_batch_groups` guarantees `Rows <= 128`, so `BatchRows<Rows> == Rows`
            // and aliasing through `Br # Rows` is a zero-copy identity.
            let padded: HbmTensor<bf16, Chips, m![{ Br<Rows> } # Rows, Streams, Hidden]> =
                unsafe { streams.alias() };
            let capped: HbmTensor<bf16, Chips, m![{ Br<Rows> }, Streams, Hidden]> =
                unsafe { padded.view().alias() };
            let out = self.run_groups_batched::<BatchRows<Rows>, WITH_PRE>(device, capped.view());
            let pre_pad: HbmTensor<f32, Chips, m![{ Br<Rows> } # Rows, Eight]> =
                unsafe { out.pre.view().alias() };
            let post_pad: HbmTensor<
                f32,
                Chips,
                m![{ Br<Rows> } # Rows, { Symbol<Dest<Streams>> }],
            > = unsafe { out.post.view().alias() };
            let res_pad: HbmTensor<
                f32,
                Chips,
                m![{ Br<Rows> } # Rows, Streams, { Symbol<Dest<Streams>> }],
            > = unsafe { out.residual.view().alias() };
            return SiteWeights {
                pre: unsafe { pre_pad.view().alias() },
                post: unsafe { post_pad.view().alias() },
                residual: unsafe { res_pad.view().alias() },
            };
        }
        type D<S> = Symbol<Dest<S>>;
        type G<S> = Symbol<Groups<S>>;
        type J<S, H> = Symbol<Joined<S, H>>;
        type Jc<S, H> = Symbol<JoinChunk<S, H>>;
        type Th<R> = Symbol<TileHeight<R>>;

        const {
            assert!(
                Streams::SIZE >= 1 && Streams::SIZE <= 4,
                "hyper-connection coefficients support 1..=4 streams"
            );
            assert!(Hidden::SIZE.is_multiple_of(8));
        }

        let eps = const { decode_eps::<EPSILON>() };
        let mut pre: RowVecHbm<Chips, Rows, Eight> = HbmTensor::new();
        let mut post: PostHbm<Chips, Rows, Streams> = HbmTensor::new();
        let mut raw_logits: ResidualHbm<Chips, Rows, Streams> = HbmTensor::new();

        // SAFETY: a row's streams in order are its joined features.
        let joined = unsafe { streams.reshape::<Chips, m![Rows, { J<Streams, Hidden> }]>() };
        let parts_view = self.parts.borrow().view();
        let scale_view = self.scale.borrow().view();
        let base_view = self.base.borrow().view();

        let mut tile = 0;
        while tile + 1 < tiles {
            let mut x0: JoinedDm<bf16, Chips, Rows, Streams, Hidden> = DmTensor::new();
            joined
                .tile::<m![Rows / ({ Th<Rows> })], 1, m![
                    Rows / ({ Th<Rows> }) = 1 # (Rows / ({ Th<Rows> })),
                    Rows % ({ Th<Rows> }),
                    { J<Streams, Hidden> }
                ]>(tile)
                .to_dm_view(&mut device.tdma, x0.view_mut());
            let inv0 = inverse_rms::<Chips, Rows, Streams, Hidden, EPSILON>(device, &x0);
            let normed0 = scale_joined::<Chips, Rows, Streams, Hidden>(device, &x0, &inv0);

            let mut x1: JoinedDm<bf16, Chips, Rows, Streams, Hidden> = DmTensor::new();
            joined
                .tile::<m![Rows / ({ Th<Rows> })], 1, m![
                    Rows / ({ Th<Rows> }) = 1 # (Rows / ({ Th<Rows> })),
                    Rows % ({ Th<Rows> }),
                    { J<Streams, Hidden> }
                ]>(tile + 1)
                .to_dm_view(&mut device.tdma, x1.view_mut());
            let inv1 = inverse_rms::<Chips, Rows, Streams, Hidden, EPSILON>(device, &x1);
            let normed1 = scale_joined::<Chips, Rows, Streams, Hidden>(device, &x1, &inv1);

            #[unroll]
            for group in (if WITH_PRE { 0 } else { 1 })..Groups::<Streams>::SIZE {
                let hi_dm: GroupWeightDm<bf16, Chips, Rows, Streams, Hidden> = parts_view
                    .tile::<m![{ G<Streams> }], 1, m![
                        { G<Streams> } = 1 # ({ G<Streams> }),
                        { D<Streams> },
                        WeightPart,
                        { J<Streams, Hidden> }
                    ]>(group)
                    .tile::<m![WeightPart], 1, m![
                        { G<Streams> } = 1 # ({ G<Streams> }),
                        { D<Streams> },
                        WeightPart = 1 # WeightPart,
                        { J<Streams, Hidden> }
                    ]>(0)
                    .to_dm(&mut device.tdma);
                let lo_dm: GroupWeightDm<bf16, Chips, Rows, Streams, Hidden> = parts_view
                    .tile::<m![{ G<Streams> }], 1, m![
                        { G<Streams> } = 1 # ({ G<Streams> }),
                        { D<Streams> },
                        WeightPart,
                        { J<Streams, Hidden> }
                    ]>(group)
                    .tile::<m![WeightPart], 1, m![
                        { G<Streams> } = 1 # ({ G<Streams> }),
                        { D<Streams> },
                        WeightPart = 1 # WeightPart,
                        { J<Streams, Hidden> }
                    ]>(1)
                    .to_dm(&mut device.tdma);
                let lo_vrf: GroupWeightVrf<Chips, Rows, Streams, Hidden> = device
                    .sub
                    .begin(lo_dm.view())
                    .fetch::<
                        m![{ D<Streams> }, { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
                        m![{ J<Streams, Hidden> } % 8],
                    >()
                    .fetch_cast::<f32>()
                    .collect::<
                        m![{ D<Streams> }, { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
                        m![{ J<Streams, Hidden> } % 8],
                    >()
                    .to_vrf();
                let w_vrf: GroupWeightVrf<Chips, Rows, Streams, Hidden> = device
                    .main
                    .begin(hi_dm.view())
                    .fetch::<
                        m![{ D<Streams> }, { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
                        m![{ J<Streams, Hidden> } % 8],
                    >()
                    .fetch_cast::<f32>()
                    .collect::<
                        m![{ D<Streams> }, { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
                        m![{ J<Streams, Hidden> } % 8],
                    >()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![
                            { D<Streams> },
                            { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 4
                        ],
                        m![{ J<Streams, Hidden> } % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::AddF, &lo_vrf)
                    .vector_widen_concat::<
                        m![{ D<Streams> }, { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
                        m![{ J<Streams, Hidden> } % 8],
                    >()
                    .vector_final()
                    .to_vrf(&mut device.sub);

                let p0 = dot_partials::<Chips, Rows, Streams, Hidden>(device, &normed0, &w_vrf);
                let p1 = dot_partials::<Chips, Rows, Streams, Hidden>(device, &normed1, &w_vrf);
                let g_scale = load_affine::<Chips, Rows, Streams, _>(
                    device,
                    scale_view.tile::<
                        m![{ G<Streams> }],
                        1,
                        m![{ G<Streams> } = 1 # ({ G<Streams> }), { D<Streams> }],
                    >(group),
                );
                let g_base = load_affine::<Chips, Rows, Streams, _>(
                    device,
                    base_view.tile::<
                        m![{ G<Streams> }],
                        1,
                        m![{ G<Streams> } = 1 # ({ G<Streams> }), { D<Streams> }],
                    >(group),
                );

                if group == 0 {
                    let t0 = reduce_and_activate::<Chips, Rows, Streams, _>(
                        device,
                        &p0,
                        &g_scale,
                        &g_base,
                        Activation::SigmoidPlusEps(eps),
                    );
                    store_pre::<Chips, Rows, Streams>(device, &t0, &mut pre, tile);
                    let t1 = reduce_and_activate::<Chips, Rows, Streams, _>(
                        device,
                        &p1,
                        &g_scale,
                        &g_base,
                        Activation::SigmoidPlusEps(eps),
                    );
                    store_pre::<Chips, Rows, Streams>(device, &t1, &mut pre, tile + 1);
                } else if group == 1 {
                    let t0 = reduce_and_activate::<Chips, Rows, Streams, _>(
                        device,
                        &p0,
                        &g_scale,
                        &g_base,
                        Activation::TwoSigmoid,
                    );
                    store_vec::<Chips, Rows, Streams>(device, &t0, &mut post, tile);
                    let t1 = reduce_and_activate::<Chips, Rows, Streams, _>(
                        device,
                        &p1,
                        &g_scale,
                        &g_base,
                        Activation::TwoSigmoid,
                    );
                    store_vec::<Chips, Rows, Streams>(device, &t1, &mut post, tile + 1);
                } else {
                    let src = group - 2;
                    let t0 = reduce_and_activate::<Chips, Rows, Streams, _>(
                        device,
                        &p0,
                        &g_scale,
                        &g_base,
                        Activation::Linear,
                    );
                    store_row::<Chips, Rows, Streams>(device, &t0, &mut raw_logits, tile, src);
                    let t1 = reduce_and_activate::<Chips, Rows, Streams, _>(
                        device,
                        &p1,
                        &g_scale,
                        &g_base,
                        Activation::Linear,
                    );
                    store_row::<Chips, Rows, Streams>(device, &t1, &mut raw_logits, tile + 1, src);
                }
            }
            tile += 2;
        }
        if tile < tiles {
            let mut x: JoinedDm<bf16, Chips, Rows, Streams, Hidden> = DmTensor::new();
            joined
                .tile::<m![Rows / ({ Th<Rows> })], 1, m![
                    Rows / ({ Th<Rows> }) = 1 # (Rows / ({ Th<Rows> })),
                    Rows % ({ Th<Rows> }),
                    { J<Streams, Hidden> }
                ]>(tile)
                .to_dm_view(&mut device.tdma, x.view_mut());

            let inverse = inverse_rms::<Chips, Rows, Streams, Hidden, EPSILON>(device, &x);
            let normed = scale_joined::<Chips, Rows, Streams, Hidden>(device, &x, &inverse);

            #[unroll]
            for group in (if WITH_PRE { 0 } else { 1 })..Groups::<Streams>::SIZE {
                let hi_dm: GroupWeightDm<bf16, Chips, Rows, Streams, Hidden> = parts_view
                    .tile::<m![{ G<Streams> }], 1, m![
                        { G<Streams> } = 1 # ({ G<Streams> }),
                        { D<Streams> },
                        WeightPart,
                        { J<Streams, Hidden> }
                    ]>(group)
                    .tile::<m![WeightPart], 1, m![
                        { G<Streams> } = 1 # ({ G<Streams> }),
                        { D<Streams> },
                        WeightPart = 1 # WeightPart,
                        { J<Streams, Hidden> }
                    ]>(0)
                    .to_dm(&mut device.tdma);
                let lo_dm: GroupWeightDm<bf16, Chips, Rows, Streams, Hidden> = parts_view
                    .tile::<m![{ G<Streams> }], 1, m![
                        { G<Streams> } = 1 # ({ G<Streams> }),
                        { D<Streams> },
                        WeightPart,
                        { J<Streams, Hidden> }
                    ]>(group)
                    .tile::<m![WeightPart], 1, m![
                        { G<Streams> } = 1 # ({ G<Streams> }),
                        { D<Streams> },
                        WeightPart = 1 # WeightPart,
                        { J<Streams, Hidden> }
                    ]>(1)
                    .to_dm(&mut device.tdma);

                let lo_vrf: GroupWeightVrf<Chips, Rows, Streams, Hidden> = device
                    .sub
                    .begin(lo_dm.view())
                    .fetch::<
                        m![{ D<Streams> }, { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
                        m![{ J<Streams, Hidden> } % 8],
                    >()
                    .fetch_cast::<f32>()
                    .collect::<
                        m![{ D<Streams> }, { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
                        m![{ J<Streams, Hidden> } % 8],
                    >()
                    .to_vrf();

                let w_vrf: GroupWeightVrf<Chips, Rows, Streams, Hidden> = device
                    .main
                    .begin(hi_dm.view())
                    .fetch::<
                        m![{ D<Streams> }, { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
                        m![{ J<Streams, Hidden> } % 8],
                    >()
                    .fetch_cast::<f32>()
                    .collect::<
                        m![{ D<Streams> }, { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
                        m![{ J<Streams, Hidden> } % 8],
                    >()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![
                            { D<Streams> },
                            { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 4
                        ],
                        m![{ J<Streams, Hidden> } % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::AddF, &lo_vrf)
                    .vector_widen_concat::<
                        m![{ D<Streams> }, { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
                        m![{ J<Streams, Hidden> } % 8],
                    >()
                    .vector_final()
                    .to_vrf(&mut device.sub);

                let partials =
                    dot_partials::<Chips, Rows, Streams, Hidden>(device, &normed, &w_vrf);
                let g_scale = load_affine::<Chips, Rows, Streams, _>(
                    device,
                    scale_view.tile::<
                        m![{ G<Streams> }],
                        1,
                        m![{ G<Streams> } = 1 # ({ G<Streams> }), { D<Streams> }],
                    >(group),
                );
                let g_base = load_affine::<Chips, Rows, Streams, _>(
                    device,
                    base_view.tile::<
                        m![{ G<Streams> }],
                        1,
                        m![{ G<Streams> } = 1 # ({ G<Streams> }), { D<Streams> }],
                    >(group),
                );

                if group == 0 {
                    let tile_pre = reduce_and_activate::<Chips, Rows, Streams, _>(
                        device,
                        &partials,
                        &g_scale,
                        &g_base,
                        Activation::SigmoidPlusEps(eps),
                    );
                    store_pre::<Chips, Rows, Streams>(device, &tile_pre, &mut pre, tile);
                } else if group == 1 {
                    let tile_post = reduce_and_activate::<Chips, Rows, Streams, _>(
                        device,
                        &partials,
                        &g_scale,
                        &g_base,
                        Activation::TwoSigmoid,
                    );
                    store_vec::<Chips, Rows, Streams>(device, &tile_post, &mut post, tile);
                } else {
                    let src = group - 2;
                    let tile_row = reduce_and_activate::<Chips, Rows, Streams, _>(
                        device,
                        &partials,
                        &g_scale,
                        &g_base,
                        Activation::Linear,
                    );
                    store_row::<Chips, Rows, Streams>(
                        device,
                        &tile_row,
                        &mut raw_logits,
                        tile,
                        src,
                    );
                }
            }
        }

        let residual = Sinkhorn::<Streams, ITERS, EPSILON>::new().forward(device, &raw_logits);
        SiteWeights {
            pre,
            post,
            residual,
        }
    }

    fn run_groups_batched<Rows: AxisName, const WITH_PRE: bool>(
        &self,
        device: &mut Device,
        streams: HbmTensorView<'_, bf16, Chips, m![Rows, Streams, Hidden]>,
    ) -> SiteWeights<Chips, Rows, Streams> {
        type D<S> = Symbol<Dest<S>>;
        type Mg<S> = Symbol<MixGroups<S>>;
        type J<S, H> = Symbol<Joined<S, H>>;
        type Cj<S, H> = Symbol<ContrJoinChunk<S, H>>;
        type Ch<R> = Symbol<BatchHalf<R>>;
        type Rg<R> = Symbol<ContrRowGroups<R>>;
        type Lr<R> = Symbol<ContrLocalRows<R>>;
        type Bcl<R> = m![R / ({ Ch<R> }) # 2];
        type Cjs<R, S, H> =
            m![R % ({ Ch<R> }) / ({ Lr<R> }) # 4, { J<S, H> } / ({ Cj<S, H> }) # 64];
        type RedSl<R> = m![R % ({ Ch<R> }) / ({ Lr<R> }) # 4, 1 # 64];

        let eps = const { decode_eps::<EPSILON>() };
        let total = const { Joined::<Streams, Hidden>::SIZE as f32 };
        let active_slices = const {
            (Joined::<Streams, Hidden>::SIZE / ContrJoinChunk::<Streams, Hidden>::SIZE) as f32
        };
        let eps_part = eps / active_slices;

        // SAFETY: a row's streams in order are its joined features.
        let joined = unsafe { streams.reshape::<Chips, m![Rows, { J<Streams, Hidden> }]>() };
        let x: DmTensor<
            bf16,
            Chips,
            Bcl<Rows>,
            Cjs<Rows, Streams, Hidden>,
            m![Rows % ({ Lr<Rows> }), { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> })],
        > = joined.to_dm(&mut device.tdma);

        let squares: DmTensor<f32, Chips, Bcl<Rows>, RedSl<Rows>, m![Rows % ({ Lr<Rows> }), 1 # 8]> =
            device
                .main
                .begin(x.view())
                .fetch::<
                    m![Rows % ({ Lr<Rows> }), { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> }) / 8],
                    m![{ J<Streams, Hidden> } % 8],
                >()
                .fetch_cast::<f32>()
                .collect::<
                    m![Rows % ({ Lr<Rows> }), { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> }) / 8],
                    m![{ J<Streams, Hidden> } % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Rows % ({ Lr<Rows> }), { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> }) / 4],
                    m![{ J<Streams, Hidden> } % 4],
                >()
                .vector_fp_binary_with_mode(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    BinaryArgMode::Mode00,
                    0.0f32,
                )
                .vector_intra_slice_reduce::<
                    Joined<Streams, Hidden>,
                    m![Rows % ({ Lr<Rows> })],
                    m![1 # 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_fp_div(total)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Add, eps_part)
                .vector_inter_slice_reduce::<RedSl<Rows>, m![Rows % ({ Lr<Rows> })]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
        // SAFETY: inter-slice add leaves every row's statistic broadcast across all 64 feature slices.
        let squares_bc: DmTensor<
            f32,
            Chips,
            Bcl<Rows>,
            Cjs<Rows, Streams, Hidden>,
            m![Rows % ({ Lr<Rows> }), 1 # 8],
        > = unsafe { squares.reshape() };
        let inv: VrfTensor<
            f32,
            Chips,
            Bcl<Rows>,
            Cjs<Rows, Streams, Hidden>,
            m![Rows % ({ Lr<Rows> }), 1 # 8],
        > = device
            .sub
            .begin(squares_bc.view())
            .fetch::<m![Rows % ({ Lr<Rows> })], m![1 # 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Rows % ({ Lr<Rows> })], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf();

        let normed: DmTensor<
            bf16,
            Chips,
            Bcl<Rows>,
            Cjs<Rows, Streams, Hidden>,
            m![Rows % ({ Lr<Rows> }), { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> })],
        > = device
            .main
            .begin(x.view())
            .fetch::<
                m![Rows % ({ Lr<Rows> }), { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> }) / 8],
                m![{ J<Streams, Hidden> } % 8],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![Rows % ({ Lr<Rows> }), { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> }) / 8],
                m![{ J<Streams, Hidden> } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Rows % ({ Lr<Rows> }), { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> }) / 4],
                m![{ J<Streams, Hidden> } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv)
            .vector_widen_concat::<
                m![Rows % ({ Lr<Rows> }), { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> }) / 8],
                m![{ J<Streams, Hidden> } % 8],
            >()
            .vector_final()
            .cast::<bf16, m![{ J<Streams, Hidden> } % 8 # 16]>()
            .commit_trim::<m![{ J<Streams, Hidden> } % 8]>()
            .commit();

        if !WITH_PRE && const { Streams::SIZE == 4 } {
            // SAFETY: `Streams == 4` implies `Groups == 6` and `MixGroups == 5`; offset 1 skips unused `pre`.
            let parts_5: DmTensor<
                bf16,
                Chips,
                Bcl<Rows>,
                m![{ Rg<Rows> } # 4, { J<Streams, Hidden> } / ({ Cj<Streams, Hidden> }) # 64],
                m![
                    WeightPart,
                    Six = 5,
                    { D<Streams> },
                    { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> })
                ],
            > = unsafe {
                self.parts
                    .borrow()
                    .view()
                    .reshape::<Chips, m![Six, { D<Streams> }, WeightPart, { J<Streams, Hidden> }]>()
            }
            .tile::<m![Six], 5, m![Six = 5 # 6, { D<Streams> }, WeightPart, { J<Streams, Hidden> }]>(
                1,
            )
            .to_dm(&mut device.tdma);
            let scale_5: DmTensor<
                f32,
                Chips,
                Bcl<Rows>,
                m![{ Rg<Rows> } # 4, 1 # 64],
                m![Six = 5, { D<Streams> }],
            > = unsafe {
                self.scale
                    .borrow()
                    .view()
                    .reshape::<Chips, m![Six, { D<Streams> }]>()
            }
            .tile::<m![Six], 5, m![Six = 5 # 6, { D<Streams> }]>(1)
            .to_dm(&mut device.tdma);
            let base_5: DmTensor<
                f32,
                Chips,
                Bcl<Rows>,
                m![{ Rg<Rows> } # 4, 1 # 64],
                m![Six = 5, { D<Streams> }],
            > = unsafe {
                self.base
                    .borrow()
                    .view()
                    .reshape::<Chips, m![Six, { D<Streams> }]>()
            }
            .tile::<m![Six], 5, m![Six = 5 # 6, { D<Streams> }]>(1)
            .to_dm(&mut device.tdma);
            let parts_dm: DmTensor<
                bf16,
                Chips,
                Bcl<Rows>,
                Cjs<Rows, Streams, Hidden>,
                m![
                    WeightPart,
                    { Mg<Streams> },
                    { D<Streams> },
                    { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> })
                ],
            > = unsafe { parts_5.reshape() };
            let scale_dm: DmTensor<
                f32,
                Chips,
                Bcl<Rows>,
                RedSl<Rows>,
                m![{ Mg<Streams> }, { D<Streams> }],
            > = unsafe { scale_5.reshape() };
            let base_dm: DmTensor<
                f32,
                Chips,
                Bcl<Rows>,
                RedSl<Rows>,
                m![{ Mg<Streams> }, { D<Streams> }],
            > = unsafe { base_5.reshape() };
            self.project_active_groups::<Rows, MixGroups<Streams>, false>(
                device, &normed, parts_dm, scale_dm, base_dm,
            )
        } else {
            let parts_bc: DmTensor<
                bf16,
                Chips,
                Bcl<Rows>,
                m![{ Rg<Rows> } # 4, { J<Streams, Hidden> } / ({ Cj<Streams, Hidden> }) # 64],
                m![
                    WeightPart,
                    { Symbol<Groups<Streams>> },
                    { D<Streams> },
                    { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> })
                ],
            > = self.parts.borrow().view().to_dm(&mut device.tdma);
            let scale_bc: DmTensor<
                f32,
                Chips,
                Bcl<Rows>,
                m![{ Rg<Rows> } # 4, 1 # 64],
                m![{ Symbol<Groups<Streams>> }, { D<Streams> }],
            > = self.scale.borrow().view().to_dm(&mut device.tdma);
            let base_bc: DmTensor<
                f32,
                Chips,
                Bcl<Rows>,
                m![{ Rg<Rows> } # 4, 1 # 64],
                m![{ Symbol<Groups<Streams>> }, { D<Streams> }],
            > = self.base.borrow().view().to_dm(&mut device.tdma);
            // SAFETY: broadcast weight and affine copies match across all row-group slices.
            let parts_dm: DmTensor<
                bf16,
                Chips,
                Bcl<Rows>,
                Cjs<Rows, Streams, Hidden>,
                m![
                    WeightPart,
                    { Symbol<Groups<Streams>> },
                    { D<Streams> },
                    { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> })
                ],
            > = unsafe { parts_bc.reshape() };
            let scale_dm: DmTensor<
                f32,
                Chips,
                Bcl<Rows>,
                RedSl<Rows>,
                m![{ Symbol<Groups<Streams>> }, { D<Streams> }],
            > = unsafe { scale_bc.reshape() };
            let base_dm: DmTensor<
                f32,
                Chips,
                Bcl<Rows>,
                RedSl<Rows>,
                m![{ Symbol<Groups<Streams>> }, { D<Streams> }],
            > = unsafe { base_bc.reshape() };
            self.project_active_groups::<Rows, Groups<Streams>, WITH_PRE>(
                device, &normed, parts_dm, scale_dm, base_dm,
            )
        }
    }

    fn project_active_groups<Rows: AxisName, Ag: AxisName, const HAS_PRE: bool>(
        &self,
        device: &mut Device,
        normed: &DmTensor<
            bf16,
            Chips,
            m![Rows / ({ Symbol<BatchHalf<Rows>> }) # 2],
            m![
                Rows % ({ Symbol<BatchHalf<Rows>> }) / ({ Symbol<ContrLocalRows<Rows>> }) # 4,
                { Symbol<Joined<Streams, Hidden>> } / ({ Symbol<ContrJoinChunk<Streams, Hidden>> }) # 64
            ],
            m![
                Rows % ({ Symbol<ContrLocalRows<Rows>> }),
                { Symbol<Joined<Streams, Hidden>> } % ({ Symbol<ContrJoinChunk<Streams, Hidden>> })
            ],
        >,
        parts_dm: DmTensor<
            bf16,
            Chips,
            m![Rows / ({ Symbol<BatchHalf<Rows>> }) # 2],
            m![
                Rows % ({ Symbol<BatchHalf<Rows>> }) / ({ Symbol<ContrLocalRows<Rows>> }) # 4,
                { Symbol<Joined<Streams, Hidden>> } / ({ Symbol<ContrJoinChunk<Streams, Hidden>> }) # 64
            ],
            m![
                WeightPart,
                Ag,
                { Symbol<Dest<Streams>> },
                { Symbol<Joined<Streams, Hidden>> } % ({ Symbol<ContrJoinChunk<Streams, Hidden>> })
            ],
        >,
        scale_dm: DmTensor<
            f32,
            Chips,
            m![Rows / ({ Symbol<BatchHalf<Rows>> }) # 2],
            m![
                Rows % ({ Symbol<BatchHalf<Rows>> }) / ({ Symbol<ContrLocalRows<Rows>> }) # 4,
                1 # 64
            ],
            m![Ag, { Symbol<Dest<Streams>> }],
        >,
        base_dm: DmTensor<
            f32,
            Chips,
            m![Rows / ({ Symbol<BatchHalf<Rows>> }) # 2],
            m![
                Rows % ({ Symbol<BatchHalf<Rows>> }) / ({ Symbol<ContrLocalRows<Rows>> }) # 4,
                1 # 64
            ],
            m![Ag, { Symbol<Dest<Streams>> }],
        >,
    ) -> SiteWeights<Chips, Rows, Streams> {
        type D<S> = Symbol<Dest<S>>;
        type J<S, H> = Symbol<Joined<S, H>>;
        type Cj<S, H> = Symbol<ContrJoinChunk<S, H>>;
        type Ch<R> = Symbol<BatchHalf<R>>;
        type Lr<R> = Symbol<ContrLocalRows<R>>;
        type Bcl<R> = m![R / ({ Ch<R> }) # 2];
        type Cjs<R, S, H> =
            m![R % ({ Ch<R> }) / ({ Lr<R> }) # 4, { J<S, H> } / ({ Cj<S, H> }) # 64];
        type RedSl<R> = m![R % ({ Ch<R> }) / ({ Lr<R> }) # 4, 1 # 64];
        type Wo<A, S> = Symbol<WeightOutputs<A, S>>;

        let eps = const { decode_eps::<EPSILON>() };
        let post_idx: usize = if const { Ag::SIZE == Streams::SIZE + 2 } {
            1
        } else {
            0
        };
        let res_start: usize = post_idx + 1;

        // SAFETY: `Ag * Dest * WeightPart == WeightOutputs` in contiguous output-row order.
        let parts_flat = unsafe {
            parts_dm.view().reshape::<
                Chips,
                Bcl<Rows>,
                Cjs<Rows, Streams, Hidden>,
                m![{ Wo<Ag, Streams> }, { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> })],
            >()
        };
        let w_trf: TrfTensor<
            bf16,
            Chips,
            Bcl<Rows>,
            Cjs<Rows, Streams, Hidden>,
            m![{ Wo<Ag, Streams> } % 8],
            m![{ Wo<Ag, Streams> } / 8, { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> })],
        > = device
            .sub
            .begin(parts_flat)
            .fetch::<m![
                { Wo<Ag, Streams> } % 8,
                { Wo<Ag, Streams> } / 8,
                { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> }) / 16
            ], m![{ J<Streams, Hidden> } % 16]>()
            .collect::<m![
                { Wo<Ag, Streams> } % 8,
                { Wo<Ag, Streams> } / 8,
                { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> }) / 16
            ], m![{ J<Streams, Hidden> } % 16]>()
            .to_trf();

        // Contract `[Lr, 160]` x `[WeightOutputs, 160]` on the Tensor Unit and reduce across 64 unpadded slices.
        let sum_w: DmTensor<
            f32,
            Chips,
            Bcl<Rows>,
            RedSl<Rows>,
            m![Rows % ({ Lr<Rows> }), { Wo<Ag, Streams> }],
        > = device
            .main
            .begin(normed.view())
            .fetch::<
                m![Rows % ({ Lr<Rows> }), { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> }) / 16],
                m![{ J<Streams, Hidden> } % 16],
            >()
            .collect::<
                m![Rows % ({ Lr<Rows> }), { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> }) / 16],
                m![{ J<Streams, Hidden> } % 16],
            >()
            .contract_outer::<
                m![
                    Rows % ({ Lr<Rows> }),
                    { J<Streams, Hidden> } % ({ Cj<Streams, Hidden> }) / 32,
                    { Wo<Ag, Streams> } / 8
                ],
                m![{ J<Streams, Hidden> } % 32],
                _,
                _,
                _,
            >(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![Rows % ({ Lr<Rows> }), { Wo<Ag, Streams> } / 8]>()
            .contract_lane::<
                m![Rows % ({ Lr<Rows> }), { Wo<Ag, Streams> } / 8],
                m![{ Wo<Ag, Streams> } % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<RedSl<Rows>, m![Rows % ({ Lr<Rows> }), { Wo<Ag, Streams> } / 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![{ Wo<Ag, Streams> } % 8]>()
            .commit();

        // SAFETY: `WeightOutputs == WeightPart * Ag * Dest` in contiguous row order.
        let sum_parts = unsafe {
            sum_w.view().reshape::<
                Chips,
                Bcl<Rows>,
                RedSl<Rows>,
                m![Rows % ({ Lr<Rows> }), WeightPart, Ag, { D<Streams> }],
            >()
        };
        let sum_d: DmTensor<
            f32,
            Chips,
            Bcl<Rows>,
            RedSl<Rows>,
            m![Rows % ({ Lr<Rows> }), Ag, { D<Streams> }],
        > = device
            .main
            .begin(sum_parts)
            .fetch::<m![Rows % ({ Lr<Rows> }), Ag, WeightPart], m![{ D<Streams> } # 8]>()
            .collect::<m![Rows % ({ Lr<Rows> }), Ag, WeightPart], m![{ D<Streams> } # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![{ D<Streams> } # 4]>()
            .vector_intra_slice_reduce::<
                WeightPart,
                m![Rows % ({ Lr<Rows> }), Ag],
                m![{ D<Streams> } # 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![{ D<Streams> } # 8]>()
            .vector_final()
            .commit_trim::<m![{ D<Streams> }]>()
            .commit();

        let g_scale: VrfTensor<f32, Chips, Bcl<Rows>, RedSl<Rows>, m![Ag, { D<Streams> } # 8]> =
            device
                .sub
                .begin(scale_dm.view())
                .fetch::<m![Ag], m![{ D<Streams> } # 8]>()
                .collect::<m![Ag], m![{ D<Streams> } # 8]>()
                .to_vrf();
        let g_base: VrfTensor<f32, Chips, Bcl<Rows>, RedSl<Rows>, m![Ag, { D<Streams> } # 8]> =
            device
                .sub
                .begin(base_dm.view())
                .fetch::<m![Ag], m![{ D<Streams> } # 8]>()
                .collect::<m![Ag], m![{ D<Streams> } # 8]>()
                .to_vrf();
        let linear_rg: DmTensor<
            f32,
            Chips,
            Bcl<Rows>,
            RedSl<Rows>,
            m![Rows % ({ Lr<Rows> }), Ag, { D<Streams> }],
        > = device
            .main
            .begin(sum_d.view())
            .fetch::<m![Rows % ({ Lr<Rows> }), Ag], m![{ D<Streams> } # 8]>()
            .collect::<m![Rows % ({ Lr<Rows> }), Ag], m![{ D<Streams> } # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![{ D<Streams> } # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &g_scale)
            .vector_fp_binary(FpBinaryOp::AddF, &g_base)
            .vector_widen_pad::<m![{ D<Streams> } # 8]>()
            .vector_final()
            .commit_trim::<m![{ D<Streams> }]>()
            .commit();

        let mut pre: RowVecHbm<Chips, Rows, Eight> = HbmTensor::new();
        if HAS_PRE {
            let g0 = linear_rg
                .view()
                .tile::<m![Ag], 1, m![Rows % ({ Lr<Rows> }), Ag = 1 # Ag, { D<Streams> }]>(0);
            let pre_rg: DmTensor<
                f32,
                Chips,
                Bcl<Rows>,
                RedSl<Rows>,
                m![Rows % ({ Lr<Rows> }), Eight],
            > = device
                .main
                .begin(g0)
                .fetch::<m![Rows % ({ Lr<Rows> })], m![{ D<Streams> } # 8]>()
                .collect::<m![Rows % ({ Lr<Rows> })], m![{ D<Streams> } # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![{ D<Streams> } # 4]>()
                .vector_fp_unary(FpUnaryOp::Sigmoid)
                .vector_widen_pad::<m![{ D<Streams> } # 8]>()
                .vector_clip(ClipBinaryOpF32::Add, eps)
                .vector_final()
                .commit_trim::<m![Eight]>()
                .commit();
            let pre_staged: DmTensor<
                f32,
                Chips,
                Bcl<Rows>,
                m![1 # 256],
                m![Rows % ({ Ch<Rows> }), Eight],
            > = pre_rg.to_dm(&mut device.tdma);
            pre_staged
                .view()
                .to_hbm_view(&mut device.tdma, pre.view_mut());
        }

        let g_post = linear_rg
            .view()
            .tile::<m![Ag], 1, m![Rows % ({ Lr<Rows> }), Ag = 1 # Ag, { D<Streams> }]>(post_idx);
        let post_rg: DmTensor<
            f32,
            Chips,
            Bcl<Rows>,
            RedSl<Rows>,
            m![Rows % ({ Lr<Rows> }), { D<Streams> }],
        > = device
            .main
            .begin(g_post)
            .fetch::<m![Rows % ({ Lr<Rows> })], m![{ D<Streams> } # 8]>()
            .collect::<m![Rows % ({ Lr<Rows> })], m![{ D<Streams> } # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![{ D<Streams> } # 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 2.0f32)
            .vector_widen_pad::<m![{ D<Streams> } # 8]>()
            .vector_final()
            .commit_trim::<m![{ D<Streams> }]>()
            .commit();
        let post_staged: DmTensor<
            f32,
            Chips,
            Bcl<Rows>,
            m![1 # 256],
            m![Rows % ({ Ch<Rows> }), { D<Streams> }],
        > = post_rg.to_dm(&mut device.tdma);
        let post: PostHbm<Chips, Rows, Streams> = post_staged.to_hbm(&mut device.tdma);

        let mut raw_dm: DmTensor<
            f32,
            Chips,
            Bcl<Rows>,
            RedSl<Rows>,
            m![Rows % ({ Lr<Rows> }), Streams, { D<Streams> }],
        > = DmTensor::new();
        #[unroll]
        for src in 0..Streams::SIZE {
            linear_rg
                .view()
                .tile::<m![Ag], 1, m![Rows % ({ Lr<Rows> }), Ag = 1 # Ag, { D<Streams> }]>(
                    res_start + src,
                )
                .to_dm_view(
                    &mut device.tdma,
                    raw_dm.view_mut().tile::<
                        m![Streams],
                        1,
                        m![Rows % ({ Lr<Rows> }), Streams = 1 #{!} Streams, { D<Streams> }],
                    >(src),
                );
        }
        let mut bal_out: DmTensor<
            f32,
            Chips,
            Bcl<Rows>,
            RedSl<Rows>,
            m![Rows % ({ Lr<Rows> }), Streams, { D<Streams> }],
        > = DmTensor::new();
        Sinkhorn::<Streams, ITERS, EPSILON>::balance_dm::<
            Chips,
            Bcl<Rows>,
            RedSl<Rows>,
            m![Rows % ({ Lr<Rows> })],
            Streams,
            Dest<Streams>,
            _,
        >(device, raw_dm.view(), bal_out.view_mut());
        let residual: ResidualHbm<Chips, Rows, Streams> = if const {
            ContrRowGroups::<Rows>::SIZE > 1
                && (BatchHalf::<Rows>::SIZE / ContrRowGroups::<Rows>::SIZE)
                    * Streams::SIZE
                    * Dest::<Streams>::SIZE
                    * 4
                    < 256
        } {
            let bal_staged: DmTensor<
                f32,
                Chips,
                Bcl<Rows>,
                m![1 # 256],
                m![Rows % ({ Ch<Rows> }), Streams, { D<Streams> }],
            > = bal_out.to_dm(&mut device.tdma);
            bal_staged.to_hbm(&mut device.tdma)
        } else {
            bal_out.to_hbm(&mut device.tdma)
        };

        SiteWeights {
            pre,
            post,
            residual,
        }
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    const ITERS: usize,
    const EPSILON: usize,
    Parts,
    Scale,
    Base,
> Op<&StreamsHbm<Chips, Rows, Streams, Hidden>>
    for Coefficients<Streams, Hidden, ITERS, EPSILON, Chips, Parts, Scale, Base>
where
    Parts: Borrow<PartsHbm<Chips, Streams, Hidden>>,
    Scale: Borrow<GroupAffineHbm<Chips, Streams>>,
    Base: Borrow<GroupAffineHbm<Chips, Streams>>,
{
    type Output = SiteWeights<Chips, Rows, Streams>;

    fn forward(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
    ) -> Self::Output {
        let tiles = const { Rows::SIZE / TileHeight::<Rows>::SIZE };
        self.run_tiles(device, streams, tiles)
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    const ITERS: usize,
    const EPSILON: usize,
    Parts,
    Scale,
    Base,
> Op<&Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>>
    for Coefficients<Streams, Hidden, ITERS, EPSILON, Chips, Parts, Scale, Base>
where
    Parts: Borrow<PartsHbm<Chips, Streams, Hidden>>,
    Scale: Borrow<GroupAffineHbm<Chips, Streams>>,
    Base: Borrow<GroupAffineHbm<Chips, Streams>>,
{
    type Output = Live<SiteWeights<Chips, Rows, Streams>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        streams: &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
    ) -> Self::Output {
        let tiles = streams.count::<TileHeight<Rows>>();
        streams.with(self.run_tiles(device, streams.value(), tiles))
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    const ITERS: usize,
    const EPSILON: usize,
    Parts,
    Scale,
    Base,
> Op<(&StreamsHbm<Chips, Rows, Streams, Hidden>, &Value<Chips>)>
    for Coefficients<Streams, Hidden, ITERS, EPSILON, Chips, Parts, Scale, Base>
where
    Parts: Borrow<PartsHbm<Chips, Streams, Hidden>>,
    Scale: Borrow<GroupAffineHbm<Chips, Streams>>,
    Base: Borrow<GroupAffineHbm<Chips, Streams>>,
{
    type Output = SiteWeights<Chips, Rows, Streams>;

    fn forward(
        &self,
        device: &mut Device,
        (streams, count): (&StreamsHbm<Chips, Rows, Streams, Hidden>, &Value<Chips>),
    ) -> Self::Output {
        let tiles = Live::<(), Rows>::read(count).count::<TileHeight<Rows>>();
        self.run_tiles(device, streams, tiles)
    }
}

/// Projects RMS-normalized joined streams with native FP32 weights into final collapse weights
/// `sigmoid((x / rms(x)) . weight * scale + base) + eps`.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Weight, Scale, Base))]
pub struct HeadWeights<
    Streams: AxisName,
    Hidden: AxisName,
    const EPSILON: usize = { self::EPSILON },
    Chips: M = Chip,
    Weight = HeadWeightHbm<Chips, Streams, Hidden>,
    Scale = HeadAffineHbm<Chips, Streams>,
    Base = HeadAffineHbm<Chips, Streams>,
> {
    pub weight: Weight,
    pub scale: Scale,
    pub base: Base,
    shape: PhantomData<(Streams, Hidden, Chips)>,
}

impl<Streams: AxisName, Hidden: AxisName, const EPSILON: usize, Chips: M, Weight, Scale, Base>
    HeadWeights<Streams, Hidden, EPSILON, Chips, Weight, Scale, Base>
{
    /// Constructs a final collapse weight projection leaf.
    pub const fn new(weight: Weight, scale: Scale, base: Base) -> Self {
        Self {
            weight,
            scale,
            base,
            shape: PhantomData,
        }
    }

    /// Returns the decoded FP32 stabilization epsilon.
    pub const fn epsilon() -> f32 {
        decode_eps::<EPSILON>()
    }
}

impl<Streams: AxisName, Hidden: AxisName, const EPSILON: usize, Chips: M, Weight, Scale, Base>
    HeadWeights<Streams, Hidden, EPSILON, Chips, Weight, Scale, Base>
where
    Weight: Borrow<HeadWeightHbm<Chips, Streams, Hidden>>,
    Scale: Borrow<HeadAffineHbm<Chips, Streams>>,
    Base: Borrow<HeadAffineHbm<Chips, Streams>>,
{
    fn run_tiles<Rows: AxisName>(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        tiles: usize,
    ) -> RowVecHbm<Chips, Rows, Eight> {
        self.run_tiles_view(device, streams.view(), tiles)
    }

    fn run_tiles_view<Rows: AxisName>(
        &self,
        device: &mut Device,
        streams: HbmTensorView<'_, bf16, Chips, m![Rows, Streams, Hidden]>,
        tiles: usize,
    ) -> RowVecHbm<Chips, Rows, Eight> {
        type D<S> = Symbol<Dest<S>>;
        type J<S, H> = Symbol<Joined<S, H>>;
        type Jc<S, H> = Symbol<JoinChunk<S, H>>;
        type Th<R> = Symbol<TileHeight<R>>;

        const {
            assert!(
                Streams::SIZE >= 1 && Streams::SIZE <= 8,
                "head collapse weights support 1..=8 streams"
            );
            assert!(Hidden::SIZE.is_multiple_of(8));
        }

        let eps = const { decode_eps::<EPSILON>() };
        let w_dm: GroupWeightDm<f32, Chips, Rows, Streams, Hidden> =
            self.weight.borrow().view().to_dm(&mut device.tdma);
        let w_vrf: GroupWeightVrf<Chips, Rows, Streams, Hidden> = device
            .sub
            .begin(w_dm.view())
            .fetch::<
                m![{ D<Streams> }, { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
                m![{ J<Streams, Hidden> } % 8],
            >()
            .collect::<
                m![{ D<Streams> }, { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
                m![{ J<Streams, Hidden> } % 8],
            >()
            .to_vrf();
        let scale = load_affine::<Chips, Rows, Streams, _>(device, self.scale.borrow().view());
        let base = load_affine::<Chips, Rows, Streams, _>(device, self.base.borrow().view());

        let mut pre: RowVecHbm<Chips, Rows, Eight> = HbmTensor::new();
        // SAFETY: a row's streams in order are its joined features.
        let joined = unsafe { streams.reshape::<Chips, m![Rows, { J<Streams, Hidden> }]>() };
        for tile in 0..tiles {
            let mut x: JoinedDm<bf16, Chips, Rows, Streams, Hidden> = DmTensor::new();
            joined
                .tile::<m![Rows / ({ Th<Rows> })], 1, m![
                    Rows / ({ Th<Rows> }) = 1 # (Rows / ({ Th<Rows> })),
                    Rows % ({ Th<Rows> }),
                    { J<Streams, Hidden> }
                ]>(tile)
                .to_dm_view(&mut device.tdma, x.view_mut());

            let inverse = inverse_rms::<Chips, Rows, Streams, Hidden, EPSILON>(device, &x);
            let normed = scale_joined::<Chips, Rows, Streams, Hidden>(device, &x, &inverse);
            let partials = dot_partials::<Chips, Rows, Streams, Hidden>(device, &normed, &w_vrf);
            let tile_pre = reduce_and_activate::<Chips, Rows, Streams, _>(
                device,
                &partials,
                &scale,
                &base,
                Activation::SigmoidPlusEps(eps),
            );
            store_pre::<Chips, Rows, Streams>(device, &tile_pre, &mut pre, tile);
        }
        pre
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    const EPSILON: usize,
    Weight,
    Scale,
    Base,
> Op<&StreamsHbm<Chips, Rows, Streams, Hidden>>
    for HeadWeights<Streams, Hidden, EPSILON, Chips, Weight, Scale, Base>
where
    Weight: Borrow<HeadWeightHbm<Chips, Streams, Hidden>>,
    Scale: Borrow<HeadAffineHbm<Chips, Streams>>,
    Base: Borrow<HeadAffineHbm<Chips, Streams>>,
{
    type Output = RowVecHbm<Chips, Rows, Eight>;

    fn forward(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
    ) -> Self::Output {
        let tiles = const { Rows::SIZE / TileHeight::<Rows>::SIZE };
        self.run_tiles(device, streams, tiles)
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    const EPSILON: usize,
    Weight,
    Scale,
    Base,
> Op<&Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>>
    for HeadWeights<Streams, Hidden, EPSILON, Chips, Weight, Scale, Base>
where
    Weight: Borrow<HeadWeightHbm<Chips, Streams, Hidden>>,
    Scale: Borrow<HeadAffineHbm<Chips, Streams>>,
    Base: Borrow<HeadAffineHbm<Chips, Streams>>,
{
    type Output = Live<RowVecHbm<Chips, Rows, Eight>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        streams: &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
    ) -> Self::Output {
        let tiles = streams.count::<TileHeight<Rows>>();
        streams.with(self.run_tiles(device, streams.value(), tiles))
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    const EPSILON: usize,
    Weight,
    Scale,
    Base,
> Op<(&StreamsHbm<Chips, Rows, Streams, Hidden>, &Value<Chips>)>
    for HeadWeights<Streams, Hidden, EPSILON, Chips, Weight, Scale, Base>
where
    Weight: Borrow<HeadWeightHbm<Chips, Streams, Hidden>>,
    Scale: Borrow<HeadAffineHbm<Chips, Streams>>,
    Base: Borrow<HeadAffineHbm<Chips, Streams>>,
{
    type Output = RowVecHbm<Chips, Rows, Eight>;

    fn forward(
        &self,
        device: &mut Device,
        (streams, count): (&StreamsHbm<Chips, Rows, Streams, Hidden>, &Value<Chips>),
    ) -> Self::Output {
        let live = count.extent::<m![Rows]>();
        if const { Rows::SIZE > 8 && Rows::SIZE.is_multiple_of(8) } && live <= 8 {
            type Pr = Symbol<PrefixRows<8>>;
            // SAFETY: aliasing outer `Rows` as padded `8 # Rows` and then compact `8` views the first 8 contiguous rows without copying.
            let s_pad: HbmTensor<bf16, Chips, m![{ Pr } # Rows, Streams, Hidden]> =
                unsafe { streams.view().alias() };
            let s_compact: StreamsHbm<Chips, PrefixRows<8>, Streams, Hidden> =
                unsafe { s_pad.view().alias() };
            let small_pre = self.run_tiles_view::<PrefixRows<8>>(device, s_compact.view(), 1);
            let mut pre: RowVecHbm<Chips, Rows, Eight> = HbmTensor::new();
            // SAFETY: padded outer `Rows` targets the first 8 contiguous output rows.
            let dst = unsafe { pre.view_mut().reshape::<Chips, m![{ Pr } # Rows, Eight]>() };
            small_pre.view().to_hbm_view(&mut device.tdma, dst);
            pre
        } else if const { Rows::SIZE > 16 && Rows::SIZE.is_multiple_of(16) } && live <= 16 {
            type Pr = Symbol<PrefixRows<16>>;
            // SAFETY: aliasing outer `Rows` as padded `16 # Rows` and then compact `16` views the first 16 contiguous rows without copying.
            let s_pad: HbmTensor<bf16, Chips, m![{ Pr } # Rows, Streams, Hidden]> =
                unsafe { streams.view().alias() };
            let s_compact: StreamsHbm<Chips, PrefixRows<16>, Streams, Hidden> =
                unsafe { s_pad.view().alias() };
            let small_pre = self.run_tiles_view::<PrefixRows<16>>(device, s_compact.view(), 1);
            let mut pre: RowVecHbm<Chips, Rows, Eight> = HbmTensor::new();
            // SAFETY: padded outer `Rows` targets the first 16 contiguous output rows.
            let dst = unsafe { pre.view_mut().reshape::<Chips, m![{ Pr } # Rows, Eight]>() };
            small_pre.view().to_hbm_view(&mut device.tdma, dst);
            pre
        } else {
            let tiles = Live::<(), Rows>::read(count).count::<TileHeight<Rows>>();
            self.run_tiles(device, streams, tiles)
        }
    }
}

#[derive(Clone, Copy)]
enum Activation {
    SigmoidPlusEps(f32),
    TwoSigmoid,
    Linear,
}

const fn can_batch_groups<Rows: AxisName, Streams: AxisName, Hidden: AxisName>() -> bool {
    let j = Joined::<Streams, Hidden>::SIZE;
    let cj = ContrJoinChunk::<Streams, Hidden>::SIZE;
    Rows::SIZE <= 128
        && (Rows::SIZE <= 8 || Rows::SIZE.is_multiple_of(2))
        && Streams::SIZE.is_multiple_of(2)
        && Dest::<Streams>::SIZE <= 4
        && j.is_multiple_of(64 * 32)
        && j / cj == 64
        && Groups::<Streams>::SIZE * Dest::<Streams>::SIZE * WeightPart::SIZE * cj * 2 <= 32 * 1024
        && (Groups::<Streams>::SIZE * Dest::<Streams>::SIZE * WeightPart::SIZE).is_multiple_of(8)
}

fn load_affine<Chips: M, Rows: AxisName, Streams: AxisName, E: M>(
    device: &mut Device,
    values: HbmTensorView<'_, f32, Chips, E>,
) -> AffineVrf<Chips, Rows, Streams> {
    type D<S> = Symbol<Dest<S>>;

    let dm: TileDm<f32, Chips, Rows, m![1 # 256], m![{ D<Streams> }]> =
        values.to_dm(&mut device.tdma);
    device
        .sub
        .begin(dm.view())
        .fetch::<m![{ D<Streams> }], m![1 # 8]>()
        .collect::<m![{ D<Streams> }], m![1 # 8]>()
        .to_vrf()
}

fn inverse_rms<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    const EPSILON: usize,
>(
    device: &mut Device,
    x: &JoinedDm<bf16, Chips, Rows, Streams, Hidden>,
) -> StatVrf<Chips, Rows, Streams, Hidden> {
    type J<S, H> = Symbol<Joined<S, H>>;
    type Jc<S, H> = Symbol<JoinChunk<S, H>>;
    type Half<R> = Symbol<TileHalf<R>>;

    let total = const { Joined::<Streams, Hidden>::SIZE as f32 };
    let active_slices =
        const { (Joined::<Streams, Hidden>::SIZE / JoinChunk::<Streams, Hidden>::SIZE) as f32 };
    let eps_part = const { decode_eps::<EPSILON>() } / active_slices;

    let squares: StatDm<Chips, Rows, m![1 # 256]> = device
        .main
        .begin(x.view())
        .fetch::<
            m![Rows % ({ Half<Rows> }), { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
            m![{ J<Streams, Hidden> } % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![Rows % ({ Half<Rows> }), { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
            m![{ J<Streams, Hidden> } % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![Rows % ({ Half<Rows> }), { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 4],
            m![{ J<Streams, Hidden> } % 4],
        >()
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode00,
            0.0f32,
        )
        .vector_intra_slice_reduce::<
            Joined<Streams, Hidden>,
            m![Rows % ({ Half<Rows> })],
            m![1 # 4],
        >(IntraSliceReduceOpF32::Add)
        .vector_fp_div(total)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, eps_part)
        .vector_inter_slice_reduce::<m![1 # 256], m![Rows % ({ Half<Rows> })]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    // SAFETY: inter-slice add leaves every row's statistic broadcast across all feature slices.
    let squares: StatDm<Chips, Rows, JoinSlices<Streams, Hidden>> = unsafe { squares.reshape() };

    device
        .sub
        .begin(squares.view())
        .fetch::<m![Rows % ({ Half<Rows> })], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Rows % ({ Half<Rows> })], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf()
}

fn scale_joined<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName>(
    device: &mut Device,
    x: &JoinedDm<bf16, Chips, Rows, Streams, Hidden>,
    inverse: &StatVrf<Chips, Rows, Streams, Hidden>,
) -> JoinedDm<f32, Chips, Rows, Streams, Hidden> {
    type J<S, H> = Symbol<Joined<S, H>>;
    type Jc<S, H> = Symbol<JoinChunk<S, H>>;
    type Half<R> = Symbol<TileHalf<R>>;

    device
        .main
        .begin(x.view())
        .fetch::<
            m![Rows % ({ Half<Rows> }), { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
            m![{ J<Streams, Hidden> } % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![Rows % ({ Half<Rows> }), { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
            m![{ J<Streams, Hidden> } % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![Rows % ({ Half<Rows> }), { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 4],
            m![{ J<Streams, Hidden> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inverse)
        .vector_widen_concat::<
            m![Rows % ({ Half<Rows> }), { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8],
            m![{ J<Streams, Hidden> } % 8],
        >()
        .vector_final()
        .commit_trim::<m![{ J<Streams, Hidden> } % 8]>()
        .commit()
}

fn dot_partials<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName>(
    device: &mut Device,
    normed: &JoinedDm<f32, Chips, Rows, Streams, Hidden>,
    weight: &GroupWeightVrf<Chips, Rows, Streams, Hidden>,
) -> PartialsDm<Chips, Rows, Streams, JoinSlices<Streams, Hidden>> {
    type D<S> = Symbol<Dest<S>>;
    type J<S, H> = Symbol<Joined<S, H>>;
    type Jc<S, H> = Symbol<JoinChunk<S, H>>;
    type Half<R> = Symbol<TileHalf<R>>;

    device
        .main
        .begin(normed.view())
        .fetch::<
            m![
                Rows % ({ Half<Rows> }),
                { D<Streams> },
                { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8
            ],
            m![{ J<Streams, Hidden> } % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![
                Rows % ({ Half<Rows> }),
                { D<Streams> },
                { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 8
            ],
            m![{ J<Streams, Hidden> } % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![
                Rows % ({ Half<Rows> }),
                { D<Streams> },
                { J<Streams, Hidden> } % ({ Jc<Streams, Hidden> }) / 4
            ],
            m![{ J<Streams, Hidden> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight)
        .vector_intra_slice_reduce::<
            Joined<Streams, Hidden>,
            m![Rows % ({ Half<Rows> }), { D<Streams> }],
            m![1 # 4],
        >(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn reduce_and_activate<Chips: M, Rows: AxisName, Streams: AxisName, S: M>(
    device: &mut Device,
    partials: &PartialsDm<Chips, Rows, Streams, S>,
    scale: &AffineVrf<Chips, Rows, Streams>,
    base: &AffineVrf<Chips, Rows, Streams>,
    activation: Activation,
) -> TileVecDm<Chips, Rows, Streams> {
    type D<T> = Symbol<Dest<T>>;
    type Pw<T> = Symbol<PackWidth<T>>;
    type Half<R> = Symbol<TileHalf<R>>;

    let linear = device
        .main
        .begin(partials.view())
        .fetch::<m![Rows % ({ Half<Rows> }), { D<Streams> }], m![1 # 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Rows % ({ Half<Rows> }), { D<Streams> }], m![1 # 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<m![1 # 256], m![Rows % ({ Half<Rows> }), { D<Streams> }]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_fp_binary(FpBinaryOp::AddF, base);

    let finished = match activation {
        Activation::SigmoidPlusEps(eps) => linear
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, eps)
            .vector_final(),
        Activation::TwoSigmoid => linear
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 2.0f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final(),
        Activation::Linear => linear.vector_widen_pad::<m![1 # 8]>().vector_final(),
    };

    if const { Streams::SIZE.is_multiple_of(2) } {
        let packed: PackedTileDm<Chips, Rows, Streams> = finished
            .transpose::<
                m![Rows % ({ Half<Rows> }), { D<Streams> } / ({ Pw<Streams> })],
                m![{ D<Streams> } % ({ Pw<Streams> }) # 8],
            >()
            .commit_trim::<m![{ D<Streams> } % ({ Pw<Streams> })]>()
            .commit();
        // SAFETY: `Dest / Pw * Dest % Pw == Dest` in contiguous row order.
        unsafe { packed.reshape() }
    } else {
        let flits: PartialsDm<Chips, Rows, Streams, m![1 # 256]> =
            finished.commit_trim::<m![1 # 8]>().commit();
        let mut out: TileVecDm<Chips, Rows, Streams> = DmTensor::new();
        // SAFETY: each flit holds its scalar in lane 0 of 8 words.
        let padded = unsafe {
            flits.view().reshape::<
                Chips,
                TileCluster<Rows>,
                m![1 # 256],
                m![Rows % ({ Half<Rows> }), { D<Streams> }, Eight],
            >()
        };
        #[unroll]
        for dst in 0..Streams::SIZE {
            padded
                .tile::<
                    m![{ D<Streams> }],
                    1,
                    m![Rows % ({ Half<Rows> }), { D<Streams> } = 1 # ({ D<Streams> }), Eight],
                >(dst)
                .tile::<
                    m![Eight],
                    1,
                    m![
                        Rows % ({ Half<Rows> }),
                        { D<Streams> } = 1 # ({ D<Streams> }),
                        Eight = 1 # Eight
                    ],
                >(0)
                .to_dm_view(
                    &mut device.tdma,
                    out.view_mut().tile::<
                        m![{ D<Streams> }],
                        1,
                        m![Rows % ({ Half<Rows> }), { D<Streams> } = 1 #{!} ({ D<Streams> })],
                    >(dst),
                );
        }
        out
    }
}

fn store_pre<Chips: M, Rows: AxisName, Streams: AxisName>(
    device: &mut Device,
    values: &TileVecDm<Chips, Rows, Streams>,
    pre: &mut RowVecHbm<Chips, Rows, Eight>,
    tile: usize,
) {
    type D<T> = Symbol<Dest<T>>;
    type Th<R> = Symbol<TileHeight<R>>;
    type Half<R> = Symbol<TileHalf<R>>;

    let mut padded: TilePreDm<Chips, Rows> = DmTensor::new();
    // SAFETY: `Streams::SIZE <= 8`; active collapse weights occupy the first `Streams` lanes.
    values.view().to_dm_view(&mut device.tdma, unsafe {
        padded.view_mut().reshape::<
            Chips,
            TileCluster<Rows>,
            m![1 # 256],
            m![Rows % ({ Half<Rows> }), { D<Streams> } # 8],
        >()
    });
    padded.view().to_hbm_view(
        &mut device.tdma,
        pre.view_mut().tile::<m![Rows / ({ Th<Rows> })], 1, m![
            Rows / ({ Th<Rows> }) = 1 #{!} (Rows / ({ Th<Rows> })),
            Rows % ({ Th<Rows> }),
            Eight
        ]>(tile),
    );
}

fn store_vec<Chips: M, Rows: AxisName, Streams: AxisName>(
    device: &mut Device,
    values: &TileVecDm<Chips, Rows, Streams>,
    target: &mut PostHbm<Chips, Rows, Streams>,
    tile: usize,
) {
    type D<T> = Symbol<Dest<T>>;
    type Th<R> = Symbol<TileHeight<R>>;

    values.view().to_hbm_view(
        &mut device.tdma,
        target.view_mut().tile::<m![Rows / ({ Th<Rows> })], 1, m![
            Rows / ({ Th<Rows> }) = 1 #{!} (Rows / ({ Th<Rows> })),
            Rows % ({ Th<Rows> }),
            { D<Streams> }
        ]>(tile),
    );
}

fn store_row<Chips: M, Rows: AxisName, Streams: AxisName>(
    device: &mut Device,
    values: &TileVecDm<Chips, Rows, Streams>,
    target: &mut ResidualHbm<Chips, Rows, Streams>,
    tile: usize,
    source: usize,
) {
    type D<T> = Symbol<Dest<T>>;
    type Th<R> = Symbol<TileHeight<R>>;

    values.view().to_hbm_view(
        &mut device.tdma,
        target
            .view_mut()
            .tile::<m![Rows / ({ Th<Rows> })], 1, m![
                Rows / ({ Th<Rows> }) = 1 #{!} (Rows / ({ Th<Rows> })),
                Rows % ({ Th<Rows> }),
                Streams,
                { D<Streams> }
            ]>(tile)
            .tile::<m![Streams], 1, m![
                Rows / ({ Th<Rows> }) = 1 #{!} (Rows / ({ Th<Rows> })),
                Rows % ({ Th<Rows> }),
                Streams = 1 #{!} Streams,
                { D<Streams> }
            ]>(source),
    );
}
