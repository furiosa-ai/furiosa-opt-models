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
struct PackWidth<Streams>(PhantomData<Streams>);

impl<Streams: AxisName> AxisName for PackWidth<Streams> {
    const NAME: Ident = Ident::new("PackWidth");
    const SIZE: usize = if Streams::SIZE.is_multiple_of(2) {
        2
    } else {
        1
    };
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
