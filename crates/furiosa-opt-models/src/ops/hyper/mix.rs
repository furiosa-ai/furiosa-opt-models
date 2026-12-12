//! Manifold hyper-connection stream mixing `bf16(sum_s m[s][t] * x_s + post_t * branch)` in FP32.

use super::{
    BurstDm, BurstSlice, BurstVrf, BurstWidth, ChunkDm, ChunkVrf, MatrixDm, MatrixHbm, PrefixRows,
    RowVecDm, RowVecHbm, RowsDm, RowsHbm, SiteWeights, SliceWidth, StreamsDm, StreamsHbm, Terms,
    TermsPad, TileCluster, TileHeight, TiledSlice, WAVE_MAX_ROWS, WaveCluster, WaveRows,
    WeightPart,
};
use crate::load::Load;
use crate::schedule::algebra::{Context, Method, Quant, Transfer, is_legal_mapping};
use crate::tensor::axis::Eight;
use crate::tensor::live::Live;
use crate::tensor::memory::residency::Residency;
use crate::tensor::scalar::Value;
use crate::{Module, Op};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

type WaveTermsDm<Chips, Rows, Streams, Hidden> = BurstDm<
    bf16,
    Chips,
    Rows,
    Hidden,
    m![{ Symbol<Terms<Streams>> }, Hidden % ({ Symbol<BurstWidth<Rows, Hidden>> })],
>;
type WaveFactorsDm<Chips, Rows, Streams, Hidden, Target> =
    BurstDm<f32, Chips, Rows, Hidden, m![{ Symbol<TermsPad<Streams>> }, Target]>;
type WaveCoeffVrf<Chips, Rows, Streams, Hidden, Target> =
    BurstVrf<f32, Chips, Rows, Hidden, m![{ Symbol<Terms<Streams>> }, Target, 1 # 8]>;
type WaveOutDm<Chips, Rows, Target, Hidden> =
    BurstDm<bf16, Chips, Rows, Hidden, m![Target, Hidden % ({ Symbol<BurstWidth<Rows, Hidden>> })]>;
type ResCoeffVrf<Chips, Cl, Sl, Streams, Target> =
    VrfTensor<f32, Chips, Cl, Sl, m![Streams, Target, 1 # 8]>;
type PostCoeffVrf<Chips, Cl, Sl, Target> = VrfTensor<f32, Chips, Cl, Sl, m![Target, 1 # 8]>;

type ChunkTermsDm<Chips, Rows, Streams, Hidden> = ChunkDm<
    bf16,
    Chips,
    Rows,
    Hidden,
    m![{ Symbol<Terms<Streams>> }, Hidden % ({ Symbol<SliceWidth<Hidden>> })],
>;
type ChunkFactorsDm<Chips, Rows, Streams, Hidden, Target> =
    ChunkDm<f32, Chips, Rows, Hidden, m![{ Symbol<TermsPad<Streams>> }, Target]>;
type ChunkCoeffVrf<Chips, Rows, Streams, Hidden, Target> =
    ChunkVrf<f32, Chips, Rows, Hidden, m![{ Symbol<Terms<Streams>> }, Target, 1 # 8]>;
type ChunkOutDm<Chips, Rows, Hidden, Target> =
    ChunkDm<bf16, Chips, Rows, Hidden, m![Target, Hidden % ({ Symbol<SliceWidth<Hidden>> })]>;

/// Combines `Streams` residual streams and one branch output in FP32 with a single BF16 rounding.
///
/// With `Params = ()` (default), takes precomputed [`SiteWeights`] or explicit `(H_res, post)`
/// tensors. When holding a coefficient leaf such as [`super::Coefficients`], computes per-row
/// weights from the input streams and applies the update in one [`Op`], connecting directly to
/// [`crate::modules::residual::HyperMix`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
#[residency(children(Params))]
pub struct ManifoldMix<Streams, Params = ()> {
    pub params: Params,
    streams: PhantomData<Streams>,
}

impl<Streams> ManifoldMix<Streams, ()> {
    /// Constructs a stateless manifold-mixing leaf over precomputed weights.
    pub const fn new() -> Self {
        Self {
            params: (),
            streams: PhantomData,
        }
    }
}

impl<Streams> Default for ManifoldMix<Streams, ()> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Streams, Params> ManifoldMix<Streams, Params> {
    /// Constructs a parameterized manifold-mixing leaf owning `params`.
    pub const fn with_params(params: Params) -> Self {
        Self {
            params,
            streams: PhantomData,
        }
    }

    fn single_wave_tu<const U: Tu, Chips: M, Rows: AxisName, Hidden: AxisName, Target: AxisName>(
        tu: &mut TuContext<U>,
        terms: DmTensorView<
            '_,
            bf16,
            Chips,
            WaveCluster<Rows>,
            BurstSlice<Rows, Hidden>,
            m![{ Symbol<Terms<Streams>> }, Hidden % ({ Symbol<BurstWidth<Rows, Hidden>> })],
        >,
        coeff: &WaveCoeffVrf<Chips, Rows, Streams, Hidden, Target>,
    ) -> WaveOutDm<Chips, Rows, Target, Hidden>
    where
        Streams: AxisName,
    {
        type Bw<R, H> = Symbol<BurstWidth<R, H>>;
        type Tm<S> = Symbol<Terms<S>>;
        tu.begin(terms)
            .fetch::<m![Target, Hidden % ({ Bw<Rows, Hidden> }) / 8, { Tm<Streams> }], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Target, Hidden % ({ Bw<Rows, Hidden> }) / 8, { Tm<Streams> }], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Target, Hidden % ({ Bw<Rows, Hidden> }) / 8, { Tm<Streams> }, Hidden % 8 / 4],
                m![Hidden % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), coeff)
            .vector_intra_slice_reduce::<
                Terms<Streams>,
                m![Target, Hidden % ({ Bw<Rows, Hidden> }) / 8, Hidden % 8 / 4],
                m![Hidden % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![Target, Hidden % ({ Bw<Rows, Hidden> }) / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit()
    }

    fn single_wave_view_on<
        const CONTEXT: Context,
        Chips: M,
        Rows: AxisName,
        Hidden: AxisName,
        Target: AxisName,
        OutE: M,
    >(
        device: &mut Device,
        streams: HbmTensorView<'_, bf16, Chips, m![Rows, Streams, Hidden]>,
        branch: HbmTensorView<'_, bf16, Chips, m![Rows, Hidden]>,
        residual: HbmTensorView<'_, f32, Chips, m![Rows, Streams, Target]>,
        post: HbmTensorView<'_, f32, Chips, m![Rows, Target]>,
        out: HbmTensorViewMut<'_, bf16, Chips, OutE>,
    ) where
        Streams: AxisName,
    {
        type Wr<R> = Symbol<WaveRows<R>>;
        type Bw<R, H> = Symbol<BurstWidth<R, H>>;
        type Tm<S> = Symbol<Terms<S>>;
        type Tp<S> = Symbol<TermsPad<S>>;

        const {
            assert!(Target::SIZE == Streams::SIZE);
            assert!(Hidden::SIZE.is_multiple_of(8));
        }

        let mut terms: WaveTermsDm<Chips, Rows, Streams, Hidden> = DmTensor::new();
        streams
            .tile::<m![Rows / ({ Wr<Rows> })], 1, m![
                Rows / ({ Wr<Rows> }) = 1 # (Rows / ({ Wr<Rows> })),
                Rows % ({ Wr<Rows> }),
                Streams,
                Hidden
            ]>(0)
            .to_dm_view(&mut device.tdma, unsafe {
                terms.view_mut().reshape::<
                    Chips,
                    WaveCluster<Rows>,
                    BurstSlice<Rows, Hidden>,
                    m![Streams # ({ Tm<Streams> }), Hidden % ({ Bw<Rows, Hidden> })],
                >()
            });
        branch
            .tile::<
                m![Rows / ({ Wr<Rows> })],
                1,
                m![
                    Rows / ({ Wr<Rows> }) = 1 # (Rows / ({ Wr<Rows> })),
                    Rows % ({ Wr<Rows> }),
                    Hidden
                ],
            >(0)
            .to_dm_view(
                &mut device.tdma,
                terms.view_mut().tile::<
                    m![{ Tm<Streams> }],
                    1,
                    m![{ Tm<Streams> } = 1 #{!} ({ Tm<Streams> }), Hidden % ({ Bw<Rows, Hidden> })],
                >(Streams::SIZE),
            );

        let mut factors: WaveFactorsDm<Chips, Rows, Streams, Hidden, Target> = DmTensor::new();
        residual
            .tile::<m![Rows / ({ Wr<Rows> })], 1, m![
                Rows / ({ Wr<Rows> }) = 1 # (Rows / ({ Wr<Rows> })),
                Rows % ({ Wr<Rows> }),
                Streams,
                Target
            ]>(0)
            .to_dm_view(&mut device.tdma, unsafe {
                factors.view_mut().reshape::<
                    Chips,
                    WaveCluster<Rows>,
                    BurstSlice<Rows, Hidden>,
                    m![Streams # ({ Tp<Streams> }), Target],
                >()
            });
        post.tile::<
            m![Rows / ({ Wr<Rows> })],
            1,
            m![
                Rows / ({ Wr<Rows> }) = 1 # (Rows / ({ Wr<Rows> })),
                Rows % ({ Wr<Rows> }),
                Target
            ],
        >(0)
        .to_dm_view(
            &mut device.tdma,
            factors.view_mut().tile::<
                m![{ Tp<Streams> }],
                1,
                m![{ Tp<Streams> } = 1 #{!} ({ Tp<Streams> }), Target],
            >(Streams::SIZE),
        );

        let coeff: WaveCoeffVrf<Chips, Rows, Streams, Hidden, Target> = device
            .sub
            .begin(unsafe {
                factors.view().reshape::<
                    Chips,
                    WaveCluster<Rows>,
                    BurstSlice<Rows, Hidden>,
                    m![{ Tm<Streams> } # ({ Tp<Streams> }), Target],
                >()
            })
            .fetch::<m![{ Tm<Streams> }, Target], m![1 # 8]>()
            .collect::<m![{ Tm<Streams> }, Target], m![1 # 8]>()
            .to_vrf();

        let next = if const { matches!(CONTEXT, Context::Sub) } {
            Self::single_wave_tu::<{ Tu::Sub }, Chips, Rows, Hidden, Target>(
                &mut device.sub,
                terms.view(),
                &coeff,
            )
        } else {
            Self::single_wave_tu::<{ Tu::Main }, Chips, Rows, Hidden, Target>(
                &mut device.main,
                terms.view(),
                &coeff,
            )
        };

        next.view().to_hbm_view(&mut device.tdma, out);
    }

    fn single_wave_on<
        const CONTEXT: Context,
        Chips: M,
        Rows: AxisName,
        Hidden: AxisName,
        Target: AxisName,
    >(
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        branch: &RowsHbm<Chips, Rows, Hidden>,
        residual: &MatrixHbm<Chips, Rows, Streams, Target>,
        post: &RowVecHbm<Chips, Rows, Target>,
    ) -> StreamsHbm<Chips, Rows, Streams, Hidden>
    where
        Streams: AxisName,
    {
        type Wr<R> = Symbol<WaveRows<R>>;
        let mut out: StreamsHbm<Chips, Rows, Target, Hidden> = HbmTensor::new();
        let dst = out.view_mut().tile::<m![Rows / ({ Wr<Rows> })], 1, m![
            Rows / ({ Wr<Rows> }) = 1 #{!} (Rows / ({ Wr<Rows> })),
            Rows % ({ Wr<Rows> }),
            Target,
            Hidden
        ]>(0);
        Self::single_wave_view_on::<CONTEXT, Chips, Rows, Hidden, Target, _>(
            device,
            streams.view(),
            branch.view(),
            residual.view(),
            post.view(),
            dst,
        );
        // SAFETY: `Target::SIZE == Streams::SIZE`.
        unsafe { out.reshape() }
    }

    fn mix_dm_tu<const U: Tu, Chips: M, Cl: M, Sl: M, Hidden: AxisName, Target: AxisName>(
        tu: &mut TuContext<U>,
        streams: DmTensorView<'_, bf16, Chips, Cl, Sl, m![Streams, Hidden]>,
        branch: DmTensorView<'_, bf16, Chips, Cl, Sl, m![Hidden]>,
        res_coeff: &ResCoeffVrf<Chips, Cl, Sl, Streams, Target>,
        post_coeff: &PostCoeffVrf<Chips, Cl, Sl, Target>,
    ) -> StreamsDm<Chips, Cl, Sl, Streams, Hidden>
    where
        Streams: AxisName,
    {
        let res_f32: DmTensor<f32, Chips, Cl, Sl, m![Target, Hidden]> = tu
            .begin(streams)
            .fetch::<m![Target, Hidden / 8, Streams], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Target, Hidden / 8, Streams], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Target, Hidden / 8, Streams, Hidden % 8 / 4],
                m![Hidden % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), res_coeff)
            .vector_intra_slice_reduce::<
                Streams,
                m![Target, Hidden / 8, Hidden % 8 / 4],
                m![Hidden % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![Target, Hidden / 8], m![Hidden % 8]>()
            .vector_final()
            .commit_trim::<m![Hidden % 8]>()
            .commit();

        let branch_f32: DmTensor<f32, Chips, Cl, Sl, m![Target, Hidden]> = tu
            .begin(branch)
            .fetch::<m![Target, Hidden / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Target, Hidden / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Target, Hidden / 8, Hidden % 8 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), post_coeff)
            .vector_widen_concat::<m![Target, Hidden / 8], m![Hidden % 8]>()
            .vector_final()
            .commit_trim::<m![Hidden % 8]>()
            .commit();

        let next: DmTensor<bf16, Chips, Cl, Sl, m![Target, Hidden]> = tu
            .begin_interleaved::<WeightPart, _, _, _, _, _>(res_f32.view(), branch_f32.view())
            .fetch::<m![Target, Hidden / 8, WeightPart], m![Hidden % 8]>()
            .collect::<m![Target, Hidden / 8, WeightPart], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<WeightPart, m![Target, Hidden / 8]>()
            .vector_narrow_split::<m![Target, Hidden / 4], m![Hidden % 4]>()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![Target, Hidden / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();
        // SAFETY: `Target::SIZE == Streams::SIZE`.
        unsafe { next.reshape() }
    }

    fn mix_dm_on<
        const CONTEXT: Context,
        Chips: M,
        Cl: M,
        Sl: M,
        Hidden: AxisName,
        Target: AxisName,
        WeightPad: AxisName,
    >(
        device: &mut Device,
        streams: &StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
        branch: &RowsDm<Chips, Cl, Sl, Hidden>,
        residual: &MatrixDm<Chips, Cl, Sl, Streams, Target>,
        post: &RowVecDm<Chips, Cl, Sl, WeightPad>,
    ) -> StreamsDm<Chips, Cl, Sl, Streams, Hidden>
    where
        Streams: AxisName,
    {
        const {
            assert!(
                is_legal_mapping::<StreamsDm<Chips, Cl, Sl, Streams, Hidden>>(),
                "ManifoldMix DM streams must satisfy five-level Mapping bounds"
            );
            assert!(
                is_legal_mapping::<RowsDm<Chips, Cl, Sl, Hidden>>(),
                "ManifoldMix DM branch must satisfy five-level Mapping bounds"
            );
            assert!(Target::SIZE == Streams::SIZE);
            assert!((Streams::SIZE * Target::SIZE).is_multiple_of(8));
            assert!(WeightPad::SIZE >= Target::SIZE && WeightPad::SIZE.is_multiple_of(8));
            assert!(Hidden::SIZE.is_multiple_of(8));
        }

        let res_coeff: ResCoeffVrf<Chips, Cl, Sl, Streams, Target> = device
            .sub
            .begin(residual.view())
            .fetch::<m![Streams, Target], m![1 # 8]>()
            .collect::<m![Streams, Target], m![1 # 8]>()
            .to_vrf();
        let post_coeff: PostCoeffVrf<Chips, Cl, Sl, Target> = device
            .sub
            .begin(unsafe {
                post.view()
                    .reshape::<Chips, Cl, Sl, m![Target # ({ Symbol<WeightPad> })]>()
            })
            .fetch::<m![Target], m![1 # 8]>()
            .collect::<m![Target], m![1 # 8]>()
            .to_vrf();

        if const { matches!(CONTEXT, Context::Sub) } {
            Self::mix_dm_tu(
                &mut device.sub,
                streams.view(),
                branch.view(),
                &res_coeff,
                &post_coeff,
            )
        } else {
            Self::mix_dm_tu(
                &mut device.main,
                streams.view(),
                branch.view(),
                &res_coeff,
                &post_coeff,
            )
        }
    }

    fn tiled_tu<const U: Tu, Chips: M, Rows: AxisName, Hidden: AxisName, Target: AxisName>(
        tu: &mut TuContext<U>,
        terms: DmTensorView<
            '_,
            bf16,
            Chips,
            TileCluster<Rows>,
            TiledSlice<Rows, Hidden>,
            m![{ Symbol<Terms<Streams>> }, Hidden % ({ Symbol<SliceWidth<Hidden>> })],
        >,
        coeff: &ChunkCoeffVrf<Chips, Rows, Streams, Hidden, Target>,
    ) -> ChunkOutDm<Chips, Rows, Hidden, Target>
    where
        Streams: AxisName,
    {
        type Sw<H> = Symbol<SliceWidth<H>>;
        type Tm<S> = Symbol<Terms<S>>;
        tu.begin(terms)
            .fetch::<m![Target, Hidden % ({ Sw<Hidden> }) / 8, { Tm<Streams> }], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Target, Hidden % ({ Sw<Hidden> }) / 8, { Tm<Streams> }], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Target, Hidden % ({ Sw<Hidden> }) / 8, { Tm<Streams> }, Hidden % 8 / 4],
                m![Hidden % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), coeff)
            .vector_intra_slice_reduce::<
                Terms<Streams>,
                m![Target, Hidden % ({ Sw<Hidden> }) / 8, Hidden % 8 / 4],
                m![Hidden % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![Target, Hidden % ({ Sw<Hidden> }) / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit()
    }

    fn tiled_on<
        const CONTEXT: Context,
        Chips: M,
        Rows: AxisName,
        Hidden: AxisName,
        Target: AxisName,
    >(
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        branch: &RowsHbm<Chips, Rows, Hidden>,
        residual: &MatrixHbm<Chips, Rows, Streams, Target>,
        post: &RowVecHbm<Chips, Rows, Target>,
        tiles: usize,
    ) -> StreamsHbm<Chips, Rows, Streams, Hidden>
    where
        Streams: AxisName,
    {
        type Th<R> = Symbol<TileHeight<R>>;
        type Sw<H> = Symbol<SliceWidth<H>>;
        type Tm<S> = Symbol<Terms<S>>;
        type Tp<S> = Symbol<TermsPad<S>>;

        const {
            assert!(Target::SIZE == Streams::SIZE);
            assert!(Hidden::SIZE.is_multiple_of(8));
        }

        let mut output: StreamsHbm<Chips, Rows, Target, Hidden> = HbmTensor::new();
        let sv = streams.view();
        let bv = branch.view();
        let rv = residual.view();
        let pv = post.view();

        for tile in 0..tiles {
            let mut terms: ChunkTermsDm<Chips, Rows, Streams, Hidden> = DmTensor::new();
            sv.tile::<m![Rows / ({ Th<Rows> })], 1, m![
                Rows / ({ Th<Rows> }) = 1 # (Rows / ({ Th<Rows> })),
                Rows % ({ Th<Rows> }),
                Streams,
                Hidden
            ]>(tile)
                .to_dm_view(&mut device.tdma, unsafe {
                    terms.view_mut().reshape::<
                    Chips,
                    TileCluster<Rows>,
                    TiledSlice<Rows, Hidden>,
                    m![Streams # ({ Tm<Streams> }), Hidden % ({ Sw<Hidden> })],
                >()
                });
            bv.tile::<
                m![Rows / ({ Th<Rows> })],
                1,
                m![
                    Rows / ({ Th<Rows> }) = 1 # (Rows / ({ Th<Rows> })),
                    Rows % ({ Th<Rows> }),
                    Hidden
                ],
            >(tile)
            .to_dm_view(
                &mut device.tdma,
                terms.view_mut().tile::<
                    m![{ Tm<Streams> }],
                    1,
                    m![{ Tm<Streams> } = 1 #{!} ({ Tm<Streams> }), Hidden % ({ Sw<Hidden> })],
                >(Streams::SIZE),
            );

            let mut factors: ChunkFactorsDm<Chips, Rows, Streams, Hidden, Target> = DmTensor::new();
            rv.tile::<m![Rows / ({ Th<Rows> })], 1, m![
                Rows / ({ Th<Rows> }) = 1 # (Rows / ({ Th<Rows> })),
                Rows % ({ Th<Rows> }),
                Streams,
                Target
            ]>(tile)
                .to_dm_view(&mut device.tdma, unsafe {
                    factors.view_mut().reshape::<
                    Chips,
                    TileCluster<Rows>,
                    TiledSlice<Rows, Hidden>,
                    m![Streams # ({ Tp<Streams> }), Target],
                >()
                });
            pv.tile::<
                m![Rows / ({ Th<Rows> })],
                1,
                m![
                    Rows / ({ Th<Rows> }) = 1 # (Rows / ({ Th<Rows> })),
                    Rows % ({ Th<Rows> }),
                    Target
                ],
            >(tile)
            .to_dm_view(
                &mut device.tdma,
                factors.view_mut().tile::<
                    m![{ Tp<Streams> }],
                    1,
                    m![{ Tp<Streams> } = 1 #{!} ({ Tp<Streams> }), Target],
                >(Streams::SIZE),
            );

            let coeff: ChunkCoeffVrf<Chips, Rows, Streams, Hidden, Target> = device
                .sub
                .begin(unsafe {
                    factors.view().reshape::<
                        Chips,
                        TileCluster<Rows>,
                        TiledSlice<Rows, Hidden>,
                        m![{ Tm<Streams> } # ({ Tp<Streams> }), Target],
                    >()
                })
                .fetch::<m![{ Tm<Streams> }, Target], m![1 # 8]>()
                .collect::<m![{ Tm<Streams> }, Target], m![1 # 8]>()
                .to_vrf();

            let next = if const { matches!(CONTEXT, Context::Sub) } {
                Self::tiled_tu::<{ Tu::Sub }, Chips, Rows, Hidden, Target>(
                    &mut device.sub,
                    terms.view(),
                    &coeff,
                )
            } else {
                Self::tiled_tu::<{ Tu::Main }, Chips, Rows, Hidden, Target>(
                    &mut device.main,
                    terms.view(),
                    &coeff,
                )
            };

            next.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<m![Rows / ({ Th<Rows> })], 1, m![
                    Rows / ({ Th<Rows> }) = 1 #{!} (Rows / ({ Th<Rows> })),
                    Rows % ({ Th<Rows> }),
                    Target,
                    Hidden
                ]>(tile),
            );
        }

        // SAFETY: `Target::SIZE == Streams::SIZE`.
        unsafe { output.reshape() }
    }

    fn apply_on<
        const CONTEXT: Context,
        Chips: M,
        Rows: AxisName,
        Hidden: AxisName,
        Target: AxisName,
    >(
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        branch: &RowsHbm<Chips, Rows, Hidden>,
        residual: &MatrixHbm<Chips, Rows, Streams, Target>,
        post: &RowVecHbm<Chips, Rows, Target>,
        tiles: usize,
    ) -> StreamsHbm<Chips, Rows, Streams, Hidden>
    where
        Streams: AxisName,
    {
        if const { Rows::SIZE <= WAVE_MAX_ROWS } {
            Self::single_wave_on::<CONTEXT, _, _, _, _>(device, streams, branch, residual, post)
        } else {
            Self::tiled_on::<CONTEXT, _, _, _, _>(device, streams, branch, residual, post, tiles)
        }
    }
}

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    Target: AxisName,
    WeightPad: AxisName,
>
    !Op<(
        &StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
        &RowsDm<Chips, Cl, Sl, Hidden>,
        &MatrixDm<Chips, Cl, Sl, Streams, Target>,
        &RowVecDm<Chips, Cl, Sl, WeightPad>,
    )> for ManifoldMix<Streams, ()>
{
}

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    Target: AxisName,
    WeightPad: AxisName,
>
    !Op<(
        StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
        RowsDm<Chips, Cl, Sl, Hidden>,
        MatrixDm<Chips, Cl, Sl, Streams, Target>,
        RowVecDm<Chips, Cl, Sl, WeightPad>,
    )> for ManifoldMix<Streams, ()>
{
}

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    Target: AxisName,
    WeightPad: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            &RowsDm<Chips, Cl, Sl, Hidden>,
            &MatrixDm<Chips, Cl, Sl, Streams, Target>,
            &RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for ManifoldMix<Streams, ()>
{
    type Output = StreamsDm<Chips, Cl, Sl, Streams, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (streams, branch, residual, post): (
            &StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            &RowsDm<Chips, Cl, Sl, Hidden>,
            &MatrixDm<Chips, Cl, Sl, Streams, Target>,
            &RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "ManifoldMix executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop),
                "ManifoldMix on DM preserves placement and requires Transfer::Noop"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "ManifoldMix requires Quant::Inherit or Quant::Bf16"
            );
        }
        Self::mix_dm_on::<CONTEXT, _, _, _, _, _, _>(device, streams, branch, residual, post)
    }
}

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    Target: AxisName,
    WeightPad: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            RowsDm<Chips, Cl, Sl, Hidden>,
            MatrixDm<Chips, Cl, Sl, Streams, Target>,
            RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for ManifoldMix<Streams, ()>
{
    type Output = StreamsDm<Chips, Cl, Sl, Streams, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        (streams, branch, residual, post): (
            StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            RowsDm<Chips, Cl, Sl, Hidden>,
            MatrixDm<Chips, Cl, Sl, Streams, Target>,
            RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            method,
            state,
            (&streams, &branch, &residual, &post),
        )
    }
}

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    Target: AxisName,
    WeightPad: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            &RowsDm<Chips, Cl, Sl, Hidden>,
            &MatrixDm<Chips, Cl, Sl, Streams, Target>,
            &RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
        PlainEnvArg,
        &mut (),
    > for ManifoldMix<Streams, ()>
{
    type Output = StreamsDm<Chips, Cl, Sl, Streams, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            &RowsDm<Chips, Cl, Sl, Hidden>,
            &MatrixDm<Chips, Cl, Sl, Streams, Target>,
            &RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
    ) -> StreamsDm<Chips, Cl, Sl, Streams, Hidden> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    Target: AxisName,
    WeightPad: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            RowsDm<Chips, Cl, Sl, Hidden>,
            MatrixDm<Chips, Cl, Sl, Streams, Target>,
            RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
        PlainEnvArg,
        &mut (),
    > for ManifoldMix<Streams, ()>
{
    type Output = StreamsDm<Chips, Cl, Sl, Streams, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            RowsDm<Chips, Cl, Sl, Hidden>,
            MatrixDm<Chips, Cl, Sl, Streams, Target>,
            RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
    ) -> StreamsDm<Chips, Cl, Sl, Streams, Hidden> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName, Target: AxisName>
    !Op<(
        &StreamsHbm<Chips, Rows, Streams, Hidden>,
        &RowsHbm<Chips, Rows, Hidden>,
        &MatrixHbm<Chips, Rows, Streams, Target>,
        &RowVecHbm<Chips, Rows, Target>,
    )> for ManifoldMix<Streams, ()>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Target: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &MatrixHbm<Chips, Rows, Streams, Target>,
            &RowVecHbm<Chips, Rows, Target>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for ManifoldMix<Streams, ()>
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (streams, branch, residual, post): (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &MatrixHbm<Chips, Rows, Streams, Target>,
            &RowVecHbm<Chips, Rows, Target>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "ManifoldMix executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "ManifoldMix on HBM requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "ManifoldMix requires Quant::Inherit or Quant::Bf16"
            );
        }
        let tiles = const { Rows::SIZE / TileHeight::<Rows>::SIZE };
        Self::apply_on::<CONTEXT, _, _, _, _>(device, streams, branch, residual, post, tiles)
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Target: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &MatrixHbm<Chips, Rows, Streams, Target>,
            &RowVecHbm<Chips, Rows, Target>,
        ),
        PlainEnvArg,
        &mut (),
    > for ManifoldMix<Streams, ()>
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &MatrixHbm<Chips, Rows, Streams, Target>,
            &RowVecHbm<Chips, Rows, Target>,
        ),
    ) -> StreamsHbm<Chips, Rows, Streams, Hidden> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName>
    !Op<(
        &StreamsHbm<Chips, Rows, Streams, Hidden>,
        &RowsHbm<Chips, Rows, Hidden>,
        &SiteWeights<Chips, Rows, Streams>,
    )> for ManifoldMix<Streams, ()>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &SiteWeights<Chips, Rows, Streams>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for ManifoldMix<Streams, ()>
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (streams, branch, weights): (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &SiteWeights<Chips, Rows, Streams>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "ManifoldMix executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "ManifoldMix on HBM requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "ManifoldMix requires Quant::Inherit or Quant::Bf16"
            );
        }
        let tiles = const { Rows::SIZE / TileHeight::<Rows>::SIZE };
        Self::apply_on::<CONTEXT, _, _, _, _>(
            device,
            streams,
            branch,
            &weights.residual,
            &weights.post,
            tiles,
        )
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &SiteWeights<Chips, Rows, Streams>,
        ),
        PlainEnvArg,
        &mut (),
    > for ManifoldMix<Streams, ()>
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &SiteWeights<Chips, Rows, Streams>,
        ),
    ) -> StreamsHbm<Chips, Rows, Streams, Hidden> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName>
    !Op<(
        &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
        &RowsHbm<Chips, Rows, Hidden>,
        &SiteWeights<Chips, Rows, Streams>,
    )> for ManifoldMix<Streams, ()>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            &RowsHbm<Chips, Rows, Hidden>,
            &SiteWeights<Chips, Rows, Streams>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for ManifoldMix<Streams, ()>
{
    type Output = Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (streams, branch, weights): (
            &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            &RowsHbm<Chips, Rows, Hidden>,
            &SiteWeights<Chips, Rows, Streams>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "ManifoldMix executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "ManifoldMix on HBM requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "ManifoldMix requires Quant::Inherit or Quant::Bf16"
            );
        }
        let tiles = streams.count::<TileHeight<Rows>>();
        streams.with(Self::apply_on::<CONTEXT, _, _, _, _>(
            device,
            streams.value(),
            branch,
            &weights.residual,
            &weights.post,
            tiles,
        ))
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            &RowsHbm<Chips, Rows, Hidden>,
            &SiteWeights<Chips, Rows, Streams>,
        ),
        PlainEnvArg,
        &mut (),
    > for ManifoldMix<Streams, ()>
{
    type Output = Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            &RowsHbm<Chips, Rows, Hidden>,
            &SiteWeights<Chips, Rows, Streams>,
        ),
    ) -> Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName>
    !Op<(
        &StreamsHbm<Chips, Rows, Streams, Hidden>,
        &RowsHbm<Chips, Rows, Hidden>,
        &SiteWeights<Chips, Rows, Streams>,
        &Value<Chips>,
    )> for ManifoldMix<Streams, ()>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &SiteWeights<Chips, Rows, Streams>,
            &Value<Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for ManifoldMix<Streams, ()>
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (streams, branch, weights, count): (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &SiteWeights<Chips, Rows, Streams>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "ManifoldMix executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "ManifoldMix on HBM requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "ManifoldMix requires Quant::Inherit or Quant::Bf16"
            );
        }
        let tiles = Live::<(), Rows>::read(count).count::<TileHeight<Rows>>();
        Self::apply_on::<CONTEXT, _, _, _, _>(
            device,
            streams,
            branch,
            &weights.residual,
            &weights.post,
            tiles,
        )
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &SiteWeights<Chips, Rows, Streams>,
            &Value<Chips>,
        ),
        PlainEnvArg,
        &mut (),
    > for ManifoldMix<Streams, ()>
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &SiteWeights<Chips, Rows, Streams>,
            &Value<Chips>,
        ),
    ) -> StreamsHbm<Chips, Rows, Streams, Hidden> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName, Params>
    !Op<(
        &StreamsHbm<Chips, Rows, Streams, Hidden>,
        &RowsHbm<Chips, Rows, Hidden>,
    )> for ManifoldMix<Streams, Params>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Params,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for ManifoldMix<Streams, Params>
where
    Params: for<'x> Op<
            &'x StreamsHbm<Chips, Rows, Streams, Hidden>,
            Output = SiteWeights<Chips, Rows, Streams>,
        >,
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (streams, branch): (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "ManifoldMix executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "ManifoldMix on HBM requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "ManifoldMix requires Quant::Inherit or Quant::Bf16"
            );
        }
        let weights = self.params.forward(&mut *device, streams);
        let tiles = const { Rows::SIZE / TileHeight::<Rows>::SIZE };
        Self::apply_on::<CONTEXT, _, _, _, _>(
            device,
            streams,
            branch,
            &weights.residual,
            &weights.post,
            tiles,
        )
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Params,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
        ),
        PlainEnvArg,
        &mut (),
    > for ManifoldMix<Streams, Params>
where
    Params: for<'x> Op<
            &'x StreamsHbm<Chips, Rows, Streams, Hidden>,
            Output = SiteWeights<Chips, Rows, Streams>,
        >,
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
        ),
    ) -> StreamsHbm<Chips, Rows, Streams, Hidden> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName, Params>
    !Op<(
        &StreamsHbm<Chips, Rows, Streams, Hidden>,
        &(
            RowsHbm<Chips, Rows, Hidden>,
            SiteWeights<Chips, Rows, Streams>,
        ),
    )> for ManifoldMix<Streams, Params>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Params,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &(
                RowsHbm<Chips, Rows, Hidden>,
                SiteWeights<Chips, Rows, Streams>,
            ),
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for ManifoldMix<Streams, Params>
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (streams, (branch, weights)): (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &(
                RowsHbm<Chips, Rows, Hidden>,
                SiteWeights<Chips, Rows, Streams>,
            ),
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "ManifoldMix executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "ManifoldMix on HBM requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "ManifoldMix requires Quant::Inherit or Quant::Bf16"
            );
        }
        let tiles = const { Rows::SIZE / TileHeight::<Rows>::SIZE };
        Self::apply_on::<CONTEXT, _, _, _, _>(
            device,
            streams,
            branch,
            &weights.residual,
            &weights.post,
            tiles,
        )
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Params,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &(
                RowsHbm<Chips, Rows, Hidden>,
                SiteWeights<Chips, Rows, Streams>,
            ),
        ),
        PlainEnvArg,
        &mut (),
    > for ManifoldMix<Streams, Params>
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &(
                RowsHbm<Chips, Rows, Hidden>,
                SiteWeights<Chips, Rows, Streams>,
            ),
        ),
    ) -> StreamsHbm<Chips, Rows, Streams, Hidden> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName, Params>
    !Op<(
        &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
        &Live<RowsHbm<Chips, Rows, Hidden>, Rows>,
    )> for ManifoldMix<Streams, Params>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Params,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            &Live<RowsHbm<Chips, Rows, Hidden>, Rows>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for ManifoldMix<Streams, Params>
where
    Params: for<'x> Op<
            &'x Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            Output = Live<SiteWeights<Chips, Rows, Streams>, Rows>,
        >,
{
    type Output = Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (streams, branch): (
            &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            &Live<RowsHbm<Chips, Rows, Hidden>, Rows>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "ManifoldMix executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "ManifoldMix on HBM requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "ManifoldMix requires Quant::Inherit or Quant::Bf16"
            );
        }
        let weights = self.params.forward(&mut *device, streams);
        let tiles = streams.count::<TileHeight<Rows>>();
        streams.with(Self::apply_on::<CONTEXT, _, _, _, _>(
            device,
            streams.value(),
            branch.value(),
            &weights.value().residual,
            &weights.value().post,
            tiles,
        ))
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Params,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            &Live<RowsHbm<Chips, Rows, Hidden>, Rows>,
        ),
        PlainEnvArg,
        &mut (),
    > for ManifoldMix<Streams, Params>
where
    Params: for<'x> Op<
            &'x Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            Output = Live<SiteWeights<Chips, Rows, Streams>, Rows>,
        >,
{
    type Output = Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            &Live<RowsHbm<Chips, Rows, Hidden>, Rows>,
        ),
    ) -> Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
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
>
    !Op<(
        &StreamsHbm<Chips, Rows, Streams, Hidden>,
        &RowsHbm<Chips, Rows, Hidden>,
        &Value<Chips>,
    )>
    for ManifoldMix<
        Streams,
        super::Coefficients<Streams, Hidden, ITERS, EPSILON, Chips, Parts, Scale, Base>,
    >
{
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
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &Value<Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    >
    for ManifoldMix<
        Streams,
        super::Coefficients<Streams, Hidden, ITERS, EPSILON, Chips, Parts, Scale, Base>,
    >
where
    Parts: core::borrow::Borrow<
            HbmTensor<
                bf16,
                Chips,
                m![
                    { Symbol<super::Groups<Streams>> },
                    { Symbol<super::Dest<Streams>> },
                    { Symbol<super::WeightPart> },
                    { Symbol<super::Joined<Streams, Hidden>> }
                ],
            >,
        >,
    Scale: core::borrow::Borrow<
            HbmTensor<
                f32,
                Chips,
                m![
                    { Symbol<super::Groups<Streams>> },
                    { Symbol<super::Dest<Streams>> }
                ],
            >,
        >,
    Base: core::borrow::Borrow<
            HbmTensor<
                f32,
                Chips,
                m![
                    { Symbol<super::Groups<Streams>> },
                    { Symbol<super::Dest<Streams>> }
                ],
            >,
        >,
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (streams, branch, count): (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "ManifoldMix executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "ManifoldMix on HBM requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "ManifoldMix requires Quant::Inherit or Quant::Bf16"
            );
        }
        let live = count.extent::<m![Rows]>();
        if const { Rows::SIZE <= WAVE_MAX_ROWS && Rows::SIZE > 8 && Rows::SIZE.is_multiple_of(8) }
            && live <= 8
        {
            type Pr = Symbol<PrefixRows<8>>;
            // SAFETY: aliasing outer `Rows` as padded `8 # Rows` and then compact `8` views the first 8 contiguous rows without copying.
            let s_pad: HbmTensor<bf16, Chips, m![{ Pr } # Rows, Streams, Hidden]> =
                unsafe { streams.view().alias() };
            let s_compact: StreamsHbm<Chips, PrefixRows<8>, Streams, Hidden> =
                unsafe { s_pad.view().alias() };
            let b_pad: HbmTensor<bf16, Chips, m![{ Pr } # Rows, Hidden]> =
                unsafe { branch.view().alias() };
            let b_compact: RowsHbm<Chips, PrefixRows<8>, Hidden> = unsafe { b_pad.view().alias() };
            let weights = self
                .params
                .run_mix_view::<PrefixRows<8>>(device, s_compact.view(), 1);
            let mut out: StreamsHbm<Chips, Rows, super::Dest<Streams>, Hidden> = HbmTensor::new();
            let dst = unsafe {
                out.view_mut()
                    .reshape::<Chips, m![{ Pr } # Rows, { Symbol<super::Dest<Streams>> }, Hidden]>()
            };
            Self::single_wave_view_on::<
                CONTEXT,
                Chips,
                PrefixRows<8>,
                Hidden,
                super::Dest<Streams>,
                _,
            >(
                device,
                s_compact.view(),
                b_compact.view(),
                weights.residual.view(),
                weights.post.view(),
                dst,
            );
            // SAFETY: `Dest<Streams>::SIZE == Streams::SIZE`.
            unsafe { out.reshape() }
        } else if const {
            Rows::SIZE <= WAVE_MAX_ROWS && Rows::SIZE > 16 && Rows::SIZE.is_multiple_of(16)
        } && live <= 16
        {
            type Pr = Symbol<PrefixRows<16>>;
            // SAFETY: aliasing outer `Rows` as padded `16 # Rows` and then compact `16` views the first 16 contiguous rows without copying.
            let s_pad: HbmTensor<bf16, Chips, m![{ Pr } # Rows, Streams, Hidden]> =
                unsafe { streams.view().alias() };
            let s_compact: StreamsHbm<Chips, PrefixRows<16>, Streams, Hidden> =
                unsafe { s_pad.view().alias() };
            let b_pad: HbmTensor<bf16, Chips, m![{ Pr } # Rows, Hidden]> =
                unsafe { branch.view().alias() };
            let b_compact: RowsHbm<Chips, PrefixRows<16>, Hidden> = unsafe { b_pad.view().alias() };
            let weights = self
                .params
                .run_mix_view::<PrefixRows<16>>(device, s_compact.view(), 1);
            let mut out: StreamsHbm<Chips, Rows, super::Dest<Streams>, Hidden> = HbmTensor::new();
            let dst = unsafe {
                out.view_mut()
                    .reshape::<Chips, m![{ Pr } # Rows, { Symbol<super::Dest<Streams>> }, Hidden]>()
            };
            Self::single_wave_view_on::<
                CONTEXT,
                Chips,
                PrefixRows<16>,
                Hidden,
                super::Dest<Streams>,
                _,
            >(
                device,
                s_compact.view(),
                b_compact.view(),
                weights.residual.view(),
                weights.post.view(),
                dst,
            );
            // SAFETY: `Dest<Streams>::SIZE == Streams::SIZE`.
            unsafe { out.reshape() }
        } else if const {
            Rows::SIZE <= WAVE_MAX_ROWS && Rows::SIZE > 64 && Rows::SIZE.is_multiple_of(64)
        } && live <= 64
        {
            type Pr = Symbol<PrefixRows<64>>;
            // SAFETY: aliasing outer `Rows` as padded `64 # Rows` and then compact `64` views the first 64 contiguous rows without copying.
            let s_pad: HbmTensor<bf16, Chips, m![{ Pr } # Rows, Streams, Hidden]> =
                unsafe { streams.view().alias() };
            let s_compact: StreamsHbm<Chips, PrefixRows<64>, Streams, Hidden> =
                unsafe { s_pad.view().alias() };
            let b_pad: HbmTensor<bf16, Chips, m![{ Pr } # Rows, Hidden]> =
                unsafe { branch.view().alias() };
            let b_compact: RowsHbm<Chips, PrefixRows<64>, Hidden> = unsafe { b_pad.view().alias() };
            let weights = self
                .params
                .run_mix_view::<PrefixRows<64>>(device, s_compact.view(), 1);
            let mut out: StreamsHbm<Chips, Rows, super::Dest<Streams>, Hidden> = HbmTensor::new();
            let dst = unsafe {
                out.view_mut()
                    .reshape::<Chips, m![{ Pr } # Rows, { Symbol<super::Dest<Streams>> }, Hidden]>()
            };
            Self::single_wave_view_on::<
                CONTEXT,
                Chips,
                PrefixRows<64>,
                Hidden,
                super::Dest<Streams>,
                _,
            >(
                device,
                s_compact.view(),
                b_compact.view(),
                weights.residual.view(),
                weights.post.view(),
                dst,
            );
            // SAFETY: `Dest<Streams>::SIZE == Streams::SIZE`.
            unsafe { out.reshape() }
        } else {
            let tiles = Live::<(), Rows>::read(count).count::<TileHeight<Rows>>();
            let weights = self.params.run_mix_tiles(device, streams, tiles);
            Self::apply_on::<CONTEXT, _, _, _, _>(
                device,
                streams,
                branch,
                &weights.residual,
                &weights.post,
                tiles,
            )
        }
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Parts,
    Scale,
    Base,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const ITERS: usize,
    const EPSILON: usize,
>
    crate::Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &Value<Chips>,
        ),
        PlainEnvArg,
        &mut (),
    >
    for ManifoldMix<
        Streams,
        super::Coefficients<Streams, Hidden, ITERS, EPSILON, Chips, Parts, Scale, Base>,
    >
where
    Parts: core::borrow::Borrow<
            HbmTensor<
                bf16,
                Chips,
                m![
                    { Symbol<super::Groups<Streams>> },
                    { Symbol<super::Dest<Streams>> },
                    { Symbol<super::WeightPart> },
                    { Symbol<super::Joined<Streams, Hidden>> }
                ],
            >,
        >,
    Scale: core::borrow::Borrow<
            HbmTensor<
                f32,
                Chips,
                m![
                    { Symbol<super::Groups<Streams>> },
                    { Symbol<super::Dest<Streams>> }
                ],
            >,
        >,
    Base: core::borrow::Borrow<
            HbmTensor<
                f32,
                Chips,
                m![
                    { Symbol<super::Groups<Streams>> },
                    { Symbol<super::Dest<Streams>> }
                ],
            >,
        >,
{
    type Output = StreamsHbm<Chips, Rows, Streams, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowsHbm<Chips, Rows, Hidden>,
            &Value<Chips>,
        ),
    ) -> StreamsHbm<Chips, Rows, Streams, Hidden> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

/// Collapses `Streams` into one branch input using a learned weight projection (`HeadWeights` or
/// `Coefficients`), pairing naturally with [`ManifoldMix`] inside [`crate::modules::residual::HyperMix`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
#[residency(children(Weights))]
pub struct WeightedCollapse<Streams, Weights> {
    pub weights: Weights,
    streams: PhantomData<Streams>,
}

impl<Streams, Weights> WeightedCollapse<Streams, Weights> {
    /// Constructs a collapse leaf that computes per-row collapse weights via `weights`.
    pub const fn new(weights: Weights) -> Self {
        Self {
            weights,
            streams: PhantomData,
        }
    }
}

impl<Chips: M, Cl: M, Sl: M, Streams: AxisName, Hidden: AxisName, Weights>
    !Op<&StreamsDm<Chips, Cl, Sl, Streams, Hidden>> for WeightedCollapse<Streams, Weights>
{
}

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    Weights,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&StreamsDm<Chips, Cl, Sl, Streams, Hidden>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for WeightedCollapse<Streams, Weights>
where
    Weights: for<'x> Op<
            &'x StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            Output = RowVecDm<Chips, Cl, Sl, WeightPad>,
        >,
{
    type Output = RowsDm<Chips, Cl, Sl, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        streams: &StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
    ) -> Self::Output {
        let pre = self.weights.forward(&mut *device, streams);
        Module::forward(
            &super::StreamCollapse::<Streams>::new(),
            device,
            method,
            state,
            (streams, &pre),
        )
    }
}

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    Weights,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
> crate::Module<&StreamsDm<Chips, Cl, Sl, Streams, Hidden>, PlainEnvArg, &mut ()>
    for WeightedCollapse<Streams, Weights>
where
    Weights: for<'x> Op<
            &'x StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            Output = RowVecDm<Chips, Cl, Sl, WeightPad>,
        >,
{
    type Output = RowsDm<Chips, Cl, Sl, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
    ) -> RowsDm<Chips, Cl, Sl, Hidden> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName, Weights>
    !Op<&StreamsHbm<Chips, Rows, Streams, Hidden>> for WeightedCollapse<Streams, Weights>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    Weights,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&StreamsHbm<Chips, Rows, Streams, Hidden>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for WeightedCollapse<Streams, Weights>
where
    Weights: for<'x> Op<
            &'x StreamsHbm<Chips, Rows, Streams, Hidden>,
            Output = RowVecHbm<Chips, Rows, WeightPad>,
        >,
{
    type Output = RowsHbm<Chips, Rows, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
    ) -> Self::Output {
        let pre = self.weights.forward(&mut *device, streams);
        Module::forward(
            &super::StreamCollapse::<Streams>::new(),
            device,
            method,
            state,
            (streams, &pre),
        )
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    Weights,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
> crate::Module<&StreamsHbm<Chips, Rows, Streams, Hidden>, PlainEnvArg, &mut ()>
    for WeightedCollapse<Streams, Weights>
where
    Weights: for<'x> Op<
            &'x StreamsHbm<Chips, Rows, Streams, Hidden>,
            Output = RowVecHbm<Chips, Rows, WeightPad>,
        >,
{
    type Output = RowsHbm<Chips, Rows, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &StreamsHbm<Chips, Rows, Streams, Hidden>,
    ) -> RowsHbm<Chips, Rows, Hidden> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName, Weights>
    !Op<&Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>>
    for WeightedCollapse<Streams, Weights>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Weights,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for WeightedCollapse<Streams, Weights>
where
    Weights: for<'x> Op<
            &'x Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            Output = Live<RowVecHbm<Chips, Rows, Eight>, Rows>,
        >,
{
    type Output = Live<RowsHbm<Chips, Rows, Hidden>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        streams: &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
    ) -> Self::Output {
        let pre = self.weights.forward(&mut *device, streams);
        Module::forward(
            &super::StreamCollapse::<Streams>::new(),
            device,
            method,
            state,
            (streams, pre.value()),
        )
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Weights,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
> crate::Module<&Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>, PlainEnvArg, &mut ()>
    for WeightedCollapse<Streams, Weights>
where
    Weights: for<'x> Op<
            &'x Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            Output = Live<RowVecHbm<Chips, Rows, Eight>, Rows>,
        >,
{
    type Output = Live<RowsHbm<Chips, Rows, Hidden>, Rows>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
    ) -> Live<RowsHbm<Chips, Rows, Hidden>, Rows> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName, Weights>
    !Op<(&StreamsHbm<Chips, Rows, Streams, Hidden>, &Value<Chips>)>
    for WeightedCollapse<Streams, Weights>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    Weights,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (&StreamsHbm<Chips, Rows, Streams, Hidden>, &Value<Chips>),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for WeightedCollapse<Streams, Weights>
where
    Weights: for<'x, 'c> Op<
            (
                &'x StreamsHbm<Chips, Rows, Streams, Hidden>,
                &'c Value<Chips>,
            ),
            Output = RowVecHbm<Chips, Rows, WeightPad>,
        >,
{
    type Output = RowsHbm<Chips, Rows, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        (streams, count): (&StreamsHbm<Chips, Rows, Streams, Hidden>, &Value<Chips>),
    ) -> Self::Output {
        let pre = self.weights.forward(&mut *device, (streams, count));
        Module::forward(
            &super::StreamCollapse::<Streams>::new(),
            device,
            method,
            state,
            (streams, &pre, count),
        )
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    Weights,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
> crate::Module<(&StreamsHbm<Chips, Rows, Streams, Hidden>, &Value<Chips>), PlainEnvArg, &mut ()>
    for WeightedCollapse<Streams, Weights>
where
    Weights: for<'x, 'c> Op<
            (
                &'x StreamsHbm<Chips, Rows, Streams, Hidden>,
                &'c Value<Chips>,
            ),
            Output = RowVecHbm<Chips, Rows, WeightPad>,
        >,
{
    type Output = RowsHbm<Chips, Rows, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&StreamsHbm<Chips, Rows, Streams, Hidden>, &Value<Chips>),
    ) -> RowsHbm<Chips, Rows, Hidden> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}
