//! Weighted FP32 stream collapse `bf16(sum_s pre_s * x_s)` over single-wave and tiled layouts.

use super::{
    BurstDm, BurstSlice, BurstVrf, BurstWidth, ChunkDm, ChunkVrf, PrefixRows, RowVecDm, RowVecHbm,
    RowsDm, RowsHbm, SliceWidth, StreamsDm, StreamsHbm, TileCluster, TileHeight, TiledSlice,
    WAVE_MAX_ROWS, WaveCluster, WaveRows,
};
use crate::load::Load;
use crate::schedule::algebra::{Context, Method, Quant, Transfer, is_legal_mapping};
use crate::tensor::live::Live;
use crate::tensor::memory::residency::Residency;
use crate::tensor::scalar::Value;
use crate::{Module, Op};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

type StreamScalarVrf<Chips, Cl, Sl, Streams> = VrfTensor<f32, Chips, Cl, Sl, m![Streams, 1 # 8]>;
type BurstScalarVrf<Chips, Rows, Hidden, Streams> =
    BurstVrf<f32, Chips, Rows, Hidden, m![Streams, 1 # 8]>;
type ChunkScalarVrf<Chips, Rows, Hidden, Streams> =
    ChunkVrf<f32, Chips, Rows, Hidden, m![Streams, 1 # 8]>;

/// Collapses `[Rows, Streams, Hidden]` BF16 streams with per-row FP32 weights into `[Rows, Hidden]`.
///
/// Selects single-wave one-row-per-slice placement for `Rows <= 512` and 64-row tiled streaming
/// for larger envelopes, with runtime tile counts via [`Live`] or a device count tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct StreamCollapse<Streams>(PhantomData<Streams>);

impl<Streams> StreamCollapse<Streams> {
    /// Constructs a stateless stream-collapse leaf.
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    fn collapse_tu<const U: Tu, Chips: M, Cl: M, Sl: M, Hidden: AxisName>(
        tu: &mut TuContext<U>,
        streams: DmTensorView<'_, bf16, Chips, Cl, Sl, m![Streams, Hidden]>,
        w: &StreamScalarVrf<Chips, Cl, Sl, Streams>,
    ) -> RowsDm<Chips, Cl, Sl, Hidden>
    where
        Streams: AxisName,
    {
        tu.begin(streams)
            .fetch::<m![Hidden / 8, Streams], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden / 8, Streams], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden / 8, Streams, Hidden % 8 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), w)
            .vector_intra_slice_reduce::<Streams, m![Hidden / 8, Hidden % 8 / 4], m![Hidden % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit()
    }

    fn collapse_dm_on<
        const CONTEXT: Context,
        Chips: M,
        Cl: M,
        Sl: M,
        Hidden: AxisName,
        WeightPad: AxisName,
    >(
        device: &mut Device,
        streams: &StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
        weights: &RowVecDm<Chips, Cl, Sl, WeightPad>,
    ) -> RowsDm<Chips, Cl, Sl, Hidden>
    where
        Streams: AxisName,
    {
        const {
            assert!(
                is_legal_mapping::<StreamsDm<Chips, Cl, Sl, Streams, Hidden>>(),
                "StreamCollapse DM streams must satisfy five-level Mapping bounds"
            );
            assert!(
                is_legal_mapping::<RowVecDm<Chips, Cl, Sl, WeightPad>>(),
                "StreamCollapse DM weights must satisfy five-level Mapping bounds"
            );
            assert!(WeightPad::SIZE >= Streams::SIZE);
            assert!(Hidden::SIZE.is_multiple_of(8));
        }

        let w: StreamScalarVrf<Chips, Cl, Sl, Streams> = device
            .sub
            .begin(unsafe {
                weights
                    .view()
                    .reshape::<Chips, Cl, Sl, m![Streams # ({ Symbol<WeightPad> })]>()
            })
            .fetch::<m![Streams], m![1 # 8]>()
            .collect::<m![Streams], m![1 # 8]>()
            .to_vrf();
        if const { matches!(CONTEXT, Context::Sub) } {
            Self::collapse_tu(&mut device.sub, streams.view(), &w)
        } else {
            Self::collapse_tu(&mut device.main, streams.view(), &w)
        }
    }

    fn single_wave_tu<const U: Tu, Chips: M, Rows: AxisName, Hidden: AxisName>(
        tu: &mut TuContext<U>,
        x: DmTensorView<
            '_,
            bf16,
            Chips,
            WaveCluster<Rows>,
            BurstSlice<Rows, Hidden>,
            m![Streams, Hidden % ({ Symbol<BurstWidth<Rows, Hidden>> })],
        >,
        w: &BurstScalarVrf<Chips, Rows, Hidden, Streams>,
    ) -> BurstDm<bf16, Chips, Rows, Hidden, m![Hidden % ({ Symbol<BurstWidth<Rows, Hidden>> })]>
    where
        Streams: AxisName,
    {
        type Bw<R, H> = Symbol<BurstWidth<R, H>>;
        tu.begin(x)
            .fetch::<m![Hidden % ({ Bw<Rows, Hidden> }) / 8, Streams], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % ({ Bw<Rows, Hidden> }) / 8, Streams], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Hidden % ({ Bw<Rows, Hidden> }) / 8, Streams, Hidden % 8 / 4],
                m![Hidden % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), w)
            .vector_intra_slice_reduce::<
                Streams,
                m![Hidden % ({ Bw<Rows, Hidden> }) / 8, Hidden % 8 / 4],
                m![Hidden % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![Hidden % ({ Bw<Rows, Hidden> }) / 8], m![Hidden % 8]>()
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
        WeightPad: AxisName,
        OutE: M,
    >(
        device: &mut Device,
        streams: HbmTensorView<'_, bf16, Chips, m![Rows, Streams, Hidden]>,
        weights: HbmTensorView<'_, f32, Chips, m![Rows, WeightPad]>,
        out: HbmTensorViewMut<'_, bf16, Chips, OutE>,
    ) where
        Streams: AxisName,
    {
        type Wr<R> = Symbol<WaveRows<R>>;
        type Bw<R, H> = Symbol<BurstWidth<R, H>>;

        const {
            assert!(WeightPad::SIZE >= Streams::SIZE);
            assert!(Hidden::SIZE.is_multiple_of(8));
        }

        let x: BurstDm<bf16, Chips, Rows, Hidden, m![Streams, Hidden % ({ Bw<Rows, Hidden> })]> =
            streams
                .tile::<m![Rows / ({ Wr<Rows> })], 1, m![
                    Rows / ({ Wr<Rows> }) = 1 # (Rows / ({ Wr<Rows> })),
                    Rows % ({ Wr<Rows> }),
                    Streams,
                    Hidden
                ]>(0)
                .to_dm(&mut device.tdma);
        let w: BurstDm<f32, Chips, Rows, Hidden, m![WeightPad]> = weights
            .tile::<m![Rows / ({ Wr<Rows> })], 1, m![
                Rows / ({ Wr<Rows> }) = 1 # (Rows / ({ Wr<Rows> })),
                Rows % ({ Wr<Rows> }),
                WeightPad
            ]>(0)
            .to_dm(&mut device.tdma);
        let w: BurstScalarVrf<Chips, Rows, Hidden, Streams> = device
            .sub
            .begin(unsafe {
                w.view().reshape::<
                    Chips,
                    WaveCluster<Rows>,
                    BurstSlice<Rows, Hidden>,
                    m![Streams # ({ Symbol<WeightPad> })],
                >()
            })
            .fetch::<m![Streams], m![1 # 8]>()
            .collect::<m![Streams], m![1 # 8]>()
            .to_vrf();
        let y = if const { matches!(CONTEXT, Context::Sub) } {
            Self::single_wave_tu::<{ Tu::Sub }, Chips, Rows, Hidden>(&mut device.sub, x.view(), &w)
        } else {
            Self::single_wave_tu::<{ Tu::Main }, Chips, Rows, Hidden>(
                &mut device.main,
                x.view(),
                &w,
            )
        };
        y.view().to_hbm_view(&mut device.tdma, out);
    }

    fn single_wave_on<
        const CONTEXT: Context,
        Chips: M,
        Rows: AxisName,
        Hidden: AxisName,
        WeightPad: AxisName,
    >(
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        weights: &RowVecHbm<Chips, Rows, WeightPad>,
    ) -> RowsHbm<Chips, Rows, Hidden>
    where
        Streams: AxisName,
    {
        type Wr<R> = Symbol<WaveRows<R>>;
        let mut out: RowsHbm<Chips, Rows, Hidden> = HbmTensor::new();
        let dst = out.view_mut().tile::<m![Rows / ({ Wr<Rows> })], 1, m![
            Rows / ({ Wr<Rows> }) = 1 #{!} (Rows / ({ Wr<Rows> })),
            Rows % ({ Wr<Rows> }),
            Hidden
        ]>(0);
        Self::single_wave_view_on::<CONTEXT, Chips, Rows, Hidden, WeightPad, _>(
            device,
            streams.view(),
            weights.view(),
            dst,
        );
        out
    }

    fn single_wave_prefix_on<
        const CONTEXT: Context,
        Chips: M,
        Rows: AxisName,
        Hidden: AxisName,
        WeightPad: AxisName,
        const P: usize,
    >(
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        weights: &RowVecHbm<Chips, Rows, WeightPad>,
    ) -> RowsHbm<Chips, Rows, Hidden>
    where
        Streams: AxisName,
    {
        type Pr<const P: usize> = Symbol<PrefixRows<P>>;
        // SAFETY: aliasing outer `Rows` as padded `P # Rows` and then compact `P` views the first `P` contiguous rows without copying.
        let s_pad: HbmTensor<bf16, Chips, m![{ Pr<P> } # Rows, Streams, Hidden]> =
            unsafe { streams.view().alias() };
        let s_compact: StreamsHbm<Chips, PrefixRows<P>, Streams, Hidden> =
            unsafe { s_pad.view().alias() };
        // SAFETY: same prefix alias for weight rows.
        let w_pad: HbmTensor<f32, Chips, m![{ Pr<P> } # Rows, WeightPad]> =
            unsafe { weights.view().alias() };
        let w_compact: RowVecHbm<Chips, PrefixRows<P>, WeightPad> = unsafe { w_pad.view().alias() };
        let mut out: RowsHbm<Chips, Rows, Hidden> = HbmTensor::new();
        // SAFETY: padded outer `Rows` targets the first `P` contiguous output rows.
        let dst = unsafe {
            out.view_mut()
                .reshape::<Chips, m![{ Pr<P> } # Rows, Hidden]>()
        };
        Self::single_wave_view_on::<CONTEXT, Chips, PrefixRows<P>, Hidden, WeightPad, _>(
            device,
            s_compact.view(),
            w_compact.view(),
            dst,
        );
        out
    }

    fn tiled_tu<const U: Tu, Chips: M, Rows: AxisName, Hidden: AxisName>(
        tu: &mut TuContext<U>,
        x: DmTensorView<
            '_,
            bf16,
            Chips,
            TileCluster<Rows>,
            TiledSlice<Rows, Hidden>,
            m![Streams, Hidden % ({ Symbol<SliceWidth<Hidden>> })],
        >,
        w: &ChunkScalarVrf<Chips, Rows, Hidden, Streams>,
    ) -> ChunkDm<bf16, Chips, Rows, Hidden, m![Hidden % ({ Symbol<SliceWidth<Hidden>> })]>
    where
        Streams: AxisName,
    {
        type Sw<H> = Symbol<SliceWidth<H>>;
        tu.begin(x)
            .fetch::<m![Hidden % ({ Sw<Hidden> }) / 8, Streams], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % ({ Sw<Hidden> }) / 8, Streams], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Hidden % ({ Sw<Hidden> }) / 8, Streams, Hidden % 8 / 4],
                m![Hidden % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), w)
            .vector_intra_slice_reduce::<
                Streams,
                m![Hidden % ({ Sw<Hidden> }) / 8, Hidden % 8 / 4],
                m![Hidden % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![Hidden % ({ Sw<Hidden> }) / 8], m![Hidden % 8]>()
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
        WeightPad: AxisName,
    >(
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        weights: &RowVecHbm<Chips, Rows, WeightPad>,
        tiles: usize,
    ) -> RowsHbm<Chips, Rows, Hidden>
    where
        Streams: AxisName,
    {
        type Th<R> = Symbol<TileHeight<R>>;
        type Sw<H> = Symbol<SliceWidth<H>>;
        type SliceElem<S, H> = m![S, H % ({ Sw<H> })];

        const {
            assert!(WeightPad::SIZE >= Streams::SIZE);
            assert!(Hidden::SIZE.is_multiple_of(8));
        }

        let mut output: RowsHbm<Chips, Rows, Hidden> = HbmTensor::new();
        let sv = streams.view();
        let pv = weights.view();
        for tile in 0..tiles {
            let mut x: ChunkDm<bf16, Chips, Rows, Hidden, SliceElem<Streams, Hidden>> =
                DmTensor::new();
            sv.tile::<
                m![Rows / ({ Th<Rows> })],
                1,
                m![Rows / ({ Th<Rows> }) = 1 # (Rows / ({ Th<Rows> })), Rows % ({ Th<Rows> }), Streams, Hidden],
            >(tile)
            .to_dm_view(&mut device.tdma, x.view_mut());

            let mut w: ChunkDm<f32, Chips, Rows, Hidden, m![WeightPad]> = DmTensor::new();
            pv.tile::<
                m![Rows / ({ Th<Rows> })],
                1,
                m![Rows / ({ Th<Rows> }) = 1 # (Rows / ({ Th<Rows> })), Rows % ({ Th<Rows> }), WeightPad],
            >(tile)
            .to_dm_view(&mut device.tdma, w.view_mut());

            let w: ChunkScalarVrf<Chips, Rows, Hidden, Streams> = device
                .sub
                .begin(unsafe {
                    w.view().reshape::<
                        Chips,
                        TileCluster<Rows>,
                        TiledSlice<Rows, Hidden>,
                        m![Streams # ({ Symbol<WeightPad> })],
                    >()
                })
                .fetch::<m![Streams], m![1 # 8]>()
                .collect::<m![Streams], m![1 # 8]>()
                .to_vrf();

            let y = if const { matches!(CONTEXT, Context::Sub) } {
                Self::tiled_tu::<{ Tu::Sub }, Chips, Rows, Hidden>(&mut device.sub, x.view(), &w)
            } else {
                Self::tiled_tu::<{ Tu::Main }, Chips, Rows, Hidden>(&mut device.main, x.view(), &w)
            };

            y.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<
                    m![Rows / ({ Th<Rows> })],
                    1,
                    m![Rows / ({ Th<Rows> }) = 1 #{!} (Rows / ({ Th<Rows> })), Rows % ({ Th<Rows> }), Hidden],
                >(tile),
            );
        }
        output
    }

    fn collapse_on<
        const CONTEXT: Context,
        Chips: M,
        Rows: AxisName,
        Hidden: AxisName,
        WeightPad: AxisName,
    >(
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        weights: &RowVecHbm<Chips, Rows, WeightPad>,
        tiles: usize,
    ) -> RowsHbm<Chips, Rows, Hidden>
    where
        Streams: AxisName,
    {
        if const { Rows::SIZE <= WAVE_MAX_ROWS } {
            Self::single_wave_on::<CONTEXT, _, _, _, _>(device, streams, weights)
        } else {
            Self::tiled_on::<CONTEXT, _, _, _, _>(device, streams, weights, tiles)
        }
    }
}

impl<Streams> Default for StreamCollapse<Streams> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Chips: M, Cl: M, Sl: M, Streams: AxisName, Hidden: AxisName, WeightPad: AxisName>
    !Op<(
        &StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
        &RowVecDm<Chips, Cl, Sl, WeightPad>,
    )> for StreamCollapse<Streams>
{
}

impl<Chips: M, Cl: M, Sl: M, Streams: AxisName, Hidden: AxisName, WeightPad: AxisName>
    !Op<(
        StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
        RowVecDm<Chips, Cl, Sl, WeightPad>,
    )> for StreamCollapse<Streams>
{
}

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            &RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for StreamCollapse<Streams>
{
    type Output = RowsDm<Chips, Cl, Sl, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (streams, weights): (
            &StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            &RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "StreamCollapse executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop),
                "StreamCollapse on DM preserves placement and requires Transfer::Noop"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "StreamCollapse requires Quant::Inherit or Quant::Bf16"
            );
        }
        Self::collapse_dm_on::<CONTEXT, _, _, _, _, _>(device, streams, weights)
    }
}

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for StreamCollapse<Streams>
{
    type Output = RowsDm<Chips, Cl, Sl, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        (streams, weights): (
            StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
    ) -> Self::Output {
        Module::forward(self, device, method, state, (&streams, &weights))
    }
}

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            &RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
        PlainEnvArg,
        &mut (),
    > for StreamCollapse<Streams>
{
    type Output = RowsDm<Chips, Cl, Sl, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            &RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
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

impl<
    Chips: M,
    Cl: M,
    Sl: M,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
        PlainEnvArg,
        &mut (),
    > for StreamCollapse<Streams>
{
    type Output = RowsDm<Chips, Cl, Sl, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            StreamsDm<Chips, Cl, Sl, Streams, Hidden>,
            RowVecDm<Chips, Cl, Sl, WeightPad>,
        ),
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

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName, WeightPad: AxisName>
    !Op<(
        &StreamsHbm<Chips, Rows, Streams, Hidden>,
        &RowVecHbm<Chips, Rows, WeightPad>,
    )> for StreamCollapse<Streams>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowVecHbm<Chips, Rows, WeightPad>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for StreamCollapse<Streams>
{
    type Output = RowsHbm<Chips, Rows, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (streams, weights): (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowVecHbm<Chips, Rows, WeightPad>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "StreamCollapse executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "StreamCollapse on HBM requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "StreamCollapse requires Quant::Inherit or Quant::Bf16"
            );
        }
        let tiles = const { Rows::SIZE / TileHeight::<Rows>::SIZE };
        Self::collapse_on::<CONTEXT, _, _, _, _>(device, streams, weights, tiles)
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowVecHbm<Chips, Rows, WeightPad>,
        ),
        PlainEnvArg,
        &mut (),
    > for StreamCollapse<Streams>
{
    type Output = RowsHbm<Chips, Rows, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowVecHbm<Chips, Rows, WeightPad>,
        ),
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

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName, WeightPad: AxisName>
    !Op<(
        &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
        &RowVecHbm<Chips, Rows, WeightPad>,
    )> for StreamCollapse<Streams>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            &RowVecHbm<Chips, Rows, WeightPad>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for StreamCollapse<Streams>
{
    type Output = Live<RowsHbm<Chips, Rows, Hidden>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (streams, weights): (
            &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            &RowVecHbm<Chips, Rows, WeightPad>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "StreamCollapse executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "StreamCollapse on HBM requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "StreamCollapse requires Quant::Inherit or Quant::Bf16"
            );
        }
        let tiles = streams.count::<TileHeight<Rows>>();
        streams.with(Self::collapse_on::<CONTEXT, _, _, _, _>(
            device,
            streams.value(),
            weights,
            tiles,
        ))
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            &RowVecHbm<Chips, Rows, WeightPad>,
        ),
        PlainEnvArg,
        &mut (),
    > for StreamCollapse<Streams>
{
    type Output = Live<RowsHbm<Chips, Rows, Hidden>, Rows>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            &RowVecHbm<Chips, Rows, WeightPad>,
        ),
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

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName, WeightPad: AxisName>
    !Op<(
        &StreamsHbm<Chips, Rows, Streams, Hidden>,
        &RowVecHbm<Chips, Rows, WeightPad>,
        &Value<Chips>,
    )> for StreamCollapse<Streams>
{
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowVecHbm<Chips, Rows, WeightPad>,
            &Value<Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for StreamCollapse<Streams>
{
    type Output = RowsHbm<Chips, Rows, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (streams, weights, count): (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowVecHbm<Chips, Rows, WeightPad>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "StreamCollapse executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "StreamCollapse on HBM requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "StreamCollapse requires Quant::Inherit or Quant::Bf16"
            );
        }
        let live = count.extent::<m![Rows]>();
        if const { Rows::SIZE <= WAVE_MAX_ROWS && Rows::SIZE > 8 && Rows::SIZE.is_multiple_of(8) }
            && live <= 8
        {
            Self::single_wave_prefix_on::<CONTEXT, Chips, Rows, Hidden, WeightPad, 8>(
                device, streams, weights,
            )
        } else if const {
            Rows::SIZE <= WAVE_MAX_ROWS && Rows::SIZE > 16 && Rows::SIZE.is_multiple_of(16)
        } && live <= 16
        {
            Self::single_wave_prefix_on::<CONTEXT, Chips, Rows, Hidden, WeightPad, 16>(
                device, streams, weights,
            )
        } else if const {
            Rows::SIZE <= WAVE_MAX_ROWS && Rows::SIZE > 64 && Rows::SIZE.is_multiple_of(64)
        } && live <= 64
        {
            Self::single_wave_prefix_on::<CONTEXT, Chips, Rows, Hidden, WeightPad, 64>(
                device, streams, weights,
            )
        } else {
            let tiles = Live::<(), Rows>::read(count).count::<TileHeight<Rows>>();
            Self::collapse_on::<CONTEXT, _, _, _, _>(device, streams, weights, tiles)
        }
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    WeightPad: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowVecHbm<Chips, Rows, WeightPad>,
            &Value<Chips>,
        ),
        PlainEnvArg,
        &mut (),
    > for StreamCollapse<Streams>
{
    type Output = RowsHbm<Chips, Rows, Hidden>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowVecHbm<Chips, Rows, WeightPad>,
            &Value<Chips>,
        ),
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
