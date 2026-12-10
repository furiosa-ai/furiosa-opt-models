//! Weighted FP32 stream collapse `bf16(sum_s pre_s * x_s)` over single-wave and tiled layouts.

use super::{
    ChunkDm, ChunkVrf, RowVecHbm, RowsHbm, SliceWidth, StreamsHbm, TileCluster, TileHeight,
    TiledSlice, WAVE_MAX_ROWS, WaveCluster, WaveDm, WaveRows, WaveSlice, WaveVrf,
};
use crate::Op;
use crate::load::Load;
use crate::tensor::live::Live;
use crate::tensor::memory::residency::Residency;
use crate::tensor::scalar::Value;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

type StreamScalarVrf<Chips, Rows, Streams> = WaveVrf<f32, Chips, Rows, m![Streams, 1 # 8]>;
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

    fn single_wave<Chips: M, Rows: AxisName, Hidden: AxisName, WeightPad: AxisName>(
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        weights: &RowVecHbm<Chips, Rows, WeightPad>,
    ) -> RowsHbm<Chips, Rows, Hidden>
    where
        Streams: AxisName,
    {
        type Wr<R> = Symbol<WaveRows<R>>;

        const {
            assert!(WeightPad::SIZE >= Streams::SIZE);
            assert!(Hidden::SIZE.is_multiple_of(8));
        }

        let x: WaveDm<bf16, Chips, Rows, m![Streams, Hidden]> = streams
            .view()
            .tile::<m![Rows / ({ Wr<Rows> })], 1, m![
                Rows / ({ Wr<Rows> }) = 1 # (Rows / ({ Wr<Rows> })),
                Rows % ({ Wr<Rows> }),
                Streams,
                Hidden
            ]>(0)
            .to_dm(&mut device.tdma);
        let w: WaveDm<f32, Chips, Rows, m![WeightPad]> = weights
            .view()
            .tile::<m![Rows / ({ Wr<Rows> })], 1, m![
                Rows / ({ Wr<Rows> }) = 1 # (Rows / ({ Wr<Rows> })),
                Rows % ({ Wr<Rows> }),
                WeightPad
            ]>(0)
            .to_dm(&mut device.tdma);
        let w: StreamScalarVrf<Chips, Rows, Streams> = device
            .sub
            .begin(unsafe {
                w.view().reshape::<
                    Chips,
                    WaveCluster<Rows>,
                    WaveSlice<Rows>,
                    m![Streams # ({ Symbol<WeightPad> })],
                >()
            })
            .fetch::<m![Streams], m![1 # 8]>()
            .collect::<m![Streams], m![1 # 8]>()
            .to_vrf();
        let y: WaveDm<bf16, Chips, Rows, m![Hidden]> = device
            .main
            .begin(x.view())
            .fetch::<m![Hidden / 8, Streams], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden / 8, Streams], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden / 8, Streams, Hidden % 8 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w)
            .vector_intra_slice_reduce::<Streams, m![Hidden / 8, Hidden % 8 / 4], m![Hidden % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![Hidden / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();
        let mut out: RowsHbm<Chips, Rows, Hidden> = HbmTensor::new();
        y.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![Rows / ({ Wr<Rows> })], 1, m![
                Rows / ({ Wr<Rows> }) = 1 #{!} (Rows / ({ Wr<Rows> })),
                Rows % ({ Wr<Rows> }),
                Hidden
            ]>(0),
        );
        out
    }

    fn tiled<Chips: M, Rows: AxisName, Hidden: AxisName, WeightPad: AxisName>(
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
        type OutElem<H> = m![H % ({ Sw<H> })];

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

            let y: ChunkDm<bf16, Chips, Rows, Hidden, OutElem<Hidden>> = device
                .main
                .begin(x.view())
                .fetch::<m![Hidden % ({ Sw<Hidden> }) / 8, Streams], m![Hidden % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % ({ Sw<Hidden> }) / 8, Streams], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Hidden % ({ Sw<Hidden> }) / 8, Streams, Hidden % 8 / 4],
                    m![Hidden % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w)
                .vector_intra_slice_reduce::<
                    Streams,
                    m![Hidden % ({ Sw<Hidden> }) / 8, Hidden % 8 / 4],
                    m![Hidden % 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<m![Hidden % ({ Sw<Hidden> }) / 8], m![Hidden % 8]>()
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();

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

    fn collapse<Chips: M, Rows: AxisName, Hidden: AxisName, WeightPad: AxisName>(
        device: &mut Device,
        streams: &StreamsHbm<Chips, Rows, Streams, Hidden>,
        weights: &RowVecHbm<Chips, Rows, WeightPad>,
        tiles: usize,
    ) -> RowsHbm<Chips, Rows, Hidden>
    where
        Streams: AxisName,
    {
        if const { Rows::SIZE <= WAVE_MAX_ROWS } {
            Self::single_wave(device, streams, weights)
        } else {
            Self::tiled(device, streams, weights, tiles)
        }
    }
}

impl<Streams> Default for StreamCollapse<Streams> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName, WeightPad: AxisName>
    Op<(
        &StreamsHbm<Chips, Rows, Streams, Hidden>,
        &RowVecHbm<Chips, Rows, WeightPad>,
    )> for StreamCollapse<Streams>
{
    type Output = RowsHbm<Chips, Rows, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        (streams, weights): (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowVecHbm<Chips, Rows, WeightPad>,
        ),
    ) -> Self::Output {
        let tiles = const { Rows::SIZE / TileHeight::<Rows>::SIZE };
        Self::collapse(device, streams, weights, tiles)
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName, WeightPad: AxisName>
    Op<(
        &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
        &RowVecHbm<Chips, Rows, WeightPad>,
    )> for StreamCollapse<Streams>
{
    type Output = Live<RowsHbm<Chips, Rows, Hidden>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        (streams, weights): (
            &Live<StreamsHbm<Chips, Rows, Streams, Hidden>, Rows>,
            &RowVecHbm<Chips, Rows, WeightPad>,
        ),
    ) -> Self::Output {
        let tiles = streams.count::<TileHeight<Rows>>();
        streams.with(Self::collapse(device, streams.value(), weights, tiles))
    }
}

impl<Chips: M, Rows: AxisName, Streams: AxisName, Hidden: AxisName, WeightPad: AxisName>
    Op<(
        &StreamsHbm<Chips, Rows, Streams, Hidden>,
        &RowVecHbm<Chips, Rows, WeightPad>,
        &Value<Chips>,
    )> for StreamCollapse<Streams>
{
    type Output = RowsHbm<Chips, Rows, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        (streams, weights, count): (
            &StreamsHbm<Chips, Rows, Streams, Hidden>,
            &RowVecHbm<Chips, Rows, WeightPad>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        let tiles = Live::<(), Rows>::read(count).count::<TileHeight<Rows>>();
        Self::collapse(device, streams, weights, tiles)
    }
}
