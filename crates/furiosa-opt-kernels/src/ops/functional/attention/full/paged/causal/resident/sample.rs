//! A first peak of each query over a few keys of every slice.

use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;

/// Fills the operand registers with the first sixteen keys a slice holds of head `.1`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct RegisterSample;

impl<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>
    Module<(&Key<Chips, KvHeads, Head>, usize)> for RegisterSample
{
    type Output = SampleRegister<Chips, KvHeads, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (keys, head): (&Key<Chips, KvHeads, Head>, usize),
    ) -> Self::Output {
        device
        .sub
        .begin(
            keys.view()
                .tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, Keys % { SLICE_KEYS }, Head]>(
                    head,
                )
                .tile::<m![Keys % { SLICE_KEYS } / 16], 1, m![
                    KvHeads % 2 = 1 # 2,
                    Keys % { SLICE_KEYS } / 16 = 1 # { SLICE_KEYS / 16 },
                    Keys % 16,
                    Head
                ]>(0),
        )
        .fetch::<m![Keys % 8, Head / 16, Keys % 16 / 8], m![Head % 16]>()
        .collect::<m![Keys % 8, Head / 16, Keys % 16 / 8], m![Head % 16]>()
        .to_trf()
    }
}

/// Scaled product of every query of a block with the sampled keys.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct SampleScore;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        f32,
        (
            &Query<Chips, KvHeads, Groups, Head>,
            &SampleRegister<Chips, KvHeads, Head>,
        ),
    )> for SampleScore
{
    type Output = Sample<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (scale, (query, sample)): (
            f32,
            (
                &Query<Chips, KvHeads, Groups, Head>,
                &SampleRegister<Chips, KvHeads, Head>,
            ),
        ),
    ) -> Self::Output {
        type Stream<Groups, Head> = m![{ RowPair }, { RowGroup }, Groups, Head / 16];
        type Steps<Groups, Head> = m![{ Stream<Groups, Head> }, Keys % 16 / 8];
        type Sums<Groups> = m![{ RowPair }, { RowGroup }, Groups, Keys % 16 / 8];
        device
            .main
            .begin(query.view())
            .fetch::<m![{ RowPair }, Head / 16], m![Queries % 2, Head % 16]>()
            .switch::<Slices, Stream<Groups, Head>>(SwitchConfig::Broadcast01 {
                slice1: Keys::SIZE / SLICE_KEYS,
                slice0: 1,
                time0: 8,
            })
            .collect::<m![{ Stream<Groups, Head> }, Queries % 2], m![Head % 16]>()
            .contract_outer::<Steps<Groups, Head>, m![Queries % 2, Head % 16], _, _, _>(sample)
            .contract_packet::<m![Queries % 2]>()
            .contract_time::<Sums<Groups>>()
            .contract_lane::<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Sums<Groups> }, Queries % 2, Keys % 8 / 4], m![Keys % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_widen_concat::<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>()
            .vector_final()
            .commit_trim::<m![Keys % 8]>()
            .commit_cast::<bf16>()
            .commit()
    }
}

/// Largest score of each query over a slice's sampled keys.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct SamplePeak;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>
    Module<&Sample<Chips, KvHeads, Groups>> for SamplePeak
{
    type Output = Peak<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        sampled: &Sample<Chips, KvHeads, Groups>,
    ) -> Self::Output {
        device
        .main
        .begin(sampled.view())
        .fetch::<m![Groups, Queries % { TILE_ROWS }, Keys % 16 / 8], m![Keys % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Groups, Queries % { TILE_ROWS }, Keys % 16 / 8], m![Keys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Groups, Queries % { TILE_ROWS }, Keys % 16 / 4], m![Keys % 4]>()
        .vector_intra_slice_reduce::<Keys, m![Groups, Queries % { TILE_ROWS }], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit()
    }
}
