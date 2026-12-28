//! Query-key scores and their peaks.

use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Sub};
use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;
use crate::ops::primitives::Fold;
use crate::ops::primitives::Monoid;
use crate::ops::primitives::Packets;
use crate::ops::primitives::fold::dot::products::{Plain, Products, Through};

/// Fills the operand registers with query block `.1`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct RegisterQueries;

impl<Chips: M + 'static, QAxis: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(&Queried<Chips, QAxis, KvHeads, Groups, Head>, usize)> for RegisterQueries
{
    type Output = QueryRegister<Chips, KvHeads, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (queries, block): (&Queried<Chips, QAxis, KvHeads, Groups, Head>, usize),
    ) -> Self::Output {
        Contramap::<TrfTensor<_, _, _, _, _, _>, Direct<Sub>>::new().forward(
            device,
            queries
                .view()
                .tile::<m![{ B<QAxis, KvHeads> }], 1, BlockRows<QAxis, KvHeads, Groups, Head>>(
                    block,
                ),
        )
    }
}

/// Multiplies every key of a span by the resident queries.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Score;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        &Key<Chips, KvHeads, Head>,
        &QueryRegister<Chips, KvHeads, Groups, Head>,
    )> for Score
{
    type Output = Scores<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (key, queries): (
            &Key<Chips, KvHeads, Head>,
            &QueryRegister<Chips, KvHeads, Groups, Head>,
        ),
    ) -> Self::Output {
        Fold::<
            { Monoid::Sum },
            DmTensor<f32, _, _, _, _>,
            Products<
                Packets<m![Head / 8], m![{ K<KvHeads> } % 4, Head % 8]>,
                Packets<
                    m![{ K<KvHeads> } / 4, Head / 8, { K<KvHeads> } % 4 / 2],
                    m![{ K<KvHeads> } % 2, Head % 8],
                >,
                Packets<
                    m![{ K<KvHeads> } / 4, Head / 8, { Q<KvHeads> } % 4 / 2],
                    m![{ K<KvHeads> } % 4, Head % 8],
                >,
                Packets<m![{ K<KvHeads> } / 4, { Q<KvHeads> } % 4 / 2], m![{ K<KvHeads> } % 4]>,
                Packets<
                    m![{ K<KvHeads> } / 4, { Q<KvHeads> } % 4 / 2, { Q<KvHeads> } % 2, Groups],
                    m![{ K<KvHeads> } % 4 # 8],
                    m![{ K<KvHeads> } % 4],
                >,
            >,
        >::products(
            Through::<m![{ K<KvHeads> } / 4, Head / 8]>::new(SwitchConfig::Broadcast01 {
                slice1: Keys::<KvHeads>::SIZE / 4,
                slice0: 1,
                time0: Head::SIZE / 8,
            }),
            LaneMode::Sequential,
            Plain,
        )
        .forward(&mut *device, (key.view(), queries, ()))
    }
}

/// Largest scaled score of each query over the keys it sees.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Peaks;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>
    Module<(
        f32,
        (
            &Scores<Chips, KvHeads, Groups>,
            &Hidden<Chips, KvHeads, Groups>,
        ),
    )> for Peaks
{
    type Output = Peak<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (scale, (scores, hidden)): (
            f32,
            (
                &Scores<Chips, KvHeads, Groups>,
                &Hidden<Chips, KvHeads, Groups>,
            ),
        ),
    ) -> Self::Output {
        masked(device, (scores, hidden))
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_intra_slice_reduce::<
            Keys<KvHeads>,
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2],
            m![1 # 4],
        >(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit()
    }
}

pub(super) fn masked<'l, Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    device: &'l mut Device,
    (scores, hidden): (
        &'l Scores<Chips, KvHeads, Groups>,
        &Hidden<Chips, KvHeads, Groups>,
    ),
) -> Masked<'l, Chips, KvHeads, Groups> {
    let tagged = device
        .main
        .begin(scores.view())
        .fetch::<
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 8],
            m![{ K<KvHeads> } % 8],
        >()
        .collect::<
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 8],
            m![{ K<KvHeads> } % 8],
        >()
        .vector_init()
        .vector_tagged(hidden);
    VectorTensor::<_, _, f32, _, _, _, _, _, _, _, _, _>::vector_logic_with_mode(
        tagged,
        LogicBinaryOpF32::BitAnd,
        BinaryArgMode::Mode11,
        Branched::imm(HIDDEN, f32::from_bits(LOWEST)),
    )
    .vector_narrow_split::<
        m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 4],
        m![{ K<KvHeads> } % 4],
    >()
}
