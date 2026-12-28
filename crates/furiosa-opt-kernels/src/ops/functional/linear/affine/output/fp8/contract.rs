use super::*;
use crate::Module;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::fold::dot::products::{Between, Products, Through};
use crate::ops::primitives::method::{Direct, Sub};
use crate::ops::primitives::{Fold, Monoid, Packets};

/// The staged weight resident in the TRF.
pub(super) struct Stage;

impl<Hidden: AxisName, QWidth: AxisName> Module<&Weight<Hidden, QWidth>> for Stage {
    type Output = Resident<Hidden, QWidth>;

    fn forward(&self, context: &mut Device, weight: &Weight<Hidden, QWidth>) -> Self::Output {
        Contramap::<TrfTensor<_, _, _, _, _, _>, Direct<Sub>>::new().forward(context, weight.view())
    }
}

/// The contraction of `ROWS` rows at row group `offset` into the partial sums.
pub(super) struct Pass<const ROWS: usize>;

/// A [`Pass`]'s resident weight and quantized rows, and the partial sums with the row group.
type Operands<'a, Hidden, QWidth, Capacity> = (
    (
        &'a Resident<Hidden, QWidth>,
        &'a Source<Hidden, QWidth, Capacity>,
    ),
    (&'a mut tiles::Partial<Hidden, QWidth, Capacity>, usize),
);

impl<'a, Hidden: AxisName, QWidth: AxisName, Capacity: AxisName>
    Module<Operands<'a, Hidden, QWidth, Capacity>> for Pass<8>
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        ((weight, input), (output, offset)): Operands<'a, Hidden, QWidth, Capacity>,
    ) {
        let input = input
            .view()
            .tile::<m![Capacity % (Capacity / 4) / 8], 1, m![
                Capacity % (Capacity / 4) / 8 = 1 # (Capacity / 32), Capacity % 8, QWidth % 128
            ]>(offset);
        let output = output.view_mut().tile::<m![Capacity % (Capacity / 4) / 8], 1, m![
            Capacity % (Capacity / 4) / 8 = 1 #{!} (Capacity / 32), Capacity / (Capacity / 4), Capacity % 8, Hidden % 16
        ]>(offset);
        products::<_, _, _, _, m![Capacity % 8]>(context, input, weight, output);
    }
}

impl<'a, Hidden: AxisName, QWidth: AxisName, Capacity: AxisName>
    Module<Operands<'a, Hidden, QWidth, Capacity>> for Pass<32>
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        ((weight, input), (output, offset)): Operands<'a, Hidden, QWidth, Capacity>,
    ) {
        let input = input
            .view()
            .tile::<m![Capacity % (Capacity / 4) / 32], 1, m![
                Capacity % (Capacity / 4) / 32 = 1 # 4, Capacity % 32, QWidth % 128
            ]>(offset);
        let output = output.view_mut().tile::<m![Capacity % (Capacity / 4) / 32], 1, m![
            Capacity % (Capacity / 4) / 32 = 1 #{!} 4, Capacity % 32 / 8, Capacity / (Capacity / 4), Capacity % 8, Hidden % 16
        ]>(offset);
        products::<_, _, _, _, m![Capacity % 32]>(context, input, weight, output);
    }
}

/// The rows `Rows` of every row owner by the resident weight, the slices of an output's input
/// parts summed.
fn products<Hidden: AxisName, QWidth: AxisName, Capacity: AxisName, Place: M, Rows: M>(
    context: &mut Device,
    input: DmTensorView<
        '_,
        f8e4m3,
        Chip,
        Cluster<QWidth>,
        RowWise<Hidden, QWidth, Capacity>,
        impl M,
    >,
    weight: &Resident<Hidden, QWidth>,
    output: DmTensorViewMut<'_, bf16, Chip, Cluster<QWidth>, m![Hidden / 16], Place>,
) {
    type Spread<QWidth, Capacity, Rows> =
        m![{ Rows }, QWidth % 128 / 64, Capacity / (Capacity / 4)];
    type Outs<Hidden, Capacity, Rows> = m![{ Rows }, Capacity / (Capacity / 4), Hidden % 256 / 8];
    Fold::<
        { Monoid::Sum },
        DmTensor<bf16, Chip, Cluster<QWidth>, m![Hidden / 16], m![1]>,
        Products<
            Packets<m![{ Rows }, QWidth % 128 / 64], m![QWidth % 64]>,
            Packets<m![{ Spread<QWidth, Capacity, Rows> }, QWidth % 64 / 32], m![QWidth % 32]>,
            Packets<m![{ Spread<QWidth, Capacity, Rows> }, Hidden % 256 / 8], m![QWidth % 64]>,
            Packets<Outs<Hidden, Capacity, Rows>, m![1]>,
            Packets<Outs<Hidden, Capacity, Rows>, m![Hidden % 8]>,
        >,
    >::products(
        Through::<Spread<QWidth, Capacity, Rows>>::new(SwitchConfig::Broadcast1 {
            slice1: 4,
            slice0: 16,
        }),
        LaneMode::Interleaved,
        Between::<m![{ Rows }, Capacity / (Capacity / 4), Hidden % 16 / 8]>::new(),
    )
    .forward(context, (input, weight, output));
}
