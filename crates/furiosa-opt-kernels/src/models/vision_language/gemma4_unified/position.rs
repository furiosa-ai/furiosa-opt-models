//! The position of a patch on a two-dimensional grid.

use crate::Module;
use crate::modules::elementwise::Add;
use crate::modules::indexing::Gather;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

/// A factorized position embedding: a table row for each position along each of two coordinates,
/// stored as one tensor under the embedding's own name.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Factorized<Table> {
    pub table: Table,
}

/// Each item's position row: the sum of its coordinates' table rows, read at the rows' byte
/// offsets, in FP32 and rounded once.
impl<
    'x,
    P: M,
    W: AxisName,
    R: AxisName,
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    Chips: M + 'static,
>
    Module<(
        &'x HbmTensor<i32, Chips, m![R]>,
        &'x HbmTensor<i32, Chips, m![R]>,
    )> for Factorized<&HbmTensor<D, Chips, m![{ P }, W]>>
{
    type Output = HbmTensor<D, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (first, second): (
            &'x HbmTensor<i32, Chips, m![R]>,
            &'x HbmTensor<i32, Chips, m![R]>,
        ),
    ) -> Self::Output {
        let first = Module::forward(&Gather, &mut *device, (self.table, first));
        let second = Module::forward(&Gather, &mut *device, (self.table, second));
        Module::forward(&Add, device, (&first, &second))
    }
}

/// The owned table runs as its borrowed view.
impl<
    'x,
    P: M,
    W: AxisName,
    R: AxisName,
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    Chips: M + 'static,
>
    Module<(
        &'x HbmTensor<i32, Chips, m![R]>,
        &'x HbmTensor<i32, Chips, m![R]>,
    )> for Factorized<HbmTensor<D, Chips, m![{ P }, W]>>
{
    type Output = HbmTensor<D, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        offsets: (
            &'x HbmTensor<i32, Chips, m![R]>,
            &'x HbmTensor<i32, Chips, m![R]>,
        ),
    ) -> Self::Output {
        Module::forward(&Factorized { table: &self.table }, device, offsets)
    }
}
