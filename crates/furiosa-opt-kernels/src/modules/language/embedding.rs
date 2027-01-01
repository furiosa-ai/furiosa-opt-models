//! Token embedding tables.

use crate::Module;
use crate::functional::elementwise::mul;
use crate::functional::embedding;
use crate::functional::embedding::{Ids, Vectors};
use crate::functional::normalization::{Blocked, Spread};
use crate::primitives::{Transport, contramap};
use crate::tensor::{
    Parameter,
    layout::{Packets, Single},
    live::Live,
    memory::Transfer,
    prelude::*,
};
use std::borrow::Borrow;
use std::marker::PhantomData;

/// Look up token features by token IDs.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Embedding<
    Vocabulary: AxisName,
    Hidden: AxisName,
    Chips: M = m![1],
    Table = Parameter<m![Vocabulary, Hidden], Chips>,
> {
    pub weight: Table,
    pub features: PhantomData<(Vocabulary, Hidden, Chips)>,
}

impl<Vocabulary: AxisName, Hidden: AxisName, Chips: M, Table>
    Embedding<Vocabulary, Hidden, Chips, Table>
{
    pub const fn new(weight: Table) -> Self {
        Self {
            weight,
            features: PhantomData,
        }
    }
}

/// Select the row of one token ID, at the byte offset of its row.
impl<Vocabulary: AxisName, Hidden: AxisName, Chips: M, Table> Module<&HbmTensor<i32, Chips, m![1]>>
    for Embedding<Vocabulary, Hidden, Chips, Table>
where
    Table: Borrow<HbmTensor<bf16, Chips, m![Vocabulary, Hidden]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Hidden]>;

    fn forward(&self, device: &mut Device, id: &HbmTensor<i32, Chips, m![1]>) -> Self::Output {
        let stride = const { (Hidden::SIZE * bf16::BITS / 8) as i32 };
        let offset = mul(&mut *device, (id, stride));
        let offset = contramap::<HbmTensor<i32, Chips, m![Single]>, { Transport::Tdma }, (), _>(
            &mut *device,
            &offset,
        );
        embedding::embedding(device, (&offset, self.weight.borrow()))
    }
}

impl<'x, Vocabulary: AxisName, Hidden: AxisName, Rows: AxisName, Table, Chips: M + 'static>
    Module<&'x HbmTensor<i32, Chips, Packets<Rows>>> for Embedding<Vocabulary, Hidden, Chips, Table>
where
    Table: Borrow<HbmTensor<bf16, Chips, m![Vocabulary, Hidden]>>,
{
    type Output = Vectors<Hidden, Rows, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        ids: &'x HbmTensor<i32, Chips, Packets<Rows>>,
    ) -> Self::Output {
        embedding::embedding(device, (ids, self.weight.borrow()))
    }
}

/// The rows of a launch's tokens in the decoder's feature mapping, with the launch's live rows.
impl<'x, Vocabulary: AxisName, Hidden: AxisName, Rows: AxisName, Table, Chips: M + 'static>
    Module<(&'x Ids<Rows, Chips>, Live<(), Rows>)> for Embedding<Vocabulary, Hidden, Chips, Table>
where
    Table: Borrow<HbmTensor<bf16, Chips, m![Vocabulary, Hidden]>>,
{
    type Output = Live<Spread<Hidden, Rows, Chips>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        (ids, tiles): (&'x Ids<Rows, Chips>, Live<(), Rows>),
    ) -> Self::Output {
        let rows = tiles.with(Module::forward(&self, &mut *device, ids));
        rows.reorder(device)
    }
}

/// The features of a launch's live tokens, written in the rows given.
impl<Vocabulary: AxisName, Hidden: AxisName, Capacity: AxisName, Table, Chips: M + 'static>
    Module<(
        &Ids<Capacity, Chips>,
        Live<(), Capacity>,
        &mut HbmTensor<bf16, Chips, Blocked<Hidden, Capacity>>,
    )> for Embedding<Vocabulary, Hidden, Chips, Table>
where
    Table: Borrow<HbmTensor<bf16, Chips, m![Vocabulary, Hidden]>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        input: (
            &Ids<Capacity, Chips>,
            Live<(), Capacity>,
            &mut HbmTensor<bf16, Chips, Blocked<Hidden, Capacity>>,
        ),
    ) {
        embedding::embedding(device, (input, self.weight.borrow()))
    }
}

/// The rows of a table of either float type, one a token ID.
impl<D: Scalar, Vocabulary: AxisName, Hidden: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<&HbmTensor<i32, Chips, m![Rows]>>
    for Embedding<Vocabulary, Hidden, Chips, HbmTensor<D, Chips, m![Vocabulary, Hidden]>>
{
    type Output = HbmTensor<D, Chips, m![Rows, Hidden]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<i32, Chips, m![Rows]>) -> Self::Output {
        todo!("NPU embedding lookup into contiguous rows")
    }
}
