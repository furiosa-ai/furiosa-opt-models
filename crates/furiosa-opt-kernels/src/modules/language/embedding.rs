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
    P: M = m![1],
    Table = Parameter<m![Vocabulary, Hidden], P>,
> {
    pub weight: Table,
    pub features: PhantomData<(Vocabulary, Hidden, P)>,
}

impl<Vocabulary: AxisName, Hidden: AxisName, P: M, Table> Embedding<Vocabulary, Hidden, P, Table> {
    pub const fn new(weight: Table) -> Self {
        Self {
            weight,
            features: PhantomData,
        }
    }
}

/// Select the row of one token ID, at the byte offset of its row.
impl<Vocabulary: AxisName, Hidden: AxisName, P: M, Table> Module<&HbmTensor<i32, P, m![1]>>
    for Embedding<Vocabulary, Hidden, P, Table>
where
    Table: Borrow<HbmTensor<bf16, P, m![Vocabulary, Hidden]>>,
{
    type Output = HbmTensor<bf16, P, m![Hidden]>;

    fn forward(&self, device: &mut Device, id: &HbmTensor<i32, P, m![1]>) -> Self::Output {
        let stride = const { (Hidden::SIZE * bf16::BITS / 8) as i32 };
        let offset = mul(&mut *device, (id, stride));
        let offset = contramap::<HbmTensor<i32, P, m![Single]>, { Transport::Tdma }, (), _>(
            &mut *device,
            &offset,
        );
        embedding::embedding(device, (&offset, self.weight.borrow()))
    }
}

impl<'x, Vocabulary: AxisName, Hidden: AxisName, R: AxisName, Table, P: M + 'static>
    Module<&'x HbmTensor<i32, P, Packets<R>>> for Embedding<Vocabulary, Hidden, P, Table>
where
    Table: Borrow<HbmTensor<bf16, P, m![Vocabulary, Hidden]>>,
{
    type Output = Vectors<Hidden, R, P>;

    fn forward(&self, device: &mut Device, ids: &'x HbmTensor<i32, P, Packets<R>>) -> Self::Output {
        embedding::embedding(device, (ids, self.weight.borrow()))
    }
}

/// The rows of a launch's tokens in the decoder's feature mapping, with the launch's live rows.
impl<'x, Vocabulary: AxisName, Hidden: AxisName, R: AxisName, Table, P: M + 'static>
    Module<(&'x Ids<R, P>, Live<(), R>)> for Embedding<Vocabulary, Hidden, P, Table>
where
    Table: Borrow<HbmTensor<bf16, P, m![Vocabulary, Hidden]>>,
{
    type Output = Live<Spread<Hidden, R, P>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (ids, tiles): (&'x Ids<R, P>, Live<(), R>),
    ) -> Self::Output {
        let rows = tiles.with(Module::forward(&self, &mut *device, ids));
        rows.reorder(device)
    }
}

/// The features of a launch's live tokens, written in the rows given.
impl<Vocabulary: AxisName, Hidden: AxisName, Capacity: AxisName, Table, P: M + 'static>
    Module<(
        &Ids<Capacity, P>,
        Live<(), Capacity>,
        &mut HbmTensor<bf16, P, Blocked<Hidden, Capacity>>,
    )> for Embedding<Vocabulary, Hidden, P, Table>
where
    Table: Borrow<HbmTensor<bf16, P, m![Vocabulary, Hidden]>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        input: (
            &Ids<Capacity, P>,
            Live<(), Capacity>,
            &mut HbmTensor<bf16, P, Blocked<Hidden, Capacity>>,
        ),
    ) {
        embedding::embedding(device, (input, self.weight.borrow()))
    }
}

/// The rows of a table of either float type, one a token ID.
impl<D: Scalar, Vocabulary: AxisName, Hidden: AxisName, R: AxisName, P: M + 'static>
    Module<&HbmTensor<i32, P, m![R]>>
    for Embedding<Vocabulary, Hidden, P, HbmTensor<D, P, m![Vocabulary, Hidden]>>
{
    type Output = HbmTensor<D, P, m![R, Hidden]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<i32, P, m![R]>) -> Self::Output {
        todo!("NPU embedding lookup into contiguous rows")
    }
}
