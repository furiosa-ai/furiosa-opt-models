//! Input embeddings that add segment, position, condition or n-gram features to token embeddings.

use crate::Module;
use crate::functional::embedding;
use crate::functional::embedding::{Ids, Vectors};
use crate::functional::normalization::{Blocked, Spread};
use crate::modules::indexing::ByteOffset;
use crate::tensor::{Parameter, layout::Packets, live::Live, memory::Transfer, prelude::*};
use std::borrow::Borrow;
use std::marker::PhantomData;

/// Adds a separately embedded condition to the input embedding; its children read under their own
/// names.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct ConditionedEmbedding<Embedding, Condition, Add> {
    pub embedding: Embedding,
    pub condition: Condition,
    pub add: Add,
}

impl<I, J, X, Y, O, Embedding, Condition, Add> Module<&(I, J)>
    for ConditionedEmbedding<Embedding, Condition, Add>
where
    Embedding: for<'x> Module<&'x I, Output = X>,
    Condition: for<'x> Module<&'x J, Output = Y>,
    Add: for<'a, 'b> Module<(&'a X, &'b Y), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, condition): &(I, J)) -> O {
        let hidden = self.embedding.forward(&mut *device, input);
        let condition = self.condition.forward(&mut *device, condition);
        self.add.forward(device, (&hidden, &condition))
    }
}

impl<I, J, X, Y, O, Embedding, Condition, Add> Module<(I, J)>
    for ConditionedEmbedding<Embedding, Condition, Add>
where
    Embedding: Module<I, Output = X>,
    Condition: Module<J, Output = Y>,
    Add: for<'a, 'b> Module<(&'a X, &'b Y), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, context): (I, J)) -> Self::Output {
        let hidden = self.embedding.forward(&mut *device, input);
        let condition = self.condition.forward(&mut *device, context);
        self.add.forward(device, (&hidden, &condition))
    }
}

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
        let offset = Module::forward(&ByteOffset::<bf16, m![Hidden]>::default(), &mut *device, id);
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
