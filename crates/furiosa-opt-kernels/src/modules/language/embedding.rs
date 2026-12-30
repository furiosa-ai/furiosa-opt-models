//! Input embeddings that add segment, position, condition or n-gram features to token embeddings.

use crate::Module;
use crate::functional::activation::elementwise::add::Add;
use crate::functional::attention::table::{ByteOffset, Offset};
use crate::functional::embedding;
use crate::functional::embedding::gather::Gather;
use crate::functional::embedding::{Ids, Launch, Vectors, reorder};
use crate::functional::normalization::Spread;
use crate::primitives::hardware::layout::Packets;
use crate::tensor::Parameter;
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;
use std::marker::PhantomData;

/// Sums token, segment and position embeddings in a shared hidden space, then normalizes.
#[derive(DeviceSend)]
pub struct Embeddings<Token, Position, Segment, Add, Norm> {
    pub token: Token,
    pub position: Position,
    pub segment: Segment,
    pub add: Add,
    pub norm: Norm,
}

impl<I, J, K, X, O, Token, Position, Segment, Add, Norm> Module<(I, J, K)>
    for Embeddings<Token, Position, Segment, Add, Norm>
where
    Token: Module<I, Output = X>,
    Position: Module<J, Output = X>,
    Segment: Module<K, Output = X>,
    Add: for<'a, 'b> Module<(&'a X, &'b X), Output = X>,
    Norm: for<'x> Module<&'x X, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (tokens, positions, segments): (I, J, K)) -> O {
        let tokens = self.token.forward(&mut *device, tokens);
        let positions = self.position.forward(&mut *device, positions);
        let segments = self.segment.forward(&mut *device, segments);
        let hidden = self.add.forward(&mut *device, (&tokens, &segments));
        let hidden = self.add.forward(&mut *device, (&hidden, &positions));
        self.norm.forward(device, &hidden)
    }
}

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

/// Look up token features by a row byte offset or by token IDs.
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

/// Embedding parameters whose row and column counts come from the checkpoint.
#[derive(DeviceSend)]
pub struct Lookup<Weight> {
    pub weight: Weight,
}

impl<Weight> Lookup<Weight> {
    pub fn new(weight: Weight) -> Self {
        Self { weight }
    }
}

/// A factorized position embedding: a table row for each position along each of two coordinates,
/// stored as one tensor under the embedding's own name.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Factorized<Table> {
    pub table: Table,
}

impl<Vocabulary: AxisName, Hidden: AxisName, Chips: M, Table> Module<&Offset<Chips>>
    for Embedding<Vocabulary, Hidden, Chips, Table>
where
    Table: Borrow<HbmTensor<bf16, Chips, m![Vocabulary, Hidden]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Hidden]>;

    fn forward(&self, device: &mut Device, offset: &Offset<Chips>) -> Self::Output {
        embedding::gather_at(device, offset, self.weight.borrow())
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
        Module::forward(self, device, &offset)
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
        embedding::gather_ids(device, ids, self.weight.borrow())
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
        reorder(device, rows)
    }
}

impl<Vocabulary: AxisName, Hidden: AxisName, Capacity: AxisName, Table, Chips: M + 'static>
    Module<Launch<'_, Hidden, Capacity, Chips>> for Embedding<Vocabulary, Hidden, Chips, Table>
where
    Table: Borrow<HbmTensor<bf16, Chips, m![Vocabulary, Hidden]>>,
{
    type Output = ();

    fn forward(&self, device: &mut Device, input: Launch<'_, Hidden, Capacity, Chips>) {
        embedding::gather_launch(device, input, self.weight.borrow())
    }
}

impl<D: Scalar, Vocabulary: AxisName, Width: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<&HbmTensor<i32, Chips, m![Rows]>>
    for Lookup<HbmTensor<D, Chips, m![Vocabulary, Width]>>
{
    type Output = HbmTensor<D, Chips, m![Rows, Width]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<i32, Chips, m![Rows]>) -> Self::Output {
        todo!("NPU embedding lookup into contiguous rows")
    }
}

/// Each item's position row: the sum of its coordinates' table rows, read at the rows' byte
/// offsets, in FP32 and rounded once.
impl<
    'x,
    't,
    P: M,
    W: AxisName,
    R: AxisName,
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    Chips: M + 'static,
>
    Module<(
        &'x HbmTensor<i32, Chips, m![R]>,
        &'x HbmTensor<i32, Chips, m![R]>,
    )> for Factorized<&'t HbmTensor<D, Chips, m![{ P }, W]>>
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
