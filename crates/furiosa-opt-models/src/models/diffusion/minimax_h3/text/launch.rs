//! Four-chip text embedding and streamed prefill layers.

use super::super::packing::DEFAULT_MAX_TEXT;
use super::{self as text, Head, Intermediate, KvHeads, QueryWidth};
use crate::load::Named;
use crate::modules::residual::{Residual, Sum};
use crate::ops::{
    collective::AllReduce,
    embedding::Ids,
    index::scatter::Store,
    linear::Linear,
    normalization::{PerRow, Spread},
    pointwise::{activation::Silu, multiply::Multiply},
};
use crate::tensor::{
    axis::Rows,
    cache::{Block, Blocks},
    form::Weight,
    live::Live,
    memory::Hbm,
    parallel::{Parallel, Parallelism},
    scalar::Value,
};
use crate::{Fork, Module, Op, Sequential, Then};
use furiosa_opt_std::prelude::*;

mod causal;
pub use causal::Causal;

type KeyPanel = crate::ops::attention::full::paged::chunks::Cache;

/// Prompt rows in one launch. Their axis is distinct from the attention keys.
#[derive(Clone, Debug)]
pub struct ChunkRows;

impl AxisName for ChunkRows {
    const NAME: Ident = Ident::new("ChunkRows");
    const SIZE: usize = KeyPanel::SIZE;
}
pub(crate) type Panels = Rows<{ DEFAULT_MAX_TEXT.div_ceil(ChunkRows::SIZE) }>;
pub(crate) type PanelBlocks = m![KeyPanel / Block];
pub(crate) type Table = m![Panels, { PanelBlocks }];
pub(crate) type WriteSlots = HbmTensor<i32, Chips, m![ChunkRows]>;
pub(crate) type Coordinates = HbmTensor<f32, Chips, m![ChunkRows, Head]>;

/// The replicated vocabulary IDs and number of live tokens in one prompt chunk.
#[derive(DeviceSend)]
pub struct Tokens {
    pub(crate) ids: Ids<ChunkRows, Chips>,
    pub(crate) count: Value<Chips>,
}

/// Checked device operands shared by all layers of a prompt chunk.
#[derive(DeviceSend)]
pub struct Chunk {
    pub(crate) tokens: Tokens,
    pub(crate) positions: Coordinates,
    pub(crate) slots: WriteSlots,
    pub(crate) history: Value<Chips>,
    pub(crate) table: HbmTensor<i32, Chips, Table>,
}

impl Chunk {
    pub fn tokens(&self) -> &Tokens {
        &self.tokens
    }
}

/// Gather a padded panel of embeddings. Padding uses a valid vocabulary ID.
#[derive(DeviceSend)]
pub struct Embed<'a, 'w: 'a>(pub &'a text::Embedding<P, &'w Hbm>);

impl Module<&Tokens, (), &mut ()> for Embed<'_, '_> {
    type Output = HiddenChunk;

    fn forward(&self, device: &mut Device, _: (), _: &mut (), tokens: &Tokens) -> HiddenChunk {
        let rows = Module::forward(self.0, device, (), &mut (), (&tokens.ids, Live::all()));
        Op::forward(&Store, device, &rows)
    }
}

pub type HiddenChunk = Features<text::Hidden>;
pub type Hidden = HbmTensor<bf16, Chips, m![{ Symbol<text::Hidden> }]>;
pub type Cache = Blocks<LocalKv, Head, bf16, Chips>;

type P = Parallel<4>;
type Chips = <P as Parallelism>::Chip;
type Local<W> = <P as Parallelism>::Local<W>;
type LocalKv = Local<KvHeads>;
type Features<W> = HbmTensor<bf16, Chips, m![ChunkRows, W]>;

/// One streamed set of weights applied to a chunk with causal history.
#[derive(DeviceSend)]
pub struct Layer<'a, 'w: 'a> {
    pub layer: &'a text::Layer<P, &'w Hbm>,
    pub positions: &'a text::position::Positions<&'w Hbm>,
    pub causal: &'a Causal,
}

impl Module<HiddenChunk, &Chunk, &mut Cache> for Layer<'_, '_> {
    type Output = HiddenChunk;

    fn forward(
        &self,
        device: &mut Device,
        chunk: &Chunk,
        cache: &mut Cache,
        input: HiddenChunk,
    ) -> HiddenChunk {
        let Sequential(
            Residual(Named(attention_norm), Named(attention), attention_add),
            Residual(Named(mlp_norm), Named(mlp), mlp_add),
        ) = self.layer;
        let hidden = PerRow(attention_norm).forward(device, (), &mut (), &input);
        let qkv = &attention.qkv.projection;
        let project = &qkv.projection;
        let query = linear(device, project.query.0.0.weight.tensor(), &hidden);
        let key = linear(device, project.key.0.0.weight.tensor(), &hidden);
        let value = linear(device, project.value.0.0.weight.tensor(), &hidden);
        let query = normalize_heads::<Local<QueryWidth>, Local<text::Queries>>(
            device,
            &qkv.query_norm.0.0,
            query,
        );
        let key = normalize_heads::<Local<text::KvWidth>, LocalKv>(device, &qkv.key_norm.0.0, key);
        let rotation = self
            .positions
            .forward(device, (), &mut (), &chunk.positions);
        let query = attention
            .qkv
            .positions
            .rotate_rows(device, &query, &rotation);
        let key = attention.qkv.positions.rotate_rows(device, &key, &rotation);
        // SAFETY: grouping contiguous projected channels into heads preserves token order.
        let (query, key, value) = unsafe { (query.reshape(), key.reshape(), value.reshape()) };
        let attended = self
            .causal
            .forward(device, chunk, cache, (&query, &key, &value));
        // SAFETY: the output projection reads the same query heads flattened into columns.
        let attended: Features<Local<QueryWidth>> = unsafe { attended.reshape() };
        let partial = linear(
            device,
            attention.output.0.operation.weight.tensor(),
            &attended,
        );
        let projected = Op::forward(&AllReduce::<P>::default(), device, partial);
        let residual = Op::forward(attention_add, device, (&input, &projected));

        let hidden = PerRow(mlp_norm).forward(device, (), &mut (), &residual);
        let Sum(Fork((Then(Named(gate), Silu), Named(up))), Then(Multiply, Named(down))) = mlp;
        let gate: Features<Local<Intermediate>> = linear(device, gate.weight.tensor(), &hidden);
        let up = linear(device, up.weight.tensor(), &hidden);
        let active = Op::forward(&Silu, device, &gate);
        let gated = Op::forward(&Multiply, device, (&active, &up));
        let partial = linear(device, down.operation.weight.tensor(), &gated);
        let output = Op::forward(&AllReduce::<P>::default(), device, partial);
        Op::forward(mlp_add, device, (&residual, &output))
    }
}

fn linear<I: AxisName, O: AxisName>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chips, m![O, I]>,
    input: &Features<I>,
) -> Features<O> {
    Op::forward(&Linear::new(Weight::new(weight)), device, input)
}

fn normalize_heads<W: AxisName, N: AxisName>(
    device: &mut Device,
    norm: &text::Norm<Head, P, &Hbm>,
    input: Features<W>,
) -> Features<W> {
    const { assert!(W::SIZE == Head::SIZE * N::SIZE) };
    type Heads<N> = HbmTensor<bf16, Chips, m![ChunkRows, N, Head]>;
    // SAFETY: each token's projected columns are in head order.
    let heads: Heads<N> = unsafe { input.reshape() };
    let mut output = Heads::<N>::new();
    for at in 0..N::SIZE {
        let rows: Spread<Head, ChunkRows, Chips> = heads
            .view()
            .tile::<m![N], 1, m![ChunkRows, N = 1 # N, Head]>(at)
            .to_dm(&mut device.tdma);
        let normalized = Op::forward(norm, device, &rows);
        normalized.view().to_hbm_view(
            &mut device.tdma,
            output
                .view_mut()
                .tile::<m![N], 1, m![ChunkRows, N = 1 #{!} N, Head]>(at),
        );
    }
    // SAFETY: restore the original organization of normalized head rows.
    unsafe { output.reshape() }
}
