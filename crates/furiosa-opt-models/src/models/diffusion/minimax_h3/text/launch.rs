//! Four-chip text embedding and layer stages with caller-owned request data.

use super::super::packing::DEFAULT_MAX_TEXT;
use super::{self as text, Head, KvHeads};
use crate::ops::{attention::gqa, embedding::Ids, index::scatter::Store};
use crate::tensor::{
    axis::{Rows, Single},
    cache::Blocks,
    live::Live,
    memory::Hbm,
    parallel::{Parallel, Parallelism},
    scalar::Value,
};
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;

/// A prompt chunk with a checked number of live token IDs.
#[derive(DeviceSend)]
pub struct Tokens {
    pub(crate) ids: Ids<ChunkRows, Chips>,
    pub(crate) count: Value<Chips>,
}

/// Gather the chunk's embeddings and store its live rows in prompt order.
#[derive(DeviceSend)]
pub struct Embed<'a, 'w: 'a>(pub &'a text::Embedding<P, &'w Hbm>);

impl Module<&Tokens, (), &mut ()> for Embed<'_, '_> {
    type Output = HiddenChunk;

    fn forward(&self, device: &mut Device, _: (), _: &mut (), tokens: &Tokens) -> HiddenChunk {
        let live = Live::read(&tokens.count);
        let vectors = Module::forward(self.0, device, (), &mut (), (&tokens.ids, live));
        Op::forward(&Store, device, &vectors)
    }
}

/// Rows in one embedding chunk, sized to match the decoder's prefill key panel.
pub type ChunkRows = crate::ops::attention::full::paged::chunks::Cache;

/// Contiguous hidden rows replicated across the four chips.
pub type HiddenChunk = HbmTensor<bf16, Chips, m![ChunkRows, { Symbol<text::Hidden> }]>;

/// One layer borrows its weights and the shared rotary position constants.
#[derive(DeviceSend)]
pub struct Layer<'a, 'w: 'a> {
    /// The partitioned pre-norm layer weights.
    pub layer: &'a text::Layer<P, &'w Hbm>,
    /// The full-head rotary position calculation shared by every layer.
    pub positions: &'a text::position::Positions<&'w Hbm>,
}

impl Module<Hidden, &Row, &mut Cache> for Layer<'_, '_> {
    type Output = Hidden;

    fn forward(&self, device: &mut Device, row: &Row, cache: &mut Cache, input: Hidden) -> Hidden {
        let rotation = self.positions.forward(device, (), &mut (), &row.position);
        let mut state = (
            (
                ((((), ()), ((), ()), ((), ())), (), ()),
                (cache, &row.slot, &row.history),
                (),
            ),
            ((((), ()), ()), ((), ())),
        );
        self.layer
            .forward(device, (&rotation, &()), &mut state, input)
    }
}

/// A row's metadata aliases the prompt's one allocation. Every table entry, including rounded
/// overfetch, addresses allocated cache storage; the causal bias hides unfilled token rows.
/// Constructed only by the text request's checked preparation and upload.
#[derive(DeviceSend)]
pub struct Row {
    /// The row's replicated full-head position coordinates.
    pub(crate) position: HbmTensor<f32, Chips, m![Single, Head]>,
    /// The row's write address in the layer's KV cache.
    pub(crate) slot: HbmTensor<i32, Chips, m![1]>,
    /// The allocated cache blocks and causal visibility for this row.
    pub(crate) history: gqa::Read<Windows, Chips>,
}

/// Paged BF16 KV storage partitioned over the four served chips.
pub type Cache = Blocks<LocalKv, Head, bf16, Chips>;

/// One BF16 hidden row replicated over the four served chips.
pub type Hidden = HbmTensor<bf16, Chips, m![{ Symbol<text::Hidden> }]>;

/// Causal attention windows covering the served maximum text capacity.
pub type Windows = Rows<{ DEFAULT_MAX_TEXT.div_ceil(gqa::Cache::SIZE) }>;

type P = Parallel<4>;
type Chips = <P as Parallelism>::Chip;
type LocalKv = <P as Parallelism>::Local<KvHeads>;
