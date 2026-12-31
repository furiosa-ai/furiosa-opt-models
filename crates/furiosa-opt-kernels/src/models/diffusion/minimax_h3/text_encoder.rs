//! H3's text-only Qwen3-VL encoder, read after layer 50 and before the final norm.
//!
//! The language subtree loads relative to `text_encoder.model.language_model`.
//! The pipeline accounts for the unused vision tower, later layers, final norm and head.
//! Every chip holds the embedding, norms and residual rows; projections partition attention
//! heads and MLP features, and row-parallel outputs sum those parts. Independent layer owners
//! support the pipeline's shared weight residency without changing the numerical composition.
//! Callers supply the prompt's rotary table and diagonal causal mask separately from the weight tree.
//!
//! A launch reads a prompt's rows, checked on the host before their upload, for the embedding or one
//! layer.

use super::transformer::{Chips, DEFAULT_MAX_TEXT};
use crate::functional::activation::swiglu;
use crate::functional::attention::full::paged::chunks::Cache as Panel;
use crate::functional::attention::geometry;
use crate::functional::attention::gqa::causal;
use crate::functional::attention::gqa::causal::{CausalShards, KvRows, QueryRows};
use crate::functional::collective::Part;
use crate::functional::embedding::Ids;
use crate::functional::linear::linear;
use crate::functional::linear::panels::{Count, FeaturePanels};
use crate::functional::linear::rows::panels::PromptRows;
use crate::functional::linear::sharded::Sharded;
use crate::functional::normalization::Chunk as NormChunk;
use crate::functional::rotary::Rotation;
use crate::models::decoder;
pub use crate::models::decoder::{Head, KvHeads};
use crate::modules::activation::Silu;
use crate::modules::collective::AllReduce;
use crate::modules::elementwise::Add;
use crate::modules::identity::Identity;
use crate::modules::indexing::Store;
use crate::modules::language::Backbone;
use crate::modules::linear::Linear;
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::Rotary;
use crate::modules::shape::Reshape;
use crate::modules::{attention, language, linear, transformer};
use crate::tensor::layout::Packet;
use crate::tensor::live::Live;
use crate::tensor::memory::{Dram, Memory, Transfer};
use crate::tensor::prelude::*;
use crate::tensor::scalar::{F32, Index};
use crate::tensor::{Buffer, Parameter, hbm};
use crate::{Error, Module};
use std::borrow::Borrow;
use std::fmt;
use std::marker::PhantomData;

/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/encoder.py>
/// The upstream encoder contract reads the first 50 language layers, before final normalization.
/// The encoder's language body, without final normalization or a vocabulary readout.
/// Arrays retain independently loadable layers; `N` also permits a one-layer launch.
pub type Body<X = Dram, const N: usize = LAYERS> = Backbone<Embedding<X>, [Layer<X>; N]>;

/// The complete token table, replicated on the four chips.
pub type Embedding<X = Dram> = language::Embedding<
    Vocabulary,
    Hidden,
    Chips,
    Parameter<
        m![Vocabulary, Hidden],
        Chips,
        <X as Memory>::Tensor<bf16, Chips, m![Vocabulary, Hidden]>,
    >,
>;

/// One pre-norm Qwen3 encoder layer over a full prompt.
pub type Layer<X = Dram> = transformer::PreNorm<Attention<X>, Mlp<X>, Norm<Hidden, X>, Add>;

/// Separate Q/K/V projections, per-head Q/K gains, rotary positions, and causal self-attention.
pub type Attention<X = Dram> = attention::Attention<
    attention::Positioned<
        DeferredQkv<
            attention::NormalizedQkv<
                attention::Projection<
                    BlockedHeads<QueryWidth, Queries, X>,
                    Heads<KvWidth, KvHeads, X>,
                    Heads<KvWidth, KvHeads, X>,
                >,
                Norm<Head, X>,
                Norm<Head, X>,
            >,
        >,
        Rotary<Head, Head, bf16, Chips>,
    >,
    Identity,
    Causal<Chips, ChunkRows, Local<KvHeads>, Groups, Head, SCALE>,
    Summed<Projection<Local<QueryWidth>, Hidden, QueryWidth, Hidden, X>>,
    "out_proj",
>;

/// The checkpoint's separate gate/up matrices, BF16 SiLU/product, then a summed down projection.
pub type Mlp<X = Dram> = decoder::FeedForward<
    Projection<Hidden, Local<Intermediate>, Hidden, Intermediate, X>,
    Silu,
    Summed<Projection<Local<Intermediate>, Hidden, Intermediate, Hidden, X>>,
>;

/// A chip's `In` inputs projected to its `Out` outputs, their weight stored over the whole axes.
type Projection<In, Out, WholeIn, WholeOut, X> =
    linear::Linear<Sharded<In, Out, WholeIn, WholeOut, Chips, X>, ()>;

type Local<W> = Part<W, 4>;
type Norm<W, X> = RmsNorm<
    W,
    F32<EPSILON>,
    Chips,
    Parameter<m![W], Chips, <X as Memory>::Tensor<bf16, Chips, m![W]>>,
>;
/// Bridges borrowed attention inputs to owned Q/K normalization on panel-resident heads.
#[derive(Debug, DeviceSend, Transfer)]
pub struct DeferredQkv<Qkv>(pub Qkv);

impl<X, O, Qkv> Module<&X> for DeferredQkv<Qkv>
where
    Qkv: for<'x> Module<(&'x X,), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, hidden: &X) -> O {
        self.0.forward(device, (hidden,))
    }
}

/// The chips' partial products of a projection of their inputs, summed on every chip.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Summed<L>(pub L);

impl<I, O, Y, L> Module<I> for Summed<L>
where
    L: Module<I, Output = O>,
    AllReduce<4>: Module<O, Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, input: I) -> Y {
        let partial = self.0.forward(&mut *device, input);
        AllReduce::<4>.forward(device, partial)
    }
}

/// Projects blocked hidden rows and reshapes the local width into attention heads.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct BlockedHeadProjection<Projection, View> {
    pub projection: Projection,
    #[transfer(skip)]
    pub reshape: Reshape<View>,
}

impl<Projection: fmt::Debug, View> fmt::Debug for BlockedHeadProjection<Projection, View> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockedHeadProjection")
            .field("projection", &self.projection)
            .finish()
    }
}

impl<I, Y, O, Projection, View> Module<I> for BlockedHeadProjection<Projection, View>
where
    Projection: Module<I, Output = Y>,
    Reshape<View>: Module<Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let projected = self.projection.forward(&mut *device, input);
        self.reshape.forward(device, projected)
    }
}

type BlockedHeads<Width, Count, X> = BlockedHeadProjection<
    Blocked<Projection<Hidden, Local<Width>, Hidden, Width, X>, NormChunk<Head>>,
    decoder::HeadView<Local<Count>, Head>,
>;
type Heads<Width, Count, X> = decoder::ProjectedHeads<
    Projection<Hidden, Local<Width>, Hidden, Width, X>,
    decoder::HeadView<Local<Count>, Head>,
>;

pub type Hidden = geometry::Hidden<5120>;
pub type Intermediate = swiglu::Intermediate<25600>;
pub type Groups = geometry::QueryGroups<8>;
pub type QueryWidth = geometry::QueryWidth<8192>;
pub type KvWidth = geometry::KvWidth<{ KvHeads::SIZE * Head::SIZE }>;

axes![Queries = 64, Vocabulary = 151936];
pub const LAYERS: usize = 50;
/// `rms_norm_eps` 1e-6, as the bits of the FP32 nearest to it.
const EPSILON: usize = 1e-6_f32.to_bits() as usize;
const SCALE: usize = geometry::scale(Head::SIZE);

// # Attention over prompt panels

/// Scaled dot-product attention for post-normalization, post-rotary Q/K and projected V.
/// Each panel uses `attend_precise` with FP32 logits, softmax statistics, and partial sums.
#[derive(DeviceSend, Transfer)]
pub struct Causal<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
>(pub PhantomData<fn() -> (Placement, Query, LocalKv, Groups, Head)>);

impl<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> Clone for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> Copy for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
}

impl<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> Default for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// All operands must share the same prefix block count; `query` supplies it.
impl<
    'a,
    'm,
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
>
    Module<(
        &'a Live<QueryRows<Placement, Query, LocalKv, Groups, Head>, Query, Panel>,
        &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
        &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
        &'m causal::DiagonalMask<Placement, Query>,
    )> for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    type Output = Live<QueryRows<Placement, Query, LocalKv, Groups, Head>, Query, Panel>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, mask): (
            &'a Live<QueryRows<Placement, Query, LocalKv, Groups, Head>, Query, Panel>,
            &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
            &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
            &'m causal::DiagonalMask<Placement, Query>,
        ),
    ) -> Self::Output {
        query.with(
            CausalShards::<Placement, Query, LocalKv, Groups, Head, SCALE>::attend(
                device,
                query.value().view(),
                key.value(),
                value.value(),
                mask,
                &query.with(()),
            ),
        )
    }
}

/// All operands must share the same prefix block count; `query` supplies it.
impl<
    'a,
    'm,
    Placement: M,
    Query: AxisName,
    QHeads: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
>
    Module<(
        &'a Live<HbmTensor<bf16, Placement, m![Query, QHeads, Head]>, Query, Panel>,
        &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
        &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
        &'m causal::DiagonalMask<Placement, Query>,
    )> for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    type Output = Live<HbmTensor<bf16, Placement, m![Query, QHeads, Head]>, Query, Panel>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, mask): (
            &'a Live<HbmTensor<bf16, Placement, m![Query, QHeads, Head]>, Query, Panel>,
            &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
            &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
            &'m causal::DiagonalMask<Placement, Query>,
        ),
    ) -> Self::Output {
        const { assert!(QHeads::SIZE == LocalKv::SIZE * Groups::SIZE) };
        let grouped = query
            .value()
            .view()
            .relabel::<Placement, m![Query, LocalKv, Groups, Head]>();
        let attended = CausalShards::<Placement, Query, LocalKv, Groups, Head, SCALE>::attend(
            device,
            grouped,
            key.value(),
            value.value(),
            mask,
            &query.with(()),
        );
        query.with(attended.relabel())
    }
}

// # Projections by a chip's part of a weight

#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Blocked<L, Block> {
    pub operation: L,
    pub block: PhantomData<fn() -> Block>,
}

impl<I, O, WholeI, WholeO, H, R, T, C, X> Module<&Live<FeaturePanels<I, H, R, T, C>, R, T>>
    for Linear<Sharded<I, O, WholeI, WholeO, C, X>, ()>
where
    I: AxisName,
    O: AxisName,
    WholeI: AxisName,
    WholeO: AxisName,
    H: AxisName,
    R: AxisName,
    T: AxisName,
    C: M + 'static,
    X: Memory,
    X::Tensor<bf16, C, m![O, I]>: Borrow<HbmTensor<bf16, C, m![O, I]>>,
{
    type Output = Live<PromptRows<R, O, C>, R, T>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Live<FeaturePanels<I, H, R, T, C>, R, T>,
    ) -> Self::Output {
        linear(device, (input, self.weight.tensor(), &()))
    }
}

impl<I, O, WholeI, WholeO, Heads, Head, R, T, C, X>
    Module<&Live<HbmTensor<bf16, C, m![R, Heads, Head]>, R, T>>
    for Linear<Sharded<I, O, WholeI, WholeO, C, X>, ()>
where
    I: AxisName,
    O: AxisName,
    WholeI: AxisName,
    WholeO: AxisName,
    Heads: AxisName,
    Head: AxisName,
    R: AxisName,
    T: AxisName,
    C: M + 'static,
    X: Memory,
    X::Tensor<bf16, C, m![O, I]>: Borrow<HbmTensor<bf16, C, m![O, I]>>,
{
    type Output = Live<PromptRows<R, O, C>, R, T>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Live<HbmTensor<bf16, C, m![R, Heads, Head]>, R, T>,
    ) -> Self::Output {
        linear(device, (input, self.weight.tensor(), &()))
    }
}

impl<I, O, WholeI, WholeO, H, OutBlock, R, T, C, X>
    Module<&Live<FeaturePanels<I, H, R, T, C>, R, T>>
    for Blocked<Linear<Sharded<I, O, WholeI, WholeO, C, X>, ()>, OutBlock>
where
    I: AxisName,
    O: AxisName,
    WholeI: AxisName,
    WholeO: AxisName,
    H: AxisName,
    OutBlock: AxisName,
    R: AxisName,
    T: AxisName,
    C: M + 'static,
    X: Memory,
    X::Tensor<bf16, C, m![O, I]>: Borrow<HbmTensor<bf16, C, m![O, I]>>,
{
    type Output = Live<FeaturePanels<O, OutBlock, R, T, C>, R, T>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Live<FeaturePanels<I, H, R, T, C>, R, T>,
    ) -> Self::Output {
        let mut output = FeaturePanels::new();
        let weight = self.operation.weight.tensor();
        linear(device, (input, weight, &(), &mut output));
        input.with(output)
    }
}

// # A prompt's launches

/// Prompt capacity of one launch, independent of the SRAM key panel.
#[derive(Clone, Debug)]
pub struct ChunkRows;

impl AxisName for ChunkRows {
    const NAME: Ident = Ident::new("ChunkRows");
    const SIZE: usize = DEFAULT_MAX_TEXT;
}

impl ChunkRows {
    /// Build the static `[low, high]` rotary coefficient tables of every row.
    pub fn rotation(theta: f32) -> [HostRotation; 2] {
        let (mut low, mut high) = (
            Vec::with_capacity(ChunkRows::SIZE * Head::SIZE),
            Vec::with_capacity(ChunkRows::SIZE * Head::SIZE),
        );
        for row in 0..ChunkRows::SIZE {
            let (l, h) = Rotation::<Head>::coefficients(row, theta);
            low.extend(l);
            high.extend(h);
        }
        [HostTensor::from_vec(low), HostTensor::from_vec(high)]
    }
}

/// The replicated vocabulary IDs and checked panel count shared by the prompt launches. The
/// count's chips broadcast, so every chip runs the same panels and their exchanges pair.
#[derive(Debug, DeviceSend)]
pub struct Tokens {
    pub(crate) ids: Ids<ChunkRows, Chips>,
    pub(crate) blocks: Index<m![4]>,
}

pub type HiddenChunk = Features<Hidden>;
pub type RotationTable = (Features<Head>, Features<Head>);
pub type HostRotation = HostTensor<bf16, m![ChunkRows, Head]>;
pub type DiagonalMask = causal::DiagonalMask<Chips, ChunkRows>;

/// Gathers the prompt's padded embedding panels; padding uses a valid vocabulary ID.
impl Module<&Tokens> for Embedding<&Dram> {
    type Output = HiddenChunk;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    #[inline]
    fn forward(&self, device: &mut Device, tokens: &Tokens) -> HiddenChunk {
        let work = Work::read_blocks(&tokens.blocks).interval();
        let mut output = hbm();
        for panel in 0..work.count::<KeyPanel>() {
            // SAFETY: token packets hold consecutive IDs, and the panel is packet aligned.
            let ids: Ids<KeyPanel, Chips> = unsafe {
                tokens
                    .ids
                    .view()
                    .reshape::<Chips, m![PanelCount, KeyPanel]>()
                    .tile::<Panels, 1, PanelRow>(panel)
                    .alias()
            };
            let rows = self.forward(device, (&ids, Live::all()));
            let stored = Store.forward(device, &rows);
            Count::write(device, &mut output, panel, &stored);
        }
        output
    }
}

/// Applies one streamed layer to all prompt rows.
impl Module<(HiddenChunk, &Tokens, (&RotationTable, &DiagonalMask))> for Layer<&Dram> {
    type Output = HiddenChunk;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, tokens, (rotation, mask)): (HiddenChunk, &Tokens, (&RotationTable, &DiagonalMask)),
    ) -> HiddenChunk {
        let context = attention::Context {
            positions: rotation,
            write: (),
            read: mask,
        };
        let work = Work::read_blocks(&tokens.blocks);
        self.forward(device, (work.with(input), &context))
            .into_value()
    }
}

type KeyPanel = crate::functional::attention::full::paged::chunks::Cache;

type PanelCount = Count<ChunkRows, KeyPanel>;
type Panels = m![PanelCount];
type PanelRow = m![PanelCount = 1 # PanelCount, KeyPanel];
type Work = Live<(), ChunkRows, KeyPanel>;
type Features<W> = HbmTensor<bf16, Chips, m![ChunkRows, W]>;

pub struct Prepared {
    image: Vec<u8>,
    rows: usize,
}

impl fmt::Debug for Prepared {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Prepared")
            .field("rows", &self.rows)
            .finish_non_exhaustive()
    }
}

const WORD: usize = size_of::<i32>();
const IDS: usize = Packet::<i32>::SIZE * WORD;
const BYTES: usize = IDS + ChunkRows::SIZE * WORD;

impl Prepared {
    /// The fixed allocation for prompt metadata, including padding for a full panel.
    pub const IMAGE_BYTES: usize = BYTES;

    pub fn new(tokens: &[i32], capacity: usize) -> Result<Self, Error> {
        let rows = tokens.len();
        if !(1..=DEFAULT_MAX_TEXT).contains(&capacity)
            || !(1..=capacity).contains(&rows)
            || tokens
                .iter()
                .any(|&id| !(0..Vocabulary::SIZE as i32).contains(&id))
        {
            return Err(Error::invalid(
                "H3 text requires nonempty in-vocabulary tokens within its configured capacity (at most 2048)",
            ));
        }
        let mut image = vec![0; Self::IMAGE_BYTES];
        let blocks = rows.div_ceil(KeyPanel::SIZE) as i32;
        image[..WORD].copy_from_slice(&blocks.to_le_bytes());
        for (row, &id) in tokens.iter().enumerate() {
            image[IDS + row * WORD..IDS + (row + 1) * WORD].copy_from_slice(&id.to_le_bytes());
        }
        Ok(Self { image, rows })
    }

    /// Host image to replicate on the selected chips.
    pub fn image(&self) -> &[u8] {
        &self.image
    }

    /// Bind the launch operands after uploading this prompt's image.
    pub fn bind(self, storage: &Buffer) -> Result<(usize, Tokens), Error> {
        let tokens = Tokens {
            blocks: HbmTensor::try_from(storage.alias(0..WORD)?)?,
            ids: HbmTensor::try_from(storage.alias(IDS..Self::IMAGE_BYTES)?)?,
        };
        Ok((self.rows, tokens))
    }
}

/// Build the common additive mask for the diagonal key panel.
pub fn diagonal_mask<Query: AxisName>() -> HostTensor<f32, causal::Mask<Query>> {
    const {
        assert!(Query::SIZE > 0 && Query::SIZE.is_multiple_of(causal::Panel::SIZE));
        assert!(causal::Panel::SIZE.is_multiple_of(causal::Tile::SIZE));
    }
    let bias = (0..causal::Panel::SIZE * causal::Panel::SIZE).map(|at| {
        if at % causal::Panel::SIZE <= at / causal::Panel::SIZE {
            0.0
        } else {
            f32::NEG_INFINITY
        }
    });
    HostTensor::from_vec(bias)
}

#[cfg(test)]
mod tests {
    use super::Hidden as Width;
    use super::*;
    use crate::tensor::Parameter;
    use furiosa_opt_std::prelude::HbmBuffer;
    use furiosa_opt_std::prelude::HostBufferSlice;
    use furiosa_opt_std::runtime::launch;

    #[test]
    fn encodes_panel_count_and_preserves_token_order() {
        for (rows, panels) in [(1, 1), (128, 1), (129, 2), (DEFAULT_MAX_TEXT, 16)] {
            let tokens: Vec<i32> = (1..=rows as i32).collect();
            let prompt = Prepared::new(&tokens, DEFAULT_MAX_TEXT).unwrap();
            let word = |offset| {
                i32::from_le_bytes(prompt.image()[offset..offset + WORD].try_into().unwrap())
            };

            assert_eq!(word(0), panels);
            for (row, expected) in tokens
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0, DEFAULT_MAX_TEXT - rows))
                .enumerate()
            {
                assert_eq!(word(IDS + row * WORD), expected);
            }
        }
    }

    #[test]
    fn validates_formatted_tokens_before_device_allocation() {
        for tokens in [
            vec![0],
            vec![(Vocabulary::SIZE - 1) as i32; DEFAULT_MAX_TEXT],
        ] {
            assert!(Prepared::new(&tokens, DEFAULT_MAX_TEXT).is_ok());
        }
        for (tokens, capacity) in [
            (vec![], DEFAULT_MAX_TEXT),
            (vec![-1], DEFAULT_MAX_TEXT),
            (vec![Vocabulary::SIZE as i32], DEFAULT_MAX_TEXT),
            (vec![0; DEFAULT_MAX_TEXT + 1], DEFAULT_MAX_TEXT),
            (vec![0, 1], 1),
            (vec![0], 0),
            (vec![0], DEFAULT_MAX_TEXT + 1),
        ] {
            let error = Prepared::new(&tokens, capacity).expect_err("invalid text accepted");
            assert!(matches!(error, Error::Invalid(_)));
        }
    }

    #[device(chip = 4)]
    fn embed_prompt(device: &mut Device, table: &Embedding<&Dram>, prompt: &Tokens) -> HiddenChunk {
        table.forward(device, prompt)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn embeds_a_prompt_across_panels_and_uses_token_zero_for_padding() {
        const TABLE_ROWS: usize = 7;
        const ROW_BYTES: usize = Width::SIZE * size_of::<bf16>();
        let mut device = crate::tests::open(embed_prompt.topology());

        let element = |id: usize, feature: usize| {
            bf16::from_f32((id * 23 + (feature * 7 + feature / 29) % 109) as f32 / 32.0)
        };
        // Only these seven rows are addressed. Allocate the production HBM table without
        // materializing the rest of its vocabulary on the host.
        let mut table = HbmBuffer::alloc(&device, Vocabulary::SIZE * ROW_BYTES).unwrap();
        let bytes: Vec<_> = (0..TABLE_ROWS * Width::SIZE)
            .flat_map(|at| {
                element(at / Width::SIZE, at % Width::SIZE)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        let bytes = bytes.repeat(Chips::SIZE);
        device
            .pdma
            .to_hbm([(
                HostBufferSlice::from(&bytes[..]),
                table.slice_mut(.., ..TABLE_ROWS * ROW_BYTES).unwrap(),
            )])
            .await
            .unwrap();

        let table = table.alias(..).unwrap().try_into().unwrap();
        let embedding = Embedding::<&Dram>::new(Parameter::new(&table));
        for count in [1, KeyPanel::SIZE, KeyPanel::SIZE + 1, ChunkRows::SIZE] {
            let ids: Vec<i32> = (0..count)
                .map(|row| ((row * 3 + 1) % (TABLE_ROWS - 1) + 1) as i32)
                .collect();
            let prepared = Prepared::new(&ids, DEFAULT_MAX_TEXT).unwrap();
            let mut request = HbmBuffer::alloc(&device, Prepared::IMAGE_BYTES).unwrap();
            let image = prepared.image().repeat(Chips::SIZE);
            device
                .pdma
                .to_hbm([(
                    HostBufferSlice::from(&image[..]),
                    request.slice_mut(.., ..).unwrap(),
                )])
                .await
                .unwrap();
            let (_, prompt) = prepared.bind(&request).unwrap();

            let result = launch(embed_prompt, (&mut device, &embedding, &prompt))
                .await
                .unwrap();
            let padded_rows = count.div_ceil(KeyPanel::SIZE) * KeyPanel::SIZE;
            let actual = result
                .to_host::<m![{ Chips }, ChunkRows, Width]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let stride = ChunkRows::SIZE * Width::SIZE;
            for (chip, slice) in actual.chunks_exact(stride).enumerate() {
                let checked = [0, count - 1, padded_rows - 1];
                for &row in &checked {
                    let id = ids.get(row).copied().unwrap_or(0) as usize;
                    for feature in 0..Width::SIZE {
                        let got = slice[row * Width::SIZE + feature];
                        assert_eq!(
                            got.to_bits(),
                            element(id, feature).to_bits(),
                            "count {count}, chip {chip}, row {row}, feature {feature}"
                        );
                    }
                }
            }
        }
    }
}
