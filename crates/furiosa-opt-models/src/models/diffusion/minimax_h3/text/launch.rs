//! Four-chip text embedding and a full live prompt per streamed layer.

use super::super::packing::DEFAULT_MAX_TEXT;
use super::{self as text, Head, Hidden as Width, Intermediate, KvHeads, QueryWidth};
use crate::load::Named;
use crate::modules::residual::{Residual, Sum};
use crate::ops::{
    embedding::Ids,
    index::scatter::Store,
    normalization::Spread,
    pointwise::{activation::Silu, multiply::Multiply},
    rotary::{NormalizedHeads, Rotation},
};
use crate::tensor::{
    axis::Rows,
    live::{BlockPrefix, Live},
    memory::Hbm,
    parallel::{Parallel, Parallelism},
    scalar::Value,
};
use crate::{Fork, Module, Op, Sequential, Then};
use furiosa_opt_std::prelude::*;

mod causal;
mod packed_reduce;
mod projection;

pub use causal::Causal;
use projection::{linear, swiglu};

pub(super) type KeyPanel = crate::ops::attention::full::paged::chunks::Cache;

/// Prompt capacity of one launch, independent of the SRAM key panel.
#[derive(Clone, Debug)]
pub struct ChunkRows;

impl AxisName for ChunkRows {
    const NAME: Ident = Ident::new("ChunkRows");
    const SIZE: usize = DEFAULT_MAX_TEXT;
}
type PanelCount = Rows<{ ChunkRows::SIZE / KeyPanel::SIZE }>;
type Panels = m![PanelCount];
type PanelRow = m![PanelCount = 1 # PanelCount, KeyPanel];
type PanelRowMut = m![PanelCount = 1 #{!} PanelCount, KeyPanel];
type Work = BlockPrefix<(), ChunkRows, KeyPanel>;
pub type Coordinates = HbmTensor<f32, Chips, m![ChunkRows, Head]>;
pub type RotationTable = (Features<Head>, Features<Head>);

/// The replicated vocabulary IDs and live token count of the prompt.
#[derive(DeviceSend)]
pub struct Tokens {
    pub(crate) ids: Ids<ChunkRows, Chips>,
    pub(crate) blocks: Value<Chips>,
}

/// Checked device operands shared by all layers of a prompt.
#[derive(DeviceSend)]
pub struct Chunk {
    pub(crate) tokens: Tokens,
}

impl Chunk {
    pub fn tokens(&self) -> &Tokens {
        &self.tokens
    }
}

/// Gather the prompt's padded embedding panels. Padding uses a valid vocabulary ID.
#[derive(DeviceSend)]
pub struct Embed<'a, 'w: 'a>(pub &'a text::Embedding<P, &'w Hbm>);

impl Module<&Tokens, (), &mut ()> for Embed<'_, '_> {
    type Output = HiddenChunk;

    fn forward(&self, device: &mut Device, _: (), _: &mut (), tokens: &Tokens) -> HiddenChunk {
        let work = Work::read(&tokens.blocks).interval();
        map_panels(device, &work, |device, panel| {
            // SAFETY: token packets hold consecutive IDs, and the panel is packet aligned.
            let ids: Ids<KeyPanel, Chips> = unsafe {
                tokens
                    .ids
                    .view()
                    .reshape::<Chips, m![PanelCount, KeyPanel]>()
                    .tile::<Panels, 1, PanelRow>(panel)
                    .alias()
            };
            let rows = Module::forward(self.0, device, (), &mut (), (&ids, Live::all()));
            Op::forward(&Store, device, &rows)
        })
    }
}

pub type HiddenChunk = Features<text::Hidden>;
pub type Hidden = HbmTensor<bf16, Chips, m![{ Symbol<text::Hidden> }]>;

type P = Parallel<4>;
type Chips = <P as Parallelism>::Chip;
type Local<W> = <P as Parallelism>::Local<W>;
type LocalKv = Local<KvHeads>;
type Features<W> = HbmTensor<bf16, Chips, m![ChunkRows, W]>;
type PanelFeatures<W> = HbmTensor<bf16, Chips, m![KeyPanel, W]>;

/// Prepare the encoder's absolute text positions once at device placement.
#[derive(DeviceSend)]
pub struct PrepareRotation<'a, 'w: 'a>(pub &'a text::position::Positions<&'w Hbm>);

impl Module<&Coordinates, (), &mut ()> for PrepareRotation<'_, '_> {
    type Output = RotationTable;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        _: &mut (),
        input: &Coordinates,
    ) -> RotationTable {
        let (mut low, mut high) = (HbmTensor::new(), HbmTensor::new());
        for panel in 0..PanelCount::SIZE {
            let rotation = self
                .0
                .forward(device, (), &mut (), &read_panel(input, panel));
            store_panel(device, &mut low, panel, &rotation.low);
            store_panel(device, &mut high, panel, &rotation.high);
        }
        (low, high)
    }
}

/// Apply one streamed layer to all prompt rows.
#[derive(DeviceSend)]
pub struct Layer<'a, 'w: 'a> {
    pub layer: &'a text::Layer<P, &'w Hbm>,
    pub rotation: &'a RotationTable,
    pub causal: &'a Causal,
}

impl Module<HiddenChunk, &Chunk, &mut ()> for Layer<'_, '_> {
    type Output = HiddenChunk;

    fn forward(
        &self,
        device: &mut Device,
        chunk: &Chunk,
        _: &mut (),
        input: HiddenChunk,
    ) -> HiddenChunk {
        let Sequential(
            Residual(Named(attention_norm), Named(attention), attention_add),
            Residual(Named(mlp_norm), Named(mlp), mlp_add),
        ) = self.layer;
        let prefill = Sequential(
            Residual(
                PanelNorm(attention_norm),
                Attention {
                    weights: attention,
                    rotation: self.rotation,
                    causal: self.causal,
                },
                PanelAdd(attention_add),
            ),
            Residual(PanelNorm(mlp_norm), FeedForward(mlp), PanelAdd(mlp_add)),
        );
        prefill.forward(
            device,
            &Work::read(&chunk.tokens.blocks),
            &mut ((), ()),
            input,
        )
    }
}

struct PanelNorm<'a, 'w: 'a>(&'a text::Norm<Width, P, &'w Hbm>);

impl Module<&HiddenChunk, &Work, &mut ()> for PanelNorm<'_, '_> {
    type Output = HiddenChunk;

    fn forward(
        &self,
        device: &mut Device,
        work: &Work,
        _: &mut (),
        input: &HiddenChunk,
    ) -> HiddenChunk {
        map_panels(device, &work.interval(), |device, panel| {
            normalize_hidden(device, self.0, read_panel(input, panel))
        })
    }
}

struct PanelAdd<'a>(&'a text::Add);

impl Module<(&HiddenChunk, &HiddenChunk), &Work, &mut ()> for PanelAdd<'_> {
    type Output = HiddenChunk;

    fn forward(
        &self,
        device: &mut Device,
        work: &Work,
        _: &mut (),
        (input, branch): (&HiddenChunk, &HiddenChunk),
    ) -> HiddenChunk {
        map_panels(device, &work.interval(), |device, panel| {
            Op::forward(
                self.0,
                device,
                (&read_panel(input, panel), &read_panel(branch, panel)),
            )
        })
    }
}

struct Attention<'a, 'w: 'a> {
    weights: &'a text::Attention<P, &'w Hbm>,
    rotation: &'a RotationTable,
    causal: &'a Causal,
}

impl Module<&HiddenChunk, &Work, &mut ()> for Attention<'_, '_> {
    type Output = HiddenChunk;

    fn forward(
        &self,
        device: &mut Device,
        blocks: &Work,
        _: &mut (),
        hidden: &HiddenChunk,
    ) -> HiddenChunk {
        let attention = self.weights;
        let work = blocks.interval();
        let qkv = &attention.qkv.projection;
        let project = &qkv.projection;
        let query = linear(device, project.query.0.0.weight.tensor(), hidden, blocks);
        let key = linear(device, project.key.0.0.weight.tensor(), hidden, blocks);
        let value = linear(device, project.value.0.0.weight.tensor(), hidden, blocks);

        let mut rotated_q = Features::<Local<QueryWidth>>::new();
        let mut rotated_k = Features::<Local<text::KvWidth>>::new();
        for panel in 0..work.count::<KeyPanel>() {
            let query = normalize_heads::<Local<QueryWidth>, Local<text::Queries>>(
                device,
                &qkv.query_norm.0.0,
                read_panel(&query, panel),
            );
            let key = normalize_heads::<Local<text::KvWidth>, LocalKv>(
                device,
                &qkv.key_norm.0.0,
                read_panel(&key, panel),
            );
            let rotation = Rotation {
                low: read_panel(&self.rotation.0, panel),
                high: read_panel(&self.rotation.1, panel),
            };
            let query = attention
                .qkv
                .positions
                .rotate_normalized_heads(device, &query, &rotation);
            let key = attention
                .qkv
                .positions
                .rotate_normalized_heads(device, &key, &rotation);
            // SAFETY: flattening the contiguous heads preserves every projected row.
            let query = unsafe { query.reshape() };
            let key = unsafe { key.reshape() };
            store_panel(device, &mut rotated_q, panel, &query);
            store_panel(device, &mut rotated_k, panel, &key);
        }
        // SAFETY: grouping contiguous channels into heads preserves token order.
        let (query, key, value) =
            unsafe { (rotated_q.reshape(), rotated_k.reshape(), value.reshape()) };
        let attended = self.causal.forward(device, &work, (&query, &key, &value));
        // SAFETY: the output projection reads the same query heads flattened into columns.
        let attended: Features<Local<QueryWidth>> = unsafe { attended.reshape() };
        let partial = linear(
            device,
            attention.output.0.operation.weight.tensor(),
            &attended,
            blocks,
        );
        packed_reduce::sum(device, partial, work)
    }
}

struct FeedForward<'a, 'w: 'a>(&'a text::Mlp<P, &'w Hbm>);

impl Module<&HiddenChunk, &Work, &mut ()> for FeedForward<'_, '_> {
    type Output = HiddenChunk;

    fn forward(
        &self,
        device: &mut Device,
        blocks: &Work,
        _: &mut (),
        hidden: &HiddenChunk,
    ) -> HiddenChunk {
        let mlp = self.0;
        let Sum(Fork((Then(Named(gate), Silu), Named(up))), Then(Multiply, Named(down))) = mlp;
        let gated: Features<Local<Intermediate>> = swiglu(
            device,
            gate.weight.tensor(),
            up.weight.tensor(),
            hidden,
            blocks,
        );
        let partial = linear(device, down.operation.weight.tensor(), &gated, blocks);
        packed_reduce::sum(device, partial, blocks.interval())
    }
}

fn read_panel<D: MaterializableScalar, W: AxisName>(
    input: &HbmTensor<D, Chips, m![ChunkRows, W]>,
    panel: usize,
) -> HbmTensor<D, Chips, m![KeyPanel, W]> {
    // SAFETY: each panel is a contiguous, aligned group of rows in the input.
    unsafe {
        input
            .view()
            .reshape::<Chips, m![PanelCount, KeyPanel, W]>()
            .tile::<Panels, 1, m![{ PanelRow }, W]>(panel)
            .alias()
    }
}

fn store_panel<W: AxisName>(
    device: &mut Device,
    output: &mut Features<W>,
    panel: usize,
    rows: &PanelFeatures<W>,
) {
    // SAFETY: this panel is the same contiguous block of the row-major allocation.
    let target = unsafe {
        output
            .view_mut()
            .reshape::<Chips, m![PanelCount, KeyPanel, W]>()
    };
    rows.view().to_hbm_view(
        &mut device.tdma,
        target.tile::<Panels, 1, m![{ PanelRowMut }, W]>(panel),
    );
}

fn map_panels<W: AxisName>(
    device: &mut Device,
    work: &Live<(), ChunkRows>,
    mut forward: impl FnMut(&mut Device, usize) -> PanelFeatures<W>,
) -> Features<W> {
    let mut output = HbmTensor::new();
    for panel in 0..work.count::<KeyPanel>() {
        let rows = forward(device, panel);
        store_panel(device, &mut output, panel, &rows);
    }
    output
}

fn normalize_hidden(
    device: &mut Device,
    norm: &text::Norm<Width, P, &Hbm>,
    input: PanelFeatures<Width>,
) -> PanelFeatures<Width> {
    let input: Spread<Width, KeyPanel, Chips> = input.to_dm(&mut device.tdma);
    let normalized = Op::forward(norm, device, &input);
    // Store row-major HBM in 128-feature runs rather than the norm's 32-feature chunks.
    let packed: DmTensor<bf16, Chips, m![2], m![Width / 128 # 256], m![KeyPanel, Width % 128]> =
        normalized.to_dm(&mut device.tdma);
    packed.to_hbm(&mut device.tdma)
}

fn normalize_heads<W: AxisName, N: AxisName>(
    device: &mut Device,
    norm: &text::Norm<Head, P, &Hbm>,
    input: PanelFeatures<W>,
) -> NormalizedHeads<N, KeyPanel, Head, Chips> {
    const { assert!(W::SIZE == Head::SIZE * N::SIZE) };
    type Heads<N> = HbmTensor<bf16, Chips, m![KeyPanel, N, Head]>;
    // SAFETY: each token's projected columns are in head order.
    let heads: Heads<N> = unsafe { input.reshape() };
    let mut output = NormalizedHeads::<N, KeyPanel, Head, Chips>::new();
    for at in 0..N::SIZE {
        let rows: Spread<Head, KeyPanel, Chips> = heads
            .view()
            .tile::<m![N], 1, m![KeyPanel, N = 1 # N, Head]>(at)
            .to_dm(&mut device.tdma);
        let normalized = Op::forward(norm, device, &rows);
        normalized.view().to_dm_view(
            &mut device.tdma,
            output
                .view_mut()
                .tile::<m![N], 1, m![N = 1 #{!} N, { crate::ops::normalization::Element<Head, KeyPanel> }]>(at),
        );
    }
    output
}
