//! Four-chip text embedding and a full live prompt per streamed layer.

use super::super::packing::DEFAULT_MAX_TEXT;
use super::{self as text, Head, Hidden as Width, Intermediate, KvHeads, QueryWidth};
use crate::load::Named;
use crate::modules::residual::{Residual, Sum};
use crate::ops::{
    embedding::Ids,
    index::scatter::Store,
    normalization::{Chunk as NormChunk, Spread},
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
use projection::{FeaturePanels, linear, linear_from, project_heads, swiglu};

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
            Residual(Named(attention_norm), Named(attention), _),
            Residual(Named(mlp_norm), Named(mlp), _),
        ) = self.layer;
        let prefill = Sequential(
            Residual(
                PanelNorm(attention_norm),
                Attention {
                    weights: attention,
                    rotation: self.rotation,
                    causal: self.causal,
                },
                ReduceAdd,
            ),
            Residual(PanelNorm(mlp_norm), FeedForward(mlp), ReduceAdd),
        );
        prefill.forward(
            device,
            &Work::read(&chunk.tokens.blocks),
            &mut ((), ()),
            input,
        )
    }
}

type NormalizedRows = FeaturePanels<Width, NormChunk<Width>>;

struct PanelNorm<'a, 'w: 'a>(&'a text::Norm<Width, P, &'w Hbm>);

impl Module<&HiddenChunk, &Work, &mut ()> for PanelNorm<'_, '_> {
    type Output = NormalizedRows;

    fn forward(
        &self,
        device: &mut Device,
        work: &Work,
        _: &mut (),
        input: &HiddenChunk,
    ) -> NormalizedRows {
        type Features = crate::ops::normalization::Blocked<Width, KeyPanel>;
        let mut output = FeaturePanels(HbmTensor::new());
        for panel in 0..work.interval().count::<KeyPanel>() {
            let rows = read_panel(input, panel);
            let rows: Spread<Width, KeyPanel, Chips> = rows.to_dm(&mut device.tdma);
            let normalized = Op::forward(self.0, device, &rows);
            normalized.view().to_hbm_view(
                &mut device.tdma,
                output.0.view_mut().tile::<Panels, 1, m![
                    PanelCount = 1 #{!} PanelCount, { Features },
                ]>(panel),
            );
        }
        output
    }
}

/// A row-parallel projection before its peer sum and residual addition.
struct PartialRows(HiddenChunk);

struct ReduceAdd;

impl Module<(&HiddenChunk, &PartialRows), &Work, &mut ()> for ReduceAdd {
    type Output = HiddenChunk;

    fn forward(
        &self,
        device: &mut Device,
        work: &Work,
        _: &mut (),
        (input, partial): (&HiddenChunk, &PartialRows),
    ) -> HiddenChunk {
        packed_reduce::add_to(device, input, &partial.0, work.interval())
    }
}

type QueryHeads = Local<text::Queries>;
type HeadFeatures = crate::ops::normalization::Blocked<Head, KeyPanel>;
type ProjectedQueries = HbmTensor<bf16, Chips, m![PanelCount, QueryHeads, { HeadFeatures }]>;

struct Attention<'a, 'w: 'a> {
    weights: &'a text::Attention<P, &'w Hbm>,
    rotation: &'a RotationTable,
    causal: &'a Causal,
}

impl Module<&NormalizedRows, &Work, &mut ()> for Attention<'_, '_> {
    type Output = PartialRows;

    fn forward(
        &self,
        device: &mut Device,
        blocks: &Work,
        _: &mut (),
        hidden: &NormalizedRows,
    ) -> PartialRows {
        let attention = self.weights;
        let work = blocks.interval();
        let qkv = &attention.qkv.projection;
        let project = &qkv.projection;
        let query = project_heads::<_, _, NormChunk<Head>, _>(
            device,
            project.query.0.0.weight.tensor(),
            hidden,
            blocks,
        );
        // SAFETY: each head consists of whole norm feature chunks, in their stored order.
        let query: ProjectedQueries = unsafe { query.0.reshape() };
        let key = linear_from(device, project.key.0.0.weight.tensor(), hidden, blocks);
        let value = linear_from(device, project.value.0.0.weight.tensor(), hidden, blocks);

        let (rotated_q, rotated_k) = self.rotate_heads(device, work, &query, &key);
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
        PartialRows(partial)
    }
}

impl Attention<'_, '_> {
    /// Normalize and rotate each Q/K panel in the layout produced by its projection.
    fn rotate_heads(
        &self,
        device: &mut Device,
        work: Live<(), ChunkRows>,
        query: &ProjectedQueries,
        key: &Features<Local<text::KvWidth>>,
    ) -> (Features<Local<QueryWidth>>, Features<Local<text::KvWidth>>) {
        let qkv = &self.weights.qkv.projection;
        let positions = &self.weights.qkv.positions;
        let mut rotated_q = Features::<Local<QueryWidth>>::new();
        let mut rotated_k = Features::<Local<text::KvWidth>>::new();
        for panel in 0..work.count::<KeyPanel>() {
            let query_panel = query.view().tile::<Panels, 1, m![
                PanelCount = 1 # PanelCount, QueryHeads, { HeadFeatures },
            ]>(panel);
            let query =
                normalize_heads::<QueryHeads>(device, &qkv.query_norm.0.0, |device, head| {
                    query_panel.clone().tile::<m![QueryHeads], 1, m![
                    PanelCount = 1 # PanelCount, QueryHeads = 1 # QueryHeads, { HeadFeatures },
                ]>(head).to_dm(&mut device.tdma)
                });
            // SAFETY: each row of the key projection contains consecutive whole heads.
            let key_panel =
                unsafe { read_panel(key, panel).reshape::<Chips, m![KeyPanel, LocalKv, Head]>() };
            let key = normalize_heads::<LocalKv>(device, &qkv.key_norm.0.0, |device, head| {
                key_panel
                    .view()
                    .tile::<m![LocalKv], 1, m![KeyPanel, LocalKv = 1 # LocalKv, Head]>(head)
                    .to_dm(&mut device.tdma)
            });
            let rotation = Rotation {
                low: read_panel(&self.rotation.0, panel),
                high: read_panel(&self.rotation.1, panel),
            };
            let query = positions.rotate_normalized_heads(device, &query, &rotation);
            let key = positions.rotate_normalized_heads(device, &key, &rotation);
            // SAFETY: flattening the contiguous heads preserves every projected row.
            let query = unsafe { query.reshape() };
            let key = unsafe { key.reshape() };
            store_panel(device, &mut rotated_q, panel, &query);
            store_panel(device, &mut rotated_k, panel, &key);
        }
        (rotated_q, rotated_k)
    }
}

struct FeedForward<'a, 'w: 'a>(&'a text::Mlp<P, &'w Hbm>);

impl Module<&NormalizedRows, &Work, &mut ()> for FeedForward<'_, '_> {
    type Output = PartialRows;

    fn forward(
        &self,
        device: &mut Device,
        blocks: &Work,
        _: &mut (),
        hidden: &NormalizedRows,
    ) -> PartialRows {
        let mlp = self.0;
        let Sum(Fork((Then(Named(gate), Silu), Named(up))), Then(Multiply, Named(down))) = mlp;
        let gated = swiglu::<Width, Local<Intermediate>, _>(
            device,
            gate.weight.tensor(),
            up.weight.tensor(),
            hidden,
            blocks,
        );
        PartialRows(linear_from(
            device,
            down.operation.weight.tensor(),
            &gated,
            blocks,
        ))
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

fn normalize_heads<N: AxisName>(
    device: &mut Device,
    norm: &text::Norm<Head, P, &Hbm>,
    mut read: impl FnMut(&mut Device, usize) -> Spread<Head, KeyPanel, Chips>,
) -> NormalizedHeads<N, KeyPanel, Head, Chips> {
    let mut output = NormalizedHeads::<N, KeyPanel, Head, Chips>::new();
    for at in 0..N::SIZE {
        let rows = read(device, at);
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
