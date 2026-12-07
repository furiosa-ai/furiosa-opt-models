//! Four-chip text embedding and a full live prompt per streamed layer.

use super::super::packing::DEFAULT_MAX_TEXT;
use super::{self as text, Head, Hidden as Width, Intermediate, KvHeads, QueryWidth};
use crate::load::Named;
use crate::modules::residual::{Residual, Sum};
use crate::ops::{
    attention::gqa,
    collective::packed::PackedAdd,
    embedding::Ids,
    index::{
        panels::{self, Count, FeaturePanels},
        scatter::Store,
    },
    linear::rows::panels as projection,
    normalization::{Chunk as NormChunk, panels as normalization},
    pointwise::{activation::Silu, multiply::Multiply},
    rotary::Rotation,
};
use crate::tensor::{
    live::{BlockPrefix, Live},
    memory::Hbm,
    parallel::{Parallel, Parallelism},
    scalar::Value,
};
use crate::{Fork, Module, Op, Sequential, Then};
use furiosa_opt_std::prelude::*;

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

/// Apply one streamed layer to all prompt rows.
#[derive(DeviceSend)]
pub struct Layer<'a, 'w: 'a> {
    pub layer: &'a text::Layer<P, &'w Hbm>,
    pub rotation: &'a RotationTable,
    pub causal: &'a Causal,
}

impl Module<HiddenChunk, &Tokens, &mut ()> for Layer<'_, '_> {
    type Output = HiddenChunk;

    fn forward(
        &self,
        device: &mut Device,
        tokens: &Tokens,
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
        prefill.forward(device, &Work::read(&tokens.blocks), &mut ((), ()), input)
    }
}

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
        normalization::normalize(device, self.0, input, work)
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
        Op::forward(&PackedAdd, device, &work.with((input, &partial.0)))
    }
}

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
        let query = projection::project_heads::<_, _, NormChunk<Head>, _, _, _, _>(
            device,
            project.query.0.0.weight.tensor(),
            hidden,
            blocks,
        );
        // SAFETY: each head consists of whole norm feature chunks, in their stored order.
        let query: ProjectedQueries = unsafe { query.0.reshape() };
        let key = projection::linear_from(device, project.key.0.0.weight.tensor(), hidden, blocks);
        let value =
            projection::linear_from(device, project.value.0.0.weight.tensor(), hidden, blocks);

        let (rotated_q, rotated_k) = self.rotate_heads(device, work, &query, &key);
        // SAFETY: grouping contiguous channels into heads preserves token order.
        let (query, key, value) =
            unsafe { (rotated_q.reshape(), rotated_k.reshape(), value.reshape()) };
        let attended = Op::forward(self.causal, device, &blocks.with((&query, &key, &value)));
        // SAFETY: the output projection reads the same query heads flattened into columns.
        let attended: Features<Local<QueryWidth>> = unsafe { attended.reshape() };
        let partial = projection::linear(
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
            let query = normalization::blocked_heads(device, &qkv.query_norm.0.0, query, panel);
            let key = normalization::row_major_heads::<_, _, _, _, LocalKv, _>(
                device,
                &qkv.key_norm.0.0,
                key,
                panel,
            );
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
        let gated = projection::swiglu::<Width, Local<Intermediate>, _, _, _, _>(
            device,
            gate.weight.tensor(),
            up.weight.tensor(),
            hidden,
            blocks,
        );
        PartialRows(projection::linear_from(
            device,
            down.operation.weight.tensor(),
            &gated,
            blocks,
        ))
    }
}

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

fn read_panel<D: MaterializableScalar, W: AxisName>(
    input: &HbmTensor<D, Chips, m![ChunkRows, W]>,
    panel: usize,
) -> HbmTensor<D, Chips, m![KeyPanel, W]> {
    panels::read(input, panel)
}

fn store_panel<W: AxisName>(
    device: &mut Device,
    output: &mut Features<W>,
    panel: usize,
    rows: &PanelFeatures<W>,
) {
    panels::write(device, output, panel, rows);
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

/// The replicated vocabulary IDs and checked panel count shared by the prompt launches.
#[derive(DeviceSend)]
pub struct Tokens {
    pub(crate) ids: Ids<ChunkRows, Chips>,
    pub(crate) blocks: Value<Chips>,
}

pub type HiddenChunk = Features<text::Hidden>;
pub type Hidden = HbmTensor<bf16, Chips, m![{ Symbol<text::Hidden> }]>;

pub(super) type KeyPanel = crate::ops::attention::full::paged::chunks::Cache;

/// Prompt capacity of one launch, independent of the SRAM key panel.
#[derive(Clone, Debug)]
pub struct ChunkRows;

impl AxisName for ChunkRows {
    const NAME: Ident = Ident::new("ChunkRows");
    const SIZE: usize = DEFAULT_MAX_TEXT;
}
type PanelCount = Count<ChunkRows, KeyPanel>;
type Panels = m![PanelCount];
type PanelRow = m![PanelCount = 1 # PanelCount, KeyPanel];
type Work = BlockPrefix<(), ChunkRows, KeyPanel>;
pub type Coordinates = HbmTensor<f32, Chips, m![ChunkRows, Head]>;
pub type RotationTable = (Features<Head>, Features<Head>);
pub type Causal =
    gqa::causal::Causal<Chips, ChunkRows, LocalKv, text::Groups, Head, { text::SCALE }>;
type P = Parallel<4>;
type Chips = <P as Parallelism>::Chip;
type Local<W> = <P as Parallelism>::Local<W>;
type LocalKv = Local<KvHeads>;
type Features<W> = HbmTensor<bf16, Chips, m![ChunkRows, W]>;
type PanelFeatures<W> = HbmTensor<bf16, Chips, m![KeyPanel, W]>;
type NormalizedRows = FeaturePanels<Width, NormChunk<Width>, ChunkRows, KeyPanel, Chips>;
type QueryHeads = Local<text::Queries>;
type ProjectedQueries = normalization::ProjectedHeads<ChunkRows, QueryHeads, Head, KeyPanel, Chips>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::{Context, Load};
    use crate::ops::rotary::PairFrequencies;
    use crate::tensor::{axis::Rows, form::Weight, memory::alias};
    use furiosa_opt_std::runtime::launch;
    use text::request::Prepared;

    #[device(chip = 4)]
    fn embed_prompt(
        device: &mut Device,
        table: &text::Embedding<P, &Hbm>,
        prompt: &Tokens,
    ) -> HiddenChunk {
        Embed(table).forward(device, (), &mut (), prompt)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn embeds_a_prompt_across_panels_and_uses_token_zero_for_padding() {
        const TABLE_ROWS: usize = 7;
        const ROW_BYTES: usize = Width::SIZE * size_of::<bf16>();
        type Padded = Rows<256>;
        let mut device = crate::tests::open(embed_prompt.topology());
        let ids: Vec<i32> = (0..KeyPanel::SIZE + 1)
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

        let element = |id: usize, feature: usize| {
            bf16::from_f32((id * 23 + (feature * 7 + feature / 29) % 109) as f32 / 32.0)
        };
        // Only these seven rows are addressed. Allocate the production HBM table without
        // materializing the rest of its vocabulary on the host.
        let mut table = HbmBuffer::alloc(&device, text::Vocabulary::SIZE * ROW_BYTES).unwrap();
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

        let table = alias(&table, ..).unwrap();
        let embedding = text::Embedding::<P, &Hbm>::new(Weight::new(&table));
        let result = launch(embed_prompt, (&mut device, &embedding, &prompt))
            .await
            .unwrap();
        let prefix: HbmTensor<bf16, Chips, m![Padded, Width]> =
            alias(&result.into_buffer(), ..Padded::SIZE * ROW_BYTES).unwrap();
        let actual = prefix
            .to_host::<m![{ Chips }, Padded, Width]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (index, got) in actual.iter().enumerate() {
            let row = index / Width::SIZE % Padded::SIZE;
            let id = ids.get(row).copied().unwrap_or(0) as usize;
            assert_eq!(
                got.to_bits(),
                element(id, index % Width::SIZE).to_bits(),
                "cell {index}"
            );
        }
    }

    #[device(chip = 4)]
    fn prepare_positions(
        device: &mut Device,
        positions: &text::position::Positions<&Hbm>,
        coordinates: &Coordinates,
    ) -> RotationTable {
        PrepareRotation(positions).forward(device, (), &mut (), coordinates)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn prepares_absolute_rotary_coefficients_through_the_last_panel() {
        let mut device = crate::tests::open(prepare_positions.topology());
        let frequencies = PairFrequencies::<Head>::unscaled::<Head>(10_000.0).unwrap();
        let positions: text::position::Positions =
            Load::load(&mut Context::new(&mut device), &frequencies).unwrap();
        let borrowed: text::position::Positions<&Hbm> =
            Load::load(&mut Context::new(None), &positions).unwrap();
        let coordinates = HostTensor::<f32, m![{ Chips }, ChunkRows, Head]>::from_vec(
            (0..Chips::SIZE * ChunkRows::SIZE * Head::SIZE)
                .map(|at| (at / Head::SIZE % ChunkRows::SIZE) as f32),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let (low, high) = launch(prepare_positions, (&mut device, &borrowed, &coordinates))
            .await
            .unwrap();
        for (first_half, table) in [(true, low), (false, high)] {
            let actual = table
                .to_host::<m![{ Chips }, ChunkRows, Head]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (index, got) in actual.iter().enumerate() {
                let row = index / Head::SIZE % ChunkRows::SIZE;
                let feature = index % Head::SIZE;
                let half = Head::SIZE / 2;
                let angle = row as f32 * frequencies.pairs()[feature % half];
                let want = match (first_half, feature < half) {
                    (true, false) => angle.sin(),
                    (false, true) => -angle.sin(),
                    _ => angle.cos(),
                };
                assert!(
                    (got.to_f32() - want).abs() <= 1.0 / 128.0,
                    "cell {index}: {got:?} != {want}"
                );
            }
        }
    }
}
