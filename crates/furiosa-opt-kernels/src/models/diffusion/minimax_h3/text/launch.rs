//! Four-chip text embedding and a full live prompt per streamed layer.

use super::super::packing::DEFAULT_MAX_TEXT;
use super::{self as text, Head};
use crate::Module;
use crate::modules::attention;
use crate::ops::functional::attention::gqa::causal;
use crate::ops::functional::embedding::Ids;
use crate::ops::functional::embedding::scatter::Store;
use crate::ops::functional::linear::panels::{self, Count};
use crate::ops::functional::rotary::Rotation;
use crate::tensor::{
    live::{BlockPrefix, Live},
    memory::Hbm,
    parallel::{Parallel, Parallelism},
    scalar::Value,
};
use furiosa_opt_std::prelude::*;
use std::fmt;

/// Prompt capacity of one launch, independent of the SRAM key panel.
#[derive(Clone, Debug)]
pub struct ChunkRows;

impl AxisName for ChunkRows {
    const NAME: Ident = Ident::new("ChunkRows");
    const SIZE: usize = DEFAULT_MAX_TEXT;
}

/// The replicated vocabulary IDs and checked panel count shared by the prompt launches. The
/// count's chips broadcast, so every chip runs the same panels and their exchanges pair.
#[derive(Debug, DeviceSend)]
pub struct Tokens {
    pub(crate) ids: Ids<ChunkRows, Chips>,
    pub(crate) blocks: Value<m![4]>,
}

pub type HiddenChunk = Features<text::Hidden>;
pub type RotationTable = (Features<Head>, Features<Head>);
pub type HostRotation = HostTensor<bf16, m![ChunkRows, Head]>;
pub type DiagonalMask = causal::DiagonalMask<Chips, ChunkRows>;

/// Gather the prompt's padded embedding panels. Padding uses a valid vocabulary ID.
#[derive(DeviceSend)]
pub struct Embed<'a, 'w: 'a>(pub &'a text::Embedding<P, &'w Hbm>);

impl fmt::Debug for Embed<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Embed").finish_non_exhaustive()
    }
}

/// Apply one streamed layer to all prompt rows.
#[derive(DeviceSend)]
pub struct Layer<'a, 'w: 'a> {
    pub layer: &'a text::Layer<P, &'w Hbm>,
    pub rotation: &'a RotationTable,
    pub mask: &'a DiagonalMask,
}

impl fmt::Debug for Layer<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Layer").finish_non_exhaustive()
    }
}

impl Module<&Tokens> for Embed<'_, '_> {
    type Output = HiddenChunk;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    #[inline]
    fn forward(&self, device: &mut Device, tokens: &Tokens) -> HiddenChunk {
        let work = Work::read(&tokens.blocks).interval();
        let mut output = HbmTensor::new();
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
            let rows = self.0.forward(device, (&ids, Live::all()));
            let stored = Store.forward(device, &rows);
            panels::write(device, &mut output, panel, &stored);
        }
        output
    }
}

impl Module<(HiddenChunk, &Tokens)> for Layer<'_, '_> {
    type Output = HiddenChunk;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    #[inline]
    fn forward(&self, device: &mut Device, (input, tokens): (HiddenChunk, &Tokens)) -> HiddenChunk {
        let context = attention::Context {
            positions: self.rotation,
            write: (),
            read: self.mask,
        };
        let work = Work::read(&tokens.blocks);
        self.layer
            .forward(device, (work.with(input), &context))
            .into_value()
    }
}

pub(super) type KeyPanel = crate::ops::functional::attention::full::paged::chunks::Cache;

type PanelCount = Count<ChunkRows, KeyPanel>;
type Panels = m![PanelCount];
type PanelRow = m![PanelCount = 1 # PanelCount, KeyPanel];
type Work = BlockPrefix<(), ChunkRows, KeyPanel>;
type P = Parallel<4>;
type Chips = <P as Parallelism>::Chip;
type Features<W> = HbmTensor<bf16, Chips, m![ChunkRows, W]>;

/// Build the static `[low, high]` rotary coefficient tables for positions `0..ChunkRows`.
pub fn rotation_table(theta: f32) -> [HostRotation; 2] {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{Weight, memory::alias};
    use furiosa_opt_std::runtime::launch;
    use text::{Hidden as Width, request::Prepared};

    #[device(chip = 4)]
    fn embed_prompt(
        device: &mut Device,
        table: &text::Embedding<P, &Hbm>,
        prompt: &Tokens,
    ) -> HiddenChunk {
        Embed(table).forward(device, prompt)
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
