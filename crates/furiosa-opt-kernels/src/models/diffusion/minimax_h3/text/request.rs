//! Checked prompt metadata, and the embedding and streamed layers that run a full prompt over it.

use super::super::packing::DEFAULT_MAX_TEXT;
use super::{self as text, Head};
use crate::modules::attention;
use crate::ops::{
    attention::gqa::causal,
    embedding::Ids,
    index::{
        panels::{self, Count},
        scatter::Store,
    },
    rotary::Rotation,
};
use crate::tensor::{
    live::Live,
    mapping::Packet,
    memory::Dram,
    parallel::{Parallel, Parallelism},
    scalar::Value,
};
use crate::{Error, Module};
use furiosa_opt_std::prelude::*;
use std::fmt;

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

/// The replicated vocabulary IDs and checked, chip-uniform panel count shared by the prompt
/// launches, so every chip runs the same panels and their exchanges pair.
#[derive(Debug, DeviceSend)]
pub struct Tokens {
    pub(crate) ids: Ids<ChunkRows, Chips>,
    pub(crate) blocks: Value<Chips>,
}

impl Tokens {
    /// Pair padded IDs with the panel count for their validated live row count.
    ///
    /// The caller must derive IDs and `rows` from the same validated prompt. Since ID zero is
    /// valid and padding also uses ID zero, this low-level HBM constructor cannot verify that
    /// relationship from tensor contents. Prefer [`Prepared::bind`] when starting from host IDs.
    pub async fn from_ids(
        device: &mut Device,
        ids: Ids<ChunkRows, Chips>,
        rows: usize,
    ) -> Result<Self, Error> {
        if !(1..=ChunkRows::SIZE).contains(&rows) {
            return Err(Error::invalid("H3 token rows must fit the prompt capacity"));
        }
        let blocks = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![
            Self::block_count(rows);
            Chips::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await?;
        Ok(Self { ids, blocks })
    }

    /// The live key-panel count used by a prompt with `rows` token IDs.
    pub const fn block_count(rows: usize) -> i32 {
        rows.div_ceil(KeyPanel::SIZE) as i32
    }
}

pub type HiddenChunk = Features<text::Hidden>;
pub type RotationTable = (Features<Head>, Features<Head>);
pub type HostRotation = HostTensor<bf16, m![ChunkRows, Head]>;
pub type DiagonalMask = causal::DiagonalMask<Chips, ChunkRows>;

/// Gathers the prompt's padded embedding panels; padding uses a valid vocabulary ID.
impl Module<&Tokens> for text::Embedding<P, &Dram> {
    type Output = HiddenChunk;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(&self, device: &mut Device, tokens: &Tokens) -> HiddenChunk {
        let work = Work::read_blocks(&tokens.blocks).interval();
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
            let rows = self.forward(device, (&ids, Live::all()));
            let stored = Store.forward(device, &rows);
            panels::write(device, &mut output, panel, &stored);
        }
        output
    }
}

/// Applies one streamed layer to all prompt rows.
impl Module<(HiddenChunk, &Tokens, (&RotationTable, &DiagonalMask))> for text::Layer<P, &Dram> {
    type Output = HiddenChunk;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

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

impl Prepared {
    /// The fixed allocation for prompt IDs, including a leading packet for aligned access.
    pub const IMAGE_BYTES: usize = BYTES;

    pub fn new(tokens: &[i32], capacity: usize) -> Result<Self, Error> {
        let rows = tokens.len();
        if !(1..=DEFAULT_MAX_TEXT).contains(&capacity)
            || !(1..=capacity).contains(&rows)
            || tokens
                .iter()
                .any(|&id| !(0..text::Vocabulary::SIZE as i32).contains(&id))
        {
            return Err(Error::invalid(
                "H3 text requires nonempty in-vocabulary tokens within its configured capacity (at most 2048)",
            ));
        }
        let mut image = vec![0; Self::IMAGE_BYTES];
        for (row, &id) in tokens.iter().enumerate() {
            image[IDS + row * WORD..IDS + (row + 1) * WORD].copy_from_slice(&id.to_le_bytes());
        }
        Ok(Self { image, rows })
    }

    /// Host image to replicate on the selected chips.
    pub fn image(&self) -> &[u8] {
        &self.image
    }

    /// Bind uploaded IDs from this prepared image and derive their panel count together.
    ///
    /// `storage` must contain `self.image()` replicated over the four chips. The live row count
    /// is not inferred from token values because token zero is also the valid padding ID.
    pub async fn bind(
        self,
        device: &mut Device,
        storage: &HbmBuffer,
    ) -> Result<(usize, Tokens), Error> {
        let rows = self.rows;
        let ids = HbmTensor::try_from(storage.alias(IDS..Self::IMAGE_BYTES)?)?;
        let tokens = Tokens::from_ids(device, ids, rows).await?;
        Ok((rows, tokens))
    }
}

const WORD: usize = size_of::<i32>();
const IDS: usize = Packet::<i32>::SIZE * WORD;
const BYTES: usize = IDS + ChunkRows::SIZE * WORD;

type KeyPanel = crate::ops::attention::full::paged::chunks::Cache;

type PanelCount = Count<ChunkRows, KeyPanel>;
type Panels = m![PanelCount];
type PanelRow = m![PanelCount = 1 # PanelCount, KeyPanel];
type Work = Live<(), ChunkRows, KeyPanel>;
type P = Parallel<4>;
type Chips = <P as Parallelism>::Chip;
type Features<W> = HbmTensor<bf16, Chips, m![ChunkRows, W]>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Parameter;
    use furiosa_opt_std::runtime::launch;
    use text::Hidden as Width;

    #[device(chip = 4)]
    fn embed_prompt(
        device: &mut Device,
        table: &text::Embedding<P, &Dram>,
        prompt: &Tokens,
    ) -> HiddenChunk {
        table.forward(device, prompt)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn embeds_a_prompt_across_panels_and_uses_token_zero_for_padding() {
        let _lease = crate::tests::DEVICE.lock().await;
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

        let table = table.alias(..).unwrap().try_into().unwrap();
        let embedding = text::Embedding::<P, &Dram>::new(Parameter::new(&table));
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
            let (_, prompt) = prepared.bind(&mut device, &request).await.unwrap();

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

    /// A leading packet aligns the IDs, which follow in order; unused IDs are zero padded.
    #[test]
    fn encodes_aligned_token_order_and_zero_padding() {
        for rows in [1, 128, 129, DEFAULT_MAX_TEXT] {
            let tokens: Vec<i32> = (1..=rows as i32).collect();
            let prompt = Prepared::new(&tokens, DEFAULT_MAX_TEXT).unwrap();
            let word = |offset| {
                i32::from_le_bytes(prompt.image()[offset..offset + WORD].try_into().unwrap())
            };

            assert_eq!(word(0), 0);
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

    /// Empty, out-of-vocabulary or oversized prompts and capacities out of range are refused.
    #[test]
    fn validates_formatted_tokens_before_device_allocation() {
        for tokens in [
            vec![0],
            vec![(text::Vocabulary::SIZE - 1) as i32; DEFAULT_MAX_TEXT],
        ] {
            assert!(Prepared::new(&tokens, DEFAULT_MAX_TEXT).is_ok());
        }
        for (tokens, capacity) in [
            (vec![], DEFAULT_MAX_TEXT),
            (vec![-1], DEFAULT_MAX_TEXT),
            (vec![text::Vocabulary::SIZE as i32], DEFAULT_MAX_TEXT),
            (vec![0; DEFAULT_MAX_TEXT + 1], DEFAULT_MAX_TEXT),
            (vec![0, 1], 1),
            (vec![0], 0),
            (vec![0], DEFAULT_MAX_TEXT + 1),
        ] {
            let error = Prepared::new(&tokens, capacity)
                .err()
                .expect("invalid text accepted");
            assert!(matches!(error, Error::Invalid(_)));
        }
    }
}
