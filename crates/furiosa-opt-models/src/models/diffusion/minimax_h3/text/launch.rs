//! Four-chip text embedding and a full live prompt per streamed layer.

use super::super::packing::DEFAULT_MAX_TEXT;
use super::{self as text, Head};
use crate::Module;
use crate::Op;
use crate::modules::attention;
use crate::ops::{
    attention::gqa::causal,
    embedding::Ids,
    index::{
        panels::{self, Count},
        scatter::Store,
    },
};
use crate::tensor::{
    live::{BlockPrefix, Live},
    memory::Hbm,
    parallel::{Parallel, Parallelism},
    scalar::Value,
};
use furiosa_opt_std::prelude::*;

/// Prompt capacity of one launch, independent of the SRAM key panel.
#[derive(Clone, Debug)]
pub struct ChunkRows;

impl AxisName for ChunkRows {
    const NAME: Ident = Ident::new("ChunkRows");
    const SIZE: usize = DEFAULT_MAX_TEXT;
}

/// The replicated vocabulary IDs and checked panel count shared by the prompt launches.
#[derive(DeviceSend)]
pub struct Tokens {
    pub(crate) ids: Ids<ChunkRows, Chips>,
    pub(crate) blocks: Value<Chips>,
}

pub type HiddenChunk = Features<text::Hidden>;
pub type Coordinates = HbmTensor<f32, Chips, m![ChunkRows, Head]>;
pub type RotationTable = (Features<Head>, Features<Head>);
pub type DiagonalMask = causal::DiagonalMask<Chips, ChunkRows>;

/// Gather the prompt's padded embedding panels. Padding uses a valid vocabulary ID.
#[derive(DeviceSend)]
pub struct Embed<'a, 'w: 'a>(pub &'a text::Embedding<P, &'w Hbm>);

/// Apply one streamed layer to all prompt rows.
#[derive(DeviceSend)]
pub struct Layer<'a, 'w: 'a> {
    pub layer: &'a text::Layer<P, &'w Hbm>,
    pub rotation: &'a RotationTable,
    pub mask: &'a DiagonalMask,
}

/// Prepare the encoder's absolute text positions once at device placement.
#[derive(DeviceSend)]
pub struct PrepareRotation<'a, 'w: 'a>(pub &'a text::position::Positions<&'w Hbm>);

impl Module<&Tokens, (), &mut ()> for Embed<'_, '_> {
    type Output = HiddenChunk;

    fn forward(&self, device: &mut Device, _: (), _: &mut (), tokens: &Tokens) -> HiddenChunk {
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
            let rows = Module::forward(self.0, device, (), &mut (), (&ids, Live::all()));
            let stored = Op::forward(&Store, device, &rows);
            panels::write(device, &mut output, panel, &stored);
        }
        output
    }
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
        let context = attention::Context {
            positions: self.rotation,
            write: (),
            read: self.mask,
        };
        let work = Work::read(&tokens.blocks);
        let mut state = (((((), ((), ()), ((), ())),), ()), ());
        self.layer
            .forward(device, &context, &mut state, work.with(input))
            .into_value()
    }
}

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
            let rows = panels::read::<ChunkRows, KeyPanel, _, _, _>(input, panel);
            let rotation = self.0.forward(device, (), &mut (), &rows);
            panels::write(device, &mut low, panel, &rotation.low);
            panels::write(device, &mut high, panel, &rotation.high);
        }
        (low, high)
    }
}

pub(super) type KeyPanel = crate::ops::attention::full::paged::chunks::Cache;

type PanelCount = Count<ChunkRows, KeyPanel>;
type Panels = m![PanelCount];
type PanelRow = m![PanelCount = 1 # PanelCount, KeyPanel];
type Work = BlockPrefix<(), ChunkRows, KeyPanel>;
type P = Parallel<4>;
type Chips = <P as Parallelism>::Chip;
type Features<W> = HbmTensor<bf16, Chips, m![ChunkRows, W]>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::{Checkpoint, Context, Load};
    use crate::ops::rotary::{PairFrequencies, Rotation};
    use crate::tensor::{form::Weight, memory::alias};
    use furiosa_opt_std::runtime::launch;
    use text::{Hidden as Width, request::Prepared};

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

    #[device(chip = 4)]
    fn run_layer(
        device: &mut Device,
        layer: &text::Layer<P, &Hbm>,
        rotation: &RotationTable,
        mask: &DiagonalMask,
        prompt: &Tokens,
        input: HiddenChunk,
    ) -> HiddenChunk {
        Layer {
            layer,
            rotation,
            mask,
        }
        .forward(device, prompt, &mut (), input)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn preserves_causal_prefix_across_a_streamed_layer() {
        let mut checkpoint = Checkpoint::default();
        let insert = |checkpoint: &mut Checkpoint, name: &str, shape: &[usize], seed: usize| {
            let count: usize = shape.iter().product();
            let bytes: Vec<u8> = (0..count)
                .flat_map(|at| {
                    let value = if shape.len() == 1 {
                        1.0
                    } else {
                        (((at * 13 + seed * 31) % 37) as f32 - 18.0) / 1024.0
                    };
                    bf16::from_f32(value).to_bits().to_le_bytes()
                })
                .collect();
            checkpoint
                .insert(name, safetensors::Dtype::BF16, shape, bytes)
                .unwrap();
        };
        insert(&mut checkpoint, "input_layernorm.weight", &[Width::SIZE], 1);
        insert(
            &mut checkpoint,
            "self_attn.q_proj.weight",
            &[text::QueryWidth::SIZE, Width::SIZE],
            2,
        );
        insert(
            &mut checkpoint,
            "self_attn.k_proj.weight",
            &[text::KvWidth::SIZE, Width::SIZE],
            3,
        );
        insert(
            &mut checkpoint,
            "self_attn.v_proj.weight",
            &[text::KvWidth::SIZE, Width::SIZE],
            4,
        );
        insert(&mut checkpoint, "self_attn.q_norm.weight", &[Head::SIZE], 5);
        insert(&mut checkpoint, "self_attn.k_norm.weight", &[Head::SIZE], 6);
        insert(
            &mut checkpoint,
            "self_attn.o_proj.weight",
            &[Width::SIZE, text::QueryWidth::SIZE],
            7,
        );
        insert(
            &mut checkpoint,
            "post_attention_layernorm.weight",
            &[Width::SIZE],
            8,
        );
        insert(
            &mut checkpoint,
            "mlp.gate_proj.weight",
            &[text::Intermediate::SIZE, Width::SIZE],
            9,
        );
        insert(
            &mut checkpoint,
            "mlp.up_proj.weight",
            &[text::Intermediate::SIZE, Width::SIZE],
            10,
        );
        insert(
            &mut checkpoint,
            "mlp.down_proj.weight",
            &[Width::SIZE, text::Intermediate::SIZE],
            11,
        );

        let mut device = crate::tests::open(run_layer.topology());
        let owned: text::Layer<P, Hbm> =
            Load::load(&mut Context::new(&mut device), &checkpoint).unwrap();
        let borrowed: text::Layer<P, &Hbm> = Load::load(&mut Context::new(None), &owned).unwrap();
        let mask: DiagonalMask = causal::diagonal_mask::<ChunkRows>()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let (mut low, mut high) = (
            Vec::with_capacity(ChunkRows::SIZE * Head::SIZE),
            Vec::with_capacity(ChunkRows::SIZE * Head::SIZE),
        );
        for row in 0..ChunkRows::SIZE {
            let (l, h) = Rotation::<Head>::coefficients(row, 1_000_000.0);
            low.extend(l);
            high.extend(h);
        }
        let rotation = (
            HostTensor::<bf16, m![ChunkRows, Head]>::from_vec(low)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            HostTensor::<bf16, m![ChunkRows, Head]>::from_vec(high)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        );

        let prefix = 77;
        let mut runs = Vec::with_capacity(2);
        for (count, tail_salt) in [(prefix, 1usize), (KeyPanel::SIZE + 1, 13)] {
            let ids = vec![1i32; count];
            let prepared = Prepared::new(&ids, DEFAULT_MAX_TEXT).unwrap();
            let hidden = HostTensor::<bf16, m![ChunkRows, Width]>::from_vec(
                (0..ChunkRows::SIZE * Width::SIZE).map(|at| {
                    let row = at / Width::SIZE;
                    let col = at % Width::SIZE;
                    let salt = if row < prefix { 0 } else { tail_salt };
                    bf16::from_f32((((row * 17 + col * 7 + salt) % 41) as f32 - 20.0) / 16.0)
                }),
            );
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
            let input: HiddenChunk = hidden.to_hbm(&mut device.pdma).await.unwrap();
            let output = launch(
                run_layer,
                (&mut device, &borrowed, &rotation, &mask, &prompt, input),
            )
            .await
            .unwrap()
            .to_host::<m![{ Chips }, ChunkRows, Width]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
            runs.push(output);
        }
        let [short, long]: [Vec<bf16>; 2] = runs.try_into().unwrap();
        let stride = ChunkRows::SIZE * Width::SIZE;
        let mut changed = false;
        for row in 0..prefix {
            for col in 0..Width::SIZE {
                let at = row * Width::SIZE + col;
                let expected = short[at];
                assert!(expected.to_f32().is_finite(), "row {row}, col {col}");
                let input = bf16::from_f32((((row * 17 + col * 7) % 41) as f32 - 20.0) / 16.0);
                if expected.to_bits() != input.to_bits() {
                    changed = true;
                }
                for chip in 0..Chips::SIZE {
                    assert_eq!(
                        short[chip * stride + at].to_bits(),
                        expected.to_bits(),
                        "short chip {chip}, row {row}, col {col}"
                    );
                    assert_eq!(
                        long[chip * stride + at].to_bits(),
                        expected.to_bits(),
                        "prefix mismatch chip {chip}, row {row}, col {col}"
                    );
                }
            }
        }
        assert!(changed, "layer output must differ from its residual input");
    }
}
