//! Two-chip Mistral-7B tensor-parallel decoder adapter.

use super::config_error;
use super::submission::{output_rows, submit_waves};
use super::{
    Batch, CacheSpec, Completion, Decoder, Group, Kind, LayerSet, Limits, Output, Pool,
    Rows as DecoderRows, Staged, Table, Tables as TableCount,
};
use crate::{
    Checkpoint, Function, Load, LoadError, ModelTopology, Submission, Tiling, forward_two,
};
use furiosa_opt_models::load::Context as LoadContext;
use furiosa_opt_models::models::decoder::Config as ModelConfig;
use furiosa_opt_models::models::decoder::attention::{llama, mistral, mistral_7b_tp};
use furiosa_opt_models::models::{Class, Family, Implements};
use furiosa_opt_models::ops::attention::gqa::Read as GqaRead;
use furiosa_opt_models::ops::index::table::BlockIndex;
use furiosa_opt_models::ops::rotary::{PairFrequencies, Rotation};
use furiosa_opt_models::tensor::cache::{Block, Blocks as CacheBlocks};
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_models::tensor::parallel::{Parallel, Parallelism};
use furiosa_opt_std::prelude::*;
use std::collections::HashMap;
use std::convert::Infallible;
use std::future::Future;
use std::io;

axes![BatchRows = 128, CacheWindow = 512];

const LAYERS: usize = mistral_7b_tp::LAYERS;
const CACHE_WINDOW: usize = CacheWindow::SIZE;
const BLOCKS_PER_WINDOW: usize = CACHE_WINDOW / Block::SIZE;
const BLOCK_STRIDE: usize =
    CacheBlocks::<LocalKv, mistral::Head, bf16, Chip>::BLOCK_STRIDE as usize;
const ROW_STRIDE: usize = CacheBlocks::<LocalKv, mistral::Head, bf16, Chip>::ROW_STRIDE as usize;
const COMPILED_CONTEXT: usize = mistral::Windows::SIZE * CACHE_WINDOW;
const _: () = assert!(CACHE_WINDOW % Block::SIZE == 0);
const _: () = assert!(BLOCKS_PER_WINDOW == BlockIndex::SIZE);

type Tables = TableCount<BatchRows, mistral::Windows>;

type Chip = <Parallel<2> as Parallelism>::Chip;
type ChipAxis = furiosa_opt_models::tensor::parallel::Shard<2>;
type LocalKv = <Parallel<2> as Parallelism>::Local<mistral::Heads>;
type LayerCache = CacheBlocks<LocalKv, mistral::Head, bf16, Chip>;
type LayerCaches = [LayerCache; LAYERS];
type WindowAxis = mistral::Windows;
type HeadAxis = mistral::Head;
type Vocabulary = m![{ Symbol<llama::MistralVocabulary> }];
type RowRotation = Rotation<mistral::Head, Chip>;
type AttentionRead = GqaRead<mistral::Windows, Chip>;
type AttentionContext = furiosa_opt_models::modules::attention::Context<
    RowRotation,
    HbmTensor<i32, Chip, m![1]>,
    AttentionRead,
>;

const TP2: ModelTopology = match ModelTopology::new(2, 1) {
    Ok(topology) => topology,
    Err(_) => panic!("TP2 topology is valid"),
};

/// A loaded TP2 Mistral model with checkpoint-bound rotary frequencies.
pub(crate) struct TpDecoder {
    call: mistral_7b_tp::Call,
    frequencies: PairFrequencies<mistral::Head>,
    max_positions: usize,
}

impl Implements for TpDecoder {
    const SIZE: &'static str = <mistral_7b_tp::Call as Implements>::SIZE;
    const CLASS: Class = <mistral_7b_tp::Call as Implements>::CLASS;

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        <mistral_7b_tp::Call as Implements>::scope(source)
    }
}

impl<'a> Load<&'a Checkpoint> for TpDecoder {
    fn load(context: &mut LoadContext<'_>, checkpoint: &'a Checkpoint) -> Result<Self, LoadError> {
        let config =
            <mistral_7b_tp::Config as Family>::parse(checkpoint.config()).map_err(config_error)?;
        let (max_positions, _) = ModelConfig::rotary(&config);
        let frequencies = ModelConfig::frequencies(&config).map_err(config_error)?;
        let call = mistral_7b_tp::Call::load(context, checkpoint)?;
        Ok(Self {
            call,
            frequencies,
            max_positions,
        })
    }
}

impl Decoder for TpDecoder {
    const OUTPUT: Output = Output::Logits;
    const OUTPUT_WIDTH: Option<usize> = Some(llama::MistralVocabulary::SIZE);
    const LAYERS: usize = LAYERS;
    const CHIPS: usize = 2;
    const TOPOLOGIES: &'static [ModelTopology] = &[TP2];
    const DEFAULT_TOPOLOGY: bool = false;

    type Output = DecoderRows<bf16, Vocabulary>;
    type Layers = LayerCaches;
    type Adapter = Infallible;

    fn limits(&self, _: Tiling) -> Limits {
        Limits {
            window: self.max_positions.min(COMPILED_CONTEXT),
            rows: BatchRows::SIZE,
            prompt_slots: None,
            cache: CacheSpec {
                pools: vec![Pool {
                    block: Block::SIZE,
                    bytes: BLOCK_STRIDE,
                }],
                groups: vec![Group {
                    pool: 0,
                    layers: LayerSet::contiguous(0..LAYERS),
                    kind: Kind::Paged { window: None },
                }],
            },
            adapters: 0,
            input_override_width: None,
            stage_input_width: None,
        }
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers> {
        let layers = storage
            .iter()
            .map(|layer| {
                let layer = layer.alias(..).map_err(io::Error::other)?;
                LayerCache::from_buffers([layer])
            })
            .collect::<io::Result<Vec<_>>>()?;
        layers.try_into().map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("TP2 Mistral cache must contain exactly {LAYERS} layer buffers"),
            )
        })
    }

    fn call_tracked(
        &self,
        device: &mut Device,
        layers: &mut Self::Layers,
        batch: Batch<'_, Self::Adapter>,
        _: Tiling,
    ) -> impl Future<Output = io::Result<Submission<Self::Output>>> + Send {
        async move { self.execute(device, layers, &batch).await }
    }
}

/// Host plan for one decoder call, before any metadata transfer starts.
struct CallPlan {
    waves: Vec<Vec<usize>>,
    slots: Vec<i32>,
    blocks: Vec<i32>,
    lengths: Vec<i32>,
    rest: Vec<i32>,
    bias: Vec<f32>,
    rotation_low: Vec<bf16>,
    rotation_high: Vec<bf16>,
}

impl CallPlan {
    fn new(decoder: &TpDecoder, batch: &Batch<'_, Infallible>) -> io::Result<Self> {
        let (segments, history) = batch.row_segments(0);
        let mut plan = Self {
            waves: Vec::new(),
            slots: Vec::with_capacity(segments.len()),
            blocks: Vec::with_capacity(segments.len() * mistral::Windows::SIZE * BlockIndex::SIZE),
            lengths: Vec::with_capacity(segments.len() * mistral::Windows::SIZE),
            rest: Vec::with_capacity(segments.len()),
            bias: Vec::with_capacity(segments.len() * mistral::Windows::SIZE * CACHE_WINDOW),
            rotation_low: Vec::with_capacity(segments.len() * mistral::Head::SIZE),
            rotation_high: Vec::with_capacity(segments.len() * mistral::Head::SIZE),
        };
        let mut depths = HashMap::<usize, usize>::new();
        for (expected_row, [raw_row, count, raw_position, raw_history, raw_blocks]) in
            segments.iter().enumerate()
        {
            if usize::try_from(*raw_row).map_err(io::Error::other)? != expected_row || *count != 1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Mistral batch rows are not single-token rows in call order",
                ));
            }
            let position = usize::try_from(*raw_position).map_err(io::Error::other)?;
            let history_start = usize::try_from(*raw_history).map_err(io::Error::other)?;
            let block_count = usize::try_from(*raw_blocks).map_err(io::Error::other)?;
            let depth = depths.entry(history_start).or_default();
            if plan.waves.len() <= *depth {
                plan.waves.resize_with(*depth + 1, Vec::new);
            }
            plan.waves[*depth].push(expected_row);
            *depth += 1;
            decoder.plan_row(position, history_start, block_count, history, &mut plan)?;
        }
        plan.bias
            .resize(BatchRows::SIZE * mistral::Windows::SIZE * CACHE_WINDOW, 0.0);
        plan.rotation_low
            .resize(BatchRows::SIZE * mistral::Head::SIZE, bf16::from_f32(0.0));
        plan.rotation_high
            .resize(BatchRows::SIZE * mistral::Head::SIZE, bf16::from_f32(0.0));
        if plan.waves.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Mistral call has no rows",
            ));
        }
        Ok(plan)
    }
}

/// Rows with same prompt depth run together; next depth waits for their cache writes.
struct ExecutionPlan {
    waves: Vec<Vec<usize>>,
}

/// Uploaded tokens and model-specific cache operands for one call.
struct CallOperands {
    rows: usize,
    staged: Staged<BatchRows, Tables, Chip>,
    slots: HbmBuffer,
    blocks: HbmBuffer,
    lengths: HbmBuffer,
    rest: HbmBuffer,
    bias: HbmBuffer,
    rotation_low: HbmBuffer,
    rotation_high: HbmBuffer,
}

impl CallOperands {
    async fn stage(
        device: &mut Device,
        batch: &Batch<'_, Infallible>,
        plan: CallPlan,
    ) -> io::Result<(ExecutionPlan, Self)> {
        let CallPlan {
            waves,
            slots,
            blocks,
            lengths,
            rest,
            bias,
            rotation_low,
            rotation_high,
        } = plan;
        let rows = slots.len();
        let reads = vec![
            (slots, BatchRows::SIZE),
            (
                blocks,
                BatchRows::SIZE * mistral::Windows::SIZE * BlockIndex::SIZE,
            ),
            (lengths, BatchRows::SIZE * mistral::Windows::SIZE),
            (rest, BatchRows::SIZE),
        ];
        let (staged, views) = batch
            .stage::<BatchRows, Tables, Chip>(device, &reads, (0, Table::Blocks))
            .await?;
        let [slots, blocks, lengths, rest] = views.try_into().map_err(|_| {
            io::Error::other("TP2 Mistral staging returned an incomplete operand set")
        })?;
        let bias = HostTensor::<f32, m![ChipAxis, BatchRows, WindowAxis, CacheWindow]>::from_vec(
            bias.repeat(Chip::SIZE),
        )
        .to_hbm::<Chip, m![BatchRows, WindowAxis, CacheWindow]>(&mut device.pdma)
        .await
        .map_err(io::Error::other)?
        .into_buffer();
        let rotation_low = HostTensor::<bf16, m![ChipAxis, BatchRows, HeadAxis]>::from_vec(
            rotation_low.repeat(Chip::SIZE),
        )
        .to_hbm::<Chip, m![BatchRows, HeadAxis]>(&mut device.pdma)
        .await
        .map_err(io::Error::other)?
        .into_buffer();
        let rotation_high = HostTensor::<bf16, m![ChipAxis, BatchRows, HeadAxis]>::from_vec(
            rotation_high.repeat(Chip::SIZE),
        )
        .to_hbm::<Chip, m![BatchRows, HeadAxis]>(&mut device.pdma)
        .await
        .map_err(io::Error::other)?
        .into_buffer();
        Ok((
            ExecutionPlan { waves },
            Self {
                rows,
                staged,
                slots,
                blocks,
                lengths,
                rest,
                bias,
                rotation_low,
                rotation_high,
            },
        ))
    }

    fn token(&self, row: usize) -> io::Result<HbmTensor<i32, Chip, m![1]>> {
        alias(&self.staged.tokens, self.range(row, size_of::<i32>())?)
    }

    fn contexts(&self, row: usize) -> io::Result<[AttentionContext; LAYERS]> {
        (0..LAYERS)
            .map(|_| self.context(row))
            .collect::<io::Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| io::Error::other("TP2 Mistral context count differs from layer count"))
    }

    fn context(&self, row: usize) -> io::Result<AttentionContext> {
        let rotation_range = self.range(row, mistral::Head::SIZE * size_of::<bf16>())?;
        let read = AttentionRead {
            blocks: alias(
                &self.blocks,
                self.range(
                    row,
                    mistral::Windows::SIZE * BlockIndex::SIZE * size_of::<i32>(),
                )?,
            )?,
            lengths: alias(
                &self.lengths,
                self.range(row, mistral::Windows::SIZE * size_of::<i32>())?,
            )?,
            bias: alias(
                &self.bias,
                self.range(
                    row,
                    mistral::Windows::SIZE * CACHE_WINDOW * size_of::<f32>(),
                )?,
            )?,
            rest: alias(&self.rest, self.range(row, size_of::<i32>())?)?,
        };
        Ok(furiosa_opt_models::modules::attention::Context {
            positions: RowRotation {
                low: alias(&self.rotation_low, rotation_range.clone())?,
                high: alias(&self.rotation_high, rotation_range)?,
            },
            write: alias(&self.slots, self.range(row, size_of::<i32>())?)?,
            read,
        })
    }

    fn range(&self, row: usize, bytes: usize) -> io::Result<std::ops::Range<usize>> {
        let start = row
            .checked_mul(bytes)
            .filter(|_| row < self.rows)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "Mistral row is out of range")
            })?;
        let end = start
            .checked_add(bytes)
            .ok_or_else(|| io::Error::other("Mistral operand range overflows"))?;
        Ok(start..end)
    }
}

impl TpDecoder {
    async fn execute(
        &self,
        device: &mut Device,
        layers: &mut LayerCaches,
        batch: &Batch<'_, Infallible>,
    ) -> io::Result<Submission<DecoderRows<bf16, Vocabulary>>> {
        let kept = batch.kept().to_vec();
        let (plan, operands) =
            CallOperands::stage(device, batch, CallPlan::new(self, batch)?).await?;
        let row_bytes = DecoderRows::<bf16, Vocabulary>::bytes();
        let output_capacity = operands.rows.max(1);
        let output_buffer =
            HbmBuffer::alloc(device, output_capacity * row_bytes).map_err(io::Error::other)?;
        let output_rows = output_rows(&kept, operands.rows, "Mistral")?;
        let output = DecoderRows::new(&output_buffer, 0..kept.len())?;
        let output_lease = output_buffer.alias(..).map_err(io::Error::other)?;

        submit_waves(
            plan.waves,
            output,
            (operands, output_lease),
            |(operands, output_lease), row| {
                self.submit_row(
                    device,
                    layers,
                    operands,
                    row,
                    output_rows[row] * row_bytes,
                    output_lease,
                )
            },
        )
        .await
    }

    fn submit_row(
        &self,
        device: &mut Device,
        layers: &mut LayerCaches,
        operands: &CallOperands,
        row: usize,
        output_start: usize,
        output_buffer: &HbmBuffer,
    ) -> io::Result<Completion> {
        let token = operands.token(row)?;
        let contexts = operands.contexts(row)?;
        let mut input: mistral::Context<'_, bf16, LAYERS, Parallel<2>> =
            (token, (&mut *layers, contexts));
        let row_bytes = DecoderRows::<bf16, Vocabulary>::bytes();
        let mut output =
            alias::<bf16, Chip, Vocabulary>(output_buffer, output_start..output_start + row_bytes)?;
        let mut state = ();
        Function::new(&self.call, forward_two).forward_into_tracked(
            device,
            (),
            &mut state,
            &mut input,
            &mut output,
        )
    }

    fn plan_row(
        &self,
        position: usize,
        history_start: usize,
        block_count: usize,
        history: &[i32],
        plan: &mut CallPlan,
    ) -> io::Result<()> {
        let end = position
            .checked_add(1)
            .ok_or_else(|| io::Error::other("Mistral position overflows"))?;
        let required_blocks = end.div_ceil(Block::SIZE);
        let table_end = history_start
            .checked_add(block_count)
            .filter(|&end| end <= history.len())
            .ok_or_else(|| io::Error::other("Mistral history table is incomplete"))?;
        let request_blocks = &history[history_start..table_end];
        if block_count < required_blocks || position >= self.max_positions.min(COMPILED_CONTEXT) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Mistral row exceeds its checkpoint or compiled context",
            ));
        }
        let block_id =
            usize::try_from(request_blocks[position / Block::SIZE]).map_err(io::Error::other)?;
        let slot = block_id
            .checked_mul(BLOCK_STRIDE)
            .and_then(|slot| slot.checked_add((position % Block::SIZE).checked_mul(ROW_STRIDE)?))
            .and_then(|slot| i32::try_from(slot).ok())
            .ok_or_else(|| io::Error::other("Mistral cache slot exceeds I32"))?;
        plan.slots.push(slot);

        let visible_windows = end.div_ceil(CACHE_WINDOW);
        plan.rest
            .push(i32::try_from(visible_windows - 1).map_err(io::Error::other)?);
        for window in 0..mistral::Windows::SIZE {
            let first_block = window * BLOCKS_PER_WINDOW;
            let visible_tokens = end.saturating_sub(window * CACHE_WINDOW).min(CACHE_WINDOW);
            let visible_blocks = visible_tokens.div_ceil(Block::SIZE);
            plan.lengths
                .push(i32::try_from(visible_blocks).map_err(io::Error::other)?);
            let padded_id = visible_blocks
                .checked_sub(1)
                .and_then(|at| request_blocks.get(first_block + at))
                .copied()
                .unwrap_or(0);
            for block in 0..BlockIndex::SIZE {
                let id = if block < visible_blocks {
                    request_blocks
                        .get(first_block + block)
                        .copied()
                        .unwrap_or(padded_id)
                } else {
                    padded_id
                };
                let offset = usize::try_from(id)
                    .map_err(io::Error::other)?
                    .checked_mul(BLOCK_STRIDE)
                    .and_then(|offset| i32::try_from(offset).ok())
                    .ok_or_else(|| io::Error::other("Mistral cache block exceeds I32"))?;
                plan.blocks.push(offset);
            }
            plan.bias.extend((0..CACHE_WINDOW).map(|token| {
                if token < visible_tokens {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            }));
        }

        self.rotary_row(position, &mut plan.rotation_low, &mut plan.rotation_high);
        Ok(())
    }

    fn rotary_row(&self, position: usize, low: &mut Vec<bf16>, high: &mut Vec<bf16>) {
        let half = mistral::Head::SIZE / 2;
        let position = position as f32;
        let amplitude = f64::from(self.frequencies.amplitude());
        for coordinate in 0..mistral::Head::SIZE {
            let angle = f64::from(position * self.frequencies.pairs()[coordinate % half]);
            let (sine, cosine) = angle.sin_cos();
            if coordinate < half {
                low.push(bf16::from_f32((cosine * amplitude) as f32));
                high.push(bf16::from_f32((-sine * amplitude) as f32));
            } else {
                low.push(bf16::from_f32((sine * amplitude) as f32));
                high.push(bf16::from_f32((cosine * amplitude) as f32));
            }
        }
    }
}

fn _type_contracts() {
    fn loads<T: for<'a> Load<&'a Checkpoint>>() {}
    fn decoder<T: Decoder<Output = DecoderRows<bf16, Vocabulary>>>() {}

    loads::<TpDecoder>();
    decoder::<TpDecoder>();
}
