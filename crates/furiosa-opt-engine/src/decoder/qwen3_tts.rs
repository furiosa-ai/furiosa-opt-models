//! The Qwen3-TTS code predictor gathers a frame's previous codes before its decoder launch.

use super::{Batch, Limits, Model, Output, RowBytes, Rows, TablePlacement, TableRow};
use crate::AsyncModule;
use crate::function::{Function, forward, forward_pe4};
use crate::weights::Weights;
use furiosa_opt_models::Then;
use furiosa_opt_models::load::{Checkpoint, Context, Load, LoadError, Named};
use furiosa_opt_models::models::decoder::attention::{self, Geometry, qwen3_tts};
use furiosa_opt_models::models::decoder::{form, launch};
use furiosa_opt_models::models::{Class, Implements};
use furiosa_opt_models::modules::language::Backbone;
use furiosa_opt_models::ops::attention::full::paged::{Tiling, chunks::Masks};
use furiosa_opt_models::ops::index::copy as ops_copy;
use furiosa_opt_models::ops::index::{
    copy,
    gather::{self, Gather},
    table::ByteOffset,
};
use furiosa_opt_models::ops::linear::Unrounded;
use furiosa_opt_models::ops::linear::affine::Affine;
use furiosa_opt_models::specialize::attention::Decode;
use furiosa_opt_models::tensor::axis::{self, Sixteen};
use furiosa_opt_models::tensor::cache::{Block, Blocks};
use furiosa_opt_models::tensor::mapping::Packets;
use furiosa_opt_models::tensor::memory::{Hbm, alias};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::{AxisName, *};
use std::io;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, OnceLock};

type Predictor = qwen3_tts::Predictor<"1.7B">;
type Base = launch::Base<Predictor, form::Affine>;
type ModelTree = qwen3_tts::CodePredictor<Predictor, form::Affine>;
type Hidden = <Predictor as Geometry>::Hidden;
type Text = qwen3_tts::Text;
type ProjectionRows = axis::Rows<128>;
type Talker = qwen3_tts::Talker<"1.7B">;
type TalkerBase = launch::Base<Talker, form::Affine>;
type TalkerModel = qwen3_tts::ForConditionalGeneration<Talker, form::Affine>;
type FastPredictorModel = qwen3_tts::predictor::FastPredictor;
pub(crate) type SpeakerModel = qwen3_tts::Speaker<TalkerModel, FastPredictorModel>;
type TalkerHidden = <Talker as Geometry>::Hidden;
type TalkerVocabulary = <Talker as Geometry>::Vocabulary;
type Picks16 = axis::Rows<{ Block::SIZE * 16 }>;
type Picks32 = axis::Rows<{ TalkBatch32::SIZE * 16 }>;
type Picks128 = axis::Rows<{ ProjectionRows::SIZE * 16 }>;
type Spoken = qwen3_tts::Text;
type TtsTextWidth = qwen3_tts::TextWidth;
type TtsTextInner = qwen3_tts::TextInner;
type TtsTextVocabulary = qwen3_tts::TextVocabulary;
type TtsCodecRows = qwen3_tts::CodecRows;
type PredBatch = qwen3_tts::predictor::PredBatch;
type PredHidden = qwen3_tts::predictor::PredHidden;
type ProjectedRows = qwen3_tts::predictor::ProjectedRows;
type HalfBatch = qwen3_tts::predictor::HalfBatch;
type Steps15 = qwen3_tts::predictor::Steps15;
type TopK50 = qwen3_tts::predictor::TopK50;
type PredKv = qwen3_tts::predictor::PredKv;
type TalkKv = qwen3_tts::talker::TalkKv;
type TalkBatch = qwen3_tts::talker::TalkBatch;
type PrefillQBatch = qwen3_tts::talker::PrefillQBatch;
type PrefillRows = qwen3_tts::talker::PrefillRows;
type PrefillRows256 = qwen3_tts::talker::PrefillRows256;
type TalkKvHeads = qwen3_tts::talker::TalkKvHeads;
type TalkKvCap = qwen3_tts::talker::TalkKvCap;
type KvChunk = qwen3_tts::talker::KvChunk;
type MaxKvChunks = qwen3_tts::talker::MaxKvChunks;
type TalkHead = furiosa_opt_models::models::decoder::attention::Head;
type TalkHiddenAxis = qwen3_tts::talker::TalkHidden;
type PredBatch32 = qwen3_tts::pe4::predictor::PredBatch32;
type PredLanes8 = qwen3_tts::pe4::predictor::Lanes8;
type FirstLanes8 = qwen3_tts::pe4::ops::Lanes8;
type Talked = qwen3_tts::Talked;
type TalkKvPe4 = qwen3_tts::pe4::talker::TalkKvPe4;
type TalkBatch32 = qwen3_tts::pe4::talker::TalkBatch32;
type PrefillQBatch32 = qwen3_tts::pe4::talker::PrefillQBatch32;
type PrefillRows64 = qwen3_tts::pe4::talker::PrefillRows64;
type PrefillRows96 = qwen3_tts::pe4::talker::PrefillRows96;
type PrefillRows128 = qwen3_tts::pe4::talker::PrefillRows128;
type PrefillRows160 = qwen3_tts::pe4::talker::PrefillRows160;
type PrefillRows192 = qwen3_tts::pe4::talker::PrefillRows192;
type TalkHiddenPe4 = qwen3_tts::pe4::talker::TalkHidden;
type TalkKvHeadsPe4 = qwen3_tts::pe4::talker::TalkKvHeads;
type TalkKvCapPe4 = qwen3_tts::pe4::talker::TalkKvCap;
type KvChunkPe4 = qwen3_tts::pe4::talker::KvChunk;
type MaxKvChunksPe4 = qwen3_tts::pe4::talker::MaxKvChunks;

/// The code predictor and an alias of its otherwise unused token table.
pub struct CodePredictor {
    model: ModelTree,
    table: HbmBuffer,
    last: Mutex<Option<Rows<bf16, Symbol<Hidden>>>>,
}

/// Retain another owner of the table buffer so a call can write projected rows into it.
fn shared_table(model: Base) -> (Base, HbmBuffer) {
    let attention::Model {
        size,
        form,
        body:
            Then(
                Backbone {
                    embedding: Named(table),
                    body,
                },
                norm,
            ),
        rotary_emb,
    } = model;
    let (table, storage) = table
        .shared()
        .unwrap_or_else(|_| unreachable!("a buffer aliases itself"));
    let model = attention::Model {
        size,
        form,
        body: Then(
            Backbone {
                embedding: Named(table),
                body,
            },
            norm,
        ),
        rotary_emb,
    };
    (model, storage)
}

fn shared_talker_table(model: TalkerBase) -> (TalkerBase, HbmBuffer) {
    let attention::Model {
        size,
        form,
        body:
            Then(
                Backbone {
                    embedding: Named(table),
                    body,
                },
                norm,
            ),
        rotary_emb,
    } = model;
    let (table, storage) = table
        .shared()
        .unwrap_or_else(|_| unreachable!("a buffer aliases itself"));
    let model = attention::Model {
        size,
        form,
        body: Then(
            Backbone {
                embedding: Named(table),
                body,
            },
            norm,
        ),
        rotary_emb,
    };
    (model, storage)
}

impl CodePredictor {
    /// Wrap a loaded code predictor weight tree for serving calls.
    pub fn from_model(mut model: ModelTree) -> Self {
        let (base, table) = shared_table(model.model);
        model.model = base;
        Self {
            model,
            table,
            last: Mutex::new(None),
        }
    }
}

impl Implements for CodePredictor {
    const SIZE: &'static str = <ModelTree as Implements>::SIZE;
    const CLASS: Class = <ModelTree as Implements>::CLASS;

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        ModelTree::scope(source)
    }
}

impl<'a> Load<&'a Checkpoint> for CodePredictor {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        ModelTree::load(context, from).map(Self::from_model)
    }
}

impl Model for CodePredictor {
    const OUTPUT: Output = Output::Tokens;
    type Output = Rows<i32, m![1]>;
    type Layers = Blocks<attention::KvHeads, attention::Head>;
    type Adapter = <Base as Model>::Adapter;

    fn limits(tiling: Tiling) -> Limits {
        let mut limits = <Base as Model>::limits(tiling);
        limits.adapters = 0;
        limits.overrides = Text::SIZE;
        limits
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers> {
        <Base as Model>::layers(storage)
    }

    fn call(
        &self,
        device: &mut Device,
        layers: &mut Self::Layers,
        batch: Batch<'_, Self::Adapter>,
        tiling: Tiling,
    ) -> impl Future<Output = io::Result<Self::Output>> + Send {
        let this = self;
        async move {
            let unsupported = |message| io::Error::new(io::ErrorKind::Unsupported, message);
            let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
            let other = io::Error::other;
            let positions = batch.positions();
            if positions.len() > ProjectionRows::SIZE {
                return Err(invalid(
                    "a predictor call has more rows than its projection tile",
                ));
            }
            let mut steps = batch.kept().iter().map(|&row| positions[row]);
            let step = steps.next().unwrap_or(1);
            if steps.any(|other| other != step) {
                return Err(unsupported(
                    "the kept rows of a predictor call share one position",
                ));
            }
            if !(1..=qwen3_tts::GROUPS).contains(&step) {
                return Err(invalid(
                    "a kept row picks an entry of a later codebook, at 1 to 15",
                ));
            }
            if positions
                .iter()
                .any(|&position| position > qwen3_tts::GROUPS)
            {
                return Err(invalid("a frame's sequence holds 16 rows"));
            }

            let text_bytes = Rows::<bf16, Symbol<Text>>::bytes();
            let inputs =
                HbmBuffer::alloc(device, ProjectionRows::SIZE * text_bytes).map_err(other)?;
            let input_row = |buffer: &HbmBuffer, at: usize| {
                buffer
                    .alias(at * text_bytes..(at + 1) * text_bytes)
                    .map_err(io::Error::other)
            };
            let mut given = vec![false; positions.len()];
            let mut pairs = Vec::new();
            for (rows, values) in batch.overrides() {
                for (at, call) in rows.enumerate() {
                    given[call] = true;
                    pairs.push((input_row(values, at)?, input_row(&inputs, call)?));
                }
            }
            if positions
                .iter()
                .zip(&given)
                .any(|(&position, &given)| position == 0 && !given)
            {
                return Err(invalid(
                    "a frame's first row is the talker's hidden row, an override",
                ));
            }

            let lanes = <axis::Lanes<ProjectionRows> as AxisName>::SIZE;
            let word = Rows::<i32, m![1]>::bytes();
            let ids_bytes = HbmTensor::<i32, Chip, Packets<ProjectionRows>>::size();
            for table in 1..=qwen3_tts::GROUPS {
                let rows: Vec<usize> = (0..positions.len())
                    .filter(|&call| !given[call] && positions[call] == table)
                    .collect();
                if rows.is_empty() {
                    continue;
                }
                let zeros = vec![0; ids_bytes];
                let ids = HostBufferSlice::from(&zeros[..])
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(other)?;
                let mut tokens = rows
                    .iter()
                    .enumerate()
                    .map(|(at, &call)| {
                        let at = (at / lanes) * 8 + at % lanes;
                        Ok((
                            batch.token(call)?,
                            ids.alias(at * word..(at + 1) * word).map_err(other)?,
                        ))
                    })
                    .collect::<io::Result<Vec<_>>>()?;
                copy(device, tokens.iter_mut().map(|(from, to)| (&*from, to)))?;
                let ids: HbmTensor<i32, Chip, Packets<ProjectionRows>> = alias(&ids, ..)?;
                let offsets: HbmTensor<i32, Chip, m![ProjectionRows]> = Function::new(
                    &ByteOffset::<bf16, m![Text], m![ProjectionRows]>::default(),
                    forward,
                )
                .forward(device, (), &mut (), &ids)
                .await?;
                let values = if table == 1 {
                    Function::new(&Gather, forward)
                        .forward(device, (), &mut (), (&this.model.talker_table, &offsets))
                        .await?
                } else {
                    Function::new(&Gather, forward)
                        .forward(
                            device,
                            (),
                            &mut (),
                            (&this.model.tables[table - 2], &offsets),
                        )
                        .await?
                };
                let values = values.into_buffer();
                for (at, &call) in rows.iter().enumerate() {
                    pairs.push((input_row(&values, at)?, input_row(&inputs, call)?));
                }
            }
            copy(device, pairs.iter_mut().map(|(from, to)| (&*from, to)))?;

            let inputs: HbmTensor<bf16, Chip, m![ProjectionRows, Text]> = alias(&inputs, ..)?;
            let projection = &this.model.small_to_mtp_projection;
            let projection = Affine::new(&projection.weight, &projection.bias);
            let projected: HbmTensor<bf16, Chip, m![ProjectionRows, Hidden]> =
                Function::new(&projection, forward)
                    .forward(device, (), &mut (), &inputs)
                    .await?;
            let first = qwen3_tts::PROJECTED;
            let width = Rows::<bf16, Symbol<Hidden>>::bytes();
            let live = positions.len();
            let mut placed = this
                .table
                .alias(first * width..(first + live) * width)
                .map_err(other)?;
            let projected = projected.into_buffer();
            let projected = projected.alias(..live * width).map_err(other)?;
            copy(device, [(&projected, &mut placed)])?;

            let batch = batch.named(device, first).await?;
            let hidden =
                <Base as Model>::call(&this.model.model, device, layers, batch, tiling).await?;
            let retained = hidden.buffer().alias(..).map_err(other)?;
            let saved = Rows::new(&retained, 0..hidden.len())?;
            *this
                .last
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(saved);
            if hidden.len() == 0 {
                return Rows::new(hidden.buffer(), 0..0);
            }
            let bytes = Rows::<bf16, Symbol<Hidden>>::bytes();
            let views: gather::RowStorage<Hidden, bf16> = (0..hidden.len())
                .map(|row| alias(hidden.buffer(), row * bytes..(row + 1) * bytes))
                .collect::<io::Result<_>>()?;
            let mut rows =
                gather::Rows::<bf16, Hidden, <Predictor as Decode>::Rows>::new(device, &views)
                    .await?;
            let tokens = Function::new(&this.model.lm_head[step - 1], forward)
                .forward(device, (), &mut (), &mut rows)
                .await?;
            Rows::new(&tokens.into_buffer(), 0..hidden.len())
        }
    }
}

/// `tensor`, and a second owner of its storage.
fn second_owner<E: M>(tensor: HbmTensor<bf16, Chip, E>) -> (HbmTensor<bf16, Chip, E>, HbmBuffer) {
    let buffer = tensor.into_buffer();
    let second = buffer
        .alias(..)
        .unwrap_or_else(|_| unreachable!("a buffer aliases itself"));
    let tensor = alias(&buffer, ..).unwrap_or_else(|_| unreachable!("a buffer is its own tensor"));
    (tensor, second)
}

struct CachedSampling {
    key: (u32, usize, u32),
    inv_temp: HbmTensor<f32, Chip, m![1]>,
    top_p: HbmTensor<f32, Chip, m![1]>,
    k_steps: HbmTensor<i32, Chip, m![1]>,
    apply_top_p: HbmTensor<i32, Chip, m![1]>,
    k_mask: HbmTensor<f32, Chip, m![TopK50, 1 # 8]>,
    live_dummy: HbmTensor<i32, Chip, m![1]>,
    live_waves: [HbmTensor<i32, Chip, m![1]>; 4],
}

struct CachedFirstSampling {
    key: (u32, usize, u32),
    inv_temp: HbmTensor<f32, Chip, m![1 # 8]>,
    rp_pos_delta: HbmTensor<f32, Chip, m![1 # 8]>,
    rp_neg_delta: HbmTensor<f32, Chip, m![1 # 8]>,
    k_steps: HbmTensor<i32, Chip, m![1]>,
    max_lt: HbmTensor<i32, Chip, m![1 # 8]>,
}

struct FirstSamplerState {
    ranks: HbmTensor<i32, Chip, m![Talked]>,
    salts: HbmTensor<i32, Chip, m![Talked]>,
    seen_mask: HbmBuffer,
    zero_seen_row: HbmBuffer,
    eos_one_hot: Mutex<Option<(usize, HbmBuffer)>>,
}

struct FrameRowsCodesState {
    group_bases: HbmTensor<i32, Chip, m![Sixteen, 1 # 8]>,
    group_max: HbmTensor<i32, Chip, m![Sixteen, 1 # 8]>,
}

struct StepScratchPe4 {
    h_norm: HbmBuffer,
    logits: HbmBuffer,
    codes_2k: HbmBuffer,
    next_texts: HbmBuffer,
}

enum TalkKvState {
    Pe8(TalkKv),
    Pe4(TalkKvPe4),
}

enum PredKvState {
    Pe8(PredKv),
}

struct PagedTalkerState {
    talker: TalkerBase,
    table: HbmBuffer,
    head: furiosa_opt_models::models::decoder::attention::qwen3::LmHead<Talker, Hbm>,
}

/// Qwen3-TTS's composed talker and single-launch fast code predictor as a serving decoder.
pub struct Speaking {
    paged: Option<PagedTalkerState>,
    fast_talker: qwen3_tts::FastTalkerVariant,
    talk_kv: Mutex<Option<TalkKvState>>,
    talk_decode_staging: OnceLock<HbmBuffer>,
    talk_prefill_staging: OnceLock<HbmBuffer>,
    talk_mixed_staging: OnceLock<HbmBuffer>,
    talk_i32_scalars: OnceLock<Vec<HbmBuffer>>,
    talk_hidden_staging: OnceLock<HbmBuffer>,
    first_sampler_state: OnceLock<FirstSamplerState>,
    first_sampling: Mutex<Option<CachedFirstSampling>>,
    frame_rows_codes_state: OnceLock<FrameRowsCodesState>,
    step_scratch: OnceLock<StepScratchPe4>,
    predictor: qwen3_tts::FastPredictorVariant<FastPredictorModel>,
    codecs_buf: HbmBuffer,
    projected_table: OnceLock<HbmTensor<bf16, Chip, m![ProjectedRows, PredHidden]>>,
    step_bases: OnceLock<Slice<HbmTensor<i32, Chip, m![1]>>>,
    pred_kv: Mutex<Option<PredKvState>>,
    pred_sampling: Mutex<Option<CachedSampling>>,
    pred_input_staging: OnceLock<HbmBuffer>,
    head_staging: OnceLock<HbmBuffer>,
    text_staging: OnceLock<HbmBuffer>,
    add_lhs_buf: OnceLock<HbmBuffer>,
    add_rhs_buf: OnceLock<HbmBuffer>,
    add_out_buf: OnceLock<HbmBuffer>,
    zeros_tile: OnceLock<HbmBuffer>,
    masks: OnceLock<Masks<<Talker as Decode>::Windows>>,
    embeddings: qwen3_tts::Embeddings,
    identity: Arc<()>,
    last: Mutex<Option<Rows<bf16, Symbol<TalkerHidden>>>>,
}

/// The hidden rows used by one talker call, carried alongside that call's score tensor.
pub struct PreparedFrames {
    hidden: Mutex<Option<Rows<bf16, Symbol<TalkerHidden>>>>,
    owner: Arc<()>,
}

/// A talker call's scores and the per-call state needed to finish its frames.
pub struct SpeakingOutput {
    scores: Rows<f32, m![TalkerVocabulary]>,
    prepared: Arc<PreparedFrames>,
}

impl TryFrom<SpeakingOutput> for super::HbmTensor {
    type Error = io::Error;

    fn try_from(output: SpeakingOutput) -> io::Result<Self> {
        let mut tensor = Self::try_from(output.scores)?;
        tensor.opaque = Some(output.prepared);
        Ok(tensor)
    }
}

impl Speaking {
    /// Wrap a loaded speaker weight tree for serving calls.
    pub fn from_model(model: SpeakerModel) -> Self {
        let qwen3_tts::Speaker {
            talker,
            fast_talker,
            predictor,
            mut embeddings,
        } = model;
        let paged = talker.map(|t| {
            let qwen3_tts::Conditional {
                model: talker_model,
                codec_head,
                ..
            } = t;
            let (talker_model, talker_table) = shared_talker_table(talker_model);
            PagedTalkerState {
                talker: talker_model,
                table: talker_table,
                head: codec_head,
            }
        });
        let (codecs_tensor, codecs_buf) = second_owner(embeddings.codecs);
        embeddings.codecs = codecs_tensor;
        Self {
            paged,
            fast_talker,
            talk_kv: Mutex::new(None),
            talk_decode_staging: OnceLock::new(),
            talk_prefill_staging: OnceLock::new(),
            talk_mixed_staging: OnceLock::new(),
            talk_i32_scalars: OnceLock::new(),
            talk_hidden_staging: OnceLock::new(),
            first_sampler_state: OnceLock::new(),
            first_sampling: Mutex::new(None),
            frame_rows_codes_state: OnceLock::new(),
            step_scratch: OnceLock::new(),
            predictor,
            codecs_buf,
            projected_table: OnceLock::new(),
            step_bases: OnceLock::new(),
            pred_kv: Mutex::new(None),
            pred_sampling: Mutex::new(None),
            pred_input_staging: OnceLock::new(),
            head_staging: OnceLock::new(),
            text_staging: OnceLock::new(),
            add_lhs_buf: OnceLock::new(),
            add_rhs_buf: OnceLock::new(),
            add_out_buf: OnceLock::new(),
            zeros_tile: OnceLock::new(),
            masks: OnceLock::new(),
            embeddings,
            identity: Arc::new(()),
            last: Mutex::new(None),
        }
    }

    /// Borrow the loaded speaker tree inside `weights`; refuses weights of another model.
    pub fn from_weights(weights: &Weights) -> io::Result<&Self> {
        weights.of::<Self>()
    }
}

impl Implements for Speaking {
    const SIZE: &'static str = <SpeakerModel as Implements>::SIZE;
    const CLASS: Class = <SpeakerModel as Implements>::CLASS;

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        SpeakerModel::scope(source)
    }
}

impl<'a> Load<&'a Checkpoint> for Speaking {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        SpeakerModel::load(context, from).map(Self::from_model)
    }
}

impl Model for Speaking {
    const OUTPUT: Output = Output::Scores;
    type Output = SpeakingOutput;
    type Layers = <TalkerBase as Model>::Layers;
    type Adapter = <TalkerBase as Model>::Adapter;

    fn limits(tiling: Tiling) -> Limits {
        let mut limits = super::limits::<Talker>(0, tiling);
        limits.rows = limits
            .rows
            .min(TalkerVocabulary::SIZE - qwen3_tts::Talked::SIZE);
        limits.overrides = TalkerHidden::SIZE;
        limits
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers> {
        TalkerBase::layers(storage)
    }

    fn call(
        &self,
        device: &mut Device,
        layers: &mut Self::Layers,
        batch: Batch<'_, Self::Adapter>,
        tiling: Tiling,
    ) -> impl Future<Output = io::Result<Self::Output>> + Send {
        let paged = self.paged.as_ref();
        let head_staging = &self.head_staging;
        let masks_cell = &self.masks;
        let prepared = Arc::new(PreparedFrames {
            hidden: Mutex::new(None),
            owner: self.identity.clone(),
        });
        async move {
            let Some(paged) = paged else {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "paged talker fallback is not loaded on 4-PE half-chip; use fast_prefill_batch and fast_decode",
                ));
            };
            let scores = call_speaking_paged(
                paged,
                head_staging,
                masks_cell,
                &prepared.hidden,
                device,
                layers,
                batch,
                tiling,
            )
            .await?;
            Ok(SpeakingOutput { scores, prepared })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn call_speaking_paged<'a>(
    paged: &'a PagedTalkerState,
    head_staging: &'a OnceLock<HbmBuffer>,
    masks_cell: &'a OnceLock<Masks<<Talker as Decode>::Windows>>,
    last: &'a Mutex<Option<Rows<bf16, Symbol<TalkerHidden>>>>,
    device: &'a mut Device,
    layers: &'a mut <TalkerBase as Model>::Layers,
    batch: Batch<'a, <TalkerBase as Model>::Adapter>,
    tiling: Tiling,
) -> impl Future<Output = io::Result<Rows<f32, m![TalkerVocabulary]>>> + Send + 'a {
    let talker = &paged.talker;
    let table = &paged.table;
    let head = &paged.head.head;
    async move {
        let first = qwen3_tts::Talked::SIZE;
        let row = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
        let batch = batch
            .place(
                device,
                table,
                TablePlacement {
                    first: TableRow(first),
                    row_bytes: RowBytes(row),
                },
            )
            .await?;
        let masks = if let Some(masks) = masks_cell.get() {
            masks
        } else {
            let built = Masks::<<Talker as Decode>::Windows>::new(device).await?;
            masks_cell.get_or_init(|| built)
        };
        let hidden = super::call_with_masks(talker, device, layers, batch, tiling, masks).await?;
        let count = hidden.len();
        if count == 0 {
            *last
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            let empty = HbmBuffer::alloc(device, 4).map_err(io::Error::other)?;
            return Rows::new(&empty, 0..0);
        }
        let saved_buffer = hidden.buffer().alias(..).map_err(io::Error::other)?;
        let saved = Rows::new(&saved_buffer, 0..count)?;
        *last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(saved);

        let storage = if let Some(buf) = head_staging.get() {
            buf
        } else {
            let buf =
                HbmBuffer::alloc(device, ProjectionRows::SIZE * row).map_err(io::Error::other)?;
            head_staging.get_or_init(|| buf)
        };
        let source = hidden
            .buffer()
            .alias(..count * row)
            .map_err(io::Error::other)?;
        let mut target = storage.alias(..count * row).map_err(io::Error::other)?;
        copy(device, [(&source, &mut target)])?;
        let hidden: HbmTensor<bf16, Chip, m![ProjectionRows, TalkerHidden]> = alias(storage, ..)?;
        let projection = Unrounded::<TalkerHidden, TalkerVocabulary, Chip, _, _>(
            Affine::new(&head.weight, &head.bias),
            PhantomData,
        );
        let scores: HbmTensor<f32, Chip, m![ProjectionRows, TalkerVocabulary]> =
            Function::new(&projection, forward)
                .forward(device, (), &mut (), &hidden)
                .await?;
        Rows::new(&scores.into_buffer(), 0..count)
    }
}

impl Speaking {
    /// Whether this speaker was loaded for a 4-PE half-chip (`B = 32` dense slots).
    pub fn is_pe4(&self) -> bool {
        matches!(self.fast_talker, qwen3_tts::FastTalkerVariant::Pe4(_))
    }

    /// Dense `FastTalker` slot capacity (`32` on 4-PE half-chip, `64` on 8-PE full-chip).
    pub fn max_slots(&self) -> usize {
        if self.is_pe4() {
            TalkBatch32::SIZE
        } else {
            TalkBatch::SIZE
        }
    }

    fn ensure_projected_table(
        &self,
        device: &mut Device,
    ) -> io::Result<&HbmTensor<bf16, Chip, m![ProjectedRows, PredHidden]>> {
        if let Some(table) = self.projected_table.get() {
            return Ok(table);
        }
        let other = io::Error::other;
        let text_bytes = Rows::<bf16, Symbol<Text>>::bytes();
        let pred_width = Rows::<bf16, Symbol<PredHidden>>::bytes();
        let projected =
            HbmBuffer::alloc(device, ProjectedRows::SIZE * pred_width).map_err(other)?;
        match &self.predictor {
            qwen3_tts::FastPredictorVariant::Pe8(pred) => {
                let op = qwen3_tts::codec::CausalDense1::<_, _, _, qwen3_tts::predictor::Tile32, 2> {
                    conv: &pred.small_to_mtp_projection,
                    tile: PhantomData,
                };
                let func = Function::new(&op, forward);
                for block in (0..ProjectedRows::SIZE).step_by(ProjectionRows::SIZE) {
                    let input: HbmTensor<bf16, Chip, m![ProjectionRows, Text]> = alias(
                        &self.codecs_buf,
                        block * text_bytes..(block + ProjectionRows::SIZE) * text_bytes,
                    )?;
                    let mut output: HbmTensor<bf16, Chip, m![ProjectionRows, PredHidden]> = alias(
                        &projected,
                        block * pred_width..(block + ProjectionRows::SIZE) * pred_width,
                    )?;
                    func.forward_into(device, (), &mut (), &input, &mut output)?;
                }
            }
            qwen3_tts::FastPredictorVariant::Pe4(pred) => {
                let op =
                    qwen3_tts::pe4::predictor::ProjectTablePe4Launch(&pred.small_to_mtp_projection);
                let func = Function::new(&op, forward_pe4);
                for block in (0..ProjectedRows::SIZE).step_by(ProjectionRows::SIZE) {
                    let input: HbmTensor<bf16, Chip, m![ProjectionRows, Text]> = alias(
                        &self.codecs_buf,
                        block * text_bytes..(block + ProjectionRows::SIZE) * text_bytes,
                    )?;
                    let mut output: HbmTensor<bf16, Chip, m![ProjectionRows, PredHidden]> = alias(
                        &projected,
                        block * pred_width..(block + ProjectionRows::SIZE) * pred_width,
                    )?;
                    func.forward_into(device, (), &mut (), &input, &mut output)?;
                }
            }
        }
        let table: HbmTensor<bf16, Chip, m![ProjectedRows, PredHidden]> = alias(&projected, ..)?;
        Ok(self.projected_table.get_or_init(|| table))
    }

    async fn ensure_step_bases(
        &self,
        device: &mut Device,
    ) -> io::Result<&Slice<HbmTensor<i32, Chip, m![1]>>> {
        if let Some(bases) = self.step_bases.get() {
            return Ok(bases);
        }
        let other = io::Error::other;
        let mut bases = Vec::with_capacity(Steps15::SIZE);
        for step in 1..=Steps15::SIZE {
            let base: i32 = if step == 1 {
                0
            } else {
                (qwen3_tts::Talked::SIZE + (step - 2) * qwen3_tts::Codebook::SIZE) as i32
            };
            let bytes = base.to_le_bytes();
            let buf = HostBufferSlice::from(&bytes[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            bases.push(alias(&buf, ..)?);
        }
        Ok(self.step_bases.get_or_init(|| Slice::from(bases)))
    }

    /// The frames of the last call's kept rows whose first entries are `firsts`, in kept order:
    /// each row's sixteen entries, the other fifteen picked as `sampling` says from the code
    /// predictor's FP32 scores, the predictor fed the row's hidden values and the entries before,
    /// each row's draws from its seed of `seeds`. A call's frames are given once.
    pub async fn frames(
        &self,
        device: &mut Device,
        prepared: &PreparedFrames,
        firsts: &[i32],
        sampling: Sampling,
        seeds: &[u64],
    ) -> io::Result<Vec<[i32; Sixteen::SIZE]>> {
        let invalid =
            |message: &str| io::Error::new(io::ErrorKind::InvalidInput, message.to_string());
        if !Arc::ptr_eq(&self.identity, &prepared.owner) {
            return Err(invalid("frames belong to another speaker"));
        }
        let mut guard = prepared
            .hidden
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(count) = guard.as_ref().map(|rows| rows.len()) else {
            return Err(invalid("frames follow their talker call"));
        };
        if firsts.len() != count || seeds.len() != count {
            return Err(invalid("a first entry and a seed a kept row of the call"));
        }
        let hidden = guard
            .take()
            .ok_or_else(|| invalid("frames follow their talker call"))?;
        drop(guard);
        self.frames_from_hidden(device, hidden, firsts, sampling, seeds)
            .await
    }

    /// The frames of the last fast_decode/fast_prefill_head/fast_mixed_step call.
    pub async fn frames_from_last(
        &self,
        device: &mut Device,
        firsts: &[i32],
        sampling: Sampling,
        seeds: &[u64],
    ) -> io::Result<Vec<[i32; Sixteen::SIZE]>> {
        let invalid =
            |message: &str| io::Error::new(io::ErrorKind::InvalidInput, message.to_string());
        let hidden = (self
            .last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner))
        .take()
        .ok_or_else(|| invalid("frames follow a call of the talker"))?;
        self.frames_from_hidden(device, hidden, firsts, sampling, seeds)
            .await
    }

    async fn frames_from_hidden(
        &self,
        device: &mut Device,
        hidden: Rows<bf16, Symbol<TalkerHidden>>,
        firsts: &[i32],
        sampling: Sampling,
        seeds: &[u64],
    ) -> io::Result<Vec<[i32; Sixteen::SIZE]>> {
        let other = io::Error::other;
        let invalid =
            |message: &str| io::Error::new(io::ErrorKind::InvalidInput, message.to_string());
        let count = hidden.len();
        if firsts.len() != count || seeds.len() != count {
            return Err(invalid("a first entry and a seed a kept row of the call"));
        }
        if count > ProjectionRows::SIZE {
            return Err(invalid("more frames than the predictor projection tile"));
        }
        let mut frames: Vec<[i32; Sixteen::SIZE]> = (firsts.iter())
            .map(|&first| std::array::from_fn(|group| if group == 0 { first } else { 0 }))
            .collect();
        if count == 0 {
            return Ok(frames);
        }
        for &first in firsts {
            if !(0..qwen3_tts::Talked::SIZE as i32).contains(&first) {
                return Err(invalid("an entry lies outside its table"));
            }
        }

        let projected_table = self.ensure_projected_table(device)?;
        let step_bases = self.ensure_step_bases(device).await?;
        let row = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
        let needs_staging = matches!(self.predictor, qwen3_tts::FastPredictorVariant::Pe8(_))
            || count > PredBatch32::SIZE
            || hidden.buffer().size() < PredBatch32::SIZE * row;
        let input_buf = if needs_staging {
            let buf = if let Some(buf) = self.pred_input_staging.get() {
                buf
            } else {
                let zeros = vec![0u8; ProjectionRows::SIZE * row];
                let buf = HostBufferSlice::from(&zeros[..])
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(other)?;
                self.pred_input_staging.get_or_init(|| buf)
            };
            Some(buf)
        } else {
            None
        };

        let greedy = sampling.temperature <= 0.0;
        let samp_key = (
            sampling.temperature.to_bits(),
            sampling.top_k,
            sampling.top_p.to_bits(),
        );
        let mut samp_guard = self
            .pred_sampling
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if samp_guard.as_ref().map(|c| c.key) != Some(samp_key) {
            let inv_temp_val: f32 = if greedy {
                1.0
            } else {
                1.0 / sampling.temperature
            };
            let top_p_val: f32 = if greedy {
                1.0
            } else {
                sampling.top_p.clamp(1e-6, 1.0)
            };
            let k_limit = if greedy {
                1
            } else if sampling.top_k == 0 || sampling.top_k >= TopK50::SIZE {
                TopK50::SIZE
            } else {
                sampling.top_k
            };
            let k_steps_val: i32 = if greedy { 1 } else { k_limit as i32 };
            let apply_top_p_val: i32 = if !greedy && top_p_val < 1.0 { 1 } else { 0 };
            let mut k_mask_bytes = Vec::with_capacity(TopK50::SIZE * 8 * 4);
            for k in 0..TopK50::SIZE {
                let v: f32 = if k < k_limit { 1.0 } else { 0.0 };
                for _ in 0..8 {
                    k_mask_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            let live_val: i32 = HalfBatch::SIZE as i32;
            *samp_guard = Some(CachedSampling {
                key: samp_key,
                inv_temp: alias(
                    &HostBufferSlice::from(&inv_temp_val.to_le_bytes()[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?,
                top_p: alias(
                    &HostBufferSlice::from(&top_p_val.to_le_bytes()[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?,
                k_steps: alias(
                    &HostBufferSlice::from(&k_steps_val.to_le_bytes()[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?,
                apply_top_p: alias(
                    &HostBufferSlice::from(&apply_top_p_val.to_le_bytes()[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?,
                k_mask: alias(
                    &HostBufferSlice::from(&k_mask_bytes[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?,
                live_dummy: alias(
                    &HostBufferSlice::from(&live_val.to_le_bytes()[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?,
                live_waves: [
                    alias(
                        &HostBufferSlice::from(&1i32.to_le_bytes()[..])
                            .to_hbm(&mut device.pdma)
                            .await
                            .map_err(other)?,
                        ..,
                    )?,
                    alias(
                        &HostBufferSlice::from(&2i32.to_le_bytes()[..])
                            .to_hbm(&mut device.pdma)
                            .await
                            .map_err(other)?,
                        ..,
                    )?,
                    alias(
                        &HostBufferSlice::from(&3i32.to_le_bytes()[..])
                            .to_hbm(&mut device.pdma)
                            .await
                            .map_err(other)?,
                        ..,
                    )?,
                    alias(
                        &HostBufferSlice::from(&4i32.to_le_bytes()[..])
                            .to_hbm(&mut device.pdma)
                            .await
                            .map_err(other)?,
                        ..,
                    )?,
                ],
            });
        }
        let cached_samp = samp_guard.as_ref().unwrap();

        let mut draws: Vec<Draws> = seeds.iter().map(|&seed| Draws(seed)).collect();
        let mut kv_guard = self
            .pred_kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &self.predictor {
            qwen3_tts::FastPredictorVariant::Pe8(pred) => {
                let launch = qwen3_tts::predictor::FastPredictorLaunch(pred);
                let func = Function::new(&launch, forward);
                let kv_bytes = 16 * HalfBatch::SIZE * 8 * 128 * size_of::<bf16>();
                if kv_guard.is_none() {
                    let zeros_host = vec![0u8; kv_bytes];
                    let mut ks = Vec::with_capacity(5);
                    let mut vs = Vec::with_capacity(5);
                    for _ in 0..5 {
                        let kb = HostBufferSlice::from(&zeros_host[..])
                            .to_hbm(&mut device.pdma)
                            .await
                            .map_err(other)?;
                        let vb = HostBufferSlice::from(&zeros_host[..])
                            .to_hbm(&mut device.pdma)
                            .await
                            .map_err(other)?;
                        ks.push(alias(&kb, ..)?);
                        vs.push(alias(&vb, ..)?);
                    }
                    *kv_guard = Some(PredKvState::Pe8(PredKv {
                        k: furiosa_opt_std::prelude::Slice::from(ks),
                        v: furiosa_opt_std::prelude::Slice::from(vs),
                    }));
                }
                let Some(PredKvState::Pe8(kv)) = kv_guard.as_mut() else {
                    unreachable!("pe8 predictor kv mismatch");
                };

                let input_buf = input_buf.expect("pe8 pred_input_staging initialized");
                let mut host_codes = vec![0u8; Steps15::SIZE * HalfBatch::SIZE * 4];
                for offset in (0..count).step_by(HalfBatch::SIZE) {
                    let chunk_len = (count - offset).min(HalfBatch::SIZE);
                    let src = hidden
                        .buffer()
                        .alias(offset * row..(offset + chunk_len) * row)
                        .map_err(other)?;
                    let mut dst = input_buf.alias(..chunk_len * row).map_err(other)?;
                    ops_copy(device, [(&src, &mut dst)])?;
                    let hidden_t: HbmTensor<bf16, Chip, m![PredBatch, Text]> =
                        alias(input_buf, ..)?;

                    let mut firsts_bytes = Vec::with_capacity(HalfBatch::SIZE * 4);
                    for i in 0..HalfBatch::SIZE {
                        let code = if i < chunk_len { firsts[offset + i] } else { 0 };
                        firsts_bytes.extend_from_slice(&code.to_le_bytes());
                    }
                    let firsts_t: HbmTensor<i32, Chip, m![HalfBatch]> = alias(
                        &HostBufferSlice::from(&firsts_bytes[..])
                            .to_hbm(&mut device.pdma)
                            .await
                            .map_err(other)?,
                        ..,
                    )?;

                    let mut u_bytes = Vec::with_capacity(Steps15::SIZE * HalfBatch::SIZE * 4);
                    for _step in 0..Steps15::SIZE {
                        for i in 0..HalfBatch::SIZE {
                            let u: f32 = if greedy {
                                -1.0
                            } else if i < chunk_len {
                                (draws[offset + i].uniform() as f32).min(0.9999999f32)
                            } else {
                                0.0
                            };
                            u_bytes.extend_from_slice(&u.to_le_bytes());
                        }
                    }
                    let uniforms_t: HbmTensor<f32, Chip, m![Steps15, HalfBatch]> = alias(
                        &HostBufferSlice::from(&u_bytes[..])
                            .to_hbm(&mut device.pdma)
                            .await
                            .map_err(other)?,
                        ..,
                    )?;

                    let codes_out: HbmTensor<i32, Chip, m![Steps15, HalfBatch]> = func
                        .forward(
                            device,
                            (),
                            kv,
                            (
                                projected_table,
                                &hidden_t,
                                &firsts_t,
                                &uniforms_t,
                                &cached_samp.inv_temp,
                                &cached_samp.top_p,
                                &cached_samp.live_dummy,
                                &cached_samp.k_steps,
                                &cached_samp.apply_top_p,
                                &cached_samp.k_mask,
                                step_bases,
                            ),
                        )
                        .await?;
                    codes_out
                        .into_buffer()
                        .to_host(&mut device.pdma)
                        .output(&mut host_codes[..])
                        .await
                        .map_err(other)?;

                    for step in 0..Steps15::SIZE {
                        let base = step * HalfBatch::SIZE * 4;
                        for i in 0..chunk_len {
                            let b = &host_codes[base + i * 4..base + (i + 1) * 4];
                            frames[offset + i][step + 1] =
                                i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        }
                    }
                }
            }
            qwen3_tts::FastPredictorVariant::Pe4(pred) => {
                let launch = qwen3_tts::pe4::predictor::FastPredictorPe4Launch(pred);
                let func = Function::new(&launch, forward_pe4);

                let firsts_len = PredBatch32::SIZE * 4;
                let uniforms_len = Steps15::SIZE * PredBatch32::SIZE * 4;
                let uniforms8_len = Steps15::SIZE * PredBatch32::SIZE * 8 * 4;
                let mut packed_host = Vec::with_capacity(firsts_len + uniforms_len + uniforms8_len);
                let mut host_codes = vec![0u8; Steps15::SIZE * PredBatch32::SIZE * 4];
                for offset in (0..count).step_by(PredBatch32::SIZE) {
                    let chunk_len = (count - offset).min(PredBatch32::SIZE);
                    let hidden_t: HbmTensor<bf16, Chip, m![PredBatch32, Text]> = if offset == 0
                        && count <= PredBatch32::SIZE
                        && hidden.buffer().size() >= PredBatch32::SIZE * row
                    {
                        alias(hidden.buffer(), ..PredBatch32::SIZE * row)?
                    } else {
                        let buf = input_buf.expect("pred_input_staging initialized");
                        let src = hidden
                            .buffer()
                            .alias(offset * row..(offset + chunk_len) * row)
                            .map_err(other)?;
                        let mut dst = buf.alias(..chunk_len * row).map_err(other)?;
                        ops_copy(device, [(&src, &mut dst)])?;
                        alias(buf, ..PredBatch32::SIZE * row)?
                    };

                    packed_host.clear();
                    for i in 0..PredBatch32::SIZE {
                        let code = if i < chunk_len { firsts[offset + i] } else { 0 };
                        packed_host.extend_from_slice(&code.to_le_bytes());
                    }
                    let u_start = packed_host.len();
                    for _step in 0..Steps15::SIZE {
                        for i in 0..PredBatch32::SIZE {
                            let u: f32 = if greedy {
                                -1.0
                            } else if i < chunk_len {
                                (draws[offset + i].uniform() as f32).min(0.9999999f32)
                            } else {
                                0.0
                            };
                            packed_host.extend_from_slice(&u.to_le_bytes());
                        }
                    }
                    // 32-byte aligned 8-lane copy for single-DMA hoisted DM uniforms (`[15, 32, 8]`).
                    for idx in 0..(Steps15::SIZE * PredBatch32::SIZE) {
                        let b = [
                            packed_host[u_start + idx * 4],
                            packed_host[u_start + idx * 4 + 1],
                            packed_host[u_start + idx * 4 + 2],
                            packed_host[u_start + idx * 4 + 3],
                        ];
                        for _ in 0..8 {
                            packed_host.extend_from_slice(&b);
                        }
                    }
                    let packed_buf = HostBufferSlice::from(&packed_host[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?;
                    let firsts_t: HbmTensor<i32, Chip, m![PredBatch32]> =
                        alias(&packed_buf, 0..firsts_len)?;
                    let uniforms_t: HbmTensor<f32, Chip, m![Steps15, PredBatch32]> =
                        alias(&packed_buf, firsts_len..firsts_len + uniforms_len)?;
                    let uniforms8_t: HbmTensor<f32, Chip, m![Steps15, PredBatch32, PredLanes8]> =
                        alias(
                            &packed_buf,
                            firsts_len + uniforms_len..firsts_len + uniforms_len + uniforms8_len,
                        )?;

                    // `B <= 8` -> 1 wave (8 rows), `B <= 16` -> 2 waves (16 rows),
                    // `B <= 24` -> 1-pass 3 waves (24 rows), `B <= 32` -> 1-pass 4 waves (32 rows).
                    let wave_idx = match chunk_len {
                        0..=8 => 0,
                        9..=16 => 1,
                        17..=24 => 2,
                        _ => 3,
                    };
                    let codes_out: HbmTensor<i32, Chip, m![Steps15, PredBatch32]> = func
                        .forward(
                            device,
                            (),
                            &mut (),
                            (
                                projected_table,
                                &hidden_t,
                                &firsts_t,
                                &uniforms_t,
                                &cached_samp.inv_temp,
                                &cached_samp.top_p,
                                &cached_samp.live_waves[wave_idx],
                                &cached_samp.k_steps,
                                &cached_samp.apply_top_p,
                                &cached_samp.k_mask,
                                &uniforms8_t,
                            ),
                        )
                        .await?;
                    codes_out
                        .into_buffer()
                        .to_host(&mut device.pdma)
                        .output(&mut host_codes[..])
                        .await
                        .map_err(other)?;

                    for step in 0..Steps15::SIZE {
                        let base = step * PredBatch32::SIZE * 4;
                        for i in 0..chunk_len {
                            let b = &host_codes[base + i * 4..base + (i + 1) * 4];
                            frames[offset + i][step + 1] =
                                i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        }
                    }
                }
            }
        }
        Ok(frames)
    }

    /// The rows the talker reads after `frames`: each frame's sixteen table rows summed in FP32 and
    /// rounded once, then its text row of `texts` added, as Transformers sums them.
    pub async fn rows(
        &self,
        device: &mut Device,
        frames: &[[i32; Sixteen::SIZE]],
        texts: &[HbmBuffer],
    ) -> io::Result<Rows<bf16, m![Spoken]>> {
        let other = io::Error::other;
        let invalid =
            |message: &str| io::Error::new(io::ErrorKind::InvalidInput, message.to_string());
        let count = frames.len();
        if count > ProjectionRows::SIZE || texts.len() != count {
            return Err(invalid("rows of at most 128 frames, a text row each"));
        }
        if count == 0 {
            let empty = HbmBuffer::alloc(device, 4).map_err(other)?;
            return Rows::new(&empty, 0..0);
        }
        let row = Rows::<bf16, m![Spoken]>::bytes();
        let text_buf = if let Some(buf) = self.text_staging.get() {
            buf
        } else {
            let buf = HbmBuffer::alloc(device, ProjectionRows::SIZE * row).map_err(other)?;
            self.text_staging.get_or_init(|| buf)
        };
        let mut text_pairs: Vec<(&HbmBuffer, HbmBuffer)> = Vec::with_capacity(count);
        for (at, source) in texts.iter().enumerate() {
            text_pairs.push((
                source,
                text_buf.alias(at * row..(at + 1) * row).map_err(other)?,
            ));
        }
        ops_copy(device, text_pairs.iter_mut().map(|(from, to)| (*from, to)))?;

        if count <= Block::SIZE {
            let mut offsets = vec![0i32; Picks16::SIZE];
            for (at, frame) in frames.iter().enumerate() {
                for (group, &code) in frame.iter().enumerate() {
                    let limit = if group == 0 { 3072 } else { 2048 };
                    let code = usize::try_from(code)
                        .ok()
                        .filter(|&code| code < limit)
                        .ok_or_else(|| invalid("an entry lies outside its codebook"))?;
                    offsets[group * Block::SIZE + at] =
                        ((qwen3_tts::codec_row(group) + code) * row) as i32;
                }
            }
            let bytes: Vec<u8> = offsets.iter().flat_map(|o| o.to_le_bytes()).collect();
            let offsets_t: HbmTensor<i32, Chip, m![Picks16]> = alias(
                &HostBufferSlice::from(&bytes[..])
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(other)?,
                ..,
            )?;
            let text_t: HbmTensor<bf16, Chip, m![Block, Spoken]> =
                alias(text_buf, ..Block::SIZE * row)?;
            let out = if self.is_pe4() {
                let op = qwen3_tts::pe4::ops::FrameRowsPe4::<Block, Picks16> {
                    codecs: &self.embeddings.codecs,
                    marker: PhantomData,
                };
                Function::new(op, forward_pe4)
                    .forward(device, (), &mut (), (&offsets_t, &text_t))
                    .await?
            } else {
                let op = qwen3_tts::FrameRows::<Block, Picks16> {
                    codecs: &self.embeddings.codecs,
                    marker: PhantomData,
                };
                Function::new(op, forward)
                    .forward(device, (), &mut (), (&offsets_t, &text_t))
                    .await?
            };
            return Rows::new(&out.into_buffer(), 0..count);
        }

        if count <= TalkBatch32::SIZE && self.is_pe4() {
            let mut offsets = vec![0i32; Picks32::SIZE];
            for (at, frame) in frames.iter().enumerate() {
                for (group, &code) in frame.iter().enumerate() {
                    let limit = if group == 0 { 3072 } else { 2048 };
                    let code = usize::try_from(code)
                        .ok()
                        .filter(|&code| code < limit)
                        .ok_or_else(|| invalid("an entry lies outside its codebook"))?;
                    offsets[group * TalkBatch32::SIZE + at] =
                        ((qwen3_tts::codec_row(group) + code) * row) as i32;
                }
            }
            let bytes: Vec<u8> = offsets.iter().flat_map(|o| o.to_le_bytes()).collect();
            let offsets_t: HbmTensor<i32, Chip, m![Picks32]> = alias(
                &HostBufferSlice::from(&bytes[..])
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(other)?,
                ..,
            )?;
            let text_t: HbmTensor<bf16, Chip, m![TalkBatch32, Spoken]> =
                alias(text_buf, ..TalkBatch32::SIZE * row)?;
            let op = qwen3_tts::pe4::ops::FrameRowsPe4::<TalkBatch32, Picks32> {
                codecs: &self.embeddings.codecs,
                marker: PhantomData,
            };
            let out = Function::new(op, forward_pe4)
                .forward(device, (), &mut (), (&offsets_t, &text_t))
                .await?;
            return Rows::new(&out.into_buffer(), 0..count);
        }

        let mut offsets = vec![0i32; Picks128::SIZE];
        for (at, frame) in frames.iter().enumerate() {
            for (group, &code) in frame.iter().enumerate() {
                let limit = if group == 0 { 3072 } else { 2048 };
                let code = usize::try_from(code)
                    .ok()
                    .filter(|&code| code < limit)
                    .ok_or_else(|| invalid("an entry lies outside its codebook"))?;
                offsets[group * ProjectionRows::SIZE + at] =
                    ((qwen3_tts::codec_row(group) + code) * row) as i32;
            }
        }
        let bytes: Vec<u8> = offsets.iter().flat_map(|o| o.to_le_bytes()).collect();
        let offsets_t: HbmTensor<i32, Chip, m![Picks128]> = alias(
            &HostBufferSlice::from(&bytes[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?,
            ..,
        )?;
        let text_t: HbmTensor<bf16, Chip, m![ProjectionRows, Spoken]> = alias(text_buf, ..)?;
        let out = if self.is_pe4() {
            let op = qwen3_tts::pe4::ops::FrameRowsPe4::<ProjectionRows, Picks128> {
                codecs: &self.embeddings.codecs,
                marker: PhantomData,
            };
            Function::new(op, forward_pe4)
                .forward(device, (), &mut (), (&offsets_t, &text_t))
                .await?
        } else {
            let op = qwen3_tts::FrameRows::<ProjectionRows, Picks128> {
                codecs: &self.embeddings.codecs,
                marker: PhantomData,
            };
            Function::new(op, forward)
                .forward(device, (), &mut (), (&offsets_t, &text_t))
                .await?
        };
        Rows::new(&out.into_buffer(), 0..count)
    }

    async fn ensure_add_buffers(
        &self,
        device: &mut Device,
    ) -> io::Result<(&HbmBuffer, &HbmBuffer, &HbmBuffer)> {
        let other = io::Error::other;
        let bytes = ProjectionRows::SIZE * Rows::<bf16, m![Spoken]>::bytes();
        let lhs = if let Some(buf) = self.add_lhs_buf.get() {
            buf
        } else {
            let zeros = vec![0u8; bytes];
            let buf = HostBufferSlice::from(&zeros[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            self.add_lhs_buf.get_or_init(|| buf)
        };
        let rhs = if let Some(buf) = self.add_rhs_buf.get() {
            buf
        } else {
            let zeros = vec![0u8; bytes];
            let buf = HostBufferSlice::from(&zeros[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            self.add_rhs_buf.get_or_init(|| buf)
        };
        let out = if let Some(buf) = self.add_out_buf.get() {
            buf
        } else {
            let buf = HbmBuffer::alloc(device, bytes).map_err(other)?;
            self.add_out_buf.get_or_init(|| buf)
        };
        Ok((lhs, rhs, out))
    }

    fn dispatch_add_chunk(
        &self,
        device: &mut Device,
        lhs_buf: &HbmBuffer,
        rhs_buf: &HbmBuffer,
        out_buf: &HbmBuffer,
        out_offset_bytes: usize,
        count: usize,
    ) -> io::Result<()> {
        let row = Rows::<bf16, m![Spoken]>::bytes();
        if self.is_pe4() {
            macro_rules! run_add_pe4 {
                ($rows_ty:ty) => {{
                    let bytes = <$rows_ty>::SIZE * row;
                    let lhs: HbmTensor<bf16, Chip, m![$rows_ty, Spoken]> = alias(lhs_buf, ..bytes)?;
                    let rhs: HbmTensor<bf16, Chip, m![$rows_ty, Spoken]> = alias(rhs_buf, ..bytes)?;
                    let mut dst: HbmTensor<bf16, Chip, m![$rows_ty, Spoken]> =
                        alias(out_buf, out_offset_bytes..out_offset_bytes + bytes)?;
                    Function::new(&qwen3_tts::pe4::ops::AddPe4, forward_pe4).forward_into(
                        device,
                        (),
                        &mut (),
                        (&lhs, &rhs),
                        &mut dst,
                    )?;
                }};
            }
            if count <= TalkBatch32::SIZE {
                run_add_pe4!(TalkBatch32);
            } else if count <= PrefillRows64::SIZE {
                run_add_pe4!(PrefillRows64);
            } else {
                run_add_pe4!(ProjectionRows);
            }
        } else {
            let bytes = ProjectionRows::SIZE * row;
            let lhs: HbmTensor<bf16, Chip, m![ProjectionRows, Spoken]> = alias(lhs_buf, ..bytes)?;
            let rhs: HbmTensor<bf16, Chip, m![ProjectionRows, Spoken]> = alias(rhs_buf, ..bytes)?;
            let mut dst: HbmTensor<bf16, Chip, m![ProjectionRows, Spoken]> =
                alias(out_buf, out_offset_bytes..out_offset_bytes + bytes)?;
            Function::new(&furiosa_opt_models::ops::pointwise::add::Add, forward).forward_into(
                device,
                (),
                &mut (),
                (&lhs, &rhs),
                &mut dst,
            )?;
        }
        Ok(())
    }

    async fn run_add_pairs(
        &self,
        device: &mut Device,
        prefix: Option<(&HbmBuffer, usize)>,
        pairs: &[(Option<HbmBuffer>, Option<HbmBuffer>)],
    ) -> io::Result<Rows<bf16, m![Spoken]>> {
        let other = io::Error::other;
        let row = Rows::<bf16, m![Spoken]>::bytes();
        let prefix_rows = prefix.map_or(0, |(_, n)| n);
        let total_rows = prefix_rows + pairs.len();
        if total_rows == 0 {
            let output = HbmBuffer::alloc(device, row).map_err(other)?;
            return Rows::new(&output, 0..0);
        }

        let mut sum_indices: Vec<usize> = Vec::new();
        let mut needs_zero = false;
        for (i, pair) in pairs.iter().enumerate() {
            match pair {
                (Some(_), Some(_)) => sum_indices.push(i),
                (None, None) => needs_zero = true,
                _ => {}
            }
        }

        let n_sum = sum_indices.len();
        let tier_for = |n: usize| -> usize {
            if self.is_pe4() {
                if n <= TalkBatch32::SIZE {
                    TalkBatch32::SIZE
                } else if n <= PrefillRows64::SIZE {
                    PrefillRows64::SIZE
                } else {
                    ProjectionRows::SIZE
                }
            } else {
                ProjectionRows::SIZE
            }
        };
        let direct_tail_sum =
            n_sum > 0 && n_sum <= ProjectionRows::SIZE && sum_indices[0] + n_sum == pairs.len();
        let alloc_rows = if direct_tail_sum {
            prefix_rows + sum_indices[0] + tier_for(n_sum)
        } else {
            total_rows
        };
        let output = HbmBuffer::alloc(device, alloc_rows * row).map_err(other)?;

        let zero_row = if needs_zero {
            let buf = if let Some(buf) = self.zeros_tile.get() {
                buf
            } else {
                let zeros = vec![0u8; row];
                let buf = HostBufferSlice::from(&zeros[..])
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(other)?;
                self.zeros_tile.get_or_init(|| buf)
            };
            Some(buf)
        } else {
            None
        };

        let mut copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(
            usize::from(prefix_rows > 0)
                + (pairs.len() - n_sum)
                + if direct_tail_sum { n_sum * 2 } else { 0 },
        );
        if let Some((pref_buf, pref_n)) = prefix
            && pref_n > 0
        {
            copies.push((
                pref_buf.alias(..pref_n * row).map_err(other)?,
                output.alias(..pref_n * row).map_err(other)?,
            ));
        }
        for (i, pair) in pairs.iter().enumerate() {
            let dst_off = (prefix_rows + i) * row;
            match pair {
                (Some(src), None) | (None, Some(src)) => {
                    copies.push((
                        src.alias(..row).map_err(other)?,
                        output.alias(dst_off..dst_off + row).map_err(other)?,
                    ));
                }
                (None, None) => {
                    let zr = zero_row.expect("zero_row initialized");
                    copies.push((
                        zr.alias(..row).map_err(other)?,
                        output.alias(dst_off..dst_off + row).map_err(other)?,
                    ));
                }
                (Some(_), Some(_)) => {}
            }
        }

        if n_sum == 0 {
            if !copies.is_empty() {
                ops_copy(device, copies.iter_mut().map(|(from, to)| (&*from, to)))?;
            }
            return Rows::new(&output, 0..total_rows);
        }

        let (lhs_buf, rhs_buf, out_buf) = self.ensure_add_buffers(device).await?;
        if direct_tail_sum {
            let tail_start = prefix_rows + sum_indices[0];
            for (j, &idx) in sum_indices.iter().enumerate() {
                let (Some(src0), Some(src1)) = (&pairs[idx].0, &pairs[idx].1) else {
                    unreachable!();
                };
                copies.push((
                    src0.alias(..row).map_err(other)?,
                    lhs_buf.alias(j * row..(j + 1) * row).map_err(other)?,
                ));
                copies.push((
                    src1.alias(..row).map_err(other)?,
                    rhs_buf.alias(j * row..(j + 1) * row).map_err(other)?,
                ));
            }
            ops_copy(device, copies.iter_mut().map(|(from, to)| (&*from, to)))?;
            self.dispatch_add_chunk(device, lhs_buf, rhs_buf, &output, tail_start * row, n_sum)?;
            return Rows::new(&output, 0..total_rows);
        }

        for (chunk_idx, block) in sum_indices.chunks(ProjectionRows::SIZE).enumerate() {
            let mut in_copies: Vec<(HbmBuffer, HbmBuffer)> = if chunk_idx == 0 {
                let mut merged = std::mem::take(&mut copies);
                merged.reserve(block.len() * 2);
                merged
            } else {
                Vec::with_capacity(block.len() * 2)
            };
            for (j, &idx) in block.iter().enumerate() {
                let (Some(src0), Some(src1)) = (&pairs[idx].0, &pairs[idx].1) else {
                    unreachable!();
                };
                in_copies.push((
                    src0.alias(..row).map_err(other)?,
                    lhs_buf.alias(j * row..(j + 1) * row).map_err(other)?,
                ));
                in_copies.push((
                    src1.alias(..row).map_err(other)?,
                    rhs_buf.alias(j * row..(j + 1) * row).map_err(other)?,
                ));
            }
            ops_copy(device, in_copies.iter_mut().map(|(from, to)| (&*from, to)))?;
            self.dispatch_add_chunk(device, lhs_buf, rhs_buf, out_buf, 0, block.len())?;

            // Copy contiguous runs from `out_buf` into `output`.
            let mut out_copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::new();
            let mut run_start = 0usize;
            while run_start < block.len() {
                let mut run_len = 1usize;
                while run_start + run_len < block.len()
                    && block[run_start + run_len] == block[run_start] + run_len
                {
                    run_len += 1;
                }
                let src_off = run_start * row;
                let dst_off = (prefix_rows + block[run_start]) * row;
                out_copies.push((
                    out_buf
                        .alias(src_off..src_off + run_len * row)
                        .map_err(other)?,
                    output
                        .alias(dst_off..dst_off + run_len * row)
                        .map_err(other)?,
                ));
                run_start += run_len;
            }
            ops_copy(device, out_copies.iter_mut().map(|(from, to)| (&*from, to)))?;
        }
        Rows::new(&output, 0..total_rows)
    }

    /// The rows of `pairs`, each the BF16 sum of its two rows, a missing one zero, as Transformers
    /// adds a prompt's text rows and codec rows: a text row and a codec row, the speaker's
    /// embedding, or a text row alone.
    pub async fn add(
        &self,
        device: &mut Device,
        pairs: &[(Option<HbmBuffer>, Option<HbmBuffer>)],
    ) -> io::Result<Rows<bf16, m![Spoken]>> {
        self.run_add_pairs(device, None, pairs).await
    }

    /// Copies `prefix` (`[prefix_rows, 2048]` BF16) in one bulk `ops_copy` into `output[0..prefix_rows]`
    /// and sums `tail_pairs` into `output[prefix_rows..]`, using the tightest `AddPe4` tier on 4-PE.
    pub async fn add_with_prefix(
        &self,
        device: &mut Device,
        prefix: &HbmBuffer,
        prefix_rows: usize,
        tail_pairs: &[(Option<HbmBuffer>, Option<HbmBuffer>)],
    ) -> io::Result<Rows<bf16, m![Spoken]>> {
        let pref = if prefix_rows > 0 {
            Some((prefix, prefix_rows))
        } else {
            None
        };
        self.run_add_pairs(device, pref, tail_pairs).await
    }

    /// The talker's text rows of `ids`: `text_embedding`, then `text_projection`, a block at a time.
    pub async fn text(
        &self,
        device: &mut Device,
        ids: &[i32],
    ) -> io::Result<Rows<bf16, m![Spoken]>> {
        let embeddings = &self.embeddings;
        let row = Rows::<bf16, m![Spoken]>::bytes();
        let entry = Rows::<bf16, m![TtsTextWidth]>::bytes();
        let output = HbmBuffer::alloc(device, ids.len().max(1) * row).map_err(io::Error::other)?;
        for (at, block) in ids.chunks(ProjectionRows::SIZE).enumerate() {
            let projected = if self.is_pe4() {
                let gathered = gather_rows_into_pe4::<
                    TtsTextVocabulary,
                    TtsTextWidth,
                    ProjectionRows,
                >(device, &embeddings.text, block, entry)
                .await?;
                let proj = embeddings
                    .text_proj_pe4
                    .as_ref()
                    .expect("pe4 text_proj loaded");
                Function::new(proj, forward_pe4)
                    .forward(device, (), &mut (), &gathered)
                    .await?
            } else {
                let gathered = gather_rows_into::<TtsTextVocabulary, TtsTextWidth, ProjectionRows>(
                    device,
                    &embeddings.text,
                    block,
                    entry,
                )
                .await?;
                let fc1 = embeddings.fc1.as_ref().expect("pe8 fc1 loaded");
                let fc2 = embeddings.fc2.as_ref().expect("pe8 fc2 loaded");
                let inner: HbmTensor<bf16, Chip, m![ProjectionRows, TtsTextInner]> =
                    Function::new(fc1, forward)
                        .forward(device, (), &mut (), &gathered)
                        .await?;
                let inner = Function::new(
                    &furiosa_opt_models::ops::pointwise::activation::Silu,
                    forward,
                )
                .forward(device, (), &mut (), &inner)
                .await?;
                Function::new(fc2, forward)
                    .forward(device, (), &mut (), &inner)
                    .await?
            };
            let projected = projected.into_buffer();
            let source = projected
                .alias(..block.len() * row)
                .map_err(io::Error::other)?;
            let start = at * ProjectionRows::SIZE;
            let mut target = (output.alias(start * row..(start + block.len()) * row))
                .map_err(io::Error::other)?;
            ops_copy(device, [(&source, &mut target)])?;
        }
        Rows::new(&output, 0..ids.len())
    }

    /// The talker's codec table rows of `ids`, which a prompt's control rows read.
    pub async fn codec(
        &self,
        device: &mut Device,
        ids: &[i32],
    ) -> io::Result<Rows<bf16, m![Spoken]>> {
        let row = Rows::<bf16, m![Spoken]>::bytes();
        let output = HbmBuffer::alloc(device, ids.len().max(1) * row).map_err(io::Error::other)?;
        for (at, block) in ids.chunks(Block::SIZE).enumerate() {
            if block.iter().any(|&id| !(0..3072).contains(&id)) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a codec row outside the table",
                ));
            }
            let gathered = if self.is_pe4() {
                gather_rows_into_pe4::<TtsCodecRows, Spoken, Block>(
                    device,
                    &self.embeddings.codecs,
                    block,
                    row,
                )
                .await?
                .into_buffer()
            } else {
                gather_rows::<TtsCodecRows, Spoken>(device, &self.embeddings.codecs, block, row)
                    .await?
                    .into_buffer()
            };
            let source = gathered
                .alias(..block.len() * row)
                .map_err(io::Error::other)?;
            let start = at * Block::SIZE;
            let mut target = (output.alias(start * row..(start + block.len()) * row))
                .map_err(io::Error::other)?;
            ops_copy(device, [(&source, &mut target)])?;
        }
        Rows::new(&output, 0..ids.len())
    }

    async fn ensure_talk_kv(&self, device: &mut Device) -> io::Result<()> {
        let already = self
            .talk_kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some();
        if already {
            return Ok(());
        }
        let other = io::Error::other;
        if self.is_pe4() {
            let layer_bytes =
                TalkKvHeadsPe4::SIZE * TalkBatch32::SIZE * TalkKvCapPe4::SIZE * TalkHead::SIZE * 2;
            let zero_chunk_bytes = vec![0u8; KvChunkPe4::SIZE * TalkHead::SIZE * 2];
            let zero_chunk_t: HbmTensor<bf16, Chip, m![KvChunkPe4, TalkHead]> = alias(
                &HostBufferSlice::from(&zero_chunk_bytes[..])
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(other)?,
                ..,
            )?;
            let zero_fn = Function::new(qwen3_tts::pe4::talker::ZeroTalkKvPe4Layer, forward_pe4);
            let mut ks = Vec::with_capacity(qwen3_tts::pe4::talker::TalkLayers::SIZE);
            let mut vs = Vec::with_capacity(qwen3_tts::pe4::talker::TalkLayers::SIZE);
            for _ in 0..qwen3_tts::pe4::talker::TalkLayers::SIZE {
                let kb = HbmBuffer::alloc(device, layer_bytes).map_err(other)?;
                let vb = HbmBuffer::alloc(device, layer_bytes).map_err(other)?;
                let mut kt: HbmTensor<
                    bf16,
                    Chip,
                    m![
                        TalkKvHeadsPe4,
                        TalkBatch32,
                        MaxKvChunksPe4,
                        KvChunkPe4,
                        TalkHead
                    ],
                > = alias(&kb, ..)?;
                let mut vt: HbmTensor<
                    bf16,
                    Chip,
                    m![
                        TalkKvHeadsPe4,
                        TalkBatch32,
                        MaxKvChunksPe4,
                        KvChunkPe4,
                        TalkHead
                    ],
                > = alias(&vb, ..)?;
                zero_fn.forward(device, (), &mut kt, &zero_chunk_t).await?;
                zero_fn.forward(device, (), &mut vt, &zero_chunk_t).await?;
                ks.push(kt);
                vs.push(vt);
            }
            *self
                .talk_kv
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                Some(TalkKvState::Pe4(TalkKvPe4 {
                    k: Slice::from(ks),
                    v: Slice::from(vs),
                }));
            return Ok(());
        }
        let layer_bytes = TalkKvHeads::SIZE
            * TalkBatch::SIZE
            * TalkKvCap::SIZE
            * qwen3_tts::talker::TalkHidden::SIZE
            / 16
            * 2;
        let zero_chunk_bytes = vec![0u8; KvChunk::SIZE * TalkHead::SIZE * 2];
        let zero_chunk_t: HbmTensor<bf16, Chip, m![KvChunk, TalkHead]> = alias(
            &HostBufferSlice::from(&zero_chunk_bytes[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?,
            ..,
        )?;
        let zero_fn = Function::new(qwen3_tts::talker::ZeroTalkKvLayer, forward);
        let mut ks = Vec::with_capacity(qwen3_tts::talker::TalkLayers::SIZE);
        let mut vs = Vec::with_capacity(qwen3_tts::talker::TalkLayers::SIZE);
        for _ in 0..qwen3_tts::talker::TalkLayers::SIZE {
            let kb = HbmBuffer::alloc(device, layer_bytes).map_err(other)?;
            let vb = HbmBuffer::alloc(device, layer_bytes).map_err(other)?;
            let mut kt: HbmTensor<
                bf16,
                Chip,
                m![TalkKvHeads, TalkBatch, MaxKvChunks, KvChunk, TalkHead],
            > = alias(&kb, ..)?;
            let mut vt: HbmTensor<
                bf16,
                Chip,
                m![TalkKvHeads, TalkBatch, MaxKvChunks, KvChunk, TalkHead],
            > = alias(&vb, ..)?;
            zero_fn.forward(device, (), &mut kt, &zero_chunk_t).await?;
            zero_fn.forward(device, (), &mut vt, &zero_chunk_t).await?;
            ks.push(kt);
            vs.push(vt);
        }
        *self
            .talk_kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(TalkKvState::Pe8(TalkKv {
            k: Slice::from(ks),
            v: Slice::from(vs),
        }));
        Ok(())
    }

    async fn ensure_talk_i32_scalars(&self, device: &mut Device) -> io::Result<&[HbmBuffer]> {
        if let Some(scalars) = self.talk_i32_scalars.get() {
            return Ok(scalars);
        }
        let other = io::Error::other;
        let mut scalars = Vec::with_capacity(TalkBatch::SIZE);
        for v in 0..TalkBatch::SIZE as i32 {
            let buf = HostBufferSlice::from(&v.to_le_bytes()[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            scalars.push(buf);
        }
        Ok(self.talk_i32_scalars.get_or_init(|| scalars))
    }

    /// Prefill `row_count` prompt rows into dense `TalkKv[slot]` starting at `start_pos`.
    pub async fn fast_prefill(
        &self,
        device: &mut Device,
        slot: usize,
        start_pos: usize,
        rows_buf: &HbmBuffer,
        row_count: usize,
    ) -> io::Result<()> {
        self.fast_prefill_batch(device, &[(slot, start_pos, rows_buf, row_count)])
            .await
    }

    /// Prefill one or more prompts into dense `TalkKv`, splitting into `<= 64`-token blocks (on
    /// `pe=8`, packed into `256/128/64`) or `<= 32`-token blocks (on `pe=4`, packed into
    /// `128/96/64/32`) so multiple prompts share a single weight pass across all 28 layers.
    pub async fn fast_prefill_batch(
        &self,
        device: &mut Device,
        items: &[(usize, usize, &HbmBuffer, usize)],
    ) -> io::Result<()> {
        if let qwen3_tts::FastTalkerVariant::Pe4(fast_talker_pe4) = &self.fast_talker {
            return self
                .fast_prefill_batch_pe4(device, fast_talker_pe4, items)
                .await;
        }
        let qwen3_tts::FastTalkerVariant::Pe8(fast_talker) = &self.fast_talker else {
            unreachable!();
        };
        let other = io::Error::other;
        let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidInput, msg.to_string());
        let row_bytes = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
        let sink_pos = TalkKvCap::SIZE - 1;
        let head_bytes = 256usize;
        let rope_row_bytes = 128usize;

        struct Block<'a> {
            slot: usize,
            base_pos: usize,
            src: &'a HbmBuffer,
            offset_rows: usize,
            len: usize,
        }
        let mut blocks: Vec<Block<'_>> = Vec::new();
        for &(slot, start_pos, rows_buf, row_count) in items {
            if slot >= TalkBatch::SIZE {
                return Err(invalid("slot must be in 0..64"));
            }
            if row_count == 0 {
                continue;
            }
            if start_pos + row_count >= TalkKvCap::SIZE {
                return Err(invalid("prefill exceeds dense KV capacity 2303"));
            }
            let mut off = 0usize;
            while off < row_count {
                let len = (row_count - off).min(PrefillQBatch::SIZE);
                blocks.push(Block {
                    slot,
                    base_pos: start_pos + off,
                    src: rows_buf,
                    offset_rows: off,
                    len,
                });
                off += len;
            }
        }
        if blocks.is_empty() {
            return Ok(());
        }

        self.ensure_talk_kv(device).await?;
        let scalars = self.ensure_talk_i32_scalars(device).await?;
        let staging = if let Some(buf) = self.talk_prefill_staging.get() {
            buf
        } else {
            let zeros = vec![0u8; PrefillRows256::SIZE * row_bytes];
            let buf = HostBufferSlice::from(&zeros[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            self.talk_prefill_staging.get_or_init(|| buf)
        };

        let mut kv_guard = self
            .talk_kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(TalkKvState::Pe8(kv)) = kv_guard.as_mut() else {
            unreachable!("pe8 talk_kv initialized");
        };

        let build_block_kv = |blk: &Block<'_>| -> Vec<u8> {
            let mut kv_off = vec![0i32; TalkKvHeads::SIZE * PrefillQBatch::SIZE];
            for h in 0..TalkKvHeads::SIZE {
                let head_base = (h * TalkBatch::SIZE + blk.slot) * TalkKvCap::SIZE;
                for i in 0..PrefillQBatch::SIZE {
                    let p = if i < blk.len {
                        blk.base_pos + i
                    } else {
                        sink_pos
                    };
                    kv_off[h * PrefillQBatch::SIZE + i] = ((head_base + p) * head_bytes) as i32;
                }
            }
            kv_off.iter().flat_map(|x| x.to_le_bytes()).collect()
        };

        let mut cursor = 0usize;
        while cursor < blocks.len() {
            let rem = blocks.len() - cursor;
            if rem >= 4 {
                let grp = &blocks[cursor..cursor + 4];
                let mut copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(4);
                let mut pos_vec = vec![0i32; PrefillRows256::SIZE];
                let mut rope_vec = vec![0i32; PrefillRows256::SIZE];
                let mut kv_writes: Vec<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>> =
                    Vec::with_capacity(4);
                let mut slot_ts: Vec<HbmTensor<i32, Chip, m![1]>> = Vec::with_capacity(4);
                let mut chunk_ts: Vec<HbmTensor<i32, Chip, m![1]>> = Vec::with_capacity(4);
                for (bi, blk) in grp.iter().enumerate() {
                    let src = blk
                        .src
                        .alias(blk.offset_rows * row_bytes..(blk.offset_rows + blk.len) * row_bytes)
                        .map_err(other)?;
                    let dst_base = bi * PrefillQBatch::SIZE * row_bytes;
                    let dst = staging
                        .alias(dst_base..dst_base + blk.len * row_bytes)
                        .map_err(other)?;
                    copies.push((src, dst));
                    for i in 0..PrefillQBatch::SIZE {
                        let p = if i < blk.len {
                            blk.base_pos + i
                        } else {
                            blk.base_pos
                        };
                        pos_vec[bi * PrefillQBatch::SIZE + i] = p as i32;
                        rope_vec[bi * PrefillQBatch::SIZE + i] = (p * rope_row_bytes) as i32;
                    }
                    let kv_bytes = build_block_kv(blk);
                    kv_writes.push(alias(
                        &HostBufferSlice::from(&kv_bytes[..])
                            .to_hbm(&mut device.pdma)
                            .await
                            .map_err(other)?,
                        ..,
                    )?);
                    slot_ts.push(alias(&scalars[blk.slot], ..)?);
                    let chunks = (blk.base_pos + blk.len).div_ceil(KvChunk::SIZE).max(1);
                    chunk_ts.push(alias(&scalars[chunks], ..)?);
                }
                ops_copy(device, copies.iter_mut().map(|(s, d)| (&*s, d)))?;
                let pos_bytes: Vec<u8> = pos_vec.iter().flat_map(|x| x.to_le_bytes()).collect();
                let rope_bytes: Vec<u8> = rope_vec.iter().flat_map(|x| x.to_le_bytes()).collect();
                let input_t: HbmTensor<bf16, Chip, m![PrefillRows256, TalkHiddenAxis]> =
                    alias(staging, ..PrefillRows256::SIZE * row_bytes)?;
                let pos_t: HbmTensor<i32, Chip, m![PrefillRows256]> = alias(
                    &HostBufferSlice::from(&pos_bytes[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?;
                let rope_t: HbmTensor<i32, Chip, m![PrefillRows256]> = alias(
                    &HostBufferSlice::from(&rope_bytes[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?;
                let kv_slice = furiosa_opt_std::prelude::Slice::from(kv_writes);
                let slot_slice = furiosa_opt_std::prelude::Slice::from(slot_ts);
                let chunk_slice = furiosa_opt_std::prelude::Slice::from(chunk_ts);
                let launch = qwen3_tts::talker::FastTalkerPrefill256Launch { model: fast_talker };
                Function::new(&launch, forward)
                    .forward(
                        device,
                        (),
                        kv,
                        (
                            &input_t,
                            &pos_t,
                            &rope_t,
                            &kv_slice,
                            &slot_slice,
                            &chunk_slice,
                        ),
                    )
                    .await?;
                cursor += 4;
            } else if rem >= 2 {
                let b0 = &blocks[cursor];
                let b1 = &blocks[cursor + 1];
                let src0 = b0
                    .src
                    .alias(b0.offset_rows * row_bytes..(b0.offset_rows + b0.len) * row_bytes)
                    .map_err(other)?;
                let mut dst0 = staging.alias(..b0.len * row_bytes).map_err(other)?;
                let src1 = b1
                    .src
                    .alias(b1.offset_rows * row_bytes..(b1.offset_rows + b1.len) * row_bytes)
                    .map_err(other)?;
                let dst1_base = PrefillQBatch::SIZE * row_bytes;
                let mut dst1 = staging
                    .alias(dst1_base..dst1_base + b1.len * row_bytes)
                    .map_err(other)?;
                ops_copy(device, [(&src0, &mut dst0), (&src1, &mut dst1)])?;

                let mut pos_vec = vec![0i32; PrefillRows::SIZE];
                let mut rope_vec = vec![0i32; PrefillRows::SIZE];
                for (bi, blk) in [b0, b1].iter().enumerate() {
                    for i in 0..PrefillQBatch::SIZE {
                        let p = if i < blk.len {
                            blk.base_pos + i
                        } else {
                            blk.base_pos
                        };
                        pos_vec[bi * PrefillQBatch::SIZE + i] = p as i32;
                        rope_vec[bi * PrefillQBatch::SIZE + i] = (p * rope_row_bytes) as i32;
                    }
                }
                let pos_bytes: Vec<u8> = pos_vec.iter().flat_map(|x| x.to_le_bytes()).collect();
                let rope_bytes: Vec<u8> = rope_vec.iter().flat_map(|x| x.to_le_bytes()).collect();
                let lo_bytes = build_block_kv(b0);
                let hi_bytes = build_block_kv(b1);

                let input_t: HbmTensor<bf16, Chip, m![PrefillRows, TalkHiddenAxis]> =
                    alias(staging, ..PrefillRows::SIZE * row_bytes)?;
                let pos_t: HbmTensor<i32, Chip, m![PrefillRows]> = alias(
                    &HostBufferSlice::from(&pos_bytes[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?;
                let rope_t: HbmTensor<i32, Chip, m![PrefillRows]> = alias(
                    &HostBufferSlice::from(&rope_bytes[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?;
                let lo_t: HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]> = alias(
                    &HostBufferSlice::from(&lo_bytes[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?;
                let hi_t: HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]> = alias(
                    &HostBufferSlice::from(&hi_bytes[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?;
                let chunks0 = (b0.base_pos + b0.len).div_ceil(KvChunk::SIZE).max(1);
                let chunks1 = (b1.base_pos + b1.len).div_ceil(KvChunk::SIZE).max(1);
                let slot0_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[b0.slot], ..)?;
                let slot1_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[b1.slot], ..)?;
                let chunks0_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[chunks0], ..)?;
                let chunks1_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[chunks1], ..)?;
                let launch = qwen3_tts::talker::FastTalkerPrefillLaunch { model: fast_talker };
                Function::new(&launch, forward)
                    .forward(
                        device,
                        (),
                        kv,
                        (
                            &input_t, &pos_t, &rope_t, &lo_t, &hi_t, &slot0_t, &slot1_t,
                            &chunks0_t, &chunks1_t,
                        ),
                    )
                    .await?;
                cursor += 2;
            } else {
                let blk = &blocks[cursor];
                let src = blk
                    .src
                    .alias(blk.offset_rows * row_bytes..(blk.offset_rows + blk.len) * row_bytes)
                    .map_err(other)?;
                let mut dst = staging.alias(..blk.len * row_bytes).map_err(other)?;
                ops_copy(device, [(&src, &mut dst)])?;

                let mut pos_vec = vec![0i32; PrefillQBatch::SIZE];
                let mut rope_vec = vec![0i32; PrefillQBatch::SIZE];
                for i in 0..PrefillQBatch::SIZE {
                    let p = if i < blk.len {
                        blk.base_pos + i
                    } else {
                        blk.base_pos
                    };
                    pos_vec[i] = p as i32;
                    rope_vec[i] = (p * rope_row_bytes) as i32;
                }
                let pos_bytes: Vec<u8> = pos_vec.iter().flat_map(|x| x.to_le_bytes()).collect();
                let rope_bytes: Vec<u8> = rope_vec.iter().flat_map(|x| x.to_le_bytes()).collect();
                let kv_bytes = build_block_kv(blk);

                let input_t: HbmTensor<bf16, Chip, m![PrefillQBatch, TalkHiddenAxis]> =
                    alias(staging, ..PrefillQBatch::SIZE * row_bytes)?;
                let pos_t: HbmTensor<i32, Chip, m![PrefillQBatch]> = alias(
                    &HostBufferSlice::from(&pos_bytes[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?;
                let rope_t: HbmTensor<i32, Chip, m![PrefillQBatch]> = alias(
                    &HostBufferSlice::from(&rope_bytes[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?;
                let kv_t: HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]> = alias(
                    &HostBufferSlice::from(&kv_bytes[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?;
                let chunks = (blk.base_pos + blk.len).div_ceil(KvChunk::SIZE).max(1);
                let slot_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[blk.slot], ..)?;
                let chunks_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[chunks], ..)?;
                let launch = qwen3_tts::talker::FastTalkerPrefill64Launch { model: fast_talker };
                Function::new(&launch, forward)
                    .forward(
                        device,
                        (),
                        kv,
                        (&input_t, &pos_t, &rope_t, &kv_t, &slot_t, &chunks_t),
                    )
                    .await?;
                cursor += 1;
            }
        }
        Ok(())
    }

    /// 4-PE batched prefill packing `32`-token blocks into `192 / 160 / 128 / 96 / 64 / 32`-row launches.
    async fn fast_prefill_batch_pe4(
        &self,
        device: &mut Device,
        fast_talker: &qwen3_tts::pe4::talker::FastTalkerPe4,
        items: &[(usize, usize, &HbmBuffer, usize)],
    ) -> io::Result<()> {
        let with_flags: Vec<(usize, usize, &HbmBuffer, usize, bool)> = items
            .iter()
            .map(|&(s, p, b, c)| (s, p, b, c, false))
            .collect();
        let _ = self
            .fast_prefill_head_pe4(device, fast_talker, &with_flags)
            .await?;
        Ok(())
    }

    /// Prefill one or more prompts into dense `TalkKv`, directly emitting step-0 normalized
    /// hidden states (saved to `self.last` for `frames()`) and `[num_kept, 3072]` FP32 logits
    /// for every item with `keep_last == true` in a single 28-layer pass on 4-PE.
    pub async fn fast_prefill_head(
        &self,
        device: &mut Device,
        items: &[(usize, usize, &HbmBuffer, usize, bool)],
    ) -> io::Result<Vec<f32>> {
        if let qwen3_tts::FastTalkerVariant::Pe4(fast_talker_pe4) = &self.fast_talker {
            return self
                .fast_prefill_head_pe4(device, fast_talker_pe4, items)
                .await;
        }
        // 8-PE fallback: sequential prefill of prefix rows + decode of kept last rows.
        let other = io::Error::other;
        let row_bytes = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
        let mut pf_owned: Vec<(usize, usize, HbmBuffer, usize)> = Vec::new();
        let mut dec_slots: Vec<usize> = Vec::new();
        let mut dec_pos: Vec<usize> = Vec::new();
        let mut dec_rows: Vec<HbmBuffer> = Vec::new();
        for &(slot, start_pos, rows_buf, row_count, keep_last) in items {
            if row_count == 0 {
                continue;
            }
            if keep_last {
                if row_count > 1 {
                    let prefix = rows_buf
                        .alias(..(row_count - 1) * row_bytes)
                        .map_err(other)?;
                    pf_owned.push((slot, start_pos, prefix, row_count - 1));
                }
                let last = rows_buf
                    .alias((row_count - 1) * row_bytes..row_count * row_bytes)
                    .map_err(other)?;
                dec_slots.push(slot);
                dec_pos.push(start_pos + row_count - 1);
                dec_rows.push(last);
            } else {
                let all = rows_buf.alias(..row_count * row_bytes).map_err(other)?;
                pf_owned.push((slot, start_pos, all, row_count));
            }
        }
        if !pf_owned.is_empty() {
            let refs: Vec<(usize, usize, &HbmBuffer, usize)> = pf_owned
                .iter()
                .map(|(s, p, b, c)| (*s, *p, b, *c))
                .collect();
            self.fast_prefill_batch(device, &refs).await?;
        }
        if dec_slots.is_empty() {
            return Ok(Vec::new());
        }
        self.fast_decode(device, &dec_slots, &dec_pos, &dec_rows)
            .await
    }

    async fn fast_prefill_head_pe4(
        &self,
        device: &mut Device,
        fast_talker: &qwen3_tts::pe4::talker::FastTalkerPe4,
        items: &[(usize, usize, &HbmBuffer, usize, bool)],
    ) -> io::Result<Vec<f32>> {
        let other = io::Error::other;
        let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidInput, msg.to_string());
        let row_bytes = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
        let sink_pos = TalkKvCapPe4::SIZE - 1;
        let head_bytes = 256usize;
        let rope_row_bytes = 128usize;

        struct Block<'a> {
            slot: usize,
            base_pos: usize,
            src: &'a HbmBuffer,
            offset_rows: usize,
            len: usize,
            keep_out_idx: Option<usize>,
        }
        let mut blocks: Vec<Block<'_>> = Vec::new();
        let mut num_kept = 0usize;
        for &(slot, start_pos, rows_buf, row_count, keep_last) in items {
            if slot >= TalkBatch32::SIZE {
                return Err(invalid("slot must be in 0..32 on 4-PE half-chip"));
            }
            if row_count == 0 {
                if keep_last {
                    return Err(invalid("keep_last requires row_count > 0"));
                }
                continue;
            }
            if start_pos + row_count >= TalkKvCapPe4::SIZE {
                return Err(invalid("prefill exceeds dense KV capacity 2303"));
            }
            let out_idx = if keep_last {
                let idx = num_kept;
                num_kept += 1;
                if num_kept > TalkBatch32::SIZE {
                    return Err(invalid("at most 32 kept rows in fast_prefill_head on 4-PE"));
                }
                Some(idx)
            } else {
                None
            };
            let mut off = 0usize;
            while off < row_count {
                let len = (row_count - off).min(PrefillQBatch32::SIZE);
                let is_last_block = off + len == row_count;
                blocks.push(Block {
                    slot,
                    base_pos: start_pos + off,
                    src: rows_buf,
                    offset_rows: off,
                    len,
                    keep_out_idx: if is_last_block { out_idx } else { None },
                });
                off += len;
            }
        }
        if blocks.is_empty() {
            return Ok(Vec::new());
        }

        self.ensure_talk_kv(device).await?;
        let scalars = self.ensure_talk_i32_scalars(device).await?;
        let staging = if let Some(buf) = self.talk_prefill_staging.get() {
            buf
        } else {
            let zeros = vec![0u8; PrefillRows192::SIZE * row_bytes];
            let buf = HostBufferSlice::from(&zeros[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            self.talk_prefill_staging.get_or_init(|| buf)
        };
        let hidden_out = if let Some(buf) = self.talk_hidden_staging.get() {
            buf
        } else {
            let zeros = vec![0u8; TalkBatch32::SIZE * row_bytes];
            let buf = HostBufferSlice::from(&zeros[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            self.talk_hidden_staging.get_or_init(|| buf)
        };

        let vocab = qwen3_tts::Talked::SIZE;
        let vocab_pad = qwen3_tts::pe4::talker::TalkedPad::SIZE;
        let mut scores = vec![0.0f32; num_kept * vocab];

        let build_block_kv = |blk: &Block<'_>| -> Vec<u8> {
            let mut kv_off = vec![0i32; TalkKvHeadsPe4::SIZE * PrefillQBatch32::SIZE];
            for h in 0..TalkKvHeadsPe4::SIZE {
                let head_base = (h * TalkBatch32::SIZE + blk.slot) * TalkKvCapPe4::SIZE;
                for i in 0..PrefillQBatch32::SIZE {
                    let p = if i < blk.len {
                        blk.base_pos + i
                    } else {
                        sink_pos
                    };
                    kv_off[h * PrefillQBatch32::SIZE + i] = ((head_base + p) * head_bytes) as i32;
                }
            }
            kv_off.iter().flat_map(|x| x.to_le_bytes()).collect()
        };

        let mut cursor = 0usize;
        while cursor < blocks.len() {
            let take = (blocks.len() - cursor).min(6);
            let grp = &blocks[cursor..cursor + take];
            let total_rows = take * PrefillQBatch32::SIZE;
            let mut copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(take);
            let mut pos_vec = vec![0i32; total_rows];
            let mut rope_vec = vec![0i32; total_rows];
            let mut grp_kept: Vec<(usize, usize)> = Vec::new();
            let kv_block_bytes = TalkKvHeadsPe4::SIZE * PrefillQBatch32::SIZE * size_of::<i32>();
            let pos_bytes_len = total_rows * size_of::<i32>();
            let head_off_bytes_len = TalkBatch32::SIZE * size_of::<i32>();
            let mut packed_meta =
                Vec::with_capacity(take * kv_block_bytes + 2 * pos_bytes_len + head_off_bytes_len);
            let mut slot_ts: Vec<HbmTensor<i32, Chip, m![1]>> = Vec::with_capacity(take);
            let mut chunk_ts: Vec<HbmTensor<i32, Chip, m![1]>> = Vec::with_capacity(take);
            for (bi, blk) in grp.iter().enumerate() {
                let src = blk
                    .src
                    .alias(blk.offset_rows * row_bytes..(blk.offset_rows + blk.len) * row_bytes)
                    .map_err(other)?;
                let dst_base = bi * PrefillQBatch32::SIZE * row_bytes;
                let dst = staging
                    .alias(dst_base..dst_base + blk.len * row_bytes)
                    .map_err(other)?;
                copies.push((src, dst));
                for i in 0..PrefillQBatch32::SIZE {
                    let p = if i < blk.len {
                        blk.base_pos + i
                    } else {
                        blk.base_pos
                    };
                    pos_vec[bi * PrefillQBatch32::SIZE + i] = p as i32;
                    rope_vec[bi * PrefillQBatch32::SIZE + i] = (p * rope_row_bytes) as i32;
                }
                if let Some(out_idx) = blk.keep_out_idx {
                    grp_kept.push((out_idx, bi * PrefillQBatch32::SIZE + blk.len - 1));
                }
                packed_meta.extend_from_slice(&build_block_kv(blk));
                slot_ts.push(alias(&scalars[blk.slot], ..)?);
                let chunks = (blk.base_pos + blk.len).div_ceil(KvChunkPe4::SIZE).max(1);
                chunk_ts.push(alias(&scalars[chunks], ..)?);
            }
            for x in &pos_vec {
                packed_meta.extend_from_slice(&x.to_le_bytes());
            }
            for x in &rope_vec {
                packed_meta.extend_from_slice(&x.to_le_bytes());
            }
            let has_head = !grp_kept.is_empty();
            if has_head {
                let mut head_offs = [0i32; TalkBatch32::SIZE];
                for (k, &(_, row_in_grp)) in grp_kept.iter().enumerate() {
                    head_offs[k] = (row_in_grp * row_bytes) as i32;
                }
                for x in &head_offs {
                    packed_meta.extend_from_slice(&x.to_le_bytes());
                }
            }
            ops_copy(device, copies.iter_mut().map(|(s, d)| (&*s, d)))?;
            let meta_buf = HostBufferSlice::from(&packed_meta[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            let mut kv_writes: Vec<HbmTensor<i32, Chip, m![TalkKvHeadsPe4, PrefillQBatch32]>> =
                Vec::with_capacity(take);
            for bi in 0..take {
                kv_writes.push(alias(
                    &meta_buf,
                    bi * kv_block_bytes..(bi + 1) * kv_block_bytes,
                )?);
            }
            let pos_off = take * kv_block_bytes;
            let rope_off = pos_off + pos_bytes_len;
            let head_off = rope_off + pos_bytes_len;
            let pos_buf = meta_buf.alias(pos_off..rope_off).map_err(other)?;
            let rope_buf = meta_buf.alias(rope_off..head_off).map_err(other)?;
            let kv_slice = Slice::from(kv_writes);
            let slot_slice = Slice::from(slot_ts);
            let chunk_slice = Slice::from(chunk_ts);
            let last_pf_waves = grp.last().map_or(4, |b| b.len.div_ceil(8).clamp(1, 4));
            let last_pf_waves_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[last_pf_waves], ..)?;

            if !has_head {
                let mut kv_guard = self
                    .talk_kv
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let Some(TalkKvState::Pe4(kv)) = kv_guard.as_mut() else {
                    unreachable!("pe4 talk_kv initialized");
                };
                macro_rules! launch_pf {
                    ($rows_ty:ty) => {{
                        let input_t: HbmTensor<bf16, Chip, m![$rows_ty, TalkHiddenPe4]> =
                            alias(staging, ..<$rows_ty>::SIZE * row_bytes)?;
                        let pos_t: HbmTensor<i32, Chip, m![$rows_ty]> = alias(&pos_buf, ..)?;
                        let rope_t: HbmTensor<i32, Chip, m![$rows_ty]> = alias(&rope_buf, ..)?;
                        let launch = qwen3_tts::pe4::talker::FastTalkerPe4PrefillLaunch::<$rows_ty> {
                            model: fast_talker,
                            rows: PhantomData,
                        };
                        Function::new(&launch, forward_pe4)
                            .forward(
                                device,
                                (),
                                kv,
                                (
                                    &input_t,
                                    &pos_t,
                                    &rope_t,
                                    &kv_slice,
                                    &slot_slice,
                                    &chunk_slice,
                                    &last_pf_waves_t,
                                ),
                            )
                            .await?;
                    }};
                }
                match take {
                    6 => launch_pf!(PrefillRows192),
                    5 => launch_pf!(PrefillRows160),
                    4 => launch_pf!(PrefillRows128),
                    3 => launch_pf!(PrefillRows96),
                    2 => launch_pf!(PrefillRows64),
                    1 => launch_pf!(PrefillQBatch32),
                    _ => unreachable!(),
                }
            } else {
                let head_offs_t: HbmTensor<i32, Chip, m![TalkBatch32]> =
                    alias(&meta_buf, head_off..head_off + head_off_bytes_len)?;
                let head_waves = grp_kept.len().div_ceil(8).clamp(1, 4);
                let head_waves_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[head_waves], ..)?;
                let (h_norm, logits) = {
                    let mut kv_guard = self
                        .talk_kv
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let Some(TalkKvState::Pe4(kv)) = kv_guard.as_mut() else {
                        unreachable!("pe4 talk_kv initialized");
                    };
                    macro_rules! launch_pf_head {
                        ($rows_ty:ty) => {{
                            let input_t: HbmTensor<bf16, Chip, m![$rows_ty, TalkHiddenPe4]> =
                                alias(staging, ..<$rows_ty>::SIZE * row_bytes)?;
                            let pos_t: HbmTensor<i32, Chip, m![$rows_ty]> = alias(&pos_buf, ..)?;
                            let rope_t: HbmTensor<i32, Chip, m![$rows_ty]> = alias(&rope_buf, ..)?;
                            let launch = qwen3_tts::pe4::talker::FastTalkerPe4PrefillHeadLaunch::<
                                $rows_ty,
                            > {
                                model: fast_talker,
                                rows: PhantomData,
                            };
                            Function::new(&launch, forward_pe4)
                                .forward(
                                    device,
                                    (),
                                    kv,
                                    (
                                        &input_t,
                                        &pos_t,
                                        &rope_t,
                                        &kv_slice,
                                        &slot_slice,
                                        &chunk_slice,
                                        &head_offs_t,
                                        &head_waves_t,
                                        &last_pf_waves_t,
                                    ),
                                )
                                .await?
                        }};
                    }
                    match take {
                        6 => launch_pf_head!(PrefillRows192),
                        5 => launch_pf_head!(PrefillRows160),
                        4 => launch_pf_head!(PrefillRows128),
                        3 => launch_pf_head!(PrefillRows96),
                        2 => launch_pf_head!(PrefillRows64),
                        1 => launch_pf_head!(PrefillQBatch32),
                        _ => unreachable!(),
                    }
                };
                let h_buf = h_norm.into_buffer();
                let mut h_copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(grp_kept.len());
                for (k, &(out_idx, _)) in grp_kept.iter().enumerate() {
                    h_copies.push((
                        h_buf
                            .alias(k * row_bytes..(k + 1) * row_bytes)
                            .map_err(other)?,
                        hidden_out
                            .alias(out_idx * row_bytes..(out_idx + 1) * row_bytes)
                            .map_err(other)?,
                    ));
                }
                ops_copy(device, h_copies.iter_mut().map(|(from, to)| (&*from, to)))?;

                let dl_rows = head_waves * 8;
                let dl_bytes = dl_rows * vocab_pad * 2;
                let mut raw = vec![0u8; dl_bytes];
                logits
                    .into_buffer()
                    .alias(..dl_bytes)
                    .map_err(other)?
                    .to_host(&mut device.pdma)
                    .output(&mut raw[..])
                    .await
                    .map_err(other)?;
                for (k, &(out_idx, _)) in grp_kept.iter().enumerate() {
                    let base = k * vocab_pad * 2;
                    let dst = &mut scores[out_idx * vocab..(out_idx + 1) * vocab];
                    for v in 0..vocab {
                        let bits = u16::from_le_bytes([raw[base + v * 2], raw[base + v * 2 + 1]]);
                        dst[v] = bf16::from_bits(bits).to_f32();
                    }
                }
            }
            cursor += take;
        }
        if num_kept > 0 {
            let saved = Rows::new(&hidden_out.alias(..).map_err(other)?, 0..num_kept)?;
            *self
                .last
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(saved);
        }
        Ok(scores)
    }

    /// Fused mixed prefill + decode step: packs up to 32 active decode rows and 32/64/96/128/160
    /// prefill rows into ONE 28-layer BF16 weight read on 4-PE, saving active decode hidden states
    /// to `self.last` for `frames()` and returning `[len(decode_slots), 3072]` FP32 scores.
    pub async fn fast_mixed_step(
        &self,
        device: &mut Device,
        prefill_items: &[(usize, usize, &HbmBuffer, usize)],
        decode_slots: &[usize],
        decode_positions: &[usize],
        decode_rows: &[HbmBuffer],
    ) -> io::Result<Vec<f32>> {
        if decode_slots.is_empty() {
            self.fast_prefill_batch(device, prefill_items).await?;
            return Ok(Vec::new());
        }
        if let qwen3_tts::FastTalkerVariant::Pe4(fast_talker_pe4) = &self.fast_talker {
            return self
                .fast_mixed_step_pe4(
                    device,
                    fast_talker_pe4,
                    prefill_items,
                    decode_slots,
                    decode_positions,
                    decode_rows,
                )
                .await;
        }
        // 8-PE fallback: sequential prefill + decode.
        if !prefill_items.is_empty() {
            self.fast_prefill_batch(device, prefill_items).await?;
        }
        self.fast_decode(device, decode_slots, decode_positions, decode_rows)
            .await
    }

    async fn fast_mixed_step_pe4(
        &self,
        device: &mut Device,
        fast_talker: &qwen3_tts::pe4::talker::FastTalkerPe4,
        prefill_items: &[(usize, usize, &HbmBuffer, usize)],
        decode_slots: &[usize],
        decode_positions: &[usize],
        decode_rows: &[HbmBuffer],
    ) -> io::Result<Vec<f32>> {
        let other = io::Error::other;
        let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidInput, msg.to_string());
        let count = decode_slots.len();
        if count != decode_positions.len()
            || count != decode_rows.len()
            || count > TalkBatch32::SIZE
        {
            return Err(invalid(
                "decode slots, positions, and rows must match and have len <= 32 on 4-PE half-chip",
            ));
        }

        let row_bytes = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
        let sink_pos = TalkKvCapPe4::SIZE - 1;
        let head_bytes = 256usize;
        let rope_row_bytes = 128usize;

        struct PfBlock<'a> {
            slot: usize,
            base_pos: usize,
            src: &'a HbmBuffer,
            offset_rows: usize,
            len: usize,
        }
        let mut blocks: Vec<PfBlock<'_>> = Vec::new();
        for &(slot, start_pos, rows_buf, row_count) in prefill_items {
            if slot >= TalkBatch32::SIZE {
                return Err(invalid("prefill slot must be in 0..32 on 4-PE half-chip"));
            }
            if row_count == 0 {
                continue;
            }
            if start_pos + row_count >= TalkKvCapPe4::SIZE {
                return Err(invalid("prefill exceeds dense KV capacity 2303"));
            }
            let mut off = 0usize;
            while off < row_count {
                let len = (row_count - off).min(PrefillQBatch32::SIZE);
                blocks.push(PfBlock {
                    slot,
                    base_pos: start_pos + off,
                    src: rows_buf,
                    offset_rows: off,
                    len,
                });
                off += len;
            }
        }
        if blocks.is_empty() {
            return self
                .fast_decode_pe4(
                    device,
                    fast_talker,
                    decode_slots,
                    decode_positions,
                    decode_rows,
                )
                .await;
        }

        // If > 3 prefill blocks (96 rows), run the leading blocks via fast_prefill_batch_pe4 first
        // so ascending position order per slot is preserved, then fuse the final <= 3 blocks with
        // decode (PrefillRows64/96/128; avoids furiosa-opt rev 0b224af middle-tile corruption on
        // 5/6-tile mixed kernels while keeping 6-block PrefillLaunch for prefix chunks).
        const MAX_MIXED_PF_BLOCKS: usize = 3;
        let mixed_start = blocks.len().saturating_sub(MAX_MIXED_PF_BLOCKS);
        if mixed_start > 0 {
            let mut prefix_bufs: Vec<(usize, usize, HbmBuffer, usize)> =
                Vec::with_capacity(mixed_start);
            for blk in &blocks[..mixed_start] {
                let sub = blk
                    .src
                    .alias(blk.offset_rows * row_bytes..(blk.offset_rows + blk.len) * row_bytes)
                    .map_err(other)?;
                prefix_bufs.push((blk.slot, blk.base_pos, sub, blk.len));
            }
            let prefix_refs: Vec<(usize, usize, &HbmBuffer, usize)> = prefix_bufs
                .iter()
                .map(|(s, p, b, c)| (*s, *p, b, *c))
                .collect();
            self.fast_prefill_batch_pe4(device, fast_talker, &prefix_refs)
                .await?;
        }
        let pf_grp = &blocks[mixed_start..];
        let p_take = pf_grp.len(); // 1..=3
        let total_rows = (1 + p_take) * PrefillQBatch32::SIZE;

        self.ensure_talk_kv(device).await?;
        let scalars = self.ensure_talk_i32_scalars(device).await?;
        let staging = if let Some(buf) = self.talk_prefill_staging.get() {
            buf
        } else {
            let zeros = vec![0u8; PrefillRows192::SIZE * row_bytes];
            let buf = HostBufferSlice::from(&zeros[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            self.talk_prefill_staging.get_or_init(|| buf)
        };
        let hidden_out = if let Some(buf) = self.talk_hidden_staging.get() {
            buf
        } else {
            let zeros = vec![0u8; TalkBatch32::SIZE * row_bytes];
            let buf = HostBufferSlice::from(&zeros[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            self.talk_hidden_staging.get_or_init(|| buf)
        };

        let mut active_slot = [false; TalkBatch32::SIZE];
        let mut pos_vec = vec![0i32; total_rows];
        let mut rope_vec = vec![0i32; total_rows];
        let mut max_pos = 0usize;
        let mut max_slot = 0usize;
        let mut copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(count + p_take);
        for i in 0..count {
            let s = decode_slots[i];
            let p = decode_positions[i];
            if s >= TalkBatch32::SIZE || p >= sink_pos {
                return Err(invalid("slot >= 32 or pos >= 2303"));
            }
            if active_slot[s] {
                return Err(invalid("duplicate decode slot in fast_mixed_step"));
            }
            active_slot[s] = true;
            pos_vec[s] = p as i32;
            rope_vec[s] = (p * rope_row_bytes) as i32;
            max_pos = max_pos.max(p);
            max_slot = max_slot.max(s);
            copies.push((
                decode_rows[i].alias(..row_bytes).map_err(other)?,
                staging
                    .alias(s * row_bytes..(s + 1) * row_bytes)
                    .map_err(other)?,
            ));
        }
        let dec_active_chunks = (max_pos + 1).div_ceil(KvChunkPe4::SIZE).max(1);
        let dec_active_waves = (max_slot / 8) + 1;

        let kv_block_bytes = TalkKvHeadsPe4::SIZE * TalkBatch32::SIZE * size_of::<i32>();
        let pos_bytes_len = total_rows * size_of::<i32>();
        let mut packed_meta = Vec::with_capacity((1 + p_take) * kv_block_bytes + 2 * pos_bytes_len);

        // Tile 0: decode KV write offsets.
        for h in 0..TalkKvHeadsPe4::SIZE {
            for s in 0..TalkBatch32::SIZE {
                let p = if active_slot[s] {
                    pos_vec[s] as usize
                } else {
                    sink_pos
                };
                let off =
                    (((h * TalkBatch32::SIZE + s) * TalkKvCapPe4::SIZE + p) * head_bytes) as i32;
                packed_meta.extend_from_slice(&off.to_le_bytes());
            }
        }

        // Tiles 1..=p_take: prefill blocks.
        let mut pf_slot_ts: Vec<HbmTensor<i32, Chip, m![1]>> = Vec::with_capacity(p_take);
        let mut pf_chunk_ts: Vec<HbmTensor<i32, Chip, m![1]>> = Vec::with_capacity(p_take);
        for (pi, blk) in pf_grp.iter().enumerate() {
            let tile = pi + 1;
            let src = blk
                .src
                .alias(blk.offset_rows * row_bytes..(blk.offset_rows + blk.len) * row_bytes)
                .map_err(other)?;
            let dst_base = tile * PrefillQBatch32::SIZE * row_bytes;
            let dst = staging
                .alias(dst_base..dst_base + blk.len * row_bytes)
                .map_err(other)?;
            copies.push((src, dst));
            for i in 0..PrefillQBatch32::SIZE {
                let p = if i < blk.len {
                    blk.base_pos + i
                } else {
                    blk.base_pos
                };
                pos_vec[tile * PrefillQBatch32::SIZE + i] = p as i32;
                rope_vec[tile * PrefillQBatch32::SIZE + i] = (p * rope_row_bytes) as i32;
            }
            for h in 0..TalkKvHeadsPe4::SIZE {
                let head_base = (h * TalkBatch32::SIZE + blk.slot) * TalkKvCapPe4::SIZE;
                for i in 0..PrefillQBatch32::SIZE {
                    let p = if i < blk.len {
                        blk.base_pos + i
                    } else {
                        sink_pos
                    };
                    let off = ((head_base + p) * head_bytes) as i32;
                    packed_meta.extend_from_slice(&off.to_le_bytes());
                }
            }
            pf_slot_ts.push(alias(&scalars[blk.slot], ..)?);
            let chunks = (blk.base_pos + blk.len).div_ceil(KvChunkPe4::SIZE).max(1);
            pf_chunk_ts.push(alias(&scalars[chunks], ..)?);
        }
        for x in &pos_vec {
            packed_meta.extend_from_slice(&x.to_le_bytes());
        }
        for x in &rope_vec {
            packed_meta.extend_from_slice(&x.to_le_bytes());
        }

        ops_copy(device, copies.iter_mut().map(|(s, d)| (&*s, d)))?;
        let meta_buf = HostBufferSlice::from(&packed_meta[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
        let dec_kv_off_t: HbmTensor<i32, Chip, m![TalkKvHeadsPe4, TalkBatch32]> =
            alias(&meta_buf, 0..kv_block_bytes)?;
        let mut pf_kv_writes: Vec<HbmTensor<i32, Chip, m![TalkKvHeadsPe4, PrefillQBatch32]>> =
            Vec::with_capacity(p_take);
        for pi in 0..p_take {
            let lo = (pi + 1) * kv_block_bytes;
            pf_kv_writes.push(alias(&meta_buf, lo..lo + kv_block_bytes)?);
        }
        let pos_off = (1 + p_take) * kv_block_bytes;
        let rope_off = pos_off + pos_bytes_len;
        let pos_buf = meta_buf.alias(pos_off..rope_off).map_err(other)?;
        let rope_buf = meta_buf
            .alias(rope_off..rope_off + pos_bytes_len)
            .map_err(other)?;
        let dec_chunks_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[dec_active_chunks], ..)?;
        let dec_waves_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[dec_active_waves], ..)?;
        let last_pf_waves = pf_grp.last().map_or(4, |b| b.len.div_ceil(8).clamp(1, 4));
        let last_pf_waves_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[last_pf_waves], ..)?;
        let pf_kv_slice = Slice::from(pf_kv_writes);
        let pf_slot_slice = Slice::from(pf_slot_ts);
        let pf_chunk_slice = Slice::from(pf_chunk_ts);

        let (h_norm, logits) = {
            let mut kv_guard = self
                .talk_kv
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(TalkKvState::Pe4(kv)) = kv_guard.as_mut() else {
                unreachable!("pe4 talk_kv initialized");
            };
            macro_rules! launch_mixed {
                ($rows_ty:ty) => {{
                    let input_t: HbmTensor<bf16, Chip, m![$rows_ty, TalkHiddenPe4]> =
                        alias(staging, ..<$rows_ty>::SIZE * row_bytes)?;
                    let pos_t: HbmTensor<i32, Chip, m![$rows_ty]> = alias(&pos_buf, ..)?;
                    let rope_t: HbmTensor<i32, Chip, m![$rows_ty]> = alias(&rope_buf, ..)?;
                    let launch = qwen3_tts::pe4::talker::FastTalkerPe4MixedLaunch::<$rows_ty> {
                        model: fast_talker,
                        rows: PhantomData,
                    };
                    Function::new(&launch, forward_pe4)
                        .forward(
                            device,
                            (),
                            kv,
                            (
                                &input_t,
                                &pos_t,
                                &rope_t,
                                &dec_kv_off_t,
                                &dec_chunks_t,
                                &dec_waves_t,
                                &pf_kv_slice,
                                &pf_slot_slice,
                                &pf_chunk_slice,
                                &last_pf_waves_t,
                            ),
                        )
                        .await?
                }};
            }
            match p_take {
                1 => launch_mixed!(PrefillRows64),
                2 => launch_mixed!(PrefillRows96),
                3 => launch_mixed!(PrefillRows128),
                _ => unreachable!(),
            }
        };

        let h_buf = h_norm.into_buffer();
        let mut h_copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(count);
        for (i, &s) in decode_slots.iter().enumerate() {
            h_copies.push((
                h_buf
                    .alias(s * row_bytes..(s + 1) * row_bytes)
                    .map_err(other)?,
                hidden_out
                    .alias(i * row_bytes..(i + 1) * row_bytes)
                    .map_err(other)?,
            ));
        }
        ops_copy(device, h_copies.iter_mut().map(|(from, to)| (&*from, to)))?;
        let saved = Rows::new(&hidden_out.alias(..).map_err(other)?, 0..count)?;
        *self
            .last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(saved);

        let vocab = qwen3_tts::Talked::SIZE;
        let vocab_pad = qwen3_tts::pe4::talker::TalkedPad::SIZE;
        let dl_bytes = dec_active_waves * 8 * vocab_pad * 2;
        let mut raw = vec![0u8; dl_bytes];
        logits
            .into_buffer()
            .alias(..dl_bytes)
            .map_err(other)?
            .to_host(&mut device.pdma)
            .output(&mut raw[..])
            .await
            .map_err(other)?;
        let mut scores = Vec::with_capacity(count * vocab);
        for &s in decode_slots {
            let base = s * vocab_pad * 2;
            for v in 0..vocab {
                let bits = u16::from_le_bytes([raw[base + v * 2], raw[base + v * 2 + 1]]);
                scores.push(bf16::from_bits(bits).to_f32());
            }
        }
        Ok(scores)
    }

    /// Decode one step across `slots.len() <= max_slots()` active streams via single-launch
    /// `FastTalkerDecodeLaunch` (8-PE) or `FastTalkerPe4DecodeLaunch` (4-PE). Saves active
    /// streams' normalized hidden rows into `self.last` for `frames()`, and returns
    /// `[count, 3072]` FP32 scores on host.
    pub async fn fast_decode(
        &self,
        device: &mut Device,
        slots: &[usize],
        positions: &[usize],
        rows: &[HbmBuffer],
    ) -> io::Result<Vec<f32>> {
        if let qwen3_tts::FastTalkerVariant::Pe4(fast_talker_pe4) = &self.fast_talker {
            return self
                .fast_decode_pe4(device, fast_talker_pe4, slots, positions, rows)
                .await;
        }
        let qwen3_tts::FastTalkerVariant::Pe8(fast_talker) = &self.fast_talker else {
            unreachable!();
        };
        let other = io::Error::other;
        let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidInput, msg.to_string());
        let count = slots.len();
        if count != positions.len() || count != rows.len() || count > TalkBatch::SIZE {
            return Err(invalid(
                "slots, positions, and rows must match and have len <= 64",
            ));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        self.ensure_talk_kv(device).await?;
        let row_bytes = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
        let staging = if let Some(buf) = self.talk_decode_staging.get() {
            buf
        } else {
            let zeros = vec![0u8; TalkBatch::SIZE * row_bytes];
            let buf = HostBufferSlice::from(&zeros[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            self.talk_decode_staging.get_or_init(|| buf)
        };
        let hidden_out = if let Some(buf) = self.talk_hidden_staging.get() {
            buf
        } else {
            let buf = HbmBuffer::alloc(device, TalkBatch::SIZE * row_bytes).map_err(other)?;
            self.talk_hidden_staging.get_or_init(|| buf)
        };

        let sink_pos = TalkKvCap::SIZE - 1;
        let head_bytes = 256usize;
        let rope_row_bytes = 128usize;

        let mut active_slot = [false; TalkBatch::SIZE];
        let mut pos_vec = vec![0i32; TalkBatch::SIZE];
        let mut rope_vec = vec![0i32; TalkBatch::SIZE];
        let mut max_pos = 0usize;
        let mut in_copies: Vec<(&HbmBuffer, HbmBuffer)> = Vec::with_capacity(count);
        for i in 0..count {
            let s = slots[i];
            let p = positions[i];
            if s >= TalkBatch::SIZE || p >= sink_pos {
                return Err(invalid("slot >= 64 or pos >= 2303"));
            }
            if active_slot[s] {
                return Err(invalid("duplicate slot in fast_decode"));
            }
            active_slot[s] = true;
            pos_vec[s] = p as i32;
            rope_vec[s] = (p * rope_row_bytes) as i32;
            max_pos = max_pos.max(p);
            in_copies.push((
                &rows[i],
                staging
                    .alias(s * row_bytes..(s + 1) * row_bytes)
                    .map_err(other)?,
            ));
        }
        ops_copy(device, in_copies.iter_mut().map(|(from, to)| (*from, to)))?;

        let mut kv_off = vec![0i32; TalkKvHeads::SIZE * TalkBatch::SIZE];
        for h in 0..TalkKvHeads::SIZE {
            for s in 0..TalkBatch::SIZE {
                let p = if active_slot[s] {
                    pos_vec[s] as usize
                } else {
                    sink_pos
                };
                kv_off[h * TalkBatch::SIZE + s] =
                    (((h * TalkBatch::SIZE + s) * TalkKvCap::SIZE + p) * head_bytes) as i32;
            }
        }
        let active_chunks = (max_pos + 1).div_ceil(KvChunk::SIZE).max(1) as i32;
        let pos_bytes: Vec<u8> = pos_vec.iter().flat_map(|x| x.to_le_bytes()).collect();
        let rope_bytes: Vec<u8> = rope_vec.iter().flat_map(|x| x.to_le_bytes()).collect();
        let kv_bytes: Vec<u8> = kv_off.iter().flat_map(|x| x.to_le_bytes()).collect();

        let input_t: HbmTensor<bf16, Chip, m![TalkBatch, TalkHiddenAxis]> = alias(staging, ..)?;
        let pos_t: HbmTensor<i32, Chip, m![TalkBatch]> = alias(
            &HostBufferSlice::from(&pos_bytes[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?,
            ..,
        )?;
        let rope_t: HbmTensor<i32, Chip, m![TalkBatch]> = alias(
            &HostBufferSlice::from(&rope_bytes[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?,
            ..,
        )?;
        let kv_off_t: HbmTensor<i32, Chip, m![TalkKvHeads, TalkBatch]> = alias(
            &HostBufferSlice::from(&kv_bytes[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?,
            ..,
        )?;
        let chunks_t: HbmTensor<i32, Chip, m![1]> = alias(
            &HostBufferSlice::from(&active_chunks.to_le_bytes()[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?,
            ..,
        )?;

        let launch = qwen3_tts::talker::FastTalkerDecodeLaunch { model: fast_talker };
        let (h_norm, logits) = {
            let mut kv_guard = self
                .talk_kv
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(TalkKvState::Pe8(kv)) = kv_guard.as_mut() else {
                unreachable!("pe8 talk_kv initialized");
            };
            Function::new(&launch, forward)
                .forward(
                    device,
                    (),
                    kv,
                    (&input_t, &pos_t, &rope_t, &kv_off_t, &chunks_t),
                )
                .await?
        };

        // Pack active slots' hidden rows `[count, 2048]` into `self.last` for `frames()`.
        let h_buf = h_norm.into_buffer();
        let mut h_copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(count);
        for (i, &s) in slots.iter().enumerate() {
            h_copies.push((
                h_buf
                    .alias(s * row_bytes..(s + 1) * row_bytes)
                    .map_err(other)?,
                hidden_out
                    .alias(i * row_bytes..(i + 1) * row_bytes)
                    .map_err(other)?,
            ));
        }
        ops_copy(device, h_copies.iter_mut().map(|(from, to)| (&*from, to)))?;
        let saved = Rows::new(&hidden_out.alias(..).map_err(other)?, 0..count)?;
        *self
            .last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(saved);

        // Read BF16 logits `[64, 4096]` once and unpack active slots' `[0..3072)` as FP32 `[count, 3072]`.
        let vocab = qwen3_tts::Talked::SIZE;
        let vocab_pad = qwen3_tts::talker::TalkedPad::SIZE;
        let mut raw = vec![0u8; TalkBatch::SIZE * vocab_pad * 2];
        logits
            .into_buffer()
            .to_host(&mut device.pdma)
            .output(&mut raw[..])
            .await
            .map_err(other)?;
        let mut scores = Vec::with_capacity(count * vocab);
        for &s in slots {
            let base = s * vocab_pad * 2;
            for v in 0..vocab {
                let bits = u16::from_le_bytes([raw[base + v * 2], raw[base + v * 2 + 1]]);
                scores.push(bf16::from_bits(bits).to_f32());
            }
        }
        Ok(scores)
    }

    async fn fast_decode_pe4(
        &self,
        device: &mut Device,
        fast_talker: &qwen3_tts::pe4::talker::FastTalkerPe4,
        slots: &[usize],
        positions: &[usize],
        rows: &[HbmBuffer],
    ) -> io::Result<Vec<f32>> {
        let other = io::Error::other;
        let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidInput, msg.to_string());
        let count = slots.len();
        if count != positions.len() || count != rows.len() || count > TalkBatch32::SIZE {
            return Err(invalid(
                "slots, positions, and rows must match and have len <= 32 on 4-PE half-chip",
            ));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        self.ensure_talk_kv(device).await?;
        let scalars = self.ensure_talk_i32_scalars(device).await?;
        let row_bytes = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
        let staging = if let Some(buf) = self.talk_decode_staging.get() {
            buf
        } else {
            let zeros = vec![0u8; TalkBatch32::SIZE * row_bytes];
            let buf = HostBufferSlice::from(&zeros[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            self.talk_decode_staging.get_or_init(|| buf)
        };
        let hidden_out = if let Some(buf) = self.talk_hidden_staging.get() {
            buf
        } else {
            let zeros = vec![0u8; TalkBatch32::SIZE * row_bytes];
            let buf = HostBufferSlice::from(&zeros[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            self.talk_hidden_staging.get_or_init(|| buf)
        };

        let sink_pos = TalkKvCapPe4::SIZE - 1;
        let head_bytes = 256usize;
        let rope_row_bytes = 128usize;

        let mut active_slot = [false; TalkBatch32::SIZE];
        let mut pos_vec = [0i32; TalkBatch32::SIZE];
        let mut rope_vec = [0i32; TalkBatch32::SIZE];
        let mut max_pos = 0usize;
        let mut max_slot = 0usize;
        let mut in_copies: Vec<(&HbmBuffer, HbmBuffer)> = Vec::with_capacity(count);
        for i in 0..count {
            let s = slots[i];
            let p = positions[i];
            if s >= TalkBatch32::SIZE || p >= sink_pos {
                return Err(invalid("slot >= 32 or pos >= 2303"));
            }
            if active_slot[s] {
                return Err(invalid("duplicate slot in fast_decode"));
            }
            active_slot[s] = true;
            pos_vec[s] = p as i32;
            rope_vec[s] = (p * rope_row_bytes) as i32;
            max_pos = max_pos.max(p);
            max_slot = max_slot.max(s);
            in_copies.push((
                &rows[i],
                staging
                    .alias(s * row_bytes..(s + 1) * row_bytes)
                    .map_err(other)?,
            ));
        }
        ops_copy(device, in_copies.iter_mut().map(|(from, to)| (*from, to)))?;

        // Pack kv_off (1024 B) + pos (128 B) + rope (128 B) into ONE PDMA upload.
        let kv_bytes_len = TalkKvHeadsPe4::SIZE * TalkBatch32::SIZE * size_of::<i32>();
        let pos_bytes_len = TalkBatch32::SIZE * size_of::<i32>();
        let mut packed_meta = Vec::with_capacity(kv_bytes_len + 2 * pos_bytes_len);
        for h in 0..TalkKvHeadsPe4::SIZE {
            for s in 0..TalkBatch32::SIZE {
                let p = if active_slot[s] {
                    pos_vec[s] as usize
                } else {
                    sink_pos
                };
                let off =
                    (((h * TalkBatch32::SIZE + s) * TalkKvCapPe4::SIZE + p) * head_bytes) as i32;
                packed_meta.extend_from_slice(&off.to_le_bytes());
            }
        }
        for x in &pos_vec {
            packed_meta.extend_from_slice(&x.to_le_bytes());
        }
        for x in &rope_vec {
            packed_meta.extend_from_slice(&x.to_le_bytes());
        }
        let active_chunks = (max_pos + 1).div_ceil(KvChunkPe4::SIZE).max(1);
        let active_waves = (max_slot / 8) + 1;

        let input_t: HbmTensor<bf16, Chip, m![TalkBatch32, TalkHiddenPe4]> = alias(staging, ..)?;
        let meta_buf = HostBufferSlice::from(&packed_meta[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
        let kv_off_t: HbmTensor<i32, Chip, m![TalkKvHeadsPe4, TalkBatch32]> =
            alias(&meta_buf, 0..kv_bytes_len)?;
        let pos_t: HbmTensor<i32, Chip, m![TalkBatch32]> =
            alias(&meta_buf, kv_bytes_len..kv_bytes_len + pos_bytes_len)?;
        let rope_t: HbmTensor<i32, Chip, m![TalkBatch32]> = alias(
            &meta_buf,
            kv_bytes_len + pos_bytes_len..kv_bytes_len + 2 * pos_bytes_len,
        )?;
        let chunks_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[active_chunks], ..)?;
        let waves_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[active_waves], ..)?;

        let launch = qwen3_tts::pe4::talker::FastTalkerPe4DecodeLaunch { model: fast_talker };
        let (h_norm, logits) = {
            let mut kv_guard = self
                .talk_kv
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(TalkKvState::Pe4(kv)) = kv_guard.as_mut() else {
                unreachable!("pe4 talk_kv initialized");
            };
            Function::new(&launch, forward_pe4)
                .forward(
                    device,
                    (),
                    kv,
                    (&input_t, &pos_t, &rope_t, &kv_off_t, &chunks_t, &waves_t),
                )
                .await?
        };

        let h_buf = h_norm.into_buffer();
        let mut h_copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(count);
        for (i, &s) in slots.iter().enumerate() {
            h_copies.push((
                h_buf
                    .alias(s * row_bytes..(s + 1) * row_bytes)
                    .map_err(other)?,
                hidden_out
                    .alias(i * row_bytes..(i + 1) * row_bytes)
                    .map_err(other)?,
            ));
        }
        ops_copy(device, h_copies.iter_mut().map(|(from, to)| (&*from, to)))?;
        let saved = Rows::new(&hidden_out.alias(..).map_err(other)?, 0..count)?;
        *self
            .last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(saved);

        let vocab = qwen3_tts::Talked::SIZE;
        let vocab_pad = qwen3_tts::pe4::talker::TalkedPad::SIZE;
        let dl_bytes = active_waves * 8 * vocab_pad * 2;
        let mut raw = vec![0u8; dl_bytes];
        logits
            .into_buffer()
            .alias(..dl_bytes)
            .map_err(other)?
            .to_host(&mut device.pdma)
            .output(&mut raw[..])
            .await
            .map_err(other)?;
        let mut scores = Vec::with_capacity(count * vocab);
        for &s in slots {
            let base = s * vocab_pad * 2;
            for v in 0..vocab {
                let bits = u16::from_le_bytes([raw[base + v * 2], raw[base + v * 2 + 1]]);
                scores.push(bf16::from_bits(bits).to_f32());
            }
        }
        Ok(scores)
    }

    async fn ensure_pred_sampling(
        &self,
        device: &mut Device,
        sampling: Sampling,
    ) -> io::Result<()> {
        let other = io::Error::other;
        let greedy = sampling.temperature <= 0.0;
        let samp_key = (
            sampling.temperature.to_bits(),
            sampling.top_k,
            sampling.top_p.to_bits(),
        );
        let already = self
            .pred_sampling
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|c| c.key)
            == Some(samp_key);
        if already {
            return Ok(());
        }
        let inv_temp_val: f32 = if greedy {
            1.0
        } else {
            1.0 / sampling.temperature
        };
        let top_p_val: f32 = if greedy {
            1.0
        } else {
            sampling.top_p.clamp(1e-6, 1.0)
        };
        let k_limit = if greedy {
            1
        } else if sampling.top_k == 0 || sampling.top_k >= TopK50::SIZE {
            TopK50::SIZE
        } else {
            sampling.top_k
        };
        let k_steps_val: i32 = if greedy { 1 } else { k_limit as i32 };
        let apply_top_p_val: i32 = if !greedy && top_p_val < 1.0 { 1 } else { 0 };
        let mut k_mask_bytes = Vec::with_capacity(TopK50::SIZE * 8 * 4);
        for k in 0..TopK50::SIZE {
            let v: f32 = if k < k_limit { 1.0 } else { 0.0 };
            for _ in 0..8 {
                k_mask_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let live_val: i32 = HalfBatch::SIZE as i32;
        let built = CachedSampling {
            key: samp_key,
            inv_temp: alias(
                &HostBufferSlice::from(&inv_temp_val.to_le_bytes()[..])
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(other)?,
                ..,
            )?,
            top_p: alias(
                &HostBufferSlice::from(&top_p_val.to_le_bytes()[..])
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(other)?,
                ..,
            )?,
            k_steps: alias(
                &HostBufferSlice::from(&k_steps_val.to_le_bytes()[..])
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(other)?,
                ..,
            )?,
            apply_top_p: alias(
                &HostBufferSlice::from(&apply_top_p_val.to_le_bytes()[..])
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(other)?,
                ..,
            )?,
            k_mask: alias(
                &HostBufferSlice::from(&k_mask_bytes[..])
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(other)?,
                ..,
            )?,
            live_dummy: alias(
                &HostBufferSlice::from(&live_val.to_le_bytes()[..])
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(other)?,
                ..,
            )?,
            live_waves: [
                alias(
                    &HostBufferSlice::from(&1i32.to_le_bytes()[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?,
                alias(
                    &HostBufferSlice::from(&2i32.to_le_bytes()[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?,
                alias(
                    &HostBufferSlice::from(&3i32.to_le_bytes()[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?,
                alias(
                    &HostBufferSlice::from(&4i32.to_le_bytes()[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .map_err(other)?,
                    ..,
                )?,
            ],
        };
        *self
            .pred_sampling
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(built);
        Ok(())
    }

    async fn ensure_first_sampler_state(
        &self,
        device: &mut Device,
    ) -> io::Result<&FirstSamplerState> {
        if let Some(state) = self.first_sampler_state.get() {
            return Ok(state);
        }
        let other = io::Error::other;
        let vocab = Talked::SIZE;
        let mut ranks_bytes = Vec::with_capacity(vocab * 4);
        for i in 0..vocab {
            ranks_bytes.extend_from_slice(&((vocab - 1 - i) as i32).to_le_bytes());
        }
        let mut salt_state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut salts_bytes = Vec::with_capacity(vocab * 4);
        for _ in 0..vocab {
            salt_state = salt_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = salt_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            salts_bytes.extend_from_slice(&((z & 0xffff_ffff) as u32 as i32).to_le_bytes());
        }
        let seen_zeros = vec![0u8; TalkBatch32::SIZE * vocab * 2];
        let zero_row = vec![0u8; vocab * 2];
        let ranks_buf = HostBufferSlice::from(&ranks_bytes[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
        let salts_buf = HostBufferSlice::from(&salts_bytes[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
        let seen_mask = HostBufferSlice::from(&seen_zeros[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
        let zero_seen_row = HostBufferSlice::from(&zero_row[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
        let built = FirstSamplerState {
            ranks: alias(&ranks_buf, ..)?,
            salts: alias(&salts_buf, ..)?,
            seen_mask,
            zero_seen_row,
            eos_one_hot: Mutex::new(None),
        };
        Ok(self.first_sampler_state.get_or_init(|| built))
    }

    async fn ensure_eos_one_hot(
        &self,
        device: &mut Device,
        state: &FirstSamplerState,
        eos_id: usize,
    ) -> io::Result<HbmTensor<bf16, Chip, m![Talked]>> {
        let other = io::Error::other;
        if let Some(buf) = state
            .eos_one_hot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .and_then(|(id, buf)| (*id == eos_id).then(|| buf.alias(..)))
        {
            let buf = buf.map_err(other)?;
            return alias(&buf, ..);
        }
        let mut raw = vec![0u8; Talked::SIZE * 2];
        let one = bf16::from_f32(1.0).to_bits().to_le_bytes();
        raw[eos_id * 2] = one[0];
        raw[eos_id * 2 + 1] = one[1];
        let buf = HostBufferSlice::from(&raw[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
        let out = alias(&buf, ..)?;
        *state
            .eos_one_hot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((eos_id, buf));
        Ok(out)
    }

    async fn ensure_first_sampling(
        &self,
        device: &mut Device,
        temperature: f32,
        top_k: usize,
        repetition_penalty: f32,
    ) -> io::Result<()> {
        let other = io::Error::other;
        let greedy = temperature <= 0.0 || top_k == 1;
        let k_steps_val: i32 = if greedy {
            1
        } else if top_k == 0 || top_k >= Talked::SIZE {
            Talked::SIZE as i32
        } else {
            top_k as i32
        };
        let key = (
            if greedy { 0.0f32 } else { temperature }.to_bits(),
            k_steps_val as usize,
            repetition_penalty.to_bits(),
        );
        let already = self
            .first_sampling
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|c| c.key)
            == Some(key);
        if already {
            return Ok(());
        }
        let inv_temp_val: f32 = if greedy { 1.0 } else { 1.0 / temperature };
        let rp = f64::from(repetition_penalty);
        let rp_pos_val: f32 = if repetition_penalty == 1.0 {
            0.0
        } else {
            (1.0 / rp - 1.0) as f32
        };
        let rp_neg_val: f32 = if repetition_penalty == 1.0 {
            0.0
        } else {
            (rp - 1.0) as f32
        };
        let max_lt_val: i32 = (Talked::SIZE as i32) - k_steps_val;

        let mut packed = Vec::with_capacity(4 * 32 + 4);
        for _ in 0..8 {
            packed.extend_from_slice(&inv_temp_val.to_le_bytes());
        }
        for _ in 0..8 {
            packed.extend_from_slice(&rp_pos_val.to_le_bytes());
        }
        for _ in 0..8 {
            packed.extend_from_slice(&rp_neg_val.to_le_bytes());
        }
        for _ in 0..8 {
            packed.extend_from_slice(&max_lt_val.to_le_bytes());
        }
        packed.extend_from_slice(&k_steps_val.to_le_bytes());

        let buf = HostBufferSlice::from(&packed[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
        let built = CachedFirstSampling {
            key,
            inv_temp: alias(&buf, 0..32)?,
            rp_pos_delta: alias(&buf, 32..64)?,
            rp_neg_delta: alias(&buf, 64..96)?,
            max_lt: alias(&buf, 96..128)?,
            k_steps: alias(&buf, 128..132)?,
        };
        *self
            .first_sampling
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(built);
        Ok(())
    }

    async fn ensure_frame_rows_codes_state(
        &self,
        device: &mut Device,
    ) -> io::Result<&FrameRowsCodesState> {
        if let Some(state) = self.frame_rows_codes_state.get() {
            return Ok(state);
        }
        let other = io::Error::other;
        let mut bases_bytes = Vec::with_capacity(Sixteen::SIZE * 8 * 4);
        let mut max_bytes = Vec::with_capacity(Sixteen::SIZE * 8 * 4);
        for group in 0..Sixteen::SIZE {
            let base = qwen3_tts::codec_row(group) as i32;
            let max_code = if group == 0 {
                (Talked::SIZE - 1) as i32
            } else {
                (qwen3_tts::Codebook::SIZE - 1) as i32
            };
            for _ in 0..8 {
                bases_bytes.extend_from_slice(&base.to_le_bytes());
                max_bytes.extend_from_slice(&max_code.to_le_bytes());
            }
        }
        let bases_buf = HostBufferSlice::from(&bases_bytes[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
        let max_buf = HostBufferSlice::from(&max_bytes[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
        let built = FrameRowsCodesState {
            group_bases: alias(&bases_buf, ..)?,
            group_max: alias(&max_buf, ..)?,
        };
        Ok(self.frame_rows_codes_state.get_or_init(|| built))
    }

    async fn ensure_step_scratch_pe4(&self, device: &mut Device) -> io::Result<&StepScratchPe4> {
        if let Some(scratch) = self.step_scratch.get() {
            return Ok(scratch);
        }
        let other = io::Error::other;
        let row_bytes = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
        let logits_zeros = vec![0u8; TalkBatch32::SIZE * Talked::SIZE * 2];
        let text_zeros = vec![0u8; TalkBatch32::SIZE * row_bytes];
        let codes_zeros = vec![0u8; Sixteen::SIZE * TalkBatch32::SIZE * 4];
        let built = StepScratchPe4 {
            h_norm: HbmBuffer::alloc(device, TalkBatch32::SIZE * row_bytes).map_err(other)?,
            logits: HostBufferSlice::from(&logits_zeros[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?,
            codes_2k: HostBufferSlice::from(&codes_zeros[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?,
            next_texts: HostBufferSlice::from(&text_zeros[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?,
        };
        Ok(self.step_scratch.get_or_init(|| built))
    }

    /// Zeroes the on-device first-codebook repetition-penalty `seen_mask` rows for `slots` (`0..32`).
    pub async fn reset_first_seen_pe4(
        &self,
        device: &mut Device,
        slots: &[usize],
    ) -> io::Result<()> {
        if !self.is_pe4() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "reset_first_seen_pe4 is only supported on 4-PE half-chip",
            ));
        }
        if slots.is_empty() {
            return Ok(());
        }
        let other = io::Error::other;
        let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidInput, msg.to_string());
        for &s in slots {
            if s >= TalkBatch32::SIZE {
                return Err(invalid("slot must be in 0..32 on 4-PE half-chip"));
            }
        }
        let state = self.ensure_first_sampler_state(device).await?;
        let seen_row_bytes = Talked::SIZE * 2;
        let mut copies: Vec<(&HbmBuffer, HbmBuffer)> = Vec::with_capacity(slots.len());
        for &s in slots {
            copies.push((
                &state.zero_seen_row,
                state
                    .seen_mask
                    .alias(s * seen_row_bytes..(s + 1) * seen_row_bytes)
                    .map_err(other)?,
            ));
        }
        ops_copy(device, copies.iter_mut().map(|(from, to)| (*from, to)))?;
        Ok(())
    }

    /// Overwrites on-device first-codebook repetition-penalty `seen_mask` rows for `(slot, tokens)`
    /// (`slot` in `0..32`, each `tok < 3072` marked `1.0`, others `0.0`). Used to keep on-device
    /// `seen_mask` synchronized after a host-sampled step (such as `fast_prefill_head`).
    pub async fn sync_first_seen_pe4(
        &self,
        device: &mut Device,
        slot_tokens: &[(usize, Vec<usize>)],
    ) -> io::Result<()> {
        if !self.is_pe4() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "sync_first_seen_pe4 is only supported on 4-PE half-chip",
            ));
        }
        if slot_tokens.is_empty() {
            return Ok(());
        }
        let other = io::Error::other;
        let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidInput, msg.to_string());
        for (s, _) in slot_tokens {
            if *s >= TalkBatch32::SIZE {
                return Err(invalid("slot must be in 0..32 on 4-PE half-chip"));
            }
        }
        let state = self.ensure_first_sampler_state(device).await?;
        let vocab = Talked::SIZE;
        let seen_row_bytes = vocab * 2;
        let one = bf16::from_f32(1.0).to_bits().to_le_bytes();
        let mut host = vec![0u8; slot_tokens.len() * seen_row_bytes];
        for (i, (_, toks)) in slot_tokens.iter().enumerate() {
            let base = i * seen_row_bytes;
            for &tok in toks {
                if tok < vocab {
                    host[base + tok * 2] = one[0];
                    host[base + tok * 2 + 1] = one[1];
                }
            }
        }
        let uploaded = HostBufferSlice::from(&host[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
        let mut copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(slot_tokens.len());
        for (i, (s, _)) in slot_tokens.iter().enumerate() {
            copies.push((
                uploaded
                    .alias(i * seen_row_bytes..(i + 1) * seen_row_bytes)
                    .map_err(other)?,
                state
                    .seen_mask
                    .alias(*s * seen_row_bytes..(*s + 1) * seen_row_bytes)
                    .map_err(other)?,
            ));
        }
        ops_copy(device, copies.iter_mut().map(|(from, to)| (&*from, to)))?;
        Ok(())
    }

    /// PR-4 zero-intermediate-host-sync 4-PE step: chains `FastTalkerPe4(Decode|Mixed)Launch` ->
    /// `FirstSamplerPe4` (on-device `mask_eos`, repetition penalty, greedy/Top-K Gumbel-Max, and
    /// in-place `seen_mask` update) -> `FastPredictorPe4Launch` -> `FrameRowsPe4FromCodes`
    /// (writing the next decode rows directly into persistent `talk_mixed_staging[0..32]` and
    /// packing `[16, 32]` codes for ONE 2 KB host readback).
    ///
    /// Persistent `talk_mixed_staging[0..32]` holds the next decode input row produced by the
    /// immediately preceding `fast_step_pe4` call for every slot in that call's `decode_slots`.
    /// Any newly decoding slot (or slot not produced by the immediately preceding `fast_step_pe4`)
    /// must be passed in `override_rows`.
    #[allow(clippy::too_many_arguments)]
    pub async fn fast_step_pe4(
        &self,
        device: &mut Device,
        prefill_items: &[(usize, usize, &HbmBuffer, usize)],
        decode_slots: &[usize],
        decode_positions: &[usize],
        override_rows: &[(usize, HbmBuffer)],
        next_texts: &[HbmBuffer],
        reset_seen_slots: &[usize],
        mask_eos: &[bool],
        first_seeds: &[u64],
        pred_seeds: &[u64],
        eos_id: usize,
        first_temperature: f32,
        first_top_k: usize,
        repetition_penalty: f32,
        subtalker_sampling: Sampling,
    ) -> io::Result<Vec<[i32; Sixteen::SIZE]>> {
        let qwen3_tts::FastTalkerVariant::Pe4(fast_talker) = &self.fast_talker else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "fast_step_pe4 is only supported on 4-PE half-chip",
            ));
        };
        let qwen3_tts::FastPredictorVariant::Pe4(fast_pred) = &self.predictor else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "fast_step_pe4 requires 4-PE fast predictor",
            ));
        };

        let other = io::Error::other;
        let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidInput, msg.to_string());
        let row_bytes = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
        let sink_pos = TalkKvCapPe4::SIZE - 1;
        let head_bytes = 256usize;
        let rope_row_bytes = 128usize;

        let count = decode_slots.len();
        if count > TalkBatch32::SIZE
            || decode_positions.len() != count
            || next_texts.len() != count
            || mask_eos.len() != count
            || first_seeds.len() != count
            || pred_seeds.len() != count
        {
            return Err(invalid(
                "decode_slots, decode_positions, next_texts, mask_eos, first_seeds, and pred_seeds must match and have len <= 32",
            ));
        }
        if eos_id >= Talked::SIZE {
            return Err(invalid("eos_id must be < 3072"));
        }
        if !(repetition_penalty.is_finite() && repetition_penalty > 0.0) {
            return Err(invalid("repetition_penalty must be finite and > 0.0"));
        }
        for &(s, _) in override_rows {
            if s >= TalkBatch32::SIZE {
                return Err(invalid("override_rows slot must be in 0..32"));
            }
        }
        for &s in reset_seen_slots {
            if s >= TalkBatch32::SIZE {
                return Err(invalid("reset_seen_slots entry must be in 0..32"));
            }
        }

        if count == 0 {
            if !prefill_items.is_empty() {
                self.fast_prefill_batch_pe4(device, fast_talker, prefill_items)
                    .await?;
            }
            if !reset_seen_slots.is_empty() {
                self.reset_first_seen_pe4(device, reset_seen_slots).await?;
            }
            return Ok(Vec::new());
        }

        // Split prefill items into <= 32-token blocks, draining leading blocks if > 5 so mixed
        // decode+prefill never exceeds PrefillRows192 (1 decode tile + 5 prefill tiles).
        struct PfBlock<'a> {
            slot: usize,
            base_pos: usize,
            src: &'a HbmBuffer,
            offset_rows: usize,
            len: usize,
        }
        let mut blocks: Vec<PfBlock<'_>> = Vec::new();
        for &(slot, start_pos, rows_buf, row_count) in prefill_items {
            if slot >= TalkBatch32::SIZE {
                return Err(invalid("prefill slot must be in 0..32 on 4-PE half-chip"));
            }
            if row_count == 0 {
                continue;
            }
            if start_pos + row_count >= TalkKvCapPe4::SIZE {
                return Err(invalid("prefill exceeds dense KV capacity 2303"));
            }
            let mut off = 0usize;
            while off < row_count {
                let len = (row_count - off).min(PrefillQBatch32::SIZE);
                blocks.push(PfBlock {
                    slot,
                    base_pos: start_pos + off,
                    src: rows_buf,
                    offset_rows: off,
                    len,
                });
                off += len;
            }
        }

        // Cap fused mixed prefill at 3 blocks (96 rows -> PrefillRows128); leading blocks run via
        // 6-block fast_prefill_batch_pe4.
        const MAX_MIXED_PF_BLOCKS: usize = 3;
        let mixed_start = blocks.len().saturating_sub(MAX_MIXED_PF_BLOCKS);
        if mixed_start > 0 {
            let mut prefix_bufs: Vec<(usize, usize, HbmBuffer, usize)> =
                Vec::with_capacity(mixed_start);
            for blk in &blocks[..mixed_start] {
                let sub = blk
                    .src
                    .alias(blk.offset_rows * row_bytes..(blk.offset_rows + blk.len) * row_bytes)
                    .map_err(other)?;
                prefix_bufs.push((blk.slot, blk.base_pos, sub, blk.len));
            }
            let prefix_refs: Vec<(usize, usize, &HbmBuffer, usize)> = prefix_bufs
                .iter()
                .map(|(s, p, b, c)| (*s, *p, b, *c))
                .collect();
            self.fast_prefill_batch_pe4(device, fast_talker, &prefix_refs)
                .await?;
        }
        let pf_grp = &blocks[mixed_start..];
        let p_take = pf_grp.len(); // 0..=3
        let total_rows = (1 + p_take) * PrefillQBatch32::SIZE;

        // Ensure all one-time cached states & buffers are initialized before async submission.
        self.ensure_talk_kv(device).await?;
        let scalars = self.ensure_talk_i32_scalars(device).await?;
        let projected_table = self.ensure_projected_table(device)?;
        self.ensure_pred_sampling(device, subtalker_sampling)
            .await?;
        self.ensure_first_sampling(device, first_temperature, first_top_k, repetition_penalty)
            .await?;
        let first_state = self.ensure_first_sampler_state(device).await?;
        let eos_oh_t = self.ensure_eos_one_hot(device, first_state, eos_id).await?;
        let frows_state = self.ensure_frame_rows_codes_state(device).await?;
        let scratch = self.ensure_step_scratch_pe4(device).await?;
        let mixed_staging = if let Some(buf) = self.talk_mixed_staging.get() {
            buf
        } else {
            let zeros = vec![0u8; PrefillRows192::SIZE * row_bytes];
            let buf = HostBufferSlice::from(&zeros[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?;
            self.talk_mixed_staging.get_or_init(|| buf)
        };

        // Validate active decode slots and collect per-slot metadata.
        let mut active_slot = [false; TalkBatch32::SIZE];
        let mut slot_mask_eos = [false; TalkBatch32::SIZE];
        let mut slot_first_seed = [0u64; TalkBatch32::SIZE];
        let mut slot_draws: [Draws; TalkBatch32::SIZE] = std::array::from_fn(|_| Draws(0));
        let mut pos_vec = vec![0i32; total_rows];
        let mut rope_vec = vec![0i32; total_rows];
        let mut max_pos = 0usize;
        let mut max_slot = 0usize;
        for i in 0..count {
            let s = decode_slots[i];
            let p = decode_positions[i];
            if s >= TalkBatch32::SIZE || p >= sink_pos {
                return Err(invalid("slot >= 32 or pos >= 2303"));
            }
            if active_slot[s] {
                return Err(invalid("duplicate decode slot in fast_step_pe4"));
            }
            active_slot[s] = true;
            slot_mask_eos[s] = mask_eos[i];
            slot_first_seed[s] = first_seeds[i];
            slot_draws[s] = Draws(pred_seeds[i]);
            pos_vec[s] = p as i32;
            rope_vec[s] = (p * rope_row_bytes) as i32;
            max_pos = max_pos.max(p);
            max_slot = max_slot.max(s);
        }
        let dec_active_chunks = (max_pos + 1).div_ceil(KvChunkPe4::SIZE).max(1);
        let dec_active_waves = (max_slot / 8) + 1;

        // Pack ALL per-step host->device metadata into ONE contiguous 32-byte-aligned PDMA upload
        // BEFORE submitting `ops_copy` so host packing + PDMA overlap with the previous step's
        // asynchronous `FrameRowsPe4FromCodes` launch!
        let kv_block_bytes = TalkKvHeadsPe4::SIZE * TalkBatch32::SIZE * size_of::<i32>();
        let pos_bytes_len = total_rows * size_of::<i32>();
        let slot_vec8_bytes = TalkBatch32::SIZE * 8 * size_of::<f32>();
        let pred_u_bytes = Steps15::SIZE * PredBatch32::SIZE * size_of::<f32>();
        let pred_u8_bytes = Steps15::SIZE * PredBatch32::SIZE * 8 * size_of::<f32>();
        let total_meta_bytes = (1 + p_take) * kv_block_bytes
            + 2 * pos_bytes_len
            + 3 * slot_vec8_bytes
            + pred_u_bytes
            + pred_u8_bytes;
        let mut packed_meta = Vec::with_capacity(total_meta_bytes);

        // 1) Decode KV write offsets (tile 0).
        for h in 0..TalkKvHeadsPe4::SIZE {
            for s in 0..TalkBatch32::SIZE {
                let p = if active_slot[s] {
                    pos_vec[s] as usize
                } else {
                    sink_pos
                };
                let off =
                    (((h * TalkBatch32::SIZE + s) * TalkKvCapPe4::SIZE + p) * head_bytes) as i32;
                packed_meta.extend_from_slice(&off.to_le_bytes());
            }
        }
        // 2) Mixed prefill KV write offsets (tiles 1..=p_take) + pos/rope entries.
        let mut pf_slot_ts: Vec<HbmTensor<i32, Chip, m![1]>> = Vec::with_capacity(p_take);
        let mut pf_chunk_ts: Vec<HbmTensor<i32, Chip, m![1]>> = Vec::with_capacity(p_take);
        for (pi, blk) in pf_grp.iter().enumerate() {
            let tile = pi + 1;
            for i in 0..PrefillQBatch32::SIZE {
                let p = if i < blk.len {
                    blk.base_pos + i
                } else {
                    blk.base_pos
                };
                pos_vec[tile * PrefillQBatch32::SIZE + i] = p as i32;
                rope_vec[tile * PrefillQBatch32::SIZE + i] = (p * rope_row_bytes) as i32;
            }
            for h in 0..TalkKvHeadsPe4::SIZE {
                let head_base = (h * TalkBatch32::SIZE + blk.slot) * TalkKvCapPe4::SIZE;
                for i in 0..PrefillQBatch32::SIZE {
                    let p = if i < blk.len {
                        blk.base_pos + i
                    } else {
                        sink_pos
                    };
                    let off = ((head_base + p) * head_bytes) as i32;
                    packed_meta.extend_from_slice(&off.to_le_bytes());
                }
            }
            pf_slot_ts.push(alias(&scalars[blk.slot], ..)?);
            let chunks = (blk.base_pos + blk.len).div_ceil(KvChunkPe4::SIZE).max(1);
            pf_chunk_ts.push(alias(&scalars[chunks], ..)?);
        }
        // 3) pos & rope.
        for x in &pos_vec {
            packed_meta.extend_from_slice(&x.to_le_bytes());
        }
        for x in &rope_vec {
            packed_meta.extend_from_slice(&x.to_le_bytes());
        }
        // 4) FirstSamplerPe4 eos_bias, slot_active, and mixed seeds (each [32, 8]).
        for s in 0..TalkBatch32::SIZE {
            let v: f32 = if slot_mask_eos[s] { -1e20 } else { 0.0 };
            for _ in 0..8 {
                packed_meta.extend_from_slice(&v.to_le_bytes());
            }
        }
        for s in 0..TalkBatch32::SIZE {
            let v: f32 = if active_slot[s] { 1.0 } else { 0.0 };
            for _ in 0..8 {
                packed_meta.extend_from_slice(&v.to_le_bytes());
            }
        }
        for s in 0..TalkBatch32::SIZE {
            let seed_i32 = mix_seed_i32(slot_first_seed[s]);
            for _ in 0..8 {
                packed_meta.extend_from_slice(&seed_i32.to_le_bytes());
            }
        }
        // 5) FastPredictorPe4Launch slot-indexed uniforms ([15, 32]) and 8-lane copies ([15, 32, 8]).
        let pred_greedy = subtalker_sampling.temperature <= 0.0;
        let pred_u_start = packed_meta.len();
        for _step in 0..Steps15::SIZE {
            for s in 0..PredBatch32::SIZE {
                let u: f32 = if pred_greedy {
                    -1.0
                } else if active_slot[s] {
                    (slot_draws[s].uniform() as f32).min(0.9999999f32)
                } else {
                    0.0
                };
                packed_meta.extend_from_slice(&u.to_le_bytes());
            }
        }
        for idx in 0..(Steps15::SIZE * PredBatch32::SIZE) {
            let b = [
                packed_meta[pred_u_start + idx * 4],
                packed_meta[pred_u_start + idx * 4 + 1],
                packed_meta[pred_u_start + idx * 4 + 2],
                packed_meta[pred_u_start + idx * 4 + 3],
            ];
            for _ in 0..8 {
                packed_meta.extend_from_slice(&b);
            }
        }

        let meta_buf = HostBufferSlice::from(&packed_meta[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;

        // Gather all device-to-device staging copies into ONE ops_copy (queued after any prior
        // step's async FrameRowsPe4FromCodes on the device stream):
        // 1) override_rows -> mixed_staging[slot]
        // 2) mixed prefill blocks -> mixed_staging[(pi + 1) * 32 ..]
        // 3) next_texts -> scratch.next_texts[slot]
        // 4) reset_seen_slots -> first_state.seen_mask[slot]
        let seen_row_bytes = Talked::SIZE * 2;
        let mut copies: Vec<(HbmBuffer, HbmBuffer)> =
            Vec::with_capacity(override_rows.len() + p_take + count + reset_seen_slots.len());
        for (slot, buf) in override_rows {
            copies.push((
                buf.alias(..row_bytes).map_err(other)?,
                mixed_staging
                    .alias(slot * row_bytes..(slot + 1) * row_bytes)
                    .map_err(other)?,
            ));
        }
        for (pi, blk) in pf_grp.iter().enumerate() {
            let tile = pi + 1;
            let src = blk
                .src
                .alias(blk.offset_rows * row_bytes..(blk.offset_rows + blk.len) * row_bytes)
                .map_err(other)?;
            let dst_base = tile * PrefillQBatch32::SIZE * row_bytes;
            let dst = mixed_staging
                .alias(dst_base..dst_base + blk.len * row_bytes)
                .map_err(other)?;
            copies.push((src, dst));
        }
        for (i, &s) in decode_slots.iter().enumerate() {
            copies.push((
                next_texts[i].alias(..row_bytes).map_err(other)?,
                scratch
                    .next_texts
                    .alias(s * row_bytes..(s + 1) * row_bytes)
                    .map_err(other)?,
            ));
        }
        for &s in reset_seen_slots {
            copies.push((
                first_state
                    .zero_seen_row
                    .alias(..seen_row_bytes)
                    .map_err(other)?,
                first_state
                    .seen_mask
                    .alias(s * seen_row_bytes..(s + 1) * seen_row_bytes)
                    .map_err(other)?,
            ));
        }
        if !copies.is_empty() {
            ops_copy(device, copies.iter_mut().map(|(from, to)| (&*from, to)))?;
        }

        let dec_kv_off_t: HbmTensor<i32, Chip, m![TalkKvHeadsPe4, TalkBatch32]> =
            alias(&meta_buf, 0..kv_block_bytes)?;
        let mut pf_kv_writes: Vec<HbmTensor<i32, Chip, m![TalkKvHeadsPe4, PrefillQBatch32]>> =
            Vec::with_capacity(p_take);
        for pi in 0..p_take {
            let lo = (pi + 1) * kv_block_bytes;
            pf_kv_writes.push(alias(&meta_buf, lo..lo + kv_block_bytes)?);
        }
        let pos_off = (1 + p_take) * kv_block_bytes;
        let rope_off = pos_off + pos_bytes_len;
        let eos_bias_off = rope_off + pos_bytes_len;
        let slot_active_off = eos_bias_off + slot_vec8_bytes;
        let first_seeds_off = slot_active_off + slot_vec8_bytes;
        let pred_u_off = first_seeds_off + slot_vec8_bytes;
        let pred_u8_off = pred_u_off + pred_u_bytes;

        let pos_buf = meta_buf.alias(pos_off..rope_off).map_err(other)?;
        let rope_buf = meta_buf.alias(rope_off..eos_bias_off).map_err(other)?;
        let eos_bias_t: HbmTensor<f32, Chip, m![TalkBatch32, 1 # 8]> =
            alias(&meta_buf, eos_bias_off..slot_active_off)?;
        let slot_active_t: HbmTensor<f32, Chip, m![TalkBatch32, 1 # 8]> =
            alias(&meta_buf, slot_active_off..first_seeds_off)?;
        let first_seeds_t: HbmTensor<i32, Chip, m![TalkBatch32, FirstLanes8]> =
            alias(&meta_buf, first_seeds_off..pred_u_off)?;
        let pred_u_t: HbmTensor<f32, Chip, m![Steps15, PredBatch32]> =
            alias(&meta_buf, pred_u_off..pred_u8_off)?;
        let pred_u8_t: HbmTensor<f32, Chip, m![Steps15, PredBatch32, PredLanes8]> =
            alias(&meta_buf, pred_u8_off..pred_u8_off + pred_u8_bytes)?;

        let dec_chunks_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[dec_active_chunks], ..)?;
        let dec_waves_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[dec_active_waves], ..)?;

        // ---- Chain all 4 device launches asynchronously with ZERO intermediate host waits ----
        // Launch 1: Talker (pure decode OR mixed prefill + decode) -> (scratch.h_norm, scratch.logits)
        {
            let mut kv_guard = self
                .talk_kv
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(TalkKvState::Pe4(kv)) = kv_guard.as_mut() else {
                unreachable!("pe4 talk_kv initialized");
            };
            let mut talker_out: (
                HbmTensor<bf16, Chip, m![TalkBatch32, TalkHiddenPe4]>,
                HbmTensor<bf16, Chip, m![TalkBatch32, Talked]>,
            ) = (alias(&scratch.h_norm, ..)?, alias(&scratch.logits, ..)?);
            if p_take == 0 {
                let input_t: HbmTensor<bf16, Chip, m![TalkBatch32, TalkHiddenPe4]> =
                    alias(mixed_staging, ..TalkBatch32::SIZE * row_bytes)?;
                let pos_t: HbmTensor<i32, Chip, m![TalkBatch32]> = alias(&pos_buf, ..)?;
                let rope_t: HbmTensor<i32, Chip, m![TalkBatch32]> = alias(&rope_buf, ..)?;
                let launch =
                    qwen3_tts::pe4::talker::FastTalkerPe4DecodeLaunch { model: fast_talker };
                Function::new(&launch, forward_pe4).forward_into(
                    device,
                    (),
                    kv,
                    (
                        &input_t,
                        &pos_t,
                        &rope_t,
                        &dec_kv_off_t,
                        &dec_chunks_t,
                        &dec_waves_t,
                    ),
                    &mut talker_out,
                )?;
            } else {
                let last_pf_waves = pf_grp.last().map_or(4, |b| b.len.div_ceil(8).clamp(1, 4));
                let last_pf_waves_t: HbmTensor<i32, Chip, m![1]> =
                    alias(&scalars[last_pf_waves], ..)?;
                let pf_kv_slice = Slice::from(pf_kv_writes);
                let pf_slot_slice = Slice::from(pf_slot_ts);
                let pf_chunk_slice = Slice::from(pf_chunk_ts);
                macro_rules! launch_mixed_into {
                    ($rows_ty:ty) => {{
                        let input_t: HbmTensor<bf16, Chip, m![$rows_ty, TalkHiddenPe4]> =
                            alias(mixed_staging, ..<$rows_ty>::SIZE * row_bytes)?;
                        let pos_t: HbmTensor<i32, Chip, m![$rows_ty]> = alias(&pos_buf, ..)?;
                        let rope_t: HbmTensor<i32, Chip, m![$rows_ty]> = alias(&rope_buf, ..)?;
                        let launch = qwen3_tts::pe4::talker::FastTalkerPe4MixedLaunch::<$rows_ty> {
                            model: fast_talker,
                            rows: PhantomData,
                        };
                        Function::new(&launch, forward_pe4).forward_into(
                            device,
                            (),
                            kv,
                            (
                                &input_t,
                                &pos_t,
                                &rope_t,
                                &dec_kv_off_t,
                                &dec_chunks_t,
                                &dec_waves_t,
                                &pf_kv_slice,
                                &pf_slot_slice,
                                &pf_chunk_slice,
                                &last_pf_waves_t,
                            ),
                            &mut talker_out,
                        )?;
                    }};
                }
                match p_take {
                    1 => launch_mixed_into!(PrefillRows64),
                    2 => launch_mixed_into!(PrefillRows96),
                    3 => launch_mixed_into!(PrefillRows128),
                    _ => unreachable!(),
                }
            }
        }

        // Launch 2: On-device FirstSamplerPe4 (updates seen_mask in place, writes codes_2k[0..128])
        let first_bytes = TalkBatch32::SIZE * size_of::<i32>();
        let codes_total_bytes = Sixteen::SIZE * TalkBatch32::SIZE * size_of::<i32>();
        {
            let first_samp_guard = self
                .first_sampling
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let fs = first_samp_guard.as_ref().unwrap();
            let logits_in: HbmTensor<bf16, Chip, m![TalkBatch32, Talked]> =
                alias(&scratch.logits, ..)?;
            let mut seen_t: HbmTensor<bf16, Chip, m![TalkBatch32, Talked]> =
                alias(&first_state.seen_mask, ..)?;
            let mut firsts_out: HbmTensor<i32, Chip, m![TalkBatch32]> =
                alias(&scratch.codes_2k, 0..first_bytes)?;
            let op = qwen3_tts::pe4::ops::FirstSamplerPe4 {
                ranks: &first_state.ranks,
                salts: &first_state.salts,
                eos_one_hot: &eos_oh_t,
            };
            Function::new(&op, forward_pe4).forward_into(
                device,
                (),
                &mut seen_t,
                (
                    &logits_in,
                    &eos_bias_t,
                    &slot_active_t,
                    &fs.inv_temp,
                    &fs.rp_pos_delta,
                    &fs.rp_neg_delta,
                    &fs.k_steps,
                    &fs.max_lt,
                    &first_seeds_t,
                ),
                &mut firsts_out,
            )?;
        }

        // Launch 3: FastPredictorPe4Launch directly on slot-indexed scratch.h_norm & codes_2k[0..128],
        // writing pred_codes directly into contiguous codes_2k[128..2048] (zero packing copy!).
        {
            let pred_samp_guard = self
                .pred_sampling
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let ps = pred_samp_guard.as_ref().unwrap();
            let h_in: HbmTensor<bf16, Chip, m![PredBatch32, Text]> = alias(&scratch.h_norm, ..)?;
            let firsts_in: HbmTensor<i32, Chip, m![PredBatch32]> =
                alias(&scratch.codes_2k, 0..first_bytes)?;
            let mut pred_out: HbmTensor<i32, Chip, m![Steps15, PredBatch32]> =
                alias(&scratch.codes_2k, first_bytes..codes_total_bytes)?;
            let launch = qwen3_tts::pe4::predictor::FastPredictorPe4Launch(fast_pred);
            Function::new(&launch, forward_pe4).forward_into(
                device,
                (),
                &mut (),
                (
                    projected_table,
                    &h_in,
                    &firsts_in,
                    &pred_u_t,
                    &ps.inv_temp,
                    &ps.top_p,
                    &ps.live_waves[dec_active_waves - 1],
                    &ps.k_steps,
                    &ps.apply_top_p,
                    &ps.k_mask,
                    &pred_u8_t,
                ),
                &mut pred_out,
            )?;
        }

        // ONE single 2 KB PDMA readback of contiguous [16, 32] i32 codes right after Predictor!
        let mut raw_codes = vec![0u8; codes_total_bytes];
        scratch
            .codes_2k
            .to_host(&mut device.pdma)
            .output(&mut raw_codes[..])
            .await
            .map_err(other)?;

        // Launch 4 (ASYNCHRONOUS, zero host wait!): FrameRowsPe4FromCodes(16|32) writes next decode
        // rows directly into mixed_staging[0..16/32] while host unpacks frames and prepares next step!
        {
            let codes_in: HbmTensor<i32, Chip, m![Sixteen, TalkBatch32]> =
                alias(&scratch.codes_2k, ..)?;
            if dec_active_waves <= 2 {
                let texts_in: HbmTensor<bf16, Chip, m![Block, Text]> =
                    alias(&scratch.next_texts, ..Block::SIZE * row_bytes)?;
                let mut rows_out: HbmTensor<bf16, Chip, m![Block, Text]> =
                    alias(mixed_staging, ..Block::SIZE * row_bytes)?;
                let op = qwen3_tts::pe4::ops::FrameRowsPe4FromCodes16 {
                    codecs: &self.embeddings.codecs,
                    group_bases: &frows_state.group_bases,
                    group_max: &frows_state.group_max,
                };
                Function::new(&op, forward_pe4).forward_into(
                    device,
                    (),
                    &mut (),
                    (&codes_in, &texts_in),
                    &mut rows_out,
                )?;
            } else {
                let texts_in: HbmTensor<bf16, Chip, m![TalkBatch32, Text]> =
                    alias(&scratch.next_texts, ..)?;
                let mut rows_out: HbmTensor<bf16, Chip, m![TalkBatch32, Text]> =
                    alias(mixed_staging, ..TalkBatch32::SIZE * row_bytes)?;
                let op = qwen3_tts::pe4::ops::FrameRowsPe4FromCodes {
                    codecs: &self.embeddings.codecs,
                    group_bases: &frows_state.group_bases,
                    group_max: &frows_state.group_max,
                };
                Function::new(&op, forward_pe4).forward_into(
                    device,
                    (),
                    &mut (),
                    (&codes_in, &texts_in),
                    &mut rows_out,
                )?;
            }
        }

        let mut frames = Vec::with_capacity(count);
        for &s in decode_slots {
            let frame = std::array::from_fn(|group| {
                let off = (group * TalkBatch32::SIZE + s) * 4;
                i32::from_le_bytes([
                    raw_codes[off],
                    raw_codes[off + 1],
                    raw_codes[off + 2],
                    raw_codes[off + 3],
                ])
            });
            frames.push(frame);
        }
        Ok(frames)
    }
}

/// Mix a 64-bit host seed via SplitMix64 into a non-zero 32-bit device RNG seed.
fn mix_seed_i32(seed: u64) -> i32 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let lo = (z ^ (z >> 32)) as u32;
    (if lo == 0 { 0x6D2B_79F5 } else { lo }) as i32
}

/// How a host picks an entry from its FP32 scores: the first highest at temperature 0, else a
/// draw from the softmax of the scores over `temperature`, of the `top_k` highest (all at 0) and
/// of those the fewest whose mass reaches `top_p`, as Transformers samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
}

impl Sampling {
    /// A sampled pick with Transformers' valid parameter ranges.
    pub fn new(temperature: f32, top_k: usize, top_p: f32) -> io::Result<Self> {
        let invalid = |reason| io::Error::new(io::ErrorKind::InvalidInput, reason);
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(invalid(
                "sampling temperature must be finite and nonnegative",
            ));
        }
        if !top_p.is_finite() || !(0.0 < top_p && top_p <= 1.0) {
            return Err(invalid("sampling top_p must be finite and in (0, 1]"));
        }
        Ok(Self {
            temperature,
            top_k,
            top_p,
        })
    }

    /// The first highest score's.
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
    };

    /// The entry of `scores` this sampling picks with the uniform draw `uniform` in [0, 1).
    pub fn pick(&self, scores: &[f32], uniform: f64) -> io::Result<usize> {
        if scores.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "sampling requires at least one score",
            ));
        }
        if !uniform.is_finite() || !(0.0..1.0).contains(&uniform) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "sampling draw must be finite and in [0, 1)",
            ));
        }
        let mut order = Vec::with_capacity(scores.len());
        let mut weights = Vec::with_capacity(scores.len());
        Ok(self.pick_with_scratch(scores, uniform, &mut order, &mut weights))
    }

    /// Same as [`Self::pick`], reusing caller-provided scratch buffers to avoid per-draw heap
    /// allocations across batched predictor sampling (`64 x 15 = 960` draws/step).
    pub fn pick_with_scratch(
        &self,
        scores: &[f32],
        uniform: f64,
        order: &mut Vec<(f32, usize)>,
        weights: &mut Vec<f64>,
    ) -> usize {
        let first = (0..scores.len()).fold(
            0,
            |best, at| if scores[at] > scores[best] { at } else { best },
        );
        if self.temperature <= 0.0 || scores.len() < 2 {
            return first;
        }
        let temperature = f64::from(self.temperature);
        let descending =
            |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        order.clear();
        order.extend(scores.iter().copied().enumerate().map(|(i, s)| (s, i)));
        if self.top_k > 0 && self.top_k < order.len() {
            order.select_nth_unstable_by(self.top_k - 1, descending);
            order.truncate(self.top_k);
        }
        order.sort_by(descending);
        let highest = f64::from(order[0].0) / temperature;
        weights.clear();
        weights.extend(
            order
                .iter()
                .map(|&(s, _)| (f64::from(s) / temperature - highest).exp()),
        );
        if self.top_p < 1.0 {
            let total: f64 = weights.iter().sum();
            let (mut mass, mut kept) = (0.0, 0);
            while kept < weights.len() && (kept == 0 || mass < f64::from(self.top_p)) {
                mass += weights[kept] / total;
                kept += 1;
            }
            weights.truncate(kept);
        }
        let total: f64 = weights.iter().sum();
        if !(total.is_finite() && total > 0.0) {
            return first;
        }
        let mut target = uniform * total;
        for (at, weight) in weights.iter().enumerate() {
            if target < *weight {
                return order[at].1;
            }
            target -= weight;
        }
        order[weights.len() - 1].1
    }
}

/// A row's uniform draws, SplitMix64 from its seed.
struct Draws(u64);

impl Draws {
    /// The next draw in [0, 1).
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^= mixed >> 31;
        (mixed >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The rows `ids` of `table`, `bytes` a row, in a block of rows; the block's rows past them read
/// the table's first.
async fn gather_rows<R: AxisName + Send + Sync, W: AxisName + Send + Sync>(
    device: &mut Device,
    table: &HbmTensor<bf16, Chip, m![R, W]>,
    ids: &[i32],
    bytes: usize,
) -> io::Result<HbmTensor<bf16, Chip, m![Block, W]>> {
    gather_rows_into::<R, W, Block>(device, table, ids, bytes).await
}

/// Gather `ids` into a larger row tile; unused rows select the table's first row.
async fn gather_rows_into<
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
    Count: AxisName + Send + Sync,
>(
    device: &mut Device,
    table: &HbmTensor<bf16, Chip, m![R, W]>,
    ids: &[i32],
    bytes: usize,
) -> io::Result<HbmTensor<bf16, Chip, m![Count, W]>> {
    if ids.len() > Count::SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "rows exceed the gathered row tile",
        ));
    }
    let mut offsets = vec![0i32; Count::SIZE];
    for (at, &id) in ids.iter().enumerate() {
        let id = usize::try_from(id)
            .ok()
            .filter(|&id| id < R::SIZE)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "an ID outside the table")
            })?;
        offsets[at] = i32::try_from(id * bytes).map_err(io::Error::other)?;
    }
    let bytes: Vec<u8> = offsets
        .iter()
        .flat_map(|offset| offset.to_le_bytes())
        .collect();
    let offsets: HbmTensor<i32, Chip, m![Count]> = alias(
        &HostBufferSlice::from(&bytes[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)?,
        ..,
    )?;
    Function::new(&Gather, forward)
        .forward(device, (), &mut (), (table, &offsets))
        .await
}

/// 1-cluster (`pe=4`) gather of `ids` into a row tile; unused rows select the table's first row.
async fn gather_rows_into_pe4<
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
    Count: AxisName + Send + Sync,
>(
    device: &mut Device,
    table: &HbmTensor<bf16, Chip, m![R, W]>,
    ids: &[i32],
    bytes: usize,
) -> io::Result<HbmTensor<bf16, Chip, m![Count, W]>> {
    if ids.len() > Count::SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "rows exceed the gathered row tile",
        ));
    }
    let mut offsets = vec![0i32; Count::SIZE];
    for (at, &id) in ids.iter().enumerate() {
        let id = usize::try_from(id)
            .ok()
            .filter(|&id| id < R::SIZE)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "an ID outside the table")
            })?;
        offsets[at] = i32::try_from(id * bytes).map_err(io::Error::other)?;
    }
    let bytes: Vec<u8> = offsets
        .iter()
        .flat_map(|offset| offset.to_le_bytes())
        .collect();
    let offsets: HbmTensor<i32, Chip, m![Count]> = alias(
        &HostBufferSlice::from(&bytes[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)?,
        ..,
    )?;
    Function::new(&qwen3_tts::pe4::ops::GatherPe4, forward_pe4)
        .forward(device, (), &mut (), (table, &offsets))
        .await
}
