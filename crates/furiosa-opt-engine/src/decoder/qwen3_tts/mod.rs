//! The Qwen3-TTS code predictor and speaker serving decoder.

use super::{Batch, Instance, Limits, Model, Output, Rows, TablePlacement, TableRow};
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
type PredictorVocabulary = <Predictor as Geometry>::Vocabulary;
type Base = launch::Base<Predictor, form::Affine>;
type ModelTree = qwen3_tts::CodePredictor<Predictor, form::Affine>;
type Hidden = <Predictor as Geometry>::Hidden;
type Text = qwen3_tts::Text;
type ProjectionRows = axis::Rows<128>;
type Talker = qwen3_tts::Talker<"1.7B">;
type TalkerBase = launch::Base<Talker, form::Affine>;
type TalkerModel = qwen3_tts::ForConditionalGeneration<Talker, form::Affine>;
pub(crate) type SpeakerModel = qwen3_tts::Speaker<TalkerModel, ModelTree>;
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
type PredHidden = qwen3_tts::predictor::PredHidden;
type ProjectedRows = qwen3_tts::predictor::ProjectedRows;
type Steps15 = qwen3_tts::predictor::Steps15;
type TopK50 = qwen3_tts::predictor::TopK50;
type TalkHead = furiosa_opt_models::models::decoder::attention::Head;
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

const HEAD_BYTES: usize = 256;
const ROPE_ROW_BYTES: usize = 128;
const SINK_POS_PE4: usize = TalkKvCapPe4::SIZE - 1;
const MAX_MIXED_PF_BLOCKS: usize = 3;

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

fn unsupported(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, msg)
}

async fn upload_bytes(device: &mut Device, bytes: &[u8]) -> io::Result<HbmBuffer> {
    HostBufferSlice::from(bytes)
        .to_hbm(&mut device.pdma)
        .await
        .map_err(io::Error::other)
}

async fn ensure_zero_buf<'a>(
    cell: &'a OnceLock<HbmBuffer>,
    device: &mut Device,
    bytes: usize,
) -> io::Result<&'a HbmBuffer> {
    if let Some(buf) = cell.get() {
        return Ok(buf);
    }
    let zeros = vec![0u8; bytes];
    let buf = upload_bytes(device, &zeros).await?;
    Ok(cell.get_or_init(|| buf))
}

fn ensure_alloc_buf<'a>(
    cell: &'a OnceLock<HbmBuffer>,
    device: &mut Device,
    bytes: usize,
) -> io::Result<&'a HbmBuffer> {
    if let Some(buf) = cell.get() {
        return Ok(buf);
    }
    let buf = HbmBuffer::alloc(device, bytes).map_err(io::Error::other)?;
    Ok(cell.get_or_init(|| buf))
}

fn push_i32s(dst: &mut Vec<u8>, values: &[i32]) {
    for &x in values {
        dst.extend_from_slice(&x.to_le_bytes());
    }
}

fn push_f32_rep8(dst: &mut Vec<u8>, v: f32) {
    let b = v.to_le_bytes();
    for _ in 0..8 {
        dst.extend_from_slice(&b);
    }
}

fn push_i32_rep8(dst: &mut Vec<u8>, v: i32) {
    let b = v.to_le_bytes();
    for _ in 0..8 {
        dst.extend_from_slice(&b);
    }
}

/// Qwen3-TTS's code predictor as a serving decoder: each call gathers its rows from the codebook
/// tables their sequence positions select, projects them and every caller override into the body's
/// width, runs the decoder body, and runs the step's codebook head.
pub struct CodePredictor {
    model: ModelTree,
    table: HbmBuffer,
}

macro_rules! shared_backbone_table {
    ($model:expr) => {{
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
        } = $model;
        let (table, storage) = table
            .shared()
            .unwrap_or_else(|_| unreachable!("a buffer aliases itself"));
        (
            attention::Model {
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
            },
            storage,
        )
    }};
}

impl CodePredictor {
    /// Wrap a loaded code predictor weight tree for serving calls.
    pub fn from_model(mut model: ModelTree) -> Self {
        let (base, table) = shared_backbone_table!(model.model);
        model.model = base;
        Self { model, table }
    }

    async fn hidden(
        &self,
        device: &mut Device,
        layers: &mut <Self as Model>::Layers,
        batch: Batch<'_, <Self as Model>::Adapter>,
        tiling: Tiling,
    ) -> io::Result<(usize, Rows<bf16, Symbol<Hidden>>)> {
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
        let inputs = HbmBuffer::alloc(device, ProjectionRows::SIZE * text_bytes).map_err(other)?;
        let input_row = |buffer: &HbmBuffer, at: usize| {
            buffer
                .alias(at * text_bytes..(at + 1) * text_bytes)
                .map_err(other)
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
            let ids = upload_bytes(device, &zeros).await?;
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
                    .forward(device, (), &mut (), (&self.model.talker_table, &offsets))
                    .await?
            } else {
                Function::new(&Gather, forward)
                    .forward(
                        device,
                        (),
                        &mut (),
                        (&self.model.tables[table - 2], &offsets),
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
        let projection = &self.model.small_to_mtp_projection;
        let projection = Affine::new(&projection.weight, &projection.bias);
        let projected: HbmTensor<bf16, Chip, m![ProjectionRows, Hidden]> =
            Function::new(&projection, forward)
                .forward(device, (), &mut (), &inputs)
                .await?;
        let first = qwen3_tts::PROJECTED;
        let width = Rows::<bf16, Symbol<Hidden>>::bytes();
        let live = positions.len();
        let mut placed = self
            .table
            .alias(first * width..(first + live) * width)
            .map_err(other)?;
        let projected = projected.into_buffer();
        let projected = projected.alias(..live * width).map_err(other)?;
        copy(device, [(&projected, &mut placed)])?;

        let batch = batch.named(device, first).await?;
        let hidden =
            <Base as Model>::call(&self.model.model, device, layers, batch, tiling).await?;
        Ok((step, hidden))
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
        limits.rows = limits.rows.min(ProjectionRows::SIZE);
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
            let (step, hidden) = this.hidden(device, layers, batch, tiling).await?;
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

/// The code predictor's FP32 scores, computed directly from its backbone hidden rows (8-PE paged).
struct Scoring {
    predictor: CodePredictor,
}

impl Scoring {
    fn entries(position: usize) -> usize {
        match position {
            1 => qwen3_tts::Talked::SIZE,
            2..=qwen3_tts::GROUPS => qwen3_tts::Codebook::SIZE,
            _ => 0,
        }
    }

    fn token(position: usize, entry: i32) -> io::Result<i32> {
        let entry = usize::try_from(entry)
            .ok()
            .filter(|&entry| entry < Self::entries(position))
            .ok_or_else(|| invalid("an entry lies outside its table"))?;
        Ok(entry as i32)
    }

    const fn given(call: usize) -> usize {
        qwen3_tts::PROJECTED + call
    }
}

impl Model for Scoring {
    const OUTPUT: Output = Output::Scores;
    type Output = Rows<f32, m![PredictorVocabulary]>;
    type Layers = <CodePredictor as Model>::Layers;
    type Adapter = <CodePredictor as Model>::Adapter;

    fn limits(tiling: Tiling) -> Limits {
        CodePredictor::limits(tiling)
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers> {
        CodePredictor::layers(storage)
    }

    fn call(
        &self,
        device: &mut Device,
        layers: &mut Self::Layers,
        batch: Batch<'_, Self::Adapter>,
        tiling: Tiling,
    ) -> impl Future<Output = io::Result<Self::Output>> + Send {
        let predictor = &self.predictor;
        async move {
            let other = io::Error::other;
            let (step, hidden) = predictor.hidden(device, layers, batch, tiling).await?;
            let count = hidden.len();
            if count == 0 {
                return Rows::new(hidden.buffer(), 0..0);
            }
            let row = Rows::<bf16, Symbol<Hidden>>::bytes();
            let storage = HbmBuffer::alloc(device, ProjectionRows::SIZE * row).map_err(other)?;
            let source = hidden.buffer().alias(..count * row).map_err(other)?;
            let mut target = storage.alias(..count * row).map_err(other)?;
            copy(device, [(&source, &mut target)])?;
            let hidden: HbmTensor<bf16, Chip, m![ProjectionRows, Hidden]> = alias(&storage, ..)?;
            let head = &predictor.model.lm_head[step - 1].head;
            let projection = Unrounded::<Hidden, PredictorVocabulary, Chip, _, _>(
                Affine::new(&head.weight, &head.bias),
                PhantomData,
            );
            let scores: HbmTensor<f32, Chip, m![ProjectionRows, PredictorVocabulary]> =
                Function::new(&projection, forward)
                    .forward(device, (), &mut (), &hidden)
                    .await?;
            Rows::new(&scores.into_buffer(), 0..count)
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

struct PagedTalkerState {
    talker: TalkerBase,
    table: HbmBuffer,
    head: furiosa_opt_models::models::decoder::attention::qwen3::LmHead<Talker, Hbm>,
}

enum SpeakerPredictor {
    Paged(Instance<Scoring>),
    Pe4(Box<qwen3_tts::pe4::predictor::FastPredictorPe4>),
}

struct PfBlock<'a> {
    slot: usize,
    base_pos: usize,
    src: &'a HbmBuffer,
    offset_rows: usize,
    len: usize,
    keep_out_idx: Option<usize>,
}

/// Qwen3-TTS's composed talker and code predictor as a serving decoder.
pub struct Speaking {
    paged: Option<PagedTalkerState>,
    fast_talker: Option<Box<qwen3_tts::pe4::talker::FastTalkerPe4>>,
    talk_kv: Mutex<Option<TalkKvPe4>>,
    talk_prefill_staging: OnceLock<HbmBuffer>,
    talk_mixed_staging: OnceLock<HbmBuffer>,
    talk_hidden_staging: OnceLock<HbmBuffer>,
    talk_i32_scalars: OnceLock<Vec<HbmBuffer>>,
    predictor: SpeakerPredictor,
    projected_table: OnceLock<HbmTensor<bf16, Chip, m![ProjectedRows, PredHidden]>>,
    pred_hidden_staging: OnceLock<HbmBuffer>,
    pred_sampling: Mutex<Option<CachedSampling>>,
    first_sampler_state: OnceLock<FirstSamplerState>,
    first_sampling: Mutex<Option<CachedFirstSampling>>,
    frame_rows_codes_state: OnceLock<FrameRowsCodesState>,
    step_scratch: OnceLock<StepScratchPe4>,
    codecs_buf: HbmBuffer,
    text_staging: OnceLock<HbmBuffer>,
    add_lhs_buf: OnceLock<HbmBuffer>,
    add_rhs_buf: OnceLock<HbmBuffer>,
    add_out_buf: OnceLock<HbmBuffer>,
    zeros_tile: OnceLock<HbmBuffer>,
    head_staging: OnceLock<HbmBuffer>,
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
    pub scores: super::HbmTensor,
    pub prepared: PreparedFrames,
}

impl Speaking {
    /// Wrap a loaded speaker tree for serving calls.
    pub fn from_model(model: SpeakerModel) -> Self {
        let qwen3_tts::Speaker {
            talker,
            fast_talker,
            predictor,
            mut embeddings,
        } = model;
        let paged = talker.map(|talker| {
            let qwen3_tts::Conditional {
                model: talker_model,
                codec_head,
                ..
            } = talker;
            let (talker_model, talker_table) = shared_backbone_table!(talker_model);
            PagedTalkerState {
                talker: talker_model,
                table: talker_table,
                head: codec_head,
            }
        });
        let predictor = match predictor {
            qwen3_tts::PredictorVariant::Paged(pred) => SpeakerPredictor::Paged(Instance::new(
                Scoring {
                    predictor: CodePredictor::from_model(*pred),
                },
                Tiling::Adaptive,
            )),
            qwen3_tts::PredictorVariant::Pe4(pred) => SpeakerPredictor::Pe4(pred),
        };
        let (codecs, codecs_buf) = second_owner(embeddings.codecs);
        embeddings.codecs = codecs;
        Self {
            paged,
            fast_talker,
            talk_kv: Mutex::new(None),
            talk_prefill_staging: OnceLock::new(),
            talk_mixed_staging: OnceLock::new(),
            talk_hidden_staging: OnceLock::new(),
            talk_i32_scalars: OnceLock::new(),
            predictor,
            projected_table: OnceLock::new(),
            pred_hidden_staging: OnceLock::new(),
            pred_sampling: Mutex::new(None),
            first_sampler_state: OnceLock::new(),
            first_sampling: Mutex::new(None),
            frame_rows_codes_state: OnceLock::new(),
            step_scratch: OnceLock::new(),
            codecs_buf,
            text_staging: OnceLock::new(),
            add_lhs_buf: OnceLock::new(),
            add_rhs_buf: OnceLock::new(),
            add_out_buf: OnceLock::new(),
            zeros_tile: OnceLock::new(),
            head_staging: OnceLock::new(),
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

impl Speaking {
    fn call_prepared<'a>(
        &'a self,
        device: &'a mut Device,
        layers: &'a mut <Self as Model>::Layers,
        batch: Batch<'a, <Self as Model>::Adapter>,
        tiling: Tiling,
    ) -> impl Future<Output = io::Result<(Rows<f32, m![TalkerVocabulary]>, PreparedFrames)>> + Send + 'a
    {
        let paged = self.paged.as_ref();
        let head_staging = &self.head_staging;
        let masks_cell = &self.masks;
        let owner = self.identity.clone();
        async move {
            let Some(paged) = paged else {
                return Err(unsupported(
                    "paged talker fallback is not loaded on 4-PE half-chip; use fast_step_pe4 or fast_prefill_batch",
                ));
            };
            let prepared = PreparedFrames {
                hidden: Mutex::new(None),
                owner,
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
            Ok((scores, prepared))
        }
    }

    /// Run `requests` on `cache` and return both the first-codebook score tensor and the typed
    /// [`PreparedFrames`] state required to complete the remaining fifteen codebooks.
    pub async fn forward(
        &self,
        device: &mut Device,
        cache: &super::Cache,
        requests: &[super::Request],
        tiling: Tiling,
    ) -> io::Result<SpeakingOutput> {
        let limits = Self::limits(tiling);
        let batch = Batch::new(requests, &limits, cache, &[])?;
        let mut layers = cache.lend(Self::layers)?;
        let (scores, prepared) = self
            .call_prepared(device, &mut layers, batch, tiling)
            .await?;
        Ok(SpeakingOutput {
            scores: scores.try_into()?,
            prepared,
        })
    }
}

impl Model for Speaking {
    const OUTPUT: Output = Output::Scores;
    type Output = Rows<f32, m![TalkerVocabulary]>;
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
        async move {
            let (scores, _prepared) = self.call_prepared(device, layers, batch, tiling).await?;
            Ok(scores)
        }
    }
}

#[allow(clippy::too_many_arguments)]
mod fast_pe4;
mod paged;
mod sampling;
mod step_pe4;

use paged::call_speaking_paged;
pub use sampling::Sampling;

#[cfg(test)]
mod scoring_tests {
    use super::Scoring;

    #[test]
    fn code_predictor_tokens_are_local_to_the_selected_table() {
        assert_eq!(Scoring::token(1, 3071).unwrap(), 3071);
        assert_eq!(Scoring::token(2, 1).unwrap(), 1);
        assert_eq!(Scoring::token(3, 2047).unwrap(), 2047);
        assert!(Scoring::token(2, 2048).is_err());
        assert!(Scoring::token(16, 0).is_err());
    }
}
