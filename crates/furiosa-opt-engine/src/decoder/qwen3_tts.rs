//! The Qwen3-TTS code predictor gathers a frame's previous codes before its decoder launch.

use super::{
    Batch, Cache, Instance, Keep, Limits, Model, Output, Request, RowBytes, Rows, TablePlacement,
    TableRow,
};
use crate::AsyncModule;
use crate::function::{Function, forward};
use crate::weights::Weights;
use furiosa_opt_models::load::{Checkpoint, Context, Load, LoadError, Named};
use furiosa_opt_models::models::decoder::attention::{self, Geometry, qwen3_tts};
use furiosa_opt_models::models::decoder::{form, launch};
use furiosa_opt_models::models::{Class, Implements};
use furiosa_opt_models::modules::language::Backbone;
use furiosa_opt_models::ops::attention::full::paged::Tiling;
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
use furiosa_opt_models::{Module, Then};
use furiosa_opt_std::prelude::{AxisName, *};
use std::io;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

type Predictor = qwen3_tts::Predictor<"1.7B">;
type Base = launch::Base<Predictor, form::Affine>;
type ModelTree = qwen3_tts::CodePredictor<Predictor, form::Affine>;
type Hidden = <Predictor as Geometry>::Hidden;
type PredictorVocabulary = <Predictor as Geometry>::Vocabulary;
type Text = qwen3_tts::Text;
type ProjectionRows = axis::Rows<128>;
type Talker = qwen3_tts::Talker<"1.7B">;
type TalkerBase = launch::Base<Talker, form::Affine>;
type TalkerModel = qwen3_tts::ForConditionalGeneration<Talker, form::Affine>;
type PredictorModel = qwen3_tts::CodePredictor<Predictor, form::Affine>;
pub(crate) type SpeakerModel = qwen3_tts::Speaker<TalkerModel, PredictorModel>;
type TalkerHidden = <Talker as Geometry>::Hidden;
type TalkerVocabulary = <Talker as Geometry>::Vocabulary;
type Picks = axis::Rows<{ Block::SIZE * Sixteen::SIZE }>;
type Spoken = qwen3_tts::Text;
type FeatureTile = axis::Rows<32>;
type FeatureTiles = m![Spoken / FeatureTile];
type TtsTextWidth = qwen3_tts::TextWidth;
type TtsTextInner = qwen3_tts::TextInner;
type TtsTextVocabulary = qwen3_tts::TextVocabulary;
type TtsCodecRows = qwen3_tts::CodecRows;

/// Sum one frame's sixteen adjacent gathered codebook rows in FP32, rounding once to BF16.
#[derive(DeviceSend)]
struct SumCodebooks;

impl Module<&HbmTensor<bf16, Chip, m![Picks, Spoken]>, (), &mut ()> for SumCodebooks {
    type Output = HbmTensor<bf16, Chip, m![Block, Spoken]>;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        _: &mut (),
        rows: &HbmTensor<bf16, Chip, m![Picks, Spoken]>,
    ) -> Self::Output {
        let mut output = HbmTensor::<bf16, Chip, m![Block, Spoken]>::new();
        let source =
            // SAFETY: gather offsets use `frame * Sixteen + codebook`, matching this row-major
            // view; the product and element order are unchanged by the reshape.
            unsafe { rows.view().reshape::<Chip, m![Block, Sixteen, Spoken]>() };
        for tile in 0..<FeatureTiles as M>::SIZE {
            let rows = source.tile::<FeatureTiles, 1, m![
                Block,
                Sixteen,
                Spoken / FeatureTile = 1 # (Spoken / FeatureTile),
                Spoken % FeatureTile
            ]>(tile);
            let rows = rows
                .to_dm::<m![1 # 2], m![1 # 256], m![Block, Sixteen, Spoken % FeatureTile]>(
                    &mut device.tdma,
                );
            let reduced = device
                .main
                .begin(rows.view())
                .fetch::<
                    m![Block, Sixteen, (Spoken % FeatureTile) / 8],
                    m![(Spoken % FeatureTile) % 8],
                >()
                .fetch_cast::<f32>()
                .collect::<
                    m![Block, Sixteen, (Spoken % FeatureTile) / 8],
                    m![(Spoken % FeatureTile) % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Block, Sixteen, (Spoken % FeatureTile) / 4],
                    m![(Spoken % FeatureTile) % 4],
                >()
                .vector_intra_slice_reduce::<
                    Sixteen,
                    m![Block, (Spoken % FeatureTile) / 4],
                    m![(Spoken % FeatureTile) % 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<
                    m![Block, (Spoken % FeatureTile) / 8],
                    m![(Spoken % FeatureTile) % 8],
                >()
                .vector_final()
                .cast::<bf16, m![(Spoken % FeatureTile) % 8 # 16]>()
                .commit_trim::<m![(Spoken % FeatureTile) % 8]>()
                .commit::<m![Block, Spoken % FeatureTile]>();
            reduced.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<FeatureTiles, 1, m![
                    Block,
                    Spoken / FeatureTile = 1 #{!} (Spoken / FeatureTile),
                    Spoken % FeatureTile
                ]>(tile),
            );
        }
        output
    }
}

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
            let first = qwen3_tts::Codebook::SIZE;
            let width = Rows::<bf16, Symbol<Hidden>>::bytes();
            let mut placed = this
                .table
                .alias(first * width..(first + ProjectionRows::SIZE) * width)
                .map_err(other)?;
            let projected = projected.into_buffer();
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

/// The code predictor's FP32 scores, computed from the hidden rows of its last call.
struct Scoring {
    predictor: CodePredictor,
}

impl Scoring {
    /// The number of entries in the table selected by a sequence position.
    fn entries(position: usize) -> usize {
        match position {
            1 => qwen3_tts::Talked::SIZE,
            2..=qwen3_tts::GROUPS => qwen3_tts::Codebook::SIZE,
            _ => 0,
        }
    }

    /// A position selects its embedding table; its token ID is local to that table.
    fn token(position: usize, entry: i32) -> io::Result<i32> {
        let entry = usize::try_from(entry)
            .ok()
            .filter(|&entry| entry < Self::entries(position))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "an entry lies outside its table",
                )
            })?;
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
            let positions = batch.positions();
            let mut steps = batch.kept().iter().map(|&row| positions[row]);
            let step = steps.next().unwrap_or(1);
            if steps.any(|other| other != step) {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "the kept rows of a predictor call share one position",
                ));
            }
            let _ = predictor.call(device, layers, batch, tiling).await?;
            let hidden = predictor
                .last
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                .ok_or_else(|| io::Error::other("the predictor call retained its hidden rows"))?;
            let count = hidden.len();
            let row = Rows::<bf16, Symbol<Hidden>>::bytes();
            // The HBM row projection kernel works on 128-row tiles. Predictor calls hold at most
            // 64 rows, so stage them in that tile and ignore the unused results below.
            let storage =
                HbmBuffer::alloc(device, ProjectionRows::SIZE * row).map_err(io::Error::other)?;
            let source = hidden
                .buffer()
                .alias(..count * row)
                .map_err(io::Error::other)?;
            let mut target = storage.alias(..count * row).map_err(io::Error::other)?;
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

/// Qwen3-TTS's composed talker and predictor as a serving decoder.
pub struct Speaking {
    talker: TalkerBase,
    table: HbmBuffer,
    head: furiosa_opt_models::models::decoder::attention::qwen3::LmHead<Talker, Hbm>,
    predictor: Instance<Scoring>,
    embeddings: qwen3_tts::Embeddings,
    tiling: Tiling,
    identity: Arc<()>,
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
    pub fn from_model(model: SpeakerModel) -> Self {
        let qwen3_tts::Speaker {
            talker,
            mut predictor,
            embeddings,
        } = model;
        let qwen3_tts::Conditional {
            model: talker_model,
            codec_head,
            ..
        } = talker;
        let (talker_model, talker_table) = shared_talker_table(talker_model);
        let (predictor_model, predictor_table) = shared_table(predictor.model);
        predictor.model = predictor_model;
        let predictor = CodePredictor {
            model: predictor,
            table: predictor_table,
            last: Mutex::new(None),
        };
        let tiling = Tiling::default();
        Self {
            talker: talker_model,
            table: talker_table,
            head: codec_head,
            predictor: Instance::new(Scoring { predictor }, tiling),
            embeddings,
            tiling,
            identity: Arc::new(()),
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
        let mut limits = <TalkerBase as Model>::limits(tiling);
        // The call writes its rows into this many reserved token-table slots.
        limits.rows = limits.rows.min(<Talker as Decode>::Rows::SIZE);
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
        let talker = &self.talker;
        let table = &self.table;
        let head = &self.head.head;
        let prepared = Arc::new(PreparedFrames {
            hidden: Mutex::new(None),
            owner: self.identity.clone(),
        });
        let call_state = prepared.clone();
        async move {
            let first = TalkerVocabulary::SIZE - <Talker as Decode>::Rows::SIZE;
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
            let hidden = TalkerBase::call(talker, device, layers, batch, tiling).await?;
            let saved_buffer = hidden.buffer().alias(..).map_err(io::Error::other)?;
            let saved = Rows::new(&saved_buffer, 0..hidden.len())?;
            *call_state
                .hidden
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(saved);

            let count = hidden.len();
            let row = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
            // The HBM row projection kernel works on 128-row tiles. Talker calls hold at most
            // 64 rows, so stage them in that tile and keep only their scores.
            let storage =
                HbmBuffer::alloc(device, ProjectionRows::SIZE * row).map_err(io::Error::other)?;
            let source = hidden
                .buffer()
                .alias(..count * row)
                .map_err(io::Error::other)?;
            let mut target = storage.alias(..count * row).map_err(io::Error::other)?;
            copy(device, [(&source, &mut target)])?;
            let hidden: HbmTensor<bf16, Chip, m![ProjectionRows, TalkerHidden]> =
                alias(&storage, ..)?;
            let projection = Unrounded::<TalkerHidden, TalkerVocabulary, Chip, _, _>(
                Affine::new(&head.weight, &head.bias),
                PhantomData,
            );
            let scores: HbmTensor<f32, Chip, m![ProjectionRows, TalkerVocabulary]> =
                Function::new(&projection, forward)
                    .forward(device, (), &mut (), &hidden)
                    .await?;
            Ok(SpeakingOutput {
                scores: Rows::new(&scores.into_buffer(), 0..count)?,
                prepared,
            })
        }
    }
}

impl Speaking {
    /// The frames of `prepared`'s kept rows whose first entries are `firsts`, in kept order:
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
        let other = io::Error::other;
        let invalid =
            |message: &str| io::Error::new(io::ErrorKind::InvalidInput, message.to_string());
        if !Arc::ptr_eq(&self.identity, &prepared.owner) {
            return Err(invalid("frames belong to another speaker"));
        }
        let mut hidden = prepared
            .hidden
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count = hidden.as_ref().map_or(0, |rows| rows.len());
        if hidden.is_none() {
            return Err(invalid("frames follow their talker call"));
        }
        if firsts.len() != count || seeds.len() != count {
            return Err(invalid("a first entry and a seed a kept row of the call"));
        }
        let hidden = hidden
            .take()
            .ok_or_else(|| invalid("frames follow their talker call"))?;
        let mut frames: Vec<[i32; Sixteen::SIZE]> = (firsts.iter())
            .map(|&first| std::array::from_fn(|group| if group == 0 { first } else { 0 }))
            .collect();
        if count == 0 {
            return Ok(frames);
        }
        let mut draws: Vec<Draws> = seeds.iter().map(|&seed| Draws(seed)).collect();
        let row = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
        let predictor = &self.predictor;
        let limits = Scoring::limits(self.tiling);
        // A call's token IDs one after another, then token 0 to the call's compiled rows, which the
        // call reads in place.
        let upload = async |device: &mut Device, words: &[i32]| -> io::Result<HbmBuffer> {
            let mut bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            bytes.resize(bytes.len().max(limits.rows * size_of::<i32>()), 0);
            HostBufferSlice::from(&bytes[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)
        };
        let cache = Cache::new(device, &limits.cache, count)?;
        let entries = PredictorVocabulary::SIZE;
        let mut host = vec![0u8; count * entries * 4];
        for position in 1..=qwen3_tts::GROUPS {
            // A row's first call reads its hidden row, then its first entry; each later one reads
            // its entry before: each by its token-table row.
            let named = Scoring::token;
            let words: Vec<i32> = match position {
                1 => (firsts.iter().enumerate())
                    .map(|(at, &first)| Ok([Scoring::given(2 * at) as i32, named(1, first)?]))
                    .collect::<io::Result<Vec<_>>>()?
                    .concat(),
                _ => (frames.iter())
                    .map(|frame| named(position, frame[position - 1]))
                    .collect::<io::Result<_>>()?,
            };
            let tokens = upload(device, &words).await?;
            let requests = (0..count)
                .map(|at| {
                    let (cached, tokens, overrides) = match position {
                        1 => (
                            0,
                            Rows::new(&tokens, 2 * at..2 * at + 2)?,
                            vec![(
                                0,
                                hidden
                                    .buffer()
                                    .alias(at * row..(at + 1) * row)
                                    .map_err(other)?,
                            )],
                        ),
                        _ => (position, Rows::new(&tokens, at..at + 1)?, Vec::new()),
                    };
                    Ok(Request {
                        rows: vec![vec![at as u32]],
                        cached,
                        tokens,
                        keep: Keep::Last,
                        adapter: None,
                        positions: None,
                        mask: None,
                        overrides,
                    })
                })
                .collect::<io::Result<Vec<_>>>()?;
            let scores: Rows<f32, m![PredictorVocabulary]> =
                AsyncModule::forward(predictor, device, (), &cache, &requests[..]).await?;
            (scores
                .buffer()
                .to_host(&mut device.pdma)
                .output(&mut host[..])
                .await)
                .map_err(other)?;
            for (at, frame) in frames.iter_mut().enumerate() {
                let scores: Vec<f32> = (host[at * entries * 4..(at + 1) * entries * 4]
                    .as_chunks::<4>()
                    .0
                    .iter())
                .take(qwen3_tts::Codebook::SIZE)
                .map(|&bytes| f32::from_le_bytes(bytes))
                .collect();
                frame[position] = sampling.pick(&scores, draws[at].uniform())? as i32;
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
        if count > Block::SIZE || texts.len() != count {
            return Err(invalid(
                "rows of at most a block of frames, a text row each",
            ));
        }
        let row = Rows::<bf16, m![Spoken]>::bytes();
        let mut offsets = vec![0i32; Picks::SIZE];
        for (at, frame) in frames.iter().enumerate() {
            for group in 0..Sixteen::SIZE {
                let code = frame[group];
                let limit = if group == 0 { 3072 } else { 2048 };
                let code = usize::try_from(code)
                    .ok()
                    .filter(|&code| code < limit)
                    .ok_or_else(|| invalid("an entry lies outside its codebook"))?;
                offsets[at * Sixteen::SIZE + group] =
                    ((qwen3_tts::codec_row(group) + code) * row) as i32;
            }
        }
        let bytes: Vec<u8> = offsets
            .iter()
            .flat_map(|offset| offset.to_le_bytes())
            .collect();
        let offsets: HbmTensor<i32, Chip, m![Picks]> = alias(
            &HostBufferSlice::from(&bytes[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(other)?,
            ..,
        )?;
        let picked: HbmTensor<bf16, Chip, m![Picks, Spoken]> = Function::new(&Gather, forward)
            .forward(device, (), &mut (), (&self.embeddings.codecs, &offsets))
            .await?;
        // Gather each frame's codebook rows adjacent for one vector-engine reduction.
        let summed: HbmTensor<bf16, Chip, m![Block, Spoken]> =
            Function::new(&SumCodebooks, forward)
                .forward(device, (), &mut (), &picked)
                .await?;
        let summed_buffer = HbmBuffer::alloc(device, Block::SIZE * row).map_err(other)?;
        let source = summed.into_buffer().alias(..count * row).map_err(other)?;
        let mut target = summed_buffer.alias(..count * row).map_err(other)?;
        ops_copy(device, [(&source, &mut target)])?;
        let summed: HbmTensor<bf16, Chip, m![Block, Spoken]> = alias(&summed_buffer, ..)?;
        let text = HbmBuffer::alloc(device, Block::SIZE * row).map_err(other)?;
        let mut pairs = (texts.iter().enumerate())
            .map(|(at, source)| Ok((source, text.alias(at * row..(at + 1) * row).map_err(other)?)))
            .collect::<io::Result<Vec<_>>>()?;
        ops_copy(device, pairs.iter_mut().map(|(from, to)| (*from, to)))?;
        let text: HbmTensor<bf16, Chip, m![Block, Spoken]> = alias(&text, ..)?;
        let rows = Function::new(&furiosa_opt_models::ops::pointwise::add::Add, forward)
            .forward(device, (), &mut (), (&summed, &text))
            .await?;
        Rows::new(&rows.into_buffer(), 0..count)
    }

    /// The rows of `pairs`, each the BF16 sum of its two rows, a missing one zero, as Transformers
    /// adds a prompt's text rows and codec rows: a text row and a codec row, the speaker's
    /// embedding, or a text row alone.
    pub async fn add(
        &self,
        device: &mut Device,
        pairs: &[(Option<HbmBuffer>, Option<HbmBuffer>)],
    ) -> io::Result<Rows<bf16, m![Spoken]>> {
        let other = io::Error::other;
        let row = Rows::<bf16, m![Spoken]>::bytes();
        let output = HbmBuffer::alloc(device, pairs.len().max(1) * row).map_err(other)?;
        let zeros = vec![0u8; Block::SIZE * row];
        for (at, block) in pairs.chunks(Block::SIZE).enumerate() {
            let mut sides = Vec::with_capacity(2);
            for side in 0..2 {
                let buffer = (HostBufferSlice::from(&zeros[..])
                    .to_hbm(&mut device.pdma)
                    .await)
                    .map_err(other)?;
                let mut copies = (block.iter().enumerate())
                    .filter_map(|(at, pair)| {
                        let source = if side == 0 {
                            pair.0.as_ref()
                        } else {
                            pair.1.as_ref()
                        }?;
                        Some(
                            buffer
                                .alias(at * row..(at + 1) * row)
                                .map(|target| (source, target)),
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(other)?;
                ops_copy(device, copies.iter_mut().map(|(from, to)| (*from, to)))?;
                sides.push(alias::<bf16, Chip, m![Block, Spoken]>(&buffer, ..)?);
            }
            let sum = Function::new(&furiosa_opt_models::ops::pointwise::add::Add, forward)
                .forward(device, (), &mut (), (&sides[0], &sides[1]))
                .await?
                .into_buffer();
            let start = at * Block::SIZE;
            let source = sum.alias(..block.len() * row).map_err(other)?;
            let mut target =
                (output.alias(start * row..(start + block.len()) * row)).map_err(other)?;
            ops_copy(device, [(&source, &mut target)])?;
        }
        Rows::new(&output, 0..pairs.len())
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
        for (at, block) in ids.chunks(Block::SIZE).enumerate() {
            let gathered = gather_rows_into::<TtsTextVocabulary, TtsTextWidth, ProjectionRows>(
                device,
                &embeddings.text,
                block,
                entry,
            )
            .await?;
            let inner: HbmTensor<bf16, Chip, m![ProjectionRows, TtsTextInner]> =
                Function::new(&embeddings.fc1, forward)
                    .forward(device, (), &mut (), &gathered)
                    .await?;
            let inner = Function::new(
                &furiosa_opt_models::ops::pointwise::activation::Silu,
                forward,
            )
            .forward(device, (), &mut (), &inner)
            .await?;
            let projected: HbmTensor<bf16, Chip, m![ProjectionRows, Spoken]> =
                Function::new(&embeddings.fc2, forward)
                    .forward(device, (), &mut (), &inner)
                    .await?;
            let projected = projected.into_buffer();
            let source = projected
                .alias(..block.len() * row)
                .map_err(io::Error::other)?;
            let start = at * Block::SIZE;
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
            let gathered =
                gather_rows::<TtsCodecRows, Spoken>(device, &self.embeddings.codecs, block, row)
                    .await?
                    .into_buffer();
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
}

/// How a host picks an entry from its FP32 scores: the first highest at temperature 0, else a
/// draw from the softmax of the scores over `temperature`, of the `top_k` highest (all at 0) and
/// of those the fewest whose mass reaches `top_p`, as Transformers samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    temperature: f32,
    top_k: usize,
    top_p: f32,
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
        let first = (0..scores.len()).fold(
            0,
            |best, at| if scores[at] > scores[best] { at } else { best },
        );
        if self.temperature <= 0.0 || scores.len() < 2 {
            return Ok(first);
        }
        let temperature = f64::from(self.temperature);
        // Highest first, ties by index: a total order, so the `top_k` it selects and then sorts
        // are the first `top_k` of the whole sorted order.
        let descending = |a: &usize, b: &usize| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b));
        let mut order: Vec<usize> = (0..scores.len()).collect();
        if self.top_k > 0 && self.top_k < order.len() {
            order.select_nth_unstable_by(self.top_k - 1, descending);
            order.truncate(self.top_k);
        }
        order.sort_by(descending);
        let highest = f64::from(scores[order[0]]) / temperature;
        let mut weights: Vec<f64> = (order.iter())
            .map(|&at| (f64::from(scores[at]) / temperature - highest).exp())
            .collect();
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
            return Ok(first);
        }
        let mut target = uniform * total;
        for (at, weight) in weights.iter().enumerate() {
            if target < *weight {
                return Ok(order[at]);
            }
            target -= weight;
        }
        Ok(order[weights.len() - 1])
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
