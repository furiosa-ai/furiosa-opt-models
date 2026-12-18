//! Gemma 4's paired text and pre-encoded-media decoder root.

mod cache;
mod geometry;
mod operands;
use cache::{CallPlan, cache_spec};
use operands::CallOperands;

use super::submission::{output_rows, submit_waves};
use super::{Batch, Completion, Limits, Model, Output, Rows, Submission};
use crate::{Checkpoint, Function, Load, LoadError, Tiling, forward};
use furiosa_opt_models::Module;
use furiosa_opt_models::load::{Context as LoadContext, Named};
use furiosa_opt_models::models::decoder::attention::gemma4 as model;
use furiosa_opt_models::models::decoder::{self, Shape};
use furiosa_opt_models::models::{Class, Family, Implements};
use furiosa_opt_models::modules::attention::Cached;
use furiosa_opt_models::modules::generic::{Interleave, Then};
use furiosa_opt_models::modules::language::{Backbone, Normalized};
use furiosa_opt_models::modules::multimodal::{InputEmbedding, ReplaceRows};
use furiosa_opt_models::modules::transformer::SandwichNorm;
use furiosa_opt_models::ops::index::scatter::Scatter;
use furiosa_opt_models::ops::normalization::RmsNorm;
use furiosa_opt_models::ops::pointwise::{activation::NewGelu, add};
use furiosa_opt_models::ops::rotary::PairFrequencies;
use furiosa_opt_models::tensor::cache::Blocks;
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use std::convert::Infallible;
use std::io;

axes![BatchRows = 128];

type ModelConfig = model::Config<
    model::Sizes,
    model::Quantized,
    { model::SLIDING },
    { model::FULL },
    { model::ORDER },
>;
type Hidden = <model::Sizes as Shape>::Hidden;
type Vocabulary = <model::Sizes as Shape>::Vocabulary;
type LogitRow = m![{ Symbol<Vocabulary> }];
type Queries = <model::Sizes as Shape>::Queries;
type Sliding = <model::Sizes as Shape>::First;
type Full = <model::Sizes as Shape>::Second;
type SlidingLayer = Blocks<model::sliding::Heads, model::sliding::Head>;
type FullLayer = Blocks<model::full::Heads, model::full::Head>;
type LayerCaches = ([SlidingLayer; model::SLIDING], [FullLayer; model::FULL]);
type SlidingFrequencies = PairFrequencies<model::sliding::Head>;
type FullFrequencies = PairFrequencies<model::full::Rotated>;
type TokenEmbedding = model::Embedding<Vocabulary, Hidden>;
type MediaEmbedding = InputEmbedding<TokenEmbedding, (), (), ReplaceRows<Hidden>>;
type FeedForward =
    decoder::FeedForward<model::Quantized, Hidden, <model::Sizes as Shape>::Intermediate, NewGelu>;
type LayerScale = Named<"layer_scalar", model::LayerScalar>;
type SlidingAttention = Cached<
    model::Qkv<Hidden, Queries, Sliding, model::Quantized>,
    decoder::Position<Sliding>,
    Scatter,
    (),
    decoder::Attend<Sliding, { 1.0_f32.to_bits() as usize }>,
    Named<"o_proj", decoder::Output<model::Quantized, Hidden, Sliding>>,
>;
type FullAttention = Cached<
    model::SharedQkv<Hidden, Queries, Full, model::Quantized>,
    decoder::Position<Full>,
    Scatter,
    (),
    decoder::Attend<Full, { 1.0_f32.to_bits() as usize }>,
    Named<"o_proj", decoder::Output<model::Quantized, Hidden, Full>>,
>;
type SlidingModelLayer =
    Then<SandwichNorm<SlidingAttention, FeedForward, RmsNorm<Hidden>, add::Add>, LayerScale>;
type FullModelLayer =
    Then<SandwichNorm<FullAttention, FeedForward, RmsNorm<Hidden>, add::Add>, LayerScale>;
type ModelLayers = Interleave<
    (
        [SlidingModelLayer; model::SLIDING],
        [FullModelLayer; model::FULL],
    ),
    { model::ORDER },
>;
type GemmaBody = Normalized<Backbone<MediaEmbedding, ModelLayers>, RmsNorm<Hidden>>;
type GemmaHead = model::Head<Vocabulary, Hidden>;
type DecoderModel = Then<GemmaBody, GemmaHead>;

/// A loadable Gemma 4 paired model with checkpoint-bound rotary and cache geometry.
#[derive(DeviceSend)]
struct Gemma4Call {
    model: DecoderModel,
}

impl<'a> Load<&'a Checkpoint> for Gemma4Call {
    fn load(context: &mut LoadContext<'_>, checkpoint: &'a Checkpoint) -> Result<Self, LoadError> {
        context.config("text_config", |cx| {
            cx.field("", "", |cx| {
                cx.checkpoint(checkpoint, |cx| {
                    let body = cx.field("model", "", |cx| GemmaBody::load(cx, checkpoint))?;
                    let head = cx.tied("lm_head", "lm_head", "embed_tokens", |cx| {
                        GemmaHead::load(cx, checkpoint)
                    })?;
                    Ok(Self {
                        model: furiosa_opt_models::Then(body, head),
                    })
                })
            })
        })
    }
}

impl<'a, Features> Module<model::Context<'a, Features>, (), &mut ()> for Gemma4Call
where
    ReplaceRows<Hidden>: for<'s, 'x, 'y, 'b> Module<
            (&'x HbmTensor<bf16, Chip, m![Hidden]>, &'y Features, &'b ()),
            (),
            &'s mut (),
            Output = HbmTensor<bf16, Chip, m![Hidden]>,
        >,
{
    type Output = HbmTensor<bf16, Chip, LogitRow>;

    fn forward(
        &self,
        device: &mut Device,
        (): (),
        _: &mut (),
        context: model::Context<'a, Features>,
    ) -> Self::Output {
        let model::Context {
            token,
            features,
            sliding,
            full,
            caches: (sliding_caches, full_caches),
        } = context;
        let media = [(features, ())];
        let mut embedding_state = (((), ()), (), (), ());
        let mut hidden =
            self.model
                .0
                .0
                .embedding
                .forward(device, (), &mut embedding_state, (&token, &media));

        macro_rules! layer_state {
            ($cache:expr, $operands:ident) => {{
                let attention = (
                    ((((), ()), ()), (((), ()), ()), (((), ()), ())),
                    ($cache, &$operands.write, &$operands.read),
                    (),
                );
                let feedforward = ((((), ()), ()), ((), ()));
                (((attention, ()), (feedforward, ())), ())
            }};
        }

        // Index each fixed state array directly. Iterator::next would leave a runtime
        // Option in the rolled device loop, which the NPU compiler cannot select.
        let (positions, period, groups, counts) = const {
            (
                ModelLayers::POSITIONS.0,
                ModelLayers::PERIOD,
                model::ORDER.len() / ModelLayers::PERIOD,
                ModelLayers::COUNTS,
            )
        };
        for group in 0..groups {
            let (mut a, mut b) = (0, 0);
            #[unroll]
            for offset in 0..period {
                if a < counts[0] && positions[a] == offset {
                    let index = group * counts[0] + a;
                    let mut state = layer_state!(&mut sliding_caches[index], sliding);
                    hidden = self.model.0.0.body.layers.0[index]
                        .forward(device, &sliding, &mut state, hidden);
                    a += 1;
                } else {
                    let index = group * counts[1] + b;
                    let mut state = layer_state!(&mut full_caches[index], full);
                    hidden = self.model.0.0.body.layers.1[index]
                        .forward(device, &full, &mut state, hidden);
                    b += 1;
                }
            }
        }
        let hidden = self.model.0.1.forward(device, (), &mut (), &hidden);
        self.model
            .1
            .forward(device, (), &mut ((((), ()), ()), ()), &hidden)
    }
}

impl Implements for Gemma4Call {
    const SIZE: &'static str = "12B";
    const CLASS: Class = Class {
        family: "gemma4",
        name: "ForConditionalGeneration",
    };

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        ModelConfig::parse(source.config()).map_err(config_error)?;
        Ok("model.language_model")
    }
}

/// The registered Gemma 4 text root with pre-encoded media input support.
pub(crate) struct Gemma4Decoder {
    call: Gemma4Call,
    positions: usize,
    window: usize,
    sliding_frequencies: SlidingFrequencies,
    full_frequencies: FullFrequencies,
}

impl<'a> Load<&'a Checkpoint> for Gemma4Decoder {
    fn load(context: &mut LoadContext<'_>, checkpoint: &'a Checkpoint) -> Result<Self, LoadError> {
        let config = ModelConfig::parse(checkpoint.config()).map_err(config_error)?;
        let (positions, window) = (config.positions, config.window);
        let (sliding_frequencies, full_frequencies) = config.rotary;
        let call = Gemma4Call::load(context, checkpoint)?;
        Ok(Self {
            call,
            positions,
            window,
            sliding_frequencies,
            full_frequencies,
        })
    }
}

impl Implements for Gemma4Decoder {
    const SIZE: &'static str = Gemma4Call::SIZE;
    const CLASS: Class = Gemma4Call::CLASS;

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        Gemma4Call::scope(source)
    }
}

impl Model for Gemma4Decoder {
    const OUTPUT: Output = Output::Logits;
    type Output = Rows<bf16, LogitRow>;
    type Layers = LayerCaches;
    type Adapter = Infallible;

    fn limits(_: Tiling) -> Limits {
        unreachable!("Gemma 4 limits require checkpoint metadata")
    }

    fn configured_limits(checkpoint: &Checkpoint, _: Tiling) -> Result<Limits, LoadError> {
        let config = ModelConfig::parse(checkpoint.config()).map_err(config_error)?;
        Ok(gemma_limits(config.positions, config.window))
    }

    fn layers(storage: &[furiosa_opt_std::runtime::HbmBuffer]) -> io::Result<Self::Layers> {
        if storage.len() != model::SLIDING + model::FULL {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Gemma 4 cache layer count differs from model geometry",
            ));
        }
        let (sliding, full) = storage.split_at(model::SLIDING);
        let sliding = sliding
            .iter()
            .map(|buffer| {
                SlidingLayer::from_buffers([buffer.alias(..).map_err(io::Error::other)?])
            })
            .collect::<io::Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Gemma 4 sliding cache count differs",
                )
            })?;
        let full = full
            .iter()
            .map(|buffer| FullLayer::from_buffers([buffer.alias(..).map_err(io::Error::other)?]))
            .collect::<io::Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Gemma 4 full cache count differs",
                )
            })?;
        Ok((sliding, full))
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

impl Gemma4Decoder {
    async fn execute(
        &self,
        device: &mut Device,
        layers: &mut LayerCaches,
        batch: &Batch<'_, Infallible>,
    ) -> io::Result<Submission<Rows<bf16, LogitRow>>> {
        let kept = batch.kept().to_vec();
        let (plan, operands) =
            CallOperands::stage(device, batch, CallPlan::new(self, batch)?).await?;

        let row_bytes = Rows::<bf16, LogitRow>::bytes();
        let output_capacity = operands.rows.max(1);
        let output_buffer =
            HbmBuffer::alloc(device, output_capacity * row_bytes).map_err(io::Error::other)?;
        let output_rows = output_rows(&kept, operands.rows, "Gemma 4")?;
        let output = Rows::new(&output_buffer, 0..kept.len())?;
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
        let context = operands.context(row, layers)?;
        let row_bytes = Rows::<bf16, LogitRow>::bytes();
        let mut output =
            alias::<bf16, Chip, LogitRow>(output_buffer, output_start..output_start + row_bytes)?;
        let mut state = ();
        if let Some(features) = operands.feature(row)? {
            let model::Context {
                token,
                sliding,
                full,
                caches,
                ..
            } = context;
            let context = model::Context {
                token,
                features,
                sliding,
                full,
                caches,
            };
            Function::new(&self.call, forward).forward_into_tracked(
                device,
                (),
                &mut state,
                context,
                &mut output,
            )
        } else {
            Function::new(&self.call, forward).forward_into_tracked(
                device,
                (),
                &mut state,
                context,
                &mut output,
            )
        }
    }
}

fn _load_contracts() {
    fn loads<T: for<'a> Load<&'a Checkpoint>>() {}
    loads::<MediaEmbedding>();
    loads::<ModelLayers>();
    loads::<GemmaBody>();
}

fn gemma_limits(positions: usize, window: usize) -> Limits {
    Limits {
        window: positions,
        rows: BatchRows::SIZE,
        prompt_slots: Some(BatchRows::SIZE),
        cache: cache_spec(window).expect("validated Gemma 4 sliding window"),
        adapters: 0,
        input_override_width: Some(Hidden::SIZE),
    }
}

fn config_error(error: io::Error) -> LoadError {
    LoadError::InvalidData {
        name: "config.json".into(),
        reason: error.to_string(),
    }
}
