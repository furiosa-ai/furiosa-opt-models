//! The decoder implementations, one per size, and the checkpoints each one serves.

use super::{Entry, ErasedDecoder, Implementation, Matcher, PREFIX};
use crate::checkpoint::config::{
    Family, compiled,
    decoder::{Required, admits},
    kinds, language, refusal_load,
    scaling::TEMPERATURE,
};
use crate::checkpoint::{Checkpoint, Load, Quantization, Transfer, View};
use crate::model::decoder::{self, Root};
use crate::tensor::{Delta, Lazy, Staged};
use crate::{Dtype, Error};
use furiosa_opt_kernels::models::decoder::catalog::Geometry;
use furiosa_opt_kernels::models::decoder::gemma4::large;
use furiosa_opt_kernels::models::decoder::llama::dense::{llama3_8b, mistral_7b};
use furiosa_opt_kernels::models::decoder::qwen3::dense;
use furiosa_opt_kernels::models::decoder::{
    self as decoders, Base, Classifier, Model, Scheduled, Tiling, form, llama, mistral,
    muse_glimmer, qwen3,
};
use furiosa_opt_kernels::ops::functional::activation::elementwise::multiply::QueryScale;
use furiosa_opt_kernels::ops::functional::rotary::PairFrequencies;
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_kernels::tensor::quant::nvfp4::W4A16;
use furiosa_opt_std::prelude::AxisName;

pub(super) const LLAMA: &[Implementation] = &[
    Implementation::of::<llama::nvfp4::ForCausalLM>(llama::nvfp4::Size::SIZE, llama_nvfp4),
    Implementation::of::<llama::fp8::ForCausalLM>(llama::fp8::Size::SIZE, llama_fp8),
    Implementation::of::<llama3_8b::ForCausalLM>(
        <llama::Size<"8B">>::SIZE,
        root::<llama::Size<"8B">, form::Affine>,
    ),
];

pub(super) const MISTRAL: &[Implementation] = &[
    Implementation::of::<mistral_7b::ForCausalLM>(
        <llama::Size<"Mistral-7B">>::SIZE,
        root::<llama::Size<"Mistral-7B">, form::Affine>,
    ),
    Implementation::of::<mistral::nemo::ForCausalLM>("Mistral-Nemo-12B", mistral_nemo),
];

pub(super) const MISTRAL3: &[Implementation] =
    &[Implementation::nested::<mistral::ministral::ForCausalLM>(
        <mistral::ministral::Size as Geometry>::SIZE,
        ministral,
    )];

pub(super) const GEMMA4: &[Implementation] =
    &[Implementation::nested::<large::ForCausalLM>("31B", gemma4)];

pub(super) const MUSE_GLIMMER: &[Implementation] = &[Implementation::nested::<
    muse_glimmer::ForCausalLM,
>("30B", muse_glimmer)];

pub(super) const QWEN3: &[Implementation] = &[
    Implementation::of::<dense::b0_6::ForCausalLM>(
        <qwen3::Size<"0.6B">>::SIZE,
        root::<qwen3::Size<"0.6B">, form::Affine>,
    ),
    Implementation::of::<dense::b1_7::ForCausalLM>(
        <qwen3::Size<"1.7B">>::SIZE,
        root::<qwen3::Size<"1.7B">, form::Affine>,
    ),
    Implementation::of::<dense::b4::ForCausalLM>(
        <qwen3::Size<"4B">>::SIZE,
        root::<qwen3::Size<"4B">, form::Affine>,
    ),
    Implementation::of::<dense::b8::ForCausalLM>(
        <qwen3::Size<"8B">>::SIZE,
        root::<qwen3::Size<"8B">, form::Affine>,
    ),
    Implementation::of::<qwen3::fp8::ForCausalLM>(<qwen3::Size<"8B">>::SIZE, qwen3_fp8),
    Implementation::of::<Model<qwen3::Size<"0.6B">, form::ChannelScaled, Hbm>>(
        <qwen3::Size<"0.6B">>::SIZE,
        root::<qwen3::Size<"0.6B">, form::ChannelScaled>,
    ),
    Implementation::of::<Model<qwen3::Size<"1.7B">, form::ChannelScaled, Hbm>>(
        <qwen3::Size<"1.7B">>::SIZE,
        root::<qwen3::Size<"1.7B">, form::ChannelScaled>,
    ),
    Implementation::of::<Model<qwen3::Size<"4B">, form::ChannelScaled, Hbm>>(
        <qwen3::Size<"4B">>::SIZE,
        root::<qwen3::Size<"4B">, form::ChannelScaled>,
    ),
];

pub(super) const QWEN3_BASE: &[Implementation] = &[
    Implementation::base::<Base<qwen3::Size<"0.6B">, form::Affine>>(
        <qwen3::Size<"0.6B">>::SIZE,
        base::<qwen3::Size<"0.6B">, form::Affine>,
    ),
    Implementation::base::<Base<qwen3::Size<"1.7B">, form::Affine>>(
        <qwen3::Size<"1.7B">>::SIZE,
        base::<qwen3::Size<"1.7B">, form::Affine>,
    ),
    Implementation::base::<Base<qwen3::Size<"4B">, form::Affine>>(
        <qwen3::Size<"4B">>::SIZE,
        base::<qwen3::Size<"4B">, form::Affine>,
    ),
    Implementation::base::<Base<qwen3::Size<"8B">, form::Affine>>(
        <qwen3::Size<"8B">>::SIZE,
        base::<qwen3::Size<"8B">, form::Affine>,
    ),
];

pub(super) const QWEN3_CLASSIFIER: &[Implementation] = &[
    Implementation::of::<Scheduled<Classifier<qwen3::Size<"0.6B">, form::Affine>>>(
        <qwen3::Size<"0.6B">>::SIZE,
        root::<qwen3::Size<"0.6B">, form::Affine>,
    ),
    Implementation::of::<Scheduled<Classifier<qwen3::Size<"1.7B">, form::Affine>>>(
        <qwen3::Size<"1.7B">>::SIZE,
        root::<qwen3::Size<"1.7B">, form::Affine>,
    ),
    Implementation::of::<Scheduled<Classifier<qwen3::Size<"4B">, form::Affine>>>(
        <qwen3::Size<"4B">>::SIZE,
        root::<qwen3::Size<"4B">, form::Affine>,
    ),
    Implementation::of::<Scheduled<Classifier<qwen3::Size<"8B">, form::Affine>>>(
        <qwen3::Size<"8B">>::SIZE,
        root::<qwen3::Size<"8B">, form::Affine>,
    ),
];

impl Implementation {
    /// The decoder implementation for canonical HBM type `D`.
    const fn of<D>(size: &'static str, match_checkpoint: Matcher) -> Self
    where
        D: Transfer<In<Hbm> = D> + Root + 'static,
        D::In<Lazy>: Load,
        D::In<Delta>: Load,
        D::In<Staged>: Send + Sync + 'static,
    {
        Self::tiled::<D, D>(size, match_checkpoint)
    }

    /// The decoder implementation backed by `A` under adaptive tiling and `F` under fixed tiling.
    const fn tiled<A, F>(size: &'static str, match_checkpoint: Matcher) -> Self
    where
        A: Transfer<In<Hbm> = A> + Root + 'static,
        A::In<Lazy>: Load,
        A::In<Delta>: Load,
        A::In<Staged>: Send + Sync + 'static,
        F: Transfer<In<Hbm> = F> + Root + 'static,
        F::In<Lazy>: Load,
        F::In<Delta>: Load,
        F::In<Staged>: Send + Sync + 'static,
    {
        const {
            assert!(A::ADAPTERS == F::ADAPTERS);
            assert!(A::CHIPS == F::CHIPS);
            assert!(A::CACHE as usize == F::CACHE as usize);
        }
        Self {
            size,
            match_checkpoint,
            entry: Entry::Decoder {
                chips: A::CHIPS,
                kv_cache: A::CACHE,
                adapters: A::ADAPTERS,
                serve: |tiling, _, checkpoint, scope, quantization| match tiling {
                    Tiling::Adaptive => {
                        decoder::serve::<A>(tiling, checkpoint, scope, quantization)
                    }
                    Tiling::Fixed => decoder::serve::<F>(tiling, checkpoint, scope, quantization),
                },
            },
        }
    }

    /// The decoder `D` of a multimodal checkpoint, which nests the language model's config: a load
    /// reads that part alone, its rotation without the query temperature `match_checkpoint` admits.
    const fn nested<D>(size: &'static str, match_checkpoint: Matcher) -> Self
    where
        D: Transfer<In<Hbm> = D> + Root + 'static,
        D::In<Lazy>: Load,
        D::In<Delta>: Load,
        D::In<Staged>: Send + Sync + 'static,
    {
        Self {
            size,
            match_checkpoint,
            entry: Entry::Decoder {
                chips: D::CHIPS,
                kv_cache: D::CACHE,
                adapters: D::ADAPTERS,
                serve: |tiling, _, checkpoint, scope, quantization| {
                    let checkpoint = language_part(checkpoint);
                    decoder::serve::<D>(tiling, checkpoint, scope, quantization)
                },
            },
        }
    }

    /// The base model `D` over its size's schedule. A load for adapters runs the family's loop in
    /// every call, so a row keeps its bits beside rows that run with an adapter.
    const fn base<D>(size: &'static str, match_checkpoint: Matcher) -> Self
    where
        D: Transfer<In<Hbm> = D> + Root + 'static,
        D::In<Lazy>: Load,
        D::In<Delta>: Load,
        D::In<Staged>: Send + Sync + 'static,
        Scheduled<D>: Transfer<In<Hbm> = Scheduled<D>> + Root,
        <Scheduled<D> as Transfer>::In<Lazy>: Load,
        <Scheduled<D> as Transfer>::In<Delta>: Load,
        <Scheduled<D> as Transfer>::In<Staged>: Send + Sync + 'static,
    {
        Self {
            size,
            match_checkpoint,
            entry: Entry::Decoder {
                chips: D::CHIPS,
                kv_cache: D::CACHE,
                adapters: D::ADAPTERS,
                serve: |tiling, adapters, checkpoint, scope, quantization| match adapters {
                    true => decoder::serve::<D>(tiling, checkpoint, scope, quantization),
                    false => {
                        decoder::serve::<Scheduled<D>>(tiling, checkpoint, scope, quantization)
                    }
                },
            },
        }
    }

    /// Select the decoder implementation among `implementations` that serves `source`.
    pub(crate) fn choose_decoder(
        name: &str,
        implementations: &'static [Self],
        source: View<'_>,
    ) -> Result<(&'static Self, &'static str), Error> {
        let decoders: Vec<&'static Self> = implementations
            .iter()
            .filter(|entry| matches!(entry.entry, Entry::Decoder { .. }))
            .collect();
        if decoders.is_empty() {
            let (kind, reason) = if implementations
                .iter()
                .any(|entry| matches!(entry.entry, Entry::Diffusion { .. }))
            {
                ("pipeline", "a pipeline loads through its family")
            } else {
                (
                    "encoder",
                    "a media encoder loads alone; use Vision or Audio",
                )
            };
            return Err(Error::Unsupported {
                name: kind.into(),
                reason: reason.into(),
            });
        }
        Self::choose_from(name, &decoders, source)
    }

    pub(crate) fn serve_decoder(
        &self,
        tiling: Tiling,
        adapters: bool,
        checkpoint: Checkpoint,
        scope: &'static str,
        quantization: Option<Quantization>,
    ) -> Box<dyn ErasedDecoder> {
        match self.entry {
            Entry::Decoder { serve, .. } => {
                serve(tiling, adapters, checkpoint, scope, quantization)
            }
            _ => unreachable!("choose_decoder selects a decoder implementation"),
        }
    }

    /// The element type of the decoder's cached keys and values.
    pub(crate) fn kv_cache(&self) -> Dtype {
        match self.entry {
            Entry::Decoder { kv_cache, .. } => kv_cache,
            _ => unreachable!("choose_decoder selects a decoder implementation"),
        }
    }

    /// Adapters a call of the decoder runs at most: none when its projections take none.
    pub(crate) fn adapters(&self) -> usize {
        match self.entry {
            Entry::Decoder { adapters, .. } => adapters,
            Entry::Encoder { .. } | Entry::Diffusion { .. } => 0,
        }
    }
}

/// Matches a decoder with a head, stored from the checkpoint's root.
fn root<G: Family, P: Required>(source: View<'_>) -> Result<&'static str, Error> {
    check::<G>(source.config())?;
    admits::<P>(source).map(|()| "")
}

/// Matches a base model, stored from the checkpoint's root or under `PREFIX`, never both.
fn base<G: Family, P: Required>(source: View<'_>) -> Result<&'static str, Error> {
    check::<G>(source.config())?;
    admits::<P>(source)?;
    match (
        source.contains("embed_tokens.weight"),
        source.contains("model.embed_tokens.weight"),
    ) {
        (true, true) => Err(Error::InvalidData {
            name: "embed_tokens.weight".into(),
            reason: format!("the checkpoint holds a base model at its root and under {PREFIX}"),
        }),
        (false, true) => Ok(PREFIX),
        _ => Ok(""),
    }
}

fn qwen3_fp8(source: View<'_>) -> Result<&'static str, Error> {
    check::<kinds::decoder::qwen3::fp8::Config>(source.config()).map(|()| "")
}

fn llama_fp8(source: View<'_>) -> Result<&'static str, Error> {
    root::<llama::fp8::Size, form::TokenScaled>(source)
}

fn llama_nvfp4(source: View<'_>) -> Result<&'static str, Error> {
    root::<llama::nvfp4::Size, form::Nvfp4BlockScaled<W4A16>>(source)
}

fn mistral_nemo(source: View<'_>) -> Result<&'static str, Error> {
    let config = <kinds::decoder::mistral::Config>::parse(source.config()).map_err(refusal_load)?;
    config
        .unscaled(mistral::nemo::THETA)
        .map_err(refusal_load)?;
    admits::<mistral::Quantized>(source).map(|()| "")
}

/// `checkpoint` with its nested language config as its config: untied where it declares no tying, as
/// the class defaults, and without the query temperature its matcher admitted.
fn language_part(mut checkpoint: Checkpoint) -> Checkpoint {
    if let Some(config) = checkpoint.configs.get_mut("config.json")
        && let Ok(text) = language(config)
    {
        let mut text = text.into_owned();
        if let Some(rotary) = text["rope_parameters"].as_object_mut() {
            rotary.remove(TEMPERATURE);
        }
        if let Some(fields) = text.as_object_mut() {
            fields.entry("tie_word_embeddings").or_insert(false.into());
        }
        *config = text;
    }
    checkpoint
}

/// Matches Ministral 3's language model beside an image encoder, which the load leaves unread.
fn ministral(source: View<'_>) -> Result<&'static str, Error> {
    use mistral::{LAYERS, NORM_EPSILON, SCORE_SCALE, ministral};
    type Config = kinds::decoder::mistral::Config<
        ministral::Sizes,
        form::Affine,
        LAYERS,
        NORM_EPSILON,
        SCORE_SCALE,
        QueryScale,
    >;
    let text = language(source.config()).map_err(refusal_load)?;
    let config = Config::parse(&text).map_err(refusal_load)?;
    let (unscaled, window) = (
        config.query().original.get(),
        decoders::Positions::<ministral::Size>::SIZE,
    );
    if unscaled < window {
        return Err(Error::Unsupported {
            name: "config.json:text_config.rope_parameters".into(),
            reason: format!(
                "queries scale from position {unscaled}, compiled {window} unscaled positions"
            ),
        });
    }
    admits::<form::Affine>(source).map(|()| "language_model")
}

/// Matches Gemma 4 31B's language model beside its vision tower, which the load leaves unread.
fn gemma4(source: View<'_>) -> Result<&'static str, Error> {
    use large::{FULL, ORDER, Projections, SLIDING, Sizes, THETA, WINDOW, full, sliding};
    type Config = kinds::decoder::gemma4::Config<Sizes, Projections, SLIDING, FULL, ORDER>;
    let text = language(source.config()).map_err(refusal_load)?;
    let config = Config::parse(&text).map_err(refusal_load)?;
    compiled("sliding_window", config.window, WINDOW).map_err(refusal_load)?;
    let bases = PairFrequencies::unscaled::<sliding::Head>(THETA[0])
        .and_then(|own| Ok((own, PairFrequencies::unscaled::<full::Head>(THETA[1])?)));
    let bases = bases.map_err(refusal_load)?;
    compiled("rope_parameters", config.rotary, bases).map_err(refusal_load)?;
    admits::<Projections>(source).map(|()| "")
}

fn muse_glimmer(source: View<'_>) -> Result<&'static str, Error> {
    kinds::decoder::muse_glimmer::check(source.config()).map_err(refusal_load)?;
    admits::<form::BlockScaled>(source).map(|()| "")
}

fn check<G: Family>(config: &serde_json::Value) -> Result<(), Error> {
    G::parse(config).map(drop).map_err(refusal_load)
}

#[cfg(test)]
pub(super) mod tests {
    use super::{Implementation, base, llama_nvfp4};
    use crate::checkpoint::{Checkpoint, LeafOp, Load, Loader, PatchOp, Path, Transfer, View};
    use crate::model::decoder::{Cache, Limits, Output, Plan, Root, Rows};
    use crate::{Dtype, Error, Tensor};
    use furiosa_opt_kernels::models::decoder::{Tiling, form, qwen3};
    use furiosa_opt_kernels::tensor::memory::Memory;
    use furiosa_opt_std::prelude::{Broadcast, Device, m};
    use serde_json::{Value, json};
    use std::convert::Infallible;

    /// A decoder that serves the checkpoints whose config's `size` is its size or `every`: a
    /// hidden-row decoder when large, a token decoder when small.
    struct Fixture<const LARGE: bool>;

    const fn fixture_size<const LARGE: bool>() -> &'static str {
        if LARGE { "large" } else { "small" }
    }

    fn match_fixture<const LARGE: bool>(source: View<'_>) -> Result<&'static str, Error> {
        let expected = fixture_size::<LARGE>();
        match source.config()["size"].as_str() {
            Some(size) if size == expected || size == "every" => Ok(""),
            _ => Err(Error::InvalidData {
                name: "config.json:size".into(),
                reason: format!("not {expected}"),
            }),
        }
    }

    impl<const LARGE: bool> Load for Fixture<LARGE> {
        fn load(_: &mut Loader<'_>) -> Result<Self, Error> {
            Ok(Self)
        }
    }

    impl<const LARGE: bool> Transfer for Fixture<LARGE> {
        type In<X: Memory> = Self;

        fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
            _: &'a Self,
            _: &mut O,
            _: &mut Path,
        ) -> Result<Self, Error> {
            Ok(Self)
        }

        fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
            _: &mut Self,
            _: &'a Self,
            _: &mut O,
            _: &mut Path,
        ) -> Result<(), Error> {
            Ok(())
        }
    }

    impl<const LARGE: bool> Root for Fixture<LARGE> {
        type Size = qwen3::Size<"0.6B">;
        type Scalar = i32;
        type Row = m![1];
        type Selected = m![1];
        type Adapting = Infallible;
        const OUTPUT: Output = if LARGE {
            Output::Hidden
        } else {
            Output::Tokens
        };
        const CHIPS: usize = 2;

        fn limits(_: Tiling) -> Limits {
            unreachable!("a registry test plans no call")
        }

        async fn call(
            &self,
            _: &mut Device,
            _: &[&Cache],
            _: Plan<'_, Infallible>,
            _: Tiling,
        ) -> Result<Rows<i32, m![1]>, Error> {
            unreachable!("a registry test calls no decoder")
        }
    }

    /// The implementations of a name: a small decoder and a large one.
    pub(in crate::registry) const SIZES: &[Implementation] = &[
        Implementation::of::<Fixture<false>>(fixture_size::<false>(), match_fixture::<false>),
        Implementation::of::<Fixture<true>>(fixture_size::<true>(), match_fixture::<true>),
    ];

    /// The one implementation that matches the checkpoint's config is chosen and builds its
    /// stateless decoder; a config none serves is refused with each one's refusal, or a lone one's
    /// own, and one that several serve is refused.
    #[test]
    fn chooses_the_one_implementation_that_serves_the_config() {
        let source = |size: &str| -> Checkpoint {
            Checkpoint {
                configs: [("config.json".into(), json!({ "size": size }))].into(),
                ..Default::default()
            }
        };
        let large = source("large");
        let (chosen, scope) =
            Implementation::choose_decoder("Causal", SIZES, large.view()).unwrap();
        assert_eq!((chosen.size(), scope), ("large", ""));
        assert_eq!(
            chosen
                .serve_decoder(Tiling::Adaptive, false, large.clone(), scope, None)
                .output(),
            Output::Hidden
        );
        let refusal = |implementations, size| {
            let source = source(size);
            match Implementation::choose_decoder("Causal", implementations, source.view()) {
                Err(Error::InvalidData { name, reason }) => (name, reason),
                other => panic!("{size}: {:?}", other.map(|(entry, _)| entry.size())),
            }
        };
        let unserved = concat!(
            "no implementation serves the checkpoint: ",
            "config.json:size: not small; config.json:size: not large",
        );
        assert_eq!(refusal(SIZES, "huge"), ("Causal".into(), unserved.into()));
        let several = "implementations of sizes small; large all serve the checkpoint";
        assert_eq!(refusal(SIZES, "every"), ("Causal".into(), several.into()));
        let lone = refusal(&SIZES[..1], "huge");
        assert_eq!(lone, ("config.json:size".into(), "not small".into()));
    }

    /// A tiled implementation serves its adaptive type under adaptive tiling and its fixed type
    /// under fixed tiling.
    #[test]
    fn serves_by_tiling() {
        let tiled = Implementation::tiled::<Fixture<false>, Fixture<true>>(
            fixture_size::<false>(),
            match_fixture::<false>,
        );
        assert_eq!(
            tiled
                .serve_decoder(Tiling::Adaptive, false, Checkpoint::default(), "", None)
                .output(),
            Output::Tokens
        );
        assert_eq!(
            tiled
                .serve_decoder(Tiling::Fixed, false, Checkpoint::default(), "", None)
                .output(),
            Output::Hidden
        );
    }

    /// Every registered decoder of an architecture returns the rows that architecture names.
    #[test]
    fn serves_the_output_of_its_architecture() {
        for (name, expected) in [
            ("Qwen3ForCausalLM", Output::Tokens),
            ("Qwen3Model", Output::Hidden),
            ("Qwen3ForSequenceClassification", Output::Scores),
        ] {
            let (_, implementations) = Implementation::listed(&[name]).unwrap();
            for implementation in implementations {
                let output = implementation
                    .serve_decoder(Tiling::Adaptive, false, Checkpoint::default(), "", None)
                    .output();
                assert_eq!(output, expected, "{name} {}", implementation.size());
            }
        }
    }

    /// A base model is read at the root of a checkpoint of its own layout and under `model` of a
    /// causal one; a checkpoint holding both, or a config its size does not serve, is refused,
    /// the config by the kind of its refusal.
    #[test]
    fn scopes_a_base_model_at_its_layout() {
        let published = || {
            json!({
                "architectures": ["Qwen3ForCausalLM"], "attention_bias": false, "attention_dropout": 0.0,
                "bos_token_id": 151643, "eos_token_id": 151645, "head_dim": 128, "hidden_act": "silu",
                "hidden_size": 1024, "initializer_range": 0.02, "intermediate_size": 3072,
                "max_position_embeddings": 40960, "max_window_layers": 28, "model_type": "qwen3",
                "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8,
                "rms_norm_eps": 1e-06, "rope_scaling": null, "rope_theta": 1000000,
                "sliding_window": null, "tie_word_embeddings": true, "torch_dtype": "bfloat16",
                "transformers_version": "4.51.0", "use_cache": true, "use_sliding_window": false,
                "vocab_size": 151936
            })
        };
        let scope = |config: Value, names: &[&str]| {
            let stored = Tensor::from_bytes(vec![0; 2], vec![1], Dtype::Bf16).unwrap();
            let tensors = names.iter().map(|&name| (name.to_owned(), stored.clone()));
            let source = Checkpoint {
                configs: [("config.json".into(), config)].into(),
                tensors: tensors.collect(),
            };
            base::<qwen3::Size<"0.6B">, form::Affine>(source.view())
        };
        let root = "embed_tokens.weight";
        let nested = "model.embed_tokens.weight";
        assert_eq!(scope(published(), &[root]).unwrap(), "");
        assert_eq!(scope(published(), &[nested]).unwrap(), "model");
        let both = "the checkpoint holds a base model at its root and under model";
        let mut windowed = published();
        windowed["use_sliding_window"] = json!(true);
        let mut wide = published();
        wide["hidden_size"] = json!(1000);
        for (refused, expected) in [
            (
                scope(published(), &[root, nested]),
                format!("invalid {root}: {both}"),
            ),
            (
                scope(windowed, &[]),
                "unsupported config.json: use_sliding_window: Qwen3 attends the whole history"
                    .into(),
            ),
            (
                scope(wide, &[]),
                "invalid config.json: hidden_size: 1000, the size 0.6B holds 1024".into(),
            ),
        ] {
            let refusal = match refused {
                Err(Error::InvalidData { name, reason }) => format!("invalid {name}: {reason}"),
                Err(Error::Unsupported { name, reason }) => {
                    format!("unsupported {name}: {reason}")
                }
                other => panic!("{other:?}"),
            };
            assert_eq!(refusal, expected);
        }
    }

    /// NVFP4 Llama 3.1 8B admits the pinned ModelOpt checkpoint.
    #[test]
    fn admits_the_pinned_modelopt_checkpoint() {
        let config: Value = serde_json::from_str(
            r#"{
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "vocab_size": 128256, "hidden_act": "silu", "rms_norm_eps": 1e-5,
            "max_position_embeddings": 131072, "rope_theta": 500000.0,
            "tie_word_embeddings": false, "attention_bias": false, "mlp_bias": false,
            "rope_scaling": {
                "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                "high_freq_factor": 4.0, "original_max_position_embeddings": 8192
            },
            "quantization_config": {
                "quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "ignore": ["lm_head"],
                "config_groups": {"group_0": {
                    "targets": ["Linear"],
                    "weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16},
                    "input_activations": null
                }},
                "kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"}
            }
        }"#,
        )
        .unwrap();
        let source = Checkpoint {
            configs: [("config.json".into(), config)].into(),
            ..Default::default()
        };
        assert_eq!(llama_nvfp4(source.view()).unwrap(), "");
    }

    /// Ministral 3's language model reads every tensor its checkpoint stores for it and leaves the
    /// image encoder's; an absent one is named.
    #[test]
    fn ministral_takes_the_language_tensors_of_its_checkpoint() {
        use crate::checkpoint::load_at;
        use crate::tensor::Lazy;
        use furiosa_opt_kernels::models::decoder::mistral::ministral::ForCausalLM;

        let zeros = |shape: &[usize]| {
            let bytes = vec![0; 2 * shape.iter().product::<usize>()];
            Tensor::from_bytes(bytes, shape.to_vec(), Dtype::Bf16).unwrap()
        };
        let config = json!({"text_config": {
            "vocab_size": 131072, "max_position_embeddings": 262144,
            "rope_parameters": {
                "beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0, "llama_4_scaling_beta": 0.1,
                "mscale": 1.0, "mscale_all_dim": 1.0, "original_max_position_embeddings": 16384,
                "rope_theta": 1000000000.0, "rope_type": "yarn",
            },
        }});
        let mut checkpoint = Checkpoint {
            configs: [("config.json".into(), config)].into(),
            ..Default::default()
        };
        let mut store = |name: String, shape: &[usize]| {
            checkpoint.tensors.insert(name, zeros(shape));
        };
        store("vision_tower.ln_pre.weight".into(), &[1024]);
        store("language_model.lm_head.weight".into(), &[131072, 5120]);
        store(
            "language_model.model.embed_tokens.weight".into(),
            &[131072, 5120],
        );
        store("language_model.model.norm.weight".into(), &[5120]);
        for layer in 0..40 {
            for (name, shape) in [
                ("input_layernorm", &[5120][..]),
                ("post_attention_layernorm", &[5120]),
                ("self_attn.q_proj", &[4096, 5120]),
                ("self_attn.k_proj", &[1024, 5120]),
                ("self_attn.v_proj", &[1024, 5120]),
                ("self_attn.o_proj", &[5120, 4096]),
                ("mlp.gate_proj", &[16384, 5120]),
                ("mlp.up_proj", &[16384, 5120]),
                ("mlp.down_proj", &[5120, 16384]),
            ] {
                store(
                    format!("language_model.model.layers.{layer}.{name}.weight"),
                    shape,
                );
            }
        }
        let mut checkpoint = super::language_part(checkpoint);
        let load = |checkpoint: &Checkpoint| {
            load_at::<<ForCausalLM as Transfer>::In<Lazy>>(checkpoint.view(), "language_model")
                .map(drop)
        };
        load(&checkpoint).unwrap();
        let name = "language_model.model.layers.3.mlp.down_proj.weight";
        assert!(checkpoint.tensors.remove(name).is_some());
        match load(&checkpoint) {
            Err(Error::Missing(names)) => assert_eq!(names, [name]),
            other => panic!("{other:?}"),
        }
    }
}
