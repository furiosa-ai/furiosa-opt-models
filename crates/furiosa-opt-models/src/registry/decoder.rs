//! The decoders, one per size and stored form of its projections, the checkpoints each serves and
//! the kernel that launches it.
//!
//! - A decoder runs as [`Scheduled`] where its model has a schedule for its form and size, and as
//!   [`Sequential`], the walk of its tree, everywhere else. This module alone chooses.
//! - No schedule adds adapters, so a call that runs some walks the tree over the same weights.

use super::{Candidate, Check, PREFIX};
use crate::Error;
use crate::checkpoint::config::decoder::{Config, Projections, Spectrum, Window, language};
use crate::checkpoint::config::rotary::Rotary;
use crate::checkpoint::config::{self, fixed};
use crate::checkpoint::{Delta, Host, Load, Storage, Transfer, View};
use crate::models::decoder::{Args, Calls, Held, Idle, Kernels, Kind, Launches, Options};
use furiosa_opt_kernels::models::decoder::{
    self, Columns,
    gemma4::Gemma4ForCausalLM,
    llama, mistral, mistral3, muse_glimmer,
    qwen3::{self, ChannelScaled, Dense, QWEN3_0_6B, QWEN3_1_7B, QWEN3_4B, QWEN3_8B, RowScaled},
};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_kernels::tensor::quantization::{Activations, Quantization, ScalePoint};
use furiosa_opt_kernels::{Module, Scheduled, Sequential};
use furiosa_opt_std::prelude::*;

const LLAMA: Config = Config {
    epsilon: llama::EPSILON,
    tied: false,
    window: Window::Absent,
    rotary: Spectrum::Configured,
};
const QWEN: Config = Config {
    epsilon: qwen3::EPSILON,
    tied: true,
    window: Window::Disabled,
    rotary: Spectrum::Configured,
};
const UNTIED: Config = Config {
    tied: false,
    ..QWEN
};

pub(crate) static DECODERS: &[Candidate<Options, Calls>] = &[
    quantized::<
        Scheduled<llama::LlamaForCausalLM<{ llama::CONFIG }, llama::BlockScaled, { llama::DEPTH }>>,
        { llama::CONFIG },
        { llama::DEPTH },
    >("LlamaForCausalLM", "8B", llama_nvfp4),
    quantized::<
        Scheduled<
            llama::LlamaForCausalLM<{ llama::CONFIG }, llama::ChannelScaled, { llama::DEPTH }>,
        >,
        { llama::CONFIG },
        { llama::DEPTH },
    >("LlamaForCausalLM", "8B", |source, _| {
        admit::<{ llama::CONFIG }>(source, LLAMA, Projections::Stored(Quantization::Fp8Channel))
    }),
    causal::<
        Scheduled<
            llama::LlamaForCausalLM<
                { llama::CONFIG },
                llama::Dense<{ llama::CONFIG }>,
                { llama::DEPTH },
            >,
        >,
        { llama::CONFIG },
        { llama::DEPTH },
    >("LlamaForCausalLM", "8B", dense::<{ llama::CONFIG }>),
    causal::<
        Scheduled<
            mistral::paged::MistralForCausalLM<
                { mistral::paged::CONFIG },
                llama::Dense<{ mistral::paged::CONFIG }>,
                32,
            >,
        >,
        { mistral::paged::CONFIG },
        32,
    >(
        "MistralForCausalLM",
        "Mistral-7B",
        dense::<{ mistral::paged::CONFIG }>,
    ),
    launched::<mistral::nemo::ForCausalLM, Scheduled<mistral::nemo::ForCausalLM>>(
        "MistralForCausalLM",
        "Mistral-Nemo-12B",
        mistral_nemo,
    ),
    Candidate {
        scope: "language_model",
        ..causal::<
            Sequential<mistral3::Mistral3ForCausalLM>,
            { mistral3::CONFIG },
            { mistral3::DEPTH },
        >("Mistral3ForConditionalGeneration", "14B", ministral)
    },
    launched::<Gemma4ForCausalLM, Scheduled<Gemma4ForCausalLM>>(
        "Gemma4ForConditionalGeneration",
        "31B",
        gemma4,
    ),
    launched::<Gemma4ForCausalLM, Scheduled<Gemma4ForCausalLM>>("Gemma4ForCausalLM", "31B", gemma4),
    launched::<muse_glimmer::ForCausalLM, Sequential<muse_glimmer::ForCausalLM>>(
        "MuseGlimmerForConditionalGeneration",
        "30B",
        muse,
    ),
    launched::<muse_glimmer::ForCausalLM, Sequential<muse_glimmer::ForCausalLM>>(
        "MuseGlimmerForCausalLM",
        "30B",
        muse,
    ),
    causal::<
        Scheduled<qwen3::Qwen3ForCausalLM<QWEN3_0_6B, Dense<QWEN3_0_6B>, 28, true>>,
        QWEN3_0_6B,
        28,
    >("Qwen3ForCausalLM", "0.6B", |source, _| {
        admit::<QWEN3_0_6B>(source, QWEN, Projections::Dense)
    }),
    causal::<
        Scheduled<qwen3::Qwen3ForCausalLM<QWEN3_1_7B, Dense<QWEN3_1_7B>, 28, true>>,
        QWEN3_1_7B,
        28,
    >("Qwen3ForCausalLM", "1.7B", |source, _| {
        admit::<QWEN3_1_7B>(source, QWEN, Projections::Dense)
    }),
    causal::<Scheduled<qwen3::Qwen3ForCausalLM<QWEN3_4B, Dense<QWEN3_4B>, 36, true>>, QWEN3_4B, 36>(
        "Qwen3ForCausalLM",
        "4B",
        |source, _| admit::<QWEN3_4B>(source, QWEN, Projections::Dense),
    ),
    causal::<Scheduled<qwen3::Qwen3ForCausalLM<QWEN3_8B, Dense<QWEN3_8B>, 36, false>>, QWEN3_8B, 36>(
        "Qwen3ForCausalLM",
        "8B",
        |source, _| admit::<QWEN3_8B>(source, UNTIED, Projections::Dense),
    ),
    quantized::<Scheduled<qwen3::Qwen3ForCausalLM<QWEN3_8B, RowScaled, 36, false>>, QWEN3_8B, 36>(
        "Qwen3ForCausalLM",
        "8B",
        |source, _| admit::<QWEN3_8B>(source, UNTIED, Projections::Stored(Quantization::FP8_BLOCK)),
    ),
    quantized::<
        Sequential<qwen3::Qwen3ForCausalLM<QWEN3_0_6B, ChannelScaled<QWEN3_0_6B>, 28, true>>,
        QWEN3_0_6B,
        28,
    >("Qwen3ForCausalLM", "0.6B", |source, _| {
        admit::<QWEN3_0_6B>(source, QWEN, Projections::AtLoad)
    }),
    quantized::<
        Sequential<qwen3::Qwen3ForCausalLM<QWEN3_1_7B, ChannelScaled<QWEN3_1_7B>, 28, true>>,
        QWEN3_1_7B,
        28,
    >("Qwen3ForCausalLM", "1.7B", |source, _| {
        admit::<QWEN3_1_7B>(source, QWEN, Projections::AtLoad)
    }),
    quantized::<
        Sequential<qwen3::Qwen3ForCausalLM<QWEN3_4B, ChannelScaled<QWEN3_4B>, 36, true>>,
        QWEN3_4B,
        36,
    >("Qwen3ForCausalLM", "4B", |source, _| {
        admit::<QWEN3_4B>(source, QWEN, Projections::AtLoad)
    }),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_0_6B, Dense<QWEN3_0_6B>, 28>>, QWEN3_0_6B, 28>(
        "Qwen3Model",
        "0.6B",
        "",
        qwen3_base::<QWEN3_0_6B, true, false>,
    ),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_0_6B, Dense<QWEN3_0_6B>, 28>>, QWEN3_0_6B, 28>(
        "Qwen3Model",
        "0.6B",
        PREFIX,
        qwen3_base::<QWEN3_0_6B, true, true>,
    ),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_1_7B, Dense<QWEN3_1_7B>, 28>>, QWEN3_1_7B, 28>(
        "Qwen3Model",
        "1.7B",
        "",
        qwen3_base::<QWEN3_1_7B, true, false>,
    ),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_1_7B, Dense<QWEN3_1_7B>, 28>>, QWEN3_1_7B, 28>(
        "Qwen3Model",
        "1.7B",
        PREFIX,
        qwen3_base::<QWEN3_1_7B, true, true>,
    ),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_4B, Dense<QWEN3_4B>, 36>>, QWEN3_4B, 36>(
        "Qwen3Model",
        "4B",
        "",
        qwen3_base::<QWEN3_4B, true, false>,
    ),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_4B, Dense<QWEN3_4B>, 36>>, QWEN3_4B, 36>(
        "Qwen3Model",
        "4B",
        PREFIX,
        qwen3_base::<QWEN3_4B, true, true>,
    ),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_8B, Dense<QWEN3_8B>, 36>>, QWEN3_8B, 36>(
        "Qwen3Model",
        "8B",
        "",
        qwen3_base::<QWEN3_8B, false, false>,
    ),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_8B, Dense<QWEN3_8B>, 36>>, QWEN3_8B, 36>(
        "Qwen3Model",
        "8B",
        PREFIX,
        qwen3_base::<QWEN3_8B, false, true>,
    ),
    classifier::<
        Scheduled<qwen3::Qwen3ForSequenceClassification<QWEN3_0_6B, Dense<QWEN3_0_6B>, 28>>,
        QWEN3_0_6B,
        28,
    >("Qwen3ForSequenceClassification", "0.6B", |source, _| {
        admit::<QWEN3_0_6B>(source, QWEN, Projections::Dense)
    }),
    classifier::<
        Scheduled<qwen3::Qwen3ForSequenceClassification<QWEN3_1_7B, Dense<QWEN3_1_7B>, 28>>,
        QWEN3_1_7B,
        28,
    >("Qwen3ForSequenceClassification", "1.7B", |source, _| {
        admit::<QWEN3_1_7B>(source, QWEN, Projections::Dense)
    }),
    classifier::<
        Scheduled<qwen3::Qwen3ForSequenceClassification<QWEN3_4B, Dense<QWEN3_4B>, 36>>,
        QWEN3_4B,
        36,
    >("Qwen3ForSequenceClassification", "4B", |source, _| {
        admit::<QWEN3_4B>(source, QWEN, Projections::Dense)
    }),
    classifier::<
        Scheduled<qwen3::Qwen3ForSequenceClassification<QWEN3_8B, Dense<QWEN3_8B>, 36>>,
        QWEN3_8B,
        36,
    >("Qwen3ForSequenceClassification", "8B", |source, _| {
        admit::<QWEN3_8B>(source, UNTIED, Projections::Dense)
    }),
];

impl<Model, const C: decoder::Config> Kernels<C> for Scheduled<Model> {
    type Idle = ();
    type Adapting = Sequential<Model>;

    fn idle() {}

    fn adapting(&self) -> &Sequential<Model> {
        Sequential::of(&self.0)
    }
}

impl<Model, const C: decoder::Config> Kernels<C> for Sequential<Model> {
    type Idle = decoder::Adapted<'static, C, 0>;
    type Adapting = Self;

    fn idle() -> Self::Idle {
        decoder::unadapted()
    }

    fn adapting(&self) -> &Self {
        self
    }
}

/// A causal model `D` of dimensions `C` and `N` layers, whose dense projections run adapters.
const fn causal<D, const C: decoder::Config, const N: usize>(
    architecture: &'static str,
    size: &'static str,
    check: Check<Options>,
) -> Candidate<Options, Calls>
where
    D: Kernels<C, Adapting: DeviceSend>
        + Transfer<In<Dram> = D>
        + DeviceSend
        + Send
        + Sync
        + 'static,
    D::In<Storage>: Load,
    D::In<Delta>: Load,
    D::In<Host>: Send + Sync + 'static,
    [Idle<D, C>; N]: TryFrom<Vec<Idle<D, C>>> + DeviceSend,
    for<'i, 'a, 's, 'b> D:
        Module<Args<'i, 'a, 's, 'b, C, [Idle<D, C>; N], decoder::Tokens>, Output = ()>,
    decoder::Adapter<C, N, Dram>:
        Transfer<In<Dram> = decoder::Adapter<C, N, Dram>> + Send + Sync + 'static,
    <decoder::Adapter<C, N, Dram> as Transfer>::In<Storage>: Load,
    <decoder::Adapter<C, N, Dram> as Transfer>::In<Host>: Send + Sync + 'static,
    for<'t> [decoder::Layer<Held<'t, C>>; N]:
        TryFrom<Vec<decoder::Layer<Held<'t, C>>>> + DeviceSend,
    for<'i, 'a, 's, 'b, 't> D::Adapting: Module<
            Args<'i, 'a, 's, 'b, C, [decoder::Layer<Held<'t, C>>; N], decoder::Tokens>,
            Output = (),
        >,
{
    let calls =
        Calls::adapted::<D, C, i32, m![1], m![{ Symbol<decoder::Capacity> }], N>(Kind::Tokens);
    Candidate {
        architecture,
        size,
        chips: calls.chips,
        scope: "",
        check,
        calls,
    }
}

/// A causal model `D` of dimensions `C` and `N` layers, whose quantized projections run no adapter.
const fn quantized<D, const C: decoder::Config, const N: usize>(
    architecture: &'static str,
    size: &'static str,
    check: Check<Options>,
) -> Candidate<Options, Calls>
where
    D: Kernels<C> + Transfer<In<Dram> = D> + DeviceSend + Send + Sync + 'static,
    D::In<Storage>: Load,
    D::In<Delta>: Load,
    D::In<Host>: Send + Sync + 'static,
    [Idle<D, C>; N]: TryFrom<Vec<Idle<D, C>>> + DeviceSend,
    for<'i, 'a, 's, 'b> D:
        Module<Args<'i, 'a, 's, 'b, C, [Idle<D, C>; N], decoder::Tokens>, Output = ()>,
{
    let calls =
        Calls::plain::<D, C, i32, m![1], m![{ Symbol<decoder::Capacity> }], N>(Kind::Tokens);
    Candidate {
        architecture,
        size,
        chips: calls.chips,
        scope: "",
        check,
        calls,
    }
}

/// A causal model `D` that splits its calls over launches of its own, each run by `Kernel`.
const fn launched<D: Launches<Kernel> + 'static, Kernel>(
    architecture: &'static str,
    size: &'static str,
    check: Check<Options>,
) -> Candidate<Options, Calls>
where
    Kernel: Transfer<In<Dram> = Kernel> + Send + Sync + 'static,
    Kernel::In<Storage>: Load,
    Kernel::In<Delta>: Load,
    Kernel::In<Host>: Send + Sync + 'static,
{
    let calls = Calls::launches::<D, Kernel>();
    Candidate {
        architecture,
        size,
        chips: calls.chips,
        scope: "",
        check,
        calls,
    }
}

/// A base model `D` of dimensions `C` and `N` layers that a checkpoint stores under `scope`; its
/// dense projections run adapters.
const fn base<D, const C: decoder::Config, const N: usize>(
    architecture: &'static str,
    size: &'static str,
    scope: &'static str,
    check: Check<Options>,
) -> Candidate<Options, Calls>
where
    D: Kernels<C, Adapting: DeviceSend>
        + Transfer<In<Dram> = D>
        + DeviceSend
        + Send
        + Sync
        + 'static,
    D::In<Storage>: Load,
    D::In<Delta>: Load,
    D::In<Host>: Send + Sync + 'static,
    [Idle<D, C>; N]: TryFrom<Vec<Idle<D, C>>> + DeviceSend,
    for<'i, 'a, 's, 'b> D:
        Module<Args<'i, 'a, 's, 'b, C, [Idle<D, C>; N], decoder::Values<C>>, Output = ()>,
    decoder::Adapter<C, N, Dram>:
        Transfer<In<Dram> = decoder::Adapter<C, N, Dram>> + Send + Sync + 'static,
    <decoder::Adapter<C, N, Dram> as Transfer>::In<Storage>: Load,
    <decoder::Adapter<C, N, Dram> as Transfer>::In<Host>: Send + Sync + 'static,
    for<'t> [decoder::Layer<Held<'t, C>>; N]:
        TryFrom<Vec<decoder::Layer<Held<'t, C>>>> + DeviceSend,
    for<'i, 'a, 's, 'b, 't> D::Adapting: Module<
            Args<'i, 'a, 's, 'b, C, [decoder::Layer<Held<'t, C>>; N], decoder::Values<C>>,
            Output = (),
        >,
{
    let calls = Calls::adapted::<
        D,
        C,
        bf16,
        m![{ Symbol<decoder::Hidden<C>> }],
        m![{ Symbol<decoder::Capacity> }, { Symbol<decoder::Hidden<C>> }],
        N,
    >(Kind::Hidden);
    Candidate {
        architecture,
        size,
        chips: calls.chips,
        scope,
        check,
        calls,
    }
}

/// A sequence classifier `D` of dimensions `C` and `N` layers; it runs no adapter.
const fn classifier<D, const C: decoder::Config, const N: usize>(
    architecture: &'static str,
    size: &'static str,
    check: Check<Options>,
) -> Candidate<Options, Calls>
where
    D: Kernels<C> + Transfer<In<Dram> = D> + DeviceSend + Send + Sync + 'static,
    D::In<Storage>: Load,
    D::In<Delta>: Load,
    D::In<Host>: Send + Sync + 'static,
    [Idle<D, C>; N]: TryFrom<Vec<Idle<D, C>>> + DeviceSend,
    for<'i, 'a, 's, 'b> D:
        Module<Args<'i, 'a, 's, 'b, C, [Idle<D, C>; N], decoder::Scores>, Output = ()>,
{
    let calls = Calls::plain::<
        D,
        C,
        f32,
        m![{ Symbol<Columns> }],
        m![{ Symbol<decoder::Capacity> }, { Symbol<Columns> }],
        N,
    >(Kind::Scores);
    Candidate {
        architecture,
        size,
        chips: calls.chips,
        scope: "",
        check,
        calls,
    }
}

fn admit<const C: decoder::Config>(
    source: View<'_>,
    config: Config,
    projections: Projections,
) -> Result<(), Error> {
    config
        .check::<C>(source.config())
        .map_err(|refusal| refusal.at(source.config_name()))?;
    projections.admits(source)
}

fn qwen3_base<const C: decoder::Config, const TIED: bool, const NESTED: bool>(
    source: View<'_>,
    _: &Options,
) -> Result<(), Error> {
    admit::<C>(source, Config { tied: TIED, ..QWEN }, Projections::Dense)?;
    let invalid = |name: &str, reason: String| Error::InvalidData {
        name: name.into(),
        reason,
    };
    let (root, nested) = ("embed_tokens.weight", "model.embed_tokens.weight");
    match (source.contains(root), source.contains(nested)) {
        (true, true) => Err(invalid(
            root,
            format!("the checkpoint holds a base model at its root and under {PREFIX}"),
        )),
        (false, true) if !NESTED => Err(invalid(
            nested,
            format!("the checkpoint holds the base model under {PREFIX}"),
        )),
        (_, false) if NESTED => Err(invalid(
            nested,
            format!("the checkpoint holds no base model under {PREFIX}"),
        )),
        _ => Ok(()),
    }
}

fn dense<const C: decoder::Config>(source: View<'_>, _: &Options) -> Result<(), Error> {
    let config = Config {
        rotary: Spectrum::Unscaled,
        ..LLAMA
    };
    admit::<C>(source, config, Projections::Dense)
}

fn llama_nvfp4(source: View<'_>, _: &Options) -> Result<(), Error> {
    let stored = Quantization::nvfp4(Activations::Bf16, ScalePoint::Late);
    admit::<{ llama::CONFIG }>(source, LLAMA, Projections::Stored(stored))
}

const MISTRAL: Config = Config {
    epsilon: mistral::NORM_EPSILON,
    ..LLAMA
};

fn mistral_nemo(source: View<'_>, _: &Options) -> Result<(), Error> {
    let config = Config {
        rotary: Spectrum::Unscaled,
        ..MISTRAL
    };
    let stored = Projections::Stored(Quantization::Fp8Tensor);
    admit::<{ mistral::CONFIG }>(source, config, stored)?;
    // The host computes the rotation of each row by the compiled base.
    Rotary::read(source.config())
        .and_then(|found| {
            let compiled = f64::from(mistral::nemo::THETA);
            fixed("rope_theta", found.theta(), compiled)
        })
        .map_err(|refusal| refusal.at(source.config_name()))
}

/// Ministral 3's language model beside an image encoder, which the load leaves unread.
fn ministral(source: View<'_>, _: &Options) -> Result<(), Error> {
    language(source.config())
        .and_then(|text| MISTRAL.check::<{ mistral3::CONFIG }>(&text))
        .map_err(|refusal| refusal.at(source.config_name()))?;
    Projections::Dense.admits(source)
}

fn gemma4(source: View<'_>, _: &Options) -> Result<(), Error> {
    config::windowed::gemma4(source)
}

fn muse(source: View<'_>, _: &Options) -> Result<(), Error> {
    config::windowed::muse_glimmer(source)
}

#[cfg(test)]
mod tests {
    use super::super::select;
    use super::*;
    use crate::checkpoint::Checkpoint;
    use crate::{Dtype, Tensor, host};
    use serde_json::{Value, json};

    /// Every decoder of an architecture returns the rows that architecture names, on one chip but
    /// for Mistral-NeMo.
    #[test]
    fn serves_the_kind_of_its_architecture() {
        for listed in DECODERS {
            let expected = match listed.architecture {
                "Qwen3Model" => Kind::Hidden,
                "Qwen3ForSequenceClassification" => Kind::Scores,
                _ => Kind::Tokens,
            };
            let chips = if listed.size == "Mistral-Nemo-12B" {
                2
            } else {
                1
            };
            assert_eq!(
                (listed.calls.kind, listed.chips),
                (expected, chips),
                "{} {}",
                listed.architecture,
                listed.size
            );
        }
    }

    /// A base model is read at the root of a checkpoint of its own layout and under `model` of a
    /// causal one; a checkpoint holding both, or a config its size does not serve, is refused.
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
        let holding = |config: Value, names: &[&str]| {
            let stored =
                Tensor::<host::Storage>::from_bytes(vec![0; 2], vec![1], Dtype::Bf16).unwrap();
            let tensors = names.iter().map(|&name| (name.to_owned(), stored.clone()));
            Checkpoint {
                configs: [("config.json".into(), config)].into(),
                tensors: tensors.collect(),
            }
        };
        let options = Options::new().architecture("Qwen3Model");
        let scope = |names: &[&str]| {
            let source = holding(published(), names);
            select(DECODERS, source.view(), &options).map(|listed| listed.scope)
        };
        let check = |config, names: &[&str]| {
            qwen3_base::<QWEN3_0_6B, true, false>(holding(config, names).view(), &options)
        };
        let root = "embed_tokens.weight";
        let nested = "model.embed_tokens.weight";
        assert_eq!(scope(&[]).unwrap(), "");
        assert_eq!(scope(&[root]).unwrap(), "");
        assert_eq!(scope(&[nested]).unwrap(), "model");
        assert!(scope(&[root, nested]).is_err());
        let both = "the checkpoint holds a base model at its root and under model";
        let mut windowed = published();
        windowed["use_sliding_window"] = json!(true);
        let mut wide = published();
        wide["hidden_size"] = json!(1000);
        for (refused, expected) in [
            (
                check(published(), &[root, nested]),
                format!("invalid {root}: {both}"),
            ),
            (
                check(windowed, &[]),
                "unsupported config.json: use_sliding_window: found true, compiled false".into(),
            ),
            (
                check(wide, &[]),
                "unsupported config.json: hidden_size: found 1000, compiled 1024".into(),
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

    /// The pinned ModelOpt checkpoint opens NVFP4 Llama 3.1 8B, batch invariant or not.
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
        for options in [Options::new(), Options::new().batch_invariant()] {
            let listed = select(DECODERS, source.view(), &options).unwrap();
            assert!(std::ptr::eq(listed, &DECODERS[0]));
        }
    }
}
