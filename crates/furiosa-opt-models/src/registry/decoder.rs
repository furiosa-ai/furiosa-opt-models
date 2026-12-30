//! The decoders, one per size and stored form of its projections, the checkpoints each serves and
//! the kernel that launches it.
//!
//! - A decoder runs as [`Scheduled`] where its model has a schedule for its form and size, and as
//!   [`Sequential`], the walk of its tree, everywhere else. This module alone chooses.
//! - No schedule adds adapters, so a call that runs some walks the tree over the same weights.

use super::{Candidate, Check, PREFIX};
use crate::Error;
use crate::checkpoint::config::common::projections::Projections;
use crate::checkpoint::config::decoder as config;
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

/// The NVFP4 form of Llama's published checkpoint.
const LLAMA_NVFP4: Quantization = Quantization::nvfp4(Activations::Bf16, ScalePoint::Late);

pub(crate) static DECODERS: &[Candidate<Options, Calls>] = &[
    plain::<
        Scheduled<llama::LlamaForCausalLM<{ llama::CONFIG }, llama::BlockScaled, { llama::DEPTH }>>,
        { llama::CONFIG },
        { llama::DEPTH },
    >("LlamaForCausalLM", "8B", |source, _| {
        config::llama::check(source, Projections::Stored(LLAMA_NVFP4))
    }),
    plain::<
        Scheduled<
            llama::LlamaForCausalLM<{ llama::CONFIG }, llama::ChannelScaled, { llama::DEPTH }>,
        >,
        { llama::CONFIG },
        { llama::DEPTH },
    >("LlamaForCausalLM", "8B", |source, _| {
        config::llama::check(source, Projections::Stored(Quantization::Fp8Channel))
    }),
    adapted::<
        Scheduled<
            llama::LlamaForCausalLM<
                { llama::CONFIG },
                llama::Dense<{ llama::CONFIG }>,
                { llama::DEPTH },
            >,
        >,
        { llama::CONFIG },
        { llama::DEPTH },
    >("LlamaForCausalLM", "8B", |source, _| {
        config::llama::check(source, Projections::Dense)
    }),
    adapted::<
        Scheduled<
            mistral::paged::MistralForCausalLM<
                { mistral::paged::CONFIG },
                llama::Dense<{ mistral::paged::CONFIG }>,
                32,
            >,
        >,
        { mistral::paged::CONFIG },
        32,
    >("MistralForCausalLM", "Mistral-7B", |source, _| {
        config::mistral::check(source)
    }),
    launched::<mistral::nemo::ForCausalLM, Scheduled<mistral::nemo::ForCausalLM>>(
        "MistralForCausalLM",
        "Mistral-Nemo-12B",
        |source, _| config::mistral_nemo::check(source),
    ),
    Candidate {
        scope: "language_model",
        ..adapted::<
            Scheduled<mistral3::Mistral3ForCausalLM>,
            { mistral3::CONFIG },
            { mistral3::DEPTH },
        >("Mistral3ForConditionalGeneration", "14B", |source, _| {
            config::mistral3::check(source)
        })
    },
    launched::<Gemma4ForCausalLM, Scheduled<Gemma4ForCausalLM>>(
        "Gemma4ForConditionalGeneration",
        "31B",
        |source, _| config::gemma4::check(source),
    ),
    launched::<Gemma4ForCausalLM, Scheduled<Gemma4ForCausalLM>>(
        "Gemma4ForCausalLM",
        "31B",
        |source, _| config::gemma4::check(source),
    ),
    launched::<muse_glimmer::ForCausalLM, Scheduled<muse_glimmer::ForCausalLM>>(
        "MuseGlimmerForConditionalGeneration",
        "30B",
        |source, _| config::muse_glimmer::check(source),
    ),
    launched::<muse_glimmer::ForCausalLM, Scheduled<muse_glimmer::ForCausalLM>>(
        "MuseGlimmerForCausalLM",
        "30B",
        |source, _| config::muse_glimmer::check(source),
    ),
    adapted::<
        Scheduled<qwen3::Qwen3ForCausalLM<QWEN3_0_6B, Dense<QWEN3_0_6B>, 28, true>>,
        QWEN3_0_6B,
        28,
    >("Qwen3ForCausalLM", "0.6B", |source, _| {
        config::qwen3::check::<QWEN3_0_6B>(source, Projections::Dense)
    }),
    adapted::<
        Scheduled<qwen3::Qwen3ForCausalLM<QWEN3_1_7B, Dense<QWEN3_1_7B>, 28, true>>,
        QWEN3_1_7B,
        28,
    >("Qwen3ForCausalLM", "1.7B", |source, _| {
        config::qwen3::check::<QWEN3_1_7B>(source, Projections::Dense)
    }),
    adapted::<Scheduled<qwen3::Qwen3ForCausalLM<QWEN3_4B, Dense<QWEN3_4B>, 36, true>>, QWEN3_4B, 36>(
        "Qwen3ForCausalLM",
        "4B",
        |source, _| config::qwen3::check::<QWEN3_4B>(source, Projections::Dense),
    ),
    adapted::<Scheduled<qwen3::Qwen3ForCausalLM<QWEN3_8B, Dense<QWEN3_8B>, 36, false>>, QWEN3_8B, 36>(
        "Qwen3ForCausalLM",
        "8B",
        |source, _| config::qwen3::check::<QWEN3_8B>(source, Projections::Dense),
    ),
    plain::<Scheduled<qwen3::Qwen3ForCausalLM<QWEN3_8B, RowScaled, 36, false>>, QWEN3_8B, 36>(
        "Qwen3ForCausalLM",
        "8B",
        |source, _| {
            config::qwen3::check::<QWEN3_8B>(source, Projections::Stored(Quantization::FP8_BLOCK))
        },
    ),
    plain::<
        Scheduled<qwen3::Qwen3ForCausalLM<QWEN3_0_6B, ChannelScaled<QWEN3_0_6B>, 28, true>>,
        QWEN3_0_6B,
        28,
    >("Qwen3ForCausalLM", "0.6B", |source, _| {
        config::qwen3::check::<QWEN3_0_6B>(source, Projections::AtLoad)
    }),
    plain::<
        Scheduled<qwen3::Qwen3ForCausalLM<QWEN3_1_7B, ChannelScaled<QWEN3_1_7B>, 28, true>>,
        QWEN3_1_7B,
        28,
    >("Qwen3ForCausalLM", "1.7B", |source, _| {
        config::qwen3::check::<QWEN3_1_7B>(source, Projections::AtLoad)
    }),
    plain::<
        Scheduled<qwen3::Qwen3ForCausalLM<QWEN3_4B, ChannelScaled<QWEN3_4B>, 36, true>>,
        QWEN3_4B,
        36,
    >("Qwen3ForCausalLM", "4B", |source, _| {
        config::qwen3::check::<QWEN3_4B>(source, Projections::AtLoad)
    }),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_0_6B, Dense<QWEN3_0_6B>, 28>>, QWEN3_0_6B, 28>(
        "Qwen3Model",
        "0.6B",
        "",
        |source, _| qwen3_base::<QWEN3_0_6B>(source, ""),
    ),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_0_6B, Dense<QWEN3_0_6B>, 28>>, QWEN3_0_6B, 28>(
        "Qwen3Model",
        "0.6B",
        PREFIX,
        |source, _| qwen3_base::<QWEN3_0_6B>(source, PREFIX),
    ),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_1_7B, Dense<QWEN3_1_7B>, 28>>, QWEN3_1_7B, 28>(
        "Qwen3Model",
        "1.7B",
        "",
        |source, _| qwen3_base::<QWEN3_1_7B>(source, ""),
    ),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_1_7B, Dense<QWEN3_1_7B>, 28>>, QWEN3_1_7B, 28>(
        "Qwen3Model",
        "1.7B",
        PREFIX,
        |source, _| qwen3_base::<QWEN3_1_7B>(source, PREFIX),
    ),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_4B, Dense<QWEN3_4B>, 36>>, QWEN3_4B, 36>(
        "Qwen3Model",
        "4B",
        "",
        |source, _| qwen3_base::<QWEN3_4B>(source, ""),
    ),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_4B, Dense<QWEN3_4B>, 36>>, QWEN3_4B, 36>(
        "Qwen3Model",
        "4B",
        PREFIX,
        |source, _| qwen3_base::<QWEN3_4B>(source, PREFIX),
    ),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_8B, Dense<QWEN3_8B>, 36>>, QWEN3_8B, 36>(
        "Qwen3Model",
        "8B",
        "",
        |source, _| qwen3_base::<QWEN3_8B>(source, ""),
    ),
    base::<Scheduled<qwen3::Qwen3Model<QWEN3_8B, Dense<QWEN3_8B>, 36>>, QWEN3_8B, 36>(
        "Qwen3Model",
        "8B",
        PREFIX,
        |source, _| qwen3_base::<QWEN3_8B>(source, PREFIX),
    ),
    classifier::<
        Scheduled<qwen3::Qwen3ForSequenceClassification<QWEN3_0_6B, Dense<QWEN3_0_6B>, 28>>,
        QWEN3_0_6B,
        28,
    >("Qwen3ForSequenceClassification", "0.6B", |source, _| {
        config::qwen3::check::<QWEN3_0_6B>(source, Projections::Dense)
    }),
    classifier::<
        Scheduled<qwen3::Qwen3ForSequenceClassification<QWEN3_1_7B, Dense<QWEN3_1_7B>, 28>>,
        QWEN3_1_7B,
        28,
    >("Qwen3ForSequenceClassification", "1.7B", |source, _| {
        config::qwen3::check::<QWEN3_1_7B>(source, Projections::Dense)
    }),
    classifier::<
        Scheduled<qwen3::Qwen3ForSequenceClassification<QWEN3_4B, Dense<QWEN3_4B>, 36>>,
        QWEN3_4B,
        36,
    >("Qwen3ForSequenceClassification", "4B", |source, _| {
        config::qwen3::check::<QWEN3_4B>(source, Projections::Dense)
    }),
    classifier::<
        Scheduled<qwen3::Qwen3ForSequenceClassification<QWEN3_8B, Dense<QWEN3_8B>, 36>>,
        QWEN3_8B,
        36,
    >("Qwen3ForSequenceClassification", "8B", |source, _| {
        config::qwen3::check::<QWEN3_8B>(source, Projections::Dense)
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
const fn adapted<D, const C: decoder::Config, const N: usize>(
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
const fn plain<D, const C: decoder::Config, const N: usize>(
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

/// Refuses `source` unless it holds a base model of dimensions `C` under `scope` and none elsewhere.
fn qwen3_base<const C: decoder::Config>(source: View<'_>, scope: &str) -> Result<(), Error> {
    config::qwen3::check::<C>(source, Projections::Dense)?;
    let invalid = |name: &str, reason: String| Error::InvalidData {
        name: name.into(),
        reason,
    };
    let (root, nested) = ("embed_tokens.weight", "model.embed_tokens.weight");
    match (source.contains(root), source.contains(nested), scope) {
        (true, true, _) => Err(invalid(
            root,
            format!("the checkpoint holds a base model at its root and under {PREFIX}"),
        )),
        (false, true, "") => Err(invalid(
            nested,
            format!("the checkpoint holds the base model under {PREFIX}"),
        )),
        (_, false, PREFIX) => Err(invalid(
            nested,
            format!("the checkpoint holds no base model under {PREFIX}"),
        )),
        _ => Ok(()),
    }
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
        let check =
            |config, names: &[&str]| qwen3_base::<QWEN3_0_6B>(holding(config, names).view(), "");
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

    /// The configs of the decoders of two attention groups, without their quantization.
    fn grouped() -> [(&'static str, Value, Value); 2] {
        let layers = |count: usize, period: usize| -> Vec<&str> {
            (1..=count)
                .map(|layer| match layer % period {
                    0 => "full_attention",
                    _ => "sliding_attention",
                })
                .collect()
        };
        let muse = {
            use muse_glimmer::*;
            let bases: Vec<_> = (1..=SLIDING + FULL)
                .map(|layer| {
                    if layer % PERIOD == 0 {
                        0.0
                    } else {
                        f64::from(THETA)
                    }
                })
                .collect();
            json!({
                "hidden_size": Hidden::SIZE, "intermediate_size": Intermediate::SIZE,
                "num_hidden_layers": SLIDING + FULL, "num_attention_heads": Queries::SIZE,
                "num_key_value_heads": KvHeads::SIZE, "head_dim": Head::SIZE,
                "vocab_size": Vocabulary::SIZE, "rms_norm_eps": 1e-5, "hidden_activation": "silu",
                "attention_bias": false, "tie_word_embeddings": false,
                "layer_types": layers(SLIDING + FULL, PERIOD), "sliding_window": WINDOW,
                "max_position_embeddings": 131072, "layer_rope_theta": bases,
                "rope_parameters": {"rope_type": "default", "rope_theta": THETA},
            })
        };
        let gemma = {
            use furiosa_opt_kernels::models::decoder::gemma4::*;
            json!({
                "hidden_size": Hidden::SIZE, "intermediate_size": Intermediate::SIZE,
                "num_hidden_layers": SLIDING + FULL, "num_attention_heads": Queries::SIZE,
                "num_key_value_heads": sliding::Heads::SIZE, "head_dim": sliding::Head::SIZE,
                "vocab_size": Vocabulary::SIZE, "rms_norm_eps": 1e-6,
                "hidden_activation": "gelu_pytorch_tanh", "attention_bias": false,
                "tie_word_embeddings": true, "layer_types": layers(SLIDING + FULL, PERIOD),
                "sliding_window": WINDOW, "max_position_embeddings": 262144,
                "num_global_key_value_heads": full::Heads::SIZE,
                "global_head_dim": full::Head::SIZE, "attention_k_eq_v": true,
                "rope_parameters": {
                    "sliding_attention": {"rope_type": "default", "rope_theta": THETA[0]},
                    "full_attention": {
                        "rope_type": "proportional", "rope_theta": THETA[1],
                        "partial_rotary_factor":
                            full::Rotated::SIZE as f64 / full::Head::SIZE as f64,
                    },
                },
            })
        };
        let fp8 = json!({
            "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128],
            "modules_to_not_convert": ["lm_head", "re:.*embed_tokens.*", "re:.*vision.*"],
        });
        let values = json!({"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16});
        let mut ignored: Vec<_> = (0..60)
            .map(|layer| format!("model.language_model.layers.{layer}.self_attn*"))
            .collect();
        ignored.extend(["model.vision_tower*", "lm_head", "model.embed_vision*"].map(String::from));
        let nvfp4 = json!({
            "quant_method": "modelopt", "quant_algo": "NVFP4", "ignore": ignored,
            "config_groups": {"group_0": {
                "targets": ["Linear"], "weights": values, "input_activations": values,
            }},
            "kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"},
        });
        [
            ("MuseGlimmerForCausalLM", muse, fp8),
            ("Gemma4ForCausalLM", gemma, nvfp4),
        ]
    }

    /// A decoder of two attention groups serves the one form its checkpoint stores: it refuses
    /// another declaration, none, a load that quantizes, and other modules left out, each by name.
    #[test]
    fn admits_grouped_decoders_as_their_checkpoints_store_them() {
        for (architecture, config, declared) in grouped() {
            let select = |config: &Value, asked: Option<Quantization>| {
                let source = Checkpoint {
                    configs: [("config.json".into(), config.clone())].into(),
                    ..Default::default()
                };
                let options = Options::new().architecture(architecture);
                crate::checkpoint::read_quantized(source.view(), asked, |source| {
                    super::super::select(DECODERS, source, &options).map(|listed| listed.size)
                })
            };
            let with = |declared: &Value| {
                let mut config = config.clone();
                config["quantization_config"] = declared.clone();
                config
            };
            select(&with(&declared), None).unwrap();
            let named = |found: Result<_, Error>, field: &str| match found {
                Err(Error::Unsupported { name, .. }) => assert_eq!(name, field, "{architecture}"),
                other => panic!("{architecture} {field}: {other:?}"),
            };
            const DECLARED: &str = "config.json:quantization_config";
            named(select(&config, None), DECLARED);
            named(
                select(&config, Some(Quantization::Fp8Tensor)),
                "quantization",
            );
            let mut unscaled = declared.clone();
            unscaled.as_object_mut().unwrap().remove("kv_cache_scheme");
            if unscaled != declared {
                named(select(&with(&unscaled), None), DECLARED);
            }
            for key in ["ignore", "modules_to_not_convert"] {
                let mut fewer = declared.clone();
                if let Some(names) = fewer.get_mut(key) {
                    names.as_array_mut().unwrap().pop();
                    named(select(&with(&fewer), None), DECLARED);
                }
            }
            let channel = json!({
                "quant_method": "fp8", "activation_scheme": "static",
                "modules_to_not_convert": ["lm_head"],
            });
            named(select(&with(&channel), None), DECLARED);
            let mut wide = with(&declared);
            wide["hidden_size"] = json!(1);
            named(select(&wide, None), "config.json");
        }
    }
}
