//! The decoders, one per size and stored form of its projections, and the checkpoints each serves.

use super::{Candidate, Check, PREFIX};
use crate::Error;
use crate::checkpoint::config::decoder::{Config, Projections, Spectrum, Window};
use crate::checkpoint::config::quantization::Scheme;
use crate::checkpoint::{Delta, Host, Load, Storage, Transfer, View};
use crate::models::decoder::{Args, Calls, Held, Kind, Options};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::{
    self, BlockScaled, ChannelScaled, Chunks, Columns, Dense, Shape, Windows, llama, mistral, qwen3,
};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;

type Qwen3_0_6B = qwen3::Dimensions<1024, 3072, 16, 2, 2048, Windows<256>>;
type Qwen3_1_7B = qwen3::Dimensions<2048, 6144, 16, 2, 2048, Windows<256>>;
type Qwen3_4B = qwen3::Dimensions<2560, 9728, 32, 4, 4096, Windows<256>>;
// The shared context needs more windows than the call's 192 tiles can hold.
type Qwen3_8B = qwen3::Dimensions<4096, 12288, 32, 4, 4096, Chunks>;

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
        llama::tiled::ForCausalLM<llama::tiled::Adaptive>,
        llama::Dimensions,
        { llama::DEPTH },
    >("LlamaForCausalLM", "8B", llama_nvfp4::<false>),
    quantized::<
        llama::tiled::ForCausalLM<llama::tiled::Invariant>,
        llama::Dimensions,
        { llama::DEPTH },
    >("LlamaForCausalLM", "8B", llama_nvfp4::<true>),
    quantized::<llama::TokenScaledForCausalLM, llama::Dimensions, { llama::DEPTH }>(
        "LlamaForCausalLM",
        "8B",
        |source, _| {
            admit::<llama::Dimensions, { llama::DEPTH }>(
                source,
                LLAMA,
                Projections::Stored(Scheme::ChannelToken),
            )
        },
    ),
    causal::<
        llama::LlamaForCausalLM<llama::Dimensions, Dense<llama::Dimensions>, { llama::DEPTH }>,
        llama::Dimensions,
        { llama::DEPTH },
    >(
        "LlamaForCausalLM",
        "8B",
        dense::<llama::Dimensions, { llama::DEPTH }>,
    ),
    causal::<
        mistral::paged::MistralForCausalLM<
            mistral::paged::Dimensions,
            Dense<mistral::paged::Dimensions>,
            32,
        >,
        mistral::paged::Dimensions,
        32,
    >(
        "MistralForCausalLM",
        "Mistral-7B",
        dense::<mistral::paged::Dimensions, 32>,
    ),
    causal::<qwen3::Qwen3ForCausalLM<Qwen3_0_6B, Dense<Qwen3_0_6B>, 28, true>, Qwen3_0_6B, 28>(
        "Qwen3ForCausalLM",
        "0.6B",
        |source, _| admit::<Qwen3_0_6B, 28>(source, QWEN, Projections::Dense),
    ),
    causal::<qwen3::Qwen3ForCausalLM<Qwen3_1_7B, Dense<Qwen3_1_7B>, 28, true>, Qwen3_1_7B, 28>(
        "Qwen3ForCausalLM",
        "1.7B",
        |source, _| admit::<Qwen3_1_7B, 28>(source, QWEN, Projections::Dense),
    ),
    causal::<qwen3::Qwen3ForCausalLM<Qwen3_4B, Dense<Qwen3_4B>, 36, true>, Qwen3_4B, 36>(
        "Qwen3ForCausalLM",
        "4B",
        |source, _| admit::<Qwen3_4B, 36>(source, QWEN, Projections::Dense),
    ),
    causal::<qwen3::Qwen3ForCausalLM<Qwen3_8B, Dense<Qwen3_8B>, 36, false>, Qwen3_8B, 36>(
        "Qwen3ForCausalLM",
        "8B",
        |source, _| admit::<Qwen3_8B, 36>(source, UNTIED, Projections::Dense),
    ),
    quantized::<qwen3::Qwen3ForCausalLM<Qwen3_8B, BlockScaled<Qwen3_8B>, 36, false>, Qwen3_8B, 36>(
        "Qwen3ForCausalLM",
        "8B",
        |source, _| admit::<Qwen3_8B, 36>(source, UNTIED, Projections::Stored(Scheme::Block)),
    ),
    quantized::<
        qwen3::Qwen3ForCausalLM<Qwen3_0_6B, ChannelScaled<Qwen3_0_6B>, 28, true>,
        Qwen3_0_6B,
        28,
    >("Qwen3ForCausalLM", "0.6B", |source, _| {
        admit::<Qwen3_0_6B, 28>(source, QWEN, Projections::AtLoad)
    }),
    quantized::<
        qwen3::Qwen3ForCausalLM<Qwen3_1_7B, ChannelScaled<Qwen3_1_7B>, 28, true>,
        Qwen3_1_7B,
        28,
    >("Qwen3ForCausalLM", "1.7B", |source, _| {
        admit::<Qwen3_1_7B, 28>(source, QWEN, Projections::AtLoad)
    }),
    quantized::<qwen3::Qwen3ForCausalLM<Qwen3_4B, ChannelScaled<Qwen3_4B>, 36, true>, Qwen3_4B, 36>(
        "Qwen3ForCausalLM",
        "4B",
        |source, _| admit::<Qwen3_4B, 36>(source, QWEN, Projections::AtLoad),
    ),
    base::<qwen3::Qwen3Model<Qwen3_0_6B, Dense<Qwen3_0_6B>, 28>, Qwen3_0_6B, 28>(
        "Qwen3Model",
        "0.6B",
        "",
        qwen3_base::<Qwen3_0_6B, 28, true, false>,
    ),
    base::<qwen3::Qwen3Model<Qwen3_0_6B, Dense<Qwen3_0_6B>, 28>, Qwen3_0_6B, 28>(
        "Qwen3Model",
        "0.6B",
        PREFIX,
        qwen3_base::<Qwen3_0_6B, 28, true, true>,
    ),
    base::<qwen3::Qwen3Model<Qwen3_1_7B, Dense<Qwen3_1_7B>, 28>, Qwen3_1_7B, 28>(
        "Qwen3Model",
        "1.7B",
        "",
        qwen3_base::<Qwen3_1_7B, 28, true, false>,
    ),
    base::<qwen3::Qwen3Model<Qwen3_1_7B, Dense<Qwen3_1_7B>, 28>, Qwen3_1_7B, 28>(
        "Qwen3Model",
        "1.7B",
        PREFIX,
        qwen3_base::<Qwen3_1_7B, 28, true, true>,
    ),
    base::<qwen3::Qwen3Model<Qwen3_4B, Dense<Qwen3_4B>, 36>, Qwen3_4B, 36>(
        "Qwen3Model",
        "4B",
        "",
        qwen3_base::<Qwen3_4B, 36, true, false>,
    ),
    base::<qwen3::Qwen3Model<Qwen3_4B, Dense<Qwen3_4B>, 36>, Qwen3_4B, 36>(
        "Qwen3Model",
        "4B",
        PREFIX,
        qwen3_base::<Qwen3_4B, 36, true, true>,
    ),
    base::<qwen3::Qwen3Model<Qwen3_8B, Dense<Qwen3_8B>, 36>, Qwen3_8B, 36>(
        "Qwen3Model",
        "8B",
        "",
        qwen3_base::<Qwen3_8B, 36, false, false>,
    ),
    base::<qwen3::Qwen3Model<Qwen3_8B, Dense<Qwen3_8B>, 36>, Qwen3_8B, 36>(
        "Qwen3Model",
        "8B",
        PREFIX,
        qwen3_base::<Qwen3_8B, 36, false, true>,
    ),
    classifier::<
        qwen3::Qwen3ForSequenceClassification<Qwen3_0_6B, Dense<Qwen3_0_6B>, 28>,
        Qwen3_0_6B,
        28,
    >("Qwen3ForSequenceClassification", "0.6B", |source, _| {
        admit::<Qwen3_0_6B, 28>(source, QWEN, Projections::Dense)
    }),
    classifier::<
        qwen3::Qwen3ForSequenceClassification<Qwen3_1_7B, Dense<Qwen3_1_7B>, 28>,
        Qwen3_1_7B,
        28,
    >("Qwen3ForSequenceClassification", "1.7B", |source, _| {
        admit::<Qwen3_1_7B, 28>(source, QWEN, Projections::Dense)
    }),
    classifier::<qwen3::Qwen3ForSequenceClassification<Qwen3_4B, Dense<Qwen3_4B>, 36>, Qwen3_4B, 36>(
        "Qwen3ForSequenceClassification",
        "4B",
        |source, _| admit::<Qwen3_4B, 36>(source, QWEN, Projections::Dense),
    ),
    classifier::<qwen3::Qwen3ForSequenceClassification<Qwen3_8B, Dense<Qwen3_8B>, 36>, Qwen3_8B, 36>(
        "Qwen3ForSequenceClassification",
        "8B",
        |source, _| admit::<Qwen3_8B, 36>(source, UNTIED, Projections::Dense),
    ),
];

/// A causal model `D` of `N` layers over axes `S`, whose dense projections run adapters.
const fn causal<D, S, const N: usize>(
    architecture: &'static str,
    size: &'static str,
    check: Check<Options>,
) -> Candidate<Options, Calls>
where
    S: Shape,
    D: Transfer<In<Dram> = D> + DeviceSend + Send + Sync + 'static,
    D::In<Storage>: Load,
    D::In<Delta>: Load,
    D::In<Host>: Send + Sync + 'static,
    [decoder::Layer; N]: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'i, 'a, 's, 'b> D:
        Module<Args<'i, 'a, 's, 'b, S, [decoder::Layer; N], decoder::Tokens>, Output = ()>,
    decoder::Adapter<S, N, Dram>:
        Transfer<In<Dram> = decoder::Adapter<S, N, Dram>> + Send + Sync + 'static,
    <decoder::Adapter<S, N, Dram> as Transfer>::In<Storage>: Load,
    <decoder::Adapter<S, N, Dram> as Transfer>::In<Host>: Send + Sync + 'static,
    for<'t> [decoder::Layer<Held<'t, S>>; N]:
        TryFrom<Vec<decoder::Layer<Held<'t, S>>>> + DeviceSend,
    for<'i, 'a, 's, 'b, 't> D: Module<
            Args<'i, 'a, 's, 'b, S, [decoder::Layer<Held<'t, S>>; N], decoder::Tokens>,
            Output = (),
        >,
{
    let calls =
        Calls::adapted::<D, S, i32, m![1], m![{ Symbol<decoder::Capacity> }], N>(Kind::Tokens);
    Candidate {
        architecture,
        size,
        chips: calls.chips,
        scope: "",
        check,
        calls,
    }
}

/// A causal model `D` of `N` layers over axes `S`, whose quantized projections run no adapter.
const fn quantized<D, S, const N: usize>(
    architecture: &'static str,
    size: &'static str,
    check: Check<Options>,
) -> Candidate<Options, Calls>
where
    S: Shape,
    D: Transfer<In<Dram> = D> + DeviceSend + Send + Sync + 'static,
    D::In<Storage>: Load,
    D::In<Delta>: Load,
    D::In<Host>: Send + Sync + 'static,
    [decoder::Layer; N]: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'i, 'a, 's, 'b> D:
        Module<Args<'i, 'a, 's, 'b, S, [decoder::Layer; N], decoder::Tokens>, Output = ()>,
{
    let calls =
        Calls::plain::<D, S, i32, m![1], m![{ Symbol<decoder::Capacity> }], N>(Kind::Tokens);
    Candidate {
        architecture,
        size,
        chips: calls.chips,
        scope: "",
        check,
        calls,
    }
}

/// A base model `D` of `N` layers over axes `S` that a checkpoint stores under `scope`; its dense
/// projections run adapters.
const fn base<D, S, const N: usize>(
    architecture: &'static str,
    size: &'static str,
    scope: &'static str,
    check: Check<Options>,
) -> Candidate<Options, Calls>
where
    S: Shape,
    D: Transfer<In<Dram> = D> + DeviceSend + Send + Sync + 'static,
    D::In<Storage>: Load,
    D::In<Delta>: Load,
    D::In<Host>: Send + Sync + 'static,
    [decoder::Layer; N]: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'i, 'a, 's, 'b> D:
        Module<Args<'i, 'a, 's, 'b, S, [decoder::Layer; N], decoder::Values<S>>, Output = ()>,
    decoder::Adapter<S, N, Dram>:
        Transfer<In<Dram> = decoder::Adapter<S, N, Dram>> + Send + Sync + 'static,
    <decoder::Adapter<S, N, Dram> as Transfer>::In<Storage>: Load,
    <decoder::Adapter<S, N, Dram> as Transfer>::In<Host>: Send + Sync + 'static,
    for<'t> [decoder::Layer<Held<'t, S>>; N]:
        TryFrom<Vec<decoder::Layer<Held<'t, S>>>> + DeviceSend,
    for<'i, 'a, 's, 'b, 't> D: Module<
            Args<'i, 'a, 's, 'b, S, [decoder::Layer<Held<'t, S>>; N], decoder::Values<S>>,
            Output = (),
        >,
{
    let calls = Calls::adapted::<
        D,
        S,
        bf16,
        m![{ Symbol<<S as Shape>::Hidden> }],
        m![{ Symbol<decoder::Capacity> }, { Symbol<<S as Shape>::Hidden> }],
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

/// A sequence classifier `D` of `N` layers over axes `S`; it runs no adapter.
const fn classifier<D, S, const N: usize>(
    architecture: &'static str,
    size: &'static str,
    check: Check<Options>,
) -> Candidate<Options, Calls>
where
    S: Shape,
    D: Transfer<In<Dram> = D> + DeviceSend + Send + Sync + 'static,
    D::In<Storage>: Load,
    D::In<Delta>: Load,
    D::In<Host>: Send + Sync + 'static,
    [decoder::Layer; N]: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'i, 'a, 's, 'b> D:
        Module<Args<'i, 'a, 's, 'b, S, [decoder::Layer; N], decoder::Scores>, Output = ()>,
{
    let calls = Calls::plain::<
        D,
        S,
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

fn admit<S: Shape, const N: usize>(
    source: View<'_>,
    config: Config,
    projections: Projections,
) -> Result<(), Error> {
    config
        .check::<S, N>(source.config())
        .map_err(|refusal| refusal.at(source.config_name()))?;
    projections.admits(source)
}

fn qwen3_base<S: Shape, const N: usize, const TIED: bool, const NESTED: bool>(
    source: View<'_>,
    _: &Options,
) -> Result<(), Error> {
    admit::<S, N>(source, Config { tied: TIED, ..QWEN }, Projections::Dense)?;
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

fn dense<S: Shape, const N: usize>(source: View<'_>, _: &Options) -> Result<(), Error> {
    let config = Config {
        rotary: Spectrum::Unscaled,
        ..LLAMA
    };
    admit::<S, N>(source, config, Projections::Dense)
}

fn llama_nvfp4<const INVARIANT: bool>(source: View<'_>, options: &Options) -> Result<(), Error> {
    admit::<llama::Dimensions, { llama::DEPTH }>(
        source,
        LLAMA,
        Projections::Stored(Scheme::Nvfp4),
    )?;
    if options.batch_invariant != INVARIANT {
        return Err(Error::Unsupported {
            name: "batch_invariant".into(),
            reason: "another form of the projections serves the option".into(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::select;
    use super::*;
    use crate::checkpoint::Checkpoint;
    use crate::{Dtype, Tensor, host};
    use serde_json::{Value, json};

    /// Every decoder of an architecture returns the rows that architecture names, on one chip.
    #[test]
    fn serves_the_kind_of_its_architecture() {
        for listed in DECODERS {
            let expected = match listed.architecture {
                "Qwen3Model" => Kind::Hidden,
                "Qwen3ForSequenceClassification" => Kind::Scores,
                _ => Kind::Tokens,
            };
            assert_eq!(
                (listed.calls.kind, listed.chips),
                (expected, 1),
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
            qwen3_base::<Qwen3_0_6B, 28, true, false>(holding(config, names).view(), &options)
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

    /// The pinned ModelOpt checkpoint opens the adaptive form of NVFP4 Llama 3.1 8B, or the
    /// batch-invariant one when the options ask for it.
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
        for (options, form) in [
            (Options::new(), &DECODERS[0]),
            (Options::new().batch_invariant(), &DECODERS[1]),
        ] {
            let listed = select(DECODERS, source.view(), &options).unwrap();
            assert!(std::ptr::eq(listed, form));
        }
    }
}
