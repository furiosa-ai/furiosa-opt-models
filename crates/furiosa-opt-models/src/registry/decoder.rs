//! The decoders, one per size and stored form of its projections, and the checkpoints each serves.

use super::{Candidate, Matcher, PREFIX};
use crate::Error;
use crate::checkpoint::config::Refusal;
use crate::checkpoint::config::decoder::{self as config, Projections};
use crate::checkpoint::config::quantization::Scheme;
use crate::checkpoint::{Checkpoint, Delta, Host, Load, Quantization, Storage, Transfer, View};
use crate::models::decoder::{Args, Calls, ErasedDecoder, Held, Kind, serve};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::{
    self, BlockScaled, ChannelScaled, Chunks, Columns, Dense, Shape, Tiling, Windows, llama,
    mistral, qwen3,
};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;

/// Builds a decoder of a checkpoint's weights under a prefix, tiled and quantized as asked.
pub(crate) type Serve =
    fn(Tiling, Checkpoint, &'static str, Option<Quantization>) -> Box<dyn ErasedDecoder>;

type Qwen3_0_6B = qwen3::Dimensions<1024, 3072, 16, 2, 2048, Windows<256>>;
type Qwen3_1_7B = qwen3::Dimensions<2048, 6144, 16, 2, 2048, Windows<256>>;
type Qwen3_4B = qwen3::Dimensions<2560, 9728, 32, 4, 4096, Windows<256>>;
/// The shared context its checkpoint declares, by choice: its call's 192 tiles would hold 96
/// windows a row, and more windows take more tiles, a kernel change to measure.
type Qwen3_8B = qwen3::Dimensions<4096, 12288, 32, 4, 4096, Chunks>;

/// NVFP4 Llama 3.1 8B whose projections tile by a call's rows, and the form whose bits no other row
/// of a call changes.
const LLAMA_TILED: [Candidate<Serve>; 2] = [
    quantized::<
        llama::tiled::ForCausalLM<llama::tiled::Adaptive>,
        llama::Dimensions,
        { llama::DEPTH },
    >("LlamaForCausalLM", "8B", llama_nvfp4),
    quantized::<
        llama::tiled::ForCausalLM<llama::tiled::Invariant>,
        llama::Dimensions,
        { llama::DEPTH },
    >("LlamaForCausalLM", "8B", llama_nvfp4),
];

/// Every decoder.
pub(crate) const DECODERS: &[Candidate<Serve>] = &[
    Candidate {
        serve: |tiling, checkpoint, scope, quantization| {
            let [adaptive, invariant] = &LLAMA_TILED;
            let tiled = match tiling {
                Tiling::Adaptive => adaptive,
                Tiling::Fixed => invariant,
            };
            (tiled.serve)(tiling, checkpoint, scope, quantization)
        },
        ..LLAMA_TILED[0]
    },
    quantized::<llama::TokenScaledForCausalLM, llama::Dimensions, { llama::DEPTH }>(
        "LlamaForCausalLM",
        "8B",
        llama_channel_scaled,
    ),
    causal::<
        llama::LlamaForCausalLM<llama::Dimensions, Dense<llama::Dimensions>, { llama::DEPTH }>,
        llama::Dimensions,
        { llama::DEPTH },
    >(
        "LlamaForCausalLM",
        "8B",
        llama_dense::<llama::Dimensions, { llama::DEPTH }>,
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
        llama_dense::<mistral::paged::Dimensions, 32>,
    ),
    causal::<qwen3::Qwen3ForCausalLM<Qwen3_0_6B, Dense<Qwen3_0_6B>, 28, true>, Qwen3_0_6B, 28>(
        "Qwen3ForCausalLM",
        "0.6B",
        qwen3_dense::<Qwen3_0_6B, 28, true>,
    ),
    causal::<qwen3::Qwen3ForCausalLM<Qwen3_1_7B, Dense<Qwen3_1_7B>, 28, true>, Qwen3_1_7B, 28>(
        "Qwen3ForCausalLM",
        "1.7B",
        qwen3_dense::<Qwen3_1_7B, 28, true>,
    ),
    causal::<qwen3::Qwen3ForCausalLM<Qwen3_4B, Dense<Qwen3_4B>, 36, true>, Qwen3_4B, 36>(
        "Qwen3ForCausalLM",
        "4B",
        qwen3_dense::<Qwen3_4B, 36, true>,
    ),
    causal::<qwen3::Qwen3ForCausalLM<Qwen3_8B, Dense<Qwen3_8B>, 36, false>, Qwen3_8B, 36>(
        "Qwen3ForCausalLM",
        "8B",
        qwen3_dense::<Qwen3_8B, 36, false>,
    ),
    quantized::<qwen3::Qwen3ForCausalLM<Qwen3_8B, BlockScaled<Qwen3_8B>, 36, false>, Qwen3_8B, 36>(
        "Qwen3ForCausalLM",
        "8B",
        qwen3_block_scaled,
    ),
    quantized::<
        qwen3::Qwen3ForCausalLM<Qwen3_0_6B, ChannelScaled<Qwen3_0_6B>, 28, true>,
        Qwen3_0_6B,
        28,
    >(
        "Qwen3ForCausalLM",
        "0.6B",
        qwen3_quantized_at_load::<Qwen3_0_6B, 28, true>,
    ),
    quantized::<
        qwen3::Qwen3ForCausalLM<Qwen3_1_7B, ChannelScaled<Qwen3_1_7B>, 28, true>,
        Qwen3_1_7B,
        28,
    >(
        "Qwen3ForCausalLM",
        "1.7B",
        qwen3_quantized_at_load::<Qwen3_1_7B, 28, true>,
    ),
    quantized::<qwen3::Qwen3ForCausalLM<Qwen3_4B, ChannelScaled<Qwen3_4B>, 36, true>, Qwen3_4B, 36>(
        "Qwen3ForCausalLM",
        "4B",
        qwen3_quantized_at_load::<Qwen3_4B, 36, true>,
    ),
    base::<qwen3::Qwen3Model<Qwen3_0_6B, Dense<Qwen3_0_6B>, 28>, Qwen3_0_6B, 28>(
        "Qwen3Model",
        "0.6B",
        qwen3_base::<Qwen3_0_6B, 28, true>,
    ),
    base::<qwen3::Qwen3Model<Qwen3_1_7B, Dense<Qwen3_1_7B>, 28>, Qwen3_1_7B, 28>(
        "Qwen3Model",
        "1.7B",
        qwen3_base::<Qwen3_1_7B, 28, true>,
    ),
    base::<qwen3::Qwen3Model<Qwen3_4B, Dense<Qwen3_4B>, 36>, Qwen3_4B, 36>(
        "Qwen3Model",
        "4B",
        qwen3_base::<Qwen3_4B, 36, true>,
    ),
    base::<qwen3::Qwen3Model<Qwen3_8B, Dense<Qwen3_8B>, 36>, Qwen3_8B, 36>(
        "Qwen3Model",
        "8B",
        qwen3_base::<Qwen3_8B, 36, false>,
    ),
    classifier::<
        qwen3::Qwen3ForSequenceClassification<Qwen3_0_6B, Dense<Qwen3_0_6B>, 28>,
        Qwen3_0_6B,
        28,
    >(
        "Qwen3ForSequenceClassification",
        "0.6B",
        qwen3_dense::<Qwen3_0_6B, 28, true>,
    ),
    classifier::<
        qwen3::Qwen3ForSequenceClassification<Qwen3_1_7B, Dense<Qwen3_1_7B>, 28>,
        Qwen3_1_7B,
        28,
    >(
        "Qwen3ForSequenceClassification",
        "1.7B",
        qwen3_dense::<Qwen3_1_7B, 28, true>,
    ),
    classifier::<qwen3::Qwen3ForSequenceClassification<Qwen3_4B, Dense<Qwen3_4B>, 36>, Qwen3_4B, 36>(
        "Qwen3ForSequenceClassification",
        "4B",
        qwen3_dense::<Qwen3_4B, 36, true>,
    ),
    classifier::<qwen3::Qwen3ForSequenceClassification<Qwen3_8B, Dense<Qwen3_8B>, 36>, Qwen3_8B, 36>(
        "Qwen3ForSequenceClassification",
        "8B",
        qwen3_dense::<Qwen3_8B, 36, false>,
    ),
];

/// A causal model `D` of `N` layers over axes `S`, whose dense projections run adapters.
const fn causal<D, S, const N: usize>(
    architecture: &'static str,
    size: &'static str,
    matches: Matcher,
) -> Candidate<Serve>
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
    Candidate {
        architecture,
        size,
        chips: Calls::<D>::adapted::<S, i32, m![1], m![{ Symbol<decoder::Capacity> }], N>(
            Kind::Tokens,
        )
        .chips,
        matches,
        serve: |tiling, checkpoint, scope, quantization| {
            let calls = Calls::<D>::adapted::<S, i32, m![1], m![{ Symbol<decoder::Capacity> }], N>(
                Kind::Tokens,
            );
            serve(calls, tiling, checkpoint, scope, quantization)
        },
    }
}

/// A causal model `D` of `N` layers over axes `S`, whose quantized projections run no adapter.
const fn quantized<D, S, const N: usize>(
    architecture: &'static str,
    size: &'static str,
    matches: Matcher,
) -> Candidate<Serve>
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
    Candidate {
        architecture,
        size,
        chips: Calls::<D>::plain::<S, i32, m![1], m![{ Symbol<decoder::Capacity> }], N>(
            Kind::Tokens,
        )
        .chips,
        matches,
        serve: |tiling, checkpoint, scope, quantization| {
            let calls = Calls::<D>::plain::<S, i32, m![1], m![{ Symbol<decoder::Capacity> }], N>(
                Kind::Tokens,
            );
            serve(calls, tiling, checkpoint, scope, quantization)
        },
    }
}

/// A base model `D` of `N` layers over axes `S`, whose dense projections run adapters.
const fn base<D, S, const N: usize>(
    architecture: &'static str,
    size: &'static str,
    matches: Matcher,
) -> Candidate<Serve>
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
    Candidate {
        architecture,
        size,
        chips: Calls::<D>::adapted::<
            S,
            bf16,
            m![{ Symbol<<S as Shape>::Hidden> }],
            m![{ Symbol<decoder::Capacity> }, { Symbol<<S as Shape>::Hidden> }],
            N,
        >(Kind::Hidden)
        .chips,
        matches,
        serve: |tiling, checkpoint, scope, quantization| {
            let calls = Calls::<D>::adapted::<
                S,
                bf16,
                m![{ Symbol<<S as Shape>::Hidden> }],
                m![{ Symbol<decoder::Capacity> }, { Symbol<<S as Shape>::Hidden> }],
                N,
            >(Kind::Hidden);
            serve(calls, tiling, checkpoint, scope, quantization)
        },
    }
}

/// A sequence classifier `D` of `N` layers over axes `S`; it runs no adapter.
const fn classifier<D, S, const N: usize>(
    architecture: &'static str,
    size: &'static str,
    matches: Matcher,
) -> Candidate<Serve>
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
    Candidate {
        architecture,
        size,
        chips: Calls::<D>::plain::<
            S,
            f32,
            m![{ Symbol<Columns> }],
            m![{ Symbol<decoder::Capacity> }, { Symbol<Columns> }],
            N,
        >(Kind::Scores)
        .chips,
        matches,
        serve: |tiling, checkpoint, scope, quantization| {
            let calls = Calls::<D>::plain::<
                S,
                f32,
                m![{ Symbol<Columns> }],
                m![{ Symbol<decoder::Capacity> }, { Symbol<Columns> }],
                N,
            >(Kind::Scores);
            serve(calls, tiling, checkpoint, scope, quantization)
        },
    }
}

/// The prefix a checkpoint's root has, once its config passes `checked` and it holds
/// `projections`.
fn matched(
    source: View<'_>,
    checked: Result<(), Refusal>,
    projections: Projections,
) -> Result<&'static str, Error> {
    checked.map_err(|refusal| refusal.at(source.config_name()))?;
    projections.admits(source).map(|()| "")
}

/// Matches a BF16 Qwen3 with a head, stored from the checkpoint's root.
fn qwen3_dense<S: Shape, const N: usize, const TIED: bool>(
    source: View<'_>,
) -> Result<&'static str, Error> {
    let checked = config::qwen3::<S, N, TIED>(source.config());
    matched(source, checked, Projections::Dense)
}

/// Matches a BF16 Qwen3 whose projections the load quantizes.
fn qwen3_quantized_at_load<S: Shape, const N: usize, const TIED: bool>(
    source: View<'_>,
) -> Result<&'static str, Error> {
    let checked = config::qwen3::<S, N, TIED>(source.config());
    matched(source, checked, Projections::AtLoad)
}

fn qwen3_block_scaled(source: View<'_>) -> Result<&'static str, Error> {
    let checked = config::qwen3::<Qwen3_8B, 36, false>(source.config());
    matched(source, checked, Projections::Stored(Scheme::Block))
}

/// Matches a Qwen3 base model, stored from the checkpoint's root or under `PREFIX`, never both.
fn qwen3_base<S: Shape, const N: usize, const TIED: bool>(
    source: View<'_>,
) -> Result<&'static str, Error> {
    qwen3_dense::<S, N, TIED>(source)?;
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

/// Matches a BF16 model of Llama's tree, whose rotary table is unscaled.
fn llama_dense<S: Shape, const N: usize>(source: View<'_>) -> Result<&'static str, Error> {
    let config = source.config();
    let checked = config::llama::<S, N>(config).and_then(|()| config::unscaled(config));
    matched(source, checked, Projections::Dense)
}

fn llama_channel_scaled(source: View<'_>) -> Result<&'static str, Error> {
    let checked = config::llama::<llama::Dimensions, { llama::DEPTH }>(source.config());
    matched(source, checked, Projections::Stored(Scheme::ChannelToken))
}

fn llama_nvfp4(source: View<'_>) -> Result<&'static str, Error> {
    let checked = config::llama::<llama::Dimensions, { llama::DEPTH }>(source.config());
    matched(source, checked, Projections::Stored(Scheme::Nvfp4))
}

#[cfg(test)]
mod tests {
    use super::*;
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
            for tiling in [Tiling::Adaptive, Tiling::Fixed] {
                let decoder = (listed.serve)(tiling, Checkpoint::default(), "", None);
                assert_eq!(
                    decoder.kind(),
                    expected,
                    "{} {}",
                    listed.architecture,
                    listed.size
                );
            }
            assert_eq!(listed.chips, 1);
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
        let scope = |config: Value, names: &[&str]| {
            let stored =
                Tensor::<host::Storage>::from_bytes(vec![0; 2], vec![1], Dtype::Bf16).unwrap();
            let tensors = names.iter().map(|&name| (name.to_owned(), stored.clone()));
            let source = Checkpoint {
                configs: [("config.json".into(), config)].into(),
                tensors: tensors.collect(),
            };
            qwen3_base::<Qwen3_0_6B, 28, true>(source.view())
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
                "unsupported config.json: use_sliding_window: found true, compiled false".into(),
            ),
            (
                scope(wide, &[]),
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

    /// Adaptive and invariant NVFP4 Llama 3.1 8B tilings admit the pinned ModelOpt checkpoint.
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
}
