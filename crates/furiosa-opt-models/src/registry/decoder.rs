//! The decoder implementations, one per size, and the checkpoints each one serves.

use super::{Entry, ErasedDecoder, Implementation, Matcher, PREFIX};
use crate::Error;
use crate::checkpoint::config::{
    Family, Scheme,
    decoder::Requirement::{self, Declared, Undeclared, Unquantized},
    kinds, refusal_load,
};
use crate::checkpoint::{Checkpoint, Load, Quantization, Transfer, View};
use crate::model::decoder::{self, Root};
use crate::tensor::{Delta, Lazy, Staged};
use furiosa_opt_kernels::models::decoder::{
    BlockScaled, ChannelScaled, Chunks, Dense, Tiling, Windows, llama, mistral, qwen3,
};
use furiosa_opt_kernels::tensor::memory::Dram;

type Qwen3_0_6B = qwen3::Dimensions<1024, 3072, 16, 2, 2048, Windows<256>>;
type Qwen3_1_7B = qwen3::Dimensions<2048, 6144, 16, 2, 2048, Windows<256>>;
type Qwen3_4B = qwen3::Dimensions<2560, 9728, 32, 4, 4096, Windows<256>>;
/// The shared context its checkpoint declares, by choice: its call's 192 tiles would hold 96
/// windows a row, and more windows take more tiles, a kernel change to measure.
type Qwen3_8B = qwen3::Dimensions<4096, 12288, 32, 4, 4096, Chunks>;

pub(super) const LLAMA: &[Implementation] = &[
    Implementation::tiled::<
        llama::tiled::ForCausalLM<llama::tiled::Adaptive>,
        llama::tiled::ForCausalLM<llama::tiled::Invariant>,
    >("8B", llama_nvfp4),
    Implementation::of::<llama::TokenScaledForCausalLM>("8B", llama_fp8),
    Implementation::of::<llama::LlamaForCausalLM<llama::Dimensions, Dense<llama::Dimensions>, 32>>(
        "8B",
        root::<kinds::decoder::llama::Served<llama::Dimensions, 32, false>, { Unquantized }>,
    ),
];

pub(super) const MISTRAL: &[Implementation] = &[Implementation::of::<
    mistral::paged::MistralForCausalLM<
        mistral::paged::Dimensions,
        Dense<mistral::paged::Dimensions>,
        32,
    >,
>(
    "Mistral-7B",
    root::<kinds::decoder::llama::Served<mistral::paged::Dimensions, 32, false>, { Unquantized }>,
)];

pub(super) const QWEN3: &[Implementation] = &[
    Implementation::of::<qwen3::Qwen3ForCausalLM<Qwen3_0_6B, Dense<Qwen3_0_6B>, 28, true>>(
        "0.6B",
        root::<kinds::decoder::qwen3::Served<Qwen3_0_6B, 28, true>, { Unquantized }>,
    ),
    Implementation::of::<qwen3::Qwen3ForCausalLM<Qwen3_1_7B, Dense<Qwen3_1_7B>, 28, true>>(
        "1.7B",
        root::<kinds::decoder::qwen3::Served<Qwen3_1_7B, 28, true>, { Unquantized }>,
    ),
    Implementation::of::<qwen3::Qwen3ForCausalLM<Qwen3_4B, Dense<Qwen3_4B>, 36, true>>(
        "4B",
        root::<kinds::decoder::qwen3::Served<Qwen3_4B, 36, true>, { Unquantized }>,
    ),
    Implementation::of::<qwen3::Qwen3ForCausalLM<Qwen3_8B, Dense<Qwen3_8B>, 36, false>>(
        "8B",
        root::<kinds::decoder::qwen3::Served<Qwen3_8B, 36, false>, { Unquantized }>,
    ),
    Implementation::of::<qwen3::Qwen3ForCausalLM<Qwen3_8B, BlockScaled<Qwen3_8B>, 36, false>>(
        "8B", qwen3_fp8,
    ),
    Implementation::of::<qwen3::Qwen3ForCausalLM<Qwen3_0_6B, ChannelScaled<Qwen3_0_6B>, 28, true>>(
        "0.6B",
        root::<kinds::decoder::qwen3::Served<Qwen3_0_6B, 28, true>, { Undeclared }>,
    ),
    Implementation::of::<qwen3::Qwen3ForCausalLM<Qwen3_1_7B, ChannelScaled<Qwen3_1_7B>, 28, true>>(
        "1.7B",
        root::<kinds::decoder::qwen3::Served<Qwen3_1_7B, 28, true>, { Undeclared }>,
    ),
    Implementation::of::<qwen3::Qwen3ForCausalLM<Qwen3_4B, ChannelScaled<Qwen3_4B>, 36, true>>(
        "4B",
        root::<kinds::decoder::qwen3::Served<Qwen3_4B, 36, true>, { Undeclared }>,
    ),
];

pub(super) const QWEN3_BASE: &[Implementation] = &[
    Implementation::of::<qwen3::Qwen3Model<Qwen3_0_6B, Dense<Qwen3_0_6B>, 28>>(
        "0.6B",
        base::<kinds::decoder::qwen3::Served<Qwen3_0_6B, 28, true>, { Unquantized }>,
    ),
    Implementation::of::<qwen3::Qwen3Model<Qwen3_1_7B, Dense<Qwen3_1_7B>, 28>>(
        "1.7B",
        base::<kinds::decoder::qwen3::Served<Qwen3_1_7B, 28, true>, { Unquantized }>,
    ),
    Implementation::of::<qwen3::Qwen3Model<Qwen3_4B, Dense<Qwen3_4B>, 36>>(
        "4B",
        base::<kinds::decoder::qwen3::Served<Qwen3_4B, 36, true>, { Unquantized }>,
    ),
    Implementation::of::<qwen3::Qwen3Model<Qwen3_8B, Dense<Qwen3_8B>, 36>>(
        "8B",
        base::<kinds::decoder::qwen3::Served<Qwen3_8B, 36, false>, { Unquantized }>,
    ),
];

pub(super) const QWEN3_CLASSIFIER: &[Implementation] = &[
    Implementation::of::<qwen3::Qwen3ForSequenceClassification<Qwen3_0_6B, Dense<Qwen3_0_6B>, 28>>(
        "0.6B",
        root::<kinds::decoder::qwen3::Served<Qwen3_0_6B, 28, true>, { Unquantized }>,
    ),
    Implementation::of::<qwen3::Qwen3ForSequenceClassification<Qwen3_1_7B, Dense<Qwen3_1_7B>, 28>>(
        "1.7B",
        root::<kinds::decoder::qwen3::Served<Qwen3_1_7B, 28, true>, { Unquantized }>,
    ),
    Implementation::of::<qwen3::Qwen3ForSequenceClassification<Qwen3_4B, Dense<Qwen3_4B>, 36>>(
        "4B",
        root::<kinds::decoder::qwen3::Served<Qwen3_4B, 36, true>, { Unquantized }>,
    ),
    Implementation::of::<qwen3::Qwen3ForSequenceClassification<Qwen3_8B, Dense<Qwen3_8B>, 36>>(
        "8B",
        root::<kinds::decoder::qwen3::Served<Qwen3_8B, 36, false>, { Unquantized }>,
    ),
];

impl Implementation {
    /// The decoder implementation for canonical HBM type `D`.
    const fn of<D>(size: &'static str, match_checkpoint: Matcher) -> Self
    where
        D: Transfer<In<Dram> = D> + Root + 'static,
        D::In<Lazy>: Load,
        D::In<Delta>: Load,
        D::In<Staged>: Send + Sync + 'static,
    {
        Self::tiled::<D, D>(size, match_checkpoint)
    }

    /// The decoder implementation backed by `A` under adaptive tiling and `F` under fixed tiling.
    const fn tiled<A, F>(size: &'static str, match_checkpoint: Matcher) -> Self
    where
        A: Transfer<In<Dram> = A> + Root + 'static,
        A::In<Lazy>: Load,
        A::In<Delta>: Load,
        A::In<Staged>: Send + Sync + 'static,
        F: Transfer<In<Dram> = F> + Root + 'static,
        F::In<Lazy>: Load,
        F::In<Delta>: Load,
        F::In<Staged>: Send + Sync + 'static,
    {
        const {
            assert!(A::ADAPTERS == F::ADAPTERS);
            assert!(A::CHIPS == F::CHIPS);
        }
        Self {
            size,
            match_checkpoint,
            entry: Entry::Decoder {
                chips: A::CHIPS,
                adapters: A::ADAPTERS,
                serve: |tiling, checkpoint, scope, quantization| match tiling {
                    Tiling::Adaptive => {
                        decoder::serve::<A>(tiling, checkpoint, scope, quantization)
                    }
                    Tiling::Fixed => decoder::serve::<F>(tiling, checkpoint, scope, quantization),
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
        checkpoint: Checkpoint,
        scope: &'static str,
        quantization: Option<Quantization>,
    ) -> Box<dyn ErasedDecoder> {
        match self.entry {
            Entry::Decoder { serve, .. } => serve(tiling, checkpoint, scope, quantization),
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
fn root<G: Family, const P: Requirement>(source: View<'_>) -> Result<&'static str, Error> {
    check::<G>(source.config())?;
    P.admits(source).map(|()| "")
}

/// Matches a base model, stored from the checkpoint's root or under `PREFIX`, never both.
fn base<G: Family, const P: Requirement>(source: View<'_>) -> Result<&'static str, Error> {
    check::<G>(source.config())?;
    P.admits(source)?;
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
    root::<kinds::decoder::llama::fp8::Config, { Declared(Scheme::ChannelToken) }>(source)
}

fn llama_nvfp4(source: View<'_>) -> Result<&'static str, Error> {
    root::<kinds::decoder::llama::nvfp4::Config, { Declared(Scheme::Nvfp4Bf16) }>(source)
}

fn check<G: Family>(config: &serde_json::Value) -> Result<(), Error> {
    G::parse(config).map(drop).map_err(refusal_load)
}

#[cfg(test)]
pub(super) mod tests {
    use super::{Implementation, Qwen3_0_6B, Unquantized, base, llama_nvfp4};
    use crate::checkpoint::config::kinds;
    use crate::checkpoint::{Checkpoint, Load, Loader, View};
    use crate::model::decoder::{Output, Packed, Root};
    use crate::tensor::Rows;
    use crate::{Dtype, Error, Tensor, host};
    use furiosa_opt_kernels::models::decoder::{Head, KvHeads, Tiling};
    use furiosa_opt_kernels::tensor::cache::Blocks;
    use furiosa_opt_kernels::tensor::memory::{Map, Memory, Patch, Transfer};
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

        fn map<'a, Old: Memory, New: Memory, V: Map<'a, Old, New>>(
            _: &'a Self,
            _: &mut V,
        ) -> Result<Self, V::Error> {
            Ok(Self)
        }

        fn patch<'a, Old: Memory, New: Memory, V: Patch<'a, Old, New>>(
            _: &mut Self,
            _: &'a Self,
            _: &mut V,
        ) -> Result<(), V::Error> {
            Ok(())
        }
    }

    impl<const LARGE: bool> Root for Fixture<LARGE> {
        type Size = Qwen3_0_6B;
        type Slots<L> = [L; 1];
        type Scalar = i32;
        type Row = m![1];
        type Selected = m![1];
        type Adapting = Infallible;
        const OUTPUT: Output = if LARGE {
            Output::Hidden
        } else {
            Output::Tokens
        };
        const LAYERS: usize = 1;
        const CHIPS: usize = 2;

        async fn call(
            &self,
            _: &mut Device,
            _: &mut Blocks<KvHeads, Head>,
            _: Packed<'_, Infallible>,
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
                .serve_decoder(Tiling::Adaptive, large.clone(), scope, None)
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
                .serve_decoder(Tiling::Adaptive, Checkpoint::default(), "", None)
                .output(),
            Output::Tokens
        );
        assert_eq!(
            tiled
                .serve_decoder(Tiling::Fixed, Checkpoint::default(), "", None)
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
                    .serve_decoder(Tiling::Adaptive, Checkpoint::default(), "", None)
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
            let stored =
                Tensor::<host::Storage>::from_bytes(vec![0; 2], vec![1], Dtype::Bf16).unwrap();
            let tensors = names.iter().map(|&name| (name.to_owned(), stored.clone()));
            let source = Checkpoint {
                configs: [("config.json".into(), config)].into(),
                tensors: tensors.collect(),
            };
            base::<kinds::decoder::qwen3::Served<Qwen3_0_6B, 28, true>, { Unquantized }>(
                source.view(),
            )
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
                "invalid config.json: hidden_size: 1000, the model holds 1024".into(),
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

    /// Adaptive and invariant NVFP4 Llama 3.1 8B lines both admit the pinned ModelOpt checkpoint.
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
