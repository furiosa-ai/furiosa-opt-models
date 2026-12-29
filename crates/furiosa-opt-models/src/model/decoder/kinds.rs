//! The decoder family's public roots, one for each [`Output`] a call returns: [`Decoder`] hidden
//! values, [`CausalLM`] token IDs and [`Classifier`] scores.

use super::{Adapter, Batch, Cache, ClassifierSpec, Options, Output, Served, Spec};
use crate::Error;
use crate::checkpoint::{Checkpoint, View};
use crate::{HostMemory, Tensor, device, host};
use furiosa_opt_std::prelude::Device;
use std::collections::BTreeMap;
use std::fmt;

/// Declares a root over [`Served`] that `$spec` describes and whose calls return `$output`: `$rows`
/// of the kept rows.
macro_rules! root {
    ($(#[$doc:meta])* $name:ident, $spec:ty, $output:expr, $rows:literal) => {
        $(#[$doc])*
        pub struct $name<Space = device::Dram>(Served<Space, $spec>);

        impl<Space> fmt::Debug for $name<Space> {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter
                    .debug_struct(stringify!($name))
                    .field("memory", &self.0._memory)
                    .field("spec", &self.0.spec)
                    .finish_non_exhaustive()
            }
        }

        impl<Space> $name<Space> {
            /// Capabilities and compiled limits of this model.
            pub fn spec(&self) -> &$spec {
                &self.0.spec
            }

            /// Validate `checkpoint`, a PEFT LoRA checkpoint, as an adapter this model's calls run
            /// with; a model whose spec holds no adapter refuses it as unsupported.
            pub fn adapter(
                &self,
                checkpoint: &Checkpoint,
            ) -> Result<Adapter<host::Storage>, Error> {
                self.0.backend.adapter(checkpoint)
            }
        }

        impl $name<host::Storage> {
            /// Select and validate an implementation from `checkpoint`'s config and `options`,
            /// reading no weights and opening no device; refuses a checkpoint of another root.
            pub fn new(
                checkpoint: &Checkpoint,
                options: Options,
            ) -> Result<Self, Error> {
                Served::new(checkpoint, options, $output).map(Self)
            }

            /// Stage this model's weights from its checkpoint into host memory.
            pub fn to_host(&self) -> Result<$name<host::Dram>, Error> {
                self.0.to_host().map($name)
            }

            /// Load this model's weights from its checkpoint into the memory of `device`.
            pub fn to_device(&self, device: &mut Device) -> Result<$name<device::Dram>, Error> {
                self.0.to_device(device).map($name)
            }
        }

        impl $name<host::Dram> {
            /// Upload this model's host-staged weights into the memory of `device`.
            pub fn to_device(&self, device: &mut Device) -> Result<$name<device::Dram>, Error> {
                self.0.to_device(device).map($name)
            }

            /// Build a new host model from the tensors of `updates`, by their checkpoint names,
            /// sharing every other leaf zero-copy.
            pub fn replace<Space: HostMemory>(
                &self,
                updates: &BTreeMap<String, Tensor<Space>>,
            ) -> Result<Self, Error> {
                self.0.replace(View::from_tensors(updates)).map(Self)
            }

            /// Overwrite this host model atomically with the tensors of `updates`.
            pub fn overwrite<Space: HostMemory>(
                &mut self,
                updates: &BTreeMap<String, Tensor<Space>>,
            ) -> Result<(), Error> {
                self.0.overwrite(View::from_tensors(updates))
            }
        }

        impl $name<device::Dram> {
            /// Download this model's weights into host memory.
            pub fn to_host(&self, device: &mut Device) -> Result<$name<host::Dram>, Error> {
                self.0.to_host(device).map($name)
            }

            /// Build a new device model from the tensors of `updates`, by their checkpoint names,
            /// aliasing every other leaf zero-copy.
            pub fn replace<Space: HostMemory>(
                &self,
                device: &mut Device,
                updates: &BTreeMap<String, Tensor<Space>>,
            ) -> Result<Self, Error> {
                self.0
                    .replace(device, View::from_tensors(updates))
                    .map(Self)
            }

            /// Overwrite this device model in place with the tensors of `updates`, refusing shared
            /// aliases.
            pub fn overwrite<Space: HostMemory>(
                &mut self,
                device: &mut Device,
                updates: &BTreeMap<String, Tensor<Space>>,
            ) -> Result<(), Error> {
                self.0.overwrite(device, View::from_tensors(updates))
            }

            #[doc = concat!(
                "Run a flat [`Batch`] on `caches`, one for each cache of the root's `spec` in \
                 order, returning ",
                $rows,
                " of the kept rows once the device accepted the call."
            )]
            pub async fn forward(
                &self,
                device: &mut Device,
                caches: &[&Cache],
                batch: &Batch,
            ) -> Result<Tensor, Error> {
                self.0.backend.forward(device, caches, batch).await
            }
        }
    };
}

root! {
    /// Base model root in memory `Space`, whose calls return hidden values.
    Decoder, Spec, Output::Hidden, "the hidden values"
}

root! {
    /// Causal language model root in memory `Space`, whose calls return greedy token IDs.
    CausalLM, Spec, Output::Tokens, "the token IDs"
}

root! {
    /// Sequence classifier root in memory `Space`, whose calls return scores.
    Classifier, ClassifierSpec, Output::Scores, "the scores"
}

#[cfg(test)]
mod tests {
    use super::{CausalLM, Classifier, Decoder};
    use crate::Error;
    use crate::checkpoint::Checkpoint;
    use crate::model::decoder::{Options, Output};
    use crate::{Dtype, Tensor, device, host};
    use serde_json::{Value, json};
    use std::fmt::Debug;

    fn assert_handle_traits<T: Debug + Send + Sync>() {}

    fn qwen3_config(architecture: &str) -> Value {
        json!({
            "architectures": [architecture],
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 40960,
            "rope_scaling": null,
            "rope_theta": 1000000,
            "tie_word_embeddings": true,
            "use_sliding_window": false,
            "attention_bias": false,
        })
    }

    /// Each root opens the architectures of its own output and refuses those of the other two,
    /// without opening a device.
    #[test]
    fn serves_one_output_each() {
        assert_handle_traits::<(
            Decoder<host::Storage>,
            Decoder<host::Dram>,
            Decoder<device::Dram>,
        )>();
        assert_handle_traits::<(
            CausalLM<host::Storage>,
            CausalLM<host::Dram>,
            CausalLM<device::Dram>,
        )>();
        assert_handle_traits::<(
            Classifier<host::Storage>,
            Classifier<host::Dram>,
            Classifier<device::Dram>,
        )>();

        for (architecture, output) in [
            ("Qwen3Model", Output::Hidden),
            ("Qwen3ForCausalLM", Output::Tokens),
            ("Qwen3ForSequenceClassification", Output::Scores),
        ] {
            let checkpoint = Checkpoint {
                configs: [("config.json".into(), qwen3_config(architecture))].into(),
                ..Default::default()
            };
            let select = |root: &str| {
                let options = Options::new();
                match root {
                    "hidden states" => Decoder::<host::Storage>::new(&checkpoint, options)
                        .map(|model| model.spec().architecture),
                    "a causal language model" => {
                        CausalLM::<host::Storage>::new(&checkpoint, options)
                            .map(|model| model.spec().architecture)
                    }
                    _ => Classifier::<host::Storage>::new(&checkpoint, options)
                        .map(|model| model.spec().architecture),
                }
            };
            for (root, served) in [
                ("hidden states", Output::Hidden),
                ("a causal language model", Output::Tokens),
                ("a sequence classifier", Output::Scores),
            ] {
                match select(root) {
                    Ok(selected) => {
                        assert_eq!(selected, architecture);
                        assert_eq!(output, served);
                    }
                    Err(Error::Unsupported { name, reason }) => {
                        assert_ne!(output, served);
                        assert_eq!(name, "kind");
                        assert_eq!(reason, format!("checkpoint does not serve {root}"));
                    }
                    Err(error) => panic!("{architecture} as {root}: {error}"),
                }
            }
        }
    }

    /// `Classifier::new` resolves `num_labels` from `classifier_from_token`, the shape
    /// of `score.weight`, `num_labels`, or `id2label`, refusing out-of-range counts.
    #[test]
    fn resolves_classifier_labels() {
        let open = |config: Value, score_shape: Option<&[usize]>| {
            let mut checkpoint = Checkpoint {
                configs: [("config.json".into(), config)].into(),
                ..Default::default()
            };
            if let Some(shape) = score_shape {
                let bytes = vec![0; shape.iter().product::<usize>() * 2];
                let score = Tensor::<host::Storage>::from_bytes(bytes, shape.to_vec(), Dtype::Bf16)
                    .unwrap();
                checkpoint.tensors.insert("score.weight".into(), score);
            }
            Classifier::<host::Storage>::new(&checkpoint, Options::new())
        };

        let mut reranker = qwen3_config("Qwen3ForSequenceClassification");
        reranker["classifier_from_token"] = json!(["no", "yes"]);
        reranker["is_original_qwen3_reranker"] = json!(true);
        assert_eq!(open(reranker, None).unwrap().spec().num_labels, 1);

        let mut raw_tokens = qwen3_config("Qwen3ForSequenceClassification");
        raw_tokens["classifier_from_token"] = json!(["a", "b", "c"]);
        assert_eq!(open(raw_tokens, None).unwrap().spec().num_labels, 3);

        let mut tensor_wins = qwen3_config("Qwen3ForSequenceClassification");
        tensor_wins["num_labels"] = json!(9);
        assert_eq!(
            open(tensor_wins, Some(&[5, 1024]))
                .unwrap()
                .spec()
                .num_labels,
            5
        );

        let mut explicit = qwen3_config("Qwen3ForSequenceClassification");
        explicit["num_labels"] = json!(4);
        assert_eq!(open(explicit, None).unwrap().spec().num_labels, 4);

        let mut mapped = qwen3_config("Qwen3ForSequenceClassification");
        mapped["id2label"] = json!({"0": "A", "1": "B", "2": "C"});
        assert_eq!(open(mapped, None).unwrap().spec().num_labels, 3);

        let mut bad_method = qwen3_config("Qwen3ForSequenceClassification");
        bad_method["classifier_from_token"] = json!(["a", "b", "c"]);
        bad_method["method"] = json!("from_2_way_softmax");
        assert!(matches!(
            open(bad_method, None),
            Err(Error::Unsupported { name, .. }) if name == "config.json:method"
        ));

        for bad in [0, 257] {
            let mut config = qwen3_config("Qwen3ForSequenceClassification");
            config["num_labels"] = json!(bad);
            assert!(matches!(
                open(config, None),
                Err(Error::Unsupported { name, .. }) if name == "config.json:num_labels"
            ));
        }

        assert!(matches!(
            open(qwen3_config("Qwen3ForSequenceClassification"), Some(&[5])),
            Err(Error::InvalidData { name, .. }) if name == "score.weight"
        ));
    }
}
