//! The decoder family's public roots, one for each [`Output`] a call returns: [`Decoder`] hidden
//! values, [`CausalLM`] token IDs and [`Classifier`] scores.

use super::{Adapter, Batch, Cache, Config, Options, Output, Served};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::{Hbm, Host, Storage, Tensor};
use furiosa_opt_std::prelude::{Device, HbmBuffer};
use std::fmt;

/// Declares a root over [`Served`] whose calls return `$output`: `$rows` of the kept rows.
macro_rules! root {
    ($(#[$doc:meta])* $name:ident, $output:expr, $rows:literal) => {
        $(#[$doc])*
        pub struct $name<M = Hbm>(Served<M>);

        impl<M> fmt::Debug for $name<M> {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter
                    .debug_struct(stringify!($name))
                    .field("memory", &self.0._memory)
                    .field("config", &self.0.config)
                    .finish_non_exhaustive()
            }
        }

        impl<M> $name<M> {
            /// Capabilities and compiled limits of this model.
            pub fn config(&self) -> &Config {
                &self.0.config
            }

            /// Validate `checkpoint`, a PEFT LoRA checkpoint, as an adapter this model's calls run
            /// with; a model whose limits hold no adapter refuses it as unsupported.
            pub fn adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<Storage>, Error> {
                self.0.backend.adapter(checkpoint)
            }
        }

        impl $name<Storage> {
            /// Select and validate an implementation from `checkpoint`'s config and `options`,
            /// reading no weights and opening no device; refuses a checkpoint of another root.
            pub fn from_checkpoint(
                checkpoint: &Checkpoint,
                options: Options,
            ) -> Result<Self, Error> {
                Served::from_checkpoint(checkpoint, options, $output).map(Self)
            }

            /// Stage this model's weights from its checkpoint into host memory.
            pub fn to_host(&self) -> Result<$name<Host>, Error> {
                self.0.to_host().map($name)
            }

            /// Load this model's weights from its checkpoint into HBM of `device`.
            pub fn to_hbm(&self, device: &mut Device) -> Result<$name<Hbm>, Error> {
                self.0.to_hbm(device).map($name)
            }
        }

        impl $name<Host> {
            /// Upload this model's host-staged weights into HBM of `device`.
            pub fn to_hbm(&self, device: &mut Device) -> Result<$name<Hbm>, Error> {
                self.0.to_hbm(device).map($name)
            }

            /// Build a new host model replacing leaves present in `delta` and sharing untouched
            /// leaves zero-copy.
            pub fn replace(&self, delta: &Checkpoint) -> Result<Self, Error> {
                self.0.replace(delta).map(Self)
            }

            /// Overwrite this host model atomically from `delta`.
            pub fn overwrite(&mut self, delta: &Checkpoint) -> Result<(), Error> {
                self.0.overwrite(delta)
            }
        }

        impl $name<Hbm> {
            /// Download this model's HBM weights into host memory.
            pub fn to_host(&self, device: &mut Device) -> Result<$name<Host>, Error> {
                self.0.to_host(device).map($name)
            }

            /// Build a new HBM model replacing leaves present in `delta` and aliasing untouched
            /// leaves zero-copy.
            pub fn replace(&self, device: &mut Device, delta: &Checkpoint) -> Result<Self, Error> {
                self.0.replace(device, delta).map(Self)
            }

            /// Overwrite this HBM model in place from `delta`, refusing shared aliases.
            pub fn overwrite(
                &mut self,
                device: &mut Device,
                delta: &Checkpoint,
            ) -> Result<(), Error> {
                self.0.overwrite(device, delta)
            }

            #[doc = concat!(
                "Run a flat [`Batch`] on `cache`, returning ",
                $rows,
                " of the kept rows once the device accepted the call."
            )]
            pub async fn forward(
                &self,
                device: &mut Device,
                cache: &Cache,
                batch: &Batch,
            ) -> Result<Tensor<HbmBuffer>, Error> {
                self.0.backend.forward(device, cache, batch).await
            }
        }
    };
}

root! {
    /// Base model root parameterized by memory ([`Storage`], [`Host`], or [`Hbm`]), whose calls
    /// return hidden values.
    Decoder, Output::Hidden, "the hidden values"
}

root! {
    /// Causal language model root parameterized by memory ([`Storage`], [`Host`], or [`Hbm`]),
    /// whose calls return greedy token IDs.
    CausalLM, Output::Tokens, "the token IDs"
}

root! {
    /// Sequence classifier root parameterized by memory ([`Storage`], [`Host`], or [`Hbm`]), whose
    /// calls return scores.
    Classifier, Output::Scores, "the scores"
}

impl<M> Classifier<M> {
    /// Labels each kept row is scored on.
    pub fn num_labels(&self) -> usize {
        self.config()
            .num_labels
            .unwrap_or_else(|| unreachable!("a score-output decoder holds its label count"))
    }
}

#[cfg(test)]
mod tests {
    use super::{CausalLM, Classifier, Decoder};
    use crate::Error;
    use crate::checkpoint::Checkpoint;
    use crate::model::decoder::{Options, Output};
    use crate::{Dtype, Hbm, Host, Storage, Tensor};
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
        assert_handle_traits::<(Decoder<Storage>, Decoder<Host>, Decoder<Hbm>)>();
        assert_handle_traits::<(CausalLM<Storage>, CausalLM<Host>, CausalLM<Hbm>)>();
        assert_handle_traits::<(Classifier<Storage>, Classifier<Host>, Classifier<Hbm>)>();

        for (architecture, output) in [
            ("Qwen3Model", Output::Hidden),
            ("Qwen3ForCausalLM", Output::Tokens),
            ("Qwen3ForSequenceClassification", Output::Scores),
        ] {
            let checkpoint = Checkpoint::default().with_config(qwen3_config(architecture));
            let config = |root: &str| {
                let options = Options::new();
                match root {
                    "hidden states" => Decoder::<Storage>::from_checkpoint(&checkpoint, options)
                        .map(|model| model.config().clone()),
                    "a causal language model" => {
                        CausalLM::<Storage>::from_checkpoint(&checkpoint, options)
                            .map(|model| model.config().clone())
                    }
                    _ => Classifier::<Storage>::from_checkpoint(&checkpoint, options)
                        .map(|model| model.config().clone()),
                }
            };
            for (root, served) in [
                ("hidden states", Output::Hidden),
                ("a causal language model", Output::Tokens),
                ("a sequence classifier", Output::Scores),
            ] {
                match config(root) {
                    Ok(config) => {
                        assert_eq!((config.architecture, config.output), (architecture, served));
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

    /// `Classifier::from_checkpoint` resolves `num_labels` from `classifier_from_token`, the shape
    /// of `score.weight`, `num_labels`, or `id2label`, refusing out-of-range counts.
    #[test]
    fn resolves_classifier_labels() {
        let open = |config: Value, score_shape: Option<&[usize]>| {
            let mut checkpoint = Checkpoint::default().with_config(config);
            if let Some(shape) = score_shape {
                let bytes = vec![0; shape.iter().product::<usize>() * 2];
                let score = Tensor::from_bytes(Dtype::Bf16, shape.to_vec(), bytes).unwrap();
                checkpoint.tensors.insert("score.weight".into(), score);
            }
            Classifier::<Storage>::from_checkpoint(&checkpoint, Options::new())
        };

        let mut reranker = qwen3_config("Qwen3ForSequenceClassification");
        reranker["classifier_from_token"] = json!(["no", "yes"]);
        reranker["is_original_qwen3_reranker"] = json!(true);
        assert_eq!(open(reranker, None).unwrap().num_labels(), 1);

        let mut raw_tokens = qwen3_config("Qwen3ForSequenceClassification");
        raw_tokens["classifier_from_token"] = json!(["a", "b", "c"]);
        assert_eq!(open(raw_tokens, None).unwrap().num_labels(), 3);

        let mut tensor_wins = qwen3_config("Qwen3ForSequenceClassification");
        tensor_wins["num_labels"] = json!(9);
        assert_eq!(open(tensor_wins, Some(&[5, 1024])).unwrap().num_labels(), 5);

        let mut explicit = qwen3_config("Qwen3ForSequenceClassification");
        explicit["num_labels"] = json!(4);
        assert_eq!(open(explicit, None).unwrap().num_labels(), 4);

        let mut mapped = qwen3_config("Qwen3ForSequenceClassification");
        mapped["id2label"] = json!({"0": "A", "1": "B", "2": "C"});
        assert_eq!(open(mapped, None).unwrap().num_labels(), 3);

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
