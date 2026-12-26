//! Decoder roots ([`Storage`], [`Host`], or [`Hbm`]): [`CausalLM`] serves token generation and
//! [`Classifier`] serves sequence scoring, each validating config in `Storage`, staging weights in
//! `Host`, and serving `forward` calls in `Hbm`.

use super::{Adapter, AdapterLoader, Batch, Cache, Config, Decoder, Options, Output};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::{Hbm, Host, Storage, Tensor};
use furiosa_opt_std::prelude::Device;
use std::fmt;

/// Causal language model root parameterized by memory ([`Storage`], [`Host`], or [`Hbm`]).
pub struct CausalLM<M = Hbm> {
    decoder: Decoder<M>,
}

impl<M> fmt::Debug for CausalLM<M> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CausalLM")
            .field("decoder", &self.decoder)
            .finish()
    }
}

impl<M> CausalLM<M> {
    /// Capabilities and compiled limits of this causal language model.
    pub fn config(&self) -> &Config {
        self.decoder.config()
    }

    /// Loader of the LoRA adapters this model's calls run with, or `None` for a model that runs
    /// none.
    pub fn adapters(&self) -> Option<AdapterLoader> {
        self.decoder.adapters()
    }

    /// Open `checkpoint` in `Storage` as a memory-typed LoRA adapter for this causal language
    /// model without opening a device.
    pub fn open_adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<Storage>, Error> {
        self.decoder.open_adapter(checkpoint)
    }

    /// Underlying decoder root backing this causal language model.
    pub fn model(&self) -> &Decoder<M> {
        &self.decoder
    }
}

impl CausalLM<Storage> {
    /// Validate `checkpoint`'s causal language model configuration and `options` without opening a
    /// device, refusing non-causal decoders.
    pub fn open(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        let decoder = Decoder::<Storage>::open(checkpoint, options)?;
        if decoder.config().output != Output::Tokens {
            return Err(Error::Unsupported {
                name: "kind".into(),
                reason: "checkpoint does not serve a causal language model".into(),
            });
        }
        Ok(Self { decoder })
    }

    /// Stage this causal language model's weights from its checkpoint into host memory.
    pub fn to_host(&self) -> Result<CausalLM<Host>, Error> {
        Ok(CausalLM {
            decoder: self.decoder.to_host()?,
        })
    }

    /// Load this causal language model's weights from its checkpoint into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<CausalLM<Hbm>, Error> {
        Ok(CausalLM {
            decoder: self.decoder.to_hbm(device)?,
        })
    }
}

impl CausalLM<Host> {
    /// Upload this causal language model's host-staged weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<CausalLM<Hbm>, Error> {
        Ok(CausalLM {
            decoder: self.decoder.to_hbm(device)?,
        })
    }

    /// Build a new host causal language model replacing leaves present in `delta` and sharing
    /// untouched leaves zero-copy.
    pub fn replace(&self, delta: &Checkpoint) -> Result<CausalLM<Host>, Error> {
        Ok(CausalLM {
            decoder: self.decoder.replace(delta)?,
        })
    }

    /// Overwrite this host causal language model in place from `delta`.
    pub fn overwrite(&mut self, delta: &Checkpoint) -> Result<(), Error> {
        self.decoder.overwrite(delta)
    }
}

impl CausalLM<Hbm> {
    /// Download this causal language model's HBM weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<CausalLM<Host>, Error> {
        Ok(CausalLM {
            decoder: self.decoder.to_host(device)?,
        })
    }

    /// Build a new HBM causal language model replacing leaves present in `delta` and aliasing
    /// untouched leaves zero-copy.
    pub fn replace(&self, device: &mut Device, delta: &Checkpoint) -> Result<CausalLM<Hbm>, Error> {
        Ok(CausalLM {
            decoder: self.decoder.replace(device, delta)?,
        })
    }

    /// Overwrite this HBM causal language model in place from `delta`, refusing shared aliases.
    pub fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), Error> {
        self.decoder.overwrite(device, delta)
    }

    /// Run a flat [`Batch`] on `cache`, returning the kept rows' token IDs.
    pub async fn forward(
        &self,
        device: &mut Device,
        cache: &Cache,
        batch: &Batch,
    ) -> Result<Tensor<Hbm>, Error> {
        self.decoder.forward(device, cache, batch).await
    }
}

/// Sequence classifier root parameterized by memory ([`Storage`], [`Host`], or [`Hbm`]).
pub struct Classifier<M = Hbm> {
    decoder: Decoder<M>,
}

impl<M> fmt::Debug for Classifier<M> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Classifier")
            .field("decoder", &self.decoder)
            .finish()
    }
}

impl<M> Classifier<M> {
    /// Capabilities and compiled limits of this sequence classifier.
    pub fn config(&self) -> &Config {
        self.decoder.config()
    }

    /// Labels each kept row is scored on.
    pub fn num_labels(&self) -> usize {
        self.config()
            .num_labels
            .unwrap_or_else(|| unreachable!("a score-output decoder holds its label count"))
    }

    /// Underlying decoder root backing this sequence classifier.
    pub fn model(&self) -> &Decoder<M> {
        &self.decoder
    }
}

impl Classifier<Storage> {
    /// Validate `checkpoint`'s sequence classifier configuration and `options` without opening a
    /// device, refusing non-classifier decoders.
    pub fn open(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        let decoder = Decoder::<Storage>::open(checkpoint, options)?;
        if decoder.config().output != Output::Scores {
            return Err(Error::Unsupported {
                name: "kind".into(),
                reason: "checkpoint does not serve a sequence classifier".into(),
            });
        }
        Ok(Self { decoder })
    }

    /// Stage this sequence classifier's weights from its checkpoint into host memory.
    pub fn to_host(&self) -> Result<Classifier<Host>, Error> {
        Ok(Classifier {
            decoder: self.decoder.to_host()?,
        })
    }

    /// Load this sequence classifier's weights from its checkpoint into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Classifier<Hbm>, Error> {
        Ok(Classifier {
            decoder: self.decoder.to_hbm(device)?,
        })
    }
}

impl Classifier<Host> {
    /// Upload this sequence classifier's host-staged weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Classifier<Hbm>, Error> {
        Ok(Classifier {
            decoder: self.decoder.to_hbm(device)?,
        })
    }

    /// Build a new host sequence classifier replacing leaves present in `delta` and sharing
    /// untouched leaves zero-copy.
    pub fn replace(&self, delta: &Checkpoint) -> Result<Classifier<Host>, Error> {
        Ok(Classifier {
            decoder: self.decoder.replace(delta)?,
        })
    }

    /// Overwrite this host sequence classifier in place from `delta`.
    pub fn overwrite(&mut self, delta: &Checkpoint) -> Result<(), Error> {
        self.decoder.overwrite(delta)
    }
}

impl Classifier<Hbm> {
    /// Download this sequence classifier's HBM weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Classifier<Host>, Error> {
        Ok(Classifier {
            decoder: self.decoder.to_host(device)?,
        })
    }

    /// Build a new HBM sequence classifier replacing leaves present in `delta` and aliasing
    /// untouched leaves zero-copy.
    pub fn replace(
        &self,
        device: &mut Device,
        delta: &Checkpoint,
    ) -> Result<Classifier<Hbm>, Error> {
        Ok(Classifier {
            decoder: self.decoder.replace(device, delta)?,
        })
    }

    /// Overwrite this HBM sequence classifier in place from `delta`, refusing shared aliases.
    pub fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), Error> {
        self.decoder.overwrite(device, delta)
    }

    /// Run a flat [`Batch`] on `cache`, returning each kept row's scores.
    pub async fn forward(
        &self,
        device: &mut Device,
        cache: &Cache,
        batch: &Batch,
    ) -> Result<Tensor<Hbm>, Error> {
        self.decoder.forward(device, cache, batch).await
    }
}

#[cfg(test)]
mod tests {
    use super::{CausalLM, Classifier};
    use crate::Error;
    use crate::checkpoint::Checkpoint;
    use crate::model::decoder::{Decoder, Options};
    use crate::{Hbm, Host, Storage};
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

    /// `CausalLM::open` accepts token-output decoders and refuses hidden-state
    /// and sequence-classifier decoders without opening a device.
    #[test]
    fn opens_causal_lm() {
        assert_handle_traits::<Decoder<Storage>>();
        assert_handle_traits::<Decoder<Host>>();
        assert_handle_traits::<Decoder<Hbm>>();
        assert_handle_traits::<CausalLM<Storage>>();
        assert_handle_traits::<CausalLM<Host>>();
        assert_handle_traits::<CausalLM<Hbm>>();

        let empty = tempfile::tempdir().unwrap();
        let causal =
            Checkpoint::open(empty.path(), Some(qwen3_config("Qwen3ForCausalLM"))).unwrap();
        let model = CausalLM::<Storage>::open(&causal, Options::new()).unwrap();
        let expected = Decoder::<Storage>::open(&causal, Options::new()).unwrap();
        assert_eq!(model.config(), expected.config());
        assert_eq!(model.config().chips, 1);
        let peft = Checkpoint::open(
            empty.path(),
            Some(json!({"peft_type": "LORA", "r": 4, "lora_alpha": 8})),
        )
        .unwrap();
        assert!(model.open_adapter(&peft).is_ok());
        assert!(model.adapters().unwrap().load(&peft).is_ok());
        assert_eq!(model.model().config().architecture, "Qwen3ForCausalLM");

        for architecture in ["Qwen3Model", "Qwen3ForSequenceClassification"] {
            let other = Checkpoint::open(empty.path(), Some(qwen3_config(architecture))).unwrap();
            assert!(matches!(
                CausalLM::<Storage>::open(&other, Options::new()),
                Err(Error::Unsupported { name, reason })
                    if name == "kind" && reason == "checkpoint does not serve a causal language model"
            ));
        }
    }

    /// `Classifier::open` accepts score-output decoders and refuses causal and
    /// hidden-state decoders without opening a device.
    #[test]
    fn opens_classifier() {
        assert_handle_traits::<Classifier<Storage>>();
        assert_handle_traits::<Classifier<Host>>();
        assert_handle_traits::<Classifier<Hbm>>();

        let empty = tempfile::tempdir().unwrap();
        let scorer = Checkpoint::open(
            empty.path(),
            Some(qwen3_config("Qwen3ForSequenceClassification")),
        )
        .unwrap();
        let model = Classifier::<Storage>::open(&scorer, Options::new()).unwrap();
        let expected = Decoder::<Storage>::open(&scorer, Options::new()).unwrap();
        assert_eq!(model.config(), expected.config());
        assert_eq!(model.num_labels(), 2);
        assert_eq!(
            model.model().config().architecture,
            "Qwen3ForSequenceClassification"
        );

        for architecture in ["Qwen3ForCausalLM", "Qwen3Model"] {
            let other = Checkpoint::open(empty.path(), Some(qwen3_config(architecture))).unwrap();
            assert!(matches!(
                Classifier::<Storage>::open(&other, Options::new()),
                Err(Error::Unsupported { name, reason })
                    if name == "kind" && reason == "checkpoint does not serve a sequence classifier"
            ));
        }
    }

    /// `Classifier::open` resolves `num_labels` in `Storage` from `classifier_from_token`,
    /// `score.weight` tensor shape, `num_labels`, or `id2label`, refusing out-of-range counts.
    #[test]
    fn resolves_classifier_labels() {
        let empty = tempfile::tempdir().unwrap();
        let open = |config: Value, score_shape: Option<&[usize]>| {
            let mut checkpoint = Checkpoint::open(empty.path(), Some(config)).unwrap();
            if let Some(shape) = score_shape {
                let elems: usize = shape.iter().product();
                checkpoint
                    .insert(
                        "score.weight",
                        crate::Dtype::Bf16,
                        shape,
                        vec![0; elems * 2],
                    )
                    .unwrap();
            }
            Classifier::<Storage>::open(&checkpoint, Options::new())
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
