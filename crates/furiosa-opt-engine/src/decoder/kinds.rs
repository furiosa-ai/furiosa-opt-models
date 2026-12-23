//! Three-tier decoder roots: [`CausalLM`] serves token generation and [`Classifier`] serves
//! sequence scoring, each validating config in `Storage`, staging weights in `Host`, and
//! implementing [`AsyncModule`] in `Hbm`.

use super::{Batch, Cache, Config, Decoder, Options, Output, causal};
use crate::Tensor;
use crate::module::AsyncModule;
use crate::transfer::{Hbm, Host, Storage, Transfer};
use furiosa_opt_models::load::{Checkpoint, LoadError};
use furiosa_opt_std::prelude::Device;
use std::io;

/// Causal language model root parameterized by memory tier ([`Storage`], [`Host`], or [`Hbm`]).
pub struct CausalLM<M = Hbm> {
    decoder: Decoder<M>,
    config: Config,
}

impl<M> CausalLM<M> {
    /// Capabilities and compiled limits of this causal language model.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Underlying decoder root backing this causal language model.
    pub fn model(&self) -> &Decoder<M> {
        &self.decoder
    }
}

impl CausalLM<Storage> {
    /// Validate `checkpoint`'s causal language model configuration and `options` without opening a
    /// device, refusing non-causal decoders.
    pub fn open(checkpoint: &Checkpoint, options: Options) -> Result<Self, LoadError> {
        let decoder = Decoder::<Storage>::open(checkpoint, options)?;
        if decoder.output() != Output::Tokens {
            return Err(LoadError::Unsupported {
                name: "kind".into(),
                reason: "checkpoint does not serve a causal language model".into(),
            });
        }
        let config = decoder.config().clone();
        Ok(Self { decoder, config })
    }

    /// Stage this causal language model's weights from its checkpoint into host memory.
    pub fn to_host(&self) -> Result<CausalLM<Host>, LoadError> {
        Ok(CausalLM {
            decoder: self.decoder.to_host()?,
            config: self.config.clone(),
        })
    }

    /// Load this causal language model's weights from its checkpoint into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<CausalLM<Hbm>, LoadError> {
        Ok(CausalLM {
            decoder: self.decoder.to_hbm(device)?,
            config: self.config.clone(),
        })
    }
}

impl CausalLM<Host> {
    /// Upload this causal language model's host-staged weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<CausalLM<Hbm>, LoadError> {
        Transfer::transfer(self, device, Hbm)
    }

    /// Build a new host causal language model replacing leaves present in `delta` and sharing
    /// untouched leaves zero-copy.
    pub fn replace(&self, delta: &Checkpoint) -> Result<CausalLM<Host>, LoadError> {
        Ok(CausalLM {
            decoder: self.decoder.replace(delta)?,
            config: self.config.clone(),
        })
    }

    /// Overwrite this host causal language model in place from `delta`.
    pub fn overwrite(&mut self, delta: &Checkpoint) -> Result<(), LoadError> {
        self.decoder.overwrite(delta)
    }
}

impl Transfer<Hbm> for CausalLM<Host> {
    type Output = CausalLM<Hbm>;
    type Error = LoadError;

    fn transfer(&self, device: &mut Device, _: Hbm) -> Result<CausalLM<Hbm>, LoadError> {
        Ok(CausalLM {
            decoder: self.decoder.to_hbm(device)?,
            config: self.config.clone(),
        })
    }
}

impl CausalLM<Hbm> {
    /// Download this causal language model's HBM weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<CausalLM<Host>, LoadError> {
        Transfer::transfer(self, device, Host)
    }

    /// Build a new HBM causal language model replacing leaves present in `delta` and aliasing
    /// untouched leaves zero-copy.
    pub fn replace(
        &self,
        device: &mut Device,
        delta: &Checkpoint,
    ) -> Result<CausalLM<Hbm>, LoadError> {
        Ok(CausalLM {
            decoder: self.decoder.replace(device, delta)?,
            config: self.config.clone(),
        })
    }

    /// Overwrite this HBM causal language model in place from `delta`, refusing shared aliases.
    pub fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), LoadError> {
        self.decoder.overwrite(device, delta)
    }
}

impl Transfer<Host> for CausalLM<Hbm> {
    type Output = CausalLM<Host>;
    type Error = LoadError;

    fn transfer(&self, device: &mut Device, _: Host) -> Result<CausalLM<Host>, LoadError> {
        Ok(CausalLM {
            decoder: self.decoder.to_host(device)?,
            config: self.config.clone(),
        })
    }
}

impl<'b, 'c> AsyncModule<&'b Batch, (), &'c Cache> for CausalLM<Hbm> {
    type Output = causal::Output;

    async fn forward(
        &self,
        device: &mut Device,
        (): (),
        cache: &'c Cache,
        batch: &'b Batch,
    ) -> io::Result<causal::Output> {
        self.decoder
            .forward(device, cache, batch)
            .await
            .map(causal::Output::Tokens)
    }
}

/// Sequence classifier configuration types.
pub mod classifier {
    use crate::decoder::{self, cache::Spec};

    /// Capabilities, compiled limits, and label count of a [`super::Classifier`].
    #[non_exhaustive]
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Config {
        pub chips: usize,
        pub context: usize,
        pub tokens: usize,
        pub chunk: usize,
        pub shared: usize,
        pub positions: Option<usize>,
        pub overrides: Option<usize>,
        pub taps: Vec<usize>,
        pub cache: Spec,
        pub adapters: usize,
        pub num_labels: usize,
    }

    impl Config {
        pub(super) fn from_decoder(config: &decoder::Config, num_labels: usize) -> Self {
            Self {
                chips: config.chips,
                context: config.context,
                tokens: config.tokens,
                chunk: config.chunk,
                shared: config.shared,
                positions: config.positions,
                overrides: config.overrides,
                taps: config.taps.clone(),
                cache: config.cache.clone(),
                adapters: config.adapters,
                num_labels,
            }
        }
    }
}

/// Sequence classifier root parameterized by memory tier ([`Storage`], [`Host`], or [`Hbm`]).
pub struct Classifier<M = Hbm> {
    decoder: Decoder<M>,
    config: classifier::Config,
}

impl<M> Classifier<M> {
    /// Capabilities, compiled limits, and label count of this sequence classifier.
    pub fn config(&self) -> &classifier::Config {
        &self.config
    }

    /// Underlying decoder root backing this sequence classifier.
    pub fn model(&self) -> &Decoder<M> {
        &self.decoder
    }

    /// The score head's label count.
    pub fn num_labels(&self) -> usize {
        self.config.num_labels
    }
}

impl Classifier<Storage> {
    /// Validate `checkpoint`'s sequence classifier configuration and `options` without opening a
    /// device, refusing non-classifier decoders.
    pub fn open(checkpoint: &Checkpoint, options: Options) -> Result<Self, LoadError> {
        let decoder = Decoder::<Storage>::open(checkpoint, options)?;
        if decoder.output() != Output::Scores {
            return Err(LoadError::Unsupported {
                name: "kind".into(),
                reason: "checkpoint does not serve a sequence classifier".into(),
            });
        }
        let num_labels = decoder
            .num_labels()
            .expect("score-output decoder resolves num_labels at open");
        let config = classifier::Config::from_decoder(decoder.config(), num_labels);
        Ok(Self { decoder, config })
    }

    /// Stage this sequence classifier's weights from its checkpoint into host memory.
    pub fn to_host(&self) -> Result<Classifier<Host>, LoadError> {
        Ok(Classifier {
            decoder: self.decoder.to_host()?,
            config: self.config.clone(),
        })
    }

    /// Load this sequence classifier's weights from its checkpoint into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Classifier<Hbm>, LoadError> {
        Ok(Classifier {
            decoder: self.decoder.to_hbm(device)?,
            config: self.config.clone(),
        })
    }
}

impl Classifier<Host> {
    /// Upload this sequence classifier's host-staged weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Classifier<Hbm>, LoadError> {
        Transfer::transfer(self, device, Hbm)
    }

    /// Build a new host sequence classifier replacing leaves present in `delta` and sharing
    /// untouched leaves zero-copy.
    pub fn replace(&self, delta: &Checkpoint) -> Result<Classifier<Host>, LoadError> {
        let decoder = self.decoder.replace(delta)?;
        let num_labels = decoder.num_labels().unwrap_or(self.config.num_labels);
        let config = classifier::Config::from_decoder(decoder.config(), num_labels);
        Ok(Classifier { decoder, config })
    }

    /// Overwrite this host sequence classifier in place from `delta`.
    pub fn overwrite(&mut self, delta: &Checkpoint) -> Result<(), LoadError> {
        self.decoder.overwrite(delta)
    }
}

impl Transfer<Hbm> for Classifier<Host> {
    type Output = Classifier<Hbm>;
    type Error = LoadError;

    fn transfer(&self, device: &mut Device, _: Hbm) -> Result<Classifier<Hbm>, LoadError> {
        Ok(Classifier {
            decoder: self.decoder.to_hbm(device)?,
            config: self.config.clone(),
        })
    }
}

impl Classifier<Hbm> {
    /// Download this sequence classifier's HBM weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Classifier<Host>, LoadError> {
        Transfer::transfer(self, device, Host)
    }

    /// Build a new HBM sequence classifier replacing leaves present in `delta` and aliasing
    /// untouched leaves zero-copy.
    pub fn replace(
        &self,
        device: &mut Device,
        delta: &Checkpoint,
    ) -> Result<Classifier<Hbm>, LoadError> {
        let decoder = self.decoder.replace(device, delta)?;
        let num_labels = decoder.num_labels().unwrap_or(self.config.num_labels);
        let config = classifier::Config::from_decoder(decoder.config(), num_labels);
        Ok(Classifier { decoder, config })
    }

    /// Overwrite this HBM sequence classifier in place from `delta`, refusing shared aliases.
    pub fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), LoadError> {
        self.decoder.overwrite(device, delta)
    }
}

impl Transfer<Host> for Classifier<Hbm> {
    type Output = Classifier<Host>;
    type Error = LoadError;

    fn transfer(&self, device: &mut Device, _: Host) -> Result<Classifier<Host>, LoadError> {
        Ok(Classifier {
            decoder: self.decoder.to_host(device)?,
            config: self.config.clone(),
        })
    }
}

impl<'b, 'c> AsyncModule<&'b Batch, (), &'c Cache> for Classifier<Hbm> {
    type Output = Tensor<Hbm>;

    async fn forward(
        &self,
        device: &mut Device,
        (): (),
        cache: &'c Cache,
        batch: &'b Batch,
    ) -> io::Result<Tensor<Hbm>> {
        self.decoder.forward(device, cache, batch).await
    }
}

#[cfg(test)]
mod tests {
    use super::{CausalLM, Classifier};
    use crate::decoder::{Decoder, Options};
    use crate::transfer::{Hbm, Host, Storage};
    use furiosa_opt_models::load::{Checkpoint, LoadError};
    use serde_json::{Value, json};

    fn assert_send_sync<T: Send + Sync>() {}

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

    /// `CausalLM::open` accepts token-output decoders, caches config, and refuses hidden-state
    /// and sequence-classifier decoders without opening a device.
    #[test]
    fn opens_causal_lm() {
        assert_send_sync::<Decoder<Storage>>();
        assert_send_sync::<Decoder<Host>>();
        assert_send_sync::<Decoder<Hbm>>();
        assert_send_sync::<CausalLM<Storage>>();
        assert_send_sync::<CausalLM<Host>>();
        assert_send_sync::<CausalLM<Hbm>>();

        let empty = tempfile::tempdir().unwrap();
        let causal = Checkpoint::new(empty.path(), Some(qwen3_config("Qwen3ForCausalLM"))).unwrap();
        let model = CausalLM::<Storage>::open(&causal, Options::new()).unwrap();
        let expected = Decoder::<Storage>::open(&causal, Options::new()).unwrap();
        assert_eq!(model.config(), expected.config());
        assert_eq!(model.config().chips, 1);
        assert_eq!(model.model().architecture(), "Qwen3ForCausalLM");

        for architecture in ["Qwen3Model", "Qwen3ForSequenceClassification"] {
            let other = Checkpoint::new(empty.path(), Some(qwen3_config(architecture))).unwrap();
            assert!(matches!(
                CausalLM::<Storage>::open(&other, Options::new()),
                Err(LoadError::Unsupported { name, reason })
                    if name == "kind" && reason == "checkpoint does not serve a causal language model"
            ));
        }
    }

    /// `Classifier::open` accepts score-output decoders, caches config, and refuses causal and
    /// hidden-state decoders without opening a device.
    #[test]
    fn opens_classifier() {
        assert_send_sync::<Classifier<Storage>>();
        assert_send_sync::<Classifier<Host>>();
        assert_send_sync::<Classifier<Hbm>>();

        let empty = tempfile::tempdir().unwrap();
        let scorer = Checkpoint::new(
            empty.path(),
            Some(qwen3_config("Qwen3ForSequenceClassification")),
        )
        .unwrap();
        let model = Classifier::<Storage>::open(&scorer, Options::new()).unwrap();
        let expected = Decoder::<Storage>::open(&scorer, Options::new()).unwrap();
        assert_eq!(model.config().chips, expected.config().chips);
        assert_eq!(model.config().context, expected.config().context);
        assert_eq!(model.config().tokens, expected.config().tokens);
        assert_eq!(model.config().cache, expected.config().cache);
        assert_eq!(model.config().adapters, expected.config().adapters);
        assert_eq!(model.config().num_labels, 2);
        assert_eq!(model.num_labels(), 2);
        assert_eq!(expected.num_labels(), Some(2));
        assert_eq!(
            model.model().architecture(),
            "Qwen3ForSequenceClassification"
        );

        for architecture in ["Qwen3ForCausalLM", "Qwen3Model"] {
            let other = Checkpoint::new(empty.path(), Some(qwen3_config(architecture))).unwrap();
            assert!(matches!(
                Classifier::<Storage>::open(&other, Options::new()),
                Err(LoadError::Unsupported { name, reason })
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
            let mut checkpoint = Checkpoint::new(empty.path(), Some(config)).unwrap();
            if let Some(shape) = score_shape {
                let elems: usize = shape.iter().product();
                checkpoint
                    .insert(
                        "score.weight",
                        safetensors::Dtype::BF16,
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
        assert_eq!(open(reranker, None).unwrap().config().num_labels, 1);

        let mut raw_tokens = qwen3_config("Qwen3ForSequenceClassification");
        raw_tokens["classifier_from_token"] = json!(["a", "b", "c"]);
        assert_eq!(open(raw_tokens, None).unwrap().config().num_labels, 3);

        let mut tensor_wins = qwen3_config("Qwen3ForSequenceClassification");
        tensor_wins["num_labels"] = json!(9);
        assert_eq!(
            open(tensor_wins, Some(&[5, 1024]))
                .unwrap()
                .config()
                .num_labels,
            5
        );

        let mut explicit = qwen3_config("Qwen3ForSequenceClassification");
        explicit["num_labels"] = json!(4);
        assert_eq!(open(explicit, None).unwrap().config().num_labels, 4);

        let mut mapped = qwen3_config("Qwen3ForSequenceClassification");
        mapped["id2label"] = json!({"0": "A", "1": "B", "2": "C"});
        assert_eq!(open(mapped, None).unwrap().config().num_labels, 3);

        let mut bad_method = qwen3_config("Qwen3ForSequenceClassification");
        bad_method["classifier_from_token"] = json!(["a", "b", "c"]);
        bad_method["method"] = json!("from_2_way_softmax");
        assert!(matches!(
            open(bad_method, None),
            Err(LoadError::Unsupported { name, .. }) if name == "config.json:method"
        ));

        for bad in [0, 257] {
            let mut config = qwen3_config("Qwen3ForSequenceClassification");
            config["num_labels"] = json!(bad);
            assert!(matches!(
                open(config, None),
                Err(LoadError::Unsupported { name, .. }) if name == "config.json:num_labels"
            ));
        }

        assert!(matches!(
            open(qwen3_config("Qwen3ForSequenceClassification"), Some(&[5])),
            Err(LoadError::InvalidData { name, .. }) if name == "score.weight"
        ));
    }
}
