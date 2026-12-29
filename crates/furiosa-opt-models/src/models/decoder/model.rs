//! The decoder root: a model of one [`Kind`] in one memory.

use super::launch::{Call, Calls, Constants, Root};
use super::metadata::{self, Metadata};
use super::{Adapter, Cache, Input, Kind, Limits, Options, Sequence, Spec};
use crate::Error;
use crate::checkpoint::{self, Checkpoint, View};
use crate::registry::{self, Candidate, erased::HostTensors};
use crate::tensor::{Dtype, Tensor, device, host};
use furiosa_opt_kernels::models::decoder::COLUMNS;
use furiosa_opt_std::prelude::Device;
use std::borrow::{Borrow, BorrowMut};
use std::fmt;
use std::marker::PhantomData;

/// A decoder root in memory `X` whose calls return `K` of each kept row.
pub struct Model<const K: Kind, X = device::Dram> {
    spec: Spec,
    listed: &'static Candidate<Options, Calls>,
    batch_invariant: bool,
    root: Root,
    /// What every launch reads alike, in the memory of the root's device; none in host memory.
    constants: Option<Constants>,
    _memory: PhantomData<X>,
}

/// Base model root in memory `X`, whose calls return hidden values.
pub type Decoder<X = device::Dram> = Model<{ Kind::Hidden }, X>;

/// Causal language model root in memory `X`, whose calls return greedy token IDs.
pub type CausalLM<X = device::Dram> = Model<{ Kind::Tokens }, X>;

/// Sequence classifier root in memory `X`, whose calls return scores.
pub type Classifier<X = device::Dram> = Model<{ Kind::Scores }, X>;

impl<const K: Kind, X> fmt::Debug for Model<K, X> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Model")
            .field("kind", &K)
            .field("memory", &self._memory)
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl<const K: Kind, X> Model<K, X> {
    /// Capabilities and compiled limits of this model.
    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    /// Validate `checkpoint`, a PEFT LoRA checkpoint, as an adapter this model's calls run with; a
    /// model whose spec holds no adapter refuses it as unsupported.
    pub fn adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<host::Storage>, Error> {
        (self.listed.calls.adapter)(checkpoint)
    }

    /// This model held by `root` in host memory.
    fn staged<N>(&self, spec: Spec, root: Root) -> Model<K, N> {
        Model {
            spec,
            listed: self.listed,
            batch_invariant: self.batch_invariant,
            root,
            constants: None,
            _memory: PhantomData,
        }
    }

    /// This model on `device`, beside what its launches read alike.
    fn placed(&self, device: &mut Device) -> Result<Model<K, device::Dram>, Error> {
        let constants = Some((self.listed.calls.constants)(device)?);
        Ok(Model {
            constants,
            ..self.staged(self.spec.clone(), self.root.to_device(device)?)
        })
    }

    /// The spec once `updates` replaced weights: this one unless they hold another score head.
    fn updated(&self, updates: HostTensors<'_>) -> Result<Spec, Error> {
        let mut spec = self.spec.clone();
        if let Some(num_labels) = &mut spec.num_labels {
            let found = updates.read(|source| score_labels(source, self.listed.scope))?;
            if let Some((name, count)) = found {
                *num_labels = checked_labels(&name, count)?;
            }
        }
        Ok(spec)
    }
}

impl<const K: Kind> Model<K, host::Storage> {
    /// Select and validate an implementation from `checkpoint`'s config and `options`, reading no
    /// weights and opening no device; refuses a checkpoint of another root.
    pub fn new(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        checkpoint::read_quantized(checkpoint.view(), options.quantization, |source| {
            let listed = registry::select(registry::DECODERS, source, &options)?;
            let calls = &listed.calls;
            if calls.kind != K {
                let served = match K {
                    Kind::Hidden => "hidden states",
                    Kind::Tokens => "a causal language model",
                    Kind::Scores => "a sequence classifier",
                };
                return Err(Error::Unsupported {
                    name: "kind".into(),
                    reason: format!("checkpoint does not serve {served}"),
                });
            }
            let Limits {
                window,
                rows,
                prompt_slots,
                cache,
                adapters,
            } = (calls.limits)(options.batch_invariant);
            let spec = Spec {
                architecture: listed.architecture,
                size: listed.size,
                precision: checkpoint::precision(source)?,
                kv_cache: Dtype::Bf16,
                chips: listed.chips,
                window,
                rows,
                prompt_slots,
                cache,
                adapters,
                num_labels: match K {
                    Kind::Hidden | Kind::Tokens => None,
                    Kind::Scores => Some(labels(source, listed.scope)?),
                },
            };
            if let Some(refusal) = options.refusal(&spec) {
                return Err(refusal);
            }
            Ok(Self {
                spec,
                listed,
                batch_invariant: options.batch_invariant,
                root: (calls.open)(checkpoint.clone(), listed.scope, options.quantization),
                constants: None,
                _memory: PhantomData,
            })
        })
    }

    /// Stage this model's weights from its checkpoint into host memory.
    pub fn to_host(&self) -> Result<Model<K, host::Dram>, Error> {
        Ok(self.staged(self.spec.clone(), self.root.to_host(None)?))
    }

    /// Load this model's weights from its checkpoint into the memory of `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Model<K, device::Dram>, Error> {
        self.placed(device)
    }
}

impl<const K: Kind> Model<K, host::Dram> {
    /// Upload this model's host-staged weights into the memory of `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Model<K, device::Dram>, Error> {
        self.placed(device)
    }

    /// Build a new host model from the tensors of `updates`, by their checkpoint names, sharing
    /// every other leaf zero-copy.
    pub fn replace<'a>(&self, updates: impl Into<HostTensors<'a>>) -> Result<Self, Error> {
        let updates = updates.into();
        let spec = self.updated(updates)?;
        Ok(self.staged(spec, self.root.replace(None, updates)?))
    }

    /// Overwrite this host model atomically with the tensors of `updates`.
    pub fn overwrite<'a>(&mut self, updates: impl Into<HostTensors<'a>>) -> Result<(), Error> {
        let updates = updates.into();
        let spec = self.updated(updates)?;
        self.root.overwrite(None, updates)?;
        self.spec = spec;
        Ok(())
    }
}

impl<const K: Kind> Model<K, device::Dram> {
    /// Download this model's weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Model<K, host::Dram>, Error> {
        Ok(self.staged(self.spec.clone(), self.root.to_host(Some(device))?))
    }

    /// Build a new device model from the tensors of `updates`, by their checkpoint names, aliasing
    /// every other leaf zero-copy.
    pub fn replace<'a>(
        &self,
        device: &mut Device,
        updates: impl Into<HostTensors<'a>>,
    ) -> Result<Self, Error> {
        let updates = updates.into();
        let spec = self.updated(updates)?;
        Ok(Self {
            constants: self.constants.clone(),
            ..self.staged(spec, self.root.replace(Some(device), updates)?)
        })
    }

    /// Overwrite this device model in place with the tensors of `updates`, refusing shared aliases.
    pub fn overwrite<'a>(
        &mut self,
        device: &mut Device,
        updates: impl Into<HostTensors<'a>>,
    ) -> Result<(), Error> {
        let updates = updates.into();
        let spec = self.updated(updates)?;
        self.root.overwrite(Some(device), updates)?;
        self.spec = spec;
        Ok(())
    }

    /// Pack the call of `sequences` on `caches`, one for each cache of the root's `spec` in order,
    /// on the host alone; refuses sequences that break a rule of the call or that the decoder does
    /// not serve.
    pub fn metadata(
        &self,
        sequences: &[Sequence],
        caches: &[impl Borrow<Cache>],
    ) -> Result<Metadata<host::Dram>, Error> {
        let caches: Vec<&Cache> = caches.iter().map(Borrow::borrow).collect();
        (self.listed.calls.pack)(sequences, &caches, self.batch_invariant)
    }

    /// Run the call `metadata` describes on `input`, which holds its sequences' rows in turn, and
    /// on the caches it was packed on. It returns what the root's [`Kind`] names of the kept rows
    /// once the device accepted the launch, and waits for no transfer.
    pub fn forward(
        &self,
        device: &mut Device,
        input: &Input,
        metadata: &Metadata,
        caches: &mut [impl BorrowMut<Cache>],
    ) -> Result<Tensor, Error> {
        let layout = metadata.layout();
        let held: Vec<&Cache> = caches.iter().map(Borrow::borrow).collect();
        metadata::fit(&self.spec.cache, &held)?;
        if !held
            .iter()
            .map(|cache| cache.count())
            .eq(layout.counts.iter().copied())
        {
            return Err(Error::InvalidInput(
                "the metadata was packed on caches of other sizes".into(),
            ));
        }
        if self.spec.adapters.is_none() && !layout.adapters.is_empty() {
            return Err(Error::Unsupported {
                name: "metadata".into(),
                reason: "adapters are not served".into(),
            });
        }
        let Some(constants) = &self.constants else {
            unreachable!("a root on a device holds its launches' constants")
        };
        let call = Call {
            tokens: metadata.tokens(device, input)?,
            metadata,
            caches: caches.iter_mut().map(BorrowMut::borrow_mut).collect(),
            constants,
        };
        self.root.forward(device, call)
    }
}

/// `count` labels, refused under `name` unless a head compiles a column for each.
fn checked_labels(name: &str, count: usize) -> Result<usize, Error> {
    if !(1..=COLUMNS).contains(&count) {
        return Err(Error::Unsupported {
            name: name.into(),
            reason: format!("{count} labels, a head compiles 1 to {COLUMNS}"),
        });
    }
    Ok(count)
}

/// The labels of the score head under `scope` as its tokens or its weights select them, with what
/// says so; none when only the config may declare them.
fn explicit_labels(source: View<'_>, scope: &str) -> Result<Option<(String, usize)>, Error> {
    let config = source.config();
    let invalid = |name: &str, reason: String| Error::InvalidData {
        name: name.into(),
        reason,
    };
    if let Some(tokens) = config.get("classifier_from_token") {
        let key = "config.json:classifier_from_token";
        let tokens = tokens
            .as_array()
            .ok_or_else(|| invalid(key, format!("{tokens} is no list of tokens")))?;
        for token in tokens {
            if token.as_str().is_none() {
                return Err(invalid(key, format!("{token} is no token")));
            }
        }
        let original = config["is_original_qwen3_reranker"].as_bool() == Some(true);
        let method = match config["method"].as_str() {
            Some(method) => method,
            None if original => "from_2_way_softmax",
            None => "no_post_processing",
        };
        let count = match (method, tokens.len()) {
            ("no_post_processing", count) => count,
            ("from_2_way_softmax", 2) => 1,
            (method, count) => {
                return Err(Error::Unsupported {
                    name: "config.json:method".into(),
                    reason: format!("{method} of {count} tokens"),
                });
            }
        };
        return Ok(Some((key.into(), count)));
    }
    score_labels(source, scope)
}

/// The labels the score head under `scope` holds a row for, if `source` holds one.
fn score_labels(source: View<'_>, scope: &str) -> Result<Option<(String, usize)>, Error> {
    let weight_name = match scope {
        "" => "score.weight".to_owned(),
        prefix => format!("{prefix}.score.weight"),
    };
    if let Some((_, shape)) = source.header(&weight_name) {
        let &[rows, _] = shape else {
            return Err(Error::InvalidData {
                name: weight_name,
                reason: format!("shape {shape:?}, expected 2D score weight"),
            });
        };
        return Ok(Some((weight_name, rows)));
    }
    Ok(None)
}

/// The label count of a score head: the rows its tokens or weights select, else the one `source`'s
/// config declares.
fn labels(source: View<'_>, scope: &str) -> Result<usize, Error> {
    let config = source.config();
    let (name, count) = match explicit_labels(source, scope)? {
        Some(found) => found,
        None => match config.get("num_labels") {
            Some(value) if !value.is_null() => {
                let count = value
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| Error::InvalidData {
                        name: "config.json:num_labels".into(),
                        reason: format!("{value} is no label count"),
                    })?;
                ("config.json:num_labels".into(), count)
            }
            _ => match config.get("id2label") {
                Some(value) if !value.is_null() => {
                    let count = value.as_object().map(serde_json::Map::len).ok_or_else(|| {
                        Error::InvalidData {
                            name: "config.json:id2label".into(),
                            reason: format!("{value} is no label map"),
                        }
                    })?;
                    ("config.json:id2label".into(), count)
                }
                _ => ("config.json:num_labels".into(), 2),
            },
        },
    };
    checked_labels(&name, count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Quantization;
    use crate::models::decoder::adapters::SLOTS;
    use crate::models::decoder::{AdapterLimits, cache};
    use crate::registry::erased::Erased;
    use furiosa_opt_kernels::models::decoder::RANK;
    use furiosa_opt_std::prelude::Topology;
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::fmt::Debug;

    /// The adapters a call of a dense BF16 decoder may run.
    const ADAPTED: Option<AdapterLimits> = Some(AdapterLimits {
        slots: SLOTS,
        rank: RANK,
    });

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
            ("Qwen3Model", Kind::Hidden),
            ("Qwen3ForCausalLM", Kind::Tokens),
            ("Qwen3ForSequenceClassification", Kind::Scores),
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
                ("hidden states", Kind::Hidden),
                ("a causal language model", Kind::Tokens),
                ("a sequence classifier", Kind::Scores),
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
        assert_eq!(open(reranker, None).unwrap().spec().num_labels, Some(1));

        let mut raw_tokens = qwen3_config("Qwen3ForSequenceClassification");
        raw_tokens["classifier_from_token"] = json!(["a", "b", "c"]);
        assert_eq!(open(raw_tokens, None).unwrap().spec().num_labels, Some(3));

        let mut tensor_wins = qwen3_config("Qwen3ForSequenceClassification");
        tensor_wins["num_labels"] = json!(9);
        assert_eq!(
            open(tensor_wins, Some(&[5, 1024]))
                .unwrap()
                .spec()
                .num_labels,
            Some(5)
        );

        let mut explicit = qwen3_config("Qwen3ForSequenceClassification");
        explicit["num_labels"] = json!(4);
        assert_eq!(open(explicit, None).unwrap().spec().num_labels, Some(4));

        let mut mapped = qwen3_config("Qwen3ForSequenceClassification");
        mapped["id2label"] = json!({"0": "A", "1": "B", "2": "C"});
        assert_eq!(open(mapped, None).unwrap().spec().num_labels, Some(3));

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

    /// A stateless decoder resolves its implementation, precision, limits, and option refusals
    /// from config alone without opening a device.
    #[test]
    fn constructs_stateless_decoder_without_a_device() {
        let checkpoint = Checkpoint {
            configs: [("config.json".into(), qwen3_config("Qwen3ForCausalLM"))].into(),
            ..Default::default()
        };

        let decoder = CausalLM::<host::Storage>::new(&checkpoint, Options::new()).unwrap();
        assert_eq!(decoder.spec().architecture, "Qwen3ForCausalLM");
        assert_eq!(decoder.spec().size, "0.6B");
        assert_eq!(decoder.spec().precision, Dtype::Bf16);
        assert_eq!(decoder.spec().kv_cache, Dtype::Bf16);
        assert_eq!(decoder.spec().chips, 1);
        assert_eq!(decoder.spec().adapters, ADAPTED);
        let [cache] = decoder.spec().cache.as_slice() else {
            panic!("a dense decoder lists one cache");
        };
        assert!(matches!(cache, cache::Spec::Paged { .. }));
        assert!(cache.layers().iter().copied().eq(0..28));

        let peft = Checkpoint {
            configs: [(
                "adapter_config.json".into(),
                json!({"peft_type": "LORA", "r": 4, "lora_alpha": 8}),
            )]
            .into(),
            ..Default::default()
        };
        assert!(decoder.adapter(&peft).is_ok());

        let quantized = CausalLM::<host::Storage>::new(
            &checkpoint,
            Options::new()
                .quantization(Quantization::Fp8PerTensor)
                .batch_invariant(),
        )
        .unwrap();
        assert_eq!(quantized.spec().precision, Dtype::F8E4M3);
        assert_eq!(quantized.spec().adapters, None);
        assert!(matches!(
            quantized.adapter(&peft),
            Err(Error::Unsupported { name, .. }) if name == "adapters"
        ));

        assert!(matches!(
            CausalLM::<host::Storage>::new(&checkpoint, Options::new().chips(0)),
            Err(Error::InvalidInput(reason)) if reason.starts_with("chips: ")
        ));
        assert!(matches!(
            CausalLM::<host::Storage>::new(&checkpoint, Options::new().chips(2)),
            Err(Error::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            CausalLM::<host::Storage>::new(
                &checkpoint,
                Options::new().kv_cache(Dtype::F8E4M3)
            ),
            Err(Error::Unsupported { name, .. }) if name == "kv_cache"
        ));
        assert!(matches!(
            CausalLM::<host::Storage>::new(
                &checkpoint,
                Options::new()
                    .quantization(Quantization::Fp8PerChannel)
                    .adapters()
            ),
            Err(Error::Unsupported { name, .. }) if name == "adapters"
        ));
    }

    /// A root's `spec` reports the compiled topology and the adapters it serves.
    #[test]
    fn reports_decoder_spec() {
        let checkpoint = Checkpoint {
            configs: [("config.json".into(), qwen3_config("Qwen3ForCausalLM"))].into(),
            ..Default::default()
        };

        let decoder = CausalLM::<host::Storage>::new(&checkpoint, Options::new()).unwrap();
        let spec = decoder.spec();
        assert_eq!(spec.chips, 1);
        assert_eq!(spec.adapters, ADAPTED);
        assert!(spec.prompt_slots.is_some());

        let fixed = CausalLM::<host::Storage>::new(
            &checkpoint,
            Options::new()
                .quantization(Quantization::Fp8PerTensor)
                .batch_invariant(),
        )
        .unwrap();
        assert_eq!(fixed.spec().adapters, None);
        assert_eq!(fixed.spec().prompt_slots, None);
    }

    /// A delta whose label count no head compiles is refused before any loaded weight changes.
    #[test]
    fn refuses_a_bad_label_count_before_overwriting() {
        struct Untouched;

        impl Erased<Call<'static>, Tensor> for Untouched {
            fn to_host(&self, _: Option<&mut Device>) -> Result<Root, Error> {
                unreachable!("no weight is staged")
            }

            fn to_device(&self, _: &mut Device) -> Result<Root, Error> {
                unreachable!("no weight is loaded")
            }

            fn replace(&self, _: Option<&mut Device>, _: HostTensors<'_>) -> Result<Root, Error> {
                unreachable!("no weight is replaced")
            }

            fn overwrite(
                &mut self,
                _: Option<&mut Device>,
                _: HostTensors<'_>,
            ) -> Result<(), Error> {
                panic!("the refused delta reached the loaded weights")
            }

            fn forward<'a>(&'a self, _: &'a mut Device, _: Call<'a>) -> Result<Tensor, Error> {
                unreachable!("no call is launched")
            }
        }

        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let listed = (registry::DECODERS.iter())
            .find(|listed| listed.calls.kind == Kind::Scores)
            .unwrap();
        let mut decoder = Classifier::<device::Dram> {
            listed,
            batch_invariant: false,
            spec: Spec {
                architecture: "Qwen3ForSequenceClassification",
                size: "8B",
                precision: Dtype::Bf16,
                kv_cache: Dtype::Bf16,
                chips: 1,
                window: 64,
                rows: 16,
                prompt_slots: None,
                cache: Vec::new(),
                adapters: None,
                num_labels: Some(2),
            },
            root: Box::new(Untouched),
            constants: None,
            _memory: PhantomData,
        };
        let labels = COLUMNS + 1;
        let score =
            Tensor::<host::Storage>::from_bytes(vec![0; labels * 2], vec![labels, 1], Dtype::Bf16)
                .unwrap();
        let updates = BTreeMap::from([("score.weight".to_owned(), score)]);
        assert!(matches!(
            decoder.overwrite(&mut device, &updates),
            Err(Error::Unsupported { name, .. }) if name == "score.weight"
        ));
        assert_eq!(decoder.spec.num_labels, Some(2));
    }
}
