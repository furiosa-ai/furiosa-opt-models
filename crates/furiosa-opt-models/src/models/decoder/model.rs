//! The decoder root: a model of one [`Kind`] in one memory.

use super::metadata::Metadata;
use super::{Adapter, Cache, Entry, Input, Kind, Limits, Options, Sequence, Spec};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::checkpoint::config::common::{classifier::Tokens, quantization::QuantConfig};
use crate::checkpoint::load::quantization::online::Online;
use crate::models::{self, HostTensors, Parameters};
use crate::registry;
use crate::tensor::{Dtype, Memory, Tensor, device, host};
use furiosa_opt_kernels::models::decoder::COLUMNS;
use furiosa_opt_std::prelude::{Device, HbmBuffer};
use std::any::Any;
use std::borrow::{Borrow, BorrowMut};

/// A decoder root in memory `X` whose calls return `K` of each kept row.
pub type Model<const K: Kind, X = device::Dram> = models::Model<Decoding<K>, X>;

/// Base model root in memory `X`, whose calls return hidden values.
pub type Decoder<X = device::Dram> = Model<{ Kind::Hidden }, X>;

/// Causal language model root in memory `X`, whose calls return greedy token IDs.
pub type CausalLM<X = device::Dram> = Model<{ Kind::Tokens }, X>;

/// Sequence classifier root in memory `X`, whose calls return scores.
pub type Classifier<X = device::Dram> = Model<{ Kind::Scores }, X>;

impl<const K: Kind, X: Memory> Model<K, X> {
    /// Capabilities, topology and compiled limits of this model.
    pub fn spec(&self) -> &Spec {
        &self.kind.spec
    }

    /// Validate `checkpoint`, a PEFT LoRA checkpoint, as an adapter this model's calls run with; a
    /// model whose spec holds no adapter refuses it as unsupported.
    pub fn adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<host::Storage>, Error> {
        match self.kind.listed.ops.adapter {
            Some(stored) => stored(checkpoint),
            None => Err(Error::Unsupported {
                name: "adapters".into(),
                reason: "the decoder's projections take no adapter".into(),
            }),
        }
    }
}

impl<const K: Kind> Model<K, host::Storage> {
    /// Select and validate an implementation from `checkpoint`'s config and `options`, reading no
    /// parameters and opening no device; refuses a checkpoint of another root.
    pub fn new(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        let quantization = options.quantization;
        let quantized = Online::of(checkpoint, quantization)?;
        let mut listed = registry::select(registry::DECODERS, checkpoint, &options, quantization)?;
        if listed.ops.kind != K {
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
        let rows = |listed: &Entry| (listed.ops.limits)(options.batch_invariant).rows;
        while let (Some(asked), Some(wider)) = (options.rows, listed.ops.wider)
            && asked > rows(listed)
        {
            listed = wider;
        }
        let Limits {
            window,
            rows,
            prompt_slots,
            waves: _,
            cache,
            adapters,
            samples: _,
        } = (listed.ops.limits)(options.batch_invariant);
        let source = checkpoint.clone().unnest_language()?;
        let declared = source.config().get("vocab_size");
        let spec = Spec {
            architecture: listed.architecture,
            size: listed.size,
            precision: match quantized {
                Some(_) => Dtype::F8E4M3,
                None => QuantConfig::precision(checkpoint)?,
            },
            kv_cache: listed.ops.kv_cache,
            chips: listed.chips,
            window,
            rows,
            prompt_slots,
            cache,
            adapters,
            num_labels: match K {
                Kind::Hidden | Kind::Tokens => None,
                Kind::Scores => Some(Decoding::<K>::labels(checkpoint, listed.scope)?),
            },
            vocabulary: (declared.and_then(|tokens| tokens.as_u64()))
                .and_then(|tokens| usize::try_from(tokens).ok())
                .ok_or_else(|| Error::InvalidData {
                    name: "config.json:vocab_size".into(),
                    reason: "expected a token count".into(),
                })?,
        };
        if let Some(refusal) = options.refusal(&spec) {
            return Err(refusal);
        }
        let decoding = Decoding {
            spec,
            listed,
            batch_invariant: options.batch_invariant,
        };
        let parameters =
            Parameters::new(source, (listed.scope, quantization), listed.ops.parameters);
        let updated = (K == Kind::Scores).then_some(Decoding::updated as _);
        Ok(Self::from_kind(decoding, parameters, updated))
    }
}

impl<const K: Kind> Model<K, device::Dram> {
    /// Pack the call of `sequences` on `caches`, one for each cache of the root's `spec` in order,
    /// on the host alone; refuses sequences that break a rule of the call or that the decoder does
    /// not serve. They may hold more rows, prompts and adapters than one launch, and read what the
    /// ones before them write: the call then runs as several launches in their order.
    pub fn metadata(
        &self,
        sequences: &[Sequence],
        caches: &[impl Borrow<Cache>],
    ) -> Result<Metadata<host::Dram>, Error> {
        let caches: Vec<&Cache> = caches.iter().map(Borrow::borrow).collect();
        let Decoding {
            listed,
            batch_invariant,
            ..
        } = self.kind;
        let limits = (listed.ops.limits)(batch_invariant);
        Metadata::pack(sequences, &limits, &caches, |part, input, returned| {
            (listed.ops.pack)(part, input, returned, batch_invariant)
        })
    }

    /// Run the call `metadata` describes on `input`, which holds its sequences' rows in turn, and
    /// on the caches it was packed on. It returns what the root's [`Kind`] names of the kept rows
    /// once the device accepted the launches. It waits for no transfer, but for the last launch when
    /// that returns no row, as nothing else tells the caller when its cache writes end, and for
    /// token IDs whose range only their values tell (see [`Input`]). A decoder that waits for the
    /// launches of the call before it does so here, unless [`Self::settle`] did.
    pub fn forward(
        &self,
        device: &mut Device,
        input: &Input,
        metadata: &Metadata,
        caches: &mut [impl BorrowMut<Cache>],
    ) -> Result<Tensor, Error> {
        let forward = self.kind.listed.ops.forward;
        let output = self.call(
            device,
            input,
            metadata,
            caches,
            |device, parameters, ids, caches| forward(parameters, device, ids, metadata, caches),
        )?;
        if K == Kind::Tokens {
            output.set_end(Some(self.kind.spec.vocabulary));
        }
        Ok(output)
    }

    /// Start what the call that [`Self::forward`] would run on these arguments reads and no earlier
    /// launch writes, while the device runs those launches; refuses what `forward` would refuse. It
    /// does nothing for a decoder whose `forward` waits for no launch.
    pub fn prepare(
        &self,
        device: &mut Device,
        input: &Input,
        metadata: &Metadata,
        caches: &mut [impl BorrowMut<Cache>],
    ) -> Result<(), Error> {
        let ahead = self.kind.listed.ops.ahead;
        self.call(
            device,
            input,
            metadata,
            caches,
            |device, parameters, ids, caches| {
                ahead.map_or(Ok(()), |ahead| {
                    (ahead.prepare)(parameters, device, ids, metadata, caches)
                })
            },
        )
    }

    /// Wait for the launches of earlier calls that the next [`Self::forward`] would wait for. It
    /// takes no device, so other threads use the device meanwhile.
    pub async fn settle(&self) -> Result<(), Error> {
        match self.kind.listed.ops.ahead {
            Some(ahead) => (ahead.settle)(self.parameters.loaded()?).await,
            None => Ok(()),
        }
    }

    /// Takes one `step` of the call `metadata` describes on its loaded parameters, its token IDs and
    /// its caches; refuses arguments that do not fit one another or this root.
    fn call<T>(
        &self,
        device: &mut Device,
        input: &Input,
        metadata: &Metadata,
        caches: &mut [impl BorrowMut<Cache>],
        step: impl FnOnce(&mut Device, &dyn Any, &HbmBuffer, &mut [&mut Cache]) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let spec = &self.kind.spec;
        let held: Vec<&Cache> = caches.iter().map(Borrow::borrow).collect();
        Cache::check_all(&spec.cache, &held)?;
        if !held
            .iter()
            .map(|cache| cache.count())
            .eq(metadata.counts.iter().copied())
        {
            return Err(Error::InvalidInput(
                "the metadata was packed on caches of other sizes".into(),
            ));
        }
        if spec.adapters.is_none() && metadata.batches.iter().any(|own| !own.adapters.is_empty()) {
            return Err(Error::Unsupported {
                name: "metadata".into(),
                reason: "adapters are not served".into(),
            });
        }
        let ids = input.ids(&metadata.sequences)?;
        let parameters = self.parameters.loaded()?;
        if let Some(id) = ids.outside(device, spec.vocabulary)? {
            return Err(spec.refuse_token(id.into()));
        }
        let ids = ids.buffer();
        match caches {
            [only] => step(device, parameters, ids, &mut [only.borrow_mut()]),
            [first, second] => step(
                device,
                parameters,
                ids,
                &mut [first.borrow_mut(), second.borrow_mut()],
            ),
            more => {
                let mut more: Vec<&mut Cache> =
                    more.iter_mut().map(BorrowMut::borrow_mut).collect();
                step(device, parameters, ids, &mut more)
            }
        }
    }
}

/// What a decoder root holds beside its parameters.
#[derive(Clone, Debug)]
pub struct Decoding<const K: Kind> {
    spec: Spec,
    listed: &'static Entry,
    batch_invariant: bool,
}

impl<const K: Kind> Decoding<K> {
    /// A classifier's once `updates` replaced parameters: this one unless they hold another score
    /// head.
    fn updated(&self, updates: HostTensors<'_>) -> Result<Self, Error> {
        let mut updated = self.clone();
        let found = Self::score_labels(&updates.checkpoint()?, self.listed.scope)?;
        if let Some((name, count)) = found {
            updated.spec.num_labels = Some(Self::checked_labels(&name, count)?);
        }
        Ok(updated)
    }

    /// The label count of a score head: the rows its tokens or parameters select, else the one
    /// `source`'s config declares.
    fn labels(source: &Checkpoint, scope: &str) -> Result<usize, Error> {
        let config = source.config();
        let explicit = match Tokens::read(config)? {
            Some(tokens) => Some((Tokens::KEY.into(), tokens.labels())),
            None => Self::score_labels(source, scope)?,
        };
        let (name, count) = match explicit {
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
                        let count =
                            value.as_object().map(serde_json::Map::len).ok_or_else(|| {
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
        Self::checked_labels(&name, count)
    }

    /// The labels the score head under `scope` holds a row for, if `source` holds one.
    fn score_labels(source: &Checkpoint, scope: &str) -> Result<Option<(String, usize)>, Error> {
        let weight_name = match scope {
            "" => "score.weight".to_owned(),
            prefix => format!("{prefix}.score.weight"),
        };
        if let Some(stored) = source.tensors.get(&weight_name) {
            let shape = stored.shape();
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Quantization;
    use crate::models::decoder::adapters::SLOTS;
    use crate::models::decoder::{AdapterLimits, Ahead, Keep, Mask, Ops, Position, cache};
    use crate::models::parameters::typed;
    use crate::tensor::copy;
    use furiosa_opt_kernels::models::decoder::RANK;
    use furiosa_opt_std::prelude::Topology;
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::num::NonZeroUsize;
    use std::sync::Mutex;

    /// The adapters a call of a dense BF16 decoder may run.
    const ADAPTED: Option<AdapterLimits> = Some(AdapterLimits {
        slots: SLOTS,
        rank: RANK,
    });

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

    /// Each root opens the architectures of its own output and refuses the others.
    #[test]
    fn serves_one_output_each() {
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

    /// Labels come from tokens, the score head, then the config, as many as a head compiles.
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

    /// A config and options alone give the spec, or the refusal of an option the decoder lacks.
    #[test]
    fn reads_decoder_config() {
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
        assert!(decoder.spec().prompt_slots.is_some());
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
                .quantization(Quantization::Fp8Tensor)
                .batch_invariant(),
        )
        .unwrap();
        assert_eq!(quantized.spec().precision, Dtype::F8E4M3);
        assert_eq!(quantized.spec().adapters, None);
        assert_eq!(quantized.spec().prompt_slots, None);
        assert!(matches!(
            quantized.adapter(&peft),
            Err(Error::Unsupported { name, .. }) if name == "adapters"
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
                    .quantization(Quantization::Fp8Channel)
                    .adapters()
            ),
            Err(Error::Unsupported { name, .. }) if name == "adapters"
        ));
    }

    /// Token IDs are those the config's vocabulary counts, though the compiled table has more rows.
    #[test]
    fn takes_token_ids_of_the_vocabulary_alone() {
        let checkpoint = Checkpoint {
            configs: [("config.json".into(), qwen3_config("Qwen3ForCausalLM"))].into(),
            ..Default::default()
        };
        let decoder = CausalLM::<host::Storage>::new(&checkpoint, Options::new()).unwrap();
        let spec = decoder.spec();
        assert_eq!(spec.vocabulary, 151936);

        let tokens = spec.tokens([0, 151935]).unwrap();
        assert_eq!((tokens.dtype(), tokens.shape()), (Dtype::I32, &[2][..]));
        let bytes: Vec<u8> = [0i32, 151935].map(i32::to_le_bytes).concat();
        assert_eq!(tokens.bytes().unwrap(), bytes);

        let wrapped = (1 << 32) + 1;
        for id in [-1, 151936, i32::MAX.into(), wrapped, i64::MIN, i64::MAX] {
            assert!(
                matches!(
                    spec.tokens([0, id]),
                    Err(Error::InvalidInput(reason)) if reason.contains(&format!("token ID {id} "))
                ),
                "{id}"
            );
        }
    }

    /// A call refuses a token ID outside the vocabulary before a launch reads it, also one that the
    /// host never saw.
    #[tokio::test]
    async fn refuses_token_ids_outside_the_vocabulary() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let checkpoint = Checkpoint {
            configs: [("config.json".into(), qwen3_config("Qwen3ForCausalLM"))].into(),
            ..Default::default()
        };
        let kind = CausalLM::<host::Storage>::new(&checkpoint, Options::new())?.kind;
        let (spec, parameters) = (kind.spec.clone(), kind.listed.ops.parameters);
        // Parameters of no decoder's type, which a launch would fail to read.
        let decoder =
            CausalLM::<device::Dram>::from_kind(kind, Parameters::hold((), parameters), None);
        let mut cache = Cache::new(&mut device, &spec.cache[0], 1)?;
        let sequence = Sequence {
            len: NonZeroUsize::new(2).unwrap(),
            past: 0,
            cache: vec![cache::Table::Paged(vec![0])],
            position: Position::Sequential,
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter: None,
            sampling: None,
        };
        let metadata = decoder.metadata(&[sequence], &[&cache])?;
        let metadata = metadata.to_device(&mut device).await?;
        for id in [spec.vocabulary as i32, -1] {
            let bytes = [0, id].map(i32::to_le_bytes).concat();
            let stored = Tensor::<host::Storage>::from_bytes(bytes.clone(), vec![2], Dtype::I32)?;
            let known = stored.to_device(&mut device).await?;
            let untyped = Tensor::<host::Storage>::from_bytes(bytes, vec![8], Dtype::U8)?;
            let untyped = untyped.to_device(&mut device).await?;
            let mut unknown = Tensor::<device::Dram>::empty(&device, vec![2], Dtype::I32)?;
            copy(&mut device, [(&untyped, &mut unknown)])?.await?;
            for ids in [known, unknown] {
                let input = Input::Ids(ids);
                let prepared = decoder.prepare(&mut device, &input, &metadata, &mut [&mut cache]);
                let ran = decoder.forward(&mut device, &input, &metadata, &mut [&mut cache]);
                for refused in [prepared, ran.map(drop)] {
                    assert!(
                        matches!(&refused, Err(Error::InvalidInput(reason))
                            if reason.contains(&format!("token ID {id} "))),
                        "{refused:?}"
                    );
                }
            }
        }
        Ok(())
    }

    /// A root hands its decoder the call to prepare, waits for earlier launches without a device, and
    /// then runs the call; caches the call was not packed on reach none of them.
    #[tokio::test]
    async fn prepares_a_call_before_running_it() -> Result<(), Error> {
        /// Parameters that record the steps of a call.
        type Steps = Mutex<Vec<&'static str>>;

        fn take(parameters: &dyn Any, step: &'static str) {
            typed::<Steps>(parameters).lock().unwrap().push(step);
        }

        let checkpoint = Checkpoint {
            configs: [("config.json".into(), qwen3_config("Qwen3ForCausalLM"))].into(),
            ..Default::default()
        };
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let decoding = CausalLM::<host::Storage>::new(&checkpoint, Options::new())?.kind;
        let listed = Entry {
            ops: Ops {
                ahead: Some(Ahead {
                    prepare: |parameters, _, _, _, caches| {
                        assert_eq!(caches.len(), 1);
                        take(parameters, "prepare");
                        Ok(())
                    },
                    settle: |parameters| {
                        take(parameters, "settle");
                        Box::pin(async { Ok(()) })
                    },
                }),
                forward: |parameters, device, _, _, _| {
                    take(parameters, "forward");
                    Tensor::<device::Dram>::empty(device, vec![1], Dtype::I32)
                },
                ..decoding.listed.ops
            },
            ..*decoding.listed
        };
        let decoding = Decoding {
            listed: Box::leak(Box::new(listed)),
            ..decoding
        };
        let parameters = Parameters::hold(Steps::default(), decoding.listed.ops.parameters);
        let model = CausalLM::<device::Dram>::from_kind(decoding, parameters, None);
        let mut cache = |count| Cache::new(&mut device, &model.spec().cache[0], count);
        let (cache, other) = (cache(1)?, cache(2)?);
        let sequence = Sequence {
            len: NonZeroUsize::MIN,
            past: 0,
            cache: vec![cache::Table::Paged(vec![0])],
            position: Position::Sequential,
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter: None,
            sampling: None,
        };
        let ids = Tensor::<host::Storage>::from_bytes(vec![0; 4], vec![1], Dtype::I32)?;
        let input = Input::Ids(ids.to_device(&mut device).await?);
        let packed = model.metadata(&[sequence], &[&cache])?;
        let metadata = packed.to_device(&mut device).await?;
        let refused = model.prepare(&mut device, &input, &metadata, &mut [other]);
        assert!(matches!(refused, Err(Error::InvalidInput(_))));
        let mut caches = [cache];
        model.prepare(&mut device, &input, &metadata, &mut caches)?;
        model.settle().await?;
        model.forward(&mut device, &input, &metadata, &mut caches)?;
        let steps = typed::<Steps>(model.parameters.loaded()?).lock().unwrap();
        assert_eq!(*steps, ["prepare", "settle", "forward"]);
        Ok(())
    }

    /// A delta whose label count no head compiles is refused before a parameter changes.
    #[test]
    fn refuses_a_bad_label_count_before_overwriting() {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let listed = (registry::DECODERS.iter())
            .find(|listed| listed.ops.kind == Kind::Scores)
            .unwrap();
        let decoding = Decoding {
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
                vocabulary: 8,
            },
        };
        // Parameters of no decoder's type, which a delta that reached them would fail to write.
        let parameters = Parameters::hold((), listed.ops.parameters);
        let mut decoder =
            Classifier::<device::Dram>::from_kind(decoding, parameters, Some(Decoding::updated));
        let labels = COLUMNS + 1;
        let score =
            Tensor::<host::Storage>::from_bytes(vec![0; labels * 2], vec![labels, 1], Dtype::Bf16)
                .unwrap();
        let updates = BTreeMap::from([("score.weight".to_owned(), score)]);
        assert!(matches!(
            decoder.overwrite(&mut device, &updates),
            Err(Error::Unsupported { name, .. }) if name == "score.weight"
        ));
        assert_eq!(decoder.spec().num_labels, Some(2));
    }
}
