//! Qwen3 in BF16 with LoRA adapters through the engine's Rust API: PEFT checkpoints loaded as
//! adapters and run beside rows without one, against the base model with each adapter merged into
//! its weights; and a load for adapters of a line that runs none, refused from its config.

#![feature(adt_const_params, unsized_const_params)]

use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use furiosa_opt_engine::decoder::{
    self, Cache, Decoder, Instance, Keep, Limits, Output, Request, Rows, Served,
};
use furiosa_opt_engine::{Checkpoint, Hbm, Load, LoadError, LoadOptions, Tiling};
use furiosa_opt_models::load::Context;
use furiosa_opt_models::models::decoder::attention::qwen3;
use furiosa_opt_models::models::decoder::{form, launch};
use furiosa_opt_std::prelude::{Broadcast, Device, HbmBuffer, HostBufferSlice, Topology, bf16, m};
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use serde_json::{Value, json};

/// The hub revisions of Qwen/Qwen3-0.6B and of the block-scaled E4M3 Qwen3-8B these tests read.
const REVISION: &str = "c1899de289a04d12100db370d81485cdf75e47ca";
const BLOCK_SCALED: &str = "6124ba90c39c8e2299ddd57f4b4f0df5845480c8";

/// A Qwen3-0.6B adapter tree, type-erased for the framework API.
type Adapter = decoder::Adapter;

/// Qwen3-0.6B's base model, which returns the kept rows' hidden values.
type Base = launch::Base<qwen3::Size<"0.6B">, form::Affine>;

/// Qwen3-0.6B's causal model, whose base model a test serves.
type Causal = launch::Model<qwen3::Size<"0.6B">, form::Affine>;

const HIDDEN: usize = 1024;

/// A downstream decoder can build its loader from the public typed factory.
struct ExternalAdapterDecoder;

impl Decoder for ExternalAdapterDecoder {
    const OUTPUT: Output = Output::Tokens;
    const ADAPTERS: usize = decoder::SLOTS;
    type Output = Rows<i32, m![1]>;
    type Layers = ();
    type Adapter = launch::Adapter<qwen3::Size<"0.6B">, Hbm>;

    fn limits(&self, _: Tiling) -> Limits {
        unreachable!("the downstream decoder is a compile-time API oracle")
    }

    fn layers(_: &[furiosa_opt_std::prelude::HbmBuffer]) -> std::io::Result<Self::Layers> {
        unreachable!("the downstream decoder is a compile-time API oracle")
    }

    fn adapters() -> Option<decoder::Loader<Self::Adapter>> {
        Some(decoder::Loader::<Self::Adapter>::of_with::<
            launch::Adapter<qwen3::Size<"0.6B">, furiosa_opt_models::modules::lora::Staged>,
        >(furiosa_opt_models::modules::lora::prepare))
    }

    async fn call(
        &self,
        _: &mut Device,
        _: &mut Self::Layers,
        _: decoder::Batch<'_, Self::Adapter>,
        _: Tiling,
    ) -> std::io::Result<Self::Output> {
        unreachable!("the downstream decoder is a compile-time API oracle")
    }
}

/// A decoder that exposes a larger Qwen3 loader through the erased serving boundary.
struct LargerAdapterDecoder;

impl Decoder for LargerAdapterDecoder {
    const OUTPUT: Output = Output::Tokens;
    const ADAPTERS: usize = decoder::SLOTS;
    type Output = Rows<i32, m![1]>;
    type Layers = ();
    type Adapter = launch::Adapter<qwen3::Size<"1.7B">, Hbm>;

    fn limits(&self, _: Tiling) -> Limits {
        unreachable!("the foreign decoder is used only to stage a host adapter")
    }

    fn layers(_: &[HbmBuffer]) -> std::io::Result<Self::Layers> {
        unreachable!("the foreign decoder does not run calls")
    }

    fn adapters() -> Option<decoder::Loader<Self::Adapter>> {
        Some(decoder::Loader::<Self::Adapter>::of::<
            launch::Adapter<qwen3::Size<"1.7B">, furiosa_opt_models::modules::lora::Staged>,
        >())
    }

    async fn call(
        &self,
        _: &mut Device,
        _: &mut Self::Layers,
        _: decoder::Batch<'_, Self::Adapter>,
        _: Tiling,
    ) -> std::io::Result<Self::Output> {
        unreachable!("the foreign decoder does not run calls")
    }
}

#[test]
fn downstream_decoder_can_build_its_adapter_loader() {
    assert!(ExternalAdapterDecoder::adapters().is_some());
}

/// Host staging reports every missing factor across the packed Q, K and V modules.
#[test]
fn refuses_incomplete_packed_qkv_factors_together() {
    let directory = tempfile::tempdir().unwrap();
    let config = json!({"peft_type": "LORA", "r": 4, "lora_alpha": 8});
    std::fs::write(
        directory.path().join("adapter_config.json"),
        config.to_string(),
    )
    .unwrap();
    let modules = [
        ("q_proj", "lora_A", vec![4, HIDDEN], 4 * HIDDEN),
        ("k_proj", "lora_B", vec![1024, 4], 1024 * 4),
        ("v_proj", "lora_A", vec![4, HIDDEN], 4 * HIDDEN),
    ];
    let tensors: Vec<_> = modules
        .iter()
        .map(|(module, factor, shape, count)| {
            let name =
                format!("base_model.model.model.layers.24.self_attn.{module}.{factor}.weight");
            let bytes = std::iter::repeat_n(0.0_f32, *count)
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>();
            (name, shape.clone(), bytes)
        })
        .collect();
    let views = tensors
        .iter()
        .map(|(name, shape, bytes)| {
            (
                name.as_str(),
                TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    safetensors::serialize_to_file(
        views,
        &None,
        &directory.path().join("adapter_model.safetensors"),
    )
    .unwrap();
    let checkpoint = Checkpoint::new(directory.path(), Some(config)).unwrap();
    let loader = ExternalAdapterDecoder::adapters().unwrap();

    let error = match loader.stage(&checkpoint) {
        Err(error) => error,
        Ok(_) => panic!("incomplete packed factors must be refused during staging"),
    };
    match error {
        LoadError::Missing(mut names) => {
            names.sort_unstable();
            let mut expected = [
                "base_model.model.model.layers.24.self_attn.k_proj.lora_A.weight",
                "base_model.model.model.layers.24.self_attn.q_proj.lora_B.weight",
                "base_model.model.model.layers.24.self_attn.v_proj.lora_B.weight",
            ]
            .map(str::to_owned);
            expected.sort_unstable();
            assert_eq!(names, expected);
        }
        other => panic!("incomplete packed factors: {other:?}"),
    }
}

/// Model-owned host preparation refuses unsupported PEFT features without opening a device.
#[test]
fn refuses_dora_during_host_staging() {
    let loader = ExternalAdapterDecoder::adapters().unwrap();
    let [mut refused, _] = pefts();
    refused.config["use_dora"] = json!(true);
    let directory = tempfile::tempdir().unwrap();

    let error = match loader.stage(&refused.save(directory.path())) {
        Err(error) => error,
        Ok(_) => panic!("DoRA must be refused during host staging"),
    };
    assert!(
        matches!(
            &error,
            LoadError::Unsupported { name, .. } if name == "adapter_config.json:use_dora"
        ),
        "{error:?}"
    );
}

/// The layers the test adapters update: the last four. BF16 rounding of the merged weights and
/// of the update differ, and 28 layers amplify that at a prompt's first position to the size of
/// the update itself; four layers keep it small, and other layers hold zero terms.
const ADAPTED: std::ops::Range<usize> = 24..28;

/// Each module an adapter may update, by its path in a layer, with its outputs and inputs: the
/// query, key, value and output projections and the feed-forward's gate, up and down projections.
const MODULES: [(&str, usize, usize); 7] = [
    ("self_attn.q_proj", 2048, HIDDEN),
    ("self_attn.k_proj", 1024, HIDDEN),
    ("self_attn.v_proj", 1024, HIDDEN),
    ("self_attn.o_proj", HIDDEN, 2048),
    ("mlp.gate_proj", 3072, HIDDEN),
    ("mlp.up_proj", 3072, HIDDEN),
    ("mlp.down_proj", HIDDEN, 3072),
];

/// The adapted projection dimensions of Qwen3-1.7B, whose host adapter is another erased type.
const LARGE_MODULES: [(&str, usize, usize); 7] = [
    ("self_attn.q_proj", 2048, 2048),
    ("self_attn.k_proj", 1024, 2048),
    ("self_attn.v_proj", 1024, 2048),
    ("self_attn.o_proj", 2048, 2048),
    ("mlp.gate_proj", 6144, 2048),
    ("mlp.up_proj", 6144, 2048),
    ("mlp.down_proj", 2048, 6144),
];

/// Three prompts: two of five tokens, the first of which runs with no adapter, and one of one
/// token, whose row a call lays out before the others'; the last two run with an adapter each.
const PROMPTS: [&[i32]; 3] = [
    &[641, 1235, 25, 16246, 264],
    &[3838, 374, 279, 6722, 315],
    &[3482],
];

/// The checkpoint directory of `model` at `revision`, its files that `include` matches, fetched
/// into the hub cache once.
fn snapshot(model: &str, revision: &str, include: &[&str]) -> PathBuf {
    let mut command = Command::new("uvx");
    command.args(["--from", "huggingface-hub", "hf", "download"]);
    command.args([model, "--revision", revision, "--quiet"]);
    for pattern in include {
        command.args(["--include", pattern]);
    }
    let output = command
        .stderr(Stdio::inherit())
        .output()
        .expect("uvx fetches the test checkpoint");
    assert!(output.status.success(), "the {model} download failed");
    String::from_utf8(output.stdout).unwrap().trim().into()
}

/// Pseudo-random values in `[-1, 1)` times `scale`.
fn values(count: usize, mut state: u64, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale
        })
        .collect()
}

/// A PEFT adapter of rank `rank` updating the modules `targets` of the `ADAPTED` layers: its
/// factors by module name, `lora_A` `[rank, inputs]` and `lora_B` `[outputs, rank]` in FP32, and
/// its scale.
struct Peft {
    config: Value,
    factors: Vec<(String, [Vec<f32>; 2])>,
    scale: f32,
}

impl Peft {
    fn new(seed: u64, rank: usize, alpha: f32, rslora: bool, targets: &[&str]) -> Self {
        Self::for_model(seed, rank, alpha, rslora, targets, &MODULES, ADAPTED)
    }

    /// Build factors for a model with projection dimensions `modules` and adapted layers `layers`.
    fn for_model(
        seed: u64,
        rank: usize,
        alpha: f32,
        rslora: bool,
        targets: &[&str],
        modules: &[(&str, usize, usize)],
        layers: std::ops::Range<usize>,
    ) -> Self {
        let factors = layers
            .flat_map(|layer| {
                modules
                    .iter()
                    .enumerate()
                    .filter(|(_, (path, ..))| {
                        path.split_once('.')
                            .is_some_and(|(_, module)| targets.contains(&module))
                    })
                    .map(move |(at, &(path, outputs, inputs))| {
                        let seed = seed + 97 * layer as u64 + 7919 * at as u64;
                        let a = values(rank * inputs, seed, 1.0 / (inputs as f32).sqrt());
                        let b = values(outputs * rank, seed + 1, 0.06);
                        (format!("model.layers.{layer}.{path}"), [a, b])
                    })
            })
            .collect();
        let scale = alpha
            / if rslora {
                (rank as f32).sqrt()
            } else {
                rank as f32
            };
        let config = json!({
            "peft_type": "LORA", "r": rank, "lora_alpha": alpha, "use_rslora": rslora,
            "target_modules": targets, "bias": "none", "use_dora": false,
            "modules_to_save": null, "rank_pattern": {}, "alpha_pattern": {},
        });
        Self {
            config,
            factors,
            scale,
        }
    }

    /// The adapter as PEFT saves it in `directory`, opened as a checkpoint with its
    /// `adapter_config.json`.
    fn save(&self, directory: &Path) -> Checkpoint {
        let bytes = |values: &[f32]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        let rank = self.config["r"].as_u64().unwrap() as usize;
        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for (module, [a, b]) in &self.factors {
            let name = |factor: &str| format!("base_model.model.{module}.{factor}.weight");
            tensors.push((name("lora_A"), vec![rank, a.len() / rank], bytes(a)));
            tensors.push((name("lora_B"), vec![b.len() / rank, rank], bytes(b)));
        }
        let views = (tensors.iter())
            .map(|(name, shape, data)| (name, TensorView::new(Dtype::F32, shape.clone(), data)));
        let views: Vec<_> = views.map(|(name, view)| (name, view.unwrap())).collect();
        let file = directory.join("adapter_model.safetensors");
        std::fs::write(file, safetensors::serialize(views, &None).unwrap()).unwrap();
        let config = directory.join("adapter_config.json");
        std::fs::write(config, self.config.to_string()).unwrap();
        Checkpoint::new(directory, Some(self.config.clone())).unwrap()
    }

    /// `base` with this adapter merged into its weights: `W + scale * B A` of each adapted module
    /// in FP32, rounded once to BF16, every other tensor as `base` holds it.
    fn merged(&self, base: &Checkpoint, directory: &Path) -> Checkpoint {
        std::fs::write(directory.join("config.json"), base.config().to_string()).unwrap();
        let mut merged = Checkpoint::new(directory, None).unwrap();
        for name in base.names() {
            let view = base.get(&name).unwrap();
            let module = name.strip_suffix(".weight");
            let update = (self.factors.iter()).find(|(path, _)| Some(path.as_str()) == module);
            let data = match update {
                None => view.data().to_vec(),
                Some((_, [a, b])) => {
                    let &[_, inputs] = view.shape() else {
                        panic!("{name} is a matrix")
                    };
                    let rank = a.len() / inputs;
                    let weight = view.data().as_chunks::<2>().0.iter();
                    (weight.enumerate())
                        .flat_map(|(at, &bytes)| {
                            let (row, column) = (at / inputs, at % inputs);
                            let update: f32 = (0..rank)
                                .map(|r| b[row * rank + r] * a[r * inputs + column])
                                .sum();
                            let value = bf16::from_bits(u16::from_le_bytes(bytes)).to_f32();
                            bf16::from_f32(value + self.scale * update)
                                .to_bits()
                                .to_le_bytes()
                        })
                        .collect()
                }
            };
            merged
                .insert(&name, view.dtype(), view.shape(), data)
                .unwrap();
        }
        merged
    }
}

/// The two adapter forms exercised by the engine: all projections, and a subset under rsLoRA.
fn pefts() -> [Peft; 2] {
    let every = MODULES.map(|(path, ..)| path.split_once('.').unwrap().1);
    [
        Peft::new(11, 16, 32.0, false, &every),
        Peft::new(23, 8, 16.0, true, &["q_proj", "v_proj", "up_proj"]),
    ]
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

/// The base model of `checkpoint`, a causal one or a merged copy, loaded on `device` and served as
/// a load serves it.
fn base(checkpoint: &Checkpoint, device: &mut Device) -> Instance<Base> {
    let causal: Causal = Load::load(&mut Context::new(device), checkpoint).unwrap();
    Instance::new(causal.model, Tiling::Adaptive)
}

/// Prompt `index` as a request of every row's hidden values, on blocks of its own.
async fn request(device: &mut Device, index: usize, adapter: Option<usize>) -> Request {
    let bytes: Vec<u8> = (PROMPTS[index].iter())
        .flat_map(|token| token.to_le_bytes())
        .collect();
    let ids = HostBufferSlice::from(&bytes[..])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    Request {
        rows: vec![vec![index as u32]],
        cached: 0,
        tokens: Rows::new(&ids, 0..PROMPTS[index].len()).unwrap(),
        keep: Keep::All,
        adapter,
        positions: None,
        mask: None,
        overrides: Vec::new(),
    }
}

/// The BF16 values of a call's hidden rows, read once the call completed.
async fn hidden(device: &mut Device, rows: decoder::HbmTensor) -> Vec<f32> {
    let mut host = vec![0; rows.buffer.size()];
    rows.buffer
        .to_host(&mut device.pdma)
        .output(&mut host[..])
        .await
        .unwrap();
    (host.as_chunks::<2>().0.iter())
        .map(|&bytes| bf16::from_bits(u16::from_le_bytes(bytes)).to_f32())
        .collect()
}

/// The Euclidean distance between two rows.
fn distance(left: &[f32], right: &[f32]) -> f32 {
    (left.iter().zip(right))
        .map(|(l, r)| (l - r) * (l - r))
        .sum::<f32>()
        .sqrt()
}

/// The call refuses a request naming slot `SLOTS`; a mixed call of three prompts, the first without
/// an adapter and the others with one each of two adapters, one of every projection and one of
/// three, returns for each prompt, wherever it lays out its rows, the rows it returns alone with
/// its adapter, bit for bit, and for the prompt without one the base model's rows.
/// Alone, a prompt's rows lie at most a quarter as far from the rows of the base model with its
/// adapter merged into the weights as those lie from the base model's.
#[test]
fn adapted_rows_match_merged_weights() {
    let directory = snapshot("Qwen/Qwen3-0.6B", REVISION, &["*.json", "*.safetensors"]);
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let model = base(&checkpoint, &mut device);
    let served: &dyn Served = &model;
    let loader = served.adapters().unwrap();
    let pefts = pefts();
    let directories = [(); 4].map(|()| tempfile::tempdir().unwrap());
    let adapters: Vec<Adapter> = (pefts.iter().zip(&directories))
        .map(|(peft, directory)| {
            let saved = peft.save(directory.path());
            let host = loader.stage(&saved).unwrap();
            let mut adapter = loader.alloc(&mut device).unwrap();
            loader.load(&mut adapter, &host, &mut device).unwrap();
            adapter
        })
        .collect();
    let merged: Vec<Instance<Base>> = (pefts.iter().zip(&directories[2..]))
        .map(|(peft, directory)| base(&peft.merged(&checkpoint, directory.path()), &mut device))
        .collect();
    runtime().block_on(async {
        let cache = Cache::new(&mut device, &model.decoder().limits(Tiling::Adaptive).cache, 4).unwrap();
        let invalid = request(&mut device, 0, Some(decoder::SLOTS)).await;
        let error = match Served::forward(&model, &mut device, &cache, &[invalid], &[]).await {
            Err(error) => error,
            Ok(_) => panic!("the call accepted an adapter slot the engine cannot bind"),
        };
        assert_eq!(error.kind(), ErrorKind::InvalidInput, "{error}");
        assert_eq!(
            error.to_string(),
            format!(
                "request names adapter slot {}, but decoder supports {} slots",
                decoder::SLOTS,
                decoder::SLOTS
            )
        );
        let mut requests = Vec::new();
        for (index, adapter) in [None, Some(0), Some(1)].into_iter().enumerate() {
            requests.push(request(&mut device, index, adapter).await);
        }
        let slots = [Some(&adapters[0]), Some(&adapters[1])];
        let rows = Served::forward(&model, &mut device, &cache, &requests, &slots)
            .await
            .unwrap();
        let mixed = hidden(&mut device, rows).await;
        // Prompt `index` alone through `model`, with `adapter` in the only slot of its call.
        let alone = async |device: &mut Device,
                           model: &Instance<Base>,
                           index,
                           adapter: Option<&Adapter>| {
            let cache = Cache::new(device, &model.decoder().limits(Tiling::Adaptive).cache, 4).unwrap();
            let request = request(device, index, adapter.map(|_| 0)).await;
            let slots = [adapter];
            let rows = Served::forward(model, device, &cache, &[request], &slots)
                .await
                .unwrap();
            hidden(device, rows).await
        };
        // The rows of prompt `index` among the mixed call's, which returns them in request order.
        let range = |index: usize| {
            let start = PROMPTS[..index].iter().map(|prompt| prompt.len()).sum::<usize>();
            start * HIDDEN..(start + PROMPTS[index].len()) * HIDDEN
        };
        let plain = alone(&mut device, &model, 0, None).await;
        assert_eq!(mixed[range(0)], plain[..], "the prompt without an adapter");
        for (index, (adapter, merged)) in [(1, (&adapters[0], &merged[0])), (2, (&adapters[1], &merged[1]))] {
            let adapted = alone(&mut device, &model, index, Some(adapter)).await;
            assert_eq!(mixed[range(index)], adapted[..], "prompt {index} beside the others");
            let base = alone(&mut device, &model, index, None).await;
            let merged = alone(&mut device, merged, index, None).await;
            let rows = adapted.chunks_exact(HIDDEN).zip(merged.chunks_exact(HIDDEN));
            for (row, ((adapted, merged), base)) in rows.zip(base.chunks_exact(HIDDEN)).enumerate() {
                let (near, far) = (distance(adapted, merged), distance(merged, base));
                assert!(
                    4.0 * near <= far,
                    "prompt {index} row {row}: {near} from the merged rows, which lie {far} from the base"
                );
            }
        }
    });
}

/// A call accepted before replacement reflects the old adapter, and later calls reflect the new
/// one: pinned `furiosa-opt-std` orders H2D writes after earlier device work. The separate memory
/// assertion measures replacement's reuse of allocated HBM storage.
#[test]
fn replacement_preserves_submitted_output_and_updates_later_calls() {
    let directory = snapshot("Qwen/Qwen3-0.6B", REVISION, &["*.json", "*.safetensors"]);
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let model = base(&checkpoint, &mut device);
    let served: &dyn Served = &model;
    let loader = served.adapters().unwrap();
    let directories = [(); 2].map(|()| tempfile::tempdir().unwrap());
    let hosts = pefts()
        .iter()
        .zip(&directories)
        .map(|(peft, directory)| loader.stage(&peft.save(directory.path())).unwrap())
        .collect::<Vec<_>>();
    let mut reused = loader.alloc(&mut device).unwrap();
    let mut fresh = [(); 2].map(|()| loader.alloc(&mut device).unwrap());
    for (adapter, host) in fresh.iter_mut().zip(&hosts) {
        loader.load(adapter, host, &mut device).unwrap();
    }
    let runtime = runtime();

    let available = device.memory().usage().available;
    loader.load(&mut reused, &hosts[0], &mut device).unwrap();
    assert_eq!(
        device.memory().usage().available,
        available,
        "reuse allocates no HBM"
    );
    // Retain the accepted output without reading it while the adapter is replaced.
    let (before_cache, before_rows) = call(&runtime, served, &mut device, &reused);
    loader.load(&mut reused, &hosts[1], &mut device).unwrap();
    synchronize(&runtime, &device, "the old call and replacement write");
    // Keep the old result for comparison, but release its per-layer cache buffers before another
    // call allocates a cache. This isolates adapter slot behavior from accumulated cache state.
    let before = bytes(&runtime, &mut device, before_rows);
    drop(before_cache);

    let (after_cache, after_rows) = call(&runtime, served, &mut device, &reused);
    synchronize(&runtime, &device, "the replacement in slot zero");
    let after = bytes(&runtime, &mut device, after_rows);
    drop(after_cache);

    let fresh_slot_zero = call_at_slot(&runtime, served, &mut device, &fresh[0], 0);
    synchronize(&runtime, &device, "a fresh adapter in slot zero");
    drop(fresh_slot_zero);
    let fresh_slot_one = call_at_slot(&runtime, served, &mut device, &fresh[0], 1);
    synchronize(&runtime, &device, "a fresh adapter in slot one");
    drop(fresh_slot_one);
    let (slot_one_cache, slot_one_rows) = call_at_slot(&runtime, served, &mut device, &reused, 1);
    synchronize(&runtime, &device, "the adapter in slot one");
    let slot_one = bytes(&runtime, &mut device, slot_one_rows);
    drop(slot_one_cache);
    let (first_cache, first_rows) = call(&runtime, served, &mut device, &fresh[0]);
    synchronize(&runtime, &device, "the first fresh adapter in slot zero");
    let first = bytes(&runtime, &mut device, first_rows);
    drop(first_cache);
    let (second_cache, second_rows) = call(&runtime, served, &mut device, &fresh[1]);
    synchronize(&runtime, &device, "the second fresh adapter in slot zero");
    let second = bytes(&runtime, &mut device, second_rows);
    drop(second_cache);
    assert_eq!(
        before, first,
        "the submitted call reads the previous adapter"
    );
    assert_eq!(after, second, "the later call reads the replacement");
    assert_ne!(first, second, "the two adapters must exercise replacement");
    assert_eq!(
        after, slot_one,
        "a single adapter in slot one reads the same update"
    );

    // Keep the no-allocation assertion independent from the calls that were in flight above.
    let available = device.memory().usage().available;
    loader.load(&mut reused, &hosts[0], &mut device).unwrap();
    assert_eq!(
        device.memory().usage().available,
        available,
        "replacement allocates no HBM"
    );
}

/// A rejected host adapter leaves the existing device adapter intact.
#[test]
fn refuses_unsupported_host_replacements_without_changing_the_held_adapter() {
    let directory = snapshot("Qwen/Qwen3-0.6B", REVISION, &["*.json", "*.safetensors"]);
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let model = base(&checkpoint, &mut device);
    let served: &dyn Served = &model;
    let loader = served.adapters().unwrap();
    let [mut refused, _] = pefts();
    let directory = tempfile::tempdir().unwrap();
    let host = loader.stage(&refused.save(directory.path())).unwrap();
    let mut held = loader.alloc(&mut device).unwrap();
    loader.load(&mut held, &host, &mut device).unwrap();
    let runtime = runtime();
    let before = call(&runtime, served, &mut device, &held);

    refused.config["use_dora"] = json!(true);
    let invalid = tempfile::tempdir().unwrap();
    let error = match loader.stage(&refused.save(invalid.path())) {
        Err(error) => error,
        Ok(_) => panic!("DoRA must be refused during host staging"),
    };
    assert!(
        matches!(
            &error,
            LoadError::Unsupported { name, .. } if name == "adapter_config.json:use_dora"
        ),
        "{error:?}"
    );
    let after = call(&runtime, served, &mut device, &held);
    let [before, after] = [before, after].map(|(_cache, rows)| bytes(&runtime, &mut device, rows));
    assert_eq!(
        before, after,
        "a rejected replacement leaves the adapter intact"
    );
}

/// A host adapter staged through another served model is refused before transfer and leaves held
/// output intact. `Served` erases both loader markers, exercising the runtime refusal boundary.
#[test]
fn refuses_host_adapters_from_another_model_before_writing() {
    let directory = snapshot("Qwen/Qwen3-0.6B", REVISION, &["*.json", "*.safetensors"]);
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let model = base(&checkpoint, &mut device);
    let served: &dyn Served = &model;
    let loader = served.adapters().unwrap();

    let own = tempfile::tempdir().unwrap();
    let pefts = pefts();
    let own_host = loader.stage(&pefts[0].save(own.path())).unwrap();
    let mut held = loader.alloc(&mut device).unwrap();
    loader.load(&mut held, &own_host, &mut device).unwrap();

    let foreign_served: &dyn Served = &Instance::new(LargerAdapterDecoder, Tiling::Adaptive);
    let foreign_loader = foreign_served.adapters().unwrap();
    let foreign = Peft::for_model(71, 8, 16.0, false, &["q_proj"], &LARGE_MODULES, ADAPTED);
    let foreign_directory = tempfile::tempdir().unwrap();
    let foreign_host = foreign_loader
        .stage(&foreign.save(foreign_directory.path()))
        .unwrap();
    let runtime = runtime();
    let before = call(&runtime, served, &mut device, &held);
    let available = device.memory().usage().available;

    let error = loader
        .load(&mut held, &foreign_host, &mut device)
        .unwrap_err();

    assert_eq!(error.kind(), ErrorKind::InvalidInput, "{error}");
    assert_eq!(error.to_string(), "adapter is of another model");
    assert_eq!(device.memory().usage().available, available);
    let after = call(&runtime, served, &mut device, &held);
    let [before, after] = [before, after].map(|(_cache, rows)| bytes(&runtime, &mut device, rows));
    assert_eq!(
        before, after,
        "a refused model mismatch leaves the adapter intact"
    );
}

/// One call through `served` with adapter slot zero, and its cache, once the device accepted it.
fn call(
    runtime: &tokio::runtime::Runtime,
    served: &dyn Served,
    device: &mut Device,
    adapter: &Adapter,
) -> (Cache, decoder::HbmTensor) {
    call_at_slot(runtime, served, device, adapter, 0)
}

/// One call through `served` with `adapter` at `slot`, and its cache, once the device accepted it.
fn call_at_slot(
    runtime: &tokio::runtime::Runtime,
    served: &dyn Served,
    device: &mut Device,
    adapter: &Adapter,
    slot: usize,
) -> (Cache, decoder::HbmTensor) {
    let cache = Cache::new(device, &served.limits().cache, 4).unwrap();
    let request = runtime.block_on(request(device, 0, Some(slot)));
    let slots: [Option<&Adapter>; decoder::SLOTS] =
        std::array::from_fn(|index| (index == slot).then_some(adapter));
    let output = runtime
        .block_on(served.forward(device, &cache, &[request], &slots))
        .unwrap();
    (cache, output)
}

/// The bytes of `rows`, read after the call accepted its launches.
fn bytes(
    runtime: &tokio::runtime::Runtime,
    device: &mut Device,
    rows: decoder::HbmTensor,
) -> Vec<u8> {
    let mut host = vec![0; rows.buffer.size()];
    runtime.block_on(async {
        rows.buffer
            .to_host(&mut device.pdma)
            .output(&mut host[..])
            .await
            .unwrap();
    });
    host
}

/// Synchronizes accepted work with a stage label to localize firmware failures in the replacement
/// sequence. This is diagnostic instrumentation, not a replacement-ordering mechanism.
fn synchronize(runtime: &tokio::runtime::Runtime, device: &Device, stage: &str) {
    runtime
        .block_on(device.synchronize())
        .unwrap_or_else(|error| panic!("synchronizing {stage}: {error:?}"));
}

/// A load for calls that run adapters parses a line whose projections take them, and refuses
/// from the config alone a line whose projections take none, naming the choice.
#[test]
fn loads_for_adapters_only_lines_that_take_them() {
    let config = |model: &str, revision: &str| {
        Checkpoint::new(snapshot(model, revision, &["config.json"]), None).unwrap()
    };
    let options = LoadOptions::new().adapters();
    let small = options.parse(&config("Qwen/Qwen3-0.6B", REVISION)).unwrap();
    assert_eq!(small.size(), "0.6B");
    match options.parse(&config("furiosa-ai/Qwen3-8B-FP8", BLOCK_SCALED)) {
        Err(LoadError::Unsupported { name, .. }) => assert_eq!(name, "adapters"),
        other => panic!("block-scaled Qwen3-8B for adapters: {other:?}"),
    }
}
