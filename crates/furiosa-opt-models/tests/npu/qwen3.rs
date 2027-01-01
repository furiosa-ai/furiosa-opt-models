//! Qwen3 device tests through the engine's Rust API: BF16 continuations, multi-request batches,
//! memory lifecycle, reranker scores, embeddings, batch invariance, strict weight loading, LoRA
//! adapters, and load-time FP8 quantization.

#[path = "../common/mod.rs"]
mod common;

use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use furiosa_opt_models::decoder::{
    self, Adapter, Cache, Input, Keep, Mask, Position, Sequence, cache,
};
use furiosa_opt_models::{
    CausalLM, Checkpoint, Classifier, Decoder, Dtype, Error, Quantization, Tensor, device, host,
};
use furiosa_opt_std::prelude::{Device, Topology, bf16};
use safetensors::tensor::TensorView;
use serde_json::{Value, json};

/// "Instruct: Given a web search query, retrieve relevant passages that answer the query
/// Query:What is the capital of China?" in Qwen3's tokens.
const QWEN: [i32; 25] = [
    641, 1235, 25, 16246, 264, 3482, 2711, 3239, 11, 17179, 9760, 46769, 429, 4226, 279, 3239,
    11361, 25, 3838, 374, 279, 6722, 315, 5616, 30,
];

/// A published Qwen3 checkpoint at the hub revision these tests read, and its greedy continuation
/// of `QWEN` in BF16.
struct Published {
    repo: &'static str,
    revision: &'static str,
    continuation: [i32; 8],
}

const QWEN3_0_6B: Published = Published {
    repo: "Qwen/Qwen3-0.6B",
    revision: "c1899de289a04d12100db370d81485cdf75e47ca",
    continuation: [576, 3482, 2711, 3239, 374, 330, 22282, 594],
};

const QWEN3_1_7B: Published = Published {
    repo: "Qwen/Qwen3-1.7B",
    revision: "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    continuation: [576, 4226, 1265, 387, 304, 279, 1352, 315],
};

const QWEN3_4B: Published = Published {
    repo: "Qwen/Qwen3-4B",
    revision: "1cfa9a7208912126459214e8b04321603b3df60c",
    continuation: [4710, 12187, 1134, 25, 715, 16, 13, 576],
};

/// A 4B checkpoint of another training, with a longer declared context and another `rope_theta`.
const QWEN3_4B_INSTRUCT: Published = Published {
    repo: "Qwen/Qwen3-4B-Instruct-2507",
    revision: "cdbee75f17c01a7cc42f958dc650907174af0554",
    continuation: [4710, 12187, 424, 220, 16, 25, 576, 6722],
};

const QWEN3_4B_THINKING: Published = Published {
    repo: "Qwen/Qwen3-4B-Thinking-2507",
    revision: "768f209d9ea81521153ed38c47d515654e938aea",
    continuation: [4710, 1654, 525, 2661, 264, 3239, 25, 330],
};

const QWEN3_8B: Published = Published {
    repo: "Qwen/Qwen3-8B",
    revision: "b968826d9c46dd6066d109eabc6255188de91218",
    continuation: [98475, 220, 16, 25, 5616, 374, 264, 3146],
};

/// `QWEN`, then `<|endoftext|>`, whose last hidden row Qwen3's embedding checkpoints embed with.
const EMBEDDED: [i32; 26] = [
    641, 1235, 25, 16246, 264, 3482, 2711, 3239, 11, 17179, 9760, 46769, 429, 4226, 279, 3239,
    11361, 25, 3838, 374, 279, 6722, 315, 5616, 30, 151643,
];

struct Embedder {
    repo: &'static str,
    revision: &'static str,
    components: [(usize, f32); 8],
}

const QWEN3_EMBEDDING_0_6B: Embedder = Embedder {
    repo: "Qwen/Qwen3-Embedding-0.6B",
    revision: "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    components: [
        (17, 0.0955),
        (26, -0.0955),
        (30, 0.0955),
        (370, -0.1072),
        (487, 0.0912),
        (702, -0.1034),
        (758, 0.0886),
        (972, 0.0912),
    ],
};

const QWEN3_EMBEDDING_4B: Embedder = Embedder {
    repo: "Qwen/Qwen3-Embedding-4B",
    revision: "5cf2132abc99cad020ac570b19d031efec650f2b",
    components: [
        (17, -0.06),
        (24, -0.0772),
        (291, 0.0581),
        (1172, 0.0646),
        (1182, 0.0565),
        (2174, -0.0614),
        (2279, 0.0586),
        (2500, -0.0579),
    ],
};

const QWEN3_EMBEDDING_8B: Embedder = Embedder {
    repo: "Qwen/Qwen3-Embedding-8B",
    revision: "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
    components: [
        (14, 0.0656),
        (1348, 0.0568),
        (2242, -0.0642),
        (2469, -0.091),
        (3564, 0.0563),
        (3691, -0.0618),
        (3863, -0.0781),
        (3878, -0.0714),
    ],
};

/// Qwen3-Reranker's chat template of the query "What is the capital of China?" and the document
/// "The capital of China is Beijing.", in Qwen3's tokens.
const RERANKED: [i32; 85] = [
    151644, 8948, 198, 60256, 3425, 279, 11789, 20027, 279, 8502, 3118, 389, 279, 11361, 323, 279,
    758, 1235, 3897, 13, 7036, 429, 279, 4226, 646, 1172, 387, 330, 9693, 1, 476, 330, 2152, 3263,
    151645, 198, 151644, 872, 198, 27, 641, 1235, 26818, 16246, 264, 3482, 2711, 3239, 11, 17179,
    9760, 46769, 429, 4226, 279, 3239, 198, 27, 2859, 26818, 3555, 374, 279, 6722, 315, 5616, 5267,
    75692, 26818, 576, 6722, 315, 5616, 374, 26549, 13, 151645, 198, 151644, 77091, 198, 151667,
    271, 151668, 271,
];

struct Scorer {
    repo: &'static str,
    revision: &'static str,
    reranker: bool,
    score: f32,
}

const QWEN3_RERANKER_0_6B: Scorer = Scorer {
    repo: "Qwen/Qwen3-Reranker-0.6B",
    revision: "e61197ed45024b0ed8a2d74b80b4d909f1255473",
    reranker: true,
    score: 7.625,
};

const QWEN3_RERANKER_0_6B_SEQ_CLS: Scorer = Scorer {
    repo: "tomaarsen/Qwen3-Reranker-0.6B-seq-cls",
    revision: "6a5829f5079c66e78d911e06fe21931cc00232f7",
    reranker: false,
    score: 7.6562,
};

/// The overrides vLLM serves an original Qwen3 reranker with.
const RERANKER: &str = r#"{"architectures": ["Qwen3ForSequenceClassification"],
    "classifier_from_token": ["no", "yes"], "is_original_qwen3_reranker": true}"#;

/// The request's history blocks, out of the seven the cache holds, in history order: 96 positions.
const BLOCKS: [u32; 6] = [2, 0, 5, 3, 6, 1];
const CACHED: usize = 7;

const LORA_HIDDEN: usize = 1024;
const LORA_ADAPTED: Range<usize> = 24..28;
const LORA_MODULES: [(&str, usize, usize); 7] = [
    ("self_attn.q_proj", 2048, LORA_HIDDEN),
    ("self_attn.k_proj", 1024, LORA_HIDDEN),
    ("self_attn.v_proj", 1024, LORA_HIDDEN),
    ("self_attn.o_proj", LORA_HIDDEN, 2048),
    ("mlp.gate_proj", 3072, LORA_HIDDEN),
    ("mlp.up_proj", 3072, LORA_HIDDEN),
    ("mlp.down_proj", LORA_HIDDEN, 3072),
];
const LORA_PROMPTS: [&[i32]; 3] = [
    &[641, 1235, 25, 16246, 264],
    &[3838, 374, 279, 6722, 315],
    &[3482],
];

macro_rules! run {
    ($model:expr, $device:expr, $cache:expr, $call:expr) => {{
        let (input, sequences) = $call;
        let metadata = $model
            .metadata(sequences, &[&*$cache])
            .unwrap()
            .to_device($device)
            .await
            .unwrap();
        $model
            .forward($device, input, &metadata, &mut [&mut *$cache])
            .unwrap()
    }};
}

// # BF16 continuations

macro_rules! continues {
    ($($test:ident: $published:ident;)*) => {$(
        #[test]
        fn $test() {
            let checkpoint = checkpoint(($published.repo, $published.revision));
            let mut device = device();
            let model = causal(&checkpoint, &mut device);
            runtime().block_on(async {
                let mut cache = Cache::new(&mut device, &model.spec().cache[0], CACHED).unwrap();
                let (mut selected, mut continued) = (0, Vec::new());
                for position in 0..QWEN.len() + $published.continuation.len() - 1 {
                    let input = QWEN.get(position).copied().unwrap_or(selected);
                    let call = batch(
                        &mut device,
                        &[(&BLOCKS[..], (position, &[input][..]), Keep::Last)],
                    )
                    .await;
                    let tokens = run!(&model, &mut device, &mut cache, &call);
                    selected = token(&mut device, tokens).await;
                    if position + 1 >= QWEN.len() {
                        continued.push(selected);
                    }
                }
                assert_eq!(continued, $published.continuation);
            });
        }
    )*};
}

continues! {
    qwen3_0_6b_continues_the_prompt: QWEN3_0_6B;
    qwen3_1_7b_continues_the_prompt: QWEN3_1_7B;
    qwen3_4b_continues_the_prompt: QWEN3_4B;
    qwen3_4b_instruct_continues_the_prompt: QWEN3_4B_INSTRUCT;
    qwen3_4b_thinking_continues_the_prompt: QWEN3_4B_THINKING;
    qwen3_8b_continues_the_prompt: QWEN3_8B;
}

/// An empty-output prefill finishes its cache writes and retires its backing before cached decode.
#[test]
fn empty_prefill_finishes_before_cached_decode() {
    let checkpoint = checkpoint((QWEN3_0_6B.repo, QWEN3_0_6B.revision));
    let mut device = device();
    let model = causal(&checkpoint, &mut device);
    runtime().block_on(async {
        let mut cache = Cache::new(&mut device, &model.spec().cache[0], CACHED).unwrap();
        let last = QWEN.len() - 1;
        let prefix = batch(
            &mut device,
            &[(&BLOCKS[..], (0, &QWEN[..last]), Keep::None)],
        )
        .await;
        let empty = run!(&model, &mut device, &mut cache, &prefix);
        assert_eq!(empty.shape(), [0]);
        let tail = batch(
            &mut device,
            &[(&BLOCKS[..], (last, &QWEN[last..]), Keep::Last)],
        )
        .await;
        let first = run!(&model, &mut device, &mut cache, &tail);
        let sequence = Sequence {
            len: 1.try_into().unwrap(),
            past: QWEN.len(),
            cache: vec![cache::Table::Paged(BLOCKS.to_vec())],
            position: Position::Sequential,
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter: None,
            sampling: None,
        };
        let metadata = model
            .metadata(&[sequence], &[&cache])
            .unwrap()
            .to_device(&mut device)
            .await
            .unwrap();
        let next = model
            .forward(
                &mut device,
                &Input::Ids(first.clone()),
                &metadata,
                &mut [&mut cache],
            )
            .unwrap();
        assert_eq!(token(&mut device, first).await, QWEN3_0_6B.continuation[0]);
        assert_eq!(token(&mut device, next).await, QWEN3_0_6B.continuation[1]);
        assert_eq!(empty.shape(), [0]);
    });
}

/// One step whose second request reads a block its first writes returns the tokens that the two
/// requests give as steps of their own, in step order.
#[test]
fn multi_launch_step_assembles_kept_rows_across_cache_conflict() {
    let checkpoint = checkpoint((QWEN3_0_6B.repo, QWEN3_0_6B.revision));
    let mut device = device();
    let model = causal(&checkpoint, &mut device);
    runtime().block_on(async {
        let mut cache = Cache::new(&mut device, &model.spec().cache[0], CACHED).unwrap();
        let split = 16;
        let requests: [(&[u32], _, _); 2] = [
            (&[0], (0, &QWEN[..split]), Keep::Last),
            (&[0, 1], (split, &QWEN[split..]), Keep::Last),
        ];
        let step = batch(&mut device, &requests).await;
        let joined = run!(&model, &mut device, &mut cache, &step);
        assert_eq!(joined.shape(), [2]);
        let host = joined.to_host(&mut device).await.unwrap();
        let tokens: Vec<i32> = host
            .bytes()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| i32::from_le_bytes(w))
            .collect();
        assert_eq!(tokens[1], QWEN3_0_6B.continuation[0]);

        let mut cache = Cache::new(&mut device, &model.spec().cache[0], CACHED).unwrap();
        let mut alone = Vec::new();
        for request in requests {
            let step = batch(&mut device, &[request]).await;
            let row = run!(&model, &mut device, &mut cache, &step);
            alone.push(token(&mut device, row).await);
        }
        assert_eq!(tokens, alone);
    });
}

/// A call of two requests, each appending rows after a history of its own, returns the body rows
/// each request gives fed one row a call, and writes the cache as those calls do: each request's
/// next row agrees too.
#[test]
fn a_call_of_requests_returns_each_alone() {
    let checkpoint = checkpoint((QWEN3_0_6B.repo, QWEN3_0_6B.revision));
    let mut device = device();
    let options = decoder::Options::new().architecture("Qwen3Model");
    let body = Decoder::<host::Storage>::new(&checkpoint, options)
        .unwrap()
        .to_device(&mut device)
        .unwrap();
    let requests: [(&[i32], usize, usize, Range<usize>, [u32; 2]); 2] = [
        (&QWEN[..20], 14, 5, 0..4, [3, 1]),
        (&QWEN[2..], 17, 5, 0..5, [0, 2]),
    ];
    let agreement = |got: &[f32], want: &[f32]| {
        let dot = |a: &[f32], b: &[f32]| -> f64 {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum()
        };
        let error: f64 = (got.iter().zip(want))
            .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
            .sum();
        let finite = got.iter().chain(want).all(|value| value.is_finite());
        let cosine = dot(got, want) / (dot(got, got) * dot(want, want)).sqrt();
        let relative = (error / dot(want, want)).sqrt();
        let agrees = finite && cosine >= 0.999 && relative <= (2.0 * (1.0 - 0.999_f64)).sqrt();
        (agrees, cosine, relative)
    };
    let agree = |got: &[f32], want: &[f32]| {
        let (agrees, cosine, relative) = agreement(got, want);
        assert!(agrees, "cosine {cosine}, relative L2 {relative}");
    };
    runtime().block_on(async {
        let mut cache = Cache::new(&mut device, &body.spec().cache[0], CACHED).unwrap();
        let mut alone = Vec::new();
        for (tokens, .., blocks) in &requests {
            let mut rows = Vec::new();
            for position in 0..tokens.len() {
                let token = &tokens[position..=position];
                let call =
                    batch(&mut device, &[(&blocks[..], (position, token), Keep::Last)]).await;
                let row = run!(&body, &mut device, &mut cache, &call);
                rows.extend(hidden_rows(&mut device, row).await);
            }
            alone.push(rows);
        }
        let row = &alone[0][0];
        let doubled: Vec<f32> = row.iter().map(|value| 2.0 * value).collect();
        assert!(agreement(row, row).0 && !agreement(&doubled, row).0);
        let mut cache = Cache::new(&mut device, &body.spec().cache[0], CACHED).unwrap();
        let mut entries = Vec::new();
        for (tokens, cached, appended, kept, blocks) in &requests {
            for position in 0..*cached {
                let token = &tokens[position..=position];
                let call =
                    batch(&mut device, &[(&blocks[..], (position, token), Keep::Last)]).await;
                let _ = run!(&body, &mut device, &mut cache, &call);
            }
            let rows = &tokens[*cached..cached + appended];
            let keep = Keep::Range(kept.clone());
            entries.push((&blocks[..], (*cached, rows), keep));
        }
        let call = batch(&mut device, &entries).await;
        let rows = run!(&body, &mut device, &mut cache, &call);
        let packed = hidden_rows(&mut device, rows).await;
        let want: Vec<&Vec<f32>> = (requests.iter().zip(&alone))
            .flat_map(|((_, cached, _, kept, _), rows)| {
                &rows[cached + kept.start..cached + kept.end]
            })
            .collect();
        assert_eq!(packed.len(), want.len());
        for (got, want) in packed.iter().zip(want) {
            agree(got, want);
        }
        for ((tokens, cached, appended, _, blocks), rows) in requests.iter().zip(&alone) {
            let next = cached + appended;
            let token = &tokens[next..=next];
            let call = batch(&mut device, &[(&blocks[..], (next, token), Keep::Last)]).await;
            let row = run!(&body, &mut device, &mut cache, &call);
            agree(&hidden_rows(&mut device, row).await[0], &rows[next]);
        }
    });
}

// # Freeing and loading again

/// Dropping a model that served a call frees every byte of device memory its load took: freeing
/// the weights is a drop.
#[test]
fn dropping_a_model_frees_its_load() {
    let checkpoint = checkpoint((QWEN3_0_6B.repo, QWEN3_0_6B.revision));
    let mut device = device();
    let free = device.memory().usage().available;
    let model = causal(&checkpoint, &mut device);
    let loaded = free - device.memory().usage().available;
    assert!(loaded > 0, "the weights take device memory");
    runtime().block_on(async {
        let mut cache = Cache::new(&mut device, &model.spec().cache[0], CACHED).unwrap();
        greedy(&mut device, &model, &mut cache, 0..1).await;
        device.synchronize().await.unwrap();
        let serving = device.memory().usage().available;
        drop(model);
        assert_eq!(device.memory().usage().available - serving, loaded);
    });
}

/// A new load from the checkpoint continues the prompt on the cache a dropped load filled, with
/// Transformers' greedy tokens: the weights come back by a new load, and the cache serves it.
#[test]
fn a_new_load_continues_on_the_cache_of_a_dropped_one() {
    let checkpoint = checkpoint((QWEN3_0_6B.repo, QWEN3_0_6B.revision));
    let mut device = device();
    let stored = CausalLM::<host::Storage>::new(&checkpoint, decoder::Options::new()).unwrap();
    runtime().block_on(async {
        let model = stored.to_device(&mut device).unwrap();
        let mut cache = Cache::new(&mut device, &model.spec().cache[0], CACHED).unwrap();
        let prompt = QWEN.len() - 1;
        greedy(&mut device, &model, &mut cache, 0..prompt).await;
        drop(model);
        let model = stored.to_device(&mut device).unwrap();
        let positions = prompt..prompt + QWEN3_0_6B.continuation.len();
        assert_eq!(
            greedy(&mut device, &model, &mut cache, positions).await,
            QWEN3_0_6B.continuation
        );
    });
}

/// The base model, selected by name on a causal checkpoint, reads its names under `model` and
/// returns the same hidden rows whether loaded directly to HBM or staged through host memory.
#[test]
fn qwen3_model_returns_the_body_rows() {
    let checkpoint = checkpoint((QWEN3_0_6B.repo, QWEN3_0_6B.revision));
    let mut device = device();
    let options = decoder::Options::new().architecture("Qwen3Model");
    let stored = Decoder::<host::Storage>::new(&checkpoint, options).unwrap();
    let base = stored.to_device(&mut device).unwrap();
    let staged = stored.to_host().unwrap().to_device(&mut device).unwrap();
    runtime().block_on(async {
        let read = async |device: &mut Device, rows: Tensor| {
            rows.to_host(device)
                .await
                .unwrap()
                .bytes()
                .unwrap()
                .to_vec()
        };
        let mut cache = Cache::new(&mut device, &base.spec().cache[0], CACHED).unwrap();
        let call = batch(&mut device, &[(&BLOCKS[..], (0, &QWEN[..1]), Keep::Last)]).await;
        let rows = run!(&base, &mut device, &mut cache, &call);
        let selected = read(&mut device, rows).await;

        let mut cache = Cache::new(&mut device, &staged.spec().cache[0], CACHED).unwrap();
        let call = batch(&mut device, &[(&BLOCKS[..], (0, &QWEN[..1]), Keep::Last)]).await;
        let rows = run!(&staged, &mut device, &mut cache, &call);
        let direct = read(&mut device, rows).await;

        assert_eq!(selected.len(), 1024 * size_of::<bf16>());
        assert_eq!(selected, direct);
    });
}

// # Scores

macro_rules! scores {
    ($($test:ident: $scorer:ident;)*) => {$(
        #[test]
        fn $test() {
            let directory = snapshot(($scorer.repo, $scorer.revision), &["*.json", "*.safetensors"]);
            let checkpoint = match $scorer.reranker {
                true => reranker(&directory),
                false => Checkpoint::open(directory).unwrap(),
            };
            let mut device = device();
            let options = decoder::Options::new();
            let model = Classifier::<host::Storage>::new(&checkpoint, options)
                .unwrap()
                .to_device(&mut device)
                .unwrap();
            assert_eq!(model.spec().num_labels, Some(1));
            let score = runtime().block_on(async {
                let mut cache = Cache::new(&mut device, &model.spec().cache[0], CACHED).unwrap();
                let mut last = [0; 4];
                for (position, &token) in RERANKED.iter().enumerate() {
                    let call = batch(
                        &mut device,
                        &[(&BLOCKS[..], (position, &[token][..]), Keep::Last)],
                    )
                    .await;
                    let scores = run!(&model, &mut device, &mut cache, &call);
                    let row = scores.to_host(&mut device).await.unwrap().bytes().unwrap().to_vec();
                    last.copy_from_slice(&row[..4]);
                }
                f32::from_le_bytes(last)
            });
            let expected = $scorer.score;
            assert!((score - expected).abs() < 0.25, "{score} vs {expected}");
        }
    )*};
}

scores! {
    qwen3_reranker_0_6b_scores_the_document: QWEN3_RERANKER_0_6B;
    qwen3_reranker_seq_cls_scores_the_document: QWEN3_RERANKER_0_6B_SEQ_CLS;
}

// # Embeddings

macro_rules! embeds {
    ($($test:ident: $embedder:ident;)*) => {$(
        #[test]
        fn $test() {
            let checkpoint = checkpoint(($embedder.repo, $embedder.revision));
            let mut device = device();
            let options = decoder::Options::new().architecture("Qwen3Model");
            let model = Decoder::<host::Storage>::new(&checkpoint, options)
                .unwrap()
                .to_device(&mut device)
                .unwrap();
            let last = runtime().block_on(async {
                let mut cache = Cache::new(&mut device, &model.spec().cache[0], CACHED).unwrap();
                let mut last = Vec::new();
                for (position, &token) in EMBEDDED.iter().enumerate() {
                    let call = batch(
                        &mut device,
                        &[(&BLOCKS[..], (position, &[token][..]), Keep::Last)],
                    )
                    .await;
                    let rows = run!(&model, &mut device, &mut cache, &call);
                    last = rows.to_host(&mut device).await.unwrap().bytes().unwrap().to_vec();
                }
                last
            });
            let hidden: Vec<f32> = last
                .chunks_exact(2)
                .map(|bytes| bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32())
                .collect();
            let norm = hidden.iter().map(|value| value * value).sum::<f32>().sqrt();
            for (feature, expected) in $embedder.components {
                let actual = hidden[feature] / norm;
                assert!((actual - expected).abs() < 0.01, "feature {feature}: {actual} vs {expected}");
            }
        }
    )*};
}

embeds! {
    qwen3_embedding_0_6b_embeds_the_last_row: QWEN3_EMBEDDING_0_6B;
    qwen3_embedding_4b_embeds_the_last_row: QWEN3_EMBEDDING_4B;
    qwen3_embedding_8b_embeds_the_last_row: QWEN3_EMBEDDING_8B;
}

// # Batch invariance

#[test]
fn batch_invariant_rows_keep_their_bits() {
    let checkpoint = checkpoint((QWEN3_0_6B.repo, QWEN3_0_6B.revision));
    let mut device = device();
    let options = decoder::Options::new()
        .architecture("Qwen3Model")
        .batch_invariant();
    let model = Decoder::<host::Storage>::new(&checkpoint, options)
        .unwrap()
        .to_device(&mut device)
        .unwrap();
    let (followed, first, second) = ([0, 1, 2], [3, 4], [5, 6]);
    let long: Vec<u32> = (7..77).collect();
    let tokens: Vec<i32> = (0..40).map(|at| 1000 + 37 * at).collect();
    let prompt: Vec<i32> = (0..20).map(|at| 5000 + 11 * at).collect();
    runtime().block_on(async {
        let mut cache = Cache::new(&mut device, &model.spec().cache[0], 80).unwrap();
        let mut call = async |device: &mut Device, batch: (Input, Vec<Sequence>)| {
            let rows = run!(&model, device, &mut cache, &batch);
            rows.to_host(device)
                .await
                .unwrap()
                .bytes()
                .unwrap()
                .to_vec()
        };
        let own = |rows: Range<usize>| (&followed[..], (rows.start, &tokens[rows]), Keep::All);
        fn other<'a>(
            blocks: &'a [u32],
            prompt: &'a [i32],
            rows: Range<usize>,
        ) -> (&'a [u32], (usize, &'a [i32]), Keep) {
            (blocks, (rows.start, &prompt[rows]), Keep::None)
        }
        let decode = |position: usize| (&long[..], (position, &[7][..]), Keep::None);
        let mut alone = Vec::new();
        for start in (0..40).step_by(16) {
            let step = batch(&mut device, &[own(start..(start + 16).min(40))]).await;
            alone.extend(call(&mut device, step).await);
        }
        for start in (0..1100).step_by(16) {
            let history = vec![7; (1100 - start).min(16)];
            let step = batch(
                &mut device,
                &[(&long[..], (start, &history[..]), Keep::Last)],
            )
            .await;
            call(&mut device, step).await;
        }
        let mut shared = Vec::new();
        let step = batch(&mut device, &[other(&first, &prompt, 0..11), own(0..5)]).await;
        shared.extend(call(&mut device, step).await);
        let step = batch(
            &mut device,
            &[own(5..15), decode(1100), other(&second, &prompt, 0..5)],
        )
        .await;
        shared.extend(call(&mut device, step).await);
        let step = batch(
            &mut device,
            &[
                other(&second, &prompt, 5..11),
                own(15..18),
                other(&first, &prompt, 11..18),
            ],
        )
        .await;
        shared.extend(call(&mut device, step).await);
        let step = batch(
            &mut device,
            &[decode(1101), own(18..30), other(&first, &prompt, 18..19)],
        )
        .await;
        shared.extend(call(&mut device, step).await);
        let step = batch(&mut device, &[own(30..40), other(&second, &prompt, 11..17)]).await;
        shared.extend(call(&mut device, step).await);
        let width = 1024 * size_of::<bf16>();
        assert_eq!((alone.len(), shared.len()), (40 * width, 40 * width));
        let differs = (alone.chunks(width).zip(shared.chunks(width))).position(|(a, b)| a != b);
        assert_eq!(differs, None, "the request's first row whose bits differ");
    });
}

// # Strict weight loading

/// A load of Qwen3-8B reads every tensor its checkpoint stores and no other: one it lacks is
/// `Missing` and one no weight reads is `Unexpected`, each named alone, so every other name, dtype
/// and shape was accepted. Both are refused from the headers, before any value is read.
#[test]
fn qwen3_8b_loads_strictly() {
    const LAST: &str = "model.layers.35.mlp.down_proj.weight";
    let published = common::Published::new(QWEN3_8B.repo, QWEN3_8B.revision);
    let mut checkpoint = published.declared();
    let stored = checkpoint.tensors.remove(LAST).unwrap();
    let missing = load_refusal(&checkpoint);
    assert!(
        matches!(&missing, Error::Missing(names) if names == &[LAST]),
        "{missing:?}"
    );
    checkpoint.tensors.insert(LAST.into(), stored.clone());
    checkpoint.tensors.insert("model.extra".into(), stored);
    let unexpected = load_refusal(&checkpoint);
    assert!(
        matches!(&unexpected, Error::Unexpected(names) if names == &["model.extra"]),
        "{unexpected:?}"
    );
}

/// A whole checkpoint loads into host memory.
#[test]
fn a_whole_checkpoint_loads() {
    let published = common::Published::new(QWEN3_0_6B.repo, QWEN3_0_6B.revision);
    let checkpoint = published.declared();
    let model = CausalLM::<host::Storage>::new(&checkpoint, decoder::Options::new()).unwrap();
    let loaded: CausalLM<host::Dram> = model.to_host().unwrap();
    assert_eq!(
        (loaded.spec().size, loaded.spec().precision),
        ("0.6B", Dtype::Bf16)
    );
}

// # LoRA adapters

/// One call of three prompts, the first without an adapter and the others with one each of two
/// adapters, one of every projection and one of three, returns for each prompt, wherever the call
/// lays out its rows, the rows it returns alone with its adapter, bit for bit, and for the prompt
/// without one the base model's rows.
#[test]
fn adapted_rows_match_merged_weights() {
    let checkpoint = checkpoint((QWEN3_0_6B.repo, QWEN3_0_6B.revision));
    let mut device = device();
    let every = LORA_MODULES.map(|(path, ..)| path.split_once('.').unwrap().1);
    let pefts = [
        Peft::new(11, 16, 32.0, false, &every),
        Peft::new(23, 8, 16.0, true, &["q_proj", "v_proj", "up_proj"]),
    ];
    let directories = [(); 2].map(|()| tempfile::tempdir().unwrap());
    let model = lora_base(&checkpoint, &mut device);
    let adapters: Vec<Adapter> = (pefts.iter().zip(&directories))
        .map(|(peft, directory)| {
            let saved = peft.save(directory.path());
            model
                .adapter(&saved)
                .unwrap()
                .to_device(&mut device)
                .unwrap()
        })
        .collect();
    let merged: Vec<Decoder<device::Dram>> = (pefts.iter())
        .map(|peft| lora_base(&peft.merged(&checkpoint), &mut device))
        .collect();
    runtime().block_on(async {
        let mut cache = Cache::new(&mut device, &model.spec().cache[0], 4).unwrap();
        let rows = lora_run(
            &model,
            &mut device,
            &mut cache,
            &[(0, None), (1, Some(&adapters[0])), (2, Some(&adapters[1]))],
        )
        .await;
        let mixed = hidden_flat(&mut device, rows).await;
        let alone = async |device: &mut Device,
                           model: &Decoder<device::Dram>,
                           index,
                           adapter: Option<&Adapter>| {
            let mut cache = Cache::new(device, &model.spec().cache[0], 4).unwrap();
            let rows = lora_run(model, device, &mut cache, &[(index, adapter)]).await;
            hidden_flat(device, rows).await
        };
        let range = |index: usize| {
            let start = LORA_PROMPTS[..index]
                .iter()
                .map(|prompt| prompt.len())
                .sum::<usize>();
            start * LORA_HIDDEN..(start + LORA_PROMPTS[index].len()) * LORA_HIDDEN
        };
        let plain = alone(&mut device, &model, 0, None).await;
        assert_eq!(mixed[range(0)], plain[..], "the prompt without an adapter");
        for (index, (adapter, merged)) in [
            (1, (&adapters[0], &merged[0])),
            (2, (&adapters[1], &merged[1])),
        ] {
            let adapted = alone(&mut device, &model, index, Some(adapter)).await;
            assert_eq!(
                mixed[range(index)],
                adapted[..],
                "prompt {index} beside the others"
            );
            let base = alone(&mut device, &model, index, None).await;
            let merged = alone(&mut device, merged, index, None).await;
            let rows = adapted
                .chunks_exact(LORA_HIDDEN)
                .zip(merged.chunks_exact(LORA_HIDDEN));
            for (row, ((adapted, merged), base)) in
                rows.zip(base.chunks_exact(LORA_HIDDEN)).enumerate()
            {
                let (near, far) = (distance(adapted, merged), distance(merged, base));
                assert!(
                    4.0 * near <= far,
                    "prompt {index} row {row}: {near} from the merged rows, which lie {far} from the base"
                );
            }
        }
    });
}

// # Load-time FP8 quantization

/// Qwen3-0.6B, loaded from its BF16 checkpoint with each quantization and decoded one position a
/// call, continues the prompt with the greedy tokens of Transformers on the restored weights.
#[test]
fn continues_the_prompt_quantized_at_load() {
    const QUANT_BLOCKS: [u32; 3] = [2, 0, 3];
    let checkpoint = checkpoint((QWEN3_0_6B.repo, QWEN3_0_6B.revision));
    let mut device = device();
    for quantization in [Quantization::Fp8Tensor, Quantization::Fp8Channel] {
        let model = CausalLM::<host::Storage>::new(
            &checkpoint,
            decoder::Options::new().quantization(quantization),
        )
        .unwrap()
        .to_device(&mut device)
        .unwrap();
        runtime().block_on(async {
            let mut cache = Cache::new(&mut device, &model.spec().cache[0], 4).unwrap();
            let (mut selected, mut continued) = (0, Vec::new());
            for position in 0..QWEN.len() + QWEN3_0_6B.continuation.len() - 1 {
                let input = QWEN.get(position).copied().unwrap_or(selected);
                let stored = Tensor::<host::Storage>::from_bytes(
                    input.to_le_bytes().to_vec(),
                    vec![1],
                    Dtype::I32,
                )
                .unwrap();
                let ids = stored.to_device(&mut device).await.unwrap();
                let sequence = Sequence {
                    len: NonZeroUsize::MIN,
                    past: position,
                    cache: vec![cache::Table::Paged(QUANT_BLOCKS.to_vec())],
                    position: Position::Sequential,
                    mask: Mask::Causal,
                    keep: Keep::Last,
                    adapter: None,
                    sampling: None,
                };
                let metadata = model
                    .metadata(&[sequence], &[&cache])
                    .unwrap()
                    .to_device(&mut device)
                    .await
                    .unwrap();
                let tokens = model
                    .forward(&mut device, &Input::Ids(ids), &metadata, &mut [&mut cache])
                    .unwrap();
                selected = token(&mut device, tokens).await;
                if position + 1 >= QWEN.len() {
                    continued.push(selected);
                }
            }
            assert_eq!(continued, QWEN3_0_6B.continuation, "{quantization}");
        });
    }
}

// # Helpers

fn snapshot((repo, revision): (&str, &str), include: &[&str]) -> PathBuf {
    let mut command = Command::new("uvx");
    command.args(["--from", "huggingface-hub", "hf", "download"]);
    command.args([repo, "--revision", revision, "--quiet"]);
    for pattern in include {
        command.args(["--include", pattern]);
    }
    let output = command
        .stderr(Stdio::inherit())
        .output()
        .expect("uvx fetches the test checkpoint");
    assert!(output.status.success(), "the {repo} download failed");
    String::from_utf8(output.stdout).unwrap().trim().into()
}

fn checkpoint(hub: (&str, &str)) -> Checkpoint {
    Checkpoint::open(snapshot(hub, &["*.json", "*.safetensors"])).unwrap()
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

fn device() -> Device {
    furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 })
}

fn causal(checkpoint: &Checkpoint, device: &mut Device) -> CausalLM<device::Dram> {
    CausalLM::<host::Storage>::new(checkpoint, decoder::Options::new())
        .unwrap()
        .to_device(device)
        .unwrap()
}

fn load_refusal(checkpoint: &Checkpoint) -> Error {
    let model = CausalLM::<host::Storage>::new(checkpoint, decoder::Options::new()).unwrap();
    model.to_host().map(drop).unwrap_err()
}

async fn batch(
    device: &mut Device,
    entries: &[(&[u32], (usize, &[i32]), Keep)],
) -> (Input, Vec<Sequence>) {
    let mut ids = Vec::new();
    let mut sequences = Vec::with_capacity(entries.len());
    for &(blocks, (cached, tokens), ref keep) in entries {
        ids.extend_from_slice(tokens);
        sequences.push(Sequence {
            len: tokens.len().try_into().unwrap(),
            past: cached,
            cache: vec![cache::Table::Paged(blocks.to_vec())],
            position: Position::Sequential,
            mask: Mask::Causal,
            keep: keep.clone(),
            adapter: None,
            sampling: None,
        });
    }
    let bytes: Vec<u8> = ids.iter().flat_map(|token| token.to_le_bytes()).collect();
    let stored = Tensor::<host::Storage>::from_bytes(bytes, vec![ids.len()], Dtype::I32).unwrap();
    let ids = stored.to_device(device).await.unwrap();
    (Input::Ids(ids), sequences)
}

async fn token(device: &mut Device, tokens: Tensor) -> i32 {
    let host = tokens.to_host(device).await.unwrap();
    i32::from_le_bytes(host.bytes().unwrap().try_into().unwrap())
}

async fn hidden_rows(device: &mut Device, rows: Tensor) -> Vec<Vec<f32>> {
    assert_eq!(rows.dtype(), Dtype::Bf16);
    let width = rows.shape()[1];
    hidden_flat(device, rows)
        .await
        .chunks(width)
        .map(<[f32]>::to_vec)
        .collect()
}

async fn hidden_flat(device: &mut Device, rows: Tensor) -> Vec<f32> {
    let host = rows
        .to_host(device)
        .await
        .unwrap()
        .bytes()
        .unwrap()
        .to_vec();
    (host.as_chunks::<2>().0.iter())
        .map(|&bytes| bf16::from_bits(u16::from_le_bytes(bytes)).to_f32())
        .collect()
}

async fn greedy(
    device: &mut Device,
    model: &CausalLM<device::Dram>,
    cache: &mut Cache,
    positions: Range<usize>,
) -> Vec<i32> {
    assert!(
        positions.start < QWEN.len(),
        "decoding starts within the prompt"
    );
    let mut selected = Vec::new();
    for position in positions {
        let input = QWEN.get(position).or(selected.last()).copied().unwrap();
        let call = batch(
            device,
            &[(&BLOCKS[..], (position, &[input][..]), Keep::Last)],
        )
        .await;
        let tokens = run!(model, device, cache, &call);
        selected.push(token(device, tokens).await);
    }
    selected
}

fn reranker(directory: &Path) -> Checkpoint {
    let overridden = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        let link = overridden.path().join(path.file_name().unwrap());
        std::os::unix::fs::symlink(path, link).unwrap();
    }
    let path = overridden.path().join("config.json");
    let mut config: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let overrides: Value = serde_json::from_str(RERANKER).unwrap();
    for (key, value) in overrides.as_object().unwrap() {
        config[key] = value.clone();
    }
    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, config.to_string()).unwrap();
    Checkpoint::open(overridden.path()).unwrap()
}

struct Peft {
    config: Value,
    factors: Vec<(String, [Vec<f32>; 2])>,
    scale: f32,
}

impl Peft {
    fn new(seed: u64, rank: usize, alpha: f32, rslora: bool, targets: &[&str]) -> Self {
        let factors = LORA_ADAPTED
            .flat_map(|layer| {
                (LORA_MODULES.iter().enumerate())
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
        let views = (tensors.iter()).map(|(name, shape, data)| {
            (
                name,
                TensorView::new(safetensors::Dtype::F32, shape.clone(), data),
            )
        });
        let views: Vec<_> = views.map(|(name, view)| (name, view.unwrap())).collect();
        let file = directory.join("adapter_model.safetensors");
        std::fs::write(file, safetensors::serialize(views, None).unwrap()).unwrap();
        let config = directory.join("adapter_config.json");
        std::fs::write(config, self.config.to_string()).unwrap();
        Checkpoint::open(directory).unwrap()
    }

    fn merged(&self, base: &Checkpoint) -> Checkpoint {
        let mut merged = base.clone();
        for (name, stored) in &mut merged.tensors {
            let module = name.strip_suffix(".weight");
            let update = (self.factors.iter()).find(|(path, _)| Some(path.as_str()) == module);
            let Some((_, [a, b])) = update else {
                continue;
            };
            let &[_, inputs] = stored.shape() else {
                panic!("{name} is a matrix")
            };
            let rank = a.len() / inputs;
            let weight = stored.bytes().as_chunks::<2>().0.iter();
            let data = (weight.enumerate())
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
                .collect();
            *stored =
                Tensor::<host::Storage>::from_bytes(data, stored.shape().to_vec(), stored.dtype())
                    .unwrap();
        }
        merged
    }
}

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

fn lora_base(checkpoint: &Checkpoint, device: &mut Device) -> Decoder<device::Dram> {
    let options = decoder::Options::new()
        .architecture("Qwen3Model")
        .adapters();
    Decoder::<host::Storage>::new(checkpoint, options)
        .unwrap()
        .to_device(device)
        .unwrap()
}

async fn lora_run(
    model: &Decoder<device::Dram>,
    device: &mut Device,
    cache: &mut Cache,
    entries: &[(usize, Option<&Adapter>)],
) -> Tensor {
    let mut ids = Vec::new();
    let mut sequences = Vec::with_capacity(entries.len());
    for &(index, adapter) in entries {
        ids.extend_from_slice(LORA_PROMPTS[index]);
        sequences.push(Sequence {
            len: LORA_PROMPTS[index].len().try_into().unwrap(),
            past: 0,
            cache: vec![cache::Table::Paged(vec![index as u32])],
            position: Position::Sequential,
            mask: Mask::Causal,
            keep: Keep::All,
            adapter: adapter.cloned(),
            sampling: None,
        });
    }
    let bytes: Vec<u8> = ids.iter().flat_map(|token| token.to_le_bytes()).collect();
    let stored = Tensor::<host::Storage>::from_bytes(bytes, vec![ids.len()], Dtype::I32).unwrap();
    let input = Input::Ids(stored.to_device(device).await.unwrap());
    let metadata = model
        .metadata(&sequences, &[&*cache])
        .unwrap()
        .to_device(device)
        .await
        .unwrap();
    model
        .forward(device, &input, &metadata, &mut [cache])
        .unwrap()
}

fn distance(left: &[f32], right: &[f32]) -> f32 {
    (left.iter().zip(right))
        .map(|(l, r)| (l - r) * (l - r))
        .sum::<f32>()
        .sqrt()
}
