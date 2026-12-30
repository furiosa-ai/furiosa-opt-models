//! Qwen3 in BF16 through the engine's Rust API: the model each published checkpoint selects, loaded
//! and decoded, a request a call and several in one; a dropped model's memory freed and a new load
//! serving its cache; the smaller root and a layer loaded alone; each reranker's score and
//! each embedding checkpoint's last row; a batch-invariant load's rows; and the choices refused
//! before any weight is read.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use furiosa_opt_models::decoder::{self, Cache, Input, Keep, Mask, Position, Sequence, cache};
use furiosa_opt_models::{
    CausalLM, Checkpoint, Classifier, Decoder, Dtype, Error, Tensor, device, host,
};
use furiosa_opt_std::prelude::{Device, Topology, bf16};

/// "Instruct: Given a web search query, retrieve relevant passages that answer the query
/// Query:What is the capital of China?" in Qwen3's tokens.
const QWEN: [i32; 25] = [
    641, 1235, 25, 16246, 264, 3482, 2711, 3239, 11, 17179, 9760, 46769, 429, 4226, 279, 3239,
    11361, 25, 3838, 374, 279, 6722, 315, 5616, 30,
];

/// A published Qwen3 checkpoint at the hub revision these tests read, and its greedy continuation
/// of `QWEN` in BF16: Transformers' `generate(max_new_tokens=8, do_sample=False)` on the CPU of
/// `AutoModelForCausalLM.from_pretrained(.., dtype=torch.bfloat16)`.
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

/// A published Qwen3 embedding checkpoint at the hub revision these tests read, and the eight
/// largest components of its normalized embedding of `EMBEDDED`, by feature: the last row of
/// Transformers' `AutoModel.from_pretrained(.., dtype=torch.bfloat16)` `last_hidden_state` on the
/// CPU.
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

/// The request's history blocks, out of the seven the cache holds, in history order: 96 positions.
const BLOCKS: [u32; 6] = [2, 0, 5, 3, 6, 1];

/// The blocks the cache holds.
const CACHED: usize = 7;

/// The directory of the files of hub checkpoint `repo` at `revision` that `include` matches,
/// fetched into the hub cache once.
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

/// The checkpoint of hub `repo` at `revision`, weights included.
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

/// The decoder `checkpoint` selects loaded onto `device`.
fn causal(checkpoint: &Checkpoint, device: &mut Device) -> CausalLM<device::Dram> {
    CausalLM::<host::Storage>::new(checkpoint, decoder::Options::new())
        .unwrap()
        .to_device(device)
        .unwrap()
}

/// One call's operands: each entry appends `tokens` after the `cached` positions of the history in
/// `blocks`, keeping `keep`.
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
        });
    }
    let bytes: Vec<u8> = ids.iter().flat_map(|token| token.to_le_bytes()).collect();
    let stored = Tensor::<host::Storage>::from_bytes(bytes, vec![ids.len()], Dtype::I32).unwrap();
    let ids = stored.to_device(device).await.unwrap();
    (Input::Ids(ids), sequences)
}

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

/// The I32 token of a one-row output, read back once its call completed.
async fn token(device: &mut Device, tokens: Tensor) -> i32 {
    let host = tokens.to_host(device).await.unwrap();
    i32::from_le_bytes(host.bytes().unwrap().try_into().unwrap())
}

/// The values of a call's kept BF16 rows, read back once the call completed, a vector a row.
async fn hidden(device: &mut Device, rows: Tensor) -> Vec<Vec<f32>> {
    assert_eq!(rows.dtype(), Dtype::Bf16);
    let width = rows.shape()[1];
    let host = rows
        .to_host(device)
        .await
        .unwrap()
        .bytes()
        .unwrap()
        .to_vec();
    let values: Vec<f32> = (host.as_chunks::<2>().0.iter())
        .map(|&value| bf16::from_bits(u16::from_le_bytes(value)).to_f32())
        .collect();
    values.chunks(width).map(<[f32]>::to_vec).collect()
}

/// The token `model` selects at each of `positions`, one position a call on `cache`: a prompt
/// position appends the prompt's token, a later one the token selected before it.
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

// # The model a checkpoint selects

/// Each published checkpoint, loaded by the options' selection and decoded one position a call
/// through a scattered block table, continues the prompt with Transformers' greedy tokens.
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
        let mut cache = Cache::new(&device, &model.spec().cache[0], CACHED).unwrap();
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

/// One step with a fresh shared-prefix conflict partitions into sequential launches and assembles
/// kept outputs from both launches in step order.
#[test]
fn multi_launch_step_assembles_kept_rows_across_cache_conflict() {
    let checkpoint = checkpoint((QWEN3_0_6B.repo, QWEN3_0_6B.revision));
    let mut device = device();
    let model = causal(&checkpoint, &mut device);
    runtime().block_on(async {
        let mut cache = Cache::new(&device, &model.spec().cache[0], CACHED).unwrap();
        let split = 16;
        let step = batch(
            &mut device,
            &[
                (&[0], (0, &QWEN[..split]), Keep::Last),
                (&[0, 1], (split, &QWEN[split..]), Keep::Last),
            ],
        )
        .await;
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

        let mut single = Cache::new(&device, &model.spec().cache[0], CACHED).unwrap();
        let first = batch(&mut device, &[(&[0], (0, &QWEN[..split]), Keep::Last)]).await;
        let first_out = run!(&model, &mut device, &mut single, &first);
        let expected_first = token(&mut device, first_out).await;
        assert_eq!(tokens[0], expected_first);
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
    // Each request: its sequence, the positions cached before the call, the rows it appends, those
    // it keeps and its blocks; the first appends across a block, the second's history crosses one.
    let requests: [(&[i32], usize, usize, Range<usize>, [u32; 2]); 2] = [
        (&QWEN[..20], 14, 5, 0..4, [3, 1]),
        (&QWEN[2..], 17, 5, 0..5, [0, 2]),
    ];
    // The paths differ only in the order of their sums, less than this device differs from
    // Transformers, whose final hidden rows the embedding contract test holds to a cosine of 0.999.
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
        // The same budget in length: a difference within the chord of the bound's angle.
        let agrees = finite && cosine >= 0.999 && relative <= (2.0 * (1.0 - 0.999_f64)).sqrt();
        (agrees, cosine, relative)
    };
    let agree = |got: &[f32], want: &[f32]| {
        let (agrees, cosine, relative) = agreement(got, want);
        assert!(agrees, "cosine {cosine}, relative L2 {relative}");
    };
    runtime().block_on(async {
        // Every row of each sequence, fed one row a call.
        let mut cache = Cache::new(&mut device, &body.spec().cache[0], CACHED).unwrap();
        let mut alone = Vec::new();
        for (tokens, .., blocks) in &requests {
            let mut rows = Vec::new();
            for position in 0..tokens.len() {
                let token = &tokens[position..=position];
                let call =
                    batch(&mut device, &[(&blocks[..], (position, token), Keep::Last)]).await;
                let row = run!(&body, &mut device, &mut cache, &call);
                rows.extend(hidden(&mut device, row).await);
            }
            alone.push(rows);
        }
        let row = &alone[0][0];
        let doubled: Vec<f32> = row.iter().map(|value| 2.0 * value).collect();
        assert!(agreement(row, row).0 && !agreement(&doubled, row).0);
        // The same histories, then one call of both requests' rows, then each one's next row.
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
        let packed = hidden(&mut device, rows).await;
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
            agree(&hidden(&mut device, row).await[0], &rows[next]);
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

// # A smaller root and a subtree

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
            let host = rows
                .to_host(device)
                .await
                .unwrap()
                .bytes()
                .unwrap()
                .to_vec();
            host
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

/// A published Qwen3 sequence classifier at the hub revision these tests read, whether it is an
/// original reranker, which vLLM serves as a classifier of its `no` and `yes` tokens, and the
/// score of its last row of `RERANKED` in BF16 on the CPU: Transformers' causal logit of `yes`
/// less that of `no` for a reranker, else its sequence classifier's logit.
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

/// The 0.6B reranker converted to a score head, its weights stored in FP32.
const QWEN3_RERANKER_0_6B_SEQ_CLS: Scorer = Scorer {
    repo: "tomaarsen/Qwen3-Reranker-0.6B-seq-cls",
    revision: "6a5829f5079c66e78d911e06fe21931cc00232f7",
    reranker: false,
    score: 7.6562,
};

/// The overrides vLLM serves an original Qwen3 reranker with.
const RERANKER: &str = r#"{"architectures": ["Qwen3ForSequenceClassification"],
    "classifier_from_token": ["no", "yes"], "is_original_qwen3_reranker": true}"#;

/// The checkpoint of `directory`, an original reranker's, with `RERANKER` over its config, whose
/// tokens reading the directory resolves.
fn reranker(directory: &Path) -> Checkpoint {
    let overridden = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        let link = overridden.path().join(path.file_name().unwrap());
        std::os::unix::fs::symlink(path, link).unwrap();
    }
    let path = overridden.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let overrides: serde_json::Value = serde_json::from_str(RERANKER).unwrap();
    for (key, value) in overrides.as_object().unwrap() {
        config[key] = value.clone();
    }
    // The link, not the snapshot's file, gives way to the overridden config.
    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, config.to_string()).unwrap();
    Checkpoint::open(overridden.path()).unwrap()
}

// # Scores

/// Each published classifier, under the config vLLM serves it with, loads as the sequence
/// classifier its config selects; the score of its last row of `RERANKED` is Transformers'.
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

/// Each published embedding checkpoint, stored without the causal class's `model` scope, loads as
/// the base model a pooling server selects; its last row of `EMBEDDED`, normalized, has
/// Transformers' largest components.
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

/// Under a batch-invariant load the base model returns a request's rows with the same bits
/// whatever shares its calls: its 40-token prompt alone in 16-row calls, then in chunks of 5, 10,
/// 3, 12 and 10 rows at the end, start, middle and second row of calls beside other prompts'
/// rows and decode rows, one of them over a 1,100-position history.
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
    // The followed request's blocks, two other prompts', and the long history's.
    let (followed, first, second) = ([0, 1, 2], [3, 4], [5, 6]);
    let long: Vec<u32> = (7..77).collect();
    let tokens: Vec<i32> = (0..40).map(|at| 1000 + 37 * at).collect();
    let prompt: Vec<i32> = (0..20).map(|at| 5000 + 11 * at).collect();
    runtime().block_on(async {
        let mut cache = Cache::new(&mut device, &model.spec().cache[0], 80).unwrap();
        let mut call = async |device: &mut Device, batch: (Input, Vec<Sequence>)| {
            let rows = run!(&model, device, &mut cache, &batch);
            let host = rows
                .to_host(device)
                .await
                .unwrap()
                .bytes()
                .unwrap()
                .to_vec();
            host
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

// # Refusals, before any weight is read

/// Every choice the options refuse is reported from the config alone: the checkpoint here holds no
/// tensor, so a read would be `Missing`.
#[test]
fn refusals_read_no_weight() {
    let directory = tempfile::tempdir().unwrap();
    let config = std::fs::read(
        snapshot((QWEN3_0_6B.repo, QWEN3_0_6B.revision), &["config.json"]).join("config.json"),
    )
    .unwrap();
    std::fs::write(directory.path().join("config.json"), &config).unwrap();
    let checkpoint = Checkpoint::open(directory.path()).unwrap();

    let selected = CausalLM::<host::Storage>::new(&checkpoint, decoder::Options::new()).unwrap();
    let spec = selected.spec();
    assert_eq!(
        (spec.architecture, spec.size, spec.chips),
        ("Qwen3ForCausalLM", "0.6B", 1)
    );

    let refused = |result: Result<(), Error>| match result {
        Err(Error::InvalidData { name, reason }) => ("invalid", name, reason),
        Err(Error::InvalidInput(message)) => {
            let (name, reason) = message.split_once(": ").unwrap();
            ("input", name.to_owned(), reason.to_owned())
        }
        Err(Error::Unsupported { name, reason }) => ("unsupported", name, reason),
        other => panic!("{other:?} is no refusal of a choice"),
    };
    let open =
        |options: decoder::Options| CausalLM::<host::Storage>::new(&checkpoint, options).map(drop);
    let named = |name: &str| open(decoder::Options::new().architecture(name));
    let edited = |edit: fn(&mut serde_json::Value)| {
        let mut edited: serde_json::Value = serde_json::from_slice(&config).unwrap();
        edit(&mut edited);
        let checkpoint = Checkpoint {
            configs: [("config.json".into(), edited)].into(),
            ..Default::default()
        };
        CausalLM::<host::Storage>::new(&checkpoint, decoder::Options::new()).map(drop)
    };
    // Every implementation of the name refuses the width, in the registry's order: the BF16 sizes,
    // the block-scaled 8B, and those a load quantizes.
    let widths = [1024, 2048, 2560, 4096, 4096, 1024, 2048, 2560].map(|width| {
        format!("config.json: unsupported, hidden_size: found 1000, compiled {width}")
    });
    let cases = [
        (
            named("NoSuchModel"),
            (
                "unsupported",
                "NoSuchModel",
                "no model of this kind is implemented".into(),
            ),
        ),
        (
            named("ApertusForCausalLM"),
            (
                "unsupported",
                "ApertusForCausalLM",
                "no model of this kind is implemented".into(),
            ),
        ),
        (
            open(decoder::Options::new().chips(0)),
            (
                "input",
                "chips",
                "a model loads onto at least one chip".into(),
            ),
        ),
        (
            open(decoder::Options::new().chips(4)),
            (
                "unsupported",
                "chips",
                "the Qwen3ForCausalLM 0.6B implementation runs on 1 chips, not 4".into(),
            ),
        ),
        (
            open(decoder::Options::new().kv_cache(Dtype::F8E4M3)),
            (
                "unsupported",
                "kv_cache",
                "every implementation caches keys and values in BF16".into(),
            ),
        ),
        (
            edited(|config| config["hidden_size"] = 1000.into()),
            (
                "invalid",
                "Qwen3ForCausalLM",
                format!(
                    "no implementation serves the checkpoint: {}",
                    widths.join("; ")
                ),
            ),
        ),
        (
            edited(|config| drop(config.as_object_mut().unwrap().remove("architectures"))),
            (
                "invalid",
                "config.json:architectures",
                "the config names no architecture".into(),
            ),
        ),
    ];
    for (result, (kind, name, reason)) in cases {
        assert_eq!(refused(result), (kind, name.to_string(), reason));
    }
}
