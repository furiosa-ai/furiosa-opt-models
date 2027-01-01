//! Llama and Mistral device continuations in BF16, FP8, and NVFP4 through the engine's Rust API.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Instant;

use furiosa_opt_models::decoder::{self, Cache, Input, Keep, Mask, Position, Sequence, cache};
use furiosa_opt_models::{CausalLM, Checkpoint, Dtype, Tensor, host};
use furiosa_opt_std::prelude::{Device, Topology};

const LLAMA: (&str, &str) = (
    "NousResearch/Meta-Llama-3-8B",
    "315b20096dc791d381d514deb5f8bd9c8d6d3061",
);
const MISTRAL: (&str, &str) = (
    "mistralai/Mistral-7B-v0.3",
    "caa1feb0e54d415e2df31207e5f4e273e33509b1",
);
const LLAMA_FP8: (&str, &str) = (
    "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic",
    "442e7f522277df12f53d63e8384087af31fbfc4b",
);
const LLAMA_NVFP4: (&str, &str) = (
    "nvidia/Llama-3.1-8B-Instruct-NVFP4",
    "bdb54e24298451af785c0ac63c1b485e9b7400a2",
);

/// "Instruct: Given a web search query, retrieve relevant passages that answer the query
/// Query:What is the capital of China?" in Llama 3's tokens, after its begin-of-text token.
const PROMPT: [i32; 27] = [
    128000, 644, 1257, 25, 16644, 264, 3566, 2778, 3319, 11, 17622, 9959, 47869, 430, 4320, 279,
    3319, 198, 2929, 25, 3923, 374, 279, 6864, 315, 5734, 30,
];

/// Llama-3-8B's greedy continuation of `PROMPT` in BF16.
const BF16_CONTINUATION: [i32; 8] = [22559, 25, 27647, 198, 2929, 25, 3923, 374];

/// `PROMPT`'s text in Mistral's tokens, after its begin-of-sequence token.
const MISTRAL_PROMPT: [i32; 28] = [
    1, 1328, 2124, 29515, 13396, 1032, 5454, 4240, 6477, 29493, 20900, 9366, 2223, 2059, 1137,
    5140, 1040, 6477, 781, 4062, 29515, 3963, 1117, 1040, 6333, 1070, 5845, 29572,
];

/// Mistral-7B v0.3's greedy continuation of `MISTRAL_PROMPT`.
const MISTRAL_CONTINUATION: [i32; 8] = [781, 15536, 29496, 1208, 2223, 2059, 29515, 781];

/// Independent PyTorch W8A8 reference using the frozen token quantizer, FP32 attention scores
/// through softmax, and BF16 O/MLP partial-storage boundaries.
const FP8_CONTINUATION: [i32; 8] = [720, 12465, 425, 220, 16, 25, 27647, 374];

/// Eight greedy tokens from the independent PyTorch W4A16 reference for the pinned checkpoint.
const NVFP4_CONTINUATION: [i32; 8] = [720, 12465, 1154, 512, 12465, 425, 220, 16];

/// The request's history blocks, out of the four the cache holds, in history order.
const BLOCKS: [u32; 3] = [2, 0, 3];

// # BF16 continuations

/// Llama-3-8B continues the prompt with Transformers' greedy tokens.
#[test]
fn llama3_8b_continues_the_prompt() {
    assert_eq!(
        continuation(LLAMA, &PROMPT, BF16_CONTINUATION.len()),
        BF16_CONTINUATION
    );
}

/// Mistral-7B v0.3 continues the prompt with Transformers' greedy tokens; its snapshot also holds
/// Mistral's own consolidated file, which the index leaves out.
#[test]
fn mistral_7b_continues_the_prompt() {
    assert_eq!(
        continuation(MISTRAL, &MISTRAL_PROMPT, MISTRAL_CONTINUATION.len()),
        MISTRAL_CONTINUATION
    );
}

// # FP8 continuation

#[test]
fn continues_the_prompt_with_token_dynamic_fp8() {
    let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
    let model = CausalLM::<host::Storage>::new(&checkpoint(LLAMA_FP8), decoder::Options::new())
        .unwrap()
        .to_device(&mut device)
        .unwrap();
    runtime().block_on(async {
        // "The capital of France is Paris. " repeated 80 times, then
        // "Question: What is the capital of France? Answer:". This crosses a span boundary.
        let mut long = vec![128000, 791, 6864, 315, 9822, 374, 12366, 13];
        long.extend([578, 6864, 315, 9822, 374, 12366, 13].repeat(79));
        long.extend([16225, 25, 3639, 374, 279, 6864, 315, 9822, 30, 22559, 25]);
        for (prompt, expected) in [
            (PROMPT.to_vec(), FP8_CONTINUATION),
            (long, [12366, 13, 578, 6864, 315, 9822, 374, 12366]),
        ] {
            let count = (prompt.len() + expected.len()).div_ceil(16);
            let blocks: Vec<u32> = (0..count as u32).rev().collect();
            let mut cache = Cache::new(&mut device, &model.spec().cache[0], count).unwrap();
            let (mut ids, mut cached, mut generated) = (prompt, 0, Vec::new());
            for _ in expected {
                let output = step(
                    &model,
                    &mut device,
                    &mut cache,
                    &ids,
                    vec![sequence(ids.len(), cached, &blocks, Keep::Last)],
                )
                .await;
                let selected = tokens(&mut device, output).await[0];
                cached += ids.len();
                generated.push(selected);
                ids = vec![selected];
            }
            assert_eq!(generated, expected);
        }
    });
}

// # NVFP4 continuations

#[test]
fn continues_the_prompt_with_w4a16_tokens() {
    let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
    let model = CausalLM::<host::Storage>::new(&nvfp4_checkpoint(), decoder::Options::new())
        .unwrap()
        .to_device(&mut device)
        .unwrap();
    runtime().block_on(async {
        for chunk in [1, PROMPT.len()] {
            let count = (PROMPT.len() + NVFP4_CONTINUATION.len()).div_ceil(16);
            let blocks: Vec<u32> = (0..count as u32).rev().collect();
            let mut cache = Cache::new(&mut device, &model.spec().cache[0], count).unwrap();
            let (mut cached, mut selected) = (0, 0);
            for ids in PROMPT.chunks(chunk) {
                let output = step(
                    &model,
                    &mut device,
                    &mut cache,
                    ids,
                    vec![sequence(ids.len(), cached, &blocks, Keep::Last)],
                )
                .await;
                selected = tokens(&mut device, output).await[0];
                cached += ids.len();
            }
            let mut got = vec![selected];
            for _ in 1..NVFP4_CONTINUATION.len() {
                let output = step(
                    &model,
                    &mut device,
                    &mut cache,
                    &[selected],
                    vec![sequence(1, cached, &blocks, Keep::Last)],
                )
                .await;
                selected = tokens(&mut device, output).await[0];
                got.push(selected);
                cached += 1;
            }
            assert_eq!(got, NVFP4_CONTINUATION, "prefill chunk {chunk}");
        }
    });
}

/// Under a batch-invariant load the prompt decodes the same greedy tokens alone (27-row prefill,
/// 1-row decode) as behind 15 other prompts (64-row and 23-row chunked prefills, 16-row decode).
#[test]
fn batch_invariant_tokens_keep_their_bits() {
    let checkpoint = nvfp4_checkpoint();
    let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
    let model =
        CausalLM::<host::Storage>::new(&checkpoint, decoder::Options::new().batch_invariant())
            .unwrap()
            .to_device(&mut device)
            .unwrap();
    runtime().block_on(async {
        let count = (PROMPT.len() + NVFP4_CONTINUATION.len()).div_ceil(16);
        let blocks: Vec<u32> = (0..count as u32).collect();
        let mut cache = Cache::new(&mut device, &model.spec().cache[0], count).unwrap();
        let output = step(
            &model,
            &mut device,
            &mut cache,
            &PROMPT,
            vec![sequence(PROMPT.len(), 0, &blocks, Keep::Last)],
        )
        .await;
        let mut selected = tokens(&mut device, output).await[0];
        let mut alone = vec![selected];
        for step_index in 1..NVFP4_CONTINUATION.len() {
            let output = step(
                &model,
                &mut device,
                &mut cache,
                &[selected],
                vec![sequence(
                    1,
                    PROMPT.len() + step_index - 1,
                    &blocks,
                    Keep::Last,
                )],
            )
            .await;
            selected = tokens(&mut device, output).await[0];
            alone.push(selected);
        }

        let others = 15;
        let followed: Vec<u32> = (others as u32..(others + count) as u32).collect();
        let mut cache = Cache::new(&mut device, &model.spec().cache[0], others + count).unwrap();
        let (mut ids, mut sequences) = (Vec::new(), Vec::with_capacity(others + 1));
        for index in 0..others {
            ids.extend_from_slice(&[128000, 300 + index as i32, 9]);
            sequences.push(sequence(3, 0, &[index as u32], Keep::Last));
        }
        ids.extend_from_slice(&PROMPT[..19]);
        sequences.push(sequence(19, 0, &followed, Keep::None));
        let output = step(&model, &mut device, &mut cache, &ids, sequences).await;
        let mut peers = tokens(&mut device, output).await;
        assert_eq!(peers.len(), others);

        let (mut ids, mut sequences) = (Vec::new(), Vec::with_capacity(others + 1));
        for (index, &token) in peers.iter().enumerate() {
            ids.push(token);
            sequences.push(sequence(1, 3, &[index as u32], Keep::Last));
        }
        ids.extend_from_slice(&PROMPT[19..]);
        sequences.push(sequence(PROMPT.len() - 19, 19, &followed, Keep::Last));
        let output = step(&model, &mut device, &mut cache, &ids, sequences).await;
        let step_tokens = tokens(&mut device, output).await;
        assert_eq!(step_tokens.len(), others + 1);
        peers = step_tokens[..others].to_vec();
        let mut selected = step_tokens[others];
        let mut shared = vec![selected];

        for step_index in 1..NVFP4_CONTINUATION.len() {
            let (mut ids, mut sequences) = (Vec::new(), Vec::with_capacity(others + 1));
            for (index, &token) in peers.iter().enumerate() {
                ids.push(token);
                sequences.push(sequence(1, 3 + step_index, &[index as u32], Keep::Last));
            }
            ids.push(selected);
            sequences.push(sequence(
                1,
                PROMPT.len() + step_index - 1,
                &followed,
                Keep::Last,
            ));
            let output = step(&model, &mut device, &mut cache, &ids, sequences).await;
            let step_tokens = tokens(&mut device, output).await;
            assert_eq!(step_tokens.len(), others + 1);
            peers = step_tokens[..others].to_vec();
            selected = step_tokens[others];
            shared.push(selected);
        }
        assert_eq!(shared, alone);
    });
}

// # Helpers

fn snapshot((repository, revision): (&str, &str), include: &[&str]) -> PathBuf {
    let mut command = Command::new("uvx");
    command.args(["--from", "huggingface-hub", "hf", "download"]);
    command.args([repository, "--revision", revision, "--quiet"]);
    for pattern in include {
        command.args(["--include", pattern]);
    }
    let output = command
        .stderr(Stdio::inherit())
        .output()
        .expect("uvx fetches the test checkpoint");
    assert!(output.status.success(), "the {repository} download failed");
    String::from_utf8(output.stdout).unwrap().trim().into()
}

fn checkpoint(hub: (&str, &str)) -> Checkpoint {
    Checkpoint::open(snapshot(hub, &["*.json", "*.safetensors"])).unwrap()
}

fn nvfp4_checkpoint() -> Checkpoint {
    let mut checkpoint = checkpoint(LLAMA_NVFP4);
    let config = checkpoint.configs.get_mut("config.json").unwrap();
    let declared = &mut config["quantization_config"];
    declared["quant_algo"] = "W4A16_NVFP4".into();
    declared["config_groups"]["group_0"]["input_activations"] = serde_json::Value::Null;
    checkpoint
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

fn sequence(len: usize, cached: usize, blocks: &[u32], keep: Keep) -> Sequence {
    Sequence {
        len: len.try_into().unwrap(),
        past: cached,
        cache: vec![cache::Table::Paged(blocks.to_vec())],
        position: Position::Sequential,
        mask: Mask::Causal,
        keep,
        adapter: None,
        sampling: None,
    }
}

async fn step(
    model: &CausalLM,
    device: &mut Device,
    cache: &mut Cache,
    ids: &[i32],
    sequences: Vec<Sequence>,
) -> Tensor {
    let bytes = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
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

async fn tokens(device: &mut Device, buffer: Tensor) -> Vec<i32> {
    let bytes = buffer
        .to_host(device)
        .await
        .unwrap()
        .bytes()
        .unwrap()
        .to_vec();
    bytes
        .chunks_exact(4)
        .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

async fn call_inputs(device: &mut Device, token: i32, position: usize) -> (Input, Sequence) {
    let stored =
        Tensor::<host::Storage>::from_bytes(token.to_le_bytes().to_vec(), vec![1], Dtype::I32)
            .unwrap();
    let ids = stored.to_device(device).await.unwrap();
    let sequence = Sequence {
        len: NonZeroUsize::MIN,
        past: position,
        cache: vec![cache::Table::Paged(BLOCKS.to_vec())],
        position: Position::Sequential,
        mask: Mask::Causal,
        keep: Keep::Last,
        adapter: None,
        sampling: None,
    };
    (Input::Ids(ids), sequence)
}

async fn token(device: &mut Device, tokens: Tensor) -> i32 {
    let host = tokens.to_host(device).await.unwrap();
    i32::from_le_bytes(host.bytes().unwrap().try_into().unwrap())
}

fn continuation(hub: (&str, &str), prompt: &[i32], count: usize) -> Vec<i32> {
    let checkpoint = checkpoint(hub);
    let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
    let model = CausalLM::<host::Storage>::new(&checkpoint, decoder::Options::new())
        .unwrap()
        .to_device(&mut device)
        .unwrap();
    runtime().block_on(async {
        let mut cache = Cache::new(&mut device, &model.spec().cache[0], 4).unwrap();
        let (mut selected, mut continued, mut steps) = (0, Vec::new(), Vec::new());
        for position in 0..prompt.len() + count - 1 {
            let input = prompt.get(position).copied().unwrap_or(selected);
            let (input, sequence) = call_inputs(&mut device, input, position).await;
            let metadata = model
                .metadata(&[sequence], &[&cache])
                .unwrap()
                .to_device(&mut device)
                .await
                .unwrap();
            let start = Instant::now();
            let tokens = model
                .forward(&mut device, &input, &metadata, &mut [&mut cache])
                .unwrap();
            selected = token(&mut device, tokens).await;
            steps.push(start.elapsed());
            if position + 1 >= prompt.len() {
                continued.push(selected);
            }
        }
        // The wall time of a call, its token read back included, past the first call's builds.
        let mut later = steps[1..].to_vec();
        later.sort();
        eprintln!(
            "call: first {:?}, median {:?}, min {:?}",
            steps[0],
            later[later.len() / 2],
            later[0]
        );
        continued
    })
}
