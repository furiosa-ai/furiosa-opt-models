//! A short W4A16 continuation through the engine, with inline input and expected tokens.
use furiosa_opt_engine::decoder::{self, Cache, HbmTensor, Instance, Keep, Model, Request, Rows};
use furiosa_opt_engine::{AsyncModule, Checkpoint, Decoder, Tiling};
use furiosa_opt_models::models::decoder::attention::Geometry;
use furiosa_opt_models::models::decoder::attention::llama::nvfp4::{self, ForCausalLM};
use furiosa_opt_std::prelude::{AxisName, Device, HostBufferSlice, Topology, bf16};
use safetensors::Dtype;
use std::{
    path::PathBuf,
    process::{Command, Stdio},
};

const REPO: &str = "nvidia/Llama-3.1-8B-Instruct-NVFP4";
const REVISION: &str = "bdb54e24298451af785c0ac63c1b485e9b7400a2";
/// "Instruct: Given a web search query, retrieve relevant passages that answer the query
/// Query:What is the capital of China?" in Llama's tokens, after begin-of-text.
const PROMPT: [i32; 27] = [
    128000, 644, 1257, 25, 16644, 264, 3566, 2778, 3319, 11, 17622, 9959, 47869, 430, 4320, 279,
    3319, 198, 2929, 25, 3923, 374, 279, 6864, 315, 5734, 30,
];
/// Eight greedy tokens from the independent PyTorch W4A16 reference for the pinned checkpoint.
const CONTINUATION: [i32; 8] = [720, 12465, 1154, 512, 12465, 425, 220, 16];

async fn logit_argmax(device: &mut Device, scores: HbmTensor) -> usize {
    type Vocabulary = <nvfp4::Size as Geometry>::Vocabulary;
    assert_eq!(scores.shape, [1, Vocabulary::SIZE]);
    assert_eq!(scores.dtype, Dtype::BF16);
    let mut bytes = vec![0; scores.buffer.size()];
    scores
        .buffer
        .to_host(&mut device.pdma)
        .output(&mut bytes[..])
        .await
        .unwrap();
    bytes
        .chunks_exact(2)
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (token, bits)| {
            let score = bf16::from_bits(u16::from_le_bytes(bits.try_into().unwrap())).to_f32();
            if score > best.1 { (token, score) } else { best }
        })
        .0
}
fn checkpoint() -> Checkpoint {
    let output = Command::new("uvx")
        .args([
            "--from",
            "huggingface-hub",
            "hf",
            "download",
            REPO,
            "--revision",
            REVISION,
            "--quiet",
            "--include",
            "*.json",
            "--include",
            "*.safetensors",
        ])
        .stderr(Stdio::inherit())
        .output()
        .expect("hf downloads the pinned checkpoint");
    assert!(output.status.success());
    let path: PathBuf = String::from_utf8(output.stdout).unwrap().trim().into();
    Checkpoint::new(path, None).unwrap()
}
async fn request(
    device: &mut Device,
    ids: &[i32],
    cached: usize,
    blocks: &[u32],
    keep: Keep,
) -> Request {
    let bytes: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    let ids = HostBufferSlice::from(&bytes[..])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    Request {
        rows: vec![blocks.to_vec()],
        cached,
        tokens: Rows::new(&ids, 0..bytes.len() / 4).unwrap(),
        keep,
        adapter: None,
        positions: None,
        mask: None,
        overrides: Vec::new(),
    }
}
async fn tokens(device: &mut Device, buffer: HbmTensor) -> Vec<i32> {
    let mut bytes = vec![0; buffer.buffer.size()];
    buffer
        .buffer
        .to_host(&mut device.pdma)
        .output(&mut bytes[..])
        .await
        .unwrap();
    bytes
        .chunks_exact(4)
        .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

async fn logit_argmax(device: &mut Device, scores: HbmTensor) -> usize {
    type Vocabulary = <nvfp4::Size as Geometry>::Vocabulary;
    assert_eq!(scores.shape, [1, Vocabulary::SIZE]);
    assert_eq!(scores.dtype, Dtype::BF16);
    let mut bytes = vec![0; scores.buffer.size()];
    scores
        .buffer
        .to_host(&mut device.pdma)
        .output(&mut bytes[..])
        .await
        .unwrap();
    bytes
        .chunks_exact(2)
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (token, bits)| {
            let score = bf16::from_bits(u16::from_le_bytes(bits.try_into().unwrap())).to_f32();
            if score > best.1 { (token, score) } else { best }
        })
        .0
}

#[test]
fn continues_the_prompt_with_w4a16_tokens() {
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let model = Instance::new(
        checkpoint().load::<ForCausalLM>(&mut device).unwrap(),
        Tiling::Adaptive,
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        for chunk in [1, PROMPT.len()] {
            let count = (PROMPT.len() + CONTINUATION.len()).div_ceil(16);
            let blocks: Vec<u32> = (0..count as u32).rev().collect();
            let cache = Cache::new(
                &device,
                &<ForCausalLM as Model>::limits(Tiling::Adaptive).cache,
                count,
            )
            .unwrap();
            let (mut cached, mut selected) = (0, 0);
            for ids in PROMPT.chunks(chunk) {
                let request = request(&mut device, ids, cached, &blocks, Keep::Last).await;
                let output: HbmTensor = model
                    .forward(&mut device, (), &cache, &[request][..])
                    .await
                    .unwrap()
                    .try_into()
                    .unwrap();
                selected = tokens(&mut device, output).await[0];
                cached += ids.len();
            }
            let mut got = vec![selected];
            for _ in 1..CONTINUATION.len() {
                let request = request(&mut device, &[selected], cached, &blocks, Keep::Last).await;
                let output: HbmTensor = model
                    .forward(&mut device, (), &cache, &[request][..])
                    .await
                    .unwrap()
                    .try_into()
                    .unwrap();
                selected = tokens(&mut device, output).await[0];
                got.push(selected);
                cached += 1;
            }
            assert_eq!(got, CONTINUATION, "prefill chunk {chunk}");
        }
    });
}

/// Under a batch-invariant load the prompt decodes the same greedy tokens alone (27-row prefill,
/// 1-row decode) as behind 15 other prompts (64-row and 23-row chunked prefills, 16-row decode).
#[test]
fn batch_invariant_tokens_keep_their_bits() {
    let checkpoint = checkpoint();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let model = Decoder::new(&checkpoint, decoder::Options::new().batch_invariant()).unwrap();
    let weights = model.load(&mut device, &checkpoint).unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let count = (PROMPT.len() + CONTINUATION.len()).div_ceil(16);
        let blocks: Vec<u32> = (0..count as u32).collect();
        let cache = Cache::new(&device, &model.limits().cache, count).unwrap();
        let first = request(&mut device, &PROMPT, 0, &blocks, Keep::Last).await;
        let output = model
            .forward(&mut device, &weights, &cache, &[first], &[])
            .await
            .unwrap();
        let mut selected = tokens(&mut device, output).await[0];
        let mut alone = vec![selected];
        for step in 1..CONTINUATION.len() {
            let next = request(
                &mut device,
                &[selected],
                PROMPT.len() + step - 1,
                &blocks,
                Keep::Last,
            )
            .await;
            let output = model
                .forward(&mut device, &weights, &cache, &[next], &[])
                .await
                .unwrap();
            selected = tokens(&mut device, output).await[0];
            alone.push(selected);
        }

        let others = 15;
        let followed: Vec<u32> = (others as u32..(others + count) as u32).collect();
        let cache = Cache::new(&device, &model.limits().cache, others + count).unwrap();
        let mut requests = Vec::with_capacity(others + 1);
        for index in 0..others {
            let ids = [128000, 300 + index as i32, 9];
            requests.push(request(&mut device, &ids, 0, &[index as u32], Keep::Last).await);
        }
        requests.push(request(&mut device, &PROMPT[..19], 0, &followed, Keep::None).await);
        let output = model
            .forward(&mut device, &weights, &cache, &requests, &[])
            .await
            .unwrap();
        let mut peers = tokens(&mut device, output).await;
        assert_eq!(peers.len(), others);

        let mut requests = Vec::with_capacity(others + 1);
        for (index, &token) in peers.iter().enumerate() {
            requests.push(request(&mut device, &[token], 3, &[index as u32], Keep::Last).await);
        }
        requests.push(request(&mut device, &PROMPT[19..], 19, &followed, Keep::Last).await);
        let output = model
            .forward(&mut device, &weights, &cache, &requests, &[])
            .await
            .unwrap();
        let step_tokens = tokens(&mut device, output).await;
        assert_eq!(step_tokens.len(), others + 1);
        peers = step_tokens[..others].to_vec();
        let mut selected = step_tokens[others];
        let mut shared = vec![selected];

        for step in 1..CONTINUATION.len() {
            let mut requests = Vec::with_capacity(others + 1);
            for (index, &token) in peers.iter().enumerate() {
                requests.push(
                    request(&mut device, &[token], 3 + step, &[index as u32], Keep::Last).await,
                );
            }
            requests.push(
                request(
                    &mut device,
                    &[selected],
                    PROMPT.len() + step - 1,
                    &followed,
                    Keep::Last,
                )
                .await,
            );
            let output = model
                .forward(&mut device, &weights, &cache, &requests, &[])
                .await
                .unwrap();
            let step_tokens = tokens(&mut device, output).await;
            assert_eq!(step_tokens.len(), others + 1);
            peers = step_tokens[..others].to_vec();
            selected = step_tokens[others];
            shared.push(selected);
        }
        assert_eq!(shared, alone);
    });
}

/// The normalized NVFP4 root writes vocabulary scores through its unquantized output head.
#[test]
#[ignore = "opens a device and loads the pinned checkpoint"]
fn scores_the_prompt_and_continues_with_w4a16_logits() {
    let checkpoint = checkpoint();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let model = Decoder::new(&checkpoint, decoder::Options::new()).unwrap();
    let weights = model.load(&mut device, &checkpoint).unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let block_count = (PROMPT.len() + CONTINUATION.len()).div_ceil(16);
        let blocks: Vec<u32> = (0..block_count as u32).rev().collect();
        let cache = Cache::new(&device, &model.limits().cache, block_count).unwrap();
        let mut cached = 0;
        let prompt = request(&mut device, &PROMPT, cached, &blocks, Keep::Last).await;
        let scores = model
            .logits(&mut device, &weights, &cache, &[prompt], &[])
            .await
            .unwrap();
        let mut selected = logit_argmax(&mut device, scores).await;
        assert_eq!(selected as i32, CONTINUATION[0]);
        cached += PROMPT.len();

        for &expected in &CONTINUATION[1..] {
            let step = request(&mut device, &[selected as i32], cached, &blocks, Keep::Last).await;
            let scores = model
                .logits(&mut device, &weights, &cache, &[step], &[])
                .await
                .unwrap();
            selected = logit_argmax(&mut device, scores).await;
            assert_eq!(selected as i32, expected);
            cached += 1;
        }
    });
}

/// The normalized NVFP4 root writes vocabulary scores through its existing unquantized head.
#[test]
#[ignore = "opens a device and loads the pinned checkpoint"]
fn scores_the_prompt_and_continues_with_w4a16_logits() {
    let mut device = Device::new(Topology { chips: 1, pes: 8 }).unwrap();
    let model = Instance::new(
        checkpoint().load::<ForCausalLM>(&mut device).unwrap(),
        Tiling::Adaptive,
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let block_count = (PROMPT.len() + CONTINUATION.len()).div_ceil(16);
        let blocks: Vec<u32> = (0..block_count as u32).rev().collect();
        let cache = Cache::new(&device, &model.limits().cache, block_count).unwrap();
        let mut cached = 0;
        let prompt = request(&mut device, &PROMPT, cached, &blocks, Keep::Last).await;
        let scores = model
            .logits(&mut device, &cache, &[prompt], &[])
            .await
            .unwrap();
        let mut selected = logit_argmax(&mut device, scores).await;
        assert_eq!(selected as i32, CONTINUATION[0]);
        cached += PROMPT.len();

        for &expected in &CONTINUATION[1..] {
            let step = request(&mut device, &[selected as i32], cached, &blocks, Keep::Last).await;
            let scores = model
                .logits(&mut device, &cache, &[step], &[])
                .await
                .unwrap();
            selected = logit_argmax(&mut device, scores).await;
            assert_eq!(selected as i32, expected);
            cached += 1;
        }
    });
}
