//! A short W4A16 continuation through the engine, with inline input and expected tokens.
use furiosa_opt_engine::decoder::{Cache, Keep, Request};
use furiosa_opt_engine::{Checkpoint, LoadOptions};
use furiosa_opt_std::prelude::{Device, Topology};

mod common;
use common::LLAMA3_1_INSTRUCT_PROMPT as PROMPT;

const REPO: &str = "nvidia/Llama-3.1-8B-Instruct-NVFP4";
const REVISION: &str = "bdb54e24298451af785c0ac63c1b485e9b7400a2";
/// Eight greedy tokens from the independent PyTorch W4A16 reference for the pinned checkpoint.
const CONTINUATION: [i32; 8] = [720, 12465, 1154, 512, 12465, 425, 220, 16];

fn checkpoint() -> Checkpoint {
    common::hub_checkpoint(REPO, REVISION, &["*.json", "*.safetensors"])
}
async fn request(
    device: &mut Device,
    ids: &[i32],
    cached: usize,
    blocks: &[u32],
    keep: Keep,
) -> Request {
    common::request_from_i32(device, ids, vec![blocks.to_vec()], cached, keep).await
}
#[test]
fn continues_the_prompt_with_w4a16_tokens() {
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let checkpoint = checkpoint();
    let model = LoadOptions::new()
        .load(&mut device, &checkpoint)
        .unwrap()
        .decoder()
        .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        for chunk in [1, PROMPT.len()] {
            let count = (PROMPT.len() + CONTINUATION.len()).div_ceil(16);
            let blocks: Vec<u32> = (0..count as u32).rev().collect();
            let cache = Cache::new(&device, &model.limits().cache, count).unwrap();
            let (mut cached, mut selected) = (0, 0);
            for ids in PROMPT.chunks(chunk) {
                let request = request(&mut device, ids, cached, &blocks, Keep::Last).await;
                let output = model
                    .forward(&mut device, &cache, &[request], &[])
                    .await
                    .unwrap();
                selected = common::read_tokens(&mut device, output).await[0];
                cached += ids.len();
            }
            let mut got = vec![selected];
            for _ in 1..CONTINUATION.len() {
                let request = request(&mut device, &[selected], cached, &blocks, Keep::Last).await;
                let output = model
                    .forward(&mut device, &cache, &[request], &[])
                    .await
                    .unwrap();
                selected = common::read_tokens(&mut device, output).await[0];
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
    let model = LoadOptions::new()
        .batch_invariant()
        .load(&mut device, &checkpoint)
        .unwrap()
        .decoder()
        .unwrap();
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
            .forward(&mut device, &cache, &[first], &[])
            .await
            .unwrap();
        let mut selected = common::read_tokens(&mut device, output).await[0];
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
                .forward(&mut device, &cache, &[next], &[])
                .await
                .unwrap();
            selected = common::read_tokens(&mut device, output).await[0];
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
            .forward(&mut device, &cache, &requests, &[])
            .await
            .unwrap();
        let mut peers = common::read_tokens(&mut device, output).await;
        assert_eq!(peers.len(), others);

        let mut requests = Vec::with_capacity(others + 1);
        for (index, &token) in peers.iter().enumerate() {
            requests.push(request(&mut device, &[token], 3, &[index as u32], Keep::Last).await);
        }
        requests.push(request(&mut device, &PROMPT[19..], 19, &followed, Keep::Last).await);
        let output = model
            .forward(&mut device, &cache, &requests, &[])
            .await
            .unwrap();
        let step_tokens = common::read_tokens(&mut device, output).await;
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
                .forward(&mut device, &cache, &requests, &[])
                .await
                .unwrap();
            let step_tokens = common::read_tokens(&mut device, output).await;
            assert_eq!(step_tokens.len(), others + 1);
            peers = step_tokens[..others].to_vec();
            selected = step_tokens[others];
            shared.push(selected);
        }
        assert_eq!(shared, alone);
    });
}
