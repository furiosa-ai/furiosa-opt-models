//! A short W4A16 continuation through the engine, with inline input and expected tokens.
use furiosa_opt_engine::decoder::{
    self, Batch, Cache, History, Input, Instance, Keep, Mask, Model, Position, Sequence, cache,
};
use furiosa_opt_engine::{AsyncModule, Checkpoint, Decoder, Hbm, Storage, Tensor, Tiling};
use furiosa_opt_models::models::decoder::attention::llama::nvfp4::ForCausalLM;
use furiosa_opt_std::prelude::{Device, HostBufferSlice, Topology};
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
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
    config["quantization_config"]["quant_algo"] = "W4A16_NVFP4".into();
    config["quantization_config"]["config_groups"]["group_0"]["input_activations"] =
        serde_json::Value::Null;
    Checkpoint::new(path, Some(config)).unwrap()
}
fn sequence(len: usize, cached: usize, blocks: &[u32], keep: Keep) -> Sequence {
    Sequence {
        len,
        history: History {
            tokens: cached,
            groups: vec![cache::Slot::Paged(blocks.to_vec())],
        },
        mask: Mask::Causal,
        keep,
        adapter: None,
    }
}

async fn batch(device: &mut Device, ids: &[i32], sequences: Vec<Sequence>) -> Batch {
    let bytes: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    let buffer = HostBufferSlice::from(&bytes[..])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    Batch {
        input: Input::Ids(Tensor::<Hbm>::new(buffer, vec![ids.len()], Dtype::I32)),
        position: Position::Sequential,
        sequences,
    }
}
async fn tokens(device: &mut Device, buffer: Tensor<Hbm>) -> Vec<i32> {
    let mut bytes = vec![0; buffer.buffer().size()];
    buffer
        .buffer()
        .to_host(&mut device.pdma)
        .output(&mut bytes[..])
        .await
        .unwrap();
    bytes
        .chunks_exact(4)
        .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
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
                let call = batch(
                    &mut device,
                    ids,
                    vec![sequence(ids.len(), cached, &blocks, Keep::Last)],
                )
                .await;
                let output: Tensor<Hbm> = model
                    .forward(&mut device, (), &cache, &call)
                    .await
                    .unwrap()
                    .try_into()
                    .unwrap();
                selected = tokens(&mut device, output).await[0];
                cached += ids.len();
            }
            let mut got = vec![selected];
            for _ in 1..CONTINUATION.len() {
                let call = batch(
                    &mut device,
                    &[selected],
                    vec![sequence(1, cached, &blocks, Keep::Last)],
                )
                .await;
                let output: Tensor<Hbm> = model
                    .forward(&mut device, (), &cache, &call)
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
    let model = Decoder::<Storage>::open(&checkpoint, decoder::Options::new().batch_invariant())
        .unwrap()
        .to_hbm(&mut device)
        .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let count = (PROMPT.len() + CONTINUATION.len()).div_ceil(16);
        let blocks: Vec<u32> = (0..count as u32).collect();
        let cache = Cache::new(&device, &model.limits().cache, count).unwrap();
        let first = batch(
            &mut device,
            &PROMPT,
            vec![sequence(PROMPT.len(), 0, &blocks, Keep::Last)],
        )
        .await;
        let output = model.forward(&mut device, &cache, &first).await.unwrap();
        let mut selected = tokens(&mut device, output).await[0];
        let mut alone = vec![selected];
        for step in 1..CONTINUATION.len() {
            let next = batch(
                &mut device,
                &[selected],
                vec![sequence(1, PROMPT.len() + step - 1, &blocks, Keep::Last)],
            )
            .await;
            let output = model.forward(&mut device, &cache, &next).await.unwrap();
            selected = tokens(&mut device, output).await[0];
            alone.push(selected);
        }

        let others = 15;
        let followed: Vec<u32> = (others as u32..(others + count) as u32).collect();
        let cache = Cache::new(&device, &model.limits().cache, others + count).unwrap();
        let (mut ids, mut sequences) = (Vec::new(), Vec::with_capacity(others + 1));
        for index in 0..others {
            ids.extend_from_slice(&[128000, 300 + index as i32, 9]);
            sequences.push(sequence(3, 0, &[index as u32], Keep::Last));
        }
        ids.extend_from_slice(&PROMPT[..19]);
        sequences.push(sequence(19, 0, &followed, Keep::None));
        let call = batch(&mut device, &ids, sequences).await;
        let output = model.forward(&mut device, &cache, &call).await.unwrap();
        let mut peers = tokens(&mut device, output).await;
        assert_eq!(peers.len(), others);

        let (mut ids, mut sequences) = (Vec::new(), Vec::with_capacity(others + 1));
        for (index, &token) in peers.iter().enumerate() {
            ids.push(token);
            sequences.push(sequence(1, 3, &[index as u32], Keep::Last));
        }
        ids.extend_from_slice(&PROMPT[19..]);
        sequences.push(sequence(PROMPT.len() - 19, 19, &followed, Keep::Last));
        let call = batch(&mut device, &ids, sequences).await;
        let output = model.forward(&mut device, &cache, &call).await.unwrap();
        let step_tokens = tokens(&mut device, output).await;
        assert_eq!(step_tokens.len(), others + 1);
        peers = step_tokens[..others].to_vec();
        let mut selected = step_tokens[others];
        let mut shared = vec![selected];

        for step in 1..CONTINUATION.len() {
            let (mut ids, mut sequences) = (Vec::new(), Vec::with_capacity(others + 1));
            for (index, &token) in peers.iter().enumerate() {
                ids.push(token);
                sequences.push(sequence(1, 3 + step, &[index as u32], Keep::Last));
            }
            ids.push(selected);
            sequences.push(sequence(1, PROMPT.len() + step - 1, &followed, Keep::Last));
            let call = batch(&mut device, &ids, sequences).await;
            let output = model.forward(&mut device, &cache, &call).await.unwrap();
            let step_tokens = tokens(&mut device, output).await;
            assert_eq!(step_tokens.len(), others + 1);
            peers = step_tokens[..others].to_vec();
            selected = step_tokens[others];
            shared.push(selected);
        }
        assert_eq!(shared, alone);
    });
}
