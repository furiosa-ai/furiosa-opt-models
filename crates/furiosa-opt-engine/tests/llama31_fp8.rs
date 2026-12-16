//! A short native W8A8 continuation through the engine's checkpoint and request boundaries.
use furiosa_opt_engine::decoder::{Cache, Keep};
use furiosa_opt_engine::{Checkpoint, LoadOptions};
use furiosa_opt_std::prelude::Topology;

mod common;
use common::LLAMA3_1_INSTRUCT_PROMPT as PROMPT;

const REPO: &str = "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic";
const REVISION: &str = "442e7f522277df12f53d63e8384087af31fbfc4b";
/// Independent PyTorch W8A8 reference using the frozen vLLM v0.8.4 token quantizer,
/// FP32 attention scores through softmax, and BF16 O/MLP partial-storage boundaries.
const CONTINUATION: [i32; 8] = [720, 12465, 425, 220, 16, 25, 27647, 374];

fn checkpoint() -> Checkpoint {
    common::hub_checkpoint(REPO, REVISION, &["*.json", "*.safetensors"])
}

#[test]
fn continues_the_prompt_with_token_dynamic_fp8() {
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let checkpoint = checkpoint();
    let model = LoadOptions::new()
        .load(&mut device, &checkpoint)
        .unwrap()
        .decoder()
        .unwrap();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            // "The capital of France is Paris. " repeated 80 times, then
            // "Question: What is the capital of France? Answer:". This crosses a span boundary.
            let mut long = vec![128000, 791, 6864, 315, 9822, 374, 12366, 13];
            long.extend([578, 6864, 315, 9822, 374, 12366, 13].repeat(79));
            long.extend([16225, 25, 3639, 374, 279, 6864, 315, 9822, 30, 22559, 25]);
            for (prompt, expected) in [
                (PROMPT.to_vec(), CONTINUATION),
                (long, [12366, 13, 578, 6864, 315, 9822, 374, 12366]),
            ] {
                let count = (prompt.len() + expected.len()).div_ceil(16);
                let blocks: Vec<u32> = (0..count as u32).rev().collect();
                let cache = Cache::new(&device, &model.limits().cache, count).unwrap();
                let (mut ids, mut cached, mut generated) = (prompt, 0, Vec::new());
                for _ in expected {
                    let request = common::request_from_i32(
                        &mut device,
                        &ids,
                        vec![blocks.clone()],
                        cached,
                        Keep::Last,
                    )
                    .await;
                    let output = model
                        .forward(&mut device, &cache, &[request], &[])
                        .await
                        .unwrap();
                    let selected = common::read_token(&mut device, output).await;
                    cached += ids.len();
                    generated.push(selected);
                    ids = vec![selected];
                }
                assert_eq!(generated, expected);
            }
        });
}
