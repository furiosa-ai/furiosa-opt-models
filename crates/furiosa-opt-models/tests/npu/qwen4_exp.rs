//! Qwen4-Exp on four chips through the public API: its published checkpoint continues a prompt,
//! first in one call of all its tokens, then one token a call.

use std::path::PathBuf;
use std::process::{Command, Stdio};

use furiosa_opt_models::decoder::{self, Cache, Input, Keep, Mask, Position, Sequence, cache};
use furiosa_opt_models::{CausalLM, Checkpoint, Dtype, Tensor, host};
use furiosa_opt_std::prelude::Topology;

/// The hub repository and revision this test reads.
const HUB: (&str, &str) = (
    "Qwen/Qwen3.8-Flash-Next-FP8",
    "236dfdf285828023ca3bcd3f37366c58a3469b13",
);

/// "1, 2, 3, 4, 5, 6, 7, 8,".
const PROMPT: [u32; 23] = [
    16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220, 20, 11, 220, 21, 11, 220, 22, 11, 220, 23,
    11,
];

/// The greedy continuation of `PROMPT` by Transformers' Qwen4-Exp modules in FP32 on the
/// checkpoint's dequantized weights, each token at least 2.2 logits ahead of the next best.
const CONTINUATION: [u32; 32] = [
    220, 24, 11, 220, 16, 15, 11, 220, 16, 16, 11, 220, 16, 17, 11, 220, 16, 18, 11, 220, 16, 19,
    11, 220, 16, 20, 11, 220, 16, 21, 11, 220,
];

/// The checkpoint's directory in the hub cache, fetched once.
fn snapshot() -> PathBuf {
    let output = Command::new("uvx")
        .args(["--from", "huggingface-hub", "hf", "download"])
        .args([HUB.0, "--revision", HUB.1, "--quiet"])
        .args(["--include", "*.json", "--include", "*.safetensors"])
        .stderr(Stdio::inherit())
        .output()
        .expect("uvx fetches the test checkpoint");
    assert!(output.status.success(), "the {} download failed", HUB.0);
    String::from_utf8(output.stdout).unwrap().trim().into()
}

#[tokio::test]
#[ignore = "loads 173 GB onto four chips; run alone"]
async fn continues_the_prompt_as_transformers() {
    let checkpoint = Checkpoint::open(snapshot()).unwrap();
    let stored = CausalLM::<host::Storage>::new(&checkpoint, decoder::Options::new()).unwrap();
    let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
    let model = stored.to_device(&mut device).unwrap();
    let mut caches: Vec<Cache> = (model.spec().cache.iter())
        .map(|spec| Cache::new(&device, spec, 2).unwrap())
        .collect();
    let (mut text, mut past) = (PROMPT.to_vec(), 0);
    while text.len() < PROMPT.len() + CONTINUATION.len() {
        let own = &text[past..];
        let bytes = own.iter().flat_map(|token| token.to_le_bytes()).collect();
        let ids = Tensor::<host::Storage>::from_bytes(bytes, vec![own.len()], Dtype::I32).unwrap();
        let input = Input::Ids(ids.to_device(&mut device).await.unwrap());
        let sequence = Sequence {
            len: own.len().try_into().unwrap(),
            past,
            cache: vec![
                cache::Table::Paged(vec![1]),
                cache::Table::Recurrent {
                    read: (past > 0).then_some(1),
                    write: vec![1],
                },
            ],
            position: Position::Sequential,
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter: None,
        };
        let metadata = (model.metadata(&[sequence], &caches).unwrap())
            .to_device(&mut device)
            .await
            .unwrap();
        let next = model
            .forward(&mut device, &input, &metadata, &mut caches)
            .unwrap();
        let next = next.to_host(&mut device).await.unwrap();
        past = text.len();
        text.push(u32::from_le_bytes(
            next.bytes().unwrap().try_into().unwrap(),
        ));
    }
    assert_eq!(text[PROMPT.len()..], CONTINUATION);
}
