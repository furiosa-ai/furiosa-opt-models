//! Qwen3 quantized to FP8 at load through the engine's Rust API: a BF16 checkpoint loaded with each
//! quantization decodes; the quantizations it refuses are refused before any weight is read.

use std::path::PathBuf;
use std::process::{Command, Stdio};

use furiosa_opt_models::checkpoint::Granularity;
use furiosa_opt_models::decoder::{
    self, Batch, Cache, History, Input, Keep, Mask, Position, Sequence, cache,
};
use furiosa_opt_models::{
    Checkpoint, Decoder, Dtype, Hbm, LoadError, Quantization, Storage, Tensor,
};
use furiosa_opt_std::prelude::*;

/// The hub revision of Qwen/Qwen3-0.6B these tests read.
const REVISION: &str = "c1899de289a04d12100db370d81485cdf75e47ca";

/// "Instruct: Given a web search query, retrieve relevant passages that answer the query
/// Query:What is the capital of China?" in Qwen3's tokens.
const QWEN: [i32; 25] = [
    641, 1235, 25, 16246, 264, 3482, 2711, 3239, 11, 17179, 9760, 46769, 429, 4226, 279, 3239,
    11361, 25, 3838, 374, 279, 6722, 315, 5616, 30,
];

/// Qwen3-0.6B's greedy continuation of `QWEN` under either quantization: Transformers' greedy
/// tokens with every projection restored from torch's codes and scales. At each step the second
/// token is at most 0.69 times as likely as the first, so only the first is within 5% of it.
const CONTINUATION: [i32; 8] = [576, 3482, 2711, 3239, 374, 330, 22282, 594];

/// The request's history blocks, out of the four the cache holds, in history order.
const BLOCKS: [u32; 3] = [2, 0, 3];

/// The directory of Qwen3-0.6B's files that `include` matches, fetched into the hub cache once.
fn snapshot(include: &[&str]) -> PathBuf {
    let mut command = Command::new("uvx");
    command.args(["--from", "huggingface-hub", "hf", "download"]);
    command.args(["Qwen/Qwen3-0.6B", "--revision", REVISION, "--quiet"]);
    for pattern in include {
        command.args(["--include", pattern]);
    }
    let output = command
        .stderr(Stdio::inherit())
        .output()
        .expect("uvx fetches the test checkpoint");
    assert!(output.status.success(), "the Qwen3-0.6B download failed");
    String::from_utf8(output.stdout).unwrap().trim().into()
}

fn checkpoint() -> Checkpoint {
    Checkpoint::new(snapshot(&["*.json", "*.safetensors"]), None).unwrap()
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

/// One sequence a call: the token at `position` appended after the `position` cached ones.
async fn batch(device: &mut Device, token: i32, position: usize) -> Batch {
    let buffer = HostBufferSlice::from(&token.to_le_bytes()[..])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    Batch {
        input: Input::Ids(Tensor::<Hbm>::new(buffer, vec![1], Dtype::I32)),
        position: Position::Sequential,
        sequences: vec![Sequence {
            len: 1,
            history: History {
                tokens: position,
                groups: vec![cache::Slot::Paged(BLOCKS.to_vec())],
            },
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter: None,
        }],
    }
}

/// The I32 token of a one-row output, read back once its call completed.
async fn token(device: &mut Device, tokens: Tensor<Hbm>) -> i32 {
    let mut host = [0; 4];
    tokens
        .buffer()
        .to_host(&mut device.pdma)
        .output(&mut host[..])
        .await
        .unwrap();
    i32::from_le_bytes(host)
}

/// Qwen3-0.6B, loaded from its BF16 checkpoint with each quantization and decoded one position a
/// call, continues the prompt with the greedy tokens of Transformers on the restored weights.
#[test]
fn continues_the_prompt_quantized_at_load() {
    let checkpoint = checkpoint();
    let mut device = device();
    for quantization in [Quantization::Fp8PerTensor, Quantization::Fp8PerChannel] {
        let model = Decoder::<Storage>::open(
            &checkpoint,
            decoder::Options::new().quantization(quantization),
        )
        .unwrap()
        .to_hbm(&mut device)
        .unwrap();
        runtime().block_on(async {
            let cache = Cache::new(&mut device, &model.config().limits.cache, 4).unwrap();
            let (mut selected, mut continued) = (0, Vec::new());
            for position in 0..QWEN.len() + CONTINUATION.len() - 1 {
                let input = QWEN.get(position).copied().unwrap_or(selected);
                let call = batch(&mut device, input, position).await;
                let tokens = model.forward(&mut device, &cache, &call).await.unwrap();
                selected = token(&mut device, tokens).await;
                if position + 1 >= QWEN.len() {
                    continued.push(selected);
                }
            }
            assert_eq!(continued, CONTINUATION, "{quantization}");
        });
    }
}

/// A quantization selects the FP8 line of the checkpoint's size, which serves only the checkpoint
/// read quantized, and no BF16 line of a base model or classifier, from the config alone, an absent
/// or null `quantization_config` alike; a declared one is refused with and without a quantization.
#[test]
fn selects_the_line_of_the_quantization_from_the_config() {
    let directory = tempfile::tempdir().unwrap();
    let config = std::fs::read(snapshot(&["config.json"]).join("config.json")).unwrap();
    let config: serde_json::Value = serde_json::from_slice(&config).unwrap();
    let declaring = |declared: serde_json::Value| {
        let mut config = config.clone();
        config["quantization_config"] = declared;
        Checkpoint::new(directory.path(), Some(config)).unwrap()
    };
    let online = |quantization| decoder::Options::new().quantization(quantization);
    let precision = |options: decoder::Options, checkpoint: &Checkpoint| {
        let selected = Decoder::<Storage>::open(checkpoint, options).unwrap();
        (selected.config().size, selected.config().precision)
    };
    let refusal =
        |options: decoder::Options, checkpoint: &Checkpoint| match Decoder::<Storage>::open(
            checkpoint, options,
        ) {
            Err(LoadError::InvalidData { name, .. }) => name,
            other => panic!("{:?} is not `InvalidData`", other.map(drop)),
        };
    for stored in [
        Checkpoint::new(directory.path(), Some(config.clone())).unwrap(),
        declaring(serde_json::Value::Null),
    ] {
        assert_eq!(
            precision(decoder::Options::new(), &stored),
            ("0.6B", Dtype::BF16)
        );
        for granularity in [Granularity::Tensor, Granularity::Channel] {
            let quantized = stored.quantized(granularity).unwrap();
            assert_eq!(
                precision(decoder::Options::new(), &quantized),
                ("0.6B", Dtype::F8_E4M3)
            );
        }
        for quantization in [Quantization::Fp8PerTensor, Quantization::Fp8PerChannel] {
            assert_eq!(
                precision(online(quantization), &stored),
                ("0.6B", Dtype::F8_E4M3)
            );
            for architecture in ["Qwen3Model", "Qwen3ForSequenceClassification"] {
                let other = online(quantization).architecture(architecture).unwrap();
                assert_eq!(refusal(other, &stored), architecture);
            }
        }
    }
    let blocks = declaring(serde_json::json!({
        "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128],
    }));
    assert_eq!(
        refusal(decoder::Options::new(), &blocks),
        "Qwen3ForCausalLM"
    );
    let quantized = refusal(online(Quantization::Fp8PerTensor), &blocks);
    assert_eq!(quantized, "config.json:quantization_config");
}
