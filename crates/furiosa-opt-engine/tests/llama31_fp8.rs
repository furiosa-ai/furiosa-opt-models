//! Native W8A8 scores and continuation through the engine's checkpoint and request boundaries.
use furiosa_opt_engine::decoder::{
    self, Cache, HbmTensor, Instance, Keep, LogitsPlace, Model, Request, Root, Rows,
};
use furiosa_opt_engine::{AsyncModule, Checkpoint, Decoder, Hbm, Tiling};
use furiosa_opt_models::models::decoder::attention::llama::fp8::ForCausalLM;
use furiosa_opt_models::models::decoder::attention::{self, Geometry, llama::fp8, qwen3};
use furiosa_opt_models::models::decoder::{form, launch};
use furiosa_opt_std::prelude::{AxisName, Device, HostBufferSlice, Topology, bf16};
use safetensors::Dtype;
use std::marker::PhantomData;
use std::process::{Command, Stdio};

const REPO: &str = "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic";
const REVISION: &str = "442e7f522277df12f53d63e8384087af31fbfc4b";
/// "Instruct: Given a web search query, retrieve relevant passages that answer the query
/// Query:What is the capital of China?" in Llama's tokens, after begin-of-text.
const PROMPT: [i32; 27] = [
    128000, 644, 1257, 25, 16644, 264, 3566, 2778, 3319, 11, 17622, 9959, 47869, 430, 4320, 279,
    3319, 198, 2929, 25, 3923, 374, 279, 6864, 315, 5734, 30,
];
/// Independent PyTorch W8A8 reference using the frozen vLLM v0.8.4 token quantizer,
/// FP32 attention scores through softmax, and BF16 O/MLP partial-storage boundaries.
const CONTINUATION: [i32; 8] = [720, 12465, 425, 220, 16, 25, 27647, 374];
/// The pinned PyTorch W8A8 continuation of the long repeated-passage prompt below.
const LONG_CONTINUATION: [i32; 8] = [12366, 13, 578, 6864, 315, 9822, 374, 12366];
type PaddedVocabulary = <fp8::Size as Geometry>::Vocabulary;

#[test]
fn channel_fp8_root_supports_vocabulary_scores() {
    assert!(<<ForCausalLM as Root>::LogitsPlace as LogitsPlace>::SUPPORTED);
}

async fn request(device: &mut Device, blocks: &[u32], tokens: &[i32], keep: Keep) -> Request {
    let bytes: Vec<_> = tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    let tokens = HostBufferSlice::from(&bytes[..])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    Request {
        rows: vec![blocks.to_vec()],
        cached: 0,
        tokens: Rows::new(&tokens, 0..bytes.len() / 4).unwrap(),
        keep,
        adapter: None,
        positions: None,
        mask: None,
        overrides: Vec::new(),
    }
}

async fn score_rows(device: &mut Device, scores: HbmTensor) -> Vec<Vec<f32>> {
    assert_eq!(scores.dtype, Dtype::BF16);
    let width = scores.shape[1];
    let mut bytes = vec![0; scores.buffer.size()];
    scores
        .buffer
        .to_host(&mut device.pdma)
        .output(&mut bytes[..])
        .await
        .unwrap();
    bytes
        .chunks_exact(width * 2)
        .map(|row| {
            row.chunks_exact(2)
                .map(|value| {
                    bf16::from_bits(u16::from_le_bytes(value.try_into().unwrap())).to_f32()
                })
                .collect()
        })
        .collect()
}

fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, current| {
            if *current.1 > best.1 {
                (current.0, *current.1)
            } else {
                best
            }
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
    Checkpoint::new(String::from_utf8(output.stdout).unwrap().trim(), None).unwrap()
}

#[test]
fn continues_the_prompt_with_token_dynamic_fp8() {
    let mut device = Device::new(Topology { chips: 1, pes: 8 }).unwrap();
    let checkpoint = checkpoint();
    let model = Decoder::new(&checkpoint, decoder::Options::new()).unwrap();
    let weights = model.load(&mut device, &checkpoint).unwrap();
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
                    let bytes: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
                    let tokens = HostBufferSlice::from(&bytes[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap();
                    let request = Request {
                        rows: vec![blocks.clone()],
                        cached,
                        tokens: Rows::new(&tokens, 0..ids.len()).unwrap(),
                        keep: Keep::Last,
                        adapter: None,
                        positions: None,
                        mask: None,
                        overrides: Vec::new(),
                    };
                    let output = model
                        .forward(&mut device, &weights, &cache, &[request], &[])
                        .await
                        .unwrap();
                    let mut bytes = [0; 4];
                    output
                        .buffer
                        .to_host(&mut device.pdma)
                        .output(&mut bytes[..])
                        .await
                        .unwrap();
                    let selected = i32::from_le_bytes(bytes);
                    cached += ids.len();
                    generated.push(selected);
                    ids = vec![selected];
                }
                assert_eq!(generated, expected);
            }
        });
}

#[test]
fn scores_prefill_rows_and_continues_with_token_dynamic_fp8() {
    let mut device = Device::new(Topology { chips: 1, pes: 8 }).unwrap();
    let checkpoint = checkpoint();
    let model = Decoder::new(&checkpoint, decoder::Options::new()).unwrap();
    let weights = model.load(&mut device, &checkpoint).unwrap();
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
            for (prompt, expected) in [(PROMPT.to_vec(), CONTINUATION), (long, LONG_CONTINUATION)] {
                let count = (prompt.len() + expected.len()).div_ceil(16);
                let blocks: Vec<u32> = (0..count as u32).rev().collect();
                let cache = Cache::new(&device, &model.limits().cache, count).unwrap();
                let (mut ids, mut cached, mut generated) = (prompt, 0, Vec::new());
                for _ in expected {
                    let score_token = if ids.len() > 64 && generated.is_empty() {
                        // The last 33 prompt rows cross the score readout's R32/R8 tile boundary.
                        // Their final score argmax must match the independent PyTorch W8A8 answer.
                        let score_cache =
                            Cache::new(&device, &model.limits().cache, count).unwrap();
                        let score_request = request(
                            &mut device,
                            &blocks,
                            &ids,
                            Keep::Range(ids.len() - 33, ids.len()),
                        )
                        .await;
                        let output = model
                            .logits(
                                &mut device,
                                &weights,
                                &score_cache,
                                std::slice::from_ref(&score_request),
                                &[],
                            )
                            .await
                            .unwrap();
                        assert_eq!(output.shape, [33, PaddedVocabulary::SIZE]);
                        let scores = score_rows(&mut device, output).await;
                        assert!(scores.iter().flatten().all(|score| score.is_finite()));
                        let token = argmax(scores.last().unwrap());
                        assert_eq!(token, expected[0] as usize);
                        Some(token)
                    } else {
                        None
                    };
                    let bytes: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
                    let tokens = HostBufferSlice::from(&bytes[..])
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap();
                    let request = Request {
                        rows: vec![blocks.clone()],
                        cached,
                        tokens: Rows::new(&tokens, 0..ids.len()).unwrap(),
                        keep: Keep::Last,
                        adapter: None,
                        positions: None,
                        mask: None,
                        overrides: Vec::new(),
                    };
                    let output = model
                        .forward(&mut device, &weights, &cache, &[request][..], &[])
                        .await
                        .unwrap();
                    let mut bytes = [0; 4];
                    output
                        .buffer
                        .to_host(&mut device.pdma)
                        .output(&mut bytes[..])
                        .await
                        .unwrap();
                    let selected = i32::from_le_bytes(bytes);
                    if let Some(score_token) = score_token {
                        assert_eq!(selected as usize, score_token);
                    }
                    if expected == CONTINUATION && selected != expected[generated.len()] {
                        // A failure-only score readout for the first divergent continuation row.
                        // The original forward already selected its token; scoring the same row
                        // now leaves the ordinary passing path and its assertion unchanged.
                        let score_request = Request {
                            rows: vec![blocks.clone()],
                            cached,
                            tokens: Rows::new(&tokens, 0..ids.len()).unwrap(),
                            keep: Keep::Last,
                            adapter: None,
                            positions: None,
                            mask: None,
                            overrides: Vec::new(),
                        };
                        let output = model
                            .logits(&mut device, &weights, &cache, &[score_request], &[])
                            .await
                            .unwrap();
                        let scores = score_rows(&mut device, output).await;
                        let row = &scores[0];
                        let score_top = argmax(row) as i32;
                        eprintln!(
                            "llama31 FP8 divergence at step {}: forward={} score_top={} \
                             score[25]={} score[220]={} score[16]={} gap[25-220]={}",
                            generated.len(),
                            selected,
                            score_top,
                            row[25],
                            row[220],
                            row[16],
                            row[25] - row[220],
                        );
                        assert_eq!(score_top, selected, "full scores must match forward argmax");
                    }
                    cached += ids.len();
                    generated.push(selected);
                    ids = vec![selected];
                }
                assert_eq!(generated, expected);
            }
        });
}

/// Test-only reconstruction of the first divergent row's unrounded vocabulary scores. The base
/// model is the same native W8A8 body, with the same adaptive 27+1+1+1 execution as the token
/// test; its BF16 hidden row is projected on the CPU with the checkpoint's BF16 head rows. This
/// bounds head transport/argmax as a cause, but CPU addition order is not the NPU contraction.
#[test]
#[ignore = "diagnostic: loads the pinned 8B checkpoint and opens an NPU"]
fn diagnoses_first_divergent_llama_fp8_head_scores() {
    // The channel-token form has no adapter protocol of its own. Reborrow the already-loaded
    // TokenScaled body under ChannelScaled's no-adapter root marker; that marker changes neither
    // the body's stored projection types nor its runtime calculations.
    type Base = launch::Over<
        fp8::Size,
        qwen3::CatalogBody<fp8::Size, form::TokenScaled, bf16, Hbm>,
        form::ChannelScaled,
    >;
    let checkpoint = checkpoint();
    let mut device = Device::new(Topology { chips: 1, pes: 8 }).unwrap();
    let causal = checkpoint.load::<ForCausalLM>(&mut device).unwrap();
    let source = causal.model;
    let base: Base = attention::Model {
        size: source.size,
        form: PhantomData,
        body: source.body,
        rotary_emb: source.rotary_emb,
    };
    let body = Instance::new(base, Tiling::Adaptive);
    let count = (PROMPT.len() + CONTINUATION.len()).div_ceil(16);
    let blocks: Vec<u32> = (0..count as u32).rev().collect();
    let cache = Cache::new(
        &device,
        &<Base as Model>::limits(Tiling::Adaptive).cache,
        count,
    )
    .unwrap();
    let hidden = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let mut cached = 0;
            let mut hidden = Vec::new();
            for ids in [PROMPT.to_vec(), vec![720], vec![12465], vec![425]] {
                let bytes: Vec<_> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
                let tokens = HostBufferSlice::from(&bytes[..])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
                let request = Request {
                    rows: vec![blocks.clone()],
                    cached,
                    tokens: Rows::new(&tokens, 0..ids.len()).unwrap(),
                    keep: Keep::Last,
                    adapter: None,
                    positions: None,
                    mask: None,
                    overrides: Vec::new(),
                };
                let output: HbmTensor = body
                    .forward(&mut device, (), &cache, &[request][..])
                    .await
                    .unwrap()
                    .try_into()
                    .unwrap();
                if cached == PROMPT.len() + 2 {
                    assert_eq!(output.shape, [1, 4096]);
                    assert_eq!(output.dtype, Dtype::BF16);
                    let mut bytes = vec![0; output.buffer.size()];
                    output
                        .buffer
                        .to_host(&mut device.pdma)
                        .output(&mut bytes[..])
                        .await
                        .unwrap();
                    hidden = bytes
                        .chunks_exact(2)
                        .map(|word| {
                            bf16::from_bits(u16::from_le_bytes(word.try_into().unwrap())).to_f32()
                        })
                        .collect();
                }
                cached += ids.len();
            }
            hidden
        });
    assert_eq!(hidden.len(), 4096);
    let head = checkpoint.get("lm_head.weight").unwrap();
    assert_eq!(head.dtype(), Dtype::BF16);
    assert_eq!(head.shape(), [128256, 4096]);
    let score = |token: usize| {
        let row = &head.data()[token * 4096 * 2..(token + 1) * 4096 * 2];
        let (mut wide, mut native) = (0.0f64, 0.0f32);
        for (&feature, coefficient) in hidden.iter().zip(row.chunks_exact(2)) {
            let weight =
                bf16::from_bits(u16::from_le_bytes(coefficient.try_into().unwrap())).to_f32();
            wide += f64::from(feature) * f64::from(weight);
            native += feature * weight;
        }
        (wide, native, bf16::from_f32(wide as f32).to_f32())
    };
    let (s25, s220, s16) = (score(25), score(220), score(16));
    let candidate_top = [(25, s25.0), (220, s220.0), (16, s16.0)]
        .into_iter()
        .max_by(|left, right| left.1.total_cmp(&right.1))
        .unwrap()
        .0;
    let bins_match_saved = [s25.2, s220.2, s16.2] == [16.75, 16.75, 15.3125];
    eprintln!(
        "llama31 FP8 step3 CPU-reconstructed head scores from BF16 body: \
         id25={s25:?}, id220={s220:?}, id16={s16:?}, \
         candidate_top={candidate_top}, f64_gap[220-25]={}, \
         saved_bf16=[16.75,16.75,15.3125], bins_match_saved={bins_match_saved}",
        s220.0 - s25.0
    );
    assert!([s25, s220, s16].iter().all(|score| score.0.is_finite()));
}
