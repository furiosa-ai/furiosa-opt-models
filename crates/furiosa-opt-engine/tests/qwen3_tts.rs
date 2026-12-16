//! Qwen3-TTS through the engine's Rust API: the published checkpoint selects the talker, which loads
//! strictly under `talker` beside the modules it does not read; on a device, the talker fed
//! Transformers' input rows picks each frame's first codebook entry as Transformers does.

#![feature(adt_const_params, unsized_const_params)]

mod common;

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;

use furiosa_opt_engine::decoder::{
    Cache, HbmTensor, Instance, Keep, Output, PreparedFrames, Request, Rows, Sampling, Served,
    Speaking,
};
use furiosa_opt_engine::registry::{Listed, Model};
use furiosa_opt_engine::{Checkpoint, LoadOptions, Tiling};
use furiosa_opt_models::load::{Context, Load, Shapes};
use furiosa_opt_models::models::Implements;
use furiosa_opt_models::models::decoder::attention::qwen3;
use furiosa_opt_models::models::decoder::attention::qwen3_tts::{
    self, Codebook, Talked, Text, TextWidth,
};
use furiosa_opt_models::models::decoder::form;
use furiosa_opt_models::ops::attention::geometry::Hidden;
use furiosa_opt_models::ops::linear::Affine;
use furiosa_opt_models::tensor::memory::Memory;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::{
    AxisName, Device, HbmBuffer, HostBufferSlice, M, Pair, Symbol, Topology, bf16, m,
};
use safetensors::{Dtype, SafeTensors};

use common::Published;

const QWEN3_TTS_1_7B: Published = Published::new(
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "fd4b254389122332181a7c3db7f27e918eec64e3",
);

/// The codec pad, the token of a row whose input row the caller gives.
const PAD: i32 = 2148;

/// The BF16 code predictor over the memory that checks shapes.
type Predictor = qwen3_tts::CodePredictor<qwen3_tts::Predictor<"1.7B">, form::Affine>;

/// The BF16 talker over the memory that checks shapes.
type Talker = qwen3_tts::ForConditionalGeneration<qwen3_tts::Talker<"1.7B">, form::Affine>;

/// The talker, predictor and input projections used by the Qwen3-TTS speaker API.
type Speaker = qwen3_tts::Speaker<Talker, Predictor>;

/// The talker and code predictor over the memory that checks checkpoint shapes.
type ShapeTalker = qwen3_tts::Conditional<
    qwen3_tts::Talker<"1.7B">,
    qwen3::CatalogBody<qwen3_tts::Talker<"1.7B">, form::Affine, bf16, Shapes>,
    qwen3::LmHead<qwen3_tts::Talker<"1.7B">, Shapes>,
    form::Affine,
>;
type PredictorSize = qwen3_tts::Predictor<"1.7B">;
type PredictorHidden = Hidden<1024>;
type ShapePredictor = qwen3_tts::Codes<
    PredictorSize,
    qwen3::CatalogBody<PredictorSize, form::Affine, bf16, Shapes>,
    qwen3::LmHead<PredictorSize, Shapes>,
    Affine<
        <Shapes as Memory>::Tensor<bf16, Chip, m![PredictorHidden, Text]>,
        <Shapes as Memory>::Tensor<f32, Chip, m![PredictorHidden]>,
    >,
    <Shapes as Memory>::Tensor<bf16, Chip, m![Talked, Text]>,
    <Shapes as Memory>::Tensor<bf16, Chip, m![Codebook, Text]>,
    form::Affine,
>;

// # The published checkpoint

/// The published config selects the 1.7B talker of the `qwen3_tts` family, in BF16.
#[test]
fn selects_the_talker() {
    let config = LoadOptions::new()
        .parse(&QWEN3_TTS_1_7B.checkpoint())
        .unwrap();
    let class = config.class();
    assert_eq!(
        (class.family, class.name, config.size(), config.precision()),
        ("qwen3_tts", "ForConditionalGeneration", "1.7B", Dtype::BF16)
    );
}

/// vLLM-Omni's code2wav architecture selects the 12 Hz speech tokenizer's decoder of the published
/// checkpoint, a speech decoder, from the config alone.
#[test]
fn selects_the_speech_decoder() {
    use furiosa_opt_engine::registry::Role;
    let config = LoadOptions::new()
        .architecture("Qwen3TTSCode2Wav")
        .unwrap()
        .parse(&QWEN3_TTS_1_7B.checkpoint())
        .unwrap();
    let class = config.class();
    assert_eq!(
        (class.family, class.name, config.size(), config.role()),
        ("qwen3_tts", "Code2Wav", "12Hz", Role::Vocoder)
    );
}

/// A host pick: the first highest score greedily or with one candidate; else only among the
/// `top_k` highest, and only the highest once its mass alone reaches `top_p`; and each candidate
/// about as often as its softmax share over the temperature.
#[test]
fn samples_as_transformers() {
    let scores = [1.0, 3.0, 3.0, 2.0, f32::MIN, 0.5];
    assert_eq!(Sampling::GREEDY.pick(&scores, 0.7).unwrap(), 1);
    let sampled = |temperature, top_k, top_p| Sampling::new(temperature, top_k, top_p).unwrap();
    assert_eq!(sampled(0.9, 1, 1.0).pick(&scores, 0.99).unwrap(), 1);
    let draws = |sampling: Sampling| -> Vec<usize> {
        let mut counts = vec![0; scores.len()];
        for at in 0..10000 {
            counts[sampling
                .pick(&scores, (f64::from(at) + 0.5) / 10000.0)
                .unwrap()] += 1;
        }
        counts
    };
    let counts = draws(sampled(1.0, 3, 1.0));
    assert_eq!((counts[0], counts[4], counts[5]), (0, 0, 0));
    // e^3 : e^3 : e^2 of the three highest.
    let share = |count: usize| count as f64 / 10000.0;
    let total = 2.0 * 3f64.exp() + 2f64.exp();
    assert!((share(counts[1]) - 3f64.exp() / total).abs() < 0.01);
    assert!((share(counts[3]) - 2f64.exp() / total).abs() < 0.01);
    let counts = draws(sampled(0.01, 0, 0.4));
    assert_eq!(counts[1], 10000);
    let counts = draws(sampled(1.0, 0, 1.0));
    assert_eq!(counts[4], 0);
    assert!(counts[5] > 0);
}

#[test]
fn refuses_invalid_sampling_parameters_and_empty_scores() {
    for (temperature, top_p) in [(-1.0, 1.0), (f32::NAN, 1.0), (0.5, 0.0), (0.5, 1.1)] {
        assert_eq!(
            Sampling::new(temperature, 0, top_p).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        Sampling::GREEDY.pick(&[], 0.0).unwrap_err().kind(),
        std::io::ErrorKind::InvalidInput
    );
    assert_eq!(
        Sampling::GREEDY.pick(&[1.0], 1.0).unwrap_err().kind(),
        std::io::ErrorKind::InvalidInput
    );
}

/// The talker reads its body and codec head under `talker` and ignores its text table and
/// projection and its code predictor; the speaker encoder lies outside its scope.
#[test]
fn talker_loads_strictly() {
    let checkpoint = QWEN3_TTS_1_7B.declared();
    let scope = ShapeTalker::scope(&checkpoint).unwrap();
    assert_eq!(scope, "talker");
    Context::new(None)
        .field("", scope, |cx| {
            <ShapeTalker as Load<_>>::load(cx, &checkpoint)
        })
        .unwrap();
}

/// The code predictor reads the talker's codec table and its own projection, body, tables and
/// heads under `talker`, its body's token table none the checkpoint stores.
#[test]
fn code_predictor_loads_strictly() {
    let checkpoint = QWEN3_TTS_1_7B.declared();
    let scope = ShapePredictor::scope(&checkpoint).unwrap();
    assert_eq!(scope, "talker");
    Context::new(None)
        .field("", scope, |cx| {
            <ShapePredictor as Load<_>>::load(cx, &checkpoint)
        })
        .unwrap();
}

// # On a device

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

/// The checked-in, compact reference file `name` for the pinned TTS checkpoint.
fn reference(name: &str) -> &'static [u8] {
    match name {
        "inputs.safetensors" => include_bytes!("reference/qwen3_tts/fixtures/inputs.safetensors"),
        "outputs.safetensors" => {
            include_bytes!("reference/qwen3_tts/fixtures/outputs.safetensors")
        }
        "text.safetensors" => include_bytes!("reference/qwen3_tts/fixtures/text.safetensors"),
        "speaker.safetensors" => {
            include_bytes!("reference/qwen3_tts/fixtures/speaker.safetensors")
        }
        "encoder.safetensors" => {
            include_bytes!("reference/qwen3_tts/fixtures/encoder.safetensors")
        }
        "codec.safetensors" => include_bytes!("reference/qwen3_tts/fixtures/codec.safetensors"),
        _ => panic!("unknown Qwen3-TTS reference file {name}"),
    }
}

/// The I32 values of the tensor `name` of a reference file.
fn ids(file: &SafeTensors<'_>, name: &str) -> Vec<i32> {
    let view = file.tensor(name).unwrap();
    assert_eq!(view.dtype(), Dtype::I32, "{name}");
    let (values, []) = view.data().as_chunks::<4>() else {
        panic!("{name} holds whole I32 values");
    };
    values
        .iter()
        .map(|&value| i32::from_le_bytes(value))
        .collect()
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

/// `bytes` in HBM of `device`.
async fn upload(device: &mut Device, bytes: &[u8]) -> HbmBuffer {
    HostBufferSlice::from(bytes)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

/// The I32 token of a one-row output, read back once its call completed.
async fn token(device: &mut Device, tokens: HbmTensor) -> i32 {
    let mut host = [0; 4];
    tokens
        .buffer
        .to_host(&mut device.pdma)
        .output(&mut host[..])
        .await
        .unwrap();
    i32::from_le_bytes(host)
}

/// BF16 values copied from HBM for an independent CPU reference.
async fn bf16_values(device: &mut Device, buffer: &HbmBuffer) -> Vec<bf16> {
    let mut host = vec![0u8; buffer.size()];
    buffer
        .to_host(&mut device.pdma)
        .output(&mut host[..])
        .await
        .unwrap();
    host.chunks_exact(2)
        .map(|bytes| bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])))
        .collect()
}

/// The relative RMS error between device BF16 output and its CPU reference.
fn assert_reference(got: &[bf16], want: &[bf16], name: &str) {
    assert_eq!(got.len(), want.len(), "{name} width");
    let (error, norm) = got
        .iter()
        .zip(want)
        .fold((0.0, 0.0), |(error, norm), (a, b)| {
            let (a, b) = (a.to_f32(), b.to_f32());
            (error + (a - b).powi(2), norm + b.powi(2))
        });
    let relative_rms = (error / norm.max(f32::MIN_POSITIVE)).sqrt();
    assert!(
        relative_rms <= 0.02,
        "{name}: relative RMS error {relative_rms}"
    );
}

/// The talker fed Transformers' input rows one a call through a scattered block table picks, at
/// the prompt's last row and at each frame's but the last, the first codebook entry Transformers
/// picks, or one its BF16 scores tie with.
#[test]
fn picks_each_frame_as_transformers() {
    let (inputs, outputs) = (
        reference("inputs.safetensors"),
        reference("outputs.safetensors"),
    );
    let (inputs, outputs) = (
        SafeTensors::deserialize(&inputs).unwrap(),
        SafeTensors::deserialize(&outputs).unwrap(),
    );
    let prefill = ids(&inputs, "prefill")[0] as usize;
    let rows = inputs.tensor("talker_inputs_bf16").unwrap();
    assert_eq!(rows.dtype(), Dtype::BF16);
    let &[count, width] = rows.shape() else {
        panic!("input rows are a matrix");
    };
    let row = |at: usize| &rows.data()[at * width * 2..(at + 1) * width * 2];
    let codes = outputs.tensor("codes_bf16").unwrap();
    let groups = codes.shape()[1];
    let first: Vec<i32> = ids(&outputs, "codes_bf16")
        .into_iter()
        .step_by(groups)
        .collect();
    // The last row picks a frame whose other entries Transformers' generation never predicted.
    assert_eq!(count, prefill + first.len());

    let directory = snapshot(QWEN3_TTS_1_7B.hub(), &["*.json", "model.safetensors"]);
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let model = LoadOptions::new()
        .load(&mut device, &checkpoint)
        .unwrap()
        .decoder()
        .unwrap();
    // 96 positions over six of the seven blocks, out of order.
    let blocks: [u32; 6] = [2, 0, 5, 3, 6, 1];
    runtime().block_on(async {
        let cache = Cache::new(&device, &model.limits().cache, 7).unwrap();
        let mut picked = Vec::new();
        for position in 0..count {
            let ids = upload(&mut device, &PAD.to_le_bytes()).await;
            let request = Request {
                rows: vec![blocks.to_vec()],
                cached: position,
                tokens: Rows::new(&ids, 0..1).unwrap(),
                keep: Keep::Last,
                adapter: None,
                positions: None,
                mask: None,
                overrides: vec![(0, upload(&mut device, row(position)).await)],
            };
            let tokens = model
                .forward(&mut device, &cache, std::slice::from_ref(&request), &[])
                .await
                .unwrap();
            let selected = token(&mut device, tokens).await;
            if position + 1 >= prefill {
                picked.push(selected);
            }
        }
        // Transformers rounds its scores to BF16 and picks the first of a tie, where the device
        // picks the larger of its FP32 scores: a pick may differ only where Transformers' tie.
        let scores = outputs.tensor("first_scores_bf16").unwrap();
        let rows = scores.shape()[1];
        let score = |frame: usize, entry: i32| {
            let at = (frame * rows + entry as usize) * 2;
            u16::from_le_bytes([scores.data()[at], scores.data()[at + 1]])
        };
        let differ: Vec<usize> = (0..first.len())
            .filter(|&f| picked[f] != first[f])
            .collect();
        for &frame in &differ {
            let (device, transformers) = (picked[frame], first[frame]);
            assert_eq!(
                score(frame, device),
                score(frame, transformers),
                "frame {frame}: picked {device}, Transformers {transformers}"
            );
        }
        assert!(differ.len() <= 1, "frames {differ:?} differ");
    });
}

/// The picks of `picked` agree with Transformers' `expected`, whose BF16 scores of row `at` are
/// `score(at, entry)`: all but `1 - exact` of them alike, and each other one scored by Transformers
/// within `close` of its best, as a flat row's near-ties differ between the device's FP32 sums and
/// Transformers' BF16 rounding.
fn agree(
    picked: &[i32],
    expected: &[i32],
    score: impl Fn(usize, i32) -> f32,
    exact: f64,
    close: f32,
) {
    assert_eq!(picked.len(), expected.len());
    let differ: Vec<(usize, i32, i32, f32)> = (0..expected.len())
        .filter(|&at| picked[at] != expected[at])
        .map(|at| {
            let (best, device) = (score(at, expected[at]), score(at, picked[at]));
            (at, picked[at], expected[at], (best - device) / best.abs())
        })
        .collect();
    // BF16 references cannot distinguish entries tied at the highest captured score.
    // Keep the agreement threshold for distinguishable picks and the near-tie bound below.
    let distinct = differ
        .iter()
        .filter(|(_, _, _, below)| *below != 0.0)
        .count();
    let alike = 1.0 - distinct as f64 / expected.len() as f64;
    assert!(alike >= exact, "{alike} of the picks alike: {differ:?}");
    for &(at, device, transformers, below) in &differ {
        assert!(
            below <= close,
            "row {at}: picked {device}, scored {below} below Transformers' {transformers}"
        );
    }
}

/// The code predictor, each frame a sequence of its own through a scattered block table, fed the
/// talker's hidden row of the frame and then Transformers' entries one a call, picks most later
/// codebooks' entries as Transformers does, and each other one among Transformers' near-ties.
#[test]
fn predicts_each_codebook_as_transformers() {
    let outputs = reference("outputs.safetensors");
    let outputs = SafeTensors::deserialize(&outputs).unwrap();
    let hidden = outputs.tensor("talker_hidden_bf16").unwrap();
    let width = hidden.shape()[1];
    let talker = |at: usize| &hidden.data()[at * width * 2..(at + 1) * width * 2];
    let groups = outputs.tensor("codes_bf16").unwrap().shape()[1];
    let codes = ids(&outputs, "codes_bf16");
    assert_eq!(hidden.shape()[0], codes.len() / groups);
    let scores = outputs.tensor("rest_scores_bf16").unwrap();
    let entries = scores.shape()[2];

    let directory = snapshot(QWEN3_TTS_1_7B.hub(), &["*.json", "model.safetensors"]);
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    type Loaded = qwen3_tts::CodePredictor<qwen3_tts::Predictor<"1.7B">, form::Affine>;
    let loaded: Loaded = Context::new(&mut device)
        .field("", "talker", |cx| Load::load(cx, &checkpoint))
        .unwrap();
    let model = Listed::served(loaded, Tiling::Adaptive).decoder().unwrap();
    let blocks: [u32; 2] = [1, 0];
    runtime().block_on(async {
        let cache = Cache::new(&device, &model.limits().cache, 2).unwrap();
        let (mut picked, mut expected) = (Vec::new(), Vec::new());
        for frame in 0..codes.len() / groups {
            let entry = |group: usize| codes[frame * groups + group];
            for position in 1..groups {
                let tokens: Vec<i32> = match position {
                    1 => vec![PAD, entry(0)],
                    _ => vec![entry(position - 1)],
                };
                let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
                let ids = upload(&mut device, &bytes).await;
                let overrides = match position {
                    1 => vec![(0, upload(&mut device, talker(frame)).await)],
                    _ => Vec::new(),
                };
                let request = Request {
                    rows: vec![blocks.to_vec()],
                    cached: position + 1 - tokens.len(),
                    tokens: Rows::new(&ids, 0..tokens.len()).unwrap(),
                    keep: Keep::Last,
                    adapter: None,
                    positions: None,
                    mask: None,
                    overrides,
                };
                let tokens = model
                    .forward(&mut device, &cache, std::slice::from_ref(&request), &[])
                    .await
                    .unwrap();
                picked.push(token(&mut device, tokens).await);
                expected.push(entry(position));
            }
        }
        let score = |at: usize, entry: i32| {
            let at = (at * entries + entry as usize) * 2;
            bf16::from_bits(u16::from_le_bytes([
                scores.data()[at],
                scores.data()[at + 1],
            ]))
            .to_f32()
        };
        agree(&picked, &expected, score, 0.85, 0.04);
    });
}

/// The speaker's text projection has one finite row, and its frame rows match Transformers.
#[test]
fn projects_text_and_frame_rows_as_transformers() {
    let inputs = reference("inputs.safetensors");
    let inputs = SafeTensors::deserialize(&inputs).unwrap();
    let outputs = reference("outputs.safetensors");
    let outputs = SafeTensors::deserialize(&outputs).unwrap();
    let text_reference = reference("text.safetensors");
    let text_reference = SafeTensors::deserialize(&text_reference).unwrap();
    let codes = ids(&outputs, "codes_bf16");
    let groups = outputs.tensor("codes_bf16").unwrap().shape()[1];
    assert_eq!(groups, 16);
    let frame: [i32; 16] = codes[..groups].try_into().unwrap();
    let prefill = ids(&inputs, "prefill")[0] as usize;
    let inputs = inputs.tensor("talker_inputs_bf16").unwrap();
    let &[count, width] = inputs.shape() else {
        panic!("Transformers' talker inputs are rows");
    };
    assert_eq!(width, Text::SIZE);
    assert!(prefill > 0 && prefill < count);
    let row_bytes = Rows::<bf16, m![Text]>::bytes();
    let input_row = |at: usize| &inputs.data()[at * row_bytes..(at + 1) * row_bytes];
    let trailing = text_reference.tensor("trailing_bf16").unwrap();
    assert_eq!(trailing.dtype(), Dtype::BF16);
    assert_eq!(trailing.shape()[1], width);
    let frame_text = trailing.data().get(..row_bytes).unwrap();

    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let model = speaker(&mut device);
    let speaker = speaking(&*model);
    let runtime = runtime();

    let text = runtime.block_on(speaker.text(&mut device, &[0])).unwrap();
    let got_text = runtime.block_on(bf16_values(&mut device, text.buffer()));
    assert_eq!(got_text.len(), TextWidth::SIZE);
    assert!(got_text.iter().all(|value| value.to_f32().is_finite()));

    let text_row = runtime.block_on(upload(&mut device, frame_text));
    let rows = runtime
        .block_on(speaker.rows(&mut device, &[frame], &[text_row]))
        .unwrap();
    let got_rows = runtime.block_on(bf16_values(&mut device, rows.buffer()));
    let expected: Vec<bf16> = input_row(prefill)
        .chunks_exact(2)
        .map(|bytes| bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])))
        .collect();
    assert_reference(&got_rows, &expected, "speaker frame rows");
}

/// The speaker encoder maps the shortest accepted silent clip to one finite BF16 embedding row.
#[test]
fn embeds_a_short_clip_as_one_speaker_row() {
    let directory = snapshot(QWEN3_TTS_1_7B.hub(), &["*.json", "model.safetensors"]);
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let encoder: qwen3_tts::speaker::SpeakerEncoder =
        Load::load(&mut Context::new(&mut device), &checkpoint).unwrap();
    let mels = vec![0.0; 5 * 128];
    let embedding = runtime()
        .block_on(furiosa_opt_engine::speech::speaker::embed(
            &mut device,
            &encoder,
            &mels,
        ))
        .unwrap();
    let values = runtime().block_on(bf16_values(&mut device, &embedding));
    assert_eq!(values.len(), qwen3_tts::speaker::Embedding::SIZE);
    assert!(values.iter().all(|value| value.to_f32().is_finite()));
}

/// One fixture codec frame decodes to 1920 finite samples in the expected [-1, 1] range.
#[test]
fn decodes_a_fixture_frame_to_one_finite_waveform_frame() {
    let outputs = reference("outputs.safetensors");
    let outputs = SafeTensors::deserialize(&outputs).unwrap();
    let codes = ids(&outputs, "codes");
    assert!(codes.len() >= 16);

    let directory = snapshot(
        QWEN3_TTS_1_7B.hub(),
        &["*.json", "*.safetensors", "speech_tokenizer/**"],
    );
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let options = LoadOptions::new().architecture("Qwen3TTSCode2Wav").unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let Model::Vocoder(vocoder) = options.load(&mut device, &checkpoint).unwrap() else {
        panic!("Qwen3TTSCode2Wav loads as a vocoder");
    };
    let samples = runtime()
        .block_on(vocoder.decode(&mut device, &codes[..16]))
        .unwrap();
    assert_eq!(
        samples.len(),
        furiosa_opt_engine::speech::qwen3_tts::SAMPLES
    );
    assert!(
        samples
            .iter()
            .all(|sample| sample.is_finite() && (-1.0..=1.0).contains(sample))
    );
}

// # Transformers reference stages

/// The speaker on `device`, served adaptively.
fn speaker(device: &mut Device) -> Box<dyn Served> {
    let directory = snapshot(QWEN3_TTS_1_7B.hub(), &["*.json", "model.safetensors"]);
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let loaded: Speaker = Context::new(device)
        .field("", "talker", |cx| Load::load(cx, &checkpoint))
        .unwrap();
    let model = Listed::served(loaded, Tiling::Adaptive).decoder().unwrap();
    assert_eq!(model.output(), Output::Scores);
    model
}

/// The served speaker's own decoder.
fn speaking(model: &dyn Served) -> &Speaking {
    model
        .as_any()
        .downcast_ref::<Instance<Speaking>>()
        .unwrap()
        .decoder()
}

/// The first `bytes` bytes of `buffer` on the host, once the device wrote them.
async fn download(device: &mut Device, buffer: &HbmBuffer, bytes: usize) -> Vec<u8> {
    let mut host = vec![0; bytes];
    let first = buffer.alias(..bytes).unwrap();
    (first.to_host(&mut device.pdma).output(&mut host[..]).await).unwrap();
    host
}

/// The speaker fed Transformers' talker input rows one a call returns each kept row's FP32 scores
/// of the talker's rows, its suppressed control rows lowest, whose greedy pick is Transformers'
/// first entry but at its near-ties; given those picks, its frames' other entries, which the
/// predictor picks from the device talker's own hidden row and its own earlier picks, are
/// Transformers' up to a frame's first near-tie.
#[test]
fn speaks_each_frame_as_transformers() {
    let (inputs, outputs) = (
        reference("inputs.safetensors"),
        reference("outputs.safetensors"),
    );
    let (inputs, outputs) = (
        SafeTensors::deserialize(&inputs).unwrap(),
        SafeTensors::deserialize(&outputs).unwrap(),
    );
    let prefill = ids(&inputs, "prefill")[0] as usize;
    let rows = inputs.tensor("talker_inputs_bf16").unwrap();
    let &[count, width] = rows.shape() else {
        panic!("input rows are a matrix");
    };
    let row = |at: usize| &rows.data()[at * width * 2..(at + 1) * width * 2];
    let codes = ids(&outputs, "codes_bf16");
    let groups = outputs.tensor("codes_bf16").unwrap().shape()[1];
    let frames = codes.len() / groups;
    assert_eq!(count, prefill + frames);
    let first_scores = outputs.tensor("first_scores_bf16").unwrap();
    let entries = first_scores.shape()[1];
    assert_eq!(first_scores.shape()[0], frames);
    let fp32_first_scores = outputs.tensor("first_scores").unwrap();
    assert_eq!(fp32_first_scores.shape(), first_scores.shape());
    assert_eq!(fp32_first_scores.dtype(), Dtype::F32);
    assert_eq!(first_scores.dtype(), Dtype::BF16);

    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let model = speaker(&mut device);
    let speaking = speaking(&*model);
    let blocks: [u32; 3] = [2, 0, 1];
    runtime().block_on(async {
        let cache = Cache::new(&device, &model.limits().cache, 3).unwrap();
        let mut picked = Vec::new();
        for position in 0..count - 1 {
            let ids = upload(&mut device, &PAD.to_le_bytes()).await;
            let request = Request {
                rows: vec![blocks.to_vec()],
                cached: position,
                tokens: Rows::new(&ids, 0..1).unwrap(),
                keep: Keep::Last,
                adapter: None,
                positions: None,
                mask: None,
                overrides: vec![(0, upload(&mut device, row(position)).await)],
            };
            let scores = model
                .forward(&mut device, &cache, std::slice::from_ref(&request), &[])
                .await
                .unwrap();
            let prepared: Arc<PreparedFrames> = scores
                .opaque
                .as_ref()
                .unwrap()
                .clone()
                .downcast()
                .unwrap();
            assert_eq!(scores.shape, vec![1, qwen3_tts::Codec::SIZE]);
            if position + 1 >= prefill {
                let host = download(&mut device, &scores.buffer, qwen3_tts::Codec::SIZE * 4).await;
                let scores: Vec<f32> = (host.as_chunks::<4>().0.iter())
                    .map(|&b| f32::from_le_bytes(b))
                    .collect();
                // Greedy: the first of the highest.
                let first = Sampling::GREEDY.pick(&scores, 0.0).unwrap();
                if position + 1 == prefill {
                    let decode_bf16 = |data: &[u8]| -> Vec<f32> {
                        data[..entries * 2]
                            .chunks_exact(2)
                            .map(|bytes| {
                                bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32()
                            })
                            .collect()
                    };
                    let decode_fp32 = |data: &[u8]| -> Vec<f32> {
                        data[..entries * 4]
                            .chunks_exact(4)
                            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                            .collect()
                    };
                    let (fp32_reference, bf16_reference) = (
                        decode_fp32(fp32_first_scores.data()),
                        decode_bf16(first_scores.data()),
                    );
                    // The serving head suppresses control tokens; captured module hooks hold
                    // raw logits. Compare the allowed entries and verify suppression separately.
                    let allowed = |entry: usize| entry < 2048 || entry == 2150;
                    for (entry, score) in scores.iter().enumerate() {
                        if !allowed(entry) {
                            assert_eq!(*score, f32::MIN, "control entry {entry} is suppressed");
                        }
                    }
                    let live = |values: &[f32]| values.iter().enumerate()
                        .filter_map(|(entry, &score)| allowed(entry).then_some(score))
                        .collect::<Vec<_>>();
                    let reference_rounding = relative_rms(&live(&fp32_reference), &live(&bf16_reference));
                    let device_error = relative_rms(&live(&scores), &live(&bf16_reference));
                    assert!(
                        device_error <= 2.0 * reference_rounding,
                        "talker score row relative RMS {device_error} exceeds twice the captured FP32-to-BF16 rounding error {reference_rounding}"
                    );
                    let best_error = |expected: &[f32]| {
                        scores
                            .iter()
                            .zip(expected)
                            .map(|(got, want)| (got - want).abs())
                            .fold(0.0_f32, f32::max)
                    };
                    let fp32_pick = Sampling::GREEDY.pick(&fp32_reference, 0.0).unwrap();
                    let bf16_pick = Sampling::GREEDY.pick(&bf16_reference, 0.0).unwrap();
                    eprintln!(
                        "first talker score row: FP32-model oracle cosine {:.6}, max abs {:.6}, pick {fp32_pick}; BF16-model oracle cosine {:.6}, max abs {:.6}, pick {bf16_pick}; device pick {first}",
                        cosine(&scores, &fp32_reference),
                        best_error(&fp32_reference),
                        cosine(&scores, &bf16_reference),
                        best_error(&bf16_reference),
                    );
                }
                assert!(
                    first < 2048 || first == 2150,
                    "picked the suppressed row {first}"
                );
                let frames = speaking
                    .frames(&mut device, &prepared, &[first as i32], Sampling::GREEDY, &[0])
                    .await
                    .unwrap();
                assert_eq!(frames.len(), 1);
                picked.extend(frames[0]);
            }
        }
        let first = |codes: &[i32]| codes.iter().step_by(groups).copied().collect::<Vec<_>>();
        let score = |frame: usize, entry: i32| {
            let at = (frame * entries + entry as usize) * 2;
            bf16::from_bits(u16::from_le_bytes([
                first_scores.data()[at],
                first_scores.data()[at + 1],
            ]))
            .to_f32()
        };
        agree(&first(&picked), &first(&codes), score, 0.95, 0.01);
        // Up to its first difference a frame's picks are conditioned as Transformers' are, so that
        // difference is a near-tie of Transformers' scores; past it the frames are not compared.
        let rest = outputs.tensor("rest_scores_bf16").unwrap();
        let rest_score = |frame: usize, group: usize, entry: i32| {
            let at = ((frame * (groups - 1) + group - 1) * rest.shape()[2] + entry as usize) * 2;
            bf16::from_bits(u16::from_le_bytes([rest.data()[at], rest.data()[at + 1]])).to_f32()
        };
        let mut whole = 0;
        for frame in 0..frames {
            let (got, want) = (
                &picked[frame * groups..][..groups],
                &codes[frame * groups..][..groups],
            );
            match (0..groups).find(|&group| got[group] != want[group]) {
                None => whole += 1,
                Some(0) => {}
                Some(group) => {
                    let best = rest_score(frame, group, want[group]);
                    let below = (best - rest_score(frame, group, got[group])) / best.abs();
                    eprintln!(
                        "frame {frame}: entry {group} picked {} for {}, {below} below",
                        got[group], want[group]
                    );
                    assert!(
                        below <= 0.05,
                        "frame {frame}: entry {group} scored {below} below Transformers' pick"
                    );
                }
            }
        }
        eprintln!("{whole} of {frames} frames alike");
    });
}

/// The speaker builds Transformers' talker input rows on the device: the prompt's, each the BF16 sum
/// of a projected text row and a codec row or a text row alone, the projected rows close to
/// Transformers' and the sums of Transformers' rows its own; and each frame's, its sixteen entries'
/// rows summed in FP32 and rounded once, then its text row added, as Transformers sums them.
#[test]
fn builds_the_rows_as_transformers() {
    let (inputs, outputs, text) = (
        reference("inputs.safetensors"),
        reference("outputs.safetensors"),
        reference("text.safetensors"),
    );
    let (inputs, outputs, text) = (
        SafeTensors::deserialize(&inputs).unwrap(),
        SafeTensors::deserialize(&outputs).unwrap(),
        SafeTensors::deserialize(&text).unwrap(),
    );
    let prefill = ids(&inputs, "prefill")[0] as usize;
    let rows = inputs.tensor("talker_inputs_bf16").unwrap();
    let width = rows.shape()[1];
    let bytes = width * 2;
    let row = |at: usize| &rows.data()[at * bytes..(at + 1) * bytes];
    let codes = ids(&outputs, "codes_bf16");
    let frames: Vec<[i32; 16]> = codes.as_chunks::<16>().0.to_vec();
    let floats = |data: &[u8]| -> Vec<f32> {
        (data.as_chunks::<2>().0.iter())
            .map(|&b| bf16::from_bits(u16::from_le_bytes(b)).to_f32())
            .collect()
    };
    let text_ids = ids(&text, "text_ids");
    let trailing = text.tensor("trailing_bf16").unwrap();
    let (tts_bos, tts_pad) = (
        text.tensor("tts_bos_bf16").unwrap(),
        text.tensor("tts_pad_bf16").unwrap(),
    );
    // The config's tokens: the text's bos, eos and pad, then the codec's think, think bos, English,
    // think eos, pad and bos.
    let (bos, eos, pad) = (151672, 151673, 151671);
    let (think, think_bos, english, think_eos, codec_pad, codec_bos) =
        (2154, 2156, 2050, 2157, 2148, 2149);

    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let model = speaker(&mut device);
    let speaking = speaking(&*model);
    runtime().block_on(async {
        // The role's three rows, the text's first, its trailing rows and the text's specials.
        let length = text_ids.len();
        let mut wanted: Vec<i32> = text_ids[..4].to_vec();
        wanted.extend(&text_ids[4..length - 5]);
        wanted.extend([eos, bos, pad]);
        let projected = speaking.text(&mut device, &wanted).await.unwrap();
        assert_eq!(projected.len(), wanted.len());
        let host = download(&mut device, projected.buffer(), wanted.len() * bytes).await;
        let projected_row = |at: usize| &host[at * bytes..(at + 1) * bytes];
        let trailing_rows = trailing.shape()[0];
        let references: Vec<(&str, usize, &[u8])> = (0..3)
            .map(|at| ("role", at, row(at)))
            .chain((0..trailing_rows).map(|at| {
                (
                    "trailing",
                    4 + at,
                    &trailing.data()[at * bytes..(at + 1) * bytes],
                )
            }))
            .chain([("tts_bos", 4 + trailing_rows, tts_bos.data())])
            .chain([("tts_pad", 5 + trailing_rows, tts_pad.data())])
            .collect();
        for (name, at, want) in references {
            let (got, want) = (projected_row(at), want);
            let alike = (got.as_chunks::<2>().0.iter().zip(want.as_chunks::<2>().0))
                .filter(|(a, b)| a == b)
                .count();
            let similar = cosine(&floats(got), &floats(want));
            eprintln!("{name} row {at}: cosine {similar:.6}, {alike} of {width} alike");
            assert!(similar > 0.9999, "{name} row {at}: cosine {similar}");
        }

        // The prompt from Transformers' text rows and the device's codec rows: the role alone,
        // then the text pad and bos over the codec prefill, then the text's first over the codec
        // bos. Its speaker row, the pad over the clip's embedding, is not rebuilt.
        let codec = [think, think_bos, english, think_eos, codec_pad, codec_bos];
        let codec_rows = speaking.codec(&mut device, &codec).await.unwrap();
        let codec_row = |at: usize| {
            codec_rows
                .buffer()
                .alias(at * bytes..(at + 1) * bytes)
                .unwrap()
        };
        let mut pairs = Vec::new();
        for at in 0..3 {
            pairs.push((Some(upload(&mut device, row(at)).await), None));
        }
        for at in 0..4 {
            pairs.push((
                Some(upload(&mut device, tts_pad.data()).await),
                Some(codec_row(at)),
            ));
        }
        pairs.push((
            Some(upload(&mut device, tts_bos.data()).await),
            Some(codec_row(4)),
        ));
        pairs.push((
            Some(projected.buffer().alias(3 * bytes..4 * bytes).unwrap()),
            Some(codec_row(5)),
        ));
        let prompt = speaking.add(&mut device, &pairs).await.unwrap();
        let host = download(&mut device, prompt.buffer(), pairs.len() * bytes).await;
        let built = [0, 1, 2, 3, 4, 5, 6, 8, 9];
        assert_eq!(built.len(), pairs.len());
        assert_eq!(prefill, 10);
        for (at, &position) in built.iter().enumerate() {
            let (got, want) = (&host[at * bytes..(at + 1) * bytes], row(position));
            let similar = cosine(&floats(got), &floats(want));
            // The first text row is the device's projection, the others Transformers' own.
            if position == 9 {
                assert!(similar > 0.9999, "prompt row {position}: cosine {similar}");
            } else {
                assert!(
                    got == want,
                    "prompt row {position} differs, cosine {similar}"
                );
            }
        }

        // Each frame's row from Transformers' frame and text row.
        let count = rows.shape()[0] - prefill;
        let mut texts = Vec::new();
        for frame in 0..count {
            let text = match frame < trailing_rows {
                true => &trailing.data()[frame * bytes..(frame + 1) * bytes],
                false => tts_pad.data(),
            };
            texts.push(upload(&mut device, text).await);
        }
        let built = speaking
            .rows(&mut device, &frames[..count], &texts)
            .await
            .unwrap();
        let host = download(&mut device, built.buffer(), count * bytes).await;
        let differ: Vec<usize> = (0..count)
            .filter(|&frame| &host[frame * bytes..(frame + 1) * bytes] != row(prefill + frame))
            .collect();
        assert!(differ.is_empty(), "frame rows {differ:?} differ");
    });
}

/// The speaker encoder turns official qwen-tts's mel frames of a 0.5 s clip into its FP32 stages
/// and speaker embedding: each block's live rows, the aggregation's, the attentive mean and
/// standard deviation, then the embedding, as BF16 runs of Transformers' encoder come close to its
/// FP32 run.
#[test]
fn encodes_the_speaker_as_transformers() {
    use furiosa_opt_engine::speech::speaker;
    use furiosa_opt_models::models::decoder::attention::qwen3_tts::speaker::SpeakerEncoder;

    let file = reference("speaker.safetensors");
    let file = SafeTensors::deserialize(&file).unwrap();
    let (mels, shape) = stage(&file, "mels");
    let directory = snapshot(QWEN3_TTS_1_7B.hub(), &["*.json", "model.safetensors"]);
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let encoder: SpeakerEncoder = checkpoint.load(&mut device).unwrap();
    let bf16s = |bytes: Vec<u8>| -> Vec<f32> {
        (bytes.as_chunks::<2>().0.iter())
            .map(|&b| bf16::from_bits(u16::from_le_bytes(b)).to_f32())
            .collect()
    };
    let f32s = |bytes: Vec<u8>| -> Vec<f32> {
        (bytes.as_chunks::<4>().0.iter())
            .map(|&b| f32::from_le_bytes(b))
            .collect()
    };
    runtime().block_on(async {
        let encoded = speaker::encode(&mut device, &encoder, &mels).await.unwrap();
        let live = shape[0];
        assert_eq!(encoded.live, live);
        let similar = |name: &str, got: &[f32], floor: f64| {
            let (want, _) = stage(&file, &format!("{name}_f32"));
            let (bf16, _) = stage(&file, &format!("{name}_bf16"));
            let (device, transformers) = (cosine(got, &want), cosine(&bf16, &want));
            eprintln!("{name}: cosine {device:.6} to FP32, Transformers' BF16 {transformers:.6}");
            assert!(device >= floor, "{name}: cosine {device}");
        };
        for (at, block) in encoded.blocks.iter().enumerate() {
            let got = bf16s(download(&mut device, block, live * 512 * 2).await);
            similar(&format!("block{at}"), &got, 0.999);
        }
        let got = bf16s(download(&mut device, &encoded.aggregate, live * 1536 * 2).await);
        similar("mfa", &got, 0.999);
        let mut pooled = f32s(download(&mut device, &encoded.pooled[0], 1536 * 4).await);
        pooled.extend(f32s(
            download(&mut device, &encoded.pooled[1], 1536 * 4).await,
        ));
        similar("pooled", &pooled, 0.9995);
        let got = bf16s(download(&mut device, &encoded.embedding, 2048 * 2).await);
        similar("embedding", &got, 0.9999);
    });
}

/// The speech tokenizer's encoder turns a 0.5 s clip into qwen-tts stages with BF16 weights and
/// convolution inputs: SEANet's frames, the transformer's and the downsampled codec frames close
/// to them, and the codes of most frames alike, every codebook's first code nearly always.
#[test]
fn encodes_the_reference_as_transformers() {
    use furiosa_opt_engine::speech::encoder;
    use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::encoder::Encoder;

    let file = reference("encoder.safetensors");
    let file = SafeTensors::deserialize(&file).unwrap();
    let (audio, _) = stage(&file, "audio");
    let directory = snapshot(QWEN3_TTS_1_7B.hub(), &["speech_tokenizer/*"]);
    let checkpoint = Checkpoint::new(directory.join("speech_tokenizer"), None).unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let speech: Encoder = checkpoint.load(&mut device).unwrap();
    let bf16s = |bytes: Vec<u8>| -> Vec<f32> {
        (bytes.as_chunks::<2>().0.iter())
            .map(|&b| bf16::from_bits(u16::from_le_bytes(b)).to_f32())
            .collect()
    };
    runtime().block_on(async {
        let start = std::time::Instant::now();
        let encoded = encoder::stages(&mut device, &speech, &audio).await.unwrap();
        eprintln!("encoded in {:?}", start.elapsed());
        let f32s = |bytes: Vec<u8>| -> Vec<f32> {
            (bytes.as_chunks::<4>().0.iter())
                .map(|&b| f32::from_le_bytes(b))
                .collect()
        };
        for ((index, raw_buffer), (rounded_index, rounded_buffer)) in
            encoded.layers.iter().zip(&encoded.rounded_layers)
        {
            assert_eq!(index, rounded_index);
            let (want, shape) = stage(&file, &format!("layer{index}"));
            let (bf16, _) = stage(&file, &format!("layer{index}_bf16"));
            let raw = f32s(download(&mut device, raw_buffer, shape[0] * shape[1] * 4).await);
            let rounded = f32s(
                download(&mut device, rounded_buffer, shape[0] * shape[1] * 4).await,
            );
            let host_rounded: Vec<f32> = raw
                .iter()
                .map(|&value| bf16::from_f32(value).to_f32())
                .collect();
            assert_eq!(rounded, host_rounded, "layer{index}: BF16 module boundary");
            let (full_precision, raw_bf16) = (cosine(&raw, &want), cosine(&raw, &bf16));
            let rounded_bf16 = cosine(&rounded, &bf16);
            eprintln!(
                "layer{index}: raw F32 cosine {full_precision:.6} to FP32, {raw_bf16:.6} to BF16; rounded BF16 cosine {rounded_bf16:.6} to BF16"
            );
            assert!(
                rounded_bf16 > 0.999,
                "layer{index}: rounded BF16 reference cosine {rounded_bf16} (raw F32 {raw_bf16})"
            );
        }
        for (name, buffer) in [
            ("seanet", &encoded.seanet),
            ("transformer", &encoded.transformed),
            ("downsampled", &encoded.latents),
        ] {
            let (want, shape) = stage(&file, name);
            let (bf16, _) = stage(&file, &format!("{name}_bf16"));
            let got = bf16s(download(&mut device, buffer, shape[0] * shape[1] * 2).await);
            let (full_precision, device_precision) = (cosine(&got, &want), cosine(&got, &bf16));
            eprintln!("{name}: cosine {full_precision:.6} to FP32, {device_precision:.6} to BF16");
            assert!(
                device_precision > 0.999,
                "{name}: BF16 reference cosine {device_precision}"
            );
        }
        let codes_bf16 = ids(&file, "codes_bf16");
        let want: Vec<[i32; 16]> = codes_bf16.as_chunks::<16>().0.to_vec();
        let codes_f32 = ids(&file, "codes");
        let want_f32: Vec<[i32; 16]> = codes_f32.as_chunks::<16>().0.to_vec();
        assert_eq!(want_f32.len(), want.len(), "FP32/BF16 code frame count");
        assert_eq!(encoded.codes.len(), want.len());
        let mut bf16_matches = [0usize; 16];
        let mut f32_matches = [0usize; 16];
        let mut oracle_disagreements = [0usize; 16];
        for (got, (want_bf16, want_f32)) in encoded.codes.iter().zip(want.iter().zip(&want_f32)) {
            for group in 0..16 {
                bf16_matches[group] += usize::from(got[group] == want_bf16[group]);
                f32_matches[group] += usize::from(got[group] == want_f32[group]);
                oracle_disagreements[group] += usize::from(want_bf16[group] != want_f32[group]);
            }
        }
        eprintln!(
            "codes matching BF16 / FP32 by codebook of {}: {bf16_matches:?} / {f32_matches:?}",
            want.len()
        );
        for group in 0..16 {
            let device_disagreements = want.len() - bf16_matches[group];
            assert!(
                device_disagreements <= oracle_disagreements[group],
                "codebook {group}: device differs from the BF16 oracle in {device_disagreements}/{} frames, beyond the independent FP32/BF16 oracle disagreement of {}/{} frames",
                want.len(),
                oracle_disagreements[group],
                want.len(),
            );
        }
    });
}

/// The speech decoder past its transformer on a device, fed BF16 Transformers' transformer rows,
/// gives each later stage's rows within a cosine of 0.99 of the BF16 reference.
#[test]
fn decodes_the_latents_as_transformers() {
    use furiosa_opt_engine::speech::qwen3_tts::{
        self as speech, First, Fourth, Rows1, Rows2, Rows3, Rows4, Second, Signal, Third,
    };
    use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::{
        FRAMES, Fifth, Frames, Latent, Latents, Samples, Twice, Waveform,
    };
    use furiosa_opt_std::prelude::{Pair, Symbol, m};

    let codec = reference("codec.safetensors");
    let codec = SafeTensors::deserialize(&codec).unwrap();
    let directory = snapshot(QWEN3_TTS_1_7B.hub(), &["speech_tokenizer/*"]);
    let checkpoint = Checkpoint::new(directory.join("speech_tokenizer"), None).unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let waveform: Waveform = checkpoint.load(&mut device).unwrap();
    let (latent, shape) = stage(&codec, "pre_transformer_bf16");
    assert!(shape[0] <= FRAMES && shape[1] == Latent::SIZE);
    let mut rows = vec![0u8; FRAMES * Latent::SIZE * 2];
    for (at, value) in latent.iter().enumerate() {
        rows[at * 2..at * 2 + 2].copy_from_slice(&bf16::from_f32(*value).to_bits().to_le_bytes());
    }
    async fn host<R: AxisName, W: AxisName>(device: &mut Device, signal: &Signal<R, W>) -> Vec<bf16>
    where
        m![R, W]: M,
    {
        signal
            .to_host::<m![R, W]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec()
    }
    runtime().block_on(async {
        let framed = &waveform.framed;
        let x: Signal<Frames, Latent> = upload(&mut device, &rows).await.try_into().unwrap();
        let [first, second] = &waveform.upsample;
        let mut agreements = Vec::new();
        let x: Signal<Twice, Latent> = speech::upsample(&mut device, first, &framed.twice, &x)
            .await
            .unwrap();
        agreements.push(compare(
            &codec,
            "upsample0_bf16",
            &host(&mut device, &x).await,
            Latent::SIZE,
        ));
        let x: Signal<Latents, Latent> = speech::upsample(&mut device, second, &framed.latents, &x)
            .await
            .unwrap();
        agreements.push(compare(
            &codec,
            "upsample1_bf16",
            &host(&mut device, &x).await,
            Latent::SIZE,
        ));
        let x = speech::convolve(&mut device, &waveform, x).await.unwrap();
        agreements.push(compare(
            &codec,
            "decoder0_bf16",
            &host(&mut device, &x).await,
            First::SIZE,
        ));
        let x: Signal<Rows1, Second> = speech::block(
            &mut device,
            &waveform.block1,
            (
                (&framed.first, qwen3_tts::codec::LEAD),
                (&framed.second, qwen3_tts::codec::LEADS[0]),
            ),
            &x,
        )
        .await
        .unwrap();
        agreements.push(compare(
            &codec,
            "decoder1_bf16",
            &host(&mut device, &x).await,
            Second::SIZE,
        ));
        let x: Signal<Rows2, Third> = speech::block(
            &mut device,
            &waveform.block2,
            (
                (&framed.second, qwen3_tts::codec::LEADS[0]),
                (&framed.third, qwen3_tts::codec::LEADS[1]),
            ),
            &x,
        )
        .await
        .unwrap();
        agreements.push(compare(
            &codec,
            "decoder2_bf16",
            &host(&mut device, &x).await,
            Third::SIZE,
        ));
        // The later blocks read rows of two and of four samples, as their units' rows hold.
        let x: Signal<speech::Pairs, qwen3_tts::codec::Third2> = speech::recast(x).unwrap();
        let x: Signal<Rows3, Fourth> = speech::block(
            &mut device,
            &waveform.block3,
            (
                (&framed.third, qwen3_tts::codec::LEADS[1] / 2),
                (&framed.fourth, qwen3_tts::codec::LEADS[2]),
            ),
            &x,
        )
        .await
        .unwrap();
        agreements.push(compare(
            &codec,
            "decoder3_bf16",
            &host(&mut device, &x).await,
            Fourth::SIZE,
        ));
        let x: Signal<speech::Quads, qwen3_tts::codec::Fourth4> = speech::recast(x).unwrap();
        let x: Signal<Rows4, Fifth> = speech::block(
            &mut device,
            &waveform.block4,
            (
                (&framed.fourth, qwen3_tts::codec::LEADS[2] / 4),
                (&framed.fifth, qwen3_tts::codec::LEADS[3]),
            ),
            &x,
        )
        .await
        .unwrap();
        agreements.push(compare(
            &codec,
            "decoder4_bf16",
            &host(&mut device, &x).await,
            Fifth::SIZE,
        ));
        let wave = speech::output(&mut device, &waveform, x).await.unwrap();
        let samples = host(&mut device, &wave).await;
        compare_waveform(&codec, "wav_bf16", &samples);
        assert_eq!(Samples::SIZE, 128);
        for agreement in agreements {
            assert!(agreement >= 0.99, "cosine {agreement}");
        }
    });
}

/// The whole speech decoder on a device turns the reference codes into each stage Transformers
/// computes with BF16 weights and activations, within a cosine of 0.99 of the BF16 reference.
#[test]
fn decodes_the_codes_as_transformers() {
    use furiosa_opt_engine::speech::qwen3_tts::{self as speech, Quantized, Signal};
    use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::front::{GROUPS, Picks};
    use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::{Codec, Frames, Latent};
    use furiosa_opt_models::tensor::parallel::Chip;
    use furiosa_opt_std::prelude::{HbmTensor, Pair, Symbol, m};

    let codec_reference = reference("codec.safetensors");
    let codec_reference = SafeTensors::deserialize(&codec_reference).unwrap();
    let outputs = reference("outputs.safetensors");
    let outputs = SafeTensors::deserialize(&outputs).unwrap();
    let codes = outputs.tensor("codes").unwrap();
    assert_eq!((codes.dtype(), codes.shape()[1]), (Dtype::I32, GROUPS));
    let codes: Vec<[i32; GROUPS]> = (codes.data().as_chunks::<4>().0.iter())
        .map(|&value| i32::from_le_bytes(value))
        .collect::<Vec<_>>()
        .as_chunks::<GROUPS>()
        .0
        .to_vec();
    let offsets = speech::offsets(&codes).unwrap();
    let bytes: Vec<u8> = offsets
        .iter()
        .flat_map(|offset| offset.to_le_bytes())
        .collect();
    let directory = snapshot(QWEN3_TTS_1_7B.hub(), &["speech_tokenizer/*"]);
    let checkpoint = Checkpoint::new(directory.join("speech_tokenizer"), None).unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let codec: Codec = checkpoint.load(&mut device).unwrap();
    async fn host<R: AxisName, W: AxisName>(device: &mut Device, signal: &Signal<R, W>) -> Vec<bf16>
    where
        m![R, W]: M,
    {
        signal
            .to_host::<m![R, W]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec()
    }
    runtime().block_on(async {
        let offsets: HbmTensor<i32, Chip, m![Picks]> =
            upload(&mut device, &bytes).await.try_into().unwrap();
        let mut agreements = Vec::new();
        let x: Signal<Frames, Quantized> = speech::quantize(&mut device, &codec.front, &offsets)
            .await
            .unwrap();
        let got = host(&mut device, &x).await;
        agreements.push(compare(
            &codec_reference,
            "quantized_bf16",
            &got,
            Quantized::SIZE,
        ));
        let x = speech::convolve_codes(&mut device, &codec.front, x)
            .await
            .unwrap();
        let got = host(&mut device, &x).await;
        agreements.push(compare(
            &codec_reference,
            "pre_conv_bf16",
            &got,
            Latent::SIZE,
        ));
        let x = speech::transform(&mut device, &codec.front, &x)
            .await
            .unwrap();
        let got = host(&mut device, &x).await;
        agreements.push(compare(
            &codec_reference,
            "pre_transformer_bf16",
            &got,
            Latent::SIZE,
        ));
        let wave = speech::decode(&mut device, &codec.waveform, &x)
            .await
            .unwrap();
        let samples = host(&mut device, &wave).await;
        compare_waveform(&codec_reference, "wav_bf16", &samples);
        let wave = speech::synthesize(&mut device, &codec, &offsets)
            .await
            .unwrap();
        let again = host(&mut device, &wave).await;
        assert_eq!(
            again, samples,
            "the chained launch decodes the same samples"
        );
        for agreement in agreements {
            assert!(agreement >= 0.99, "cosine {agreement}");
        }
    });
}

/// The FP32 values and shape of the tensor `name`.
fn stage(file: &SafeTensors<'_>, name: &str) -> (Vec<f32>, Vec<usize>) {
    let view = file.tensor(name).unwrap();
    let values = match view.dtype() {
        Dtype::F32 => view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&value| f32::from_le_bytes(value))
            .collect(),
        Dtype::BF16 => view
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&value| bf16::from_bits(u16::from_le_bytes(value)).to_f32())
            .collect(),
        dtype => panic!("{name} has unsupported reference dtype {dtype:?}"),
    };
    (values, view.shape().to_vec())
}

#[cfg(test)]
mod reference_stage_tests {
    use super::{agree, bf16, compare_waveform, stage};
    use safetensors::tensor::{Dtype, SafeTensors, TensorView, serialize};

    #[test]
    fn reads_bf16_reference_stages_as_fp32_values() {
        let storage = [0x3f80u16, 0xc000u16];
        let bytes: Vec<u8> = storage.into_iter().flat_map(u16::to_le_bytes).collect();
        let tensor = TensorView::new(Dtype::BF16, vec![2], &bytes).unwrap();
        let serialized = serialize([("stage", tensor)], &None).unwrap();
        let file = SafeTensors::deserialize(&serialized).unwrap();

        let (values, shape) = stage(&file, "stage");

        assert_eq!(shape, [2]);
        assert_eq!(values, [1.0, -2.0]);
    }

    #[test]
    fn accepts_equally_high_reference_picks() {
        agree(&[1], &[0], |_, entry| [2.0, 2.0][entry as usize], 1.0, 0.0);
    }

    #[test]
    #[should_panic(expected = "0 of the picks alike")]
    fn refuses_distinguishably_lower_reference_picks() {
        agree(&[1], &[0], |_, entry| [2.0, 1.0][entry as usize], 1.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "synthesis became silent against a nonzero reference")]
    fn rejects_silent_waveforms_against_a_nonzero_reference() {
        let mut expected = vec![0.0f32; 4096];
        expected[0] = 1e-5;
        expected[1] = -1e-5;
        let bytes: Vec<u8> = expected
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let tensor = TensorView::new(Dtype::F32, vec![4096, 1], &bytes).unwrap();
        let serialized = serialize([("wav", tensor)], &None).unwrap();
        let file = SafeTensors::deserialize(&serialized).unwrap();

        compare_waveform(&file, "wav", &vec![bf16::from_f32(0.0); expected.len()]);
    }
}

/// The cosine of `got` and `want`.
fn cosine(got: &[f32], want: &[f32]) -> f64 {
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum()
    };
    dot(got, want) / (dot(got, got) * dot(want, want)).sqrt()
}

/// The live rows of `got`, `width` channels a row, against the stage `name`: its rows and its
/// channels, the first of each of `got`'s rows. Requires its BF16 error to stay within twice the
/// independently captured FP32-to-BF16 rounding error, then returns the whole-stage cosine.
fn compare(codec: &SafeTensors<'_>, name: &str, got: &[bf16], width: usize) -> f64 {
    let (want, shape) = stage(codec, name);
    let (rows, channels) = (shape[0], shape[1]);
    let got: Vec<f32> = (0..rows * channels)
        .map(|at| got[at / channels * width + at % channels].to_f32())
        .collect();
    let agreement = cosine(&got, &want);
    let full_precision_name = name.strip_suffix("_bf16").unwrap_or(name);
    let (full_precision, full_shape) = stage(codec, full_precision_name);
    assert_eq!(full_shape, shape, "{name} FP32/BF16 reference shape");
    let reference_rounding = relative_rms(&full_precision, &want);
    let device_error = relative_rms(&got, &want);
    assert!(
        device_error <= 2.0 * reference_rounding,
        "{name}: device relative RMS {device_error} exceeds twice the captured FP32-to-BF16 rounding error {reference_rounding}"
    );
    let worst = (got.iter().zip(&want))
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    let scale = want.iter().map(|w| w.abs()).fold(0f32, f32::max);
    eprintln!(
        "{name}: {rows} x {channels}, cosine {agreement:.6}, relative RMS {device_error:.6} (reference rounding {reference_rounding:.6}), max error {worst} of {scale}"
    );
    agreement
}

/// RMS error relative to the reference norm, so cosine-equivalent amplitude scaling still fails.
fn relative_rms(got: &[f32], want: &[f32]) -> f64 {
    let (error, norm) = got
        .iter()
        .zip(want)
        .fold((0.0, 0.0), |(error, norm), (a, b)| {
            let (a, b) = (f64::from(*a), f64::from(*b));
            (error + (a - b).powi(2), norm + b.powi(2))
        });
    (error / norm.max(f64::MIN_POSITIVE)).sqrt()
}

/// A finite, nonzero reference waveform checks synthesis activity, absolute error and the same
/// independently calibrated FP32/BF16 error bound as the decoder's intermediate stages.
fn compare_waveform(codec: &SafeTensors<'_>, name: &str, got: &[bf16]) {
    let (want, shape) = stage(codec, name);
    assert_eq!(shape[1], 1, "wav is one channel");
    assert_eq!(shape[0], want.len());
    let peak = want.iter().map(|value| value.abs()).fold(0.0f32, f32::max);
    let rms = (want
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        / want.len() as f64)
        .sqrt();
    assert!(
        want.iter().all(|value| value.is_finite()) && peak > 0.0 && rms > 0.0,
        "the reference waveform must be finite and nonzero: peak {peak}, RMS {rms}"
    );
    assert!(
        got.len() >= want.len(),
        "device output is shorter than the reference"
    );
    let got = &got[..want.len()];
    let got_peak = got
        .iter()
        .map(|value| value.to_f32().abs())
        .fold(0.0f32, f32::max);
    let got_rms = (got
        .iter()
        .map(|value| f64::from(value.to_f32()).powi(2))
        .sum::<f64>()
        / want.len() as f64)
        .sqrt();
    assert!(
        got_peak >= peak * 0.5 && got_rms >= rms * 0.5,
        "synthesis became silent against a nonzero reference: peak {got_peak} of {peak}, RMS {got_rms} of {rms}"
    );
    let worst = got
        .iter()
        .zip(&want)
        .map(|(got, want)| (got.to_f32() - want).abs())
        .fold(0.0f32, f32::max);
    let tolerance = 2.0 * peak;
    eprintln!(
        "wav: peak {peak}, RMS {rms}, output peak {got_peak}, RMS {got_rms}, max error {worst} (limit {tolerance})"
    );
    assert!(
        worst <= tolerance,
        "wav max error {worst} exceeds {tolerance}"
    );
    let agreement = compare(codec, name, got, 1);
    assert!(agreement >= 0.99, "wav cosine {agreement}");
}
