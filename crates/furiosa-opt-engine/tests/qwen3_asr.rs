//! Qwen3-ASR through the engine's Rust API: the published checkpoint selects the text model, which
//! loads strictly under `model` beside the audio tower it ignores, and for its encoder the tower;
//! on a device, the tower turns the clip's mel frames into Transformers' audio rows, and the text
//! model fed them at the prompt's placeholders transcribes the clip as Transformers does.

#![feature(adt_const_params, unsized_const_params)]

mod common;

use std::path::PathBuf;
use std::process::{Command, Stdio};

use furiosa_opt_engine::decoder::{self, Cache, HbmTensor, Keep, Request, Rows};
use furiosa_opt_engine::encoder;
use furiosa_opt_engine::{Checkpoint, Decoder, Encoder};
use furiosa_opt_models::load::{Context, Load, Shapes};
use furiosa_opt_models::models::Implements;
use furiosa_opt_models::models::decoder::attention::qwen3;
use furiosa_opt_models::models::decoder::form;
use furiosa_opt_models::models::vision_language::qwen3_asr;
use furiosa_opt_models::models::vision_language::qwen3_asr::audio::Tower;
use furiosa_opt_std::prelude::{Device, HbmBuffer, HostBufferSlice, Topology, bf16};
use safetensors::{Dtype, SafeTensors};

use common::Published;

const QWEN3_ASR_1_7B: Published = Published::new(
    "Qwen/Qwen3-ASR-1.7B-hf",
    "bcd2b5b7f32b480ab5790554cfa8347f246a14f3",
);

/// The prompt's `<|audio_pad|>` token, whose rows the audio rows replace.
const AUDIO: i32 = 151676;

/// The BF16 text model over the memory that checks shapes.
type Text = qwen3_asr::Conditional<
    qwen3::Size<"1.7B">,
    qwen3::CatalogBody<qwen3::Size<"1.7B">, form::Affine, bf16, Shapes>,
    qwen3::LmHead<qwen3::Size<"1.7B">, Shapes>,
    form::Affine,
>;

// # The published checkpoint

/// The published config selects the 1.7B text model of the `qwen3_asr` family, in BF16.
#[test]
fn selects_the_text_model() {
    let decoder = Decoder::new(&QWEN3_ASR_1_7B.checkpoint(), decoder::Options::new()).unwrap();
    let class = decoder.class();
    assert_eq!(
        (
            class.family,
            class.name,
            decoder.size(),
            decoder.precision()
        ),
        ("qwen3_asr", "ForConditionalGeneration", "1.7B", Dtype::BF16)
    );
}

/// The text model reads every name under `model.language_model`, ties its head to the token table
/// and ignores the audio tower and its projector.
#[test]
fn text_model_loads_strictly() {
    let checkpoint = QWEN3_ASR_1_7B.declared();
    let scope = Text::scope(&checkpoint).unwrap();
    assert_eq!(scope, "model");
    Context::new(None)
        .field("", scope, |cx| <Text as Load<_>>::load(cx, &checkpoint))
        .unwrap();
}

/// A load of the media encoder alone selects the audio tower and its projector, which read every
/// name under `model.audio_tower` and `model.multi_modal_projector` and ignore the text model.
#[test]
fn the_encoder_is_the_audio_tower() {
    let encoder = Encoder::new(&QWEN3_ASR_1_7B.checkpoint(), encoder::Options::new()).unwrap();
    let class = encoder.class();
    assert_eq!((class.family, class.name), ("qwen3_asr", "Encoder"));
    let checkpoint = QWEN3_ASR_1_7B.declared();
    let scope = <Tower as Implements>::scope(&checkpoint).unwrap();
    assert_eq!(scope, "model");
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

/// The checked-in, compact reference file `name` for the pinned ASR checkpoint.
fn reference(name: &str) -> &'static [u8] {
    match name {
        "inputs.safetensors" => include_bytes!("reference/qwen3_asr/fixtures/inputs.safetensors"),
        "outputs.safetensors" => {
            include_bytes!("reference/qwen3_asr/fixtures/outputs.safetensors")
        }
        "encoder.safetensors" => {
            include_bytes!("reference/qwen3_asr/fixtures/encoder.safetensors")
        }
        _ => panic!("unknown Qwen3-ASR reference file {name}"),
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

/// The text model fed the prompt one row a call through a scattered block table, each audio
/// placeholder's row replaced by Transformers' audio row, continues it with Transformers' greedy
/// transcript.
#[test]
fn transcribes_the_clip_as_transformers() {
    let (inputs, outputs) = (
        reference("inputs.safetensors"),
        reference("outputs.safetensors"),
    );
    let (inputs, outputs) = (
        SafeTensors::deserialize(&inputs).unwrap(),
        SafeTensors::deserialize(&outputs).unwrap(),
    );
    let prompt = ids(&inputs, "prompt");
    let continuation = ids(&outputs, "continuation");
    let audio = outputs.tensor("audio_rows").unwrap();
    assert_eq!(audio.dtype(), Dtype::BF16);
    let &[count, width] = audio.shape() else {
        panic!("audio rows are a matrix");
    };
    let first = prompt.iter().position(|&token| token == AUDIO).unwrap();
    assert!(prompt[first..first + count].iter().all(|&t| t == AUDIO));
    let row = |at: usize| &audio.data()[at * width * 2..(at + 1) * width * 2];

    let directory = snapshot(QWEN3_ASR_1_7B.hub(), &["*.json", "*.safetensors"]);
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let model = Decoder::new(&checkpoint, decoder::Options::new()).unwrap();
    let weights = model.load(&mut device, &checkpoint).unwrap();
    // The audio placeholders make the prompt longer than the familiar 96-token six-block case.
    // Allocate enough pages for the whole prompt and continuation.
    let pages = (prompt.len() + continuation.len()).div_ceil(model.limits().cache.pools[0].block);
    let blocks: Vec<u32> = (0..pages as u32).collect();
    runtime().block_on(async {
        let cache = Cache::new(&device, &model.limits().cache, pages).unwrap();
        let (mut selected, mut transcript) = (0, Vec::new());
        for position in 0..prompt.len() + continuation.len() - 1 {
            let input = prompt.get(position).copied().unwrap_or(selected);
            let ids = upload(&mut device, &input.to_le_bytes()).await;
            let overrides = match position.checked_sub(first) {
                Some(at) if at < count => vec![(0, upload(&mut device, row(at)).await)],
                _ => Vec::new(),
            };
            let request = Request {
                rows: vec![blocks.clone()],
                cached: position,
                tokens: Rows::new(&ids, 0..1).unwrap(),
                keep: Keep::Last,
                adapter: None,
                positions: None,
                mask: None,
                overrides,
            };
            let tokens = model
                .forward(
                    &mut device,
                    &weights,
                    &cache,
                    std::slice::from_ref(&request),
                    &[],
                )
                .await
                .unwrap();
            selected = token(&mut device, tokens).await;
            if position + 1 >= prompt.len() {
                transcript.push(selected);
            }
        }
        assert_eq!(transcript, continuation);
    });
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

/// The BF16 values of `bytes`.
fn values(bytes: &[u8]) -> Vec<f32> {
    (bytes.as_chunks::<2>().0.iter())
        .map(|&value| bf16::from_bits(u16::from_le_bytes(value)).to_f32())
        .collect()
}

/// FP32 values from the independent full-precision reference.
fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&value| f32::from_le_bytes(value))
        .collect()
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

/// The tower's convolutions, flattening and positions on a device turn the clip's mel frames into
/// the rows Transformers' do, each within a cosine of 0.999.
#[test]
fn embeds_the_clip_as_transformers() {
    use furiosa_opt_engine::vision_language::qwen3_asr::{self as engine, Embedded, Frames, Times};
    use furiosa_opt_models::models::vision_language::qwen3_asr::audio::{Eight, Frontend, Width};
    use furiosa_opt_std::prelude::{Pair, Symbol, m};
    let inputs = reference("inputs.safetensors");
    let inputs = SafeTensors::deserialize(&inputs).unwrap();
    let encoder = reference("encoder.safetensors");
    let encoder = SafeTensors::deserialize(&encoder).unwrap();
    let rows = mel_frames(&inputs);
    let directory = snapshot(QWEN3_ASR_1_7B.hub(), &["*.json", "*.safetensors"]);
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let frontend: Frontend = Context::new(&mut device)
        .field("", "model.audio_tower", |cx| Load::load(cx, &checkpoint))
        .unwrap();
    let want = encoder.tensor("embedded").unwrap();
    let want_f32 = f32_values(encoder.tensor("embedded_f32").unwrap().data());
    let &[count, width] = want.shape() else {
        panic!("embedded audio rows are a matrix");
    };
    let want = values(want.data());
    assert_eq!(want_f32.len(), want.len());
    runtime().block_on(async {
        let frames: Frames<Eight> = upload(&mut device, &rows).await.try_into().unwrap();
        let offsets = &frontend.offsets.2;
        let embedded: Embedded = engine::embed(&frontend, &mut device, &frames, offsets)
            .await
            .unwrap();
        let got = embedded
            .to_host::<m![Times, Width]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let got: Vec<f32> = got.iter().map(|value| value.to_f32()).collect();
        let device_error = relative_rms(&got, &want);
        let reference_rounding = relative_rms(&want_f32, &want);
        assert!(
            device_error <= 2.0 * reference_rounding,
            "BF16 device output relative RMS {device_error} exceeds twice the captured FP32-to-BF16 rounding error {reference_rounding}"
        );
        for row in 0..count {
            let (got, want) = (&got[row * width..][..width], &want[row * width..][..width]);
            let agreement = cosine(got, want);
            assert!(agreement >= 0.999, "row {row}: cosine {agreement}");
        }
    });
}

/// The reference prompt's mel frames as a launch holds them: frame-major BF16 rows of 128
/// features, the launch's chunks past the clip's and its last frame all zeros.
fn mel_frames(inputs: &SafeTensors<'_>) -> Vec<u8> {
    use furiosa_opt_models::models::vision_language::qwen3_asr::audio::{CHUNKS, FRAMES};
    let mel = inputs.tensor("input_features").unwrap();
    let (bins, frames) = (mel.shape()[0], mel.shape()[1]);
    let mel: Vec<f32> = (mel.data().as_chunks::<4>().0.iter())
        .map(|&value| f32::from_le_bytes(value))
        .collect();
    let mut rows = vec![0u8; (CHUNKS * FRAMES + 1) * bins * 2];
    for frame in 0..frames {
        for bin in 0..bins {
            let value = bf16::from_f32(mel[bin * frames + frame])
                .to_bits()
                .to_le_bytes();
            rows[(frame * bins + bin) * 2..][..2].copy_from_slice(&value);
        }
    }
    rows
}

/// The checkpoint's media encoder, the tower and projector, turns the clip's mel frames on a device
/// into audio rows within a cosine of 0.998 of Transformers', and the text model fed them
/// transcribes the clip as Transformers does: the whole of Qwen3-ASR on the device.
#[test]
fn transcribes_the_clip_from_its_mel_frames() {
    use furiosa_opt_engine::encoder::Audio;
    let (inputs, outputs) = (
        reference("inputs.safetensors"),
        reference("outputs.safetensors"),
    );
    let (inputs, outputs) = (
        SafeTensors::deserialize(&inputs).unwrap(),
        SafeTensors::deserialize(&outputs).unwrap(),
    );
    let prompt = ids(&inputs, "prompt");
    let continuation = ids(&outputs, "continuation");
    let want = outputs.tensor("audio_rows").unwrap();
    let (count, width) = (want.shape()[0], want.shape()[1]);
    let want = values(want.data());
    let first = prompt.iter().position(|&token| token == AUDIO).unwrap();
    let directory = snapshot(QWEN3_ASR_1_7B.hub(), &["*.json", "*.safetensors"]);
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    let encoder = Encoder::new(&checkpoint, encoder::Options::new()).unwrap();
    let encoder_weights = encoder.load(&mut device, &checkpoint).unwrap();
    let model = Decoder::new(&checkpoint, decoder::Options::new()).unwrap();
    let weights = model.load(&mut device, &checkpoint).unwrap();
    let pages = (prompt.len() + continuation.len()).div_ceil(model.limits().cache.pools[0].block);
    let blocks: Vec<u32> = (0..pages as u32).collect();
    runtime().block_on(async {
        let frames = inputs.tensor("input_features").unwrap().shape()[1];
        let mel = mel_frames(&inputs);
        let clip = Audio::new(upload(&mut device, &mel[..frames * 128 * 2]).await, frames);
        let embedded = (encoder.audio(&mut device, &encoder_weights, std::slice::from_ref(&clip)))
            .await
            .unwrap();
        let [embedded] = &embedded[..] else {
            panic!("one clip embeds as one tensor");
        };
        assert_eq!(embedded.shape, [count, width]);
        let rows = embedded.buffer.alias(..).unwrap();
        let mut host = vec![0u8; rows.size()];
        rows.to_host(&mut device.pdma)
            .output(&mut host[..])
            .await
            .unwrap();
        let got = values(&host);
        let agreements: Vec<f64> = (0..count)
            .map(|row| cosine(&got[row * width..][..width], &want[row * width..][..width]))
            .collect();
        let least = agreements.iter().copied().fold(1.0, f64::min);
        eprintln!("least cosine of the audio rows: {least}");
        assert!(least >= 0.998, "{agreements:?}");
        let cache = Cache::new(&device, &model.limits().cache, pages).unwrap();
        let (mut selected, mut transcript) = (0, Vec::new());
        let row = width * 2;
        let mut position = 0;
        while position < prompt.len() + continuation.len() - 1 {
            // Prefill at the advertised capacity: the audio span crosses its first chunk.
            let end = if position < prompt.len() {
                (position + model.limits().rows).min(prompt.len())
            } else {
                position + 1
            };
            let input = if position < prompt.len() {
                prompt[position..end].to_vec()
            } else {
                vec![selected]
            };
            let ids: Vec<u8> = input.iter().flat_map(|token| token.to_le_bytes()).collect();
            let ids = upload(&mut device, &ids).await;
            let (start, stop) = (position.max(first), end.min(first + count));
            let overrides = if start < stop {
                vec![(
                    start - position,
                    rows.alias((start - first) * row..(stop - first) * row)
                        .unwrap(),
                )]
            } else {
                Vec::new()
            };
            let request = Request {
                rows: vec![blocks.clone()],
                cached: position,
                tokens: Rows::new(&ids, 0..end - position).unwrap(),
                keep: if end >= prompt.len() {
                    Keep::Last
                } else {
                    Keep::None
                },
                adapter: None,
                positions: None,
                mask: None,
                overrides,
            };
            let tokens = model
                .forward(
                    &mut device,
                    &weights,
                    &cache,
                    std::slice::from_ref(&request),
                    &[],
                )
                .await
                .unwrap();
            if end >= prompt.len() {
                selected = token(&mut device, tokens).await;
                transcript.push(selected);
            }
            position = end;
        }
        assert_eq!(transcript, continuation);
    });
}
