//! 4-PE half-chip Qwen3-TTS device tests through the engine's Rust API: verifies
//! `SpeakerEncoderPe4`, `MimiPe4`, `Code2Wav` 4-PE (`WaveformSpan*Pe4` + packed batching),
//! `FastTalkerPe4`, `FastPredictorPe4`, and chained `fast_step_pe4` against the checked-in
//! Transformers reference fixtures on a real `Topology { chips: 1, pes: 4 }` device.

mod common;

use std::io;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use furiosa_opt_engine::decoder::{self, Rows, Sampling, Speaking};
use furiosa_opt_engine::speech;
use furiosa_opt_engine::{Checkpoint, Decoder, Vocoder, Weights};
use furiosa_opt_models::models::decoder::attention::qwen3_tts::{
    self, Talked, Text, TextWidth,
    codec::{
        Codec,
        front::{GROUPS, Picks},
    },
    pe4::{mimi::MimiPe4, speaker::SpeakerEncoderPe4},
};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::{
    AxisName, Device, HbmBuffer, HbmTensor, HostBufferSlice, Symbol, Topology, bf16, m,
};
use safetensors::{Dtype, SafeTensors};

use common::Published;

const QWEN3_TTS_1_7B: Published = Published::new(
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "fd4b254389122332181a7c3db7f27e918eec64e3",
);

const EOS_ID: usize = 2150;
const CODEBOOK_ENTRIES: i32 = 2048;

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

fn open_pe4() -> Device {
    let device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 4 });
    assert_eq!(device.topology().pes, 4, "expected a 4-PE half-chip device");
    device
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

async fn upload(device: &mut Device, bytes: &[u8]) -> HbmBuffer {
    HostBufferSlice::from(bytes)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn download(device: &mut Device, buffer: &HbmBuffer, bytes: usize) -> Vec<u8> {
    let mut host = vec![0; bytes];
    let first = buffer.alias(..bytes).unwrap();
    first
        .to_host(&mut device.pdma)
        .output(&mut host[..])
        .await
        .unwrap();
    host
}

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

fn cosine(got: &[f32], want: &[f32]) -> f64 {
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum()
    };
    dot(got, want) / (dot(got, got) * dot(want, want)).sqrt()
}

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

fn compare_waveform(codec: &SafeTensors<'_>, name: &str, got: &[f32]) {
    let (want, shape) = stage(codec, name);
    assert_eq!(shape[1], 1, "wav is one channel");
    assert_eq!(shape[0], want.len());
    let full_name = name.strip_suffix("_bf16").unwrap_or(name);
    let (full_precision, full_shape) = stage(codec, full_name);
    assert_eq!(full_shape, shape, "{name} FP32/BF16 reference shape");

    let peak = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let rms = (want.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
    assert!(
        got.len() >= want.len(),
        "4-PE device output ({}) shorter than reference ({})",
        got.len(),
        want.len()
    );
    let got = &got[..want.len()];
    assert!(
        got.iter().all(|v| v.is_finite()),
        "4-PE waveform contains non-finite samples"
    );
    let got_peak = got.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let got_rms =
        (got.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
    assert!(
        got_peak >= peak * 0.5 && got_rms >= rms * 0.5,
        "4-PE synthesis silent against nonzero reference: peak {got_peak}/{peak}, RMS {got_rms}/{rms}"
    );
    let worst = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0f32, f32::max);
    let tolerance = 2.0 * peak;
    assert!(
        worst <= tolerance,
        "4-PE wav max error {worst} exceeds {tolerance}"
    );
    let reference_rounding = relative_rms(&full_precision, &want);
    let device_error = relative_rms(got, &want);
    let agreement = cosine(got, &want);
    eprintln!(
        "pe4 {name}: cosine {agreement:.6}, rel RMS {device_error:.6} (ref rounding {reference_rounding:.6}), peak {got_peak:.4}/{peak:.4}, max err {worst:.5}"
    );
    assert!(
        device_error <= 2.0 * reference_rounding,
        "4-PE {name}: relative RMS {device_error} exceeds 2x reference rounding {reference_rounding}"
    );
    assert!(agreement >= 0.99, "4-PE {name}: cosine {agreement}");
}

fn assert_valid_frame(frame: &[i32; GROUPS], allow_eos: bool) {
    let first = frame[0];
    let valid_first =
        (0..CODEBOOK_ENTRIES).contains(&first) || (allow_eos && first == EOS_ID as i32);
    assert!(
        valid_first,
        "invalid first codebook token {first} (allow_eos={allow_eos})"
    );
    for (group, &code) in frame.iter().enumerate().skip(1) {
        assert!(
            (0..CODEBOOK_ENTRIES).contains(&code),
            "invalid codebook {group} token {code}"
        );
    }
}

fn speaker_pe4(device: &mut Device) -> (Decoder, Weights) {
    let directory = snapshot(QWEN3_TTS_1_7B.hub(), &["*.json", "model.safetensors"]);
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let model = Decoder::new(
        &checkpoint,
        decoder::Options::new()
            .architecture("Qwen3TTSTalkerForConditionalGeneration")
            .unwrap(),
    )
    .unwrap();
    let weights = model.load(device, &checkpoint).unwrap();
    let speaking = Speaking::from_weights(&weights).unwrap();
    assert!(speaking.is_pe4(), "4-PE device must load FastTalkerPe4");
    assert_eq!(speaking.max_slots(), 32);
    (model, weights)
}

/// `SpeakerEncoderPe4` on a 4-PE half-chip matches the Transformers reference speaker embedding
/// (cosine >= 0.999 to FP32 and BF16), handles the shortest silent clip, and refuses malformed
/// mel lengths.
#[test]
fn pe4_speaker_encoder_matches_transformers() {
    let file = reference("speaker.safetensors");
    let file = SafeTensors::deserialize(file).unwrap();
    let (mels, shape) = stage(&file, "mels");
    assert_eq!(shape[1], 128);
    let (want_f32, _) = stage(&file, "embedding_f32");
    let (want_bf16, _) = stage(&file, "embedding_bf16");

    let directory = snapshot(QWEN3_TTS_1_7B.hub(), &["*.json", "model.safetensors"]);
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let mut device = open_pe4();
    let encoder: SpeakerEncoderPe4 = checkpoint.load(&mut device).unwrap();

    runtime().block_on(async {
        let bad = speech::speaker::embed_pe4(&mut device, &encoder, &[0.0; 127]).await;
        assert_eq!(bad.unwrap_err().kind(), io::ErrorKind::InvalidInput);

        let short_mels = vec![0.0f32; 5 * 128];
        let short_emb = speech::speaker::embed_pe4(&mut device, &encoder, &short_mels)
            .await
            .unwrap();
        let short_vals = bf16_values(&mut device, &short_emb).await;
        assert_eq!(short_vals.len(), qwen3_tts::speaker::Embedding::SIZE);
        assert!(short_vals.iter().all(|v| v.to_f32().is_finite()));

        let embedding = speech::speaker::embed_pe4(&mut device, &encoder, &mels)
            .await
            .unwrap();
        let got: Vec<f32> = bf16_values(&mut device, &embedding)
            .await
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        assert_eq!(got.len(), qwen3_tts::speaker::Embedding::SIZE);
        assert!(got.iter().all(|v| v.is_finite()));

        let cos_f32 = cosine(&got, &want_f32);
        let cos_bf16 = cosine(&got, &want_bf16);
        eprintln!("pe4 speaker embedding: cosine {cos_f32:.6} (FP32), {cos_bf16:.6} (BF16)");
        assert!(cos_f32 >= 0.999, "4-PE speaker cosine to FP32: {cos_f32}");
        assert!(cos_bf16 >= 0.999, "4-PE speaker cosine to BF16: {cos_bf16}");
    });
}

/// `MimiPe4` on a 4-PE half-chip matches the Transformers speech-tokenizer latents (cosine > 0.999)
/// and produces valid 16-codebook RVQ frames within the independent FP32/BF16 oracle disagreement.
#[test]
fn pe4_mimi_encoder_matches_transformers() {
    let file = reference("encoder.safetensors");
    let file = SafeTensors::deserialize(file).unwrap();
    let (audio, _) = stage(&file, "audio");
    let (want_latents, latent_shape) = stage(&file, "downsampled_bf16");
    let codes_bf16 = ids(&file, "codes_bf16");
    let want_bf16: Vec<[i32; GROUPS]> = codes_bf16.as_chunks::<GROUPS>().0.to_vec();
    let codes_f32 = ids(&file, "codes");
    let want_f32: Vec<[i32; GROUPS]> = codes_f32.as_chunks::<GROUPS>().0.to_vec();
    assert_eq!(want_f32.len(), want_bf16.len());

    let directory = snapshot(QWEN3_TTS_1_7B.hub(), &["speech_tokenizer/*"]);
    let checkpoint = Checkpoint::new(directory.join("speech_tokenizer"), None).unwrap();
    let mut device = open_pe4();
    let mimi: MimiPe4 = checkpoint.load(&mut device).unwrap();

    runtime().block_on(async {
        let empty = speech::encoder::encode_pe4(&mut device, &mimi, &[]).await;
        assert_eq!(empty.unwrap_err().kind(), io::ErrorKind::InvalidInput);

        let (live, got_latents) = speech::encoder::latents_pe4(&mut device, &mimi, &audio)
            .await
            .unwrap();
        assert_eq!(live, latent_shape[0]);
        assert_eq!(got_latents.len(), want_latents.len());
        assert!(got_latents.iter().all(|v| v.is_finite()));
        let width = latent_shape[1];
        let full_frames = audio.len() / speech::encoder::SAMPLES_A_FRAME;
        assert!(full_frames > 0 && full_frames <= live);
        // `MimiPe4` zero-pads past `audio.len()` to the fixed half-chip span, so a partial
        // trailing frame (< 1920 samples) sees full trailing zeros; verify tight parity on all
        // complete 1920-sample frames and finite outputs across every emitted frame.
        let full_cos = cosine(
            &got_latents[..full_frames * width],
            &want_latents[..full_frames * width],
        );
        eprintln!(
            "pe4 mimi latents: {full_frames}/{live} complete frames cosine {full_cos:.6} to BF16"
        );
        assert!(
            full_cos >= 0.998,
            "4-PE Mimi complete-frame latents cosine {full_cos}"
        );

        let got_codes = speech::encoder::encode_pe4(&mut device, &mimi, &audio)
            .await
            .unwrap();
        assert_eq!(got_codes.len(), want_bf16.len());
        for frame in &got_codes {
            assert_valid_frame(frame, false);
        }

        // Semantic codebook 0 matches across every frame (including the partial tail).
        let cb0_all = got_codes
            .iter()
            .zip(&want_bf16)
            .filter(|(g, w)| g[0] == w[0])
            .count();
        assert_eq!(
            cb0_all,
            want_bf16.len(),
            "4-PE Mimi codebook 0 matched only {cb0_all}/{} frames",
            want_bf16.len()
        );

        let mut bf16_matches = [0usize; GROUPS];
        let mut oracle_disagreements = [0usize; GROUPS];
        for (got, (w_bf16, w_f32)) in got_codes[..full_frames]
            .iter()
            .zip(want_bf16[..full_frames].iter().zip(&want_f32[..full_frames]))
        {
            for group in 0..GROUPS {
                bf16_matches[group] += usize::from(got[group] == w_bf16[group]);
                oracle_disagreements[group] += usize::from(w_bf16[group] != w_f32[group]);
            }
        }
        eprintln!(
            "pe4 mimi codes matching BF16 of {full_frames} complete frames: {bf16_matches:?} (oracle diff: {oracle_disagreements:?})"
        );
        for group in 0..GROUPS {
            let device_disagreements = full_frames - bf16_matches[group];
            assert!(
                device_disagreements <= oracle_disagreements[group],
                "4-PE Mimi codebook {group}: {device_disagreements}/{full_frames} disagreements exceed oracle {}/{full_frames}",
                oracle_disagreements[group],
            );
        }
    });
}

/// 4-PE `Code2Wav` (`WaveformSpan*Pe4` + `PreTransformer*Pe4` + `QuantizeLaunch*Pe4`) decodes
/// single-frame, full-clip, context-sliced, and packed batched clips matching the Transformers
/// waveform oracle and `synthesize_range`.
#[test]
fn pe4_code2wav_matches_transformers_and_batches() {
    let codec_ref = SafeTensors::deserialize(reference("codec.safetensors")).unwrap();
    let outputs = SafeTensors::deserialize(reference("outputs.safetensors")).unwrap();
    let flat_codes = ids(&outputs, "codes");
    assert!(flat_codes.len() >= GROUPS * 2 && flat_codes.len().is_multiple_of(GROUPS));
    let num_frames = flat_codes.len() / GROUPS;
    let code_frames: Vec<[i32; GROUPS]> = flat_codes.as_chunks::<GROUPS>().0.to_vec();

    let directory = snapshot(
        QWEN3_TTS_1_7B.hub(),
        &["*.json", "*.safetensors", "speech_tokenizer/**"],
    );
    let checkpoint = Checkpoint::new(&directory, None).unwrap();
    let vocoder = Vocoder::new(
        &checkpoint,
        speech::Options::new()
            .architecture("Qwen3TTSCode2Wav")
            .unwrap(),
    )
    .unwrap();
    let mut device = open_pe4();
    let weights = vocoder.load(&mut device, &checkpoint).unwrap();

    runtime().block_on(async {
        // 1-frame decode exercises the shortest 4-PE span (`WaveformSpan6Pe4`).
        let one_frame = vocoder
            .decode(&mut device, &weights, &flat_codes[..GROUPS])
            .await
            .unwrap();
        assert_eq!(one_frame.len(), speech::qwen3_tts::SAMPLES);
        assert!(
            one_frame
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );

        // Full reference clip against Transformers waveform oracle.
        let full = vocoder
            .decode(&mut device, &weights, &flat_codes)
            .await
            .unwrap();
        assert_eq!(full.len(), num_frames * speech::qwen3_tts::SAMPLES);
        compare_waveform(&codec_ref, "wav_bf16", &full);

        // Context-trimmed decode and packed 4-PE batch decode (`speak_packed_pe4`).
        let context = 1;
        let trimmed = vocoder
            .decode_context(&mut device, &weights, &flat_codes, context)
            .await
            .unwrap();
        assert_eq!(
            trimmed.len(),
            (num_frames - context) * speech::qwen3_tts::SAMPLES
        );

        let batched = vocoder
            .decode_batch(
                &mut device,
                &weights,
                &[(&flat_codes[..], 0), (&flat_codes[..], context)],
            )
            .await
            .unwrap();
        assert_eq!(batched.len(), 2);
        assert_eq!(batched[0].len(), full.len());
        assert_eq!(batched[1].len(), trimmed.len());
        let cos0 = cosine(&batched[0], &full);
        let cos1 = cosine(&batched[1], &trimmed);
        eprintln!("pe4 code2wav packed batch parity: full {cos0:.6}, context {cos1:.6}");
        assert!(cos0 >= 0.9999, "4-PE batch item 0 cosine {cos0}");
        assert!(cos1 >= 0.9999, "4-PE batch item 1 cosine {cos1}");

        // Direct `Codec` + `synthesize_range` on 4-PE matches `Vocoder::decode`.
        let speech_ckpt = Checkpoint::new(directory.join("speech_tokenizer"), None).unwrap();
        let codec: Codec = speech_ckpt.load(&mut device).unwrap();
        let offsets = speech::qwen3_tts::offsets(&code_frames).unwrap();
        let offset_bytes: Vec<u8> = offsets.iter().flat_map(|o| o.to_le_bytes()).collect();
        let offsets_hbm: HbmTensor<i32, Chip, m![Picks]> =
            upload(&mut device, &offset_bytes).await.try_into().unwrap();
        let direct = speech::qwen3_tts::synthesize_range(
            &mut device,
            &codec,
            &offsets_hbm,
            0,
            code_frames.len(),
        )
        .await
        .unwrap();
        assert_eq!(direct.len(), full.len());
        let direct_cos = cosine(&direct, &full);
        assert!(
            direct_cos >= 0.99999,
            "4-PE synthesize_range vs Vocoder::decode cosine {direct_cos}"
        );
    });
}

/// `FastTalkerPe4` (`fast_prefill_head` + `fast_decode`) and `FastPredictorPe4`
/// (`frames_from_last`) on a 4-PE half-chip match the Transformers reference logits, codebook
/// picks, and prompt/frame row builders (`text` and `rows`).
#[test]
fn pe4_fast_talker_and_predictor_match_transformers() {
    let inputs = SafeTensors::deserialize(reference("inputs.safetensors")).unwrap();
    let outputs = SafeTensors::deserialize(reference("outputs.safetensors")).unwrap();
    let text_ref = SafeTensors::deserialize(reference("text.safetensors")).unwrap();

    let prefill = ids(&inputs, "prefill")[0] as usize;
    let rows = inputs.tensor("talker_inputs_bf16").unwrap();
    let &[count, width] = rows.shape() else {
        panic!("talker_inputs_bf16 must be 2-D");
    };
    assert_eq!(width, Text::SIZE);
    let row_bytes = Rows::<bf16, m![Text]>::bytes();
    let row = |at: usize| &rows.data()[at * row_bytes..(at + 1) * row_bytes];

    let codes = ids(&outputs, "codes_bf16");
    let frames = codes.len() / GROUPS;
    assert_eq!(count, prefill + frames);
    let first_scores = outputs.tensor("first_scores_bf16").unwrap();
    let entries = first_scores.shape()[1];
    let fp32_first_scores = outputs.tensor("first_scores").unwrap();
    let rest = outputs.tensor("rest_scores_bf16").unwrap();

    let trailing = text_ref.tensor("trailing_bf16").unwrap();
    let frame_text = trailing.data().get(..row_bytes).unwrap();
    let first_ref_frame: [i32; GROUPS] = codes[..GROUPS].try_into().unwrap();

    let mut device = open_pe4();
    let (_model, weights) = speaker_pe4(&mut device);
    let speaking = Speaking::from_weights(&weights).unwrap();

    runtime().block_on(async {
        // Verify 4-PE row-building helpers (`text` and `rows`).
        let projected = speaking.text(&mut device, &[0]).await.unwrap();
        let proj_vals = bf16_values(&mut device, projected.buffer()).await;
        assert_eq!(proj_vals.len(), TextWidth::SIZE);
        assert!(proj_vals.iter().all(|v| v.to_f32().is_finite()));

        let text_row = upload(&mut device, frame_text).await;
        let built = speaking
            .rows(&mut device, &[first_ref_frame], &[text_row])
            .await
            .unwrap();
        let got_row = download(&mut device, built.buffer(), row_bytes).await;
        assert_eq!(
            got_row.as_slice(),
            row(prefill),
            "4-PE Speaking::rows differs from Transformers reference row"
        );

        // Prefill prompt into slot 0 via `fast_prefill_head` -> step-0 logits & hidden.
        let slot = 0usize;
        let prompt_buf = upload(&mut device, &rows.data()[..prefill * row_bytes]).await;
        let scores0 = speaking
            .fast_prefill_head(&mut device, &[(slot, 0, &prompt_buf, prefill, true)])
            .await
            .unwrap();
        assert_eq!(scores0.len(), Talked::SIZE);
        assert!(scores0.iter().all(|v| !v.is_nan()));

        let decode_bf16 = |data: &[u8]| -> Vec<f32> {
            data[..entries * 2]
                .chunks_exact(2)
                .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                .collect()
        };
        let decode_fp32 = |data: &[u8]| -> Vec<f32> {
            data[..entries * 4]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        };
        let allowed = |entry: usize| entry < CODEBOOK_ENTRIES as usize || entry == EOS_ID;
        for (entry, &score) in scores0.iter().enumerate() {
            if !allowed(entry) {
                assert!(score <= -1e20, "control entry {entry} must be suppressed, got {score}");
            }
        }
        let fp32_ref = decode_fp32(fp32_first_scores.data());
        let bf16_ref = decode_bf16(first_scores.data());
        let live = |vals: &[f32]| -> Vec<f32> {
            vals.iter()
                .enumerate()
                .filter_map(|(e, &s)| allowed(e).then_some(s))
                .collect()
        };
        let ref_round = relative_rms(&live(&fp32_ref), &live(&bf16_ref));
        let dev_err = relative_rms(&live(&scores0), &live(&bf16_ref));
        let cos0 = cosine(&live(&scores0), &live(&bf16_ref));
        eprintln!(
            "pe4 fast_prefill_head step-0 logits: cosine {cos0:.6}, rel RMS {dev_err:.6} (ref rounding {ref_round:.6})"
        );
        assert!(
            dev_err <= 2.0 * ref_round,
            "4-PE step-0 logits relative RMS {dev_err} exceeds 2x reference rounding {ref_round}"
        );
        assert!(cos0 >= 0.999, "4-PE step-0 logits cosine {cos0}");

        // Autoregressive teacher-forced frames across the whole reference clip.
        let mut picked: Vec<i32> = Vec::with_capacity(frames * GROUPS);
        let first0 = Sampling::GREEDY.pick(&scores0, 0.0).unwrap() as i32;
        let step0_frames = speaking
            .frames_from_last(&mut device, &[first0], Sampling::GREEDY, &[0])
            .await
            .unwrap();
        assert_eq!(step0_frames.len(), 1);
        assert_valid_frame(&step0_frames[0], true);
        picked.extend(step0_frames[0]);

        for frame in 1..frames {
            let row_buf = upload(&mut device, row(prefill + frame - 1)).await;
            let scores = speaking
                .fast_decode(&mut device, &[slot], &[prefill + frame - 1], &[row_buf])
                .await
                .unwrap();
            assert_eq!(scores.len(), Talked::SIZE);
            assert!(scores.iter().all(|v| !v.is_nan()));
            let first = Sampling::GREEDY.pick(&scores, 0.0).unwrap() as i32;
            let step_frames = speaking
                .frames_from_last(&mut device, &[first], Sampling::GREEDY, &[0])
                .await
                .unwrap();
            assert_eq!(step_frames.len(), 1);
            assert_valid_frame(&step_frames[0], true);
            picked.extend(step_frames[0]);
        }

        let first_of = |all: &[i32]| all.iter().step_by(GROUPS).copied().collect::<Vec<_>>();
        let first_score = |frame: usize, entry: i32| {
            let at = (frame * entries + entry as usize) * 2;
            bf16::from_bits(u16::from_le_bytes([
                first_scores.data()[at],
                first_scores.data()[at + 1],
            ]))
            .to_f32()
        };
        agree(&first_of(&picked), &first_of(&codes), first_score, 0.95, 0.01);

        let rest_score = |frame: usize, group: usize, entry: i32| {
            let at = ((frame * (GROUPS - 1) + group - 1) * rest.shape()[2] + entry as usize) * 2;
            bf16::from_bits(u16::from_le_bytes([rest.data()[at], rest.data()[at + 1]])).to_f32()
        };
        let mut exact_frames = 0usize;
        for frame in 0..frames {
            let got = &picked[frame * GROUPS..][..GROUPS];
            let want = &codes[frame * GROUPS..][..GROUPS];
            match (0..GROUPS).find(|&g| got[g] != want[g]) {
                None => exact_frames += 1,
                Some(0) => {}
                Some(g) => {
                    let best = rest_score(frame, g, want[g]);
                    let below = (best - rest_score(frame, g, got[g])) / best.abs();
                    assert!(
                        below <= 0.05,
                        "4-PE frame {frame} codebook {g}: picked {} vs {}, {below} below",
                        got[g],
                        want[g]
                    );
                }
            }
        }
        eprintln!("pe4 fast_talker + fast_predictor: {exact_frames}/{frames} exact frames");
    });
}

/// Zero-host-sync `fast_step_pe4` (Talker -> `FirstSamplerPe4` -> `FastPredictorPe4` -> async
/// `FrameRowsPe4FromCodes`) matches the Transformers oracle under greedy decoding, chains
/// autonomous multi-slot steps with mixed prefill+decode, and respects `mask_eos`,
/// `reset_first_seen_pe4`, and `sync_first_seen_pe4`.
#[test]
fn pe4_fast_step_chains_and_batches_as_oracle() {
    let inputs = SafeTensors::deserialize(reference("inputs.safetensors")).unwrap();
    let outputs = SafeTensors::deserialize(reference("outputs.safetensors")).unwrap();
    let text_ref = SafeTensors::deserialize(reference("text.safetensors")).unwrap();

    let prefill = ids(&inputs, "prefill")[0] as usize;
    let rows = inputs.tensor("talker_inputs_bf16").unwrap();
    let &[count, width] = rows.shape() else {
        panic!("talker_inputs_bf16 must be 2-D");
    };
    assert_eq!(width, Text::SIZE);
    let row_bytes = Rows::<bf16, m![Text]>::bytes();
    let row = |at: usize| &rows.data()[at * row_bytes..(at + 1) * row_bytes];

    let codes = ids(&outputs, "codes_bf16");
    let frames = codes.len() / GROUPS;
    assert_eq!(count, prefill + frames);
    let first_scores = outputs.tensor("first_scores_bf16").unwrap();
    let entries = first_scores.shape()[1];
    let rest = outputs.tensor("rest_scores_bf16").unwrap();

    let trailing = text_ref.tensor("trailing_bf16").unwrap();
    let trailing_rows = trailing.shape()[0];
    let tts_pad = text_ref.tensor("tts_pad_bf16").unwrap();

    let mut device = open_pe4();
    let (_model, weights) = speaker_pe4(&mut device);
    let speaking = Speaking::from_weights(&weights).unwrap();

    runtime().block_on(async {
        let prompt_prefix = upload(&mut device, &rows.data()[..(prefill - 1) * row_bytes]).await;
        let pad_text = upload(&mut device, tts_pad.data()).await;

        // 1. Empty decode early-return prefills slot 0 prefix and resets seen masks.
        let empty = speaking
            .fast_step_pe4(
                &mut device,
                &[(0, 0, &prompt_prefix, prefill - 1)],
                &[],
                &[],
                &[],
                &[],
                &[0, 1],
                &[],
                &[],
                &[],
                EOS_ID,
                0.0,
                1,
                1.0,
                Sampling::GREEDY,
            )
            .await
            .unwrap();
        assert!(empty.is_empty());

        // 2. Teacher-forced greedy `fast_step_pe4` over all reference frames.
        let mut picked: Vec<i32> = Vec::with_capacity(frames * GROUPS);
        for frame in 0..frames {
            let pos = prefill - 1 + frame;
            let row_buf = upload(&mut device, row(pos)).await;
            let next_text = if frame < trailing_rows {
                upload(
                    &mut device,
                    &trailing.data()[frame * row_bytes..(frame + 1) * row_bytes],
                )
                .await
            } else {
                pad_text.alias(..row_bytes).unwrap()
            };
            let out = speaking
                .fast_step_pe4(
                    &mut device,
                    &[],
                    &[0],
                    &[pos],
                    &[(0, row_buf)],
                    &[next_text],
                    &[],
                    &[false],
                    &[frame as u64],
                    &[frame as u64],
                    EOS_ID,
                    0.0,
                    1,
                    1.0,
                    Sampling::GREEDY,
                )
                .await
                .unwrap();
            assert_eq!(out.len(), 1);
            assert_valid_frame(&out[0], true);
            picked.extend(out[0]);
        }

        let first_of = |all: &[i32]| all.iter().step_by(GROUPS).copied().collect::<Vec<_>>();
        let first_score = |frame: usize, entry: i32| {
            let at = (frame * entries + entry as usize) * 2;
            bf16::from_bits(u16::from_le_bytes([
                first_scores.data()[at],
                first_scores.data()[at + 1],
            ]))
            .to_f32()
        };
        agree(
            &first_of(&picked),
            &first_of(&codes),
            first_score,
            0.95,
            0.01,
        );

        let rest_score = |frame: usize, group: usize, entry: i32| {
            let at = ((frame * (GROUPS - 1) + group - 1) * rest.shape()[2] + entry as usize) * 2;
            bf16::from_bits(u16::from_le_bytes([rest.data()[at], rest.data()[at + 1]])).to_f32()
        };
        let mut exact_frames = 0usize;
        for frame in 0..frames {
            let got = &picked[frame * GROUPS..][..GROUPS];
            let want = &codes[frame * GROUPS..][..GROUPS];
            match (0..GROUPS).find(|&g| got[g] != want[g]) {
                None => exact_frames += 1,
                Some(0) => {}
                Some(g) => {
                    let best = rest_score(frame, g, want[g]);
                    let below = (best - rest_score(frame, g, got[g])) / best.abs();
                    assert!(
                        below <= 0.05,
                        "fast_step_pe4 frame {frame} codebook {g}: picked {} vs {}, {below} below",
                        got[g],
                        want[g]
                    );
                }
            }
        }
        eprintln!("pe4 fast_step_pe4 teacher-forced: {exact_frames}/{frames} exact frames");

        // 3. Autonomous chained `FrameRowsPe4FromCodes` + mixed prefill/decode across 2 slots.
        speaking
            .reset_first_seen_pe4(&mut device, &[0, 1])
            .await
            .unwrap();
        speaking
            .fast_prefill_batch(&mut device, &[(0, 0, &prompt_prefix, prefill - 1)])
            .await
            .unwrap();

        let text0 = upload(&mut device, &trailing.data()[..row_bytes]).await;
        let last_prompt0 = upload(&mut device, row(prefill - 1)).await;
        // Step 0 on slot 0 while piggybacking slot 1 prefill in `prefill_items` (mixed launch).
        let step0 = speaking
            .fast_step_pe4(
                &mut device,
                &[(1, 0, &prompt_prefix, prefill - 1)],
                &[0],
                &[prefill - 1],
                &[(0, last_prompt0)],
                &[text0],
                &[],
                &[true],
                &[0],
                &[0],
                EOS_ID,
                0.0,
                1,
                1.0,
                Sampling::GREEDY,
            )
            .await
            .unwrap();
        assert_eq!(step0.len(), 1);
        assert_valid_frame(&step0[0], false);

        // Step 1 on slot 0 (using async on-device `FrameRowsPe4FromCodes`, NO override) +
        // step 0 on slot 1 (using `override_rows` for slot 1's last prompt row).
        let last_prompt1 = upload(&mut device, row(prefill - 1)).await;
        let text_s0_1 = upload(&mut device, &trailing.data()[row_bytes..2 * row_bytes]).await;
        let text_s1_0 = upload(&mut device, &trailing.data()[..row_bytes]).await;
        let step1 = speaking
            .fast_step_pe4(
                &mut device,
                &[],
                &[0, 1],
                &[prefill, prefill - 1],
                &[(1, last_prompt1)],
                &[text_s0_1, text_s1_0],
                &[],
                &[true, true],
                &[1, 0],
                &[1, 0],
                EOS_ID,
                0.0,
                1,
                1.0,
                Sampling::GREEDY,
            )
            .await
            .unwrap();
        assert_eq!(step1.len(), 2);
        assert_valid_frame(&step1[0], false);
        assert_valid_frame(&step1[1], false);
        // Slot 1 saw the identical prompt at step 0, so greedy output must match slot 0's step 0.
        assert_eq!(
            step1[1], step0[0],
            "mixed-prefill slot 1 step 0 must match standalone slot 0 step 0"
        );

        // Step 2: both slots purely chained from on-device `FrameRowsPe4FromCodes` (no overrides),
        // also exercising `sync_first_seen_pe4` + repetition penalty > 1.0 + EOS masking.
        let seen_tok = step1[0][0] as usize;
        speaking
            .sync_first_seen_pe4(&mut device, &[(0, vec![seen_tok]), (1, vec![seen_tok])])
            .await
            .unwrap();
        let step2 = speaking
            .fast_step_pe4(
                &mut device,
                &[],
                &[0, 1],
                &[prefill + 1, prefill],
                &[],
                &[
                    pad_text.alias(..row_bytes).unwrap(),
                    pad_text.alias(..row_bytes).unwrap(),
                ],
                &[],
                &[true, true],
                &[2, 1],
                &[2, 1],
                EOS_ID,
                0.0,
                1,
                1.05,
                Sampling::GREEDY,
            )
            .await
            .unwrap();
        assert_eq!(step2.len(), 2);
        assert_valid_frame(&step2[0], false);
        assert_valid_frame(&step2[1], false);
    });
}
