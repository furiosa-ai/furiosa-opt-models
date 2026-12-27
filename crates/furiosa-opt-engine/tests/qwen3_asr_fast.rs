//! 8-PE fused Qwen3-ASR device tests through the engine's Rust API: verifies `NativeWhisperMel`
//! (`RustMelExtractor` frontend), `FastAsrEncoder` (compact and zero-copy window-strided direct
//! HBM layouts), `FastAsrDecoderEngine` (direct/staged prefill, wave-sliced decode, fused
//! `FastAsrMixedLaunch` chunked prefill + active decode), slot isolation, and `reset_kv` against
//! the checked-in Transformers reference fixtures on a real 8-PE RNGD device.

use std::io;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use furiosa_opt_engine::Checkpoint;
use furiosa_opt_engine::vision_language::fast_asr_decoder::{
    ASR_AUDIO_BUF_CAP, AUDIO_PAD_TOKEN_ID, FastAsrDecoderEngine, PrefillClip,
};
use furiosa_opt_engine::vision_language::fast_asr_encoder::{
    AudioClipInput, FastAsrEncoder, WINDOW_LIVE_ROWS, WINDOW_STRIDE_ROWS,
};
use furiosa_opt_std::prelude::{Device, Topology, bf16};
use safetensors::{Dtype, SafeTensors};

use common::Published;
use mel::NativeWhisperMel;

mod common;
#[path = "../../furiosa-opt-python/src/model/qwen3_asr/mel.rs"]
mod mel;

const QWEN3_ASR_1_7B: Published = Published::new(
    "Qwen/Qwen3-ASR-1.7B-hf",
    "bcd2b5b7f32b480ab5790554cfa8347f246a14f3",
);

const N_FFT: usize = 400;
const HALF_FFT: usize = N_FFT / 2;
const N_BINS: usize = HALF_FFT + 1;
const HOP_LENGTH: usize = 160;
const N_MELS: usize = 128;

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
        _ => panic!("unknown Qwen3-ASR reference file {name}"),
    }
}

fn open_pe8() -> Device {
    let device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    assert_eq!(device.topology().pes, 8, "expected an 8-PE RNGD device");
    device
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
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

fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&value| bf16::from_bits(u16::from_le_bytes(value)).to_f32())
        .collect()
}

/// Convert embedded `[128, frames]` FP32 `input_features` into row-major `[frames, 128]` BF16.
fn mel_frames_bf16(inputs: &SafeTensors<'_>) -> (Vec<bf16>, usize) {
    let mel = inputs.tensor("input_features").unwrap();
    assert_eq!(mel.dtype(), Dtype::F32);
    let &[bins, frames] = mel.shape() else {
        panic!("input_features must be [128, frames]");
    };
    assert_eq!(bins, N_MELS);
    let src: Vec<f32> = mel
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    let mut out = vec![bf16::from_bits(0); frames * bins];
    for frame in 0..frames {
        for bin in 0..bins {
            out[frame * bins + bin] = bf16::from_f32(src[bin * frames + frame]);
        }
    }
    (out, frames)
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

/// Build a valid PCM16 RIFF/WAVE payload for unit-testing `try_decode_pcm16_wav_16k`.
fn make_pcm16_wav(samples: &[i16], sample_rate: u32, channels: u16) -> Vec<u8> {
    let data_bytes = samples.len() * 2;
    let byte_rate = sample_rate * u32::from(channels) * 2;
    let block_align = channels * 2;
    let riff_size = (36 + data_bytes) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_bytes as u32).to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Independent naive O(N^2) double-precision DFT oracle for Whisper 128-mel extraction.
fn naive_whisper_mel(wav: &[f32], mel_filters_t: &[f32]) -> Vec<f32> {
    let n = wav.len();
    let n_frames = n / HOP_LENGTH;
    let span = (n - 1) as isize;
    let reflect = |mut idx: isize| -> usize {
        while idx < 0 || idx >= n as isize {
            if idx < 0 {
                idx = -idx;
            }
            if idx >= n as isize {
                idx = 2 * span - idx;
            }
        }
        idx as usize
    };
    let mut padded = vec![0.0f64; n + N_FFT];
    for i in 0..HALF_FFT {
        padded[i] = f64::from(wav[reflect((HALF_FFT - i) as isize)]);
    }
    for (i, &v) in wav.iter().enumerate() {
        padded[HALF_FFT + i] = f64::from(v);
    }
    for i in 0..HALF_FFT {
        padded[HALF_FFT + n + i] = f64::from(wav[reflect((n as isize) - 2 - (i as isize))]);
    }

    let hann: Vec<f64> = (0..N_FFT)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f64::consts::PI * (i as f64) / (N_FFT as f64)).cos()))
        .collect();

    let mut log_spec = vec![0.0f64; n_frames * N_MELS];
    let mut max_val = f64::NEG_INFINITY;
    for t in 0..n_frames {
        let frame = &padded[t * HOP_LENGTH..t * HOP_LENGTH + N_FFT];
        let mut mags = [0.0f64; N_BINS];
        for (k, mag) in mags.iter_mut().enumerate() {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (i, (&x, &w)) in frame.iter().zip(&hann).enumerate() {
                let ang = -2.0 * std::f64::consts::PI * ((k * i) as f64) / (N_FFT as f64);
                let xw = x * w;
                re += xw * ang.cos();
                im += xw * ang.sin();
            }
            *mag = re * re + im * im;
        }
        for m in 0..N_MELS {
            let mut acc = 0.0f64;
            for k in 0..N_BINS {
                acc += f64::from(mel_filters_t[m * N_BINS + k]) * mags[k];
            }
            let lv = acc.max(1e-10).log10();
            if lv > max_val {
                max_val = lv;
            }
            log_spec[t * N_MELS + m] = lv;
        }
    }
    let floor = max_val - 8.0;
    log_spec
        .into_iter()
        .map(|lv| ((lv.max(floor) + 4.0) * 0.25) as f32)
        .collect()
}

/// `NativeWhisperMel` (backing `RustMelExtractor`) matches an independent double-precision DFT
/// oracle, produces bit-exact transposed `[128, T]` u16 outputs, decodes 16 kHz mono/stereo
/// PCM16 WAV payloads, and rejects malformed inputs cleanly.
#[test]
fn rust_mel_extractor_matches_dft_oracle_and_decodes_wav() {
    // Reject wrong mel filter length.
    assert!(NativeWhisperMel::new(&vec![0.0f32; 128]).is_err());

    // Sparse triangular 128-mel filterbank covering all 201 FFT bins.
    let mut filters = vec![0.0f32; N_MELS * N_BINS];
    for m in 0..N_MELS {
        let center = (m * (N_BINS - 1)) / (N_MELS - 1);
        filters[m * N_BINS + center] = 0.7;
        if center > 0 {
            filters[m * N_BINS + center - 1] = 0.25;
        }
        if center + 1 < N_BINS {
            filters[m * N_BINS + center + 1] = 0.25;
        }
    }
    let extractor = NativeWhisperMel::new(&filters).unwrap();

    // Multi-tone + frequency sweep (1,600 samples = 10 Whisper frames).
    let n_samples = 1600usize;
    let wav: Vec<f32> = (0..n_samples)
        .map(|i| {
            let t = (i as f32) / 16000.0;
            0.35 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                + 0.20 * (2.0 * std::f32::consts::PI * (1200.0 + 3000.0 * t) * t).cos()
                + 0.10 * (2.0 * std::f32::consts::PI * 3700.0 * t).sin()
        })
        .collect();

    let got_buf = extractor.extract_f32(&wav);
    assert_eq!(got_buf.feat_len, 10);
    assert_eq!(got_buf.data.len(), 10 * N_MELS);
    let got_f32: Vec<f32> = got_buf.data.iter().map(|v| v.to_f32()).collect();
    let want_f32 = naive_whisper_mel(&wav, &filters);
    let cos = cosine(&got_f32, &want_f32);
    let rms = relative_rms(&got_f32, &want_f32);
    let max_abs = got_f32
        .iter()
        .zip(&want_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "NativeWhisperMel vs DFT oracle: cosine={cos:.6}, rel_rms={rms:.6}, max_abs={max_abs:.6}"
    );
    assert!(cos >= 0.99999, "mel cosine {cos} < 0.99999");
    assert!(rms <= 0.005, "mel relative RMS {rms} > 0.005");
    assert!(max_abs <= 0.01, "mel max abs error {max_abs} > 0.01");

    // `extract_f32_ct_u16` must be 100% bit-exact with `extract_f32` transposed.
    let (ct_u16, ct_len) = extractor.extract_f32_ct_u16(&wav);
    assert_eq!(ct_len, got_buf.feat_len);
    assert_eq!(ct_u16.len(), N_MELS * ct_len);
    for t in 0..ct_len {
        for m in 0..N_MELS {
            assert_eq!(
                ct_u16[m * ct_len + t],
                got_buf.data[t * N_MELS + m].to_bits(),
                "transpose bit mismatch at (m={m}, t={t})"
            );
        }
    }

    // Sub-hop audio returns empty frames cleanly.
    let short = extractor.extract_f32(&[0.0f32; 80]);
    assert_eq!(short.feat_len, 0);
    assert!(short.data.is_empty());
    let (short_ct, short_ct_len) = extractor.extract_f32_ct_u16(&[0.0f32; 80]);
    assert_eq!(short_ct_len, 0);
    assert!(short_ct.is_empty());

    // PCM16 mono + stereo 16 kHz WAV parsing and rejection of non-16k / invalid headers.
    let pcm_mono: Vec<i16> = wav.iter().map(|&v| (v * 32767.0).round() as i16).collect();
    let mono_wav = make_pcm16_wav(&pcm_mono, 16000, 1);
    let (decoded_mono, dur_mono) = NativeWhisperMel::try_decode_pcm16_wav_16k(&mono_wav).unwrap();
    assert_eq!(decoded_mono.len(), pcm_mono.len());
    assert!((dur_mono - 0.1).abs() < 1e-6);

    let mut pcm_stereo = Vec::with_capacity(pcm_mono.len() * 2);
    for &s in &pcm_mono {
        pcm_stereo.push(s);
        pcm_stereo.push(s);
    }
    let stereo_wav = make_pcm16_wav(&pcm_stereo, 16000, 2);
    let (decoded_stereo, dur_stereo) =
        NativeWhisperMel::try_decode_pcm16_wav_16k(&stereo_wav).unwrap();
    assert_eq!(decoded_stereo, decoded_mono);
    assert!((dur_stereo - dur_mono).abs() < 1e-6);

    let bad_rate = make_pcm16_wav(&pcm_mono, 44100, 1);
    assert!(NativeWhisperMel::try_decode_pcm16_wav_16k(&bad_rate).is_none());
    assert!(NativeWhisperMel::try_decode_pcm16_wav_16k(b"not a wav").is_none());
}

/// `FastAsrEncoder` reproduces Transformers' audio rows within cosine >= 0.998 in both compact
/// (`encode_batch`) and zero-copy window-strided (`encode_batch_direct`, 1-window and 2-window
/// batches) layouts, and refuses malformed clip buffers.
#[test]
fn fast_asr_encoder_matches_transformers_and_direct_layout() {
    let inputs = SafeTensors::deserialize(reference("inputs.safetensors")).unwrap();
    let outputs = SafeTensors::deserialize(reference("outputs.safetensors")).unwrap();
    let (mel_bf16, feat_len) = mel_frames_bf16(&inputs);
    let want_view = outputs.tensor("audio_rows").unwrap();
    let (count, width) = (want_view.shape()[0], want_view.shape()[1]);
    let want = bf16_bytes_to_f32(want_view.data());

    let directory = snapshot(QWEN3_ASR_1_7B.hub(), &["*.json", "*.safetensors"]);
    let checkpoint = Checkpoint::new(directory, None).unwrap();
    let mut device = open_pe8();
    let encoder = FastAsrEncoder::load(&checkpoint, &mut device).unwrap();

    runtime().block_on(async {
        let clip = AudioClipInput {
            mel_frames_bf16: &mel_bf16,
            feat_len,
        };

        // 1. Compact `encode_batch` parity against Transformers reference audio rows.
        let compact = encoder
            .encode_batch(&mut device, std::slice::from_ref(&clip))
            .await
            .unwrap();
        assert!(!compact.window_strided);
        assert_eq!(compact.clip_offsets, vec![0]);
        assert_eq!(compact.clip_rows, vec![count]);
        assert_eq!(compact.total_rows, count);

        let compact_bf16 = FastAsrEncoder::download_embeddings(&mut device, &compact)
            .await
            .unwrap();
        let compact_f32: Vec<f32> = compact_bf16.iter().map(|v| v.to_f32()).collect();
        let row_cosines: Vec<f64> = (0..count)
            .map(|r| {
                cosine(
                    &compact_f32[r * width..(r + 1) * width],
                    &want[r * width..(r + 1) * width],
                )
            })
            .collect();
        let min_cos = row_cosines.iter().copied().fold(1.0, f64::min);
        let rel_rms = relative_rms(&compact_f32, &want);
        eprintln!("FastAsrEncoder compact vs Transformers: min_row_cosine={min_cos:.6}, rel_rms={rel_rms:.6}");
        assert!(min_cos >= 0.998, "min row cosine {min_cos} < 0.998");
        assert!(rel_rms <= 0.06, "encoder relative RMS {rel_rms} > 0.06");

        // 2. Zero-copy `encode_batch_direct` with 2 clips (2-window `Front16` strided layout).
        let direct = encoder
            .encode_batch_direct(&mut device, &[clip, AudioClipInput { mel_frames_bf16: &mel_bf16, feat_len }], ASR_AUDIO_BUF_CAP)
            .await
            .unwrap();
        assert!(direct.window_strided);
        assert_eq!(direct.clip_offsets, vec![0, WINDOW_STRIDE_ROWS]);
        assert_eq!(direct.clip_rows, vec![count, count]);

        let direct_bf16 = FastAsrEncoder::download_embeddings(&mut device, &direct)
            .await
            .unwrap();
        for (ci, &base) in direct.clip_offsets.iter().enumerate() {
            let mut extracted = Vec::with_capacity(count * width);
            for k in 0..count {
                let row = base + (k / WINDOW_LIVE_ROWS) * WINDOW_STRIDE_ROWS + (k % WINDOW_LIVE_ROWS);
                extracted.extend_from_slice(&direct_bf16[row * width..(row + 1) * width]);
            }
            let extracted_f32: Vec<f32> = extracted.iter().map(|v| v.to_f32()).collect();
            let direct_cos = cosine(&extracted_f32, &compact_f32);
            eprintln!("FastAsrEncoder direct clip {ci} vs compact: cosine={direct_cos:.6}");
            assert!(
                direct_cos >= 0.99999,
                "direct clip {ci} drifted from compact output (cosine {direct_cos})"
            );
        }

        // 3. Invalid mel slice length is refused cleanly.
        let bad_clip = AudioClipInput {
            mel_frames_bf16: &mel_bf16[..10],
            feat_len: 10,
        };
        let err = encoder
            .encode_batch(&mut device, &[bad_clip])
            .await
            .err()
            .expect("truncated mel buffer must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    });
}

/// `FastAsrEncoder` + `FastAsrDecoderEngine` transcribe the pinned reference clip identically to
/// Transformers (`continuation`) via both zero-copy direct-strided prefill and staged prefill.
#[test]
fn fast_asr_decoder_prefill_and_decode_match_transformers() {
    let inputs = SafeTensors::deserialize(reference("inputs.safetensors")).unwrap();
    let outputs = SafeTensors::deserialize(reference("outputs.safetensors")).unwrap();
    let prompt = ids(&inputs, "prompt");
    let continuation = ids(&outputs, "continuation");
    let (mel_bf16, feat_len) = mel_frames_bf16(&inputs);

    let directory = snapshot(QWEN3_ASR_1_7B.hub(), &["*.json", "*.safetensors"]);
    let checkpoint = Checkpoint::new(directory.clone(), None).unwrap();
    let mut device = open_pe8();
    let encoder = FastAsrEncoder::load(&checkpoint, &mut device).unwrap();

    runtime().block_on(async {
        let decoder = FastAsrDecoderEngine::load(&mut device, &directory)
            .await
            .unwrap();
        let clip_in = AudioClipInput {
            mel_frames_bf16: &mel_bf16,
            feat_len,
        };

        // Direct zero-copy strided prefill + full greedy decode on slot 0.
        let encoded_direct = encoder
            .encode_batch_direct(
                &mut device,
                std::slice::from_ref(&clip_in),
                ASR_AUDIO_BUF_CAP,
            )
            .await
            .unwrap();
        let stride = encoded_direct
            .window_strided
            .then_some((WINDOW_LIVE_ROWS, WINDOW_STRIDE_ROWS));
        let r_launch = FastAsrDecoderEngine::pick_prefill_rows(prompt.len()).unwrap();
        let pf_clip = PrefillClip::new(0, 0, &prompt, None, true);
        let step0 = decoder
            .prefill_packed_direct_strided_with_rows(
                &mut device,
                &[pf_clip],
                Some((
                    &encoded_direct.embeddings,
                    &[(
                        encoded_direct.clip_offsets[0],
                        0,
                        encoded_direct.clip_rows[0],
                    )],
                    stride,
                )),
                r_launch,
            )
            .await
            .unwrap();
        assert_eq!(step0.len(), 1);
        let mut transcript = vec![step0[0]];
        let mut next_tok = step0[0];
        for step in 0..continuation.len() - 1 {
            let pos = prompt.len() + step;
            let out = decoder
                .decode_step(&mut device, &[0], &[pos], &[next_tok])
                .await
                .unwrap();
            next_tok = out[0];
            transcript.push(next_tok);
        }
        assert_eq!(
            transcript, continuation,
            "direct prefill + decode transcript mismatch"
        );

        // Staged `encode_batch` + `prefill_packed` on slot 3 reproduces the exact same transcript.
        let encoded_compact = encoder
            .encode_batch(&mut device, std::slice::from_ref(&clip_in))
            .await
            .unwrap();
        let staged_clip = PrefillClip::new(
            3,
            0,
            &prompt,
            Some((&encoded_compact.embeddings, encoded_compact.clip_rows[0])),
            true,
        );
        let staged_step0 = decoder
            .prefill_packed(&mut device, &[staged_clip])
            .await
            .unwrap();
        assert_eq!(staged_step0, vec![continuation[0]]);
        let mut staged_transcript = vec![staged_step0[0]];
        let mut tok = staged_step0[0];
        for step in 0..continuation.len() - 1 {
            let out = decoder
                .decode_step(&mut device, &[3], &[prompt.len() + step], &[tok])
                .await
                .unwrap();
            tok = out[0];
            staged_transcript.push(tok);
        }
        assert_eq!(
            staged_transcript, continuation,
            "staged prefill + decode transcript mismatch"
        );
    });
}

/// Fused single-launch `FastAsrMixedLaunch` (`mixed_step_direct_strided_with_rows`) running
/// 64-row-aligned chunked prefill on slot 9 concurrently with active decode on slot 0 reproduces
/// Transformers' greedy transcript identically on both slots, including multi-wave (`active_waves=2`)
/// batched decode afterwards.
#[test]
fn fast_asr_mixed_chunked_prefill_and_decode_match_transformers() {
    let inputs = SafeTensors::deserialize(reference("inputs.safetensors")).unwrap();
    let outputs = SafeTensors::deserialize(reference("outputs.safetensors")).unwrap();
    let prompt = ids(&inputs, "prompt");
    let continuation = ids(&outputs, "continuation");
    let (mel_bf16, feat_len) = mel_frames_bf16(&inputs);
    assert!(
        prompt.len() > 64,
        "reference prompt must span > 1 64-row chunk to exercise chunked mixed prefill"
    );

    let directory = snapshot(QWEN3_ASR_1_7B.hub(), &["*.json", "*.safetensors"]);
    let checkpoint = Checkpoint::new(directory.clone(), None).unwrap();
    let mut device = open_pe8();
    let encoder = FastAsrEncoder::load(&checkpoint, &mut device).unwrap();

    runtime().block_on(async {
        let decoder = FastAsrDecoderEngine::load(&mut device, &directory)
            .await
            .unwrap();
        let clip_in = AudioClipInput {
            mel_frames_bf16: &mel_bf16,
            feat_len,
        };
        let encoded = encoder
            .encode_batch_direct(
                &mut device,
                &[
                    clip_in,
                    AudioClipInput {
                        mel_frames_bf16: &mel_bf16,
                        feat_len,
                    },
                ],
                ASR_AUDIO_BUF_CAP,
            )
            .await
            .unwrap();
        let stride = encoded
            .window_strided
            .then_some((WINDOW_LIVE_ROWS, WINDOW_STRIDE_ROWS));

        // 1. Prefill slot 0 completely to start its decode stream.
        let r0 = FastAsrDecoderEngine::pick_prefill_rows(prompt.len()).unwrap();
        let s0_step0 = decoder
            .prefill_packed_direct_strided_with_rows(
                &mut device,
                &[PrefillClip::new(0, 0, &prompt, None, true)],
                Some((
                    &encoded.embeddings,
                    &[(encoded.clip_offsets[0], 0, encoded.clip_rows[0])],
                    stride,
                )),
                r0,
            )
            .await
            .unwrap();
        let mut s0_tokens = vec![s0_step0[0]];
        let mut s9_tokens = Vec::new();

        // 2. Chunked 64-row-aligned prefill of slot 9 fused with active decode of slot 0.
        let mut s9_pos = 0usize;
        let mut s9_audio_consumed = 0usize;
        while s9_pos < prompt.len() {
            let chunk_end = (s9_pos + 64).min(prompt.len());
            let chunk_tokens = &prompt[s9_pos..chunk_end];
            let chunk_audio = chunk_tokens
                .iter()
                .filter(|&&t| t == AUDIO_PAD_TOKEN_ID)
                .count();
            let is_last = chunk_end == prompt.len();
            let pf_clip = PrefillClip::new(9, s9_pos, chunk_tokens, None, is_last);
            let audio_range = if chunk_audio > 0 {
                (encoded.clip_offsets[1], s9_audio_consumed, chunk_audio)
            } else {
                (0, 0, 0)
            };
            let s0_dec_pos = prompt.len() + s0_tokens.len() - 1;
            let s0_dec_tok = *s0_tokens.last().unwrap();
            let r_mix =
                FastAsrDecoderEngine::pick_mixed_rows(chunk_tokens.len().next_multiple_of(64))
                    .unwrap();

            let (dec_out, pf_out) = decoder
                .mixed_step_direct_strided_with_rows(
                    &mut device,
                    &[pf_clip],
                    Some((&encoded.embeddings, &[audio_range], stride)),
                    &[0],
                    &[s0_dec_pos],
                    &[s0_dec_tok],
                    r_mix,
                )
                .await
                .unwrap();
            assert_eq!(dec_out.len(), 1);
            s0_tokens.push(dec_out[0]);
            if is_last {
                assert_eq!(pf_out.len(), 1);
                s9_tokens.push(pf_out[0]);
            } else {
                assert!(pf_out.is_empty());
            }
            s9_audio_consumed += chunk_audio;
            s9_pos = chunk_end;
        }
        assert_eq!(s9_audio_consumed, encoded.clip_rows[1]);
        assert_eq!(s9_tokens[0], continuation[0]);

        // 3. Finish decoding both slot 0 and slot 9 together (slot 9 forces 2-wave decode).
        while s0_tokens.len() < continuation.len() || s9_tokens.len() < continuation.len() {
            let mut slots = Vec::new();
            let mut positions = Vec::new();
            let mut toks = Vec::new();
            if s0_tokens.len() < continuation.len() {
                slots.push(0);
                positions.push(prompt.len() + s0_tokens.len() - 1);
                toks.push(*s0_tokens.last().unwrap());
            }
            if s9_tokens.len() < continuation.len() {
                slots.push(9);
                positions.push(prompt.len() + s9_tokens.len() - 1);
                toks.push(*s9_tokens.last().unwrap());
            }
            let out = decoder
                .decode_step(&mut device, &slots, &positions, &toks)
                .await
                .unwrap();
            for (&s, &t) in slots.iter().zip(&out) {
                if s == 0 {
                    s0_tokens.push(t);
                } else {
                    s9_tokens.push(t);
                }
            }
        }
        assert_eq!(
            s0_tokens, continuation,
            "slot 0 mixed-step transcript mismatch"
        );
        assert_eq!(
            s9_tokens, continuation,
            "slot 9 chunked-mixed transcript mismatch"
        );
    });
}

/// Packed multi-slot execution, slot reuse without cross-slot KV bleed, `reset_kv`, and fallible
/// input validation (out-of-range slots, duplicate slots, unaligned mixed prefill, slot overlap).
#[test]
fn fast_asr_slot_isolation_reset_and_validation() {
    let inputs = SafeTensors::deserialize(reference("inputs.safetensors")).unwrap();
    let outputs = SafeTensors::deserialize(reference("outputs.safetensors")).unwrap();
    let prompt = ids(&inputs, "prompt");
    let continuation = ids(&outputs, "continuation");
    let (mel_bf16, feat_len) = mel_frames_bf16(&inputs);

    // Distinct silent clip (short 100-frame mel -> 13 audio rows) for slot isolation contrast.
    let silent_frames = 100usize;
    let silent_mel = vec![bf16::from_f32(-1.0); silent_frames * N_MELS];
    let first_audio = prompt
        .iter()
        .position(|&t| t == AUDIO_PAD_TOKEN_ID)
        .unwrap();
    let audio_count = prompt.iter().filter(|&&t| t == AUDIO_PAD_TOKEN_ID).count();
    let mut silent_prompt = Vec::new();
    silent_prompt.extend_from_slice(&prompt[..first_audio]);
    silent_prompt.resize(silent_prompt.len() + 13, AUDIO_PAD_TOKEN_ID);
    silent_prompt.extend_from_slice(&prompt[first_audio + audio_count..]);

    let directory = snapshot(QWEN3_ASR_1_7B.hub(), &["*.json", "*.safetensors"]);
    let checkpoint = Checkpoint::new(directory.clone(), None).unwrap();
    let mut device = open_pe8();
    let encoder = FastAsrEncoder::load(&checkpoint, &mut device).unwrap();

    runtime().block_on(async {
        let decoder = FastAsrDecoderEngine::load(&mut device, &directory)
            .await
            .unwrap();

        let encoded = encoder
            .encode_batch_direct(
                &mut device,
                &[
                    AudioClipInput {
                        mel_frames_bf16: &mel_bf16,
                        feat_len,
                    },
                    AudioClipInput {
                        mel_frames_bf16: &silent_mel,
                        feat_len: silent_frames,
                    },
                ],
                ASR_AUDIO_BUF_CAP,
            )
            .await
            .unwrap();
        assert_eq!(encoded.clip_rows[1], 13);
        let stride = encoded
            .window_strided
            .then_some((WINDOW_LIVE_ROWS, WINDOW_STRIDE_ROWS));

        // 1. Pack speech clip (slot 2) and silent clip (slot 5) in one prefill launch.
        let aligned_rows =
            prompt.len().next_multiple_of(64) + silent_prompt.len().next_multiple_of(64);
        let r_pack = FastAsrDecoderEngine::pick_prefill_rows(aligned_rows).unwrap();
        let step0 = decoder
            .prefill_packed_direct_strided_with_rows(
                &mut device,
                &[
                    PrefillClip::new(2, 0, &prompt, None, true),
                    PrefillClip::new(5, 0, &silent_prompt, None, true),
                ],
                Some((
                    &encoded.embeddings,
                    &[
                        (encoded.clip_offsets[0], 0, encoded.clip_rows[0]),
                        (encoded.clip_offsets[1], 0, encoded.clip_rows[1]),
                    ],
                    stride,
                )),
                r_pack,
            )
            .await
            .unwrap();
        assert_eq!(step0.len(), 2);
        assert_eq!(step0[0], continuation[0]);

        // Decode both slots together for 4 steps: slot 2 stays bit-exact with Transformers.
        let mut s2_tok = step0[0];
        let mut s5_tok = step0[1];
        for step in 0..4 {
            let out = decoder
                .decode_step(
                    &mut device,
                    &[2, 5],
                    &[prompt.len() + step, silent_prompt.len() + step],
                    &[s2_tok, s5_tok],
                )
                .await
                .unwrap();
            s2_tok = out[0];
            s5_tok = out[1];
            assert_eq!(
                s2_tok,
                continuation[step + 1],
                "slot 2 diverged at decode step {step} alongside slot 5"
            );
        }

        // 2. Reuse slot 5 for the speech clip (simulating free_slots + re-admission) in a fused
        // mixed step while slot 2 continues decoding: slot 2's KV stays intact and slot 5 cleanly
        // starts generating `continuation[0..]`.
        let r_reuse =
            FastAsrDecoderEngine::pick_mixed_rows(prompt.len().next_multiple_of(64)).unwrap();
        let (dec_reuse, pf_reuse) = decoder
            .mixed_step_direct_strided_with_rows(
                &mut device,
                &[PrefillClip::new(5, 0, &prompt, None, true)],
                Some((
                    &encoded.embeddings,
                    &[(encoded.clip_offsets[0], 0, encoded.clip_rows[0])],
                    stride,
                )),
                &[2],
                &[prompt.len() + 4],
                &[s2_tok],
                r_reuse,
            )
            .await
            .unwrap();
        assert_eq!(dec_reuse, vec![continuation[5]]);
        assert_eq!(pf_reuse, vec![continuation[0]]);

        let out_after = decoder
            .decode_step(
                &mut device,
                &[2, 5],
                &[prompt.len() + 5, prompt.len()],
                &[dec_reuse[0], pf_reuse[0]],
            )
            .await
            .unwrap();
        assert_eq!(out_after, vec![continuation[6], continuation[1]]);

        // 3. `reset_kv` clears KV state cleanly and allows fresh transcription on slot 0.
        decoder.reset_kv(&mut device).await.unwrap();
        let r0 = FastAsrDecoderEngine::pick_prefill_rows(prompt.len()).unwrap();
        let after_reset = decoder
            .prefill_packed_direct_strided_with_rows(
                &mut device,
                &[PrefillClip::new(0, 0, &prompt, None, true)],
                Some((
                    &encoded.embeddings,
                    &[(encoded.clip_offsets[0], 0, encoded.clip_rows[0])],
                    stride,
                )),
                r0,
            )
            .await
            .unwrap();
        assert_eq!(after_reset, vec![continuation[0]]);
        let after_reset_step1 = decoder
            .decode_step(&mut device, &[0], &[prompt.len()], &[after_reset[0]])
            .await
            .unwrap();
        assert_eq!(after_reset_step1, vec![continuation[1]]);

        // 4. Error hygiene: invalid slot / duplicate slot / unaligned mixed prefill / overlap.
        assert_eq!(
            decoder
                .decode_step(&mut device, &[64], &[0], &[1])
                .await
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            decoder
                .decode_step(&mut device, &[1, 1], &[0, 0], &[1, 2])
                .await
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            decoder
                .mixed_step_direct_strided_with_rows(
                    &mut device,
                    &[PrefillClip::new(0, 1, &prompt[..16], None, false)],
                    None,
                    &[1],
                    &[10],
                    &[1],
                    128,
                )
                .await
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            decoder
                .mixed_step_direct_strided_with_rows(
                    &mut device,
                    &[PrefillClip::new(1, 0, &prompt[..16], None, false)],
                    None,
                    &[1],
                    &[10],
                    &[1],
                    128,
                )
                .await
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
    });
}
