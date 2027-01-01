//! Opt-in MiniMax H3 video-service integration; requires licensed local weights and four chips.

use std::{
    env,
    ffi::OsStr,
    io::Cursor,
    path::{Path, PathBuf},
};

use furiosa_opt_engine::{EngineConfig, ServiceRequest, VideoGenerationInput};
use tokio_util::sync::CancellationToken;

mod common;

const REVISION: &str = "42ed227ee7df40d41602854ae760620d6eb651fe";
const HF_REPOSITORY: &str = "models--MiniMaxAI--MiniMax-H3";

fn checkpoint_path() -> PathBuf {
    let checkpoint = env::var("FURIOSA_H3_CHECKPOINT")
        .expect("set FURIOSA_H3_CHECKPOINT to the pinned local FL2VA checkpoint");
    let path = PathBuf::from(checkpoint);
    assert!(path.is_dir(), "the H3 checkpoint must exist");
    validate_pinned_snapshot(&path).expect("the H3 checkpoint must be under its pinned snapshot");
    path
}

fn validate_pinned_snapshot(path: &Path) -> Result<(), String> {
    let revision = path
        .ancestors()
        .find(|snapshot| {
            snapshot.parent().and_then(Path::file_name) == Some(OsStr::new("snapshots"))
                && snapshot
                    .parent()
                    .and_then(Path::parent)
                    .and_then(Path::file_name)
                    == Some(OsStr::new(HF_REPOSITORY))
        })
        .and_then(Path::file_name)
        .and_then(OsStr::to_str)
        .ok_or_else(|| {
            "checkpoint path must be under a Hugging Face snapshots directory".to_owned()
        })?;
    if revision != REVISION {
        return Err(format!(
            "cached H3 snapshot revision {revision} does not match pinned revision {REVISION}"
        ));
    }
    Ok(())
}

#[test]
fn checkpoint_guard_requires_the_pinned_hf_snapshot_ancestor() {
    assert!(validate_pinned_snapshot(Path::new(
        "/cache/models--MiniMaxAI--MiniMax-H3/snapshots/42ed227ee7df40d41602854ae760620d6eb651fe/transformer"
    ))
    .is_ok());
    assert!(validate_pinned_snapshot(Path::new("/weights/minimax-h3")).is_err());
    assert!(
        validate_pinned_snapshot(Path::new(
            "/cache/models--MiniMaxAI--MiniMax-H3/snapshots/other-revision/transformer"
        ))
        .is_err()
    );
    assert!(validate_pinned_snapshot(Path::new(
        "/cache/models--other--model/snapshots/42ed227ee7df40d41602854ae760620d6eb651fe/transformer"
    ))
    .is_err());
}

fn config(checkpoint: &Path) -> EngineConfig {
    let checkpoint = checkpoint.to_string_lossy().into_owned();
    serde_json::from_value(serde_json::json!({
        "models": [{
            "alias": "h3",
            "checkpoint": checkpoint,
            "execution": "pipeline",
            "data_parallel": 1,
            "tensor_parallel": 1,
            "pipeline_parallel": 1
        }]
    }))
    .expect("the pinned H3 service profile is valid")
}

/// The opt-serve H3 worker returns one fixed-profile MP4 with video and audio tracks.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires FURIOSA_H3_CHECKPOINT and four available NPU chips"]
async fn minimax_h3_serves_fixed_mp4_video_audio() {
    let checkpoint = checkpoint_path();
    let engine = common::device::build(config(&checkpoint))
        .await
        .expect("the pinned H3 video pipeline loads");

    let checkpoint = checkpoint.to_string_lossy().into_owned();
    let processor = common::text::processor(&checkpoint, None).await;
    let prompt_tokens = common::text::tokenize(
        &processor,
        "A red bird flies above a green garden at sunrise",
        2048,
    );
    let input = VideoGenerationInput::new(prompt_tokens, Some(424_242))
        .expect("the fixed-profile H3 prompt is valid");
    let request = ServiceRequest::new("h3", input).expect("the H3 alias is valid");
    let cancel = CancellationToken::new();
    let response = engine
        .generate_video(request, cancel.clone())
        .await
        .expect("the H3 request produces codec-independent latents");

    let (_, latents) = response.into_parts();
    let mp4 =
        furiosa_opt_serve::codec::encode_h3_video(latents.video, latents.audio, &cancel, None)
            .expect("the server codec packages the H3 latents as MP4");
    let mp4 = mp4.as_slice();
    assert!(mp4.len() > 8, "the H3 MP4 artifact is nonempty");
    assert_eq!(&mp4[4..8], b"ftyp", "the artifact has an MP4 file-type box");
    let container = mp4::Mp4Reader::read_header(Cursor::new(mp4.as_slice()), mp4.len() as u64)
        .expect("the H3 artifact parses as MP4");
    let video = container
        .tracks()
        .values()
        .find(|track| track.track_type().expect("track has a media type") == mp4::TrackType::Video)
        .expect("the H3 artifact has a video track");
    assert_eq!((video.width(), video.height()), (1344, 768));
    assert_eq!(video.sample_count(), 124);
    assert!((video.frame_rate() - 24.0).abs() < 0.1);
    let audio = container
        .tracks()
        .values()
        .find(|track| track.track_type().expect("track has a media type") == mp4::TrackType::Audio)
        .expect("the H3 artifact has an audio track");
    assert!(audio.duration().as_secs_f32() >= 5.0);
    assert!(audio.duration().as_secs_f32() <= 5.3);

    engine
        .shutdown()
        .await
        .expect("the H3 pipeline worker drains cleanly");
}
