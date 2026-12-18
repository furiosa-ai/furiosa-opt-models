//! Opt-in MiniMax H3 video-service integration; requires licensed local weights and four chips.

use std::{
    env,
    ffi::OsStr,
    io::Cursor,
    path::{Path, PathBuf},
};

use furiosa_opt_serve::{ServeConfig, ServiceRequest, VideoGenerationInput};
use tokio_util::sync::CancellationToken;

#[path = "common/device.rs"]
mod device;

const REVISION: &str = "42ed227ee7df40d41602854ae760620d6eb651fe";

fn selected_chips() -> Vec<usize> {
    let value = env::var("FURIOSA_VISIBLE_CHIPS")
        .expect("set FURIOSA_VISIBLE_CHIPS to four selected NPU chip IDs");
    let chips = value
        .split(',')
        .map(|chip| chip.parse().expect("chip IDs are unsigned integers"))
        .collect::<Vec<_>>();
    assert_eq!(chips.len(), 4, "H3 requires exactly four selected chips");
    assert_eq!(
        chips.iter().collect::<std::collections::HashSet<_>>().len(),
        4,
        "H3 chip IDs must be distinct"
    );
    chips
}

fn checkpoint_path() -> PathBuf {
    let checkpoint = env::var("FURIOSA_H3_CHECKPOINT")
        .expect("set FURIOSA_H3_CHECKPOINT to the pinned local FL2VA checkpoint");
    let path = PathBuf::from(checkpoint);
    assert!(path.is_dir(), "the H3 checkpoint must exist");
    for snapshot in path.ancestors() {
        if snapshot.parent().and_then(Path::file_name) == Some(OsStr::new("snapshots")) {
            assert_eq!(
                snapshot.file_name().and_then(OsStr::to_str),
                Some(REVISION),
                "the cached H3 snapshot must match the pinned revision"
            );
            break;
        }
    }
    path
}

fn config() -> ServeConfig {
    let checkpoint = checkpoint_path().to_string_lossy().into_owned();
    serde_json::from_value(serde_json::json!({
        "bind": "127.0.0.1:0",
        "models": [{
            "alias": "h3",
            "checkpoint": checkpoint,
            "execution": "pipeline",
            "data_parallel": 1,
            "tensor_parallel": 1,
            "pipeline_parallel": 1,
            "chips": selected_chips()
        }]
    }))
    .expect("the pinned H3 service profile is valid")
}

/// The opt-serve H3 worker returns one fixed-profile MP4 with video and audio tracks.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires FURIOSA_H3_CHECKPOINT and four selected NPU chips"]
async fn minimax_h3_serves_fixed_mp4_video_audio() {
    let engine = device::build(config())
        .await
        .expect("the pinned H3 video pipeline loads");

    let input = VideoGenerationInput::new(
        "A red bird flies above a green garden at sunrise".into(),
        Some(424_242),
    )
    .expect("the fixed-profile H3 prompt is valid");
    let request = ServiceRequest::new("h3", input).expect("the H3 alias is valid");
    let response = engine
        .generate_video(request, CancellationToken::new())
        .await
        .expect("the H3 request produces an MP4 artifact");

    let mp4 = &response.output().mp4;
    assert!(mp4.len() > 8, "the H3 MP4 artifact is nonempty");
    assert_eq!(&mp4[4..8], b"ftyp", "the artifact has an MP4 file-type box");
    let container = mp4::Mp4Reader::read_header(Cursor::new(mp4.as_slice()), mp4.len() as u64)
        .expect("the H3 artifact parses as MP4");
    assert!(container.tracks().values().any(|track| {
        track.track_type().expect("video track has a media type") == mp4::TrackType::Video
    }));
    assert!(container.tracks().values().any(|track| {
        track.track_type().expect("audio track has a media type") == mp4::TrackType::Audio
    }));

    engine
        .shutdown()
        .await
        .expect("the H3 pipeline worker drains cleanly");
}
