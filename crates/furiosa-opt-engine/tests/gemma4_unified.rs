//! Gemma4 Unified's pinned encoder keeps image, video-frame and audio rows in caller order.

mod common;

use furiosa_opt_engine::LoadOptions;
use furiosa_opt_engine::decoder::HbmTensor;
use furiosa_opt_engine::vision_language::{Audio, Image};
use furiosa_opt_models::load::Checkpoint;
use furiosa_opt_std::prelude::{Device, HbmBuffer, HostBufferSlice, Topology, bf16};

const REPOSITORY: &str = "unsloth/gemma-4-12b-it-NVFP4";
const REVISION: &str = "b1f649734b34aa5575b03d186abd1b9be3d0d5c4";
const PATCH_WIDTH: usize = 6912;
const AUDIO_FRAME_WIDTH: usize = 640;
const TEXT_WIDTH: usize = 3840;

fn device() -> Device {
    furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 })
}

fn patch_values(seed: usize, rows: usize) -> Vec<f32> {
    (0..rows * PATCH_WIDTH)
        .map(|index| ((seed + index * 17) % 251) as f32 / 251.0 - 0.5)
        .collect()
}

fn audio_values(seed: usize, frames: usize) -> Vec<f32> {
    (0..frames * AUDIO_FRAME_WIDTH)
        .map(|index| ((seed + index * 13) % 239) as f32 / 239.0 - 0.5)
        .collect()
}

async fn upload(device: &mut Device, values: &[f32]) -> HbmBuffer {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|x| bf16::from_f32(*x).to_bits().to_ne_bytes())
        .collect();
    let mut buffer = HbmBuffer::alloc(device, bytes.len()).unwrap();
    device
        .pdma
        .to_hbm([(
            HostBufferSlice::from(&bytes[..]),
            buffer.slice_mut(.., ..).unwrap(),
        )])
        .await
        .unwrap();
    buffer
}

async fn image(device: &mut Device, seed: usize, positions: Vec<[i32; 2]>) -> Image {
    let values = patch_values(seed, positions.len());
    Image::new(upload(device, &values).await, positions).unwrap()
}

async fn audio(device: &mut Device, seed: usize, frames: usize) -> Audio {
    Audio::new(upload(device, &audio_values(seed, frames)).await, frames)
}

async fn values(device: &mut Device, tensor: &HbmTensor, rows: usize) -> Vec<f32> {
    assert_eq!(tensor.shape, [rows, TEXT_WIDTH]);
    let mut bytes = vec![0u8; tensor.buffer.size()];
    tensor
        .buffer
        .slice(0, ..)
        .unwrap()
        .to_host(&mut device.pdma)
        .output(&mut bytes[..])
        .await
        .unwrap();
    bytes
        .chunks_exact(2)
        .map(|x| bf16::from_bits(u16::from_ne_bytes([x[0], x[1]])).to_f32())
        .collect()
}

/// The coalesced call returns each image or frame's rows in the same order as singleton calls.
#[test]
fn gemma4_unified_encoder_preserves_image_frame_and_audio_order() {
    let checkpoint = common::hub_checkpoint(REPOSITORY, REVISION, &["*.json", "*.safetensors"]);
    let mut device = device();
    let furiosa_opt_engine::registry::Model::Encoder(encoder) = LoadOptions::new()
        .encoder()
        .load(&mut device, &checkpoint)
        .unwrap()
    else {
        panic!("encoder load returned a decoder");
    };

    common::runtime().block_on(async {
        let first_positions = vec![[3, 5], [7, 11]];
        let second_positions = vec![[13, 17], [19, 23], [29, 31]];
        let images = [
            image(&mut device, 1, first_positions.clone()).await,
            image(&mut device, 2, second_positions.clone()).await,
        ];
        let together = encoder.vision(&mut device, &images).await.unwrap();
        assert_eq!(together.len(), 2);
        let first = [image(&mut device, 1, first_positions).await];
        let first_alone = encoder.vision(&mut device, &first).await.unwrap();
        let second = [image(&mut device, 2, second_positions).await];
        let second_alone = encoder.vision(&mut device, &second).await.unwrap();
        assert_eq!(
            values(&mut device, &together[0], 2).await,
            values(&mut device, &first_alone[0], 2).await,
            "image patch rows changed order in a coalesced call",
        );
        assert_eq!(
            values(&mut device, &together[1], 3).await,
            values(&mut device, &second_alone[0], 3).await,
            "image rows changed order between inputs",
        );

        let clips = [
            audio(&mut device, 3, 2).await,
            audio(&mut device, 4, 3).await,
        ];
        let together = encoder.audio(&mut device, &clips).await.unwrap();
        assert_eq!(together.len(), 2);
        let first = [audio(&mut device, 3, 2).await];
        let first_alone = encoder.audio(&mut device, &first).await.unwrap();
        let second = [audio(&mut device, 4, 3).await];
        let second_alone = encoder.audio(&mut device, &second).await.unwrap();
        assert_eq!(
            values(&mut device, &together[0], 2).await,
            values(&mut device, &first_alone[0], 2).await,
            "audio frame rows changed order in a coalesced call",
        );
        assert_eq!(
            values(&mut device, &together[1], 3).await,
            values(&mut device, &second_alone[0], 3).await,
            "audio rows changed order between clips",
        );
    });
}
