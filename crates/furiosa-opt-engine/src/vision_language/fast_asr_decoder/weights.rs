//! Checkpoint weight loading, dense chunked `AsrKv` allocation, and on-device zeroing for
//! [`FastAsrDecoderEngine`].

use std::io;
use std::path::Path;
use std::sync::Mutex;

use furiosa_opt_models::load::{Checkpoint, Context, Load};
use furiosa_opt_models::models::decoder::attention::Head;
use furiosa_opt_models::models::vision_language::qwen3_asr::fast_decoder::{
    AsrAudioBufCap, AsrBatch, AsrKv, AsrKvChunk, AsrKvHeads, AsrLayers, AsrPrefill64,
    FastAsrDecoder, MaxAsrKvChunks, ZeroAsrKvLayer,
};
use furiosa_opt_models::ops::index::copy as ops_copy;
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

use crate::AsyncModule;
use crate::function::{Function, forward};

use super::{FastAsrDecoderEngine, HEAD_BYTES, HIDDEN_ROW_BYTES};

type KvLayerTensor =
    HbmTensor<bf16, Chip, m![AsrKvHeads, AsrBatch, MaxAsrKvChunks, AsrKvChunk, Head]>;

impl FastAsrDecoderEngine {
    /// Load `FastAsrDecoder` weights from a HuggingFace Qwen3-ASR-1.7B-hf checkpoint directory,
    /// allocate the `7.0 GiB` dense chunked KV cache (`64 x 1024`), and zero-initialize it on
    /// device.
    pub async fn load(device: &mut Device, checkpoint_dir: impl AsRef<Path>) -> io::Result<Self> {
        let checkpoint = Checkpoint::new(checkpoint_dir.as_ref(), None)
            .map_err(|e| io::Error::other(format!("open checkpoint: {e}")))?;
        let model = {
            let mut cx = Context::new(Some(&mut *device));
            FastAsrDecoder::load(&mut cx, &checkpoint)
                .map_err(|e| io::Error::other(format!("load FastAsrDecoder: {e}")))?
        };

        let zero_chunk_bytes = vec![0u8; AsrKvChunk::SIZE * HEAD_BYTES];
        let zero_kv_chunk: HbmTensor<bf16, Chip, m![AsrKvChunk, Head]> = alias(
            &HostBufferSlice::from(&zero_chunk_bytes[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(io::Error::other)?,
            ..,
        )?;

        let layer_bytes = AsrKvHeads::SIZE
            * AsrBatch::SIZE
            * MaxAsrKvChunks::SIZE
            * AsrKvChunk::SIZE
            * HEAD_BYTES;
        let mut k_layers = Vec::with_capacity(AsrLayers::SIZE);
        let mut v_layers = Vec::with_capacity(AsrLayers::SIZE);
        for _ in 0..AsrLayers::SIZE {
            let mut k_t: KvLayerTensor = alias(
                &HbmBuffer::alloc(device, layer_bytes).map_err(io::Error::other)?,
                ..,
            )?;
            let mut v_t: KvLayerTensor = alias(
                &HbmBuffer::alloc(device, layer_bytes).map_err(io::Error::other)?,
                ..,
            )?;
            Function::new(&ZeroAsrKvLayer, forward)
                .forward(device, (), &mut k_t, &zero_kv_chunk)
                .await?;
            Function::new(&ZeroAsrKvLayer, forward)
                .forward(device, (), &mut v_t, &zero_kv_chunk)
                .await?;
            k_layers.push(k_t);
            v_layers.push(v_t);
        }
        let kv = AsrKv {
            k: Slice::from(k_layers),
            v: Slice::from(v_layers),
        };

        // Pre-allocate audio staging buffer (`512 * 4096 B = 2 MiB`) and zero row 0 once.
        let audio_staging = HbmBuffer::alloc(device, AsrAudioBufCap::SIZE * HIDDEN_ROW_BYTES)
            .map_err(io::Error::other)?;
        let zero_row = HostBufferSlice::from(&vec![0u8; HIDDEN_ROW_BYTES][..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        let mut row0 = audio_staging
            .alias(..HIDDEN_ROW_BYTES)
            .map_err(io::Error::other)?;
        ops_copy(device, [(&zero_row, &mut row0)])?;

        let mut scalars = Vec::with_capacity(65);
        for v in 0..=64i32 {
            scalars.push(upload_i32_buf(device, &[v]).await?);
        }
        let zero_read_offsets =
            upload_i32_buf(device, &vec![0i32; AsrKvHeads::SIZE * AsrPrefill64::SIZE]).await?;

        Ok(Self {
            model,
            kv: Mutex::new(kv),
            audio_staging,
            scalars,
            zero_read_offsets,
            zero_kv_chunk,
        })
    }

    /// Zero all 28 layers of `AsrKv` on device.
    pub async fn reset_kv(&self, device: &mut Device) -> io::Result<()> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for l in 0..AsrLayers::SIZE {
            Function::new(&ZeroAsrKvLayer, forward)
                .forward(device, (), &mut kv.k[l], &self.zero_kv_chunk)
                .await?;
            Function::new(&ZeroAsrKvLayer, forward)
                .forward(device, (), &mut kv.v[l], &self.zero_kv_chunk)
                .await?;
        }
        Ok(())
    }
}

pub(super) async fn upload_i32_buf(device: &mut Device, values: &[i32]) -> io::Result<HbmBuffer> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    HostBufferSlice::from(&bytes[..])
        .to_hbm(&mut device.pdma)
        .await
        .map_err(io::Error::other)
}
