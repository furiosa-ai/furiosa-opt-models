//! Text request storage and the admission budget for the same allocations.

use super::{Cache, Hidden, text};
use furiosa_opt_models::models::diffusion::minimax_h3::embeddings::Chips;
use furiosa_opt_std::prelude::*;
use std::io;
use text::{
    launch::{ChunkRows, HiddenChunk, Tokens},
    request::Layout,
};

pub(super) use text::launch::Row;
pub(super) use text::request::Prepared;

struct Storage {
    image: HbmBuffer,
    cache: HbmBuffer,
}

impl Storage {
    fn allocate(device: &mut Device, layout: &Layout) -> io::Result<Self> {
        let image = HbmBuffer::alloc(device, layout.image_bytes()).map_err(io::Error::other)?;
        let cache = HbmBuffer::alloc(device, layout.cache_bytes()).map_err(io::Error::other)?;
        Ok(Self { image, cache })
    }
}

pub(super) struct Request {
    rows: Vec<Row>,
    tokens: Vec<Tokens>,
    storage: Storage,
}

impl Request {
    pub(super) async fn upload(device: &mut Device, prepared: Prepared) -> io::Result<Self> {
        let (layout, image) = prepared.into_parts();
        let mut storage = Storage::allocate(device, &layout)?;
        let copies = image.repeat(Chips::SIZE);
        // Readers load full KV blocks even for a partial causal prefix. Masking cannot make
        // arbitrary NaNs from unwritten keys safe.
        let zeros = vec![0; layout.cache_bytes() * Chips::SIZE];
        let metadata = storage.image.slice_mut(.., ..).map_err(io::Error::other)?;
        let cache = storage.cache.slice_mut(.., ..).map_err(io::Error::other)?;
        device
            .pdma
            .to_hbm([
                (HostBufferSlice::from(&copies[..]), metadata),
                (HostBufferSlice::from(&zeros[..]), cache),
            ])
            .await
            .map_err(io::Error::other)?;
        let rows = layout.bind_rows(&storage.image)?;
        let tokens = layout.bind_tokens(&storage.image)?;
        Ok(Self {
            rows,
            tokens,
            storage,
        })
    }

    pub(super) fn rows(&self) -> &[Row] {
        &self.rows
    }

    pub(super) fn tokens(&self) -> &[Tokens] {
        &self.tokens
    }

    pub(super) fn cache(&self) -> io::Result<Cache> {
        Cache::from_buffers([self.storage.cache.alias(..).map_err(io::Error::other)?])
    }
}

/// Reserve the same prompt image, cache, SDK table and hidden-row banks as execution.
pub(super) fn workspace_bytes(device: &mut Device, capacity: usize) -> io::Result<usize> {
    use super::super::memory::measure;
    let row_bank = |device: &mut Device| {
        (0..capacity)
            .map(|_| Hidden::alloc(device).map_err(io::Error::other))
            .collect::<io::Result<Vec<_>>>()
    };
    let mut input = 0;
    let common = measure(device, |device| {
        let request = Storage::allocate(device, &Layout::new(capacity, capacity)?)?;
        let table = HbmBuffer::alloc(device, CACHE_TABLE_BYTES).map_err(io::Error::other)?;
        let output = row_bank(device)?;
        // Embedding chunks coexist with the first layer's outputs. Later layers
        // use the two individual-row banks.
        let embedding = measure(device, |device| {
            (0..capacity.div_ceil(ChunkRows::SIZE))
                .map(|_| HiddenChunk::alloc(device).map_err(io::Error::other))
                .collect::<io::Result<Vec<_>>>()
        })?;
        input = embedding.max(measure(device, row_bank)?);
        Ok((request, table, output))
    })?;
    Ok(common + input)
}

// The strided Slice address-table header of the SDK revision pinned by Cargo.toml.
const CACHE_TABLE_BYTES: usize = 64;
