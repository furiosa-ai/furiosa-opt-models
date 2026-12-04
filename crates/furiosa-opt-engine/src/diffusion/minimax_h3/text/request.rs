//! Text request storage and the admission budget for the same allocations.

use super::text;
use furiosa_opt_models::models::diffusion::minimax_h3::embeddings::Chips;
use furiosa_opt_std::prelude::*;
use std::io;
use text::{
    launch::{Chunk, HiddenChunk},
    request::Layout,
};

pub(super) use text::request::Prepared;

pub(super) struct Request {
    rows: usize,
    chunk: Chunk,
    _image: HbmBuffer,
}

impl Request {
    pub(super) async fn upload(device: &mut Device, prepared: Prepared) -> io::Result<Self> {
        let (layout, image) = prepared.into_parts();
        let mut storage =
            HbmBuffer::alloc(device, layout.image_bytes()).map_err(io::Error::other)?;
        let copies = image.repeat(Chips::SIZE);
        let metadata = storage.slice_mut(.., ..).map_err(io::Error::other)?;
        device
            .pdma
            .to_hbm([(HostBufferSlice::from(&copies[..]), metadata)])
            .await
            .map_err(io::Error::other)?;
        Ok(Self {
            rows: layout.rows(),
            chunk: layout.bind(&storage)?,
            _image: storage,
        })
    }

    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    pub(super) fn chunk(&self) -> &Chunk {
        &self.chunk
    }
}

/// Reserve the request metadata and the two hidden-row banks as execution does.
pub(super) fn workspace_bytes(device: &mut Device, capacity: usize) -> io::Result<usize> {
    super::super::memory::measure(device, |device| {
        let request = HbmBuffer::alloc(device, Layout::new(capacity, capacity)?.image_bytes())
            .map_err(io::Error::other)?;
        let input = HiddenChunk::alloc(device).map_err(io::Error::other)?;
        let output = HiddenChunk::alloc(device).map_err(io::Error::other)?;
        Ok((request, input, output))
    })
}
