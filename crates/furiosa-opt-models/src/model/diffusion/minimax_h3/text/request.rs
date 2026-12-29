//! Text request storage and the admission budget for the same allocations.

use super::text;
use crate::Error;
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Chips;
use furiosa_opt_std::prelude::*;
use text::request::{HiddenChunk, Tokens};

pub(super) use text::request::Prepared;

pub(super) struct Request {
    rows: usize,
    tokens: Tokens,
    _image: HbmBuffer,
}

impl Request {
    pub(super) async fn upload(device: &mut Device, prepared: Prepared) -> Result<Self, Error> {
        let mut storage = HbmBuffer::alloc(device, Prepared::IMAGE_BYTES)
            .map_err(Error::device("text encoder"))?;
        let copies = prepared.image().repeat(Chips::SIZE);
        let metadata = storage
            .slice_mut(.., ..)
            .map_err(Error::device("text encoder"))?;
        device
            .pdma
            .to_hbm([(HostBufferSlice::from(&copies[..]), metadata)])
            .await
            .map_err(Error::device("text encoder"))?;
        let (rows, tokens) = prepared.bind(&storage)?;
        Ok(Self {
            rows,
            tokens,
            _image: storage,
        })
    }

    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    pub(super) fn tokens(&self) -> &Tokens {
        &self.tokens
    }
}

/// Reserve the request metadata and the two hidden-row banks as execution does.
pub(super) fn workspace_bytes(device: &mut Device) -> Result<usize, Error> {
    super::super::memory::measure(device, |device| {
        let request = HbmBuffer::alloc(device, Prepared::IMAGE_BYTES)
            .map_err(Error::device("text encoder"))?;
        let input = HiddenChunk::alloc(device).map_err(Error::device("text encoder"))?;
        let output = HiddenChunk::alloc(device).map_err(Error::device("text encoder"))?;
        Ok((request, input, output))
    })
}
