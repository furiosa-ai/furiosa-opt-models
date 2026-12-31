//! Four-chip text encoding with an HBM-resident layer prefix and streamed tail layers.

use super::{occupied, replicate};
use crate::checkpoint::config::diffusion::minimax_h3::TextEncoder;
use crate::checkpoint::tree::{
    borrow, download, overwrite, replace, replace_host, share_host, upload,
};
use crate::models::forward;
use crate::tensor::block_on;
use crate::{Error, host};
use furiosa_opt_kernels::models::diffusion::minimax_h3::text_encoder;
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::{Chips, DEFAULT_MAX_TEXT};
use furiosa_opt_kernels::modules::language::Backbone;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

use text_encoder::Prepared as HostPrompt;
use text_encoder::{ChunkRows, DiagonalMask, HiddenChunk, RotationTable, Tokens, diagonal_mask};

mod budget;

/// Text encoder owning an HBM prefix of layers and host copies of the remaining streamed layers.
pub(crate) struct Encoder {
    embedding: text_encoder::Embedding<Dram>,
    rotation: Arc<RotationTable>,
    mask: Arc<DiagonalMask>,
    resident: Vec<text_encoder::Layer<Dram>>,
    streamed: Vec<text_encoder::Layer<host::Dram>>,
}

impl Encoder {
    /// Primes encoder entries and uploads the layer prefix that fits beside a request of `request`
    /// bytes a chip and the larger of an encoding and another component's `stage` bytes.
    pub(crate) fn place(
        parameters: text_encoder::Body<host::Dram>,
        device: &mut Device,
        request: usize,
        stage: usize,
    ) -> Result<Self, Error> {
        Loadable::<(&mut Device, &text_encoder::Embedding<&Dram>, &Tokens)>::load(forward, device)?;
        Loadable::<(
            &mut Device,
            &text_encoder::Layer<&Dram>,
            (HiddenChunk, &Tokens, (&RotationTable, &DiagonalMask)),
        )>::load(forward, device)?;
        let mask = replicate(diagonal_mask::<ChunkRows>());
        let mask: DiagonalMask = block_on(mask.to_hbm(&mut device.pdma).into_future())?;
        let [low, high] = ChunkRows::rotation(TextEncoder::ROPE_THETA);
        let rotation: RotationTable = (
            block_on(replicate(low).to_hbm(&mut device.pdma).into_future())?,
            block_on(replicate(high).to_hbm(&mut device.pdma).into_future())?,
        );
        let embedding = upload::<text_encoder::Embedding>(&parameters.embed_tokens, device)?;
        drop(parameters.embed_tokens);
        let mut layers = Vec::from(parameters.layers);
        let layer = budget::footprint::<text_encoder::Layer>(&layers[0], device);
        let prompt = [
            HostPrompt::IMAGE_BYTES * Chips::SIZE,
            HiddenChunk::size(),
            HiddenChunk::size(),
        ];
        let encoding = budget::SLOTS * layer + occupied(device, prompt);
        let resident = budget::resident(
            device.memory().usage().available,
            request + encoding.max(stage),
            layer,
            layers.len(),
        )?;
        let streamed = layers.split_off(resident);
        let resident = layers
            .iter()
            .map(|layer| upload::<text_encoder::Layer>(layer, device))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            embedding,
            rotation: Arc::new(rotation),
            mask: Arc::new(mask),
            resident,
            streamed,
        })
    }

    /// Runs the embedding and all encoder layers over formatted prompt tokens, prefetching each
    /// streamed layer into HBM, and returns the contiguous `[tokens, width]` device buffer.
    pub(crate) async fn encode(
        &self,
        device: &mut Device,
        tokens: &[i32],
    ) -> Result<HbmBuffer, Error> {
        let packed = HostPrompt::new(tokens, DEFAULT_MAX_TEXT)?;
        let image = HostBuffer::from_vec(packed.image().repeat(Chips::SIZE));
        let storage = image.to_hbm(&mut device.pdma).await?;
        let (_, prompt) = packed.bind(&storage)?;
        let embedding = borrow::<text_encoder::Embedding>(&self.embedding);
        let work = launch(forward, (&mut *device, &embedding, &prompt)).submit();
        let mut next = match self.resident.is_empty() {
            true => Some(self.upload_streamed(device, 0)?),
            false => None,
        };
        let mut rows: HiddenChunk = work.await?;
        for at in 0..text_encoder::LAYERS {
            let streamed = next.take();
            let layer = (self.resident.get(at).or(streamed.as_ref()))
                .expect("a streamed layer is uploaded before its launch");
            let layer = borrow::<text_encoder::Layer>(layer);
            let args = (rows, &prompt, (&*self.rotation, &*self.mask));
            let work = launch(forward, (&mut *device, &layer, args)).submit();
            if (self.resident.len()..text_encoder::LAYERS).contains(&(at + 1)) {
                next = Some(self.upload_streamed(device, at + 1)?);
            }
            rows = work.await?;
        }
        let bytes = tokens.len() * text_encoder::Hidden::SIZE * size_of::<bf16>();
        Ok(rows.into_buffer().alias(..bytes)?)
    }

    pub(crate) fn replace(
        &self,
        delta: &text_encoder::Body<host::Storage>,
        device: &mut Device,
    ) -> Result<Self, Error> {
        let embedding =
            replace::<text_encoder::Embedding>(&self.embedding, &delta.embed_tokens, device)?;
        let resident = self
            .resident
            .iter()
            .enumerate()
            .map(|(at, layer)| replace::<text_encoder::Layer>(layer, &delta.layers[at], device))
            .collect::<Result<Vec<_>, _>>()?;
        let streamed = self
            .streamed
            .iter()
            .enumerate()
            .map(|(offset, layer)| {
                replace_host::<text_encoder::Layer>(
                    layer,
                    &delta.layers[self.resident.len() + offset],
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            embedding,
            rotation: Arc::clone(&self.rotation),
            mask: Arc::clone(&self.mask),
            resident,
            streamed,
        })
    }

    pub(crate) fn overwrite(
        &mut self,
        delta: &text_encoder::Body<host::Storage>,
        device: &mut Device,
    ) -> Result<(), Error> {
        overwrite::<text_encoder::Embedding>(&mut self.embedding, &delta.embed_tokens, device)?;
        for (at, layer) in self.resident.iter_mut().enumerate() {
            overwrite::<text_encoder::Layer>(layer, &delta.layers[at], device)?;
        }
        let resident = self.resident.len();
        for (offset, layer) in self.streamed.iter_mut().enumerate() {
            *layer = replace_host::<text_encoder::Layer>(layer, &delta.layers[resident + offset])?;
        }
        Ok(())
    }

    /// Downloads the resident layers and shares the streamed ones, which host memory still holds.
    pub(crate) fn to_host(
        &self,
        device: &mut Device,
    ) -> Result<text_encoder::Body<host::Dram>, Error> {
        let embedding = download::<text_encoder::Embedding>(&self.embedding, device)?;
        let mut layers = Vec::with_capacity(text_encoder::LAYERS);
        for layer in &self.resident {
            layers.push(download::<text_encoder::Layer>(layer, device)?);
        }
        layers.extend(self.streamed.iter().map(share_host::<text_encoder::Layer>));
        Ok(Backbone {
            embed_tokens: embedding,
            layers: layers
                .try_into()
                .ok()
                .expect("resident and streamed layers make up the encoder"),
        })
    }

    fn upload_streamed(
        &self,
        device: &mut Device,
        at: usize,
    ) -> Result<text_encoder::Layer<Dram>, Error> {
        upload::<text_encoder::Layer>(&self.streamed[at - self.resident.len()], device)
    }
}
