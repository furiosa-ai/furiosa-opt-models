//! Four-chip text encoding with an HBM-resident layer prefix and streamed tail layers.

use super::{occupied, replicate};
use crate::Error;
use crate::checkpoint::Staged;
use crate::checkpoint::config::diffusion::minimax_h3::TextEncoder;
use crate::checkpoint::tree::{
    borrow, download, load_device, overwrite, overwrite_host, replace, replace_host, share_host,
    upload,
};
use crate::models::forward;
use furiosa_opt_kernels::kernels::attention::gqa::causal::diagonal_mask;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    embeddings::Chips, geometry::DEFAULT_MAX_TEXT, text,
};
use furiosa_opt_kernels::modules::language::Backbone;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

pub(crate) use parameters::{Delta, Parameters};
use text::request::Prepared as HostPrompt;
use text::request::{ChunkRows, DiagonalMask, HiddenChunk, RotationTable, Tokens};

mod budget;
mod parameters;

/// Text encoder owning an HBM prefix of layers and host copies of the remaining streamed layers.
pub(crate) struct Encoder {
    embedding: text::Embedding<Dram>,
    rotation: Arc<RotationTable>,
    mask: Arc<DiagonalMask>,
    resident: Vec<text::Layer<Dram>>,
    streamed: Vec<text::Layer<Staged>>,
}

impl Encoder {
    /// Primes encoder entries and uploads the layer prefix that fits beside a request of `request`
    /// bytes a chip and the larger of an encoding and another component's `stage` bytes.
    pub(crate) fn place(
        weights: Parameters,
        device: &mut Device,
        request: usize,
        stage: usize,
    ) -> Result<Self, Error> {
        Loadable::<(&mut Device, &text::Embedding<&Dram>, &Tokens)>::load(forward, device)?;
        Loadable::<(
            &mut Device,
            &text::Layer<&Dram>,
            (HiddenChunk, &Tokens, (&RotationTable, &DiagonalMask)),
        )>::load(forward, device)?;
        let mask = replicate(diagonal_mask::<ChunkRows>());
        let mask: DiagonalMask = load_device(&mask, device)?;
        let [low, high] = ChunkRows::rotation(TextEncoder::ROPE_THETA);
        let rotation: RotationTable = (
            load_device(&replicate(low), device)?,
            load_device(&replicate(high), device)?,
        );
        let host = weights.0;
        let embedding = upload::<text::Embedding>(&host.embed_tokens, device)?;
        drop(host.embed_tokens);
        let mut layers = Vec::from(host.layers);
        let layer = budget::footprint::<text::Layer>(&layers[0], device);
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
            .map(|layer| upload::<text::Layer>(layer, device))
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
        let prompt = upload_prompt(device, tokens).await?;
        let embedding = borrow::<text::Embedding>(&self.embedding);
        let work = launch(forward, (&mut *device, &embedding, &prompt)).submit();
        let mut next = match self.resident.is_empty() {
            true => Some(self.upload_streamed(device, 0)?),
            false => None,
        };
        let mut rows: HiddenChunk = work.await?;
        for at in 0..text::LAYERS {
            let streamed = next.take();
            let layer = (self.resident.get(at).or(streamed.as_ref()))
                .expect("a streamed layer is uploaded before its launch");
            let layer = borrow::<text::Layer>(layer);
            let args = (rows, &prompt, (&*self.rotation, &*self.mask));
            let work = launch(forward, (&mut *device, &layer, args)).submit();
            if (self.resident.len()..text::LAYERS).contains(&(at + 1)) {
                next = Some(self.upload_streamed(device, at + 1)?);
            }
            rows = work.await?;
        }
        let bytes = tokens.len() * text::Hidden::SIZE * size_of::<bf16>();
        Ok(rows.into_buffer().alias(..bytes)?)
    }

    pub(crate) fn replace(&self, delta: &Delta, device: &mut Device) -> Result<Self, Error> {
        let embedding = replace::<text::Embedding>(&self.embedding, &delta.embed_tokens, device)?;
        let resident = self
            .resident
            .iter()
            .enumerate()
            .map(|(at, layer)| replace::<text::Layer>(layer, &delta.layers[at], device))
            .collect::<Result<Vec<_>, _>>()?;
        let streamed = self
            .streamed
            .iter()
            .enumerate()
            .map(|(offset, layer)| {
                replace_host::<text::Layer>(layer, &delta.layers[self.resident.len() + offset])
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

    pub(crate) fn overwrite(&mut self, delta: &Delta, device: &mut Device) -> Result<(), Error> {
        overwrite::<text::Embedding>(&mut self.embedding, &delta.embed_tokens, device)?;
        for (at, layer) in self.resident.iter_mut().enumerate() {
            overwrite::<text::Layer>(layer, &delta.layers[at], device)?;
        }
        let resident = self.resident.len();
        for (offset, layer) in self.streamed.iter_mut().enumerate() {
            overwrite_host::<text::Layer>(layer, &delta.layers[resident + offset])?;
        }
        Ok(())
    }

    /// Downloads the resident layers and shares the streamed ones, which host memory still holds.
    pub(crate) fn to_host(&self, device: &mut Device) -> Result<Parameters, Error> {
        let embedding = download::<text::Embedding>(&self.embedding, device)?;
        let mut layers = Vec::with_capacity(text::LAYERS);
        for layer in &self.resident {
            layers.push(download::<text::Layer>(layer, device)?);
        }
        layers.extend(self.streamed.iter().map(share_host::<text::Layer>));
        Ok(Parameters(Backbone {
            embed_tokens: embedding,
            layers: layers
                .try_into()
                .ok()
                .expect("resident and streamed layers make up the encoder"),
        }))
    }

    fn upload_streamed(&self, device: &mut Device, at: usize) -> Result<text::Layer<Dram>, Error> {
        upload::<text::Layer>(&self.streamed[at - self.resident.len()], device)
    }
}

/// Uploads a prompt's checked IDs and panel count to every chip.
async fn upload_prompt(device: &mut Device, tokens: &[i32]) -> Result<Tokens, Error> {
    let prompt = HostPrompt::new(tokens, DEFAULT_MAX_TEXT)?;
    let image = HostBuffer::from_vec(prompt.image().repeat(Chips::SIZE));
    let storage = image.to_hbm(&mut device.pdma).await?;
    let (_, tokens) = prompt.bind(&storage)?;
    Ok(tokens)
}
