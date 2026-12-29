//! Four-chip text encoding with an HBM-resident layer prefix and streamed tail layers.

use super::{occupied, replicate};
use crate::Error;
use crate::checkpoint::config::kinds::minimax_h3::TextEncoder;
use crate::checkpoint::{
    borrow, clone_host, download, host_to_hbm, overwrite, overwrite_host, replace, replace_host,
    upload,
};
use crate::model::forward;
use crate::tensor::Staged;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    embeddings::Chips, packing::DEFAULT_MAX_TEXT, text,
};
use furiosa_opt_kernels::modules::language::Backbone;
use furiosa_opt_kernels::ops::attention::gqa::causal::diagonal_mask;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_kernels::tensor::parallel::Parallel;
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

use text::request::Prepared as HostPrompt;
use text::request::{ChunkRows, DiagonalMask, HiddenChunk, RotationTable, Tokens};
pub(crate) use weights::{Delta, Weights};

mod budget;
mod weights;

type P = Parallel<4>;

/// Text encoder owning an HBM prefix of layers and host copies of the remaining streamed layers.
pub(crate) struct Encoder {
    embedding: text::Embedding<P, Dram>,
    rotation: Arc<RotationTable>,
    mask: Arc<DiagonalMask>,
    resident: Vec<text::Layer<P, Dram>>,
    streamed: Vec<text::Layer<P, Staged>>,
}

impl Encoder {
    /// Primes encoder entries and uploads the layer prefix that fits beside a request of `request`
    /// bytes a chip and the larger of an encoding and another component's `stage` bytes.
    pub(crate) fn place(
        weights: Weights,
        device: &mut Device,
        request: usize,
        stage: usize,
    ) -> Result<Self, Error> {
        Loadable::<(&mut Device, &text::Embedding<P, &Dram>, &Tokens)>::load(forward, device)?;
        Loadable::<(
            &mut Device,
            &text::Layer<P, &Dram>,
            (HiddenChunk, &Tokens, (&RotationTable, &DiagonalMask)),
        )>::load(forward, device)?;
        let mask = replicate(diagonal_mask::<ChunkRows>());
        let mask: DiagonalMask = host_to_hbm(&mask, device, "mask")?;
        let [low, high] = ChunkRows::rotation(TextEncoder::ROPE_THETA);
        let rotation: RotationTable = (
            host_to_hbm(&replicate(low), device, "rotation.low")?,
            host_to_hbm(&replicate(high), device, "rotation.high")?,
        );
        let host = weights.0;
        let embedding = upload::<text::Embedding<P>>(&host.embedding, device)?;
        drop(host.embedding);
        let mut layers = Vec::from(host.body);
        let layer = budget::footprint::<text::Layer<P>>(&layers[0], device);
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
            .map(|layer| upload::<text::Layer<P>>(layer, device))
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
        let embedding = borrow::<text::Embedding<P>>(&self.embedding);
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
            let layer = borrow::<text::Layer<P>>(layer);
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
        let embedding = replace::<text::Embedding<P>>(&self.embedding, &delta.embedding, device)?;
        let resident = self
            .resident
            .iter()
            .enumerate()
            .map(|(at, layer)| replace::<text::Layer<P>>(layer, &delta.body[at], device))
            .collect::<Result<Vec<_>, _>>()?;
        let streamed = self
            .streamed
            .iter()
            .enumerate()
            .map(|(offset, layer)| {
                replace_host::<text::Layer<P>>(layer, &delta.body[self.resident.len() + offset])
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
        overwrite::<text::Embedding<P>>(&mut self.embedding, &delta.embedding, device)?;
        for (at, layer) in self.resident.iter_mut().enumerate() {
            overwrite::<text::Layer<P>>(layer, &delta.body[at], device)?;
        }
        let resident = self.resident.len();
        for (offset, layer) in self.streamed.iter_mut().enumerate() {
            overwrite_host::<text::Layer<P>>(layer, &delta.body[resident + offset])?;
        }
        Ok(())
    }

    /// Downloads the resident layers and shares the streamed ones, which host memory still holds.
    pub(crate) fn to_host(&self, device: &mut Device) -> Result<Weights, Error> {
        let embedding = download::<text::Embedding<P>>(&self.embedding, device)?;
        let mut layers = Vec::with_capacity(text::LAYERS);
        for layer in &self.resident {
            layers.push(download::<text::Layer<P>>(layer, device)?);
        }
        layers.extend(self.streamed.iter().map(clone_host::<text::Layer<P>>));
        Ok(Weights(Backbone {
            embedding,
            body: layers
                .try_into()
                .ok()
                .expect("resident and streamed layers make up the encoder"),
        }))
    }

    fn upload_streamed(
        &self,
        device: &mut Device,
        at: usize,
    ) -> Result<text::Layer<P, Dram>, Error> {
        upload::<text::Layer<P>>(&self.streamed[at - self.resident.len()], device)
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
