//! Four-chip text encoding with an HBM-resident layer prefix and streamed tail layers.

use super::flight::{self, Flight};
use crate::Error;
use crate::checkpoint::config::kinds::minimax_h3::TextEncoder;
use crate::checkpoint::{borrow, clone_host, download, upload};
use crate::model::diffusion::block_on;
use crate::model::forward;
use crate::tensor::{Staged, alias};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{packing::DEFAULT_MAX_TEXT, text};
use furiosa_opt_kernels::modules::generic::{Layers, Named, Rolled};
use furiosa_opt_kernels::modules::language::Backbone;
use furiosa_opt_kernels::ops::functional::attention::gqa::causal::diagonal_mask;
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_kernels::tensor::parallel::Parallel;
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

use budget::Fit;
pub(crate) use budget::Limits;
use text::launch::{
    ChunkRows, DiagonalMask, Embed, HiddenChunk, Layer, RotationTable, Tokens, rotation_table,
};
pub(crate) use weights::Weights;

mod budget;
mod request;
mod weights;

type P = Parallel<4>;

/// Text encoder owning an HBM prefix of layers and host copies of the remaining streamed layers.
pub(crate) struct Encoder {
    embedding: text::Embedding<P, Hbm>,
    rotation: RotationTable,
    mask: DiagonalMask,
    resident: Vec<text::Layer<P, Hbm>>,
    streamed: Vec<text::Layer<P, Staged>>,
    capacity: usize,
    fit: Fit,
}

impl Encoder {
    /// Primes encoder entries, measures HBM allocations, and uploads the fitting layer prefix.
    pub(crate) fn from_prepared(
        weights: Weights,
        device: &mut Device,
        limits: Limits,
    ) -> Result<Self, Error> {
        let Weights { body, capacity } = weights;
        let host_embedding = body.embedding.0;
        let mut host_layers = Vec::from(body.body.layers);
        Loadable::<(&mut Device, &Embed<'_, '_>, &Tokens)>::load(forward, device)
            .map_err(Error::device("text encoder"))?;
        Loadable::<(&mut Device, &Layer<'_, '_>, (HiddenChunk, &Tokens))>::load(forward, device)
            .map_err(Error::device("text encoder"))?;
        let start = device.memory().usage().available;
        let mask = diagonal_mask::<ChunkRows>();
        let [low, high] = rotation_table(TextEncoder::ROPE_THETA);
        let mask = block_on(mask.to_hbm(&mut device.pdma).into_future())
            .map_err(Error::device("text encoder"))?;
        let low = block_on(low.to_hbm(&mut device.pdma).into_future())
            .map_err(Error::device("text encoder"))?;
        let high = block_on(high.to_hbm(&mut device.pdma).into_future())
            .map_err(Error::device("text encoder"))?;
        let embedding = upload::<text::Embedding<P>>(&host_embedding, device)?;
        drop(host_embedding);
        let embedded = device.memory().usage().available;
        let layer0 = upload::<text::Layer<P>>(&host_layers[0], device)?;
        let layered = device.memory().usage().available;
        let request_bytes = request::workspace_bytes(device)?;
        let fixed = start
            .checked_sub(embedded)
            .ok_or_else(|| Error::Internal("encoder fixed allocation accounting changed".into()))?;
        let layer = embedded
            .checked_sub(layered)
            .ok_or_else(|| Error::Internal("encoder layer allocation accounting changed".into()))?;
        let fit = Fit::measured(
            limits,
            start,
            fixed,
            layer,
            request_bytes,
            host_layers.len(),
        )?;
        let mut resident = Vec::with_capacity(fit.resident);
        if fit.resident > 0 {
            resident.push(layer0);
            for host in &host_layers[1..fit.resident] {
                resident.push(upload::<text::Layer<P>>(host, device)?);
            }
        } else {
            drop(layer0);
        }
        let streamed = host_layers.split_off(fit.resident);
        Ok(Self {
            embedding,
            rotation: (low, high),
            mask,
            resident,
            streamed,
            capacity,
            fit,
        })
    }

    /// Runs the embedding and all encoder layers over formatted prompt tokens, prefetching each
    /// streamed layer into HBM, and returns one device row per token.
    pub(crate) async fn encode(
        &self,
        device: &mut Device,
        tokens: &[i32],
    ) -> Result<Vec<HbmBuffer>, Error> {
        let prepared = request::Prepared::new(tokens, self.capacity)?;
        let request = Arc::new(block_on(request::Request::upload(device, prepared))?);
        let mut flight = Flight::new(Arc::clone(&request), 1);
        {
            let embedding = borrow::<text::Embedding<P>>(&self.embedding);
            let (output, work) =
                flight::submit(device, Embed(&embedding), forward, request.tokens())?;
            flight.accepted(output.into_buffer(), work);
        }
        let mut next = if self.fit.resident == 0 {
            Some(self.upload_streamed(device, 0)?)
        } else {
            None
        };
        let mut rows = flight.finish().await?;
        for at in 0..text::LAYERS {
            let current = if at < self.resident.len() {
                None
            } else {
                next.take()
            };
            let input: HiddenChunk = alias(&rows[0], ..)?;
            let mut flight = Flight::new((rows, Arc::clone(&request), current), 1);
            let (output, work) = {
                let hbm = if at < self.resident.len() {
                    &self.resident[at]
                } else {
                    flight
                        .held_mut()
                        .2
                        .as_ref()
                        .expect("streamed layer uploaded before launch")
                };
                let layer = borrow::<text::Layer<P>>(hbm);
                flight::submit(
                    device,
                    Layer {
                        layer: &layer,
                        rotation: &self.rotation,
                        mask: &self.mask,
                    },
                    forward,
                    (input, request.tokens()),
                )?
            };
            flight.accepted(output.into_buffer(), work);
            if at + 1 >= self.resident.len() && at + 1 < text::LAYERS {
                next = Some(self.upload_streamed(device, at + 1)?);
            }
            rows = flight.finish().await?;
        }
        let row_bytes = text::Hidden::SIZE * size_of::<bf16>();
        (0..request.rows())
            .map(|at| {
                let start = at * row_bytes;
                rows[0]
                    .alias(start..start + row_bytes)
                    .map_err(Error::device("text encoder"))
            })
            .collect()
    }

    /// Downloads the resident layers and shares the streamed ones, which host memory still holds.
    pub(crate) fn to_host(&self, device: &mut Device) -> Result<Weights, Error> {
        let embedding = download::<text::Embedding<P>>(&self.embedding, device)?;
        let mut layers = Vec::with_capacity(text::LAYERS);
        for layer in &self.resident {
            layers.push(download::<text::Layer<P>>(layer, device)?);
        }
        layers.extend(self.streamed.iter().map(clone_host::<text::Layer<P>>));
        Ok(Weights {
            body: Backbone {
                embedding: Named(embedding),
                body: Layers {
                    layers: layers
                        .try_into()
                        .ok()
                        .expect("resident and streamed layers make up the encoder"),
                    kind: Rolled,
                },
            },
            capacity: self.capacity,
        })
    }

    fn upload_streamed(
        &self,
        device: &mut Device,
        at: usize,
    ) -> Result<text::Layer<P, Hbm>, Error> {
        upload::<text::Layer<P>>(&self.streamed[at - self.resident.len()], device)
    }
}
