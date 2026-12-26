//! Four-chip text encoding with an HBM-resident layer prefix and streamed tail layers.

use super::flight::{self, Flight};
use super::load_error_to_io;
use crate::Hbm;
use crate::checkpoint::config::kinds::minimax_h3::TextEncoder;
use crate::checkpoint::{borrow, upload};
use crate::model::diffusion::{SharedDevice, block_on};
use crate::model::forward;
use crate::tensor::{Host, alias};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{packing::DEFAULT_MAX_TEXT, text};
use furiosa_opt_kernels::ops::attention::gqa::causal::diagonal_mask;
use furiosa_opt_kernels::tensor::parallel::Parallel;
use furiosa_opt_std::prelude::*;
use std::{io, sync::Arc};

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
    streamed: Vec<text::Layer<P, Host>>,
    device: SharedDevice,
    capacity: usize,
    fit: Fit,
}

impl Encoder {
    /// Primes encoder entries, measures HBM allocations, and uploads the fitting layer prefix.
    pub(crate) fn from_prepared(
        weights: Weights,
        device: SharedDevice,
        limits: Limits,
    ) -> io::Result<Self> {
        let Weights { body, capacity } = weights;
        let host_embedding = body.embedding.0;
        let mut host_layers = Vec::from(body.body.layers);
        device.with_device(|device| {
            Loadable::<(&mut Device, &Embed<'_, '_>, &Tokens)>::load(forward, device)
                .map_err(io::Error::other)?;
            Loadable::<(&mut Device, &Layer<'_, '_>, (HiddenChunk, &Tokens))>::load(
                forward, device,
            )
            .map_err(io::Error::other)?;
            Ok(())
        })?;
        let available = || device.with_device(|device| Ok(device.memory().usage().available));
        let start = available()?;
        let mask = diagonal_mask::<ChunkRows>();
        let [low, high] = rotation_table(TextEncoder::ROPE_THETA);
        let (mask, rotation, embedding) = device.with_device(|device| {
            let mask =
                block_on(mask.to_hbm(&mut device.pdma).into_future()).map_err(io::Error::other)?;
            let low =
                block_on(low.to_hbm(&mut device.pdma).into_future()).map_err(io::Error::other)?;
            let high =
                block_on(high.to_hbm(&mut device.pdma).into_future()).map_err(io::Error::other)?;
            let embedding =
                upload::<text::Embedding<P>>(&host_embedding, device).map_err(load_error_to_io)?;
            Ok((mask, (low, high), embedding))
        })?;
        drop(host_embedding);
        let embedded = available()?;
        let layer0 = device.with_device(|device| {
            upload::<text::Layer<P>>(&host_layers[0], device).map_err(load_error_to_io)
        })?;
        let layered = available()?;
        let request_bytes = device.with_device(request::workspace_bytes)?;
        let fixed = start
            .checked_sub(embedded)
            .ok_or_else(|| io::Error::other("encoder fixed allocation accounting changed"))?;
        let layer = embedded
            .checked_sub(layered)
            .ok_or_else(|| io::Error::other("encoder layer allocation accounting changed"))?;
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
                let uploaded = device.with_device(|device| {
                    upload::<text::Layer<P>>(host, device).map_err(load_error_to_io)
                })?;
                resident.push(uploaded);
            }
        } else {
            drop(layer0);
        }
        let streamed = host_layers.split_off(fit.resident);
        Ok(Self {
            embedding,
            rotation,
            mask,
            resident,
            streamed,
            device,
            capacity,
            fit,
        })
    }

    /// Validates formatted prompt tokens and uploads prompt IDs and work bounds to HBM.
    pub(crate) fn prepare(&self, tokens: &[i32]) -> io::Result<Prepared> {
        let prepared = request::Prepared::new(tokens, self.capacity)?;
        let request = Arc::new(
            self.device
                .with_device(|device| block_on(request::Request::upload(device, prepared)))?,
        );
        Ok(Prepared(request))
    }

    /// Runs the embedding and all encoder layers, prefetching each streamed layer into HBM.
    pub(crate) async fn encode(self: &Arc<Self>, prepared: Prepared) -> io::Result<Output> {
        let request = prepared.0;
        let mut flight = Flight::new(Arc::clone(&request), 1);
        self.device.with_device(|device| {
            let embedding = borrow::<text::Embedding<P>>(&self.embedding);
            let (output, work) =
                flight::submit(device, Embed(&embedding), forward, request.tokens())?;
            flight.accepted(output.into_buffer(), work);
            Ok(())
        })?;
        let mut next = if self.fit.resident == 0 {
            Some(self.upload_streamed(0)?)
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
            self.device.with_device(|device| {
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
                Ok(())
            })?;
            if at + 1 >= self.resident.len() && at + 1 < text::LAYERS {
                next = Some(self.upload_streamed(at + 1)?);
            }
            if at + 1 == text::LAYERS {
                return Ok(Output {
                    flight,
                    rows: request.rows(),
                });
            }
            rows = flight.finish().await?;
        }
        unreachable!("the encoder contains layers")
    }

    fn upload_streamed(&self, at: usize) -> io::Result<text::Layer<P, Hbm>> {
        let host = &self.streamed[at - self.resident.len()];
        self.device
            .with_device(|device| upload::<text::Layer<P>>(host, device).map_err(load_error_to_io))
    }
}

/// Prompt metadata uploaded at the explicit preparation boundary.
pub(crate) struct Prepared(Arc<request::Request>);

/// Encoded device rows retaining final readers and any final streamed layer until drained.
pub(crate) struct Output {
    flight: Flight<(
        Vec<HbmBuffer>,
        Arc<request::Request>,
        Option<text::Layer<P, Hbm>>,
    )>,
    rows: usize,
}

impl Output {
    pub(crate) async fn wait(&self) -> io::Result<()> {
        self.flight.wait().await
    }

    pub(crate) async fn finish(self) -> io::Result<Vec<HbmBuffer>> {
        let Self { flight, rows } = self;
        let chunks = flight.finish().await?;
        let row_bytes = text::Hidden::SIZE * size_of::<bf16>();
        (0..rows)
            .map(|at| {
                let start = at * row_bytes;
                chunks[0]
                    .alias(start..start + row_bytes)
                    .map_err(io::Error::other)
            })
            .collect()
    }
}
