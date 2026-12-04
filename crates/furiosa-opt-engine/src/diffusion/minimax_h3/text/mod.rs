//! Four-chip text encoding through independently resident layers of one retained weight tree.

use super::flight::Flight;
use crate::residency::{Cells, Resident, SharedDevice, block_on};
use furiosa_opt_models::models::decoder::attention::Head;
use furiosa_opt_models::models::diffusion::minimax_h3::{
    embeddings::Chips, packing::DEFAULT_MAX_TEXT, text,
};
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_models::tensor::parallel::Parallel;
use furiosa_opt_std::prelude::*;
use std::{io, sync::Arc};

use budget::Fit;
pub(crate) use budget::Limits;
use text::launch::{Causal, Chunk, ChunkRows, Coordinates, HiddenChunk, RotationTable, Tokens};
pub(crate) use weights::Weights;

mod budget;
mod kernel;
mod request;
mod weights;

type P = Parallel<4>;

/// The embedding and layers retain their shared parameter cells. Construction
/// measures actual allocation costs before selecting the prefix; no payload estimate decides fit.
pub(crate) struct Encoder {
    embedding: Resident<text::Embedding>,
    rotation: RotationTable,
    causal: Causal,
    layers: [Resident<text::Layer>; text::LAYERS],
    device: SharedDevice,
    capacity: usize,
    fit: Fit,
}

impl Encoder {
    /// Retain and pin prepared sources once. The pipeline loads its resident weights and primes
    /// its other compiled entries first; `limits.beside` reserves their transient request storage.
    /// Encoder entries are primed before measuring free memory, so their persistent allocations
    /// cannot be mistaken for space available to resident layers.
    pub(crate) async fn from_prepared(
        weights: Weights,
        device: SharedDevice,
        limits: Limits,
    ) -> io::Result<Self> {
        let Weights {
            body,
            positions,
            capacity,
        } = weights;
        let owner = Resident::<(text::Body, text::position::Positions)>::new((body, positions));
        let embedding = owner.part::<text::Embedding>("embedding", |tree| &tree.0.embedding.0);
        let positions = owner.part::<text::position::Positions>("positions", |tree| &tree.1);
        let layers: [_; text::LAYERS] = std::array::from_fn(|at| {
            owner.part::<text::Layer>(&format!("layers.{at}"), |tree| &tree.0.body.layers[at])
        });
        owner.pin()?;
        device.with_device(|device| {
            Loadable::<(&mut Device, &kernel::Embed<'_, '_>, (), &mut (), &Tokens)>::load(
                kernel::embedding,
                device,
            )
            .map_err(io::Error::other)?;
            Loadable::<(
                &mut Device,
                &kernel::PrepareRotation<'_, '_>,
                (),
                &mut (),
                &Coordinates,
            )>::load(kernel::rotation, device)
            .map_err(io::Error::other)?;
            Loadable::<(
                &mut Device,
                &kernel::Layer<'_, '_>,
                &Chunk,
                &mut (),
                HiddenChunk,
            )>::load(kernel::layer, device)
            .map_err(io::Error::other)?;
            Ok(())
        })?;
        let available = || device.with_device(|device| Ok(device.memory().usage().available));
        let start = available()?;
        let mask = Causal::mask();
        let causal = device.with_device(|device| {
            let diagonal =
                block_on(mask.to_hbm(&mut device.pdma).into_future()).map_err(io::Error::other)?;
            Ok(Causal::new(diagonal))
        })?;
        device.upload(&embedding)?;
        // Each admission is awaited outside the shared device context lock.
        device.admit(&embedding)?.landed().await?;
        let rotation = prepare_rotation(&device, &positions).await?;
        positions.to_host()?;
        let embedded = available()?;
        device.upload(&layers[0])?;
        device.admit(&layers[0])?.landed().await?;
        let layered = available()?;
        // Capacity admission reserves the same request layout and indirect-address storage.
        // No fabricated prompt or numerical layer execution is needed.
        let request_bytes =
            device.with_device(|device| request::workspace_bytes(device, capacity))?;
        let fixed = start
            .checked_sub(embedded)
            .ok_or_else(|| io::Error::other("encoder fixed allocation accounting changed"))?;
        let layer = embedded
            .checked_sub(layered)
            .ok_or_else(|| io::Error::other("encoder layer allocation accounting changed"))?;
        let fit = Fit::measured(limits, start, fixed, layer, request_bytes, layers.len())?;
        for layer in &layers[..fit.resident] {
            device.upload(layer)?;
            device.admit(layer)?.landed().await?;
        }
        if fit.resident == 0 {
            layers[0].to_host()?;
        }
        Ok(Self {
            embedding,
            rotation,
            causal,
            layers,
            device,
            capacity,
            fit,
        })
    }

    /// Check the actual formatted prompt and upload its IDs and work bounds.
    /// Device execution consumes these operands without another prompt transfer.
    pub(crate) fn prepare(&self, tokens: &[i32]) -> io::Result<Prepared> {
        let prepared = request::Prepared::new(tokens, self.capacity)?;
        let request = Arc::new(self.device.with_device(|device| {
            // This initial transfer has no kernel readers yet. No dependent kernel or weight
            // completion is waited under this lock.
            block_on(request::Request::upload(device, prepared))
        })?);
        Ok(Prepared(request))
    }

    /// Consume uploaded prompt operands. The last flight and eviction window belong to the
    /// result, so a wait observes readiness without releasing the pipeline's request lease.
    pub(crate) async fn encode(self: &Arc<Self>, prepared: Prepared) -> io::Result<Output> {
        let request = prepared.0;
        let window = Window::new(Arc::clone(self));
        if self.fit.resident == 0 {
            self.device.upload(&self.layers[0])?;
        }
        let ready = self.device.admit(&self.embedding)?.landed().await?;
        let mut flight = Flight::new(Arc::clone(&request), 1);
        self.device.launch(ready, |launches, embedding| {
            let (output, work) = launches.forward_tracked(
                kernel::Embed(embedding),
                kernel::embedding,
                (),
                &mut (),
                request.chunk().tokens(),
            )?;
            flight.accepted(output.into_buffer(), work);
            Ok(())
        })?;
        let mut rows = flight.finish().await?;
        for (at, layer) in self.layers.iter().enumerate() {
            // At most the preceding/current/next streamed layer is resident. Prefetch precedes
            // waiting for the current layer's own upload and the shared input's readiness.
            if at + 1 >= self.fit.resident && at + 1 < text::LAYERS {
                self.device.upload(&self.layers[at + 1])?;
            }
            let ready = self.device.admit(layer)?.landed().await?;
            let input: HiddenChunk = alias(&rows[0], ..)?;
            input.ready().await.map_err(io::Error::other)?;
            let mut flight = Flight::new((rows, Arc::clone(&request)), 1);
            self.device.launch(ready, |launches, layer| {
                let (output, work) = launches.forward_tracked(
                    kernel::Layer {
                        layer,
                        rotation: &self.rotation,
                        causal: &self.causal,
                    },
                    kernel::layer,
                    request.chunk(),
                    &mut (),
                    input,
                )?;
                flight.accepted(output.into_buffer(), work);
                Ok(())
            })?;
            if at > self.fit.resident {
                self.layers[at - 1].to_host()?;
            }
            if at + 1 == text::LAYERS {
                return Ok(Output {
                    flight,
                    window,
                    rows: request.rows(),
                });
            }
            rows = flight.finish().await?;
        }
        unreachable!("the encoder contains layers")
    }
}

async fn prepare_rotation(
    device: &SharedDevice,
    positions: &Resident<text::position::Positions>,
) -> io::Result<RotationTable> {
    device.upload(positions)?;
    let ready = device.admit(positions)?.landed().await?;
    let coordinates: Coordinates = device.with_device(|device| {
        let rows = (0..Chips::SIZE).flat_map(|_| {
            (0..ChunkRows::SIZE).flat_map(|row| std::iter::repeat_n(row as f32, Head::SIZE))
        });
        block_on(
            HostTensor::<f32, m![{ Chips }, { m![ChunkRows, Head] }]>::from_vec(rows)
                .to_hbm(&mut device.pdma)
                .into_future(),
        )
        .map_err(io::Error::other)
    })?;
    let mut flight = Flight::new((coordinates, None), 1);
    device.launch(ready, |launches, positions| {
        let (coordinates, result) = flight.held_mut();
        let (rotation, work) = launches.forward_tracked(
            kernel::PrepareRotation(positions),
            kernel::rotation,
            (),
            &mut (),
            &*coordinates,
        )?;
        *result = Some(rotation);
        flight.submitted(work);
        Ok(())
    })?;
    flight.wait().await?;
    Ok(flight
        .held_mut()
        .1
        .take()
        .expect("rotation launch submitted"))
}

/// Prompt metadata uploaded at the explicit preparation boundary.
pub(crate) struct Prepared(Arc<request::Request>);

/// Device rows plus their final readers and streamed-weight retirement. Field order drains
/// readers before the eviction window is dropped, including a partially read result.
pub(crate) struct Output {
    flight: Flight<(Vec<HbmBuffer>, Arc<request::Request>)>,
    window: Window,
    rows: usize,
}

impl Output {
    pub(crate) async fn wait(&self) -> io::Result<()> {
        self.flight.wait().await
    }

    pub(crate) async fn finish(self) -> io::Result<Vec<HbmBuffer>> {
        let Self {
            flight,
            mut window,
            rows,
        } = self;
        let chunks = flight.finish().await?;
        let row_bytes = text::Hidden::SIZE * size_of::<bf16>();
        let rows = (0..rows)
            .map(|at| {
                let start = at * row_bytes;
                chunks[0]
                    .alias(start..start + row_bytes)
                    .map_err(io::Error::other)
            })
            .collect::<io::Result<Vec<_>>>()?;
        if window.owner.fit.resident < text::LAYERS {
            window.owner.layers[text::LAYERS - 1].to_host()?;
        }
        window.finished = true;
        Ok(rows)
    }
}

/// On cancellation or partial failure, retire all possibly prefetched copies. The owner keeps
/// resident cells alive; declare this guard before a Flight so reader cleanup runs first.
struct Window {
    owner: Arc<Encoder>,
    finished: bool,
}

impl Window {
    fn new(owner: Arc<Encoder>) -> Self {
        Self {
            owner,
            finished: false,
        }
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        if !self.finished {
            for layer in &self.owner.layers[self.owner.fit.resident..] {
                let _ = layer.to_host();
            }
        }
    }
}
