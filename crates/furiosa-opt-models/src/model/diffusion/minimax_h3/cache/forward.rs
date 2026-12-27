//! TeaCache launch sequencing with accepted readers and their storage retained through completion.

use super::super::flight;
use super::{
    Denoiser, Flight, Hidden, Retained, Statistics, Workspace,
    denoiser::{self, BlockSlots, CHAIN, EmbeddingSlots, HeadSlots, Sample},
    kernel, rows,
};
use crate::Error;
use crate::model::{
    diffusion::{Completion, block_on},
    forward,
};
use crate::tensor::alias;
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Chips;
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

impl<
    R: AxisName + Send + Sync,
    K: AxisName + Send + Sync,
    T: AxisName + Send + Sync,
    A: AxisName + Send + Sync,
    V: AxisName + Send + Sync,
> Denoiser<R, K, T, A, V>
{
    /// Invoke the host decision exactly once after the probe's readers finish. A first call
    /// always computes. The caller removes `previous` from its memo before this call: only a
    /// successful host conversion publishes retained rows again. Every reader has ended by return.
    pub(in crate::model::diffusion::minimax_h3) async fn forward_cached<
        F: FnMut(Option<Statistics>) -> Result<bool, Error> + Send,
    >(
        &self,
        device: &mut Device,
        state: Arc<denoiser::State<R, K, T, A, V>>,
        previous: Option<Arc<Retained<R>>>,
        sample: Sample<A, V>,
        mut decide: F,
    ) -> Result<(Vec<HbmBuffer>, Arc<Retained<R>>), Error> {
        sample.ready().await?;
        state
            .text
            .rows
            .ready()
            .await
            .map_err(Error::device("denoiser"))?;

        let has_previous = previous.is_some();
        let cache = match previous {
            Some(cache) => cache,
            None => Arc::new(Retained::<R>::allocate(device)?),
        };
        let workspace = Workspace::allocate(device, state, Arc::clone(&cache), sample)?;
        // One embedding, the way into the blocks, probe, optional L1, the block chain, residual,
        // probe copy and two head-output records. The flight owns the cache even if this future is
        // dropped.
        let mut flight = Flight::new(workspace, CHAIN + 8);

        self.submit_embeddings(device, &mut flight, |work| EmbeddingSlots {
            state: work.state.as_ref(),
            sample: &work.sample,
            output: &mut work.embedded,
            time: &mut work.time,
        })?;

        self.submit_entry(device, &mut flight, |work| BlockSlots {
            state: work.state.as_ref(),
            input: &work.embedded,
            time: &work.time,
            output: &mut work.hidden[0],
        })?;
        let probe_done = self.submit_probe(device, &mut flight, |work| BlockSlots {
            state: work.state.as_ref(),
            input: &work.hidden[0],
            time: &work.time,
            output: &mut work.probe,
        })?;

        let statistics = if has_previous {
            // This stateless module has no weight tree, so it launches without a borrowed model.
            let totals_done = {
                let work = flight.held_mut();
                let probe: Hidden<R> = alias(&work.probe, ..)?;
                let previous: Hidden<R> = alias(&work.cache.probe, ..)?;
                let accepted = Arc::new(
                    launch(
                        forward,
                        (
                            &mut *device,
                            &kernel::L1,
                            ((&probe, &previous), &work.state.request.inputs),
                        ),
                    )
                    .output(&mut work.totals)
                    .submit()
                    .accepted()
                    .map(Completion::new)
                    .map_err(Error::device("denoiser"))?,
                );
                flight.submitted(Arc::clone(&accepted));
                accepted
            };
            // End the device reader before either downloading totals or overwriting the
            // previous probe. The flight keeps the totals and both row owners throughout DMA.
            totals_done.ended().await.map_err(flight::failed)?;
            let work = flight.held_mut();
            let distance = block_on(
                work.totals
                    .0
                    .to_host::<m![{ Chips }, 1 # 8]>(&mut device.pdma)
                    .into_future(),
            )
            .map_err(Error::device("denoiser"))?
            .into_vec();
            let norm = block_on(
                work.totals
                    .1
                    .to_host::<m![{ Chips }, 1 # 8]>(&mut device.pdma)
                    .into_future(),
            )
            .map_err(Error::device("denoiser"))?
            .into_vec();
            Some(Statistics {
                distance: std::array::from_fn(|chip| distance[chip * 8]),
                norm: std::array::from_fn(|chip| norm[chip * 8]),
            })
        } else {
            // Fresh retained storage has no readable probe or residual yet.
            probe_done.ended().await.map_err(flight::failed)?;
            None
        };
        let requested_compute = decide(statistics)?;
        let compute = !has_previous || requested_compute;

        let final_slot = if compute {
            self.submit_blocks(device, &mut flight, |at, work| {
                let [even, odd] = &mut work.hidden;
                let (input, output) = if at % 2 == 0 {
                    (&*even, odd)
                } else {
                    (&*odd, even)
                };
                BlockSlots {
                    state: work.state.as_ref(),
                    input,
                    time: &work.time,
                    output,
                }
            })?;
            let work = flight.held_mut();
            let result: Hidden<R> = alias(&work.hidden[CHAIN % 2], ..)?;
            let embedded: Hidden<R> = alias(&work.embedded, ..)?;
            let mut residual: Hidden<R> = alias(&work.cache.residual, ..)?;
            let accepted = Arc::new(
                launch(
                    crate::model::forward,
                    (
                        &mut *device,
                        &rows::Subtract,
                        ((&result, &embedded), &work.state.request.inputs),
                    ),
                )
                .output(&mut residual)
                .submit()
                .accepted()
                .map(Completion::new)
                .map_err(Error::device("denoiser"))?,
            );
            flight.submitted(accepted);
            CHAIN % 2
        } else {
            // This branch is reachable only with a completed previous residual.
            let work = flight.held_mut();
            let embedded: Hidden<R> = alias(&work.embedded, ..)?;
            let residual: Hidden<R> = alias(&work.cache.residual, ..)?;
            let mut output: Hidden<R> = alias(&work.hidden[0], ..)?;
            let accepted = Arc::new(
                launch(
                    crate::model::forward,
                    (
                        &mut *device,
                        &rows::Add,
                        ((&embedded, &residual), &work.state.request.inputs),
                    ),
                )
                .output(&mut output)
                .submit()
                .accepted()
                .map(Completion::new)
                .map_err(Error::device("denoiser"))?,
            );
            flight.submitted(accepted);
            0
        };

        {
            let work = flight.held_mut();
            let probe: Hidden<R> = alias(&work.probe, ..)?;
            let mut retained: Hidden<R> = alias(&work.cache.probe, ..)?;
            let accepted = Arc::new(
                launch(
                    crate::model::forward,
                    (
                        &mut *device,
                        &rows::Copy,
                        (&probe, &work.state.request.inputs, &mut retained),
                    ),
                )
                .output(&mut ())
                .submit()
                .accepted()
                .map(Completion::new)
                .map_err(Error::device("denoiser"))?,
            );
            flight.submitted(accepted);
        }

        self.submit_heads(device, &mut flight, |work| HeadSlots {
            state: work.state.as_ref(),
            input: &work.hidden[final_slot],
            time: &work.time,
            video: &mut work.velocities.0,
            audio: &mut work.velocities.1,
        })?;
        Ok((flight.finish().await?, cache))
    }
}
