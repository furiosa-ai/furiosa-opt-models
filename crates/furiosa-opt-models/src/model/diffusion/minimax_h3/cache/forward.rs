//! TeaCache launch sequencing with accepted readers and their storage retained through completion.

use super::super::flight;
use super::{
    Denoiser, Flight, Hidden, Retained, Statistics, Workspace,
    denoiser::{self, Audio, BlockSlots, EmbeddingSlots, HeadSlots, Times, Video},
    kernel, rows, stage,
};
use crate::Error;
use crate::model::{
    diffusion::{Completion, block_on},
    forward,
};
use crate::tensor::alias;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{denoiser::DEPTH, embeddings::Chips};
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
    /// successful host conversion publishes retained rows again, after all readers have ended.
    pub(in crate::model::diffusion::minimax_h3) async fn forward_cached<
        F: FnMut(Option<Statistics>) -> Result<bool, Error> + Send,
    >(
        &self,
        state: Arc<denoiser::State<R, K, T, A, V>>,
        previous: Option<Arc<Retained<R>>>,
        times: Times,
        video: Video<V>,
        audio: Audio<A>,
        mut decide: F,
    ) -> Result<(Flight<Workspace<R, K, T, A, V>>, Arc<Retained<R>>), Error> {
        times.ready().await.map_err(Error::device("denoiser"))?;
        video.ready().await.map_err(Error::device("denoiser"))?;
        audio.ready().await.map_err(Error::device("denoiser"))?;
        state
            .text
            .rows
            .ready()
            .await
            .map_err(Error::device("denoiser"))?;

        let has_previous = previous.is_some();
        let cache = match previous {
            Some(cache) => cache,
            None => Arc::new(self.device().with_device(Retained::<R>::allocate)?),
        };
        let workspace = self.device().with_device(|device| {
            Workspace::allocate(device, state, Arc::clone(&cache), times, video, audio)
        })?;
        // One embedding, modulation, norm, optional L1, DEPTH blocks, residual, probe copy
        // and two head-output records. The flight owns the cache even if this future is dropped.
        let mut flight = Flight::new(workspace, DEPTH + 10);

        self.submit_embeddings(&mut flight, |work| EmbeddingSlots {
            state: work.state.as_ref(),
            timesteps: &work.times,
            video: &work.video,
            audio: &work.audio,
            output: &mut work.embedded,
            time: &mut work.time,
        })?;

        let probe_done = self.with_first_block(|device, first| {
            let accepted = {
                let work = flight.held_mut();
                let time: stage::EmbeddedTime = alias(work.time.buffer(), ..)?;
                flight::submit_into(
                    device,
                    kernel::Modulation {
                        model: &first.0.modulation.0,
                    },
                    forward,
                    (&time, &mut work.modulation),
                    &mut (),
                )?
            };
            flight.submitted(accepted);

            let accepted = {
                let work = flight.held_mut();
                let embedded: Hidden<R> = alias(&work.embedded, ..)?;
                let mut probe: Hidden<R> = alias(&work.probe, ..)?;
                flight::submit_into(
                    device,
                    kernel::Norm {
                        model: &first.0.norm.0,
                    },
                    forward,
                    (
                        (&embedded, &work.modulation.0.0),
                        &work.state.request.inputs,
                        &mut probe,
                    ),
                    &mut (),
                )?
            };
            flight.submitted(Arc::clone(&accepted));
            Ok(accepted)
        })?;

        let statistics = if has_previous {
            // These stateless modules have no weight tree. Launch directly on the already
            // bound device, and Flight records their completions before the lock is released.
            let totals_done = self.device().with_device(|device| {
                let work = flight.held_mut();
                let probe: Hidden<R> = alias(&work.probe, ..)?;
                let previous: Hidden<R> = alias(&work.cache.probe, ..)?;
                let accepted = Arc::new(
                    launch(
                        forward,
                        (
                            device,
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
                Ok(accepted)
            })?;
            // End the device reader before either downloading totals or overwriting the
            // previous probe. The flight keeps the totals and both row owners throughout DMA.
            totals_done.ended().await.map_err(flight::failed)?;
            Some(self.device().with_device(|device| {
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
                Ok(Statistics {
                    distance: std::array::from_fn(|chip| distance[chip * 8]),
                    norm: std::array::from_fn(|chip| norm[chip * 8]),
                })
            })?)
        } else {
            // Fresh retained storage has no readable probe or residual yet.
            probe_done.ended().await.map_err(flight::failed)?;
            None
        };
        let requested_compute = decide(statistics)?;
        let compute = !has_previous || requested_compute;

        let final_slot = if compute {
            self.submit_blocks(&mut flight, |at, work| {
                let [even, odd] = &mut work.hidden;
                let (input, output) = if at == 0 {
                    (&work.embedded, even)
                } else if at % 2 == 0 {
                    (&*odd, even)
                } else {
                    (&*even, odd)
                };
                BlockSlots {
                    state: work.state.as_ref(),
                    input,
                    time: &work.time,
                    output,
                }
            })?;
            self.device().with_device(|device| {
                let work = flight.held_mut();
                let result: Hidden<R> = alias(&work.hidden[(DEPTH - 1) % 2], ..)?;
                let embedded: Hidden<R> = alias(&work.embedded, ..)?;
                let mut residual: Hidden<R> = alias(&work.cache.residual, ..)?;
                let accepted = Arc::new(
                    launch(
                        crate::model::forward,
                        (
                            device,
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
                Ok(())
            })?;
            (DEPTH - 1) % 2
        } else {
            // This branch is reachable only with a completed previous residual.
            self.device().with_device(|device| {
                let work = flight.held_mut();
                let embedded: Hidden<R> = alias(&work.embedded, ..)?;
                let residual: Hidden<R> = alias(&work.cache.residual, ..)?;
                let mut output: Hidden<R> = alias(&work.hidden[0], ..)?;
                let accepted = Arc::new(
                    launch(
                        crate::model::forward,
                        (
                            device,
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
                Ok(())
            })?;
            0
        };

        self.device().with_device(|device| {
            let work = flight.held_mut();
            let probe: Hidden<R> = alias(&work.probe, ..)?;
            let mut retained: Hidden<R> = alias(&work.cache.probe, ..)?;
            let accepted = Arc::new(
                launch(
                    crate::model::forward,
                    (
                        device,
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
            Ok(())
        })?;

        self.submit_heads(&mut flight, |work| HeadSlots {
            state: work.state.as_ref(),
            input: &work.hidden[final_slot],
            time: &work.time,
            video: &mut work.velocities.0,
            audio: &mut work.velocities.1,
        })?;
        Ok((flight, cache))
    }
}
