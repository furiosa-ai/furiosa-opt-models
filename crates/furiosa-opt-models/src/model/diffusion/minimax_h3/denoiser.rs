//! Denoising stages for uncached and TeaCache steps, with bounded accepted work.

use super::{
    cache, condition,
    flight::{self, Flight},
    request,
};
use crate::Error;
use crate::checkpoint::{borrow, download};
use crate::model::{diffusion::Completion, forward};
use crate::tensor::{Staged, alias};
use furiosa_opt_kernels::Optimized;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    denoiser::{self as model, DEPTH, launch as kernel},
    embeddings::{Chips, Latent, Patch, Width},
    joint::{
        BlockWeights, EmbeddedTimeHbm, Enter, HIDDEN_BYTES, HiddenHbm, Leave, PackedHbm, Probe,
        Request, TimeHbm,
    },
};
use furiosa_opt_kernels::tensor::axis::Rows;
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

pub(super) type Times = HbmTensor<f32, Chips, m![{ Symbol<Rows<64>> }, 1 # 8]>;
pub(super) type Video<V> = HbmTensor<f32, Chips, m![V, Patch]>;
pub(super) type Audio<A> = HbmTensor<f32, Chips, m![A, Latent]>;

/// Uploaded timesteps and noisy media rows of one denoising step.
pub(super) struct Sample<A: AxisName, V: AxisName> {
    pub(super) times: Times,
    pub(super) video: Video<V>,
    pub(super) audio: Audio<A>,
}

impl<A: AxisName, V: AxisName> Sample<A, V> {
    pub(super) fn alloc(device: &Device) -> Result<Self, Error> {
        Ok(Self {
            times: Times::alloc(device).map_err(Error::device("denoiser"))?,
            video: Video::<V>::alloc(device).map_err(Error::device("denoiser"))?,
            audio: Audio::<A>::alloc(device).map_err(Error::device("denoiser"))?,
        })
    }

    /// Waits for the uploads of every operand.
    pub(super) async fn ready(&self) -> Result<(), Error> {
        self.times
            .ready()
            .await
            .map_err(Error::device("denoiser"))?;
        self.video
            .ready()
            .await
            .map_err(Error::device("denoiser"))?;
        self.audio.ready().await.map_err(Error::device("denoiser"))
    }
}

/// Conditioning and numerical metadata retained together for repeated denoising steps.
/// Construction rejects different request geometry before any numerical launch.
pub(super) struct State<R: AxisName, K: AxisName, T: AxisName, A, V> {
    pub(super) request: request::Request<R, K, T, A, V>,
    pub(super) text: condition::Text<T>,
}

impl<R: AxisName, K: AxisName, T: AxisName, A, V> State<R, K, T, A, V> {
    pub(super) fn new(
        request: request::Request<R, K, T, A, V>,
        text: condition::Text<T>,
    ) -> Result<Self, Error> {
        if request.plan != text.plan {
            return Err(Error::InvalidInput(
                "conditioned text geometry differs from the denoising request".into(),
            ));
        }
        Ok(Self { request, text })
    }
}

pub(super) struct Denoiser<R, K, T, A, V> {
    model: Arc<model::Denoiser<Hbm>>,
    shape: std::marker::PhantomData<(R, K, T, A, V)>,
}

type Hidden<R> = HbmTensor<bf16, Chips, m![R, Width]>;

/// Launches of the block chain: every block, then the one that returns its rows.
pub(super) const CHAIN: usize = DEPTH + 1;

/// The blocks' rows in the front of a slot, which holds the packed rows' larger capacity.
fn grouped(slot: &HbmBuffer) -> Result<HiddenHbm, Error> {
    Ok(alias(slot, ..HIDDEN_BYTES)?)
}

/// Caller-owned timesteps, embedded and then activated for the blocks, kept live by the step's
/// workspace.
pub(super) struct TimeBuffer {
    embedded: HbmBuffer,
    active: HbmBuffer,
}

impl TimeBuffer {
    /// Allocate FP32 storage for the two embedded timesteps on the pipeline's chips.
    pub(super) fn allocate(device: &mut Device) -> Result<Self, Error> {
        Ok(Self {
            embedded: kernel::EmbeddedTime::alloc(device)
                .map_err(Error::device("denoiser"))?
                .into_buffer(),
            active: TimeHbm::alloc(device)
                .map_err(Error::device("denoiser"))?
                .into_buffer(),
        })
    }
}

/// Borrowed operands and destinations for the embedding launch.
pub(super) struct EmbeddingSlots<'a, S, A: AxisName, V: AxisName> {
    /// Request metadata and conditioned text retained by the flight.
    pub(super) state: &'a S,
    /// Timesteps and media rows to project into the hidden representation.
    pub(super) sample: &'a Sample<A, V>,
    /// Destination for the joined text, audio and video hidden rows.
    pub(super) output: &'a mut HbmBuffer,
    /// Destination for the two embedded timesteps shared by blocks and heads.
    pub(super) time: &'a mut TimeBuffer,
}

/// Borrowed row slots for one launch over the blocks' rows.
pub(super) struct BlockSlots<'a, S> {
    /// Request metadata retained by the flight.
    pub(super) state: &'a S,
    /// Hidden rows read by this launch.
    pub(super) input: &'a HbmBuffer,
    /// Timesteps that [`Denoiser::submit_entry`] activates and every block reads.
    pub(super) time: &'a TimeBuffer,
    /// Separate hidden-row destination reused by the ordered block chain.
    pub(super) output: &'a mut HbmBuffer,
}

/// Borrowed final rows and media destinations for the heads launch.
pub(super) struct HeadSlots<'a, S> {
    /// Request metadata retained by the flight.
    pub(super) state: &'a S,
    /// Final hidden rows selected by the computed or cached path.
    pub(super) input: &'a HbmBuffer,
    /// Embedded timesteps shared with the block chain.
    pub(super) time: &'a TimeBuffer,
    /// Destination for video velocities.
    pub(super) video: &'a mut HbmBuffer,
    /// Destination for audio velocities.
    pub(super) audio: &'a mut HbmBuffer,
}

impl<
    R: AxisName + Send + Sync,
    K: AxisName + Send + Sync,
    T: AxisName + Send + Sync,
    A: AxisName + Send + Sync,
    V: AxisName + Send + Sync,
> Denoiser<R, K, T, A, V>
{
    /// Primes common and TeaCache denoising entries on `device` for already uploaded weights.
    pub(super) fn new(
        model: Arc<model::Denoiser<Hbm>>,
        device: &mut Device,
    ) -> Result<Self, Error> {
        Loadable::<(
            &mut Device,
            &kernel::Embed<'_, '_>,
            (
                (&Times, (&Video<V>, &Audio<A>), &Hidden<T>),
                &request::Inputs<R, K, T, A, V>,
            ),
        )>::load(forward, device)
        .map_err(Error::device("denoiser"))?;
        Loadable::<(
            &mut Device,
            &Optimized<Enter>,
            (&Request, &PackedHbm, &EmbeddedTimeHbm),
        )>::load(forward, device)
        .map_err(Error::device("denoiser"))?;
        Loadable::<(
            &mut Device,
            &Optimized<Probe<&BlockWeights>>,
            (&Request, &HiddenHbm, &TimeHbm),
        )>::load(forward, device)
        .map_err(Error::device("denoiser"))?;
        Loadable::<(
            &mut Device,
            &Optimized<&BlockWeights>,
            (&Request, &HiddenHbm, &TimeHbm),
        )>::load(forward, device)
        .map_err(Error::device("denoiser"))?;
        Loadable::<(&mut Device, &Optimized<Leave>, (&Request, &HiddenHbm))>::load(forward, device)
            .map_err(Error::device("denoiser"))?;
        Loadable::<(
            &mut Device,
            &kernel::Heads<'_, '_>,
            (
                (&Hidden<R>, &kernel::EmbeddedTime),
                &request::Inputs<R, K, T, A, V>,
            ),
        )>::load(forward, device)
        .map_err(Error::device("denoiser"))?;
        cache::prime::<R, K, T, A, V>(device)?;
        Ok(Self {
            model,
            shape: std::marker::PhantomData,
        })
    }

    /// Queue embeddings, all blocks in order and heads through two caller-owned
    /// local row slots. Ordered launches reuse those slots; no shared returned intermediate or
    /// host wait is inserted between blocks. The flight drains every accepted reader before
    /// releasing the workspace on success, partial submission failure or cancellation. Returns
    /// the completed video rows, then the audio rows.
    pub(super) async fn forward(
        &self,
        device: &mut Device,
        state: Arc<State<R, K, T, A, V>>,
        sample: Sample<A, V>,
    ) -> Result<Vec<HbmBuffer>, Error> {
        sample.ready().await?;
        state
            .text
            .rows
            .ready()
            .await
            .map_err(Error::device("denoiser"))?;
        let workspace = Workspace::allocate(device, state, sample)?;
        // One embedding, the way into the blocks, their chain and one completion retained with each
        // of two head outputs.
        let mut flight = Flight::new(workspace, CHAIN + 4);
        self.submit_embeddings(device, &mut flight, |work| EmbeddingSlots {
            state: work.state.as_ref(),
            sample: &work.sample,
            output: &mut work.hidden[0],
            time: &mut work.time,
        })?;
        self.submit_entry(device, &mut flight, |work| {
            let [packed, grouped] = &mut work.hidden;
            BlockSlots {
                state: work.state.as_ref(),
                input: packed,
                time: &work.time,
                output: grouped,
            }
        })?;
        self.submit_blocks(device, &mut flight, |at, work| {
            let [even, odd] = &mut work.hidden;
            let (input, output) = if at % 2 == 0 {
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
        self.submit_heads(device, &mut flight, |work| HeadSlots {
            state: work.state.as_ref(),
            input: &work.hidden[(CHAIN - 1) % 2],
            time: &work.time,
            video: &mut work.velocities.0,
            audio: &mut work.velocities.1,
        })?;
        flight.finish().await
    }

    /// Downloads the denoiser's weights into host memory.
    pub(super) fn to_host(&self, device: &mut Device) -> Result<model::Denoiser<Staged>, Error> {
        download::<model::Denoiser>(&self.model, device)
    }

    /// Submit embeddings into joined rows and timestep slots before the block chain.
    pub(super) fn submit_embeddings<W>(
        &self,
        device: &mut Device,
        flight: &mut Flight<W>,
        slots: impl for<'a> FnOnce(&'a mut W) -> EmbeddingSlots<'a, State<R, K, T, A, V>, A, V>,
    ) -> Result<(), Error> {
        let model = borrow::<model::Embeddings>(&self.model.embeddings);
        let accepted = {
            let EmbeddingSlots {
                state,
                sample,
                output: hidden,
                time,
            } = slots(flight.held_mut());
            let mut output: (Hidden<R>, kernel::EmbeddedTime) =
                (alias(hidden, ..)?, alias(&time.embedded, ..)?);
            flight::submit_into(
                device,
                kernel::Embed { model: &model },
                forward,
                (
                    (
                        &sample.times,
                        (&sample.video, &sample.audio),
                        &state.text.rows,
                    ),
                    &state.request.inputs,
                ),
                &mut output,
            )?
        };
        flight.submitted(accepted);
        Ok(())
    }

    /// Regroup packed rows for the blocks and activate the step's timesteps for them.
    pub(super) fn submit_entry<W>(
        &self,
        device: &mut Device,
        flight: &mut Flight<W>,
        slots: impl for<'a> FnOnce(&'a mut W) -> BlockSlots<'a, State<R, K, T, A, V>>,
    ) -> Result<(), Error> {
        let accepted = {
            let BlockSlots {
                state,
                input,
                time,
                output,
            } = slots(flight.held_mut());
            let input: PackedHbm = alias(input, ..)?;
            let embedded: EmbeddedTimeHbm = alias(&time.embedded, ..)?;
            let mut output: (HiddenHbm, TimeHbm) = (grouped(output)?, alias(&time.active, ..)?);
            launch(
                forward,
                (
                    &mut *device,
                    &Optimized(Enter),
                    (&state.request.joint, &input, &embedded),
                ),
            )
            .output(&mut output)
            .submit()
            .accepted()
            .map(Completion::new)
            .map_err(Error::device("denoiser"))?
        };
        flight.submitted(Arc::new(accepted));
        Ok(())
    }

    /// Submit the probe a cached step compares: the rows the first block attends, returned packed.
    pub(super) fn submit_probe<W>(
        &self,
        device: &mut Device,
        flight: &mut Flight<W>,
        slots: impl for<'a> FnOnce(&'a mut W) -> BlockSlots<'a, State<R, K, T, A, V>>,
    ) -> Result<Arc<Completion>, Error> {
        let accepted = {
            let BlockSlots {
                state,
                input,
                time,
                output,
            } = slots(flight.held_mut());
            let weights = &self.model.blocks.layers[0];
            let input = grouped(input)?;
            let time: TimeHbm = alias(&time.active, ..)?;
            let mut output: PackedHbm = alias(output, ..)?;
            launch(
                forward,
                (
                    &mut *device,
                    &Optimized(Probe(weights)),
                    (&state.request.joint, &input, &time),
                ),
            )
            .output(&mut output)
            .submit()
            .accepted()
            .map(Completion::new)
            .map_err(Error::device("denoiser"))?
        };
        let accepted = Arc::new(accepted);
        flight.submitted(Arc::clone(&accepted));
        Ok(accepted)
    }

    /// Submit the chain in order using its selected input, time and output slots: every block over
    /// regrouped rows, then the launch that packs the last one's.
    pub(super) fn submit_blocks<W>(
        &self,
        device: &mut Device,
        flight: &mut Flight<W>,
        mut slots: impl for<'a> FnMut(usize, &'a mut W) -> BlockSlots<'a, State<R, K, T, A, V>>,
    ) -> Result<(), Error> {
        for at in 0..CHAIN {
            let accepted = {
                let BlockSlots {
                    state,
                    input,
                    time,
                    output,
                } = slots(at, flight.held_mut());
                let request = &state.request.joint;
                let input = grouped(input)?;
                if let Some(weights) = self.model.blocks.layers.get(at) {
                    let time: TimeHbm = alias(&time.active, ..)?;
                    let mut output = grouped(output)?;
                    launch(
                        forward,
                        (&mut *device, &Optimized(weights), (request, &input, &time)),
                    )
                    .output(&mut output)
                    .submit()
                    .accepted()
                } else {
                    let mut output: PackedHbm = alias(output, ..)?;
                    launch(
                        forward,
                        (&mut *device, &Optimized(Leave), (request, &input)),
                    )
                    .output(&mut output)
                    .submit()
                    .accepted()
                }
                .map(Completion::new)
                .map_err(Error::device("denoiser"))?
            };
            flight.submitted(Arc::new(accepted));
        }
        Ok(())
    }

    /// Submit media heads from the selected final rows and retain both velocity outputs.
    pub(super) fn submit_heads<W>(
        &self,
        device: &mut Device,
        flight: &mut Flight<W>,
        slots: impl for<'a> FnOnce(&'a mut W) -> HeadSlots<'a, State<R, K, T, A, V>>,
    ) -> Result<(), Error> {
        let model = borrow::<model::Heads>(&self.model.heads);
        let (video, audio, accepted) = {
            let HeadSlots {
                state,
                input,
                time,
                video,
                audio,
            } = slots(flight.held_mut());
            let input: Hidden<R> = alias(input, ..)?;
            let time: kernel::EmbeddedTime = alias(&time.embedded, ..)?;
            let mut output: (Video<V>, Audio<A>) = (alias(video, ..)?, alias(audio, ..)?);
            let accepted = flight::submit_into(
                device,
                kernel::Heads {
                    model: model.readout(),
                },
                forward,
                ((&input, &time), &state.request.inputs),
                &mut output,
            )?;
            (output.0.into_buffer(), output.1.into_buffer(), accepted)
        };
        flight.accepted(video, Arc::clone(&accepted));
        flight.accepted(audio, accepted);
        Ok(())
    }

    /// Measure call storage beside the separately retained request state. Allocate the same
    /// sample, row ring, time embedding and output types as `forward`, without launching them.
    pub(super) fn workspace_bytes(
        &self,
        device: &mut Device,
        state: &Arc<State<R, K, T, A, V>>,
    ) -> Result<usize, Error> {
        super::memory::measure(device, |device| {
            let sample = Sample::alloc(device)?;
            Workspace::allocate(device, Arc::clone(state), sample)
        })
    }
}

/// Own all step buffers and request state while individual launches borrow typed aliases.
/// The flight retains this workspace until every accepted reader has finished.
struct Workspace<R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName> {
    state: Arc<State<R, K, T, A, V>>,
    sample: Sample<A, V>,
    hidden: [HbmBuffer; 2],
    time: TimeBuffer,
    velocities: (HbmBuffer, HbmBuffer),
}

impl<R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName> Workspace<R, K, T, A, V> {
    fn allocate(
        device: &mut Device,
        state: Arc<State<R, K, T, A, V>>,
        sample: Sample<A, V>,
    ) -> Result<Self, Error> {
        let row = || {
            Hidden::<R>::alloc(device)
                .map(HbmTensor::into_buffer)
                .map_err(Error::device("denoiser"))
        };
        Ok(Self {
            state,
            sample,
            hidden: [row()?, row()?],
            time: TimeBuffer::allocate(device)?,
            velocities: (
                Video::<V>::alloc(device)
                    .map_err(Error::device("denoiser"))?
                    .into_buffer(),
                Audio::<A>::alloc(device)
                    .map_err(Error::device("denoiser"))?
                    .into_buffer(),
            ),
        })
    }
}
