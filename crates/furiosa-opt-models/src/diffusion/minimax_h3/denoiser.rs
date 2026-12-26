//! Denoising stages for uncached and TeaCache steps, with bounded accepted work.

use super::{
    cache, condition,
    flight::{self, Flight},
    kernel, request, weights,
};
use crate::Hbm;
use crate::checkpoint::borrow;
use crate::diffusion::{Completion, SharedDevice};
use crate::tensor::alias;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    denoiser::{self as model, DEPTH},
    embeddings::{Chips, Latent, Patch, Width},
    joint_v2::{
        BlockWeights, EmbeddedTimeHbm, HIDDEN_BYTES, HiddenHbm, PackedHbm, TimeHbm, h3_v2_enter,
        h3_v2_leave, h3_v2_prod,
    },
};
use furiosa_opt_kernels::tensor::axis::Rows;
use furiosa_opt_std::prelude::*;
use std::{io, sync::Arc};

pub(super) type Times = HbmTensor<f32, Chips, m![{ Symbol<Rows<64>> }, 1 # 8]>;
pub(super) type Video<V> = HbmTensor<f32, Chips, m![V, Patch]>;
pub(super) type Audio<A> = HbmTensor<f32, Chips, m![A, Latent]>;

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
    ) -> io::Result<Self> {
        if request.plan != text.plan {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "conditioned text geometry differs from the denoising request",
            ));
        }
        Ok(Self { request, text })
    }
}

pub(super) struct Denoiser<R, K, T, A, V> {
    model: Arc<weights::Denoiser>,
    joint: Vec<BlockWeights>,
    device: SharedDevice,
    shape: std::marker::PhantomData<(R, K, T, A, V)>,
}

type Hidden<R> = HbmTensor<bf16, Chips, m![R, Width]>;

/// Launches of the block chain: one regroups the rows for the blocks and one returns them.
pub(super) const CHAIN: usize = DEPTH + 2;

/// Caller-owned timesteps, embedded and then activated for the blocks, kept live by the step's
/// workspace.
pub(super) struct TimeBuffer {
    embedded: HbmBuffer,
    active: HbmBuffer,
}

impl TimeBuffer {
    /// Allocate FP32 storage for the two embedded timesteps on the pipeline's chips.
    pub(super) fn allocate(device: &mut Device) -> io::Result<Self> {
        Ok(Self {
            embedded: kernel::EmbeddedTime::alloc(device)
                .map_err(io::Error::other)?
                .into_buffer(),
            active: TimeHbm::alloc(device)
                .map_err(io::Error::other)?
                .into_buffer(),
        })
    }

    /// Borrow the embedded timesteps for a fresh per-launch typed alias.
    pub(super) fn buffer(&self) -> &HbmBuffer {
        &self.embedded
    }
}

/// Borrowed operands and destinations for the embedding launch.
pub(super) struct EmbeddingSlots<'a, S, A: AxisName, V: AxisName> {
    /// Request metadata and conditioned text retained by the flight.
    pub(super) state: &'a S,
    /// Unembedded video/audio timesteps supplied by the caller.
    pub(super) timesteps: &'a Times,
    /// Video sample rows to project into the hidden representation.
    pub(super) video: &'a Video<V>,
    /// Audio sample rows to project into the hidden representation.
    pub(super) audio: &'a Audio<A>,
    /// Destination for the joined text, audio and video hidden rows.
    pub(super) output: &'a mut HbmBuffer,
    /// Destination for the two embedded timesteps shared by blocks and heads.
    pub(super) time: &'a mut TimeBuffer,
}

/// Borrowed row slots for one launch of the chain, selected while the device lock is held.
pub(super) struct BlockSlots<'a, S> {
    /// Request metadata retained by the flight.
    pub(super) state: &'a S,
    /// Hidden rows read by this launch.
    pub(super) input: &'a HbmBuffer,
    /// Timesteps the chain activates once and every block reads.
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
        model: Arc<weights::Denoiser>,
        joint: Vec<BlockWeights>,
        device: SharedDevice,
    ) -> io::Result<Self> {
        device.with_device(|device| {
            Loadable::<(
                &mut Device,
                &kernel::Embed<'_, '_>,
                (
                    (&Times, (&Video<V>, &Audio<A>), &Hidden<T>),
                    &request::Inputs<R, K, T, A, V>,
                ),
            )>::load(kernel::embed, device)
            .map_err(io::Error::other)?;
            h3_v2_enter.load(device).map_err(io::Error::other)?;
            h3_v2_prod.load(device).map_err(io::Error::other)?;
            h3_v2_leave.load(device).map_err(io::Error::other)?;
            Loadable::<(
                &mut Device,
                &kernel::Heads<'_, '_>,
                (
                    (&Hidden<R>, &kernel::EmbeddedTime),
                    &request::Inputs<R, K, T, A, V>,
                ),
            )>::load(kernel::heads, device)
            .map_err(io::Error::other)?;
            cache::prime::<R, K, T, A, V>(device)
        })?;
        Ok(Self {
            model,
            joint,
            device,
            shape: std::marker::PhantomData,
        })
    }

    /// Queue embeddings, all blocks in order and heads through two caller-owned
    /// local row slots. Ordered launches reuse those slots; no shared returned intermediate or
    /// host wait is inserted between blocks. The flight drains every accepted reader before
    /// releasing the workspace on success, partial submission failure or cancellation.
    pub(super) async fn forward(
        &self,
        state: Arc<State<R, K, T, A, V>>,
        times: Times,
        video: Video<V>,
        audio: Audio<A>,
    ) -> io::Result<Flight<Workspace<R, K, T, A, V>>> {
        times.ready().await.map_err(io::Error::other)?;
        video.ready().await.map_err(io::Error::other)?;
        audio.ready().await.map_err(io::Error::other)?;
        state.text.rows.ready().await.map_err(io::Error::other)?;
        let workspace = self
            .device
            .with_device(|device| Workspace::allocate(device, state, times, video, audio))?;
        // One embedding, the block chain and one completion retained with each of two head outputs.
        let mut flight = Flight::new(workspace, CHAIN + 3);
        self.submit_embeddings(&mut flight, |work| EmbeddingSlots {
            state: work.state.as_ref(),
            timesteps: &work.times,
            video: &work.video,
            audio: &work.audio,
            output: &mut work.hidden[0],
            time: &mut work.time,
        })?;
        self.submit_blocks(&mut flight, |at, work| {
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
        self.submit_heads(&mut flight, |work| HeadSlots {
            state: work.state.as_ref(),
            input: &work.hidden[CHAIN % 2],
            time: &work.time,
            video: &mut work.velocities.0,
            audio: &mut work.velocities.1,
        })?;
        Ok(flight)
    }

    /// Borrow the bound device for TeaCache's stateless submissions and sizing.
    pub(super) fn device(&self) -> &SharedDevice {
        &self.device
    }

    /// Submit embeddings into joined rows and timestep slots before the block chain.
    pub(super) fn submit_embeddings<W>(
        &self,
        flight: &mut Flight<W>,
        slots: impl for<'a> FnOnce(&'a mut W) -> EmbeddingSlots<'a, State<R, K, T, A, V>, A, V>,
    ) -> io::Result<()> {
        self.device.with_device(|device| {
            let model = borrow::<model::Embeddings>(&self.model.embeddings);
            let accepted = {
                let EmbeddingSlots {
                    state,
                    timesteps,
                    video,
                    audio,
                    output: hidden,
                    time,
                } = slots(flight.held_mut());
                let mut output: (Hidden<R>, kernel::EmbeddedTime) =
                    (alias(hidden, ..)?, alias(time.buffer(), ..)?);
                flight::submit_into(
                    device,
                    kernel::Embed { model: &model },
                    kernel::embed,
                    (
                        (timesteps, (video, audio), &state.text.rows),
                        &state.request.inputs,
                    ),
                    &mut output,
                )?
            };
            flight.submitted(accepted);
            Ok(())
        })
    }

    /// Submit the chain in order using its selected input, time and output slots: the rows' way
    /// into the blocks' layout, all blocks, and the way back.
    pub(super) fn submit_blocks<W>(
        &self,
        flight: &mut Flight<W>,
        mut slots: impl for<'a> FnMut(usize, &'a mut W) -> BlockSlots<'a, State<R, K, T, A, V>>,
    ) -> io::Result<()> {
        // The blocks' rows take the front of a slot, which holds the packed rows' larger capacity.
        let grouped = |slot: &HbmBuffer| alias(slot, ..HIDDEN_BYTES);
        for at in 0..CHAIN {
            self.device.with_device(|device| {
                let accepted = {
                    let BlockSlots {
                        state,
                        input,
                        time,
                        output,
                    } = slots(at, flight.held_mut());
                    let request = &state.request.joint;
                    let submitted = if at == 0 {
                        let input: PackedHbm = alias(input, ..)?;
                        let embedded: EmbeddedTimeHbm = alias(&time.embedded, ..)?;
                        let mut output: (HiddenHbm, TimeHbm) =
                            (grouped(output)?, alias(&time.active, ..)?);
                        launch(h3_v2_enter, (device, request, &input, &embedded))
                            .output(&mut output)
                            .submit()
                            .accepted()
                    } else if let Some(weights) = self.joint.get(at - 1) {
                        let input: HiddenHbm = grouped(input)?;
                        let time: TimeHbm = alias(&time.active, ..)?;
                        let mut output: HiddenHbm = grouped(output)?;
                        launch(h3_v2_prod, (device, weights, request, &input, &time))
                            .output(&mut output)
                            .submit()
                            .accepted()
                    } else {
                        let input: HiddenHbm = grouped(input)?;
                        let mut output: PackedHbm = alias(output, ..)?;
                        launch(h3_v2_leave, (device, request, &input))
                            .output(&mut output)
                            .submit()
                            .accepted()
                    };
                    Arc::new(Completion::new(submitted.map_err(io::Error::other)?))
                };
                flight.submitted(accepted);
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Submit media heads from the selected final rows and retain both velocity outputs.
    pub(super) fn submit_heads<W>(
        &self,
        flight: &mut Flight<W>,
        slots: impl for<'a> FnOnce(&'a mut W) -> HeadSlots<'a, State<R, K, T, A, V>>,
    ) -> io::Result<()> {
        self.device.with_device(|device| {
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
                let time: kernel::EmbeddedTime = alias(time.buffer(), ..)?;
                let mut output: (Video<V>, Audio<A>) = (alias(video, ..)?, alias(audio, ..)?);
                let accepted = flight::submit_into(
                    device,
                    kernel::Heads {
                        model: model.readout(),
                    },
                    kernel::heads,
                    ((&input, &time), &state.request.inputs),
                    &mut output,
                )?;
                (output.0.into_buffer(), output.1.into_buffer(), accepted)
            };
            flight.accepted(video, Arc::clone(&accepted));
            flight.accepted(audio, accepted);
            Ok(())
        })
    }

    /// TeaCache probes the first block without exposing the denoiser's stage bindings.
    pub(super) fn with_first_block<O>(
        &self,
        call: impl for<'m, 'w> FnOnce(&mut Device, &'m model::Block<&'w Hbm>) -> io::Result<O>,
    ) -> io::Result<O> {
        self.device.with_device(|device| {
            let first = borrow::<model::Block>(&self.model.blocks);
            call(device, &first)
        })
    }

    /// Measure call storage beside the separately retained request state. Allocate the same
    /// sample, row ring, time embedding and output types as `forward`, without launching them.
    pub(super) fn workspace_bytes(&self, state: &Arc<State<R, K, T, A, V>>) -> io::Result<usize> {
        self.device.with_device(|device| {
            super::memory::measure(device, |device| {
                let times = Times::alloc(device).map_err(io::Error::other)?;
                let video = Video::<V>::alloc(device).map_err(io::Error::other)?;
                let audio = Audio::<A>::alloc(device).map_err(io::Error::other)?;
                Workspace::allocate(device, Arc::clone(state), times, video, audio)
            })
        })
    }
}

/// Own all step buffers and request state while individual launches borrow typed aliases.
/// The flight retains this workspace until every accepted reader has finished.
pub(super) struct Workspace<R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName> {
    state: Arc<State<R, K, T, A, V>>,
    times: Times,
    video: Video<V>,
    audio: Audio<A>,
    hidden: [HbmBuffer; 2],
    time: TimeBuffer,
    velocities: (HbmBuffer, HbmBuffer),
}

impl<R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName> Workspace<R, K, T, A, V> {
    fn allocate(
        device: &mut Device,
        state: Arc<State<R, K, T, A, V>>,
        times: Times,
        video: Video<V>,
        audio: Audio<A>,
    ) -> io::Result<Self> {
        let row = || {
            Hidden::<R>::alloc(device)
                .map(HbmTensor::into_buffer)
                .map_err(io::Error::other)
        };
        Ok(Self {
            state,
            times,
            video,
            audio,
            hidden: [row()?, row()?],
            time: TimeBuffer::allocate(device)?,
            velocities: (
                Video::<V>::alloc(device)
                    .map_err(io::Error::other)?
                    .into_buffer(),
                Audio::<A>::alloc(device)
                    .map_err(io::Error::other)?
                    .into_buffer(),
            ),
        })
    }
}
