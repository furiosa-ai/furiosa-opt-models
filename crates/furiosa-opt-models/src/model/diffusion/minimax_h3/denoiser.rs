//! Denoising stages for full-step and composable submodule execution, with bounded accepted work.

use super::{
    condition,
    flight::{self, Flight},
    request,
};
use crate::Error;
use crate::checkpoint::borrow;
use crate::model::forward;
use crate::tensor::alias;
use crate::work::Completion;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    denoiser::{self as model, DEPTH, launch as kernel},
    embeddings::{Chips, Latent, Patch, Width},
    joint::{
        BlockWeights, EmbeddedTimeHbm, Enter, HIDDEN_BYTES, HiddenHbm, Leave, PackedHbm, Request,
        TimeHbm,
    },
};
use furiosa_opt_kernels::tensor::axis::Rows;
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_std::prelude::*;
use std::fmt;
use std::sync::Arc;

pub(super) type Times = HbmTensor<f32, Chips, m![{ Symbol<Rows<64>> }, 1 # 8]>;
pub(super) type Video<V> = HbmTensor<f32, Chips, m![V, Patch]>;
pub(super) type Audio<A> = HbmTensor<f32, Chips, m![A, Latent]>;
/// Joint rows a row at a time, as the embeddings write them and the heads read them.
type Packed<R> = HbmTensor<bf16, Chips, m![R, Width]>;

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
pub(super) struct State<R: AxisName, K: AxisName, T: AxisName, A, V> {
    pub(super) request: request::Request<R, K, T, A, V>,
    pub(super) text: condition::Text<T>,
}

impl<R: AxisName, K: AxisName, T: AxisName, A, V> State<R, K, T, A, V> {
    pub(super) fn new(
        request: request::Request<R, K, T, A, V>,
        text: condition::Text<T>,
    ) -> Result<Self, Error> {
        if request.packing != text.packing {
            return Err(Error::InvalidInput(
                "conditioned text geometry differs from the denoising request".into(),
            ));
        }
        Ok(Self { request, text })
    }
}

/// Stateless denoising launcher; weights are borrowed from the pipeline owner on each call.
pub(super) struct Denoiser<R, K, T, A, V> {
    shape: std::marker::PhantomData<(R, K, T, A, V)>,
}

impl<R, K, T, A, V> Copy for Denoiser<R, K, T, A, V> {}

impl<R, K, T, A, V> Clone for Denoiser<R, K, T, A, V> {
    fn clone(&self) -> Self {
        *self
    }
}

/// The blocks' rows in the front of a slot, which holds the packed rows' larger capacity.
fn grouped(slot: &HbmBuffer) -> Result<HiddenHbm, Error> {
    Ok(alias(slot, ..HIDDEN_BYTES)?)
}

/// Caller-owned timesteps, embedded and then activated for the blocks, kept live by the step
/// workspace or step context.
pub(super) struct TimeBuffer {
    embedded: HbmBuffer,
    active: HbmBuffer,
}

impl fmt::Debug for TimeBuffer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TimeBuffer")
            .field("embedded", &self.embedded.size())
            .field("active", &self.active.size())
            .finish_non_exhaustive()
    }
}

impl TimeBuffer {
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

struct EmbeddingSlots<'a, S, A: AxisName, V: AxisName> {
    state: &'a S,
    sample: &'a Sample<A, V>,
    output: &'a mut HbmBuffer,
    time: &'a TimeBuffer,
}

/// The slots of one launch over the joint rows, each launch reading `input` and writing `output`.
struct RowSlots<'a, S> {
    state: &'a S,
    input: &'a HbmBuffer,
    time: &'a TimeBuffer,
    output: &'a mut HbmBuffer,
}

struct HeadSlots<'a, S> {
    state: &'a S,
    input: &'a HbmBuffer,
    time: &'a TimeBuffer,
    video: &'a mut HbmBuffer,
    audio: &'a mut HbmBuffer,
}

impl<
    R: AxisName + Send + Sync,
    K: AxisName + Send + Sync,
    T: AxisName + Send + Sync,
    A: AxisName + Send + Sync,
    V: AxisName + Send + Sync,
> Denoiser<R, K, T, A, V>
{
    /// Primes denoising entries on `device`.
    pub(super) fn new(device: &mut Device) -> Result<Self, Error> {
        Loadable::<(
            &mut Device,
            &kernel::Embed<'_, '_>,
            (
                (&Times, (&Video<V>, &Audio<A>), &Packed<T>),
                &request::Inputs<R, K, T, A, V>,
            ),
        )>::load(forward, device)
        .map_err(Error::device("denoiser"))?;
        Loadable::<(
            &mut Device,
            &Enter,
            (&Request, &PackedHbm, &EmbeddedTimeHbm),
        )>::load(forward, device)
        .map_err(Error::device("denoiser"))?;
        Loadable::<(&mut Device, &BlockWeights, (&Request, &HiddenHbm, &TimeHbm))>::load(
            forward, device,
        )
        .map_err(Error::device("denoiser"))?;
        Loadable::<(&mut Device, &Leave, (&Request, &HiddenHbm))>::load(forward, device)
            .map_err(Error::device("denoiser"))?;
        Loadable::<(
            &mut Device,
            &kernel::Heads<'_, '_>,
            (
                (&Packed<R>, &kernel::EmbeddedTime),
                &request::Inputs<R, K, T, A, V>,
            ),
        )>::load(forward, device)
        .map_err(Error::device("denoiser"))?;
        Ok(Self {
            shape: std::marker::PhantomData,
        })
    }

    /// Queue embeddings, all blocks in order, and heads through two reusable local row slots.
    pub(super) async fn forward(
        &self,
        weights: &model::Denoiser<Hbm>,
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
        // One embedding, the ways into and out of the blocks, the blocks and one completion
        // retained with each of two head outputs.
        let mut flight = Flight::new(workspace, DEPTH + 5);
        self.submit_embeddings(weights, device, &mut flight, |work| EmbeddingSlots {
            state: work.state.as_ref(),
            sample: &work.sample,
            output: &mut work.hidden[0],
            time: &work.time,
        })?;
        self.submit_enter(device, &mut flight, |work| work.rows(0))?;
        for (at, block) in weights.blocks.iter().enumerate() {
            self.submit_block(block, device, &mut flight, |work| work.rows(at + 1))?;
        }
        self.submit_leave(device, &mut flight, |work| work.rows(DEPTH + 1))?;
        self.submit_heads(weights, device, &mut flight, |work| HeadSlots {
            state: work.state.as_ref(),
            input: &work.hidden[DEPTH % 2],
            time: &work.time,
            video: &mut work.velocities.0,
            audio: &mut work.velocities.1,
        })?;
        flight.finish().await
    }

    /// Run only the embedding stage and return the rows the first block reads and the timesteps.
    pub(super) async fn embed(
        &self,
        weights: &model::Denoiser<Hbm>,
        device: &mut Device,
        state: Arc<State<R, K, T, A, V>>,
        sample: Sample<A, V>,
    ) -> Result<(HiddenHbm, Arc<TimeBuffer>), Error> {
        sample.ready().await?;
        state
            .text
            .rows
            .ready()
            .await
            .map_err(Error::device("denoiser"))?;
        let packed = Packed::<R>::alloc(device)
            .map(HbmTensor::into_buffer)
            .map_err(Error::device("denoiser"))?;
        let output = HiddenHbm::alloc(device)
            .map(HbmTensor::into_buffer)
            .map_err(Error::device("denoiser"))?;
        let hidden = grouped(&output)?;
        let time = Arc::new(TimeBuffer::allocate(device)?);
        let work = (state, sample, packed, Arc::clone(&time), output);
        let mut flight = Flight::new(work, 2);
        self.submit_embeddings(weights, device, &mut flight, |work| EmbeddingSlots {
            state: work.0.as_ref(),
            sample: &work.1,
            output: &mut work.2,
            time: work.3.as_ref(),
        })?;
        self.submit_enter(device, &mut flight, |work| RowSlots {
            state: work.0.as_ref(),
            input: &work.2,
            time: work.3.as_ref(),
            output: &mut work.4,
        })?;
        flight.finish().await?;
        Ok((hidden, time))
    }

    /// Run one transformer block over `input` and return the next hidden state.
    pub(super) async fn block(
        &self,
        weights: &model::Denoiser<Hbm>,
        device: &mut Device,
        index: usize,
        state: Arc<State<R, K, T, A, V>>,
        time: Arc<TimeBuffer>,
        input: HiddenHbm,
    ) -> Result<HiddenHbm, Error> {
        let Some(block) = weights.blocks.get(index) else {
            return Err(Error::InvalidInput(format!(
                "block index {index} out of range 0..{DEPTH}"
            )));
        };
        input.ready().await.map_err(Error::device("denoiser"))?;
        let output = HiddenHbm::alloc(device)
            .map(HbmTensor::into_buffer)
            .map_err(Error::device("denoiser"))?;
        let hidden = grouped(&output)?;
        let mut flight = Flight::new((state, time, input.into_buffer(), output), 1);
        self.submit_block(block, device, &mut flight, |work| RowSlots {
            state: work.0.as_ref(),
            input: &work.2,
            time: work.1.as_ref(),
            output: &mut work.3,
        })?;
        flight.finish().await?;
        Ok(hidden)
    }

    /// Run the output heads over final `input` hidden rows, returning video then audio buffers.
    pub(super) async fn head(
        &self,
        weights: &model::Denoiser<Hbm>,
        device: &mut Device,
        state: Arc<State<R, K, T, A, V>>,
        time: Arc<TimeBuffer>,
        input: HiddenHbm,
    ) -> Result<Vec<HbmBuffer>, Error> {
        input.ready().await.map_err(Error::device("denoiser"))?;
        let packed = Packed::<R>::alloc(device)
            .map(HbmTensor::into_buffer)
            .map_err(Error::device("denoiser"))?;
        let video = Video::<V>::alloc(device)
            .map(HbmTensor::into_buffer)
            .map_err(Error::device("denoiser"))?;
        let audio = Audio::<A>::alloc(device)
            .map(HbmTensor::into_buffer)
            .map_err(Error::device("denoiser"))?;
        let work = (state, time, input.into_buffer(), packed, video, audio);
        let mut flight = Flight::new(work, 3);
        self.submit_leave(device, &mut flight, |work| RowSlots {
            state: work.0.as_ref(),
            input: &work.2,
            time: work.1.as_ref(),
            output: &mut work.3,
        })?;
        self.submit_heads(weights, device, &mut flight, |work| HeadSlots {
            state: work.0.as_ref(),
            input: &work.3,
            time: work.1.as_ref(),
            video: &mut work.4,
            audio: &mut work.5,
        })?;
        flight.finish().await
    }

    fn submit_embeddings<W>(
        &self,
        weights: &model::Denoiser<Hbm>,
        device: &mut Device,
        flight: &mut Flight<W>,
        slots: impl for<'a> FnOnce(&'a mut W) -> EmbeddingSlots<'a, State<R, K, T, A, V>, A, V>,
    ) -> Result<(), Error> {
        let model = borrow::<model::Embeddings>(&weights.embeddings);
        let accepted = {
            let EmbeddingSlots {
                state,
                sample,
                output: hidden,
                time,
            } = slots(flight.held_mut());
            let mut output: (Packed<R>, kernel::EmbeddedTime) =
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
    fn submit_enter<W>(
        &self,
        device: &mut Device,
        flight: &mut Flight<W>,
        slots: impl for<'a> FnOnce(&'a mut W) -> RowSlots<'a, State<R, K, T, A, V>>,
    ) -> Result<(), Error> {
        let accepted = {
            let RowSlots {
                state,
                input,
                time,
                output,
            } = slots(flight.held_mut());
            let input: PackedHbm = alias(input, ..)?;
            let embedded: EmbeddedTimeHbm = alias(&time.embedded, ..)?;
            let mut output: (HiddenHbm, TimeHbm) = (grouped(output)?, alias(&time.active, ..)?);
            let args = (&state.request.joint, &input, &embedded);
            flight::submit_into(device, Enter, forward, args, &mut output)?
        };
        flight.submitted(accepted);
        Ok(())
    }

    fn submit_block<W>(
        &self,
        weights: &BlockWeights,
        device: &mut Device,
        flight: &mut Flight<W>,
        slots: impl for<'a> FnOnce(&'a mut W) -> RowSlots<'a, State<R, K, T, A, V>>,
    ) -> Result<(), Error> {
        let accepted = {
            let RowSlots {
                state,
                input,
                time,
                output,
            } = slots(flight.held_mut());
            let input = grouped(input)?;
            let time: TimeHbm = alias(&time.active, ..)?;
            let mut output = grouped(output)?;
            launch(
                forward,
                (device, weights, (&state.request.joint, &input, &time)),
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

    /// Return the last block's rows to the packed layout the heads read.
    fn submit_leave<W>(
        &self,
        device: &mut Device,
        flight: &mut Flight<W>,
        slots: impl for<'a> FnOnce(&'a mut W) -> RowSlots<'a, State<R, K, T, A, V>>,
    ) -> Result<(), Error> {
        let accepted = {
            let RowSlots {
                state,
                input,
                output,
                ..
            } = slots(flight.held_mut());
            let input = grouped(input)?;
            let mut output: PackedHbm = alias(output, ..)?;
            let args = (&state.request.joint, &input);
            flight::submit_into(device, Leave, forward, args, &mut output)?
        };
        flight.submitted(accepted);
        Ok(())
    }

    fn submit_heads<W>(
        &self,
        weights: &model::Denoiser<Hbm>,
        device: &mut Device,
        flight: &mut Flight<W>,
        slots: impl for<'a> FnOnce(&'a mut W) -> HeadSlots<'a, State<R, K, T, A, V>>,
    ) -> Result<(), Error> {
        let model = borrow::<model::Heads>(&weights.heads);
        let (video, audio, accepted) = {
            let HeadSlots {
                state,
                input,
                time,
                video,
                audio,
            } = slots(flight.held_mut());
            let input: Packed<R> = alias(input, ..)?;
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

    /// Measure call storage beside the separately retained request state.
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
            Packed::<R>::alloc(device)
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

    /// The slots of launch `at` of the chain over the joint rows, which alternates between two.
    fn rows(&mut self, at: usize) -> RowSlots<'_, State<R, K, T, A, V>> {
        let [even, odd] = &mut self.hidden;
        let (input, output) = match at % 2 {
            0 => (&*even, odd),
            _ => (&*odd, even),
        };
        RowSlots {
            state: self.state.as_ref(),
            input,
            time: &self.time,
            output,
        }
    }
}
