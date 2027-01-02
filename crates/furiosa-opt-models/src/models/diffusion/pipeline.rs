//! The pipeline on its device, as one set of parameters: the text encoder streams some layers, so
//! placement needs the whole pipeline's memory budget.

use super::packing::{
    AUDIO_ROWS, AUDIO_TOKENS, AudioRows, DEFAULT_MAX_TEXT, PARTS, Packing, VIDEO_ROWS,
    VIDEO_TOKENS, VideoRows, gather, split,
};
use super::parameters::Trees;
use super::request::{Prompt, Request};
use super::{Input, Latent, Ops, Output, Step, audio, condition, denoiser, text, video};
use crate::checkpoint::config::diffusion::minimax_h3::Inputs;
use crate::checkpoint::transfer::{download, overwrite, replace, upload};
use crate::models::{Erased, Parameters, typed};
use crate::tensor::alias;
use crate::{Dtype, Error, Memory, Tensor, device, host};
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::{
    Chips, Condition, Denoiser, Latent as AudioLatent, Patch, block::HIDDEN_SHAPE,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{audio_vae, video_vae};
use furiosa_opt_kernels::tensor::{live::Rows, memory::Dram};
use furiosa_opt_std::prelude::*;
use std::sync::Arc;
use tokio::sync::Mutex;

/// The loaded pipeline: its components, whose text encoder is partly streamed, and the memory its
/// steps' media pass through.
pub(crate) struct Placed {
    text_encoder: text::Encoder,
    transformer: Denoiser<Dram>,
    video_vae: video_vae::Decoder<Chips, Dram>,
    audio_vae: audio_vae::Decoder<Chips, Dram>,
    video_context: Arc<video_vae::Context>,
    /// The transformer's rotary base.
    rope_theta: f32,
    state: Mutex<State>,
}

impl Placed {
    /// How the pipeline's parameters move, read by [`Inputs`]: [`Trees`] in host memory, this on a
    /// device.
    pub(crate) const OPS: Ops = Ops {
        stage: |checkpoint, inputs| {
            let staged = Trees::read(checkpoint, typed(inputs))?.stage()?;
            Ok(Box::new(staged))
        },
        load: |checkpoint, inputs, device| {
            Self::check(device)?;
            let inputs: &Inputs = typed(inputs);
            let host = Trees::read(checkpoint, inputs)?.stage()?;
            Self::place(host, inputs, device)
        },
        upload: |host, inputs, device| {
            Self::check(device)?;
            let host: &Trees<host::Dram> = typed(host);
            Self::place(host.clone(), typed(inputs), device)
        },
        download: |placed, device| {
            let placed: &Self = typed(placed);
            Ok(Box::new(placed.to_host(device)?))
        },
        update: Some((
            |updates, inputs| Ok(Box::new(Trees::update(updates, typed(inputs))?)),
            |host, delta| {
                let host: &Trees<host::Dram> = typed(host);
                Ok(Box::new(host.replace(typed(delta))?))
            },
            |placed, delta, device| {
                let placed: &Self = typed(placed);
                Ok(Box::new(placed.replace(typed(delta), device)?))
            },
            |placed, delta, device| {
                let Some(placed) = placed.downcast_mut::<Self>() else {
                    unreachable!("a model's parameters keep their type")
                };
                placed.overwrite(typed(delta), device)
            },
        )),
    };

    /// The placed pipeline of `parameters`, refused once a failed overwrite may have torn it.
    pub(crate) fn of(parameters: &Parameters) -> Result<&Self, Error> {
        parameters.loaded().map(typed)
    }

    /// Checks `input` and packs its rows over the chips, on the host alone.
    pub(crate) fn pack(&self, input: &Input) -> Result<Prompt, Error> {
        let Input {
            condition,
            position,
        } = input;
        check_replicated(condition, "condition")?;
        let tokens = rows(condition, "condition", Dtype::Bf16, Condition::SIZE)?;
        let packing = Packing::new(tokens)?;
        if rows(position, "position", Dtype::F64, 3)? != packing.key_count() {
            return Err(Error::invalid(format!(
                "position must be F64 [{}, 3], not {} {:?}",
                packing.key_count(),
                position.dtype(),
                position.shape()
            )));
        }
        let positions: Vec<[f64; 3]> = bytemuck::pod_collect_to_vec(position.bytes()?);
        Prompt::new(packing, &positions, self.rope_theta, condition.clone())
    }

    /// Runs one complete denoising step over device tensors.
    pub(crate) async fn denoise(
        &self,
        device: &mut Device,
        step: &Step,
        request: &Request,
    ) -> Result<Output, Error> {
        let parameters = &self.transformer;
        // The refinement and the step each fit beside the request, so neither runs in the other.
        let text = request.text(parameters, device).await?;
        let mut state = self.state.lock().await;
        let sample = state.upload(device, step).await?;
        let velocities = denoiser::step(parameters, device, request, text, &sample).await?;
        state.finish(device, velocities).await
    }

    /// Runs the embedding stage over device tensors, returning joint hidden rows and the step's
    /// embedded timesteps.
    pub(crate) async fn embed(
        &self,
        device: &mut Device,
        step: &Step,
        request: &Request,
    ) -> Result<(Tensor, Tensor), Error> {
        let parameters = &self.transformer;
        let text = request.text(parameters, device).await?;
        let mut state = self.state.lock().await;
        let sample = state.upload(device, step).await?;
        let (hidden, time) = denoiser::embed(parameters, device, request, text, &sample).await?;
        Ok((
            Tensor::from_dram(hidden, HIDDEN_SHAPE.to_vec())?,
            Tensor::from_dram(time, TIME.to_vec())?,
        ))
    }

    /// Runs one transformer block over sharded hidden rows and the step's embedded timesteps.
    pub(crate) async fn block(
        &self,
        device: &mut Device,
        index: usize,
        hidden: &Tensor,
        time: &Tensor,
        request: &Request,
    ) -> Result<Tensor, Error> {
        let parameters = &self.transformer;
        let input: denoiser::Hidden = placed(hidden, "hidden", &HIDDEN_SHAPE)?;
        let time: denoiser::Time = placed(time, "time", &TIME)?;
        let output = denoiser::block(parameters, device, index, request, time, &input).await?;
        Tensor::from_dram(output, HIDDEN_SHAPE.to_vec())
    }

    /// Runs the final velocity heads over sharded hidden rows and the step's embedded timesteps.
    pub(crate) async fn head(
        &self,
        device: &mut Device,
        hidden: &Tensor,
        time: &Tensor,
        request: &Request,
    ) -> Result<Output, Error> {
        let parameters = &self.transformer;
        let input: denoiser::Hidden = placed(hidden, "hidden", &HIDDEN_SHAPE)?;
        let time: denoiser::Time = placed(time, "time", &TIME)?;
        let mut state = self.state.lock().await;
        let velocities = denoiser::head(parameters, device, request, time, &input).await?;
        state.finish(device, velocities).await
    }

    /// Encodes 1D I32 device token IDs `[tokens]` into `[tokens, Condition::SIZE]` BF16 on device.
    pub(crate) async fn encode(
        &self,
        device: &mut Device,
        tokens: &Tensor,
    ) -> Result<Tensor, Error> {
        if !tokens.is_replicated() {
            return Err(Error::invalid("tokens must be replicated across chips"));
        }
        let count = match (tokens.dtype(), tokens.shape()) {
            (Dtype::I32, &[count]) => count,
            (dtype, shape) => {
                return Err(Error::invalid(format!(
                    "tokens must be I32 [tokens], not {dtype} {shape:?}"
                )));
            }
        };
        if !(1..=DEFAULT_MAX_TEXT).contains(&count) {
            return Err(Error::invalid(format!(
                "token count {count} must be in 1..={DEFAULT_MAX_TEXT}"
            )));
        }
        let host = tokens.to_host(device).await?;
        let ids: Vec<i32> = bytemuck::pod_collect_to_vec(host.bytes()?);
        let rows = self.text_encoder.encode(device, &ids).await?;
        Tensor::<device::Dram>::new(device, rows, vec![count, Condition::SIZE], Dtype::Bf16)
    }

    /// Decodes FP32 `[1, 24, 37, 48, 84]` device latents into `[1, 3, 124, 768, 1344]` FP32 split
    /// over the chips.
    pub(crate) async fn decode_video(
        &self,
        device: &mut Device,
        latents: &Tensor,
    ) -> Result<Tensor, Error> {
        check_replicated(latents, "latents")?;
        let host = latents.to_host(device).await?;
        let latents = video::tiling::Latents::new(&host)?;
        let frames = video::decode(&self.video_vae, &self.video_context, device, &latents).await?;
        let host =
            Tensor::<host::Dram>::new(frames, video::tiling::OUTPUT_SHAPE.to_vec(), Dtype::F32)?;
        // A whole copy a chip does not fit beside the encoder, so split the channel frames.
        let mut output =
            Tensor::<device::Dram>::sharded(device, host.shape().to_vec(), 3, Dtype::F32)?;
        host.to_device(device).output(&mut output).await?;
        Ok(output)
    }

    /// Decodes FP32 `[2, 32, 207]` device latents into `[2, 1, 165600]` FP32 waveform on device.
    pub(crate) async fn decode_audio(
        &self,
        device: &mut Device,
        latents: &Tensor,
    ) -> Result<Tensor, Error> {
        check_replicated(latents, "latents")?;
        let host = latents.to_host(device).await?;
        let samples = audio::decode(&self.audio_vae, device, &host).await?;
        let host = Tensor::<host::Dram>::new(
            f32::to_buf(&samples).into(),
            audio::OUTPUT_SHAPE.to_vec(),
            Dtype::F32,
        )?;
        Ok(host.to_device(device).await?)
    }

    /// Uploads host parameters to `device`, primes entries, and gives the text encoder's resident
    /// layers the memory that calls leave.
    fn place(
        host: Trees<host::Dram>,
        inputs: &Inputs,
        device: &mut Device,
    ) -> Result<Erased, Error> {
        let Trees {
            text_encoder: host_text_encoder,
            transformer: host_transformer,
            video_vae: host_video_vae,
            audio_vae: host_audio_vae,
        } = host;
        let transformer = upload::<Denoiser>(&host_transformer, device)?;
        drop(host_transformer);
        let video_vae = upload::<video_vae::Decoder>(&host_video_vae, device)?;
        drop(host_video_vae);
        let audio_vae = upload::<audio_vae::Decoder>(&host_audio_vae, device)?;
        drop(host_audio_vae);
        condition::prime(device)?;
        denoiser::prime(device)?;
        video::prime(device)?;
        let video_context = Arc::new(video::context(device)?);
        audio::prime(device)?;
        // One component runs at a time, beside the metadata of one request.
        let stage = condition::workspace_bytes(device, &transformer)
            .max(denoiser::workspace_bytes(device))
            .max(video::workspace_bytes(device))
            .max(audio::workspace_bytes(device));
        let request = Request::bytes(device);
        Ok(Box::new(Self {
            text_encoder: text::Encoder::place(host_text_encoder, device, request, stage)?,
            transformer,
            video_vae,
            audio_vae,
            video_context,
            rope_theta: inputs.rope_theta,
            state: Mutex::new(State::new()?),
        }))
    }

    /// A pipeline of its own with the values of `delta`, aliasing every unchanged leaf zero-copy.
    fn replace(&self, delta: &Trees<host::Storage>, device: &mut Device) -> Result<Self, Error> {
        Ok(Self {
            transformer: replace::<Denoiser>(&self.transformer, &delta.transformer, device)?,
            video_vae: replace::<video_vae::Decoder>(&self.video_vae, &delta.video_vae, device)?,
            audio_vae: replace::<audio_vae::Decoder>(&self.audio_vae, &delta.audio_vae, device)?,
            text_encoder: self.text_encoder.replace(&delta.text_encoder, device)?,
            video_context: Arc::clone(&self.video_context),
            rope_theta: self.rope_theta,
            state: Mutex::new(State::new()?),
        })
    }

    /// Writes `delta` into the loaded parameters in place.
    fn overwrite(
        &mut self,
        delta: &Trees<host::Storage>,
        device: &mut Device,
    ) -> Result<(), Error> {
        overwrite::<Denoiser>(&mut self.transformer, &delta.transformer, device)?;
        overwrite::<video_vae::Decoder>(&mut self.video_vae, &delta.video_vae, device)?;
        overwrite::<audio_vae::Decoder>(&mut self.audio_vae, &delta.audio_vae, device)?;
        self.text_encoder.overwrite(&delta.text_encoder, device)
    }

    /// Downloads every component's parameters into the host form they were placed from.
    fn to_host(&self, device: &mut Device) -> Result<Trees<host::Dram>, Error> {
        Ok(Trees {
            transformer: download::<Denoiser>(&self.transformer, device)?,
            video_vae: download::<video_vae::Decoder>(&self.video_vae, device)?,
            audio_vae: download::<audio_vae::Decoder>(&self.audio_vae, device)?,
            text_encoder: self.text_encoder.to_host(device)?,
        })
    }

    /// Refuses a device that does not hold the pipeline's chips whole.
    fn check(device: &Device) -> Result<(), Error> {
        let placement = device.placement();
        match placement.chips.len() == Chips::SIZE && placement.pes == (0..8) {
            true => Ok(()),
            false => Err(Error::Unsupported {
                name: "placement".into(),
                reason: "the pipeline requires four chips with all eight PEs of each".into(),
            }),
        }
    }
}

/// Pinned host memory that one step's media pass through on their way between the packed rows of
/// the chips and the framework's.
struct State {
    video: Staging,
    audio: Staging,
}

impl State {
    fn new() -> Result<Self, Error> {
        Ok(Self {
            video: Staging::new::<VideoRows, Patch>()?,
            audio: Staging::new::<AudioRows, AudioLatent>()?,
        })
    }

    /// Uploads the noisy media and timesteps of `step`, split over the chips.
    async fn upload(
        &mut self,
        device: &mut Device,
        step: &Step,
    ) -> Result<denoiser::Sample, Error> {
        let (times, video, audio) = Self::read(device, step).await?;
        let rows = Staging::values(&mut self.video.rows)?;
        split::<VideoRows>(&video, VIDEO_ROWS, Patch::SIZE, rows);
        let rows = Staging::values(&mut self.audio.rows)?;
        split::<AudioRows>(&audio, AUDIO_ROWS, AudioLatent::SIZE, rows);
        let mut lanes = vec![0.0_f32; 64 * 8];
        (lanes[0], lanes[8]) = (times[0], times[1]);
        let times = HostTensor::<f32, m![{ Symbol<Rows<64>> }, 1 # 8]>::from_vec(lanes);
        Ok(denoiser::Sample {
            times: times.to_hbm(&mut device.pdma).await?,
            video: self.video.upload::<VideoRows, Patch>(device).await?,
            audio: self.audio.upload::<AudioRows, AudioLatent>(device).await?,
        })
    }

    async fn finish(
        &mut self,
        device: &mut Device,
        (video, audio): (denoiser::Video, denoiser::Audio),
    ) -> Result<Output, Error> {
        let video = self.video.download(device, &video).await?;
        let audio = self.audio.download(device, &audio).await?;
        let video = gather::<VideoRows>(video, VIDEO_ROWS, Patch::SIZE, VIDEO_TOKENS);
        let audio = gather::<AudioRows>(audio, AUDIO_ROWS, AudioLatent::SIZE, AUDIO_TOKENS);
        let video = Tensor::<host::Dram>::new(
            f32::to_buf(&video).into(),
            [VIDEO_TOKENS, Patch::SIZE].to_vec(),
            Dtype::F32,
        )?;
        let audio = Tensor::<host::Dram>::new(
            f32::to_buf(&audio).into(),
            [AUDIO_TOKENS, AudioLatent::SIZE].to_vec(),
            Dtype::F32,
        )?;
        Ok(Output::AudioVideo {
            video: video.to_device(device).await?,
            audio: audio.to_device(device).await?,
        })
    }

    /// The timesteps, the video and the audio of `step`, read to the host once every operand's shape is
    /// checked.
    async fn read(
        device: &mut Device,
        step: &Step,
    ) -> Result<([f32; 2], Vec<f32>, Vec<f32>), Error> {
        let Step { time, latent } = step;
        check_replicated(time, "time")?;
        if time.dtype() != Dtype::F32 || time.shape() != [2] {
            return Err(Error::invalid(format!(
                "time must be F32 [2], not {} {:?}",
                time.dtype(),
                time.shape()
            )));
        }
        let Latent::AudioVideo { video, audio } = latent else {
            return Err(Error::Unsupported {
                name: "latent".into(),
                reason: "the denoiser requires AudioVideo latents".into(),
            });
        };
        for (tensor, name, count, width) in [
            (video, "video", VIDEO_TOKENS, Patch::SIZE),
            (audio, "audio", AUDIO_TOKENS, AudioLatent::SIZE),
        ] {
            check_replicated(tensor, name)?;
            if rows(tensor, name, Dtype::F32, width)? != count {
                return Err(Error::invalid(format!(
                    "{name} must be F32 [{count}, {width}], not {} {:?}",
                    tensor.dtype(),
                    tensor.shape()
                )));
            }
        }
        let times = time.to_host(device).await?;
        let times: Vec<f32> = bytemuck::pod_collect_to_vec(times.bytes()?);
        let times: [f32; 2] =
            (times.try_into()).expect("validated [2] F32 time tensor holds two values");
        if times.iter().any(|time| !time.is_finite()) {
            return Err(Error::invalid(
                "video and audio timesteps must be finite FP32",
            ));
        }
        let video = video.to_host(device).await?;
        let audio = audio.to_host(device).await?;
        Ok((
            times,
            bytemuck::pod_collect_to_vec(video.bytes()?),
            bytemuck::pod_collect_to_vec(audio.bytes()?),
        ))
    }
}

/// One modality's fixed, page-locked four-part input and output storage.
struct Staging {
    rows: HostBuffer,
    velocities: HostBuffer,
}

impl Staging {
    fn new<R: AxisName, W: AxisName>() -> Result<Self, Error> {
        let bytes = PARTS * R::SIZE * W::SIZE * size_of::<f32>();
        Ok(Self {
            rows: HostBuffer::zero(bytes)?,
            velocities: HostBuffer::zero(bytes)?,
        })
    }

    /// The FP32 values of `buffer`, rows or velocities.
    fn values(buffer: &mut HostBuffer) -> Result<&mut [f32], Error> {
        bytemuck::try_cast_slice_mut::<u8, f32>(buffer)
            .map_err(|error| Error::Internal(format!("pinned FP32 staging: {error:?}")))
    }

    async fn upload<R: AxisName, W: AxisName>(
        &self,
        device: &mut Device,
    ) -> Result<HbmTensor<f32, Chips, m![R, W]>, Error> {
        let rows = self.rows.to_hbm(&mut device.pdma).await?;
        Ok(HbmTensor::try_from(rows)?)
    }

    async fn download<R: AxisName, W: AxisName>(
        &mut self,
        device: &mut Device,
        tensor: &HbmTensor<f32, Chips, m![R, W]>,
    ) -> Result<&[f32], Error> {
        let read = HbmBufferSlice::from(tensor)
            .to_host(&mut device.pdma)
            .output(&mut self.velocities)
            .await;
        if let Err(error) = read {
            // A failed read leaves this memory unreadable, so the next step takes new memory.
            self.velocities = HostBuffer::zero(self.velocities.len())?;
            return Err(error.into());
        }
        Self::values(&mut self.velocities).map(|values| &*values)
    }
}

fn check_replicated(tensor: &Tensor, name: &str) -> Result<(), Error> {
    if !tensor.is_replicated() {
        return Err(Error::invalid(format!(
            "{name} must be replicated across chips"
        )));
    }
    Ok(())
}

fn rows<X: Memory>(
    tensor: &Tensor<X>,
    name: &str,
    dtype: Dtype,
    width: usize,
) -> Result<usize, Error> {
    match tensor.shape() {
        &[rows, held] if held == width && tensor.dtype() == dtype => Ok(rows),
        shape => Err(Error::invalid(format!(
            "{name} must be {dtype} [rows, {width}], not {} {shape:?}",
            tensor.dtype()
        ))),
    }
}

/// The placed output of an earlier stage, refused unless it is of `shape` and lies as that stage
/// left it.
fn placed<D: Scalar, C: M, E: M>(
    tensor: &Tensor,
    name: &str,
    shape: &[usize],
) -> Result<HbmTensor<D, C, E>, Error> {
    let want = Dtype::of::<D>()?;
    if tensor.dtype() != want || tensor.shape() != shape {
        return Err(Error::invalid(format!(
            "{name} must be {want} {shape:?}, not {} {:?}",
            tensor.dtype(),
            tensor.shape()
        )));
    }
    let want = (C::to_value(), E::to_value());
    let (chip, element) = tensor.mapping();
    if *chip != want.0 || *element != want.1 {
        return Err(Error::invalid(format!(
            "{name} mapping ({chip}, {element}) does not match ({}, {})",
            want.0, want.1
        )));
    }
    alias(tensor.buffer(), ..).map_err(Error::from)
}

/// The shape of a step's timesteps, one copy a chip.
const TIME: [usize; 2] = [Chips::SIZE, denoiser::TimeWords::SIZE];
