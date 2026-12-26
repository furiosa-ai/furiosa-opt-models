//! One retained pipeline owner with exclusive, separately owned request state.

use super::{
    audio, cache, condition, condition::Conditioner, denoiser, load_error_to_io, memory, request,
    text, video, weights,
};
use crate::checkpoint::upload;
use crate::config::minimax_h3::Inputs;
use crate::diffusion::{SharedDevice, block_on};
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::{Chips, Condition, Width};
use furiosa_opt_kernels::models::diffusion::minimax_h3::packing::{Capacity, PARTS, Plan};
use furiosa_opt_kernels::models::diffusion::minimax_h3::request::Envelope;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    audio as model_audio, video as model_video,
};
use furiosa_opt_std::prelude::*;
use std::{io, sync::Arc};

/// HBM denoiser and decoder weights, streamed encoder, and their shared device context.
pub(super) struct Pipeline<const N: usize, R, K, T: AxisName, A, V> {
    inputs: Inputs,
    envelope: Envelope<R, K>,
    device: SharedDevice,
    encoder: Arc<text::Encoder>,
    conditioner: Conditioner<N, T>,
    denoiser: denoiser::Denoiser<R, K, T, A, V>,
    video: video::Decoder,
    audio: audio::Decoder,
    active: Arc<tokio::sync::Mutex<()>>,
}

impl<
    const N: usize,
    R: AxisName + Send + Sync,
    K: AxisName + Send + Sync,
    T: AxisName + Send + Sync,
    A: AxisName + Send + Sync,
    V: AxisName + Send + Sync,
> Pipeline<N, R, K, T, A, V>
{
    /// Uploads prepared weights to `device`, primes entries, measures call workspaces, and sizes
    /// the text encoder prefix.
    pub(super) fn from_prepared(
        prepared: weights::Prepared,
        device: SharedDevice,
        limits: text::Limits,
    ) -> io::Result<Arc<Self>> {
        if prepared.text.capacity() != N {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "prepared encoder capacity differs from the compiled pipeline",
            ));
        }
        let capacity = Capacity::new(N)?;
        let envelope = Envelope::<R, K>::new(capacity)?;
        let maximum = envelope.check_maximum::<T, A, V>()?;
        let weights::Prepared {
            inputs,
            denoiser: host_denoiser,
            joint: host_joint,
            video: host_video,
            audio: host_audio,
            text,
        } = prepared;
        let denoiser_weights = Arc::new(device.with_device(|device| {
            upload::<weights::Denoiser>(&host_denoiser, device).map_err(load_error_to_io)
        })?);
        drop(host_denoiser);
        let joint = host_joint
            .iter()
            .map(|block| device.with_device(|device| block.upload(device)))
            .collect::<io::Result<Vec<_>>>()?;
        drop(host_joint);
        let video_weights = Arc::new(device.with_device(|device| {
            upload::<model_video::Decoder>(&host_video, device).map_err(load_error_to_io)
        })?);
        drop(host_video);
        let audio_weights = Arc::new(device.with_device(|device| {
            upload::<model_audio::Decoder>(&host_audio, device).map_err(load_error_to_io)
        })?);
        drop(host_audio);
        let conditioner = Conditioner::new(Arc::clone(&denoiser_weights), device.clone())?;
        let denoiser = denoiser::Denoiser::new(denoiser_weights, joint, device.clone())?;
        let video = video::Decoder::new(video_weights, device.clone())?;
        let audio = audio::Decoder::new(audio_weights, device.clone())?;
        let reserved = device.with_device(|device| {
            let prepared = request::Prepared::<R, K, T, A, V>::new(
                &envelope,
                maximum,
                &vec![[0.0; 3]; maximum.key_count()],
                inputs.transformer().rope_theta(),
            )?;
            let request = block_on(request::Request::upload(prepared, device))?;
            let rows = block_on(
                HostTensor::<bf16, m![{ Chips }, T, Width]>::zero()
                    .to_hbm(&mut device.pdma)
                    .into_future(),
            )
            .map_err(io::Error::other)?;
            denoiser::State::new(
                request,
                condition::Text {
                    plan: maximum,
                    rows,
                },
            )
            .map(Arc::new)
        })?;
        let memory = memory::Budget {
            condition: conditioner.workspace_bytes()?,
            denoising: denoiser
                .workspace_bytes(&reserved)?
                .max(denoiser.workspace_bytes_cached(&reserved)?),
            video: video.workspace_bytes()?,
            audio: audio.workspace_bytes()?,
        };
        let limits = text::Limits {
            beside: limits.beside.max(memory.call()),
            ..limits
        };
        let encoder = Arc::new(text::Encoder::from_prepared(text, device.clone(), limits)?);
        drop(reserved);
        Ok(Arc::new(Self {
            inputs,
            envelope,
            device,
            encoder,
            conditioner,
            denoiser,
            video,
            audio,
            active: Arc::new(tokio::sync::Mutex::new(())),
        }))
    }

    pub(super) fn device(&self) -> &SharedDevice {
        &self.device
    }

    /// Claim admission before the checked prompt metadata upload.
    pub(super) async fn prepare_text(
        &self,
        tokens: &[i32],
    ) -> io::Result<(text::Prepared, tokio::sync::OwnedMutexGuard<()>)> {
        let lease = Arc::clone(&self.active).lock_owned().await;
        Ok((self.encoder.prepare(tokens)?, lease))
    }

    pub(super) async fn encode(&self, prepared: text::Prepared) -> io::Result<text::Output> {
        self.encoder.encode(prepared).await
    }

    /// One batched download of the first replica, after final readers and streamed copies retire.
    pub(super) fn download_encoded(&self, rows: Vec<HbmBuffer>) -> io::Result<Vec<bf16>> {
        let bytes_per_row = Condition::SIZE * std::mem::size_of::<bf16>();
        let mut bytes = vec![0_u8; rows.len() * bytes_per_row];
        self.device.with_device(|device| {
            let sources = rows
                .iter()
                .map(|row| row.slice(0..1, ..).map_err(io::Error::other))
                .collect::<io::Result<Vec<_>>>()?;
            let copies = sources
                .into_iter()
                .zip(bytes.chunks_exact_mut(bytes_per_row));
            block_on(device.pdma.to_host(copies).into_future()).map_err(io::Error::other)
        })?;
        Ok(bytes
            .chunks_exact(2)
            .map(|word| bf16::from_bits(u16::from_le_bytes([word[0], word[1]])))
            .collect())
    }

    /// The framework boundary supplies one checked plan and contiguous BF16 prompt rows.
    /// Preserve that boundary without running the encoder again. One replicated upload supplies
    /// row views to the same conditioner used by token-ID preparation.
    pub(super) async fn prepare_encoded(
        self: &Arc<Self>,
        plan: Plan,
        positions: &[[f64; 3]],
        encoded: &[bf16],
    ) -> io::Result<Request<N, R, K, T, A, V>> {
        let lease = Arc::clone(&self.active).lock_owned().await;
        let prepared = request::Prepared::<R, K, T, A, V>::new(
            &self.envelope,
            plan,
            positions,
            self.inputs.transformer().rope_theta(),
        )?;
        let encoded = self.device.with_device(|device| {
            let source = HostBuffer::from(bf16::to_buf(encoded).repeat(PARTS));
            let buffer = block_on(source.to_hbm(&mut device.pdma).into_future())
                .map_err(io::Error::other)?;
            let bytes = Condition::SIZE * std::mem::size_of::<bf16>();
            (0..plan.text_tokens())
                .map(|row| {
                    buffer
                        .alias(row * bytes..(row + 1) * bytes)
                        .map_err(io::Error::other)
                })
                .collect::<io::Result<Vec<_>>>()
        })?;
        self.finish_preparation(lease, prepared, encoded).await
    }

    async fn finish_preparation(
        self: &Arc<Self>,
        lease: tokio::sync::OwnedMutexGuard<()>,
        prepared: request::Prepared<R, K, T, A, V>,
        encoded: Vec<HbmBuffer>,
    ) -> io::Result<Request<N, R, K, T, A, V>> {
        let plan = prepared.plan();
        // Encoder caches and streamed copies have retired. Only its completed output rows
        // coexist with conditioning metadata; joint transports never burden the encoder probe.
        let request = self
            .device
            .with_device(|device| block_on(request::Request::upload(prepared, device)))?;
        let text = self.conditioner.prepare(plan, encoded).await?;
        let state = Arc::new(denoiser::State::new(request, text)?);
        Ok(Request {
            owner: Arc::clone(self),
            state,
            _lease: lease,
        })
    }

    /// Standalone component preparation holds the same admission through explicit conversion.
    pub(super) async fn prepare_video(
        &self,
        input: video::Input,
    ) -> io::Result<(video::Prepared, tokio::sync::OwnedMutexGuard<()>)> {
        let lease = Arc::clone(&self.active).lock_owned().await;
        Ok((self.video.prepare(input).await?, lease))
    }

    pub(super) async fn decode_video(&self, input: video::Prepared) -> io::Result<video::Decoding> {
        self.video.decode(input).await
    }

    pub(super) async fn finish_video(&self, stream: video::Decoding) -> io::Result<Vec<f32>> {
        stream.to_host(&self.video).await
    }

    pub(super) async fn prepare_audio(
        &self,
        input: audio::Latents<'_>,
    ) -> io::Result<(audio::Prepared, tokio::sync::OwnedMutexGuard<()>)> {
        let lease = Arc::clone(&self.active).lock_owned().await;
        Ok((self.audio.prepare(input).await?, lease))
    }

    pub(super) async fn decode_audio(&self, input: audio::Prepared) -> io::Result<audio::Output> {
        self.audio.decode(input).await
    }
}

/// One request's text and immutable transport, with exclusive pipeline admission. Taking `&mut`
/// for a step prevents concurrent solver steps from using the same request through this API.
pub(super) struct Request<const N: usize, R: AxisName, K: AxisName, T: AxisName, A, V> {
    owner: Arc<Pipeline<N, R, K, T, A, V>>,
    state: Arc<denoiser::State<R, K, T, A, V>>,
    _lease: tokio::sync::OwnedMutexGuard<()>,
}

/// Completed preparation retained by the framework's prompt/position memo between calls.
/// It keeps the whole pipeline alive, but holds no admission while another component runs.
/// The serving adapter retains only its current memo and retires it before preparing another.
pub(super) struct Retained<const N: usize, R: AxisName, K: AxisName, T: AxisName, A, V> {
    owner: Arc<Pipeline<N, R, K, T, A, V>>,
    state: Arc<denoiser::State<R, K, T, A, V>>,
}

impl<
    const N: usize,
    R: AxisName + Send + Sync,
    K: AxisName + Send + Sync,
    T: AxisName + Send + Sync,
    A: AxisName + Send + Sync,
    V: AxisName + Send + Sync,
> Retained<N, R, K, T, A, V>
{
    /// Reacquire exclusive admission for this same owner's already completed preparation.
    pub(super) async fn resume(&self) -> Request<N, R, K, T, A, V> {
        let lease = Arc::clone(&self.owner.active).lock_owned().await;
        Request {
            owner: Arc::clone(&self.owner),
            state: Arc::clone(&self.state),
            _lease: lease,
        }
    }
}

impl<
    const N: usize,
    R: AxisName + Send + Sync,
    K: AxisName + Send + Sync,
    T: AxisName + Send + Sync,
    A: AxisName + Send + Sync,
    V: AxisName + Send + Sync,
> Request<N, R, K, T, A, V>
{
    /// Keep completed preparation across framework calls without blocking sibling components.
    /// Preparation has completed before this conversion; pending step results retain the request.
    pub(super) fn retain(self) -> Retained<N, R, K, T, A, V> {
        let Self {
            owner,
            state,
            _lease,
        } = self;
        drop(_lease);
        Retained { owner, state }
    }

    pub(super) async fn forward(
        &mut self,
        times: denoiser::Times,
        video: denoiser::Video<V>,
        audio: denoiser::Audio<A>,
    ) -> io::Result<super::flight::Flight<denoiser::Workspace<R, K, T, A, V>>> {
        self.owner
            .denoiser
            .forward(Arc::clone(&self.state), times, video, audio)
            .await
    }

    /// The policy follows the completed probe. The result retains pending cache readers, and
    /// the runtime publishes its cache only after successful host conversion.
    pub(super) async fn forward_cached<
        F: FnMut(Option<cache::Statistics>) -> io::Result<bool> + Send,
    >(
        &mut self,
        times: denoiser::Times,
        video: denoiser::Video<V>,
        audio: denoiser::Audio<A>,
        previous: Option<Arc<cache::Retained<R>>>,
        decide: F,
    ) -> io::Result<(
        super::flight::Flight<cache::Workspace<R, K, T, A, V>>,
        Arc<cache::Retained<R>>,
    )> {
        self.owner
            .denoiser
            .forward_cached(
                Arc::clone(&self.state),
                previous,
                times,
                video,
                audio,
                decide,
            )
            .await
    }
}
