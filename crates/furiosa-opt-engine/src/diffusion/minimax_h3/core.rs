//! Resident H3 compute core and retained numerical request state.

use super::{
    audio, cache, condition, condition::Conditioner, denoiser, memory, request, text, video,
    weights,
};
use crate::residency::{SharedDevice, block_on};
use furiosa_opt_models::models::diffusion::minimax_h3::embeddings::{Chips, Condition, Width};
use furiosa_opt_models::models::diffusion::minimax_h3::packing::{Capacity, PARTS, Plan};
use furiosa_opt_models::models::diffusion::minimax_h3::request::Envelope;
use furiosa_opt_std::prelude::*;
use std::{io, sync::Arc};

/// Resident denoiser and decoder weights, the streamed encoder and their shared device context.
/// Compiled axes bound storage; each request still supplies its actual valid text count.
/// In-flight model work retains these weights and submission handles.
pub(super) struct Core<const N: usize, R, K, T: AxisName, A, V> {
    weights: Arc<weights::Weights>,
    envelope: Envelope<R, K>,
    device: SharedDevice,
    encoder: Arc<text::Encoder>,
    conditioner: Conditioner<N, T>,
    denoiser: denoiser::Denoiser<R, K, T, A, V>,
    video: video::Decoder,
    audio: audio::Decoder,
}

impl<
    const N: usize,
    R: AxisName + Send + Sync,
    K: AxisName + Send + Sync,
    T: AxisName + Send + Sync,
    A: AxisName + Send + Sync,
    V: AxisName + Send + Sync,
> Core<N, R, K, T, A, V>
{
    /// Assemble prepared weights on the shared device. Prime every component's entries before
    /// selecting the encoder prefix. Measure actual call allocations and reserve the maximum
    /// completed prompt memo while sizing the encoder.
    /// `limits.beside` can additionally reserve a caller's larger external stage.
    /// Model loading and framework option parsing remain separate checked boundaries.
    pub(super) async fn from_prepared(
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
        // Refuse incompatible allocations before placing any weight. The maximum text plan
        // also checks the largest source spans; shorter requests derive their own work later.
        let envelope = Envelope::<R, K>::new(capacity)?;
        let maximum = envelope.check_maximum::<T, A, V>()?;
        let weights::Prepared { weights, text } = prepared;
        device.upload(weights.resident())?;
        device.admit(weights.resident())?.landed().await?;
        let conditioner = Conditioner::from_resident(weights.denoiser(), device.clone()).await?;
        let denoiser =
            denoiser::Denoiser::from_resident(weights.denoiser(), device.clone()).await?;
        let video = video::Decoder::from_resident(weights.video(), device.clone()).await?;
        let audio = audio::Decoder::from_resident(weights.audio(), device.clone()).await?;
        let reserved = device.with_device(|device| {
            let prepared = request::Prepared::<R, K, T, A, V>::new(
                &envelope,
                maximum,
                &vec![[0.0; 3]; maximum.key_count()],
                weights.inputs().transformer().rope_theta(),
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
        // This real allocation set subtracts the memo's cost while the encoder chooses its
        // prefix. It is retired before returning; later model calls retain the real memo.
        let encoder = Arc::new(text::Encoder::from_prepared(text, device.clone(), limits).await?);
        drop(reserved);
        Ok(Arc::new(Self {
            weights,
            envelope,
            device,
            encoder,
            conditioner,
            denoiser,
            video,
            audio,
        }))
    }

    pub(super) fn inputs(&self) -> &furiosa_opt_models::models::diffusion::minimax_h3::Inputs {
        self.weights.inputs()
    }

    pub(super) fn device(&self) -> &SharedDevice {
        &self.device
    }

    /// Prepare prompt metadata within the enclosing Session request lease.
    pub(super) fn prepare_text(&self, tokens: &[i32]) -> io::Result<text::Prepared> {
        self.encoder.prepare(tokens)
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

    /// The model request supplies one checked plan and contiguous BF16 prompt rows.
    /// Preserve that boundary without running the encoder again. One replicated upload supplies
    /// row views to the same conditioner used by token-ID preparation.
    pub(super) async fn prepare_encoded(
        self: &Arc<Self>,
        plan: Plan,
        positions: &[[f64; 3]],
        encoded: &[bf16],
    ) -> io::Result<PreparedDenoiser<N, R, K, T, A, V>> {
        let prepared = request::Prepared::<R, K, T, A, V>::new(
            &self.envelope,
            plan,
            positions,
            self.weights.inputs().transformer().rope_theta(),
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
        self.finish_preparation(prepared, encoded).await
    }

    async fn finish_preparation(
        self: &Arc<Self>,
        prepared: request::Prepared<R, K, T, A, V>,
        encoded: Vec<HbmBuffer>,
    ) -> io::Result<PreparedDenoiser<N, R, K, T, A, V>> {
        let plan = prepared.plan();
        // Encoder caches and streamed copies have retired. Only its completed output rows
        // coexist with conditioning metadata; joint transports never burden the encoder probe.
        let request = self
            .device
            .with_device(|device| block_on(request::Request::upload(prepared, device)))?;
        let text = self.conditioner.prepare(plan, encoded).await?;
        let state = Arc::new(denoiser::State::new(request, text)?);
        Ok(PreparedDenoiser {
            owner: Arc::clone(self),
            state,
        })
    }

    /// Prepare media while the Session retains admission through completed host conversion.
    pub(super) async fn prepare_video(&self, input: video::Input) -> io::Result<video::Prepared> {
        self.video.prepare(input).await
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
    ) -> io::Result<audio::Prepared> {
        self.audio.prepare(input).await
    }

    pub(super) async fn decode_audio(&self, input: audio::Prepared) -> io::Result<audio::Output> {
        self.audio.decode(input).await
    }
}

/// Immutable prepared denoiser state retained by the model memo and every in-flight call.
/// Session owns admission; these Arc handles retain weights and transports through completion.
pub(super) struct PreparedDenoiser<const N: usize, R: AxisName, K: AxisName, T: AxisName, A, V> {
    owner: Arc<Core<N, R, K, T, A, V>>,
    state: Arc<denoiser::State<R, K, T, A, V>>,
}

impl<const N: usize, R: AxisName, K: AxisName, T: AxisName, A, V> Clone
    for PreparedDenoiser<N, R, K, T, A, V>
{
    fn clone(&self) -> Self {
        Self {
            owner: Arc::clone(&self.owner),
            state: Arc::clone(&self.state),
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
> PreparedDenoiser<N, R, K, T, A, V>
{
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
