//! Speech models on the device: a talker's codec frames into waveforms, and a reference clip into
//! the speaker embedding and the codec frames a talker's prompt reads.

pub mod encoder;
pub mod qwen3_tts;
pub mod speaker;

use crate::load;
use crate::registry::Implementation;
use crate::weights::Weights;
use furiosa_opt_models::load::{Checkpoint, Context, Load, LoadError};
use furiosa_opt_models::models::Class;
use furiosa_opt_std::prelude::Device;
use safetensors::Dtype;
use std::future::Future;
use std::io;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::pin::Pin;

/// A speech decoder model tree that decodes codec frames into waveform samples.
pub trait Model: Send + Sync {
    const GROUPS: usize;
    const ENTRIES: usize;
    const SAMPLES: usize;
    const RATE: usize;

    fn decode<'a>(
        &'a self,
        device: &'a mut Device,
        codes: &'a [i32],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<f32>>> + Send + 'a>>;

    fn decode_context<'a>(
        &'a self,
        device: &'a mut Device,
        codes: &'a [i32],
        context: usize,
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<f32>>> + Send + 'a>> {
        Box::pin(async move {
            let mut wave = self.decode(device, codes).await?;
            let drop = context.saturating_mul(Self::SAMPLES).min(wave.len());
            Ok(wave.split_off(drop))
        })
    }

    fn decode_batch<'a>(
        &'a self,
        device: &'a mut Device,
        items: &'a [(&'a [i32], usize)],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<Vec<f32>>>> + Send + 'a>> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(items.len());
            for &(codes, context) in items {
                out.push(self.decode_context(device, codes, context).await?);
            }
            Ok(out)
        })
    }
}

/// Choices for building a stateless [`Vocoder`].
#[derive(Clone, Debug, Default)]
pub struct Options {
    chips: Option<NonZeroUsize>,
    architecture: Option<&'static str>,
}

impl Options {
    pub fn new() -> Self {
        Self::default()
    }

    /// Run onto `chips` chips instead of the one count the selected vocoder allows; refuses zero.
    pub fn chips(self, chips: usize) -> Result<Self, LoadError> {
        Ok(Self {
            chips: Some(load::non_zero_chips(chips)?),
            ..self
        })
    }

    /// Select the architecture `name` instead of the one the checkpoint's config names.
    pub fn architecture(self, name: &str) -> Result<Self, LoadError> {
        Ok(Self {
            architecture: Some(load::listed_architecture(name)?),
            ..self
        })
    }
}

/// Stateless speech decoder backend stored inside [`Vocoder`].
pub(crate) trait Served: Send + Sync {
    fn groups(&self) -> usize;
    fn entries(&self) -> usize;
    fn samples(&self) -> usize;
    fn rate(&self) -> usize;

    fn load(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
        scope: &str,
    ) -> Result<Weights, LoadError>;

    fn decode<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        codes: &'a [i32],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<f32>>> + Send + 'a>>;

    fn decode_context<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        codes: &'a [i32],
        context: usize,
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<f32>>> + Send + 'a>>;

    fn decode_batch<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        items: &'a [(&'a [i32], usize)],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<Vec<f32>>>> + Send + 'a>>;
}

pub(crate) struct Stateless<V>(PhantomData<fn() -> V>);

impl<V> Stateless<V> {
    pub(crate) fn new() -> Self {
        Self(PhantomData)
    }
}

impl<V: for<'a> Load<&'a Checkpoint> + Model + 'static> Served for Stateless<V> {
    fn groups(&self) -> usize {
        V::GROUPS
    }

    fn entries(&self) -> usize {
        V::ENTRIES
    }

    fn samples(&self) -> usize {
        V::SAMPLES
    }

    fn rate(&self) -> usize {
        V::RATE
    }

    fn load(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
        scope: &str,
    ) -> Result<Weights, LoadError> {
        let mut context = Context::new(device);
        let tree = context.field("", scope, |cx| V::load(cx, checkpoint))?;
        Ok(Weights::new(tree))
    }

    fn decode<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        codes: &'a [i32],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<f32>>> + Send + 'a>> {
        Box::pin(async move { weights.of::<V>()?.decode(device, codes).await })
    }

    fn decode_context<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        codes: &'a [i32],
        context: usize,
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<f32>>> + Send + 'a>> {
        Box::pin(async move {
            weights
                .of::<V>()?
                .decode_context(device, codes, context)
                .await
        })
    }

    fn decode_batch<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        items: &'a [(&'a [i32], usize)],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<Vec<f32>>>> + Send + 'a>> {
        Box::pin(async move { weights.of::<V>()?.decode_batch(device, items).await })
    }
}

/// Stateless speech decoder executable selected from a checkpoint's config and [`Options`]; owns
/// no device weights and runs against caller-owned [`Weights`].
pub struct Vocoder {
    served: Box<dyn Served>,
    architecture: &'static str,
    implementation: &'static Implementation,
    scope: &'static str,
    precision: Dtype,
    chips: usize,
}

impl Vocoder {
    /// Select and validate a speech decoder from `checkpoint`'s config and `options`, reading no
    /// weights and requiring no device.
    pub fn new(checkpoint: &Checkpoint, options: Options) -> Result<Self, LoadError> {
        let (architecture, implementations) =
            load::resolve_architecture(checkpoint, options.architecture)?;
        let (implementation, scope) =
            Implementation::choose_vocoder(architecture, implementations, checkpoint)?;
        let chips = implementation.chips();
        if options.chips.is_some_and(|chosen| chosen.get() != chips) {
            return Err(LoadError::Unsupported {
                name: "chips".into(),
                reason: "every implementation runs on one chip".into(),
            });
        }
        Ok(Self {
            served: implementation.serve_vocoder(),
            architecture,
            implementation,
            scope,
            precision: Dtype::BF16,
            chips,
        })
    }

    pub fn architecture(&self) -> &'static str {
        self.architecture
    }

    pub fn size(&self) -> &'static str {
        self.implementation.size()
    }

    pub fn class(&self) -> Class {
        self.implementation.class()
    }

    pub fn precision(&self) -> Dtype {
        self.precision
    }

    pub fn chips(&self) -> usize {
        self.chips
    }

    pub fn groups(&self) -> usize {
        self.served.groups()
    }

    pub fn entries(&self) -> usize {
        self.served.entries()
    }

    pub fn samples(&self) -> usize {
        self.served.samples()
    }

    pub fn rate(&self) -> usize {
        self.served.rate()
    }

    /// Load this vocoder's weights strictly from `checkpoint` into HBM of `device`.
    pub fn load(&self, device: &mut Device, checkpoint: &Checkpoint) -> Result<Weights, LoadError> {
        self.served.load(device, checkpoint, self.scope)
    }

    /// Decode `codes` into 24 kHz FP32 waveform samples using caller-owned `weights`.
    pub fn decode<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        codes: &'a [i32],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<f32>>> + Send + 'a>> {
        self.served.decode(device, weights, codes)
    }

    /// Decode `codes` past the leading `context` context frames using caller-owned `weights`.
    pub fn decode_context<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        codes: &'a [i32],
        context: usize,
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<f32>>> + Send + 'a>> {
        self.served.decode_context(device, weights, codes, context)
    }

    /// Decode a batch of `(codes, context)` clips using caller-owned `weights`.
    pub fn decode_batch<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        items: &'a [(&'a [i32], usize)],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<Vec<f32>>>> + Send + 'a>> {
        self.served.decode_batch(device, weights, items)
    }
}
