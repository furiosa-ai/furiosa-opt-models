//! Spectrogram encoding uses two temporal convolutions and unmasked self attention.

use super::Ids;
use crate::Module;
use crate::ops::convolution::Half;
use crate::tensor::memory::Rows;
use furiosa_opt_std::prelude::*;

/// Spectrogram embedding, unmasked transformer layers, and final normalization.
#[derive(DeviceSend)]
pub struct Encoder<Embedding, Layers, Norm> {
    /// Convolutional frontend and absolute-position embedding.
    pub embedding: Embedding,
    /// Unmasked self-attention and feed-forward layers.
    pub layers: Layers,
    /// Final per-frame layer normalization.
    pub norm: Norm,
}

impl<Embedding, Layer, Norm, Mel: AxisName, Frames: AxisName, Width: AxisName, const DEPTH: usize>
    Module<&mut Input<Mel, Frames>> for Encoder<Embedding, [Layer; DEPTH], Norm>
where
    Embedding: for<'x> Module<
            (&'x Features<Mel, Frames>, &'x Ids<Half<Frames>>),
            Output = Rows<f32, Half<Frames>, Width>,
        >,
    Layer:
        for<'x> Module<&'x Rows<f32, Half<Frames>, Width>, Output = Rows<f32, Half<Frames>, Width>>,
    Norm:
        for<'x> Module<&'x Rows<f32, Half<Frames>, Width>, Output = Rows<f32, Half<Frames>, Width>>,
{
    type Output = Rows<f32, Half<Frames>, Width>;

    fn forward(&self, device: &mut Device, input: &mut Input<Mel, Frames>) -> Self::Output {
        let mut hidden = self
            .embedding
            .forward(&mut *device, (&input.features, &input.positions));
        if DEPTH > 0 {
            #[unroll]
            for index in 0..DEPTH {
                hidden = self.layers[index].forward(&mut *device, &hidden);
            }
        }
        self.norm.forward(device, &hidden)
    }
}

/// Preprocessed mel features in channel, frame order.
pub type Features<Mel, Frames> = HbmTensor<f32, m![1], m![Mel, Frames]>;

/// Mel features and absolute positions for the temporally downsampled rows.
#[derive(DeviceSend)]
pub struct Input<Mel: AxisName, Frames: AxisName> {
    /// Caller-preprocessed log-mel spectrogram.
    pub features: Features<Mel, Frames>,
    /// Position indices after the stride-two convolution.
    pub positions: Ids<Half<Frames>>,
}
