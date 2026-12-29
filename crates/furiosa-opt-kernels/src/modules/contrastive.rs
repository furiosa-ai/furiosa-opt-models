//! The scores of a contrastive pair of towers: each pair of embedding rows' dot product, scaled
//! by a learned factor and shifted by an optional bias.
use crate::tensor::scalar::Scalar;
use furiosa_opt_std::prelude::*;

/// The parameter is a logarithm: scores are exp(log_scale) * text @ image.T + bias.
#[derive(DeviceSend)]
pub struct DotProduct<Bias> {
    /// Logarithm of the multiplier applied to each dot product.
    pub log_scale: Scalar<f32>,
    /// The scalar added to each score, or `()` for none.
    pub bias: Bias,
}

/// Compiled capacity of the text coordinate in the score matrix.
#[derive(Clone, Debug)]
pub struct Text<const N: usize>;

impl<const N: usize> AxisName for Text<N> {
    const NAME: Ident = Ident::new("Text");
    const SIZE: usize = N;
}

/// Compiled capacity of the image coordinate in the score matrix.
#[derive(Clone, Debug)]
pub struct Image<const N: usize>;

impl<const N: usize> AxisName for Image<N> {
    const NAME: Ident = Ident::new("Image");
    const SIZE: usize = N;
}
