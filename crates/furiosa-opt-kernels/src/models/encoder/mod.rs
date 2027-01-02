//! Encoder families and the layers they share.

use crate::Module;
use crate::functional::embedding::scatter;
use crate::modules::{attention, language, normalization::LayerNorm, transformer};
use crate::tensor::memory::Transfer;
use crate::tensor::prelude::*;

pub mod bert;
pub mod clip;
pub mod siglip;
pub mod xlm_roberta;

/// Row-wise L2 normalization using affine-free [`LayerNorm`].
pub(super) type L2Norm = LayerNorm<(), HbmTensor<f32, m![1], m![1]>>;

pub(super) type NormalizedEncoder<
    Embedding,
    Qkv,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    const DEPTH: usize,
> = language::Backbone<
    Embedding,
    [transformer::PreNorm<attention::Attention<Qkv, Attend, Project, "out_proj">, Mlp, Norm, Add>;
        DEPTH],
    Norm,
>;

/// Returns both body features and the head output computed from those features.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct FeatureHead<Body, Head> {
    pub body: Body,
    pub head: Head,
}

impl<Args, X, O, Body, Head> Module<Args> for FeatureHead<Body, Head>
where
    Body: Module<Args, Output = X>,
    Head: for<'x> Module<&'x X, Output = O>,
{
    type Output = (X, O);

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let hidden = self.body.forward(&mut *device, args);
        let output = self.head.forward(device, &hidden);
        (hidden, output)
    }
}

/// Applies the layers and the final norm, copying selected layer inputs out as features.
#[derive(DeviceSend)]
pub struct TappedStack<Embedding, Layers, Norm> {
    pub embedding: Embedding,
    pub layers: Layers,
    pub norm: Norm,
}

/// Applies each context-free layer in order, copying every layer's input out as features.
impl<I, Embedding, Layer, Norm, D: MaterializableScalar, S: M, const COUNT: usize>
    Module<(
        I,
        &mut [HbmTensor<D, m![1], S>; COUNT],
        &mut HbmTensor<D, m![1], S>,
    )> for TappedStack<Embedding, [Layer; COUNT], Norm>
where
    Embedding: Module<I, Output = HbmTensor<D, m![1], S>>,
    Layer: for<'x> Module<&'x HbmTensor<D, m![1], S>, Output = HbmTensor<D, m![1], S>>,
    Norm: Module<HbmTensor<D, m![1], S>, Output = HbmTensor<D, m![1], S>>,
{
    type Output = HbmTensor<D, m![1], S>;

    fn forward(
        &self,
        device: &mut Device,
        (input, features, last): (I, &mut [Self::Output; COUNT], &mut Self::Output),
    ) -> Self::Output {
        let mut hidden = self.embedding.forward(&mut *device, input);
        if COUNT > 0 {
            #[expect(
                clippy::needless_range_loop,
                reason = "device unrolling requires indexed loops"
            )]
            #[unroll]
            for index in 0..COUNT {
                scatter(&mut *device, (&hidden, &mut features[index]));
                hidden = self.layers[index].forward(&mut *device, &hidden);
            }
        }
        scatter(&mut *device, (&hidden, last));
        self.norm.forward(device, hidden)
    }
}

/// Applies each layer in order with the call's context, copying every layer's input out as features.
impl<I, Embedding, Layer, Norm, D: MaterializableScalar, S: M, const COUNT: usize, Ctx: Copy>
    Module<(
        (
            I,
            &mut [HbmTensor<D, m![1], S>; COUNT],
            &mut HbmTensor<D, m![1], S>,
        ),
        Ctx,
    )> for TappedStack<Embedding, [Layer; COUNT], Norm>
where
    Embedding: Module<I, Output = HbmTensor<D, m![1], S>>,
    Layer: Module<(HbmTensor<D, m![1], S>, Ctx), Output = HbmTensor<D, m![1], S>>,
    Norm: Module<HbmTensor<D, m![1], S>, Output = HbmTensor<D, m![1], S>>,
{
    type Output = HbmTensor<D, m![1], S>;

    fn forward(
        &self,
        device: &mut Device,
        ((input, features, last), ctx): ((I, &mut [Self::Output; COUNT], &mut Self::Output), Ctx),
    ) -> Self::Output {
        let mut hidden = self.embedding.forward(&mut *device, input);
        if COUNT > 0 {
            #[expect(
                clippy::needless_range_loop,
                reason = "device unrolling requires indexed loops"
            )]
            #[unroll]
            for index in 0..COUNT {
                scatter(&mut *device, (&hidden, &mut features[index]));
                hidden = self.layers[index].forward(&mut *device, (hidden, ctx));
            }
        }
        scatter(&mut *device, (&hidden, last));
        self.norm.forward(device, hidden)
    }
}

/// Capture selected layer inputs without allocating every intermediate activation.
impl<
    I,
    Embedding,
    Layer,
    Norm,
    D: MaterializableScalar,
    S: M,
    const DEPTH: usize,
    const COUNT: usize,
    Ctx: Copy,
>
    Module<(
        (I, (&[usize; COUNT], &mut [HbmTensor<D, m![1], S>; COUNT])),
        Ctx,
    )> for TappedStack<Embedding, [Layer; DEPTH], Norm>
where
    Embedding: Module<I, Output = HbmTensor<D, m![1], S>>,
    Layer: Module<(HbmTensor<D, m![1], S>, Ctx), Output = HbmTensor<D, m![1], S>>,
    Norm: Module<HbmTensor<D, m![1], S>, Output = HbmTensor<D, m![1], S>>,
{
    type Output = HbmTensor<D, m![1], S>;

    fn forward(
        &self,
        device: &mut Device,
        ((input, (indices, features)), ctx): (
            (I, (&[usize; COUNT], &mut [Self::Output; COUNT])),
            Ctx,
        ),
    ) -> Self::Output {
        let mut hidden = self.embedding.forward(&mut *device, input);
        if DEPTH > 0 {
            #[unroll]
            for index in 0..DEPTH {
                if COUNT > 0 {
                    #[unroll]
                    for capture in 0..COUNT {
                        if indices[capture] == index {
                            scatter(&mut *device, (&hidden, &mut features[capture]));
                        }
                    }
                }
                hidden = self.layers[index].forward(&mut *device, (hidden, ctx));
            }
        }
        if COUNT > 0 {
            #[unroll]
            for capture in 0..COUNT {
                if indices[capture] == DEPTH {
                    scatter(&mut *device, (&hidden, &mut features[capture]));
                }
            }
        }
        self.norm.forward(device, hidden)
    }
}
