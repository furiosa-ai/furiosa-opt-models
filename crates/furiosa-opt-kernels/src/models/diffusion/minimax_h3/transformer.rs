//! H3's checkpoint-named text refiner.
//!
//! The refiner replicates all heads on four chips, keeps checkpoint feature order and uses a finite
//! text envelope. Request state supplies visibility and runtime lengths separately from its weights.

use super::embeddings::{EPSILON, Width};
use crate::Module;
use crate::functional::activation::swiglu::GateUp;
pub use crate::functional::attention::flash::{Head, KeyCount, Span, Visible};
use crate::functional::attention::{Flash, Strategy, full, geometry};
use crate::models::diffusion::minimax_h3::embeddings::Chips;
use crate::modules::activation::SwiGlu;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::elementwise::Add;
use crate::modules::identity::{First, Identity};
use crate::modules::linear::Linear;
use crate::modules::normalization::{RmsNorm, head};
use crate::modules::{attention, feedforward};
use crate::tensor::Parameter;
use crate::tensor::Weight;
use crate::tensor::memory::{Dram, Memory, Transfer};
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Refiner layer stack followed by its final normalization.
#[derive(Debug, DeviceSend, Transfer)]
pub struct RefinerStack<Blocks, FinalNorm> {
    pub blocks: Blocks,
    pub final_norm: FinalNorm,
}

/// Pre-norm attention and feed-forward residuals with `norm1`/`attn`/`norm2`/`mlp` weights.
#[derive(Debug, DeviceSend, Transfer)]
pub struct RefinerBlock<Attention, FeedForward, Norm, Add> {
    pub norm1: Norm,
    pub attn: Attention,
    #[transfer(flatten)]
    pub attention_add: Add,
    pub norm2: Norm,
    pub mlp: FeedForward,
    #[transfer(flatten)]
    pub mlp_add: Add,
}

impl<X, N1, A, H, N2, F, O, Attention, FeedForward, Norm, Add, Ctx> Module<(X, Ctx)>
    for RefinerBlock<Attention, FeedForward, Norm, Add>
where
    Norm: for<'x> Module<&'x X, Output = N1> + for<'h> Module<&'h H, Output = N2>,
    Attention: for<'y> Module<(&'y N1, Ctx), Output = A>,
    FeedForward: for<'y> Module<&'y N2, Output = F>,
    Add: for<'x, 'a> Module<(&'x X, &'a A), Output = H>
        + for<'h, 'f> Module<(&'h H, &'f F), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, ctx): (X, Ctx)) -> O {
        let normalized = self.norm1.forward(&mut *device, &input);
        let branch = self.attn.forward(&mut *device, (&normalized, ctx));
        let hidden = self.attention_add.forward(&mut *device, (&input, &branch));
        let normalized = self.norm2.forward(&mut *device, &hidden);
        let branch = self.mlp.forward(&mut *device, &normalized);
        self.mlp_add.forward(device, (&hidden, &branch))
    }
}

/// Two checkpoint-named pre-norm text layers, followed by the final RMS norm.
///
/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
pub type Refiner<W = Width, A = Attended, F = Expanded, X = Dram> =
    RefinerStack<[RefinerLayer<W, A, F, X>; REFINER_DEPTH], Norm<W, X>>;

/// Refiner layers use H3's `norm1`/`attn`/`norm2`/`mlp` names and no modulation or rotary.
///
/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
pub type RefinerLayer<W = Width, A = Attended, F = Expanded, X = Dram> =
    RefinerBlock<RefinerAttention<W, A, X>, RefinerFeedForward<W, F, X>, Norm<W, X>, Add>;

/// Every chip refines the same text with all heads; no inter-chip gather or exchange is needed.
///
/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
pub type RefinerAttention<W = Width, A = Attended, X = Dram> = attention::Attention<
    attention::Positioned<
        attention::NormalizedQkv<
            Linear<
                full::JointWeight<
                    Weight<
                        W,
                        full::Joint<A>,
                        Chips,
                        <X as Memory>::Tensor<bf16, Chips, m![{ Symbol<full::Joint<A>> }, W]>,
                    >,
                    Head,
                    Unrotated,
                >,
            >,
            HeadNorm<Unrotated, X>,
            HeadNorm<Unrotated, X>,
        >,
        First,
    >,
    Identity,
    DotProduct<PhantomData<Heads<A>>, F32<SCALE>, { Strategy::Items }, { Flash::SinglePass }>,
    Dense<A, W, X>,
    "out_proj",
>;

/// Replicated ordinary dense matrices for the text-only refiner.
///
/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
pub type RefinerFeedForward<W = Width, F = Expanded, X = Dram> =
    feedforward::Mlp<Dense<W, GateUp<F>, X>, SwiGlu, Dense<F, W, X>>;

/// The gain is FP32, reordered with Q/K, and epsilon is generated on every chip during loading.
pub type HeadNorm<R = Rotated, X = Dram> = head::HeadNorm<
    Head,
    Chips,
    <X as Memory>::Tensor<f32, Chips, m![{ Symbol<Head> }]>,
    <X as Memory>::Tensor<f32, Chips, m![1]>,
    EPSILON,
    R,
>;

pub type Norm<W = Width, X = Dram> = RmsNorm<
    W,
    F32<EPSILON>,
    Chips,
    Parameter<m![W], Chips, <X as Memory>::Tensor<bf16, Chips, m![W]>>,
>;

pub type Dense<I, O, X = Dram> =
    Linear<Weight<I, O, Chips, <X as Memory>::Tensor<bf16, Chips, m![O, I]>>>;

/// Score multiplier fixed by the 128-feature heads.
pub const SCALE: usize = geometry::scale(Head::SIZE);
pub(super) const REFINER_DEPTH: usize = 2;

axes![
    Attended = 7168,
    Expanded = 14336,
    Rotated = 96,
    Unrotated = 0
];

/// Number of 128-feature heads represented by an attended feature width.
#[derive(Clone, Debug)]
pub struct Heads<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Heads<W> {
    const NAME: Ident = Ident::new("Heads");
    const SIZE: usize = {
        assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(Head::SIZE));
        W::SIZE / Head::SIZE
    };
}
