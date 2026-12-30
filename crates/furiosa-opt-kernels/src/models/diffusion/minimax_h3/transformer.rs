//! H3's checkpoint-named text refiner.
//!
//! The refiner replicates all heads on four chips, keeps checkpoint feature order and uses a finite
//! text envelope. Request state supplies visibility and runtime lengths separately from its weights.

use super::Placement;
use super::embeddings::{EPSILON, Width};
use crate::Module;
use crate::functional::F32;
use crate::functional::activation::SwiGlu;
use crate::functional::activation::elementwise::add::Add;
use crate::functional::activation::swiglu::GateUp;
use crate::functional::attention::{Attention, Flash, Strategy, flash, full, geometry};
use crate::functional::linear::Linear;
use crate::functional::normalization::RmsNorm;
use crate::modules::{attention, feedforward};
use crate::tensor::Parameter;
use crate::tensor::memory::{Dram, Memory, Transfer};
use crate::tensor::parallel::Parallelism;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

type ChipsOf<P> = <P as Parallelism>::Chip;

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

/// Drops unused attention positions before delegating to the QKV projection.
#[derive(Clone, Debug, DeviceSend, Transfer)]
pub struct Unpositioned<Qkv>(pub Qkv);

impl<X, P, O, Qkv> Module<(X, P)> for Unpositioned<Qkv>
where
    Qkv: Module<X, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, _): (X, P)) -> O {
        self.0.forward(device, input)
    }
}

/// Two checkpoint-named pre-norm text layers, followed by the final RMS norm.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type Refiner<W = Width, A = Attended, F = Expanded, X = Dram, P = Placement> =
    RefinerStack<[RefinerLayer<W, A, F, X, P>; REFINER_DEPTH], Norm<W, X, P>>;

/// Refiner layers use H3's `norm1`/`attn`/`norm2`/`mlp` names and no modulation or rotary.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type RefinerLayer<W = Width, A = Attended, F = Expanded, X = Dram, P = Placement> =
    RefinerBlock<RefinerAttention<W, A, X, P>, RefinerFeedForward<W, F, X, P>, Norm<W, X, P>, Add>;

/// Every chip refines the same text with all heads; no inter-chip gather or exchange is needed.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type RefinerAttention<W = Width, A = Attended, X = Dram, P = Placement> = attention::Full<
    Unpositioned<
        attention::NormalizedQkv<
            full::Projection<Dense<W, full::Joint<A>, X, P>, flash::Head, Unrotated>,
            HeadNorm<Unrotated, X, P>,
            HeadNorm<Unrotated, X, P>,
        >,
    >,
    Attention<PhantomData<Heads<A>>, F32<SCALE>, { Strategy::Items }, { Flash::SinglePass }>,
    Dense<A, W, X, P>,
>;

/// Replicated ordinary dense matrices for the text-only refiner.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type RefinerFeedForward<W = Width, F = Expanded, X = Dram, P = Placement> =
    feedforward::Mlp<Dense<W, GateUp<F>, X, P>, SwiGlu, Dense<F, W, X, P>>;

/// The gain is FP32, reordered with Q/K, and epsilon is generated on every chip during loading.
pub type HeadNorm<R = Rotated, X = Dram, P = Placement> = full::HeadNorm<
    flash::Head,
    ChipsOf<P>,
    <X as Memory>::Tensor<f32, ChipsOf<P>, m![{ Symbol<flash::Head> }]>,
    <X as Memory>::Tensor<f32, ChipsOf<P>, m![1]>,
    EPSILON,
    R,
>;

pub type Norm<W = Width, X = Dram, P = Placement> = RmsNorm<
    W,
    EPSILON,
    ChipsOf<P>,
    Parameter<m![W], ChipsOf<P>, <X as Memory>::Tensor<bf16, ChipsOf<P>, m![W]>>,
>;

pub type Dense<I, O, X = Dram, P = Placement> =
    Linear<I, O, ChipsOf<P>, <X as Memory>::Tensor<bf16, ChipsOf<P>, m![O, I]>>;

/// Score multiplier fixed by the 128-feature heads.
pub const SCALE: usize = geometry::scale(flash::Head::SIZE);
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
        assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(flash::Head::SIZE));
        W::SIZE / flash::Head::SIZE
    };
}

type Local<W> = <Placement as Parallelism>::Local<W>;
