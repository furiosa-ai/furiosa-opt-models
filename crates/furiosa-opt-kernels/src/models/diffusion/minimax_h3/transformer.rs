//! H3's checkpoint-named refiner and joint-block weight compositions.
//!
//! Joint attention takes fourteen heads per chip, orders Q/K features for partial rotary and
//! gathers rows in nonuniform tiles. The refiner replicates all heads on four chips and keeps
//! checkpoint feature order. These owning trees reuse public loaders and numerical leaves.
//! The refiner uses a finite text envelope; joint Live execution uses [`super::joint::Context`].
//! Request state supplies visibility and runtime lengths separately from these weights.

use super::Placement;
use super::embeddings::{Chips, EPSILON, Time, Width};
use super::packing::{DEFAULT_GATHER_TILES, GATHER_BODY, GATHER_HEAD};
use crate::Module;
use crate::modules::generic::{Collection, Layers, Named};
use crate::modules::parallel::{Exchanged, Gathered};
use crate::modules::{attention, diffusion, feedforward};
use crate::ops::functional::activation::SwiGlu;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::activation::swiglu::GateUp;
use crate::ops::functional::attention::{Attention, Flash, Strategy, flash, full, geometry};
use crate::ops::functional::linear::collective::InTiles;
use crate::ops::functional::linear::{Linear, grouped, modulation};
use crate::ops::functional::normalization::adaptive::gated;
use crate::ops::functional::normalization::{AdaptiveRms, RmsNorm};
use crate::tensor::Weight;
use crate::tensor::live::Live;
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::Parallelism;
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
pub use prefix::Prefix;
use std::marker::PhantomData;

mod prefix;

type ChipsOf<P> = <P as Parallelism>::Chip;
type Local<W> = <Placement as Parallelism>::Local<W>;

/// Joint attention and feed-forward residuals, with exact checkpoint names for all children.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type Block<W = Width, A = Attended, F = Expanded, T = Time, X = Hbm, Tiles = GatherTiles> =
    diffusion::Adaptive<
        Named<"adaln_proj.linear", Modulation<T, W, X>>,
        Named<"attn", BlockAttention<W, A, X, Tiles>>,
        Named<"mlp", BlockFeedForward<W, F, X>>,
        Named<"norm1", AdaptiveNorm<W, X>>,
        gated::Add,
        Named<"norm2", AdaptiveNorm<W, X>>,
    >;

/// Packed joined QKV, explicit head norms, optimized attention and whole head-to-row exchange.
/// The Live call uses [`super::joint::Context`]; the adaptive block also binds request spans
/// through [`super::denoiser::WithSpans`]. Loading alone does not validate the numerical call.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type BlockAttention<W = Width, A = Attended, X = Hbm, Tiles = GatherTiles> = attention::Full<
    LiveNormalizedQkv<
        attention::NormalizedQkv<
            Named<
                "qkv_proj",
                Gathered<
                    full::Joined<
                        full::Projection<
                            GroupedLinear<W, full::Joint<Local<A>>, X>,
                            flash::Head,
                            Rotated,
                            { full::QkvSource::Sharded },
                        >,
                    >,
                    Placement,
                    Tiles,
                >,
            >,
            Named<"q_norm", HeadNorm<Rotated, X>>,
            Named<"k_norm", HeadNorm<Rotated, X>>,
        >,
    >,
    Attention<PhantomData<Heads<Local<A>>>, F32<SCALE>, { Strategy::Items }, { Flash::SinglePass }>,
    Named<"out_proj", Exchanged<GroupedLinear<A, W, X>, Placement>>,
>;

/// Lift a [`attention::NormalizedQkv`] composition over the shared live interval returned by its projection.
/// The existing projection, gain loading, residency tree and three child state slots are reused.
/// Both normalization children must preserve their input interval. Their tile-padding contracts
/// still apply; this wrapper neither initializes nor exposes the allocation tail.
#[derive(Debug, DeviceSend)]
pub struct LiveNormalizedQkv<M>(pub M);

impl<X, Q, K, V, NQ, NK, P, QN, KN, R: AxisName> Module<&X>
    for LiveNormalizedQkv<attention::NormalizedQkv<P, QN, KN>>
where
    P: for<'x> Module<&'x X, Output = Live<(Q, K, V), R>>,
    QN: for<'x> Module<Live<&'x Q, R>, Output = Live<NQ, R>>,
    KN: for<'x> Module<Live<&'x K, R>, Output = Live<NK, R>>,
{
    type Output = Live<(NQ, NK, V), R>;

    fn forward(&self, device: &mut Device, input: &X) -> Self::Output {
        let projected = self.0.projection.forward(&mut *device, input);
        let interval = projected.with(());
        let (query, key, value) = projected.into_value();
        let query = self
            .0
            .query_norm
            .forward(&mut *device, interval.with(&query));
        let key = self.0.key_norm.forward(device, interval.with(&key));
        interval.with((query.into_value(), key.into_value(), value))
    }
}

/// Replicated K-grouped gate/up and down matrices, with `bf16(bf16(silu(gate)) * up)` products.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type BlockFeedForward<W = Width, F = Expanded, X = Hbm> = Prefix<
    feedforward::Mlp<
        Named<"fc1", GroupedLinear<W, GateUp<F>, X>>,
        SwiGlu,
        Named<"fc2", GroupedLinear<F, W, X>>,
    >,
>;

/// A quarter of every one of the eighteen modulation chunks on each chip.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type Modulation<T = Time, W = Width, X = Hbm> = modulation::Projection<
    T,
    W,
    Chips,
    Local<W>,
    <X as Memory>::Tensor<bf16, Chips, m![{ Symbol<modulation::Modulations<Local<W>>> }, T]>,
    <X as Memory>::Tensor<f32, Chips, m![{ Symbol<modulation::Modulations<Local<W>>> }, 1 # 8]>,
>;

/// Packed adaptive RMS normalization with the family's epsilon.
pub type AdaptiveNorm<W = Width, X = Hbm> =
    AdaptiveRms<W, EPSILON, Chips, <X as Memory>::Tensor<bf16, Chips, m![W]>>;

/// Unroll an explicit constant range when the device compiler cannot unroll enumeration.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct UnrolledRange;

impl<X, C, Ctx: Copy> Module<(X, Ctx)> for Layers<C, UnrolledRange>
where
    C: Collection<(X, Ctx), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (mut hidden, ctx): (X, Ctx)) -> X {
        if C::COUNT > 0 {
            #[unroll]
            for index in 0..C::COUNT {
                hidden = self.layers.apply(&mut *device, (hidden, ctx), index);
            }
        }
        hidden
    }
}

impl<'s, X, LayerState, C, const N: usize, Env: Copy> Module<(X, Env, &'s mut [LayerState; N])>
    for Layers<C, UnrolledRange>
where
    C: Collection<(X, Env, &'s mut LayerState), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (mut hidden, env, state): (X, Env, &'s mut [LayerState; N]),
    ) -> X {
        const { assert!(C::COUNT == N, "one state slot for each layer") };
        if N > 0 {
            let mut slots = state.iter_mut();
            #[unroll]
            for index in 0..N {
                // The explicit constant range is the device compiler's unroll boundary. The
                // iterator lends disjoint state slots for the full call lifetime.
                let slot = slots.next().expect("one state slot for each layer");
                hidden = self.layers.apply(&mut *device, (hidden, env, slot), index);
            }
        }
        hidden
    }
}

/// Refiner layer stack followed by its final normalization.
#[derive(Debug, DeviceSend)]
pub struct RefinerStack<Blocks, FinalNorm>(pub Blocks, pub FinalNorm);

impl<Args, Y, Z, Blocks, FinalNorm> Module<Args> for RefinerStack<Blocks, FinalNorm>
where
    Blocks: Module<Args, Output = Y>,
    FinalNorm: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, args: Args) -> Z {
        let hidden = self.0.forward(&mut *device, args);
        self.1.forward(device, &hidden)
    }
}

/// Pre-norm attention and feed-forward residuals with `norm1`/`attn`/`norm2`/`mlp` weights.
#[derive(Debug, DeviceSend)]
pub struct RefinerBlock<Attention, FeedForward, Norm, Add> {
    pub norm1: Norm,
    pub attn: Attention,
    pub attention_add: Add,
    pub norm2: Norm,
    pub mlp: FeedForward,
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
#[derive(Clone, Debug, DeviceSend)]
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
pub type Refiner<W = Width, A = Attended, F = Expanded, X = Hbm, P = Placement> = RefinerStack<
    Named<"blocks", Layers<[RefinerLayer<W, A, F, X, P>; REFINER_DEPTH], UnrolledRange>>,
    Named<"final_norm", Norm<W, X, P>>,
>;

/// Refiner layers use H3's `norm1`/`attn`/`norm2`/`mlp` names and no modulation or rotary.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type RefinerLayer<W = Width, A = Attended, F = Expanded, X = Hbm, P = Placement> =
    RefinerBlock<RefinerAttention<W, A, X, P>, RefinerFeedForward<W, F, X, P>, Norm<W, X, P>, Add>;

/// Every chip refines the same text with all heads; no inter-chip gather or exchange is needed.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type RefinerAttention<W = Width, A = Attended, X = Hbm, P = Placement> = attention::Full<
    Unpositioned<
        attention::NormalizedQkv<
            Named<
                "qkv_proj",
                full::Projection<
                    Dense<W, full::Joint<A>, X, P>,
                    flash::Head,
                    Unrotated,
                    { full::QkvSource::Replicated },
                >,
            >,
            Named<"q_norm", HeadNorm<Unrotated, X, P>>,
            Named<"k_norm", HeadNorm<Unrotated, X, P>>,
        >,
    >,
    Attention<PhantomData<Heads<A>>, F32<SCALE>, { Strategy::Items }, { Flash::SinglePass }>,
    Named<"out_proj", Dense<A, W, X, P>>,
>;

/// Replicated ordinary dense matrices for the text-only refiner.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type RefinerFeedForward<W = Width, F = Expanded, X = Hbm, P = Placement> = feedforward::Mlp<
    Named<"fc1", Dense<W, GateUp<F>, X, P>>,
    SwiGlu,
    Named<"fc2", Dense<F, W, X, P>>,
>;

/// The gain is FP32, reordered with Q/K, and epsilon is generated on every chip during loading.
pub type HeadNorm<R = Rotated, X = Hbm, P = Placement> = full::HeadNorm<
    flash::Head,
    ChipsOf<P>,
    <X as Memory>::Tensor<f32, ChipsOf<P>, m![{ Symbol<flash::Head> }]>,
    <X as Memory>::Tensor<f32, ChipsOf<P>, m![1]>,
    EPSILON,
    R,
>;

pub type Norm<W = Width, X = Hbm, P = Placement> = RmsNorm<
    W,
    EPSILON,
    ChipsOf<P>,
    Weight<m![W], ChipsOf<P>, <X as Memory>::Tensor<bf16, ChipsOf<P>, m![W]>>,
>;

/// Linear projection with K-grouped weights.
pub type GroupedLinear<I, O, X = Hbm> = Linear<I, O, Chips, grouped::Grouped<I, O, Chips, X>>;

pub type Dense<I, O, X = Hbm, P = Placement> =
    Linear<I, O, ChipsOf<P>, <X as Memory>::Tensor<bf16, ChipsOf<P>, m![O, I]>>;

/// Maximum-2048 gather allocation: one 256-row first tile and ten 1024-row bodies.
pub type GatherTiles = InTiles<GATHER_BODY, DEFAULT_GATHER_TILES, GATHER_HEAD>;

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
