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
use crate::load::{Load, Named};
use crate::modules::parallel::{Exchanged, Gathered};
use crate::modules::{attention, diffusion, feedforward};
use crate::ops::attention::flash;
use crate::ops::attention::{Attention, full, geometry};
use crate::ops::collective::InTiles;
use crate::ops::linear::{Linear, modulation};
use crate::ops::normalization::{AdaptiveRms, RmsNorm};
use crate::ops::pointwise::{SwiGlu, add::Add, gated};
use crate::ops::swiglu::GateUp;
use crate::specialize::attention::{Flash, Strategy};
use crate::tensor::form::{Weight, grouped};
use crate::tensor::live::Live;
use crate::tensor::memory::{Hbm, Memory, residency::Residency};
use crate::tensor::parallel::Parallelism;
use crate::tensor::scalar::F32;
use crate::{Collection, Layers, Module};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

use prefix::Prefix;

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
#[derive(DeviceSend, Load, Residency)]
#[residency(children(M))]
pub struct LiveNormalizedQkv<M>(
    #[load(rename = "")]
    #[residency(transparent)]
    pub M,
);

impl<'s, X, Q, K, V, NQ, NK, PS, QS, KS, P, QN, KN, Env: Copy, R: AxisName>
    Module<&X, Env, &'s mut (PS, QS, KS)> for LiveNormalizedQkv<attention::NormalizedQkv<P, QN, KN>>
where
    P: for<'x> Module<&'x X, Env, &'s mut PS, Output = Live<(Q, K, V), R>>,
    QN: for<'x> Module<Live<&'x Q, R>, Env, &'s mut QS, Output = Live<NQ, R>>,
    KN: for<'x> Module<Live<&'x K, R>, Env, &'s mut KS, Output = Live<NK, R>>,
{
    type Output = Live<(NQ, NK, V), R>;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (projection, query_norm, key_norm): &'s mut (PS, QS, KS),
        input: &X,
    ) -> Self::Output {
        let projected = self
            .0
            .projection
            .forward(&mut *device, env, projection, input);
        let interval = projected.with(());
        let (query, key, value) = projected.into_value();
        let query = self
            .0
            .query_norm
            .forward(&mut *device, env, query_norm, interval.with(&query));
        let key = self
            .0
            .key_norm
            .forward(device, env, key_norm, interval.with(&key));
        interval.with((query.into_value(), key.into_value(), value))
    }
}

/// Replicated K-grouped gate/up and down matrices, with `bf16(bf16(silu(gate)) * up)` products.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type BlockFeedForward<W = Width, F = Expanded, X = Hbm> = feedforward::Mlp<
    Prefix<Named<"fc1", GroupedLinear<W, GateUp<F>, X>>>,
    Prefix<SwiGlu>,
    Prefix<Named<"fc2", GroupedLinear<F, W, X>>>,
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
#[derive(Clone, Copy, Default, DeviceSend, Load, Residency)]
pub struct UnrolledRange;

impl<'s, X, LayerState, C, const N: usize, Env: Copy> Module<X, Env, &'s mut [LayerState; N]>
    for Layers<C, UnrolledRange>
where
    C: Collection<X, Env, &'s mut LayerState, Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        state: &'s mut [LayerState; N],
        mut hidden: X,
    ) -> X {
        const { assert!(C::COUNT == N, "one state slot for each layer") };
        if N > 0 {
            let mut slots = state.iter_mut();
            #[unroll]
            for index in 0..N {
                // The explicit constant range is the device compiler's unroll boundary. The
                // iterator lends disjoint state slots for the full call lifetime.
                let slot = slots.next().expect("one state slot for each layer");
                hidden = self.layers.apply(&mut *device, env, slot, hidden, index);
            }
        }
        hidden
    }
}

/// Refiner layer stack followed by its final normalization.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Blocks, FinalNorm))]
pub struct RefinerStack<Blocks, FinalNorm>(pub Blocks, pub FinalNorm);

impl<I, Blocks, FinalNorm> !crate::Op<I> for RefinerStack<Blocks, FinalNorm> {}

impl<'s, I, Y, Z, BlocksState, FinalNormState, Blocks, FinalNorm, Env: Copy>
    Module<I, Env, &'s mut (BlocksState, FinalNormState)> for RefinerStack<Blocks, FinalNorm>
where
    Blocks: Module<I, Env, &'s mut BlocksState, Output = Y>,
    FinalNorm: for<'y> Module<&'y Y, Env, &'s mut FinalNormState, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (blocks, final_norm): &'s mut (BlocksState, FinalNormState),
        input: I,
    ) -> Z {
        let hidden = self.0.forward(&mut *device, env, blocks, input);
        self.1.forward(device, env, final_norm, &hidden)
    }
}

/// Pre-norm attention and feed-forward residuals with `norm1`/`attn`/`norm2`/`mlp` weights.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Attention, FeedForward, Norm, Add))]
pub struct RefinerBlock<Attention, FeedForward, Norm, Add> {
    pub norm1: Norm,
    pub attn: Attention,
    #[load(rename = "")]
    pub attention_add: Add,
    pub norm2: Norm,
    pub mlp: FeedForward,
    #[load(rename = "")]
    pub mlp_add: Add,
}

impl<X, Attention, FeedForward, Norm, Add> !crate::Op<X>
    for RefinerBlock<Attention, FeedForward, Norm, Add>
{
}

impl<
    's,
    X,
    N1,
    A,
    H,
    N2,
    F,
    O,
    AttentionState,
    FeedForwardState,
    Attention,
    FeedForward,
    Norm,
    Add,
    Env: Copy,
> Module<X, Env, &'s mut (AttentionState, FeedForwardState)>
    for RefinerBlock<Attention, FeedForward, Norm, Add>
where
    Norm: for<'d, 'x> Module<&'x X, Env, &'d mut (), Output = N1>
        + for<'d, 'h> Module<&'h H, Env, &'d mut (), Output = N2>,
    Attention: for<'y> Module<&'y N1, Env, &'s mut AttentionState, Output = A>,
    FeedForward: for<'y> Module<&'y N2, Env, &'s mut FeedForwardState, Output = F>,
    Add: for<'d, 'x, 'a> Module<(&'x X, &'a A), Env, &'d mut (), Output = H>
        + for<'d, 'h, 'f> Module<(&'h H, &'f F), Env, &'d mut (), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (attention, feedforward): &'s mut (AttentionState, FeedForwardState),
        input: X,
    ) -> O {
        let normalized = self.norm1.forward(&mut *device, env, &mut (), &input);
        let branch = self.attn.forward(&mut *device, env, attention, &normalized);
        let hidden = self
            .attention_add
            .forward(&mut *device, env, &mut (), (&input, &branch));
        let normalized = self.norm2.forward(&mut *device, env, &mut (), &hidden);
        let branch = self
            .mlp
            .forward(&mut *device, env, feedforward, &normalized);
        self.mlp_add
            .forward(device, env, &mut (), (&hidden, &branch))
    }
}

/// Drops unused attention positions before delegating to the QKV projection.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Qkv))]
pub struct Unpositioned<Qkv>(
    #[load(rename = "")]
    #[residency(transparent)]
    pub Qkv,
);

impl<I, Qkv> !crate::Op<I> for Unpositioned<Qkv> {}

impl<'s, X, P, O, QkvState, Qkv, Env: Copy> Module<(X, P), Env, &'s mut ((), QkvState)>
    for Unpositioned<Qkv>
where
    Qkv: Module<X, Env, &'s mut QkvState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        ((), qkv): &'s mut ((), QkvState),
        (input, _): (X, P),
    ) -> O {
        self.0.forward(device, env, qkv, input)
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
pub type GroupedLinear<I, O, X = Hbm> = Linear<
    I,
    O,
    Chips,
    grouped::Grouped<I, O, Chips, <X as Memory>::Tensor<bf16, Chips, grouped::Layout<I, O>>>,
>;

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

#[cfg(test)]
mod tests {
    use super::super::embeddings::tests::{Host, IMAGES, Image};
    use super::*;
    use crate::load::{Checkpoint, Context, Load, LoadError};
    use crate::tensor::parallel::Part;
    use safetensors::Dtype;

    mod joint_block {
        //! A strictly loaded joint block: modulation, Live QKV/attention/exchange, FFN and residuals.
        //!
        //! Synthetic sparse matrices give an independent analytic oracle with explicit BF16 boundaries.
        //! Feature widths are reduced; row geometry and maximum text capacity are the production ones.
        //! This checks composition and alternating requests, not full-width performance or GPU parity.

        use crate::Module;
        use crate::load::{Checkpoint, Context, Load, Named};
        use crate::models::diffusion::minimax_h3::denoiser::WithSpans;
        use crate::models::diffusion::minimax_h3::{
            embeddings::Chips,
            joint,
            packing::Capacity,
            positions::Positions,
            request::{BlockInputs, BlockPlan},
            transformer,
        };
        use crate::ops::attention::flash::{Head, Span, Visible};
        use crate::ops::collective::Pieces;
        use crate::ops::index::packed::Timestep;
        use crate::ops::rotary::Rotation;
        use crate::tensor::{axis::Rows, memory::Hbm};
        use crate::tests::DEVICE;
        use furiosa_opt_std::prelude::*;
        use furiosa_opt_std::runtime::launch;
        use safetensors::Dtype;
        use std::collections::BTreeMap;

        axes![
            Width = 256,
            Attended = 2048,
            Expanded = 512,
            Time = 64,
            Spans = 20
        ];
        type Local = Rows<10496>;
        type Joined = Pieces<Local, 4>;
        type Hidden = HbmTensor<bf16, Chips, m![Local, Width]>;
        type Condition = HbmTensor<f32, Chips, m![Timestep, Time]>;
        type Model<X = Hbm> = Named<
            "transformer.blocks.0",
            WithSpans<transformer::Block<Width, Attended, Expanded, Time, X>>,
        >;
        type State = ((), (((), (), ()), ()), ((), ((), ())));
        type Class = (usize, usize, usize, bool);
        const LIMIT: f64 = 1e-2;
        const POISON: u16 = 0x7fc1;
        const TIMES: [f32; 2] = [-2., 2.];

        const MODULATION_WEIGHT: [f64; 6] = [0.125, 0.25, 1., -0.125, 0.25, 0.5];

        // Even heads read a positive feature in the first rotated pair. Odd heads read
        // a signed feature in the unrotated tail, so they still discriminate without rotary.
        const SCORE_FEATURES: [(usize, usize); 2] = [(0, 2), (127, 0)];

        #[device(chip = 4)]
        fn block(
            device: &mut Device,
            model: &Model<&Hbm>,
            input: Hidden,
            condition: &Condition,
            metadata: &BlockInputs<Local, Spans>,
            rotation: &Rotation<Head, Chips, Joined>,
            visible: &Visible<Spans, Chips>,
        ) -> Hidden {
            let call = metadata.read();
            let context = joint::Context::new(&call, rotation, visible);
            let hidden = call.prefix().interval().with(input);
            let mut state: State = Default::default();
            model
                .forward(
                    device,
                    (condition, (call.spans(), context.environment())),
                    &mut state,
                    hidden,
                )
                .into_value()
        }

        fn rounded(value: f64) -> f64 {
            f64::from(bf16::from_f32(value as f32).to_f32())
        }

        // Geometry below describes the semantic problem directly, rather than using production
        // addressing or key-run helpers. The four parts divide each modality's padded storage.
        fn class(part: usize, row: usize, tokens: usize) -> Option<Class> {
            let text = tokens.div_ceil(64) * 16;
            let (modality, valid) = if row < text {
                (1, part * text + row < tokens)
            } else if row < text + 112 {
                (2, part * 112 + row - text < 414)
            } else if row < text + 112 + 9328 {
                (0, part * 9328 + row - text - 112 < 37296)
            } else {
                return None;
            };
            Some((part, row % 6, modality, valid))
        }

        fn input((part, row, _, valid): Class, column: usize) -> f64 {
            let magnitude = 1.
                + ((part * 13 + row * 7 + column * 3) % 29) as f64 / 32.
                + if valid { 0. } else { 8. };
            if row % 2 == 1 && column % 4 < 2 {
                -magnitude
            } else {
                magnitude
            }
        }

        fn phase((_, row, _, valid): Class) -> f64 {
            if valid && row % 2 == 1 { 1.5 } else { 0. }
        }

        fn positions(tokens: usize) -> Vec<[f64; 3]> {
            let text = tokens.div_ceil(64) * 16;
            [
                (tokens, text, 0),
                (414, 112, text),
                (37296, 9328, text + 112),
            ]
            .into_iter()
            .flat_map(|(count, stride, first)| {
                (0..count).map(move |row| {
                    [
                        phase(class(row / stride, first + row % stride, tokens).unwrap()),
                        0.,
                        0.,
                    ]
                })
            })
            .collect()
        }

        fn gain(column: usize, stage: usize) -> f64 {
            0.75 + ((column * 3 + stage * 5) % 7) as f64 / 32.
        }

        fn modulation_bias(modality: usize, chunk: usize) -> f64 {
            match chunk {
                0 => modality as f64 / 64.,
                1 => modality as f64 / 32.,
                2 => 0.5 + modality as f64 / 8.,
                3 => -(modality as f64) / 64.,
                4 => modality as f64 / 64.,
                5 => -0.25 - modality as f64 / 16.,
                _ => unreachable!(),
            }
        }

        fn modulation(modality: usize, chunk: usize) -> f64 {
            let time = f64::from(TIMES[usize::from(modality == 2)]);
            let activated = rounded(time / (1. + (-time).exp()));
            rounded(modulation_bias(modality, chunk) + MODULATION_WEIGHT[chunk] * activated)
        }

        fn score_vector(values: &[f64], key: Class, family: usize) -> [f64; 2] {
            let (_, feature) = SCORE_FEATURES[family];
            let x = values[feature];
            let rms = (x * x / 128. + f64::from(1e-5f32)).sqrt();
            let x = rounded(x / rms);
            if family == 0 {
                let angle = phase(key);
                [
                    rounded(x * rounded(angle.cos())),
                    rounded(x * rounded(angle.sin())),
                ]
            } else {
                [x, 0.]
            }
        }

        fn v_source(channel: usize) -> usize {
            (channel * 7 + channel / 128 * 19 + 3) % Width::SIZE
        }

        fn v_scale(channel: usize) -> f64 {
            0.25 + (channel / 128) as f64 / 16.
        }

        fn out_source(column: usize) -> [usize; 2] {
            [
                column * 7 % Attended::SIZE,
                (column * 11 + 257) % Attended::SIZE,
            ]
        }

        fn put(cp: &mut Checkpoint, name: &str, shape: &[usize], values: Vec<bf16>) {
            cp.insert(name, Dtype::BF16, shape, bf16::to_buf(&values))
                .unwrap();
        }

        fn checkpoint() -> Checkpoint {
            let mut cp = Checkpoint::default();
            let prefix = "transformer.blocks.0";
            let zero = bf16::from_f32(0.);
            let mut qkv = vec![zero; 3 * Attended::SIZE * Width::SIZE];
            // Checkpoint order is [head, Q/K/V, channel, input].
            for head in 0..Attended::SIZE / 128 {
                let (lane, feature) = SCORE_FEATURES[head % 2];
                for term in 0..2 {
                    qkv[((head * 3 + term) * 128 + lane) * Width::SIZE + feature] =
                        bf16::from_f32(1.);
                }
            }
            for channel in 0..Attended::SIZE {
                let out = (channel / 128 * 3 + 2) * 128 + channel % 128;
                qkv[out * Width::SIZE + v_source(channel)] =
                    bf16::from_f32(v_scale(channel) as f32);
            }
            put(
                &mut cp,
                &format!("{prefix}.attn.qkv_proj.weight"),
                &[3 * Attended::SIZE, Width::SIZE],
                qkv,
            );
            let mut output = vec![zero; Width::SIZE * Attended::SIZE];
            for column in 0..Width::SIZE {
                let [first, second] = out_source(column);
                output[column * Attended::SIZE + first] = bf16::from_f32(0.25);
                output[column * Attended::SIZE + second] = bf16::from_f32(-0.125);
            }
            put(
                &mut cp,
                &format!("{prefix}.attn.out_proj.weight"),
                &[Width::SIZE, Attended::SIZE],
                output,
            );
            for name in ["q_norm", "k_norm"] {
                cp.insert(
                    &format!("{prefix}.attn.{name}.weight"),
                    Dtype::F32,
                    &[128],
                    f32::to_buf(&vec![1.; 128]),
                )
                .unwrap();
            }
            for (name, stage) in [("norm1", 0), ("norm2", 1)] {
                put(
                    &mut cp,
                    &format!("{prefix}.{name}.weight"),
                    &[Width::SIZE],
                    (0..Width::SIZE)
                        .map(|column| bf16::from_f32(gain(column, stage) as f32))
                        .collect(),
                );
            }
            let mut up = vec![zero; 2 * Expanded::SIZE * Width::SIZE];
            for channel in 0..Expanded::SIZE {
                up[channel * Width::SIZE + (channel * 3 + 7) % Width::SIZE] = bf16::from_f32(0.5);
                up[(Expanded::SIZE + channel) * Width::SIZE + (channel * 5 + 13) % Width::SIZE] =
                    bf16::from_f32(-0.25);
            }
            put(
                &mut cp,
                &format!("{prefix}.mlp.fc1.weight"),
                &[2 * Expanded::SIZE, Width::SIZE],
                up,
            );
            let mut down = vec![zero; Width::SIZE * Expanded::SIZE];
            for column in 0..Width::SIZE {
                down[column * Expanded::SIZE + column] = bf16::from_f32(0.5);
                down[column * Expanded::SIZE + column + Width::SIZE] = bf16::from_f32(-0.25);
            }
            put(
                &mut cp,
                &format!("{prefix}.mlp.fc2.weight"),
                &[Width::SIZE, Expanded::SIZE],
                down,
            );
            let mut modulation = vec![zero; 18 * Width::SIZE * Time::SIZE];
            for (row, coefficients) in modulation.chunks_exact_mut(Time::SIZE).enumerate() {
                coefficients[0] = bf16::from_f32(MODULATION_WEIGHT[row / Width::SIZE % 6] as f32);
            }
            put(
                &mut cp,
                &format!("{prefix}.adaln_proj.linear.weight"),
                &[18 * Width::SIZE, Time::SIZE],
                modulation,
            );
            let bias: Vec<f32> = (0..18 * Width::SIZE)
                .map(|row| modulation_bias(row / (6 * Width::SIZE), row / Width::SIZE % 6) as f32)
                .collect();
            cp.insert(
                &format!("{prefix}.adaln_proj.linear.bias"),
                Dtype::F32,
                &[18 * Width::SIZE],
                f32::to_buf(&bias),
            )
            .unwrap();
            cp
        }

        fn normalize(row: &[f64], modality: usize, stage: usize) -> Vec<f64> {
            let inverse = (row.iter().map(|x| x * x).sum::<f64>() / Width::SIZE as f64
                + f64::from(1e-5f32))
            .sqrt()
            .recip();
            row.iter()
                .enumerate()
                .map(|(column, value)| {
                    rounded(
                        value
                            * inverse
                            * gain(column, stage)
                            * (1. + modulation(modality, 3 * stage + 1))
                            + modulation(modality, 3 * stage),
                    )
                })
                .collect()
        }

        // Solve the sparse projections, rotary, softmax and residuals on the host.
        // Class counts avoid repeating identical arithmetic for periodic synthetic rows.
        fn oracle(tokens: usize) -> BTreeMap<Class, Vec<f64>> {
            let text = tokens.div_ceil(64) * 16;
            let mut counts = BTreeMap::<Class, usize>::new();
            for part in 0..4 {
                for row in 0..text + 112 + 9328 {
                    *counts.entry(class(part, row, tokens).unwrap()).or_default() += 1;
                }
            }
            let normalized: BTreeMap<_, _> = counts
                .keys()
                .map(|&key| {
                    let row: Vec<_> = (0..Width::SIZE).map(|column| input(key, column)).collect();
                    (key, normalize(&row, key.2, 0))
                })
                .collect();
            let keys: Vec<_> = counts
                .iter()
                .filter(|(class, _)| class.3)
                .map(|(&class, &count)| {
                    let row = &normalized[&class];
                    let vectors = [0, 1].map(|family| score_vector(row, class, family));
                    let values: Vec<_> = (0..Attended::SIZE)
                        .map(|column| rounded(v_scale(column) * row[v_source(column)]))
                        .collect();
                    (count as f64, vectors, values)
                })
                .collect();
            assert_eq!(
                keys.iter().map(|key| key.0 as usize).sum::<usize>(),
                37296 + 414 + tokens
            );
            counts
                .keys()
                .map(|&key| {
                    let norm = &normalized[&key];
                    let probabilities = [0, 1].map(|family| {
                        let q = score_vector(norm, key, family);
                        let mut weights: Vec<_> = keys
                            .iter()
                            .map(|(count, vectors, _)| {
                                let k = vectors[family];
                                let dot = q[0] * k[0] + q[1] * k[1];
                                count * (dot / 128_f64.sqrt()).exp()
                            })
                            .collect();
                        let total = weights.iter().sum::<f64>();
                        for weight in &mut weights {
                            *weight /= total;
                        }
                        weights
                    });
                    let attention: Vec<_> = (0..Width::SIZE)
                        .map(|column| {
                            let mean = |at: usize| {
                                rounded(
                                    keys.iter()
                                        .zip(&probabilities[at / 128 % 2])
                                        .map(|((_, _, values), weight)| weight * values[at])
                                        .sum(),
                                )
                            };
                            let [first, second] = out_source(column);
                            rounded(0.25 * mean(first) - 0.125 * mean(second))
                        })
                        .collect();
                    let mut row: Vec<_> = (0..Width::SIZE)
                        .map(|column| {
                            rounded(input(key, column) + modulation(key.2, 2) * attention[column])
                        })
                        .collect();
                    let norm = normalize(&row, key.2, 1);
                    let product: Vec<_> = (0..Expanded::SIZE)
                        .map(|channel| {
                            let gate = rounded(0.5 * norm[(channel * 3 + 7) % Width::SIZE]);
                            let up = rounded(-0.25 * norm[(channel * 5 + 13) % Width::SIZE]);
                            rounded(rounded(gate / (1. + (-gate).exp())) * up)
                        })
                        .collect();
                    for (column, value) in row.iter_mut().enumerate() {
                        let branch =
                            rounded(0.5 * product[column] - 0.25 * product[column + Width::SIZE]);
                        *value = rounded(*value + modulation(key.2, 5) * branch);
                    }
                    (key, row)
                })
                .collect()
        }

        #[tokio::test(flavor = "current_thread")]
        async fn loaded_live_joint_block_matches_analytic_values_across_alternating_requests() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(Topology { chips: 4, pes: 8 });
            let model: Model = checkpoint().load(&mut device).unwrap();
            let view = Model::<&Hbm>::load(&mut Context::new(None), &model).unwrap();
            let condition: Condition =
                HostTensor::<f32, m![Timestep, Time]>::from_vec(TIMES.into_iter().flat_map(
                    |time| (0..Time::SIZE).map(move |index| if index == 0 { time } else { 0. }),
                ))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            for tokens in [77, 2048, 129, 77] {
                let plan = Capacity::default().plan(tokens).unwrap();
                let metadata = BlockPlan::<Local, Spans>::new(plan)
                    .unwrap()
                    .upload(&mut device)
                    .await
                    .unwrap();
                let source: Hidden = HostTensor::<bf16, m![{ Chips }, Local, Width]>::from_vec(
                    (0..4).flat_map(|part| {
                        (0..Local::SIZE).flat_map(move |row| {
                            (0..Width::SIZE).map(move |column| {
                                class(part, row, tokens)
                                    .map(|key| bf16::from_f32(input(key, column) as f32))
                                    .unwrap_or_else(|| bf16::from_bits(POISON))
                            })
                        })
                    }),
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
                let positions = Positions::new(plan, &positions(tokens), 10000.).unwrap();
                let (_, [low, high], visible) = positions.into_parts();
                let rotation = Rotation {
                    low: HostTensor::<bf16, m![{ Symbol<Joined> }, Head]>::from_vec(
                        low.into_iter().map(|x| bf16::from_bits(x.to_bits())),
                    )
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                    high: HostTensor::<bf16, m![{ Symbol<Joined> }, Head]>::from_vec(
                        high.into_iter().map(|x| bf16::from_bits(x.to_bits())),
                    )
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                };
                let visible: Visible<Spans, Chips> = HostTensor::<bf16, m![Spans, Span]>::from_vec(
                    visible.into_iter().map(|x| bf16::from_bits(x.to_bits())),
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
                let result = launch(
                    block,
                    (
                        &mut device,
                        &view,
                        source,
                        &condition,
                        &metadata,
                        &rotation,
                        &visible,
                    ),
                )
                .await
                .unwrap();
                // The module owns its output; only the initialized work is downloaded.
                let bytes = result
                    .into_buffer()
                    .slice(.., ..work_rows(tokens) * Width::SIZE * 2)
                    .unwrap()
                    .to_host(&mut device.pdma)
                    .await
                    .unwrap();
                check(tokens, &bytes);
            }
        }

        fn work_rows(tokens: usize) -> usize {
            (tokens.div_ceil(64) * 16 + 112 + 9328).next_multiple_of(256)
        }

        fn check(tokens: usize, bytes: &[u8]) {
            let expected = oracle(tokens);
            let work = work_rows(tokens);
            assert_eq!(bytes.len(), 4 * work * Width::SIZE * 2);
            let mut worst = 0_f64;
            for (at, row) in bytes.chunks_exact(Width::SIZE * 2).enumerate() {
                let part = at / work;
                let local = at % work;
                if let Some(key) = class(part, local, tokens) {
                    let mut error = 0.;
                    let mut magnitude = 0.;
                    for (column, pair) in row.chunks_exact(2).enumerate() {
                        let got = f64::from(
                            bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32(),
                        );
                        let want = expected[&key][column];
                        assert!(
                            got.is_finite(),
                            "tokens {}, part {part}, row {local}, column {column}",
                            tokens
                        );
                        error += (got - want).powi(2);
                        magnitude += want.powi(2);
                    }
                    let relative = (error / magnitude.max(1e-30)).sqrt();
                    assert!(
                        relative < LIMIT,
                        "tokens {}, part {part}, row {local}: RMS {relative}",
                        tokens
                    );
                    worst = worst.max(relative);
                } else {
                    assert!(
                        row.iter().all(|&byte| byte == 0),
                        "work guards are positive zero"
                    );
                }
            }
            println!(
                "tokens={}, work={work}, worst_row_relative_rms={worst}",
                tokens
            );
        }
    }

    mod refiner {
        //! Strictly loaded two-layer H3 refiner, with synthetic sparse weights and an analytic oracle.
        //!
        //! The tree runs on one chip with reduced feature widths and the production 2048-row text
        //! envelope. The expected output comes from the sparse checkpoint and input formulas below.

        use crate::Module;
        use crate::load::{Checkpoint, Context, Load, Named};
        use crate::models::diffusion::minimax_h3::transformer;
        use crate::modules::attention;
        use crate::ops::attention::flash::{KeyCount, Span as KeySpan, Visible};
        use crate::ops::index::packed::Span;
        use crate::tensor::{
            memory::Hbm,
            parallel::{Parallel, Parallelism},
        };
        use crate::tests::DEVICE;
        use furiosa_opt_std::prelude::*;
        use furiosa_opt_std::runtime::launch;
        use safetensors::Dtype;
        use std::collections::BTreeMap;

        axes![Width = 256, Attended = 512, Expanded = 512, Spans = 3];
        type Envelope = Span<2048, 2048>;
        type Placement = Parallel<1>;
        type Chips = <Placement as Parallelism>::Chip;
        type Hidden = HbmTensor<bf16, Chips, m![Envelope, Width]>;
        type Mask = Visible<Spans, Chips>;
        type Model<X = Hbm> = Named<
            "transformer.token_refiner",
            transformer::Refiner<Width, Attended, Expanded, X, Placement>,
        >;
        type QkvState = ((), ((), (), ()));
        type LayerState = ((QkvState, ()), ((), ((), ())));
        type State = ([LayerState; 2], ());
        const LIMIT: f64 = 1e-2;
        const KEY_ROWS: usize = Spans::SIZE * KeySpan::SIZE;

        const ROW_PERIOD: usize = 29;

        #[device(chip = 1)]
        fn refine(
            device: &mut Device,
            model: &Model<&Hbm>,
            input: Hidden,
            mask: &Mask,
            bound: &KeyCount<Spans, Chips>,
        ) -> Hidden {
            let mut state: State = Default::default();
            model.forward(
                device,
                &attention::Context {
                    positions: (),
                    write: (),
                    read: (mask, bound),
                },
                &mut state,
                input,
            )
        }

        fn rounded(value: f64) -> f64 {
            f64::from(bf16::from_f32(value as f32).to_f32())
        }

        fn gain(column: usize, stage: usize) -> f64 {
            0.75 + ((column + 3 * stage) % 7) as f64 / 32.
        }

        fn source(channel: usize, stage: usize) -> usize {
            (channel * 7 + stage * 19 + 3) % Width::SIZE
        }

        fn score_feature(layer: usize, head: usize, term: usize) -> usize {
            (layer * 7 + head * 17 + term * 11) % Width::SIZE
        }

        fn score_value(value: f64) -> f64 {
            rounded(value / (value * value / 128. + f64::from(1e-5f32)).sqrt())
        }

        fn input(row: usize, column: usize, valid: usize) -> f64 {
            let base = ((row * 3 + column * 7) % ROW_PERIOD) as f64 / 32. - 7. / 16.;
            rounded(base + if row < valid { 0. } else { 8. })
        }

        fn put(cp: &mut Checkpoint, name: &str, shape: &[usize], values: Vec<bf16>) {
            cp.insert(name, Dtype::BF16, shape, bf16::to_buf(&values))
                .unwrap();
        }

        fn checkpoint() -> Checkpoint {
            let mut cp = Checkpoint::default();
            let zero = bf16::from_f32(0.);
            for layer in 0..2 {
                let prefix = format!("transformer.token_refiner.blocks.{layer}");
                // Checkpoint order is [head, term, channel, input]. One signed feature
                // in each Q and K head makes scores depend on both the query and key.
                let mut qkv = vec![zero; 3 * Attended::SIZE * Width::SIZE];
                for head in 0..Attended::SIZE / 128 {
                    for term in 0..2 {
                        qkv[(head * 3 + term) * 128 * Width::SIZE
                            + score_feature(layer, head, term)] = bf16::from_f32(1.);
                    }
                }
                for channel in 0..Attended::SIZE {
                    let out = (channel / 128 * 3 + 2) * 128 + channel % 128;
                    qkv[out * Width::SIZE + source(channel, layer)] = bf16::from_f32(0.5);
                }
                put(
                    &mut cp,
                    &format!("{prefix}.attn.qkv_proj.weight"),
                    &[3 * Attended::SIZE, Width::SIZE],
                    qkv,
                );
                let mut output = vec![zero; Width::SIZE * Attended::SIZE];
                for column in 0..Width::SIZE {
                    output[column * Attended::SIZE + column] = bf16::from_f32(0.25);
                    output[column * Attended::SIZE + column + Width::SIZE] = bf16::from_f32(-0.125);
                }
                put(
                    &mut cp,
                    &format!("{prefix}.attn.out_proj.weight"),
                    &[Width::SIZE, Attended::SIZE],
                    output,
                );
                for name in ["q_norm", "k_norm"] {
                    cp.insert(
                        &format!("{prefix}.attn.{name}.weight"),
                        Dtype::F32,
                        &[128],
                        f32::to_buf(&vec![1.; 128]),
                    )
                    .unwrap();
                }
                for (name, stage) in [("norm1", 2 * layer), ("norm2", 2 * layer + 1)] {
                    put(
                        &mut cp,
                        &format!("{prefix}.{name}.weight"),
                        &[Width::SIZE],
                        (0..Width::SIZE)
                            .map(|column| bf16::from_f32(gain(column, stage) as f32))
                            .collect(),
                    );
                }
                let mut up = vec![zero; 2 * Expanded::SIZE * Width::SIZE];
                for channel in 0..Expanded::SIZE {
                    up[channel * Width::SIZE + source(channel, layer + 2)] = bf16::from_f32(0.5);
                    up[(Expanded::SIZE + channel) * Width::SIZE + source(channel, layer + 4)] =
                        bf16::from_f32(-0.25);
                }
                put(
                    &mut cp,
                    &format!("{prefix}.mlp.fc1.weight"),
                    &[2 * Expanded::SIZE, Width::SIZE],
                    up,
                );
                let mut down = vec![zero; Width::SIZE * Expanded::SIZE];
                for column in 0..Width::SIZE {
                    down[column * Expanded::SIZE + column] = bf16::from_f32(0.5);
                    down[column * Expanded::SIZE + column + Width::SIZE] = bf16::from_f32(-0.25);
                }
                put(
                    &mut cp,
                    &format!("{prefix}.mlp.fc2.weight"),
                    &[Width::SIZE, Expanded::SIZE],
                    down,
                );
            }
            put(
                &mut cp,
                "transformer.token_refiner.final_norm.weight",
                &[Width::SIZE],
                (0..Width::SIZE)
                    .map(|column| bf16::from_f32(gain(column, 4) as f32))
                    .collect(),
            );
            cp
        }

        fn normalize(values: &[f64], stage: usize) -> Vec<f64> {
            let mut result = Vec::with_capacity(values.len());
            for row in values.chunks_exact(Width::SIZE) {
                let inverse = (row.iter().map(|x| x * x).sum::<f64>() / Width::SIZE as f64
                    + f64::from(1e-5f32))
                .sqrt()
                .recip();
                result.extend(
                    row.iter()
                        .enumerate()
                        .map(|(column, value)| rounded(value * inverse * gain(column, stage))),
                );
            }
            result
        }

        // Analytic sparse projections and softmax over the visible rows. Periodic inputs
        // let us count identical keys and share expected attention between identical queries.
        fn oracle(valid: usize) -> Vec<f64> {
            let mut hidden: Vec<_> = (0..Envelope::SIZE)
                .flat_map(|row| (0..Width::SIZE).map(move |column| input(row, column, valid)))
                .collect();
            for layer in 0..2 {
                let normalized = normalize(&hidden, 2 * layer);
                let keys = valid.min(ROW_PERIOD);
                let repetitions: Vec<_> = (0..keys)
                    .map(|row| (valid - 1 - row) / ROW_PERIOD + 1)
                    .collect();
                let heads = Attended::SIZE / 128;
                let class_rows = (0..keys).chain(valid..(valid + ROW_PERIOD).min(Envelope::SIZE));
                let values: Vec<Vec<_>> = (0..keys)
                    .map(|key| {
                        (0..Attended::SIZE)
                            .map(|channel| {
                                rounded(
                                    0.5 * normalized[key * Width::SIZE + source(channel, layer)],
                                )
                            })
                            .collect()
                    })
                    .collect();
                let attention: BTreeMap<_, _> = class_rows
                    .map(|query| {
                        let mean: Vec<_> = (0..heads)
                            .flat_map(|head| {
                                let q = score_value(
                                    normalized[query * Width::SIZE + score_feature(layer, head, 0)],
                                );
                                let weights: Vec<_> = (0..keys)
                                    .map(|key| {
                                        let k = score_value(
                                            normalized
                                                [key * Width::SIZE + score_feature(layer, head, 1)],
                                        );
                                        repetitions[key] as f64 * (q * k / 128_f64.sqrt()).exp()
                                    })
                                    .collect();
                                let total = weights.iter().sum::<f64>();
                                let values = &values;
                                (0..128).map(move |lane| {
                                    rounded(
                                        weights
                                            .iter()
                                            .zip(values)
                                            .map(|(weight, row)| weight * row[head * 128 + lane])
                                            .sum::<f64>()
                                            / total,
                                    )
                                })
                            })
                            .collect();
                        let output: Vec<_> = (0..Width::SIZE)
                            .map(|column| {
                                rounded(0.25 * mean[column] - 0.125 * mean[column + Width::SIZE])
                            })
                            .collect();
                        (query, output)
                    })
                    .collect();
                for (query, row) in hidden.chunks_exact_mut(Width::SIZE).enumerate() {
                    let class = if query < valid {
                        query % ROW_PERIOD
                    } else {
                        valid + (query - valid) % ROW_PERIOD
                    };
                    for (value, output) in row.iter_mut().zip(&attention[&class]) {
                        *value = rounded(*value + output);
                    }
                }
                let normalized = normalize(&hidden, 2 * layer + 1);
                for (row, n) in hidden
                    .chunks_exact_mut(Width::SIZE)
                    .zip(normalized.chunks_exact(Width::SIZE))
                {
                    let products: Vec<_> = (0..Expanded::SIZE)
                        .map(|channel| {
                            let gate = rounded(0.5 * n[source(channel, layer + 2)]);
                            let up = rounded(-0.25 * n[source(channel, layer + 4)]);
                            rounded(rounded(gate / (1. + (-gate).exp())) * up)
                        })
                        .collect();
                    for (column, value) in row.iter_mut().enumerate() {
                        *value = rounded(
                            *value
                                + rounded(
                                    0.5 * products[column] - 0.25 * products[column + Width::SIZE],
                                ),
                        );
                    }
                }
            }
            normalize(&hidden, 4)
        }

        #[tokio::test(flavor = "current_thread")]
        async fn loaded_two_layer_refiner_matches_analytic_values() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let model: Model = checkpoint().load(&mut device).unwrap();
            let view = Model::<&Hbm>::load(&mut Context::new(None), &model).unwrap();
            let mut mask = Mask::alloc(&device).unwrap();
            let bound = KeyCount::upload(&mut device, KEY_ROWS).await.unwrap();
            for valid in [128, 2048, 129, 1, 128] {
                let hidden: Hidden = HostTensor::<bf16, m![{ Chips }, Envelope, Width]>::from_vec(
                    (0..Envelope::SIZE).flat_map(|row| {
                        (0..Width::SIZE)
                            .map(move |column| bf16::from_f32(input(row, column, valid) as f32))
                    }),
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
                HostTensor::<bf16, m![{ Chips }, Spans, KeySpan]>::from_vec(
                    (0..KEY_ROWS).map(|at| bf16::from_f32(if at < valid { 1. } else { 0. })),
                )
                .to_hbm(&mut device.pdma)
                .output(&mut mask)
                .await
                .unwrap();
                let result = launch(refine, (&mut device, &view, hidden, &mask, &bound))
                    .await
                    .unwrap()
                    .to_host::<m![{ Chips }, Envelope, Width]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                let expected = oracle(valid);
                assert_eq!(result.len(), expected.len());
                let mut worst = 0_f64;
                for (row, reference) in result
                    .chunks_exact(Width::SIZE)
                    .zip(expected.chunks_exact(Width::SIZE))
                {
                    let error = row
                        .iter()
                        .zip(reference)
                        .map(|(got, want)| (f64::from(got.to_f32()) - want).powi(2))
                        .sum::<f64>();
                    let norm = reference.iter().map(|x| x * x).sum::<f64>();
                    assert!(row.iter().all(|value| value.to_f32().is_finite()));
                    let relative = (error / norm).sqrt();
                    worst = worst.max(relative);
                    assert!(
                        relative < LIMIT,
                        "valid={valid} row-relative RMS={relative}, first values {:?}, expected {:?}",
                        &row[..16],
                        &reference[..16]
                    );
                }
                eprintln!(
                    "two_layer_refiner valid={valid} worst_row_relative_rms={worst:.9} limit={LIMIT}"
                );
            }
        }
    }

    axes![W = 256, A = 512, F = 512, T = 64];
    type Joint<X> = Named<"transformer.blocks.0", Block<W, A, F, T, X>>;
    type Text<X> = Named<"transformer.token_refiner", Refiner<W, A, F, X>>;

    fn value(row: usize, column: usize, seed: usize) -> f32 {
        ((row * 29 + column * 7 + seed * 11) % 503) as f32 / 256.0 - 251.0 / 256.0
    }

    fn tensor(cp: &mut Checkpoint, name: &str, shape: &[usize], dtype: Dtype, seed: usize) {
        let width = *shape.last().unwrap();
        let values: Vec<_> = (0..shape.iter().product())
            .map(|at| value(at / width, at % width, seed))
            .collect();
        let bytes = match dtype {
            Dtype::BF16 => {
                bf16::to_buf(&values.into_iter().map(bf16::from_f32).collect::<Vec<_>>())
            }
            Dtype::F32 => f32::to_buf(&values),
            _ => unreachable!(),
        };
        cp.insert(name, dtype, shape, bytes).unwrap();
    }

    fn layer(cp: &mut Checkpoint, prefix: &str, joint: bool) {
        for (name, shape, dtype, seed) in [
            ("attn.qkv_proj.weight", vec![1536, 256], Dtype::BF16, 1),
            ("attn.out_proj.weight", vec![256, 512], Dtype::BF16, 2),
            ("attn.q_norm.weight", vec![128], Dtype::F32, 3),
            ("attn.k_norm.weight", vec![128], Dtype::F32, 4),
            ("mlp.fc1.weight", vec![1024, 256], Dtype::BF16, 5),
            ("mlp.fc2.weight", vec![256, 512], Dtype::BF16, 6),
            ("norm1.weight", vec![256], Dtype::BF16, 7),
            ("norm2.weight", vec![256], Dtype::BF16, 8),
        ] {
            tensor(cp, &format!("{prefix}.{name}"), &shape, dtype, seed);
        }
        if joint {
            tensor(
                cp,
                &format!("{prefix}.adaln_proj.linear.weight"),
                &[4608, 64],
                Dtype::BF16,
                9,
            );
            tensor(
                cp,
                &format!("{prefix}.adaln_proj.linear.bias"),
                &[4608],
                Dtype::F32,
                10,
            );
        }
    }

    fn checkpoint(joint: bool) -> Checkpoint {
        let mut cp = Checkpoint::default();
        if joint {
            layer(&mut cp, "transformer.blocks.0", true);
        } else {
            for index in 0..2 {
                layer(
                    &mut cp,
                    &format!("transformer.token_refiner.blocks.{index}"),
                    false,
                );
            }
            tensor(
                &mut cp,
                "transformer.token_refiner.final_norm.weight",
                &[256],
                Dtype::BF16,
                11,
            );
        }
        cp
    }

    fn image(segment: &str) -> Image {
        select_image(&[segment])
    }

    fn select_image(segments: &[&str]) -> Image {
        IMAGES.with_borrow(|images| {
            let found: Vec<_> = images
                .iter()
                .filter(|image| segments.iter().all(|segment| image.path.contains(segment)))
                .collect();
            assert_eq!(
                found.len(),
                1,
                "{segments:?}: {:?}",
                images.iter().map(|i| &i.path).collect::<Vec<_>>()
            );
            found[0].clone()
        })
    }

    fn bf16_at(image: &Image, at: usize) -> bf16 {
        bf16::from_bits(u16::from_le_bytes(
            image.bytes[2 * at..2 * at + 2].try_into().unwrap(),
        ))
    }

    fn f32_at(image: &Image, at: usize) -> f32 {
        f32::from_le_bytes(image.bytes[4 * at..4 * at + 4].try_into().unwrap())
    }

    // Independent checkpoint-dimension mapping, including both unrotated gaps.
    fn paired(d: usize) -> usize {
        match d {
            0..48 => d,
            48..96 => d + 16,
            96..112 => d - 48,
            _ => d,
        }
    }

    #[test]
    fn joint_loading_shards_heads_and_each_modulation_chunk() {
        IMAGES.with_borrow_mut(Vec::clear);
        let cp = checkpoint(true);
        let _tree = Joint::<Host>::load(&mut Context::new(None), &cp).unwrap();
        let qkv = image("qkv_proj");
        let k = grouped::Chunk::<W, full::Joint<Part<A, 4>>>::SIZE;
        for chip in 0..4 {
            for term in 0..3 {
                for d in 0..128 {
                    let out = term * 128 + if term == 2 { d } else { paired(d) };
                    for column in [0, 31, 127, 128, 255] {
                        let at = chip * qkv.elements
                            + ((out / 32 * (256 / k) + column / k) * 32 + out % 32) * k
                            + column % k;
                        assert_eq!(
                            bf16_at(&qkv, at),
                            bf16::from_f32(value((chip * 3 + term) * 128 + d, column, 1))
                        );
                    }
                }
            }
        }
        for (segment, seed) in [("q_norm.weight", 3), ("k_norm.weight", 4)] {
            let gain = image(segment);
            for chip in 0..4 {
                for d in 0..128 {
                    assert_eq!(f32_at(&gain, chip * 128 + paired(d)), value(0, d, seed));
                }
            }
        }
        for segment in ["q_norm.epsilon", "k_norm.epsilon"] {
            let epsilon = image(segment);
            assert_eq!(epsilon.bytes.len(), 4 * 4);
            for chip in 0..4 {
                assert_eq!(f32_at(&epsilon, chip), 1e-5);
            }
        }
        let weight = image("adaln_proj.linear.weight");
        let bias = image("adaln_proj.linear.bias");
        for chip in 0..4 {
            for chunk in 0..18 {
                for feature in 0..64 {
                    let stored = chunk * 256 + chip * 64 + feature;
                    let local = chunk * 64 + feature;
                    for column in [0, 31, 63] {
                        assert_eq!(
                            bf16_at(&weight, chip * weight.elements + local * 64 + column),
                            bf16::from_f32(value(stored, column, 9))
                        );
                    }
                    let at = chip * bias.elements + local * 8;
                    assert_eq!(f32_at(&bias, at), value(0, stored, 10));
                    for lane in 1..8 {
                        assert_eq!(f32_at(&bias, at + lane).to_bits(), 0);
                    }
                }
            }
        }
    }

    #[test]
    fn refiner_loading_replicates_unrotated_heads_and_loads_its_final_norm() {
        IMAGES.with_borrow_mut(Vec::clear);
        let cp = checkpoint(false);
        let _tree = Text::<Host>::load(&mut Context::new(None), &cp).unwrap();
        for index in 0..2 {
            let prefix = format!("layers.{index}.");
            let qkv = select_image(&[&prefix, "qkv_proj"]);
            for chip in 0..4 {
                for head in 0..4 {
                    for term in 0..3 {
                        for d in [0, 47, 48, 95, 96, 111, 112, 127] {
                            let out = term * 512 + head * 128 + d;
                            for column in [0, 127, 255] {
                                assert_eq!(
                                    bf16_at(&qkv, chip * qkv.elements + out * 256 + column),
                                    bf16::from_f32(value((head * 3 + term) * 128 + d, column, 1))
                                );
                            }
                        }
                    }
                }
            }
            let gain = select_image(&[&prefix, "q_norm.weight"]);
            for chip in 0..4 {
                for d in 0..128 {
                    assert_eq!(f32_at(&gain, chip * 128 + d), value(0, d, 3));
                }
            }
        }
        let norm = image("final_norm.weight");
        assert_eq!(norm.elements, 256);
        for chip in 0..4 {
            for d in 0..256 {
                assert_eq!(
                    bf16_at(&norm, chip * 256 + d),
                    bf16::from_f32(value(0, d, 11))
                );
            }
        }
    }

    #[test]
    fn strict_block_loading_rejects_unexpected_bias_and_wrong_qkv_shape() {
        let mut cp = checkpoint(true);
        tensor(
            &mut cp,
            "transformer.blocks.0.attn.out_proj.bias",
            &[256],
            Dtype::F32,
            1,
        );
        let error = Joint::<Host>::load(&mut Context::new(None), &cp)
            .err()
            .unwrap();
        assert!(
            matches!(error, LoadError::Unexpected(names) if names == ["transformer.blocks.0.attn.out_proj.bias"])
        );
        let mut cp = checkpoint(true);
        assert!(cp.remove("transformer.blocks.0.attn.qkv_proj.weight"));
        cp.insert(
            "transformer.blocks.0.attn.qkv_proj.weight",
            Dtype::BF16,
            &[3, 256],
            vec![0; 3 * 256 * 2],
        )
        .unwrap();
        let error = Joint::<Host>::load(&mut Context::new(None), &cp)
            .err()
            .unwrap();
        assert!(
            matches!(error, LoadError::InvalidData { name, .. } if name == "transformer.blocks.0.attn.qkv_proj.weight")
        );
        let mut cp = checkpoint(true);
        assert!(cp.remove("transformer.blocks.0.attn.qkv_proj.weight"));
        cp.insert(
            "transformer.blocks.0.attn.qkv_proj.weight",
            Dtype::U8,
            &[1536, 256],
            vec![0; 1536 * 256],
        )
        .unwrap();
        let error = Joint::<Host>::load(&mut Context::new(None), &cp)
            .err()
            .unwrap();
        assert!(
            matches!(error, LoadError::InvalidData { name, .. } if name == "transformer.blocks.0.attn.qkv_proj.weight")
        );
        let error = Joint::<Host>::load(&mut Context::new(None), &Checkpoint::default())
            .err()
            .unwrap();
        assert!(
            matches!(error, LoadError::Missing(names) if names.iter().any(|n| n == "transformer.blocks.0.attn.qkv_proj.weight"))
        );
    }

    #[test]
    fn refuses_joint_checkpoint_with_only_one_chips_heads() {
        let mut cp = checkpoint(true);
        let name = "transformer.blocks.0.attn.qkv_proj.weight";
        assert!(cp.remove(name));
        tensor(&mut cp, name, &[384, 256], Dtype::BF16, 1);
        let error = Joint::<Host>::load(&mut Context::new(None), &cp)
            .err()
            .expect("H3 requires all heads in the stored QKV matrix");
        assert!(
            matches!(error, LoadError::InvalidData { name: failed, reason }
            if failed == name && reason.contains("expected sharded QKV shape [1536, 256]"))
        );
    }

    #[test]
    fn refuses_refiner_checkpoint_with_distinct_heads_per_chip() {
        let mut cp = checkpoint(false);
        let name = "transformer.token_refiner.blocks.0.attn.qkv_proj.weight";
        assert!(cp.remove(name));
        tensor(&mut cp, name, &[6144, 256], Dtype::BF16, 1);
        let error = Text::<Host>::load(&mut Context::new(None), &cp)
            .err()
            .expect("H3 refiner stores one matrix to replicate across chips");
        assert!(
            matches!(error, LoadError::InvalidData { name: failed, reason }
            if failed == name && reason.contains("expected replicated QKV shape [1536, 256]"))
        );
    }
}
