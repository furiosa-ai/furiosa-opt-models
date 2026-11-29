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
use crate::modules::residual::Residual;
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
use crate::{Collection, First, Layers, Module, Sequential, Then};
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

/// Two checkpoint-named pre-norm text layers, followed by the final RMS norm.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type Refiner<W = Width, A = Attended, F = Expanded, X = Hbm, P = Placement> = Then<
    Named<"blocks", Layers<[RefinerLayer<W, A, F, X, P>; REFINER_DEPTH], UnrolledRange>>,
    Named<"final_norm", Norm<W, X, P>>,
>;

/// Refiner layers use H3's `norm1`/`attn`/`norm2`/`mlp` names and no modulation or rotary.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type RefinerLayer<W = Width, A = Attended, F = Expanded, X = Hbm, P = Placement> = Sequential<
    Residual<Named<"norm1", Norm<W, X, P>>, Named<"attn", RefinerAttention<W, A, X, P>>, Add>,
    Residual<Named<"norm2", Norm<W, X, P>>, Named<"mlp", RefinerFeedForward<W, F, X, P>>, Add>,
>;

/// Every chip refines the same text with all heads; no inter-chip gather or exchange is needed.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type RefinerAttention<W = Width, A = Attended, X = Hbm, P = Placement> = attention::Full<
    Sequential<
        First,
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
