//! Qwen3-8B FP8 (`W8A8`): the shared channel-scaled decoder over Qwen3's sizes and head norms.
//!
//! - APPROX: the published checkpoint scales its codes by blocks of 128 x 128 and activations by
//!   blocks of 128. A load folds each output row's blocks into the row's largest scale, and a
//!   launch scales a token's activation once.

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::models::decoder::channel_fp8::{self, HeadGainDm};
pub use crate::models::decoder::channel_fp8::{
    Capacity, ClDown, ClO, ClQ, Groups, Hidden, KvCodes, KvS, KvWeight, OCodes, OE, OS, OWeight,
    Projections, QCodes, QE, QS, QWeight, QWidth, Reach, Sequences, Slots, Waves, Windows,
};
use crate::models::decoder::serve::{self as driver, SCALE};
use crate::models::decoder::{
    self,
    catalog::{Geometry, Head},
    form::BlockScaled,
    qwen3::LmHead,
};
use crate::modules::attention::NormalizedQkv;
use crate::modules::generic::Named;
use crate::ops::functional::normalization::RmsNorm;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Sub, Target, Tdma};
use crate::tensor::{
    memory::{Hbm, Layered, Memory},
    parallel::Chip,
};
pub use serve::layers;

pub type Size = super::Size<"8B">;
pub type Intermediate = <Size as Geometry>::Intermediate;
pub type Vocabulary = <Size as Geometry>::Vocabulary;
pub const DEPTH: usize = <Size as Geometry>::LAYERS;
pub const EPSILON: usize = <Size as Geometry>::EPSILON;
pub type Norm<W, X = Hbm> = driver::Norm<W, EPSILON, X>;
pub type HiddenHbm = driver::HiddenHbm<Size>;
pub type RotHbm = driver::RotHbm<Size>;
pub type Work = driver::Work<Size>;

// A cluster's half of the feed-forward's hidden features, then their 16th, 32nd and 64th parts.
axes![
    InterHalf = 6144,
    Inter16th = 768,
    Inter32nd = 384,
    Inter64th = 192
];

/// Channel-scaled FP8 configuration for Qwen3-8B.
pub struct Spec;

impl channel_fp8::Spec for Spec {
    type Size = Size;
    type Form = BlockScaled;
    type InterHalf = InterHalf;
    type Inter16th = Inter16th;
    type Inter32nd = Inter32nd;
    type Inter64th = Inter64th;
    type DownRegister<R: AxisName> = m![R / 8, Intermediate % Inter64th];
    type Qkv<X: Memory> = NormalizedQkv<
        Projections<X>,
        Named<"q_norm", Norm<Head, X>>,
        Named<"k_norm", Norm<Head, X>>,
    >;
    type HeadGain<S: M> = HeadGainDm<S>;

    #[inline]
    fn projections<const L: usize>(
        qkv: &Self::Qkv<Layered<L, Hbm>>,
    ) -> &Projections<Layered<L, Hbm>> {
        &qkv.projection
    }

    #[inline]
    fn head_gains<Q: M, K: M, const L: usize>(
        device: &mut Device,
        qkv: &Self::Qkv<Layered<L, Hbm>>,
        layer: usize,
    ) -> (Self::HeadGain<Q>, Self::HeadGain<K>)
    where
        Contramap<HeadGainDm<Q>, Tdma>:
            for<'a> Module<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<Q>>,
        Contramap<HeadGainDm<K>, Tdma>:
            for<'a> Module<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<K>>,
    {
        let query = qkv.query_norm.0.weight.tensor.layer(layer);
        let query = Contramap::<HeadGainDm<Q>, Tdma>::new().forward(device, &query);
        let key = qkv.key_norm.0.weight.tensor.layer(layer);
        let key = Contramap::<HeadGainDm<K>, Tdma>::new().forward(device, &key);
        (query, key)
    }

    #[inline]
    fn normalize_aside<T, S: M, const E: usize>(
        device: &mut Device,
        rows: T,
        gain: &Self::HeadGain<S>,
    ) -> T
    where
        Target<RmsNorm<Head, E, Chip, ()>, T, Direct<Sub>>:
            for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>,
    {
        Target::<_, T, Direct<Sub>>::new(RmsNorm::<Head, E, Chip, ()>::new(()))
            .forward(device, (&rows, gain))
    }

    #[inline]
    fn normalize_head<T, S: M, const E: usize>(
        device: &mut Device,
        rows: T,
        gain: &Self::HeadGain<S>,
    ) -> T
    where
        RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>,
    {
        RmsNorm::<Head, E, Chip, ()>::new(()).forward(device, (&rows, gain))
    }
}

pub type ClInter = channel_fp8::ClInterOf<Intermediate, InterHalf>;
pub type MlpS = channel_fp8::MlpSOf<Intermediate, InterHalf, Inter16th>;
pub type MlpE = channel_fp8::MlpEOf<Intermediate, Inter16th>;
pub type DownS = channel_fp8::DownSOf<Intermediate, Inter64th>;
pub type DownE = channel_fp8::DownEOf<Intermediate, Inter64th>;
pub type MlpCodes = channel_fp8::MlpCodesOf<Intermediate, InterHalf, Inter16th>;
pub type DownCodes = channel_fp8::DownCodesOf<Intermediate, Inter64th>;
pub type MlpWeight<X = Hbm> = channel_fp8::MlpWeight<Spec, X>;
pub type DownWeight<X = Hbm> = channel_fp8::DownWeight<Spec, X>;
pub type Qkv<X = Hbm> = <Spec as channel_fp8::Spec>::Qkv<X>;
pub type Ffn<X = Hbm> = channel_fp8::Ffn<Spec, X>;
pub type Layer<X = Hbm> = channel_fp8::Layer<Spec, EPSILON, X>;
pub type Stack<const L: usize> = channel_fp8::Stack<Spec, L, EPSILON>;
pub type Catalog<X = Hbm> = channel_fp8::Catalog<Spec, DEPTH, EPSILON, X>;
pub type Body<X = Hbm> = channel_fp8::Body<Spec, DEPTH, EPSILON, X>;
pub type Base = channel_fp8::Base<Spec, DEPTH, EPSILON>;

/// The model's Hugging Face causal LM, its projections E4M3 codes under one scale an output row.
#[derive(DeviceSend)]
pub struct ForCausalLM<Model = decoder::ForCausalLM<Size, Base, LmHead<Size, Hbm>, BlockScaled>> {
    pub model: Model,
}

impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut decoder::Input<'a, Size>,
        decoder::State<'s, Size, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for ForCausalLM
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'i mut decoder::Input<'a, Size>,
            decoder::State<'s, Size, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        channel_fp8::forward_lm::<Spec, DEPTH, EPSILON>(device, &self.model, args);
    }
}

pub mod serve {
    use super::{Capacity, DEPTH, EPSILON, HiddenHbm, Reach, Size, Spec, Stack, Work};
    use crate::models::decoder::{
        catalog::{Head, KvHeads},
        channel_fp8::layer::Layers,
        serve as driver,
    };
    use crate::ops::functional::rotary::Rotation;
    use crate::tensor::{cache::Blocks, parallel::Chip, scalar::Value};
    use furiosa_opt_std::prelude::*;

    /// The device entrypoint of the layer stack alone: the live `rows` of `input` through every layer.
    #[device(chip = 1)]
    #[allow(clippy::too_many_arguments)]
    pub fn layers(
        device: &mut Device,
        stack: &Stack<DEPTH>,
        rows: &Value,
        input: &HiddenHbm,
        rotation: &Rotation<Head, Chip, Capacity>,
        blocks: &mut Blocks<KvHeads, Head>,
        slots: &HbmTensor<i32, Chip, m![Reach]>,
        work: &Work,
    ) -> HiddenHbm {
        driver::run_layers::<Size, Stack<DEPTH>, Layers<Spec, DEPTH, EPSILON>, DEPTH>(
            device, stack, rows, input, rotation, blocks, slots, work,
        )
    }
}

const _: usize = SCALE;
