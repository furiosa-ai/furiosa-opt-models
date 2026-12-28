//! Llama 3.1 8B FP8 (`W8A8`): the shared channel-scaled decoder over Llama's sizes, whose heads
//! are rotated as projected.
//!
//! - The checkpoint's codes and channel scales load unchanged, and each token's activation is
//!   scaled at serve, as the checkpoint declares.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::models::decoder::channel_fp8::{self, HeadGainDm};
pub use crate::models::decoder::channel_fp8::{
    Capacity, ClDown, ClO, ClQ, Groups, Hidden, KvCodes, KvS, KvWeight, OCodes, OE, OS, OWeight,
    Projections, QCodes, QE, QS, QWeight, QWidth, Reach, Sequences, Slots, Waves, Windows,
};
use crate::models::decoder::serve as driver;
use crate::models::decoder::{self, Geometry, Head, form::TokenScaled, qwen3::LmHead};
use crate::ops::functional::normalization::RmsNorm;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Sub, Target, Tdma};
use crate::tensor::{
    memory::{Hbm, Layered, Memory},
    parallel::Chip,
};
use crate::{Module, Optimized};
pub use serve::layers;

/// A published Llama 3.1 checkpoint size of this form, by its hub spelling.
pub type Size<const N: &'static str> = super::Size31<"FP8", N>;
pub type Intermediate = <Size<"8B"> as Geometry>::Intermediate;
pub type Vocabulary = <Size<"8B"> as Geometry>::Vocabulary;
pub const DEPTH: usize = <Size<"8B"> as Geometry>::LAYERS;
pub const EPSILON: usize = <Size<"8B"> as Geometry>::EPSILON;
pub type Norm<W, X = Hbm> = driver::Norm<W, EPSILON, X>;
pub type HiddenHbm = driver::HiddenHbm<Size<"8B">>;
pub type RotHbm = driver::RotHbm<Size<"8B">>;
pub type Work = driver::Work<Size<"8B">>;

// A cluster's half of the feed-forward's hidden features, then their 16th, 32nd and 64th parts.
axes![
    InterHalf = 7168,
    Inter16th = 896,
    Inter32nd = 448,
    Inter64th = 224
];

/// Channel-scaled FP8 configuration for Llama 3.1 8B.
pub struct Spec;

impl channel_fp8::Spec for Spec {
    type Size = Size<"8B">;
    type Form = TokenScaled;
    type InterHalf = InterHalf;
    type Inter16th = Inter16th;
    type Inter32nd = Inter32nd;
    type Inter64th = Inter64th;
    /// Down-projection inputs of the `R` rows a register holds: 224 features are seven flits,
    /// which pair across two outputs, so eight row groups share each flit.
    type DownRegister<R: AxisName> = m![
        R / 64,
        Intermediate % Inter64th / 32,
        R / 8 % 8,
        Intermediate % 32
    ];
    type Qkv<X: Memory> = Projections<X>;
    type HeadGain<S: M> = PhantomData<S>;

    #[inline]
    fn projections<const L: usize>(
        qkv: &Self::Qkv<Layered<L, Hbm>>,
    ) -> &Projections<Layered<L, Hbm>> {
        qkv
    }

    #[inline]
    fn head_gains<Q: M, K: M, const L: usize>(
        _: &mut Device,
        _: &Self::Qkv<Layered<L, Hbm>>,
        _: usize,
    ) -> (Self::HeadGain<Q>, Self::HeadGain<K>)
    where
        Contramap<HeadGainDm<Q>, Tdma>:
            for<'a> Module<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<Q>>,
        Contramap<HeadGainDm<K>, Tdma>:
            for<'a> Module<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<K>>,
    {
        (PhantomData, PhantomData)
    }

    #[inline]
    fn normalize_aside<T, S: M, const E: usize>(_: &mut Device, rows: T, _: &Self::HeadGain<S>) -> T
    where
        Target<RmsNorm<Head, E, Chip, ()>, T, Direct<Sub>>:
            for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>,
    {
        rows
    }

    #[inline]
    fn normalize_head<T, S: M, const E: usize>(_: &mut Device, rows: T, _: &Self::HeadGain<S>) -> T
    where
        RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>,
    {
        rows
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
pub type Tree<X = Hbm> = channel_fp8::Tree<Spec, DEPTH, EPSILON, X>;
pub type Body<X = Hbm> = channel_fp8::Body<Spec, DEPTH, EPSILON, X>;
pub type Base = channel_fp8::Base<Spec, DEPTH, EPSILON>;

/// The model's Hugging Face causal LM, its projections E4M3 codes under one scale an output row.
pub type ForCausalLM<
    Model = decoder::ForCausalLM<Size<"8B">, Base, LmHead<Size<"8B">, Hbm>, TokenScaled>,
> = Optimized<Model>;

impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut decoder::Input<'a, Size<"8B">>,
        decoder::State<'s, Size<"8B">, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for ForCausalLM
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'i mut decoder::Input<'a, Size<"8B">>,
            decoder::State<'s, Size<"8B">, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        channel_fp8::forward_lm::<Spec, DEPTH, EPSILON>(device, &self.0, args);
    }
}

pub mod serve {
    use super::{Capacity, DEPTH, EPSILON, HiddenHbm, Reach, Spec, Stack, Work};
    use crate::models::decoder::{Head, KvHeads, channel_fp8};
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
        channel_fp8::run_layers::<Spec, DEPTH, EPSILON>(
            device, stack, rows, input, rotation, blocks, slots, work,
        )
    }
}
