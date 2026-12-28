//! An FP8 (`W8A8`) decoder of separate projections under channel scales: its catalog tree, the
//! layer [`layer`] and the launch that runs it.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::models::decoder::catalog::{Geometry, Head, KvHeads, Qwen2Layer};
use crate::models::decoder::qwen3::{self, LmHead};
use crate::models::decoder::serve::{Norm, SCALE};
use crate::models::decoder::{self, Decode};
use crate::modules::attention::Projection;
use crate::modules::feedforward::glu::Glu;
use crate::modules::generic::Named;
use crate::modules::language;
use crate::ops::functional::activation::Silu;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::activation::elementwise::multiply::Multiply;
use crate::ops::functional::attention::{full, geometry};
use crate::ops::functional::embedding::Embedding;
use crate::ops::functional::embedding::gather::Gather;
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::normalization::RmsNorm;
use crate::ops::functional::rotary::Rotary;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::fold::dot::ActTrfElem;
use crate::ops::primitives::method::{Direct, Sub, Target, Tdma};
use crate::tensor::Weight;
use crate::tensor::map::ConstMapping;
use crate::tensor::memory::{Hbm, Layered, Memory};
use crate::tensor::parallel::Chip;
use crate::tensor::quant::scaled::{Fp8Channel, Scaled};
use crate::tensor::scalar::F32;
use crate::{Module, Optimized};

pub mod layer;

pub type Hidden = geometry::Hidden<4096>;
pub type Groups = geometry::QueryGroups<4>;
pub type QWidth = geometry::QueryWidth<4096>;
pub type Capacity = <qwen3::Size<"8B"> as Decode>::Capacity;
pub type Reach = <qwen3::Size<"8B"> as Decode>::Reach;
pub type Sequences = <qwen3::Size<"8B"> as Decode>::Sequences;
pub type Slots = <qwen3::Size<"8B"> as Decode>::Slots;
pub type Windows = <qwen3::Size<"8B"> as Decode>::Windows;
pub type Waves = decoder::Waves<qwen3::Size<"8B">>;

pub type Intermediate<C> = <<C as Spec>::Size as Geometry>::Intermediate;
pub type Vocabulary<C> = <<C as Spec>::Size as Geometry>::Vocabulary;
pub type InterHalf<C> = <C as Spec>::InterHalf;
pub type Inter16th<C> = <C as Spec>::Inter16th;
pub type Inter32nd<C> = <C as Spec>::Inter32nd;
pub type Inter64th<C> = <C as Spec>::Inter64th;

pub type ClQ = m![KvHeads / 4];
pub type ClO = m![Hidden / 2048];
pub type ClInterOf<Inter, Half> = m![{ Symbol<Inter> } / ({ Symbol<Half> })];
pub type ClInter<C> = ClInterOf<Intermediate<C>, InterHalf<C>>;
pub type ClDown = m![Hidden / 2048];

pub type QS = m![KvHeads % 4, Groups / 2, Hidden / 128];
pub type QE = m![Groups % 2, Head, Hidden % 128];
pub type KvS = m![KvHeads % 4, Hidden / 128];
pub type OS = m![Hidden % 2048 / 256, QWidth / 128];
pub type OE = m![Hidden % 256, QWidth % 128];
pub type MlpSOf<Inter, Half, S16> =
    m![{ Symbol<Inter> } % ({ Symbol<Half> }) / ({ Symbol<S16> }), Hidden / 128];
pub type MlpEOf<Inter, S16> = m![{ Symbol<Inter> } % ({ Symbol<S16> }), Hidden % 128];
pub type DownSOf<Inter, S64> = m![Hidden % 2048 / 512, { Symbol<Inter> } / ({ Symbol<S64> })];
pub type DownEOf<Inter, S64> = m![Hidden % 512, { Symbol<Inter> } % ({ Symbol<S64> })];
pub type MlpS<C> = MlpSOf<Intermediate<C>, InterHalf<C>, Inter16th<C>>;
pub type MlpE<C> = MlpEOf<Intermediate<C>, Inter16th<C>>;
pub type DownS<C> = DownSOf<Intermediate<C>, Inter64th<C>>;
pub type DownE<C> = DownEOf<Intermediate<C>, Inter64th<C>>;

pub type QCodes = m![{ ClQ }, { QS }, { QE }];
pub type KvCodes = m![{ ClQ }, { KvS }, Head, Hidden % 128];
pub type OCodes = m![{ ClO }, { OS }, { OE }];
pub type MlpCodesOf<Inter, Half, S16> =
    m![{ ClInterOf<Inter, Half> }, { MlpSOf<Inter, Half, S16> }, { MlpEOf<Inter, S16> }];
pub type DownCodesOf<Inter, S64> = m![{ ClDown }, { DownSOf<Inter, S64> }, { DownEOf<Inter, S64> }];
pub type MlpCodes<C> = MlpCodesOf<Intermediate<C>, InterHalf<C>, Inter16th<C>>;
pub type DownCodes<C> = DownCodesOf<Intermediate<C>, Inter64th<C>>;

pub type QWeight<X = Hbm> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, QCodes>,
    <X as Memory>::Tensor<f32, Chip, m![KvHeads, Groups, Head]>,
    Fp8Channel,
>;
pub type KvWeight<X = Hbm> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, KvCodes>,
    <X as Memory>::Tensor<f32, Chip, m![KvHeads, Head]>,
    Fp8Channel,
>;
pub type OWeight<X = Hbm> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, OCodes>,
    <X as Memory>::Tensor<f32, Chip, m![Hidden]>,
    Fp8Channel,
>;
pub type MlpWeight<C, X = Hbm> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, MlpCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![{ Symbol<Intermediate<C>> }]>,
    Fp8Channel,
>;
pub type DownWeight<C, X = Hbm> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, DownCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![Hidden]>,
    Fp8Channel,
>;

/// The query, key and value projections of a layer.
pub type Projections<X = Hbm> = Projection<
    Named<"q_proj", QWeight<X>>,
    Named<"k_proj", KvWeight<X>>,
    Named<"v_proj", KvWeight<X>>,
>;

pub type Ffn<C, X = Hbm> = Glu<MlpWeight<C, X>, Silu, MlpWeight<C, X>, Multiply, DownWeight<C, X>>;

pub type Layer<C, const EPSILON: usize, X = Hbm> = Qwen2Layer<
    <C as Spec>::Qkv<X>,
    Rotary<Head, Head, bf16>,
    Scatter,
    Gather,
    full::Attention<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>,
    Named<"o_proj", OWeight<X>>,
    Ffn<C, X>,
    Norm<Hidden, EPSILON, X>,
    Add,
>;

pub type Stack<C, const L: usize, const EPSILON: usize> = Layer<C, EPSILON, Layered<L, Hbm>>;

pub type Catalog<C, const DEPTH: usize, const EPSILON: usize, X = Hbm> = language::Decoder<
    Named<
        "embed_tokens",
        Embedding<
            Vocabulary<C>,
            Hidden,
            Chip,
            Weight<
                m![{ Symbol<Vocabulary<C>> }, Hidden],
                Chip,
                <X as Memory>::Tensor<bf16, Chip, m![{ Symbol<Vocabulary<C>> }, Hidden]>,
            >,
        >,
    >,
    Layer<C, EPSILON, Layered<DEPTH, X>>,
    Norm<Hidden, EPSILON, X>,
    LmHead<<C as Spec>::Size, X>,
>;

pub type Body<C, const DEPTH: usize, const EPSILON: usize, X = Hbm> =
    Catalog<C, DEPTH, EPSILON, X>::Body;

pub type Base<C, const DEPTH: usize, const EPSILON: usize> =
    decoder::Over<<C as Spec>::Size, Body<C, DEPTH, EPSILON, Hbm>, <C as Spec>::Form, Hbm>;

pub type HeadGainDm<S> = DmTensor<bf16, Chip, ClQ, S, m![Head]>;

/// What differs between channel-scaled FP8 decoders: intermediate tiling and optional head norms.
pub trait Spec: Sized + 'static {
    type Size: Geometry<Hidden = Hidden, Groups = Groups, Queries = QWidth>
        + Decode<
            Capacity = Capacity,
            Reach = Reach,
            Sequences = Sequences,
            Slots = Slots,
            Windows = Windows,
        > + 'static;
    type Form: 'static;
    type InterHalf: AxisName;
    type Inter16th: AxisName;
    type Inter32nd: AxisName;
    type Inter64th: AxisName;
    type DownRegister<R: AxisName>: ActTrfElem;
    type Qkv<X: Memory>;
    type HeadGain<S: M>;

    fn projections<const L: usize>(
        qkv: &Self::Qkv<Layered<L, Hbm>>,
    ) -> &Projections<Layered<L, Hbm>>;

    fn head_gains<Q: M, K: M, const L: usize>(
        device: &mut Device,
        qkv: &Self::Qkv<Layered<L, Hbm>>,
        layer: usize,
    ) -> (Self::HeadGain<Q>, Self::HeadGain<K>)
    where
        Contramap<HeadGainDm<Q>, Tdma>:
            for<'a> Module<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<Q>>,
        Contramap<HeadGainDm<K>, Tdma>:
            for<'a> Module<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<K>>;

    fn normalize_aside<T, S: M, const EPSILON: usize>(
        device: &mut Device,
        rows: T,
        gain: &Self::HeadGain<S>,
    ) -> T
    where
        Target<RmsNorm<Head, EPSILON, Chip, ()>, T, Direct<Sub>>:
            for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>;

    fn normalize_head<T, S: M, const EPSILON: usize>(
        device: &mut Device,
        rows: T,
        gain: &Self::HeadGain<S>,
    ) -> T
    where
        RmsNorm<Head, EPSILON, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>;
}

/// Runs a channel-scaled FP8 `ForCausalLM` through its layer stack and greedy head.
#[inline]
pub fn forward_lm<'i, 'a, 's, 'b, C: Spec, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    model: &decoder::ForCausalLM<C::Size, Base<C, DEPTH, EPSILON>, LmHead<C::Size, Hbm>, C::Form>,
    (input, state): (
        &'i mut decoder::Input<'a, C::Size>,
        decoder::State<'s, C::Size, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    ),
) {
    let (body, tokens) = state;
    let (head, selected) =
        decoder::serve::run_body::<C::Size, Stack<C, DEPTH, EPSILON>, C::Form, DEPTH, EPSILON>(
            device,
            &model.model,
            (input, body),
            layer::forward::<C, DEPTH, EPSILON>,
        );
    model.lm_head.read(device, &head, selected, tokens);
}

/// Runs a channel-scaled FP8 layer stack alone over the live `rows` of `input`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn run_layers<C: Spec, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    stack: &Stack<C, DEPTH, EPSILON>,
    rows: &crate::tensor::scalar::Value,
    input: &decoder::serve::HiddenHbm<C::Size>,
    rotation: &crate::ops::functional::rotary::Rotation<Head, Chip, Capacity>,
    blocks: &mut crate::tensor::cache::Blocks<KvHeads, Head>,
    slots: &HbmTensor<i32, Chip, m![Reach]>,
    work: &decoder::serve::Work<C::Size>,
) -> decoder::serve::HiddenHbm<C::Size> {
    decoder::serve::run_layers::<C::Size, Stack<C, DEPTH, EPSILON>, DEPTH>(
        device,
        stack,
        rows,
        input,
        rotation,
        blocks,
        slots,
        work,
        layer::forward::<C, DEPTH, EPSILON>,
    )
}
