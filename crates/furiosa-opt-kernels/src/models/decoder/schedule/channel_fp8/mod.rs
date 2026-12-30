//! An FP8 (`W8A8`) decoder of separate projections under channel scales: its weight tree, the
//! layer [`layer`] and the launch that runs it.

use crate::Module;
use crate::functional::F32;
use crate::functional::activation::Silu;
use crate::functional::activation::elementwise::add::Add;
use crate::functional::activation::elementwise::multiply::Multiply;
use crate::functional::attention::full;
use crate::functional::embedding::gather::Gather;
use crate::functional::embedding::scatter::Scatter;
use crate::functional::normalization::RmsNorm;
use crate::functional::rotary::Rotary;
use crate::models::decoder;
use crate::models::decoder::schedule::serve;
use crate::models::decoder::schedule::serve::{Axes, Norm, SCALE};
use crate::models::decoder::{Head, KvHeads};
use crate::modules::attention::{Cached, Projection};
use crate::modules::feedforward::glu::Glu;
use crate::modules::transformer::PreNorm;
use crate::primitives::{Command, Contramap, Transport};
use crate::tensor::Chip;
use crate::tensor::memory::{Depth, Dram, Memory};
use crate::tensor::quantization::{Quantization, Scaled, Shape};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

pub(crate) mod layer;

pub(crate) type Hidden<C> = <<C as Spec>::Size as Axes>::Hidden;
pub(crate) type Groups<C> = <<C as Spec>::Size as Axes>::Groups;
pub(crate) type QWidth<C> = <<C as Spec>::Size as Axes>::QueryWidth;

pub(crate) type Capacity = decoder::Capacity;
pub(crate) type Reach = decoder::Reach;
pub(crate) type Intermediate<C> = <<C as Spec>::Size as Axes>::Intermediate;
pub(crate) type Vocabulary<C> = <<C as Spec>::Size as Axes>::Vocabulary;
pub(crate) type InterHalf<C> = <C as Spec>::InterHalf;
pub(crate) type Inter16th<C> = <C as Spec>::Inter16th;
pub(crate) type Inter32nd<C> = <C as Spec>::Inter32nd;
pub(crate) type Inter64th<C> = <C as Spec>::Inter64th;

pub type ClQ = m![KvHeads / 4];
pub type ClO<C> = m![{ Symbol<Hidden<C>> } / 2048];
pub(crate) type ClInterOf<Inter, Half> = m![{ Symbol<Inter> } / ({ Symbol<Half> })];
pub(crate) type ClInter<C> = ClInterOf<Intermediate<C>, InterHalf<C>>;
pub type ClDown<C> = m![{ Symbol<Hidden<C>> } / 2048];

pub type QS<C> = m![KvHeads % 4, { Symbol<Groups<C>> } / 2, { Symbol<Hidden<C>> } / 128];
pub type QE<C> = m![{ Symbol<Groups<C>> } % 2, Head, { Symbol<Hidden<C>> } % 128];
pub type KvS<C> = m![KvHeads % 4, { Symbol<Hidden<C>> } / 128];
pub type OS<C> = m![{ Symbol<Hidden<C>> } % 2048 / 256, { Symbol<QWidth<C>> } / 128];
pub type OE<C> = m![{ Symbol<Hidden<C>> } % 256, { Symbol<QWidth<C>> } % 128];
pub(crate) type MlpSOf<C, Inter, Half, S16> =
    m![{ Symbol<Inter> } % ({ Symbol<Half> }) / ({ Symbol<S16> }), { Symbol<Hidden<C>> } / 128];
pub(crate) type MlpEOf<C, Inter, S16> =
    m![{ Symbol<Inter> } % ({ Symbol<S16> }), { Symbol<Hidden<C>> } % 128];
pub(crate) type DownSOf<C, Inter, S64> =
    m![{ Symbol<Hidden<C>> } % 2048 / 512, { Symbol<Inter> } / ({ Symbol<S64> })];
pub(crate) type DownEOf<C, Inter, S64> =
    m![{ Symbol<Hidden<C>> } % 512, { Symbol<Inter> } % ({ Symbol<S64> })];
pub(crate) type MlpS<C> = MlpSOf<C, Intermediate<C>, InterHalf<C>, Inter16th<C>>;
pub(crate) type MlpE<C> = MlpEOf<C, Intermediate<C>, Inter16th<C>>;
pub(crate) type DownS<C> = DownSOf<C, Intermediate<C>, Inter64th<C>>;
pub(crate) type DownE<C> = DownEOf<C, Intermediate<C>, Inter64th<C>>;

pub type QCodes<C> = m![{ ClQ }, { QS<C> }, { QE<C> }];
pub type KvCodes<C> = m![{ ClQ }, { KvS<C> }, Head, { Symbol<Hidden<C>> } % 128];
pub type OCodes<C> = m![{ ClO<C> }, { OS<C> }, { OE<C> }];
pub(crate) type MlpCodesOf<C, Inter, Half, S16> =
    m![{ ClInterOf<Inter, Half> }, { MlpSOf<C, Inter, Half, S16> }, { MlpEOf<C, Inter, S16> }];
pub(crate) type DownCodesOf<C, Inter, S64> =
    m![{ ClDown<C> }, { DownSOf<C, Inter, S64> }, { DownEOf<C, Inter, S64> }];
pub(crate) type MlpCodes<C> = MlpCodesOf<C, Intermediate<C>, InterHalf<C>, Inter16th<C>>;
pub(crate) type DownCodes<C> = DownCodesOf<C, Intermediate<C>, Inter64th<C>>;

pub type QWeight<C, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, QCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![KvHeads, { Symbol<Groups<C>> }, Head]>,
    { Quantization::Fp8Channel },
    Shape<m![{ Symbol<Hidden<C>> }], m![KvHeads, { Symbol<Groups<C>> }, Head]>,
>;
pub type KvWeight<C, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, KvCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![KvHeads, Head]>,
    { Quantization::Fp8Channel },
    Shape<m![{ Symbol<Hidden<C>> }], m![KvHeads, Head]>,
>;
pub type OWeight<C, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, OCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![{ Symbol<Hidden<C>> }]>,
    { Quantization::Fp8Channel },
    Shape<m![{ Symbol<QWidth<C>> }], m![{ Symbol<Hidden<C>> }]>,
>;
pub(crate) type MlpWeight<C, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, MlpCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![{ Symbol<Intermediate<C>> }]>,
    { Quantization::Fp8Channel },
    Shape<m![{ Symbol<Hidden<C>> }], m![{ Symbol<Intermediate<C>> }]>,
>;
pub(crate) type DownWeight<C, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, DownCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![{ Symbol<Hidden<C>> }]>,
    { Quantization::Fp8Channel },
    Shape<m![{ Symbol<Intermediate<C>> }], m![{ Symbol<Hidden<C>> }]>,
>;

/// The query, key and value projections of a layer.
pub type Projections<C, X = Dram> = Projection<QWeight<C, X>, KvWeight<C, X>, KvWeight<C, X>>;

pub(crate) type Ffn<C, X = Dram> =
    Glu<MlpWeight<C, X>, Silu, MlpWeight<C, X>, Multiply, DownWeight<C, X>>;

pub(crate) type Layer<C, const EPSILON: usize, X = Dram> = PreNorm<
    Cached<
        <C as Spec>::Qkv<X>,
        Rotary<Head, Head, bf16>,
        Scatter,
        Gather,
        full::Attention<PhantomData<(KvHeads, Groups<C>, Head)>, F32<SCALE>>,
        OWeight<C, X>,
    >,
    Ffn<C, X>,
    Norm<Hidden<C>, EPSILON, X>,
    Add,
>;

pub(crate) type Stack<C, const L: usize, const EPSILON: usize> =
    Layer<C, EPSILON, (Depth<L>, Dram)>;

/// The body of `DEPTH` layers: the embedding, the layers stacked leaf by leaf and the final norm.
pub(crate) type Body<C, const DEPTH: usize, const EPSILON: usize> =
    serve::DecoderBody<<C as Spec>::Size, Stack<C, DEPTH, EPSILON>, EPSILON>;

pub(crate) type HeadGainDm<S> = DmTensor<bf16, Chip, ClQ, S, m![Head]>;

/// What differs between channel-scaled FP8 decoders: intermediate tiling and optional head norms.
pub trait Spec: Sized + 'static {
    type Size: Axes;
    type InterHalf: AxisName;
    type Inter16th: AxisName;
    type Inter32nd: AxisName;
    type Inter64th: AxisName;
    type DownRegister<R: AxisName>: M;
    type Qkv<X: Memory>;
    type HeadGain<S: M>;

    fn projections<const L: usize>(
        qkv: &Self::Qkv<(Depth<L>, Dram)>,
    ) -> &Projections<Self, (Depth<L>, Dram)>;

    fn head_gains<Q: M, K: M, const L: usize>(
        device: &mut Device,
        qkv: &Self::Qkv<(Depth<L>, Dram)>,
        layer: usize,
    ) -> (Self::HeadGain<Q>, Self::HeadGain<K>)
    where
        Contramap<HeadGainDm<Q>, { Transport::Tdma }>:
            for<'a> Command<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<Q>>,
        Contramap<HeadGainDm<K>, { Transport::Tdma }>:
            for<'a> Command<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<K>>;

    fn normalize_aside<S: M, Rows: M + 'static, const EPSILON: usize>(
        device: &mut Device,
        rows: DmTensor<bf16, Chip, ClQ, S, m![{ Rows }, Head]>,
        gain: &Self::HeadGain<S>,
    ) -> DmTensor<bf16, Chip, ClQ, S, m![{ Rows }, Head]>;

    fn normalize_head<T, S: M, const EPSILON: usize>(
        device: &mut Device,
        rows: T,
        gain: &Self::HeadGain<S>,
    ) -> T
    where
        RmsNorm<Head, EPSILON, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>;
}
