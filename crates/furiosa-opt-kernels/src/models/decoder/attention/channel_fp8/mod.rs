//! An FP8 (`W8A8`) decoder of separate projections under channel scales: its catalog tree, the
//! layer [`schedule`] and the launch that runs it.
//!
//! - Each model's module includes this one and its entrypoints by path, so device code is
//!   compiled for that model's sizes; `super` names what differs, its [`Size`], query-key-value stage and [`Plan`].
//!
//! [`Plan`]: schedule::Plan

pub mod schedule;
#[path = "../serve.rs"]
#[allow(
    clippy::duplicate_mod,
    reason = "device code is compiled for one model's sizes at a time"
)]
mod serve;

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Form;
pub use super::{Inter16th, Inter32nd, Inter64th, InterHalf, Qkv, Size};
use crate::Named;
use crate::models::decoder::{
    attention::{
        self, Geometry, Head, KvHeads, Qwen2Layer,
        extra_large::QWidth as ExtraQWidth,
        qwen3::{LmHead, QueryHeads},
    },
    launch,
};
use crate::modules::{attention::Projection, feedforward::glu::Glu, language};
use crate::ops::{
    attention::{full, geometry},
    embedding::Embedding,
    index::{gather::Gather, scatter::Scatter},
    normalization::RmsNorm,
    pointwise::{activation::Silu, add::Add, multiply::Multiply},
    rotary::Rotary,
};
use crate::specialize::attention::Decode;
use crate::tensor::{
    form::Weight,
    memory::{Hbm, Layered, Memory},
    parallel::Chip,
    scalar::F32,
    scaled::{Fp8Channel, Scaled},
};

pub type Hidden = <Size as Geometry>::Hidden;
pub type Intermediate = <Size as Geometry>::Intermediate;
pub type Vocabulary = <Size as Geometry>::Vocabulary;
pub type Groups = <Size as Geometry>::Groups;
pub type QWidth = <Size as Geometry>::Queries;
pub type Capacity = launch::Capacity<Size>;
pub type Reach = <Size as Decode>::Reach;
pub type Sequences = <Size as Decode>::Sequences;
pub type Slots = <Size as Decode>::Slots;
pub type Windows = <Size as Decode>::Windows;
pub type Waves = launch::Waves<Size>;

pub const DEPTH: usize = <Size as Geometry>::LAYERS;
pub const EPSILON: usize = <Size as Geometry>::EPSILON;
pub const SCALE: usize = geometry::scale(Head::SIZE);

const _: () = assert!(QueryHeads::<Size>::SIZE * Head::SIZE == ExtraQWidth::SIZE);

pub type ClQ = m![KvHeads / 4];
pub type ClO = m![Hidden / 2048];
pub type ClInter = m![Intermediate / InterHalf];
pub type ClDown = m![Hidden / 2048];

pub type QS = m![KvHeads % 4, Groups / 2, Hidden / 128];
pub type QE = m![Groups % 2, Head, Hidden % 128];
pub type KvS = m![KvHeads % 4, Hidden / 128];
pub type OS = m![Hidden % 2048 / 256, QWidth / 128];
pub type OE = m![Hidden % 256, QWidth % 128];
pub type MlpS = m![Intermediate % InterHalf / Inter16th, Hidden / 128];
pub type MlpE = m![Intermediate % Inter16th, Hidden % 128];
pub type DownS = m![Hidden % 2048 / 512, Intermediate / Inter64th];
pub type DownE = m![Hidden % 512, Intermediate % Inter64th];

pub type QCodes = m![{ ClQ }, { QS }, { QE }];
pub type KvCodes = m![{ ClQ }, { KvS }, Head, Hidden % 128];
pub type OCodes = m![{ ClO }, { OS }, { OE }];
pub type MlpCodes = m![{ ClInter }, { MlpS }, { MlpE }];
pub type DownCodes = m![{ ClDown }, { DownS }, { DownE }];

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
pub type MlpWeight<X = Hbm> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, MlpCodes>,
    <X as Memory>::Tensor<f32, Chip, m![Intermediate]>,
    Fp8Channel,
>;
pub type DownWeight<X = Hbm> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, DownCodes>,
    <X as Memory>::Tensor<f32, Chip, m![Hidden]>,
    Fp8Channel,
>;

pub type Norm<W, X = Hbm> =
    RmsNorm<W, EPSILON, Chip, Weight<m![W], Chip, <X as Memory>::Tensor<bf16, Chip, m![W]>>>;

/// The query, key and value projections of a layer.
pub type Projections<X = Hbm> = Projection<
    Named<"q_proj", QWeight<X>>,
    Named<"k_proj", KvWeight<X>>,
    Named<"v_proj", KvWeight<X>>,
>;

pub type Ffn<X = Hbm> = Glu<MlpWeight<X>, Silu, MlpWeight<X>, Multiply, DownWeight<X>>;

pub type Layer<X = Hbm> = Qwen2Layer<
    Qkv<X>,
    Rotary<Head, Head, bf16>,
    Scatter,
    Gather,
    full::Attention<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>,
    Named<"o_proj", OWeight<X>>,
    Ffn<X>,
    Norm<Hidden, X>,
    Add,
>;

pub type Catalog<X = Hbm> = language::Decoder<
    Named<
        "embed_tokens",
        Embedding<
            Vocabulary,
            Hidden,
            Chip,
            Weight<
                m![Vocabulary, Hidden],
                Chip,
                <X as Memory>::Tensor<bf16, Chip, m![Vocabulary, Hidden]>,
            >,
        >,
    >,
    Layer<Layered<DEPTH, X>>,
    Norm<Hidden, X>,
    LmHead<Size, X>,
>;

pub type Body<X = Hbm> = Catalog<X>::Body;

/// The model's Hugging Face causal LM, its projections E4M3 codes under one scale an output row.
#[derive(DeviceSend)]
pub struct ForCausalLM<
    Model = attention::ForCausalLM<
        Size,
        launch::Over<Size, Body<Hbm>, Form, Hbm>,
        LmHead<Size, Hbm>,
        Form,
    >,
> {
    pub model: Model,
}

/// Runs a launch's live `rows` through the layers.
#[allow(clippy::too_many_arguments)]
#[inline]
fn run(
    device: &mut Device,
    rows: usize,
    stack: &Layer<Layered<DEPTH, Hbm>>,
    input: schedule::HiddenHbm,
    rot_low: &schedule::RotHbm,
    rot_high: &schedule::RotHbm,
    cache: schedule::LayerCache<'_>,
    work: &schedule::LayerWork<'_>,
) -> schedule::HiddenHbm {
    let plan = schedule::Plan::SELECTED;
    schedule::run(
        device, rows, stack, input, rot_low, rot_high, cache, work, plan,
    )
}
