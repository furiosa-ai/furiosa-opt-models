//! Llama 3.1 with NVFP4 weights, BF16 activations and BF16 KV cache.
//! Its layers use resident QKV, tiled MLP and input-partitioned O kernels.

pub use super::{
    DEPTH, Dimensions, EPSILON, Groups, Hidden, Intermediate, KvWidth, QWidth, Vocabulary,
};
use crate::models::decoder::{self, Head, KvHeads, form, qwen3};
use crate::modules::attention::{self, Projection};
use crate::modules::language;
use crate::modules::transformer::PreNorm;
use crate::ops::attention::full;
use crate::ops::index::{gather::Gather, scatter::Scatter};
use crate::ops::linear::nvfp4::tiled::{mlp::Mlp, output::Output, qkv::QkvProjection};
use crate::ops::rotary::Rotary;
use crate::ops::{embedding::Embedding, normalization::RmsNorm, pointwise::add::Add};
use crate::tensor::Weight;
use crate::tensor::memory::{Depth, Dram, Memory, Transfer};
use crate::tensor::parallel::Chip;
use crate::tensor::quantization::nvfp4::W4A16;
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Compile-time tiling policy for NVFP4 linear projections.
pub trait Mode: 'static {
    const INVARIANT: bool;
}

/// Select projection tiling by live row count.
pub struct Adaptive;

impl Mode for Adaptive {
    const INVARIANT: bool = false;
}

/// Fix projection tiling across batch sizes so each row keeps its bits.
pub struct Invariant;

impl Mode for Invariant {
    const INVARIANT: bool = true;
}

/// The served causal model: a native weight tree and validated, unused cache calibration.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct ForCausalLM<M: Mode = Adaptive, Model = Causal<Dram>> {
    pub model: Model,
    pub calibration: Calibration,
    pub mode: PhantomData<fn() -> M>,
}

/// The causal model whose leaves lie in memory `X`.
pub type Causal<X> = decoder::ForCausalLM<
    Dimensions,
    decoder::Over<Dimensions, Body<X>, form::Nvfp4BlockScaled<W4A16>, (), DEPTH, X>,
    qwen3::LmHead<Dimensions, X>,
    form::Nvfp4BlockScaled<W4A16>,
>;

/// Source: <https://github.com/huggingface/transformers/blob/v4.55.0/src/transformers/models/llama/modeling_llama.py>.
pub type Body<X = Dram> = language::Normalized<
    language::Backbone<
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
        Layer<(Depth<DEPTH>, X)>,
    >,
    Norm<X>,
>;
pub type Layer<X = Dram> = PreNorm<
    attention::Cached<
        Qkv<X>,
        Rotary<Head, Head, bf16>,
        Scatter,
        Gather,
        full::Attention<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>,
        Output<QWidth, Hidden, X>,
    >,
    Mlp<Hidden, Intermediate, X>,
    Norm<X>,
    Add,
>;
pub type Qkv<X = Dram> = Projection<
    QkvProjection<Hidden, QWidth, X>,
    QkvProjection<Hidden, KvWidth, X>,
    QkvProjection<Hidden, KvWidth, X>,
>;
pub type Norm<X = Dram> = RmsNorm<
    Hidden,
    EPSILON,
    Chip,
    Weight<m![Hidden], Chip, <X as Memory>::Tensor<bf16, Chip, m![Hidden]>>,
>;

axes![QueryHeads = 32];
const SCALE: usize = crate::ops::attention::geometry::scale(Head::SIZE);

/// Marker for validated, unused cache calibration. BF16 KV uses neither scale.
#[derive(Clone, Copy, Default, DeviceSend, Transfer)]
pub struct Calibration;
