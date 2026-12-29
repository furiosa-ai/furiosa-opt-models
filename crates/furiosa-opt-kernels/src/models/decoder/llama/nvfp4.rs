//! Llama 3.1 8B with NVFP4 weights, BF16 activations and BF16 KV cache.
//! Its layers use resident QKV, tiled MLP and input-partitioned O kernels.

use crate::models::decoder::{self, Decode, Geometry, Head, KvHeads, form, qwen3};
use crate::modules::attention::{self, Attention, KeyValue, Positioned, Projection};
use crate::modules::language;
use crate::modules::transformer::PreNorm;
use crate::ops::attention::full;
use crate::ops::index::{gather::Gather, scatter::Scatter};
use crate::ops::linear::nvfp4::tiled::{
    self,
    mlp::{Down, Mlp},
    output::Output,
    panels::Panels,
    qkv::QkvProjection,
};
use crate::ops::rotary::Rotary;
use crate::ops::{embedding::Embedding, normalization::RmsNorm, pointwise::add::Add};
use crate::tensor::Weight;
use crate::tensor::memory::{Depth, Dram, Memory, Transfer};
use crate::tensor::parallel::Chip;
use crate::tensor::quantization::{BlockScaled, nvfp4::W4A16};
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
#[derive(DeviceSend)]
pub struct ForCausalLM<M: Mode = Adaptive, X: Memory = Dram> {
    pub model: decoder::ForCausalLM<
        Size<"8B">,
        decoder::Over<Size<"8B">, Body<X>, form::Nvfp4BlockScaled<W4A16>, X>,
        qwen3::LmHead<Size<"8B">, X>,
        form::Nvfp4BlockScaled<W4A16>,
    >,
    pub calibration: Calibration,
    pub mode: PhantomData<fn() -> M>,
}

/// Source: <https://github.com/huggingface/transformers/blob/v4.55.0/src/transformers/models/llama/modeling_llama.py>.
type Tree<X> = language::Decoder<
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
    Norm<X>,
    qwen3::LmHead<Size<"8B">, X>,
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
pub type Body<X = Dram> = Tree<X>::Body;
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

impl Layer<(Depth<DEPTH>, Dram)> {
    pub fn layer(&self, index: usize) -> Layer {
        slice_layer(self, index)
    }
}

/// A published NVFP4 Llama 3.1 checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;
type Original = super::Size<"8B">;
pub type Hidden = <Original as Geometry>::Hidden;
pub type Intermediate = <Original as Geometry>::Intermediate;
pub type Vocabulary = <Original as Geometry>::Vocabulary;
pub type Groups = <Original as Geometry>::Groups;
pub type QWidth = <Original as Geometry>::Queries;
axes![KvWidth = 1024, QueryHeads = 32];
pub const DEPTH: usize = 32;
pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;
const SCALE: usize = crate::ops::attention::geometry::scale(Head::SIZE);

impl Geometry for Size<"8B"> {
    const SIZE: &'static str = "8B";
    const MODEL_TYPE: &'static str = "llama";
    type Queries = QWidth;
    type Hidden = Hidden;
    type Intermediate = Intermediate;
    type Vocabulary = Vocabulary;
    type KvHeads = KvHeads;
    type Groups = Groups;
    type Head = Head;
    type Layers<L> = [L; DEPTH];
    type Norm<W: AxisName, X: Memory> = <Original as Geometry>::Norm<W, X>;
    const LAYERS: usize = DEPTH;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

impl Decode for Size<"8B"> {
    type Rows = <Original as Decode>::Rows;
    type Windows = <Original as Decode>::Windows;
    type Capacity = <Original as Decode>::Capacity;
    type Reach = <Original as Decode>::Reach;
    type Sequences = <Original as Decode>::Sequences;
    type Slots = <Original as Decode>::Slots;
}

/// Marker for validated, unused cache calibration. BF16 KV uses neither scale.
#[derive(Clone, Copy, Default, DeviceSend, Transfer)]
pub struct Calibration;

fn slice_weights<I: AxisName, O: AxisName, W: M + 'static, B: M + 'static>(
    from: &tiled::Weights<I, O, W, B, (Depth<DEPTH>, Dram)>,
    index: usize,
) -> tiled::Weights<I, O, W, B, Dram> {
    BlockScaled::new(
        Depth::<DEPTH>::layer(&from.weight, index),
        Depth::<DEPTH>::layer(&from.weight_scale, index),
        tiled::Scales {
            output: Depth::<DEPTH>::layer(&from.contract.output, index),
        },
    )
}

fn slice_layer(stack: &Layer<(Depth<DEPTH>, Dram)>, index: usize) -> Layer {
    let slice_norm = |norm: &Norm<(Depth<DEPTH>, Dram)>| {
        RmsNorm::new(Weight::new(Depth::<DEPTH>::layer(
            &norm.weight.tensor,
            index,
        )))
    };
    let attn = &stack.self_attn;
    let qkv = &attn.qkv.projection;
    let projection = Projection {
        query: QkvProjection {
            weights: slice_weights(&qkv.query.weights, index),
        },
        key: QkvProjection {
            weights: slice_weights(&qkv.key.weights, index),
        },
        value: QkvProjection {
            weights: slice_weights(&qkv.value.weights, index),
        },
    };
    let self_attn = Attention {
        qkv: Positioned {
            projection,
            positions: Rotary::new(),
        },
        cache: KeyValue {
            write: Scatter,
            read: Gather,
        },
        attend: full::Attention::default(),
        output: Output {
            weights: slice_weights(&attn.output.weights, index),
        },
    };
    let mlp = Mlp {
        gate_proj: Panels {
            weights: slice_weights(&stack.mlp.gate_proj.weights, index),
        },
        up_proj: Panels {
            weights: slice_weights(&stack.mlp.up_proj.weights, index),
        },
        down_proj: Down {
            weights: slice_weights(&stack.mlp.down_proj.weights, index),
        },
    };
    PreNorm {
        input_layernorm: slice_norm(&stack.input_layernorm),
        self_attn,
        attention_add: Add,
        post_attention_layernorm: slice_norm(&stack.post_attention_layernorm),
        mlp,
        mlp_add: Add,
    }
}
