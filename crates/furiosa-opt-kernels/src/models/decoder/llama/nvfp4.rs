//! Llama 3.1 8B with NVFP4 weights, BF16 activations and BF16 KV cache.
//! Its layers use resident QKV, tiled MLP and input-partitioned O kernels.

use crate::models::decoder::{self, Decode, Geometry, Head, KvHeads, form, qwen3};
use crate::modules::attention::{Attention, KeyValue, Positioned, Projection};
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
use crate::tensor::{
    Weight,
    memory::{Hbm, Layered, Memory, StackedMemory},
    parallel::Chip,
    quant::{BlockScaled, nvfp4::W4A16},
    scalar::F32,
};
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
pub struct ForCausalLM<M: Mode = Adaptive, Space: Memory = Hbm> {
    pub model: decoder::ForCausalLM<
        Size<"8B">,
        decoder::Over<Size<"8B">, Body<Space>, form::Nvfp4BlockScaled<W4A16>, Space>,
        qwen3::LmHead<Size<"8B">, Space>,
        form::Nvfp4BlockScaled<W4A16>,
    >,
    pub calibration: Calibration,
    pub mode: PhantomData<fn() -> M>,
}

/// Source: <https://github.com/huggingface/transformers/blob/v4.55.0/src/transformers/models/llama/modeling_llama.py>.
type Tree<Space> = language::Decoder<
    Embedding<
        Vocabulary,
        Hidden,
        Chip,
        Weight<
            m![Vocabulary, Hidden],
            Chip,
            <Space as Memory>::Tensor<bf16, Chip, m![Vocabulary, Hidden]>,
        >,
    >,
    Layer<Layered<DEPTH, Space>>,
    Norm<Space>,
    qwen3::LmHead<Size<"8B">, Space>,
>;
pub type Layer<Space = Hbm> = decoder::Qwen2Layer<
    Qkv<Space>,
    Rotary<Head, Head, bf16>,
    Scatter,
    Gather,
    full::Attention<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>,
    Output<QWidth, Hidden, Space>,
    Mlp<Hidden, Intermediate, Space>,
    Norm<Space>,
    Add,
>;
pub type Body<Space = Hbm> = Tree<Space>::Body;
pub type Qkv<Space = Hbm> = Projection<
    QkvProjection<Hidden, QWidth, Space>,
    QkvProjection<Hidden, KvWidth, Space>,
    QkvProjection<Hidden, KvWidth, Space>,
>;
pub type Norm<Space = Hbm> = RmsNorm<
    Hidden,
    EPSILON,
    Chip,
    Weight<m![Hidden], Chip, <Space as Memory>::Tensor<bf16, Chip, m![Hidden]>>,
>;

impl Layer<Layered<DEPTH, Hbm>> {
    pub fn layer(&self, index: usize) -> Layer<Hbm> {
        slice_layer(self, index)
    }
}

impl Layer<Layered<DEPTH, &Hbm>> {
    pub fn layer(&self, index: usize) -> Layer<Hbm> {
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
    type Norm<W: AxisName, Space: Memory> = <Original as Geometry>::Norm<W, Space>;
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
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Calibration;

fn slice_weights<I: AxisName, O: AxisName, W: M + 'static, B: M + 'static, Space: StackedMemory>(
    from: &tiled::Weights<I, O, W, B, Layered<DEPTH, Space>>,
    index: usize,
) -> tiled::Weights<I, O, W, B, Hbm> {
    BlockScaled::new(
        Space::slice(&from.weight, index),
        Space::slice(&from.weight_scale, index),
        tiled::Scales {
            output: Space::slice(&from.contract.output, index),
        },
    )
}

fn slice_layer<Space: StackedMemory>(
    stack: &Layer<Layered<DEPTH, Space>>,
    index: usize,
) -> Layer<Hbm> {
    let slice_norm = |norm: &Norm<Layered<DEPTH, Space>>| {
        RmsNorm::new(Weight::new(Space::slice(&norm.weight.tensor, index)))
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
