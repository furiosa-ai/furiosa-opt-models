//! Qwen3-VL, by published size: its text model is an attention decoder over a [`Size`], whose
//! [`Geometry`] is what the checkpoint's `text_config` declares.
//!
//! - A text-only prompt gives every interleaved rotation section the token's index, so the text
//!   model rotates as one rotation over the whole head.

use crate::models::decoder::catalog::{Geometry, Head, KvHeads, PaddedVocabulary};
use crate::modules::{attention, language, multimodal, transformer};
use crate::ops::functional::activation::swiglu;
use crate::ops::functional::attention::geometry::{self, QueryGroups, QueryWidth};
use crate::ops::functional::normalization::RmsNorm;
use crate::tensor::Weight;
use crate::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;

/// A published Qwen3-VL checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

/// The norm of every Qwen3-VL size's text model: `rms_norm_eps` 1e-6.
type Norm<W, X> =
    RmsNorm<W, { EPSILON }, m![1], Weight<m![W], m![1], <X as Memory>::Tensor<bf16, m![1], m![W]>>>;

const EPSILON: usize = 1e-6_f32.to_bits() as usize;

impl Geometry for Size<"32B"> {
    const SIZE: &'static str = "32B";
    const MODEL_TYPE: &'static str = "qwen3_vl";
    type Queries = QueryWidth<8192>;
    type Hidden = geometry::Hidden<5120>;
    type Intermediate = swiglu::Intermediate<25600>;
    type Vocabulary = PaddedVocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<8>;
    type Head = Head;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = Norm<W, X>;

    const LAYERS: usize = 64;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

/// Source: vLLM `vllm/model_executor/models/qwen3_vl.py`.
pub type Qwen3VLForConditionalGeneration<
    Embedding,
    VisionEncoder,
    VideoEncoder,
    ProjectMedia,
    MergeMedia,
    Inject,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Head,
    const DEEP_LAYERS: usize,
    const TEXT_TAIL: usize,
> = language::Readout<
    language::Normalized<
        multimodal::DeepFusion<
            Embedding,
            (VisionEncoder, VideoEncoder),
            ProjectMedia,
            MergeMedia,
            transformer::PreNorm<
                attention::Cached<Qkv, Position, Write, Read, Attend, Project>,
                Mlp,
                Norm,
                Add,
            >,
            Inject,
            DEEP_LAYERS,
            TEXT_TAIL,
        >,
        Norm,
    >,
    Head,
>;
