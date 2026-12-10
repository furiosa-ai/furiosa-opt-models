//! Qwen3-VL, by published size: its text model is an attention decoder over a [`Size`], whose
//! [`Geometry`] is what the checkpoint's `text_config` declares.
//!
//! - A text-only prompt gives every interleaved rotation section the token's index, so the text
//!   model rotates as one rotation over the whole head.

use std::io;

use serde::Deserialize;

use crate::models::decoder::attention::{Geometry, Head, KvHeads, PaddedVocabulary};
use crate::models::{
    Family,
    config::{self, Disabled},
    decoder,
};
use crate::modules::{attention, language, multimodal, transformer};
use crate::ops::attention::geometry::{self, QueryGroups, QueryWidth};
use crate::ops::normalization::RmsNorm;
use crate::ops::swiglu;
use crate::tensor::form::Weight;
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
    const FAMILY: &'static str = "qwen3_vl";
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

/// Checkpoint configuration for a Qwen3-VL size.
#[derive(Deserialize)]
#[serde(bound = "G: Geometry")]
pub struct Hf<G: Geometry> {
    text_config: decoder::attention::Config<G, Text>,
    #[serde(default)]
    tie_word_embeddings: bool,
}

#[derive(Deserialize)]
struct Text {
    #[serde(default)]
    rope_scaling: Option<RopeScaling>,
    #[serde(default)]
    attention_bias: Disabled,
}

#[derive(Deserialize)]
struct RopeScaling {
    #[serde(default)]
    mrope_interleaved: bool,
    #[serde(default)]
    rope_type: Option<String>,
}

impl<const N: &'static str> TryFrom<Hf<Self>> for Size<N>
where
    Self: Geometry,
{
    type Error = io::Error;

    fn try_from(hf: Hf<Self>) -> io::Result<Self> {
        hf.text_config
            .check()
            .map_err(|error| config::under("text_config", error))?;
        config::compiled(
            "tie_word_embeddings",
            hf.tie_word_embeddings,
            Self::TIED_EMBEDDINGS,
        )?;
        let Text {
            rope_scaling,
            attention_bias: Disabled,
        } = hf.text_config.extra;
        if let Some(rotation) = rope_scaling {
            let interleaved = rotation.mrope_interleaved
                && rotation.rope_type.as_deref().is_none_or(|t| t == "default");
            if !interleaved {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "text_config.rope_scaling: the text model rotates its interleaved sections \
                     alone",
                ));
            }
        }
        Ok(Size)
    }
}

impl<const N: &'static str> Family for Size<N>
where
    Self: Geometry,
{
    type Hf = Hf<Self>;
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
