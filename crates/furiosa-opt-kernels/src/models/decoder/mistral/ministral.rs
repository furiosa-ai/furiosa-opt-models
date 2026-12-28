//! Ministral 3's language model in BF16, over the catalog's decoder loop.

use super::{Hidden, NORM_EPSILON, QueryWidth, Vocabulary};
use crate::models::decoder::catalog::Geometry;
use crate::models::decoder::qwen3::{self, Front};
use crate::models::decoder::{self, Decode, Head, KvHeads, Windows, form};
use crate::ops::functional::activation::swiglu;
use crate::ops::functional::attention::geometry::QueryGroups;
use crate::ops::functional::normalization::RmsNorm;
use crate::ops::functional::normalization::span::Tiled;
use crate::tensor::memory::Memory;
use crate::tensor::{Weight, axis};
use furiosa_opt_std::prelude::*;

/// The geometry a checkpoint's config is checked against.
pub type Sizes = decoder::Geometry<
    Hidden,
    swiglu::Intermediate<16384>,
    Vocabulary,
    super::Queries,
    super::Group,
>;

/// The 14B checkpoint.
pub struct Size;

pub type ForCausalLM = decoder::Model<Size, form::Affine>;

impl Geometry for Size {
    const SIZE: &'static str = "14B";
    const MODEL_TYPE: &'static str = "ministral3";
    type Queries = QueryWidth;
    type Hidden = Hidden;
    type Intermediate = swiglu::Intermediate<16384>;
    type Vocabulary = Vocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<4>;
    type Head = Head;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> =
        RmsNorm<W, NORM_EPSILON, m![1], Weight<m![W], m![1], X::Tensor<bf16, m![1], m![W]>>>;

    const LAYERS: usize = 40;
    const EPSILON: usize = NORM_EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

impl Decode for Size {
    type Rows = axis::Limit<64, 64>;
    // ponytail: 16384 positions, below which every query's temperature is one; a longer context
    // needs the queries scaled by position, apart from the keys that share their rotation.
    type Windows = Windows<32>;
    type Capacity = <qwen3::Size<"8B"> as Decode>::Capacity;
    type Reach = <qwen3::Size<"8B"> as Decode>::Reach;
    type Sequences = <qwen3::Size<"8B"> as Decode>::Sequences;
    type Slots = <qwen3::Size<"8B"> as Decode>::Slots;
}

impl Tiled for Hidden {
    type Capacity = axis::Rows<125>;
    type Last = axis::Rows<6>;
}

/// Mistral takes its query and key heads as projected.
impl Front for Size {
    type HeadNorm<Norm> = ();

    fn slice_head_norm<T, U>(_: &(), _: impl FnOnce(&T) -> U) {}
}
