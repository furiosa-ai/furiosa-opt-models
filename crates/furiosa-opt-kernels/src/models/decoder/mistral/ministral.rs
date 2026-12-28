//! Ministral 3's language model in BF16, over the decoder family's loop.

use super::{Hidden, NORM_EPSILON, QueryWidth, Vocabulary};
use crate::models::decoder::qwen3::{self, Front};
use crate::models::decoder::{self, Decode, Geometry, Head, KvHeads, Shape, Windows, form};
use crate::ops::functional::activation::swiglu;
use crate::ops::functional::attention::geometry::QueryGroups;
use crate::ops::functional::normalization::RmsNorm;
use crate::ops::functional::normalization::span::Tiled;
use crate::tensor::memory::Memory;
use crate::tensor::{Weight, axis};
use furiosa_opt_std::prelude::*;

// The rotary tiles of a launch's 1024 rows, for its keys and then for its queries.
axes![Slots = 16];

/// A published Ministral 3 checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

pub type ForCausalLM = decoder::Model<Size<"14B">, form::Affine>;

/// The shape a checkpoint's config is checked against.
impl Shape for Size<"14B"> {
    type Hidden = Hidden;
    type Intermediate = <Self as Geometry>::Intermediate;
    type Vocabulary = Vocabulary;
    type Compiled = Vocabulary;
    type Queries = super::Queries;
    type First = super::Group;
    type Second = super::Group;
}

impl Geometry for Size<"14B"> {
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

impl Decode for Size<"14B"> {
    type Rows = axis::Limit<16, 64>;
    // ponytail: half the declared 262144 positions, the longest context another size of this
    // attention compiles; more windows take more tiles a row.
    type Windows = Windows<256>;
    type Capacity = <qwen3::Size<"8B"> as Decode>::Capacity;
    type Reach = <qwen3::Size<"8B"> as Decode>::Reach;
    type Sequences = <qwen3::Size<"8B"> as Decode>::Sequences;
    type Slots = Slots;
    const TEMPERED: bool = true;
}

impl Tiled for Hidden {
    type Capacity = axis::Rows<125>;
    type Last = axis::Rows<6>;
}

/// Mistral takes its query and key heads as projected.
impl<const N: &'static str> Front for Size<N> {
    type HeadNorm<Norm> = ();

    fn slice_head_norm<T, U>(_: &(), _: impl FnOnce(&T) -> U) {}
}
