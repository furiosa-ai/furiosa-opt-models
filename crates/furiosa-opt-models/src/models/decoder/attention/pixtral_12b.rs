//! Pixtral-12B FP8 (`W8A8`) dense decoder instantiated from the generic FP8 decoder template.

use super::{Geometry, Head, KvHeads};
use crate::schedule::generated::{pixtral_12b_fp8_layer, pixtral_12b_fp8_step40l};
use crate::{ops::attention::geometry, ops::swiglu, schedule::decoder::fp8_block as fp8};
use furiosa_opt_std::prelude::*;

axes![Vocabulary = 131072];
pub struct Size<const N: &'static str>;

impl Geometry for Size<"Pixtral-12B"> {
    const SIZE: &'static str = "Pixtral-12B";
    const FAMILY: &'static str = "pixtral";
    type Queries = geometry::QueryWidth<4096>;
    type Hidden = geometry::Hidden<5120>;
    type Intermediate = swiglu::Intermediate<14336>;
    type Vocabulary = Vocabulary;
    type KvHeads = KvHeads;
    type Groups = geometry::QueryGroups<4>;
    type Head = Head;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: fp8::Memory> = fp8::Fp8Norm<W, { Self::EPSILON }, X>;
    const LAYERS: usize = 40;
    const EPSILON: usize = 1e-5_f32.to_bits() as usize;
    const TIED_EMBEDDINGS: bool = false;
}

pub type Block = fp8::Fp8DecoderLayer<Size<"Pixtral-12B">, 64>;
pub type Step = fp8::Fp8DecoderStep<Size<"Pixtral-12B">, 64>;

impl fp8::Fp8Scheduled<64> for Size<"Pixtral-12B"> {
    fn run_layer(
        d: &mut Device,
        l: &Block,
        x: fp8::LayerIn<'_, Self, 64>,
    ) -> fp8::LayerOut<Self, 64> {
        pixtral_12b_fp8_layer::step(d, l, &mut (), x.0, x.1, x.2, x.3, x.4, x.5)
    }

    fn run_step(d: &mut Device, s: &Step, x: fp8::StepIn<'_, Self>) -> fp8::StepOut<Self> {
        pixtral_12b_fp8_step40l::step(d, s, &mut (), x.0, x.1, x.2, x.3, x.4)
    }
}
