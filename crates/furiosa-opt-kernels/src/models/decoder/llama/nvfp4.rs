//! Llama 3.1 8B with NVFP4 weights, BF16 activations and BF16 KV cache.
//!
//! - A weight restores to BF16 in DM a tile at a time, then the shared BF16 schedule multiplies it.
//! - A slice multiplies few inputs for many outputs, so that a row lands in few slices and fills
//!   little of their registers.

use furiosa_opt_std::prelude::*;

use crate::models::decoder::{self, Geometry, dense::restored, form, qwen3};
use crate::tensor::{
    memory::{Hbm, Memory},
    quant::nvfp4::W4A16,
};
use crate::{Module, Optimized};

/// A published Llama 3.1 checkpoint size of this form, by its hub spelling.
pub type Size<const N: &'static str> = super::Size31<"NVFP4", N>;
pub type Hidden = <Size<"8B"> as Geometry>::Hidden;
pub type Intermediate = <Size<"8B"> as Geometry>::Intermediate;
pub type Vocabulary = <Size<"8B"> as Geometry>::Vocabulary;
pub type Groups = <Size<"8B"> as Geometry>::Groups;
pub type QWidth = <Size<"8B"> as Geometry>::Queries;
pub const DEPTH: usize = <Size<"8B"> as Geometry>::LAYERS;
pub const EPSILON: usize = <Size<"8B"> as Geometry>::EPSILON;

axes![
    KvWidth = 1024,
    HiddenHalf = 2048,
    OPart = 512,
    DownPart = 512,
    DownTile = 512,
    InterHalf = 7168,
    InterPart = 896,
    InterTile = 448,
    Wide = 64
];

/// Restored-NVFP4 tiling configuration for Llama 3.1 8B.
pub struct Spec;

impl restored::Config<EPSILON> for Spec {
    type Size = Size<"8B">;
    type KvWidth = KvWidth;
    type HiddenHalf = HiddenHalf;
    type OPart = OPart;
    type DownPart = DownPart;
    type DownTile = DownTile;
    type InterHalf = InterHalf;
    type InterPart = InterPart;
    type InterTile = InterTile;
    type Wide = Wide;
    type RowsIn = m![128];
    type RowsPad = m![8];
    type HeadsIn = m![64];
    type OutputIn = m![64];
    type MlpIn = m![128];
    type DownIn = m![224];
    type HeadsPad = m![1];
    type OutputPad = m![1];
    type GatePad = m![1];
}

/// Source: <https://github.com/huggingface/transformers/blob/v4.55.0/src/transformers/models/llama/modeling_llama.py>.
pub type Tree<Mem = Hbm> = restored::Tree<Spec, DEPTH, EPSILON, Mem>;
pub type Layer<X = Hbm> = restored::Layer<Spec, EPSILON, X>;
pub type Body<Mem = Hbm> = restored::Body<Spec, DEPTH, EPSILON, Mem>;
pub type Qkv<X = Hbm> = restored::Qkv<Spec, EPSILON, X>;
pub type Norm<X = Hbm> = restored::Norm<Spec, EPSILON, X>;

/// The served causal model: a native weight tree and validated, unused cache calibration.
#[derive(DeviceSend)]
pub struct ForCausalLM<X: Memory = Hbm> {
    pub model: decoder::ForCausalLM<
        Size<"8B">,
        decoder::Over<Size<"8B">, Body<X>, form::Nvfp4BlockScaled<W4A16>, X>,
        qwen3::LmHead<Size<"8B">, X>,
        form::Nvfp4BlockScaled<W4A16>,
    >,
    pub calibration: Calibration,
}

/// Marker for validated, unused cache calibration. BF16 KV uses neither scale.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Calibration;

impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut decoder::Input<'a, Size<"8B">>,
        decoder::State<'s, Size<"8B">, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )>
    for Optimized<
        &decoder::ForCausalLM<
            Size<"8B">,
            decoder::Over<Size<"8B">, Body<Hbm>, form::Nvfp4BlockScaled<W4A16>, Hbm>,
            qwen3::LmHead<Size<"8B">, Hbm>,
            form::Nvfp4BlockScaled<W4A16>,
        >,
    >
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'i mut decoder::Input<'a, Size<"8B">>,
            decoder::State<'s, Size<"8B">, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        restored::forward_lm::<Spec, DEPTH, EPSILON>(device, self.0, args);
    }
}

impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut decoder::Input<'a, Size<"8B">>,
        decoder::State<'s, Size<"8B">, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for ForCausalLM
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'i mut decoder::Input<'a, Size<"8B">>,
            decoder::State<'s, Size<"8B">, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        Optimized(&self.model).forward(device, args);
    }
}

pub mod stack {
    pub mod serve {
        use super::super::{DEPTH, EPSILON, Size, Spec};
        use crate::models::decoder::{
            self, Decode, Head, KvHeads,
            dense::restored,
            serve::{HiddenHbm, Work},
        };
        use crate::ops::functional::rotary::Rotation;
        use crate::tensor::{cache::Blocks, parallel::Chip, scalar::Value};
        use furiosa_opt_std::prelude::*;

        type Stack = restored::Stack<Spec, DEPTH, EPSILON>;

        #[device(chip = 1)]
        #[allow(clippy::too_many_arguments)]
        pub fn layers(
            device: &mut Device,
            stack: &Stack,
            rows: &Value,
            input: &HiddenHbm<Size<"8B">>,
            rotation: &Rotation<Head, Chip, decoder::Capacity<Size<"8B">>>,
            blocks: &mut Blocks<KvHeads, Head>,
            slots: &HbmTensor<i32, Chip, m![{ Symbol<<Size<"8B"> as Decode>::Reach> }]>,
            work: &Work<Size<"8B">>,
        ) -> HiddenHbm<Size<"8B">> {
            restored::run_layers::<Spec, DEPTH, EPSILON>(
                device, stack, rows, input, rotation, blocks, slots, work,
            )
        }
    }
}
