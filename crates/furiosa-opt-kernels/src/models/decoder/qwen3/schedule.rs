//! Qwen3's schedules: how each number format's projections divide over a cluster's 256 slices, and the
//! launch of the FP8 format.

use super::{
    EPSILON, QWEN3_0_6B, QWEN3_1_7B, QWEN3_4B, QWEN3_8B, QWEN3_8B as CONFIG, Qwen3ForCausalLM,
};
use crate::functional::normalization::norm_rows;
use crate::models::decoder::schedule::channel_fp8::{self, ClQ, HeadGainDm, Projections};
use crate::models::decoder::schedule::dense::affine::Config;
use crate::models::decoder::schedule::serve::{self, Norm, Of};
use crate::models::decoder::{self, Head};
use crate::modules::attention::NormalizedQkv;
use crate::modules::normalization::RmsNorm;
use crate::primitives::{Command, Contramap, Transport, contramap};
use crate::tensor::Chip;
use crate::tensor::memory::{Depth, Dram, Memory};
use crate::{Module, Scheduled};
use furiosa_opt_std::prelude::*;

axes![
    InterHalf = 6144, // a cluster's half of the feed-forward's hidden features
    Inter16th = 768,
    Inter32nd = 384,
    Inter64th = 192
];

type Intermediate = decoder::Intermediate<CONFIG>;

const DEPTH: usize = CONFIG.layers;

/// Qwen3-0.6B.
mod b0_6 {
    use super::{Config, Of, QWEN3_0_6B};
    use furiosa_opt_std::prelude::*;

    axes![
        HiddenHalf = 512,
        OPart = 32,
        DownPart = 64,
        DownTile = 64,
        InterHalf = 1536,
        InterPart = 192,
        InterTile = 192,
        Wide = 32
    ];

    impl Config for Of<{ QWEN3_0_6B }> {
        type HiddenHalf = HiddenHalf;
        type OPart = OPart;
        type DownPart = DownPart;
        type DownTile = DownTile;
        type InterHalf = InterHalf;
        type InterPart = InterPart;
        type InterTile = InterTile;
        type Wide = Wide;
        type RowsIn = m![128];
        type RowsPad = m![32];
        type HeadsIn = m![128];
        type KeysIn = m![128];
        type OutputIn = m![256];
        type MlpIn = m![128];
        type DownIn = m![96];
        type HeadsPad = m![4];
        type KeysPad = m![8];
        type OutputPad = m![2];
        type GatePad = m![4];
    }
}

/// Qwen3-1.7B.
mod b1_7 {
    use super::{Config, Of, QWEN3_1_7B};
    use furiosa_opt_std::prelude::*;

    axes![
        HiddenHalf = 1024,
        OPart = 64,
        DownPart = 128,
        DownTile = 128,
        InterHalf = 3072,
        InterPart = 192,
        InterTile = 192,
        Wide = 32
    ];

    impl Config for Of<{ QWEN3_1_7B }> {
        type HiddenHalf = HiddenHalf;
        type OPart = OPart;
        type DownPart = DownPart;
        type DownTile = DownTile;
        type InterHalf = InterHalf;
        type InterPart = InterPart;
        type InterTile = InterTile;
        type Wide = Wide;
        type RowsIn = m![128];
        type RowsPad = m![16];
        type HeadsIn = m![256];
        type KeysIn = m![128];
        type OutputIn = m![256];
        type MlpIn = m![256];
        type DownIn = m![192];
        type HeadsPad = m![4];
        type KeysPad = m![4];
        type OutputPad = m![2];
        type GatePad = m![2];
    }
}

/// Qwen3-4B.
mod b4 {
    use super::{Config, Of, QWEN3_4B};
    use furiosa_opt_std::prelude::*;

    axes![
        HiddenHalf = 1280,
        OPart = 80,
        DownPart = 80,
        DownTile = 40,
        InterHalf = 4864,
        InterPart = 152,
        InterTile = 152,
        Wide = 16
    ];

    impl Config for Of<{ QWEN3_4B }> {
        type HiddenHalf = HiddenHalf;
        type OPart = OPart;
        type DownPart = DownPart;
        type DownTile = DownTile;
        type InterHalf = InterHalf;
        type InterPart = InterPart;
        type InterTile = InterTile;
        type Wide = Wide;
        type RowsIn = m![160];
        type RowsPad = m![16];
        type HeadsIn = m![320];
        type KeysIn = m![160];
        type OutputIn = m![256];
        type MlpIn = m![320];
        type DownIn = m![608];
        type HeadsPad = m![2];
        type KeysPad = m![4];
        type OutputPad = m![1];
        type GatePad = m![1];
    }
}

/// Qwen3-8B.
mod b8 {
    use super::{Config, Of, QWEN3_8B};
    use furiosa_opt_std::prelude::*;

    axes![
        HiddenHalf = 2048,
        OPart = 128,
        DownPart = 256,
        DownTile = 64,
        InterHalf = 6144,
        InterPart = 384,
        InterTile = 128,
        Wide = 32
    ];

    impl Config for Of<{ QWEN3_8B }> {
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
        type HeadsIn = m![256];
        type KeysIn = m![128];
        type OutputIn = m![256];
        type MlpIn = m![256];
        type DownIn = m![384];
        type HeadsPad = m![1];
        type KeysPad = m![2];
        type OutputPad = m![1];
        type GatePad = m![1];
    }
}

/// The layer of a block-scaled E4M3 checkpoint, whose block scales a load folds into one an output
/// row.
pub type RowScaled = channel_fp8::Layer<RowSpec, EPSILON>;

/// Qwen3-8B's E4M3 weights with one scale per output row, over activations that quantize per token at
/// run time.
///
/// APPROX: the published checkpoint scales its codes by blocks of 128 x 128 and activations by blocks
/// of 128. A load folds each output row's blocks into the row's largest scale, and a launch scales a
/// token's activation once.
#[derive(Clone, Copy, Debug)]
pub struct RowSpec;

impl channel_fp8::Spec for RowSpec {
    type Size = Of<CONFIG>;
    type InterHalf = InterHalf;
    type Inter16th = Inter16th;
    type Inter32nd = Inter32nd;
    type Inter64th = Inter64th;
    type DownRegister<R: AxisName> = m![R / 8, Intermediate % Inter64th];
    type Qkv<X: Memory> =
        NormalizedQkv<Projections<Self, X>, Norm<Head, EPSILON, X>, Norm<Head, EPSILON, X>>;
    type HeadGain<S: M> = HeadGainDm<S>;

    #[inline]
    fn projections<const L: usize>(
        qkv: &Self::Qkv<(Depth<L>, Dram)>,
    ) -> &Projections<Self, (Depth<L>, Dram)> {
        &qkv.projection
    }

    #[inline]
    fn head_gains<Q: M, K: M, const L: usize>(
        device: &mut Device,
        qkv: &Self::Qkv<(Depth<L>, Dram)>,
        layer: usize,
    ) -> (Self::HeadGain<Q>, Self::HeadGain<K>)
    where
        Contramap<HeadGainDm<Q>, { Transport::Tdma }>:
            for<'a> Command<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<Q>>,
        Contramap<HeadGainDm<K>, { Transport::Tdma }>:
            for<'a> Command<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<K>>,
    {
        let query = Depth::layer(&qkv.query_norm.weight.tensor, layer);
        let query = contramap::<HeadGainDm<Q>, { Transport::Tdma }, (), _>(device, &query);
        let key = Depth::layer(&qkv.key_norm.weight.tensor, layer);
        let key = contramap::<HeadGainDm<K>, { Transport::Tdma }, (), _>(device, &key);
        (query, key)
    }

    #[inline]
    fn normalize_aside<S: M, Rows: M + 'static, const E: usize>(
        device: &mut Device,
        rows: DmTensor<bf16, Chip, ClQ, S, m![{ Rows }, Head]>,
        gain: &Self::HeadGain<S>,
    ) -> DmTensor<bf16, Chip, ClQ, S, m![{ Rows }, Head]> {
        norm_rows::<{ Tu::Sub }, E, _, _, _, _, _>(device, &rows, gain)
    }

    #[inline]
    fn normalize_head<T, S: M, const E: usize>(
        device: &mut Device,
        rows: T,
        gain: &Self::HeadGain<S>,
    ) -> T
    where
        RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>,
    {
        RmsNorm::<Head, E, Chip, ()>::new(()).forward(device, (&rows, gain))
    }
}

/// The codes run as the load folded them.
impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut decoder::Input<'a, CONFIG>,
        decoder::State<'s, CONFIG, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Scheduled<Qwen3ForCausalLM<CONFIG, RowScaled, DEPTH, false>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (body, tokens)): (
            &'i mut decoder::Input<'a, CONFIG>,
            decoder::State<'s, CONFIG, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        let decoder::ForCausalLM { model, lm_head } = &self.0;
        let (rows, selected) = serve::run_body::<
            Of<CONFIG>,
            channel_fp8::Stack<RowSpec, DEPTH, EPSILON>,
            DEPTH,
            EPSILON,
        >(
            device,
            (&model.body, &model.rotary_emb),
            (input, body),
            |device, stack, hidden, launch| {
                channel_fp8::layer::forward::<RowSpec, DEPTH, EPSILON>(
                    device, stack, hidden, launch,
                )
            },
        );
        lm_head.read(device, &rows, selected, tokens);
    }
}
