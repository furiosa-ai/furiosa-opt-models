//! Llama's and Mistral 7B's schedules: how each number format's projections divide over a cluster's
//! 256 slices, and the launch of the two quantized formats.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{CONFIG, DEPTH, EPSILON, ForCausalLM, Intermediate, LlamaForCausalLM};
use crate::functional::normalization::RmsNorm;
use crate::models::decoder::mistral::paged::CONFIG as MISTRAL;
use crate::models::decoder::schedule::channel_fp8::{self, ClQ, HeadGainDm, Projections};
use crate::models::decoder::schedule::dense::affine::Config;
use crate::models::decoder::schedule::dense::{layer, restored};
use crate::models::decoder::schedule::serve::{self, Of};
use crate::models::decoder::{self, Head};
use crate::primitives::{Command, Contramap, Transport};
use crate::tensor::Chip;
use crate::tensor::memory::{Depth, Dram, Memory};
use crate::{Module, Scheduled};

axes![
    InterHalf = 7168, // a cluster's half of the feed-forward's hidden features
    Inter16th = 896,
    Inter32nd = 448,
    Inter64th = 224,
    KvWidth = 1024,
    HiddenHalf = 2048,
    OutputPart = 512,
    DownPart = 512,
    DownTile = 512,
    Wide = 64
];

/// Llama 3 8B.
mod llama3_8b {
    use super::{CONFIG, Config, Of};
    use furiosa_opt_std::prelude::*;

    axes![
        HiddenHalf = 2048,
        OPart = 128,
        DownPart = 256,
        DownTile = 64,
        InterHalf = 7168,
        InterPart = 448,
        InterTile = 112,
        Wide = 32
    ];

    impl Config for Of<{ CONFIG }> {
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
        type DownIn = m![448];
        type HeadsPad = m![1];
        type KeysPad = m![2];
        type OutputPad = m![1];
        type GatePad = m![1];
    }
}

/// Mistral 7B: Llama 3 8B's widths over its own vocabulary.
mod mistral_7b {
    use super::{Config, MISTRAL, Of};
    use furiosa_opt_std::prelude::*;

    axes![
        HiddenHalf = 2048,
        OPart = 128,
        DownPart = 256,
        DownTile = 64,
        InterHalf = 7168,
        InterPart = 448,
        InterTile = 112,
        Wide = 32
    ];

    impl Config for Of<{ MISTRAL }> {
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
        type DownIn = m![448];
        type HeadsPad = m![1];
        type KeysPad = m![2];
        type OutputPad = m![1];
        type GatePad = m![1];
    }
}

/// The layer of E4M3 weights with one scale per output channel, over activations that quantize per
/// token at run time.
pub type TokenScaled = channel_fp8::Layer<TokenSpec, EPSILON>;

/// Llama 3.1 8B's E4M3 weights with one scale per output channel, over activations that quantize per
/// token at run time.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TokenSpec;

impl channel_fp8::Spec for TokenSpec {
    type Size = Of<CONFIG>;
    type InterHalf = InterHalf;
    type Inter16th = Inter16th;
    type Inter32nd = Inter32nd;
    type Inter64th = Inter64th;
    /// Down-projection inputs of the `R` rows a register holds: 224 features are seven flits,
    /// which pair across two outputs, so eight row groups share each flit.
    type DownRegister<R: AxisName> = m![
        R / 64,
        Intermediate % Inter64th / 32,
        R / 8 % 8,
        Intermediate % 32
    ];
    type Qkv<X: Memory> = Projections<Self, X>;
    type HeadGain<S: M> = PhantomData<S>;

    #[inline]
    fn projections<const L: usize>(
        qkv: &Self::Qkv<(Depth<L>, Dram)>,
    ) -> &Projections<Self, (Depth<L>, Dram)> {
        qkv
    }

    #[inline]
    fn head_gains<Q: M, K: M, const L: usize>(
        _: &mut Device,
        _: &Self::Qkv<(Depth<L>, Dram)>,
        _: usize,
    ) -> (Self::HeadGain<Q>, Self::HeadGain<K>)
    where
        Contramap<HeadGainDm<Q>, { Transport::Tdma }>:
            for<'a> Command<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<Q>>,
        Contramap<HeadGainDm<K>, { Transport::Tdma }>:
            for<'a> Command<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<K>>,
    {
        (PhantomData, PhantomData)
    }

    #[inline]
    fn normalize_aside<S: M, Rows: M + 'static, const E: usize>(
        _: &mut Device,
        rows: DmTensor<bf16, Chip, ClQ, S, m![{ Rows }, Head]>,
        _: &Self::HeadGain<S>,
    ) -> DmTensor<bf16, Chip, ClQ, S, m![{ Rows }, Head]> {
        rows
    }

    #[inline]
    fn normalize_head<T, S: M, const E: usize>(_: &mut Device, rows: T, _: &Self::HeadGain<S>) -> T
    where
        RmsNorm<Head, E, Chip, ()>: for<'a> Module<(&'a T, &'a HeadGainDm<S>), Output = T>,
    {
        rows
    }
}

/// The checkpoint's codes and channel scales run unchanged.
impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut decoder::Input<'a, CONFIG>,
        decoder::State<'s, CONFIG, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Scheduled<LlamaForCausalLM<CONFIG, TokenScaled, DEPTH>>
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
            channel_fp8::Stack<TokenSpec, DEPTH, EPSILON>,
            DEPTH,
            EPSILON,
        >(
            device,
            (&model.body, &model.rotary_emb),
            (input, body),
            |device, stack, hidden, launch| {
                channel_fp8::layer::forward::<TokenSpec, DEPTH, EPSILON>(
                    device, stack, hidden, launch,
                )
            },
        );
        lm_head.read(device, &rows, selected, tokens);
    }
}

/// The layer of E2M1 weights with one E4M3 scale per 16 inputs, packed as their tiled kernels read
/// them, over BF16 activations.
pub type Tiled = restored::Layer<TiledSpec, EPSILON>;

/// Llama 3.1 8B's E2M1 weights with one E4M3 scale per 16 inputs, over BF16 activations and cache.
///
/// A slice multiplies few inputs for many outputs, so that a row lands in few slices and fills
/// little of their registers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TiledSpec;

impl restored::Config<EPSILON> for TiledSpec {
    type Size = Of<CONFIG>;
    type KvWidth = KvWidth;
    type HiddenHalf = HiddenHalf;
    type OPart = OutputPart;
    type DownPart = DownPart;
    type DownTile = DownTile;
    type InterHalf = InterHalf;
    type InterPart = Inter16th;
    type InterTile = Inter32nd;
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

/// A weight restores to BF16 in DM a tile at a time, then the BF16 schedule multiplies it.
impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut decoder::Input<'a, CONFIG>,
        decoder::State<'s, CONFIG, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Scheduled<ForCausalLM>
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
        let decoder::ForCausalLM { model, lm_head } = &self.0.model;
        let (rows, selected) = serve::run_body::<
            Of<CONFIG>,
            restored::Stack<TiledSpec, DEPTH, EPSILON>,
            DEPTH,
            EPSILON,
        >(
            device,
            (&model.body, &model.rotary_emb),
            (input, body),
            |device, stack, hidden, launch| {
                layer::forward::<restored::Restored<TiledSpec, EPSILON>, DEPTH, EPSILON>(
                    device, stack, hidden, launch,
                )
            },
        );
        lm_head.read(device, &rows, selected, tokens);
    }
}
