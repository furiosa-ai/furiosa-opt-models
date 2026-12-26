//! BF16 weights as the catalog stores them, an output row at a time: how each reaches the slices
//! that multiply it.

use furiosa_opt_std::prelude::*;

use super::{
    DownIn, DownPart, DownTile, ForCausalLM, GatePad, HeadGain, HeadsIn, HeadsPad, HiddenHalf,
    InterHalf, InterPart, InterTile, KeysIn, KeysPad, MlpIn, OPart, OutputIn, OutputPad, Size,
    gain,
    stack::{ClInter, ClO, ClQ, DEPTH, EPSILON, Groups, Hidden, Intermediate, QWidth},
};
use crate::Module;
use crate::models::decoder::{
    attention::{Head, KvHeads, qwen3},
    form::Affine,
    launch,
};
use crate::tensor::{
    memory::{Hbm, Layered},
    parallel::Chip,
};

axes![Term = 2];

pub type Stack<const L: usize> = qwen3::Layer<Size, Affine, bf16, Layered<L, Hbm>>;
pub type Layer = qwen3::Layer<Size, Affine, bf16, Hbm>;
/// A weight whose transfer is queued; BF16 is multiplied as it lands.
pub type Staged<C, S, E> = DmTensor<bf16, Chip, C, S, E>;

pub type QuerySplit = m![KvHeads % 4, Groups];
pub type QueryOut = m![Head];
pub type HeadRows = m![Hidden / ({ HeadsIn })];
pub type QueryS = m![1 # ({ HeadsPad }), KvHeads % 4, Groups, Hidden / ({ HeadsIn })];
pub type KeyS = m![1 # ({ KeysPad }), KvHeads % 4, Hidden / ({ KeysIn })];
pub type QueryE = m![Head, Hidden % ({ HeadsIn })];
pub type KeyE = m![Head, Hidden % ({ KeysIn })];
pub type OutputS = m![1 # ({ OutputPad }), Hidden % HiddenHalf / OPart, QWidth / ({ OutputIn })];
pub type OutputE = m![Hidden % OPart, QWidth % ({ OutputIn })];
pub type GateS = m![1 # ({ GatePad }), Intermediate % InterHalf / InterPart, Hidden / ({ MlpIn })];
pub type GateE = m![Intermediate % InterTile, Hidden % ({ MlpIn })];
pub type DownWS = m![Hidden % HiddenHalf / DownPart, Intermediate / ({ DownIn })];
pub type DownE = m![Hidden % DownTile, Intermediate % ({ DownIn })];

type Heads = (
    Staged<ClQ, QueryS, QueryE>,
    Staged<ClQ, KeyS, KeyE>,
    Staged<ClQ, KeyS, KeyE>,
);
type GateUp = (Staged<ClInter, GateS, GateE>, Staged<ClInter, GateS, GateE>);

#[inline]
pub fn layer<const L: usize>(stack: &Stack<L>, index: usize) -> Layer {
    qwen3::layer::<Size, Affine, bf16, Hbm, Hidden, EPSILON, L>(stack, index)
}

/// What restoring a weight reads beside it: nothing.
pub type Constants = ();

#[inline]
pub fn constants<const L: usize>(_: &mut Device, _: &Stack<L>) -> Constants {}

/// The weights as a contraction multiplies them, whatever its rows: as they landed.
pub mod plain {
    use core::marker::PhantomData;

    use furiosa_opt_std::prelude::*;

    use super::*;
    use crate::ops::{
        linear::contract::Contract,
        method::{Direct, Main},
    };

    pub type Query = Staged<ClQ, QueryS, QueryE>;
    pub type Key = Staged<ClQ, KeyS, KeyE>;
    pub type Output = Staged<ClO, OutputS, OutputE>;
    pub type Gate = Staged<ClInter, GateS, GateE>;
    pub type Down = Staged<ClO, DownWS, DownE>;

    #[inline]
    pub fn ready<C: M, S: M, E: M>(
        _: &mut Device,
        (): &Constants,
        _: usize,
        weight: Staged<C, S, E>,
    ) -> Staged<C, S, E> {
        weight
    }

    /// Rows by a weight.
    pub struct Multiply<Dst>(PhantomData<fn() -> Dst>);

    impl<Dst> Multiply<Dst> {
        pub const fn new() -> Self {
            Self(PhantomData)
        }
    }

    impl<'a, Dst, Rows, W> Module<(&'a Rows, &'a W, &'a Constants, usize)> for Multiply<Dst>
    where
        Contract<Dst, Direct<Main>>: Module<(&'a Rows, &'a W), Output = Dst>,
    {
        type Output = Dst;

        #[inline]
        fn forward(
            &self,
            device: &mut Device,
            (rows, weight, (), _): (&'a Rows, &'a W, &'a Constants, usize),
        ) -> Dst {
            Contract::<Dst, Direct<Main>>::new().forward(device, (rows, weight))
        }
    }
}
pub use plain::{self as few, self as many};

/// What only the key and the value projection read: their share of the features is not the query's.
pub type Apart<T> = T;

#[inline]
pub fn apart<T>(device: &mut Device, make: impl FnOnce(&mut Device) -> T) -> Apart<T> {
    make(device)
}

#[inline]
pub fn apart_from<T, U>(
    device: &mut Device,
    from: &Apart<T>,
    make: impl FnOnce(&mut Device, &T) -> U,
) -> Apart<U> {
    make(device, from)
}

/// The register the key and the value projection read.
#[inline]
pub fn key_register<'a, Q, K>(_: &'a Q, key: &'a Apart<K>) -> &'a K {
    key
}

/// Each query head has its own slices already.
#[inline]
pub fn split_heads<S: M, E: M, T: M, F: M>(
    _: &mut Device,
    heads: DmTensor<bf16, Chip, ClQ, S, E>,
) -> DmTensor<bf16, Chip, ClQ, T, F> {
    // SAFETY: the projection leaves a head's rows in the slices, and the order, the stores name.
    unsafe { heads.reshape() }
}

#[inline]
pub fn stage_heads(device: &mut Device, layer: &Layer) -> Heads {
    let heads = &layer.self_attn.qkv.projection.projection;
    // SAFETY: a query head is its group of its KV head, in the same order.
    let query = unsafe {
        let query = heads.query.0.weight.view();
        query.reshape::<Chip, m![KvHeads, Groups, Head, Hidden]>()
    };
    (
        query.to_dm(&mut device.tdma),
        heads.key.0.weight.0.to_dm(&mut device.tdma),
        heads.value.0.weight.0.to_dm(&mut device.tdma),
    )
}

#[inline]
pub fn stage_output(device: &mut Device, layer: &Layer) -> Staged<ClO, OutputS, OutputE> {
    let output = &layer.self_attn.output.0.weight;
    output.to_dm(&mut device.tdma)
}

/// The output projection's weights, which the attention before it loads into their place once its
/// last history read is in flight: the scores that follow need no transfer.
pub struct Guest<'l>(pub &'l Layer);

impl Guest<'_> {
    /// Where the weights go.
    #[inline]
    pub fn place() -> Staged<ClO, OutputS, OutputE> {
        DmTensor::new()
    }
}

impl Module<&mut Staged<ClO, OutputS, OutputE>> for Guest<'_> {
    type Output = ();

    #[inline]
    fn forward(&self, device: &mut Device, place: &mut Staged<ClO, OutputS, OutputE>) {
        let output = self.0.self_attn.output.0.weight.view();
        output.to_dm_view(&mut device.tdma, place.view_mut());
    }
}

/// Output tile `tile` of the gate and of the up projection.
#[inline]
pub fn stage_gate_up(device: &mut Device, layer: &Layer, tile: usize) -> GateUp {
    let (weights, _) = layer.mlp.parts();
    let mut term = |term: usize| -> Staged<ClInter, GateS, GateE> {
        // SAFETY: the gate's output rows come first, then the up projection's.
        let weights = unsafe {
            let weights = weights.affine.weight.view();
            weights.reshape::<Chip, m![Term, Intermediate, Hidden]>()
        };
        weights
            .tile::<m![Term], 1, m![Term = 1 # Term, Intermediate, Hidden]>(term)
            .tile::<m![Intermediate % InterPart / InterTile], 1, m![
                Term = 1 # Term,
                Intermediate / InterPart,
                Intermediate % InterPart / InterTile = 1 # (InterPart / InterTile),
                Intermediate % InterTile,
                Hidden
            ]>(tile)
            .to_dm(&mut device.tdma)
    };
    (term(0), term(1))
}

/// Output tile `tile` of the down projection.
#[inline]
pub fn stage_down(device: &mut Device, layer: &Layer, tile: usize) -> Staged<ClO, DownWS, DownE> {
    let (_, down) = layer.mlp.parts();
    down.affine
        .weight
        .view()
        .tile::<m![Hidden % DownPart / DownTile], 1, m![
            Hidden / DownPart,
            Hidden % DownPart / DownTile = 1 # (DownPart / DownTile),
            Hidden % DownTile,
            Intermediate
        ]>(tile)
        .to_dm(&mut device.tdma)
}

/// The gains of `layer`'s query and key heads.
#[inline]
pub fn head_gains<Q: M, K: M>(device: &mut Device, layer: &Layer) -> (HeadGain<Q>, HeadGain<K>) {
    let heads = &layer.self_attn.qkv.projection;
    (
        gain(device, &heads.query_norm),
        gain(device, &heads.key_norm),
    )
}

/// A launch that runs adapters takes the family's loop, whose projections add their terms.
impl<'i, 'a, 's, 'b, 't, const N: usize>
    Module<(
        &'i mut launch::Input<'a, Size>,
        launch::State<
            's,
            Size,
            launch::Stack<'b, [launch::Layer<launch::Adapted<'t, Size, N>>; DEPTH]>,
        >,
    )> for ForCausalLM
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'i mut launch::Input<'a, Size>,
            launch::State<
                's,
                Size,
                launch::Stack<'b, [launch::Layer<launch::Adapted<'t, Size, N>>; DEPTH]>,
            >,
        ),
    ) {
        self.model.forward(device, args);
    }
}
