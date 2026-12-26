//! NVFP4 weights, stored a weight tile of a slice at a time: codes and block scales reach DM as
//! stored, and `Main` restores a tile to BF16 before it is multiplied.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

pub use super::Layer;
pub(super) use super::head_gains;
use super::{
    DownIn, DownPart, DownTile, GatePad, HeadsIn, HeadsPad, HiddenHalf, InterHalf, InterPart,
    InterTile, KeysIn, KeysPad, KvWidth, MlpIn, OPart, OutputIn, OutputPad, slice_layer,
    stack::{ClInter, ClO, ClQ, Groups, Hidden, Intermediate, QWidth, schedule::Kind},
};
use crate::Module;
use crate::models::decoder::attention::{Head, KvHeads};
use crate::ops::linear::nvfp4::tiled;
use crate::tensor::{
    memory::{Depth, Hbm, Layered, StackedTensor},
    parallel::Chip,
};

pub type Stack<const L: usize> = Layer<Layered<L, Hbm>>;
/// A slice multiplies every query head of a key head; their rows then part.
pub type QuerySplit = m![KvHeads % 4];
pub type QueryOut = m![Groups, Head];
pub type HeadRows = m![16];
pub type QueryS = m![1 # ({ HeadsPad }), { QuerySplit }, Hidden / ({ HeadsIn })];
pub type KeyS = m![1 # ({ KeysPad }), KvHeads % 4, Hidden / ({ KeysIn })];
pub type QueryE = m![{ QueryOut }, Hidden % ({ HeadsIn })];
pub type KeyE = m![Head, Hidden % ({ KeysIn })];
pub type OutputS = m![1 # ({ OutputPad }), Hidden % HiddenHalf / OPart, QWidth / ({ OutputIn })];
pub type OutputE = m![Hidden % OPart, QWidth % ({ OutputIn })];
pub type GateS = m![1 # ({ GatePad }), Intermediate % InterHalf / InterPart, Hidden / ({ MlpIn })];
pub type GateE = m![Intermediate % InterTile, Hidden % ({ MlpIn })];
pub type DownWS = m![Hidden % HiddenHalf / DownPart, Intermediate / ({ DownIn })];
pub type DownE = m![Hidden % DownTile, Intermediate % ({ DownIn })];

type QueryB = m![{ QueryOut }, Hidden % ({ HeadsIn }) / 16];
type KeyB = m![Head, Hidden % ({ KeysIn }) / 16];
type OutputB = m![Hidden % OPart, QWidth % ({ OutputIn }) / 16];
type GateB = m![Intermediate % InterTile, Hidden % ({ MlpIn }) / 16];
type DownB = m![Hidden % DownTile, Intermediate % ({ DownIn }) / 16];
type GateTiles = m![Intermediate % InterPart / InterTile];
type DownTiles = m![Hidden % DownPart / DownTile];

/// A projection's codes and block scales in HBM: each slice's weight tiles in turn.
pub type Stored<I, O, C, S, T, E, B, X> =
    tiled::Weights<I, O, m![{ C }, { S }, { T }, { E }], m![{ C }, { S }, { T }, { B }], X>;

// The head projections' outputs by the checkpoint's own axes, in the order of their heads.
type QueryRowS = m![1 # ({ HeadsPad }), QWidth % 2048 / 512, Hidden / ({ HeadsIn })];
type QueryRowE = m![QWidth % 512, Hidden % ({ HeadsIn })];
type QueryRowB = m![QWidth % 512, Hidden % ({ HeadsIn }) / 16];
type KeyRowS = m![1 # ({ KeysPad }), KvWidth % 512 / 128, Hidden / ({ KeysIn })];
type KeyRowE = m![KvWidth % 128, Hidden % ({ KeysIn })];
type KeyRowB = m![KvWidth % 128, Hidden % ({ KeysIn }) / 16];

pub type Query<X> =
    Stored<Hidden, QWidth, m![QWidth / 2048], QueryRowS, m![1], QueryRowE, QueryRowB, X>;
pub type Key<X> = Stored<Hidden, KvWidth, m![KvWidth / 512], KeyRowS, m![1], KeyRowE, KeyRowB, X>;
pub type Output<X> = Stored<QWidth, Hidden, ClO, OutputS, m![1], OutputE, OutputB, X>;
pub type Gate<X> = Stored<Hidden, Intermediate, ClInter, GateS, GateTiles, GateE, GateB, X>;
pub type Down<X> = Stored<Intermediate, Hidden, ClO, DownWS, DownTiles, DownE, DownB, X>;

/// A weight tile whose transfer is queued.
pub struct Staged<C: M, S: M, E: M, B: M> {
    codes: DmTensor<f4e2m1, Chip, C, S, E>,
    scales: DmTensor<f8e4m3, Chip, C, S, B>,
}

type Heads = (
    Staged<ClQ, QueryS, QueryE, QueryB>,
    Staged<ClQ, KeyS, KeyE, KeyB>,
    Staged<ClQ, KeyS, KeyE, KeyB>,
);
type GateUp = (
    Staged<ClInter, GateS, GateE, GateB>,
    Staged<ClInter, GateS, GateE, GateB>,
);

#[inline]
pub fn layer<const L: usize>(stack: &Stack<L>, index: usize) -> Layer<Hbm> {
    slice_layer(stack, index)
}

axes![Kinds = 8, Entry = 256];

/// Every projection's tensor scale of every layer in every slice: a launch lands them once, as
/// a transfer into every slice takes as long for one scale as for a layer's weight tile.
pub type Constants = DmTensor<f32, Chip, m![2], m![256], m![Entry, 1 # 8]>;

#[inline]
pub fn constants<const L: usize>(device: &mut Device, stack: &Stack<L>) -> Constants {
    const { assert!(Kinds::SIZE * L == Entry::SIZE) };
    type Held<const L: usize> =
        DmTensor<f32, Chip, m![2], m![256], m![Kinds, { Symbol<Depth<L>> }, 1 # 8]>;
    let mut held: Held<L> = DmTensor::new();
    let heads = &stack.self_attn.qkv.projection;
    let mut land = |kind: Kind, factors: &StackedTensor<f32, Chip, m![1 # 8], L>| {
        let place = held.view_mut().tile::<m![Kinds], 1, m![
            Kinds = 1 #{!} Kinds,
            { Symbol<Depth<L>> },
            1 # 8
        ]>(kind as usize);
        factors.layers().view().to_dm_view(&mut device.tdma, place);
    };
    land(Kind::Query, &heads.query.0.contract.output);
    land(Kind::Key, &heads.key.0.contract.output);
    land(Kind::Value, &heads.value.0.contract.output);
    land(Kind::Output, &stack.self_attn.output.0.contract.output);
    land(Kind::Gate, &stack.mlp.gate_proj.contract.output);
    land(Kind::Up, &stack.mlp.up_proj.contract.output);
    land(Kind::Down, &stack.mlp.down_proj.contract.output);
    // SAFETY: a kind's layers in turn are its entries.
    unsafe { held.reshape() }
}

/// Queues weight tile `tile` of `weights`, whose slices `S` names as the contraction does.
#[inline]
fn stage<I, O, HC, HS, HE, HB, C, S, T, E, B>(
    device: &mut Device,
    weights: &Stored<I, O, HC, HS, T, HE, HB, Hbm>,
    tile: usize,
) -> Staged<C, S, E, B>
where
    I: AxisName,
    O: AxisName,
    HC: M + 'static,
    HS: M + 'static,
    HE: M + 'static,
    HB: M + 'static,
    C: M,
    S: M,
    T: M + Count + 'static,
    E: M,
    B: M,
{
    // SAFETY: the contraction's names of a slice's weights follow the stored order.
    let (codes, scales) = unsafe {
        let (codes, scales) = (weights.weight.view(), weights.weight_scale.tensor.view());
        (
            codes.reshape::<Chip, m![{ C }, { S }, { T }, { E }]>(),
            scales.reshape::<Chip, m![{ C }, { S }, { T }, { B }]>(),
        )
    };
    Staged {
        codes: codes
            .tile::<T, 1, m![{ C }, { S }, { T } = 1 # ({ T }), { E }]>(tile)
            .to_dm(&mut device.tdma),
        scales: scales
            .tile::<T, 1, m![{ C }, { S }, { T } = 1 # ({ T }), { B }]>(tile)
            .to_dm(&mut device.tdma),
    }
}

/// The tensor scale `entry` in every slice of a projection.
#[inline]
fn factor<C: M, S: M>(
    constants: &Constants,
    entry: usize,
) -> DmTensorView<'_, f32, Chip, C, S, m![Entry = 1 # Entry, 1 # 8]> {
    // SAFETY: every slice holds every scale.
    let factors = unsafe { constants.view().reshape::<Chip, C, S, m![Entry, 1 # 8]>() };
    factors.tile::<m![Entry], 1, m![Entry = 1 # Entry, 1 # 8]>(entry)
}

/// More rows than one group: a weight tile restores to BF16 once for all of them.
pub mod many {
    use core::marker::PhantomData;

    use furiosa_opt_std::prelude::*;

    use super::*;
    use crate::ops::{
        linear::{contract::Contract, restore::Restore},
        method::{Direct, Main},
    };

    type Weight<C, S, E> = DmTensor<bf16, Chip, C, S, E>;
    pub type Query = Weight<ClQ, QueryS, QueryE>;
    pub type Key = Weight<ClQ, KeyS, KeyE>;
    pub type Output = Weight<ClO, OutputS, OutputE>;
    pub type Gate = Weight<ClInter, GateS, GateE>;
    pub type Down = Weight<ClO, DownWS, DownE>;

    /// The BF16 values of a weight tile, each `code * block scale * tensor scale` rounded once.
    #[inline]
    pub fn ready<C: M, S: M, E: M + 'static, B: M>(
        device: &mut Device,
        constants: &Constants,
        entry: usize,
        weight: Staged<C, S, E, B>,
    ) -> Weight<C, S, E> {
        let factor: VrfTensor<f32, Chip, C, S, m![1 # 8]> = device
            .sub
            .begin(factor::<C, S>(constants, entry))
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        Restore::<Weight<C, S, E>>::new().forward(
            device,
            ((weight.codes.view(), weight.scales.view()), &factor),
        )
    }

    /// Rows by a restored weight.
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
            (rows, weight, _, _): (&'a Rows, &'a W, &'a Constants, usize),
        ) -> Dst {
            Contract::<Dst, Direct<Main>>::new().forward(device, (rows, weight))
        }
    }
}

/// One group of rows: its partials take the block scales, which costs less than restoring.
pub mod few {
    use core::marker::PhantomData;

    use furiosa_opt_std::prelude::*;

    use super::*;
    use crate::ops::linear::contract::blocks::ContractBlocks;

    pub type Query = Staged<ClQ, QueryS, QueryE, QueryB>;
    pub type Key = Staged<ClQ, KeyS, KeyE, KeyB>;
    pub type Output = Staged<ClO, OutputS, OutputE, OutputB>;
    pub type Gate = Staged<ClInter, GateS, GateE, GateB>;
    pub type Down = Staged<ClO, DownWS, DownE, DownB>;

    #[inline]
    pub fn ready<C: M, S: M, E: M, B: M>(
        _: &mut Device,
        _: &Constants,
        _: usize,
        weight: Staged<C, S, E, B>,
    ) -> Staged<C, S, E, B> {
        weight
    }

    /// Rows by codes and their scales.
    pub struct Multiply<Dst>(PhantomData<fn() -> Dst>);

    impl<Dst> Multiply<Dst> {
        pub const fn new() -> Self {
            Self(PhantomData)
        }
    }

    impl<'a, Dst, Rows, C: M, S: M, E: M, B: M>
        Module<(&'a Rows, &'a Staged<C, S, E, B>, &'a Constants, usize)> for Multiply<Dst>
    where
        ContractBlocks<Dst>: for<'w> Module<
                (
                    &'w Rows,
                    (
                        DmTensorView<'w, f4e2m1, Chip, C, S, E>,
                        DmTensorView<'w, f8e4m3, Chip, C, S, B>,
                        &'w DmTensor<f32, Chip, C, S, m![1 # 8]>,
                    ),
                ),
                Output = Dst,
            >,
    {
        type Output = Dst;

        #[inline]
        fn forward(
            &self,
            device: &mut Device,
            (rows, weight, constants, entry): (
                &'a Rows,
                &'a Staged<C, S, E, B>,
                &'a Constants,
                usize,
            ),
        ) -> Dst {
            let factor: DmTensor<f32, Chip, C, S, m![1 # 8]> = device
                .sub
                .begin(factor::<C, S>(constants, entry))
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let weight = (weight.codes.view(), weight.scales.view(), &factor);
            ContractBlocks::<Dst>::new().forward(device, (rows, weight))
        }
    }
}

/// What only the key and the value projection read: nothing, their share of the features is the
/// query's.
pub type Apart<T> = PhantomData<T>;

#[inline]
pub fn apart<T>(_: &mut Device, _: impl FnOnce(&mut Device) -> T) -> Apart<T> {
    PhantomData
}

#[inline]
pub fn apart_from<T, U>(
    _: &mut Device,
    _: &Apart<T>,
    _: impl FnOnce(&mut Device, &T) -> U,
) -> Apart<U> {
    PhantomData
}

/// The register the key and the value projection read.
#[inline]
pub fn key_register<'a, T>(query: &'a T, _: &'a Apart<T>) -> &'a T {
    query
}

/// Parts the query heads a slice projected, each group's to its own slices.
#[inline]
pub fn split_heads<S: M, E: M, T: M, F: M>(
    device: &mut Device,
    heads: DmTensor<bf16, Chip, ClQ, S, E>,
) -> DmTensor<bf16, Chip, ClQ, T, F> {
    heads.to_dm(&mut device.tdma)
}

#[inline]
pub fn stage_heads(device: &mut Device, layer: &Layer<Hbm>) -> Heads {
    let heads = &layer.self_attn.qkv.projection;
    (
        stage(device, &heads.query.0, 0),
        stage(device, &heads.key.0, 0),
        stage(device, &heads.value.0, 0),
    )
}

#[inline]
pub fn stage_output(
    device: &mut Device,
    layer: &Layer<Hbm>,
) -> Staged<ClO, OutputS, OutputE, OutputB> {
    stage(device, &layer.self_attn.output.0, 0)
}

/// The output projection's weights, which the attention before it loads into their place once its
/// last history read is in flight: the scores that follow need no transfer.
pub struct Guest<'l>(pub &'l Layer<Hbm>);

impl Guest<'_> {
    /// Where the weights go.
    #[inline]
    pub fn place() -> Staged<ClO, OutputS, OutputE, OutputB> {
        Staged {
            codes: DmTensor::new(),
            scales: DmTensor::new(),
        }
    }
}

impl Module<&mut Staged<ClO, OutputS, OutputE, OutputB>> for Guest<'_> {
    type Output = ();

    #[inline]
    fn forward(&self, device: &mut Device, place: &mut Staged<ClO, OutputS, OutputE, OutputB>) {
        let weights = &self.0.self_attn.output.0;
        let codes = weights.weight.view();
        codes.to_dm_view(&mut device.tdma, place.codes.view_mut());
        let scales = weights.weight_scale.tensor.view();
        scales.to_dm_view(&mut device.tdma, place.scales.view_mut());
    }
}

/// Output tile `tile` of the gate and of the up projection.
#[inline]
pub fn stage_gate_up(device: &mut Device, layer: &Layer<Hbm>, tile: usize) -> GateUp {
    (
        stage(device, &layer.mlp.gate_proj, tile),
        stage(device, &layer.mlp.up_proj, tile),
    )
}

/// Output tile `tile` of the down projection.
#[inline]
pub fn stage_down(
    device: &mut Device,
    layer: &Layer<Hbm>,
    tile: usize,
) -> Staged<ClO, DownWS, DownE, DownB> {
    stage(device, &layer.mlp.down_proj, tile)
}
