//! Rotary embedding of projected heads in the slices that projected them, eight rows a slice.

use std::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Rotation;
use crate::primitives::hardware::ve::Packets;
use crate::primitives::zip_with::{Between, Interleave, Unzip};
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};

axes![One = 1, Half = 2, Turned = 2];

/// How many `T`-row tiles `R` rows hold.
#[derive(Clone, Debug)]
pub struct Tiles<R, T>(PhantomData<(R, T)>);

impl<R: AxisName, T: AxisName> AxisName for Tiles<R, T> {
    const NAME: Ident = Ident::new("Tiles");
    const SIZE: usize = R::SIZE / T::SIZE;
}

/// Coefficients of `F` tiles: a slice holds those of the rows it projects.
pub type Turns<Chips, C, S, F, T, Head> = DmTensor<bf16, Chips, C, S, m![{ F }, T % 8, Head]>;

/// The coefficients of a launch's first tile.
pub type FirstTurns<Chips, C, S, T, Head> = Turns<Chips, C, S, Symbol<One>, T, Head>;

type Heads<Chips, C, S, T, H, Head> = DmTensor<bf16, Chips, C, S, m![T % 8, { H }, Head]>;

type Fused<Chips, C, B, P, T, Thirds, Head> =
    DmTensor<bf16, Chips, C, m![{ B }, { P }], m![T % 8, { Thirds }, Head]>;

axes![Leading = 2];

/// Loads the coefficients of the first tile.
pub fn load_first_turns<T: AxisName, C: M, S: M, Chips: M, R: AxisName, Head: AxisName>(
    device: &mut Device,
    rows: &HbmTensor<bf16, Chips, m![R, Head]>,
) -> FirstTurns<Chips, C, S, T, Head> {
    type All<R, T> = Symbol<Tiles<R, T>>;
    // SAFETY: a tile is consecutive rows.
    contramap::<FirstTurns<Chips, C, S, T, Head>, { Transport::Tdma }, (), _>(
        device,
        unsafe { rows.view().reshape::<Chips, m![{ All<R, T> }, T, Head]>() }
            .tile::<All<R, T>, 1, m![{ All<R, T> } = 1 # ({ All<R, T> }), T, Head]>(0)
            .relabel::<Chips, m![One # ({ All<R, T> }), T, Head]>(),
    )
}

/// Loads the coefficients of every tile.
pub fn load_turns<F: AxisName, T: AxisName, Chips: M, C: M, S: M, R: AxisName, Head: AxisName>(
    device: &mut Device,
    rows: &HbmTensor<bf16, Chips, m![R, Head]>,
) -> Turns<Chips, C, S, Symbol<F>, T, Head> {
    // SAFETY: a tile is consecutive rows.
    contramap::<Turns<Chips, C, S, Symbol<F>, T, Head>, { Transport::Tdma }, (), _>(
        device,
        unsafe { rows.view().reshape::<Chips, m![F, T, Head]>() },
    )
}

/// Turns the 128-channel heads of `tile` with its coefficients `(low, high)`, a turned value rounded
/// once, after its two products add.
pub fn turn<Chips: M, C: M, S: M, F: AxisName, T: AxisName, H: M, Head: AxisName>(
    device: &mut Device,
    x: &Heads<Chips, C, S, T, H, Head>,
    (low, high): (
        &Turns<Chips, C, S, Symbol<F>, T, Head>,
        &Turns<Chips, C, S, Symbol<F>, T, Head>,
    ),
    tile: usize,
) -> Heads<Chips, C, S, T, H, Head> {
    const {
        assert!(
            Head::SIZE == 128,
            "a turned head is two halves of 64 channels"
        )
    };
    let mut out: DmTensor<bf16, Chips, C, S, m![T % 8, { H }, Turned, Head % 64]> = DmTensor::new();
    #[unroll]
    for part in 0..2 {
        let low = operand(device, low, (tile, part));
        let high = operand(device, high, (tile, part));
        // SAFETY: a head is two halves of consecutive channels.
        let rows = unsafe {
            x.view()
                .reshape::<Chips, C, S, m![T % 8, { H }, Half, Head % 64]>()
        }
        .tile::<m![T % 8 / 4], 1, m![T % 8 / 4 = 1 # 2, T % 4, { H }, Half, Head % 64]>(part);
        type Place<T, H, Head> = m![T % 8 / 4 = 1 #{!} 2, T % 4, { H }, Turned, Head % 64];
        zip_with(
            &mut *device,
            ZipWith::<
                DmTensor<bf16, Chips, C, S, Place<T, H, Head>>,
                Interleave<m![T % 4, { H }, Turned], m![Head % 64 / 16], 16, Half, Between<Turned>>,
            >::eights(|halves, ()| {
                halves
                    .narrow()
                    .mul(&low, ())
                    .mul1((), &high)
                    .zip_add()
                    .widen()
            }),
            (
                rows.clone(),
                rows,
                (),
                out.view_mut()
                    .tile::<m![T % 8 / 4], 1, Place<T, H, Head>>(part),
            ),
        );
    }
    // SAFETY: inverse of the naming above.
    unsafe { out.reshape() }
}

/// Turns the heads of a launch's rows by `rotation`, each product rounded to BF16 before the two
/// add, as PyTorch rounds them.
pub fn turn_by_products<Chips: M, C: M, S: M, R: AxisName, H: M, Head: AxisName>(
    device: &mut Device,
    x: &Heads<Chips, C, S, R, H, Head>,
    rotation: &Rotation<Head, Chips, R>,
) -> Heads<Chips, C, S, R, H, Head> {
    const {
        assert!(
            Head::SIZE == 128,
            "a turned head is two halves of 64 channels"
        )
    };
    let mut factors: DmTensor<bf16, Chips, C, S, m![R % 8, Turned, Half, Head % 64]> =
        DmTensor::new();
    let mut land = |device: &mut Device, rows: &HbmTensor<bf16, Chips, m![R, Head]>, half| {
        // SAFETY: a row's coefficients are two halves of consecutive channels.
        let rows = unsafe { rows.view().reshape::<Chips, m![R, Turned, Head % 64]>() };
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                rows,
                factors
                    .view_mut()
                    .tile::<m![Half], 1, m![R % 8, Turned, Half = 1 #{!} 2, Head % 64]>(half),
            ),
        );
    };
    land(device, &rotation.low, 0);
    land(device, &rotation.high, 1);
    let mut out: DmTensor<bf16, Chips, C, S, m![R % 8, { H }, Turned, Head % 64]> = DmTensor::new();
    #[unroll]
    for part in 0..2 {
        type Order<Rows, Head> = Packets<
            m![{ Rows }, Turned, Half, Head % 64 / 8],
            m![Head % 8],
            m![Head % 8],
            m![{ Rows }, Turned, Half, Head % 64 / 16],
            m![Head % 16],
        >;
        let factors = contramap::<
            VrfTensor<f32, Chips, C, S, m![R % 4, Turned, Half, Head % 64]>,
            { Transport::Direct(Tu::Sub) },
            Order<m![R % 4], Head>,
            _,
        >(
            &mut *device,
            factors.view().tile::<m![R % 8 / 4], 1, m![
                R % 8 / 4 = 1 # 2, R % 4, Turned, Half, Head % 64
            ]>(part),
        );
        // SAFETY: a head is two halves of consecutive channels.
        let rows = unsafe {
            x.view()
                .reshape::<Chips, C, S, m![R % 8, { H }, Half, Head % 64]>()
        }
        .tile::<m![R % 8 / 4], 1, m![R % 8 / 4 = 1 # 2, R % 4, { H }, Half, Head % 64]>(part);
        let products = map(
            &mut *device,
            Map::<
                DmTensor<bf16, Chips, C, S, m![R % 4, { H }, Turned, Half, Head % 64]>,
                Order<m![R % 4, { H }], Head>,
            >::on(|x| x.narrow().mul(&factors).widen()),
            rows,
        );
        type Place<R, H, Head> = m![R % 8 / 4 = 1 #{!} 2, R % 4, { H }, Turned, Head % 64];
        zip_with(
            &mut *device,
            ZipWith::<
                DmTensor<bf16, Chips, C, S, Place<R, H, Head>>,
                Unzip<Half, m![R % 4, { H }, Turned], m![Head % 64 / 16], 16>,
            >::eights(|halves, ()| halves.narrow().zip_add().widen()),
            (
                products.view(),
                out.view_mut()
                    .tile::<m![R % 8 / 4], 1, Place<R, H, Head>>(part),
            ),
        );
    }
    // SAFETY: inverse of the naming above.
    unsafe { out.reshape() }
}

/// Stores the first two of every slice's three heads as tile `.2` of a launch's query rows.
pub fn store_queries<
    Chips: M,
    C: M,
    B: M,
    P: M,
    R: AxisName,
    T: AxisName,
    Thirds: M,
    H: M,
    Head: AxisName,
>(
    device: &mut Device,
    from: &Fused<Chips, C, B, P, T, Thirds, Head>,
    to: &mut HbmTensor<bf16, Chips, m![R, { H }, Head]>,
    at: usize,
) {
    type All<R, T> = Symbol<Tiles<R, T>>;
    // SAFETY: a tile is consecutive rows, and slices hold the heads in order.
    let to = unsafe { to.view_mut().reshape::<Chips, m![{ All<R, T> }, T, { C }, { B }, Leading, Head]>() }
        .tile::<All<R, T>, 1, m![{ All<R, T> } = 1 #{!} ({ All<R, T> }), T, { C }, { B }, Leading, Head]>(at);
    // SAFETY: the selected heads are the first two of three.
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            unsafe {
                from.view()
                    .tile::<Thirds, 2, m![T % 8, { Thirds } = 2 # 3, Head]>(0)
                    .reshape::<Chips, C, m![{ B }, { P }], m![T % 8, Leading # 3, Head]>()
            },
            to,
        ),
    );
}

/// Stores the last head of every slice of cluster `CLUSTER` as tile `.2` of key or value rows.
pub fn store_cluster<
    const CLUSTER: usize,
    Chips: M,
    C: M,
    B: M,
    P: M,
    R: AxisName,
    T: AxisName,
    Thirds: M,
    H: M,
    Head: AxisName,
>(
    device: &mut Device,
    from: &Fused<Chips, C, B, P, T, Thirds, Head>,
    to: &mut HbmTensor<bf16, Chips, m![R, { H }, Head]>,
    at: usize,
) {
    type All<R, T> = Symbol<Tiles<R, T>>;
    // SAFETY: a tile is consecutive rows, and block `b` holds head `b`.
    let to = unsafe {
        to.view_mut()
            .reshape::<Chips, m![{ All<R, T> }, T, { B }, Head]>()
    }
    .tile::<All<R, T>, 1, m![{ All<R, T> } = 1 #{!} ({ All<R, T> }), T, { B }, Head]>(at);
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            from.view()
                .cluster_tile::<C, 1, m![{ C } = 1 # 2]>(CLUSTER)
                .tile::<Thirds, 1, m![T % 8, { Thirds } = 1 # 3, Head]>(2),
            to,
        ),
    );
}

fn operand<Chips: M, C: M, S: M, F: AxisName, T: AxisName, Head: AxisName>(
    device: &mut Device,
    turns: &Turns<Chips, C, S, Symbol<F>, T, Head>,
    (tile, part): (usize, usize),
) -> VrfTensor<f32, Chips, C, S, m![T % 4, Turned, Head % 64]> {
    // SAFETY: a row's coefficients are two halves of consecutive channels.
    let turns = unsafe {
        turns
            .view()
            .reshape::<Chips, C, S, m![F, T % 8, Turned, Head % 64]>()
    }
    .tile::<m![F], 1, m![F = 1 # F, T % 8, Turned, Head % 64]>(tile)
    .tile::<m![T % 8 / 4], 1, m![F = 1 # F, T % 8 / 4 = 1 # 2, T % 4, Turned, Head % 64]>(part);
    type Order<T, Head> = Packets<
        m![T % 4, Turned, Head % 64 / 8],
        m![Head % 8],
        m![Head % 8],
        m![T % 4, Turned, Head % 64 / 16],
        m![Head % 16],
    >;
    contramap::<
        VrfTensor<f32, Chips, C, S, m![T % 4, Turned, Head % 64]>,
        { Transport::Direct(Tu::Sub) },
        Order<T, Head>,
        _,
    >(device, turns)
}
