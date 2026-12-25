//! Rotary embedding of projected heads in the slices that projected them, eight rows a slice.

use std::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;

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

/// Loads the coefficients of the first tile.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct LoadFirstTurns<T, C, S>(PhantomData<fn() -> (T, C, S)>);

impl<T, C, S> LoadFirstTurns<T, C, S> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<Chips: M, C: M, S: M, R: AxisName, T: AxisName, Head: AxisName>
    Module<&HbmTensor<bf16, Chips, m![R, Head]>> for LoadFirstTurns<T, C, S>
{
    type Output = FirstTurns<Chips, C, S, T, Head>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &HbmTensor<bf16, Chips, m![R, Head]>,
    ) -> Self::Output {
        type All<R, T> = Symbol<Tiles<R, T>>;
        // SAFETY: a tile is consecutive rows.
        unsafe {
            rows.view()
                .reshape::<Chips, m![{ All<R, T> }, T, Head]>()
                .tile::<All<R, T>, 1, m![{ All<R, T> } = 1 # ({ All<R, T> }), T, Head]>(0)
                .reshape::<Chips, m![One # ({ All<R, T> }), T, Head]>()
        }
        .to_dm(&mut device.tdma)
    }
}

/// Loads the coefficients of every tile.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct LoadTurns<F, T, C, S>(PhantomData<fn() -> (F, T, C, S)>);

impl<F, T, C, S> LoadTurns<F, T, C, S> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<Chips: M, C: M, S: M, R: AxisName, F: AxisName, T: AxisName, Head: AxisName>
    Module<&HbmTensor<bf16, Chips, m![R, Head]>> for LoadTurns<F, T, C, S>
{
    type Output = Turns<Chips, C, S, Symbol<F>, T, Head>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &HbmTensor<bf16, Chips, m![R, Head]>,
    ) -> Self::Output {
        // SAFETY: a tile is consecutive rows.
        unsafe { rows.view().reshape::<Chips, m![F, T, Head]>() }.to_dm(&mut device.tdma)
    }
}

type Heads<Chips, C, S, T, H, Head> = DmTensor<bf16, Chips, C, S, m![T % 8, { H }, Head]>;

/// Turns the heads of tile `.2` with its coefficients `(.1.0, .1.1)`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Turn;

impl<Chips: M, C: M, S: M, F: AxisName, T: AxisName, H: M, Head: AxisName>
    Module<(
        &Heads<Chips, C, S, T, H, Head>,
        (
            &Turns<Chips, C, S, Symbol<F>, T, Head>,
            &Turns<Chips, C, S, Symbol<F>, T, Head>,
        ),
        usize,
    )> for Turn
{
    type Output = Heads<Chips, C, S, T, H, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (x, (low, high), tile): (
            &Heads<Chips, C, S, T, H, Head>,
            (
                &Turns<Chips, C, S, Symbol<F>, T, Head>,
                &Turns<Chips, C, S, Symbol<F>, T, Head>,
            ),
            usize,
        ),
    ) -> Self::Output {
        let mut out: DmTensor<bf16, Chips, C, S, m![T % 8, { H }, Turned, Head % 64]> =
            DmTensor::new();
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
            device
                .main
                .begin_interleaved::<Turned, _, _, _, _, _>(rows.clone(), rows)
                .fetch::<m![T % 4, { H }, Turned, Half, Head % 64 / 16], m![Head % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![T % 4, { H }, Turned, Half, Head % 64 / 8], m![Head % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Half, m![T % 4, { H }, Turned, Head % 64 / 8]>()
                .vector_narrow_split::<m![T % 4, { H }, Turned, Head % 64 / 4], m![Head % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &low, ())
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), (), &high)
                .vector_fp_zip(FpBinaryOp::AddF)
                .vector_widen_concat::<m![T % 4, { H }, Turned, Head % 64 / 8], m![Head % 8]>()
                .vector_final()
                .cast::<bf16, m![Head % 8 # 16]>()
                .commit_trim::<m![Head % 8]>()
                .commit_view(out.view_mut().tile::<m![T % 8 / 4], 1, m![
                    T % 8 / 4 = 1 #{!} 2,
                    T % 4,
                    { H },
                    Turned,
                    Head % 64
                ]>(part));
        }
        // SAFETY: inverse of the naming above.
        unsafe { out.reshape() }
    }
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
    device
        .sub
        .begin(turns)
        .fetch::<m![T % 4, Turned, Head % 64 / 16], m![Head % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![T % 4, Turned, Head % 64 / 8], m![Head % 8]>()
        .to_vrf()
}

type Fused<Chips, C, B, P, T, Thirds, Head> =
    DmTensor<bf16, Chips, C, m![{ B }, { P }], m![T % 8, { Thirds }, Head]>;

axes![Leading = 2];

/// Stores the first two of every slice's three heads as tile `.2` of a launch's query rows.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct StoreQueries;

impl<Chips: M, C: M, B: M, P: M, R: AxisName, T: AxisName, Thirds: M, H: M, Head: AxisName>
    Module<(
        &Fused<Chips, C, B, P, T, Thirds, Head>,
        &mut HbmTensor<bf16, Chips, m![R, { H }, Head]>,
        usize,
    )> for StoreQueries
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (from, to, at): (
            &Fused<Chips, C, B, P, T, Thirds, Head>,
            &mut HbmTensor<bf16, Chips, m![R, { H }, Head]>,
            usize,
        ),
    ) -> Self::Output {
        type All<R, T> = Symbol<Tiles<R, T>>;
        // SAFETY: a tile is consecutive rows, and slices hold the heads in order.
        let to = unsafe {
            to.view_mut()
                .reshape::<Chips, m![{ All<R, T> }, T, { C }, { B }, Leading, Head]>()
        }
        .tile::<All<R, T>, 1, m![{ All<R, T> } = 1 #{!} ({ All<R, T> }), T, { C }, { B }, Leading, Head]>(at);
        // SAFETY: the selected heads are the first two of three.
        unsafe {
            from.view()
                .tile::<Thirds, 2, m![T % 8, { Thirds } = 2 # 3, Head]>(0)
                .reshape::<Chips, C, m![{ B }, { P }], m![T % 8, Leading # 3, Head]>()
        }
        .to_hbm_view(&mut device.tdma, to);
    }
}

/// Stores the last head of every slice of cluster `CLUSTER` as tile `.2` of key or value rows.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct StoreCluster<const CLUSTER: usize>;

impl<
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
>
    Module<(
        &Fused<Chips, C, B, P, T, Thirds, Head>,
        &mut HbmTensor<bf16, Chips, m![R, { H }, Head]>,
        usize,
    )> for StoreCluster<CLUSTER>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (from, to, at): (
            &Fused<Chips, C, B, P, T, Thirds, Head>,
            &mut HbmTensor<bf16, Chips, m![R, { H }, Head]>,
            usize,
        ),
    ) -> Self::Output {
        type All<R, T> = Symbol<Tiles<R, T>>;
        // SAFETY: a tile is consecutive rows, and block `b` holds head `b`.
        let to = unsafe {
            to.view_mut()
                .reshape::<Chips, m![{ All<R, T> }, T, { B }, Head]>()
        }
        .tile::<All<R, T>, 1, m![{ All<R, T> } = 1 #{!} ({ All<R, T> }), T, { B }, Head]>(at);
        from.view()
            .cluster_tile::<C, 1, m![{ C } = 1 # 2]>(CLUSTER)
            .tile::<Thirds, 1, m![T % 8, { Thirds } = 1 # 3, Head]>(2)
            .to_hbm_view(&mut device.tdma, to);
    }
}
