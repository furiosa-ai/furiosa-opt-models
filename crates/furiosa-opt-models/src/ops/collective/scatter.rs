//! Chip-local partials summed in canonical FP32 order and scattered across chips, each chip
//! receiving its equal shard of vectors or rows.

use std::marker::PhantomData;

use super::{
    ChipMap, Flat, Local, O, OutputScalar, PCIE_THRESHOLD, Passes, Pieces, Rows, Win, add_local,
    widen,
};
use crate::Op;
use crate::tensor::{
    live::Live,
    parallel::{Parallel, Part, Shard},
    scalar::Value,
};
use furiosa_opt_core::{Context, Transfer};
use furiosa_opt_std::prelude::*;

const _: () = {
    assert!(matches!(
        ReduceScatter::<Parallel<4>>::transfer(PCIE_THRESHOLD - 1),
        Transfer::Tdma
    ));
    assert!(matches!(
        ReduceScatter::<Parallel<4>>::transfer(PCIE_THRESHOLD),
        Transfer::Pdma
    ));
    assert!(matches!(
        ReduceScatter::<Parallel<4>>::context(PCIE_THRESHOLD - 1),
        Context::Tdma
    ));
    assert!(matches!(
        ReduceScatter::<Parallel<4>>::context(PCIE_THRESHOLD),
        Context::Pdma
    ));
};

/// Sum chip-local partials in FP32 order and scatter each chip's equal share.
#[derive(DeviceSend)]
pub struct ReduceScatter<P>(PhantomData<P>);

impl<P> Default for ReduceScatter<P> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<const N: usize> ReduceScatter<Parallel<N>> {
    /// Cross-chip transfer path for `payload_bytes`, switching to PDMA at `PCIE_THRESHOLD`.
    pub const fn transfer(payload_bytes: usize) -> Transfer {
        super::transfer(payload_bytes)
    }

    /// Execution context for `payload_bytes`, following [`Self::transfer`].
    pub const fn context(payload_bytes: usize) -> Context {
        super::context(payload_bytes)
    }
}

impl<D: Scalar, W: AxisName> Op<HbmTensor<D, m![1], m![W]>> for ReduceScatter<Parallel<1>> {
    type Output = HbmTensor<D, m![1], m![W]>;

    fn forward(&self, _: &mut Device, input: Self::Output) -> Self::Output {
        input
    }
}

impl<D: Scalar, R: AxisName, W: AxisName> Op<HbmTensor<D, m![1], m![R, W]>>
    for ReduceScatter<Parallel<1>>
{
    type Output = HbmTensor<D, m![1], m![R, W]>;

    fn forward(&self, _: &mut Device, input: Self::Output) -> Self::Output {
        input
    }
}

impl<X, R> Op<Live<X, R>> for ReduceScatter<Parallel<1>> {
    type Output = Live<X, R>;

    fn forward(&self, _: &mut Device, input: Live<X, R>) -> Self::Output {
        input
    }
}

/// Sum each chip's vector `V` in FP32 and leave chip `c` holding shard `Part<V, N>`.
impl<D: OutputScalar, V: AxisName, const N: usize> Op<HbmTensor<D, ChipMap<N>, m![V]>>
    for ReduceScatter<Parallel<N>>
{
    type Output = HbmTensor<D, ChipMap<N>, m![{ Symbol<Part<V, N>> }]>;

    fn forward(&self, device: &mut Device, input: HbmTensor<D, ChipMap<N>, m![V]>) -> Self::Output {
        type P<V, const N: usize> = Part<V, N>;
        type Gathered<D, V, const N: usize> =
            HbmTensor<D, m![{ O<N> }], m![{ Symbol<Shard<N>> }, { Symbol<P<V, N>> }]>;
        const {
            assert!(N > 0);
            assert!(V::SIZE == P::<V, N>::SIZE * N);
            assert!(
                P::<V, N>::SIZE > 0
                    && P::<V, N>::SIZE.is_multiple_of(512)
                    && P::<V, N>::SIZE <= 32768
            );
        }
        // SAFETY: `V` splits evenly into `N` contiguous shards, one per destination chip.
        let parts = unsafe {
            input
                .view()
                .reshape::<ChipMap<N>, m![{ O<N> }, { Symbol<P<V, N>> }]>()
        };
        let mut gathered: Gathered<D, V, N> = HbmTensor::new();
        parts.to_hbm_view(&mut device.tdma, gathered.view_mut());
        self.reduce_gathered::<D, P<V, N>>(device, gathered)
    }
}

#[derive(Clone, Debug)]
struct ShardPasses<F, const N: usize>(PhantomData<F>);

impl<F: AxisName, const N: usize> AxisName for ShardPasses<F, N> {
    const NAME: Ident = Ident::new("ShardPasses");
    const SIZE: usize = N * Passes::<F>::SIZE;
}

/// Sum every row of `Pieces<S, N>` across chips in FP32 and leave chip `c` holding its `S` rows.
impl<D: OutputScalar, S: AxisName, W: AxisName, const N: usize> Op<Rows<D, N, Pieces<S, N>, W>>
    for ReduceScatter<Parallel<N>>
{
    type Output = Rows<D, N, S, W>;

    fn forward(&self, device: &mut Device, input: Rows<D, N, Pieces<S, N>, W>) -> Self::Output {
        type Gathered<D, S, W, const N: usize> =
            HbmTensor<D, m![{ O<N> }], m![{ Symbol<Shard<N>> }, S, W]>;
        const {
            assert!(N > 0);
            assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(512) && W::SIZE <= 32768);
        }
        // SAFETY: `Pieces<S, N>` splits into `N` contiguous `S`-row blocks, one per destination chip.
        let parts = unsafe { input.view().reshape::<ChipMap<N>, m![{ O<N> }, S, W]>() };
        let mut gathered: Gathered<D, S, W, N> = HbmTensor::new();
        parts.to_hbm_view(&mut device.tdma, gathered.view_mut());

        // SAFETY: flattening `[S, W]` preserves contiguous row-major element order per chip.
        let flat = unsafe {
            gathered.reshape::<m![{ O<N> }], m![{ Symbol<Shard<N>> }, { Symbol<Flat<S, W>> }]>()
        };
        let reduced = self.reduce_gathered::<D, Flat<S, W>>(device, flat);
        // SAFETY: inverse of the row-major flattening above.
        unsafe { reduced.reshape::<ChipMap<N>, m![S, W]>() }
    }
}

impl<D: OutputScalar, S: AxisName, W: AxisName, const N: usize>
    Op<(Rows<D, N, Pieces<S, N>, W>, &Value<ChipMap<N>>)> for ReduceScatter<Parallel<N>>
{
    type Output = Rows<D, N, S, W>;

    fn forward(
        &self,
        device: &mut Device,
        (input, count): (Rows<D, N, Pieces<S, N>, W>, &Value<ChipMap<N>>),
    ) -> Self::Output {
        let live = count.extent::<m![{ Symbol<Pieces<S, N>> }]>();
        if const { S::SIZE > 8 && S::SIZE.is_multiple_of(8) } && live <= 8 {
            type Pr = Symbol<super::PrefixRows<8>>;
            type Gathered<D, W, const N: usize> =
                HbmTensor<D, m![{ O<N> }], m![{ Symbol<Shard<N>> }, { Pr }, W]>;
            const {
                assert!(N > 0);
                assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(512) && W::SIZE <= 32768);
            }
            // SAFETY: `Pieces<S, N>` splits into `N` contiguous `S`-row blocks; `Pr # S` selects each block's first 8 rows.
            let parts = unsafe {
                input
                    .view()
                    .reshape::<ChipMap<N>, m![{ O<N> }, { Pr } # S, W]>()
            };
            let mut gathered: Gathered<D, W, N> = HbmTensor::new();
            parts.to_hbm_view(&mut device.tdma, gathered.view_mut());
            // SAFETY: flattening `[8, W]` preserves contiguous row-major element order per chip.
            let flat = unsafe {
                gathered.reshape::<
                    m![{ O<N> }],
                    m![{ Symbol<Shard<N>> }, { Symbol<Flat<super::PrefixRows<8>, W>> }],
                >()
            };
            let reduced = self.reduce_gathered::<D, Flat<super::PrefixRows<8>, W>>(device, flat);
            let mut output: Rows<D, N, S, W> = HbmTensor::new();
            // SAFETY: inverse of the row-major flattening above.
            let reduced_rows = unsafe { reduced.reshape::<ChipMap<N>, m![{ Pr }, W]>() };
            // SAFETY: padded outer `S` targets each chip's first 8 contiguous output rows.
            let dst = unsafe { output.view_mut().reshape::<ChipMap<N>, m![{ Pr } # S, W]>() };
            reduced_rows.view().to_hbm_view(&mut device.tdma, dst);
            output
        } else {
            self.forward(device, input)
        }
    }
}

impl<const N: usize> ReduceScatter<Parallel<N>> {
    /// Reduce `N` gathered shards on each destination chip using 256-byte-aligned contiguous slice
    /// windows, preserving canonical pairwise FP32 summation order.
    pub(super) fn reduce_gathered<D: OutputScalar, F: AxisName>(
        &self,
        device: &mut Device,
        gathered: HbmTensor<D, m![{ O<N> }], m![{ Symbol<Shard<N>> }, F]>,
    ) -> HbmTensor<D, ChipMap<N>, m![F]> {
        type P<F> = Symbol<Passes<F>>;
        type AllPasses<F, const N: usize> = m![{ Symbol<ShardPasses<F, N>> }];
        if const { Passes::<F>::SIZE == 1 } {
            // SAFETY: single-window reshape only renames the contiguous flat axis.
            let gathered = unsafe {
                gathered
                    .view()
                    .reshape::<m![{ O<N> }], m![{ Symbol<Shard<N>> }, { Win<F> }]>()
            };
            let load = |device: &mut Device, src: usize| -> Local<f32, m![{ O<N> }], F> {
                let tile: Local<D, m![{ O<N> }], F> = gathered
                    .tile::<ChipMap<N>, 1, m![
                        { Symbol<Shard<N>> } = 1 # ({ Symbol<Shard<N>> }),
                        { Win<F> }
                    ]>(src)
                    .to_dm(&mut device.tdma);
                widen::<D, m![{ O<N> }], F>(device, tile)
            };
            let sum = if const { N == 4 } {
                let low = {
                    let s0 = load(device, 0);
                    let s1 = load(device, 1);
                    add_local::<m![{ O<N> }], F>(device, s0, s1)
                };
                let high = {
                    let s2 = load(device, 2);
                    let s3 = load(device, 3);
                    add_local::<m![{ O<N> }], F>(device, s2, s3)
                };
                add_local::<m![{ O<N> }], F>(device, low, high)
            } else {
                let mut sum = load(device, 0);
                #[unroll]
                for src in 1..N {
                    let next = load(device, src);
                    sum = add_local::<m![{ O<N> }], F>(device, sum, next);
                }
                sum
            };
            let output = D::narrow::<m![{ O<N> }], F>(device, sum)
                .to_hbm::<m![{ Win<F> }]>(&mut device.tdma);
            // SAFETY: `Owners<N>` and `Shard<N>` both span the `N` chips in chip order.
            return unsafe { output.reshape::<ChipMap<N>, m![F]>() };
        }

        // SAFETY: `ShardPasses` flattens `[Shard<N>, Passes<F>]` in row-major order.
        let tiled = unsafe {
            gathered
                .view()
                .reshape::<m![{ O<N> }], m![{ Symbol<ShardPasses<F, N>> }, { Win<F> }]>()
        };
        let mut output: HbmTensor<D, m![{ O<N> }], m![F]> = HbmTensor::new();
        let passes = Passes::<F>::SIZE;
        for pass in 0..passes {
            let load = |device: &mut Device, src: usize| -> Local<f32, m![{ O<N> }], F> {
                let tile: Local<D, m![{ O<N> }], F> = tiled
                    .tile::<AllPasses<F, N>, 1, m![
                        { Symbol<ShardPasses<F, N>> } = 1 # ({ Symbol<ShardPasses<F, N>> }),
                        { Win<F> }
                    ]>(src * passes + pass)
                    .to_dm(&mut device.tdma);
                widen::<D, m![{ O<N> }], F>(device, tile)
            };
            let mut sum = load(device, 0);
            #[unroll]
            for src in 1..N {
                let next = load(device, src);
                sum = add_local::<m![{ O<N> }], F>(device, sum, next);
            }
            // SAFETY: as for the input windows.
            let target = unsafe {
                output
                    .view_mut()
                    .reshape::<m![{ O<N> }], m![{ P<F> }, { Win<F> }]>()
            };
            D::narrow::<m![{ O<N> }], F>(device, sum)
                .view()
                .to_hbm_view(
                    &mut device.tdma,
                    target.tile::<m![{ P<F> }], 1, m![{ P<F> } = 1 #{!} ({ P<F> }), { Win<F> }]>(
                        pass,
                    ),
                );
        }
        // SAFETY: `Owners<N>` and `Shard<N>` both span the `N` chips in chip order.
        unsafe { output.reshape::<ChipMap<N>, m![F]>() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::ops::collective::CollectiveMap;
    use crate::ops::index::convert::Convert;
    use crate::schedule::generated::DmAct;
    use furiosa_opt_core::{Method, is_legal_convert, is_legal_mapping};

    axes![Rows = 64, Hidden = 4096];

    type Tp4FullRows = HbmTensor<bf16, ChipMap<4>, m![{ Symbol<Pieces<Rows, 4>> }, Hidden]>;
    type Tp4ShardRows = HbmTensor<bf16, ChipMap<4>, m![Rows, Hidden]>;
    type Tp4FullVec = HbmTensor<bf16, ChipMap<4>, m![Hidden]>;
    type Tp4ShardVec = HbmTensor<bf16, ChipMap<4>, m![{ Symbol<Part<Hidden, 4>> }]>;
    type Rs4Map = CollectiveMap<ChipMap<4>, Rows, Hidden>;

    const TR_SMALL: Transfer = ReduceScatter::<Parallel<4>>::transfer(PCIE_THRESHOLD - 1);
    const TR_LARGE: Transfer = ReduceScatter::<Parallel<4>>::transfer(PCIE_THRESHOLD);

    /// `ReduceScatter` switches TDMA/PDMA at `PCIE_THRESHOLD` and composes over `Mapping` and `Method`.
    #[test]
    fn reduce_scatter_selects_transfer_and_typechecks_over_core() {
        assert!(is_legal_mapping::<Rs4Map>());
        assert!(is_legal_convert::<DmAct, Rs4Map>(Transfer::Pdma));
        assert_eq!(TR_SMALL, Transfer::Tdma);
        assert_eq!(TR_LARGE, Transfer::Pdma);
        assert_eq!(
            ReduceScatter::<Parallel<4>>::context(PCIE_THRESHOLD - 1),
            Context::Tdma
        );
        assert_eq!(
            ReduceScatter::<Parallel<4>>::context(PCIE_THRESHOLD),
            Context::Pdma
        );

        let _check: fn(&mut Device, Tp4FullRows, Tp4FullVec) -> (Tp4ShardRows, Tp4ShardVec) =
            |device, rows, vec| {
                let op = ReduceScatter::<Parallel<4>>::default();
                let convert = Convert::<DmAct, Rs4Map, { Transfer::Pdma }>::new();
                let rows = Module::forward(
                    &convert,
                    device,
                    Method::<{ Context::Pdma }, { Transfer::Pdma }>,
                    &mut (),
                    rows,
                );
                let r = Module::forward(
                    &op,
                    device,
                    Method::<{ Context::Pdma }, { TR_LARGE }>,
                    &mut (),
                    rows,
                );
                let v = Module::forward(
                    &op,
                    device,
                    Method::<{ Context::Tdma }, { TR_SMALL }>,
                    &mut (),
                    vec,
                );
                (r, v)
            };
    }
}
