//! Chip-local partials summed in canonical FP32 order and scattered across chips, each chip
//! receiving its equal shard of vectors or rows.

use std::marker::PhantomData;

use super::{
    ChipMap, Local, O, OutputScalar, PCIE_THRESHOLD, Pieces, ReductionSlices, Rows, RowsLocal,
    Tile, Tiles,
};
use crate::Op;
use crate::tensor::{
    live::Live,
    parallel::{Parallel, Part, Shard},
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
        type High<V, const N: usize> = VrfTensor<
            f32,
            m![{ O<N> }],
            m![1 # 2],
            ReductionSlices<P<V, N>>,
            m![{ Symbol<P<V, N>> } / 1024, { Symbol<P<V, N>> } % 4 # 8],
        >;
        const {
            assert!(N > 0);
            assert!(V::SIZE == P::<V, N>::SIZE * N);
            assert!(
                P::<V, N>::SIZE > 0
                    && P::<V, N>::SIZE.is_multiple_of(1024)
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

        let load = |device: &mut Device, src: usize| -> Local<f32, m![{ O<N> }], P<V, N>> {
            let local: Local<D, m![{ O<N> }], P<V, N>> = gathered
                .view()
                .tile::<ChipMap<N>, 1, m![
                    { Symbol<Shard<N>> } = 1 # ({ Symbol<Shard<N>> }),
                    { Symbol<P<V, N>> }
                ]>(src)
                .to_dm(&mut device.tdma);
            device
                .main
                .begin(local.view())
                .fetch::<m![{ Symbol<P<V, N>> } / 1024], m![{ Symbol<P<V, N>> } % 4 # 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Symbol<P<V, N>> } / 1024], m![{ Symbol<P<V, N>> } % 4 # 8]>()
                .commit_trim::<m![{ Symbol<P<V, N>> } % 4]>()
                .commit()
        };

        let mut sum = load(device, 0);
        #[unroll]
        for src in 1..N {
            let next = load(device, src);
            let high: High<V, N> = device
                .sub
                .begin(next.view())
                .fetch::<m![{ Symbol<P<V, N>> } / 1024], m![{ Symbol<P<V, N>> } % 4 # 8]>()
                .collect::<m![{ Symbol<P<V, N>> } / 1024], m![{ Symbol<P<V, N>> } % 4 # 8]>()
                .to_vrf();
            sum = device
                .main
                .begin(sum.view())
                .fetch::<m![{ Symbol<P<V, N>> } / 1024], m![{ Symbol<P<V, N>> } % 4 # 8]>()
                .collect::<m![{ Symbol<P<V, N>> } / 1024], m![{ Symbol<P<V, N>> } % 4 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    { Symbol<P<V, N>> } / 1024,
                    { Symbol<P<V, N>> } % 4 / 4 # 2
                ], m![{ Symbol<P<V, N>> } % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &high)
                .vector_widen_concat::<m![{ Symbol<P<V, N>> } / 1024], m![{ Symbol<P<V, N>> } % 4 # 8]>()
                .vector_final()
                .commit_trim::<m![{ Symbol<P<V, N>> } % 4]>()
                .commit();
        }
        let output = D::narrow::<m![{ O<N> }], P<V, N>>(device, sum)
            .to_hbm::<m![{ Symbol<P<V, N>> }]>(&mut device.tdma);
        // SAFETY: `Owners<N>` and `Shard<N>` both span the `N` chips in chip order.
        unsafe { output.reshape::<ChipMap<N>, m![{ Symbol<P<V, N>> }]>() }
    }
}

#[derive(Clone, Debug)]
struct ShardPasses<S, W, const N: usize>(PhantomData<(S, W)>);

impl<S: AxisName, W: AxisName, const N: usize> AxisName for ShardPasses<S, W, N> {
    const NAME: Ident = Ident::new("ShardPasses");
    const SIZE: usize = N * Tiles::<S, W>::SIZE;
}

/// Sum every row of `Pieces<S, N>` across chips in FP32 and leave chip `c` holding its `S` rows.
impl<D: OutputScalar, S: AxisName, W: AxisName, const N: usize> Op<Rows<D, N, Pieces<S, N>, W>>
    for ReduceScatter<Parallel<N>>
{
    type Output = Rows<D, N, S, W>;

    fn forward(&self, device: &mut Device, input: Rows<D, N, Pieces<S, N>, W>) -> Self::Output {
        type T<S, W> = Tile<S, W>;
        type Passes<S, W> = m![{ Symbol<Tiles<S, W>> }];
        type AllPasses<S, W, const N: usize> = m![{ Symbol<ShardPasses<S, W, N>> }];
        type Gathered<D, S, W, const N: usize> =
            HbmTensor<D, m![{ O<N> }], m![{ Symbol<Shard<N>> }, S, W]>;
        type High<S, W, const N: usize> = VrfTensor<
            f32,
            m![{ O<N> }],
            m![1 # 2],
            ReductionSlices<W>,
            m![{ Symbol<T<S, W>> }, W / 1024, W % 4 # 8],
        >;
        const {
            assert!(N > 0);
            assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(1024) && W::SIZE <= 32768);
        }
        // SAFETY: `Pieces<S, N>` splits into `N` contiguous `S`-row blocks, one per destination chip.
        let parts = unsafe { input.view().reshape::<ChipMap<N>, m![{ O<N> }, S, W]>() };
        let mut gathered: Gathered<D, S, W, N> = HbmTensor::new();
        parts.to_hbm_view(&mut device.tdma, gathered.view_mut());

        // SAFETY: `ShardPasses` flattens `[Shard<N>, Tiles<S, W>]` in row-major order.
        let tiled = unsafe {
            gathered
                .view()
                .reshape::<m![{ O<N> }], m![{ Symbol<ShardPasses<S, W, N>> }, { Symbol<T<S, W>> }, W]>()
        };
        let mut output: HbmTensor<D, m![{ O<N> }], m![S, W]> = HbmTensor::new();
        let passes = <Passes<S, W> as M>::SIZE;

        for pass in 0..passes {
            let load =
                |device: &mut Device, src: usize| -> RowsLocal<f32, m![{ O<N> }], T<S, W>, W> {
                    let tile: RowsLocal<D, m![{ O<N> }], T<S, W>, W> = tiled
                    .tile::<AllPasses<S, W, N>, 1, m![
                        { Symbol<ShardPasses<S, W, N>> } = 1 # ({ Symbol<ShardPasses<S, W, N>> }),
                        { Symbol<T<S, W>> },
                        W
                    ]>(src * passes + pass)
                    .to_dm(&mut device.tdma);
                    device
                        .main
                        .begin(tile.view())
                        .fetch::<m![{ Symbol<T<S, W>> }, W / 1024], m![W % 4 # 8]>()
                        .fetch_cast::<f32>()
                        .collect::<m![{ Symbol<T<S, W>> }, W / 1024], m![W % 4 # 8]>()
                        .commit_trim::<m![W % 4]>()
                        .commit()
                };

            let mut sum = load(device, 0);
            #[unroll]
            for src in 1..N {
                let next = load(device, src);
                let high: High<S, W, N> = device
                    .sub
                    .begin(next.view())
                    .fetch::<m![{ Symbol<T<S, W>> }, W / 1024], m![W % 4 # 8]>()
                    .collect::<m![{ Symbol<T<S, W>> }, W / 1024], m![W % 4 # 8]>()
                    .to_vrf();
                sum = device
                    .main
                    .begin(sum.view())
                    .fetch::<m![{ Symbol<T<S, W>> }, W / 1024], m![W % 4 # 8]>()
                    .collect::<m![{ Symbol<T<S, W>> }, W / 1024], m![W % 4 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ Symbol<T<S, W>> }, W / 1024, W % 4 / 4 # 2], m![W % 4]>()
                    .vector_fp_binary(FpBinaryOp::AddF, &high)
                    .vector_widen_concat::<m![{ Symbol<T<S, W>> }, W / 1024], m![W % 4 # 8]>()
                    .vector_final()
                    .commit_trim::<m![W % 4]>()
                    .commit();
            }
            // SAFETY: as for the input.
            let target = unsafe {
                output
                    .view_mut()
                    .reshape::<m![{ O<N> }], m![{ Symbol<Tiles<S, W>> }, { Symbol<T<S, W>> }, W]>()
            };
            D::narrow_rows::<m![{ O<N> }], T<S, W>, W>(device, sum)
                .view()
                .to_hbm_view(
                    &mut device.tdma,
                    target.tile::<Passes<S, W>, 1, m![
                        { Symbol<Tiles<S, W>> } = 1 #{!} ({ Symbol<Tiles<S, W>> }),
                        { Symbol<T<S, W>> },
                        W
                    ]>(pass),
                );
        }
        // SAFETY: `Owners<N>` and `Shard<N>` both span the `N` chips in chip order.
        unsafe { output.reshape::<ChipMap<N>, m![S, W]>() }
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
