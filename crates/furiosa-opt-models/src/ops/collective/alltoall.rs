//! Equal peer-partition exchange across chips: chip `dst` receives partition `dst` from every
//! source chip `src` in chip order.

use std::marker::PhantomData;

use super::{ChipMap, O, PCIE_THRESHOLD, Pieces, Rows, resolve_transfer};
use crate::schedule::algebra::{Context, Method, Quant, Transfer};
use crate::tensor::{
    live::Live,
    parallel::{Parallel, Part, Shard},
};
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;

const _: () = {
    assert!(matches!(
        AllToAll::<Parallel<4>>::transfer(PCIE_THRESHOLD - 1),
        Transfer::Tdma
    ));
    assert!(matches!(
        AllToAll::<Parallel<4>>::transfer(PCIE_THRESHOLD),
        Transfer::Pdma
    ));
    assert!(matches!(
        AllToAll::<Parallel<4>>::context(PCIE_THRESHOLD - 1),
        Context::Tdma
    ));
    assert!(matches!(
        AllToAll::<Parallel<4>>::context(PCIE_THRESHOLD),
        Context::Pdma
    ));
};

/// Exchange equal peer partitions across all chips of placement `P`.
#[derive(DeviceSend)]
pub struct AllToAll<P>(PhantomData<P>);

impl<P> Default for AllToAll<P> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<const N: usize> AllToAll<Parallel<N>> {
    /// Cross-chip transfer path for `payload_bytes`, switching to PDMA at `PCIE_THRESHOLD`.
    pub const fn transfer(payload_bytes: usize) -> Transfer {
        super::transfer(payload_bytes)
    }

    /// Execution context for `payload_bytes`, following [`Self::transfer`].
    pub const fn context(payload_bytes: usize) -> Context {
        super::context(payload_bytes)
    }
}

impl<P, I> !Op<I> for AllToAll<P> {}

impl<D: Scalar, W: AxisName, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<HbmTensor<D, m![1], m![W]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for AllToAll<Parallel<1>>
{
    type Output = HbmTensor<D, m![1], m![W]>;

    fn forward(
        &self,
        _: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: Self::Output,
    ) -> Self::Output {
        const {
            let _ = resolve_transfer(CONTEXT, TRANSFER, W::SIZE * D::BITS / 8);
        }
        input
    }
}

impl<D: Scalar, W: AxisName, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<HbmTensor<D, m![1], m![W]>, PlainEnvArg, &mut ()> for AllToAll<Parallel<1>>
{
    type Output = HbmTensor<D, m![1], m![W]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: HbmTensor<D, m![1], m![W]>,
    ) -> HbmTensor<D, m![1], m![W]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<
    D: Scalar,
    R: AxisName,
    W: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<HbmTensor<D, m![1], m![R, W]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for AllToAll<Parallel<1>>
{
    type Output = HbmTensor<D, m![1], m![R, W]>;

    fn forward(
        &self,
        _: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: Self::Output,
    ) -> Self::Output {
        const {
            let _ = resolve_transfer(CONTEXT, TRANSFER, R::SIZE * W::SIZE * D::BITS / 8);
        }
        input
    }
}

impl<D: Scalar, R: AxisName, W: AxisName, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<HbmTensor<D, m![1], m![R, W]>, PlainEnvArg, &mut ()> for AllToAll<Parallel<1>>
{
    type Output = HbmTensor<D, m![1], m![R, W]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: HbmTensor<D, m![1], m![R, W]>,
    ) -> HbmTensor<D, m![1], m![R, W]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<X, R, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<Live<X, R>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()> for AllToAll<Parallel<1>>
{
    type Output = Live<X, R>;

    fn forward(
        &self,
        _: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: Live<X, R>,
    ) -> Self::Output {
        const {
            let _ = resolve_transfer(CONTEXT, TRANSFER, 0);
        }
        input
    }
}

impl<X, R, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<Live<X, R>, PlainEnvArg, &mut ()> for AllToAll<Parallel<1>>
{
    type Output = Live<X, R>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: Live<X, R>,
    ) -> Live<X, R> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

/// Exchange `N` equal segments of `V` across chips so chip `dst` receives segment `dst` from every
/// source chip in chip order.
impl<
    D: MaterializableScalar,
    V: AxisName,
    const N: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<HbmTensor<D, ChipMap<N>, m![V]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for AllToAll<Parallel<N>>
{
    type Output = HbmTensor<D, ChipMap<N>, m![V]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: Self::Output,
    ) -> Self::Output {
        type P<V, const N: usize> = Part<V, N>;
        type Exchanged<D, V, const N: usize> =
            HbmTensor<D, m![{ O<N> }], m![{ Symbol<Shard<N>> }, { Symbol<P<V, N>> }]>;
        let use_pdma = const {
            assert!(N > 0);
            assert!(V::SIZE == P::<V, N>::SIZE * N);
            matches!(
                resolve_transfer(CONTEXT, TRANSFER, V::SIZE * D::BITS / 8),
                Transfer::Pdma
            )
        };
        // SAFETY: `V` splits evenly into `N` contiguous destination partitions.
        let source = unsafe {
            input
                .view()
                .reshape::<ChipMap<N>, m![{ O<N> }, { Symbol<P<V, N>> }]>()
        };
        let mut output: Exchanged<D, V, N> = HbmTensor::new();
        if use_pdma {
            source.to_hbm_view(&mut device.pdma, output.view_mut());
        } else {
            source.to_hbm_view(&mut device.tdma, output.view_mut());
        }
        // SAFETY: each destination chip holds `N` contiguous source segments in chip order.
        unsafe { output.reshape::<ChipMap<N>, m![V]>() }
    }
}

impl<
    D: MaterializableScalar,
    V: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const N: usize,
> crate::Module<HbmTensor<D, ChipMap<N>, m![V]>, PlainEnvArg, &mut ()> for AllToAll<Parallel<N>>
{
    type Output = HbmTensor<D, ChipMap<N>, m![V]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: HbmTensor<D, ChipMap<N>, m![V]>,
    ) -> HbmTensor<D, ChipMap<N>, m![V]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

/// Exchange `N` contiguous `S`-row blocks across chips so chip `dst` receives block `dst` from
/// every source chip in chip order.
impl<
    D: MaterializableScalar,
    S: AxisName,
    W: AxisName,
    const N: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<Rows<D, N, Pieces<S, N>, W>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for AllToAll<Parallel<N>>
{
    type Output = Rows<D, N, Pieces<S, N>, W>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: Self::Output,
    ) -> Self::Output {
        type Exchanged<D, S, W, const N: usize> =
            HbmTensor<D, m![{ O<N> }], m![{ Symbol<Shard<N>> }, S, W]>;
        let use_pdma = const {
            assert!(N > 0);
            matches!(
                resolve_transfer(
                    CONTEXT,
                    TRANSFER,
                    Pieces::<S, N>::SIZE * W::SIZE * D::BITS / 8
                ),
                Transfer::Pdma
            )
        };
        // SAFETY: `Pieces<S, N>` is `N` contiguous `S`-row blocks, one per destination chip.
        let source = unsafe { input.view().reshape::<ChipMap<N>, m![{ O<N> }, S, W]>() };
        let mut output: Exchanged<D, S, W, N> = HbmTensor::new();
        if use_pdma {
            source.to_hbm_view(&mut device.pdma, output.view_mut());
        } else {
            source.to_hbm_view(&mut device.tdma, output.view_mut());
        }
        // SAFETY: each destination chip holds `N` contiguous `S`-row source blocks in chip order.
        unsafe { output.reshape::<ChipMap<N>, m![{ Symbol<Pieces<S, N>> }, W]>() }
    }
}

impl<
    D: MaterializableScalar,
    S: AxisName,
    W: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const N: usize,
> crate::Module<Rows<D, N, Pieces<S, N>, W>, PlainEnvArg, &mut ()> for AllToAll<Parallel<N>>
{
    type Output = Rows<D, N, Pieces<S, N>, W>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: Rows<D, N, Pieces<S, N>, W>,
    ) -> Rows<D, N, Pieces<S, N>, W> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::ops::collective::CollectiveMap;
    use crate::ops::index::convert::Convert;
    use crate::schedule::generated::DmMoe;
    use furiosa_opt_core::{Method, is_legal_convert, is_legal_mapping};

    axes![Rows = 64, Hidden = 4096];

    type Ep4Rows = HbmTensor<bf16, ChipMap<4>, m![{ Symbol<Pieces<Rows, 4>> }, Hidden]>;
    type Ep4Vec = HbmTensor<bf16, ChipMap<4>, m![Hidden]>;
    type Ep4Map = CollectiveMap<ChipMap<4>, Rows, Hidden>;

    const TR_SMALL: Transfer = AllToAll::<Parallel<4>>::transfer(PCIE_THRESHOLD - 1);
    const TR_LARGE: Transfer = AllToAll::<Parallel<4>>::transfer(PCIE_THRESHOLD);

    /// `AllToAll` switches TDMA/PDMA at `PCIE_THRESHOLD` and composes over `Mapping` and `Method`.
    #[test]
    fn all_to_all_selects_transfer_and_typechecks_over_core() {
        assert!(is_legal_mapping::<Ep4Map>());
        assert!(is_legal_convert::<DmMoe, Ep4Map>(Transfer::Pdma));
        assert_eq!(TR_SMALL, Transfer::Tdma);
        assert_eq!(TR_LARGE, Transfer::Pdma);
        assert_eq!(
            AllToAll::<Parallel<4>>::context(PCIE_THRESHOLD - 1),
            Context::Tdma
        );
        assert_eq!(
            AllToAll::<Parallel<4>>::context(PCIE_THRESHOLD),
            Context::Pdma
        );

        let _check: fn(&mut Device, Ep4Rows, Ep4Vec) -> (Ep4Rows, Ep4Vec) = |device, rows, vec| {
            let op = AllToAll::<Parallel<4>>::default();
            let convert = Convert::<DmMoe, Ep4Map, { Transfer::Pdma }>::new();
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
