//! Explicit indexed HBM <-> DM transfers (`Gather`, `Scatter`) with prefix bounds and aliases.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::check_dm_bounds;
use super::map::SizeOf;
use crate::Op;
use crate::ops::method::{Tdma, TransferMethod};

/// Derives the gather/scatter domain from an SPM index's `(cluster, element)` placement.
pub trait PosDomain<Elem: M>: M {
    type Domain: M;
}

impl<const N: usize, Elem: M> PosDomain<Elem> for Broadcast<N> {
    type Domain = Elem;
}

impl<A: AxisName, Elem: M> PosDomain<Elem> for Symbol<A> {
    type Domain = Pair<Symbol<A>, Elem>;
}

impl<L: M, R: M, Elem: M> PosDomain<Elem> for Pair<L, R> {
    type Domain = Pair<Pair<L, R>, Elem>;
}

const fn check_indexed_bounds<D, X: M, N: M, Payload: M, IdxX: M, L: M, const SCATTER: bool>() {
    assert!(N::SIZE > 0 && Payload::SIZE > 0 && L::SIZE > 0);
    assert!(
        IdxX::SIZE == X::SIZE,
        "indexed transfer index chip count must match table chips"
    );
    assert!(
        !SCATTER || L::SIZE <= N::SIZE,
        "Scatter live width exceeds destination slot capacity"
    );
    let stride = Payload::SIZE * core::mem::size_of::<D>();
    assert!(
        stride > 0 && stride.is_multiple_of(4),
        "indexed payload stride must be 4-byte aligned"
    );
    assert!(
        matches!(N::SIZE.checked_mul(stride), Some(bytes) if bytes <= i32::MAX as usize),
        "indexed table byte extent exceeds signed 32-bit offset range"
    );
}

/// One indexed HBM -> DM gather by byte offsets (full or staged prefix) or SPM positions.
/// Every offset (including entries past `prefix`) must lie in `0..N * stride` (safe read padding).
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Gather<Dst, Method: TransferMethod = Tdma>(PhantomData<fn() -> (Dst, Method)>);

impl<Dst, Method: TransferMethod> Gather<Dst, Method> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Exact-width disjoint DM -> HBM scatter returning the updated HBM version (`alias [0, 0]`).
/// Every write offset must be unique, payload-aligned, and strictly in `0..N * stride`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Scatter<Dst, Method: TransferMethod = Tdma>(PhantomData<fn() -> (Dst, Method)>);

impl<Dst, Method: TransferMethod> Scatter<Dst, Method> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Byte-offset gather with explicit staged prefix bound (`usize`).
impl<'a, 'b, D, X, N, Payload, IdxX, L, C, S, E>
    Op<(
        &'a HbmTensor<D, X, Pair<N, Payload>>,
        &'b HbmTensor<i32, IdxX, L>,
        usize,
    )> for Gather<DmTensor<D, X, C, S, E>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    IdxX: M,
    L: M,
    C: M,
    S: M,
    E: M,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (table, offsets, prefix): (
            &'a HbmTensor<D, X, Pair<N, Payload>>,
            &'b HbmTensor<i32, IdxX, L>,
            usize,
        ),
    ) -> Self::Output {
        const { check_indexed_bounds::<D, X, N, Payload, IdxX, L, false>() };
        check_dm_bounds::<C, S>();
        assert!(
            prefix <= L::SIZE,
            "Gather sparse prefix {prefix} exceeds index domain {}",
            L::SIZE
        );
        table
            .gather::<N, Payload>()
            .by_byte_offsets::<L>(offsets)
            .sparse_prefix(prefix as i32)
            .to_dm(&mut device.tdma)
    }
}

/// Full-tile byte-offset gather.
impl<'a, 'b, D, X, N, Payload, IdxX, L, C, S, E>
    Op<(
        &'a HbmTensor<D, X, Pair<N, Payload>>,
        &'b HbmTensor<i32, IdxX, L>,
    )> for Gather<DmTensor<D, X, C, S, E>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    IdxX: M,
    L: M,
    C: M,
    S: M,
    E: M,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (table, offsets): (
            &'a HbmTensor<D, X, Pair<N, Payload>>,
            &'b HbmTensor<i32, IdxX, L>,
        ),
    ) -> Self::Output {
        const { check_indexed_bounds::<D, X, N, Payload, IdxX, L, false>() };
        check_dm_bounds::<C, S>();
        table
            .gather::<N, Payload>()
            .by_byte_offsets::<L>(offsets)
            .to_dm(&mut device.tdma)
    }
}

/// Bank gather indexed by unscaled SPM positions.
impl<'a, 'b, D, X, N, Payload, IdxX, IdxC, IdxPe, IdxE, C, S, E>
    Op<(
        &'a HbmTensor<D, X, Pair<N, Payload>>,
        &'b SpmTensor<i32, IdxX, IdxC, IdxPe, IdxE>,
    )> for Gather<DmTensor<D, X, C, S, E>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    IdxX: M,
    IdxC: PosDomain<IdxE>,
    IdxPe: M,
    IdxE: M,
    C: M,
    S: M,
    E: M,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (table, positions): (
            &'a HbmTensor<D, X, Pair<N, Payload>>,
            &'b SpmTensor<i32, IdxX, IdxC, IdxPe, IdxE>,
        ),
    ) -> Self::Output {
        const { check_indexed_bounds::<D, X, N, Payload, IdxX, IdxC::Domain, false>() };
        check_dm_bounds::<C, S>();
        table
            .gather::<N, Payload>()
            .by_positions::<IdxC::Domain>(positions)
            .to_dm(&mut device.tdma)
    }
}

/// Exact-tile byte-offset scatter into an owned HBM table, returning the fresh destination version.
impl<'a, 'b, D, X, N, Payload, C, S, E, IdxX, L>
    Op<(
        HbmTensor<D, X, Pair<N, Payload>>,
        &'a DmTensor<D, X, C, S, E>,
        &'b HbmTensor<i32, IdxX, L>,
    )> for Scatter<HbmTensor<D, X, Pair<N, Payload>>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    C: M,
    S: M,
    E: M,
    IdxX: M,
    L: M,
{
    type Output = HbmTensor<D, X, Pair<N, Payload>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, updates, offsets): (
            HbmTensor<D, X, Pair<N, Payload>>,
            &'a DmTensor<D, X, C, S, E>,
            &'b HbmTensor<i32, IdxX, L>,
        ),
    ) -> Self::Output {
        const { check_indexed_bounds::<D, X, N, Payload, IdxX, L, true>() };
        check_dm_bounds::<C, S>();
        dst.view_mut()
            .scatter::<N, Payload>()
            .by_byte_offsets::<L>(offsets.view())
            .from_dm_view(&mut device.tdma, updates.view());
        dst
    }
}

/// Indexed-slice byte-offset scatter selecting row `index % Outer::SIZE` from a 2D offset bank.
impl<'a, 'b, D, X, N, Payload, C, S, E, IdxX, Outer, L>
    Op<(
        HbmTensor<D, X, Pair<N, Payload>>,
        &'a DmTensor<D, X, C, S, E>,
        &'b HbmTensor<i32, IdxX, Pair<Outer, L>>,
        usize,
    )> for Scatter<HbmTensor<D, X, Pair<N, Payload>>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    C: M,
    S: M,
    E: M,
    IdxX: M,
    Outer: M + 'static,
    L: M,
{
    type Output = HbmTensor<D, X, Pair<N, Payload>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, updates, offsets, index): (
            HbmTensor<D, X, Pair<N, Payload>>,
            &'a DmTensor<D, X, C, S, E>,
            &'b HbmTensor<i32, IdxX, Pair<Outer, L>>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Outer::SIZE > 0,
                "Scatter offset bank outer axis must be non-empty"
            );
            check_indexed_bounds::<D, X, N, Payload, IdxX, L, true>();
        }
        check_dm_bounds::<C, S>();
        let row = index % Outer::SIZE;
        let offsets_row = offsets
            .view()
            .tile::<Outer, 1, m![1 # ({ Symbol<SizeOf<Outer>> }), { L }]>(row);
        dst.view_mut()
            .scatter::<N, Payload>()
            .by_byte_offsets(offsets_row)
            .from_dm_view(&mut device.tdma, updates.view());
        dst
    }
}

/// Exact-tile SPM-position scatter into an owned HBM table, returning the fresh destination version.
impl<'a, 'b, D, X, N, Payload, C, S, E, IdxX, IdxC, IdxPe, IdxE>
    Op<(
        HbmTensor<D, X, Pair<N, Payload>>,
        &'a DmTensor<D, X, C, S, E>,
        &'b SpmTensor<i32, IdxX, IdxC, IdxPe, IdxE>,
    )> for Scatter<HbmTensor<D, X, Pair<N, Payload>>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    N: M,
    Payload: M,
    C: M,
    S: M,
    E: M,
    IdxX: M,
    IdxC: PosDomain<IdxE>,
    IdxPe: M,
    IdxE: M,
{
    type Output = HbmTensor<D, X, Pair<N, Payload>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, updates, positions): (
            HbmTensor<D, X, Pair<N, Payload>>,
            &'a DmTensor<D, X, C, S, E>,
            &'b SpmTensor<i32, IdxX, IdxC, IdxPe, IdxE>,
        ),
    ) -> Self::Output {
        const { check_indexed_bounds::<D, X, N, Payload, IdxX, IdxC::Domain, true>() };
        check_dm_bounds::<C, S>();
        dst.view_mut()
            .scatter::<N, Payload>()
            .by_positions::<IdxC::Domain>(positions)
            .from_dm_view(&mut device.tdma, updates.view());
        dst
    }
}
