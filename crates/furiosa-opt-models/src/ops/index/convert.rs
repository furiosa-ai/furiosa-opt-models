//! Typed boundary conversion over five-level [`Mapping`] and [`Transfer`].

use crate::Op;
use crate::schedule::algebra::{Mapping, Transfer, is_legal_convert};
use furiosa_opt_core::{AsDm, AsHbm, Convert as CoreConvert, DmOf, HbmOf};
use furiosa_opt_std::prelude::{Device, DeviceSend, MaterializableScalar};
use std::marker::PhantomData;

/// Maximum slice span of a single intra-DMN switch broadcast ring.
pub const DMN_MAX_SLICES: u16 = 128;

/// Byte alignment required for per-slice HBM scatter/repack transfers.
pub const SCATTER_ALIGN_BYTES: usize = 256;

/// Typed boundary conversion from [`Mapping`] `From` into `To` over `TRANSFER`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend)]
pub struct Convert<From: Mapping, To: Mapping, const TRANSFER: Transfer>(PhantomData<(From, To)>);

impl<From: Mapping, To: Mapping, const TRANSFER: Transfer> Convert<From, To, TRANSFER> {
    /// Constructs a zero-sized boundary conversion checked at compile time.
    pub const fn new() -> Self {
        const {
            assert!(
                is_legal_convert::<From, To>(TRANSFER),
                "illegal Mapping conversion for the selected Transfer"
            );
        }
        Self(PhantomData)
    }

    /// Returns whether converting `From` into `To` over `TRANSFER` satisfies boundary rules.
    pub const fn is_legal() -> bool {
        legal_boundary::<From, To>(TRANSFER)
    }

    /// Stages an HBM tensor in `From` into a DM tensor in `To` via TDMA.
    pub fn to_dm<I>(device: &mut Device, input: I) -> DmOf<I::Scalar, To>
    where
        From: Mapping<Chip = To::Chip>,
        I: AsHbm<From::Chip, From::InSlice>,
    {
        CoreConvert::<From, To, TRANSFER>::to_dm(device, input)
    }

    /// Commits a DM tensor in `From` into an HBM tensor in `To` via TDMA.
    pub fn to_hbm<I>(device: &mut Device, input: I) -> HbmOf<I::Scalar, To>
    where
        From: Mapping<Chip = To::Chip>,
        I: AsDm<From::Chip, From::Cluster, From::Slice, From::InSlice>,
    {
        CoreConvert::<From, To, TRANSFER>::to_hbm(device, input)
    }

    /// Repartitions a DM tensor from `From` into `To` via TDMA, Switch, or PDMA.
    pub fn repartition<I>(device: &mut Device, input: I) -> DmOf<I::Scalar, To>
    where
        I: AsDm<From::Chip, From::Cluster, From::Slice, From::InSlice>,
    {
        CoreConvert::<From, To, TRANSFER>::repartition(device, input)
    }

    /// Repacks an HBM tensor from `From` into `To` via TDMA or PDMA.
    pub fn repack<I>(device: &mut Device, input: I) -> HbmOf<I::Scalar, To>
    where
        From: Mapping<Chip = To::Chip>,
        I: AsHbm<From::Chip, From::InSlice>,
        I::Scalar: MaterializableScalar,
    {
        CoreConvert::<From, To, TRANSFER>::repack(device, input)
    }
}

impl<From: Mapping, To: Mapping, const TRANSFER: Transfer> Default for Convert<From, To, TRANSFER> {
    fn default() -> Self {
        Self::new()
    }
}

impl<From: Mapping, To: Mapping, const TRANSFER: Transfer, T> Op<T>
    for Convert<From, To, TRANSFER>
{
    type Output = T;

    #[inline(always)]
    fn forward(&self, _: &mut Device, input: T) -> T {
        const {
            assert!(
                is_legal_convert::<From, To>(TRANSFER),
                "illegal Mapping conversion for the selected Transfer"
            );
        }
        input
    }
}

/// Returns whether converting `From` into `To` over `transfer` satisfies boundary rules.
pub const fn legal_boundary<From: Mapping, To: Mapping>(transfer: Transfer) -> bool {
    is_legal_convert::<From, To>(transfer)
}

/// Returns whether an intra-DMN switch ring of `(slice1, slice0)` stays within [`DMN_MAX_SLICES`].
pub const fn legal_switch_ring(slice1: u16, slice0: u16) -> bool {
    slice1 > 0
        && slice0 > 0
        && matches!(slice1.checked_mul(slice0), Some(span) if span <= DMN_MAX_SLICES)
}

/// Returns whether an HBM repack slice satisfies alignment and replication bounds.
pub const fn legal_hbm_repack(slice_bytes: usize, repl_factor: u8) -> bool {
    slice_bytes > 0 && slice_bytes.is_multiple_of(SCATTER_ALIGN_BYTES) && repl_factor < 4
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::schedule::algebra::{Context, Method};
    use furiosa_opt_std::prelude::*;

    axes![Rows = 64, Hidden = 1024];

    type Dm1 = DmTensor<bf16, m![1], m![2], m![256], m![Rows, Hidden / 256]>;
    type Hbm1 = HbmTensor<bf16, m![1], m![Rows, Hidden]>;
    type Hbm4 = HbmTensor<bf16, m![4], m![Rows, Hidden]>;
    type DmIllegal = DmTensor<bf16, m![1], m![3], m![64], m![Rows]>;

    const _: () = {
        assert!(legal_boundary::<Dm1, Dm1>(Transfer::Noop));
        assert!(!legal_boundary::<Hbm1, Dm1>(Transfer::Noop));
        assert!(legal_boundary::<Hbm1, Dm1>(Transfer::Tdma));
        assert!(legal_boundary::<Hbm1, Hbm4>(Transfer::Pdma));
        assert!(!legal_boundary::<Hbm1, Hbm4>(Transfer::Tdma));
        assert!(legal_switch_ring(32, 4));
        assert!(!legal_switch_ring(32, 5));
        assert!(legal_hbm_repack(SCATTER_ALIGN_BYTES, 1));
        assert!(!legal_hbm_repack(SCATTER_ALIGN_BYTES, 4));
    };

    /// Cross-chip boundaries require PDMA, differing mappings forbid Noop, and illegal endpoints fail.
    #[test]
    fn boundary_legality_enforces_noop_and_cross_chip_rules() {
        assert!(Convert::<Dm1, Dm1, { Transfer::Noop }>::is_legal());
        assert!(!legal_boundary::<Hbm1, Dm1>(Transfer::Noop));
        assert!(Convert::<Hbm1, Dm1, { Transfer::Tdma }>::is_legal());
        assert!(Convert::<Hbm1, Dm1, { Transfer::Switch }>::is_legal());
        assert!(Convert::<Hbm1, Dm1, { Transfer::Hbm }>::is_legal());
        assert!(Convert::<Hbm1, Dm1, { Transfer::Pdma }>::is_legal());

        assert!(Convert::<Hbm1, Hbm4, { Transfer::Pdma }>::is_legal());
        assert!(!legal_boundary::<Hbm1, Hbm4>(Transfer::Tdma));
        assert!(!legal_boundary::<Hbm1, Hbm4>(Transfer::Switch));
        assert!(!legal_boundary::<Hbm1, Hbm4>(Transfer::Hbm));
        assert!(!legal_boundary::<Hbm1, Hbm4>(Transfer::Noop));

        assert!(!legal_boundary::<DmIllegal, Dm1>(Transfer::Tdma));
        assert!(!legal_boundary::<Dm1, DmIllegal>(Transfer::Tdma));

        let _module_check: fn(&mut Device, &Convert<Hbm1, Dm1, { Transfer::Tdma }>, i32) -> i32 =
            |device, convert, x| {
                Module::forward(
                    convert,
                    device,
                    Method::<{ Context::Tdma }, { Transfer::Tdma }>,
                    &mut (),
                    x,
                )
            };
    }

    /// Switch rings must span positive non-overflowing slice counts within the 128-slice DMN limit.
    #[test]
    fn switch_ring_enforces_dmn_slice_limit() {
        assert_eq!(DMN_MAX_SLICES, 128);
        assert!(legal_switch_ring(32, 4));
        assert!(legal_switch_ring(16, 8));
        assert!(legal_switch_ring(1, 128));
        assert!(legal_switch_ring(128, 1));
        assert!(!legal_switch_ring(0, 4));
        assert!(!legal_switch_ring(32, 0));
        assert!(!legal_switch_ring(32, 5));
        assert!(!legal_switch_ring(129, 1));
        assert!(!legal_switch_ring(u16::MAX, 2));
    }

    /// HBM repack requires positive 256-byte aligned slices and replication factor below 4.
    #[test]
    fn hbm_repack_enforces_alignment_and_replication_limit() {
        assert_eq!(SCATTER_ALIGN_BYTES, 256);
        assert!(legal_hbm_repack(256, 0));
        assert!(legal_hbm_repack(256, 1));
        assert!(legal_hbm_repack(512, 3));
        assert!(!legal_hbm_repack(0, 1));
        assert!(!legal_hbm_repack(128, 1));
        assert!(!legal_hbm_repack(384, 1));
        assert!(!legal_hbm_repack(256, 4));
    }
}
