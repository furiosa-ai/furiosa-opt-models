//! Five-level VISA tensor [`Mapping`] and pure hardware legality predicates.

use crate::Transfer;
use furiosa_opt_std::prelude::*;

/// Maximum clusters per chip.
pub const MAX_CLUSTER: usize = 2;
/// Maximum slices per cluster (4 PEs × 64 slices per PE).
pub const MAX_SLICES_PER_CLUSTER: usize = 256;
/// Maximum total slices per chip (`MAX_CLUSTER * MAX_SLICES_PER_CLUSTER`).
pub const MAX_SLICES: usize = 512;
/// Maximum 32 KiB SRAM pages per slice.
pub const MAX_SRAM_PAGES: usize = 16;
/// Bytes in one slice data-memory page (32 KiB).
pub const PAGE_BYTES: usize = 32 * 1024;
/// Canonical five-level associated type names of [`Mapping`].
pub const MAPPING_LEVELS: &[&str] = &["Sequence", "Chip", "Cluster", "Slice", "InSlice"];

/// Five-level VISA hardware placement of a tensor, with `Sequence` outside `Chip`.
///
/// HBM tensors carry no cluster or slice partition and use `Cluster = m![1]`,
/// `Slice = m![1]`, and `InSlice = Layout`.
pub trait Mapping {
    type Sequence: M;
    type Chip: M;
    type Cluster: M;
    type Slice: M;
    type InSlice: M;
}

impl<T: Scalar, Chip: M, Layout: M> Mapping for HbmTensor<T, Chip, Layout> {
    type Sequence = m![1];
    type Chip = Chip;
    type Cluster = m![1];
    type Slice = m![1];
    type InSlice = Layout;
}

impl<T: Scalar, Chip: M, Cluster: M, Slice: M, InSlice: M> Mapping
    for DmTensor<T, Chip, Cluster, Slice, InSlice>
{
    type Sequence = m![1];
    type Chip = Chip;
    type Cluster = Cluster;
    type Slice = Slice;
    type InSlice = InSlice;
}

impl<T: MaterializableScalar, Chip: M, Cluster: M, Slice: M, InSlice: M> Mapping
    for VrfTensor<T, Chip, Cluster, Slice, InSlice>
{
    type Sequence = m![1];
    type Chip = Chip;
    type Cluster = Cluster;
    type Slice = Slice;
    type InSlice = InSlice;
}

impl<T: Scalar, Chip: M, Cluster: M, Slice: M, Lane: M, Element: M> Mapping
    for TrfTensor<T, Chip, Cluster, Slice, Lane, Element>
{
    type Sequence = m![1];
    type Chip = Chip;
    type Cluster = Cluster;
    type Slice = Slice;
    type InSlice = m![{ Lane }, { Element }];
}

/// Returns whether `Map` represents an unpartitioned HBM placement (`Cluster = 1, Slice = 1`).
pub const fn is_hbm<Map: Mapping>() -> bool {
    Map::Cluster::SIZE == 1 && Map::Slice::SIZE == 1
}

/// Bytes held per slice by `Map` for elements of type `T`.
pub const fn slice_bytes<T, Map: Mapping>() -> usize {
    Map::InSlice::SIZE * size_of::<T>()
}

/// Number of 32 KiB SRAM pages required per slice by `Map` for elements of type `T` (`0` for HBM).
pub const fn sram_pages<T, Map: Mapping>() -> usize {
    if is_hbm::<Map>() {
        0
    } else {
        slice_bytes::<T, Map>().div_ceil(PAGE_BYTES)
    }
}

/// Returns whether `Map` satisfies Renegade hardware hierarchy bounds.
pub const fn is_legal_mapping<Map: Mapping>() -> bool {
    let slices = Map::Cluster::SIZE * Map::Slice::SIZE;
    Map::Sequence::SIZE >= 1
        && Map::Chip::SIZE >= 1
        && Map::Cluster::SIZE >= 1
        && Map::Cluster::SIZE <= MAX_CLUSTER
        && Map::Slice::SIZE >= 1
        && Map::Slice::SIZE <= MAX_SLICES_PER_CLUSTER
        && slices <= MAX_SLICES
        && Map::InSlice::SIZE >= 1
}

/// Returns whether `Map` satisfies both hierarchy bounds and per-slice SRAM page capacity for `T`.
pub const fn fits_sram<T, Map: Mapping>() -> bool {
    is_legal_mapping::<Map>() && sram_pages::<T, Map>() <= MAX_SRAM_PAGES
}

/// Returns whether `From` and `To` have identical sizes across all five hierarchy levels.
pub const fn same_mapping<From: Mapping, To: Mapping>() -> bool {
    From::Sequence::SIZE == To::Sequence::SIZE
        && From::Chip::SIZE == To::Chip::SIZE
        && From::Cluster::SIZE == To::Cluster::SIZE
        && From::Slice::SIZE == To::Slice::SIZE
        && From::InSlice::SIZE == To::InSlice::SIZE
}

/// Returns whether converting `From` into `To` over `transfer` is legal.
pub const fn is_legal_convert<From: Mapping, To: Mapping>(transfer: Transfer) -> bool {
    is_legal_mapping::<From>()
        && is_legal_mapping::<To>()
        && (same_mapping::<From, To>() || !matches!(transfer, Transfer::Noop))
        && (From::Chip::SIZE == To::Chip::SIZE || matches!(transfer, Transfer::Pdma))
}

#[cfg(test)]
mod tests {
    use super::*;

    axes![Rows = 64, Hidden = 1024];
    type HbmSingle = HbmTensor<bf16, m![1], m![Rows, Hidden]>;
    type HbmTp4 = HbmTensor<bf16, m![4], m![Rows, Hidden]>;
    type DmTile = DmTensor<bf16, m![1], m![2], m![256], m![Rows, Hidden / 256]>;
    type DmBadCluster = DmTensor<bf16, m![1], m![3], m![64], m![Rows]>;
    type DmBadSlice = DmTensor<bf16, m![1], m![2], m![512], m![Rows]>;

    /// Five-level tensor mappings satisfy hardware bounds and derive SRAM pages from InSlice.
    #[test]
    fn tensor_mappings_derive_sram_and_enforce_bounds() {
        assert!(is_hbm::<HbmSingle>() && !is_hbm::<DmTile>());
        assert_eq!(sram_pages::<bf16, HbmSingle>(), 0);
        assert_eq!(
            (slice_bytes::<bf16, DmTile>(), sram_pages::<bf16, DmTile>()),
            (512, 1)
        );
        assert!(fits_sram::<bf16, DmTile>() && is_legal_mapping::<HbmTp4>());
        assert!(!is_legal_mapping::<DmBadCluster>() && !is_legal_mapping::<DmBadSlice>());
    }

    /// Boundary conversion requires explicit transfers on change and PDMA across chip counts.
    #[test]
    fn convert_legality_checks_noop_and_cross_chip_rules() {
        assert!(is_legal_convert::<DmTile, DmTile>(Transfer::Noop));
        assert!(!is_legal_convert::<HbmSingle, DmTile>(Transfer::Noop));
        assert!(is_legal_convert::<HbmSingle, DmTile>(Transfer::Tdma));
        assert!(is_legal_convert::<HbmSingle, HbmTp4>(Transfer::Pdma));
        assert!(!is_legal_convert::<HbmSingle, HbmTp4>(Transfer::Tdma));
        assert!(!is_legal_convert::<DmBadCluster, DmTile>(Transfer::Tdma));
    }
}
