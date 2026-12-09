//! Boundary conversion legality over [`crate::schedule::algebra`].

use crate::schedule::algebra::{Mapping, MemoryLevel, SequenceMapping, Transfer, is_legal_convert};

/// Maximum slice span of a single intra-DMN switch broadcast ring.
pub(crate) const DMN_MAX_SLICES: u16 = 128;

/// Byte alignment required for per-slice HBM scatter/repack transfers.
pub(crate) const SCATTER_ALIGN_BYTES: usize = 256;

const _: () = {
    let dm1 = Mapping {
        memory: MemoryLevel::Dm,
        chip: 1,
        cluster: Mapping::MAX_CLUSTER,
        pe: Mapping::MAX_PE,
        slice_factor: Mapping::MAX_SLICE_FACTOR,
        sequence: SequenceMapping {
            tile_rows: 64,
            depth: 1,
        },
        sram_pages: 8,
    };
    let hbm1 = Mapping {
        memory: MemoryLevel::Hbm,
        sram_pages: 0,
        ..dm1
    };
    let hbm4 = Mapping { chip: 4, ..hbm1 };
    assert!(legal_boundary(dm1, dm1, Transfer::Noop));
    assert!(!legal_boundary(hbm1, dm1, Transfer::Noop));
    assert!(legal_boundary(hbm1, dm1, Transfer::Tdma));
    assert!(legal_boundary(hbm1, hbm4, Transfer::Pdma));
    assert!(!legal_boundary(hbm1, hbm4, Transfer::Tdma));
    assert!(legal_switch_ring(32, 4));
    assert!(!legal_switch_ring(32, 5));
    assert!(legal_hbm_repack(SCATTER_ALIGN_BYTES, 1));
    assert!(!legal_hbm_repack(SCATTER_ALIGN_BYTES, 4));
};

/// Returns whether converting `from` into `to` over `transfer` satisfies boundary rules.
pub(crate) const fn legal_boundary(from: Mapping, to: Mapping, transfer: Transfer) -> bool {
    is_legal_convert(from, to, transfer)
        && (from.chip == to.chip || matches!(transfer, Transfer::Pdma))
}

/// Returns whether an intra-DMN switch ring of `(slice1, slice0)` stays within [`DMN_MAX_SLICES`].
pub(crate) const fn legal_switch_ring(slice1: u16, slice0: u16) -> bool {
    slice1 > 0
        && slice0 > 0
        && matches!(slice1.checked_mul(slice0), Some(span) if span <= DMN_MAX_SLICES)
}

/// Returns whether an HBM repack slice satisfies alignment and replication bounds.
pub(crate) const fn legal_hbm_repack(slice_bytes: usize, repl_factor: u8) -> bool {
    slice_bytes > 0 && slice_bytes.is_multiple_of(SCATTER_ALIGN_BYTES) && repl_factor < 4
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::algebra::{Mapping, MemoryLevel, SequenceMapping, Transfer};

    const fn dm_mapping(chip: u8, sram_pages: u8) -> Mapping {
        Mapping {
            memory: MemoryLevel::Dm,
            chip,
            cluster: Mapping::MAX_CLUSTER,
            pe: Mapping::MAX_PE,
            slice_factor: Mapping::MAX_SLICE_FACTOR,
            sequence: SequenceMapping {
                tile_rows: 64,
                depth: 1,
            },
            sram_pages,
        }
    }

    const fn hbm_mapping(chip: u8) -> Mapping {
        Mapping {
            memory: MemoryLevel::Hbm,
            chip,
            cluster: Mapping::MAX_CLUSTER,
            pe: Mapping::MAX_PE,
            slice_factor: Mapping::MAX_SLICE_FACTOR,
            sequence: SequenceMapping {
                tile_rows: 64,
                depth: 1,
            },
            sram_pages: 0,
        }
    }

    /// Cross-chip boundaries require PDMA, differing mappings forbid Noop, and illegal endpoints fail.
    #[test]
    fn boundary_legality_enforces_noop_and_cross_chip_rules() {
        let dm1 = dm_mapping(1, 8);
        let hbm1 = hbm_mapping(1);
        let hbm4 = hbm_mapping(4);
        let illegal = dm_mapping(1, Mapping::MAX_SRAM_PAGES + 1);

        assert!(legal_boundary(dm1, dm1, Transfer::Noop));
        assert!(!legal_boundary(hbm1, dm1, Transfer::Noop));
        assert!(legal_boundary(hbm1, dm1, Transfer::Tdma));
        assert!(legal_boundary(hbm1, dm1, Transfer::Switch));
        assert!(legal_boundary(hbm1, dm1, Transfer::Hbm));
        assert!(legal_boundary(hbm1, dm1, Transfer::Pdma));

        assert!(legal_boundary(hbm1, hbm4, Transfer::Pdma));
        assert!(!legal_boundary(hbm1, hbm4, Transfer::Tdma));
        assert!(!legal_boundary(hbm1, hbm4, Transfer::Switch));
        assert!(!legal_boundary(hbm1, hbm4, Transfer::Hbm));
        assert!(!legal_boundary(hbm1, hbm4, Transfer::Noop));

        assert!(!legal_boundary(illegal, dm1, Transfer::Tdma));
        assert!(!legal_boundary(dm1, illegal, Transfer::Tdma));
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
