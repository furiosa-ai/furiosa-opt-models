//! The tiles an RMS norm's rows run in, budgeted against a slice's vector registers: the inverse
//! of each row of a tile, the gain, and what the preceding residual add still holds.

#![deny(clippy::arbitrary_source_item_ordering)]

use super::VRF;
use crate::schedule::algebra::{
    Engine, Mapping, MemoryLevel, Method, Quantization, SequenceMapping,
};
use furiosa_opt_std::prelude::M;

/// VRF bytes of one row's inverse: eight FP32 lanes.
const ROW: usize = 8 * 4;

/// VRF bytes the preceding residual add can still hold when a norm starts: one flit.
const OPERAND: usize = 32;

/// VRF bytes a pass with register operands keeps for its register cache.
const CACHE: usize = 1024;

const _: () = {
    assert!(mapping(64, MemoryLevel::Dm).is_legal());
    assert!(mapping(64, MemoryLevel::Hbm).is_legal());
    assert!(mapping(64, MemoryLevel::Trf).is_legal());
    assert!(mapping(64, MemoryLevel::Vrf).is_legal());
    assert!(!mapping(0, MemoryLevel::Dm).is_legal());
    assert!(matches!(method(Engine::Main).engine, Engine::Main));
    assert!(matches!(method(Engine::Sub).engine, Engine::Sub));
};

#[cfg(test)]
mod tests {
    use super::{mapping, method};
    use crate::schedule::algebra::{Engine, MemoryLevel, Quantization};

    /// Normalization mappings honor memory tier placement and reject zero tile rows.
    #[test]
    fn mapping_checks_memory_tier_and_tile_rows() {
        for memory in MemoryLevel::ALL {
            let valid = mapping(64, memory);
            assert!(valid.is_legal());
            assert_eq!(valid.memory, memory);
            assert_eq!(valid.sequence.tile_rows, 64);
            assert!(!mapping(0, memory).is_legal());
        }
        assert_eq!(mapping(64, MemoryLevel::Hbm).sram_pages, 0);
        assert!(mapping(64, MemoryLevel::Dm).sram_pages > 0);
    }

    /// Normalization methods support both Main and Sub engine execution.
    #[test]
    fn method_supports_main_and_sub_engines() {
        let main = method(Engine::Main);
        assert_eq!(main.engine, Engine::Main);
        assert_eq!(main.quantization, Quantization::Bf16);

        let sub = method(Engine::Sub);
        assert_eq!(sub.engine, Engine::Sub);
        assert_eq!(sub.quantization, Quantization::Bf16);
    }

    /// Normalization rejects DMA engines.
    #[test]
    #[should_panic(expected = "normalization executes on Main or Sub")]
    fn method_rejects_dma_engine() {
        let _ = method(Engine::Tdma);
    }
}

/// Rows per tile when tiles alternate, so two inverses fit beside the gain of `E` features and
/// the operand.
pub(crate) const fn capacity<E: M>() -> usize {
    (VRF - OPERAND - E::SIZE * 4) / (2 * ROW)
}

/// Full tiles of `T` rows before the last one; none when a single inverse holds every row.
pub(crate) const fn whole<T: M, E: M>() -> usize {
    if OPERAND + E::SIZE * 4 + T::SIZE * ROW <= VRF {
        0
    } else {
        (T::SIZE - 1) / capacity::<E>()
    }
}

/// Rows of the last tile, the only one that may be partial.
pub(crate) const fn last<T: M, E: M>() -> usize {
    T::SIZE - whole::<T, E>() * capacity::<E>()
}

/// Slices a row of `width` features spans in a norm over HBM rows that keeps `vectors` feature
/// vectors and two row scalars in registers: the fewest, four or more, of whole 16-feature packets.
pub(crate) const fn parts(width: usize, vectors: usize) -> usize {
    let mut parts = 4;
    while !width.is_multiple_of(16 * parts) || vectors * width / parts * 4 + 2 * ROW + CACHE > VRF {
        parts *= 2;
        assert!(parts <= 64, "no part of the row fits the vector registers");
    }
    parts
}

pub(crate) const fn mapping(tile_rows: u16, memory: MemoryLevel) -> Mapping {
    let sram_pages = match memory {
        MemoryLevel::Dm => 2,
        MemoryLevel::Hbm | MemoryLevel::Trf | MemoryLevel::Vrf => 0,
    };
    Mapping {
        memory,
        chip: 1,
        cluster: Mapping::MAX_CLUSTER,
        pe: Mapping::MAX_PE,
        slice_factor: Mapping::MAX_SLICE_FACTOR,
        sequence: SequenceMapping {
            tile_rows,
            depth: 1,
        },
        sram_pages,
    }
}

pub(crate) const fn method(engine: Engine) -> Method {
    assert!(
        matches!(engine, Engine::Main | Engine::Sub),
        "normalization executes on Main or Sub"
    );
    Method {
        engine,
        quantization: Quantization::Bf16,
    }
}
