//! Values that specialize attention, today's choices: how a decode attends each row's history,
//! and the capacities a decode launch's work items are compiled for; a launch's counts only bound
//! its loops within them.

#![deny(clippy::arbitrary_source_item_ordering)]

use std::marker::ConstParamTy;

use crate::schedule::algebra::{
    Engine, Mapping, MemoryLevel, Method, Quantization, SequenceMapping,
};
use furiosa_opt_std::prelude::AxisName;

/// How a decode call of a model is compiled today, by the model's size: the rows of a call, the
/// history each row attends, and the envelope one launch of the catalog model is compiled for.
pub trait Decode {
    /// The rows a call runs at most when each attends its whole history as a work item.
    type Rows: AxisName;
    /// The 512-key windows of history a row attends at most: the context the model is compiled
    /// for.
    type Windows: AxisName;
    /// The rows of a launch; a runtime count of them is live.
    type Capacity: AxisName;
    /// The rows attention reads and writes: a chunk's last query tile reaches up to one tile past
    /// the launch's rows.
    type Reach: AxisName;
    /// The prompt chunks of a launch.
    type Sequences: AxisName;
    /// The rotary tiles of a launch's rows.
    type Slots: AxisName;
}

/// The bidirectional flash kernel's mass channels and running-maximum update.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy)]
pub enum Flash {
    /// Sixteen mass channels and staged running-maximum updates.
    Standard,
    /// Eight mass channels and a single-pass running-maximum update.
    SinglePass,
}

/// How a decode attends each row's history in the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy)]
pub enum Strategy {
    /// Over the windows its call's device preparation pages, each window split into shards whose
    /// softmax parts merge.
    Windows,
    /// As the work items its call's host plans, over the whole history.
    Items,
}

/// Waves of each domain of a decode launch's items.
pub const WAVES: usize = 128;

/// Wide waves of a launch whose 64 rows may each attend the whole 40,960-key history: three wide
/// items of one wave a row.
pub const HISTORY_WAVES: usize = 192;

/// Wide item slots, each an item's f32 output and log-sum-exp a merge reads.
pub const SLOTS: usize = 2048;

/// Wide rows a launch holds, each a merge job.
pub const DECODES: usize = 1024;

/// Items a merge combines into one row.
pub const INPUTS: usize = 64;

const _: () = {
    assert!(mapping(32, 1, Mapping::MAX_SRAM_PAGES).is_legal());
    assert!(mapping(64, SequenceMapping::MAX_DEPTH, 8).is_legal());
    assert!(!mapping(0, 1, 8).is_legal());
    assert!(!mapping(32, 0, 8).is_legal());
    assert!(!mapping(32, SequenceMapping::MAX_DEPTH + 1, 8).is_legal());
    assert!(!mapping(32, 1, Mapping::MAX_SRAM_PAGES + 1).is_legal());
    assert!(matches!(
        method(Engine::Main, Quantization::Bf16).engine,
        Engine::Main
    ));
};

#[cfg(test)]
mod tests {
    use super::{mapping, method};
    use crate::schedule::algebra::{Engine, Mapping, MemoryLevel, Quantization, SequenceMapping};

    /// Attention mappings accept valid DM tilings and reject zero rows, depth overflow, and SRAM overflow.
    #[test]
    fn mapping_checks_sequence_and_sram_bounds() {
        let valid = mapping(32, 2, Mapping::MAX_SRAM_PAGES);
        assert!(valid.is_legal());
        assert_eq!(valid.memory, MemoryLevel::Dm);
        assert_eq!(valid.chip, 1);
        assert_eq!(valid.cluster, Mapping::MAX_CLUSTER);
        assert_eq!(valid.pe, Mapping::MAX_PE);
        assert_eq!(valid.slice_factor, Mapping::MAX_SLICE_FACTOR);
        assert_eq!(
            valid.sequence,
            SequenceMapping {
                tile_rows: 32,
                depth: 2,
            }
        );
        assert_eq!(valid.sram_pages, Mapping::MAX_SRAM_PAGES);

        assert!(mapping(64, SequenceMapping::MAX_DEPTH, 0).is_legal());
        assert!(!mapping(0, 1, 8).is_legal());
        assert!(!mapping(32, 0, 8).is_legal());
        assert!(!mapping(32, SequenceMapping::MAX_DEPTH + 1, 8).is_legal());
        assert!(!mapping(32, 1, Mapping::MAX_SRAM_PAGES + 1).is_legal());
    }

    /// Attention methods preserve the selected execution engine and numerical quantization.
    #[test]
    fn method_records_engine_and_quantization() {
        let main_bf16 = method(Engine::Main, Quantization::Bf16);
        assert_eq!(main_bf16.engine, Engine::Main);
        assert_eq!(main_bf16.quantization, Quantization::Bf16);

        let sub_fp8 = method(Engine::Sub, Quantization::Fp8);
        assert_eq!(sub_fp8.engine, Engine::Sub);
        assert_eq!(sub_fp8.quantization, Quantization::Fp8);
    }
}

pub(crate) const fn mapping(tile_rows: u16, depth: u8, sram_pages: u8) -> Mapping {
    Mapping {
        memory: MemoryLevel::Dm,
        chip: 1,
        cluster: Mapping::MAX_CLUSTER,
        pe: Mapping::MAX_PE,
        slice_factor: Mapping::MAX_SLICE_FACTOR,
        sequence: SequenceMapping { tile_rows, depth },
        sram_pages,
    }
}

pub(crate) const fn method(engine: Engine, quantization: Quantization) -> Method {
    Method {
        engine,
        quantization,
    }
}
