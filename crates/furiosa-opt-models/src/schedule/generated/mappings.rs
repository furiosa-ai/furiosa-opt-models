//! Canonical hardware [`Mapping`] and [`Method`] constants shared by generated schedules.

use super::super::algebra::{
    Engine, Mapping, MemoryLevel, Method, Quantization, SequenceMapping, Transfer, is_legal_convert,
};
use super::super::bridge::{Scheduled, TransferStep};
use super::super::tagless::{Convert, Schedule};
use crate::Module;
use crate::modules::residual::hyper;
use crate::ops::collective;
use crate::ops::convolution::windowed;
use crate::ops::linear::grouped_moe;
use crate::ops::normalization::sandwich;
use crate::ops::pointwise::snake;
use crate::ops::recurrent::gated_delta;

pub const M_HBM_IO: Mapping = Mapping {
    memory: MemoryLevel::Hbm,
    chip: 1,
    cluster: 1,
    pe: 4,
    slice_factor: 32,
    sequence: SequenceMapping {
        tile_rows: 64,
        depth: 1,
    },
    sram_pages: 0,
};

pub const M_DM_ACT: Mapping = Mapping {
    memory: MemoryLevel::Dm,
    chip: 1,
    cluster: 2,
    pe: 4,
    slice_factor: 32,
    sequence: SequenceMapping {
        tile_rows: 64,
        depth: 2,
    },
    sram_pages: 6,
};

pub const M_TRF_PROJ: Mapping = Mapping {
    memory: MemoryLevel::Trf,
    chip: 1,
    cluster: 2,
    pe: 4,
    slice_factor: 64,
    sequence: SequenceMapping {
        tile_rows: 64,
        depth: 2,
    },
    sram_pages: 8,
};

pub const M_DM_ATTN: Mapping = Mapping {
    memory: MemoryLevel::Dm,
    chip: 1,
    cluster: 2,
    pe: 4,
    slice_factor: 16,
    sequence: SequenceMapping {
        tile_rows: 64,
        depth: 2,
    },
    sram_pages: 4,
};

pub const M_DM_MOE: Mapping = Mapping {
    memory: MemoryLevel::Dm,
    chip: 4,
    cluster: 2,
    pe: 4,
    slice_factor: 32,
    sequence: SequenceMapping {
        tile_rows: 64,
        depth: 2,
    },
    sram_pages: 8,
};

pub const M_DM_DIFF: Mapping = Mapping {
    memory: MemoryLevel::Dm,
    chip: 1,
    cluster: 2,
    pe: 4,
    slice_factor: 32,
    sequence: SequenceMapping {
        tile_rows: 128,
        depth: 2,
    },
    sram_pages: 10,
};

pub const M_TRF_NVFP4: Mapping = Mapping {
    memory: MemoryLevel::Trf,
    chip: 1,
    cluster: 2,
    pe: 4,
    slice_factor: 64,
    sequence: SequenceMapping {
        tile_rows: 128,
        depth: 3,
    },
    sram_pages: 6,
};

pub const M_SANDWICH: Mapping = sandwich::mapping(64, MemoryLevel::Dm);
pub const M_SNAKE: Mapping = snake::mapping(64, MemoryLevel::Dm);
pub const M_CONV: Mapping = windowed::mapping(64, MemoryLevel::Dm);
pub const M_GDN: Mapping = gated_delta::mapping(32, 1);
pub const M_HYPER: Mapping = hyper::mapping(64, 1);
pub const M_MOE_TP2: Mapping = grouped_moe::mapping(64, 2);
pub const M_MOE_TP4: Mapping = grouped_moe::mapping(64, 4);
pub const M_HBM_TP2: Mapping = collective::mapping(2, 64);
pub const M_HBM_TP4: Mapping = collective::mapping(4, 64);

pub const MAIN_BF16: Method = Method {
    engine: Engine::Main,
    quantization: Quantization::Bf16,
};

pub const MAIN_FP8: Method = Method {
    engine: Engine::Main,
    quantization: Quantization::Fp8,
};

pub const MAIN_NVFP4: Method = Method {
    engine: Engine::Main,
    quantization: Quantization::Nvfp4,
};

pub const SUB_BF16: Method = Method {
    engine: Engine::Sub,
    quantization: Quantization::Bf16,
};

pub const PDMA_BF16: Method = Method {
    engine: Engine::Pdma,
    quantization: Quantization::Bf16,
};

const _: () = {
    assert!(M_HBM_IO.is_legal());
    assert!(M_DM_ACT.is_legal());
    assert!(M_TRF_PROJ.is_legal());
    assert!(M_DM_ATTN.is_legal());
    assert!(M_DM_MOE.is_legal());
    assert!(M_DM_DIFF.is_legal());
    assert!(M_TRF_NVFP4.is_legal());
    assert!(M_SANDWICH.is_legal());
    assert!(M_SNAKE.is_legal());
    assert!(M_CONV.is_legal());
    assert!(M_GDN.is_legal());
    assert!(M_HYPER.is_legal());
    assert!(M_MOE_TP2.is_legal());
    assert!(M_MOE_TP4.is_legal());
    assert!(M_HBM_TP2.is_legal());
    assert!(M_HBM_TP4.is_legal());
    assert!(is_legal_convert(M_TRF_PROJ, M_DM_ATTN, Transfer::Switch));
    assert!(is_legal_convert(M_DM_ATTN, M_DM_ACT, Transfer::Switch));
    assert!(is_legal_convert(M_DM_ACT, M_DM_MOE, Transfer::Pdma));
    assert!(is_legal_convert(M_DM_ACT, M_HBM_IO, Transfer::Tdma));
    assert!(is_legal_convert(M_TRF_NVFP4, M_DM_ACT, Transfer::Switch));
    assert!(is_legal_convert(M_CONV, M_SNAKE, Transfer::Switch));
    assert!(is_legal_convert(M_GDN, M_DM_ATTN, Transfer::Switch));
    assert!(is_legal_convert(M_GDN, M_HYPER, Transfer::Switch));
    assert!(is_legal_convert(M_GDN, M_MOE_TP2, Transfer::Pdma));
    assert!(is_legal_convert(M_HYPER, M_MOE_TP4, Transfer::Pdma));
    assert!(is_legal_convert(M_DM_ATTN, M_MOE_TP4, Transfer::Pdma));
    assert!(is_legal_convert(M_MOE_TP2, M_HBM_TP2, Transfer::Pdma));
    assert!(is_legal_convert(M_MOE_TP4, M_HBM_TP4, Transfer::Pdma));
    assert!(is_legal_convert(M_HBM_TP2, M_HBM_IO, Transfer::Pdma));
    assert!(is_legal_convert(M_HBM_TP4, M_HBM_IO, Transfer::Pdma));
};

/// Stateless single-operand module step executed inside [`Scheduled`] or [`TransferStep`].
pub trait Step<H> = for<'s> Module<H, (), &'s mut (), Output = H>;

#[inline(always)]
pub(super) fn op<
    const NAME: &'static str,
    const MAP: Mapping,
    const MET: Method,
    S: Schedule,
    H,
>(
    s: &mut S,
    x: S::Val<H>,
    m: &impl Step<H>,
) -> S::Val<H> {
    s.run(&Scheduled::<_, NAME, MAP, MET>::new(m), x)
}

#[inline(always)]
pub(super) fn xfer<const TO: Mapping, const TR: Transfer, S: Schedule, H>(
    s: &mut S,
    x: S::Val<H>,
    m: &impl Step<H>,
) -> S::Val<H> {
    s.run(&TransferStep::<_, TO, TR>::new(m), x)
}

#[inline(always)]
pub(super) fn conv<const TO: Mapping, const TR: Transfer, S: Schedule, H>(
    s: &mut S,
    x: S::Val<H>,
) -> S::Val<H> {
    s.run(&Convert::<H, TO, TR>::new(), x)
}
