//! Minimal two-concept schedule core re-exported from [`furiosa_opt_core`].

pub use furiosa_opt_core::{
    Context, MAPPING_LEVELS, MAX_CLUSTER, MAX_SLICES, MAX_SLICES_PER_CLUSTER, MAX_SRAM_PAGES,
    Mapping, Method, PAGE_BYTES, PlainEnv, Quant, Quantization, Transfer, fits_sram, is_hbm,
    is_legal_convert, is_legal_mapping, same_mapping, schema_json, slice_bytes, sram_pages,
};
