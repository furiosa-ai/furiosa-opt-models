//! Minimal leaf contract for NPU model modules: [`Module`], [`Op`], [`Begin`], five-level
//! [`Mapping`], execution [`Method`], and JSON-to-Rust schedule emission.

#![feature(adt_const_params)]
#![feature(negative_impls, with_negative_coherence)]
#![feature(proc_macro_hygiene, stmt_expr_attributes)]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(unreachable_pub)]

pub use convert::{AsDm, AsHbm, Convert, DmOf, HbmOf, is_legal_switch};
pub use mapping::{
    MAPPING_LEVELS, MAX_CLUSTER, MAX_SLICES, MAX_SLICES_PER_CLUSTER, MAX_SRAM_PAGES, Mapping,
    PAGE_BYTES, fits_sram, is_hbm, is_legal_convert, is_legal_mapping, same_mapping, slice_bytes,
    sram_pages,
};
pub use method::{Context, Method, PlainEnv, Quant, Quantization, Transfer, schema_json};
pub use module::{Begin, Module, Op};

mod convert;
pub mod emit;
mod mapping;
mod method;
mod module;
pub mod prelude {
    pub use furiosa_opt_std::prelude::{
        AxisName, Broadcast, Device, DmTensor, HbmTensor, Ident, Identity, M, Modulo, Padding,
        PaddingKind, Pair, Resize, Stride, Symbol, axes, bf16, f8e4m3, m,
    };
}
