//! Rows read from a table by their ids, and written into one.

pub use crate::kernels::embedding::{Ids, Vectors, gather_at, gather_ids};
pub(crate) use crate::kernels::embedding::{Launch, gather_launch, reorder};

pub mod gather {
    pub(crate) use crate::kernels::embedding::gather::Span;
    pub use crate::kernels::embedding::gather::{
        Prefix, Read, RowStorage, gather, gather_heads, gather_prefix, gather_scratch, gather_span,
        gather_storage, gather_tile,
    };
}

pub mod scatter {
    pub(crate) use crate::kernels::embedding::scatter::{HiddenRows, Rows, scatter_rows};
    pub use crate::kernels::embedding::scatter::{
        RegisterShape, Run, Slots, append_registers, scatter_code_tile, scatter_codes,
        scatter_live_pairs, scatter_pairs, scatter_tile, store, store_chosen, store_chosen_at,
        store_live, store_prefix, store_spread, store_tile,
    };
}
