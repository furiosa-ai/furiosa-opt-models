//! Rows read from a table by their ids, and written into one.

pub use crate::kernels::embedding::{Ids, Vectors, embedding, embedding_at};
pub(crate) use crate::kernels::embedding::{Launch, embedding_live, reorder};

pub mod gather {
    pub(crate) use crate::kernels::embedding::gather::Span;
    pub use crate::kernels::embedding::gather::{
        Prefix, Read, RowStorage, embedding, embedding_heads, embedding_list, embedding_prefix,
        embedding_scratch, embedding_span, embedding_tile,
    };
}

pub mod scatter {
    pub(crate) use crate::kernels::embedding::scatter::{HiddenRows, Rows, scatter_rows};
    pub use crate::kernels::embedding::scatter::{
        RegisterShape, Run, Slots, scatter, scatter_chosen, scatter_code_tile, scatter_codes,
        scatter_live, scatter_live_pairs, scatter_pairs, scatter_prefix, scatter_spread,
        scatter_tile, slice_scatter, slice_scatter_chosen, slice_scatter_rows,
    };
}
