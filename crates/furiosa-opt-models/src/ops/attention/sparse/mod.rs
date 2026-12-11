//! Sparse Top-K index selection and unified paged multi-head latent attention leaves.

pub use attend::{
    DenseHistory, HistorySource, LatentQuery, LocalWindow, OnlineState, PagedGqa, PagedGqaBlocks,
    PagedLatent, RowQuery, SparseAttendMap, SparseHistory, SparseLatentAttend, WindowOnly,
};
pub use batched::{
    AttnOutFp8, BatchedIndexSelect, BatchedSparseLatentAttend, BlockOffsets, IndexBlockOffsets,
    IndexCandKvPages, IndexCandOffsets, IndexPageOffsets, IndexQueryFp8, IndexScores32Bf16,
    IndexScores256Bf16, IndexScoresBf16, IndexSuper256Offsets, IndexTail32Offsets,
    PageBlockOffsets, PagedKey4, PagedKey4Blocks, PagedKey4Blocks256, PagedKey4SuperBlocks,
    PagedLatentBlocks, PagedLatentFp8, QueryFp8,
};
pub use index::{
    BlockIndexTable, BlockSelection, IndexMap, IndexQuery, IndexSelect, IndexTable, PagedKeyBlocks,
    PagedKeys, Selection, TopK, TopKBlocks,
};

pub mod attend;
pub mod batched;
pub mod index;

#[cfg(test)]
mod tests {
    use super::SparseLatentAttend;
    use super::attend::{
        DenseHistory, LatentQuery, LocalWindow, PagedLatent, SparseAttendMap, SparseHistory,
        WindowOnly,
    };
    use super::index::{IndexMap, IndexQuery, IndexSelect, IndexTable, PagedKeys, Selection};
    use crate::Module;
    use crate::ops::index::convert::Convert;
    use crate::tensor::parallel::Chip;
    use crate::tensor::scalar::F32;
    use furiosa_opt_core::{
        Context, Method, Quant, Transfer, fits_sram, is_legal_convert, is_legal_mapping,
    };
    use furiosa_opt_std::prelude::*;

    axes![
        Rows = 8,
        IndexHeads = 8,
        IndexDim = 32,
        Entries = 32,
        Chunks = 2,
        Heads = 8,
        Latent = 64,
        Rotary = 32,
        Window = 16
    ];

    const TOP_K: usize = 16;
    const SCALE_BITS: usize = 0.102_062_07f32.to_bits() as usize;

    type SelectLeaf = IndexSelect<TOP_K, IndexHeads, IndexDim>;
    type AttendLeaf = SparseLatentAttend<Heads, Latent, Rotary, TOP_K, F32<SCALE_BITS>>;
    type MainBf16 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
    type Switch = Method<{ Context::Sub }, { Transfer::Switch }>;

    type SelectIn<'a> = (
        &'a IndexQuery<Rows, IndexHeads, IndexDim, Chip>,
        &'a PagedKeys<IndexDim, Chip>,
        &'a IndexTable<Rows, Entries, Chip>,
    );
    type WindowAttendIn<'a> = (
        &'a LatentQuery<Rows, Heads, Latent, Rotary, Chip>,
        &'a PagedLatent<Latent, Rotary, Chip>,
        &'a LocalWindow<Rows, Window, Chip>,
        WindowOnly,
    );
    type DenseAttendIn<'a> = (
        &'a LatentQuery<Rows, Heads, Latent, Rotary, Chip>,
        &'a PagedLatent<Latent, Rotary, Chip>,
        &'a LocalWindow<Rows, Window, Chip>,
        DenseHistory<'a, Rows, Chunks, Entries, Chip>,
    );
    type SparseAttendIn<'a> = (
        &'a LatentQuery<Rows, Heads, Latent, Rotary, Chip>,
        &'a PagedLatent<Latent, Rotary, Chip>,
        &'a LocalWindow<Rows, Window, Chip>,
        SparseHistory<'a, Rows, TOP_K, Chip>,
    );
    type AttendedRows = HbmTensor<bf16, Chip, m![Rows, Heads, Latent]>;

    /// `IndexSelect` and `SparseLatentAttend` satisfy five-level DM mappings and compose under `Method`.
    #[test]
    fn composes_index_select_and_sparse_latent_attend_over_core() {
        type IMap = IndexMap<Rows, IndexHeads, IndexDim, Chip>;
        type AMap = SparseAttendMap<Rows, Heads, Latent, Chip>;

        assert!(is_legal_mapping::<IMap>());
        assert!(is_legal_mapping::<AMap>());
        assert!(fits_sram::<bf16, IMap>());
        assert!(fits_sram::<bf16, AMap>());
        assert!(is_legal_convert::<IMap, AMap>(Transfer::Switch));
        assert!(!is_legal_convert::<IMap, AMap>(Transfer::Noop));

        let _compose: fn(
            &mut Device,
            SelectIn<'_>,
            WindowAttendIn<'_>,
            DenseAttendIn<'_>,
            SparseAttendIn<'_>,
        ) -> (
            Selection<Rows, TOP_K, Chip>,
            AttendedRows,
            AttendedRows,
            AttendedRows,
        ) = |device, select_in, window_in, dense_in, sparse_in| {
            let select = SelectLeaf::new();
            let attend = AttendLeaf::default();
            let bridge = Convert::<IMap, AMap, { Transfer::Switch }>::new();

            let picked = Module::forward(
                &select,
                &mut *device,
                MainBf16::default(),
                &mut (),
                select_in,
            );
            let picked = Module::forward(&bridge, &mut *device, Switch::default(), &mut (), picked);
            let window_out = Module::forward(
                &attend,
                &mut *device,
                MainBf16::default(),
                &mut (),
                window_in,
            );
            let dense_out = Module::forward(
                &attend,
                &mut *device,
                MainBf16::default(),
                &mut (),
                dense_in,
            );
            let sparse_out = Module::forward(
                &attend,
                &mut *device,
                MainBf16::default(),
                &mut (),
                sparse_in,
            );
            let _tdma_select = Module::forward(
                &select,
                &mut *device,
                Method::<{ Context::Main }, { Transfer::Tdma }, { Quant::Inherit }>,
                &mut (),
                select_in,
            );
            let _plain_select = Module::forward(&select, device, (), &mut (), select_in);
            (picked, window_out, dense_out, sparse_out)
        };
    }
}
