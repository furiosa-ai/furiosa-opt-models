//! Moves queries and cached keys and values into the slices that multiply them.

use super::*;
use crate::primitives::{Entry, Transport, contramap, flat_map};
use crate::tensor::cache::{Block, Blocks, Layer};

/// Loads the keys and values of span `.1` from a layer's cache blocks.
pub fn land_span<Chips: M + 'static, KvHeads: AxisName, Head: AxisName, W: AxisName>(
    device: &mut Device,
    (table, pool): (
        &BlockTable<W, Chips>,
        Layer<&Blocks<KvHeads, Head, Block, f8e4m3, Chips>>,
    ),
    span: usize,
    landed: &mut Landed<Chips, KvHeads, Head>,
) {
    // SAFETY: host table bounds every page within this layer's pool.
    flat_map::<DmTensor<_, _, _, _, _>, (), _>(
        device,
        (
            unsafe { Entry::unchecked(&pool.blocks.tokens, pool.entry) },
            &shared::span_entries::<Keys, _, _>(table, span),
            landed.view_mut(),
        ),
    );
}

/// Loads head `.2` of each cluster's two, of query block `.1`.
pub fn land_queries<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
>(
    device: &mut Device,
    queries: &HbmTensor<bf16, Chips, m![All, KvHeads, Groups, Head]>,
    block: usize,
    head: usize,
) -> Query<Chips, KvHeads, Groups, Head> {
    let rows = queries
        .view()
        .tile::<m![All], { Queries::SIZE }, m![All = 1024 # All, KvHeads, Groups, Head]>(
            block * Queries::SIZE,
        );
    contramap::<Query<Chips, KvHeads, Groups, Head>, { Transport::Tdma }, (), _>(
            device,
            rows.relabel::<Chips, m![Queries # All, KvHeads, Groups, Head]>().tile::<m![
                KvHeads % 2
            ], 1, m![Queries # All, KvHeads / 2, KvHeads % 2 = 1 # 2, Groups, Head]>(
                head
            ),
        )
}
