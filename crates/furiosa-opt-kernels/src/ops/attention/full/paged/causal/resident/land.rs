//! Moves queries and cached keys and values into the slices that multiply them.

use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;
use crate::tensor::cache::{Blocks, Layer};

/// Loads the keys and values of span `.1` from a layer's cache blocks.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct LandSpan;

impl<Chips: M + 'static, KvHeads: AxisName, Head: AxisName, W: AxisName>
    Module<(
        (
            &BlockTable<W, Chips>,
            Layer<&Blocks<KvHeads, Head, f8e4m3, Chips>>,
        ),
        usize,
        &mut Landed<Chips, KvHeads, Head>,
    )> for LandSpan
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        ((table, pool), span, landed): (
            (
                &BlockTable<W, Chips>,
                Layer<&Blocks<KvHeads, Head, f8e4m3, Chips>>,
            ),
            usize,
            &mut Landed<Chips, KvHeads, Head>,
        ),
    ) -> Self::Output {
        let entries = span_entries(table, span);
        // SAFETY: host table bounds every page within this layer's pool.
        unsafe {
            pool.blocks
                .tokens
                .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
                .by_byte_offsets(&entries)
                .entry(pool.entry)
                .unchecked()
                .to_dm_view(&mut device.tdma, landed.view_mut());
        }
    }
}
/// Loads head `.2` of each cluster's two, of query block `.1`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct LandQueries;

impl<Chips: M + 'static, All: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        &HbmTensor<bf16, Chips, m![All, KvHeads, Groups, Head]>,
        usize,
        usize,
    )> for LandQueries
{
    type Output = Query<Chips, KvHeads, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (queries, block, head): (
            &HbmTensor<bf16, Chips, m![All, KvHeads, Groups, Head]>,
            usize,
            usize,
        ),
    ) -> Self::Output {
        let rows = queries
            .view()
            .tile::<m![All], { Queries::SIZE }, m![All = 1024 # All, KvHeads, Groups, Head]>(
                block * Queries::SIZE,
            );
        // SAFETY: relabels tiled 1024 rows to `Queries # All`.
        unsafe { rows.reshape::<Chips, m![Queries # All, KvHeads, Groups, Head]>() }
        .tile::<m![KvHeads % 2], 1, m![Queries # All, KvHeads / 2, KvHeads % 2 = 1 # 2, Groups, Head]>(
            head,
        )
        .to_dm(&mut device.tdma)
    }
}

fn span_entries<Chips: M + 'static, W: AxisName>(
    table: &BlockTable<W, Chips>,
    span: usize,
) -> HbmTensor<i32, Chips, m![Keys / Block]> {
    type Sp<W> = m![{ Symbol<Spans<W>> }];
    // SAFETY: consecutive `Keys / Block` block entries form one 2048-key span.
    unsafe {
        table
            .view()
            .reshape::<Chips, m![{ Sp<W> }, Keys / Block]>()
            .tile::<Sp<W>, 1, m![{ Sp<W> } = 1 # ({ Sp<W> }), Keys / Block]>(span)
            .alias()
    }
}
