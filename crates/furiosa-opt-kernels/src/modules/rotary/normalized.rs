//! Heads normalized and rotated in one walk over their panels.

use super::Rotary;
use crate::Module;
use crate::functional::linear::panels::Count;
use crate::functional::normalization::Spread;
use crate::functional::normalization::panels::ProjectedHeads;
use crate::functional::rotary::normalized_heads::{NormalizedHeads, Table};
use crate::functional::rotary::rotate;
use crate::tensor::{hbm, live::Live, prelude::*};

/// Query and key operands must share the same prefix block count; `query` supplies it.
impl<'a, Head, QueryHeads, KvHeads, R, T, Chips, QNorm, KNorm>
    Module<(
        (
            (
                Live<ProjectedHeads<R, QueryHeads, Head, T, Chips>, R, T>,
                QNorm,
            ),
            (
                Live<HbmTensor<bf16, Chips, m![R, KvHeads, Head]>, R, T>,
                KNorm,
            ),
        ),
        &'a Table<R, Head, Chips>,
    )> for Rotary<Head, Head, bf16, Chips>
where
    Head: AxisName,
    QueryHeads: AxisName,
    KvHeads: AxisName,
    R: AxisName,
    T: AxisName,
    Chips: M + 'static,
    QNorm: for<'x> Module<&'x Spread<Head, T, Chips>, Output = Spread<Head, T, Chips>>,
    KNorm: for<'x> Module<&'x Spread<Head, T, Chips>, Output = Spread<Head, T, Chips>>,
{
    type Output = (
        Live<HbmTensor<bf16, Chips, m![R, QueryHeads, Head]>, R, T>,
        Live<HbmTensor<bf16, Chips, m![R, KvHeads, Head]>, R, T>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (((query, query_norm), (key, key_norm)), table): (
            (
                (
                    Live<ProjectedHeads<R, QueryHeads, Head, T, Chips>, R, T>,
                    QNorm,
                ),
                (
                    Live<HbmTensor<bf16, Chips, m![R, KvHeads, Head]>, R, T>,
                    KNorm,
                ),
            ),
            &'a Table<R, Head, Chips>,
        ),
    ) -> Self::Output {
        let work = query.with(());
        let mut rotated_q = hbm::<bf16, Chips, m![R, QueryHeads, Head]>();
        let mut rotated_k = hbm::<bf16, Chips, m![R, KvHeads, Head]>();
        for panel in 0..work.blocks() {
            let q = NormalizedHeads::blocked(
                device,
                |device, rows| query_norm.forward(device, rows),
                query.value(),
                panel,
            );
            let k = NormalizedHeads::normalize(
                device,
                |device, rows| key_norm.forward(device, rows),
                key.value(),
                panel,
            );
            let low = Count::<R, T>::read(&table.0, panel);
            let high = Count::<R, T>::read(&table.1, panel);
            let q = rotate(device, (&q, [&*low, &*high]));
            let k = rotate(device, (&k, [&*low, &*high]));
            Count::<R, T>::land(device, &mut rotated_q, panel, &q);
            Count::<R, T>::land(device, &mut rotated_k, panel, &k);
        }
        (work.with(rotated_q), work.with(rotated_k))
    }
}
