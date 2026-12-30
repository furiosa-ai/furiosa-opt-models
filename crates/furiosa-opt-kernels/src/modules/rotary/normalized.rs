//! Heads normalized and rotated in one walk over their panels.

use super::Rotary;
use crate::Module;
use crate::functional::linear::panels;
use crate::functional::normalization::Spread;
use crate::functional::normalization::panels::{
    ProjectedHeads, apply_norm_blocked, apply_norm_heads,
};
use crate::functional::rotary::Rotation;
use crate::functional::rotary::normalized_heads::{Table, rotate_normalized};
use crate::modules::normalization::head::DeferredHeadNorm;
use crate::tensor::live::Live;
use furiosa_opt_std::prelude::*;

/// Query and key operands must share the same prefix block count; `query` supplies it.
impl<'a, Head, QueryHeads, KvHeads, R, T, Chips, QNorm, KNorm>
    Module<(
        (
            DeferredHeadNorm<ProjectedHeads<R, QueryHeads, Head, T, Chips>, R, T, QNorm>,
            DeferredHeadNorm<HbmTensor<bf16, Chips, m![R, KvHeads, Head]>, R, T, KNorm>,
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
        ((query, key), table): (
            (
                DeferredHeadNorm<ProjectedHeads<R, QueryHeads, Head, T, Chips>, R, T, QNorm>,
                DeferredHeadNorm<HbmTensor<bf16, Chips, m![R, KvHeads, Head]>, R, T, KNorm>,
            ),
            &'a Table<R, Head, Chips>,
        ),
    ) -> Self::Output {
        let work = query.work();
        let mut rotated_q = HbmTensor::<bf16, Chips, m![R, QueryHeads, Head]>::new();
        let mut rotated_k = HbmTensor::<bf16, Chips, m![R, KvHeads, Head]>::new();
        for panel in 0..work.blocks() {
            let q = apply_norm_blocked(
                device,
                |device, rows| query.norm().forward(device, rows),
                query.value(),
                panel,
            );
            let k = apply_norm_heads(
                device,
                |device, rows| key.norm().forward(device, rows),
                key.value(),
                panel,
            );
            let rotation = Rotation {
                low: panels::read::<R, T, _, _, _>(&table.0, panel),
                high: panels::read::<R, T, _, _, _>(&table.1, panel),
            };
            let q = rotate_normalized(device, &q, &rotation);
            let k = rotate_normalized(device, &k, &rotation);
            panels::write_heads::<R, T, _, QueryHeads, Head>(device, &mut rotated_q, panel, &q);
            panels::write_heads::<R, T, _, KvHeads, Head>(device, &mut rotated_k, panel, &k);
        }
        (work.with(rotated_q), work.with(rotated_k))
    }
}
