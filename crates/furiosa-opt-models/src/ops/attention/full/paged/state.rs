//! Mutable KV cache handle carrier and cache-append `Op` for paged attention.

use furiosa_opt_std::prelude::*;

use super::Context;
use crate::Op;
use crate::ops::index::scatter::{Rows as ScatterRows, Scatter};
use crate::tensor::cache::{Cache, Layer};
use crate::tensor::parallel::Chip;

type Kv<R, H, D> = HbmTensor<bf16, Chip, m![R, H, D]>;

/// Owned mutable borrow of a multi-layer KV cache threaded by value through `Sequencer` ops.
pub struct KvState<'a, H: AxisName, D: AxisName, R: AxisName, const L: usize>(
    pub &'a mut Cache<H, D, R, L>,
);

impl<'a, 'b, 'c, 'd, 'w, S, H, G, D, Wv, W, R, Cap, const L: usize>
    Op<(
        KvState<'a, H, D, R, L>,
        &'b Kv<R, H, D>,
        &'c Kv<R, H, D>,
        &'d Context<'w, S, H, G, D, Wv, W, Cap>,
        usize,
    )> for Scatter
where
    S: AxisName,
    H: AxisName,
    G: AxisName,
    D: AxisName,
    Wv: AxisName,
    W: AxisName,
    R: AxisName,
    Cap: AxisName,
{
    type Output = KvState<'a, H, D, R, L>;

    fn forward(
        &self,
        device: &mut Device,
        (state, key, value, work, layer): (
            KvState<'a, H, D, R, L>,
            &'b Kv<R, H, D>,
            &'c Kv<R, H, D>,
            &'d Context<'w, S, H, G, D, Wv, W, Cap>,
            usize,
        ),
    ) -> Self::Output {
        let blocks = &mut state.0.blocks[layer % L];
        Op::forward(
            self,
            device,
            ScatterRows {
                pair: (key, value),
                slot: &state.0.slots,
                rows: work.items(),
                pool: Layer { blocks, entry: 0 },
            },
        );
        state
    }
}
