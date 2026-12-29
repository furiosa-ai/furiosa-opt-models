//! One launch of the whole model: its token rows embedded, every layer run over them and the
//! selected rows' greedy tokens.

use super::{
    AttnBlocks, AttnPages, CachePool, Chips, DEPTH, DecodeItems, ForCausalLM, Hidden, LocalHidden,
    MaxRows, Narrow64, PLAN, RotRows, SlotTable, run,
};
use crate::ops::functional::embedding::{Embedding, scatter::Store};
use crate::ops::functional::linear::collective::AllGather;
use crate::ops::functional::normalization::Spread;
use crate::tensor::axis::Tile;
use crate::tensor::live::Live;
use crate::tensor::parallel::Parallel;
use crate::tensor::scalar::Value;
use crate::{Module, Optimized};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Rows that one gather of the embedding, or one pass of the head, takes.
type Window = Tile<MaxRows, { Narrow64::SIZE }>;

/// A launch's rows, a chip's half of their features.
type Rows = HbmTensor<bf16, Chips, m![MaxRows, { Symbol<LocalHidden> }]>;

/// A launch's next tokens, one for each selected row in order; the tokens past them are unspecified.
pub type Tokens = HbmTensor<i32, Chips, m![MaxRows]>;

/// A launch's operands, a copy on both chips; a row past the live ones holds token 0.
#[derive(DeviceSend)]
pub struct Input {
    /// Each row's token.
    pub tokens: HbmTensor<i32, Chips, m![MaxRows]>,
    /// The live rows.
    pub live: Value<Chips>,
    /// The count of rows whose next token the launch returns, and those rows.
    pub selected: (Value<Chips>, HbmTensor<i32, Chips, m![MaxRows]>),
    /// The cosines and sines of each row's position, as the rotation multiplies them.
    pub rotation: (RotRows, RotRows),
    /// Each row's cache slot, a byte offset in a layer.
    pub slots: SlotTable,
    /// The rows that attend alone over their history.
    pub items: DecodeItems,
    /// The rows of one prompt chunk, or none.
    pub pages: AttnPages,
}

/// A launch reads and writes a cache of every layer's blocks.
impl<'i, 'c> Module<(&'i Input, &'c mut AttnBlocks)> for Optimized<&ForCausalLM> {
    type Output = Tokens;

    const TOPOLOGY: Topology = Topology { chips: 2, pes: 8 };

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, cache): (&'i Input, &'c mut AttnBlocks),
    ) -> Tokens {
        let Self(model) = self;
        let live = Live::<(), MaxRows>::read(&input.live);
        let mut rows = Rows::new();
        for at in 0..live.count::<Window>() {
            let embedded = lookup(device, &model.embed_tokens, &input.tokens, at);
            let tile = Store.forward(device, &embedded);
            Store.forward(device, (&tile, (&mut rows, at)));
        }
        let stride = cache.tokens.len() / DEPTH;
        let cache = CachePool {
            blocks: cache,
            stride,
        };
        let causal = input.pages.rows.extent::<m![MaxRows]>();
        let hidden = run::<DEPTH>(
            device,
            PLAN,
            live.rows(),
            causal,
            &model.layers,
            // SAFETY: a chip's half of the features under the name the layers give it.
            unsafe { rows.reshape() },
            &input.rotation.0,
            &input.rotation.1,
            cache,
            &input.slots,
            &input.items,
            &input.pages,
        );
        // SAFETY: the inverse of the relabel above.
        let hidden: Rows = unsafe { hidden.reshape() };
        let (count, selected) = &input.selected;
        let mut tokens = Tokens::new();
        for at in 0..Live::<(), MaxRows>::read(count).count::<Window>() {
            let half = lookup(device, &hidden, selected, at);
            let half = Store.forward(device, &half);
            let halves = AllGather::<Parallel<2>>::default().forward(device, &half);
            // SAFETY: both chips hold the first half of every row, then the second one.
            let halves = unsafe {
                halves
                    .view()
                    .reshape::<Chips, m![Hidden / 2560, { Symbol<Window> }, Hidden % 2560]>()
            };
            // A row's features lie together before they spread, as their slices are padded.
            let mut whole: HbmTensor<bf16, Chips, m![{ Symbol<Window> }, Hidden]> =
                HbmTensor::new();
            halves.to_hbm_view(&mut device.tdma, whole.view_mut());
            let rows: Spread<Hidden, Window, Chips> = whole.to_dm(&mut device.tdma);
            let rows = model.norm.forward(device, &rows);
            let head = model.lm_head.to_dm(device);
            let chosen = head.forward(device, &rows);
            let chosen = Store.forward(device, &chosen);
            // SAFETY: the destination's window supplies the outer offset of the window's rows.
            let chosen = unsafe {
                chosen
                    .view()
                    .reshape::<Chips, m![MaxRows % ({ Symbol<Window> })]>()
            };
            chosen.to_hbm_view(
                &mut device.tdma,
                tokens
                    .view_mut()
                    .tile::<m![MaxRows / ({ Symbol<Window> })], 1, m![
                        MaxRows / ({ Symbol<Window> }) = 1 #{!} (MaxRows / ({ Symbol<Window> })),
                        MaxRows % ({ Symbol<Window> })
                    ]>(at),
            );
        }
        tokens
    }
}

/// The rows of `table` that window `at` of `ids` names, a chip's half of their features.
fn lookup<Table: AxisName>(
    device: &mut Device,
    table: &HbmTensor<bf16, Chips, m![Table, { Symbol<LocalHidden> }]>,
    ids: &HbmTensor<i32, Chips, m![MaxRows]>,
    at: usize,
) -> Spread<LocalHidden, Window, Chips> {
    type T = Symbol<Window>;
    let mut window: HbmTensor<i32, Chips, m![MaxRows % ({ T })]> = HbmTensor::new();
    ids.view()
        .tile::<m![MaxRows / ({ T })], 1, m![MaxRows / ({ T }) = 1 # (MaxRows / ({ T })), MaxRows % ({ T })]>(at)
        .to_hbm_view(&mut device.tdma, window.view_mut());
    // SAFETY: a window's rows are whole packets of eight.
    let window = unsafe { window.reshape() };
    let rows = Embedding::<Table, LocalHidden, Chips, _> {
        weight: table,
        features: PhantomData,
    }
    .forward(device, (&window, Live::<(), Window>::all()));
    rows.into_value()
}
