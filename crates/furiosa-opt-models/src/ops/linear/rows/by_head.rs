//! Projected rows stored head by head, where an attention reads its keys and values.

use super::tiled::{RowSlices, Third};
use super::{B, Bs, Cluster, RowBlock};
use crate::ops::attention::flash::{Duo, Head, HeadPairs, Tokens};
use crate::ops::attention::full::KeyRows;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// A [`Third`] as the tokens of an attention's keys, head by head: keys `FIRST..END`, the rows
/// repeating to the end.
pub(crate) struct ByHead<'a, Spans, W, Chips, const FIRST: usize, const END: usize>(
    pub &'a mut Tokens<Spans, HeadPairs<W>, Chips>,
)
where
    Spans: AxisName,
    W: AxisName,
    Chips: M;

/// The blocks of `R`'s size among the keys of `Spans`.
#[derive(Clone, Debug)]
struct KeyBlocks<Spans, R>(PhantomData<(Spans, R)>);

impl<Spans: AxisName, R: AxisName> AxisName for KeyBlocks<Spans, R> {
    const NAME: Ident = Ident::new("KeyBlocks");
    const SIZE: usize = {
        let (keys, block) = (KeyRows::<Spans>::SIZE, <RowBlock<R> as AxisName>::SIZE);
        assert!(keys.is_multiple_of(block), "the keys are whole blocks");
        keys / block
    };
}

impl<R, W, Spans, Chips, const FIRST: usize, const END: usize> Third<bf16, R, Chips>
    for ByHead<'_, Spans, W, Chips, FIRST, END>
where
    R: AxisName,
    W: AxisName,
    Spans: AxisName,
    Chips: M,
{
    type Width = W;

    fn put(
        &mut self,
        device: &mut Device,
        rows: DmTensorView<'_, bf16, Chips, Cluster<R>, RowSlices<R>, m![W]>,
        block: usize,
    ) {
        type P<W> = Symbol<HeadPairs<W>>;
        type Ks<Spans, R> = Symbol<KeyBlocks<Spans, R>>;
        const {
            assert!(
                FIRST.is_multiple_of(<RowBlock<R> as AxisName>::SIZE),
                "the first key starts a block"
            );
            assert!(
                (END - FIRST).is_multiple_of(R::SIZE),
                "the keys are whole copies of the rows"
            )
        };
        let first = FIRST / <RowBlock<R> as AxisName>::SIZE;
        #[unroll]
        for copy in 0..(END - FIRST) / R::SIZE {
            // SAFETY: a row is its heads in order, two a pair.
            let rows = unsafe {
                rows.clone()
                    .reshape::<Chips, Cluster<R>, RowSlices<R>, m![{ P<W> }, Duo, Head]>()
            };
            // SAFETY: a head's keys of every span are its keys in order, split into blocks.
            let tokens = unsafe {
                self.0
                    .view_mut()
                    .reshape::<Chips, m![{ P<W> }, Duo, { Ks<Spans, R> }, { B<R> }, Head]>()
            }
            .tile::<m![{ Ks<Spans, R> }], 1, m![
                { P<W> },
                Duo,
                { Ks<Spans, R> } = 1 #{!} ({ Ks<Spans, R> }),
                { B<R> },
                Head
            ]>(first + copy * <Bs<R> as M>::SIZE + block);
            rows.to_hbm_view(&mut device.tdma, tokens);
        }
    }
}
