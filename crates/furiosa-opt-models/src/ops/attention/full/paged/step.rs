//! Opaque [`PagedAttend`] leaf op encapsulating internal packed/wide/merge/chunk attention loops.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::state::KvState;
use super::{Attention, Context, Retained, Rows};
use crate::Op;
use crate::ops::attention;
use crate::ops::index::gather::Gather;
use crate::tensor::cache::Layer;
use crate::tensor::parallel::Chip;

type Kv<R, H, D> = HbmTensor<bf16, Chip, m![R, H, D]>;

/// Single opaque leaf op executing paged decode items (packed, wide, merges) and prompt chunks.
#[derive(Clone, Copy, Default)]
pub struct PagedAttend<H, G, D, const SCALE: usize>(PhantomData<(H, G, D)>);

impl<H, G, D, const SCALE: usize> PagedAttend<H, G, D, SCALE> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, 's, 'b, 'c, 'd, 'e, 'w, S, H, G, D, Wv, W, R, Cap, const L: usize, const SCALE: usize>
    Op<(
        &'a KvState<'s, H, D, R, L>,
        &'b Rows<R, H, G, D>,
        &'c Kv<R, H, D>,
        &'d Kv<R, H, D>,
        &'e Context<'w, S, H, G, D, Wv, W, Cap>,
        usize,
    )> for PagedAttend<H, G, D, SCALE>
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
    type Output = Rows<R, H, G, D>;

    fn forward(
        &self,
        device: &mut Device,
        (cache, q, k, v, work, layer): (
            &'a KvState<'s, H, D, R, L>,
            &'b Rows<R, H, G, D>,
            &'c Kv<R, H, D>,
            &'d Kv<R, H, D>,
            &'e Context<'w, S, H, G, D, Wv, W, Cap>,
            usize,
        ),
    ) -> Self::Output {
        let attention: Attention<H, G, D> = attention::Attention {
            heads: PhantomData,
            scale: f32::from_bits(SCALE as u32),
        };
        let retained = Retained {
            pool: Layer {
                blocks: &cache.0.blocks[layer % L],
                entry: 0,
            },
            key: k,
            value: v,
            read: &Gather,
        };
        Op::forward(&attention, device, (q, &retained, work))
    }
}
