//! Attended heads copied to both chips, as each chip's projection reads every head.

use std::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::HeadSpill;
use crate::Module;
use crate::ops::functional::rotary::turn::Tiles;
use crate::tensor::parallel::Shard;

type Peers = Symbol<Shard<2>>;
type PairOf<All> = m![All / 512];
type Fill<All> = m![All % 512 / 256];
type Heads<All, KvHeads, Groups, Head> = m![KvHeads, Groups, Head / 64, All % 256, Head % 64];

axes![Fills = 256, Two = 2];

/// Both chips' heads, by pair of 256-row tiles.
pub type SharedSpill<Chips, All, KvHeads, Groups, Head> = HbmTensor<
    f8e4m3,
    Chips,
    m![{ PairOf<All> }, { Peers }, { Fill<All> }, { Heads<All, KvHeads, Groups, Head> }],
>;

/// Copies pair `.2` of this chip's heads to both chips with one broadcast.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ShareHeads;

impl<Chips: M + 'static, All: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        &HeadSpill<Chips, All, KvHeads, Groups, Head>,
        &mut SharedSpill<Chips, All, KvHeads, Groups, Head>,
        usize,
    )> for ShareHeads
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (own, all, at): (
            &HeadSpill<Chips, All, KvHeads, Groups, Head>,
            &mut SharedSpill<Chips, All, KvHeads, Groups, Head>,
            usize,
        ),
    ) -> Self::Output {
        // SAFETY: every chip receives both halves, and pairs are disjoint.
        let to = unsafe {
            all.view_mut().reshape::<Broadcast<2>, m![
                { PairOf<All> },
                { Peers },
                { Fill<All> },
                { Heads<All, KvHeads, Groups, Head> }
            ]>()
        }
        .tile::<PairOf<All>, 1, m![
            { PairOf<All> } = 1 #{!} ({ PairOf<All> }),
            { Peers },
            { Fill<All> },
            { Heads<All, KvHeads, Groups, Head> }
        ]>(at);
        // SAFETY: a pair is two consecutive tiles.
        unsafe {
            own.view().reshape::<Chips, m![
                { PairOf<All> },
                { Fill<All> },
                { Heads<All, KvHeads, Groups, Head> }
            ]>()
        }
        .tile::<PairOf<All>, 1, m![
            { PairOf<All> } = 1 # ({ PairOf<All> }),
            { Fill<All> },
            { Heads<All, KvHeads, Groups, Head> }
        ]>(at)
        .to_hbm_view(&mut device.pdma, to);
    }
}

/// Reads the first `T` rows of 256-row tile `.1` of every head, `Queries` of them, by half head.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct LoadHeads<Queries, T, C, S>(PhantomData<fn() -> (Queries, T, C, S)>);

impl<Queries, T, C, S> LoadHeads<Queries, T, C, S> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Queries: AxisName,
    T: AxisName,
    C: M,
    S: M,
> Module<(&SharedSpill<Chips, All, KvHeads, Groups, Head>, usize)> for LoadHeads<Queries, T, C, S>
{
    type Output = DmTensor<f8e4m3, Chips, C, S, m![T, Head % 64]>;

    fn forward(
        &self,
        device: &mut Device,
        (all, tile): (&SharedSpill<Chips, All, KvHeads, Groups, Head>, usize),
    ) -> Self::Output {
        type Part<T> = Symbol<Tiles<Fills, T>>;
        type Rows<Queries, Head, T> = m![Queries % 16, Head / 64, { Part<T> }, T, Head % 64];
        // SAFETY: `Queries` is the chip's half, then its key-value heads and their groups.
        unsafe {
            all.view()
                .reshape::<Chips, m![{ PairOf<All> }, Queries / 16, Two, { Rows<Queries, Head, T> }]>()
        }
        .tile::<PairOf<All>, 1, m![
            { PairOf<All> } = 1 # ({ PairOf<All> }),
            Queries / 16,
            Two,
            { Rows<Queries, Head, T> }
        ]>(tile / 2)
        .tile::<m![Two], 1, m![
            { PairOf<All> } = 1 # ({ PairOf<All> }),
            Queries / 16,
            Two = 1 # 2,
            { Rows<Queries, Head, T> }
        ]>(tile % 2)
        .tile::<Part<T>, 1, m![
            { PairOf<All> } = 1 # ({ PairOf<All> }),
            Queries / 16,
            Two = 1 # 2,
            Queries % 16,
            Head / 64,
            { Part<T> } = 1 # ({ Part<T> }),
            T,
            Head % 64
        ]>(0)
        .to_dm(&mut device.tdma)
    }
}
