//! Attended heads copied to both chips, as each chip's projection reads every head.

use std::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{BlockTable, HeadSpill, Reach};
use crate::functional::attention::full::Pieces;
use crate::functional::collective::Shard;
use crate::functional::rotary::turn::Tiles;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Transport, ZipWith, contramap, zip_with};
use crate::tensor::cache::Block;

type Peers = Symbol<Shard<2>>;
type PairOf<All> = m![All / 512];
type Fill<All> = m![All % 512 / 256];
type Heads<All, KvHeads, Groups, Head> = m![KvHeads, Groups, Head / 64, All % 256, Head % 64];

axes![Fills = 256, Two = 2];

/// The bits of the lowest finite FP32 that BF16 holds.
pub const LOWEST: u32 = 0xff7f_0000;

/// Both chips' heads, by pair of 256-row tiles.
pub type SharedSpill<Chips, All, KvHeads, Groups, Head> = HbmTensor<
    f8e4m3,
    Chips,
    m![{ PairOf<All> }, { Peers }, { Fill<All> }, { Heads<All, KvHeads, Groups, Head> }],
>;

/// Value channels followed by `ONES` channels of ones carrying the row's softmax mass.
#[derive(Clone, Debug)]
pub struct ValueChannels<Head, const ONES: usize>(PhantomData<Head>);

impl<Head: AxisName, const ONES: usize> AxisName for ValueChannels<Head, ONES> {
    const NAME: Ident = Ident::new("ValueAndOnes");
    const SIZE: usize = Head::SIZE + ONES;
}

/// Copies pair `.2` of this chip's heads to both chips with one broadcast.
pub fn share_heads<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
>(
    device: &mut Device,
    own: &HeadSpill<Chips, All, KvHeads, Groups, Head>,
    all: &mut SharedSpill<Chips, All, KvHeads, Groups, Head>,
    at: usize,
) {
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
    let from = own
        .view()
        .relabel::<Chips, m![
            { PairOf<All> },
            { Fill<All> },
            { Heads<All, KvHeads, Groups, Head> }
        ]>()
        .tile::<PairOf<All>, 1, m![
            { PairOf<All> } = 1 # ({ PairOf<All> }),
            { Fill<All> },
            { Heads<All, KvHeads, Groups, Head> }
        ]>(at);
    contramap::<_, { Transport::Pdma }, (), _>(device, (from, to));
}

/// Reads the first `T` rows of 256-row tile `.1` of every head, `Queries` of them, by half head.
pub fn load_heads<
    Queries: AxisName,
    T: AxisName,
    C: M,
    S: M,
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
>(
    device: &mut Device,
    all: &SharedSpill<Chips, All, KvHeads, Groups, Head>,
    tile: usize,
) -> DmTensor<f8e4m3, Chips, C, S, m![T, Head % 64]> {
    type Part<T> = Symbol<Tiles<Fills, T>>;
    type Rows<Queries, Head, T> = m![Queries % 16, Head / 64, { Part<T> }, T, Head % 64];
    // SAFETY: `Queries` is the chip's half, then its key-value heads and their groups.
    contramap::<DmTensor<f8e4m3, Chips, C, S, m![T, Head % 64]>, { Transport::Tdma }, (), _>(device, unsafe { all.view().reshape::<Chips, m![{ PairOf<All> }, Queries / 16, Two, { Rows<Queries, Head, T> }]>() }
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
        ]>(0))
}

/// Softmax mass of each row, from the trailing ones channels of a product tensor.
pub fn mass<Chips: M + 'static, C: M, S: M, R1: M, R2: M, Head: AxisName, const ONES: usize>(
    device: &mut Device,
    product: &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<ValueChannels<Head, ONES>> }]>,
) -> VrfTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, 1 # 8]> {
    type Ch<Head, const ONES: usize> = Symbol<ValueChannels<Head, ONES>>;
    let ones = product.view().tile::<
            m![{ Ch<Head, ONES> }],
            8,
            m![{ R1 }, { R2 }, { Ch<Head, ONES> } = 8 # ({ Ch<Head, ONES> })],
        >(Head::SIZE);
    // SAFETY: every ones channel carries the row's softmax mass.
    let mass = unsafe {
        ones.reshape::<Chips, C, S, m![{ R1 }, { R2 }, [1 # 8] # ({ Ch<Head, ONES> })]>()
    };
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(device, mass)
}

/// Divides value channels by softmax mass and encodes each row with `inv` to FP8.
pub fn divide_coded<
    Chips: M + 'static,
    C: M,
    S: M,
    R1: M + 'static,
    R2: M + 'static,
    Head: AxisName,
    Inv: M,
    const ONES: usize,
>(
    device: &mut Device,
    product: &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<ValueChannels<Head, ONES>> }]>,
    mass: &VrfTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, 1 # 8]>,
    inv: &VrfTensor<f32, Chips, C, S, Inv>,
) -> DmTensor<f8e4m3, Chips, C, S, m![{ R1 }, { R2 }, Head]> {
    type Ch<Head, const ONES: usize> = Symbol<ValueChannels<Head, ONES>>;
    // SAFETY: value channels precede the trailing ones channels.
    let values = unsafe {
        product
            .view()
            .reshape::<Chips, C, S, m![{ R1 }, { R2 }, Head # ({ Ch<Head, ONES> })]>()
    };
    zip_with(
        device,
        ZipWith::<DmTensor<f8e4m3, Chips, C, S, m![{ R1 }, { R2 }, Head]>>::on(|x, (inv, mass)| {
            x.mul(inv).div(mass)
        }),
        (values, (inv, mass)),
    )
}

/// Holds a block's per-row statistics as a vector operand.
pub fn load_peaks<Chips: M + 'static, C: M, S: M, E: M>(
    device: &mut Device,
    peak: &DmTensor<f32, Chips, C, S, E>,
) -> VrfTensor<f32, Chips, C, S, E> {
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        peak.view(),
    )
}

/// Keeps a block's unnormalized products as its running ones.
pub fn keep_product<Chips: M + 'static, C: M, S: M, B: AxisName, R1: M, R2: M, Ch: AxisName>(
    device: &mut Device,
    product: &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<Ch> }]>,
    sums: &mut DmTensor<f32, Chips, C, S, m![{ Symbol<B> }, { R1 }, { R2 }, { Symbol<Ch> }]>,
    block: usize,
) {
    let cells = sums.view_mut().tile::<
            m![{ Symbol<B> }],
            1,
            m![{ Symbol<B> } = 1 #{!} ({ Symbol<B> }), { R1 }, { R2 }, { Symbol<Ch> }],
        >(block);
    contramap::<
        DmTensor<_, _, _, _, m![{ R1 }, { R2 }, { Symbol<Ch> }]>,
        { Transport::Direct(Tu::Main) },
        (),
        _,
    >(device, (product.view(), cells));
}

/// Sum of two unnormalized products.
pub fn add_products<
    Chips: M + 'static,
    C: M,
    S: M,
    R1: M + 'static,
    R2: M + 'static,
    Ch: AxisName,
>(
    device: &mut Device,
    earlier: &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<Ch> }]>,
    product: &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<Ch> }]>,
) -> DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<Ch> }]> {
    zip_with(
        device,
        ZipWith::<
            DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<Ch> }]>,
            Interleave<m![{ R1 }, { R2 }], m![{ Symbol<Ch> } / 8]>,
        >::eights(|pair, ()| pair.zip_add()),
        (earlier.view(), product.view(), ()),
    )
}

/// The blocks of span `span` of `Keys` keys, read in place.
pub(super) fn span_entries<Keys: AxisName, Chips: M + 'static, W: AxisName>(
    table: &BlockTable<W, Chips>,
    span: usize,
) -> HbmTensor<i32, Chips, m![{ Symbol<Keys> } / Block]> {
    type Spans<W, Keys> = m![{ Symbol<Pieces<Reach<W>, Keys>> }];
    // SAFETY: nothing writes the table.
    unsafe {
        table
            .view()
            .relabel::<Chips, m![{ Spans<W, Keys> }, { Symbol<Keys> } / Block]>()
            .tile::<Spans<W, Keys>, 1, m![{ Spans<W, Keys> } = 1 # ({ Spans<W, Keys> }), { Symbol<Keys> } / Block]>(span)
            .alias()
    }
}

/// Puts the rows of each half head side by side.
pub fn regroup_rows<Chips: M + 'static, C: M, S: M, E: M, Grouped: M>(
    device: &mut Device,
    coded: &DmTensor<f8e4m3, Chips, C, S, E>,
) -> DmTensor<f8e4m3, Chips, C, S, Grouped> {
    contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Main) }, (), _>(
        device,
        coded.view(),
    )
}

/// Stores block `block` of `rows` into `spill` by tiles of 256 rows, half heads first.
pub(super) fn store_rows<
    Chips: M + 'static,
    C: M,
    S: M,
    E: M,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    B: AxisName,
    Q: AxisName,
>(
    device: &mut Device,
    rows: &DmTensor<f8e4m3, Chips, C, S, E>,
    spill: &mut HeadSpill<Chips, All, KvHeads, Groups, Head>,
    block: usize,
) {
    let to = spill
        .view_mut()
        .relabel::<Chips, m![
            { Symbol<B> },
            { Symbol<Q> } / 256,
            KvHeads,
            Groups,
            Head / 64,
            { Symbol<Q> } % 256,
            Head % 64
        ]>()
        .tile::<m![{ Symbol<B> }], 1, m![
            { Symbol<B> } = 1 #{!} ({ Symbol<B> }),
            { Symbol<Q> } / 256,
            KvHeads,
            Groups,
            Head / 64,
            { Symbol<Q> } % 256,
            Head % 64
        ]>(block);
    contramap::<_, { Transport::Tdma }, (), _>(device, (rows.view(), to));
}
