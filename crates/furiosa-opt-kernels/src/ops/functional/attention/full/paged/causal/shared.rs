//! Attended heads copied to both chips, as each chip's projection reads every head.

use std::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::HeadSpill;
use crate::Module;
use crate::ops::functional::rotary::turn::Tiles;
use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::ops::primitives::{Contramap, Interleave, ZipWith};
use crate::tensor::map::ConstMapping;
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

/// Value channels followed by `ONES` channels of ones carrying the row's softmax mass.
#[derive(Clone, Debug)]
pub struct ValueChannels<Head, const ONES: usize>(PhantomData<Head>);

impl<Head: AxisName, const ONES: usize> AxisName for ValueChannels<Head, ONES> {
    const NAME: Ident = Ident::new("ValueAndOnes");
    const SIZE: usize = Head::SIZE + ONES;
}

/// Softmax mass of each row, from the trailing ones channels of a product tensor.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Mass;

impl<Chips: M + 'static, C: M, S: M, R1: M, R2: M, Head: AxisName, const ONES: usize>
    Module<&DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<ValueChannels<Head, ONES>> }]>>
    for Mass
{
    type Output = VrfTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, 1 # 8]>;

    fn forward(
        &self,
        device: &mut Device,
        product: &DmTensor<
            f32,
            Chips,
            C,
            S,
            m![{ R1 }, { R2 }, { Symbol<ValueChannels<Head, ONES>> }],
        >,
    ) -> Self::Output {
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
        Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(device, mass)
    }
}

/// Divides value channels by softmax mass and encodes each row with `inv` to FP8.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct NormalizeCoded;

impl<
    Chips: M + 'static,
    C: M,
    S: M,
    R1: ConstMapping,
    R2: ConstMapping,
    Head: AxisName,
    Inv: M,
    const ONES: usize,
>
    Module<(
        &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<ValueChannels<Head, ONES>> }]>,
        &VrfTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, 1 # 8]>,
        &VrfTensor<f32, Chips, C, S, Inv>,
    )> for NormalizeCoded
{
    type Output = DmTensor<f8e4m3, Chips, C, S, m![{ R1 }, { R2 }, Head]>;

    fn forward(
        &self,
        device: &mut Device,
        (product, mass, inv): (
            &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<ValueChannels<Head, ONES>> }]>,
            &VrfTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, 1 # 8]>,
            &VrfTensor<f32, Chips, C, S, Inv>,
        ),
    ) -> Self::Output {
        type Ch<Head, const ONES: usize> = Symbol<ValueChannels<Head, ONES>>;
        // SAFETY: value channels precede the trailing ones channels.
        let values = unsafe {
            product
                .view()
                .reshape::<Chips, C, S, m![{ R1 }, { R2 }, Head # ({ Ch<Head, ONES> })]>()
        };
        ZipWith::<Self::Output>::on(Main, |x, (inv, mass)| x.mul(inv).div(mass))
            .forward(device, (values, (inv, mass)))
    }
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
    // SAFETY: a block is consecutive tiles of 256 rows.
    let to = unsafe {
        spill.view_mut().reshape::<Chips, m![
            { Symbol<B> },
            { Symbol<Q> } / 256,
            KvHeads,
            Groups,
            Head / 64,
            { Symbol<Q> } % 256,
            Head % 64
        ]>()
    }
    .tile::<m![{ Symbol<B> }], 1, m![
        { Symbol<B> } = 1 #{!} ({ Symbol<B> }),
        { Symbol<Q> } / 256,
        KvHeads,
        Groups,
        Head / 64,
        { Symbol<Q> } % 256,
        Head % 64
    ]>(block);
    rows.view().to_hbm_view(&mut device.tdma, to);
}

/// Holds a block's per-row statistics as a vector operand.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct PeakOperand;

impl<Chips: M + 'static, C: M, S: M, E: M> Module<&DmTensor<f32, Chips, C, S, E>> for PeakOperand {
    type Output = VrfTensor<f32, Chips, C, S, E>;

    fn forward(&self, device: &mut Device, peak: &DmTensor<f32, Chips, C, S, E>) -> Self::Output {
        Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(device, peak.view())
    }
}

/// Keeps a block's unnormalized products as its running ones.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct KeepProduct;

impl<Chips: M + 'static, C: M, S: M, B: AxisName, R1: M, R2: M, Ch: AxisName>
    Module<(
        &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<Ch> }]>,
        &mut DmTensor<f32, Chips, C, S, m![{ Symbol<B> }, { R1 }, { R2 }, { Symbol<Ch> }]>,
        usize,
    )> for KeepProduct
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (product, sums, block): (
            &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<Ch> }]>,
            &mut DmTensor<f32, Chips, C, S, m![{ Symbol<B> }, { R1 }, { R2 }, { Symbol<Ch> }]>,
            usize,
        ),
    ) -> Self::Output {
        let cells = sums.view_mut().tile::<
            m![{ Symbol<B> }],
            1,
            m![{ Symbol<B> } = 1 #{!} ({ Symbol<B> }), { R1 }, { R2 }, { Symbol<Ch> }],
        >(block);
        Contramap::<DmTensor<_, _, _, _, m![{ R1 }, { R2 }, { Symbol<Ch> }]>, Direct<Main>>::new()
            .forward(device, (product.view(), cells));
    }
}

/// Sum of two unnormalized products.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct AddProducts;

impl<Chips: M + 'static, C: M, S: M, R1: ConstMapping, R2: ConstMapping, Ch: AxisName>
    Module<(
        &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<Ch> }]>,
        &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<Ch> }]>,
    )> for AddProducts
{
    type Output = DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<Ch> }]>;

    fn forward(
        &self,
        device: &mut Device,
        (earlier, product): (
            &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<Ch> }]>,
            &DmTensor<f32, Chips, C, S, m![{ R1 }, { R2 }, { Symbol<Ch> }]>,
        ),
    ) -> Self::Output {
        ZipWith::<Self::Output, Interleave<m![{ R1 }, { R2 }], m![{ Symbol<Ch> } / 8]>>::eights(
            Main,
            |pair, ()| pair.zip_add(),
        )
        .forward(device, (earlier.view(), product.view(), ()))
    }
}
