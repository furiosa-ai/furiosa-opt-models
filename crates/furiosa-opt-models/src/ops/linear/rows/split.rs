//! A feed-forward of few rows: every cluster takes them all, and half of each weight's outputs.
//!
//! Few rows spend more time landing a weight than contracting with it. Rows split
//! over the clusters need every weight on both; split outputs need each half on one, so a whole
//! weight lands in the time of a half and the projections take one pass each.

use super::chain::{AtOnce, H, Half, InHbm, Layer, ShareRun, Shares};
use super::gelu::Gelu;
use super::grouped::Output;
use super::tiled::trips_ahead;
use super::{
    B, Bs, Cluster, Hr, InDm, Ks, Lines, Ns, Offset, Offsets, Passes, Result, Rounding, Rows, Sink,
    Slices, Source, Weight,
};
use crate::tensor::form::grouped::Layout;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// The rows `R` once a cluster: a block whose halves are the same rows.
#[derive(Clone, Debug)]
pub(crate) struct Twice<R>(PhantomData<R>);

impl<R: AxisName> AxisName for Twice<R> {
    const NAME: Ident = Ident::new("Twice");
    const SIZE: usize = 2 * R::SIZE;
}

axes![Copies = 2];

/// The rows of a block, which each cluster holds.
#[derive(Clone, Debug)]
struct BlockRows<R>(PhantomData<R>);

impl<R: AxisName> AxisName for BlockRows<R> {
    const NAME: Ident = Ident::new("BlockRows");
    const SIZE: usize = <Hr<Twice<R>> as M>::SIZE;
}

/// The row of a cluster's block.
type Line<R> = m![{ B<Twice<R>> } % ({ Hr<Twice<R>> })];
type Slab<I, O, R, Chips> = Weight<I, Half<O>, Twice<R>, Chips>;
type Bias<O, Chips> = HbmTensor<f32, Chips, m![{ H<O> }]>;

type Landed<I, O, R, Chips> = InDm<I, Half<O>, Twice<R>, Chips, Lines<I, Half<O>, Twice<R>>>;

/// Data memory for a feed-forward's first weight, each cluster its half of the outputs.
pub(crate) struct Primed<I: AxisName, O: AxisName, R: AxisName, Chips: M>(Slab<I, O, R, Chips>);

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Primed<I, O, R, Chips> {
    pub(crate) fn new() -> Self {
        Self(DmTensor::new())
    }

    /// Share `share` of the weight, of as many as `T` has blocks.
    pub(crate) fn land<T: AxisName>(
        &mut self,
        device: &mut Device,
        weight: &HbmTensor<bf16, Chips, Layout<I, O>>,
        share: usize,
    ) {
        land::<I, O, R, T, Chips>(device, weight, share, &mut self.0);
    }
}

/// Rows whose every block lands on both clusters.
struct OnBoth<'a, R: AxisName, W: AxisName, Chips: M>(&'a InHbm<R, W, Chips>);

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Source<I, Half<O>, Twice<R>, Chips>
    for OnBoth<'_, R, I, Chips>
{
    type Envelope = Twice<R>;
    type Order = Lines<I, Half<O>, Twice<R>>;

    fn to_dm(&self, device: &mut Device, block: usize, landed: &mut Landed<I, O, R, Chips>) {
        type L<R> = Symbol<BlockRows<R>>;
        type K<I, O, R> = Ks<I, Half<O>, Twice<R>>;
        // SAFETY: the clusters hold the same rows, so their axis names a copy, not a row.
        let landed = unsafe {
            landed
                .view_mut()
                .reshape::<Chips, m![Copies], Slices<I, Half<O>, Twice<R>>, m![
                    { L<R> },
                    I % ({ K<I, O, R> })
                ]>()
        };
        // SAFETY: the blocks split the rows in order.
        unsafe {
            self.0
                .view()
                .reshape::<Chips, m![{ Bs<Twice<R>> }, { L<R> }, I]>()
        }
        .tile::<m![{ Bs<Twice<R>> }], 1, m![
            { Bs<Twice<R>> } = 1 # ({ Bs<Twice<R>> }),
            { L<R> },
            I
        ]>(block)
        .to_dm_view(&mut device.tdma, landed);
    }
}

/// Rows in HBM, each cluster storing its half of their columns.
struct Columns<'a, R: AxisName, O: AxisName, Chips: M>(&'a mut InHbm<R, O, Chips>);

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Sink<bf16, I, Half<O>, Twice<R>, Chips>
    for Columns<'_, R, O, Chips>
{
    type Envelope = Twice<R>;
    type Order = Rows<I, Half<O>, Twice<R>>;

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<bf16, I, Half<O>, Twice<R>, Chips, Self::Order>,
        (block, _): (usize, usize),
    ) {
        // SAFETY: the blocks split the rows in order, and a row is the clusters' halves of its
        // columns in order.
        let rows = unsafe {
            self.0.view_mut().reshape::<Chips, m![
                { Bs<Twice<R>> },
                { Line<R> },
                { Cluster<Twice<R>> },
                { H<O> }
            ]>()
        }
        .tile::<m![{ Bs<Twice<R>> }], 1, m![
            { Bs<Twice<R>> } = 1 #{!} ({ Bs<Twice<R>> }),
            { Line<R> },
            { Cluster<Twice<R>> },
            { H<O> }
        ]>(block);
        Output::<bf16, Chips, Twice<R>, Half<O>>::whole_units::<I, _>(device, kept, rows);
    }
}

/// `down(gelu(up(rows)))` under the approximate GELU, each projection rounded once to BF16.
pub(crate) fn feed_forward<I: AxisName, N: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    primed: Primed<I, N, R, Chips>,
    (up, down): (Layer<'_, I, N, Chips>, Layer<'_, N, I, Chips>),
    rows: &InHbm<R, I, Chips>,
) -> InHbm<R, I, Chips> {
    let mut inner: InHbm<R, N, Chips> = HbmTensor::new();
    let mut output: InHbm<R, I, Chips> = HbmTensor::new();
    let bias = offsets::<I, N, R, Chips>(device, up.1);
    let next_bias = offsets::<N, I, R, Chips>(device, down.1);
    let landed = arrive::<I, N, R, Chips>(device, rows);
    let mut slab: Slab<N, I, R, Chips> = DmTensor::new();
    land::<N, I, R, AtOnce, Chips>(device, down.0, 0, &mut slab);
    project::<f32, I, N, R, Chips, _>(
        device,
        (&primed.0, &bias),
        (rows, landed),
        &mut Gelu(Columns(&mut inner)),
    );
    drop(primed);

    let landed = arrive::<N, I, R, Chips>(device, &inner);
    project::<bf16, N, I, R, Chips, _>(
        device,
        (&slab, &next_bias),
        (&inner, landed),
        &mut Columns(&mut output),
    );
    output
}

/// Every block of `rows`, its first two landed, by the weight in `slab` into `output`.
fn project<D: Rounding, I: AxisName, O: AxisName, R: AxisName, Chips: M, Out>(
    device: &mut Device,
    (slab, bias): (&Slab<I, O, R, Chips>, &Offsets<I, Half<O>, Twice<R>, Chips>),
    (rows, landed): (
        &InHbm<R, I, Chips>,
        (Landed<I, O, R, Chips>, Landed<I, O, R, Chips>),
    ),
    output: &mut Out,
) where
    Out: Sink<D, I, Half<O>, Twice<R>, Chips, Order = Rows<I, Half<O>, Twice<R>>>,
{
    let mut store = |device: &mut Device,
                     kept: &Result<D, I, Half<O>, Twice<R>, Chips, Rows<I, Half<O>, Twice<R>>>,
                     block| output.store(device, kept, (block, 0));
    let (_, (last, block)) = trips_ahead(
        device,
        (&OnBoth(rows), |block| block, PhantomData::<Bs<Twice<R>>>),
        landed,
        (),
        |_: &mut Device, _, _: &mut Landed<I, O, R, Chips>| {},
        |device, register, kept| {
            <Bias<O, Chips> as Offset<I, Half<O>, Twice<R>, Chips>>::contract::<D, _>(
                device,
                (slab, bias),
                register,
                kept,
            )
        },
        &mut store,
    );
    store(device, &last, block);
}

/// The first two blocks of `rows`, on both clusters.
fn arrive<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    rows: &InHbm<R, I, Chips>,
) -> (Landed<I, O, R, Chips>, Landed<I, O, R, Chips>) {
    let (mut first, mut second) = (DmTensor::new(), DmTensor::new());
    Source::<I, Half<O>, Twice<R>, Chips>::to_dm(&OnBoth(rows), device, 0, &mut first);
    if const { <Bs<Twice<R>> as M>::SIZE > 1 } {
        Source::<I, Half<O>, Twice<R>, Chips>::to_dm(&OnBoth(rows), device, 1, &mut second);
    }
    (first, second)
}

/// Each cluster's half of the bias.
fn offsets<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    bias: &HbmTensor<f32, Chips, m![O]>,
) -> Offsets<I, Half<O>, Twice<R>, Chips> {
    // SAFETY: the clusters' halves split the outputs in order.
    let bias = unsafe {
        bias.view()
            .reshape::<Chips, m![{ Cluster<Twice<R>> }, { H<O> }]>()
    };
    let bias: DmTensor<
        f32,
        Chips,
        Cluster<Twice<R>>,
        Slices<I, Half<O>, Twice<R>>,
        m![{ H<O> } % ({ Ns<I, Half<O>, Twice<R>> })],
    > = bias.to_dm(&mut device.tdma);
    super::spread::<I, Half<O>, Twice<R>, Chips>(device, &bias)
}

/// Share `share` of every slice's outputs, of as many shares as `T` has blocks.
fn land<I: AxisName, O: AxisName, R: AxisName, T: AxisName, Chips: M>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chips, Layout<I, O>>,
    share: usize,
    slab: &mut Slab<I, O, R, Chips>,
) {
    type Of<T> = Symbol<Shares<T>>;
    type Run<I, O, R, T> = Symbol<ShareRun<I, O, Twice<R>, T>>;
    type Groups<I, O, R> = m![{ H<O> } / ({ Ns<I, Half<O>, Twice<R>> })];
    type K<I, O, R> = Ks<I, Half<O>, Twice<R>>;
    const {
        assert!(
            <Passes<I, Half<O>, Twice<R>> as AxisName>::SIZE == 1,
            "a half is one slab"
        );
    };
    // SAFETY: the packed units of outputs are in order: cluster by cluster, each the slices'
    // output groups in order, each group its shares in order.
    let weight = unsafe {
        weight.view().reshape::<Chips, m![
            { Cluster<Twice<R>> },
            { Groups<I, O, R> },
            { Of<T> },
            { Run<I, O, R, T> } / 32,
            I / ({ K<I, O, R> }),
            { Run<I, O, R, T> } % 32,
            I % ({ K<I, O, R> })
        ]>()
    }
    .tile::<m![{ Of<T> }], 1, m![
        { Cluster<Twice<R>> },
        { Groups<I, O, R> },
        { Of<T> } = 1 # ({ Of<T> }),
        { Run<I, O, R, T> } / 32,
        I / ({ K<I, O, R> }),
        { Run<I, O, R, T> } % 32,
        I % ({ K<I, O, R> })
    ]>(share);
    // SAFETY: a slice's outputs are its shares in order.
    let slab = unsafe {
        slab.view_mut()
            .reshape::<Chips, Cluster<Twice<R>>, Slices<I, Half<O>, Twice<R>>, m![
                { Of<T> },
                { Run<I, O, R, T> },
                I % ({ K<I, O, R> })
            ]>()
    }
    .tile::<m![{ Of<T> }], 1, m![
        { Of<T> } = 1 #{!} ({ Of<T> }),
        { Run<I, O, R, T> },
        I % ({ K<I, O, R> })
    ]>(share);
    weight.to_dm_view(&mut device.tdma, slab);
}
