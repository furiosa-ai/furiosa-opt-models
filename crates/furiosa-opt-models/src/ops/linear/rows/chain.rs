//! A feed-forward whose weights land while the weights before them contract.
//!
//! - A whole weight takes over half a slice's data memory, so no second one fits beside it. Each
//!   projection computes its outputs in two halves, and a half's weight lands while the rows
//!   contract with the half before it.
//! - The first rows of a half land under the last contraction of the half before it, whose result
//!   is stored once the next half contracts.
//! - The first weight is [`Primed`]: whatever runs before the feed-forward lands it.

use super::gelu::Gelu;
use super::grouped::Output;
use super::tiled::trips_ahead;
use super::{B, Bs, Cluster, InDm, Offset, Passes, Result, Rows, Sink, Slices, Source, Weight};
use crate::ops::linear::rows::{Ks, Ns};
use crate::tensor::form::grouped::Layout;
use crate::tensor::parallel::Part;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

axes![Halves = 2];

/// Half of a projection's outputs.
pub(super) type Half<O> = Part<O, 2>;
pub(super) type H<O> = Symbol<Half<O>>;

/// The shares a half's weight lands in: one a block of `T`, so that each fits beside the rows that
/// land under one contraction.
#[derive(Clone, Debug)]
pub(crate) struct Shares<T>(PhantomData<T>);

impl<T: AxisName> AxisName for Shares<T> {
    const NAME: Ident = Ident::new("Shares");
    const SIZE: usize = <Bs<T> as M>::SIZE;
}

/// The rows of one block: a weight in as many [`Shares`] lands at once.
#[derive(Clone, Debug)]
pub(crate) struct AtOnce;

impl AxisName for AtOnce {
    const NAME: Ident = Ident::new("AtOnce");
    const SIZE: usize = 256;
}

/// The outputs of a slice in one share.
#[derive(Clone, Debug)]
pub(super) struct ShareRun<I, O, R, T>(PhantomData<(I, O, R, T)>);

impl<I: AxisName, O: AxisName, R: AxisName, T: AxisName> AxisName for ShareRun<I, O, R, T> {
    const NAME: Ident = Ident::new("ShareRun");
    const SIZE: usize = {
        let run = <Ns<I, Half<O>, R> as M>::SIZE;
        assert!(
            run.is_multiple_of(32 * Shares::<T>::SIZE),
            "a share is whole packed units"
        );
        run / Shares::<T>::SIZE
    };
}

/// A projection's packed weight and its bias.
pub(super) type Layer<'a, I, O, Chips> = (
    &'a HbmTensor<bf16, Chips, Layout<I, O>>,
    &'a HbmTensor<f32, Chips, m![O]>,
);

pub(super) type InHbm<R, W, Chips> = HbmTensor<bf16, Chips, m![R, W]>;

/// Data memory for the first half of a feed-forward's first weight, over blocks of `R` rows.
pub(crate) struct Primed<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    Weight<I, Half<O>, R, Chips>,
);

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
        land::<I, O, R, T, Chips>(device, weight, (0, share), &mut self.0);
    }
}

/// Rows in HBM stored by halves of their columns: every block of the first, then of the second.
struct Columns<'a, R: AxisName, O: AxisName, Chips: M>(&'a mut InHbm<R, O, Chips>);

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Sink<bf16, I, Half<O>, R, Chips>
    for Columns<'_, R, O, Chips>
{
    type Envelope = R;
    type Order = Rows<I, Half<O>, R>;

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<bf16, I, Half<O>, R, Chips, Self::Order>,
        (at, _): (usize, usize),
    ) {
        let (half, block) = (at / <Bs<R> as M>::SIZE, at % <Bs<R> as M>::SIZE);
        // SAFETY: the blocks split the rows in order, the halves their columns.
        let tile = unsafe {
            self.0
                .view_mut()
                .reshape::<Chips, m![{ Bs<R> }, { B<R> }, Halves, { H<O> }]>()
        }
        .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, Halves, { H<O> }]>(
            block,
        )
        .tile::<m![Halves], 1, m![
            { Bs<R> } = 1 #{!} ({ Bs<R> }),
            { B<R> },
            Halves = 1 #{!} 2,
            { H<O> }
        ]>(half);
        Output::<bf16, Chips, R, Half<O>>::whole_units::<I, _>(device, kept, tile);
    }
}

/// Share `share` of half `half` of `weight` into `slab`, of as many shares as `T` has blocks.
fn land<I: AxisName, O: AxisName, R: AxisName, T: AxisName, Chips: M>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chips, Layout<I, O>>,
    (half, share): (usize, usize),
    slab: &mut Weight<I, Half<O>, R, Chips>,
) {
    type Of<T> = Symbol<Shares<T>>;
    type Run<I, O, R, T> = Symbol<ShareRun<I, O, R, T>>;
    type Groups<I, O, R> = m![{ H<O> } / ({ Ns<I, Half<O>, R> })];
    const {
        assert!(
            <Passes<I, Half<O>, R> as AxisName>::SIZE == 1,
            "a half is one slab"
        );
    };
    // SAFETY: the packed units of outputs are in order: half by half, each the slices' output
    // groups in order, each group its shares in order.
    let weight = unsafe {
        weight.view().reshape::<Chips, m![
            Halves,
            { Groups<I, O, R> },
            { Of<T> },
            { Run<I, O, R, T> } / 32,
            I / ({ Ks<I, Half<O>, R> }),
            { Run<I, O, R, T> } % 32,
            I % ({ Ks<I, Half<O>, R> })
        ]>()
    };
    // SAFETY: a slice's outputs are its shares in order.
    let slab = unsafe {
        slab.view_mut()
            .reshape::<Chips, Cluster<R>, Slices<I, Half<O>, R>, m![
                { Of<T> },
                { Run<I, O, R, T> },
                I % ({ Ks<I, Half<O>, R> })
            ]>()
    };
    weight
        .tile::<m![Halves], 1, m![
            Halves = 1 # 2,
            { Groups<I, O, R> },
            { Of<T> },
            { Run<I, O, R, T> } / 32,
            I / ({ Ks<I, Half<O>, R> }),
            { Run<I, O, R, T> } % 32,
            I % ({ Ks<I, Half<O>, R> })
        ]>(half)
        .tile::<m![{ Of<T> }], 1, m![
            Halves = 1 # 2,
            { Groups<I, O, R> },
            { Of<T> } = 1 # ({ Of<T> }),
            { Run<I, O, R, T> } / 32,
            I / ({ Ks<I, Half<O>, R> }),
            { Run<I, O, R, T> } % 32,
            I % ({ Ks<I, Half<O>, R> })
        ]>(share)
        .to_dm_view(
            &mut device.tdma,
            slab.tile::<m![{ Of<T> }], 1, m![
                { Of<T> } = 1 #{!} ({ Of<T> }),
                { Run<I, O, R, T> },
                I % ({ Ks<I, Half<O>, R> })
            ]>(share),
        );
}

/// The bias of half `at`.
fn offsets<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    bias: &HbmTensor<f32, Chips, m![O]>,
    at: usize,
) -> <HbmTensor<f32, Chips, m![{ H<O> }]> as Offset<I, Half<O>, R, Chips>>::Pass {
    // SAFETY: the halves split the outputs in order.
    let bias: HbmTensor<f32, Chips, m![{ H<O> }]> = unsafe {
        bias.view()
            .reshape::<Chips, m![Halves, { H<O> }]>()
            .tile::<m![Halves], 1, m![Halves = 1 # 2, { H<O> }]>(at)
            .alias()
    };
    Offset::<I, Half<O>, R, Chips>::pass(&bias, device, 0)
}

/// `down(gelu(up(rows)))` under the approximate GELU, each projection rounded once to BF16.
/// `land_next` fills the data memory `room` makes with one of [`Shares<R>`](Shares) under each of
/// the last contractions: made any earlier, it would lie beside the two weights in flight.
pub(crate) fn feed_forward<I: AxisName, N: AxisName, R: AxisName, Chips: M, Next>(
    device: &mut Device,
    primed: Primed<I, N, R, Chips>,
    (up, down): (Layer<'_, I, N, Chips>, Layer<'_, N, I, Chips>),
    rows: &InHbm<R, I, Chips>,
    (room, mut land_next): (
        impl FnOnce() -> Next,
        impl FnMut(&mut Device, &mut Next, usize),
    ),
) -> (InHbm<R, I, Chips>, Next) {
    type Bias<O, Chips> = HbmTensor<f32, Chips, m![{ H<O> }]>;
    type Up<I, N, R, Chips> = InDm<I, Half<N>, R, Chips, super::Lines<I, Half<N>, R>>;
    type Down<I, N, R, Chips> = InDm<N, Half<I>, R, Chips, super::Lines<N, Half<I>, R>>;
    let blocks = <Bs<R> as M>::SIZE;
    let mut inner: InHbm<R, N, Chips> = HbmTensor::new();
    let mut output: InHbm<R, I, Chips> = HbmTensor::new();

    // A store of block `b` is followed by share `b` of the weight after next, and the last share
    // goes first: the half's last block is stored once the next half contracts.
    let (mut first, mut second): (Up<I, N, R, Chips>, Up<I, N, R, Chips>) =
        (DmTensor::new(), DmTensor::new());
    let bias = offsets::<I, N, R, Chips>(device, up.1, 0);
    let next_bias = offsets::<I, N, R, Chips>(device, up.1, 1);
    arrive::<I, Half<N>, R, Chips>(device, rows, (&mut first, &mut second));
    let mut slab: Weight<I, Half<N>, R, Chips> = DmTensor::new();
    land::<I, N, R, R, Chips>(device, up.0, (1, blocks - 1), &mut slab);
    let (landed, held) = trips_ahead(
        device,
        (rows, |at| at, PhantomData::<Bs<R>>),
        (first, second),
        (),
        |device: &mut Device, block, landed: &mut Up<I, N, R, Chips>| {
            if const { <Bs<R> as M>::SIZE > 1 } {
                Source::<I, Half<N>, R, Chips>::to_dm(rows, device, block, landed)
            }
        },
        |device, register, kept| {
            <Bias<N, Chips> as Offset<I, Half<N>, R, Chips>>::contract::<f32, _>(
                device,
                (&primed.0, &bias),
                register,
                kept,
            )
        },
        &mut |device: &mut Device,
              kept: &Result<f32, I, Half<N>, R, Chips, Rows<I, Half<N>, R>>,
              at| {
            Gelu(Columns(&mut inner)).store(device, kept, (at, 0));
            land::<I, N, R, R, Chips>(device, up.0, (1, at), &mut slab);
        },
    );
    drop(primed);

    let bias = next_bias;
    let mut next_slab: Weight<N, Half<I>, R, Chips> = DmTensor::new();
    let (mut first, mut second): (Down<I, N, R, Chips>, Down<I, N, R, Chips>) =
        (DmTensor::new(), DmTensor::new());
    // SAFETY: read where the blocks it reads are stored: the first two once the last two contract.
    let stored: InHbm<R, N, Chips> = unsafe { inner.view().alias() };
    let (_, (last, at)) = trips_ahead(
        device,
        (rows, |at| at + <Bs<R> as M>::SIZE, PhantomData::<Bs<R>>),
        landed,
        held,
        |device: &mut Device, block, _: &mut Up<I, N, R, Chips>| {
            if const { <Bs<R> as M>::SIZE > 4 } {
                let landed = if block == 0 { &mut first } else { &mut second };
                Source::<N, Half<I>, R, Chips>::to_dm(&stored, device, block, landed);
            }
        },
        |device, register, kept| {
            <Bias<N, Chips> as Offset<I, Half<N>, R, Chips>>::contract::<f32, _>(
                device,
                (&slab, &bias),
                register,
                kept,
            )
        },
        &mut |device: &mut Device,
              kept: &Result<f32, I, Half<N>, R, Chips, Rows<I, Half<N>, R>>,
              at| {
            Gelu(Columns(&mut inner)).store(device, kept, (at, 0));
            land::<N, I, R, R, Chips>(device, down.0, (0, at % blocks), &mut next_slab);
        },
    );
    drop(slab);
    Gelu(Columns(&mut inner)).store(device, &last, (at, 0));
    let bias = offsets::<N, I, R, Chips>(device, down.1, 0);
    let next_bias = offsets::<N, I, R, Chips>(device, down.1, 1);
    if const { <Bs<R> as M>::SIZE <= 4 } {
        arrive::<N, Half<I>, R, Chips>(device, &inner, (&mut first, &mut second));
    }
    let mut slab: Weight<N, Half<I>, R, Chips> = DmTensor::new();
    land::<N, I, R, R, Chips>(device, down.0, (1, blocks - 1), &mut slab);
    let (landed, held) = trips_ahead(
        device,
        (&inner, |at| at, PhantomData::<Bs<R>>),
        (first, second),
        (),
        |device: &mut Device, block, landed: &mut Down<I, N, R, Chips>| {
            if const { <Bs<R> as M>::SIZE > 1 } {
                Source::<N, Half<I>, R, Chips>::to_dm(&inner, device, block, landed)
            }
        },
        |device, register, kept| {
            <Bias<I, Chips> as Offset<N, Half<I>, R, Chips>>::contract::<bf16, _>(
                device,
                (&next_slab, &bias),
                register,
                kept,
            )
        },
        &mut |device: &mut Device,
              kept: &Result<bf16, N, Half<I>, R, Chips, Rows<N, Half<I>, R>>,
              at| {
            Columns(&mut output).store(device, kept, (at, 0));
            land::<N, I, R, R, Chips>(device, down.0, (1, at), &mut slab);
        },
    );
    drop(next_slab);

    let bias = next_bias;
    let mut next = room();
    let (_, (last, at)) = trips_ahead(
        device,
        (&inner, |at| at + <Bs<R> as M>::SIZE, PhantomData::<Bs<R>>),
        landed,
        held,
        |_: &mut Device, _, _: &mut Down<I, N, R, Chips>| {},
        |device, register, kept| {
            <Bias<I, Chips> as Offset<N, Half<I>, R, Chips>>::contract::<bf16, _>(
                device,
                (&slab, &bias),
                register,
                kept,
            )
        },
        &mut |device: &mut Device,
              kept: &Result<bf16, N, Half<I>, R, Chips, Rows<N, Half<I>, R>>,
              at| {
            Columns(&mut output).store(device, kept, (at, 0));
            land_next(device, &mut next, at % blocks);
        },
    );
    Columns(&mut output).store(device, &last, (at, 0));
    (output, next)
}

/// The first two blocks of `rows`.
fn arrive<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    rows: &InHbm<R, I, Chips>,
    (first, second): (
        &mut InDm<I, O, R, Chips, super::Lines<I, O, R>>,
        &mut InDm<I, O, R, Chips, super::Lines<I, O, R>>,
    ),
) {
    Source::<I, O, R, Chips>::to_dm(rows, device, 0, first);
    if const { <Bs<R> as M>::SIZE > 1 } {
        Source::<I, O, R, Chips>::to_dm(rows, device, 1, second);
    }
}

#[cfg(test)]
mod tests {
    use super::super::split;
    use super::{AtOnce, Primed, feed_forward};
    use crate::ops::normalization::tests::random;
    use crate::tensor::form::grouped::{Layout, pack};
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    axes![
        Width = 3072,
        Inner = 12288,
        Many = 2048,
        Few = 128,
        Several = 512,
        Odd = 1280
    ];

    type Rows<R> = HbmTensor<bf16, m![1], m![R, Width]>;
    type Bias<O> = HbmTensor<f32, m![1], m![O]>;

    #[derive(DeviceSend)]
    struct Weights {
        up: HbmTensor<bf16, m![1], Layout<Width, Inner>>,
        up_bias: Bias<Inner>,
        down: HbmTensor<bf16, m![1], Layout<Inner, Width>>,
        down_bias: Bias<Width>,
    }

    /// A chained feed-forward and, its first weight landed by it, a split one of `R` rows.
    #[device(chip = 1)]
    fn both<R: AxisName>(
        device: &mut Device,
        first: &Weights,
        second: &Weights,
        many: &Rows<Many>,
        few: &Rows<R>,
    ) -> (Rows<Many>, Rows<R>) {
        type Next<R> = split::Primed<Width, Inner, R, m![1]>;
        let mut primed = Primed::<Width, Inner, Many, m![1]>::new();
        primed.land::<AtOnce>(&mut *device, &first.up, 0);
        let (many, next) = feed_forward(
            &mut *device,
            primed,
            ((&first.up, &first.up_bias), (&first.down, &first.down_bias)),
            many,
            (
                || Next::<R>::new(),
                |device: &mut Device, next: &mut Next<R>, share| {
                    next.land::<Many>(device, &second.up, share)
                },
            ),
        );
        let few = split::feed_forward(
            &mut *device,
            next,
            (
                (&second.up, &second.up_bias),
                (&second.down, &second.down_bias),
            ),
            few,
        );
        (many, few)
    }

    /// The two inputs output `at` of `inputs` reads, others for another `seed`.
    fn read(at: usize, inputs: usize, seed: usize) -> [usize; 2] {
        [(at + seed) % inputs, (at * 7 + 3 + seed) % inputs]
    }

    fn bias(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|at| ((at + seed) % 33) as f32 / 8.0 - 2.0)
            .collect()
    }

    /// Output `o` is `2 x[a] - 0.75 x[b]` of its two inputs.
    fn weight(outputs: usize, inputs: usize, seed: usize) -> Vec<bf16> {
        let mut weight = vec![bf16::from_f32(0.0); outputs * inputs];
        for output in 0..outputs {
            let [first, second] = read(output, inputs, seed);
            weight[output * inputs + first] = bf16::from_f32(2.0);
            if second != first {
                weight[output * inputs + second] = bf16::from_f32(-0.75);
            }
        }
        weight
    }

    async fn weights(device: &mut Device, seed: usize) -> Weights {
        let up = weight(Inner::SIZE, Width::SIZE, seed);
        let down = weight(Width::SIZE, Inner::SIZE, seed);
        Weights {
            up: pack::<Width, Inner, m![1]>(HostTensor::from_vec(up))
                .to_hbm::<m![1], Layout<Width, Inner>>(&mut device.pdma)
                .await
                .unwrap(),
            up_bias: HostTensor::<f32, m![Inner]>::from_vec(bias(Inner::SIZE, seed))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            down: pack::<Inner, Width, m![1]>(HostTensor::from_vec(down))
                .to_hbm::<m![1], Layout<Inner, Width>>(&mut device.pdma)
                .await
                .unwrap(),
            down_bias: HostTensor::<f32, m![Width]>::from_vec(bias(Width::SIZE, seed))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        }
    }

    /// Each output against the FP64 feed-forward of its row. The sums cover both tails of the
    /// GELU and the bend between them.
    /// The inner rows may be off by their GELU and rounding, the output by its own rounding.
    fn check(name: &str, input: &[bf16], got: &[bf16], seed: usize) {
        let (up_bias, down_bias) = (bias(Inner::SIZE, seed), bias(Width::SIZE, seed));
        let sum = |[first, second]: [usize; 2], value: &dyn Fn(usize) -> f64, bias: f32| {
            let first_term = 2.0 * value(first);
            let second_term = if second == first {
                0.0
            } else {
                -0.75 * value(second)
            };
            let bias = f64::from(bias);
            (
                bias + first_term + second_term,
                bias.abs() + first_term.abs() + second_term.abs(),
            )
        };
        assert_eq!(input.len(), got.len());
        for (row, (values, got)) in input
            .chunks_exact(Width::SIZE)
            .zip(got.chunks_exact(Width::SIZE))
            .enumerate()
        {
            let inner: Vec<f64> = (0..Inner::SIZE)
                .map(|at| {
                    let value = |input: usize| f64::from(values[input].to_f32());
                    let (x, _) = sum(read(at, Width::SIZE, seed), &value, up_bias[at]);
                    let cubic = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x.powi(3));
                    x / 2.0 * (1.0 + cubic.tanh())
                })
                .collect();
            for (at, got) in got.iter().enumerate() {
                let value = |input: usize| inner[input];
                let (expected, size) = sum(read(at, Inner::SIZE, seed), &value, down_bias[at]);
                let got = f64::from(got.to_f32());
                assert!(
                    (got - expected).abs() <= size * (1.0 / 200.0 + 1.0 / 256.0) + 5e-4,
                    "{name} row {row} output {at}: {got}, expected {expected}"
                );
            }
        }
    }

    async fn matches<R: AxisName>() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let first = weights(&mut device, 0).await;
        let second = weights(&mut device, 5).await;
        let many = random(Many::SIZE * Width::SIZE, 0x2545_f491_4f6c_dd1d);
        let few = random(R::SIZE * Width::SIZE, 0x9e37_79b9_7f4a_7c15);
        let many_rows: Rows<Many> = HostTensor::<bf16, m![Many, Width]>::from_vec(many.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let few_rows: Rows<R> = HostTensor::<bf16, m![R, Width]>::from_vec(few.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let (many_out, few_out) =
            launch(both, (&mut device, &first, &second, &many_rows, &few_rows))
                .await
                .unwrap();
        let many_out = many_out
            .to_host::<m![Many, Width]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let few_out = few_out
            .to_host::<m![R, Width]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        check("chained", &many, &many_out, 0);
        check("split", &few, &few_out, 5);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn feeds_rows_forward_one_after_the_other() {
        matches::<Few>().await;
        matches::<Several>().await;
        matches::<Odd>().await;
    }
}
