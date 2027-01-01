//! BF16 rows times a transposed BF16 matrix.
//!
//! - A slice holds 128 inputs of each row against a block of the outputs, both whole bursts of memory,
//!   and the inputs' parts add across slices.
//! - Rows come in tiles that the clusters split: one tile multiplies while the next fills its
//!   registers and the one after it arrives.
//! - One row alone lies on both clusters. Its sums are FP32; a BF16 output rounds each once.

use crate::functional::elementwise::cast;
use crate::functional::linear::{Linear, linear};
use crate::functional::shape::Tiles;
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::order::{Packets, Turned};
use crate::primitives::{Contract, Transport, contract, contramap};
use crate::tensor::{dm, prelude::*, view};
use core::borrow::Borrow;
use core::marker::PhantomData;

/// Both clusters hold a copy.
type Both = m![2];

/// The slices a cluster gives each block of outputs: one for every 128 inputs, a power of two.
#[derive(Clone, Debug)]
struct Ring<In>(PhantomData<In>);

impl<In: AxisName> AxisName for Ring<In> {
    const NAME: Ident = Ident::new("Ring");
    const SIZE: usize = {
        assert!(
            In::SIZE > 0 && In::SIZE.is_multiple_of(128) && In::SIZE <= 128 * 256,
            "whole bursts of inputs split over the slices"
        );
        (In::SIZE / 128).next_power_of_two()
    };
}

/// The outputs one slice computes: the fewest whole bursts of BF16 that the rings share.
#[derive(Clone, Debug)]
struct Block<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for Block<In, Out> {
    const NAME: Ident = Ident::new("Block");
    const SIZE: usize = {
        assert!(
            Out::SIZE > 0 && Out::SIZE.is_multiple_of(128),
            "blocks of whole bursts split the outputs"
        );
        let mut outputs = 128;
        while !Out::SIZE.is_multiple_of(outputs) || Out::SIZE / outputs > 256 / Ring::<In>::SIZE {
            outputs += 128;
        }
        outputs
    };
}

/// The matrix rows a slice holds at once: the most, at most 256, whose packets split its block.
#[derive(Clone, Debug)]
struct Height<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for Height<In, Out> {
    const NAME: Ident = Ident::new("Height");
    const SIZE: usize = {
        let mut rows = 256;
        while !Block::<In, Out>::SIZE.is_multiple_of(rows) {
            rows /= 2;
        }
        rows
    };
}

type B<In, Out> = Symbol<Block<In, Out>>;
type Rings<In> = m![256 / ({ Symbol<Ring<In>> })];
type Parts<In> = m![In / 128 # ({ Symbol<Ring<In>> })];
type Share<In> = m![In % 128];
type Slices<In, Out> = m![Out / ({ B<In, Out> }) # ({ Rings<In> }), { Parts<In> }];
type Reduced<In, Out> = m![Out / ({ B<In, Out> }) # ({ Rings<In> }), 1 # ({ Symbol<Ring<In>> })];

/// The matrix rows of a tile, and the tiles of a block.
type Tall<In, Out> = m![Out % ({ Symbol<Height<In, Out>> })];
type Stack<In, Out> = m![Out % ({ B<In, Out> }) / ({ Symbol<Height<In, Out>> })];
type Placed<In, Out> = m![1 #{!} ({ Stack<In, Out> }), { Tall<In, Out> }];
type Weight<C, K, In, Out> =
    DmTensor<bf16, C, K, Slices<In, Out>, m![{ Tall<In, Out> }, { Share<In> }]>;

impl<In: AxisName, Out: AxisName> Height<In, Out> {
    /// Tile `at` of `weight`, on each cluster of `K`.
    #[inline(always)]
    fn land<C: M, K: M>(
        device: &mut Device,
        weight: &HbmTensor<bf16, C, m![Out, In]>,
        at: usize,
    ) -> Weight<C, K, In, Out> {
        let weight = contramap::<
            DmTensor<bf16, C, Both, Slices<In, Out>, m![{ Tall<In, Out> }, { Share<In> }]>,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            view::tile::<
                Stack<In, Out>,
                1,
                m![Out / ({ B<In, Out> }), { Tall<In, Out> } # ({ B<In, Out> }), In],
                _,
            >(weight.view(), at),
        );
        // Both clusters hold the tile, whichever rows each multiplies.
        view::relabel(weight)
    }
}

// The rows of a tile, eight of a cluster's in each slice that a product leaves in.
axes![RowTile = 128];

/// The tiles of the rows, in row order.
type Ts<R> = Symbol<Tiles<R, RowTile>>;
type Halves = m![RowTile / 64];
type Landed<C, In, Out> =
    DmTensor<bf16, C, Halves, Slices<In, Out>, m![RowTile % 64, { Share<In> }]>;
type Register<C, In, Out> = TrfTensor<
    bf16,
    C,
    Halves,
    Slices<In, Out>,
    m![RowTile % 8],
    m![RowTile % 64 / 8, { Share<In> }],
>;
type Product<C, In, Out> = DmTensor<
    bf16,
    C,
    Halves,
    m![Out / ({ B<In, Out> }) # ({ Rings<In> }), RowTile % 64 / 8 # ({ Symbol<Ring<In>> })],
    m![RowTile % 8, { Tall<In, Out> }],
>;

impl RowTile {
    /// Tile `at` of `input`, a copy in every block's slices.
    #[inline(always)]
    fn land<In: AxisName, Out: AxisName, R: AxisName, C: M>(
        device: &mut Device,
        input: &HbmTensor<bf16, C, m![R, In]>,
        at: usize,
    ) -> Landed<C, In, Out> {
        let rows = contramap::<
            DmTensor<
                bf16,
                C,
                Halves,
                m![{ Rings<In> }, { Parts<In> }],
                m![RowTile % 64, { Share<In> }],
            >,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            view::tile::<Ts<R>, 1, m![1 # ({ Ts<R> }), RowTile, In], _>(
                view::relabel::<HbmTensorView<_, C, m![{ Ts<R> }, RowTile, In]>, _>(input.view()),
                at,
            ),
        );
        view::relabel(rows)
    }

    #[inline(always)]
    fn fill<In: AxisName, Out: AxisName, C: M>(
        device: &mut Device,
        rows: &Landed<C, In, Out>,
    ) -> Register<C, In, Out> {
        contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            rows.view(),
        )
    }

    /// A tile of rows by a tile of the matrix, each sum rounded once.
    #[inline(always)]
    fn multiply<In: AxisName, Out: AxisName, C: M>(
        device: &mut Device,
        weight: &Weight<C, Halves, In, Out>,
        rows: &Register<C, In, Out>,
    ) -> Product<C, In, Out> {
        contract(
            device,
            Contract::<
                Product<C, In, Out>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![{ Tall<In, Out> }, { Share<In> } / 16], m![In % 16]>,
                    Packets<
                        m![{ Tall<In, Out> }, { Share<In> } / 32, RowTile % 64 / 8],
                        m![In % 32],
                    >,
                    Packets<m![{ Tall<In, Out> }, RowTile % 64 / 8], m![1]>,
                    Packets<
                        m![{ Tall<In, Out> }, RowTile % 64 / 8],
                        m![RowTile % 8],
                        Turned<m![{ Tall<In, Out> } / 4, RowTile % 8], m![Out % 4]>,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.reduce_slices::<{ ReduceOp::Sum }, _, Tall<In, Out>>()
                    .plain()
            }),
            (weight.view(), rows, ()),
        )
    }

    /// Tile `at` of the rows, of the columns of the matrix's tile `tile`, into `output`.
    #[inline(always)]
    fn store<In: AxisName, Out: AxisName, R: AxisName, C: M>(
        device: &mut Device,
        product: &Product<C, In, Out>,
        output: &mut HbmTensor<bf16, C, m![R, Out]>,
        (at, tile): (usize, usize),
    ) {
        type Columns<In, Out> = m![Out / ({ B<In, Out> }), { Placed<In, Out> }];
        let output = view::relabel::<HbmTensorViewMut<_, C, m![{ Ts<R> }, RowTile, Out]>, _>(
            output.view_mut(),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                product.view(),
                view::tile::<
                    Stack<In, Out>,
                    1,
                    m![1 #{!} ({ Ts<R> }), RowTile, { Columns<In, Out> }],
                    _,
                >(
                    view::tile::<Ts<R>, 1, m![1 #{!} ({ Ts<R> }), RowTile, Out], _>(output, at),
                    tile,
                ),
            ),
        );
    }
}

/// Rows into rows, a tile at a time.
impl<In: AxisName, Out: AxisName, R: AxisName, C: M, W> Linear
    for (
        &HbmTensor<bf16, C, m![R, In]>,
        &W,
        &(),
        &mut HbmTensor<bf16, C, m![R, Out]>,
    )
where
    W: Borrow<HbmTensor<bf16, C, m![Out, In]>>,
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        const {
            assert!(
                Ring::<In>::SIZE >= 8,
                "a product's rows leave in eight slices"
            )
        };
        let (input, weight, (), output) = self;
        let last = const { <Ts<R> as M>::SIZE - 1 };
        for tile in 0..<Stack<In, Out> as M>::SIZE {
            let first = RowTile::land(device, input, 0);
            let weight = Height::<In, Out>::land(device, weight.borrow(), tile);
            let mut rows = RowTile::land(device, input, last.min(1));
            let mut register = RowTile::fill(device, &first);
            for at in 0..last {
                let product = RowTile::multiply(device, &weight, &register);
                register = RowTile::fill(device, &rows);
                rows = RowTile::land(device, input, (at + 2).min(last));
                RowTile::store(device, &product, output, (at, tile));
            }
            let product = RowTile::multiply(device, &weight, &register);
            RowTile::store(device, &product, output, (last, tile));
        }
    }
}

/// One row's FP32 product with each row of a matrix; `E` is the row where its tensor holds it.
impl<In: AxisName, Out: AxisName, E: M, C: M> Linear
    for (
        HbmTensorView<'_, bf16, C, E>,
        &HbmTensor<bf16, C, m![Out, In]>,
        &(),
    )
{
    type Output = HbmTensor<f32, C, m![Out]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> HbmTensor<f32, C, m![Out]> {
        let (input, weight, ()) = self;
        let input = contramap::<
            DmTensor<bf16, C, Both, m![{ Rings<In> }, { Parts<In> }], Share<In>>,
            { Transport::Tdma },
            (),
            _,
        >(device, input);
        let input: DmTensor<bf16, C, Both, Slices<In, Out>, Share<In>> = view::relabel(input);
        let input = contramap::<
            TrfTensor<bf16, C, Both, Slices<In, Out>, m![1], m![1, { Share<In> }]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, input.view());
        let mut sums: DmTensor<f32, C, Both, Reduced<In, Out>, m![Out % ({ B<In, Out> })]> = dm();
        for at in 0..<Stack<In, Out> as M>::SIZE {
            let weight = Height::<In, Out>::land::<C, Both>(device, weight, at);
            contract(
                &mut *device,
                Contract::<
                    DmTensor<f32, C, Both, Reduced<In, Out>, Placed<In, Out>>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<m![{ Tall<In, Out> }, { Share<In> } / 16], m![In % 16]>,
                        Packets<m![{ Tall<In, Out> }, { Share<In> } / 32], m![In % 32]>,
                        Packets<Tall<In, Out>, m![1]>,
                        Packets<
                            Tall<In, Out>,
                            m![1 # 8],
                            Turned<m![{ Tall<In, Out> } / 2], m![Out % 2]>,
                        >,
                    >,
                >::then(LaneMode::Interleaved, |x| {
                    x.reduce_slices::<{ ReduceOp::Sum }, _, Tall<In, Out>>()
                        .plain()
                }),
                (
                    weight.view(),
                    &input,
                    view::tile::<Stack<In, Out>, 1, Placed<In, Out>, _>(sums.view_mut(), at),
                ),
            );
        }
        contramap::<HbmTensor<f32, C, m![Out]>, { Transport::Tdma }, (), _>(device, &sums)
    }
}

/// One row's product with each row of a matrix, rounded once.
impl<In: AxisName, Out: AxisName, C: M> Linear
    for (
        &HbmTensor<bf16, C, m![In]>,
        &HbmTensor<bf16, C, m![Out, In]>,
        &(),
    )
{
    type Output = HbmTensor<bf16, C, m![Out]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> HbmTensor<bf16, C, m![Out]> {
        let (input, weight, bias) = self;
        let sums = linear(&mut *device, (input.view(), weight, bias));
        type Whole<D, C, Out> = DmTensor<D, C, Both, m![1 # 256], m![Out]>;
        let sums = contramap::<Whole<f32, C, Out>, { Transport::Tdma }, (), _>(device, &sums);
        let rounded: Whole<bf16, C, Out> = cast(&mut *device, sums);
        contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &rounded)
    }
}

/// A row read as its heads in order.
impl<In: AxisName, Out: AxisName, Heads: AxisName, Head: AxisName, C: M> Linear
    for (
        &HbmTensor<bf16, C, m![Heads, Head]>,
        &HbmTensor<bf16, C, m![Out, In]>,
        &(),
    )
{
    type Output = HbmTensor<bf16, C, m![Out]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> HbmTensor<bf16, C, m![Out]> {
        const { assert!(In::SIZE == Heads::SIZE * Head::SIZE) };
        let (input, weight, bias) = self;
        let input = view::alias::<m![In], _, _, _>(input);
        linear(device, (&*input, weight, bias))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::functional::normalization::tests::random;
    use crate::modules::linear;
    use crate::tensor::{Chip, Parameter, Weight, live::Rows};
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Samples = 640, Hidden = 2048, Text = 3840, Wide = 12288];

    #[device(chip = 1)]
    fn project<In: AxisName, Out: AxisName, R: AxisName>(
        device: &mut Device,
        linear: &linear::Linear<Weight<In, Out>>,
        input: &HbmTensor<bf16, Chip, m![R, In]>,
    ) -> HbmTensor<bf16, Chip, m![R, Out]> {
        let mut output = HbmTensor::new();
        linear.forward(device, (input, &mut output));
        output
    }

    #[device(chip = 1)]
    fn project_one<In: AxisName, Out: AxisName>(
        device: &mut Device,
        linear: &linear::Linear<HbmTensor<bf16, Chip, m![Out, In]>>,
        input: &HbmTensor<bf16, Chip, m![In]>,
    ) -> HbmTensor<bf16, Chip, m![Out]> {
        linear.forward(device, input)
    }

    /// Every output is the row's FP64 product, within its rounding to BF16.
    fn check(got: &[bf16], inputs: &[bf16], weight: &[bf16], width: usize) {
        let columns = weight.len() / width;
        for (row, input) in inputs.chunks_exact(width).enumerate() {
            for (column, weight) in weight.chunks_exact(width).enumerate().step_by(37) {
                let expected: f64 = (input.iter().zip(weight))
                    .map(|(x, w)| f64::from(x.to_f32()) * f64::from(w.to_f32()))
                    .sum();
                let got = f64::from(got[row * columns + column].to_f32());
                assert!(
                    (got - expected).abs() <= expected.abs() / 256.0 + 0.01,
                    "row {row} column {column}: {got} vs {expected}"
                );
            }
        }
    }

    async fn rows_match<In: AxisName, Out: AxisName, R: AxisName>() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let weight = random(Out::SIZE * In::SIZE, 0x9e37_79b9_7f4a_7c15);
        let inputs = random(R::SIZE * In::SIZE, 0x2545_f491_4f6c_dd1d);
        let linear = linear::Linear::new(
            Parameter::new(
                HostTensor::<bf16, m![Out, In]>::from_vec(weight.clone())
                    .to_hbm::<Chip, m![Out, In]>(&mut device.pdma)
                    .await
                    .unwrap(),
            ),
            (),
        );
        let input = HostTensor::<bf16, m![R, In]>::from_vec(inputs.clone())
            .to_hbm::<Chip, m![R, In]>(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(project, (&mut device, &linear, &input))
            .await
            .unwrap()
            .to_host::<m![R, Out]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        check(&output, &inputs, &weight, In::SIZE);
    }

    /// Rows of a resident matrix, and of one whose block takes several tiles.
    #[tokio::test(flavor = "current_thread")]
    async fn rows_match_the_product() {
        rows_match::<Samples, Text, Rows<512>>().await;
        rows_match::<Hidden, Wide, Rows<128>>().await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn one_row_matches_the_product() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let weight = random(Text::SIZE * Hidden::SIZE, 0x9e37_79b9_7f4a_7c15);
        let inputs = random(Hidden::SIZE, 0x2545_f491_4f6c_dd1d);
        let linear = linear::Linear::new(
            HostTensor::<bf16, m![Text, Hidden]>::from_vec(weight.clone())
                .to_hbm::<Chip, m![Text, Hidden]>(&mut device.pdma)
                .await
                .unwrap(),
            (),
        );
        let input = HostTensor::<bf16, m![Hidden]>::from_vec(inputs.clone())
            .to_hbm::<Chip, m![Hidden]>(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(project_one, (&mut device, &linear, &input))
            .await
            .unwrap()
            .to_host::<m![Text]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        check(&output, &inputs, &weight, Hidden::SIZE);
    }
}
