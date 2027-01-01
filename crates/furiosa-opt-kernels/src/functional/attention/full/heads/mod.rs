//! Head rows of a row sequence in HBM.

use crate::functional::normalization::RmsNorm;
use crate::primitives::order::{Lanes as _, Packets};
use crate::primitives::reduce::Along;
use crate::primitives::{Map, Reduce, Transport, contramap, map, reduce};
use crate::tensor::{dm, hbm, live::Live, prelude::*, view};
use std::marker::PhantomData;

/// The heads of a row of `Width` features, `Head` features each.
#[derive(Clone, Debug)]
pub(crate) struct Heads<Width, Head>(PhantomData<(Width, Head)>);

impl<Width: AxisName, Head: AxisName> AxisName for Heads<Width, Head> {
    const NAME: Ident = Ident::new("Heads");

    const SIZE: usize = {
        assert!(Head::SIZE > 0 && Width::SIZE % Head::SIZE == 0);
        assert!(Width::SIZE / Head::SIZE <= 64);
        Width::SIZE / Head::SIZE
    };
}

pub(crate) type H<Width, Head> = Symbol<Heads<Width, Head>>;

/// Heads of a row padded to the power of two whose slices a row spans.
#[derive(Clone, Debug)]
pub(crate) struct Padded<Width, Head>(PhantomData<(Width, Head)>);

impl<Width: AxisName, Head: AxisName> AxisName for Padded<Width, Head> {
    const NAME: Ident = Ident::new("Padded");
    const SIZE: usize = Heads::<Width, Head>::SIZE.next_power_of_two();
}

/// Rows one slice holds of a norm tile.
#[derive(Clone, Debug)]
pub(crate) struct Lanes<Count, Width, Head>(PhantomData<(Count, Width, Head)>);

impl<Count: AxisName, Width: AxisName, Head: AxisName> AxisName for Lanes<Count, Width, Head> {
    const NAME: Ident = Ident::new("NormLanes");
    const SIZE: usize = {
        let groups = 2 * 256 / Padded::<Width, Head>::SIZE;
        let mut lanes = 32;
        while lanes > 1 && !Count::SIZE.is_multiple_of(groups * lanes) {
            lanes /= 2;
        }
        assert!(
            Count::SIZE.is_multiple_of(groups * lanes),
            "rows come in whole norm tiles"
        );
        lanes
    };
}

/// Rows a cluster holds of a norm tile.
#[derive(Clone, Debug)]
pub(crate) struct Halves<Count, Width, Head>(PhantomData<(Count, Width, Head)>);

impl<Count: AxisName, Width: AxisName, Head: AxisName> AxisName for Halves<Count, Width, Head> {
    const NAME: Ident = Ident::new("NormHalves");
    const SIZE: usize = 256 / Padded::<Width, Head>::SIZE * Lanes::<Count, Width, Head>::SIZE;
}

/// Rows of a norm tile.
#[derive(Clone, Debug)]
pub(crate) struct Block<Count, Width, Head>(PhantomData<(Count, Width, Head)>);

impl<Count: AxisName, Width: AxisName, Head: AxisName> AxisName for Block<Count, Width, Head> {
    const NAME: Ident = Ident::new("NormBlock");
    const SIZE: usize = 2 * Halves::<Count, Width, Head>::SIZE;
}

type P<W, Head> = Symbol<Padded<W, Head>>;
type L<C, W, Head> = Symbol<Lanes<C, W, Head>>;
type Hb<C, W, Head> = Symbol<Halves<C, W, Head>>;
type B<C, W, Head> = Symbol<Block<C, W, Head>>;
/// The norm tiles of the rows, in row order.
type Bs<C, W, Head> = Symbol<super::Pieces<C, Block<C, W, Head>>>;
type Blocked<C, W, Head> = m![{ Bs<C, W, Head> }, { B<C, W, Head> }, { H<W, Head> }, Head];
/// A slice's rows of a norm tile.
type Rows<C, W, Head> = m![{ B<C, W, Head> } % ({ L<C, W, Head> })];
/// How `Q` rows of heads move through a norm's passes.
type Norm<Q, Head> = Packets<m![{ Q }, Head / 8], m![Head % 8]>;
type Cluster<C, W, Head> = m![{ B<C, W, Head> } / ({ Hb<C, W, Head> })];
/// Heads by row groups: a row's heads over the slices of its group.
type Groups<C, W, Head> = m![
    { H<W, Head> } # ({ P<W, Head> }),
    { B<C, W, Head> } % ({ Hb<C, W, Head> }) / ({ L<C, W, Head> })
];
type Part<C, W, Head, X = m![1]> = DmTensor<
    bf16,
    X,
    Cluster<C, W, Head>,
    Groups<C, W, Head>,
    m![{ B<C, W, Head> } % ({ L<C, W, Head> }), Head],
>;
type Statistic<C, W, Head, X = m![1]> = DmTensor<
    f32,
    X,
    Cluster<C, W, Head>,
    Groups<C, W, Head>,
    m![{ B<C, W, Head> } % ({ L<C, W, Head> }), 1 # 8],
>;
type Scalar<C, W, Head, X = m![1]> =
    VrfTensor<f32, X, Cluster<C, W, Head>, Groups<C, W, Head>, m![1 # 8]>;
/// A head's weight, a copy a slice.
type Gain<C, W, Head, X = m![1]> =
    VrfTensor<f32, X, Cluster<C, W, Head>, Groups<C, W, Head>, m![Head]>;
type RowOperand<C, W, Head, X = m![1]> = VrfTensor<
    f32,
    X,
    Cluster<C, W, Head>,
    Groups<C, W, Head>,
    m![{ B<C, W, Head> } % ({ L<C, W, Head> }), 1 # 8],
>;

pub(crate) mod tiles;

/// Every row of `input`, each head by its RMS and the shared gain `weight`.
impl<Head: AxisName, Width: AxisName, Count: AxisName, Chips: M> RmsNorm
    for (
        &HbmTensor<bf16, Chips, m![Count, Width]>,
        &HbmTensor<f32, Chips, m![Head]>,
        &HbmTensor<f32, Chips, m![1]>,
    )
{
    type Output = HbmTensor<bf16, Chips, m![Count, Width]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (input, weight, epsilon) = self;
        let (weight, epsilon) =
            Block::<Count, Width, Head>::operands::<Chips>(device, weight, epsilon);
        let tiles = <Bs<Count, Width, Head> as M>::SIZE;
        let last = tiles - 1;
        let mut output = hbm();
        let (mut current, mut next): (
            Part<Count, Width, Head, Chips>,
            Part<Count, Width, Head, Chips>,
        ) = (dm(), dm());
        let (mut kept, mut held): (
            Part<Count, Width, Head, Chips>,
            Part<Count, Width, Head, Chips>,
        ) = (dm(), dm());
        Block::fill(device, input, 0, &mut current);
        Block::fill(device, input, 1.min(last), &mut next);
        // An odd count's last pair normalizes the last tile twice.
        for pair in 0..tiles.div_ceil(2) {
            let at = 2 * pair;
            let first = Block::inverse(device, &current, &epsilon);
            let second = Block::inverse(device, &next, &epsilon);
            Block::scale(device, &current, (&weight, &first), &mut kept);
            Block::fill(device, input, (at + 2).min(last), &mut current);
            Block::drain(device, &kept, &mut output, at);
            Block::scale(device, &next, (&weight, &second), &mut held);
            Block::fill(device, input, (at + 3).min(last), &mut next);
            Block::drain(device, &held, &mut output, (at + 1).min(last));
        }
        output
    }
}

/// Normalize the whole norm tiles intersecting `input`, preserving all other output rows.
///
/// Each tile contains `2 * (256 / padded_heads) * lanes` rows, where `padded_heads` is
/// the next power of two of `Width / Head`, and `lanes` starts at 32 and halves until
/// the capacity is divisible by the tile size. Partial edge tiles must be initialized
/// in the input too; the returned interval does not grant access to that padding.
/// Aligned intervals read and write exactly their rows. Gains and epsilon stage once even
/// for empty work, but empty work reads no input rows and writes no output rows.
/// Allocation capacity never becomes initialized work.
impl<Head: AxisName, Count: AxisName, Width: AxisName, Chips: M> RmsNorm
    for (
        Live<&HbmTensor<bf16, Chips, m![Count, Width]>, Count>,
        &mut HbmTensor<bf16, Chips, m![Count, Width]>,
        &HbmTensor<f32, Chips, m![Head]>,
        &HbmTensor<f32, Chips, m![1]>,
    )
{
    type Output = Live<(), Count>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (input, output, weight, epsilon) = self;
        let (first_tile, tiles) = input.groups::<Block<Count, Width, Head>>();
        let input = input.with(*input.value());
        let (weight, epsilon) =
            Block::<Count, Width, Head>::operands::<Chips>(device, weight, epsilon);
        let last = tiles.max(1) - 1;
        let (mut current, mut next): (
            Part<Count, Width, Head, Chips>,
            Part<Count, Width, Head, Chips>,
        ) = (dm(), dm());
        let (mut kept, mut held): (
            Part<Count, Width, Head, Chips>,
            Part<Count, Width, Head, Chips>,
        ) = (dm(), dm());
        // Keep only row DMA conditional: staged VRF parameters remain outside runtime
        // control flow, including for empty work, as in the ordinary full-capacity path.
        for _ in 0..tiles.min(1) {
            Block::fill(device, input.value(), first_tile, &mut current);
            Block::fill(device, input.value(), first_tile + 1.min(last), &mut next);
        }
        // An odd count's last pair normalizes the last tile twice.
        #[expect(
            clippy::manual_div_ceil,
            reason = "a loop over a sum is allocated for exactly the envelope's trips"
        )]
        for pair in 0..(tiles + 1) / 2 {
            let at = 2 * pair;
            let first = Block::inverse(device, &current, &epsilon);
            let second = Block::inverse(device, &next, &epsilon);
            Block::scale(device, &current, (&weight, &first), &mut kept);
            Block::fill(
                device,
                input.value(),
                first_tile + (at + 2).min(last),
                &mut current,
            );
            Block::drain(device, &kept, output, first_tile + at);
            Block::scale(device, &next, (&weight, &second), &mut held);
            Block::fill(
                device,
                input.value(),
                first_tile + (at + 3).min(last),
                &mut next,
            );
            Block::drain(device, &held, output, first_tile + (at + 1).min(last));
        }
        input.with(())
    }
}

impl<C: AxisName, W: AxisName, Head: AxisName> Block<C, W, Head> {
    /// The head's weight and the epsilon, a copy a slice of each.
    #[inline(always)]
    fn operands<X: M>(
        device: &mut Device,
        weight: &HbmTensor<f32, X, m![Head]>,
        epsilon: &HbmTensor<f32, X, m![1]>,
    ) -> (Gain<C, W, Head, X>, Scalar<C, W, Head, X>) {
        let weight = contramap::<
            DmTensor<f32, X, Cluster<C, W, Head>, Groups<C, W, Head>, m![Head]>,
            { Transport::Tdma },
            (),
            _,
        >(device, weight);
        let weight = contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            weight.view(),
        );
        // One copy a slice, shared by its rows: a copy a row is written as one slow 32-byte
        // write each.
        let epsilon = contramap::<
            DmTensor<f32, X, Cluster<C, W, Head>, Groups<C, W, Head>, m![1 # 8]>,
            { Transport::Tdma },
            (),
            _,
        >(device, view::pad::<m![1 # 8], _>(epsilon.view()));
        let epsilon = contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            epsilon.view(),
        );
        (weight, epsilon)
    }

    /// Tile `at` of the rows into `part`.
    #[inline(always)]
    fn fill<X: M>(
        device: &mut Device,
        rows: &HbmTensor<bf16, X, m![C, W]>,
        at: usize,
        part: &mut Part<C, W, Head, X>,
    ) {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<
                    m![{ Bs<C, W, Head> }],
                    1,
                    m![ { Bs<C, W, Head> } = 1 # ({ Bs<C, W, Head> }), { B<C, W, Head> }, { H<W, Head> }, Head ],
                    _,
                >(
                    view::relabel::<HbmTensorView<_, X, Blocked<C, W, Head>>, _>(rows.view()),
                    at,
                ),
                part.view_mut(),
            ),
        );
    }

    /// `part` as tile `at` of the rows.
    #[inline(always)]
    fn drain<X: M>(
        device: &mut Device,
        part: &Part<C, W, Head, X>,
        rows: &mut HbmTensor<bf16, X, m![C, W]>,
        at: usize,
    ) {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                part.view(),
                view::tile::<
                    m![{ Bs<C, W, Head> }],
                    1,
                    m![ { Bs<C, W, Head> } = 1 #{!} ({ Bs<C, W, Head> }), { B<C, W, Head> }, { H<W, Head> }, Head ],
                    _,
                >(
                    view::relabel::<HbmTensorViewMut<_, X, Blocked<C, W, Head>>, _>(
                        rows.view_mut(),
                    ),
                    at,
                ),
            ),
        );
    }

    /// The reciprocal RMS of each head row of `part`.
    #[inline(always)]
    fn inverse<X: M>(
        device: &mut Device,
        part: &Part<C, W, Head, X>,
        epsilon: &Scalar<C, W, Head, X>,
    ) -> RowOperand<C, W, Head, X> {
        let mean: Statistic<C, W, Head, X> = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                Statistic<C, W, Head, X>,
                Along<Head, Norm<Rows<C, W, Head>, Head>, Rows<C, W, Head>>,
            >::on(
                |x| x.fours().square(),
                |sum| sum.div(const { Head::SIZE as f32 }).pad().plus(0.0f32),
            ),
            part.view(),
        );
        map(
        &mut *device,
        Map::<VrfTensor<f32, _, _, _, _>, Packets<Rows<C, W, Head>, m![1 # 8]>, { Tu::Sub }>::on(
            |x| x.first().add(epsilon).rsqrt().pad(),
        ),
        mean.view(),
    )
    }

    /// `part` by its rows' reciprocal RMS and the weight.
    #[inline(always)]
    fn scale<X: M>(
        device: &mut Device,
        part: &Part<C, W, Head, X>,
        (weight, inverse): (&Gain<C, W, Head, X>, &RowOperand<C, W, Head, X>),
        output: &mut Part<C, W, Head, X>,
    ) {
        map(
            device,
            Map::<Part<C, W, Head, X>, Norm<Rows<C, W, Head>, Head>>::fours(|x| {
                x.mul(inverse).mul1(weight)
            }),
            (part.view(), output.view_mut()),
        );
    }
}
