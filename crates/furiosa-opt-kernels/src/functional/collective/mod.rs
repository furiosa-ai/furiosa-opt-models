//! Collectives over the chips of a placement: chip-local vectors summed with a canonical FP32
//! reduction tree, every chip's part gathered onto every chip, or each chip's columns exchanged
//! for another chip's rows.

use crate::functional::elementwise::add;
use crate::functional::linear::panels::Count;
use crate::primitives::order::Packets;
use crate::primitives::{Map, Transport, contramap, map};
use crate::tensor::{dm, hbm, prelude::*, scalar::Readable, view};
pub use gather::{InTiles, Pieces, TileRows, Tiled, Whole};
use std::marker::PhantomData;

pub(crate) mod gather;
pub mod packed;

/// A slice's four columns of every 1024, of every row of `Lead`.
type RowColumns<Lead, W> = Packets<m![{ Lead }, W / 1024], m![W % 4 # 8], m![W % 4]>;

/// The sum of rows `Lead` over `N` chips.
struct Sum<Lead, W, const N: usize>(PhantomData<(Lead, W)>);

// The chips whose parts make up the rows, as an axis of the rows.
axes![Two = 2];

/// Two- or four-chip shard coordinates supported by the collective layouts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shard<const N: usize>;

impl<const N: usize> AxisName for Shard<N> {
    const NAME: Ident = Ident::new("Chips");

    const SIZE: usize = {
        assert!(N == 2 || N == 4);
        N
    };
}

/// One shard's equal share of a feature axis, retaining its axis name.
pub struct Part<W, const N: usize>(PhantomData<W>);

impl<W: AxisName, const N: usize> AxisName for Part<W, N> {
    const NAME: Ident = W::NAME;

    const SIZE: usize = {
        assert!(W::SIZE.is_multiple_of(Shard::<N>::SIZE));
        W::SIZE / Shard::<N>::SIZE
    };
}

/// `N` chips, each with a part or a copy of its own.
pub type ChipMap<const N: usize> = m![{ Symbol<Shard<N>> }];
pub(crate) type Rows<D, const N: usize, R, W> = HbmTensor<D, ChipMap<N>, m![R, W]>;
type ReductionSlices<W> = m![W % 1024 / 128, W % 128 / 4];
/// A chip's rows in the sum's layout: each slice one part of every row.
type RowsLocal<D, Chips, Lead, W> =
    DmTensor<D, Chips, m![1 # 2], ReductionSlices<W>, m![{ Lead }, W / 1024, W % 4]>;

/// The rows one pass of a sum of rows takes: the partner's rows of a pass take one 32-byte VRF
/// packet for each row and kilofeature, at most 4 KiB.
#[derive(Clone, Debug)]
struct Tile<R, W>(PhantomData<(R, W)>);

impl<R: AxisName, W: AxisName> AxisName for Tile<R, W> {
    const NAME: Ident = Ident::new("SumRows");
    const SIZE: usize = {
        let mut rows = 4096 / (32 * (W::SIZE / 1024));
        while !R::SIZE.is_multiple_of(rows) {
            rows -= 1;
        }
        rows
    };
}

/// A chip's part of a sum, by what it holds: [`all_reduce`].
pub trait AllReduce {
    type Output;

    fn execute(self, device: &mut Device) -> Self::Output;
}

/// A chip's part of a whole, by what it holds: [`all_gather`].
pub trait AllGather<Out> {
    fn execute(self, device: &mut Device) -> Out;
}

/// The passes of a sum of rows.
type Passes<R, W> = Symbol<Count<R, Tile<R, W>>>;

impl<Lead: M + 'static, W: AxisName, const N: usize> Sum<Lead, W, N> {
    /// The chips' `input` summed in FP32, a pair of chips a round.
    fn of<D: Readable>(
        device: &mut Device,
        input: RowsLocal<D, ChipMap<N>, Lead, W>,
    ) -> RowsLocal<f32, ChipMap<N>, Lead, W> {
        const { assert!(W::SIZE > 0 && W::SIZE % 1024 == 0 && W::SIZE <= 32768) };
        let mut sum = contramap::<
            RowsLocal<f32, ChipMap<N>, Lead, W>,
            { Transport::Direct(Tu::Main) },
            RowColumns<Lead, W>,
            _,
        >(&mut *device, input.view());
        #[unroll]
        for round in 0..Shard::<N>::ROUNDS {
            let (low, high) = Shard::<N>::exchange(device, sum, round);
            let high = contramap::<
                VrfTensor<
                    f32,
                    ChipMap<N>,
                    m![1 # 2],
                    ReductionSlices<W>,
                    m![{ Lead }, W / 1024, W % 4 # 8],
                >,
                { Transport::Direct(Tu::Sub) },
                RowColumns<Lead, W>,
                _,
            >(&mut *device, high.view());
            // Both partners use low + high, including when NaN operand order matters.
            sum = map(
                device,
                Map::<RowsLocal<f32, ChipMap<N>, Lead, W>, RowColumns<Lead, W>>::fours(|low| {
                    low.add(&high)
                }),
                low.view(),
            );
        }
        sum
    }

    /// `sum` rounded once to BF16.
    fn round(
        device: &mut Device,
        sum: RowsLocal<f32, ChipMap<N>, Lead, W>,
    ) -> RowsLocal<bf16, ChipMap<N>, Lead, W> {
        map(
            device,
            Map::<RowsLocal<bf16, ChipMap<N>, Lead, W>, RowColumns<Lead, W>>::cast(),
            sum.view(),
        )
    }
}

macro_rules! sums {
    ($($D:ty => |$device:ident, $sum:ident| $round:expr),*) => {$(
        /// The sum of the chips' vectors, on every chip.
        impl<W: AxisName, const N: usize> AllReduce for &HbmTensor<$D, ChipMap<N>, m![W]> {
            type Output = HbmTensor<$D, ChipMap<N>, m![W]>;

            #[inline(always)]
            fn execute(self, $device: &mut Device) -> Self::Output {
                let input = contramap::<
                    RowsLocal<$D, ChipMap<N>, m![1], W>, { Transport::Tdma }, (), _,
                >($device, self);
                let $sum = Sum::<m![1], W, N>::of($device, input);
                let $sum = $round;
                contramap::<Self::Output, { Transport::Tdma }, (), _>($device, &$sum)
            }
        }

        /// Every row summed over the chips as a vector is.
        impl<R: AxisName, W: AxisName, const N: usize> AllReduce
            for &HbmTensor<$D, ChipMap<N>, m![R, W]>
        {
            type Output = HbmTensor<$D, ChipMap<N>, m![R, W]>;

            #[inline(always)]
            fn execute(self, $device: &mut Device) -> Self::Output {
                type Tiles<R, W> = m![{ Passes<R, W> }, { Symbol<Tile<R, W>> }, W];
                let rows = view::relabel::<HbmTensorView<_, ChipMap<N>, Tiles<R, W>>, _>(self.view());
                let mut output: Self::Output = hbm();
                for pass in 0..<Passes<R, W> as M>::SIZE {
                    let tile = contramap::<
                        RowsLocal<$D, ChipMap<N>, m![{ Symbol<Tile<R, W>> }], W>,
                        { Transport::Tdma },
                        (),
                        _,
                    >(
                        $device,
                        view::tile::<Passes<R, W>, 1, m![
                            { Passes<R, W> } = 1 # ({ Passes<R, W> }),
                            { Symbol<Tile<R, W>> },
                            W
                        ], _>(rows.clone(), pass),
                    );
                    let $sum = Sum::<m![{ Symbol<Tile<R, W>> }], W, N>::of($device, tile);
                    let target = view::relabel::<
                        HbmTensorViewMut<_, ChipMap<N>, Tiles<R, W>>, _,
                    >(output.view_mut());
                    let $sum = $round;
                    contramap::<_, { Transport::Tdma }, (), _>(
                        $device,
                        (
                            $sum.view(),
                            view::tile::<Passes<R, W>, 1, m![
                                { Passes<R, W> } = 1 #{!} ({ Passes<R, W> }),
                                { Symbol<Tile<R, W>> },
                                W
                            ], _>(target, pass),
                        ),
                    );
                }
                output
            }
        }
    )*};
}

sums!(f32 => |device, sum| sum, bf16 => |device, sum| Sum::round(device, sum));

impl<const N: usize> Shard<N> {
    /// Rounds of an all-reduce over the chips, a power of two.
    const ROUNDS: usize = {
        assert!(
            N.is_power_of_two(),
            "a pairwise all-reduce pairs the chips bit by bit"
        );
        N.ilog2() as usize
    };

    /// Each chip's partner in each round: round `r` pairs the chips whose indices differ in bit
    /// `r`. The first [`Self::ROUNDS`] of the `N` rows are the rounds.
    const fn partners() -> [[usize; N]; N] {
        let mut partners = [[0; N]; N];
        let (mut round, mut mask) = (0, 1);
        while mask < N {
            let mut chip = 0;
            while chip < N {
                partners[round][chip] = chip ^ mask;
                chip += 1;
            }
            (round, mask) = (round + 1, mask * 2);
        }
        partners
    }

    /// Where each chip finds, in each round, the partial of the pair's chip whose round bit is
    /// `high`: its own (0) or its partner's (1).
    const fn selections(high: bool) -> [[usize; N]; N] {
        let mut selections = [[0; N]; N];
        let (mut round, mut mask) = (0, 1);
        while mask < N {
            let mut chip = 0;
            while chip < N {
                selections[round][chip] = if (chip & mask != 0) == high { 0 } else { 1 };
                chip += 1;
            }
            (round, mask) = (round + 1, mask * 2);
        }
        selections
    }

    /// Both partials of each chip's pair in round `round`, the lower chip's first.
    #[inline(always)]
    fn exchange<Cluster: M, Slice: M, E: M>(
        device: &mut Device,
        input: DmTensor<f32, ChipMap<N>, Cluster, Slice, E>,
        round: usize,
    ) -> (
        DmTensor<f32, ChipMap<N>, Cluster, Slice, E>,
        DmTensor<f32, ChipMap<N>, Cluster, Slice, E>,
    ) {
        let peer = contramap::<DmTensor<_, _, _, _, E>, { Transport::Tdma }, (), _>(
            device,
            (&input, const { Self::partners() }[round]),
        );
        let mut pair = dm::<f32, ChipMap<N>, Cluster, Slice, m![Two, { E }]>();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                input.view(),
                view::tile::<m![Two], 1, m![Two = 1 #{!} 2, { E }], _>(pair.view_mut(), 0),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                peer.view(),
                view::tile::<m![Two], 1, m![Two = 1 #{!} 2, { E }], _>(pair.view_mut(), 1),
            ),
        );
        let low = contramap::<DmTensor<_, _, _, _, E>, { Transport::Tdma }, (), _>(
            device,
            pair.chip_slice::<m![Two], E>(const { Self::selections(false) }[round]),
        );
        let high = contramap::<DmTensor<_, _, _, _, E>, { Transport::Tdma }, (), _>(
            device,
            pair.chip_slice::<m![Two], E>(const { Self::selections(true) }[round]),
        );
        (low, high)
    }

    /// One butterfly exchange and canonical `low + high` FP32 sum in any vector-aligned layout.
    #[inline(always)]
    fn round<Cluster: M, Slice: M, E: M + 'static>(
        device: &mut Device,
        input: DmTensor<f32, ChipMap<N>, Cluster, Slice, E>,
        round: usize,
    ) -> DmTensor<f32, ChipMap<N>, Cluster, Slice, E> {
        let (low, high) = Self::exchange(device, input, round);
        add(device, (low.view(), high.view()))
    }
}

/// The sum over the chips in a fixed order of FP32 pairs, rounded once, on every chip.
#[inline(always)]
pub fn all_reduce<A: AllReduce>(device: &mut Device, args: A) -> A::Output {
    args.execute(device)
}

/// Every chip's part on every chip, the parts in chip order.
#[inline(always)]
pub fn all_gather<Out, A: AllGather<Out>>(device: &mut Device, args: A) -> Out {
    args.execute(device)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Module;
    use crate::modules::collective::AllReduce;
    use furiosa_opt_std::runtime::launch;
    use std::iter;

    axes![Hidden = 5120, Attended = 7168, Width = 7168, Narrow = 512];

    #[derive(Clone, Debug)]
    pub(crate) struct Part4<const ROWS: usize>;

    impl<const ROWS: usize> AxisName for Part4<ROWS> {
        const NAME: Ident = Ident::new("Shard");
        const SIZE: usize = ROWS;
    }

    /// A chip's part of the rows.
    pub(crate) type Small = Part4<1024>;

    /// Element `(row, column)` of the rows of every chip: a value each neighbor differs in.
    pub(crate) fn value(row: usize, column: usize) -> bf16 {
        bf16::from_f32(f32::from(
            u16::try_from((row * 131 + column * 17) % 251).unwrap(),
        ))
    }

    #[device(chip = 2)]
    fn sum2(
        device: &mut Device,
        input: HbmTensor<f32, ChipMap<2>, m![Hidden]>,
    ) -> HbmTensor<f32, ChipMap<2>, m![Hidden]> {
        AllReduce::<2>.forward(device, input)
    }

    #[device(chip = 4)]
    fn sum4(
        device: &mut Device,
        input: HbmTensor<bf16, ChipMap<4>, m![Hidden]>,
    ) -> HbmTensor<bf16, ChipMap<4>, m![Hidden]> {
        AllReduce::<4>.forward(device, input)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn sums_two_chips() {
        let mut device = crate::tests::open(sum2.topology());
        let values: Vec<_> = (0_u16..2)
            .flat_map(|chip| {
                (0..Hidden::SIZE).map(move |i| {
                    f32::from(u16::try_from(i % 101).unwrap()) / 8.0 + f32::from(chip)
                })
            })
            .collect();
        let expected: Vec<_> = values[..Hidden::SIZE]
            .iter()
            .zip(&values[Hidden::SIZE..])
            .map(|(low, high)| (low + high).to_bits())
            .collect();
        let input = HostTensor::<f32, m![{ Symbol<Shard<2>> }, Hidden]>::from_vec(values)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(sum2, (&mut device, input))
            .await
            .unwrap()
            .to_host::<m![{ Symbol<Shard<2>> }, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for chip in output.chunks_exact(Hidden::SIZE) {
            assert_eq!(
                chip.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn rounds_after_sum() {
        let mut device = crate::tests::open(sum4.topology());
        let input = HostTensor::<bf16, m![{ Symbol<Shard<4>> }, Hidden]>::from_vec(
            [256.0_f32, 1.0, -256.0, 1.0]
                .into_iter()
                .flat_map(|value| iter::repeat_n(bf16::from_f32(value), Hidden::SIZE)),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let output = launch(sum4, (&mut device, input))
            .await
            .unwrap()
            .to_host::<m![{ Symbol<Shard<4>> }, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        assert!(output.iter().all(|value| *value == bf16::from_f32(2.0)));
    }
}
