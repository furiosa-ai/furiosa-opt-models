//! Collectives over the chips of a placement: chip-local vectors summed with a canonical FP32
//! reduction tree, every chip's part gathered onto every chip, or each chip's columns exchanged
//! for another chip's rows.

use crate::Module;
use crate::functional::activation::elementwise::add::Add;

use crate::primitives::hardware::ve::Packets;
use crate::primitives::{Map, Transport, contramap, map};
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
pub use gather::{AllGather, InTiles, Pieces, Tile as GatherTile, TileRows, Tiled, Whole};
use std::marker::PhantomData;

mod gather;
pub mod packed;

/// A slice's four columns of every 1024.
type Columns<W> = Packets<m![W / 1024], m![W % 4 # 8], m![W % 4]>;
/// The same of every row.
type RowColumns<R, W> = Packets<m![R, W / 1024], m![W % 4 # 8], m![W % 4]>;

/// Sum chip-local vectors in a fixed pairwise f32 order and replicate the result on every chip.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct AllReduce<const N: usize>;

impl<D: Scalar, W: AxisName> Module<HbmTensor<D, m![1], m![W]>> for AllReduce<1> {
    type Output = HbmTensor<D, m![1], m![W]>;

    fn forward(&self, _: &mut Device, input: Self::Output) -> Self::Output {
        input
    }
}

/// One chip's rows are already the sum.
impl<D: Scalar, R: AxisName, W: AxisName> Module<HbmTensor<D, m![1], m![R, W]>> for AllReduce<1> {
    type Output = HbmTensor<D, m![1], m![R, W]>;

    fn forward(&self, _: &mut Device, input: Self::Output) -> Self::Output {
        input
    }
}

/// One chip's rows of a launch are already the sum.
impl<D: Scalar, C: M, S: M, E: M, R> Module<Live<DmTensor<D, m![1], C, S, E>, R>> for AllReduce<1> {
    type Output = Live<DmTensor<D, m![1], C, S, E>, R>;

    fn forward(&self, _: &mut Device, input: Self::Output) -> Self::Output {
        input
    }
}

impl<D: OutputScalar, W: AxisName, const N: usize> Module<HbmTensor<D, ChipMap<N>, m![W]>>
    for AllReduce<N>
{
    type Output = HbmTensor<D, ChipMap<N>, m![W]>;

    fn forward(&self, device: &mut Device, input: Self::Output) -> Self::Output {
        const {
            assert!(W::SIZE > 0 && W::SIZE % 1024 == 0 && W::SIZE <= 32768);
        }
        let input =
            contramap::<Local<D, ChipMap<N>, W>, { Transport::Tdma }, (), _>(device, &input);
        let input =
            contramap::<Local<f32, ChipMap<N>, W>, { Transport::Direct(Tu::Main) }, Columns<W>, _>(
                &mut *device,
                input.view(),
            );
        let mut sum = input;
        #[unroll]
        for round in 0..const { rounds(N) } {
            sum = self.reduce::<W>(device, sum, round);
        }
        let sum = D::narrow::<ChipMap<N>, W>(device, sum);
        contramap::<Self::Output, { Transport::Tdma }, (), _>(device, &sum)
    }
}

/// Every row summed over the chips as the vector sum is: FP32 pairwise rounds, then one narrowing.
impl<D: OutputScalar, R: AxisName, W: AxisName, const N: usize>
    Module<HbmTensor<D, ChipMap<N>, m![R, W]>> for AllReduce<N>
{
    type Output = HbmTensor<D, ChipMap<N>, m![R, W]>;

    fn forward(&self, device: &mut Device, input: Self::Output) -> Self::Output {
        type T<R, W> = Tile<R, W>;
        type Passes<R, W> = m![{ Symbol<Tiles<R, W>> }];
        const { assert!(W::SIZE > 0 && W::SIZE % 1024 == 0 && W::SIZE <= 32768) };
        // SAFETY: the passes split the rows in order; every cell keeps its address.
        let rows = unsafe {
            input
                .view()
                .reshape::<ChipMap<N>, m![{ Symbol<Tiles<R, W>> }, { Symbol<T<R, W>> }, W]>()
        };
        let mut output: HbmTensor<D, ChipMap<N>, m![R, W]> = HbmTensor::new();
        for pass in 0..<Passes<R, W> as M>::SIZE {
            let tile = contramap::<RowsLocal<D, ChipMap<N>, T<R, W>, W>, { Transport::Tdma }, (), _>(
                device,
                rows.tile::<Passes<R, W>, 1, m![
                    { Symbol<Tiles<R, W>> } = 1 # ({ Symbol<Tiles<R, W>> }),
                    { Symbol<T<R, W>> },
                    W
                ]>(pass),
            );
            let mut sum = contramap::<
                RowsLocal<f32, ChipMap<N>, T<R, W>, W>,
                { Transport::Direct(Tu::Main) },
                RowColumns<T<R, W>, W>,
                _,
            >(&mut *device, tile.view());
            #[unroll]
            for round in 0..const { rounds(N) } {
                sum = self.reduce_rows::<T<R, W>, W>(device, sum, round);
            }
            // SAFETY: as for the input.
            let target = unsafe {
                output
                    .view_mut()
                    .reshape::<ChipMap<N>, m![{ Symbol<Tiles<R, W>> }, { Symbol<T<R, W>> }, W]>()
            };
            let sum = D::narrow_rows::<ChipMap<N>, T<R, W>, W>(device, sum);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    sum.view(),
                    target.tile::<Passes<R, W>, 1, m![
                        { Symbol<Tiles<R, W>> } = 1 #{!} ({ Symbol<Tiles<R, W>> }),
                        { Symbol<T<R, W>> },
                        W
                    ]>(pass),
                ),
            );
        }
        output
    }
}

impl<const N: usize> AllReduce<N> {
    /// Each chip's partner in each round: round `r` pairs the chips whose indices differ in bit
    /// `r`. The first `rounds(N)` of the `N` rows are the rounds.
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
        let mut pair = DmTensor::<f32, ChipMap<N>, Cluster, Slice, m![Two, { E }]>::new();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                input.view(),
                pair.view_mut()
                    .tile::<m![Two], 1, m![Two = 1 #{!} 2, { E }]>(0),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                peer.view(),
                pair.view_mut()
                    .tile::<m![Two], 1, m![Two = 1 #{!} 2, { E }]>(1),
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
    pub(crate) fn round<Cluster: M, Slice: M, E: M + 'static>(
        device: &mut Device,
        input: DmTensor<f32, ChipMap<N>, Cluster, Slice, E>,
        round: usize,
    ) -> DmTensor<f32, ChipMap<N>, Cluster, Slice, E> {
        let (low, high) = Self::exchange(device, input, round);
        Add.forward(device, (low.view(), high.view()))
    }

    /// The pairwise sums of round `round`.
    fn reduce<W: AxisName>(
        &self,
        device: &mut Device,
        input: Local<f32, ChipMap<N>, W>,
        round: usize,
    ) -> Local<f32, ChipMap<N>, W> {
        let (low, high) = Self::exchange(device, input, round);
        let high = contramap::<
            VrfTensor<f32, ChipMap<N>, m![1 # 2], ReductionSlices<W>, m![W / 1024, W % 4 # 8]>,
            { Transport::Direct(Tu::Sub) },
            Columns<W>,
            _,
        >(&mut *device, high.view());
        // Both partners use low + high, including when NaN operand order matters.
        map(
            device,
            Map::<Local<f32, ChipMap<N>, W>, Columns<W>>::on(|low| low.narrow().add(&high).widen()),
            low.view(),
        )
    }

    /// The pairwise sums of round `round`, every row at once.
    fn reduce_rows<R: AxisName, W: AxisName>(
        &self,
        device: &mut Device,
        input: RowsLocal<f32, ChipMap<N>, R, W>,
        round: usize,
    ) -> RowsLocal<f32, ChipMap<N>, R, W> {
        let (low, high) = Self::exchange(device, input, round);
        let high = contramap::<
            VrfTensor<f32, ChipMap<N>, m![1 # 2], ReductionSlices<W>, m![R, W / 1024, W % 4 # 8]>,
            { Transport::Direct(Tu::Sub) },
            RowColumns<R, W>,
            _,
        >(&mut *device, high.view());
        // Both partners use low + high, including when NaN operand order matters.
        map(
            device,
            Map::<RowsLocal<f32, ChipMap<N>, R, W>, RowColumns<R, W>>::on(|low| {
                low.narrow().add(&high).widen()
            }),
            low.view(),
        )
    }
}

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
type Rows<D, const N: usize, R, W> = HbmTensor<D, ChipMap<N>, m![R, W]>;
type ReductionSlices<W> = m![W % 1024 / 128, W % 128 / 4];
type Local<D, Chips, W> = DmTensor<D, Chips, m![1 # 2], ReductionSlices<W>, m![W / 1024, W % 4]>;
/// A chip's rows in the sum's layout: each slice one part of every row.
type RowsLocal<D, Chips, R, W> =
    DmTensor<D, Chips, m![1 # 2], ReductionSlices<W>, m![R, W / 1024, W % 4]>;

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

/// The passes of a sum of rows.
#[derive(Clone, Debug)]
struct Tiles<R, W>(PhantomData<(R, W)>);

impl<R: AxisName, W: AxisName> AxisName for Tiles<R, W> {
    const NAME: Ident = Ident::new("SumPasses");
    const SIZE: usize = R::SIZE / Tile::<R, W>::SIZE;
}

/// Floating-point storage supported by the chip sum.
pub(crate) trait OutputScalar: MaterializableScalar + FetchCast<f32> {
    /// Convert the completed f32 reduction to its output element type.
    fn narrow<Chips: M, W: AxisName>(
        device: &mut Device,
        input: Local<f32, Chips, W>,
    ) -> Local<Self, Chips, W>;

    /// [`OutputScalar::narrow`] for every row of a sum of rows.
    fn narrow_rows<Chips: M, R: AxisName, W: AxisName>(
        device: &mut Device,
        input: RowsLocal<f32, Chips, R, W>,
    ) -> RowsLocal<Self, Chips, R, W>;
}

impl OutputScalar for f32 {
    fn narrow<Chips: M, W: AxisName>(
        _: &mut Device,
        input: Local<f32, Chips, W>,
    ) -> Local<Self, Chips, W> {
        input
    }

    fn narrow_rows<Chips: M, R: AxisName, W: AxisName>(
        _: &mut Device,
        input: RowsLocal<f32, Chips, R, W>,
    ) -> RowsLocal<Self, Chips, R, W> {
        input
    }
}

impl OutputScalar for bf16 {
    fn narrow<Chips: M, W: AxisName>(
        device: &mut Device,
        input: Local<f32, Chips, W>,
    ) -> Local<Self, Chips, W> {
        map(
            device,
            Map::<Local<Self, Chips, W>, Columns<W>>::cast(),
            input.view(),
        )
    }

    fn narrow_rows<Chips: M, R: AxisName, W: AxisName>(
        device: &mut Device,
        input: RowsLocal<f32, Chips, R, W>,
    ) -> RowsLocal<Self, Chips, R, W> {
        map(
            device,
            Map::<RowsLocal<Self, Chips, R, W>, RowColumns<R, W>>::cast(),
            input.view(),
        )
    }
}

/// Rounds of an all-reduce over `chips` chips, a power of two.
pub(crate) const fn rounds(chips: usize) -> usize {
    assert!(
        chips.is_power_of_two(),
        "a pairwise all-reduce pairs the chips bit by bit"
    );
    chips.ilog2() as usize
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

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
        AllReduce::<2>::default().forward(device, input)
    }

    #[device(chip = 4)]
    fn sum4(
        device: &mut Device,
        input: HbmTensor<bf16, ChipMap<4>, m![Hidden]>,
    ) -> HbmTensor<bf16, ChipMap<4>, m![Hidden]> {
        AllReduce::<4>::default().forward(device, input)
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
