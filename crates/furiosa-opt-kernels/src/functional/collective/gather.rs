//! Every chip's part on every chip, the parts in chip order: chip-local vectors joined into one
//! vector, or the rows of each chip stacked into the rows of all chips.

use crate::functional::collective::{AllGather, ChipMap, Part, Rows, Shard};
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// The rows of `N` chips' parts of `S` rows each, the parts in chip order.
#[derive(Clone, Debug)]
pub struct Pieces<S, const N: usize>(PhantomData<S>);

impl<S: AxisName, const N: usize> AxisName for Pieces<S, N> {
    const NAME: Ident = Ident::new("Pieces");
    const SIZE: usize = N * S::SIZE;
}

/// All gathered rows arrive in one allocation.
#[derive(Clone, Copy, Debug, Default)]
pub struct Whole;

/// The first HEAD rows of every part, then K-1 tiles of T rows per part.
#[derive(Clone, Copy, Debug, Default)]
pub struct InTiles<const T: usize, const K: usize, const HEAD: usize>;

/// Rows of one part in a tile.
#[derive(Clone, Debug)]
pub struct TileRows<const T: usize>;

impl<const T: usize> AxisName for TileRows<T> {
    const NAME: Ident = Ident::new("TileRows");
    const SIZE: usize = T;
}

/// One independently allocated gather tile, with every chip's rows in chip order.
pub type Tile<D, const N: usize, W, const T: usize> = Rows<D, N, Pieces<TileRows<T>, N>, W>;

/// Allocates each tensor where the device creates its array.
pub(crate) struct Fresh<X>(pub(crate) X);

impl<D: Scalar, C: M, E: M> Default for Fresh<HbmTensor<D, C, E>> {
    fn default() -> Self {
        Self(HbmTensor::new())
    }
}

/// Independently arriving tiles of R rows from P parts. The first tile uses only
/// HEAD rows at the start of each part's T-row slot.
pub struct Tiled<X, R, const P: usize, const T: usize, const K: usize, const HEAD: usize>(
    pub(crate) [Fresh<X>; K],
    PhantomData<R>,
);

/// Each chip's part of the vector `V`, joined into `V` on every chip.
impl<D: MaterializableScalar, V: AxisName, const N: usize>
    AllGather<HbmTensor<D, ChipMap<N>, m![V]>>
    for HbmTensor<D, ChipMap<N>, m![{ Symbol<Part<V, N>> }]>
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> HbmTensor<D, ChipMap<N>, m![V]> {
        let input = self;
        const {
            assert!(V::SIZE == Part::<V, N>::SIZE * N);
            assert!(Part::<V, N>::SIZE > 0 && Part::<V, N>::SIZE % 1024 == 0);
        }
        let input = contramap::<
            DmTensor<
                D,
                ChipMap<N>,
                m![1 # 2],
                m![{ Symbol<Part<V, N>> } % 1024 / 4],
                m![{ Symbol<Part<V, N>> } / 1024, { Symbol<Part<V, N>> } % 4],
            >,
            { Transport::Tdma },
            (),
            _,
        >(device, &input);
        let parts = contramap::<
            DmTensor<
                _,
                Broadcast<N>,
                m![1 # 2],
                m![{ Symbol<Part<V, N>> } % 1024 / 4],
                m![
                    { Symbol<Shard<N>> }, { Symbol<Part<V, N>> } / 1024, { Symbol<Part<V, N>> } % 4
                ],
            >,
            { Transport::Tdma },
            (),
            _,
        >(device, &input);
        let output = contramap::<
            HbmTensor<_, _, m![{ Symbol<Shard<N>> }, { Symbol<Part<V, N>> }]>,
            { Transport::Tdma },
            (),
            _,
        >(device, &parts);
        // SAFETY: every chip holds the parts in chip order, which is the order of `V`.
        unsafe { output.reshape::<ChipMap<N>, m![V]>() }
    }
}

/// Each chip's `S` rows, stacked into the rows of all chips on every chip.
impl<D: MaterializableScalar, S: AxisName, W: AxisName, const N: usize>
    AllGather<Rows<D, N, Pieces<S, N>, W>> for &Rows<D, N, S, W>
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> Rows<D, N, Pieces<S, N>, W> {
        let input = self;
        let mut output: HbmTensor<D, Broadcast<N>, m![{ Symbol<Shard<N>> }, S, W]> =
            HbmTensor::new();
        contramap::<_, { Transport::Tdma }, (), _>(device, (input.view(), output.view_mut()));
        // SAFETY: every chip holds the parts in chip order, each its rows in order.
        unsafe { output.reshape() }
    }
}

/// The interval's rows of every chip, gathered in `K` tiles: `HEAD` rows, then `T` rows each.
impl<
    const N: usize,
    const T: usize,
    const K: usize,
    const HEAD: usize,
    D: MaterializableScalar,
    S: AxisName,
    W: AxisName,
> AllGather<Tiled<Tile<D, N, W, T>, Pieces<S, N>, N, T, K, HEAD>>
    for (&Rows<D, N, S, W>, Live<(), S>)
where
    [Fresh<Tile<D, N, W, T>>; K]: Default,
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> Tiled<Tile<D, N, W, T>, Pieces<S, N>, N, T, K, HEAD> {
        let (input, interval) = self;
        const { assert!(K > 0 && HEAD > 0 && HEAD <= T && HEAD + (K - 1) * T == S::SIZE) };
        type L<const T: usize> = Symbol<TileRows<T>>;
        type Slots<const N: usize, W, const T: usize> = m![{ Symbol<Shard<N>> }, { L<T> }, W];
        let mut tiles: [Fresh<Tile<D, N, W, T>>; K] = Default::default();
        if interval.rows() > 0 && interval.start() < HEAD {
            let source = input
                .view()
                .tile::<m![S], HEAD, m![S = ({ L<HEAD> }) # S, W]>(0)
                .relabel::<ChipMap<N>, m![{ L<HEAD> } # S, W]>();
            let target = tiles[0]
                .0
                .view_mut()
                .relabel::<Broadcast<N>, Slots<N, W, T>>()
                .tile::<m![{ L<T> }], HEAD, m![
                    { Symbol<Shard<N>> },
                    { L<T> } = ({ L<HEAD> }) #{!} ({ L<T> }),
                    W
                ]>(0)
                .relabel::<Broadcast<N>, m![{ Symbol<Shard<N>> }, { L<HEAD> } #{!} ({ L<T> }), W]>(
                );
            contramap::<_, { Transport::Tdma }, (), _>(device, (source, target));
        }
        #[unroll]
        for t in 0..K - 1 {
            let begin = HEAD + T * t;
            if interval.rows() > 0
                && interval.start() < begin + T
                && interval.start() + interval.rows() > begin
            {
                let source = input
                    .view()
                    .tile::<m![S], T, m![S = ({ L<T> }) # S, W]>(HEAD + T * t)
                    .relabel::<ChipMap<N>, m![{ L<T> } # S, W]>();
                let target = tiles[t + 1]
                    .0
                    .view_mut()
                    .relabel::<Broadcast<N>, Slots<N, W, T>>();
                contramap::<_, { Transport::Tdma }, (), _>(device, (source, target));
            }
        }
        Tiled(tiles, PhantomData)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::functional::collective::tests::{Small, value};
    use crate::modules::collective::AllGather;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Vocabulary = 131072, Width = 5376];

    #[device(chip = 2)]
    fn gather(
        device: &mut Device,
        input: HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Part<Vocabulary, 2>> }]>,
    ) -> HbmTensor<bf16, ChipMap<2>, m![Vocabulary]> {
        AllGather::<2>::default().forward(device, input)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn preserves_vocabulary_order() {
        type Local = Part<Vocabulary, 2>;
        let mut device = crate::tests::open(gather.topology());
        let values: Vec<_> = (0..Vocabulary::SIZE)
            .map(|i| {
                bf16::from_f32(
                    f32::from(u16::try_from(i % 251).unwrap())
                        + 512.0 * f32::from(u16::try_from(i / Local::SIZE).unwrap()),
                )
            })
            .collect();
        let input: HbmTensor<bf16, ChipMap<2>, m![Local]> =
            HostTensor::<bf16, m![{ Symbol<Shard<2>> }, Local]>::from_vec(values.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let output = launch(gather, (&mut device, input)).await.unwrap();
        let output = output
            .to_host::<m![{ Symbol<Shard<2>> }, Vocabulary]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for chip in output.chunks_exact(Vocabulary::SIZE) {
            assert_eq!(chip, values);
        }
    }

    #[device(chip = 4)]
    fn gather_small(
        device: &mut Device,
        input: &Rows<bf16, 4, Small, Width>,
    ) -> Rows<bf16, 4, Pieces<Small, 4>, Width> {
        AllGather::<4>::default().forward(device, input)
    }

    /// The gathered rows are every chip's part in chip order, on every chip.
    #[tokio::test(flavor = "current_thread")]
    async fn gathers_the_parts() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(gather_small.topology());
        let (rows, width) = (Small::SIZE, Width::SIZE);
        let parts: Vec<bf16> = (0..4 * rows)
            .flat_map(|row| (0..width).map(move |column| value(row, column)))
            .collect();
        let input = HostTensor::<bf16, m![{ Symbol<Shard<4>> }, Small, Width]>::from_vec(parts)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let gathered = launch(gather_small, (&mut device, &input))
            .await
            .unwrap()
            .to_host::<m![{ Symbol<Shard<4>> }, { Symbol<Pieces<Small, 4>> }, Width]>(
                &mut device.pdma,
            )
            .await
            .unwrap()
            .into_vec();
        for (chip, rows) in gathered.chunks_exact(4 * rows * width).enumerate() {
            for (at, got) in rows.iter().enumerate() {
                assert_eq!(
                    *got,
                    value(at / width, at % width),
                    "chip {chip} element {at}"
                );
            }
        }
    }
}
