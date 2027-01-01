//! Pairwise reduction and residual add in the layout used for the final HBM write.

use crate::functional::collective::{AllReduce, ChipMap, Shard};
use crate::functional::elementwise::{Add, cast};
use crate::functional::linear::panels::Count;
use crate::primitives::order::Packets;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Transport, ZipWith, contramap, zip_with};
use crate::tensor::live::{Live, Rows};
use crate::tensor::{hbm, prelude::*, view};

/// Chip-local rows and the chips still to sum over: the pairwise all-reduce fuses into the following
/// residual add.
pub(crate) type Partial<R, W, B, const N: usize> = (Live<Hidden<R, W, N>, R, B>, Shard<N>);

type Tile = Rows<32>;
type Passes<R> = Symbol<Count<R, Tile>>;

type Clusters = m![Tile / 16];
type Slices<W> = m![Tile % 16 / 4, W / 128 # 64];
type Elements<W> = m![Tile % 4, W % 128];
type Lanes<W> = m![W % 8];
type Time<W> = m![Tile % 4, W % 128 / 8];
type Packed<D, W, const N: usize> = DmTensor<D, ChipMap<N>, Clusters, Slices<W>, Elements<W>>;
pub(crate) type Hidden<R, W, const N: usize> = HbmTensor<bf16, ChipMap<N>, m![R, W]>;

/// The chips' partial rows, whose sum the residual add takes with it.
impl<R: AxisName, W: AxisName, B: AxisName, const N: usize> AllReduce
    for Live<Hidden<R, W, N>, R, B>
{
    type Output = Partial<R, W, B, N>;

    #[inline(always)]
    fn execute(self, _: &mut Device) -> Self::Output {
        (self, Shard)
    }
}

/// The residual plus the chips' summed partial rows, in 32-row tiles; `residual` says which rows are
/// live, and both operands must share them.
impl<R: AxisName, W: AxisName, B: AxisName, const N: usize> Add
    for (&Live<Hidden<R, W, N>, R, B>, &Partial<R, W, B, N>)
{
    type Output = Live<Hidden<R, W, N>, R, B>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (live, (partial, _)) = self;
        let (residual, partial) = (live.value(), partial.value());
        const {
            assert!(B::SIZE.is_multiple_of(Tile::SIZE));
            assert!(R::SIZE > 0 && R::SIZE.is_multiple_of(Tile::SIZE));
            assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(128) && W::SIZE / 128 * 4 <= 256);
        }
        let (residual, rows) = (
            view::relabel::<HbmTensorView<_, ChipMap<N>, m![{ Passes<R> }, Tile, W]>, _>(
                residual.view(),
            ),
            view::relabel::<HbmTensorView<_, ChipMap<N>, m![{ Passes<R> }, Tile, W]>, _>(
                partial.view(),
            ),
        );
        type RowTile<R, W> = m![{ Passes<R> } = 1 # ({ Passes<R> }), Tile, W];
        let mut output: HbmTensor<bf16, ChipMap<N>, m![R, W]> = hbm();
        for pass in 0..live.interval().count::<Tile>() {
            let tile = contramap::<Packed<bf16, W, N>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<m![{ Passes<R> }], 1, RowTile<R, W>, _>(rows.clone(), pass),
            );
            let mut sum = contramap::<
                Packed<f32, W, N>,
                { Transport::Direct(Tu::Main) },
                Packets<Time<W>, Lanes<W>>,
                _,
            >(&mut *device, tile.view());
            #[unroll]
            for round in 0..Shard::<N>::ROUNDS {
                sum = Shard::<N>::round(device, sum, round);
            }
            let rounded: Packed<bf16, W, N> = cast(device, sum);
            let residual = contramap::<Packed<bf16, W, N>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<m![{ Passes<R> }], 1, RowTile<R, W>, _>(residual.clone(), pass),
            );
            let added: Packed<bf16, W, N> = zip_with(
                device,
                ZipWith::<Packed<bf16, W, N>, Interleave<m![Tile % 4], m![W % 128 / 8]>>::eights(
                    |pair| pair.zip_add(),
                ),
                (residual.view(), rounded.view()),
            );
            let target = view::relabel::<
                HbmTensorViewMut<_, ChipMap<N>, m![{ Passes<R> }, Tile, W]>,
                _,
            >(output.view_mut());
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    added.view(),
                    view::tile::<
                        m![{ Passes<R> }],
                        1,
                        m![ { Passes<R> } = 1 #{!} ({ Passes<R> }), Tile, W ],
                        _,
                    >(target, pass),
                ),
            );
        }
        live.with(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::elementwise::add;
    use crate::tensor::scalar::Index;
    use furiosa_opt_std::runtime::launch;

    axes![Capacity = 96, Width = 5120];
    type Chips = ChipMap<4>;
    type Operand = Hidden<Capacity, Width, 4>;
    type HostRows = m![{ Chips }, Capacity, Width];

    #[device(chip = 4)]
    fn reduce_add(
        device: &mut Device,
        residual: Operand,
        partial: Operand,
        count: &Index<m![4]>,
    ) -> Operand {
        let work = Live::<(), Capacity, Tile>::read_blocks(count);
        add(device, (&work.with(residual), &(work.with(partial), Shard))).into_value()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn rounds_the_peer_sum_before_adding_the_residual() {
        let partial = |chip: usize, index: usize| {
            let large = [0.875, 16.0, -16.0, 0.875][chip];
            bf16::from_f32(large + ((index * 13 + chip * 5) % 67) as f32 / 256.0)
        };
        let residual = |chip: usize, index: usize| {
            bf16::from_f32(((index + chip * 17) % 43) as f32 / 128.0 - 0.25)
        };
        let stride = Capacity::SIZE * Width::SIZE;
        let tile_len = Tile::SIZE * Width::SIZE;
        let host = |sample: &dyn Fn(usize, usize) -> bf16, poison_from: Option<usize>| {
            HostTensor::<bf16, HostRows>::from_vec((0..4 * stride).map(|index| {
                let offset = index % stride;
                if poison_from.is_some_and(|start| offset >= start) {
                    bf16::from_f32(f32::NAN)
                } else {
                    sample(index / stride, offset)
                }
            }))
        };
        let mut device = crate::tests::open(reduce_add.topology());
        for (tiles, poison_from) in [(2usize, None), (1usize, Some(tile_len))] {
            let partial_rows = host(&partial, poison_from)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let residual_rows = host(&residual, poison_from)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            // One count for all chips: they must take the same passes to exchange in pairs.
            let count: Index<m![4]> = HostTensor::<i32, m![1]>::from_vec([tiles as i32])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let actual = launch(
                reduce_add,
                (&mut device, residual_rows, partial_rows, &count),
            )
            .await
            .unwrap()
            .to_host::<HostRows>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
            for (chip, rows) in actual.chunks_exact(stride).enumerate() {
                for (index, got) in rows.iter().take(tiles * tile_len).enumerate() {
                    // Retain the shared reduction's two FP32 pairwise rounds before BF16 add.
                    let [a, b, c, d] = std::array::from_fn(|peer| partial(peer, index).to_f32());
                    let reduced = bf16::from_f32((a + b) + (c + d));
                    let want = bf16::from_f32(reduced.to_f32() + residual(chip, index).to_f32());
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "tiles {tiles}, chip {chip}, cell {index}"
                    );
                }
            }
        }
    }
}
