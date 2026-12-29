//! Pairwise reduction and residual add in the layout used for the final HBM write.

use super::{AllReduce, ChipMap, rounds};
use crate::Module;
use crate::ops::index::panels::Count;
use crate::ops::pointwise::{
    add::{Add, Term},
    cast::convert,
};
use crate::tensor::live::{BlockPrefix, Rows};
use crate::tensor::parallel::Parallel;
use furiosa_opt_std::prelude::*;

/// Chip-local rows whose pairwise all-reduce fuses into the following residual add.
pub struct Partial<R: AxisName, W: AxisName, B: AxisName, const N: usize>(
    BlockPrefix<Hidden<R, W, N>, R, B>,
);

impl<R: AxisName, W: AxisName, B: AxisName, const N: usize>
    Module<BlockPrefix<Hidden<R, W, N>, R, B>> for AllReduce<Parallel<N>>
{
    type Output = Partial<R, W, B, N>;

    fn forward(&self, _: &mut Device, input: BlockPrefix<Hidden<R, W, N>, R, B>) -> Self::Output {
        Partial(input)
    }
}

/// Residual and partial operands must share the same prefix block count; `residual` supplies it.
impl<'x, 'z, R: AxisName, W: AxisName, B: AxisName, const N: usize>
    Module<(
        &'x BlockPrefix<Hidden<R, W, N>, R, B>,
        &'z Partial<R, W, B, N>,
    )> for Add
{
    type Output = BlockPrefix<Hidden<R, W, N>, R, B>;

    fn forward(
        &self,
        device: &mut Device,
        (residual, partial): (
            &'x BlockPrefix<Hidden<R, W, N>, R, B>,
            &'z Partial<R, W, B, N>,
        ),
    ) -> Self::Output {
        let work = residual.with((residual.value(), partial.0.value()));
        residual.with(Module::forward(&PackedAdd, device, &work))
    }
}

type Tile = Rows<32>;
type Passes<R> = Symbol<Count<R, Tile>>;

type Clusters = m![Tile / 16];
type Slices<W> = m![Tile % 16 / 4, W / 128 # 64];
type Elements<W> = m![Tile % 4, W % 128];
type Time<W> = m![Tile % 4, W % 128 / 8];
type Lanes<W> = m![W % 8];
type Packed<D, W, const N: usize> = DmTensor<D, ChipMap<N>, Clusters, Slices<W>, Elements<W>>;
type Hidden<R, W, const N: usize> = HbmTensor<bf16, ChipMap<N>, m![R, W]>;

/// FP32 all-reduce followed by a BF16 residual add, in 32-row packed tiles.
struct PackedAdd;

impl<'a, R: AxisName, W: AxisName, B: AxisName, const N: usize>
    Module<&BlockPrefix<(&'a Hidden<R, W, N>, &'a Hidden<R, W, N>), R, B>> for PackedAdd
{
    type Output = Hidden<R, W, N>;

    fn forward(
        &self,
        device: &mut Device,
        input: &BlockPrefix<(&'a Hidden<R, W, N>, &'a Hidden<R, W, N>), R, B>,
    ) -> Self::Output {
        const { assert!(B::SIZE.is_multiple_of(Tile::SIZE)) };
        let &(residual, partial) = input.value();
        add_to(device, residual, partial, input.interval().count::<Tile>())
    }
}

fn add_to<R: AxisName, W: AxisName, const N: usize>(
    device: &mut Device,
    residual: &HbmTensor<bf16, ChipMap<N>, m![R, W]>,
    partial: &HbmTensor<bf16, ChipMap<N>, m![R, W]>,
    tiles: usize,
) -> HbmTensor<bf16, ChipMap<N>, m![R, W]> {
    const {
        assert!(R::SIZE > 0 && R::SIZE.is_multiple_of(Tile::SIZE));
        assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(128) && W::SIZE / 128 * 4 <= 256);
    }
    // SAFETY: the two row axes split contiguous row-major storage into passes.
    let (residual, rows) = unsafe {
        (
            residual
                .view()
                .reshape::<ChipMap<N>, m![{ Passes<R> }, Tile, W]>(),
            partial
                .view()
                .reshape::<ChipMap<N>, m![{ Passes<R> }, Tile, W]>(),
        )
    };
    type RowTile<R, W> = m![{ Passes<R> } = 1 # ({ Passes<R> }), Tile, W];
    let mut output: HbmTensor<bf16, ChipMap<N>, m![R, W]> = HbmTensor::new();
    for pass in 0..tiles {
        let tile: Packed<bf16, W, N> = rows
            .tile::<m![{ Passes<R> }], 1, RowTile<R, W>>(pass)
            .to_dm(&mut device.tdma);
        let mut sum = widen(device, &tile);
        #[unroll]
        for round in 0..const { rounds(N) } {
            sum = AllReduce::<Parallel<N>>::round(device, sum, round);
        }
        let rounded: Packed<bf16, W, N> = convert(device, sum);
        let residual: Packed<bf16, W, N> = residual
            .tile::<m![{ Passes<R> }], 1, RowTile<R, W>>(pass)
            .to_dm(&mut device.tdma);
        let added: Packed<bf16, W, N> =
            Add::of::<m![Tile % 4], m![W % 128 / 8], Lanes<W>, Term, _, _, _, _>(
                device,
                (&residual, &rounded),
            )
            .commit();
        // SAFETY: the output keeps the same row-major order as the input.
        let target = unsafe {
            output
                .view_mut()
                .reshape::<ChipMap<N>, m![{ Passes<R> }, Tile, W]>()
        };
        added.view().to_hbm_view(
            &mut device.tdma,
            target.tile::<m![{ Passes<R> }], 1, m![
                { Passes<R> } = 1 #{!} ({ Passes<R> }), Tile, W
            ]>(pass),
        );
    }
    output
}

fn widen<W: AxisName, const N: usize>(
    device: &mut Device,
    input: &Packed<bf16, W, N>,
) -> Packed<f32, W, N> {
    device
        .main
        .begin(input.view())
        .fetch::<Time<W>, Lanes<W>>()
        .fetch_cast::<f32>()
        .collect::<Time<W>, Lanes<W>>()
        .commit_trim::<Lanes<W>>()
        .commit()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::scalar::Value;
    use furiosa_opt_std::runtime::launch;

    axes![Capacity = 96, Width = 5120];
    type Chips = ChipMap<4>;
    type Operand = Hidden<Capacity, Width, 4>;
    type HostRows = m![{ Chips }, Capacity, Width];

    #[device(chip = 4)]
    fn reduce_add(
        device: &mut Device,
        residual: &Operand,
        partial: &Operand,
        count: &Value<m![4]>,
    ) -> Operand {
        let work = BlockPrefix::<(), Capacity, Tile>::read(count);
        PackedAdd.forward(device, &work.with((residual, partial)))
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
            let count: Value<m![4]> = HostTensor::<i32, m![1]>::from_vec([tiles as i32])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let actual = launch(
                reduce_add,
                (&mut device, &residual_rows, &partial_rows, &count),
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
