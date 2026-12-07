//! Pairwise reduction and residual add in the layout used for the final HBM write.

use super::{AllReduce, ChipMap};
use crate::Op;
use crate::ops::pointwise::{
    add::{Add, Term},
    cast::convert,
};
use crate::specialize::collective;
use crate::tensor::{axis::Rows, live::BlockPrefix, parallel::Parallel};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

axes![Two = 2];
type Tile = Rows<32>;
#[derive(Clone, Debug)]
struct Passes<R>(PhantomData<R>);

impl<R: AxisName> AxisName for Passes<R> {
    const NAME: Ident = Ident::new("PackedReductionPasses");
    const SIZE: usize = R::SIZE / Tile::SIZE;
}

type Clusters = m![Tile / 16];
type Slices<W> = m![Tile % 16 / 4, W / 128 # 64];
type Elements<W> = m![Tile % 4, W % 128];
type Time<W> = m![Tile % 4, W % 128 / 8];
type Lanes<W> = m![W % 8];
type Packed<D, W, const N: usize> = DmTensor<D, ChipMap<N>, Clusters, Slices<W>, Elements<W>>;

/// FP32 all-reduce followed by a BF16 residual add, in 32-row packed tiles.
pub(crate) struct PackedAdd;

type Hidden<R, W, const N: usize> = HbmTensor<bf16, ChipMap<N>, m![R, W]>;

impl<'a, R: AxisName, W: AxisName, B: AxisName, const N: usize>
    Op<&BlockPrefix<(&'a Hidden<R, W, N>, &'a Hidden<R, W, N>), R, B>> for PackedAdd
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
        assert!(R::SIZE.is_multiple_of(Tile::SIZE));
        assert!(W::SIZE.is_multiple_of(128) && W::SIZE / 128 * 4 <= 256);
    }
    // SAFETY: the two row axes split contiguous row-major storage into passes.
    let (residual, rows) = unsafe {
        (
            residual
                .view()
                .reshape::<ChipMap<N>, m![{ Symbol<Passes<R>> }, Tile, W]>(),
            partial
                .view()
                .reshape::<ChipMap<N>, m![{ Symbol<Passes<R>> }, Tile, W]>(),
        )
    };
    type RowTile<R, W> = m![{ Symbol<Passes<R>> } = 1 # ({ Symbol<Passes<R>> }), Tile, W];
    let mut output: HbmTensor<bf16, ChipMap<N>, m![R, W]> = HbmTensor::new();
    for pass in 0..tiles {
        let tile: Packed<bf16, W, N> = rows
            .tile::<m![{ Symbol<Passes<R>> }], 1, RowTile<R, W>>(pass)
            .to_dm(&mut device.tdma);
        let mut sum = widen(device, &tile);
        #[unroll]
        for round in 0..const { collective::rounds(N) } {
            sum = reduce::<W, N>(device, sum, round);
        }
        let rounded: Packed<bf16, W, N> = convert(device, sum);
        let residual: Packed<bf16, W, N> = residual
            .tile::<m![{ Symbol<Passes<R>> }], 1, RowTile<R, W>>(pass)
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
                .reshape::<ChipMap<N>, m![{ Symbol<Passes<R>> }, Tile, W]>()
        };
        added.view().to_hbm_view(
            &mut device.tdma,
            target.tile::<m![{ Symbol<Passes<R>> }], 1, m![
                { Symbol<Passes<R>> } = 1 #{!} ({ Symbol<Passes<R>> }), Tile, W
            ]>(pass),
        );
    }
    output
}

fn reduce<W: AxisName, const N: usize>(
    device: &mut Device,
    input: Packed<f32, W, N>,
    round: usize,
) -> Packed<f32, W, N> {
    let peer = input
        .chip_shuffle(const { AllReduce::<Parallel<N>>::partners() }[round])
        .to_dm::<Elements<W>>(&mut device.tdma);
    let mut pair =
        DmTensor::<f32, ChipMap<N>, Clusters, Slices<W>, m![Two, { Elements<W> }]>::new();
    input.view().to_dm_view(
        &mut device.tdma,
        pair.view_mut()
            .tile::<m![Two], 1, m![Two = 1 #{!} 2, { Elements<W> }]>(0),
    );
    peer.view().to_dm_view(
        &mut device.tdma,
        pair.view_mut()
            .tile::<m![Two], 1, m![Two = 1 #{!} 2, { Elements<W> }]>(1),
    );
    let low = pair
        .chip_slice::<m![Two], Elements<W>>(
            const { AllReduce::<Parallel<N>>::selections(false) }[round],
        )
        .to_dm::<Elements<W>>(&mut device.tdma);
    let high = pair
        .chip_slice::<m![Two], Elements<W>>(
            const { AllReduce::<Parallel<N>>::selections(true) }[round],
        )
        .to_dm::<Elements<W>>(&mut device.tdma);
    Add.forward(device, (low.view(), high.view()))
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
        count: &Value<Chips>,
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
        let host = |sample: &dyn Fn(usize, usize) -> bf16| {
            HostTensor::<bf16, HostRows>::from_vec(
                (0..4 * stride).map(|index| sample(index / stride, index % stride)),
            )
        };
        let mut device = crate::tests::open(reduce_add.topology());
        let partial_rows = host(&partial).to_hbm(&mut device.pdma).await.unwrap();
        let residual_rows = host(&residual).to_hbm(&mut device.pdma).await.unwrap();
        let count = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![2; 4])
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
            for (index, got) in rows.iter().take(2 * Tile::SIZE * Width::SIZE).enumerate() {
                // The scalar oracle retains the shared reduction's two FP32 pairwise rounds
                // and narrows to BF16 before adding the residual.
                let [a, b, c, d] = std::array::from_fn(|peer| partial(peer, index).to_f32());
                let reduced = bf16::from_f32((a + b) + (c + d));
                let want = bf16::from_f32(reduced.to_f32() + residual(chip, index).to_f32());
                assert_eq!(got.to_bits(), want.to_bits(), "chip {chip}, cell {index}");
            }
        }
    }
}
