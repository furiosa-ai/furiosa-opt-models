//! Pairwise reduction and residual add in the layout used for the final HBM write.

use crate::ops::collective::{AllReduce, ChipMap};
use crate::ops::pointwise::add::{Add, Term};
use crate::specialize::collective;
use crate::tensor::{axis::Rows, live::Live, parallel::Parallel};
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

/// Reduce the projection, round to BF16, then add the residual before the HBM store.
pub(super) fn add_to<R: AxisName, W: AxisName, const N: usize>(
    device: &mut Device,
    residual: &HbmTensor<bf16, ChipMap<N>, m![R, W]>,
    partial: &HbmTensor<bf16, ChipMap<N>, m![R, W]>,
    live: Live<(), R>,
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
    for pass in 0..live.count::<Tile>() {
        let tile: Packed<bf16, W, N> = rows
            .tile::<m![{ Symbol<Passes<R>> }], 1, RowTile<R, W>>(pass)
            .to_dm(&mut device.tdma);
        let mut sum = widen(device, &tile);
        #[unroll]
        for round in 0..const { collective::rounds(N) } {
            sum = reduce::<W, N>(device, sum, round);
        }
        let rounded = narrow(device, &sum);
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
    let high = device
        .sub
        .begin(high.view())
        .fetch::<Time<W>, Lanes<W>>()
        .collect::<Time<W>, Lanes<W>>()
        .to_vrf::<Elements<W>>();
    device
        .main
        .begin(low.view())
        .fetch::<Time<W>, Lanes<W>>()
        .collect::<Time<W>, Lanes<W>>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tile % 4, W % 128 / 4], m![W % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &high)
        .vector_widen_concat::<Time<W>, Lanes<W>>()
        .vector_final()
        .commit_trim::<Lanes<W>>()
        .commit()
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

fn narrow<W: AxisName, const N: usize>(
    device: &mut Device,
    input: &Packed<f32, W, N>,
) -> Packed<bf16, W, N> {
    device
        .main
        .begin(input.view())
        .fetch::<Time<W>, Lanes<W>>()
        .collect::<Time<W>, Lanes<W>>()
        .cast::<bf16, m![W % 8 # 16]>()
        .commit_trim::<Lanes<W>>()
        .commit()
}
