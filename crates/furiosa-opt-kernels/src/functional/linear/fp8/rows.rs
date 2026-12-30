//! Eight rows through one block-scaled projection: each weight byte is loaded once for all of them.
//!
//! - A slice holds one owner's output rows over one panel, a run of whole 128-input blocks, so it
//!   streams only its panel's weights; an owner's panels lie on consecutive slices.
//! - Each row quantizes by its own 128-input groups' scales, and its codes are one of the slice's
//!   eight tensor lanes.
//! - A block's FP32 sum takes the row's activation scale, then the block's weight scale; the blocks
//!   add up within the slice and the panels across the owner's slices.

use super::block::{FLOOR, GROUP, Group, RECIPROCAL};
use crate::Module;
use crate::primitives::contract::Nest;
use crate::primitives::hardware::engine::{SLICES, VRF};
use crate::primitives::hardware::layout::Hbm;
use crate::primitives::hardware::ve::{Packets, Turned};
use crate::primitives::reduce::Along;
use crate::primitives::{
    Contract, Map, Monoid, Reduce, Transport, contract, contramap, map, reduce,
};
use crate::tensor::Chip;
use crate::tensor::live::Live;
use crate::tensor::quantization::{BlockScales, Quantization, Scaled};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// The most blocks a panel holds: eight rows of its codes then take half of the tensor registers.
const DEPTH: usize = 32;

/// The weight bytes of a slab that a slice holds.
const SLAB: usize = 64 * 1024;

/// How a projection's shape spreads over a cluster's slices.
struct Layout {
    /// The 128-input blocks of a panel.
    blocks: usize,
    /// The slices an owner's panels take, padded to a power of two.
    ring: usize,
    /// The output rows of an owner.
    rows: usize,
    /// The output rows of an owner that one weight slab carries.
    slab: usize,
}

impl Layout {
    /// The fewest blocks a panel, an even count so that a row of its FP32 scales fills whole 8-byte
    /// SRAM words, whose owner's panels fit a processing element's slices, else two
    /// elements', else the cluster's; the most rows a slab whose bytes and scales a slice holds.
    const fn of(inputs: usize, outputs: usize) -> Self {
        assert!(
            inputs.is_multiple_of(4 * GROUP),
            "each input half holds an even count of blocks"
        );
        let groups = inputs / GROUP;
        let (mut most, mut blocks) = (SLICES / 4, 2);
        while !groups.is_multiple_of(blocks) || (groups / blocks).next_power_of_two() > most {
            blocks += 2;
            if blocks > DEPTH {
                (most, blocks) = (2 * most, 2);
                assert!(
                    most <= SLICES,
                    "no panel of at most 32 blocks fits the slices"
                );
            }
        }
        let ring = (groups / blocks).next_power_of_two();
        let owners = 2 * SLICES / ring;
        assert!(
            outputs.is_multiple_of(8 * owners),
            "an owner holds whole pairs of four-row tiles"
        );
        let rows = outputs / owners;
        // Beside the activation scales, a flit a block, the registers hold a flit for each block's
        // scale of every four rows.
        let registers = VRF / 32 / blocks - 1;
        let bytes = SLAB / (4 * GROUP * blocks);
        let mut tiles = if registers < bytes { registers } else { bytes };
        while !(rows / 4).is_multiple_of(tiles) {
            tiles -= 1;
        }
        Self {
            blocks,
            ring,
            rows,
            slab: 4 * tiles,
        }
    }
}

/// The inputs of one panel.
#[derive(Clone, Debug)]
struct Panel<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for Panel<I, O> {
    const NAME: Ident = Ident::new("Panel");
    const SIZE: usize = Layout::of(I::SIZE, O::SIZE).blocks * GROUP;
}

/// The slices of one owner.
#[derive(Clone, Debug)]
struct Ring<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for Ring<I, O> {
    const NAME: Ident = Ident::new("Ring");
    const SIZE: usize = Layout::of(I::SIZE, O::SIZE).ring;
}

/// The output rows of one owner.
#[derive(Clone, Debug)]
struct Owned<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for Owned<I, O> {
    const NAME: Ident = Ident::new("Owned");
    const SIZE: usize = Layout::of(I::SIZE, O::SIZE).rows;
}

/// The output rows of one owner that a weight slab carries.
#[derive(Clone, Debug)]
struct Slab<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for Slab<I, O> {
    const NAME: Ident = Ident::new("Slab");
    const SIZE: usize = Layout::of(I::SIZE, O::SIZE).slab;
}

type Inputs<I, O> = m![I % ({ Symbol<Panel<I, O>> })];
type Blocks<I, O> = m![I % ({ Symbol<Panel<I, O>> }) / 128];
type Outputs<I, O> = m![O % ({ Symbol<Owned<I, O>> })];
type Slabs<I, O> = m![O % ({ Symbol<Owned<I, O>> }) / ({ Symbol<Slab<I, O>> })];
type Carried<I, O> = m![O % ({ Symbol<Slab<I, O>> })];

type Clusters<O> = m![O / (O / 2)];
type Owners<I, O> = m![O % (O / 2) / ({ Symbol<Owned<I, O>> })];
type Panels<I, O> = m![{ Owners<I, O> }, I / ({ Symbol<Panel<I, O>> }) # ({ Symbol<Ring<I, O>> })];
type Reduced<I, O> = m![{ Owners<I, O> }, 1 # ({ Symbol<Ring<I, O>> })];

type Sliced<D, I, O, E> = DmTensor<D, Chip, Clusters<O>, Panels<I, O>, E>;
type Register<I, O, E> = VrfTensor<f32, Chip, Clusters<O>, Panels<I, O>, E>;
type Rows<R, W> = HbmTensor<bf16, Chip, m![R, W]>;

/// The values of a panel's groups, row by row.
type Eighths<I, O, R> = Packets<
    m![R, { Blocks<I, O> }, Group / 8],
    m![Group % 8],
    m![Group % 8],
    m![R, { Blocks<I, O> }, Group / 16],
    m![Group % 16],
>;
/// The same block by block, so a fold leaves a block's rows together.
type ByBlock<I, O, R> = Packets<
    m![{ Blocks<I, O> }, R, Group / 8],
    m![Group % 8],
    m![Group % 8],
    m![{ Blocks<I, O> }, R, Group / 16],
    m![Group % 16],
>;
/// A slab's weights, a flit of inputs at a time.
type Flits<I, O> = Packets<m![{ Carried<I, O> }, { Inputs<I, O> } / 32], m![I % 32]>;
/// A slab's block sums.
type Sums<I, O> = m![{ Carried<I, O> }, { Blocks<I, O> }];

/// A block-scaled weight of one chip.
type Weight<I, O> = Scaled<
    HbmTensor<f8e4m3, Chip, m![O, I]>,
    HbmTensor<f32, Chip, BlockScales<I, O>>,
    { Quantization::FP8_BLOCK },
>;

/// Each live row projected as it would be alone; the live rows share one pass with the others.
impl<I: AxisName, O: AxisName, R: AxisName> Module<(Live<(), R>, &Rows<R, I>)> for Weight<I, O> {
    type Output = Rows<R, O>;

    fn forward(&self, device: &mut Device, (_, input): (Live<(), R>, &Rows<R, I>)) -> Rows<R, O> {
        const { assert!(R::SIZE == 8, "each row takes one of eight tensor lanes") };
        let staged =
            contramap::<Sliced<bf16, I, O, m![R, { Inputs<I, O> }]>, { Transport::Tdma }, (), _>(
                device, input,
            );
        // SAFETY: a panel is whole groups in order.
        let staged: Sliced<bf16, I, O, m![R, { Blocks<I, O> }, Group]> =
            unsafe { staged.reshape() };
        let activation: Sliced<f32, I, O, m![{ Blocks<I, O> }, R]> = reduce(
            &mut *device,
            Reduce::<
                { Monoid::Max },
                DmTensor<f32, _, _, _, _>,
                Along<
                    Group,
                    ByBlock<I, O, R>,
                    m![{ Blocks<I, O> }, R],
                    Turned<m![{ Blocks<I, O> }, R / 2], m![R % 2]>,
                >,
            >::on(
                |x| x.abs().narrow().mul(RECIPROCAL),
                |largest| largest.pad().max(FLOOR),
            ),
            staged.view(),
        );
        let activation: Register<I, O, m![{ Blocks<I, O> }, R]> =
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                activation.view(),
            );
        let codes: Sliced<f8e4m3, I, O, m![R, { Blocks<I, O> }, Group]> = map(
            &mut *device,
            Map::<DmTensor<f8e4m3, _, _, _, _>, Eighths<I, O, R>>::on(|x| {
                x.narrow().div(&activation).widen()
            }),
            staged.view(),
        );
        // SAFETY: the inverse of the relabel above.
        let codes: Sliced<f8e4m3, I, O, m![R, { Inputs<I, O> }]> = unsafe { codes.reshape() };
        let lanes: TrfTensor<f8e4m3, Chip, Clusters<O>, Panels<I, O>, m![R], Inputs<I, O>> =
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                codes.view(),
            );
        let scales = Hbm::<Chip, m![O / 4, I / 128]>::view_as(self.scales.view());
        let scales = contramap::<
            Sliced<f32, I, O, m![{ Outputs<I, O> } / 4, { Blocks<I, O> }]>,
            { Transport::Tdma },
            (),
            _,
        >(device, scales);
        let mut partials: Sliced<f32, I, O, m![{ Outputs<I, O> }, R]> = DmTensor::new();
        #[unroll]
        for slab in 0..<Slabs<I, O> as M>::SIZE {
            let weight = contramap::<
                Sliced<f8e4m3, I, O, m![{ Carried<I, O> }, { Inputs<I, O> }]>,
                { Transport::Tdma },
                (),
                _,
            >(
                device,
                self.codes.view().tile::<Slabs<I, O>, 1, m![
                    O / ({ Symbol<Owned<I, O>> }),
                    { Slabs<I, O> } = 1 # ({ Slabs<I, O> }),
                    { Carried<I, O> },
                    I
                ]>(slab),
            );
            let scale: Register<I, O, m![{ Carried<I, O> } / 4, { Blocks<I, O> }, 1 # 8]> =
                contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    scales.view().tile::<Slabs<I, O>, 1, m![
                        { Slabs<I, O> } = 1 # ({ Slabs<I, O> }),
                        { Carried<I, O> } / 4,
                        { Blocks<I, O> }
                    ]>(slab),
                );
            contract(
                &mut *device,
                Contract::<
                    Sliced<f32, I, O, m![{ Carried<I, O> }, R]>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Flits<I, O>,
                        Packets<m![{ Sums<I, O> }, I % 128 / 64], m![I % 64]>,
                        Packets<Sums<I, O>, m![1]>,
                        Packets<Sums<I, O>, m![R]>,
                    >,
                >::then(LaneMode::Interleaved, |x| {
                    x.plain()
                        .narrow()
                        .mul(&activation)
                        .mul1(&scale)
                        .reduce::<{ Monoid::Sum }, I, m![{ Carried<I, O> }, R / 4], m![R % 4]>()
                        .widen()
                }),
                (
                    weight.view(),
                    &lanes,
                    partials.view_mut().tile::<Slabs<I, O>, 1, m![
                        { Slabs<I, O> } = 1 #{!} ({ Slabs<I, O> }),
                        { Carried<I, O> },
                        R
                    ]>(slab),
                ),
            );
        }
        let output: DmTensor<bf16, Chip, Clusters<O>, Reduced<I, O>, m![R, { Outputs<I, O> }]> =
            reduce(
                &mut *device,
                Reduce::<
                    { Monoid::Sum },
                    _,
                    reduce::Slices<
                        Packets<
                            Outputs<I, O>,
                            m![R],
                            Turned<m![{ Outputs<I, O> } / 4, R], m![O % 4]>,
                        >,
                    >,
                >::after(|x| x.narrow().widen()),
                partials.view(),
            );
        contramap::<Rows<R, O>, { Transport::Tdma }, (), _>(device, &output)
    }
}

#[cfg(test)]
mod tests {
    use super::super::block::tests::{hash, integers, layout, powers, reference};
    use super::*;
    use crate::primitives::hardware::layout::Eight;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    // Panels of two and of four blocks, and an owner of two tiles.
    axes![
        Narrow = 1024,
        Wide = 2048,
        Long = 19968,
        Short = 1664,
        Model = 6656,
        Keys = 256
    ];

    #[device(chip = 1)]
    fn projected<I: AxisName, O: AxisName>(
        device: &mut Device,
        linear: &Weight<I, O>,
        rows: &Rows<Eight, I>,
    ) -> Rows<Eight, O> {
        linear.forward(device, (Live::all(), rows))
    }

    async fn run<I: AxisName, O: AxisName>(
        device: &mut Device,
        rows: &[bf16],
        weight: &[f8e4m3],
        grid: &[f32],
    ) -> Vec<f32> {
        let linear: Weight<I, O> = Scaled {
            codes: HostTensor::<f8e4m3, m![O, I]>::from_vec(weight.to_vec())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            scales: HostTensor::<f32, BlockScales<I, O>>::from_vec(layout::<I, O>(grid))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            extra: (),
        };
        let rows: Rows<Eight, I> = HostTensor::<bf16, m![Eight, I]>::from_vec(rows.to_vec())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        launch(projected, (&mut *device, &linear, &rows))
            .await
            .unwrap()
            .to_host::<m![Eight, O]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec()
            .into_iter()
            .map(|value| value.to_f32())
            .collect()
    }

    /// Rows of different magnitudes, whose block sums are exact in FP32, each give the reference's
    /// outputs of that row alone.
    async fn projects_exactly<I: AxisName, O: AxisName>(device: &mut Device) {
        let rows: Vec<bf16> = (0..Eight::SIZE)
            .flat_map(|row| {
                let unit = 2f32.powi(row as i32 % 3 - 1);
                (0..I::SIZE / GROUP).flat_map(move |group| {
                    powers(GROUP)
                        .into_iter()
                        .enumerate()
                        .map(move |(at, value)| {
                            let turn = (at + 5 * group + row) % GROUP;
                            let sign = if hash(turn + group, 23) % 2 == 0 {
                                1.0
                            } else {
                                -1.0
                            };
                            bf16::from_f32(value.to_f32() * unit * sign)
                        })
                })
            })
            .collect();
        let (weight, grid) = integers(O::SIZE, I::SIZE, 1);
        let landed = run::<I, O>(device, &rows, &weight, &grid).await;
        for (row, (input, landed)) in rows
            .chunks_exact(I::SIZE)
            .zip(landed.chunks_exact(O::SIZE))
            .enumerate()
        {
            for (output, expected) in reference(input, &weight, &grid).into_iter().enumerate() {
                assert_eq!(
                    landed[output],
                    bf16::from_f32(expected).to_f32(),
                    "{}x{}: row {row} output {output}",
                    I::SIZE,
                    O::SIZE
                );
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn projects_each_row_as_it_would_alone() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(projected.topology());
        projects_exactly::<Narrow, Wide>(&mut device).await;
        projects_exactly::<Model, Keys>(&mut device).await;
        projects_exactly::<Long, Short>(&mut device).await;
    }
}
