//! Rows through block-scaled projections: each weight byte is loaded once for all of them.
//!
//! - A slice holds one owner's output rows over one panel, a run of whole 128-input blocks, so it
//!   streams only its panel's weights; an owner's panels lie on consecutive slices.
//! - Each row quantizes by its own 128-input groups' scales. [`Quantized`] rows serve every projection
//!   of their features, and eight of them are the slice's tensor lanes in one contraction.
//! - A block's FP32 sum takes the row's activation scale, then the block's weight scale; the blocks
//!   add up within the slice and the panels across the owner's slices.
//! - A weight slab meets every live tile of eight rows while the next slab arrives.

use core::marker::PhantomData;

use super::block::{FLOOR, GROUP, Group, RECIPROCAL};
use crate::functional::activation::Swiglu;
use crate::functional::linear::owners::{self, Copies, Halves};
use crate::functional::linear::{Linear, linear};
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::hardware::engine::{SLICES, VRF};
use crate::primitives::order::{Lanes as _, Packets, Turned};
use crate::primitives::reduce::Along;
use crate::primitives::stage::Stash;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{
    Contract, Map, Reduce, Transport, ZipWith, contract, contramap, map, reduce, zip_with,
};
use crate::tensor::quantization::{BlockScales, Quantization, Scaled};
use crate::tensor::{Chip, alloc, dm, layout::Eight, live::Live, prelude::*, view};

/// The most blocks a panel holds: eight rows of its codes then take half of the tensor registers.
const DEPTH: usize = 32;

/// The weight bytes of a slab that a slice holds.
const SLAB: usize = 64 * 1024;

/// How the inputs of a projection spread over a cluster's slices.
struct Panels {
    /// The 128-input blocks of a panel.
    blocks: usize,
    /// The slices an owner's panels take, padded to a power of two.
    ring: usize,
}

impl Panels {
    /// The fewest blocks a panel, an even count so that a row of its FP32 scales fills whole 8-byte
    /// SRAM words, whose owner's panels fit a processing element's slices, else two
    /// elements', else the cluster's.
    const fn of(inputs: usize) -> Self {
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
        Self {
            blocks,
            ring: (groups / blocks).next_power_of_two(),
        }
    }
}

/// The inputs of one panel.
#[derive(Clone, Debug)]
pub(crate) struct Panel<I>(PhantomData<I>);

impl<I: AxisName> AxisName for Panel<I> {
    const NAME: Ident = Ident::new("Panel");
    const SIZE: usize = Panels::of(I::SIZE).blocks * GROUP;
}

/// The output rows of one owner that a weight slab carries: the most whose bytes and scales a slice
/// holds.
#[derive(Clone, Debug)]
pub(crate) struct Slab<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for Slab<I, O> {
    const NAME: Ident = Ident::new("Slab");
    const SIZE: usize = {
        let Panels { blocks, ring } = Panels::of(I::SIZE);
        let owners = 2 * SLICES / ring;
        assert!(
            O::SIZE.is_multiple_of(8 * owners),
            "an owner holds whole pairs of four-row tiles"
        );
        // Beside the activation scales, a flit a block, the registers hold a flit for each block's
        // scale of every four rows.
        let registers = VRF / 32 / blocks - 1;
        let bytes = SLAB / (4 * GROUP * blocks);
        let mut tiles = if registers < bytes { registers } else { bytes };
        while !(O::SIZE / owners / 4).is_multiple_of(tiles) {
            tiles -= 1;
        }
        4 * tiles
    };
}

/// The slices of one owner.
type Ring<I> = owners::Ring<I, Panel<I>>;
/// The output rows of one owner.
type Owned<I, O> = owners::Owned<O, Ring<I>>;

type Inputs<I> = m![I % ({ Symbol<Panel<I>> })];
type Blocks<I> = m![I % ({ Symbol<Panel<I>> }) / 128];
/// The pairs of blocks whose scales a panel reads as one run each.
type Pairs<I> = m![I % ({ Symbol<Panel<I>> }) / 256];
type Outputs<I, O> = m![O % ({ Symbol<Owned<I, O>> })];
type Slabs<I, O> = m![O % ({ Symbol<Owned<I, O>> }) / ({ Symbol<Slab<I, O>> })];
type Carried<I, O> = m![O % ({ Symbol<Slab<I, O>> })];

type Clusters<O> = m![O / (O / 2)];
type Owners<I, O> = m![O % (O / 2) / ({ Symbol<Owned<I, O>> })];
type Slices<I, O> = m![{ Owners<I, O> }, I / ({ Symbol<Panel<I>> }) # ({ Symbol<Ring<I>> })];
type Reduced<I, O> = m![{ Owners<I, O> }, 1 # ({ Symbol<Ring<I>> })];

type Sliced<D, I, O, E> = DmTensor<D, Chip, Clusters<O>, Slices<I, O>, E>;
type Register<I, O, E> = VrfTensor<f32, Chip, Clusters<O>, Slices<I, O>, E>;
type Shared<I> =
    m![{ Symbol<Copies<Ring<I>>> }, I / ({ Symbol<Panel<I>> }) # ({ Symbol<Ring<I>> })];
type Copied<D, I, E> = DmTensor<D, Chip, m![Halves], Shared<I>, E>;
pub(crate) type Rows<R, W> = HbmTensor<bf16, Chip, m![R, W]>;

/// The values of a panel's groups, row by row.
type Eighths<I, R> = Packets<
    m![R % 8, { Blocks<I> }, Group / 8],
    m![Group % 8],
    m![Group % 8],
    m![R % 8, { Blocks<I> }, Group / 16],
    m![Group % 16],
>;
/// The same block by block, so a fold leaves a block's rows together.
type ByBlock<I, R> = Packets<
    m![{ Blocks<I> }, R % 8, Group / 8],
    m![Group % 8],
    m![Group % 8],
    m![{ Blocks<I> }, R % 8, Group / 16],
    m![Group % 16],
>;
/// A slab's weights, a flit of inputs at a time.
type Flits<I, O> = Packets<m![{ Carried<I, O> }, { Inputs<I> } / 32], m![I % 32]>;
/// A slab's block sums.
type Sums<I, O> = m![{ Carried<I, O> }, { Blocks<I> }];

/// Rows projected into data memory: the first slice of an owner's holds its outputs of every row.
pub(crate) type Projected<I, O, R> =
    DmTensor<bf16, Chip, Clusters<O>, Reduced<I, O>, m![R, { Outputs<I, O> }]>;
/// Eight rows of a slab's outputs.
type Part<I, O, R> = DmTensor<bf16, Chip, Clusters<O>, Reduced<I, O>, m![R % 8, { Carried<I, O> }]>;

/// A block-scaled weight of one chip.
pub(crate) type Weight<I, O> = Scaled<
    HbmTensor<f8e4m3, Chip, m![O, I]>,
    HbmTensor<f32, Chip, BlockScales<I, O>>,
    { Quantization::FP8_BLOCK },
>;

/// Rows of `I` features quantized by their groups' scales, a copy for each owner: what every
/// projection of the features multiplies.
pub(crate) struct Quantized<I: AxisName, R: AxisName> {
    codes: Copied<f8e4m3, I, m![R, { Inputs<I> }]>,
    scales: Copied<f32, I, m![R / 8, { Blocks<I> }, R % 8]>,
}

impl<I: AxisName, R: AxisName> Quantized<I, R> {
    /// The live rows of `rows`, eight at a time.
    pub(crate) fn new(device: &mut Device, live: Live<(), R>, rows: &Rows<R, I>) -> Self {
        let (mut codes, mut scales) = (dm(), dm());
        for tile in 0..live.count::<Eight>() {
            let staged =
                contramap::<Copied<bf16, I, m![R % 8, { Inputs<I> }]>, { Transport::Tdma }, (), _>(
                    device,
                    view::tile::<m![R / 8], 1, m![R / 8 = 1 # (R / 8), R % 8, I], _>(
                        rows.view(),
                        tile,
                    ),
                );
            let staged: Copied<bf16, I, m![R % 8, { Blocks<I> }, Group]> = view::relabel(staged);
            reduce(
                &mut *device,
                Reduce::<
                    { ReduceOp::Max },
                    Copied<f32, I, m![R / 8 = 1 #{!} (R / 8), { Blocks<I> }, R % 8]>,
                    Along<
                        Group,
                        ByBlock<I, R>,
                        m![{ Blocks<I> }, R % 8],
                        Turned<m![{ Blocks<I> }, R % 8 / 2], m![R % 2]>,
                    >,
                >::on(
                    |x| x.abs().fours().mul(RECIPROCAL),
                    |largest| largest.pad().max(FLOOR),
                ),
                (
                    staged.view(),
                    view::tile::<m![R / 8], 1, m![R / 8 = 1 #{!} (R / 8), { Blocks<I> }, R % 8], _>(
                        scales.view_mut(),
                        tile,
                    ),
                ),
            );
            let divisor = contramap::<
                VrfTensor<f32, Chip, m![Halves], Shared<I>, m![{ Blocks<I> }, R % 8]>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(
                device,
                view::tile::<m![R / 8], 1, m![R / 8 = 1 # (R / 8), { Blocks<I> }, R % 8], _>(
                    scales.view(),
                    tile,
                ),
            );
            let codes = view::relabel::<
                DmTensorViewMut<_, Chip, m![Halves], Shared<I>, m![R, { Blocks<I> }, Group]>,
                _,
            >(codes.view_mut());
            map(
                &mut *device,
                Map::<
                    Copied<f8e4m3, I, m![R / 8 = 1 #{!} (R / 8), R % 8, { Blocks<I> }, Group]>,
                    Eighths<I, R>,
                >::fours(|x| x.div(&divisor)),
                (
                    staged.view(),
                    view::tile::<
                        m![R / 8],
                        1,
                        m![ R / 8 = 1 #{!} (R / 8), R % 8, { Blocks<I> }, Group ],
                        _,
                    >(codes, tile),
                ),
            );
        }
        Self { codes, scales }
    }
}

impl<I: AxisName, O: AxisName> Weight<I, O> {
    /// The scales of every slab.
    fn land_scales(
        &self,
        device: &mut Device,
    ) -> Sliced<f32, I, O, m![{ Pairs<I> }, { Outputs<I, O> } / 4, I % 256 / 128]> {
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, &self.scales)
    }

    /// The codes of one slab.
    fn land(
        &self,
        device: &mut Device,
        slab: usize,
    ) -> Sliced<f8e4m3, I, O, m![{ Carried<I, O> }, { Inputs<I> }]> {
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            view::tile::<
                Slabs<I, O>,
                1,
                m![ O / ({ Symbol<Owned<I, O>> }), { Slabs<I, O> } = 1 # ({ Slabs<I, O> }), { Carried<I, O> }, I ],
                _,
            >(self.codes.view(), slab),
        )
    }
}

/// Eight rows in the registers of a projection's slices, and their scales.
type Lanes<I, O, R> = TrfTensor<f8e4m3, Chip, Clusters<O>, Slices<I, O>, m![R % 8], Inputs<I>>;
type Divisors<I, O, R> = Register<I, O, m![{ Blocks<I> }, R % 8]>;
/// The scales of a slab's weights in registers.
type SlabScales<I, O> = Register<I, O, m![{ Carried<I, O> } / 4, { Blocks<I> }, 1 # 8]>;

/// Where eight rows of a slab's outputs go among the outputs.
type Place<I, O, R> = m![
    R / 8 = 1 #{!} (R / 8),
    R % 8,
    { Slabs<I, O> } = 1 #{!} ({ Slabs<I, O> }),
    { Carried<I, O> }
];

/// What a projection's first slab multiplies with, issued before its rows are ready.
pub(crate) struct Landed<I: AxisName, O: AxisName> {
    scales: Sliced<f32, I, O, m![{ Pairs<I> }, { Outputs<I, O> } / 4, I % 256 / 128]>,
    slab: Sliced<f8e4m3, I, O, m![{ Carried<I, O> }, { Inputs<I> }]>,
}

/// `silu(gate) * up` of the live rows, each factor and the product rounded: a slab of both weights
/// meets a tile of rows at once, so only the product is ever held for every output. The first slabs
/// have landed.
impl<I: AxisName, O: AxisName, R: AxisName> Swiglu
    for (
        Live<(), R>,
        (&Weight<I, O>, &Weight<I, O>),
        (Landed<I, O>, Landed<I, O>),
        &Quantized<I, R>,
    )
{
    type Output = Projected<I, O, R>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (live, (gate, up), (first, second), rows) = self;
        let mut output = dm();
        let scales = (first.scales, second.scales);
        let mut next = (first.slab, second.slab);
        let mut run = |device: &mut Device,
                       weight: &(Sliced<_, _, _, _>, Sliced<_, _, _, _>),
                       slab: usize| {
            let held = (
                Slab::<I, O>::hold(device, &scales.0, slab),
                Slab::<I, O>::hold(device, &scales.1, slab),
            );
            for tile in 0..live.count::<Eight>() {
                let (lanes, activation) = Slab::<I, O>::fill::<R>(device, rows, tile);
                let (mut gated, mut raised) = (alloc::<Part<I, O, R>>(), alloc::<Part<I, O, R>>());
                let lanes = (&lanes, &activation);
                Slab::<I, O>::multiply(device, (&weight.0, &held.0), lanes, gated.view_mut());
                Slab::<I, O>::multiply(device, (&weight.1, &held.1), lanes, raised.view_mut());
                let gated = map(
                    &mut *device,
                    Map::<Part<I, O, R>>::on(|x| x.stash().sigmoid().mul(Stash)),
                    gated.view(),
                );
                zip_with(
                    &mut *device,
                    ZipWith::<
                        DmTensor<bf16, Chip, Clusters<O>, Reduced<I, O>, Place<I, O, R>>,
                        Interleave<m![R % 8], m![{ Carried<I, O> } / 8]>,
                    >::on(|pair| pair.zip_mul()),
                    (
                        gated.view(),
                        raised.view(),
                        Slab::<I, O>::place(&mut output, (tile, slab)),
                    ),
                );
            }
        };
        #[unroll]
        for slab in 1..<Slabs<I, O> as M>::SIZE {
            let held = next;
            next = (gate.land(device, slab), up.land(device, slab));
            run(device, &held, slab - 1);
        }
        run(device, &next, const { <Slabs<I, O> as M>::SIZE - 1 });
        output
    }
}

/// Each live row projected as it would be alone.
impl<I: AxisName, O: AxisName, R: AxisName> Linear for (Live<&Rows<R, I>, R>, &Weight<I, O>, &()) {
    type Output = Rows<R, O>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Rows<R, O> {
        let (input, weight, bias) = self;
        let live = input.with(());
        let rows = Quantized::new(&mut *device, live, input.value());
        let landed = Landed::<I, O>::of(&mut *device, weight);
        let projected = linear(&mut *device, (live.with(&rows), (weight, landed), bias));
        Slab::<I, O>::store(device, live, &projected)
    }
}

impl<I: AxisName, O: AxisName> Slab<I, O> {
    /// Tile `tile` of `rows` in the registers of the slices that project it.
    #[inline(always)]
    fn fill<R: AxisName>(
        device: &mut Device,
        rows: &Quantized<I, R>,
        tile: usize,
    ) -> (Lanes<I, O, R>, Divisors<I, O, R>) {
        let codes = view::relabel::<
            DmTensorView<_, Chip, Clusters<O>, Slices<I, O>, m![R, { Inputs<I> }]>,
            _,
        >(rows.codes.view());
        let scales = view::relabel::<
            DmTensorView<_, Chip, Clusters<O>, Slices<I, O>, m![R / 8, { Blocks<I> }, R % 8]>,
            _,
        >(rows.scales.view());
        (
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                view::tile::<m![R / 8], 1, m![R / 8 = 1 # (R / 8), R % 8, { Inputs<I> }], _>(
                    codes, tile,
                ),
            ),
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                view::tile::<m![R / 8], 1, m![R / 8 = 1 # (R / 8), { Blocks<I> }, R % 8], _>(
                    scales, tile,
                ),
            ),
        )
    }

    /// The scales of slab `slab` in registers.
    #[inline(always)]
    fn hold(
        device: &mut Device,
        scales: &Sliced<f32, I, O, m![{ Pairs<I> }, { Outputs<I, O> } / 4, I % 256 / 128]>,
        slab: usize,
    ) -> SlabScales<I, O> {
        contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            view::tile::<
                Slabs<I, O>,
                1,
                m![ { Pairs<I> }, { Slabs<I, O> } = 1 # ({ Slabs<I, O> }), { Carried<I, O> } / 4, I % 256 / 128 ],
                _,
            >(scales.view(), slab),
        )
    }

    /// Eight rows times a slab, stored in `into`: the block sums of each slice, then those of an owner's
    /// slices.
    #[inline(always)]
    fn multiply<R: AxisName, E: M>(
        device: &mut Device,
        (weight, scale): (
            &Sliced<f8e4m3, I, O, m![{ Carried<I, O> }, { Inputs<I> }]>,
            &SlabScales<I, O>,
        ),
        (lanes, activation): (&Lanes<I, O, R>, &Divisors<I, O, R>),
        into: DmTensorViewMut<'_, bf16, Chip, Clusters<O>, Reduced<I, O>, E>,
    ) {
        let partials: Sliced<f32, I, O, m![{ Carried<I, O> }, R % 8]> = contract(
            &mut *device,
            Contract::<
                Sliced<f32, I, O, m![{ Carried<I, O> }, R % 8]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Flits<I, O>,
                    Packets<m![{ Sums<I, O> }, I % 128 / 64], m![I % 64]>,
                    Packets<Sums<I, O>, m![1]>,
                    Packets<Sums<I, O>, m![R % 8]>,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain()
                .fours()
                .mul(activation)
                .mul1(scale)
                .reduce::<{ ReduceOp::Sum }, I, m![{ Carried<I, O> }, R % 8 / 4], m![R % 8 % 4]>()
                .eights()
            }),
            (weight.view(), lanes, ()),
        );
        reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                DmTensor<bf16, Chip, Clusters<O>, Reduced<I, O>, E>,
                reduce::Slices<
                    Packets<
                        Carried<I, O>,
                        m![R % 8],
                        Turned<m![{ Carried<I, O> } / 4, R % 8], m![O % 4]>,
                    >,
                >,
            >::after(|x| x.fp(|x| x)),
            (partials.view(), into),
        );
    }

    #[inline(always)]
    fn place<'o, R: AxisName>(
        output: &'o mut Projected<I, O, R>,
        (tile, slab): (usize, usize),
    ) -> DmTensorViewMut<'o, bf16, Chip, Clusters<O>, Reduced<I, O>, Place<I, O, R>> {
        view::tile::<Slabs<I, O>, 1, Place<I, O, R>, _>(
            view::tile::<m![R / 8], 1, m![R / 8 = 1 #{!} (R / 8), R % 8, { Outputs<I, O> }], _>(
                output.view_mut(),
                tile,
            ),
            slab,
        )
    }
}

impl<I: AxisName, O: AxisName> Landed<I, O> {
    /// Issues the scales and the first slab of `weight`.
    #[inline(always)]
    pub(crate) fn of(device: &mut Device, weight: &Weight<I, O>) -> Landed<I, O> {
        Landed {
            scales: weight.land_scales(device),
            slab: weight.land(device, 0),
        }
    }
}

/// The live rows through `weight`, whose first slab has landed.
impl<I: AxisName, O: AxisName, R: AxisName> Linear
    for (
        Live<&Quantized<I, R>, R>,
        (&Weight<I, O>, Landed<I, O>),
        &(),
    )
{
    type Output = Projected<I, O, R>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Projected<I, O, R> {
        let (
            live,
            (
                weight,
                Landed {
                    scales,
                    slab: mut next,
                },
            ),
            (),
        ) = self;
        let rows = *live.value();
        let mut output = dm();
        let mut run = |device: &mut Device, weight: &Sliced<f8e4m3, _, _, _>, slab: usize| {
            let scale = Slab::<I, O>::hold(device, &scales, slab);
            for tile in 0..live.count::<Eight>() {
                let (lanes, activation) = Slab::<I, O>::fill(device, rows, tile);
                let into = Slab::<I, O>::place(&mut output, (tile, slab));
                Slab::<I, O>::multiply(device, (weight, &scale), (&lanes, &activation), into);
            }
        };
        #[unroll]
        for slab in 1..<Slabs<I, O> as M>::SIZE {
            let held = next;
            next = weight.land(device, slab);
            run(device, &held, slab - 1);
        }
        run(device, &next, const { <Slabs<I, O> as M>::SIZE - 1 });
        output
    }
}

impl<I: AxisName, O: AxisName> Slab<I, O> {
    /// Projected rows as a launch holds them, eight live rows a transfer.
    #[inline(always)]
    pub(crate) fn store<R: AxisName>(
        device: &mut Device,
        live: Live<(), R>,
        projected: &Projected<I, O, R>,
    ) -> Rows<R, O> {
        let mut rows = alloc::<Rows<_, _>>();
        for tile in 0..live.count::<Eight>() {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    view::tile::<m![R / 8], 1, m![R / 8 = 1 # (R / 8), R % 8, { Outputs<I, O> }], _>(
                        projected.view(),
                        tile,
                    ),
                    view::tile::<m![R / 8], 1, m![R / 8 = 1 #{!} (R / 8), R % 8, O], _>(
                        rows.view_mut(),
                        tile,
                    ),
                ),
            );
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::super::block::tests::{hash, integers, layout, powers, reference};
    use super::*;
    use crate::Module;
    use crate::tensor::layout::Eight;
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
        linear.forward(device, Live::all().with(rows))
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
                            let sign = if hash(turn + group, 23).is_multiple_of(2) {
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
