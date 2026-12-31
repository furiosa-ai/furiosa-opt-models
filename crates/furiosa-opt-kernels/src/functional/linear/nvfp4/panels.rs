//! The live rows of a launch through NVFP4 projections stored in panels of 128 inputs: each weight
//! byte lands once for all of them.
//!
//! - A slice holds consecutive output rows over one part of the inputs, whole panels, so it reads
//!   the codes and the block scales of a tile as one run a panel. An owner's parts lie on
//!   consecutive slices.
//! - The parts depend on the features alone, so projections of the same rows share one [`Staged`]
//!   copy.
//! - Eight rows or fewer multiply the codes as they stream, and the vector engine scales one sum a
//!   block and row; more rows share one restoration of the tile, where it scales every code once.
//!   A tile of 32,256 codes takes about 7 us for eight rows streamed and 14 us restored, then 2.6 us
//!   for each sixteen rows against 7 us for each eight.
//! - Each output is rounded once, after its sums over the parts and the tensor scale.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Everywhere;
use crate::functional::linear::Linear;
use crate::functional::linear::kernel::Contraction;
use crate::functional::linear::owners::{self, Copies, Halves};
use crate::functional::quantization::nvfp4::{Group, Layout};
use crate::functional::quantization::{Quantize, quantize};
use crate::primitives::contract::Nest;
use crate::primitives::hardware::engine::{SLICES, TRF, VRF};
use crate::primitives::order::{Looked, Packets, Turned};
use crate::primitives::{Contract, Map, Transport, contract, contramap, map};
use crate::tensor::Chip;
use crate::tensor::layout::Eight;
use crate::tensor::live::{self, Live};
use crate::tensor::quantization::{
    self, CodePanels, InputScales, PANEL, ScalePanels, ScalePoint, Scaled, TensorScale,
};

/// Inputs of a row one slice holds.
#[derive(Clone, Debug)]
pub(crate) struct Part<I>(PhantomData<I>);

impl<I: AxisName> AxisName for Part<I> {
    const NAME: Ident = Ident::new("Part");
    const SIZE: usize = {
        // Of the parts whose 32 rows fit one bank of the tensor registers, the widest that leaves
        // the fewest slices empty.
        let (mut best, mut fill, mut part) = (0, 0, PANEL);
        while 32 * part * 2 <= TRF / 2 {
            if I::SIZE.is_multiple_of(part) && I::SIZE / part <= SLICES {
                let used = SLICES * (I::SIZE / part) / (I::SIZE / part).next_power_of_two();
                if used >= fill {
                    (best, fill) = (part, used);
                }
            }
            part += PANEL;
        }
        assert!(best != 0, "a row is whole panels of 128 inputs");
        best
    };
}

/// The output rows of a tile: the most dividing the owner's, whole packets of four, whose block
/// scales fit the vector registers.
#[derive(Clone, Debug)]
pub(crate) struct Height<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for Height<I, O> {
    const NAME: Ident = Ident::new("Height");
    const SIZE: usize = {
        let owned = Owned::<I, O>::SIZE;
        assert!(
            owned.is_multiple_of(4),
            "an owner holds whole packets of four outputs"
        );
        let mut rows = VRF / (Part::<I>::SIZE / 16 * 4);
        while !owned.is_multiple_of(rows) || !rows.is_multiple_of(4) {
            rows -= 1;
        }
        rows
    };
}

/// The slices of an owner.
pub(crate) type Ring<I> = owners::Ring<I, Part<I>>;
/// The output rows of one owner.
pub(crate) type Owned<I, O> = owners::Owned<O, Ring<I>>;

type Inputs<I> = m![I % ({ Symbol<Part<I>> })];
type Blocks<I> = m![I % ({ Symbol<Part<I>> }) / 16];
/// The panels of a slice's part.
type Held<I> = m![I % ({ Symbol<Part<I>> }) / 128];
type Parts<I> = m![I / ({ Symbol<Part<I>> }) # ({ Symbol<Ring<I>> })];
type Outputs<I, O> = m![O % ({ Symbol<Owned<I, O>> })];
type Tiles<I, O> = m![O % ({ Symbol<Owned<I, O>> }) / ({ Symbol<Height<I, O>> })];
type Tile<I, O> = m![O % ({ Symbol<Height<I, O>> })];
type Eights<R> = m![R % 32 / 8];

pub(crate) type Clusters<O> = m![O / (O / 2)];
type Owners<I, O> = m![O % (O / 2) / ({ Symbol<Owned<I, O>> })];
type Slices<I, O> = m![{ Owners<I, O> }, { Parts<I> }];
pub(crate) type Reduced<I, O> = m![{ Owners<I, O> }, 1 # ({ Symbol<Ring<I>> })];
type Shared<I> = m![{ Symbol<Copies<Ring<I>>> }, { Parts<I> }];

pub(crate) type Rows<R, W> = HbmTensor<bf16, Chip, m![R, W]>;
type Sliced<D, I, O, E> = DmTensor<D, Chip, Clusters<O>, Slices<I, O>, E>;

/// Rows of `I` features as every projection of them reads them: each output owner's slices hold a
/// copy, a part a slice.
pub(crate) type Staged<I, R> = DmTensor<bf16, Chip, m![Halves], Shared<I>, m![R, { Inputs<I> }]>;

/// Rows projected into data memory: the first slice of an owner's holds its outputs of every row.
pub(crate) type Projected<I, O, R> =
    DmTensor<bf16, Chip, Clusters<O>, Reduced<I, O>, m![R, { Outputs<I, O> }]>;

/// The codes and the block scales of one weight tile, a panel after another.
pub(crate) type Landed<I, O> = (
    Sliced<f4e2m1, I, O, m![{ Held<I> }, { Tile<I, O> }, I % 128]>,
    Sliced<f8e4m3, I, O, m![{ Held<I> }, { Tile<I, O> }, I % 128 / 16]>,
);

type BlockScale<I, O> =
    VrfTensor<f32, Chip, Clusters<O>, Slices<I, O>, m![{ Tile<I, O> }, { Blocks<I> }]>;
type Lanes<I, O, R, Time> =
    TrfTensor<bf16, Chip, Clusters<O>, Slices<I, O>, m![R % 8], m![{ Time }, { Inputs<I> }]>;
type Factor<I, O> = VrfTensor<f32, Chip, Clusters<O>, Slices<I, O>, m![1 # 8]>;

/// Codes read a flit at a time, output row by output row.
type Flits<I, O, const WIDTH: usize> = Packets<
    m![{ Tile<I, O> }, { Inputs<I> } / { WIDTH }],
    m![I % { WIDTH }],
    m![I % { WIDTH }],
    m![{ Tile<I, O> }, { Inputs<I> } / 32],
    m![I % 32],
>;

/// The 16-input blocks of a tile of `T` rows, `E` inputs of each, a block's rows together: whole
/// packets of eight whatever the count of blocks.
type Units<R, T, E> = m![{ E } / 16, R % T];
/// The NVFP4 quantization of a tile's rows, each under its own block scales.
type Tiled<R, T, E> = Layout<
    Units<R, T, E>,
    m![{ Units<R, T, E> }, Group],
    m![{ Units<R, T, E> }, Group / 8],
    m![{ Units<R, T, E> }, Group / 4],
    m![{ E } / 16, R % T / 8],
    m![{ E } / 16, R % T / 4],
    m![R % T],
>;

/// A block-scaled weight in panels, whose tensor scale multiplies the reduced sum.
pub(crate) type Weight<I, O, const Q: quantization::Quantization, A> = Scaled<
    HbmTensor<f4e2m1, Chip, CodePanels<I, O>>,
    HbmTensor<f8e4m3, Chip, ScalePanels<I, O>>,
    Q,
    (TensorScale, A),
>;

impl<I: AxisName, O: AxisName, A, const Q: quantization::Quantization> Weight<I, O, Q, A> {
    /// Issues weight tile `tile`.
    fn load(&self, device: &mut Device, tile: usize) -> Landed<I, O> {
        type Selected<I, O> = m![
            O / ({ Symbol<Owned<I, O>> }),
            { Tiles<I, O> } = 1 # ({ Tiles<I, O> }),
            { Tile<I, O> }
        ];
        (
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                self.codes
                    .view()
                    .tile::<Tiles<I, O>, 1, m![I / 128, { Selected<I, O> }, I % 128]>(tile),
            ),
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                self.scales
                    .view()
                    .tile::<Tiles<I, O>, 1, m![I / 128, { Selected<I, O> }, I % 128 / 16]>(tile),
            ),
        )
    }

    /// Issues the first weight tile, before the rows it meets are ready.
    pub(crate) fn land(&self, device: &mut Device) -> Landed<I, O> {
        self.load(device, 0)
    }

    /// The live rows of `staged`, whose first weight tile has `landed`; rows past them are unread
    /// padding. Each tile issues before the work of the one before it, so it arrives meanwhile.
    pub(crate) fn project<R: AxisName>(
        &self,
        device: &mut Device,
        live: Live<(), R>,
        landed: Landed<I, O>,
        staged: &Staged<I, R>,
    ) -> Projected<I, O, R> {
        const {
            assert!(matches!(
                Q,
                quantization::Quantization::Nvfp4 {
                    group: 16,
                    scale: ScalePoint::Late,
                    ..
                }
            ))
        };
        // SAFETY: every owner holds a copy of the rows.
        let rows = unsafe {
            staged
                .view()
                .reshape::<Chip, Clusters<O>, Slices<I, O>, m![R, { Inputs<I> }]>()
        };
        // SAFETY: every slice holds the same broadcast value, so any partition names it.
        let factor: Factor<I, O> = unsafe { Everywhere(&self.extra.0).load(device).reshape() };
        let mut output = Projected::<I, O, R>::new();
        let mut next = landed;
        // A launch of eight rows has no wave of 32 to compile.
        if const { R::SIZE <= 8 } || live.rows() <= 8 {
            let lanes: Lanes<I, O, R, m![1]> =
                contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    rows.tile::<m![R / 8], 1, m![R / 8 = 1 # (R / 8), R % 8, { Inputs<I> }]>(0),
                );
            #[unroll]
            for tile in 1..<Tiles<I, O> as M>::SIZE {
                let held = next;
                next = self.load(device, tile);
                Height::<I, O>::stream(device, &held, (&lanes, &factor), &mut output, tile - 1);
            }
            let last = const { <Tiles<I, O> as M>::SIZE - 1 };
            Height::<I, O>::stream(device, &next, (&lanes, &factor), &mut output, last);
        } else {
            let mut meet = |device: &mut Device, landed: &Landed<I, O>, tile: usize| {
                let weight = Height::<I, O>::restore(device, landed);
                for wave in 0..live.count::<live::Rows<32>>() {
                    let lanes: Lanes<I, O, R, Eights<R>> = contramap::<
                        TrfTensor<_, _, _, _, _, _>,
                        { Transport::Direct(Tu::Sub) },
                        (),
                        _,
                    >(
                        device,
                        rows.clone()
                            .tile::<m![R / 32], 1, m![R / 32 = 1 # (R / 32), R % 32, { Inputs<I> }]>(
                                wave,
                            ),
                    );
                    Height::<I, O>::multiply(
                        device,
                        &weight,
                        (&lanes, &factor),
                        &mut output,
                        (tile, wave),
                    );
                }
            };
            #[unroll]
            for tile in 1..<Tiles<I, O> as M>::SIZE {
                let held = next;
                next = self.load(device, tile);
                meet(device, &held, tile - 1);
            }
            meet(device, &next, const { <Tiles<I, O> as M>::SIZE - 1 });
        }
        output
    }
}

impl<I: AxisName> Part<I> {
    /// The live rows of `rows` in every output owner's slices, eight a transfer.
    #[inline(always)]
    pub(crate) fn stage<R: AxisName>(
        device: &mut Device,
        live: Live<(), R>,
        rows: &Rows<R, I>,
    ) -> Staged<I, R> {
        let mut staged = Staged::<I, R>::new();
        for at in 0..live.count::<Eight>() {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    rows.view()
                        .tile::<m![R / 8], 1, m![R / 8 = 1 # (R / 8), R % 8, I]>(at),
                    staged
                        .view_mut()
                        .tile::<m![R / 8], 1, m![R / 8 = 1 #{!} (R / 8), R % 8, { Inputs<I> }]>(at),
                ),
            );
        }
        staged
    }
}

/// The live rows, `T` a pass, with each element replaced by its E2M1 code times its block's E4M3
/// scale, every row under its own block scales, as the single-row quantizer does: the `E` inputs of
/// a slice are whole blocks of a row's, so the rows quantize before or after they spread.
impl<T: AxisName, C: M, S: M, R: AxisName, E: M> Quantize<DmTensor<bf16, Chip, C, S, m![R, { E }]>>
    for (
        Live<(), R>,
        &DmTensor<bf16, Chip, C, S, m![R, { E }]>,
        &InputScales,
        PhantomData<T>,
    )
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> DmTensor<bf16, Chip, C, S, m![R, { E }]> {
        let (live, rows, scales, _) = self;
        // SAFETY: every slice holds the same broadcast value, so any partition names it.
        let (global, restore): (
            VrfTensor<f32, Chip, C, S, m![1 # 8]>,
            VrfTensor<f32, Chip, C, S, m![1 # 8]>,
        ) = (
            unsafe { Everywhere(&scales.global).load(device).reshape() },
            unsafe { Everywhere(&scales.restore).load(device).reshape() },
        );
        // SAFETY: a slice's inputs are its 16-input blocks in order.
        let rows = unsafe {
            rows.view()
                .reshape::<Chip, C, S, m![R, { E } / 16, Group]>()
        };
        let mut quantized: DmTensor<bf16, Chip, C, S, m![R, { E } / 16, Group]> = DmTensor::new();
        let mut quantize = |device: &mut Device, tile: usize| {
            let (codes, scale) =
                Tiled::<R, T, E>::codes(
                    device,
                    || {
                        rows.clone()
                    .tile::<m![R / T], 1, m![R / T = 1 # (R / T), R % T, { E } / 16, Group]>(tile)
                    },
                    (&global, &restore),
                );
            Tiled::<R, T, E>::restored::<_, _, _, _, m![1], _>(
                device,
                codes.view(),
                &scale,
                quantized
                    .view_mut()
                    .tile::<m![R / T], 1, m![R / T = 1 #{!} (R / T), R % T, { E } / 16, Group]>(
                        tile,
                    ),
            );
        };
        if const { <m![R / T] as M>::SIZE == 1 } {
            quantize(device, 0);
        } else {
            for tile in 0..live.count::<T>() {
                quantize(device, tile);
            }
        }
        // SAFETY: the inverse of the naming above.
        unsafe { quantized.reshape() }
    }
}

impl<I: AxisName, O: AxisName> Height<I, O> {
    /// The live rows of a projection as a launch holds them, eight a transfer.
    #[inline(always)]
    pub(crate) fn store<R: AxisName>(
        device: &mut Device,
        live: Live<(), R>,
        projected: &Projected<I, O, R>,
    ) -> Rows<R, O> {
        let mut rows = Rows::new();
        for at in 0..live.count::<Eight>() {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    projected
                        .view()
                        .tile::<m![R / 8], 1, m![R / 8 = 1 # (R / 8), R % 8, { Outputs<I, O> }]>(
                            at,
                        ),
                    rows.view_mut()
                        .tile::<m![R / 8], 1, m![R / 8 = 1 #{!} (R / 8), R % 8, O]>(at),
                ),
            );
        }
        rows
    }

    /// A tile's block scales in registers.
    #[inline(always)]
    fn hold(
        device: &mut Device,
        scales: &Sliced<f8e4m3, I, O, m![{ Held<I> }, { Tile<I, O> }, I % 128 / 16]>,
    ) -> BlockScale<I, O> {
        contramap::<
            BlockScale<I, O>,
            { Transport::Direct(Tu::Sub) },
            Packets<
                m![{ Tile<I, O> }, { Held<I> }],
                m![I / 16 % 8],
                m![I / 16 % 8],
                m![{ Tile<I, O> }, { Held<I> }],
                m![I / 16 % 8],
            >,
            _,
        >(device, scales.view())
    }

    /// The first eight rows times a tile, its codes as they stream: a block's sum takes its scale, then
    /// the tensor's.
    #[inline(always)]
    fn stream<R: AxisName>(
        device: &mut Device,
        (codes, scales): &Landed<I, O>,
        (lanes, factor): (&Lanes<I, O, R, m![1]>, &Factor<I, O>),
        output: &mut Projected<I, O, R>,
        tile: usize,
    ) {
        type Sums<I, O> = m![{ Tile<I, O> }, { Blocks<I> }];
        let scales = Height::<I, O>::hold(device, scales);
        contract(
            device,
            Contract::<
                DmTensor<bf16, Chip, Clusters<O>, Reduced<I, O>, m![1]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Looked<bf16, Flits<I, O, 16>>,
                    Packets<Sums<I, O>, m![I % 16]>,
                    Packets<Sums<I, O>, m![1]>,
                    Packets<
                        Sums<I, O>,
                        m![R % 8],
                        Turned<m![{ Tile<I, O> } / 4, R % 8], m![{ Tile<I, O> } % 4]>,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain()
                    .narrow()
                    .mul(&scales)
                    .mul1(factor)
                    .reduce::<{ ReduceOp::Sum }, I, m![{ Tile<I, O> }, R % 8 / 4], m![R % 8 % 4]>()
                    .widen()
                    .reduce_slices::<{ ReduceOp::Sum }, _, Tile<I, O>>()
            }),
            (
                codes.view(),
                lanes,
                Height::<I, O>::place::<R, m![R / 8], m![R % 8]>(output, (tile, 0)),
            ),
        );
    }

    /// A tile as BF16 code times block scale.
    #[inline(always)]
    fn restore(
        device: &mut Device,
        (codes, scales): &Landed<I, O>,
    ) -> Sliced<bf16, I, O, m![{ Tile<I, O> }, { Inputs<I> }]> {
        let scales = Height::<I, O>::hold(device, scales);
        map(
            device,
            Map::<
                Sliced<bf16, I, O, m![{ Tile<I, O> }, { Inputs<I> }]>,
                Looked<f8e4m3, Flits<I, O, 8>>,
            >::looked(|x| x.narrow().mul(&scales).widen()),
            codes.view(),
        )
    }

    /// A wave of 32 rows times a restored tile: each slice's sums take the tensor scale, and an owner's add up.
    #[inline(always)]
    fn multiply<R: AxisName>(
        device: &mut Device,
        weight: &Sliced<bf16, I, O, m![{ Tile<I, O> }, { Inputs<I> }]>,
        (lanes, factor): (&Lanes<I, O, R, Eights<R>>, &Factor<I, O>),
        output: &mut Projected<I, O, R>,
        (tile, wave): (usize, usize),
    ) {
        Contraction::<I, O>::contract_then::<
            Turned<m![{ Tile<I, O> } / 4, R % 32], m![{ Tile<I, O> } % 4]>,
            Reduced<I, O>,
            m![1],
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        >(
            device,
            (weight, lanes),
            |x| {
                x.plain()
                    .narrow()
                    .mul(factor)
                    .widen()
                    .reduce_slices::<{ ReduceOp::Sum }, _, m![{ Tile<I, O> }, { Eights<R> }]>()
            },
            Height::<I, O>::place::<R, m![R / 32], m![R % 32]>(output, (tile, wave)),
        );
    }

    /// Where a tile's outputs of rows `Own`, run `.1` of `Runs`, go among the outputs.
    #[inline(always)]
    fn place<'o, R: AxisName, Runs: M + Count, Own: M>(
        output: &'o mut Projected<I, O, R>,
        (tile, run): (usize, usize),
    ) -> DmTensorViewMut<
        'o,
        bf16,
        Chip,
        Clusters<O>,
        Reduced<I, O>,
        m![{ Runs } = 1 #{!} ({ Runs }), { Own }, { Tiles<I, O> } = 1 #{!} ({ Tiles<I, O> }), { Tile<I, O> }],
    > {
        output
            .view_mut()
            .tile::<Runs, 1, m![{ Runs } = 1 #{!} ({ Runs }), { Own }, { Outputs<I, O> }]>(run)
            .tile::<Tiles<I, O>, 1, _>(tile)
    }
}

/// The live rows of a launch in HBM through one projection, into HBM.
impl<I: AxisName, O: AxisName, R: AxisName, const Q: quantization::Quantization> Linear
    for (Live<&Rows<R, I>, R>, &Weight<I, O, Q, InputScales>, &())
{
    type Output = Rows<R, O>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Rows<R, O> {
        let (input, weight, ()) = self;
        let live = input.with(());
        let staged = Part::<I>::stage(&mut *device, live, input.value());
        let staged = quantize(
            &mut *device,
            (live, &staged, &weight.extra.1, PhantomData::<Eight>),
        );
        let landed = weight.land(&mut *device);
        let projected = weight.project(&mut *device, live, landed, &staged);
        Height::<I, O>::store(device, live, &projected)
    }
}
