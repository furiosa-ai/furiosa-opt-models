//! The gated feed-forward of a full launch.
//!
//! - The switch brings each group of slices its weights: the contraction leaves the vector engine
//!   free, so `Sub` norms the next wave's rows and gates the last one's while `Main` multiplies.
//! - Weights come in halves of a slice's outputs, each behind the contraction before its own.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::super::{
    ClInter, Ffn, Hidden, Inter16th, Inter32nd, Inter64th, InterHalf, Intermediate, MlpS,
    MlpWeight, Spec,
};
use super::super::{map::*, tiled::pair::MiddleHbm, whole::tile::*};
use super::wave::*;
use crate::Module;
use crate::ops::functional::activation::SwiGlu;
use crate::ops::functional::linear::axis::Max;
use crate::ops::functional::linear::dot::{Contract, Descale};
use crate::ops::functional::linear::scale::{Encode, Magnitude, Scale};
use crate::ops::primitives::Contramap;
use crate::ops::primitives::contramap::ClusterSwap;
use crate::ops::primitives::method::{Direct, Main, Sub, Switch, Target};
use crate::tensor::{
    memory::{Hbm, Layered},
    parallel::Chip,
    quant::scaled::Fp8Channel,
};

// # A half of a weight, and one scale an output in every slice of its group
pub(super) type HalfWeight<C> = DmTensor<
    f8e4m3,
    Chip,
    ClInter<C>,
    MlpS<C>,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> }), Hidden % 128],
>;
type OutScales<C> = DmTensor<
    f32,
    Chip,
    ClInter<C>,
    m![
        { Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter16th<C>> }),
        32
    ],
    m![
        { Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter32nd<C>> }),
        { Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> })
    ],
>;
type ByOut<C> = VrfTensor<
    f32,
    Chip,
    ClRep,
    RowS,
    m![1, { Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> })],
>;

// # Outputs
type OutS<C> = m![
    { Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter16th<C>> }),
    { RowSlices }
];
type Sums<C> = DmTensor<
    f32,
    Chip,
    ClInter<C>,
    OutS<C>,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> }), R % 16 / 8, R % 8],
>;
/// A slice's outputs of 16 rows, in the parts the down projection's slices take.
type OutRows<C, D, E> = DmTensor<D, Chip, ClInter<C>, OutS<C>, E>;
type PartRows<C> = m![{ Row16 }, { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> })];
type Values<C> = OutRows<
    C,
    bf16,
    m![
        { Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter32nd<C>> }),
        { Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> }) / ({ Symbol<Inter64th<C>> }),
        { PartRows<C> }
    ],
>;
type InParts<C, D> = OutRows<
    C,
    D,
    m![
        { Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter64th<C>> }),
        { PartRows<C> }
    ],
>;
/// Each row's largest magnitude: of a slice's outputs, of a cluster's, of both clusters'.
type OutMax<C> = OutRows<C, f32, Row16>;
type RowMax<C, S> = DmTensor<f32, Chip, C, m![{ RowSlices }, { S }], Row16>;
type GroupS<C> =
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter16th<C>> })];

/// The gated product's codes, by the parts the down projection's slices take.
pub(super) type PartsHbm<C> = HbmTensor<
    f8e4m3,
    Chip,
    m![
        Tiles,
        { Symbol<Intermediate<C>> } / ({ Symbol<Inter64th<C>> }),
        R / 8,
        R % 8,
        { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> })
    ],
>;

/// A half of a layer's weight.
pub(super) struct Half<C, const DEPTH: usize>(PhantomData<fn() -> C>);

impl<C, const DEPTH: usize> Half<C, DEPTH> {
    pub(super) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<C: Spec, const DEPTH: usize> Module<(&MlpWeight<C, Layered<DEPTH, Hbm>>, usize, usize)>
    for Half<C, DEPTH>
{
    type Output = HalfWeight<C>;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (weight, layer, half): (&MlpWeight<C, Layered<DEPTH, Hbm>>, usize, usize),
    ) -> HalfWeight<C> {
        let codes = weight.codes.layer(layer);
        // SAFETY: a slice's outputs are its halves in order.
        let halves = unsafe {
            (codes.view()).reshape::<Chip, m![
                { ClInter<C> },
                { MlpS<C> },
                { Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter32nd<C>> }),
                { Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> }),
                Hidden % 128
            ]>()
        };
        halves
            .tile::<
                m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter32nd<C>> })],
                1,
                m![
                    { ClInter<C> },
                    { MlpS<C> },
                    { Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter32nd<C>> })
                        = 1 # ({ Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter32nd<C>> })),
                    { Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> }),
                    Hidden % 128
                ],
            >(half)
            .to_dm(&mut device.tdma)
    }
}

/// A wave of the residual stream between attention and the feed-forward.
pub(super) struct Middle;

impl Module<(&MiddleHbm, usize)> for Middle {
    type Output = NormRows;

    #[inline]
    fn forward(&self, device: &mut Device, (middle, wave): (&MiddleHbm, usize)) -> NormRows {
        // SAFETY: a launch's tiles are its waves' tiles in order.
        let waves = unsafe {
            (middle.view())
                .reshape::<Chip, m![Wave, Quarter, Hidden / 128, R / 8, R % 8, Hidden % 128]>()
        };
        waves
            .tile::<m![Wave], 1, m![
                Wave = 1 # Wave,
                Quarter,
                Hidden / 128,
                R / 8,
                R % 8,
                Hidden % 128
            ]>(wave)
            .to_dm(&mut device.tdma)
    }
}

/// Both waves' gated product, and what the down projection's first tiles need, loaded behind it.
pub(super) struct GatedWaves<C, const DEPTH: usize, const EPSILON: usize>(PhantomData<fn() -> C>);

impl<C, const DEPTH: usize, const EPSILON: usize> GatedWaves<C, DEPTH, EPSILON> {
    pub(super) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<C: Spec, const DEPTH: usize, const EPSILON: usize>
    Module<(
        &Ffn<C, Layered<DEPTH, Hbm>>,
        usize,
        (&MiddleHbm, &NormGain),
        (WaveCodes, Staged, HalfWeight<C>),
    )> for GatedWaves<C, DEPTH, EPSILON>
{
    type Output = (
        PartsHbm<C>,
        RowScalesHbm,
        DownWeightDm<C>,
        (DownRows<C>, DownRows<C>),
        DownScales,
        Staged,
    );

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (mlp, l, (middle, gain), (codes, staged, gate_low)): (
            &Ffn<C, Layered<DEPTH, Hbm>>,
            usize,
            (&MiddleHbm, &NormGain),
            (WaveCodes, Staged, HalfWeight<C>),
        ),
    ) -> Self::Output {
        let multiply = |device: &mut Device, rows: &RowsTrf, weight: &HalfWeight<C>| {
            Contract::<Sums<C>, Switch<Main>>::new().forward(device, (rows, weight))
        };
        let value = |device: &mut Device,
                     values: Values<C>,
                     half: usize,
                     (sums, by): (&Sums<C>, &ByRow),
                     scales: &OutScales<C>| {
            let out = Fill::<ByOut<C>>::new().forward(device, (scales, half));
            Descale::<Values<C>>::new().forward(device, (values, half, (sums, by, &out)))
        };
        let store = |device: &mut Device,
                     (mut codes_hbm, mut scales_hbm): (PartsHbm<C>, RowScalesHbm),
                     wave: usize,
                     (gate, up): (Values<C>, Values<C>)| {
            // SAFETY: a slice's halves are its parts in order.
            let (gate, up): (InParts<C, bf16>, InParts<C, bf16>) =
                unsafe { (gate.reshape(), up.reshape()) };
            let product = Target::<SwiGlu, InParts<C, bf16>, Direct<Sub>>::default()
                .forward(device, (&gate, &up));
            let max = Magnitude::<_, OutMax<C>, Direct<Sub>>::new().forward(device, &product);
            let max = Spread::<RowMax<ClInter<C>, GroupS<C>>>::new().forward(device, &max);
            let max = Max::<Intermediate<C>, RowMax<ClInter<C>, m![8]>, Direct<Sub>>::new()
                .forward(device, &max);
            let peer =
                Contramap::<RowMax<ClInter<C>, m![8]>, ClusterSwap>::new().forward(device, &max);
            let max = Max::<Intermediate<C>, RowMax<ClRep, m![8]>, Direct<Sub>>::new()
                .forward(device, (&max, &peer));
            let scales =
                Scale::<Fp8Channel, RowMax<ClRep, m![8]>, Direct<Sub>>::new().forward(device, &max);
            let everywhere = Spread::<ScalesDm>::new().forward(device, &scales);
            let factors = Fill::<VrfTensor<f32, Chip, ClInter<C>, OutS<C>, Row16>>::new()
                .forward(device, &everywhere);
            let codes = Encode::<Fp8Channel, InParts<C, f8e4m3>, Direct<Sub>>::new()
                .forward(device, (&product, &factors));
            let stored = Spread::<RowMax<ClRep, m![1 # 8]>>::new().forward(device, &scales);
            // SAFETY: a launch's tiles are its waves' tiles in order.
            let (codes_place, scales_place) = unsafe {
                (
                    (codes_hbm.view_mut()).reshape::<Chip, m![
                        Wave,
                        Quarter,
                        { Symbol<Intermediate<C>> } / ({ Symbol<Inter64th<C>> }),
                        R,
                        { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> })
                    ]>(),
                    (scales_hbm.view_mut()).reshape::<Chip, m![Wave, Quarter, R, 1]>(),
                )
            };
            codes.view().to_hbm_view(
                &mut device.tdma,
                codes_place.tile::<m![Wave], 1, m![
                    Wave = 1 #{!} Wave,
                    Quarter,
                    { Symbol<Intermediate<C>> } / ({ Symbol<Inter64th<C>> }),
                    R,
                    { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> })
                ]>(wave),
            );
            stored.view().to_hbm_view(
                &mut device.tdma,
                scales_place.tile::<m![Wave], 1, m![Wave = 1 #{!} Wave, Quarter, R, 1]>(wave),
            );
            (codes_hbm, scales_hbm)
        };

        let gate_scales =
            Move::<OutScales<C>>::new().forward(device, &mlp.gate_proj.scales.layer(l));
        let up_scales = Move::<OutScales<C>>::new().forward(device, &mlp.up_proj.scales.layer(l));

        // A contraction is issued before the passes over the last one's sums: each has a place.
        let (rows, by) = Register.forward(device, &staged);
        let gate_high = Half::<C, DEPTH>::new().forward(device, (&mlp.gate_proj, l, 1));
        let sums = multiply(device, &rows, &gate_low);
        let x = Middle.forward(device, (middle, 1));
        let x = Normed::<EPSILON>.forward(device, (&x, gain));
        let codes = Coded.forward(device, (codes, 1, &x));
        let staged = Stage.forward(device, (staged, &codes, 1));
        let next = multiply(device, &rows, &gate_high);
        let gate = value(device, Values::<C>::new(), 0, (&sums, &by), &gate_scales);
        let up_low = Half::<C, DEPTH>::new().forward(device, (&mlp.up_proj, l, 0));
        let sums = multiply(device, &rows, &up_low);
        let gate = value(device, gate, 1, (&next, &by), &gate_scales);
        let up_high = Half::<C, DEPTH>::new().forward(device, (&mlp.up_proj, l, 1));
        let next = multiply(device, &rows, &up_high);
        let up = value(device, Values::<C>::new(), 0, (&sums, &by), &up_scales);

        let (rows, by_next) = Register.forward(device, &staged);
        let sums = multiply(device, &rows, &gate_low);
        let up = value(device, up, 1, (&next, &by), &up_scales);
        let inter = (PartsHbm::<C>::new(), RowScalesHbm::new());
        let inter = store(device, inter, 0, (gate, up));
        let next = multiply(device, &rows, &gate_high);
        let gate = value(
            device,
            Values::<C>::new(),
            0,
            (&sums, &by_next),
            &gate_scales,
        );
        let w_down = Move::<DownWeightDm<C>>::new().forward(device, (&mlp.down_proj, l));
        let down_scales = Move::<DownScales>::new().forward(device, (&inter.1, 0));
        let down_rows = (
            Move::<DownRows<C>>::new().forward(device, (&inter.0, 0)),
            Move::<DownRows<C>>::new().forward(device, (&inter.0, 1)),
        );
        let sums = multiply(device, &rows, &up_low);
        let gate = value(device, gate, 1, (&next, &by_next), &gate_scales);
        let next = multiply(device, &rows, &up_high);
        let up = value(device, Values::<C>::new(), 0, (&sums, &by_next), &up_scales);
        let up = value(device, up, 1, (&next, &by_next), &up_scales);
        let (codes_hbm, scales_hbm) = store(device, inter, 1, (gate, up));
        (
            codes_hbm,
            scales_hbm,
            w_down,
            down_rows,
            down_scales,
            staged,
        )
    }
}
