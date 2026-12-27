//! The gated feed-forward of a full launch.
//!
//! - The switch brings each group of slices its weights: the contraction leaves the vector engine
//!   free, so `Sub` norms the next wave's rows and gates the last one's while `Main` multiplies.
//! - Weights come in halves of a slice's outputs, each behind the contraction before its own.

use furiosa_opt_std::prelude::*;

use super::super::super::{
    ClInter, DEPTH, Ffn, Hidden, Inter16th, Inter32nd, Inter64th, InterHalf, Intermediate, MlpS,
    MlpWeight,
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
pub(super) type HalfWeight =
    DmTensor<f8e4m3, Chip, ClInter, MlpS, m![Intermediate % Inter32nd, Hidden % 128]>;
type OutScales = DmTensor<
    f32,
    Chip,
    ClInter,
    m![Intermediate % InterHalf / Inter16th, 32],
    m![
        Intermediate % Inter16th / Inter32nd,
        Intermediate % Inter32nd
    ],
>;
type ByOut = VrfTensor<f32, Chip, ClRep, RowS, m![1, Intermediate % Inter32nd]>;

// # Outputs
type OutS = m![Intermediate % InterHalf / Inter16th, { RowSlices }];
type Sums = DmTensor<f32, Chip, ClInter, OutS, m![Intermediate % Inter32nd, R % 16 / 8, R % 8]>;
/// A slice's outputs of 16 rows, in the parts the down projection's slices take.
type OutRows<D, E> = DmTensor<D, Chip, ClInter, OutS, E>;
type PartRows = m![{ Row16 }, Intermediate % Inter64th];
type Values = OutRows<
    bf16,
    m![
        Intermediate % Inter16th / Inter32nd,
        Intermediate % Inter32nd / Inter64th,
        { PartRows }
    ],
>;
type InParts<D> = OutRows<D, m![Intermediate % Inter16th / Inter64th, { PartRows }]>;
/// Each row's largest magnitude: of a slice's outputs, of a cluster's, of both clusters'.
type OutMax = OutRows<f32, Row16>;
type RowMax<C, S> = DmTensor<f32, Chip, C, m![{ RowSlices }, { S }], Row16>;
type GroupS = m![Intermediate % InterHalf / Inter16th];

/// The gated product's codes, by the parts the down projection's slices take.
pub(super) type PartsHbm = HbmTensor<
    f8e4m3,
    Chip,
    m![
        Tiles,
        Intermediate / Inter64th,
        R / 8,
        R % 8,
        Intermediate % Inter64th
    ],
>;

/// A half of a layer's weight.
pub(super) struct Half;

impl Module<(&MlpWeight<Layered<DEPTH, Hbm>>, usize, usize)> for Half {
    type Output = HalfWeight;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (weight, layer, half): (&MlpWeight<Layered<DEPTH, Hbm>>, usize, usize),
    ) -> HalfWeight {
        let codes = weight.codes.layer(layer);
        // SAFETY: a slice's outputs are its halves in order.
        let halves = unsafe {
            (codes.view()).reshape::<Chip, m![
                { ClInter },
                { MlpS },
                Intermediate % Inter16th / Inter32nd,
                Intermediate % Inter32nd,
                Hidden % 128
            ]>()
        };
        halves
            .tile::<m![Intermediate % Inter16th / Inter32nd], 1, m![
                { ClInter },
                { MlpS },
                Intermediate % Inter16th / Inter32nd = 1 # (Intermediate % Inter16th / Inter32nd),
                Intermediate % Inter32nd,
                Hidden % 128
            ]>(half)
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
pub(super) struct GatedWaves;

impl
    Module<(
        &Ffn<Layered<DEPTH, Hbm>>,
        usize,
        (&MiddleHbm, &NormGain),
        (WaveCodes, Staged, HalfWeight),
    )> for GatedWaves
{
    type Output = (
        PartsHbm,
        RowScalesHbm,
        DownWeightDm,
        (DownRows, DownRows),
        DownScales,
        Staged,
    );

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (mlp, l, (middle, gain), (codes, staged, gate_low)): (
            &Ffn<Layered<DEPTH, Hbm>>,
            usize,
            (&MiddleHbm, &NormGain),
            (WaveCodes, Staged, HalfWeight),
        ),
    ) -> Self::Output {
        let multiply = |device: &mut Device, rows: &RowsTrf, weight: &HalfWeight| {
            Contract::<Sums, Switch<Main>>::new().forward(device, (rows, weight))
        };
        let value = |device: &mut Device,
                     values: Values,
                     half: usize,
                     (sums, by): (&Sums, &ByRow),
                     scales: &OutScales| {
            let out = Fill::<ByOut>::new().forward(device, (scales, half));
            Descale::<Values>::new().forward(device, (values, half, (sums, by, &out)))
        };
        let store = |device: &mut Device,
                     (mut codes_hbm, mut scales_hbm): (PartsHbm, RowScalesHbm),
                     wave: usize,
                     (gate, up): (Values, Values)| {
            // SAFETY: a slice's halves are its parts in order.
            let (gate, up): (InParts<bf16>, InParts<bf16>) =
                unsafe { (gate.reshape(), up.reshape()) };
            let product = Target::<SwiGlu, InParts<bf16>, Direct<Sub>>::default()
                .forward(device, (&gate, &up));
            let max = Magnitude::<_, OutMax, Direct<Sub>>::new().forward(device, &product);
            let max = Spread::<RowMax<ClInter, GroupS>>::new().forward(device, &max);
            let max = Max::<Intermediate, RowMax<ClInter, m![8]>, Direct<Sub>>::new()
                .forward(device, &max);
            let peer =
                Contramap::<RowMax<ClInter, m![8]>, ClusterSwap>::new().forward(device, &max);
            let max = Max::<Intermediate, RowMax<ClRep, m![8]>, Direct<Sub>>::new()
                .forward(device, (&max, &peer));
            let scales =
                Scale::<Fp8Channel, RowMax<ClRep, m![8]>, Direct<Sub>>::new().forward(device, &max);
            let everywhere = Spread::<ScalesDm>::new().forward(device, &scales);
            let factors = Fill::<VrfTensor<f32, Chip, ClInter, OutS, Row16>>::new()
                .forward(device, &everywhere);
            let codes = Encode::<Fp8Channel, InParts<f8e4m3>, Direct<Sub>>::new()
                .forward(device, (&product, &factors));
            let stored = Spread::<RowMax<ClRep, m![1 # 8]>>::new().forward(device, &scales);
            // SAFETY: a launch's tiles are its waves' tiles in order.
            let (codes_place, scales_place) = unsafe {
                (
                    (codes_hbm.view_mut()).reshape::<Chip, m![
                        Wave,
                        Quarter,
                        Intermediate / Inter64th,
                        R,
                        Intermediate % Inter64th
                    ]>(),
                    (scales_hbm.view_mut()).reshape::<Chip, m![Wave, Quarter, R, 1]>(),
                )
            };
            codes.view().to_hbm_view(
                &mut device.tdma,
                codes_place.tile::<m![Wave], 1, m![
                    Wave = 1 #{!} Wave,
                    Quarter,
                    Intermediate / Inter64th,
                    R,
                    Intermediate % Inter64th
                ]>(wave),
            );
            stored.view().to_hbm_view(
                &mut device.tdma,
                scales_place.tile::<m![Wave], 1, m![Wave = 1 #{!} Wave, Quarter, R, 1]>(wave),
            );
            (codes_hbm, scales_hbm)
        };

        let gate_scales = Move::<OutScales>::new().forward(device, &mlp.gate_proj.scales.layer(l));
        let up_scales = Move::<OutScales>::new().forward(device, &mlp.up_proj.scales.layer(l));

        // A contraction is issued before the passes over the last one's sums: each has a place.
        let (rows, by) = Register.forward(device, &staged);
        let gate_high = Half.forward(device, (&mlp.gate_proj, l, 1));
        let sums = multiply(device, &rows, &gate_low);
        let x = Middle.forward(device, (middle, 1));
        let x = Normed.forward(device, (&x, gain));
        let codes = Coded.forward(device, (codes, 1, &x));
        let staged = Stage.forward(device, (staged, &codes, 1));
        let next = multiply(device, &rows, &gate_high);
        let gate = value(device, Values::new(), 0, (&sums, &by), &gate_scales);
        let up_low = Half.forward(device, (&mlp.up_proj, l, 0));
        let sums = multiply(device, &rows, &up_low);
        let gate = value(device, gate, 1, (&next, &by), &gate_scales);
        let up_high = Half.forward(device, (&mlp.up_proj, l, 1));
        let next = multiply(device, &rows, &up_high);
        let up = value(device, Values::new(), 0, (&sums, &by), &up_scales);

        let (rows, by_next) = Register.forward(device, &staged);
        let sums = multiply(device, &rows, &gate_low);
        let up = value(device, up, 1, (&next, &by), &up_scales);
        let inter = (PartsHbm::new(), RowScalesHbm::new());
        let inter = store(device, inter, 0, (gate, up));
        let next = multiply(device, &rows, &gate_high);
        let gate = value(device, Values::new(), 0, (&sums, &by_next), &gate_scales);
        let w_down = Move::<DownWeightDm>::new().forward(device, (&mlp.down_proj, l));
        let down_scales = Move::<DownScales>::new().forward(device, (&inter.1, 0));
        let down_rows = (
            Move::<DownRows>::new().forward(device, (&inter.0, 0)),
            Move::<DownRows>::new().forward(device, (&inter.0, 1)),
        );
        let sums = multiply(device, &rows, &up_low);
        let gate = value(device, gate, 1, (&next, &by_next), &gate_scales);
        let next = multiply(device, &rows, &up_high);
        let up = value(device, Values::new(), 0, (&sums, &by_next), &up_scales);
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
