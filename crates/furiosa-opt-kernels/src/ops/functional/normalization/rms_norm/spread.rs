//! Rows over the feature slices of a cluster, and rows in HBM a tile at a time.

use core::borrow::Borrow;

use furiosa_opt_std::prelude::stage::Way::Way4;
use furiosa_opt_std::prelude::*;

use super::super::{
    Chunk, Cluster, FeatureSlices, Lines, Spread, Tile, TilePart, TileParts, TileRows,
};
use super::{
    RmsNorm,
    gain::Learned,
    pass::{Lanes, Root, Scale, Squares},
};
use crate::Module;
use crate::ops::functional::scalar;
use crate::tensor::{axis::Single, form::Weight};

impl<Width: AxisName, const EPSILON: usize, Chips: M, Parameter>
    Module<&HbmTensor<bf16, Chips, m![Width]>> for RmsNorm<Width, EPSILON, Chips, Parameter>
where
    Parameter: Learned<Width, Chips>,
{
    type Output = HbmTensor<bf16, Chips, m![Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Width]>,
    ) -> Self::Output {
        let input: Spread<Width, Single, Chips> = input.to_dm(&mut device.tdma);
        self.forward(&mut *device, &input).to_hbm(&mut device.tdma)
    }
}

/// The FP32 vectors of the features the scaling pass keeps in its registers: the weight.
const VECTORS: usize = 1;

/// How a slice's part of a row moves through a norm's passes.
type TileLanes<W> = Lanes<
    m![{ TilePart<W, VECTORS> } / 8],
    m![W % 8],
    m![{ TilePart<W, VECTORS> } / 8, W % 8 / 4 % 2],
    m![W % 4],
>;

/// Rows of `D` normalized by their RMS and the learned weight, rounded once to BF16, a tile at a
/// time: tile t computes while tile t + 1 arrives and tile t - 1 is stored.
impl<D, Width: AxisName, R: AxisName, const EPSILON: usize, Chips: M, T>
    Module<&HbmTensor<D, Chips, m![R, Width]>>
    for RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips, T>>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<D, Chips, m![R, Width]>,
    ) -> Self::Output {
        type T<Width> = Symbol<TileRows<Width, VECTORS>>;
        let tiles = const {
            assert!(
                R::SIZE.is_multiple_of(TileRows::<Width, VECTORS>::SIZE),
                "rows come in whole tiles"
            );
            R::SIZE / TileRows::<Width, VECTORS>::SIZE
        };
        let to_dm = |device: &mut Device,
                     at: usize,
                     tile: &mut Tile<D, R, Width, VECTORS, Chips>| {
            input
                .view()
                .tile::<m![R / ({ T<Width> })], 1, m![R / ({ T<Width> }) = 1 # (R / ({ T<Width> })), R % ({ T<Width> }), Width]>(at)
                .to_dm_view(&mut device.tdma, tile.view_mut());
        };
        let mut output = HbmTensor::new();
        let mut store = |device: &mut Device,
                         tile: &Tile<bf16, R, Width, VECTORS, Chips>,
                         at: usize| {
            tile.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![R / ({ T<Width> })], 1, m![R / ({ T<Width> }) = 1 #{!} (R / ({ T<Width> })), R % ({ T<Width> }), Width]>(at),
            );
        };
        let weight: Tile<bf16, R, Width, VECTORS, Chips> =
            self.weight.tensor().view().to_dm(&mut device.tdma);
        let weight = device
            .sub
            .begin(weight.view())
            .fetch::<m![{ TilePart<Width, VECTORS> } / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ TilePart<Width, VECTORS> } / 8], m![Width % 8]>()
            .to_vrf::<TilePart<Width, VECTORS>>();
        let normalize =
            |device: &mut Device,
             rows: &Tile<D, R, Width, VECTORS, Chips>,
             normalized: &mut Tile<bf16, R, Width, VECTORS, Chips>| {
                let mean: DmTensor<
                f32,
                Chips,
                m![R % ({ Symbol<TileRows<Width, VECTORS>> }) / ({ Symbol<Lines<Width, VECTORS>> })],
                m![R % ({ Symbol<Lines<Width, VECTORS>> }), { Symbol<TileParts<Width, VECTORS>> }],
                m![1 # 8],
            > = Squares::<
                TileLanes<Width>,
                Width,
                m![1],
                m![Width / (Width / ({ Symbol<TileParts<Width, VECTORS>> }))],
                EPSILON,
            >::of(&mut device.main, rows.view())
            .vector_inter_slice_reduce::<
                m![R % ({ Symbol<Lines<Width, VECTORS>> }), { Symbol<TileParts<Width, VECTORS>> }],
                m![1],
            >(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
                // SAFETY: every slice of a row holds the same statistic.
                let mean: Tile<f32, R, Width, VECTORS, Chips, m![1 # 8]> =
                    unsafe { mean.reshape() };
                let inverse =
                    Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
                        .to_vrf::<m![1 # 8]>();
                Scale::<TileLanes<Width>>::of(&mut device.main, rows.view(), &inverse, &weight)
                    .commit_view(normalized.view_mut());
            };
        let (mut first, mut second): (
            Tile<D, R, Width, VECTORS, Chips>,
            Tile<D, R, Width, VECTORS, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        let (mut kept, mut held): (
            Tile<bf16, R, Width, VECTORS, Chips>,
            Tile<bf16, R, Width, VECTORS, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        to_dm(&mut *device, 0, &mut first);
        if const { R::SIZE / TileRows::<Width, VECTORS>::SIZE > 1 } {
            to_dm(&mut *device, 1, &mut second);
        }
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            normalize(&mut *device, &first, &mut kept);
            to_dm(&mut *device, (at + 2).min(tiles - 1), &mut first);
            store(&mut *device, &kept, at);
            normalize(&mut *device, &second, &mut held);
            to_dm(&mut *device, (at + 3).min(tiles - 1), &mut second);
            store(&mut *device, &held, at + 1);
        }
        if const { R::SIZE / TileRows::<Width, VECTORS>::SIZE % 2 == 1 } {
            normalize(&mut *device, &first, &mut kept);
            store(&mut *device, &kept, tiles - 1);
        }
        output
    }
}

type Reduced = m![256];

/// Each row's features in a feature slice, eight at a time.
type Time<Width, Rows> = m![{ Rows }, Width % ({ Symbol<Chunk<Width>> }) / 8];

/// [`Time`] narrowed to four lanes.
type Narrow<Width, Rows> = m![{ Rows }, Width % ({ Symbol<Chunk<Width>> }) / 8, Width % 8 / 4 % 2];

/// How a [`Spread`]'s rows move through a norm's passes.
type SpreadLanes<Width, Rows> =
    Lanes<Time<Width, Rows>, m![Width % 8], Narrow<Width, Rows>, m![Width % 4]>;

/// The feature slices a row spans, whose sums the norm reduces.
type Parts<Width> = m![Width / ({ Symbol<Chunk<Width>> })];

/// Per-feature FP32 operands of the normalized rows' pass.
pub(in super::super) type Features<Width, Chips> =
    VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![Width % ({ Symbol<Chunk<Width>> })]>;

/// The stream shapes a gain multiplies in: each row's features four lanes at a time, split or
/// trimmed.
type Normalized<Width, Rows, Chips> =
    VeTensorShape<Chips, Cluster, FeatureSlices<Width>, Narrow<Width, Rows>, m![Width % 4]>;
type Trimmed<Width, Rows, Chips> =
    VeTensorShape<Chips, Cluster, FeatureSlices<Width>, Time<Width, Rows>, m![Width % 4]>;

/// `input * gain / sqrt(mean(input²) + epsilon)` per row with FP32 statistics and one BF16
/// rounding; epsilon joins the whole row's mean square once, as a device operand.
pub(in super::super) fn normalize<Width: AxisName, Rows: AxisName, Chips: M, Gain>(
    device: &mut Device,
    input: &Spread<Width, Rows, Chips>,
    epsilon: &HbmTensor<f32, Chips, m![1 # 8]>,
    gain: Gain,
) -> Spread<Width, Rows, Chips>
where
    Gain: IntoBranchedOperand<f32, Normalized<Width, m![Rows], Chips>>
        + IntoBranchedOperand<f32, Trimmed<Width, m![Rows], Chips>>
        + StashTransition<Fresh, f32, { Way4 }, Next = Fresh>,
{
    let epsilon: DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![1 # 8]> =
        epsilon.to_dm(&mut device.tdma);
    let epsilon = scalar::register(device, &epsilon);
    let variance: DmTensor<f32, Chips, Cluster, Reduced, m![Rows, 1 # 8]> =
        Squares::<SpreadLanes<Width, m![Rows]>, Width, m![Rows], Parts<Width>, 0>::of(
            &mut device.main,
            input.view(),
        )
        .vector_inter_slice_reduce::<Reduced, m![Rows]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // Every slice holds the same row scalar; each row keeps its original address.
    let variance: DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![Rows, 1 # 8]> =
        unsafe { variance.reshape() };
    let inverse: VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![Rows, 1 # 8]> =
        Root::<m![Rows], m![1 # 8]>::of(&mut device.sub, variance.view(), |square| {
            square.vector_fp_binary(FpBinaryOp::AddF, &epsilon)
        })
        .to_vrf();
    Scale::<SpreadLanes<Width, m![Rows]>>::of(&mut device.main, input.view(), &inverse, gain)
        .commit()
}
