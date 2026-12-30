//! Rows over the feature slices of a cluster, and rows in HBM a tile at a time.

use super::super::{
    Chunk, Cluster, FeatureSlices, Lines, Operand, Spread, Tile, TilePart, TileParts, TileRows,
};
use super::gain::Learned;
use super::{RmsNorm, share};
use crate::Module;
use crate::functional::scalar;

use crate::primitives::hardware::layout::Single;
use crate::primitives::hardware::ve::Packets;
use crate::primitives::reduce::{Along, Everywhere};
use crate::primitives::{Map, Monoid, Reduce, Transport, contramap, map, reduce};
use crate::tensor::Parameter;
use core::borrow::Borrow;
use furiosa_opt_std::prelude::stage::Way::Way4;
use furiosa_opt_std::prelude::*;

impl<Width: AxisName, const EPSILON: usize, Chips: M, Table>
    Module<&HbmTensor<bf16, Chips, m![Width]>> for RmsNorm<Width, EPSILON, Chips, Table>
where
    Table: Learned<Width, Chips>,
{
    type Output = HbmTensor<bf16, Chips, m![Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Width]>,
    ) -> Self::Output {
        let input =
            contramap::<Spread<Width, Single, Chips>, { Transport::Tdma }, (), _>(device, input);
        let normalized = self.forward(&mut *device, &input);
        contramap::<Self::Output, { Transport::Tdma }, (), _>(device, &normalized)
    }
}

/// The FP32 vectors of the features the scaling pass keeps in its registers: the weight.
const VECTORS: usize = 1;

/// A slice's part of a row.
type Eights<W> = Packets<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>;

/// Rows of `D` normalized by their RMS and the learned weight, rounded once to BF16, a tile at a
/// time: tile t computes while tile t + 1 arrives and tile t - 1 is stored.
impl<D, Width: AxisName, R: AxisName, const EPSILON: usize, Chips: M, T>
    Module<&HbmTensor<D, Chips, m![R, Width]>>
    for RmsNorm<Width, EPSILON, Chips, Parameter<m![Width], Chips, T>>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Width]>;

    // The rows' chip mapping decides how many chips a launch of the norm runs on.
    const TOPOLOGY: Topology = Topology {
        chips: Chips::SIZE as u8,
        pes: 8,
    };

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
            contramap::<_, { Transport::Tdma }, (), _>(device, (input
                .view()
                .tile::<m![R / ({ T<Width> })], 1, m![R / ({ T<Width> }) = 1 # (R / ({ T<Width> })), R % ({ T<Width> }), Width]>(at), tile.view_mut()));
        };
        let mut output = HbmTensor::new();
        let mut store = |device: &mut Device,
                         tile: &Tile<bf16, R, Width, VECTORS, Chips>,
                         at: usize| {
            contramap::<_, { Transport::Tdma }, (), _>(device, (tile.view(), output
                    .view_mut()
                    .tile::<m![R / ({ T<Width> })], 1, m![R / ({ T<Width> }) = 1 #{!} (R / ({ T<Width> })), R % ({ T<Width> }), Width]>(at)));
        };
        let weight = contramap::<Tile<bf16, R, Width, VECTORS, Chips>, { Transport::Tdma }, (), _>(
            device,
            self.weight.tensor().view(),
        );
        let weight = contramap::<
            Operand<f32, R, Width, VECTORS, Chips>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(&mut *device, weight.view());
        let normalize =
            |device: &mut Device,
             rows: &Tile<D, R, Width, VECTORS, Chips>,
             normalized: &mut Tile<bf16, R, Width, VECTORS, Chips>| {
                type Mean<R, Width, Chips> = DmTensor<
                    f32,
                    Chips,
                    m![R % ({ T<Width> }) / ({ Symbol<Lines<Width, VECTORS>> })],
                    m![
                        R % ({ Symbol<Lines<Width, VECTORS>> }),
                        { Symbol<TileParts<Width, VECTORS>> }
                    ],
                    m![1 # 8],
                >;
                let mean = reduce(
                    &mut *device,
                    Reduce::<
                        { Monoid::Sum },
                        Mean<R, Width, Chips>,
                        Along<Width, Eights<Width>, m![1], m![1 # 8], Everywhere>,
                    >::on(
                        |x| x.narrow().square(),
                        |sum| {
                            sum.div(const { Width::SIZE as f32 })
                                .pad()
                                .plus(const { share::<EPSILON>(TileParts::<Width, VECTORS>::SIZE) })
                        },
                    ),
                    rows.view(),
                );
                // SAFETY: every slice of a row holds the same statistic.
                let mean: Tile<f32, R, Width, VECTORS, Chips, m![1 # 8]> =
                    unsafe { mean.reshape() };
                let inverse = map(
                    &mut *device,
                    Map::<
                        Operand<f32, R, Width, VECTORS, Chips, m![1 # 8]>,
                        Packets<m![1], m![1 # 8]>,
                        { Tu::Sub },
                    >::on(|square| square.first().rsqrt().pad()),
                    mean.view(),
                );
                map(
                    device,
                    Map::<Tile<bf16, R, Width, VECTORS, Chips>, Eights<Width>>::on(|x| {
                        x.narrow().mul(&inverse).mul1(&weight).widen()
                    }),
                    (rows.view(), normalized.view_mut()),
                );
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

/// A feature slice's part of every row, eight features at a time.
type RowEights<Width, Rows> =
    Packets<m![Rows, Width % ({ Symbol<Chunk<Width>> }) / 8], m![Width % 8]>;

/// Per-feature FP32 operands of the normalized rows' pass.
pub(in super::super) type Features<Width, Chips> =
    VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![Width % ({ Symbol<Chunk<Width>> })]>;

/// The packets a gain multiplies in: each row's features four at a time.
type Normalized<Width, Rows, Chips> = VeTensorShape<
    Chips,
    Cluster,
    FeatureSlices<Width>,
    m![(Rows, Width % ({ Symbol<Chunk<Width>> }) / 8), Width % 8 / 4],
    m![Width % 8 % 4],
>;

/// `input * gain / sqrt(mean(input²) + epsilon)` per row with FP32 statistics and one BF16
/// rounding; epsilon joins the whole row's mean square once, as a device operand.
pub(in super::super) fn normalize<Width: AxisName, Rows: AxisName, Chips: M, Gain>(
    device: &mut Device,
    input: &Spread<Width, Rows, Chips>,
    epsilon: &HbmTensor<f32, Chips, m![1 # 8]>,
    gain: Gain,
) -> Spread<Width, Rows, Chips>
where
    Gain: IntoBranchedOperand<f32, Normalized<Width, Rows, Chips>>
        + StashTransition<Fresh, f32, { Way4 }, Next = Fresh>
        + Copy,
{
    let epsilon = contramap::<
        DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![1 # 8]>,
        { Transport::Tdma },
        (),
        _,
    >(device, epsilon);
    let epsilon = scalar::register(device, &epsilon);
    let variance = reduce(
        &mut *device,
        Reduce::<
            { Monoid::Sum },
            DmTensor<f32, Chips, Cluster, Reduced, m![Rows, 1 # 8]>,
            Along<Width, RowEights<Width, Rows>, m![Rows], m![1 # 8], Everywhere>,
        >::on(
            |x| x.narrow().square(),
            |sum| sum.div(const { Width::SIZE as f32 }).pad(),
        ),
        input.view(),
    );
    // Every slice holds the same row scalar; each row keeps its original address.
    let variance: DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![Rows, 1 # 8]> =
        // SAFETY: every slice the reduction joined holds the same row scalar.
        unsafe { variance.reshape() };
    let inverse = map(
        &mut *device,
        Map::<
            VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![Rows, 1 # 8]>,
            Packets<m![Rows], m![1 # 8]>,
            { Tu::Sub },
        >::on(|square| square.first().add(&epsilon).rsqrt().pad()),
        variance.view(),
    );
    map(
        device,
        Map::<Spread<Width, Rows, Chips>, RowEights<Width, Rows>>::on(|x| {
            x.narrow().mul(&inverse).mul1(gain).widen()
        }),
        input.view(),
    )
}
