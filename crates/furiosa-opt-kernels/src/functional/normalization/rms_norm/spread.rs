//! Rows in HBM a tile at a time.

use super::super::{Lines, Operand, Tile, TilePart, TileParts, TileRows};
use crate::functional::normalization::RmsNorm;
use crate::functional::normalization::rms_norm;
use crate::primitives::order::{Lanes as _, Packets};
use crate::primitives::reduce::Along;
use crate::primitives::{Map, Reduce, Transport, contramap, map, reduce};
use crate::tensor::scalar::{F32, Readable};
use crate::tensor::{Parameter, dm, hbm, prelude::*, view};
use core::borrow::Borrow;

/// The FP32 vectors of the features the scaling pass keeps in its registers: the weight.
const VECTORS: usize = 1;

/// A slice's part of a row.
type Eights<W> = Packets<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>;

/// Rows of `D` normalized by their RMS and the learned weight, rounded once to BF16, a tile at a
/// time: tile t computes while tile t + 1 arrives and tile t - 1 is stored.
impl<D, Width: AxisName, R: AxisName, const EPSILON: usize, Chips: M> RmsNorm
    for (
        &HbmTensor<D, Chips, m![R, Width]>,
        &HbmTensor<bf16, Chips, m![Width]>,
        F32<EPSILON>,
    )
where
    D: Readable,
{
    type Output = HbmTensor<bf16, Chips, m![R, Width]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (input, weight, _) = self;
        type T<Width> = Symbol<TileRows<Width, VECTORS>>;
        let tiles = const {
            assert!(
                R::SIZE.is_multiple_of(TileRows::<Width, VECTORS>::SIZE),
                "rows come in whole tiles"
            );
            R::SIZE / TileRows::<Width, VECTORS>::SIZE
        };
        let stage = |device: &mut Device,
                     at: usize,
                     tile: &mut Tile<D, R, Width, VECTORS, Chips>| {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    view::tile::<
                        m![R / ({ T<Width> })],
                        1,
                        m![R / ({ T<Width> }) = 1 # (R / ({ T<Width> })), R % ({ T<Width> }), Width],
                        _,
                    >(input.view(), at),
                    tile.view_mut(),
                ),
            );
        };
        let mut output = hbm();
        let mut store = |device: &mut Device,
                         tile: &Tile<bf16, R, Width, VECTORS, Chips>,
                         at: usize| {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    tile.view(),
                    view::tile::<
                        m![R / ({ T<Width> })],
                        1,
                        m![R / ({ T<Width> }) = 1 #{!} (R / ({ T<Width> })), R % ({ T<Width> }), Width],
                        _,
                    >(output.view_mut(), at),
                ),
            );
        };
        let weight = contramap::<Tile<bf16, R, Width, VECTORS, Chips>, { Transport::Tdma }, (), _>(
            device,
            weight.view(),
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
                    m![R % ({ T<Width> }) / ({ Lines<Width, VECTORS> })],
                    m![
                        R % ({ Lines<Width, VECTORS> }),
                        { Symbol<TileParts<Width, VECTORS>> }
                    ],
                    m![1 # 8],
                >;
                let mean = reduce(
                    &mut *device,
                    Reduce::<
                        { ReduceOp::Sum },
                        Mean<R, Width, Chips>,
                        Along<Width, Eights<Width>, m![1], m![1 # 8], true>,
                    >::on(
                        |x| x.fours().square(),
                        |sum| {
                            sum.div(const { Width::SIZE as f32 }).pad().plus(
                                const { F32::<EPSILON>::share(TileParts::<Width, VECTORS>::SIZE) },
                            )
                        },
                    ),
                    rows.view(),
                );
                let mean: Tile<f32, R, Width, VECTORS, Chips, m![1 # 8]> = view::relabel(mean);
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
                    Map::<Tile<bf16, R, Width, VECTORS, Chips>, Eights<Width>>::fours(|x| {
                        x.mul(&inverse).mul1(&weight)
                    }),
                    (rows.view(), normalized.view_mut()),
                );
            };
        let (mut first, mut second): (
            Tile<D, R, Width, VECTORS, Chips>,
            Tile<D, R, Width, VECTORS, Chips>,
        ) = (dm(), dm());
        let (mut kept, mut held): (
            Tile<bf16, R, Width, VECTORS, Chips>,
            Tile<bf16, R, Width, VECTORS, Chips>,
        ) = (dm(), dm());
        stage(&mut *device, 0, &mut first);
        if const { R::SIZE / TileRows::<Width, VECTORS>::SIZE > 1 } {
            stage(&mut *device, 1, &mut second);
        }
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            normalize(&mut *device, &first, &mut kept);
            stage(&mut *device, (at + 2).min(tiles - 1), &mut first);
            store(&mut *device, &kept, at);
            normalize(&mut *device, &second, &mut held);
            stage(&mut *device, (at + 3).min(tiles - 1), &mut second);
            store(&mut *device, &held, at + 1);
        }
        if const { R::SIZE / TileRows::<Width, VECTORS>::SIZE % 2 == 1 } {
            normalize(&mut *device, &first, &mut kept);
            store(&mut *device, &kept, tiles - 1);
        }
        output
    }
}

/// The same by a gain held in any form of its tensor.
impl<D, Width: AxisName, R: AxisName, const EPSILON: usize, Chips: M, T> RmsNorm
    for (
        &HbmTensor<D, Chips, m![R, Width]>,
        &Parameter<m![Width], Chips, T>,
        F32<EPSILON>,
    )
where
    D: Readable,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Width]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (input, gain, epsilon) = self;
        rms_norm(device, (input, gain.tensor(), epsilon))
    }
}
