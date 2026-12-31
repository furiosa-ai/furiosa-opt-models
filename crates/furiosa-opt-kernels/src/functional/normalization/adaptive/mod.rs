//! Adaptive final RMS norm and gated residual add.

use crate::functional::normalization::RmsNorm;
use crate::functional::shape::Tiles;
use crate::functional::shape::packed::Rows;
use crate::primitives::order::Packets;
use crate::primitives::reduce::{Along, Everywhere};
use crate::primitives::{Map, Reduce, Transport, contramap, map, reduce};
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;

axes![Strip = 64];

/// The tiles of a packed sequence.
pub(crate) type Strips<R> = Tiles<R, Strip>;

impl<R: AxisName> Strips<R> {
    /// Writes tile `at` of the packed rows.
    #[inline(always)]
    pub(crate) fn store<W: AxisName, X: M>(
        device: &mut Device,
        tile: &Tile<bf16, W, X>,
        rows: &mut Rows<R, W, X>,
        at: usize,
    ) {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                tile.view(),
                rows.view_mut().relabel::<X, Banded<R, W>>().tile::<m![
                    { Symbol<Strips<R>> }
                ], 1, m![
                    { Symbol<Strips<R>> } = 1 #{!} ({ Symbol<Strips<R>> }),
                    Strip,
                    W
                ]>(at),
            ),
        );
    }
}

pub(crate) type Banded<R, W> = m![{ Symbol<Strips<R>> }, Strip, W];
pub(crate) type Half = m![Strip / 32];
pub(crate) type Slices<W> = m![Strip % 32 / 8, W / 128 # 64];
pub(crate) type Tile<D, W, X = m![1]> = DmTensor<D, X, Half, Slices<W>, m![Strip % 8, W % 128]>;
pub(crate) type Feature<D, W, X = m![1]> = DmTensor<D, X, Half, Slices<W>, m![W % 128]>;
pub(crate) type Operand<W, X = m![1]> = VrfTensor<f32, X, Half, Slices<W>, m![W % 128]>;
type RowOperand<W, X = m![1]> = VrfTensor<f32, X, Half, Slices<W>, m![Strip % 8, 1 # 8]>;
type Eights<W> = Packets<m![Strip % 8, W % 128 / 8], m![W % 8]>;

/// One timestep's `(shift, scale)`.
pub type Shift<W, Chips = m![1]> = (HbmTensor<bf16, Chips, m![W]>, HbmTensor<bf16, Chips, m![W]>);

/// `bf16(n * (1 + scale) + shift)` of each row, `n` the row over its RMS times `weight`, rounded to
/// BF16; `EPSILON` holds the FP32 epsilon's bits.
impl<R: AxisName, Width: AxisName, const EPSILON: usize, X: M> RmsNorm
    for (
        &Rows<R, Width, X>,
        &Shift<Width, X>,
        &HbmTensor<bf16, X, m![Width]>,
        F32<EPSILON>,
    )
{
    type Output = Rows<R, Width, X>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, (shift, scale), weight, _) = self;
        let weight =
            contramap::<Feature<bf16, Width, X>, { Transport::Tdma }, (), _>(device, weight.view());
        let weight = widened(&mut *device, &weight);
        let scale =
            contramap::<Feature<bf16, Width, X>, { Transport::Tdma }, (), _>(device, scale.view());
        type Features<W> = Packets<m![W % 128 / 8], m![W % 8]>;
        let gain = map(
            &mut *device,
            Map::<Operand<Width, X>, Features<Width>>::on(|x| x.narrow().add(1.0_f32).widen()),
            scale.view(),
        );
        let shift =
            contramap::<Feature<bf16, Width, X>, { Transport::Tdma }, (), _>(device, shift.view());
        let shift = widened(&mut *device, &shift);
        let mut output = HbmTensor::new();
        for tile in 0..Strips::<R>::SIZE {
            let rows: Tile<bf16, Width, X> = {
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    input
                        .view()
                        .relabel::<X, Banded<R, Width>>()
                        .tile::<m![{ Symbol<Strips<R>> }], 1, m![
                            { Symbol<Strips<R>> } = 1 # ({ Symbol<Strips<R>> }), Strip, Width
                        ]>(tile),
                )
            };
            let inverse: RowOperand<Width, X> = {
                let variance = reduce(
                    &mut *device,
                    Reduce::<
                        { ReduceOp::Sum },
                        DmTensor<f32, X, Half, m![Strip % 32 / 8, 64], m![Strip % 8, 1 # 8]>,
                        Along<Width, Eights<Width>, m![Strip % 8], m![1 # 8], Everywhere>,
                    >::on(
                        |x| x.narrow().square(),
                        |sum| {
                            sum.div(const { Width::SIZE as f32 })
                                .pad()
                                .plus(const { F32::<EPSILON>::share(<m![Width / 128] as M>::SIZE) })
                        },
                    ),
                    rows.view(),
                );
                // SAFETY: every slice holds the same row statistic; each row keeps its address.
                let variance: DmTensor<f32, X, Half, Slices<Width>, m![Strip % 8, 1 # 8]> =
                    unsafe { variance.reshape() };
                map(
                    &mut *device,
                    Map::<RowOperand<Width, X>, Packets<m![Strip % 8], m![1 # 8]>, { Tu::Sub }>::on(
                        |square| square.first().rsqrt().pad(),
                    ),
                    variance.view(),
                )
            };
            let normalized = map(
                &mut *device,
                Map::<Tile<bf16, Width, X>, Eights<Width>>::on(|x| {
                    x.narrow().mul(&inverse).mul1(&weight).widen()
                }),
                rows.view(),
            );
            let modulated = map(
                &mut *device,
                Map::<Tile<bf16, Width, X>, Eights<Width>>::on(|x| {
                    x.narrow().mul(&gain).add(&shift).widen()
                }),
                normalized.view(),
            );
            Strips::<R>::store(&mut *device, &modulated, &mut output, tile);
        }
        output
    }
}

/// A written per-feature vector, widened.
fn widened<Width: AxisName, X: M>(
    device: &mut Device,
    in_dm: &Feature<bf16, Width, X>,
) -> Operand<Width, X> {
    contramap::<Operand<Width, X>, { Transport::Direct(Tu::Sub) }, (), _>(device, in_dm.view())
}
