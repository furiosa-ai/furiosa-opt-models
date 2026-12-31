//! Adaptive final RMS norm and gated residual add.

use crate::functional::normalization::RmsNorm;
use crate::functional::shape::Tiles;
use crate::functional::shape::packed::Rows;
use crate::primitives::order::{Lanes as _, Packets};
use crate::primitives::reduce::Along;
use crate::primitives::{Map, Reduce, Transport, contramap, map, reduce};
use crate::tensor::{hbm, prelude::*, scalar::F32, view};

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
                view::tile::<
                    m![ { Symbol<Strips<R>> } ],
                    1,
                    m![ { Symbol<Strips<R>> } = 1 #{!} ({ Symbol<Strips<R>> }), Strip, W ],
                    _,
                >(
                    view::relabel::<HbmTensorViewMut<_, X, Banded<R, W>>, _>(rows.view_mut()),
                    at,
                ),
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
        let widened =
            |device: &mut Device, vector: &HbmTensor<bf16, X, m![Width]>| -> Operand<Width, X> {
                let vector = contramap::<Feature<bf16, Width, X>, { Transport::Tdma }, (), _>(
                    &mut *device,
                    vector.view(),
                );
                contramap::<Operand<Width, X>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    vector.view(),
                )
            };
        let weight = widened(device, weight);
        let scale =
            contramap::<Feature<bf16, Width, X>, { Transport::Tdma }, (), _>(device, scale.view());
        type Features<W> = Packets<m![W % 128 / 8], m![W % 8]>;
        let gain = map(
            &mut *device,
            Map::<Operand<Width, X>, Features<Width>>::fours(|x| x.add(1.0_f32)),
            scale.view(),
        );
        let shift = widened(device, shift);
        let mut output = hbm();
        for tile in 0..Strips::<R>::SIZE {
            let rows: Tile<bf16, Width, X> = {
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    view::tile::<
                        m![{ Symbol<Strips<R>> }],
                        1,
                        m![ { Symbol<Strips<R>> } = 1 # ({ Symbol<Strips<R>> }), Strip, Width ],
                        _,
                    >(
                        view::relabel::<HbmTensorView<_, X, Banded<R, Width>>, _>(input.view()),
                        tile,
                    ),
                )
            };
            let inverse: RowOperand<Width, X> = {
                let variance = reduce(
                    &mut *device,
                    Reduce::<
                        { ReduceOp::Sum },
                        DmTensor<f32, X, Half, m![Strip % 32 / 8, 64], m![Strip % 8, 1 # 8]>,
                        Along<Width, Eights<Width>, m![Strip % 8], m![1 # 8], true>,
                    >::on(
                        |x| x.fours().square(),
                        |sum| {
                            sum.div(const { Width::SIZE as f32 })
                                .pad()
                                .plus(const { F32::<EPSILON>::share(<m![Width / 128] as M>::SIZE) })
                        },
                    ),
                    rows.view(),
                );
                let variance: DmTensor<f32, X, Half, Slices<Width>, m![Strip % 8, 1 # 8]> =
                    view::relabel(variance);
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
                Map::<Tile<bf16, Width, X>, Eights<Width>>::fours(|x| {
                    x.mul(&inverse).mul1(&weight)
                }),
                rows.view(),
            );
            let modulated = map(
                &mut *device,
                Map::<Tile<bf16, Width, X>, Eights<Width>>::fours(|x| x.mul(&gain).add(&shift)),
                normalized.view(),
            );
            Strips::<R>::store(&mut *device, &modulated, &mut output, tile);
        }
        output
    }
}
