//! Adaptive final RMS norm and gated residual add.

use crate::Module;
use crate::functional::attention::packed::Rows;
use crate::functional::normalization::rms_norm::share;
use crate::primitives::hardware::layout::Hbm;
use crate::primitives::hardware::ve::Packets;
use crate::primitives::reduce::{Along, Everywhere};
use crate::primitives::{Map, Monoid, Reduce, Transport, contramap, map, reduce};
use crate::tensor::Parameter;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;
use std::marker::PhantomData;

pub mod gated;

axes![Strip = 64];

/// The tiles of a packed sequence.
#[derive(Clone, Debug)]
pub(crate) struct Strips<R>(PhantomData<R>);

impl<R: AxisName> AxisName for Strips<R> {
    const NAME: Ident = Ident::new("Strips");
    const SIZE: usize = R::SIZE / Strip::SIZE;
}

pub(crate) type Banded<R, W> = m![{ Symbol<Strips<R>> }, Strip, W];
pub(crate) type Half = m![Strip / 32];
pub(crate) type Slices<W> = m![Strip % 32 / 8, W / 128 # 64];
pub(crate) type Tile<D, W, X = m![1]> = DmTensor<D, X, Half, Slices<W>, m![Strip % 8, W % 128]>;
pub(crate) type Feature<D, W, X = m![1]> = DmTensor<D, X, Half, Slices<W>, m![W % 128]>;
pub(crate) type Operand<W, X = m![1]> = VrfTensor<f32, X, Half, Slices<W>, m![W % 128]>;
type RowOperand<W, X = m![1]> = VrfTensor<f32, X, Half, Slices<W>, m![Strip % 8, 1 # 8]>;
type Eights<W> = Packets<m![Strip % 8, W % 128 / 8], m![W % 8]>;

/// A written per-feature vector, widened.
impl<Width: AxisName, const EPSILON: usize, X: M, T> Module<&Feature<bf16, Width, X>>
    for FinalNorm<Width, EPSILON, X, T>
{
    type Output = Operand<Width, X>;

    fn forward(&self, device: &mut Device, in_dm: &Feature<bf16, Width, X>) -> Self::Output {
        contramap::<Self::Output, { Transport::Direct(Tu::Sub) }, (), _>(device, in_dm.view())
    }
}

/// One modality's final norm: RMS normalization rounded to BF16, then `bf16(n * (1 + scale) +
/// shift)` of its timestep row, `EPSILON` epsilon's FP32 bits and the gain `weight` held as `T`.
#[derive(DeviceSend, Transfer)]
pub struct FinalNorm<
    Width: AxisName,
    const EPSILON: usize,
    X: M = m![1],
    T = HbmTensor<bf16, X, m![Width]>,
> {
    pub weight: Parameter<m![Width], X, T>,
}

/// One timestep's `(shift, scale)`.
pub type Shift<W, Chips = m![1]> = (HbmTensor<bf16, Chips, m![W]>, HbmTensor<bf16, Chips, m![W]>);

impl<'x, 's, R: AxisName, Width: AxisName, const EPSILON: usize, X: M, T>
    Module<(&'x Rows<R, Width, X>, &'s Shift<Width, X>)> for FinalNorm<Width, EPSILON, X, T>
where
    T: Borrow<HbmTensor<bf16, X, m![Width]>>,
{
    type Output = Rows<R, Width, X>;

    fn forward(
        &self,
        device: &mut Device,
        (input, (shift, scale)): (&'x Rows<R, Width, X>, &'s Shift<Width, X>),
    ) -> Self::Output {
        let weight = contramap::<Feature<bf16, Width, X>, { Transport::Tdma }, (), _>(
            device,
            self.weight.tensor().view(),
        );
        let weight = self.forward(&mut *device, &weight);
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
        let shift = self.forward(&mut *device, &shift);
        let mut output = HbmTensor::new();
        for tile in 0..Strips::<R>::SIZE {
            let rows: Tile<bf16, Width, X> = {
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    Hbm::<X, Banded<R, Width>>::regroup_view(input.view())
                        .tile::<m![{ Symbol<Strips<R>> }], 1, m![
                            { Symbol<Strips<R>> } = 1 # ({ Symbol<Strips<R>> }), Strip, Width
                        ]>(tile),
                )
            };
            let inverse: RowOperand<Width, X> = {
                let variance = reduce(
                    &mut *device,
                    Reduce::<
                        { Monoid::Sum },
                        DmTensor<f32, X, Half, m![Strip % 32 / 8, 64], m![Strip % 8, 1 # 8]>,
                        Along<Width, Eights<Width>, m![Strip % 8], m![1 # 8], Everywhere>,
                    >::on(
                        |x| x.narrow().square(),
                        |sum| {
                            sum.div(const { Width::SIZE as f32 })
                                .pad()
                                .plus(const { share::<EPSILON>(<m![Width / 128] as M>::SIZE) })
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
            store(&mut *device, &modulated, &mut output, tile);
        }
        output
    }
}

/// Writes tile `at` of the packed rows.
pub(crate) fn store<R: AxisName, W: AxisName, X: M>(
    device: &mut Device,
    tile: &Tile<bf16, W, X>,
    rows: &mut Rows<R, W, X>,
    at: usize,
) {
    // SAFETY: the tiles split the rows in order; every cell keeps its address.
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            tile.view(),
            unsafe { rows.view_mut().reshape::<X, Banded<R, W>>() }.tile::<m![
                { Symbol<Strips<R>> }
            ], 1, m![
                { Symbol<Strips<R>> } = 1 #{!} ({ Symbol<Strips<R>> }),
                Strip,
                W
            ]>(at),
        ),
    );
}
