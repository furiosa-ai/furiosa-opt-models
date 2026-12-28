//! Adaptive final RMS norm and gated residual add.

use crate::Module;
use crate::ops::functional::attention::packed::Rows;
use crate::ops::functional::normalization::rms_norm::share;
use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::ops::primitives::{Along, Contramap, Everywhere, Fold, Map, Monoid, Packets};
use crate::tensor::Weight;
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

impl<R: AxisName> Strips<R> {
    pub(crate) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<R: AxisName, W: AxisName, X: M> Module<(&Tile<bf16, W, X>, &mut Rows<R, W, X>, usize)>
    for Strips<R>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (tile, rows, at): (&Tile<bf16, W, X>, &mut Rows<R, W, X>, usize),
    ) {
        tile.view().to_hbm_view(
            &mut device.tdma,
            // SAFETY: the tiles split the row axis in row order; every cell keeps its address.
            unsafe { rows.view_mut().reshape::<X, Banded<R, W>>() }.tile::<m![
                { Symbol<Strips<R>> }
            ], 1, m![
                { Symbol<Strips<R>> } = 1 #{!} ({ Symbol<Strips<R>> }),
                Strip,
                W
            ]>(at),
        );
    }
}

/// A written per-feature vector, widened.
impl<Width: AxisName, const EPSILON: usize, X: M, T> Module<&Feature<bf16, Width, X>>
    for FinalNorm<Width, EPSILON, X, T>
{
    type Output = Operand<Width, X>;

    fn forward(&self, device: &mut Device, in_dm: &Feature<bf16, Width, X>) -> Self::Output {
        Contramap::<Self::Output, Direct<Sub>>::new().forward(device, in_dm.view())
    }
}

/// One modality's final norm: RMS normalization rounded to BF16, then `bf16(n * (1 + scale) +
/// shift)` of its timestep row, `EPSILON` epsilon's FP32 bits and the gain `weight` held as `T`.
#[derive(DeviceSend)]
pub struct FinalNorm<
    Width: AxisName,
    const EPSILON: usize,
    X: M = m![1],
    T = HbmTensor<bf16, X, m![Width]>,
> {
    pub weight: Weight<m![Width], X, T>,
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
        let weight: Feature<bf16, Width, X> = self.weight.tensor().view().to_dm(&mut device.tdma);
        let weight = self.forward(&mut *device, &weight);
        let scale: Feature<bf16, Width, X> = scale.view().to_dm(&mut device.tdma);
        type Features<W> = Packets<m![W % 128 / 8], m![W % 8]>;
        let gain = Map::<Operand<Width, X>, Features<Width>>::on(Main, |x| {
            x.narrow().add(1.0_f32).widen()
        })
        .forward(&mut *device, scale.view());
        let shift: Feature<bf16, Width, X> = shift.view().to_dm(&mut device.tdma);
        let shift = self.forward(&mut *device, &shift);
        let mut output = HbmTensor::new();
        for tile in 0..Strips::<R>::SIZE {
            let rows: Tile<bf16, Width, X> = {
                // SAFETY: the tiles split the row axis in row order; every cell keeps its address.
                unsafe { input.view().reshape::<X, Banded<R, Width>>() }
                    .tile::<m![{ Symbol<Strips<R>> }], 1, m![
                        { Symbol<Strips<R>> } = 1 # ({ Symbol<Strips<R>> }), Strip, Width
                    ]>(tile)
                    .to_dm(&mut device.tdma)
            };
            let inverse: RowOperand<Width, X> = {
                let variance = Fold::<
                    { Monoid::Sum },
                    DmTensor<f32, X, Half, m![Strip % 32 / 8, 64], m![Strip % 8, 1 # 8]>,
                    Along<Width, Eights<Width>, m![Strip % 8], m![1 # 8], Everywhere>,
                >::on(
                    Main,
                    |x| x.narrow().square(),
                    |sum| {
                        sum.div(const { Width::SIZE as f32 })
                            .pad()
                            .plus(const { share::<EPSILON>(<m![Width / 128] as M>::SIZE) })
                    },
                )
                .forward(&mut *device, rows.view());
                // SAFETY: every slice holds the same row statistic; each row keeps its address.
                let variance: DmTensor<f32, X, Half, Slices<Width>, m![Strip % 8, 1 # 8]> =
                    unsafe { variance.reshape() };
                Map::<RowOperand<Width, X>, Packets<m![Strip % 8], m![1 # 8]>>::on(Sub, |square| {
                    square.first().rsqrt().pad()
                })
                .forward(&mut *device, variance.view())
            };
            let normalized = Map::<Tile<bf16, Width, X>, Eights<Width>>::on(Main, |x| {
                x.narrow().mul(&inverse).mul1(&weight).widen()
            })
            .forward(&mut *device, rows.view());
            let modulated = Map::<Tile<bf16, Width, X>, Eights<Width>>::on(Main, |x| {
                x.narrow().mul(&gain).add(&shift).widen()
            })
            .forward(&mut *device, normalized.view());
            Strips::<R>::new().forward(&mut *device, (&modulated, &mut output, tile));
        }
        output
    }
}
