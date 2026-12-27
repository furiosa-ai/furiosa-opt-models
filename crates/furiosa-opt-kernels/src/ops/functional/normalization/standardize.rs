//! LayerNorm of rows in data memory: centered, scaled to unit variance, then gained and shifted.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::SliceReduce;
use crate::Module;
use crate::ops::primitives::method::{Main, Sub};
use crate::ops::primitives::{Along, Contramap, Everywhere, Fold, Map, Monoid, Ordered, Packets};

/// A row's statistic in each slice that holds a part of the row.
type Statistic<R> = m![{ R }, 1 # 8];

/// `bf16((x - mean) / sqrt(var + eps) * gain + shift)` over `Width`, FP32 inside and rounded once;
/// `EPS` holds epsilon's FP32 bits.
///
/// - Each slice holds a run of `Part` features of the same rows; statistics sum across the runs.
/// - The variance is that of the centered rows, read again from the BF16 tile.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Standardize<Width, const EPS: usize>(PhantomData<fn() -> Width>);

impl<Width, const EPS: usize> Standardize<Width, EPS> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'x, 'g, 's, Width: AxisName, Part: Count + 'static, X: M, C: M, S, R: M, const EPS: usize>
    Module<(
        &'x DmTensor<bf16, X, C, S, Pair<R, Modulo<Symbol<Width>, Part>>>,
        &'g VrfTensor<f32, X, C, S, Modulo<Symbol<Width>, Part>>,
        &'s VrfTensor<f32, X, C, S, Modulo<Symbol<Width>, Part>>,
    )> for Standardize<Width, EPS>
where
    S: SliceReduce<Width, Part>,
{
    type Output = DmTensor<bf16, X, C, S, Pair<R, Modulo<Symbol<Width>, Part>>>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, gain, shift): (
            &'x DmTensor<bf16, X, C, S, Pair<R, Modulo<Symbol<Width>, Part>>>,
            &'g VrfTensor<f32, X, C, S, Modulo<Symbol<Width>, Part>>,
            &'s VrfTensor<f32, X, C, S, Modulo<Symbol<Width>, Part>>,
        ),
    ) -> Self::Output {
        const { S::NO_COPIES };
        type Order<W, R, P> = Packets<m![{ R }, W % ({ P }) / 8], m![W % 8]>;
        type Total<W, R, P> = Along<W, Order<W, R, P>, R, m![1 # 8], Everywhere>;
        type Register<X, C, S, R> = VrfTensor<f32, X, C, S, Statistic<R>>;
        let mean = Fold::<
            { Monoid::Sum },
            DmTensor<f32, X, C, S::Reduced, Statistic<R>>,
            Total<Width, R, Part>,
        >::on(
            Main,
            |x| x.narrow(),
            |sum| sum.div(const { Width::SIZE as f32 }).pad(),
        )
        .forward(&mut *device, rows.view());
        // SAFETY: every slice of a row's run holds a copy of the row's mean.
        let mean: DmTensor<f32, X, C, S, Statistic<R>> = unsafe { mean.reshape() };
        let mean = Contramap::<Register<X, C, S, R>, Ordered<Packets<R, m![1 # 8]>, Sub>>::new()
            .forward(&mut *device, mean.view());
        let variance = Fold::<
            { Monoid::Sum },
            DmTensor<f32, X, C, S::Reduced, Statistic<R>>,
            Total<Width, R, Part>,
        >::on(
            Main,
            |x| x.narrow().sub(&mean).square(),
            |sum| sum.div(const { Width::SIZE as f32 }).pad(),
        )
        .forward(&mut *device, rows.view());
        // SAFETY: every slice of a row's run holds a copy of the row's variance.
        let variance: DmTensor<f32, X, C, S, Statistic<R>> = unsafe { variance.reshape() };
        let inverse = Map::<Register<X, C, S, R>, Packets<R, m![1 # 8]>>::on(Sub, |x| {
            x.first()
                .add(const { f32::from_bits(EPS as u32) })
                .rsqrt()
                .pad()
        })
        .forward(&mut *device, variance.view());
        Map::<Self::Output, Order<Width, R, Part>>::on(Main, |x| {
            x.narrow()
                .sub(&mean)
                .mul(&inverse)
                .mul1(gain)
                .widen()
                .plus(shift)
        })
        .forward(device, rows.view())
    }
}
