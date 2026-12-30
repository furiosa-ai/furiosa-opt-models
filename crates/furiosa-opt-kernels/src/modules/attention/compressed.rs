//! The leaves of latent attention: its up-projections, its cache write and its attention.

use crate::Module;
use crate::functional::attention::latent::{
    Bias, History, LatentKeyValue, ProjectionWidth, Query, Rows, Slot, Table,
};
use crate::primitives::hardware::layout::Single;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Multiply each query's nonrotary channels by the corresponding key up-projection.
#[derive(DeviceSend)]
pub struct Key<H: AxisName, N: AxisName, V: AxisName, L: AxisName> {
    pub weight: HbmTensor<bf16, m![1], m![{ Symbol<ProjectionWidth<H, N, V>> }, L]>,
}

impl<H: AxisName, N: AxisName, V: AxisName, L: AxisName> Module<&Rows<H, N>> for Key<H, N, V, L> {
    type Output = Rows<H, L>;

    fn forward(&self, _: &mut Device, _: &Rows<H, N>) -> Self::Output {
        todo!("NPU output[h,l] = sum_n input[h,n] * weight[h*(N+V)+n,l], BF16 output")
    }
}

/// Use the value part of the same packed key/value up-projection after latent attention.
#[derive(DeviceSend)]
pub struct Value<H: AxisName, N: AxisName, V: AxisName, L: AxisName> {
    pub weight: HbmTensor<bf16, m![1], m![{ Symbol<ProjectionWidth<H, N, V>> }, L]>,
}

impl<H: AxisName, N: AxisName, V: AxisName, L: AxisName> Module<&Rows<H, L>> for Value<H, N, V, L> {
    type Output = Rows<H, V>;

    fn forward(&self, _: &mut Device, _: &Rows<H, L>) -> Self::Output {
        todo!("NPU output[h,v] = sum_l input[h,l] * weight[h*(N+V)+N+v,l], BF16 output")
    }
}

/// Store one latent vector followed by its rotary key, leaving other token slots unchanged.
#[derive(Clone, Copy, DeviceSend)]
pub struct Scatter;

impl<L: AxisName, R: AxisName>
    Module<(
        &mut LatentKeyValue<L, R>,
        &Slot,
        (&Rows<Single, L>, &Rows<Single, R>),
    )> for Scatter
{
    type Output = ();

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &mut LatentKeyValue<L, R>,
            &Slot,
            (&Rows<Single, L>, &Rows<Single, R>),
        ),
    ) {
        todo!(
            "NPU write latent followed by rotary key into slot/Block, slot%Block; other rows unchanged"
        )
    }
}

/// Softmax of `scale * (q_latent · latent + q_rotary · rotary) + bias` reduces latent values.
/// Only tokens below the history length participate; all-masked queries produce zero.
#[derive(DeviceSend)]
pub struct Attention<H, L, R, T> {
    /// Multiplier applied to both query/key dot products before additive bias.
    pub scale: HbmTensor<f32, m![1], m![1]>,
    /// Query heads, latent width, rotary width and maximum history length.
    pub shape: PhantomData<(H, L, R, T)>,
}

impl<H: AxisName, L: AxisName, R: AxisName, T: AxisName>
    Module<(
        &Query<H, L, R>,
        &LatentKeyValue<L, R>,
        &History<Table<T>, ()>,
    )> for Attention<H, L, R, T>
{
    type Output = Rows<H, L>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &Query<H, L, R>,
            &LatentKeyValue<L, R>,
            &History<Table<T>, ()>,
        ),
    ) -> Self::Output {
        todo!(
            "NPU latent attention: score = scale*(q_latent dot latent + q_rotary dot rotary). \
             No additive bias, softmax over logical rows below length, then reduce latent values. \
             All-masked rows produce zero; validate length <= T and block/slot bounds."
        )
    }
}

impl<H: AxisName, L: AxisName, R: AxisName, T: AxisName>
    Module<(
        &Query<H, L, R>,
        &LatentKeyValue<L, R>,
        &History<Table<T>, &Bias>,
    )> for Attention<H, L, R, T>
{
    type Output = Rows<H, L>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &Query<H, L, R>,
            &LatentKeyValue<L, R>,
            &History<Table<T>, &Bias>,
        ),
    ) -> Self::Output {
        todo!(
            "NPU latent attention: score = scale*(q_latent dot latent + q_rotary dot rotary). \
             Add the supplied per-token bias, softmax over logical rows below length, then reduce latent values. \
             All-masked rows produce zero; validate length <= T and block/slot bounds."
        )
    }
}
