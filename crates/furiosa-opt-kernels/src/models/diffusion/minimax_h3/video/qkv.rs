//! Per-head `[query, key, value]` projection composition.

use super::{AttentionWidth, Chips, Hidden, Major, Normalized};
use crate::Module;
use crate::modules::attention;
use crate::modules::linear::Linear;
use crate::tensor::memory::{Dram, Memory, Transfer};
use core::borrow::Borrow;
use core::fmt;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Three projections replicated on `C`, each retained in the memory selected by `X`.
pub type Projection<C = Chips, X = Dram> = Fused<
    C,
    <X as Memory>::Tensor<bf16, C, WeightLayout>,
    <X as Memory>::Tensor<f32, C, BiasLayout>,
>;

/// Biased projections whose output rows come out head-major, each head's features in order.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Fused<C: M, T, B> {
    pub projection: attention::Projection<Linear<T, B>>,
    pub shape: PhantomData<fn() -> C>,
}

impl<C: M, T, B> fmt::Debug for Fused<C, T, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fused").finish_non_exhaustive()
    }
}

impl<C: M, T, B> Module<&Normalized<C>> for Fused<C, T, B>
where
    T: Borrow<HbmTensor<bf16, C, WeightLayout>>,
    B: Borrow<HbmTensor<f32, C, BiasLayout>>,
{
    type Output = (Major<C>, Major<C>, Major<C>);

    fn forward(&self, device: &mut Device, input: &Normalized<C>) -> Self::Output {
        let project = |device: &mut Device, part: &Linear<T, B>| -> Major<C> {
            let mut heads = HbmTensor::new();
            part.forward(device, (input, &mut heads));
            heads
        };
        let attention::Projection {
            q_proj,
            k_proj,
            v_proj,
        } = &self.projection;
        let query = project(&mut *device, q_proj);
        let key = project(&mut *device, k_proj);
        (query, key, project(device, v_proj))
    }
}

pub type WeightLayout = m![AttentionWidth, Hidden];
pub type BiasLayout = m![AttentionWidth];
