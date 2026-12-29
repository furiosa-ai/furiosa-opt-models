//! Per-head `[query, key, value]` projection composition.

use core::borrow::Borrow;
use core::fmt;

use super::{AttentionWidth, Chips, HeadWidth, Hidden, Major, Normalized};
use crate::Module;
use crate::modules::attention;
use crate::ops::functional::linear::PerHead;
use crate::tensor::memory::{Hbm, Memory};
use furiosa_opt_std::prelude::*;

/// Three projections replicated on `C`, each retained in the memory selected by `Space`.
pub type Projection<C = Chips, Space = Hbm> = Fused<
    C,
    <Space as Memory>::Tensor<bf16, C, WeightLayout>,
    <Space as Memory>::Tensor<f32, C, BiasLayout>,
>;

/// Conversion owns no alternate numerical path: the children are public `PerHead` leaves.
#[derive(DeviceSend)]
pub struct Fused<C: M, T, B> {
    pub projection: attention::Projection<Part<C, T, B>>,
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
        self.projection.forward(device, input)
    }
}

type Part<C, T, B> = PerHead<Hidden, AttentionWidth, HeadWidth, C, T, B>;

pub type WeightLayout = m![AttentionWidth, Hidden];
pub type BiasLayout = m![AttentionWidth];
