//! Rows to codes under one scale a row.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Encode, Scale};
use crate::Module;
use crate::ops::functional::transfer::Transfer;
use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::tensor::quant::scaled::{ScaleFormat, Scaled};

/// Scales each row by its largest magnitude and encodes it: `Codes` and `Scales` of format `F`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Quantize<F: ScaleFormat, Codes, Scales, Exec = Direct<Main>>(
    PhantomData<fn() -> (F, Codes, Scales, Exec)>,
);

impl<F: ScaleFormat, Codes, Scales, Exec> Quantize<F, Codes, Scales, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, F, D, X, C, S, Lead, K, ScaleS, Exec> Module<&'a DmTensor<bf16, X, C, S, Pair<Lead, K>>>
    for Quantize<F, DmTensor<D, X, C, S, Pair<Lead, K>>, DmTensor<f32, X, C, ScaleS, Lead>, Exec>
where
    F: ScaleFormat,
    D: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    Lead: M,
    K: M,
    ScaleS: M,
    Scale<F, DmTensor<f32, X, C, ScaleS, Lead>, Exec>: Module<
            &'a DmTensor<bf16, X, C, S, Pair<Lead, K>>,
            Output = DmTensor<f32, X, C, ScaleS, Lead>,
        >,
    Transfer<VrfTensor<f32, X, C, S, Lead>, Direct<Sub>>: for<'b> Module<
            &'b DmTensor<f32, X, C, ScaleS, Lead>,
            Output = VrfTensor<f32, X, C, S, Lead>,
        >,
    Encode<F, DmTensor<D, X, C, S, Pair<Lead, K>>, Exec>: for<'b> Module<
            (
                &'a DmTensor<bf16, X, C, S, Pair<Lead, K>>,
                &'b VrfTensor<f32, X, C, S, Lead>,
            ),
            Output = DmTensor<D, X, C, S, Pair<Lead, K>>,
        >,
{
    type Output = Scaled<DmTensor<D, X, C, S, Pair<Lead, K>>, DmTensor<f32, X, C, ScaleS, Lead>, F>;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        rows: &'a DmTensor<bf16, X, C, S, Pair<Lead, K>>,
    ) -> Self::Output {
        let scales =
            Scale::<F, DmTensor<f32, X, C, ScaleS, Lead>, Exec>::new().forward(device, rows);
        let register =
            Transfer::<VrfTensor<f32, X, C, S, Lead>, Direct<Sub>>::new().forward(device, &scales);
        let codes = Encode::<F, DmTensor<D, X, C, S, Pair<Lead, K>>, Exec>::new()
            .forward(device, (rows, &register));
        Scaled::new(codes, scales)
    }
}
