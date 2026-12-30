//! NeoX rotation of a contiguous head prefix, preserving the remaining dimensions.

use crate::Module;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

type Rows<Width, Count> = HbmTensor<bf16, m![1], m![Count, Width]>;

/// Rotate pairs `j` and `j + Rotated/2` in each head prefix, preserving the suffix.
/// Each pair's angle is `position * theta^(-2j/Rotated)`.
#[derive(DeviceSend)]
pub struct Rotary<Head, Rotated> {
    /// Base of the rotary frequency progression.
    pub theta: HbmTensor<f32, m![1], m![1]>,
    /// Full head width and the even-width prefix to rotate.
    pub dimensions: PhantomData<(Head, Rotated)>,
}

impl<Head: AxisName, Rotated: AxisName, Width: AxisName, KvWidth: AxisName, Count: AxisName>
    Module<(
        (Rows<Width, Count>, Rows<KvWidth, Count>),
        &HbmTensor<i32, m![1], m![Count]>,
    )> for Rotary<Head, Rotated>
{
    type Output = (Rows<Width, Count>, Rows<KvWidth, Count>);

    fn forward(
        &self,
        _: &mut Device,
        _: (
            (Rows<Width, Count>, Rows<KvWidth, Count>),
            &HbmTensor<i32, m![1], m![Count]>,
        ),
    ) -> Self::Output {
        const {
            assert!(Head::SIZE > 0 && Rotated::SIZE > 0);
            assert!(Rotated::SIZE <= Head::SIZE && Rotated::SIZE % 2 == 0);
            assert!(Width::SIZE % Head::SIZE == 0 && KvWidth::SIZE % Head::SIZE == 0);
        }
        todo!(
            "NPU per-row NeoX RoPE: pair j with j+Rotated/2 within each head prefix, angle=position*theta^(-2j/Rotated), preserve head suffix"
        )
    }
}
