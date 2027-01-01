//! Rotations by a cosine and a sine computed for each position.

use crate::Module;
use crate::tensor::{layout, prelude::*};
use core::marker::PhantomData;

/// Cosine and sine for adjacent feature pairs, in token order.
type Phases<Rows, Head> = (
    HbmTensor<f32, m![1], m![Rows, Head / 2]>,
    HbmTensor<f32, m![1], m![Rows, Head / 2]>,
);

type Dense<Width, Rows> = HbmTensor<f32, m![1], m![Rows, Width]>;
type Qkv<Width, Rows> = (Dense<Width, Rows>, Dense<Width, Rows>, Dense<Width, Rows>);

#[derive(DeviceSend)]
pub struct Adjacent<Head>(pub PhantomData<Head>);

impl<Head> Default for Adjacent<Head> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// Inverse frequencies and amplitude are parameters; positions produce device cosine/sine.
#[derive(DeviceSend)]
pub struct Frequencies<Head: AxisName> {
    pub inverse: HbmTensor<f32, m![1], m![Head / 2]>,
    pub amplitude: HbmTensor<f32, m![1], m![1]>,
}

impl<Head: AxisName, W: AxisName, R: AxisName> Module<(Qkv<W, R>, &Phases<R, Head>)>
    for Adjacent<Head>
{
    type Output = Qkv<W, R>;

    fn forward(&self, _: &mut Device, _: (Qkv<W, R>, &Phases<R, Head>)) -> Self::Output {
        const { assert!(Head::SIZE > 0 && Head::SIZE % 2 == 0 && W::SIZE % Head::SIZE == 0) };
        todo!(
            "NPU adjacent-pair query/key rotation using caller-supplied cosine and sine per token"
        )
    }
}

impl<Head: AxisName, R: AxisName> Module<&HbmTensor<i32, m![1], m![R]>> for Frequencies<Head> {
    type Output = Phases<R, Head>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<i32, m![1], m![R]>) -> Self::Output {
        todo!("NPU amplitude * (cos, sin)(position * inverse frequency) for every position")
    }
}

impl<Head: AxisName, Q: AxisName, K: AxisName>
    Module<(
        &HbmTensor<bf16, m![1], m![Q, Head]>,
        &HbmTensor<bf16, m![1], m![K, Head]>,
        &Phases<layout::Single, Head>,
    )> for Adjacent<Head>
{
    type Output = (
        HbmTensor<bf16, m![1], m![Q, Head]>,
        HbmTensor<bf16, m![1], m![K, Head]>,
    );

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &HbmTensor<bf16, m![1], m![Q, Head]>,
            &HbmTensor<bf16, m![1], m![K, Head]>,
            &Phases<layout::Single, Head>,
        ),
    ) -> Self::Output {
        const { assert!(Head::SIZE > 0 && Head::SIZE.is_multiple_of(2)) };
        todo!("NPU adjacent-pair rotary transform, sharing one position across query and key heads")
    }
}
