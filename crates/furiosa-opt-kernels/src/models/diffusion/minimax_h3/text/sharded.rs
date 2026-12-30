//! A projection by the part of a weight that each chip holds.

use crate::Module;
use crate::functional::linear::panels::FeaturePanels;
use crate::functional::linear::rows::panels;
use crate::functional::linear::rows::panels::{PromptRows, linear, linear_blocked};
use crate::functional::linear::sharded::Sharded;
use crate::modules::linear::Affine;
use crate::tensor::live::Live;
use crate::tensor::memory::{Memory, Transfer};
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Blocked<L, Block> {
    pub operation: L,
    pub block: PhantomData<fn() -> Block>,
}

impl<I, O, WholeI, WholeO, H, R, T, C, X> Module<&Live<FeaturePanels<I, H, R, T, C>, R, T>>
    for Affine<Sharded<I, O, WholeI, WholeO, C, X>, ()>
where
    I: AxisName,
    O: AxisName,
    WholeI: AxisName,
    WholeO: AxisName,
    H: AxisName,
    R: AxisName,
    T: AxisName,
    C: M + 'static,
    X: Memory,
    X::Tensor<bf16, C, m![O, I]>: Borrow<HbmTensor<bf16, C, m![O, I]>>,
{
    type Output = Live<PromptRows<R, O, C>, R, T>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Live<FeaturePanels<I, H, R, T, C>, R, T>,
    ) -> Self::Output {
        input.with(linear(
            device,
            self.weight.tensor(),
            input.value(),
            &input.with(()),
        ))
    }
}

impl<I, O, WholeI, WholeO, Heads, Head, R, T, C, X>
    Module<&Live<HbmTensor<bf16, C, m![R, Heads, Head]>, R, T>>
    for Affine<Sharded<I, O, WholeI, WholeO, C, X>, ()>
where
    I: AxisName,
    O: AxisName,
    WholeI: AxisName,
    WholeO: AxisName,
    Heads: AxisName,
    Head: AxisName,
    R: AxisName,
    T: AxisName,
    C: M + 'static,
    X: Memory,
    X::Tensor<bf16, C, m![O, I]>: Borrow<HbmTensor<bf16, C, m![O, I]>>,
{
    type Output = Live<PromptRows<R, O, C>, R, T>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Live<HbmTensor<bf16, C, m![R, Heads, Head]>, R, T>,
    ) -> Self::Output {
        panels::linear_heads(device, input, self.weight.tensor())
    }
}

impl<I, O, WholeI, WholeO, H, OutBlock, R, T, C, X>
    Module<&Live<FeaturePanels<I, H, R, T, C>, R, T>>
    for Blocked<Affine<Sharded<I, O, WholeI, WholeO, C, X>, ()>, OutBlock>
where
    I: AxisName,
    O: AxisName,
    WholeI: AxisName,
    WholeO: AxisName,
    H: AxisName,
    OutBlock: AxisName,
    R: AxisName,
    T: AxisName,
    C: M + 'static,
    X: Memory,
    X::Tensor<bf16, C, m![O, I]>: Borrow<HbmTensor<bf16, C, m![O, I]>>,
{
    type Output = Live<FeaturePanels<O, OutBlock, R, T, C>, R, T>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Live<FeaturePanels<I, H, R, T, C>, R, T>,
    ) -> Self::Output {
        input.with(linear_blocked(
            device,
            self.operation.weight.tensor(),
            input.value(),
            &input.with(()),
        ))
    }
}
