//! Convolutional residual and attention blocks, conditioned resolution stages and the anti-aliased
//! activation.

use super::residual::Residual;
use crate::Module;
use crate::ops::functional::convolution::activation::Snake;
use crate::ops::functional::convolution::frames::{self, Blocked, Doubled, Frames, Window};
use crate::ops::functional::convolution::transpose::{ConvolutionTranspose, UpBand};
use crate::ops::functional::convolution::{Convolution, DownBand};
use crate::tensor::parallel::Chip;
pub use attention::Projection;
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

mod attention;

/// Normalizes and activates hidden features before a convolution.
#[derive(Clone, DeviceSend)]
pub struct Normalized<Norm, Activation, Convolution> {
    pub norm: Norm,
    pub activation: Activation,
    pub convolution: Convolution,
}

impl<I, Y, Z, O, Norm, Activation, Convolution> Module<I>
    for Normalized<Norm, Activation, Convolution>
where
    Norm: Module<I, Output = Y>,
    Activation: for<'y> Module<&'y Y, Output = Z>,
    Convolution: for<'z> Module<&'z Z, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.norm.forward(&mut *device, input);
        let hidden = self.activation.forward(&mut *device, &hidden);
        self.convolution.forward(device, &hidden)
    }
}

/// A residual block's branch: first layer, norm, activation, then second layer.
#[derive(Clone, DeviceSend)]
pub struct Branch<First, Norm, Activation, Second> {
    pub first: First,
    pub norm: Norm,
    pub activation: Activation,
    pub second: Second,
}

impl<I, Y, Z, W, O, First, Norm, Activation, Second> Module<I>
    for Branch<First, Norm, Activation, Second>
where
    First: Module<I, Output = Y>,
    Norm: for<'y> Module<&'y Y, Output = Z>,
    Activation: for<'z> Module<&'z Z, Output = W>,
    Second: for<'w> Module<&'w W, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.first.forward(&mut *device, input);
        let hidden = self.norm.forward(&mut *device, &hidden);
        let hidden = self.activation.forward(&mut *device, &hidden);
        self.second.forward(device, &hidden)
    }
}

/// Attends to projected spatial features, restores their original shape and adds a residual.
pub type Attention<Norm, Project, Body, Restore, Add> =
    Residual<Norm, Projection<Project, Body, Restore>, Add>;

/// A resolution stage may change both the tensor type and its spatial or temporal extent.
#[derive(Clone, DeviceSend)]
pub struct Stage<Layers, Resample> {
    pub layers: Layers,
    pub resample: Resample,
}

impl<Args, Y, O, Layers, Resample> Module<Args> for Stage<Layers, Resample>
where
    Layers: Module<Args, Output = Y>,
    Resample: for<'y> Module<&'y Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, args: Args) -> O {
        let hidden = self.layers.forward(&mut *device, args);
        self.resample.forward(device, &hidden)
    }
}

/// Applies a channel-changing first layer, then `REPEATS` layers at the new width.
#[derive(Clone, DeviceSend)]
pub struct Stack<First, Layer, const REPEATS: usize> {
    pub first: First,
    pub layers: [Layer; REPEATS],
}

impl<X, Y, First, Layer, const REPEATS: usize> Module<&X> for Stack<First, Layer, REPEATS>
where
    First: for<'x> Module<&'x X, Output = Y>,
    Layer: for<'y> Module<&'y Y, Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, input: &X) -> Y {
        let mut hidden = self.first.forward(&mut *device, input);
        #[unroll]
        for index in 0..REPEATS {
            hidden = self.layers[index].forward(&mut *device, &hidden);
        }
        hidden
    }
}

impl<'s, X, Y, FirstState, LayerState, First, Layer, const REPEATS: usize, Env: Copy>
    Module<(X, Env, &'s mut (FirstState, [LayerState; REPEATS]))> for Stack<First, Layer, REPEATS>
where
    First: Module<(X, Env, &'s mut FirstState), Output = Y>,
    Layer: Module<(Y, Env, &'s mut LayerState), Output = Y>,
{
    type Output = Y;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, (first, layers)): (X, Env, &'s mut (FirstState, [LayerState; REPEATS])),
    ) -> Y {
        let hidden = self.first.forward(&mut *device, (input, env, first));
        self.layers.forward(device, (hidden, env, layers))
    }
}

/// `down(snake(up(x)))` by two from checkpoint `upsample.filter`, `downsample.lowpass.filter` and
/// `act`: `input` repeats its edge samples over its padding rows, the result's are zero.
#[derive(DeviceSend)]
pub struct AntiAliased<
    C: AxisName,
    X: M = Chip,
    U = UpBand<X>,
    D = DownBand<X>,
    I = HbmTensor<i32, X, m![C]>,
    F = HbmTensor<f32, X, m![C]>,
> {
    pub up: ConvolutionTranspose<U, (), 2>,
    pub snake: Snake<C, X, I, F>,
    pub down: Convolution<D, (), 2>,
}

impl<'x, D: MaterializableScalar + FetchCast<bf16>, C: AxisName, S: Doubled, X: M, U, B, I, F>
    Module<&'x Frames<D, C, S, X>> for AntiAliased<C, X, U, B, I, F>
where
    U: Borrow<UpBand<X>>,
    B: Borrow<DownBand<X>>,
    I: Borrow<HbmTensor<i32, X, m![C]>>,
    F: Borrow<HbmTensor<f32, X, m![C]>>,
{
    type Output = Frames<bf16, C, S, X>;

    fn forward(&self, device: &mut Device, input: &'x Frames<D, C, S, X>) -> Self::Output {
        const {
            assert!(
                S::Twice::SIZE == 2 * S::SIZE
                    && S::Twice::BLOCK == 2 * S::BLOCK
                    && S::Twice::SAMPLES == 2 * S::SAMPLES
            )
        };
        let fixed = self.up.forward(&mut *device, input);
        let activated = self.snake.forward(&mut *device, &fixed);
        // SAFETY: two phases of a block's rows are the doubled span's rows of that block.
        let activated: Blocked<bf16, C, S::Twice, X> = unsafe { activated.reshape() };
        let mut upsampled = Frames::<bf16, C, S::Twice, X>::new();
        frames::FrameAxis::<S::Twice>::new().forward(&mut *device, (&activated, &mut upsampled));
        frames::Edge.forward(&mut *device, (&mut upsampled, 2 * S::SAMPLES));
        let filtered = self
            .down
            .forward(&mut *device, (&upsampled, PhantomData::<S>));
        let mut output = Frames::<bf16, C, S, X>::new();
        frames::FrameAxis::<S>::new().forward(&mut *device, (&filtered, &mut output));
        frames::Zero.forward(&mut *device, (&mut output, S::SAMPLES));
        output
    }
}

/// Residual branches receive a reference to their input, which may already borrow its frame.
impl<'x, 'a, D: MaterializableScalar + FetchCast<bf16>, C: AxisName, S: Doubled, X: M, U, B, I, F>
    Module<&'x &'a Frames<D, C, S, X>> for AntiAliased<C, X, U, B, I, F>
where
    U: Borrow<UpBand<X>>,
    B: Borrow<DownBand<X>>,
    I: Borrow<HbmTensor<i32, X, m![C]>>,
    F: Borrow<HbmTensor<f32, X, m![C]>>,
{
    type Output = Frames<bf16, C, S, X>;

    fn forward(&self, device: &mut Device, input: &'x &'a Frames<D, C, S, X>) -> Self::Output {
        self.forward(device, *input)
    }
}
