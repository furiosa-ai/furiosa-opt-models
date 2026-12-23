//! Convolutional residual and attention blocks, conditioned resolution stages and the anti-aliased
//! activation.

use super::residual::Residual;
use crate::Module;
use crate::ops::convolution::activation::Snake;
use crate::ops::convolution::frames::{self, Blocked, Doubled, Frames, Phase, Window};
use crate::ops::convolution::transpose::{ConvolutionTranspose, Half, Quad, UpBand};
use crate::ops::convolution::{Convolution, DownBand, Lag, Lane, Reach, Split, Term};
use crate::tensor::parallel::Chip;
pub use attention::Projection;
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;
pub use skip::{Down, Up};

mod attention;

mod skip;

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

/// Injects projected time features between two blocks and adds a projected shortcut.
#[derive(DeviceSend)]
pub struct Conditioned<First, Time, Merge, Second, Shortcut, Add> {
    pub first: First,
    pub time: Time,
    pub merge: Merge,
    pub second: Second,
    pub shortcut: Shortcut,
    pub add: Add,
}

impl<'e, X, E, Y, T, Z, W, O, First, Time, Merge, Second, Shortcut, Add> Module<(&X, &'e E)>
    for Conditioned<First, Time, Merge, Second, Shortcut, Add>
where
    First: for<'x> Module<&'x X, Output = Y>,
    Time: Module<&'e E, Output = T>,
    Merge: for<'a, 'b> Module<(&'a Y, &'b T), Output = Z>,
    Second: for<'x> Module<&'x Z, Output = W>,
    Shortcut: for<'x> Module<&'x X, Output = W>,
    Add: for<'a, 'b> Module<(&'a W, &'b W), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, condition): (&X, &'e E)) -> O {
        let hidden = self.first.forward(&mut *device, input);
        let time = self.time.forward(&mut *device, condition);
        let hidden = self.merge.forward(&mut *device, (&hidden, &time));
        let hidden = self.second.forward(&mut *device, &hidden);
        let shortcut = self.shortcut.forward(&mut *device, input);
        self.add.forward(device, (&shortcut, &hidden))
    }
}

/// The env holds the condition, which the time projection reads, beside the reader every block
/// reads.
impl<'x, 'e, X, E, O, First, Time, Merge, Second, Shortcut, Add, Env>
    Module<(&'x X, (&'e E, Env), &mut ())>
    for Conditioned<First, Time, Merge, Second, Shortcut, Add>
where
    Self: Module<(&'x X, &'e E), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (input, (condition, _), _): (&'x X, (&'e E, Env), &mut ()),
    ) -> O {
        self.forward(device, (input, condition))
    }
}

/// Runs down and middle stages, then consumes the down-stage skips during the up stage.
#[derive(DeviceSend)]
pub struct UNet<Down, Middle, Up> {
    pub down: Down,
    pub middle: Middle,
    pub up: Up,
}

/// The state holds the down stage's, the middle stage's and the up stage's slots.
impl<'s, 'x, X, Y, Z, O, S, DownState, MiddleState, UpState, Down, Middle, Up, Env: Copy>
    Module<(&'x X, Env, &'s mut (DownState, MiddleState, UpState))> for UNet<Down, Middle, Up>
where
    Down: Module<(&'x X, Env, &'s mut DownState), Output = (Y, S)>,
    Middle: for<'y> Module<(&'y Y, Env, &'s mut MiddleState), Output = Z>,
    Up: for<'y> Module<((Z, (&'y Y, S)), Env, &'s mut UpState), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, env, (down, middle, up)): (&'x X, Env, &'s mut (DownState, MiddleState, UpState)),
    ) -> Self::Output {
        let (hidden, skips) = self.down.forward(&mut *device, (hidden, env, down));
        let output = self.middle.forward(&mut *device, (&hidden, env, middle));
        self.up
            .forward(device, ((output, (&hidden, skips)), env, up))
    }
}

/// Downsamples, runs an inner stage and upsamples.
#[derive(Clone, DeviceSend)]
pub struct Scale<Downsample, Inner, Upsample> {
    pub downsample: Downsample,
    pub inner: Inner,
    pub upsample: Upsample,
}

impl<'s, I, Y, Z, O, InnerState, Downsample, Inner, Upsample, Env>
    Module<(I, Env, &'s mut InnerState)> for Scale<Downsample, Inner, Upsample>
where
    Downsample: Module<I, Output = Y>,
    Inner: for<'y> Module<(&'y Y, Env, &'s mut InnerState), Output = Z>,
    Upsample: for<'z> Module<&'z Z, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, env, inner): (I, Env, &'s mut InnerState)) -> O {
        let hidden = self.downsample.forward(&mut *device, input);
        let hidden = self.inner.forward(&mut *device, (&hidden, env, inner));
        self.upsample.forward(device, &hidden)
    }
}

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

/// Adds normalized convolution and feed-forward output to the original hidden input.
#[derive(Clone, DeviceSend)]
pub struct ConvNext<Convolution, Norm, FeedForward, Add> {
    pub convolution: Convolution,
    pub norm: Norm,
    pub feedforward: FeedForward,
    pub add: Add,
}

impl<X, Y, Z, W, O, Convolution, Norm, FeedForward, Add> Module<&X>
    for ConvNext<Convolution, Norm, FeedForward, Add>
where
    Convolution: for<'x> Module<&'x X, Output = Y>,
    Norm: for<'y> Module<&'y Y, Output = Z>,
    FeedForward: for<'z> Module<&'z Z, Output = W>,
    Add: for<'x, 'w> Module<(&'x X, &'w W), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &X) -> O {
        let hidden = self.convolution.forward(&mut *device, input);
        let hidden = self.norm.forward(&mut *device, &hidden);
        let hidden = self.feedforward.forward(&mut *device, &hidden);
        self.add.forward(device, (input, &hidden))
    }
}

impl<X, O, Convolution, Norm, FeedForward, Add, Env> Module<(X, Env, &mut ())>
    for ConvNext<Convolution, Norm, FeedForward, Add>
where
    Self: for<'x> Module<&'x X, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, _, _): (X, Env, &mut ())) -> O {
        self.forward(device, &input)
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

/// The two bands of the filters at the context's position, on every chip of `X`.
type Bands<X> = (
    HostTensor<bf16, m![{ X }, { m![Quad, Phase, Half, Split, Term, Lag] }]>,
    HostTensor<bf16, m![{ X }, { m![Lane, Split, Term, Reach] }]>,
);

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
