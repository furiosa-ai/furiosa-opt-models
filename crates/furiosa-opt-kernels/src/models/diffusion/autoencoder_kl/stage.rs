//! The stages of a resolution: residual branches, attention over the flattened extent, and the
//! change of resolution after them.

use crate::Module;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

/// A residual block's branch: first layer, norm, activation, then second layer.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(flatten)]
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

/// A resolution stage may change both the tensor type and its spatial or temporal extent.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(flatten)]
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
#[derive(Clone, DeviceSend, Transfer)]
pub struct Stack<First, Layer, const REPEATS: usize> {
    #[transfer(flatten)]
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

/// Projects the input into the body's layout, runs the body and restores the input's shape.
#[derive(DeviceSend)]
pub struct Reshaped<Project, Body, Restore> {
    pub project: Project,
    pub body: Body,
    pub restore: Restore,
}

impl<X, Y, Z, S, O, Project, Body, Restore> Module<&X> for Reshaped<Project, Body, Restore>
where
    Project: for<'x> Module<&'x X, Output = (Y, S)>,
    Body: Module<Y, Output = Z>,
    Restore: for<'z> Module<(&'z Z, S), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &X) -> O {
        let (hidden, shape) = self.project.forward(&mut *device, input);
        let hidden = self.body.forward(&mut *device, hidden);
        self.restore.forward(device, (&hidden, shape))
    }
}

/// The body takes the projected rows; the state is its slot.
impl<X, Y, Z, S, O, BodyState, Project, Body, Restore, Env> Module<(&X, Env, BodyState)>
    for Reshaped<Project, Body, Restore>
where
    Project: for<'x> Module<&'x X, Output = (Y, S)>,
    Body: Module<(Y, Env, BodyState), Output = Z>,
    Restore: for<'z> Module<(&'z Z, S), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, env, state): (&X, Env, BodyState)) -> O {
        let (hidden, shape) = self.project.forward(&mut *device, input);
        let hidden = self.body.forward(&mut *device, (hidden, env, state));
        self.restore.forward(device, (&hidden, shape))
    }
}
