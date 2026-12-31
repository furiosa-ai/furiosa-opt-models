//! BigVGAN waveform decoders: residual snake units, upsampling stages and their chain to samples.

use crate::Module;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::{Device, DeviceSend, Topology};

/// Input normalization and convolution, the `Stages` of upsampling, then the waveform head.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct BigVGAN<Normalization, Convolution, Stages, Waveform> {
    #[transfer(flatten)]
    pub normalization: Normalization,
    #[transfer(flatten)]
    pub convolution: Convolution,
    pub stages: Stages,
    pub waveform: Waveform,
}

impl<I, N, C, S, O, Normalization, Convolution, Stages, Waveform> Module<I>
    for BigVGAN<Normalization, Convolution, Stages, Waveform>
where
    Normalization: Module<I, Output = N>,
    Convolution: for<'n> Module<&'n N, Output = C>,
    Stages: for<'c> Module<&'c C, Output = S>,
    Waveform: for<'t> Module<&'t S, Output = O>,
{
    type Output = O;

    const TOPOLOGY: Topology = Normalization::TOPOLOGY;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.normalization.forward(&mut *device, input);
        let hidden = self.convolution.forward(&mut *device, &hidden);
        let hidden = self.stages.forward(&mut *device, &hidden);
        self.waveform.forward(device, &hidden)
    }
}

/// Upsampling feeds three residual stacks of different kernel widths, whose outputs are averaged.
#[derive(Clone, DeviceSend, Transfer)]
pub struct BigVganStage<Upsample, Narrow, Medium, Wide, Average> {
    pub upsample: Upsample,
    pub narrow: Narrow,
    pub medium: Medium,
    pub wide: Wide,
    pub average: Average,
}

impl<I, U, N, M, W, O, Upsample, Narrow, Medium, Wide, Average> Module<I>
    for BigVganStage<Upsample, Narrow, Medium, Wide, Average>
where
    Upsample: Module<I, Output = U>,
    Narrow: for<'u> Module<&'u U, Output = N>,
    Medium: for<'u> Module<&'u U, Output = M>,
    Wide: for<'u> Module<&'u U, Output = W>,
    Average: for<'a> Module<&'a (N, (M, W)), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let upsampled = self.upsample.forward(&mut *device, input);
        let narrow = self.narrow.forward(&mut *device, &upsampled);
        let medium = self.medium.forward(&mut *device, &upsampled);
        let wide = self.wide.forward(&mut *device, &upsampled);
        self.average.forward(device, &(narrow, (medium, wide)))
    }
}

/// Three residual units of one kernel width at rising dilation, each closed by an undilated
/// convolution: checkpoint `activations`, dilated `convs1` and undilated `convs2`, unit by unit.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct AmpBlock<Activation, First, Second, Third, Undilated, Add> {
    pub first: AmpUnit<Activation, First, Undilated, Add>,
    pub second: AmpUnit<Activation, Second, Undilated, Add>,
    pub third: AmpUnit<Activation, Third, Undilated, Add>,
}

impl<I, Y, Z, O, Activation, First, Second, Third, Undilated, Add> Module<I>
    for AmpBlock<Activation, First, Second, Third, Undilated, Add>
where
    AmpUnit<Activation, First, Undilated, Add>: Module<I, Output = Y>,
    AmpUnit<Activation, Second, Undilated, Add>: for<'y> Module<&'y Y, Output = Z>,
    AmpUnit<Activation, Third, Undilated, Add>: for<'z> Module<&'z Z, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.first.forward(&mut *device, input);
        let hidden = self.second.forward(&mut *device, &hidden);
        self.third.forward(device, &hidden)
    }
}

/// An activation and dilated convolution, then the next activation and an undilated convolution,
/// added to the input.
#[derive(Clone, DeviceSend, Transfer)]
pub struct AmpUnit<Activation, Dilated, Undilated, Add> {
    pub activation: Activation,
    pub dilated: Dilated,
    pub next: Activation,
    pub undilated: Undilated,
    pub add: Add,
}

impl<X, A1, D, A2, U, O, Activation, Dilated, Undilated, Add> Module<X>
    for AmpUnit<Activation, Dilated, Undilated, Add>
where
    Activation: for<'x> Module<&'x X, Output = A1> + for<'d> Module<&'d D, Output = A2>,
    Dilated: for<'a> Module<&'a A1, Output = D>,
    Undilated: for<'a> Module<&'a A2, Output = U>,
    Add: for<'x, 'u> Module<(&'x X, &'u U), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: X) -> O {
        let activated = self.activation.forward(&mut *device, &input);
        let hidden = self.dilated.forward(&mut *device, &activated);
        let activated = self.next.forward(&mut *device, &hidden);
        let branch = self.undilated.forward(&mut *device, &activated);
        self.add.forward(device, (&input, &branch))
    }
}
