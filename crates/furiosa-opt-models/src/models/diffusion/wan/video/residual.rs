//! Residual blocks retain the two post-SiLU inputs to each causal convolution.

use super::convolution::{CausalHistory, Kernel, Projection, causal};
use super::geometry::{Apron, Geometry, Neighborhood};
use super::normalization::Activated;
use super::{C192, C384, Channels, Frame};
use crate::load::Load;
use crate::ops::pointwise::add::Add;
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;

#[derive(DeviceSend, Load)]
pub(super) struct Residual<I: Channels, O: Channels, S> {
    norm1: Activated<I>,
    conv1: Kernel<I, O, 32>,
    norm2: Activated<O>,
    conv2: Kernel<O, O, 32>,
    #[load(rename = "conv_shortcut")]
    shortcut: S,
}

pub(super) type Same<C> = Residual<C, C, ()>;
pub(super) type Bridge = Residual<C192, C384, Projection<C192, C384>>;

pub(super) trait Shortcut<I: Channels, O: Channels> {
    fn add<R: Geometry>(
        &self,
        device: &mut Device,
        skip: &Frame<R, I>,
        hidden: &Frame<R, O>,
    ) -> Frame<R, O>;
}

impl<C: Channels> Shortcut<C, C> for () {
    fn add<R: Geometry>(
        &self,
        device: &mut Device,
        skip: &Frame<R, C>,
        hidden: &Frame<R, C>,
    ) -> Frame<R, C> {
        Op::forward(&Add, device, (hidden, skip))
    }
}

impl<I: Channels, O: Channels> Shortcut<I, O> for Projection<I, O> {
    fn add<R: Geometry>(
        &self,
        device: &mut Device,
        skip: &Frame<R, I>,
        hidden: &Frame<R, O>,
    ) -> Frame<R, O> {
        let skip = Op::forward(self, device, skip);
        Op::forward(&Add, device, (hidden, &skip))
    }
}

/// Histories of the two causal convolutions in one residual block.
#[derive(DeviceSend)]
pub struct Cache<R: Geometry, I: Channels, O: Channels> {
    first: CausalHistory<R, I>,
    second: CausalHistory<R, O>,
}

impl<R: Geometry, I: Channels, O: Channels> Cache<R, I, O> {
    pub(super) fn alloc(device: &Device) -> Result<Self, furiosa_opt_std::Error> {
        Ok(Self {
            first: CausalHistory::alloc(device)?,
            second: CausalHistory::alloc(device)?,
        })
    }

    pub(super) fn clear(&mut self, device: &mut Device) {
        self.first.clear(device);
        self.second.clear(device);
    }
}

/// Two disjoint destinations, reused by all residual blocks at this stage. Both
/// pre-convolution inputs must survive the launch for the subsequent chunk.
#[derive(DeviceSend)]
pub struct Work<R: Geometry, I: Channels, O: Channels> {
    first: Apron<R, I>,
    second: Apron<R, O>,
}

impl<R: Geometry, I: Channels, O: Channels> Work<R, I, O> {
    pub(super) fn alloc(device: &Device) -> Result<Self, furiosa_opt_std::Error> {
        Ok(Self {
            first: Apron::alloc(device)?,
            second: Apron::alloc(device)?,
        })
    }

    /// Retain both captured inputs after the residual launch completes successfully.
    pub fn advance(&mut self, cache: &mut Cache<R, I, O>) {
        cache.first.advance(&mut self.first);
        cache.second.advance(&mut self.second);
    }

    /// Borrow the idle first apron for spatial upsampling or the output head.
    pub fn first_mut(&mut self) -> &mut Apron<R, I> {
        &mut self.first
    }
}

impl<I: Channels, O: Channels, S: Shortcut<I, O>> Residual<I, O, S> {
    pub(super) fn run<R: Geometry>(
        &self,
        device: &mut Device,
        input: &Frame<R, I>,
        cache: &Cache<R, I, O>,
        work: &mut Work<R, I, O>,
        locations: (&Neighborhood<R, R, I>, &Neighborhood<R, R, O>),
    ) -> Frame<R, O> {
        let activation = self
            .norm1
            .forward(device, (), &mut Default::default(), input);
        let hidden = causal(
            device,
            &self.conv1,
            locations.0,
            &cache.first,
            &mut work.first,
            &activation,
        );
        let activation = self
            .norm2
            .forward(device, (), &mut Default::default(), &hidden);
        let hidden = causal(
            device,
            &self.conv2,
            locations.1,
            &cache.second,
            &mut work.second,
            &activation,
        );
        self.shortcut.add(device, input, &hidden)
    }
}
