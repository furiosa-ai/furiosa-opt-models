//! Images as rows of patches, and back.

use crate::Module;
use crate::functional::convolution::image::{ChannelFirst, ChannelLast, Grid, Image};
use crate::functional::shape::reshape;
use crate::tensor::memory::Rows;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Restore CHW images from row-major patches whose payload is packed in `Order`.
#[derive(DeviceSend)]
pub struct Unpatch<Channels, Height, Width, PatchHeight, PatchWidth, Order = ChannelLast>(
    pub PhantomData<(Channels, Height, Width, PatchHeight, PatchWidth, Order)>,
);

impl<Channels, Height, Width, PatchHeight, PatchWidth, Order> Clone
    for Unpatch<Channels, Height, Width, PatchHeight, PatchWidth, Order>
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<Channels, Height, Width, PatchHeight, PatchWidth, Order> Copy
    for Unpatch<Channels, Height, Width, PatchHeight, PatchWidth, Order>
{
}

impl<Channels, Height, Width, PatchHeight, PatchWidth, Order> Default
    for Unpatch<Channels, Height, Width, PatchHeight, PatchWidth, Order>
{
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<
    Channels: AxisName,
    Height: AxisName,
    Width: AxisName,
    PatchHeight: AxisName,
    PatchWidth: AxisName,
    Packed: AxisName,
> Module<&Rows<f32, Grid<Height, Width, PatchHeight, PatchWidth>, Packed>>
    for Unpatch<Channels, Height, Width, PatchHeight, PatchWidth, ChannelLast>
{
    type Output = Image<Channels, Height, Width>;

    fn forward(
        &self,
        _: &mut Device,
        _: &Rows<f32, Grid<Height, Width, PatchHeight, PatchWidth>, Packed>,
    ) -> Self::Output {
        const { assert!(Packed::SIZE == Channels::SIZE * PatchHeight::SIZE * PatchWidth::SIZE) };
        todo!("NPU row-major patches to CHW; payload is patch-height, patch-width, channel")
    }
}

impl<
    Channels: AxisName,
    Height: AxisName,
    Width: AxisName,
    PatchHeight: AxisName,
    PatchWidth: AxisName,
    Packed: AxisName,
> Module<&Rows<f32, Grid<Height, Width, PatchHeight, PatchWidth>, Packed>>
    for Unpatch<Channels, Height, Width, PatchHeight, PatchWidth, ChannelFirst>
{
    type Output = Image<Channels, Height, Width>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &Rows<f32, Grid<Height, Width, PatchHeight, PatchWidth>, Packed>,
    ) -> Self::Output {
        reshape(device, (rows, ChannelFirst))
    }
}
