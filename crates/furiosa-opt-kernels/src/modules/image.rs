//! Images as rows of patches, and back.

use crate::Module;
use crate::functional::convolution::image;
use crate::functional::convolution::image::{ChannelFirst, ChannelLast, Grid, Image};
use crate::tensor::memory::Rows;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Rearrange CHW images into nonoverlapping row-major patches whose payload is packed in `Order`.
#[derive(DeviceSend)]
pub struct Pack<Width, PatchHeight, PatchWidth, Order = ChannelLast>(
    pub PhantomData<(Width, PatchHeight, PatchWidth, Order)>,
);

impl<Width, PatchHeight, PatchWidth, Order> Clone for Pack<Width, PatchHeight, PatchWidth, Order> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Width, PatchHeight, PatchWidth, Order> Copy for Pack<Width, PatchHeight, PatchWidth, Order> {}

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

/// Two-dimensional sine/cosine patch positions, with half the features per coordinate.
#[derive(DeviceSend)]
pub struct SinCos<Width, PatchHeight, PatchWidth>(
    pub PhantomData<(Width, PatchHeight, PatchWidth)>,
);

impl<Width, PatchHeight, PatchWidth> Default for SinCos<Width, PatchHeight, PatchWidth> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<
    C: AxisName,
    H: AxisName,
    W: AxisName,
    Width: AxisName,
    PatchHeight: AxisName,
    PatchWidth: AxisName,
> Module<&Image<C, H, W>> for Pack<Width, PatchHeight, PatchWidth, ChannelLast>
{
    type Output = Rows<f32, Grid<H, W, PatchHeight, PatchWidth>, Width>;

    fn forward(&self, _: &mut Device, _: &Image<C, H, W>) -> Self::Output {
        const { assert!(Width::SIZE == C::SIZE * PatchHeight::SIZE * PatchWidth::SIZE) };
        todo!("NPU CHW to row-major patches; payload is patch-height, patch-width, channel")
    }
}

impl<
    C: AxisName,
    H: AxisName,
    W: AxisName,
    Width: AxisName,
    PatchHeight: AxisName,
    PatchWidth: AxisName,
> Module<&Image<C, H, W>> for Pack<Width, PatchHeight, PatchWidth, ChannelFirst>
{
    type Output = Rows<f32, Grid<H, W, PatchHeight, PatchWidth>, Width>;

    fn forward(&self, device: &mut Device, image: &Image<C, H, W>) -> Self::Output {
        image::patchify_channels::<C, H, W, Width, PatchHeight, PatchWidth>(device, image)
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
        image::unpatchify_channels::<Channels, Height, Width, PatchHeight, PatchWidth, Packed>(
            device, rows,
        )
    }
}

/// Zero-pad each tile's rows to Output, preserving the input rows.
#[derive(DeviceSend)]
pub struct Pad<Output>(pub PhantomData<Output>);

/// Remove padded rows; columns are final features then feature-major, layer-minor captures.
#[derive(DeviceSend)]
pub struct Merge<Tiles, Live, Padded>(pub PhantomData<(Tiles, Live, Padded)>);

/// Attention bias is zero for visible pairs and BF16 minimum when both endpoints are masked.
/// Padded rows and rows of invalid tiles are masked.
#[derive(DeviceSend)]
pub struct Mask<Tiles, Live, Padded>(pub PhantomData<(Tiles, Live, Padded)>);
