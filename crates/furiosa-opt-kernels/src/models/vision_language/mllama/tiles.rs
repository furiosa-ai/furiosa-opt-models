//! An image cut into tiles: the positions, class rows, padding and mask of its patches' rows. Which
//! tiles hold an image is the caller's metadata.

use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

type Gate = HbmTensor<f32, m![1], m![1]>;

/// Flattened tile and row coordinates.
#[derive(Clone, Debug)]
pub struct PatchRows<T, R>(PhantomData<(T, R)>);

impl<T: AxisName, R: AxisName> AxisName for PatchRows<T, R> {
    const NAME: Ident = Ident::new("ImageRows");
    const SIZE: usize = T::SIZE * R::SIZE;
}

/// Final features followed by N captured layers, feature-major within the captures.
#[derive(Clone, Debug)]
pub struct Captured<W, const N: usize>(PhantomData<W>);

impl<W: AxisName, const N: usize> AxisName for Captured<W, N> {
    const NAME: Ident = Ident::new("CapturedFeatures");
    const SIZE: usize = W::SIZE * (N + 1);
}

/// x + tanh(gate) * embedding[aspect_id, tile, feature], broadcast over rows.
#[derive(DeviceSend)]
pub struct Positions<D: Scalar, A: AxisName, T: AxisName, W: AxisName> {
    /// Aspect-ratio table with flattened tile and feature coordinates.
    pub embedding: HbmTensor<D, m![1], m![A, {Symbol<PatchRows<T,W>>}]>,
    /// Scalar controlling the table contribution through tanh.
    pub gate: Gate,
}

/// `x + (1 - tanh(gate)) * embedding + tanh(gate) * tiles[aspect_id]`.
#[derive(DeviceSend)]
pub struct GatedPosition<D: Scalar, A: AxisName, T: AxisName, R: AxisName, W: AxisName> {
    /// Shared row positions, broadcast over tiles.
    pub embedding: HbmTensor<D, m![1], m![R, W]>,
    /// Aspect-ratio-specific positions with flattened tile, row and feature coordinates.
    pub tiles: HbmTensor<D, m![1], m![A, {Symbol<PatchRows<T,PatchRows<R,W>>>}]>,
    /// Scalar blending the shared and aspect-ratio-specific positions through tanh.
    pub gate: Gate,
}

/// Prepend the learned class row independently to each tile.
#[derive(DeviceSend)]
pub struct Class<D: Scalar, W: AxisName> {
    /// Class features shared by all tiles.
    pub embedding: HbmTensor<D, m![1], m![W]>,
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
