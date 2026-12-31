//! Tiled image encoding with intermediate features projected into language width.

use super::*;
use crate::Module;
use crate::functional::convolution::image::Grid;
use crate::functional::shape::Sum;
use crate::modules::activation::{Gelu, Tanh};
use crate::modules::elementwise::Add;
use crate::modules::identity::{First, Identity};
use crate::modules::normalization::LayerNorm;
use crate::modules::vision::Patch;
use crate::modules::{attention, feedforward, linear, transformer};
use crate::tensor::layout::Single;
use crate::tensor::memory::Transfer;
use crate::tensor::prelude;
use crate::tensor::prelude::{Device, DeviceSend};
use crate::tensor::scalar::Scalar;
use std::marker::PhantomData;

/// Local and global image features merged with captures and projected into text width.
#[derive(DeviceSend)]
pub struct Model {
    /// Local image transformer and intermediate feature capture.
    pub local: Local,
    /// Tile positions added between local and global encoding.
    pub position: Positions<bf16, AspectRatios, Tiles, VisionWidth>,
    /// Gated global transformer layers.
    pub global: [Global; 8],
    /// Removes padding and concatenates captured feature channels.
    pub merge: Merge<Tiles, Tokens, Padded>,
    /// Projects merged features into language hidden width.
    pub projector: Linear<Captured<VisionWidth, 5>, Hidden>,
    /// Additive attention mask derived from tile validity.
    pub mask: Mask<Tiles, Tokens, Padded>,
}

type Local = transformer::TappedStack<Embedding, [Layer; 32], FinalNorm>;

/// Final layer normalization consuming owned local vision feature rows.
#[derive(DeviceSend)]
pub struct FinalNorm(pub Norm);

impl Module<Features> for FinalNorm {
    type Output = Features;

    #[inline]
    fn forward(&self, device: &mut Device, input: Features) -> Features {
        self.0.forward(device, &input)
    }
}

/// Patch, tile, class, and spatial embedding with normalized padded rows.
#[derive(DeviceSend)]
pub struct Embedding {
    /// Per-tile patch projection.
    pub patch: Patch<Channels, VisionWidth, PatchHeight, PatchWidth, bf16, ()>,
    /// Aspect-dependent tile positions before local encoding.
    pub tiles: Positions<bf16, AspectRatios, Tiles, VisionWidth>,
    /// Class token inserted before each tile's patch rows.
    pub class: Class<bf16, VisionWidth>,
    /// Gated spatial and tile position embeddings.
    pub positions: GatedPosition<bf16, AspectRatios, Tiles, Tokens, VisionWidth>,
    /// Per-row normalization before the local transformer.
    pub norm: Norm,
    /// Aligns each tile's token count for subsequent attention.
    pub pad: Pad<Padded>,
}

/// Layer normalization over image rows that come in no whole norm tile.
#[derive(DeviceSend)]
pub struct Norm(pub LayerNorm<HbmTensor<bf16, m![1], m![VisionWidth]>, Scalar<f32>>);

impl<R: AxisName> Module<&HbmTensor<bf16, m![1], m![R, VisionWidth]>> for Norm {
    type Output = HbmTensor<bf16, m![1], m![R, VisionWidth]>;

    fn forward(
        &self,
        _: &mut Device,
        _: &HbmTensor<bf16, m![1], m![R, VisionWidth]>,
    ) -> Self::Output {
        todo!("NPU layer normalization of rows that come in no whole norm tile")
    }
}

pub type Layer = transformer::PreNorm<Attention, Mlp, Norm, Add>;

type Attention = attention::Attention<
    attention::Positioned<attention::Projection<Linear<VisionWidth, VisionWidth, 0>>, First>,
    Identity,
    crate::modules::attention::dot_product::DotProduct<PhantomData<VisionHeads>, Scalar<f32>>,
    Linear<VisionWidth, VisionWidth, 0>,
    "out_proj",
>;

type Linear<I, O, const B: usize = 1> =
    linear::Linear<HbmTensor<bf16, m![1], m![O, I]>, [HbmTensor<bf16, m![1], m![O]>; B]>;

type Mlp = feedforward::Mlp<
    Linear<VisionWidth, VisionIntermediate>,
    Gelu,
    Linear<VisionIntermediate, VisionWidth>,
>;

type Global = transformer::PreNorm<Attention, Mlp, Norm, SumGate>;

type SumGate = Weighted<Scalar<f32>, Tanh, Add>;

/// Tiled RGB inputs in tile, channel, row, column order.
pub type Pixels = HbmTensor<bf16, m![1], m![Tiles, Channels, Height, Width]>;

/// Aspect-ratio embedding index for the image's tile arrangement.
pub type Aspect = HbmTensor<i32, m![1], m![1]>;

/// Per-tile validity used to mask padded image rows.
pub type Valid = HbmTensor<i32, m![1], m![Tiles]>;

/// Spatial patch count of one tile, excluding its class token.
pub type Patches = Grid<Height, Width, PatchHeight, PatchWidth>;

/// Class token followed by spatial patches of one tile.
pub type Tokens = Sum<Single, Patches>;

/// Flattened tile/token rows with no alignment padding.
pub type Source = PatchRows<Tiles, Tokens>;

/// Flattened tile/token rows including per-tile alignment padding.
pub type Count = PatchRows<Tiles, Padded>;

/// Padded local/global image features in flattened tile order.
pub type Features = HbmTensor<bf16, m![1], m![Count, VisionWidth]>;

/// Unpadded image rows projected into language hidden width.
pub type Output = HbmTensor<bf16, m![1], m![Source, Hidden]>;

/// Image tiles, aspect selection, validity, and writable local feature captures.
#[derive(DeviceSend)]
pub struct Input {
    /// Tiled RGB samples.
    pub pixels: Pixels,
    /// Aspect-ratio embedding index.
    pub aspect: Aspect,
    /// Tile validity flags for the attention mask.
    pub valid: Valid,
    /// Writable feature rows for the local layers named by CAPTURES.
    pub captures: [Features; 5],
}

/// Local layer indices whose intermediate features join the final image features.
pub const CAPTURES: [usize; 5] = [3, 7, 15, 23, 30];

/// Adds the branch output, scaled by the activated weight, to the input.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Weighted<Weight, Activation, Add> {
    pub weight: Weight,
    pub activation: Activation,
    pub add: Add,
}

impl<X, Y, Weight, G, Activation, Add> Module<(&X, &Y)> for Weighted<Weight, Activation, Add>
where
    Activation: for<'w> Module<&'w Weight, Output = G>,
    Add: for<'x, 'y, 'g> Module<(&'x X, &'y Y, &'g G), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (input, branch): (&X, &Y)) -> X {
        let gate = self.activation.forward(&mut *device, &self.weight);
        self.add.forward(device, (input, branch, &gate))
    }
}

// # Positions, class rows, padding and mask of the tiles' rows; which tiles hold an image is the caller's metadata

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
pub struct Positions<D: prelude::Scalar, A: AxisName, T: AxisName, W: AxisName> {
    /// Aspect-ratio table with flattened tile and feature coordinates.
    pub embedding: HbmTensor<D, m![1], m![A, {Symbol<PatchRows<T,W>>}]>,
    /// Scalar controlling the table contribution through tanh.
    pub gate: Gate,
}

/// `x + (1 - tanh(gate)) * embedding + tanh(gate) * tiles[aspect_id]`.
#[derive(DeviceSend)]
pub struct GatedPosition<D: prelude::Scalar, A: AxisName, T: AxisName, R: AxisName, W: AxisName> {
    /// Shared row positions, broadcast over tiles.
    pub embedding: HbmTensor<D, m![1], m![R, W]>,
    /// Aspect-ratio-specific positions with flattened tile, row and feature coordinates.
    pub tiles: HbmTensor<D, m![1], m![A, {Symbol<PatchRows<T,PatchRows<R,W>>>}]>,
    /// Scalar blending the shared and aspect-ratio-specific positions through tanh.
    pub gate: Gate,
}

/// Prepend the learned class row independently to each tile.
#[derive(DeviceSend)]
pub struct Class<D: prelude::Scalar, W: AxisName> {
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
