//! Gemma 4 unified (`gemma4_unified`): the media embedders of `Gemma4UnifiedForConditionalGeneration`,
//! which turn an image, a video frame or audio into rows of the text model's width without a tower;
//! the rows replace the media's placeholder tokens in the language model's input.
//!
//! - An image or a video frame is merged patches, 48 x 48 pixels of three channels a row, each with
//!   its (x, y) position. The patch path normalizes a patch, projects it, normalizes it, adds one row
//!   of a factorized position table per coordinate and normalizes again; `embed_vision` then projects
//!   it into the text width after a unit-gain RMS norm.
//! - Audio is 640 waveform samples (40 ms at 16 kHz) a row, projected by `embed_audio` in the same way.
//! - Every row is computed alone, so one call may hold the patches of several images or frames.
//!   Padding patches follow the valid ones; their rows are computed and read by no caller.
//! - [`Encoder`] is what a load of the media encoder alone reads: `model.vision_embedder.*`,
//!   `model.embed_vision.*`, `model.embed_audio.*`, the language model ignored.

use crate::Module;
use crate::modules::elementwise::Add;
use crate::modules::indexing::Gather;
use crate::modules::linear::Linear;
use crate::modules::multimodal;
use crate::modules::multimodal::Coordinate;
use crate::modules::normalization::{LayerNorm, RmsNorm};
use crate::tensor::memory::{Dram, Memory, Rows, Transfer};
use crate::tensor::prelude::*;
use crate::tensor::scalar::{F32, Float};
use crate::tensor::{Chip, Ones, Parameter, Weight};

mod schedule;

axes![
    Patch = 6912,
    Embed = 3840,
    Text = 3840,
    Samples = 640,
    Positions = 1120,
    Coordinates = 2,
    SmallRows = 512,
    LargeRows = 2304
];

/// A merged patch's features: 48 x 48 pixels of three channels.
pub type Patches<R> = HbmTensor<bf16, Chip, m![R, Patch]>;

/// Audio frames of 640 samples.
pub type Frames<R> = HbmTensor<bf16, Chip, m![R, Samples]>;

/// The byte offset of each patch's row in the factorized position table for one coordinate:
/// [`offset`](multimodal::Vision::offset) of its x, or of its y.
pub type Offsets<R> = HbmTensor<i32, Chip, m![R]>;

/// The factorized position table as stored, `[positions, coordinates, features]`: a table of rows
/// `2 position + coordinate`.
pub type Table = m![{ m![Positions, Coordinates] }, Embed];

/// The media encoder of the published size over the memory `X`.
pub type Encoder<X> = Embedders<
    VisionEmbedder<
        Norm<Patch, X>,
        Norm<Embed, X>,
        Linear<
            <X as Memory>::Tensor<bf16, Chip, m![Embed, Patch]>,
            <X as Memory>::Tensor<f32, Chip, m![Embed]>,
        >,
        <X as Memory>::Tensor<bf16, Chip, Table>,
    >,
    MultimodalEmbedder<Unit<Embed, X>, TextProjection<Embed, X>>,
    MultimodalEmbedder<Unit<Samples, X>, TextProjection<Samples, X>>,
>;

/// The embedders' `nn.LayerNorm`, epsilon 1e-5, over BF16 parameters.
type Norm<W, X> =
    LayerNorm<<X as Memory>::Tensor<bf16, Chip, m![W]>, <X as Memory>::Tensor<f32, Chip, m![1]>>;

/// The embedders' unit-gain RMS norm, of epsilon `rms_norm_eps`.
type Unit<W, X> = RmsNorm<
    W,
    F32<EPSILON>,
    Chip,
    Ones<Parameter<m![W], Chip, <X as Memory>::Tensor<bf16, Chip, m![W]>>>,
>;

/// The bias-free projection of `In` rows into the text width.
type TextProjection<In, X> =
    Linear<Weight<In, Text, Chip, <X as Memory>::Tensor<bf16, Chip, m![Text, In]>>>;

const EPSILON: usize = 1e-6_f32.to_bits() as usize;

/// `Gemma4UnifiedVisionEmbedder`: each patch's row of the embedding width,
/// `pos_norm(patch_ln2(patch_dense(patch_ln1(patch))) + pos[x, 0] + pos[y, 1])`, every sum rounded
/// to BF16 as Transformers' BF16 forward rounds it; its input is the patches and their x and y
/// offsets.
#[derive(DeviceSend, Transfer)]
pub struct VisionEmbedder<Wide, Norm, Dense, Position> {
    pub patch_ln1: Wide,
    pub patch_dense: Dense,
    pub patch_ln2: Norm,
    pub pos_embedding: Factorized<Position>,
    pub pos_norm: Norm,
}

impl<'x, P, X, Y, Ln1, DenseOut, Ln2, Pos, Sum, Out, Wide, Norm, Dense, Position>
    Module<(&'x P, (&'x X, &'x Y))> for VisionEmbedder<Wide, Norm, Dense, Position>
where
    Wide: Module<&'x P, Output = Ln1>,
    Dense: for<'a> Module<&'a Ln1, Output = DenseOut>,
    Norm: for<'a> Module<&'a DenseOut, Output = Ln2> + for<'a> Module<&'a Sum, Output = Out>,
    Factorized<Position>: Module<(&'x X, &'x Y), Output = Pos>,
    Add: for<'a, 'b> Module<(&'a Ln2, &'b Pos), Output = Sum>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, (patches, positions): (&'x P, (&'x X, &'x Y))) -> Out {
        let hidden = self.patch_ln1.forward(&mut *device, patches);
        let hidden = self.patch_dense.forward(&mut *device, &hidden);
        let hidden = self.patch_ln2.forward(&mut *device, &hidden);
        let positions = self.pos_embedding.forward(&mut *device, positions);
        let hidden = Add.forward(&mut *device, (&hidden, &positions));
        self.pos_norm.forward(device, &hidden)
    }
}

/// `Gemma4UnifiedMultimodalEmbedder`: rows normalized by a unit-gain RMS norm, whose checkpoint
/// stores no weight, and projected into the caller's rows of the text width; its input is the rows
/// and that destination.
#[derive(DeviceSend, Transfer)]
pub struct MultimodalEmbedder<Norm, Projection> {
    pub embedding_pre_projection_norm: Norm,
    pub embedding_projection: Projection,
}

impl<X, Dest, Y, O, Norm, Projection> Module<(X, Dest)> for MultimodalEmbedder<Norm, Projection>
where
    Norm: Module<X, Output = Y>,
    Projection: for<'y> Module<(&'y Y, Dest), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, output): (X, Dest)) -> O {
        let normalized = self
            .embedding_pre_projection_norm
            .forward(&mut *device, input);
        self.embedding_projection
            .forward(device, (&normalized, output))
    }
}

/// A patch's row of the embedding width, between the two embedders.
type Embedded<R> = HbmTensor<bf16, Chip, m![R, Embed]>;

/// The embedders of the conditional checkpoint without its language model: what a load of the
/// media encoder alone reads, under `model`.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Embedders<Vision, Image, Audio> {
    pub vision_embedder: Vision,
    pub embed_vision: Image,
    pub embed_audio: Audio,
}

/// An image's or a video frame's patches into the caller's rows.
impl<'x, R: AxisName, V, I, A>
    Module<(
        &'x Patches<R>,
        &'x Offsets<R>,
        &'x Offsets<R>,
        &'x mut Rows<bf16, R, Text, Chip>,
    )> for Embedders<V, I, A>
where
    V: Module<(&'x Patches<R>, (&'x Offsets<R>, &'x Offsets<R>)), Output = Embedded<R>>,
    I: for<'e> Module<(&'e Embedded<R>, &'x mut Rows<bf16, R, Text, Chip>), Output = ()>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (patches, x, y, output): (
            &'x Patches<R>,
            &'x Offsets<R>,
            &'x Offsets<R>,
            &'x mut Rows<bf16, R, Text, Chip>,
        ),
    ) {
        let embedded = self
            .vision_embedder
            .forward(&mut *device, (patches, (x, y)));
        self.embed_vision.forward(device, (&embedded, output));
    }
}

impl<'x, 's, R: AxisName, V, I, A>
    Module<(
        (
            &'x Patches<R>,
            &'x Offsets<R>,
            &'x Offsets<R>,
            &'x mut Rows<bf16, R, Text, Chip>,
        ),
        &'s mut ((), ()),
    )> for Embedders<V, I, A>
where
    Self: Module<
            (
                &'x Patches<R>,
                &'x Offsets<R>,
                &'x Offsets<R>,
                &'x mut Rows<bf16, R, Text, Chip>,
            ),
            Output = (),
        >,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, _): (
            (
                &'x Patches<R>,
                &'x Offsets<R>,
                &'x Offsets<R>,
                &'x mut Rows<bf16, R, Text, Chip>,
            ),
            &'s mut ((), ()),
        ),
    ) {
        self.forward(device, input);
    }
}

/// Audio frames into the caller's rows.
impl<'x, R: AxisName, V, I, A> Module<(&'x Frames<R>, &'x mut Rows<bf16, R, Text, Chip>)>
    for Embedders<V, I, A>
where
    A: Module<(&'x Frames<R>, &'x mut Rows<bf16, R, Text, Chip>), Output = ()>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        input: (&'x Frames<R>, &'x mut Rows<bf16, R, Text, Chip>),
    ) {
        self.embed_audio.forward(device, input);
    }
}

impl<'x, 's, R: AxisName, V, I, A>
    Module<(
        (&'x Frames<R>, &'x mut Rows<bf16, R, Text, Chip>),
        &'s mut (),
    )> for Embedders<V, I, A>
where
    Self: Module<(&'x Frames<R>, &'x mut Rows<bf16, R, Text, Chip>), Output = ()>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, _): (
            (&'x Frames<R>, &'x mut Rows<bf16, R, Text, Chip>),
            &'s mut (),
        ),
    ) {
        self.forward(device, input);
    }
}

/// Launches of 512 or 2304 rows; a patch's operand is the byte offset of the [`Table`] row its
/// coordinate reads.
impl multimodal::RowEncoder for Encoder<Dram> {
    type Text = Text;
}

impl multimodal::Vision for Encoder<Dram> {
    type SmallRows = SmallRows;
    type LargeRows = LargeRows;
    type Patch = Patch;
    type Positions = Positions;
    type VisionState = ((), ());

    fn offset(position: usize, coordinate: Coordinate) -> i32 {
        ((Coordinates::SIZE * position + coordinate.index()) * Embed::SIZE * size_of::<bf16>())
            as i32
    }
}

impl multimodal::Audio for Encoder<Dram> {
    type SmallRows = SmallRows;
    type LargeRows = LargeRows;
    type Samples = Samples;
    type AudioState = ();
}

// # The position of a patch on a two-dimensional grid

/// A factorized position embedding: a table row for each position along each of two coordinates,
/// stored as one tensor under the embedding's own name.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Factorized<Table> {
    pub table: Table,
}

/// Each item's position row: the sum of its coordinates' table rows, read at the rows' byte
/// offsets, in FP32 and rounded once.
impl<'x, P: M, W: AxisName, R: AxisName, D: Float, Chips: M + 'static>
    Module<(
        &'x HbmTensor<i32, Chips, m![R]>,
        &'x HbmTensor<i32, Chips, m![R]>,
    )> for Factorized<&HbmTensor<D, Chips, m![{ P }, W]>>
{
    type Output = HbmTensor<D, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (first, second): (
            &'x HbmTensor<i32, Chips, m![R]>,
            &'x HbmTensor<i32, Chips, m![R]>,
        ),
    ) -> Self::Output {
        let first = Module::forward(&Gather, &mut *device, (self.table, first));
        let second = Module::forward(&Gather, &mut *device, (self.table, second));
        Module::forward(&Add, device, (&first, &second))
    }
}

/// The owned table runs as its borrowed view.
impl<'x, P: M, W: AxisName, R: AxisName, D: Float, Chips: M + 'static>
    Module<(
        &'x HbmTensor<i32, Chips, m![R]>,
        &'x HbmTensor<i32, Chips, m![R]>,
    )> for Factorized<HbmTensor<D, Chips, m![{ P }, W]>>
{
    type Output = HbmTensor<D, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        offsets: (
            &'x HbmTensor<i32, Chips, m![R]>,
            &'x HbmTensor<i32, Chips, m![R]>,
        ),
    ) -> Self::Output {
        Module::forward(&Factorized { table: &self.table }, device, offsets)
    }
}
