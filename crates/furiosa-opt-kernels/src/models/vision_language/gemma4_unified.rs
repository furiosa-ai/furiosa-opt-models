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

use furiosa_opt_std::prelude::*;
use serde::Deserialize;

use super::media::{self, Coordinate};
use crate::Module;
use crate::load::Load;
use crate::models::config::{self, Constant, Literal};
use crate::ops::embedding::Factorized;
use crate::ops::linear::{Affine, Linear};
use crate::ops::normalization::{LayerNorm, UnitRmsNorm};
use crate::ops::pointwise::add::Add;
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::Chip;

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

/// Rows of the text model's width, the embedders' output.
pub type Rows<R> = HbmTensor<bf16, Chip, m![R, Text]>;

/// The byte offset of each patch's row in the factorized position table for one coordinate:
/// [`offset`](media::Vision::offset) of its x, or of its y.
pub type Offsets<R> = HbmTensor<i32, Chip, m![R]>;

/// The factorized position table as stored, `[positions, coordinates, features]`: a table of rows
/// `2 position + coordinate`.
pub type Table = m![{ m![Positions, Coordinates] }, Embed];

/// The media encoder of the published size over the memory `X`.
pub type Encoder<X> = Embedders<
    VisionEmbedder<
        Norm<Patch, X>,
        Norm<Embed, X>,
        Affine<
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
type Unit<W, X> = UnitRmsNorm<W, EPSILON, Chip, <X as Memory>::Tensor<bf16, Chip, m![W]>>;

/// The bias-free projection of `In` rows into the text width.
type TextProjection<In, X> =
    Linear<In, Text, Chip, <X as Memory>::Tensor<bf16, Chip, m![Text, In]>>;

const EPSILON: usize = 1e-6_f32.to_bits() as usize;

/// `Gemma4UnifiedVisionEmbedder`: each patch's row of the embedding width,
/// `pos_norm(patch_ln2(patch_dense(patch_ln1(patch))) + pos[x, 0] + pos[y, 1])`, every sum rounded
/// to BF16 as Transformers' BF16 forward rounds it; its input is the patches and their x and y
/// offsets.
#[derive(DeviceSend, Load)]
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
#[derive(DeviceSend, Load)]
pub struct MultimodalEmbedder<Norm, Projection> {
    pub embedding_pre_projection_norm: Norm,
    pub embedding_projection: Projection,
}

impl<X, Dest, Y, O, Norm, Projection> Module<(X, Dest)> for MultimodalEmbedder<Norm, Projection>
where
    Norm: Module<X, Output = Y>,
    Projection: Module<(Y, Dest), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, output): (X, Dest)) -> O {
        let normalized = self
            .embedding_pre_projection_norm
            .forward(&mut *device, input);
        self.embedding_projection
            .forward(device, (normalized, output))
    }
}

/// A patch's row of the embedding width, between the two embedders.
type Embedded<R> = HbmTensor<bf16, Chip, m![R, Embed]>;

/// The embedders of the conditional checkpoint without its language model: what a load of the
/// media encoder alone reads, under `model`.
#[derive(DeviceSend, Load)]
#[load(ignore = "language_model")]
pub struct Embedders<Vision, Image, Audio> {
    pub vision_embedder: Vision,
    pub embed_vision: Image,
    pub embed_audio: Audio,
}

/// The config values the embedders' widths are fixed to: the text width, the vision embedding
/// width, the position table, a merged patch of 3 x 16 x 16 pixels pooled 3 x 3, and the audio
/// frame.
#[derive(Deserialize)]
struct Hf {
    model_type: Literal<"gemma4_unified">,
    text_config: TextHf,
    vision_config: VisionHf,
    audio_config: AudioHf,
}

#[derive(Deserialize)]
struct TextHf {
    hidden_size: config::Size<Text>,
}

#[derive(Deserialize)]
struct VisionHf {
    mm_embed_dim: config::Size<Embed>,
    mm_posemb_size: config::Size<Positions>,
    patch_size: Constant<16>,
    pooling_kernel_size: Constant<3>,
    rms_norm_eps: f64,
}

#[derive(Deserialize)]
struct AudioHf {
    audio_embed_dim: config::Size<Samples>,
    rms_norm_eps: f64,
}

/// An image's or a video frame's patches into the caller's rows.
impl<'x, R: AxisName, V, I, A>
    Module<(
        &'x Patches<R>,
        &'x Offsets<R>,
        &'x Offsets<R>,
        &'x mut Rows<R>,
    )> for Embedders<V, I, A>
where
    V: Module<(&'x Patches<R>, (&'x Offsets<R>, &'x Offsets<R>)), Output = Embedded<R>>,
    I: for<'e> Module<(&'e Embedded<R>, &'x mut Rows<R>), Output = ()>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (patches, x, y, output): (
            &'x Patches<R>,
            &'x Offsets<R>,
            &'x Offsets<R>,
            &'x mut Rows<R>,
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
            &'x mut Rows<R>,
        ),
        &'s mut ((), ()),
    )> for Embedders<V, I, A>
where
    Self: Module<
            (
                &'x Patches<R>,
                &'x Offsets<R>,
                &'x Offsets<R>,
                &'x mut Rows<R>,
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
                &'x mut Rows<R>,
            ),
            &'s mut ((), ()),
        ),
    ) {
        self.forward(device, input);
    }
}

/// Audio frames into the caller's rows.
impl<'x, R: AxisName, V, I, A> Module<(&'x Frames<R>, &'x mut Rows<R>)> for Embedders<V, I, A>
where
    A: Module<(&'x Frames<R>, &'x mut Rows<R>), Output = ()>,
{
    type Output = ();

    fn forward(&self, device: &mut Device, input: (&'x Frames<R>, &'x mut Rows<R>)) {
        self.embed_audio.forward(device, input);
    }
}

impl<'x, 's, R: AxisName, V, I, A> Module<((&'x Frames<R>, &'x mut Rows<R>), &'s mut ())>
    for Embedders<V, I, A>
where
    Self: Module<(&'x Frames<R>, &'x mut Rows<R>), Output = ()>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, _): ((&'x Frames<R>, &'x mut Rows<R>), &'s mut ()),
    ) {
        self.forward(device, input);
    }
}

/// Launches of 512 or 2304 rows; a patch's operand is the byte offset of the [`Table`] row its
/// coordinate reads.
impl media::Encoder for Encoder<Hbm> {
    type Text = Text;
    type View<'a> = Encoder<&'a Hbm>;
}

impl media::Vision for Encoder<Hbm> {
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

impl media::Audio for Encoder<Hbm> {
    type SmallRows = SmallRows;
    type LargeRows = LargeRows;
    type Samples = Samples;
    type AudioState = ();
}

/// Parse a checkpoint config, refusing widths or norm epsilons the embedders do not compile.
pub fn parse_config(document: &serde_json::Value) -> std::io::Result<()> {
    let Hf {
        model_type: Literal,
        text_config: TextHf {
            hidden_size: config::Size { .. },
        },
        vision_config:
            VisionHf {
                mm_embed_dim: config::Size { .. },
                mm_posemb_size: config::Size { .. },
                patch_size: Constant,
                pooling_kernel_size: Constant,
                rms_norm_eps: vision,
            },
        audio_config:
            AudioHf {
                audio_embed_dim: config::Size { .. },
                rms_norm_eps: audio,
            },
    } = config::parse(document)?;
    let compiled = f64::from(f32::from_bits(EPSILON as u32));
    config::compiled("vision_config.rms_norm_eps", vision as f32 as f64, compiled)?;
    config::compiled("audio_config.rms_norm_eps", audio as f32 as f64, compiled)?;
    Ok(())
}
