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

use super::media::{self, Coordinate};
use crate::Module;
use crate::ops::describe::{Describe, OpDesc};
use crate::ops::embedding::Factorized;
use crate::ops::linear::{Affine, Linear};
use crate::ops::normalization::{LayerNorm, UnitRmsNorm};
use crate::ops::pointwise::add::Add;
use crate::schedule::{Arg, Args, Eval, Handle, Output, Sequencer};
use crate::tensor::describe::{SingleTensor, TensorDesc};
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

impl<W: AxisName, const EPS: usize, X: M, T, A> Describe<A> for UnitRmsNorm<W, EPS, X, T> {
    fn describe(&self) -> OpDesc {
        <crate::ops::normalization::RmsNorm<W, EPS, X, crate::tensor::form::Weight<m![W], X, T>> as Describe<A>>::describe(&self.0)
    }
}

/// `Gemma4UnifiedVisionEmbedder`: each patch's row of the embedding width,
/// `pos_norm(patch_ln2(patch_dense(patch_ln1(patch))) + pos[x, 0] + pos[y, 1])`, every sum rounded
/// to BF16 as Transformers' BF16 forward rounds it; its input is the patches and their x and y
/// offsets.
#[derive(DeviceSend)]
pub struct VisionEmbedder<Wide, Norm, Dense, Position> {
    pub patch_ln1: Wide,
    pub patch_dense: Dense,
    pub patch_ln2: Norm,
    pub pos_embedding: Factorized<Position>,
    pub pos_norm: Norm,
}

impl<Wide, Norm, Dense, Position> VisionEmbedder<Wide, Norm, Dense, Position> {
    pub fn schedule<S, P, X, Y, Ln1, DenseOut, Ln2, Pos, Sum, Out>(
        &self,
        s: &mut S,
        patches: P,
        positions: (X, Y),
    ) -> Handle<S, Out>
    where
        S: Sequencer,
        P: Args<S>,
        X: Arg<S>,
        Y: Arg<S>,
        Ln1: SingleTensor,
        DenseOut: SingleTensor,
        Ln2: SingleTensor,
        Pos: SingleTensor,
        Sum: SingleTensor,
        Out: SingleTensor,
        Wide: Module<P::Raw, Output = Ln1> + Describe<P::Raw>,
        Dense: for<'a> Module<&'a Ln1, Output = DenseOut> + for<'a> Describe<&'a Ln1>,
        Norm: for<'a> Module<&'a DenseOut, Output = Ln2>
            + for<'a> Describe<&'a DenseOut>
            + for<'a> Module<&'a Sum, Output = Out>
            + for<'a> Describe<&'a Sum>,
        Factorized<Position>: Module<(X::Raw, Y::Raw), Output = Pos> + Describe<(X::Raw, Y::Raw)>,
        Add: for<'a, 'b> Module<(&'a Ln2, &'b Pos), Output = Sum>,
    {
        let hidden = s.step(&self.patch_ln1, patches);
        let hidden = s.step(&self.patch_dense, &hidden);
        let hidden = s.step(&self.patch_ln2, &hidden);
        let positions = s.step(&self.pos_embedding, positions);
        let hidden = s.step(&Add, (&hidden, &positions));
        s.step(&self.pos_norm, &hidden)
    }
}

impl<'x, P, X, Y, Ln1, DenseOut, Ln2, Pos, Sum, Out, Wide, Norm, Dense, Position>
    Module<(&'x P, (&'x X, &'x Y))> for VisionEmbedder<Wide, Norm, Dense, Position>
where
    P: TensorDesc,
    X: TensorDesc,
    Y: TensorDesc,
    Ln1: SingleTensor,
    DenseOut: SingleTensor,
    Ln2: SingleTensor,
    Pos: SingleTensor,
    Sum: SingleTensor,
    Out: SingleTensor,
    Wide: Module<&'x P, Output = Ln1> + Describe<&'x P>,
    Dense: for<'a> Module<&'a Ln1, Output = DenseOut> + for<'a> Describe<&'a Ln1>,
    Norm: for<'a> Module<&'a DenseOut, Output = Ln2>
        + for<'a> Describe<&'a DenseOut>
        + for<'a> Module<&'a Sum, Output = Out>
        + for<'a> Describe<&'a Sum>,
    Factorized<Position>: Module<(&'x X, &'x Y), Output = Pos> + Describe<(&'x X, &'x Y)>,
    Add: for<'a, 'b> Module<(&'a Ln2, &'b Pos), Output = Sum>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, (patches, (x, y)): (&'x P, (&'x X, &'x Y))) -> Out {
        let mut eval = Eval::new(device);
        Eval::unwrap(self.schedule(
            &mut eval,
            Eval::wrap(patches),
            (Eval::wrap(x), Eval::wrap(y)),
        ))
    }
}

/// `Gemma4UnifiedMultimodalEmbedder`: rows normalized by a unit-gain RMS norm, whose checkpoint
/// stores no weight, and projected into the caller's rows of the text width; its input is the rows
/// and that destination.
#[derive(DeviceSend)]
pub struct MultimodalEmbedder<Norm, Projection> {
    pub embedding_pre_projection_norm: Norm,
    pub embedding_projection: Projection,
}

impl<Norm, Projection> MultimodalEmbedder<Norm, Projection> {
    pub fn schedule<S, X, Dest, Y, O>(
        &self,
        s: &mut S,
        input: X,
        output: Dest,
    ) -> <O as Output<S>>::Handles
    where
        S: Sequencer,
        X: Args<S>,
        Dest: Arg<S>,
        Y: SingleTensor,
        O: Output<S>,
        Norm: Module<X::Raw, Output = Y> + Describe<X::Raw>,
        Projection: Module<(Y, Dest::Raw), Output = O> + Describe<(Y, Dest::Raw)>,
    {
        let normalized = s.step(&self.embedding_pre_projection_norm, input);
        s.step(&self.embedding_projection, (normalized, output))
    }
}

impl<X, Dest, Y, Norm, Projection> Module<(X, Dest)> for MultimodalEmbedder<Norm, Projection>
where
    X: TensorDesc,
    Dest: TensorDesc,
    Y: SingleTensor,
    Norm: Module<X, Output = Y> + Describe<X>,
    Projection: Module<(Y, Dest), Output = ()> + Describe<(Y, Dest)>,
{
    type Output = ();

    fn forward(&self, device: &mut Device, (input, output): (X, Dest)) {
        let mut eval = Eval::new(device);
        self.schedule(&mut eval, Eval::wrap(input), Eval::wrap(output));
    }
}

/// A patch's row of the embedding width, between the two embedders.
type Embedded<R> = HbmTensor<bf16, Chip, m![R, Embed]>;

/// The embedders of the conditional checkpoint without its language model: what a load of the
/// media encoder alone reads, under `model`.
#[derive(DeviceSend)]
pub struct Embedders<Vision, Image, Audio> {
    pub vision_embedder: Vision,
    pub embed_vision: Image,
    pub embed_audio: Audio,
}

impl<Wide, Norm, Dense, Position, VNorm, VProj, A>
    Embedders<VisionEmbedder<Wide, Norm, Dense, Position>, MultimodalEmbedder<VNorm, VProj>, A>
{
    pub fn schedule_vision<S, R, P, X, Y, Dest, Ln1, DenseOut, Ln2, Pos, Sum, VMid>(
        &self,
        s: &mut S,
        patches: P,
        positions: (X, Y),
        output: Dest,
    ) where
        S: Sequencer,
        R: AxisName,
        P: Args<S>,
        X: Arg<S>,
        Y: Arg<S>,
        Dest: Arg<S>,
        Ln1: SingleTensor,
        DenseOut: SingleTensor,
        Ln2: SingleTensor,
        Pos: SingleTensor,
        Sum: SingleTensor,
        VMid: SingleTensor,
        Wide: Module<P::Raw, Output = Ln1> + Describe<P::Raw>,
        Dense: for<'a> Module<&'a Ln1, Output = DenseOut> + for<'a> Describe<&'a Ln1>,
        Norm: for<'a> Module<&'a DenseOut, Output = Ln2>
            + for<'a> Describe<&'a DenseOut>
            + for<'a> Module<&'a Sum, Output = Embedded<R>>
            + for<'a> Describe<&'a Sum>,
        Factorized<Position>: Module<(X::Raw, Y::Raw), Output = Pos> + Describe<(X::Raw, Y::Raw)>,
        Add: for<'a, 'b> Module<(&'a Ln2, &'b Pos), Output = Sum>,
        VNorm: for<'e> Module<&'e Embedded<R>, Output = VMid> + for<'e> Describe<&'e Embedded<R>>,
        VProj: Module<(VMid, Dest::Raw), Output = ()> + Describe<(VMid, Dest::Raw)>,
    {
        let embedded = self.vision_embedder.schedule(s, patches, positions);
        self.embed_vision.schedule(s, &embedded, output);
    }
}

impl<V, I, ANorm, AProj> Embedders<V, I, MultimodalEmbedder<ANorm, AProj>> {
    pub fn schedule_audio<S, F, Dest, AMid>(&self, s: &mut S, frames: F, output: Dest)
    where
        S: Sequencer,
        F: Args<S>,
        Dest: Arg<S>,
        AMid: SingleTensor,
        ANorm: Module<F::Raw, Output = AMid> + Describe<F::Raw>,
        AProj: Module<(AMid, Dest::Raw), Output = ()> + Describe<(AMid, Dest::Raw)>,
    {
        self.embed_audio.schedule(s, frames, output);
    }
}

/// An image's or a video frame's patches into the caller's rows.
impl<
    'x,
    R: AxisName,
    Wide,
    Norm,
    Dense,
    Position,
    VNorm,
    VProj,
    A,
    Ln1,
    DenseOut,
    Ln2,
    Pos,
    Sum,
    VMid,
>
    Module<(
        &'x Patches<R>,
        &'x Offsets<R>,
        &'x Offsets<R>,
        &'x mut Rows<R>,
    )>
    for Embedders<VisionEmbedder<Wide, Norm, Dense, Position>, MultimodalEmbedder<VNorm, VProj>, A>
where
    Ln1: SingleTensor,
    DenseOut: SingleTensor,
    Ln2: SingleTensor,
    Pos: SingleTensor,
    Sum: SingleTensor,
    VMid: SingleTensor,
    Wide: Module<&'x Patches<R>, Output = Ln1> + Describe<&'x Patches<R>>,
    Dense: for<'a> Module<&'a Ln1, Output = DenseOut> + for<'a> Describe<&'a Ln1>,
    Norm: for<'a> Module<&'a DenseOut, Output = Ln2>
        + for<'a> Describe<&'a DenseOut>
        + for<'a> Module<&'a Sum, Output = Embedded<R>>
        + for<'a> Describe<&'a Sum>,
    Factorized<Position>: Module<(&'x Offsets<R>, &'x Offsets<R>), Output = Pos>
        + Describe<(&'x Offsets<R>, &'x Offsets<R>)>,
    Add: for<'a, 'b> Module<(&'a Ln2, &'b Pos), Output = Sum>,
    VNorm: for<'e> Module<&'e Embedded<R>, Output = VMid> + for<'e> Describe<&'e Embedded<R>>,
    VProj: Module<(VMid, &'x mut Rows<R>), Output = ()> + Describe<(VMid, &'x mut Rows<R>)>,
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
        let mut eval = Eval::new(device);
        self.schedule_vision(
            &mut eval,
            Eval::wrap(patches),
            (Eval::wrap(x), Eval::wrap(y)),
            Eval::wrap(output),
        );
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
impl<'x, R: AxisName, V, I, ANorm, AProj, AMid> Module<(&'x Frames<R>, &'x mut Rows<R>)>
    for Embedders<V, I, MultimodalEmbedder<ANorm, AProj>>
where
    AMid: SingleTensor,
    ANorm: Module<&'x Frames<R>, Output = AMid> + Describe<&'x Frames<R>>,
    AProj: Module<(AMid, &'x mut Rows<R>), Output = ()> + Describe<(AMid, &'x mut Rows<R>)>,
{
    type Output = ();

    fn forward(&self, device: &mut Device, (frames, output): (&'x Frames<R>, &'x mut Rows<R>)) {
        let mut eval = Eval::new(device);
        self.schedule_audio(&mut eval, Eval::wrap(frames), Eval::wrap(output));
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

#[cfg(test)]
mod tests {
    use core::marker::PhantomData;

    use super::*;
    use crate::ops::normalization::RmsNorm;
    use crate::schedule::{Quote, ScheduleIr, Stmt};
    use crate::tensor::form::Weight;

    struct Dummy;

    impl<W: AxisName, R: AxisName> Module<&HbmTensor<bf16, Chip, m![R, W]>>
        for LayerNorm<Dummy, Dummy>
    {
        type Output = HbmTensor<bf16, Chip, m![R, W]>;

        fn forward(&self, _: &mut Device, _: &HbmTensor<bf16, Chip, m![R, W]>) -> Self::Output {
            unreachable!("host quote test")
        }
    }

    impl<R: AxisName> Module<&Patches<R>> for Affine<Dummy, Dummy> {
        type Output = Embedded<R>;

        fn forward(&self, _: &mut Device, _: &Patches<R>) -> Self::Output {
            unreachable!("host quote test")
        }
    }

    impl<R: AxisName> Module<(&Offsets<R>, &Offsets<R>)> for Factorized<Dummy> {
        type Output = Embedded<R>;

        fn forward(&self, _: &mut Device, _: (&Offsets<R>, &Offsets<R>)) -> Self::Output {
            unreachable!("host quote test")
        }
    }

    impl<W: AxisName, R: AxisName> Module<&HbmTensor<bf16, Chip, m![R, W]>>
        for RmsNorm<W, EPSILON, Chip, Weight<m![W], Chip, Dummy>>
    {
        type Output = HbmTensor<bf16, Chip, m![R, W]>;

        fn forward(&self, _: &mut Device, _: &HbmTensor<bf16, Chip, m![R, W]>) -> Self::Output {
            unreachable!("host quote test")
        }
    }

    impl<In: AxisName, R: AxisName> Module<(HbmTensor<bf16, Chip, m![R, In]>, &mut Rows<R>)>
        for Linear<In, Text, Chip, Dummy>
    {
        type Output = ();

        fn forward(&self, _: &mut Device, _: (HbmTensor<bf16, Chip, m![R, In]>, &mut Rows<R>)) {
            unreachable!("host quote test")
        }
    }

    type QuotedEncoder = Embedders<
        VisionEmbedder<
            LayerNorm<Dummy, Dummy>,
            LayerNorm<Dummy, Dummy>,
            Affine<Dummy, Dummy>,
            Dummy,
        >,
        MultimodalEmbedder<
            UnitRmsNorm<Embed, EPSILON, Chip, Dummy>,
            Linear<Embed, Text, Chip, Dummy>,
        >,
        MultimodalEmbedder<
            UnitRmsNorm<Samples, EPSILON, Chip, Dummy>,
            Linear<Samples, Text, Chip, Dummy>,
        >,
    >;

    fn quoted_encoder() -> QuotedEncoder {
        Embedders {
            vision_embedder: VisionEmbedder {
                patch_ln1: LayerNorm::new(Dummy, Dummy, Dummy),
                patch_dense: Affine::new(Dummy, Dummy),
                patch_ln2: LayerNorm::new(Dummy, Dummy, Dummy),
                pos_embedding: Factorized { table: Dummy },
                pos_norm: LayerNorm::new(Dummy, Dummy, Dummy),
            },
            embed_vision: MultimodalEmbedder {
                embedding_pre_projection_norm: UnitRmsNorm(RmsNorm::new(Weight::new(Dummy))),
                embedding_projection: Linear {
                    affine: Affine::new(Dummy, ()),
                    shape: PhantomData,
                },
            },
            embed_audio: MultimodalEmbedder {
                embedding_pre_projection_norm: UnitRmsNorm(RmsNorm::new(Weight::new(Dummy))),
                embedding_projection: Linear {
                    affine: Affine::new(Dummy, ()),
                    shape: PhantomData,
                },
            },
        }
    }

    fn op_names(ir: &ScheduleIr) -> Vec<&str> {
        ir.body
            .iter()
            .filter_map(|stmt| match stmt {
                Stmt::Op { op, .. } => Some(op.as_str()),
                _ => None,
            })
            .collect()
    }

    /// Vision and audio embedder schedules emit valid v1 `ScheduleIr` JSON through `Quote`.
    #[test]
    fn quotes_vision_and_audio_embedders() {
        let _check_eval = |encoder: &Encoder<&Hbm>,
                           device: &mut Device,
                           patches: &Patches<SmallRows>,
                           x: &Offsets<SmallRows>,
                           y: &Offsets<SmallRows>,
                           frames: &Frames<SmallRows>,
                           out: &mut Rows<SmallRows>| {
            encoder.forward(device, (patches, x, y, &mut *out));
            encoder.forward(device, (frames, out));
        };

        let encoder = quoted_encoder();

        let mut quote = Quote::new("gemma4_unified::vision", 1);
        let patches = quote.input::<Patches<SmallRows>>();
        let x = quote.input::<Offsets<SmallRows>>();
        let y = quote.input::<Offsets<SmallRows>>();
        let mut out = quote.input::<Rows<SmallRows>>();
        encoder.schedule_vision(&mut quote, &patches, (&x, &y), &mut out);
        let vision = quote.finish(out);

        assert_eq!(vision.schema_version, 1);
        assert_eq!(vision.inputs.len(), 4);
        assert_eq!(vision.outputs.len(), 1);
        assert_eq!(
            op_names(&vision),
            vec![
                "LayerNorm",
                "Affine",
                "LayerNorm",
                "Factorized",
                "Add",
                "LayerNorm",
                "RmsNorm",
                "Linear",
            ]
        );
        let vision_json = serde_json::to_string(&vision).expect("serialize vision ScheduleIr");
        assert_eq!(
            serde_json::from_str::<ScheduleIr>(&vision_json).expect("deserialize vision"),
            vision
        );

        let mut quote = Quote::new("gemma4_unified::audio", 1);
        let frames = quote.input::<Frames<SmallRows>>();
        let mut out = quote.input::<Rows<SmallRows>>();
        encoder.schedule_audio(&mut quote, &frames, &mut out);
        let audio = quote.finish(out);

        assert_eq!(audio.schema_version, 1);
        assert_eq!(audio.inputs.len(), 2);
        assert_eq!(audio.outputs.len(), 1);
        assert_eq!(op_names(&audio), vec!["RmsNorm", "Linear"]);
        let audio_json = serde_json::to_string(&audio).expect("serialize audio ScheduleIr");
        assert_eq!(
            serde_json::from_str::<ScheduleIr>(&audio_json).expect("deserialize audio"),
            audio
        );
    }
}
