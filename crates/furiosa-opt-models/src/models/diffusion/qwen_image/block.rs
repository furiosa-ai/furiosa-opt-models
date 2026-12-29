//! Device programs of the transformer: the input projections, one dual-stream block and the
//! velocity head, each a launch over rows in HBM.
//!
//! - Each chip holds half of each stream's rows. The normalized rows are gathered onto both chips
//!   for the query, key and value of the chip's heads; the attended heads are exchanged back for
//!   whole rows. The output projection and the feed-forward need no other chip.
//! - Both streams' residuals stay in FP32. A norm reads them, shifts and scales by the step's
//!   modulation and rounds once to BF16; each branch comes back in BF16 and is gated in FP32.
//! - The joint sequence is the image's rows, then the text's. Attention sums over a set of keys,
//!   so the order changes no score; with the text last, its padding is the sequence's end and the
//!   visible keys are a prefix.
//! - Some heads' image keys share one large value, whose scores BF16 rounds by more than they
//!   differ. Every key leaves it out ([`KeyGain`](super::weights::KeyGain)): the image's as they
//!   are normalized, the text's once rotated. An image row's rotation keeps the features concerned.
//! - The attention takes a tile of 4,096 query rows and one of 1,024, so the text's rows repeat
//!   until they fill the second tile. Only their first copy is read back.
//!
//! Source: <https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/models/transformers/transformer_qwenimage.py>

use super::weights::{Block, FeedForward, Fused, Gain, Packed, Padded, Projection};
use super::{
    Attended, Attention as Heads, CHIPS, Caption, Chips, EPSILON, HEAD, HEADS, Hidden, Inner,
    Latent, Placement, Velocity,
};
use crate::Op;
use crate::ops::attention::flash::single_pass::across::{self, Across, Follow};
use crate::ops::attention::flash::{Head, HeadPairs, KeyCount, Queries, Tokens, Visible};
use crate::ops::attention::full::Joint as Parts;
use crate::ops::collective::{Exchange, Pieces};
use crate::ops::linear::{
    Affine, Ahead, AtOnce, ByHead, LiveProjection, Packed as PackedWeight, Primed, SplitPrimed,
    Thirds, Unrounded, WholeUnits, feed_forward, split_feed_forward,
};
use crate::ops::normalization::{LayerNorm, RmsNorm};
use crate::ops::pointwise::gated;
use crate::ops::rotary::Rotation;
use crate::ops::rotary::joint::{After, Before, Gains, Prepare};
use crate::tensor::axis::Single;
use crate::tensor::form::Weight;
use crate::tensor::parallel::Part;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

axes![
    // Image rows of a 1024×1024 image, the query tile of the attention.
    Image = 4096,
    // Query rows: the image's, then 1,024 of text.
    Joint = 5120,
    // Spans of 2,048 keys that hold the joint rows.
    Spans = 3,
    LocalHeads = 12,
];

const _: () =
    assert!(LocalHeads::SIZE * CHIPS == HEADS && Attended::SIZE == LocalHeads::SIZE * HEAD);

/// Text rows of the joint sequence.
pub const TEXT_ROWS: usize = Joint::SIZE - Image::SIZE;

/// Rows of the joint sequence prepared for the attention at a time.
const STRIP: usize = 256;

/// FP32 bits of `1 / sqrt(128)`, the scale of a head's scores.
const SCALE: usize = 0.088_388_35_f32.to_bits() as usize;

/// `N` text rows, the prompt's tokens first.
#[derive(Clone, Debug)]
pub struct Text<const N: usize>;

impl<const N: usize> AxisName for Text<N> {
    const NAME: Ident = Ident::new("Text");
    const SIZE: usize = {
        assert!(N.is_multiple_of(256) && TEXT_ROWS.is_multiple_of(N));
        N
    };
}

/// Rows of `W` features on every chip.
pub type Rows<D, R, W> = HbmTensor<D, Chips, m![R, W]>;

/// A chip's half of the rows `R`, the chips' halves in chip order.
pub type Half<R> = Part<R, CHIPS>;

/// One stream's residual, each chip its half of the rows.
pub type Stream<R> = Rows<f32, Half<R>, Hidden>;

/// What a stream's attention or feed-forward adds to its residual, before the gate.
type Branch<R> = Rows<bf16, Half<R>, Hidden>;

/// The weight the text's feed-forward starts with, in data memory.
type TextWeight<const N: usize> = SplitPrimed<Hidden, Inner, Half<Text<N>>, Chips>;

/// The weights of both streams' output projections, which follow the attention.
struct Following<'a, const N: usize> {
    image: PackedWeight<'a, Heads, Hidden, Chips>,
    text: PackedWeight<'a, Heads, Hidden, Chips>,
}

impl<const N: usize> Follow for Following<'_, N> {
    type Room = (
        Ahead<Heads, Hidden, Half<Image>, Chips>,
        Ahead<Heads, Hidden, Half<Text<N>>, Chips>,
    );

    fn room(&self) -> Self::Room {
        (Ahead::new(), Ahead::new())
    }

    fn land(&self, device: &mut Device, (image, text): &mut Self::Room) {
        image.land(device, &self.image);
        text.land(device, &self.text);
    }
}

/// What every block of a request reads beside its weights.
#[derive(DeviceSend)]
pub struct Context {
    /// The rotation of each joint row.
    pub rotation: Rotation<Head, Chips, Joint>,
    /// One for the image's keys and the prompt's, zero for the padding after them.
    pub visible: Visible<Spans, Chips>,
    /// How many keys are visible.
    pub keys: KeyCount<Spans, Chips>,
    /// The epsilon every norm adds.
    pub epsilon: HbmTensor<f32, Chips, m![1]>,
}

/// A stream's modulation at one step in one block; a scale holds `1 + scale`.
#[derive(DeviceSend)]
pub struct Modulation {
    pub attention: Shift,
    pub attention_gate: HbmTensor<f32, Chips, m![Single, Hidden]>,
    pub forward: Shift,
    pub forward_gate: HbmTensor<f32, Chips, m![Single, Hidden]>,
}

/// The offset and factor of a norm.
#[derive(DeviceSend)]
pub struct Shift {
    pub shift: HbmTensor<bf16, Chips, m![Hidden]>,
    pub scale: HbmTensor<bf16, Chips, m![Hidden]>,
}

impl Block {
    /// The joint attention of both streams' modulated rows, as each stream's branch over the
    /// chip's rows.
    fn attend<const N: usize>(
        &self,
        device: &mut Device,
        context: &Context,
        (of_image, of_text): (&Modulation, &Modulation),
        (image, text): (&Stream<Image>, &Stream<Text<N>>),
    ) -> (Branch<Image>, Branch<Text<N>>) {
        let weights = &self.attention;
        let epsilon = &context.epsilon;
        let image = (of_image.attention).gathered::<Image>(&mut *device, epsilon, image);
        let text = (of_text.attention).gathered::<Text<N>>(&mut *device, epsilon, text);

        let mut values: Tokens<Spans, HeadPairs<Attended>, Chips> = HbmTensor::new();
        let (image_query, image_key) =
            (weights.image).rows::<Image, 0, { Image::SIZE }>(&mut *device, &image, &mut values);
        // The text's rows repeat to the end of the joint rows, so that every key is finite.
        let (text_query, text_key) = (weights.text)
            .rows::<Text<N>, { Image::SIZE }, { Joint::SIZE }>(&mut *device, &text, &mut values);

        let mut query: Rows<bf16, Joint, Attended> = HbmTensor::new();
        let mut keys: Tokens<Spans, HeadPairs<Attended>, Chips> = HbmTensor::new();
        Prepare::<Attended, Head, Chips, Joint, 0, { Image::SIZE / STRIP }> {
            gains: Gains {
                query: &weights.image_query_gain.weight,
                key: &weights.image_key_gain.weight,
                epsilon,
            },
            rotation: &context.rotation,
            width: PhantomData,
        }
        .forward(
            &mut *device,
            (&image_query, &image_key),
            Before(&weights.image_key_gain.offset),
            (&mut query, &mut keys),
        );
        Prepare::<Attended, Head, Chips, Joint, { Image::SIZE / STRIP }, { TEXT_ROWS / STRIP }> {
            gains: Gains {
                query: &weights.text_query_gain.weight,
                key: &weights.text_key_gain.weight,
                epsilon,
            },
            rotation: &context.rotation,
            width: PhantomData,
        }
        .forward(
            &mut *device,
            (&text_query, &text_key),
            After(&weights.image_key_gain.offset),
            (&mut query, &mut keys),
        );
        // SAFETY: a row is its heads in order, two a pair.
        let query: Queries<Joint, HeadPairs<Attended>, Chips> = unsafe { query.reshape() };
        let mut image: Rows<bf16, Half<Image>, Heads> = HbmTensor::new();
        let mut attended: Queries<Joint, HeadPairs<Attended>, Chips> = HbmTensor::new();
        let following = Following::<N> {
            image: PackedWeight(&weights.image_output.0.weight),
            text: PackedWeight(&weights.text_output.weight),
        };
        let (image_weight, text_weight) = across::attend::<_, _, _, _, _, _, SCALE, N>(
            &mut *device,
            (&query, &keys, &values, (&context.visible, &context.keys)),
            Across {
                whole: &mut image,
                tail: &mut attended,
            },
            &following,
        );
        let image = (weights.image_output.0).landed(&mut *device, image_weight, &image);
        // SAFETY: the inverse of the query's view.
        let attended: Rows<bf16, Joint, Attended> = unsafe { attended.reshape() };
        let mut text: Rows<bf16, Text<N>, Attended> = HbmTensor::new();
        CopyRows::<N>.forward(&mut *device, ((&attended, Image::SIZE), (&mut text, 0)));
        let text = exchange(&mut *device, text);
        let text = (weights.text_output).landed(device, text_weight, &text);
        (image, text)
    }
}

impl FeedForward {
    /// The image's `x + gate * down(gelu(up(norm(x))))`. The first weight of `text`, the
    /// feed-forward that follows, lands while the last one here contracts.
    fn image<const N: usize>(
        &self,
        device: &mut Device,
        (context, modulation): (&Context, &Modulation),
        residual: &Stream<Image>,
        text: &Self,
    ) -> (Stream<Image>, TextWeight<N>) {
        let (up, down) = (&self.up.0, &self.down);
        let mut primed = Primed::<Hidden, Inner, Half<Image>, Chips>::new();
        primed.land::<AtOnce>(&mut *device, &up.weight, 0);
        let rows = (modulation.forward).norm(&mut *device, &context.epsilon, residual);
        let (branch, next) = feed_forward(
            &mut *device,
            primed,
            ((&up.weight, &up.bias), (&down.weight, &down.bias)),
            &rows,
            (
                || TextWeight::<N>::new(),
                |device: &mut Device, next: &mut TextWeight<N>, share| {
                    next.land::<Half<Image>>(device, &text.up.0.weight, share)
                },
            ),
        );
        let sum = gated::Add.forward(device, (residual, &branch, &modulation.forward_gate));
        (sum, next)
    }

    /// The text's, its first weight in data memory.
    fn text<const N: usize>(
        &self,
        device: &mut Device,
        (context, modulation): (&Context, &Modulation),
        residual: &Stream<Text<N>>,
        primed: TextWeight<N>,
    ) -> Stream<Text<N>> {
        let (up, down) = (&self.up.0, &self.down);
        let rows = (modulation.forward).norm(&mut *device, &context.epsilon, residual);
        let branch = split_feed_forward(
            &mut *device,
            primed,
            ((&up.weight, &up.bias), (&down.weight, &down.bias)),
            &rows,
        );
        gated::Add.forward(device, (residual, &branch, &modulation.forward_gate))
    }
}

impl Shift {
    /// `(x - mean) / sqrt(var + epsilon) * scale + shift` per row, rounded once to BF16.
    pub fn norm<R: AxisName>(
        &self,
        device: &mut Device,
        epsilon: &HbmTensor<f32, Chips, m![1]>,
        rows: &Rows<f32, R, Hidden>,
    ) -> Rows<bf16, R, Hidden> {
        LayerNorm::<_, _, EPSILON>::new(&self.scale, &self.shift, epsilon).forward(device, rows)
    }

    /// The same of each chip's half of the rows, every row on both chips.
    fn gathered<R: AxisName>(
        &self,
        device: &mut Device,
        epsilon: &HbmTensor<f32, Chips, m![1]>,
        rows: &Stream<R>,
    ) -> Rows<bf16, R, Hidden> {
        let rows = LayerNorm::<_, _, EPSILON>::new(&self.scale, &self.shift, epsilon)
            .gathered::<_, Half<R>>(device, rows);
        // SAFETY: the halves in chip order, each its rows in order, are the rows of `R` in order.
        unsafe { rows.reshape() }
    }
}

impl<N> Fused<N> {
    /// The query and key rows of the chip's heads. Their values go to keys `FIRST..END`, repeating
    /// to the end.
    fn rows<R: AxisName, const FIRST: usize, const END: usize>(
        &self,
        device: &mut Device,
        rows: &Rows<bf16, R, Hidden>,
        values: &mut Tokens<Spans, HeadPairs<Attended>, Chips>,
    ) -> (Rows<bf16, R, Attended>, Rows<bf16, R, Attended>) {
        let (mut query, mut key) = (HbmTensor::new(), HbmTensor::new());
        let values = ByHead::<Spans, Attended, Chips, FIRST, END>(values);
        let mut parts = Thirds::<Attended, _, _, _>(&mut query, &mut key, values, PhantomData);
        let weight = PackedWeight(&self.weight);
        let mut landed = Ahead::<Hidden, Parts<Attended>, R, Chips>::new();
        landed.land(device, &weight);
        LiveProjection::<Hidden, Parts<Attended>, R, Chips, _, bf16, _>::new(&weight, &self.bias)
            .landed(device, landed, rows, &mut parts);
        (query, key)
    }
}

impl<In: AxisName, Out: AxisName> Packed<In, Out> {
    /// The output features, rounded once to BF16, by the weight in `landed`.
    fn landed<R: AxisName>(
        &self,
        device: &mut Device,
        landed: Ahead<In, Out, R, Chips>,
        rows: &Rows<bf16, R, In>,
    ) -> Rows<bf16, R, Out> {
        let mut output = HbmTensor::new();
        LiveProjection::<In, Out, R, Chips, _, bf16, _>::new(
            &PackedWeight(&self.weight),
            &self.bias,
        )
        .landed(device, landed, rows, &mut WholeUnits(&mut output));
        output
    }
}

impl<In: AxisName, Out: AxisName> Projection<In, Out> {
    /// The output features in FP32.
    fn sums<R: AxisName>(
        &self,
        device: &mut Device,
        rows: &Rows<bf16, R, In>,
    ) -> Rows<f32, R, Out> {
        sums(device, (&self.weight, &self.bias), rows)
    }
}

/// A run of `N` rows.
#[derive(Clone, Debug)]
struct Run<const N: usize>;

impl<const N: usize> AxisName for Run<N> {
    const NAME: Ident = Ident::new("Run");
    const SIZE: usize = N;
}

/// Copies `N` rows from a given row on into another tensor's, from a given row on.
struct CopyRows<const N: usize>;

impl<const N: usize, A: AxisName, B: AxisName, W: AxisName>
    Op<((&Rows<bf16, A, W>, usize), (&mut Rows<bf16, B, W>, usize))> for CopyRows<N>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        ((source, from), (target, to)): (
            (&Rows<bf16, A, W>, usize),
            (&mut Rows<bf16, B, W>, usize),
        ),
    ) {
        type L<const N: usize> = Symbol<Run<N>>;
        let source = source
            .view()
            .tile::<m![A], N, m![A = ({ L<N> }) # A, W]>(from);
        // SAFETY: the tile's rows are the run's in order; only the row axis is renamed.
        let source = unsafe { source.reshape::<Chips, m![{ L<N> } # A, W]>() };
        let target = target
            .view_mut()
            .tile::<m![B], N, m![B = ({ L<N> }) #{!} B, W]>(to);
        // SAFETY: the tile's rows are the run's in order; only the row axis is renamed.
        let target = unsafe { target.reshape::<Chips, m![{ L<N> } #{!} B, W]>() };
        source.to_hbm_view(&mut device.tdma, target);
    }
}

/// `img_in`: latent patches into the image's residual.
#[device(chip = 2)]
pub fn embed_image<R: AxisName>(
    device: &mut Device,
    projection: &Projection<Latent, Hidden>,
    latents: &Rows<bf16, Half<R>, Latent>,
) -> Stream<R> {
    projection.sums(device, latents)
}

/// `txt_in(txt_norm(x))`: the text encoder's rows into the text's residual.
#[device(chip = 2)]
pub fn embed_text<R: AxisName>(
    device: &mut Device,
    gain: &Gain<Caption>,
    projection: &Projection<Caption, Hidden>,
    rows: &Rows<bf16, Half<R>, Caption>,
) -> Stream<R> {
    let norm = RmsNorm::<Caption, EPSILON, Chips, _>::new(Weight::new(&gain.weight));
    let rows = norm.forward(&mut *device, rows);
    projection.sums(device, &rows)
}

/// `proj_out(norm_out(x))`: the image's residual into the velocity of its patches, each row's
/// first `Latent` values.
#[device(chip = 2)]
pub fn readout<R: AxisName>(
    device: &mut Device,
    projection: &Padded<Hidden, Velocity, { Latent::SIZE }>,
    modulation: &Shift,
    epsilon: &HbmTensor<f32, Chips, m![1]>,
    image: &Stream<R>,
) -> Rows<f32, Half<R>, Velocity> {
    let rows = modulation.norm(&mut *device, epsilon, image);
    sums(device, (&projection.weight, &projection.bias), &rows)
}

/// One block over both streams.
#[device(chip = 2)]
pub fn dual_stream<const N: usize>(
    device: &mut Device,
    weights: &Block,
    context: &Context,
    modulation: &(Modulation, Modulation),
    image: &Stream<Image>,
    text: &Stream<Text<N>>,
) -> (Stream<Image>, Stream<Text<N>>) {
    let (of_image, of_text) = modulation;
    let (image_branch, text_branch) =
        weights.attend::<N>(&mut *device, context, (of_image, of_text), (image, text));
    let image = gated::Add.forward(
        &mut *device,
        (image, &image_branch, &of_image.attention_gate),
    );
    let text = gated::Add.forward(&mut *device, (text, &text_branch, &of_text.attention_gate));
    let (of_images, of_texts) = (&weights.image.0, &weights.text.0);
    let (image, primed) = of_images.image::<N>(&mut *device, (context, of_image), &image, of_texts);
    let text = of_texts.text(device, (context, of_text), &text, primed);
    (image, text)
}

/// `weight * x + bias` of each row in FP32.
fn sums<In: AxisName, Out: AxisName, R: AxisName>(
    device: &mut Device,
    (weight, bias): (&Rows<bf16, Out, In>, &HbmTensor<f32, Chips, m![Out]>),
    rows: &Rows<bf16, R, In>,
) -> Rows<f32, R, Out> {
    Unrounded::<In, Out, Chips, _, _>(Affine::new(weight, bias), PhantomData).forward(device, rows)
}

/// Every head of the chip's rows, for the chip's heads of every row.
fn exchange<R: AxisName>(
    device: &mut Device,
    rows: Rows<bf16, R, Attended>,
) -> Rows<bf16, Half<R>, Heads> {
    // SAFETY: the rows of `R` in order are the halves in chip order, each its rows in order.
    let rows: Rows<bf16, Pieces<Half<R>, CHIPS>, Attended> = unsafe { rows.reshape() };
    Exchange::<Placement>::default().forward(device, &rows)
}
