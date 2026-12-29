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
//!   differ. Every key leaves it out ([`KeyGain`]): the image's as they are normalized, the text's
//!   once rotated. An image row's rotation keeps the features concerned.
//! - The attention takes a tile of 4,096 query rows and one of 1,024, so the text's rows repeat
//!   until they fill the second tile. Only their first copy is read back.
//!
//! Source: <https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/models/transformers/transformer_qwenimage.py>

use super::weights::{Block, FeedForward, Fused, Gain, HeadGain, KeyGain, Padded, Projection};
use super::{
    Attended, Attention as Heads, CHIPS, Caption, Chips, EPSILON, HEAD, HEADS, Hidden, Inner,
    Latent, Placement, Velocity,
};
use crate::Op;
use crate::ops::attention::Attention;
use crate::ops::attention::flash::{Head, HeadPairs, KeyCount, Queries, Tokens, Visible};
use crate::ops::attention::full::heads::center::Center;
use crate::ops::attention::full::{Copy as CopyTokens, HeadNorm, Joint as Parts};
use crate::ops::collective::{AllGather, Exchange, Pieces};
use crate::ops::linear::{Affine, Projection as RowProjection, Unrounded, gelu};
use crate::ops::normalization::{LayerNorm, RmsNorm};
use crate::ops::pointwise::gated;
use crate::ops::rotary::{Rotary, Rotation};
use crate::specialize::attention::{Flash, Strategy};
use crate::tensor::axis::Single;
use crate::tensor::form::Weight;
use crate::tensor::parallel::Part;
use crate::tensor::scalar::F32;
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
        let image = of_image.attention.norm(&mut *device, epsilon, image);
        let image = gather::<Image>(&mut *device, &image);
        let text = of_text.attention.norm(&mut *device, epsilon, text);
        let text = gather::<Text<N>>(&mut *device, &text);

        let (image_query, image_key, image_value) = weights.image.rows(&mut *device, &image);
        let (text_query, text_key, text_value) = weights.text.rows(&mut *device, &text);

        let of_image = weights
            .image_query_gain
            .norm(&mut *device, epsilon, &image_query);
        let of_text = weights
            .text_query_gain
            .norm(&mut *device, epsilon, &text_query);
        let query = join::<N>(&mut *device, &of_image, &of_text);

        let of_image = weights
            .image_key_gain
            .norm(&mut *device, epsilon, &image_key);
        let of_text = weights.text_key_gain.norm(&mut *device, epsilon, &text_key);
        let key = join::<N>(&mut *device, &of_image, &of_text);

        let (query, mut key) = Rotary::<Head, Head, bf16, Chips>::new()
            .forward(&mut *device, ((&query, &key), &context.rotation));
        (weights.image_key_gain.center()).add::<{ Image::SIZE }, Joint>(&mut *device, &mut key);

        let value = join::<N>(&mut *device, &image_value, &text_value);

        let tokens = |device: &mut Device, rows: &Rows<bf16, Joint, Attended>| {
            let mut tokens: Tokens<Spans, HeadPairs<Attended>, Chips> = HbmTensor::new();
            CopyTokens::<Spans, { Joint::SIZE }>(PhantomData)
                .forward(device, ((rows, 0), (&mut tokens, 0)));
            tokens
        };
        let (keys, values) = (tokens(&mut *device, &key), tokens(&mut *device, &value));
        // SAFETY: a row is its heads in order, two a pair.
        let query: Queries<Joint, HeadPairs<Attended>, Chips> = unsafe { query.reshape() };
        let attended = Attention::<
            PhantomData<LocalHeads>,
            F32<SCALE>,
            { Strategy::Items },
            { Flash::SinglePass },
        > {
            heads: PhantomData,
            scale: F32,
        }
        .forward(
            &mut *device,
            (&query, &keys, &values, (&context.visible, &context.keys)),
        );
        // SAFETY: the inverse of the query's view.
        let attended: Rows<bf16, Joint, Attended> = unsafe { attended.reshape() };

        let mut image: Rows<bf16, Image, Attended> = HbmTensor::new();
        CopyRows::<{ Image::SIZE }>.forward(&mut *device, ((&attended, 0), (&mut image, 0)));
        let mut text: Rows<bf16, Text<N>, Attended> = HbmTensor::new();
        CopyRows::<N>.forward(&mut *device, ((&attended, Image::SIZE), (&mut text, 0)));
        let image = exchange(&mut *device, image);
        let image = weights.image_output.0.rows(&mut *device, &image);
        let text = exchange(&mut *device, text);
        (image, weights.text_output.rows(device, &text))
    }
}

impl FeedForward {
    /// `x + gate * down(gelu(up(norm(x))))`.
    fn stream<R: AxisName>(
        &self,
        device: &mut Device,
        context: &Context,
        modulation: &Modulation,
        residual: &Stream<R>,
    ) -> Stream<R> {
        let rows = modulation
            .forward
            .norm(&mut *device, &context.epsilon, residual);
        let up = &self.up.0;
        let inner: Rows<bf16, Half<R>, Inner> = gelu(&mut *device, (&up.weight, &up.bias), &rows);
        let branch = self.down.rows(&mut *device, &inner);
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
}

impl HeadGain {
    /// Each head of each row over its root mean square, times the gain.
    fn norm<R: AxisName>(
        &self,
        device: &mut Device,
        epsilon: &HbmTensor<f32, Chips, m![1]>,
        rows: &Rows<bf16, R, Attended>,
    ) -> Rows<bf16, R, Attended> {
        HeadNorm::<Head, Chips, _, _, EPSILON> {
            weight: &self.weight,
            epsilon,
            head: PhantomData,
        }
        .forward(device, rows)
    }
}

impl KeyGain {
    /// [`HeadGain::norm`], without what the keys share.
    fn norm<R: AxisName>(
        &self,
        device: &mut Device,
        epsilon: &HbmTensor<f32, Chips, m![1]>,
        rows: &Rows<bf16, R, Attended>,
    ) -> Rows<bf16, R, Attended> {
        let norm = HeadNorm::<Head, Chips, _, _, EPSILON> {
            weight: &self.weight,
            epsilon,
            head: PhantomData,
        };
        self.center().normalized(device, &norm, rows)
    }

    fn center(&self) -> Center<'_, Head, Attended, Chips> {
        Center {
            offset: &self.offset,
            head: PhantomData,
        }
    }
}

impl<N> Fused<N> {
    /// The query, key and value rows of the chip's heads.
    fn rows<R: AxisName>(
        &self,
        device: &mut Device,
        rows: &Rows<bf16, R, Hidden>,
    ) -> (
        Rows<bf16, R, Attended>,
        Rows<bf16, R, Attended>,
        Rows<bf16, R, Attended>,
    ) {
        let (mut query, mut key, mut value) =
            (HbmTensor::new(), HbmTensor::new(), HbmTensor::new());
        RowProjection::<Hidden, Parts<Attended>, R, Chips, _>::new(&self.weight, &self.bias)
            .forward(device, (rows, (&mut query, &mut key, &mut value)));
        (query, key, value)
    }
}

impl<In: AxisName, Out: AxisName> Projection<In, Out> {
    /// The output features, rounded once to BF16.
    fn rows<R: AxisName>(
        &self,
        device: &mut Device,
        rows: &Rows<bf16, R, In>,
    ) -> Rows<bf16, R, Out> {
        Affine::new(&self.weight, &self.bias).forward(device, rows)
    }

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
    (
        weights
            .image
            .0
            .stream(&mut *device, context, of_image, &image),
        weights.text.0.stream(device, context, of_text, &text),
    )
}

/// `weight * x + bias` of each row in FP32.
fn sums<In: AxisName, Out: AxisName, R: AxisName>(
    device: &mut Device,
    (weight, bias): (&Rows<bf16, Out, In>, &HbmTensor<f32, Chips, m![Out]>),
    rows: &Rows<bf16, R, In>,
) -> Rows<f32, R, Out> {
    Unrounded::<In, Out, Chips, _, _>(Affine::new(weight, bias), PhantomData).forward(device, rows)
}

/// Every row of `R` on both chips.
fn gather<R: AxisName>(
    device: &mut Device,
    rows: &Rows<bf16, Half<R>, Hidden>,
) -> Rows<bf16, R, Hidden> {
    let rows: Rows<bf16, Pieces<Half<R>, CHIPS>, Hidden> =
        AllGather::<Placement>::default().forward(device, rows);
    // SAFETY: the halves in chip order, each its rows in order, are the rows of `R` in order.
    unsafe { rows.reshape() }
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

/// The image's rows, then the text's, repeated to the end.
fn join<const N: usize>(
    device: &mut Device,
    image: &Rows<bf16, Image, Attended>,
    text: &Rows<bf16, Text<N>, Attended>,
) -> Rows<bf16, Joint, Attended> {
    let mut joint = HbmTensor::new();
    CopyRows::<{ Image::SIZE }>.forward(&mut *device, ((image, 0), (&mut joint, 0)));
    for copy in 0..TEXT_ROWS / N {
        CopyRows::<N>.forward(
            &mut *device,
            ((text, 0), (&mut joint, Image::SIZE + copy * N)),
        );
    }
    joint
}
