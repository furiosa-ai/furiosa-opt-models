//! FLUX.1's transformer on one chip in BF16, block by block: the weight trees under diffusers'
//! names and the passes of a step over them.
//!
//! - Text rows (`T`) come before image rows (`I`) wherever the two streams meet; the joint rows of
//!   a single-stream block, and the joint query, key and value rows of every attention, are
//!   `Sum<T, I>`.
//! - A block's modulation is a table of BF16 rows of the hidden width: shift, scale and gate of
//!   the attention branch, then of the feed-forward branch (paired blocks); shift, scale and gate
//!   (joint blocks); scale, then shift (the output norm).
//! - Each adaptive norm is a LayerNorm whose gain is `1 + scale` and whose bias is `shift`, so the
//!   norm and its modulation round once.
//! - FLUX rotates adjacent feature pairs. The query and key projections and their head norms load
//!   with each head's features reordered, even ones first, so the half-split rotation of
//!   [`Rotary`] rotates the checkpoint's pairs; attention scores do not depend on the order.
//!
//! Source: diffusers `src/diffusers/models/transformers/transformer_flux.py` (v0.40.0).

use crate::Op;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::attention::full::{HeadNorm, PackInputs, PackKeys, PackPlan};
use crate::ops::attention::geometry;
use crate::ops::attention::{Attention, flash};
use crate::ops::index::packed::{self, Span};
use crate::ops::index::sequence::Sum;
use crate::ops::linear::{Affine, rows};
use crate::ops::normalization::LayerNorm;
use crate::ops::normalization::adaptive::blocks::Block;
use crate::ops::pointwise::activation::Silu;
use crate::ops::pointwise::add::Add;
use crate::ops::pointwise::gated;
use crate::ops::rotary::{Rotary, Rotation};
use crate::specialize::attention::{Flash, Strategy};
use crate::tensor::form::grouped;
use crate::tensor::live::Live;
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
use safetensors::Dtype;
use std::marker::PhantomData;

axis!(
    /// Hidden features: `num_attention_heads * attention_head_dim`.
    Hidden = 3072
);
axis!(
    /// Feed-forward features: four times the hidden width.
    Expanded = 12288
);
axis!(
    /// A joint block's attention and feed-forward features, joined before its output projection.
    Fused = 15360
);
axis!(
    /// Outputs of a projection from the hidden width back to it: a projection's input and output
    /// axes must differ, so its outputs are renamed hidden features only once projected.
    Projected = 3072
);
axis!(
    /// Query rows attention reads: the joint rows, then rows of no query up to a 4,096-row tile and
    /// a 1,024-row tail, which the kernel attends without repeating rows of the tile before.
    Queried = 5120
);
axis!(
    /// A stream's query, key and value features, projected at once.
    Triple = 9216
);
axis!(
    /// Features of a packed latent row: 16 channels of a 2 by 2 patch.
    Latent = 64
);
axis!(
    /// The output projection's outputs: the latent features, then zeros, as a row projection
    /// computes no fewer than 128.
    Widened = 128
);
axis!(
    /// Features of a T5 encoder row.
    Encoded = 4096
);
axis!(
    /// Features of a sinusoidal embedding of a timestep or guidance scale.
    Frequencies = 256
);
axis!(
    /// Features of CLIP's pooled prompt embedding.
    Pooled = 768
);
axis!(
    /// Key spans of 2,048 the joint rows fill.
    KeySpans = 3
);
axis!(
    /// Heads of the hidden width.
    Heads = 24
);
axis!(
    /// Rows a modulation projects: the projection's least row tile, every row the conditioning.
    Batch = 128
);
/// Rows of a modulation table.
pub type Group = packed::Group;

/// Rows of a stream or of the joint sequence.
pub type Rows<R, W = Hidden> = HbmTensor<bf16, m![1], m![R, W]>;
/// One modulation row per chunk, six rows.
pub type Table = packed::Table<Hidden>;
/// One hidden-width vector.
pub type Vector<D = bf16> = HbmTensor<D, m![1], m![Hidden]>;
/// The joint rotation of text then image rows.
pub type Rotations<R> = Rotation<flash::Head, m![1], R>;
/// Keys and values head-major in spans of 2,048, the joint rows a prefix of them.
pub type Keys<S> = flash::Tokens<S, flash::HeadPairs<Hidden>, m![1]>;

/// BF16 `[Out, In]` coefficients with an FP32 bias, under `weight` and `bias`.
pub type Dense<I, O, X = Hbm> =
    Affine<<X as Memory>::Tensor<bf16, m![1], m![O, I]>, <X as Memory>::Tensor<f32, m![1], m![O]>>;

/// A projection from the hidden width back to it.
pub type Square<X = Hbm> = Dense<Hidden, Projected, X>;

/// BF16 coefficients K-grouped as the 256-row projection lands them, with an FP32 bias: a pass's
/// slab arrives in long runs, which a projection over the joint rows waits for once.
pub type GroupedDense<I, O, X = Hbm> = Affine<
    grouped::Grouped<I, O, m![1], <X as Memory>::Tensor<bf16, m![1], grouped::Layout<I, O>>>,
    <X as Memory>::Tensor<f32, m![1], m![O]>,
>;

/// The feed-forward branch: `net.0.proj`, tanh-approximated GELU, `net.2`.
#[derive(DeviceSend, Load)]
pub struct FeedForward<X: Memory = Hbm> {
    #[load(rename = "net.0.proj")]
    pub up: GroupedDense<Hidden, Expanded, X>,
    #[load(rename = "net.2")]
    pub down: GroupedDense<Expanded, Hidden, X>,
}

/// A query or key head norm's gain, reordered as its projection, with FLUX's epsilon.
#[derive(DeviceSend, Load)]
#[load(tree)]
pub struct Norm<X: Memory = Hbm>(
    pub  HeadNorm<
        flash::Head,
        m![1],
        <X as Memory>::Tensor<f32, m![1], m![{ Symbol<flash::Head> }]>,
        <X as Memory>::Tensor<f32, m![1], m![1]>,
        EPSILON,
    >,
);

/// A stream's query, key and value projections as one, the query's and key's head features
/// reordered even ones first, and the query and key head norms: under the image stream's names,
/// or the added (text) ones when `ADDED`.
#[derive(DeviceSend)]
pub struct Stream<X: Memory = Hbm, const ADDED: bool = false> {
    pub qkv: GroupedDense<Hidden, Triple, X>,
    pub query_norm: Norm<X>,
    pub key_norm: Norm<X>,
}

/// The image stream's projections, and a joint block's.
pub type Projections<X = Hbm> = Stream<X, false>;
/// The text stream's projections of a paired block.
pub type Added<X = Hbm> = Stream<X, true>;

/// Joint attention of a paired block: each stream's projections and output projection.
#[derive(DeviceSend, Load)]
pub struct PairedAttention<X: Memory = Hbm> {
    #[load(rename = "")]
    pub image: Projections<X>,
    #[load(rename = "")]
    pub text: Added<X>,
    #[load(rename = "to_out.0")]
    pub image_out: GroupedDense<Hidden, Projected, X>,
    #[load(rename = "to_add_out")]
    pub text_out: GroupedDense<Hidden, Projected, X>,
}

/// The modulation projection of an adaptive norm, `linear`, of the SiLU of the conditioning:
/// `N` chunks of the hidden width.
#[derive(DeviceSend, Load)]
pub struct Modulation<const N: usize, X: Memory = Hbm> {
    pub linear: Dense<Hidden, Chunked<N>, X>,
}

/// `N` chunks of the hidden width, one modulation projection's outputs.
#[derive(Clone, Debug)]
pub struct Chunked<const N: usize>;

impl<const N: usize> AxisName for Chunked<N> {
    const NAME: Ident = Ident::new("Chunked");
    const SIZE: usize = N * Hidden::SIZE;
}

/// `N` rows of a modulation table.
#[derive(Clone, Debug)]
pub struct Chunks<const N: usize>;

impl<const N: usize> AxisName for Chunks<N> {
    const NAME: Ident = Ident::new("Chunks");
    const SIZE: usize = {
        assert!(N <= 6);
        N
    };
}

/// A paired block: text and image streams with their own weights, meeting in joint attention.
#[derive(DeviceSend, Load)]
pub struct Paired<X: Memory = Hbm> {
    pub norm1: Modulation<6, X>,
    pub norm1_context: Modulation<6, X>,
    pub attn: PairedAttention<X>,
    pub ff: FeedForward<X>,
    pub ff_context: FeedForward<X>,
}

/// A joint block: one stream of text then image rows, attention and feed-forward in parallel.
#[derive(DeviceSend, Load)]
pub struct Joint<X: Memory = Hbm> {
    pub norm: Modulation<3, X>,
    #[load(rename = "attn")]
    pub attention: Projections<X>,
    pub proj_mlp: GroupedDense<Hidden, Expanded, X>,
    pub proj_out: GroupedDense<Fused, Hidden, X>,
}

/// Epsilon of every FLUX norm, as FP32 bits.
pub const EPSILON: usize = 1e-6_f32.to_bits() as usize;
/// `1 / sqrt(128)`, the score multiplier of FLUX's heads.
pub const SCALE: usize = geometry::scale(flash::Head::SIZE);

/// The attention of FLUX: every query row over every joint key, scores scaled by `SCALE`.
pub type Attend =
    Attention<PhantomData<Heads>, F32<SCALE>, { Strategy::Items }, { Flash::SinglePass }>;

/// What every block of a step reads beside its weights: the joint rotation, key visibility and
/// packing, a ones vector and the norms' epsilon.
#[derive(DeviceSend)]
pub struct Step<R: AxisName, S: AxisName> {
    pub rotation: Rotations<R>,
    pub visible: flash::Visible<S, m![1]>,
    pub keys: PackInputs<R, S, m![1], 1, { flash::MULTI_SPAN_MIN_KEYS }>,
    pub ones: Vector,
    pub epsilon: HbmTensor<f32, m![1], m![1]>,
}

impl<R: AxisName, S: AxisName> Step<R, S> {
    /// Upload a step's operands for joint rows with `positions` (stream, row, column) each.
    pub async fn upload(
        device: &mut Device,
        positions: &[[f32; 3]],
        theta: f32,
    ) -> std::io::Result<Self> {
        let invalid = |reason: &str| std::io::Error::new(std::io::ErrorKind::InvalidInput, reason);
        if positions.len() != R::SIZE {
            return Err(invalid("one position for every joint row"));
        }
        let (low, high) = rotation_tables(positions, theta);
        let table = async |device: &mut Device, values: Vec<bf16>| {
            HostTensor::<bf16, m![R, { Symbol<flash::Head> }]>::from_vec(values)
                .to_hbm::<m![1], m![R, { Symbol<flash::Head> }]>(&mut device.pdma)
                .await
                .map_err(std::io::Error::other)
        };
        let rotation = Rotation {
            low: table(device, low).await?,
            high: table(device, high).await?,
        };
        let keys = S::SIZE * flash::Span::SIZE;
        let visible = (0..keys)
            .map(|key| bf16::from_f32(if key < R::SIZE { 1.0 } else { 0.0 }))
            .collect::<Vec<_>>();
        let visible = HostTensor::<bf16, m![S, { Symbol<flash::Span> }]>::from_vec(visible)
            .to_hbm(&mut device.pdma)
            .await
            .map_err(std::io::Error::other)?;
        let plan = PackPlan::<R, S, 1>::try_from_runs(0..R::SIZE, [(0..R::SIZE, 0..R::SIZE)])?;
        let keys = PackInputs::upload(device, &plan).await?;
        let ones =
            HostTensor::<bf16, m![Hidden]>::from_vec(vec![bf16::from_f32(1.0); Hidden::SIZE])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(std::io::Error::other)?;
        let epsilon = HostTensor::<f32, m![1]>::from_vec(vec![1e-6_f32])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(std::io::Error::other)?;
        Ok(Self {
            rotation,
            visible,
            keys,
            ones,
            epsilon,
        })
    }
}

/// Features of a head that the stream, row and column coordinates rotate: `axes_dims_rope`.
pub const AXES: [usize; 3] = [16, 56, 56];

// # Passes

/// Text rows: the padded T5 sequence.
pub type Text = Span<512, 512>;
/// Image rows: a 64 by 64 grid of packed 2 by 2 latent patches, a 1024 by 1024 image.
pub type Image = Span<4096, 4096>;
/// Text rows, then image rows.
pub type Sequence = Sum<Text, Image>;
/// The step operands of the joint sequence.
pub type Operands = Step<Sequence, KeySpans>;
/// A step's conditioning, `temb`, in BF16, in every row of the batch a modulation projects.
pub type Conditioning = Rows<Batch>;

/// Every batch row's modulation outputs: with a conditioning row per step, every step's at once.
pub type Packed<const N: usize> = Rows<Batch, Chunked<N>>;

/// Every batch row's sinusoids of the timestep and guidance scale (each times 1,000) and CLIP's
/// pooled embedding: what the conditioning embeds.
pub type Timing<'a> = (
    &'a Rows<Batch, Frequencies>,
    &'a Rows<Batch, Frequencies>,
    &'a Rows<Batch, Pooled>,
);

/// Batch row `at` of a [`Packed`], its chunks in order.
pub type StepRow<'a, const N: usize> =
    HbmTensorView<'a, bf16, m![1], m![Batch = 1 # Batch, { Symbol<Chunks<N>> }, Hidden]>;

/// A window of 32 rows of expanded features, half a cluster's rows a slice.
type GeluTile<D, R> =
    DmTensor<D, m![1], m![R % 32 / 16], m![R % 16, Expanded / 768], m![Expanded % 768]>;

/// One modulation's table of every batch row: with a conditioning row per step, element `s` is
/// step `s`'s. A step's launch takes a one-element [`Slice::pick`] of it and reads element 0.
pub type Tables = Slice<Table>;

impl<const N: usize> Modulation<N> {
    /// The table of `silu(temb) · W + b`, its first `N` rows the chunks, in order.
    pub fn forward(&self, device: &mut Device, conditioning: &Conditioning) -> Table {
        let packed = self.packed(&mut *device, conditioning);
        table(device, step_table(&packed, 0))
    }

    /// `silu(temb) · W + b` of every batch row.
    pub fn packed(&self, device: &mut Device, conditioning: &Conditioning) -> Packed<N> {
        let activated = Silu.forward(&mut *device, conditioning);
        self.linear.forward(device, &activated)
    }
}

/// `up`, the tanh-approximated GELU, then `down`.
impl FeedForward {
    pub fn forward<R: AxisName>(&self, device: &mut Device, rows: &Rows<R>) -> Rows<R> {
        let expanded: Rows<R, Expanded> = project_grouped(&mut *device, &self.up, rows);
        let activated = gelu(&mut *device, &expanded);
        project_grouped(device, &self.down, &activated)
    }
}

impl Paired {
    /// The text and image rows after this block, its modulation from `conditioning`.
    pub fn forward(
        &self,
        device: &mut Device,
        step: &Operands,
        (image_table, text_table): (&Table, &Table),
        (text, image): (&Rows<Text>, &Rows<Image>),
    ) -> (Rows<Text>, Rows<Image>) {
        let image_normed = modulate(&mut *device, step, (image_table, 0, 1), image);
        let text_normed = modulate(&mut *device, step, (text_table, 0, 1), text);
        let a = &self.attn;
        let (iq, ik, iv) = project(&mut *device, &a.image, &image_normed);
        let (tq, tk, tv) = project(&mut *device, &a.text, &text_normed);
        let joined = |device: &mut Device, text: &Rows<Text>, image: &Rows<Image>| {
            let mut sequence: Rows<Sequence> = HbmTensor::new();
            place(&mut *device, text, &mut sequence, 0);
            place(device, image, &mut sequence, Text::SIZE);
            sequence
        };
        let query = joined(&mut *device, &tq, &iq);
        let key = joined(&mut *device, &tk, &ik);
        let value = joined(&mut *device, &tv, &iv);
        let all = Live::<(), Sequence>::all();
        let (mut q, mut k): (Rows<Queried>, Rows<Sequence>) = (HbmTensor::new(), HbmTensor::new());
        // Each stream's rows normalized by its own norms.
        let text_span = (
            all.subrange(0, Text::SIZE),
            (&a.text.query_norm, &a.text.key_norm),
        );
        rotated(
            &mut *device,
            step,
            (&query, &key),
            text_span,
            (&mut q, &mut k),
        );
        let image_span = (
            all.subrange(Text::SIZE, Image::SIZE),
            (&a.image.query_norm, &a.image.key_norm),
        );
        rotated(
            &mut *device,
            step,
            (&query, &key),
            image_span,
            (&mut q, &mut k),
        );
        let attended = attend(&mut *device, step, (q, &k, &value));
        // SAFETY: the attended rows are only read from here on.
        let text_attended: Rows<Text> = unsafe { rows_at(&attended, 0) };
        let image_attended: Rows<Image> = unsafe { rows_at(&attended, Text::SIZE) };
        let image_branch = renamed(project_grouped(&mut *device, &a.image_out, &image_attended));
        let text_branch = renamed(project_grouped(&mut *device, &a.text_out, &text_attended));
        let image = gated::<_, 2>(&mut *device, image_table, (image, &image_branch));
        let text = gated::<_, 2>(&mut *device, text_table, (text, &text_branch));
        let image_normed = modulate(&mut *device, step, (image_table, 3, 4), &image);
        let text_normed = modulate(&mut *device, step, (text_table, 3, 4), &text);
        let image_branch = self.ff.forward(&mut *device, &image_normed);
        let text_branch = self.ff_context.forward(&mut *device, &text_normed);
        let image = gated::<_, 5>(&mut *device, image_table, (&image, &image_branch));
        let text = gated::<_, 5>(device, text_table, (&text, &text_branch));
        (text, image)
    }
}

impl Joint {
    /// The joint rows after this block, its modulation from `conditioning`.
    pub fn forward(
        &self,
        device: &mut Device,
        step: &Operands,
        table: &Table,
        rows: &Rows<Sequence>,
    ) -> Rows<Sequence> {
        let normed = modulate(&mut *device, step, (table, 0, 1), rows);
        let a = &self.attention;
        let (query, key, value) = project(&mut *device, a, &normed);
        let (mut q, mut k): (Rows<Queried>, Rows<Sequence>) = (HbmTensor::new(), HbmTensor::new());
        let span = (Live::all(), (&a.query_norm, &a.key_norm));
        rotated(&mut *device, step, (&query, &key), span, (&mut q, &mut k));
        let attended = attend(&mut *device, step, (q, &k, &value));
        let expanded: Rows<Sequence, Expanded> =
            project_grouped(&mut *device, &self.proj_mlp, &normed);
        let mut fused: Rows<Sequence, Fused> = HbmTensor::new();
        attended_fused(&mut *device, &attended, &mut fused);
        gelu_fused(&mut *device, &expanded, &mut fused);
        let branch = project_grouped(&mut *device, &self.proj_out, &fused);
        gated::<_, 2>(device, table, (rows, &branch))
    }
}

/// A two-layer embedding: `linear_1`, SiLU, `linear_2`.
#[derive(DeviceSend, Load)]
pub struct Embedder<I: AxisName, X: Memory = Hbm> {
    pub linear_1: Dense<I, Hidden, X>,
    pub linear_2: Square<X>,
}

impl<I: AxisName> Embedder<I> {
    fn forward(&self, device: &mut Device, rows: &Rows<Batch, I>) -> Rows<Batch> {
        let hidden = self.linear_1.forward(&mut *device, rows);
        let activated = Silu.forward(&mut *device, &hidden);
        square(device, &self.linear_2, &activated)
    }
}

/// The conditioning embedding: the timestep's, the guidance scale's and the pooled prompt's, summed.
#[derive(DeviceSend, Load)]
pub struct TimeTextEmbed<X: Memory = Hbm> {
    pub timestep_embedder: Embedder<Frequencies, X>,
    pub guidance_embedder: Embedder<Frequencies, X>,
    pub text_embedder: Embedder<Pooled, X>,
}

/// The input projections: latent rows, T5 rows and the conditioning into the hidden width.
#[derive(DeviceSend, Load)]
pub struct Embeddings<X: Memory = Hbm> {
    pub x_embedder: Dense<Latent, Hidden, X>,
    pub context_embedder: Dense<Encoded, Hidden, X>,
    pub time_text_embed: TimeTextEmbed<X>,
}

/// A step's inputs to the embeddings: packed latent rows, T5 rows, and in every batch row the
/// sinusoids of the timestep and guidance scale (each times 1,000) and CLIP's pooled embedding.
pub type Embedded<'a> = (
    &'a Rows<Image, Latent>,
    &'a Rows<Text, Encoded>,
    &'a Rows<Batch, Frequencies>,
    &'a Rows<Batch, Frequencies>,
    &'a Rows<Batch, Pooled>,
);

impl Embeddings {
    /// The text rows, the image rows and the step's conditioning.
    pub fn forward(
        &self,
        device: &mut Device,
        (latents, encoded, timestep, guidance, pooled): Embedded<'_>,
    ) -> (Rows<Text>, Rows<Image>, Conditioning) {
        let image = self.x_embedder.forward(&mut *device, latents);
        let text = self.context_embedder.forward(&mut *device, encoded);
        let conditioning = self
            .time_text_embed
            .forward(device, (timestep, guidance, pooled));
        (text, image, conditioning)
    }
}

impl TimeTextEmbed {
    /// The conditioning of every batch row: its timestep's, guidance scale's and pooled prompt's
    /// embeddings, summed.
    pub fn forward(
        &self,
        device: &mut Device,
        (timestep, guidance, pooled): Timing<'_>,
    ) -> Conditioning {
        let timestep = self.timestep_embedder.forward(&mut *device, timestep);
        let guidance = self.guidance_embedder.forward(&mut *device, guidance);
        let pooled = self.text_embedder.forward(&mut *device, pooled);
        let conditioning = Add.forward(&mut *device, (&timestep, &guidance));
        Add.forward(device, (&conditioning, &pooled))
    }
}

/// The text rows, then the image rows: the joint blocks' sequence.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Join;

impl Join {
    pub fn forward(
        &self,
        device: &mut Device,
        (text, image): (&Rows<Text>, &Rows<Image>),
    ) -> Rows<Sequence> {
        let mut sequence: Rows<Sequence> = HbmTensor::new();
        place(&mut *device, text, &mut sequence, 0);
        place(device, image, &mut sequence, Text::SIZE);
        sequence
    }
}

/// The output projection to latent features, its outputs widened with zeros to [`Widened`].
#[derive(DeviceSend, Load)]
#[load(tree)]
pub struct Widen<X: Memory = Hbm>(pub Dense<Hidden, Widened, X>);

/// The output: the image rows normed by `norm_out` (scale, then shift) and projected to latents.
#[derive(DeviceSend, Load)]
pub struct Output<X: Memory = Hbm> {
    pub norm_out: Modulation<2, X>,
    pub proj_out: Widen<X>,
}

impl Output {
    /// The velocity of every packed latent row.
    pub fn forward(
        &self,
        device: &mut Device,
        step: &Operands,
        table: &Table,
        sequence: &Rows<Sequence>,
    ) -> Rows<Image, Latent> {
        let image: Rows<Image> = take(&mut *device, sequence, Text::SIZE);
        let normed = modulate(&mut *device, step, (table, 1, 0), &image);
        let widened: Rows<Image, Widened> = self.proj_out.0.forward(&mut *device, &normed);
        let source = widened
            .view()
            .tile::<m![Widened], { Latent::SIZE }, m![Image, Widened = Latent # Widened]>(0);
        // SAFETY: the tile is every row's latent features; only the axis is renamed.
        let source = unsafe { source.reshape::<m![1], m![Image, Latent # Widened]>() };
        let mut velocity: Rows<Image, Latent> = HbmTensor::new();
        source.to_hbm_view(&mut device.tdma, velocity.view_mut());
        velocity
    }
}

/// The blocks run as modules of the engine's entry: the step's operands and conditioning the env.
impl<I, X: Memory> !Op<I> for Paired<X> {}
impl<I, X: Memory> !Op<I> for Joint<X> {}
impl<I, X: Memory> !Op<I> for Embeddings<X> {}
impl<I> !Op<I> for Join {}
impl<I, X: Memory> !Op<I> for Output<X> {}
impl<I, X: Memory> !Op<I> for TimeTextEmbed<X> {}

impl<'i> crate::Module<Embedded<'i>, (), &mut ()> for Embeddings {
    type Output = (Rows<Text>, Rows<Image>, Conditioning);

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        _: &mut (),
        inputs: Embedded<'i>,
    ) -> Self::Output {
        Embeddings::forward(self, device, inputs)
    }
}

/// The image rows alone, for a step whose text rows and modulations are computed ahead.
impl<'i> crate::Module<&'i Rows<Image, Latent>, (), &mut ()> for Embeddings {
    type Output = Rows<Image>;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        _: &mut (),
        latents: &'i Rows<Image, Latent>,
    ) -> Self::Output {
        Op::forward(&self.x_embedder, device, latents)
    }
}

/// The text rows alone: the same at every step of a generation.
impl<'i> crate::Module<&'i Rows<Text, Encoded>, (), &mut ()> for Embeddings {
    type Output = Rows<Text>;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        _: &mut (),
        encoded: &'i Rows<Text, Encoded>,
    ) -> Self::Output {
        Op::forward(&self.context_embedder, device, encoded)
    }
}

impl<'i> crate::Module<(&'i Rows<Text>, &'i Rows<Image>), (), &mut ()> for Join {
    type Output = Rows<Sequence>;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        _: &mut (),
        rows: (&'i Rows<Text>, &'i Rows<Image>),
    ) -> Self::Output {
        Join::forward(self, device, rows)
    }
}

impl<'i, 'e> crate::Module<&'i Rows<Sequence>, (&'e Operands, &'e Conditioning), &mut ()>
    for Output
{
    type Output = Rows<Image, Latent>;

    fn forward(
        &self,
        device: &mut Device,
        (step, conditioning): (&'e Operands, &'e Conditioning),
        _: &mut (),
        rows: &'i Rows<Sequence>,
    ) -> Self::Output {
        let table = self.norm_out.forward(&mut *device, conditioning);
        Output::forward(self, device, step, &table, rows)
    }
}

/// The output with its step's modulation computed ahead, element 0 of `tables`.
impl<'i, 'e> crate::Module<&'i Rows<Sequence>, (&'e Operands, &'e Tables), &mut ()> for Output {
    type Output = Rows<Image, Latent>;

    fn forward(
        &self,
        device: &mut Device,
        (step, tables): (&'e Operands, &'e Tables),
        _: &mut (),
        rows: &'i Rows<Sequence>,
    ) -> Self::Output {
        Output::forward(self, device, step, &tables[0], rows)
    }
}

impl<'i, 'e>
    crate::Module<(&'i Rows<Text>, &'i Rows<Image>), (&'e Operands, &'e Conditioning), &mut ()>
    for Paired
{
    type Output = (Rows<Text>, Rows<Image>);

    fn forward(
        &self,
        device: &mut Device,
        (step, conditioning): (&'e Operands, &'e Conditioning),
        _: &mut (),
        rows: (&'i Rows<Text>, &'i Rows<Image>),
    ) -> Self::Output {
        let image_table = self.norm1.forward(&mut *device, conditioning);
        let text_table = self.norm1_context.forward(&mut *device, conditioning);
        Paired::forward(self, device, step, (&image_table, &text_table), rows)
    }
}

/// A paired block with its step's image and text modulations computed ahead, element 0 of each.
impl<'i, 'e>
    crate::Module<
        (&'i Rows<Text>, &'i Rows<Image>),
        (&'e Operands, (&'e Tables, &'e Tables)),
        &mut (),
    > for Paired
{
    type Output = (Rows<Text>, Rows<Image>);

    fn forward(
        &self,
        device: &mut Device,
        (step, (image, text)): (&'e Operands, (&'e Tables, &'e Tables)),
        _: &mut (),
        rows: (&'i Rows<Text>, &'i Rows<Image>),
    ) -> Self::Output {
        Paired::forward(self, device, step, (&image[0], &text[0]), rows)
    }
}

impl<'i, 'e> crate::Module<&'i Rows<Sequence>, (&'e Operands, &'e Conditioning), &mut ()>
    for Joint
{
    type Output = Rows<Sequence>;

    fn forward(
        &self,
        device: &mut Device,
        (step, conditioning): (&'e Operands, &'e Conditioning),
        _: &mut (),
        rows: &'i Rows<Sequence>,
    ) -> Self::Output {
        let table = self.norm.forward(&mut *device, conditioning);
        Joint::forward(self, device, step, &table, rows)
    }
}

/// A joint block with its step's modulation computed ahead, element 0 of `tables`.
impl<'i, 'e> crate::Module<&'i Rows<Sequence>, (&'e Operands, &'e Tables), &mut ()> for Joint {
    type Output = Rows<Sequence>;

    fn forward(
        &self,
        device: &mut Device,
        (step, tables): (&'e Operands, &'e Tables),
        _: &mut (),
        rows: &'i Rows<Sequence>,
    ) -> Self::Output {
        Joint::forward(self, device, step, &tables[0], rows)
    }
}

/// The conditioning of every batch row: with a timestep per row, a generation's every step.
impl<'i> crate::Module<Timing<'i>, (), &mut ()> for TimeTextEmbed {
    type Output = Conditioning;

    fn forward(&self, device: &mut Device, _: (), _: &mut (), inputs: Timing<'i>) -> Conditioning {
        TimeTextEmbed::forward(self, device, inputs)
    }
}

// # Loading

impl<'a, const ADDED: bool> Load<&'a Checkpoint> for Stream<Hbm, ADDED> {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let names = if ADDED {
            [
                "add_q_proj",
                "add_k_proj",
                "add_v_proj",
                "norm_added_q",
                "norm_added_k",
            ]
        } else {
            ["to_q", "to_k", "to_v", "norm_q", "norm_k"]
        };
        context.checkpoint(from, |cx| {
            let width = Hidden::SIZE;
            let (mut weight, mut bias) = (Vec::new(), Vec::new());
            for (part, name) in names[..3].iter().enumerate() {
                let (w, b) = cx.field(name, name, |cx| {
                    let w = cx.field("weight", "weight", |cx| read(from, cx, &[width, width]))?;
                    let b = cx.field("bias", "bias", |cx| read(from, cx, &[width]))?;
                    Ok::<_, LoadError>((w, b))
                })?;
                // The query's and key's head features split into halves, as the rotation pairs them.
                let (w, b) = if part < 2 {
                    (reordered(&w, width), reordered(&b, 1))
                } else {
                    (w, b)
                };
                weight.extend(w.into_iter().map(bf16::from_f32));
                bias.extend(b);
            }
            let qkv = cx.field("qkv", "", |cx| {
                let weight = cx.field("weight", "", |cx| {
                    Load::load(cx, HostTensor::<bf16, m![Triple, Hidden]>::from_vec(weight))
                })?;
                let bias = cx.field("bias", "", |cx| {
                    Load::load(cx, HostTensor::<f32, m![Triple]>::from_vec(bias))
                })?;
                Ok::<_, LoadError>(Affine::new(weight, bias))
            })?;
            let query_norm = cx.field("query_norm", names[3], |cx| Load::load(cx, from))?;
            let key_norm = cx.field("key_norm", names[4], |cx| Load::load(cx, from))?;
            Ok(Self {
                qkv,
                query_norm,
                key_norm,
            })
        })
    }
}

impl<'a> Load<&'a Checkpoint> for Widen<Hbm> {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let (width, latent) = (Hidden::SIZE, Latent::SIZE);
            let mut weight = cx.field("weight", "weight", |cx| read(from, cx, &[latent, width]))?;
            let mut bias = cx.field("bias", "bias", |cx| read(from, cx, &[latent]))?;
            weight.resize(Widened::SIZE * width, 0.0);
            bias.resize(Widened::SIZE, 0.0);
            let weight: Vec<bf16> = weight.into_iter().map(bf16::from_f32).collect();
            let weight = cx.field("weight", "", |cx| {
                Load::load(
                    cx,
                    HostTensor::<bf16, m![Widened, Hidden]>::from_vec(weight),
                )
            })?;
            let bias = cx.field("bias", "", |cx| {
                Load::load(cx, HostTensor::<f32, m![Widened]>::from_vec(bias))
            })?;
            Ok(Self(Affine::new(weight, bias)))
        })
    }
}

impl<'a> Load<&'a Checkpoint> for Norm<Hbm> {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let head = flash::Head::SIZE;
            let weight = cx.field("weight", "weight", |cx| read(from, cx, &[head]))?;
            let weight = cx.field("weight", "", |cx| {
                Load::load(
                    cx,
                    HostTensor::<f32, m![{ Symbol<flash::Head> }]>::from_vec(reordered(&weight, 1)),
                )
            })?;
            let epsilon = cx.field("epsilon", "", |cx| {
                Load::load(cx, F32::<EPSILON>::host::<m![1], m![1]>())
            })?;
            Ok(Self(HeadNorm {
                weight,
                epsilon,
                head: PhantomData,
            }))
        })
    }
}

/// Row `index` of `table`, copied.
fn row(table: &Table, index: usize) -> Vector {
    Block::<Hidden>::row(table, index)
}

/// `LayerNorm(x) * (1 + scale) + shift` of every row, the scale and shift rows `at` and `at - 1`
/// of `table`... in the order each table holds them: `(shift, scale)` at `(at, at + 1)`.
fn modulate<R: AxisName>(
    device: &mut Device,
    step: &Operands,
    (table, shift, scale): (&Table, usize, usize),
    rows: &Rows<R>,
) -> Rows<R> {
    let shift = row(table, shift);
    let scale = row(table, scale);
    let gain = Add.forward(&mut *device, (&scale, &step.ones));
    LayerNorm::<_, _, EPSILON>::new(&gain, &shift, &step.epsilon).forward(device, rows)
}

/// `x + gate * branch` of every row, the gate row `gate` of `table`.
fn gated<R: AxisName, const GATE: usize>(
    device: &mut Device,
    table: &Table,
    (rows, branch): (&Rows<R>, &Rows<R>),
) -> Rows<R> {
    let mut output = HbmTensor::new();
    // One span of whole 64-row strips, planned at compile time as a kernel needs.
    let plan = const {
        let strips = R::SIZE / 64;
        Block::<R>::plan(
            [(0, strips, GATE), (strips, 0, GATE), (strips, 0, GATE)],
            64,
        )
    };
    gated::Add.apply_spans::<R, Hidden, m![1], 64>(device, rows, branch, &mut output, table, plan);
    output
}

/// `rows` written as rows `at..` of `sequence`.
fn place<const N: usize, R: AxisName, W: AxisName>(
    device: &mut Device,
    rows: &Rows<Span<N, N>, W>,
    sequence: &mut Rows<R, W>,
    at: usize,
) {
    Span::<N, N>::new().forward(device, (rows, (sequence, at)));
}

/// Rows `at..at + N` of `sequence` as rows of their own: another owner of them, no copy.
///
/// # Safety
///
/// No launch reads the rows through one owner while another launch writes them through the other.
unsafe fn rows_at<const N: usize, R: AxisName, W: AxisName>(
    sequence: &Rows<R, W>,
    at: usize,
) -> Rows<Span<N, N>, W> {
    type S<const N: usize> = Symbol<Span<N, N>>;
    // SAFETY: the tile's rows are the span's in order, contiguous in `sequence`.
    unsafe {
        sequence
            .view()
            .tile::<m![R], N, m![R = ({ S<N> }) # R, W]>(at)
            .reshape::<m![1], m![{ S<N> } # R, W]>()
            .alias::<m![1], m![{ S<N> }, W]>()
    }
}

/// The rows `at..` of `sequence`, copied.
fn take<const N: usize, R: AxisName, W: AxisName>(
    device: &mut Device,
    sequence: &Rows<R, W>,
    at: usize,
) -> Rows<Span<N, N>, W> {
    Span::<N, N>::new().forward(device, (sequence, at))
}

/// The query, key and value rows of one stream, projected; [`attend`] head-norms the query and
/// key rows as it rotates them.
fn project<R: AxisName, const ADDED: bool>(
    device: &mut Device,
    stream: &Stream<Hbm, ADDED>,
    rows: &Rows<R>,
) -> (Rows<R>, Rows<R>, Rows<R>) {
    let (mut q, mut k, mut v) = (HbmTensor::new(), HbmTensor::new(), HbmTensor::new());
    // One pass of the three projections, each part of a row's outputs leaving for its own rows.
    let packed = rows::grouped::Packed(stream.qkv.weight.tensor());
    rows::LiveProjection::<Hidden, Triple, R, m![1], _, bf16, _>::new(&packed, &stream.qkv.bias)
        .forward(device, (rows, &mut (&mut q, &mut k, &mut v)));
    (q, k, v)
}

/// The query and key rows of a head, reordered as [`split`] reorders them.
fn reordered<T: Copy>(values: &[T], width: usize) -> Vec<T> {
    let head = flash::Head::SIZE;
    let mut reordered = values.to_vec();
    for (row, chunk) in values.chunks_exact(width).enumerate() {
        let (heads, within) = (row / head, row % head);
        let to = heads * head + split(within);
        reordered[to * width..][..width].copy_from_slice(chunk);
    }
    reordered
}

/// Projected rows renamed hidden features.
fn renamed<R: AxisName>(projected: Rows<R, Projected>) -> Rows<R> {
    // SAFETY: the projected features are the hidden features; only the axis is renamed.
    unsafe { projected.reshape::<m![1], m![R, Hidden]>() }
}

/// `rows` projected by `dense`, its outputs renamed hidden features.
fn square<R: AxisName>(device: &mut Device, dense: &Square, rows: &Rows<R>) -> Rows<R> {
    let projected: Rows<R, Projected> = dense.forward(device, rows);
    // SAFETY: the projected features are the hidden features; only the axis is renamed.
    unsafe { projected.reshape::<m![1], m![R, Hidden]>() }
}

/// The rotation of joint rows at `positions`: `low` holds `[cos | sin]`, `high` `[-sin | cos]` of
/// each of a head's 64 pairs, the pairs of the stream, row and column axes 8, 28 and 28 of them,
/// each axis's pair `j` of `d` features turning at `theta^(-2j/d)`. Each phase is FP64, then
/// rounded to BF16.
pub fn rotation_tables(positions: &[[f32; 3]], theta: f32) -> (Vec<bf16>, Vec<bf16>) {
    const HEAD: usize = 128;
    const HALF: usize = HEAD / 2;
    let mut frequencies = Vec::with_capacity(HALF);
    for (axis, dimension) in AXES.iter().enumerate() {
        for pair in 0..dimension / 2 {
            let exponent = (2 * pair) as f64 / *dimension as f64;
            frequencies.push((axis, 1.0 / f64::from(theta).powf(exponent)));
        }
    }
    assert_eq!(frequencies.len(), HALF);
    let mut low = vec![bf16::from_f32(0.0); positions.len() * HEAD];
    let mut high = vec![bf16::from_f32(0.0); positions.len() * HEAD];
    for (row, position) in positions.iter().enumerate() {
        for (pair, (axis, frequency)) in frequencies.iter().enumerate() {
            let angle = f64::from(position[*axis]) * frequency;
            let (cos, sin) = (
                bf16::from_f32(angle.cos() as f32),
                bf16::from_f32(angle.sin() as f32),
            );
            low[row * HEAD + pair] = cos;
            low[row * HEAD + HALF + pair] = sin;
            high[row * HEAD + pair] = bf16::from_f32(-(angle.sin() as f32));
            high[row * HEAD + HALF + pair] = cos;
        }
    }
    (low, high)
}

/// The position of feature `d` of a head once its pairs are split into halves: `2p` to `p`,
/// `2p + 1` to `64 + p`.
pub const fn split(d: usize) -> usize {
    (d % 2) * (flash::Head::SIZE / 2) + d / 2
}

/// The query and key rows of `span` head-normalized by a stream's `norms` and rotated, in one
/// pass into `rotated`, the query rows the first of the padded query rows: each tile's coefficient rows prefetch with it, and the normalized rows
/// stay on chip.
fn rotated(
    device: &mut Device,
    step: &Operands,
    (query, key): (&Rows<Sequence>, &Rows<Sequence>),
    (span, (query_norm, key_norm)): (Live<(), Sequence>, (&Norm, &Norm)),
    (rotated_query, rotated_key): (&mut Rows<Queried>, &mut Rows<Sequence>),
) {
    let _ = Rotary::<flash::Head, flash::Head, bf16, m![1]>::new().write_live_normalized(
        device,
        (span.with((query, key)), &step.rotation),
        (&query_norm.0, &key_norm.0),
        (rotated_query, rotated_key),
    );
}

/// Attention of the joint query, key and value rows: the rotated queries, already the first of
/// the padded query rows, and the rotated keys and values packed head-major, every query over
/// every key: the padded query rows, the joint rows first.
fn attend(
    device: &mut Device,
    step: &Operands,
    (padded, key, value): (Rows<Queried>, &Rows<Sequence>, &Rows<Sequence>),
) -> Rows<Queried> {
    let all = Live::<(), Sequence>::all();
    let plan = step.keys.read();
    let pack = PackKeys::<KeySpans>::default();
    let keys: Keys<KeySpans> = pack.forward(&mut *device, (all.with(key), &plan));
    let values: Keys<KeySpans> = pack.forward(&mut *device, (all.with(value), &plan));
    // SAFETY: a row's features are its head pairs, each two heads, in order.
    let query: flash::Queries<Queried, flash::HeadPairs<Hidden>, m![1]> =
        unsafe { padded.reshape() };
    let attended = Attend::default().forward(
        device,
        (
            &query,
            &keys,
            &values,
            (&step.visible, step.keys.flash_key_count()),
        ),
    );
    // SAFETY: the inverse of the query view.
    unsafe { attended.reshape() }
}

/// The joint rows of attention's padded rows, written as the first hidden width of `fused`.
fn attended_fused(
    device: &mut Device,
    attended: &Rows<Queried>,
    fused: &mut Rows<Sequence, Fused>,
) {
    let source = attended.view().tile::<
        m![Queried],
        { Sequence::SIZE },
        m![Queried = ({ Symbol<Sequence> }) # Queried, Hidden],
    >(0);
    // SAFETY: the tile's rows are the joint rows in order; only the row axis is renamed.
    let source = unsafe { source.reshape::<m![1], m![{ Symbol<Sequence> } # Queried, Hidden]>() };
    let target = fused
        .view_mut()
        .tile::<m![Fused], { Hidden::SIZE }, m![Sequence, Fused = Hidden #{!} Fused]>(0);
    // SAFETY: the tile is every row's first hidden-width features.
    let target = unsafe { target.reshape::<m![1], m![Sequence, Hidden #{!} Fused]>() };
    source.to_hbm_view(&mut device.tdma, target);
}

/// `[cos | sin]` of `value` turning at `10000^(-j / 128)` for `j < 128`: diffusers' `Timesteps`
/// with `flip_sin_to_cos` and no frequency shift.
pub fn sinusoid(value: f32) -> Vec<f32> {
    let half = Frequencies::SIZE / 2;
    let angles: Vec<f64> = (0..half)
        .map(|j| f64::from(value) * (-(10000f64.ln()) * j as f64 / half as f64).exp())
        .collect();
    angles
        .iter()
        .map(|a| a.cos() as f32)
        .chain(angles.iter().map(|a| a.sin() as f32))
        .collect()
}

/// The tensor at the context's name as FP32, checked against `shape`.
pub(super) fn read(
    source: &Checkpoint,
    context: &mut Context<'_>,
    shape: &[usize],
) -> Result<Vec<f32>, LoadError> {
    let (name, view) = context.tensor(source)?;
    let invalid = |reason: String| LoadError::InvalidData {
        name: name.clone(),
        reason,
    };
    if view.shape() != shape {
        return Err(invalid(format!(
            "shape {:?}, the leaf holds {shape:?}",
            view.shape()
        )));
    }
    let dtype = view.dtype();
    if !matches!(dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) {
        return Err(invalid(format!("stored as {dtype:?}, the leaf holds BF16")));
    }
    let mut bytes = vec![0; view.data().len() / dtype.size() * Dtype::F32.size()];
    crate::load::tensor::convert(&mut bytes, view.data(), dtype, Dtype::F32);
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// The tanh-approximated GELU of every row in FP32, written as `x · sigmoid(k·x·(1 + c·x²))` with
/// `k = 2·sqrt(2/π)` and `c = 0.044715`, which equals `x/2 · (1 + tanh(k/2·x·(1 + c·x²)))`.
///
/// - A window is 32 rows over both clusters; each slice holds 768 features of a row and keeps them
///   in its registers, so one pass computes the argument and a second the product; windows
///   alternate between two buffers so a window's transfers overlap the next one's passes.
pub fn gelu<R: AxisName>(device: &mut Device, input: &Rows<R, Expanded>) -> Rows<R, Expanded> {
    let mut output = HbmTensor::new();
    activate(
        device,
        input,
        |device: &mut Device, tile: &GeluTile<bf16, R>, at| {
            tile.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![R / 32], 1, m![R / 32 = 1 #{!} (R / 32), R % 32, Expanded]>(at),
            );
        },
    );
    output
}

/// The GELU of `input` written as the features of `fused` after its first hidden width.
pub fn gelu_fused<R: AxisName>(
    device: &mut Device,
    input: &Rows<R, Expanded>,
    fused: &mut Rows<R, Fused>,
) {
    activate(
        device,
        input,
        |device: &mut Device, tile: &GeluTile<bf16, R>, at| {
            let target = fused
                .view_mut()
                .tile::<m![Fused], { Expanded::SIZE }, m![R, Fused = Expanded #{!} Fused]>(
                    Hidden::SIZE,
                );
            // SAFETY: the tile is every row's features after its first hidden width.
            let target = unsafe { target.reshape::<m![1], m![R, Expanded #{!} Fused]>() };
            let target = target
                .tile::<m![R / 32], 1, m![R / 32 = 1 #{!} (R / 32), R % 32, Expanded #{!} Fused]>(
                    at,
                );
            tile.view().to_hbm_view(&mut device.tdma, target);
        },
    );
}

/// The GELU of every window of `input`, each window through `store` with its index.
fn activate<R: AxisName, S: FnMut(&mut Device, &GeluTile<bf16, R>, usize)>(
    device: &mut Device,
    input: &Rows<R, Expanded>,
    mut store: S,
) {
    type Tile<D, R> = GeluTile<D, R>;
    type Register<R> =
        VrfTensor<f32, m![1], m![R % 32 / 16], m![R % 16, Expanded / 768], m![Expanded % 768]>;
    const K: f32 = 1.595_769;
    const C: f32 = 0.044715;
    let windows = const {
        assert!(R::SIZE.is_multiple_of(32), "rows come in whole windows");
        R::SIZE / 32
    };
    let load = |device: &mut Device, at: usize, tile: &mut Tile<bf16, R>| {
        input
            .view()
            .tile::<m![R / 32], 1, m![R / 32 = 1 # (R / 32), R % 32, Expanded]>(at)
            .to_dm_view(&mut device.tdma, tile.view_mut());
    };
    let apply = |device: &mut Device, rows: &Tile<bf16, R>, activated: &mut Tile<bf16, R>| {
        let x: Register<R> = device
            .sub
            .begin(rows.view())
            .fetch::<m![Expanded % 768 / 8], m![Expanded % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Expanded % 768 / 8], m![Expanded % 8]>()
            .to_vrf();
        let argument: Tile<f32, R> = device
            .main
            .begin(rows.view())
            .fetch::<m![Expanded % 768 / 8], m![Expanded % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Expanded % 768 / 8], m![Expanded % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Expanded % 768 / 4], m![Expanded % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &x)
            .vector_fp_ternary(FpTernaryOp::FmaF, (K * C, K))
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &x)
            .vector_widen_concat::<m![Expanded % 768 / 8], m![Expanded % 8]>()
            .vector_final()
            .commit_trim::<m![Expanded % 8]>()
            .commit();
        device
            .main
            .begin(argument.view())
            .fetch::<m![Expanded % 768 / 8], m![Expanded % 8]>()
            .collect::<m![Expanded % 768 / 8], m![Expanded % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Expanded % 768 / 4], m![Expanded % 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &x)
            .vector_widen_concat::<m![Expanded % 768 / 8], m![Expanded % 8]>()
            .vector_final()
            .cast::<bf16, m![Expanded % 8 # 16]>()
            .commit_trim::<m![Expanded % 8]>()
            .commit_view(activated.view_mut());
    };
    let (mut first, mut second): (Tile<bf16, R>, Tile<bf16, R>) =
        (DmTensor::new(), DmTensor::new());
    let (mut kept, mut held): (Tile<bf16, R>, Tile<bf16, R>) = (DmTensor::new(), DmTensor::new());
    load(&mut *device, 0, &mut first);
    if const { R::SIZE / 32 > 1 } {
        load(&mut *device, 1, &mut second);
    }
    for pair in 0..windows / 2 {
        let at = 2 * pair;
        apply(&mut *device, &first, &mut kept);
        load(&mut *device, (at + 2).min(windows - 1), &mut first);
        store(&mut *device, &kept, at);
        apply(&mut *device, &second, &mut held);
        load(&mut *device, (at + 3).min(windows - 1), &mut second);
        store(&mut *device, &held, at + 1);
    }
    if const { R::SIZE / 32 % 2 == 1 } {
        apply(&mut *device, &first, &mut kept);
        store(&mut *device, &kept, windows - 1);
    }
}

/// `rows` projected by a K-grouped `dense`.
fn project_grouped<I: AxisName, O: AxisName, R: AxisName>(
    device: &mut Device,
    dense: &GroupedDense<I, O>,
    rows: &Rows<R, I>,
) -> Rows<R, O> {
    let mut output = HbmTensor::new();
    let packed = rows::grouped::Packed(dense.weight.tensor());
    rows::LiveProjection::<I, O, R, m![1], _, bf16, _>::new(&packed, &dense.bias)
        .forward(device, (rows, &mut rows::grouped::Output(&mut output)));
    output
}

/// Batch row `at` of `packed` into `table`: with a conditioning row per step, step `at`'s.
pub fn step<const N: usize>(device: &mut Device, packed: &Packed<N>, at: usize, table: &mut Table) {
    write(device, step_table(packed, at), table);
}

/// Batch row `at` of `packed` as its chunks.
fn step_table<const N: usize>(packed: &Packed<N>, at: usize) -> StepRow<'_, N> {
    // SAFETY: a projected row is its chunks in order, each the hidden width.
    unsafe {
        packed
            .view()
            .reshape::<m![1], m![Batch, { Symbol<Chunks<N>> }, Hidden]>()
    }
    .tile::<m![Batch], 1, m![Batch = 1 # Batch, { Symbol<Chunks<N>> }, Hidden]>(at)
}

/// The table of one step's modulation chunks, its first `N` rows the chunks, in order.
fn table<const N: usize>(device: &mut Device, source: StepRow<'_, N>) -> Table {
    let mut table: Table = HbmTensor::new();
    write(device, source, &mut table);
    table
}

/// `source`'s chunks into the first rows of `table`.
fn write<const N: usize>(device: &mut Device, source: StepRow<'_, N>, table: &mut Table) {
    let target = table
        .view_mut()
        .tile::<m![Group], N, m![Group = ({ Symbol<Chunks<N>> }) #{!} Group, Hidden]>(0);
    // SAFETY: the tile's rows are the table's first rows in order.
    let target = unsafe { target.reshape::<m![1], m![{ Symbol<Chunks<N>> } #{!} Group, Hidden]>() };
    source.to_hbm_view(&mut device.tdma, target);
}
