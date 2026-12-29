//! The transformer's tensors under their checkpoint names, each chip holding its share.
//!
//! - Query, key and value projections split their output over the chips by whole heads. Every chip
//!   holds the other projections whole: it computes them over its own rows.
//! - Qwen-Image rotates adjacent features `(2i, 2i + 1)` of a head, the rotation kernel the pairs
//!   `(i, i + 64)`. The query and key rows, biases and head gains are stored in the kernel's order
//!   ([`paired`]); the order is the same on both sides of a score, so no score changes.
//! - The weights the timestep alone reads stay in host memory `H`: [`super::host`] evaluates them
//!   once for every step of a schedule.

use super::host::{dot, silu, sinusoid};
use super::{
    AXES, Attended, Attention, BLOCKS, CHIPS, Caption, Chips, HEAD, Hidden, Inner, Latent,
    Modulated, Readout, Sinusoid, Timestep, Velocity,
};
use crate::load::{Checkpoint, Children, Context, Load, LoadError, Named};
use crate::ops::attention::flash::Head;
use crate::ops::attention::full::Joint;
use crate::tensor::form::grouped::{Layout, pack};
use crate::tensor::memory::{Hbm, Memory};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;
use rayon::prelude::*;
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use std::marker::PhantomData;

/// A feature's largest score past which its shared value is taken out: BF16 steps by 32 there.
const LARGE: f32 = 4096.0;

/// The whole transformer, loaded strictly: every tensor of the checkpoint has its field.
#[derive(Load)]
pub struct Weights<X: Memory = Hbm, H: Memory = Host> {
    #[load(rename = "img_in")]
    pub image: Projection<Latent, Hidden, X>,
    #[load(rename = "txt_norm")]
    pub caption: Gain<Caption, X>,
    #[load(rename = "txt_in")]
    pub text: Projection<Caption, Hidden, X>,
    #[load(rename = "time_text_embed")]
    pub time: Named<"timestep_embedder", Time<H>>,
    #[load(rename = "transformer_blocks")]
    pub layers: [Layer<X, H>; BLOCKS],
    #[load(rename = "norm_out")]
    pub readout: Named<"linear", Dense<Timestep, Readout, H>>,
    #[load(rename = "proj_out")]
    pub velocity: Padded<Hidden, Velocity, { Latent::SIZE }, X>,
}

/// The timestep's two projections, a SiLU between them.
#[derive(Load)]
pub struct Time<H: Memory = Host> {
    #[load(rename = "linear_1")]
    pub input: Dense<Sinusoid, Hidden, H>,
    #[load(rename = "linear_2")]
    pub output: Dense<Hidden, Timestep, H>,
}

/// One block of the checkpoint: its device tensors and the modulations of its two streams.
#[derive(Load)]
pub struct Layer<X: Memory = Hbm, H: Memory = Host> {
    #[load(rename = "img_mod")]
    pub image: Named<"1", Dense<Timestep, Modulated, H>>,
    #[load(rename = "txt_mod")]
    pub text: Named<"1", Dense<Timestep, Modulated, H>>,
    #[load(rename = "")]
    pub block: Block<X>,
}

/// What one block computes with on the device.
#[derive(DeviceSend, Load)]
pub struct Block<X: Memory = Hbm> {
    #[load(rename = "attn")]
    pub attention: JointAttention<X>,
    #[load(rename = "img_mlp")]
    pub image: Named<"net", FeedForward<X>>,
    #[load(rename = "txt_mlp")]
    pub text: Named<"net", FeedForward<X>>,
}

/// The projections and head gains of both streams; the attention itself is one over both.
#[derive(DeviceSend, Load)]
pub struct JointAttention<X: Memory = Hbm> {
    #[load(rename = "")]
    pub image: Fused<ImageParts, X>,
    #[load(rename = "norm_q")]
    pub image_query_gain: HeadGain<X>,
    #[load(rename = "norm_k")]
    pub image_key_gain: KeyGain<X>,
    #[load(rename = "to_out")]
    pub image_output: Named<"0", Packed<Attention, Hidden, X>>,
    #[load(rename = "")]
    pub text: Fused<TextParts, X>,
    #[load(rename = "norm_added_q")]
    pub text_query_gain: HeadGain<X>,
    #[load(rename = "norm_added_k")]
    pub text_key_gain: HeadGain<X>,
    #[load(rename = "to_add_out")]
    pub text_output: Packed<Attention, Hidden, X>,
}

/// `down(gelu(up(x)))`, whole on every chip.
#[derive(DeviceSend, Load)]
pub struct FeedForward<X: Memory = Hbm> {
    #[load(rename = "0")]
    pub up: Named<"proj", Packed<Hidden, Inner, X>>,
    #[load(rename = "2")]
    pub down: Packed<Inner, Hidden, X>,
}

/// A biased projection, whole on every chip.
#[derive(DeviceSend, Load)]
pub struct Projection<In: AxisName, Out: AxisName, X: Memory = Hbm> {
    pub weight: X::Tensor<bf16, Chips, m![Out, In]>,
    pub bias: X::Tensor<f32, Chips, m![Out]>,
}

/// A biased projection, whole on every chip: the checkpoint's `N` output features, then zeros up to
/// `Out`.
#[derive(DeviceSend)]
pub struct Padded<In: AxisName, Out: AxisName, const N: usize, X: Memory = Hbm> {
    pub weight: X::Tensor<bf16, Chips, m![Out, In]>,
    pub bias: X::Tensor<f32, Chips, m![Out]>,
}

impl<'a, In: AxisName, Out: AxisName, const N: usize, X: Memory> Load<&'a Checkpoint>
    for Padded<In, Out, N, X>
where
    X::Tensor<bf16, Chips, m![Out, In]>: for<'f> Load<&'f Image<'f, bf16, m![Out, In]>>,
    X::Tensor<f32, Chips, m![Out]>: for<'f> Load<&'f Image<'f, f32, m![Out]>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let mut children = Children::default();
            let weight = children.ask(cx.field("weight", "weight", |cx| {
                let read = floats(cx, from, &[N, In::SIZE])?;
                let build = move || {
                    let mut whole: Vec<bf16> = read().into_iter().map(bf16::from_f32).collect();
                    whole.resize(Out::SIZE * In::SIZE, bf16::from_f32(0.0));
                    Ok(HostTensor::from_vec(whole.repeat(CHIPS)))
                };
                Load::load(cx, &build as &Image<'_, bf16, m![Out, In]>)
            }))?;
            let bias = children.ask(cx.field("bias", "bias", |cx| {
                let read = floats(cx, from, &[N])?;
                let build = move || {
                    let mut whole = read();
                    whole.resize(Out::SIZE, 0.0);
                    Ok(HostTensor::from_vec(whole.repeat(CHIPS)))
                };
                Load::load(cx, &build as &Image<'_, f32, m![Out]>)
            }))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            Ok(Self { weight, bias })
        })
    }
}

/// A biased projection of a block, whole on every chip, its weight in the order a row projection
/// writes it to data memory: a transfer then moves whole bursts.
#[derive(DeviceSend, Load)]
pub struct Packed<In: AxisName, Out: AxisName, X: Memory = Hbm> {
    pub weight: X::Tensor<bf16, Chips, Layout<In, Out>>,
    pub bias: X::Tensor<f32, Chips, m![Out]>,
}

/// The query, key and value projections `N` as one, whose rows are read once: each chip holds its
/// heads' query outputs, then their key and value outputs.
#[derive(DeviceSend)]
pub struct Fused<N, X: Memory = Hbm> {
    pub weight: X::Tensor<bf16, Chips, Layout<Hidden, Joint<Attended>>>,
    pub bias: X::Tensor<f32, Chips, m![{ Symbol<Joint<Attended>> }]>,
    names: PhantomData<fn() -> N>,
}

impl<'a, N: Parts, X: Memory> Load<&'a Checkpoint> for Fused<N, X>
where
    X::Tensor<bf16, Chips, Layout<Hidden, Joint<Attended>>>:
        for<'f> Load<&'f Image<'f, bf16, Layout<Hidden, Joint<Attended>>>>,
    X::Tensor<f32, Chips, m![{ Symbol<Joint<Attended>> }]>:
        for<'f> Load<&'f Image<'f, f32, m![{ Symbol<Joint<Attended>> }]>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let mut children = Children::default();
            let (mut weights, mut biases) = (Vec::new(), Vec::new());
            for part in N::NAMES {
                cx.field(part, part, |cx| {
                    weights.push(children.ask(cx.field("weight", "weight", |cx| {
                        view(cx, from, &[Attention::SIZE, Hidden::SIZE])
                    }))?);
                    biases.push(children.ask(
                        cx.field("bias", "bias", |cx| floats(cx, from, &[Attention::SIZE])),
                    )?);
                    Ok(())
                })?;
            }
            let weights: Option<Vec<_>> = weights.into_iter().collect();
            let biases: Option<Vec<_>> = biases.into_iter().collect();
            let (weights, biases) = children.node(weights.zip(biases))?;
            let weight = move || {
                let views: Vec<_> = weights.iter().map(|view| view()).collect();
                let whole = (views.iter().zip(N::NAMES))
                    .map(|(view, name)| Checkpoint::bf16(view, name))
                    .collect::<Result<Vec<_>, _>>()?;
                let places: Vec<_> = places().collect();
                let width = Hidden::SIZE * size_of::<bf16>();
                let mut share = vec![0; places.len() * width];
                (share.par_chunks_exact_mut(width).zip(&places)).for_each(|(to, &(part, row))| {
                    to.copy_from_slice(&whole[part][row * width..][..width]);
                });
                let share = HostBuffer::from_vec(share);
                Ok(pack::<Hidden, Joint<Attended>, Chips>(
                    HostTensor::try_from(share).expect("a row a place"),
                ))
            };
            let bias = move || {
                let whole: Vec<Vec<f32>> = biases.iter().map(|read| read()).collect();
                let share = places().map(|(part, row)| whole[part][row]);
                Ok(HostTensor::from_vec(share.collect::<Vec<_>>()))
            };
            let weight = cx.field("weight", N::NAMES[0], |cx| {
                Load::load(
                    cx,
                    &weight as &Image<'_, bf16, Layout<Hidden, Joint<Attended>>>,
                )
            })?;
            let bias = cx.field("bias", N::NAMES[0], |cx| {
                Load::load(
                    cx,
                    &bias as &Image<'_, f32, m![{ Symbol<Joint<Attended>> }]>,
                )
            })?;
            Ok(Self {
                weight,
                bias,
                names: PhantomData,
            })
        })
    }
}

/// The checkpoint names of a stream's query, key and value projections.
pub trait Parts: 'static {
    const NAMES: [&'static str; 3];
}

/// The image stream's.
pub struct ImageParts;

impl Parts for ImageParts {
    const NAMES: [&'static str; 3] = ["to_q", "to_k", "to_v"];
}

/// The text stream's.
pub struct TextParts;

impl Parts for TextParts {
    const NAMES: [&'static str; 3] = ["add_q_proj", "add_k_proj", "add_v_proj"];
}

/// A norm's gain per feature, on every chip.
#[derive(DeviceSend, Load)]
pub struct Gain<W: AxisName, X: Memory = Hbm> {
    pub weight: X::Tensor<bf16, Chips, m![W]>,
}

/// The FP32 gain every query or key head shares, in the rotation's order.
#[derive(DeviceSend)]
pub struct HeadGain<X: Memory = Hbm> {
    pub weight: X::Tensor<f32, Chips, m![Head]>,
}

impl<'a, X: Memory> Load<&'a Checkpoint> for HeadGain<X>
where
    X::Tensor<f32, Chips, m![Head]>: for<'f> Load<&'f Image<'f, f32, m![Head]>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let weight = cx.field("weight", "weight", |cx| {
                let read = floats(cx, from, &[HEAD])?;
                let build = move || {
                    let whole = read();
                    let ordered = (0..CHIPS * HEAD).map(|at| whole[paired(at % HEAD)]);
                    Ok(HostTensor::from_vec(ordered.collect::<Vec<_>>()))
                };
                Load::load(cx, &build as &Image<'_, f32, m![Head]>)
            })?;
            Ok(Self { weight })
        })
    }
}

/// The image keys' gain, and the row every key adds so that none holds what the image's share.
///
/// In the first block four heads multiply one frame feature of query and key by 63 and 48.5, and
/// every image row has it near `sqrt(HEAD)`, all its head's length: the scores are near 390,000,
/// where BF16 steps by 2,048. The softmax does not depend on a row added to every key.
#[derive(DeviceSend)]
pub struct KeyGain<X: Memory = Hbm> {
    pub weight: X::Tensor<f32, Chips, m![Head]>,
    /// Minus the shared value of the features that have one, zero elsewhere.
    pub offset: X::Tensor<f32, Chips, m![Attended]>,
}

impl<'a, X: Memory> Load<&'a Checkpoint> for KeyGain<X>
where
    X::Tensor<f32, Chips, m![Head]>: for<'f> Load<&'f Image<'f, f32, m![Head]>>,
    X::Tensor<f32, Chips, m![Attended]>: for<'f> Load<&'f Image<'f, f32, m![Attended]>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let HeadGain { weight } = HeadGain::<X>::load(context, from)?;
        context.checkpoint(from, |cx| {
            let offset = cx.field("offset", "weight", |cx| {
                let (name, _) = cx.header(from)?;
                let build = move || {
                    let block = name
                        .strip_suffix("attn.norm_k.weight")
                        .expect("the gain of a block's image keys");
                    let whole = offset(from, block)?;
                    let ordered = (0..CHIPS * Attended::SIZE)
                        .map(|at| whole[at / HEAD * HEAD + paired(at % HEAD)]);
                    Ok(HostTensor::from_vec(ordered.collect::<Vec<_>>()))
                };
                Load::load(cx, &build as &Image<'_, f32, m![Attended]>)
            })?;
            Ok(Self { weight, offset })
        })
    }
}

/// A biased projection evaluated on host.
#[derive(Load)]
pub struct Dense<In: AxisName, Out: AxisName, H: Memory = Host> {
    pub weight: H::Tensor<bf16, m![1], m![Out, In]>,
    pub bias: H::Tensor<f32, m![1], m![Out]>,
}

/// Host memory: a leaf keeps the checkpoint's values in row-major order.
pub struct Host;

impl Memory for Host {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = Values<D, S>;
}

/// The values of a leaf in [`Host`] memory.
pub struct Values<D, S>(pub Vec<D>, PhantomData<fn() -> S>);

impl<'a, D: MaterializableScalar, S: M + 'static> Load<&'a Checkpoint> for Values<D, S> {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let host = from.host::<D, S, S>(cx)?;
            Ok(Self(host.into_vec(), PhantomData))
        })
    }
}

/// A function making every chip's share `S` of a leaf.
pub(super) type Image<'f, D, S> =
    dyn Fn() -> Result<HostTensor<D, m![{ Chips }, { S }]>, LoadError> + 'f;

/// The checkpoint feature at place `at` of a head in the rotation kernel's order: places `i` and
/// `i + 64` hold the rotated pair `2i`, `2i + 1`.
pub fn paired(at: usize) -> usize {
    2 * (at % (HEAD / 2)) + at / (HEAD / 2)
}

/// The part and the checkpoint's output feature of each output of the chips' fused projections, chip
/// by chip: a chip holds an equal run of whole heads, queries and keys in the rotation's order.
fn places() -> impl Iterator<Item = (usize, usize)> {
    (0..CHIPS).flat_map(|chip| {
        (0..3).flat_map(move |part| {
            (0..Attended::SIZE).map(move |row| {
                let at = match part {
                    2 => row % HEAD,
                    _ => paired(row % HEAD),
                };
                (part, chip * Attended::SIZE + row / HEAD * HEAD + at)
            })
        })
    })
}

/// The offset of `block`'s keys over all heads, in the checkpoint's order.
///
/// A normalized row is its modulation's shift plus what differs by row, so a feature is shared when
/// the key of the shift alone is nearly as long as a head can be. Its value is then that length:
/// any value is exact, and the rows lie closest to this one. Only frame features qualify, which an
/// image row's rotation leaves as they are.
fn offset(from: &Checkpoint, block: &str) -> Result<Vec<f32>, LoadError> {
    let read = |name: String| match from.get(&name) {
        Some(view) => Ok(Checkpoint::floats(&view).expect("the tree admitted a float dtype")),
        None => Err(LoadError::missing([name])),
    };
    let of_block = |name: &str| read(format!("{block}{name}"));
    let (query, key) = (
        of_block("attn.norm_q.weight")?,
        of_block("attn.norm_k.weight")?,
    );
    let mut offset = vec![0.0; Attention::SIZE];
    let large: Vec<usize> = (0..AXES[0])
        .filter(|&at| (query[at] * key[at]).abs() * HEAD as f32 > LARGE)
        .collect();
    if large.is_empty() {
        return Ok(offset);
    }
    let dense = |name: String, input: &[f32], outputs: usize| -> Result<Vec<f32>, LoadError> {
        let (weight, bias) = (
            read(format!("{name}.weight"))?,
            read(format!("{name}.bias"))?,
        );
        let rows = weight.chunks_exact(input.len()).zip(bias).take(outputs);
        Ok(rows.map(|(row, bias)| dot(row, input) + bias).collect())
    };
    let time = |layer: &str, input: &[f32], outputs: usize| {
        dense(
            format!("time_text_embed.timestep_embedder.{layer}"),
            input,
            outputs,
        )
    };
    let apply = |row| silu(vec![row]).remove(0);
    let hidden = apply(time("linear_1", &sinusoid(1.0), Hidden::SIZE)?);
    let condition = apply(time("linear_2", &hidden, Timestep::SIZE)?);
    let shift = dense(format!("{block}img_mod.1"), &condition, Hidden::SIZE)?;
    let keys = dense(format!("{block}attn.to_k"), &shift, Attention::SIZE)?;
    let length = (HEAD as f32).sqrt();
    for (head, offset) in keys.chunks_exact(HEAD).zip(offset.chunks_exact_mut(HEAD)) {
        let norm = dot(head, head).sqrt();
        for &at in &large {
            if head[at].abs() > 0.9 * norm {
                offset[at] = -(head[at].signum() * length * key[at]);
            }
        }
    }
    Ok(offset)
}

/// The reader of the float tensor at the current name, its header checked first: a tree checked on
/// host calls no reader.
fn view<'a>(
    context: &mut Context<'_>,
    from: &'a Checkpoint,
    shape: &[usize],
) -> Result<impl Fn() -> TensorView<'a> + use<'a>, LoadError> {
    let (name, (dtype, stored)) = context.header(from)?;
    let invalid = |reason: String| LoadError::InvalidData {
        name: name.clone(),
        reason,
    };
    if stored != shape {
        return Err(invalid(format!(
            "shape {stored:?}, the leaf holds {shape:?}"
        )));
    }
    if !matches!(dtype, Dtype::F32 | Dtype::BF16 | Dtype::F16) {
        return Err(invalid(format!(
            "stored as {dtype:?}, the leaf holds float values"
        )));
    }
    Ok(move || from.get(&name).expect("the header was read"))
}

/// The same tensor's values in FP32.
pub(super) fn floats<'a>(
    context: &mut Context<'_>,
    from: &'a Checkpoint,
    shape: &[usize],
) -> Result<impl Fn() -> Vec<f32> + use<'a>, LoadError> {
    let view = view(context, from, shape)?;
    Ok(move || Checkpoint::floats(&view()).expect("a float dtype was admitted"))
}
