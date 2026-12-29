//! Qwen-Image's autoencoder on two chips: latents of a 1024×1024 image to its pixels.
//!
//! - The published decoder is three-dimensional and causal: a convolution pads the frames before
//!   the first with zeros. An image is one frame, so only a kernel's last frame meets it, and the
//!   convolutions here are two-dimensional. An image also skips the temporal upsampling.
//! - Each chip computes half of the rows; a convolution's input takes the neighbour's nearest row
//!   first. The attention reads the keys of both halves.
//! - An upsampling convolution runs before its pixels are doubled, on coefficients merged at load
//!   ([`upsampling`]).
//! - Images are BF16 between kernels; norms, products and sums are FP32.
//!
//! Source: <https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/models/autoencoders/autoencoder_kl_qwenimage.py>

use super::denoiser::share;
use super::weights::{Dense, Host, Image as Build, floats};
use super::{CHIPS, Chips};
use crate::Op;
use crate::load::{Checkpoint, Children, Context, Load, LoadError};
use crate::ops::attention::whole::{Head, Keys, Queries, Rows, Tokens, attend};
use crate::ops::collective::{AllGather, Pieces};
use crate::ops::convolution::Produced;
use crate::ops::convolution::pixels::{Quad, Twice, add, frame, normalize, unfold, upsampling};
use crate::ops::convolution::planar::{
    FramedColumns, FramedRows, Image, LEAD, Square, Wide, convolve, window, window_mut,
};
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::Parallel;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use rayon::prelude::*;
use std::io;
use std::marker::PhantomData;

axes![
    // Channels of a latent: `z_dim`.
    Latents = 16,
    // As many after the host convolution.
    Mixed = 16,
    // `base_dim` times each of `dim_mult`, the repeated one once.
    Deep = 384,
    Middle = 192,
    Fine = 96,
    // Red, green and blue, then zeros: a convolution's outputs come in eights.
    Colors = 8,
    // Query, key and value of the attention's head.
    Joint = 1152,
    Part = 3,
    // Latent rows a chip holds.
    Low = 64,
];

/// Rows and columns of an image's latents.
pub const LATENT: usize = 128;

/// Rows and columns of an image.
pub const PIXELS: usize = 1024;

/// Color channels of an image.
pub const COLORS: usize = 3;

/// Rows a chip holds after one, two and three upsamplings.
type Rows1 = Twice<Low>;
type Rows2 = Twice<Rows1>;
type Rows3 = Twice<Rows2>;

/// FP32 bits of the attention's scale, `1 / sqrt(384)`.
const SCALE: usize = 0.051_031_036_f32.to_bits() as usize;

type Map<C, H, const WIDE: usize> = Image<C, H, Wide<WIDE>, Chips>;

/// What an image's decode reads.
#[derive(Load)]
#[load(
    ignore = "encoder",
    ignore = "quant_conv",
    ignore = "decoder.up_blocks.0.upsamplers.0.time_conv",
    ignore = "decoder.up_blocks.1.upsamplers.0.time_conv"
)]
pub struct Decoder<X: Memory = Hbm, H: Memory = Host> {
    /// The convolution between a latent and the decoder, one pixel wide: host evaluates it.
    #[load(rename = "post_quant_conv")]
    mix: Dense<Latents, Mixed, H>,
    #[load(rename = "decoder")]
    stages: Stages<X>,
}

/// The decoder's tensors under their checkpoint names.
#[derive(Load)]
pub struct Stages<X: Memory = Hbm> {
    #[load(rename = "conv_in")]
    enter: Filter<Latents, Deep, 3, Causal, X>,
    #[load(rename = "mid_block.resnets.0")]
    before: Residual<Deep, X>,
    #[load(rename = "mid_block.attentions.0")]
    attention: Attention<X>,
    #[load(rename = "mid_block.resnets.1")]
    after: Residual<Deep, X>,
    #[load(rename = "up_blocks.0.resnets")]
    blocks0: [Residual<Deep, X>; 3],
    #[load(rename = "up_blocks.0.upsamplers.0.resample.1")]
    double0: Filter<Deep, Quad<Middle>, 3, Doubling, X>,
    #[load(rename = "up_blocks.1.resnets.0")]
    widen: Widening<X>,
    #[load(rename = "up_blocks.1.resnets.1")]
    block1: Residual<Deep, X>,
    #[load(rename = "up_blocks.1.resnets.2")]
    block2: Residual<Deep, X>,
    #[load(rename = "up_blocks.1.upsamplers.0.resample.1")]
    double1: Filter<Deep, Quad<Middle>, 3, Doubling, X>,
    #[load(rename = "up_blocks.2.resnets")]
    blocks2: [Residual<Middle, X>; 3],
    #[load(rename = "up_blocks.2.upsamplers.0.resample.1")]
    double2: Filter<Middle, Quad<Fine>, 3, Doubling, X>,
    #[load(rename = "up_blocks.3.resnets")]
    blocks3: [Residual<Fine, X>; 3],
    #[load(rename = "")]
    readout: Readout<X>,
}

/// `x + conv2(silu(norm2(conv1(silu(norm1(x))))))`.
#[derive(DeviceSend, Load)]
pub struct Residual<C: AxisName, X: Memory = Hbm> {
    norm1: Gamma<C, 4, X>,
    conv1: Filter<C, C, 3, Causal, X>,
    norm2: Gamma<C, 4, X>,
    conv2: Filter<C, C, 3, Causal, X>,
}

/// The residual block that doubles the channels, its shortcut a convolution.
#[derive(DeviceSend, Load)]
pub struct Widening<X: Memory = Hbm> {
    norm1: Gamma<Middle, 4, X>,
    conv1: Filter<Middle, Deep, 3, Causal, X>,
    norm2: Gamma<Deep, 4, X>,
    conv2: Filter<Deep, Deep, 3, Causal, X>,
    #[load(rename = "conv_shortcut")]
    shortcut: Filter<Middle, Deep, 1, Causal, X>,
}

/// Attention of one head over every pixel, added to its input.
#[derive(DeviceSend, Load)]
pub struct Attention<X: Memory = Hbm> {
    norm: Gamma<Deep, 3, X>,
    to_qkv: Filter<Deep, Joint, 1, Planar, X>,
    proj: Filter<Deep, Deep, 1, Planar, X>,
}

/// The last norm and the convolution to colors.
#[derive(DeviceSend, Load)]
pub struct Readout<X: Memory = Hbm> {
    #[load(rename = "norm_out")]
    norm: Gamma<Fine, 4, X>,
    #[load(rename = "conv_out")]
    conv: Filter<Fine, Colors, 3, Coloring, X>,
}

/// A norm's gain per channel, stored with `RANK` axes.
#[derive(DeviceSend)]
pub struct Gamma<C: AxisName, const RANK: usize, X: Memory = Hbm>(X::Tensor<bf16, Chips, m![C]>);

impl<'a, C: AxisName, const RANK: usize, X: Memory> Load<&'a Checkpoint> for Gamma<C, RANK, X>
where
    X::Tensor<bf16, Chips, m![C]>: for<'f> Load<&'f Build<'f, bf16, m![C]>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let gain = cx.field("gamma", "gamma", |cx| {
                let mut shape = vec![1; RANK];
                shape[0] = C::SIZE;
                let read = floats(cx, from, &shape)?;
                let build = move || {
                    let gain: Vec<bf16> = read().into_iter().map(bf16::from_f32).collect();
                    Ok(HostTensor::from_vec(gain.repeat(CHIPS)))
                };
                Load::load(cx, &build as &Build<'_, bf16, m![C]>)
            })?;
            Ok(Self(gain))
        })
    }
}

/// A convolution's coefficients, `K` taps square, and its bias, stored as `F` says.
#[derive(DeviceSend)]
pub struct Filter<In: AxisName, Out: AxisName, const K: usize, F, X: Memory = Hbm> {
    weight: X::Tensor<bf16, Chips, Taps<In, Out, K>>,
    bias: X::Tensor<f32, Chips, m![Out]>,
    form: PhantomData<fn() -> F>,
}

/// Output, tap, then input.
type Taps<In, Out, const K: usize> = m![{ Symbol<Produced<Out>> }, { Symbol<Square<K>> }, In];

impl<'a, In: AxisName, Out: AxisName, const K: usize, F: Form, X: Memory> Load<&'a Checkpoint>
    for Filter<In, Out, K, F, X>
where
    X::Tensor<bf16, Chips, Taps<In, Out, K>>: for<'f> Load<&'f Build<'f, bf16, Taps<In, Out, K>>>,
    X::Tensor<f32, Chips, m![Out]>: for<'f> Load<&'f Build<'f, f32, m![Out]>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let outputs = F::outputs(Out::SIZE);
        context.checkpoint(from, |cx| {
            let mut children = Children::default();
            let weight = children.ask(cx.field("weight", "weight", |cx| {
                let shape: &[usize] = match F::CAUSAL {
                    true => &[outputs, In::SIZE, K, K, K],
                    false => &[outputs, In::SIZE, K, K],
                };
                let read = floats(cx, from, shape)?;
                let build = move || {
                    let frames = if F::CAUSAL { K } else { 1 };
                    let taps = last_frame(&read(), In::SIZE, frames, K);
                    let taps = F::weight(taps, In::SIZE, Out::SIZE);
                    let taps: Vec<bf16> = taps.into_iter().map(bf16::from_f32).collect();
                    Ok(HostTensor::from_vec(taps.repeat(CHIPS)))
                };
                Load::load(cx, &build as &Build<'_, bf16, Taps<In, Out, K>>)
            }))?;
            let bias = children.ask(cx.field("bias", "bias", |cx| {
                let read = floats(cx, from, &[outputs])?;
                let build = move || {
                    Ok(HostTensor::from_vec(
                        F::bias(read(), Out::SIZE).repeat(CHIPS),
                    ))
                };
                Load::load(cx, &build as &Build<'_, f32, m![Out]>)
            }))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            Ok(Self {
                weight,
                bias,
                form: PhantomData,
            })
        })
    }
}

/// How a checkpoint stores a convolution.
pub trait Form: 'static {
    /// The kernel has as many frames as rows, of which an image meets the last.
    const CAUSAL: bool = true;

    /// Output channels of the checkpoint, for a tensor of `channels` of them.
    fn outputs(channels: usize) -> usize {
        channels
    }

    /// The tensor's coefficients from the checkpoint's, both in output, tap, input order.
    fn weight(stored: Vec<f32>, inputs: usize, channels: usize) -> Vec<f32> {
        let _ = (inputs, channels);
        stored
    }

    fn bias(stored: Vec<f32>, channels: usize) -> Vec<f32> {
        let _ = channels;
        stored
    }
}

/// A causal convolution over frames, rows and columns.
pub struct Causal;

impl Form for Causal {}

/// A convolution over rows and columns.
pub struct Planar;

impl Form for Planar {
    const CAUSAL: bool = false;
}

/// A convolution of an image after its pixels are doubled, as four of the image itself.
pub struct Doubling;

impl Form for Doubling {
    const CAUSAL: bool = false;

    fn outputs(channels: usize) -> usize {
        channels / 4
    }

    fn weight(stored: Vec<f32>, inputs: usize, _: usize) -> Vec<f32> {
        upsampling(&stored, inputs)
    }

    fn bias(stored: Vec<f32>, _: usize) -> Vec<f32> {
        stored.repeat(4)
    }
}

/// The causal convolution to colors; the tensor's other channels are zero.
pub struct Coloring;

impl Form for Coloring {
    fn outputs(_: usize) -> usize {
        COLORS
    }

    fn weight(mut stored: Vec<f32>, _: usize, channels: usize) -> Vec<f32> {
        stored.resize(stored.len() / COLORS * channels, 0.0);
        stored
    }

    fn bias(mut stored: Vec<f32>, channels: usize) -> Vec<f32> {
        stored.resize(channels, 0.0);
        stored
    }
}

impl<In: AxisName, Out: AxisName, const K: usize, F> Filter<In, Out, K, F> {
    fn apply<H: AxisName, const WIDE: usize, const BAND: usize>(
        &self,
        device: &mut Device,
        image: &Map<In, H, WIDE>,
    ) -> Map<Out, H, WIDE> {
        convolve::<_, _, _, _, K, BAND, WIDE>(device, image, &self.weight, &self.bias)
    }
}

impl<C: AxisName> Residual<C> {
    fn apply<H: AxisName, const WIDE: usize, const BAND: usize>(
        &self,
        device: &mut Device,
        image: &Map<C, H, WIDE>,
    ) -> Map<C, H, WIDE> {
        let hidden = activate(device, &self.norm1, image);
        let hidden = self.conv1.apply::<_, WIDE, BAND>(device, &hidden);
        let hidden = activate(device, &self.norm2, &hidden);
        let hidden = self.conv2.apply::<_, WIDE, BAND>(device, &hidden);
        add(device, image, &hidden)
    }
}

impl<C: AxisName, Out: AxisName> Filter<C, Quad<Out>, 3, Doubling> {
    /// The convolution of `image` with its pixels doubled.
    fn double<H: AxisName, const WIDE: usize, const DOUBLE: usize, const BAND: usize>(
        &self,
        device: &mut Device,
        mut image: Map<C, H, WIDE>,
    ) -> Map<Out, Twice<H>, DOUBLE> {
        frame(device, &mut image);
        let quads = self.apply::<_, WIDE, BAND>(device, &image);
        unfold::<_, _, _, WIDE, DOUBLE>(device, &quads)
    }
}

impl Decoder {
    /// Each chip's rows of `latents` after the host convolution, in the frame the first device
    /// convolution reads.
    fn framed(&self, latents: &[f32]) -> Vec<bf16> {
        let (channels, pixels) = (Latents::SIZE, LATENT * LATENT);
        let mut framed =
            vec![bf16::from_f32(0.0); CHIPS * FramedRows::<Low>::SIZE * (LATENT + 2) * channels];
        for chip in 0..CHIPS {
            for row in 0..FramedRows::<Low>::SIZE {
                // The frame reaches into the other chip's rows; past the image it is zero.
                let Some(from) = (chip * Low::SIZE + row).checked_sub(LEAD) else {
                    continue;
                };
                if from >= LATENT {
                    continue;
                }
                for column in 0..LATENT {
                    let to = (chip * FramedRows::<Low>::SIZE + row) * (LATENT + 2) + column + 1;
                    let pixel = from * LATENT + column;
                    let out = &mut framed[to * channels..][..channels];
                    let rows = self
                        .mix
                        .weight
                        .0
                        .chunks_exact(channels)
                        .zip(&self.mix.bias.0);
                    for (out, (weight, bias)) in out.iter_mut().zip(rows) {
                        let terms = weight.iter().map(|weight| weight.to_f32()).enumerate();
                        let sum: f32 = terms.map(|(c, w)| w * latents[c * pixels + pixel]).sum();
                        *out = bf16::from_f32(sum + bias);
                    }
                }
            }
        }
        framed
    }

    /// The image of `latents`, both in channel, row, column order: 16×128×128 values as the
    /// published decoder takes them, and 3×1024×1024 clamped to -1 to 1.
    pub async fn decode(&self, device: &mut Device, latents: &[f32]) -> io::Result<Vec<f32>> {
        if latents.len() != Latents::SIZE * LATENT * LATENT {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} values are no 16x128x128 latents", latents.len()),
            ));
        }
        let failed = io::Error::other;
        let stages = &self.stages;
        let latents: Map<Latents, Low, 128> = share(device, self.framed(latents)).await?;
        let call = (&mut *device, &stages.enter, &latents);
        let image = launch(enter, call).await.map_err(failed)?;
        let call = (&mut *device, &stages.before, &image);
        let image = launch(residual0, call).await.map_err(failed)?;
        let call = (&mut *device, &stages.attention, &image);
        let image = launch(attention, call).await.map_err(failed)?;
        let call = (&mut *device, &stages.after, &image);
        let mut image = launch(residual0, call).await.map_err(failed)?;
        for block in &stages.blocks0 {
            let call = (&mut *device, block, &image);
            image = launch(residual0, call).await.map_err(failed)?;
        }
        let call = (&mut *device, &stages.double0, image);
        let image = launch(double0, call).await.map_err(failed)?;
        let call = (&mut *device, &stages.widen, &image);
        let mut image = launch(widen, call).await.map_err(failed)?;
        for block in [&stages.block1, &stages.block2] {
            let call = (&mut *device, block, &image);
            image = launch(residual1, call).await.map_err(failed)?;
        }
        let call = (&mut *device, &stages.double1, image);
        let mut image = launch(double1, call).await.map_err(failed)?;
        for block in &stages.blocks2 {
            let call = (&mut *device, block, &image);
            image = launch(residual2, call).await.map_err(failed)?;
        }
        let call = (&mut *device, &stages.double2, image);
        let mut image = launch(double2, call).await.map_err(failed)?;
        for block in &stages.blocks3 {
            let call = (&mut *device, block, &image);
            image = launch(residual3, call).await.map_err(failed)?;
        }
        let call = (&mut *device, &stages.readout, &image);
        let image = launch(readout, call).await.map_err(failed)?;
        let image = image
            .to_host::<m![
                { Chips },
                { Symbol<FramedRows<Rows3>> },
                { Symbol<FramedColumns<Wide<1024>>> },
                Colors
            ]>(&mut device.pdma)
            .await
            .map_err(failed)?
            .into_vec();
        Ok(planes(&image))
    }
}

/// The last of a stored kernel's `frames`, in output, tap, input order; `stored` holds outputs,
/// inputs, frames, then `taps` tap rows and columns.
fn last_frame(stored: &[f32], inputs: usize, frames: usize, taps: usize) -> Vec<f32> {
    let square = taps * taps;
    let mut taken = Vec::with_capacity(stored.len() / frames);
    for output in stored.chunks_exact(inputs * frames * square) {
        for tap in 0..square {
            let kernels = output.chunks_exact(frames * square);
            taken.extend(kernels.map(|kernel| kernel[(frames - 1) * square + tap]));
        }
    }
    taken
}

// # On the device
//
// `BAND` is the rows a convolution computes at once, what fits its slices' data memory.

/// `silu(norm(x))` in the frame a convolution reads.
fn activate<C: AxisName, H: AxisName, const RANK: usize, const WIDE: usize>(
    device: &mut Device,
    norm: &Gamma<C, RANK>,
    image: &Map<C, H, WIDE>,
) -> Map<C, H, WIDE> {
    let mut active = normalize::<_, _, _, WIDE, true>(device, image, &norm.0);
    frame(device, &mut active);
    active
}

/// The latents' convolution; `latents` hold their frame.
#[device(chip = 2)]
pub fn enter(
    device: &mut Device,
    conv: &Filter<Latents, Deep, 3, Causal>,
    latents: &Map<Latents, Low, 128>,
) -> Map<Deep, Low, 128> {
    conv.apply::<_, 128, 32>(device, latents)
}

/// A residual block of the latents' size.
#[device(chip = 2)]
pub fn residual0(
    device: &mut Device,
    block: &Residual<Deep>,
    image: &Map<Deep, Low, 128>,
) -> Map<Deep, Low, 128> {
    block.apply::<_, 128, 16>(device, image)
}

/// A residual block after one upsampling.
#[device(chip = 2)]
pub fn residual1(
    device: &mut Device,
    block: &Residual<Deep>,
    image: &Map<Deep, Rows1, 256>,
) -> Map<Deep, Rows1, 256> {
    block.apply::<_, 256, 8>(device, image)
}

/// A residual block after two.
#[device(chip = 2)]
pub fn residual2(
    device: &mut Device,
    block: &Residual<Middle>,
    image: &Map<Middle, Rows2, 512>,
) -> Map<Middle, Rows2, 512> {
    block.apply::<_, 512, 16>(device, image)
}

/// A residual block of the image's size.
#[device(chip = 2)]
pub fn residual3(
    device: &mut Device,
    block: &Residual<Fine>,
    image: &Map<Fine, Rows3, 1024>,
) -> Map<Fine, Rows3, 1024> {
    block.apply::<_, 1024, 16>(device, image)
}

#[device(chip = 2)]
pub fn widen(
    device: &mut Device,
    block: &Widening,
    image: &Map<Middle, Rows1, 256>,
) -> Map<Deep, Rows1, 256> {
    let hidden = activate(device, &block.norm1, image);
    let hidden = block.conv1.apply::<_, 256, 16>(device, &hidden);
    let hidden = activate(device, &block.norm2, &hidden);
    let hidden = block.conv2.apply::<_, 256, 8>(device, &hidden);
    let image = block.shortcut.apply::<_, 256, 16>(device, image);
    add(device, &image, &hidden)
}

#[device(chip = 2)]
pub fn double0(
    device: &mut Device,
    conv: &Filter<Deep, Quad<Middle>, 3, Doubling>,
    image: Map<Deep, Low, 128>,
) -> Map<Middle, Rows1, 256> {
    conv.double::<_, 128, 256, 8>(device, image)
}

#[device(chip = 2)]
pub fn double1(
    device: &mut Device,
    conv: &Filter<Deep, Quad<Middle>, 3, Doubling>,
    image: Map<Deep, Rows1, 256>,
) -> Map<Middle, Rows2, 512> {
    conv.double::<_, 256, 512, 4>(device, image)
}

#[device(chip = 2)]
pub fn double2(
    device: &mut Device,
    conv: &Filter<Middle, Quad<Fine>, 3, Doubling>,
    image: Map<Middle, Rows2, 512>,
) -> Map<Fine, Rows3, 1024> {
    conv.double::<_, 512, 1024, 8>(device, image)
}

#[device(chip = 2)]
pub fn attention(
    device: &mut Device,
    block: &Attention,
    image: &Map<Deep, Low, 128>,
) -> Map<Deep, Low, 128> {
    let normed = normalize::<_, _, _, 128, false>(device, image, &block.norm.0);
    let joint = block.to_qkv.apply::<_, 128, 4>(device, &normed);
    let query = tokens(device, &joint, 0);
    let key = tokens(device, &joint, 1);
    let value = tokens(device, &joint, 2);
    let (key, value) = (gather(device, &key), gather(device, &value));
    let attended = attend::<_, SCALE>(device, &query, &key, &value);
    let mut mixed: Map<Deep, Low, 128> = HbmTensor::new();
    let target = window_mut::<_, _, _, 64, 128, 128>(&mut mixed, LEAD, 1);
    // SAFETY: the tokens are the live pixels in row-major order.
    let target = unsafe {
        target.reshape::<Chips, m![
            Rows / 128 #{!} ({ Symbol<FramedRows<Low>> }),
            Rows % 128 #{!} ({ Symbol<FramedColumns<Wide<128>>> }),
            Head
        ]>()
    };
    attended.view().to_hbm_view(&mut device.tdma, target);
    let mixed = block.proj.apply::<_, 128, 16>(device, &mixed);
    add(device, image, &mixed)
}

/// Part `part` of every pixel's query, key and value, a token a pixel.
fn tokens(device: &mut Device, joint: &Map<Joint, Low, 128>, part: usize) -> Queries<Chips> {
    let source = window::<_, _, _, 64, 128, 128>(joint, LEAD, 1);
    // SAFETY: the tokens are the live pixels in row-major order, their channels the three parts'.
    let source = unsafe {
        source.reshape::<Chips, m![
            Rows / 128 # ({ Symbol<FramedRows<Low>> }),
            Rows % 128 # ({ Symbol<FramedColumns<Wide<128>>> }),
            Part,
            Head
        ]>()
    };
    let mut tokens: Queries<Chips> = HbmTensor::new();
    source
        .tile::<m![Part], 1, m![
            Rows / 128 # ({ Symbol<FramedRows<Low>> }),
            Rows % 128 # ({ Symbol<FramedColumns<Wide<128>>> }),
            Part = 1 # Part,
            Head
        ]>(part)
        .to_hbm_view(&mut device.tdma, tokens.view_mut());
    tokens
}

/// Both chips' tokens on each.
fn gather(device: &mut Device, tokens: &Queries<Chips>) -> Tokens<Chips> {
    let every: HbmTensor<bf16, Chips, m![{ Symbol<Pieces<Rows, CHIPS>> }, Head]> =
        AllGather::<Parallel<CHIPS>>::default().forward(device, tokens);
    // SAFETY: the keys are the chips' rows in order.
    unsafe { every.reshape::<Chips, m![Keys, Head]>() }
}

#[device(chip = 2)]
pub fn readout(
    device: &mut Device,
    block: &Readout,
    image: &Map<Fine, Rows3, 1024>,
) -> Map<Colors, Rows3, 1024> {
    let active = activate(device, &block.norm, image);
    block.conv.apply::<_, 1024, 16>(device, &active)
}

/// The colors of the framed rows of every chip, clamped, in channel, row, column order.
fn planes(framed: &[bf16]) -> Vec<f32> {
    let rows = Rows3::SIZE;
    let mut planes = vec![0.0; COLORS * PIXELS * PIXELS];
    planes
        .par_chunks_exact_mut(PIXELS)
        .enumerate()
        .for_each(|(at, line)| {
            let (color, row) = (at / PIXELS, at % PIXELS);
            let row = row / rows * FramedRows::<Rows3>::SIZE + LEAD + row % rows;
            let from = (row * (PIXELS + 2) + 1) * Colors::SIZE;
            let pixels = framed[from..].chunks_exact(Colors::SIZE);
            for (out, pixel) in line.iter_mut().zip(pixels) {
                *out = pixel[color].to_f32().clamp(-1.0, 1.0);
            }
        });
    planes
}
