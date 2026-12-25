//! Qwen3-TTS's speech encoder on the device: a reference clip's 24 kHz samples through SEANet, the
//! transformer, the downsampling convolution and the residual quantizers into its codec frames,
//! each convolution a sum of tap projections of windows of a framed buffer.
//!
//! - The host lays the samples out as the first convolution's rows, picks each codec frame's
//!   nearest entry of a codebook from the device's scores, the first highest, as greedy decoding
//!   picks a token, and plans the byte offsets of the picked entries; the device computes every
//!   layer, the scores and the residuals.

use super::qwen3_tts::{Signal, add, combine, linear, masked, norm_blocks, window};
use crate::function::forward_pe4;
use crate::{AsyncModule, Function, forward};
use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::Biased;
use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::encoder::{
    Attending, CHANNELS, Code, Down1, Down2, Down3, Down4, Encoder, Entries, FRAMES, FramePair,
    GROUPS, Heads, Hidden, HiddenOut, Input, LEAD, Layer, Long, SAMPLES,
    SAMPLES_A_FRAME as ENCODER_SAMPLES_A_FRAME, STRIDES, Short, Span, Stage, Wide1,
};
use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::encoder::{EncTap2, EncTap3};
use furiosa_opt_models::models::decoder::attention::qwen3_tts::pe4::mimi::{
    Blk32, Blk64, Blk128, C32, C64, C128, C256, C512, C1024, D256, D640, D1536, D4096,
    DownsamplePe4, DownsampleRvqPe4, Groups16, LEAD_LAST, LEAD_S1, LEAD_S1_DOWN, LEAD_S2,
    LEAD_S2_DOWN, LEAD_S3, LEAD_S3_DOWN, LEAD_S4, LEAD_S4_DOWN, MAX_SAMPLES_PE4, MidPe4, MimiPe4,
    MimiPe4Span, MimiTransformerPe4, MiniPe4, Part16, Part32, Part64, Part80, Part96, Part128,
    Raw16, ShortPe4, SlidingConvPe4, StageUnitExpandPe4, Tile16, Tile64, Tile256, Tile1024,
    Tile1280, Tile3072, Tile6144,
};
use furiosa_opt_models::modules::language::{DenseGreedy, Greedy};
use furiosa_opt_models::ops::index::copy;
use furiosa_opt_models::ops::index::gather::Gather;
use furiosa_opt_models::ops::linear::{Affine, Linear, Unrounded};
use furiosa_opt_models::ops::pointwise::activation::{Exp, ExpBelow, Gelu, Relu};
use furiosa_opt_models::ops::pointwise::cast::Cast;
use furiosa_opt_models::ops::pointwise::multiply::{Divide, Multiply, Subtract};
use furiosa_opt_models::ops::reduction::Argmax;
use furiosa_opt_models::tensor::axis;
use furiosa_opt_models::tensor::form::Weight;
use furiosa_opt_models::tensor::memory::{alias, blocks};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use std::io;
use std::marker::PhantomData;
use std::ops::Range;

/// FP32 rows of `W` channels.
type Wide<R, W> = HbmTensor<f32, Chip, m![R, W]>;

/// Eight codec rows share the streamed Greedy projection's packet geometry.
type CodeRows = axis::Rows<8>;

#[derive(Debug)]
struct StepFailure {
    operation: String,
    source: io::Error,
}

impl std::fmt::Display for StepFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.operation, self.source)
    }
}

impl std::error::Error for StepFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

fn step_failure(operation: impl Into<String>, source: io::Error) -> io::Error {
    let kind = source.kind();
    io::Error::new(
        kind,
        StepFailure {
            operation: operation.into(),
            source,
        },
    )
}

/// The samples a codec frame encodes, at 12.5 Hz.
pub const SAMPLES_A_FRAME: usize = 1920;

/// A clip's encoder stages on the device: SEANet's frames, the transformer's, the downsampled
/// codec frames, and the live codec frames' codes.
pub struct Encoded {
    pub live: usize,
    /// SEANet's FP32 convolution and residual sums before the Transformers BF16 boundary, by layer
    /// index and sample-major.
    pub layers: Vec<(usize, HbmBuffer)>,
    /// The same SEANet layer outputs after rounding to BF16, widened for comparison.
    pub rounded_layers: Vec<(usize, HbmBuffer)>,
    pub seanet: HbmBuffer,
    pub transformed: HbmBuffer,
    pub latents: HbmBuffer,
    pub codes: Vec<[i32; GROUPS]>,
}

/// The codec frames of a clip's `samples`, 24 kHz in [-1, 1], up to 30.72 s: sixteen codes each,
/// the semantic codebook's first, `ceil(samples / 1920)` frames as Transformers' encode returns.
pub async fn encode(
    device: &mut Device,
    encoder: &Encoder,
    samples: &[f32],
) -> io::Result<Vec<[i32; GROUPS]>> {
    Ok(stages(device, encoder, samples).await?.codes)
}

/// The encoder's stages of a clip's `samples`, as [`encode`] runs them: in a launch of the
/// shortest span that holds them.
pub async fn stages(
    device: &mut Device,
    encoder: &Encoder,
    samples: &[f32],
) -> io::Result<Encoded> {
    let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidInput, message.to_string());
    if samples.is_empty() || samples.len() > SAMPLES {
        return Err(invalid(
            "a reference clip holds 1 to 737280 samples, 30.72 s",
        ));
    }
    if samples.len() <= Short::SAMPLES {
        spanned(device, encoder, &encoder.short, samples).await
    } else {
        spanned(device, encoder, &encoder.long, samples).await
    }
}

/// The encoder's stages of `samples` in a launch of the span `S`, which holds them.
async fn spanned<S: Span>(
    device: &mut Device,
    encoder: &Encoder,
    attending: &Attending<S>,
    samples: &[f32],
) -> io::Result<Encoded> {
    let live = samples.len().div_ceil(SAMPLES_A_FRAME);
    let live_frames = samples.len().div_ceil(ENCODER_SAMPLES_A_FRAME);
    let mut lengths = [samples.len(); 4];
    for index in 1..lengths.len() {
        lengths[index] = lengths[index - 1].div_ceil(STRIDES[index - 1]);
    }
    // The first convolution's rows: 16 samples a row, zeros to 64 inputs, after the lead rows.
    let (phases, inputs) = (16, Input::SIZE);
    let mut rows = vec![0u8; (LEAD + S::Rows1::SIZE) * inputs * 2];
    for (at, &sample) in samples.iter().enumerate() {
        let (row, phase) = (LEAD + at / phases, at % phases);
        let bits = bf16::from_f32(sample).to_bits().to_le_bytes();
        rows[(row * inputs + phase) * 2..][..2].copy_from_slice(&bits);
    }
    let framed = upload(device, &rows)
        .await
        .map_err(|error| step_failure("upload sample frames", error))?;
    let (first_raw, first): (Wide<S::Rows1, Wide1>, Wide<S::Rows1, Wide1>) =
        convolve_wide(device, &framed, &encoder.first, [LEAD - 1, LEAD])
            .await
            .map_err(|error| step_failure("initial convolution", error))?;
    let [wide1, wide2, wide3, wide4, frames] = &encoder.framed;
    let (copy0, _) = kept(first_raw)?;
    let (rounded0, first) = kept(first)?;
    let mut layers = vec![(0, copy0)];
    let mut rounded_layers = vec![(0, rounded0)];
    let output: StageOutput<S::Rows1, Down1> = stage(
        device,
        &encoder.stage1,
        wide1,
        first,
        (lengths[0], CHANNELS[0]),
    )
    .await
    .map_err(|error| step_failure("SEANet stage 1", error))?;
    layers.extend([(1, output.unit_raw), (3, output.down_raw)]);
    rounded_layers.extend([(1, output.unit_rounded), (3, output.down_rounded)]);
    let output: StageOutput<S::Rows2, Down2> = stage(
        device,
        &encoder.stage2,
        wide2,
        rewide(output.down)?,
        (lengths[1], CHANNELS[1]),
    )
    .await
    .map_err(|error| step_failure("SEANet stage 2", error))?;
    layers.extend([(4, output.unit_raw), (6, output.down_raw)]);
    rounded_layers.extend([(4, output.unit_rounded), (6, output.down_rounded)]);
    let output: StageOutput<S::Rows3, Down3> = stage(
        device,
        &encoder.stage3,
        wide3,
        rewide(output.down)?,
        (lengths[2], CHANNELS[2]),
    )
    .await
    .map_err(|error| step_failure("SEANet stage 3", error))?;
    layers.extend([(7, output.unit_raw), (9, output.down_raw)]);
    rounded_layers.extend([(7, output.unit_rounded), (9, output.down_rounded)]);
    let output: StageOutput<S::Frames, Down4> = stage(
        device,
        &encoder.stage4,
        wide4,
        rewide(output.down)?,
        (lengths[3], CHANNELS[3]),
    )
    .await
    .map_err(|error| step_failure("SEANet stage 4", error))?;
    layers.extend([(10, output.unit_raw), (12, output.down_raw)]);
    rounded_layers.extend([(10, output.unit_rounded), (12, output.down_rounded)]);
    let x = output.down;
    activate_framed(device, &x, (frames, LEAD))
        .await
        .map_err(|error| step_failure("final SEANet activation", error))?;
    let (_, x): (_, Wide<S::Frames, Hidden>) =
        convolve_wide(device, frames, &encoder.last, [LEAD - 2, LEAD - 1, LEAD])
            .await
            .map_err(|error| step_failure("final convolution", error))?;
    let x: Signal<S::Frames, Hidden> = narrow(device, &x)
        .await
        .map_err(|error| step_failure("round SEANet frames", error))?;
    let seanet = x.into_buffer();
    let mut x: Signal<S::Frames, Hidden> = alias(&seanet, ..)?;
    for (index, layer_) in encoder.layers.iter().enumerate() {
        x = layer(device, attending, layer_, x)
            .await
            .map_err(|error| step_failure(format!("transformer layer {index}"), error))?;
    }
    let transformed = x.into_buffer();
    let latents = downsample::<S>(device, encoder, alias(&transformed, ..)?, live_frames, live)
        .await
        .map_err(|error| step_failure("downsample codec frames", error))?;
    let ranks = HostTensor::<i32, m![Entries]>::from_vec(
        (0..Entries::SIZE)
            .map(|index| (Entries::SIZE - 1 - index) as i32)
            .collect::<Vec<_>>(),
    )
    .to_hbm(&mut device.pdma)
    .await
    .map_err(io::Error::other)?;
    let codes = quantize::<S>(device, encoder, &latents, live, &ranks)
        .await
        .map_err(|error| step_failure("quantize codec frames", error))?;
    Ok(Encoded {
        live,
        layers,
        rounded_layers,
        seanet,
        transformed,
        latents: latents.into_buffer(),
        codes,
    })
}

/// A SEANet residual unit and downsampling convolution, rounded at each Transformers BF16 module
/// boundary. Keep the unrounded sums for diagnostics and use rounded values in following ops.
async fn stage<R, W, H, D>(
    device: &mut Device,
    stage: &Stage<W, H, D>,
    framed: &HbmBuffer,
    x: Wide<R, W>,
    (length, channels): (usize, usize),
) -> io::Result<StageOutput<R, D>>
where
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
    H: AxisName + Send + Sync,
    D: AxisName + Send + Sync,
{
    activate_framed(device, &x, (framed, LEAD)).await?;
    let (_, hidden): (_, Wide<R, H>) =
        convolve_wide(device, framed, &stage.unit, [LEAD - 1, LEAD]).await?;
    let hidden = activate(device, &hidden).await?;
    let expanded = unrounded(device, &stage.expand, &hidden).await?;
    let expanded = round_wide(device, &expanded).await?;
    let unit = add_wide(device, &x, &expanded).await?;
    let (unit_raw, unit_f32) = kept(unit)?;
    let unit = round_wide(device, &unit_f32).await?;
    let (unit_rounded, unit) = kept(unit)?;
    activate_framed(device, &unit, (framed, LEAD)).await?;
    // Mimi pads the activated signal with zeros for its last partial stride. The launch's
    // extra samples contain biases and causal tails, which must not enter the last live frame.
    let phases = W::SIZE / channels;
    let padding = length.next_multiple_of(phases) - length;
    if padding != 0 {
        let bytes = padding * channels * size_of::<bf16>();
        let zeros = upload(device, &vec![0u8; bytes]).await?;
        let start = (LEAD * W::SIZE + length * channels) * size_of::<bf16>();
        let mut tail = framed
            .alias(start..start + bytes)
            .map_err(io::Error::other)?;
        copy(device, [(&zeros, &mut tail)])?;
    }
    let (down, down_rounded): (Wide<R, D>, Wide<R, D>) =
        convolve_wide(device, framed, &stage.down, [LEAD - 1, LEAD]).await?;
    let (down_raw, _) = kept(down)?;
    let (down_rounded, down) = kept(down_rounded)?;
    Ok(StageOutput {
        unit_raw,
        unit_rounded,
        down,
        down_raw,
        down_rounded,
    })
}

struct StageOutput<R: AxisName, D: AxisName> {
    unit_raw: HbmBuffer,
    unit_rounded: HbmBuffer,
    down: Wide<R, D>,
    down_raw: HbmBuffer,
    down_rounded: HbmBuffer,
}

/// `x`'s FP32 storage as rows of another shape.
fn rewide<A: M, B: M>(x: HbmTensor<f32, Chip, A>) -> io::Result<HbmTensor<f32, Chip, B>> {
    alias(&x.into_buffer(), ..)
}

/// The sum of each of `taps`' FP32 projection of its window of `framed`, tap `k`'s from row
/// `starts[k]`, in FP32.
async fn convolve_wide<R, In, Out, const N: usize>(
    device: &mut Device,
    framed: &HbmBuffer,
    taps: &[Biased<In, Out>; N],
    starts: [usize; N],
) -> io::Result<(Wide<R, Out>, Wide<R, Out>)>
where
    R: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: AxisName + Send + Sync,
{
    let mut sum: Option<Wide<R, Out>> = None;
    for (tap, &start) in taps.iter().zip(&starts) {
        let rows: Signal<R, In> = window(framed, start)?;
        let projected = unrounded(device, tap, &rows).await?;
        sum = Some(match sum {
            None => projected,
            Some(sum) => add_wide(device, &sum, &projected).await?,
        });
    }
    let sum = sum.ok_or_else(|| io::Error::other("a convolution of taps"))?;
    let rounded = round_wide(device, &sum).await?;
    Ok((sum, rounded))
}

/// Round a module output to BF16 and widen it for the next FP32 accumulator operation.
async fn round_wide<R: AxisName + Send + Sync, W: AxisName + Send + Sync>(
    device: &mut Device,
    x: &Wide<R, W>,
) -> io::Result<Wide<R, W>> {
    let rounded = narrow(device, x).await?;
    Function::new(&Cast::<f32>::default(), forward)
        .forward(device, (), &mut (), &rounded)
        .await
}

/// `rows` projected by `projection` into FP32, unrounded.
async fn unrounded<R, In, Out>(
    device: &mut Device,
    projection: &Biased<In, Out>,
    rows: &Signal<R, In>,
) -> io::Result<Wide<R, Out>>
where
    R: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: AxisName + Send + Sync,
{
    let projection = Unrounded::<In, Out, Chip, _, _>(
        Affine::new(&projection.weight, &projection.bias),
        PhantomData,
    );
    Function::new(&projection, forward)
        .forward(device, (), &mut (), rows)
        .await
}

async fn add_wide<R: AxisName + Send + Sync, W: AxisName + Send + Sync>(
    device: &mut Device,
    a: &Wide<R, W>,
    b: &Wide<R, W>,
) -> io::Result<Wide<R, W>> {
    Function::new(&furiosa_opt_models::ops::pointwise::add::Add, forward)
        .forward(device, (), &mut (), (a, b))
        .await
}

/// `x` rounded once to BF16.
async fn narrow<R: AxisName + Send + Sync, W: AxisName + Send + Sync>(
    device: &mut Device,
    x: &Wide<R, W>,
) -> io::Result<Signal<R, W>> {
    Function::new(&Cast::<bf16>::default(), forward)
        .forward(device, (), &mut (), x)
        .await
}

/// `tensor`, and a second owner of its storage.
fn kept<T: Scalar, E: M>(
    tensor: HbmTensor<T, Chip, E>,
) -> io::Result<(HbmBuffer, HbmTensor<T, Chip, E>)> {
    let buffer = tensor.into_buffer();
    Ok((
        buffer.alias(..).map_err(io::Error::other)?,
        alias(&buffer, ..)?,
    ))
}

/// `ELU(x)` rounded once to BF16, a projection's input.
async fn activate<R: AxisName + Send + Sync, W: AxisName + Send + Sync>(
    device: &mut Device,
    x: &Wide<R, W>,
) -> io::Result<Signal<R, W>> {
    let activated = elu(device, x).await?;
    narrow(device, &activated).await
}

/// `ELU(x)` rounded once to BF16 into `framed`'s rows from row `start` on, the window it fills:
/// the convolution after reads its taps' windows of `framed` with no copy between.
async fn activate_framed<R: AxisName + Send + Sync, W: AxisName + Send + Sync>(
    device: &mut Device,
    x: &Wide<R, W>,
    (framed, start): (&HbmBuffer, usize),
) -> io::Result<Signal<R, W>> {
    let activated = elu(device, x).await?;
    let mut narrowed = window(framed, start)?;
    Function::new(&Cast::<bf16>::default(), forward).forward_into(
        device,
        (),
        &mut (),
        &activated,
        &mut narrowed,
    )?;
    narrowed.ready().await.map_err(io::Error::other)?;
    Ok(narrowed)
}

/// `ELU(x)` in FP32: its part above zero plus its part below.
async fn elu<R: AxisName + Send + Sync, W: AxisName + Send + Sync>(
    device: &mut Device,
    x: &Wide<R, W>,
) -> io::Result<Wide<R, W>> {
    let above = Function::new(&Relu, forward)
        .forward(device, (), &mut (), x)
        .await?;
    let below = Function::new(&ExpBelow, forward)
        .forward(device, (), &mut (), x)
        .await?;
    add_wide(device, &above, &below).await
}

/// `x cos + rotate_half(x) sin` of the projections `pair` of `x`.
async fn rotate<S: Span>(
    device: &mut Device,
    attending: &Attending<S>,
    pair: &[Linear<Hidden, Heads, Chip>; 2],
    x: &Signal<S::Frames, Hidden>,
) -> io::Result<Signal<S::Frames, Heads>> {
    let [own, turned] = pair;
    let [cos, sin] = &attending.rotation;
    let own = linear(device, own, x).await?;
    let turned = linear(device, turned, x).await?;
    let own = combine(device, &Multiply, &own, cos).await?;
    let turned = combine(device, &Multiply, &turned, sin).await?;
    add(device, &own, &turned).await
}

/// A transformer layer of `x`: causal attention as block-diagonal products of every head, then
/// the GELU feed-forward.
async fn layer<S: Span>(
    device: &mut Device,
    attending: &Attending<S>,
    layer: &Layer,
    x: Signal<S::Frames, Hidden>,
) -> io::Result<Signal<S::Frames, Hidden>> {
    let [keyed, rows] = &attending.repeated;
    // The normed rows once for every head, each block of `rows` its own launch of the norm.
    let repeated: Signal<S::Keyed, Hidden> = norm_blocks(
        &Function::new(&layer.input_layernorm, forward),
        device,
        &x,
        rows,
    )?;
    let normed: Signal<S::Frames, Hidden> =
        alias(rows, ..<S::Frames as AxisName>::SIZE * Hidden::SIZE * 2)?;
    let queries = rotate(device, attending, &layer.q, &normed).await?;
    let keys = rotate(device, attending, &layer.k, &normed)
        .await?
        .into_buffer();
    let keyed: Signal<S::Keyed, Heads> = masked(device, &attending.keys, &keys, keyed)?;
    let scores: Signal<S::Frames, S::Keyed> =
        linear(device, &Linear::new(Weight::new(keyed)), &queries).await?;
    let scores = add(device, &scores, &attending.causal).await?;
    let weights = Function::new(&Exp, forward)
        .forward(device, (), &mut (), &scores)
        .await?;
    let values: Signal<Heads, S::Keyed> =
        linear(device, &Linear::new(Weight::new(repeated)), &layer.v).await?;
    let values = combine(device, &Multiply, &values, &attending.values).await?;
    let sums: Signal<S::Frames, Heads> =
        linear(device, &Linear::new(Weight::new(values)), &weights).await?;
    let masses = linear(device, &attending.masses, &weights).await?;
    let attended = combine(device, &Divide, &sums, &masses).await?;
    let projected = linear(device, &layer.o_proj, &attended).await?;
    let scale: Signal<S::Frames, Hidden> = alias(
        &layer.attention_scale,
        ..S::Frames::SIZE * Hidden::SIZE * size_of::<bf16>(),
    )?;
    let projected = combine(device, &Multiply, &projected, &scale).await?;
    let x = add(device, &x, &projected).await?;
    let normed: Signal<S::Frames, Hidden> = Function::new(&layer.post_attention_layernorm, forward)
        .forward(device, (), &mut (), &x)
        .await?;
    let inner = linear(device, &layer.fc1, &normed).await?;
    let inner = Function::new(&Gelu, forward)
        .forward(device, (), &mut (), &inner)
        .await?;
    let down = linear(device, &layer.fc2, &inner).await?;
    let scale: Signal<S::Frames, Hidden> = alias(
        &layer.mlp_scale,
        ..S::Frames::SIZE * Hidden::SIZE * size_of::<bf16>(),
    )?;
    let down = combine(device, &Multiply, &down, &scale).await?;
    add(device, &x, &down).await
}

/// The downsampling convolution of the frames `x` into codec frames: project both frame pairs in
/// FP32 and round once after their sums, as one convolution does at its BF16 output boundary.
async fn downsample<S: Span>(
    device: &mut Device,
    encoder: &Encoder,
    x: Signal<S::Frames, Hidden>,
    live_frames: usize,
    live_codes: usize,
) -> io::Result<Signal<S::Coded, HiddenOut>> {
    let other = io::Error::other;
    let (frame_bytes, pair) = (Hidden::SIZE * 2, FramePair::SIZE * 2);
    let coded = S::Coded::SIZE;
    // Transformers' causal stride-two kernel-4 convolution pads two frames on the left. It adds
    // one replicated frame on the right only when the number of live frames is odd.
    let framed = HbmBuffer::alloc(device, (coded + 1) * pair).map_err(other)?;
    let x = x.into_buffer();
    let mut pairs = Vec::new();
    for (source, destination) in downsample_frame_copies(live_frames, live_codes) {
        pairs.push((
            x.alias(source.start * frame_bytes..source.end * frame_bytes)
                .map_err(other)?,
            framed
                .alias(destination.start * frame_bytes..destination.end * frame_bytes)
                .map_err(other)?,
        ));
    }
    copy(device, pairs.iter_mut().map(|(from, to)| (&*from, to)))?;
    let before: Signal<S::Coded, FramePair> = alias(&framed, ..coded * pair)?;
    let own: Signal<S::Coded, FramePair> = alias(&framed, pair..)?;
    let [early, late] = &encoder.downsample;
    let early = unrounded(device, early, &before).await?;
    let late = unrounded(device, late, &own).await?;
    let sum = add_wide(device, &early, &late).await?;
    narrow(device, &sum).await
}

/// The frame-row copies that pad Transformers' causal kernel-4, stride-two convolution.
///
/// The returned destination ranges are disjoint: two left replicas, the live input rows, and any
/// extra right replica required to produce `live_codes` outputs.
fn downsample_frame_copies(
    live_frames: usize,
    live_codes: usize,
) -> Vec<(Range<usize>, Range<usize>)> {
    let mut copies = vec![
        (0..1, 0..1),
        (0..1, 1..2),
        (0..live_frames, 2..live_frames + 2),
    ];
    for destination in live_frames + 2..2 * live_codes + 2 {
        copies.push((live_frames - 1..live_frames, destination..destination + 1));
    }
    copies
}

#[cfg(test)]
mod downsample_tests {
    use super::downsample_frame_copies;

    fn window(live_frames: usize, live_codes: usize, output: usize) -> [usize; 4] {
        let mut padded = vec![None; 2 * live_codes + 2];
        for (source, destination) in downsample_frame_copies(live_frames, live_codes) {
            for (source, destination) in source.zip(destination) {
                assert!(padded[destination].replace(source).is_none());
            }
        }
        let start = 2 * output;
        std::array::from_fn(|tap| padded[start + tap].expect("causal window is initialized"))
    }

    #[test]
    fn odd_live_frames_add_only_the_required_right_replica() {
        assert_eq!(window(125, 63, 0), [0, 0, 0, 1]);
        assert_eq!(window(125, 63, 1), [0, 1, 2, 3]);
        assert_eq!(window(125, 63, 62), [122, 123, 124, 124]);
    }

    #[test]
    fn even_live_frames_need_no_right_replica() {
        assert_eq!(window(124, 62, 0), [0, 0, 0, 1]);
        assert_eq!(window(124, 62, 61), [120, 121, 122, 123]);
    }
}

/// Each live codec frame's sixteen codes: the semantic codebook's pick of the frames through its
/// projection, then each acoustic codebook's pick of the residual of the frames through theirs,
/// less each pick's entry.
async fn quantize<S: Span>(
    device: &mut Device,
    encoder: &Encoder,
    latents: &Signal<S::Coded, HiddenOut>,
    live: usize,
    ranks: &HbmTensor<i32, Chip, m![Entries]>,
) -> io::Result<Vec<[i32; GROUPS]>> {
    let mut codes = vec![[0i32; GROUPS]; live];
    let [semantic, acoustic] = &encoder.projections;
    let projected: Signal<S::Coded, Code> = linear(device, semantic, latents).await?;
    let picks = pick::<S>(device, &encoder.codebooks[0], projected, ranks).await?;
    for (frame, &code) in codes.iter_mut().zip(&picks) {
        frame[0] = code;
    }
    let projected: Signal<S::Coded, Code> = linear(device, acoustic, latents).await?;
    let mut residual: Wide<S::Coded, Code> = Function::new(&Cast::<f32>::default(), forward)
        .forward(device, (), &mut (), &projected)
        .await?;
    for group in 1..GROUPS {
        let rows: Signal<S::Coded, Code> = Function::new(&Cast::<bf16>::default(), forward)
            .forward(device, (), &mut (), &residual)
            .await?;
        let picks = pick::<S>(device, &encoder.codebooks[group], rows, ranks).await?;
        for (frame, &code) in codes.iter_mut().zip(&picks) {
            frame[group] = code;
        }
        if group + 1 == GROUPS {
            break;
        }
        // The picked entries, gathered by the byte offsets of their rows, less from the residual.
        let row = Code::SIZE * 2;
        let offsets: Vec<u8> = (picks.iter())
            .flat_map(|&code| (((group * 2048 + code as usize) * row) as i32).to_le_bytes())
            .collect();
        let offsets: HbmTensor<i32, Chip, m![{ Symbol<S::Coded> }]> =
            alias(&upload(device, &offsets).await?, ..)?;
        let entries: Signal<S::Coded, Code> = Function::new(&Gather, forward)
            .forward(device, (), &mut (), (&encoder.entries, &offsets))
            .await?;
        let entries: Wide<S::Coded, Code> = Function::new(&Cast::<f32>::default(), forward)
            .forward(device, (), &mut (), &entries)
            .await?;
        residual = Function::new(&Subtract, forward)
            .forward(device, (), &mut (), (&residual, &entries))
            .await?;
    }
    Ok(codes)
}

/// Each codec frame's code of `codebook`: the first highest of its FP32 scores of `rows`, every
/// launch row's.
async fn pick<S: Span>(
    device: &mut Device,
    codebook: &Biased<Code, Entries>,
    rows: Signal<S::Coded, Code>,
    ranks: &HbmTensor<i32, Chip, m![Entries]>,
) -> io::Result<Vec<i32>> {
    const {
        assert!(S::Coded::SIZE.is_multiple_of(CodeRows::SIZE));
    }
    let rows = blocks::<Signal<CodeRows, Code>>(
        rows.into_buffer(),
        CodeRows::SIZE * Code::SIZE * size_of::<bf16>(),
    )?;
    let head = DenseGreedy::new(Greedy::new(
        Affine::new(&codebook.weight, &codebook.bias),
        Argmax::<Entries, Chip, _>::new(ranks),
    ));
    let mut selected = Vec::with_capacity(S::Coded::SIZE);
    for rows in rows {
        let indices = Function::new(&head, forward)
            .forward(device, (), &mut (), &rows)
            .await?;
        selected.extend(
            indices
                .to_host::<m![CodeRows]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec(),
        );
    }
    Ok(selected)
}

async fn upload(device: &mut Device, bytes: &[u8]) -> io::Result<HbmBuffer> {
    (HostBufferSlice::from(bytes).to_hbm(&mut device.pdma).await).map_err(io::Error::other)
}

const _: () = assert!(FRAMES * 960 == SAMPLES && Long::SAMPLES == SAMPLES);

/// The downsampled 12.5 Hz BF16 latents of `samples` on 8-PE (`[live, 512]` FP32 on host).
pub async fn latents(
    device: &mut Device,
    encoder: &Encoder,
    samples: &[f32],
) -> io::Result<(usize, Vec<f32>)> {
    let encoded = stages(device, encoder, samples).await?;
    let mut bytes = vec![0u8; encoded.live * HiddenOut::SIZE * size_of::<bf16>()];
    encoded
        .latents
        .alias(..bytes.len())
        .map_err(io::Error::other)?
        .to_host(&mut device.pdma)
        .output(&mut bytes[..])
        .await
        .map_err(io::Error::other)?;
    let values: Vec<f32> = bytes
        .chunks_exact(2)
        .map(|chunk| bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32())
        .collect();
    Ok((encoded.live, values))
}

/// Full on-device 4-PE Mimi speech encoding + 16-codebook RVQ (`ceil(samples / 1920)` frames).
pub async fn encode_pe4(
    device: &mut Device,
    encoder: &MimiPe4,
    samples: &[f32],
) -> io::Result<Vec<[i32; GROUPS]>> {
    if samples.is_empty() || samples.len() > MAX_SAMPLES_PE4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "4-PE Mimi encoder holds 1 to 245760 samples, 10.24 s",
        ));
    }
    if samples.len() <= MiniPe4::SAMPLES {
        spanned_encode_pe4::<MiniPe4>(device, encoder, samples).await
    } else if samples.len() <= MidPe4::SAMPLES {
        spanned_encode_pe4::<MidPe4>(device, encoder, samples).await
    } else {
        spanned_encode_pe4::<ShortPe4>(device, encoder, samples).await
    }
}

/// 4-PE Mimi 12.5 Hz BF16 latents (`[live, 512]` FP32 on host).
pub async fn latents_pe4(
    device: &mut Device,
    encoder: &MimiPe4,
    samples: &[f32],
) -> io::Result<(usize, Vec<f32>)> {
    if samples.is_empty() || samples.len() > MAX_SAMPLES_PE4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "4-PE Mimi encoder holds 1 to 245760 samples, 10.24 s",
        ));
    }
    let (live, buf) = if samples.len() <= MiniPe4::SAMPLES {
        spanned_latents_pe4::<MiniPe4>(device, encoder, samples).await?
    } else if samples.len() <= MidPe4::SAMPLES {
        spanned_latents_pe4::<MidPe4>(device, encoder, samples).await?
    } else {
        spanned_latents_pe4::<ShortPe4>(device, encoder, samples).await?
    };
    let n = live * HiddenOut::SIZE;
    let mut raw = vec![0u8; n * size_of::<bf16>()];
    buf.alias(..n * size_of::<bf16>())
        .map_err(io::Error::other)?
        .to_host(&mut device.pdma)
        .output(&mut raw)
        .await
        .map_err(io::Error::other)?;
    let out: Vec<f32> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16::from_bits(u16::from_le_bytes(b)).to_f32())
        .collect();
    Ok((live, out))
}

async fn upload_raw_pe4<S: MimiPe4Span>(
    device: &mut Device,
    samples: &[f32],
) -> io::Result<HbmBuffer> {
    let total = (1 + S::RawRows::SIZE) * Raw16::SIZE;
    let mut bytes = vec![0u8; total * 2];
    let dst = &mut bytes[Raw16::SIZE * 2..];
    for (dst_chunk, &sample) in dst.chunks_exact_mut(2).zip(samples.iter()) {
        dst_chunk.copy_from_slice(&bf16::from_f32(sample).to_bits().to_le_bytes());
    }
    upload(device, &bytes).await
}

async fn run_seanet_and_transformer_pe4<S: MimiPe4Span>(
    device: &mut Device,
    encoder: &MimiPe4,
    samples: &[f32],
) -> io::Result<(usize, Signal<S::Frames, Hidden>)> {
    let live = samples.len().div_ceil(SAMPLES_A_FRAME);
    let raw = upload_raw_pe4::<S>(device, samples).await?;
    let f = &encoder.framed;
    let w = &encoder.seanet;

    let raw_body: Signal<S::RawRows, Raw16> = window(&raw, 1)?;
    let raw_halo: Signal<S::RawRows, Raw16> = window(&raw, 0)?;
    let mut s1_dst: Signal<S::RawRows, Wide1> = window(&f.s1, 1)?;
    Function::new(
        SlidingConvPe4::<
            Raw16,
            Wide1,
            EncTap2,
            Part16,
            Blk128,
            Tile1280,
            2,
            1,
            40,
            false,
            false,
            true,
        > {
            conv: &w.first,
            tile: PhantomData,
        },
        forward_pe4,
    )
    .forward_into(device, (), &mut (), (&raw_body, &raw_halo), &mut s1_dst)?;

    {
        let body: Signal<S::T0, C64> = window(&f.s1, LEAD_S1)?;
        let halo: Signal<S::T0, C64> = window(&f.s1, LEAD_S1 - 2)?;
        let mut dst: Signal<S::T0, C64> = window(&f.s1_down, LEAD_S1_DOWN)?;
        Function::new(
            StageUnitExpandPe4::<C64, C32, Part64, Blk32, Tile6144, Part32, Blk64, Tile6144, 24> {
                unit: &w.stage1.unit,
                expand: &w.stage1.expand,
                tiles: PhantomData,
            },
            forward_pe4,
        )
        .forward_into(device, (), &mut (), (&body, &halo), &mut dst)?;

        let d_body: Signal<S::T1, D256> = window(&f.s1_down, 1)?;
        let d_halo: Signal<S::T1, D256> = window(&f.s1_down, 0)?;
        let mut s2_dst: Signal<S::T1, C128> = window(&f.s2, LEAD_S2)?;
        Function::new(
            SlidingConvPe4::<
                D256,
                C128,
                EncTap2,
                Part128,
                Blk128,
                Tile3072,
                2,
                1,
                24,
                false,
                false,
                true,
            > {
                conv: &w.stage1.down,
                tile: PhantomData,
            },
            forward_pe4,
        )
        .forward_into(device, (), &mut (), (&d_body, &d_halo), &mut s2_dst)?;
    }

    {
        let body: Signal<S::T1, C128> = window(&f.s2, LEAD_S2)?;
        let halo: Signal<S::T1, C128> = window(&f.s2, 0)?;
        let mut dst: Signal<S::T1, C128> = window(&f.s2_down, LEAD_S2_DOWN)?;
        Function::new(
            StageUnitExpandPe4::<C128, C64, Part128, Blk64, Tile3072, Part64, Blk128, Tile3072, 12> {
                unit: &w.stage2.unit,
                expand: &w.stage2.expand,
                tiles: PhantomData,
            },
            forward_pe4,
        )
        .forward_into(device, (), &mut (), (&body, &halo), &mut dst)?;

        let d_body: Signal<S::T2, D640> = window(&f.s2_down, 1)?;
        let d_halo: Signal<S::T2, D640> = window(&f.s2_down, 0)?;
        let mut s3_dst: Signal<S::T2, C256> = window(&f.s3, LEAD_S3)?;
        Function::new(
            SlidingConvPe4::<
                D640,
                C256,
                EncTap2,
                Part80,
                Blk128,
                Tile1024,
                2,
                1,
                64,
                false,
                false,
                true,
            > {
                conv: &w.stage2.down,
                tile: PhantomData,
            },
            forward_pe4,
        )
        .forward_into(device, (), &mut (), (&d_body, &d_halo), &mut s3_dst)?;
    }

    {
        let body: Signal<S::T2, C256> = window(&f.s3, LEAD_S3)?;
        let halo: Signal<S::T2, C256> = window(&f.s3, 0)?;
        let mut dst: Signal<S::T2, C256> = window(&f.s3_down, LEAD_S3_DOWN)?;
        Function::new(
            StageUnitExpandPe4::<
                C256,
                C128,
                Part64,
                Blk128,
                Tile1024,
                Part128,
                Blk128,
                Tile1024,
                16,
            > {
                unit: &w.stage3.unit,
                expand: &w.stage3.expand,
                tiles: PhantomData,
            },
            forward_pe4,
        )
        .forward_into(device, (), &mut (), (&body, &halo), &mut dst)?;

        let d_body: Signal<S::T3, D1536> = window(&f.s3_down, 1)?;
        let d_halo: Signal<S::T3, D1536> = window(&f.s3_down, 0)?;
        let mut s4_dst: Signal<S::T3, C512> = window(&f.s4, LEAD_S4)?;
        Function::new(
            SlidingConvPe4::<
                D1536,
                C512,
                EncTap2,
                Part96,
                Blk128,
                Tile256,
                2,
                1,
                64,
                false,
                false,
                true,
            > {
                conv: &w.stage3.down,
                tile: PhantomData,
            },
            forward_pe4,
        )
        .forward_into(device, (), &mut (), (&d_body, &d_halo), &mut s4_dst)?;
    }

    {
        let body: Signal<S::T3, C512> = window(&f.s4, LEAD_S4)?;
        let halo: Signal<S::T3, C512> = window(&f.s4, 0)?;
        let mut dst: Signal<S::T3, C512> = window(&f.s4_down, LEAD_S4_DOWN)?;
        Function::new(
            StageUnitExpandPe4::<C512, C256, Part64, Blk128, Tile256, Part128, Blk128, Tile256, 16> {
                unit: &w.stage4.unit,
                expand: &w.stage4.expand,
                tiles: PhantomData,
            },
            forward_pe4,
        )
        .forward_into(device, (), &mut (), (&body, &halo), &mut dst)?;

        let d_body: Signal<S::Frames, D4096> = window(&f.s4_down, 1)?;
        let d_halo: Signal<S::Frames, D4096> = window(&f.s4_down, 0)?;
        let mut last_dst: Signal<S::Frames, C1024> = window(&f.last, LEAD_LAST)?;
        Function::new(
            SlidingConvPe4::<
                D4096,
                C1024,
                EncTap2,
                Part128,
                Blk128,
                Tile16,
                2,
                1,
                16,
                false,
                true,
                true,
            > {
                conv: &w.stage4.down,
                tile: PhantomData,
            },
            forward_pe4,
        )
        .forward_into(device, (), &mut (), (&d_body, &d_halo), &mut last_dst)?;
    }

    let last_body: Signal<S::Frames, C1024> = window(&f.last, LEAD_LAST)?;
    let last_halo: Signal<S::Frames, C1024> = window(&f.last, 0)?;
    let seanet = Function::new(
        SlidingConvPe4::<
            C1024,
            Hidden,
            EncTap3,
            Part64,
            Blk128,
            Tile64,
            3,
            2,
            16,
            false,
            false,
            true,
        > {
            conv: &w.last,
            tile: PhantomData,
        },
        forward_pe4,
    )
    .forward(device, (), &mut (), (&last_body, &last_halo))
    .await?;

    let transformed = Function::new(
        MimiTransformerPe4::<S::Frames> {
            weights: &encoder.transformer,
            frames: PhantomData,
        },
        forward_pe4,
    )
    .forward(device, (), &mut (), &seanet)
    .await?;
    Ok((live, transformed))
}

async fn spanned_latents_pe4<S: MimiPe4Span>(
    device: &mut Device,
    encoder: &MimiPe4,
    samples: &[f32],
) -> io::Result<(usize, HbmBuffer)> {
    let (live, transformed) = run_seanet_and_transformer_pe4::<S>(device, encoder, samples).await?;
    let latents = Function::new(
        DownsamplePe4::<S> {
            downsample: &encoder.downsample,
            span: PhantomData,
        },
        forward_pe4,
    )
    .forward(device, (), &mut (), &transformed)
    .await?;
    Ok((live, latents.into_buffer()))
}

async fn spanned_encode_pe4<S: MimiPe4Span>(
    device: &mut Device,
    encoder: &MimiPe4,
    samples: &[f32],
) -> io::Result<Vec<[i32; GROUPS]>> {
    let (live, transformed) = run_seanet_and_transformer_pe4::<S>(device, encoder, samples).await?;
    let codes_hbm = Function::new(
        DownsampleRvqPe4::<S> {
            downsample: &encoder.downsample,
            rvq: &encoder.rvq,
            span: PhantomData,
        },
        forward_pe4,
    )
    .forward(device, (), &mut (), &transformed)
    .await?;
    let host = codes_hbm
        .to_host::<m![Groups16, { Symbol<S::Coded> }]>(&mut device.pdma)
        .await
        .map_err(io::Error::other)?
        .into_vec();
    let stride = S::Coded::SIZE;
    let mut out = vec![[0i32; GROUPS]; live];
    for (g, group_row) in host.chunks_exact(stride).enumerate() {
        for (f, &code) in group_row[..live].iter().enumerate() {
            out[f][g] = code;
        }
    }
    Ok(out)
}
