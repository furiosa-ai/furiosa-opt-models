//! FLUX.1-dev's components on one chip of the framework's device: CLIP-L's pooled prompt, T5-XXL's
//! prompt rows, one transformer step's velocity, and the VAE decoder's image.
//!
//! - The framework tokenizes, schedules and packs latents; each call takes and returns host values
//!   in the shapes diffusers' components do, for one 1024 by 1024 image.
//! - Every call holds the device context for its launches and its result's download.

use crate::residency::{SharedDevice, block_on};
use furiosa_opt_models::load::{Checkpoint, LoadError};
use furiosa_opt_models::models::Class;
use furiosa_opt_models::models::diffusion::flux::clip::{
    self, Embeddings as ClipEmbeddings, Final as ClipFinal, Layer as ClipLayer, Mask,
    POSITIONS as CLIP_TOKENS, Tokens as ClipTokens,
};
use furiosa_opt_models::models::diffusion::flux::text::{
    self as t5, Block as T5Block, Embedding as T5Embedding, Final as T5Final, Model as T5Width,
    PositionBias, Tokens as T5Tokens,
};
use furiosa_opt_models::models::diffusion::flux::transformer::{
    self as dit, Batch, Encoded, Frequencies, Image, Latent, Operands, Pooled, Rows, Tables, Text,
};
use furiosa_opt_models::models::diffusion::flux::vae::{
    self, Activated, Bordered, Bordered18, Bordered34, Bordered66, Bordered128, Colors, Decoder,
    Flat, Half, Latent as VaeLatent, Level128, Level256, Level512, Narrow, Padded128, Padded258,
    Padded514, Padded1026, Pixels, Upsample, Wide,
};
use furiosa_opt_models::tensor::memory::blocks;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// FLUX.1-dev's rotary base.
const THETA: f32 = 10_000.0;
/// CLIP-L's layers.
const CLIP_LAYERS: usize = 12;
/// T5-XXL's blocks.
const T5_BLOCKS: usize = 24;
/// The transformer's paired and joint blocks.
const PAIRED: usize = 19;
const JOINT: usize = 38;
/// Bytes of one step's modulation table.
const TABLE_BYTES: usize = dit::Group::SIZE * dit::Hidden::SIZE * size_of::<bf16>();
/// Generations whose modulations stay computed ahead, the latest kept.
const SCHEDULES: usize = 2;
/// The latent grid's side: 1024 pixels over the VAE's 8 and the transformer's 2 by 2 patches.
const SIDE: usize = 64;
/// Latent channels the VAE decodes, and the side of their grid.
pub const CHANNELS: usize = 16;
pub const LATENT_SIDE: usize = 128;
/// The image's side, in pixels.
pub const IMAGE_SIDE: usize = 1024;

/// The pipeline's checkpoint, checked, until its weights are placed.
pub struct Prepared(Checkpoint);

impl Prepared {
    pub fn new(source: &Checkpoint) -> Self {
        Self(source.select(|name| Some(name.to_owned())))
    }

    /// Load every component into HBM of `device`'s one chip.
    pub fn place(self, device: SharedDevice) -> io::Result<Arc<Pipeline>> {
        if device.placement().chips.len() != Pipeline::CHIPS || device.placement().pes != (0..8) {
            return Err(invalid("FLUX.1-dev requires one chip with all eight PEs"));
        }
        let source = self.0;
        let (weights, buffers) = device.with_device(|device| {
            let weights = Weights::load(&source, device).map_err(io::Error::other)?;
            let buffers = block_on(Buffers::new(device))?;
            Ok((weights, buffers))
        })?;
        Ok(Arc::new(Pipeline {
            device,
            weights,
            schedules: Mutex::new(Vec::new()),
            scheduled: AtomicU64::new(0),
            buffers: Mutex::new(buffers),
        }))
    }
}

/// The tensors under `prefix`, without it, whose rest `keep` accepts.
fn part(source: &Checkpoint, prefix: &str, keep: impl Fn(&str) -> bool) -> Checkpoint {
    source.select(|name| {
        name.strip_prefix(prefix)
            .filter(|rest| keep(rest))
            .map(str::to_owned)
    })
}

fn under(source: &Checkpoint, prefix: &str) -> Checkpoint {
    part(source, prefix, |_| true)
}

/// Every component's weights in HBM.
struct Weights {
    clip: (ClipEmbeddings, Vec<ClipLayer>, ClipFinal, Mask),
    t5: (T5Embedding, Vec<T5Block>, T5Final, PositionBias),
    embeddings: dit::Embeddings,
    paired: Vec<dit::Paired>,
    joint: Vec<dit::Joint>,
    output: dit::Output,
    rotary: Operands,
    decoder: Decoder,
}

impl Weights {
    fn load(source: &Checkpoint, device: &mut Device) -> Result<Self, LoadError> {
        let clip = (
            under(source, "text_encoder.text_model.embeddings.").load(device)?,
            (0..CLIP_LAYERS)
                .map(|i| {
                    under(
                        source,
                        &format!("text_encoder.text_model.encoder.layers.{i}."),
                    )
                    .load(device)
                })
                .collect::<Result<_, _>>()?,
            part(source, "text_encoder.text_model.", |rest| {
                rest.starts_with("final_layer_norm")
            })
            .load(device)?,
            Checkpoint::default().load(device)?,
        );
        let t5 = (
            under(source, "text_encoder_2.shared.").load(device)?,
            (0..T5_BLOCKS)
                .map(|i| {
                    part(
                        source,
                        &format!("text_encoder_2.encoder.block.{i}."),
                        |rest| !rest.contains("relative_attention_bias"),
                    )
                    .load(device)
                })
                .collect::<Result<_, _>>()?,
            part(source, "text_encoder_2.encoder.", |rest| {
                rest.starts_with("final_layer_norm")
            })
            .load(device)?,
            part(
                source,
                "text_encoder_2.encoder.block.0.layer.0.SelfAttention.",
                |rest| rest.starts_with("relative_attention_bias"),
            )
            .load(device)?,
        );
        let embeddings = part(source, "transformer.", |rest| {
            ["x_embedder.", "context_embedder.", "time_text_embed."]
                .iter()
                .any(|p| rest.starts_with(p))
        })
        .load(device)?;
        let paired = (0..PAIRED)
            .map(|i| under(source, &format!("transformer.transformer_blocks.{i}.")).load(device))
            .collect::<Result<_, _>>()?;
        let joint = (0..JOINT)
            .map(|i| {
                under(
                    source,
                    &format!("transformer.single_transformer_blocks.{i}."),
                )
                .load(device)
            })
            .collect::<Result<_, _>>()?;
        let output = part(source, "transformer.", |rest| {
            ["norm_out.", "proj_out."]
                .iter()
                .any(|p| rest.starts_with(p))
        })
        .load(device)?;
        let rotary = block_on(Operands::upload(device, &positions(), THETA)).map_err(|error| {
            LoadError::InvalidData {
                name: "transformer rotary tables".into(),
                reason: error.to_string(),
            }
        })?;
        let decoder = under(source, "vae.decoder.").load(device)?;
        Ok(Self {
            clip,
            t5,
            embeddings,
            paired,
            joint,
            output,
            rotary,
            decoder,
        })
    }
}

/// Joint positions: every text row at the origin, image row `r * 64 + c` at `(0, r, c)`, as
/// diffusers' `_prepare_latent_image_ids` places a 1024 by 1024 image's.
fn positions() -> Vec<[f32; 3]> {
    let mut positions = vec![[0.0; 3]; Text::SIZE];
    positions.extend((0..SIDE * SIDE).map(|at| [0.0, (at / SIDE) as f32, (at % SIDE) as f32]));
    positions
}

/// The VAE's zero bands beside the image and its bordered convolution buffers, per level.
struct Buffers {
    zero_latent: Flat<VaeLatent>,
    zero_wide: Flat<Wide>,
    zero_half: Flat<Half>,
    zero_narrow: Flat<Narrow>,
    b128_latent: Bordered<Bordered128, Padded128, VaeLatent>,
    b128: Bordered<Bordered128, Padded128, Wide>,
    b256: Bordered<Bordered66, Padded258, Wide>,
    b512: Bordered<Bordered34, Padded514, Wide>,
    b512_half: Bordered<Bordered34, Padded514, Half>,
    b1024_half: Bordered<Bordered18, Padded1026, Half>,
    b1024: Bordered<Bordered18, Padded1026, Narrow>,
}

impl Buffers {
    async fn new(device: &mut Device) -> io::Result<Self> {
        Ok(Self {
            zero_latent: zeros(device).await?,
            zero_wide: zeros(device).await?,
            zero_half: zeros(device).await?,
            zero_narrow: zeros(device).await?,
            b128_latent: border(device).await?,
            b128: border(device).await?,
            b256: border(device).await?,
            b512: border(device).await?,
            b512_half: border(device).await?,
            b1024_half: border(device).await?,
            b1024: border(device).await?,
        })
    }
}

async fn zeros<C: AxisName>(device: &mut Device) -> io::Result<Flat<C>> {
    upload::<Pixels, C>(device, vec![bf16::from_f32(0.0); Pixels::SIZE * C::SIZE]).await
}

async fn border<B: AxisName, P: AxisName, C: AxisName>(
    device: &mut Device,
) -> io::Result<Bordered<B, P, C>> {
    vae::border::<B, P, C>()
        .to_hbm(&mut device.pdma)
        .await
        .map_err(io::Error::other)
}

async fn upload<R: AxisName, W: AxisName>(
    device: &mut Device,
    values: Vec<bf16>,
) -> io::Result<HbmTensor<bf16, m![1], m![R, W]>> {
    HostTensor::<bf16, m![R, W]>::from_vec(values)
        .to_hbm(&mut device.pdma)
        .await
        .map_err(io::Error::other)
}

async fn indices<R: AxisName>(
    device: &mut Device,
    values: Vec<i32>,
) -> io::Result<HbmTensor<i32, m![1], m![R]>> {
    HostTensor::<i32, m![R]>::from_vec(values)
        .to_hbm(&mut device.pdma)
        .await
        .map_err(io::Error::other)
}

async fn download<R: AxisName, W: AxisName>(
    device: &mut Device,
    rows: HbmTensor<bf16, m![1], m![R, W]>,
) -> io::Result<Vec<f32>> {
    Ok(rows
        .to_host::<m![R, W]>(&mut device.pdma)
        .await
        .map_err(io::Error::other)?
        .into_vec()
        .iter()
        .map(|v| v.to_f32())
        .collect())
}

fn bf16s(values: &[f32]) -> Vec<bf16> {
    values.iter().map(|v| bf16::from_f32(*v)).collect()
}

/// One module's launch on the chip, `?` on its refusal.
macro_rules! run {
    ($device:expr, $module:expr, $env:expr, $state:expr, $input:expr) => {
        launch(crate::forward, ($device, $module, $env, $state, $input))
            .await
            .map_err(io::Error::other)?
    };
}

/// Every batch row's table of one modulation into `tables`' elements, one a row.
#[device(chip = 1)]
fn modulations<const N: usize>(
    device: &mut Device,
    modulation: &dit::Modulation<N>,
    conditioning: &dit::Conditioning,
    tables: &mut Tables,
) {
    let packed = modulation.packed(&mut *device, conditioning);
    #[unroll]
    for at in 0..Batch::SIZE {
        dit::step(&mut *device, &packed, at, &mut tables[at]);
    }
}

/// [`modulations`]' launch, `?` on its refusal.
macro_rules! fill {
    ($device:expr, $modulation:expr, $conditioning:expr, $tables:expr) => {
        launch(modulations, ($device, $modulation, $conditioning, $tables))
            .await
            .map_err(io::Error::other)?
    };
}

/// A 3x3 convolution over every band, each band's neighbours or zeros beside it, plus the
/// residual bands when given.
macro_rules! convolve {
    ($device:expr, $conv:expr, $border:expr, $zeros:expr, $bands:expr) => {{
        let bands = $bands;
        let mut out = Vec::with_capacity(bands.len());
        for at in 0..bands.len() {
            let above = if at == 0 { $zeros } else { &bands[at - 1] };
            let below = if at + 1 == bands.len() {
                $zeros
            } else {
                &bands[at + 1]
            };
            out.push(run!(
                &mut *$device,
                $conv,
                (),
                &mut *$border,
                (above, &bands[at], below)
            ));
        }
        out
    }};
    ($device:expr, $conv:expr, $border:expr, $zeros:expr, $bands:expr, $residual:expr) => {{
        let (bands, residual) = ($bands, $residual);
        let mut out = Vec::with_capacity(bands.len());
        for at in 0..bands.len() {
            let above = if at == 0 { $zeros } else { &bands[at - 1] };
            let below = if at + 1 == bands.len() {
                $zeros
            } else {
                &bands[at + 1]
            };
            out.push(run!(
                &mut *$device,
                $conv,
                (),
                &mut *$border,
                (above, &bands[at], below, &residual[at])
            ));
        }
        out
    }};
}

/// A group norm over every band, then SiLU.
macro_rules! normalize {
    ($device:expr, $norm:expr, $bands:expr, $n:literal) => {{
        let bands = $bands;
        let (mut sums, mut squares) = (Vec::new(), Vec::new());
        for band in bands.iter() {
            let (s, q) = run!(&mut *$device, $norm, (), &mut (), band);
            sums.push(s);
            squares.push(q);
        }
        let (sums, squares): ([_; $n], [_; $n]) = (
            sums.try_into().ok().expect("one sum per band"),
            squares.try_into().ok().expect("one sum per band"),
        );
        let (scale, shift) = run!(&mut *$device, $norm, (), &mut (), (&sums, &squares));
        let mut out = Vec::with_capacity(bands.len());
        for band in bands.iter() {
            out.push(run!(
                &mut *$device,
                $norm,
                Activated,
                &mut (),
                (&scale, &shift, band)
            ));
        }
        out
    }};
}

/// A residual block of unchanged channels.
macro_rules! resnet {
    ($device:expr, $block:expr, $border:expr, $zeros:expr, $bands:expr, $n:literal) => {{
        let (block, x) = ($block, $bands);
        let y = normalize!($device, &block.norm1, &x, $n);
        let h = convolve!($device, &block.conv1, $border, $zeros, &y);
        let y = normalize!($device, &block.norm2, &h, $n);
        convolve!($device, &block.conv2, $border, $zeros, &y, &x)
    }};
}

/// A residual block narrowing its channels, through its pointwise shortcut.
macro_rules! narrowing {
    ($device:expr, $block:expr, ($wide_border:expr, $wide_zeros:expr), ($border:expr, $zeros:expr), $bands:expr, $n:literal) => {{
        let (block, x) = ($block, $bands);
        let y = normalize!($device, &block.norm1, &x, $n);
        let h = convolve!($device, &block.conv1, $wide_border, $wide_zeros, &y);
        let y = normalize!($device, &block.norm2, &h, $n);
        let c = convolve!($device, &block.conv2, $border, $zeros, &y);
        let mut out = Vec::with_capacity(c.len());
        for at in 0..c.len() {
            out.push(run!(
                &mut *$device,
                &block.conv_shortcut,
                (),
                &mut (),
                (&x[at], &c[at])
            ));
        }
        out
    }};
}

/// Every band up-sampled into four of the next level's.
macro_rules! upsample {
    ($device:expr, $level:expr, $bands:expr) => {{
        let mut out = Vec::new();
        for band in $bands.iter() {
            let (a, b, c, d) = run!(&mut *$device, &Upsample, $level, &mut (), band);
            out.extend([a, b, c, d]);
        }
        out
    }};
}

/// The velocity of a step's embedded text and image rows through every block, downloaded.
async fn transform(
    device: &mut Device,
    weights: &Weights,
    (text, mut image): (&Rows<Text>, Rows<Image>),
    tables: Modulations<'_>,
) -> io::Result<Vec<f32>> {
    let step = &weights.rotary;
    // The embedded text rows are read, not consumed: a schedule keeps its prompt's.
    let mut blocked: Option<Rows<Text>> = None;
    let velocity = match tables {
        Modulations::Ahead(kept, at) => {
            for (block, (image_tables, text_tables)) in weights.paired.iter().zip(&kept.paired) {
                let image_table = picked(image_tables, at)?;
                let text_table = picked(text_tables, at)?;
                let tables = (&image_table, &text_table);
                let text = blocked.as_ref().unwrap_or(text);
                let (next, rows) =
                    run!(&mut *device, block, (step, tables), &mut (), (text, &image));
                (blocked, image) = (Some(next), rows);
            }
            let text = blocked.as_ref().unwrap_or(text);
            let mut sequence = run!(&mut *device, &dit::Join, (), &mut (), (text, &image));
            for (block, tables) in weights.joint.iter().zip(&kept.joint) {
                let table = picked(tables, at)?;
                sequence = run!(&mut *device, block, (step, &table), &mut (), &sequence);
            }
            let table = picked(&kept.output, at)?;
            run!(
                &mut *device,
                &weights.output,
                (step, &table),
                &mut (),
                &sequence
            )
        }
        Modulations::Computed(conditioning) => {
            for block in &weights.paired {
                let text = blocked.as_ref().unwrap_or(text);
                let (next, rows) = run!(
                    &mut *device,
                    block,
                    (step, conditioning),
                    &mut (),
                    (text, &image)
                );
                (blocked, image) = (Some(next), rows);
            }
            let text = blocked.as_ref().unwrap_or(text);
            let mut sequence = run!(&mut *device, &dit::Join, (), &mut (), (text, &image));
            for block in &weights.joint {
                sequence = run!(
                    &mut *device,
                    block,
                    (step, conditioning),
                    &mut (),
                    &sequence
                );
            }
            run!(
                &mut *device,
                &weights.output,
                (step, conditioning),
                &mut (),
                &sequence
            )
        }
    };
    download::<Image, Latent>(device, velocity).await
}

/// FLUX.1-dev's four components on one chip of the framework's device.
pub struct Pipeline {
    device: SharedDevice,
    weights: Weights,
    schedules: Mutex<Vec<Schedule>>,
    /// Schedules made so far, the next one's identifier.
    scheduled: AtomicU64,
    buffers: Mutex<Buffers>,
}

/// One generation's every step's modulations, computed ahead: batch row `s` is step `s`'s.
/// Its prompt's text rows are the same at every step, so they are embedded once with it.
struct Schedule {
    id: u64,
    timesteps: Vec<f32>,
    pooled: Vec<f32>,
    guidance: f32,
    text: Rows<Text>,
    paired: Vec<(Tables, Tables)>,
    joint: Vec<Tables>,
    output: Tables,
}

/// A step's modulations: computed ahead, at a step of a schedule, or from the step's conditioning.
enum Modulations<'a> {
    Ahead(&'a Schedule, usize),
    Computed(&'a dit::Conditioning),
}

/// Element `at` of `tables` alone, as a step's launch reads it.
fn picked(tables: &Tables, at: usize) -> io::Result<Tables> {
    // SAFETY: the launches that read the alias run after the one that wrote the tables.
    unsafe { tables.pick(&[at]) }.map_err(io::Error::other)
}

impl Schedule {
    /// The step of `timestep` when this schedule is for `pooled` and `guidance`.
    fn step(&self, pooled: &[f32], timestep: f32, guidance: f32) -> Option<usize> {
        if self.guidance.to_bits() != guidance.to_bits() || self.pooled != pooled {
            return None;
        }
        self.timesteps
            .iter()
            .position(|t| t.to_bits() == timestep.to_bits())
    }
}

impl Pipeline {
    pub const CHIPS: usize = 1;
    pub const CLASS: Class = Class {
        family: "flux",
        name: "Pipeline",
    };
    /// Prompt tokens of each encoder: CLIP's 77, T5's `max_sequence_length` 512.
    pub const CLIP_TOKENS: usize = CLIP_TOKENS;
    pub const T5_TOKENS: usize = T5Tokens::SIZE;
    /// Packed latent rows and their features: a 1024 by 1024 image's 64 by 64 patches of 64.
    pub const IMAGE_ROWS: usize = Image::SIZE;
    pub const LATENT: usize = Latent::SIZE;
    /// Features of a T5 row and of CLIP's pooled vector.
    pub const ENCODED: usize = Encoded::SIZE;
    pub const POOLED: usize = Pooled::SIZE;

    pub fn device(&self) -> &SharedDevice {
        &self.device
    }

    /// CLIP-L's pooled embedding of 77 token ids, as `CLIPTextModel(..).pooler_output`.
    pub fn pooled(&self, ids: &[i32]) -> io::Result<Vec<f32>> {
        if ids.len() != CLIP_TOKENS {
            return Err(invalid("CLIP takes 77 token ids"));
        }
        let (embeddings, layers, last, mask) = &self.weights.clip;
        let pooled = self.device.with_device(|device| {
            block_on(async {
                let offsets = indices::<ClipTokens>(device, clip::offsets(ids)).await?;
                let pooled_at = indices::<Batch>(device, clip::pooled_offsets(ids)).await?;
                let mut x = run!(&mut *device, embeddings, (), &mut (), &offsets);
                for layer in layers {
                    x = run!(&mut *device, layer, mask, &mut (), &x);
                }
                let pooled = run!(&mut *device, last, (), &mut (), (&x, &pooled_at));
                download::<Batch, Pooled>(device, pooled).await
            })
        })?;
        Ok(pooled[..Pooled::SIZE].to_vec())
    }

    /// T5-XXL's rows of 512 token ids, `[512, 4096]` row-major, as `T5EncoderModel(..)[0]`.
    pub fn prompt(&self, ids: &[i32]) -> io::Result<Vec<f32>> {
        if ids.len() != T5Tokens::SIZE {
            return Err(invalid("T5 takes 512 token ids"));
        }
        let (embedding, blocks, last, bias) = &self.weights.t5;
        self.device.with_device(|device| {
            block_on(async {
                let offsets = indices::<T5Tokens>(device, t5::offsets(ids)).await?;
                let mut x = run!(&mut *device, embedding, (), &mut (), &offsets);
                for block in blocks {
                    x = run!(&mut *device, block, bias, &mut (), &x);
                }
                let x = run!(&mut *device, last, (), &mut (), &x);
                download::<T5Tokens, T5Width>(device, x).await
            })
        })
    }

    /// Computes every step's modulations of one generation ahead, in one launch per adaptive norm,
    /// and embeds its prompt's T5 rows `[512, 4096]` once: a later [`Self::velocity`] of the same
    /// `pooled` and `guidance` at one of `timesteps` reads the modulations instead of projecting its
    /// own, and [`Self::scheduled_velocity`] of the returned identifier reads both. Keeps the latest
    /// few generations.
    pub fn schedule(
        &self,
        timesteps: &[f32],
        prompt: &[f32],
        pooled: &[f32],
        guidance: f32,
    ) -> io::Result<u64> {
        if timesteps.is_empty() || timesteps.len() > Batch::SIZE {
            return Err(invalid("a schedule holds 1 to 128 timesteps"));
        }
        if prompt.len() != Text::SIZE * Encoded::SIZE {
            return Err(invalid("encoder_hidden_states must be [512, 4096]"));
        }
        if pooled.len() != Pooled::SIZE {
            return Err(invalid("pooled_projections must be [768]"));
        }
        let weights = &self.weights;
        let id = self.scheduled.fetch_add(1, Ordering::Relaxed);
        let schedule = self.device.with_device(|device| {
            block_on(async {
                let rows = |row: &dyn Fn(usize) -> Vec<f32>| {
                    bf16s(
                        &(0..Batch::SIZE)
                            .flat_map(|at| row(at.min(timesteps.len() - 1)))
                            .collect::<Vec<_>>(),
                    )
                };
                let timestep: Rows<Batch, Frequencies> =
                    upload(device, rows(&|at| dit::sinusoid(timesteps[at] * 1000.0))).await?;
                let guidance_rows: Rows<Batch, Frequencies> =
                    upload(device, rows(&|_| dit::sinusoid(guidance * 1000.0))).await?;
                let pooled_rows: Rows<Batch, Pooled> =
                    upload(device, rows(&|_| pooled.to_vec())).await?;
                let encoded: Rows<Text, Encoded> = upload(device, bf16s(prompt)).await?;
                let text = run!(&mut *device, &weights.embeddings, (), &mut (), &encoded);
                let embed = &weights.embeddings.time_text_embed;
                let conditioning = run!(
                    &mut *device,
                    embed,
                    (),
                    &mut (),
                    (&timestep, &guidance_rows, &pooled_rows)
                );
                let count = (2 * PAIRED + JOINT + 1) * Batch::SIZE;
                let storage =
                    HbmBuffer::alloc(device, count * TABLE_BYTES).map_err(io::Error::other)?;
                let mut storage = blocks::<dit::Table>(storage, TABLE_BYTES)?.into_iter();
                // Each modulation's launch writes every element, its batch row's table.
                let mut fresh = || -> Tables { storage.by_ref().take(Batch::SIZE).collect() };
                let mut paired = Vec::with_capacity(PAIRED);
                for block in &weights.paired {
                    let (mut image, mut text) = (fresh(), fresh());
                    fill!(&mut *device, &block.norm1, &conditioning, &mut image);
                    fill!(&mut *device, &block.norm1_context, &conditioning, &mut text);
                    paired.push((image, text));
                }
                let mut joint = Vec::with_capacity(JOINT);
                for block in &weights.joint {
                    let mut tables = fresh();
                    fill!(&mut *device, &block.norm, &conditioning, &mut tables);
                    joint.push(tables);
                }
                let mut output = fresh();
                fill!(
                    &mut *device,
                    &weights.output.norm_out,
                    &conditioning,
                    &mut output
                );
                device.synchronize().await.map_err(io::Error::other)?;
                Ok::<_, io::Error>(Schedule {
                    id,
                    timesteps: timesteps.to_vec(),
                    pooled: pooled.to_vec(),
                    guidance,
                    text,
                    paired,
                    joint,
                    output,
                })
            })
        })?;
        let mut schedules = self
            .schedules
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if schedules.len() == SCHEDULES {
            schedules.remove(0);
        }
        schedules.push(schedule);
        Ok(id)
    }

    /// One step's velocity of the packed latents, `[4096, 64]` row-major, as
    /// `FluxTransformer2DModel(hidden_states, timestep, guidance, pooled_projections,
    /// encoder_hidden_states, ..)`: `timestep` and `guidance` as the pipeline passes them, before
    /// the transformer's own scaling by 1000.
    pub fn velocity(
        &self,
        latents: &[f32],
        prompt: &[f32],
        pooled: &[f32],
        timestep: f32,
        guidance: f32,
    ) -> io::Result<Vec<f32>> {
        if latents.len() != Image::SIZE * Latent::SIZE {
            return Err(invalid("hidden_states must be [4096, 64]"));
        }
        if prompt.len() != Text::SIZE * Encoded::SIZE {
            return Err(invalid("encoder_hidden_states must be [512, 4096]"));
        }
        if pooled.len() != Pooled::SIZE {
            return Err(invalid("pooled_projections must be [768]"));
        }
        let weights = &self.weights;
        let schedules = self
            .schedules
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let ahead = schedules
            .iter()
            .find_map(|kept| Some((kept, kept.step(pooled, timestep, guidance)?)));
        self.device.with_device(|device| {
            block_on(async {
                let latents: Rows<Image, Latent> = upload(device, bf16s(latents)).await?;
                let encoded: Rows<Text, Encoded> = upload(device, bf16s(prompt)).await?;
                if let Some((kept, at)) = ahead {
                    let text = run!(&mut *device, &weights.embeddings, (), &mut (), &encoded);
                    let image = run!(&mut *device, &weights.embeddings, (), &mut (), &latents);
                    return transform(
                        device,
                        weights,
                        (&text, image),
                        Modulations::Ahead(kept, at),
                    )
                    .await;
                }
                let batch = |values: Vec<f32>| bf16s(&values.repeat(Batch::SIZE));
                let timestep: Rows<Batch, Frequencies> =
                    upload(device, batch(dit::sinusoid(timestep * 1000.0))).await?;
                let guidance: Rows<Batch, Frequencies> =
                    upload(device, batch(dit::sinusoid(guidance * 1000.0))).await?;
                let pooled: Rows<Batch, Pooled> = upload(device, batch(pooled.to_vec())).await?;
                let (text, image, conditioning) = run!(
                    &mut *device,
                    &weights.embeddings,
                    (),
                    &mut (),
                    (&latents, &encoded, &timestep, &guidance, &pooled)
                );
                transform(
                    device,
                    weights,
                    (&text, image),
                    Modulations::Computed(&conditioning),
                )
                .await
            })
        })
    }

    /// One step's velocity of the packed latents, as [`Self::velocity`] computes it, of the prompt,
    /// pooled embedding and guidance scale of schedule `id` at its timestep `timestep`: uploads
    /// only the latents. `None` when the schedule is no longer kept or lacks the timestep.
    pub fn scheduled_velocity(
        &self,
        id: u64,
        latents: &[f32],
        timestep: f32,
    ) -> io::Result<Option<Vec<f32>>> {
        if latents.len() != Image::SIZE * Latent::SIZE {
            return Err(invalid("hidden_states must be [4096, 64]"));
        }
        let weights = &self.weights;
        let schedules = self
            .schedules
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some((kept, at)) = schedules
            .iter()
            .find(|kept| kept.id == id)
            .and_then(|kept| {
                let at = kept
                    .timesteps
                    .iter()
                    .position(|t| t.to_bits() == timestep.to_bits())?;
                Some((kept, at))
            })
        else {
            return Ok(None);
        };
        self.device
            .with_device(|device| {
                block_on(async {
                    let latents: Rows<Image, Latent> = upload(device, bf16s(latents)).await?;
                    let image = run!(&mut *device, &weights.embeddings, (), &mut (), &latents);
                    let text = &kept.text;
                    transform(device, weights, (text, image), Modulations::Ahead(kept, at)).await
                })
            })
            .map(Some)
    }

    /// The VAE decoder's image of `[16, 128, 128]` latents, already unscaled and unshifted as the
    /// pipeline passes them to `vae.decode`: `[3, 1024, 1024]` channel-first.
    pub fn decode(&self, latents: &[f32]) -> io::Result<Vec<f32>> {
        let pixels = LATENT_SIDE * LATENT_SIDE;
        if latents.len() != CHANNELS * pixels {
            return Err(invalid("latents must be [16, 128, 128]"));
        }
        let mut flat = vec![bf16::from_f32(0.0); pixels * VaeLatent::SIZE];
        for channel in 0..CHANNELS {
            for pixel in 0..pixels {
                flat[pixel * VaeLatent::SIZE + channel] =
                    bf16::from_f32(latents[channel * pixels + pixel]);
            }
        }
        let decoder = &self.weights.decoder;
        let mut buffers = self.buffers.lock().unwrap_or_else(PoisonError::into_inner);
        let Buffers {
            zero_latent,
            zero_wide,
            zero_half,
            zero_narrow,
            b128_latent,
            b128,
            b256,
            b512,
            b512_half,
            b1024_half,
            b1024,
        } = &mut *buffers;
        let image = self.device.with_device(|device| {
            block_on(async {
                let latents: Flat<VaeLatent> = upload(device, flat).await?;
                let x = convolve!(
                    device,
                    &decoder.conv_in,
                    b128_latent,
                    &*zero_latent,
                    [latents]
                );
                let x = resnet!(device, &decoder.mid[0], b128, &*zero_wide, x, 1);
                let norm = &decoder.attention.group_norm;
                let (s, q) = run!(&mut *device, norm, (), &mut (), &x[0]);
                let (scale, shift) = run!(&mut *device, norm, (), &mut (), (&[s], &[q]));
                let x = vec![run!(
                    &mut *device,
                    &decoder.attention,
                    (),
                    &mut (),
                    (&scale, &shift, &x[0])
                )];
                let mut x = resnet!(device, &decoder.mid[1], b128, &*zero_wide, x, 1);
                for block in &decoder.up0 {
                    x = resnet!(device, block, b128, &*zero_wide, x, 1);
                }
                let x = upsample!(device, Level128, x);
                let mut x = convolve!(device, &decoder.upsample0, b256, &*zero_wide, x);
                for block in &decoder.up1 {
                    x = resnet!(device, block, b256, &*zero_wide, x, 4);
                }
                let x = upsample!(device, Level256, x);
                let x = convolve!(device, &decoder.upsample1, b512, &*zero_wide, x);
                let mut x = narrowing!(
                    device,
                    &decoder.narrow2,
                    (b512, &*zero_wide),
                    (b512_half, &*zero_half),
                    x,
                    16
                );
                for block in &decoder.up2 {
                    x = resnet!(device, block, b512_half, &*zero_half, x, 16);
                }
                let x = upsample!(device, Level512, x);
                let x = convolve!(device, &decoder.upsample2, b1024_half, &*zero_half, x);
                let mut x = narrowing!(
                    device,
                    &decoder.narrow3,
                    (b1024_half, &*zero_half),
                    (b1024, &*zero_narrow),
                    x,
                    64
                );
                for block in &decoder.up3 {
                    x = resnet!(device, block, b1024, &*zero_narrow, x, 64);
                }
                let y = normalize!(device, &decoder.norm_out, &x, 64);
                // The image's three color rows of each band, read without the padded channels;
                // the bias is added here.
                let bias = decoder
                    .conv_out
                    .bias
                    .to_host::<m![Colors]>(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)?
                    .into_vec();
                let mut image = vec![0.0; 3 * IMAGE_SIDE * IMAGE_SIDE];
                for at in 0..y.len() {
                    let above = if at == 0 { &*zero_narrow } else { &y[at - 1] };
                    let below = if at + 1 == y.len() {
                        &*zero_narrow
                    } else {
                        &y[at + 1]
                    };
                    let colors = run!(
                        &mut *device,
                        &decoder.conv_out,
                        vae::Colored,
                        &mut *b1024,
                        (above, &y[at], below)
                    );
                    let colors = download::<vae::Rgb, Pixels>(device, colors).await?;
                    for (channel, row) in colors.chunks_exact(Pixels::SIZE).enumerate() {
                        let start = channel * IMAGE_SIDE * IMAGE_SIDE + at * Pixels::SIZE;
                        for (target, value) in
                            image[start..start + Pixels::SIZE].iter_mut().zip(row)
                        {
                            *target = value + bias[channel];
                        }
                    }
                }
                Ok(image)
            })
        })?;
        Ok(image)
    }
}

fn invalid(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}
