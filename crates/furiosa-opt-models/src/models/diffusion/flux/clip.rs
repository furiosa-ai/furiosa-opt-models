//! FLUX.1-dev's CLIP-L text encoder (`openai/clip-vit-large-patch14`'s text tower) on one chip in
//! BF16, over the pipeline's 77 prompt tokens padded to 256 rows; FLUX reads only its pooled row.
//!
//! - Each layer is one launch: LayerNorm, causal self-attention, the residual; LayerNorm, the
//!   quick-GELU feed-forward, the residual. The embedding (token gather plus absolute positions)
//!   and the final norm with the pooling gather are launches of their own.
//! - Attention runs head by head on row projections, as T5's does ([`super::text`]), each head's
//!   queries and keys copied out of the projected rows; the causal
//!   mask is an additive FP32 `[queries, keys]` table, which also hides the padding keys from
//!   every prompt row. The score scale `1/8` is folded into the query coefficients; the value
//!   bias into the output bias, `b_o + W_o b_v`, since every row of softmax weights sums to one.
//! - The pooled row is the end-of-text token's, the prompt's largest id, gathered from the final
//!   norm's rows onto every row of the transformer's conditioning batch.
//!
//! Source: https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/models/clip/modeling_clip.py

use super::transformer::{Batch, Pooled, read};
use crate::Op;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::index::gather::Gather;
use crate::ops::linear::{Affine, rows};
use crate::ops::normalization::{LayerNorm, Softmax};
use crate::ops::pointwise::activation::QuickGelu;
use crate::ops::pointwise::add::Add;
use furiosa_opt_std::prelude::*;

axis!(
    /// Features of an encoder row: `hidden_size`.
    Width = 768
);
axis!(
    /// Features of every head's queries, keys or values.
    Inner = 768
);
axis!(
    /// Features of the feed-forward: `intermediate_size`.
    Intermediate = 3072
);
axis!(
    /// Features of a head.
    Dim = 64
);
axis!(
    /// Features of two adjacent heads, the fewest outputs a projection writes.
    HeadPair = 128
);
axis!(
    /// Pairs of adjacent heads.
    Pairs = 6
);
axis!(
    /// The heads: `num_attention_heads`.
    Heads = 12
);
axis!(
    /// Query rows: the prompt's tokens, padded to the fewest rows whose score projection, of a
    /// head's 64 features into the keys, has a row tile.
    Tokens = 256
);
axis!(
    /// Key rows: the same tokens, as a projection's outputs.
    Keys = 256
);
axis!(
    /// Token ids of the vocabulary: `vocab_size`.
    Vocabulary = 49408
);

/// The prompt's tokens: `max_position_embeddings`.
pub const POSITIONS: usize = 77;
/// The score scale folded into the query coefficients: `head_dim ** -0.5`.
const SCALE: f32 = 0.125;
/// What a hidden key adds to its score.
const HIDDEN: f32 = -1e30;

/// Rows of `W` features over the padded tokens.
pub type Rows<W = Width> = HbmTensor<bf16, m![1], m![Tokens, W]>;
/// A biased projection.
pub type Dense<I, O> = Affine<HbmTensor<bf16, m![1], m![O, I]>, HbmTensor<f32, m![1], m![O]>>;
/// CLIP's LayerNorm, epsilon 1e-5.
pub type Norm = LayerNorm<HbmTensor<bf16, m![1], m![Width]>, HbmTensor<f32, m![1], m![1]>>;
/// The pooled row on every row of the transformer's conditioning batch.
pub type PooledRows = HbmTensor<bf16, m![1], m![Batch, Pooled]>;

/// The causal mask every layer adds to its scores: FP32 `[queries, keys]`, zero where the key is
/// not after the query.
#[derive(DeviceSend)]
pub struct Mask(pub HbmTensor<f32, m![1], m![Tokens, Keys]>);

/// The mask's values.
pub fn causal() -> Vec<f32> {
    (0..Tokens::SIZE)
        .flat_map(|query| (0..Keys::SIZE).map(move |key| if key <= query { 0.0 } else { HIDDEN }))
        .collect()
}

/// The mask reads nothing from the checkpoint.
impl<'a> Load<&'a Checkpoint> for Mask {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            cx.field("mask", "", |cx| {
                Load::load(cx, HostTensor::<f32, m![Tokens, Keys]>::from_vec(causal()))
            })
            .map(Self)
        })
    }
}

/// Self-attention's projections: `q` (scaled), `k`, `o` (with the value bias) as coefficients;
/// the value coefficients as rows.
#[derive(DeviceSend)]
pub struct SelfAttention {
    pub q: Dense<Width, Inner>,
    pub k: Dense<Width, Inner>,
    pub v: HbmTensor<bf16, m![1], m![Inner, Width]>,
    pub o: Dense<Inner, Width>,
}

/// The feed-forward: `fc2(quick_gelu(fc1 x))`.
#[derive(DeviceSend, Load)]
pub struct Mlp {
    pub fc1: Dense<Width, Intermediate>,
    pub fc2: Dense<Intermediate, Width>,
}

/// An encoder layer.
#[derive(DeviceSend, Load)]
pub struct Layer {
    pub layer_norm1: Norm,
    pub self_attn: SelfAttention,
    pub layer_norm2: Norm,
    pub mlp: Mlp,
}

/// The token table and the position rows, padded with zero rows: `embeddings`.
#[derive(DeviceSend)]
pub struct Embeddings {
    pub table: HbmTensor<bf16, m![1], m![Vocabulary, Width]>,
    pub positions: Rows,
}

/// Each token's byte offset in the table, from its id.
pub type Offsets = HbmTensor<i32, m![1], m![Tokens]>;
/// The pooled row's byte offset in the final rows, once per batch row.
pub type PooledOffsets = HbmTensor<i32, m![1], m![Batch]>;

/// The byte offsets of `ids`' rows in the table, the padding rows the first token's.
pub fn offsets(ids: &[i32]) -> Vec<i32> {
    assert_eq!(ids.len(), POSITIONS);
    let mut offsets: Vec<i32> = ids.iter().map(|id| id * (Width::SIZE * 2) as i32).collect();
    offsets.resize(Tokens::SIZE, offsets[0]);
    offsets
}

/// The byte offset of the end-of-text row, the first of the largest id, on every batch row.
pub fn pooled_offsets(ids: &[i32]) -> Vec<i32> {
    let (row, _) = (ids.iter().enumerate()).fold((0, i32::MIN), |(row, best), (index, &id)| {
        if id > best { (index, id) } else { (row, best) }
    });
    vec![(row * Width::SIZE * 2) as i32; Batch::SIZE]
}

impl Embeddings {
    /// The tokens' rows plus their positions'.
    pub fn forward(&self, device: &mut Device, offsets: &Offsets) -> Rows {
        let tokens: Rows = Gather.forward(&mut *device, (&self.table, offsets));
        Add.forward(device, (&tokens, &self.positions))
    }
}

impl Layer {
    /// The layer's rows: attention, then the feed-forward, each added to its input.
    pub fn forward(&self, device: &mut Device, mask: &Mask, x: &Rows) -> Rows {
        let normed = self.layer_norm1.forward(&mut *device, x);
        let attended = self.self_attn.forward(&mut *device, mask, &normed);
        let x = Add.forward(&mut *device, (x, &attended));
        let normed = self.layer_norm2.forward(&mut *device, &x);
        let up: Rows<Intermediate> = self.mlp.fc1.forward(&mut *device, &normed);
        let active = QuickGelu.forward(&mut *device, &up);
        let out: Rows = self.mlp.fc2.forward(&mut *device, &active);
        Add.forward(device, (&x, &out))
    }
}

impl SelfAttention {
    /// `o` of every head's softmax(q kᵀ / 8 + mask) v.
    fn forward(&self, device: &mut Device, mask: &Mask, normed: &Rows) -> Rows {
        let query: Rows<Inner> = self.q.forward(&mut *device, normed);
        let key: Rows<Inner> = self.k.forward(&mut *device, normed);
        let (query, key) = (heads(&mut *device, &query), heads(&mut *device, &key));
        // SAFETY: the key rows are the query rows' tokens; only the axis is renamed.
        let key: HbmTensor<bf16, m![1], m![Heads, Keys, Dim]> = unsafe { key.reshape() };
        // SAFETY: the rows are read, not written, while the alias lives; only the axis is renamed.
        let tokens: HbmTensor<bf16, m![1], m![Keys, Width]> =
            unsafe { normed.view().alias::<m![1], m![Keys, Width]>() };
        let mut transposed: HbmTensor<bf16, m![1], m![Inner, Keys]> = HbmTensor::new();
        rows::Projection::<Width, Keys, Inner, m![1], ()>::new(&tokens, &())
            .forward(&mut *device, (&self.v, &mut transposed));
        let mut attended: Rows<Inner> = HbmTensor::new();
        for head in 0..Heads::SIZE {
            let (q, k) = (head_rows(&query, head), head_rows(&key, head));
            let mut scores: HbmTensor<f32, m![1], m![Tokens, Keys]> = HbmTensor::new();
            rows::Projection::<Dim, Keys, Tokens, m![1], (), f32>::new(&k, &())
                .forward(&mut *device, (&q, &mut scores));
            let scores = Add.forward(&mut *device, (&scores, &mask.0));
            let weights = Softmax.forward(&mut *device, &scores);
            // SAFETY: a pair's transposed values are contiguous rows, only read.
            let values: HbmTensor<bf16, m![1], m![HeadPair, Keys]> = unsafe {
                transposed
                    .view()
                    .reshape::<m![1], m![Pairs, HeadPair, Keys]>()
                    .tile::<m![Pairs], 1, m![Pairs = 1 # Pairs, HeadPair, Keys]>(head / 2)
                    .alias::<m![1], m![HeadPair, Keys]>()
            };
            let mut weighted: HbmTensor<bf16, m![1], m![Tokens, HeadPair]> = HbmTensor::new();
            rows::Projection::<Keys, HeadPair, Tokens, m![1], ()>::new(&values, &())
                .forward(&mut *device, (&weights, &mut weighted));
            let source = weighted
                .view()
                .tile::<m![HeadPair], { Dim::SIZE }, m![Tokens, HeadPair = Dim # HeadPair]>(
                    head % 2 * Dim::SIZE,
                );
            // SAFETY: the tile is every row's head features; only the axis is renamed.
            let source = unsafe { source.reshape::<m![1], m![Tokens, Dim # HeadPair]>() };
            let target = attended
                .view_mut()
                .tile::<m![Inner], { Dim::SIZE }, m![Tokens, Inner = Dim #{!} Inner]>(
                    head * Dim::SIZE,
                );
            // SAFETY: the tile is every row's features of the head.
            let target = unsafe { target.reshape::<m![1], m![Tokens, Dim #{!} Inner]>() };
            source.to_hbm_view(&mut device.tdma, target);
        }
        self.o.forward(device, &attended)
    }
}

/// Every head's rows, head-major: each head's features copied out of every row.
fn heads(
    device: &mut Device,
    rows: &Rows<Inner>,
) -> HbmTensor<bf16, m![1], m![Heads, Tokens, Dim]> {
    let mut heads = HbmTensor::new();
    for head in 0..Heads::SIZE {
        let source = rows
            .view()
            .tile::<m![Inner], { Dim::SIZE }, m![Tokens, Inner = Dim # Inner]>(head * Dim::SIZE);
        // SAFETY: the tile is every row's features of the head; only the axis is renamed.
        let source = unsafe { source.reshape::<m![1], m![Tokens, Dim # Inner]>() };
        let target = heads
            .view_mut()
            .tile::<m![Heads], 1, m![Heads = 1 #{!} Heads, Tokens, Dim]>(head);
        source.to_hbm_view(&mut device.tdma, target);
    }
    heads
}

/// Head `head`'s rows of head-major rows, without copying.
fn head_rows<R: AxisName>(
    rows: &HbmTensor<bf16, m![1], m![Heads, R, Dim]>,
    head: usize,
) -> HbmTensor<bf16, m![1], m![R, Dim]> {
    // SAFETY: a head's rows are contiguous in head-major rows, which are only read meanwhile.
    unsafe {
        rows.view()
            .tile::<m![Heads], 1, m![Heads = 1 # Heads, R, Dim]>(head)
            .alias::<m![1], m![R, Dim]>()
    }
}

/// The final norm, `final_layer_norm`, and the pooling.
#[derive(DeviceSend, Load)]
pub struct Final {
    pub final_layer_norm: Norm,
}

impl Final {
    /// The normed rows.
    pub fn rows(&self, device: &mut Device, x: &Rows) -> Rows {
        self.final_layer_norm.forward(device, x)
    }

    /// The normed end-of-text row at `offsets` on every batch row.
    pub fn forward(&self, device: &mut Device, x: &Rows, offsets: &PooledOffsets) -> PooledRows {
        let normed = self.rows(&mut *device, x);
        // SAFETY: only the feature axis is renamed, to the transformer's.
        let normed: HbmTensor<bf16, m![1], m![Tokens, Pooled]> = unsafe { normed.reshape() };
        Gather.forward(device, (&normed, offsets))
    }
}

// # Loading

/// The token table under `token_embedding`, the position rows under `position_embedding`.
impl<'a> Load<&'a Checkpoint> for Embeddings {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let table = cx.field("table", "token_embedding.weight", |cx| Load::load(cx, from))?;
            let positions = cx.field("positions", "position_embedding.weight", |cx| {
                let mut rows = read(from, cx, &[POSITIONS, Width::SIZE])?;
                rows.resize(Tokens::SIZE * Width::SIZE, 0.0);
                let rows: Vec<bf16> = rows.into_iter().map(bf16::from_f32).collect();
                Load::load(cx, HostTensor::<bf16, m![Tokens, Width]>::from_vec(rows))
            })?;
            Ok(Self { table, positions })
        })
    }
}

/// `q_proj`, `k_proj`, `v_proj`, `out_proj`: the query scaled, the value bias moved into the
/// output bias.
impl<'a> Load<&'a Checkpoint> for SelfAttention {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let width = Width::SIZE;
        context.checkpoint(from, |cx| {
            let mut parts = Vec::new();
            for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                parts.push(cx.field(name, name, |cx| {
                    let w = cx.field("weight", "weight", |cx| read(from, cx, &[width, width]))?;
                    let b = cx.field("bias", "bias", |cx| read(from, cx, &[width]))?;
                    Ok::<_, LoadError>((w, b))
                })?);
            }
            let [(qw, qb), (kw, kb), (vw, vb), (ow, ob)]: [_; 4] = parts.try_into().unwrap();
            let bias: Vec<f32> = (0..width)
                .map(|out| {
                    let row = &ow[out * width..][..width];
                    ob[out] + row.iter().zip(&vb).map(|(w, b)| w * b).sum::<f32>()
                })
                .collect();
            let dense = |cx: &mut Context<'_>, name: &str, w: Vec<f32>, b: Vec<f32>| {
                cx.field(name, "", |cx| {
                    let w: Vec<bf16> = w.into_iter().map(bf16::from_f32).collect();
                    let weight = cx.field("weight", "", |cx| {
                        Load::load(cx, HostTensor::<bf16, m![Inner, Width]>::from_vec(w))
                    })?;
                    let bias = cx.field("bias", "", |cx| {
                        Load::load(cx, HostTensor::<f32, m![Inner]>::from_vec(b))
                    })?;
                    Ok::<_, LoadError>(Affine::new(weight, bias))
                })
            };
            let scaled =
                |values: Vec<f32>| -> Vec<f32> { values.into_iter().map(|v| v * SCALE).collect() };
            let q = dense(cx, "q", scaled(qw), scaled(qb))?;
            let k = dense(cx, "k", kw, kb)?;
            let v = cx.field("v", "", |cx| {
                let w: Vec<bf16> = vw.into_iter().map(bf16::from_f32).collect();
                Load::load(cx, HostTensor::<bf16, m![Inner, Width]>::from_vec(w))
            })?;
            let o = cx.field("o", "", |cx| {
                let w: Vec<bf16> = ow.into_iter().map(bf16::from_f32).collect();
                let weight = cx.field("weight", "", |cx| {
                    Load::load(cx, HostTensor::<bf16, m![Width, Inner]>::from_vec(w))
                })?;
                let bias = cx.field("bias", "", |cx| {
                    Load::load(cx, HostTensor::<f32, m![Width]>::from_vec(bias))
                })?;
                Ok::<_, LoadError>(Affine::new(weight, bias))
            })?;
            Ok(Self { q, k, v, o })
        })
    }
}

// # Launches

impl<I, E> !Op<(I, E)> for Layer {}

impl<'i, 'e> crate::Module<&'i Rows, &'e Mask, &mut ()> for Layer {
    type Output = Rows;

    fn forward(&self, device: &mut Device, mask: &'e Mask, _: &mut (), x: &'i Rows) -> Rows {
        Layer::forward(self, device, mask, x)
    }
}

impl<'i> crate::Module<&'i Offsets, (), &mut ()> for Embeddings {
    type Output = Rows;

    fn forward(&self, device: &mut Device, _: (), _: &mut (), offsets: &'i Offsets) -> Rows {
        Embeddings::forward(self, device, offsets)
    }
}

impl<'i, 'o> crate::Module<(&'i Rows, &'o PooledOffsets), (), &mut ()> for Final {
    type Output = PooledRows;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        _: &mut (),
        (x, offsets): (&'i Rows, &'o PooledOffsets),
    ) -> PooledRows {
        Final::forward(self, device, x, offsets)
    }
}
