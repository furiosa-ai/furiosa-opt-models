//! FLUX.1-dev's T5-XXL encoder (`google/t5-v1_1-xxl`, encoder only) on one chip in BF16, over the
//! pipeline's 512 padded prompt tokens.
//!
//! - Each block is one launch: RMS norm, self-attention with T5's learned relative position bias
//!   and no score scaling, the residual; RMS norm, the gated tanh-GELU feed-forward, the residual.
//!   The embedding gather and the final norm are launches of their own.
//! - The position bias depends only on the query and key positions, so it is computed on host
//!   once, from block 0's bucket table, as FP32 `[heads, queries, keys]`; every block adds it.
//! - Attention runs on row projections, eight heads at a time for the scores: a group's queries,
//!   block-diagonal, each head's rows holding its features alone, projected by the group's keys as
//!   coefficients are every head's scores, in FP32, one projection for the eight; a head's queries
//!   alone contract over only 64 features, a projection's slowest shape. The bias is added and
//!   each row's softmax taken for the group at once. The weighted values are, head by head, the
//!   weights projected by the head's transposed values. The transposed values come out of one
//!   projection: the value coefficients' rows projected by the normed rows as coefficients. A
//!   projection writes at least 128 outputs, so each head's weights project by its pair's values
//!   and keep the head's half.
//!
//! Source: https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/models/t5/modeling_t5.py

use crate::Op;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::index::gather::Gather;
use crate::ops::linear::{Linear, rows};
use crate::ops::normalization::{RmsNorm, Softmax};
use crate::ops::pointwise::activation::NewGelu;
use crate::ops::pointwise::add::Add;
use crate::ops::pointwise::multiply::Multiply;
use crate::tensor::form::Weight;
use furiosa_opt_std::prelude::*;
use safetensors::Dtype;

axis!(
    /// Features of an encoder row: `d_model`.
    Model = 4096
);
axis!(
    /// Features of every head's queries, keys or values: `num_heads * d_kv`.
    Inner = 4096
);
axis!(
    /// Features of the gated feed-forward: `d_ff`.
    Gated = 10240
);
axis!(
    /// Features of a head: `d_kv`.
    Dim = 64
);
axis!(
    /// Features of two adjacent heads, the fewest outputs a projection writes.
    HeadPair = 128
);
axis!(
    /// Pairs of adjacent heads.
    Pairs = 32
);
axis!(
    /// The heads: `num_heads`.
    Heads = 64
);
axis!(
    /// Query rows: the padded prompt tokens.
    Tokens = 512
);
axis!(
    /// Key rows: the same tokens, as a projection's outputs.
    Keys = 512
);
axis!(
    /// Heads whose scores one projection computes.
    Grouped = 8
);
axis!(
    /// The groups of heads.
    Groups = 8
);
axis!(
    /// A group's query rows: each head's tokens, head-major.
    GroupRows = 4096
);
axis!(
    /// A group's features: each head's, in order.
    GroupFeatures = 512
);
axis!(
    /// Token ids of the vocabulary: `vocab_size`.
    Vocabulary = 32128
);

/// Buckets of the relative positions: `relative_attention_num_buckets`.
pub const BUCKETS: usize = 32;
/// The distance past which relative positions share the last bucket: `relative_attention_max_distance`.
pub const DISTANCE: usize = 128;

/// Rows of `W` features over the prompt's tokens.
pub type Rows<W = Model> = HbmTensor<bf16, m![1], m![Tokens, W]>;
/// Rows of every head's features, head-major.
type HeadMajor =
    HbmTensor<bf16, m![1], m![Inner / ({ Symbol<Dim> }), Tokens, Inner % ({ Symbol<Dim> })]>;
/// T5's RMS norm, epsilon 1e-6, under `weight`.
pub type Norm = RmsNorm<Model, { crate::ops::normalization::EPSILON }, m![1], Weight<m![Model]>>;

/// The position bias every block adds to its scores: FP32 `[heads, queries, keys]`; and the
/// zeros a group's block-diagonal queries start from.
#[derive(DeviceSend)]
pub struct PositionBias(
    pub HbmTensor<f32, m![1], m![Heads, Tokens, Keys]>,
    pub HbmTensor<bf16, m![1], m![GroupRows, GroupFeatures]>,
);

/// Self-attention's projections, none biased: `q`, `k`, `o` as coefficients; `v` as rows.
#[derive(DeviceSend, Load)]
pub struct SelfAttention {
    pub q: Linear<Model, Inner>,
    pub k: Linear<Model, Inner>,
    #[load(rename = "v.weight")]
    pub v: HbmTensor<bf16, m![1], m![Inner, Model]>,
    pub o: Linear<Inner, Model>,
}

/// The gated feed-forward: `wo(gelu(wi_0 x) * wi_1 x)`.
#[derive(DeviceSend, Load)]
pub struct DenseGatedActDense {
    pub wi_0: Linear<Model, Gated>,
    pub wi_1: Linear<Model, Gated>,
    pub wo: Linear<Gated, Model>,
}

/// An encoder block.
#[derive(DeviceSend, Load)]
pub struct Block {
    #[load(rename = "layer.0.layer_norm")]
    pub attention_norm: Norm,
    #[load(rename = "layer.0.SelfAttention")]
    pub attention: SelfAttention,
    #[load(rename = "layer.1.layer_norm")]
    pub ff_norm: Norm,
    #[load(rename = "layer.1.DenseReluDense")]
    pub ff: DenseGatedActDense,
}

/// The token table: `shared`.
#[derive(DeviceSend, Load)]
pub struct Embedding {
    #[load(rename = "weight")]
    pub table: HbmTensor<bf16, m![1], m![Vocabulary, Model]>,
}

/// Each token's byte offset in the table, from its id.
pub type Offsets = HbmTensor<i32, m![1], m![Tokens]>;

impl Embedding {
    /// The rows of the tokens at `offsets`.
    pub fn forward(&self, device: &mut Device, offsets: &Offsets) -> Rows {
        Gather.forward(device, (&self.table, offsets))
    }
}

impl Block {
    /// The block's rows: attention, then the feed-forward, each added to its input.
    pub fn forward(&self, device: &mut Device, bias: &PositionBias, x: &Rows) -> Rows {
        let normed = self.attention_norm.forward(&mut *device, x);
        let attended = self.attention.forward(&mut *device, bias, &normed);
        let x = Add.forward(&mut *device, (x, &attended));
        let normed = self.ff_norm.forward(&mut *device, &x);
        let f = &self.ff;
        let gate: Rows<Gated> = f.wi_0.forward(&mut *device, &normed);
        let up: Rows<Gated> = f.wi_1.forward(&mut *device, &normed);
        let active = NewGelu.forward(&mut *device, &gate);
        let product = Multiply.forward(&mut *device, (&active, &up));
        let out: Rows = f.wo.forward(&mut *device, &product);
        Add.forward(device, (&x, &out))
    }
}

impl SelfAttention {
    /// `o` of every head's softmax(q kᵀ + bias) v.
    fn forward(&self, device: &mut Device, bias: &PositionBias, normed: &Rows) -> Rows {
        let (mut query, mut key): (HeadMajor, Rows<Inner>) = (HbmTensor::new(), HbmTensor::new());
        rows::Projection::new(self.q.tensor(), &()).forward(&mut *device, (normed, &mut query));
        rows::Projection::new(self.k.tensor(), &()).forward(&mut *device, (normed, &mut key));
        // SAFETY: head-major rows are each head's rows in order; only the axes are renamed.
        let query: HbmTensor<bf16, m![1], m![Heads, Tokens, Dim]> = unsafe { query.reshape() };
        // The normed rows as coefficients project the value coefficients' rows: each head's values
        // transposed, `[features, keys]`.
        // SAFETY: the rows are read, not written, while the alias lives; only the axis is renamed.
        let tokens: HbmTensor<bf16, m![1], m![Keys, Model]> =
            unsafe { normed.view().alias::<m![1], m![Keys, Model]>() };
        let mut transposed: HbmTensor<bf16, m![1], m![Inner, Keys]> = HbmTensor::new();
        rows::Projection::<Model, Keys, Inner, m![1], ()>::new(&tokens, &())
            .forward(&mut *device, (&self.v, &mut transposed));
        // Zeros outside each head's block: every group writes the same blocks.
        let mut diagonal: HbmTensor<bf16, m![1], m![GroupRows, GroupFeatures]> = HbmTensor::new();
        bias.1
            .view()
            .to_hbm_view(&mut device.tdma, diagonal.view_mut());
        let mut attended: Rows<Inner> = HbmTensor::new();
        for group in 0..Groups::SIZE {
            for within in 0..Grouped::SIZE {
                let head = group * Grouped::SIZE + within;
                let source = head_rows(&query, head);
                // SAFETY: the head's block is its rows' features of the head, in order.
                let target = unsafe {
                    diagonal
                        .view_mut()
                        .tile::<m![GroupRows], { Tokens::SIZE }, m![
                            GroupRows = ({ Symbol<Tokens> }) #{!} GroupRows,
                            GroupFeatures
                        ]>(within * Tokens::SIZE)
                        .tile::<m![GroupFeatures], { Dim::SIZE }, m![
                            GroupRows = ({ Symbol<Tokens> }) #{!} GroupRows,
                            GroupFeatures = Dim #{!} GroupFeatures
                        ]>(within * Dim::SIZE)
                        .reshape::<m![1], m![{ Symbol<Tokens> } #{!} GroupRows, Dim #{!} GroupFeatures]>()
                };
                source.view().to_hbm_view(&mut device.tdma, target);
            }
            // A projection's coefficients are contiguous: the group's key columns gathered.
            let mut keys: HbmTensor<bf16, m![1], m![Keys, GroupFeatures]> = HbmTensor::new();
            let source = key.view().tile::<m![Inner], { GroupFeatures::SIZE }, m![
                Tokens,
                Inner = ({ Symbol<GroupFeatures> }) # Inner
            ]>(group * GroupFeatures::SIZE);
            // SAFETY: the tile is every key row's features of the group; only the axes are renamed.
            let source = unsafe { source.reshape::<m![1], m![Keys, GroupFeatures # Inner]>() };
            source.to_hbm_view(&mut device.tdma, keys.view_mut());
            let mut scores: HbmTensor<f32, m![1], m![GroupRows, Keys]> = HbmTensor::new();
            rows::Projection::<GroupFeatures, Keys, GroupRows, m![1], (), f32>::new(&keys, &())
                .forward(&mut *device, (&diagonal, &mut scores));
            // SAFETY: a group's bias is contiguous and only read.
            let offset: HbmTensor<f32, m![1], m![GroupRows, Keys]> = unsafe {
                bias.0
                    .view()
                    .reshape::<m![1], m![Groups, GroupRows, Keys]>()
                    .tile::<m![Groups], 1, m![Groups = 1 # Groups, GroupRows, Keys]>(group)
                    .alias::<m![1], m![GroupRows, Keys]>()
            };
            let scores = Add.forward(&mut *device, (&scores, &offset));
            let weights: HbmTensor<bf16, m![1], m![GroupRows, Keys]> =
                Softmax.forward(&mut *device, &scores);
            for within in 0..Grouped::SIZE {
                let head = group * Grouped::SIZE + within;
                // SAFETY: a head's weights are contiguous rows of its group's, only read.
                let weights: HbmTensor<bf16, m![1], m![Tokens, Keys]> = unsafe {
                    weights
                        .view()
                        .reshape::<m![1], m![Grouped, Tokens, Keys]>()
                        .tile::<m![Grouped], 1, m![Grouped = 1 # Grouped, Tokens, Keys]>(within)
                        .alias::<m![1], m![Tokens, Keys]>()
                };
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
        }
        self.o.forward(device, &attended)
    }
}

/// The final norm: `final_layer_norm`.
#[derive(DeviceSend, Load)]
pub struct Final {
    #[load(rename = "final_layer_norm")]
    pub norm: Norm,
}

impl Final {
    pub fn forward(&self, device: &mut Device, x: &Rows) -> Rows {
        self.norm.forward(device, x)
    }
}

// # Position bias

/// The bias from block 0's `layer.0.SelfAttention.relative_attention_bias.weight`.
impl<'a> Load<&'a Checkpoint> for PositionBias {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let table = cx.field("table", "relative_attention_bias.weight", |cx| {
                let (name, view) = cx.tensor(from)?;
                if view.shape() != [BUCKETS, Heads::SIZE] {
                    return Err(LoadError::InvalidData {
                        name,
                        reason: format!("shape {:?}, the bias holds [{BUCKETS}, 64]", view.shape()),
                    });
                }
                let mut bytes = vec![0; BUCKETS * Heads::SIZE * 4];
                crate::load::tensor::convert(&mut bytes, view.data(), view.dtype(), Dtype::F32);
                Ok(bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect::<Vec<_>>())
            })?;
            let bias = cx.field("bias", "", |cx| {
                Load::load(
                    cx,
                    HostTensor::<f32, m![Heads, Tokens, Keys]>::from_vec(position_bias(&table)),
                )
            })?;
            let zeros = cx.field("zeros", "", |cx| {
                Load::load(
                    cx,
                    HostTensor::<bf16, m![GroupRows, GroupFeatures]>::from_vec(vec![
                        bf16::from_f32(0.0);
                        GroupRows::SIZE * GroupFeatures::SIZE
                    ]),
                )
            })?;
            Ok(Self(bias, zeros))
        })
    }
}

// # Launches

impl<I, E> !Op<(I, E)> for Block {}

impl<'i, 'e> crate::Module<&'i Rows, &'e PositionBias, &mut ()> for Block {
    type Output = Rows;

    fn forward(
        &self,
        device: &mut Device,
        bias: &'e PositionBias,
        _: &mut (),
        x: &'i Rows,
    ) -> Rows {
        Block::forward(self, device, bias, x)
    }
}

impl<'i> crate::Module<&'i Offsets, (), &mut ()> for Embedding {
    type Output = Rows;

    fn forward(&self, device: &mut Device, _: (), _: &mut (), offsets: &'i Offsets) -> Rows {
        Embedding::forward(self, device, offsets)
    }
}

impl<'i> crate::Module<&'i Rows, (), &mut ()> for Final {
    type Output = Rows;

    fn forward(&self, device: &mut Device, _: (), _: &mut (), x: &'i Rows) -> Rows {
        Final::forward(self, device, x)
    }
}

/// The bucket of a key `relative` positions after its query, bidirectional: half the buckets
/// for keys after it; within each half, exact distances below a quarter of the buckets and
/// logarithmically spaced ones up to [`DISTANCE`].
pub fn bucket(relative: i64) -> usize {
    let half = BUCKETS / 2;
    let mut bucket = if relative > 0 { half } else { 0 };
    let distance = relative.unsigned_abs() as usize;
    let exact = half / 2;
    bucket += if distance < exact {
        distance
    } else {
        let spaced = exact as f32
            + ((distance as f32 / exact as f32).ln() / (DISTANCE as f32 / exact as f32).ln()
                * (half - exact) as f32);
        (spaced as usize).min(half - 1)
    };
    bucket
}

/// The byte offsets of `ids`' rows in the table.
pub fn offsets(ids: &[i32]) -> Vec<i32> {
    ids.iter().map(|id| id * (Model::SIZE * 2) as i32).collect()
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

/// The bias of every head for every query and key: the bucket table's `[bucket, head]` entry.
pub fn position_bias(table: &[f32]) -> Vec<f32> {
    let mut bias = vec![0.0; Heads::SIZE * Tokens::SIZE * Keys::SIZE];
    for query in 0..Tokens::SIZE {
        for key in 0..Keys::SIZE {
            let bucket = bucket(key as i64 - query as i64);
            for head in 0..Heads::SIZE {
                bias[(head * Tokens::SIZE + query) * Keys::SIZE + key] =
                    table[bucket * Heads::SIZE + head];
            }
        }
    }
    bias
}
