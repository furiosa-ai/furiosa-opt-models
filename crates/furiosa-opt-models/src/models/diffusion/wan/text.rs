//! Wan's UMT5-XXL prompt encoder. Each four-chip call serves one right-padded prompt.

use super::Chips;
use super::attention::PromptRows;
use super::stages::{PromptInput, TextWidth as Hidden};
use crate::load::{Checkpoint, Context, Load, LoadError, Named};
use crate::models::Family;
use crate::models::config::{self, Absent, Constant, Disabled, Enabled, Literal, Size};
use crate::modules::attention::{Context as AttentionContext, Full, Positioned, Projection};
use crate::modules::residual::Sum;
use crate::ops::index::gather::Gather;
use crate::ops::normalization::{EPSILON, UnitRmsNorm};
use crate::ops::pointwise::add::Add;
use crate::tensor::parallel::Part;
use crate::{First, Fork, Module, Op, Then};
use activation::GatedGelu;
use attention::RelativeAttention;
use furiosa_opt_std::prelude::*;
use projection::{Column, Row};
use serde::Deserialize;
use std::io;

mod activation;
mod attention;
mod normalization;
mod projection;

/// Wan's UMT5 encoder, loaded from a standalone component or a pipeline's `text_encoder`.
/// The engine runs the shared embedding, each encoder block and the final normalization.
///
/// Source: https://github.com/huggingface/transformers/blob/f324707307757d9c0b8dac1c4462eceff911fa2f/src/transformers/models/umt5/modeling_umt5.py
pub struct UMT5EncoderModel {
    shared: Shared,
    encoder: Encoder,
    unit_norm: UnitNorm,
}

impl UMT5EncoderModel {
    /// Load the weights strictly at the current scope after validating the component config.
    /// Enter the `text_encoder` field first for a merged pipeline checkpoint.
    pub(super) fn load_with_config(
        context: &mut Context<'_>,
        from: &Checkpoint,
        _: &Config,
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            Ok(Self {
                shared: cx.field("shared", "shared", |cx| Shared::load(cx, from))?,
                encoder: cx.field("encoder", "encoder", |cx| Encoder::load(cx, from))?,
                unit_norm: cx.field("unit_norm", "", |cx| UnitNorm::load(cx, from))?,
            })
        })
    }

    /// Token embedding shared by the encoder blocks.
    pub fn embedding(&self) -> &Shared {
        &self.shared
    }

    /// Encoder blocks in checkpoint order.
    pub fn blocks(&self) -> &[Block] {
        &self.encoder.block
    }

    /// Final normalization and prompt row sharding stage.
    pub fn final_norm(&self) -> &LayerNorm {
        &self.encoder.final_layer_norm
    }

    /// Unit-gain RMS weights used by the blocks and final normalization.
    pub fn unit_norm(&self) -> &UnitNorm {
        &self.unit_norm
    }
}

impl Load<&Checkpoint> for UMT5EncoderModel {
    fn load(context: &mut Context<'_>, from: &Checkpoint) -> Result<Self, LoadError> {
        let component = from.config().get("text_encoder");
        let config = Config::parse(component.unwrap_or(from.config()))
            .map_err(|error| super::located("text_encoder/config.json", error))?;
        if component.is_some() && context.name().is_empty() {
            context.field("text_encoder", "text_encoder", |cx| {
                Self::load_with_config(cx, from, &config)
            })
        } else {
            Self::load_with_config(context, from, &config)
        }
    }
}

/// Sharded token table at `shared.weight`. Every chip receives the joined hidden rows.
#[derive(DeviceSend)]
pub struct Shared {
    weight: HbmTensor<bf16, Chips, m![Vocabulary, { Symbol<LocalHidden> }]>,
}

impl Load<&Checkpoint> for Shared {
    fn load(context: &mut Context<'_>, from: &Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            cx.field("weight", "weight", |cx| {
                type Local = Symbol<LocalHidden>;
                let shards = super::reordered::<
                    bf16,
                    m![Vocabulary, Hidden],
                    m![Hidden / ({ Local }), Vocabulary, Hidden % ({ Local })],
                    m![{ Chips }, Vocabulary, { Local }],
                >(cx, from)?;
                Ok(Self {
                    weight: Load::load(cx, shards)?,
                })
            })
        })
    }
}

impl<E> Module<&Offsets, E, &mut ()> for Shared {
    type Output = HiddenRows;

    fn forward(&self, device: &mut Device, _: E, _: &mut (), offsets: &Offsets) -> HiddenRows {
        let local: Rows<Tokens, LocalHidden> =
            Op::forward(&Gather, &mut *device, (&self.weight, &offsets.0));
        type Joined = m![Tokens, { Chips }, { Symbol<LocalHidden> }];
        let mut joined = HbmTensor::<bf16, Broadcast<4>, Joined>::new();
        local
            .view()
            .to_hbm_view(&mut device.tdma, joined.view_mut());
        // SAFETY: every chip now has every row, with its four feature shards contiguous.
        unsafe { joined.reshape() }
    }
}

#[derive(Load)]
struct Encoder {
    block: [Block; LAYERS],
    final_layer_norm: LayerNorm,
}

/// Pre-norm self-attention and gated GELU, each added to the residual.
///
/// Source: https://github.com/huggingface/transformers/blob/f324707307757d9c0b8dac1c4462eceff911fa2f/src/transformers/models/umt5/modeling_umt5.py
#[derive(DeviceSend, Load)]
pub struct Block {
    #[load(rename = "layer.0")]
    attention: Normalized<Named<"SelfAttention", SelfAttention>>,
    #[load(rename = "layer.1")]
    feed_forward: Normalized<Named<"DenseReluDense", FeedForward>>,
}

type Normalized<B> = Then<Named<"layer_norm", LayerNorm>, B>;

/// Each UMT5 layer has its own relative bias. Positions leave Q and K unchanged.
type SelfAttention = Full<
    Positioned<
        Projection<
            Named<"q", Column<AttentionWidth>>,
            Named<"k", Column<AttentionWidth>>,
            Named<"v", Column<AttentionWidth>>,
        >,
        First,
    >,
    Named<"relative_attention_bias", RelativeAttention>,
    Named<"o", Row<AttentionWidth>>,
>;

/// Both column projections round before the fused GELU and product.
type FeedForward = Sum<
    Fork<(
        Named<"wi_0", Column<Intermediate>>,
        Named<"wi_1", Column<Intermediate>>,
    )>,
    Then<GatedGelu, Named<"wo", Row<Intermediate>>>,
>;

impl<'a, E> Module<BlockInput<'a>, E, &mut ()> for Block {
    type Output = HiddenRows;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (input, key_mask, unit): BlockInput<'a>,
    ) -> HiddenRows {
        let context = AttentionContext {
            positions: &(),
            write: (),
            read: key_mask,
        };
        let attention = self.attention.forward(
            &mut *device,
            &context,
            &mut Default::default(),
            (input, unit),
        );
        let hidden = Op::forward(&Add, &mut *device, (input, &attention));
        let feed_forward =
            self.feed_forward
                .forward(&mut *device, (), &mut Default::default(), (&hidden, unit));
        Op::forward(&Add, device, (&hidden, &feed_forward))
    }
}

/// UMT5 rounds the unit-normalized row to BF16 before applying the learned gain.
#[derive(DeviceSend, Load)]
pub struct LayerNorm {
    weight: HbmTensor<bf16, Chips, m![Hidden]>,
}

impl<R: AxisName> Op<(&Rows<R, Hidden>, &UnitNorm)> for LayerNorm {
    type Output = Rows<R, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        (input, unit): (&Rows<R, Hidden>, &UnitNorm),
    ) -> Self::Output {
        let normalized = Op::forward(unit, &mut *device, input);
        normalization::apply_gain(device, &normalized, &self.weight)
    }
}

impl<'a, E> Module<FinalInput<'a>, E, &mut ()> for LayerNorm {
    type Output = PromptInput;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (input, output_mask, unit): FinalInput<'a>,
    ) -> PromptInput {
        let local = shard_rows(&mut *device, input);
        let mut hidden = Op::forward(self, &mut *device, (&local, unit));
        normalization::clear_padding(device, &mut hidden, output_mask);
        hidden
    }
}

pub type HiddenRows = Rows<Tokens, Hidden>;

/// The unit-gain RMS kernel shared by all 49 normalizations.
pub type UnitNorm = UnitRmsNorm<Hidden, EPSILON, Chips>;

type BlockInput<'a> = (&'a HiddenRows, &'a KeyMask, &'a UnitNorm);
type FinalInput<'a> = (&'a HiddenRows, &'a OutputMask, &'a UnitNorm);

type Rows<R, W, D = bf16> = HbmTensor<D, Chips, m![R, W]>;

// Projection rounding and normalization both stream 16 rows, 128 features per slice.
type Cluster<R> = m![R % 16 / 8];
type Slices<R, W = Hidden> = m![R % 8, W / 128];
type Tile<R, W = Hidden, D = bf16> = DmTensor<D, Chips, Cluster<R>, Slices<R, W>, m![W % 128]>;
type Tiles<R> = m![R / 16];
type Read<R, W = Hidden> = m![R / 16 = 1 # (R / 16), R % 16, W];
type Write<R, W = Hidden> = m![R / 16 = 1 #{!} (R / 16), R % 16, W];

/// Embedding offsets constructed only from a checked prompt by [`Prompt::upload`].
#[derive(DeviceSend)]
pub struct Offsets(HbmTensor<i32, Chips, m![Tokens]>);

pub type KeyMask = HbmTensor<f32, Chips, m![Keys]>;
pub type OutputMask = HbmTensor<f32, Chips, m![PromptRows, MaskPacket]>;

/// Validated token offsets and padding for one prompt. Right padding is excluded
/// from the attention mask and the encoder output.
pub struct Prompt {
    offsets: Offsets,
    key_mask: KeyMask,
    output_mask: OutputMask,
}

/// A formatted UMT5 token sequence with only its right padding removed.
#[derive(Debug)]
pub struct TokenIds<'a>(&'a [u32]);

impl<'a> TryFrom<&'a [u32]> for TokenIds<'a> {
    type Error = io::Error;

    fn try_from(ids: &'a [u32]) -> io::Result<Self> {
        if ids.len() > Tokens::SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("UMT5 accepts at most {} token IDs", Tokens::SIZE),
            ));
        }
        let last = ids
            .iter()
            .rposition(|&id| id != PAD as u32)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "UMT5 needs a non-padding token",
                )
            })?;
        let ids = &ids[..=last];
        if let Some(id) = ids.iter().find(|&&id| id as usize >= Vocabulary::SIZE) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("UMT5 token ID {id} exceeds the checkpoint vocabulary"),
            ));
        }
        if ids[last] != EOS as u32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "UMT5 requires an end-of-sequence token before padding",
            ));
        }
        Ok(Self(ids))
    }
}

impl Prompt {
    /// The checked input to the shared embedding lookup.
    pub fn offsets(&self) -> &Offsets {
        &self.offsets
    }

    /// Exclude padded keys in every encoder block.
    pub fn key_mask(&self) -> &KeyMask {
        &self.key_mask
    }

    /// Clear the padding in the encoder output before its learned projection.
    pub fn output_mask(&self) -> &OutputMask {
        &self.output_mask
    }

    /// Upload the right-padded prompt once for the embedding, block and final launches.
    pub async fn upload(device: &mut Device, TokenIds(ids): TokenIds<'_>) -> io::Result<Self> {
        const STRIDE: i32 = (LocalHidden::SIZE * size_of::<bf16>()) as i32;
        const { assert!(Vocabulary::SIZE * STRIDE as usize <= i32::MAX as usize) };
        let offsets = HostTensor::<i32, m![Tokens]>::from_vec(
            (0..Tokens::SIZE).map(|i| ids.get(i).copied().unwrap_or(PAD as u32) as i32 * STRIDE),
        );
        let key_mask = HostTensor::<f32, m![Keys]>::from_vec(
            (0..Keys::SIZE).map(|i| if i < ids.len() { 0.0 } else { -1e9 }),
        );
        let output_mask = HostTensor::<f32, m![{ Chips }, PromptRows, MaskPacket]>::from_vec(
            (0..Tokens::SIZE).flat_map(|i| {
                let bits = if i < ids.len() { u32::MAX } else { 0 };
                [f32::from_bits(bits); MaskPacket::SIZE]
            }),
        );
        Ok(Self {
            offsets: Offsets(
                offsets
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)?,
            ),
            key_mask: key_mask
                .to_hbm(&mut device.pdma)
                .await
                .map_err(io::Error::other)?,
            output_mask: output_mask
                .to_hbm(&mut device.pdma)
                .await
                .map_err(io::Error::other)?,
        })
    }
}

axes![
    Tokens = 512,
    Keys = 512,
    Intermediate = 10240,
    Vocabulary = 256384,
    Heads = 64,
    Head = 64,
    AttentionWidth = 4096,
    Buckets = 32,
    MaskPacket = 8
];

type LocalHidden = Part<Hidden, 4>;
type LocalHeads = Part<Heads, 4>;
type LocalAttention = Part<AttentionWidth, 4>;

pub const LAYERS: usize = 24;
const DISTANCE: usize = 128;
const PAD: usize = 0;
const EOS: usize = 1;

/// Wan's UMT5 geometry, checked by [`Family::parse`] on the text encoder config.
#[derive(Clone, Copy, Debug)]
pub struct Config(());

#[derive(Deserialize)]
pub struct Hf {
    architectures: [Literal<"UMT5EncoderModel">; 1],
    model_type: Literal<"umt5">,
    #[serde(default)]
    is_decoder: Disabled,
    d_model: Size<Hidden>,
    d_ff: Size<Intermediate>,
    d_kv: Size<Head>,
    num_heads: Size<Heads>,
    num_layers: Constant<LAYERS>,
    vocab_size: Size<Vocabulary>,
    relative_attention_num_buckets: Size<Buckets>,
    relative_attention_max_distance: Constant<DISTANCE>,
    pad_token_id: Constant<PAD>,
    eos_token_id: Constant<EOS>,
    feed_forward_proj: Literal<"gated-gelu">,
    dense_act_fn: Literal<"gelu_new">,
    is_gated_act: Enabled,
    layer_norm_epsilon: f32,
    #[serde(default)]
    quantization_config: Absent,
}

impl TryFrom<Hf> for Config {
    type Error = io::Error;

    fn try_from(hf: Hf) -> io::Result<Self> {
        let Hf {
            architectures: [Literal],
            model_type: Literal,
            is_decoder: Disabled,
            d_model: Size { .. },
            d_ff: Size { .. },
            d_kv: Size { .. },
            num_heads: Size { .. },
            num_layers: Constant,
            vocab_size: Size { .. },
            relative_attention_num_buckets: Size { .. },
            relative_attention_max_distance: Constant,
            pad_token_id: Constant,
            eos_token_id: Constant,
            feed_forward_proj: Literal,
            dense_act_fn: Literal,
            is_gated_act: Enabled,
            layer_norm_epsilon,
            quantization_config: Absent,
        } = hf;
        config::compiled(
            "layer_norm_epsilon",
            layer_norm_epsilon,
            f32::from_bits(EPSILON as u32),
        )?;
        Ok(Self(()))
    }
}

impl Family for Config {
    type Hf = Hf;
}

fn shard_rows(device: &mut Device, input: &HiddenRows) -> Rows<PromptRows, Hidden> {
    const {
        assert!(Tokens::SIZE == Chips::SIZE * PromptRows::SIZE);
    }
    let mut local = Rows::<PromptRows, Hidden>::new();
    // SAFETY: all chip buffers contain the same token-major rows. Relabel the chips as
    // replicas and split the consecutive token axis into the original four row ranges.
    let replicas = unsafe {
        input
            .view()
            .reshape::<Broadcast<4>, m![{ Chips }, PromptRows, Hidden]>()
    };
    replicas.to_hbm_view(&mut device.tdma, local.view_mut());
    local
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{DEVICE, four};
    use furiosa_opt_std::runtime::launch;

    #[test]
    fn preserves_formatted_ids_up_to_the_last_non_padding_token() {
        let ids = [0, 17, 0, 1, 0, 0];
        assert_eq!(
            TokenIds::try_from(ids.as_slice()).unwrap().0,
            &[0, 17, 0, 1]
        );
        let mut full = [256_383; 512];
        full[511] = 1;
        assert_eq!(TokenIds::try_from(full.as_slice()).unwrap().0, &full);
    }

    #[test]
    fn refuses_invalid_prompts_before_upload() {
        let mut too_long = [0; 513];
        too_long[0] = 1;
        let cases: &[(&[u32], &str)] = &[
            (&[], "non-padding token"),
            (&[0, 0], "non-padding token"),
            (&too_long, "at most 512"),
            (&[17, 256_384, 1, 0], "token ID 256384"),
            (&[17, 0, 0], "end-of-sequence token"),
        ];
        for &(ids, reason) in cases {
            let error = TokenIds::try_from(ids).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert!(error.to_string().contains(reason), "{error}");
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn final_norm_preserves_prompt_order_and_clears_right_padding() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 4, pes: 8 });
        let unit = Checkpoint::default().load::<UnitNorm>(&mut device).unwrap();
        let width = Hidden::SIZE;
        // Odd BF16 significands keep the gain products away from rounding ties.
        let gain = |col: usize| 1.0 + (2 * (col % 31) + 1) as f32 / 128.0;
        let weights = (0..width).map(|col| bf16::from_f32(gain(col)));
        let weight = HostTensor::<bf16, m![Hidden]>::from_vec(weights);
        let norm = LayerNorm {
            weight: weight.to_hbm(&mut device.pdma).await.unwrap(),
        };

        // Shift the two halves each row. Both scales give exact FP32 sums of squares,
        // and the smaller one makes epsilon significant.
        let values = (0..Tokens::SIZE).flat_map(|row| {
            let scale = if row.is_multiple_of(2) {
                1.0
            } else {
                1.0 / 1024.0
            };
            (0..width).map(move |col| {
                let first = (col + 37 * row) % width < width / 2;
                bf16::from_f32(if first { -scale } else { 2.0 * scale })
            })
        });
        let rows = HostTensor::<bf16, m![Tokens, Hidden]>::from_vec(values);
        let hidden: HiddenRows = rows.to_hbm(&mut device.pdma).await.unwrap();
        let rows = rows.into_vec();

        for live in [PromptRows::SIZE + 1, Tokens::SIZE] {
            let mut ids = vec![17; live];
            ids[live - 1] = EOS as u32;
            let ids = TokenIds::try_from(ids.as_slice()).unwrap();
            let prompt = Prompt::upload(&mut device, ids).await.unwrap();
            let input = (&hidden, prompt.output_mask(), &unit);
            let actual = launch(four, (&mut device, &norm, (), &mut (), input))
                .await
                .unwrap()
                .to_host::<m![{ Chips }, PromptRows, Hidden]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();

            for (row, values) in rows.chunks_exact(width).enumerate() {
                let mean = values.iter().map(|x| x.to_f32().powi(2)).sum::<f32>() / width as f32;
                let rms = (mean + 1e-6).sqrt();
                for (col, x) in values.iter().enumerate() {
                    let expected = if row < live {
                        let normalized = bf16::from_f32(x.to_f32() / rms);
                        bf16::from_f32(normalized.to_f32() * gain(col)).to_bits()
                    } else {
                        0
                    };
                    assert_eq!(
                        actual[row * width + col].to_bits(),
                        expected,
                        "length {live}, row {row}, feature {col}"
                    );
                }
            }
        }
    }
}
