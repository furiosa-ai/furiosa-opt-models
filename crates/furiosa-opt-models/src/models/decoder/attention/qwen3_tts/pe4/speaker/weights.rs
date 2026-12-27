//! 4-PE ECAPA-TDNN speaker encoder weight structs, checkpoint loaders, and host packers.

use furiosa_opt_std::prelude::*;

use super::super::super::codec::floats;
use super::super::super::speaker::{
    Aggregate, Attention, Channels, Embedding, Mel, PARTS, Squeezed, TAPS, WIDTH,
};
use super::*;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::tensor::parallel::Chip;

/// Pre-packed 4-PE ECAPA-TDNN weights under `speaker_encoder.*`.
#[derive(DeviceSend)]
pub struct SpeakerEncoderPe4 {
    pub first_w: HbmTensor<bf16, Chip, m![Channels / 32, Channels % 32, Tap5, Mel]>,
    pub first_b: HbmTensor<f32, Chip, m![Channels]>,
    pub blocks: [BlockPe4; 3],
    pub mfa_w: [HbmTensor<
        bf16,
        Chip,
        m![
            ChannelsOut / 64,
            Channels / 64,
            ChannelsOut % 64,
            Three,
            Channels % 64
        ],
    >; 3],
    pub mfa_b: [HbmTensor<f32, Chip, m![ChannelsOut]>; 3],
    pub asp_stats_w: HbmTensor<
        bf16,
        Chip,
        m![
            Attention / 16,
            Channels / 32,
            Attention % 16,
            Six,
            Channels % 32
        ],
    >,
    pub asp_tdnn_b: HbmTensor<f32, Chip, m![Attention]>,
    pub asp_frames_w: HbmTensor<
        bf16,
        Chip,
        m![
            Attention / 32,
            Channels / 64,
            Attention % 32,
            Three,
            Channels % 64
        ],
    >,
    pub asp_scores_w: [HbmTensor<bf16, Chip, m![Channels / 16, Channels % 16, Attention]>; 3],
    pub asp_scores_b: [HbmTensor<f32, Chip, m![Channels]>; 3],
    pub fc_w: HbmTensor<
        bf16,
        Chip,
        m![
            Embedding / 64,
            Channels / 64,
            Embedding % 64,
            Six,
            Channels % 64
        ],
    >,
    pub fc_b: HbmTensor<f32, Chip, m![Embedding]>,
}

/// One pre-packed 4-PE `SqueezeExcitationRes2NetBlock`.
#[derive(DeviceSend)]
pub struct BlockPe4 {
    pub tdnn1_w: HbmTensor<bf16, Chip, m![Parts8, Channels / 64, Width64, Channels % 64]>,
    pub tdnn1_b: HbmTensor<f32, Chip, m![Parts8, Width64]>,
    pub res2net_w:
        [HbmTensor<bf16, Chip, m![Width64Out / 16, Width64Out % 16, Tap3, Width64]>; PARTS - 1],
    pub res2net_b: [HbmTensor<f32, Chip, m![Width64Out]>; PARTS - 1],
    pub tdnn2_w: HbmTensor<bf16, Chip, m![Channels / 64, Parts8, Channels % 64, Width64]>,
    pub tdnn2_b: HbmTensor<f32, Chip, m![Channels]>,
    pub squeeze_w:
        HbmTensor<bf16, Chip, m![Squeezed / 16, Channels / 32, Squeezed % 16, Channels % 32]>,
    pub squeeze_b: HbmTensor<f32, Chip, m![Squeezed]>,
    pub excite_w:
        HbmTensor<bf16, Chip, m![Channels / 16, Squeezed / 32, Channels % 16, Squeezed % 32]>,
    pub excite_b: HbmTensor<f32, Chip, m![Channels]>,
}

impl<'a> Load<&'a Checkpoint> for SpeakerEncoderPe4 {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            cx.ignore("talker");
            cx.field("", "speaker_encoder", |cx| Self::read(cx, from))
        })
    }
}

impl SpeakerEncoderPe4 {
    fn read(cx: &mut Context<'_>, from: &Checkpoint) -> Result<Self, LoadError> {
        let (mel, ch, agg, attn, emb) = (
            Mel::SIZE,
            Channels::SIZE,
            Aggregate::SIZE,
            Attention::SIZE,
            Embedding::SIZE,
        );

        let w0 = floats(cx, from, "blocks.0.conv.weight", &[ch, mel, TAPS])?;
        let b0 = floats(cx, from, "blocks.0.conv.bias", &[ch])?;
        let first_w = load_t(cx, pack_conv(&w0, ch, mel, TAPS, 32))?;
        let first_b = load_t(cx, b0)?;

        let blocks = [
            BlockPe4::read(cx, from, 1)?,
            BlockPe4::read(cx, from, 2)?,
            BlockPe4::read(cx, from, 3)?,
        ];

        let wmfa = floats(cx, from, "mfa.conv.weight", &[agg, 3 * ch, 1])?;
        let bmfa = floats(cx, from, "mfa.conv.bias", &[agg])?;
        let mfa_w = [
            load_t(cx, pack_linear(&wmfa, 3 * ch, 0, 0, ch, 64, ch, 64, 3, ch))?,
            load_t(cx, pack_linear(&wmfa, 3 * ch, ch, 0, ch, 64, ch, 64, 3, ch))?,
            load_t(
                cx,
                pack_linear(&wmfa, 3 * ch, 2 * ch, 0, ch, 64, ch, 64, 3, ch),
            )?,
        ];
        let mfa_b = [
            load_t(cx, bmfa[0..ch].to_vec())?,
            load_t(cx, bmfa[ch..2 * ch].to_vec())?,
            load_t(cx, bmfa[2 * ch..3 * ch].to_vec())?,
        ];

        let wasp = floats(cx, from, "asp.tdnn.conv.weight", &[attn, 3 * agg, 1])?;
        let basp = floats(cx, from, "asp.tdnn.conv.bias", &[attn])?;
        let asp_stats_w = load_t(
            cx,
            pack_linear(&wasp, 3 * agg, 0, agg, attn, 16, ch, 32, 6, ch),
        )?;
        let asp_tdnn_b = load_t(cx, basp)?;
        let asp_frames_w = load_t(
            cx,
            pack_linear(&wasp, 3 * agg, 0, 0, attn, 32, ch, 64, 3, ch),
        )?;

        let wscores = floats(cx, from, "asp.conv.weight", &[agg, attn, 1])?;
        let bscores = floats(cx, from, "asp.conv.bias", &[agg])?;
        let asp_scores_w = [
            load_t(
                cx,
                pack_linear(&wscores, attn, 0, 0, ch, 16, attn, attn, 1, 0),
            )?,
            load_t(
                cx,
                pack_linear(&wscores, attn, ch, 0, ch, 16, attn, attn, 1, 0),
            )?,
            load_t(
                cx,
                pack_linear(&wscores, attn, 2 * ch, 0, ch, 16, attn, attn, 1, 0),
            )?,
        ];
        let asp_scores_b = [
            load_t(cx, bscores[0..ch].to_vec())?,
            load_t(cx, bscores[ch..2 * ch].to_vec())?,
            load_t(cx, bscores[2 * ch..3 * ch].to_vec())?,
        ];

        let wfc = floats(cx, from, "fc.weight", &[emb, 2 * agg, 1])?;
        let bfc = floats(cx, from, "fc.bias", &[emb])?;
        let fc_w = load_t(cx, pack_linear(&wfc, 2 * agg, 0, 0, emb, 64, ch, 64, 6, ch))?;
        let fc_b = load_t(cx, bfc)?;

        Ok(Self {
            first_w,
            first_b,
            blocks,
            mfa_w,
            mfa_b,
            asp_stats_w,
            asp_tdnn_b,
            asp_frames_w,
            asp_scores_w,
            asp_scores_b,
            fc_w,
            fc_b,
        })
    }
}

impl BlockPe4 {
    fn read(cx: &mut Context<'_>, from: &Checkpoint, at: usize) -> Result<Self, LoadError> {
        let (ch, sq) = (Channels::SIZE, Squeezed::SIZE);
        let p = format!("blocks.{at}");

        let w1 = floats(cx, from, &format!("{p}.tdnn1.conv.weight"), &[ch, ch, 1])?;
        let b1 = floats(cx, from, &format!("{p}.tdnn1.conv.bias"), &[ch])?;
        let tdnn1_w = load_t(cx, pack_linear(&w1, ch, 0, 0, ch, WIDTH, ch, 64, 1, 0))?;
        let tdnn1_b = load_t(cx, b1)?;

        let mut res2net_w_vec = Vec::with_capacity(PARTS - 1);
        let mut res2net_b_vec = Vec::with_capacity(PARTS - 1);
        for part in 0..(PARTS - 1) {
            let path = format!("{p}.res2net_block.blocks.{part}.conv");
            let wr = floats(cx, from, &format!("{path}.weight"), &[WIDTH, WIDTH, 3])?;
            let br = floats(cx, from, &format!("{path}.bias"), &[WIDTH])?;
            res2net_w_vec.push(load_t(cx, pack_conv(&wr, WIDTH, WIDTH, 3, 16))?);
            res2net_b_vec.push(load_t(cx, br)?);
        }

        let w2 = floats(cx, from, &format!("{p}.tdnn2.conv.weight"), &[ch, ch, 1])?;
        let b2 = floats(cx, from, &format!("{p}.tdnn2.conv.bias"), &[ch])?;
        let tdnn2_w = load_t(cx, pack_linear(&w2, ch, 0, 0, ch, 64, ch, WIDTH, 1, 0))?;
        let tdnn2_b = load_t(cx, b2)?;

        let ws = floats(
            cx,
            from,
            &format!("{p}.se_block.conv1.weight"),
            &[sq, ch, 1],
        )?;
        let bs = floats(cx, from, &format!("{p}.se_block.conv1.bias"), &[sq])?;
        let squeeze_w = load_t(cx, pack_linear(&ws, ch, 0, 0, sq, 16, ch, 32, 1, 0))?;
        let squeeze_b = load_t(cx, bs)?;

        let we = floats(
            cx,
            from,
            &format!("{p}.se_block.conv2.weight"),
            &[ch, sq, 1],
        )?;
        let be = floats(cx, from, &format!("{p}.se_block.conv2.bias"), &[ch])?;
        let excite_w = load_t(cx, pack_linear(&we, sq, 0, 0, ch, 16, sq, 32, 1, 0))?;
        let excite_b = load_t(cx, be)?;

        let arr_err = |what: &str| LoadError::InvalidData {
            name: p.clone(),
            reason: format!("expected 7 {what}"),
        };
        Ok(Self {
            tdnn1_w,
            tdnn1_b,
            res2net_w: res2net_w_vec
                .try_into()
                .map_err(|_| arr_err("res2net weights"))?,
            res2net_b: res2net_b_vec
                .try_into()
                .map_err(|_| arr_err("res2net biases"))?,
            tdnn2_w,
            tdnn2_b,
            squeeze_w,
            squeeze_b,
            excite_w,
            excite_b,
        })
    }
}

fn pack_conv(w: &[f32], out_n: usize, in_n: usize, taps: usize, blk: usize) -> Vec<bf16> {
    let mut out = Vec::with_capacity(out_n * taps * in_n);
    for b in 0..(out_n / blk) {
        for r in 0..blk {
            let o = b * blk + r;
            for t in 0..taps {
                for i in 0..in_n {
                    out.push(bf16::from_f32(w[(o * in_n + i) * taps + t]));
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn pack_linear(
    w: &[f32],
    in_tot: usize,
    out_off: usize,
    in_off: usize,
    out_n: usize,
    out_blk: usize,
    in_n: usize,
    in_blk: usize,
    parts: usize,
    part_stride: usize,
) -> Vec<bf16> {
    let mut out = Vec::with_capacity(out_n * parts * in_n);
    for b in 0..(out_n / out_blk) {
        for c in 0..(in_n / in_blk) {
            for r in 0..out_blk {
                let o = out_off + b * out_blk + r;
                for p in 0..parts {
                    for i in 0..in_blk {
                        let inp = in_off + p * part_stride + c * in_blk + i;
                        out.push(bf16::from_f32(w[o * in_tot + inp]));
                    }
                }
            }
        }
    }
    out
}

fn load_t<T: MaterializableScalar, E: M + 'static>(
    cx: &mut Context<'_>,
    v: Vec<T>,
) -> Result<HbmTensor<T, Chip, E>, LoadError> {
    HbmTensor::load(cx, HostTensor::<T, E>::from_vec(v))
}
