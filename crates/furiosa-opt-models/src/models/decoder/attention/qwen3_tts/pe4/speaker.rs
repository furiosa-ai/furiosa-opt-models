//! 4-PE half-chip (`m![1]`, 256 slices) single-launch fused Qwen3-TTS ECAPA-TDNN speaker encoder:
//! raw reflected log-mel frames `[S::Frames, 128]` straight to `[2048]` BF16 speaker embedding
//! in HBM with zero 64->128 padding bloat, zero full-tensor gathers, single-tile DM-sliding
//! Res2Net, `SwitchConfig::Broadcast1` projections, and zero-HBM-roundtrip ASP score->softmax.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::codec::floats;
use super::super::speaker::{
    Aggregate, Attention, Channels, Embedding, Mel, PARTS, Squeezed, TAPS, WIDTH,
};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::tensor::axis;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

axes![
    ChannelsOut = 512,
    Parts8 = 8,
    Width64 = 64,
    Width64Out = 64,
    Tap5 = 5,
    Tap3 = 3,
    Three = 3,
    Six = 6,
    Eight = 8,
    Groups66 = 66,
    StatGroups8 = 8
];

type Pe4 = m![1];

/// Launch span of mel frames on 4-PE (`512`, `768`, `1024`, or `2048`).
/// `TinyPe4`, `MidPe4`, and `ShortPe4` run in a single tile (`Tiles = 1`); `LongPe4` uses two
/// `1024`-frame tiles for large convolutions and one tile for Res2Net.
pub trait SpanPe4: Send + Sync + 'static {
    type Frames: AxisName + Send + Sync;
    type Tile: AxisName + Send + Sync;
    type ExtFirst: AxisName + Send + Sync;
    type FramedRes: AxisName + Send + Sync;
    type ExtRes: AxisName + Send + Sync;
}

pub struct TinyPe4;
pub struct MidPe4;
pub struct ShortPe4;
pub struct LongPe4;

impl SpanPe4 for TinyPe4 {
    type Frames = axis::Rows<512>;
    type Tile = axis::Rows<512>;
    type ExtFirst = axis::Rows<36>;
    type FramedRes = axis::Rows<528>;
    type ExtRes = axis::Rows<16>;
}

impl SpanPe4 for MidPe4 {
    type Frames = axis::Rows<768>;
    type Tile = axis::Rows<768>;
    type ExtFirst = axis::Rows<52>;
    type FramedRes = axis::Rows<792>;
    type ExtRes = axis::Rows<20>;
}

impl SpanPe4 for ShortPe4 {
    type Frames = axis::Rows<1024>;
    type Tile = axis::Rows<1024>;
    type ExtFirst = axis::Rows<68>;
    type FramedRes = axis::Rows<1056>;
    type ExtRes = axis::Rows<24>;
}

impl SpanPe4 for LongPe4 {
    type Frames = axis::Rows<2048>;
    type Tile = axis::Rows<1024>;
    type ExtFirst = axis::Rows<68>;
    type FramedRes = axis::Rows<2112>;
    type ExtRes = axis::Rows<40>;
}

#[derive(Clone, Debug)]
struct TilesAxis<R, T>(PhantomData<(R, T)>);
impl<R: AxisName, T: AxisName> AxisName for TilesAxis<R, T> {
    const NAME: Ident = Ident::new("TilesAxis");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(T::SIZE));
        R::SIZE / T::SIZE
    };
}
type Tiles<R, T> = Symbol<TilesAxis<R, T>>;

#[derive(Clone, Debug)]
struct DivAxis<A, const D: usize>(PhantomData<A>);
impl<A: AxisName, const D: usize> AxisName for DivAxis<A, D> {
    const NAME: Ident = Ident::new("DivAxis");
    const SIZE: usize = {
        assert!(A::SIZE.is_multiple_of(D));
        A::SIZE / D
    };
}
type Div<A, const D: usize> = Symbol<DivAxis<A, D>>;

type StatSl<T> = m![Channels / 16, T / ({ Div<T, 8> })];
type StatAll = m![Channels / 16, StatGroups8];
type StatRed = m![Channels / 16, 1 # 8];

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
        let mut p0 = Vec::with_capacity(ch * TAPS * mel);
        for b in 0..(ch / 32) {
            for w in 0..32 {
                let out = b * 32 + w;
                for t in 0..TAPS {
                    for i in 0..mel {
                        p0.push(bf16::from_f32(w0[(out * mel + i) * TAPS + t]));
                    }
                }
            }
        }
        let first_w = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Channels / 32, Channels % 32, Tap5, Mel]>::from_vec(p0),
        )?;
        let first_b = HbmTensor::load(cx, HostTensor::<f32, m![Channels]>::from_vec(b0))?;

        let blocks = [
            BlockPe4::read(cx, from, 1)?,
            BlockPe4::read(cx, from, 2)?,
            BlockPe4::read(cx, from, 3)?,
        ];

        let wmfa = floats(cx, from, "mfa.conv.weight", &[agg, 3 * ch, 1])?;
        let bmfa = floats(cx, from, "mfa.conv.bias", &[agg])?;
        let mut mfa_w_vec = Vec::with_capacity(3);
        let mut mfa_b_vec = Vec::with_capacity(3);
        for k in 0..3 {
            let mut packed = Vec::with_capacity(ch * 3 * ch);
            for b in 0..(ch / 64) {
                for c in 0..(ch / 64) {
                    for w in 0..64 {
                        let out = k * ch + b * 64 + w;
                        for src in 0..3 {
                            for i in 0..64 {
                                let inp = src * ch + c * 64 + i;
                                packed.push(bf16::from_f32(wmfa[out * (3 * ch) + inp]));
                            }
                        }
                    }
                }
            }
            mfa_w_vec.push(HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![
                        ChannelsOut / 64,
                        Channels / 64,
                        ChannelsOut % 64,
                        Three,
                        Channels % 64
                    ],
                >::from_vec(packed),
            )?);
            mfa_b_vec.push(HbmTensor::load(
                cx,
                HostTensor::<f32, m![ChannelsOut]>::from_vec(bmfa[k * ch..(k + 1) * ch].to_vec()),
            )?);
        }

        let wasp = floats(cx, from, "asp.tdnn.conv.weight", &[attn, 3 * agg, 1])?;
        let basp = floats(cx, from, "asp.tdnn.conv.bias", &[attn])?;
        let mut p_stats = Vec::with_capacity(attn * 6 * ch);
        for b in 0..(attn / 16) {
            for c in 0..(ch / 32) {
                for w in 0..16 {
                    let out = b * 16 + w;
                    for part in 0..6 {
                        for i in 0..32 {
                            let inp = agg + part * ch + c * 32 + i;
                            p_stats.push(bf16::from_f32(wasp[out * (3 * agg) + inp]));
                        }
                    }
                }
            }
        }
        let asp_stats_w = HbmTensor::load(
            cx,
            HostTensor::<
                bf16,
                m![
                    Attention / 16,
                    Channels / 32,
                    Attention % 16,
                    Six,
                    Channels % 32
                ],
            >::from_vec(p_stats),
        )?;
        let asp_tdnn_b = HbmTensor::load(cx, HostTensor::<f32, m![Attention]>::from_vec(basp))?;

        let mut p_frames = Vec::with_capacity(attn * 3 * ch);
        for b in 0..(attn / 32) {
            for c in 0..(ch / 64) {
                for w in 0..32 {
                    let out = b * 32 + w;
                    for src in 0..3 {
                        for i in 0..64 {
                            let inp = src * ch + c * 64 + i;
                            p_frames.push(bf16::from_f32(wasp[out * (3 * agg) + inp]));
                        }
                    }
                }
            }
        }
        let asp_frames_w = HbmTensor::load(
            cx,
            HostTensor::<
                bf16,
                m![
                    Attention / 32,
                    Channels / 64,
                    Attention % 32,
                    Three,
                    Channels % 64
                ],
            >::from_vec(p_frames),
        )?;

        let wscores = floats(cx, from, "asp.conv.weight", &[agg, attn, 1])?;
        let bscores = floats(cx, from, "asp.conv.bias", &[agg])?;
        let mut asp_scores_w_vec = Vec::with_capacity(3);
        let mut asp_scores_b_vec = Vec::with_capacity(3);
        for k in 0..3 {
            let mut packed = Vec::with_capacity(ch * attn);
            for b in 0..(ch / 16) {
                for w in 0..16 {
                    let out = k * ch + b * 16 + w;
                    for i in 0..attn {
                        packed.push(bf16::from_f32(wscores[out * attn + i]));
                    }
                }
            }
            asp_scores_w_vec.push(HbmTensor::load(
                cx,
                HostTensor::<bf16, m![Channels / 16, Channels % 16, Attention]>::from_vec(packed),
            )?);
            asp_scores_b_vec.push(HbmTensor::load(
                cx,
                HostTensor::<f32, m![Channels]>::from_vec(bscores[k * ch..(k + 1) * ch].to_vec()),
            )?);
        }

        let wfc = floats(cx, from, "fc.weight", &[emb, 2 * agg, 1])?;
        let bfc = floats(cx, from, "fc.bias", &[emb])?;
        let mut p_fc = Vec::with_capacity(emb * 6 * ch);
        for b in 0..(emb / 64) {
            for c in 0..(ch / 64) {
                for w in 0..64 {
                    let out = b * 64 + w;
                    for part in 0..6 {
                        for i in 0..64 {
                            let inp = part * ch + c * 64 + i;
                            p_fc.push(bf16::from_f32(wfc[out * (2 * agg) + inp]));
                        }
                    }
                }
            }
        }
        let fc_w = HbmTensor::load(
            cx,
            HostTensor::<
                bf16,
                m![
                    Embedding / 64,
                    Channels / 64,
                    Embedding % 64,
                    Six,
                    Channels % 64
                ],
            >::from_vec(p_fc),
        )?;
        let fc_b = HbmTensor::load(cx, HostTensor::<f32, m![Embedding]>::from_vec(bfc))?;

        let arr_err = |what: &str| LoadError::InvalidData {
            name: "speaker_encoder".into(),
            reason: format!("expected 3 {what}"),
        };
        Ok(Self {
            first_w,
            first_b,
            blocks,
            mfa_w: mfa_w_vec.try_into().map_err(|_| arr_err("mfa weights"))?,
            mfa_b: mfa_b_vec.try_into().map_err(|_| arr_err("mfa biases"))?,
            asp_stats_w,
            asp_tdnn_b,
            asp_frames_w,
            asp_scores_w: asp_scores_w_vec
                .try_into()
                .map_err(|_| arr_err("asp score weights"))?,
            asp_scores_b: asp_scores_b_vec
                .try_into()
                .map_err(|_| arr_err("asp score biases"))?,
            fc_w,
            fc_b,
        })
    }
}

impl BlockPe4 {
    fn read(cx: &mut Context<'_>, from: &Checkpoint, at: usize) -> Result<Self, LoadError> {
        let (ch, sq) = (Channels::SIZE, Squeezed::SIZE);
        let prefix = format!("blocks.{at}");

        let w1 = floats(
            cx,
            from,
            &format!("{prefix}.tdnn1.conv.weight"),
            &[ch, ch, 1],
        )?;
        let b1 = floats(cx, from, &format!("{prefix}.tdnn1.conv.bias"), &[ch])?;
        let mut p1 = Vec::with_capacity(ch * ch);
        for p in 0..PARTS {
            for c in 0..(ch / 64) {
                for w in 0..WIDTH {
                    let out = p * WIDTH + w;
                    for i in 0..64 {
                        p1.push(bf16::from_f32(w1[out * ch + c * 64 + i]));
                    }
                }
            }
        }
        let tdnn1_w = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Parts8, Channels / 64, Width64, Channels % 64]>::from_vec(p1),
        )?;
        let tdnn1_b = HbmTensor::load(cx, HostTensor::<f32, m![Parts8, Width64]>::from_vec(b1))?;

        let mut res2net_w_vec = Vec::with_capacity(PARTS - 1);
        let mut res2net_b_vec = Vec::with_capacity(PARTS - 1);
        for part in 0..(PARTS - 1) {
            let path = format!("{prefix}.res2net_block.blocks.{part}.conv");
            let wr = floats(cx, from, &format!("{path}.weight"), &[WIDTH, WIDTH, 3])?;
            let br = floats(cx, from, &format!("{path}.bias"), &[WIDTH])?;
            let mut pr = Vec::with_capacity(WIDTH * 3 * WIDTH);
            for blk in 0..(WIDTH / 16) {
                for w in 0..16 {
                    let out = blk * 16 + w;
                    for t in 0..3 {
                        for inp in 0..WIDTH {
                            pr.push(bf16::from_f32(wr[(out * WIDTH + inp) * 3 + t]));
                        }
                    }
                }
            }
            res2net_w_vec.push(HbmTensor::load(
                cx,
                HostTensor::<bf16, m![Width64Out / 16, Width64Out % 16, Tap3, Width64]>::from_vec(
                    pr,
                ),
            )?);
            res2net_b_vec.push(HbmTensor::load(
                cx,
                HostTensor::<f32, m![Width64Out]>::from_vec(br),
            )?);
        }

        let w2 = floats(
            cx,
            from,
            &format!("{prefix}.tdnn2.conv.weight"),
            &[ch, ch, 1],
        )?;
        let b2 = floats(cx, from, &format!("{prefix}.tdnn2.conv.bias"), &[ch])?;
        let mut p2 = Vec::with_capacity(ch * ch);
        for b in 0..(ch / 64) {
            for p in 0..PARTS {
                for w in 0..64 {
                    let out = b * 64 + w;
                    for i in 0..WIDTH {
                        p2.push(bf16::from_f32(w2[out * ch + p * WIDTH + i]));
                    }
                }
            }
        }
        let tdnn2_w = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Channels / 64, Parts8, Channels % 64, Width64]>::from_vec(p2),
        )?;
        let tdnn2_b = HbmTensor::load(cx, HostTensor::<f32, m![Channels]>::from_vec(b2))?;

        let ws = floats(
            cx,
            from,
            &format!("{prefix}.se_block.conv1.weight"),
            &[sq, ch, 1],
        )?;
        let bs = floats(cx, from, &format!("{prefix}.se_block.conv1.bias"), &[sq])?;
        let mut ps = Vec::with_capacity(sq * ch);
        for b in 0..(sq / 16) {
            for c in 0..(ch / 32) {
                for w in 0..16 {
                    let out = b * 16 + w;
                    for i in 0..32 {
                        ps.push(bf16::from_f32(ws[out * ch + c * 32 + i]));
                    }
                }
            }
        }
        let squeeze_w = HbmTensor::load(
            cx,
            HostTensor::<
                bf16,
                m![Squeezed / 16, Channels / 32, Squeezed % 16, Channels % 32],
            >::from_vec(ps),
        )?;
        let squeeze_b = HbmTensor::load(cx, HostTensor::<f32, m![Squeezed]>::from_vec(bs))?;

        let we = floats(
            cx,
            from,
            &format!("{prefix}.se_block.conv2.weight"),
            &[ch, sq, 1],
        )?;
        let be = floats(cx, from, &format!("{prefix}.se_block.conv2.bias"), &[ch])?;
        let mut pe = Vec::with_capacity(ch * sq);
        for b in 0..(ch / 16) {
            for c in 0..(sq / 32) {
                for w in 0..16 {
                    let out = b * 16 + w;
                    for i in 0..32 {
                        pe.push(bf16::from_f32(we[out * sq + c * 32 + i]));
                    }
                }
            }
        }
        let excite_w = HbmTensor::load(
            cx,
            HostTensor::<
                bf16,
                m![Channels / 16, Squeezed / 32, Channels % 16, Squeezed % 32],
            >::from_vec(pe),
        )?;
        let excite_b = HbmTensor::load(cx, HostTensor::<f32, m![Channels]>::from_vec(be))?;

        let arr_err = |what: &str| LoadError::InvalidData {
            name: prefix.clone(),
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

/// Host-prepared inputs for [`SpeakerLaunchPe4`], aliased from one single PDMA upload buffer.
#[derive(DeviceSend)]
pub struct SpeakerInputsPe4<'a, S: SpanPe4> {
    pub mels_body: &'a HbmTensor<bf16, Chip, m![{ Symbol<S::Frames> }, Mel]>,
    pub mels_halo: &'a HbmTensor<bf16, Chip, m![{ Symbol<S::Frames> }, Mel]>,
    pub mean_mask: &'a HbmTensor<f32, Chip, m![{ Symbol<S::Frames> }, 1 # 8]>,
    pub live_mask: &'a HbmTensor<f32, Chip, m![{ Symbol<S::Frames> }, 1 # 8]>,
    pub score_mask: &'a HbmTensor<f32, Chip, m![{ Symbol<S::Frames> }, 1 # 8]>,
    /// 8 source byte offsets (`4` left reflect + `4` right reflect) inside a framed Res2Net part.
    pub reflect_src: &'a HbmTensor<i32, Chip, m![Eight]>,
    /// 8 destination byte offsets (`0..4` + `4+live..4+live+4`) inside a framed Res2Net part.
    pub reflect_dst: &'a HbmTensor<i32, Chip, m![Eight]>,
}

/// Single-launch 4-PE ECAPA-TDNN module: returns `[2048]` BF16 speaker embedding directly in HBM.
#[derive(DeviceSend)]
pub struct SpeakerLaunchPe4<'a, S: SpanPe4> {
    pub encoder: &'a SpeakerEncoderPe4,
    pub marker: PhantomData<S>,
}

impl<X, S: SpanPe4> !Op<X> for SpeakerLaunchPe4<'_, S> {}

fn run_speaker_pe4<
    S: SpanPe4,
    const FRAMES: usize,
    const RW_FIRST: usize,
    const RW_RES: usize,
    const RW_STAT: usize,
>(
    enc: &SpeakerEncoderPe4,
    device: &mut Device,
    inputs: SpeakerInputsPe4<'_, S>,
) -> HbmTensor<bf16, Chip, m![Embedding]> {
    // Layer 0: single-tile (2 tiles for Long) 5-tap DM-sliding conv 128 -> 512 + ReLU.
    let x0 = run_first::<S::Frames, S::Tile, S::ExtFirst, RW_FIRST>(
        device,
        &enc.first_w,
        &enc.first_b,
        inputs.mels_body,
        inputs.mels_halo,
    );

    // Layers 1..=3: three SE-Res2Net blocks at dilations 2, 3, 4.
    let b1 = run_se_res2net_block::<
        S::Frames,
        S::Tile,
        S::FramedRes,
        S::ExtRes,
        FRAMES,
        RW_RES,
        RW_STAT,
        2,
    >(
        device,
        &enc.blocks[0],
        &x0,
        inputs.mean_mask,
        inputs.reflect_src,
        inputs.reflect_dst,
    );
    drop(x0);
    let b2 = run_se_res2net_block::<
        S::Frames,
        S::Tile,
        S::FramedRes,
        S::ExtRes,
        FRAMES,
        RW_RES,
        RW_STAT,
        3,
    >(
        device,
        &enc.blocks[1],
        &b1,
        inputs.mean_mask,
        inputs.reflect_src,
        inputs.reflect_dst,
    );
    let b3 = run_se_res2net_block::<
        S::Frames,
        S::Tile,
        S::FramedRes,
        S::ExtRes,
        FRAMES,
        RW_RES,
        RW_STAT,
        4,
    >(
        device,
        &enc.blocks[2],
        &b2,
        inputs.mean_mask,
        inputs.reflect_src,
        inputs.reflect_dst,
    );

    // MFA: [b1, b2, b3] -> 3 x [S::Frames, 512] + ReLU (Broadcast1, single-tile).
    let agg0 =
        run_mfa_group::<S::Frames, S::Tile>(device, &enc.mfa_w[0], &enc.mfa_b[0], [&b1, &b2, &b3]);
    let agg1 =
        run_mfa_group::<S::Frames, S::Tile>(device, &enc.mfa_w[1], &enc.mfa_b[1], [&b1, &b2, &b3]);
    let agg2 =
        run_mfa_group::<S::Frames, S::Tile>(device, &enc.mfa_w[2], &enc.mfa_b[2], [&b1, &b2, &b3]);
    drop(b1);
    drop(b2);
    drop(b3);

    // ASP step 1: unweighted masked mean and std of agg[0..3] (single HBM load per group).
    let mut unwt_stats: HbmTensor<bf16, Chip, m![Six, Channels]> = HbmTensor::new();
    let aggs = [&agg0, &agg1, &agg2];
    #[unroll]
    for k in 0..3 {
        let (m_k, s_k) =
            unweighted_mean_std::<S::Frames, S::Tile>(device, aggs[k], inputs.mean_mask);
        m_k.view().to_hbm_view(
            &mut device.tdma,
            unwt_stats
                .view_mut()
                .tile::<m![Six], 1, m![Six = 1 #{!} 6, Channels]>(k),
        );
        s_k.view().to_hbm_view(
            &mut device.tdma,
            unwt_stats
                .view_mut()
                .tile::<m![Six], 1, m![Six = 1 #{!} 6, Channels]>(3 + k),
        );
    }

    // ASP step 2: const_vec = asp.tdnn.bias + sum(unwt_stats @ W_stats) -> [Attention] FP32.
    let const_vec = run_asp_stats_const(device, &enc.asp_stats_w, &enc.asp_tdnn_b, &unwt_stats);
    drop(unwt_stats);

    // ASP step 3: attn_hidden = tanh(relu(agg @ W_frames + const_vec)) -> [S::Frames, 128] BF16.
    let attn_hidden =
        run_asp_frames::<S::Frames, S::Tile>(device, &enc.asp_frames_w, &const_vec, aggs);
    drop(const_vec);

    // ASP step 4: fused zero-HBM-roundtrip score projection -> softmax -> weighted mean & std.
    let mut pooled: HbmTensor<bf16, Chip, m![Six, Channels]> = HbmTensor::new();
    #[unroll]
    for k in 0..3 {
        let (wm_k, ws_k) = fused_asp_scores_and_stats::<S::Frames, S::Tile, RW_STAT>(
            device,
            &enc.asp_scores_w[k],
            &enc.asp_scores_b[k],
            &attn_hidden,
            aggs[k],
            inputs.score_mask,
            inputs.live_mask,
        );
        wm_k.view().to_hbm_view(
            &mut device.tdma,
            pooled
                .view_mut()
                .tile::<m![Six], 1, m![Six = 1 #{!} 6, Channels]>(k),
        );
        ws_k.view().to_hbm_view(
            &mut device.tdma,
            pooled
                .view_mut()
                .tile::<m![Six], 1, m![Six = 1 #{!} 6, Channels]>(3 + k),
        );
    }
    drop(attn_hidden);
    drop(agg0);
    drop(agg1);
    drop(agg2);

    // Final FC: single-TRF 6-part matvec [Six, 512] -> [2048] BF16.
    run_fc(device, &enc.fc_w, &enc.fc_b, &pooled)
}

macro_rules! impl_speaker_launch {
    ($span:ty, $frames:literal, $rw_first:literal, $rw_res:literal, $rw_stat:literal) => {
        impl<'x, E> Module<SpeakerInputsPe4<'x, $span>, E, &mut ()>
            for SpeakerLaunchPe4<'_, $span>
        {
            type Output = HbmTensor<bf16, Chip, m![Embedding]>;

            fn forward(
                &self,
                device: &mut Device,
                _: E,
                _: &mut (),
                inputs: SpeakerInputsPe4<'x, $span>,
            ) -> Self::Output {
                run_speaker_pe4::<$span, $frames, $rw_first, $rw_res, $rw_stat>(
                    self.encoder,
                    device,
                    inputs,
                )
            }
        }
    };
}

impl_speaker_launch!(TinyPe4, 512, 32, 8, 64);
impl_speaker_launch!(MidPe4, 768, 48, 12, 96);
impl_speaker_launch!(ShortPe4, 1024, 64, 16, 128);
impl_speaker_launch!(LongPe4, 2048, 64, 32, 128);

/// Layer 0: 5-tap DM-sliding conv `128 -> 512` + bias + ReLU, single hoisted TRF (`20,480 <= 32,768`).
fn run_first<R: AxisName, T: AxisName, Ext: AxisName, const RW: usize>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chip, m![Channels / 32, Channels % 32, Tap5, Mel]>,
    bias: &HbmTensor<f32, Chip, m![Channels]>,
    body: &HbmTensor<bf16, Chip, m![R, Mel]>,
    halo: &HbmTensor<bf16, Chip, m![R, Mel]>,
) -> HbmTensor<bf16, Chip, m![R, Channels]> {
    const {
        assert!(RW == T::SIZE / 16);
        assert!(Ext::SIZE == RW + 4);
    }
    type RwAx<T> = Div<T, 16>;
    type Sl<T> = m![T / ({ RwAx<T> }), Channels / 32];

    let bias_dm: DmTensor<f32, Chip, Pe4, Sl<T>, m![Channels % 32]> = bias.to_dm(&mut device.tdma);
    let bias_vrf: VrfTensor<f32, Chip, Pe4, Sl<T>, m![Channels % 32]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![Channels % 32 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 32 / 8], m![Channels % 8]>()
        .to_vrf();

    let w_dm: DmTensor<bf16, Chip, Pe4, Sl<T>, m![Channels % 32, Tap5, Mel]> =
        weight.to_dm(&mut device.tdma);
    let w_trf: TrfTensor<
        bf16,
        Chip,
        Pe4,
        Sl<T>,
        m![Channels % 8],
        m![Channels % 32 / 8, Tap5, Mel / 16, Mel % 16 # 16],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Channels % 8, Channels % 32 / 8, Tap5, Mel / 16], m![Mel % 16]>()
        .collect::<m![Channels % 8, Channels % 32 / 8, Tap5, Mel / 16], m![Mel % 16 # 16]>()
        .to_trf();
    drop(w_dm);

    // SAFETY: `R == Tiles<R, T> * T`.
    let body_view: HbmTensorView<'_, bf16, Chip, m![{ Tiles<R, T> }, T, Mel]> =
        unsafe { body.view().reshape() };
    let halo_view: HbmTensorView<'_, bf16, Chip, m![{ Tiles<R, T> }, T, Mel]> =
        unsafe { halo.view().reshape() };
    let mut output: HbmTensor<bf16, Chip, m![{ Tiles<R, T> }, T, Channels]> = HbmTensor::new();

    for at in 0..TilesAxis::<R, T>::SIZE {
        let h_dm: DmTensor<bf16, Chip, Pe4, Sl<T>, m![T % ({ RwAx<T> }) = 4, Mel]> = halo_view
            .tile::<m![{ Tiles<R, T> }], 1, m![{ Tiles<R, T> } = 1 # ({ Tiles<R, T> }), T, Mel]>(at)
            .tile::<m![T % ({ RwAx<T> })], 4, m![
                { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                T / ({ RwAx<T> }),
                T % ({ RwAx<T> }) = 4 # ({ RwAx<T> }),
                Mel
            ]>(0)
            .to_dm(&mut device.tdma);
        // SAFETY: contiguous `4 * 128` elements on identical slices.
        let h_ext: DmTensor<bf16, Chip, Pe4, Sl<T>, m![Ext = 4, Mel]> = unsafe { h_dm.reshape() };

        let b_dm: DmTensor<bf16, Chip, Pe4, Sl<T>, m![T % ({ RwAx<T> }), Mel]> = body_view
            .tile::<m![{ Tiles<R, T> }], 1, m![{ Tiles<R, T> } = 1 # ({ Tiles<R, T> }), T, Mel]>(at)
            .to_dm(&mut device.tdma);
        // SAFETY: contiguous `RW * 128` elements on identical slices.
        let b_ext: DmTensor<bf16, Chip, Pe4, Sl<T>, m![Ext = { RW }, Mel]> =
            unsafe { b_dm.reshape() };

        let mut ext_dm: DmTensor<bf16, Chip, Pe4, Sl<T>, m![Ext, Mel]> = DmTensor::new();
        device
            .main
            .begin(h_ext.view())
            .fetch::<m![Ext = 4, Mel / 16], m![Mel % 16]>()
            .collect::<m![Ext = 4, Mel / 16], m![Mel % 16]>()
            .commit_trim::<m![Mel % 16]>()
            .commit_view(
                ext_dm
                    .view_mut()
                    .tile::<m![Ext], 4, m![Ext = 4 #{!} Ext, Mel]>(0),
            );
        drop(h_ext);
        device
            .main
            .begin(b_ext.view())
            .fetch::<m![Ext = { RW }, Mel / 16], m![Mel % 16]>()
            .collect::<m![Ext = { RW }, Mel / 16], m![Mel % 16]>()
            .commit_trim::<m![Mel % 16]>()
            .commit_view(
                ext_dm
                    .view_mut()
                    .tile::<m![Ext], RW, m![Ext = { RW } #{!} Ext, Mel]>(4),
            );
        drop(b_ext);

        let mut col5_ext: DmTensor<bf16, Chip, Pe4, Sl<T>, m![Tap5, Ext = { RW }, Mel]> =
            DmTensor::new();
        #[unroll]
        for tap in 0..5 {
            device
                .main
                .begin(
                    ext_dm
                        .view()
                        .tile::<m![Ext], RW, m![Ext = { RW } # Ext, Mel]>(tap),
                )
                .fetch::<m![Ext = { RW }, Mel / 16], m![Mel % 16]>()
                .collect::<m![Ext = { RW }, Mel / 16], m![Mel % 16]>()
                .commit_trim::<m![Mel % 16]>()
                .commit_view(col5_ext.view_mut().tile::<m![Tap5], 1, m![
                    Tap5 = 1 #{!} 5,
                    Ext = { RW },
                    Mel
                ]>(tap));
        }
        drop(ext_dm);

        // SAFETY: contiguous `5 * RW * 128` elements on identical slices.
        let col5: DmTensor<bf16, Chip, Pe4, Sl<T>, m![Tap5, T % ({ RwAx<T> }), Mel]> =
            unsafe { col5_ext.reshape() };

        let result: DmTensor<bf16, Chip, Pe4, Sl<T>, m![T % ({ RwAx<T> }), Channels % 32]> = device
            .main
            .begin(col5.view())
            .fetch::<m![T % ({ RwAx<T> }), Channels % 32 / 8, Tap5, Mel / 16], m![Mel % 16]>()
            .collect::<
                m![T % ({ RwAx<T> }), Channels % 32 / 8, Tap5, Mel / 16],
                m![Mel % 16 # 16],
            >()
            .contract_outer::<
                m![T % ({ RwAx<T> }), Channels % 32 / 8, Tap5, Mel / 16],
                m![Mel % 16 # 16],
                _,
                _,
                _,
            >(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![T % ({ RwAx<T> }), Channels % 32 / 8]>()
            .contract_lane::<m![T % ({ RwAx<T> }), Channels % 32 / 8], m![Channels % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
            .vector_clip(ClipBinaryOpF32::Max, 0.0_f32)
            .vector_final()
            .cast::<bf16, m![Channels % 8 # 16]>()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        drop(col5);

        result.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<m![{ Tiles<R, T> }], 1, m![
                { Tiles<R, T> } = 1 #{!} ({ Tiles<R, T> }),
                T,
                Channels
            ]>(at),
        );
    }

    // SAFETY: `Tiles<R, T> * T == R`.
    unsafe { output.reshape() }
}

/// One `SqueezeExcitationRes2NetBlock`: `tdnn1 -> 7x DM-sliding res2net -> tdnn2 -> SE -> + residual`.
#[allow(clippy::too_many_arguments)]
fn run_se_res2net_block<
    R: AxisName,
    T: AxisName,
    Framed: AxisName,
    Ext: AxisName,
    const R_LEN: usize,
    const RW_RES: usize,
    const RW_STAT: usize,
    const D: usize,
>(
    device: &mut Device,
    block: &BlockPe4,
    x_in: &HbmTensor<bf16, Chip, m![R, Channels]>,
    mean_mask: &HbmTensor<f32, Chip, m![R, 1 # 8]>,
    reflect_src: &HbmTensor<i32, Chip, m![Eight]>,
    reflect_dst: &HbmTensor<i32, Chip, m![Eight]>,
) -> HbmTensor<bf16, Chip, m![R, Channels]> {
    let parts = run_tdnn1::<R, T>(device, &block.tdnn1_w, &block.tdnn1_b, x_in);
    let outs = run_res2net::<R, Framed, Ext, R_LEN, RW_RES, D>(
        device,
        &block.res2net_w,
        &block.res2net_b,
        &parts,
        reflect_src,
        reflect_dst,
    );
    drop(parts);
    let after = run_tdnn2::<R, T>(device, &block.tdnn2_w, &block.tdnn2_b, &outs);
    drop(outs);
    let mean = masked_mean::<R, T>(device, &after, mean_mask);
    let squeezed = run_squeeze(device, &block.squeeze_w, &block.squeeze_b, &mean);
    drop(mean);
    let gate = run_excite(device, &block.excite_w, &block.excite_b, &squeezed);
    drop(squeezed);
    run_gate_residual::<R, T, RW_STAT>(device, &after, &gate, x_in)
}

/// `tdnn1`: `[R, 512] -> [Parts8, R, Width64]` + bias + ReLU using `SwitchConfig::Broadcast1` (8x
/// less HBM read traffic, single tile for Tiny/Mid/Short).
fn run_tdnn1<R: AxisName, T: AxisName>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chip, m![Parts8, Channels / 64, Width64, Channels % 64]>,
    bias: &HbmTensor<f32, Chip, m![Parts8, Width64]>,
    x_in: &HbmTensor<bf16, Chip, m![R, Channels]>,
) -> HbmTensor<bf16, Chip, m![Parts8, R, Width64]> {
    type RwAx<T> = Div<T, 4>;
    type Sl<T> = m![T / ({ RwAx<T> }), Parts8, Channels / 64];
    type SrcSl<T> = m![T / ({ RwAx<T> }), T % 8, Channels / 64];
    type Red<T> = m![T / ({ RwAx<T> }), Parts8, 1 # 8];

    let bias_dm: DmTensor<f32, Chip, Pe4, Red<T>, m![Width64]> = bias.to_dm(&mut device.tdma);
    let bias_vrf: VrfTensor<f32, Chip, Pe4, Red<T>, m![Width64]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![Width64 / 8], m![Width64 % 8]>()
        .collect::<m![Width64 / 8], m![Width64 % 8]>()
        .to_vrf();

    let w_dm: DmTensor<bf16, Chip, Pe4, Sl<T>, m![Width64, Channels % 64]> =
        weight.to_dm(&mut device.tdma);
    let w_trf: TrfTensor<
        bf16,
        Chip,
        Pe4,
        Sl<T>,
        m![Width64 % 8],
        m![Width64 / 8, Channels % 64 / 16, Channels % 16 # 16],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Width64 % 8, Width64 / 8, Channels % 64 / 16], m![Channels % 16]>()
        .collect::<m![Width64 % 8, Width64 / 8, Channels % 64 / 16], m![Channels % 16 # 16]>()
        .to_trf();
    drop(w_dm);

    // SAFETY: `R == Tiles<R, T> * T`.
    let x_tiled: HbmTensorView<'_, bf16, Chip, m![{ Tiles<R, T> }, T, Channels]> =
        unsafe { x_in.view().reshape() };
    let mut out_tiled: HbmTensor<bf16, Chip, m![Parts8, { Tiles<R, T> }, T, Width64]> =
        HbmTensor::new();

    for at in 0..TilesAxis::<R, T>::SIZE {
        let x_src: DmTensor<bf16, Chip, Pe4, SrcSl<T>, m![T % ({ RwAx<T> }) / 8, Channels % 64]> =
            x_tiled
                .tile::<m![{ Tiles<R, T> }], 1, m![
                    { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                    T,
                    Channels
                ]>(at)
                .to_dm(&mut device.tdma);

        let out_dm: DmTensor<bf16, Chip, Pe4, Red<T>, m![T % ({ RwAx<T> }) / 8, T % 8, Width64]> =
            device
                .main
                .begin(x_src.view())
                .fetch::<m![T % ({ RwAx<T> }) / 8, Channels % 64 / 16], m![Channels % 16]>()
                .switch::<Sl<T>, m![T % ({ RwAx<T> }) / 8, Channels % 64 / 16, T % 8]>(
                    SwitchConfig::Broadcast1 {
                        slice1: 8,
                        slice0: 8,
                    },
                )
                .collect::<
                    m![T % ({ RwAx<T> }) / 8, Channels % 64 / 16, T % 8],
                    m![Channels % 16 # 16],
                >()
                .contract_outer::<
                    m![T % ({ RwAx<T> }) / 8, Channels % 64 / 16, T % 8, Width64 / 8],
                    m![Channels % 16 # 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![T % ({ RwAx<T> }) / 8, T % 8, Width64 / 8]>()
                .contract_lane::<m![T % ({ RwAx<T> }) / 8, T % 8, Width64 / 8], m![Width64 % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_inter_slice_reduce::<Red<T>, m![T % ({ RwAx<T> }) / 8, T % 8, Width64 / 8]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
                .vector_clip(ClipBinaryOpF32::Max, 0.0_f32)
                .vector_final()
                .cast::<bf16, m![Width64 % 8 # 16]>()
                .commit_trim::<m![Width64 % 8]>()
                .commit();

        out_dm.view().to_hbm_view(
            &mut device.tdma,
            out_tiled.view_mut().tile::<m![{ Tiles<R, T> }], 1, m![
                Parts8,
                { Tiles<R, T> } = 1 #{!} ({ Tiles<R, T> }),
                T,
                Width64
            ]>(at),
        );
    }

    // SAFETY: `Tiles<R, T> * T == R`.
    unsafe { out_tiled.reshape() }
}

/// 7-stage single-tile DM-sliding Res2Net (`64` row groups x `4` channel blocks = `256` slices):
/// `framed` is `[Groups66, RW, Width64]` (group 0 = left pad, groups 1..65 = body, group 65 = right
/// pad). Reflects only the 8 boundary rows (`4` left + `4` right) via 8-slice gather+scatter, loads
/// `[4, RW, 4]` contiguously into DM, runs 1 hoisted-TRF 3-tap contraction for all `R` frames,
/// stores directly into `outs[p]`, and fuses the next-part residual add directly into `framed[1..65]`.
fn run_res2net<
    R: AxisName,
    Framed: AxisName,
    Ext: AxisName,
    const R_LEN: usize,
    const RW: usize,
    const D: usize,
>(
    device: &mut Device,
    weights: &[HbmTensor<bf16, Chip, m![Width64Out / 16, Width64Out % 16, Tap3, Width64]>;
         PARTS - 1],
    biases: &[HbmTensor<f32, Chip, m![Width64Out]>; PARTS - 1],
    parts: &HbmTensor<bf16, Chip, m![Parts8, R, Width64]>,
    reflect_src: &HbmTensor<i32, Chip, m![Eight]>,
    reflect_dst: &HbmTensor<i32, Chip, m![Eight]>,
) -> HbmTensor<bf16, Chip, m![Parts8, R, Width64]> {
    const {
        assert!(R_LEN == R::SIZE);
        assert!(RW == R::SIZE / 64);
        assert!(Framed::SIZE == Groups66::SIZE * RW);
        assert!(Ext::SIZE == RW + 8);
        assert!(D >= 2 && D <= 4);
    }
    type RwAx<R> = Div<R, 64>;
    type Sl = m![Groups66 = 64, Width64Out / 16];
    type SlIn<R> = m![R / ({ RwAx<R> }), Width64 / 16];
    type SlIn66 = m![Groups66 = 64, Width64 / 16];

    let mut outs: HbmTensor<bf16, Chip, m![Parts8, R, Width64]> = HbmTensor::new();
    // Part 0 passes through untouched.
    parts
        .view()
        .tile::<m![Parts8], 1, m![Parts8 = 1 # 8, R, Width64]>(0)
        .to_hbm_view(
            &mut device.tdma,
            outs.view_mut()
                .tile::<m![Parts8], 1, m![Parts8 = 1 #{!} 8, R, Width64]>(0),
        );

    // One reusable framed buffer `[Groups66, RW, 64]` BF16 for all 7 stages.
    let mut framed: HbmTensor<bf16, Chip, m![Groups66, R % ({ RwAx<R> }), Width64]> =
        HbmTensor::new();
    // Seed body groups `1..65` with `parts[1]`.
    {
        let p1_dm: DmTensor<bf16, Chip, Pe4, SlIn<R>, m![R % ({ RwAx<R> }), Width64 % 16]> = parts
            .view()
            .tile::<m![Parts8], 1, m![Parts8 = 1 # 8, R, Width64]>(1)
            .to_dm(&mut device.tdma);
        // SAFETY: `R / RW == 64 == Groups66 = 64`, identical 256-slice ownership.
        let p1_66: DmTensor<bf16, Chip, Pe4, SlIn66, m![R % ({ RwAx<R> }), Width64 % 16]> =
            unsafe { p1_dm.reshape() };
        p1_66.view().to_hbm_view(
            &mut device.tdma,
            framed.view_mut().tile::<m![Groups66], 64, m![
                Groups66 = 64 #{!} 66,
                R % ({ RwAx<R> }),
                Width64
            ]>(1),
        );
    }

    #[unroll]
    for stage in 0..(PARTS - 1) {
        let p = stage + 1;

        // Reflect 4 left + 4 right boundary rows in place (1 KB total!).
        let refl_dm: DmTensor<bf16, Chip, Pe4, m![Eight # 256], m![Width64]> = {
            // SAFETY: `Groups66 * RW == Framed`.
            let flat: HbmTensorView<'_, bf16, Chip, m![Framed, Width64]> =
                unsafe { framed.view().reshape() };
            flat.gather::<m![Framed], m![Width64]>()
                .by_byte_offsets(reflect_src)
                .to_dm(&mut device.tdma)
        };
        {
            // SAFETY: `Groups66 * RW == Framed`.
            let flat_mut: HbmTensorViewMut<'_, bf16, Chip, m![Framed, Width64]> =
                unsafe { framed.view_mut().reshape() };
            flat_mut
                .scatter::<m![Framed], m![Width64]>()
                .by_byte_offsets(reflect_dst.view())
                .from_dm_view(&mut device.tdma, refl_dm.view());
        }
        drop(refl_dm);

        let bias_dm: DmTensor<f32, Chip, Pe4, Sl, m![Width64Out % 16]> =
            biases[stage].to_dm(&mut device.tdma);
        let bias_vrf: VrfTensor<f32, Chip, Pe4, Sl, m![Width64Out % 16]> = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![Width64Out % 16 / 8], m![Width64Out % 8]>()
            .collect::<m![Width64Out % 16 / 8], m![Width64Out % 8]>()
            .to_vrf();

        let w_dm: DmTensor<bf16, Chip, Pe4, Sl, m![Width64Out % 16, Tap3, Width64]> =
            weights[stage].to_dm(&mut device.tdma);
        let w_trf: TrfTensor<
            bf16,
            Chip,
            Pe4,
            Sl,
            m![Width64Out % 8],
            m![Width64Out % 16 / 8, Tap3, Width64 / 16, Width64 % 16 # 16],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<
                m![Width64Out % 8, Width64Out % 16 / 8, Tap3, Width64 / 16],
                m![Width64 % 16],
            >()
            .collect::<
                m![Width64Out % 8, Width64Out % 16 / 8, Tap3, Width64 / 16],
                m![Width64 % 16 # 16],
            >()
            .to_trf();
        drop(w_dm);

        // Load contiguous [left_4 (from groups 0..64), body_RW (groups 1..65), right_4 (groups 2..66)].
        let hl_dm: DmTensor<bf16, Chip, Pe4, Sl, m![R % ({ RwAx<R> }) = 4, Width64]> = framed
            .view()
            .tile::<m![Groups66], 64, m![Groups66 = 64 # 66, R % ({ RwAx<R> }), Width64]>(0)
            .tile::<m![R % ({ RwAx<R> })], 4, m![
                Groups66 = 64 # 66,
                R % ({ RwAx<R> }) = 4 # ({ RwAx<R> }),
                Width64
            ]>(RW - 4)
            .to_dm(&mut device.tdma);
        let hl_ext: DmTensor<bf16, Chip, Pe4, Sl, m![Ext = 4, Width64]> =
            unsafe { hl_dm.reshape() };

        let b_dm: DmTensor<bf16, Chip, Pe4, Sl, m![R % ({ RwAx<R> }), Width64]> = framed
            .view()
            .tile::<m![Groups66], 64, m![Groups66 = 64 # 66, R % ({ RwAx<R> }), Width64]>(1)
            .to_dm(&mut device.tdma);
        let b_ext: DmTensor<bf16, Chip, Pe4, Sl, m![Ext = { RW }, Width64]> =
            unsafe { b_dm.reshape() };

        let hr_dm: DmTensor<bf16, Chip, Pe4, Sl, m![R % ({ RwAx<R> }) = 4, Width64]> = framed
            .view()
            .tile::<m![Groups66], 64, m![Groups66 = 64 # 66, R % ({ RwAx<R> }), Width64]>(2)
            .tile::<m![R % ({ RwAx<R> })], 4, m![
                Groups66 = 64 # 66,
                R % ({ RwAx<R> }) = 4 # ({ RwAx<R> }),
                Width64
            ]>(0)
            .to_dm(&mut device.tdma);
        let hr_ext: DmTensor<bf16, Chip, Pe4, Sl, m![Ext = 4, Width64]> =
            unsafe { hr_dm.reshape() };

        let mut ext_dm: DmTensor<bf16, Chip, Pe4, Sl, m![Ext, Width64]> = DmTensor::new();
        device
            .main
            .begin(hl_ext.view())
            .fetch::<m![Ext = 4, Width64 / 16], m![Width64 % 16]>()
            .collect::<m![Ext = 4, Width64 / 16], m![Width64 % 16]>()
            .commit_trim::<m![Width64 % 16]>()
            .commit_view(
                ext_dm
                    .view_mut()
                    .tile::<m![Ext], 4, m![Ext = 4 #{!} Ext, Width64]>(0),
            );
        drop(hl_ext);
        device
            .main
            .begin(b_ext.view())
            .fetch::<m![Ext = { RW }, Width64 / 16], m![Width64 % 16]>()
            .collect::<m![Ext = { RW }, Width64 / 16], m![Width64 % 16]>()
            .commit_trim::<m![Width64 % 16]>()
            .commit_view(
                ext_dm
                    .view_mut()
                    .tile::<m![Ext], RW, m![Ext = { RW } #{!} Ext, Width64]>(4),
            );
        drop(b_ext);
        device
            .main
            .begin(hr_ext.view())
            .fetch::<m![Ext = 4, Width64 / 16], m![Width64 % 16]>()
            .collect::<m![Ext = 4, Width64 / 16], m![Width64 % 16]>()
            .commit_trim::<m![Width64 % 16]>()
            .commit_view(
                ext_dm
                    .view_mut()
                    .tile::<m![Ext], 4, m![Ext = 4 #{!} Ext, Width64]>(4 + RW),
            );
        drop(hr_ext);

        let mut col3_ext: DmTensor<bf16, Chip, Pe4, Sl, m![Tap3, Ext = { RW }, Width64]> =
            DmTensor::new();
        #[unroll]
        for tap in 0..3 {
            device
                .main
                .begin(
                    ext_dm
                        .view()
                        .tile::<m![Ext], RW, m![Ext = { RW } # Ext, Width64]>(4 - D + tap * D),
                )
                .fetch::<m![Ext = { RW }, Width64 / 16], m![Width64 % 16]>()
                .collect::<m![Ext = { RW }, Width64 / 16], m![Width64 % 16]>()
                .commit_trim::<m![Width64 % 16]>()
                .commit_view(col3_ext.view_mut().tile::<m![Tap3], 1, m![
                    Tap3 = 1 #{!} 3,
                    Ext = { RW },
                    Width64
                ]>(tap));
        }
        drop(ext_dm);

        // SAFETY: contiguous `3 * RW * 64` elements on identical slices.
        let col3: DmTensor<bf16, Chip, Pe4, Sl, m![Tap3, R % ({ RwAx<R> }), Width64]> =
            unsafe { col3_ext.reshape() };

        let out_dm_out: DmTensor<bf16, Chip, Pe4, Sl, m![R % ({ RwAx<R> }), Width64Out % 16]> =
            device
                .main
                .begin(col3.view())
                .fetch::<
                    m![R % ({ RwAx<R> }), Width64Out % 16 / 8, Tap3, Width64 / 16],
                    m![Width64 % 16],
                >()
                .collect::<
                    m![R % ({ RwAx<R> }), Width64Out % 16 / 8, Tap3, Width64 / 16],
                    m![Width64 % 16 # 16],
                >()
                .contract_outer::<
                    m![R % ({ RwAx<R> }), Width64Out % 16 / 8, Tap3, Width64 / 16],
                    m![Width64 % 16 # 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![R % ({ RwAx<R> }), Width64Out % 16 / 8]>()
                .contract_lane::<m![R % ({ RwAx<R> }), Width64Out % 16 / 8], m![Width64Out % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
                .vector_clip(ClipBinaryOpF32::Max, 0.0_f32)
                .vector_final()
                .cast::<bf16, m![Width64Out % 8 # 16]>()
                .commit_trim::<m![Width64Out % 8]>()
                .commit();
        drop(col3);

        // SAFETY: `Groups66 = 64 == R / RW` and `Width64Out == Width64 == 64`.
        let out_dm: DmTensor<bf16, Chip, Pe4, SlIn<R>, m![R % ({ RwAx<R> }), Width64 % 16]> =
            unsafe { out_dm_out.reshape() };

        // Store directly into `outs[p]`.
        out_dm.view().to_hbm_view(
            &mut device.tdma,
            outs.view_mut()
                .tile::<m![Parts8], 1, m![Parts8 = 1 #{!} 8, R, Width64]>(p),
        );

        // Fuse `parts[p + 1] + out_dm` directly into `framed[1..65]` for next stage.
        if p + 1 < PARTS {
            let next_dm: DmTensor<bf16, Chip, Pe4, SlIn<R>, m![R % ({ RwAx<R> }), Width64 % 16]> =
                parts
                    .view()
                    .tile::<m![Parts8], 1, m![Parts8 = 1 # 8, R, Width64]>(p + 1)
                    .to_dm(&mut device.tdma);
            let out_vrf: VrfTensor<f32, Chip, Pe4, SlIn<R>, m![R % ({ RwAx<R> }), Width64 % 16]> =
                device
                    .sub
                    .begin(out_dm.view())
                    .fetch::<m![R % ({ RwAx<R> }), Width64 % 16 / 8], m![Width64 % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![R % ({ RwAx<R> }), Width64 % 16 / 8], m![Width64 % 8]>()
                    .to_vrf();
            let sum_dm: DmTensor<bf16, Chip, Pe4, SlIn<R>, m![R % ({ RwAx<R> }), Width64 % 16]> =
                device
                    .main
                    .begin(next_dm.view())
                    .fetch::<m![R % ({ RwAx<R> }), Width64 % 16 / 8], m![Width64 % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![R % ({ RwAx<R> }), Width64 % 16 / 8], m![Width64 % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpF32::Add, &out_vrf)
                    .vector_final()
                    .cast::<bf16, m![Width64 % 8 # 16]>()
                    .commit_trim::<m![Width64 % 8]>()
                    .commit();
            // SAFETY: `R / RW == 64 == Groups66 = 64`.
            let sum_66: DmTensor<bf16, Chip, Pe4, SlIn66, m![R % ({ RwAx<R> }), Width64 % 16]> =
                unsafe { sum_dm.reshape() };
            sum_66.view().to_hbm_view(
                &mut device.tdma,
                framed.view_mut().tile::<m![Groups66], 64, m![
                    Groups66 = 64 #{!} 66,
                    R % ({ RwAx<R> }),
                    Width64
                ]>(1),
            );
        }
    }

    outs
}

/// `tdnn2`: `[Parts8, R, Width64] -> [R, 512]` + bias + ReLU using `SwitchConfig::Broadcast1`
/// (8x less HBM read traffic, single tile for Tiny/Mid/Short).
fn run_tdnn2<R: AxisName, T: AxisName>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chip, m![Channels / 64, Parts8, Channels % 64, Width64]>,
    bias: &HbmTensor<f32, Chip, m![Channels]>,
    outs: &HbmTensor<bf16, Chip, m![Parts8, R, Width64]>,
) -> HbmTensor<bf16, Chip, m![R, Channels]> {
    type RwAx<T> = Div<T, 4>;
    type Sl<T> = m![T / ({ RwAx<T> }), Channels / 64, Parts8];
    type SrcSl<T> = m![T / ({ RwAx<T> }), T % 8, Parts8];
    type Red<T> = m![T / ({ RwAx<T> }), Channels / 64, 1 # 8];

    let bias_dm: DmTensor<f32, Chip, Pe4, Red<T>, m![Channels % 64]> = bias.to_dm(&mut device.tdma);
    let bias_vrf: VrfTensor<f32, Chip, Pe4, Red<T>, m![Channels % 64]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![Channels % 64 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 64 / 8], m![Channels % 8]>()
        .to_vrf();

    let w_dm: DmTensor<bf16, Chip, Pe4, Sl<T>, m![Channels % 64, Width64]> =
        weight.to_dm(&mut device.tdma);
    let w_trf: TrfTensor<
        bf16,
        Chip,
        Pe4,
        Sl<T>,
        m![Channels % 8],
        m![Channels % 64 / 8, Width64 / 16, Width64 % 16 # 16],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Channels % 8, Channels % 64 / 8, Width64 / 16], m![Width64 % 16]>()
        .collect::<m![Channels % 8, Channels % 64 / 8, Width64 / 16], m![Width64 % 16 # 16]>()
        .to_trf();
    drop(w_dm);

    // SAFETY: `R == Tiles<R, T> * T`.
    let outs_tiled: HbmTensorView<'_, bf16, Chip, m![Parts8, { Tiles<R, T> }, T, Width64]> =
        unsafe { outs.view().reshape() };
    let mut after_tiled: HbmTensor<bf16, Chip, m![{ Tiles<R, T> }, T, Channels]> = HbmTensor::new();

    for at in 0..TilesAxis::<R, T>::SIZE {
        let x_src: DmTensor<bf16, Chip, Pe4, SrcSl<T>, m![T % ({ RwAx<T> }) / 8, Width64]> =
            outs_tiled
                .tile::<m![{ Tiles<R, T> }], 1, m![
                    Parts8,
                    { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                    T,
                    Width64
                ]>(at)
                .to_dm(&mut device.tdma);

        let out_dm: DmTensor<
            bf16,
            Chip,
            Pe4,
            Red<T>,
            m![T % ({ RwAx<T> }) / 8, T % 8, Channels % 64],
        > = device
            .main
            .begin(x_src.view())
            .fetch::<m![T % ({ RwAx<T> }) / 8, Width64 / 16], m![Width64 % 16]>()
            .switch::<Sl<T>, m![T % ({ RwAx<T> }) / 8, Width64 / 16, T % 8]>(
                SwitchConfig::Broadcast1 {
                    slice1: 8,
                    slice0: 8,
                },
            )
            .collect::<m![T % ({ RwAx<T> }) / 8, Width64 / 16, T % 8], m![Width64 % 16 # 16]>()
            .contract_outer::<
                m![T % ({ RwAx<T> }) / 8, Width64 / 16, T % 8, Channels % 64 / 8],
                m![Width64 % 16 # 16],
                _,
                _,
                _,
            >(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![T % ({ RwAx<T> }) / 8, T % 8, Channels % 64 / 8]>()
            .contract_lane::<m![T % ({ RwAx<T> }) / 8, T % 8, Channels % 64 / 8], m![Channels % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_inter_slice_reduce::<Red<T>, m![T % ({ RwAx<T> }) / 8, T % 8, Channels % 64 / 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
            .vector_clip(ClipBinaryOpF32::Max, 0.0_f32)
            .vector_final()
            .cast::<bf16, m![Channels % 8 # 16]>()
            .commit_trim::<m![Channels % 8]>()
            .commit();

        out_dm.view().to_hbm_view(
            &mut device.tdma,
            after_tiled.view_mut().tile::<m![{ Tiles<R, T> }], 1, m![
                { Tiles<R, T> } = 1 #{!} ({ Tiles<R, T> }),
                T,
                Channels
            ]>(at),
        );
    }

    // SAFETY: `Tiles<R, T> * T == R`.
    unsafe { after_tiled.reshape() }
}

/// Helper: add two `16`-element FP32 per-slice accumulators in DM.
fn dm_add_16<S: M>(
    device: &mut Device,
    a: &DmTensor<f32, Chip, Pe4, S, m![Channels % 16]>,
    b: &DmTensor<f32, Chip, Pe4, S, m![Channels % 16]>,
) -> DmTensor<f32, Chip, Pe4, S, m![Channels % 16]> {
    let b_vrf: VrfTensor<f32, Chip, Pe4, S, m![Channels % 16]> = device
        .sub
        .begin(b.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .to_vrf();
    device
        .main
        .begin(a.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &b_vrf)
        .vector_final()
        .commit_trim::<m![Channels % 8]>()
        .commit()
}

/// Helper: elementwise max of two `16`-element FP32 per-slice accumulators in DM.
fn dm_max_16<S: M>(
    device: &mut Device,
    a: &DmTensor<f32, Chip, Pe4, S, m![Channels % 16]>,
    b: &DmTensor<f32, Chip, Pe4, S, m![Channels % 16]>,
) -> DmTensor<f32, Chip, Pe4, S, m![Channels % 16]> {
    let b_vrf: VrfTensor<f32, Chip, Pe4, S, m![Channels % 16]> = device
        .sub
        .begin(b.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .to_vrf();
    device
        .main
        .begin(a.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, &b_vrf)
        .vector_final()
        .commit_trim::<m![Channels % 8]>()
        .commit()
}

/// 256-slice single-tile in-DM masked FP32 mean over `[R, 512]`, rounded once to BF16 `[512]`.
fn masked_mean<R: AxisName, T: AxisName>(
    device: &mut Device,
    x: &HbmTensor<bf16, Chip, m![R, Channels]>,
    mean_mask: &HbmTensor<f32, Chip, m![R, 1 # 8]>,
) -> HbmTensor<bf16, Chip, m![Channels]> {
    type RwS<T> = Div<T, 8>;

    // SAFETY: `R == Tiles<R, T> * T`.
    let x_tiled: HbmTensorView<'_, bf16, Chip, m![{ Tiles<R, T> }, T, Channels]> =
        unsafe { x.view().reshape() };
    let m_tiled: HbmTensorView<'_, f32, Chip, m![{ Tiles<R, T> }, T, 1 # 8]> =
        unsafe { mean_mask.view().reshape() };

    let tile_sum = |device: &mut Device, at: usize| {
        let x_dm: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> =
            x_tiled
                .tile::<m![{ Tiles<R, T> }], 1, m![
                    { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                    T,
                    Channels
                ]>(at)
                .to_dm(&mut device.tdma);
        let m_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> = m_tiled
            .tile::<m![{ Tiles<R, T> }], 1, m![
                { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                T,
                1 # 8
            ]>(at)
            .to_dm(&mut device.tdma);
        let m_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> = device
            .sub
            .begin(m_dm.view())
            .fetch::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .collect::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .to_vrf();
        device
            .main
            .begin(x_dm.view())
            .fetch::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Channels % 16 / 8, T % ({ RwS<T> }), Channels % 8 / 4],
                m![Channels % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &m_vrf)
            .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit()
    };

    let mut acc = tile_sum(device, 0);
    if const { TilesAxis::<R, T>::SIZE > 1 } {
        for at in 1..TilesAxis::<R, T>::SIZE {
            let part = tile_sum(device, at);
            acc = dm_add_16(device, &acc, &part);
        }
    }

    let mean_dm: DmTensor<bf16, Chip, Pe4, StatRed, m![Channels % 16]> = device
        .main
        .begin(acc.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<StatRed, m![Channels % 16 / 8]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Channels % 8 # 16]>()
        .commit_trim::<m![Channels % 8]>()
        .commit();
    mean_dm.to_hbm(&mut device.tdma)
}

/// SE `squeeze`: `[512] -> [128]` + bias + ReLU (BF16).
fn run_squeeze(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chip, m![Squeezed / 16, Channels / 32, Squeezed % 16, Channels % 32]>,
    bias: &HbmTensor<f32, Chip, m![Squeezed]>,
    mean: &HbmTensor<bf16, Chip, m![Channels]>,
) -> HbmTensor<bf16, Chip, m![Squeezed]> {
    type Sl = m![[Squeezed / 16, Channels / 32] # 256];
    type Red = m![[Squeezed / 16, 1 # 16] # 256];

    let bias_dm: DmTensor<f32, Chip, Pe4, Red, m![Squeezed % 16]> = bias.to_dm(&mut device.tdma);
    let bias_vrf: VrfTensor<f32, Chip, Pe4, Red, m![Squeezed % 16]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![Squeezed % 16 / 8], m![Squeezed % 8]>()
        .collect::<m![Squeezed % 16 / 8], m![Squeezed % 8]>()
        .to_vrf();

    let w_dm: DmTensor<bf16, Chip, Pe4, Sl, m![Squeezed % 16, Channels % 32]> =
        weight.to_dm(&mut device.tdma);
    let w_trf: TrfTensor<
        bf16,
        Chip,
        Pe4,
        Sl,
        m![Squeezed % 8],
        m![Squeezed % 16 / 8, Channels % 32 / 16, Channels % 16 # 16],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Squeezed % 8, Squeezed % 16 / 8, Channels % 32 / 16], m![Channels % 16]>()
        .collect::<m![Squeezed % 8, Squeezed % 16 / 8, Channels % 32 / 16], m![Channels % 16 # 16]>(
        )
        .to_trf();
    drop(w_dm);

    let x_dm: DmTensor<bf16, Chip, Pe4, Sl, m![Channels % 32]> = mean.to_dm(&mut device.tdma);
    let out_dm: DmTensor<bf16, Chip, Pe4, Red, m![Squeezed % 16]> = device
        .main
        .begin(x_dm.view())
        .fetch::<m![Squeezed % 16 / 8, Channels % 32 / 16], m![Channels % 16]>()
        .collect::<m![Squeezed % 16 / 8, Channels % 32 / 16], m![Channels % 16 # 16]>()
        .contract_outer::<
            m![Squeezed % 16 / 8, Channels % 32 / 16],
            m![Channels % 16 # 16],
            _,
            _,
            _,
        >(&w_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Squeezed % 16 / 8]>()
        .contract_lane::<m![Squeezed % 16 / 8], m![Squeezed % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<Red, m![Squeezed % 16 / 8]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
        .vector_clip(ClipBinaryOpF32::Max, 0.0_f32)
        .vector_final()
        .cast::<bf16, m![Squeezed % 8 # 16]>()
        .commit_trim::<m![Squeezed % 8]>()
        .commit();
    out_dm.to_hbm(&mut device.tdma)
}

/// SE `excite`: `[128] -> [512]` + bias + Sigmoid (FP32 gate).
fn run_excite(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chip, m![Channels / 16, Squeezed / 32, Channels % 16, Squeezed % 32]>,
    bias: &HbmTensor<f32, Chip, m![Channels]>,
    squeezed: &HbmTensor<bf16, Chip, m![Squeezed]>,
) -> HbmTensor<f32, Chip, m![Channels]> {
    type Sl = m![[Channels / 16, Squeezed / 32] # 256];
    type Red = m![[Channels / 16, 1 # 4] # 256];

    let bias_dm: DmTensor<f32, Chip, Pe4, Red, m![Channels % 16]> = bias.to_dm(&mut device.tdma);
    let bias_vrf: VrfTensor<f32, Chip, Pe4, Red, m![Channels % 16]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .to_vrf();

    let w_dm: DmTensor<bf16, Chip, Pe4, Sl, m![Channels % 16, Squeezed % 32]> =
        weight.to_dm(&mut device.tdma);
    let w_trf: TrfTensor<
        bf16,
        Chip,
        Pe4,
        Sl,
        m![Channels % 8],
        m![Channels % 16 / 8, Squeezed % 32 / 16, Squeezed % 16 # 16],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Channels % 8, Channels % 16 / 8, Squeezed % 32 / 16], m![Squeezed % 16]>()
        .collect::<m![Channels % 8, Channels % 16 / 8, Squeezed % 32 / 16], m![Squeezed % 16 # 16]>(
        )
        .to_trf();
    drop(w_dm);

    let x_dm: DmTensor<bf16, Chip, Pe4, Sl, m![Squeezed % 32]> = squeezed.to_dm(&mut device.tdma);
    let gate_dm: DmTensor<f32, Chip, Pe4, Red, m![Channels % 16]> = device
        .main
        .begin(x_dm.view())
        .fetch::<m![Channels % 16 / 8, Squeezed % 32 / 16], m![Squeezed % 16]>()
        .collect::<m![Channels % 16 / 8, Squeezed % 32 / 16], m![Squeezed % 16 # 16]>()
        .contract_outer::<
            m![Channels % 16 / 8, Squeezed % 32 / 16],
            m![Squeezed % 16 # 16],
            _,
            _,
            _,
        >(&w_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Channels % 16 / 8]>()
        .contract_lane::<m![Channels % 16 / 8], m![Channels % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<Red, m![Channels % 16 / 8]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &bias_vrf)
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_final()
        .commit_trim::<m![Channels % 8]>()
        .commit();
    gate_dm.to_hbm(&mut device.tdma)
}

/// Fused 256-slice single-tile `bf16(f32(after) * gate + f32(x_in))` with 32-row in-DM VRF chunks.
fn run_gate_residual<R: AxisName, T: AxisName, const RW_STAT: usize>(
    device: &mut Device,
    after: &HbmTensor<bf16, Chip, m![R, Channels]>,
    gate: &HbmTensor<f32, Chip, m![Channels]>,
    x_in: &HbmTensor<bf16, Chip, m![R, Channels]>,
) -> HbmTensor<bf16, Chip, m![R, Channels]> {
    const { assert!(RW_STAT == T::SIZE / 8 && RW_STAT.is_multiple_of(32)) }
    type RwS<T> = Div<T, 8>;

    let gate_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> =
        gate.to_dm(&mut device.tdma);
    let gate_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
        .sub
        .begin(gate_dm.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .to_vrf();

    // SAFETY: `R == Tiles<R, T> * T`.
    let after_tiled: HbmTensorView<'_, bf16, Chip, m![{ Tiles<R, T> }, T, Channels]> =
        unsafe { after.view().reshape() };
    let xin_tiled: HbmTensorView<'_, bf16, Chip, m![{ Tiles<R, T> }, T, Channels]> =
        unsafe { x_in.view().reshape() };
    let mut out_tiled: HbmTensor<bf16, Chip, m![{ Tiles<R, T> }, T, Channels]> = HbmTensor::new();

    for at in 0..TilesAxis::<R, T>::SIZE {
        let a_dm: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> =
            after_tiled
                .tile::<m![{ Tiles<R, T> }], 1, m![
                    { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                    T,
                    Channels
                ]>(at)
                .to_dm(&mut device.tdma);
        let x_dm: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> =
            xin_tiled
                .tile::<m![{ Tiles<R, T> }], 1, m![
                    { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                    T,
                    Channels
                ]>(at)
                .to_dm(&mut device.tdma);
        let mut out_dm: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> =
            DmTensor::new();

        #[unroll]
        for sub in 0..(RW_STAT / 32) {
            let x_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![T % 32, Channels % 16]> = device
                .sub
                .begin(x_dm.view().tile::<m![T % ({ RwS<T> }) / 32], 1, m![
                    T % ({ RwS<T> }) / 32 = 1 # ({ Div<T, 256> }),
                    T % 32,
                    Channels % 16
                ]>(sub))
                .fetch::<m![T % 32, Channels % 16 / 8], m![Channels % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![T % 32, Channels % 16 / 8], m![Channels % 8]>()
                .to_vrf();
            device
                .main
                .begin(a_dm.view().tile::<m![T % ({ RwS<T> }) / 32], 1, m![
                    T % ({ RwS<T> }) / 32 = 1 # ({ Div<T, 256> }),
                    T % 32,
                    Channels % 16
                ]>(sub))
                .fetch::<m![T % 32, Channels % 16 / 8], m![Channels % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![T % 32, Channels % 16 / 8], m![Channels % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![T % 32, Channels % 16 / 4], m![Channels % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gate_vrf)
                .vector_fp_binary(FpBinaryOp::AddF, &x_vrf)
                .vector_widen_concat::<m![T % 32, Channels % 16 / 8], m![Channels % 8]>()
                .vector_final()
                .cast::<bf16, m![Channels % 8 # 16]>()
                .commit_trim::<m![Channels % 8]>()
                .commit_view(out_dm.view_mut().tile::<m![T % ({ RwS<T> }) / 32], 1, m![
                    T % ({ RwS<T> }) / 32 = 1 #{!} ({ Div<T, 256> }),
                    T % 32,
                    Channels % 16
                ]>(sub));
        }

        out_dm.view().to_hbm_view(
            &mut device.tdma,
            out_tiled.view_mut().tile::<m![{ Tiles<R, T> }], 1, m![
                { Tiles<R, T> } = 1 #{!} ({ Tiles<R, T> }),
                T,
                Channels
            ]>(at),
        );
    }

    // SAFETY: `Tiles<R, T> * T == R`.
    unsafe { out_tiled.reshape() }
}

/// One 512-channel output group of MFA (`[b1, b2, b3] -> [R, 512]` + bias + ReLU, single TRF +
/// `SwitchConfig::Broadcast1` cutting HBM activation reads 8x).
fn run_mfa_group<R: AxisName, T: AxisName>(
    device: &mut Device,
    weight: &HbmTensor<
        bf16,
        Chip,
        m![
            ChannelsOut / 64,
            Channels / 64,
            ChannelsOut % 64,
            Three,
            Channels % 64
        ],
    >,
    bias: &HbmTensor<f32, Chip, m![ChannelsOut]>,
    inputs: [&HbmTensor<bf16, Chip, m![R, Channels]>; 3],
) -> HbmTensor<bf16, Chip, m![R, Channels]> {
    type RwAx<T> = Div<T, 4>;
    type Sl<T> = m![T / ({ RwAx<T> }), ChannelsOut / 64, Channels / 64];
    type SrcSl<T> = m![T / ({ RwAx<T> }), T % 8, Channels / 64];
    type Red<T> = m![T / ({ RwAx<T> }), ChannelsOut / 64, 1 # 8];

    let bias_dm: DmTensor<f32, Chip, Pe4, Red<T>, m![ChannelsOut % 64]> =
        bias.to_dm(&mut device.tdma);
    let bias_vrf: VrfTensor<f32, Chip, Pe4, Red<T>, m![ChannelsOut % 64]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![ChannelsOut % 64 / 8], m![ChannelsOut % 8]>()
        .collect::<m![ChannelsOut % 64 / 8], m![ChannelsOut % 8]>()
        .to_vrf();

    let w_dm: DmTensor<bf16, Chip, Pe4, Sl<T>, m![ChannelsOut % 64, Three, Channels % 64]> =
        weight.to_dm(&mut device.tdma);
    let w_trf: TrfTensor<
        bf16,
        Chip,
        Pe4,
        Sl<T>,
        m![ChannelsOut % 8],
        m![ChannelsOut % 64 / 8, Three, Channels % 64 / 16, Channels % 16 # 16],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![
            ChannelsOut % 8,
            ChannelsOut % 64 / 8,
            Three,
            Channels % 64 / 16
        ], m![Channels % 16]>()
        .collect::<m![
            ChannelsOut % 8,
            ChannelsOut % 64 / 8,
            Three,
            Channels % 64 / 16
        ], m![Channels % 16 # 16]>()
        .to_trf();
    drop(w_dm);

    // SAFETY: `R == Tiles<R, T> * T`.
    let in_tiled: [HbmTensorView<'_, bf16, Chip, m![{ Tiles<R, T> }, T, Channels]>; 3] = [
        unsafe { inputs[0].view().reshape() },
        unsafe { inputs[1].view().reshape() },
        unsafe { inputs[2].view().reshape() },
    ];
    let mut out_tiled: HbmTensor<bf16, Chip, m![{ Tiles<R, T> }, T, ChannelsOut]> =
        HbmTensor::new();

    for at in 0..TilesAxis::<R, T>::SIZE {
        let mut col3_src: DmTensor<
            bf16,
            Chip,
            Pe4,
            SrcSl<T>,
            m![Three, T % ({ RwAx<T> }) / 8, Channels % 64],
        > = DmTensor::new();
        #[unroll]
        for s in 0..3 {
            in_tiled[s]
                .tile::<m![{ Tiles<R, T> }], 1, m![
                    { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                    T,
                    Channels
                ]>(at)
                .to_dm_view(
                    &mut device.tdma,
                    col3_src.view_mut().tile::<m![Three], 1, m![
                        Three = 1 #{!} 3,
                        T % ({ RwAx<T> }) / 8,
                        Channels % 64
                    ]>(s),
                );
        }

        let out_dm: DmTensor<
            bf16,
            Chip,
            Pe4,
            Red<T>,
            m![T % ({ RwAx<T> }) / 8, T % 8, ChannelsOut % 64],
        > = device
            .main
            .begin(col3_src.view())
            .fetch::<m![T % ({ RwAx<T> }) / 8, Three, Channels % 64 / 16], m![Channels % 16]>()
            .switch::<Sl<T>, m![T % ({ RwAx<T> }) / 8, Three, Channels % 64 / 16, T % 8]>(
                SwitchConfig::Broadcast1 {
                    slice1: 8,
                    slice0: 8,
                },
            )
            .collect::<
                m![T % ({ RwAx<T> }) / 8, Three, Channels % 64 / 16, T % 8],
                m![Channels % 16 # 16],
            >()
            .contract_outer::<
                m![T % ({ RwAx<T> }) / 8, Three, Channels % 64 / 16, T % 8, ChannelsOut % 64 / 8],
                m![Channels % 16 # 16],
                _,
                _,
                _,
            >(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![T % ({ RwAx<T> }) / 8, T % 8, ChannelsOut % 64 / 8]>()
            .contract_lane::<
                m![T % ({ RwAx<T> }) / 8, T % 8, ChannelsOut % 64 / 8],
                m![ChannelsOut % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<
                Red<T>,
                m![T % ({ RwAx<T> }) / 8, T % 8, ChannelsOut % 64 / 8],
            >(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
            .vector_clip(ClipBinaryOpF32::Max, 0.0_f32)
            .vector_final()
            .cast::<bf16, m![ChannelsOut % 8 # 16]>()
            .commit_trim::<m![ChannelsOut % 8]>()
            .commit();
        drop(col3_src);

        out_dm.view().to_hbm_view(
            &mut device.tdma,
            out_tiled.view_mut().tile::<m![{ Tiles<R, T> }], 1, m![
                { Tiles<R, T> } = 1 #{!} ({ Tiles<R, T> }),
                T,
                ChannelsOut
            ]>(at),
        );
    }

    // SAFETY: `Tiles<R, T> * T == R` and `ChannelsOut::SIZE == Channels::SIZE == 512`.
    unsafe { out_tiled.reshape() }
}

/// 256-slice in-DM unweighted masked FP32 mean and centered std (`sqrt(max(E[(x-m)^2], 1e-12))`):
/// single HBM read for Tiny/Mid/Short (`Tiles == 1`, keeping `x_dm` and `m_vrf` live in DM/VRF!).
fn unweighted_mean_std<R: AxisName, T: AxisName>(
    device: &mut Device,
    x: &HbmTensor<bf16, Chip, m![R, Channels]>,
    mean_mask: &HbmTensor<f32, Chip, m![R, 1 # 8]>,
) -> (
    HbmTensor<bf16, Chip, m![Channels]>,
    HbmTensor<bf16, Chip, m![Channels]>,
) {
    type RwS<T> = Div<T, 8>;

    if const { TilesAxis::<R, T>::SIZE == 1 } {
        // SAFETY: `R::SIZE == T::SIZE`.
        let x_view: HbmTensorView<'_, bf16, Chip, m![T, Channels]> = unsafe { x.view().reshape() };
        let m_view: HbmTensorView<'_, f32, Chip, m![T, 1 # 8]> =
            unsafe { mean_mask.view().reshape() };
        let x_dm: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> =
            x_view.to_dm(&mut device.tdma);
        let m_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> =
            m_view.to_dm(&mut device.tdma);
        let m_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> = device
            .sub
            .begin(m_dm.view())
            .fetch::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .collect::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .to_vrf();

        let mean_all: DmTensor<f32, Chip, Pe4, StatAll, m![Channels % 16]> = device
            .main
            .begin(x_dm.view())
            .fetch::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Channels % 16 / 8, T % ({ RwS<T> }), Channels % 8 / 4],
                m![Channels % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &m_vrf)
            .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_inter_slice_reduce::<StatAll, m![Channels % 16 / 8]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit();

        // SAFETY: all 8 slices in each group hold identical mean values.
        let mean_sl: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> =
            unsafe { mean_all.reshape() };
        let mean_bf16_sl: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
            .main
            .begin(mean_sl.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![Channels % 8 # 16]>()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        let mean_bf16_red: DmTensor<bf16, Chip, Pe4, StatRed, m![Channels % 16]> =
            unsafe { mean_bf16_sl.reshape() };
        let mean_hbm: HbmTensor<bf16, Chip, m![Channels]> = mean_bf16_red.to_hbm(&mut device.tdma);

        let mean_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
            .sub
            .begin(mean_sl.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .to_vrf();

        let var_dm: DmTensor<f32, Chip, Pe4, StatRed, m![Channels % 16]> = device
            .main
            .begin(x_dm.view())
            .fetch::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Channels % 16 / 8, T % ({ RwS<T> }), Channels % 8 / 4],
                m![Channels % 4],
            >()
            .vector_fp_binary(FpBinaryOp::SubF, &mean_vrf)
            .vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &m_vrf)
            .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_inter_slice_reduce::<StatRed, m![Channels % 16 / 8]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit();

        let var_clamped: DmTensor<f32, Chip, Pe4, StatRed, m![Channels % 16]> = device
            .main
            .begin(var_dm.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Max, 1e-12_f32)
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit();

        let std_dm: DmTensor<bf16, Chip, Pe4, StatRed, m![Channels % 16]> = device
            .main
            .begin(var_clamped.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_final()
            .cast::<bf16, m![Channels % 8 # 16]>()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        return (mean_hbm, std_dm.to_hbm(&mut device.tdma));
    }

    // Multi-tile path (`LongPe4`, `Tiles == 2`).
    let x_tiled: HbmTensorView<'_, bf16, Chip, m![{ Tiles<R, T> }, T, Channels]> =
        unsafe { x.view().reshape() };
    let m_tiled: HbmTensorView<'_, f32, Chip, m![{ Tiles<R, T> }, T, 1 # 8]> =
        unsafe { mean_mask.view().reshape() };

    let mean_tile = |device: &mut Device, at: usize| {
        let x_dm: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> =
            x_tiled
                .tile::<m![{ Tiles<R, T> }], 1, m![
                    { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                    T,
                    Channels
                ]>(at)
                .to_dm(&mut device.tdma);
        let m_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> = m_tiled
            .tile::<m![{ Tiles<R, T> }], 1, m![
                { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                T,
                1 # 8
            ]>(at)
            .to_dm(&mut device.tdma);
        let m_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> = device
            .sub
            .begin(m_dm.view())
            .fetch::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .collect::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .to_vrf();
        device
            .main
            .begin(x_dm.view())
            .fetch::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Channels % 16 / 8, T % ({ RwS<T> }), Channels % 8 / 4],
                m![Channels % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &m_vrf)
            .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit()
    };

    let mut acc = mean_tile(device, 0);
    for at in 1..TilesAxis::<R, T>::SIZE {
        let part = mean_tile(device, at);
        acc = dm_add_16(device, &acc, &part);
    }

    let mean_all: DmTensor<f32, Chip, Pe4, StatAll, m![Channels % 16]> = device
        .main
        .begin(acc.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<StatAll, m![Channels % 16 / 8]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Channels % 8]>()
        .commit();

    let mean_sl: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> =
        unsafe { mean_all.reshape() };
    let mean_bf16_sl: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
        .main
        .begin(mean_sl.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Channels % 8 # 16]>()
        .commit_trim::<m![Channels % 8]>()
        .commit();
    let mean_bf16_red: DmTensor<bf16, Chip, Pe4, StatRed, m![Channels % 16]> =
        unsafe { mean_bf16_sl.reshape() };
    let mean_hbm: HbmTensor<bf16, Chip, m![Channels]> = mean_bf16_red.to_hbm(&mut device.tdma);

    let mean_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
        .sub
        .begin(mean_sl.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .to_vrf();

    let var_tile = |device: &mut Device, at: usize| {
        let x_dm: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> =
            x_tiled
                .tile::<m![{ Tiles<R, T> }], 1, m![
                    { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                    T,
                    Channels
                ]>(at)
                .to_dm(&mut device.tdma);
        let m_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> = m_tiled
            .tile::<m![{ Tiles<R, T> }], 1, m![
                { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                T,
                1 # 8
            ]>(at)
            .to_dm(&mut device.tdma);
        let m_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> = device
            .sub
            .begin(m_dm.view())
            .fetch::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .collect::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .to_vrf();
        device
            .main
            .begin(x_dm.view())
            .fetch::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Channels % 16 / 8, T % ({ RwS<T> }), Channels % 8 / 4],
                m![Channels % 4],
            >()
            .vector_fp_binary(FpBinaryOp::SubF, &mean_vrf)
            .vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &m_vrf)
            .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit()
    };

    let mut var_acc = var_tile(device, 0);
    for at in 1..TilesAxis::<R, T>::SIZE {
        let part = var_tile(device, at);
        var_acc = dm_add_16(device, &var_acc, &part);
    }

    let var_clamped: DmTensor<f32, Chip, Pe4, StatRed, m![Channels % 16]> = device
        .main
        .begin(var_acc.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<StatRed, m![Channels % 16 / 8]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 1e-12_f32)
        .vector_final()
        .commit_trim::<m![Channels % 8]>()
        .commit();

    let std_dm: DmTensor<bf16, Chip, Pe4, StatRed, m![Channels % 16]> = device
        .main
        .begin(var_clamped.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_final()
        .cast::<bf16, m![Channels % 8 # 16]>()
        .commit_trim::<m![Channels % 8]>()
        .commit();
    (mean_hbm, std_dm.to_hbm(&mut device.tdma))
}

/// ASP statistics constant vector: `bias + sum_{p=0..6} stats[p] @ W_stats[p]` -> `[128]` FP32.
fn run_asp_stats_const(
    device: &mut Device,
    weight: &HbmTensor<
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
    bias: &HbmTensor<f32, Chip, m![Attention]>,
    stats: &HbmTensor<bf16, Chip, m![Six, Channels]>,
) -> HbmTensor<f32, Chip, m![Attention]> {
    type Sl = m![[Attention / 16, Channels / 32] # 256];
    type Red = m![[Attention / 16, 1 # 16] # 256];

    let bias_dm: DmTensor<f32, Chip, Pe4, Red, m![Attention % 16]> = bias.to_dm(&mut device.tdma);
    let bias_vrf: VrfTensor<f32, Chip, Pe4, Red, m![Attention % 16]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![Attention % 16 / 8], m![Attention % 8]>()
        .collect::<m![Attention % 16 / 8], m![Attention % 8]>()
        .to_vrf();

    let w_dm: DmTensor<bf16, Chip, Pe4, Sl, m![Attention % 16, Six, Channels % 32]> =
        weight.to_dm(&mut device.tdma);
    let w_trf: TrfTensor<
        bf16,
        Chip,
        Pe4,
        Sl,
        m![Attention % 8],
        m![Attention % 16 / 8, Six, Channels % 32 / 16, Channels % 16 # 16],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<
            m![Attention % 8, Attention % 16 / 8, Six, Channels % 32 / 16],
            m![Channels % 16],
        >()
        .collect::<
            m![Attention % 8, Attention % 16 / 8, Six, Channels % 32 / 16],
            m![Channels % 16 # 16],
        >()
        .to_trf();
    drop(w_dm);

    let x_dm: DmTensor<bf16, Chip, Pe4, Sl, m![Six, Channels % 32]> = stats.to_dm(&mut device.tdma);
    let out_dm: DmTensor<f32, Chip, Pe4, Red, m![Attention % 16]> = device
        .main
        .begin(x_dm.view())
        .fetch::<m![Attention % 16 / 8, Six, Channels % 32 / 16], m![Channels % 16]>()
        .collect::<m![Attention % 16 / 8, Six, Channels % 32 / 16], m![Channels % 16 # 16]>()
        .contract_outer::<
            m![Attention % 16 / 8, Six, Channels % 32 / 16],
            m![Channels % 16 # 16],
            _,
            _,
            _,
        >(&w_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Attention % 16 / 8]>()
        .contract_lane::<m![Attention % 16 / 8], m![Attention % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<Red, m![Attention % 16 / 8]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
        .vector_final()
        .commit_trim::<m![Attention % 8]>()
        .commit();
    out_dm.to_hbm(&mut device.tdma)
}

/// ASP frame projection + const_vec + ReLU + Tanh -> `[R, Attention(128)]` BF16 (single TRF +
/// `SwitchConfig::Broadcast1` cutting HBM reads 4x).
fn run_asp_frames<R: AxisName, T: AxisName>(
    device: &mut Device,
    weight: &HbmTensor<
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
    const_vec: &HbmTensor<f32, Chip, m![Attention]>,
    aggs: [&HbmTensor<bf16, Chip, m![R, Channels]>; 3],
) -> HbmTensor<bf16, Chip, m![R, Attention]> {
    type RwS<T> = Div<T, 8>;
    type Sl<T> = m![T / ({ RwS<T> }), Attention / 32, Channels / 64];
    type SrcSl<T> = m![T / ({ RwS<T> }), T % 4, Channels / 64];
    type Red<T> = m![T / ({ RwS<T> }), Attention / 32, 1 # 8];

    let c_dm: DmTensor<f32, Chip, Pe4, Red<T>, m![Attention % 32]> =
        const_vec.to_dm(&mut device.tdma);
    let c_vrf: VrfTensor<f32, Chip, Pe4, Red<T>, m![Attention % 32]> = device
        .sub
        .begin(c_dm.view())
        .fetch::<m![Attention % 32 / 8], m![Attention % 8]>()
        .collect::<m![Attention % 32 / 8], m![Attention % 8]>()
        .to_vrf();

    let w_dm: DmTensor<bf16, Chip, Pe4, Sl<T>, m![Attention % 32, Three, Channels % 64]> =
        weight.to_dm(&mut device.tdma);
    let w_trf: TrfTensor<
        bf16,
        Chip,
        Pe4,
        Sl<T>,
        m![Attention % 8],
        m![Attention % 32 / 8, Three, Channels % 64 / 16, Channels % 16 # 16],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<
            m![Attention % 8, Attention % 32 / 8, Three, Channels % 64 / 16],
            m![Channels % 16],
        >()
        .collect::<
            m![Attention % 8, Attention % 32 / 8, Three, Channels % 64 / 16],
            m![Channels % 16 # 16],
        >()
        .to_trf();
    drop(w_dm);

    // SAFETY: `R == Tiles<R, T> * T`.
    let agg_tiled: [HbmTensorView<'_, bf16, Chip, m![{ Tiles<R, T> }, T, Channels]>; 3] = [
        unsafe { aggs[0].view().reshape() },
        unsafe { aggs[1].view().reshape() },
        unsafe { aggs[2].view().reshape() },
    ];
    let mut out_tiled: HbmTensor<bf16, Chip, m![{ Tiles<R, T> }, T, Attention]> = HbmTensor::new();

    for at in 0..TilesAxis::<R, T>::SIZE {
        let mut col3_src: DmTensor<
            bf16,
            Chip,
            Pe4,
            SrcSl<T>,
            m![Three, T % ({ RwS<T> }) / 4, Channels % 64],
        > = DmTensor::new();
        #[unroll]
        for s in 0..3 {
            agg_tiled[s]
                .tile::<m![{ Tiles<R, T> }], 1, m![
                    { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                    T,
                    Channels
                ]>(at)
                .to_dm_view(
                    &mut device.tdma,
                    col3_src.view_mut().tile::<m![Three], 1, m![
                        Three = 1 #{!} 3,
                        T % ({ RwS<T> }) / 4,
                        Channels % 64
                    ]>(s),
                );
        }

        let relu_dm: DmTensor<f32, Chip, Pe4, Red<T>, m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32]> =
            device
                .main
                .begin(col3_src.view())
                .fetch::<m![T % ({ RwS<T> }) / 4, Three, Channels % 64 / 16], m![Channels % 16]>()
                .switch::<Sl<T>, m![T % ({ RwS<T> }) / 4, Three, Channels % 64 / 16, T % 4]>(
                    SwitchConfig::Broadcast1 {
                        slice1: 4,
                        slice0: 8,
                    },
                )
                .collect::<
                    m![T % ({ RwS<T> }) / 4, Three, Channels % 64 / 16, T % 4],
                    m![Channels % 16 # 16],
                >()
                .contract_outer::<
                    m![T % ({ RwS<T> }) / 4, Three, Channels % 64 / 16, T % 4, Attention % 32 / 8],
                    m![Channels % 16 # 16],
                    _,
                    _,
                    _,
                >(&w_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32 / 8]>()
                .contract_lane::<
                    m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32 / 8],
                    m![Attention % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Red<T>,
                    m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32 / 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &c_vrf)
                .vector_clip(ClipBinaryOpF32::Max, 0.0_f32)
                .vector_final()
                .commit_trim::<m![Attention % 8]>()
                .commit();
        drop(col3_src);

        let tanh_dm: DmTensor<
            bf16,
            Chip,
            Pe4,
            Red<T>,
            m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32],
        > = device
            .main
            .begin(relu_dm.view())
            .fetch::<m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32 / 8], m![Attention % 8]>()
            .collect::<m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32 / 8], m![Attention % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32 / 4],
                m![Attention % 4],
            >()
            .vector_fp_unary(FpUnaryOp::Tanh)
            .vector_widen_concat::<
                m![T % ({ RwS<T> }) / 4, T % 4, Attention % 32 / 8],
                m![Attention % 8],
            >()
            .vector_final()
            .cast::<bf16, m![Attention % 8 # 16]>()
            .commit_trim::<m![Attention % 8]>()
            .commit();

        tanh_dm.view().to_hbm_view(
            &mut device.tdma,
            out_tiled.view_mut().tile::<m![{ Tiles<R, T> }], 1, m![
                { Tiles<R, T> } = 1 #{!} ({ Tiles<R, T> }),
                T,
                Attention
            ]>(at),
        );
    }

    // SAFETY: `Tiles<R, T> * T == R`.
    unsafe { out_tiled.reshape() }
}

/// Fused zero-HBM-roundtrip ASP score projection (`[R, 128] -> StatSl DM`) + overflow-safe softmax
/// + exact centered weighted mean & std (`[512]` BF16 each).
/// For `TinyPe4`, `MidPe4`, and `ShortPe4` (`Tiles == 1`), `scores` NEVER touches HBM, `Exp` runs
/// ONCE, and `agg[k]` is loaded ONCE!
#[allow(clippy::too_many_arguments)]
fn fused_asp_scores_and_stats<R: AxisName, T: AxisName, const RW_STAT: usize>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chip, m![Channels / 16, Channels % 16, Attention]>,
    bias: &HbmTensor<f32, Chip, m![Channels]>,
    attn_hidden: &HbmTensor<bf16, Chip, m![R, Attention]>,
    x: &HbmTensor<bf16, Chip, m![R, Channels]>,
    score_mask: &HbmTensor<f32, Chip, m![R, 1 # 8]>,
    live_mask: &HbmTensor<f32, Chip, m![R, 1 # 8]>,
) -> (
    HbmTensor<bf16, Chip, m![Channels]>,
    HbmTensor<bf16, Chip, m![Channels]>,
) {
    const { assert!(RW_STAT == T::SIZE / 8 && RW_STAT.is_multiple_of(32)) }
    type RwS<T> = Div<T, 8>;

    let bias_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> =
        bias.to_dm(&mut device.tdma);
    let bias_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .to_vrf();

    let w_dm: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![Channels % 16, Attention]> =
        weight.to_dm(&mut device.tdma);
    let w_trf: TrfTensor<
        bf16,
        Chip,
        Pe4,
        StatSl<T>,
        m![Channels % 8],
        m![Channels % 16 / 8, Attention / 16, Attention % 16 # 16],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Channels % 8, Channels % 16 / 8, Attention / 16], m![Attention % 16]>()
        .collect::<m![Channels % 8, Channels % 16 / 8, Attention / 16], m![Attention % 16 # 16]>()
        .to_trf();
    drop(w_dm);

    // Helper: sum `w_dm * x_dm` in DM over 32-row VRF sub-chunks (0 HBM reads).
    let dm_sum_wx =
        |device: &mut Device,
         w_dm: &DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]>,
         x_dm: &DmTensor<bf16, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]>|
         -> DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> {
            let mut acc: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = DmTensor::new();
            #[unroll]
            for sub in 0..(RW_STAT / 32) {
                let w_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![T % 32, Channels % 16]> = device
                    .sub
                    .begin(w_dm.view().tile::<m![T % ({ RwS<T> }) / 32], 1, m![
                        T % ({ RwS<T> }) / 32 = 1 # ({ Div<T, 256> }),
                        T % 32,
                        Channels % 16
                    ]>(sub))
                    .fetch::<m![T % 32, Channels % 16 / 8], m![Channels % 8]>()
                    .collect::<m![T % 32, Channels % 16 / 8], m![Channels % 8]>()
                    .to_vrf();
                let part: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
                .main
                .begin(x_dm.view().tile::<m![T % ({ RwS<T> }) / 32], 1, m![
                    T % ({ RwS<T> }) / 32 = 1 # ({ Div<T, 256> }),
                    T % 32,
                    Channels % 16
                ]>(sub))
                .fetch::<m![Channels % 16 / 8, T % 32], m![Channels % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Channels % 16 / 8, T % 32], m![Channels % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Channels % 16 / 8, T % 32, Channels % 8 / 4],
                    m![Channels % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
                .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
                .vector_final()
                .commit_trim::<m![Channels % 8]>()
                .commit();
                acc = if sub == 0 {
                    part
                } else {
                    dm_add_16(device, &acc, &part)
                };
            }
            acc
        };

    // Helper: sum `w_dm * (x_dm - mean_vrf)^2` in DM over 32-row VRF sub-chunks (0 HBM reads).
    let dm_sum_wvar =
        |device: &mut Device,
         w_dm: &DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]>,
         x_dm: &DmTensor<bf16, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]>,
         mean_vrf: &VrfTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]>|
         -> DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> {
            let mut acc: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = DmTensor::new();
            #[unroll]
            for sub in 0..(RW_STAT / 32) {
                let w_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![T % 32, Channels % 16]> = device
                    .sub
                    .begin(w_dm.view().tile::<m![T % ({ RwS<T> }) / 32], 1, m![
                        T % ({ RwS<T> }) / 32 = 1 # ({ Div<T, 256> }),
                        T % 32,
                        Channels % 16
                    ]>(sub))
                    .fetch::<m![T % 32, Channels % 16 / 8], m![Channels % 8]>()
                    .collect::<m![T % 32, Channels % 16 / 8], m![Channels % 8]>()
                    .to_vrf();
                let part: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
                .main
                .begin(x_dm.view().tile::<m![T % ({ RwS<T> }) / 32], 1, m![
                    T % ({ RwS<T> }) / 32 = 1 # ({ Div<T, 256> }),
                    T % 32,
                    Channels % 16
                ]>(sub))
                .fetch::<m![Channels % 16 / 8, T % 32], m![Channels % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Channels % 16 / 8, T % 32], m![Channels % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Channels % 16 / 8, T % 32, Channels % 8 / 4],
                    m![Channels % 4],
                >()
                .vector_fp_binary(FpBinaryOp::SubF, mean_vrf)
                .vector_stash()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &w_vrf)
                .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
                .vector_final()
                .commit_trim::<m![Channels % 8]>()
                .commit();
                acc = if sub == 0 {
                    part
                } else {
                    dm_add_16(device, &acc, &part)
                };
            }
            acc
        };

    if const { TilesAxis::<R, T>::SIZE == 1 } {
        // Fast single-tile path (`TinyPe4`, `MidPe4`, `ShortPe4`): ZERO HBM roundtrip for scores,
        // single `Exp`, single HBM load of `agg[k]`!
        let a_view: HbmTensorView<'_, bf16, Chip, m![T, Attention]> =
            unsafe { attn_hidden.view().reshape() };
        let sm_view: HbmTensorView<'_, f32, Chip, m![T, 1 # 8]> =
            unsafe { score_mask.view().reshape() };
        let lm_view: HbmTensorView<'_, f32, Chip, m![T, 1 # 8]> =
            unsafe { live_mask.view().reshape() };
        let x_view: HbmTensorView<'_, bf16, Chip, m![T, Channels]> = unsafe { x.view().reshape() };

        let a_dm: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Attention]> =
            a_view.to_dm(&mut device.tdma);
        let sm_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> =
            sm_view.to_dm(&mut device.tdma);
        let sm_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> = device
            .sub
            .begin(sm_dm.view())
            .fetch::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .collect::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .to_vrf();

        let s_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> = device
            .main
            .begin(a_dm.view())
            .fetch::<m![T % ({ RwS<T> }), Channels % 16 / 8, Attention / 16], m![Attention % 16]>()
            .collect::<
                m![T % ({ RwS<T> }), Channels % 16 / 8, Attention / 16],
                m![Attention % 16 # 16],
            >()
            .contract_outer::<
                m![T % ({ RwS<T> }), Channels % 16 / 8, Attention / 16],
                m![Attention % 16 # 16],
                _,
                _,
                _,
            >(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![T % ({ RwS<T> }), Channels % 16 / 8]>()
            .contract_lane::<m![T % ({ RwS<T> }), Channels % 16 / 8], m![Channels % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![T % ({ RwS<T> }), Channels % 16 / 4], m![Channels % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &sm_vrf)
            .vector_widen_concat::<m![T % ({ RwS<T> }), Channels % 16 / 8], m![Channels % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        drop(a_dm);
        drop(sm_dm);

        let max_all: DmTensor<f32, Chip, Pe4, StatAll, m![Channels % 16]> = device
            .main
            .begin(s_dm.view())
            .fetch::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Channels % 16 / 8, T % ({ RwS<T> }), Channels % 8 / 4],
                m![Channels % 4],
            >()
            .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_inter_slice_reduce::<StatAll, m![Channels % 16 / 8]>(InterSliceReduceOpF32::Max)
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        let max_sl: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> =
            unsafe { max_all.reshape() };
        let max_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
            .sub
            .begin(max_sl.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .to_vrf();

        let lm_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> =
            lm_view.to_dm(&mut device.tdma);
        let lm_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> = device
            .sub
            .begin(lm_dm.view())
            .fetch::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .collect::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .to_vrf();

        let w_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> = device
            .main
            .begin(s_dm.view())
            .fetch::<m![T % ({ RwS<T> }), Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![T % ({ RwS<T> }), Channels % 16 / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![T % ({ RwS<T> }), Channels % 16 / 4], m![Channels % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &max_vrf)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &lm_vrf)
            .vector_widen_concat::<m![T % ({ RwS<T> }), Channels % 16 / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        drop(s_dm);
        drop(lm_dm);

        let mass_all: DmTensor<f32, Chip, Pe4, StatAll, m![Channels % 16]> = device
            .main
            .begin(w_dm.view())
            .fetch::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Channels % 16 / 8, T % ({ RwS<T> }), Channels % 8 / 4],
                m![Channels % 4],
            >()
            .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_inter_slice_reduce::<StatAll, m![Channels % 16 / 8]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        let mass_all_vrf: VrfTensor<f32, Chip, Pe4, StatAll, m![Channels % 16]> = device
            .sub
            .begin(mass_all.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .to_vrf();

        let x_dm: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> =
            x_view.to_dm(&mut device.tdma);
        let wx_local = dm_sum_wx(device, &w_dm, &x_dm);

        let mean_all: DmTensor<f32, Chip, Pe4, StatAll, m![Channels % 16]> = device
            .main
            .begin(wx_local.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<StatAll, m![Channels % 16 / 8]>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
            .vector_fp_div(&mass_all_vrf)
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        let mean_sl: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> =
            unsafe { mean_all.reshape() };
        let mean_bf16_sl: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
            .main
            .begin(mean_sl.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![Channels % 8 # 16]>()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        let mean_bf16_red: DmTensor<bf16, Chip, Pe4, StatRed, m![Channels % 16]> =
            unsafe { mean_bf16_sl.reshape() };
        let mean_hbm: HbmTensor<bf16, Chip, m![Channels]> = mean_bf16_red.to_hbm(&mut device.tdma);

        let mean_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
            .sub
            .begin(mean_sl.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .to_vrf();
        let wvar_local = dm_sum_wvar(device, &w_dm, &x_dm, &mean_vrf);
        drop(w_dm);
        drop(x_dm);

        let mass_red: DmTensor<f32, Chip, Pe4, StatRed, m![Channels % 16]> =
            unsafe { mass_all.reshape() };
        let mass_red_vrf: VrfTensor<f32, Chip, Pe4, StatRed, m![Channels % 16]> = device
            .sub
            .begin(mass_red.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .to_vrf();

        let var_clamped: DmTensor<f32, Chip, Pe4, StatRed, m![Channels % 16]> = device
            .main
            .begin(wvar_local.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<StatRed, m![Channels % 16 / 8]>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
            .vector_fp_div(&mass_red_vrf)
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, 1e-12_f32)
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit();

        let std_dm: DmTensor<bf16, Chip, Pe4, StatRed, m![Channels % 16]> = device
            .main
            .begin(var_clamped.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_final()
            .cast::<bf16, m![Channels % 8 # 16]>()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        return (mean_hbm, std_dm.to_hbm(&mut device.tdma));
    }

    // Multi-tile path (`LongPe4`, `Tiles == 2`): project scores into HBM once, then 2-pass stats.
    let a_tiled: HbmTensorView<'_, bf16, Chip, m![{ Tiles<R, T> }, T, Attention]> =
        unsafe { attn_hidden.view().reshape() };
    let sm_tiled: HbmTensorView<'_, f32, Chip, m![{ Tiles<R, T> }, T, 1 # 8]> =
        unsafe { score_mask.view().reshape() };
    let lm_tiled: HbmTensorView<'_, f32, Chip, m![{ Tiles<R, T> }, T, 1 # 8]> =
        unsafe { live_mask.view().reshape() };
    let x_tiled: HbmTensorView<'_, bf16, Chip, m![{ Tiles<R, T> }, T, Channels]> =
        unsafe { x.view().reshape() };

    let mut scores_tiled: HbmTensor<f32, Chip, m![{ Tiles<R, T> }, T, Channels]> = HbmTensor::new();
    let mut max_acc: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = DmTensor::new();
    for at in 0..TilesAxis::<R, T>::SIZE {
        let a_dm: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Attention]> = a_tiled
            .tile::<m![{ Tiles<R, T> }], 1, m![
                { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                T,
                Attention
            ]>(at)
            .to_dm(&mut device.tdma);
        let sm_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> = sm_tiled
            .tile::<m![{ Tiles<R, T> }], 1, m![
                { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                T,
                1 # 8
            ]>(at)
            .to_dm(&mut device.tdma);
        let sm_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> = device
            .sub
            .begin(sm_dm.view())
            .fetch::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .collect::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .to_vrf();
        let s_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> = device
            .main
            .begin(a_dm.view())
            .fetch::<m![T % ({ RwS<T> }), Channels % 16 / 8, Attention / 16], m![Attention % 16]>()
            .collect::<
                m![T % ({ RwS<T> }), Channels % 16 / 8, Attention / 16],
                m![Attention % 16 # 16],
            >()
            .contract_outer::<
                m![T % ({ RwS<T> }), Channels % 16 / 8, Attention / 16],
                m![Attention % 16 # 16],
                _,
                _,
                _,
            >(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![T % ({ RwS<T> }), Channels % 16 / 8]>()
            .contract_lane::<m![T % ({ RwS<T> }), Channels % 16 / 8], m![Channels % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![T % ({ RwS<T> }), Channels % 16 / 4], m![Channels % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &sm_vrf)
            .vector_widen_concat::<m![T % ({ RwS<T> }), Channels % 16 / 8], m![Channels % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        s_dm.view().to_hbm_view(
            &mut device.tdma,
            scores_tiled.view_mut().tile::<m![{ Tiles<R, T> }], 1, m![
                { Tiles<R, T> } = 1 #{!} ({ Tiles<R, T> }),
                T,
                Channels
            ]>(at),
        );
        let m_part: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
            .main
            .begin(s_dm.view())
            .fetch::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Channels % 16 / 8, T % ({ RwS<T> }), Channels % 8 / 4],
                m![Channels % 4],
            >()
            .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        max_acc = if at == 0 {
            m_part
        } else {
            dm_max_16(device, &max_acc, &m_part)
        };
    }

    let max_all: DmTensor<f32, Chip, Pe4, StatAll, m![Channels % 16]> = device
        .main
        .begin(max_acc.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<StatAll, m![Channels % 16 / 8]>(InterSliceReduceOpF32::Max)
        .vector_final()
        .commit_trim::<m![Channels % 8]>()
        .commit();
    let max_sl: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> =
        unsafe { max_all.reshape() };
    let max_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
        .sub
        .begin(max_sl.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .to_vrf();

    let mut weights_tiled: HbmTensor<f32, Chip, m![{ Tiles<R, T> }, T, Channels]> =
        HbmTensor::new();
    let mut mass_acc: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = DmTensor::new();
    let mut wx_acc: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = DmTensor::new();
    for at in 0..TilesAxis::<R, T>::SIZE {
        let s_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> =
            scores_tiled
                .view()
                .tile::<m![{ Tiles<R, T> }], 1, m![
                    { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                    T,
                    Channels
                ]>(at)
                .to_dm(&mut device.tdma);
        let lm_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> = lm_tiled
            .tile::<m![{ Tiles<R, T> }], 1, m![
                { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                T,
                1 # 8
            ]>(at)
            .to_dm(&mut device.tdma);
        let lm_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), 1 # 8]> = device
            .sub
            .begin(lm_dm.view())
            .fetch::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .collect::<m![T % ({ RwS<T> })], m![1 # 8]>()
            .to_vrf();
        let w_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> = device
            .main
            .begin(s_dm.view())
            .fetch::<m![T % ({ RwS<T> }), Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![T % ({ RwS<T> }), Channels % 16 / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![T % ({ RwS<T> }), Channels % 16 / 4], m![Channels % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &max_vrf)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &lm_vrf)
            .vector_widen_concat::<m![T % ({ RwS<T> }), Channels % 16 / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        w_dm.view().to_hbm_view(
            &mut device.tdma,
            weights_tiled.view_mut().tile::<m![{ Tiles<R, T> }], 1, m![
                { Tiles<R, T> } = 1 #{!} ({ Tiles<R, T> }),
                T,
                Channels
            ]>(at),
        );
        let mp: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
            .main
            .begin(w_dm.view())
            .fetch::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8, T % ({ RwS<T> })], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Channels % 16 / 8, T % ({ RwS<T> }), Channels % 8 / 4],
                m![Channels % 4],
            >()
            .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        let x_dm: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> =
            x_tiled
                .tile::<m![{ Tiles<R, T> }], 1, m![
                    { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                    T,
                    Channels
                ]>(at)
                .to_dm(&mut device.tdma);
        let wp = dm_sum_wx(device, &w_dm, &x_dm);
        mass_acc = if at == 0 {
            mp
        } else {
            dm_add_16(device, &mass_acc, &mp)
        };
        wx_acc = if at == 0 {
            wp
        } else {
            dm_add_16(device, &wx_acc, &wp)
        };
    }
    drop(scores_tiled);

    let mass_all: DmTensor<f32, Chip, Pe4, StatAll, m![Channels % 16]> = device
        .main
        .begin(mass_acc.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<StatAll, m![Channels % 16 / 8]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Channels % 8]>()
        .commit();
    let mass_all_vrf: VrfTensor<f32, Chip, Pe4, StatAll, m![Channels % 16]> = device
        .sub
        .begin(mass_all.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .to_vrf();

    let mean_all: DmTensor<f32, Chip, Pe4, StatAll, m![Channels % 16]> = device
        .main
        .begin(wx_acc.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<StatAll, m![Channels % 16 / 8]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
        .vector_fp_div(&mass_all_vrf)
        .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_final()
        .commit_trim::<m![Channels % 8]>()
        .commit();
    let mean_sl: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> =
        unsafe { mean_all.reshape() };
    let mean_bf16_sl: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
        .main
        .begin(mean_sl.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Channels % 8 # 16]>()
        .commit_trim::<m![Channels % 8]>()
        .commit();
    let mean_bf16_red: DmTensor<bf16, Chip, Pe4, StatRed, m![Channels % 16]> =
        unsafe { mean_bf16_sl.reshape() };
    let mean_hbm: HbmTensor<bf16, Chip, m![Channels]> = mean_bf16_red.to_hbm(&mut device.tdma);

    let mean_vrf: VrfTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = device
        .sub
        .begin(mean_sl.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .to_vrf();

    let mut wvar_acc: DmTensor<f32, Chip, Pe4, StatSl<T>, m![Channels % 16]> = DmTensor::new();
    for at in 0..TilesAxis::<R, T>::SIZE {
        let w_dm: DmTensor<f32, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> =
            weights_tiled
                .view()
                .tile::<m![{ Tiles<R, T> }], 1, m![
                    { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                    T,
                    Channels
                ]>(at)
                .to_dm(&mut device.tdma);
        let x_dm: DmTensor<bf16, Chip, Pe4, StatSl<T>, m![T % ({ RwS<T> }), Channels % 16]> =
            x_tiled
                .tile::<m![{ Tiles<R, T> }], 1, m![
                    { Tiles<R, T> } = 1 # ({ Tiles<R, T> }),
                    T,
                    Channels
                ]>(at)
                .to_dm(&mut device.tdma);
        let vp = dm_sum_wvar(device, &w_dm, &x_dm, &mean_vrf);
        wvar_acc = if at == 0 {
            vp
        } else {
            dm_add_16(device, &wvar_acc, &vp)
        };
    }

    let mass_red: DmTensor<f32, Chip, Pe4, StatRed, m![Channels % 16]> =
        unsafe { mass_all.reshape() };
    let mass_red_vrf: VrfTensor<f32, Chip, Pe4, StatRed, m![Channels % 16]> = device
        .sub
        .begin(mass_red.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .to_vrf();

    let var_clamped: DmTensor<f32, Chip, Pe4, StatRed, m![Channels % 16]> = device
        .main
        .begin(wvar_acc.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<StatRed, m![Channels % 16 / 8]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
        .vector_fp_div(&mass_red_vrf)
        .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, 1e-12_f32)
        .vector_final()
        .commit_trim::<m![Channels % 8]>()
        .commit();

    let std_dm: DmTensor<bf16, Chip, Pe4, StatRed, m![Channels % 16]> = device
        .main
        .begin(var_clamped.view())
        .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
        .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
        .vector_final()
        .cast::<bf16, m![Channels % 8 # 16]>()
        .commit_trim::<m![Channels % 8]>()
        .commit();
    (mean_hbm, std_dm.to_hbm(&mut device.tdma))
}

/// Final `fc`: single-TRF 6-part matvec `[Six, 512] -> [2048]` BF16 (`24,576 <= 32,768`).
fn run_fc(
    device: &mut Device,
    weight: &HbmTensor<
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
    bias: &HbmTensor<f32, Chip, m![Embedding]>,
    pooled: &HbmTensor<bf16, Chip, m![Six, Channels]>,
) -> HbmTensor<bf16, Chip, m![Embedding]> {
    type Sl = m![Embedding / 64, Channels / 64];
    type Red = m![Embedding / 64, 1 # 8];

    let bias_dm: DmTensor<f32, Chip, Pe4, Red, m![Embedding % 64]> = bias.to_dm(&mut device.tdma);
    let bias_vrf: VrfTensor<f32, Chip, Pe4, Red, m![Embedding % 64]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![Embedding % 64 / 8], m![Embedding % 8]>()
        .collect::<m![Embedding % 64 / 8], m![Embedding % 8]>()
        .to_vrf();

    let w_dm: DmTensor<bf16, Chip, Pe4, Sl, m![Embedding % 64, Six, Channels % 64]> =
        weight.to_dm(&mut device.tdma);
    let w_trf: TrfTensor<
        bf16,
        Chip,
        Pe4,
        Sl,
        m![Embedding % 8],
        m![Embedding % 64 / 8, Six, Channels % 64 / 16, Channels % 16 # 16],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<
            m![Embedding % 8, Embedding % 64 / 8, Six, Channels % 64 / 16],
            m![Channels % 16],
        >()
        .collect::<
            m![Embedding % 8, Embedding % 64 / 8, Six, Channels % 64 / 16],
            m![Channels % 16 # 16],
        >()
        .to_trf();
    drop(w_dm);

    let x_dm: DmTensor<bf16, Chip, Pe4, Sl, m![Six, Channels % 64]> =
        pooled.to_dm(&mut device.tdma);
    let out_dm: DmTensor<bf16, Chip, Pe4, Red, m![Embedding % 64]> = device
        .main
        .begin(x_dm.view())
        .fetch::<m![Embedding % 64 / 8, Six, Channels % 64 / 16], m![Channels % 16]>()
        .collect::<m![Embedding % 64 / 8, Six, Channels % 64 / 16], m![Channels % 16 # 16]>()
        .contract_outer::<
            m![Embedding % 64 / 8, Six, Channels % 64 / 16],
            m![Channels % 16 # 16],
            _,
            _,
            _,
        >(&w_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Embedding % 64 / 8]>()
        .contract_lane::<m![Embedding % 64 / 8], m![Embedding % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<Red, m![Embedding % 64 / 8]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
        .vector_final()
        .cast::<bf16, m![Embedding % 8 # 16]>()
        .commit_trim::<m![Embedding % 8]>()
        .commit();
    out_dm.to_hbm(&mut device.tdma)
}
