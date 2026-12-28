//! Weight packing, checkpoint loading, and hoisted DM parameter views for [`FastAsrDecoder`].

use furiosa_opt_std::prelude::*;

use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::models::decoder::attention::Head;
use crate::tensor::parallel::Chip;

use super::lm_head::DualDenseLmHeadArgmax;
use super::{
    AsrDenseOut4In64WeightDm, AsrKvCap, AsrSwiGluWeightDm, AsrVocab, AttnCluster, EighthOf,
    GateUpSplit, HalfHead, HalfOf, HeadNormDmView, KvChunk, KvChunk128, KvChunk256, MlpThirds,
    ROPE_THETA, SixtyFourthOf, Sl464Cl, Sl464NormDmView, Sl464Sl, TalkGroups, TalkHidden,
    TalkInter, TalkKvWidth, TalkLayers, TalkMlpThird, TalkQkv, TalkQueries,
};

/// Slice-contiguous dual-cluster BF16 linear layer with `Cl = [2]`, `Sl = [4, 64]` (`4` output
/// groups x `64` K-parts): cuts activation HBM reads by 2x and `fill_trf` by 5-8x across all 6
/// per-layer projections (`qkv`, `o_proj`, `gate_up`, `down_proj`) with 1x HBM weight footprint.
#[derive(DeviceSend)]
pub struct AsrDenseOut4In64<In: AxisName, Out: AxisName> {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            Out / ({ HalfOf<Out> }),
            Out % ({ HalfOf<Out> }) / ({ EighthOf<Out> }),
            In / ({ SixtyFourthOf<In> }),
            Out % ({ EighthOf<Out> }),
            In % ({ SixtyFourthOf<In> })
        ],
    >,
}

impl<In: AxisName, Out: AxisName> AsrDenseOut4In64<In, Out> {
    pub fn pack(
        cx: &mut Context<'_>,
        weight_fn: impl Fn(usize, usize) -> bf16,
    ) -> Result<Self, LoadError> {
        let out_half = Out::SIZE / 2;
        let out_blk = Out::SIZE / 8;
        let in_part = In::SIZE / 64;
        let mut packed = Vec::with_capacity(Out::SIZE * In::SIZE);
        for cl in 0..2 {
            for ob in 0..4 {
                let out_base = cl * out_half + ob * out_blk;
                for ip in 0..64 {
                    let in_base = ip * in_part;
                    for o in 0..out_blk {
                        let out = out_base + o;
                        for i in 0..in_part {
                            packed.push(weight_fn(out, in_base + i));
                        }
                    }
                }
            }
        }
        let weight = HbmTensor::load(
            cx,
            HostTensor::<
                bf16,
                m![
                    Out / ({ HalfOf<Out> }),
                    Out % ({ HalfOf<Out> }) / ({ EighthOf<Out> }),
                    In / ({ SixtyFourthOf<In> }),
                    Out % ({ EighthOf<Out> }),
                    In % ({ SixtyFourthOf<In> })
                ],
            >::from_vec(packed),
        )?;
        Ok(Self { weight })
    }

    #[inline(always)]
    pub(crate) fn stage_weight(&self, device: &mut Device) -> AsrDenseOut4In64WeightDm<In, Out> {
        self.weight.to_dm(&mut device.tdma)
    }
}

/// Slice-contiguous dual-cluster BF16 fused Gate+Up MLP third (`2048 -> 2 x 2048`) with
/// `Cl = [2]`, `Sl = [4, 64]`, `Elem = [GateUpSplit=2, 256, 32]`.
#[derive(DeviceSend)]
pub struct AsrSwiGluOut4In64 {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            TalkMlpThird / ({ HalfOf<TalkMlpThird> }),
            TalkMlpThird % ({ HalfOf<TalkMlpThird> }) / ({ EighthOf<TalkMlpThird> }),
            TalkHidden / ({ SixtyFourthOf<TalkHidden> }),
            GateUpSplit,
            TalkMlpThird % ({ EighthOf<TalkMlpThird> }),
            TalkHidden % ({ SixtyFourthOf<TalkHidden> })
        ],
    >,
}

impl AsrSwiGluOut4In64 {
    pub fn pack(
        cx: &mut Context<'_>,
        gate_fn: impl Fn(usize, usize) -> bf16,
        up_fn: impl Fn(usize, usize) -> bf16,
    ) -> Result<Self, LoadError> {
        let out_half = TalkMlpThird::SIZE / 2;
        let out_blk = TalkMlpThird::SIZE / 8;
        let in_part = TalkHidden::SIZE / 64;
        let mut packed = Vec::with_capacity(2 * TalkMlpThird::SIZE * TalkHidden::SIZE);
        for cl in 0..2 {
            for ob in 0..4 {
                let out_base = cl * out_half + ob * out_blk;
                for ip in 0..64 {
                    let in_base = ip * in_part;
                    for gu in 0..2 {
                        for o in 0..out_blk {
                            let out = out_base + o;
                            for i in 0..in_part {
                                let v = if gu == 0 {
                                    gate_fn(out, in_base + i)
                                } else {
                                    up_fn(out, in_base + i)
                                };
                                packed.push(v);
                            }
                        }
                    }
                }
            }
        }
        let weight = HbmTensor::load(
            cx,
            HostTensor::<
                bf16,
                m![
                    TalkMlpThird / ({ HalfOf<TalkMlpThird> }),
                    TalkMlpThird % ({ HalfOf<TalkMlpThird> }) / ({ EighthOf<TalkMlpThird> }),
                    TalkHidden / ({ SixtyFourthOf<TalkHidden> }),
                    GateUpSplit,
                    TalkMlpThird % ({ EighthOf<TalkMlpThird> }),
                    TalkHidden % ({ SixtyFourthOf<TalkHidden> })
                ],
            >::from_vec(packed),
        )?;
        Ok(Self { weight })
    }

    #[inline(always)]
    pub(crate) fn stage_weight(&self, device: &mut Device) -> AsrSwiGluWeightDm {
        self.weight.to_dm(&mut device.tdma)
    }
}

/// One Qwen3-ASR 1.7B transformer layer packed uniformly in zero-switch `Sl = [4, 64]` dual-cluster
/// format (`qkv`/`o_proj`/`gate_up`/`down_proj`).
#[derive(DeviceSend)]
pub struct AsrLayer {
    pub qkv_proj: AsrDenseOut4In64<TalkHidden, TalkQkv>,
    pub o_proj: AsrDenseOut4In64<TalkQueries, TalkHidden>,
    pub gate_up: [AsrSwiGluOut4In64; MlpThirds::SIZE],
    pub down_proj: AsrDenseOut4In64<TalkInter, TalkHidden>,
}

/// Complete 8-PE Qwen3-ASR 1.7B text decoder weights, tied embeddings + streaming LM head, and
/// precomputed RoPE/attention constants.
#[derive(DeviceSend)]
pub struct FastAsrDecoder {
    pub embed_tokens: HbmTensor<bf16, Chip, m![AsrVocab, TalkHidden]>,
    pub layers: [AsrLayer; TalkLayers::SIZE],
    pub in_norm_all: HbmTensor<bf16, Chip, m![TalkLayers, TalkHidden]>,
    pub post_norm_all: HbmTensor<bf16, Chip, m![TalkLayers, TalkHidden]>,
    pub q_norm_all: HbmTensor<bf16, Chip, m![TalkLayers, Head]>,
    pub k_norm_all: HbmTensor<bf16, Chip, m![TalkLayers, Head]>,
    pub norm: HbmTensor<bf16, Chip, m![TalkHidden]>,
    pub lm_head: DualDenseLmHeadArgmax,
    pub rope_cos: HbmTensor<bf16, Chip, m![AsrKvCap, HalfHead]>,
    pub rope_sin: HbmTensor<bf16, Chip, m![AsrKvCap, HalfHead]>,
    pub chunk_offsets: HbmTensor<i32, Chip, m![KvChunk]>,
    pub chunk_offsets_128: HbmTensor<i32, Chip, m![KvChunk128]>,
    pub chunk_offsets_256: HbmTensor<i32, Chip, m![KvChunk256]>,
    pub init_max: HbmTensor<f32, Chip, m![TalkGroups, 1 # 8]>,
    pub init_sum: HbmTensor<f32, Chip, m![TalkGroups, 1 # 8]>,
    pub init_acc: HbmTensor<f32, Chip, m![Head / 32, TalkGroups # 8, Head % 32]>,
}

struct LoadedAsrLayerNorms {
    in_norm: Vec<bf16>,
    post_norm: Vec<bf16>,
    q_norm: Vec<bf16>,
    k_norm: Vec<bf16>,
}

impl<'a> Load<&'a Checkpoint> for FastAsrDecoder {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let embed_vec = context
            .field(
                "embed_tokens",
                "model.language_model.embed_tokens.weight",
                |cx| from.host::<bf16, m![AsrVocab, TalkHidden], m![AsrVocab, TalkHidden]>(cx),
            )?
            .into_vec();
        let lm_head = DualDenseLmHeadArgmax::pack(context, &embed_vec)?;
        let embed_tokens = HbmTensor::load(
            context,
            HostTensor::<bf16, m![AsrVocab, TalkHidden]>::from_vec(embed_vec),
        )?;

        let mut layers = Vec::with_capacity(TalkLayers::SIZE);
        let mut in_norm_all = Vec::with_capacity(TalkLayers::SIZE * TalkHidden::SIZE);
        let mut post_norm_all = Vec::with_capacity(TalkLayers::SIZE * TalkHidden::SIZE);
        let mut q_norm_all = Vec::with_capacity(TalkLayers::SIZE * Head::SIZE);
        let mut k_norm_all = Vec::with_capacity(TalkLayers::SIZE * Head::SIZE);
        for idx in 0..TalkLayers::SIZE {
            let (layer, norms) = load_asr_layer(context, from, idx)?;
            layers.push(layer);
            in_norm_all.extend_from_slice(&norms.in_norm);
            post_norm_all.extend_from_slice(&norms.post_norm);
            q_norm_all.extend_from_slice(&norms.q_norm);
            k_norm_all.extend_from_slice(&norms.k_norm);
        }
        macro_rules! load_host {
            ($ty:ty, $shape:ty, $vec:expr) => {
                HbmTensor::load(context, HostTensor::<$ty, $shape>::from_vec($vec))?
            };
        }
        let in_norm_all = load_host!(bf16, m![TalkLayers, TalkHidden], in_norm_all);
        let post_norm_all = load_host!(bf16, m![TalkLayers, TalkHidden], post_norm_all);
        let q_norm_all = load_host!(bf16, m![TalkLayers, Head], q_norm_all);
        let k_norm_all = load_host!(bf16, m![TalkLayers, Head], k_norm_all);
        let norm = context.field("norm", "model.language_model.norm.weight", |cx| {
            HbmTensor::load(cx, from)
        })?;

        let mut cos_vec = Vec::with_capacity(AsrKvCap::SIZE * HalfHead::SIZE);
        let mut sin_vec = Vec::with_capacity(AsrKvCap::SIZE * HalfHead::SIZE);
        for pos in 0..AsrKvCap::SIZE {
            for k in 0..HalfHead::SIZE {
                let freq = 1.0 / ROPE_THETA.powf((2 * k) as f64 / Head::SIZE as f64);
                let angle = (pos as f64) * freq;
                cos_vec.push(bf16::from_f32(angle.cos() as f32));
                sin_vec.push(bf16::from_f32(angle.sin() as f32));
            }
        }
        let rope_cos = load_host!(bf16, m![AsrKvCap, HalfHead], cos_vec);
        let rope_sin = load_host!(bf16, m![AsrKvCap, HalfHead], sin_vec);
        let chunk_offsets = load_host!(i32, m![KvChunk], 0..KvChunk::SIZE as i32);
        let chunk_offsets_128 = load_host!(i32, m![KvChunk128], 0..KvChunk128::SIZE as i32);
        let chunk_offsets_256 = load_host!(i32, m![KvChunk256], 0..KvChunk256::SIZE as i32);
        let init_max = load_host!(
            f32,
            m![TalkGroups, 1 # 8],
            vec![-1e20f32; TalkGroups::SIZE * 8]
        );
        let init_sum = load_host!(
            f32,
            m![TalkGroups, 1 # 8],
            vec![0.0f32; TalkGroups::SIZE * 8]
        );
        let init_acc = load_host!(
            f32,
            m![Head / 32, TalkGroups # 8, Head % 32],
            vec![0.0f32; 4 * 8 * 32]
        );

        Ok(Self {
            embed_tokens,
            layers: layers
                .try_into()
                .unwrap_or_else(|_| unreachable!("exactly 28 Qwen3-ASR layers")),
            in_norm_all,
            post_norm_all,
            q_norm_all,
            k_norm_all,
            norm,
            lm_head,
            rope_cos,
            rope_sin,
            chunk_offsets,
            chunk_offsets_128,
            chunk_offsets_256,
            init_max,
            init_sum,
            init_acc,
        })
    }
}

/// Hoisted per-layer `in_norm` and `post_norm` weights in `Sl = [4, 64]` DM (`64 B/layer/slice`)
/// for zero-HBM-roundtrip fused in-DM RMSNorm directly inside `qkv` and `swiglu`.
pub(crate) struct HoistedSl464Norms {
    in_norm_dm:
        DmTensor<bf16, Chip, Sl464Cl<TalkQkv>, Sl464Sl<TalkQkv>, m![TalkLayers, TalkHidden % 32]>,
    post_norm_dm: DmTensor<
        bf16,
        Chip,
        Sl464Cl<TalkMlpThird>,
        Sl464Sl<TalkMlpThird>,
        m![TalkLayers, TalkHidden % 32],
    >,
}

impl HoistedSl464Norms {
    pub(crate) fn load(model: &FastAsrDecoder, device: &mut Device) -> Self {
        Self {
            in_norm_dm: model.in_norm_all.to_dm(&mut device.tdma),
            post_norm_dm: model.post_norm_all.to_dm(&mut device.tdma),
        }
    }

    #[inline(always)]
    pub(crate) fn in_view(&self, l: usize) -> Sl464NormDmView<'_, TalkQkv> {
        self.in_norm_dm
            .view()
            .tile::<m![TalkLayers], 1, m![TalkLayers = 1 # 28, TalkHidden % 32]>(l)
    }

    #[inline(always)]
    pub(crate) fn post_view(&self, l: usize) -> Sl464NormDmView<'_, TalkMlpThird> {
        self.post_norm_dm
            .view()
            .tile::<m![TalkLayers], 1, m![TalkLayers = 1 # 28, TalkHidden % 32]>(l)
    }
}

/// Hoisted per-layer Q/K norm weights in DM (`AttnCluster, S`).
pub(crate) struct HoistedHeadNorms<S: M> {
    q_norm_all_dm: DmTensor<bf16, Chip, AttnCluster, S, m![TalkLayers, Head]>,
    k_norm_all_dm: DmTensor<bf16, Chip, AttnCluster, S, m![TalkLayers, Head]>,
}

impl<S: M> HoistedHeadNorms<S> {
    pub(crate) fn load(model: &FastAsrDecoder, device: &mut Device) -> Self {
        Self {
            q_norm_all_dm: model.q_norm_all.to_dm(&mut device.tdma),
            k_norm_all_dm: model.k_norm_all.to_dm(&mut device.tdma),
        }
    }

    pub(crate) fn q_view(&self, l: usize) -> HeadNormDmView<'_, S> {
        self.q_norm_all_dm
            .view()
            .tile::<m![TalkLayers], 1, m![TalkLayers = 1 # 28, Head]>(l)
    }

    pub(crate) fn k_view(&self, l: usize) -> HeadNormDmView<'_, S> {
        self.k_norm_all_dm
            .view()
            .tile::<m![TalkLayers], 1, m![TalkLayers = 1 # 28, Head]>(l)
    }
}

/// Hoisted per-launch prefill attention constants in DM (`offsets_dm`, `offsets_128`).
pub(crate) struct HoistedAsrAttnConsts<S: M> {
    pub(crate) offsets_dm: DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]>,
    pub(crate) offsets_128: DmTensor<i32, Chip, AttnCluster, S, m![KvChunk128]>,
}

impl<S: M> HoistedAsrAttnConsts<S> {
    pub(crate) fn load(model: &FastAsrDecoder, device: &mut Device) -> Self {
        Self {
            offsets_dm: model.chunk_offsets.to_dm(&mut device.tdma),
            offsets_128: model.chunk_offsets_128.to_dm(&mut device.tdma),
        }
    }
}

fn load_asr_layer(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    idx: usize,
) -> Result<(AsrLayer, LoadedAsrLayerNorms), LoadError> {
    let p = format!("model.language_model.layers.{idx}");
    macro_rules! load_vec {
        ($name:literal, $suffix:literal, $shape:ty) => {
            cx.field($name, &format!("{p}.{}", $suffix), |cx| {
                from.host::<bf16, $shape, $shape>(cx)
            })?
            .into_vec()
        };
    }

    let in_norm = load_vec!("input_layernorm", "input_layernorm.weight", m![TalkHidden]);
    let q_vec = load_vec!(
        "q_proj",
        "self_attn.q_proj.weight",
        m![TalkQueries, TalkHidden]
    );
    let k_vec = load_vec!(
        "k_proj",
        "self_attn.k_proj.weight",
        m![TalkKvWidth, TalkHidden]
    );
    let v_vec = load_vec!(
        "v_proj",
        "self_attn.v_proj.weight",
        m![TalkKvWidth, TalkHidden]
    );
    let qkv_proj = AsrDenseOut4In64::<TalkHidden, TalkQkv>::pack(cx, |out, inp| {
        // Cluster-interleaved `[TalkKvHeads / 4, (Q: 1024 | K: 512 | V: 512)]`:
        // Cluster 0 computes Q[0..8], K[0..4], V[0..4]; Cluster 1 computes Q[8..16], K[4..8], V[4..8].
        let cl = out / 2048;
        let rem = out % 2048;
        if rem < 1024 {
            q_vec[(cl * 1024 + rem) * TalkHidden::SIZE + inp]
        } else if rem < 1536 {
            k_vec[(cl * 512 + (rem - 1024)) * TalkHidden::SIZE + inp]
        } else {
            v_vec[(cl * 512 + (rem - 1536)) * TalkHidden::SIZE + inp]
        }
    })?;

    let q_norm = load_vec!("q_norm_w", "self_attn.q_norm.weight", m![Head]);
    let k_norm = load_vec!("k_norm_w", "self_attn.k_norm.weight", m![Head]);
    let o_vec = load_vec!(
        "o_proj",
        "self_attn.o_proj.weight",
        m![TalkHidden, TalkQueries]
    );
    let o_proj = AsrDenseOut4In64::<TalkQueries, TalkHidden>::pack(cx, |out, inp| {
        o_vec[out * TalkQueries::SIZE + inp]
    })?;
    let post_norm = load_vec!(
        "post_attention_layernorm",
        "post_attention_layernorm.weight",
        m![TalkHidden]
    );
    let g_vec = load_vec!(
        "gate_proj",
        "mlp.gate_proj.weight",
        m![TalkInter, TalkHidden]
    );
    let u_vec = load_vec!("up_proj", "mlp.up_proj.weight", m![TalkInter, TalkHidden]);
    let d_vec = load_vec!(
        "down_proj",
        "mlp.down_proj.weight",
        m![TalkHidden, TalkInter]
    );

    let mut gate_up_v = Vec::with_capacity(MlpThirds::SIZE);
    for third in 0..MlpThirds::SIZE {
        let base = third * TalkMlpThird::SIZE;
        gate_up_v.push(AsrSwiGluOut4In64::pack(
            cx,
            |out, inp| g_vec[(base + out) * TalkHidden::SIZE + inp],
            |out, inp| u_vec[(base + out) * TalkHidden::SIZE + inp],
        )?);
    }
    let down_proj = AsrDenseOut4In64::<TalkInter, TalkHidden>::pack(cx, |out, inp| {
        d_vec[out * TalkInter::SIZE + inp]
    })?;

    Ok((
        AsrLayer {
            qkv_proj,
            o_proj,
            gate_up: gate_up_v
                .try_into()
                .unwrap_or_else(|_| unreachable!("exactly 3 MLP thirds")),
            down_proj,
        },
        LoadedAsrLayerNorms {
            in_norm,
            post_norm,
            q_norm,
            k_norm,
        },
    ))
}
