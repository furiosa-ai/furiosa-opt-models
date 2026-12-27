//! Checkpoint weight packing, hoisted DM norm/attention constants, and KV-cache layout
//! for the 4-PE Qwen3-TTS Talker.

use super::super::common::*;
use super::fused::{SingleDenseHalfResidual, SingleDenseSwiGlu};
use super::proj::{SingleDenseCodecHead, SingleDenseQkv};
use super::{
    HalfHead, KvChunk, MaxKvChunks, MlpThirds, NormGroups32, PrefillQBatch32, ROPE_THETA,
    TalkBatch32, TalkGroups, TalkHidden, TalkInter, TalkKvCap, TalkKvHeads, TalkKvWidth,
    TalkLayers, TalkMlpThird, TalkQkv, TalkQueries, Tile32, Wave8, Waves4,
};
use crate::Module;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::models::decoder::attention::Head;
use crate::models::decoder::attention::qwen3_tts::{Codebook, Talked};
use crate::ops::normalization::Lanes;
use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

#[derive(DeviceSend)]
pub struct FastTalkerPe4Layer {
    pub qkv_proj: SingleDenseQkv<TalkHidden, TalkQkv>,
    pub o_proj: SingleDenseHalfResidual<TalkQueries>,
    pub gate_up: [SingleDenseSwiGlu; MlpThirds::SIZE],
    pub down_proj: SingleDenseHalfResidual<TalkInter>,
}

/// Persistent dense chunked KV cache for all 28 Talker layers on 4-PE (`8.45 GiB` HBM):
/// `[TalkKvHeads=8, TalkBatch32=32, MaxKvChunks=36, KvChunk=64, Head=128]` (`cap = 2304`).
#[derive(DeviceSend)]
pub struct TalkKvPe4 {
    pub k: Slice<HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>>,
    pub v: Slice<HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>>,
}

#[derive(DeviceSend)]
pub struct FastTalkerPe4 {
    pub layers: [FastTalkerPe4Layer; TalkLayers::SIZE],
    pub in_norm_all: Hbm1<bf16, m![TalkLayers, TalkHidden]>,
    pub post_norm_all: Hbm1<bf16, m![TalkLayers, TalkHidden]>,
    pub q_norm_all: Hbm1<bf16, m![TalkLayers, Head]>,
    pub k_norm_all: Hbm1<bf16, m![TalkLayers, Head]>,
    pub norm: Hbm1<bf16, m![TalkHidden]>,
    pub codec_head: SingleDenseCodecHead,
    pub rope_cos: Hbm1<bf16, m![TalkKvCap, HalfHead]>,
    pub rope_sin: Hbm1<bf16, m![TalkKvCap, HalfHead]>,
    pub chunk_offsets: Hbm1<i32, m![KvChunk]>,
    pub init_max: Hbm1<f32, m![TalkGroups, 1 # 8]>,
    pub init_sum: Hbm1<f32, m![TalkGroups, 1 # 8]>,
    pub init_acc: Hbm1<f32, m![Head / 32, TalkGroups # 8, Head % 32]>,
}

pub(super) struct LoadedLayerNorms {
    in_norm: Vec<bf16>,
    post_norm: Vec<bf16>,
    q_norm: Vec<bf16>,
    k_norm: Vec<bf16>,
}

impl<'a> Load<&'a Checkpoint> for FastTalkerPe4 {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let mut layers = Vec::with_capacity(TalkLayers::SIZE);
        let mut in_norm_vec = Vec::with_capacity(TalkLayers::SIZE * TalkHidden::SIZE);
        let mut post_norm_vec = Vec::with_capacity(TalkLayers::SIZE * TalkHidden::SIZE);
        let mut q_norm_vec = Vec::with_capacity(TalkLayers::SIZE * Head::SIZE);
        let mut k_norm_vec = Vec::with_capacity(TalkLayers::SIZE * Head::SIZE);
        for idx in 0..TalkLayers::SIZE {
            let (layer, norms) = load_layer(context, from, idx)?;
            layers.push(layer);
            in_norm_vec.extend_from_slice(&norms.in_norm);
            post_norm_vec.extend_from_slice(&norms.post_norm);
            q_norm_vec.extend_from_slice(&norms.q_norm);
            k_norm_vec.extend_from_slice(&norms.k_norm);
        }
        let in_norm_all = hbm_load!(context, bf16, m![TalkLayers, TalkHidden], in_norm_vec)?;
        let post_norm_all = hbm_load!(context, bf16, m![TalkLayers, TalkHidden], post_norm_vec)?;
        let q_norm_all = hbm_load!(context, bf16, m![TalkLayers, Head], q_norm_vec)?;
        let k_norm_all = hbm_load!(context, bf16, m![TalkLayers, Head], k_norm_vec)?;
        let norm = context.field("norm", "model.norm.weight", |cx| HbmTensor::load(cx, from))?;
        let head_w = context
            .field("codec_head", "codec_head.weight", |cx| {
                from.host::<bf16, m![Talked, TalkHidden], m![Talked, TalkHidden]>(cx)
            })?
            .into_vec();
        let (_, eos) = context.config_number(from, "talker_config.codec_eos_token_id")?;
        let eos = eos as usize;
        let codec_head = SingleDenseCodecHead::pack(
            context,
            |out, inp| head_w[out * TalkHidden::SIZE + inp].to_f32(),
            |out| {
                if out < Codebook::SIZE || out == eos {
                    0.0
                } else {
                    -1e30
                }
            },
        )?;

        let mut cos_vec = Vec::with_capacity(TalkKvCap::SIZE * HalfHead::SIZE);
        let mut sin_vec = Vec::with_capacity(TalkKvCap::SIZE * HalfHead::SIZE);
        for pos in 0..TalkKvCap::SIZE {
            for k in 0..HalfHead::SIZE {
                let freq = 1.0 / ROPE_THETA.powf((2 * k) as f64 / Head::SIZE as f64);
                let angle = (pos as f64) * freq;
                cos_vec.push(bf16::from_f32(angle.cos() as f32));
                sin_vec.push(bf16::from_f32(angle.sin() as f32));
            }
        }
        let rope_cos = hbm_load!(context, bf16, m![TalkKvCap, HalfHead], cos_vec)?;
        let rope_sin = hbm_load!(context, bf16, m![TalkKvCap, HalfHead], sin_vec)?;
        let offsets: Vec<i32> = (0..KvChunk::SIZE as i32).collect();
        let chunk_offsets = hbm_load!(context, i32, m![KvChunk], offsets)?;
        let init_max = hbm_load!(
            context,
            f32,
            m![TalkGroups, 1 # 8],
            vec![-1e20f32; TalkGroups::SIZE * 8]
        )?;
        let init_sum = hbm_load!(
            context,
            f32,
            m![TalkGroups, 1 # 8],
            vec![0.0f32; TalkGroups::SIZE * 8]
        )?;
        let init_acc = hbm_load!(
            context,
            f32,
            m![Head / 32, TalkGroups # 8, Head % 32],
            vec![0.0f32; 4 * 8 * 32]
        )?;

        Ok(Self {
            layers: layers
                .try_into()
                .unwrap_or_else(|_| unreachable!("exactly 28 talker layers")),
            in_norm_all,
            post_norm_all,
            q_norm_all,
            k_norm_all,
            norm,
            codec_head,
            rope_cos,
            rope_sin,
            chunk_offsets,
            init_max,
            init_sum,
            init_acc,
        })
    }
}

pub(super) type BlkNormSlices32 = m![[Tile32 / 4, TalkHidden / 64] # 256];
pub(super) type BlkNormSlicesW = m![Waves4, Wave8 / 4, TalkHidden / 64];
pub(super) type BlkNormReducedW = m![Waves4, Wave8 / 4, NormGroups32];
pub(super) type BlkNormLanesW = Lanes<
    m![Wave8 % 4, TalkHidden % 64 / 8],
    m![TalkHidden % 8],
    m![Wave8 % 4, TalkHidden % 64 / 4],
    m![TalkHidden % 4],
    m![Wave8 % 4, TalkHidden % 64 / 16],
    m![TalkHidden % 16],
>;

pub(super) struct HoistedNorms<S: M> {
    pub(super) in_norm_all_dm: Dm1<bf16, BlkNormSlicesW, m![TalkLayers, TalkHidden % 64]>,
    pub(super) post_norm_all_dm: Dm1<bf16, BlkNormSlicesW, m![TalkLayers, TalkHidden % 64]>,
    q_norm_all_dm: Dm1<bf16, S, m![TalkLayers, Head]>,
    k_norm_all_dm: Dm1<bf16, S, m![TalkLayers, Head]>,
}

impl<S: M> HoistedNorms<S> {
    pub(super) fn load(model: &FastTalkerPe4, device: &mut Device) -> Self {
        Self {
            in_norm_all_dm: model.in_norm_all.to_dm(&mut device.tdma),
            post_norm_all_dm: model.post_norm_all.to_dm(&mut device.tdma),
            q_norm_all_dm: model.q_norm_all.to_dm(&mut device.tdma),
            k_norm_all_dm: model.k_norm_all.to_dm(&mut device.tdma),
        }
    }

    pub(super) fn q_view(&self, l: usize) -> DmV1<'_, bf16, S, m![TalkLayers = 1 # 28, Head]> {
        self.q_norm_all_dm
            .view()
            .tile::<m![TalkLayers], 1, m![TalkLayers = 1 # 28, Head]>(l)
    }

    pub(super) fn k_view(&self, l: usize) -> DmV1<'_, bf16, S, m![TalkLayers = 1 # 28, Head]> {
        self.k_norm_all_dm
            .view()
            .tile::<m![TalkLayers], 1, m![TalkLayers = 1 # 28, Head]>(l)
    }
}

pub(super) type AttnSlices32 = m![[TalkKvHeads, TalkBatch32] # 256];
pub(super) type AttnSlicesW = m![TalkKvHeads, Waves4, Wave8];
pub(super) type PrefillAttnSlices32 = m![[TalkKvHeads, PrefillQBatch32] # 256];

pub(super) struct HoistedAttnConsts<S: M> {
    pub(super) offsets_dm: Dm1<i32, S, m![KvChunk]>,
    init_max_dm: Dm1<f32, S, m![TalkGroups, 1 # 8]>,
    init_sum_dm: Dm1<f32, S, m![TalkGroups, 1 # 8]>,
    init_acc_dm: Dm1<f32, S, m![Head / 32, TalkGroups # 8, Head % 32]>,
}

impl<S: M> HoistedAttnConsts<S> {
    pub(super) fn load(model: &FastTalkerPe4, device: &mut Device) -> Self {
        Self {
            offsets_dm: model.chunk_offsets.to_dm(&mut device.tdma),
            init_max_dm: model.init_max.to_dm(&mut device.tdma),
            init_sum_dm: model.init_sum.to_dm(&mut device.tdma),
            init_acc_dm: model.init_acc.to_dm(&mut device.tdma),
        }
    }

    pub(super) fn init_state(
        &self,
        device: &mut Device,
        pos_dm: &Dm1<i32, S, m![1 # 8]>,
    ) -> (
        Dm1<f32, S, m![TalkGroups, 1 # 8]>,
        Dm1<f32, S, m![TalkGroups, 1 # 8]>,
        Dm1<f32, S, m![Head / 32, TalkGroups # 8, Head % 32]>,
        Dm1<i32, S, m![1 # 8]>,
    ) {
        let chunk_base_dm: Dm1<i32, S, m![1 # 8]> = vec_main!(device, pos_dm.view(), m![1], m![1 # 8], TagMode::Zero, .vector_logic(LogicBinaryOpI32::BitAnd, 0i32))
            .commit_trim::<m![1 # 8]>()
            .commit();
        let mut r_max: Dm1<f32, S, m![TalkGroups, 1 # 8]> = DmTensor::new();
        self.init_max_dm
            .view()
            .to_dm_view(&mut device.tdma, r_max.view_mut());
        let mut r_sum: Dm1<f32, S, m![TalkGroups, 1 # 8]> = DmTensor::new();
        self.init_sum_dm
            .view()
            .to_dm_view(&mut device.tdma, r_sum.view_mut());
        let mut acc: Dm1<f32, S, m![Head / 32, TalkGroups # 8, Head % 32]> = DmTensor::new();
        self.init_acc_dm
            .view()
            .to_dm_view(&mut device.tdma, acc.view_mut());
        (r_max, r_sum, acc, chunk_base_dm)
    }
}

/// Device-side zero-initializer for one layer's 4-PE KV tensor.
#[derive(Default, Clone, Copy, DeviceSend)]
pub struct ZeroTalkKvPe4Layer;

impl<E>
    Module<
        &HbmTensor<bf16, Chip, m![KvChunk, Head]>,
        E,
        &mut HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>,
    > for ZeroTalkKvPe4Layer
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut HbmTensor<bf16, Chip, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>,
        zero_chunk: &HbmTensor<bf16, Chip, m![KvChunk, Head]>,
    ) {
        let z_dm: Dm1<bf16, AttnSlices32, m![KvChunk, Head]> = zero_chunk.to_dm(&mut device.tdma);
        for c in 0..MaxKvChunks::SIZE {
            z_dm.view().to_hbm_view(
                &mut device.tdma,
                kv.view_mut().tile::<m![MaxKvChunks], 1, m![
                    TalkKvHeads,
                    TalkBatch32,
                    MaxKvChunks = 1 #{!} 36,
                    KvChunk,
                    Head
                ]>(c),
            );
        }
    }
}

/// Wave-sliced KV scatter byte offsets prepared once before the 28-layer loop, eliminating
pub(super) fn load_layer(
    context: &mut Context<'_>,
    from: &Checkpoint,
    idx: usize,
) -> Result<(FastTalkerPe4Layer, LoadedLayerNorms), LoadError> {
    let prefix = format!("model.layers.{idx}");
    macro_rules! load_bf16 {
        ($field:expr, $suffix:expr, $ty:ty) => {
            context
                .field($field, &format!("{prefix}.{}", $suffix), |cx| {
                    from.host::<bf16, $ty, $ty>(cx)
                })?
                .into_vec()
        };
    }

    let in_norm = load_bf16!("input_layernorm", "input_layernorm.weight", m![TalkHidden]);
    let q_vec = load_bf16!(
        "q_proj",
        "self_attn.q_proj.weight",
        m![TalkQueries, TalkHidden]
    );
    let k_vec = load_bf16!(
        "k_proj",
        "self_attn.k_proj.weight",
        m![TalkKvWidth, TalkHidden]
    );
    let v_vec = load_bf16!(
        "v_proj",
        "self_attn.v_proj.weight",
        m![TalkKvWidth, TalkHidden]
    );
    let qkv_proj = SingleDenseQkv::<TalkHidden, TalkQkv>::pack(context, |out, inp| {
        if out < TalkQueries::SIZE {
            q_vec[out * TalkHidden::SIZE + inp].to_f32()
        } else if out < TalkQueries::SIZE + TalkKvWidth::SIZE {
            k_vec[(out - TalkQueries::SIZE) * TalkHidden::SIZE + inp].to_f32()
        } else {
            v_vec[(out - TalkQueries::SIZE - TalkKvWidth::SIZE) * TalkHidden::SIZE + inp].to_f32()
        }
    })?;
    let q_norm = load_bf16!("q_norm", "self_attn.q_norm.weight", m![Head]);
    let k_norm = load_bf16!("k_norm", "self_attn.k_norm.weight", m![Head]);
    let o_vec = load_bf16!(
        "o_proj",
        "self_attn.o_proj.weight",
        m![TalkHidden, TalkQueries]
    );
    let o_proj = SingleDenseHalfResidual::<TalkQueries>::pack(context, |out, inp| {
        o_vec[out * TalkQueries::SIZE + inp].to_f32()
    })?;
    let post_norm = load_bf16!(
        "post_attention_layernorm",
        "post_attention_layernorm.weight",
        m![TalkHidden]
    );
    let gate_vec = load_bf16!(
        "gate_proj",
        "mlp.gate_proj.weight",
        m![TalkInter, TalkHidden]
    );
    let up_vec = load_bf16!("up_proj", "mlp.up_proj.weight", m![TalkInter, TalkHidden]);
    let mut gate_up = Vec::with_capacity(MlpThirds::SIZE);
    for t in 0..MlpThirds::SIZE {
        let base = t * TalkMlpThird::SIZE;
        gate_up.push(SingleDenseSwiGlu::pack(
            context,
            |out, inp| gate_vec[(base + out) * TalkHidden::SIZE + inp].to_f32(),
            |out, inp| up_vec[(base + out) * TalkHidden::SIZE + inp].to_f32(),
        )?);
    }
    let gate_up: [SingleDenseSwiGlu; MlpThirds::SIZE] = gate_up
        .try_into()
        .unwrap_or_else(|_| unreachable!("exactly 3 MLP thirds"));
    let down_vec = load_bf16!(
        "down_proj",
        "mlp.down_proj.weight",
        m![TalkHidden, TalkInter]
    );
    let down_proj = SingleDenseHalfResidual::<TalkInter>::pack(context, |out, inp| {
        down_vec[out * TalkInter::SIZE + inp].to_f32()
    })?;

    Ok((
        FastTalkerPe4Layer {
            qkv_proj,
            o_proj,
            gate_up,
            down_proj,
        },
        LoadedLayerNorms {
            in_norm,
            post_norm,
            q_norm,
            k_norm,
        },
    ))
}
