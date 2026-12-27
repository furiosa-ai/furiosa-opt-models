//! PR #99 8-PE baseline speech-decoder front-end weights (`LayerBase`, `FrontBase`).

use furiosa_opt_std::prelude::*;

use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::linear::Linear;
use crate::tensor::parallel::Chip;

use super::super::{Biased, Latent, floats};
use super::*;

// ---------------------------------------------------------------------------

/// PR #99 baseline `pre_transformer` layer for 8-PE execution.
#[derive(DeviceSend)]
pub struct LayerBase {
    pub input_layernorm: Norm,
    pub q: [Linear<Narrow, Attention, Chip>; 2],
    pub k: [Linear<Narrow, Attention, Chip>; 2],
    pub v: HbmTensor<bf16, Chip, m![Attention, Narrow]>,
    pub o_proj: Linear<Attention, Narrow, Chip>,
    pub post_attention_layernorm: Norm,
    pub gate: Linear<Narrow, Inner, Chip>,
    pub up: Linear<Narrow, Inner, Chip>,
    pub down: Linear<Inner, Narrow, Chip>,
}

/// PR #99 baseline front-end weights for 8-PE execution.
#[derive(DeviceSend)]
pub struct FrontBase {
    pub quantize: Linear<Picked, Quantized, Chip>,
    pub pre_conv: [Biased<Quantized, Latent>; 3],
    pub input_proj: Biased<Latent, Narrow>,
    pub layers: [LayerBase; LAYERS],
    pub norm: Norm,
    pub output_proj: Biased<Narrow, Latent>,
    pub rotation: [FrameHeads; 2],
    pub keys: [FrameHeads; HEADS],
    pub values: HbmTensor<bf16, Chip, m![Attention, Keyed]>,
    pub masses: Linear<Keyed, Attention, Chip>,
    pub window: HbmTensor<bf16, Chip, m![Frames, Keyed]>,
    pub repeated: [HbmBuffer; 2],
}

// ---------------------------------------------------------------------------
// 4-PE fast front-end weights

impl LayerBase {
    pub(super) fn read(
        cx: &mut Context<'_>,
        from: &Checkpoint,
        at: &str,
    ) -> Result<Self, LoadError> {
        let (narrow, attention, inner) = (Narrow::SIZE, Attention::SIZE, Inner::SIZE);
        let input_layernorm = norm(cx, from, &format!("{at}.input_layernorm.weight"))?;
        let mut rotated = |name: &str, scale: f32| -> Result<_, LoadError> {
            let weight = floats(
                cx,
                from,
                &format!("{at}.self_attn.{name}.weight"),
                &[attention, narrow],
            )?;
            let own = linear::<Narrow, Attention>(cx, |o, i| scale * weight[o * narrow + i])?;
            let turned = linear::<Narrow, Attention>(cx, |o, i| {
                let (head, feature) = (o / HEAD, o % HEAD);
                let (source, sign) = match feature < HEAD / 2 {
                    true => (feature + HEAD / 2, -1.0),
                    false => (feature - HEAD / 2, 1.0),
                };
                sign * scale * weight[(head * HEAD + source) * narrow + i]
            })?;
            Ok([own, turned])
        };
        let q = rotated("q_proj", 1.0 / (HEAD as f32).sqrt())?;
        let k = rotated("k_proj", 1.0)?;
        let v_w = floats(
            cx,
            from,
            &format!("{at}.self_attn.v_proj.weight"),
            &[attention, narrow],
        )?;
        let v = HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Attention, Narrow]>::from_vec(
                v_w.into_iter().map(bf16::from_f32).collect::<Vec<_>>(),
            ),
        )?;
        let o_scale = floats(
            cx,
            from,
            &format!("{at}.self_attn_layer_scale.scale"),
            &[narrow],
        )?;
        let o_w = floats(
            cx,
            from,
            &format!("{at}.self_attn.o_proj.weight"),
            &[narrow, attention],
        )?;
        let o_proj = linear::<Attention, Narrow>(cx, |o, i| o_scale[o] * o_w[o * attention + i])?;
        let post_attention_layernorm =
            norm(cx, from, &format!("{at}.post_attention_layernorm.weight"))?;
        let g_w = floats(
            cx,
            from,
            &format!("{at}.mlp.gate_proj.weight"),
            &[inner, narrow],
        )?;
        let gate = linear::<Narrow, Inner>(cx, |o, i| g_w[o * narrow + i])?;
        let u_w = floats(
            cx,
            from,
            &format!("{at}.mlp.up_proj.weight"),
            &[inner, narrow],
        )?;
        let up = linear::<Narrow, Inner>(cx, |o, i| u_w[o * narrow + i])?;
        let d_scale = floats(cx, from, &format!("{at}.mlp_layer_scale.scale"), &[narrow])?;
        let d_w = floats(
            cx,
            from,
            &format!("{at}.mlp.down_proj.weight"),
            &[narrow, inner],
        )?;
        let down = linear::<Inner, Narrow>(cx, |o, i| d_scale[o] * d_w[o * inner + i])?;
        Ok(Self {
            input_layernorm,
            q,
            k,
            v,
            o_proj,
            post_attention_layernorm,
            gate,
            up,
            down,
        })
    }
}
