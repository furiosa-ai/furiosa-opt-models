//! 4-PE 8-layer Mimi transformer: 256-slice `Chunk64` zero-HBM LayerNorm, zero-bias dense
//! projections with fused `Gelu2x`, and layer orchestration.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::super::codec::encoder::{
    HalfHead32, Head64, Heads, Heads8, Hidden, Inner, LAYERS, TwoHalves,
};
use super::super::super::codec::floats;
use super::attention::{mimi_causal_attention_1pass, mimi_qk_rope_chunk64};
use super::*;
use crate::load::{Checkpoint, Context, LoadError};
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

#[derive(DeviceSend)]
pub struct NormPe4 {
    pub weight: HbmTensor<bf16, Chip, m![Hidden]>,
    pub bias: HbmTensor<bf16, Chip, m![Hidden]>,
}

#[derive(DeviceSend)]
pub struct MimiLayerPe4 {
    pub input_layernorm: NormPe4,
    pub q: PackedDensePe4<Hidden, Heads, Part64, Blk64>,
    pub k: PackedDensePe4<Hidden, Heads, Part64, Blk64>,
    pub v: PackedDensePe4<Hidden, Heads, Part64, Blk64>,
    pub o_proj: PackedDensePe4<Heads, Hidden, Part64, Blk64>,
    pub post_attention_layernorm: NormPe4,
    pub fc1: PackedDensePe4<Hidden, Inner, Part128, Blk64>,
    /// Pre-scaled by `0.5 * mlp_layer_scale` to pair with fused 1-pass `Gelu2x`.
    pub fc2: PackedDensePe4<Inner, Hidden, Part128, Blk64>,
}

#[derive(DeviceSend)]
pub struct TransformerWeightsPe4 {
    pub layers: [MimiLayerPe4; LAYERS],
    pub rope_cos: HbmTensor<bf16, Chip, m![Frames256, HalfHead32]>,
    pub rope_sin: HbmTensor<bf16, Chip, m![Frames256, HalfHead32]>,
    pub causal_128: HbmTensor<bf16, Chip, m![{ Symbol<axis::Rows<128>> }, Key128]>,
    pub causal_192: HbmTensor<bf16, Chip, m![{ Symbol<axis::Rows<192>> }, Key192]>,
    pub causal_256: HbmTensor<bf16, Chip, m![{ Symbol<axis::Rows<256>> }, Key256]>,
}

#[derive(Clone, Debug)]
pub(super) struct Chunks64Pe4<F>(PhantomData<F>);
impl<F: AxisName> AxisName for Chunks64Pe4<F> {
    const NAME: Ident = Ident::new("Chunks64Pe4");
    const SIZE: usize = {
        assert!(F::SIZE.is_multiple_of(Chunk64::SIZE));
        F::SIZE / Chunk64::SIZE
    };
}
pub(super) type ChunksF64<F> = Symbol<Chunks64Pe4<F>>;

type LnSlices64 = m![Chunk64, Hidden / 128];
type LnAllRed64 = m![Chunk64, LnGroups4];
type LnPart128 = m![Hidden % 128];

pub(super) type RopeSlices64 = m![[Heads8, Chunk64 / 2] # 256];
pub(super) type RopeHalf = m![Chunk64 % 2, HalfHead32];
pub(super) type RopeTwo = m![Chunk64 % 2, TwoHalves, HalfHead32];
pub(super) type RopeL8 = m![Chunk64 % 2, HalfHead32 / 8];
pub(super) type RopeL4 = m![Chunk64 % 2, HalfHead32 / 4];

type AttnSlicesFull<F> = m![[Heads / 64, F / ({ Symbol<<F as MimiChunk64Span>::QRow> })] # 256];
type AttnQRow<F> = m![F % ({ Symbol<<F as MimiChunk64Span>::QRow> })];
type AttnQRow8<F> = m![F % ({ Symbol<<F as MimiChunk64Span>::QRow> }) # 8];
type AttnKey<F> = Symbol<<F as MimiChunk64Span>::Key>;
pub(super) type ASl<F> = AttnSlicesFull<F>;
pub(super) type AQ<F> = AttnQRow<F>;
pub(super) type AQ8<F> = AttnQRow8<F>;
pub(super) type AK<F> = AttnKey<F>;
pub(super) type AQK<F> = m![{ AQ<F> }, { AK<F> }];
pub(super) type AQK8<F> = m![{ AQ<F> }, { AK<F> } / 8];
pub(super) type AQK4<F> = m![{ AQ<F> }, { AK<F> } / 4];

/// All 8 `MimiLayerPe4`s in ONE single 4-PE launch over `F` (`128`, `192`, or `256`) frames.
#[derive(DeviceSend)]
pub struct MimiTransformerPe4<'a, F: MimiChunk64Span> {
    pub weights: &'a TransformerWeightsPe4,
    pub frames: PhantomData<F>,
}

impl<F: MimiChunk64Span, X> !Op<X> for MimiTransformerPe4<'_, F> {}

impl<'x, F: MimiChunk64Span, E> Module<&'x HbmTensor<bf16, Chip, m![F, Hidden]>, E, &mut ()>
    for MimiTransformerPe4<'_, F>
{
    type Output = HbmTensor<bf16, Chip, m![F, Hidden]>;
    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &'x HbmTensor<bf16, Chip, m![F, Hidden]>,
    ) -> Self::Output {
        let mut x = run_mimi_layer_pe4::<F>(device, self.weights, &self.weights.layers[0], input);
        #[unroll]
        for idx in 1..LAYERS {
            x = run_mimi_layer_pe4::<F>(device, self.weights, &self.weights.layers[idx], &x);
        }
        x
    }
}

pub(super) fn read_norm(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    path: &str,
) -> Result<NormPe4, LoadError> {
    let w = floats(cx, from, &format!("{path}.weight"), &[Hidden::SIZE])?;
    let b = floats(cx, from, &format!("{path}.bias"), &[Hidden::SIZE])?;
    Ok(NormPe4 {
        weight: load_t(cx, w.into_iter().map(bf16::from_f32).collect())?,
        bias: load_t(cx, b.into_iter().map(bf16::from_f32).collect())?,
    })
}

pub(super) fn read_layer(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    at: &str,
) -> Result<MimiLayerPe4, LoadError> {
    let (hidden, heads, inner) = (Hidden::SIZE, Heads::SIZE, Inner::SIZE);
    let input_layernorm = read_norm(cx, from, &format!("{at}.input_layernorm"))?;
    let q_scale = 1.0 / (HEAD as f32).sqrt();
    let q_w = floats(
        cx,
        from,
        &format!("{at}.self_attn.q_proj.weight"),
        &[heads, hidden],
    )?;
    let k_w = floats(
        cx,
        from,
        &format!("{at}.self_attn.k_proj.weight"),
        &[heads, hidden],
    )?;
    let v_w = floats(
        cx,
        from,
        &format!("{at}.self_attn.v_proj.weight"),
        &[heads, hidden],
    )?;
    let scale = floats(
        cx,
        from,
        &format!("{at}.self_attn_layer_scale.scale"),
        &[hidden],
    )?;
    let o_w = floats(
        cx,
        from,
        &format!("{at}.self_attn.o_proj.weight"),
        &[hidden, heads],
    )?;
    let post_attention_layernorm = read_norm(cx, from, &format!("{at}.post_attention_layernorm"))?;
    let fc1_w = floats(cx, from, &format!("{at}.mlp.fc1.weight"), &[inner, hidden])?;
    let mlp_scale = floats(cx, from, &format!("{at}.mlp_layer_scale.scale"), &[hidden])?;
    let fc2_w = floats(cx, from, &format!("{at}.mlp.fc2.weight"), &[hidden, inner])?;
    Ok(MimiLayerPe4 {
        input_layernorm,
        q: PackedDensePe4::pack(cx, |o, i| q_scale * q_w[o * hidden + i])?,
        k: PackedDensePe4::pack(cx, |o, i| k_w[o * hidden + i])?,
        v: PackedDensePe4::pack(cx, |o, i| v_w[o * hidden + i])?,
        o_proj: PackedDensePe4::pack(cx, |o, i| scale[o] * o_w[o * heads + i])?,
        post_attention_layernorm,
        fc1: PackedDensePe4::pack(cx, |o, i| fc1_w[o * hidden + i])?,
        fc2: PackedDensePe4::pack(cx, |o, i| 0.5 * mlp_scale[o] * fc2_w[o * inner + i])?,
    })
}

fn layer_norm_chunk64<F: AxisName>(
    device: &mut Device,
    norm: &NormPe4,
    input: &Hbm<bf16, m![F, Hidden]>,
) -> Hbm<bf16, m![F, Hidden]> {
    const N_F32: f32 = Hidden::SIZE as f32;
    let load_param =
        |dev: &mut Device, t: &Hbm<bf16, m![Hidden]>| -> Vrf<f32, LnSlices64, LnPart128> {
            let dm: Dm<bf16, LnSlices64, LnPart128> = t.to_dm(&mut dev.tdma);
            dev.sub
                .begin(dm.view())
                .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
                .to_vrf()
        };
    let w_vrf = load_param(device, &norm.weight);
    let b_vrf = load_param(device, &norm.bias);

    let x_chunks: HbmV<'_, bf16, m![{ ChunksF64<F> }, Chunk64, Hidden]> =
        unsafe { input.view().reshape() };
    let mut out_chunks: Hbm<bf16, m![{ ChunksF64<F> }, Chunk64, Hidden]> = HbmTensor::new();

    for chunk in 0..Chunks64Pe4::<F>::SIZE {
        let x_dm: Dm<bf16, LnSlices64, LnPart128> = x_chunks
            .tile::<m![{ ChunksF64<F> }], 1, m![{ ChunksF64<F> } = 1 # ({ ChunksF64<F> }), Chunk64, Hidden]>(chunk)
            .to_dm(&mut device.tdma);

        let ln_reduce = |dev: &mut Device,
                         x: &Dm<bf16, LnSlices64, LnPart128>,
                         center: Option<&Vrf<f32, LnSlices64, m![1 # 8]>>|
         -> Dm<f32, LnSlices64, m![1 # 8]> {
            let ve = dev
                .main
                .begin(x.view())
                .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Hidden % 128 / 4], m![Hidden % 4]>();
            let red: Dm<f32, LnAllRed64, m![1 # 8]> = if let Some(m) = center {
                ve.vector_fp_binary(FpBinaryOp::SubF, m)
                    .vector_stash()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
                    .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(
                        IntraSliceReduceOpF32::Add,
                    )
                    .vector_fp_div(N_F32)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_inter_slice_reduce::<LnAllRed64, m![1]>(InterSliceReduceOpF32::Add)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit()
            } else {
                ve.vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
                    .vector_fp_div(N_F32)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_inter_slice_reduce::<LnAllRed64, m![1]>(InterSliceReduceOpF32::Add)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit()
            };
            unsafe { red.reshape() }
        };
        let mean_dm = ln_reduce(device, &x_dm, None);
        let mean_vrf: Vrf<f32, LnSlices64, m![1 # 8]> = device
            .sub
            .begin(mean_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        drop(mean_dm);
        let var_dm = ln_reduce(device, &x_dm, Some(&mean_vrf));
        let rstd_vrf: Vrf<f32, LnSlices64, m![1 # 8]> = device
            .sub
            .begin(var_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, EPS)
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf();
        drop(var_dm);

        let out_dm: Dm<bf16, LnSlices64, LnPart128> = device
            .main
            .begin(x_dm.view())
            .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 128 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &mean_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &rstd_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &w_vrf)
            .vector_widen_concat::<m![Hidden % 128 / 8], m![Hidden % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &b_vrf)
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();
        drop(x_dm);
        drop(mean_vrf);
        drop(rstd_vrf);

        out_dm.view().to_hbm_view(
            &mut device.tdma,
            out_chunks.view_mut().tile::<m![{ ChunksF64<F> }], 1, m![
                { ChunksF64<F> } = 1 #{!} ({ ChunksF64<F> }),
                Chunk64,
                Hidden
            ]>(chunk),
        );
    }
    unsafe { out_chunks.reshape() }
}

/// Zero-bias hoisted 1-pass dense projection with optional fused VRF residual add or `Gelu2x`.
pub(super) fn run_dense_pe4<
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Part: AxisName,
    Blk: AxisName,
    Tile: AxisName,
    const GELU2X: bool,
>(
    device: &mut Device,
    proj: &PackedDensePe4<In, Out, Part, Blk>,
    input: &Hbm<bf16, m![R, In]>,
    residual: Option<&Hbm<bf16, m![R, Out]>>,
) -> Hbm<bf16, m![R, Out]> {
    const {
        assert!(R::SIZE.is_multiple_of(Tile::SIZE));
        assert!(MimiRg::<In, Out, Part, Blk, Tile>::SIZE * Blk::SIZE <= 2048);
    };

    let w_dm: Dm<
        bf16,
        PSlices<In, Out, Part, Blk, Tile>,
        m![{ PWithin<Out, Blk> }, { PPartIn<In, Part> }],
    > = proj.weight.to_dm(&mut device.tdma);
    let reg = load_dense_trf::<In, Out, Part, Blk, Tile>(device, w_dm);

    let in_view: HbmV<'_, bf16, m![{ TileCnt<R, Tile> }, Tile, In]> =
        unsafe { input.view().reshape() };
    let mut output: Hbm<bf16, m![{ TileCnt<R, Tile> }, Tile, Out]> = HbmTensor::new();

    for at in 0..TilesPe4::<R, Tile>::SIZE {
        let col_dm: Dm<
            bf16,
            PSlices<In, Out, Part, Blk, Tile>,
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PPartIn<In, Part> }],
        > = tile_cnt!(in_view, at, R, Tile, In).to_dm(&mut device.tdma);

        let result: Dm<
            bf16,
            PReduced<In, Out, Part, Blk, Tile>,
            m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
        > = if let Some(res) = residual {
            let res_view: HbmV<'_, bf16, m![{ TileCnt<R, Tile> }, Tile, Out]> =
                unsafe { res.view().reshape() };
            let res_dm: Dm<
                bf16,
                PReduced<In, Out, Part, Blk, Tile>,
                m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }],
            > = tile_cnt!(res_view, at, R, Tile, Out).to_dm(&mut device.tdma);
            let res_vrf: Vrf<f32, PReduced<In, Out, Part, Blk, Tile>, m![{ PRow<In, Out, Part, Blk, Tile> }, { PWithin<Out, Blk> }]> = device
                    .sub
                    .begin(res_dm.view())
                    .fetch::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>()
                    .to_vrf();
            drop(res_dm);
            let out = dense_contract_ve!(device, col_dm, reg, In, Out, Part, Blk, Tile)
                .vector_clip(ClipBinaryOpF32::Add, &res_vrf)
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(res_vrf);
            out
        } else if const { GELU2X } {
            dense_contract_ve!(device, col_dm, reg, In, Out, Part, Blk, Tile)
                    .vector_narrow_split::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }, Out % 8 / 4], m![Out % 4]>()
                    .vector_stash()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), core::f32::consts::FRAC_1_SQRT_2)
                    .vector_fp_unary(FpUnaryOp::Erf)
                    .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
                    .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul1), BinaryArgMode::Mode10, Stash)
                    .vector_widen_concat::<m![{ PRow<In, Out, Part, Blk, Tile> }, { PLanes<Out, Blk> }], m![Out % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Out % 8 # 16]>()
                    .commit_trim::<m![Out % 8]>()
                    .commit()
        } else {
            dense_contract_ve!(device, col_dm, reg, In, Out, Part, Blk, Tile)
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit()
        };
        drop(col_dm);

        result.view().to_hbm_view(
            &mut device.tdma,
            tile_cnt!(mut output.view_mut(), at, R, Tile, Out),
        );
    }
    unsafe { output.reshape() }
}

fn run_mimi_layer_pe4<F: MimiChunk64Span>(
    device: &mut Device,
    tr: &TransformerWeightsPe4,
    layer: &MimiLayerPe4,
    x: &Hbm<bf16, m![F, Hidden]>,
) -> Hbm<bf16, m![F, Hidden]> {
    let normed = layer_norm_chunk64::<F>(device, &layer.input_layernorm, x);
    let q_raw = run_dense_pe4::<F, Hidden, Heads, Part64, Blk64, Chunk64, false>(
        device, &layer.q, &normed, None,
    );
    let k_raw = run_dense_pe4::<F, Hidden, Heads, Part64, Blk64, Chunk64, false>(
        device, &layer.k, &normed, None,
    );
    let v = run_dense_pe4::<F, Hidden, Heads, Part64, Blk64, Chunk64, false>(
        device, &layer.v, &normed, None,
    );
    drop(normed);

    let q_h: Hbm<bf16, m![F, Heads8, Head64]> = unsafe { q_raw.reshape() };
    let k_h: Hbm<bf16, m![F, Heads8, Head64]> = unsafe { k_raw.reshape() };
    let (q_rot, k_rot) = mimi_qk_rope_chunk64::<F>(device, &q_h, &k_h, &tr.rope_cos, &tr.rope_sin);
    let q: Hbm<bf16, m![F, Heads]> = unsafe { q_rot.reshape() };
    let k: Hbm<bf16, m![F, Heads]> = unsafe { k_rot.reshape() };
    drop(q_h);
    drop(k_h);

    let attended = mimi_causal_attention_1pass::<F>(device, &q, &k, &v, F::causal_mask(tr));
    drop(q);
    drop(k);
    drop(v);
    let x_mid = run_dense_pe4::<F, Heads, Hidden, Part64, Blk64, Chunk64, false>(
        device,
        &layer.o_proj,
        &attended,
        Some(x),
    );
    drop(attended);

    let normed2 = layer_norm_chunk64::<F>(device, &layer.post_attention_layernorm, &x_mid);
    let act = run_dense_pe4::<F, Hidden, Inner, Part128, Blk64, Chunk64, true>(
        device, &layer.fc1, &normed2, None,
    );
    drop(normed2);
    run_dense_pe4::<F, Inner, Hidden, Part128, Blk64, Chunk64, false>(
        device,
        &layer.fc2,
        &act,
        Some(&x_mid),
    )
}

// ============================================================================
// Downsample + In-Device 16-Codebook RVQ (`RvqPe4`)
// ============================================================================
