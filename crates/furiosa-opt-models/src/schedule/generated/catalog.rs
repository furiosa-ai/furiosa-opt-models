//! Plain-Rust schedules for ten real-[`Module`] architecture families composed directly over
//! five-level [`Mapping`] boundaries and [`Method`] environments.

use super::super::algebra::Transfer;
use super::mappings::*;
use crate::Module;
use crate::modules::residual::hyper::HyperMix;
use crate::ops::convolution::windowed::WindowedConv;
use crate::ops::linear::grouped_moe::GroupedMoe;
use crate::ops::normalization::sandwich::Sandwich;
use crate::ops::pointwise::snake::Snake;
use crate::ops::recurrent::gated_delta::GatedDelta;
use furiosa_opt_std::prelude::Device;

/// Ten architecture families executed directly through [`Module::forward`] and plain Rust loops.
pub const CATALOG_FAMILIES: &[&str] = &[
    "dense_bf16_decoder",
    "dense_fp8_tp2_decoder",
    "nvfp4_sandwich_decoder",
    "audio_snake_codec",
    "hybrid_gated_delta_decoder",
    "hybrid_hyper_moe_tp4",
    "hybrid_grouped_moe_tp2",
    "compressed_latent_hyper_moe",
    "adaptive_diffusion_block",
    "sparse_moe_decoder",
];

pub trait SubStep<H> = Step<H, SubBf16>;
pub trait TdmaStep<H> = Step<H, TdmaTransfer>;
pub trait PdmaStep<H> = Step<H, PdmaTransfer>;
pub trait Bf16Step<H> = Step<H, MainBf16>;
pub trait Fp8Step<H> = Step<H, MainFp8>;

/// Main BF16 dense decoder composing norm, attention, MLP, and TDMA readout.
pub fn dense_bf16_decoder<H>(
    device: &mut Device,
    x: H,
    (norm, sync, head): (&impl SubStep<H>, &impl TdmaStep<H>, &impl Bf16Step<H>),
    (attn, mlp): (&impl Bf16Step<H>, &impl Bf16Step<H>),
) -> H {
    let mut h = norm.forward(device, SubBf16::default(), &mut (), x);
    for _ in 0..32 {
        let a = attn.forward(device, MainBf16::default(), &mut (), h);
        let a = convert::<DmAttn, DmAct, { Transfer::Switch }, _>(device, a);
        h = mlp.forward(device, MainBf16::default(), &mut (), a);
    }
    let h = convert::<DmAct, HbmIo, { Transfer::Tdma }, _>(device, h);
    let h = sync.forward(device, TdmaTransfer::default(), &mut (), h);
    head.forward(device, MainBf16::default(), &mut (), h)
}

/// Dense FP8 TP2 decoder composing FP8 QKV, BF16 attention, FP8 MLP, and TP2 AllReduce.
pub fn dense_fp8_tp2_decoder<H>(
    device: &mut Device,
    x: H,
    (norm, sync, head): (&impl SubStep<H>, &impl PdmaStep<H>, &impl Fp8Step<H>),
    (qkv, attn, mlp): (&impl Fp8Step<H>, &impl Bf16Step<H>, &impl Fp8Step<H>),
) -> H {
    let mut h = norm.forward(device, SubBf16::default(), &mut (), x);
    for _ in 0..32 {
        let q = qkv.forward(device, MainFp8::default(), &mut (), h);
        let q = convert::<DmAct, DmAttn, { Transfer::Switch }, _>(device, q);
        let a = attn.forward(device, MainBf16::default(), &mut (), q);
        let m = mlp.forward(device, MainFp8::default(), &mut (), a);
        let m = convert::<DmAct, HbmTp2, { Transfer::Pdma }, _>(device, m);
        h = sync.forward(device, PdmaTransfer::default(), &mut (), m);
    }
    let h = convert::<HbmTp2, HbmIo, { Transfer::Pdma }, _>(device, h);
    head.forward(device, MainFp8::default(), &mut (), h)
}

/// NVFP4 sandwich-norm decoder composing [`Sandwich`] blocks over NVFP4 projections.
pub fn nvfp4_sandwich_decoder<H, P, B, C>(
    device: &mut Device,
    x: H,
    (norm, sync, head): (&impl SubStep<H>, &impl TdmaStep<H>, &impl Fp8Step<H>),
    [attn, mlp]: [&Sandwich<P, B, P, C>; 2],
) -> H
where
    Sandwich<P, B, P, C>: Step<H, MainNvfp4>,
{
    let mut h = norm.forward(device, SubBf16::default(), &mut (), x);
    for _ in 0..32 {
        let a = attn.forward(device, MainNvfp4::default(), &mut (), h);
        let a = convert::<DmAttn, DmAct, { Transfer::Switch }, _>(device, a);
        h = mlp.forward(device, MainNvfp4::default(), &mut (), a);
    }
    let h = convert::<DmAct, HbmIo, { Transfer::Tdma }, _>(device, h);
    let h = sync.forward(device, TdmaTransfer::default(), &mut (), h);
    head.forward(device, MainFp8::default(), &mut (), h)
}

/// Audio encoder/codec composing [`WindowedConv`] taps and periodic [`Snake`] activations.
pub fn audio_snake_codec<H, W: Bf16Step<H>, A, B>(
    device: &mut Device,
    x: H,
    (proj, sync, head): (&impl Bf16Step<H>, &impl TdmaStep<H>, &impl Bf16Step<H>),
    (stem, wconv): (&WindowedConv<7, 1, 1, W>, &WindowedConv<7, 2, 1, W>),
    act: &Snake<A, B>,
) -> H
where
    Snake<A, B>: SubStep<H>,
{
    let mut h = stem.forward(device, MainBf16::default(), &mut (), x);
    for _ in 0..8 {
        let w = wconv.forward(device, MainBf16::default(), &mut (), h);
        let w = convert::<ConvTileMap, SnakeTileMap, { Transfer::Switch }, _>(device, w);
        let a = act.forward(device, SubBf16::default(), &mut (), w);
        h = proj.forward(device, MainBf16::default(), &mut (), a);
    }
    let h = convert::<DmAct, HbmIo, { Transfer::Tdma }, _>(device, h);
    let h = sync.forward(device, TdmaTransfer::default(), &mut (), h);
    head.forward(device, MainBf16::default(), &mut (), h)
}

/// Hybrid decoder composing [`GatedDelta`] recurrence with GQA attention and FP8 MLP.
pub fn hybrid_gated_delta_decoder<H, G: Bf16Step<H>>(
    device: &mut Device,
    x: H,
    (norm, sync, head): (&impl SubStep<H>, &impl TdmaStep<H>, &impl Bf16Step<H>),
    gdn: &GatedDelta<4, 16, 128, 4, G, G, G>,
    (attn, mlp): (&impl Bf16Step<H>, &impl Fp8Step<H>),
) -> H {
    let mut h = norm.forward(device, SubBf16::default(), &mut (), x);
    for _ in 0..24 {
        let g = gdn.forward(device, MainBf16::default(), &mut (), h);
        let g = convert::<GdnTileMap, DmAttn, { Transfer::Switch }, _>(device, g);
        let a = attn.forward(device, MainBf16::default(), &mut (), g);
        h = mlp.forward(device, MainFp8::default(), &mut (), a);
    }
    let h = convert::<DmAct, HbmIo, { Transfer::Tdma }, _>(device, h);
    let h = sync.forward(device, TdmaTransfer::default(), &mut (), h);
    head.forward(device, MainBf16::default(), &mut (), h)
}

/// Hybrid decoder composing [`GatedDelta`], [`HyperMix`], and TP4 [`GroupedMoe`].
pub fn hybrid_hyper_moe_tp4<H, G: Bf16Step<H>, M, C>(
    device: &mut Device,
    x: H,
    (norm, sync, head): (&impl SubStep<H>, &impl PdmaStep<H>, &impl Fp8Step<H>),
    gdn: &GatedDelta<4, 16, 128, 4, G, G, G>,
    (mix, moe): (&HyperMix<4, 1, M, M, C>, &GroupedMoe<8, 2, M, C>),
) -> H
where
    HyperMix<4, 1, M, M, C>: SubStep<H>,
    GroupedMoe<8, 2, M, C>: Fp8Step<H>,
{
    let mut h = norm.forward(device, SubBf16::default(), &mut (), x);
    for _ in 0..24 {
        let g = gdn.forward(device, MainBf16::default(), &mut (), h);
        let g = convert::<GdnTileMap, HyperTileMap, { Transfer::Switch }, _>(device, g);
        let m = mix.forward(device, SubBf16::default(), &mut (), g);
        let m = convert::<HyperTileMap, MoeTp4, { Transfer::Pdma }, _>(device, m);
        let e = moe.forward(device, MainFp8::default(), &mut (), m);
        let e = convert::<MoeTp4, HbmTp4, { Transfer::Pdma }, _>(device, e);
        h = sync.forward(device, PdmaTransfer::default(), &mut (), e);
    }
    let h = convert::<HbmTp4, HbmIo, { Transfer::Pdma }, _>(device, h);
    head.forward(device, MainFp8::default(), &mut (), h)
}

/// Hybrid decoder composing [`GatedDelta`] and TP2 [`GroupedMoe`].
pub fn hybrid_grouped_moe_tp2<H, G: Bf16Step<H>, M, C>(
    device: &mut Device,
    x: H,
    (norm, sync, head): (&impl SubStep<H>, &impl PdmaStep<H>, &impl Fp8Step<H>),
    (gdn, moe): (&GatedDelta<4, 16, 128, 4, G, G, G>, &GroupedMoe<8, 2, M, C>),
) -> H
where
    GroupedMoe<8, 2, M, C>: Fp8Step<H>,
{
    let mut h = norm.forward(device, SubBf16::default(), &mut (), x);
    for _ in 0..24 {
        let g = gdn.forward(device, MainBf16::default(), &mut (), h);
        let g = convert::<GdnTileMap, MoeTp2, { Transfer::Pdma }, _>(device, g);
        let e = moe.forward(device, MainFp8::default(), &mut (), g);
        let e = convert::<MoeTp2, HbmTp2, { Transfer::Pdma }, _>(device, e);
        h = sync.forward(device, PdmaTransfer::default(), &mut (), e);
    }
    let h = convert::<HbmTp2, HbmIo, { Transfer::Pdma }, _>(device, h);
    head.forward(device, MainFp8::default(), &mut (), h)
}

/// Compressed-latent decoder composing MLA attention, [`HyperMix`], and TP4 [`GroupedMoe`].
pub fn compressed_latent_hyper_moe<H, M, C>(
    device: &mut Device,
    x: H,
    (norm, sync, head): (&impl SubStep<H>, &impl PdmaStep<H>, &impl Fp8Step<H>),
    mla: &impl Bf16Step<H>,
    (mix, moe): (&HyperMix<4, 1, M, M, C>, &GroupedMoe<16, 4, M, C>),
) -> H
where
    HyperMix<4, 1, M, M, C>: SubStep<H>,
    GroupedMoe<16, 4, M, C>: Fp8Step<H>,
{
    let mut h = norm.forward(device, SubBf16::default(), &mut (), x);
    for _ in 0..32 {
        let a = mla.forward(device, MainBf16::default(), &mut (), h);
        let a = convert::<DmAttn, HyperTileMap, { Transfer::Switch }, _>(device, a);
        let m = mix.forward(device, SubBf16::default(), &mut (), a);
        let m = convert::<HyperTileMap, MoeTp4, { Transfer::Pdma }, _>(device, m);
        let e = moe.forward(device, MainFp8::default(), &mut (), m);
        let e = convert::<MoeTp4, HbmTp4, { Transfer::Pdma }, _>(device, e);
        h = sync.forward(device, PdmaTransfer::default(), &mut (), e);
    }
    let h = convert::<HbmTp4, HbmIo, { Transfer::Pdma }, _>(device, h);
    head.forward(device, MainFp8::default(), &mut (), h)
}

/// Adaptive diffusion DiT block composing [`Sandwich`] modulated attention and gated FFN.
pub fn adaptive_diffusion_block<H, P, B, C>(
    device: &mut Device,
    x: H,
    (norm, sync, head): (&impl SubStep<H>, &impl TdmaStep<H>, &impl Bf16Step<H>),
    [attn, ffn]: [&Sandwich<P, B, P, C>; 2],
) -> H
where
    Sandwich<P, B, P, C>: Bf16Step<H> + Fp8Step<H>,
{
    let mut h = norm.forward(device, SubBf16::default(), &mut (), x);
    for _ in 0..16 {
        let a = attn.forward(device, MainBf16::default(), &mut (), h);
        let a = convert::<DmAttn, DmDiff, { Transfer::Switch }, _>(device, a);
        h = ffn.forward(device, MainFp8::default(), &mut (), a);
    }
    let h = convert::<DmDiff, HbmIo, { Transfer::Tdma }, _>(device, h);
    let h = sync.forward(device, TdmaTransfer::default(), &mut (), h);
    head.forward(device, MainBf16::default(), &mut (), h)
}

/// Sparse MoE decoder composing GQA attention and TP4 [`GroupedMoe`] experts.
pub fn sparse_moe_decoder<H, M, C>(
    device: &mut Device,
    x: H,
    (norm, sync, head): (&impl SubStep<H>, &impl PdmaStep<H>, &impl Fp8Step<H>),
    (attn, moe): (&impl Bf16Step<H>, &GroupedMoe<8, 2, M, C>),
) -> H
where
    GroupedMoe<8, 2, M, C>: Fp8Step<H>,
{
    let mut h = norm.forward(device, SubBf16::default(), &mut (), x);
    for _ in 0..32 {
        let a = attn.forward(device, MainBf16::default(), &mut (), h);
        let a = convert::<DmAttn, MoeTp4, { Transfer::Pdma }, _>(device, a);
        let e = moe.forward(device, MainFp8::default(), &mut (), a);
        let e = convert::<MoeTp4, HbmTp4, { Transfer::Pdma }, _>(device, e);
        h = sync.forward(device, PdmaTransfer::default(), &mut (), e);
    }
    let h = convert::<HbmTp4, HbmIo, { Transfer::Pdma }, _>(device, h);
    head.forward(device, MainFp8::default(), &mut (), h)
}
