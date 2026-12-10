//! Plain-Rust 43-layer execution order for DeepSeek-V4 over [`Mapping`] and [`Method`].

use furiosa_opt_core::{
    Context, Mapping, Method, Quant, Transfer, fits_sram, is_legal_convert, is_legal_mapping,
};
use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::models::decoder::attention::deepseek_v4::{
    COMPRESSION, Chips, HASH_LAYERS, HeadDim, Heads, Hidden, IndexDim, IndexHeads, Latent, Prompt,
    Window,
};
use crate::modules::residual::hyper::HyperMap;
use crate::ops::attention::compressed::{CodecMap, PoolMap};
use crate::ops::attention::sparse::{IndexMap, SparseAttendMap};
use crate::ops::collective::CollectiveMap;
use crate::ops::index::convert::Convert;
use crate::ops::linear::grouped_moe::MoeGroupMap;

pub type HbmIo = HbmTensor<bf16, Chips, m![Prompt, Hidden]>;
pub type HyperTile = HyperMap<Prompt, Hidden, Chips>;
pub type PoolTile = PoolMap<Window, HeadDim, Chips>;
pub type CodecTile = CodecMap<Window, HeadDim, Chips>;
pub type IndexTile = IndexMap<Prompt, IndexHeads, IndexDim, Chips>;
pub type AttendTile = SparseAttendMap<Prompt, Heads, Latent, Chips>;
pub type MoeTile = MoeGroupMap<Prompt, Hidden, Chips>;
pub type SyncTile = CollectiveMap<Chips, Prompt, Hidden>;

pub type MainBf16 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
pub type MainFp8 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>;
pub type MainNvfp4 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Nvfp4 }>;
pub type SubBf16 = Method<{ Context::Sub }, { Transfer::Noop }, { Quant::Bf16 }>;
pub type Pdma = Method<{ Context::Pdma }, { Transfer::Pdma }>;

pub trait Step<H, E> = for<'s> Module<H, E, &'s mut (), Output = H>;
pub trait Sub<H> = Step<H, SubBf16>;
pub trait Main<H> = Step<H, MainBf16>;
pub trait Fp8<H> = Step<H, MainFp8>;
pub trait Nv4<H> = Step<H, MainNvfp4>;
pub trait Sync<H> = Step<H, Pdma>;

const _: () = {
    assert!(is_legal_mapping::<HbmIo>() && is_legal_mapping::<SyncTile>());
    assert!(fits_sram::<bf16, HyperTile>() && fits_sram::<f32, PoolTile>());
    assert!(fits_sram::<bf16, CodecTile>() && fits_sram::<bf16, IndexTile>());
    assert!(fits_sram::<bf16, AttendTile>() && fits_sram::<bf16, MoeTile>());
    assert!(
        is_legal_convert::<HbmIo, HyperTile>(Transfer::Tdma)
            && is_legal_convert::<HyperTile, PoolTile>(Transfer::Switch)
            && is_legal_convert::<PoolTile, CodecTile>(Transfer::Switch)
            && is_legal_convert::<CodecTile, IndexTile>(Transfer::Switch)
            && is_legal_convert::<IndexTile, AttendTile>(Transfer::Switch)
            && is_legal_convert::<AttendTile, HyperTile>(Transfer::Switch)
            && is_legal_convert::<HyperTile, MoeTile>(Transfer::Switch)
            && is_legal_convert::<MoeTile, SyncTile>(Transfer::Pdma)
            && is_legal_convert::<SyncTile, HyperTile>(Transfer::Pdma)
            && is_legal_convert::<HyperTile, HbmIo>(Transfer::Tdma)
    );
};

#[inline(always)]
fn mv<A: Mapping, B: Mapping, const T: Transfer, H>(d: &mut Device, x: H) -> H {
    Convert::<A, B, T>::new().forward(d, (), &mut (), x)
}

/// Plain-Rust 43-layer vertical-slice execution order over [`Mapping`] and [`Method`].
pub fn step_order<H>(
    d: &mut Device,
    x: H,
    (expand, collapse, norm): (&impl Sub<H>, &impl Sub<H>, &impl Sub<H>),
    (hyper, head, sync): (&impl Sub<H>, &impl Fp8<H>, &impl Sync<H>),
    (pool_c4, pool_c128, codec): (&impl Main<H>, &impl Main<H>, &impl Fp8<H>),
    (index, attend): (&impl Main<H>, &impl Main<H>),
    (hash_moe, score_moe): (&impl Nv4<H>, &impl Nv4<H>),
) -> H {
    let (sub, main, fp8, nv4, pdma): (SubBf16, MainBf16, MainFp8, MainNvfp4, Pdma) =
        Default::default();
    let h = mv::<HbmIo, HyperTile, { Transfer::Tdma }, _>(d, x);
    let mut h = expand.forward(d, sub, &mut (), h);
    for (layer, &ratio) in COMPRESSION.iter().enumerate() {
        let q = if ratio == 0 {
            h
        } else {
            let p = mv::<HyperTile, PoolTile, { Transfer::Switch }, _>(d, h);
            let p = if ratio == 4 {
                pool_c4.forward(d, main, &mut (), p)
            } else {
                pool_c128.forward(d, main, &mut (), p)
            };
            let c = mv::<PoolTile, CodecTile, { Transfer::Switch }, _>(d, p);
            let c = codec.forward(d, fp8, &mut (), c);
            if ratio == 128 {
                let i = mv::<CodecTile, IndexTile, { Transfer::Switch }, _>(d, c);
                let i = index.forward(d, main, &mut (), i);
                mv::<IndexTile, AttendTile, { Transfer::Switch }, _>(d, i)
            } else {
                c
            }
        };
        let a = attend.forward(d, main, &mut (), q);
        let a = mv::<AttendTile, HyperTile, { Transfer::Switch }, _>(d, a);
        let a = hyper.forward(d, sub, &mut (), a);
        let e = mv::<HyperTile, MoeTile, { Transfer::Switch }, _>(d, a);
        let e = if layer < HASH_LAYERS {
            hash_moe.forward(d, nv4, &mut (), e)
        } else {
            score_moe.forward(d, nv4, &mut (), e)
        };
        let e = mv::<MoeTile, SyncTile, { Transfer::Pdma }, _>(d, e);
        let e = sync.forward(d, pdma, &mut (), e);
        let e = mv::<SyncTile, HyperTile, { Transfer::Pdma }, _>(d, e);
        h = hyper.forward(d, sub, &mut (), e);
    }
    let h = collapse.forward(d, sub, &mut (), h);
    let h = mv::<HyperTile, HbmIo, { Transfer::Tdma }, _>(d, h);
    let h = norm.forward(d, sub, &mut (), h);
    head.forward(d, fp8, &mut (), h)
}
