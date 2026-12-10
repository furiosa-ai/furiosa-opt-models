//! Type-level five-level [`Mapping`] and zero-sized [`Method`] aliases shared by generated
//! plain-Rust schedules.

use super::super::algebra::{
    Context, Mapping, Method, Quant, Transfer, fits_sram, is_legal_convert, is_legal_mapping,
};
use crate::Module;
use crate::modules::residual::hyper::HyperMap;
use crate::ops::collective::CollectiveMap;
use crate::ops::convolution::windowed::ConvWindowMap;
use crate::ops::index::convert::Convert;
use crate::ops::linear::grouped_moe::MoeGroupMap;
use crate::ops::normalization::SpreadMap;
use crate::ops::pointwise::snake::SnakeMap;
use crate::ops::recurrent::gated_delta::GdnMap;
use furiosa_opt_std::prelude::*;

axes![
    Rows = 64,
    SeqRows = 256,
    DiffRows = 128,
    Hidden = 1024,
    Heads = 16,
    HeadDim = 128
];

pub type HbmIo = HbmTensor<bf16, m![1], m![Rows, Hidden]>;
pub type HbmTp2 = CollectiveMap<m![2], Rows, Hidden>;
pub type HbmTp4 = CollectiveMap<m![4], Rows, Hidden>;
pub type DmAct = DmTensor<bf16, m![1], m![2], m![256], m![Rows, Hidden / 256]>;
pub type DmAttn = DmTensor<bf16, m![1], m![2], m![128], m![Rows, Hidden / 128]>;
pub type DmDiff = DmTensor<bf16, m![1], m![2], m![256], m![DiffRows, Hidden / 256]>;
pub type DmMoe = MoeGroupMap<Rows, Hidden, m![4]>;
pub type MoeTp2 = MoeGroupMap<SeqRows, Hidden, m![2]>;
pub type MoeTp4 = MoeGroupMap<SeqRows, Hidden, m![4]>;
pub type SandwichMap = SpreadMap<Hidden, SeqRows, m![1]>;
pub type SnakeTileMap = SnakeMap<Rows, Hidden, m![1]>;
pub type ConvTileMap = ConvWindowMap<SeqRows, Hidden, m![1], 64>;
pub type GdnTileMap = GdnMap<SeqRows, Heads, HeadDim, m![1], 32>;
pub type HyperTileMap = HyperMap<SeqRows, Hidden, m![1]>;

pub type Main = Method<{ Context::Main }>;
pub type MainBf16 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
pub type MainFp8 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>;
pub type MainNvfp4 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Nvfp4 }>;
pub type SubBf16 = Method<{ Context::Sub }, { Transfer::Noop }, { Quant::Bf16 }>;
pub type TdmaTransfer = Method<{ Context::Tdma }, { Transfer::Tdma }>;
pub type PdmaTransfer = Method<{ Context::Pdma }, { Transfer::Pdma }>;
pub type SwitchTransfer = Method<{ Context::Sub }, { Transfer::Switch }>;

const _: () = {
    assert!(is_legal_mapping::<HbmIo>());
    assert!(is_legal_mapping::<HbmTp2>());
    assert!(is_legal_mapping::<HbmTp4>());
    assert!(fits_sram::<bf16, DmAct>());
    assert!(fits_sram::<bf16, DmAttn>());
    assert!(fits_sram::<bf16, DmDiff>());
    assert!(fits_sram::<bf16, DmMoe>());
    assert!(fits_sram::<bf16, MoeTp2>());
    assert!(fits_sram::<bf16, MoeTp4>());
    assert!(is_legal_mapping::<SandwichMap>());
    assert!(fits_sram::<bf16, SnakeTileMap>());
    assert!(fits_sram::<bf16, ConvTileMap>());
    assert!(fits_sram::<bf16, GdnTileMap>());
    assert!(fits_sram::<bf16, HyperTileMap>());

    assert!(is_legal_convert::<DmAct, DmAttn>(Transfer::Switch));
    assert!(is_legal_convert::<DmAttn, DmAct>(Transfer::Switch));
    assert!(is_legal_convert::<DmAct, DmMoe>(Transfer::Pdma));
    assert!(is_legal_convert::<DmAct, HbmIo>(Transfer::Tdma));
    assert!(is_legal_convert::<ConvTileMap, SnakeTileMap>(
        Transfer::Switch
    ));
    assert!(is_legal_convert::<GdnTileMap, DmAttn>(Transfer::Switch));
    assert!(is_legal_convert::<GdnTileMap, HyperTileMap>(
        Transfer::Switch
    ));
    assert!(is_legal_convert::<GdnTileMap, MoeTp2>(Transfer::Pdma));
    assert!(is_legal_convert::<HyperTileMap, MoeTp4>(Transfer::Pdma));
    assert!(is_legal_convert::<DmAttn, MoeTp4>(Transfer::Pdma));
    assert!(is_legal_convert::<MoeTp2, HbmTp2>(Transfer::Pdma));
    assert!(is_legal_convert::<MoeTp4, HbmTp4>(Transfer::Pdma));
    assert!(is_legal_convert::<HbmTp2, HbmIo>(Transfer::Pdma));
    assert!(is_legal_convert::<HbmTp4, HbmIo>(Transfer::Pdma));
};

/// Single-operand [`Module`] leaf callable under any [`Method`] `Env`.
pub trait Step<H, E> = for<'s> Module<H, E, &'s mut (), Output = H>;

/// Applies a compile-time-checked boundary [`Convert`] over plain Rust execution.
#[inline(always)]
pub(super) fn convert<From: Mapping, To: Mapping, const TRANSFER: Transfer, H>(
    device: &mut Device,
    input: H,
) -> H {
    Convert::<From, To, TRANSFER>::new().forward(device, (), &mut (), input)
}
