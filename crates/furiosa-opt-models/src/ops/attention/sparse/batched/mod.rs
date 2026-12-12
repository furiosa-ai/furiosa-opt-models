//! Batched sparse/compressed multi-head latent attention, rotary/KV codecs, online pool
//! compression, and `64-B Key4` Top-K index selection leaves (`128`-row runtime waves).

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

use crate::ops::pointwise::cast::Finite;
use crate::tensor::parallel::Chip;

mod attend;
mod attend_out;
mod attend_step;
mod compress;
mod indexer;
mod rotary;
mod rotary_kv;
mod score;
mod select;

pub use attend::SparseAttend;
pub use compress::PoolCompress;
pub use indexer::IndexPrep;
pub use rotary::RotaryQuant;
pub use score::BatchedIndexSelect;

pub(super) const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
pub(super) const UNMATCHED: TagGuard = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
pub(super) const NEGATIVE: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
pub(super) const ZERO_TAG: TagGuard = TagGuard::matches([Ignore, One, Ignore, Ignore]);

pub(super) const INV_FP8_MAX: f32 = 1.0 / f8e4m3::LARGEST;
pub(super) const SCALE_FLOOR: f32 = f32::from_bits((127 - 22) << 23);
pub(super) const MAG_MASK: f32 = f32::from_bits(0x7fff_ffff);
pub(super) const ATTN_P_SCALE: f32 = 256.0;
pub(super) const INV_ATTN_P_SCALE: f32 = 1.0 / 256.0;

axes![
    Rw = 128,
    Kblk = 128,
    IdxGrp = 4,
    Key4Grp = 4,
    Key4Page = 32,
    Key4Block = 128,
    Key4Super256 = 256,
    Key4Pages8 = 8,
    KvPage32 = 32,
    GrpPad = 24,
    TopBlocks4 = 4,
    Pair2 = 2,
    OutPair = 2,
    Half2 = 2,
    Half64 = 64,
    R32 = 32,
    PoolTile = 64,
    PoolTok4 = 4,
    PoolHalf2 = 2,
    IdxD128 = 128,
    IdxOut128 = 128,
    IdxH64 = 64
];

pub(super) type Cl = m![Rw / 64];
pub(super) type AttnSl<Hd> = m![Rw % 64, Hd / 128];
pub(super) type AttnRedSl = m![Rw % 64, 1 # 4];
pub(super) type KvLandSl<Hd> = m![Rw % 64, Hd / 256, Kblk / 64];
pub(super) type ScoreRedSl = m![Rw % 64, Kblk / 32];
pub(super) type IdxSl = m![Rw % 64, IdxGrp];
pub(super) type SelSl = m![Rw % 64, 1 # 4];

/// Paged FP8 compressed KV cache (`[Pages, HeadDim]`).
pub type PagedLatentFp8<Pages, HeadDim, Chips = Chip> =
    HbmTensor<f8e4m3, Chips, m![Pages, HeadDim]>;

/// Paged `16-KiB` contiguous `32`-token FP8 KV cache (`[Pages / 32, KvPage32(32), HeadDim]`).
pub type PagedLatentBlocks<Pages, HeadDim, Chips = Chip> =
    HbmTensor<f8e4m3, Chips, m![Pages / 32, KvPage32, HeadDim]>;

/// Per-wave block gather byte offsets `[MaxRows / 128, MaxBlocks, Rw(128), Kblk(128)]`.
pub type BlockOffsets<MaxRows, MaxBlocks, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, MaxBlocks, Rw, Kblk]>;

/// Per-wave `32`-token page gather byte offsets `[MaxRows / 128, MaxBlocks, Rw(128), Kblk / 32]`.
pub type PageBlockOffsets<MaxRows, MaxBlocks, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, MaxBlocks, Rw, Kblk / 32]>;

/// Per-wave, per-block additive mask bias (`0.0` valid, `-1e9` masked) `[Wave, MaxBlocks, Rw, Kblk]`.
pub type MaskBiasBlocks<MaxRows, MaxBlocks, Chips = Chip> =
    HbmTensor<f32, Chips, m![MaxRows / 128, MaxBlocks, Rw, Kblk]>;

/// Contiguous slice-blocked FP8 queries `[MaxRows, HeadDim / 128, Heads, HeadDim % 128]`.
pub type QueryFp8<MaxRows, Heads, HeadDim, Chips = Chip> =
    HbmTensor<f8e4m3, Chips, m![MaxRows, HeadDim / 128, Heads, HeadDim % 128]>;

/// Contiguous slice-blocked FP8 attention output `[MaxRows, HeadDim / 128, Heads, HeadDim % 128]`.
pub type AttnOutFp8<MaxRows, Heads, HeadDim, Chips = Chip> =
    HbmTensor<f8e4m3, Chips, m![MaxRows, HeadDim / 128, Heads, HeadDim % 128]>;

/// Paged `256-B` coalesced `4 x 64-B Key4` index cache.
pub type PagedKey4<Pages, IndexDim, Chips = Chip> =
    HbmTensor<i8, Chips, m![Pages / 4, Key4Grp, IndexDim / 2]>;

/// Paged `2,048-B` contiguous `32 x 64-B Key4` index cache.
pub type PagedKey4Blocks<Pages, IndexDim, Chips = Chip> =
    HbmTensor<i8, Chips, m![Pages / 32, Key4Page, IndexDim / 2]>;

pub type PagedKey4SuperBlocks<Pages, IndexDim, Chips = Chip> =
    HbmTensor<i8, Chips, m![Pages / 128, Key4Block, IndexDim / 2]>;

pub type PagedKey4Blocks256<Pages, IndexDim, Chips = Chip> =
    HbmTensor<i8, Chips, m![Pages / 256, Key4Super256, IndexDim / 2]>;

/// Per-row index queries `[MaxRows, IndexHeads(64), IndexDim(128)]` in FP8.
pub type IndexQueryFp8<MaxRows, IndexHeads, IndexDim, Chips = Chip> =
    HbmTensor<f8e4m3, Chips, m![MaxRows, IndexHeads, IndexDim]>;

pub type IndexCandOffsets<MaxRows, CandIters, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, CandIters, Rw, IdxGrp, Kblk / 4]>;

pub type IndexPageOffsets<MaxRows, CandIters, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, CandIters, Rw, IdxGrp, Kblk / 32]>;

pub type IndexBlockOffsets<MaxRows, CandIters, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, CandIters, Rw, IdxGrp]>;

pub type IndexSuper256Offsets<MaxRows, FullIters, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, FullIters, Rw, IdxGrp]>;

pub type IndexTail32Offsets<MaxRows, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, Rw, IdxGrp]>;

pub type IndexCandKvPages<MaxRows, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, Rw, IdxGrp, GrpPad]>;

pub type IndexScoresBf16<MaxRows, CandIters, Chips = Chip> =
    HbmTensor<bf16, Chips, m![MaxRows / 128, CandIters, Rw, IdxGrp, Kblk]>;

pub type IndexScores256Bf16<MaxRows, FullIters, Chips = Chip> =
    HbmTensor<bf16, Chips, m![MaxRows / 128, FullIters, Rw, IdxGrp, Key4Super256]>;

pub type IndexScores32Bf16<MaxRows, Chips = Chip> =
    HbmTensor<bf16, Chips, m![MaxRows / 128, Rw, IdxGrp, Key4Page]>;
