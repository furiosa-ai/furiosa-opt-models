//! Plain-Rust generated schedules over five-level [`super::Mapping`], zero-sized [`super::Method`],
//! and real [`crate::Module`] leaves.

pub use catalog::CATALOG_FAMILIES;
pub use dispatch::eval_catalog_family;
pub use mappings::{
    ConvTileMap, DmAct, DmAttn, DmDiff, DmMoe, GdnTileMap, HbmIo, HbmTp2, HbmTp4, HyperTileMap,
    Main, MainBf16, MainFp8, MainNvfp4, MoeTp2, MoeTp4, PdmaTransfer, SandwichMap, SnakeTileMap,
    Step, SubBf16, SwitchTransfer, TdmaTransfer,
};

#[allow(clippy::let_and_return)]
pub mod bamba_block;
#[allow(clippy::let_and_return)]
pub mod bert_block;
pub mod catalog;
mod dispatch;
#[allow(clippy::let_and_return)]
pub mod dit_block;
#[allow(clippy::let_and_return)]
pub mod encoder_block;
#[allow(clippy::let_and_return)]
pub mod flux_block;
#[allow(clippy::let_and_return)]
pub mod gemma4_block;
#[allow(clippy::let_and_return)]
pub mod llama_block;
#[allow(clippy::let_and_return)]
pub mod mamba_block;
mod mappings;
#[allow(clippy::let_and_return)]
pub mod minimax_h3_block;
#[allow(clippy::let_and_return)]
pub mod mistral_block;
#[allow(clippy::let_and_return)]
pub mod moe_decoder_block;
#[allow(clippy::let_and_return)]
pub mod pixtral_12b_fp8_layer;
#[allow(clippy::let_and_return)]
pub mod pixtral_12b_fp8_step40l;
#[allow(clippy::let_and_return)]
pub mod qwen3_block;
#[allow(clippy::let_and_return)]
pub mod qwen3_fp8_layer;
#[allow(clippy::let_and_return)]
pub mod qwen3_fp8_step36l;
#[allow(clippy::let_and_return)]
pub mod t5_block;
#[allow(clippy::let_and_return)]
pub mod whisper_block;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::modules::residual::hyper::{HyperMap, HyperMix};
    use crate::ops::attention::flash::{
        self, FlashSinglePassMap, Head as FlashHead, LoadScore, Span as FlashSpan,
    };
    use crate::ops::attention::full::heads::{self, HeadNormMap, tiles as head_tiles};
    use crate::ops::attention::full::{HeadNorm, PackKeys, PackKeysMap};
    use crate::ops::attention::gqa::GqaMap;
    use crate::ops::attention::latent::{self, MlaLatentMap};
    use crate::ops::collective::{AllGather, AllReduce, CollectiveMap, Exchange, InTiles, Pieces};
    use crate::ops::convolution::windowed::{ConvWindowMap, PadMode, WindowedConv};
    use crate::ops::index::convert::Convert;
    use crate::ops::index::table::Logical;
    use crate::ops::linear::grouped_moe::{GroupedMoe, MoeGroupMap};
    use crate::ops::linear::{ContractionMap, Linear, projection::ProjectionMap, rows::RowTileMap};
    use crate::ops::normalization::{NormTileMap, RmsNorm, SpreadMap, sandwich::Sandwich};
    use crate::ops::pointwise::{SwiGlu, gated, snake::SnakeMap};
    use crate::ops::recurrent::gated_delta::{GatedDelta, GdnMap};
    use crate::ops::reduction::ReductionMap;
    use crate::ops::rotary::{Rotary, RotaryTileMap, Rotation};
    use crate::ops::swiglu::{GateUp, SwiGluMap};
    use crate::schedule::algebra::{
        Context, Method, Quant, Transfer, fits_sram, is_hbm, is_legal_convert, is_legal_mapping,
    };
    use crate::tensor::form::grouped::Grouped;
    use crate::tensor::live::{BlockPrefix, Live};
    use crate::tensor::parallel::{Chip, Parallel, Part, Shard};
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;

    axes![
        Rows = 256,
        Seq = 1024,
        Hidden = 2048,
        OutWidth = 6144,
        Head = 128,
        KvHeads = 8,
        ValHeads = 16,
        Windows = 4,
        Spans = 20,
        Latent = 512,
        RotaryDim = 64,
        Blocks = 64,
        Vocab = 4096,
        BlockSize = 256
    ];

    type Tp4 = m![{ Symbol<Shard<4>> }];
    type HbmHidden = HbmTensor<bf16, Chip, m![Rows, Hidden]>;
    type HbmOut = HbmTensor<bf16, Chip, m![Rows, OutWidth]>;
    type HbmGateUp = HbmTensor<bf16, Chip, m![Rows, { Symbol<GateUp<Hidden>> }]>;
    type Tp4Rows = HbmTensor<bf16, Tp4, m![Rows, Hidden]>;
    type Tp4Split =
        HbmTensor<bf16, Tp4, m![{ Symbol<Pieces<Seq, 4>> }, { Symbol<Part<Hidden, 4>> }]>;
    type Tp4Seq = HbmTensor<bf16, Tp4, m![Seq, Hidden]>;
    type Tp4Shard = HbmTensor<bf16, Tp4, m![{ Symbol<Part<OutWidth, 4>> }]>;
    type Tp4Full = HbmTensor<bf16, Tp4, m![OutWidth]>;
    type GroupedLinear = Linear<Hidden, OutWidth, m![1], Grouped<Hidden, OutWidth, m![1]>>;
    type FlashKey =
        DmTensor<bf16, Chip, flash::Cluster, flash::Slices, m![FlashSpan % 64, FlashHead]>;
    type HeadPart = heads::Part<Seq, Hidden, Head, Chip>;
    type RotaryTile = head_tiles::Tile<bf16, Hidden, Head, Chip, head_tiles::Rows<Hidden, Head>>;
    type FlashTokens = flash::Tokens<Spans, flash::HeadPairs<Hidden>, Chip>;

    /// DeepSeek MLA + HyperMix + GroupedMoe leaves compose under the minimal Mapping + Method core.
    #[test]
    fn deepseek_mla_hyper_moe_leaves_typecheck_under_minimal_core() {
        type MlaMap = MlaLatentMap<Latent, RotaryDim, Blocks, Chip>;
        type MoeMap = MoeGroupMap<Rows, Hidden, m![4]>;
        type HMap = HyperMap<Seq, Hidden, m![1]>;
        type Tp4Hbm = CollectiveMap<Tp4, Rows, Hidden>;

        assert!(is_legal_mapping::<MlaMap>() && is_hbm::<MlaMap>());
        assert!(fits_sram::<bf16, MoeMap>());
        assert!(fits_sram::<bf16, HMap>());
        assert!(is_legal_convert::<HMap, MoeMap>(Transfer::Pdma));
        assert!(is_legal_convert::<MoeMap, Tp4Hbm>(Transfer::Pdma));

        fn check_mla(
            device: &mut Device,
            prepare: &latent::Prepare,
            live: Live<(), Rows>,
            logical: &Logical<Rows>,
            blocks: &HbmTensor<i32, Chip, m![Blocks]>,
        ) -> (latent::Slot, latent::Slot, latent::History<Blocks>) {
            prepare.forward(
                device,
                MainBf16::default(),
                &mut (),
                (live, (logical, blocks)),
            )
        }

        fn check_reduce(
            device: &mut Device,
            reduce: &AllReduce<Parallel<4>>,
            x: Tp4Rows,
        ) -> Tp4Rows {
            reduce.forward(device, PdmaTransfer::default(), &mut (), x)
        }

        let _ = (check_mla, check_reduce);
    }

    /// Qwen GQA + GatedDelta + Norm + SwiGLU leaves compose under the minimal Mapping + Method core.
    #[test]
    fn qwen_gqa_gdn_norm_swiglu_leaves_typecheck_under_minimal_core() {
        assert!(is_legal_mapping::<
            GqaMap<Rows, KvHeads, Head, Windows, m![1], 32>,
        >());
        assert!(fits_sram::<bf16, GdnMap<Seq, ValHeads, Head, m![1], 32>>());
        assert!(is_legal_mapping::<NormTileMap<Seq, Hidden, 2>>());
        assert!(fits_sram::<bf16, SpreadMap<Hidden, Rows>>());
        assert!(is_legal_mapping::<SwiGluMap<Rows, Hidden>>());
        assert!(is_legal_mapping::<ReductionMap<Vocab>>());
        assert!(fits_sram::<bf16, SnakeMap<Rows, Hidden>>());
        assert!(fits_sram::<bf16, ConvWindowMap<Seq, Hidden>>());
        assert!(is_legal_mapping::<ContractionMap<Hidden, OutWidth>>());
        assert!(is_legal_mapping::<ProjectionMap<Hidden, OutWidth>>());

        fn check_rms(device: &mut Device, norm: &RmsNorm<Hidden>, x: &HbmHidden) -> HbmHidden {
            norm.forward(device, SubBf16::default(), &mut (), x)
        }

        fn check_swiglu(device: &mut Device, op: &SwiGlu, x: &HbmGateUp) -> HbmHidden {
            op.forward(device, MainBf16::default(), &mut (), x)
        }

        fn check_gated_add(
            device: &mut Device,
            add: &gated::Add,
            x: &HbmHidden,
            branch: &HbmHidden,
            gate: &HbmTensor<f32, m![1], m![1]>,
        ) -> HbmHidden {
            add.forward(device, MainBf16::default(), &mut (), (x, branch, gate))
        }

        let _ = (check_rms, check_swiglu, check_gated_add);
    }

    /// MiniMax RowTileMap + FlashSinglePassMap + DM HeadNorm/Rotary/PackKeys + Tiled Exchange compose cleanly.
    #[test]
    fn minimax_row_tile_flash_dm_fusion_and_tiled_exchange_typecheck() {
        type RowMap = RowTileMap<Hidden, OutWidth, Rows, m![1]>;
        type FlashMap = FlashSinglePassMap<Chip, Spans, 64>;
        type HnMap = HeadNormMap<Seq, Hidden, Head, Chip>;
        type RotMap = RotaryTileMap<Seq, Hidden, Head, Chip>;
        type PackMap = PackKeysMap<Spans, Hidden, Chip>;

        assert!(fits_sram::<bf16, RowMap>());
        assert!(is_legal_mapping::<FlashMap>());
        assert!(is_legal_mapping::<HnMap>());
        assert!(is_legal_mapping::<RotMap>());
        assert!(is_legal_mapping::<PackMap>() && is_hbm::<PackMap>());
        assert!(
            is_legal_convert::<HnMap, RotMap>(Transfer::Noop)
                || is_legal_convert::<HnMap, RotMap>(Transfer::Switch)
        );
        assert!(is_legal_convert::<RotMap, PackMap>(Transfer::Tdma));

        fn check_linear_pipeline(
            device: &mut Device,
            linear: &GroupedLinear,
            input: &BlockPrefix<&HbmHidden, Rows, BlockSize>,
            output: &mut HbmOut,
        ) {
            let passes = GroupedLinear::passes::<Rows>();
            let mut slab = linear.load_slab::<Rows>(device, 0);
            for pass in 0..passes {
                linear.contract_pass(device, &slab, pass, input, output);
                if pass + 1 < passes {
                    slab = linear.load_slab::<Rows>(device, pass + 1);
                }
            }
        }

        fn check_load_score_ctx(device: &mut Device, key: FlashKey) {
            let _ = LoadScore.forward(device, Method::<{ Context::Sub }>, &mut (), key);
        }

        type DmNormOps<'a> = (
            &'a HeadNorm<Head, Chip>,
            &'a Rotary<Head, Head, bf16, Chip>,
            &'a PackKeys<Spans>,
        );
        type DmRotArgs<'a> = (
            &'a RotaryTile,
            &'a Rotation<Head, Chip, Seq>,
            &'a mut RotaryTile,
        );
        fn check_dm_fusion(
            device: &mut Device,
            (norm, rotary, pack): DmNormOps<'_>,
            (tile_in, tile_norm): (&HeadPart, &mut HeadPart),
            (tile_rot_in, rotation, tile_rot_out): DmRotArgs<'_>,
            tokens: &mut FlashTokens,
        ) {
            let params = norm.stage_tile_params::<Seq, Hidden>(device);
            norm.normalize_tile::<Seq, Hidden>(device, tile_in, &params, tile_norm);
            rotary.forward(
                device,
                MainBf16::default(),
                &mut (),
                (tile_rot_in, rotation, 0, tile_rot_out),
            );
            let _ = (pack, tokens);
        }

        fn check_tiled_exchange(
            device: &mut Device,
            exchange: &Exchange<Parallel<4>, InTiles<256, 4, 256>>,
            src: &Tp4Split,
            dst: &mut Tp4Seq,
        ) {
            for tile in 0..4 {
                exchange.write_tile(device, src, dst, tile);
            }
        }

        fn check_gather(
            device: &mut Device,
            gather: &AllGather<Parallel<4>>,
            x: Tp4Shard,
        ) -> Tp4Full {
            gather.forward(device, PdmaTransfer::default(), &mut (), x)
        }

        let _ = (
            check_linear_pipeline,
            check_load_score_ctx,
            check_dm_fusion,
            check_tiled_exchange,
            check_gather,
        );
    }

    /// All ten plain-Rust catalog families execute deterministically with finite outputs.
    #[test]
    fn all_ten_catalog_families_execute_via_plain_rust() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        assert_eq!(CATALOG_FAMILIES.len(), 10);
        for &family in CATALOG_FAMILIES {
            let a = eval_catalog_family(device, family, 1.0).expect("known catalog family");
            let b = eval_catalog_family(device, family, 1.0).expect("deterministic output");
            assert!(a.is_finite(), "{family} produced non-finite output {a}");
            assert_eq!(a, b);
        }
        assert!(eval_catalog_family(device, "unknown_family", 1.0).is_none());

        let _conv = Convert::<DmAct, HbmIo, { Transfer::Tdma }>::new();
        let _method = Method::<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
        let _ = (
            || Sandwich::new((), (), (), ()),
            || HyperMix::<4, 1, _, _, _>::new((), (), ()),
            || GroupedMoe::<8, 2, _, _>::new((), (), ()),
            || GatedDelta::<4, 16, 128, 4, _, _, _>::new((), (), ()),
            || WindowedConv::<7, 1, 1, _>::new((), PadMode::Causal),
        );
    }

    /// All verbatim generated block schedules across decoder, encoder, encoder-decoder, diffusion,
    /// MoE, and recurrent/hybrid families satisfy mapping legality and typecheck over real leaves.
    #[test]
    fn all_generated_family_blocks_typecheck_and_satisfy_mappings() {
        assert!(is_legal_mapping::<encoder_block::DmSpreadMap>());
        assert!(is_legal_mapping::<t5_block::HbmS1C1K1P1I262144>());
        assert!(is_legal_mapping::<whisper_block::DmSpreadMap>());
        assert!(is_legal_mapping::<dit_block::HbmS1C1K1P1I262144>());
        assert!(is_legal_mapping::<flux_block::DmSpreadMap>());
        assert!(is_legal_mapping::<moe_decoder_block::DmSpreadMap>());
        assert!(is_legal_mapping::<mamba_block::DmSpreadMap>());
        assert!(is_legal_mapping::<bamba_block::DmSpreadMap>());

        let _steps = (
            bert_block::bert_block_step as fn(_, _, _, _) -> _,
            encoder_block::encoder_block_step as fn(_, _, _, _) -> _,
            t5_block::t5_block_step as fn(_, _, _, _) -> _,
            whisper_block::whisper_block_step as fn(_, _, _, _) -> _,
            dit_block::dit_block_step as fn(_, _, _, _) -> _,
            flux_block::flux_block_step as fn(_, _, _, _, _) -> _,
            moe_decoder_block::moe_decoder_block_step as fn(_, _, _, _) -> _,
            mamba_block::mamba_block_step as fn(_, _, _, _) -> _,
            bamba_block::bamba_block_step as fn(_, _, _, _) -> _,
            qwen3_block::qwen3_block_step as fn(_, _, _, _) -> _,
            llama_block::llama_block_step as fn(_, _, _, _) -> _,
            mistral_block::mistral_block_step as fn(_, _, _, _) -> _,
            gemma4_block::gemma4_block_step as fn(_, _, _, _) -> _,
        );
    }
}
