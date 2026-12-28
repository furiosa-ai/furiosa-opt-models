//! Pure-CPU unit tests verifying Qwen3-ASR fast decoder geometry, tiling, and launch contracts.

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::models::decoder::attention::Head;
use crate::tensor::parallel::Chip;

use super::decode::DecodeInput;
use super::mixed::MixedInput;
use super::prefill::PrefillInput;
use super::*;

#[test]
fn geometry_and_kv_constants_are_consistent() {
    assert_eq!(AsrHidden::SIZE, 2048);
    assert_eq!(TalkInter::SIZE, 6144);
    assert_eq!(TalkInter::SIZE, MlpThirds::SIZE * TalkMlpThird::SIZE);
    assert_eq!(TalkQkv::SIZE, TalkQueries::SIZE + 2 * TalkKvWidth::SIZE);
    assert_eq!(
        TalkQueries::SIZE,
        TalkKvHeads::SIZE * TalkGroups::SIZE * Head::SIZE
    );
    assert_eq!(TalkKvWidth::SIZE, TalkKvHeads::SIZE * Head::SIZE);
    assert_eq!(Head::SIZE, TwoHalves::SIZE * HalfHead::SIZE);
    assert_eq!(AsrLayers::SIZE, 28);

    // KV cache chunking across 64 / 128 / 256 / 512 granularities
    assert_eq!(AsrKvCap::SIZE, 1024);
    assert_eq!(AsrKvCap::SIZE, MaxAsrKvChunks::SIZE * KvChunk::SIZE);
    assert_eq!(AsrKvCap::SIZE, MaxAsrKvChunks128::SIZE * KvChunk128::SIZE);
    assert_eq!(AsrKvCap::SIZE, MaxAsrKvChunks256::SIZE * KvChunk256::SIZE);
    assert_eq!(
        AsrKvSlots::SIZE,
        AsrKvHeads::SIZE * AsrBatch::SIZE * AsrKvCap::SIZE
    );
    assert_eq!(
        AsrKvChunksTotal::SIZE,
        AsrKvHeads::SIZE * AsrBatch::SIZE * MaxAsrKvChunks::SIZE
    );

    // Dual-cluster streaming LM head padding and pass geometry
    assert_eq!(
        LmVocabPad::SIZE,
        LmPasses::SIZE * LmClusters::SIZE * LmOutBlocks::SIZE * LmPassVocab::SIZE
    );
    assert!(LmVocabPad::SIZE >= AsrVocab::SIZE);
    assert!(
        LmVocabPad::SIZE - AsrVocab::SIZE
            < LmClusters::SIZE * LmOutBlocks::SIZE * LmPassVocab::SIZE
    );
    assert_eq!(LmInParts::SIZE * LmInPart::SIZE, TalkHidden::SIZE);
    assert_eq!(LmPartBlocks4::SIZE * 64, LmInPart::SIZE);

    // Derived axis symbols
    assert_eq!(HalfAxis::<TalkHidden>::SIZE, 1024);
    assert_eq!(Eighth::<TalkQkv>::SIZE, 512);
    assert_eq!(SixtyFourth::<TalkHidden>::SIZE, 32);
    assert_eq!(SixtyFourth::<TalkInter>::SIZE, 96);
    assert_eq!(RowTiles64::<AsrPrefill64>::SIZE, 1);
    assert_eq!(RowTiles64::<AsrPrefill768>::SIZE, 12);
}

#[test]
fn prefill_shapes_and_row_tiles_cover_every_block() {
    fn check_shape<R: PrefillShape>(expected_rows: usize, expected_blocks: usize) {
        assert_eq!(R::SIZE, expected_rows);
        assert_eq!(R::BLOCKS, expected_blocks);
        assert_eq!(R::LAST_TILE + 1, expected_blocks);
        assert_eq!(RowTiles64::<R>::SIZE, expected_blocks);
        let mut seen = Vec::new();
        R::for_each_prefix_tile(|t| seen.push(t));
        seen.push(R::LAST_TILE);
        let expected: Vec<usize> = (0..expected_blocks).collect();
        assert_eq!(seen, expected);
    }

    check_shape::<AsrPrefill64>(64, 1);
    check_shape::<AsrPrefill128>(128, 2);
    check_shape::<AsrPrefill256>(256, 4);
    check_shape::<AsrPrefill384>(384, 6);
    check_shape::<AsrPrefill512>(512, 8);
    check_shape::<AsrPrefill640>(640, 10);
    check_shape::<AsrPrefill768>(768, 12);
}

#[test]
fn all_decode_prefill_and_mixed_launches_implement_module() {
    fn assert_decode<const WAVES: usize>()
    where
        for<'a, 'x, 's> FastAsrDecodeLaunch<'a, WAVES>:
            Module<DecodeInput<'x>, (), &'s mut AsrKv, Output = HbmTensor<i32, Chip, m![AsrBatch]>>,
    {
    }
    fn assert_prefill<R: PrefillShape>()
    where
        for<'a, 'x, 's> FastAsrPrefillLaunch<'a, R>: Module<
                PrefillInput<'x, R>,
                (),
                &'s mut AsrKv,
                Output = HbmTensor<i32, Chip, m![PrefillKeep]>,
            >,
    {
    }
    fn assert_mixed<R: PrefillShape, const WAVES: usize>()
    where
        for<'a, 'x, 's> FastAsrMixedLaunch<'a, R, WAVES>: Module<
                MixedInput<'x, R>,
                (),
                &'s mut AsrKv,
                Output = HbmTensor<i32, Chip, m![AsrBatch]>,
            >,
    {
    }

    // 4 wave-sliced decode launches
    assert_decode::<1>();
    assert_decode::<2>();
    assert_decode::<4>();
    assert_decode::<8>();

    // 7 packed prefill launches
    assert_prefill::<AsrPrefill64>();
    assert_prefill::<AsrPrefill128>();
    assert_prefill::<AsrPrefill256>();
    assert_prefill::<AsrPrefill384>();
    assert_prefill::<AsrPrefill512>();
    assert_prefill::<AsrPrefill640>();
    assert_prefill::<AsrPrefill768>();

    // All mixed prefill+decode launches (including the 20 engine buckets across R=128..768 x WAVES)
    assert_mixed::<AsrPrefill128, 1>();
    assert_mixed::<AsrPrefill128, 2>();
    assert_mixed::<AsrPrefill128, 4>();
    assert_mixed::<AsrPrefill128, 8>();
    assert_mixed::<AsrPrefill256, 1>();
    assert_mixed::<AsrPrefill256, 2>();
    assert_mixed::<AsrPrefill256, 4>();
    assert_mixed::<AsrPrefill256, 8>();
    assert_mixed::<AsrPrefill384, 1>();
    assert_mixed::<AsrPrefill384, 2>();
    assert_mixed::<AsrPrefill384, 4>();
    assert_mixed::<AsrPrefill384, 8>();
    assert_mixed::<AsrPrefill512, 1>();
    assert_mixed::<AsrPrefill512, 2>();
    assert_mixed::<AsrPrefill512, 4>();
    assert_mixed::<AsrPrefill512, 8>();
    assert_mixed::<AsrPrefill640, 1>();
    assert_mixed::<AsrPrefill640, 2>();
    assert_mixed::<AsrPrefill640, 4>();
    assert_mixed::<AsrPrefill640, 8>();
    assert_mixed::<AsrPrefill768, 1>();
    assert_mixed::<AsrPrefill768, 2>();
    assert_mixed::<AsrPrefill768, 4>();
    assert_mixed::<AsrPrefill768, 8>();
}
