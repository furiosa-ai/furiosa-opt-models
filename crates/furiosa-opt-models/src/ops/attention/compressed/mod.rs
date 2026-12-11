//! Compressed KV-cache pooling and packed record codecs for attention.
//!
//! - [`pool`]: [`OnlinePool`], an online log-sum-exp gated accumulator over arbitrary compression
//!   ratios that emits RMS-normalized BF16 entries when a window closes.
//! - [`codec`]: [`RecordCodec`], encoding and decoding fixed-scale FP8 key records and
//!   block-scaled UE8M0 latent + rotary records.

pub use codec::{BlockScaled, CodecMap, Fp8Key, Key4, Key4Record, LatentRecord, RecordCodec};
pub use pool::{OnlinePool, PoolMap};

pub mod codec;
pub mod pool;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::ops::index::convert::Convert;
    use crate::tensor::parallel::Chip;
    use furiosa_opt_core::{
        Context, Method, Quant, Transfer, fits_sram, is_legal_convert, is_legal_mapping,
    };
    use furiosa_opt_std::prelude::*;

    axes![TestDim = 128, TestRotary = 32, TestItems = 32];

    type TestCluster = m![1 # 2];
    type TestSlice = m![TestItems # 256];
    type TestState = pool::State<TestDim, Chip, TestCluster, TestSlice>;
    type TestItem = pool::Item<TestDim, Chip, TestCluster, TestSlice>;
    type TestEntry = pool::Entry<TestDim, Chip, TestCluster, TestSlice>;
    type TestRecord = codec::Fp8Record<TestDim, Chip, TestCluster, TestSlice>;
    type MainBf16 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
    type MainFp8 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>;
    type Switch = Method<{ Context::Sub }, { Transfer::Switch }>;

    /// `OnlinePool` and `RecordCodec` compose end-to-end over `Mapping` boundaries and `Method`.
    #[test]
    fn composes_pool_codec() {
        type PMap = PoolMap<TestItems, TestDim, Chip>;
        type CMap = CodecMap<TestItems, TestDim, Chip>;

        assert!(is_legal_mapping::<PMap>());
        assert!(is_legal_mapping::<CMap>());
        assert!(fits_sram::<f32, PMap>());
        assert!(fits_sram::<bf16, CMap>());
        assert!(is_legal_convert::<PMap, CMap>(Transfer::Switch));
        assert!(!is_legal_convert::<PMap, CMap>(Transfer::Noop));

        let _pipeline: fn(&mut Device, TestState, TestItem) -> TestEntry = |device, state, item| {
            let pool = OnlinePool::<128, TestDim>::new();
            let codec = RecordCodec::<TestDim, TestRotary, Fp8Key<3>>::new();
            let bridge = Convert::<PMap, CMap, { Transfer::Switch }>::new();

            let next: TestState = Module::forward(
                &pool,
                &mut *device,
                MainBf16::default(),
                &mut (),
                (state, item),
            );
            let closed: TestEntry =
                Module::forward(&pool, &mut *device, MainBf16::default(), &mut (), next);
            let moved: TestEntry =
                Module::forward(&bridge, &mut *device, Switch::default(), &mut (), closed);
            let packed: TestRecord =
                Module::forward(&codec, &mut *device, MainFp8::default(), &mut (), moved);
            Module::forward(&codec, device, MainBf16::default(), &mut (), packed)
        };
    }
}
