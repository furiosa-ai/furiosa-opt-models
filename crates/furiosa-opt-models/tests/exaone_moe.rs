//! Registry selection for the pinned K-EXAONE checkpoint. Reads config.json alone.

mod common;

use furiosa_opt_models::Dtype;
use furiosa_opt_models::decoder::Options;
use furiosa_opt_models::{Checkpoint, Decoder, LoadError, Tiling};
use std::path::PathBuf;

const CHECKPOINT: common::Published = common::Published::new(
    "furiosa-ai/K-EXAONE-236B-A23B-NVFP4A16",
    "46e15999ffc859fe8cbcfd790b25483472602b41",
);

fn source() -> Checkpoint {
    let Some(directory) = std::env::var_os("EXAONE_CHECKPOINT") else {
        return CHECKPOINT.checkpoint();
    };
    let bytes = std::fs::read(PathBuf::from(directory).join("config.json")).unwrap();
    let config = Checkpoint::parse_config(&bytes).unwrap();
    Checkpoint::new(tempfile::tempdir().unwrap().path(), Some(config)).unwrap()
}

#[test]
fn selects_four_chips_with_packed_experts_and_bf16_cache() {
    let source = source();
    for options in [Options::new(), Options::new().chips(4).unwrap()] {
        let selected = Decoder::open(&source, options).unwrap();
        assert_eq!(
            (selected.architecture(), selected.size()),
            ("ExaoneMoEForCausalLM", "236B-A23B")
        );
        assert_eq!(selected.chips(), 4);
        assert_eq!(selected.precision(), Dtype::U8);
        assert_eq!(selected.kv_cache(), Dtype::BF16);
        assert_eq!(selected.tiling(), Tiling::Adaptive);
    }
}

#[test]
fn refuses_uncompiled_placements_cache_and_tiling() {
    let source = source();
    for (options, field, reason) in [
        (
            Options::new().chips(1).unwrap(),
            "chips",
            "this implementation requires 4 chips",
        ),
        (
            Options::new().chips(2).unwrap(),
            "chips",
            "this implementation requires 4 chips",
        ),
        (
            Options::new().chips(8).unwrap(),
            "chips",
            "this implementation requires 4 chips",
        ),
        (
            Options::new().kv_cache(Dtype::F8_E4M3),
            "kv_cache",
            "every implementation caches keys and values in BF16",
        ),
        (
            Options::new().batch_invariant(),
            "batch_invariant",
            "this implementation only serves adaptive tiling",
        ),
        (
            Options::new().adapters(),
            "adapters",
            "the ExaoneMoEForCausalLM 236B-A23B implementation takes no adapter",
        ),
    ] {
        let error = Decoder::open(&source, options)
            .err()
            .expect("unsupported option");
        assert!(
            matches!(&error, LoadError::Unsupported { name, reason: why }
            if name == field && why == reason),
            "{error}"
        );
    }
}
