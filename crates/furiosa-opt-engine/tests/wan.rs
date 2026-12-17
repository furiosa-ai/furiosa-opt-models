//! Selection and config refusals for the four-chip Wan T2V pipelines.

mod common;

use common::Published;
use furiosa_opt_engine::diffusion::wan::Pipeline;
use furiosa_opt_engine::{Checkpoint, LoadError, LoadOptions, Quantization};
use furiosa_opt_models::load::Context;
use furiosa_opt_models::tensor::form::fp8::Granularity;
use furiosa_opt_std::Placement;
use safetensors::Dtype;
use serde_json::{Value, json};
use std::fs;
use tempfile::TempDir;

const WAN21: Published = Published::new(
    "Wan-AI/Wan2.1-T2V-14B-Diffusers",
    "38ec498cb3208fb688890f8cc7e94ede2cbd7f68",
);

const WAN22: Published = Published::new(
    "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    "5be7df9619b54f4e2667b2755bc6a756675b5cd7",
);

/// Open the published metadata through the normal pipeline reader without any weights.
fn snapshot(published: &Published, edit: impl Fn(&str, &mut Value)) -> TempDir {
    let directory = tempfile::tempdir().unwrap();
    let index = published.document("model_index.json");
    let mut files = vec![
        "scheduler/scheduler_config.json",
        "text_encoder/config.json",
        "transformer/config.json",
        "vae/config.json",
    ];
    if !index["transformer_2"].is_null() {
        files.push("transformer_2/config.json");
    }
    for (file, mut document) in std::iter::once(("model_index.json", index)).chain(
        files
            .into_iter()
            .map(|name| (name, published.document(name))),
    ) {
        edit(file, &mut document);
        let path = directory.path().join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, serde_json::to_vec(&document).unwrap()).unwrap();
    }
    directory
}

#[test]
fn selects_both_published_t2v_pipelines_without_reading_weights() {
    for published in [&WAN21, &WAN22] {
        let directory = snapshot(published, |_, _| {});
        let source = Checkpoint::new(directory.path(), None).unwrap();
        let model = LoadOptions::new().parse(&source).unwrap();
        assert_eq!(model.architecture(), "WanPipeline");
        assert_eq!(model.size(), "14B");
        assert!(model.is_pipeline());
        assert_eq!(model.chips(), 4);
    }
}

#[test]
fn rejects_an_unpaired_expert_or_incompatible_component_config() {
    for (model, document, key, value) in [
        (
            &WAN21,
            "model_index.json",
            "transformer_2",
            json!(["diffusers", "WanTransformer3DModel"]),
        ),
        (&WAN21, "model_index.json", "boundary_ratio", json!(0.875)),
        (&WAN22, "model_index.json", "boundary_ratio", json!(0.5)),
        (
            &WAN22,
            "transformer_2/config.json",
            "in_channels",
            json!(36),
        ),
        (&WAN21, "transformer/config.json", "in_channels", json!(36)),
        (&WAN21, "text_encoder/config.json", "d_model", json!(2048)),
        (&WAN21, "vae/config.json", "z_dim", json!(48)),
        (
            &WAN21,
            "scheduler/scheduler_config.json",
            "flow_shift",
            json!(5.0),
        ),
    ] {
        let directory = snapshot(model, |name, config| {
            if name == document {
                config[key] = value.clone();
            }
        });
        let source = Checkpoint::new(directory.path(), None).unwrap();
        match LoadOptions::new().parse(&source) {
            Err(LoadError::Unsupported { name, reason }) => {
                assert_eq!(name, document);
                assert!(reason.contains(key), "{key}: {reason}");
            }
            other => panic!("{key}: {other:?}"),
        }
    }
}

#[test]
fn reports_malformed_layer_counts_as_invalid_data() {
    let directory = snapshot(&WAN21, |name, config| {
        if name == "transformer/config.json" {
            config["num_layers"] = json!("40");
        }
    });
    let source = Checkpoint::new(directory.path(), None).unwrap();
    match LoadOptions::new().parse(&source) {
        Err(LoadError::InvalidData { name, reason }) => {
            assert_eq!(name, "transformer/config.json");
            assert!(reason.contains("num_layers"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn checks_chip_count_and_pe_coverage_before_opening_component_documents() {
    let empty = tempfile::tempdir().unwrap();
    let source =
        Checkpoint::new(empty.path(), Some(json!({"_class_name": "WanPipeline"}))).unwrap();
    for placement in [
        Placement {
            chips: vec![4, 5],
            pes: 0..8,
        },
        Placement {
            chips: vec![4, 5, 6, 7],
            pes: 0..4,
        },
    ] {
        match LoadOptions::new().prepare_pipeline::<Pipeline>(&source, &placement) {
            Err(LoadError::Unsupported { name, reason }) => {
                assert_eq!(name, "placement");
                assert_eq!(
                    reason,
                    "Wan requires four chips with all eight PEs per chip"
                );
            }
            Err(error) => panic!("{error}"),
            Ok(_) => panic!("accepted an incomplete Wan placement"),
        }
    }
}

#[test]
fn refuses_incompatible_load_options_before_opening_component_documents() {
    let empty = tempfile::tempdir().unwrap();
    let source =
        Checkpoint::new(empty.path(), Some(json!({"_class_name": "WanPipeline"}))).unwrap();
    for (options, field, expected) in [
        (
            LoadOptions::new().chips(1).unwrap(),
            "chips",
            "Wan runs on four chips",
        ),
        (
            LoadOptions::new().kv_cache(Dtype::BF16),
            "kv_cache",
            "Wan has no decoder KV cache",
        ),
        (
            LoadOptions::new().batch_invariant(),
            "batch_invariant",
            "Wan selects its own attention tiling",
        ),
        (
            LoadOptions::new().encoder(),
            "encoder",
            "Wan loads as one complete pipeline",
        ),
        (
            LoadOptions::new().quantization(Quantization::Fp8PerTensor),
            "quantization",
            "Wan reads unquantized weights",
        ),
    ] {
        match options.parse(&source) {
            Err(LoadError::Unsupported { name, reason }) => {
                assert_eq!(name, field);
                assert_eq!(reason, expected);
            }
            other => panic!("{field}: {other:?}"),
        }
    }
}

#[test]
fn refuses_an_already_quantized_checkpoint_before_reading_documents() {
    let empty = tempfile::tempdir().unwrap();
    let source = Checkpoint::new(empty.path(), Some(json!({"_class_name": "WanPipeline"})))
        .unwrap()
        .quantized(Granularity::Channel)
        .unwrap();
    match LoadOptions::new().parse(&source) {
        Err(LoadError::Unsupported { name, reason }) => {
            assert_eq!(name, "quantization");
            assert_eq!(reason, "Wan reads unquantized weights");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn refuses_missing_or_wrongly_shaped_patch_weights_without_upload() {
    let directory = snapshot(&WAN21, |_, _| {});
    let mut source = Checkpoint::new(directory.path(), None).unwrap();
    let placement = Placement {
        chips: vec![0, 1, 2, 3],
        pes: 0..8,
    };
    let refused = |source: &Checkpoint| {
        LoadOptions::new()
            .prepare_pipeline::<Pipeline>(source, &placement)
            .unwrap()
            .load::<furiosa_opt_models::tensor::memory::Hbm>(&mut Context::new(None))
            .err()
            .expect("no valid patch can reach a device upload")
    };
    let patch = "transformer.patch_embedding.weight";
    match refused(&source) {
        LoadError::Missing(names) => assert!(names.iter().any(|name| name == patch), "{names:?}"),
        error => panic!("{error}"),
    }
    source.insert(patch, Dtype::F32, &[1], vec![0; 4]).unwrap();
    match refused(&source) {
        LoadError::InvalidData { name, reason } => {
            assert_eq!(name, patch);
            assert_eq!(reason, "shape [1], the leaf holds [5120, 16, 1, 2, 2]");
        }
        error => panic!("{error}"),
    }
}
