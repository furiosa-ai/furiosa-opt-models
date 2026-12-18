//! Selection and config refusals for the four-chip Wan 2.1 T2V pipeline.

mod common;

use common::Published;
use furiosa_opt_engine::diffusion::wan::Pipeline;
use furiosa_opt_engine::registry::Pipeline as RegistryPipeline;
use furiosa_opt_engine::{Checkpoint, Decoder, Encoder, LoadError, decoder, encoder};
use furiosa_opt_models::load::Context;
use furiosa_opt_models::tensor::form::fp8::Granularity;
use furiosa_opt_std::Placement;
use safetensors::Dtype;
use serde_json::{Value, json};
use std::fs;
use tempfile::TempDir;

const WAN: Published = Published::new(
    "Wan-AI/Wan2.1-T2V-14B-Diffusers",
    "38ec498cb3208fb688890f8cc7e94ede2cbd7f68",
);

/// Open the published metadata through the normal pipeline reader without any weights.
fn snapshot(edit: impl Fn(&str, &mut Value)) -> TempDir {
    let directory = tempfile::tempdir().unwrap();
    for file in [
        "model_index.json",
        "scheduler/scheduler_config.json",
        "text_encoder/config.json",
        "transformer/config.json",
        "vae/config.json",
    ] {
        let mut document = WAN.document(file);
        edit(file, &mut document);
        let path = directory.path().join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, serde_json::to_vec(&document).unwrap()).unwrap();
    }
    directory
}

#[test]
fn checks_the_published_t2v_pipeline_without_reading_weights() {
    let directory = snapshot(|_, _| {});
    let source = Checkpoint::new(directory.path(), None).unwrap();
    Pipeline::check(&source).unwrap();
}

#[test]
fn rejects_a_second_transformer_and_incompatible_component_configs() {
    for (document, key, value) in [
        (
            "model_index.json",
            "transformer_2",
            json!(["diffusers", "WanTransformer3DModel"]),
        ),
        ("transformer/config.json", "in_channels", json!(36)),
        ("text_encoder/config.json", "d_model", json!(2048)),
        ("vae/config.json", "z_dim", json!(48)),
        ("scheduler/scheduler_config.json", "flow_shift", json!(5.0)),
    ] {
        let directory = snapshot(|name, config| {
            if name == document {
                config[key] = value.clone();
            }
        });
        let source = Checkpoint::new(directory.path(), None).unwrap();
        match Pipeline::check(&source) {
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
    let directory = snapshot(|name, config| {
        if name == "transformer/config.json" {
            config["num_layers"] = json!("40");
        }
    });
    let source = Checkpoint::new(directory.path(), None).unwrap();
    match Pipeline::check(&source) {
        Err(LoadError::InvalidData { name, reason }) => {
            assert_eq!(name, "transformer/config.json");
            assert!(reason.contains("num_layers"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn requires_four_chips_with_all_eight_pes_per_chip() {
    Pipeline::check_placement(&Placement {
        chips: vec![0, 1, 2, 3],
        pes: 0..8,
    })
    .unwrap();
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
        match Pipeline::check_placement(&placement) {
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
fn refuses_wan_as_a_decoder_or_standalone_encoder() {
    let empty = tempfile::tempdir().unwrap();
    let source =
        Checkpoint::new(empty.path(), Some(json!({"_class_name": "WanPipeline"}))).unwrap();
    assert!(matches!(
        Decoder::new(&source, decoder::Options::new()),
        Err(LoadError::Unsupported { name, reason })
            if name == "pipeline" && reason == "a pipeline loads through its family"
    ));
    assert!(matches!(
        Encoder::new(&source, encoder::Options::new()),
        Err(LoadError::Unsupported { name, reason })
            if name == "encoder"
                && reason == "this architecture holds no media encoder that loads alone"
    ));
}

#[test]
fn refuses_preconfigured_quantization_before_reading_documents() {
    let empty = tempfile::tempdir().unwrap();
    let source =
        Checkpoint::new(empty.path(), Some(json!({"_class_name": "WanPipeline"}))).unwrap();
    for granularity in [Granularity::Tensor, Granularity::Channel] {
        let quantized = source.quantized(granularity).unwrap();
        match Pipeline::check(&quantized) {
            Err(LoadError::Unsupported { name, reason }) => {
                assert_eq!(name, "quantization");
                assert_eq!(reason, "Wan reads unquantized weights");
            }
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn refuses_missing_or_wrongly_shaped_patch_weights_without_upload() {
    let directory = snapshot(|_, _| {});
    let mut source = Checkpoint::new(directory.path(), None).unwrap();
    let refused = |source: &Checkpoint| {
        let inputs = Pipeline::inputs(source).unwrap();
        <Pipeline as RegistryPipeline>::prepare(source, inputs)
            .unwrap()
            .load(&mut Context::new(None))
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
