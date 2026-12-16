//! H3 load-option parsing and refusals at the engine's checkpoint boundary.

use furiosa_opt_engine::{
    Checkpoint, DecoderLoadOptions, EncoderLoadOptions, LoadError, Quantization,
};
use safetensors::Dtype;
use serde_json::json;

/// H3-specific load choices fail before sidecars or weights are needed. The ordinary
/// decoder refusal contract remains covered at the Qwen3 checkpoint boundary.
#[test]
fn refuses_h3_decoder_options_before_documents_and_weights() {
    let empty = tempfile::tempdir().unwrap();
    let source = Checkpoint::new(
        empty.path(),
        Some(json!({"_class_name": "MiniMaxH3Pipeline"})),
    )
    .unwrap();
    for (options, field) in [
        (DecoderLoadOptions::new().chips(1).unwrap(), "chips"),
        (DecoderLoadOptions::new().chips(8).unwrap(), "chips"),
        (DecoderLoadOptions::new().kv_cache(Dtype::BF16), "kv_cache"),
        (DecoderLoadOptions::new().layers(0..50), "layers"),
        (
            DecoderLoadOptions::new().batch_invariant(),
            "batch_invariant",
        ),
        (
            DecoderLoadOptions::new().quantization(Quantization::Fp8PerTensor),
            "quantization",
        ),
        (DecoderLoadOptions::new().adapters(), "adapters"),
    ] {
        match options
            .parse(&source)
            .err()
            .expect("a refused choice must not read absent files")
        {
            LoadError::Unsupported { name, reason } => {
                assert_eq!(name, field);
                let expected = match field {
                    "chips" => "H3 runs on four chips",
                    "kv_cache" => "H3 has no KV cache",
                    "layers" => "every implementation loads whole",
                    "batch_invariant" => "H3 uses its original attention tiling",
                    "quantization" => "H3 loads its checkpoint precision",
                    "adapters" => "the MiniMaxH3Pipeline FL2VA implementation takes no adapter",
                    _ => unreachable!(),
                };
                assert_eq!(reason, expected);
            }
            other => panic!("{field}: {other:?}"),
        }
    }

    match EncoderLoadOptions::new().parse(&source) {
        Err(LoadError::Unsupported { name, reason }) => {
            assert_eq!(name, "encoder");
            assert_eq!(reason, "H3 loads as one complete pipeline");
        }
        other => panic!("expected pipeline-only refusal, got {other:?}"),
    }
}

/// Parsing H3 checks its component documents before returning a configuration.
#[test]
fn requires_component_documents_on_parse() {
    let empty = tempfile::tempdir().unwrap();
    let source = Checkpoint::new(
        empty.path(),
        Some(json!({"_class_name": "MiniMaxH3Pipeline"})),
    )
    .unwrap();
    match DecoderLoadOptions::new().parse(&source) {
        Err(LoadError::Missing(names)) => assert_eq!(names, ["model_index.json"]),
        other => panic!("expected missing component index, got {other:?}"),
    }
}

/// A checkpoint with valid H3 component documents parses as a four-chip pipeline.
#[test]
fn parses_valid_component_documents_on_four_chips() {
    let root = tempfile::tempdir().unwrap();
    let write = |name: &str, value: serde_json::Value| {
        let path = root.path().join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, serde_json::to_vec(&value).unwrap()).unwrap();
    };
    write(
        "model_index.json",
        json!({
            "_class_name": "MiniMaxH3Pipeline",
            "_minimax_h3": {
                "schema_version": 1,
                "partition": "fl2va",
                "sigma_shift_scales": {"video": 2.0, "audio": 1.0},
            },
            "scheduler": null,
            "transformer": ["diffusers", "MiniMaxH3DiTModel"],
            "text_encoder": ["transformers", "MiniMaxH3Qwen3VLHFEncoder"],
            "video_vae": ["diffusers", "MiniMaxH3VideoVAE"],
            "audio_vae": ["diffusers", "MiniMaxH3AudioVAE"],
        }),
    );
    write(
        "transformer/config.json",
        json!({
            "hidden_size": 5376,
            "num_layers": 50,
            "token_refiner_num_layers": 2,
            "num_attention_heads": 56,
            "attention_head_dim": 128,
            "ffn_hidden_size": 14336,
            "latents_dim": 24,
            "audio_latents_dim": 32,
            "patch_size": [1, 2, 2],
            "text_dim": 5120,
            "timestep_input_dim": 256,
            "time_embed_hidden_size": 5376,
            "time_embed_dim": 2688,
            "adaln_out_features": 96768,
            "final_adaln_out_features": 10752,
            "rope_inv_freq_len": 16,
            "norm_eps": 1e-5,
            "qk_norm_eps": 1e-5,
            "final_norm_eps": 1e-5,
        }),
    );
    write(
        "text_encoder/config.json",
        json!({
            "text_config": {
                "hidden_size": 5120,
                "num_attention_heads": 64,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "intermediate_size": 25600,
                "num_hidden_layers": 64,
                "rope_theta": 5e6,
                "rms_norm_eps": 1e-6,
                "vocab_size": 151936,
                "max_position_embeddings": 4096,
                "rope_scaling": {
                    "mrope_interleaved": true,
                    "rope_type": "default",
                    "mrope_section": [24, 20, 20],
                },
            }
        }),
    );
    write(
        "video_vae/config.json",
        json!({
            "source_path": "source",
            "latent_channels": 24,
            "vae_tile_size": 256,
            "vae_tile_overlap_min": 64,
            "vae_clip_length": 17,
            "latents_mean": vec![0.0; 24],
            "latents_std": vec![1.0; 24],
        }),
    );
    write(
        "video_vae/source/config.json",
        json!({
            "use_vit_decoder": true,
            "embed_dim": 24,
            "vae_ratio": 16,
            "vae_ratio_t": 4,
            "pixel_norm_type": "imagenet",
            "vit_decoder_kwargs": {
                "dim_head": 64,
                "heads": 32,
                "num_layers": 36,
                "rope_theta": 100.0,
                "rope_dim_ratio": 0.75,
                "norm_type": "rms_norm",
                "qk_norm_type": "rms_norm",
                "qk_norm_affine": false,
                "norm_affine": true,
                "ffn_use_gated": true,
                "ffn_activation_fn": "silu",
            },
        }),
    );
    write(
        "audio_vae/config.json",
        json!({
            "latent_channels": 32,
            "sample_rate": 32000,
            "output_channel": 2,
            "latents_mean": vec![0.0; 32],
            "latents_std": vec![1.0; 32],
        }),
    );
    write(
        "audio_vae/metadata.json",
        json!({
            "metadata": {
                "kwargs": {
                    "decoder_type": "bigvgan",
                    "decoder_dim": 1024,
                    "decoder_rates": [5, 5, 2, 2, 2, 2, 2],
                    "vae_latent_channels": 32,
                    "latent_dim": 2048,
                }
            }
        }),
    );

    let source = Checkpoint::new(root.path(), None).unwrap();
    let config = DecoderLoadOptions::new().parse(&source).unwrap();
    assert_eq!(config.architecture(), "MiniMaxH3Pipeline");
    assert_eq!(config.chips(), 4);
    assert!(config.is_pipeline());
}
