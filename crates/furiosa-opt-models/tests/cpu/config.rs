//! Offline checkpoint selection and refusal checks across decoders and pipelines, without a device.

#[expect(
    dead_code,
    reason = "config tests select models without loading tensors"
)]
#[path = "../common/mod.rs"]
mod common;

use common::Published;
use furiosa_opt_models::{
    Audio, CausalLM, Checkpoint, Decoder, Diffusion, Dtype, Error, Quantization, Vision, decoder,
    diffusion, encoder, host,
};
use serde_json::{Value, json};

const NEMO: Published = Published::new(
    "RedHatAI/Mistral-Nemo-Instruct-2407-FP8",
    "2545394475682e98b69596fde20b7fa7b43789e1",
);
const MINISTRAL: Published = Published::new(
    "mistralai/Ministral-3-14B-Instruct-2512-BF16",
    "e4cc03482199411cf0051723b3303e2c6a93c8b6",
);
const GEMMA: Published = Published::new(
    "nvidia/Gemma-4-31B-IT-NVFP4",
    "4135a98a9b728a548947683219633b25682223ac",
);
const MUSE: Published = Published::new(
    "RedHatAI/Muse-Glimmer-30B-FP8-block",
    "982206fc1cded1d2347d400c26149f51e9ab098e",
);
const QWEN3_5: Published = Published::new(
    "Qwen/Qwen3.8-27B-FP8",
    "c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
);
const QWEN3_5_MOE: Published = Published::new(
    "Qwen/Qwen3.6-35B-A3B-FP8",
    "c653bba46dfa06e9658dcc0b0dc87fe4685f14a2",
);
const QWEN4_EXP: Published = Published::new(
    "Qwen/Qwen3.8-Flash-Next-FP8",
    "236dfdf285828023ca3bcd3f37366c58a3469b13",
);
const LLAMA: Published = Published::new(
    "NousResearch/Meta-Llama-3-8B",
    "315b20096dc791d381d514deb5f8bd9c8d6d3061",
);
const MISTRAL: Published = Published::new(
    "mistralai/Mistral-7B-v0.3",
    "caa1feb0e54d415e2df31207e5f4e273e33509b1",
);
const QWEN3_0_6B: Published = Published::new(
    "Qwen/Qwen3-0.6B",
    "c1899de289a04d12100db370d81485cdf75e47ca",
);
const QWEN3_8B: Published =
    Published::new("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218");
const QWEN3_8B_FP8: Published = Published::new(
    "furiosa-ai/Qwen3-8B-FP8",
    "6124ba90c39c8e2299ddd57f4b4f0df5845480c8",
);

// # Published decoders

/// Mistral-NeMo runs on two chips over an E4M3 cache.
#[test]
fn selects_mistral_nemo() {
    let spec = select(&NEMO.checkpoint()).unwrap();
    assert_eq!((spec.size, spec.chips), ("Mistral-Nemo-12B", 2));
    assert_eq!(
        (spec.precision, spec.kv_cache),
        (Dtype::F8E4M3, Dtype::F8E4M3)
    );
    refuses(
        &NEMO,
        &[
            (
                "/hidden_size",
                json!(4096),
                "hidden_size: found 4096, compiled 5120",
            ),
            (
                "/rope_theta",
                json!(10000.0),
                "rope_theta: found 10000.0, compiled 1000000.0",
            ),
            (
                "/quantization_config",
                json!(null),
                "quantization_config: unsupported, found none",
            ),
        ],
    );
}

/// The language config nested beside an image encoder's selects Ministral 3.
#[test]
fn selects_ministral() {
    let spec = select(&MINISTRAL.checkpoint()).unwrap();
    assert_eq!((spec.size, spec.chips, spec.window), ("14B", 1, 131072));
    assert_eq!((spec.precision, spec.kv_cache), (Dtype::Bf16, Dtype::Bf16));
    refuses(
        &MINISTRAL,
        &[
            (
                "/text_config/hidden_size",
                json!(4096),
                "hidden_size: found 4096, compiled 5120",
            ),
            (
                "/text_config/rope_parameters/llama_4_scaling_beta",
                json!(null),
                "llama_4_scaling_beta: found false, compiled true",
            ),
        ],
    );
}

/// Gemma 4's two attention groups cache apart.
#[test]
fn selects_gemma4() {
    let spec = select(&GEMMA.checkpoint()).unwrap();
    assert_eq!((spec.size, spec.chips, spec.window), ("31B", 1, 262144));
    assert_eq!((spec.precision, spec.kv_cache), (Dtype::U8, Dtype::Bf16));
    let layers: Vec<_> = spec
        .cache
        .iter()
        .map(|cache| cache.layers().len())
        .collect();
    assert_eq!(layers, [50, 10]);
    refuses(
        &GEMMA,
        &[
            (
                "/text_config/hidden_size",
                json!(3840),
                "hidden_size: found 3840, compiled 5376",
            ),
            (
                "/text_config/sliding_window",
                json!(512),
                "sliding_window: found 512, compiled 1024",
            ),
            (
                "/text_config/layer_types/5",
                json!("sliding_attention"),
                "layer_types: found ",
            ),
            (
                "/text_config/num_global_key_value_heads",
                json!(1),
                "num_global_key_value_heads: found 1, compiled 4",
            ),
            (
                "/text_config/rope_parameters/full_attention/rope_theta",
                json!(1e4),
                "rope_parameters: found ",
            ),
            (
                "/quantization_config/quant_algo",
                json!("W4A16_NVFP4"),
                "input_activations: found ",
            ),
        ],
    );
}

/// Muse Glimmer is selected under either of its class names.
#[test]
fn selects_muse_glimmer() {
    let mut checkpoint = MUSE.checkpoint();
    let spec = select(&checkpoint).unwrap();
    assert_eq!((spec.size, spec.chips, spec.window), ("30B", 1, 131072));
    assert_eq!(
        (spec.precision, spec.kv_cache),
        (Dtype::F8E4M3, Dtype::Bf16)
    );
    let layers: Vec<_> = spec
        .cache
        .iter()
        .map(|cache| cache.layers().len())
        .collect();
    assert_eq!(layers, [39, 13]);
    let config = checkpoint.configs.get_mut("config.json").unwrap();
    config["architectures"] = json!(["MuseGlimmerForCausalLM"]);
    assert_eq!(select(&checkpoint).unwrap().size, "30B");
    refuses(
        &MUSE,
        &[
            (
                "/text_config/sliding_window",
                json!(4096),
                "sliding_window: found 4096, compiled 2048",
            ),
            (
                "/text_config/layer_types/3",
                json!("sliding_attention"),
                "layer_types: found ",
            ),
            (
                "/text_config/layer_rope_theta/3",
                json!(5e5),
                "layer_rope_theta: found ",
            ),
            (
                "/text_config/rope_parameters/rope_theta",
                json!(1e6),
                "rope_parameters: found ",
            ),
            (
                "/text_config/rms_norm_eps",
                json!(1e-6),
                "rms_norm_eps: found 1e-6, compiled 1e-5",
            ),
            (
                "/text_config/tie_word_embeddings",
                json!(true),
                "tie_word_embeddings: found true",
            ),
        ],
    );
}

// # Llama and Mistral configs

/// The published config selects the 8B implementation from the config alone: the checkpoint here
/// holds no tensor, so a read would be `Missing`.
#[test]
fn the_config_selects_the_8b_implementation() {
    let spec = select(&LLAMA.checkpoint()).unwrap();
    assert_eq!(
        (spec.architecture, spec.size, spec.chips),
        ("LlamaForCausalLM", "8B", 1)
    );
}

/// Mistral-7B v0.3's published config selects the Mistral implementation from the config alone.
#[test]
fn the_config_selects_the_mistral_implementation() {
    let spec = select(&MISTRAL.checkpoint()).unwrap();
    assert_eq!(
        (spec.architecture, spec.size, spec.chips),
        ("MistralForCausalLM", "Mistral-7B", 1)
    );
}

#[test]
fn selects_native_fp8_with_bf16_cache() {
    let source = llama31_fp8_source(|_| {});
    let chosen = CausalLM::<host::Storage>::new(&source, decoder::Options::new()).unwrap();
    let spec = chosen.spec();
    assert_eq!(
        (spec.architecture, spec.size, spec.chips),
        ("LlamaForCausalLM", "8B", 1)
    );
    assert_eq!(
        (spec.precision, spec.kv_cache),
        (Dtype::F8E4M3, Dtype::Bf16)
    );
}

#[test]
fn a_different_geometry_does_not_select_the_native_fp8_kernel() {
    let source = llama31_fp8_source(|config| config["intermediate_size"] = json!(12288));
    let error = CausalLM::<host::Storage>::new(&source, decoder::Options::new())
        .expect_err("wrong geometry");
    assert!(
        error
            .to_string()
            .contains("intermediate_size: found 12288, compiled 14336"),
        "{error}"
    );
}

#[test]
fn selects_nvfp4_with_bf16_cache_from_config_alone() {
    let source = config_checkpoint(llama31_nvfp4_config());
    let selected = CausalLM::<host::Storage>::new(&source, decoder::Options::new()).unwrap();
    let spec = selected.spec();
    assert_eq!(
        (spec.architecture, spec.size, spec.chips),
        ("LlamaForCausalLM", "8B", 1)
    );
    assert_eq!((spec.precision, spec.kv_cache), (Dtype::U8, Dtype::Bf16));
}

/// The hybrid decoders cache their attention layers in pages and the others as recurrent state, and
/// serve the language model's own config as they do the nested one.
#[test]
fn selects_hybrid_decoders() {
    for (published, size, chips, window, layers) in [
        (&QWEN3_5, "27B", 2, 32768, [16, 48]),
        (&QWEN3_5_MOE, "35B-A3B", 2, 32768, [10, 30]),
        (&QWEN4_EXP, "Flash-Next", 4, 4096, [12, 36]),
    ] {
        let nested = published.checkpoint();
        let config = &nested.configs["config.json"];
        let mut flat = config["text_config"].clone();
        flat["quantization_config"] = config["quantization_config"].clone();
        let architecture = config["architectures"][0].as_str().unwrap();
        let alone = architecture.replace("ForConditionalGeneration", "ForCausalLM");
        flat["architectures"] = json!([alone]);
        for source in [nested, config_checkpoint(flat)] {
            let spec = select(&source).unwrap();
            assert_eq!((spec.size, spec.chips), (size, chips));
            assert_eq!(
                (spec.precision, spec.kv_cache),
                (Dtype::F8E4M3, Dtype::Bf16)
            );
            assert_eq!((spec.window, spec.rows), (window, 1024));
            assert_eq!(spec.vocabulary, 248_320);
            let cached: Vec<_> = (spec.cache.iter())
                .map(|cache| cache.layers().len())
                .collect();
            assert_eq!(cached, layers);
        }
    }
}

/// A hybrid decoder refuses, by name, a field of another size and a projection it reads as FP8 that
/// is stored otherwise.
#[test]
fn refuses_other_hybrid_configs() {
    for published in [&QWEN3_5, &QWEN3_5_MOE, &QWEN4_EXP] {
        refuses(
            published,
            &[
                ("/text_config/hidden_size", json!(4096), "hidden_size"),
                (
                    "/text_config/linear_num_value_heads",
                    json!(16),
                    "linear_num_value_heads",
                ),
                (
                    "/text_config/layer_types/3",
                    json!("linear_attention"),
                    "layer_types",
                ),
                (
                    "/text_config/rope_parameters/rope_theta",
                    json!(1e6),
                    "rope_theta",
                ),
            ],
        );
    }
    let excluded = "/quantization_config/modules_to_not_convert";
    let expert = "model.language_model.layers.0.mlp.experts.0.down_proj";
    refuses(&QWEN3_5_MOE, &[(excluded, json!([expert]), expert)]);
    refuses(
        &QWEN4_EXP,
        &[
            ("/text_config/hc_lowrank", json!(256), "hc_lowrank"),
            ("/text_config/indexer_budget", json!(1024), "indexer_budget"),
            ("/text_config/ple_layer_ids", json!([3]), "ple_layer_ids"),
            (
                "/text_config/output_gate_type",
                json!("silu"),
                "output_gate_type",
            ),
            (excluded, json!([expert]), expert),
        ],
    );
}

/// Which launch runs a row depends on the call's other rows, so a hybrid decoder refuses a
/// batch-invariant load.
#[test]
fn refuses_batch_invariant_hybrid_loads() {
    for published in [&QWEN3_5, &QWEN3_5_MOE, &QWEN4_EXP] {
        let options = decoder::Options::new().batch_invariant();
        match CausalLM::<host::Storage>::new(&published.checkpoint(), options) {
            Err(Error::Unsupported { name, .. }) => assert_eq!(name, "batch_invariant"),
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn refuses_unsupported_cache_and_adapter_choices() {
    let source = config_checkpoint(llama31_nvfp4_config());
    for (options, field, expected) in [
        (
            decoder::Options::new().kv_cache(Dtype::F8E4M3),
            "kv_cache",
            "the implementation caches keys and values in BF16",
        ),
        (
            decoder::Options::new().adapters(),
            "adapters",
            "the LlamaForCausalLM 8B implementation takes no adapter",
        ),
    ] {
        match CausalLM::<host::Storage>::new(&source, options).expect_err("unsupported load choice")
        {
            Error::Unsupported { name, reason } => {
                assert_eq!((name.as_str(), reason.as_str()), (field, expected))
            }
            other => panic!("{field}: {other:?}"),
        }
    }
}

#[test]
fn incompatible_nvfp4_does_not_fall_back_to_bf16() {
    // One invalid geometry pins registry selection; the model parser owns field coverage.
    let mut document = llama31_nvfp4_config();
    document["intermediate_size"] = json!(12288);
    match CausalLM::<host::Storage>::new(&config_checkpoint(document), decoder::Options::new())
        .expect_err("no compatible implementation")
    {
        Error::InvalidData { name, reason } => {
            assert_eq!(name, "LlamaForCausalLM");
            assert!(
                reason.starts_with("no implementation serves the checkpoint:"),
                "{reason}"
            );
            assert!(
                reason.contains("intermediate_size: found 12288, compiled 14336"),
                "{reason}"
            );
        }
        other => panic!("{other:?}"),
    }
}

// # Qwen3 configs and refusals

/// The BF16 Qwen3-8B causal line serves only a BF16 checkpoint, and the block-FP8 tree only a
/// block-FP8 one.
#[test]
fn one_line_serves_each_precision() {
    let (bf16, fp8) = (QWEN3_8B.checkpoint(), QWEN3_8B_FP8.checkpoint());
    let model = CausalLM::<host::Storage>::new(&bf16, decoder::Options::new()).unwrap();
    assert_eq!(
        (model.spec().size, model.spec().precision),
        ("8B", Dtype::Bf16)
    );
    let quantized = CausalLM::<host::Storage>::new(&fp8, decoder::Options::new()).unwrap();
    assert_eq!(
        (quantized.spec().size, quantized.spec().precision),
        ("8B", Dtype::F8E4M3)
    );
}

/// Every choice the options refuse is reported from the config alone: the checkpoint here holds no
/// tensor, so a read would be `Missing`.
#[test]
fn refusals_read_no_weight() {
    let checkpoint = QWEN3_0_6B.checkpoint();
    let config = checkpoint.configs["config.json"].clone();

    let selected = CausalLM::<host::Storage>::new(&checkpoint, decoder::Options::new()).unwrap();
    let spec = selected.spec();
    assert_eq!(
        (spec.architecture, spec.size, spec.chips),
        ("Qwen3ForCausalLM", "0.6B", 1)
    );

    let refused = |result: Result<(), Error>| match result {
        Err(Error::InvalidData { name, reason }) => ("invalid", name, reason),
        Err(Error::InvalidInput(message)) => {
            let (name, reason) = message.split_once(": ").unwrap();
            ("input", name.to_owned(), reason.to_owned())
        }
        Err(Error::Unsupported { name, reason }) => ("unsupported", name, reason),
        other => panic!("{other:?} is no refusal of a choice"),
    };
    let open =
        |options: decoder::Options| CausalLM::<host::Storage>::new(&checkpoint, options).map(drop);
    let named = |name: &str| open(decoder::Options::new().architecture(name));
    let edited = |edit: fn(&mut Value)| {
        let mut edited = config.clone();
        edit(&mut edited);
        CausalLM::<host::Storage>::new(&config_checkpoint(edited), decoder::Options::new())
            .map(drop)
    };
    // Every implementation of the name refuses the width or quantization, in the registry's order:
    // the BF16 sizes, the block-scaled 8B, and those a load quantizes.
    let mut reasons: Vec<String> = [1024, 2048, 2560, 4096, 4096]
        .into_iter()
        .map(|width| format!("config.json: unsupported, hidden_size: found 1000, compiled {width}"))
        .collect();
    reasons.extend(std::iter::repeat_n(
        "quantization: unsupported, the load reads the checkpoint as stored, the implementation quantizes it"
            .into(),
        3,
    ));
    let cases = [
        (
            named("NoSuchModel"),
            (
                "unsupported",
                "NoSuchModel",
                "no model of this kind is implemented".into(),
            ),
        ),
        (
            named("ApertusForCausalLM"),
            (
                "unsupported",
                "ApertusForCausalLM",
                "no model of this kind is implemented".into(),
            ),
        ),
        (
            open(decoder::Options::new().chips(0)),
            (
                "input",
                "chips",
                "a model loads onto at least one chip".into(),
            ),
        ),
        (
            open(decoder::Options::new().chips(4)),
            (
                "unsupported",
                "chips",
                "the Qwen3ForCausalLM 0.6B implementation runs on 1 chips, not 4".into(),
            ),
        ),
        (
            open(decoder::Options::new().kv_cache(Dtype::F8E4M3)),
            (
                "unsupported",
                "kv_cache",
                "the implementation caches keys and values in BF16".into(),
            ),
        ),
        (
            edited(|config| config["hidden_size"] = 1000.into()),
            (
                "invalid",
                "Qwen3ForCausalLM",
                format!(
                    "no implementation serves the checkpoint: {}",
                    reasons.join("; ")
                ),
            ),
        ),
        (
            edited(|config| drop(config.as_object_mut().unwrap().remove("architectures"))),
            (
                "invalid",
                "config.json:architectures",
                "the config names no architecture".into(),
            ),
        ),
    ];
    for (result, (kind, name, reason)) in cases {
        assert_eq!(refused(result), (kind, name.to_string(), reason));
    }
}

/// A load for calls that run adapters parses a line whose projections take them, and refuses
/// from the config alone a line whose projections take none, naming the choice.
#[test]
fn loads_for_adapters_only_lines_that_take_them() {
    let small = CausalLM::<host::Storage>::new(
        &QWEN3_0_6B.checkpoint(),
        decoder::Options::new().adapters(),
    )
    .unwrap();
    assert_eq!(small.spec().size, "0.6B");
    match CausalLM::<host::Storage>::new(
        &QWEN3_8B_FP8.checkpoint(),
        decoder::Options::new().adapters(),
    ) {
        Err(Error::Unsupported { name, .. }) => assert_eq!(name, "adapters"),
        Err(other) => panic!("block-scaled Qwen3-8B for adapters: {other:?}"),
        Ok(_) => panic!("block-scaled Qwen3-8B for adapters: expected refusal"),
    }
}

/// A quantization selects the FP8 line of the checkpoint's size, which serves only a load that
/// quantizes, and no BF16 line of a base model or classifier, from the config alone, an absent
/// or null `quantization_config` alike; a declared one is refused with and without a quantization.
#[test]
fn selects_the_line_of_the_quantization_from_the_config() {
    let config = QWEN3_0_6B.checkpoint().configs["config.json"].clone();
    let declaring = |declared: Value| {
        let mut config = config.clone();
        config["quantization_config"] = declared;
        config_checkpoint(config)
    };
    let online = |quantization| decoder::Options::new().quantization(quantization);
    let precision = |options: decoder::Options, checkpoint: &Checkpoint| {
        let selected = CausalLM::<host::Storage>::new(checkpoint, options).unwrap();
        (selected.spec().size, selected.spec().precision)
    };
    let refusal =
        |options: decoder::Options, checkpoint: &Checkpoint| match CausalLM::<host::Storage>::new(
            checkpoint, options,
        ) {
            Err(Error::InvalidData { name, .. }) => name,
            other => panic!("{:?} is not `InvalidData`", other.map(drop)),
        };
    for stored in [config_checkpoint(config.clone()), declaring(Value::Null)] {
        assert_eq!(
            precision(decoder::Options::new(), &stored),
            ("0.6B", Dtype::Bf16)
        );
        for quantization in [Quantization::Fp8Tensor, Quantization::Fp8Channel] {
            assert_eq!(
                precision(online(quantization), &stored),
                ("0.6B", Dtype::F8E4M3)
            );
            for architecture in ["Qwen3Model", "Qwen3ForSequenceClassification"] {
                let other = online(quantization).architecture(architecture);
                assert_eq!(refusal(other, &stored), architecture);
            }
        }
    }
    let blocks = declaring(json!({
        "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128],
    }));
    assert_eq!(
        refusal(decoder::Options::new(), &blocks),
        "Qwen3ForCausalLM"
    );
    let quantized = refusal(online(Quantization::Fp8Tensor), &blocks);
    assert_eq!(quantized, "config.json:quantization_config");
}

// # Diffusion pipeline configs

/// Decoder and encoder entry points refuse an H3 checkpoint as unsupported.
#[test]
fn refuses_h3_checkpoint() {
    let source = Checkpoint {
        configs: [(
            "model_index.json".into(),
            json!({"_class_name": "MiniMaxH3Pipeline"}),
        )]
        .into(),
        ..Default::default()
    };
    assert!(matches!(
        Decoder::<host::Storage>::new(&source, decoder::Options::new()),
        Err(Error::Unsupported { name, .. }) if name == "MiniMaxH3Pipeline"
    ));
    assert!(matches!(
        Vision::<host::Storage>::new(&source, encoder::Options::new()),
        Err(Error::Unsupported { name, .. }) if name == "MiniMaxH3Pipeline"
    ));
    assert!(matches!(
        Audio::<host::Storage>::new(&source, encoder::Options::new()),
        Err(Error::Unsupported { name, .. }) if name == "MiniMaxH3Pipeline"
    ));
}

/// Checking H3 requires its component documents before loading any weights.
#[test]
fn requires_component_documents() {
    let source = Checkpoint {
        configs: [(
            "model_index.json".into(),
            json!({"_class_name": "MiniMaxH3Pipeline"}),
        )]
        .into(),
        ..Default::default()
    };
    match Diffusion::<host::Storage>::new(&source, diffusion::Options::new()) {
        Err(Error::Missing(names)) => assert_eq!(names, ["model_index.json:transformer"]),
        Err(other) => panic!("expected missing component index, got {other:?}"),
        Ok(_) => panic!("expected missing component index, got Ok"),
    }
}

/// A checkpoint with valid H3 component documents passes the four-chip pipeline check, and lends
/// its component views before any weight is read.
#[test]
fn checks_valid_documents() {
    let root = tempfile::tempdir().unwrap();
    let write = |name: &str, value: Value| {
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

    let source = Checkpoint::open(root.path()).unwrap();
    let diffusion = Diffusion::<host::Storage>::new(&source, diffusion::Options::new()).unwrap();
    let spec = diffusion.spec();
    assert_eq!(
        (spec.architecture, spec.size, spec.chips),
        ("MiniMaxH3Pipeline", "FL2VA", 4)
    );
    let _: diffusion::Text<host::Storage> = diffusion.text();
    assert!(diffusion.experts().contains_key("default"));
    assert!(diffusion.audio().is_some());
}

// # Helpers

fn select(checkpoint: &Checkpoint) -> Result<decoder::Spec, Error> {
    CausalLM::<host::Storage>::new(checkpoint, decoder::Options::new())
        .map(|model| model.spec().clone())
}

fn config_checkpoint(config: Value) -> Checkpoint {
    Checkpoint {
        configs: [("config.json".into(), config)].into(),
        ..Default::default()
    }
}

/// Every refusal of `published` once its config holds `value` at `path`.
fn refusal(published: &Published, path: &str, value: Value) -> String {
    let mut checkpoint = published.checkpoint();
    let config = checkpoint.configs.get_mut("config.json").unwrap();
    *config.pointer_mut(path).unwrap() = value;
    match select(&checkpoint) {
        Err(error @ (Error::Unsupported { .. } | Error::InvalidData { .. })) => error.to_string(),
        other => panic!("{path}: {other:?}"),
    }
}

#[track_caller]
fn refuses(published: &Published, cases: &[(&str, Value, &str)]) {
    for (path, value, expected) in cases {
        let reason = refusal(published, path, value.clone());
        assert!(reason.contains(expected), "{path}: {reason}");
    }
}

fn llama31_fp8_source(mutate: impl FnOnce(&mut Value)) -> Checkpoint {
    let mut config = json!({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "vocab_size": 128256, "hidden_act": "silu", "rms_norm_eps": 1e-5,
        "max_position_embeddings": 131072, "rope_theta": 500000.0,
        "tie_word_embeddings": false, "attention_bias": false, "mlp_bias": false,
        "rope_scaling": {
            "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
            "high_freq_factor": 4.0, "original_max_position_embeddings": 8192
        },
        "quantization_config": {
            "quant_method": "compressed-tensors", "format": "naive-quantized",
            "quantization_status": "compressed", "ignore": ["lm_head"],
            "config_groups": {"group_0": {
                "targets": ["Linear"],
                "weights": {"dynamic": false, "num_bits": 8, "type": "float",
                    "strategy": "channel", "symmetric": true},
                "input_activations": {"dynamic": true, "num_bits": 8, "type": "float",
                    "strategy": "token", "symmetric": true}
            }}
        }
    });
    mutate(&mut config);
    config_checkpoint(config)
}

fn llama31_nvfp4_config() -> Value {
    serde_json::from_str(
        r#"{
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "vocab_size": 128256, "hidden_act": "silu", "rms_norm_eps": 1e-5,
        "max_position_embeddings": 131072, "rope_theta": 500000.0,
        "tie_word_embeddings": false, "attention_bias": false, "mlp_bias": false,
        "rope_scaling": {
            "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
            "high_freq_factor": 4.0, "original_max_position_embeddings": 8192
        },
        "quantization_config": {
            "quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "ignore": ["lm_head"],
            "config_groups": {"group_0": {
                "targets": ["Linear"],
                "weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16},
                "input_activations": null
            }},
            "kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"}
        }
    }"#,
    )
    .unwrap()
}
