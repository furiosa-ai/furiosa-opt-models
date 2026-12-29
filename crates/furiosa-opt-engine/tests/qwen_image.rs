//! Qwen-Image's published transformer and image decoder load strictly on host into their weight
//! trees: every name is read once, by name, dtype and shape. Their configs are checked.

#![feature(adt_const_params, unsized_const_params)]

mod common;

use std::io::ErrorKind;

use furiosa_opt_engine::diffusion::qwen_image::{self as engine, Transformer};
use furiosa_opt_engine::{Checkpoint, Decoder, LoadError, decoder};
use furiosa_opt_models::load::{Context, Load, Shapes};
use furiosa_opt_models::models::Family;
use furiosa_opt_models::models::diffusion::qwen_image::{
    Autoencoder, Size, autoencoder, weights::Weights,
};
use furiosa_opt_std::prelude::Placement;
use safetensors::Dtype;

use common::Published;

/// The text-to-image pipeline's transformer.
const QWEN_IMAGE: Published = Published::new(
    "Qwen/Qwen-Image",
    "75e0b4be04f60ec59a75f475837eced720f823b6",
)
.folder("transformer");

/// The tree checked against the headers of `checkpoint`; no leaf reads a value.
fn load(checkpoint: &Checkpoint) -> Result<Box<Weights<Shapes, Shapes>>, LoadError> {
    Weights::load(&mut Context::new(None), checkpoint).map(Box::new)
}

// # The published transformer

/// The model list serves the transformer through its family, on two whole chips; no decoder does.
#[test]
fn qwen_image_loads_through_its_family() {
    let checkpoint = QWEN_IMAGE.declared();
    match Decoder::new(&checkpoint, decoder::Options::new()) {
        Err(LoadError::Unsupported { name, reason }) => {
            assert_eq!(name, "pipeline");
            assert_eq!(reason, "a pipeline loads through its family");
        }
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("expected a pipeline"),
    }
    let on = |chips: &[u8], pes| {
        let chips = chips.to_vec();
        Transformer::check(&checkpoint, &Placement { chips, pes })
    };
    on(&[0, 1], 0..8).unwrap();
    for refused in [on(&[0], 0..8), on(&[0, 1], 0..4)] {
        assert!(
            matches!(&refused, Err(LoadError::Unsupported { name, .. }) if name == "placement"),
            "{refused:?}"
        );
    }
}

/// All 1,933 tensors have a field of their dtype and shape, and the tree needs no other.
#[test]
fn published_transformer_loads_strictly() {
    let checkpoint = QWEN_IMAGE.declared();
    assert_eq!(checkpoint.names().len(), 1933);
    load(&checkpoint).map(drop).unwrap();
}

/// A tensor the tree reads and the checkpoint lacks is missing, by its name.
#[test]
fn missing_tensor_is_missing() {
    let mut checkpoint = QWEN_IMAGE.declared();
    for name in [
        "transformer_blocks.59.attn.add_k_proj.bias",
        "transformer_blocks.7.txt_mod.1.weight",
    ] {
        assert!(checkpoint.remove(name));
        match load(&checkpoint).map(drop) {
            Err(LoadError::Missing(names)) => assert_eq!(names.last().unwrap(), name),
            other => panic!("{other:?}"),
        }
        checkpoint = QWEN_IMAGE.declared();
    }
}

/// A tensor no field reads is unexpected, by its name.
#[test]
fn extra_tensor_is_unexpected() {
    let mut checkpoint = QWEN_IMAGE.declared();
    let name = "transformer_blocks.3.attn.extra.weight";
    checkpoint
        .insert(name, Dtype::F32, &[1], vec![0; 4])
        .unwrap();
    match load(&checkpoint).map(drop) {
        Err(LoadError::Unexpected(names)) => assert_eq!(names, [name]),
        other => panic!("{other:?}"),
    }
}

// # The transformer's config

/// The 20B size reads its published config.
#[test]
fn size_reads_its_published_config() {
    Size::<"20B">::parse(&QWEN_IMAGE.config()).unwrap();
}

/// A value the size does not hold is invalid data and a feature it does not serve is unsupported,
/// each refused with its reason, which names the key it is read at.
#[test]
fn size_refuses_what_it_does_not_hold() {
    use serde_json::json;
    let published = QWEN_IMAGE.config();
    let held = |key: &str, value: serde_json::Value, held: &str| {
        let reason = format!("{key}: {value}, the size 20B holds {held}");
        (key.to_owned(), value, ErrorKind::InvalidData, reason)
    };
    let unserved = |key: &str, value: serde_json::Value| {
        let reason = format!("{key}: Qwen-Image text to image computes without it");
        (key.to_owned(), value, ErrorKind::Unsupported, reason)
    };
    let cases = [
        held("patch_size", json!(1), "2"),
        held("in_channels", json!(16), "64"),
        held("out_channels", json!(64), "16"),
        held("num_layers", json!(59), "60"),
        held("attention_head_dim", json!(64), "128"),
        held("num_attention_heads", json!(48), "24"),
        held("joint_attention_dim", json!(4096), "3584"),
        (
            "axes_dims_rope".into(),
            json!([32, 48, 48]),
            ErrorKind::InvalidData,
            "axes_dims_rope: [32, 48, 48], the size 20B rotates [16, 56, 56]".into(),
        ),
        unserved("guidance_embeds", json!(true)),
        unserved("zero_cond_t", json!(true)),
        unserved("use_additional_t_cond", json!(true)),
        unserved("use_layer3d_rope", json!(true)),
        unserved("quantization_config", json!({"quant_method": "gguf"})),
    ];
    for (key, value, kind, reason) in cases {
        let mut config = published.clone();
        config[&key] = value;
        let error = Size::<"20B">::parse(&config).err().unwrap();
        assert_eq!((error.kind(), error.to_string()), (kind, reason));
    }
}

// # The published autoencoder

/// The text-to-image pipeline's autoencoder.
const AUTOENCODER: Published = Published::new(
    "Qwen/Qwen-Image",
    "75e0b4be04f60ec59a75f475837eced720f823b6",
)
.folder("vae");

/// The model list serves the decoder on two whole chips. Its tree reads every tensor but the
/// encoder's and the temporal upsampling's; one of its own missing is named.
#[test]
fn published_decoder_loads_strictly() {
    let load = |checkpoint: &Checkpoint| {
        autoencoder::Decoder::<Shapes, Shapes>::load(&mut Context::new(None), checkpoint).map(drop)
    };
    let mut checkpoint = AUTOENCODER.declared();
    let on = |chips: &[u8]| {
        let (chips, pes) = (chips.to_vec(), 0..8);
        engine::Decoder::check(&checkpoint, &Placement { chips, pes })
    };
    on(&[0, 1]).unwrap();
    assert!(matches!(on(&[0]), Err(LoadError::Unsupported { name, .. }) if name == "placement"));
    assert_eq!(checkpoint.names().len(), 194);
    load(&checkpoint).unwrap();
    let name = "decoder.up_blocks.1.resnets.0.conv_shortcut.bias";
    assert!(checkpoint.remove(name));
    match load(&checkpoint) {
        Err(LoadError::Missing(names)) => assert_eq!(names, [name]),
        other => panic!("{other:?}"),
    }
}

/// A config of another decoder is refused by the key that differs.
#[test]
fn autoencoder_refuses_what_it_does_not_hold() {
    use serde_json::json;
    let published = AUTOENCODER.config();
    Autoencoder::parse(&published).unwrap();
    for (key, value) in [
        ("base_dim", json!(128)),
        ("z_dim", json!(48)),
        ("num_res_blocks", json!(3)),
        ("dim_mult", json!([1, 2, 4])),
        ("attn_scales", json!([0.5])),
        ("temperal_downsample", json!([true, true, false])),
    ] {
        let mut config = published.clone();
        config[key] = value;
        let error = Autoencoder::parse(&config).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::InvalidData);
        assert!(
            error.to_string().starts_with(&format!("{key}: ")),
            "{error}"
        );
    }
}
