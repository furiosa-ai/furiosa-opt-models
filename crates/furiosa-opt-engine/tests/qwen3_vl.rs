//! Qwen3-VL's size reads its published config, whose text model rotates by one multimodal rotation
//! of interleaved sections, and refuses a rotation the text model does not hold.

#![feature(adt_const_params, unsized_const_params)]

mod common;

use std::io;

use furiosa_opt_models::models::Family;
use furiosa_opt_models::models::vision_language::qwen3_vl::Size;
use serde_json::{Value, json};

use common::Published;

const QWEN3_VL_32B: Published = Published::new(
    "Qwen/Qwen3-VL-32B-Instruct",
    "0cfaf48183f594c314753d30a4c4974bc75f3ccb",
);

/// Admission does not inspect the base or the section counts.
#[test]
fn size_reads_its_published_config() {
    let published = QWEN3_VL_32B.config();
    Size::<"32B">::parse(&published).unwrap();
    let mut baseless = published.clone();
    baseless["text_config"]
        .as_object_mut()
        .unwrap()
        .remove("rope_theta");
    Size::<"32B">::parse(&baseless).unwrap();
    baseless["text_config"]["rope_scaling"]["mrope_section"] = json!([24, 20, 16]);
    baseless["text_config"]["partial_rotary_factor"] = json!(0.5);
    Size::<"32B">::parse(&baseless).unwrap();
    let mut respelled = published;
    let text = &mut respelled["text_config"];
    let mut rope = text["rope_scaling"].take();
    rope["rope_theta"] = text["rope_theta"].take();
    text["rope_parameters"] = rope;
    Size::<"32B">::parse(&respelled).unwrap();
}

/// A rotation the text model does not hold is refused, each case by its kind and reason.
#[test]
fn size_refuses_another_rotation() {
    use io::ErrorKind::Unsupported;
    let published = QWEN3_VL_32B.config();
    let cases: [(&[&str], Value); 2] = [
        (&["rope_scaling", "mrope_interleaved"], json!(false)),
        (
            &["rope_scaling"],
            json!({
                "rope_type": "linear", "factor": 2.0, "mrope_section": [24, 20, 20],
                "mrope_interleaved": true,
            }),
        ),
    ];
    for (path, value) in cases {
        let mut document = published.clone();
        let (key, parents) = path.split_last().unwrap();
        let parent = parents
            .iter()
            .fold(&mut document["text_config"], |part, key| &mut part[*key]);
        parent[*key] = value;
        let error = Size::<"32B">::parse(&document).map(drop).unwrap_err();
        let refusal = (error.kind(), error.to_string());
        assert_eq!(
            refusal,
            (
                Unsupported,
                "text_config.rope_scaling: the text model rotates its interleaved sections alone"
                    .into()
            ),
            "{}",
            path.join(".")
        );
    }
}
