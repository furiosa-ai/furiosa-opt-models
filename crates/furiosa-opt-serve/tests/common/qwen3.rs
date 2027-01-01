//! Pinned Qwen3 serving setup from the shared processor fixture.

use furiosa_opt_serve::ServingEngineConfig;
use serde_json::{Value, json};

pub(crate) fn config(data_parallel: u8) -> ServingEngineConfig {
    let fixtures: Value =
        serde_json::from_str(include_str!("../serving_processor_fixtures.json")).unwrap();
    let row = fixtures["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["id"] == "Qwen/Qwen3-0.6B")
        .unwrap();
    let mut model = row["serve_model"].clone();
    model["checkpoint"] = row["id"].clone();
    model["revision"] = row["revision"].clone();
    model["data_parallel"] = data_parallel.into();
    // The shared device helper replaces these validated placeholder IDs with leased devices.
    model["chips"] = json!((0..data_parallel).map(usize::from).collect::<Vec<_>>());
    serde_json::from_value(json!({
        "dp_routing_profile": "load", "models": [model],
    }))
    .expect("the pinned Qwen3 serving profile is valid")
}
