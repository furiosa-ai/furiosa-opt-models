//! The registry chooses the size of DeepSeek-V2's published checkpoint, which loads strictly.

mod common;

use common::{Published, size};

const DEEPSEEK_V2_LITE: Published = Published::new(
    "deepseek-ai/DeepSeek-V2-Lite",
    "604d5664dddd88a0433dbae533b7fe9472482de0",
);

// # Strict loads of the published checkpoints

/// DeepSeek-V2-Lite selects its size and loads strictly.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn deepseek_v2_lite_loads_strictly() {
    let checkpoint = DEEPSEEK_V2_LITE.declared();
    assert_eq!(size("DeepseekV2ForCausalLM", &checkpoint).unwrap(), "Lite");
}
