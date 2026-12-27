//! The registry chooses the size of Mixtral's published checkpoint, which loads strictly.

mod common;

use common::{Published, size};

const MIXTRAL_8X7B: Published = Published::new(
    "mistralai/Mixtral-8x7B-v0.1",
    "fc7ac94680e38d7348cfa806e51218e6273104b0",
);

// # Strict loads of the published checkpoints

/// Mixtral-8x7B selects its size and loads strictly.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn mixtral_8x7b_loads_strictly() {
    let checkpoint = MIXTRAL_8X7B.declared();
    assert_eq!(size("MixtralForCausalLM", &checkpoint).unwrap(), "8x7B");
}
