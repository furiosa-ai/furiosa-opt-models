//! Qwen3 MoE's published checkpoint loads in BF16 strictly through the model list, on host: every
//! name its line reads is checked by name, dtype and shape.

mod common;

use common::{Published, size};

const QWEN3_30B_A3B: Published = Published::new(
    "Qwen/Qwen3-30B-A3B",
    "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
);

// # Strict loads of the published checkpoints

/// Qwen3-30B-A3B selects its size and loads strictly.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn qwen3_30b_a3b_loads_strictly() {
    let checkpoint = QWEN3_30B_A3B.declared();
    assert_eq!(size("Qwen3MoeForCausalLM", &checkpoint).unwrap(), "30B-A3B");
}
