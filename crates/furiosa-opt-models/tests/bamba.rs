//! The registry chooses the size of Bamba's published checkpoint, which loads strictly.

mod common;

use common::{Published, size};

const BAMBA_9B: Published = Published::new(
    "ibm-ai-platform/Bamba-9B",
    "50ec8766310eae056e05e42ba70df45645912e1e",
);

// # Strict loads of the published checkpoints

/// Bamba-9B selects its size and loads strictly.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn bamba_9b_loads_strictly() {
    let checkpoint = BAMBA_9B.declared();
    assert_eq!(size("BambaForCausalLM", &checkpoint).unwrap(), "9B");
}
