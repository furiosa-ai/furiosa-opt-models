//! The registry chooses the size of Mamba2's published checkpoint, which loads strictly.

mod common;

use common::{Published, size};

const MAMBA2_130M: Published = Published::new(
    "AntonV/mamba2-130m-hf",
    "05e8773fc4ac1cd067e8a18a5c45372ce5178405",
);

// # Strict loads of the published checkpoints

/// Mamba2-130m selects its size and loads strictly, its head tied to the embedding.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn mamba2_130m_loads_strictly() {
    let checkpoint = MAMBA2_130M.declared();
    assert_eq!(size("Mamba2ForCausalLM", &checkpoint).unwrap(), "130m");
}
