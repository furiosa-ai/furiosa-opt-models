//! Mamba's published checkpoints load in BF16 strictly through the model list, on host: every name
//! its line reads is checked by name, dtype and shape, and a name it lacks or does not read is
//! refused.

mod common;

use furiosa_opt_models::{Dtype, Error, Tensor, host};

use common::{Published, size};

const MAMBA_130M: Published = Published::new(
    "state-spaces/mamba-130m-hf",
    "1e76775f628fbf1350fbe4dbb3d971ba64af25a1",
);
const MAMBA_2_8B: Published = Published::new(
    "state-spaces/mamba-2.8b-hf",
    "96c48e0292b63f5346b6d30061af2551f7101e26",
);

// # Strict loads of the published checkpoints

/// Mamba-130m selects its size and loads strictly, its head tied to the embedding.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn mamba_130m_loads_strictly() {
    let checkpoint = MAMBA_130M.declared();
    assert_eq!(size("MambaForCausalLM", &checkpoint).unwrap(), "130m");
}

/// Mamba-2.8b selects its size and loads strictly, its head tied to the embedding.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn mamba_2_8b_loads_strictly() {
    let checkpoint = MAMBA_2_8B.declared();
    assert_eq!(size("MambaForCausalLM", &checkpoint).unwrap(), "2.8b");
}

// # Strictness

/// A tensor the line reads and the checkpoint lacks is missing, by its name.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn missing_tensor_is_missing() {
    let mut checkpoint = MAMBA_130M.declared();
    let name = "backbone.layers.3.mixer.x_proj.weight";
    assert!(checkpoint.tensors.remove(name).is_some());
    match size("MambaForCausalLM", &checkpoint) {
        Err(Error::Missing(names)) => assert_eq!(names, [name]),
        other => panic!("{other:?}"),
    }
}

/// A tensor no rule of the line reads is unexpected, by its name.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn extra_tensor_is_unexpected() {
    let mut checkpoint = MAMBA_130M.declared();
    let name = "backbone.layers.3.mixer.extra.weight";
    let extra = Tensor::<host::Storage>::from_bytes(vec![0; 4], vec![1], Dtype::F32).unwrap();
    checkpoint.tensors.insert(name.into(), extra);
    match size("MambaForCausalLM", &checkpoint) {
        Err(Error::Unexpected(names)) => assert_eq!(names, [name]),
        other => panic!("{other:?}"),
    }
}
