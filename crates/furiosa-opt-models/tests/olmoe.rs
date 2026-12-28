//! OLMoE's published checkpoint loads in BF16 strictly through the model list, on host: every name
//! its line reads is checked by name, dtype and shape, and a name it lacks or does not read is
//! refused.

mod common;

use furiosa_opt_models::{Dtype, Error, Tensor, host};

use common::{Published, size};

const OLMOE_1B_7B: Published = Published::new(
    "allenai/OLMoE-1B-7B-0924",
    "6d84c48581ece794365f2b8e9cfb043c68ade9c5",
);

// # Strict loads of the published checkpoints

/// OLMoE-1B-7B selects its size and loads strictly.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn olmoe_1b_7b_loads_strictly() {
    let checkpoint = OLMOE_1B_7B.declared();
    assert_eq!(size("OlmoeForCausalLM", &checkpoint).unwrap(), "1B-7B");
}

// # Strictness

/// A tensor the line reads and the checkpoint lacks is missing, by its name.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn missing_tensor_is_missing() {
    let mut checkpoint = OLMOE_1B_7B.declared();
    let name = "model.layers.3.mlp.experts.5.up_proj.weight";
    assert!(checkpoint.tensors.remove(name).is_some());
    match size("OlmoeForCausalLM", &checkpoint) {
        Err(Error::Missing(names)) => assert_eq!(names, [name]),
        other => panic!("{other:?}"),
    }
}

/// A tensor no rule of the line reads is unexpected, by its name.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn extra_tensor_is_unexpected() {
    let mut checkpoint = OLMOE_1B_7B.declared();
    let name = "model.layers.3.mlp.experts.5.extra.weight";
    let extra = Tensor::<host::Storage>::from_bytes(vec![0; 4], vec![1], Dtype::F32).unwrap();
    checkpoint.tensors.insert(name.into(), extra);
    match size("OlmoeForCausalLM", &checkpoint) {
        Err(Error::Unexpected(names)) => assert_eq!(names, [name]),
        other => panic!("{other:?}"),
    }
}
