//! Sized models of upstream architectures.
//!
//! - A directory is a kind of model, and a file a `model_type`; sizes and weight formats are types.
//! - An item's `Source:` names a file of its project at the revision linked below.
//!
//! - [vLLM registry](https://github.com/vllm-project/vllm/blob/153242a314153637999eb6ebe8dd830e63433bb6/vllm/model_executor/models/registry.py)
//! - [SGLang registry](https://github.com/sgl-project/sglang/blob/81cb895b85c1ac3361bfd9a241f362b48b75301f/python/sglang/srt/models/registry.py)
//! - [SGLang generation components](https://github.com/sgl-project/sglang/blob/81cb895b85c1ac3361bfd9a241f362b48b75301f/python/sglang/multimodal_gen/runtime/models/registry.py)
//! - [vLLM-Omni models](https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/model_executor/models/registry.py)
//! - [vLLM-Omni diffusion](https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/registry.py)
//!
//! - Registered Transformers architectures use their concrete implementation at
//!   [this revision](https://github.com/huggingface/transformers/tree/f324707307757d9c0b8dac1c4462eceff911fa2f/src/transformers/models).
//! - Diffusion wiring follows
//!   [Diffusers](https://github.com/huggingface/diffusers/tree/e0118ade2f60234c41bacf40330a7e2f61108849/src/diffusers/models).

#![allow(non_camel_case_types)]
#![deny(clippy::arbitrary_source_item_ordering)]

// Declarations.
pub mod decoder;

// Sized model families.
pub mod diffusion;
pub mod encoder;
pub mod encoder_decoder;
pub mod vision_language;
