//! The functions of a model, one module a function of `torch.nn.functional`: what each computes, not
//! how the [`kernels`](super::kernels) run it.

pub mod activation;
pub mod attention;
pub mod collective;
pub mod convolution;
pub mod elementwise;
pub mod embedding;
pub mod linear;
pub mod normalization;
pub mod quantization;
pub mod rotary;
pub mod routing;
pub mod shape;
