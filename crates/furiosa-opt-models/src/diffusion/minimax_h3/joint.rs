//! The joint blocks' checkpoint tensors, packed for the device a block at a time.

use crate::checkpoint::{Checkpoint, LoadError};
use crate::diffusion::block_on;
use crate::tensor::{Dtype, Storage, Tensor};
use furiosa_opt_kernels::models::diffusion::minimax_h3::joint_v2::{
    BlockWeights, host::BlockSource,
};
use furiosa_opt_std::prelude::*;
use std::io;

const NAMES: [&str; 10] = [
    "adaln_proj.linear.weight",
    "adaln_proj.linear.bias",
    "norm1.weight",
    "norm2.weight",
    "attn.qkv_proj.weight",
    "attn.q_norm.weight",
    "attn.k_norm.weight",
    "attn.out_proj.weight",
    "mlp.fc1.weight",
    "mlp.fc2.weight",
];

/// One block's mapped tensors, in the order of [`NAMES`].
pub(super) struct Source([Tensor<Storage>; NAMES.len()]);

impl Source {
    /// The tensors of `block` below `prefix`, whose shapes the block's weight tree has checked.
    pub(super) fn new(source: &Checkpoint, prefix: &str, block: usize) -> Result<Self, LoadError> {
        let names = NAMES.map(|name| format!("{prefix}.blocks.{block}.{name}"));
        let tensors: Vec<_> = names
            .iter()
            .filter_map(|name| source.tensor(name))
            .collect();
        tensors
            .try_into()
            .map(Self)
            .map_err(|_| LoadError::missing(names.to_vec()))
    }

    pub(super) fn upload(&self, device: &mut Device) -> io::Result<BlockWeights> {
        let mut values = Vec::with_capacity(NAMES.len());
        for tensor in &self.0 {
            values.push(bf16s(tensor)?);
        }
        let [
            adaln_weight,
            adaln_bias,
            norm1,
            norm2,
            qkv,
            q_norm,
            k_norm,
            out_proj,
            fc1,
            fc2,
        ] = values[..]
        else {
            unreachable!("a slice a name")
        };
        let source = BlockSource {
            adaln_weight,
            adaln_bias,
            norm1,
            norm2,
            qkv,
            q_norm,
            k_norm,
            out_proj,
            fc1,
            fc2,
        };
        block_on(BlockWeights::upload(device, source)).map_err(io::Error::other)
    }
}

fn bf16s(tensor: &Tensor<Storage>) -> io::Result<&[bf16]> {
    let bytes = match tensor.bytes() {
        Some(bytes) if tensor.dtype() == Dtype::BF16 => bytes,
        _ => return Err(io::Error::other("a joint block takes stored BF16 tensors")),
    };
    // SAFETY: every bit pattern is a BF16, a transparent `u16`.
    match unsafe { bytes.align_to::<bf16>() } {
        ([], values, []) => Ok(values),
        _ => Err(io::Error::other("a stored BF16 tensor is not aligned")),
    }
}
