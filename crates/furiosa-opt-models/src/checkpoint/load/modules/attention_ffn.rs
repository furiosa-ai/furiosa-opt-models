//! [`Load`] implementations for attention and feed-forward module structs.

use furiosa_opt_kernels::modules::attention::{Attention, Full, NormalizedQkv, Projection};
use furiosa_opt_kernels::modules::feedforward::Mlp;

use crate::Error;
use crate::checkpoint::{Load, Loader};

impl<Qkv: Load, Cache: Load, Attend: Load, Project: Load> Load
    for Attention<Qkv, Cache, Attend, Project>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(&[("output", "o_proj")], Self::build)
    }
}

impl<Proj: Load, QueryNorm: Load, KeyNorm: Load> Load for NormalizedQkv<Proj, QueryNorm, KeyNorm> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(
            &[("query_norm", "q_norm"), ("key_norm", "k_norm")],
            Self::build,
        )
    }
}

impl<Query: Load, Key: Load, Value: Load> Load for Projection<Query, Key, Value> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(
            &[("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")],
            Self::build,
        )
    }
}

impl<Qkv: Load, Attend: Load, Project: Load> Load for Full<Qkv, Attend, Project> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(
            &[("qkv", ""), ("attend", ""), ("output", "out_proj")],
            Self::build,
        )
    }
}

impl<Up: Load, Activation: Load, Down: Load> Load for Mlp<Up, Activation, Down> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(
            &[("up", "fc1"), ("activation", ""), ("down", "fc2")],
            Self::build,
        )
    }
}
