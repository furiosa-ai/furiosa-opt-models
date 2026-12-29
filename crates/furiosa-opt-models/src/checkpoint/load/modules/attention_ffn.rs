//! [`Load`] implementations for attention and feed-forward module structs.

use furiosa_opt_kernels::modules::attention::{
    Attention, Full, KeyValue, NormalizedQkv, Positioned, Projection, Unprojected,
};
use furiosa_opt_kernels::modules::feedforward::glu::Glu;
use furiosa_opt_kernels::modules::feedforward::{ExpertMlp, Mlp, Moe, Routed};

use crate::Error;
use crate::checkpoint::{Load, Loader};

impl<Qkv: Load, Cache: Load, Attend: Load, Project: Load> Load
    for Attention<Qkv, Cache, Attend, Project>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(&[("output", "o_proj")], Self::build)
    }
}

impl<Proj: Load, Position: Load> Load for Positioned<Proj, Position> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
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

impl<Write: Load, Read: Load> Load for KeyValue<Write, Read> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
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

impl<Qkv: Load, Attend: Load> Load for Unprojected<Qkv, Attend> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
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

impl<Gate: Load, Activation: Load, Up: Load, Multiply: Load, Down: Load> Load
    for Glu<Gate, Activation, Up, Multiply, Down>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<R: Load, Shared: Load, Add: Load> Load for Moe<R, Shared, Add> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Router: Load, Experts: Load, Weighting: Load> Load for Routed<Router, Experts, Weighting> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Gate: Load, Activation: Load, Up: Load, Multiply: Load, Down: Load> Load
    for ExpertMlp<Gate, Activation, Up, Multiply, Down>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}
