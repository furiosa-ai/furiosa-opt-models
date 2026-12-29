//! [`Load`] implementations for attention and feed-forward module structs.

use furiosa_opt_kernels::modules::attention::{
    Attention, Full, KeyValue, NormalizedQkv, Positioned, Projection, Unprojected,
};
use furiosa_opt_kernels::modules::feedforward::glu::Glu;
use furiosa_opt_kernels::modules::feedforward::{ExpertMlp, Mlp, Moe, Routed};
use furiosa_opt_kernels::modules::parallel::{Exchanged, RowParallel};
use furiosa_opt_kernels::ops::linear::Linear;
use furiosa_opt_kernels::tensor::parallel::Parallelism;
use furiosa_opt_std::prelude::{AxisName, M};

use crate::Error;
use crate::checkpoint::{Children, Load, Loader};

impl<Qkv: Load, Cache: Load, Attend: Load, Project: Load> Load
    for Attention<Qkv, Cache, Attend, Project>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.renamed(&[("output", "o_proj")], Self::build)
    }
}

impl<Proj: Load, Position: Load> Load for Positioned<Proj, Position> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Proj: Load, QueryNorm: Load, KeyNorm: Load> Load for NormalizedQkv<Proj, QueryNorm, KeyNorm> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.renamed(
            &[("query_norm", "q_norm"), ("key_norm", "k_norm")],
            Self::build,
        )
    }
}

impl<Query: Load, Key: Load, Value: Load> Load for Projection<Query, Key, Value> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.renamed(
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

/// The checkpoint segments a projection type loads under where one module serves several families.
pub(crate) trait Segments {
    /// As the output projection of a [`Full`] attention.
    const OUTPUT: &'static str;
    /// Of the up and down projections of an [`Mlp`] whose down projection it is.
    const MLP: [&'static str; 2] = ["fc1", "fc2"];
}

impl<In: AxisName, Out: AxisName, Chips: M, T> Segments for Linear<In, Out, Chips, T> {
    const OUTPUT: &'static str = "out_proj";
}

impl<L: Segments, P: Parallelism> Segments for Exchanged<L, P> {
    const OUTPUT: &'static str = L::OUTPUT;
}

impl<L, P: Parallelism> Segments for RowParallel<L, P> {
    const OUTPUT: &'static str = "o_proj";
}

impl<Qkv: Load, Attend: Load, Project: Load + Segments> Load for Full<Qkv, Attend, Project> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let qkv = children.ask(l.field("qkv", "", Qkv::load))?;
            let attend = children.ask(l.field("attend", "", Attend::load))?;
            let output = children.ask(l.field("output", Project::OUTPUT, Project::load))?;
            children
                .node(qkv.zip(attend).zip(output))
                .map(|((qkv, attend), output)| Self {
                    qkv,
                    attend,
                    output,
                })
        })
    }
}

impl<Qkv: Load, Attend: Load> Load for Unprojected<Qkv, Attend> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Up: Load, Activation: Load, Down: Load + Segments> Load for Mlp<Up, Activation, Down> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let [up, down] = Down::MLP;
            let mut children = Children::default();
            let up = children.ask(l.field("up", up, Up::load))?;
            let activation = children.ask(l.field("activation", "", Activation::load))?;
            let down = children.ask(l.field("down", down, Down::load))?;
            children
                .node(up.zip(activation).zip(down))
                .map(|((up, activation), down)| Self {
                    up,
                    activation,
                    down,
                })
        })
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
