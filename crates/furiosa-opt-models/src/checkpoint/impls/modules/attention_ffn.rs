//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer)
//! implementations for attention and feed-forward module structs.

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

parameters! {
    Attention<Qkv, Cache, Attend, Project> {
        qkv: Qkv = "",
        cache: Cache = "",
        attend: Attend = "",
        output: Project = "o_proj",
    }
}

parameters! {
    Positioned<Proj, Position> { projection: Proj = "", positions: Position = "" }
}

parameters! {
    NormalizedQkv<Proj, QueryNorm, KeyNorm> {
        projection: Proj = "",
        query_norm: QueryNorm = "q_norm",
        key_norm: KeyNorm = "k_norm",
    }
}

parameters! {
    Projection<Query, Key, Value> {
        query: Query = "q_proj",
        key: Key = "k_proj",
        value: Value = "v_proj",
    }
}

parameters! {
    KeyValue<Write, Read> { write: Write = "", read: Read = "" }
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

leaves! {
    Full<Qkv, Attend, Project> { qkv: Qkv, attend: Attend, output: Project }
}

parameters! {
    Unprojected<Qkv, Attend> { qkv: Qkv = "", attend: Attend = "" }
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

leaves! {
    Mlp<Up, Activation, Down> { up: Up, activation: Activation, down: Down }
}

parameters! {
    Glu<Gate, Activation, Up, Multiply, Down> {
        gate_proj: Gate,
        activation: Activation = "",
        up_proj: Up,
        multiply: Multiply = "",
        down_proj: Down,
    }
}

parameters! {
    Moe<R, Shared, Add> {
        routed: R = "",
        shared: Shared = "",
        add: Add = "",
    }
}

parameters! {
    Routed<Router, Experts, Weighting> {
        router: Router = "",
        experts: Experts = "",
        weight: Weighting = "",
    }
}

parameters! {
    ExpertMlp<Gate, Activation, Up, Multiply, Down> {
        gate: Gate = "",
        activation: Activation = "",
        up: Up = "",
        multiply: Multiply = "",
        down: Down = "",
    }
}
