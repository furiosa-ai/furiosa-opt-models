//! Stage-1 [`Load`](crate::checkpoint::Load) and Stage-2 [`Transfer`](crate::checkpoint::Transfer)
//! implementations for attention and feed-forward module structs.

use furiosa_opt_kernels::modules::attention::{
    Attention, Full, KeyValue, NormalizedQkv, Positioned, Projection, Unprojected,
};
use furiosa_opt_kernels::modules::feedforward::glu::Glu;
use furiosa_opt_kernels::modules::feedforward::{ExpertMlp, Mlp, Moe, Routed};

parameters! {
    Attention<Qkv, Cache, Attend, Project> {
        qkv: Qkv = "",
        cache: Cache = "",
        attend: Attend = "",
        output: Project = "",
    }
}

parameters! {
    Positioned<Proj, Position> { projection: Proj = "", positions: Position = "" }
}

parameters! {
    NormalizedQkv<Proj, QueryNorm, KeyNorm> {
        projection: Proj = "",
        query_norm: QueryNorm = "",
        key_norm: KeyNorm = "",
    }
}

parameters! {
    Projection<Query, Key, Value> {
        query: Query = "",
        key: Key = "",
        value: Value = "",
    }
}

parameters! {
    KeyValue<Write, Read> { write: Write = "", read: Read = "" }
}

parameters! {
    Full<Qkv, Attend, Project> {
        qkv: Qkv = "",
        attend: Attend = "",
        output: Project = "",
    }
}

parameters! {
    Unprojected<Qkv, Attend> { qkv: Qkv = "", attend: Attend = "" }
}

parameters! {
    Mlp<Up, Activation, Down> {
        up: Up = "",
        activation: Activation = "",
        down: Down = "",
    }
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
