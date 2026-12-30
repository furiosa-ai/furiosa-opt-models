//! Activation functions, each one function of one element, and the gated MLP's SwiGLU.

pub use crate::kernels::activation::{
    gelu, new_gelu, quick_gelu, sigmoid, silu, silu_rows, silu_time, tanh,
};

pub mod softplus {
    pub use crate::kernels::activation::softplus::softplus;
}

pub mod swiglu {
    pub(crate) use crate::kernels::activation::swiglu::swiglu;
    pub use crate::kernels::activation::swiglu::{GateUp, Intermediate};

    pub(crate) mod rows {
        pub(crate) use crate::kernels::activation::swiglu::rows::{
            gate_live_rows, gate_prefix, gate_rows,
        };
    }
}
