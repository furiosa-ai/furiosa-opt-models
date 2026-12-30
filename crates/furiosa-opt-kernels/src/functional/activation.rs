//! Activation functions, each one function of one element, and the gated MLP's SwiGLU.

pub use crate::kernels::activation::{
    gelu, gelu_tanh, quick_gelu, sigmoid, silu, silu_rows, silu_time, tanh,
};

pub mod softplus {
    pub use crate::kernels::activation::softplus::softplus;
}

pub mod swiglu {
    pub(crate) use crate::kernels::activation::swiglu::swiglu;
    pub use crate::kernels::activation::swiglu::{GateUp, Intermediate};

    pub(crate) mod rows {
        pub(crate) use crate::kernels::activation::swiglu::rows::{
            swiglu, swiglu_live, swiglu_prefix,
        };
    }
}
