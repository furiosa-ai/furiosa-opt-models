//! Linear projections, by how a launch holds its rows and how its weight is stored.

pub(crate) use crate::kernels::linear::{Matrix, Projected};

pub mod affine {
    pub use crate::kernels::linear::affine::{
        Bias, COLUMNS, Columns, Context, Inputs, Outputs, Weights, linear,
    };
}

pub mod argmax {
    pub use crate::kernels::linear::argmax::{Candidates, Selected, argmax, argmax_candidates};
}

pub(crate) mod experts {
    pub(crate) use crate::kernels::linear::experts::{Indices, Rows, linear};
}

pub mod fp8 {
    pub(crate) use crate::kernels::linear::fp8::ChannelScaled;
    pub use crate::kernels::linear::fp8::{Scale, Vector, linear};

    pub(crate) mod block {
        pub(crate) use crate::kernels::linear::fp8::block::linear;
    }

    pub(crate) mod rows {
        pub(crate) use crate::kernels::linear::fp8::rows::{Rows, Weight, linear};
    }
}

pub mod grouped {
    pub use crate::kernels::linear::grouped::{Chunk, Grouped, Layout, linear, linear_prefix};
}

pub(crate) mod kernel {
    pub(crate) use crate::kernels::linear::kernel::{
        Result, Source, Stored, linear_bands, linear_groups, linear_sums,
    };
}

pub mod modulation {
    pub use crate::kernels::linear::modulation::{Modulations, ShiftScale, shift_scale};
}

pub mod nvfp4 {
    pub(crate) use crate::kernels::linear::nvfp4::Half;
    pub use crate::kernels::linear::nvfp4::linear;

    pub(crate) mod panels {
        pub(crate) use crate::kernels::linear::nvfp4::panels::{Rows, Weight, linear};
    }

    pub(crate) mod rows {
        pub(crate) use crate::kernels::linear::nvfp4::rows::{Rows, Staged, linear};
    }
}

pub mod panels {
    pub use crate::kernels::linear::panels::FeaturePanels;
    pub(crate) use crate::kernels::linear::panels::{Count, read, write, write_heads};
}

pub(crate) mod projection {
    pub(crate) use crate::kernels::linear::projection::{Vector, linear};
}

pub(crate) mod rows {
    pub(crate) use crate::kernels::linear::rows::{KeptOutputs, linear};

    pub(crate) mod panels {
        pub(crate) use crate::kernels::linear::rows::panels::{
            PromptRows, linear, linear_blocked, linear_heads, swiglu,
        };
    }
}

pub mod sharded {
    pub use crate::kernels::linear::sharded::Sharded;
}

pub(crate) mod stream {
    pub(crate) use crate::kernels::linear::stream::{
        Columns, Held, land_columns, linear, linear_argmax,
    };
}
