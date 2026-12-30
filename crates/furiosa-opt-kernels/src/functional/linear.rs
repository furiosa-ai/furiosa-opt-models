//! Linear projections, by how a launch holds its rows and how its weight is stored.

pub(crate) use crate::kernels::linear::{Matrix, Projected};

pub mod affine {
    pub use crate::kernels::linear::affine::{
        Bias, COLUMNS, Columns, Context, Inputs, Outputs, Weights, columns,
    };
}

pub mod argmax {
    pub use crate::kernels::linear::argmax::{
        Candidates, Selected, first, first_candidates, scatter_max,
    };
}

pub(crate) mod experts {
    pub(crate) use crate::kernels::linear::experts::{Indices, Rows, experts};
}

pub mod fp8 {
    pub(crate) use crate::kernels::linear::fp8::ChannelScaled;
    pub use crate::kernels::linear::fp8::{Scale, Vector, row};

    pub(crate) mod block {
        pub(crate) use crate::kernels::linear::fp8::block::row;
    }

    pub(crate) mod rows {
        pub(crate) use crate::kernels::linear::fp8::rows::{Rows, Weight, project_live};
    }
}

pub mod grouped {
    pub use crate::kernels::linear::grouped::{Grouped, Layout, project, project_prefix};
}

pub(crate) mod kernel {
    pub(crate) use crate::kernels::linear::kernel::{
        Result, Source, Stored, project_bands, project_groups, project_sums,
    };
}

pub mod modulation {
    pub use crate::kernels::linear::modulation::{ShiftScale, shift_scale};
}

pub mod nvfp4 {
    pub(crate) use crate::kernels::linear::nvfp4::Half;
    pub use crate::kernels::linear::nvfp4::row;

    pub(crate) mod panels {
        pub(crate) use crate::kernels::linear::nvfp4::panels::{Rows, Weight, forward};
    }

    pub(crate) mod rows {
        pub(crate) use crate::kernels::linear::nvfp4::rows::{Rows, Staged, rows};
    }
}

pub mod panels {
    pub use crate::kernels::linear::panels::FeaturePanels;
    pub(crate) use crate::kernels::linear::panels::{Count, read, write, write_heads};
}

pub(crate) mod projection {
    pub(crate) use crate::kernels::linear::projection::{Vector, project_row};
}

pub(crate) mod rows {
    pub(crate) use crate::kernels::linear::rows::{KeptOutputs, project};

    pub(crate) mod panels {
        pub(crate) use crate::kernels::linear::rows::panels::{
            PromptRows, blocked, linear_from, project_heads, swiglu,
        };
    }
}

pub mod sharded {
    pub use crate::kernels::linear::sharded::Sharded;
}

pub(crate) mod stream {
    pub(crate) use crate::kernels::linear::stream::{Columns, Held, land_columns, rank, score};
}
