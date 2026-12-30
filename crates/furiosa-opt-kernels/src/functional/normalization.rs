//! Per-row normalization: by a root mean square, a mean and variance, or a gain the time sets.

pub(crate) use crate::kernels::normalization::{Blocked, Offset, Part, rms_norm_parts};
pub use crate::kernels::normalization::{Centered, Chunk, EPSILON, FeatureSlices, Shift, Spread};

pub mod adaptive {
    pub(crate) use crate::kernels::normalization::adaptive::{
        Banded, Feature, Half, Slices, Strips, Tile, rms_norm, store,
    };
    pub use crate::kernels::normalization::adaptive::{Shift, Strip};
}

pub mod gain {
    pub use crate::kernels::normalization::gain::Epsilon;
    pub(crate) use crate::kernels::normalization::gain::{Gain, rms_norm};
}

pub(crate) mod layer_norm {
    pub(crate) use crate::kernels::normalization::layer_norm::{EPSILON, layer_norm};
}

pub mod panels {
    pub use crate::kernels::normalization::panels::ProjectedHeads;
    pub(crate) use crate::kernels::normalization::panels::{
        Rows, apply_norm, apply_norm_blocked, apply_norm_heads,
    };
}

pub mod rms_norm {
    pub use crate::kernels::normalization::rms_norm::EPSILON;
    pub(crate) use crate::kernels::normalization::rms_norm::{Learned, SliceReduce};

    pub(crate) mod kernel {
        pub(crate) use crate::kernels::normalization::rms_norm::kernel::rms_norm_rows;
    }

    pub(crate) mod rows {
        pub(crate) use crate::kernels::normalization::rms_norm::rows::{Parts, Wholes, rms_norm};
    }

    pub(crate) mod spread {
        pub(crate) use crate::kernels::normalization::rms_norm::spread::rms_norm;
    }
}
