//! Convolution, its transpose and pooling, over time-major frames or images.

pub use crate::kernels::convolution::{
    Band, Bias, Coefficients, Double, DownBand, Half, Lag, Lane, Pixels, Produced, Reach, Spatial,
    Split, Temporal, Term,
};
pub(crate) use crate::kernels::convolution::{conv1d, conv1d_banded, interpolate_down};

pub mod frames {
    pub use crate::kernels::convolution::frames::{
        Blocked, Blocks, Doubled, Edge, Factor, FrameRows, Frames, Groups, LEAD, Phase, Row, Span,
        Stereo, Upsampled, Zero,
    };
    pub(crate) use crate::kernels::convolution::frames::{Pads, Scaled, Window, rows, store};
}

pub mod image {
    pub use crate::kernels::convolution::image::{
        ChannelFirst, ChannelLast, Grid, Image, Vector, patchify_channels, unpatchify_channels,
    };
}

pub(crate) mod residual {
    pub(crate) use crate::kernels::convolution::residual::{add_scaled, mean};
}

pub(crate) mod tiling {
    pub(crate) use crate::kernels::convolution::tiling::Strategy;
}

pub mod transpose {
    pub use crate::kernels::convolution::transpose::{
        Bias, Coefficients, Half, Phased, Quad, Three, UpBand,
    };
    pub(crate) use crate::kernels::convolution::transpose::{INTEGER, interpolate_up, unfold};
}
