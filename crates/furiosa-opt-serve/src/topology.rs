//! Frontend placement degrees and decoder layer planning.

use serde::{Deserialize, Deserializer, Serialize, de::Error};
use std::{error::Error as StdError, fmt, ops::Range};

/// One compiled tensor/pipeline-parallel decoder topology.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize)]
pub struct ModelTopology {
    tensor_parallel: usize,
    pipeline_parallel: usize,
}

impl<'de> Deserialize<'de> for ModelTopology {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            tensor_parallel: usize,
            pipeline_parallel: usize,
        }

        let fields = Fields::deserialize(deserializer)?;
        Self::new(fields.tensor_parallel, fields.pipeline_parallel).map_err(D::Error::custom)
    }
}

impl ModelTopology {
    /// One model replica on one chip.
    pub const SINGLE: Self = Self {
        tensor_parallel: 1,
        pipeline_parallel: 1,
    };

    /// Construct a compiled topology with positive degrees and representable chip count.
    pub const fn new(
        tensor_parallel: usize,
        pipeline_parallel: usize,
    ) -> Result<Self, TopologyError> {
        if tensor_parallel == 0 {
            return Err(TopologyError::ZeroTensorParallel);
        }
        if pipeline_parallel == 0 {
            return Err(TopologyError::ZeroPipelineParallel);
        }
        if tensor_parallel > usize::MAX / pipeline_parallel {
            return Err(TopologyError::ChipCountOverflow);
        }
        Ok(Self {
            tensor_parallel,
            pipeline_parallel,
        })
    }

    /// Tensor-parallel degree.
    pub const fn tensor_parallel(self) -> usize {
        self.tensor_parallel
    }

    /// Pipeline-parallel degree.
    pub const fn pipeline_parallel(self) -> usize {
        self.pipeline_parallel
    }

    /// Number of chips required by this topology.
    pub const fn chips(self) -> usize {
        self.tensor_parallel * self.pipeline_parallel
    }
}

/// One non-empty, half-open interval of decoder layers assigned to a pipeline stage.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct LayerRange {
    start: usize,
    end: usize,
}

impl LayerRange {
    /// Construct a non-empty half-open interval of decoder layers.
    pub fn new(start: usize, end: usize) -> Result<Self, TopologyError> {
        if start >= end {
            return Err(TopologyError::InvalidLayerRange { start, end });
        }
        Ok(Self { start, end })
    }

    /// First layer assigned to this stage.
    pub const fn start(self) -> usize {
        self.start
    }

    /// First layer after this stage's assignment.
    pub const fn end(self) -> usize {
        self.end
    }

    /// Number of layers assigned to this stage.
    pub const fn len(self) -> usize {
        self.end - self.start
    }

    /// The range accepted by slice and checkpoint APIs.
    pub fn as_range(self) -> Range<usize> {
        self.start..self.end
    }
}

/// Invalid compiled topology or decoder layer range.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TopologyError {
    ZeroTensorParallel,
    ZeroPipelineParallel,
    ChipCountOverflow,
    InvalidLayerRange { start: usize, end: usize },
}

impl fmt::Display for TopologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroTensorParallel => write!(f, "tensor-parallel degree must be positive"),
            Self::ZeroPipelineParallel => write!(f, "pipeline-parallel degree must be positive"),
            Self::ChipCountOverflow => write!(f, "TP*PP overflows the host chip-count type"),
            Self::InvalidLayerRange { start, end } => {
                write!(f, "layer range {start}..{end} is empty or reversed")
            }
        }
    }
}

impl StdError for TopologyError {}
