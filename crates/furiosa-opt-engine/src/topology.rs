//! Serving-engine placement degrees.

use serde::{Deserialize, Deserializer, Serialize, de::Error};
use std::{error::Error as StdError, fmt};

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

/// Invalid compiled topology.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TopologyError {
    ZeroTensorParallel,
    ZeroPipelineParallel,
    ChipCountOverflow,
}

impl fmt::Display for TopologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroTensorParallel => write!(f, "tensor-parallel degree must be positive"),
            Self::ZeroPipelineParallel => write!(f, "pipeline-parallel degree must be positive"),
            Self::ChipCountOverflow => write!(f, "TP*PP overflows the host chip-count type"),
        }
    }
}

impl StdError for TopologyError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_construction_validates_degrees_and_wire_shape() {
        let topology = ModelTopology::new(2, 3).unwrap();
        assert_eq!(topology.tensor_parallel(), 2);
        assert_eq!(topology.pipeline_parallel(), 3);
        assert_eq!(
            serde_json::to_value(topology).unwrap(),
            serde_json::json!({"tensor_parallel":2,"pipeline_parallel":3})
        );
        assert!(
            serde_json::from_value::<ModelTopology>(
                serde_json::json!({"tensor_parallel":0,"pipeline_parallel":3})
            )
            .is_err()
        );
        assert!(matches!(
            ModelTopology::new(0, 3),
            Err(TopologyError::ZeroTensorParallel)
        ));
        assert!(matches!(
            ModelTopology::new(2, 0),
            Err(TopologyError::ZeroPipelineParallel)
        ));
    }
}
