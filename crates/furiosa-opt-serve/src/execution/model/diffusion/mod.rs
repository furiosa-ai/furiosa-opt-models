//! Native diffusion execution, organized by the pipeline architecture.

mod minimax_h3;

pub(crate) use minimax_h3::{
    H3LatentLayout, H3PipelineInstance, H3PipelineLoadPlan, TeaCacheState,
};
