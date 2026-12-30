use crate::topology::ModelTopology;
use crate::{ServeError, execution::CheckpointSnapshot};
use furiosa_opt_std::prelude::Device;
use std::num::NonZeroUsize;

use crate::placement::{
    DecoderStagePlanning, ModelGroupPlacement, ModelStagePlacement, plan_decoder_stages,
};

use super::super::batch::DecoderOutput;
use super::super::cache_layout::CacheLayout;
use super::super::decoder::{DecoderInstance, DecoderLoadPlan};
use super::instance::{DecoderGroupInstance, DecoderGroupProfile, DecoderStageInstance};

/// Physical KV cache capacity accepted for one loaded decoder group.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CacheBudget {
    pub(crate) blocks: NonZeroUsize,
    pub(crate) max_bytes: NonZeroUsize,
}

impl CacheBudget {
    /// Validate the physical block count and total HBM byte bound before device allocation.
    pub fn new(blocks: usize, max_bytes: usize) -> Result<Self, ServeError> {
        let blocks = NonZeroUsize::new(blocks)
            .ok_or_else(|| ServeError::Config("KV cache block count must be positive".into()))?;
        let max_bytes = NonZeroUsize::new(max_bytes)
            .ok_or_else(|| ServeError::Config("KV cache byte limit must be positive".into()))?;
        Ok(Self { blocks, max_bytes })
    }
}

/// A validated topology and load choice for one opaque decoder execution group.
pub struct DecoderGroupLoadPlan {
    topology: ModelTopology,
    stages: Vec<DecoderStageLoadPlan>,
    cache_budget: CacheBudget,
    keep_host: bool,
    host_kv_bytes: usize,
}

struct DecoderStageLoadPlan {
    decoder: DecoderLoadPlan,
    placement: ModelStagePlacement,
}

struct LoadedDecoderStage<M> {
    model: M,
    device: Device,
}

impl DecoderGroupLoadPlan {
    /// Resolve model support and cache limits before opening the group's devices.
    pub fn resolve(
        snapshot: &CheckpointSnapshot,
        topology: ModelTopology,
        placement: ModelGroupPlacement,
        cache_budget: CacheBudget,
        model: &crate::ModelConfig,
    ) -> Result<Self, ServeError> {
        if topology.pipeline_parallel() != 1 {
            return Err(ServeError::Unsupported(
                "the selected model profile does not support tensor or pipeline parallel execution"
                    .into(),
            ));
        }
        let output = model.decoder_output.execution_output();
        let full_model = DecoderLoadPlan::resolve(
            snapshot,
            model.decoder_options(topology.tensor_parallel()),
            output,
        )?;
        if output.is_some_and(|expected| expected != full_model.output()) {
            return Err(ServeError::Unsupported(
                "requested output differs from the registered decoder profile".into(),
            ));
        }
        let layer_count = full_model.decoder_layers().ok_or_else(|| {
            ServeError::Internal("registered decoder has no static layer count".into())
        })?;
        let stage_placement = plan_decoder_stages(
            &placement,
            topology,
            DecoderStagePlanning::Balanced { layer_count },
        )?
        .into_iter()
        .next()
        .ok_or_else(|| ServeError::Internal("single-chip decoder placement was empty".into()))?;
        let stages = vec![DecoderStageLoadPlan {
            decoder: full_model,
            placement: stage_placement,
        }];
        Ok(Self {
            topology,
            stages,
            cache_budget,
            keep_host: model.enable_sleep_mode,
            host_kv_bytes: model.host_kv_cache_bytes,
        })
    }

    /// Return the task output checked during preflight.
    pub fn output(&self) -> DecoderOutput {
        self.stages
            .last()
            .expect("a resolved decoder group has a final stage")
            .decoder
            .output()
    }

    /// Open one device per stage, load stage roots, and attach caches to one logical group.
    pub(crate) fn load(
        self,
        devices: &crate::devices::Devices,
    ) -> Result<DecoderGroupInstance, ServeError> {
        const PE_COUNT: u8 = 8;

        let mut loaded_stages: Vec<LoadedDecoderStage<_>> = Vec::with_capacity(self.stages.len());
        for stage in self.stages {
            let placement = stage.placement;
            let stage_layers = placement.layers().end() - placement.layers().start();
            if stage.decoder.decoder_layers() != Some(stage_layers) {
                return Err(ServeError::Unsupported(format!(
                    "decoder stage {} owns {stage_layers} layers, but its selected root owns {:?}",
                    placement.stage(),
                    stage.decoder.decoder_layers(),
                )));
            }
            let mut device = devices
                .open(placement.device_placement(0..PE_COUNT))
                .map_err(|error| {
                    ServeError::Device(format!(
                        "open decoder group stage {} device: {error}",
                        placement.stage()
                    ))
                })?;
            let model = stage.decoder.load_served(&mut device, self.keep_host)?;
            loaded_stages.push(LoadedDecoderStage { device, model });
        }

        let mut required_cache_bytes = 0usize;
        for stage in &loaded_stages {
            let model = &stage.model;
            let limits = model.model.spec();
            let stage_bytes = DecoderInstance::required_cache_bytes(
                limits,
                limits.chips,
                self.cache_budget.blocks.get(),
            )?;
            required_cache_bytes = required_cache_bytes
                .checked_add(stage_bytes)
                .ok_or_else(|| ServeError::Config("group KV cache size overflows".into()))?;
        }
        if required_cache_bytes > self.cache_budget.max_bytes.get() {
            return Err(ServeError::Config(format!(
                "decoder group KV cache needs {required_cache_bytes} bytes; configured limit is {}",
                self.cache_budget.max_bytes.get()
            )));
        }

        let mut stages = Vec::with_capacity(loaded_stages.len());
        for stage in loaded_stages {
            let LoadedDecoderStage { device, model } = stage;
            let decoder = DecoderInstance::from_decoder(&device, model, self.cache_budget)?;
            stages.push(DecoderStageInstance { decoder, device });
        }

        let profile = DecoderGroupProfile {
            topology: self.topology,
            decoder: stages[0].decoder.profile(),
        };
        let specs = stages
            .iter()
            .map(|stage| stage.decoder.cache_spec())
            .collect::<Vec<_>>();
        let cache_layout = CacheLayout::new(&specs, self.cache_budget.blocks.get())?;
        for (index, stage) in stages.iter_mut().enumerate() {
            cache_layout.attach_decoder(index, &mut stage.decoder)?;
        }
        let cache = cache_layout.cache;
        Ok(DecoderGroupInstance {
            stages,
            cache,
            profile,
            poisoned: false,
            draft: None,
            host_prefixes: super::offload::HostPrefixes::new(self.host_kv_bytes),
        })
    }
}
