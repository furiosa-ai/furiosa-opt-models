use crate::topology::ModelTopology;
use crate::{ServeError, checkpoint::CheckpointSnapshot};
use furiosa_opt_std::prelude::Placement;
use std::num::NonZeroUsize;

use crate::placement::ModelGroupPlacement;

use super::super::batch::DecoderOutput;
use super::super::cache_layout::CacheLayout;
use super::super::{DecoderInstance, DecoderLoadPlan};
use super::instance::{DecoderGroupInstance, DecoderGroupProfile};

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
    decoder: DecoderLoadPlan,
    placement: ModelGroupPlacement,
    cache_budget: CacheBudget,
    keep_host: bool,
    host_kv_bytes: usize,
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
        Ok(Self {
            topology,
            decoder: full_model,
            placement,
            cache_budget,
            keep_host: model.enable_sleep_mode,
            host_kv_bytes: model.host_kv_cache_bytes,
        })
    }

    /// Return the task output checked during preflight.
    pub fn output(&self) -> DecoderOutput {
        self.decoder.output()
    }

    /// Load one native root and bind its physical caches to logical request pages.
    pub(crate) fn load(
        self,
        devices: &crate::devices::Devices,
    ) -> Result<DecoderGroupInstance, ServeError> {
        let mut device = devices
            .open(Placement {
                chips: self.placement.chips().to_vec(),
                pes: 0..8,
            })
            .map_err(|error| ServeError::Device(format!("open decoder group device: {error}")))?;
        let model = self.decoder.load_served(&mut device, self.keep_host)?;
        let limits = model.model.spec();
        let required = DecoderInstance::required_cache_bytes(
            limits,
            limits.chips,
            self.cache_budget.blocks.get(),
        )?;
        if required > self.cache_budget.max_bytes.get() {
            return Err(ServeError::Config(format!(
                "decoder group KV cache needs {required} bytes; configured limit is {}",
                self.cache_budget.max_bytes.get(),
            )));
        }
        let mut decoder = DecoderInstance::from_decoder(&device, model, self.cache_budget)?;
        let profile = DecoderGroupProfile {
            topology: self.topology,
            decoder: decoder.profile(),
        };
        let layout = CacheLayout::new(decoder.cache_spec(), self.cache_budget.blocks.get())?;
        layout.attach_decoder(&mut decoder)?;
        Ok(DecoderGroupInstance {
            decoder,
            draft: None,
            device,
            cache: layout.cache,
            profile,
            poisoned: false,
            host_prefixes: super::offload::HostPrefixes::new(self.host_kv_bytes),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_parallelism_is_refused_before_checkpoint_loading() {
        let directory = tempfile::tempdir().unwrap();
        let snapshot = CheckpointSnapshot::resolve(directory.path(), None).unwrap();
        let model: crate::ModelConfig = serde_json::from_value(serde_json::json!({
            "alias": "fixture", "checkpoint": directory.path(),
            "pipeline_parallel": 2, "chips": [0, 1],
        }))
        .unwrap();
        assert!(
            matches!(model.resolve_placement(), Err(ServeError::Unsupported(message))
            if message == "decoder pipeline parallelism is unsupported by the native model API")
        );
        // Configuration rejects PP first; exercise the loader's independent guard directly.
        let placement = crate::placement::ModelPlacement::decoder(
            ModelTopology::new(model.tensor_parallel, model.pipeline_parallel).unwrap(),
            vec![
                model
                    .chips
                    .iter()
                    .copied()
                    .map(u8::try_from)
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap(),
            ],
            &model.alias,
        )
        .unwrap();
        let result = DecoderGroupLoadPlan::resolve(
            &snapshot,
            placement.decoder_topology().unwrap(),
            placement.decoder_group(0).unwrap().clone(),
            CacheBudget::new(1, 1).unwrap(),
            &model,
        );
        assert!(matches!(result, Err(ServeError::Unsupported(message))
            if message == "the selected model profile does not support tensor or pipeline parallel execution"));
    }
}
