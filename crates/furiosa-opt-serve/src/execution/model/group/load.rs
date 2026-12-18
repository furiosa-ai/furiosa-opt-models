use crate::topology::ModelTopology;
use crate::{ServeError, execution::CheckpointSnapshot};
use furiosa_opt_engine::decoder;
use furiosa_opt_engine::Checkpoint;
use crate::engine_adapter::LoadOptions;
use furiosa_opt_std::prelude::Device;
use std::num::NonZeroUsize;

use crate::placement::{
    DecoderStagePlanning, ModelGroupPlacement, ModelStagePlacement, plan_decoder_stages,
};

use super::super::batch::DecoderOutput;
use super::super::cache_layout::CacheLayout;
use super::super::decoder::{DecoderInstance, DecoderLoadPlan};
use super::instance::{DecoderGroupInstance, DecoderGroupProfile, DecoderStageInstance};
use super::media_load::MediaEncoderLoadPlan;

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
    media_encoder: Option<MediaEncoderLoadPlan>,
    cache_budget: CacheBudget,
}

struct DecoderStageLoadPlan {
    decoder: DecoderLoadPlan,
    placement: ModelStagePlacement,
}

struct LoadedDecoderStage<M> {
    placement: ModelStagePlacement,
    device: Device,
    model: M,
}

impl DecoderGroupLoadPlan {
    /// Resolve model support and cache limits before opening the group's devices.
    pub fn resolve(
        snapshot: &CheckpointSnapshot,
        topology: ModelTopology,
        placement: ModelGroupPlacement,
        output: Option<DecoderOutput>,
        cache_budget: CacheBudget,
    ) -> Result<Self, ServeError> {
        if topology != ModelTopology::SINGLE {
            return Err(ServeError::Unsupported(
                "the selected model profile does not support tensor or pipeline parallel execution"
                    .into(),
            ));
        }
        let full_model = DecoderLoadPlan::resolve(
            snapshot,
            decoder_options(topology.tensor_parallel(), 1, output)?,
        )?;
        if output.is_some_and(|expected| expected != full_model.output()) {
            return Err(ServeError::Unsupported(
                "requested output differs from the registered decoder profile".into(),
            ));
        }
        let layer_count = full_model.decoder_layers().ok_or_else(|| {
            ServeError::Internal("registered decoder has no static layer count".into())
        })?;
        let stage_placements = if topology.pipeline_parallel() == 1 {
            plan_decoder_stages(
                &placement,
                topology,
                DecoderStagePlanning::Balanced { layer_count },
            )?
        } else {
            let layer_bytes = checkpoint_layer_bytes(full_model.checkpoint(), layer_count)?;
            plan_decoder_stages(
                &placement,
                topology,
                DecoderStagePlanning::ByLayerBytes {
                    layer_bytes: &layer_bytes,
                },
            )?
        };
        let stage_count = stage_placements.len();
        let stages = if topology.pipeline_parallel() == 1 {
            let stage_placement = stage_placements.into_iter().next().ok_or_else(|| {
                ServeError::Internal("single-stage decoder placement was empty".into())
            })?;
            vec![DecoderStageLoadPlan {
                decoder: full_model,
                placement: stage_placement,
            }]
        } else {
            let final_output = full_model.output();
            if !matches!(final_output, DecoderOutput::Tokens | DecoderOutput::Logits) {
                return Err(ServeError::Unsupported(
                    "pipeline decoders must return tokens or logits from the final stage".into(),
                ));
            }
            stage_placements
                .into_iter()
                .enumerate()
                .map(|(index, placement)| {
                    let output = if index + 1 == stage_count {
                        final_output
                    } else {
                        DecoderOutput::Hidden
                    };
                    let decoder = DecoderLoadPlan::resolve(
                        snapshot,
                        decoder_options(topology.tensor_parallel(), 1, Some(output))?
                            .layers(placement.layers().as_range()),
                    )?;
                    Ok(DecoderStageLoadPlan { decoder, placement })
                })
                .collect::<Result<Vec<_>, ServeError>>()?
        };
        Ok(Self {
            topology,
            stages,
            media_encoder: None,
            cache_budget,
        })
    }

    /// Resolve a decoder and its checkpoint's media encoder for one group-owned device.
    pub fn resolve_with_media_encoder(
        snapshot: &CheckpointSnapshot,
        topology: ModelTopology,
        placement: ModelGroupPlacement,
        output: Option<DecoderOutput>,
        cache_budget: CacheBudget,
    ) -> Result<Self, ServeError> {
        let mut plan = Self::resolve(snapshot, topology, placement, output, cache_budget)?;
        plan.media_encoder = Some(MediaEncoderLoadPlan::resolve(snapshot, topology)?);
        Ok(plan)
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
    pub fn load(self) -> Result<DecoderGroupInstance, ServeError> {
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
            let mut device =
                Device::new(placement.device_placement(0..PE_COUNT)).map_err(|error| {
                    ServeError::Device(format!(
                        "open decoder group stage {} device: {error}",
                        placement.stage()
                    ))
                })?;
            let model = stage.decoder.load_served(&mut device)?;
            loaded_stages.push(LoadedDecoderStage {
                placement,
                device,
                model,
            });
        }

        let mut required_cache_bytes = 0usize;
        for stage in &loaded_stages {
            let model = &stage.model;
            let limits = model.limits();
            let stage_bytes = DecoderInstance::required_cache_bytes(
                &limits,
                model.chips(),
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

        let stage_profiles = loaded_stages
            .iter()
            .map(|stage| {
                let model = &stage.model;
                let limits = model.limits();
                super::super::batch::DecoderProfile::new(
                    limits.window,
                    limits.rows,
                    model.output().into(),
                    model.output_width(),
                    limits.input_override_width,
                    None,
                )
            })
            .collect::<Vec<_>>();
        let profile = DecoderGroupProfile {
            topology: self.topology,
            decoder: super::super::batch::DecoderProfile::pipeline(&stage_profiles)?,
        };

        let mut media_encoder_plan = self.media_encoder;
        let mut stages = Vec::with_capacity(loaded_stages.len());
        for (index, stage) in loaded_stages.into_iter().enumerate() {
            let LoadedDecoderStage {
                placement,
                mut device,
                model,
            } = stage;
            let media_encoder = if index == 0 {
                media_encoder_plan
                    .take()
                    .map(|plan| plan.load(&mut device))
                    .transpose()?
            } else {
                None
            };
            let decoder = DecoderInstance::from_decoder(&device, model, self.cache_budget)?;
            stages.push(DecoderStageInstance {
                placement,
                decoder,
                media_encoder,
                device,
            });
        }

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
        })
    }
}

fn decoder_options(
    tensor_parallel: usize,
    pipeline_parallel: usize,
    output: Option<DecoderOutput>,
) -> Result<LoadOptions, ServeError> {
    let topology = ModelTopology::new(tensor_parallel, pipeline_parallel)
        .map_err(|error| ServeError::Config(error.to_string()))?;
    let options = LoadOptions::new().chips(topology.chips())?;
    Ok(match output {
        Some(output) => options.output(output.into()),
        None => options,
    })
}

/// Sum each checkpoint decoder layer's tensor bytes for deterministic PP placement.
fn checkpoint_layer_bytes(
    checkpoint: &Checkpoint,
    layer_count: usize,
) -> Result<Vec<usize>, ServeError> {
    let mut bytes_by_layer = vec![0usize; layer_count];
    for name in checkpoint.names() {
        let Some(layer) = checkpoint_layer_index(&name) else {
            continue;
        };
        if layer >= layer_count {
            return Err(ServeError::Config(format!(
                "checkpoint tensor {name:?} names decoder layer {layer}; registered depth is {layer_count}"
            )));
        }
        let tensor_bytes = checkpoint
            .get(&name)
            .ok_or_else(|| ServeError::Internal(format!("checkpoint lost tensor {name:?}")))?
            .data()
            .len();
        bytes_by_layer[layer] = bytes_by_layer[layer]
            .checked_add(tensor_bytes)
            .ok_or_else(|| ServeError::Config("decoder layer weight bytes overflow".into()))?;
    }
    if bytes_by_layer.contains(&0) {
        return Err(ServeError::Unsupported(
            "checkpoint does not expose non-empty safetensors for every decoder layer".into(),
        ));
    }
    Ok(bytes_by_layer)
}

fn checkpoint_layer_index(name: &str) -> Option<usize> {
    let mut components = name.split('.');
    while let Some(component) = components.next() {
        if component == "layers" {
            return components.next()?.parse().ok();
        }
    }
    None
}
