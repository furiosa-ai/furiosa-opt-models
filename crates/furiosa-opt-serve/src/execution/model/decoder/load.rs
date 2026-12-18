use super::super::batch::{DecoderOutput, DecoderProfile};
use super::super::group::CacheBudget;
use crate::{
    ServeError,
    execution::CheckpointSnapshot,
    execution::cache::{PagedCache, RequestPages},
};
use furiosa_opt_engine::decoder;
use furiosa_opt_engine::{Checkpoint, Submission};
use furiosa_opt_std::prelude::Device;
use std::io;

/// Executable and weights loaded together for one serving group.
pub(crate) struct LoadedDecoder {
    pub(crate) model: furiosa_opt_engine::Decoder,
    pub(crate) weights: furiosa_opt_engine::Weights,
    pub(crate) output_width: Option<usize>,
}

/// One decoder registry selection resolved from a checkpoint before device construction.
pub struct DecoderLoadPlan {
    checkpoint: Checkpoint,
    options: decoder::Options,
    output: DecoderOutput,
}

impl DecoderLoadPlan {
    /// Resolve one decoder implementation, output, topology, and checkpoint compatibility.
    pub fn resolve(
        snapshot: &CheckpointSnapshot,
        options: decoder::Options,
    ) -> Result<Self, ServeError> {
        let checkpoint = snapshot.open()?;
        let config = furiosa_opt_engine::Decoder::new(&checkpoint, options.clone())?;
        let output = config.output().into();
        Ok(Self {
            checkpoint,
            options,
            output,
        })
    }

    /// Return only the checked output contract needed by the serving adapter.
    pub const fn output(&self) -> DecoderOutput {
        self.output
    }

    pub(crate) fn decoder_layers(&self) -> Option<usize> {
        self.checkpoint.config()["text_config"]["num_hidden_layers"]
            .as_u64()
            .or_else(|| self.checkpoint.config()["num_hidden_layers"].as_u64())
            .and_then(|layers| usize::try_from(layers).ok())
            .filter(|layers| *layers > 0)
    }

    pub(crate) fn checkpoint(&self) -> &Checkpoint {
        &self.checkpoint
    }

    /// Load the resolved decoder model without allocating its stage-local KV cache.
    pub(crate) fn load_served(
        &self,
        device: &mut Device,
    ) -> Result<Box<LoadedDecoder>, ServeError> {
        let model = furiosa_opt_engine::Decoder::new(&self.checkpoint, self.options.clone())?;
        let weights = model.load(device, &self.checkpoint)?;
        let config = self.checkpoint.config();
        let config = config.get("text_config").unwrap_or(config);
        let output_width = match model.output() {
            decoder::Output::Tokens => Some(1),
            decoder::Output::Hidden => config["hidden_size"].as_u64(),
            decoder::Output::Scores => config["num_labels"].as_u64(),
        }
        .and_then(|width| usize::try_from(width).ok());
        let decoder = Box::new(LoadedDecoder {
            model,
            weights,
            output_width,
        });
        if DecoderOutput::from(decoder.model.output()) != self.output {
            return Err(ServeError::Unsupported(
                "registered class output differs from the loaded decoder".into(),
            ));
        }
        Ok(decoder)
    }
}

/// A loaded decoder plus its physical HBM KV cache; it owns no queue or scheduling policy.
pub struct DecoderInstance {
    decoder: Box<LoadedDecoder>,
    cache: decoder::Cache,
    limits: decoder::Limits,
    pub(super) profile: DecoderProfile,
    request_cache_id: Option<u64>,
    /// Each physical stage pool's corresponding pool in the group's logical page cache.
    request_pool_indexes: Vec<usize>,
    pub(super) request_cache: Option<PagedCache>,
}

impl DecoderInstance {
    /// Attach engine-owned cache storage to a type-erased decoder implementation.
    pub(crate) fn from_decoder(
        device: &Device,
        decoder: Box<LoadedDecoder>,
        budget: CacheBudget,
    ) -> Result<Self, ServeError> {
        let required_chips = decoder.model.chips();
        let actual_chips = usize::from(device.topology().chips);
        if required_chips == 0 || required_chips != actual_chips {
            return Err(ServeError::Config(format!(
                "decoder requires {required_chips} chips; device has {actual_chips}"
            )));
        }
        let limits = decoder.model.limits();
        let required = Self::required_cache_bytes(&limits, required_chips, budget.blocks.get())?;
        if required > budget.max_bytes.get() {
            return Err(ServeError::Config(format!(
                "KV cache needs {required} bytes; configured limit is {}",
                budget.max_bytes.get()
            )));
        }
        let cache = decoder::Cache::new(device, &limits.cache, budget.blocks.get())
            .map_err(|error| ServeError::Device(format!("allocate KV cache: {error}")))?;
        let profile = DecoderProfile::new(
            limits.window,
            limits.rows,
            decoder.model.output().into(),
            decoder.output_width,
            None,
            None,
        );
        let request_pool_indexes = (0..limits.cache.pools.len()).collect();
        Ok(Self {
            decoder,
            cache,
            limits,
            profile,
            request_cache_id: None,
            request_pool_indexes,
            request_cache: None,
        })
    }

    /// Return one decoder stage's physical cache bytes without allocating HBM.
    pub(crate) fn required_cache_bytes(
        limits: &decoder::Limits,
        chips: usize,
        blocks: usize,
    ) -> Result<usize, ServeError> {
        if limits.rows == 0 || limits.window == 0 {
            return Err(ServeError::Unsupported(
                "decoder exposes zero row or context limit".into(),
            ));
        }
        if limits.cache.groups.is_empty()
            || limits
                .cache
                .groups
                .iter()
                .any(|group| !matches!(group.kind, decoder::Kind::Paged { .. }))
        {
            return Err(ServeError::Unsupported(
                "generic decoder instance requires Paged cache groups".into(),
            ));
        }
        if limits.cache.pools.is_empty()
            || limits
                .cache
                .pools
                .iter()
                .any(|pool| pool.block == 0 || pool.bytes == 0)
        {
            return Err(ServeError::Unsupported(
                "decoder exposes an empty KV cache pool".into(),
            ));
        }
        if blocks == 0 || chips == 0 {
            return Err(ServeError::Config(
                "cache blocks and chips must be positive".into(),
            ));
        }
        let invalid = || ServeError::Config("invalid or overflowing KV cache geometry".into());
        let per_chip = limits
            .cache
            .groups
            .iter()
            .try_fold(0usize, |total, group| {
                let pool = limits.cache.pools.get(group.pool).ok_or_else(invalid)?;
                if group.layers.is_empty() || pool.bytes % pool.block != 0 {
                    return Err(invalid());
                }
                let layer = blocks
                    .checked_mul(pool.bytes)
                    .filter(|&bytes| bytes <= 1 << 31)
                    .ok_or_else(invalid)?;
                layer
                    .checked_mul(group.layers.len())
                    .and_then(|bytes| total.checked_add(bytes))
                    .ok_or_else(invalid)
            })?;
        per_chip.checked_mul(chips).ok_or_else(invalid)
    }

    /// Return stable serving capabilities without exposing model-specific cache structures.
    pub const fn profile(&self) -> DecoderProfile {
        self.profile
    }

    /// Physical cache geometry used to bind this decoder into its model group's page cache.
    pub(crate) fn cache_spec(&self) -> &decoder::CacheSpec {
        &self.limits.cache
    }

    /// Bind this stage's physical pools to one group's logical page cache.
    ///
    /// Every local pool maps to one logical pool with matching token geometry and capacity. A
    /// group can therefore allocate one sequence lease across all stages while each stage keeps
    /// its own device-local HBM cache and block stride.
    pub(crate) fn attach_request_cache(
        &mut self,
        request_cache: &PagedCache,
        pool_indexes: Vec<usize>,
    ) -> Result<(), ServeError> {
        if self.request_cache_id.is_some() {
            return Err(ServeError::Config(
                "decoder request cache has already been attached".into(),
            ));
        }
        if pool_indexes.len() != self.limits.cache.pools.len() {
            return Err(ServeError::Config(format!(
                "stage maps {} request pools for {} physical cache pools",
                pool_indexes.len(),
                self.limits.cache.pools.len()
            )));
        }
        for (local, &group_pool) in self.limits.cache.pools.iter().zip(&pool_indexes) {
            let (block_tokens, capacity) = request_cache.pool_layout(group_pool)?;
            if block_tokens != local.block || capacity != self.cache.blocks() {
                return Err(ServeError::Config(format!(
                    "stage cache pool geometry ({}, {}) differs from group pool ({block_tokens}, {capacity})",
                    local.block,
                    self.cache.blocks()
                )));
            }
        }
        self.request_cache_id = Some(request_cache.id());
        self.request_pool_indexes = pool_indexes;
        self.request_cache = Some(request_cache.clone());
        Ok(())
    }

    /// Build decoder group row tables from pages owned by this decoder's request cache.
    ///
    /// The context extent must be nonzero and fit the decoder window; cache and page ownership
    /// are checked before block IDs cross into the decoder request.
    pub fn rows_for_tokens(
        &self,
        request_cache: &PagedCache,
        pages: &RequestPages,
        token_count: usize,
    ) -> Result<Vec<Vec<u32>>, ServeError> {
        if self.request_cache_id != Some(request_cache.id()) {
            return Err(ServeError::InvalidRequest(
                "request cache does not belong to the loaded decoder".into(),
            ));
        }
        if token_count == 0 || token_count > self.profile.context_window() {
            return Err(ServeError::InvalidRequest(format!(
                "decoder context extent {token_count} is outside 1..={}",
                self.profile.context_window()
            )));
        }
        self.limits
            .cache
            .groups
            .iter()
            .map(|group| {
                let pool = self.limits.cache.pools.get(group.pool).ok_or_else(|| {
                    ServeError::Internal("cache group references an unknown pool".into())
                })?;
                let request_pool = self
                    .request_pool_indexes
                    .get(group.pool)
                    .copied()
                    .ok_or_else(|| {
                        ServeError::Internal(
                            "decoder cache pool has no group request-pool mapping".into(),
                        )
                    })?;
                let required = token_count.div_ceil(pool.block);
                let blocks = request_cache.request_blocks(pages, request_pool, required)?;
                if blocks
                    .iter()
                    .any(|block| *block as usize >= self.cache.blocks())
                {
                    return Err(ServeError::Capacity(
                        "request page table cannot hold the decoder context".into(),
                    ));
                }
                Ok(blocks)
            })
            .collect()
    }

    /// Submit one pipeline stage with an optional activation from the preceding stage.
    pub async fn forward_stage_tracked(
        &self,
        device: &mut Device,
        requests: &[decoder::Request],
        adapters: &[Option<&decoder::Adapter>],
        input: crate::execution::model::decoder::StageInput<'_>,
    ) -> io::Result<Submission<decoder::HbmTensor>> {
        if let crate::execution::model::decoder::StageInput::Activations(activations) = &input {
            validate_stage_activations(
                activations,
                requests,
                self.profile.stage_input_width(),
                self.profile.row_limit(),
            )?;
        }
        match input {
            crate::execution::model::decoder::StageInput::Tokens => {
                self.decoder
                    .model
                    .forward_tracked(
                        device,
                        &self.decoder.weights,
                        &self.cache,
                        requests,
                        adapters,
                    )
                    .await
            }
            crate::execution::model::decoder::StageInput::Activations(_) => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "the selected furiosa-opt-serve profile has no activation-input stage adapter",
            )),
        }
    }
}

/// Validate a previous stage's complete BF16 row output before passing it to a decoder stage.
fn validate_stage_activations(
    activations: &decoder::HbmTensor,
    requests: &[decoder::Request],
    hidden_width: Option<usize>,
    row_capacity: usize,
) -> io::Result<()> {
    let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
    let Some(hidden_width) = hidden_width else {
        return Err(invalid(
            "decoder stage does not declare an activation width",
        ));
    };
    if activations.dtype
        != furiosa_opt_models::tensor::memory::dtype::<furiosa_opt_std::prelude::bf16>()?
    {
        return Err(invalid("pipeline activation input must use BF16"));
    }
    if activations.shape.len() != 2
        || activations.shape[1] != hidden_width
        || activations.shape[0] > row_capacity
    {
        return Err(invalid(
            "pipeline activation input must match the decoder's [rows, hidden] width",
        ));
    }
    let expected_rows = requests
        .iter()
        .try_fold(0usize, |rows, request| {
            rows.checked_add(request.tokens.len())
        })
        .ok_or_else(|| invalid("pipeline activation row count overflows"))?;
    if activations.shape[0] != expected_rows || expected_rows == 0 {
        return Err(invalid(
            "pipeline activation rows must match every input token row",
        ));
    }
    let expected_bytes = expected_rows
        .checked_mul(hidden_width)
        .and_then(|elements| elements.checked_mul(size_of::<furiosa_opt_std::prelude::bf16>()))
        .ok_or_else(|| invalid("pipeline activation size overflows"))?;
    if activations.buffer.size() != expected_bytes {
        return Err(invalid(
            "pipeline activation shape does not match its HBM buffer",
        ));
    }
    Ok(())
}
