use super::super::batch::{DecoderOutput, DecoderProfile};
use super::super::group::CacheBudget;
use crate::{
    ServeError,
    execution::CheckpointSnapshot,
    execution::cache::{PagedCache, RequestPages},
};
use furiosa_opt_models::{Checkpoint, Tensor, decoder, host};
use furiosa_opt_std::prelude::Device;

/// A root's output kind remains fixed across its storage, host and device memories.
pub(crate) enum DecoderRoot<X> {
    Tokens(furiosa_opt_models::CausalLM<X>),
    Hidden(furiosa_opt_models::Decoder<X>),
    Scores(furiosa_opt_models::Classifier<X>),
}

impl<X> DecoderRoot<X> {
    pub(crate) fn spec(&self) -> &decoder::Spec {
        match self {
            Self::Tokens(model) => model.spec(),
            Self::Hidden(model) => model.spec(),
            Self::Scores(model) => model.spec(),
        }
    }
    pub(crate) fn adapter(
        &self,
        checkpoint: &Checkpoint,
    ) -> Result<decoder::Adapter<host::Storage>, ServeError> {
        Ok(match self {
            Self::Tokens(model) => model.adapter(checkpoint)?,
            Self::Hidden(model) => model.adapter(checkpoint)?,
            Self::Scores(model) => model.adapter(checkpoint)?,
        })
    }
    pub(crate) fn output(&self) -> DecoderOutput {
        match self {
            Self::Tokens(_) => DecoderOutput::Tokens,
            Self::Hidden(_) => DecoderOutput::Hidden,
            Self::Scores(_) => DecoderOutput::Scores,
        }
    }
}

impl DecoderRoot<host::Storage> {
    pub(crate) fn new(
        checkpoint: &Checkpoint,
        options: decoder::Options,
    ) -> Result<Self, ServeError> {
        let tokens =
            furiosa_opt_models::CausalLM::<host::Storage>::new(checkpoint, options.clone());
        if let Ok(model) = tokens {
            return Ok(Self::Tokens(model));
        }
        let scores =
            furiosa_opt_models::Classifier::<host::Storage>::new(checkpoint, options.clone());
        if let Ok(model) = scores {
            return Ok(Self::Scores(model));
        }
        let hidden = furiosa_opt_models::Decoder::<host::Storage>::new(checkpoint, options);
        hidden.map(Self::Hidden).map_err(Into::into)
    }
    pub(crate) fn selected(
        checkpoint: &Checkpoint,
        options: decoder::Options,
        output: Option<DecoderOutput>,
    ) -> Result<Self, ServeError> {
        match output {
            Some(DecoderOutput::Tokens) => Ok(Self::Tokens(furiosa_opt_models::CausalLM::new(
                checkpoint, options,
            )?)),
            Some(DecoderOutput::Hidden) => Ok(Self::Hidden(furiosa_opt_models::Decoder::new(
                checkpoint, options,
            )?)),
            Some(DecoderOutput::Scores) => Ok(Self::Scores(furiosa_opt_models::Classifier::new(
                checkpoint, options,
            )?)),
            None => Self::new(checkpoint, options),
        }
    }
    pub(crate) fn stage(&self) -> Result<DecoderRoot<host::Dram>, ServeError> {
        Ok(match self {
            Self::Tokens(model) => DecoderRoot::Tokens(model.to_host()?),
            Self::Hidden(model) => DecoderRoot::Hidden(model.to_host()?),
            Self::Scores(model) => DecoderRoot::Scores(model.to_host()?),
        })
    }
    pub(crate) fn load(
        &self,
        device: &mut Device,
    ) -> Result<DecoderRoot<furiosa_opt_models::device::Dram>, ServeError> {
        Ok(match self {
            Self::Tokens(model) => DecoderRoot::Tokens(model.to_host()?.to_device(device)?),
            Self::Hidden(model) => DecoderRoot::Hidden(model.to_host()?.to_device(device)?),
            Self::Scores(model) => DecoderRoot::Scores(model.to_host()?.to_device(device)?),
        })
    }
}

impl DecoderRoot<host::Dram> {
    pub(crate) fn place(
        &self,
        device: &mut Device,
    ) -> Result<DecoderRoot<furiosa_opt_models::device::Dram>, ServeError> {
        Ok(match self {
            Self::Tokens(model) => DecoderRoot::Tokens(model.to_device(device)?),
            Self::Hidden(model) => DecoderRoot::Hidden(model.to_device(device)?),
            Self::Scores(model) => DecoderRoot::Scores(model.to_device(device)?),
        })
    }
}

impl DecoderRoot<furiosa_opt_models::device::Dram> {
    pub(crate) fn metadata(
        &self,
        sequences: &[decoder::Sequence],
        cache: &[decoder::Cache],
    ) -> Result<decoder::Metadata<host::Dram>, ServeError> {
        Ok(match self {
            Self::Tokens(model) => model.metadata(sequences, cache)?,
            Self::Hidden(model) => model.metadata(sequences, cache)?,
            Self::Scores(model) => model.metadata(sequences, cache)?,
        })
    }
    pub(crate) fn forward(
        &self,
        device: &mut Device,
        input: &decoder::Input,
        metadata: &decoder::Metadata,
        cache: &mut [decoder::Cache],
    ) -> Result<Tensor, ServeError> {
        Ok(match self {
            Self::Tokens(model) => model.forward(device, input, metadata, cache)?,
            Self::Hidden(model) => model.forward(device, input, metadata, cache)?,
            Self::Scores(model) => model.forward(device, input, metadata, cache)?,
        })
    }
}

pub(crate) struct LoadedDecoder {
    pub(crate) model: super::residency::ResidentDecoder,
    pub(crate) vocabulary: usize,
    pub(crate) output_width: Option<usize>,
}

pub struct DecoderLoadPlan {
    checkpoint: Checkpoint,
    model: DecoderRoot<host::Storage>,
}

impl DecoderLoadPlan {
    pub fn resolve(
        snapshot: &CheckpointSnapshot,
        options: decoder::Options,
        output: Option<DecoderOutput>,
    ) -> Result<Self, ServeError> {
        let checkpoint = snapshot.open()?;
        let model = DecoderRoot::selected(&checkpoint, options, output)?;
        Ok(Self { checkpoint, model })
    }
    pub(crate) fn spec(&self) -> &decoder::Spec {
        self.model.spec()
    }
    pub fn output(&self) -> DecoderOutput {
        self.model.output()
    }
    pub(crate) fn decoder_layers(&self) -> Option<usize> {
        let config = &self.checkpoint.configs["config.json"];
        config["text_config"]["num_hidden_layers"]
            .as_u64()
            .or_else(|| config["num_hidden_layers"].as_u64())
            .and_then(|layers| usize::try_from(layers).ok())
            .filter(|layers| *layers > 0)
    }
    pub(crate) fn checkpoint(&self) -> &Checkpoint {
        &self.checkpoint
    }
    pub(crate) fn load_served(
        &self,
        device: &mut Device,
        keep_host: bool,
    ) -> Result<Box<LoadedDecoder>, ServeError> {
        let config = &self.checkpoint.configs["config.json"];
        let config = config.get("text_config").unwrap_or(config);
        let vocabulary = config["vocab_size"]
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .filter(|value| *value > 0)
            .ok_or_else(|| {
                ServeError::Unsupported("decoder checkpoint has no positive vocabulary size".into())
            })?;
        let output_width = match self.model.output() {
            DecoderOutput::Tokens => Some(1),
            DecoderOutput::Hidden => config["hidden_size"]
                .as_u64()
                .and_then(|value| usize::try_from(value).ok()),
            DecoderOutput::Scores => self.model.spec().num_labels,
        };
        Ok(Box::new(LoadedDecoder {
            model: super::residency::ResidentDecoder::load(&self.model, device, keep_host)?,
            vocabulary,
            output_width,
        }))
    }
}

pub struct DecoderInstance {
    pub(super) decoder: Box<LoadedDecoder>,
    pub(super) cache: Vec<decoder::Cache>,
    pub(super) limits: decoder::Spec,
    pub(super) profile: DecoderProfile,
    pub(super) request_cache_id: Option<u64>,
    request_pool_indexes: Vec<usize>,
    pub(super) budget: CacheBudget,
    pub(super) adapters: std::collections::BTreeMap<String, super::residency::LoadedAdapter>,
    pub(super) adapter_clock: u64,
    pub(super) prepared_prefill: Option<super::step::PreparedPrefill>,
    pub(super) request_cache: Option<PagedCache>,
}

impl DecoderInstance {
    pub(crate) fn from_decoder(
        device: &Device,
        decoder: Box<LoadedDecoder>,
        budget: CacheBudget,
    ) -> Result<Self, ServeError> {
        let limits = decoder.model.spec().clone();
        let actual_chips = usize::from(device.topology().chips);
        if limits.chips == 0 || limits.chips != actual_chips {
            return Err(ServeError::Config(format!(
                "decoder requires {} chips; device has {actual_chips}",
                limits.chips
            )));
        }
        let required = Self::required_cache_bytes(&limits, limits.chips, budget.blocks.get())?;
        if required > budget.max_bytes.get() {
            return Err(ServeError::Config(format!(
                "KV cache needs {required} bytes; configured limit is {}",
                budget.max_bytes
            )));
        }
        let cache = limits
            .cache
            .iter()
            .map(|spec| decoder::Cache::new(device, spec, budget.blocks.get()))
            .collect::<Result<Vec<_>, _>>()?;
        let profile = DecoderProfile::new(
            limits.window,
            limits.rows,
            limits.prompt_slots,
            decoder.vocabulary,
            decoder.model.output(),
            decoder.output_width,
        );
        let request_pool_indexes = (0..limits.cache.len()).collect();
        Ok(Self {
            decoder,
            cache,
            limits,
            profile,
            request_cache_id: None,
            request_pool_indexes,
            budget,
            adapters: Default::default(),
            adapter_clock: 0,
            prepared_prefill: None,
            request_cache: None,
        })
    }
    pub(crate) fn required_cache_bytes(
        limits: &decoder::Spec,
        chips: usize,
        blocks: usize,
    ) -> Result<usize, ServeError> {
        if limits.rows == 0
            || limits.window == 0
            || limits.cache.is_empty()
            || blocks == 0
            || chips == 0
        {
            return Err(ServeError::Unsupported(
                "decoder has empty limits or cache geometry".into(),
            ));
        }
        let per_chip = limits.cache.iter().try_fold(0usize, |total, spec| {
            if !matches!(spec, decoder::cache::Spec::Paged { block_size, .. } if *block_size > 0)
                || blocks > spec.capacity()
            {
                return Err(ServeError::Unsupported(
                    "decoder requires nonempty paged cache blocks within capacity".into(),
                ));
            }
            blocks
                .checked_mul(spec.entry_bytes())
                .and_then(|bytes| bytes.checked_mul(spec.layers().len()))
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or_else(|| ServeError::Config("KV cache byte geometry overflows".into()))
        })?;
        per_chip
            .checked_mul(chips)
            .ok_or_else(|| ServeError::Config("KV cache byte geometry overflows".into()))
    }
    pub const fn profile(&self) -> DecoderProfile {
        self.profile
    }
    pub(crate) fn cache_spec(&self) -> &[decoder::cache::Spec] {
        &self.limits.cache
    }
    pub(crate) fn attach_request_cache(
        &mut self,
        request_cache: &PagedCache,
        pool_indexes: Vec<usize>,
    ) -> Result<(), ServeError> {
        if self.request_cache_id.is_some() || pool_indexes.len() != self.limits.cache.len() {
            return Err(ServeError::Config(
                "invalid or repeated request cache attachment".into(),
            ));
        }
        for ((spec, cache), &group_pool) in
            self.limits.cache.iter().zip(&self.cache).zip(&pool_indexes)
        {
            let decoder::cache::Spec::Paged { block_size, .. } = spec else {
                return Err(ServeError::Unsupported(
                    "decoder requires paged caches".into(),
                ));
            };
            let (tokens, capacity) = request_cache.pool_layout(group_pool)?;
            if tokens != *block_size || capacity != cache.count() {
                return Err(ServeError::Config(
                    "request cache geometry differs from decoder cache".into(),
                ));
            }
        }
        self.request_cache_id = Some(request_cache.id());
        self.request_pool_indexes = pool_indexes;
        self.request_cache = Some(request_cache.clone());
        Ok(())
    }
    pub fn rows_for_tokens(
        &self,
        request_cache: &PagedCache,
        pages: &RequestPages,
        token_count: usize,
    ) -> Result<Vec<Vec<u32>>, ServeError> {
        if self.request_cache_id != Some(request_cache.id()) {
            return Err(ServeError::InvalidRequest(
                "request cache does not belong to loaded decoder".into(),
            ));
        }
        if token_count == 0 || token_count > self.profile.context_window() {
            return Err(ServeError::InvalidRequest(
                "decoder context extent exceeds its window".into(),
            ));
        }
        self.limits
            .cache
            .iter()
            .zip(&self.cache)
            .zip(&self.request_pool_indexes)
            .map(|((spec, cache), &pool)| {
                let decoder::cache::Spec::Paged { block_size, .. } = spec else {
                    return Err(ServeError::Unsupported(
                        "decoder requires paged caches".into(),
                    ));
                };
                let blocks =
                    request_cache.request_blocks(pages, pool, token_count.div_ceil(*block_size))?;
                if blocks.iter().any(|&block| block as usize >= cache.count()) {
                    return Err(ServeError::Capacity(
                        "request page table exceeds decoder cache capacity".into(),
                    ));
                }
                Ok(blocks)
            })
            .collect()
    }
    pub(crate) fn metadata(
        &self,
        sequences: &[decoder::Sequence],
    ) -> Result<decoder::Metadata<host::Dram>, ServeError> {
        self.decoder
            .model
            .active()?
            .metadata(sequences, &self.cache)
    }
    pub(crate) fn forward(
        &mut self,
        device: &mut Device,
        input: &decoder::Input,
        metadata: &decoder::Metadata,
    ) -> Result<Tensor, ServeError> {
        self.decoder
            .model
            .active()?
            .forward(device, input, metadata, &mut self.cache)
    }
}
