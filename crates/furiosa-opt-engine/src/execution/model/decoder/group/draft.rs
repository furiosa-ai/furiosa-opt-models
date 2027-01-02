//! A native draft model with private scratch KV. Target verification owns acceptance.

use std::sync::Arc;

use super::super::{
    DecoderInstance, DecoderLoadPlan,
    batch::{DecoderBatch, DecoderCall},
    cache_layout::CacheLayout,
};
use super::{CacheBudget, DecoderGroupInstance};
use crate::{EngineError, checkpoint::CheckpointSnapshot, execution::cache::CacheNamespace};
use furiosa_opt_models::decoder;
use furiosa_opt_std::prelude::{Device, Placement};

pub(super) struct NativeDraft {
    decoder: DecoderInstance,
    device: Option<Device>,
    cache: crate::execution::cache::PagedCache,
    mask: Option<u32>,
    snapshot: CheckpointSnapshot,
    options: decoder::Options,
    keep_host: bool,
}

pub(crate) struct ResolvedDraft {
    pub(crate) plan: DecoderLoadPlan,
    pub(crate) snapshot: CheckpointSnapshot,
    pub(crate) placement: Option<Placement>,
    pub(crate) mask: Option<u32>,
}

#[derive(Debug)]
pub(crate) enum DraftProposalError {
    Rejected(EngineError),
    Failed(EngineError),
}

impl From<EngineError> for DraftProposalError {
    fn from(error: EngineError) -> Self {
        Self::Rejected(error)
    }
}

pub(crate) async fn draft_plan(
    model: &crate::ModelConfig,
    target: &CheckpointSnapshot,
    chips: usize,
) -> Result<Option<ResolvedDraft>, EngineError> {
    let Some(crate::profiles::SpeculationConfig::DraftModel {
        checkpoint,
        revision,
        ..
    }) = &model.speculation
    else {
        return Ok(None);
    };
    let revision = revision
        .as_ref()
        .map(crate::checkpoint::CheckpointRevision::parse)
        .transpose()?;
    let snapshot = CheckpointSnapshot::resolve(checkpoint.clone(), revision).await?;
    let model = model.clone();
    let target = target.clone();
    tokio::task::spawn_blocking(move || resolve_draft_plan(&model, &target, snapshot, chips))
        .await
        .map_err(|error| EngineError::Internal(format!("draft model plan task: {error}")))?
}

fn resolve_draft_plan(
    model: &crate::ModelConfig,
    target: &CheckpointSnapshot,
    snapshot: CheckpointSnapshot,
    chips: usize,
) -> Result<Option<ResolvedDraft>, EngineError> {
    let Some(crate::profiles::SpeculationConfig::DraftModel {
        chips: requested,
        mask_token_id,
        parallel_drafting,
        ..
    }) = &model.speculation
    else {
        return Ok(None);
    };
    let options = decoder::Options::default().chips(chips).batch_invariant();
    let plan = DecoderLoadPlan::resolve(
        &snapshot,
        options,
        Some(super::super::batch::DecoderOutput::Tokens),
    )?;
    let target_plan = DecoderLoadPlan::resolve(
        target,
        model.decoder_options(chips),
        model.decoder_output.execution_output(),
    )?;
    if target_plan.output() != super::super::batch::DecoderOutput::Tokens {
        return Err(EngineError::Config(
            "speculation requires a token-output target".into(),
        ));
    }
    let sizes = |specs: &[decoder::cache::Spec]| {
        specs
            .iter()
            .map(|s| match s {
                decoder::cache::Spec::Paged { block_size, .. } => Some(*block_size),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    if sizes(&target_plan.spec().cache) != sizes(&plan.spec().cache)
        || plan.spec().window < target_plan.spec().window
    {
        return Err(EngineError::Config(
            "draft requires matching paged block sizes and at least the target window".into(),
        ));
    }
    let target_checkpoint = target.open()?;
    let target_config = &target_checkpoint.configs["config.json"];
    let target_config = target_config.get("text_config").unwrap_or(target_config);
    let checkpoint = plan.checkpoint();
    let config = &checkpoint.configs["config.json"];
    let config = config.get("text_config").unwrap_or(config);
    if target_config["vocab_size"] != config["vocab_size"] {
        return Err(EngineError::Config(
            "target and draft vocabulary sizes differ".into(),
        ));
    }
    let mask = if *parallel_drafting {
        Some(
            mask_token_id
                .or_else(|| resolve_mask(config))
                .ok_or_else(|| {
                    EngineError::Config("parallel drafting requires a configured mask token".into())
                })?,
        )
    } else {
        *mask_token_id
    };
    if let Some(mask) = mask {
        let vocab = config["vocab_size"].as_u64().unwrap_or(0);
        if u64::from(mask) >= vocab {
            return Err(EngineError::Config(
                "draft mask token lies outside vocabulary".into(),
            ));
        }
    }
    // A config's mask selects parallel drafting, as in the plugins.
    let placement = if requested.is_empty() {
        None
    } else {
        let chips = requested
            .iter()
            .map(|&chip| {
                u8::try_from(chip)
                    .map_err(|_| EngineError::Config("draft chip index exceeds u8".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Some(Placement { chips, pes: 0..8 })
    };
    Ok(Some(ResolvedDraft {
        plan,
        snapshot,
        placement,
        mask,
    }))
}

pub(crate) fn resolve_mask(config: &serde_json::Value) -> Option<u32> {
    let dflash = config
        .get("dflash_config")
        .and_then(|v| v.get("mask_token_id"));
    let value = dflash
        .or_else(|| config.get("mask_token_id").filter(|v| !v.is_null()))
        .or_else(|| {
            ["dspark_noise_token_id", "pard_token", "ptd_token_id"]
                .into_iter()
                .find_map(|name| config.get(name))
        });
    value
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
}

impl DecoderGroupInstance {
    pub(crate) fn attach_draft(
        &mut self,
        draft: ResolvedDraft,
        budget: CacheBudget,
        devices: &mut crate::devices::Devices,
        keep_host: bool,
    ) -> Result<(), EngineError> {
        let ResolvedDraft {
            plan,
            snapshot,
            placement,
            mask,
        } = draft;
        let target = self.device.placement();
        let own = match placement {
            Some(placement) if &placement != target => {
                if placement
                    .chips
                    .iter()
                    .any(|chip| target.chips.contains(chip))
                {
                    return Err(EngineError::Config(
                        "draft placement partially overlaps target".into(),
                    ));
                }
                Some(devices.open(placement)?)
            }
            _ => None,
        };
        let mut own = own;
        let device = own.as_mut().unwrap_or(&mut self.device);
        let model = plan.load_served(device, keep_host)?;
        let mut decoder = DecoderInstance::from_decoder(device, model, budget)?;
        let target_specs = self.decoder.cache_spec();
        let sizes = |specs: &[decoder::cache::Spec]| {
            specs
                .iter()
                .map(|s| match s {
                    decoder::cache::Spec::Paged { block_size, .. } => Some(*block_size),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        if sizes(target_specs) != sizes(decoder.cache_spec())
            || decoder.profile().context_window() < self.profile.decoder().context_window()
        {
            return Err(EngineError::Config(
                "draft requires matching paged block sizes and at least the target window".into(),
            ));
        }
        let layout = CacheLayout::new(decoder.cache_spec(), budget.blocks.get())?;
        layout.attach_decoder(&mut decoder)?;
        let chips = self.profile.topology().tensor_parallel();
        self.draft = Some(NativeDraft {
            decoder,
            device: own,
            cache: layout.cache,
            mask,
            snapshot,
            options: decoder::Options::default().chips(chips).batch_invariant(),
            keep_host,
        });
        Ok(())
    }
    pub(crate) async fn propose_draft(
        &mut self,
        namespace: &CacheNamespace,
        history: Arc<Vec<u32>>,
        count: usize,
        cancel: &tokio_util::sync::CancellationToken,
        deadline: Option<std::time::Instant>,
    ) -> Result<Vec<u32>, DraftProposalError> {
        let Some(draft) = &mut self.draft else {
            return Ok(Vec::new());
        };
        if count == 0 {
            return Ok(Vec::new());
        }
        let device = draft.device.as_mut().unwrap_or(&mut self.device);
        let known = history.len();
        let mut draft_inputs = Vec::new();
        draft_inputs.try_reserve_exact(count).map_err(|error| {
            EngineError::Capacity(format!("draft input allocation failed: {error}"))
        })?;
        let mut lease = if known == 0 {
            draft.cache.allocate_sequence()?
        } else {
            // Cache only target-accepted history; later proposal/mask rows stay outside this key.
            draft.cache.reserve_sequence_with_shared_history(
                namespace.clone(),
                Arc::clone(&history),
                known,
            )?
        };
        let count = count.min(
            draft
                .decoder
                .profile()
                .context_window()
                .saturating_sub(known)
                .saturating_add(1),
        );
        if let Some(mask) = draft.mask {
            draft_inputs.extend(std::iter::repeat_n(mask, count.saturating_sub(1)));
        }
        let mut proposal = Vec::new();
        proposal.try_reserve_exact(count).map_err(|error| {
            EngineError::Capacity(format!("draft proposal allocation failed: {error}"))
        })?;
        let mut input_offset = lease.committed_tokens();
        loop {
            let input_len = known
                .checked_add(draft_inputs.len())
                .ok_or_else(|| EngineError::Capacity("draft input length overflows".into()))?;
            if input_offset >= input_len {
                break;
            }
            crate::lifecycle::check_lifecycle(cancel, deadline)?;
            let start = lease.committed_tokens();
            let mut width = draft
                .decoder
                .profile()
                .row_limit()
                .min(input_len - input_offset);
            if input_offset < known {
                width = width.min(known - input_offset);
            }
            let width = if draft.decoder.profile().prompt_slots() == Some(0) {
                1
            } else {
                width
            };
            let end = input_offset + width;
            let tokens = if input_offset < known {
                history[input_offset..end].to_vec()
            } else {
                draft_inputs[input_offset - known..end - known].to_vec()
            };
            input_offset = end;
            let first = known.saturating_sub(1).saturating_sub(start).min(width);
            let keep = if start + width < known {
                decoder::Keep::None
            } else {
                decoder::Keep::Range(first..width)
            };
            let batch = DecoderBatch::try_new(vec![
                DecoderCall::new(None, lease, start, tokens, keep)
                    .with_lifecycle(cancel.clone(), deadline),
            ])
            .map_err(|e| EngineError::Internal(e.cause().to_string()))?;
            let result = match draft.decoder.run_step(device, batch, Vec::new()).await {
                Ok(result) => result,
                Err(crate::execution::model::DecoderStepError::Rejected { cause, .. }) => {
                    return Err(DraftProposalError::Rejected(cause));
                }
                Err(error @ crate::execution::model::DecoderStepError::CacheInvalidated(_))
                | Err(error @ crate::execution::model::DecoderStepError::FailedAfterAccept(_)) => {
                    return Err(DraftProposalError::Failed(EngineError::Device(format!(
                        "draft step failed after device state became uncertain: {error}"
                    ))));
                }
            };
            let (rows, sequences) = result.into_parts();
            let mut sequences = sequences.into_iter();
            let Some(sequence) = sequences.next() else {
                return Err(DraftProposalError::Failed(EngineError::Internal(
                    "draft step returned no sequence".into(),
                )));
            };
            if sequences.next().is_some() {
                return Err(DraftProposalError::Failed(EngineError::Internal(
                    "single-call draft step returned multiple sequences".into(),
                )));
            }
            lease = sequence.into_parts().1;
            if let Some(tokens) = rows.tokens() {
                proposal.extend(
                    tokens
                        .iter()
                        .map(|&t| {
                            u32::try_from(t)
                                .map_err(|_| EngineError::Device("negative draft token".into()))
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
            if input_offset == input_len && draft.mask.is_none() && proposal.len() < count {
                draft_inputs.push(
                    *proposal
                        .last()
                        .ok_or_else(|| EngineError::Device("draft returned no token".into()))?,
                );
            }
        }
        proposal.truncate(count);
        Ok(proposal)
    }
}

impl NativeDraft {
    pub(super) fn asleep(&self) -> Vec<crate::request::ResidencyTag> {
        self.decoder.asleep()
    }
    pub(super) fn reload(&mut self, target: &mut Device) -> Result<(), EngineError> {
        let device = self.device.as_mut().unwrap_or(target);
        self.decoder
            .reload(device, &self.snapshot, self.options.clone(), self.keep_host)?;
        self.cache.retire();
        self.decoder.reset_attachment();
        let layout = CacheLayout::new(self.decoder.cache_spec(), self.decoder.cache_blocks())?;
        layout.attach_decoder(&mut self.decoder)?;
        self.cache = layout.cache;
        Ok(())
    }
    pub(super) fn ready(&self) -> bool {
        self.decoder.is_ready()
    }
    pub(super) fn sleep(
        &mut self,
        tags: &[crate::request::ResidencyTag],
        level: crate::request::SleepLevel,
    ) -> Result<(), EngineError> {
        self.decoder.sleep(tags, level)
    }
    pub(super) fn wake(
        &mut self,
        target: &mut Device,
        tags: &[crate::request::ResidencyTag],
    ) -> Result<(), EngineError> {
        let device = self.device.as_mut().unwrap_or(target);
        self.decoder.wake(
            device,
            &self.snapshot,
            self.options.clone(),
            self.keep_host,
            tags,
        )?;
        if tags.is_empty() || tags.contains(&crate::request::ResidencyTag::KvCache) {
            self.cache.retire();
            self.decoder.reset_attachment();
            let layout = CacheLayout::new(self.decoder.cache_spec(), self.decoder.cache_blocks())?;
            layout.attach_decoder(&mut self.decoder)?;
            self.cache = layout.cache;
        }
        Ok(())
    }
}
