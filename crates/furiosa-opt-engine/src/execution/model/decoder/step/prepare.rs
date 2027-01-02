//! Validate decoder calls and prepare their paged inputs before model submission.

use super::super::DecoderInstance;
use super::super::batch::{DecoderBatch, DecoderProfile, kept_rows};
use crate::{EngineError, execution::cache::PagedCache};
use furiosa_opt_models::decoder;
use furiosa_opt_models::{Dtype, Tensor, host};
use furiosa_opt_std::prelude::Device;
use std::{collections::BTreeSet, mem::size_of};

/// Immutable row and rollback metadata derived before cache mutation.
pub(super) struct StepPlan {
    pub(super) calls: Vec<CallPlan>,
    pub(super) expected_output_rows: usize,
    pub(super) fence_call: Option<usize>,
}

/// One validated call's append extent, output selection, and pre-reservation cache shape.
pub(super) struct CallPlan {
    extent: usize,
    kept_rows: usize,
    pub(super) page_counts: Vec<usize>,
}

impl StepPlan {
    pub(super) fn fence_empty(&mut self) {
        self.fence_call = Some(self.calls.len() - 1);
        self.expected_output_rows = 1;
    }
    pub(super) fn logical_rows(&self) -> usize {
        self.calls.iter().map(|c| c.kept_rows).sum()
    }

    pub(super) fn rows_per_call(&self) -> Vec<usize> {
        self.calls.iter().map(|call| call.kept_rows).collect()
    }
}

/// Validate batch ownership, append positions, context bounds, and output row counts.
pub(super) fn validate_batch(
    batch: &DecoderBatch,
    request_cache: &PagedCache,
    profile: DecoderProfile,
) -> Result<StepPlan, EngineError> {
    let prompts = batch
        .calls
        .iter()
        .filter(|call| call.token_ids.len() > 1)
        .count();
    if profile.prompt_slots().is_some_and(|slots| prompts > slots) {
        return Err(EngineError::InvalidRequest(format!(
            "decoder batch exceeds prompt slots {:?}",
            profile.prompt_slots()
        )));
    }
    for call in &batch.calls {
        if call.verify_drafts && profile.output() != super::super::batch::DecoderOutput::Tokens {
            return Err(EngineError::InvalidRequest(
                "speculative verification requires token output".into(),
            ));
        }
        call.check_lifecycle()?;
        let ids = call
            .token_ids
            .iter()
            .map(|&id| i64::from(id))
            .collect::<Vec<_>>();
        decoder::validate_token_ids(&ids, profile.vocabulary())?;
    }

    let mut lease_ids = BTreeSet::new();
    let mut total_input_rows = 0usize;
    let mut expected_output_rows = 0usize;
    let mut calls = Vec::with_capacity(batch.calls.len());
    for call in &batch.calls {
        if !call.lease.belongs_to(request_cache) {
            return Err(EngineError::InvalidRequest(
                "decoder batch contains a lease from another cache".into(),
            ));
        }
        if !lease_ids.insert(call.lease.id()) {
            return Err(EngineError::InvalidRequest(
                "decoder batch contains a sequence lease more than once".into(),
            ));
        }
        call.lease
            .validate_append(call.input_start, &call.token_ids)?;

        let extent = call
            .input_start
            .checked_add(call.token_ids.len())
            .filter(|&extent| extent <= profile.context_window())
            .ok_or_else(|| {
                EngineError::InvalidRequest(format!(
                    "decoder append exceeds context window {}",
                    profile.context_window()
                ))
            })?;
        total_input_rows = total_input_rows
            .checked_add(call.token_ids.len())
            .filter(|&total| total <= profile.row_limit())
            .ok_or_else(|| {
                EngineError::InvalidRequest(format!(
                    "decoder batch exceeds row limit {}",
                    profile.row_limit()
                ))
            })?;

        let kept = kept_rows(call.keep.clone(), call.token_ids.len())?;
        expected_output_rows = expected_output_rows.checked_add(kept).ok_or_else(|| {
            EngineError::InvalidRequest("decoder output row count overflows".into())
        })?;
        calls.push(CallPlan {
            extent,
            kept_rows: kept,
            page_counts: call.lease.page_counts(),
        });
    }

    Ok(StepPlan {
        calls,
        expected_output_rows,
        fence_call: None,
    })
}

/// Atomically reserve each call's page-table growth for the full batch.
pub(super) fn reserve_cache(
    batch: &mut DecoderBatch,
    request_cache: &PagedCache,
    plan: &StepPlan,
) -> Result<(), EngineError> {
    let reservations = batch
        .calls
        .iter_mut()
        .zip(&plan.calls)
        .map(|(call, call_plan)| (call.lease.request_pages_mut(), call_plan.extent));
    request_cache.grow_batch_for_tokens(reservations)
}

/// Pack call metadata and upload one flat token operand after all host checks pass.
pub(super) async fn upload_requests(
    instance: &DecoderInstance,
    device: &mut Device,
    request_cache: &PagedCache,
    batch: &DecoderBatch,
    plan: &StepPlan,
) -> Result<(decoder::Input, decoder::Metadata), EngineError> {
    let sequences = batch
        .calls
        .iter()
        .zip(&plan.calls)
        .enumerate()
        .map(|(index, (call, call_plan))| {
            let rows = instance.rows_for_tokens(
                request_cache,
                call.lease.request_pages(),
                call_plan.extent,
            )?;
            let len = std::num::NonZeroUsize::new(call.token_ids.len()).ok_or_else(|| {
                EngineError::Internal("decoder batch contains an empty token call".into())
            })?;
            Ok(decoder::Sequence {
                len,
                past: call.input_start,
                cache: rows.into_iter().map(decoder::cache::Table::Paged).collect(),
                position: decoder::Position::Sequential,
                mask: decoder::Mask::Causal,
                keep: if plan.fence_call == Some(index) {
                    decoder::Keep::Last
                } else {
                    call.keep.clone()
                },
                adapter: call.adapter.clone(),
            })
        })
        .collect::<Result<Vec<_>, EngineError>>()?;
    let metadata = instance.metadata(&sequences)?;
    let ids = batch
        .calls
        .iter()
        .flat_map(|call| call.token_ids.iter().copied())
        .collect::<Vec<_>>();
    let mut bytes = Vec::with_capacity(
        ids.len()
            .checked_mul(size_of::<i32>())
            .ok_or_else(|| EngineError::Capacity("token buffer size overflows".into()))?,
    );
    for id in &ids {
        bytes.extend_from_slice(&(*id as i32).to_le_bytes());
    }
    let host = Tensor::<host::Storage>::from_bytes(bytes, vec![ids.len()], Dtype::I32)?;
    for call in &batch.calls {
        call.check_lifecycle()?;
    }
    let tokens = host.to_device(device).await?;
    let metadata = metadata.to_device(device).await?;
    Ok((decoder::Input::Ids(tokens), metadata))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{
        cache::PagedPoolConfig,
        model::decoder::batch::{DecoderCall, DecoderOutput},
    };

    fn cache_and_batch(tokens: &[&[u32]]) -> (PagedCache, DecoderBatch) {
        let cache = PagedCache::new(vec![PagedPoolConfig::new(4, 8).unwrap()]).unwrap();
        let calls = tokens
            .iter()
            .map(|tokens| {
                DecoderCall::new(
                    None,
                    cache.allocate_sequence().unwrap(),
                    0,
                    tokens.to_vec(),
                    decoder::Keep::Last,
                )
            })
            .collect();
        (cache, DecoderBatch::try_new(calls).unwrap())
    }

    #[test]
    fn prompt_slot_overflow_is_rejected_before_cache_growth() {
        let (cache, batch) = cache_and_batch(&[&[1, 2], &[2, 3]]);
        let profile = DecoderProfile::new(64, 16, Some(1), 4, DecoderOutput::Tokens, Some(1));
        assert!(matches!(
            validate_batch(&batch, &cache, profile),
            Err(EngineError::InvalidRequest(_))
        ));
        assert_eq!(cache.available(0).unwrap(), 8);
    }

    #[test]
    fn vocabulary_boundary_is_checked_before_cache_growth() {
        let profile = DecoderProfile::new(64, 16, Some(1), 4, DecoderOutput::Tokens, Some(1));
        let (cache, valid) = cache_and_batch(&[&[3]]);
        assert!(validate_batch(&valid, &cache, profile).is_ok());
        let (cache, invalid) = cache_and_batch(&[&[4]]);
        assert!(matches!(
            validate_batch(&invalid, &cache, profile),
            Err(EngineError::InvalidRequest(_))
        ));
        assert_eq!(cache.available(0).unwrap(), 8);
    }

    #[test]
    fn speculative_verification_requires_token_output() {
        let cache = PagedCache::new(vec![PagedPoolConfig::new(4, 8).unwrap()]).unwrap();
        let call = DecoderCall::new(
            None,
            cache.allocate_sequence().unwrap(),
            0,
            vec![1, 2],
            decoder::Keep::All,
        )
        .verifying();
        let batch = DecoderBatch::try_new(vec![call]).unwrap();
        let profile = DecoderProfile::new(64, 16, Some(1), 4, DecoderOutput::Hidden, Some(4));
        assert!(matches!(
            validate_batch(&batch, &cache, profile),
            Err(EngineError::InvalidRequest(_))
        ));
        assert_eq!(cache.available(0).unwrap(), 8);
    }
}
