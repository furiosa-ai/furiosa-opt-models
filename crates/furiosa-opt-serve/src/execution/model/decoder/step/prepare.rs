//! Validate decoder calls and prepare their paged inputs before model submission.

use super::super::super::batch::{
    DecoderBatch, DecoderProfile, decoder_input_overrides, kept_rows,
};
use super::super::DecoderInstance;
use crate::{ServeError, execution::cache::PagedCache};
use furiosa_opt_engine::decoder;
use furiosa_opt_std::prelude::Device;
use furiosa_opt_std::prelude::{Broadcast, HbmBuffer, HostBufferSlice, m};
use std::{collections::BTreeSet, io, mem::size_of};

/// Immutable row and rollback metadata derived before cache mutation.
pub(super) struct StepPlan {
    pub(super) calls: Vec<CallPlan>,
    pub(super) expected_output_rows: usize,
}

/// One validated call's append extent, output selection, and pre-reservation cache shape.
pub(super) struct CallPlan {
    extent: usize,
    kept_rows: usize,
    pub(super) page_counts: Vec<usize>,
}

impl StepPlan {
    pub(super) fn rows_per_call(&self) -> Vec<usize> {
        self.calls.iter().map(|call| call.kept_rows).collect()
    }
}

/// Validate batch ownership, append positions, context bounds, and output row counts.
pub(super) fn validate_batch(
    batch: &DecoderBatch,
    request_cache: &PagedCache,
    profile: DecoderProfile,
    keep_all_rows: bool,
) -> Result<StepPlan, ServeError> {
    if !profile.supports_input_overrides()
        && batch
            .calls
            .iter()
            .any(|call| !call.media_features.is_empty())
    {
        return Err(ServeError::Unsupported(
            "loaded decoder does not accept media feature rows".into(),
        ));
    }

    let mut lease_ids = BTreeSet::new();
    let mut total_input_rows = 0usize;
    let mut expected_output_rows = 0usize;
    let mut calls = Vec::with_capacity(batch.calls.len());
    for call in &batch.calls {
        if call.lease.cache_id() != request_cache.id() {
            return Err(ServeError::InvalidRequest(
                "decoder batch contains a lease from another cache".into(),
            ));
        }
        if !lease_ids.insert(call.lease.id()) {
            return Err(ServeError::InvalidRequest(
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
                ServeError::InvalidRequest(format!(
                    "decoder append exceeds context window {}",
                    profile.context_window()
                ))
            })?;
        total_input_rows = total_input_rows
            .checked_add(call.token_ids.len())
            .filter(|&total| total <= profile.row_limit())
            .ok_or_else(|| {
                ServeError::InvalidRequest(format!(
                    "decoder batch exceeds row limit {}",
                    profile.row_limit()
                ))
            })?;

        let selected = kept_rows(call.keep, call.token_ids.len());
        if selected == usize::MAX {
            return Err(ServeError::InvalidRequest(
                "decoder output selection is outside appended rows".into(),
            ));
        }
        let kept = if keep_all_rows {
            call.token_ids.len()
        } else {
            selected
        };
        expected_output_rows = expected_output_rows.checked_add(kept).ok_or_else(|| {
            ServeError::InvalidRequest("decoder output row count overflows".into())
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
    })
}

/// Atomically reserve each call's page-table growth for the full batch.
pub(super) fn reserve_cache(
    batch: &mut DecoderBatch,
    request_cache: &PagedCache,
    plan: &StepPlan,
) -> Result<(), ServeError> {
    let reservations = batch
        .calls
        .iter_mut()
        .zip(&plan.calls)
        .map(|(call, call_plan)| (call.lease.request_pages_mut(), call_plan.extent));
    request_cache.grow_batch_for_tokens(reservations)
}

/// Upload token rows and attach validated same-device media feature overrides.
pub(super) async fn upload_requests(
    instance: &DecoderInstance,
    device: &mut Device,
    request_cache: &PagedCache,
    batch: &DecoderBatch,
    plan: &StepPlan,
    keep_all_rows: bool,
) -> Result<Vec<decoder::Request>, ServeError> {
    let mut requests = Vec::with_capacity(batch.calls.len());
    for (call, call_plan) in batch.calls.iter().zip(&plan.calls) {
        let rows = instance.rows_for_tokens(
            request_cache,
            call.lease.request_pages(),
            call_plan.extent,
        )?;
        let mut request = upload_token_request(
            device,
            &call.token_ids,
            rows,
            call.input_start,
            if keep_all_rows {
                decoder::Keep::All
            } else {
                call.keep
            },
        )
        .await
        .map_err(|error| ServeError::Device(format!("upload decoder input: {error}")))?;
        request.overrides = decoder_input_overrides(call)?;
        requests.push(request);
    }
    Ok(requests)
}

/// Upload frontend token input with the runtime, keeping request construction local.
async fn upload_token_request(
    device: &mut Device,
    token_ids: &[u32],
    rows: Vec<Vec<u32>>,
    cached: usize,
    keep: decoder::Keep,
) -> io::Result<decoder::Request> {
    if token_ids.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a decoder request must append at least one token",
        ));
    }
    let mut bytes = Vec::with_capacity(
        token_ids
            .len()
            .checked_mul(size_of::<i32>())
            .ok_or_else(|| io::Error::other("token buffer size overflow"))?,
    );
    for token in token_ids {
        let token = i32::try_from(*token)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "token ID exceeds i32"))?;
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    let mut buffer = HbmBuffer::alloc(device, bytes.len()).map_err(io::Error::other)?;
    let destination = buffer.slice_mut(.., ..).map_err(io::Error::other)?;
    device
        .pdma
        .to_hbm([(HostBufferSlice::from(&bytes[..]), destination)])
        .await
        .map_err(io::Error::other)?;
    let tokens = decoder::Rows::<i32, m![1]>::new(&buffer, 0..token_ids.len())?;
    Ok(decoder::Request {
        rows,
        cached,
        tokens,
        keep,
        adapter: None,
        positions: None,
        mask: None,
        overrides: Vec::new(),
    })
}
