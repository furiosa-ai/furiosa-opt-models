//! Prepare a known next prefill while the current launch runs. This never submits cache writes.

use super::{DecoderInstance, PendingDecoderStep};
use crate::{EngineError, execution::model::decoder::batch::DecoderBatch};
use furiosa_opt_models::{decoder, host};
use furiosa_opt_std::prelude::Device;

pub(crate) struct PrefillLookahead {
    pub(crate) lease_id: u64,
    pub(crate) start: usize,
    pub(crate) tokens: Vec<u32>,
    pub(crate) keep: decoder::Keep,
}

struct Signature {
    lease: u64,
    start: usize,
    tokens: Vec<u32>,
    keep: decoder::Keep,
    adapter: Option<decoder::Adapter>,
}

#[cfg(test)]
fn signature(batch: &DecoderBatch) -> Vec<Signature> {
    batch
        .calls
        .iter()
        .map(|call| Signature {
            lease: call.lease.id(),
            start: call.input_start,
            tokens: call.token_ids.clone(),
            keep: call.keep.clone(),
            adapter: call.adapter.clone(),
        })
        .collect()
}

impl Signature {
    fn matches(&self, call: &crate::execution::model::decoder::batch::DecoderCall) -> bool {
        self.lease == call.lease.id()
            && self.start == call.input_start
            && self.tokens == call.token_ids
            && self.keep == call.keep
            && self.adapter == call.adapter
    }
}

pub(in crate::execution::model::decoder) struct PreparedPrefill {
    signature: Vec<Signature>,
    input: decoder::Input,
    metadata: decoder::Metadata,
    fenced: bool,
}

impl PreparedPrefill {
    pub(super) fn matches(&self, batch: &DecoderBatch, fenced: bool) -> bool {
        self.fenced == fenced
            && self.signature.len() == batch.calls.len()
            && self
                .signature
                .iter()
                .zip(&batch.calls)
                .all(|(signature, call)| signature.matches(call))
    }
    pub(super) fn into_inputs(self) -> (decoder::Input, decoder::Metadata) {
        (self.input, self.metadata)
    }
}

impl PendingDecoderStep {
    pub(super) async fn prepare_prefill(
        &mut self,
        instance: &mut DecoderInstance,
        device: &mut Device,
        hints: Vec<PrefillLookahead>,
    ) -> Result<Option<PreparedPrefill>, EngineError> {
        let mut hints = hints.into_iter();
        let Some(hint) = hints.next() else {
            return Ok(None);
        };
        if hints.next().is_some() {
            return Ok(None);
        }
        let Some(hint_len) = std::num::NonZeroUsize::new(hint.tokens.len()) else {
            return Ok(None);
        };
        let Some(call) = self
            .batch
            .calls
            .iter_mut()
            .find(|call| call.lease.id() == hint.lease_id)
        else {
            return Ok(None);
        };
        let next_start = call
            .input_start
            .checked_add(call.token_ids.len())
            .ok_or_else(|| EngineError::Capacity("prefill lookahead start overflows".into()))?;
        if hint.start != next_start || hint.tokens.len() > instance.profile.row_limit() {
            return Ok(None);
        }
        call.check_lifecycle()?;
        let end = hint
            .start
            .checked_add(hint.tokens.len())
            .ok_or_else(|| EngineError::Capacity("prefill lookahead overflows".into()))?;
        let ids = hint
            .tokens
            .iter()
            .map(|&token| i64::from(token))
            .collect::<Vec<_>>();
        decoder::validate_token_ids(&ids, instance.profile.vocabulary())?;
        // Current work keeps its lease pinned. Growth creates private append pages; no prefix
        // or committed position advances before the current output is checked.
        call.lease.reserve_through(end)?;
        let tables =
            instance.rows_for_tokens(&self.request_cache, call.lease.request_pages(), end)?;
        let sequence = decoder::Sequence {
            len: hint_len,
            past: hint.start,
            cache: tables
                .into_iter()
                .map(decoder::cache::Table::Paged)
                .collect(),
            position: decoder::Position::Sequential,
            mask: decoder::Mask::Causal,
            keep: if matches!(hint.keep, decoder::Keep::None) {
                decoder::Keep::Last
            } else {
                hint.keep.clone()
            },
            adapter: call.adapter.clone(),
        };
        // CPU metadata construction and token packing run before the prior completion wait.
        let metadata = instance.metadata(&[sequence])?;
        let bytes = hint
            .tokens
            .iter()
            .flat_map(|token| (*token as i32).to_le_bytes())
            .collect();
        let host = furiosa_opt_models::Tensor::<host::Storage>::from_bytes(
            bytes,
            vec![hint.tokens.len()],
            furiosa_opt_models::Dtype::I32,
        )?;
        call.check_lifecycle()?;
        let input = decoder::Input::Ids(host.to_device(device).await?);
        let metadata = metadata.to_device(device).await?;
        metrics::counter!("opt_serve_prefill_lookahead_tokens_total")
            .increment(hint.tokens.len() as u64);
        Ok(Some(PreparedPrefill {
            signature: vec![Signature {
                lease: hint.lease_id,
                start: hint.start,
                tokens: hint.tokens,
                keep: hint.keep.clone(),
                adapter: call.adapter.clone(),
            }],
            input,
            metadata,
            fenced: matches!(hint.keep, decoder::Keep::None),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{
        cache::{PagedCache, PagedPoolConfig},
        model::decoder::batch::DecoderCall,
    };
    #[test]
    fn prepared_input_identity_includes_lease_position_tokens_and_keep() {
        let cache = PagedCache::new(vec![PagedPoolConfig::new(4, 8).unwrap()]).unwrap();
        let call = DecoderCall::new(
            None,
            cache.allocate_sequence().unwrap(),
            0,
            vec![1, 2],
            decoder::Keep::None,
        );
        let mut batch = DecoderBatch::try_new(vec![call]).unwrap();
        let original = signature(&batch);
        assert!(original[0].matches(&batch.calls[0]));
        batch.calls[0].token_ids[0] = 3;
        assert!(!original[0].matches(&batch.calls[0]));
        batch.calls[0].token_ids[0] = 1;
        batch.calls[0].keep = decoder::Keep::Last;
        assert!(!original[0].matches(&batch.calls[0]));
        batch.calls[0].keep = decoder::Keep::None;
        batch.calls[0].input_start = 2;
        assert!(!original[0].matches(&batch.calls[0]));
    }
}
