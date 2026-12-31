//! Bounded mutation journal and snapshots for the native decoder prefix cache.
//!
//! The PrefixIndex remains the source of truth; this module retains only event
//! batches needed for ordered replay between authoritative snapshots.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use uuid::Uuid;

use super::{CacheNamespace, PrefixIndex, ServeError};

const RETAINED_EVENT_BATCHES: usize = 10_000;

/// One live cache page as represented by the native prefix index.
///
/// `block_id` is an opaque event identity. Router integrations hash the token IDs
/// with their own request-side algorithm; they must preserve this ID only for
/// store/remove pairing and the parent chain.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PrefixEventBlock {
    pub(crate) block_id: u64,
    pub(crate) parent_block_id: Option<u64>,
    pub(crate) namespace: CacheNamespace,
    pub(crate) token_ids: Vec<u32>,
    pub(crate) block_size: usize,
}

/// A mutation in the cache's exact live prefix residency.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum PrefixCacheEvent {
    BlockStored(PrefixEventBlock),
    BlockRemoved {
        block_id: u64,
        namespace: CacheNamespace,
    },
    AllBlocksCleared,
}

/// Ordered cache mutations. A sequence number identifies one complete batch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PrefixEventBatch {
    pub(crate) sequence: u64,
    pub(crate) events: Vec<PrefixCacheEvent>,
}

/// Current PrefixIndex residency and the sequence cut observed under its lock.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PrefixEventSnapshot {
    pub(crate) publisher_id: [u8; 16],
    pub(crate) data_parallel_rank: u32,
    pub(crate) sequence_cut: Option<u64>,
    pub(crate) block_size: Option<usize>,
    pub(crate) blocks: Vec<PrefixEventBlock>,
}

/// Replay is available only when every event after `after_sequence` is retained.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum PrefixEventReplay {
    Available(Vec<PrefixEventBatch>),
    SnapshotRequired {
        oldest_sequence: Option<u64>,
        latest_sequence: Option<u64>,
    },
}

#[derive(Debug)]
struct JournalState {
    next_sequence: u64,
    batches: VecDeque<PrefixEventBatch>,
}

/// Framework-neutral event cursor for one furiosa-opt-serve data-parallel group.
///
/// The event journal is only a bounded replay buffer. The authoritative snapshot
/// is rebuilt from the PrefixIndex under `PagedCacheInner`'s mutex, so it does not
/// duplicate cache residency in a second index.
#[derive(Debug)]
pub(crate) struct PrefixEventJournal {
    publisher_id: [u8; 16],
    data_parallel_rank: u32,
    state: Mutex<JournalState>,
}

impl PrefixEventJournal {
    pub(crate) fn new(data_parallel_rank: u32) -> Arc<Self> {
        Arc::new(Self {
            publisher_id: *Uuid::new_v4().as_bytes(),
            data_parallel_rank,
            state: Mutex::new(JournalState {
                next_sequence: 0,
                batches: VecDeque::new(),
            }),
        })
    }

    pub(super) fn record(&self, events: Vec<PrefixCacheEvent>) -> Result<(), ServeError> {
        if events.is_empty() {
            return Ok(());
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sequence = state.next_sequence;
        state.next_sequence = sequence
            .checked_add(1)
            .ok_or_else(|| ServeError::Internal("prefix-event sequence exhausted".into()))?;
        state
            .batches
            .push_back(PrefixEventBatch { sequence, events });
        if state.batches.len() > RETAINED_EVENT_BATCHES {
            state.batches.pop_front();
        }
        Ok(())
    }

    pub(super) fn snapshot(&self, index: Option<&PrefixIndex>) -> PrefixEventSnapshot {
        // The caller holds the cache mutex while collecting this projection. Read the index
        // before taking the journal lock to keep the cache -> journal order used by mutations.
        let blocks = index.map(PrefixIndex::snapshot_blocks).unwrap_or_default();
        let block_size = index.map(PrefixIndex::event_block_size);
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PrefixEventSnapshot {
            publisher_id: self.publisher_id,
            data_parallel_rank: self.data_parallel_rank,
            sequence_cut: state.next_sequence.checked_sub(1),
            block_size,
            blocks,
        }
    }

    pub(crate) fn replay_after(&self, after_sequence: Option<u64>) -> PrefixEventReplay {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let latest_sequence = state.next_sequence.checked_sub(1);
        let oldest_sequence = state.batches.front().map(|batch| batch.sequence);
        let expected = after_sequence.map_or(0, |sequence| sequence.saturating_add(1));
        let cursor_is_ahead = after_sequence
            .is_some_and(|sequence| latest_sequence.is_none_or(|latest| sequence > latest));
        let replay_gap = expected < state.next_sequence
            && oldest_sequence.is_some_and(|oldest| expected < oldest);
        if cursor_is_ahead || replay_gap {
            return PrefixEventReplay::SnapshotRequired {
                oldest_sequence,
                latest_sequence,
            };
        }
        let batches = state
            .batches
            .iter()
            .filter(|batch| batch.sequence >= expected)
            .cloned()
            .collect();
        PrefixEventReplay::Available(batches)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_requires_snapshot_after_journal_retention_gap() {
        let journal = PrefixEventJournal::new(0);
        for _ in 0..=RETAINED_EVENT_BATCHES {
            journal
                .record(vec![PrefixCacheEvent::AllBlocksCleared])
                .unwrap();
        }

        assert!(matches!(
            journal.replay_after(None),
            PrefixEventReplay::SnapshotRequired {
                oldest_sequence: Some(1),
                latest_sequence: Some(latest),
            } if latest == RETAINED_EVENT_BATCHES as u64
        ));
    }

    #[test]
    fn replay_rejects_a_cursor_ahead_of_the_source() {
        let journal = PrefixEventJournal::new(0);
        assert!(matches!(
            journal.replay_after(Some(0)),
            PrefixEventReplay::SnapshotRequired {
                oldest_sequence: None,
                latest_sequence: None,
            }
        ));
    }
}
