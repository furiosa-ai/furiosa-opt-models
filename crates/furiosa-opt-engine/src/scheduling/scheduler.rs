//! Per-group scheduler for token-budgeted continuous batching.
//!
//! It tracks prompt progress and ready decode rows in one step model, chunks prefill to fit the
//! remaining budget and reserves a profile-selected share for
//! decode. Queue, sequence, prefill, and per-step limits are validated before admission.

use std::{
    collections::{HashMap, VecDeque},
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

pub use crate::config::{DecodeProfile, SchedulerConfig};

use crate::error::EngineError;
use crate::scheduling::SequenceId;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct QueuedSequence {
    id: SequenceId,
    prompt_tokens: usize,
    enqueued_at: Instant,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SequenceReadiness {
    Prefill {
        sequence_id: SequenceId,
        prompt_rows_remaining: NonZeroUsize,
    },
    Decode {
        sequence_id: SequenceId,
    },
    Idle {
        sequence_id: SequenceId,
    },
}

impl SequenceReadiness {
    const fn sequence_id(self) -> SequenceId {
        match self {
            Self::Prefill { sequence_id, .. }
            | Self::Decode { sequence_id }
            | Self::Idle { sequence_id } => sequence_id,
        }
    }

    const fn prompt_rows_remaining(self) -> usize {
        match self {
            Self::Prefill {
                prompt_rows_remaining,
                ..
            } => prompt_rows_remaining.get(),
            Self::Decode { .. } | Self::Idle { .. } => 0,
        }
    }

    const fn decode_ready(self) -> bool {
        matches!(self, Self::Decode { .. })
    }

    const fn idle(self) -> bool {
        matches!(self, Self::Idle { .. })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkKind {
    Prefill { token_count: usize },
    Decode,
}

#[derive(Clone, Copy)]
struct StepBudgetSplit {
    decode: usize,
    prefill: usize,
    next_small_step_decode_turn: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScheduledWork {
    sequence: SequenceId,
    kind: WorkKind,
}

impl ScheduledWork {
    pub const fn sequence(self) -> SequenceId {
        self.sequence
    }

    pub const fn kind(self) -> WorkKind {
        self.kind
    }
}

/// One move-only scheduled step; fairness state changes only when Scheduler commits it.
#[derive(Debug)]
pub struct StepPlan {
    id: u64,
    outstanding: Arc<AtomicU64>,
    admitted: Vec<SequenceId>,
    admitted_queue_waits: Vec<Duration>,
    work: Vec<ScheduledWork>,
    next_decode_cursor: usize,
    next_small_step_decode_turn: bool,
}

impl Drop for StepPlan {
    fn drop(&mut self) {
        let _ = self
            .outstanding
            .compare_exchange(self.id, 0, Ordering::AcqRel, Ordering::Acquire);
    }
}

impl StepPlan {
    pub(crate) fn retain_sequence(&mut self, id: SequenceId) {
        self.work.retain(|work| work.sequence == id);
    }

    pub(crate) fn limit_adapters(
        &mut self,
        slots: usize,
        pinned: Vec<String>,
        mut adapter: impl FnMut(SequenceId) -> Option<String>,
    ) {
        let mut names = pinned.into_iter().collect::<std::collections::HashSet<_>>();
        self.work.retain(|work| match adapter(work.sequence) {
            None => true,
            Some(name) if names.contains(&name) => true,
            Some(name) if names.len() < slots => {
                names.insert(name);
                true
            }
            Some(_) => false,
        });
    }
    pub fn work(&self) -> &[ScheduledWork] {
        &self.work
    }

    /// Queue delay for newly admitted sequences, sampled when the plan was created.
    pub fn admitted_queue_waits(&self) -> &[Duration] {
        &self.admitted_queue_waits
    }
}

#[derive(Debug)]
pub struct Scheduler {
    config: SchedulerConfig,
    prompt_slots: Option<usize>,
    waiting: VecDeque<QueuedSequence>,
    active: VecDeque<SequenceId>,
    queued_prompt_tokens: usize,
    next_sequence: u64,
    decode_cursor: usize,
    small_step_decode_turn: bool,
    next_plan_id: u64,
    outstanding_plan: Arc<AtomicU64>,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Result<Self, EngineError> {
        config.validate()?;
        Ok(Self {
            config,
            prompt_slots: None,
            waiting: VecDeque::new(),
            active: VecDeque::new(),
            queued_prompt_tokens: 0,
            next_sequence: 1,
            decode_cursor: 0,
            small_step_decode_turn: true,
            next_plan_id: 1,
            outstanding_plan: Arc::new(AtomicU64::new(0)),
        })
    }

    pub(crate) fn with_prompt_slots(mut self, slots: Option<usize>) -> Self {
        self.prompt_slots = slots;
        self
    }

    /// Enqueue one tokenized prompt within the configured request and token budgets.
    pub fn enqueue(&mut self, prompt_tokens: usize) -> Result<SequenceId, EngineError> {
        if prompt_tokens == 0 {
            return Err(EngineError::InvalidRequest(
                "queued prompt token count must be positive".into(),
            ));
        }
        if self
            .config
            .max_queued_requests
            .is_some_and(|limit| self.waiting.len() >= limit)
        {
            return Err(EngineError::Capacity("scheduler queue is full".into()));
        }
        let queued_prompt_tokens = self
            .queued_prompt_tokens
            .checked_add(prompt_tokens)
            .filter(|tokens| {
                self.config
                    .max_queued_prompt_tokens
                    .is_none_or(|limit| *tokens <= limit)
            })
            .ok_or_else(|| {
                EngineError::Capacity("scheduler queued prompt-token budget is full".into())
            })?;
        let id = SequenceId::new(self.next_sequence);
        self.next_sequence = self
            .next_sequence
            .checked_add(1)
            .ok_or_else(|| EngineError::Internal("sequence ID exhausted".into()))?;
        self.waiting.push_back(QueuedSequence {
            id,
            prompt_tokens,
            enqueued_at: Instant::now(),
        });
        self.queued_prompt_tokens = queued_prompt_tokens;
        Ok(id)
    }

    /// Plan one row-budgeted step without changing queues or fairness cursors.
    pub fn plan_step(
        &mut self,
        readiness: &[SequenceReadiness],
    ) -> Result<Option<StepPlan>, EngineError> {
        if self.outstanding_plan.load(Ordering::Acquire) != 0 {
            return Err(EngineError::Internal(
                "scheduler already has an outstanding step plan".into(),
            ));
        }
        let mut by_id = std::collections::BTreeMap::new();
        for &item in readiness {
            let id = item.sequence_id();
            if by_id.insert(id, item).is_some() {
                return Err(EngineError::InvalidRequest(
                    "sequence readiness contains a duplicate sequence".into(),
                ));
            }
        }
        let waiting_slots = self
            .config
            .max_live_sequences
            .saturating_sub(self.active.len());
        for id in self.active.iter().chain(
            self.waiting
                .iter()
                .take(waiting_slots)
                .map(|queued| &queued.id),
        ) {
            if !by_id.contains_key(id) {
                return Err(EngineError::Internal(format!(
                    "scheduler sequence {} has no readiness snapshot",
                    id.get()
                )));
            }
        }

        let mut active = self.active.clone();
        let mut waiting_index = 0;
        let mut admitted = Vec::new();
        let mut admitted_queue_waits = Vec::new();
        while active.len() < self.config.max_live_sequences {
            let Some(queued) = self.waiting.get(waiting_index).copied() else {
                break;
            };
            let id = queued.id;
            let item = by_id[&id];
            if item.idle() {
                break;
            }
            waiting_index += 1;
            active.push_back(id);
            admitted.push(id);
            admitted_queue_waits.push(queued.enqueued_at.elapsed());
        }

        let prompt_ready = |id: &SequenceId| by_id[id].prompt_rows_remaining() > 0;
        let decode_ready = |id: &SequenceId| by_id[id].decode_ready();
        let has_decode = active.iter().any(decode_ready);
        let has_prefill = active.iter().any(prompt_ready);
        let split = split_step_budget(
            self.config.step_token_budget,
            self.config.profile,
            has_decode,
            has_prefill,
            self.small_step_decode_turn,
        );
        let mut decode_remaining = split.decode;
        let mut prefill_remaining = split.prefill;
        let mut prefill_work = Vec::new();
        let mut prompt_count = 0;

        for id in &active {
            let item = by_id[id];
            let remaining = item.prompt_rows_remaining();
            if remaining == 0 {
                continue;
            }
            let total_capacity = prefill_remaining.saturating_add(decode_remaining);
            let count = prefill_count(
                remaining,
                prefill_remaining,
                total_capacity,
                if self.prompt_slots.is_some_and(|slots| prompt_count >= slots) {
                    1
                } else {
                    self.config.prefill_chunk_tokens
                },
            );
            if count == 0 {
                continue;
            }
            let preferred = count.min(prefill_remaining);
            prefill_remaining -= preferred;
            decode_remaining -= count - preferred;
            prompt_count += usize::from(count > 1);
            prefill_work.push(ScheduledWork {
                sequence: *id,
                kind: WorkKind::Prefill { token_count: count },
            });
        }

        let mut work = Vec::new();
        let mut decoded = std::collections::BTreeSet::new();
        let mut cursor_after_decode = None;

        if decode_remaining > 0 && !active.is_empty() {
            let len = active.len();
            let start = self.decode_cursor % len;
            for offset in 0..len {
                if decode_remaining == 0 {
                    break;
                }
                let index = (start + offset) % len;
                let id = active[index];
                if decode_ready(&id) {
                    work.push(ScheduledWork {
                        sequence: id,
                        kind: WorkKind::Decode,
                    });
                    decoded.insert(id);
                    decode_remaining -= 1;
                    cursor_after_decode = Some((index + 1) % len);
                }
            }
        }

        work.extend(prefill_work);
        let mut work_index_by_sequence = work
            .iter()
            .enumerate()
            .map(|(index, item)| (item.sequence, index))
            .collect::<HashMap<_, _>>();

        // Lend unused decode share to FIFO prefill, keeping one bounded chunk per sequence.
        for id in &active {
            if decode_remaining == 0 {
                break;
            }
            let item = by_id[id];
            let prompt_remaining = item.prompt_rows_remaining();
            if prompt_remaining == 0 {
                continue;
            }
            let work_index = work_index_by_sequence.get(id).copied();
            let already = work_index
                .map(|index| match work[index].kind {
                    WorkKind::Prefill { token_count } => token_count,
                    WorkKind::Decode => 0,
                })
                .unwrap_or(0);
            let remaining = prompt_remaining.saturating_sub(already);
            let count = prefill_count(
                remaining,
                decode_remaining,
                decode_remaining,
                if self.prompt_slots.is_some_and(|slots| prompt_count >= slots) {
                    1usize.saturating_sub(already)
                } else {
                    self.config.prefill_chunk_tokens.saturating_sub(already)
                },
            );
            if count > 0 {
                prompt_count += usize::from(already <= 1 && already + count > 1);
                if let Some(index) = work_index {
                    work[index].kind = WorkKind::Prefill {
                        token_count: already + count,
                    };
                } else {
                    work_index_by_sequence.insert(*id, work.len());
                    work.push(ScheduledWork {
                        sequence: *id,
                        kind: WorkKind::Prefill { token_count: count },
                    });
                }
                decode_remaining -= count;
            }
        }

        // Lend unused prefill share to additional decode choices in rotating order.
        if prefill_remaining > 0 && !active.is_empty() {
            let len = active.len();
            let start = self.decode_cursor % len;
            for offset in 0..len {
                if prefill_remaining == 0 {
                    break;
                }
                let index = (start + offset) % len;
                let id = active[index];
                if decode_ready(&id) && decoded.insert(id) {
                    work.push(ScheduledWork {
                        sequence: id,
                        kind: WorkKind::Decode,
                    });
                    prefill_remaining -= 1;
                    cursor_after_decode = Some((index + 1) % len);
                }
            }
        }

        if work.is_empty() {
            return Ok(None);
        }
        let id = self.next_plan_id;
        self.next_plan_id = self
            .next_plan_id
            .checked_add(1)
            .ok_or_else(|| EngineError::Internal("scheduler plan ID exhausted".into()))?;
        self.outstanding_plan.store(id, Ordering::Release);
        Ok(Some(StepPlan {
            id,
            outstanding: Arc::clone(&self.outstanding_plan),
            admitted,
            admitted_queue_waits,
            work,
            next_decode_cursor: cursor_after_decode.unwrap_or(self.decode_cursor),
            next_small_step_decode_turn: split.next_small_step_decode_turn,
        }))
    }

    /// Commit queue admission and fairness only after the model call completed successfully.
    pub fn commit_step(&mut self, plan: StepPlan) -> Result<(), EngineError> {
        self.validate_outstanding(&plan)?;
        if plan.admitted.len() > self.waiting.len()
            || self
                .waiting
                .iter()
                .take(plan.admitted.len())
                .map(|queued| queued.id)
                .ne(plan.admitted.iter().copied())
            || self.active.len() + plan.admitted.len() > self.config.max_live_sequences
        {
            return Err(EngineError::Internal(
                "scheduler queues changed while a step plan was outstanding".into(),
            ));
        }
        let mut queued_prompt_tokens = self.queued_prompt_tokens;
        for queued in self.waiting.iter().take(plan.admitted.len()) {
            queued_prompt_tokens = queued_prompt_tokens
                .checked_sub(queued.prompt_tokens)
                .ok_or_else(|| {
                    EngineError::Internal(
                        "queued prompt-token accounting underflowed during commit".into(),
                    )
                })?;
        }
        for &id in &plan.admitted {
            let Some(queued) = self.waiting.pop_front() else {
                return Err(EngineError::Internal(
                    "validated scheduler admission disappeared during commit".into(),
                ));
            };
            if queued.id != id {
                return Err(EngineError::Internal(
                    "validated scheduler admission changed during commit".into(),
                ));
            }
            self.active.push_back(queued.id);
        }
        self.queued_prompt_tokens = queued_prompt_tokens;
        self.decode_cursor = if self.active.is_empty() {
            0
        } else {
            plan.next_decode_cursor % self.active.len()
        };
        self.small_step_decode_turn = plan.next_small_step_decode_turn;
        Ok(())
    }

    /// Abort a pre-submit plan without changing admission order or fairness state.
    pub fn abort_step(&mut self, plan: StepPlan) -> Result<(), EngineError> {
        self.validate_outstanding(&plan)?;
        Ok(())
    }

    pub fn finish(&mut self, id: SequenceId) -> bool {
        if let Some(index) = self.active.iter().position(|sequence| *sequence == id) {
            self.active.remove(index);
            if self.active.is_empty() {
                self.decode_cursor = 0;
            } else {
                if index < self.decode_cursor {
                    self.decode_cursor -= 1;
                }
                self.decode_cursor %= self.active.len();
            }
            return true;
        }
        if let Some(index) = self.waiting.iter().position(|sequence| sequence.id == id) {
            let queued = self.waiting.remove(index).expect("position exists");
            self.queued_prompt_tokens = self
                .queued_prompt_tokens
                .checked_sub(queued.prompt_tokens)
                .expect("queued prompt-token accounting must not underflow");
            return true;
        }
        false
    }

    /// Remove a batch of cancelled sequences with one pass over the queues.
    pub(crate) fn finish_many(&mut self, ids: impl IntoIterator<Item = SequenceId>) {
        let ids = ids.into_iter().collect::<std::collections::HashSet<_>>();
        if ids.is_empty() {
            return;
        }

        let cursor = if self.active.is_empty() {
            0
        } else {
            self.decode_cursor % self.active.len()
        };
        let removed_before_cursor = self
            .active
            .iter()
            .enumerate()
            .take(cursor)
            .filter(|(_, id)| ids.contains(id))
            .count();
        self.active.retain(|id| !ids.contains(id));
        self.decode_cursor = if self.active.is_empty() {
            0
        } else {
            cursor.saturating_sub(removed_before_cursor) % self.active.len()
        };

        let mut queued_prompt_tokens = 0usize;
        self.waiting.retain(|queued| {
            if ids.contains(&queued.id) {
                false
            } else {
                queued_prompt_tokens = queued_prompt_tokens.saturating_add(queued.prompt_tokens);
                true
            }
        });
        self.queued_prompt_tokens = queued_prompt_tokens;
    }

    pub fn active_len(&self) -> usize {
        self.active.len()
    }

    /// Return only active sequences and FIFO candidates that can enter free live slots.
    pub(crate) fn readiness_ids(&self) -> Vec<SequenceId> {
        let waiting_slots = self
            .config
            .max_live_sequences
            .saturating_sub(self.active.len());
        self.active
            .iter()
            .copied()
            .chain(
                self.waiting
                    .iter()
                    .take(waiting_slots)
                    .map(|queued| queued.id),
            )
            .collect()
    }

    pub fn queued_len(&self) -> usize {
        self.waiting.len()
    }

    fn validate_outstanding(&self, plan: &StepPlan) -> Result<(), EngineError> {
        if self.outstanding_plan.load(Ordering::Acquire) != plan.id {
            return Err(EngineError::Internal(
                "step plan does not belong to the scheduler's outstanding plan".into(),
            ));
        }
        Ok(())
    }
}

impl DecodeProfile {
    pub const fn decode_share(self) -> f32 {
        match self {
            Self::Balanced | Self::Throughput => 0.50,
            Self::Ttft => 0.25,
            Self::Tpot => 0.75,
        }
    }
}

fn prefill_count(
    prompt_rows_remaining: usize,
    preferred_capacity: usize,
    total_capacity: usize,
    chunk_capacity: usize,
) -> usize {
    prompt_rows_remaining
        .min(preferred_capacity)
        .min(total_capacity)
        .min(chunk_capacity)
}

/// Split the token-row budget by phase and record the fair turn for a one-row step.
fn split_step_budget(
    budget: usize,
    profile: DecodeProfile,
    has_decode: bool,
    has_prefill: bool,
    small_step_decode_turn: bool,
) -> StepBudgetSplit {
    let mut next_small_step_decode_turn = small_step_decode_turn;
    let (decode, prefill) = match (has_decode, has_prefill) {
        (true, true) if budget == 1 => {
            next_small_step_decode_turn = !small_step_decode_turn;
            if small_step_decode_turn {
                (1, 0)
            } else {
                (0, 1)
            }
        }
        (true, true) => {
            let decode = ((budget as f32) * profile.decode_share()).round() as usize;
            let decode = decode.clamp(1, budget - 1);
            (decode, budget - decode)
        }
        (true, false) => (budget, 0),
        (false, true) => (0, budget),
        (false, false) => (0, 0),
    };
    StepBudgetSplit {
        decode,
        prefill,
        next_small_step_decode_turn,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waiting_request_limit_is_optional_and_enforced_when_configured() {
        let mut unlimited = Scheduler::new(SchedulerConfig::default()).unwrap();
        assert_eq!(unlimited.config.max_queued_requests, None);
        assert_eq!(unlimited.config.max_queued_prompt_tokens, None);
        for _ in 0..1_025 {
            unlimited.enqueue(1).unwrap();
        }

        let deserialized: SchedulerConfig = toml::from_str(
            r#"
profile = "balanced"
max_live_sequences = 128
step_token_budget = 2048
prefill_chunk_tokens = 512
"#,
        )
        .unwrap();
        assert_eq!(deserialized.max_queued_requests, None);
        assert_eq!(deserialized.max_queued_prompt_tokens, None);

        let mut bounded = Scheduler::new(SchedulerConfig {
            max_queued_requests: Some(2),
            ..SchedulerConfig::default()
        })
        .unwrap();
        bounded.enqueue(1).unwrap();
        bounded.enqueue(1).unwrap();
        assert!(matches!(bounded.enqueue(1), Err(EngineError::Capacity(_))));

        let mut token_bounded = Scheduler::new(SchedulerConfig {
            max_queued_prompt_tokens: Some(3),
            ..SchedulerConfig::default()
        })
        .unwrap();
        token_bounded.enqueue(2).unwrap();
        assert!(matches!(
            token_bounded.enqueue(2),
            Err(EngineError::Capacity(_))
        ));

        assert!(
            SchedulerConfig {
                max_queued_requests: Some(0),
                ..SchedulerConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            SchedulerConfig {
                max_queued_prompt_tokens: Some(0),
                ..SchedulerConfig::default()
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn finish_many_removes_cancelled_active_and_waiting_entries_in_one_batch() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_live_sequences: 2,
            ..SchedulerConfig::default()
        })
        .unwrap();
        let first = scheduler.enqueue(2).unwrap();
        let second = scheduler.enqueue(3).unwrap();
        let third = scheduler.enqueue(5).unwrap();
        let readiness = [first, second, third].map(|sequence_id| SequenceReadiness::Prefill {
            sequence_id,
            prompt_rows_remaining: NonZeroUsize::new(1).unwrap(),
        });
        let plan = scheduler.plan_step(&readiness).unwrap().unwrap();
        scheduler.commit_step(plan).unwrap();
        assert_eq!(scheduler.active_len(), 2);
        assert_eq!(scheduler.queued_len(), 1);

        scheduler.finish_many([first, third]);
        assert_eq!(scheduler.active, VecDeque::from([second]));
        assert!(scheduler.waiting.is_empty());
        assert_eq!(scheduler.queued_prompt_tokens, 0);
        assert_eq!(scheduler.decode_cursor, 0);
    }

    #[test]
    fn committed_single_token_decode_steps_rotate_across_three_active_sequences() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_live_sequences: 3,
            prefill_chunk_tokens: 3,
            step_token_budget: 3,
            ..SchedulerConfig::default()
        })
        .unwrap();
        let ids = [
            scheduler.enqueue(1).unwrap(),
            scheduler.enqueue(1).unwrap(),
            scheduler.enqueue(1).unwrap(),
        ];
        let prefill = ids.map(|sequence_id| SequenceReadiness::Prefill {
            sequence_id,
            prompt_rows_remaining: NonZeroUsize::new(1).unwrap(),
        });
        let prefill_plan = scheduler.plan_step(&prefill).unwrap().unwrap();
        scheduler.commit_step(prefill_plan).unwrap();
        scheduler.config.step_token_budget = 1;

        let ready = ids.map(|sequence_id| SequenceReadiness::Decode { sequence_id });
        let mut order = Vec::new();
        for _ in 0..6 {
            let plan = scheduler.plan_step(&ready).unwrap().unwrap();
            assert_eq!(plan.work().len(), 1);
            order.push(plan.work()[0].sequence());
            scheduler.commit_step(plan).unwrap();
        }
        assert_eq!(order, [ids[0], ids[1], ids[2], ids[0], ids[1], ids[2]]);
    }

    #[test]
    fn dropping_a_step_plan_releases_its_reservation() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        let sequence_id = scheduler.enqueue(1).unwrap();
        let readiness = [SequenceReadiness::Prefill {
            sequence_id,
            prompt_rows_remaining: NonZeroUsize::new(1).unwrap(),
        }];
        drop(scheduler.plan_step(&readiness).unwrap().unwrap());

        let next = scheduler.plan_step(&readiness).unwrap().unwrap();
        scheduler.abort_step(next).unwrap();
    }

    #[test]
    fn readiness_work_tracks_live_slots_not_total_queue_depth() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_live_sequences: 2,
            ..SchedulerConfig::default()
        })
        .unwrap();
        let ids = (0..1_025)
            .map(|_| scheduler.enqueue(1).unwrap())
            .collect::<Vec<_>>();

        assert_eq!(scheduler.readiness_ids(), ids[..2]);
        let readiness = ids[..2]
            .iter()
            .map(|&sequence_id| SequenceReadiness::Prefill {
                sequence_id,
                prompt_rows_remaining: std::num::NonZeroUsize::new(1).unwrap(),
            })
            .collect::<Vec<_>>();
        let plan = scheduler.plan_step(&readiness).unwrap().unwrap();
        assert_eq!(
            plan.work()
                .iter()
                .map(|work| work.sequence())
                .collect::<Vec<_>>(),
            ids[..2]
        );
    }

    #[test]
    fn compiled_prompt_slots_bound_prefill_without_limiting_one_row_work() {
        for slots in [0, 1] {
            let mut scheduler = Scheduler::new(SchedulerConfig {
                step_token_budget: 8,
                prefill_chunk_tokens: 4,
                ..SchedulerConfig::default()
            })
            .unwrap()
            .with_prompt_slots(Some(slots));
            let ids = [
                scheduler.enqueue(3).unwrap(),
                scheduler.enqueue(3).unwrap(),
                scheduler.enqueue(3).unwrap(),
            ];
            let ready = ids.map(|sequence_id| SequenceReadiness::Prefill {
                sequence_id,
                prompt_rows_remaining: NonZeroUsize::new(3).unwrap(),
            });
            let plan = scheduler.plan_step(&ready).unwrap().unwrap();
            assert_eq!(plan.work().len(), 3);
            assert_eq!(plan.work().iter().filter(|work| matches!(work.kind, WorkKind::Prefill { token_count } if token_count > 1)).count(), slots);
        }
    }

    #[test]
    fn borrowed_decode_budget_does_not_add_a_second_prompt_slot() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            step_token_budget: 8,
            prefill_chunk_tokens: 4,
            ..SchedulerConfig::default()
        })
        .unwrap()
        .with_prompt_slots(Some(1));
        let decode = scheduler.enqueue(1).unwrap();
        let initial = scheduler
            .plan_step(&[SequenceReadiness::Prefill {
                sequence_id: decode,
                prompt_rows_remaining: NonZeroUsize::new(1).unwrap(),
            }])
            .unwrap()
            .unwrap();
        scheduler.commit_step(initial).unwrap();
        let prompts = [
            scheduler.enqueue(4).unwrap(),
            scheduler.enqueue(3).unwrap(),
            scheduler.enqueue(3).unwrap(),
        ];
        let ready = [
            SequenceReadiness::Decode {
                sequence_id: decode,
            },
            SequenceReadiness::Prefill {
                sequence_id: prompts[0],
                prompt_rows_remaining: NonZeroUsize::new(4).unwrap(),
            },
            SequenceReadiness::Prefill {
                sequence_id: prompts[1],
                prompt_rows_remaining: NonZeroUsize::new(3).unwrap(),
            },
            SequenceReadiness::Prefill {
                sequence_id: prompts[2],
                prompt_rows_remaining: NonZeroUsize::new(3).unwrap(),
            },
        ];
        let plan = scheduler.plan_step(&ready).unwrap().unwrap();
        assert_eq!(
            plan.work()
                .iter()
                .filter(
                    |work| matches!(work.kind, WorkKind::Prefill { token_count } if token_count > 1)
                )
                .count(),
            1
        );
        assert!(
            plan.work()
                .iter()
                .any(|work| work.sequence == decode && work.kind == WorkKind::Decode)
        );
    }

    #[test]
    fn balanced_budget_pairs_one_decode_with_three_prefill_tokens() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            step_token_budget: 4,
            prefill_chunk_tokens: 3,
            ..SchedulerConfig::default()
        })
        .unwrap();
        let decode = scheduler.enqueue(1).unwrap();
        let first = scheduler
            .plan_step(&[SequenceReadiness::Prefill {
                sequence_id: decode,
                prompt_rows_remaining: NonZeroUsize::new(1).unwrap(),
            }])
            .unwrap()
            .unwrap();
        scheduler.commit_step(first).unwrap();

        let prefill = scheduler.enqueue(3).unwrap();
        let plan = scheduler
            .plan_step(&[
                SequenceReadiness::Decode {
                    sequence_id: decode,
                },
                SequenceReadiness::Prefill {
                    sequence_id: prefill,
                    prompt_rows_remaining: NonZeroUsize::new(3).unwrap(),
                },
            ])
            .unwrap()
            .unwrap();
        let work = plan.work();

        assert_eq!(
            work,
            &[
                ScheduledWork {
                    sequence: decode,
                    kind: WorkKind::Decode,
                },
                ScheduledWork {
                    sequence: prefill,
                    kind: WorkKind::Prefill { token_count: 3 },
                },
            ]
        );
        let sequences = work
            .iter()
            .map(|item| item.sequence())
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(sequences.len(), work.len());
        let total = work
            .iter()
            .map(|item| match item.kind() {
                WorkKind::Decode => 1,
                WorkKind::Prefill { token_count } => token_count,
            })
            .sum::<usize>();
        assert_eq!(total, 4);
    }
}
