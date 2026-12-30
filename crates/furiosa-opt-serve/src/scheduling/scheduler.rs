//! Per-group scheduler for token-budgeted continuous batching.
//!
//! It tracks prompt progress and ready decode rows in one step model, chunks prefill to fit the
//! remaining budget, keeps atomic media spans intact, and reserves a profile-selected share for
//! decode. Queue, sequence, prefill, and per-step limits are validated before admission.

use std::{
    collections::{HashMap, VecDeque},
    num::NonZeroUsize,
    ops::Range,
    time::{Duration, Instant},
};

pub use crate::config::{DecodeProfile, SchedulerConfig};

use crate::error::ServeError;
use crate::scheduling::SequenceId;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct QueuedSequence {
    id: SequenceId,
    prompt_tokens: usize,
    enqueued_at: Instant,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SequenceReadiness<'a> {
    Prefill {
        sequence_id: SequenceId,
        prompt_start: usize,
        prompt_rows_remaining: NonZeroUsize,
        atomic_spans: &'a [Range<usize>],
    },
    Decode {
        sequence_id: SequenceId,
    },
    Idle {
        sequence_id: SequenceId,
    },
}

impl<'a> SequenceReadiness<'a> {
    const fn sequence_id(self) -> SequenceId {
        match self {
            Self::Prefill { sequence_id, .. }
            | Self::Decode { sequence_id }
            | Self::Idle { sequence_id } => sequence_id,
        }
    }

    const fn prompt_start(self) -> usize {
        match self {
            Self::Prefill { prompt_start, .. } => prompt_start,
            Self::Decode { .. } | Self::Idle { .. } => 0,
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

    const fn atomic_spans(self) -> &'a [Range<usize>] {
        match self {
            Self::Prefill { atomic_spans, .. } => atomic_spans,
            Self::Decode { .. } | Self::Idle { .. } => &[],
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
    admitted: Vec<SequenceId>,
    admitted_queue_waits: Vec<Duration>,
    work: Vec<ScheduledWork>,
    next_decode_cursor: usize,
    next_small_step_decode_turn: bool,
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
    outstanding_plan: Option<u64>,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Result<Self, ServeError> {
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
            outstanding_plan: None,
        })
    }

    pub(crate) fn with_prompt_slots(mut self, slots: Option<usize>) -> Self {
        self.prompt_slots = slots;
        self
    }

    /// Enqueue a prompt whose declared atomic spans must fit within one scheduler step.
    pub fn enqueue_with_atomic_spans(
        &mut self,
        prompt_tokens: usize,
        atomic_spans: &[Range<usize>],
    ) -> Result<SequenceId, ServeError> {
        if prompt_tokens == 0 {
            return Err(ServeError::InvalidRequest(
                "queued prompt token count must be positive".into(),
            ));
        }
        validate_atomic_spans(
            0,
            prompt_tokens,
            atomic_spans,
            self.config.step_token_budget,
        )?;
        if self.waiting.len() >= self.config.max_queued_requests {
            return Err(ServeError::Capacity("scheduler queue is full".into()));
        }
        let queued_prompt_tokens = self
            .queued_prompt_tokens
            .checked_add(prompt_tokens)
            .filter(|tokens| *tokens <= self.config.max_queued_prompt_tokens)
            .ok_or_else(|| {
                ServeError::Capacity("scheduler queued prompt-token budget is full".into())
            })?;
        let id = SequenceId::new(self.next_sequence);
        self.next_sequence = self
            .next_sequence
            .checked_add(1)
            .ok_or_else(|| ServeError::Internal("sequence ID exhausted".into()))?;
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
        readiness: &[SequenceReadiness<'_>],
    ) -> Result<Option<StepPlan>, ServeError> {
        if self.outstanding_plan.is_some() {
            return Err(ServeError::Internal(
                "scheduler already has an outstanding step plan".into(),
            ));
        }
        let mut by_id = std::collections::BTreeMap::new();
        for &item in readiness {
            let id = item.sequence_id();
            if by_id.insert(id, item).is_some() {
                return Err(ServeError::InvalidRequest(
                    "sequence readiness contains a duplicate sequence".into(),
                ));
            }
            let prompt_end = item
                .prompt_start()
                .checked_add(item.prompt_rows_remaining())
                .ok_or_else(|| ServeError::InvalidRequest("prompt extent overflows".into()))?;
            validate_atomic_spans(
                item.prompt_start(),
                prompt_end,
                item.atomic_spans(),
                self.config.step_token_budget,
            )?;
        }
        for id in self
            .active
            .iter()
            .chain(self.waiting.iter().map(|queued| &queued.id))
        {
            if !by_id.contains_key(id) {
                return Err(ServeError::Internal(format!(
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
        let budget = self.config.step_token_budget;
        let mut next_small_step_decode_turn = self.small_step_decode_turn;
        let (decode_limit, prefill_limit) = match (has_decode, has_prefill) {
            (true, true) if budget == 1 => {
                let decode_turn = self.small_step_decode_turn;
                next_small_step_decode_turn = !decode_turn;
                if decode_turn { (1, 0) } else { (0, 1) }
            }
            (true, true) => {
                let decode =
                    ((budget as f32) * self.config.profile.decode_share()).round() as usize;
                let decode = decode.clamp(1, budget - 1);
                (decode, budget - decode)
            }
            (true, false) => (budget, 0),
            (false, true) => (0, budget),
            (false, false) => (0, 0),
        };
        let mut decode_remaining = decode_limit;
        let mut prefill_remaining = prefill_limit;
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
                item.prompt_start(),
                remaining,
                prefill_remaining,
                total_capacity,
                if self.prompt_slots.is_some_and(|slots| prompt_count >= slots) {
                    1
                } else {
                    self.config.prefill_chunk_tokens
                },
                item.atomic_spans(),
                prefill_remaining > 0 || budget > 1,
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
            let start = item.prompt_start().saturating_add(already);
            let count = prefill_count(
                start,
                remaining,
                decode_remaining,
                decode_remaining,
                if self.prompt_slots.is_some_and(|slots| prompt_count >= slots) {
                    1usize.saturating_sub(already)
                } else {
                    self.config.prefill_chunk_tokens.saturating_sub(already)
                },
                item.atomic_spans(),
                already == 0,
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
            .ok_or_else(|| ServeError::Internal("scheduler plan ID exhausted".into()))?;
        self.outstanding_plan = Some(id);
        Ok(Some(StepPlan {
            id,
            admitted,
            admitted_queue_waits,
            work,
            next_decode_cursor: cursor_after_decode.unwrap_or(self.decode_cursor),
            next_small_step_decode_turn,
        }))
    }

    /// Commit queue admission and fairness only after the engine step completed successfully.
    pub fn commit_step(&mut self, plan: StepPlan) -> Result<(), ServeError> {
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
            self.outstanding_plan = None;
            return Err(ServeError::Internal(
                "scheduler queues changed while a step plan was outstanding".into(),
            ));
        }
        self.outstanding_plan = None;
        for id in plan.admitted {
            let queued = self
                .waiting
                .pop_front()
                .expect("validated step admission must remain at queue front");
            debug_assert_eq!(queued.id, id);
            self.queued_prompt_tokens = self
                .queued_prompt_tokens
                .checked_sub(queued.prompt_tokens)
                .expect("queued prompt-token accounting must not underflow");
            self.active.push_back(id);
        }
        self.decode_cursor = if self.active.is_empty() {
            0
        } else {
            plan.next_decode_cursor % self.active.len()
        };
        self.small_step_decode_turn = plan.next_small_step_decode_turn;
        Ok(())
    }

    /// Abort a pre-submit plan without changing admission order or fairness state.
    pub fn abort_step(&mut self, plan: StepPlan) -> Result<(), ServeError> {
        self.validate_outstanding(&plan)?;
        self.outstanding_plan = None;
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

    pub fn active_len(&self) -> usize {
        self.active.len()
    }

    pub fn queued_len(&self) -> usize {
        self.waiting.len()
    }

    fn validate_outstanding(&self, plan: &StepPlan) -> Result<(), ServeError> {
        if self.outstanding_plan != Some(plan.id) {
            return Err(ServeError::Internal(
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

fn validate_atomic_spans(
    prompt_start: usize,
    prompt_end: usize,
    atomic_spans: &[Range<usize>],
    step_token_budget: usize,
) -> Result<(), ServeError> {
    let mut previous_end = 0;
    for span in atomic_spans {
        let width = span.end.saturating_sub(span.start);
        if span.start >= span.end || span.end > prompt_end || span.start < previous_end {
            return Err(ServeError::InvalidRequest(
                "atomic prefill spans must be ordered, non-empty, and within the prompt".into(),
            ));
        }
        if width > step_token_budget {
            return Err(ServeError::InvalidRequest(format!(
                "atomic prefill span has {width} tokens; scheduler step budget is {step_token_budget}"
            )));
        }
        if span.start < prompt_start && prompt_start < span.end {
            return Err(ServeError::InvalidRequest(
                "cached prefix ends inside an atomic prefill span".into(),
            ));
        }
        previous_end = span.end;
    }
    Ok(())
}

/// Select a prefill prefix without ending inside a model-declared atomic span.
fn prefill_count(
    prompt_start: usize,
    prompt_rows_remaining: usize,
    preferred_capacity: usize,
    total_capacity: usize,
    chunk_capacity: usize,
    atomic_spans: &[Range<usize>],
    allow_atomic_overflow: bool,
) -> usize {
    let mut count = prompt_rows_remaining
        .min(preferred_capacity)
        .min(total_capacity)
        .min(chunk_capacity);
    for span in atomic_spans {
        if span.end <= prompt_start {
            continue;
        }
        if span.start < prompt_start {
            return 0;
        }
        if span.start == prompt_start {
            let width = span.end - span.start;
            if width > count {
                if !allow_atomic_overflow || width > prompt_rows_remaining || width > total_capacity
                {
                    return 0;
                }
                count = width;
            }
            continue;
        }
        let Some(candidate_end) = prompt_start.checked_add(count) else {
            return 0;
        };
        if span.start >= candidate_end {
            break;
        }
        if candidate_end < span.end {
            count = span.start - prompt_start;
            break;
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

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
                scheduler.enqueue_with_atomic_spans(3, &[]).unwrap(),
                scheduler.enqueue_with_atomic_spans(3, &[]).unwrap(),
                scheduler.enqueue_with_atomic_spans(3, &[]).unwrap(),
            ];
            let ready = ids.map(|sequence_id| SequenceReadiness::Prefill {
                sequence_id,
                prompt_start: 0,
                prompt_rows_remaining: NonZeroUsize::new(3).unwrap(),
                atomic_spans: &[],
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
        let decode = scheduler.enqueue_with_atomic_spans(1, &[]).unwrap();
        let initial = scheduler
            .plan_step(&[SequenceReadiness::Prefill {
                sequence_id: decode,
                prompt_start: 0,
                prompt_rows_remaining: NonZeroUsize::new(1).unwrap(),
                atomic_spans: &[],
            }])
            .unwrap()
            .unwrap();
        scheduler.commit_step(initial).unwrap();
        let prompts = [
            scheduler.enqueue_with_atomic_spans(4, &[]).unwrap(),
            scheduler.enqueue_with_atomic_spans(3, &[]).unwrap(),
            scheduler.enqueue_with_atomic_spans(3, &[]).unwrap(),
        ];
        let ready = [
            SequenceReadiness::Decode {
                sequence_id: decode,
            },
            SequenceReadiness::Prefill {
                sequence_id: prompts[0],
                prompt_start: 0,
                prompt_rows_remaining: NonZeroUsize::new(4).unwrap(),
                atomic_spans: &[],
            },
            SequenceReadiness::Prefill {
                sequence_id: prompts[1],
                prompt_start: 0,
                prompt_rows_remaining: NonZeroUsize::new(3).unwrap(),
                atomic_spans: &[],
            },
            SequenceReadiness::Prefill {
                sequence_id: prompts[2],
                prompt_start: 0,
                prompt_rows_remaining: NonZeroUsize::new(3).unwrap(),
                atomic_spans: &[],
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
        let decode = scheduler.enqueue_with_atomic_spans(1, &[]).unwrap();
        let first = scheduler
            .plan_step(&[SequenceReadiness::Prefill {
                sequence_id: decode,
                prompt_start: 0,
                prompt_rows_remaining: NonZeroUsize::new(1).unwrap(),
                atomic_spans: &[],
            }])
            .unwrap()
            .unwrap();
        scheduler.commit_step(first).unwrap();

        let prefill = scheduler.enqueue_with_atomic_spans(3, &[]).unwrap();
        let plan = scheduler
            .plan_step(&[
                SequenceReadiness::Decode {
                    sequence_id: decode,
                },
                SequenceReadiness::Prefill {
                    sequence_id: prefill,
                    prompt_start: 0,
                    prompt_rows_remaining: NonZeroUsize::new(3).unwrap(),
                    atomic_spans: &[],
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
