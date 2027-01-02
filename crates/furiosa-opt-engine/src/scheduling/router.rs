//! Data-parallel routing over healthy decoder groups.

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use crate::scheduling::GroupId;
use crate::{config::DpRoutingProfile, error::EngineError, lifecycle::Lifecycle};

pub(crate) fn workers_ready<'a>(
    lifecycle: &Lifecycle,
    mut workers: impl Iterator<Item = &'a AtomicBool>,
) -> bool {
    !lifecycle.is_shut_down() && workers.any(|healthy| healthy.load(Ordering::Acquire))
}

pub(crate) fn round_robin_healthy<'a, T>(
    next: &AtomicUsize,
    workers: &'a [T],
    is_healthy: impl Fn(&T) -> bool,
) -> Option<(usize, &'a T)> {
    if workers.is_empty() {
        return None;
    }
    if workers.len() == 1 {
        return is_healthy(&workers[0]).then_some((0, &workers[0]));
    }
    let start = next.fetch_add(1, Ordering::Relaxed) % workers.len();
    (0..workers.len()).find_map(|offset| {
        let index = (start + offset) % workers.len();
        is_healthy(&workers[index]).then_some((index, &workers[index]))
    })
}

#[cfg(test)]
mod round_robin_tests {
    use super::*;

    #[test]
    fn a_single_replica_does_not_increment_the_rotation_counter() {
        let next = AtomicUsize::new(7);
        let workers = [true];

        let selected = round_robin_healthy(&next, &workers, |healthy| *healthy);

        assert!(matches!(selected, Some((0, true))));
        assert_eq!(next.load(Ordering::Relaxed), 7);
    }

    #[test]
    fn multiple_replicas_still_rotate_and_skip_unhealthy_workers() {
        let next = AtomicUsize::new(0);
        let workers = [true, false, true];
        let selected = (0..4)
            .map(|_| {
                round_robin_healthy(&next, &workers, |healthy| *healthy)
                    .unwrap()
                    .0
            })
            .collect::<Vec<_>>();

        assert_eq!(selected, [0, 2, 2, 0]);
        assert_eq!(next.load(Ordering::Relaxed), 4);
    }
}

#[derive(Clone, Debug)]
pub struct GroupRouteState {
    pub healthy: bool,
}

#[derive(Clone, Debug)]
pub struct DpRouter {
    profile: DpRoutingProfile,
    groups: BTreeMap<GroupId, GroupRouteState>,
    reservations: BTreeMap<GroupId, usize>,
}

impl DpRouter {
    pub fn new(
        profile: DpRoutingProfile,
        groups: impl IntoIterator<Item = (GroupId, GroupRouteState)>,
    ) -> Result<Self, EngineError> {
        let mut map = BTreeMap::new();
        for (id, state) in groups {
            if map.insert(id, state).is_some() {
                return Err(EngineError::Config(format!(
                    "duplicate model group {}",
                    id.get()
                )));
            }
        }
        if map.is_empty() {
            return Err(EngineError::Config(
                "at least one model group is required".into(),
            ));
        }
        Ok(Self {
            profile,
            groups: map,
            reservations: BTreeMap::new(),
        })
    }

    fn choose(
        &mut self,
        prompt_tokens: usize,
        prefix_matches: &BTreeMap<GroupId, usize>,
    ) -> Result<GroupId, EngineError> {
        if prompt_tokens == 0 {
            return Err(EngineError::InvalidRequest(
                "prompt token count must be positive".into(),
            ));
        }
        let candidates: Vec<_> = self
            .groups
            .iter()
            .filter(|(_, state)| state.healthy)
            .collect();
        if candidates.is_empty() {
            return Err(EngineError::ModelUnavailable(
                "no healthy execution groups".into(),
            ));
        }
        let pressures: Vec<_> = candidates
            .iter()
            .map(|(id, _)| *self.reservations.get(id).unwrap_or(&0))
            .collect();
        let min_pressure = *pressures.iter().min().unwrap_or(&0);
        let max_pressure = *pressures.iter().max().unwrap_or(&0);
        let mut scored = candidates.into_iter().zip(pressures);
        let ((first_id, _), first_pressure) = scored
            .next()
            .expect("healthy candidates were checked nonempty above");
        let score_for = |id: &GroupId, pressure: usize| {
            let matched = prefix_matches
                .get(id)
                .copied()
                .unwrap_or(0)
                .min(prompt_tokens);
            let prefix = matched as f64 / prompt_tokens as f64;
            let load = if min_pressure == max_pressure {
                1.0
            } else {
                1.0 - (pressure - min_pressure) as f64 / (max_pressure - min_pressure) as f64
            };
            match self.profile {
                DpRoutingProfile::Balanced => 0.55 * prefix + 0.45 * load,
                DpRoutingProfile::Locality => 0.90 * prefix + 0.10 * load,
                DpRoutingProfile::Load => 0.10 * prefix + 0.90 * load,
            }
        };
        let mut group = *first_id;
        let mut best_score = score_for(first_id, first_pressure);
        for ((id, _), pressure) in scored {
            let score = score_for(id, pressure);
            if score > best_score || (score == best_score && *id < group) {
                group = *id;
                best_score = score;
            }
        }
        self.reservations
            .entry(group)
            .and_modify(|reserved| *reserved = reserved.saturating_add(prompt_tokens))
            .or_insert(prompt_tokens);
        Ok(group)
    }

    fn reconcile(
        &mut self,
        group: GroupId,
        reserved_prompt_tokens: usize,
        actual_prompt_tokens: usize,
    ) {
        let reserved = self.reservations.entry(group).or_default();
        *reserved = reserved
            .saturating_sub(reserved_prompt_tokens)
            .saturating_add(actual_prompt_tokens);
    }

    fn complete(&mut self, group: GroupId, prompt_and_generated_tokens: usize) {
        if let Some(reserved) = self.reservations.get_mut(&group) {
            *reserved = reserved.saturating_sub(prompt_and_generated_tokens);
        }
    }

    fn record_generated_tokens(&mut self, group: GroupId, count: usize) {
        self.reservations
            .entry(group)
            .and_modify(|reserved| *reserved = reserved.saturating_add(count));
    }

    pub(crate) fn set_health(&mut self, group: GroupId, healthy: bool) -> Result<(), EngineError> {
        let state = self
            .groups
            .get_mut(&group)
            .ok_or_else(|| EngineError::Internal(format!("unknown group {}", group.get())))?;
        state.healthy = healthy;
        Ok(())
    }
}

/// A selected DP group whose prompt and generated-token pressure is released on drop.
pub(crate) struct RouteLease {
    router: Arc<Mutex<DpRouter>>,
    group: GroupId,
    prompt_tokens: usize,
    generated_tokens: usize,
}

impl RouteLease {
    /// Select a healthy group and reserve its estimated prompt-token pressure atomically.
    pub(crate) fn reserve(
        router: Arc<Mutex<DpRouter>>,
        prompt_tokens: usize,
        prefix_matches: &BTreeMap<GroupId, usize>,
    ) -> Result<Self, EngineError> {
        Self::reserve_with_health(router, prompt_tokens, prefix_matches, [])
    }

    /// Refresh worker health and choose while holding the same router lock.
    pub(crate) fn reserve_with_health(
        router: Arc<Mutex<DpRouter>>,
        prompt_tokens: usize,
        prefix_matches: &BTreeMap<GroupId, usize>,
        health: impl IntoIterator<Item = (GroupId, bool)>,
    ) -> Result<Self, EngineError> {
        let group = {
            let mut router = router.lock().unwrap_or_else(|error| error.into_inner());
            for (group, healthy) in health {
                router.set_health(group, healthy)?;
            }
            router.choose(prompt_tokens, prefix_matches)?
        };
        Ok(Self {
            router,
            group,
            prompt_tokens,
            generated_tokens: 0,
        })
    }

    pub(crate) const fn group(&self) -> GroupId {
        self.group
    }

    /// Replace the estimate with the processor's exact prompt-token count.
    pub(crate) fn reconcile_prompt(&mut self, actual_prompt_tokens: usize) {
        self.router
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .reconcile(self.group, self.prompt_tokens, actual_prompt_tokens);
        self.prompt_tokens = actual_prompt_tokens;
    }

    /// Account for generated tokens while this request remains live.
    pub(crate) fn record_generated_tokens(&mut self, count: usize) {
        self.generated_tokens = self.generated_tokens.saturating_add(count);
        self.router
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .record_generated_tokens(self.group, count);
    }
}

impl Drop for RouteLease {
    fn drop(&mut self) {
        self.router
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .complete(
                self.group,
                self.prompt_tokens.saturating_add(self.generated_tokens),
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn router(profile: DpRoutingProfile) -> DpRouter {
        DpRouter::new(
            profile,
            [
                (GroupId::new(0), GroupRouteState { healthy: true }),
                (GroupId::new(1), GroupRouteState { healthy: true }),
            ],
        )
        .unwrap()
    }

    #[test]
    fn load_policy_routes_around_live_pressure_after_prefix_tie_break() {
        let first_group = GroupId::new(0);
        let second_group = GroupId::new(1);
        let mut router = router(DpRoutingProfile::Load);

        assert_eq!(router.choose(32, &BTreeMap::new()).unwrap(), first_group);
        let prefix_matches = BTreeMap::from([(first_group, 32)]);
        assert_eq!(
            router.choose(32, &prefix_matches).unwrap(),
            second_group,
            "the load profile balances an active replica even when it has the prefix"
        );
    }

    #[test]
    fn router_excludes_unhealthy_groups_even_when_they_have_a_full_prefix() {
        let first_group = GroupId::new(0);
        let second_group = GroupId::new(1);
        let mut router = router(DpRoutingProfile::Locality);
        router.set_health(first_group, false).unwrap();

        let prefix_matches = BTreeMap::from([(first_group, 32)]);
        assert_eq!(router.choose(32, &prefix_matches).unwrap(), second_group);
    }

    #[test]
    fn route_lease_reconciles_pressure_records_output_and_releases_on_drop() {
        let first_group = GroupId::new(0);
        let second_group = GroupId::new(1);
        let router = Arc::new(Mutex::new(router(DpRoutingProfile::Balanced)));
        let mut route = RouteLease::reserve(Arc::clone(&router), 20, &BTreeMap::new()).unwrap();

        assert_eq!(route.group(), first_group);
        assert_eq!(router.lock().unwrap().reservations[&first_group], 20);

        route.reconcile_prompt(12);
        assert_eq!(router.lock().unwrap().reservations[&first_group], 12);

        route.record_generated_tokens(3);
        assert_eq!(router.lock().unwrap().reservations[&first_group], 15);
        assert_eq!(router.lock().unwrap().reservations.get(&second_group), None);

        drop(route);
        assert_eq!(router.lock().unwrap().reservations[&first_group], 0);
    }

    #[test]
    fn route_reservation_does_not_select_a_group_with_stale_healthy_state() {
        let stale_group = GroupId::new(0);
        let healthy_group = GroupId::new(1);
        let router = Arc::new(Mutex::new(router(DpRoutingProfile::Balanced)));
        let prefix_matches = BTreeMap::from([(stale_group, 20)]);
        let route = RouteLease::reserve_with_health(
            Arc::clone(&router),
            20,
            &prefix_matches,
            [(stale_group, false), (healthy_group, true)],
        )
        .unwrap();

        assert_eq!(route.group(), healthy_group);
        let router = router.lock().unwrap();
        assert!(!router.groups[&stale_group].healthy);
        assert_eq!(router.reservations.get(&stale_group), None);
        assert_eq!(router.reservations[&healthy_group], 20);
    }
}
