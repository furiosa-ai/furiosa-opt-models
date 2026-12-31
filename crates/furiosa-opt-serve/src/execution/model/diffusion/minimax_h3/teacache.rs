//! Request-local TeaCache decisions over the first block probe, matching the vLLM hook.

use crate::{cpu::CpuWorkLimiter, request::RequestContext};
use std::io;
use tokio_util::sync::CancellationToken;

#[derive(Default)]
pub(crate) struct TeaCacheState {
    pub(super) previous: Option<Vec<f32>>,
    pub(super) residual: Option<Vec<f32>>,
    accumulated: f64,
}

impl TeaCacheState {
    pub(super) async fn evaluate(
        &mut self,
        probe: Vec<f32>,
        config: &crate::profiles::TeaCacheConfig,
        cpu_workers: &CpuWorkLimiter,
        context: &RequestContext,
        cancel: &CancellationToken,
    ) -> io::Result<(bool, Vec<f32>)> {
        let mut state = std::mem::take(self);
        let config = config.clone();
        let (full, probe, updated) = cpu_workers
            .spawn_blocking(
                cancel,
                context.deadline(),
                "H3 TeaCache decision task",
                move || {
                    let full = state.full(&probe, &config);
                    Ok((full, probe, state))
                },
            )
            .await
            .map_err(io::Error::other)?;
        *self = updated;
        Ok((full, probe))
    }

    pub(super) fn full(&mut self, probe: &[f32], config: &crate::profiles::TeaCacheConfig) -> bool {
        let Some(previous) = &self.previous else {
            self.accumulated = 0.0;
            return true;
        };
        if previous.len() != probe.len() || probe.is_empty() || self.residual.is_none() {
            return true;
        }
        let difference = probe
            .iter()
            .zip(previous)
            .map(|(&a, &b)| f64::from((a - b).abs()))
            .sum::<f64>()
            / probe.len() as f64;
        let magnitude =
            previous.iter().map(|v| f64::from(v.abs())).sum::<f64>() / previous.len() as f64;
        let distance = difference / (magnitude + 1e-8);
        let scaled = config
            .coefficients
            .iter()
            .fold(0.0, |value, &coefficient| value * distance + coefficient);
        self.accumulated += scaled.abs();
        if !self.accumulated.is_finite() || self.accumulated >= config.rel_l1_thresh {
            self.accumulated = 0.0;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn first_probe_and_threshold_crossing_compute_in_full() {
        let config = crate::profiles::TeaCacheConfig {
            rel_l1_thresh: 0.2,
            coefficients: [0.0, 0.0, 0.0, 1.0, 0.0],
        };
        let mut state = TeaCacheState::default();
        assert!(state.full(&[1.0, 1.0], &config));
        state.previous = Some(vec![1.0, 1.0]);
        state.residual = Some(vec![0.5, 0.5]);
        assert!(!state.full(&[1.05, 1.05], &config));
        assert!(state.full(&[1.3, 1.3], &config));
        assert!(!state.full(&[1.0, 1.0], &config));
    }
}
