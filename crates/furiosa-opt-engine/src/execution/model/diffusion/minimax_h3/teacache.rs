//! Request-local TeaCache decisions over the first block probe, matching the vLLM hook.

use crate::EngineError;
use crate::request::RequestContext;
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
        context: &RequestContext,
        cancel: &CancellationToken,
    ) -> Result<(bool, Vec<f32>), EngineError> {
        let mut state = std::mem::take(self);
        let config = config.clone();
        let (full, probe, updated) = crate::lifecycle::spawn_blocking(
            cancel,
            context.deadline(),
            "H3 TeaCache decision task",
            move || {
                let full = state.full(&probe, &config);
                Ok((full, probe, state))
            },
        )
        .await?;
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

    pub(super) fn reconstruct(
        probe: Vec<f32>,
        residual: Vec<f32>,
        dtype: furiosa_opt_models::Dtype,
        mut check: impl FnMut() -> Result<(), EngineError>,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<u8>), EngineError> {
        if probe.len() != residual.len() {
            return Err(EngineError::Device(
                "TeaCache probe and residual shapes differ".into(),
            ));
        }
        if !matches!(
            dtype,
            furiosa_opt_models::Dtype::Bf16 | furiosa_opt_models::Dtype::F32
        ) {
            return Err(EngineError::Unsupported(format!(
                "TeaCache does not support hidden dtype {dtype:?}"
            )));
        }
        let bytes_per_value = if dtype == furiosa_opt_models::Dtype::Bf16 {
            2
        } else {
            4
        };
        let mut bytes = Vec::with_capacity(probe.len() * bytes_per_value);
        for (index, (&probe_value, &residual_value)) in probe.iter().zip(&residual).enumerate() {
            if index % 16_384 == 0 {
                check()?;
            }
            let value = probe_value + residual_value;
            match dtype {
                furiosa_opt_models::Dtype::Bf16 => bytes.extend_from_slice(
                    &furiosa_opt_std::prelude::bf16::from_f32(value)
                        .to_bits()
                        .to_le_bytes(),
                ),
                furiosa_opt_models::Dtype::F32 => bytes.extend_from_slice(&value.to_le_bytes()),
                other => {
                    return Err(EngineError::Unsupported(format!(
                        "TeaCache does not support hidden dtype {other:?}"
                    )));
                }
            }
        }
        Ok((probe, residual, bytes))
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

    /// The stock H3 polynomial accumulates across skipped steps, resets on a full step, and
    /// reuses the last full-step residual between recomputations.
    #[test]
    fn stock_h3_cache_decisions_and_residuals_follow_a_multistep_sequence() {
        use furiosa_opt_models::Dtype;

        let config = crate::profiles::TeaCacheConfig::default();
        let mut state = TeaCacheState::default();
        let first = vec![1.0, 2.0];
        assert!(state.full(&first, &config));
        state.previous = Some(first);
        state.residual = Some(vec![0.25, -0.5]);

        let second = vec![1.05, 2.05];
        assert!(!state.full(&second, &config));
        let (second_probe, second_residual, second_bytes) = TeaCacheState::reconstruct(
            second.clone(),
            state.residual.clone().unwrap(),
            Dtype::F32,
            || Ok(()),
        )
        .unwrap();
        assert_eq!(second_probe, second);
        assert_eq!(second_residual, [0.25, -0.5]);
        assert_eq!(
            second_bytes,
            [1.3_f32.to_le_bytes(), 1.55_f32.to_le_bytes()].concat()
        );
        state.previous = Some(second);

        let third = vec![1.10, 2.10];
        assert!(state.full(&third, &config));
        state.previous = Some(third.clone());
        state.residual = Some(vec![-0.1, 0.2]);

        let fourth = vec![1.15, 2.15];
        assert!(!state.full(&fourth, &config));
        let (_, _, fourth_bytes) = TeaCacheState::reconstruct(
            fourth.clone(),
            state.residual.clone().unwrap(),
            Dtype::F32,
            || Ok(()),
        )
        .unwrap();
        assert_eq!(
            fourth_bytes,
            [1.05_f32.to_le_bytes(), 2.3500001_f32.to_le_bytes()].concat()
        );
        state.previous = Some(fourth);

        let fifth = vec![1.20, 2.20];
        assert!(state.full(&fifth, &config));
        assert_eq!(state.accumulated, 0.0);
    }

    #[test]
    fn reconstruction_matches_f32_and_bf16_native_input_bytes() {
        use furiosa_opt_models::Dtype;

        let (probe, residual, f32_bytes) =
            TeaCacheState::reconstruct(vec![1.25, -2.0], vec![0.5, 0.25], Dtype::F32, || Ok(()))
                .unwrap();
        assert_eq!(probe, [1.25, -2.0]);
        assert_eq!(residual, [0.5, 0.25]);
        assert_eq!(
            f32_bytes,
            [1.75_f32.to_le_bytes(), (-1.75_f32).to_le_bytes()].concat()
        );

        let (_, _, bf16_bytes) =
            TeaCacheState::reconstruct(vec![1.25], vec![0.5], Dtype::Bf16, || Ok(())).unwrap();
        assert_eq!(
            bf16_bytes,
            furiosa_opt_std::prelude::bf16::from_f32(1.75)
                .to_bits()
                .to_le_bytes()
        );
    }
}
