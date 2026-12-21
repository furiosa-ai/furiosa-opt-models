//! H3 sigma schedules and request-local FP32 solvers.

use std::{io, str::FromStr};

/// The native contract for sigma boundaries that collapse after FP32 rounding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SchedulePolicy {
    #[default]
    Strict,
    UniqueConsecutive,
}

/// H3's positive-context flow solver, independently applied to each modality.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Solver {
    #[default]
    Euler,
    ResMultistep,
}

impl FromStr for Solver {
    type Err = io::Error;
    fn from_str(name: &str) -> io::Result<Self> {
        match name {
            "euler" => Ok(Self::Euler),
            "res_multistep" => Ok(Self::ResMultistep),
            _ => Err(invalid("H3 solver must be euler or res_multistep")),
        }
    }
}

impl FromStr for SchedulePolicy {
    type Err = io::Error;
    fn from_str(name: &str) -> io::Result<Self> {
        match name {
            "strict" => Ok(Self::Strict),
            "unique_consecutive" => Ok(Self::UniqueConsecutive),
            _ => Err(invalid(
                "H3 schedule policy must be strict or unique_consecutive",
            )),
        }
    }
}

/// Model settings translated from a frontend request without its framework types.
#[derive(Clone, Debug)]
pub struct Sampling {
    pub steps: usize,
    pub video_shift: Option<f64>,
    pub audio_shift: Option<f64>,
    pub solver: Solver,
    pub schedule_policy: SchedulePolicy,
    pub cache: Option<TeaCache>,
    pub refine: Option<f64>,
    pub retain_trajectory: bool,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            steps: 50,
            video_shift: None,
            audio_shift: None,
            solver: Solver::Euler,
            schedule_policy: SchedulePolicy::Strict,
            cache: None,
            refine: None,
            retain_trajectory: false,
        }
    }
}

/// H3 TeaCache scalar policy; the engine owns both decisions and retained tensor rows.
#[derive(Clone, Debug)]
pub struct TeaCache {
    pub threshold: f64,
    pub coefficients: [f64; 5],
}

impl Default for TeaCache {
    fn default() -> Self {
        Self {
            threshold: 0.17,
            coefficients: [
                2.283704065852778e3,
                -7.775977277886368e2,
                9.408414741359490e1,
                -4.232669906169421,
                2.173782527946167e-1,
            ],
        }
    }
}

impl TeaCache {
    pub(super) fn validate(&self) -> io::Result<()> {
        if !self.threshold.is_finite()
            || self.threshold <= 0.0
            || self.coefficients.iter().any(|c| !c.is_finite())
        {
            return Err(invalid(
                "H3 TeaCache requires a positive finite threshold and finite coefficients",
            ));
        }
        Ok(())
    }

    pub(super) fn decide(&self, accumulated: &mut f64, means: Option<(f32, f32)>) -> bool {
        let Some((difference, previous)) = means else {
            *accumulated = 0.0;
            return true;
        };
        // The scalar policy evaluates its denominator and ratio as BF16 before the FP64 polynomial.
        let denominator = furiosa_opt_std::prelude::bf16::from_f32(previous + 1e-8).to_f32();
        let ratio =
            f64::from(furiosa_opt_std::prelude::bf16::from_f32(difference / denominator).to_f32());
        let distance = self
            .coefficients
            .into_iter()
            .fold(0.0, |value, c| value * ratio + c);
        *accumulated += distance.abs();
        if *accumulated < self.threshold {
            false
        } else {
            *accumulated = 0.0;
            true
        }
    }
}

pub(super) struct Schedule {
    pub(super) sigmas: Vec<f32>,
    coefficients: Vec<Option<(f64, f64)>>,
    solver: Solver,
    previous: Option<Vec<f32>>,
    index: usize,
    start: usize,
}

impl Schedule {
    pub(super) fn new(
        steps: usize,
        shift: f64,
        solver: Solver,
        order: SchedulePolicy,
    ) -> io::Result<Self> {
        if steps == 0 || !shift.is_finite() || shift <= 0.0 {
            return Err(invalid(
                "H3 requires positive steps and a positive finite flow shift",
            ));
        }
        let points = steps
            .checked_add(1)
            .ok_or_else(|| invalid("H3 schedule size overflows"))?;
        let mut sigmas = Vec::new();
        sigmas.try_reserve_exact(points).map_err(io::Error::other)?;
        let interval = -1.0_f32 / steps as f32;
        for at in 0..=steps {
            // Symmetric endpoint evaluation matches the CPU FP32 linspace used by both frontends.
            let base = if at < points / 2 {
                1.0_f32 + interval * at as f32
            } else {
                -interval * (steps - at) as f32
            };
            let numerator = shift as f32 * base;
            let denominator = 1.0_f32 + (shift - 1.0) as f32 * base;
            let sigma = numerator / denominator;
            if order != SchedulePolicy::UniqueConsecutive || sigmas.last() != Some(&sigma) {
                sigmas.push(sigma);
            }
        }
        if sigmas.len() < 2
            || sigmas
                .iter()
                .any(|s| !s.is_finite() || !(0.0..=1.0).contains(s))
            || sigmas.windows(2).any(|s| s[0] <= s[1])
        {
            return Err(invalid(
                "H3 sigmas must be strictly decreasing finite values in [0,1]",
            ));
        }
        let coefficients = sigmas
            .windows(2)
            .enumerate()
            .map(|(at, pair)| {
                if at == 0 || pair[1] == 0.0 {
                    return None;
                }
                let current = f64::from(pair[0]);
                let h = (current / f64::from(pair[1])).ln();
                let c2 = (current / f64::from(sigmas[at - 1])).ln() / h;
                let phi1 = (-h).exp_m1() / -h;
                let phi2 = if h.abs() >= 1e-5 {
                    (phi1 - 1.0) / -h
                } else {
                    0.5 - h / 6.0 + h * h / 24.0 - h.powi(3) / 120.0
                };
                Some((h * (phi1 - phi2 / c2), h * phi2 / c2))
            })
            .collect();
        Ok(Self {
            sigmas,
            coefficients,
            solver,
            previous: None,
            index: 0,
            start: 0,
        })
    }

    pub(super) fn restart(&mut self, at: usize) {
        self.index = at;
        self.start = at;
        self.previous = None;
    }

    pub(super) fn timestep(&self) -> f32 {
        (1.0_f64 - f64::from(self.sigmas[self.index])) as f32
    }

    pub(super) fn update(&mut self, state: &mut [f32], velocity: &[f32]) -> io::Result<()> {
        if state.len() != velocity.len() || self.index >= self.coefficients.len() {
            return Err(invalid(
                "H3 solver requires matching rows and an unconsumed step",
            ));
        }
        let current = self.sigmas[self.index];
        let next = self.sigmas[self.index + 1];
        let sigma_t = 1.0_f32 - self.timestep();
        let mut denoised = Vec::with_capacity(state.len());
        for (&value, &prediction) in state.iter().zip(velocity) {
            let scaled = sigma_t * prediction;
            denoised.push(value + scaled);
        }
        let coefficient = (self.solver == Solver::ResMultistep && self.index != self.start)
            .then_some(self.coefficients[self.index])
            .flatten();
        if let Some((first, second)) = coefficient {
            let previous = self
                .previous
                .as_ref()
                .ok_or_else(|| invalid("H3 RES history is missing"))?;
            let ratio = (f64::from(next) / f64::from(current)) as f32;
            for ((value, &clean), &old) in state.iter_mut().zip(&denoised).zip(previous) {
                let base = ratio * *value;
                let predicted = first as f32 * clean;
                let corrected = second as f32 * old;
                *value = (base + predicted) + corrected;
            }
        } else if current != 0.0 {
            let ratio = next / current;
            let complement = 1.0_f32 - ratio;
            for (value, &clean) in state.iter_mut().zip(&denoised) {
                let base = ratio * *value;
                let prediction = complement * clean;
                *value = base + prediction;
            }
        }
        if state.iter().any(|v| !v.is_finite()) {
            return Err(invalid("H3 solver produced non-finite state"));
        }
        if self.solver == Solver::ResMultistep {
            self.previous = (self.index + 1 < self.coefficients.len()).then_some(denoised);
        }
        self.index += 1;
        Ok(())
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

pub(super) fn renoise(values: &mut [f32], noise: &[f32], sigma: f32) {
    for (value, &noise) in values.iter_mut().zip(noise) {
        let model = (1.0_f32 - sigma) * *value;
        let random = sigma * noise;
        *value = model + random;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigma_boundaries_match_independent_fp32_cpu_reference() {
        // Fixed IEEE-754 values from the CPU linspace and elementwise shift contracts.
        // PyTorch RangeFactoriesKernel.cpp uses symmetric start/end evaluation.
        type Reference = (usize, f64, &'static [usize], &'static [u32], &'static [u32]);
        let references: &[Reference] = &[
            (
                3,
                1.0,
                &[0, 1, 2, 3],
                &[0x3f800000, 0x3f2aaaaa, 0x3eaaaaab, 0x0],
                &[0x0, 0x3eaaaaac, 0x3f2aaaaa, 0x3f800000],
            ),
            (
                3,
                3.0,
                &[0, 1, 2, 3],
                &[0x3f800000, 0x3f5b6db6, 0x3f199999, 0x0],
                &[0x0, 0x3e124928, 0x3eccccce, 0x3f800000],
            ),
            (
                3,
                12.0,
                &[0, 1, 2, 3],
                &[0x3f800000, 0x3f75c28f, 0x3f5b6db6, 0x0],
                &[0x0, 0x3d23d710, 0x3e124928, 0x3f800000],
            ),
            (
                50,
                1.0,
                &[0, 1, 2, 13, 24, 25, 26, 37, 48, 49, 50],
                &[
                    0x3f800000, 0x3f7ae148, 0x3f75c28f, 0x3f3d70a4, 0x3f051eb8, 0x3f000000,
                    0x3ef5c28f, 0x3e851eb8, 0x3d23d70a, 0x3ca3d70a, 0x0,
                ],
                &[
                    0x0, 0x3ca3d700, 0x3d23d710, 0x3e851eb8, 0x3ef5c290, 0x3f000000, 0x3f051eb8,
                    0x3f3d70a4, 0x3f75c28f, 0x3f7ae148, 0x3f800000,
                ],
            ),
            (
                50,
                3.0,
                &[0, 1, 2, 13, 24, 25, 26, 37, 48, 49, 50],
                &[
                    0x3f800000, 0x3f7e4531, 0x3f7c7e3e, 0x3f65294a, 0x3f43c3c4, 0x3f400000,
                    0x3f3c14e5, 0x3f035e51, 0x3de38e38, 0x3d6c4ec5, 0x0,
                ],
                &[
                    0x0, 0x3bdd6780, 0x3c607080, 0x3dd6b5b0, 0x3e70f0f0, 0x3e800000, 0x3e87d636,
                    0x3ef9435e, 0x3f638e39, 0x3f713b14, 0x3f800000,
                ],
            ),
            (
                50,
                12.0,
                &[0, 1, 2, 13, 24, 25, 26, 37, 48, 49, 50],
                &[
                    0x3f800000, 0x3f7f90bb, 0x3f7f1d3b, 0x3f78b7bc, 0x3f6db6db, 0x3f6c4ec5,
                    0x3f6acd74, 0x3f4eec1a, 0x3eaaaaaa, 0x3e49714f, 0x0,
                ],
                &[
                    0x0, 0x3ade8a00, 0x3b62c500, 0x3ce90880, 0x3d924928, 0x3d9d89d8, 0x3da99460,
                    0x3e444f98, 0x3f2aaaab, 0x3f4da3ac, 0x3f800000,
                ],
            ),
        ];
        for &(steps, shift, indexes, expected_sigmas, expected_times) in references {
            let schedule =
                Schedule::new(steps, shift, Solver::Euler, SchedulePolicy::Strict).unwrap();
            for ((&index, &sigma), &time) in indexes.iter().zip(expected_sigmas).zip(expected_times)
            {
                assert_eq!(
                    schedule.sigmas[index].to_bits(),
                    sigma,
                    "steps={steps} shift={shift} index={index}"
                );
                assert_eq!(
                    ((1.0_f64 - f64::from(schedule.sigmas[index])) as f32).to_bits(),
                    time
                );
            }
        }
    }

    #[test]
    fn native_default_grids_share_one_euler_trajectory() {
        for shift in [3.0, 12.0] {
            let mut strict =
                Schedule::new(50, shift, Solver::Euler, SchedulePolicy::Strict).unwrap();
            let mut unique =
                Schedule::new(50, shift, Solver::Euler, SchedulePolicy::UniqueConsecutive).unwrap();
            assert_eq!(strict.sigmas, unique.sigmas);
            let mut a = [0.25, -1.0, 2.0];
            let mut b = a;
            for _ in 0..50 {
                strict.update(&mut a, &[0.125, 0.5, -0.25]).unwrap();
                unique.update(&mut b, &[0.125, 0.5, -0.25]).unwrap();
                assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
            }
        }
    }

    #[test]
    fn collapsed_native_sigmas_preserve_each_admission_contract() {
        assert!(Schedule::new(50, 1e12, Solver::Euler, SchedulePolicy::Strict).is_err());
        let schedule =
            Schedule::new(50, 1e12, Solver::Euler, SchedulePolicy::UniqueConsecutive).unwrap();
        assert_eq!(schedule.sigmas, [1.0, 0.0]);
    }

    #[test]
    fn euler_uses_the_flow_velocity_and_consumes_each_step_once() {
        let mut schedule = Schedule::new(2, 1.0, Solver::Euler, SchedulePolicy::Strict).unwrap();
        let mut state = [1.0];
        schedule.update(&mut state, &[2.0]).unwrap();
        assert_eq!(state, [2.0]);
        schedule.update(&mut state, &[-1.0]).unwrap();
        assert_eq!(state, [1.5]);
        assert!(schedule.update(&mut state, &[0.0]).is_err());
    }

    #[test]
    fn res_history_is_request_local_and_restart_discards_it() {
        let mut res = Schedule::new(3, 1.0, Solver::ResMultistep, SchedulePolicy::Strict).unwrap();
        let mut euler = Schedule::new(3, 1.0, Solver::Euler, SchedulePolicy::Strict).unwrap();
        let mut a = [1.0];
        let mut b = a;
        res.update(&mut a, &[2.0]).unwrap();
        euler.update(&mut b, &[2.0]).unwrap();
        assert_eq!(a, b);
        res.update(&mut a, &[-1.0]).unwrap();
        euler.update(&mut b, &[-1.0]).unwrap();
        assert_ne!(a, b);
        res.restart(1);
        assert!(res.previous.is_none());
        res.update(&mut a, &[0.5]).unwrap();
    }

    #[test]
    fn cache_reset_forces_full_computation_and_accumulation_is_request_local() {
        let cache = TeaCache {
            threshold: 0.75,
            coefficients: [0.0, 0.0, 0.0, 1.0, 0.0],
        };
        let mut accumulated = 99.0;
        assert!(cache.decide(&mut accumulated, None));
        assert_eq!(accumulated, 0.0);
        assert!(!cache.decide(&mut accumulated, Some((0.25, 1.0))));
        assert!(!cache.decide(&mut accumulated, Some((0.25, 1.0))));
        assert!(cache.decide(&mut accumulated, Some((0.25, 1.0))));
        assert_eq!(accumulated, 0.0);
    }

    #[test]
    fn refinement_restarts_both_modalities_at_their_own_sigmas() {
        let mut video = [1.0, -1.0];
        let mut audio = [4.0, 2.0];
        renoise(&mut video, &[3.0, 1.0], 0.5);
        renoise(&mut audio, &[2.0, 6.0], 0.25);
        assert_eq!(video, [2.0, 0.0]);
        assert_eq!(audio, [3.5, 3.0]);
    }
}
