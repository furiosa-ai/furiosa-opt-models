//! Host-only scalar specialization of Diffusers' flow UniPC bh2 schedule.

use super::Steps;
use crate::models::config::{self, Absent, Constant, Disabled, Enabled, Literal};
use serde::Deserialize;
use std::io;

const TRAINING_COUNT: usize = 1000;
const TRAINING_STEPS: f64 = TRAINING_COUNT as f64;
const SNAPSHOT_SHIFT: f64 = 3.0;

/// Sampling policy for the checked Wan text-to-video checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Wan21,
    Wan22,
}

impl Profile {
    /// Denoising steps when the request omits the count.
    pub const fn default_steps(self) -> usize {
        match self {
            Self::Wan21 => 50,
            Self::Wan22 => 40,
        }
    }

    /// Expected expert boundary in model_index.json, as a fraction of training steps.
    pub const fn boundary_ratio(self) -> Option<f64> {
        match self {
            Self::Wan21 => None,
            Self::Wan22 => Some(0.875),
        }
    }

    /// Flow shift for the compiled 480p request shape.
    pub const fn flow_shift(self) -> f64 {
        match self {
            Self::Wan21 => SNAPSHOT_SHIFT,
            Self::Wan22 => 12.0,
        }
    }

    /// Guidance for the high-noise expert, or the single transformer.
    pub const fn guidance(self) -> f32 {
        match self {
            Self::Wan21 => 5.0,
            Self::Wan22 => 4.0,
        }
    }

    /// Guidance for the optional low-noise expert.
    pub const fn guidance_2(self) -> Option<f32> {
        match self {
            Self::Wan21 => None,
            Self::Wan22 => Some(3.0),
        }
    }

    /// Build one UniPC schedule spanning all experts.
    pub fn schedule(self, count: Steps) -> Vec<Step> {
        let count = count.count();
        let (start, end) = match self {
            Self::Wan21 => (1.0, 1.0 / TRAINING_STEPS),
            // A14B at 832 × 480 overrides the stored shift. Its unshifted
            // maximum is rounded to FP32 before the FP64 linspace to zero.
            Self::Wan22 => {
                let maximum = (1.0 - 1.0 / TRAINING_STEPS) as f32;
                (f64::from(maximum), 0.0)
            }
        };
        let shift = self.flow_shift();
        let interval = (end - start) / count as f64;
        let grid = (0..count).map(|i| {
            let sigma = start + i as f64 * interval;
            let shifted = shift * sigma / (1.0 + (shift - 1.0) * sigma);
            // Diffusers adjusts the first sigma only when log(1 - sigma)
            // would be singular or too close to it.
            if i == 0 && (shifted - 1.0).abs() < 1e-6 {
                shifted - 1e-6
            } else {
                shifted
            }
        });
        unipc(self, grid)
    }
}

#[derive(Deserialize)]
struct Scheduler {
    #[serde(rename = "_class_name")]
    class: Literal<"UniPCMultistepScheduler">,
    num_train_timesteps: Constant<TRAINING_COUNT>,
    flow_shift: f64,
    use_flow_sigmas: Enabled,
    #[serde(default)]
    use_karras_sigmas: Disabled,
    #[serde(default)]
    use_beta_sigmas: Disabled,
    #[serde(default)]
    use_exponential_sigmas: Disabled,
    #[serde(default)]
    use_dynamic_shifting: Disabled,
    shift_terminal: Option<f64>,
    prediction_type: Literal<"flow_prediction">,
    solver_type: Literal<"bh2">,
    solver_order: Constant<2>,
    predict_x0: Enabled,
    lower_order_final: Enabled,
    final_sigmas_type: Literal<"zero">,
    thresholding: Disabled,
    disable_corrector: Vec<usize>,
    #[serde(default)]
    solver_p: Absent,
}

/// Coefficients and the raw training timestep of one UniPC update.
pub struct Step {
    profile: Profile,
    timestep: i64,
    pub(super) sigma: f32,
    pub(super) correct: Update,
    pub(super) predict: Update,
}

impl Step {
    /// Raw training timestep for both guidance branches.
    pub fn timestep(&self) -> i64 {
        self.timestep
    }

    /// Whether both guidance branches use the second transformer.
    pub fn is_low_noise(&self) -> bool {
        self.profile
            .boundary_ratio()
            .is_some_and(|ratio| (self.timestep as f64) < ratio * TRAINING_STEPS)
    }

    pub(super) fn guidance(&self) -> f32 {
        if self.is_low_noise() {
            self.profile.guidance_2().unwrap_or(self.profile.guidance())
        } else {
            self.profile.guidance()
        }
    }
}

/// Update from the source sample and x0 estimate. The model coefficient is
/// minus alpha times expm1(-h). The slopes multiply the
/// differences of x0 estimates from the source estimate. The earlier slope
/// includes the division by the relative lambda interval, which is scalar.
pub(super) struct Update {
    pub(super) sample: f32,
    pub(super) model: f32,
    pub(super) earlier: f32,
    pub(super) current: f32,
}

impl Update {
    const IDENTITY: Self = Self {
        sample: 1.0,
        model: 0.0,
        earlier: 0.0,
        current: 0.0,
    };
}

/// Check that the snapshot uses the flow UniPC profile compiled into this sampler.
pub fn validate_scheduler(document: &serde_json::Value) -> io::Result<()> {
    let Scheduler {
        class: Literal,
        num_train_timesteps: Constant,
        flow_shift,
        use_flow_sigmas: Enabled,
        use_karras_sigmas: Disabled,
        use_beta_sigmas: Disabled,
        use_exponential_sigmas: Disabled,
        use_dynamic_shifting: Disabled,
        shift_terminal,
        prediction_type: Literal,
        solver_type: Literal,
        solver_order: Constant,
        predict_x0: Enabled,
        lower_order_final: Enabled,
        final_sigmas_type: Literal,
        thresholding: Disabled,
        disable_corrector,
        solver_p: Absent,
    } = config::parse(document)?;
    config::compiled("flow_shift", flow_shift, SNAPSHOT_SHIFT)?;
    config::compiled("shift_terminal", shift_terminal.unwrap_or_default(), 0.)?;
    config::compiled("disable_corrector", disable_corrector, Vec::new())?;
    Ok(())
}

/// Wan 2.1 T2V 14B schedule.
pub fn wan21(count: Steps) -> Vec<Step> {
    Profile::Wan21.schedule(count)
}

fn unipc(profile: Profile, grid: impl ExactSizeIterator<Item = f64>) -> Vec<Step> {
    let count = grid.len();
    let mut timesteps = Vec::with_capacity(count);
    let mut sigmas = Vec::with_capacity(count);
    let mut lambda = Vec::with_capacity(count);
    for shifted in grid {
        // Derive integer timesteps before narrowing sigmas to FP32. Distinct
        // solver steps can share a training timestep on long A14B schedules.
        timesteps.push((shifted * TRAINING_STEPS) as i64);
        let sigma = shifted as f32;
        sigmas.push(sigma);
        lambda.push((1.0 - sigma).ln() - sigma.ln());
    }

    let mut steps = Vec::with_capacity(count);
    for (i, timestep) in timesteps.into_iter().enumerate() {
        let correct = match i {
            0 => Update::IDENTITY,
            1 => transition(&sigmas, &lambda, 0, 1, 0.0, 0.5),
            _ => {
                // UniC at i uses the preceding predictor's order. At order
                // two, solve the bh2 2x2 system with rows [1, 1], [r, 1].
                let h = lambda[i] - lambda[i - 1];
                let r = (lambda[i - 2] - lambda[i - 1]) / h;
                let hh = -h;
                let bh = hh.exp_m1();
                let phi2 = bh / hh - 1.0;
                let b0 = phi2 / bh;
                let b1 = (phi2 / hh - 0.5) * 2.0 / bh;
                let rho_earlier = (b0 - b1) / (1.0 - r);
                transition(
                    &sigmas,
                    &lambda,
                    i - 1,
                    i,
                    rho_earlier / r,
                    b0 - rho_earlier,
                )
            }
        };
        let predict = if i + 1 == count {
            // The caller takes the analytic zero-sigma, order-one result.
            // There is no finite lambda for the appended terminal sigma.
            Update::IDENTITY
        } else {
            let earlier = if i == 0 {
                0.0
            } else {
                // Diffusers' order-two UniP uses rho_p = 1/2.
                let r = (lambda[i - 1] - lambda[i]) / (lambda[i + 1] - lambda[i]);
                0.5 / r
            };
            transition(&sigmas, &lambda, i, i + 1, earlier, 0.0)
        };
        steps.push(Step {
            profile,
            timestep,
            sigma: sigmas[i],
            correct,
            predict,
        });
    }
    steps
}

fn transition(
    sigmas: &[f32],
    lambda: &[f32],
    from: usize,
    to: usize,
    earlier: f32,
    current: f32,
) -> Update {
    let h = lambda[to] - lambda[from];
    Update {
        sample: sigmas[to] / sigmas[from],
        model: -(1.0 - sigmas[to]) * (-h).exp_m1(),
        earlier,
        current,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wan22_follows_the_shifted_flow_grid() {
        let profile = Profile::Wan22;
        let steps = profile.schedule(Steps::try_from(profile.default_steps()).unwrap());
        assert_eq!(steps.len(), 40);
        // Diffusers flow UniPC with the native A14B endpoints and shift 12.
        assert_eq!(steps[0].sigma, 0.999_916_6);
        assert_eq!(
            [0usize, 25, 26, 39].map(|i| steps[i].timestep()),
            [999, 877, 865, 235]
        );
        assert_eq!(steps.iter().position(Step::is_low_noise), Some(26));

        let long = profile.schedule(Steps::try_from(128).unwrap());
        assert_eq!(long.len(), 128);
        assert_eq!([long[0].timestep(), long[1].timestep()], [999, 999]);
        assert!(long[0].sigma > long[1].sigma);
    }

    #[test]
    fn guidance_switches_with_the_expert_below_the_boundary() {
        for (profile, count, index, timestep, low, guidance) in [
            (Profile::Wan21, 2, 1usize, 750, false, 5.0),
            (Profile::Wan22, 27, 17, 875, false, 4.0),
            (Profile::Wan22, 19, 12, 874, true, 3.0),
        ] {
            let steps = profile.schedule(Steps::try_from(count).unwrap());
            let step = &steps[index];
            assert_eq!(step.timestep(), timestep);
            assert_eq!(step.is_low_noise(), low);
            assert_eq!(step.guidance(), guidance);
        }
    }

    #[test]
    fn accepts_flow_unipc_and_rejects_incompatible_schedules() {
        let profile = serde_json::json!({
            "_class_name": "UniPCMultistepScheduler",
            "num_train_timesteps": 1000,
            "flow_shift": 3.0,
            "use_flow_sigmas": true,
            "prediction_type": "flow_prediction",
            "solver_type": "bh2",
            "solver_order": 2,
            "predict_x0": true,
            "lower_order_final": true,
            "final_sigmas_type": "zero",
            "thresholding": false,
            "disable_corrector": [],
            "solver_p": null
        });
        validate_scheduler(&profile).unwrap();
        for (field, bad) in [
            ("flow_shift", serde_json::json!(5.0)),
            ("disable_corrector", serde_json::json!([0])),
            ("solver_order", serde_json::json!(3)),
            ("use_karras_sigmas", serde_json::json!(true)),
            ("shift_terminal", serde_json::json!(0.1)),
        ] {
            let mut input = profile.clone();
            input[field] = bad;
            let error = validate_scheduler(&input).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::Unsupported);
            assert!(error.to_string().contains(field), "{error}");
        }
    }
}

#[cfg(test)]
mod answer_keys {
    use super::*;

    /// Diffusers' published Wan2.1 grid: u=1-999*i/(1000*N), sigma=3u/(1+2u).
    /// Values were evaluated independently as rationals, then rounded once to FP32.
    #[test]
    fn published_wan21_timesteps_and_fp32_sigmas() {
        let steps = Profile::Wan21.schedule(Steps::try_from(1).unwrap());
        for (index, timestep, bits) in [(0, 999, 0x3f7fffef_u32)] {
            assert_eq!(steps[index].timestep(), timestep);
            assert_eq!(steps[index].sigma.to_bits(), bits);
        }
        let steps = Profile::Wan21.schedule(Steps::try_from(3).unwrap());
        for (index, timestep, bits) in [
            (0, 999, 0x3f7fffef_u32),
            (1, 857, 0x3f5b79c0_u32),
            (2, 600, 0x3f19c8c0_u32),
        ] {
            assert_eq!(steps[index].timestep(), timestep);
            assert_eq!(steps[index].sigma.to_bits(), bits);
        }
        let steps = Profile::Wan21.schedule(Steps::try_from(50).unwrap());
        for (index, timestep, bits) in [
            (0, 999, 0x3f7fffef_u32),
            (1, 993, 0x3f7e45a3_u32),
            (25, 750, 0x3f401890_u32),
            (48, 113, 0x3de89a77_u32),
            (49, 60, 0x3d776ba4_u32),
        ] {
            assert_eq!(steps[index].timestep(), timestep);
            assert_eq!(steps[index].sigma.to_bits(), bits);
        }
        let steps = Profile::Wan21.schedule(Steps::try_from(128).unwrap());
        for (index, timestep, bits) in [
            (0, 999, 0x3f7fffef_u32),
            (1, 997, 0x3f7f549d_u32),
            (63, 756, 0x3f4194d4_u32),
            (64, 750, 0x3f401890_u32),
            (126, 48, 0x3d4588bf_u32),
            (127, 25, 0x3cd4a3ba_u32),
        ] {
            assert_eq!(steps[index].timestep(), timestep);
            assert_eq!(steps[index].sigma.to_bits(), bits);
        }
    }
}
