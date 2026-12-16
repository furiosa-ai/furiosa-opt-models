//! Host-only scalar specialization of Diffusers' flow UniPC bh2 schedule.

use super::Steps;
use crate::models::config::{self, Absent, Constant, Disabled, Enabled, Literal};
use serde::Deserialize;
use std::io;

const TRAINING_COUNT: usize = 1000;
const TRAINING_STEPS: f64 = TRAINING_COUNT as f64;
const FLOW_SHIFT: f64 = 3.0;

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
    pub(super) timestep: i64,
    pub(super) sigma: f32,
    pub(super) correct: Update,
    pub(super) predict: Update,
}

impl Step {
    /// Raw training timestep for both guidance branches.
    pub fn timestep(&self) -> i64 {
        self.timestep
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
    config::compiled("flow_shift", flow_shift, FLOW_SHIFT)?;
    config::compiled("shift_terminal", shift_terminal.unwrap_or_default(), 0.)?;
    config::compiled("disable_corrector", disable_corrector, Vec::new())?;
    Ok(())
}

pub fn wan21(Steps(count): Steps) -> Vec<Step> {
    // Diffusers shifts a float64 linspace before forming integer timesteps
    // and narrowing the sigmas to FP32. Keep the original integer timesteps.
    let mut timesteps = Vec::with_capacity(count);
    let mut sigmas = Vec::with_capacity(count);
    let mut lambda = Vec::with_capacity(count);
    for i in 0..count {
        let sigma = 1.0 + i as f64 * ((1.0 / TRAINING_STEPS - 1.0) / count as f64);
        let shifted = FLOW_SHIFT * sigma / (1.0 + (FLOW_SHIFT - 1.0) * sigma);
        let shifted = if i == 0 { shifted - 1e-6 } else { shifted };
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
