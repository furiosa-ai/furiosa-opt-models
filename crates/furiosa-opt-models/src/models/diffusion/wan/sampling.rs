//! Wan's flow UniPC schedules and device operations.
//!
//! Latents, predictions and solver history use the compact chip-local patch
//! layout of the denoiser readout.

use super::Chips;
use super::readout::PatchValues;
use super::stages::StepRows;
use furiosa_opt_std::prelude::*;
use std::io;

pub use kernel::{Advance, Estimate, Scalars, coefficients};
pub use schedule::{Profile, Step, validate_scheduler, wan21};

mod kernel;
mod schedule;

/// Training timesteps in the Wan scheduler configuration.
pub(super) const TRAINING_COUNT: usize = 1000;

/// Number of denoising steps when a Wan 2.1 request omits the count.
pub const DEFAULT_STEPS: usize = Profile::Wan21.default_steps();

/// A nonempty schedule that fits the timestep projection in one batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Steps(usize);

impl Steps {
    pub const MAX: usize = StepRows::SIZE;

    pub(super) fn count(self) -> usize {
        self.0
    }
}

impl TryFrom<usize> for Steps {
    type Error = io::Error;

    fn try_from(steps: usize) -> io::Result<Self> {
        if !(1..=Self::MAX).contains(&steps) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Wan steps must be in 1..={}, got {steps}", StepRows::SIZE),
            ));
        }
        Ok(Self(steps))
    }
}

/// FP32 [local rows, patch values] with the readout's [dy, dx, channel] order.
pub type Latent<R> = HbmTensor<f32, Chips, m![R, PatchValues]>;

/// Require a nonempty chip-local row axis consisting of complete sampler tiles.
const fn validate_rows<R: AxisName>() {
    const {
        assert!(R::SIZE > 0 && R::SIZE.is_multiple_of(kernel::TILE_ROWS));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timesteps(count: usize) -> Vec<i64> {
        wan21(Steps::try_from(count).unwrap())
            .iter()
            .map(Step::timestep)
            .collect()
    }

    #[test]
    fn requested_steps_span_the_full_denoising_schedule() {
        for count in 1..=StepRows::SIZE {
            let times = timesteps(count);
            assert_eq!(times.len(), count);
            assert_eq!(times[0], 999);
            assert!(times.windows(2).all(|pair| pair[0] > pair[1]));
            assert!(times[count - 1] > 0);
            if count.is_multiple_of(2) {
                // The midpoint of the flow grid is 0.5005 before shift 3.
                assert_eq!(times[count / 2], 750);
            }
        }
    }

    #[test]
    fn default_and_twenty_step_requests_agree_at_shared_timesteps() {
        let default = timesteps(DEFAULT_STEPS);
        let short = timesteps(20);
        assert_eq!(default.len(), 50);
        assert!(default.iter().step_by(5).eq(short.iter().step_by(2)));
    }

    #[test]
    fn rejects_empty_and_oversized_schedules() {
        for count in [0, StepRows::SIZE + 1, usize::MAX] {
            let error = Steps::try_from(count).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert!(
                error.to_string().contains("steps must be in 1..="),
                "{error}"
            );
        }
    }
}
