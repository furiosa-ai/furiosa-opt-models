//! Request-local flow UniPC history and launch order for Wan 2.1.

use super::Request;
use crate::forward_four;
use furiosa_opt_models::models::diffusion::wan::{
    sampling::{self, Advance, Estimate, Latent, Scalars, Step, Steps},
    stages::{Conditioning, Timestep, step_input},
};
use furiosa_opt_std::prelude::*;
use std::io;

/// Each solver update travels with the corresponding row of the projected timetable.
pub(super) type Schedule = std::vec::IntoIter<(Step, Timestep)>;

pub(super) struct History<R: AxisName> {
    // The previous corrector's output, before the predictor advances it.
    base: Latent<R>,
    model: Latent<R>,
    older_model: Option<Latent<R>>,
}

/// Project all timesteps in one launch and borrow the resulting rows without copying HBM.
pub(super) async fn prepare(
    device: &mut Device,
    conditioning: &Conditioning,
    count: Steps,
) -> io::Result<Schedule> {
    let steps = sampling::wan21(count);
    let times: Vec<_> = steps.iter().map(|step| step.timestep() as f32).collect();
    let input = step_input(device, &times).await?;
    let projected = device
        .launch(forward_four, (conditioning, (), &mut (), &input))
        .await
        .map_err(io::Error::other)?;
    let rows = Timestep::rows(projected, count);
    steps
        .into_iter()
        .zip(rows)
        .map(|(step, time)| Ok((step, time?)))
        .collect::<io::Result<Vec<_>>>()
        .map(Vec::into_iter)
}

impl<const F: usize> Request<'_, F> {
    /// Raw diffusion timestep that the next call to step will consume.
    pub fn timestep(&self) -> Option<i64> {
        self.steps
            .as_slice()
            .first()
            .map(|(step, _)| step.timestep())
    }

    /// Run both guidance branches, BF16 guidance and one FP32 UniPC update.
    /// Advance the schedule and history only after the last launch succeeds.
    pub async fn step(&mut self) -> io::Result<()> {
        let ((step, time), remaining) = self.steps.as_slice().split_first().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "Wan schedule is exhausted")
        })?;
        let device = &mut *self.device;
        let (positive, negative) = self
            .denoiser
            .predict(
                device,
                &self.pipeline.weights.transformer,
                time,
                &self.latent,
            )
            .await?;
        let scalars: Scalars = sampling::coefficients(step)
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        let model = device
            .launch(
                forward_four,
                (
                    &Estimate,
                    (),
                    &mut (),
                    (&self.latent, &positive, &negative, &scalars),
                ),
            )
            .await
            .map_err(io::Error::other)?;

        if remaining.is_empty() {
            // With terminal sigma zero, the order-one predictor returns the clean estimate.
            self.latent = model;
            self.history = None;
        } else {
            let (last, previous, older) = match &self.history {
                Some(history) => (
                    &history.base,
                    &history.model,
                    history.older_model.as_ref().unwrap_or(&history.model),
                ),
                None => (&self.latent, &model, &model),
            };
            let (next, base) = device
                .launch(
                    forward_four,
                    (
                        &Advance,
                        (),
                        &mut (),
                        ((last, previous, older, &model), &scalars),
                    ),
                )
                .await
                .map_err(io::Error::other)?;
            let older_model = self.history.take().map(|history| history.model);
            self.history = Some(History {
                base,
                model,
                older_model,
            });
            self.latent = next;
        }
        self.steps.next();
        Ok(())
    }
}
