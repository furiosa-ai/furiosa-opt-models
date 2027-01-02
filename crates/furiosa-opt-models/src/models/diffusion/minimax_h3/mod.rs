//! H3 execution on the pipeline's original four-chip device context.

pub(crate) use crate::checkpoint::config::minimax_h3::Inputs;

use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    embeddings::Chips, packing::DEFAULT_GATHER_ROWS,
};
use furiosa_opt_kernels::tensor::live::Rows;
use furiosa_opt_std::prelude::*;

pub(super) async fn settle_device_after(device: &Device, primary: crate::Error) -> crate::Error {
    match device.synchronize().await {
        Ok(()) => primary,
        Err(drain) => crate::Error::Internal(format!(
            "H3 operation failed ({primary}); accepted device work also failed while settling ({})",
            crate::Error::from(drain)
        )),
    }
}

mod audio;
mod components;
mod condition;
mod denoiser;
mod layout;
pub(crate) mod model;
mod parameters;
mod request;
mod text;
pub(crate) mod video;

pub(crate) use model::Model;
pub(crate) use parameters::HostParameters;
pub(crate) use request::{Prompt, Request};

/// Scheduler values for one H3 modality at one denoising step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModalityUpdate {
    time: f32,
    sigma_current: f32,
    sigma_next: f32,
}

impl ModalityUpdate {
    /// Check a scheduler update before it can be applied to an H3 session.
    pub fn new(time: f32, sigma_current: f32, sigma_next: f32) -> Result<Self, crate::Error> {
        if !time.is_finite()
            || !(0.0..=1.0).contains(&time)
            || !sigma_current.is_finite()
            || !sigma_next.is_finite()
            || sigma_current <= 0.0
            || sigma_next < 0.0
            || sigma_next > sigma_current
            || ((1.0 - sigma_current) - time).abs() > 1e-6
        {
            return Err(crate::Error::InvalidInput(format!(
                "H3 update requires finite time in [0, 1] and a nonincreasing nonnegative sigma transition; got time={time}, sigma_current={sigma_current}, sigma_next={sigma_next}"
            )));
        }
        Ok(Self {
            time,
            sigma_current,
            sigma_next,
        })
    }
}

/// Named video and audio scheduler values for one MiniMax H3 denoising step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EulerStep {
    pub video: ModalityUpdate,
    pub audio: ModalityUpdate,
}

impl EulerStep {
    fn validate(self) -> Result<(), crate::Error> {
        ModalityUpdate::new(
            self.video.time,
            self.video.sigma_current,
            self.video.sigma_next,
        )?;
        ModalityUpdate::new(
            self.audio.time,
            self.audio.sigma_current,
            self.audio.sigma_next,
        )?;
        Ok(())
    }
}

/// One request's MiniMax H3 latent state, retained on the device across denoising steps.
pub struct Session {
    inner: Option<model::Session>,
}

impl Session {
    pub(crate) fn from_inner(inner: model::Session) -> Self {
        Self { inner: Some(inner) }
    }

    /// Evaluate one denoising step and apply H3's exact FP32 Euler update on device.
    pub async fn step(
        &mut self,
        device: &mut Device,
        update: EulerStep,
    ) -> Result<(), crate::Error> {
        let mut inner = self
            .inner
            .take()
            .ok_or_else(|| crate::Error::InvalidInput("H3 session is closed".into()))?;
        inner.step(device, update).await?;
        self.inner = Some(inner);
        Ok(())
    }

    /// Copy final video and audio latents to host memory for an external decoder.
    pub async fn to_host(
        &mut self,
        device: &mut Device,
    ) -> Result<
        (
            crate::Tensor<crate::host::Dram>,
            crate::Tensor<crate::host::Dram>,
        ),
        crate::Error,
    > {
        let mut inner = self
            .inner
            .take()
            .ok_or_else(|| crate::Error::InvalidInput("H3 session is closed".into()))?;
        let result = inner.to_host(device).await;
        match result {
            Ok(output) => {
                self.inner = Some(inner);
                Ok(output)
            }
            Err(error) => Err(error),
        }
    }

    /// Decode HBM H3 latents through both VAEs without an intermediate host copy.
    pub async fn decode(
        &mut self,
        device: &mut Device,
    ) -> Result<
        (
            crate::Tensor<crate::device::Dram>,
            crate::Tensor<crate::device::Dram>,
        ),
        crate::Error,
    > {
        let mut inner = self
            .inner
            .take()
            .ok_or_else(|| crate::Error::InvalidInput("H3 session is closed".into()))?;
        let result = inner.decode(device).await;
        match result {
            Ok(output) => {
                self.inner = Some(inner);
                Ok(output)
            }
            Err(error) => Err(error),
        }
    }

    /// Release the request's NPU latent and prompt buffers.
    pub fn close(&mut self) {
        self.inner = None;
    }
}

/// Joined text, audio and video rows of one chip.
type JointRows = Rows<{ DEFAULT_GATHER_ROWS }>;
type KeySpans = Rows<20>;
type TextRows = Rows<512>;
type AudioRows = Rows<128>;
type VideoRows = Rows<9344>;

/// Bytes a chip of `device` gives up for one allocation of each of `sizes`, which count every chip.
fn occupied(device: &Device, sizes: impl IntoIterator<Item = usize>) -> usize {
    let alignment = device.memory().alignment();
    let chip = |size: usize| (size / Chips::SIZE).next_multiple_of(alignment);
    sizes.into_iter().map(chip).sum()
}

/// `host` once for each chip.
fn replicate<D: MaterializableScalar, E: M>(
    host: HostTensor<D, E>,
) -> HostTensor<D, m![{ Chips }, { E }]> {
    HostTensor::from_vec(host.into_vec().repeat(Chips::SIZE))
}

/// Upload a zero-filled fixed H3 buffer for padding or scratch that an HBM gather reads.
async fn zeros<D: MaterializableScalar, E: M>(
    device: &mut Device,
) -> Result<HbmTensor<D, Chips, E>, crate::Error> {
    Ok(replicate(HostTensor::<D, E>::zero())
        .to_hbm(&mut device.pdma)
        .await?)
}

#[cfg(test)]
mod tests {
    use super::{EulerStep, ModalityUpdate};

    #[test]
    fn validates_scheduler_values_and_time_sigma_consistency() {
        assert!(ModalityUpdate::new(0.8, 0.2, 0.1).is_ok());
        for values in [
            (f32::NAN, 0.2, 0.1),
            (1.1, 0.0, 0.0),
            (0.8, f32::INFINITY, 0.1),
            (0.8, 0.2, f32::NAN),
            (0.8, 0.2, 0.3),
            (0.8, 0.2, -0.1),
            (0.7, 0.2, 0.1),
            (1.0, 0.0, 0.0),
            (-0.1, 1.1, 1.0),
        ] {
            assert!(matches!(
                ModalityUpdate::new(values.0, values.1, values.2),
                Err(crate::Error::InvalidInput(_))
            ));
        }
        assert!(ModalityUpdate::new(0.8000005, 0.2, 0.1).is_ok());
    }

    #[test]
    fn validates_both_euler_modalities_before_a_step() {
        let valid = ModalityUpdate::new(0.8, 0.2, 0.1).unwrap();
        let invalid = ModalityUpdate {
            time: 0.8,
            sigma_current: 0.2,
            sigma_next: -0.1,
        };
        let update = EulerStep {
            video: valid,
            audio: invalid,
        };
        assert!(matches!(
            update.validate(),
            Err(crate::Error::InvalidInput(_))
        ));
    }
}
