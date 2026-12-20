//! One accepted request: common ownership/control with private model numerical state.

use super::{
    GenerationOutput, H3Latents, H3Prediction, H3StepInput, execution, minimax_h3, runtime, wan,
};
use crate::residency::RequestLease;
use execution::{Control, Progress, Request};
use std::io;

pub(super) enum State {
    H3(minimax_h3::GenerationRequest),
    H3External(minimax_h3::External),
    Wan9(wan::Request<9>),
    Wan81(wan::Request<81>),
}

/// Owns model state and the context-wide request lease between every frontend call.
/// Drop, cancellation and failed operations release both immediately.
pub struct Session {
    state: Option<State>,
    lease: Option<RequestLease>,
}

impl Session {
    pub(super) fn new(state: State, lease: RequestLease) -> Self {
        Self {
            state: Some(state),
            lease: Some(lease),
        }
    }

    pub fn progress(&mut self) -> io::Result<Progress> {
        self.transfer()?;
        self.current()
    }

    pub fn timesteps(&mut self) -> io::Result<Vec<f32>> {
        self.transfer()?;
        Ok(match self.state.as_ref().ok_or_else(closed)? {
            State::H3(request) => request.timesteps(),
            State::Wan9(request) => request.timesteps().to_vec(),
            State::Wan81(request) => request.timesteps().to_vec(),
            State::H3External(_) => {
                return Err(invalid("external sessions use caller-supplied timesteps"));
            }
        })
    }

    pub fn latents(&mut self) -> io::Result<H3Latents> {
        self.transfer()?;
        match self.state.as_ref().ok_or_else(closed)? {
            State::H3(request) => Ok(request.latents()),
            _ => Err(invalid("latent row snapshots require managed H3")),
        }
    }

    /// Execute one managed prediction and solver update, using the same path as run/generate.
    pub async fn step<C: Control>(&mut self, control: &mut C) -> io::Result<Progress> {
        let result = async {
            self.transfer()?;
            control.checkpoint(self.current()?)?;
            self.step_inner().await?;
            let progress = self.current()?;
            control.checkpoint(progress)?;
            Ok(progress)
        }
        .await;
        self.retire_on_error(result)
    }

    /// H3's caller-controlled numerical boundary. Managed mode stages one velocity prediction;
    /// external mode requires complete row latents/times and leaves all solver policy to its caller.
    pub async fn predict<C: Control>(
        &mut self,
        input: Option<H3StepInput>,
        control: &mut C,
        decide: Option<&mut (dyn FnMut(Option<(f32, f32)>) -> io::Result<bool> + Send)>,
    ) -> io::Result<H3Prediction> {
        let result = async {
            self.transfer()?;
            control.checkpoint(self.current()?)?;
            let prediction = match (self.state.as_mut().ok_or_else(closed)?, input) {
                (State::H3(request), None) if decide.is_none() => {
                    request.predict().await?;
                    request.prediction()?
                }
                (State::H3External(request), Some(input)) => request.predict(input, decide).await?,
                _ => {
                    return Err(invalid(
                        "H3 prediction input/cache policy does not match the session mode",
                    ));
                }
            };
            control.checkpoint(self.current()?)?;
            Ok(prediction)
        }
        .await;
        self.retire_on_error(result)
    }

    /// Advance H3's managed solver using pending audio velocity and an optional video velocity.
    /// The override is a prediction, never an already updated latent.
    pub fn advance<C: Control>(
        &mut self,
        video_velocity: Option<Vec<f32>>,
        control: &mut C,
    ) -> io::Result<Progress> {
        let result = (|| {
            self.transfer()?;
            control.checkpoint(self.current()?)?;
            match self.state.as_mut().ok_or_else(closed)? {
                State::H3(request) => request.advance(video_velocity)?,
                _ => return Err(invalid("advance requires a managed H3 pending prediction")),
            }
            let progress = self.current()?;
            control.checkpoint(progress)?;
            Ok(progress)
        })();
        self.retire_on_error(result)
    }

    /// Consume a completed session. Only external H3 supplies final normalized latent rows.
    pub async fn decode<C: Control>(
        mut self,
        latents: Option<H3Latents>,
        control: &mut C,
    ) -> io::Result<GenerationOutput> {
        self.transfer()?;
        let progress = self.current()?;
        control.checkpoint(progress)?;
        let output = self.decode_inner(latents).await?;
        control.checkpoint(progress)?;
        Ok(output)
    }

    pub fn cancel(&mut self) {
        self.state = None;
        self.lease = None;
    }

    fn transfer(&mut self) -> io::Result<()> {
        self.lease.as_mut().ok_or_else(closed)?.transfer()
    }

    fn current(&self) -> io::Result<Progress> {
        Ok(match self.state.as_ref().ok_or_else(closed)? {
            State::H3(request) => request.progress(),
            State::H3External(request) => request.progress(),
            State::Wan9(request) => request.progress(),
            State::Wan81(request) => request.progress(),
        })
    }

    async fn step_inner(&mut self) -> io::Result<()> {
        match self.state.as_mut().ok_or_else(closed)? {
            State::H3(request) => Request::step(request).await,
            State::Wan9(request) => Request::step(request).await,
            State::Wan81(request) => Request::step(request).await,
            State::H3External(_) => Err(invalid("external H3 requires a typed prediction input")),
        }
    }

    async fn decode_inner(&mut self, latents: Option<H3Latents>) -> io::Result<GenerationOutput> {
        Ok(match (self.state.take().ok_or_else(closed)?, latents) {
            (State::H3(request), None) => runtime::canonical_h3(request.decode().await?),
            (State::H3External(request), Some(latents)) => {
                runtime::canonical_h3(request.decode(latents).await?)
            }
            (State::Wan9(request), None) => runtime::canonical_wan(Request::decode(request).await?),
            (State::Wan81(request), None) => {
                runtime::canonical_wan(Request::decode(request).await?)
            }
            _ => {
                return Err(invalid(
                    "final latent input does not match the session mode",
                ));
            }
        })
    }

    fn retire_on_error<T>(&mut self, result: io::Result<T>) -> io::Result<T> {
        if result.is_err() {
            self.cancel();
        }
        result
    }
}

impl Request for Session {
    type Output = GenerationOutput;
    fn validate(&mut self) -> io::Result<()> {
        self.transfer()
    }
    fn progress(&self) -> Progress {
        // Only the internal driver observes this after validate; public Session::progress is fallible.
        self.current()
            .expect("the driver validated this session before progress")
    }
    async fn step(&mut self) -> io::Result<()> {
        self.step_inner().await
    }
    async fn decode(mut self) -> io::Result<GenerationOutput> {
        self.decode_inner(None).await
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
fn closed() -> io::Error {
    invalid("diffusion session is closed")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cancelled_session_operations_and_generic_drain_return_errors_without_decode() {
        let mut session = Session {
            state: None,
            lease: None,
        };
        session.cancel();
        assert!(Session::progress(&mut session).is_err());
        assert!(futures_executor::block_on(session.step(&mut ())).is_err());
        assert!(futures_executor::block_on(execution::run(session, &mut ())).is_err());
    }
}
