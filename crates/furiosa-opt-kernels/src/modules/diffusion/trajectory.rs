//! Numerical trajectories: solver steps over predictions, guidance, noise-regime experts and
//! cascades of trajectories.

use crate::Module;
use furiosa_opt_std::prelude::*;

/// FP32 values of a sample, a prediction or a schedule coefficient.
pub type Values<S> = HbmTensor<f32, m![1], S>;

/// Applies prediction and solver updates along a trajectory, with one shared condition.
#[derive(Clone, DeviceSend)]
pub struct Sampler<Predict, Update> {
    pub predict: Predict,
    pub update: Update,
}

impl<'c, X, Y, C, P, U, J, Predict, Update> Module<(X, (&'c C, J))> for Sampler<Predict, Update>
where
    J: IntoIterator<Item = (P, U)>,
    Predict: for<'x> Module<(&'x X, (&'c C, P)), Output = Y>,
    Update: Module<(X, Y, U), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (latent, (condition, steps)): (X, (&'c C, J)),
    ) -> Self::Output {
        steps
            .into_iter()
            .fold(latent, |latent, (predict, operands)| {
                let predicted = self
                    .predict
                    .forward(&mut *device, (&latent, (condition, predict)));
                self.update
                    .forward(&mut *device, (latent, predicted, operands))
            })
    }
}

/// The state holds the prediction's slot; every step takes it again, so it holds no borrowed state.
impl<'c, X, Y, C, P, U, J, PredictState, Predict, Update, Env: Copy>
    Module<((X, (&'c C, J)), Env, &mut PredictState)> for Sampler<Predict, Update>
where
    J: IntoIterator<Item = (P, U)>,
    Predict: for<'x, 's> Module<((&'x X, (&'c C, P)), Env, &'s mut PredictState), Output = Y>,
    Update: Module<(X, Y, U), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        ((latent, (condition, steps)), env, prediction): ((X, (&'c C, J)), Env, &mut PredictState),
    ) -> Self::Output {
        steps
            .into_iter()
            .fold(latent, |latent, (predict, operands)| {
                let predicted = self.predict.forward(
                    &mut *device,
                    ((&latent, (condition, predict)), env, &mut *prediction),
                );
                self.update
                    .forward(&mut *device, (latent, predicted, operands))
            })
    }
}

/// Combines the predictions of several independently conditioned branches.
#[derive(Clone, DeviceSend)]
pub struct Guider<Predict, Combine> {
    pub predict: Predict,
    pub combine: Combine,
}

impl<'c, X, Y, O, C, B, G, Predict, Combine, const N: usize> Module<(&X, (&'c [C; N], ([B; N], G)))>
    for Guider<Predict, Combine>
where
    Predict: for<'x> Module<(&'x X, (&'c C, B)), Output = Y>,
    Combine: Module<([Y; N], G), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (latent, (conditions, (branches, guidance))): (&X, (&'c [C; N], ([B; N], G))),
    ) -> O {
        const {
            assert!(N > 0, "guidance requires a prediction");
        }
        let mut index = 0;
        let predictions = branches.map(|branch| {
            let condition = &conditions[index];
            index += 1;
            self.predict
                .forward(&mut *device, (latent, (condition, branch)))
        });
        self.combine.forward(device, (predictions, guidance))
    }
}

/// The state is one prediction slot a branch.
impl<'c, X, Y, O, C, B, G, PredictState, Predict, Combine, const N: usize, Env: Copy>
    Module<((&X, (&'c [C; N], ([B; N], G))), Env, &mut [PredictState; N])>
    for Guider<Predict, Combine>
where
    Predict: for<'x, 's> Module<((&'x X, (&'c C, B)), Env, &'s mut PredictState), Output = Y>,
    Combine: Module<([Y; N], G), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        ((latent, (conditions, (branches, guidance))), env, state): (
            (&X, (&'c [C; N], ([B; N], G))),
            Env,
            &mut [PredictState; N],
        ),
    ) -> O {
        const {
            assert!(N > 0, "guidance requires a prediction");
        }
        let mut index = 0;
        let predictions = branches.map(|branch| {
            let (condition, slot) = (&conditions[index], &mut state[index]);
            index += 1;
            self.predict
                .forward(&mut *device, ((latent, (condition, branch)), env, slot))
        });
        self.combine.forward(device, (predictions, guidance))
    }
}

/// A launch's context for one solver update: the sample, the prediction and the solver's timestep.
#[derive(DeviceSend)]
pub struct Context<S: M, T> {
    pub sample: Values<S>,
    pub prediction: Values<S>,
    pub timestep: T,
}

/// Deterministic DDIM updates from an epsilon prediction and explicit timestep indices.
pub mod ddim {
    use super::{Context, Values};
    use crate::Module;
    use furiosa_opt_std::prelude::*;
    use std::{borrow::Borrow, marker::PhantomData};

    type Coefficient = Values<m![1 # 8]>;

    /// Current training index and the previous index; a negative previous index ends the
    /// trajectory.
    #[derive(DeviceSend)]
    pub struct Timestep {
        pub current: HbmTensor<i32, m![1], m![1]>,
        pub previous: HbmTensor<i32, m![1], m![1]>,
    }

    #[derive(DeviceSend)]
    pub struct Update<S, Training: AxisName> {
        pub(crate) alpha: Values<m![Training]>,
        pub(crate) terminal: Coefficient,
        pub(crate) limit: Coefficient,
        pub(crate) shape: PhantomData<S>,
    }

    impl<S, Training: AxisName> Update<S, Training> {
        pub fn new(alpha: Values<m![Training]>, terminal: Coefficient, limit: Coefficient) -> Self {
            Self {
                alpha,
                terminal,
                limit,
                shape: PhantomData,
            }
        }
    }

    /// One DDIM step: `sqrt(p) c + sqrt(1 - p) e` with `c = clamp((x - sqrt(1 - a) e) / sqrt(a),
    /// ±limit)`, `a`/`p` the current/previous alphas (`terminal` past the end), `e` the noise.
    impl<S: M, Training: AxisName, X: Borrow<Values<S>>, Y: Borrow<Values<S>>, J: Borrow<Timestep>>
        Module<(X, Y, J)> for Update<S, Training>
    {
        type Output = Values<S>;

        fn forward(&self, _: &mut Device, _: (X, Y, J)) -> Self::Output {
            todo!("NPU DDIM step")
        }
    }

    /// The sample, the prediction and the timestep a launch's context holds.
    impl<S: M, Training: AxisName> Module<&mut Context<S, Timestep>> for Update<S, Training> {
        type Output = Values<S>;

        fn forward(&self, device: &mut Device, context: &mut Context<S, Timestep>) -> Values<S> {
            self.forward(
                device,
                (&context.sample, &context.prediction, &context.timestep),
            )
        }
    }
}

/// Deterministic Euler integration of a velocity field along an explicit sigma schedule.
pub mod flow_match {
    use super::{Context, Values};
    use crate::Module;
    use furiosa_opt_std::prelude::*;
    use std::{borrow::Borrow, marker::PhantomData};

    #[derive(DeviceSend)]
    pub struct Timestep {
        pub current: Values<m![1]>,
        pub next: Values<m![1]>,
    }

    #[derive(DeviceSend)]
    pub struct Update<S>(pub PhantomData<S>);

    impl<S: M, X: Borrow<Values<S>>, Y: Borrow<Values<S>>, T: Borrow<Timestep>> Module<(X, Y, T)>
        for Update<S>
    {
        type Output = Values<S>;

        fn forward(&self, _: &mut Device, _: (X, Y, T)) -> Self::Output {
            todo!("NPU Euler sample + (next_sigma - current_sigma) * velocity")
        }
    }

    /// The sample, the prediction and the timestep a launch's context holds.
    impl<S: M> Module<&mut Context<S, Timestep>> for Update<S> {
        type Output = Values<S>;

        fn forward(&self, device: &mut Device, context: &mut Context<S, Timestep>) -> Values<S> {
            self.forward(
                device,
                (&context.sample, &context.prediction, &context.timestep),
            )
        }
    }
}
