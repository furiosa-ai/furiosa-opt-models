//! The projection around spatial attention, into the attention's layout and back to the input's
//! shape.

use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Projects the input into the body's layout, runs the body and restores the input's shape.
#[derive(DeviceSend)]
pub struct Projection<Project, Body, Restore> {
    pub project: Project,
    pub body: Body,
    pub restore: Restore,
}

impl<X, Y, Z, S, O, Project, Body, Restore> Module<&X> for Projection<Project, Body, Restore>
where
    Project: for<'x> Module<&'x X, Output = (Y, S)>,
    Body: Module<Y, Output = Z>,
    Restore: for<'z> Module<(&'z Z, S), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &X) -> O {
        let (hidden, shape) = self.project.forward(&mut *device, input);
        let hidden = self.body.forward(&mut *device, hidden);
        self.restore.forward(device, (&hidden, shape))
    }
}

/// The body takes the projected rows; the state is its slot.
impl<X, Y, Z, S, O, BodyState, Project, Body, Restore, Env> Module<(&X, Env, BodyState)>
    for Projection<Project, Body, Restore>
where
    Project: for<'x> Module<&'x X, Output = (Y, S)>,
    Body: Module<(Y, Env, BodyState), Output = Z>,
    Restore: for<'z> Module<(&'z Z, S), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, env, state): (&X, Env, BodyState)) -> O {
        let (hidden, shape) = self.project.forward(&mut *device, input);
        let hidden = self.body.forward(&mut *device, (hidden, env, state));
        self.restore.forward(device, (&hidden, shape))
    }
}
