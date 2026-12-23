//! Attention over this call's queries, keys and values alone, without a cache.

use super::Context;
use crate::Module;
use crate::load::Load;
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Attends to Q/K/V from this call only, without a cache, then projects the attended rows; each
/// child reads under the names its family gives it.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Qkv, Attend, Project))]
pub struct Full<Qkv, Attend, Project> {
    #[load(rename = "")]
    pub qkv: Qkv,
    #[load(rename = "")]
    pub attend: Attend,
    #[load(rename = "")]
    pub output: Project,
}

impl<'e, X, P: Copy, R: Copy, Q, K, V, Y, Z, Qkv, Attend, Project>
    Module<(&X, &'e Context<P, (), R>)> for Full<Qkv, Attend, Project>
where
    Qkv: for<'x> Module<(&'x X, P), Output = (Q, K, V)>,
    Attend: for<'b> Module<(&'b Q, &'b K, &'b V, R), Output = Y>,
    Project: for<'x> Module<&'x Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, (input, context): (&X, &'e Context<P, (), R>)) -> Z {
        let (query, keys, values) = self.qkv.forward(&mut *device, (input, context.positions));
        let hidden = self
            .attend
            .forward(&mut *device, (&query, &keys, &values, context.read));
        self.output.forward(device, &hidden)
    }
}

impl<'e, X, P: Copy, R: Copy, Q, K, V, Y, Z, Qkv, Attend, Project>
    Module<(&X, &'e Context<P, (), R>, &mut ())> for Full<Qkv, Attend, Project>
where
    Qkv: for<'x> Module<(&'x X, P), Output = (Q, K, V)>,
    Attend: for<'b> Module<(&'b Q, &'b K, &'b V, R), Output = Y>,
    Project: for<'x> Module<&'x Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, context, _): (&X, &'e Context<P, (), R>, &mut ()),
    ) -> Z {
        self.forward(device, (input, context))
    }
}

/// Without a context the attend reads Q/K/V alone.
impl<X, Q, K, V, Y, Z, Qkv, Attend, Project> Module<&X> for Full<Qkv, Attend, Project>
where
    Qkv: for<'x> Module<&'x X, Output = (Q, K, V)>,
    Attend: for<'b> Module<(&'b Q, &'b K, &'b V), Output = Y>,
    Project: for<'x> Module<&'x Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, input: &X) -> Z {
        let (query, keys, values) = self.qkv.forward(&mut *device, input);
        let hidden = self.attend.forward(&mut *device, (&query, &keys, &values));
        self.output.forward(device, &hidden)
    }
}

impl<X, Q, K, V, Y, Z, Qkv, Attend, Project> Module<(&X, (), &mut ())>
    for Full<Qkv, Attend, Project>
where
    Qkv: for<'x> Module<&'x X, Output = (Q, K, V)>,
    Attend: for<'b> Module<(&'b Q, &'b K, &'b V), Output = Y>,
    Project: for<'x> Module<&'x Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, (input, (), _): (&X, (), &mut ())) -> Z {
        self.forward(device, input)
    }
}

/// Attends to Q/K/V from this call only, returning attended rows without an output projection.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Qkv, Attend))]
pub struct Unprojected<Qkv, Attend> {
    #[load(rename = "")]
    pub qkv: Qkv,
    #[load(rename = "")]
    pub attend: Attend,
}

impl<'e, X, P: Copy, R: Copy, Q, K, V, Y, Qkv, Attend> Module<(&X, &'e Context<P, (), R>)>
    for Unprojected<Qkv, Attend>
where
    Qkv: for<'x> Module<(&'x X, P), Output = (Q, K, V)>,
    Attend: for<'b> Module<(&'b Q, &'b K, &'b V, R), Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, (input, context): (&X, &'e Context<P, (), R>)) -> Y {
        let (query, keys, values) = self.qkv.forward(&mut *device, (input, context.positions));
        self.attend
            .forward(device, (&query, &keys, &values, context.read))
    }
}

impl<'e, X, P: Copy, R: Copy, Q, K, V, Y, Qkv, Attend> Module<(&X, &'e Context<P, (), R>, &mut ())>
    for Unprojected<Qkv, Attend>
where
    Qkv: for<'x> Module<(&'x X, P), Output = (Q, K, V)>,
    Attend: for<'b> Module<(&'b Q, &'b K, &'b V, R), Output = Y>,
{
    type Output = Y;

    fn forward(
        &self,
        device: &mut Device,
        (input, context, _): (&X, &'e Context<P, (), R>, &mut ()),
    ) -> Y {
        self.forward(device, (input, context))
    }
}
