//! Attention over this call's queries, keys and values alone, without a cache.

use super::Context;
use crate::Module;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Attends to Q/K/V from this call only, without a cache, then projects the attended rows; a
/// checkpoint's family may store `out_proj` under a name of its own.
#[derive(DeviceSend, Transfer)]
pub struct Full<Qkv, Attend, Project> {
    #[transfer(flatten)]
    pub qkv: Qkv,
    #[transfer(flatten)]
    pub attend: Attend,
    pub out_proj: Project,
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
        self.out_proj.forward(device, &hidden)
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
        self.out_proj.forward(device, &hidden)
    }
}

/// Attends to Q/K/V from this call only, returning attended rows without an output projection.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Unprojected<Qkv, Attend> {
    pub qkv: Qkv,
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
