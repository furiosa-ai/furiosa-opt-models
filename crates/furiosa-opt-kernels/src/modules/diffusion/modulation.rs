//! A gated residual whose norm the condition modulates, which each modulated block is built from,
//! and the norm and the splits of the condition it reads.

use crate::Module;
use crate::functional::activation::silu;
use crate::functional::linear::kernel::Result as Projected;
use crate::functional::linear::linear;
use crate::functional::normalization::Shift;
use crate::functional::shape::packed::{Modality, Timestep};
use crate::primitives::{Transport, contramap};
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;
use std::marker::PhantomData;

axes![Chunks = 6, Part = 2];

/// A shift, then a scale, of each feature.
#[derive(Clone, Debug)]
pub struct ShiftScale<W>(PhantomData<W>);

impl<W: AxisName> AxisName for ShiftScale<W> {
    const NAME: Ident = Ident::new("ShiftScale");
    const SIZE: usize = 2 * W::SIZE;
}

/// Six modulation chunks of each modality: one projection output per timestep.
#[derive(Clone, Debug)]
pub struct Modulations<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Modulations<W> {
    const NAME: Ident = Ident::new("Modulations");
    const SIZE: usize = Modality::SIZE * Chunks::SIZE * W::SIZE;
}

/// A gated residual: normalizes with the modulation, runs the branch and gates its output in.
#[derive(DeviceSend)]
pub struct Modulated<Norm, Branch, Gate>(pub Norm, pub Branch, pub Gate);

impl<'m, 'g, X, Y, Z, O, M, G, Norm, Branch, Gate> Module<(&X, (&'m M, &'g G))>
    for Modulated<Norm, Branch, Gate>
where
    Norm: for<'x> Module<(&'x X, &'m M), Output = Y>,
    Branch: for<'y> Module<&'y Y, Output = Z>,
    Gate: for<'x, 'z> Module<(&'x X, &'z Z, &'g G), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (modulation, gate)): (&X, (&'m M, &'g G)),
    ) -> O {
        let normalized = self.0.forward(&mut *device, (hidden, modulation));
        let branch = self.1.forward(&mut *device, &normalized);
        self.2.forward(device, (hidden, &branch, gate))
    }
}

impl<'m, 'g, X, Y, Z, O, M, G, Norm, Branch, Gate, Env> Module<((&X, (&'m M, &'g G)), Env)>
    for Modulated<Norm, Branch, Gate>
where
    Norm: for<'x> Module<(&'x X, &'m M), Output = Y>,
    Branch: for<'y> Module<(&'y Y, Env), Output = Z>,
    Gate: for<'x, 'z> Module<(&'x X, &'z Z, &'g G), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        ((hidden, (modulation, gate)), env): ((&X, (&'m M, &'g G)), Env),
    ) -> O {
        let normalized = self.0.forward(&mut *device, (hidden, modulation));
        let branch = self.1.forward(&mut *device, (&normalized, env));
        self.2.forward(device, (hidden, &branch, gate))
    }
}

/// The branch's slot is the state; the norm reads the modulation, the gate its gate.
impl<'m, 'g, X, Y, Z, O, M, G, S, Norm, Branch, Gate, Env> Module<((&X, (&'m M, &'g G)), Env, S)>
    for Modulated<Norm, Branch, Gate>
where
    Norm: for<'x> Module<(&'x X, &'m M), Output = Y>,
    Branch: for<'y> Module<(&'y Y, Env, S), Output = Z>,
    Gate: for<'x, 'z> Module<(&'x X, &'z Z, &'g G), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        ((hidden, (modulation, gate)), env, state): ((&X, (&'m M, &'g G)), Env, S),
    ) -> O {
        let normalized = self.0.forward(&mut *device, (hidden, modulation));
        let branch = self.1.forward(&mut *device, (&normalized, env, state));
        self.2.forward(device, (hidden, &branch, gate))
    }
}

/// Apply affine-free layer norm, then multiply by `1 + scale` and add shift.
#[derive(DeviceSend)]
pub struct AdaptiveNorm {
    /// Stabilizer added to the normalization variance.
    pub epsilon: HbmTensor<f32, m![1], m![1]>,
}

/// projected with an FP32 bias by `weight` and `bias`, rounded once, the shift features first.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct HeadModulation<
    In: AxisName,
    W: AxisName,
    const TIMESTEP: usize,
    Chips: M = m![1],
    T = HbmTensor<bf16, Chips, m![{ Symbol<ShiftScale<W>> }, In]>,
    B = HbmTensor<f32, Chips, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>,
> {
    pub weight: T,
    pub bias: B,
    pub shape: PhantomData<fn() -> (In, W, Chips)>,
}

impl<'x, In: AxisName, W: AxisName, const TIMESTEP: usize, Chips: M, T, B>
    Module<&'x HbmTensor<f32, Chips, m![Timestep, In]>>
    for HeadModulation<In, W, TIMESTEP, Chips, T, B>
where
    T: Borrow<HbmTensor<bf16, Chips, m![{ Symbol<ShiftScale<W>> }, In]>>,
    B: Borrow<HbmTensor<f32, Chips, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>>,
{
    type Output = Shift<W, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        time: &'x HbmTensor<f32, Chips, m![Timestep, In]>,
    ) -> Self::Output {
        let activated = silu(&mut *device, time.view());
        let projected: Projected<In, ShiftScale<W>, Timestep, Chips> = linear(
            &mut *device,
            (activated.view(), (self.weight.borrow(), self.bias.borrow())),
        );
        let mut packed: HbmTensor<bf16, Chips, m![Timestep, { Symbol<ShiftScale<W>> }]> =
            HbmTensor::new();
        contramap::<_, { Transport::Tdma }, (), _>(device, (projected.view(), packed.view_mut()));
        let packed = packed.view().relabel::<Chips, m![Timestep, Part, W]>();
        let part = |device: &mut Device, part: usize| -> HbmTensor<bf16, Chips, m![W]> {
            let mut vector = HbmTensor::new();
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    packed
                        .tile::<m![Timestep], 1, m![Timestep = 1 # 2, Part, W]>(TIMESTEP)
                        .tile::<m![Part], 1, m![Timestep = 1 # 2, Part = 1 # 2, W]>(part),
                    vector.view_mut(),
                ),
            );
            vector
        };
        (part(device, 0), part(device, 1))
    }
}

/// Split attention shift/scale/gate followed by feed-forward shift/scale/gate.
#[derive(DeviceSend)]
pub struct SplitGates<Width>(pub PhantomData<Width>);

impl<Width> Default for SplitGates<Width> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// A conditioning payload packs a modulation's shift, then its scale.
pub struct ShiftFirst;

/// A conditioning payload packs a modulation's scale, then its shift.
pub struct ScaleFirst;

/// Split conditioning packed in `Order` into `(shift, scale)`.
#[derive(DeviceSend)]
pub struct SplitModulation<Width, Order = ShiftFirst>(pub PhantomData<(Width, Order)>);

impl<Width, Order> Default for SplitModulation<Width, Order> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// Split conditioning into normalization shift, scale and residual gate.
#[derive(DeviceSend)]
pub struct SplitGate<Width>(pub PhantomData<Width>);

impl<Width> Default for SplitGate<Width> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::cell::RefCell;

    struct Norm<'t>(&'t RefCell<Vec<&'static str>>);

    impl Module<(&i32, &i32)> for Norm<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (hidden, modulation): (&i32, &i32)) -> i32 {
            self.0.borrow_mut().push("norm");
            hidden + modulation
        }
    }

    struct Branch<'t>(&'t RefCell<Vec<&'static str>>);

    impl Module<(&i32, (), &mut i32)> for Branch<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (hidden, (), state): (&i32, (), &mut i32)) -> i32 {
            self.0.borrow_mut().push("branch");
            *state += hidden;
            *state
        }
    }

    struct Gate<'t>(&'t RefCell<Vec<&'static str>>);

    impl Module<(&i32, &i32, &i32)> for Gate<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (hidden, branch, gate): (&i32, &i32, &i32)) -> i32 {
            self.0.borrow_mut().push("gate");
            hidden + branch * gate
        }
    }

    /// Modulation affects the branch input; gating adds that branch to the original hidden value.
    #[test]
    fn gates_conditioned_branch() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let mut state = 11;
        let output = Modulated(Norm(trace), Branch(trace), Gate(trace))
            .forward(device, ((&2, (&3, &7)), (), &mut state));
        assert_eq!((output, state), (114, 16));
        assert_eq!(*trace.borrow(), ["norm", "branch", "gate"]);
    }
}
