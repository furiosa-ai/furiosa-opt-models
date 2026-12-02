//! FP32 storage with coefficients rounded to BF16 precision on load.

use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::tensor::memory::residency::Residency;
use core::{borrow::Borrow, marker::PhantomData};
use furiosa_opt_std::prelude::*;

/// A tensor whose FP32 storage holds BF16-rounded values.
/// `S` is the checkpoint's element mapping, and `E` is the element mapping on each chip of `C`.
#[derive(DeviceSend, Load, Residency)]
#[load(tree)]
#[residency(children(T))]
pub struct Bf16Rounded<C: M, S: M, T, E: M = S>(T, PhantomData<fn() -> (C, S, E)>);

impl<C: M, S: M, E: M, T: Borrow<HbmTensor<f32, C, E>>> Borrow<HbmTensor<f32, C, E>>
    for Bf16Rounded<C, S, T, E>
{
    fn borrow(&self) -> &HbmTensor<f32, C, E> {
        self.0.borrow()
    }
}

impl<C: M, S: M, E: M, L: M, T: Load<HostTensor<f32, L>>> Load<HostTensor<f32, L>>
    for Bf16Rounded<C, S, T, E>
{
    fn load(context: &mut Context<'_>, host: HostTensor<f32, L>) -> Result<Self, LoadError> {
        T::load(context, round(host)).map(|tensor| Self(tensor, PhantomData))
    }
}

impl<'t, C: M, S: M, E: M, L: M, T> Load<(&'t mut Bf16Rounded<C, S, T, E>, HostTensor<f32, L>)>
    for &'t mut Bf16Rounded<C, S, T, E>
where
    for<'u> &'u mut T: Load<(&'u mut T, HostTensor<f32, L>)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, host): (&'t mut Bf16Rounded<C, S, T, E>, HostTensor<f32, L>),
    ) -> Result<Self, LoadError> {
        <&mut T as Load<_>>::load(context, (&mut into.0, round(host)))?;
        Ok(into)
    }
}

impl<'a, C: M, A: AxisName, E: M, T> Load<&'a Checkpoint> for Bf16Rounded<C, m![A], T, E>
where
    T: Load<HostTensor<f32, m![{ C }, { E }]>>,
{
    fn load(context: &mut Context<'_>, source: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(source, |cx| {
            let host = vector::<A, m![{ C }, { E }]>(source, cx)?;
            Self::load(cx, host)
        })
    }
}

impl<'t, 's, C: M, A: AxisName, E: M, T> Load<(&'t mut Bf16Rounded<C, m![A], T, E>, &'s Checkpoint)>
    for &'t mut Bf16Rounded<C, m![A], T, E>
where
    for<'u> &'u mut T: Load<(&'u mut T, HostTensor<f32, m![{ C }, { E }]>)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, source): (&'t mut Bf16Rounded<C, m![A], T, E>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        context.checkpoint(source, |cx| {
            cx.rule(
                |cx| vector::<A, m![{ C }, { E }]>(source, cx),
                |cx, host| {
                    <&mut Bf16Rounded<C, m![A], T, E> as Load<_>>::load(cx, (&mut *into, host))
                },
            )
            .map(drop)
        })?;
        Ok(into)
    }
}

/// These parameters are stored as vectors even when their device layout has one row.
fn vector<A: AxisName, E: M>(
    source: &Checkpoint,
    context: &mut Context<'_>,
) -> Result<HostTensor<f32, E>, LoadError> {
    let (name, view) = context.tensor(source)?;
    let shape = [A::SIZE];
    if view.shape() != shape {
        return Err(LoadError::InvalidData {
            name,
            reason: format!("shape {:?}, the leaf holds {shape:?}", view.shape()),
        });
    }
    Checkpoint::value::<f32, m![A], E>(&view, &name)
}

fn round<L: M>(host: HostTensor<f32, L>) -> HostTensor<f32, L> {
    HostTensor::from_vec(host.into_vec().into_iter().map(round_f32))
}

/// Project an FP32 value onto BF16 precision, retaining the FP32 representation.
pub(crate) fn round_f32(value: f32) -> f32 {
    bf16::from_f32(value).to_f32()
}
