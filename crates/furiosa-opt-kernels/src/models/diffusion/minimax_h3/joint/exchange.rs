//! Project output rows after the compact head-to-row exchange.

use crate::Module;
use crate::modules::parallel::Exchanged;
use crate::ops::functional::linear::collective::{Exchange, Pieces};
use crate::tensor::axis::Rows;
use crate::tensor::live::{BlockPrefix, ExtentRange, Live, PrefixPlan};
use crate::tensor::parallel::{Parallel, Parallelism, Part, Shard};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

type ChipMap<const N: usize> = m![{ Symbol<Shard<N>> }];
type Split<R, W, const N: usize> =
    HbmTensor<bf16, ChipMap<N>, m![{ Symbol<Pieces<R, N>> }, { Symbol<Part<W, N>> }]>;
type Local<R, W, const N: usize> = HbmTensor<bf16, ChipMap<N>, m![R, W]>;

/// A borrowed [`Exchanged`] call for the fixed extent list `G` and runtime compact work.
///
/// The checked input's [`BlockPrefix`] describes local work within capacity `R`; its tensor holds `N` compact parts of that work in a `Pieces<R,N>` allocation.
/// The child's returned [`Live`] value cannot borrow the temporary exchange destination.
pub(super) struct ExchangedPrefix<'a, L, G, const N: usize> {
    operation: &'a L,
    work: PhantomData<G>,
}

impl<'a, L, G, const N: usize> ExchangedPrefix<'a, L, G, N>
where
    Parallel<N>: Parallelism,
{
    /// Lend the existing output projection to the request's checked compact exchange.
    pub(super) fn new(exchanged: &'a Exchanged<L, Parallel<N>>) -> Self {
        Self {
            operation: &exchanged.operation,
            work: PhantomData,
        }
    }
}

impl<
    'i,
    'p,
    R: AxisName,
    W: AxisName,
    First: AxisName,
    Last: AxisName,
    Step: AxisName,
    L,
    O,
    const N: usize,
> Module<&'p PrefixPlan<&'i Split<R, W, N>, R, ExtentRange<First, Last, Step>, Rows<256>>>
    for ExchangedPrefix<'_, L, ExtentRange<First, Last, Step>, N>
where
    Parallel<N>: Parallelism,
    L: for<'x, 'v> Module<&'v BlockPrefix<&'x Local<R, W, N>, R, Rows<256>>, Output = Live<O, R>>,
{
    type Output = Live<O, R>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'p PrefixPlan<&'i Split<R, W, N>, R, ExtentRange<First, Last, Step>, Rows<256>>,
    ) -> Self::Output {
        let mut exchanged = Local::<R, W, N>::new();
        Exchange::<Parallel<N>>::default()
            .write_prefix::<bf16, R, W, First, Last, Step, Rows<256>>(
                device,
                input,
                &mut exchanged,
            );
        self.operation
            .forward(device, &input.prefix().with(&exchanged))
    }
}

impl<
    'i,
    'p,
    R: AxisName,
    W: AxisName,
    First: AxisName,
    Last: AxisName,
    Step: AxisName,
    L,
    E,
    State,
    O,
    const N: usize,
>
    Module<(
        &'p PrefixPlan<&'i Split<R, W, N>, R, ExtentRange<First, Last, Step>, Rows<256>>,
        E,
        State,
    )> for ExchangedPrefix<'_, L, ExtentRange<First, Last, Step>, N>
where
    Parallel<N>: Parallelism,
    L: for<'x, 'v> Module<
            (&'v BlockPrefix<&'x Local<R, W, N>, R, Rows<256>>, E, State),
            Output = Live<O, R>,
        >,
{
    type Output = Live<O, R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, state): (
            &'p PrefixPlan<&'i Split<R, W, N>, R, ExtentRange<First, Last, Step>, Rows<256>>,
            E,
            State,
        ),
    ) -> Self::Output {
        let mut exchanged = Local::<R, W, N>::new();
        Exchange::<Parallel<N>>::default()
            .write_prefix::<bf16, R, W, First, Last, Step, Rows<256>>(
                device,
                input,
                &mut exchanged,
            );
        self.operation
            .forward(device, (&input.prefix().with(&exchanged), env, state))
    }
}
