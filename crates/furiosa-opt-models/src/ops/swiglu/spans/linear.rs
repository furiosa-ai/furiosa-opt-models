//! The dense forms of the span MLP's weights, BF16 coefficients or E4M3 codes the contraction
//! restores by their rows' scales: the packed gate/up and the down projections run on a span's live
//! rows a band at a time, through HBM, where their SwiGLU runs over rows.

use crate::Begin;
use crate::Module;
use crate::modules::lora;
use crate::ops::linear::{Affine, Linear, Project};
use crate::ops::normalization::span::Owned;
use crate::ops::pointwise::SwiGlu;
use crate::ops::swiglu::GateUp;
use crate::tensor::live::{Fill, Live};
use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

/// A span's rows in HBM, row by row, as the SwiGLU over rows and the projections write them.
type Lines<Rows, Width> = HbmTensor<bf16, Chip, m![Rows, Width]>;

/// A span's rows in HBM as its slices hold them, sixteen features a block, in groups of eight rows.
type Grouped<Rows, Width> = HbmTensor<bf16, Chip, m![Rows / 8, Width / 16, Rows % 8, Width % 16]>;

/// The packed gate/up weights need nothing landed before a span's rows arrive.
impl<Hidden: AxisName, Intermediate: AxisName, T, Env> Module<Begin<()>, Env, &mut ()>
    for Linear<Hidden, GateUp<Intermediate>, Chip, T>
where
    T: Project<In = Hidden, Out = GateUp<Intermediate>>,
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: Env, _: &mut (), _: Begin<()>) {}
}

/// Nor anything before the projection's last step, which projects the rows alone.
impl<'t, Hidden, Intermediate, Rows, Capacity, T, Env>
    Module<Begin<((), Live<&'t Owned<Hidden, Rows>, Capacity>)>, Env, &mut ()>
    for Linear<Hidden, GateUp<Intermediate>, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Project<In = Hidden, Out = GateUp<Intermediate>>,
{
    type Output = ();

    fn forward(
        &self,
        _: &mut Device,
        _: Env,
        _: &mut (),
        _: Begin<((), Live<&'t Owned<Hidden, Rows>, Capacity>)>,
    ) {
    }
}

/// The packed gate/up projection of a span's live rows, which move to HBM for it.
impl<'t, Hidden, Intermediate, Rows, Capacity, T, Env: Copy>
    Module<((), Live<&'t Owned<Hidden, Rows>, Capacity>), Env, &mut ()>
    for Linear<Hidden, GateUp<Intermediate>, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Project<In = Hidden, Out = GateUp<Intermediate>>,
{
    type Output = Lines<Rows, GateUp<Intermediate>>;

    fn forward(
        &self,
        context: &mut Device,
        env: Env,
        _: &mut (),
        ((), normalized): ((), Live<&'t Owned<Hidden, Rows>, Capacity>),
    ) -> Lines<Rows, GateUp<Intermediate>> {
        let mut grouped = Grouped::<Rows, Hidden>::new();
        normalized
            .value()
            .view()
            .to_hbm_view(&mut context.tdma, grouped.view_mut());
        let mut lines = Lines::new();
        self.affine.forward(
            &mut *context,
            env,
            &mut (),
            (
                Live::all().subrange(0, normalized.rows()),
                &grouped,
                &mut lines,
            ),
        );
        lines
    }
}

/// The packed gate/up projection of a span's live rows plus each adapter's update of them.
impl<'s, 'a, 't, Hidden, Intermediate, Rows, Capacity, Env, A, B, K, const N: usize>
    Module<
        ((), Live<&'t Owned<Hidden, Rows>, Capacity>),
        Env,
        &'s mut lora::Adapters<'a, lora::Term<A, B>, HbmTensor<bf16, Chip, m![Capacity, K]>, N>,
    > for Linear<Hidden, GateUp<Intermediate>, Chip>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    Env: Copy,
    K: AxisName,
    Affine<A, ()>: for<'i, 'o> crate::Op<
            (
                Live<(), Rows>,
                &'i Grouped<Rows, Hidden>,
                &'o mut HbmTensor<bf16, Chip, m![Rows, K]>,
            ),
            Output = (),
        >,
    Affine<B, ()>: for<'r, 'o> crate::Op<
            (
                Live<(), Rows>,
                &'r HbmTensor<bf16, Chip, m![Rows, K]>,
                &'o mut Lines<Rows, GateUp<Intermediate>>,
            ),
            Output = (),
        >,
{
    type Output = Lines<Rows, GateUp<Intermediate>>;

    fn forward(
        &self,
        context: &mut Device,
        env: Env,
        adapters: &'s mut lora::Adapters<
            'a,
            lora::Term<A, B>,
            HbmTensor<bf16, Chip, m![Capacity, K]>,
            N,
        >,
        ((), normalized): ((), Live<&'t Owned<Hidden, Rows>, Capacity>),
    ) -> Lines<Rows, GateUp<Intermediate>> {
        let mut grouped = Grouped::<Rows, Hidden>::new();
        normalized
            .value()
            .view()
            .to_hbm_view(&mut context.tdma, grouped.view_mut());
        let live = Live::all().subrange(0, normalized.rows());
        let mut lines = Lines::new();
        self.affine
            .forward(&mut *context, env, &mut (), (live, &grouped, &mut lines));
        adapters.add(context, live, &grouped, normalized.start(), lines)
    }
}

/// `bf16(bf16(silu(gate)) * up)` of a span's live gate/up rows in HBM, a tile of them at a time;
/// the rows of the tiles past them are unspecified.
impl<Intermediate: AxisName, Rows: AxisName, Capacity: AxisName, Env: Copy>
    Module<Live<Lines<Rows, GateUp<Intermediate>>, Capacity>, Env, &mut ()> for SwiGlu
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        context: &mut Device,
        _: Env,
        _: &mut (),
        projected: Live<Lines<Rows, GateUp<Intermediate>>, Capacity>,
    ) -> Self::Output {
        let mut product = Lines::new();
        let live = projected.with(());
        crate::Op::forward(self, context, (projected.value(), &mut product, live));
        product
    }
}

/// The product, already in HBM, waits there for the down projection.
impl<Hidden, Intermediate, Rows, Capacity, T, Env>
    Module<Begin<Live<Lines<Rows, Intermediate>, Capacity>>, Env, &mut ()>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Project<In = Intermediate, Out = Hidden>,
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        _: &mut Device,
        _: Env,
        _: &mut (),
        Begin(product): Begin<Live<Lines<Rows, Intermediate>, Capacity>>,
    ) -> Lines<Rows, Intermediate> {
        product.into_value()
    }
}

/// The dense down projection lands no weight panel ahead of its product: the contraction reads its
/// slabs from HBM.
impl<Hidden: AxisName, Intermediate: AxisName, T, Env> Module<Begin<usize>, Env, &mut ()>
    for Linear<Intermediate, Hidden, Chip, T>
where
    T: Project<In = Intermediate, Out = Hidden>,
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: Env, _: &mut (), _: Begin<usize>) {}
}

/// Nor a place for its first panel before any product arrives.
impl<Hidden: AxisName, Intermediate: AxisName, T, Env> Module<Begin<Begin<()>>, Env, &mut ()>
    for Linear<Intermediate, Hidden, Chip, T>
where
    T: Project<In = Intermediate, Out = Hidden>,
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: Env, _: &mut (), _: Begin<Begin<()>>) {}
}

/// Nor anything into that place.
impl<Hidden: AxisName, Intermediate: AxisName, T, Env> Module<&mut (), Env, &mut ()>
    for Linear<Intermediate, Hidden, Chip, T>
where
    T: Project<In = Intermediate, Out = Hidden>,
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: Env, _: &mut (), _: &mut ()) {}
}

/// The product waits in HBM for the down projection whatever its first panel's place holds.
impl<'f, Hidden, Intermediate, Rows, Capacity, T, Env>
    Module<Begin<Live<(Lines<Rows, Intermediate>, &'f ()), Capacity>>, Env, &mut ()>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Project<In = Intermediate, Out = Hidden>,
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        _: &mut Device,
        _: Env,
        _: &mut (),
        Begin(product): Begin<Live<(Lines<Rows, Intermediate>, &'f ()), Capacity>>,
    ) -> Lines<Rows, Intermediate> {
        product.into_value().0
    }
}

/// The product, already in HBM, waits there for the down projection, no panel landed for it.
impl<Hidden, Intermediate, Rows, Capacity, T, Env>
    Module<Begin<(Live<Lines<Rows, Intermediate>, Capacity>, ())>, Env, &mut ()>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Project<In = Intermediate, Out = Hidden>,
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        _: &mut Device,
        _: Env,
        _: &mut (),
        Begin((product, ())): Begin<(Live<Lines<Rows, Intermediate>, Capacity>, ())>,
    ) -> Lines<Rows, Intermediate> {
        product.into_value()
    }
}

/// Nor does any of its input land before it projects: the product is the down projection's input.
impl<Hidden, Intermediate, Rows, Capacity, T, Env>
    Module<Live<(Lines<Rows, Intermediate>, ()), Capacity>, Env, &mut ()>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Project<In = Intermediate, Out = Hidden>,
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        _: &mut Device,
        _: Env,
        _: &mut (),
        staged: Live<(Lines<Rows, Intermediate>, ()), Capacity>,
    ) -> Lines<Rows, Intermediate> {
        staged.into_value().0
    }
}

/// Nor a weight panel after it.
impl<Hidden, Intermediate, Rows, T, Env> Module<(Lines<Rows, Intermediate>, ()), Env, &mut ()>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    T: Project<In = Intermediate, Out = Hidden>,
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        _: &mut Device,
        _: Env,
        _: &mut (),
        (product, ()): (Lines<Rows, Intermediate>, ()),
    ) -> Lines<Rows, Intermediate> {
        product
    }
}

/// The down projection of a span's live product rows plus each adapter's update of them, landed
/// back on chip as the span's rows.
impl<'s, 'a, Hidden, Intermediate, Rows, Capacity, Env, A, B, K, const N: usize>
    Module<
        Live<Lines<Rows, Intermediate>, Capacity>,
        Env,
        &'s mut lora::Adapters<'a, lora::Term<A, B>, HbmTensor<bf16, Chip, m![Capacity, K]>, N>,
    > for Linear<Intermediate, Hidden, Chip>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    Env: Copy,
    K: AxisName,
    Affine<A, ()>: for<'i, 'o> crate::Op<
            (
                Live<(), Rows>,
                &'i Lines<Rows, Intermediate>,
                &'o mut HbmTensor<bf16, Chip, m![Rows, K]>,
            ),
            Output = (),
        >,
    Affine<B, ()>: for<'r, 'o> crate::Op<
            (
                Live<(), Rows>,
                &'r HbmTensor<bf16, Chip, m![Rows, K]>,
                &'o mut Lines<Rows, Hidden>,
            ),
            Output = (),
        >,
{
    type Output = Owned<Hidden, Rows>;

    fn forward(
        &self,
        context: &mut Device,
        env: Env,
        adapters: &'s mut lora::Adapters<
            'a,
            lora::Term<A, B>,
            HbmTensor<bf16, Chip, m![Capacity, K]>,
            N,
        >,
        product: Live<Lines<Rows, Intermediate>, Capacity>,
    ) -> Owned<Hidden, Rows> {
        let live = Live::all().subrange(0, product.rows());
        let mut projected = Lines::<Rows, Hidden>::new();
        self.affine.forward(
            &mut *context,
            env,
            &mut (),
            (live, product.value(), &mut projected),
        );
        let projected = adapters.add(context, live, product.value(), product.start(), projected);
        projected.to_dm(&mut context.tdma)
    }
}

/// The down projection of a span's live product rows, landed back on chip as the span's rows.
impl<Hidden, Intermediate, Rows, Capacity, T, Env: Copy>
    Module<Live<Lines<Rows, Intermediate>, Capacity>, Env, &mut ()>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Project<In = Intermediate, Out = Hidden>,
    Lines<Rows, Hidden>: Fill<Device, Live<(), Rows>, Rows = Owned<Hidden, Rows>>,
{
    type Output = Owned<Hidden, Rows>;

    fn forward(
        &self,
        context: &mut Device,
        env: Env,
        _: &mut (),
        product: Live<Lines<Rows, Intermediate>, Capacity>,
    ) -> Owned<Hidden, Rows> {
        let mut projected = Lines::<Rows, Hidden>::new();
        self.affine.forward(
            &mut *context,
            env,
            &mut (),
            (
                Live::all().subrange(0, product.rows()),
                product.value(),
                &mut projected,
            ),
        );
        projected.fill(context, Live::all().subrange(0, product.rows()))
    }
}
