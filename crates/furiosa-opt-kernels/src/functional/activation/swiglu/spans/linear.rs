//! The dense forms of the span MLP's weights, BF16 coefficients or E4M3 codes the contraction
//! restores by their rows' scales: the packed gate/up and the down projections run on a span's live
//! rows a band at a time, through HBM, where their SwiGLU runs over rows.

use crate::Module;
use crate::functional::Begin;
use crate::functional::activation::SwiGlu;
use crate::functional::activation::swiglu::GateUp;
use crate::functional::linear::lora;
use crate::functional::linear::{Affine, Linear, Matrix};
use crate::functional::normalization;
use crate::functional::normalization::span::{Fill, Owned};
use crate::primitives::{Transport, contramap};
use crate::tensor::Chip;
use crate::tensor::live::Live;
use furiosa_opt_std::prelude::*;

/// A span's rows in HBM, row by row, as the SwiGLU over rows and the projections write them.
type Lines<Rows, Width> = HbmTensor<bf16, Chip, m![Rows, Width]>;

/// A span's rows in HBM as its slices hold them, sixteen features a block, in groups of eight rows.
type Grouped<Rows, Width> = HbmTensor<
    bf16,
    Chip,
    m![Rows / 8, { normalization::Part<Width> }, Rows % 8, { normalization::Offset<Width> }],
>;

/// The packed gate/up weights need nothing landed before a span's rows arrive.
impl<Hidden: AxisName, Intermediate: AxisName, T> Module<Begin<()>>
    for Linear<Hidden, GateUp<Intermediate>, Chip, T>
where
    T: Matrix<In = Hidden, Out = GateUp<Intermediate>>,
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: Begin<()>) {}
}

/// Nor anything before the projection's last step, which projects the rows alone.
impl<'t, Hidden, Intermediate, Rows, Capacity, T>
    Module<Begin<((), Live<&'t Owned<Hidden, Rows>, Capacity>)>>
    for Linear<Hidden, GateUp<Intermediate>, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Matrix<In = Hidden, Out = GateUp<Intermediate>>,
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: Begin<((), Live<&'t Owned<Hidden, Rows>, Capacity>)>) {}
}

/// The packed gate/up projection of a span's live rows, which move to HBM for it.
impl<'t, 'x, Hidden, Intermediate, Rows, Capacity, T>
    Module<(((), Live<&'t Owned<Hidden, Rows>, Capacity>), &'x mut ())>
    for Linear<Hidden, GateUp<Intermediate>, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Matrix<In = Hidden, Out = GateUp<Intermediate>>,
{
    type Output = Lines<Rows, GateUp<Intermediate>>;

    fn forward(
        &self,
        context: &mut Device,
        (((), normalized), ()): (((), Live<&'t Owned<Hidden, Rows>, Capacity>), &'x mut ()),
    ) -> Lines<Rows, GateUp<Intermediate>> {
        let mut grouped = Grouped::<Rows, Hidden>::new();
        contramap::<_, { Transport::Tdma }, (), _>(
            context,
            (normalized.value().view(), grouped.view_mut()),
        );
        let mut lines = Lines::new();
        self.affine.forward(
            &mut *context,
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
impl<'s, 'a, 't, Hidden, Intermediate, Rows, Capacity, A, B, K, const N: usize>
    Module<(
        ((), Live<&'t Owned<Hidden, Rows>, Capacity>),
        &'s mut lora::Adapters<'a, lora::Term<A, B>, HbmTensor<bf16, Chip, m![Capacity, K]>, N>,
    )> for Linear<Hidden, GateUp<Intermediate>, Chip>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    K: AxisName,
    Affine<A, ()>: for<'i, 'o> Module<
            (
                Live<(), Rows>,
                &'i Grouped<Rows, Hidden>,
                &'o mut HbmTensor<bf16, Chip, m![Rows, K]>,
            ),
            Output = (),
        >,
    Affine<B, ()>: for<'r, 'o> Module<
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
        (((), normalized), adapters): (
            ((), Live<&'t Owned<Hidden, Rows>, Capacity>),
            &'s mut lora::Adapters<'a, lora::Term<A, B>, HbmTensor<bf16, Chip, m![Capacity, K]>, N>,
        ),
    ) -> Lines<Rows, GateUp<Intermediate>> {
        let mut grouped = Grouped::<Rows, Hidden>::new();
        contramap::<_, { Transport::Tdma }, (), _>(
            context,
            (normalized.value().view(), grouped.view_mut()),
        );
        let live = Live::all().subrange(0, normalized.rows());
        let mut lines = Lines::new();
        self.affine
            .forward(&mut *context, (live, &grouped, &mut lines));
        adapters.add(context, live, &grouped, normalized.start(), lines)
    }
}

/// `bf16(bf16(silu(gate)) * up)` of a span's live gate/up rows in HBM, a tile of them at a time;
/// the rows of the tiles past them are unspecified.
impl<Intermediate: AxisName, Rows: AxisName, Capacity: AxisName>
    Module<Live<Lines<Rows, GateUp<Intermediate>>, Capacity>> for SwiGlu
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        context: &mut Device,
        projected: Live<Lines<Rows, GateUp<Intermediate>>, Capacity>,
    ) -> Self::Output {
        let mut product = Lines::new();
        let live = projected.with(());
        Module::forward(self, context, (projected.value(), &mut product, live));
        product
    }
}

/// The product, already in HBM, waits there for the down projection.
impl<Hidden, Intermediate, Rows, Capacity, T>
    Module<Begin<Live<Lines<Rows, Intermediate>, Capacity>>>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        _: &mut Device,
        Begin(product): Begin<Live<Lines<Rows, Intermediate>, Capacity>>,
    ) -> Lines<Rows, Intermediate> {
        product.into_value()
    }
}

/// The dense down projection lands no weight panel ahead of its product: the contraction reads its
/// slabs from HBM.
impl<Hidden: AxisName, Intermediate: AxisName, T> Module<Begin<usize>>
    for Linear<Intermediate, Hidden, Chip, T>
where
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: Begin<usize>) {}
}

/// Nor a place for its first panel before any product arrives.
impl<Hidden: AxisName, Intermediate: AxisName, T> Module<Begin<Begin<()>>>
    for Linear<Intermediate, Hidden, Chip, T>
where
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: Begin<Begin<()>>) {}
}

/// Nor anything into that place.
impl<Hidden: AxisName, Intermediate: AxisName, T> Module<&mut ()>
    for Linear<Intermediate, Hidden, Chip, T>
where
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: &mut ()) {}
}

/// The product waits in HBM for the down projection whatever its first panel's place holds.
impl<'f, Hidden, Intermediate, Rows, Capacity, T>
    Module<Begin<Live<(Lines<Rows, Intermediate>, &'f ()), Capacity>>>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        _: &mut Device,
        Begin(product): Begin<Live<(Lines<Rows, Intermediate>, &'f ()), Capacity>>,
    ) -> Lines<Rows, Intermediate> {
        product.into_value().0
    }
}

/// The product, already in HBM, waits there for the down projection, no panel landed for it.
impl<Hidden, Intermediate, Rows, Capacity, T>
    Module<Begin<(Live<Lines<Rows, Intermediate>, Capacity>, ())>>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        _: &mut Device,
        Begin((product, ())): Begin<(Live<Lines<Rows, Intermediate>, Capacity>, ())>,
    ) -> Lines<Rows, Intermediate> {
        product.into_value()
    }
}

/// Nor does any of its input land before it projects: the product is the down projection's input.
impl<Hidden, Intermediate, Rows, Capacity, T>
    Module<Live<(Lines<Rows, Intermediate>, ()), Capacity>>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        _: &mut Device,
        staged: Live<(Lines<Rows, Intermediate>, ()), Capacity>,
    ) -> Lines<Rows, Intermediate> {
        staged.into_value().0
    }
}

/// Nor a weight panel after it.
impl<Hidden, Intermediate, Rows, T> Module<(Lines<Rows, Intermediate>, ())>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    T: Matrix<In = Intermediate, Out = Hidden>,
{
    type Output = Lines<Rows, Intermediate>;

    fn forward(
        &self,
        _: &mut Device,
        (product, ()): (Lines<Rows, Intermediate>, ()),
    ) -> Lines<Rows, Intermediate> {
        product
    }
}

/// The down projection of a span's live product rows plus each adapter's update of them, landed
/// back on chip as the span's rows.
impl<'s, 'a, Hidden, Intermediate, Rows, Capacity, A, B, K, const N: usize>
    Module<(
        Live<Lines<Rows, Intermediate>, Capacity>,
        &'s mut lora::Adapters<'a, lora::Term<A, B>, HbmTensor<bf16, Chip, m![Capacity, K]>, N>,
    )> for Linear<Intermediate, Hidden, Chip>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    K: AxisName,
    Affine<A, ()>: for<'i, 'o> Module<
            (
                Live<(), Rows>,
                &'i Lines<Rows, Intermediate>,
                &'o mut HbmTensor<bf16, Chip, m![Rows, K]>,
            ),
            Output = (),
        >,
    Affine<B, ()>: for<'r, 'o> Module<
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
        (product, adapters): (
            Live<Lines<Rows, Intermediate>, Capacity>,
            &'s mut lora::Adapters<'a, lora::Term<A, B>, HbmTensor<bf16, Chip, m![Capacity, K]>, N>,
        ),
    ) -> Owned<Hidden, Rows> {
        let live = Live::all().subrange(0, product.rows());
        let mut projected = Lines::<Rows, Hidden>::new();
        self.affine
            .forward(&mut *context, (live, product.value(), &mut projected));
        let projected = adapters.add(context, live, product.value(), product.start(), projected);
        contramap::<Owned<Hidden, Rows>, { Transport::Tdma }, (), _>(context, &projected)
    }
}

/// The down projection of a span's live product rows, landed back on chip as the span's rows.
impl<'x, Hidden, Intermediate, Rows, Capacity, T>
    Module<(Live<Lines<Rows, Intermediate>, Capacity>, &'x mut ())>
    for Linear<Intermediate, Hidden, Chip, T>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    T: Matrix<In = Intermediate, Out = Hidden>,
    Fill: for<'p> Module<(&'p Lines<Rows, Hidden>, Live<(), Rows>), Output = Owned<Hidden, Rows>>,
{
    type Output = Owned<Hidden, Rows>;

    fn forward(
        &self,
        context: &mut Device,
        (product, ()): (Live<Lines<Rows, Intermediate>, Capacity>, &'x mut ()),
    ) -> Owned<Hidden, Rows> {
        let mut projected = Lines::<Rows, Hidden>::new();
        self.affine.forward(
            &mut *context,
            (
                Live::all().subrange(0, product.rows()),
                product.value(),
                &mut projected,
            ),
        );
        Fill.forward(
            context,
            (&projected, Live::all().subrange(0, product.rows())),
        )
    }
}
