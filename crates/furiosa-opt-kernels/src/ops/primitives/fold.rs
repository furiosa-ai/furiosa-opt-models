use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::VeOrder::{InterFirst, IntraFirst};
use furiosa_opt_std::prelude::*;

use super::Float;
use super::{Fetched, Lanes};
use crate::Module;
use crate::ops::method::ContractMethod;
use crate::ops::primitives::contract::Contract;
use crate::tensor::map::{ConstMapping, SizeOf};

/// How a [`Fold`] combines values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, core::marker::ConstParamTy)]
pub enum Monoid {
    Max,
    Sum,
    /// A sum, over the number of values.
    Mean,
}

impl Monoid {
    const fn within(self) -> IntraSliceReduceOpF32 {
        match self {
            Self::Max => IntraSliceReduceOpF32::Max,
            Self::Sum | Self::Mean => IntraSliceReduceOpF32::Add,
        }
    }

    const fn across(self) -> InterSliceReduceOpF32 {
        match self {
            Self::Max => InterSliceReduceOpF32::Max,
            Self::Sum | Self::Mean => InterSliceReduceOpF32::Add,
        }
    }

    const fn seed(self) -> ClipBinaryOpF32 {
        match self {
            Self::Max => ClipBinaryOpF32::Max,
            Self::Sum | Self::Mean => ClipBinaryOpF32::Add,
        }
    }
}

/// `f` of every value of an axis, combined under `BY` onto a seed, in one command that ends in `Dst`.
///
/// `Over` is what the fold removes: an axis a slice holds whole, a chunk of one, whose slices then
/// combine theirs and all hold the result, or [`Across`]. A [`Dot`]'s operands say it themselves.
pub struct Fold<const BY: Monoid, F, Dst, Unit, Over = Dot>(
    Unit,
    F,
    PhantomData<fn() -> (Dst, Over)>,
);

/// Axis `A`, held over several slices, whose rows `Q` go to a slice each.
pub struct Across<Q, A>(PhantomData<(Q, A)>);

/// The products of a contraction.
pub struct Dot;

/// A stream that a fold over `O` maps: `R` rows of it.
type Rows<'l, const T: Tu, P, X, C, S, R, O, H = Fresh, const V: stage::VeOrder = { IntraFirst }> =
    Lanes<'l, T, P, X, C, S, m![{ R }, { O } / 4], m![{ O } % 4], H, stage::Standalone, V>;

impl<Dst, Method: ContractMethod> Fold<{ Monoid::Sum }, Dot, Dst, Method> {
    pub const fn new(method: Method, products: Dot) -> Self {
        Self(method, products, PhantomData)
    }
}

impl<Args, Dst, Method: ContractMethod> Module<Args> for Fold<{ Monoid::Sum }, Dot, Dst, Method>
where
    Contract<Dst, Method>: Module<Args>,
{
    type Output = <Contract<Dst, Method> as Module<Args>>::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        Contract::<Dst, Method>::new().forward(device, args)
    }
}

impl<const BY: Monoid, X: M, C: M, S: M, R: M, O: M, Unit, F>
    Fold<BY, F, DmTensor<f32, X, C, S, R>, Unit, O>
{
    pub const fn new<const T: Tu, P, H>(unit: Unit, f: F) -> Self
    where
        Unit: Fn(&mut Device) -> &mut TuContext<T>,
        F: for<'l> Fn(
            Rows<'l, T, stage::Narrow, X, C, S, R, O>,
        ) -> Rows<'l, T, P, X, C, S, R, O, H>,
        P: stage::Stage,
        H: StashState,
    {
        Self(unit, f, PhantomData)
    }
}

impl<'a, const BY: Monoid, const T: Tu, D, X, C, S, R, A, Unit, F, P, H>
    Module<(DmTensorView<'a, D, X, C, S, m![{ R }, A]>, f32)>
    for Fold<BY, F, DmTensor<f32, X, C, S, R>, Unit, Symbol<A>>
where
    D: Float,
    X: M,
    C: M,
    S: M,
    R: M,
    A: AxisName + 'static,
    Unit: Fn(&mut Device) -> &mut TuContext<T>,
    F: for<'l> Fn(
        Rows<'l, T, stage::Narrow, X, C, S, R, Symbol<A>>,
    ) -> Rows<'l, T, P, X, C, S, R, Symbol<A>, H>,
    P: stage::Stage + stage::CanTransitionTo<stage::IntraSliceReduce>,
    H: StashState,
{
    type Output = DmTensor<f32, X, C, S, R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, seed): (DmTensorView<'a, D, X, C, S, m![{ R }, A]>, f32),
    ) -> Self::Output {
        within::<BY, T, D, X, C, S, R, A, Symbol<A>, _, _, _>(
            (self.0)(device),
            input,
            &self.1,
            seed,
        )
        .vector_final()
        .transpose::<m![{ R } / 2], m![{ R } % 2 # 8]>()
        .commit_trim::<m![{ R } % 2]>()
        .commit()
    }
}

/// Every slice folds its chunk onto the seed.
impl<'a, const BY: Monoid, const T: Tu, D, X, C, S, R, A, N, Unit, F, P, H>
    Module<(DmTensorView<'a, D, X, C, S, m![{ R }, A % ({ N })]>, f32)>
    for Fold<BY, F, DmTensor<f32, X, C, S, R>, Unit, m![A % ({ N })]>
where
    D: Float,
    X: M,
    C: M,
    S: SliceReduce<A, N>,
    R: M,
    A: AxisName + 'static,
    N: Count + 'static,
    Unit: Fn(&mut Device) -> &mut TuContext<T>,
    F: for<'l> Fn(
        Rows<'l, T, stage::Narrow, X, C, S, R, m![A % ({ N })]>,
    ) -> Rows<'l, T, P, X, C, S, R, m![A % ({ N })], H>,
    P: stage::Stage + stage::CanTransitionTo<stage::IntraSliceReduce>,
    H: StashState,
{
    type Output = DmTensor<f32, X, C, S, R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, seed): (DmTensorView<'a, D, X, C, S, m![{ R }, A % ({ N })]>, f32),
    ) -> Self::Output {
        const { S::NO_COPIES };
        let folded: DmTensor<f32, X, C, S::Reduced, R> =
            within::<BY, T, D, X, C, S, R, A, m![A % ({ N })], _, _, _>(
                (self.0)(device),
                input,
                &self.1,
                seed,
            )
            .vector_inter_slice_reduce::<S::Reduced, R>(const { BY.across() })
            .vector_final()
            .transpose::<m![{ R } / 2], m![{ R } % 2 # 8]>()
            .commit_trim::<m![{ R } % 2]>()
            .commit();
        // SAFETY: every slice of a group holds the group's result.
        unsafe { folded.reshape() }
    }
}

/// The slices combine first, a packet to the next owner of the rows each: one whose packets all came
/// in a row would hold the others up in its float stage.
impl<'a, 'b, const BY: Monoid, const T: Tu, X, C, L, K, Q, R, A, Y, Unit, F, P, H>
    Module<(
        DmTensorView<'a, f32, X, C, Pair<L, K>, m![{ Q }, { R }, A]>,
        &'b VrfTensor<f32, X, C, Pair<L, Q>, Y>,
    )> for Fold<BY, F, DmTensor<f32, X, C, Pair<L, Q>, R>, Unit, Across<Q, A>>
where
    X: M,
    C: M,
    L: M,
    K: M,
    Q: M,
    R: M,
    A: AxisName,
    Y: M,
    Unit: Fn(&mut Device) -> &mut TuContext<T>,
    F: for<'l> Fn(
        Rows<'l, T, stage::Narrow, X, C, Pair<L, Q>, R, Symbol<A>, Fresh, { InterFirst }>,
    ) -> Rows<'l, T, P, X, C, Pair<L, Q>, R, Symbol<A>, H, { InterFirst }>,
    P: stage::Stage + stage::CanTransitionTo<stage::IntraSliceReduce>,
    H: StashState,
{
    type Output = DmTensor<f32, X, C, Pair<L, Q>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, seed): (
            DmTensorView<'a, f32, X, C, Pair<L, K>, m![{ Q }, { R }, A]>,
            &'b VrfTensor<f32, X, C, Pair<L, Q>, Y>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                !matches!(BY, Monoid::Mean),
                "a mean folds within its slices"
            )
        };
        let stream = (self.0)(device)
            .begin(input)
            .fetch::<m![{ R }, A / 8, { Q }], m![A % 8]>()
            .collect::<m![{ R }, A / 8, { Q }], m![A % 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<Pair<L, Q>, m![{ R }, A / 8]>(const { BY.across() })
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ R }, A / 4], m![A % 4]>();
        (self.1)(stream)
            .vector_intra_slice_reduce::<A, R, m![1 # 4]>(const { BY.within() })
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(const { BY.seed() }, seed)
            .vector_final()
            .transpose::<m![{ R } / 2], m![{ R } % 2 # 8]>()
            .commit_trim::<m![{ R } % 2]>()
            .commit()
    }
}

impl<const BY: Monoid, X: M, C: M, L: M, Q: M, R: M, A: AxisName, Unit, F>
    Fold<BY, F, DmTensor<f32, X, C, Pair<L, Q>, R>, Unit, Across<Q, A>>
{
    pub const fn new<const T: Tu, P, H>(unit: Unit, f: F) -> Self
    where
        Unit: Fn(&mut Device) -> &mut TuContext<T>,
        F: for<'l> Fn(
            Rows<'l, T, stage::Narrow, X, C, Pair<L, Q>, R, Symbol<A>, Fresh, { InterFirst }>,
        ) -> Rows<'l, T, P, X, C, Pair<L, Q>, R, Symbol<A>, H, { InterFirst }>,
        P: stage::Stage,
        H: StashState,
    {
        Self(unit, f, PhantomData)
    }
}

/// Each of the `R` rows of `input`, `f` of its values `O` of `A` combined onto `seed`.
fn within<'l, const BY: Monoid, const T: Tu, D, X, C, S, R, A, O, F, P, H>(
    unit: &'l mut TuContext<T>,
    input: DmTensorView<'l, D, X, C, S, m![{ R }, { O }]>,
    f: &F,
    seed: f32,
) -> VectorClipTensor<'l, T, f32, X, C, S, R, m![1 # 8], H, { IntraFirst }>
where
    D: Float,
    X: M,
    C: M,
    S: M,
    R: M,
    A: AxisName,
    O: ConstMapping,
    F: Fn(Rows<'l, T, stage::Narrow, X, C, S, R, O>) -> Rows<'l, T, P, X, C, S, R, O, H>,
    P: stage::Stage + stage::CanTransitionTo<stage::IntraSliceReduce>,
    H: StashState,
{
    let rows = f(unit
        .begin(input)
        .fetch::<m![{ R }, { O } / ({ Symbol<Fetched<D, O>> })], m![{ O } % ({ Symbol<Fetched<D, O>> })]>()
        .fetch_cast::<f32>()
        .collect::<m![{ R }, { O } / 8], m![{ O } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ R }, { O } / 4], m![{ O } % 4]>())
    .vector_intra_slice_reduce::<A, R, m![1 # 4]>(const { BY.within() });
    let rows = if const { matches!(BY, Monoid::Mean) } {
        rows.vector_fp_div(const { A::SIZE as f32 })
            .vector_widen_pad::<m![1 # 8]>()
    } else {
        rows.vector_widen_pad::<m![1 # 8]>()
    };
    rows.vector_clip(const { BY.seed() }, seed)
}

/// The slices a reduction over `Width` in `Part` chunks reduces across.
pub trait SliceReduce<Width: AxisName, Part: Count>: M {
    /// `Self` with the feature slices replaced by copies of their reduced value.
    type Reduced: M;
    /// Refuses slices that hold copies of a row, which a reduction would add too: pad them instead.
    const NO_COPIES: ();
}

type Copies<S> = Resize<Broadcast<256>, Symbol<SizeOf<S>>>;

impl<Width: AxisName, Part: Count + 'static> SliceReduce<Width, Part>
    for Stride<Symbol<Width>, Part>
{
    type Reduced = Copies<Self>;
    const NO_COPIES: () = ();
}

impl<Width: AxisName, Part: Count> SliceReduce<Width, Part>
    for Padding<Stride<Symbol<Width>, Part>, Broadcast<256>>
{
    type Reduced = Broadcast<256>;
    const NO_COPIES: () = ();
}

impl<Width: AxisName, Part: Count, Outer: ConstMapping, Inner: SliceReduce<Width, Part>>
    SliceReduce<Width, Part> for Pair<Outer, Inner>
{
    type Reduced = Pair<Outer, Inner::Reduced>;
    const NO_COPIES: () = {
        assert!(
            !Outer::MAP.has_copies(),
            "a slice reduction adds the copies of a row"
        );
        Inner::NO_COPIES
    };
}
