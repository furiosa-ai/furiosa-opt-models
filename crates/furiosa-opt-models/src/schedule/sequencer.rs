//! Four-method [`Sequencer`] trait (`empty`, `op`, `fold`, `branch`) over `crate::Op`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::{Device, DmTensor, HbmTensor, MaterializableScalar};
use serde::{Deserialize, Serialize};

use super::position::{Index, Range};
use super::quote::{Arg, DescribeOp, SingleTensor, TensorDesc, ToMapping, ValueType};
use crate::ops::method::TransferMethod;
use crate::ops::scaled::{ScaleFormat, Scaled};
use crate::ops::transfer::Transfer;

/// Typed SSA tensor value identifier in `ScheduleIr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ValId(pub usize);

/// Monotonic preorder operation identifier shared by `Quote` and `Device::scope("op:{}")`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OpId(pub usize);

/// Iteration axis metadata shared by `Eval` and `Quote`.
pub trait LoopAxis {
    type Base: LoopAxis<Base = Self::Base>;
    const NAME: &'static str;
    const TILE: Option<usize>;
    const VAR: &'static str;
}

macro_rules! loop_axes {
    ($($name:ident => ($label:literal, $var:literal)),* $(,)?) => {
        $(
            #[derive(Clone, Copy, Debug)]
            pub struct $name;

            impl LoopAxis for $name {
                type Base = $name;
                const NAME: &'static str = $label;
                const TILE: Option<usize> = None;
                const VAR: &'static str = $var;
            }
        )*
    };
}

loop_axes! {
    Layer => ("Layer", "l"),
    Row => ("Row", "t"),
    OutTile => ("OutTile", "o"),
    ReduceTile => ("ReduceTile", "k"),
}

/// Tiled view of `Axis` stepping by `N` elements per iteration.
#[derive(Clone, Copy, Debug)]
pub struct Tile<Axis, const N: usize>(PhantomData<Axis>);

impl<Axis: LoopAxis<Base = Axis>, const N: usize> LoopAxis for Tile<Axis, N> {
    type Base = Axis;
    const NAME: &'static str = Axis::NAME;
    const TILE: Option<usize> = {
        assert!(N > 0, "tile size must be non-zero");
        Some(N)
    };
    const VAR: &'static str = Axis::VAR;
}

/// Opaque tensor handle owned by a [`Sequencer`]: `&Handle` reads and by-value `Handle` updates.
#[repr(transparent)]
#[derive(Debug)]
pub struct Handle<S: Sequencer, T: TensorDesc>(pub(super) S::Repr<T>);

/// Tensor storage that [`Sequencer::empty`] can declare without emitting an operation.
pub trait EmptyTensor: SingleTensor + Sized {
    fn empty() -> Self;
}

impl<D, X, E> EmptyTensor for HbmTensor<D, X, E>
where
    D: super::quote::ScalarTag + MaterializableScalar,
    X: ToMapping,
    E: ToMapping,
{
    fn empty() -> Self {
        Self::new()
    }
}

impl<D, X, C, S, E> EmptyTensor for DmTensor<D, X, C, S, E>
where
    D: super::quote::ScalarTag + MaterializableScalar,
    X: ToMapping,
    C: ToMapping,
    S: ToMapping,
    E: ToMapping,
{
    fn empty() -> Self {
        Self::new()
    }
}

impl<C: EmptyTensor, S: EmptyTensor, F: ScaleFormat> EmptyTensor for Scaled<C, S, F>
where
    Self: SingleTensor,
{
    fn empty() -> Self {
        Self::new(C::empty(), S::empty())
    }
}

/// Per-layer weight accessor projecting one field from a rolled model container.
pub trait LayerView<Tag> {
    type Item;

    fn layer(&self, index: usize) -> &Self::Item;
}

/// Borrowed per-layer weight handle indexed directly by `(&w.field, l)`.
pub struct LayerParam<'m, M, Tag> {
    model: &'m M,
    tag: PhantomData<fn() -> Tag>,
}

impl<'m, M, Tag> LayerParam<'m, M, Tag> {
    pub const fn new(model: &'m M) -> Self {
        Self {
            model,
            tag: PhantomData,
        }
    }
}

impl<M: LayerView<Tag>, Tag> TensorDesc for LayerParam<'_, M, Tag>
where
    M::Item: TensorDesc,
{
    fn describe() -> ValueType {
        M::Item::describe()
    }
}

impl<const L: usize, W: TensorDesc> TensorDesc for [W; L] {
    fn describe() -> ValueType {
        W::describe()
    }
}

impl<const L: usize, W, Dst, Method: TransferMethod> crate::Op<(&[W; L], usize)>
    for Transfer<Dst, Method>
where
    Transfer<Dst, Method>: for<'a> crate::Op<&'a W, Output = Dst>,
{
    type Output = Dst;

    fn forward(&self, device: &mut Device, (weights, index): (&[W; L], usize)) -> Dst {
        crate::Op::forward(self, device, &weights[index % L])
    }
}

impl<M: LayerView<Tag>, Tag, Dst, Method: TransferMethod>
    crate::Op<(&LayerParam<'_, M, Tag>, usize)> for Transfer<Dst, Method>
where
    Transfer<Dst, Method>: for<'a> crate::Op<&'a M::Item, Output = Dst>,
{
    type Output = Dst;

    fn forward(
        &self,
        device: &mut Device,
        (weights, index): (&LayerParam<'_, M, Tag>, usize),
    ) -> Dst {
        crate::Op::forward(self, device, weights.model.layer(index))
    }
}

impl<M: LayerView<Tag>, Tag, Dst, Method: TransferMethod>
    crate::Op<(&LayerParam<'_, M, Tag>, usize, usize)> for Transfer<Dst, Method>
where
    Transfer<Dst, Method>: for<'a> crate::Op<(&'a M::Item, usize), Output = Dst>,
{
    type Output = Dst;

    fn forward(
        &self,
        device: &mut Device,
        (weights, layer, tile): (&LayerParam<'_, M, Tag>, usize, usize),
    ) -> Dst {
        crate::Op::forward(self, device, (weights.model.layer(layer), tile))
    }
}

pub trait EvalRepr: Sequencer {
    fn unwrap_ref<T: TensorDesc>(handle: &Handle<Self, T>) -> &T;
    fn unwrap_val<T: TensorDesc>(handle: Handle<Self, T>) -> T;
    fn wrap_val<T: TensorDesc>(val: T) -> Handle<Self, T>;
}

pub trait QuoteRepr: Sequencer {
    fn handle_id<T: TensorDesc>(handle: &Handle<Self, T>) -> ValId;
    fn id_handle<T: TensorDesc>(id: ValId) -> Handle<Self, T>;
}

/// Loop-carried or branch-merged handle bundle.
pub trait Value<S: Sequencer>: Sized {
    fn vals(&self, out: &mut Vec<ValId>)
    where
        S: QuoteRepr;

    fn rebind(vals: &[ValId], cursor: &mut usize) -> Self
    where
        S: QuoteRepr;
}

impl<S: Sequencer> Value<S> for () {
    fn vals(&self, _: &mut Vec<ValId>)
    where
        S: QuoteRepr,
    {
    }

    fn rebind(_: &[ValId], _: &mut usize) -> Self
    where
        S: QuoteRepr,
    {
    }
}

impl<S: Sequencer, T: TensorDesc> Value<S> for Handle<S, T> {
    fn vals(&self, out: &mut Vec<ValId>)
    where
        S: QuoteRepr,
    {
        out.push(S::handle_id(self));
    }

    fn rebind(vals: &[ValId], cursor: &mut usize) -> Self
    where
        S: QuoteRepr,
    {
        let id = vals[*cursor];
        *cursor += 1;
        S::id_handle(id)
    }
}

macro_rules! value_tuple {
    ($(($($idx:tt : $ty:ident),+)),* $(,)?) => {
        $(
            impl<S: Sequencer, $($ty: Value<S>),+> Value<S> for ($($ty,)+) {
                fn vals(&self, out: &mut Vec<ValId>)
                where
                    S: QuoteRepr,
                {
                    $(self.$idx.vals(out);)+
                }

                fn rebind(vals: &[ValId], cursor: &mut usize) -> Self
                where
                    S: QuoteRepr,
                {
                    ($($ty::rebind(vals, cursor),)+)
                }
            }
        )*
    };
}

value_tuple! {
    (0: A, 1: B),
    (0: A, 1: B, 2: C),
    (0: A, 1: B, 2: C, 3: D),
    (0: A, 1: B, 2: C, 3: D, 4: E),
    (0: A, 1: B, 2: C, 3: D, 4: E, 5: F),
    (0: A, 1: B, 2: C, 3: D, 4: E, 5: F, 6: G),
    (0: A, 1: B, 2: C, 3: D, 4: E, 5: F, 6: G, 7: H),
    (0: A, 1: B, 2: C, 3: D, 4: E, 5: F, 6: G, 7: H, 8: I),
    (0: A, 1: B, 2: C, 3: D, 4: E, 5: F, 6: G, 7: H, 8: I, 9: J),
    (0: A, 1: B, 2: C, 3: D, 4: E, 5: F, 6: G, 7: H, 8: I, 9: J, 10: K),
    (0: A, 1: B, 2: C, 3: D, 4: E, 5: F, 6: G, 7: H, 8: I, 9: J, 10: K, 11: L),
}

/// Single operand passed to [`Sequencer::op`]: owned handle, borrowed handle, or loop index.
pub trait OpArg<S: Sequencer>: Sized {
    type Raw;

    fn into_raw(self) -> Self::Raw
    where
        S: EvalRepr;

    fn push_arg(&self, out: &mut Vec<Arg>, owned: &mut Vec<usize>)
    where
        S: QuoteRepr;
}

impl<S: Sequencer, T: TensorDesc> OpArg<S> for Handle<S, T> {
    type Raw = T;

    fn into_raw(self) -> T
    where
        S: EvalRepr,
    {
        S::unwrap_val(self)
    }

    fn push_arg(&self, out: &mut Vec<Arg>, owned: &mut Vec<usize>)
    where
        S: QuoteRepr,
    {
        owned.push(out.len());
        out.push(Arg::Val {
            val: S::handle_id(self),
        });
    }
}

impl<'a, S: Sequencer, T: TensorDesc> OpArg<S> for &'a Handle<S, T> {
    type Raw = &'a T;

    fn into_raw(self) -> &'a T
    where
        S: EvalRepr,
    {
        S::unwrap_ref(self)
    }

    fn push_arg(&self, out: &mut Vec<Arg>, _owned: &mut Vec<usize>)
    where
        S: QuoteRepr,
    {
        out.push(Arg::Val {
            val: S::handle_id(self),
        });
    }
}

impl<S: Sequencer, Axis: LoopAxis> OpArg<S> for Index<Axis> {
    type Raw = usize;

    fn into_raw(self) -> usize
    where
        S: EvalRepr,
    {
        self.value()
    }

    fn push_arg(&self, out: &mut Vec<Arg>, _owned: &mut Vec<usize>)
    where
        S: QuoteRepr,
    {
        out.push(Arg::Idx {
            index: self.expr(Axis::NAME),
        });
    }
}

/// Operand bundle accepted by [`Sequencer::op`].
pub trait OpArgs<S: Sequencer>: Sized {
    type Raw;

    fn into_raw(self) -> Self::Raw
    where
        S: EvalRepr;

    fn push_args(&self, out: &mut Vec<Arg>, owned: &mut Vec<usize>)
    where
        S: QuoteRepr;
}

impl<S: Sequencer> OpArgs<S> for () {
    type Raw = ();

    fn into_raw(self)
    where
        S: EvalRepr,
    {
    }

    fn push_args(&self, _: &mut Vec<Arg>, _: &mut Vec<usize>)
    where
        S: QuoteRepr,
    {
    }
}

impl<S: Sequencer, T: TensorDesc> OpArgs<S> for Handle<S, T> {
    type Raw = T;

    fn into_raw(self) -> T
    where
        S: EvalRepr,
    {
        OpArg::into_raw(self)
    }

    fn push_args(&self, out: &mut Vec<Arg>, owned: &mut Vec<usize>)
    where
        S: QuoteRepr,
    {
        self.push_arg(out, owned);
    }
}

impl<'a, S: Sequencer, T: TensorDesc> OpArgs<S> for &'a Handle<S, T> {
    type Raw = &'a T;

    fn into_raw(self) -> &'a T
    where
        S: EvalRepr,
    {
        OpArg::into_raw(self)
    }

    fn push_args(&self, out: &mut Vec<Arg>, owned: &mut Vec<usize>)
    where
        S: QuoteRepr,
    {
        self.push_arg(out, owned);
    }
}

impl<S: Sequencer, Axis: LoopAxis> OpArgs<S> for Index<Axis> {
    type Raw = usize;

    fn into_raw(self) -> usize
    where
        S: EvalRepr,
    {
        <Self as OpArg<S>>::into_raw(self)
    }

    fn push_args(&self, out: &mut Vec<Arg>, owned: &mut Vec<usize>)
    where
        S: QuoteRepr,
    {
        <Self as OpArg<S>>::push_arg(self, out, owned);
    }
}

macro_rules! op_args_tuple {
    ($(($($idx:tt : $ty:ident),+)),* $(,)?) => {
        $(
            impl<S: Sequencer, $($ty: OpArg<S>),+> OpArgs<S> for ($($ty,)+) {
                type Raw = ($($ty::Raw,)+);

                fn into_raw(self) -> Self::Raw
                where
                    S: EvalRepr,
                {
                    ($(self.$idx.into_raw(),)+)
                }

                fn push_args(&self, out: &mut Vec<Arg>, owned: &mut Vec<usize>)
                where
                    S: QuoteRepr,
                {
                    $(self.$idx.push_arg(out, owned);)+
                }
            }
        )*
    };
}

op_args_tuple! {
    (0: A, 1: B),
    (0: A, 1: B, 2: C),
    (0: A, 1: B, 2: C, 3: D),
    (0: A, 1: B, 2: C, 3: D, 4: E),
    (0: A, 1: B, 2: C, 3: D, 4: E, 5: F),
}

/// Output handle mapping returned by [`Sequencer::op`].
pub trait OpOut<S: Sequencer>: Sized {
    type Handles;

    fn wrap_eval(self) -> Self::Handles
    where
        S: EvalRepr;

    fn describe_outs(out: &mut Vec<ValueType>);

    fn wrap_quote(vals: &[ValId]) -> Self::Handles
    where
        S: QuoteRepr;
}

impl<S: Sequencer> OpOut<S> for () {
    type Handles = ();

    fn wrap_eval(self)
    where
        S: EvalRepr,
    {
    }

    fn describe_outs(_: &mut Vec<ValueType>) {}

    fn wrap_quote(_: &[ValId])
    where
        S: QuoteRepr,
    {
    }
}

impl<S: Sequencer, T: SingleTensor> OpOut<S> for T {
    type Handles = Handle<S, T>;

    fn wrap_eval(self) -> Handle<S, T>
    where
        S: EvalRepr,
    {
        S::wrap_val(self)
    }

    fn describe_outs(out: &mut Vec<ValueType>) {
        out.push(T::describe());
    }

    fn wrap_quote(vals: &[ValId]) -> Handle<S, T>
    where
        S: QuoteRepr,
    {
        S::id_handle(vals[0])
    }
}

impl<S: Sequencer, A: SingleTensor, B: SingleTensor> OpOut<S> for (A, B) {
    type Handles = (Handle<S, A>, Handle<S, B>);

    fn wrap_eval(self) -> Self::Handles
    where
        S: EvalRepr,
    {
        (S::wrap_val(self.0), S::wrap_val(self.1))
    }

    fn describe_outs(out: &mut Vec<ValueType>) {
        out.push(A::describe());
        out.push(B::describe());
    }

    fn wrap_quote(vals: &[ValId]) -> Self::Handles
    where
        S: QuoteRepr,
    {
        (S::id_handle(vals[0]), S::id_handle(vals[1]))
    }
}

impl<S: Sequencer, A: SingleTensor, B: SingleTensor, C: SingleTensor> OpOut<S> for (A, B, C) {
    type Handles = (Handle<S, A>, Handle<S, B>, Handle<S, C>);

    fn wrap_eval(self) -> Self::Handles
    where
        S: EvalRepr,
    {
        (
            S::wrap_val(self.0),
            S::wrap_val(self.1),
            S::wrap_val(self.2),
        )
    }

    fn describe_outs(out: &mut Vec<ValueType>) {
        out.push(A::describe());
        out.push(B::describe());
        out.push(C::describe());
    }

    fn wrap_quote(vals: &[ValId]) -> Self::Handles
    where
        S: QuoteRepr,
    {
        (
            S::id_handle(vals[0]),
            S::id_handle(vals[1]),
            S::id_handle(vals[2]),
        )
    }
}

/// Polymorphic tagless-final sequencer shared by device `Eval` and host `Quote`.
pub trait Sequencer: Sized {
    type Repr<T: TensorDesc>;

    fn empty<T: EmptyTensor>(&mut self) -> Handle<Self, T>;

    fn op<O, A>(&mut self, op: O, args: A) -> <O::Output as OpOut<Self>>::Handles
    where
        A: OpArgs<Self>,
        O: crate::Op<A::Raw> + DescribeOp<A::Raw>,
        O::Output: OpOut<Self>;

    fn fold<Axis, V>(
        &mut self,
        range: Range<Axis>,
        init: V,
        body: impl FnMut(&mut Self, Index<Axis>, V) -> V,
    ) -> V
    where
        Axis: LoopAxis,
        V: Value<Self>;

    fn branch<Axis, V>(
        &mut self,
        range: Range<Axis>,
        threshold: usize,
        input: V,
        then_arm: impl FnOnce(&mut Self, V) -> V,
        else_arm: impl FnOnce(&mut Self, V) -> V,
    ) -> V
    where
        Axis: LoopAxis<Base = Axis>,
        V: Value<Self>;
}
