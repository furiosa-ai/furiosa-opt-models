//! Tagless-final [`Sequencer`] trait and typed handle/operand/carry traits over [`crate::Module`].

use core::marker::PhantomData;

use furiosa_opt_std::prelude::{AxisName, HbmTensor, M, MaterializableScalar, bf16};
use serde::{Deserialize, Serialize};

use super::position::{Axis, Condition, IdxExpr, Index, Layer, Range};
use super::quote::Operand;
use crate::Module;
use crate::ops::describe::Describe;
use crate::ops::index::gather::{self as blocks_gather, Prefix, PrefixZeroed};
use crate::ops::normalization::Centered;
use crate::ops::transfer::{ChipShard, ClusterSlice, LocalFirst, SlicePrefix, SubRange};
use crate::tensor::cache::{Blocks, Layer as CacheLayer};
use crate::tensor::describe::{Alloc, ScalarTag, SingleTensor, TensorDesc, ValueType};
use crate::tensor::map::ToMapping;
use crate::tensor::memory::Memory;
use crate::tensor::parallel::Chip;

/// Typed SSA tensor value identifier in serialized schedule IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ValId(pub usize);

/// Monotonic preorder operation identifier shared by `Quote` and `Device::scope("op:{}")`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OpId(pub usize);

/// Opaque tensor handle owned by a [`Sequencer`]: `&Handle` reads, `&mut Handle` mutates in place,
/// and by-value `Handle` moves ownership.
#[repr(transparent)]
#[derive(Debug)]
pub struct Handle<S: Sequencer, T: TensorDesc>(pub(super) S::Value<T>);

impl<S: Sequencer, T: TensorDesc + Copy> Clone for Handle<S, T>
where
    S::Value<T>: Copy,
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<S: Sequencer, T: TensorDesc + Copy> Copy for Handle<S, T> where S::Value<T>: Copy {}

/// Device representation accessors for [`super::eval::Eval`].
pub trait EvalRepr: Sequencer {
    fn unwrap_ref<T: TensorDesc>(handle: &Handle<Self, T>) -> &T;
    fn unwrap_mut<T: TensorDesc>(handle: &mut Handle<Self, T>) -> &mut T;
    fn unwrap_val<T: TensorDesc>(handle: Handle<Self, T>) -> T;
    fn wrap_val<T: TensorDesc>(val: T) -> Handle<Self, T>;
}

/// Host SSA representation accessors for [`super::quote::Quote`].
pub trait QuoteRepr: Sequencer {
    fn handle_id<T: TensorDesc>(handle: &Handle<Self, T>) -> ValId;
    fn set_id<T: TensorDesc>(handle: &mut Handle<Self, T>, id: ValId);
    fn id_handle<T: TensorDesc>(id: ValId) -> Handle<Self, T>;
}

/// Values crossing a [`Sequencer::fold`] or [`Sequencer::branch`] boundary.
pub trait Carry<S: Sequencer>: Sized {
    fn vals(&self, out: &mut Vec<ValId>)
    where
        S: QuoteRepr;

    fn rebind(vals: &[ValId], cursor: &mut usize) -> Self
    where
        S: QuoteRepr;
}

impl<S: Sequencer> Carry<S> for () {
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

impl<S: Sequencer, T: TensorDesc> Carry<S> for Handle<S, T> {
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

impl<S: Sequencer, A: Carry<S>, B: Carry<S>> Carry<S> for (A, B) {
    fn vals(&self, out: &mut Vec<ValId>)
    where
        S: QuoteRepr,
    {
        self.0.vals(out);
        self.1.vals(out);
    }

    fn rebind(vals: &[ValId], cursor: &mut usize) -> Self
    where
        S: QuoteRepr,
    {
        (A::rebind(vals, cursor), B::rebind(vals, cursor))
    }
}

impl<S: Sequencer, A: Carry<S>, B: Carry<S>, C: Carry<S>> Carry<S> for (A, B, C) {
    fn vals(&self, out: &mut Vec<ValId>)
    where
        S: QuoteRepr,
    {
        self.0.vals(out);
        self.1.vals(out);
        self.2.vals(out);
    }

    fn rebind(vals: &[ValId], cursor: &mut usize) -> Self
    where
        S: QuoteRepr,
    {
        (
            A::rebind(vals, cursor),
            B::rebind(vals, cursor),
            C::rebind(vals, cursor),
        )
    }
}

impl<S: Sequencer, A: Carry<S>, B: Carry<S>, C: Carry<S>, D: Carry<S>> Carry<S> for (A, B, C, D) {
    fn vals(&self, out: &mut Vec<ValId>)
    where
        S: QuoteRepr,
    {
        self.0.vals(out);
        self.1.vals(out);
        self.2.vals(out);
        self.3.vals(out);
    }

    fn rebind(vals: &[ValId], cursor: &mut usize) -> Self
    where
        S: QuoteRepr,
    {
        (
            A::rebind(vals, cursor),
            B::rebind(vals, cursor),
            C::rebind(vals, cursor),
            D::rebind(vals, cursor),
        )
    }
}

/// Single operand passed to [`Sequencer::step`].
pub trait Arg<S: Sequencer>: Sized {
    type Raw;

    fn into_raw(self) -> Self::Raw
    where
        S: EvalRepr;

    fn push_arg(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr;

    fn rebind_mut(&mut self, updated: &[ValId], cursor: &mut usize)
    where
        S: QuoteRepr,
    {
        let _ = (updated, cursor);
    }
}

impl<S: Sequencer> Arg<S> for () {
    type Raw = ();

    fn into_raw(self)
    where
        S: EvalRepr,
    {
    }

    fn push_arg(&self, _: &mut Vec<Operand>, _: &mut Vec<usize>, _: &mut Vec<(usize, ValId)>)
    where
        S: QuoteRepr,
    {
    }
}

impl<S: Sequencer, T: TensorDesc> Arg<S> for Handle<S, T> {
    type Raw = T;

    fn into_raw(self) -> T
    where
        S: EvalRepr,
    {
        S::unwrap_val(self)
    }

    fn push_arg(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        _mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        if !T::BORROWED {
            owned.push(out.len());
        }
        out.push(Operand::Val {
            val: S::handle_id(self),
        });
    }
}

impl<'a, S: Sequencer, T: TensorDesc> Arg<S> for &'a Handle<S, T> {
    type Raw = &'a T;

    fn into_raw(self) -> &'a T
    where
        S: EvalRepr,
    {
        S::unwrap_ref(self)
    }

    fn push_arg(
        &self,
        out: &mut Vec<Operand>,
        _owned: &mut Vec<usize>,
        _mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        out.push(Operand::Val {
            val: S::handle_id(self),
        });
    }
}

impl<'a, S: Sequencer, T: TensorDesc> Arg<S> for &'a mut Handle<S, T> {
    type Raw = &'a mut T;

    fn into_raw(self) -> &'a mut T
    where
        S: EvalRepr,
    {
        S::unwrap_mut(self)
    }

    fn push_arg(
        &self,
        out: &mut Vec<Operand>,
        _owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        let val = S::handle_id(self);
        mutated.push((out.len(), val));
        out.push(Operand::Val { val });
    }

    fn rebind_mut(&mut self, updated: &[ValId], cursor: &mut usize)
    where
        S: QuoteRepr,
    {
        let id = updated[*cursor];
        *cursor += 1;
        S::set_id(self, id);
    }
}

impl<S: Sequencer, A: Axis> Arg<S> for Index<A> {
    type Raw = usize;

    fn into_raw(self) -> usize
    where
        S: EvalRepr,
    {
        self.value()
    }

    fn push_arg(
        &self,
        out: &mut Vec<Operand>,
        _owned: &mut Vec<usize>,
        _mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        out.push(Operand::Idx {
            index: self.expr(A::NAME),
        });
    }
}

impl<S: Sequencer> Arg<S> for usize {
    type Raw = usize;

    fn into_raw(self) -> usize
    where
        S: EvalRepr,
    {
        self
    }

    fn push_arg(
        &self,
        out: &mut Vec<Operand>,
        _owned: &mut Vec<usize>,
        _mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        out.push(Operand::Idx {
            index: IdxExpr::Const { value: *self },
        });
    }
}

impl<S: Sequencer, A: Arg<S>, B: Arg<S>> Arg<S> for (A, B) {
    type Raw = (A::Raw, B::Raw);

    fn into_raw(self) -> Self::Raw
    where
        S: EvalRepr,
    {
        (self.0.into_raw(), self.1.into_raw())
    }

    fn push_arg(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        self.0.push_arg(out, owned, mutated);
        self.1.push_arg(out, owned, mutated);
    }

    fn rebind_mut(&mut self, updated: &[ValId], cursor: &mut usize)
    where
        S: QuoteRepr,
    {
        self.0.rebind_mut(updated, cursor);
        self.1.rebind_mut(updated, cursor);
    }
}

impl<S: Sequencer, A: Arg<S>, B: Arg<S>, C: Arg<S>> Arg<S> for (A, B, C) {
    type Raw = (A::Raw, B::Raw, C::Raw);

    fn into_raw(self) -> Self::Raw
    where
        S: EvalRepr,
    {
        (self.0.into_raw(), self.1.into_raw(), self.2.into_raw())
    }

    fn push_arg(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        self.0.push_arg(out, owned, mutated);
        self.1.push_arg(out, owned, mutated);
        self.2.push_arg(out, owned, mutated);
    }

    fn rebind_mut(&mut self, updated: &[ValId], cursor: &mut usize)
    where
        S: QuoteRepr,
    {
        self.0.rebind_mut(updated, cursor);
        self.1.rebind_mut(updated, cursor);
        self.2.rebind_mut(updated, cursor);
    }
}

/// Operand bundle accepted by [`Sequencer::step`].
pub trait Args<S: Sequencer>: Sized {
    type Raw;

    fn into_raw(self) -> Self::Raw
    where
        S: EvalRepr;

    fn push_args(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr;

    fn rebind_mut(&mut self, updated: &[ValId], cursor: &mut usize)
    where
        S: QuoteRepr,
    {
        let _ = (updated, cursor);
    }
}

impl<S: Sequencer> Args<S> for () {
    type Raw = ();

    fn into_raw(self)
    where
        S: EvalRepr,
    {
    }

    fn push_args(&self, _: &mut Vec<Operand>, _: &mut Vec<usize>, _: &mut Vec<(usize, ValId)>)
    where
        S: QuoteRepr,
    {
    }
}

impl<S: Sequencer, T: TensorDesc> Args<S> for Handle<S, T> {
    type Raw = T;

    fn into_raw(self) -> T
    where
        S: EvalRepr,
    {
        Arg::into_raw(self)
    }

    fn push_args(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        self.push_arg(out, owned, mutated);
    }
}

impl<'a, S: Sequencer, T: TensorDesc> Args<S> for &'a Handle<S, T> {
    type Raw = &'a T;

    fn into_raw(self) -> &'a T
    where
        S: EvalRepr,
    {
        Arg::into_raw(self)
    }

    fn push_args(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        self.push_arg(out, owned, mutated);
    }
}

impl<'a, S: Sequencer, T: TensorDesc> Args<S> for &'a mut Handle<S, T> {
    type Raw = &'a mut T;

    fn into_raw(self) -> &'a mut T
    where
        S: EvalRepr,
    {
        Arg::into_raw(self)
    }

    fn push_args(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        self.push_arg(out, owned, mutated);
    }

    fn rebind_mut(&mut self, updated: &[ValId], cursor: &mut usize)
    where
        S: QuoteRepr,
    {
        Arg::rebind_mut(self, updated, cursor);
    }
}

impl<S: Sequencer, A: Axis> Args<S> for Index<A> {
    type Raw = usize;

    fn into_raw(self) -> usize
    where
        S: EvalRepr,
    {
        <Self as Arg<S>>::into_raw(self)
    }

    fn push_args(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        <Self as Arg<S>>::push_arg(self, out, owned, mutated);
    }
}

impl<S: Sequencer> Args<S> for usize {
    type Raw = usize;

    fn into_raw(self) -> usize
    where
        S: EvalRepr,
    {
        <Self as Arg<S>>::into_raw(self)
    }

    fn push_args(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        <Self as Arg<S>>::push_arg(self, out, owned, mutated);
    }
}

impl<S: Sequencer, A: Arg<S>, B: Arg<S>> Args<S> for (A, B) {
    type Raw = (A::Raw, B::Raw);

    fn into_raw(self) -> Self::Raw
    where
        S: EvalRepr,
    {
        (self.0.into_raw(), self.1.into_raw())
    }

    fn push_args(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        self.0.push_arg(out, owned, mutated);
        self.1.push_arg(out, owned, mutated);
    }

    fn rebind_mut(&mut self, updated: &[ValId], cursor: &mut usize)
    where
        S: QuoteRepr,
    {
        self.0.rebind_mut(updated, cursor);
        self.1.rebind_mut(updated, cursor);
    }
}

impl<S: Sequencer, A: Arg<S>, B: Arg<S>, C: Arg<S>> Args<S> for (A, B, C) {
    type Raw = (A::Raw, B::Raw, C::Raw);

    fn into_raw(self) -> Self::Raw
    where
        S: EvalRepr,
    {
        (self.0.into_raw(), self.1.into_raw(), self.2.into_raw())
    }

    fn push_args(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        self.0.push_arg(out, owned, mutated);
        self.1.push_arg(out, owned, mutated);
        self.2.push_arg(out, owned, mutated);
    }

    fn rebind_mut(&mut self, updated: &[ValId], cursor: &mut usize)
    where
        S: QuoteRepr,
    {
        self.0.rebind_mut(updated, cursor);
        self.1.rebind_mut(updated, cursor);
        self.2.rebind_mut(updated, cursor);
    }
}

impl<S: Sequencer, A: Arg<S>, B: Arg<S>, C: Arg<S>, D: Arg<S>> Args<S> for (A, B, C, D) {
    type Raw = (A::Raw, B::Raw, C::Raw, D::Raw);

    fn into_raw(self) -> Self::Raw
    where
        S: EvalRepr,
    {
        (
            self.0.into_raw(),
            self.1.into_raw(),
            self.2.into_raw(),
            self.3.into_raw(),
        )
    }

    fn push_args(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        self.0.push_arg(out, owned, mutated);
        self.1.push_arg(out, owned, mutated);
        self.2.push_arg(out, owned, mutated);
        self.3.push_arg(out, owned, mutated);
    }

    fn rebind_mut(&mut self, updated: &[ValId], cursor: &mut usize)
    where
        S: QuoteRepr,
    {
        self.0.rebind_mut(updated, cursor);
        self.1.rebind_mut(updated, cursor);
        self.2.rebind_mut(updated, cursor);
        self.3.rebind_mut(updated, cursor);
    }
}

impl<S: Sequencer, T: Arg<S>> Arg<S> for Centered<T> {
    type Raw = Centered<T::Raw>;

    fn into_raw(self) -> Self::Raw
    where
        S: EvalRepr,
    {
        Centered(self.0.into_raw())
    }

    fn push_arg(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        self.0.push_arg(out, owned, mutated);
    }

    fn rebind_mut(&mut self, updated: &[ValId], cursor: &mut usize)
    where
        S: QuoteRepr,
    {
        self.0.rebind_mut(updated, cursor);
    }
}

impl<S: Sequencer> Arg<S> for LocalFirst<usize> {
    type Raw = Self;

    fn into_raw(self) -> Self
    where
        S: EvalRepr,
    {
        self
    }

    fn push_arg(&self, out: &mut Vec<Operand>, _: &mut Vec<usize>, _: &mut Vec<(usize, ValId)>)
    where
        S: QuoteRepr,
    {
        out.push(Operand::Idx {
            index: IdxExpr::Const { value: self.0 },
        });
    }
}

impl<S: Sequencer, A: Axis> Arg<S> for LocalFirst<Index<A>> {
    type Raw = LocalFirst<usize>;

    fn into_raw(self) -> LocalFirst<usize>
    where
        S: EvalRepr,
    {
        LocalFirst(self.0.value())
    }

    fn push_arg(&self, out: &mut Vec<Operand>, _: &mut Vec<usize>, _: &mut Vec<(usize, ValId)>)
    where
        S: QuoteRepr,
    {
        out.push(Operand::Idx {
            index: self.0.expr(A::NAME),
        });
    }
}

impl<S: Sequencer> Arg<S> for ClusterSlice<usize> {
    type Raw = Self;

    fn into_raw(self) -> Self
    where
        S: EvalRepr,
    {
        self
    }

    fn push_arg(&self, out: &mut Vec<Operand>, _: &mut Vec<usize>, _: &mut Vec<(usize, ValId)>)
    where
        S: QuoteRepr,
    {
        out.push(Operand::Idx {
            index: IdxExpr::Const { value: self.0 },
        });
    }
}

impl<S: Sequencer, A: Axis> Arg<S> for ClusterSlice<Index<A>> {
    type Raw = ClusterSlice<usize>;

    fn into_raw(self) -> ClusterSlice<usize>
    where
        S: EvalRepr,
    {
        ClusterSlice(self.0.value())
    }

    fn push_arg(&self, out: &mut Vec<Operand>, _: &mut Vec<usize>, _: &mut Vec<(usize, ValId)>)
    where
        S: QuoteRepr,
    {
        out.push(Operand::Idx {
            index: self.0.expr(A::NAME),
        });
    }
}

impl<S: Sequencer> Arg<S> for ChipShard<usize> {
    type Raw = Self;

    fn into_raw(self) -> Self
    where
        S: EvalRepr,
    {
        self
    }

    fn push_arg(&self, out: &mut Vec<Operand>, _: &mut Vec<usize>, _: &mut Vec<(usize, ValId)>)
    where
        S: QuoteRepr,
    {
        out.push(Operand::Idx {
            index: IdxExpr::Const { value: self.0 },
        });
    }
}

impl<S: Sequencer> Arg<S> for ChipShard<()> {
    type Raw = Self;

    fn into_raw(self) -> Self
    where
        S: EvalRepr,
    {
        self
    }

    fn push_arg(&self, out: &mut Vec<Operand>, _: &mut Vec<usize>, _: &mut Vec<(usize, ValId)>)
    where
        S: QuoteRepr,
    {
        out.push(Operand::Idx {
            index: IdxExpr::Start {
                axis: "chip".to_owned(),
                off: 0,
            },
        });
    }
}

impl<S: Sequencer, A: Axis> Arg<S> for ChipShard<Index<A>> {
    type Raw = ChipShard<usize>;

    fn into_raw(self) -> ChipShard<usize>
    where
        S: EvalRepr,
    {
        ChipShard(self.0.value())
    }

    fn push_arg(&self, out: &mut Vec<Operand>, _: &mut Vec<usize>, _: &mut Vec<(usize, ValId)>)
    where
        S: QuoteRepr,
    {
        out.push(Operand::Idx {
            index: self.0.expr(A::NAME),
        });
    }
}

impl<S: Sequencer, const COUNT: usize> Arg<S> for SubRange<COUNT> {
    type Raw = Self;

    fn into_raw(self) -> Self
    where
        S: EvalRepr,
    {
        self
    }

    fn push_arg(&self, out: &mut Vec<Operand>, _: &mut Vec<usize>, _: &mut Vec<(usize, ValId)>)
    where
        S: QuoteRepr,
    {
        out.push(Operand::Idx {
            index: IdxExpr::Const { value: self.0 },
        });
    }
}

impl<S: Sequencer, const OFF: usize, const LEN: usize> Arg<S> for SlicePrefix<OFF, LEN> {
    type Raw = Self;

    fn into_raw(self) -> Self
    where
        S: EvalRepr,
    {
        self
    }

    fn push_arg(&self, out: &mut Vec<Operand>, _: &mut Vec<usize>, _: &mut Vec<(usize, ValId)>)
    where
        S: QuoteRepr,
    {
        out.push(Operand::Idx {
            index: IdxExpr::Const { value: OFF },
        });
    }
}

/// Sequencer-polymorphic argument bundle for paged block KV `Gather` (`Read`/`Prefix`).
pub struct BlocksRead<
    'a,
    S: Sequencer,
    Heads: AxisName,
    Head: AxisName,
    C: M,
    Sl: M,
    E: M,
    I: ToMapping,
    Chips: ToMapping + 'static = Chip,
> {
    pub pool: CacheLayer<&'a Handle<S, Blocks<Heads, Head, bf16, Chips>>>,
    pub indices: &'a Handle<S, HbmTensor<i32, Chips, I>>,
    pub output: PhantomData<(C, S, Sl, E)>,
}

impl<
    'a,
    S: Sequencer,
    Heads: AxisName,
    Head: AxisName,
    C: M,
    Sl: M,
    E: M,
    I: ToMapping,
    Chips: ToMapping + 'static,
> Args<S> for BlocksRead<'a, S, Heads, Head, C, Sl, E, I, Chips>
{
    type Raw = blocks_gather::Read<'a, Heads, Head, C, Sl, E, I, Chips>;

    fn into_raw(self) -> Self::Raw
    where
        S: EvalRepr,
    {
        blocks_gather::Read {
            pool: CacheLayer {
                blocks: S::unwrap_ref(self.pool.blocks),
                entry: self.pool.entry,
            },
            indices: S::unwrap_ref(self.indices),
            output: PhantomData,
        }
    }

    fn push_args(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        self.pool.blocks.push_arg(out, owned, mutated);
        <usize as Arg<S>>::push_arg(&self.pool.entry, out, owned, mutated);
        self.indices.push_arg(out, owned, mutated);
    }
}

impl<S: Sequencer, R: Args<S>, Sparse: M, L: Arg<S>> Args<S> for Prefix<R, Sparse, L> {
    type Raw = Prefix<R::Raw, Sparse, L::Raw>;

    fn into_raw(self) -> Self::Raw
    where
        S: EvalRepr,
    {
        Prefix {
            read: self.read.into_raw(),
            lengths: self.lengths.into_raw(),
            offset: self.offset,
            sparse: PhantomData,
        }
    }

    fn push_args(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        self.read.push_args(out, owned, mutated);
        self.lengths.push_arg(out, owned, mutated);
        out.push(Operand::Idx {
            index: IdxExpr::Const {
                value: self.offset as usize,
            },
        });
    }

    fn rebind_mut(&mut self, updated: &[ValId], cursor: &mut usize)
    where
        S: QuoteRepr,
    {
        self.read.rebind_mut(updated, cursor);
        self.lengths.rebind_mut(updated, cursor);
    }
}

impl<S: Sequencer, R: Args<S>, Sparse: M, L: Arg<S>> Args<S> for PrefixZeroed<R, Sparse, L> {
    type Raw = PrefixZeroed<R::Raw, Sparse, L::Raw>;

    fn into_raw(self) -> Self::Raw
    where
        S: EvalRepr,
    {
        PrefixZeroed {
            read: self.read.into_raw(),
            lengths: self.lengths.into_raw(),
            offset: self.offset,
            sparse: PhantomData,
        }
    }

    fn push_args(
        &self,
        out: &mut Vec<Operand>,
        owned: &mut Vec<usize>,
        mutated: &mut Vec<(usize, ValId)>,
    ) where
        S: QuoteRepr,
    {
        self.read.push_args(out, owned, mutated);
        self.lengths.push_arg(out, owned, mutated);
        out.push(Operand::Idx {
            index: IdxExpr::Const {
                value: self.offset as usize,
            },
        });
    }

    fn rebind_mut(&mut self, updated: &[ValId], cursor: &mut usize)
    where
        S: QuoteRepr,
    {
        self.read.rebind_mut(updated, cursor);
        self.lengths.rebind_mut(updated, cursor);
    }
}

/// Output handle mapping returned by [`Sequencer::step`].
pub trait Output<S: Sequencer>: Sized {
    type Handles;

    fn wrap_eval(self) -> Self::Handles
    where
        S: EvalRepr;

    fn describe_outs(out: &mut Vec<ValueType>);

    fn wrap_quote(vals: &[ValId]) -> Self::Handles
    where
        S: QuoteRepr;
}

impl<S: Sequencer> Output<S> for () {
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

impl<S: Sequencer, T: SingleTensor> Output<S> for T {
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

impl<S: Sequencer, A: SingleTensor, B: SingleTensor> Output<S> for (A, B) {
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

impl<S: Sequencer, A: SingleTensor, B: SingleTensor, C: SingleTensor> Output<S> for (A, B, C) {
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
    type Mem: Memory;
    type Value<T: TensorDesc>;

    fn empty<T: Alloc>(&mut self) -> Handle<Self, T>;

    fn param<'a, D, C, E>(
        &mut self,
        tensor: &'a <Self::Mem as Memory>::Tensor<D, C, E>,
    ) -> Handle<Self, &'a HbmTensor<D, C, E>>
    where
        D: ScalarTag + MaterializableScalar,
        C: ToMapping + 'static,
        E: ToMapping + 'static;

    fn layer_param<const N: usize, D, C, E>(
        &mut self,
        stacked: &<Self::Mem as Memory>::Layered<N, D, C, E>,
        layer: Index<Layer>,
    ) -> Handle<Self, HbmTensor<D, C, E>>
    where
        D: ScalarTag + MaterializableScalar,
        C: ToMapping + 'static,
        E: ToMapping + 'static;

    fn step<M, A>(&mut self, module: &M, args: A) -> <M::Output as Output<Self>>::Handles
    where
        A: Args<Self>,
        M: Module<A::Raw> + Describe<A::Raw>,
        M::Output: Output<Self>;

    fn fold<A, V>(
        &mut self,
        range: Range<A>,
        init: V,
        body: impl FnMut(&mut Self, Index<A>, V) -> V,
    ) -> V
    where
        A: Axis,
        V: Carry<Self>;

    fn branch<A, I, O>(
        &mut self,
        cond: Condition<A>,
        input: I,
        then_arm: impl FnOnce(&mut Self, I) -> O,
        else_arm: impl FnOnce(&mut Self, I) -> O,
    ) -> O
    where
        A: Axis,
        I: Carry<Self>,
        O: Carry<Self>;
}
