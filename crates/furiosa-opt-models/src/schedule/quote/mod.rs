//! Host [`Quote`] interpreter emitting canonical v1 `ScheduleIr` JSON over `src/ops/`.

use core::marker::PhantomData;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::position::{CountCarrier, CountProjection, CountRange, IdxExpr, Index, Range};
use super::sequencer::{
    EmptyTensor, Handle, LoopAxis, OpArgs, OpId, OpOut, QuoteRepr, Sequencer, ValId, Value,
};

mod leaves;
mod leaves_moe;
mod reflect;
mod value;

pub use reflect::{
    AxisSpec, ComputeUnit, DescribeOp, ExecMethodSpec, OpDesc, Param, SwitchOf, SwitchSpec, UnitTag,
};
pub use value::{
    MappingSpec, PadKind, ScalarKind, ScalarTag, ScaleFormatKind, SingleTensor, TensorDesc,
    ToMapping, UnscaledDesc, UnscaledTensor, ValueType,
};

/// Symbolic tensor handle representation carried by [`Quote`].
#[derive(Debug)]
pub struct QuoteVal<T> {
    id: ValId,
    value: PhantomData<fn() -> T>,
}

impl<T> Clone for QuoteVal<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for QuoteVal<T> {}

impl<T> QuoteVal<T> {
    fn new(id: ValId) -> Self {
        Self {
            id,
            value: PhantomData,
        }
    }
}

/// Operand reference recorded on a [`Stmt::Op`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Arg {
    Val { val: ValId },
    Idx { index: IdxExpr },
}

/// Loop-carried SSA edge threading `init -> param -> result -> out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CarryEdge {
    pub init: ValId,
    pub param: ValId,
    pub result: ValId,
    pub out: ValId,
}

/// Branch phi edge merging `then_val` and `else_val` into `out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MergeEdge {
    pub then_val: ValId,
    pub else_val: ValId,
    pub out: ValId,
}

/// Canonical v1 `ScheduleIr` statement (`Empty`, `Op`, `Fold`, or `Branch`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Stmt {
    Empty {
        out: ValId,
    },
    Op {
        id: OpId,
        op: String,
        params: Vec<Param>,
        method: ExecMethodSpec,
        args: Vec<Arg>,
        outs: Vec<ValId>,
        aliases: Vec<[usize; 2]>,
    },
    Fold {
        axis: String,
        tile: Option<usize>,
        start: IdxExpr,
        end: IdxExpr,
        var: String,
        carries: Vec<CarryEdge>,
        body: Vec<Stmt>,
    },
    Branch {
        axis: String,
        threshold: usize,
        inputs: Vec<ValId>,
        merges: Vec<MergeEdge>,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
}

/// Canonical v1 Typed SSA `ScheduleIr` document.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleIr {
    pub schema_version: u32,
    pub family: String,
    pub chips: usize,
    pub inputs: Vec<ValId>,
    pub outputs: Vec<ValId>,
    pub values: BTreeMap<ValId, ValueType>,
    pub body: Vec<Stmt>,
}

/// Host-side [`Sequencer`] extracting canonical v1 [`ScheduleIr`] in preorder.
pub struct Quote {
    family: String,
    chips: usize,
    inputs: Vec<ValId>,
    values: BTreeMap<ValId, ValueType>,
    frames: Vec<Vec<Stmt>>,
    next_val: usize,
    next_op: usize,
}

impl Quote {
    pub fn new(family: impl Into<String>, chips: usize) -> Self {
        Self {
            family: family.into(),
            chips,
            inputs: Vec::new(),
            values: BTreeMap::new(),
            frames: vec![Vec::new()],
            next_val: 0,
            next_op: 0,
        }
    }

    pub fn input<T: TensorDesc>(&mut self) -> Handle<Self, T> {
        let id = self.alloc(T::describe());
        self.inputs.push(id);
        Handle(QuoteVal::new(id))
    }

    pub fn finish<V: Value<Self>>(mut self, output: V) -> ScheduleIr {
        let mut outputs = Vec::new();
        output.vals(&mut outputs);
        ScheduleIr {
            schema_version: 1,
            family: self.family,
            chips: self.chips,
            inputs: self.inputs,
            outputs,
            values: self.values,
            body: self.frames.pop().unwrap_or_default(),
        }
    }

    fn alloc(&mut self, ty: ValueType) -> ValId {
        let id = ValId(self.next_val);
        self.next_val += 1;
        self.values.insert(id, ty);
        id
    }

    fn clone_val(&mut self, src: ValId) -> ValId {
        let ty = self.values[&src].clone();
        self.alloc(ty)
    }

    fn push_stmt(&mut self, stmt: Stmt) {
        self.frames
            .last_mut()
            .expect("active quote frame")
            .push(stmt);
    }
}

impl QuoteRepr for Quote {
    fn handle_id<T: TensorDesc>(handle: &Handle<Self, T>) -> ValId {
        handle.0.id
    }

    fn id_handle<T: TensorDesc>(id: ValId) -> Handle<Self, T> {
        Handle(QuoteVal::new(id))
    }
}

impl<T: CountCarrier> CountRange<T> for Quote {
    fn count_range<Axis>(
        handle: &Handle<Self, T>,
        projection: CountProjection,
        upper: usize,
    ) -> Range<Axis> {
        Range::from_quote_count(handle, projection, upper)
    }
}

impl Sequencer for Quote {
    type Repr<T: TensorDesc> = QuoteVal<T>;

    fn empty<T: EmptyTensor>(&mut self) -> Handle<Self, T> {
        let out = self.alloc(T::describe());
        self.push_stmt(Stmt::Empty { out });
        Handle(QuoteVal::new(out))
    }

    fn op<O, A>(&mut self, op: O, args: A) -> <O::Output as OpOut<Self>>::Handles
    where
        A: OpArgs<Self>,
        O: crate::Op<A::Raw> + DescribeOp<A::Raw>,
        O::Output: OpOut<Self>,
    {
        let id = OpId(self.next_op);
        self.next_op += 1;
        let mut operands = Vec::new();
        let mut owned = Vec::new();
        args.push_args(&mut operands, &mut owned);
        let desc = op.describe();
        let mut out_types = Vec::new();
        O::Output::describe_outs(&mut out_types);
        let outs: Vec<ValId> = out_types.into_iter().map(|ty| self.alloc(ty)).collect();
        let aliases: Vec<[usize; 2]> = owned
            .into_iter()
            .zip(0..outs.len())
            .map(|(arg_idx, out_idx)| [arg_idx, out_idx])
            .collect();
        self.push_stmt(Stmt::Op {
            id,
            op: desc.op.to_owned(),
            params: desc.params,
            method: desc.method,
            args: operands,
            outs: outs.clone(),
            aliases,
        });
        O::Output::wrap_quote(&outs)
    }

    fn fold<Axis, V>(
        &mut self,
        range: Range<Axis>,
        init: V,
        mut body: impl FnMut(&mut Self, Index<Axis>, V) -> V,
    ) -> V
    where
        Axis: LoopAxis,
        V: Value<Self>,
    {
        let mut init_vals = Vec::new();
        init.vals(&mut init_vals);
        let param_vals: Vec<ValId> = init_vals.iter().map(|&v| self.clone_val(v)).collect();

        self.frames.push(Vec::new());
        let carried = body(
            self,
            Index::loop_var(0, Axis::VAR),
            V::rebind(&param_vals, &mut 0),
        );
        let body_stmts = self.frames.pop().expect("fold quote frame");

        let mut res_vals = Vec::new();
        carried.vals(&mut res_vals);
        let out_vals: Vec<ValId> = res_vals.iter().map(|&v| self.clone_val(v)).collect();

        let carries = init_vals
            .into_iter()
            .zip(param_vals)
            .zip(res_vals)
            .zip(out_vals.iter().copied())
            .map(|(((init, param), result), out)| CarryEdge {
                init,
                param,
                result,
                out,
            })
            .collect();

        self.push_stmt(Stmt::Fold {
            axis: Axis::NAME.to_owned(),
            tile: Axis::TILE,
            start: range.start.expr(Axis::NAME),
            end: range.end.expr(Axis::NAME),
            var: Axis::VAR.to_owned(),
            carries,
            body: body_stmts,
        });
        V::rebind(&out_vals, &mut 0)
    }

    fn branch<Axis, V>(
        &mut self,
        _: Range<Axis>,
        threshold: usize,
        input: V,
        then_arm: impl FnOnce(&mut Self, V) -> V,
        else_arm: impl FnOnce(&mut Self, V) -> V,
    ) -> V
    where
        Axis: LoopAxis<Base = Axis>,
        V: Value<Self>,
    {
        let mut inputs = Vec::new();
        input.vals(&mut inputs);

        self.frames.push(Vec::new());
        let then_out = then_arm(self, V::rebind(&inputs, &mut 0));
        let then_body = self.frames.pop().expect("then quote frame");

        self.frames.push(Vec::new());
        let else_out = else_arm(self, V::rebind(&inputs, &mut 0));
        let else_body = self.frames.pop().expect("else quote frame");

        let mut then_vals = Vec::new();
        then_out.vals(&mut then_vals);
        let mut else_vals = Vec::new();
        else_out.vals(&mut else_vals);
        let out_vals: Vec<ValId> = then_vals.iter().map(|&v| self.clone_val(v)).collect();

        let merges = then_vals
            .into_iter()
            .zip(else_vals)
            .zip(out_vals.iter().copied())
            .map(|((then_val, else_val), out)| MergeEdge {
                then_val,
                else_val,
                out,
            })
            .collect();

        self.push_stmt(Stmt::Branch {
            axis: Axis::NAME.to_owned(),
            threshold,
            inputs,
            merges,
            then_body,
            else_body,
        });
        V::rebind(&out_vals, &mut 0)
    }
}

#[cfg(test)]
mod tests {
    use furiosa_opt_std::prelude::*;

    use super::*;
    use crate::ops::method::Tdma;
    use crate::ops::transfer::Transfer;
    use crate::schedule::sequencer::Row;

    axes![TestRows = 16];

    /// `Quote` emits `Stmt::Empty` without consuming an `OpId`, and assigns monotonic `OpId`s.
    #[test]
    fn quotes_empty_fold_branch_with_monotonic_op_ids() {
        type Buf = HbmTensor<bf16, m![1], m![TestRows]>;
        let mut quote = Quote::new("test::unit", 1);
        let src = quote.input::<Buf>();
        let empty = quote.empty::<Buf>();
        let range = Range::<Row>::symbolic();
        let out = quote.branch(
            range,
            8,
            empty,
            |s, acc| {
                s.fold(range, acc, |inner, _idx, _a| {
                    inner.op(Transfer::<Buf, Tdma>::new(), &src)
                })
            },
            |s, _acc| s.op(Transfer::<Buf, Tdma>::new(), &src),
        );
        let ir = quote.finish(out);
        assert_eq!(ir.schema_version, 1);
        assert_eq!(ir.inputs, vec![ValId(0)]);
        assert_eq!(ir.outputs.len(), 1);
        let json = serde_json::to_string(&ir).expect("serialize v1 ScheduleIr");
        let parsed: ScheduleIr = serde_json::from_str(&json).expect("round-trip v1 ScheduleIr");
        assert_eq!(parsed, ir);

        let [
            Stmt::Empty { out: empty_val },
            Stmt::Branch {
                then_body,
                else_body,
                merges,
                ..
            },
        ] = ir.body.as_slice()
        else {
            panic!("expected Empty then Branch statements");
        };
        assert_eq!(*empty_val, ValId(1));
        assert_eq!(merges.len(), 1);
        let [Stmt::Fold { body, carries, .. }] = then_body.as_slice() else {
            panic!("expected Fold inside then_body");
        };
        assert_eq!(carries.len(), 1);
        let [
            Stmt::Op {
                id: then_id,
                aliases: then_aliases,
                ..
            },
        ] = body.as_slice()
        else {
            panic!("expected Op inside Fold");
        };
        let [
            Stmt::Op {
                id: else_id,
                aliases: else_aliases,
                ..
            },
        ] = else_body.as_slice()
        else {
            panic!("expected Op inside else_body");
        };
        assert_eq!(*then_id, OpId(0));
        assert_eq!(*else_id, OpId(1));
        assert!(then_aliases.is_empty());
        assert!(else_aliases.is_empty());
    }
}
