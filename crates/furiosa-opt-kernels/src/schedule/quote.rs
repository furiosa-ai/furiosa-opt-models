//! Host [`Quote`] interpreter emitting canonical v1 `ScheduleIr` JSON over [`crate::Module`].

use core::marker::PhantomData;
use std::collections::BTreeMap;

use furiosa_opt_std::prelude::{HbmTensor, MaterializableScalar};
use serde::{Deserialize, Serialize};

use super::position::{
    Axis, Condition, CountCarrier, CountProjection, CountRange, IdxExpr, Index, Layer, Range,
};
use super::sequencer::{Args, Carry, Handle, OpId, Output, QuoteRepr, Sequencer, ValId};
use crate::Module;
use crate::ops::describe::{Describe, MethodSpec, Param};
use crate::tensor::describe::{Alloc, ScalarTag, TensorDesc, ValueType};
use crate::tensor::map::ToMapping;
use crate::tensor::memory::{Symbolic, SymbolicStacked, SymbolicTensor};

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
pub enum Operand {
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

/// Index predicate serialized on [`Stmt::BranchIdx`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum IdxCond {
    HasNext {
        axis: String,
        index: IdxExpr,
        end: IdxExpr,
    },
    Eq {
        axis: String,
        index: IdxExpr,
        value: usize,
    },
    Even {
        axis: String,
        index: IdxExpr,
    },
}

/// Canonical v1 `ScheduleIr` statement (`Empty`, `Op`, `Fold`, `Branch`, or `BranchIdx`).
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
        method: MethodSpec,
        args: Vec<Operand>,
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
    BranchIdx {
        cond: IdxCond,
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
    params: BTreeMap<usize, ValId>,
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
            params: BTreeMap::new(),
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

    pub fn finish<V: Carry<Self>>(mut self, output: V) -> ScheduleIr {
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

    fn intern_param(&mut self, addr: usize, describe: fn() -> ValueType) -> ValId {
        if let Some(&id) = self.params.get(&addr) {
            return id;
        }
        let id = self.alloc(describe());
        self.inputs.push(id);
        self.params.insert(addr, id);
        id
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

    fn set_id<T: TensorDesc>(handle: &mut Handle<Self, T>, id: ValId) {
        handle.0.id = id;
    }

    fn id_handle<T: TensorDesc>(id: ValId) -> Handle<Self, T> {
        Handle(QuoteVal::new(id))
    }
}

impl<T: CountCarrier> CountRange<T> for Quote {
    fn count_range<A>(
        handle: &Handle<Self, T>,
        projection: CountProjection,
        upper: usize,
    ) -> Range<A> {
        Range::from_quote_count(handle, projection, upper)
    }
}

impl Sequencer for Quote {
    type Mem = Symbolic;
    type Value<T: TensorDesc> = QuoteVal<T>;

    fn empty<T: Alloc>(&mut self) -> Handle<Self, T> {
        let out = self.alloc(T::describe());
        self.push_stmt(Stmt::Empty { out });
        Handle(QuoteVal::new(out))
    }

    fn param<'a, D, C, E>(
        &mut self,
        tensor: &'a SymbolicTensor<D, C, E>,
    ) -> Handle<Self, &'a HbmTensor<D, C, E>>
    where
        D: ScalarTag + MaterializableScalar,
        C: ToMapping + 'static,
        E: ToMapping + 'static,
    {
        let addr = core::ptr::from_ref(tensor) as usize;
        let id = self.intern_param(addr, HbmTensor::<D, C, E>::describe);
        Handle(QuoteVal::new(id))
    }

    fn layer_param<const N: usize, D, C, E>(
        &mut self,
        stacked: &SymbolicStacked<D, C, E, N>,
        _layer: Index<Layer>,
    ) -> Handle<Self, HbmTensor<D, C, E>>
    where
        D: ScalarTag + MaterializableScalar,
        C: ToMapping + 'static,
        E: ToMapping + 'static,
    {
        let addr = core::ptr::from_ref(stacked) as usize;
        let id = self.intern_param(addr, HbmTensor::<D, C, E>::describe);
        Handle(QuoteVal::new(id))
    }

    fn step<M, A>(&mut self, module: &M, mut args: A) -> <M::Output as Output<Self>>::Handles
    where
        A: Args<Self>,
        M: Module<A::Raw> + Describe<A::Raw>,
        M::Output: Output<Self>,
    {
        let id = OpId(self.next_op);
        self.next_op += 1;
        let mut operands = Vec::new();
        let mut owned = Vec::new();
        let mut mutated = Vec::new();
        args.push_args(&mut operands, &mut owned, &mut mutated);
        let desc = module.describe();
        let mut out_types = Vec::new();
        M::Output::describe_outs(&mut out_types);
        let ret_count = out_types.len();
        let mut outs: Vec<ValId> = out_types.into_iter().map(|ty| self.alloc(ty)).collect();
        let mut aliases: Vec<[usize; 2]> = owned
            .into_iter()
            .zip(0..ret_count)
            .map(|(arg_idx, out_idx)| [arg_idx, out_idx])
            .collect();
        let mut mut_outs = Vec::with_capacity(mutated.len());
        for (arg_idx, old_id) in mutated {
            let new_id = self.clone_val(old_id);
            let out_idx = outs.len();
            outs.push(new_id);
            mut_outs.push(new_id);
            aliases.push([arg_idx, out_idx]);
        }
        args.rebind_mut(&mut_outs, &mut 0);
        self.push_stmt(Stmt::Op {
            id,
            op: desc.op.to_owned(),
            params: desc.params,
            method: desc.method,
            args: operands,
            outs: outs.clone(),
            aliases,
        });
        M::Output::wrap_quote(&outs[..ret_count])
    }

    fn fold<A, V>(
        &mut self,
        range: Range<A>,
        init: V,
        mut body: impl FnMut(&mut Self, Index<A>, V) -> V,
    ) -> V
    where
        A: Axis,
        V: Carry<Self>,
    {
        let mut init_vals = Vec::new();
        init.vals(&mut init_vals);
        let param_vals: Vec<ValId> = init_vals.iter().map(|&v| self.clone_val(v)).collect();

        self.frames.push(Vec::new());
        let carried = body(
            self,
            Index::loop_var(0, A::VAR),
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
            axis: A::NAME.to_owned(),
            tile: A::TILE,
            start: range.start.expr(A::NAME),
            end: range.end.expr(A::NAME),
            var: A::VAR.to_owned(),
            carries,
            body: body_stmts,
        });
        V::rebind(&out_vals, &mut 0)
    }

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
        O: Carry<Self>,
    {
        let mut inputs = Vec::new();
        input.vals(&mut inputs);

        self.frames.push(Vec::new());
        let then_out = then_arm(self, I::rebind(&inputs, &mut 0));
        let then_body = self.frames.pop().expect("then quote frame");

        self.frames.push(Vec::new());
        let else_out = else_arm(self, I::rebind(&inputs, &mut 0));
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

        let stmt = match cond {
            Condition::AtMost { threshold, .. } => Stmt::Branch {
                axis: A::NAME.to_owned(),
                threshold,
                inputs,
                merges,
                then_body,
                else_body,
            },
            Condition::HasNext { index, range } => Stmt::BranchIdx {
                cond: IdxCond::HasNext {
                    axis: A::NAME.to_owned(),
                    index: index.expr(A::NAME),
                    end: range.end.expr(A::NAME),
                },
                inputs,
                merges,
                then_body,
                else_body,
            },
            Condition::Eq { index, value } => Stmt::BranchIdx {
                cond: IdxCond::Eq {
                    axis: A::NAME.to_owned(),
                    index: index.expr(A::NAME),
                    value,
                },
                inputs,
                merges,
                then_body,
                else_body,
            },
            Condition::Even { index } => Stmt::BranchIdx {
                cond: IdxCond::Even {
                    axis: A::NAME.to_owned(),
                    index: index.expr(A::NAME),
                },
                inputs,
                merges,
                then_body,
                else_body,
            },
        };
        self.push_stmt(stmt);
        O::rebind(&out_vals, &mut 0)
    }
}

#[cfg(test)]
mod tests {
    use furiosa_opt_std::prelude::*;

    use super::Index;
    use super::*;
    use crate::ops::describe::{ComputeUnit, OpDesc};
    use crate::schedule::position::Row;
    use crate::tensor::memory::Memory;

    axes![TestRows = 16];
    type Buf = HbmTensor<bf16, m![1], m![TestRows]>;

    struct CopyOp;

    impl Module<&Buf> for CopyOp {
        type Output = Buf;

        fn forward(&self, _: &mut Device, _: &Buf) -> Buf {
            Buf::new()
        }
    }

    impl Describe<&Buf> for CopyOp {
        fn describe(&self) -> OpDesc {
            OpDesc {
                op: "Transfer",
                params: vec![Param::Tensor {
                    tensor: Buf::describe(),
                }],
                method: MethodSpec::Tdma,
            }
        }
    }

    struct AccumOp;

    impl Module<(&mut Buf, &Buf, usize)> for AccumOp {
        type Output = ();

        fn forward(&self, _: &mut Device, _: (&mut Buf, &Buf, usize)) {}
    }

    impl Describe<(&mut Buf, &Buf, usize)> for AccumOp {
        fn describe(&self) -> OpDesc {
            OpDesc {
                op: "Add",
                params: vec![],
                method: MethodSpec::Direct {
                    tu: ComputeUnit::Main,
                },
            }
        }
    }

    struct PairModel<X: Memory> {
        embed: X::Tensor<bf16, m![1], m![TestRows]>,
        head: X::Tensor<bf16, m![1], m![TestRows]>,
        layers: X::Layered<4, bf16, m![1], m![TestRows]>,
    }

    fn run_pair<S: Sequencer>(
        model: &PairModel<S::Mem>,
        s: &mut S,
        layers: Range<Layer>,
    ) -> (Handle<S, Buf>, Handle<S, Buf>) {
        let acc = s.empty::<Buf>();
        let w_embed = s.param(&model.embed);
        let _w_embed_dup = s.param(&model.embed);
        let w_head = s.param(&model.head);
        let _first = s.layer_param(&model.layers, layers.start);
        let copied = s.step(&CopyOp, w_embed);
        let mut acc = s.fold(layers, acc, |s, layer, mut running| {
            let w_layer = s.layer_param(&model.layers, layer);
            s.step(&AccumOp, (&mut running, &w_layer, layer));
            running
        });
        s.step(&AccumOp, (&mut acc, &copied, 0usize));
        let final_out = s.step(&CopyOp, w_head);
        (acc, final_out)
    }

    /// One `Sequencer` schedule runs on `Eval` and `Quote` with param dedup and `&mut` aliasing.
    #[test]
    fn quotes_params_mut_aliases_and_fold_carries() {
        use crate::schedule::eval::Eval;
        use crate::tensor::memory::Hbm;

        let _check_eval = |model: &PairModel<Hbm>, device: &mut Device, layers: Range<Layer>| {
            let mut eval = Eval::new(device);
            let (a, b) = run_pair(model, &mut eval, layers);
            (Eval::unwrap(a), Eval::unwrap(b))
        };

        let model = PairModel::<Symbolic> {
            embed: SymbolicTensor::default(),
            head: SymbolicTensor::default(),
            layers: SymbolicStacked::default(),
        };
        let mut quote = Quote::new("test::pair", 1);
        let out = run_pair(&model, &mut quote, Range::<Layer>::new(4));
        let ir = quote.finish(out);

        assert_eq!(ir.schema_version, 1);
        assert_eq!(ir.inputs.len(), 3);
        assert_eq!(ir.outputs.len(), 2);

        let json = serde_json::to_string(&ir).expect("serialize ScheduleIr");
        let parsed: ScheduleIr = serde_json::from_str(&json).expect("deserialize ScheduleIr");
        assert_eq!(parsed, ir);

        let [
            Stmt::Empty { out: empty_val },
            Stmt::Op {
                id: copy_id,
                aliases: copy_aliases,
                ..
            },
            Stmt::Fold { carries, body, .. },
            Stmt::Op {
                id: accum_id,
                args: accum_args,
                outs: accum_outs,
                aliases: accum_aliases,
                ..
            },
            Stmt::Op { id: head_id, .. },
        ] = ir.body.as_slice()
        else {
            panic!("unexpected statement layout: {:?}", ir.body);
        };
        assert_eq!(*empty_val, ValId(0));
        assert_eq!(*copy_id, OpId(0));
        assert!(copy_aliases.is_empty());
        assert_eq!(carries.len(), 1);
        assert_eq!(carries[0].init, *empty_val);
        assert_ne!(carries[0].param, carries[0].result);
        let [
            Stmt::Op {
                id: loop_op_id,
                outs: loop_outs,
                aliases: loop_aliases,
                ..
            },
        ] = body.as_slice()
        else {
            panic!("expected single Op inside fold body");
        };
        assert_eq!(*loop_op_id, OpId(1));
        assert_eq!(loop_outs, &[carries[0].result]);
        assert_eq!(loop_aliases, &[[0, 0]]);
        assert_eq!(*accum_id, OpId(2));
        assert_eq!(accum_outs.len(), 1);
        assert_eq!(accum_aliases, &[[0, 0]]);
        assert_eq!(
            accum_args[2],
            Operand::Idx {
                index: IdxExpr::Const { value: 0 }
            }
        );
        assert_eq!(*head_id, OpId(3));
    }

    /// `Condition::AtMost` emits canonical `Stmt::Branch` while index predicates emit `BranchIdx`.
    #[test]
    fn quotes_at_most_and_index_branch_conditions() {
        let mut quote = Quote::new("test::branch", 1);
        let src = quote.input::<Buf>();
        let rows = Range::<Row>::symbolic();
        let layers = Range::<Layer>::new(4);
        let idx = Index::<Layer>::loop_var(1, Layer::VAR);

        let a = quote.branch(
            Condition::AtMost {
                range: rows,
                threshold: 8,
            },
            src,
            |s, x| s.step(&CopyOp, &x),
            |s, x| s.step(&CopyOp, &x),
        );
        let b = quote.branch(
            Condition::HasNext {
                index: idx,
                range: layers,
            },
            a,
            |s, x| s.step(&CopyOp, &x),
            |_, x| x,
        );
        let c = quote.branch(
            Condition::Eq {
                index: idx,
                value: 0,
            },
            b,
            |s, x| s.step(&CopyOp, &x),
            |_, x| x,
        );
        let d = quote.branch(
            Condition::Even { index: idx },
            c,
            |s, x| s.step(&CopyOp, &x),
            |_, x| x,
        );
        let ir = quote.finish(d);
        let json = serde_json::to_value(&ir).expect("serialize branches");
        let parsed: ScheduleIr = serde_json::from_value(json.clone()).expect("round-trip branches");
        assert_eq!(parsed, ir);

        assert_eq!(json["body"][0]["kind"], "Branch");
        assert_eq!(json["body"][0]["axis"], "Row");
        assert_eq!(json["body"][0]["threshold"], 8);
        assert_eq!(json["body"][1]["kind"], "BranchIdx");
        assert_eq!(json["body"][1]["cond"]["kind"], "HasNext");
        assert_eq!(json["body"][2]["kind"], "BranchIdx");
        assert_eq!(json["body"][2]["cond"]["kind"], "Eq");
        assert_eq!(json["body"][2]["cond"]["value"], 0);
        assert_eq!(json["body"][3]["kind"], "BranchIdx");
        assert_eq!(json["body"][3]["cond"]["kind"], "Even");
    }

    /// Nested 2/3-tuple operands, DM `Reshape`, and parameterized collective methods quote cleanly.
    #[test]
    fn quotes_nested_tuple_args_dm_reshape_and_collective_methods() {
        use crate::ops::method::{AllGather, AllToAll, Pdma, ReduceScatter, Tdma, TransferMethod};
        use crate::tensor::mapping::Reshape;
        use furiosa_opt_std::prelude::DmTensor;

        fn assert_transfer<M: TransferMethod + Copy + core::fmt::Debug + PartialEq + Eq>(_: M) {}
        assert_transfer(AllGather::<Tdma>::new());
        assert_transfer(AllGather::<Pdma>::new());
        assert_transfer(AllToAll::<Tdma>::new());
        assert_transfer(AllToAll::<Pdma>::new());
        assert_transfer(ReduceScatter::<Tdma>::new());
        assert_transfer(ReduceScatter::<Pdma>::new());

        type DmSrc = DmTensor<bf16, m![1], m![1], m![1], m![TestRows]>;
        type DmDst = DmTensor<bf16, m![1], m![1], m![1], m![TestRows / 2, 2]>;

        struct NestedOp;
        impl Module<((&mut Buf, &Buf), (&Buf, &Buf, usize))> for NestedOp {
            type Output = ();
            fn forward(&self, _: &mut Device, _: ((&mut Buf, &Buf), (&Buf, &Buf, usize))) {}
        }
        impl Describe<((&mut Buf, &Buf), (&Buf, &Buf, usize))> for NestedOp {
            fn describe(&self) -> OpDesc {
                OpDesc {
                    op: "Nested",
                    params: Vec::new(),
                    method: MethodSpec::Direct {
                        tu: ComputeUnit::Main,
                    },
                }
            }
        }

        let mut quote = Quote::new("test::nested_and_reshape", 1);
        let mut a = quote.input::<Buf>();
        let b = quote.input::<Buf>();
        let dm = quote.input::<DmSrc>();

        quote.step(&NestedOp, ((&mut a, &b), (&b, &b, 3usize)));
        let reshape = Reshape::<DmDst>::new();
        let copy = reshape;
        let _ = format!("{copy:?}");
        let reshaped = quote.step(&reshape, dm);
        let ir = quote.finish((a, reshaped));

        let [
            Stmt::Op {
                op: nested_op,
                args: nested_args,
                aliases: nested_aliases,
                ..
            },
            Stmt::Op {
                op: reshape_op,
                params: reshape_params,
                method: reshape_method,
                ..
            },
        ] = ir.body.as_slice()
        else {
            panic!("unexpected statements: {:?}", ir.body);
        };
        assert_eq!(nested_op, "Nested");
        assert_eq!(nested_args.len(), 5);
        assert_eq!(nested_aliases, &[[0, 0]]);
        assert_eq!(reshape_op, "Reshape");
        assert_eq!(
            reshape_params,
            &[Param::Tensor {
                tensor: DmDst::describe(),
            }]
        );
        assert_eq!(
            *reshape_method,
            MethodSpec::Direct {
                tu: ComputeUnit::Main,
            }
        );
    }
}
