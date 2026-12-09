//! Tagless-final schedule algebra with zero-overhead device evaluation and deterministic AST
//! reification.

use super::algebra::{Mapping, Method, Quantization, Transfer, is_legal_convert};
use furiosa_opt_std::prelude::Device;
use serde::{Deserialize, Serialize};
use std::marker::PhantomData;
use std::mem::{replace, take};

/// Loop induction index supplied to each iteration of [`Schedule::each`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Index(pub usize);

/// Leaf operation that runs on a device under a fixed [`Mapping`] and [`Method`].
pub trait LeafOp<In> {
    /// Output produced from `In`.
    type Out;

    /// Stable operation identifier recorded by [`Trace`].
    const NAME: &'static str;

    /// Hardware placement of this operation's output.
    const MAPPING: Mapping;

    /// Execution engine and precision.
    const METHOD: Method;

    /// Boundary transfer path when this leaf represents a mapping conversion.
    const TRANSFER: Option<Transfer> = None;

    /// Evaluates this leaf on `device`.
    fn eval(&self, device: &mut Device, input: In) -> Self::Out;
}

/// Typed boundary conversion into mapping `TO` over `TRANSFER`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Convert<T, const TO: Mapping, const TRANSFER: Transfer>(PhantomData<T>);

impl<T, const TO: Mapping, const TRANSFER: Transfer> Convert<T, TO, TRANSFER> {
    /// Constructs a zero-sized boundary conversion marker.
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Returns whether converting from `from` into `TO` over `TRANSFER` is legal.
    pub const fn is_legal(from: Mapping) -> bool {
        is_legal_convert(from, TO, TRANSFER)
    }
}

impl<T, const TO: Mapping, const TRANSFER: Transfer> Default for Convert<T, TO, TRANSFER> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const TO: Mapping, const TRANSFER: Transfer> LeafOp<T> for Convert<T, TO, TRANSFER> {
    type Out = T;
    const NAME: &'static str = "convert";
    const MAPPING: Mapping = TO;
    const METHOD: Method = Method {
        engine: TRANSFER.engine(),
        quantization: Quantization::Bf16,
    };
    const TRANSFER: Option<Transfer> = Some(TRANSFER);

    #[inline(always)]
    fn eval(&self, _: &mut Device, input: T) -> T {
        input
    }
}

/// Typed leaf operation carrying its stable name, [`Mapping`], and [`Method`] in const generics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Leaf<T, const NAME: &'static str, const MAPPING: Mapping, const METHOD: Method>(
    PhantomData<T>,
);

impl<T, const NAME: &'static str, const MAPPING: Mapping, const METHOD: Method>
    Leaf<T, NAME, MAPPING, METHOD>
{
    /// Constructs a zero-sized scheduled leaf marker.
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<T, const NAME: &'static str, const MAPPING: Mapping, const METHOD: Method> Default
    for Leaf<T, NAME, MAPPING, METHOD>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const NAME: &'static str, const MAPPING: Mapping, const METHOD: Method> LeafOp<T>
    for Leaf<T, NAME, MAPPING, METHOD>
{
    type Out = T;
    const NAME: &'static str = NAME;
    const MAPPING: Mapping = MAPPING;
    const METHOD: Method = METHOD;

    #[inline(always)]
    fn eval(&self, _: &mut Device, input: T) -> T {
        input
    }
}

impl<T, const NAME: &'static str, const MAPPING: Mapping, const METHOD: Method> LeafOp<(T, T)>
    for Leaf<T, NAME, MAPPING, METHOD>
{
    type Out = T;
    const NAME: &'static str = NAME;
    const MAPPING: Mapping = MAPPING;
    const METHOD: Method = METHOD;

    #[inline(always)]
    fn eval(&self, _: &mut Device, (first, _): (T, T)) -> T {
        first
    }
}

impl<T, const NAME: &'static str, const MAPPING: Mapping, const METHOD: Method> LeafOp<((T, T), T)>
    for Leaf<T, NAME, MAPPING, METHOD>
{
    type Out = T;
    const NAME: &'static str = NAME;
    const MAPPING: Mapping = MAPPING;
    const METHOD: Method = METHOD;

    #[inline(always)]
    fn eval(&self, _: &mut Device, ((first, _), _): ((T, T), T)) -> T {
        first
    }
}

/// Tagless-final schedule interpreter supporting leaf execution and structured loops.
pub trait Schedule {
    /// Representation of a scheduled value of type `T`.
    type Val<T>;

    /// Executes a leaf operation or boundary [`Convert`] on `input`.
    fn run<Op, In>(&mut self, op: &Op, input: Self::Val<In>) -> Self::Val<Op::Out>
    where
        Op: LeafOp<In>;

    /// Combines two scheduled values into a multi-operand input for [`Schedule::run`].
    fn pair<A, B>(first: Self::Val<A>, second: Self::Val<B>) -> Self::Val<(A, B)>;

    /// Repeats `body` `count` times along `axis`, threading the loop-carried value from `init`.
    fn each<T>(
        &mut self,
        axis: &'static str,
        count: usize,
        init: Self::Val<T>,
        body: impl FnMut(&mut Self, Index, Self::Val<T>) -> Self::Val<T>,
    ) -> Self::Val<T>;
}

/// Zero-overhead runtime interpreter executing a tagless schedule directly on a [`Device`].
pub struct Eval<'a>(&'a mut Device);

impl<'a> Eval<'a> {
    /// Wraps `device` for direct schedule evaluation.
    #[inline(always)]
    pub fn new(device: &'a mut Device) -> Self {
        Self(device)
    }
}

impl Schedule for Eval<'_> {
    type Val<T> = T;

    #[inline(always)]
    fn run<Op: LeafOp<In>, In>(&mut self, op: &Op, input: In) -> Op::Out {
        op.eval(self.0, input)
    }

    #[inline(always)]
    fn pair<A, B>(first: A, second: B) -> (A, B) {
        (first, second)
    }

    #[inline(always)]
    fn each<T>(
        &mut self,
        _axis: &'static str,
        count: usize,
        mut carry: T,
        mut body: impl FnMut(&mut Self, Index, T) -> T,
    ) -> T {
        for index in 0..count {
            carry = body(self, Index(index), carry);
        }
        carry
    }
}

/// Symbolic SSA value carried through [`Trace`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TracedVal<T> {
    binds: Vec<String>,
    mapping: Mapping,
    marker: PhantomData<T>,
}

impl<T> TracedVal<T> {
    fn new(bind: String, mapping: Mapping) -> Self {
        Self {
            binds: vec![bind],
            mapping,
            marker: PhantomData,
        }
    }

    /// SSA binding name assigned to this value.
    pub fn bind(&self) -> &str {
        &self.binds[0]
    }

    /// Current hardware mapping of this value.
    pub const fn mapping(&self) -> Mapping {
        self.mapping
    }
}

/// Named input parameter of a traced schedule block.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceParam {
    pub name: String,
    pub mapping: Mapping,
}

/// Initial AST statement recorded by [`Trace`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum TraceStmt {
    Run {
        bind: String,
        op: String,
        args: Vec<String>,
        mapping: Mapping,
        method: Method,
    },
    Convert {
        bind: String,
        arg: String,
        from: Mapping,
        to_mapping: Mapping,
        transfer: Transfer,
    },
    Each {
        bind: String,
        axis: String,
        count: usize,
        init: String,
        index_var: String,
        carry_var: String,
        body: TraceBlock,
    },
}

/// Initial AST block reified from a tagless-final Rust schedule function.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceBlock {
    pub fn_name: String,
    pub params: Vec<TraceParam>,
    pub stmts: Vec<TraceStmt>,
    pub result: Option<String>,
}

/// Symbolic interpreter that reifies any tagless-final schedule into a [`TraceBlock`] AST.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trace {
    block: TraceBlock,
    next_id: usize,
}

impl Trace {
    /// Starts tracing a schedule function named `fn_name`.
    pub fn new(fn_name: impl Into<String>) -> Self {
        Self {
            block: TraceBlock {
                fn_name: fn_name.into(),
                params: Vec::new(),
                stmts: Vec::new(),
                result: None,
            },
            next_id: 0,
        }
    }

    /// Registers a named function parameter with its initial `mapping`.
    pub fn param<T>(&mut self, name: impl Into<String>, mapping: Mapping) -> TracedVal<T> {
        assert!(mapping.is_legal(), "illegal parameter mapping: {mapping:?}");
        let name = name.into();
        self.block.params.push(TraceParam {
            name: name.clone(),
            mapping,
        });
        TracedVal::new(name, mapping)
    }

    /// Records `result` as the block's output value and returns the reified [`TraceBlock`].
    pub fn finish<T>(&mut self, result: TracedVal<T>) -> &TraceBlock {
        assert_eq!(result.binds.len(), 1, "block result must be a single value");
        self.block.result = result.binds.into_iter().next();
        &self.block
    }

    /// Returns the accumulated [`TraceBlock`].
    pub fn block(&self) -> &TraceBlock {
        &self.block
    }

    /// Serializes the traced [`TraceBlock`] as deterministic JSON.
    pub fn to_json(&self) -> String {
        match serde_json::to_string_pretty(&self.block) {
            Ok(json) => json,
            Err(_) => unreachable!("TraceBlock always serializes to JSON"),
        }
    }

    fn fresh_bind(&mut self) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("v{id}")
    }

    fn fresh_index(&mut self) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("i{id}")
    }
}

impl Schedule for Trace {
    type Val<T> = TracedVal<T>;

    fn run<Op: LeafOp<In>, In>(&mut self, _op: &Op, input: TracedVal<In>) -> TracedVal<Op::Out> {
        let (bind, from, to) = (self.fresh_bind(), input.mapping, Op::MAPPING);
        let stmt = if let Some(transfer) = Op::TRANSFER {
            assert_eq!(input.binds.len(), 1, "convert expects one input value");
            assert!(
                is_legal_convert(from, to, transfer),
                "illegal convert {from:?} -> {to:?} via {transfer:?}"
            );
            let Some(arg) = input.binds.into_iter().next() else {
                unreachable!("asserted single convert input");
            };
            TraceStmt::Convert {
                bind: bind.clone(),
                arg,
                from,
                to_mapping: to,
                transfer,
            }
        } else {
            assert!(to.is_legal(), "illegal mapping in `{}`: {to:?}", Op::NAME);
            TraceStmt::Run {
                bind: bind.clone(),
                op: Op::NAME.to_owned(),
                args: input.binds,
                mapping: to,
                method: Op::METHOD,
            }
        };
        self.block.stmts.push(stmt);
        TracedVal::new(bind, to)
    }

    fn pair<A, B>(first: TracedVal<A>, second: TracedVal<B>) -> TracedVal<(A, B)> {
        let mut binds = first.binds;
        binds.extend(second.binds);
        TracedVal {
            binds,
            mapping: first.mapping,
            marker: PhantomData,
        }
    }

    fn each<T>(
        &mut self,
        axis: &'static str,
        count: usize,
        init: TracedVal<T>,
        mut body: impl FnMut(&mut Self, Index, TracedVal<T>) -> TracedVal<T>,
    ) -> TracedVal<T> {
        assert_eq!(init.binds.len(), 1, "each init must be a single value");
        let Some(init_arg) = init.binds.into_iter().next() else {
            unreachable!("asserted single each init");
        };
        let parent = take(&mut self.block.stmts);
        let index_var = self.fresh_index();
        let carry_var = self.fresh_bind();
        let yielded = body(
            self,
            Index(0),
            TracedVal::new(carry_var.clone(), init.mapping),
        );
        let body_stmts = replace(&mut self.block.stmts, parent);
        let bind = self.fresh_bind();
        let mapping = if count == 0 {
            init.mapping
        } else {
            yielded.mapping
        };
        assert_eq!(
            yielded.binds.len(),
            1,
            "each body result must be a single value"
        );
        let body_result = yielded.binds.into_iter().next();
        self.block.stmts.push(TraceStmt::Each {
            bind: bind.clone(),
            axis: axis.to_owned(),
            count,
            init: init_arg,
            index_var,
            carry_var,
            body: TraceBlock {
                fn_name: axis.to_owned(),
                params: Vec::new(),
                stmts: body_stmts,
                result: body_result,
            },
        });
        TracedVal::new(bind, mapping)
    }
}

#[cfg(test)]
mod tests {
    use super::super::algebra::{Engine, MemoryLevel, Quantization, SequenceMapping};
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;

    const M_HBM: Mapping = Mapping {
        memory: MemoryLevel::Hbm,
        chip: 1,
        cluster: 1,
        pe: 4,
        slice_factor: 32,
        sequence: SequenceMapping {
            tile_rows: 32,
            depth: 1,
        },
        sram_pages: 0,
    };

    const M_TRF: Mapping = Mapping {
        memory: MemoryLevel::Trf,
        chip: 1,
        cluster: 2,
        pe: 4,
        slice_factor: 64,
        sequence: SequenceMapping {
            tile_rows: 64,
            depth: 2,
        },
        sram_pages: 8,
    };

    const M_DM: Mapping = Mapping {
        memory: MemoryLevel::Dm,
        chip: 1,
        cluster: 2,
        pe: 4,
        slice_factor: 64,
        sequence: SequenceMapping {
            tile_rows: 64,
            depth: 2,
        },
        sram_pages: 12,
    };

    const MAIN_BF16: Method = Method {
        engine: Engine::Main,
        quantization: Quantization::Bf16,
    };

    const SUB_FP8: Method = Method {
        engine: Engine::Sub,
        quantization: Quantization::Fp8,
    };

    struct Scale(i32);

    impl LeafOp<i32> for Scale {
        type Out = i32;

        const NAME: &'static str = "qkv_proj";
        const MAPPING: Mapping = M_TRF;
        const METHOD: Method = MAIN_BF16;

        fn eval(&self, _: &mut Device, input: i32) -> i32 {
            input * self.0
        }
    }

    struct AddBias(i32);

    impl LeafOp<i32> for AddBias {
        type Out = i32;

        const NAME: &'static str = "mlp_step";
        const MAPPING: Mapping = M_DM;
        const METHOD: Method = SUB_FP8;

        fn eval(&self, _: &mut Device, input: i32) -> i32 {
            input + self.0
        }
    }

    fn sample_layer<S: Schedule>(
        schedule: &mut S,
        x: S::Val<i32>,
        proj: &Scale,
        step: &AddBias,
    ) -> S::Val<i32> {
        let h = schedule.run(proj, x);
        let h = schedule.run(&Convert::<i32, M_DM, { Transfer::Switch }>::new(), h);
        schedule.each("layers", 3, h, |s, _index, carry| s.run(step, carry))
    }

    /// One tagless schedule runs identically under `Eval` for value output and `Trace` for AST JSON.
    #[test]
    fn sample_layer_runs_under_eval_and_reifies_under_trace() {
        let proj = Scale(4);
        let step = AddBias(5);

        let evaluated = {
            let _lease = DEVICE.blocking_lock();
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let mut eval = Eval::new(&mut device);
            sample_layer(&mut eval, 3, &proj, &step)
        };
        assert_eq!(evaluated, 3 * 4 + 3 * 5);

        let mut trace = Trace::new("sample_layer");
        let x = trace.param::<i32>("x", M_HBM);
        let out = sample_layer(&mut trace, x, &proj, &step);
        trace.finish(out);

        let json = trace.to_json();
        let block: TraceBlock = serde_json::from_str(&json).expect("valid TraceBlock JSON");

        let expected = TraceBlock {
            fn_name: "sample_layer".into(),
            params: vec![TraceParam {
                name: "x".into(),
                mapping: M_HBM,
            }],
            stmts: vec![
                TraceStmt::Run {
                    bind: "v0".into(),
                    op: "qkv_proj".into(),
                    args: vec!["x".into()],
                    mapping: M_TRF,
                    method: MAIN_BF16,
                },
                TraceStmt::Convert {
                    bind: "v1".into(),
                    arg: "v0".into(),
                    from: M_TRF,
                    to_mapping: M_DM,
                    transfer: Transfer::Switch,
                },
                TraceStmt::Each {
                    bind: "v5".into(),
                    axis: "layers".into(),
                    count: 3,
                    init: "v1".into(),
                    index_var: "i2".into(),
                    carry_var: "v3".into(),
                    body: TraceBlock {
                        fn_name: "layers".into(),
                        params: Vec::new(),
                        stmts: vec![TraceStmt::Run {
                            bind: "v4".into(),
                            op: "mlp_step".into(),
                            args: vec!["v3".into()],
                            mapping: M_DM,
                            method: SUB_FP8,
                        }],
                        result: Some("v4".into()),
                    },
                },
            ],
            result: Some("v5".into()),
        };

        assert_eq!(block, expected);
        assert_eq!(trace.block(), &expected);
    }

    /// `Trace` rejects an illegal `Transfer::Noop` boundary when mappings differ.
    #[test]
    #[should_panic(expected = "illegal convert")]
    fn trace_rejects_noop_convert_across_different_mappings() {
        let mut trace = Trace::new("bad_convert");
        let x = trace.param::<i32>("x", M_TRF);
        let _ = trace.run(&Convert::<i32, M_DM, { Transfer::Noop }>::new(), x);
    }

    /// `Eval::each` supplies consecutive `Index(0..count)` values and `Convert::is_legal` is const.
    #[test]
    fn eval_each_passes_induction_indices_and_convert_checks_at_const_time() {
        const {
            assert!(Convert::<i32, M_DM, { Transfer::Switch }>::is_legal(M_TRF));
            assert!(Convert::<i32, M_DM, { Transfer::Noop }>::is_legal(M_DM));
            assert!(!Convert::<i32, M_DM, { Transfer::Noop }>::is_legal(M_TRF));
        }

        let mut seen = Vec::new();
        let total = {
            let _lease = DEVICE.blocking_lock();
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let mut eval = Eval::new(&mut device);
            eval.each("steps", 4, 0usize, |_, index, acc| {
                seen.push(index);
                acc + index.0
            })
        };
        assert_eq!(seen, vec![Index(0), Index(1), Index(2), Index(3)]);
        assert_eq!(total, 6);
    }
}
