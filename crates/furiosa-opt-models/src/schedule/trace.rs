//! Symbolic trace interpreter reifying tagless-final schedules into deterministic AST JSON.

use super::algebra::{Mapping, Method, Transfer, is_legal_convert};
use super::tagless::{Index, LeafOp, Schedule};
use serde::{Deserialize, Serialize};
use std::marker::PhantomData;
use std::mem::{replace, take};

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
