//! The low-rank adapters a layer's projections run with, each projection's as
//! `functional::linear::lora` adds them to its output.

pub use crate::functional::linear::lora::{Adapters, GateUp, RANK, Rank, Term};
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

/// What each of a layer's projections holds, its adapters in a call or its terms of one adapter: its
/// query, key, value and output projections' and its feed-forward's packed gate/up and down
/// projections'.
#[derive(Clone, Copy, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Layer<Q, K, V, O, G, D> {
    pub query: Q,
    pub key: K,
    pub value: V,
    pub output: O,
    pub gate_up: G,
    pub down: D,
}

/// The states of a layer's projections in a call: `()` for every one when the call runs no
/// adapter, else a [`Layer`] of their adapters.
pub trait States: Copy {
    type Query;
    type Key;
    type Value;
    type Output;
    type GateUp;
    type Down;

    fn query(&mut self) -> &mut Self::Query;
    fn key(&mut self) -> &mut Self::Key;
    fn value(&mut self) -> &mut Self::Value;
    fn output(&mut self) -> &mut Self::Output;
    fn gate_up(&mut self) -> &mut Self::GateUp;
    fn down(&mut self) -> &mut Self::Down;
}

/// A call without adapters: every projection's state is `()`.
impl States for () {
    type Query = ();
    type Key = ();
    type Value = ();
    type Output = ();
    type GateUp = ();
    type Down = ();

    fn query(&mut self) -> &mut () {
        self
    }

    fn key(&mut self) -> &mut () {
        self
    }

    fn value(&mut self) -> &mut () {
        self
    }

    fn output(&mut self) -> &mut () {
        self
    }

    fn gate_up(&mut self) -> &mut () {
        self
    }

    fn down(&mut self) -> &mut () {
        self
    }
}

impl<Q: Copy, K: Copy, V: Copy, O: Copy, G: Copy, D: Copy> States for Layer<Q, K, V, O, G, D> {
    type Query = Q;
    type Key = K;
    type Value = V;
    type Output = O;
    type GateUp = G;
    type Down = D;

    fn query(&mut self) -> &mut Q {
        &mut self.query
    }

    fn key(&mut self) -> &mut K {
        &mut self.key
    }

    fn value(&mut self) -> &mut V {
        &mut self.value
    }

    fn output(&mut self) -> &mut O {
        &mut self.output
    }

    fn gate_up(&mut self) -> &mut G {
        &mut self.gate_up
    }

    fn down(&mut self) -> &mut D {
        &mut self.down
    }
}
