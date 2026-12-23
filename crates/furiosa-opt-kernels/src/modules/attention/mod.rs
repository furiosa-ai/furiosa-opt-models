//! Attention: a `Qkv` child projects one call's queries, keys and values, a `Cache` child stores
//! them and returns the history, an `Attend` child attends over it and an output child projects it.

pub use appended::Appended;

pub use cache::{Cached, KeyValue};

pub use cross::{Cross, PositionedCross, PositionedKeyValue, PositionedProjection};

pub use full::{Full, Unprojected};

pub use joint::Joint;

pub use latent::{Latent, LatentProjection, Sparse};

pub use positioned::Positioned;

pub use selected::Selected;

pub use shared::Shared;

pub use stored::{Source, Stored};

use crate::load::Load;

use crate::Module;

use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::{Device, DeviceSend};

mod appended;

mod cache;

mod cross;

mod full;

mod joint;

pub mod key_value;

mod latent;

mod positioned;

pub mod relative;

mod selected;

mod shared;

mod stored;

/// Attends queries over the history a cache stage returns; a trait beside `Module`, as each kind
/// of history (`History`, `Paged`, `Selection`) flattens into a different attend op input.
pub(crate) trait Attend<Query, History> {
    type Output;

    fn attend(&self, device: &mut Device, input: (&Query, History)) -> Self::Output;
}

/// Keys and values read from the cache, with what attention reads besides them.
pub struct History<K, V, C>(pub K, pub V, pub C);

/// A layer's cache with the read operand that selects each row's history inside it.
pub(crate) struct Paged<C, R>(C, R);

impl<Q, K, V, C, O, M> Attend<Q, History<K, V, C>> for M
where
    M: for<'a> Module<(&'a Q, &'a K, &'a V, C), Output = O>,
{
    type Output = O;

    fn attend(&self, device: &mut Device, (query, history): (&Q, History<K, V, C>)) -> O {
        self.forward(device, (query, &history.0, &history.1, history.2))
    }
}

impl<Q, C, R, O, M> Attend<Q, Paged<C, R>> for M
where
    M: for<'a> Module<(&'a Q, C, R), Output = O>,
{
    type Output = O;

    fn attend(&self, device: &mut Device, (query, history): (&Q, Paged<C, R>)) -> O {
        self.forward(device, (query, history.0, history.1))
    }
}

/// A call's operands for positioning queries/keys, writing new K/V and reading history.
#[derive(Clone, DeviceSend)]
pub struct Context<Positions, Write, Read> {
    /// Position operand applied to this call's queries and keys.
    pub positions: Positions,
    /// Cache destinations for this call's keys and values.
    pub write: Write,
    /// History selection consumed by the reader or paged attention.
    pub read: Read,
}

/// Projects the same input independently into query, key and value rows; each reads under the
/// name its family gives it.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Query, Key, Value))]
pub struct Projection<Query, Key = Query, Value = Key> {
    #[load(rename = "")]
    pub query: Query,
    #[load(rename = "")]
    pub key: Key,
    #[load(rename = "")]
    pub value: Value,
}

impl<X, Q, K, V, Query, Key, Value> Module<&X> for Projection<Query, Key, Value>
where
    Query: for<'x> Module<&'x X, Output = Q>,
    Key: for<'x> Module<&'x X, Output = K>,
    Value: for<'x> Module<&'x X, Output = V>,
{
    type Output = (Q, K, V);

    fn forward(&self, device: &mut Device, input: &X) -> Self::Output {
        let query = self.query.forward(&mut *device, input);
        let key = self.key.forward(&mut *device, input);
        let value = self.value.forward(device, input);
        (query, key, value)
    }
}

/// Projects QKV, normalizes Q and K independently and leaves V unchanged.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Projection, QueryNorm, KeyNorm))]
pub struct NormalizedQkv<Projection, QueryNorm, KeyNorm> {
    #[load(rename = "")]
    pub projection: Projection,
    #[load(rename = "")]
    pub query_norm: QueryNorm,
    #[load(rename = "")]
    pub key_norm: KeyNorm,
}

impl<X, Q, K, V, NormalizedQuery, NormalizedKey, Projection, QueryNorm, KeyNorm> Module<&X>
    for NormalizedQkv<Projection, QueryNorm, KeyNorm>
where
    Projection: for<'x> Module<&'x X, Output = (Q, K, V)>,
    QueryNorm: for<'x> Module<&'x Q, Output = NormalizedQuery>,
    KeyNorm: for<'x> Module<&'x K, Output = NormalizedKey>,
{
    type Output = (NormalizedQuery, NormalizedKey, V);

    fn forward(&self, device: &mut Device, hidden: &X) -> Self::Output {
        let (query, key, value) = self.projection.forward(&mut *device, hidden);
        let query = self.query_norm.forward(&mut *device, &query);
        let key = self.key_norm.forward(device, &key);
        (query, key, value)
    }
}

/// Owned Q/K normalization when the norms consume projected Q and K by value.
impl<X, Q, K, V, NormalizedQuery, NormalizedKey, Projection, QueryNorm, KeyNorm> Module<(&X,)>
    for NormalizedQkv<Projection, QueryNorm, KeyNorm>
where
    Projection: for<'x> Module<&'x X, Output = (Q, K, V)>,
    QueryNorm: Module<Q, Output = NormalizedQuery>,
    KeyNorm: Module<K, Output = NormalizedKey>,
{
    type Output = (NormalizedQuery, NormalizedKey, V);

    fn forward(&self, device: &mut Device, (hidden,): (&X,)) -> Self::Output {
        let (query, key, value) = self.projection.forward(&mut *device, hidden);
        let query = self.query_norm.forward(&mut *device, query);
        let key = self.key_norm.forward(device, key);
        (query, key, value)
    }
}

/// Projects Q/K/V, stores them in the cache, attends over the history and projects the result.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Qkv, Cache, Attend, Project))]
pub struct Attention<Qkv, Cache, Attend, Project> {
    #[load(rename = "")]
    pub qkv: Qkv,
    #[load(rename = "")]
    pub cache: Cache,
    #[load(rename = "")]
    pub attend: Attend,
    #[load(rename = "")]
    pub output: Project,
}

/// Projects `input`, takes the queries and history from the cache stage given `context`, attends,
/// and projects under the routing `mask` or `()`; the state belongs to the cache stage.
impl<I, C, M, O, Y, R, H, CacheState, Qkv, Cache, A, Project> Module<(((I, C), M), CacheState)>
    for Attention<Qkv, Cache, A, Project>
where
    Qkv: Module<I, Output = Y>,
    Cache: Module<((Y, C), CacheState), Output = (R, H)>,
    A: Attend<R, H>,
    M: Routing<Project, A::Output, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (((input, context), mask), cache): (((I, C), M), CacheState),
    ) -> O {
        let projected = self.qkv.forward(&mut *device, input);
        let (query, history) = self
            .cache
            .forward(&mut *device, ((projected, context), cache));
        let hidden = self.attend.attend(&mut *device, (&query, history));
        mask.project(device, &self.output, &hidden)
    }
}

/// The output projection reads the attended values alone, or with a routing mask.
trait Routing<Project, Hidden> {
    type Output;

    fn project(self, device: &mut Device, output: &Project, hidden: &Hidden) -> Self::Output;
}

impl<P: for<'x> Module<&'x Y, Output = O>, Y, O> Routing<P, Y> for () {
    type Output = O;

    fn project(self, device: &mut Device, output: &P, hidden: &Y) -> O {
        output.forward(device, hidden)
    }
}

impl<M, P: for<'a, 'b> Module<(&'a Y, &'b M), Output = O>, Y, O> Routing<P, Y> for &M {
    type Output = O;

    fn project(self, device: &mut Device, output: &P, hidden: &Y) -> O {
        output.forward(device, (hidden, self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::cell::Cell;

    /// Adds its multiple of the input to its slot and returns the slot.
    struct Accumulate<'t>(i32, &'t Cell<i32>);

    impl Module<&i32> for Accumulate<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, input: &i32) -> i32 {
            let next = self.1.get() + self.0 * input;
            self.1.set(next);
            next
        }
    }

    /// Stores the key plus the value as the whole history.
    struct Store;

    impl Module<(&mut i32, &(), (&i32, &i32))> for Store {
        type Output = ();

        fn forward(&self, _: &mut Device, (cache, _, (key, value)): (&mut i32, &(), (&i32, &i32))) {
            *cache = key + value;
        }
    }

    /// Scores a query against the history by their product.
    struct Score;

    impl Module<(&i32, &i32, &())> for Score {
        type Output = i32;

        fn forward(&self, _: &mut Device, (query, history, _): (&i32, &i32, &())) -> i32 {
            query * history
        }
    }

    /// Stores the key plus the value, times the write operand.
    struct Place;

    impl Module<(&mut i32, &i32, (&i32, &i32))> for Place {
        type Output = ();

        fn forward(
            &self,
            _: &mut Device,
            (cache, write, (key, value)): (&mut i32, &i32, (&i32, &i32)),
        ) {
            *cache = write * (key + value);
        }
    }

    /// Scores a query against the history, plus the read operand.
    impl Module<(&i32, &i32, &i32)> for Score {
        type Output = i32;

        fn forward(&self, _: &mut Device, (query, history, read): (&i32, &i32, &i32)) -> i32 {
            query * history + read
        }
    }

    struct Unpositioned;

    impl Module<((i32, i32), &())> for Unpositioned {
        type Output = (i32, i32);

        fn forward(&self, _: &mut Device, (qk, _): ((i32, i32), &())) -> (i32, i32) {
            qk
        }
    }

    /// The query, key and value projections each read and write only their own slot.
    #[test]
    fn projects_each_on_its_own_slot() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let (q, k, v) = (Cell::new(0), Cell::new(100), Cell::new(1000));
        let projection = Projection {
            query: Accumulate(1, &q),
            key: Accumulate(2, &k),
            value: Accumulate(3, &v),
        };
        let output = projection.forward(device, &7);
        assert_eq!(
            (output, (q.get(), k.get(), v.get())),
            ((7, 114, 1021), (7, 114, 1021))
        );
    }

    /// Attention keeps its projections', cache's and output projection's state apart.
    #[test]
    fn keeps_attention_state_independent() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let (q, k, v, out) = (Cell::new(0), Cell::new(100), Cell::new(1000), Cell::new(5));
        let attention = Attention {
            qkv: Projection {
                query: Accumulate(1, &q),
                key: Accumulate(2, &k),
                value: Accumulate(3, &v),
            },
            cache: KeyValue {
                write: Store,
                read: (),
            },
            attend: Score,
            output: Accumulate(10, &out),
        };
        let mut cache = 0;
        let output = attention.forward(device, (((&7, (&(), &())), ()), &mut &mut cache));
        assert_eq!(
            (output, (q.get(), k.get(), v.get()), cache, out.get()),
            (79455, (7, 114, 1021), 1135, 79455)
        );
    }

    /// A layer that holds its own write and read operands writes and reads its cache with them.
    #[test]
    fn writes_and_reads_with_its_layers_operands() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let (q, k, v, out) = (Cell::new(0), Cell::new(0), Cell::new(0), Cell::new(0));
        let attention = Attention {
            qkv: Positioned {
                projection: Projection {
                    query: Accumulate(1, &q),
                    key: Accumulate(2, &k),
                    value: Accumulate(3, &v),
                },
                positions: Unpositioned,
            },
            cache: KeyValue {
                write: Place,
                read: (),
            },
            attend: Score,
            output: Accumulate(10, &out),
        };
        let (mut cache, write, read) = (0, 2, 5);
        let mut state = (&mut cache, &write, &read);
        let output = attention.forward(device, (&7, (&(), ()), &mut state));
        assert_eq!((output, cache), (4950, 70));
    }
}
