//! Attention: a `Qkv` child projects one call's queries, keys and values, a `Cache` child stores
//! them and returns the history, an attend child attends over it and an output child projects it.

use crate::Module;
use crate::modules::identity::Identity;
use crate::tensor::memory::Transfer;
pub use cache::KeyValue;
use furiosa_opt_std::prelude::{Device, DeviceSend};
pub use positioned::Positioned;
pub use stored::Stored;

pub(crate) mod cache;
pub mod dot_product;
pub mod key_value;
mod positioned;
mod stored;

/// Keys and values read from the cache, with what attention reads besides them.
pub struct History<K, V, C>(pub K, pub V, pub C);

/// A layer's cache with the read operand that selects each row's history inside it.
pub struct Paged<C, R>(C, R);

/// A query attended over keys and values read from the cache.
impl<Q, K, V, C: Copy, O, Attend> Module<(&Q, &Attend)> for History<K, V, C>
where
    Attend: for<'a> Module<(&'a Q, &'a K, &'a V, C), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (query, attend): (&Q, &Attend)) -> O {
        attend.forward(device, (query, &self.0, &self.1, self.2))
    }
}

/// A query attended over the cache where it lies.
impl<Q, C: Copy, R: Copy, O, Attend> Module<(&Q, &Attend)> for Paged<C, R>
where
    Attend: for<'a> Module<(&'a Q, C, R), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (query, attend): (&Q, &Attend)) -> O {
        attend.forward(device, (query, self.0, self.1))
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

/// Projects the same input independently into query, key and value rows.
#[derive(DeviceSend, Transfer)]
pub struct Projection<Query, Key = Query, Value = Key> {
    pub q_proj: Query,
    pub k_proj: Key,
    pub v_proj: Value,
}

impl<X, Q, K, V, Query, Key, Value> Module<&X> for Projection<Query, Key, Value>
where
    Query: for<'x> Module<&'x X, Output = Q>,
    Key: for<'x> Module<&'x X, Output = K>,
    Value: for<'x> Module<&'x X, Output = V>,
{
    type Output = (Q, K, V);

    fn forward(&self, device: &mut Device, input: &X) -> Self::Output {
        let query = self.q_proj.forward(&mut *device, input);
        let key = self.k_proj.forward(&mut *device, input);
        let value = self.v_proj.forward(device, input);
        (query, key, value)
    }
}

/// Projects QKV, normalizes Q and K independently and leaves V unchanged.
#[derive(DeviceSend, Transfer)]
pub struct NormalizedQkv<Projection, QueryNorm, KeyNorm> {
    #[transfer(flatten)]
    pub projection: Projection,
    pub q_norm: QueryNorm,
    pub k_norm: KeyNorm,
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
        let query = self.q_norm.forward(&mut *device, &query);
        let key = self.k_norm.forward(device, &key);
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
        let query = self.q_norm.forward(&mut *device, query);
        let key = self.k_norm.forward(device, key);
        (query, key, value)
    }
}

/// Projects Q/K/V, stores them in the cache, attends over the history and projects the result by
/// what a checkpoint stores as `OUTPUT`; an [`Identity`] cache leaves this call's Q/K/V alone.
#[derive(DeviceSend, Transfer)]
pub struct Attention<Qkv, Cache, Attend, Project, const OUTPUT: &'static str = "o_proj"> {
    #[transfer(flatten)]
    pub qkv: Qkv,
    #[transfer(flatten)]
    pub cache: Cache,
    #[transfer(flatten)]
    pub attend: Attend,
    #[transfer(name = OUTPUT)]
    pub o_proj: Project,
}

/// Projects `input`, takes the queries and history from the cache stage given `context`, attends
/// and projects; the state belongs to the cache stage.
impl<I, C, O, X, Y, Q, H, CacheState, Qkv, Cache, Attend, Project> Module<((I, C), CacheState)>
    for Attention<Qkv, Cache, Attend, Project>
where
    Qkv: Module<I, Output = X>,
    Cache: Module<((X, C), CacheState), Output = (Q, H)>,
    H: for<'a> Module<(&'a Q, &'a Attend), Output = Y>,
    Project: for<'a> Module<&'a Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, ((input, context), cache): ((I, C), CacheState)) -> O {
        let projected = self.qkv.forward(&mut *device, input);
        let (query, history) = self
            .cache
            .forward(&mut *device, ((projected, context), cache));
        let hidden = history.forward(&mut *device, (&query, &self.attend));
        self.o_proj.forward(device, &hidden)
    }
}

/// Without a cache, attention reads this call's keys and values alone; `context` holds what
/// positions the projections and what the attend reads beside them.
impl<'e, X, P: Copy, R: Copy, Q, K, V, Y, Z, Qkv, Attend, Project, const OUTPUT: &'static str>
    Module<(&X, &'e Context<P, (), R>)> for Attention<Qkv, Identity, Attend, Project, OUTPUT>
where
    Qkv: for<'x> Module<(&'x X, P), Output = (Q, K, V)>,
    Attend: for<'b> Module<(&'b Q, &'b K, &'b V, R), Output = Y>,
    Project: for<'x> Module<&'x Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, (input, context): (&X, &'e Context<P, (), R>)) -> Z {
        let (query, keys, values) = self.qkv.forward(&mut *device, (input, context.positions));
        let hidden = self
            .attend
            .forward(&mut *device, (&query, &keys, &values, context.read));
        self.o_proj.forward(device, &hidden)
    }
}

/// Without a cache or a context, the attend reads Q/K/V alone.
impl<X, Q, K, V, Y, Z, Qkv, Attend, Project, const OUTPUT: &'static str> Module<&X>
    for Attention<Qkv, Identity, Attend, Project, OUTPUT>
where
    Qkv: for<'x> Module<&'x X, Output = (Q, K, V)>,
    Attend: for<'b> Module<(&'b Q, &'b K, &'b V), Output = Y>,
    Project: for<'x> Module<&'x Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, input: &X) -> Z {
        let (query, keys, values) = self.qkv.forward(&mut *device, input);
        let hidden = self.attend.forward(&mut *device, (&query, &keys, &values));
        self.o_proj.forward(device, &hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::identity::First;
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

    /// The query, key and value projections each read and write only their own slot.
    #[test]
    fn projects_each_on_its_own_slot() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let (q, k, v) = (Cell::new(0), Cell::new(100), Cell::new(1000));
        let projection = Projection {
            q_proj: Accumulate(1, &q),
            k_proj: Accumulate(2, &k),
            v_proj: Accumulate(3, &v),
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
        let attention: Attention<_, _, _, _> = Attention {
            qkv: Projection {
                q_proj: Accumulate(1, &q),
                k_proj: Accumulate(2, &k),
                v_proj: Accumulate(3, &v),
            },
            cache: KeyValue {
                write: Store,
                read: (),
            },
            attend: Score,
            o_proj: Accumulate(10, &out),
        };
        let mut cache = 0;
        let output = attention.forward(device, ((&7, (&(), &())), &mut &mut cache));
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
        let attention: Attention<_, _, _, _> = Attention {
            qkv: Positioned {
                projection: Projection {
                    q_proj: Accumulate(1, &q),
                    k_proj: Accumulate(2, &k),
                    v_proj: Accumulate(3, &v),
                },
                positions: First,
            },
            cache: KeyValue {
                write: Place,
                read: (),
            },
            attend: Score,
            o_proj: Accumulate(10, &out),
        };
        let (mut cache, write, read) = (0, 2, 5);
        let mut state = (&mut cache, &write, &read);
        let output = attention.forward(device, (&7, (&(), ()), &mut state));
        assert_eq!((output, cache), (4950, 70));
    }
}
