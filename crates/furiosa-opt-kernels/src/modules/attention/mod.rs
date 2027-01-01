//! Attention: a `Qkv` child projects one call's queries, keys and values, optional `q_norm`/`k_norm`
//! and `positions` normalize and rotate queries and keys, an optional `cache` holds cross-attention
//! key/value projections or cache writers, `attend` attends and `o_proj` projects the result.

use crate::Module;
use crate::functional::attention::table;
use crate::functional::attention::table::{Access, Length, Offsets};
use crate::functional::embedding::embedding;
use crate::functional::embedding::gather::RowStorage;
use crate::functional::embedding::scatter;
use crate::modules::normalization::RmsNorm;
use crate::primitives::{Transport, contramap};
use crate::tensor::cache::{Block, Blocks, KeyValue};
use crate::tensor::{dm, memory::Transfer, prelude::*, view};
use core::borrow::Borrow;

pub mod dot_product;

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

/// Projects Q/K/V, optionally normalizes and rotates Q/K, stores or reads cached K/V, attends, and
/// projects the result under the checkpoint key `OUTPUT`.
#[derive(DeviceSend, Transfer)]
pub struct Attention<
    Qkv,
    Attend,
    Project,
    const OUTPUT: &'static str = "o_proj",
    Position = (),
    Cache = (),
    QueryNorm = (),
    KeyNorm = (),
> {
    #[transfer(flatten)]
    pub qkv: Qkv,
    pub q_norm: QueryNorm,
    pub k_norm: KeyNorm,
    #[transfer(flatten)]
    pub positions: Position,
    #[transfer(flatten)]
    pub cache: Cache,
    #[transfer(flatten)]
    pub attend: Attend,
    #[transfer(name = OUTPUT)]
    pub o_proj: Project,
}

impl<Qkv, Attend, Project, const OUTPUT: &'static str, Position, Cache, QueryNorm, KeyNorm>
    Attention<Qkv, Attend, Project, OUTPUT, Position, Cache, QueryNorm, KeyNorm>
{
    /// Write one decoded token's keys and values into a paged cache slot.
    fn write_slot<Heads: AxisName, Head: AxisName, D: MaterializableScalar, Chips: M>(
        device: &mut Device,
        layer: &mut Blocks<Heads, Head, Block, D, Chips>,
        slot: &HbmTensor<i32, Chips, m![1]>,
        (key, value): (
            &HbmTensor<D, Chips, m![Heads, Head]>,
            &HbmTensor<D, Chips, m![Heads, Head]>,
        ),
    ) {
        type Slices<Heads> = m![Heads, 1 # (256 / Heads)];
        let mut token: DmTensor<D, Chips, m![1 # 2], Slices<Heads>, m![1, KeyValue, Head]> = dm();
        let key = contramap::<
            DmTensor<D, Chips, m![1 # 2], Slices<Heads>, m![Head]>,
            { Transport::Tdma },
            (),
            _,
        >(device, key);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                key.view(),
                view::tile::<m![KeyValue], 1, m![1, KeyValue = 1 #{!} 2, Head], _>(
                    token.view_mut(),
                    0,
                ),
            ),
        );
        let value = contramap::<
            DmTensor<D, Chips, m![1 # 2], Slices<Heads>, m![Head]>,
            { Transport::Tdma },
            (),
            _,
        >(device, value);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                value.view(),
                view::tile::<m![KeyValue], 1, m![1, KeyValue = 1 #{!} 2, Head], _>(
                    token.view_mut(),
                    1,
                ),
            ),
        );
        scatter(device, (layer, slot, &token))
    }

    /// Scatter key and value rows to caller-supplied physical byte offsets.
    fn scatter_rows<
        Width: AxisName,
        Rows: AxisName,
        D: MaterializableScalar,
        O: Borrow<Offsets<Rows, Chips>>,
        L: Borrow<Length<Chips>>,
        Chips: M + 'static,
    >(
        _: &mut Device,
        _: &mut table::KeyValue<RowStorage<Width, D, Chips>>,
        _: &(O, L),
        _: (
            &HbmTensor<D, Chips, m![Rows, Width]>,
            &HbmTensor<D, Chips, m![Rows, Width]>,
        ),
    ) {
        todo!("NPU scatter of only the first count rows to distinct physical byte offsets")
    }

    /// Gather key and value rows from caller-owned storage at independent byte offsets.
    fn gather_rows<
        Width: AxisName,
        Count: AxisName,
        D: MaterializableScalar,
        Chips: M + 'static,
    >(
        device: &mut Device,
        cache: &table::KeyValue<RowStorage<Width, D, Chips>>,
        offsets: &Offsets<Count, Chips>,
    ) -> table::KeyValue<HbmTensor<D, Chips, m![Count, Width]>> {
        (
            embedding(&mut *device, (&cache.0, &offsets.0)),
            embedding(device, (&cache.1, &offsets.1)),
        )
    }
}

/// Uncached self-attention with no context.
impl<X, Q, K, V, Y, Z, Qkv, Attend, Project, const OUTPUT: &'static str> Module<&X>
    for Attention<Qkv, Attend, Project, OUTPUT>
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

/// Uncached self-attention with context `(positions, (), read)` and no Q/K norms or rotary.
impl<'e, X, P: Copy, R: Copy, Q, K, V, Y, Z, Qkv, Attend, Project, const OUTPUT: &'static str>
    Module<(&X, &'e (P, (), R))> for Attention<Qkv, Attend, Project, OUTPUT>
where
    Qkv: for<'x> Module<&'x X, Output = (Q, K, V)>,
    Attend: for<'b> Module<(&'b Q, &'b K, &'b V, R), Output = Y>,
    Project: for<'x> Module<&'x Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, (input, (_, (), read)): (&X, &'e (P, (), R))) -> Z {
        let (query, keys, values) = self.qkv.forward(&mut *device, input);
        let hidden = self
            .attend
            .forward(&mut *device, (&query, &keys, &values, *read));
        self.o_proj.forward(device, &hidden)
    }
}

/// Uncached self-attention with context `(positions, (), read)` and Q/K RMS norms.
impl<
    'e,
    X,
    P: Copy,
    R: Copy,
    Q,
    K,
    V,
    NQ,
    NK,
    Y,
    Z,
    Qkv,
    Attend,
    Project,
    NormW: AxisName,
    NormE,
    NormC: M,
    NormP,
    const NORM_EPS: usize,
    NormRot,
    const OUTPUT: &'static str,
> Module<(&X, &'e (P, (), R))>
    for Attention<
        Qkv,
        Attend,
        Project,
        OUTPUT,
        (),
        (),
        RmsNorm<NormW, NormE, NormC, NormP, NORM_EPS, NormRot>,
        RmsNorm<NormW, NormE, NormC, NormP, NORM_EPS, NormRot>,
    >
where
    Qkv: for<'x> Module<&'x X, Output = (Q, K, V)>,
    RmsNorm<NormW, NormE, NormC, NormP, NORM_EPS, NormRot>:
        for<'x> Module<&'x Q, Output = NQ> + for<'x> Module<&'x K, Output = NK>,
    Attend: for<'b> Module<(&'b NQ, &'b NK, &'b V, R), Output = Y>,
    Project: for<'x> Module<&'x Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, (input, (_, (), read)): (&X, &'e (P, (), R))) -> Z {
        let (query, keys, values) = self.qkv.forward(&mut *device, input);
        let query = self.q_norm.forward(&mut *device, &query);
        let keys = self.k_norm.forward(&mut *device, &keys);
        let hidden = self
            .attend
            .forward(&mut *device, (&query, &keys, &values, *read));
        self.o_proj.forward(device, &hidden)
    }
}

/// Uncached self-attention with context `(positions, (), read)` and rotary positions.
impl<
    'e,
    X,
    P: Copy,
    R: Copy,
    Q,
    K,
    V,
    RQ,
    RK,
    Y,
    Z,
    Qkv,
    Position,
    Attend,
    Project,
    const OUTPUT: &'static str,
> Module<(&X, &'e (P, (), R))> for Attention<Qkv, Attend, Project, OUTPUT, Position>
where
    Qkv: for<'x> Module<&'x X, Output = (Q, K, V)>,
    Position: Module<((Q, K), P), Output = (RQ, RK)>,
    Attend: for<'b> Module<(&'b RQ, &'b RK, &'b V, R), Output = Y>,
    Project: for<'x> Module<&'x Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, (positions, (), read)): (&X, &'e (P, (), R)),
    ) -> Z {
        let (query, keys, values) = self.qkv.forward(&mut *device, input);
        let (query, keys) = self
            .positions
            .forward(&mut *device, ((query, keys), *positions));
        let hidden = self
            .attend
            .forward(&mut *device, (&query, &keys, &values, *read));
        self.o_proj.forward(device, &hidden)
    }
}

/// Cached self-attention over paged blocks, writing one token slot and reading paged history.
impl<
    'x,
    'e,
    's,
    'b,
    X,
    P,
    R,
    Q,
    K,
    RQ,
    Y,
    Z,
    Heads: AxisName,
    Head: AxisName,
    D: MaterializableScalar,
    Chips: M,
    Qkv,
    Position,
    Attend,
    Project,
>
    Module<(
        &'x X,
        &'e (P, HbmTensor<i32, Chips, m![1]>, R),
        &'s mut &'b mut Blocks<Heads, Head, Block, D, Chips>,
    )> for Attention<Qkv, Attend, Project, "o_proj", Position>
where
    Qkv: Module<&'x X, Output = (Q, K, HbmTensor<D, Chips, m![Heads, Head]>)>,
    Position: Module<((Q, K), &'e P), Output = (RQ, HbmTensor<D, Chips, m![Heads, Head]>)>,
    Attend: for<'a> Module<(&'a RQ, &'a Blocks<Heads, Head, Block, D, Chips>, &'e R), Output = Y>,
    Project: for<'a> Module<&'a Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, (positions, slot, read), cache): (
            &'x X,
            &'e (P, HbmTensor<i32, Chips, m![1]>, R),
            &'s mut &'b mut Blocks<Heads, Head, Block, D, Chips>,
        ),
    ) -> Z {
        let (query, keys, values) = self.qkv.forward(&mut *device, input);
        let (query, keys) = self
            .positions
            .forward(&mut *device, ((query, keys), positions));
        Self::write_slot(&mut *device, &mut **cache, slot, (&keys, &values));
        let hidden = self.attend.forward(&mut *device, (&query, &**cache, read));
        self.o_proj.forward(device, &hidden)
    }
}

/// Cached self-attention over paged blocks with Q/K RMS norms, writing one token slot and reading
/// paged history.
impl<
    'x,
    'e,
    's,
    'b,
    X,
    P,
    R,
    Q,
    K,
    NQ,
    NK,
    RQ,
    Y,
    Z,
    Heads: AxisName,
    Head: AxisName,
    D: MaterializableScalar,
    Chips: M,
    Qkv,
    Position,
    Attend,
    Project,
    NormW: AxisName,
    NormE,
    NormC: M,
    NormP,
    const NORM_EPS: usize,
    NormRot,
>
    Module<(
        &'x X,
        &'e (P, HbmTensor<i32, Chips, m![1]>, R),
        &'s mut &'b mut Blocks<Heads, Head, Block, D, Chips>,
    )>
    for Attention<
        Qkv,
        Attend,
        Project,
        "o_proj",
        Position,
        (),
        RmsNorm<NormW, NormE, NormC, NormP, NORM_EPS, NormRot>,
        RmsNorm<NormW, NormE, NormC, NormP, NORM_EPS, NormRot>,
    >
where
    Qkv: Module<&'x X, Output = (Q, K, HbmTensor<D, Chips, m![Heads, Head]>)>,
    RmsNorm<NormW, NormE, NormC, NormP, NORM_EPS, NormRot>:
        for<'a> Module<&'a Q, Output = NQ> + for<'a> Module<&'a K, Output = NK>,
    Position: Module<((NQ, NK), &'e P), Output = (RQ, HbmTensor<D, Chips, m![Heads, Head]>)>,
    Attend: for<'a> Module<(&'a RQ, &'a Blocks<Heads, Head, Block, D, Chips>, &'e R), Output = Y>,
    Project: for<'a> Module<&'a Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, (positions, slot, read), cache): (
            &'x X,
            &'e (P, HbmTensor<i32, Chips, m![1]>, R),
            &'s mut &'b mut Blocks<Heads, Head, Block, D, Chips>,
        ),
    ) -> Z {
        let (query, keys, values) = self.qkv.forward(&mut *device, input);
        let query = self.q_norm.forward(&mut *device, &query);
        let keys = self.k_norm.forward(&mut *device, &keys);
        let (query, keys) = self
            .positions
            .forward(&mut *device, ((query, keys), positions));
        Self::write_slot(&mut *device, &mut **cache, slot, (&keys, &values));
        let hidden = self.attend.forward(&mut *device, (&query, &**cache, read));
        self.o_proj.forward(device, &hidden)
    }
}

/// Cached self-attention with a custom cache writer module (such as compressed latent storage).
impl<'x, 'e, 's, 'b, X, P, W, R, C, Q, K, V, Y, Z, Qkv, Write, Attend, Project>
    Module<(&'x X, &'e (P, W, R), &'s mut &'b mut C)>
    for Attention<Qkv, Attend, Project, "o_proj", (), Write>
where
    Qkv: Module<(&'x X, &'e P), Output = (Q, K, V)>,
    Write: for<'w, 'k> Module<(&'w mut C, &'e W, (&'k K, &'k V)), Output = ()>,
    Attend: for<'a> Module<(&'a Q, &'a C, &'e R), Output = Y>,
    Project: for<'a> Module<&'a Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, (positions, write, read), cache): (&'x X, &'e (P, W, R), &'s mut &'b mut C),
    ) -> Z {
        let (query, keys, values) = self.qkv.forward(&mut *device, (input, positions));
        self.cache
            .forward(&mut *device, (&mut **cache, write, (&keys, &values)));
        let hidden = self.attend.forward(&mut *device, (&query, &**cache, read));
        self.o_proj.forward(device, &hidden)
    }
}

/// Cached self-attention with per-layer row storage, write offsets, and paged attention (`A = ()`).
impl<
    'x,
    'e,
    's,
    'b,
    'c,
    X,
    P,
    Q,
    K,
    RQ,
    RK,
    Y,
    Z,
    Width: AxisName,
    Rows: AxisName,
    D: MaterializableScalar,
    O: Borrow<Offsets<Rows, Chips>>,
    L: Borrow<Length<Chips>>,
    ReadOperand,
    Chips: M + 'static,
    Qkv,
    Position,
    Attend,
    Project,
>
    Module<(
        &'x X,
        (&'e P, ()),
        &'s mut (
            &'b mut table::KeyValue<RowStorage<Width, D, Chips>>,
            &'c (O, L),
            &'c ReadOperand,
        ),
    )> for Attention<Qkv, Attend, Project, "o_proj", Position>
where
    Qkv: Module<&'x X, Output = (Q, K, HbmTensor<D, Chips, m![Rows, Width]>)>,
    Position: Module<((Q, K), &'e P), Output = (RQ, RK)>,
    RK: Borrow<HbmTensor<D, Chips, m![Rows, Width]>>,
    Attend: for<'a> Module<
            (
                &'a RQ,
                &'a table::KeyValue<RowStorage<Width, D, Chips>>,
                &'c ReadOperand,
            ),
            Output = Y,
        >,
    Project: for<'a> Module<&'a Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, (positions, ()), (cache, write, read)): (
            &'x X,
            (&'e P, ()),
            &'s mut (
                &'b mut table::KeyValue<RowStorage<Width, D, Chips>>,
                &'c (O, L),
                &'c ReadOperand,
            ),
        ),
    ) -> Z {
        let (query, keys, values) = self.qkv.forward(&mut *device, input);
        let (query, keys) = self
            .positions
            .forward(&mut *device, ((query, keys), positions));
        Self::scatter_rows(&mut *device, cache, write, (keys.borrow(), &values));
        let hidden = self.attend.forward(&mut *device, (&query, &**cache, *read));
        self.o_proj.forward(device, &hidden)
    }
}

/// Cached self-attention with per-layer row storage, write offsets, history gather, and a mask
/// (without rotary positions).
impl<
    'x,
    'e,
    's,
    'b,
    'c,
    X,
    P,
    Mask,
    Q,
    Y,
    Z,
    Width: AxisName,
    Rows: AxisName,
    Count: AxisName,
    D: MaterializableScalar,
    O: Borrow<Offsets<Rows, Chips>>,
    L: Borrow<Length<Chips>>,
    Chips: M + 'static,
    Qkv,
    Attend,
    Project,
>
    Module<(
        &'x X,
        (&'e P, &'e Mask),
        &'s mut (
            &'b mut table::KeyValue<RowStorage<Width, D, Chips>>,
            &'c (O, L),
            &'c Offsets<Count, Chips>,
        ),
    )> for Attention<Qkv, Attend, Project>
where
    Qkv: Module<
            &'x X,
            Output = (
                Q,
                HbmTensor<D, Chips, m![Rows, Width]>,
                HbmTensor<D, Chips, m![Rows, Width]>,
            ),
        >,
    Attend: for<'a> Module<
            (
                &'a Q,
                &'a HbmTensor<D, Chips, m![Count, Width]>,
                &'a HbmTensor<D, Chips, m![Count, Width]>,
                &'e Mask,
            ),
            Output = Y,
        >,
    Project: for<'a> Module<&'a Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, (_, mask), (cache, write, read)): (
            &'x X,
            (&'e P, &'e Mask),
            &'s mut (
                &'b mut table::KeyValue<RowStorage<Width, D, Chips>>,
                &'c (O, L),
                &'c Offsets<Count, Chips>,
            ),
        ),
    ) -> Z {
        let (query, keys, values) = self.qkv.forward(&mut *device, input);
        Self::scatter_rows(&mut *device, cache, write, (&keys, &values));
        let (history_k, history_v) = Self::gather_rows(&mut *device, cache, read);
        let hidden = self
            .attend
            .forward(&mut *device, (&query, &history_k, &history_v, mask));
        self.o_proj.forward(device, &hidden)
    }
}

/// Cached self-attention with per-layer row storage, rotary positions, history gather, and a mask.
impl<
    'x,
    'e,
    's,
    'b,
    'c,
    X,
    P,
    Mask,
    Q,
    K,
    RQ,
    Y,
    Z,
    Width: AxisName,
    Rows: AxisName,
    Count: AxisName,
    D: MaterializableScalar,
    O: Borrow<Offsets<Rows, Chips>>,
    L: Borrow<Length<Chips>>,
    Chips: M + 'static,
    Qkv,
    Position,
    Attend,
    Project,
>
    Module<(
        &'x X,
        (&'e P, &'e Mask),
        &'s mut (
            &'b mut table::KeyValue<RowStorage<Width, D, Chips>>,
            &'c (O, L),
            &'c Offsets<Count, Chips>,
        ),
    )> for Attention<Qkv, Attend, Project, "o_proj", Position>
where
    Qkv: Module<&'x X, Output = (Q, K, HbmTensor<D, Chips, m![Rows, Width]>)>,
    Position: Module<((Q, K), &'e P), Output = (RQ, HbmTensor<D, Chips, m![Rows, Width]>)>,
    Attend: for<'a> Module<
            (
                &'a RQ,
                &'a HbmTensor<D, Chips, m![Count, Width]>,
                &'a HbmTensor<D, Chips, m![Count, Width]>,
                &'e Mask,
            ),
            Output = Y,
        >,
    Project: for<'a> Module<&'a Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, (positions, mask), (cache, write, read)): (
            &'x X,
            (&'e P, &'e Mask),
            &'s mut (
                &'b mut table::KeyValue<RowStorage<Width, D, Chips>>,
                &'c (O, L),
                &'c Offsets<Count, Chips>,
            ),
        ),
    ) -> Z {
        let (query, keys, values) = self.qkv.forward(&mut *device, input);
        let (query, keys) = self
            .positions
            .forward(&mut *device, ((query, keys), positions));
        Self::scatter_rows(&mut *device, cache, write, (&keys, &values));
        let (history_k, history_v) = Self::gather_rows(&mut *device, cache, read);
        let hidden = self
            .attend
            .forward(&mut *device, (&query, &history_k, &history_v, mask));
        self.o_proj.forward(device, &hidden)
    }
}

/// Cross-attention write call: projects source K/V through `self.cache`, stores them into `memory`,
/// attends, and projects output.
impl<
    'x,
    'e,
    's,
    'b,
    X,
    Source,
    ReadOperand: Copy,
    Q,
    Y,
    Z,
    Width: AxisName,
    Rows: AxisName,
    D: MaterializableScalar,
    Chips: M + 'static,
    Qkv,
    KvProj,
    Attend,
    Project,
>
    Module<(
        &'x X,
        (ReadOperand, &'e Source),
        &'s mut &'b mut Access<Width, Rows, D, Chips>,
    )> for Attention<Qkv, Attend, Project, "o_proj", (), KvProj>
where
    Qkv: Module<&'x X, Output = Q>,
    KvProj: Module<
            &'e Source,
            Output = (
                HbmTensor<D, Chips, m![Rows, Width]>,
                HbmTensor<D, Chips, m![Rows, Width]>,
            ),
        >,
    Attend: for<'a> Module<
            (
                &'a Q,
                &'a HbmTensor<D, Chips, m![Rows, Width]>,
                &'a HbmTensor<D, Chips, m![Rows, Width]>,
                ReadOperand,
            ),
            Output = Y,
        >,
    Project: for<'a> Module<&'a Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, (context, source), memory): (
            &'x X,
            (ReadOperand, &'e Source),
            &'s mut &'b mut Access<Width, Rows, D, Chips>,
        ),
    ) -> Z {
        let query = self.qkv.forward(&mut *device, input);
        let (keys, values) = self.cache.forward(&mut *device, source);
        let (storage, write) = &mut **memory;
        Self::scatter_rows(&mut *device, storage, write, (&keys, &values));
        let hidden = self
            .attend
            .forward(&mut *device, (&query, &keys, &values, context));
        self.o_proj.forward(device, &hidden)
    }
}

/// Cross-attention read call: gathers stored K/V from `memory`, attends, and projects output.
impl<
    'x,
    's,
    'b,
    X,
    ReadOperand: Copy,
    Q,
    Y,
    Z,
    Width: AxisName,
    Rows: AxisName,
    D: MaterializableScalar,
    Chips: M + 'static,
    Qkv,
    KvProj,
    Attend,
    Project,
>
    Module<(
        &'x X,
        (ReadOperand, ()),
        &'s mut &'b mut Access<Width, Rows, D, Chips>,
    )> for Attention<Qkv, Attend, Project, "o_proj", (), KvProj>
where
    Qkv: Module<&'x X, Output = Q>,
    Attend: for<'a> Module<
            (
                &'a Q,
                &'a HbmTensor<D, Chips, m![Rows, Width]>,
                &'a HbmTensor<D, Chips, m![Rows, Width]>,
                ReadOperand,
            ),
            Output = Y,
        >,
    Project: for<'a> Module<&'a Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, (context, ()), memory): (
            &'x X,
            (ReadOperand, ()),
            &'s mut &'b mut Access<Width, Rows, D, Chips>,
        ),
    ) -> Z {
        let query = self.qkv.forward(&mut *device, input);
        let (keys, values) = Self::gather_rows(&mut *device, &memory.0, &memory.1.0);
        let hidden = self
            .attend
            .forward(&mut *device, (&query, &keys, &values, context));
        self.o_proj.forward(device, &hidden)
    }
}

/// Cross-attention over already-stored K/V memory, with a caller-supplied read descriptor.
impl<'x, 'e, 's, 'c, X, R, D, K, V, Q, Y, Z, Qkv, KvProj, Attend, Project>
    Module<(&'x X, &'e R, &'s mut (D, &'c (K, V)))>
    for Attention<Qkv, Attend, Project, "o_proj", (), KvProj>
where
    Qkv: Module<&'x X, Output = Q>,
    Attend: for<'a> Module<(&'a Q, &'c K, &'c V, &'s D), Output = Y>,
    Project: for<'a> Module<&'a Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, _, (read, (keys, values))): (&'x X, &'e R, &'s mut (D, &'c (K, V))),
    ) -> Z {
        let query = self.qkv.forward(&mut *device, input);
        let hidden = self
            .attend
            .forward(&mut *device, (&query, keys, values, &*read));
        self.o_proj.forward(device, &hidden)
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

    /// Scores a query against key and value by `query * (key + value)`.
    struct Score;

    impl Module<(&i32, &i32, &i32)> for Score {
        type Output = i32;

        fn forward(&self, _: &mut Device, (query, key, value): (&i32, &i32, &i32)) -> i32 {
            query * (key + value)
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

    /// Attention keeps its projections' and output projection's state apart.
    #[test]
    fn keeps_attention_state_independent() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let (q, k, v, out) = (Cell::new(0), Cell::new(100), Cell::new(1000), Cell::new(5));
        let attention: Attention<_, _, _> = Attention {
            qkv: Projection {
                q_proj: Accumulate(1, &q),
                k_proj: Accumulate(2, &k),
                v_proj: Accumulate(3, &v),
            },
            q_norm: (),
            k_norm: (),
            positions: (),
            cache: (),
            attend: Score,
            o_proj: Accumulate(10, &out),
        };
        let output = attention.forward(device, &7);
        assert_eq!(
            (output, (q.get(), k.get(), v.get()), out.get()),
            (79455, (7, 114, 1021), 79455)
        );
    }
}
