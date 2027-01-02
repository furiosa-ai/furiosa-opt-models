//! Attention: a `Qkv` child projects one call's queries, keys and values, optional `q_norm`/`k_norm`
//! and `positions` normalize and rotate queries and keys, an optional `cache` holds cross-attention
//! key/value projections or cache writers, `attend` attends and `o_proj` projects the result.

use crate::Module;
use crate::functional::activation;
use crate::functional::attention::table;
use crate::functional::attention::table::{Access, Length, Offsets};
use crate::functional::elementwise;
use crate::functional::embedding::embedding;
use crate::functional::embedding::gather::RowStorage;
use crate::functional::embedding::scatter;
use crate::modules::normalization::RmsNorm;
use crate::primitives::{Transport, contramap};
use crate::tensor::cache::{Block, Blocks, KeyValue};
use crate::tensor::{dm, memory::Transfer, prelude::*, scalar::F32, view};
use core::borrow::Borrow;

pub mod dot_product;

/// Projects the same input independently into query, key and value rows.
#[derive(DeviceSend, Transfer)]
pub struct Projection<Query, Key = Query, Value = Key> {
    pub q_proj: Query,
    pub k_proj: Key,
    pub v_proj: Value,
}

impl<I, Q, K, V, Query, Key, Value> Module<&I> for Projection<Query, Key, Value>
where
    Query: for<'x> Module<&'x I, Output = Q>,
    Key: for<'x> Module<&'x I, Output = K>,
    Value: for<'x> Module<&'x I, Output = V>,
{
    type Output = (Q, K, V);

    fn forward(&self, device: &mut Device, input: &I) -> Self::Output {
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
    fn write_slot<Heads: AxisName, Head: AxisName, D: MaterializableScalar, P: M>(
        device: &mut Device,
        layer: &mut Blocks<Heads, Head, Block, D, P>,
        slot: &HbmTensor<i32, P, m![1]>,
        (key, value): (
            &HbmTensor<D, P, m![Heads, Head]>,
            &HbmTensor<D, P, m![Heads, Head]>,
        ),
    ) {
        type Slices<Heads> = m![Heads, 1 # (256 / Heads)];
        let mut token: DmTensor<D, P, m![1 # 2], Slices<Heads>, m![1, KeyValue, Head]> = dm();
        let key = contramap::<
            DmTensor<D, P, m![1 # 2], Slices<Heads>, m![Head]>,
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
            DmTensor<D, P, m![1 # 2], Slices<Heads>, m![Head]>,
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
        R: AxisName,
        D: MaterializableScalar,
        Offset: Borrow<Offsets<R, P>>,
        L: Borrow<Length<P>>,
        P: M + 'static,
    >(
        _: &mut Device,
        _: &mut table::KeyValue<RowStorage<Width, D, P>>,
        _: &(Offset, L),
        _: (
            &HbmTensor<D, P, m![R, Width]>,
            &HbmTensor<D, P, m![R, Width]>,
        ),
    ) {
        todo!("NPU scatter of only the first count rows to distinct physical byte offsets")
    }

    /// Gather key and value rows from caller-owned storage at independent byte offsets.
    fn gather_rows<Width: AxisName, Count: AxisName, D: MaterializableScalar, P: M + 'static>(
        device: &mut Device,
        cache: &table::KeyValue<RowStorage<Width, D, P>>,
        offsets: &Offsets<Count, P>,
    ) -> table::KeyValue<HbmTensor<D, P, m![Count, Width]>> {
        (
            embedding(&mut *device, (&cache.0, &offsets.0)),
            embedding(device, (&cache.1, &offsets.1)),
        )
    }
}

/// Uncached self-attention with no context.
impl<I, Q, K, V, Y, Z, Qkv, Attend, Project, const OUTPUT: &'static str> Module<&I>
    for Attention<Qkv, Attend, Project, OUTPUT>
where
    Qkv: for<'x> Module<&'x I, Output = (Q, K, V)>,
    Attend: for<'b> Module<(&'b Q, &'b K, &'b V), Output = Y>,
    Project: for<'x> Module<&'x Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, input: &I) -> Z {
        let (query, keys, values) = self.qkv.forward(&mut *device, input);
        let hidden = self.attend.forward(&mut *device, (&query, &keys, &values));
        self.o_proj.forward(device, &hidden)
    }
}

/// Uncached self-attention with context `(positions, (), read)` and no Q/K norms or rotary.
impl<
    'e,
    I,
    Ids: Copy,
    ReadOperand: Copy,
    Q,
    K,
    V,
    Y,
    Z,
    Qkv,
    Attend,
    Project,
    const OUTPUT: &'static str,
> Module<(&I, &'e (Ids, (), ReadOperand))> for Attention<Qkv, Attend, Project, OUTPUT>
where
    Qkv: for<'x> Module<&'x I, Output = (Q, K, V)>,
    Attend: for<'b> Module<(&'b Q, &'b K, &'b V, ReadOperand), Output = Y>,
    Project: for<'x> Module<&'x Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, (_, (), read)): (&I, &'e (Ids, (), ReadOperand)),
    ) -> Z {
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
    I,
    Ids: Copy,
    ReadOperand: Copy,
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
    NormP: M,
    NormG,
    const NORM_EPS: usize,
    NormRot,
    const OUTPUT: &'static str,
> Module<(&I, &'e (Ids, (), ReadOperand))>
    for Attention<
        Qkv,
        Attend,
        Project,
        OUTPUT,
        (),
        (),
        RmsNorm<NormW, NormE, NormP, NormG, NORM_EPS, NormRot>,
        RmsNorm<NormW, NormE, NormP, NormG, NORM_EPS, NormRot>,
    >
where
    Qkv: for<'x> Module<&'x I, Output = (Q, K, V)>,
    RmsNorm<NormW, NormE, NormP, NormG, NORM_EPS, NormRot>:
        for<'x> Module<&'x Q, Output = NQ> + for<'x> Module<&'x K, Output = NK>,
    Attend: for<'b> Module<(&'b NQ, &'b NK, &'b V, ReadOperand), Output = Y>,
    Project: for<'x> Module<&'x Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, (_, (), read)): (&I, &'e (Ids, (), ReadOperand)),
    ) -> Z {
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
    I,
    Ids: Copy,
    ReadOperand: Copy,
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
> Module<(&I, &'e (Ids, (), ReadOperand))> for Attention<Qkv, Attend, Project, OUTPUT, Position>
where
    Qkv: for<'x> Module<&'x I, Output = (Q, K, V)>,
    Position: Module<((Q, K), Ids), Output = (RQ, RK)>,
    Attend: for<'b> Module<(&'b RQ, &'b RK, &'b V, ReadOperand), Output = Y>,
    Project: for<'x> Module<&'x Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, (positions, (), read)): (&I, &'e (Ids, (), ReadOperand)),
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
    I,
    Ids,
    ReadOperand,
    Q,
    K,
    RQ,
    Y,
    Z,
    Heads: AxisName,
    Head: AxisName,
    D: MaterializableScalar,
    P: M,
    Qkv,
    Position,
    Attend,
    Project,
>
    Module<(
        &'x I,
        &'e (Ids, HbmTensor<i32, P, m![1]>, ReadOperand),
        &'s mut &'b mut Blocks<Heads, Head, Block, D, P>,
    )> for Attention<Qkv, Attend, Project, "o_proj", Position>
where
    Qkv: Module<&'x I, Output = (Q, K, HbmTensor<D, P, m![Heads, Head]>)>,
    Position: Module<((Q, K), &'e Ids), Output = (RQ, HbmTensor<D, P, m![Heads, Head]>)>,
    Attend: for<'a> Module<
            (
                &'a RQ,
                &'a Blocks<Heads, Head, Block, D, P>,
                &'e ReadOperand,
            ),
            Output = Y,
        >,
    Project: for<'a> Module<&'a Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, (positions, slot, read), cache): (
            &'x I,
            &'e (Ids, HbmTensor<i32, P, m![1]>, ReadOperand),
            &'s mut &'b mut Blocks<Heads, Head, Block, D, P>,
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
    I,
    Ids,
    ReadOperand,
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
    P: M,
    Qkv,
    Position,
    Attend,
    Project,
    NormW: AxisName,
    NormE,
    NormP: M,
    NormG,
    const NORM_EPS: usize,
    NormRot,
>
    Module<(
        &'x I,
        &'e (Ids, HbmTensor<i32, P, m![1]>, ReadOperand),
        &'s mut &'b mut Blocks<Heads, Head, Block, D, P>,
    )>
    for Attention<
        Qkv,
        Attend,
        Project,
        "o_proj",
        Position,
        (),
        RmsNorm<NormW, NormE, NormP, NormG, NORM_EPS, NormRot>,
        RmsNorm<NormW, NormE, NormP, NormG, NORM_EPS, NormRot>,
    >
where
    Qkv: Module<&'x I, Output = (Q, K, HbmTensor<D, P, m![Heads, Head]>)>,
    RmsNorm<NormW, NormE, NormP, NormG, NORM_EPS, NormRot>:
        for<'a> Module<&'a Q, Output = NQ> + for<'a> Module<&'a K, Output = NK>,
    Position: Module<((NQ, NK), &'e Ids), Output = (RQ, HbmTensor<D, P, m![Heads, Head]>)>,
    Attend: for<'a> Module<
            (
                &'a RQ,
                &'a Blocks<Heads, Head, Block, D, P>,
                &'e ReadOperand,
            ),
            Output = Y,
        >,
    Project: for<'a> Module<&'a Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, (positions, slot, read), cache): (
            &'x I,
            &'e (Ids, HbmTensor<i32, P, m![1]>, ReadOperand),
            &'s mut &'b mut Blocks<Heads, Head, Block, D, P>,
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
impl<'x, 'e, 's, 'b, I, Ids, W, ReadOperand, C, Q, K, V, Y, Z, Qkv, Write, Attend, Project>
    Module<(&'x I, &'e (Ids, W, ReadOperand), &'s mut &'b mut C)>
    for Attention<Qkv, Attend, Project, "o_proj", (), Write>
where
    Qkv: Module<(&'x I, &'e Ids), Output = (Q, K, V)>,
    Write: for<'w, 'k> Module<(&'w mut C, &'e W, (&'k K, &'k V)), Output = ()>,
    Attend: for<'a> Module<(&'a Q, &'a C, &'e ReadOperand), Output = Y>,
    Project: for<'a> Module<&'a Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, (positions, write, read), cache): (
            &'x I,
            &'e (Ids, W, ReadOperand),
            &'s mut &'b mut C,
        ),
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
    I,
    Ids,
    Q,
    K,
    RQ,
    RK,
    Y,
    Z,
    Width: AxisName,
    R: AxisName,
    D: MaterializableScalar,
    Offset: Borrow<Offsets<R, P>>,
    L: Borrow<Length<P>>,
    ReadOperand,
    P: M + 'static,
    Qkv,
    Position,
    Attend,
    Project,
>
    Module<(
        &'x I,
        (&'e Ids, ()),
        &'s mut (
            &'b mut table::KeyValue<RowStorage<Width, D, P>>,
            &'c (Offset, L),
            &'c ReadOperand,
        ),
    )> for Attention<Qkv, Attend, Project, "o_proj", Position>
where
    Qkv: Module<&'x I, Output = (Q, K, HbmTensor<D, P, m![R, Width]>)>,
    Position: Module<((Q, K), &'e Ids), Output = (RQ, RK)>,
    RK: Borrow<HbmTensor<D, P, m![R, Width]>>,
    Attend: for<'a> Module<
            (
                &'a RQ,
                &'a table::KeyValue<RowStorage<Width, D, P>>,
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
            &'x I,
            (&'e Ids, ()),
            &'s mut (
                &'b mut table::KeyValue<RowStorage<Width, D, P>>,
                &'c (Offset, L),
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
    I,
    Ids,
    Mask,
    Q,
    Y,
    Z,
    Width: AxisName,
    R: AxisName,
    Count: AxisName,
    D: MaterializableScalar,
    Offset: Borrow<Offsets<R, P>>,
    L: Borrow<Length<P>>,
    P: M + 'static,
    Qkv,
    Attend,
    Project,
>
    Module<(
        &'x I,
        (&'e Ids, &'e Mask),
        &'s mut (
            &'b mut table::KeyValue<RowStorage<Width, D, P>>,
            &'c (Offset, L),
            &'c Offsets<Count, P>,
        ),
    )> for Attention<Qkv, Attend, Project>
where
    Qkv: Module<
            &'x I,
            Output = (
                Q,
                HbmTensor<D, P, m![R, Width]>,
                HbmTensor<D, P, m![R, Width]>,
            ),
        >,
    Attend: for<'a> Module<
            (
                &'a Q,
                &'a HbmTensor<D, P, m![Count, Width]>,
                &'a HbmTensor<D, P, m![Count, Width]>,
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
            &'x I,
            (&'e Ids, &'e Mask),
            &'s mut (
                &'b mut table::KeyValue<RowStorage<Width, D, P>>,
                &'c (Offset, L),
                &'c Offsets<Count, P>,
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
    I,
    Ids,
    Mask,
    Q,
    K,
    RQ,
    Y,
    Z,
    Width: AxisName,
    R: AxisName,
    Count: AxisName,
    D: MaterializableScalar,
    Offset: Borrow<Offsets<R, P>>,
    L: Borrow<Length<P>>,
    P: M + 'static,
    Qkv,
    Position,
    Attend,
    Project,
>
    Module<(
        &'x I,
        (&'e Ids, &'e Mask),
        &'s mut (
            &'b mut table::KeyValue<RowStorage<Width, D, P>>,
            &'c (Offset, L),
            &'c Offsets<Count, P>,
        ),
    )> for Attention<Qkv, Attend, Project, "o_proj", Position>
where
    Qkv: Module<&'x I, Output = (Q, K, HbmTensor<D, P, m![R, Width]>)>,
    Position: Module<((Q, K), &'e Ids), Output = (RQ, HbmTensor<D, P, m![R, Width]>)>,
    Attend: for<'a> Module<
            (
                &'a RQ,
                &'a HbmTensor<D, P, m![Count, Width]>,
                &'a HbmTensor<D, P, m![Count, Width]>,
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
            &'x I,
            (&'e Ids, &'e Mask),
            &'s mut (
                &'b mut table::KeyValue<RowStorage<Width, D, P>>,
                &'c (Offset, L),
                &'c Offsets<Count, P>,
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
    I,
    Source,
    ReadOperand: Copy,
    Q,
    Y,
    Z,
    Width: AxisName,
    R: AxisName,
    D: MaterializableScalar,
    P: M + 'static,
    Qkv,
    KvProj,
    Attend,
    Project,
>
    Module<(
        &'x I,
        (ReadOperand, &'e Source),
        &'s mut &'b mut Access<Width, R, D, P>,
    )> for Attention<Qkv, Attend, Project, "o_proj", (), KvProj>
where
    Qkv: Module<&'x I, Output = Q>,
    KvProj:
        Module<&'e Source, Output = (HbmTensor<D, P, m![R, Width]>, HbmTensor<D, P, m![R, Width]>)>,
    Attend: for<'a> Module<
            (
                &'a Q,
                &'a HbmTensor<D, P, m![R, Width]>,
                &'a HbmTensor<D, P, m![R, Width]>,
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
            &'x I,
            (ReadOperand, &'e Source),
            &'s mut &'b mut Access<Width, R, D, P>,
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
    I,
    ReadOperand: Copy,
    Q,
    Y,
    Z,
    Width: AxisName,
    R: AxisName,
    D: MaterializableScalar,
    P: M + 'static,
    Qkv,
    KvProj,
    Attend,
    Project,
>
    Module<(
        &'x I,
        (ReadOperand, ()),
        &'s mut &'b mut Access<Width, R, D, P>,
    )> for Attention<Qkv, Attend, Project, "o_proj", (), KvProj>
where
    Qkv: Module<&'x I, Output = Q>,
    Attend: for<'a> Module<
            (
                &'a Q,
                &'a HbmTensor<D, P, m![R, Width]>,
                &'a HbmTensor<D, P, m![R, Width]>,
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
            &'x I,
            (ReadOperand, ()),
            &'s mut &'b mut Access<Width, R, D, P>,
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
impl<'x, 'e, 's, 'c, I, ReadOperand, D, K, V, Q, Y, Z, Qkv, KvProj, Attend, Project>
    Module<(&'x I, &'e ReadOperand, &'s mut (D, &'c (K, V)))>
    for Attention<Qkv, Attend, Project, "o_proj", (), KvProj>
where
    Qkv: Module<&'x I, Output = Q>,
    Attend: for<'a> Module<(&'a Q, &'c K, &'c V, &'s D), Output = Y>,
    Project: for<'a> Module<&'a Y, Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (input, _, (read, (keys, values))): (&'x I, &'e ReadOperand, &'s mut (D, &'c (K, V))),
    ) -> Z {
        let query = self.qkv.forward(&mut *device, input);
        let hidden = self
            .attend
            .forward(&mut *device, (&query, keys, values, &*read));
        self.o_proj.forward(device, &hidden)
    }
}

/// Token compressor producing shared compressed KV latents (ratio 2 with learned gate, or ratio 1).
#[derive(DeviceSend, Transfer)]
pub struct Compressor<Kv, Gate, Norm> {
    pub wkv: Kv,
    pub wgate: Gate,
    pub norm: Norm,
}

impl<X, K, Y, Kv, Norm> Module<&X> for Compressor<Kv, (), Norm>
where
    Kv: for<'x> Module<&'x X, Output = K>,
    Norm: for<'k> Module<&'k K, Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, input: &X) -> Self::Output {
        let kv = self.wkv.forward(&mut *device, input);
        self.norm.forward(device, &kv)
    }
}

impl<R: AxisName, Hidden: AxisName, Head: AxisName, C: M, Kv, Gate, Norm>
    Module<(
        &HbmTensor<bf16, C, m![R, Hidden]>,
        &HbmTensor<bf16, C, m![R, Hidden]>,
    )> for Compressor<Kv, Gate, Norm>
where
    Kv: for<'x> Module<
            &'x HbmTensor<f32, C, m![R, Hidden]>,
            Output = HbmTensor<f32, C, m![R, Head]>,
        >,
    Gate: for<'x> Module<
            &'x HbmTensor<f32, C, m![R, Hidden]>,
            Output = HbmTensor<f32, C, m![R, Head]>,
        >,
    Norm: for<'k> Module<
            &'k HbmTensor<bf16, C, m![R, Head]>,
            Output = HbmTensor<bf16, C, m![R, Head]>,
        >,
{
    type Output = HbmTensor<bf16, C, m![R, Head]>;

    fn forward(
        &self,
        device: &mut Device,
        (x0, x1): (
            &HbmTensor<bf16, C, m![R, Hidden]>,
            &HbmTensor<bf16, C, m![R, Hidden]>,
        ),
    ) -> Self::Output {
        const NEG_ONE: usize = (-1.0_f32).to_bits() as usize;
        let x0_f32: HbmTensor<f32, C, m![R, Hidden]> = elementwise::cast(&mut *device, x0);
        let x1_f32: HbmTensor<f32, C, m![R, Hidden]> = elementwise::cast(&mut *device, x1);
        let kv0 = self.wkv.forward(&mut *device, &x0_f32);
        let kv1 = self.wkv.forward(&mut *device, &x1_f32);
        let s0 = self.wgate.forward(&mut *device, &x0_f32);
        let s1 = self.wgate.forward(&mut *device, &x1_f32);

        let neg_s1 = elementwise::mul(&mut *device, (&s1, F32::<NEG_ONE>));
        let d01 = elementwise::add(&mut *device, (&s0, &neg_s1));
        let neg_s0 = elementwise::mul(&mut *device, (&s0, F32::<NEG_ONE>));
        let d10 = elementwise::add(&mut *device, (&s1, &neg_s0));

        let w0 = activation::sigmoid(&mut *device, &d01);
        let w1 = activation::sigmoid(&mut *device, &d10);
        let p0 = elementwise::mul(&mut *device, (&w0, &kv0));
        let p1 = elementwise::mul(&mut *device, (&w1, &kv1));
        let pooled_f32 = elementwise::add(&mut *device, (&p0, &p1));
        let pooled: HbmTensor<bf16, C, m![R, Head]> = elementwise::cast(&mut *device, &pooled_f32);
        self.norm.forward(device, &pooled)
    }
}

/// Sparse attention indexer producing top-k compressed KV indices and level-1 candidate blocks.
#[derive(DeviceSend, Transfer)]
pub struct Indexer<Query, Weights, Key, Norm> {
    pub wq_b: Query,
    pub weights_proj: Weights,
    pub wk: Key,
    pub k_norm: Norm,
}

impl<X, Qr, Q, W, Query, Weights> Module<(&X, &Qr)> for Indexer<Query, Weights, (), ()>
where
    Query: for<'a> Module<&'a Qr, Output = Q>,
    Weights: for<'a> Module<&'a X, Output = W>,
{
    type Output = (Q, W);

    fn forward(&self, device: &mut Device, (x, qr): (&X, &Qr)) -> Self::Output {
        let q = self.wq_b.forward(&mut *device, qr);
        let w = self.weights_proj.forward(device, x);
        (q, w)
    }
}

impl<X, Qr, L, Q, W, KRaw, K, Query, Weights, Key, Norm> Module<(&X, &Qr, &L)>
    for Indexer<Query, Weights, Key, Norm>
where
    Query: for<'a> Module<&'a Qr, Output = Q>,
    Weights: for<'a> Module<&'a X, Output = W>,
    Key: for<'a> Module<&'a L, Output = KRaw>,
    Norm: for<'a> Module<&'a KRaw, Output = K>,
{
    type Output = (Q, W, K);

    fn forward(&self, device: &mut Device, (x, qr, latent): (&X, &Qr, &L)) -> Self::Output {
        let q = self.wq_b.forward(&mut *device, qr);
        let w = self.weights_proj.forward(&mut *device, x);
        let k_raw = self.wk.forward(&mut *device, latent);
        let k = self.k_norm.forward(device, &k_raw);
        (q, w, k)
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
