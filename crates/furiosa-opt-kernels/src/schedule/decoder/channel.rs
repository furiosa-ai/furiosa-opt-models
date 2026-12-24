//! The channel-scaled Llama front and MLP in the decoder's attention-to-attention schedule.
//! QKV consumes one shared activation operand; native down panels retain the 32-feature tail.

use super::{Decoder, Tokenwise};
use crate::Begin;
use crate::Module;
use crate::models::decoder::attention::{
    Geometry, Head, KvHeads,
    llama::fp8,
    qwen3::{self, QueryHeads},
};
use crate::models::decoder::form::TokenScaled;
use crate::models::decoder::launch;
use crate::modules::attention::{Attention, Positioned, Projection};
use crate::modules::language::{self, Backbone, Call};
use crate::modules::transformer::PreNorm;
use crate::ops::attention::full::paged::Retained;
use crate::ops::describe::{ComputeUnit, Describe, MethodSpec, OpDesc, Param};
use crate::ops::embedding;
use crate::ops::linear::query::{
    self, Tile,
    fp8::channel as qkv,
    group::{Group, TilePair, Tiles},
    launch::Normalized,
};
use crate::ops::normalization::span::{Owned, Span, Stage};
use crate::ops::rotary::{self, group};
use crate::ops::swiglu::spans::fp8::channel as mlp;
use crate::schedule::{self, Eval, Handle, Quote, Range, ScheduleIr, Sequencer};
use crate::tensor::cache::{self, Blocks};
use crate::tensor::describe::{Alloc, SingleTensor, TensorDesc, ValueType};
use crate::tensor::live::Live;
use crate::tensor::live::{Fill, Spill};
use crate::tensor::memory::Hbm;
use crate::tensor::scaled::FormatKind;
use core::{marker::PhantomData, task::Poll};
use furiosa_opt_std::prelude::*;

type S = fp8::Size;
type Width = super::Width<S>;
type Queries = <S as Geometry>::Queries;
type Intermediate = <S as Geometry>::Intermediate;
type Capacity = super::Capacity<S>;
type Layer = super::Catalog<TokenScaled, S>;
type Rows = super::Rows<S>;
struct Stored {
    queries: super::QueryRows<S>,
    retained: (super::KeyRows<S>, super::KeyRows<S>),
}
struct Places {
    stored: Stored,
    attended: super::Attended<S>,
    residual: Rows,
}

impl Places {
    fn new() -> Self {
        Self {
            stored: Stored {
                queries: HbmTensor::new(),
                retained: (HbmTensor::new(), HbmTensor::new()),
            },
            attended: super::Attended(HbmTensor::new()),
            residual: Rows::new(),
        }
    }
}

impl TensorDesc for Places {
    fn describe() -> ValueType {
        ValueType::Opaque {
            rust_type: "ChannelPlaces".to_owned(),
        }
    }
}

impl SingleTensor for Places {}

impl Alloc for Places {
    fn alloc() -> Self {
        Self::new()
    }
}

#[repr(transparent)]
struct Landing<T>(T);

impl<T> TensorDesc for Landing<T> {
    fn describe() -> ValueType {
        ValueType::Opaque {
            rust_type: "ChannelOutputLanding".to_owned(),
        }
    }
}

impl<T> SingleTensor for Landing<T> {}

#[repr(transparent)]
struct Ready<T>(T);

impl<T> TensorDesc for Ready<T> {
    fn describe() -> ValueType {
        ValueType::Opaque {
            rust_type: "ChannelAttentionReady".to_owned(),
        }
    }
}

impl<T> SingleTensor for Ready<T> {}

#[repr(transparent)]
struct TileRows(super::RowTile<S>);

impl TensorDesc for TileRows {
    fn describe() -> ValueType {
        Owned::<Width, Span>::describe()
    }
}

impl SingleTensor for TileRows {}
type FinalNorm = super::FinalNorm<S>;
#[derive(Clone, Copy)]
struct Launched<'c, 'a> {
    call: super::Launched<'c, 'a, S>,
    live: Live<(), Capacity>,
}
impl<'c, 'a> core::ops::Deref for Launched<'c, 'a> {
    type Target = super::Launched<'c, 'a, S>;
    fn deref(&self) -> &Self::Target {
        &self.call
    }
}
type Projecting = crate::ops::linear::output::fp8::Landed<Width, Queries, Span, f32, bf16>;
type FullPanel = mlp::FullPanel<Width>;
type RawRow = crate::ops::attention::full::paged::SingleRow<Queries>;
type AttentionReady = (FullPanel, RawRow);
type Output<'p> = super::Output<'p, S, Projecting>;

struct Front {
    gain:
        <Stage as Module<&'static <S as Geometry>::Norm<Width, crate::tensor::memory::Hbm>>>::Output,
    value: qkv::Prepared<Width, KvHeads, Head>,
    key: qkv::Prepared<Width, KvHeads, Head>,
    query: qkv::Prepared<Width, QueryHeads<S>, Head>,
}
struct Staged {
    product: mlp::Staging<Intermediate, Span>,
    second: FullPanel,
    attended: Live<Owned<Width, Span>, Capacity>,
}

fn front<const SPLIT_QUERY: bool>(device: &mut Device, layer: &Layer) -> Front {
    let PreNorm {
        input_layernorm: norm,
        self_attn: attention,
        ..
    } = layer;
    let Projection { query, key, value } = &attention.qkv.projection.projection;
    let value = qkv::prepare(device, &value.0.weight);
    let key = qkv::prepare(device, &key.0.weight);
    let query = qkv::prepare_weight::<_, _, _, SPLIT_QUERY>(device, &query.0.weight);
    let gain = Module::forward(&Stage, device, norm);
    Front {
        gain,
        value,
        key,
        query,
    }
}

fn short_decode(call: Launched<'_, '_>) -> bool {
    call.live.rows() <= 8 && call.context.0.read.items().rows() == call.live.rows()
}

/// Rotate Q immediately, spill it between K and V, then rotate and spill K with V.
fn store_period<G: Group>(
    device: &mut Device,
    positions: &rotary::Rotary<Head>,
    coefficients: &rotary::SplitHalf<
        Head,
        group::Coefficients<
            query::Cluster<QueryHeads<S>>,
            query::QuerySlices<G, QueryHeads<S>>,
            rotary::Row<Head>,
        >,
    >,
    stored: &mut Stored,
    start: usize,
    q: query::Queries<G, QueryHeads<S>, Head>,
    project_key: impl FnOnce(&mut Device) -> query::Pairs<G, KvHeads, Head>,
    project_value: impl FnOnce(&mut Device) -> query::Pairs<G, KvHeads, Head>,
) {
    let qr = Module::forward(&group::Stage, device, coefficients);
    let q = Module::forward(positions, device, (&q, &qr));
    let k = project_key(device);
    stored.queries.spill(device, &q, start);
    let v = project_value(device);
    let kr = Module::forward(
        &group::Stage,
        device,
        (coefficients, PhantomData::<KvHeads>),
    );
    let k = Module::forward(positions, device, (&k, &kr));
    stored.retained.spill(device, (&k, &v), start);
}

fn start(
    device: &mut Device,
    call: Launched<'_, '_>,
    layer: &Layer,
    front: Front,
    rows: Live<Owned<Width, Span>, Capacity>,
    (stored, residual): (&mut Stored, &mut Rows),
    projecting: &mut Projecting,
) {
    let PreNorm {
        self_attn: attention,
        ..
    } = layer;
    let Attention {
        qkv: Positioned { positions, .. },
        output,
        ..
    } = attention;
    let tile = rows.with(());
    let normalized = front.gain.normalize_span(device, &rows, short_decode(call));
    let mut home = Normalized::<Width, Capacity>::new();
    if tile.rows() > 8 && tile.rows() <= 64 {
        query::launch::spill_half_wave(device, &mut home, normalized.value(), tile.start());
    } else {
        home.spill(device, normalized.value(), (tile, tile.rows()));
    }
    let rotation = &call.context.0.positions;
    let last_span = tile.start() + tile.rows() == call.live.rows();
    let single = tile.count::<Tile>() % 2 != 0;
    let pairs = tile.count::<Tile>() / 2;
    if pairs > 0 {
        let staged = qkv::Staged::new(device, &home, tile.start() + tile.rows());
        let first = tile.start() / 256;
        let mut project_pair = |device: &mut Device,
                                pair: usize,
                                current: &qkv::Period<Width, TilePair>,
                                prepared: Option<(_, _)>| {
            let at = tile.tile::<<TilePair as Group>::Period>(pair);
            let coefficients = Module::forward(
                &group::ToDm::<TilePair, QueryHeads<S>>(PhantomData),
                device,
                (rotation, first + pair),
            );
            if !single && pair + 1 == pairs {
                super::rows::store::<S>(device, rows.value(), residual, tile);
            }
            let (operand, row) = match prepared {
                Some((operand, row)) => (operand, Some(row)),
                None => (current.fill(device), None),
            };
            let channels = current.channels(device, &front.query);
            if last_span && !single && pair + 1 == pairs {
                output.forward(device, &mut *projecting);
            }
            let q: query::Queries<TilePair, QueryHeads<S>, Head> =
                current.project_ready_with_row(device, &front.query, &operand, channels, row);
            store_period::<TilePair>(
                device,
                positions,
                &coefficients,
                stored,
                at.start(),
                q,
                |device| current.project(device, &front.key, &operand),
                |device| current.project(device, &front.value, &operand),
            );
        };
        let current = staged.pair(device, first);
        // A span contains at most two 256-row pairs.
        if pairs == 2 {
            let next = staged.pair(device, first + 1);
            project_pair(device, 0, &current, None);
            let prepared = (next.fill(device), next.token_scale(device));
            project_pair(device, 1, &next, Some(prepared));
        } else {
            project_pair(device, 0, &current, None);
        }
    }
    if single {
        let at = tile.tile::<Tile>(2 * pairs);
        let groups = at.rows().div_ceil(8);
        let input = Module::forward(
            &query::fp8::ToDm::<Tiles<1>>(PhantomData),
            device,
            (&home, (at.start(), Tile::SIZE), groups),
        );
        let coefficients = Module::forward(
            &group::ToDm::<Tiles<1>, QueryHeads<S>>(PhantomData),
            device,
            (rotation, at.start() / Tile::SIZE),
        );
        super::rows::store::<S>(device, rows.value(), residual, tile);
        let period = qkv::Period::quantize(device, &input, groups);
        let operand = period.fill(device);
        let early = last_span && short_decode(call);
        let mut key_channels = DmTensor::new();
        let q: query::Queries<Tiles<1>, QueryHeads<S>, Head> =
            period.project_with_prefetch(device, &front.query, &operand, |device| {
                if last_span {
                    if early {
                        key_channels = period.channels(device, &front.key);
                    }
                    output.forward(device, &mut *projecting);
                }
            });
        store_period::<Tiles<1>>(
            device,
            positions,
            &coefficients,
            stored,
            at.start(),
            q,
            |device| {
                if !early {
                    key_channels = period.channels(device, &front.key);
                }
                period.project_ready(device, &front.key, &operand, key_channels)
            },
            |device| period.project(device, &front.value, &operand),
        );
    }
}

/// A tile through `layer` from its attention to its MLP's second step, given a tile of its
/// attention output, the `attended` rows and the `landed` output projection, and `input` of its
/// input rows: the output projection, the attention residual and the MLP's first step on its norm.
fn end(
    device: &mut Device,
    call: Launched<'_, '_>,
    layer: &Layer,
    (attended, landed): Output<'_>,
    residual: &Rows,
    resident: &RawRow,
) -> Staged {
    let PreNorm {
        self_attn: attention,
        attention_add: sum,
        post_attention_layernorm: norm,
        mlp,
        ..
    } = layer;
    let Attention { output, .. } = attention;
    let (gate_up, down) = mlp.parts();
    let tile = attended.with(());
    let gain = Module::forward(&Stage, &mut *device, norm);
    let decode = call.context.0.read.items().rows() == call.live.rows();
    let (input, ahead, projected) = if decode {
        output.0.decode_span(
            device,
            landed,
            &attended.value().0,
            tile,
            resident,
            call.live.rows() == 1 && call.context.0.read.single_wide(),
            |device| tile.with(super::rows::load::<S>(device, residual, tile)),
            |device| gate_up.forward(device, Begin(())),
        )
    } else {
        let input = output
            .0
            .begin_span(device, landed, &attended.value().0, tile, |device| {
                tile.with(super::rows::load::<S>(device, residual, tile))
            });
        let mut step =
            |device: &mut Device| output.forward(device, (&mut *landed, &attended.value().0, tile));
        let ahead = gate_up.forward(&mut *device, Begin(()));
        let _ = step(&mut *device);
        let projected = match step(&mut *device) {
            Poll::Ready(rows) => rows,
            Poll::Pending => Owned::new(),
        };
        (input, ahead, projected)
    };
    let projected = tile.with(projected);
    let attended = sum.forward(&mut *device, (&input, &projected));
    let normalized = gain.normalize_span(device, &attended, short_decode(call));
    let rows = tile.with(normalized.value());
    let (projected, second) = mlp::gate_up(device, gate_up, ahead, rows, |device| {
        mlp::down::<_, _, 64>(device, down, 1)
    });
    // Pure item launches retain product scales in DM at any span size. The MLP also
    // retains them for spans of at most 256 rows, including prompt and mixed launches.
    let staged = down.forward(&mut *device, Begin((tile.with(projected), decode)));
    Staged {
        product: staged,
        second,
        attended,
    }
}

/// A `staged` tile through the second step of `layer`'s MLP, the down projection, and the MLP
/// residual; the rows.
fn update<F>(
    device: &mut Device,
    layer: &Layer,
    staged: Staged,
    first: &FullPanel,
    front: (
        impl FnOnce(&mut Device) -> F,
        impl FnOnce(&mut Device, &mut F),
    ),
) -> (Live<Owned<Width, Span>, Capacity>, F) {
    let PreNorm {
        mlp, mlp_add: sum, ..
    } = layer;
    let (_, down) = mlp.parts();
    let Staged {
        product,
        second,
        attended,
    } = staged;
    let tile = attended.with(());
    let (fed, front) = mlp::project_down(device, down, (tile.with(product), first, second), front);
    (sum.forward(device, (&attended, &tile.with(fed))), front)
}

/// A tile of the embedded rows through the first layer up to its attention's store; the tile's
/// rows, the first layer's input.
impl<'l, 'c, 'a, 's>
    Module<(
        Live<(), Capacity>,
        Launched<'c, 'a>,
        (&'s mut Stored, &'s mut Rows, &'s mut Projecting),
    )> for Tokenwise<&'l Rows, &'l Layer>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (tile, call, (stored, residual, projecting)): (
            Live<(), Capacity>,
            Launched<'c, 'a>,
            (&'s mut Stored, &'s mut Rows, &'s mut Projecting),
        ),
    ) -> Self::Output {
        let Self(embedded, layer) = *self;
        let front = front::<false>(device, layer);
        let rows = tile.with(embedded.fill(&mut *device, tile));
        start(
            device,
            call,
            layer,
            front,
            rows,
            (stored, residual),
            projecting,
        )
    }
}

/// A tile through a layer from its attention and the next layer up to its attention's store; the
/// next layer's input rows. The next layer's front lands while this one's MLP projects.
impl<'l, 'c, 'a, 'p, 's>
    Module<(
        (Output<'p>, &'s mut Rows),
        Launched<'c, 'a>,
        (&'s mut Stored, &'s AttentionReady),
    )> for Tokenwise<&'l Layer, &'l Layer>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        ((attended, input), call, (stored, first)): (
            (Output<'p>, &'s mut Rows),
            Launched<'c, 'a>,
            (&'s mut Stored, &'s AttentionReady),
        ),
    ) -> Self::Output {
        let Self(layer, next) = *self;
        let (attended, projecting) = attended;
        let staged = end(
            device,
            call,
            layer,
            (attended, &mut *projecting),
            input,
            &first.1,
        );
        let PreNorm {
            self_attn: attention,
            ..
        } = next;
        let query = &attention.qkv.projection.projection.query.0.weight;
        let (rows, front) = update(
            device,
            layer,
            staged,
            &first.0,
            (
                |device| front::<true>(device, next),
                |device, front| qkv::finish_query(device, query, &mut front.query),
            ),
        );
        start(device, call, next, front, rows, (stored, input), projecting)
    }
}

/// A tile through the last layer from its attention and the final norm; the head's rows.
impl<'l, 'c, 'a, 'p, 's> Module<((Output<'p>, &'s Rows), Launched<'c, 'a>, &'s AttentionReady)>
    for Tokenwise<&'l Layer, &'l FinalNorm>
{
    type Output = Live<Owned<Width, Span>, Capacity>;

    fn forward(
        &self,
        device: &mut Device,
        ((attended, input), call, first): (
            (Output<'p>, &'s Rows),
            Launched<'c, 'a>,
            &'s AttentionReady,
        ),
    ) -> Self::Output {
        let Self(layer, norm) = *self;
        let staged = end(device, call, layer, attended, input, &first.1);
        let (rows, ()) = update(device, layer, staged, &first.0, (|_| (), |_, _| ()));
        norm.forward(device, &rows)
    }
}

trait Steps {
    type Landing;
    type Ready;

    fn embed(&self, device: &mut Device, embedded: &mut Rows);
    fn prepare(&self, device: &mut Device) -> Self::Landing;
    fn first(
        &self,
        device: &mut Device,
        span: usize,
        embedded: &Rows,
        places: &mut Places,
        projecting: &mut Self::Landing,
    );
    fn attend(
        &self,
        device: &mut Device,
        layer: usize,
        blocks: &mut Blocks<KvHeads, Head>,
        places: &mut Places,
    ) -> Self::Ready;
    fn transition(
        &self,
        device: &mut Device,
        layer: usize,
        span: usize,
        ready: &Self::Ready,
        places: &mut Places,
        projecting: &mut Self::Landing,
    );
    fn finish(
        &self,
        device: &mut Device,
        span: usize,
        ready: &Self::Ready,
        places: &Places,
        projecting: &mut Self::Landing,
    ) -> super::RowTile<S>;
    fn spill(&self, device: &mut Device, span: usize, rows: &super::RowTile<S>, head: &mut Rows);
    fn read_head(&self, device: &mut Device, head: &Rows, tokens: &mut launch::Tokens<S>);
}

struct Embed<'a, B>(&'a B);

impl<'e, B: Steps> Module<&mut &'e mut Rows> for Embed<'_, B> {
    type Output = ();

    fn forward(&self, device: &mut Device, embedded: &mut &'e mut Rows) {
        self.0.embed(device, embedded);
    }
}

impl<B: Steps> Describe<&mut &mut Rows> for Embed<'_, B> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Embedding",
            params: vec![Param::axis::<Width>(), Param::axis::<Capacity>()],
            method: MethodSpec::Tdma,
        }
    }
}

struct Prepare<'a, B>(&'a B);

impl<B: Steps> Module<()> for Prepare<'_, B> {
    type Output = Landing<B::Landing>;

    fn forward(&self, device: &mut Device, (): ()) -> Self::Output {
        Landing(self.0.prepare(device))
    }
}

impl<B: Steps> Describe<()> for Prepare<'_, B> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "PrepareOutput",
            params: vec![
                Param::axis::<Width>(),
                Param::Format {
                    format: FormatKind::Fp8Channel,
                },
            ],
            method: MethodSpec::Tdma,
        }
    }
}

struct First<'a, B>(&'a B);

impl<'e, B: Steps> Module<(usize, &&'e mut Rows, &mut Places, &mut Landing<B::Landing>)>
    for First<'_, B>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (span, embedded, places, projecting): (
            usize,
            &&'e mut Rows,
            &mut Places,
            &mut Landing<B::Landing>,
        ),
    ) {
        self.0
            .first(device, span, embedded, places, &mut projecting.0);
    }
}

impl<B: Steps> Describe<(usize, &&mut Rows, &mut Places, &mut Landing<B::Landing>)>
    for First<'_, B>
{
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "TokenwiseFirst",
            params: vec![
                Param::axis::<Width>(),
                Param::axis::<Span>(),
                Param::Format {
                    format: FormatKind::Fp8Channel,
                },
            ],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

struct Attend<'a, B>(&'a B);

impl<'b, B: Steps> Module<(usize, &mut &'b mut Blocks<KvHeads, Head>, &mut Places)>
    for Attend<'_, B>
{
    type Output = Ready<B::Ready>;

    fn forward(
        &self,
        device: &mut Device,
        (layer, blocks, places): (usize, &mut &'b mut Blocks<KvHeads, Head>, &mut Places),
    ) -> Self::Output {
        Ready(self.0.attend(device, layer, blocks, places))
    }
}

impl<B: Steps> Describe<(usize, &mut &mut Blocks<KvHeads, Head>, &mut Places)> for Attend<'_, B> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "PagedAttend",
            params: vec![
                Param::axis::<KvHeads>(),
                Param::axis::<fp8::Groups>(),
                Param::axis::<Head>(),
            ],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

struct Transition<'a, B>(&'a B, usize);

impl<B: Steps>
    Module<(
        usize,
        &Ready<B::Ready>,
        &mut Places,
        &mut Landing<B::Landing>,
    )> for Transition<'_, B>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (span, ready, places, projecting): (
            usize,
            &Ready<B::Ready>,
            &mut Places,
            &mut Landing<B::Landing>,
        ),
    ) {
        self.0
            .transition(device, self.1, span, &ready.0, places, &mut projecting.0);
    }
}

impl<B: Steps>
    Describe<(
        usize,
        &Ready<B::Ready>,
        &mut Places,
        &mut Landing<B::Landing>,
    )> for Transition<'_, B>
{
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "TokenwiseLayer",
            params: vec![
                Param::axis::<Width>(),
                Param::axis::<Intermediate>(),
                Param::axis::<Span>(),
                Param::Format {
                    format: FormatKind::Fp8Channel,
                },
            ],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

struct Finish<'a, B>(&'a B);

impl<B: Steps> Module<(usize, &Ready<B::Ready>, &Places, &mut Landing<B::Landing>)>
    for Finish<'_, B>
{
    type Output = TileRows;

    fn forward(
        &self,
        device: &mut Device,
        (span, ready, places, projecting): (
            usize,
            &Ready<B::Ready>,
            &Places,
            &mut Landing<B::Landing>,
        ),
    ) -> Self::Output {
        TileRows(
            self.0
                .finish(device, span, &ready.0, places, &mut projecting.0),
        )
    }
}

impl<B: Steps> Describe<(usize, &Ready<B::Ready>, &Places, &mut Landing<B::Landing>)>
    for Finish<'_, B>
{
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "TokenwiseFinal",
            params: vec![
                Param::axis::<Width>(),
                Param::axis::<Intermediate>(),
                Param::axis::<Span>(),
                Param::Format {
                    format: FormatKind::Fp8Channel,
                },
            ],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

struct SpillHead<'a, B>(&'a B);

impl<B: Steps> Module<(usize, &TileRows, &mut Rows)> for SpillHead<'_, B> {
    type Output = ();

    fn forward(&self, device: &mut Device, (span, rows, head): (usize, &TileRows, &mut Rows)) {
        self.0.spill(device, span, &rows.0, head);
    }
}

impl<B: Steps> Describe<(usize, &TileRows, &mut Rows)> for SpillHead<'_, B> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Transfer",
            params: vec![Param::Tensor {
                tensor: Rows::describe(),
            }],
            method: MethodSpec::Tdma,
        }
    }
}

struct ReadHead<'a, B>(&'a B);

impl<'t, B: Steps> Module<(&Rows, &mut &'t mut launch::Tokens<S>)> for ReadHead<'_, B> {
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (head, tokens): (&Rows, &mut &'t mut launch::Tokens<S>),
    ) {
        self.0.read_head(device, head, tokens);
    }
}

impl<B: Steps> Describe<(&Rows, &mut &mut launch::Tokens<S>)> for ReadHead<'_, B> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "LmHead",
            params: vec![Param::axis::<Width>(), Param::axis::<fp8::Vocabulary>()],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

fn schedule<'t, Sx, B>(
    s: &mut Sx,
    steps: &B,
    layers: Range<schedule::Layer>,
    spans: Range<schedule::Row>,
    mut embedded: Handle<Sx, &mut Rows>,
    blocks: Handle<Sx, &mut Blocks<KvHeads, Head>>,
    mut tokens: Handle<Sx, &'t mut launch::Tokens<S>>,
) -> Handle<Sx, &'t mut launch::Tokens<S>>
where
    Sx: Sequencer,
    B: Steps,
{
    s.step(&Embed(steps), &mut embedded);
    let projecting = s.step(&Prepare(steps), ());
    let places = s.empty::<Places>();
    let (places, projecting) = s.fold(
        spans,
        (places, projecting),
        |s, span, (mut places, mut projecting)| {
            s.step(
                &First(steps),
                (span, &embedded, &mut places, &mut projecting),
            );
            (places, projecting)
        },
    );
    let prefix = Range {
        start: layers.start,
        end: layers.end - 1,
    };
    let (mut blocks, mut places, projecting) = s.fold(
        prefix,
        (blocks, places, projecting),
        |s, layer, (mut blocks, mut places, projecting)| {
            let ready = s.step(&Attend(steps), (layer, &mut blocks, &mut places));
            let (places, projecting) = s.fold(
                spans,
                (places, projecting),
                |s, span, (mut places, mut projecting)| {
                    s.step(
                        &Transition(steps, layer.value()),
                        (span, &ready, &mut places, &mut projecting),
                    );
                    (places, projecting)
                },
            );
            (blocks, places, projecting)
        },
    );
    let ready = s.step(&Attend(steps), (layers.end - 1, &mut blocks, &mut places));
    let head = s.empty::<Rows>();
    let (head, _) = s.fold(
        spans,
        (head, projecting),
        |s, span, (mut head, mut projecting)| {
            let rows = s.step(&Finish(steps), (span, &ready, &places, &mut projecting));
            s.step(&SpillHead(steps), (span, &rows, &mut head));
            (head, projecting)
        },
    );
    s.step(&ReadHead(steps), (&head, &mut tokens));
    tokens
}

struct QuoteSteps;

impl Steps for QuoteSteps {
    type Landing = ();
    type Ready = ();

    fn embed(&self, _: &mut Device, _: &mut Rows) {
        unreachable!("quote never executes device modules")
    }

    fn prepare(&self, _: &mut Device) {
        unreachable!("quote never executes device modules")
    }

    fn first(&self, _: &mut Device, _: usize, _: &Rows, _: &mut Places, _: &mut ()) {
        unreachable!("quote never executes device modules")
    }

    fn attend(&self, _: &mut Device, _: usize, _: &mut Blocks<KvHeads, Head>, _: &mut Places) {
        unreachable!("quote never executes device modules")
    }

    fn transition(&self, _: &mut Device, _: usize, _: usize, _: &(), _: &mut Places, _: &mut ()) {
        unreachable!("quote never executes device modules")
    }

    fn finish(
        &self,
        _: &mut Device,
        _: usize,
        _: &(),
        _: &Places,
        _: &mut (),
    ) -> super::RowTile<S> {
        unreachable!("quote never executes device modules")
    }

    fn spill(&self, _: &mut Device, _: usize, _: &super::RowTile<S>, _: &mut Rows) {
        unreachable!("quote never executes device modules")
    }

    fn read_head(&self, _: &mut Device, _: &Rows, _: &mut launch::Tokens<S>) {
        unreachable!("quote never executes device modules")
    }
}

impl Decoder<launch::Model<S, TokenScaled>> {
    pub fn quote(family: impl Into<String>) -> ScheduleIr {
        let mut quote = Quote::new(family, 1);
        let embedded = quote.input::<&mut Rows>();
        let blocks = quote.input::<&mut Blocks<KvHeads, Head>>();
        let tokens = quote.input::<&mut launch::Tokens<S>>();
        let out = schedule(
            &mut quote,
            &QuoteSteps,
            Range::<schedule::Layer>::new(<S as Geometry>::LAYERS),
            Range::<schedule::Row>::symbolic(),
            embedded,
            blocks,
            tokens,
        );
        quote.finish(out)
    }
}

struct ChannelSteps<'m, 'c, 'a> {
    causal: &'m launch::Model<S, TokenScaled>,
    call: Launched<'c, 'a>,
    live: Live<(), Capacity>,
    range: usize,
}

impl ChannelSteps<'_, '_, '_> {
    fn slice(&self, index: usize) -> Layer {
        const LAYERS: usize = <S as Geometry>::LAYERS;
        qwen3::layer::<S, TokenScaled, bf16, Hbm, Width, { <S as Geometry>::EPSILON }, LAYERS>(
            &self.causal.model.body.body.body.layers,
            index,
        )
    }
}

impl Steps for ChannelSteps<'_, '_, '_> {
    type Landing = Projecting;
    type Ready = AttentionReady;

    fn embed(&self, device: &mut Device, embedded: &mut Rows) {
        let language::Normalized {
            body: Backbone { embedding, .. },
            ..
        } = &self.causal.model.body;
        let launch = embedding::Launch {
            ids: self.call.tokens,
            count: self.live,
            output: embedded,
        };
        Module::forward(&embedding.0, device, launch);
    }

    fn prepare(&self, device: &mut Device) -> Projecting {
        let PreNorm {
            self_attn: attention,
            ..
        } = self.slice(0);
        let empty = crate::ops::linear::output::fp8::channel::Stored::<Width, Queries>::empty();
        attention.output.forward(device, Begin(empty))
    }

    fn first(
        &self,
        device: &mut Device,
        span: usize,
        embedded: &Rows,
        places: &mut Places,
        projecting: &mut Projecting,
    ) {
        let first = self.slice(0);
        let tile = self.live.tile::<Span>(span);
        Tokenwise(embedded, &first).forward(
            device,
            (
                tile,
                self.call,
                (&mut places.stored, &mut places.residual, projecting),
            ),
        );
    }

    fn attend(
        &self,
        device: &mut Device,
        index: usize,
        blocks: &mut Blocks<KvHeads, Head>,
        places: &mut Places,
    ) -> AttentionReady {
        let layer = self.slice(index);
        let mut pool = cache::Layer {
            blocks,
            entry: index * self.range,
        };
        let PreNorm {
            self_attn: attention,
            mlp,
            ..
        } = &layer;
        let (_, down) = mlp.parts();
        let Attention {
            cache: stage,
            attend,
            ..
        } = attention;
        let context = &self.call.context.0;
        let operands = (&context.write, &context.read);
        let deferred = stage.forward(
            &mut *device,
            ((&places.stored.retained, operands, self.live), &mut pool),
        );
        let history = Retained {
            pool: pool.read(),
            key: &places.stored.retained.0,
            value: &places.stored.retained.1,
            read: &stage.read,
        };
        let rows = (&places.stored.queries, &history, &context.read);
        let mut panel = FullPanel::new();
        let boundary = (down, &mut panel);
        let rows = (rows.0, rows.1, rows.2, boundary, &mut places.attended.0);
        let output = if self.live.rows() == 1 && context.read.single_wide() {
            context
                .read
                .capture::<Queries, _, _, _, _>(device, attend, rows.0, rows.1, rows.3, rows.4)
        } else {
            attend.forward(&mut *device, rows);
            RawRow::new()
        };
        let rows = (deferred, &places.stored.retained, &context.write);
        stage.forward(&mut *device, (rows, &mut pool));
        (panel, output)
    }

    fn transition(
        &self,
        device: &mut Device,
        index: usize,
        span: usize,
        ready: &AttentionReady,
        places: &mut Places,
        projecting: &mut Projecting,
    ) {
        let (layer, next) = (self.slice(index), self.slice(index + 1));
        let tile = self.live.tile::<Span>(span);
        let Places {
            stored,
            attended,
            residual,
        } = places;
        Tokenwise(&layer, &next).forward(
            device,
            (
                ((tile.with(&*attended), projecting), residual),
                self.call,
                (stored, ready),
            ),
        );
    }

    fn finish(
        &self,
        device: &mut Device,
        span: usize,
        ready: &AttentionReady,
        places: &Places,
        projecting: &mut Projecting,
    ) -> super::RowTile<S> {
        let last = self.slice(<S as Geometry>::LAYERS - 1);
        let tile = self.live.tile::<Span>(span);
        Tokenwise(&last, &self.causal.model.body.norm).forward(
            device,
            (
                ((tile.with(&places.attended), projecting), &places.residual),
                self.call,
                ready,
            ),
        )
    }

    fn spill(&self, device: &mut Device, span: usize, rows: &super::RowTile<S>, head: &mut Rows) {
        let tile = self.live.tile::<Span>(span);
        head.spill(device, rows.value(), tile);
    }

    fn read_head(&self, device: &mut Device, head: &Rows, tokens: &mut launch::Tokens<S>) {
        self.causal
            .lm_head
            .read_gathered(device, head, self.call.context.1, tokens);
    }
}

/// A launch's rows through the catalog tree's leaves in the family's order: embedded, the first
/// layer's stores over every tile, then each layer attended and, tile by tile, its work up to the
/// next layer's store or the head, from whose rows the selected rows' tokens are read.
impl<'m, 'i, 'a, 's, 'b>
    Module<(
        &'i mut launch::Input<'a, S>,
        launch::State<'s, S, launch::Stack<'b, [launch::Layer; fp8::DEPTH]>>,
    )> for Decoder<&'m launch::Model<S, TokenScaled>>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, state): (
            &'i mut launch::Input<'a, S>,
            launch::State<'s, S, launch::Stack<'b, [launch::Layer; fp8::DEPTH]>>,
        ),
    ) {
        const LAYERS: usize = <S as Geometry>::LAYERS;
        let causal = self.0;
        let live = Live::<(), Capacity>::read(&input.count);
        let context = Module::forward(&causal.model.rotary_emb, device, (live, &mut input.cache));
        let call = Launched {
            call: Call {
                context: &context,
                tokens: &input.tokens,
            },
            live,
        };
        let (((embedded, (blocks, _)), ()), tokens) = state;
        let range = blocks.tokens.len() / LAYERS;
        let spans = live.count::<Span>();
        let steps = ChannelSteps {
            causal,
            call,
            live,
            range,
        };
        let mut eval = Eval::new(device);
        let _ = schedule(
            &mut eval,
            &steps,
            Range::<schedule::Layer>::new(LAYERS),
            Range::<schedule::Row>::new(spans),
            Eval::wrap(embedded),
            Eval::wrap(&mut **blocks),
            Eval::wrap(tokens),
        );
    }
}

/// Native channel-scaled FP8 Llama 3.1's launch runs its catalog model by the decoder family's loops.
impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut launch::Input<'a, S>,
        launch::State<'s, S, launch::Stack<'b, [launch::Layer; fp8::DEPTH]>>,
    )> for fp8::ForCausalLM
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, state): (
            &'i mut launch::Input<'a, S>,
            launch::State<'s, S, launch::Stack<'b, [launch::Layer; fp8::DEPTH]>>,
        ),
    ) {
        Decoder(&self.model).forward(device, (input, state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::Stmt;

    /// Quoting the channel-scaled Llama schedule emits valid v1 `ScheduleIr` with Layer/Row folds.
    #[test]
    fn quotes_channel_schedule() {
        let ir = Decoder::<launch::Model<S, TokenScaled>>::quote("llama::8B::fp8");
        assert_eq!(ir.schema_version, 1);
        assert_eq!(ir.family, "llama::8B::fp8");
        assert_eq!(ir.inputs.len(), 3);
        assert_eq!(ir.outputs.len(), 1);

        let has_layer_fold = ir
            .body
            .iter()
            .any(|s| matches!(s, Stmt::Fold { axis, .. } if axis == "Layer"));
        let row_folds = ir
            .body
            .iter()
            .filter(|s| matches!(s, Stmt::Fold { axis, .. } if axis == "Row"))
            .count();
        assert!(has_layer_fold);
        assert_eq!(row_folds, 2);

        let json = serde_json::to_string(&ir).expect("serialize ScheduleIr");
        let parsed: ScheduleIr = serde_json::from_str(&json).expect("deserialize ScheduleIr");
        assert_eq!(parsed, ir);
        assert!(json.contains("Fp8Channel"));
    }
}
