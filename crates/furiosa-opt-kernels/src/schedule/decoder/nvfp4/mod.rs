//! Llama's NVFP4 catalog tree in the original tiled decode order. QKV restoration is
//! overlapped with the preceding MLP, O weights with attention's last history transfer,
//! and the first MLP operands with O. The native cache stage writes fresh BF16 K/V
//! around the current layer's attention, using the same retained-row flow as Qwen FP8.
use crate::Module;
use crate::models::decoder::attention::{Head, KvHeads, llama::nvfp4::*};
use crate::models::decoder::launch;
use crate::modules::language::{Backbone, Call, Normalized};
use crate::modules::transformer::PreNorm;
use crate::ops::attention::full::paged::Retained;
use crate::ops::describe::{ComputeUnit, Describe, MethodSpec, OpDesc, Param};
use crate::ops::embedding;
use crate::ops::linear::nvfp4::tiled::{heads, mlp, output};
use crate::ops::normalization::{
    RmsNorm,
    span::{self, Span, Stage},
};
use crate::ops::pointwise::add::Add;
use crate::schedule::{self, Condition, Eval, Handle, Quote, Range, ScheduleIr, Sequencer};
use crate::tensor::cache;
use crate::tensor::describe::{Alloc, SingleTensor, TensorDesc, ValueType};
use crate::tensor::live::{Fill, Live, Spill};
use crate::tensor::parallel::Chip;
use crate::tensor::scaled::FormatKind;
use furiosa_opt_std::prelude::*;

mod prefetch;
type Capacity = launch::Capacity<Size>;
type Reach = <Size as crate::specialize::attention::Decode>::Reach;
type Slots = <Size as crate::specialize::attention::Decode>::Slots;
type Rows = super::Rows<Size>;
type KeyRows = HbmTensor<bf16, Chip, m![Reach, KvHeads, Head]>;
type AttendedRows = HbmTensor<bf16, Chip, m![Reach, KvHeads, Groups, Head]>;
type OutputWeight = output::Staged<QWidth, Hidden>;

struct Stored {
    query: HbmTensor<bf16, Chip, m![Reach, QWidth]>,
    retained: (KeyRows, KeyRows),
}

impl Stored {
    fn new() -> Self {
        Self {
            query: HbmTensor::new(),
            retained: (HbmTensor::new(), HbmTensor::new()),
        }
    }
}

impl TensorDesc for Stored {
    fn describe() -> ValueType {
        ValueType::Opaque {
            rust_type: "Nvfp4Stored".to_owned(),
        }
    }
}

impl SingleTensor for Stored {}

impl Alloc for Stored {
    fn alloc() -> Self {
        Self::new()
    }
}

struct Attended {
    rows: HbmTensor<bf16, Chip, m![Reach, QWidth]>,
    output_weight: OutputWeight,
}

struct NextTile {
    output: Live<span::Owned<Hidden, Span>, Capacity>,
    gain: prefetch::Norm,
    projection: prefetch::Projection,
}

#[repr(transparent)]
struct AttendedOut<T>(T);

impl<T> TensorDesc for AttendedOut<T> {
    fn describe() -> ValueType {
        HbmTensor::<bf16, Chip, m![Reach, QWidth]>::describe()
    }
}

impl<T> SingleTensor for AttendedOut<T> {}

#[repr(transparent)]
struct NextOut<T>(T);

impl<T> TensorDesc for NextOut<T> {
    fn describe() -> ValueType {
        span::Owned::<Hidden, Span>::describe()
    }
}

impl<T> SingleTensor for NextOut<T> {}

trait Steps {
    const INVARIANT: bool;
    type Attended;
    type Next;

    fn embed(&self, device: &mut Device, hidden: &mut Rows);
    fn first(&self, device: &mut Device, span: usize, hidden: &Rows, stored: &mut Stored);
    fn attend(
        &self,
        device: &mut Device,
        layer: usize,
        blocks: &mut cache::Blocks<KvHeads, Head>,
        stored: &Stored,
    ) -> Self::Attended;
    fn mlp_tile(
        &self,
        device: &mut Device,
        layer: usize,
        span: usize,
        attended: &Self::Attended,
        hidden: &mut Rows,
    ) -> Self::Next;
    fn project_next(
        &self,
        device: &mut Device,
        layer: usize,
        span: usize,
        next: &Self::Next,
        stored: &mut Stored,
    );
    fn read_head(&self, device: &mut Device, hidden: &Rows, tokens: &mut launch::Tokens<Size>);
}

struct Embed<'a, B>(&'a B);

impl<'h, B: Steps> Module<&mut &'h mut Rows> for Embed<'_, B> {
    type Output = ();

    fn forward(&self, device: &mut Device, hidden: &mut &'h mut Rows) {
        self.0.embed(device, hidden);
    }
}

impl<B: Steps> Describe<&mut &mut Rows> for Embed<'_, B> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Embedding",
            params: vec![Param::axis::<Hidden>(), Param::axis::<Capacity>()],
            method: MethodSpec::Tdma,
        }
    }
}

struct First<'a, B>(&'a B);

impl<'h, B: Steps> Module<(usize, &&'h mut Rows, &mut Stored)> for First<'_, B> {
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (span, hidden, stored): (usize, &&'h mut Rows, &mut Stored),
    ) {
        self.0.first(device, span, hidden, stored);
    }
}

impl<B: Steps> Describe<(usize, &&mut Rows, &mut Stored)> for First<'_, B> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "QkvProject",
            params: vec![
                Param::axis::<Hidden>(),
                Param::axis::<QWidth>(),
                Param::axis::<Span>(),
                Param::Format {
                    format: FormatKind::NvFp4,
                },
                Param::Int {
                    value: usize::from(B::INVARIANT),
                },
            ],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

struct Attend<'a, B>(&'a B);

impl<'b, B: Steps> Module<(usize, &mut &'b mut cache::Blocks<KvHeads, Head>, &Stored)>
    for Attend<'_, B>
{
    type Output = AttendedOut<B::Attended>;

    fn forward(
        &self,
        device: &mut Device,
        (layer, blocks, stored): (usize, &mut &'b mut cache::Blocks<KvHeads, Head>, &Stored),
    ) -> Self::Output {
        AttendedOut(self.0.attend(device, layer, blocks, stored))
    }
}

impl<B: Steps> Describe<(usize, &mut &mut cache::Blocks<KvHeads, Head>, &Stored)>
    for Attend<'_, B>
{
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "PagedAttend",
            params: vec![
                Param::axis::<KvHeads>(),
                Param::axis::<Groups>(),
                Param::axis::<Head>(),
            ],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

struct MlpTile<'a, B>(&'a B, usize);

impl<'h, B: Steps> Module<(usize, &AttendedOut<B::Attended>, &mut &'h mut Rows)>
    for MlpTile<'_, B>
{
    type Output = NextOut<B::Next>;

    fn forward(
        &self,
        device: &mut Device,
        (span, attended, hidden): (usize, &AttendedOut<B::Attended>, &mut &'h mut Rows),
    ) -> Self::Output {
        NextOut(self.0.mlp_tile(device, self.1, span, &attended.0, hidden))
    }
}

impl<B: Steps> Describe<(usize, &AttendedOut<B::Attended>, &mut &mut Rows)> for MlpTile<'_, B> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "OutputMlp",
            params: vec![
                Param::axis::<Hidden>(),
                Param::axis::<Intermediate>(),
                Param::axis::<Span>(),
                Param::Format {
                    format: FormatKind::NvFp4,
                },
                Param::Int {
                    value: usize::from(B::INVARIANT),
                },
            ],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

struct ProjectNext<'a, B>(&'a B, usize);

impl<B: Steps> Module<(usize, &NextOut<B::Next>, &mut Stored)> for ProjectNext<'_, B> {
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (span, next, stored): (usize, &NextOut<B::Next>, &mut Stored),
    ) {
        self.0.project_next(device, self.1, span, &next.0, stored);
    }
}

impl<B: Steps> Describe<(usize, &NextOut<B::Next>, &mut Stored)> for ProjectNext<'_, B> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "QkvProject",
            params: vec![
                Param::axis::<Hidden>(),
                Param::axis::<QWidth>(),
                Param::axis::<Span>(),
                Param::Format {
                    format: FormatKind::NvFp4,
                },
                Param::Int {
                    value: usize::from(B::INVARIANT),
                },
            ],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

struct ReadHead<'a, B>(&'a B);

impl<'h, 't, B: Steps> Module<(&&'h mut Rows, &mut &'t mut launch::Tokens<Size>)>
    for ReadHead<'_, B>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (hidden, tokens): (&&'h mut Rows, &mut &'t mut launch::Tokens<Size>),
    ) {
        self.0.read_head(device, hidden, tokens);
    }
}

impl<B: Steps> Describe<(&&mut Rows, &mut &mut launch::Tokens<Size>)> for ReadHead<'_, B> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "LmHead",
            params: vec![Param::axis::<Hidden>(), Param::axis::<Vocabulary>()],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

fn schedule<'t, S, B>(
    s: &mut S,
    steps: &B,
    layers: Range<schedule::Layer>,
    spans: Range<schedule::Row>,
    mut hidden: Handle<S, &mut Rows>,
    blocks: Handle<S, &mut cache::Blocks<KvHeads, Head>>,
    mut tokens: Handle<S, &'t mut launch::Tokens<Size>>,
) -> Handle<S, &'t mut launch::Tokens<Size>>
where
    S: Sequencer,
    B: Steps,
{
    s.step(&Embed(steps), &mut hidden);
    let stored = s.empty::<Stored>();
    let stored = s.fold(spans, stored, |s, span, mut stored| {
        s.step(&First(steps), (span, &hidden, &mut stored));
        stored
    });
    let (_, hidden, _) = s.fold(
        layers,
        (blocks, hidden, stored),
        |s, layer, (mut blocks, hidden, stored)| {
            let attended = s.step(&Attend(steps), (layer, &mut blocks, &stored));
            let (hidden, stored) =
                s.fold(spans, (hidden, stored), |s, span, (mut hidden, stored)| {
                    let next = s.step(
                        &MlpTile(steps, layer.value()),
                        (span, &attended, &mut hidden),
                    );
                    let stored = s.branch(
                        Condition::HasNext {
                            index: layer,
                            range: layers,
                        },
                        stored,
                        |s, mut stored| {
                            s.step(
                                &ProjectNext(steps, layer.value()),
                                (span, &next, &mut stored),
                            );
                            stored
                        },
                        |_, stored| stored,
                    );
                    (hidden, stored)
                });
            (blocks, hidden, stored)
        },
    );
    s.step(&ReadHead(steps), (&hidden, &mut tokens));
    tokens
}

struct QuoteSteps<const INVARIANT: bool>;

impl<const INVARIANT: bool> Steps for QuoteSteps<INVARIANT> {
    const INVARIANT: bool = INVARIANT;
    type Attended = ();
    type Next = ();

    fn embed(&self, _: &mut Device, _: &mut Rows) {
        unreachable!("quote never executes device modules")
    }

    fn first(&self, _: &mut Device, _: usize, _: &Rows, _: &mut Stored) {
        unreachable!("quote never executes device modules")
    }

    fn attend(&self, _: &mut Device, _: usize, _: &mut cache::Blocks<KvHeads, Head>, _: &Stored) {
        unreachable!("quote never executes device modules")
    }

    fn mlp_tile(&self, _: &mut Device, _: usize, _: usize, _: &(), _: &mut Rows) {
        unreachable!("quote never executes device modules")
    }

    fn project_next(&self, _: &mut Device, _: usize, _: usize, _: &(), _: &mut Stored) {
        unreachable!("quote never executes device modules")
    }

    fn read_head(&self, _: &mut Device, _: &Rows, _: &mut launch::Tokens<Size>) {
        unreachable!("quote never executes device modules")
    }
}

struct Nvfp4Steps<'m, 'c, 'a, M: Mode, const INVARIANT: bool> {
    model: &'m ForCausalLM<M>,
    call: super::Launched<'c, 'a, Size>,
    live: Live<(), Capacity>,
    range: usize,
}

impl<M: Mode, const INVARIANT: bool> Steps for Nvfp4Steps<'_, '_, '_, M, INVARIANT> {
    const INVARIANT: bool = INVARIANT;
    type Attended = Attended;
    type Next = NextTile;

    fn embed(&self, device: &mut Device, hidden: &mut Rows) {
        let Normalized {
            body: Backbone { embedding, .. },
            ..
        } = &self.model.model.model.body;
        Module::forward(
            &embedding.0,
            device,
            embedding::Launch {
                ids: self.call.tokens,
                count: self.live,
                output: hidden,
            },
        );
    }

    fn first(&self, device: &mut Device, span: usize, hidden: &Rows, stored: &mut Stored) {
        let layers = &self.model.model.model.body.body.body.layers;
        let first = layers.layer(0);
        let PreNorm {
            input_layernorm: first_norm,
            self_attn: attention,
            ..
        } = &first;
        let tile = self.live.tile::<Span>(span);
        let rows = tile.with(hidden.fill(&mut *device, tile));
        let (gain, projection) = prefetch::Head::<INVARIANT> {
            norm: first_norm,
            qkv: &attention.qkv.projection,
            enabled: true,
            rows: tile.rows(),
        }
        .load(device);
        let rows = Module::forward(&gain, &mut *device, &rows);
        heads::project::<Hidden, QWidth, KvWidth, Head, KvHeads, QueryHeads, Reach, Slots, INVARIANT>(
            device,
            (
                &attention.qkv.projection.query.0,
                &attention.qkv.projection.key.0,
                &attention.qkv.projection.value.0,
            ),
            (&projection.query, &projection.key, &projection.value),
            rows.value(),
            &self.call.context.0.positions,
            &mut stored.query,
            &mut stored.retained.0,
            &mut stored.retained.1,
            tile.start(),
            tile.rows(),
        );
    }

    fn attend(
        &self,
        device: &mut Device,
        index: usize,
        blocks: &mut cache::Blocks<KvHeads, Head>,
        stored: &Stored,
    ) -> Attended {
        let layers = &self.model.model.model.body.body.body.layers;
        let layer = layers.layer(index);
        let PreNorm {
            self_attn: attention,
            ..
        } = &layer;
        let context = &self.call.context.0;
        let mut pool = cache::Layer {
            blocks,
            entry: index * self.range,
        };
        let deferred = Module::forward(
            &attention.cache,
            &mut *device,
            (
                (&stored.retained, (&context.write, &context.read), self.live),
                &mut pool,
            ),
        );
        // SAFETY: QWidth is exactly KvHeads * Groups * Head; only contiguous axes change.
        let queries = unsafe {
            stored
                .query
                .view()
                .alias::<Chip, m![Reach, KvHeads, Groups, Head]>()
        };
        let history = Retained {
            pool: pool.read(),
            key: &stored.retained.0,
            value: &stored.retained.1,
            read: &attention.cache.read,
        };
        let mut output_weight = (DmTensor::new(), DmTensor::new());
        let mut attended: AttendedRows = HbmTensor::new();
        Module::forward(
            &attention.attend,
            &mut *device,
            (
                &queries,
                &history,
                &context.read,
                (&attention.output.0, &mut output_weight),
                &mut attended,
            ),
        );
        Module::forward(
            &attention.cache,
            &mut *device,
            ((deferred, &stored.retained, &context.write), &mut pool),
        );
        // SAFETY: collapse the same head/group coordinates back into projection features.
        let rows = unsafe { attended.reshape::<Chip, m![Reach, QWidth]>() };
        Attended {
            rows,
            output_weight,
        }
    }

    fn mlp_tile(
        &self,
        device: &mut Device,
        index: usize,
        span: usize,
        attended: &Attended,
        hidden: &mut Rows,
    ) -> NextTile {
        let layers = &self.model.model.model.body.body.body.layers;
        let layer = layers.layer(index);
        let next = layers.layer((index + 1) % DEPTH);
        let PreNorm {
            self_attn: attention,
            post_attention_layernorm: ff_norm,
            mlp: feedforward,
            ..
        } = &layer;
        let PreNorm {
            input_layernorm: next_norm,
            self_attn: next_attention,
            ..
        } = &next;
        let tile = self.live.tile::<Span>(span);
        let gain = Module::forward(&Stage, &mut *device, ff_norm);
        let entry = mlp::stage(
            device,
            &feedforward.gate_proj,
            &feedforward.up_proj,
            &feedforward.down_proj,
        );
        let (output, entry) = attention
            .output
            .0
            .prepared_window_with_next::<_, _, _, INVARIANT>(
                device,
                Live::<(), Span>::all().subrange(0, tile.rows()),
                &attended.rows,
                tile.start(),
                &attended.output_weight,
                entry,
            );
        let residual = tile.with(hidden.fill(&mut *device, tile));
        let residual = Module::forward(&Add, &mut *device, (&residual, &tile.with(output)));
        let normalized = Module::forward(&gain, &mut *device, &residual);
        let (output, (gain, projection)) = mlp::forward_prepared::<_, _, _, _, INVARIANT>(
            device,
            &feedforward.gate_proj,
            &feedforward.up_proj,
            &feedforward.down_proj,
            normalized.value(),
            tile.rows(),
            entry,
            prefetch::Head::<INVARIANT> {
                norm: next_norm,
                qkv: &next_attention.qkv.projection,
                enabled: index + 1 < DEPTH,
                rows: tile.rows(),
            },
        );
        let output = Module::forward(&Add, &mut *device, (&residual, &tile.with(output)));
        hidden.spill(&mut *device, output.value(), tile);
        NextTile {
            output,
            gain,
            projection,
        }
    }

    fn project_next(
        &self,
        device: &mut Device,
        index: usize,
        span: usize,
        next_tile: &NextTile,
        stored: &mut Stored,
    ) {
        let layers = &self.model.model.model.body.body.body.layers;
        let next = layers.layer((index + 1) % DEPTH);
        let tile = self.live.tile::<Span>(span);
        let rows = Module::forward(&next_tile.gain, &mut *device, &next_tile.output);
        let qkv = &next.self_attn.qkv.projection;
        heads::project::<Hidden, QWidth, KvWidth, Head, KvHeads, QueryHeads, Reach, Slots, INVARIANT>(
            device,
            (&qkv.query.0, &qkv.key.0, &qkv.value.0),
            (
                &next_tile.projection.query,
                &next_tile.projection.key,
                &next_tile.projection.value,
            ),
            rows.value(),
            &self.call.context.0.positions,
            &mut stored.query,
            &mut stored.retained.0,
            &mut stored.retained.1,
            tile.start(),
            tile.rows(),
        );
    }

    fn read_head(&self, device: &mut Device, hidden: &Rows, tokens: &mut launch::Tokens<Size>) {
        let causal = &self.model.model;
        causal.lm_head.read_normalized(
            device,
            hidden,
            self.call.context.1,
            tokens,
            &causal.model.body.norm,
        );
    }
}

impl<'i, 'a, 's, 'b, M: Mode>
    Module<(
        &'i mut launch::Input<'a, Size>,
        launch::State<'s, Size, launch::Stack<'b, [launch::Layer; DEPTH]>>,
    )> for ForCausalLM<M>
{
    type Output = ();
    fn forward(
        &self,
        device: &mut Device,
        (input, state): (
            &'i mut launch::Input<'a, Size>,
            launch::State<'s, Size, launch::Stack<'b, [launch::Layer; DEPTH]>>,
        ),
    ) {
        if const { M::INVARIANT } {
            self.run::<true>(device, state, input);
        } else {
            self.run::<false>(device, state, input);
        }
    }
}

impl<M: Mode> ForCausalLM<M> {
    pub fn quote(family: impl Into<String>) -> ScheduleIr {
        let mut quote = Quote::new(family, 1);
        let hidden = quote.input::<&mut Rows>();
        let blocks = quote.input::<&mut cache::Blocks<KvHeads, Head>>();
        let tokens = quote.input::<&mut launch::Tokens<Size>>();
        let out = if const { M::INVARIANT } {
            schedule(
                &mut quote,
                &QuoteSteps::<true>,
                Range::<schedule::Layer>::new(DEPTH),
                Range::<schedule::Row>::symbolic(),
                hidden,
                blocks,
                tokens,
            )
        } else {
            schedule(
                &mut quote,
                &QuoteSteps::<false>,
                Range::<schedule::Layer>::new(DEPTH),
                Range::<schedule::Row>::symbolic(),
                hidden,
                blocks,
                tokens,
            )
        };
        quote.finish(out)
    }

    fn run<'i, 'a, 's, 'b, const INVARIANT: bool>(
        &self,
        device: &mut Device,
        state: launch::State<'s, Size, launch::Stack<'b, [launch::Layer; DEPTH]>>,
        input: &'i mut launch::Input<'a, Size>,
    ) {
        let causal = &self.model;
        let live = Live::<(), Capacity>::read(&input.count);
        let context = Module::forward(
            &causal.model.rotary_emb,
            &mut *device,
            (live, &mut input.cache),
        );
        let call = Call {
            context: &context,
            tokens: &input.tokens,
        };
        let (((hidden, (blocks, _)), ()), tokens) = state;
        let range = blocks.tokens.len() / DEPTH;
        let spans = live.count::<Span>();
        let steps = Nvfp4Steps::<M, INVARIANT> {
            model: self,
            call,
            live,
            range,
        };
        let mut eval = Eval::new(device);
        let _ = schedule(
            &mut eval,
            &steps,
            Range::<schedule::Layer>::new(DEPTH),
            Range::<schedule::Row>::new(spans),
            Eval::wrap(hidden),
            Eval::wrap(&mut **blocks),
            Eval::wrap(tokens),
        );
    }
}

/// Exercise the production MLP-to-next-layer prefetch before normalizing and projecting.
#[cfg(test)]
pub fn inspect_transition(
    device: &mut Device,
    mlp: &mlp::Mlp<Hidden, Intermediate>,
    norm: &Norm,
    qkv: &Qkv,
    input: &span::Owned<Hidden, Span>,
    rows: usize,
) -> (
    crate::ops::linear::nvfp4::tiled::qkv::Output<QWidth, Span>,
    crate::ops::linear::nvfp4::tiled::qkv::Output<KvWidth, Span>,
    crate::ops::linear::nvfp4::tiled::qkv::Output<KvWidth, Span>,
) {
    use crate::ops::linear::nvfp4::tiled::qkv as kernel;
    let (output, (gain, prepared)) = mlp::forward_with_next::<_, _, _, _, false>(
        device,
        &mlp.gate_proj,
        &mlp.up_proj,
        &mlp.down_proj,
        input,
        rows,
        prefetch::Head::<false> {
            norm,
            qkv,
            enabled: true,
            rows,
        },
    );
    let live = Live::<(), Span>::all().subrange(0, rows);
    let normalized = Module::forward(&gain, &mut *device, &live.with(output));
    let (mut q, mut k, mut v) = (HbmTensor::new(), HbmTensor::new(), HbmTensor::new());
    kernel::consume::<_, _, _, _, _, false>(
        device,
        (&qkv.query.0, &qkv.key.0, &qkv.value.0),
        (&prepared.query, &prepared.key, &prepared.value),
        normalized.value(),
        rows,
        |device, qo, ko, vo, wave| {
            kernel::store_wave(device, &qo, &mut q, wave);
            kernel::store_wave(device, &ko, &mut k, wave);
            kernel::store_wave(device, &vo, &mut v, wave);
        },
    );
    (q, k, v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::{IdxCond, Stmt};

    fn has_next_branch(stmts: &[Stmt]) -> bool {
        stmts.iter().any(|stmt| match stmt {
            Stmt::BranchIdx {
                cond: IdxCond::HasNext { axis, .. },
                ..
            } => axis == "Layer",
            Stmt::Fold { body, .. } => has_next_branch(body),
            Stmt::Branch {
                then_body,
                else_body,
                ..
            }
            | Stmt::BranchIdx {
                then_body,
                else_body,
                ..
            } => has_next_branch(then_body) || has_next_branch(else_body),
            _ => false,
        })
    }

    /// Quoting the NVFP4 schedule emits valid v1 `ScheduleIr` for both Adaptive and Invariant modes.
    #[test]
    fn quotes_nvfp4_schedule() {
        let adaptive = ForCausalLM::<Adaptive>::quote("llama::8B::nvfp4::adaptive");
        let invariant = ForCausalLM::<Invariant>::quote("llama::8B::nvfp4::invariant");
        for (ir, family) in [
            (&adaptive, "llama::8B::nvfp4::adaptive"),
            (&invariant, "llama::8B::nvfp4::invariant"),
        ] {
            assert_eq!(ir.schema_version, 1);
            assert_eq!(ir.family, family);
            assert_eq!(ir.inputs.len(), 3);
            assert_eq!(ir.outputs.len(), 1);
            assert!(
                ir.body
                    .iter()
                    .any(|s| matches!(s, Stmt::Fold { axis, .. } if axis == "Layer"))
            );
            assert!(
                ir.body
                    .iter()
                    .any(|s| matches!(s, Stmt::Fold { axis, .. } if axis == "Row"))
            );
            assert!(has_next_branch(&ir.body));
            let json = serde_json::to_string(ir).expect("serialize ScheduleIr");
            let parsed: ScheduleIr = serde_json::from_str(&json).expect("deserialize ScheduleIr");
            assert_eq!(&parsed, ir);
            assert!(json.contains("NvFp4"));
        }
        assert_ne!(adaptive.body, invariant.body);
    }
}
