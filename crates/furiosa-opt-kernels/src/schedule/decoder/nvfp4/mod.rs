//! Llama's NVFP4 catalog tree in the original tiled decode order. QKV restoration is
//! overlapped with the preceding MLP, O weights with attention's last history transfer,
//! and the first MLP operands with O. The native cache stage writes fresh BF16 K/V
//! around the current layer's attention, using the same retained-row flow as Qwen FP8.
use crate::models::decoder::attention::{Head, KvHeads, llama::nvfp4::*};
use crate::models::decoder::launch;
use crate::modules::language::{Backbone, Normalized};
use crate::modules::transformer::PreNorm;
use crate::ops::attention::full::paged::Retained;
use crate::ops::embedding;
use crate::ops::linear::nvfp4::tiled::{heads, mlp};
use crate::ops::normalization::{
    RmsNorm,
    span::{self, Span, Stage},
};
use crate::ops::pointwise::add::Add;
use crate::tensor::cache;
use crate::tensor::live::{Fill, Live, Spill};
use crate::tensor::parallel::Chip;
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;

mod prefetch;
type Capacity = launch::Capacity<Size>;
type Reach = <Size as crate::specialize::attention::Decode>::Reach;
type Slots = <Size as crate::specialize::attention::Decode>::Slots;

impl<'i, 'a, 's, 'b, M: Mode, Env>
    Module<
        &'i mut launch::Input<'a, Size>,
        Env,
        launch::State<'s, Size, launch::Stack<'b, [launch::Layer; DEPTH]>>,
    > for ForCausalLM<M>
{
    type Output = ();
    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        state: launch::State<'s, Size, launch::Stack<'b, [launch::Layer; DEPTH]>>,
        input: &'i mut launch::Input<'a, Size>,
    ) {
        if const { M::INVARIANT } {
            self.run::<true>(device, state, input);
        } else {
            self.run::<false>(device, state, input);
        }
    }
}

impl<M: Mode> ForCausalLM<M> {
    fn run<'i, 'a, 's, 'b, const INVARIANT: bool>(
        &self,
        device: &mut Device,
        state: launch::State<'s, Size, launch::Stack<'b, [launch::Layer; DEPTH]>>,
        input: &'i mut launch::Input<'a, Size>,
    ) {
        let causal = &self.model;
        let live = Live::<(), Capacity>::read(&input.count);
        let (context, selected) = Op::forward(
            &causal.model.rotary_emb,
            &mut *device,
            (live, &mut input.cache),
        );
        let (((hidden, (blocks, _)), ()), tokens) = state;
        let range = blocks.tokens.len() / DEPTH;
        let Normalized {
            body: Backbone { embedding, body },
            norm,
        } = &causal.model.body;
        Op::forward(
            &embedding.0,
            &mut *device,
            embedding::Launch {
                ids: &input.tokens,
                count: live,
                output: &mut *hidden,
            },
        );
        let layers = &body.layers.0;
        let spans = live.count::<Span>();
        let mut query: HbmTensor<bf16, Chip, m![Reach, QWidth]> = HbmTensor::new();
        let mut retained = (
            HbmTensor::<bf16, Chip, m![Reach, KvHeads, Head]>::new(),
            HbmTensor::<bf16, Chip, m![Reach, KvHeads, Head]>::new(),
        );
        let first = layers.layer(0);
        let PreNorm {
            input_layernorm: first_norm,
            self_attn: attention,
            ..
        } = &first;
        for index in 0..spans {
            let tile = live.tile::<Span>(index);
            let rows = tile.with(hidden.fill(&mut *device, tile));
            let (gain, projection) = prefetch::Head::<INVARIANT> {
                norm: first_norm,
                qkv: &attention.qkv.projection,
                enabled: true,
                rows: tile.rows(),
            }
            .load(device);
            let rows = Op::forward(&gain, &mut *device, &rows);
            heads::project::<
                Hidden,
                QWidth,
                KvWidth,
                Head,
                KvHeads,
                QueryHeads,
                Reach,
                Slots,
                INVARIANT,
            >(
                device,
                (
                    &attention.qkv.projection.query.0,
                    &attention.qkv.projection.key.0,
                    &attention.qkv.projection.value.0,
                ),
                (&projection.query, &projection.key, &projection.value),
                rows.value(),
                &context.positions,
                &mut query,
                &mut retained.0,
                &mut retained.1,
                tile.start(),
                tile.rows(),
            );
        }
        for index in 0..DEPTH {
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
            let mut pool = cache::Layer {
                blocks: &mut **blocks,
                entry: index * range,
            };
            // Match Qwen FP8: item rows enter this layer's cache before attention;
            // prefill rows remain in scratch until attention has consumed them.
            let deferred = Module::forward(
                &attention.cache,
                &mut *device,
                (),
                &mut pool,
                (&retained, (&context.write, &context.read), live),
            );
            // SAFETY: QWidth is exactly KvHeads * Groups * Head; only contiguous axes change.
            let queries = unsafe {
                query
                    .view()
                    .alias::<Chip, m![Reach, KvHeads, Groups, Head]>()
            };
            let history = Retained {
                pool: pool.read(),
                key: &retained.0,
                value: &retained.1,
                read: &attention.cache.read,
            };
            let mut output_weight = (DmTensor::new(), DmTensor::new());
            let mut attended: HbmTensor<bf16, Chip, m![Reach, KvHeads, Groups, Head]> =
                HbmTensor::new();
            Module::forward(
                &attention.attend,
                &mut *device,
                (),
                &mut (),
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
                (),
                &mut pool,
                (deferred, &retained, &context.write),
            );
            // SAFETY: collapse the same head/group coordinates back into projection features.
            let attended = unsafe { attended.reshape::<Chip, m![Reach, QWidth]>() };
            for span in 0..spans {
                let tile = live.tile::<Span>(span);
                let mlp = feedforward;
                let gain = Op::forward(&Stage, &mut *device, ff_norm);
                let entry = mlp::stage(device, &mlp.gate_proj, &mlp.up_proj, &mlp.down_proj);
                let (output, entry) = attention
                    .output
                    .0
                    .prepared_window_with_next::<_, _, _, INVARIANT>(
                        device,
                        Live::<(), Span>::all().subrange(0, tile.rows()),
                        &attended,
                        tile.start(),
                        &output_weight,
                        entry,
                    );
                let residual = tile.with(hidden.fill(&mut *device, tile));
                let residual = Op::forward(&Add, &mut *device, (&residual, &tile.with(output)));
                let normalized = Op::forward(&gain, &mut *device, &residual);
                let (output, (gain, projection)) = mlp::forward_prepared::<_, _, _, _, INVARIANT>(
                    device,
                    &mlp.gate_proj,
                    &mlp.up_proj,
                    &mlp.down_proj,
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
                let output = Op::forward(&Add, &mut *device, (&residual, &tile.with(output)));
                hidden.spill(&mut *device, output.value(), tile);
                if index + 1 < DEPTH {
                    let rows = Op::forward(&gain, &mut *device, &output);
                    let qkv = &next_attention.qkv.projection;
                    heads::project::<
                        Hidden,
                        QWidth,
                        KvWidth,
                        Head,
                        KvHeads,
                        QueryHeads,
                        Reach,
                        Slots,
                        INVARIANT,
                    >(
                        device,
                        (&qkv.query.0, &qkv.key.0, &qkv.value.0),
                        (&projection.query, &projection.key, &projection.value),
                        rows.value(),
                        &context.positions,
                        &mut query,
                        &mut retained.0,
                        &mut retained.1,
                        tile.start(),
                        tile.rows(),
                    );
                }
            }
        }
        causal
            .lm_head
            .read_normalized(device, hidden, selected, tokens, norm);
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
    let normalized = Op::forward(&gain, &mut *device, &live.with(output));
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
