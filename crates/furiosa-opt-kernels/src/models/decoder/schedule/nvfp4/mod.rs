//! Llama over NVFP4 projections in the original tiled decode order. QKV restoration is
//! overlapped with the preceding MLP, O weights with attention's last history transfer,
//! and the first MLP operands with O. The native cache stage writes fresh BF16 K/V
//! around the current layer's attention, using the same retained-row flow as Qwen FP8.
use crate::Module;
use crate::models::decoder::{
    self, Head, KvHeads, Tiled,
    llama::{tiled::*, *},
};
use crate::modules::attention;
use crate::modules::language::{Backbone, Normalized};
use crate::modules::transformer::PreNorm;
use crate::ops::attention::full::paged::Retained;
use crate::ops::embedding;
use crate::ops::linear::nvfp4::tiled::{heads, mlp, qkv::QkvProjection};
use crate::ops::normalization::{
    RmsNorm,
    span::{self, Fill, Span, Spill, Stage},
};
use crate::ops::pointwise::add::Add;
use crate::tensor::cache;
use crate::tensor::live::Live;
use crate::tensor::memory::{Depth, Dram, SliceLayer, Transfer};
use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

mod prefetch;
type Capacity = decoder::Capacity;
type Reach = decoder::Reach;
type Slots = super::launch::Slots;
type Layer = super::SizedLayer<Tiled<Dimensions>, Dimensions, (), EPSILON>;
type Norm = super::Norm<Dimensions, EPSILON>;
type QueryHeads = super::QueryHeads<Dimensions>;
type Qkv = attention::Projection<
    QkvProjection<Hidden, QWidth>,
    QkvProjection<Hidden, KvWidth>,
    QkvProjection<Hidden, KvWidth>,
>;

impl<'i, 'a, 's, 'b, M: Mode>
    Module<(
        &'i mut decoder::Input<'a, Dimensions>,
        decoder::State<'s, Dimensions, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for ForCausalLM<M>
{
    type Output = ();
    fn forward(
        &self,
        device: &mut Device,
        (input, state): (
            &'i mut decoder::Input<'a, Dimensions>,
            decoder::State<'s, Dimensions, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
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
    fn run<'i, 'a, 's, 'b, const INVARIANT: bool>(
        &self,
        device: &mut Device,
        state: decoder::State<'s, Dimensions, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        input: &'i mut decoder::Input<'a, Dimensions>,
    ) {
        let causal = &self.model;
        let live = Live::<(), Capacity>::read(&input.count);
        let (context, selected) = Module::forward(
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
        Module::forward(
            embedding,
            &mut *device,
            embedding::Launch {
                ids: &input.tokens,
                count: live,
                output: &mut *hidden,
            },
        );
        let layers = body;
        let spans = live.count::<Span>();
        let mut query: HbmTensor<bf16, Chip, m![Reach, QWidth]> = HbmTensor::new();
        let mut retained = (
            HbmTensor::<bf16, Chip, m![Reach, KvHeads, Head]>::new(),
            HbmTensor::<bf16, Chip, m![Reach, KvHeads, Head]>::new(),
        );
        let slice = |index| {
            let Ok(layer) = <Layer as Transfer>::map::<(Depth<DEPTH>, Dram), Dram, _>(
                layers,
                &mut SliceLayer(index),
            );
            layer
        };
        let first = slice(0);
        let PreNorm {
            input_layernorm: first_norm,
            self_attn: attention,
            ..
        } = &first;
        for index in 0..spans {
            let tile = live.tile::<Span>(index);
            let rows = tile.with(Fill.forward(&mut *device, (&*hidden, tile)));
            let (gain, projection) = prefetch::Head::<INVARIANT> {
                norm: first_norm,
                qkv: &attention.qkv.projection.projection,
                enabled: true,
                rows: tile.rows(),
            }
            .load(device);
            let rows = Module::forward(&gain, &mut *device, &rows);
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
                    &attention.qkv.projection.projection.query,
                    &attention.qkv.projection.projection.key,
                    &attention.qkv.projection.projection.value,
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
            let layer = slice(index);
            let next = slice((index + 1) % DEPTH);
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
                (
                    (&retained, (&context.write, &context.read), live),
                    &mut pool,
                ),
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
                (
                    &queries,
                    &history,
                    &context.read,
                    (&attention.output, &mut output_weight),
                    &mut attended,
                ),
            );
            Module::forward(
                &attention.cache,
                &mut *device,
                ((deferred, &retained, &context.write), &mut pool),
            );
            // SAFETY: collapse the same head/group coordinates back into projection features.
            let attended = unsafe { attended.reshape::<Chip, m![Reach, QWidth]>() };
            for span in 0..spans {
                let tile = live.tile::<Span>(span);
                let mlp = feedforward;
                let gain = Module::forward(&Stage, &mut *device, ff_norm);
                let entry = mlp::stage(
                    device,
                    &mlp.gate_up.gate_proj,
                    &mlp.gate_up.up_proj,
                    &mlp.down,
                );
                let (output, entry) = attention
                    .output
                    .prepared_window_with_next::<_, _, _, INVARIANT>(
                        device,
                        Live::<(), Span>::all().subrange(0, tile.rows()),
                        &attended,
                        tile.start(),
                        &output_weight,
                        entry,
                    );
                let residual = tile.with(Fill.forward(&mut *device, (&*hidden, tile)));
                let residual = Module::forward(&Add, &mut *device, (&residual, &tile.with(output)));
                let normalized = Module::forward(&gain, &mut *device, &residual);
                let (output, (gain, projection)) = mlp::forward_prepared::<_, _, _, _, INVARIANT>(
                    device,
                    &mlp.gate_up.gate_proj,
                    &mlp.gate_up.up_proj,
                    &mlp.down,
                    normalized.value(),
                    tile.rows(),
                    entry,
                    prefetch::Head::<INVARIANT> {
                        norm: next_norm,
                        qkv: &next_attention.qkv.projection.projection,
                        enabled: index + 1 < DEPTH,
                        rows: tile.rows(),
                    },
                );
                let output = Module::forward(&Add, &mut *device, (&residual, &tile.with(output)));
                Spill.forward(&mut *device, (&mut *hidden, output.value(), tile));
                if index + 1 < DEPTH {
                    let rows = Module::forward(&gain, &mut *device, &output);
                    let qkv = &next_attention.qkv.projection.projection;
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
                        (&qkv.query, &qkv.key, &qkv.value),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::linear::nvfp4::tiled::panels::Panels;
    use crate::ops::linear::nvfp4::tiled::tests as fixtures;
    use crate::tensor::Parameter;
    use crate::tensor::quantization::Scaled;
    use crate::tensor::scalar::Value as Count;
    use core::marker::PhantomData;
    use furiosa_opt_std::runtime::launch;

    type Mlp = crate::ops::swiglu::Mlp<
        Hidden,
        Intermediate,
        mlp::GateUp<Hidden, Intermediate>,
        mlp::Down<Intermediate, Hidden>,
    >;
    type Rows = crate::tensor::live::Rows<512>;

    /// Exercise the production MLP-to-next-layer prefetch before normalizing and projecting.
    fn inspect_transition(
        device: &mut Device,
        mlp: &Mlp,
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
            &mlp.gate_up.gate_proj,
            &mlp.gate_up.up_proj,
            &mlp.down,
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
            (&qkv.query, &qkv.key, &qkv.value),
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

    /// Exercise the real next-layer prefetch while the down projection is still live.
    #[device(chip = 1)]
    fn transition(
        device: &mut Device,
        mlp: &Mlp,
        norm: &Norm,
        qkv: &Qkv,
        count: &Count,
        input: &HbmTensor<bf16, m![1], m![Rows, Hidden]>,
    ) -> HbmTensor<bf16, m![1], m![Rows, QWidth]> {
        let rows = crate::tensor::live::Live::<(), Rows>::read(count).rows();
        let input = input.to_dm(&mut device.tdma);
        let (q, _, _) = inspect_transition(device, mlp, norm, qkv, &input, rows);
        let mut output = HbmTensor::<bf16, m![1], m![Rows, QWidth]>::new();
        q.view().to_hbm_view(&mut device.tdma, output.view_mut());
        output
    }

    fn input(row: usize, feature: usize) -> f32 {
        let values = [
            6.0, 0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5,
            -3.5, -5.0,
        ];
        values[(row + feature) % 16] * [0.0, 0.25, 0.5, 1.0, 2.0][(row + feature / 16) % 5]
    }

    fn scalar_code(output: usize) -> f32 {
        let codes = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        codes[output % 16]
    }

    fn scalar_weight(output: usize, feature: usize) -> f32 {
        scalar_code(output) * [0.5, 1.0, 1.5, 2.0][(output + feature / 16) % 4]
    }

    fn up_weight(output: usize, feature: usize) -> f32 {
        scalar_code(output) * [2.0, 1.5, 1.0, 0.5][(output + feature / 16) % 4]
    }

    /// Independent scalar W4A16 oracle, including both BF16 SwiGLU roundings.
    fn reference(row: usize) -> Vec<f32> {
        let hidden = (0..4096).map(|i| input(row, i)).collect::<Vec<_>>();
        let product = (0..14336)
            .map(|out| {
                let feature = out * 97 % 4096;
                let dot = hidden[feature] * scalar_weight(out, feature);
                let gate = bf16::from_f32(dot * 0.5).to_f32();
                let up = bf16::from_f32(hidden[feature] * up_weight(out, feature) * 0.25).to_f32();
                let silu = bf16::from_f32(gate * (1.0 / (1.0 + (-gate).exp()))).to_f32();
                bf16::from_f32(silu * up).to_f32()
            })
            .collect::<Vec<_>>();
        let operand = product;
        (0..4096)
            .map(|out| {
                let sum = (0..7)
                    .map(|term| {
                        let feature =
                            ((out % 16 + 8 * (term % 2)) % 16) * 896 + term * 128 + out % 128;
                        operand[feature] * scalar_weight(out, feature)
                    })
                    .sum::<f32>();
                bf16::from_f32(sum * 0.5).to_f32()
            })
            .collect()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn consumes_prefetched_norm_and_qkv_after_mlp() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(transition.topology());
        let (weight, weight_scale, scales) = fixtures::weights::<Hidden, Intermediate, _, _>(
            &mut device,
            <Panels<Hidden, Intermediate>>::reorder::<1, _>,
            <Panels<Hidden, Intermediate>>::reorder::<16, _>,
        )
        .await;
        let gate = Panels {
            weights: Scaled {
                codes: weight,
                scales: weight_scale,
                extra: (scales, PhantomData),
            },
        };
        let (weight, weight_scale, mut scales) = fixtures::weights::<Hidden, Intermediate, _, _>(
            &mut device,
            <Panels<Hidden, Intermediate>>::reorder::<1, _>,
            |scales| {
                // Independent gate/up block factors expose accidental sharing of paired VRF scales.
                let scales = scales
                    .iter()
                    .map(|scale| f8e4m3::from_f32(2.5 - scale.to_f32()))
                    .collect::<Vec<_>>();
                <Panels<Hidden, Intermediate>>::reorder::<16, _>(&scales)
            },
        )
        .await;
        // Distinct weight tensor factors detect swapped gate/up paths.
        scales = fixtures::upload::<f32, m![1 # 8]>(&mut device.pdma, vec![0.25; 8]).await;
        let up = Panels {
            weights: Scaled {
                codes: weight,
                scales: weight_scale,
                extra: (scales, PhantomData),
            },
        };
        let (weight, weight_scale, scales) = fixtures::weights_with::<Intermediate, Hidden, _, _>(
            &mut device,
            <mlp::Down<Intermediate, Hidden>>::reorder::<1, _>,
            <mlp::Down<Intermediate, Hidden>>::reorder::<16, _>,
            // Select terms from both intermediate-feature clusters for each output.
            |out, term| ((out % 16 + 8 * (term % 2)) % 16) * 896 + term * 128 + out % 128,
        )
        .await;
        let mlp = Mlp::new(
            mlp::GateUp {
                gate_proj: gate,
                up_proj: up,
            },
            mlp::Down {
                weights: Scaled {
                    codes: weight,
                    scales: weight_scale,
                    extra: (scales, PhantomData),
                },
            },
        );
        let expected = (0..512).map(reference).collect::<Vec<_>>();
        {
            let qkv = Qkv {
                query: projection(&mut device).await,
                key: projection(&mut device).await,
                value: projection(&mut device).await,
            };
            let norm = Norm::new(Parameter::new(
                fixtures::upload::<bf16, m![Hidden]>(
                    &mut device.pdma,
                    vec![bf16::from_f32(1.0); 4096],
                )
                .await,
            ));
            for rows in [8, 17, 33, 257] {
                let input = fixtures::upload::<bf16, m![Rows, Hidden]>(
                    &mut device.pdma,
                    (0..512 * 4096).map(|at| {
                        bf16::from_f32(if at / 4096 < rows {
                            input(at / 4096, at % 4096)
                        } else {
                            f32::NAN
                        })
                    }),
                )
                .await;
                let count = fixtures::count(&mut device, rows).await;
                let output = launch(transition, (&mut device, &mlp, &norm, &qkv, &count, &input))
                    .await
                    .unwrap()
                    .to_host::<m![Rows, QWidth]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                for row in 0..rows {
                    let scale = (expected[row].iter().map(|x| x * x).sum::<f32>() / 4096.0 + 1e-5)
                        .sqrt()
                        .recip();
                    for out in 0..4096 {
                        let feature = out * 97 % 4096;
                        let normalized = bf16::from_f32(expected[row][feature] * scale).to_f32();
                        let want =
                            bf16::from_f32(normalized * scalar_weight(out, feature) * 0.5).to_f32();
                        let got = output[row * 4096 + out].to_f32();
                        assert!(
                            got.is_finite()
                                && (got - want).abs() <= 0.02_f32.max(want.abs() * 0.015),
                            "prefetched MLP rows={rows} row={row} feature={out} got={got} want={want}"
                        );
                    }
                }
            }
        }
    }

    async fn projection<O: AxisName>(device: &mut Device) -> QkvProjection<Hidden, O> {
        let (weight, weight_scale, scales) = fixtures::weights::<Hidden, O, _, _>(
            device,
            <QkvProjection<Hidden, O>>::reorder::<1, _>,
            <QkvProjection<Hidden, O>>::reorder::<16, _>,
        )
        .await;
        QkvProjection {
            weights: Scaled {
                codes: weight,
                scales: weight_scale,
                extra: (scales, PhantomData),
            },
        }
    }
}
