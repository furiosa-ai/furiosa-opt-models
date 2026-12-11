//! Llama's NVFP4 catalog tree in the tiled decode schedule.
//!
//! - QKV restoration overlaps the preceding MLP, O weights overlap attention's last history
//!   transfer, and the first MLP operands overlap O.

use super::{Gain, KeyRows, KeyValue, QueryRows, Rotation, prepare, with_cache};
use crate::load::Named;
use crate::models::decoder::attention::{Head, KvHeads, llama::nvfp4::*};
use crate::models::decoder::launch;
use crate::modules::attention::Attention;
use crate::modules::language::Backbone;
use crate::modules::residual::Residual;
use crate::ops::linear::nvfp4::tiled::prefetch::{Issued, Points};
use crate::ops::linear::nvfp4::tiled::{heads, mlp, output, qkv};
use crate::ops::normalization::span::{self, Span, Stage};
use crate::ops::pointwise::add::Add;
use crate::tensor::cache::Blocks;
use crate::tensor::live::{Fill, Live, Spill};
use crate::tensor::parallel::Chip;
use crate::{Module, Op, Sequential, Then};
use furiosa_opt_std::prelude::*;

type Capacity = super::Capacity<Size>;
type Reach = super::Reach<Size>;
type Slots = <Size as crate::specialize::attention::Decode>::Slots;
type FlatQueries = HbmTensor<bf16, Chip, m![Reach, QWidth]>;

struct Projection {
    query: qkv::Weight<Hidden, QWidth>,
    key: qkv::Weight<Hidden, KvWidth>,
    value: qkv::Weight<Hidden, KvWidth>,
}

struct Prefetch<'a, const INVARIANT: bool> {
    norm: &'a Norm,
    qkv: &'a Qkv,
    rows: usize,
}

struct Prefetched<'a, const INVARIANT: bool> {
    qkv: &'a Qkv,
    rows: usize,
    norm: Gain<Size>,
    value: qkv::Weight<Hidden, KvWidth>,
}

impl<'a, const INVARIANT: bool> Points<Device> for Prefetch<'a, INVARIANT> {
    type Next = Prefetched<'a, INVARIANT>;
    type Output = (Gain<Size>, Projection);

    fn at(self, device: &mut Device) -> Self::Next {
        let value = qkv::prepare::<_, _, INVARIANT>(device, &self.qkv.value.0, self.rows);
        let norm = Op::forward(&Stage, device, self.norm);
        Prefetched {
            qkv: self.qkv,
            rows: self.rows,
            norm,
            value,
        }
    }

    fn finish(self, device: &mut Device) -> Self::Output {
        self.at(device).finish(device)
    }
}

impl<const INVARIANT: bool> Points<Device> for Prefetched<'_, INVARIANT> {
    type Next = Issued<(Gain<Size>, Projection)>;
    type Output = (Gain<Size>, Projection);

    fn at(self, device: &mut Device) -> Self::Next {
        // Queue both packed operands at this boundary rather than spanning all down panels.
        let key = qkv::stage(device, &self.qkv.key.0);
        let query = qkv::stage(device, &self.qkv.query.0);
        let key = qkv::prepared::<_, _, INVARIANT>(device, key, self.rows);
        let query = qkv::prepared::<_, _, INVARIANT>(device, query, self.rows);
        Issued((
            self.norm,
            Projection {
                query,
                key,
                value: self.value,
            },
        ))
    }

    fn finish(self, device: &mut Device) -> Self::Output {
        self.at(device).finish(device)
    }
}

fn project<const INVARIANT: bool>(
    device: &mut Device,
    (qkv, gain, prepared): (&Qkv, &Gain<Size>, &Projection),
    (rows, positions): (&Live<span::Owned<Hidden, Span>, Capacity>, &Rotation<Size>),
    (query, retained): (&mut FlatQueries, &mut KeyValue<Size>),
) {
    let normalized = Op::forward(gain, &mut *device, rows);
    heads::project::<Hidden, QWidth, KvWidth, Head, KvHeads, QueryHeads, Reach, Slots, INVARIANT>(
        device,
        (&qkv.query.0, &qkv.key.0, &qkv.value.0),
        (&prepared.query, &prepared.key, &prepared.value),
        normalized.value(),
        positions,
        query,
        &mut retained.0,
        &mut retained.1,
        rows.start(),
        rows.rows(),
    );
}

fn finish_span<const INVARIANT: bool, G: Points<Device>>(
    device: &mut Device,
    (output, norm, mlp): (
        &output::Output<QWidth, Hidden>,
        &Norm,
        &mlp::Mlp<Hidden, Intermediate>,
    ),
    (weight, attended): (&output::Staged<QWidth, Hidden>, &FlatQueries),
    hidden: &mut super::Rows<Size>,
    tile: Live<(), Capacity>,
    guest: G,
) -> (Live<span::Owned<Hidden, Span>, Capacity>, G::Output) {
    let gain = Op::forward(&Stage, &mut *device, norm);
    let entry = mlp::stage(device, &mlp.gate_proj, &mlp.up_proj, &mlp.down_proj);
    let (projected, entry) = output.prepared_window_with_next::<_, _, _, INVARIANT>(
        device,
        Live::<(), Span>::all().subrange(0, tile.rows()),
        attended,
        tile.start(),
        weight,
        entry,
    );
    let residual = tile.with(hidden.fill(&mut *device, tile));
    let residual = Op::forward(&Add, &mut *device, (&residual, &tile.with(projected)));
    let normalized = Op::forward(&gain, &mut *device, &residual);
    let (projected, prefetched) = mlp::forward_prepared::<_, _, _, _, INVARIANT>(
        device,
        &mlp.gate_proj,
        &mlp.up_proj,
        &mlp.down_proj,
        normalized.value(),
        tile.rows(),
        entry,
        guest,
    );
    let output = Op::forward(&Add, &mut *device, (&residual, &tile.with(projected)));
    hidden.spill(&mut *device, output.value(), tile);
    (output, prefetched)
}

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
            self.execute::<true>(device, state, input);
        } else {
            self.execute::<false>(device, state, input);
        }
    }
}

impl<M: Mode> ForCausalLM<M> {
    fn execute<'i, 'a, 's, 'b, const INVARIANT: bool>(
        &self,
        device: &mut Device,
        state: launch::State<'s, Size, launch::Stack<'b, [launch::Layer; DEPTH]>>,
        input: &'i mut launch::Input<'a, Size>,
    ) {
        let causal = &self.model;
        let (((hidden, (blocks, _)), ()), tokens) = state;
        let range = blocks.tokens.len() / DEPTH;
        let Then(Backbone { embedding, body }, norm) = &causal.model.body;
        let (live, context) = prepare::<Size, _, _>(
            device,
            &causal.model.rotary_emb,
            &embedding.0,
            hidden,
            input,
        );
        let layers = &body.layers.0;
        let spans = live.count::<Span>();
        let mut query = FlatQueries::new();
        let mut retained: KeyValue<Size> = (KeyRows::<Size>::new(), KeyRows::<Size>::new());
        let attend = |device: &mut Device,
                      blocks: &mut Blocks<KvHeads, Head>,
                      index: usize,
                      attention: &Attention<_, _, _, Named<_, _>>,
                      query: &FlatQueries,
                      retained: &KeyValue<Size>| {
            let (output_weight, attended) = with_cache::<Size, _>(
                device,
                &attention.cache,
                (blocks, index * range),
                retained,
                &context,
                live,
                |device, history| {
                    // SAFETY: QWidth equals KvHeads * Groups * Head; contiguous axes split.
                    let queries = unsafe {
                        query
                            .view()
                            .alias::<Chip, m![Reach, KvHeads, Groups, Head]>()
                    };
                    let mut weight = (DmTensor::new(), DmTensor::new());
                    let mut attended = QueryRows::<Size>::new();
                    Module::forward(
                        &attention.attend,
                        device,
                        (),
                        &mut (),
                        (
                            &queries,
                            history,
                            &context.0.read,
                            (&attention.output.0, &mut weight),
                            &mut attended,
                        ),
                    );
                    (weight, attended)
                },
            );
            // SAFETY: collapse the same head and group coordinates back into QWidth.
            let attended = unsafe { attended.reshape::<Chip, m![Reach, QWidth]>() };
            (output_weight, attended)
        };
        let first = layers.layer(0);
        let Sequential(Residual(first_norm, first_attention, _), _) = &first;
        for span in 0..spans {
            let tile = live.tile::<Span>(span);
            let rows = tile.with(hidden.fill(&mut *device, tile));
            let qkv = &first_attention.0.qkv.projection;
            let (gain, prepared) = Prefetch::<INVARIANT> {
                norm: &first_norm.0,
                qkv,
                rows: tile.rows(),
            }
            .finish(device);
            project::<INVARIANT>(
                device,
                (qkv, &gain, &prepared),
                (&rows, &context.0.positions),
                (&mut query, &mut retained),
            );
        }
        for index in 0..DEPTH - 1 {
            let (layer, next) = (layers.layer(index), layers.layer(index + 1));
            let Sequential(Residual(_, attention, _), Residual(mlp_norm, feedforward, _)) = &layer;
            let (weight, attended) = attend(device, blocks, index, &attention.0, &query, &retained);
            let Sequential(Residual(next_norm, next_attention, _), _) = &next;
            let next_qkv = &next_attention.0.qkv.projection;
            for span in 0..spans {
                let tile = live.tile::<Span>(span);
                let (output, (gain, prepared)) = finish_span::<INVARIANT, _>(
                    device,
                    (&attention.0.output.0, &mlp_norm.0, &feedforward.0),
                    (&weight, &attended),
                    hidden,
                    tile,
                    Prefetch::<INVARIANT> {
                        norm: &next_norm.0,
                        qkv: next_qkv,
                        rows: tile.rows(),
                    },
                );
                project::<INVARIANT>(
                    device,
                    (next_qkv, &gain, &prepared),
                    (&output, &context.0.positions),
                    (&mut query, &mut retained),
                );
            }
        }
        let last = layers.layer(DEPTH - 1);
        let Sequential(Residual(_, attention, _), Residual(mlp_norm, feedforward, _)) = &last;
        let (weight, attended) = attend(device, blocks, DEPTH - 1, &attention.0, &query, &retained);
        for span in 0..spans {
            let tile = live.tile::<Span>(span);
            let _ = finish_span::<INVARIANT, _>(
                device,
                (&attention.0.output.0, &mlp_norm.0, &feedforward.0),
                (&weight, &attended),
                hidden,
                tile,
                (),
            );
        }
        causal
            .lm_head
            .read_normalized(device, hidden, context.1, tokens, &norm.0);
    }
}

/// Exercise the production MLP-to-next-layer prefetch before normalizing and projecting.
#[cfg(test)]
pub(crate) fn inspect_transition(
    device: &mut Device,
    mlp: &mlp::Mlp<Hidden, Intermediate>,
    norm: &Norm,
    qkv: &Qkv,
    input: &span::Owned<Hidden, Span>,
    rows: usize,
) -> (
    qkv::Output<QWidth, Span>,
    qkv::Output<KvWidth, Span>,
    qkv::Output<KvWidth, Span>,
) {
    let (output, (gain, prepared)) = mlp::forward_with_next::<_, _, _, _, false>(
        device,
        &mlp.gate_proj,
        &mlp.up_proj,
        &mlp.down_proj,
        input,
        rows,
        Prefetch::<false> { norm, qkv, rows },
    );
    let live = Live::<(), Span>::all().subrange(0, rows);
    let normalized = Op::forward(&gain, &mut *device, &live.with(output));
    let (mut query, mut key, mut value) = (HbmTensor::new(), HbmTensor::new(), HbmTensor::new());
    qkv::consume::<_, _, _, _, _, false>(
        device,
        (&qkv.query.0, &qkv.key.0, &qkv.value.0),
        (&prepared.query, &prepared.key, &prepared.value),
        normalized.value(),
        rows,
        |device, queries, keys, values, wave| {
            qkv::store_wave(device, &queries, &mut query, wave);
            qkv::store_wave(device, &keys, &mut key, wave);
            qkv::store_wave(device, &values, &mut value, wave);
        },
    );
    (query, key, value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::linear::nvfp4::tiled::{
        Blocks, panels::Panels, qkv::QkvProjection, tests as fixtures,
    };
    use crate::tensor::{
        form::{BlockScaled, Weight},
        scalar::Value as Count,
    };
    use furiosa_opt_std::runtime::launch;

    type Rows = crate::tensor::axis::Rows<512>;

    #[device(chip = 1)]
    fn transition(
        device: &mut Device,
        mlp: &mlp::Mlp<Hidden, Intermediate>,
        norm: &Norm,
        qkv: &Qkv,
        count: &Count,
        input: &HbmTensor<bf16, m![1], m![Rows, Hidden]>,
    ) -> HbmTensor<bf16, m![1], m![Rows, QWidth]> {
        let rows = Live::<(), Rows>::read(count).rows();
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
        (0..4096)
            .map(|out| {
                let sum = (0..7)
                    .map(|term| {
                        let feature =
                            ((out % 16 + 8 * (term % 2)) % 16) * 896 + term * 128 + out % 128;
                        product[feature] * scalar_weight(out, feature)
                    })
                    .sum::<f32>();
                bf16::from_f32(sum * 0.5).to_f32()
            })
            .collect()
    }

    async fn projection<O: AxisName>(device: &mut Device) -> QkvProjection<Hidden, O> {
        let (weight, weight_scale, scales) = fixtures::weights::<Hidden, O, _, _>(
            device,
            QkvProjection::<Hidden, O>::reorder::<1, _>,
            QkvProjection::<Hidden, O>::reorder::<16, _>,
        )
        .await;
        QkvProjection {
            weights: BlockScaled::new(weight, Blocks::new(weight_scale), scales),
        }
    }

    /// Prefetched next-layer norm and QKV weights produce matching projections after the MLP.
    #[tokio::test(flavor = "current_thread")]
    async fn consumes_prefetched_norm_and_qkv_after_mlp() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(transition.topology());
        let (weight, weight_scale, scales) = fixtures::weights::<Hidden, Intermediate, _, _>(
            &mut device,
            Panels::<Hidden, Intermediate>::reorder::<1, _>,
            Panels::<Hidden, Intermediate>::reorder::<16, _>,
        )
        .await;
        let gate = Panels {
            weights: BlockScaled::new(weight, Blocks::new(weight_scale), scales),
        };
        let (weight, weight_scale, mut scales) = fixtures::weights::<Hidden, Intermediate, _, _>(
            &mut device,
            Panels::<Hidden, Intermediate>::reorder::<1, _>,
            |scales| {
                let scales = scales
                    .iter()
                    .map(|scale| f8e4m3::from_f32(2.5 - scale.to_f32()))
                    .collect::<Vec<_>>();
                Panels::<Hidden, Intermediate>::reorder::<16, _>(&scales)
            },
        )
        .await;
        scales.output = fixtures::upload::<f32, m![1 # 8]>(&mut device.pdma, vec![0.25; 8]).await;
        let up = Panels {
            weights: BlockScaled::new(weight, Blocks::new(weight_scale), scales),
        };
        let (weight, weight_scale, scales) = fixtures::weights_with::<Intermediate, Hidden, _, _>(
            &mut device,
            mlp::Down::<Intermediate, Hidden>::reorder::<1, _>,
            mlp::Down::<Intermediate, Hidden>::reorder::<16, _>,
            |out, term| ((out % 16 + 8 * (term % 2)) % 16) * 896 + term * 128 + out % 128,
        )
        .await;
        let mlp = mlp::Mlp {
            gate_proj: gate,
            up_proj: up,
            down_proj: mlp::Down {
                weights: BlockScaled::new(weight, Blocks::new(weight_scale), scales),
            },
        };
        let expected = (0..512).map(reference).collect::<Vec<_>>();
        let qkv = Qkv {
            query: Named(projection(&mut device).await),
            key: Named(projection(&mut device).await),
            value: Named(projection(&mut device).await),
        };
        let norm = Norm::new(Weight::new(
            fixtures::upload::<bf16, m![Hidden]>(&mut device.pdma, vec![bf16::from_f32(1.0); 4096])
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
                        got.is_finite() && (got - want).abs() <= 0.02_f32.max(want.abs() * 0.015),
                        "prefetched MLP rows={rows} row={row} feature={out} got={got} want={want}"
                    );
                }
            }
        }
    }
}
