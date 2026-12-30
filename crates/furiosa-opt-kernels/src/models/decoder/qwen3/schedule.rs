//! Qwen3's schedules: a launch of each root over each number format its checkpoints store.
//!
//! - [`dense`] and [`channel_scaled`] run every layer as one flat program, over the norms of this
//!   family's query and key heads.
//! - [`Stored`] lands the weights of this family's layer for [`dense`]; Llama's and Mistral's are of
//!   the same type.
//! - Every function that only a device runs is `#[inline]`, or the crate would generate host code
//!   for it.

use super::{
    ChannelScaled, Dense, EPSILON, QWEN3_8B, Qwen3ForCausalLM, Qwen3ForSequenceClassification,
    Qwen3Model,
};
use crate::kernels::linear::fp8;
use crate::kernels::linear::fp8::channels::contract_channels;
use crate::models::decoder::dense::{
    DownRowsTile, DownTiles, DownWeight, Gain, GateUpSource, GateWeight, KeyWeight, OutputWeight,
    QuerySource, QueryWeight, Stored, gate_up_tile, land,
};
use crate::models::decoder::launch::{self, Norm};
use crate::models::decoder::{
    self, Config, Head, Hidden, Intermediate, KvHeads, channel_scaled, dense,
};
use crate::modules::attention::NormalizedQkv;
use crate::primitives::hardware::layout::AxisFactor;
use crate::primitives::{Contract, Transport, contract, contramap};
use crate::tensor::Chip;
use crate::tensor::memory::{Dram, Transfer};
use crate::tensor::quantization::Scaled;
use crate::{Module, Scheduled};
use furiosa_opt_std::prelude::*;

const DEPTH: usize = QWEN3_8B.layers;

/// The layer of a block-scaled E4M3 checkpoint, whose block scales a load folds into one an output
/// row; its activations quantize per token at run time.
///
/// APPROX: the published checkpoint scales its codes by blocks of 128 x 128 and activations by blocks
/// of 128. A load folds each output row's blocks into the row's largest scale, and a launch scales a
/// token's activation once.
pub type RowScaled = channel_scaled::Layer<
    QWEN3_8B,
    NormalizedQkv<channel_scaled::Projections<QWEN3_8B>, Norm<Head, EPSILON>, Norm<Head, EPSILON>>,
    EPSILON,
>;

/// The BF16 causal model, at every size.
impl<'i, 'a, 's, 'b, const C: Config, const DEPTH: usize, const TIED: bool>
    Module<(
        &'i mut decoder::Input<'a, C>,
        decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Scheduled<Qwen3ForCausalLM<C, Dense<C>, DEPTH, TIED>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), output)): (
            &'i mut decoder::Input<'a, C>,
            decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        let decoder::ForCausalLM { model, lm_head } = &self.0;
        let (rows, selected) = launch::run_body::<C, dense::Layers<Dense<C>, DEPTH>, DEPTH, EPSILON>(
            device,
            (&model.body, &model.rotary_emb),
            (input, embedded, blocks),
            |device, stack, hidden, launch| {
                let heads = &stack.self_attn.qkv.projection;
                let norms = Some([&heads.query_norm, &heads.key_norm]);
                dense::forward::<C, Dense<C>, DEPTH, EPSILON>(device, stack, norms, hidden, launch)
            },
        );
        lm_head.read(device, &rows, selected, output);
    }
}

/// The BF16 base model, at every size.
impl<'i, 'a, 's, 'b, const C: Config, const DEPTH: usize>
    Module<(
        &'i mut decoder::Input<'a, C>,
        decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>, decoder::Values<C>>,
    )> for Scheduled<Qwen3Model<C, Dense<C>, DEPTH>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), output)): (
            &'i mut decoder::Input<'a, C>,
            decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>, decoder::Values<C>>,
        ),
    ) {
        let model = &self.0;
        let (rows, selected) = launch::run_body::<C, dense::Layers<Dense<C>, DEPTH>, DEPTH, EPSILON>(
            device,
            (&model.body, &model.rotary_emb),
            (input, embedded, blocks),
            |device, stack, hidden, launch| {
                let heads = &stack.self_attn.qkv.projection;
                let norms = Some([&heads.query_norm, &heads.key_norm]);
                dense::forward::<C, Dense<C>, DEPTH, EPSILON>(device, stack, norms, hidden, launch)
            },
        );
        selected.hidden(device, &rows, output);
    }
}

/// The BF16 sequence classifier, at every size.
impl<'i, 'a, 's, 'b, const C: Config, const DEPTH: usize>
    Module<(
        &'i mut decoder::Input<'a, C>,
        decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>, decoder::Scores>,
    )> for Scheduled<Qwen3ForSequenceClassification<C, Dense<C>, DEPTH>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), output)): (
            &'i mut decoder::Input<'a, C>,
            decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>, decoder::Scores>,
        ),
    ) {
        let decoder::ForSequenceClassification { model, score } = &self.0;
        let (rows, selected) = launch::run_body::<C, dense::Layers<Dense<C>, DEPTH>, DEPTH, EPSILON>(
            device,
            (&model.body, &model.rotary_emb),
            (input, embedded, blocks),
            |device, stack, hidden, launch| {
                let heads = &stack.self_attn.qkv.projection;
                let norms = Some([&heads.query_norm, &heads.key_norm]);
                dense::forward::<C, Dense<C>, DEPTH, EPSILON>(device, stack, norms, hidden, launch)
            },
        );
        score.read(device, &rows, selected, output);
    }
}

/// The causal model of E4M3 weights under one scale an output channel, at every size.
impl<'i, 'a, 's, 'b, const C: Config, const DEPTH: usize, const TIED: bool>
    Module<(
        &'i mut decoder::Input<'a, C>,
        decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Scheduled<Qwen3ForCausalLM<C, ChannelScaled<C>, DEPTH, TIED>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), output)): (
            &'i mut decoder::Input<'a, C>,
            decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        let decoder::ForCausalLM { model, lm_head } = &self.0;
        let (rows, selected) =
            launch::run_body::<C, dense::Layers<ChannelScaled<C>, DEPTH>, DEPTH, EPSILON>(
                device,
                (&model.body, &model.rotary_emb),
                (input, embedded, blocks),
                |device, stack, hidden, launch| {
                    let heads = &stack.self_attn.qkv.projection;
                    let norms = Some([&heads.query_norm, &heads.key_norm]);
                    dense::forward::<C, ChannelScaled<C>, DEPTH, EPSILON>(
                        device, stack, norms, hidden, launch,
                    )
                },
            );
        lm_head.read(device, &rows, selected, output);
    }
}

/// The FP8 causal model: the codes run as the load folded them.
impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut decoder::Input<'a, QWEN3_8B>,
        decoder::State<'s, QWEN3_8B, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Scheduled<Qwen3ForCausalLM<QWEN3_8B, RowScaled, DEPTH, false>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), output)): (
            &'i mut decoder::Input<'a, QWEN3_8B>,
            decoder::State<'s, QWEN3_8B, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
        ),
    ) {
        let decoder::ForCausalLM { model, lm_head } = &self.0;
        let (rows, selected) = launch::run_body::<QWEN3_8B, _, DEPTH, EPSILON>(
            device,
            (&model.body, &model.rotary_emb),
            (input, embedded, blocks),
            |device, stack, hidden, launch| {
                let heads = &stack.self_attn.qkv.projection;
                let norms = Some([&heads.query_norm, &heads.key_norm]);
                let heads = (&heads.projection, norms);
                channel_scaled::forward::<
                    QWEN3_8B,
                    channel_scaled::Paired<QWEN3_8B>,
                    _,
                    DEPTH,
                    EPSILON,
                >(device, stack, heads, hidden, launch)
            },
        );
        lm_head.read(device, &rows, selected, output);
    }
}

impl<const C: Config, H: Transfer<In<Dram> = H>, const EPSILON: usize> Stored<C>
    for Dense<C, H, EPSILON>
{
    type Tile<Cl: M, S: M, Out: M + 'static, In: M + 'static> =
        DmTensor<bf16, Chip, Cl, S, Pair<Out, In>>;

    #[inline]
    fn norms(&self) -> [&Gain<C>; 2] {
        [
            &self.input_layernorm.weight.tensor,
            &self.post_attention_layernorm.weight.tensor,
        ]
    }

    #[inline]
    fn heads(
        &self,
        device: &mut Device,
    ) -> (QueryWeight<C, Self>, KeyWeight<C, Self>, KeyWeight<C, Self>) {
        let heads = &self.self_attn.qkv.projection.projection;
        let query = heads.query.weight.view();
        // SAFETY: a query head is its group of its KV head, in the same order.
        let query = unsafe { query.reshape::<Chip, QuerySource<C, m![{ Symbol<Hidden<C>> }]>>() };
        (
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, query),
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                &heads.key.weight,
            ),
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                &heads.value.weight,
            ),
        )
    }

    #[inline]
    fn unlanded() -> OutputWeight<C, Self> {
        DmTensor::new()
    }

    #[inline]
    fn land_output(&self, device: &mut Device, place: &mut OutputWeight<C, Self>) {
        let output = self.self_attn.output.weight.view();
        contramap::<_, { Transport::Tdma }, (), _>(device, (output, place.view_mut()));
    }

    #[inline]
    fn gate_up(
        &self,
        device: &mut Device,
        tile: usize,
    ) -> (GateWeight<C, Self>, GateWeight<C, Self>) {
        let mut term = |term: usize| -> GateWeight<C, Self> {
            let rows = self.mlp.up.affine.weight.view();
            // SAFETY: the gate's output rows come first, then the up projection's.
            let rows =
                unsafe { rows.reshape::<Chip, GateUpSource<C, m![{ Symbol<Hidden<C>> }]>>() };
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                gate_up_tile::<C, _, _>(rows, term, tile),
            )
        };
        (term(0), term(1))
    }

    #[inline]
    fn down(&self, device: &mut Device, tile: usize) -> DownWeight<C, Self> {
        let rows = self.mlp.down.affine.weight.view();
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            rows.tile::<DownTiles<C>, 1, DownRowsTile<C, m![{ Symbol<Intermediate<C>> }]>>(tile),
        )
    }

    #[inline]
    fn multiply<Cl, S, To, Lane, Group, Out, In>(
        device: &mut Device,
        rows: &TrfTensor<bf16, Chip, Cl, S, Lane, Pair<Group, In>>,
        weight: &Self::Tile<Cl, S, Out, In>,
    ) -> DmTensor<bf16, Chip, Cl, To, Pair<Lane, Out>>
    where
        Cl: M,
        S: M + 'static,
        To: M + 'static,
        Lane: M + 'static,
        Group: M + 'static,
        Out: M + 'static,
        In: AxisFactor + 'static,
    {
        contract(
            device,
            Contract::<DmTensor<_, _, _, _, _>>::new(),
            (rows, weight),
        )
    }
}

/// One scale an output, as a load leaves it.
type ScaleRow = m![1 # 8];

impl<const C: Config> Stored<C> for ChannelScaled<C> {
    type Tile<Cl: M, S: M, Out: M + 'static, In: M + 'static> =
        fp8::channels::Tile<Chip, Cl, S, Out, In>;

    #[inline]
    fn norms(&self) -> [&Gain<C>; 2] {
        [
            &self.input_layernorm.weight.tensor,
            &self.post_attention_layernorm.weight.tensor,
        ]
    }

    #[inline]
    fn heads(
        &self,
        device: &mut Device,
    ) -> (QueryWeight<C, Self>, KeyWeight<C, Self>, KeyWeight<C, Self>) {
        type KeySource<Row> = m![KvHeads, Head, { Row }];
        type Inputs<const C: Config> = m![{ Symbol<Hidden<C>> }];
        let heads = &self.self_attn.qkv.projection.projection;
        let (query, key, value) = (&heads.query.tensor, &heads.key.tensor, &heads.value.tensor);
        // SAFETY: a query head is its group of its KV head, in the same order.
        let query = unsafe {
            (
                query
                    .codes
                    .view()
                    .reshape::<Chip, QuerySource<C, Inputs<C>>>(),
                query
                    .scales
                    .view()
                    .reshape::<Chip, QuerySource<C, ScaleRow>>(),
            )
        };
        // SAFETY: the features are the heads', in head order.
        let [key, value] = [key, value].map(|weight| unsafe {
            (
                weight.codes.view().reshape::<Chip, KeySource<Inputs<C>>>(),
                weight.scales.view().reshape::<Chip, KeySource<ScaleRow>>(),
            )
        });
        (land(device, query), land(device, key), land(device, value))
    }

    #[inline]
    fn unlanded() -> OutputWeight<C, Self> {
        Scaled {
            codes: DmTensor::new(),
            scales: DmTensor::new(),
            extra: (),
        }
    }

    #[inline]
    fn land_output(&self, device: &mut Device, place: &mut OutputWeight<C, Self>) {
        let output = &self.self_attn.output.tensor;
        let codes = (output.codes.view(), place.codes.view_mut());
        contramap::<_, { Transport::Tdma }, (), _>(device, codes);
        let scales = (output.scales.view(), place.scales.view_mut());
        contramap::<_, { Transport::Tdma }, (), _>(device, scales);
    }

    #[inline]
    fn gate_up(
        &self,
        device: &mut Device,
        tile: usize,
    ) -> (GateWeight<C, Self>, GateWeight<C, Self>) {
        let mut term = |term: usize| -> GateWeight<C, Self> {
            let weight = &self.mlp.up.affine.weight;
            // SAFETY: the gate's output rows come first, then the up projection's.
            let (codes, scales) = unsafe {
                (
                    weight
                        .codes
                        .view()
                        .reshape::<Chip, GateUpSource<C, m![{ Symbol<Hidden<C>> }]>>(),
                    weight
                        .scales
                        .view()
                        .reshape::<Chip, GateUpSource<C, ScaleRow>>(),
                )
            };
            let tiles = (
                gate_up_tile::<C, _, _>(codes, term, tile),
                gate_up_tile::<C, _, _>(scales, term, tile),
            );
            land(device, tiles)
        };
        (term(0), term(1))
    }

    #[inline]
    fn down(&self, device: &mut Device, tile: usize) -> DownWeight<C, Self> {
        let weight = &self.mlp.down.affine.weight;
        let tiles = (
            weight
                .codes
                .view()
                .tile::<DownTiles<C>, 1, DownRowsTile<C, m![{ Symbol<Intermediate<C>> }]>>(tile),
            weight
                .scales
                .view()
                .tile::<DownTiles<C>, 1, DownRowsTile<C, ScaleRow>>(tile),
        );
        land(device, tiles)
    }

    #[inline]
    fn multiply<Cl, S, To, Lane, Group, Out, In>(
        device: &mut Device,
        rows: &TrfTensor<bf16, Chip, Cl, S, Lane, Pair<Group, In>>,
        weight: &Self::Tile<Cl, S, Out, In>,
    ) -> DmTensor<bf16, Chip, Cl, To, Pair<Lane, Out>>
    where
        Cl: M,
        S: M + 'static,
        To: M + 'static,
        Lane: M + 'static,
        Group: M + 'static,
        Out: M + 'static,
        In: AxisFactor + 'static,
    {
        contract_channels(device, rows, weight)
    }
}
