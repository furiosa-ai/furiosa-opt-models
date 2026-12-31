//! Qwen3's schedules: a launch of each root over each number format its checkpoints store.
//!
//! - [`dense`] and [`channel_scaled`] run every layer as one flat program, over the norms of this
//!   family's query and key heads.
//! - [`Weights`] lands the weights of this family's layer for [`dense`]; Llama's and Mistral's are of
//!   the same type.
//! - Every function that only a device runs is `#[inline]`, or the crate would generate host code
//!   for it.

use super::{
    ChannelScaled, Dense, EPSILON, QWEN3_8B, Qwen3ForCausalLM, Qwen3ForSequenceClassification,
    Qwen3Model,
};
use crate::models::decoder::dense::{
    Coded, DownRowsTile, DownTiles, DownWeight, Gain, GateUpSource, GateWeight, KeyWeight,
    OutputWeight, QuerySource, QueryWeight, Weights, gate_up_tile, land,
};
use crate::models::decoder::launch::{self, Norm};
use crate::models::decoder::{
    self, Config, Head, Hidden, Intermediate, KvHeads, channel_scaled, dense,
};
use crate::modules::attention::NormalizedQkv;
use crate::primitives::contract::Nest;
use crate::primitives::hardware::engine::VRF;
use crate::primitives::order::{Looked, Packets, Turned};
use crate::primitives::{Contract, Transport, contract, contramap};
use crate::tensor::Chip;
use crate::tensor::layout::AxisFactor;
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
        &'i mut decoder::Input<&'a decoder::Operands<C>>,
        decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Scheduled<Qwen3ForCausalLM<C, Dense<C>, DEPTH, TIED>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), output)): (
            &'i mut decoder::Input<&'a decoder::Operands<C>>,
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
                let norms = Some([&heads.q_norm, &heads.k_norm]);
                dense::forward::<C, Dense<C>, DEPTH, EPSILON>(device, stack, norms, hidden, launch)
            },
        );
        lm_head.read(device, &rows, selected, output);
    }
}

/// The BF16 base model, at every size.
impl<'i, 'a, 's, 'b, const C: Config, const DEPTH: usize>
    Module<(
        &'i mut decoder::Input<&'a decoder::Operands<C>>,
        decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>, decoder::Values<C>>,
    )> for Scheduled<Qwen3Model<C, Dense<C>, DEPTH>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), output)): (
            &'i mut decoder::Input<&'a decoder::Operands<C>>,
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
                let norms = Some([&heads.q_norm, &heads.k_norm]);
                dense::forward::<C, Dense<C>, DEPTH, EPSILON>(device, stack, norms, hidden, launch)
            },
        );
        selected.hidden(device, &rows, output);
    }
}

/// The BF16 sequence classifier, at every size.
impl<'i, 'a, 's, 'b, const C: Config, const DEPTH: usize>
    Module<(
        &'i mut decoder::Input<&'a decoder::Operands<C>>,
        decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>, decoder::Scores>,
    )> for Scheduled<Qwen3ForSequenceClassification<C, Dense<C>, DEPTH>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), output)): (
            &'i mut decoder::Input<&'a decoder::Operands<C>>,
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
                let norms = Some([&heads.q_norm, &heads.k_norm]);
                dense::forward::<C, Dense<C>, DEPTH, EPSILON>(device, stack, norms, hidden, launch)
            },
        );
        score.read(device, &rows, selected, output);
    }
}

/// The causal model of E4M3 weights under one scale an output channel, at every size.
impl<'i, 'a, 's, 'b, const C: Config, const DEPTH: usize, const TIED: bool>
    Module<(
        &'i mut decoder::Input<&'a decoder::Operands<C>>,
        decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Scheduled<Qwen3ForCausalLM<C, ChannelScaled<C>, DEPTH, TIED>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), output)): (
            &'i mut decoder::Input<&'a decoder::Operands<C>>,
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
                    let norms = Some([&heads.q_norm, &heads.k_norm]);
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
        &'i mut decoder::Input<&'a decoder::Operands<QWEN3_8B>>,
        decoder::State<'s, QWEN3_8B, decoder::Stack<'b, [decoder::Layer; DEPTH]>>,
    )> for Scheduled<Qwen3ForCausalLM<QWEN3_8B, RowScaled, DEPTH, false>>
{
    type Output = ();

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (((embedded, (blocks, _)), ()), output)): (
            &'i mut decoder::Input<&'a decoder::Operands<QWEN3_8B>>,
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
                let norms = Some([&heads.q_norm, &heads.k_norm]);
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

impl<const C: Config, H: Transfer<In<Dram> = H>, const EPSILON: usize> Weights<C>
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
        let query = heads.q_proj.weight.view();
        let query = query.relabel::<Chip, QuerySource<C, m![{ Symbol<Hidden<C>> }]>>();
        (
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, query),
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                &heads.k_proj.weight,
            ),
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                &heads.v_proj.weight,
            ),
        )
    }

    #[inline]
    fn unlanded() -> OutputWeight<C, Self> {
        DmTensor::new()
    }

    #[inline]
    fn land_output(&self, device: &mut Device, place: &mut OutputWeight<C, Self>) {
        let output = self.self_attn.o_proj.weight.view();
        contramap::<_, { Transport::Tdma }, (), _>(device, (output, place.view_mut()));
    }

    #[inline]
    fn gate_up(
        &self,
        device: &mut Device,
        tile: usize,
    ) -> (GateWeight<C, Self>, GateWeight<C, Self>) {
        let mut term = |term: usize| -> GateWeight<C, Self> {
            let rows = self.mlp.fc1.weight.tensor.view();
            let rows = rows.relabel::<Chip, GateUpSource<C, m![{ Symbol<Hidden<C>> }]>>();
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                gate_up_tile::<C, _, _>(rows, term, tile),
            )
        };
        (term(0), term(1))
    }

    #[inline]
    fn down(&self, device: &mut Device, tile: usize) -> DownWeight<C, Self> {
        let rows = self.mlp.fc2.weight.tensor.view();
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

impl<const C: Config> Weights<C> for ChannelScaled<C> {
    type Tile<Cl: M, S: M, Out: M + 'static, In: M + 'static> = Coded<Cl, S, Out, In>;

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
        let (query, key, value) = (
            &heads.q_proj.tensor,
            &heads.k_proj.tensor,
            &heads.v_proj.tensor,
        );
        let query = (
            query
                .codes
                .view()
                .relabel::<Chip, QuerySource<C, Inputs<C>>>(),
            query
                .scales
                .view()
                .relabel::<Chip, QuerySource<C, ScaleRow>>(),
        );
        let [key, value] = [key, value].map(|weight| {
            (
                weight.codes.view().relabel::<Chip, KeySource<Inputs<C>>>(),
                weight.scales.view().relabel::<Chip, KeySource<ScaleRow>>(),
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
        let output = &self.self_attn.o_proj.tensor;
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
            let weight = &self.mlp.fc1.weight.tensor;
            let (codes, scales) = (
                weight
                    .codes
                    .view()
                    .relabel::<Chip, GateUpSource<C, m![{ Symbol<Hidden<C>> }]>>(),
                weight
                    .scales
                    .view()
                    .relabel::<Chip, GateUpSource<C, ScaleRow>>(),
            );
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
        let weight = &self.mlp.fc2.weight.tensor;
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

    /// The codes multiply as they stream, at the rate of BF16 weights. A slice's FP32 sum takes its
    /// output's scale before the slices add up, so no coefficient rounds; the output rounds once.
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
        const {
            assert!(
                Out::SIZE * 8 * size_of::<f32>() <= VRF - 1024,
                "the scales of a slice's outputs fit the register beside its cache"
            );
        }
        let scales: VrfTensor<f32, Chip, Cl, S, Pair<Out, m![1 # 8]>> =
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                &weight.scales,
            );
        contract(
            device,
            Contract::<
                DmTensor<bf16, Chip, Cl, To, Pair<Lane, Out>>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Looked<
                        bf16,
                        Packets<
                            m![{ Out }, { In } / 16],
                            m![{ In } % 16],
                            m![{ In } % 16],
                            m![{ Out }, { In } / 32],
                            m![{ In } % 32],
                        >,
                    >,
                    Packets<m![{ Out }, { In } / 32, { Group }], m![{ In } % 32]>,
                    Packets<m![{ Out }, { Group }], m![1]>,
                    Packets<
                        m![{ Out }, { Group }],
                        Lane,
                        Turned<m![{ Out } / 4, { Lane }], m![{ Out } % 4]>,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain()
                    .narrow()
                    .mul(&scales)
                    .widen()
                    .reduce_slices::<{ ReduceOp::Sum }, _, Out>()
            }),
            (weight.codes.view(), rows, ()),
        )
    }
}
