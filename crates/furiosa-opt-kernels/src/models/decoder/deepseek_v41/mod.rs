//! DeepSeek-V4.1: 40-layer Causal Encoder-Decoder (20 C2A + 20 C1A) with CSA2 sparse attention,
//! 384 MXFP4 routed experts, 32x32 MXFP8 dense projections, 4-stream Single-Pass Hyper-Connections,
//! and host-resident Engram n-gram tables at layers 1 and 14.

use crate::Module;
use crate::functional::{activation, attention, elementwise, linear, quantization, routing, shape};
use crate::modules::activation::SwiGlu;
use crate::modules::attention::{Compressor, Indexer};
use crate::modules::feedforward::moe::TopK as RouterTopK;
use crate::modules::language::{Embedding, Engram};
use crate::modules::linear::Linear;
use crate::modules::normalization::RmsNorm;
use crate::modules::residual::HyperConnection;
use crate::tensor::layout::Single;
use crate::tensor::memory::{Dram, Memory, Transfer};
use crate::tensor::quantization::{Quantization, Scaled};
use crate::tensor::{Chip, Parameter, prelude::*, scalar::F32};
pub use schedule::{
    Codes46080, Four4, GateUp, Groups8, Half2, Local2, PackedE2RoutedPair, PackedE4RoutedQuad,
    PackedMxfp4, PackedMxfp8, PackedOutput, PackedQkv, PackedRoutedExpert, PackedSharedExpert,
    Pair2, ScaleRows, Scales1440, Six6, Slices256, Three, forward_packed_shared, prefill_routed_64,
    project_output_fused, project_output_fused_packed, project_output_group, project_output_merge,
    project_qkv, project_qkv_packed, sweep_e2_routed, sweep_e4_routed, sweep_packed_routed,
    sweep_routed_experts,
};

mod schedule;

axes![
    Vocabulary = 129_280,
    Hidden = 5120,
    Intermediate = 2304,
    Heads = 64,
    Head = 512,
    NoPe = 448,
    Rotated = 64,
    QueryRank = 1280,
    QueryWidth = 32_768,
    OutputRank = 1024,
    OutputGroups = 8,
    OutputWidth = 8192,
    GroupInput = 4096,
    IndexHeads = 32,
    IndexHead = 128,
    IndexQueryWidth = 4096,
    Experts = 384,
    Activated = 6,
    Streams = 4,
    StreamHidden = 20_480,
    MixWidth = 24,
    MixTail = 20,
    CombFlat = 16,
    MixScales = 3,
    EngramInput = 6144,
    EngramOutput = 25_600,
    Window = 128,
    TopK = 512,
    CandidateBlocks = 2048,
    CandidateBlock = 8
];

pub const LAYERS: usize = 40;
pub const EPSILON: usize = 1e-20_f32.to_bits() as usize;
pub const HC_EPSILON: usize = 1e-6_f32.to_bits() as usize;
pub const ENGRAM_CLAMP: usize = 1e-6_f32.to_bits() as usize;
pub const HC_SINKHORN_ITERS: usize = 20;
pub const SWIGLU_UPPER: usize = 10.0_f32.to_bits() as usize;
pub const SWIGLU_LOWER: usize = (-10.0_f32).to_bits() as usize;
pub const ROUTE_SCALE: usize = 1.5_f32.to_bits() as usize;
pub const ATTN_SCALE: usize = 0.044_194_173_f32.to_bits() as usize;
pub const ROPE_THETA: f32 = 10_000.0;
pub const COMPRESS_ROPE_THETA: f32 = 160_000.0;
pub const KV_SOURCE_LAYERS: [usize; 4] = [2, 8, 14, 20];
pub const INDEX_SOURCE_LAYERS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
pub const ENGRAM_LAYERS: [usize; 2] = [1, 14];

pub type Mxfp8Weight<In, Out, X = Dram, C = Chip> = Scaled<
    <X as Memory>::Tensor<f8e4m3, C, m![Out, In]>,
    <X as Memory>::Tensor<bf16, C, m![Out / 32, In / 32]>,
    { Quantization::MXFP8 },
>;

pub type Mxfp4Weight<In, Out, X = Dram, C = Chip> = Scaled<
    <X as Memory>::Tensor<f4e2m1, C, m![Out, In]>,
    <X as Memory>::Tensor<bf16, C, m![Out, In / 32]>,
    { Quantization::MXFP4 },
>;

pub type Mxfp8Linear<In, Out, X = Dram, C = Chip> = Linear<Mxfp8Weight<In, Out, X, C>>;
pub type Mxfp4Linear<In, Out, X = Dram, C = Chip> = Linear<Mxfp4Weight<In, Out, X, C>>;
pub type Bf16Linear<In, Out, X = Dram, C = Chip> =
    Linear<<X as Memory>::Tensor<bf16, C, m![Out, In]>>;
pub type F32Linear<In, Out, X = Dram, C = Chip> =
    Linear<<X as Memory>::Tensor<f32, C, m![Out, In]>>;
pub type Norm<W, X = Dram, C = Chip> = RmsNorm<
    W,
    F32<EPSILON>,
    C,
    Parameter<m![W], C, <X as Memory>::Tensor<bf16, C, m![W]>>,
    EPSILON,
>;

pub type StreamHc<X = Dram, C = Chip> = HyperConnection<
    <X as Memory>::Tensor<f32, C, m![MixWidth, StreamHidden]>,
    <X as Memory>::Tensor<f32, C, m![MixWidth]>,
    <X as Memory>::Tensor<f32, C, m![MixScales]>,
>;

pub type LayerEngram<X = Dram, C = Chip> = Engram<
    Mxfp8Linear<EngramInput, EngramOutput, X, C>,
    <X as Memory>::Tensor<bf16, C, m![Streams, Hidden]>,
>;

pub type Ratio2Compressor<X = Dram, C = Chip> =
    Compressor<F32Linear<Hidden, Head, X, C>, F32Linear<Hidden, Head, X, C>, Norm<Head, X, C>>;

pub type Ratio1Compressor<X = Dram, C = Chip> =
    Compressor<Bf16Linear<Hidden, Head, X, C>, (), Norm<Head, X, C>>;

pub type SourceIndexer<X = Dram, C = Chip> = Indexer<
    Mxfp8Linear<QueryRank, IndexQueryWidth, X, C>,
    Bf16Linear<Hidden, IndexHeads, X, C>,
    Bf16Linear<Head, IndexHead, X, C>,
    Norm<IndexHead, X, C>,
>;

pub type ConsumerIndexer<X = Dram, C = Chip> = Indexer<
    Mxfp8Linear<QueryRank, IndexQueryWidth, X, C>,
    Bf16Linear<Hidden, IndexHeads, X, C>,
    (),
    (),
>;

#[derive(DeviceSend, Transfer)]
pub struct Expert<W1, W2, W3> {
    pub w1: W1,
    pub w2: W2,
    pub w3: W3,
}

#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct RouterGate<W, B> {
    pub weight: W,
    pub bias: B,
}

#[derive(DeviceSend, Transfer)]
pub struct MoeBlock<Gate, Routed, Shared, const N: usize> {
    pub gate: Gate,
    pub experts: [Routed; N],
    pub shared_experts: Shared,
}

#[derive(DeviceSend, Transfer)]
pub struct Csa2Attention<Sink, WqA, QNorm, WqB, Wkv, KvNorm, WoA, WoB, Comp, Idx> {
    pub attn_sink: Sink,
    pub wq_a: WqA,
    pub q_norm: QNorm,
    pub wq_b: WqB,
    pub wkv: Wkv,
    pub kv_norm: KvNorm,
    pub wo_a: WoA,
    pub wo_b: WoB,
    pub compressor: Comp,
    pub indexer: Idx,
}

#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Layer<Eng, HcA, ANorm, Attn, HcF, FNorm, Ffn> {
    pub engram: Eng,
    pub hc_attn: HcA,
    pub attn_norm: ANorm,
    pub attn: Attn,
    pub hc_ffn: HcF,
    pub ffn_norm: FNorm,
    pub ffn: Ffn,
}

#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct DeepseekV41ForCausalLM<
    Embed,
    L0,
    L1,
    C2aSrc,
    L14,
    L20,
    C1aIdx,
    Consumer,
    FinalNorm,
    HeadProj,
> {
    pub embed: Embed,
    pub layer_0: L0,
    pub layer_1: L1,
    pub c2a_sources: [C2aSrc; 2],
    pub layer_14: L14,
    pub layer_20: L20,
    pub c1a_indexers: [C1aIdx; 4],
    pub consumers: [Consumer; 30],
    pub norm: FinalNorm,
    pub head: HeadProj,
}

pub type RoutedExpert<X = Dram, C = Chip> = Expert<
    Mxfp4Linear<Hidden, Intermediate, X, C>,
    Mxfp4Linear<Intermediate, Hidden, X, C>,
    Mxfp4Linear<Hidden, Intermediate, X, C>,
>;

pub type SharedExpert<X = Dram, C = Chip> = Expert<
    Mxfp8Linear<Hidden, Intermediate, X, C>,
    Mxfp8Linear<Intermediate, Hidden, X, C>,
    Mxfp8Linear<Hidden, Intermediate, X, C>,
>;

pub type LayerMoe<X = Dram, C = Chip> = MoeBlock<
    RouterGate<
        <X as Memory>::Tensor<bf16, C, m![Experts, Hidden]>,
        <X as Memory>::Tensor<f32, C, m![Experts]>,
    >,
    RoutedExpert<X, C>,
    SharedExpert<X, C>,
    { Experts::SIZE },
>;

pub type LayerAttn<Comp, Idx, X = Dram, C = Chip> = Csa2Attention<
    <X as Memory>::Tensor<f32, C, m![Heads, 1 # 8]>,
    Mxfp8Linear<Hidden, QueryRank, X, C>,
    Norm<QueryRank, X, C>,
    Mxfp8Linear<QueryRank, QueryWidth, X, C>,
    Mxfp8Linear<Hidden, Head, X, C>,
    Norm<Head, X, C>,
    Mxfp8Linear<GroupInput, OutputWidth, X, C>,
    Mxfp8Linear<OutputWidth, Hidden, X, C>,
    Comp,
    Idx,
>;

pub type BackboneLayer<Eng, Comp, Idx, X = Dram, C = Chip> = Layer<
    Eng,
    StreamHc<X, C>,
    Norm<Hidden, X, C>,
    LayerAttn<Comp, Idx, X, C>,
    StreamHc<X, C>,
    Norm<Hidden, X, C>,
    LayerMoe<X, C>,
>;

pub type Model<X = Dram, C = Chip> = DeepseekV41ForCausalLM<
    Embedding<
        Vocabulary,
        Hidden,
        C,
        Parameter<
            m![Vocabulary, Hidden],
            C,
            <X as Memory>::Tensor<bf16, C, m![Vocabulary, Hidden]>,
        >,
    >,
    BackboneLayer<(), (), (), X, C>,
    BackboneLayer<LayerEngram<X, C>, (), (), X, C>,
    BackboneLayer<(), Ratio2Compressor<X, C>, SourceIndexer<X, C>, X, C>,
    BackboneLayer<LayerEngram<X, C>, Ratio2Compressor<X, C>, SourceIndexer<X, C>, X, C>,
    BackboneLayer<(), Ratio1Compressor<X, C>, SourceIndexer<X, C>, X, C>,
    BackboneLayer<(), (), ConsumerIndexer<X, C>, X, C>,
    BackboneLayer<(), (), (), X, C>,
    Norm<Hidden, X, C>,
    F32Linear<Hidden, Vocabulary, X, C>,
>;

/// Sequential clamped SwiGLU expert: `w2(silu(min(w1(x), 10)) * clamp(w3(x), -10, 10))`.
impl<R: AxisName, C: M, W1, W2, W3> Module<&HbmTensor<bf16, C, m![R, Hidden]>>
    for Expert<W1, W2, W3>
where
    W1: for<'a> Module<
            &'a HbmTensor<bf16, C, m![R, Hidden]>,
            Output = HbmTensor<bf16, C, m![R, Intermediate]>,
        >,
    W3: for<'a> Module<
            &'a HbmTensor<bf16, C, m![R, Hidden]>,
            Output = HbmTensor<bf16, C, m![R, Intermediate]>,
        >,
    W2: for<'a> Module<
            &'a HbmTensor<bf16, C, m![R, Intermediate]>,
            Output = HbmTensor<bf16, C, m![R, Hidden]>,
        >,
{
    type Output = HbmTensor<bf16, C, m![R, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, C, m![R, Hidden]>,
    ) -> Self::Output {
        let gate = self.w1.forward(&mut *device, input);
        let up = self.w3.forward(&mut *device, input);
        let mid = SwiGlu.forward(
            &mut *device,
            (&gate, &up, F32::<SWIGLU_LOWER>, F32::<SWIGLU_UPPER>),
        );
        self.w2.forward(device, &mid)
    }
}

/// Weighted clamped SwiGLU expert (`weights` scales `silu(gate) * up` BEFORE `w2`, matching PyTorch 1:1).
impl<R: AxisName, C: M, W1, W2, W3>
    Module<(
        &HbmTensor<bf16, C, m![R, Hidden]>,
        &HbmTensor<bf16, C, m![R, Intermediate]>,
    )> for Expert<W1, W2, W3>
where
    W1: for<'a> Module<
            &'a HbmTensor<bf16, C, m![R, Hidden]>,
            Output = HbmTensor<bf16, C, m![R, Intermediate]>,
        >,
    W3: for<'a> Module<
            &'a HbmTensor<bf16, C, m![R, Hidden]>,
            Output = HbmTensor<bf16, C, m![R, Intermediate]>,
        >,
    W2: for<'a> Module<
            &'a HbmTensor<bf16, C, m![R, Intermediate]>,
            Output = HbmTensor<bf16, C, m![R, Hidden]>,
        >,
{
    type Output = HbmTensor<bf16, C, m![R, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, weight_broadcast): (
            &HbmTensor<bf16, C, m![R, Hidden]>,
            &HbmTensor<bf16, C, m![R, Intermediate]>,
        ),
    ) -> Self::Output {
        let gate = self.w1.forward(&mut *device, input);
        let up = self.w3.forward(&mut *device, input);
        let mid = SwiGlu.forward(
            &mut *device,
            (&gate, &up, F32::<SWIGLU_LOWER>, F32::<SWIGLU_UPPER>),
        );
        let weighted = elementwise::mul(&mut *device, (&mid, weight_broadcast));
        self.w2.forward(device, &weighted)
    }
}

/// Sequential `sqrt(softplus(x @ weight^T))` bias-guided Top-6 router gate.
impl<R: AxisName, C: M>
    Module<(
        &HbmTensor<bf16, C, m![R, Hidden]>,
        &RouterTopK<Experts, Activated, C>,
    )> for RouterGate<HbmTensor<bf16, C, m![Experts, Hidden]>, HbmTensor<f32, C, m![Experts]>>
{
    type Output = (
        linear::experts::Indices<R, Activated, C>,
        routing::Probabilities<R, Activated, C>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (input, topk): (
            &HbmTensor<bf16, C, m![R, Hidden]>,
            &RouterTopK<Experts, Activated, C>,
        ),
    ) -> Self::Output {
        let x_f32: HbmTensor<f32, C, m![R, Hidden]> = elementwise::cast(&mut *device, input);
        let w_f32: HbmTensor<f32, C, m![Experts, Hidden]> =
            elementwise::cast(&mut *device, &self.weight);
        let logits = linear::linear(&mut *device, (&x_f32, &w_f32, &()));
        let sp = activation::softplus(&mut *device, &logits);
        let scores = elementwise::sqrt(&mut *device, &sp);
        topk.forward(device, (&scores, &self.bias, F32::<ROUTE_SCALE>))
    }
}

/// Sequential single-row CSA2 latent sparse attention (`wq_a -> q_norm -> wq_b`, `wkv -> kv_norm ->
/// 1x32 FP8 quant`, `sparse_attn` with `attn_sink`).
impl<Selected: AxisName, C: M + 'static, Comp, Idx>
    Module<(
        &HbmTensor<bf16, C, m![Single, Hidden]>,
        &HbmTensor<bf16, C, m![Selected, Head]>,
        &HbmTensor<i32, C, m![Selected]>,
    )> for LayerAttn<Comp, Idx, Dram, C>
{
    type Output = (
        HbmTensor<bf16, C, m![Single, QueryRank]>,
        HbmTensor<bf16, C, m![Single, Head]>,
        HbmTensor<bf16, C, m![Heads, Head]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (x, kv_selected, topk_idxs): (
            &HbmTensor<bf16, C, m![Single, Hidden]>,
            &HbmTensor<bf16, C, m![Selected, Head]>,
            &HbmTensor<i32, C, m![Selected]>,
        ),
    ) -> Self::Output {
        let q_raw = self.wq_a.forward(&mut *device, x);
        let qr = self.q_norm.forward(&mut *device, &q_raw);
        let q_flat = self.wq_b.forward(&mut *device, &qr);
        let q_heads: HbmTensor<bf16, C, m![Heads, Head]> = shape::reshape(&mut *device, q_flat);

        let kv_raw = self.wkv.forward(&mut *device, x);
        let kv_norm = self.kv_norm.forward(&mut *device, &kv_raw);
        let kv_quant: HbmTensor<bf16, C, m![Single, Head]> =
            quantization::quantize(&mut *device, (&kv_norm, [(); 32]));

        let o = attention::scaled_dot_product_attention(
            device,
            (
                &q_heads,
                kv_selected,
                topk_idxs,
                &self.attn_sink,
                F32::<ATTN_SCALE>,
            ),
        );
        (qr, kv_quant, o)
    }
}
