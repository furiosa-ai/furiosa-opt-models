//! Decoders that interleave attention with state-space or linear-attention mixers.

use super::attention::Qwen2Layer;
use crate::load::Load;
use crate::modules::{
    attention, feedforward, language, mixing, recurrent, residual, sharing, speculative,
    transformer,
};
use crate::{Either, Interleave, Module};
use furiosa_opt_std::prelude::{Device, DeviceSend};

pub mod bamba;

#[derive(DeviceSend, Load)]
pub struct ParallelMixer<Attention, Recurrent, Merge> {
    #[load(rename = "")]
    pub attention: Attention,
    #[load(rename = "")]
    pub recurrent: Recurrent,
    #[load(rename = "")]
    pub merge: Merge,
}

impl<
    'x,
    's,
    X,
    A,
    R,
    O,
    AttentionState,
    RecurrentState,
    MergeState,
    Attention,
    Recurrent,
    Merge,
    Env: Copy,
> Module<&'x X, Env, &'s mut ((AttentionState, RecurrentState), MergeState)>
    for ParallelMixer<Attention, Recurrent, Merge>
where
    Attention: Module<&'x X, Env, &'s mut AttentionState, Output = A>,
    Recurrent: Module<&'x X, Env, &'s mut RecurrentState, Output = R>,
    Merge: for<'a, 'r> Module<(&'a A, &'r R), Env, &'s mut MergeState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        ((attention, recurrent), merge): &'s mut ((AttentionState, RecurrentState), MergeState),
        input: &'x X,
    ) -> O {
        let attended = self.attention.forward(&mut *device, env, attention, input);
        let mixed = self.recurrent.forward(&mut *device, env, recurrent, input);
        self.merge.forward(device, env, merge, (&attended, &mixed))
    }
}

#[derive(Clone, DeviceSend, Load)]
pub struct BatchHead<Head> {
    #[load(rename = "")]
    pub head: Head,
}

impl<'s, I, O, HeadState, Head, const N: usize, Env: Copy>
    Module<[I; N], Env, &'s mut [HeadState; N]> for BatchHead<Head>
where
    Head: Module<I, Env, &'s mut HeadState, Output = O>,
{
    type Output = [O; N];

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        state: &'s mut [HeadState; N],
        inputs: [I; N],
    ) -> [O; N] {
        let mut slots = state.iter_mut();
        inputs.map(|input| {
            let slot = slots.next().expect("one slot for each input");
            self.head.forward(&mut *device, env, slot, input)
        })
    }
}

/// Source: vLLM `vllm/model_executor/models/bailing_moe_v3.py`.
pub type BailingMoeV3ForCausalLM<
    Embedding,
    Projection,
    Write,
    Attend,
    Project,
    Mlp,
    Router,
    Experts,
    Weighting,
    SharedMlp,
    Add,
    Norm,
    InputProjection,
    Convolution,
    QkNorm,
    Recurrence,
    OutputGate,
    OutputProjection,
    Head,
    const ATTENTION_LAYERS: usize,
    const RECURRENT_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = language::Hybrid<
    Embedding,
    [transformer::PreNorm<
        attention::Latent<Projection, Write, Attend, Project>,
        Either<
            Mlp,
            feedforward::Moe<feedforward::Routed<Router, Experts, Weighting>, SharedMlp, Add>,
        >,
        Norm,
        Add,
    >; ATTENTION_LAYERS],
    [transformer::PreNorm<
        recurrent::GatedDelta<
            InputProjection,
            Convolution,
            QkNorm,
            Recurrence,
            OutputGate,
            OutputProjection,
        >,
        Either<
            Mlp,
            feedforward::Moe<feedforward::Routed<Router, Experts, Weighting>, SharedMlp, Add>,
        >,
        Norm,
        Add,
    >; RECURRENT_LAYERS],
    Norm,
    Head,
    ORDER,
>;

/// Source: vLLM `vllm/model_executor/models/falcon_h1.py`.
pub type FalconH1ForCausalLM<
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    InputProjection,
    Convolution,
    Selection,
    Time,
    Recurrence,
    OutputGate,
    OutputProjection,
    Add,
    Mlp,
    Norm,
    Head,
    const DEPTH: usize,
> = language::Decoder<
    Embedding,
    [transformer::PreNorm<
        ParallelMixer<
            attention::Cached<Qkv, Position, Write, Read, Attend, Project>,
            recurrent::Mamba<
                InputProjection,
                Convolution,
                Selection,
                Time,
                Recurrence,
                OutputGate,
                OutputProjection,
            >,
            Add,
        >,
        Mlp,
        Norm,
        Add,
    >; DEPTH],
    Norm,
    Head,
>;

/// Source: vLLM `vllm/models/glm5next/__init__.py`.
pub type Glm5NextForCausalLM<
    Embedding,
    Expand,
    Projection,
    Write,
    Select,
    Attend,
    Project,
    Mlp,
    Router,
    Experts,
    Weighting,
    SharedMlp,
    Add,
    Norm,
    Merge,
    InputProjection,
    Convolution,
    QkNorm,
    Recurrence,
    OutputGate,
    OutputProjection,
    Head,
    const FIRST_LAYERS: usize,
    const SECOND_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = language::CausalLm<
    Embedding,
    mixing::HyperBody<
        Expand,
        Interleave<
            (
                [mixing::HyperConnection<
                    transformer::PreNorm<
                        attention::Sparse<Projection, Write, Select, Attend, Project>,
                        Either<
                            Mlp,
                            feedforward::Moe<
                                feedforward::Routed<Router, Experts, Weighting>,
                                SharedMlp,
                                Add,
                            >,
                        >,
                        Norm,
                        Add,
                    >,
                    Merge,
                    Expand,
                >; FIRST_LAYERS],
                [mixing::HyperConnection<
                    transformer::PreNorm<
                        recurrent::GatedDelta<
                            InputProjection,
                            Convolution,
                            QkNorm,
                            Recurrence,
                            OutputGate,
                            OutputProjection,
                        >,
                        Either<
                            Mlp,
                            feedforward::Moe<
                                feedforward::Routed<Router, Experts, Weighting>,
                                SharedMlp,
                                Add,
                            >,
                        >,
                        Norm,
                        Add,
                    >,
                    Merge,
                    Expand,
                >; SECOND_LAYERS],
            ),
            ORDER,
        >,
    >,
    Norm,
    Head,
>;

/// Source: SGLang `python/sglang/srt/models/glm5_next_nextn.py`.
pub type Glm5NextForConditionalGenerationNextN<
    Embedding,
    Join,
    DraftProjection,
    Expand,
    Projection,
    Write,
    Select,
    Attend,
    Project,
    Mlp,
    Router,
    Experts,
    Weighting,
    SharedMlp,
    Add,
    Norm,
    Merge,
    InputProjection,
    Convolution,
    QkNorm,
    Recurrence,
    OutputGate,
    OutputProjection,
    Head,
    const FIRST_LAYERS: usize,
    const SECOND_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = speculative::Indexed<
    language::Features<
        speculative::Embedding<Embedding, Join, DraftProjection>,
        mixing::HyperBody<
            Expand,
            Interleave<
                (
                    [mixing::HyperConnection<
                        transformer::PreNorm<
                            attention::Sparse<Projection, Write, Select, Attend, Project>,
                            Either<
                                Mlp,
                                feedforward::Moe<
                                    feedforward::Routed<Router, Experts, Weighting>,
                                    SharedMlp,
                                    Add,
                                >,
                            >,
                            Norm,
                            Add,
                        >,
                        Merge,
                        Expand,
                    >; FIRST_LAYERS],
                    [mixing::HyperConnection<
                        transformer::PreNorm<
                            recurrent::GatedDelta<
                                InputProjection,
                                Convolution,
                                QkNorm,
                                Recurrence,
                                OutputGate,
                                OutputProjection,
                            >,
                            Either<
                                Mlp,
                                feedforward::Moe<
                                    feedforward::Routed<Router, Experts, Weighting>,
                                    SharedMlp,
                                    Add,
                                >,
                            >,
                            Norm,
                            Add,
                        >,
                        Merge,
                        Expand,
                    >; SECOND_LAYERS],
                ),
                ORDER,
            >,
        >,
        Head,
    >,
>;

/// Source: vLLM `vllm/model_executor/models/granitemoehybrid.py`.
pub type GraniteMoeHybridForCausalLM<
    Embedding,
    Norm,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Add,
    InputProjection,
    Convolution,
    Selection,
    Time,
    Recurrence,
    OutputGate,
    OutputProjection,
    Mlp,
    Head,
    const ATTENTION_LAYERS: usize,
    const RECURRENT_LAYERS: usize,
    const FEEDFORWARD_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = language::CausalLm<
    Embedding,
    crate::Interleave<
        (
            [residual::Residual<
                Norm,
                attention::Cached<Qkv, Position, Write, Read, Attend, Project>,
                Add,
            >; ATTENTION_LAYERS],
            [residual::Residual<
                Norm,
                recurrent::Mamba<
                    InputProjection,
                    Convolution,
                    Selection,
                    Time,
                    Recurrence,
                    OutputGate,
                    OutputProjection,
                >,
                Add,
            >; RECURRENT_LAYERS],
            [feedforward::Layer<Norm, Mlp, Add>; FEEDFORWARD_LAYERS],
        ),
        ORDER,
    >,
    Norm,
    Head,
>;

/// Source: vLLM `vllm/models/inkling/__init__.py`.
pub type InklingForCausalLM<
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Router,
    Experts,
    Weighting,
    SharedMlp,
    Add,
    Norm,
    InputProjection,
    Multiply,
    Convolution,
    OutputProjection,
    Head,
    const FIRST_LAYERS: usize,
    const SECOND_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = Lfm2ForCausalLM<
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Either<Mlp, feedforward::Moe<feedforward::Routed<Router, Experts, Weighting>, SharedMlp, Add>>,
    Norm,
    Add,
    InputProjection,
    Multiply,
    Convolution,
    OutputProjection,
    Head,
    FIRST_LAYERS,
    SECOND_LAYERS,
    ORDER,
>;

/// Source: SGLang `python/sglang/srt/models/inkling.py`.
pub type InklingForConditionalGenerationMTP<
    Embedding,
    Join,
    DraftProjection,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Router,
    Experts,
    Weighting,
    SharedMlp,
    Add,
    Norm,
    InputProjection,
    Multiply,
    Convolution,
    OutputProjection,
    Head,
    const FIRST_LAYERS: usize,
    const SECOND_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = speculative::Indexed<
    language::Features<
        speculative::Embedding<Embedding, Join, DraftProjection>,
        Interleave<
            (
                [Qwen2Layer<
                    Qkv,
                    Position,
                    Write,
                    Read,
                    Attend,
                    Project,
                    Either<
                        Mlp,
                        feedforward::Moe<
                            feedforward::Routed<Router, Experts, Weighting>,
                            SharedMlp,
                            Add,
                        >,
                    >,
                    Norm,
                    Add,
                >; FIRST_LAYERS],
                [transformer::PreNorm<
                    recurrent::ShortConvolution<
                        InputProjection,
                        Multiply,
                        Convolution,
                        OutputProjection,
                    >,
                    Either<
                        Mlp,
                        feedforward::Moe<
                            feedforward::Routed<Router, Experts, Weighting>,
                            SharedMlp,
                            Add,
                        >,
                    >,
                    Norm,
                    Add,
                >; SECOND_LAYERS],
            ),
            ORDER,
        >,
        Head,
    >,
>;

/// Source: vLLM `vllm/model_executor/models/interns2_mobius.py`.
pub type InternS2MobiusMTP<
    Embedding,
    Join,
    DraftProjection,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Router,
    Experts,
    Weighting,
    SharedMlp,
    Add,
    Norm,
    InputProjection,
    Convolution,
    QkNorm,
    Recurrence,
    OutputGate,
    OutputProjection,
    Head,
    const FIRST_LAYERS: usize,
    const SECOND_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = speculative::Indexed<
    language::Features<
        speculative::Embedding<Embedding, Join, DraftProjection>,
        Interleave<
            (
                [Qwen2Layer<
                    Qkv,
                    Position,
                    Write,
                    Read,
                    Attend,
                    Project,
                    Either<
                        Mlp,
                        feedforward::Moe<
                            feedforward::Routed<Router, Experts, Weighting>,
                            SharedMlp,
                            Add,
                        >,
                    >,
                    Norm,
                    Add,
                >; FIRST_LAYERS],
                [transformer::PreNorm<
                    recurrent::GatedDelta<
                        InputProjection,
                        Convolution,
                        QkNorm,
                        Recurrence,
                        OutputGate,
                        OutputProjection,
                    >,
                    Either<
                        Mlp,
                        feedforward::Moe<
                            feedforward::Routed<Router, Experts, Weighting>,
                            SharedMlp,
                            Add,
                        >,
                    >,
                    Norm,
                    Add,
                >; SECOND_LAYERS],
            ),
            ORDER,
        >,
        Head,
    >,
>;

/// Source: vLLM `vllm/model_executor/models/jamba.py`.
pub type JambaForCausalLM<
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Router,
    Experts,
    Weighting,
    SharedMlp,
    Add,
    Norm,
    InputProjection,
    Convolution,
    Selection,
    Time,
    Recurrence,
    OutputGate,
    OutputProjection,
    Head,
    const ATTENTION_LAYERS: usize,
    const RECURRENT_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = language::Hybrid<
    Embedding,
    [Qwen2Layer<
        Qkv,
        Position,
        Write,
        Read,
        Attend,
        Project,
        Either<
            Mlp,
            feedforward::Moe<feedforward::Routed<Router, Experts, Weighting>, SharedMlp, Add>,
        >,
        Norm,
        Add,
    >; ATTENTION_LAYERS],
    [transformer::PreNorm<
        recurrent::Mamba<
            InputProjection,
            Convolution,
            Selection,
            Time,
            Recurrence,
            OutputGate,
            OutputProjection,
        >,
        Either<
            Mlp,
            feedforward::Moe<feedforward::Routed<Router, Experts, Weighting>, SharedMlp, Add>,
        >,
        Norm,
        Add,
    >; RECURRENT_LAYERS],
    Norm,
    Head,
    ORDER,
>;

/// Source: vLLM `vllm/model_executor/models/jamba.py`.
pub type JambaForSequenceClassification<
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Router,
    Experts,
    Weighting,
    SharedMlp,
    Add,
    Norm,
    InputProjection,
    Convolution,
    Selection,
    Time,
    Recurrence,
    OutputGate,
    OutputProjection,
    Pool,
    Score,
    const FIRST_LAYERS: usize,
    const SECOND_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = language::Pooler<
    language::Backbone<
        Embedding,
        Interleave<
            (
                [Qwen2Layer<
                    Qkv,
                    Position,
                    Write,
                    Read,
                    Attend,
                    Project,
                    Either<
                        Mlp,
                        feedforward::Moe<
                            feedforward::Routed<Router, Experts, Weighting>,
                            SharedMlp,
                            Add,
                        >,
                    >,
                    Norm,
                    Add,
                >; FIRST_LAYERS],
                [transformer::PreNorm<
                    recurrent::Mamba<
                        InputProjection,
                        Convolution,
                        Selection,
                        Time,
                        Recurrence,
                        OutputGate,
                        OutputProjection,
                    >,
                    Either<
                        Mlp,
                        feedforward::Moe<
                            feedforward::Routed<Router, Experts, Weighting>,
                            SharedMlp,
                            Add,
                        >,
                    >,
                    Norm,
                    Add,
                >; SECOND_LAYERS],
            ),
            ORDER,
        >,
    >,
    BatchHead<language::SequenceHead<Pool, Score>>,
>;

/// Source: vLLM `vllm/models/kimi_k3/nvidia/dspark_mla.py`.
pub type K3DSparkModel<
    Embedding,
    Join,
    DraftProjection,
    Expand,
    Projection,
    Write,
    Attend,
    Project,
    Mlp,
    Router,
    Experts,
    Weighting,
    SharedMlp,
    Add,
    Norm,
    Merge,
    InputProjection,
    Convolution,
    QkNorm,
    Recurrence,
    OutputGate,
    OutputProjection,
    Head,
    const FIRST_LAYERS: usize,
    const SECOND_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = language::Features<
    speculative::Embedding<Embedding, Join, DraftProjection>,
    mixing::HyperBody<
        Expand,
        Interleave<
            (
                [mixing::HyperConnection<
                    transformer::PreNorm<
                        attention::Latent<Projection, Write, Attend, Project>,
                        Either<
                            Mlp,
                            feedforward::Moe<
                                feedforward::Routed<Router, Experts, Weighting>,
                                SharedMlp,
                                Add,
                            >,
                        >,
                        Norm,
                        Add,
                    >,
                    Merge,
                    Expand,
                >; FIRST_LAYERS],
                [mixing::HyperConnection<
                    transformer::PreNorm<
                        recurrent::GatedDelta<
                            InputProjection,
                            Convolution,
                            QkNorm,
                            Recurrence,
                            OutputGate,
                            OutputProjection,
                        >,
                        Either<
                            Mlp,
                            feedforward::Moe<
                                feedforward::Routed<Router, Experts, Weighting>,
                                SharedMlp,
                                Add,
                            >,
                        >,
                        Norm,
                        Add,
                    >,
                    Merge,
                    Expand,
                >; SECOND_LAYERS],
            ),
            ORDER,
        >,
    >,
    Head,
>;

/// Source: SGLang `python/sglang/srt/models/kimi_k3.py`.
pub type KimiK3LinearForCausalLM<
    Embedding,
    Expand,
    Projection,
    Write,
    Attend,
    Project,
    Mlp,
    Router,
    Experts,
    Weighting,
    SharedMlp,
    Add,
    Norm,
    Merge,
    InputProjection,
    Convolution,
    QkNorm,
    Recurrence,
    OutputGate,
    OutputProjection,
    Head,
    const FIRST_LAYERS: usize,
    const SECOND_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = language::CausalLm<
    Embedding,
    mixing::HyperBody<
        Expand,
        Interleave<
            (
                [mixing::HyperConnection<
                    transformer::PreNorm<
                        attention::Latent<Projection, Write, Attend, Project>,
                        Either<
                            Mlp,
                            feedforward::Moe<
                                feedforward::Routed<Router, Experts, Weighting>,
                                SharedMlp,
                                Add,
                            >,
                        >,
                        Norm,
                        Add,
                    >,
                    Merge,
                    Expand,
                >; FIRST_LAYERS],
                [mixing::HyperConnection<
                    transformer::PreNorm<
                        recurrent::GatedDelta<
                            InputProjection,
                            Convolution,
                            QkNorm,
                            Recurrence,
                            OutputGate,
                            OutputProjection,
                        >,
                        Either<
                            Mlp,
                            feedforward::Moe<
                                feedforward::Routed<Router, Experts, Weighting>,
                                SharedMlp,
                                Add,
                            >,
                        >,
                        Norm,
                        Add,
                    >,
                    Merge,
                    Expand,
                >; SECOND_LAYERS],
            ),
            ORDER,
        >,
    >,
    Norm,
    Head,
>;

/// Source: SGLang `python/sglang/srt/models/lfm2.py`.
pub type Lfm2BidirectionalModel<
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    InputProjection,
    Multiply,
    Convolution,
    OutputProjection,
    Pool,
    const FIRST_LAYERS: usize,
    const SECOND_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = language::Pooler<
    language::Normalized<
        language::Backbone<
            Embedding,
            Interleave<
                (
                    [Qwen2Layer<Qkv, Position, Write, Read, Attend, Project, Mlp, Norm, Add>;
                        FIRST_LAYERS],
                    [transformer::PreNorm<
                        recurrent::ShortConvolution<
                            InputProjection,
                            Multiply,
                            Convolution,
                            OutputProjection,
                        >,
                        Mlp,
                        Norm,
                        Add,
                    >; SECOND_LAYERS],
                ),
                ORDER,
            >,
        >,
        Norm,
    >,
    BatchHead<Pool>,
>;

/// Source: vLLM `vllm/model_executor/models/lfm2.py`.
type Lfm2Body<
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    InputProjection,
    Multiply,
    Convolution,
    OutputProjection,
    const FIRST_LAYERS: usize,
    const SECOND_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = language::Normalized<
    language::Backbone<
        Embedding,
        Interleave<
            (
                [Qwen2Layer<Qkv, Position, Write, Read, Attend, Project, Mlp, Norm, Add>;
                    FIRST_LAYERS],
                [transformer::PreNorm<
                    recurrent::ShortConvolution<
                        InputProjection,
                        Multiply,
                        Convolution,
                        OutputProjection,
                    >,
                    Mlp,
                    Norm,
                    Add,
                >; SECOND_LAYERS],
            ),
            ORDER,
        >,
    >,
    Norm,
>;

/// Source: vLLM `vllm/model_executor/models/lfm2.py`.
pub type Lfm2ForCausalLM<
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    InputProjection,
    Multiply,
    Convolution,
    OutputProjection,
    Head,
    const FIRST_LAYERS: usize,
    const SECOND_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = language::Readout<
    Lfm2Body<
        Embedding,
        Qkv,
        Position,
        Write,
        Read,
        Attend,
        Project,
        Mlp,
        Norm,
        Add,
        InputProjection,
        Multiply,
        Convolution,
        OutputProjection,
        FIRST_LAYERS,
        SECOND_LAYERS,
        ORDER,
    >,
    Head,
>;

/// Source: vLLM `vllm/model_executor/models/colbert.py`.
pub type ColBERTLfm2Model<
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    InputProjection,
    Multiply,
    Convolution,
    OutputProjection,
    MultiVector,
    const FIRST_LAYERS: usize,
    const SECOND_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = language::Pooler<
    Lfm2Body<
        Embedding,
        Qkv,
        Position,
        Write,
        Read,
        Attend,
        Project,
        Mlp,
        Norm,
        Add,
        InputProjection,
        Multiply,
        Convolution,
        OutputProjection,
        FIRST_LAYERS,
        SECOND_LAYERS,
        ORDER,
    >,
    BatchHead<MultiVector>,
>;

/// Source: vLLM `vllm/model_executor/models/olmo_hybrid.py`.
pub type OlmoHybridForCausalLM<
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    InputProjection,
    Convolution,
    QkNorm,
    Recurrence,
    OutputGate,
    OutputProjection,
    Head,
    const ATTENTION_LAYERS: usize,
    const RECURRENT_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = language::Hybrid<
    Embedding,
    [Qwen2Layer<Qkv, Position, Write, Read, Attend, Project, Mlp, Norm, Add>; ATTENTION_LAYERS],
    [transformer::PreNorm<
        recurrent::GatedDelta<
            InputProjection,
            Convolution,
            QkNorm,
            Recurrence,
            OutputGate,
            OutputProjection,
        >,
        Mlp,
        Norm,
        Add,
    >; RECURRENT_LAYERS],
    Norm,
    Head,
    ORDER,
>;

/// Source: vLLM `vllm/model_executor/models/zamba2.py`.
pub type Zamba2ForCausalLM<
    Embedding,
    Join,
    ConditionProjection,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    InputProjection,
    Convolution,
    Selection,
    Time,
    Recurrence,
    OutputGate,
    OutputProjection,
    Head,
    const ATTENTION_LAYERS: usize,
    const RECURRENT_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = language::CausalLm<
    Embedding,
    sharing::ConditionedInterleave<
        [sharing::Conditioned<
            Join,
            ConditionProjection,
            Qwen2Layer<Qkv, Position, Write, Read, Attend, Project, Mlp, Norm, Add>,
        >; ATTENTION_LAYERS],
        [transformer::PreNorm<
            recurrent::Mamba<
                InputProjection,
                Convolution,
                Selection,
                Time,
                Recurrence,
                OutputGate,
                OutputProjection,
            >,
            Mlp,
            Norm,
            Add,
        >; RECURRENT_LAYERS],
        ORDER,
    >,
    Norm,
    Head,
>;
