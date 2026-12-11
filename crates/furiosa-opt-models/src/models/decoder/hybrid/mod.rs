//! Decoders that interleave attention with state-space or linear-attention mixers.

use super::attention::Qwen2Layer;
use crate::modules::{
    attention, feedforward, language, mixing, recurrent, residual, sharing, speculative,
    transformer,
};
use crate::{Either, Fork, Interleave, Module, Op};
use furiosa_opt_std::prelude::Device;

pub mod bamba;
pub mod qwen3_5;
pub mod qwen3_6_moe;
pub mod qwen4_35b;
pub mod qwen4_exp;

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
        residual::Sum<
            Fork<(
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
            )>,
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
    crate::Each<language::SequenceHead<Pool, Score>>,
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
    crate::Each<Pool>,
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
    crate::Each<MultiVector>,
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

pub type StepValue = usize;

#[derive(Default, Debug, PartialEq, Eq)]
pub struct StepState {
    pub counts: [usize; 6],
    pub value: StepValue,
}

#[derive(Clone, Copy, Default)]
pub struct StepLeaf(pub u8);

impl Op<StepValue> for StepLeaf {
    type Output = StepValue;
    fn forward(&self, _: &mut Device, x: StepValue) -> StepValue {
        x
    }
}

impl Op<&StepValue> for StepLeaf {
    type Output = StepValue;
    fn forward(&self, _: &mut Device, x: &StepValue) -> StepValue {
        *x
    }
}

impl Op<(&StepValue, &StepValue)> for StepLeaf {
    type Output = StepValue;
    fn forward(&self, _: &mut Device, (a, b): (&StepValue, &StepValue)) -> StepValue {
        a.wrapping_add(*b)
    }
}

impl<E> Module<StepValue, E, &mut StepState> for StepLeaf {
    type Output = StepValue;
    fn forward(&self, _: &mut Device, _: E, s: &mut StepState, x: StepValue) -> StepValue {
        if let Some(slot) = self
            .0
            .checked_sub(1)
            .and_then(|i| s.counts.get_mut(i as usize))
        {
            *slot += 1;
        }
        s.value = s.value.wrapping_add(x).wrapping_add(1);
        s.value
    }
}

impl<E> Module<(), E, &mut StepState> for StepLeaf {
    type Output = StepValue;
    fn forward(&self, _: &mut Device, _: E, s: &mut StepState, _: ()) -> StepValue {
        s.value
    }
}

impl<E> Module<(&StepValue, &StepValue), E, &mut StepState> for StepLeaf {
    type Output = StepValue;
    fn forward(&self, d: &mut Device, e: E, s: &mut StepState, (a, _): (&usize, &usize)) -> usize {
        Module::forward(self, d, e, s, *a)
    }
}

impl<E> Module<&StepValue, E, &mut StepState> for StepLeaf {
    type Output = StepValue;
    fn forward(&self, d: &mut Device, e: E, s: &mut StepState, x: &StepValue) -> StepValue {
        Module::forward(self, d, e, s, *x)
    }
}
