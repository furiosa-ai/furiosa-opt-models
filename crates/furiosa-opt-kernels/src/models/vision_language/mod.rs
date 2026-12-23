//! Vision-language families and the catalog of multimodal compositions.

use super::decoder::attention::MuseGlimmerBody;
use crate::load::Load;
use crate::modules::{
    attention, feedforward, language, mixing, multimodal, recurrent, residual, speculative,
    transformer,
};
use crate::{Branch, Either, Interleave, Layers, Module};
use furiosa_opt_std::prelude::{Device, DeviceSend};
use mllama::CrossLanguage;

pub mod gemma4_unified;
pub mod llava;
pub mod media;
pub mod mllama;
pub mod qwen3_vl;

/// Source: Transformers `src/transformers/models/emu3/modeling_emu3.py`.
pub type Emu3ForConditionalGeneration<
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
    Head,
    ImageEncoder,
    ImageDecoder,
    const DEPTH: usize,
> = (
    super::decoder::attention::Qwen2ForCausalLM<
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
        Head,
        DEPTH,
    >,
    (ImageEncoder, ImageDecoder),
);

/// Source: vLLM-Omni `vllm_omni/model_executor/models/qwen3_omni/qwen3_omni_moe_thinker.py`.
pub type Qwen3OmniMoeThinkerForConditionalGeneration<
    Embedding,
    AudioConv0,
    AudioConv1,
    AudioConv2,
    AudioGelu,
    AudioFlatten,
    AudioInput,
    AudioPosition,
    AudioPack,
    AudioQkv,
    AudioAttend,
    AudioProject,
    AudioMlp,
    AudioNorm,
    AudioAdd,
    AudioUp,
    AudioActivation,
    AudioDown,
    VisionEncoder,
    VideoEncoder,
    ProjectMedia,
    MergeMedia,
    Inject,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Router,
    Experts,
    Weighting,
    Norm,
    Add,
    Head,
    const DEEP_LAYERS: usize,
    const TEXT_TAIL: usize,
    const AUDIO_DEPTH: usize,
> = language::FeatureHead<
    language::Normalized<
        multimodal::DeepFusion<
            Embedding,
            (
                Qwen3OmniAudioEncoder<
                    AudioConv0,
                    AudioConv1,
                    AudioConv2,
                    AudioGelu,
                    AudioFlatten,
                    AudioInput,
                    AudioPosition,
                    AudioPack,
                    AudioQkv,
                    AudioAttend,
                    AudioProject,
                    AudioMlp,
                    AudioNorm,
                    AudioAdd,
                    AudioUp,
                    AudioActivation,
                    AudioDown,
                    AUDIO_DEPTH,
                >,
                (VisionEncoder, VideoEncoder),
            ),
            ProjectMedia,
            MergeMedia,
            transformer::PreNorm<
                attention::Cached<Qkv, Position, Write, Read, Attend, Project>,
                feedforward::Routed<Router, Experts, Weighting>,
                Norm,
                Add,
            >,
            Inject,
            DEEP_LAYERS,
            TEXT_TAIL,
        >,
        Norm,
    >,
    Head,
>;

/// Source: Transformers `src/transformers/models/vibevoice_asr/modeling_vibevoice_asr.py`.
pub type VibeVoiceAsrForConditionalGeneration<
    Embedding,
    AcousticEncoder,
    SemanticEncoder,
    FuseAudio,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Head,
    const DEPTH: usize,
> = AudioFlamingo3ForConditionalGeneration<
    Embedding,
    residual::Sum<(AcousticEncoder, SemanticEncoder), FuseAudio>,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Head,
    DEPTH,
>;

/// Three-stage convolutional audio frontend followed by flattening, projection, position encoding,
/// and packing.
#[derive(Clone, DeviceSend, Load)]
pub struct AudioFrontend<Conv0, Conv1, Conv2, Gelu, Flatten, InputProjection, Position, Pack> {
    #[load(rename = "")]
    pub conv0: Conv0,
    #[load(rename = "")]
    pub conv1: Conv1,
    #[load(rename = "")]
    pub conv2: Conv2,
    #[load(rename = "")]
    pub gelu: Gelu,
    #[load(rename = "")]
    pub flatten: Flatten,
    #[load(rename = "")]
    pub projection: InputProjection,
    #[load(rename = "")]
    pub position: Position,
    #[load(rename = "")]
    pub pack: Pack,
}

impl<I, Conv0, Conv1, Conv2, Gelu, Flatten, InputProjection, Position, Pack> !crate::Op<I>
    for AudioFrontend<Conv0, Conv1, Conv2, Gelu, Flatten, InputProjection, Position, Pack>
{
}

impl<
    I,
    C0,
    A0,
    C1,
    A1,
    C2,
    A2,
    Flat,
    Proj,
    Pos,
    Out,
    Conv0,
    Conv1,
    Conv2,
    Gelu,
    Flatten,
    InputProjection,
    Position,
    Pack,
    Env: Copy,
> Module<I, Env, &mut ()>
    for AudioFrontend<Conv0, Conv1, Conv2, Gelu, Flatten, InputProjection, Position, Pack>
where
    Conv0: for<'s> Module<I, Env, &'s mut (), Output = C0>,
    Gelu: for<'x, 's> Module<&'x C0, Env, &'s mut (), Output = A0>
        + for<'x, 's> Module<&'x C1, Env, &'s mut (), Output = A1>
        + for<'x, 's> Module<&'x C2, Env, &'s mut (), Output = A2>,
    Conv1: for<'x, 's> Module<&'x A0, Env, &'s mut (), Output = C1>,
    Conv2: for<'x, 's> Module<&'x A1, Env, &'s mut (), Output = C2>,
    Flatten: for<'x, 's> Module<&'x A2, Env, &'s mut (), Output = Flat>,
    InputProjection: for<'x, 's> Module<&'x Flat, Env, &'s mut (), Output = Proj>,
    Position: for<'x, 's> Module<&'x Proj, Env, &'s mut (), Output = Pos>,
    Pack: for<'x, 's> Module<&'x Pos, Env, &'s mut (), Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, env: Env, _: &mut (), input: I) -> Out {
        let hidden = self.conv0.forward(&mut *device, env, &mut (), input);
        let hidden = self.gelu.forward(&mut *device, env, &mut (), &hidden);
        let hidden = self.conv1.forward(&mut *device, env, &mut (), &hidden);
        let hidden = self.gelu.forward(&mut *device, env, &mut (), &hidden);
        let hidden = self.conv2.forward(&mut *device, env, &mut (), &hidden);
        let hidden = self.gelu.forward(&mut *device, env, &mut (), &hidden);
        let hidden = self.flatten.forward(&mut *device, env, &mut (), &hidden);
        let hidden = self.projection.forward(&mut *device, env, &mut (), &hidden);
        let hidden = self.position.forward(&mut *device, env, &mut (), &hidden);
        self.pack.forward(device, env, &mut (), &hidden)
    }
}

/// Final normalization followed by a two-layer audio output projection.
#[derive(Clone, DeviceSend, Load)]
pub struct AudioHead<Norm, Up, Activation, Down> {
    #[load(rename = "")]
    pub norm: Norm,
    #[load(rename = "")]
    pub mlp: feedforward::Mlp<Up, Activation, Down>,
}

impl<I, Norm, Up, Activation, Down> !crate::Op<I> for AudioHead<Norm, Up, Activation, Down> {}

impl<'s, I, NormOut, Out, NormState, MlpState, Norm, Up, Activation, Down, Env: Copy>
    Module<I, Env, &'s mut (NormState, MlpState)> for AudioHead<Norm, Up, Activation, Down>
where
    Norm: Module<I, Env, &'s mut NormState, Output = NormOut>,
    feedforward::Mlp<Up, Activation, Down>:
        for<'x> Module<&'x NormOut, Env, &'s mut MlpState, Output = Out>,
{
    type Output = Out;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (norm, mlp): &'s mut (NormState, MlpState),
        input: I,
    ) -> Out {
        let normalized = self.norm.forward(&mut *device, env, norm, input);
        self.mlp.forward(device, env, mlp, &normalized)
    }
}

/// Source: vLLM `vllm/model_executor/models/qwen3_omni_moe_thinker.py`, line 339.
pub(crate) type Qwen3OmniAudioEncoder<
    Conv0,
    Conv1,
    Conv2,
    Gelu,
    Flatten,
    InputProjection,
    Position,
    Pack,
    Qkv,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    OutputUp,
    Activation,
    OutputDown,
    const DEPTH: usize,
> = language::Encoder<
    AudioFrontend<Conv0, Conv1, Conv2, Gelu, Flatten, InputProjection, Position, Pack>,
    [transformer::PreNorm<attention::Full<Qkv, Attend, Project>, Mlp, Norm, Add>; DEPTH],
    AudioHead<Norm, OutputUp, Activation, OutputDown>,
>;

/// Source: vLLM `vllm/model_executor/models/qwen3_asr_forced_aligner.py`.
pub type Qwen3ASRForcedAlignerForTokenClassification<
    Embedding,
    Conv0,
    Conv1,
    Conv2,
    Gelu,
    Flatten,
    InputProjection,
    AudioPosition,
    Pack,
    AudioQkv,
    AudioAttend,
    AudioProject,
    AudioMlp,
    AudioNorm,
    AudioAdd,
    OutputUp,
    Activation,
    OutputDown,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Classify,
    const AUDIO_DEPTH: usize,
    const DEPTH: usize,
> = language::Readout<
    language::Normalized<
        multimodal::Multimodal<
            multimodal::InputEmbedding<
                Embedding,
                Qwen3OmniAudioEncoder<
                    Conv0,
                    Conv1,
                    Conv2,
                    Gelu,
                    Flatten,
                    InputProjection,
                    AudioPosition,
                    Pack,
                    AudioQkv,
                    AudioAttend,
                    AudioProject,
                    AudioMlp,
                    AudioNorm,
                    AudioAdd,
                    OutputUp,
                    Activation,
                    OutputDown,
                    AUDIO_DEPTH,
                >,
                ProjectMedia,
                MergeMedia,
            >,
            Layers<
                [transformer::PreNorm<
                    attention::Cached<Qkv, Position, Write, Read, Attend, Project>,
                    Mlp,
                    Norm,
                    Add,
                >; DEPTH],
            >,
        >,
        Norm,
    >,
    Classify,
>;

/// Source: vLLM `vllm/model_executor/models/aria.py`.
pub type AriaForConditionalGeneration<
    Embedding,
    VisionEncoder,
    ProjectMedia,
    MergeMedia,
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
    Head,
    const DEPTH: usize,
> = AudioFlamingo3ForConditionalGeneration<
    Embedding,
    VisionEncoder,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Either<Mlp, feedforward::Moe<feedforward::Routed<Router, Experts, Weighting>, SharedMlp, Add>>,
    Norm,
    Add,
    Head,
    DEPTH,
>;

/// Source: vLLM `vllm/model_executor/models/audioflamingo3.py`.
pub type AudioFlamingo3ForConditionalGeneration<
    Embedding,
    AudioEncoder,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Head,
    const DEPTH: usize,
> = language::CausalLm<
    multimodal::InputEmbedding<Embedding, AudioEncoder, ProjectMedia, MergeMedia>,
    Layers<
        [transformer::PreNorm<
            attention::Cached<Qkv, Position, Write, Read, Attend, Project>,
            Mlp,
            Norm,
            Add,
        >; DEPTH],
    >,
    Norm,
    Head,
>;

/// Source: SGLang `python/sglang/srt/models/bailing_mm.py`.
pub type BailingMM2NativeForConditionalGeneration<
    Embedding,
    VisionEncoder,
    VideoEncoder,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Head,
    const DEPTH: usize,
> = AudioFlamingo3ForConditionalGeneration<
    Embedding,
    (VisionEncoder, VideoEncoder),
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Head,
    DEPTH,
>;

/// Source: vLLM `vllm/model_executor/models/colmodernvbert.py`.
pub type ColModernVBertForRetrieval<
    Embedding,
    VisionEncoder,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    MultiVector,
    const DEPTH: usize,
> = language::Pooler<
    language::Normalized<
        multimodal::Multimodal<
            multimodal::InputEmbedding<Embedding, VisionEncoder, ProjectMedia, MergeMedia>,
            Layers<
                [transformer::PreNorm<
                    attention::Cached<Qkv, Position, Write, Read, Attend, Project>,
                    Mlp,
                    Norm,
                    Add,
                >; DEPTH],
            >,
        >,
        Norm,
    >,
    MultiVector,
>;

/// Source: vLLM `vllm/model_executor/models/colqwen3.py`.
pub type ColQwen3<
    Embedding,
    VisionEncoder,
    VideoEncoder,
    ProjectMedia,
    MergeMedia,
    Inject,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    MultiVector,
    const DEEP_LAYERS: usize,
    const TEXT_TAIL: usize,
> = language::Pooler<
    language::Normalized<
        multimodal::DeepFusion<
            Embedding,
            (VisionEncoder, VideoEncoder),
            ProjectMedia,
            MergeMedia,
            transformer::PreNorm<
                attention::Cached<Qkv, Position, Write, Read, Attend, Project>,
                Mlp,
                Norm,
                Add,
            >,
            Inject,
            DEEP_LAYERS,
            TEXT_TAIL,
        >,
        Norm,
    >,
    MultiVector,
>;

/// Source: vLLM `vllm/model_executor/models/cosmos3.py`.
pub type Cosmos3ForConditionalGeneration<
    Embedding,
    Patch,
    Qkv,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    FeatureHead,
    ProjectMedia,
    MergeMedia,
    Position,
    Write,
    Read,
    Head,
    const VISION_DEPTH: usize,
    const TEXT_DEPTH: usize,
> = AudioFlamingo3ForConditionalGeneration<
    Embedding,
    language::Encoder<
        Patch,
        [transformer::PostNorm<attention::Full<Qkv, Attend, Project>, Mlp, Norm, Norm, Add>;
            VISION_DEPTH],
        FeatureHead,
    >,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Head,
    TEXT_DEPTH,
>;

/// Source: vLLM `vllm/models/deepseek_v41/__init__.py`.
pub type DeepseekV41ForCausalLM<
    Embedding,
    Ngram,
    Add,
    VisionEncoder,
    ProjectMedia,
    MergeMedia,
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
    Norm,
    Merge,
    Head,
    const DEPTH: usize,
> = language::Readout<
    language::Normalized<
        multimodal::Multimodal<
            multimodal::InputEmbedding<
                language::NgramEmbedding<Embedding, Ngram, Add>,
                VisionEncoder,
                ProjectMedia,
                MergeMedia,
            >,
            mixing::HyperBody<
                Expand,
                Layers<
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
                    >; DEPTH],
                >,
            >,
        >,
        Norm,
    >,
    Head,
>;

/// Source: vLLM `vllm/models/dots3_note/__init__.py`.
pub type Dots3NoteForCausalLM<
    Embedding,
    Patch,
    Qkv,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    FeatureHead,
    ProjectMedia,
    MergeMedia,
    Projection,
    Write,
    Select,
    Head,
    const VISION_DEPTH: usize,
    const TEXT_DEPTH: usize,
> = language::CausalLm<
    multimodal::InputEmbedding<
        Embedding,
        super::encoder::bert::BertForTokenClassification<
            Patch,
            Qkv,
            Attend,
            Project,
            Mlp,
            Norm,
            Add,
            FeatureHead,
            VISION_DEPTH,
        >,
        ProjectMedia,
        MergeMedia,
    >,
    Layers<
        [transformer::PreNorm<
            attention::Sparse<Projection, Write, Select, Attend, Project>,
            Mlp,
            Norm,
            Add,
        >; TEXT_DEPTH],
    >,
    Norm,
    Head,
>;

/// Embeds multimodal input while forwarding token indices to a multi-stream body.
#[derive(Clone, DeviceSend, Load)]
pub struct StreamMultimodal<Embedding, Body> {
    #[load(rename = "")]
    pub embedding: Embedding,
    #[load(rename = "")]
    pub body: Body,
}

impl<I, Embedding, Body> !crate::Op<I> for StreamMultimodal<Embedding, Body> {}

impl<'s, Media, Tokens, Hidden, Out, EmbeddingState, BodyState, Embedding, Body, Env: Copy>
    Module<(Media, Tokens), Env, &'s mut (EmbeddingState, BodyState)>
    for StreamMultimodal<Embedding, Body>
where
    Embedding: Module<Media, Env, &'s mut EmbeddingState, Output = Hidden>,
    Body: Module<(Hidden, Tokens), Env, &'s mut BodyState, Output = Out>,
{
    type Output = Out;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (embedding, body): &'s mut (EmbeddingState, BodyState),
        (media, tokens): (Media, Tokens),
    ) -> Out {
        let hidden = self.embedding.forward(&mut *device, env, embedding, media);
        self.body.forward(device, env, body, (hidden, tokens))
    }
}

/// Source: vLLM `vllm/model_executor/models/gemma3n_mm.py`.
/// The input is the tokens with the media, then the tokens again for the layers' token embeddings.
pub type Gemma3nForConditionalGeneration<
    Embedding,
    AudioEncoder,
    VisionEncoder,
    ProjectMedia,
    MergeMedia,
    Expand,
    Reduce,
    LayerEmbedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Mix,
    Query,
    Head,
    const PRODUCERS: usize,
    const READERS: usize,
    const ORDER: &'static [Branch],
> = language::Readout<
    language::Normalized<
        StreamMultimodal<
            multimodal::InputEmbedding<
                Embedding,
                (AudioEncoder, VisionEncoder),
                ProjectMedia,
                MergeMedia,
            >,
            mixing::StreamBody<
                Expand,
                Interleave<
                    (
                        [mixing::StreamLayer<
                            Reduce,
                            LayerEmbedding,
                            transformer::PreNorm<
                                attention::Cached<Qkv, Position, Write, Read, Attend, Project>,
                                Mlp,
                                Norm,
                                Add,
                            >,
                            Mix,
                        >; PRODUCERS],
                        [mixing::StreamLayer<
                            Reduce,
                            LayerEmbedding,
                            transformer::PreNorm<
                                attention::Shared<Query, Position, Read, Attend, Project>,
                                Mlp,
                                Norm,
                                Add,
                            >,
                            Mix,
                        >; READERS],
                    ),
                    ORDER,
                >,
                Reduce,
            >,
        >,
        Norm,
    >,
    Head,
>;

/// Source: vLLM `vllm/models/glm5next/__init__.py`.
pub type Glm5NextForConditionalGeneration<
    Embedding,
    VisionEncoder,
    VideoEncoder,
    ProjectMedia,
    MergeMedia,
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
    const ATTENTION_LAYERS: usize,
    const RECURRENT_LAYERS: usize,
    const ORDER: &'static [Branch],
> = language::Readout<
    language::Normalized<
        multimodal::Multimodal<
            multimodal::InputEmbedding<
                Embedding,
                (VisionEncoder, VideoEncoder),
                ProjectMedia,
                MergeMedia,
            >,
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
                        >; ATTENTION_LAYERS],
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
                        >; RECURRENT_LAYERS],
                    ),
                    ORDER,
                >,
            >,
        >,
        Norm,
    >,
    Head,
>;

/// Source: vLLM `vllm/model_executor/models/interns1_pro.py`.
pub type InternS1ProForConditionalGeneration<
    Embedding,
    VisionEncoder,
    VideoEncoder,
    ProjectMedia,
    MergeMedia,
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
    Head,
    const DEPTH: usize,
> = AriaForConditionalGeneration<
    Embedding,
    (VisionEncoder, VideoEncoder),
    ProjectMedia,
    MergeMedia,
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
    Head,
    DEPTH,
>;

/// Source: vLLM `vllm/model_executor/models/interns2_mobius.py`.
pub type InternS2MobiusForConditionalGeneration<
    Embedding,
    VisionEncoder,
    VideoEncoder,
    ProjectMedia,
    MergeMedia,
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
    const ATTENTION_LAYERS: usize,
    const RECURRENT_LAYERS: usize,
    const ORDER: &'static [Branch],
> = language::Hybrid<
    multimodal::InputEmbedding<Embedding, (VisionEncoder, VideoEncoder), ProjectMedia, MergeMedia>,
    [transformer::PreNorm<
        attention::Cached<Qkv, Position, Write, Read, Attend, Project>,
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

/// Source: vLLM `vllm/models/kimi_k3/__init__.py`.
pub type KimiK3ForConditionalGeneration<
    Embedding,
    VisionEncoder,
    ProjectMedia,
    MergeMedia,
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
    const ATTENTION_LAYERS: usize,
    const RECURRENT_LAYERS: usize,
    const ORDER: &'static [Branch],
> = language::Readout<
    language::Normalized<
        multimodal::Multimodal<
            multimodal::InputEmbedding<Embedding, VisionEncoder, ProjectMedia, MergeMedia>,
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
                        >; ATTENTION_LAYERS],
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
                        >; RECURRENT_LAYERS],
                    ),
                    ORDER,
                >,
            >,
        >,
        Norm,
    >,
    Head,
>;

/// Source: vLLM `vllm/model_executor/models/nemotron_vl.py`.
pub type LlamaNemotronVLForSequenceClassification<
    Embedding,
    VisionEncoder,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Pool,
    Score,
    const DEPTH: usize,
> = ColModernVBertForRetrieval<
    Embedding,
    VisionEncoder,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    language::SequenceHead<Pool, Score>,
    DEPTH,
>;

/// Source: vLLM `vllm/model_executor/models/mimo_v2_omni.py`.
pub type MiMoV2OmniForCausalLM<
    Embedding,
    AudioEncoder,
    VisionEncoder,
    VideoEncoder,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Head,
    const DEPTH: usize,
> = BailingMM2NativeForConditionalGeneration<
    Embedding,
    (AudioEncoder, VisionEncoder),
    VideoEncoder,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Head,
    DEPTH,
>;

/// Source: vLLM `vllm/models/minimax_m3/__init__.py`.
pub type MiniMaxM3SparseForConditionalGeneration<
    Embedding,
    VisionEncoder,
    VideoEncoder,
    ProjectMedia,
    MergeMedia,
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
    Head,
    const DEPTH: usize,
> = language::CausalLm<
    multimodal::InputEmbedding<Embedding, (VisionEncoder, VideoEncoder), ProjectMedia, MergeMedia>,
    Layers<
        [transformer::PreNorm<
            attention::Sparse<Projection, Write, Select, Attend, Project>,
            Either<
                Mlp,
                feedforward::Moe<feedforward::Routed<Router, Experts, Weighting>, SharedMlp, Add>,
            >,
            Norm,
            Add,
        >; DEPTH],
    >,
    Norm,
    Head,
>;

/// Projects rows and normalizes the projection output.
#[derive(Clone, DeviceSend, Load)]
pub struct NormalizedProjection<Projection, Norm> {
    #[load(rename = "")]
    pub projection: Projection,
    #[load(rename = "")]
    pub norm: Norm,
}

impl<I, Projection, Norm> !crate::Op<I> for NormalizedProjection<Projection, Norm> {}

impl<'s, I, Projected, Out, ProjectionState, NormState, Projection, Norm, Env: Copy>
    Module<I, Env, &'s mut (ProjectionState, NormState)> for NormalizedProjection<Projection, Norm>
where
    Projection: Module<I, Env, &'s mut ProjectionState, Output = Projected>,
    Norm: for<'x> Module<&'x Projected, Env, &'s mut NormState, Output = Out>,
{
    type Output = Out;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (projection, norm): &'s mut (ProjectionState, NormState),
        input: I,
    ) -> Out {
        let projected = self
            .projection
            .forward(&mut *device, env, projection, input);
        self.norm.forward(device, env, norm, &projected)
    }
}

/// Projects the same source input into cross-attention keys and values.
#[derive(Clone, DeviceSend, Load)]
pub struct CrossKeyValue<Key, Value> {
    #[load(rename = "")]
    pub key: Key,
    #[load(rename = "")]
    pub value: Value,
}

impl<I, Key, Value> !crate::Op<I> for CrossKeyValue<Key, Value> {}

impl<'x, 's, X, K, V, KeyState, ValueState, Key, Value, Env: Copy>
    Module<&'x X, Env, &'s mut (KeyState, ValueState)> for CrossKeyValue<Key, Value>
where
    Key: Module<&'x X, Env, &'s mut KeyState, Output = K>,
    Value: Module<&'x X, Env, &'s mut ValueState, Output = V>,
{
    type Output = (K, V);

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (key, value): &'s mut (KeyState, ValueState),
        input: &'x X,
    ) -> (K, V) {
        let key = self.key.forward(&mut *device, env, key, input);
        let value = self.value.forward(device, env, value, input);
        (key, value)
    }
}

/// Cross attention keeps query/source positions, visibility and residual row masks distinct.
/// Source: <https://github.com/sgl-project/sglang/blob/v0.5.19/python/sglang/srt/models/moss_vl.py#L604>.
pub type MossVLForConditionalGeneration<
    VisionEncoder,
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
    CrossQuery,
    CrossKey,
    CrossValue,
    CrossQueryNorm,
    CrossKeyNorm,
    CrossQueryPosition,
    CrossKeyPosition,
    CrossWrite,
    CrossRead,
    CrossAttend,
    CrossProject,
    CrossMlp,
    Gate,
    Mask,
    GatedAdd,
    Head,
    const TEXT_LAYERS: usize,
    const CROSS_LAYERS: usize,
    const ORDER: &'static [Branch],
> = CrossLanguage<
    VisionEncoder,
    Embedding,
    transformer::PreNorm<
        attention::Cached<Qkv, Position, Write, Read, Attend, Project>,
        Mlp,
        Norm,
        Add,
    >,
    attention::PositionedCross<
        attention::Cross<
            attention::PositionedProjection<
                NormalizedProjection<CrossQuery, CrossQueryNorm>,
                CrossQueryPosition,
            >,
            attention::PositionedKeyValue<
                CrossKeyValue<NormalizedProjection<CrossKey, CrossKeyNorm>, CrossValue>,
                CrossKeyPosition,
            >,
            CrossWrite,
            CrossRead,
            CrossAttend,
            CrossProject,
        >,
    >,
    CrossMlp,
    Norm,
    Gate,
    Mask,
    GatedAdd,
    Head,
    TEXT_LAYERS,
    CROSS_LAYERS,
    ORDER,
>;

/// Source: vLLM `vllm/model_executor/models/muse_glimmer.py`.
/// Token embeddings pass their own norm before media features merge into them.
pub type MuseGlimmerForConditionalGeneration<
    Embedding,
    EmbeddingNorm,
    VisionEncoder,
    VideoEncoder,
    ProjectMedia,
    MergeMedia,
    Qkv,
    QkNorm,
    QueryScale,
    Position,
    Write,
    Read,
    Attend,
    Concat,
    Gate,
    Activation,
    Multiply,
    Project,
    Mlp,
    Norm,
    Add,
    FinalNorm,
    Head,
    const ROTARY_LAYERS: usize,
    const NOPE_LAYERS: usize,
    const ORDER: &'static [Branch],
> = language::CausalLm<
    multimodal::InputEmbedding<
        language::Normalized<Embedding, EmbeddingNorm>,
        (VisionEncoder, VideoEncoder),
        ProjectMedia,
        MergeMedia,
    >,
    MuseGlimmerBody<
        Qkv,
        QkNorm,
        QueryScale,
        Position,
        Write,
        Read,
        Attend,
        Concat,
        Gate,
        Activation,
        Multiply,
        Project,
        Mlp,
        Norm,
        Add,
        ROTARY_LAYERS,
        NOPE_LAYERS,
        ORDER,
    >,
    FinalNorm,
    Head,
>;

/// Source: vLLM `vllm/models/qwen4_exp/__init__.py`.
pub type Qwen4ExpForConditionalGeneration<
    Embedding,
    Ngram,
    Add,
    VisionEncoder,
    VideoEncoder,
    ProjectMedia,
    MergeMedia,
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
    Norm,
    Merge,
    InputProjection,
    Convolution,
    QkNorm,
    Recurrence,
    OutputGate,
    OutputProjection,
    Head,
    const ATTENTION_LAYERS: usize,
    const RECURRENT_LAYERS: usize,
    const ORDER: &'static [Branch],
> = Glm5NextForConditionalGeneration<
    language::NgramEmbedding<Embedding, Ngram, Add>,
    VisionEncoder,
    VideoEncoder,
    ProjectMedia,
    MergeMedia,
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
    ATTENTION_LAYERS,
    RECURRENT_LAYERS,
    ORDER,
>;

/// Source: vLLM `vllm/model_executor/models/voxtral_realtime.py`.
pub type VoxtralRealtimeGeneration<
    Embedding,
    Ngram,
    Add,
    AudioEncoder,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Head,
    const DEPTH: usize,
> = AudioFlamingo3ForConditionalGeneration<
    language::NgramEmbedding<Embedding, Ngram, Add>,
    AudioEncoder,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Head,
    DEPTH,
>;

/// Normalizes, shuffles spatial patches, and projects them with a two-layer MLP.
#[derive(Clone, DeviceSend, Load)]
pub struct PatchMerger<Norm, Shuffle, Up, Gelu, Down> {
    #[load(rename = "")]
    pub norm: Norm,
    #[load(rename = "")]
    pub shuffle: Shuffle,
    #[load(rename = "")]
    pub mlp: feedforward::Mlp<Up, Gelu, Down>,
}

impl<I, Norm, Shuffle, Up, Gelu, Down> !crate::Op<I>
    for PatchMerger<Norm, Shuffle, Up, Gelu, Down>
{
}

impl<
    's,
    I,
    NormOut,
    Shuffled,
    Out,
    NormState,
    ShuffleState,
    MlpState,
    Norm,
    Shuffle,
    Up,
    Gelu,
    Down,
    Env: Copy,
> Module<I, Env, &'s mut (NormState, ShuffleState, MlpState)>
    for PatchMerger<Norm, Shuffle, Up, Gelu, Down>
where
    Norm: Module<I, Env, &'s mut NormState, Output = NormOut>,
    Shuffle: for<'x> Module<&'x NormOut, Env, &'s mut ShuffleState, Output = Shuffled>,
    feedforward::Mlp<Up, Gelu, Down>:
        for<'x> Module<&'x Shuffled, Env, &'s mut MlpState, Output = Out>,
{
    type Output = Out;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (norm, shuffle, mlp): &'s mut (NormState, ShuffleState, MlpState),
        input: I,
    ) -> Out {
        let normalized = self.norm.forward(&mut *device, env, norm, input);
        let shuffled = self
            .shuffle
            .forward(&mut *device, env, shuffle, &normalized);
        self.mlp.forward(device, env, mlp, &shuffled)
    }
}

/// Source: vLLM `vllm/model_executor/models/qwen2_vl.py`, line 522.
type Qwen2Vision<
    Patch,
    Qkv,
    Position,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Shuffle,
    Up,
    Gelu,
    Down,
    const DEPTH: usize,
> = language::Encoder<
    Patch,
    [transformer::PreNorm<
        attention::Full<attention::Positioned<Qkv, Position>, Attend, Project>,
        Mlp,
        Norm,
        Add,
    >; DEPTH],
    PatchMerger<Norm, Shuffle, Up, Gelu, Down>,
>;

/// Source: vLLM `vllm/model_executor/models/jina_vl.py`.
pub type JinaVLForRanking<
    Embedding,
    Patch,
    VisionQkv,
    VisionPosition,
    VisionAttend,
    VisionProject,
    VisionMlp,
    VisionNorm,
    VisionAdd,
    Shuffle,
    MergeUp,
    Gelu,
    MergeDown,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Pool,
    Score,
    const VISION_DEPTH: usize,
    const DEPTH: usize,
> = ColModernVBertForRetrieval<
    Embedding,
    Qwen2Vision<
        Patch,
        VisionQkv,
        VisionPosition,
        VisionAttend,
        VisionProject,
        VisionMlp,
        VisionNorm,
        VisionAdd,
        Shuffle,
        MergeUp,
        Gelu,
        MergeDown,
        VISION_DEPTH,
    >,
    ProjectMedia,
    MergeMedia,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    language::SequenceHead<Pool, Score>,
    DEPTH,
>;

/// Source: vLLM-Omni `vllm_omni/model_executor/models/step_audio2/step_audio2_thinker.py`.
pub type StepAudio2ThinkerForConditionalGeneration<
    Tokens,
    Encoder,
    Project,
    Merge,
    Attention,
    Mlp,
    Norm,
    Add,
    Head,
    const DEPTH: usize,
> = language::CausalLm<
    multimodal::InputEmbedding<Tokens, Encoder, Project, Merge>,
    Layers<[transformer::PreNorm<Attention, Mlp, Norm, Add>; DEPTH]>,
    Norm,
    Head,
>;

/// Source: vLLM-Omni `vllm_omni/model_executor/models/audex/audex_omni.py`.
/// Unlike the dense Audex model, the language body interleaves standalone attention, SSM and FF
/// layers.
pub type NemotronHAudexForConditionalGeneration<
    Tokens,
    Encoder,
    Project,
    Merge,
    Attention,
    Recurrent,
    Mlp,
    Norm,
    Add,
    Head,
    const ATTENTION_LAYERS: usize,
    const RECURRENT_LAYERS: usize,
    const FEEDFORWARD_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = language::Readout<
    language::Normalized<
        multimodal::Multimodal<
            multimodal::InputEmbedding<Tokens, Encoder, Project, Merge>,
            crate::Interleave<
                (
                    [residual::Residual<Norm, Attention, Add>; ATTENTION_LAYERS],
                    [residual::Residual<Norm, Recurrent, Add>; RECURRENT_LAYERS],
                    [feedforward::Layer<Norm, Mlp, Add>; FEEDFORWARD_LAYERS],
                ),
                ORDER,
            >,
        >,
        Norm,
    >,
    Head,
>;

/// Source: vLLM-Omni `vllm_omni/model_executor/models/mammoth_moda2/mammoth_moda2.py`.
pub type MammothModa2ARForConditionalGeneration<
    Tokens,
    Vision,
    Project,
    Merge,
    Attention,
    Norm,
    RoutedMlp,
    Add,
    Heads,
    const DEPTH: usize,
> = language::CausalLm<
    multimodal::InputEmbedding<Tokens, Vision, Project, Merge>,
    Layers<[transformer::RoutedNorm<Norm, Attention, Norm, RoutedMlp, Add>; DEPTH]>,
    Norm,
    Heads,
>;

/// Runs token and function heads on the same borrowed hidden rows.
#[derive(Clone, DeviceSend, Load)]
pub struct DualHead<Tokens, Function> {
    #[load(rename = "")]
    pub tokens: Tokens,
    #[load(rename = "")]
    pub function: Function,
}

impl<I, Tokens, Function> !crate::Op<I> for DualHead<Tokens, Function> {}

impl<'x, 's, X, TOut, FOut, TokensState, FunctionState, Tokens, Function, Env: Copy>
    Module<&'x X, Env, &'s mut (TokensState, FunctionState)> for DualHead<Tokens, Function>
where
    Tokens: Module<&'x X, Env, &'s mut TokensState, Output = TOut>,
    Function: Module<&'x X, Env, &'s mut FunctionState, Output = FOut>,
{
    type Output = (TOut, FOut);

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (tokens, function): &'s mut (TokensState, FunctionState),
        input: &'x X,
    ) -> (TOut, FOut) {
        let token_out = self.tokens.forward(&mut *device, env, tokens, input);
        let function_out = self.function.forward(device, env, function, input);
        (token_out, function_out)
    }
}

/// Source: vLLM-Omni
/// `vllm_omni/model_executor/models/nemotron_voicechat/nemotron_voicechat_thinker.py`.
pub type NemotronVoiceChatThinkerForConditionalGeneration<
    Tokens,
    Encoder,
    Project,
    Merge,
    Attention,
    Recurrent,
    Mlp,
    Norm,
    Add,
    TokensHead,
    FunctionHead,
    const ATTENTION_LAYERS: usize,
    const RECURRENT_LAYERS: usize,
    const FEEDFORWARD_LAYERS: usize,
    const ORDER: &'static [crate::Branch],
> = NemotronHAudexForConditionalGeneration<
    Tokens,
    Encoder,
    Project,
    Merge,
    Attention,
    Recurrent,
    Mlp,
    Norm,
    Add,
    DualHead<TokensHead, FunctionHead>,
    ATTENTION_LAYERS,
    RECURRENT_LAYERS,
    FEEDFORWARD_LAYERS,
    ORDER,
>;

/// Applies one layer-fusion head independently to each collected layer output.
#[derive(Clone, DeviceSend, Load)]
pub struct LayerFusions<Fusion> {
    #[load(rename = "")]
    pub fusion: Fusion,
}

impl<I, Fusion> !crate::Op<I> for LayerFusions<Fusion> {}

impl<'s, I, O, FusionState, Fusion, const N: usize, Env: Copy>
    Module<[I; N], Env, &'s mut [FusionState; N]> for LayerFusions<Fusion>
where
    Fusion: Module<I, Env, &'s mut FusionState, Output = O>,
{
    type Output = [O; N];

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        state: &'s mut [FusionState; N],
        inputs: [I; N],
    ) -> Self::Output {
        let mut slots = state.iter_mut();
        inputs.map(|input| {
            let slot = slots.next().expect("one slot for each input");
            self.fusion.forward(&mut *device, env, slot, input)
        })
    }
}

/// Source: vLLM-Omni `vllm_omni/model_executor/models/auk/auk.py`.
/// Fusion skips the initial embedding, normalizes the last layer, then weights normalized layer
/// outputs.
pub type AuKForConditionalGeneration<
    Tokens,
    Encoder,
    Project,
    Merge,
    Attention,
    Mlp,
    Norm,
    Add,
    Fusion,
> = language::Readout<
    multimodal::Multimodal<
        multimodal::InputEmbedding<Tokens, Encoder, Project, Merge>,
        speculative::Collect<transformer::PreNorm<Attention, Mlp, Norm, Add>>,
    >,
    LayerFusions<Fusion>,
>;

/// Source: vLLM-Omni `vllm_omni/model_executor/models/bagel/bagel.py`.
/// Modality routing reaches the shared body's norms, QKV, output projection and FF through its
/// env's mask; a text call writes the text prefix, an image call reads it.
pub type OmniBagelForConditionalGeneration<
    Vision,
    ImageEncoder,
    TextEmbedding,
    ImageEmbedding,
    Split,
    Restore,
    TextNorm,
    ImageNorm,
    TextQkv,
    ImageQkv,
    RestoreQkv,
    Position,
    Write,
    Read,
    Join,
    Attend,
    TextProject,
    ImageProject,
    TextMlp,
    ImageMlp,
    Add,
    TextHead,
    Velocity,
    ImageDecoder,
    const DEPTH: usize,
> = (
    (Vision, ImageEncoder),
    (
        multimodal::Generative<
            TextEmbedding,
            ImageEmbedding,
            language::Normalized<
                [transformer::Routed<
                    transformer::Partition<Split, TextNorm, ImageNorm, Restore>,
                    attention::Attention<
                        attention::Positioned<
                            transformer::Partition<Split, TextQkv, ImageQkv, RestoreQkv>,
                            Position,
                        >,
                        attention::Appended<Write, Read, Join>,
                        Attend,
                        transformer::Partition<Split, TextProject, ImageProject, Restore>,
                    >,
                    transformer::Partition<Split, TextNorm, ImageNorm, Restore>,
                    transformer::Partition<Split, TextMlp, ImageMlp, Restore>,
                    Add,
                >; DEPTH],
                transformer::Partition<Split, TextNorm, ImageNorm, Restore>,
            >,
            TextHead,
            Velocity,
        >,
        ImageDecoder,
    ),
);

/// Source: vLLM-Omni `vllm_omni/model_executor/models/hunyuan_image3/hunyuan_image3.py`.
/// Hunyuan uses shared attention/norms and dense or routed FF, rather than modality-routed QKV.
pub type HunyuanImage3ForCausalMM<
    Vision,
    ImageEncoder,
    Tokens,
    Media,
    Merge,
    Attention,
    Dense,
    Router,
    Experts,
    Weighting,
    Norm,
    Add,
    Head,
    const DEPTH: usize,
> = (
    (Vision, ImageEncoder),
    language::Readout<
        language::Backbone<
            multimodal::TokenEmbedding<Tokens, Media, Merge>,
            language::Normalized<
                Layers<
                    [transformer::PreNorm<
                        Attention,
                        Either<Dense, feedforward::Routed<Router, Experts, Weighting>>,
                        Norm,
                        Add,
                    >; DEPTH],
                >,
                Norm,
            >,
        >,
        Head,
    >,
);
