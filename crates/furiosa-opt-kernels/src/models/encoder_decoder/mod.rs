//! Encoder-decoder families and the catalog of their upstream compositions.

use crate::Module;
use crate::load::Load;
use crate::modules::{attention, language, multimodal, residual, transformer};
use furiosa_opt_std::prelude::{Device, DeviceSend};

pub mod mt5;
pub mod t5;
pub mod whisper;

/// Branch output scaled before its residual merge.
#[derive(Clone, DeviceSend, Load)]
pub struct ScaledBranch<Branch, Scale> {
    #[load(rename = "")]
    pub branch: Branch,
    #[load(rename = "")]
    pub scale: Scale,
}

impl<Args, Y, O, Branch, Scale> Module<Args> for ScaledBranch<Branch, Scale>
where
    Branch: Module<Args, Output = Y>,
    Scale: for<'y> Module<&'y Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, args: Args) -> O {
        let hidden = self.branch.forward(&mut *device, args);
        self.scale.forward(device, &hidden)
    }
}

pub type ScaledFeedForward<Mlp, Norm, Scale, Add> =
    residual::Residual<Norm, ScaledBranch<Mlp, Scale>, Add>;

/// Macaron conformer block with two scaled feed-forward residuals, attention, convolution, and
/// final normalization.
#[derive(DeviceSend, Load)]
pub struct Conformer<Attention, Convolution, Mlp, Norm, Scale, Add> {
    #[load(rename = "")]
    pub first_mlp: ScaledFeedForward<Mlp, Norm, Scale, Add>,
    #[load(rename = "")]
    pub attention: residual::Residual<Norm, Attention, Add>,
    #[load(rename = "")]
    pub convolution: residual::Residual<Norm, Convolution, Add>,
    #[load(rename = "")]
    pub second_mlp: ScaledFeedForward<Mlp, Norm, Scale, Add>,
    #[load(rename = "")]
    pub norm: Norm,
}

impl<'s, X, H1, H2, H3, H4, O, AttentionState, Attention, Convolution, Mlp, Norm, Scale, Add, Env>
    Module<(X, Env, &'s mut AttentionState)>
    for Conformer<Attention, Convolution, Mlp, Norm, Scale, Add>
where
    ScaledFeedForward<Mlp, Norm, Scale, Add>:
        for<'x> Module<&'x X, Output = H1> + for<'h> Module<&'h H3, Output = H4>,
    residual::Residual<Norm, Attention, Add>:
        Module<(H1, Env, &'s mut AttentionState), Output = H2>,
    residual::Residual<Norm, Convolution, Add>: for<'h> Module<&'h H2, Output = H3>,
    Norm: for<'h> Module<&'h H4, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, attention): (X, Env, &'s mut AttentionState),
    ) -> O {
        let hidden = self.first_mlp.forward(&mut *device, &input);
        let hidden = self
            .attention
            .forward(&mut *device, (hidden, env, attention));
        let hidden = self.convolution.forward(&mut *device, &hidden);
        let hidden = self.second_mlp.forward(&mut *device, &hidden);
        self.norm.forward(device, &hidden)
    }
}

type CrossDecoder<Embedding, Layer, Norm, Head, const DEPTH: usize> = language::Readout<
    language::Normalized<language::Backbone<Embedding, [Layer; DEPTH]>, Norm>,
    Head,
>;

/// Source: vLLM `vllm/model_executor/models/cohere_asr.py`.
pub type CohereAsrForConditionalGeneration<
    EncoderSpectrogram,
    EncoderQkv,
    EncoderAttend,
    EncoderProject,
    EncoderMlp,
    EncoderConvolution,
    EncoderNorm,
    EncoderScale,
    EncoderAdd,
    EncoderHead,
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    CrossQuery,
    CrossKeyValue,
    CrossWrite,
    CrossRead,
    CrossAttend,
    CrossProject,
    Mlp,
    Norm,
    Add,
    Head,
    const ENCODER_DEPTH: usize,
    const DECODER_DEPTH: usize,
> = multimodal::EncoderDecoder<
    language::Encoder<
        EncoderSpectrogram,
        [Conformer<
            attention::Full<EncoderQkv, EncoderAttend, EncoderProject>,
            EncoderConvolution,
            EncoderMlp,
            EncoderNorm,
            EncoderScale,
            EncoderAdd,
        >; ENCODER_DEPTH],
        EncoderHead,
    >,
    CrossDecoder<
        Embedding,
        transformer::CrossLayer<
            attention::Cached<Qkv, Position, Write, Read, Attend, Project>,
            attention::Cross<
                CrossQuery,
                CrossKeyValue,
                CrossWrite,
                CrossRead,
                CrossAttend,
                CrossProject,
            >,
            Mlp,
            Norm,
            Add,
        >,
        Norm,
        Head,
        DECODER_DEPTH,
    >,
>;

/// Projects summary and spatial feature streams, downsamples spatial features, and joins them.
#[derive(Clone, DeviceSend, Load)]
pub struct RadioNeck<FeatureProjection, SummaryProjection, Spatial, Downsample, Flatten, Norm, Join>
{
    #[load(rename = "")]
    pub summary: SummaryProjection,
    #[load(rename = "")]
    pub summary_norm: Norm,
    #[load(rename = "")]
    pub features: FeatureProjection,
    #[load(rename = "")]
    pub pre_norm: Norm,
    #[load(rename = "")]
    pub spatial: Spatial,
    #[load(rename = "")]
    pub downsample: Downsample,
    #[load(rename = "")]
    pub flatten: Flatten,
    #[load(rename = "")]
    pub post_norm: Norm,
    #[load(rename = "")]
    pub join: Join,
}

impl<
    SIn,
    FIn,
    SProj,
    SNorm,
    FProj,
    FPre,
    FSpatial,
    FDown,
    FFlat,
    FPost,
    O,
    FeatureProjection,
    SummaryProjection,
    Spatial,
    Downsample,
    Flatten,
    Norm,
    Join,
> Module<(SIn, FIn)>
    for RadioNeck<FeatureProjection, SummaryProjection, Spatial, Downsample, Flatten, Norm, Join>
where
    SummaryProjection: for<'x> Module<&'x SIn, Output = SProj>,
    FeatureProjection: for<'x> Module<&'x FIn, Output = FProj>,
    Spatial: for<'x> Module<&'x FPre, Output = FSpatial>,
    Downsample: for<'x> Module<&'x FSpatial, Output = FDown>,
    Flatten: for<'x> Module<&'x FDown, Output = FFlat>,
    Norm: for<'x> Module<&'x SProj, Output = SNorm>
        + for<'x> Module<&'x FProj, Output = FPre>
        + for<'x> Module<&'x FFlat, Output = FPost>,
    Join: for<'x> Module<&'x (SNorm, FPost), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (summary, features): (SIn, FIn)) -> O {
        let summary = self.summary.forward(&mut *device, &summary);
        let summary = self.summary_norm.forward(&mut *device, &summary);
        let features = self.features.forward(&mut *device, &features);
        let features = self.pre_norm.forward(&mut *device, &features);
        let features = self.spatial.forward(&mut *device, &features);
        let features = self.downsample.forward(&mut *device, &features);
        let features = self.flatten.forward(&mut *device, &features);
        let features = self.post_norm.forward(&mut *device, &features);
        self.join.forward(device, &(summary, features))
    }
}

/// Encoder followed by a feature-transforming neck.
#[derive(Clone, DeviceSend, Load)]
pub struct NeckedEncoder<Encoder, Neck> {
    #[load(rename = "")]
    pub encoder: Encoder,
    #[load(rename = "")]
    pub neck: Neck,
}

impl<Args, Hidden, O, Encoder, Neck> Module<Args> for NeckedEncoder<Encoder, Neck>
where
    Encoder: Module<Args, Output = Hidden>,
    Neck: Module<Hidden, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, args: Args) -> O {
        let hidden = self.encoder.forward(&mut *device, args);
        self.neck.forward(device, hidden)
    }
}

/// Source: vLLM `vllm/model_executor/models/nemotron_parse.py`.
pub type NemotronParseForConditionalGeneration<
    EncoderPatch,
    EncoderQkv,
    EncoderAttend,
    EncoderProject,
    EncoderMlp,
    EncoderNorm,
    EncoderScale,
    EncoderAdd,
    EncoderHead,
    FeatureProjection,
    SummaryProjection,
    NeckNorm,
    Spatial,
    Downsample,
    Flatten,
    Join,
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    CrossQuery,
    CrossKeyValue,
    CrossWrite,
    CrossRead,
    CrossAttend,
    CrossProject,
    Mlp,
    Norm,
    Add,
    Head,
    const ENCODER_DEPTH: usize,
    const DECODER_DEPTH: usize,
> = multimodal::EncoderDecoder<
    NeckedEncoder<
        language::Encoder<
            EncoderPatch,
            [transformer::PreNorm<
                ScaledBranch<
                    attention::Full<EncoderQkv, EncoderAttend, EncoderProject>,
                    EncoderScale,
                >,
                ScaledBranch<EncoderMlp, EncoderScale>,
                EncoderNorm,
                EncoderAdd,
            >; ENCODER_DEPTH],
            EncoderHead,
        >,
        RadioNeck<
            FeatureProjection,
            SummaryProjection,
            Spatial,
            Downsample,
            Flatten,
            NeckNorm,
            Join,
        >,
    >,
    CrossDecoder<
        Embedding,
        transformer::CrossLayer<
            attention::Cached<Qkv, Position, Write, Read, Attend, Project>,
            attention::Cross<
                CrossQuery,
                CrossKeyValue,
                CrossWrite,
                CrossRead,
                CrossAttend,
                CrossProject,
            >,
            Mlp,
            Norm,
            Add,
        >,
        Norm,
        Head,
        DECODER_DEPTH,
    >,
>;
