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

impl<I, Branch, Scale> !crate::Op<I> for ScaledBranch<Branch, Scale> {}

impl<'s, I, Y, O, BranchState, ScaleState, Branch, Scale, Env: Copy>
    Module<I, Env, &'s mut (BranchState, ScaleState)> for ScaledBranch<Branch, Scale>
where
    Branch: Module<I, Env, &'s mut BranchState, Output = Y>,
    Scale: for<'y> Module<&'y Y, Env, &'s mut ScaleState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (branch, scale): &'s mut (BranchState, ScaleState),
        input: I,
    ) -> O {
        let hidden = self.branch.forward(&mut *device, env, branch, input);
        self.scale.forward(device, env, scale, &hidden)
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

impl<I, Attention, Convolution, Mlp, Norm, Scale, Add> !crate::Op<I>
    for Conformer<Attention, Convolution, Mlp, Norm, Scale, Add>
{
}

impl<
    's,
    X,
    H1,
    H2,
    H3,
    H4,
    O,
    FirstState,
    AttentionState,
    ConvolutionState,
    SecondState,
    NormState,
    Attention,
    Convolution,
    Mlp,
    Norm,
    Scale,
    Add,
    Env: Copy,
>
    Module<
        X,
        Env,
        &'s mut (
            FirstState,
            AttentionState,
            ConvolutionState,
            SecondState,
            NormState,
        ),
    > for Conformer<Attention, Convolution, Mlp, Norm, Scale, Add>
where
    ScaledFeedForward<Mlp, Norm, Scale, Add>: Module<X, Env, &'s mut FirstState, Output = H1>
        + Module<H3, Env, &'s mut SecondState, Output = H4>,
    residual::Residual<Norm, Attention, Add>: Module<H1, Env, &'s mut AttentionState, Output = H2>,
    residual::Residual<Norm, Convolution, Add>:
        Module<H2, Env, &'s mut ConvolutionState, Output = H3>,
    Norm: for<'h> Module<&'h H4, Env, &'s mut NormState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (first, attention, convolution, second, norm): &'s mut (
            FirstState,
            AttentionState,
            ConvolutionState,
            SecondState,
            NormState,
        ),
        input: X,
    ) -> O {
        let hidden = self.first_mlp.forward(&mut *device, env, first, input);
        let hidden = self.attention.forward(&mut *device, env, attention, hidden);
        let hidden = self
            .convolution
            .forward(&mut *device, env, convolution, hidden);
        let hidden = self.second_mlp.forward(&mut *device, env, second, hidden);
        self.norm.forward(device, env, norm, &hidden)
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

impl<I, FeatureProjection, SummaryProjection, Spatial, Downsample, Flatten, Norm, Join>
    !crate::Op<I>
    for RadioNeck<FeatureProjection, SummaryProjection, Spatial, Downsample, Flatten, Norm, Join>
{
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
    Env: Copy,
> Module<(SIn, FIn), Env, &mut ()>
    for RadioNeck<FeatureProjection, SummaryProjection, Spatial, Downsample, Flatten, Norm, Join>
where
    SummaryProjection: for<'x, 's> Module<&'x SIn, Env, &'s mut (), Output = SProj>,
    FeatureProjection: for<'x, 's> Module<&'x FIn, Env, &'s mut (), Output = FProj>,
    Spatial: for<'x, 's> Module<&'x FPre, Env, &'s mut (), Output = FSpatial>,
    Downsample: for<'x, 's> Module<&'x FSpatial, Env, &'s mut (), Output = FDown>,
    Flatten: for<'x, 's> Module<&'x FDown, Env, &'s mut (), Output = FFlat>,
    Norm: for<'x, 's> Module<&'x SProj, Env, &'s mut (), Output = SNorm>
        + for<'x, 's> Module<&'x FProj, Env, &'s mut (), Output = FPre>
        + for<'x, 's> Module<&'x FFlat, Env, &'s mut (), Output = FPost>,
    Join: for<'x, 's> Module<&'x (SNorm, FPost), Env, &'s mut (), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        _: &mut (),
        (summary, features): (SIn, FIn),
    ) -> O {
        let summary = self.summary.forward(&mut *device, env, &mut (), &summary);
        let summary = self
            .summary_norm
            .forward(&mut *device, env, &mut (), &summary);
        let features = self.features.forward(&mut *device, env, &mut (), &features);
        let features = self.pre_norm.forward(&mut *device, env, &mut (), &features);
        let features = self.spatial.forward(&mut *device, env, &mut (), &features);
        let features = self
            .downsample
            .forward(&mut *device, env, &mut (), &features);
        let features = self.flatten.forward(&mut *device, env, &mut (), &features);
        let features = self
            .post_norm
            .forward(&mut *device, env, &mut (), &features);
        self.join
            .forward(device, env, &mut (), &(summary, features))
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

impl<I, Encoder, Neck> !crate::Op<I> for NeckedEncoder<Encoder, Neck> {}

impl<'s, I, Hidden, O, EncoderState, NeckState, Encoder, Neck, Env: Copy>
    Module<I, Env, &'s mut (EncoderState, NeckState)> for NeckedEncoder<Encoder, Neck>
where
    Encoder: Module<I, Env, &'s mut EncoderState, Output = Hidden>,
    Neck: Module<Hidden, Env, &'s mut NeckState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (encoder, neck): &'s mut (EncoderState, NeckState),
        input: I,
    ) -> O {
        let hidden = self.encoder.forward(&mut *device, env, encoder, input);
        self.neck.forward(device, env, neck, hidden)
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
