//! Encoder families and the catalog of unsized encoder compositions.

use crate::Module;
use crate::modules::generic::{Either, Layers};
use crate::modules::{attention, language, residual, transformer};
use bert::BertBody;
use furiosa_opt_std::prelude::{Device, DeviceSend};

pub mod bert;
pub mod bge_m3;
pub mod clip;
pub mod contrastive;
pub mod vision;

/// Passes projected queries and keys through unchanged when attention uses no position transform.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Unpositioned;

impl<Q, K> Module<((Q, K), &())> for Unpositioned {
    type Output = (Q, K);

    fn forward(&self, _: &mut Device, (qk, _): ((Q, K), &())) -> (Q, K) {
        qk
    }
}

/// Pre-norm transformer layer whose attention branch may omit its input normalization.
pub struct OptionalPreNorm<Attention, Mlp, Norm, Add> {
    pub attention:
        Either<residual::Unnormed<Attention, Add>, residual::Residual<Norm, Attention, Add>>,
    pub mlp: residual::Residual<Norm, Mlp, Add>,
}

impl<X, H, O, Attention, Mlp, Norm, Add, Ctx> Module<(X, Ctx)>
    for OptionalPreNorm<Attention, Mlp, Norm, Add>
where
    Either<residual::Unnormed<Attention, Add>, residual::Residual<Norm, Attention, Add>>:
        Module<(X, Ctx), Output = H>,
    residual::Residual<Norm, Mlp, Add>: for<'h> Module<&'h H, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, ctx): (X, Ctx)) -> O {
        let hidden = self.attention.forward(&mut *device, (input, ctx));
        self.mlp.forward(device, &hidden)
    }
}

impl<'s, X, H, O, AttentionState, Attention, Mlp, Norm, Add, Env>
    Module<(X, Env, &'s mut AttentionState)> for OptionalPreNorm<Attention, Mlp, Norm, Add>
where
    Either<residual::Unnormed<Attention, Add>, residual::Residual<Norm, Attention, Add>>:
        Module<(X, Env, &'s mut AttentionState), Output = H>,
    residual::Residual<Norm, Mlp, Add>: for<'h> Module<&'h H, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, attention): (X, Env, &'s mut AttentionState),
    ) -> O {
        let hidden = self
            .attention
            .forward(&mut *device, (input, env, attention));
        self.mlp.forward(device, &hidden)
    }
}

pub(super) type NormalizedEncoder<
    Embedding,
    Qkv,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    const DEPTH: usize,
> = language::Normalized<
    language::Backbone<
        Embedding,
        Layers<
            [transformer::PreNorm<attention::Full<Qkv, Attend, Project>, Mlp, Norm, Add>; DEPTH],
        >,
    >,
    Norm,
>;

/// Source: vLLM `vllm/model_executor/models/bert.py`.
pub type BertSpladeSparseEmbeddingModel<
    Embedding,
    Qkv,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Projection,
    Activation,
    HeadNorm,
    Vocabulary,
    Pool,
    const DEPTH: usize,
> = language::Pooler<
    BertBody<Embedding, attention::Full<Qkv, Attend, Project>, Mlp, Norm, Add, DEPTH>,
    language::SparseHead<language::MaskedHead<Projection, Activation, HeadNorm, Vocabulary>, Pool>,
>;

type ModernBertBody<Embedding, Qkv, Position, Attend, Project, Mlp, Norm, Add, const DEPTH: usize> =
    language::Normalized<
        language::Backbone<
            Embedding,
            Layers<
                [OptionalPreNorm<
                    attention::Full<attention::Positioned<Qkv, Position>, Attend, Project>,
                    Mlp,
                    Norm,
                    Add,
                >; DEPTH],
            >,
        >,
        Norm,
    >;

/// Source: vLLM `vllm/model_executor/models/modernbert.py`.
pub type ModernBertModel<
    Embedding,
    Qkv,
    Position,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Pool,
    const DEPTH: usize,
> = language::Pooler<
    ModernBertBody<Embedding, Qkv, Position, Attend, Project, Mlp, Norm, Add, DEPTH>,
    Pool,
>;

/// Source: vLLM `vllm/model_executor/models/modernbert.py`.
pub type ModernBertForSequenceClassification<
    Embedding,
    Qkv,
    Position,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Pool,
    Projection,
    Activation,
    HeadNorm,
    Classify,
    const DEPTH: usize,
> = ModernBertModel<
    Embedding,
    Qkv,
    Position,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    language::SequenceHead<Pool, language::MaskedHead<Projection, Activation, HeadNorm, Classify>>,
    DEPTH,
>;

/// Source: vLLM `vllm/model_executor/models/modernbert.py`.
pub type ModernBertForTokenClassification<
    Embedding,
    Qkv,
    Position,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Projection,
    Activation,
    HeadNorm,
    Classify,
    const DEPTH: usize,
> = language::Readout<
    ModernBertBody<Embedding, Qkv, Position, Attend, Project, Mlp, Norm, Add, DEPTH>,
    language::MaskedHead<Projection, Activation, HeadNorm, Classify>,
>;

/// Source: vLLM `vllm/model_executor/models/bert_with_rope.py`.
pub type NomicBertModel<
    Embedding,
    Qkv,
    Position,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Pool,
    const DEPTH: usize,
> = language::Pooler<
    language::Backbone<
        Embedding,
        Layers<
            [transformer::PostNorm<
                attention::Full<attention::Positioned<Qkv, Position>, Attend, Project>,
                Mlp,
                Norm,
                Norm,
                Add,
            >; DEPTH],
        >,
    >,
    Pool,
>;

/// Source: vLLM `vllm/model_executor/models/bert_with_rope.py`.
pub type GteNewForSequenceClassification<
    Embedding,
    Qkv,
    Position,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Pool,
    Score,
    const DEPTH: usize,
> = NomicBertModel<
    Embedding,
    Qkv,
    Position,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    language::SequenceHead<Pool, Score>,
    DEPTH,
>;

/// Source: SGLang `python/sglang/srt/models/pixtral.py`.
pub type PixtralVisionModel<
    PatchEmbedding,
    Qkv,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Head,
    const DEPTH: usize,
> = language::Encoder<
    PatchEmbedding,
    [transformer::PreNorm<attention::Full<Qkv, Attend, Project>, Mlp, Norm, Add>; DEPTH],
    Head,
>;
