//! Encoder families and the layers they share.

use crate::modules::{attention, language, transformer};

pub mod bert;
pub mod clip;
pub mod siglip;
pub mod xlm_roberta;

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
        [transformer::PreNorm<attention::Full<Qkv, Attend, Project>, Mlp, Norm, Add>; DEPTH],
    >,
    Norm,
>;
