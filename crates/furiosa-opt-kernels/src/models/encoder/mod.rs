//! Encoder families and the layers they share.

use crate::modules::identity::Identity;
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
        [transformer::PreNorm<
            attention::Attention<Qkv, Identity, Attend, Project, "out_proj">,
            Mlp,
            Norm,
            Add,
        >; DEPTH],
    >,
    Norm,
>;
