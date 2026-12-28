//! Encoder families and the layers they share.

use crate::Module;
use crate::modules::generic::Layers;
use crate::modules::{attention, language, transformer};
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
