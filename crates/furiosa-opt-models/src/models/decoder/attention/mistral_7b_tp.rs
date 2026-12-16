//! Two-chip sharded BF16 composition for the Mistral-7B checkpoint geometry.

use super::{Geometry as CheckpointGeometry, llama, mistral};
use crate::Module;
use crate::load::{Checkpoint, Context as LoadContext, Load, LoadError, Named};
use crate::models::decoder::{self, form};
use crate::models::{Class, Family, Implements};
use crate::ops::attention::geometry;
use crate::tensor::parallel::{Parallel, Parallelism};
use furiosa_opt_std::prelude::*;

type MistralSize = llama::Size<"Mistral-7B">;
type Hidden = <MistralSize as CheckpointGeometry>::Hidden;
type Intermediate = <MistralSize as CheckpointGeometry>::Intermediate;
type Vocabulary = <MistralSize as CheckpointGeometry>::Vocabulary;
type QueryHeads = mistral::Queries;

/// Decoder layers in the compiled Mistral-7B tensor-parallel composition.
pub const LAYERS: usize = 32;

/// Decoder shape used by the parallel Mistral-7B model composition.
pub type Shape = decoder::Geometry<
    Hidden,
    Intermediate,
    Vocabulary,
    QueryHeads,
    decoder::Group<
        mistral::Heads,
        mistral::Head,
        mistral::Groups,
        mistral::QueryWidth,
        mistral::KvWidth,
        mistral::Head,
        mistral::Windows,
    >,
>;

/// Projection layout that shards query, key, value, attention output, gate, up, and down weights.
pub type Projections = decoder::Projections<
    form::ShardedAffine<Hidden, mistral::QueryWidth>,
    form::ShardedAffine<Hidden, mistral::KvWidth>,
    form::ShardedAffine<Hidden, mistral::KvWidth>,
    form::ShardedAffine<mistral::QueryWidth, Hidden>,
    form::ShardedAffine<Hidden, Intermediate>,
    form::ShardedAffine<Hidden, Intermediate>,
    form::ShardedAffine<Intermediate, Hidden>,
>;

/// Mistral-7B composition with two tensor-parallel shards and checkpoint-matching BF16 weights.
pub type Model = mistral::Model<
    bf16,
    Parallel<2>,
    Shape,
    Projections,
    LAYERS,
    { <MistralSize as CheckpointGeometry>::EPSILON },
    { geometry::scale(mistral::Head::SIZE) },
>;

/// Configuration paired with [`Model`] for model-side checkpoint validation.
pub type Config = mistral::Config<
    Shape,
    Projections,
    LAYERS,
    { <MistralSize as CheckpointGeometry>::EPSILON },
    { geometry::scale(mistral::Head::SIZE) },
    (),
    Parallel<2>,
>;

/// The one-row Mistral model call, with cache and attention operands supplied by the caller.
#[derive(DeviceSend)]
pub struct Call {
    /// The checkpoint's embedding, layers, norm and vocabulary projection.
    pub model: Model,
}

impl<'a> Load<&'a Checkpoint> for Call {
    fn load(context: &mut LoadContext<'_>, checkpoint: &'a Checkpoint) -> Result<Self, LoadError> {
        let body = Named::<"model", Model::Body>::load(context, checkpoint)?.0;
        let head = Named::<"lm_head", Model::Head>::load(context, checkpoint)?.0;
        Ok(Self {
            model: crate::Then(body, head),
        })
    }
}

impl Implements for Call {
    const SIZE: &'static str = <MistralSize as CheckpointGeometry>::SIZE;
    const CLASS: Class = Class {
        family: "mistral",
        name: "ForCausalLM",
    };

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        Config::parse(source.config()).map_err(|error| {
            let (name, reason) = ("config.json".into(), error.to_string());
            match error.kind() {
                std::io::ErrorKind::Unsupported => LoadError::Unsupported { name, reason },
                _ => LoadError::InvalidData { name, reason },
            }
        })?;
        let names = source.names();
        let holds = |name: &str| names.iter().any(|stored| stored == name);
        if holds("model.embed_tokens.weight") && holds("lm_head.weight") {
            Ok("")
        } else {
            Err(LoadError::InvalidData {
                name: "Mistral-7B weights".into(),
                reason: "checkpoint must hold model.embed_tokens.weight and lm_head.weight".into(),
            })
        }
    }
}

impl<'i, 'c, 's> Module<&'i mut mistral::Context<'c, bf16, LAYERS, Parallel<2>>, (), &'s mut ()>
    for Call
{
    type Output = HbmTensor<bf16, <Parallel<2> as Parallelism>::Chip, m![{ Symbol<Vocabulary> }]>;

    fn forward(
        &self,
        device: &mut Device,
        (): (),
        (): &'s mut (),
        context: &'i mut mistral::Context<'c, bf16, LAYERS, Parallel<2>>,
    ) -> Self::Output {
        let (token, (cache, contexts)) = context;
        let mut hidden = self
            .model
            .0
            .0
            .embedding
            .forward(device, (), &mut (), &*token);
        let cache = &mut **cache;
        let layers = &self.model.0.0.body.layers.0;
        for (at, operands) in contexts.iter().enumerate() {
            let mut state = (
                (
                    (((), ()), ((), ()), ((), ())),
                    (&mut cache[at], &operands.write, &operands.read),
                    (),
                ),
                ((((), ()), ()), ((), ())),
            );
            hidden = layers[at].forward(device, operands, &mut state, hidden);
        }
        let hidden = self.model.0.1.forward(device, (), &mut (), &hidden);
        self.model.1.forward(device, (), &mut ((), ()), &hidden)
    }
}
