//! The 14B block stack is replicated on each chip. Two stacks exceed a chip's
//! HBM, so A14B keeps their packed sources on the host and swaps once per schedule.

use crate::residency::{Cells, Pending, Resident};
use furiosa_opt_models::load::LoadError;
use furiosa_opt_models::models::diffusion::wan::{
    Experts,
    denoiser::{LAYERS, Transformer, block::Block, stages::Stages},
    sampling::Profile,
};
use furiosa_opt_std::prelude::Device;
use std::{io, sync::Arc};

type Blocks = [Block; LAYERS];

pub(super) enum Model {
    Single(Arc<Transformer>),
    Pair { high: Arc<Expert>, low: Arc<Expert> },
}

pub(super) struct Expert {
    pub(super) stages: Stages,
    blocks: Resident<Blocks>,
}

/// Transfer ahead of first use. The single-transformer path borrows its original blocks.
pub(super) enum Loading {
    Single(Arc<Transformer>),
    Switching(Arc<Expert>, Pending<Blocks>),
}

pub(super) enum Active {
    Single(Arc<Transformer>),
    Switched(Arc<Expert>, Box<Blocks>),
}

impl Expert {
    fn new(weights: Box<Transformer<Cells>>, name: &str) -> Result<Arc<Self>, LoadError> {
        let Transformer { stages, blocks } = *weights;
        let blocks = Resident::new(blocks);
        blocks.pin().map_err(|error| LoadError::Unsupported {
            name: name.into(),
            reason: format!("cannot pin the packed Wan blocks: {error}"),
        })?;
        Ok(Arc::new(Self { stages, blocks }))
    }

    pub(super) fn prefetch(self: &Arc<Self>, device: &mut Device) -> io::Result<Loading> {
        Ok(Loading::Switching(
            Arc::clone(self),
            self.blocks.prefetch(device)?,
        ))
    }
}

impl Model {
    pub(super) fn new(experts: Experts<Cells>) -> Result<Self, LoadError> {
        Ok(match experts {
            Experts::Single(weights) => Self::Single(Arc::from(weights)),
            Experts::Pair { high, low } => Self::Pair {
                high: Expert::new(high, "transformer.blocks")?,
                low: Expert::new(low, "transformer_2.blocks")?,
            },
        })
    }

    pub(super) fn profile(&self) -> Profile {
        match self {
            Self::Single(_) => Profile::Wan21,
            Self::Pair { .. } => Profile::Wan22,
        }
    }

    pub(super) fn start(&self, device: &mut Device) -> io::Result<Loading> {
        match self {
            Self::Single(weights) => Ok(Loading::Single(Arc::clone(weights))),
            Self::Pair { high, .. } => high.prefetch(device),
        }
    }

    pub(super) fn low(&self) -> Option<Arc<Expert>> {
        match self {
            Self::Single(_) => None,
            Self::Pair { low, .. } => Some(Arc::clone(low)),
        }
    }
}

impl Loading {
    pub(super) fn stages(&self) -> &Stages {
        match self {
            Self::Single(weights) => &weights.stages,
            Self::Switching(expert, _) => &expert.stages,
        }
    }

    pub(super) async fn ready(self) -> io::Result<Active> {
        Ok(match self {
            Self::Single(weights) => Active::Single(weights),
            Self::Switching(expert, blocks) => Active::Switched(expert, blocks.ready().await?),
        })
    }
}

impl Active {
    pub(super) fn parts(&self) -> (&Stages, &Blocks) {
        match self {
            Self::Single(weights) => (&weights.stages, &weights.blocks),
            Self::Switched(expert, blocks) => (&expert.stages, blocks),
        }
    }
}
