//! The 14B block stack is replicated on each chip. Two stacks exceed a chip's
//! HBM, so A14B keeps their packed sources on the host and swaps once per schedule.

use crate::residency::{Cells, Pending, Resident};
use furiosa_opt_models::load::LoadError;
use furiosa_opt_models::models::diffusion::wan::{
    Experts, LAYERS, Transformer, block::Block, sampling::Profile, stages::Stages,
};
use furiosa_opt_std::prelude::Device;
use std::io;

type Blocks = [Block; LAYERS];

pub(super) enum Model {
    Single(Box<Transformer>),
    Pair { high: Box<Expert>, low: Box<Expert> },
}

pub(super) struct Expert {
    pub(super) stages: Stages,
    blocks: Resident<Blocks>,
}

/// Transfer ahead of first use. The single-transformer path borrows its original blocks.
pub(super) enum Loading<'a> {
    Single(&'a Transformer),
    Switching(&'a Stages, Pending<Blocks>),
}

pub(super) enum Active<'a> {
    Single(&'a Transformer),
    Switched(&'a Stages, Box<Blocks>),
}

impl Expert {
    fn new(weights: Box<Transformer<Cells>>, name: &str) -> Result<Box<Self>, LoadError> {
        let Transformer { stages, blocks } = *weights;
        let blocks = Resident::new(blocks);
        blocks.pin().map_err(|error| LoadError::Unsupported {
            name: name.into(),
            reason: format!("cannot pin the packed Wan blocks: {error}"),
        })?;
        Ok(Box::new(Self { stages, blocks }))
    }

    pub(super) fn prefetch(&self, device: &mut Device) -> io::Result<Loading<'_>> {
        Ok(Loading::Switching(
            &self.stages,
            self.blocks.prefetch(device)?,
        ))
    }
}

impl Model {
    pub(super) fn new(experts: Experts<Cells>) -> Result<Self, LoadError> {
        Ok(match experts {
            Experts::Single(weights) => Self::Single(weights),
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

    pub(super) fn start(&self, device: &mut Device) -> io::Result<Loading<'_>> {
        match self {
            Self::Single(weights) => Ok(Loading::Single(weights)),
            Self::Pair { high, .. } => high.prefetch(device),
        }
    }

    pub(super) fn low(&self) -> Option<&Expert> {
        match self {
            Self::Single(_) => None,
            Self::Pair { low, .. } => Some(low),
        }
    }
}

impl<'a> Loading<'a> {
    pub(super) fn stages(&self) -> &'a Stages {
        match self {
            Self::Single(weights) => &weights.stages,
            Self::Switching(stages, _) => stages,
        }
    }

    pub(super) async fn ready(self) -> io::Result<Active<'a>> {
        Ok(match self {
            Self::Single(weights) => Active::Single(weights),
            Self::Switching(stages, blocks) => Active::Switched(stages, blocks.ready().await?),
        })
    }
}

impl Active<'_> {
    pub(super) fn parts(&self) -> (&Stages, &Blocks) {
        match self {
            Self::Single(weights) => (&weights.stages, &weights.blocks),
            Self::Switched(stages, blocks) => (stages, blocks),
        }
    }
}
