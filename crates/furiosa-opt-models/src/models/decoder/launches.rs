//! The decoders the registry lists: what the calls of each return and may hold, and the launches of
//! one.
//!
//! - An [`Entry`] names no decoder type. The modules below make them, each named for how a launch
//!   attends: [`dense`] runs a call as one launch, [`windowed`] and [`chunked`] split its rows over
//!   several.
//! - The host packs every launch of a call beforehand, and a launch reads every operand from the
//!   placed metadata.
//! - A request's rows run in position order, so a later launch reads the keys and values that an
//!   earlier one wrote.

mod chunked;
mod dense;
mod windowed;

pub(crate) use dense::Adapting;
#[cfg(test)]
pub(super) use dense::limits;

use super::adapters::Adapter;
use super::cache::Cache;
use super::metadata::{Metadata, Packed};
use super::{Kind, Limits, Options};
use crate::Error;
use crate::checkpoint::{Checkpoint, View};
use crate::models::WeightOps;
use crate::registry::Candidate;
use crate::tensor::{Dtype, Rows, Tensor, copy_buffers, host};
use furiosa_opt_std::prelude::*;
use std::any::Any;

/// One decoder: what the registry chooses it by, what its calls return and may hold, and the
/// functions of its type that run them.
#[derive(Debug)]
pub(crate) struct Entry {
    pub(crate) candidate: Candidate<Options>,
    pub(crate) kind: Kind,
    /// The element type of the cached keys and values.
    pub(crate) kv_cache: Dtype,
    /// What a call may hold, batch-invariant or not.
    pub(super) limits: fn(bool) -> Limits,
    /// The adapter a checkpoint holds, for a decoder whose projections take one.
    pub(super) adapter: Option<fn(&Checkpoint) -> Result<Adapter<host::Storage>, Error>>,
    /// The metadata of a call's launches in the order they run, batch-invariant or not.
    pub(super) pack: fn(&Packed<'_>, bool) -> Result<Metadata<host::Dram>, Error>,
    /// How its weights move, read by a prefix and a quantization.
    pub(super) ops: &'static WeightOps,
    /// Runs a call on its loaded weights and returns once the device accepted its launches.
    pub(super) forward: fn(&dyn Any, &mut Device, Call<'_>) -> Result<Tensor, Error>,
}

impl AsRef<Candidate<Options>> for Entry {
    fn as_ref(&self) -> &Candidate<Options> {
        &self.candidate
    }
}

impl Entry {
    /// This decoder, for checkpoints that store its tensors under `scope` and not at their root.
    pub(crate) const fn scoped(mut self, scope: &'static str) -> Self {
        self.candidate.scope = scope;
        self
    }
}

/// Refuses a checkpoint that a decoder does not serve as the options ask.
type Check = fn(View<'_>, &Options) -> Result<(), Error>;

/// What one launch reads and writes beside the decoder's parameters.
pub(crate) struct Call<'a> {
    /// The token IDs of each launch's rows.
    pub(super) tokens: Vec<HbmBuffer>,
    pub(super) metadata: &'a Metadata,
    pub(super) caches: Vec<&'a mut Cache>,
}

impl<'a> Call<'a> {
    /// The caches of the call, as many as its decoder's limits list.
    fn caches<const N: usize>(&mut self) -> [&'a mut Cache; N] {
        let caches = std::mem::take(&mut self.caches);
        <[_; N]>::try_from(caches)
            .unwrap_or_else(|_| unreachable!("a packed call holds the caches its limits list"))
    }

    /// Runs the launches in turn and returns the kept rows' tokens. `submit` launches one over its token
    /// IDs and the views of its other arrays, and returns its rows' tokens.
    fn run(
        &self,
        device: &mut Device,
        mut submit: impl FnMut(
            &mut Device,
            &HbmBuffer,
            &mut dyn Iterator<Item = HbmBuffer>,
        ) -> Result<HbmBuffer, Error>,
    ) -> Result<Tensor, Error> {
        let layout = self.metadata.layout();
        let word = Rows::<i32, m![1]>::bytes();
        // The runtime allocates whole words of eight bytes, also for a call that keeps no row.
        let output = HbmBuffer::alloc(&*device, (layout.kept * word).next_multiple_of(8).max(8))?;
        let mut views = self.metadata.views()?.into_iter();
        for (launch, tokens) in layout.launches.iter().zip(&self.tokens) {
            Metadata::next_view(&mut views)?;
            let mut own = views.by_ref().take(launch.arrays.len() - 1);
            let chosen = submit(&mut *device, tokens, &mut own)?;
            let part = |buffer: &HbmBuffer, at: usize| buffer.alias(at * word..(at + 1) * word);
            let mut pairs = (launch.kept.iter())
                .map(|&(from, to)| Ok((part(&chosen, from)?, part(&output, to)?)))
                .collect::<Result<Vec<_>, Error>>()?;
            copy_buffers(device, pairs.iter_mut().map(|(from, to)| (&*from, to))).map(drop)?;
        }
        Rows::<i32, m![1]>::new(&output, 0..layout.kept)?.into_tensor::<m![1]>()
    }
}
