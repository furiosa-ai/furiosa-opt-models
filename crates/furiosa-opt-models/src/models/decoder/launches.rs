//! The decoders the registry lists: what the calls of each return and may hold, and the launches of
//! one.
//!
//! - An [`Entry`] names no decoder type. The modules below make them, each named for how a launch
//!   attends: [`dense`] runs a part of a call as one launch, [`windowed`] and [`chunked`] split its
//!   rows over several.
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
use super::metadata::{Metadata, Packed, Plan};
use super::{Kind, Limits, Options};
use crate::Error;
use crate::checkpoint::{Checkpoint, View};
use crate::models::parameters;
use crate::registry::Candidate;
use crate::tensor::{Dtype, Tensor, host};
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
    /// The launches of one part of a call in the order they run, batch-invariant or not.
    pub(super) pack: fn(&Packed<'_>, bool) -> Result<Vec<Plan>, Error>,
    /// How its parameters move, read by a prefix and a quantization.
    pub(super) ops: &'static parameters::Ops,
    /// Runs a call on its loaded parameters and returns once the device accepted its launches.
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

/// What one call reads and writes beside the decoder's parameters.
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

    /// Runs the launches in turn and returns the kept rows, each a `Row` of `T`. `submit` launches one
    /// over its token IDs, its adapters and the views of its other arrays, and returns its output.
    fn run<T: Scalar, Row: M>(
        &self,
        device: &mut Device,
        mut submit: impl FnMut(
            &mut Device,
            &HbmBuffer,
            &[Adapter],
            &mut dyn Iterator<Item = HbmBuffer>,
        ) -> Result<HbmBuffer, Error>,
    ) -> Result<Tensor, Error> {
        let layout = self.metadata.layout();
        let mut views = self.metadata.views()?.into_iter();
        let written = (layout.launches.iter().zip(&self.tokens))
            .map(|(launch, tokens)| {
                Metadata::next_view(&mut views)?;
                let mut own = views.by_ref().take(launch.arrays.len() - 1);
                submit(&mut *device, tokens, &launch.adapters, &mut own)
            })
            .collect::<Result<_, Error>>()?;
        layout.gather::<T, Row>(device, written)
    }
}

#[cfg(test)]
mod tests {
    use super::super::metadata::{Launch, Layout};
    use super::*;

    fn layout(kept: &[&[(usize, usize)]]) -> Layout {
        let launches = kept
            .iter()
            .map(|rows| Launch {
                arrays: 0..0,
                rows: Vec::new(),
                kept: rows.to_vec(),
                adapters: Vec::new(),
            })
            .collect();
        Layout {
            launches,
            spans: Vec::new(),
            kept: kept.iter().map(|rows| rows.len()).sum(),
            counts: Vec::new(),
        }
    }

    /// Keeping no row releases the launch envelope even while its empty result stays alive;
    /// useful rows share the envelope until dropped, and multiple or reordered launches copy in
    /// step order.
    #[tokio::test]
    async fn assembles_empty_single_and_multi_launch_outputs() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let bytes = 65536 * size_of::<i32>();

        let available = device.memory().usage().available;
        let place = HbmBuffer::alloc(&device, bytes)?;
        let useful = layout(&[&[(0, 0)]]).gather::<i32, m![1]>(&mut device, vec![place])?;
        assert_eq!(useful.shape(), [1]);
        assert!(available - device.memory().usage().available >= bytes);
        drop(useful);

        let available = device.memory().usage().available;
        let place = HbmBuffer::alloc(&device, bytes)?;
        let empty = layout(&[&[]]).gather::<i32, m![1]>(&mut device, vec![place])?;
        assert_eq!(empty.shape(), [0]);
        assert!(available - device.memory().usage().available < bytes);

        async fn upload(device: &mut Device, values: &[i32]) -> Result<HbmBuffer, Error> {
            let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let host = crate::tensor::Tensor::<host::Dram>::from_bytes(
                &raw,
                vec![values.len()],
                crate::Dtype::I32,
            )?;
            Ok(host.to_device(device).await?.into_buffer())
        }
        let a = upload(&mut device, &[10, 20, 99]).await?;
        let b = upload(&mut device, &[88]).await?;
        let c = upload(&mut device, &[30, 40, 50]).await?;
        let joined = layout(&[&[(0, 0), (1, 1)], &[], &[(0, 2), (1, 3), (2, 4)]])
            .gather::<i32, m![1]>(&mut device, vec![a, b, c])?;
        assert_eq!(joined.shape(), [5]);
        let host = joined.to_host(&mut device).await?;
        let values: Vec<i32> = host
            .bytes()?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| i32::from_le_bytes(w))
            .collect();
        assert_eq!(values, [10, 20, 30, 40, 50]);

        let reordered = upload(&mut device, &[70, 60, 80]).await?;
        let scattered = layout(&[&[(1, 0), (0, 1), (2, 2)]])
            .gather::<i32, m![1]>(&mut device, vec![reordered])?;
        let host = scattered.to_host(&mut device).await?;
        let values: Vec<i32> = host
            .bytes()?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| i32::from_le_bytes(w))
            .collect();
        assert_eq!(values, [60, 70, 80]);
        Ok(())
    }
}
