//! Decoders whose calls take several launches: each of the model whole, over part of the rows.
//!
//! - A request's rows run in position order, so a later launch reads the keys and values that an
//!   earlier one wrote.
//! - The host packs every launch of a call beforehand, so a call's rows bound its metadata.

use super::cache::Cache;
use super::launch::{Call, Calls};
use super::metadata::{Array, Packed, Request, Staged};
use super::{Kind, Limits};
use crate::Error;
use crate::checkpoint::{Delta, Host, Load, Storage, Transfer};
use crate::models::{Parameters, viewed};
use crate::registry::erased::Model;
use crate::tensor::{Dtype, Rows, Tensor, copy_buffers};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

mod grouped;
mod nemo;

/// A decoder whose calls return the token of each kept row over launches of its own, each run by
/// `Kernel`, the decoder as the registry has it launched.
pub(crate) trait Launches<Kernel> {
    const CHIPS: usize = 1;
    /// The element type of the cached keys and values.
    const KV_CACHE: Dtype = Dtype::Bf16;

    fn limits() -> Limits;

    /// The launches of a call, in the order they run.
    fn stage(packed: &Packed<'_>, batch_invariant: bool) -> Result<Vec<Staged>, Error>;

    fn forward(kernel: &Kernel, device: &mut Device, call: Call<'_>) -> Result<Tensor, Error>;
}

impl Calls {
    /// The calls of a decoder `D` that splits them over launches of `Kernel` and runs no adapter.
    pub(crate) const fn launches<D: Launches<Kernel> + 'static, Kernel>() -> Self
    where
        Kernel: Transfer<In<Dram> = Kernel> + Send + Sync + 'static,
        Kernel::In<Storage>: Load,
        Kernel::In<Delta>: Load,
        Kernel::In<Host>: Send + Sync + 'static,
    {
        Self {
            kind: Kind::Tokens,
            chips: D::CHIPS,
            kv_cache: D::KV_CACHE,
            limits: |_| D::limits(),
            adapter: |_| {
                Err(Error::Unsupported {
                    name: "adapters".into(),
                    reason: "the decoder's projections take no adapter".into(),
                })
            },
            pack: |sequences, caches, batch_invariant| {
                let packed = Packed::new(sequences, &D::limits(), caches)?;
                packed.launches(D::stage(&packed, batch_invariant)?)
            },
            constants: |_| Ok(Arc::new(())),
            open: |checkpoint, scope, quantization| {
                Box::new(Model {
                    parameters: Parameters::<Kernel>::new(checkpoint, scope, quantization),
                    forward: D::forward,
                })
            },
        }
    }
}

/// Runs the launches of `call` in turn and returns its kept rows' tokens. `submit` launches one
/// over its token IDs and the views of its other arrays, and returns its rows' tokens.
fn run(
    device: &mut Device,
    call: &Call<'_>,
    mut submit: impl FnMut(
        &mut Device,
        &HbmBuffer,
        &mut dyn Iterator<Item = HbmBuffer>,
    ) -> Result<HbmBuffer, Error>,
) -> Result<Tensor, Error> {
    let layout = call.metadata.layout();
    let word = Rows::<i32, m![1]>::bytes();
    // The runtime allocates whole words of eight bytes, also for a call that keeps no row.
    let output = HbmBuffer::alloc(&*device, (layout.kept * word).next_multiple_of(8).max(8))?;
    let mut views = call.metadata.views()?.into_iter();
    for (launch, tokens) in layout.launches.iter().zip(&call.tokens) {
        viewed(&mut views)?;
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

/// BF16 values as the words that hold them.
fn words(values: &[bf16]) -> Vec<i32> {
    (values.chunks_exact(2))
        .map(|pair| (u32::from(pair[0].to_bits()) | u32::from(pair[1].to_bits()) << 16) as i32)
        .collect()
}
