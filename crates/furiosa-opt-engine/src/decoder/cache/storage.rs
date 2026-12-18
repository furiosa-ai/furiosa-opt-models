//! HBM page allocation, stage-local aliases, and cached typed layer views.

use super::{CacheSpec, Kind};
use furiosa_opt_std::prelude::{Device, HbmBuffer};
use std::any::Any;
use std::io;
use std::mem;
use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, PoisonError};

/// The storage of a spec, with the views one decoder keeps of it.
pub struct Cache {
    /// Each layer's pages back to back, group by group in spec order.
    pub(super) layers: Vec<HbmBuffer>,
    /// Blocks per layer.
    pub(super) blocks: usize,
    /// The spec the layers were allocated for.
    pub(super) spec: CacheSpec,
    pub(super) views: Mutex<Views>,
}

/// The views a decoder keeps of a cache's layers.
pub(super) enum Views {
    /// No call has built any.
    Empty,
    /// Built by a call, and free.
    Free(Box<dyn Any + Send>),
    /// Lent to a call.
    Lent,
}

impl Cache {
    /// `blocks` blocks of every layer `spec` lists, on `device`; block `j` of a layer is its bytes
    /// `j * page..(j + 1) * page`.
    pub fn new(device: &Device, spec: &CacheSpec, blocks: usize) -> io::Result<Self> {
        let mut layers = Vec::new();
        for (group, size) in spec.groups.iter().zip(spec.sizes(blocks)?) {
            let count = group.layers.len();
            if matches!(group.kind, Kind::Paged { .. }) && count > 1 {
                // A layer entry offsets an indexed DMA from a single, constant-stride block table.
                let bytes = size.checked_mul(count).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "paged cache size overflow")
                })?;
                let backing = HbmBuffer::alloc(device, bytes).map_err(io::Error::other)?;
                for start in (0..bytes).step_by(size) {
                    layers.push(
                        backing
                            .alias(start..start + size)
                            .map_err(io::Error::other)?,
                    );
                }
            } else {
                for _ in 0..count {
                    layers.push(HbmBuffer::alloc(device, size).map_err(io::Error::other)?);
                }
            }
        }
        Ok(Self {
            layers,
            blocks,
            spec: spec.clone(),
            views: Mutex::new(Views::Empty),
        })
    }

    /// Each layer's storage, group by group in spec order.
    pub fn layers(&self) -> &[HbmBuffer] {
        &self.layers
    }

    /// Blocks per layer.
    pub fn blocks(&self) -> usize {
        self.blocks
    }

    /// The spec the cache was allocated for.
    pub fn spec(&self) -> &CacheSpec {
        &self.spec
    }

    /// The views `build` makes of the layers, lent to one call at a time: the first call that asks
    /// for views of type `V` builds them, and they stay until a call asks for another type.
    pub(in crate::decoder) fn lend<V: Send + 'static>(
        &self,
        build: impl FnOnce(&[HbmBuffer]) -> io::Result<V>,
    ) -> io::Result<Lent<'_, V>> {
        lend(&self.views, &self.layers, build)
    }
}

/// A cache's views lent to one call; they return to the cache when the loan drops.
pub(in crate::decoder) struct Lent<'c, V: Send + 'static> {
    slot: &'c Mutex<Views>,
    /// Present until the loan drops.
    views: Option<Box<V>>,
}

impl<V: Send + 'static> Deref for Lent<'_, V> {
    type Target = V;

    fn deref(&self) -> &V {
        (self.views.as_deref()).unwrap_or_else(|| unreachable!("a loan holds its views"))
    }
}

impl<V: Send + 'static> DerefMut for Lent<'_, V> {
    fn deref_mut(&mut self) -> &mut V {
        (self.views.as_deref_mut()).unwrap_or_else(|| unreachable!("a loan holds its views"))
    }
}

impl<V: Send + 'static> Drop for Lent<'_, V> {
    fn drop(&mut self) {
        let views = match self.views.take() {
            Some(views) => Views::Free(views),
            None => Views::Empty,
        };
        *self.slot.lock().unwrap_or_else(PoisonError::into_inner) = views;
    }
}

/// Lend cached typed views, building them once for the underlying layer buffers.
fn lend<'a, V: Send + 'static>(
    slot: &'a Mutex<Views>,
    layers: &[HbmBuffer],
    build: impl FnOnce(&[HbmBuffer]) -> io::Result<V>,
) -> io::Result<Lent<'a, V>> {
    let mut guard = slot.lock().unwrap_or_else(PoisonError::into_inner);
    let views = match mem::replace(&mut *guard, Views::Lent) {
        Views::Lent => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cache is already borrowed",
            ));
        }
        Views::Free(views) => views.downcast::<V>().ok(),
        Views::Empty => None,
    };
    drop(guard);
    let mut lent = Lent { slot, views };
    if lent.views.is_none() {
        lent.views = Some(Box::new(build(layers)?));
    }
    Ok(lent)
}
