//! The caches a decoder's calls attend to: storage a framework allocates from a `Spec`, and the
//! views of it that the decoder's calls borrow.
//!
//! - A `Spec` is layers that share one entry format: an entry is a block of positions in a paged
//!   cache, and a state in a recurrent one. A decoder lists a spec for each cache its calls take.
//! - A `Cache` holds `count` entries of every layer of one spec, a U8 `[count, entry_bytes]` tensor
//!   each. The layers it allocates occupy
//!   consecutive memory, in spec order; a paged cache on the caller's storage requires the same.
//! - A `Table` names the entries of one cache that a sequence reads and writes.
//! - A decoder's first call builds its views of a cache's layers; every later call borrows them.

use crate::Error;
use crate::tensor::{Dtype, Tensor, device};
use furiosa_opt_kernels::tensor::cache::Block;
use furiosa_opt_std::prelude::{AxisName, Device, HbmBuffer};
use std::any::Any;
use std::fmt;

/// The bytes of a layer that a device table's I32 byte offsets reach.
const REACH: usize = 1 << 31;

/// The cached positions the layers of a paged cache attend to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Window {
    /// All of them.
    #[default]
    Full,
    /// This many of the most recent ones.
    Sliding(usize),
    /// Those of the row's own chunk, of this many positions each.
    Chunked(usize),
}

/// The layers and the entry format of one [`Cache`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Spec {
    /// Keys and values: an entry is a block of `block_size` positions, `block_bytes` in one layer.
    Paged {
        layers: Vec<usize>,
        block_size: usize,
        block_bytes: usize,
        window: Window,
    },
    /// Recurrent states: an entry is one state, `state_bytes` in one layer.
    Recurrent {
        layers: Vec<usize>,
        state_bytes: usize,
    },
}

/// The entries of one [`Cache`] that a sequence reads and writes.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Table {
    /// The blocks that hold the sequence's positions, in position order.
    Paged(Vec<u32>),
    /// The state the appended tokens start from, a zero state without one, and the states they
    /// write: one after the last token, or one after each token.
    Recurrent { read: Option<u32>, write: Vec<u32> },
}

impl Spec {
    /// Keys and values in blocks of [`Block`] positions, of `block_bytes` in each of `layers`.
    pub(super) fn paged(layers: Vec<usize>, block_bytes: usize, window: Window) -> Self {
        Self::Paged {
            layers,
            block_size: Block::SIZE,
            block_bytes,
            window,
        }
    }

    /// The model layers the cache holds, in storage order.
    pub fn layers(&self) -> &[usize] {
        match self {
            Self::Paged { layers, .. } | Self::Recurrent { layers, .. } => layers,
        }
    }

    /// Bytes one entry spans in one layer, on each chip.
    pub fn entry_bytes(&self) -> usize {
        match *self {
            Self::Paged { block_bytes, .. } => block_bytes,
            Self::Recurrent { state_bytes, .. } => state_bytes,
        }
    }

    /// Bytes one entry spans across all layers, on each chip.
    pub fn total_entry_bytes(&self) -> usize {
        self.layers().len() * self.entry_bytes()
    }

    /// Maximum entries whose byte offsets within a layer fit I32; zero for a spec of no layer or of
    /// empty entries.
    pub fn capacity(&self) -> usize {
        self.check().map_or(0, |()| REACH / self.entry_bytes())
    }

    /// Maximum entries whose layers fit `bytes_per_chip` together, at most [`Self::capacity`].
    pub fn fit(&self, bytes_per_chip: usize) -> usize {
        match self.capacity() {
            0 => 0,
            capacity => (bytes_per_chip / self.total_entry_bytes()).min(capacity),
        }
    }

    /// Refuses a spec of no layer or of empty entries.
    fn check(&self) -> Result<(), Error> {
        let reason = match self {
            _ if self.layers().is_empty() => "cache spec lists no layer",
            _ if self.entry_bytes() == 0 => "cache entries hold no bytes",
            Self::Paged { block_size: 0, .. } => "cache blocks hold no position",
            _ => return Ok(()),
        };
        Err(Error::invalid(reason))
    }

    /// Refuses no entry a layer, and more than `capacity`.
    fn admit(&self, count: usize) -> Result<(), Error> {
        self.check()?;
        if count == 0 {
            return Err(Error::invalid("a cache holds at least one entry"));
        }
        if count > self.capacity() {
            return Err(Error::invalid("cache entries pass I32 byte offsets"));
        }
        Ok(())
    }
}

/// The storage of one [`Spec`], with the views one decoder keeps of it.
pub struct Cache {
    /// Each layer's entries, in spec order.
    layers: Vec<Tensor>,
    /// Entries per layer.
    count: usize,
    spec: Spec,
    /// The decoder's own type of views; none before its first call.
    views: Option<Box<dyn Any + Send + Sync>>,
}

impl fmt::Debug for Cache {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Cache")
            .field("count", &self.count)
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl Cache {
    /// Allocate `count` entries of every layer `spec` lists on `device`; refuses none, and more
    /// than the spec's capacity.
    ///
    /// The layers are slices of one allocation in spec order, so each starts `count` entries after
    /// the one before it.
    pub fn new(device: &Device, spec: &Spec, count: usize) -> Result<Self, Error> {
        spec.admit(count)?;
        let entries = (count.checked_mul(spec.layers().len()))
            .ok_or_else(|| Error::invalid("cache size overflows usize"))?;
        let backing =
            Tensor::<device::Dram>::empty(device, vec![entries, spec.entry_bytes()], Dtype::U8)?;
        let layers = (0..entries)
            .step_by(count)
            .map(|start| backing.slice(start..start + count))
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_layers(spec, layers)
    }

    /// A cache on the caller's storage: `layers` holds a U8 `[count, entry_bytes]` tensor for each
    /// layer of `spec`, in its order, all of one `count`.
    ///
    /// A device addresses every layer of a paged cache from the first one, so they must follow one
    /// another in memory, as slices of one tensor do.
    pub fn from_layers(spec: &Spec, layers: Vec<Tensor>) -> Result<Self, Error> {
        spec.check()?;
        if layers.len() != spec.layers().len() {
            return Err(Error::invalid(
                "a cache holds a tensor for each layer of its spec",
            ));
        }
        let entries = |layer: &Tensor| match (layer.dtype(), layer.shape()) {
            (Dtype::U8, &[count, bytes]) if bytes == spec.entry_bytes() => Ok(count),
            _ => Err(Error::invalid(
                "a cache layer is a U8 tensor of whole entries",
            )),
        };
        let count = entries(&layers[0])?;
        for layer in &layers {
            if entries(layer)? != count {
                return Err(Error::invalid("cache layers have unequal sizes"));
            }
        }
        spec.admit(count)?;
        let apart = |pair: &[Tensor]| {
            pair[0].buffer().addr() + pair[0].buffer().size() != pair[1].buffer().addr()
        };
        if matches!(spec, Spec::Paged { .. }) && layers.windows(2).any(apart) {
            return Err(Error::invalid(
                "paged cache layers do not follow one another",
            ));
        }
        Ok(Self {
            layers,
            count,
            spec: spec.clone(),
            views: None,
        })
    }

    /// The spec the cache was built for.
    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    /// Entries per layer.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Device bytes of all layers together, on each chip.
    pub fn bytes(&self) -> usize {
        self.layers.len() * self.count * self.spec.entry_bytes()
    }

    /// Each layer's entries as U8 `[count, entry_bytes]`, in spec order.
    pub fn layers(&self) -> &[Tensor] {
        &self.layers
    }

    /// The entries of model layer `layer_id`, or `None` when the spec does not list it.
    pub fn layer(&self, layer_id: usize) -> Option<&Tensor> {
        let at = (self.spec.layers().iter()).position(|&layer| layer == layer_id)?;
        self.layers.get(at)
    }

    /// The blocks that `bind` splits every layer's storage into: the first call that asks for blocks of
    /// type `V` binds them, and they stay until a call asks for another type.
    pub(super) fn blocks_mut<V: Send + Sync + 'static, E>(
        &mut self,
        bind: impl FnOnce(Vec<HbmBuffer>) -> Result<V, E>,
    ) -> Result<&mut V, Error>
    where
        Error: From<E>,
    {
        if !self.views.as_ref().is_some_and(|views| views.is::<V>()) {
            let layers = self.layers.iter().map(|layer| layer.clone().into_buffer());
            self.views = Some(Box::new(bind(layers.collect())?));
        }
        Ok((self.views.as_mut())
            .and_then(|views| views.downcast_mut::<V>())
            .unwrap_or_else(|| unreachable!("the cache holds views of the type just built")))
    }

    /// Refuses `caches` unless they hold one for each of `specs`, in order.
    pub(super) fn check_all(specs: &[Spec], caches: &[&Self]) -> Result<(), Error> {
        if caches.len() != specs.len() {
            return Err(Error::invalid("call holds a cache for each cache spec"));
        }
        if (caches.iter().zip(specs)).any(|(cache, spec)| cache.spec() != spec) {
            return Err(Error::invalid("cache was allocated for another model"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_std::prelude::Topology;
    use std::ops::Range;

    /// Pages of 16 positions and `block_bytes` bytes, over `layers`.
    fn paged(block_bytes: usize, layers: Range<usize>) -> Spec {
        Spec::Paged {
            layers: layers.collect(),
            block_size: 16,
            block_bytes,
            window: Window::Full,
        }
    }

    /// States of `state_bytes` bytes, over `layers`.
    fn recurrent(state_bytes: usize, layers: Range<usize>) -> Spec {
        Spec::Recurrent {
            layers: layers.collect(),
            state_bytes,
        }
    }

    fn device() -> Device {
        furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 })
    }

    /// Layers of whole entries follow one another in memory, each found by its model index.
    #[test]
    fn allocates_every_layer() -> Result<(), Error> {
        let device = device();
        for spec in [paged(64, 2..5), recurrent(32, 2..5)] {
            let cache = Cache::new(&device, &spec, 3)?;
            let size = 3 * spec.entry_bytes();
            assert_eq!((cache.count(), cache.bytes()), (3, 3 * size));
            assert_eq!(cache.spec(), &spec);
            for (id, layer) in (2..5).zip(cache.layers()) {
                assert_eq!(layer.shape(), [3, spec.entry_bytes()]);
                assert_eq!(layer.dtype(), Dtype::U8);
                assert_eq!(
                    cache.layer(id).unwrap().buffer().addr(),
                    layer.buffer().addr()
                );
            }
            assert!(cache.layer(0).is_none() && cache.layer(5).is_none());
            for pair in cache.layers().windows(2) {
                assert_eq!(pair[0].buffer().addr() + size, pair[1].buffer().addr());
            }
        }
        Ok(())
    }

    /// Each rule refuses a cache that breaks only it, with its own message.
    #[test]
    fn refuses_unallocatable_caches() {
        let device = device();
        let tokenless = Spec::Paged {
            layers: vec![0],
            block_size: 0,
            block_bytes: 64,
            window: Window::Full,
        };
        let past = "cache entries pass I32 byte offsets";
        for (spec, count, message) in [
            (paged(64, 0..1), 0, "a cache holds at least one entry"),
            (paged(64, 0..0), 1, "cache spec lists no layer"),
            (recurrent(0, 0..1), 1, "cache entries hold no bytes"),
            (tokenless, 1, "cache blocks hold no position"),
            (paged(64, 0..1), (1 << 25) + 1, past),
            (recurrent(64, 0..1), usize::MAX, past),
        ] {
            let error = Cache::new(&device, &spec, count).expect_err(message);
            assert!(matches!(&error, Error::InvalidInput(reason) if reason == message));
        }
        assert!(paged(64, 0..1).admit(1 << 25).is_ok());
    }

    /// A cache on the caller's tensors shares them; tensors that are not its layers are refused.
    #[test]
    fn holds_the_callers_layers() -> Result<(), Error> {
        let device = device();
        let backing = Tensor::<device::Dram>::empty(&device, vec![8, 64], Dtype::U8)?;
        let slices = |rows: &[Range<usize>]| {
            (rows.iter())
                .map(|rows| backing.slice(rows.clone()))
                .collect::<Result<Vec<_>, _>>()
        };
        let cache = Cache::from_layers(&paged(64, 0..2), slices(&[2..4, 4..6])?)?;
        assert_eq!((cache.count(), cache.bytes()), (2, 256));
        let layer = cache.layer(1).unwrap().buffer();
        assert_eq!(layer.addr(), backing.buffer().addr() + 256);
        Cache::from_layers(&recurrent(64, 0..2), slices(&[4..6, 0..2])?)?;

        let words = Tensor::<device::Dram>::empty(&device, vec![2, 16], Dtype::I32)?;
        let partial = Tensor::<device::Dram>::empty(&device, vec![2, 96], Dtype::U8)?;
        let missing = "a cache holds a tensor for each layer of its spec";
        let whole = "a cache layer is a U8 tensor of whole entries";
        let apart = "paged cache layers do not follow one another";
        for (layers, message) in [
            (vec![], missing),
            (slices(&[Range { start: 0, end: 2 }])?, missing),
            (slices(&[0..2, 2..3])?, "cache layers have unequal sizes"),
            (vec![words.clone(), words], whole),
            (vec![partial.clone(), partial], whole),
            (slices(&[0..0, 0..0])?, "a cache holds at least one entry"),
            (slices(&[0..2, 4..6])?, apart),
            (slices(&[2..4, 0..2])?, apart),
        ] {
            let error = Cache::from_layers(&paged(64, 0..2), layers).expect_err(message);
            assert!(
                matches!(&error, Error::InvalidInput(reason) if reason == message),
                "{message}: {error}"
            );
        }
        Ok(())
    }

    /// A budget fits as many entries as it pays for, up to the I32 offset cap.
    #[test]
    fn fits_entries_into_a_budget() {
        for spec in [paged(64, 0..2), recurrent(32, 2..5)] {
            let bytes = spec.total_entry_bytes();
            assert_eq!(bytes, spec.layers().len() * spec.entry_bytes());
            for count in [1, 2, 7] {
                assert_eq!(spec.fit(count * bytes), count);
                assert_eq!(spec.fit(count * bytes - 1), count - 1);
            }
            assert_eq!(spec.capacity(), (1 << 31) / spec.entry_bytes());
            assert_eq!((spec.fit(0), spec.fit(usize::MAX)), (0, spec.capacity()));
        }
        for empty in [paged(64, 0..0), paged(0, 0..1), recurrent(0, 0..1)] {
            assert_eq!((empty.capacity(), empty.fit(4096)), (0, 0));
        }
    }
}
