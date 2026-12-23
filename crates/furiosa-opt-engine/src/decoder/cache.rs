//! The cache a decoder's calls attend to: storage a framework allocates from a `Spec`, and
//! the views of it that the decoder's calls borrow.
//!
//! - A spec lists pools, each the tokens a block holds and the bytes a block of one layer spans
//!   (its page), and groups, each layers of one kind whose blocks come from one pool.
//! - A `Cache` holds `blocks` pages of every layer of every group. Paged layers in a group occupy consecutive memory.
//! - A cache serves the decoders whose spec it was allocated for. A decoder's first call builds
//!   its views of the layers; every later call borrows them, one call at a time.

use super::Model;
use furiosa_opt_models::ops::attention::full::paged::Tiling;
use furiosa_opt_models::tensor::memory::{Dtype, Hbm, Tensor};
use furiosa_opt_std::prelude::{Device, HbmBuffer};
use std::any::Any;
use std::io;
use std::mem;
use std::ops::{Deref, DerefMut, Range};
use std::sync::{Mutex, PoisonError};

/// Element encoding stored inside a cache page.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Encoding {
    /// Raw elements of [`Format::dtype`] without an auxiliary scale factor.
    #[default]
    Native,
    /// Scaled elements interpreted with unit scale.
    UnitScale,
}

/// Page layout and element encoding carried across offload and RDMA boundaries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Format {
    pub dtype: Dtype,
    pub encoding: Encoding,
    /// Per-page shape excluding the block axis.
    pub shape: Vec<usize>,
    /// Byte strides per axis.
    pub strides: Vec<usize>,
}

/// Attention history window enforced on a cache group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Window {
    /// Attends to the entire cached history.
    #[default]
    Full,
    /// Sliding window covering the most recent positions.
    Sliding(usize),
    /// Fixed-size chunked attention window.
    Chunked(usize),
    /// Grouped window of `count` groups, each spanning `size` positions.
    Groups { size: usize, count: usize },
}

/// Chip distribution policy for cache blocks across a multi-chip device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Distribution {
    #[default]
    Shared,
    Partitioned,
}

/// Cache capacity options; converts from `usize` for a blocks-only capacity.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Capacity {
    pub blocks: usize,
    pub snapshots: usize,
    pub sequences: Option<usize>,
}

impl From<usize> for Capacity {
    fn from(blocks: usize) -> Self {
        Self {
            blocks,
            ..Self::default()
        }
    }
}

/// Per-sequence cache addressing for one cache group.
#[derive(Clone, Debug)]
pub enum Slot {
    Paged(Vec<u32>),
    Mirrored {
        owner: Vec<u32>,
        replicas: Vec<(usize, Vec<u32>)>,
    },
    Recurrent {
        id: u32,
        restore: Option<u32>,
        save: Option<u32>,
    },
    Cross {
        blocks: Vec<u32>,
        write: Option<Tensor<Hbm>>,
    },
}

/// Resolved HBM block slices across a cache group's layers for external transfer.
#[derive(Debug)]
pub struct Slice {
    pub chip: Option<usize>,
    pub parts: Vec<(usize, HbmBuffer)>,
    pub format: Format,
    pub version: Option<u8>,
}

impl Clone for Slice {
    fn clone(&self) -> Self {
        Self {
            chip: self.chip,
            parts: self
                .parts
                .iter()
                .map(|(offset, buffer)| {
                    let aliased = buffer
                        .alias(..)
                        .unwrap_or_else(|_| unreachable!("a buffer aliases itself"));
                    (*offset, aliased)
                })
                .collect(),
            format: self.format.clone(),
            version: self.version,
        }
    }
}

/// The cache a decoder's calls read: block formats, and the groups of layers that use them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    /// Block formats, which groups name by index.
    pub pools: Vec<Pool>,
    /// The cached layers, a kind and a pool each; a request names its blocks of every group.
    pub groups: Vec<Group>,
    /// Chip distribution policy for cache blocks across a multi-chip device.
    pub distribution: Distribution,
}

/// A block format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pool {
    /// Tokens one block holds.
    pub block: usize,
    /// Bytes one block of one layer spans: a page.
    pub bytes: usize,
}

/// Layers whose cache has one kind and takes its blocks from one pool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    /// Index of the pool in `Spec::pools`.
    pub pool: usize,
    /// The model layers the group caches.
    pub layers: Range<usize>,
    pub kind: Kind,
    /// Attention history window enforced on the group.
    pub window: Window,
}

/// What the blocks of a group hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Keys and values of positions, a block of positions each, in the request's block order.
    Paged,
    /// A recurrent state a block: the current one, then one for each draft position.
    Recurrent,
    /// Keys and values of `length` encoder positions, which a call writes once and later calls
    /// read.
    Cross { length: usize },
}

impl Spec {
    /// The cache the calls of `D` read, however their rows' attention is tiled.
    pub fn of<D: Model>() -> Self {
        D::limits(Tiling::default()).cache
    }

    /// Maximum blocks whose per-layer byte offsets fit within I32 across all groups, or zero when
    /// `chips` is zero or any group references an invalid or empty pool.
    pub fn capacity(&self, chips: usize) -> usize {
        if chips == 0 || self.groups.is_empty() {
            return 0;
        }
        let mut limit = usize::MAX;
        for group in &self.groups {
            let Some(pool) = self.pools.get(group.pool) else {
                return 0;
            };
            if pool.block == 0 || pool.bytes == 0 {
                return 0;
            }
            limit = limit.min((1usize << 31) / pool.bytes);
        }
        limit
    }

    /// Maximum blocks fitting within `bytes` per chip across all layers of all groups, capped at
    /// [`Self::capacity`].
    pub fn blocks(&self, bytes: usize, chips: usize) -> usize {
        let cap = self.capacity(chips);
        if cap == 0 || bytes == 0 {
            return 0;
        }
        let mut per_block = 0usize;
        for group in &self.groups {
            let pool = &self.pools[group.pool];
            let Some(group_bytes) = group.layers.len().checked_mul(pool.bytes) else {
                return 0;
            };
            let Some(total) = per_block.checked_add(group_bytes) else {
                return 0;
            };
            per_block = total;
        }
        if per_block == 0 {
            return 0;
        }
        (bytes / per_block).min(cap)
    }

    /// Bytes one layer of each group occupies for `blocks` blocks. Refuses no blocks, a
    /// group of no pool, a pool of empty blocks, and a page whose byte offset passes I32.
    fn sizes(&self, blocks: usize) -> io::Result<Vec<usize>> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        if blocks == 0 {
            return Err(invalid("cache blocks must be positive"));
        }
        (self.groups.iter())
            .map(|group| {
                let pool = (self.pools.get(group.pool))
                    .ok_or_else(|| invalid("cache group names no pool"))?;
                if pool.block == 0 || pool.bytes == 0 {
                    return Err(invalid("cache pool has empty blocks"));
                }
                // A device table holds a page's byte offset within its layer as an I32.
                let size = (blocks.checked_mul(pool.bytes))
                    .filter(|&size| size <= 1 << 31)
                    .ok_or_else(|| invalid("cache blocks pass I32 byte offsets"))?;
                Ok(size)
            })
            .collect()
    }
}

/// The storage of a spec, with the views one decoder keeps of it.
pub struct Cache {
    /// Each layer's pages back to back, group by group in spec order.
    layers: Vec<HbmBuffer>,
    /// Blocks per layer.
    blocks: usize,
    /// The spec the layers were allocated for.
    spec: Spec,
    views: Mutex<Views>,
}

/// The views a decoder keeps of a cache's layers.
enum Views {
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
    pub fn new(device: &Device, spec: &Spec, blocks: usize) -> io::Result<Self> {
        let mut layers = Vec::new();
        for (group, size) in spec.groups.iter().zip(spec.sizes(blocks)?) {
            let count = group.layers.len();
            if group.kind == Kind::Paged && count > 1 {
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

    /// Allocate cache storage according to `capacity`, refusing unsupported snapshot or sequence
    /// pool options.
    pub fn allocate(
        device: &Device,
        spec: &Spec,
        capacity: impl Into<Capacity>,
    ) -> io::Result<Self> {
        let capacity = capacity.into();
        if capacity.snapshots != 0 {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "cache snapshots are not supported",
            ));
        }
        if capacity.sequences.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "cache sequence pools are not supported",
            ));
        }
        Self::new(device, spec, capacity.blocks)
    }

    /// Each layer's storage, group by group in spec order.
    pub fn layers(&self) -> &[HbmBuffer] {
        &self.layers
    }

    /// Blocks per layer.
    pub fn blocks(&self) -> usize {
        self.blocks
    }

    /// Total HBM bytes held across all layers of the cache.
    pub fn bytes(&self) -> usize {
        self.layers.iter().map(HbmBuffer::size).sum()
    }

    /// The spec the cache was allocated for.
    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    /// Storage for model layer `id` within cache `group`, or `None` if out of range.
    pub fn layer(&self, group: usize, id: usize) -> Option<&HbmBuffer> {
        let entry = self.spec.groups.get(group)?;
        if !entry.layers.contains(&id) {
            return None;
        }
        let base: usize = self.spec.groups[..group]
            .iter()
            .map(|prior| prior.layers.len())
            .sum();
        self.layers.get(base + (id - entry.layers.start))
    }

    /// Resolve HBM slices for `(group, block)` across the group's layers for external transfer.
    pub fn slice(&self, group: usize, block: u32) -> io::Result<Slice> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        let entry = self
            .spec
            .groups
            .get(group)
            .ok_or_else(|| invalid("cache group is out of range"))?;
        let pool = self
            .spec
            .pools
            .get(entry.pool)
            .ok_or_else(|| invalid("cache group names no pool"))?;
        let index = usize::try_from(block).map_err(|_| invalid("cache block is out of range"))?;
        if index >= self.blocks {
            return Err(invalid("cache block is out of range"));
        }
        let start = index
            .checked_mul(pool.bytes)
            .ok_or_else(|| invalid("cache block offset overflow"))?;
        let end = start
            .checked_add(pool.bytes)
            .ok_or_else(|| invalid("cache block offset overflow"))?;
        let base: usize = self.spec.groups[..group]
            .iter()
            .map(|prior| prior.layers.len())
            .sum();
        let group_layers = self
            .layers
            .get(base..base + entry.layers.len())
            .ok_or_else(|| invalid("cache layers are incomplete"))?;
        let mut parts = Vec::with_capacity(group_layers.len());
        for (idx, layer) in group_layers.iter().enumerate() {
            let offset = idx
                .checked_mul(pool.bytes)
                .ok_or_else(|| invalid("cache block offset overflow"))?;
            let buffer = layer.alias(start..end).map_err(io::Error::other)?;
            parts.push((offset, buffer));
        }
        Ok(Slice {
            chip: None,
            parts,
            format: Format {
                dtype: Dtype::U8,
                encoding: Encoding::Native,
                shape: vec![pool.bytes],
                strides: vec![1],
            },
            version: None,
        })
    }

    /// The views `build` makes of the layers, lent to one call at a time: the first call that asks
    /// for views of type `V` builds them, and they stay until a call asks for another type.
    pub(super) fn lend<V: Send + 'static>(
        &self,
        build: impl FnOnce(&[HbmBuffer]) -> io::Result<V>,
    ) -> io::Result<Lent<'_, V>> {
        let mut slot = self.views.lock().unwrap_or_else(PoisonError::into_inner);
        let views = match mem::replace(&mut *slot, Views::Lent) {
            Views::Lent => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "cache is already borrowed",
                ));
            }
            Views::Free(views) => views.downcast::<V>().ok(),
            Views::Empty => None,
        };
        drop(slot);
        let mut lent = Lent { cache: self, views };
        if lent.views.is_none() {
            lent.views = Some(Box::new(build(&self.layers)?));
        }
        Ok(lent)
    }
}

/// A cache's views lent to one call; they return to the cache when the loan drops.
pub(super) struct Lent<'c, V: Send + 'static> {
    cache: &'c Cache,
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
        *self
            .cache
            .views
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = views;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One pool of `bytes`-byte pages, one paged group over `layers`.
    fn paged(bytes: usize, layers: Range<usize>) -> Spec {
        Spec {
            pools: vec![Pool { block: 16, bytes }],
            groups: vec![Group {
                pool: 0,
                layers,
                kind: Kind::Paged,
                window: Window::Full,
            }],
            distribution: Distribution::Shared,
        }
    }

    /// A cache of no storage, for loans whose views read none.
    fn detached() -> Cache {
        Cache {
            layers: Vec::new(),
            blocks: 1,
            spec: paged(64, 0..0),
            views: Mutex::new(Views::Empty),
        }
    }

    /// Every layer of every group holds a page of its pool for each block, group by group.
    #[test]
    fn sizes_each_layer_a_page_a_block() -> io::Result<()> {
        let mut spec = paged(64, 0..2);
        spec.pools.push(Pool {
            block: 16,
            bytes: 32,
        });
        spec.groups.push(Group {
            pool: 1,
            layers: 2..3,
            kind: Kind::Recurrent,
            window: Window::Full,
        });
        let device = furiosa_opt_models::tests::open(furiosa_opt_std::prelude::Topology {
            chips: 1,
            pes: 8,
        });
        let cache = Cache::new(&device, &spec, 3)?;
        let layers = cache.layers();
        assert_eq!(
            layers.iter().map(HbmBuffer::size).collect::<Vec<_>>(),
            [192, 192, 96]
        );
        assert_eq!(layers[0].addr() + layers[0].size(), layers[1].addr());
        Ok(())
    }

    /// Each rule refuses a cache that breaks only it, as invalid input with its own message.
    #[test]
    fn refuses_unallocatable_caches() {
        let mut orphan = paged(64, 0..1);
        orphan.groups[0].pool = 1;
        let mut tokenless = paged(64, 0..1);
        tokenless.pools[0].block = 0;
        let cases = [
            (paged(64, 0..1), 0, "cache blocks must be positive"),
            (orphan, 1, "cache group names no pool"),
            (paged(0, 0..1), 1, "cache pool has empty blocks"),
            (tokenless, 1, "cache pool has empty blocks"),
            (
                paged(64, 0..1),
                (1 << 25) + 1,
                "cache blocks pass I32 byte offsets",
            ),
            (
                paged(64, 0..1),
                usize::MAX,
                "cache blocks pass I32 byte offsets",
            ),
        ];
        for (spec, blocks, message) in cases {
            let error = spec.sizes(blocks).expect_err(message);
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput, "{message}");
            assert_eq!(error.to_string(), message);
        }
        assert!(paged(64, 0..1).sizes(1 << 25).is_ok());
    }

    /// The first loan of a type builds its views and later loans borrow them, one at a time; a
    /// loan of another type builds its own in their place.
    #[test]
    fn lends_its_views_to_one_call_at_a_time() -> io::Result<()> {
        let cache = detached();
        let mut lent = cache.lend(|_| Ok(7u8))?;
        *lent += 1;
        let error = cache
            .lend(|_| Ok(0u8))
            .err()
            .expect("a lent cache is refused");
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(error.to_string(), "cache is already borrowed");
        drop(lent);
        let built = |_: &[HbmBuffer]| -> io::Result<u8> { unreachable!("the views exist") };
        assert_eq!(*cache.lend(built)?, 8);
        assert_eq!(*cache.lend(|_| Ok(3u16))?, 3);
        assert_eq!(*cache.lend(|_| Ok(1u8))?, 1);
        Ok(())
    }

    /// Cache metadata ADTs carry explicit defaults and distinguish full, sliding, chunked, and
    /// grouped windows without sentinel values.
    #[test]
    fn describes_windows_and_formats() {
        assert_eq!(Encoding::default(), Encoding::Native);
        assert_eq!(Distribution::default(), Distribution::Shared);
        assert_ne!(Distribution::Shared, Distribution::Partitioned);
        assert_eq!(Window::default(), Window::Full);

        let sliding = Window::Sliding(4096);
        let chunked = Window::Chunked(512);
        let grouped = Window::Groups { size: 64, count: 8 };
        assert_ne!(sliding, chunked);
        assert_ne!(sliding, grouped);
        assert_ne!(chunked, grouped);

        let format = Format {
            dtype: Dtype::F8_E4M3,
            encoding: Encoding::UnitScale,
            shape: vec![2, 16, 128],
            strides: vec![2048, 128, 1],
        };
        assert_eq!(format.dtype, Dtype::F8_E4M3);
        assert_eq!(format.encoding, Encoding::UnitScale);

        let spec: Spec = paged(64, 0..1);
        assert_eq!(spec.pools.len(), 1);
        assert_eq!(spec.distribution, Distribution::Shared);
        assert_eq!(spec.groups[0].window, Window::Full);
    }

    /// `Capacity::from(blocks)` fills defaults for a blocks-only capacity, and `Slot`
    /// variants clone without copying device storage.
    #[test]
    fn builds_capacity_and_slots() -> io::Result<()> {
        let simple = Capacity::from(32usize);
        assert_eq!(
            simple,
            Capacity {
                blocks: 32,
                snapshots: 0,
                sequences: None,
            }
        );

        let device = furiosa_opt_models::tests::open(furiosa_opt_std::prelude::Topology {
            chips: 1,
            pes: 8,
        });
        let rows = Tensor::<Hbm>::new(
            HbmBuffer::alloc(&device, 64).map_err(io::Error::other)?,
            vec![2, 16],
            Dtype::BF16,
        );
        let rows_addr = rows.buffer().addr();

        assert!(matches!(
            Slot::Paged(vec![0, 1]).clone(),
            Slot::Paged(ref blocks) if blocks.as_slice() == [0, 1]
        ));
        assert!(matches!(
            Slot::Mirrored {
                owner: vec![2],
                replicas: vec![(1, vec![3])],
            }
            .clone(),
            Slot::Mirrored { ref owner, ref replicas }
                if owner.as_slice() == [2] && replicas.as_slice() == [(1, vec![3])]
        ));
        assert!(matches!(
            Slot::Recurrent {
                id: 4,
                restore: Some(1),
                save: Some(2),
            }
            .clone(),
            Slot::Recurrent {
                id: 4,
                restore: Some(1),
                save: Some(2),
            }
        ));
        assert!(matches!(
            Slot::Cross {
                blocks: vec![5],
                write: Some(rows),
            }
            .clone(),
            Slot::Cross {
                ref blocks,
                write: Some(ref tensor),
            } if blocks.as_slice() == [5] && tensor.buffer().addr() == rows_addr
        ));
        Ok(())
    }

    /// `layer` resolves each `(group, id)` to its exact backing buffer.
    #[test]
    fn resolves_group_layers() -> io::Result<()> {
        let mut spec = paged(64, 0..2);
        spec.pools.push(Pool {
            block: 16,
            bytes: 32,
        });
        spec.groups.push(Group {
            pool: 1,
            layers: 2..3,
            kind: Kind::Recurrent,
            window: Window::Full,
        });
        let device = furiosa_opt_models::tests::open(furiosa_opt_std::prelude::Topology {
            chips: 1,
            pes: 8,
        });
        let cache = Cache::new(&device, &spec, 3)?;
        assert_eq!(cache.bytes(), 192 + 192 + 96);
        assert_eq!(cache.layer(0, 0).unwrap().addr(), cache.layers()[0].addr());
        assert_eq!(cache.layer(0, 1).unwrap().addr(), cache.layers()[1].addr());
        assert_eq!(cache.layer(1, 2).unwrap().addr(), cache.layers()[2].addr());
        assert!(cache.layer(0, 2).is_none());
        assert!(cache.layer(1, 0).is_none());
        assert!(cache.layer(2, 0).is_none());
        Ok(())
    }

    /// `slice` aliases each group layer's block buffer without a lease fence and refuses
    /// out-of-range groups and blocks.
    #[test]
    fn slices_blocks_across_layers() -> io::Result<()> {
        let spec = paged(64, 0..2);
        let device = furiosa_opt_models::tests::open(furiosa_opt_std::prelude::Topology {
            chips: 1,
            pes: 8,
        });
        let cache = Cache::new(&device, &spec, 3)?;

        let slice = cache.slice(0, 1)?;
        assert_eq!(slice.chip, None);
        assert_eq!(slice.version, None);
        assert_eq!(
            slice.format,
            Format {
                dtype: Dtype::U8,
                encoding: Encoding::Native,
                shape: vec![64],
                strides: vec![1],
            }
        );
        assert_eq!(slice.parts.len(), 2);
        assert_eq!(slice.parts[0].0, 0);
        assert_eq!(slice.parts[0].1.size(), 64);
        assert_eq!(slice.parts[0].1.addr(), cache.layers()[0].addr() + 64);
        assert_eq!(slice.parts[1].0, 64);
        assert_eq!(slice.parts[1].1.size(), 64);
        assert_eq!(slice.parts[1].1.addr(), cache.layers()[1].addr() + 64);

        let cloned = slice.clone();
        assert_eq!(cloned.parts[0].1.addr(), slice.parts[0].1.addr());
        assert_eq!(cloned.parts[1].1.addr(), slice.parts[1].1.addr());

        for (group, block, message) in [
            (1, 0, "cache group is out of range"),
            (0, 3, "cache block is out of range"),
        ] {
            let error = cache.slice(group, block).expect_err(message);
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(error.to_string(), message);
        }
        Ok(())
    }

    /// `capacity` and `blocks` honor the I32 offset cap, sum bytes across all groups and layers,
    /// and return zero for empty budgets, zero chips, or invalid pools.
    #[test]
    fn bounds_capacity_and_block_counts() {
        let mut multi = paged(64, 0..2);
        multi.pools.push(Pool {
            block: 16,
            bytes: 32,
        });
        multi.groups.push(Group {
            pool: 1,
            layers: 2..5,
            kind: Kind::Recurrent,
            window: Window::Full,
        });
        assert_eq!(multi.capacity(0), 0);
        assert_eq!(multi.capacity(1), 1 << 25);
        assert_eq!(multi.blocks(0, 1), 0);
        assert_eq!(multi.blocks(223, 1), 0);
        assert_eq!(multi.blocks(224, 1), 1);
        assert_eq!(multi.blocks(500, 1), 2);
        assert_eq!(multi.blocks(usize::MAX, 1), 1 << 25);
        assert_eq!(multi.blocks(500, 0), 0);

        let mut orphan = paged(64, 0..1);
        orphan.groups[0].pool = 2;
        assert_eq!(orphan.capacity(1), 0);
        assert_eq!(orphan.blocks(4096, 1), 0);

        let empty_layers = paged(64, 0..0);
        assert_eq!(empty_layers.capacity(1), 1 << 25);
        assert_eq!(empty_layers.blocks(4096, 1), 0);

        let no_groups = Spec {
            pools: vec![Pool {
                block: 16,
                bytes: 64,
            }],
            groups: Vec::new(),
            distribution: Distribution::Shared,
        };
        assert_eq!(no_groups.capacity(1), 0);
        assert_eq!(no_groups.blocks(4096, 1), 0);
    }

    /// `Cache::allocate` accepts blocks-only capacities and refuses snapshot or sequence options
    /// across all cache specs.
    #[test]
    fn allocates_cache_and_refuses_unsupported_options() -> io::Result<()> {
        let spec = paged(64, 0..2);
        let recurrent = Spec {
            pools: vec![Pool {
                block: 1,
                bytes: 64,
            }],
            groups: vec![Group {
                pool: 0,
                layers: 0..2,
                kind: Kind::Recurrent,
                window: Window::Full,
            }],
            distribution: Distribution::Shared,
        };
        let device = furiosa_opt_models::tests::open(furiosa_opt_std::prelude::Topology {
            chips: 1,
            pes: 8,
        });
        let cache = Cache::allocate(&device, &spec, 3usize)?;
        assert_eq!(cache.blocks(), 3);
        assert_eq!(cache.bytes(), 3 * 2 * 64);

        for candidate in [&spec, &recurrent] {
            let with_snapshots = Capacity {
                blocks: 3,
                snapshots: 1,
                sequences: None,
            };
            assert_eq!(
                Cache::allocate(&device, candidate, with_snapshots)
                    .err()
                    .unwrap()
                    .kind(),
                io::ErrorKind::Unsupported
            );

            let with_sequences = Capacity {
                blocks: 3,
                snapshots: 0,
                sequences: Some(2),
            };
            assert_eq!(
                Cache::allocate(&device, candidate, with_sequences)
                    .err()
                    .unwrap()
                    .kind(),
                io::ErrorKind::Unsupported
            );
        }

        assert_eq!(
            Cache::allocate(&device, &spec, 0usize)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        Ok(())
    }
}
