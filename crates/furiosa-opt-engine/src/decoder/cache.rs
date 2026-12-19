//! The cache a decoder's calls attend to: storage a framework allocates from a `CacheSpec`, and
//! the views of it that the decoder's calls borrow.
//!
//! - A spec lists pools, each the tokens a block holds and the bytes a block of one layer spans
//!   (its page), and groups, each layers of one kind whose blocks come from one pool.
//! - A `Cache` holds `blocks` pages of every layer of every group. Paged layers in a group occupy consecutive memory.
//! - A cache serves the decoders whose spec it was allocated for. A decoder's first call builds
//!   its views of the layers; every later call borrows them, one call at a time.

use super::Model;
use furiosa_opt_models::ops::attention::full::paged::Tiling;
use furiosa_opt_models::tensor::memory::Dtype;
use furiosa_opt_std::prelude::{Device, HbmBuffer};
use std::any::Any;
use std::io;
use std::mem;
use std::ops::{Deref, DerefMut, Range};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// Element encoding stored inside a cache page.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Encoding {
    /// Raw elements of `PageFormat::dtype` without an auxiliary scale factor.
    #[default]
    Native,
    /// E4M3 values interpreted with unit scale.
    Fp8E4M3UnitScale,
}

/// Physical page layout and element encoding carried across offload and RDMA boundaries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageFormat {
    pub dtype: Dtype,
    pub encoding: Encoding,
    /// Per-page shape excluding the block axis.
    pub shape: Vec<usize>,
    /// Byte strides per axis.
    pub strides: Vec<usize>,
}

/// Attention history window enforced on a cache group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Window {
    /// Sliding window covering the most recent positions.
    Sliding(usize),
    /// Grouped window of `count` groups, each spanning `size` positions.
    Groups { size: usize, count: usize },
}

/// Chip replication policy for cache blocks across a multi-chip device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Copies {
    /// Every chip stores a copy of each block.
    #[default]
    Every,
    /// Each block is owned by one chip (`block / extent.run`).
    One,
}

/// Block-table addressing strategy across cache groups.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlockTables {
    /// One block table shared across groups.
    #[default]
    One,
    /// Independent block table per group.
    Each,
    /// Compressed groups packed into shared lane units.
    Packed,
}

/// Per-lane page extent for a lane-packed cache layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    /// Maximum blocks owned per chip (`block / run` identifies the owner chip).
    pub run: usize,
    /// Total pages per lane, including spares and leading null pages.
    pub pages: usize,
    /// Leading null pages before block 0.
    pub first: usize,
}

/// Byte span mapping a logical `(group, layer)` page slice into a physical lane page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub group: usize,
    pub layer: usize,
    /// Byte offset inside the logical group-layer page.
    pub start: usize,
    pub lane: usize,
    /// Byte offset inside the lane page.
    pub offset: usize,
    pub bytes: usize,
}

/// Sub-page packing geometry for compressed cache groups sharing lane pages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Units {
    /// Lane pages per packed unit.
    pub pages: usize,
    /// Compressed group indices packed into units.
    pub groups: Vec<usize>,
    /// Piece assignments for each slot within a packed unit.
    pub slots: Vec<Vec<Piece>>,
}

/// Physical storage layout for cache pages.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum CacheLayout {
    /// Contiguous per-layer storage, group by group.
    #[default]
    PerLayer,
    /// Shared lane storage packing multiple logical pieces per physical lane page.
    Lanes {
        pages: Vec<usize>,
        lanes: Vec<Piece>,
        extent: Extent,
        units: Option<Units>,
    },
}

/// Sub-page packing mode for compressed cache allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackingMode {
    Static { packed: usize },
    Dynamic { packed: usize },
}

/// Pure-data cache allocation options; converts from `usize` for a blocks-only allocation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheAllocation {
    pub blocks: usize,
    pub snapshots: usize,
    pub sequences: Option<usize>,
    pub tables: BlockTables,
    pub packing: Option<PackingMode>,
}

impl From<usize> for CacheAllocation {
    fn from(blocks: usize) -> Self {
        Self {
            blocks,
            ..Self::default()
        }
    }
}

/// Active lease over resolved physical HBM slices for one `(group, block)`; dropping it releases
/// the page reservation after external DMA or RDMA completes.
#[derive(Debug)]
pub struct BlockLease {
    chip: Option<usize>,
    parts: Vec<(usize, HbmBuffer)>,
    format: PageFormat,
    accumulator_version: Option<u8>,
    leases: Arc<AtomicUsize>,
}

impl BlockLease {
    /// Owner chip under [`Copies::One`], or `None` under [`Copies::Every`].
    pub fn chip(&self) -> Option<usize> {
        self.chip
    }

    /// `(host_byte_offset, hbm_slice)` pairs covering the leased block across the group's layers.
    pub fn parts(&self) -> &[(usize, HbmBuffer)] {
        &self.parts
    }

    /// Physical page format and encoding of the leased slices.
    pub fn format(&self) -> &PageFormat {
        &self.format
    }

    /// Active double-buffer bank for open accumulators, when applicable.
    pub fn accumulator_version(&self) -> Option<u8> {
        self.accumulator_version
    }
}

impl Drop for BlockLease {
    fn drop(&mut self) {
        self.leases.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The cache a decoder's calls read: block formats, and the groups of layers that use them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheSpec {
    /// Block formats, which groups name by index.
    pub pools: Vec<Pool>,
    /// The cached layers, a kind and a pool each; a request names its blocks of every group.
    pub groups: Vec<Group>,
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
    /// Index of the pool in `CacheSpec::pools`.
    pub pool: usize,
    /// The model layers the group caches.
    pub layers: Range<usize>,
    pub kind: Kind,
    /// Positions a row attends back to in a sliding window; `None` attends the whole history.
    pub window: Option<usize>,
}

/// What the blocks of a group hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Keys and values of positions, a block of positions each, in the request's block order.
    Paged,
    /// A recurrent state a block: the current one, then one for each draft position.
    State,
    /// Keys and values of `length` encoder positions, which a call writes once and later calls
    /// read.
    Cross { length: usize },
}

impl CacheSpec {
    /// The cache the calls of `D` read, however their rows' attention is tiled.
    pub fn of<D: Model>() -> Self {
        D::limits(Tiling::default()).cache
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
    spec: CacheSpec,
    views: Mutex<Views>,
    leases: Arc<AtomicUsize>,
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
    pub fn new(device: &Device, spec: &CacheSpec, blocks: usize) -> io::Result<Self> {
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
            leases: Arc::default(),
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

    /// Total HBM bytes held across all layers of the cache.
    pub fn bytes(&self) -> usize {
        self.layers.iter().map(HbmBuffer::size).sum()
    }

    /// The spec the cache was allocated for.
    pub fn spec(&self) -> &CacheSpec {
        &self.spec
    }

    /// Storage for model layer `layer_id` within cache `group`, or `None` if out of range.
    pub fn group_layer(&self, group: usize, layer_id: usize) -> Option<&HbmBuffer> {
        let entry = self.spec.groups.get(group)?;
        if !entry.layers.contains(&layer_id) {
            return None;
        }
        let base: usize = self.spec.groups[..group]
            .iter()
            .map(|prior| prior.layers.len())
            .sum();
        self.layers.get(base + (layer_id - entry.layers.start))
    }

    /// Lease physical HBM slices for `(group, block)` across the group's layers for external DMA.
    pub fn lease_block(&self, group: usize, block: u32) -> io::Result<BlockLease> {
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
        let slot = self.views.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(*slot, Views::Lent) {
            return Err(invalid("cache is already borrowed"));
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
            let slice = layer.alias(start..end).map_err(io::Error::other)?;
            parts.push((offset, slice));
        }
        self.leases.fetch_add(1, Ordering::AcqRel);
        drop(slot);
        Ok(BlockLease {
            chip: None,
            parts,
            format: PageFormat {
                dtype: Dtype::U8,
                encoding: Encoding::Native,
                shape: vec![pool.bytes],
                strides: vec![1],
            },
            accumulator_version: None,
            leases: Arc::clone(&self.leases),
        })
    }

    /// The views `build` makes of the layers, lent to one call at a time: the first call that asks
    /// for views of type `V` builds them, and they stay until a call asks for another type.
    pub(super) fn lend<V: Send + 'static>(
        &self,
        build: impl FnOnce(&[HbmBuffer]) -> io::Result<V>,
    ) -> io::Result<Lent<'_, V>> {
        let mut slot = self.views.lock().unwrap_or_else(PoisonError::into_inner);
        if self.leases.load(Ordering::Acquire) > 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cache has active block leases",
            ));
        }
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
    fn paged(bytes: usize, layers: Range<usize>) -> CacheSpec {
        CacheSpec {
            pools: vec![Pool { block: 16, bytes }],
            groups: vec![Group {
                pool: 0,
                layers,
                kind: Kind::Paged,
                window: None,
            }],
        }
    }

    /// A cache of no storage, for loans whose views read none.
    fn detached() -> Cache {
        Cache {
            layers: Vec::new(),
            blocks: 1,
            spec: paged(64, 0..0),
            views: Mutex::new(Views::Empty),
            leases: Arc::default(),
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
            kind: Kind::State,
            window: None,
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

    /// Cache metadata ADTs carry explicit defaults and distinguish sliding, grouped, and lane
    /// layouts without sentinel values.
    #[test]
    fn describes_windows_and_layouts() {
        assert_eq!(Encoding::default(), Encoding::Native);
        assert_eq!(Copies::default(), Copies::Every);
        assert_eq!(BlockTables::default(), BlockTables::One);
        assert_eq!(CacheLayout::default(), CacheLayout::PerLayer);

        let sliding = Window::Sliding(4096);
        let grouped = Window::Groups { size: 64, count: 8 };
        assert_ne!(sliding, grouped);

        let format = PageFormat {
            dtype: Dtype::F8_E4M3,
            encoding: Encoding::Fp8E4M3UnitScale,
            shape: vec![2, 16, 128],
            strides: vec![2048, 128, 1],
        };
        assert_eq!(format.dtype, Dtype::F8_E4M3);

        let piece = Piece {
            group: 0,
            layer: 3,
            start: 0,
            lane: 1,
            offset: 64,
            bytes: 128,
        };
        let layout = CacheLayout::Lanes {
            pages: vec![256, 512],
            lanes: vec![piece],
            extent: Extent {
                run: 16,
                pages: 20,
                first: 2,
            },
            units: Some(Units {
                pages: 2,
                groups: vec![1, 2],
                slots: vec![vec![piece]],
            }),
        };
        assert_ne!(layout, CacheLayout::PerLayer);
    }

    /// `CacheAllocation::from(blocks)` fills defaults for a blocks-only allocation.
    #[test]
    fn builds_allocation_from_blocks() {
        let simple = CacheAllocation::from(32usize);
        assert_eq!(
            simple,
            CacheAllocation {
                blocks: 32,
                snapshots: 0,
                sequences: None,
                tables: BlockTables::One,
                packing: None,
            }
        );

        let packed = CacheAllocation {
            blocks: 64,
            snapshots: 8,
            sequences: Some(16),
            tables: BlockTables::Packed,
            packing: Some(PackingMode::Dynamic { packed: 4 }),
        };
        assert_ne!(packed.packing, Some(PackingMode::Static { packed: 4 }));
    }

    /// `group_layer` resolves each `(group, model_layer_id)` to its exact backing buffer.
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
            kind: Kind::State,
            window: None,
        });
        let device = furiosa_opt_models::tests::open(furiosa_opt_std::prelude::Topology {
            chips: 1,
            pes: 8,
        });
        let cache = Cache::new(&device, &spec, 3)?;
        assert_eq!(cache.bytes(), 192 + 192 + 96);
        assert_eq!(
            cache.group_layer(0, 0).unwrap().addr(),
            cache.layers()[0].addr()
        );
        assert_eq!(
            cache.group_layer(0, 1).unwrap().addr(),
            cache.layers()[1].addr()
        );
        assert_eq!(
            cache.group_layer(1, 2).unwrap().addr(),
            cache.layers()[2].addr()
        );
        assert!(cache.group_layer(0, 2).is_none());
        assert!(cache.group_layer(1, 0).is_none());
        assert!(cache.group_layer(2, 0).is_none());
        Ok(())
    }

    /// `lease_block` aliases each group layer's block slice and fences against `lend` until
    /// dropped, refusing out-of-range groups and blocks.
    #[test]
    fn leases_blocks_and_fences() -> io::Result<()> {
        let spec = paged(64, 0..2);
        let device = furiosa_opt_models::tests::open(furiosa_opt_std::prelude::Topology {
            chips: 1,
            pes: 8,
        });
        let cache = Cache::new(&device, &spec, 3)?;

        let lease = cache.lease_block(0, 1)?;
        assert_eq!(lease.chip(), None);
        assert_eq!(lease.accumulator_version(), None);
        assert_eq!(
            lease.format(),
            &PageFormat {
                dtype: Dtype::U8,
                encoding: Encoding::Native,
                shape: vec![64],
                strides: vec![1],
            }
        );
        assert_eq!(lease.parts().len(), 2);
        assert_eq!(lease.parts()[0].0, 0);
        assert_eq!(lease.parts()[0].1.size(), 64);
        assert_eq!(lease.parts()[0].1.addr(), cache.layers()[0].addr() + 64);
        assert_eq!(lease.parts()[1].0, 64);
        assert_eq!(lease.parts()[1].1.size(), 64);
        assert_eq!(lease.parts()[1].1.addr(), cache.layers()[1].addr() + 64);

        let second = cache.lease_block(0, 2)?;
        let busy = cache
            .lend(|_| Ok(0u8))
            .err()
            .expect("active leases must fence lend");
        assert_eq!(busy.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(busy.to_string(), "cache has active block leases");

        drop(lease);
        assert!(cache.lend(|_| Ok(0u8)).is_err());
        drop(second);

        let lent = cache.lend(|_| Ok(1u8))?;
        let borrowed = cache
            .lease_block(0, 0)
            .expect_err("a lent cache must refuse block leases");
        assert_eq!(borrowed.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(borrowed.to_string(), "cache is already borrowed");
        drop(lent);

        for (group, block, message) in [
            (1, 0, "cache group is out of range"),
            (0, 3, "cache block is out of range"),
        ] {
            let error = cache.lease_block(group, block).expect_err(message);
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(error.to_string(), message);
        }
        Ok(())
    }
}
