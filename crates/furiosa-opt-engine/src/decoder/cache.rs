//! The cache a decoder's calls attend to: storage a framework allocates from a `CacheSpec`, and
//! the views of it that the decoder's calls borrow.
//!
//! - A spec lists pools, each the tokens a block holds and the bytes a block of one layer spans
//!   (its page), and groups, each layers of one kind whose blocks come from one pool.
//! - A `Cache` holds `blocks` pages of every layer of every group. Multi-layer `Paged` groups
//!   share one backing allocation; otherwise each layer gets its own.
//! - A cache serves the decoders whose spec it was allocated for. A decoder's first call builds
//!   its views of the layers; every later call borrows them, one call at a time.

use super::Decoder;
use furiosa_opt_models::ops::attention::full::paged::Tiling;
use furiosa_opt_models::tensor::memory::Dtype;
use furiosa_opt_std::prelude::{Device, HbmBuffer, Scalar, bf16, f8e4m3};
use std::any::Any;
use std::io;
use std::mem;
use std::num::NonZeroUsize;
use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, PoisonError};

fn invalid_cache(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// The cache a decoder's calls read: block formats, and the groups of layers that use them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheSpec {
    /// Number of decoder layers covered by the groups.
    pub layer_count: usize,
    /// Block formats, which groups name by index.
    pub pools: Vec<Pool>,
    /// Engine storage groups. Groups with the same `logical_group` use one logical block table.
    pub groups: Vec<Group>,
}

/// A block format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pool {
    /// Tokens one block holds.
    pub block: usize,
    /// Bytes one block of one layer spans: a page.
    pub bytes: usize,
    /// Logical page shape and byte strides, independent of the physical allocation address.
    pub format: PageFormat,
}

/// The logical tensor format of one cache page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageFormat {
    /// Bytes occupied by one element.
    pub element_bytes: usize,
    /// Tensor dimensions, with the token-block dimension first.
    pub shape: Vec<usize>,
    /// Byte stride of each dimension.
    pub strides: Vec<usize>,
    /// Storage encoding, including the K/V scale convention for encoded cache values.
    pub encoding: Encoding,
}

/// The bytes in a cache page and the decoding convention used for its keys and values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// Values are stored directly in the scalar named by the page element size.
    Native,
    /// E4M3 codes use unit K/V scales. Non-unit scales are not supported by this cache path.
    Fp8E4M3UnitScale,
}

/// A scalar type that a decoder can store in its KV cache.
pub trait CacheElement: Scalar {
    /// The scalar's runtime dtype.
    const DTYPE: Dtype;
    /// The encoding and scale convention represented by cache pages of this scalar.
    const ENCODING: Encoding;
}

impl CacheElement for bf16 {
    const DTYPE: Dtype = Dtype::BF16;
    const ENCODING: Encoding = Encoding::Native;
}

impl CacheElement for f8e4m3 {
    const DTYPE: Dtype = Dtype::F8_E4M3;
    const ENCODING: Encoding = Encoding::Fp8E4M3UnitScale;
}

impl PageFormat {
    /// A contiguous row-major page format.
    pub fn contiguous(shape: Vec<usize>, element_bytes: usize) -> io::Result<Self> {
        if element_bytes == 0 || shape.is_empty() || shape.contains(&0) {
            return Err(invalid_cache(format!(
                "contiguous cache page needs positive element_bytes and dimensions; got element_bytes={element_bytes}, shape={shape:?}"
            )));
        }
        let mut stride = element_bytes;
        let mut strides = vec![0; shape.len()];
        for (axis, (dim, item)) in shape.iter().zip(strides.iter_mut()).enumerate().rev() {
            *item = stride;
            stride = stride
                .checked_mul(*dim)
                .ok_or_else(|| {
                    invalid_cache(format!(
                        "contiguous cache page span overflows at axis {axis}: dimension={dim}, stride={stride}"
                    ))
                })?;
        }
        Ok(Self {
            element_bytes,
            shape,
            strides,
            encoding: Encoding::Native,
        })
    }

    /// A contiguous E4M3 page whose K/V tensors use unit scales.
    pub fn fp8_e4m3(shape: Vec<usize>) -> io::Result<Self> {
        let mut format = Self::contiguous(shape, 1)?;
        format.encoding = Encoding::Fp8E4M3UnitScale;
        Ok(format)
    }

    fn validate(&self, page_bytes: usize, block: usize) -> io::Result<()> {
        if self.element_bytes == 0
            || self.shape.is_empty()
            || self.shape.len() != self.strides.len()
        {
            return Err(invalid_cache(format!(
                "cache page format has invalid dimensions: element_bytes={}, shape={:?}, strides={:?}",
                self.element_bytes, self.shape, self.strides
            )));
        }
        if self.encoding == Encoding::Fp8E4M3UnitScale && self.element_bytes != 1 {
            return Err(invalid_cache("FP8 cache pages must use one-byte elements"));
        }
        if self.shape[0] != block || self.shape.iter().any(|&dim| dim == 0) {
            return Err(invalid_cache(format!(
                "cache page format shape {:?} has token block {}, expected {block}, and all dimensions must be positive",
                self.shape, self.shape[0]
            )));
        }
        // Validate dimensions in physical stride order so axis permutations remain legal.
        let mut axes: Vec<_> = (0..self.shape.len()).collect();
        axes.sort_unstable_by_key(|&axis| self.strides[axis]);
        let mut extent = self.element_bytes;
        for axis in axes {
            let dim = self.shape[axis];
            let stride = self.strides[axis];
            if stride % self.element_bytes != 0 {
                return Err(invalid_cache(format!(
                    "cache page axis {axis} has stride {stride}, which is not divisible by element_bytes {}",
                    self.element_bytes
                )));
            }
            if stride < extent {
                return Err(invalid_cache(format!(
                    "cache page axis {axis} overlaps earlier elements: stride={stride}, occupied_extent={extent}"
                )));
            }
            extent = (dim - 1)
                .checked_mul(stride)
                .and_then(|span| span.checked_add(extent))
                .ok_or_else(|| {
                    invalid_cache(format!(
                        "cache page byte span overflows at axis {axis}: dimension={dim}, stride={stride}, prior_extent={extent}"
                    ))
                })?;
        }
        if extent != page_bytes {
            return Err(invalid_cache(format!(
                "cache page format spans {extent} bytes, but its pool page has {page_bytes} bytes"
            )));
        }
        Ok(())
    }
}

/// Layers whose cache has one kind and takes its blocks from one pool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    /// Index of the pool in `CacheSpec::pools`.
    pub pool: usize,
    /// Stable model layer IDs held by this group; they need not be contiguous.
    pub layers: Vec<usize>,
    /// Logical cache group this engine storage group belongs to.
    pub logical_group: usize,
    pub kind: Kind,
}

/// What the blocks of a group hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Keys and values of positions, a block of positions each, in the request's block order.
    /// `window` limits how many prior positions each row attends; `None` attends the full history.
    Paged { window: Option<NonZeroUsize> },
    /// A recurrent state a block: the current one, then one for each draft position.
    State,
    /// Keys and values of `length` encoder positions, which a call writes once and later calls
    /// read.
    Cross { length: usize },
}

impl CacheSpec {
    /// The cache the calls of `model` read, however their rows' attention is tiled.
    pub fn of<D: Decoder>(model: &D) -> Self {
        model.limits(Tiling::default()).cache
    }

    /// Validate model-neutral layer, pool and logical-group metadata.
    pub fn validate(&self) -> io::Result<()> {
        if self.layer_count == 0 || self.groups.is_empty() {
            return Err(invalid_cache(format!(
                "cache spec needs positive layer_count and at least one group; got layer_count={}, group_count={}",
                self.layer_count,
                self.groups.len()
            )));
        }
        for (pool_index, pool) in self.pools.iter().enumerate() {
            if pool.block == 0 || pool.bytes == 0 {
                return Err(invalid_cache(format!(
                    "cache pool {pool_index} needs positive block and page_bytes; got block={}, page_bytes={}",
                    pool.block, pool.bytes
                )));
            }
            pool.format
                .validate(pool.bytes, pool.block)
                .map_err(|error| invalid_cache(format!("cache pool {pool_index}: {error}")))?;
        }
        let mut layer_owners = vec![None; self.layer_count];
        let mut logical_groups = std::collections::BTreeMap::new();
        for (group_index, group) in self.groups.iter().enumerate() {
            let pool = self.pools.get(group.pool).ok_or_else(|| {
                invalid_cache(format!(
                    "cache group {group_index} references pool {}, but pool_count is {}",
                    group.pool,
                    self.pools.len()
                ))
            })?;
            if group.layers.is_empty() {
                return Err(invalid_cache(format!(
                    "cache group {group_index} has no layers"
                )));
            }
            for &layer in &group.layers {
                let owner = layer_owners.get_mut(layer).ok_or_else(|| {
                    invalid_cache(format!(
                        "cache group {group_index} references layer {layer}, but layer_count is {}",
                        self.layer_count
                    ))
                })?;
                if let Some(previous_group) = owner.replace(group_index) {
                    return Err(invalid_cache(format!(
                        "cache layer {layer} is assigned to groups {previous_group} and {group_index}"
                    )));
                }
            }
            let semantics = (pool.block, group.kind);
            if let Some(((previous_block, previous_kind), previous_group)) =
                logical_groups.insert(group.logical_group, (semantics, group_index))
            {
                if (previous_block, previous_kind) != semantics {
                    return Err(invalid_cache(format!(
                        "logical cache group {} disagrees between groups {previous_group} and {group_index}: (block={previous_block}, kind={previous_kind:?}) vs (block={}, kind={:?})",
                        group.logical_group, pool.block, group.kind
                    )));
                }
            }
        }
        if layer_owners.iter().any(Option::is_none) {
            let layer = layer_owners
                .iter()
                .position(Option::is_none)
                .expect("an uncovered layer was found");
            return Err(invalid_cache(format!(
                "cache layer {layer} has no group; layer_count is {}",
                self.layer_count
            )));
        }
        if logical_groups
            .keys()
            .copied()
            .enumerate()
            .any(|(expected, actual)| expected != actual)
        {
            let (expected, actual) = logical_groups
                .keys()
                .copied()
                .enumerate()
                .find(|(expected, actual)| expected != actual)
                .expect("a noncontiguous logical cache group ID was found");
            return Err(invalid_cache(format!(
                "logical cache group IDs must be contiguous from 0; expected {expected}, found {actual}"
            )));
        }
        Ok(())
    }

    /// Validate metadata and reject cache kinds the decoder serving path cannot execute.
    pub fn validate_for_serving(&self) -> io::Result<()> {
        self.validate()?;
        if let Some((group_index, group)) = self
            .groups
            .iter()
            .enumerate()
            .find(|(_, group)| !matches!(group.kind, Kind::Paged { .. }))
        {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "decoder serving supports paged cache groups only; group {group_index} (logical group {}) has kind {:?}",
                    group.logical_group, group.kind
                ),
            ));
        }
        Ok(())
    }

    /// Bytes of each layer's storage of `blocks` blocks. Refuses invalid metadata, no blocks, or
    /// a page whose base-relative byte offset passes the signed-I32 range.
    pub fn layer_sizes(&self, blocks: usize) -> io::Result<Vec<usize>> {
        self.validate()?;
        self.layer_sizes_validated(blocks)
    }

    fn layer_sizes_validated(&self, blocks: usize) -> io::Result<Vec<usize>> {
        if blocks == 0 {
            return Err(invalid_cache("cache block count must be positive; got 0"));
        }
        const I32_OFFSET_ADDRESS_SPACE_BYTES: usize = 1 << 31;
        self.layer_page_bytes()
            .into_iter()
            .enumerate()
            .map(|(layer, bytes)| {
                // A device table holds a page's byte offset within its layer as an I32.
                let size = blocks.checked_mul(bytes).ok_or_else(|| {
                    invalid_cache(format!(
                        "cache layer {layer} allocation overflows usize for {blocks} blocks of {bytes} bytes; I32 offsets allow at most {I32_OFFSET_ADDRESS_SPACE_BYTES} bytes"
                    ))
                })?;
                if size > I32_OFFSET_ADDRESS_SPACE_BYTES {
                    return Err(invalid_cache(format!(
                        "cache layer {layer} allocation needs {size} bytes for {blocks} blocks of {bytes} bytes; I32 offsets allow at most {I32_OFFSET_ADDRESS_SPACE_BYTES} bytes"
                    )));
                }
                Ok(size)
            })
            .collect()
    }

    /// Bytes in one page per chip, indexed by stable layer ID. The spec must be validated.
    fn layer_page_bytes(&self) -> Vec<usize> {
        let mut sizes = vec![0; self.layer_count];
        for group in &self.groups {
            for &layer in &group.layers {
                sizes[layer] = self.pools[group.pool].bytes;
            }
        }
        sizes
    }
}

/// The storage of a spec, with the views one decoder keeps of it.
pub struct Cache {
    /// Each model layer's pages back to back, indexed by stable model layer ID.
    layers: Vec<HbmBuffer>,
    /// Blocks per layer.
    blocks: usize,
    /// The spec the layers were allocated for.
    spec: CacheSpec,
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
    pub fn new(device: &Device, spec: &CacheSpec, blocks: usize) -> io::Result<Self> {
        spec.validate_for_serving()?;
        let layer_sizes = spec.layer_sizes_validated(blocks)?;
        let mut layers = std::iter::repeat_with(|| None)
            .take(spec.layer_count)
            .collect::<Vec<Option<HbmBuffer>>>();
        for group in &spec.groups {
            let size = layer_sizes[group.layers[0]];
            if matches!(group.kind, Kind::Paged { .. }) && group.layers.len() > 1 {
                // Keep each paged group's layer pages in one backing allocation. Each alias is
                // still indexed by stable model layer ID for the decoder and storage adapters.
                let bytes = size.checked_mul(group.layers.len()).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "paged cache size overflow")
                })?;
                let backing = HbmBuffer::alloc(device, bytes).map_err(io::Error::other)?;
                for (index, &layer) in group.layers.iter().enumerate() {
                    let start = index.checked_mul(size).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "paged cache offset overflow")
                    })?;
                    let end = start.checked_add(size).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "paged cache offset overflow")
                    })?;
                    layers[layer] = Some(backing.alias(start..end).map_err(io::Error::other)?);
                }
            } else {
                for &layer in &group.layers {
                    layers[layer] = Some(HbmBuffer::alloc(device, size).map_err(io::Error::other)?);
                }
            }
        }
        let layers = layers
            .into_iter()
            .map(|layer| layer.ok_or_else(|| io::Error::other("cache layer was not allocated")))
            .collect::<io::Result<Vec<_>>>()?;
        Ok(Self {
            layers,
            blocks,
            spec: spec.clone(),
            views: Mutex::new(Views::Empty),
        })
    }

    /// Each layer's storage, indexed by stable model layer ID.
    pub fn layers(&self) -> &[HbmBuffer] {
        &self.layers
    }

    /// Bytes per chip in one cache page of each model layer.
    pub fn layer_page_bytes(&self) -> Vec<usize> {
        self.spec.layer_page_bytes()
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

    #[test]
    fn fp8_page_format_records_unit_scale() {
        let format = PageFormat::fp8_e4m3(vec![16, 2, 8]).unwrap();
        assert_eq!(format.element_bytes, 1);
        assert_eq!(format.encoding, Encoding::Fp8E4M3UnitScale);
        assert!(format.validate(256, 16).is_ok());

        let mut malformed = format;
        malformed.element_bytes = 2;
        assert_eq!(
            malformed.validate(512, 16).unwrap_err().to_string(),
            "FP8 cache pages must use one-byte elements"
        );
    }
    use std::ops::Range;

    fn pool(block: usize, bytes: usize) -> Pool {
        Pool {
            block,
            bytes,
            format: PageFormat::contiguous(vec![block, bytes / block], 1).unwrap(),
        }
    }

    /// One pool of `bytes`-byte pages, one paged group over `layers`.
    fn paged(bytes: usize, layers: Range<usize>) -> CacheSpec {
        let layer_count = layers.end;
        CacheSpec {
            layer_count,
            pools: vec![pool(16, bytes)],
            groups: vec![Group {
                pool: 0,
                layers: layers.collect(),
                logical_group: 0,
                kind: Kind::Paged { window: None },
            }],
        }
    }

    /// A cache of no storage, for loans whose views read none.
    fn detached() -> Cache {
        Cache {
            layers: Vec::new(),
            blocks: 1,
            spec: CacheSpec {
                layer_count: 0,
                pools: vec![pool(16, 64)],
                groups: Vec::new(),
            },
            views: Mutex::new(Views::Empty),
        }
    }

    /// Every layer of every group holds a page of its pool for each block, group by group.
    #[test]
    fn sizes_each_layer_a_page_a_block() -> io::Result<()> {
        let mut spec = paged(64, 0..2);
        spec.layer_count = 3;
        spec.pools.push(pool(16, 32));
        spec.groups.push(Group {
            pool: 1,
            layers: vec![2],
            logical_group: 1,
            kind: Kind::State,
        });
        assert_eq!(spec.layer_sizes(3)?, [192, 192, 96]);
        Ok(())
    }

    /// Group pages stay contiguous even when their stable model layer IDs are noncontiguous.
    #[test]
    fn allocates_paged_groups_contiguously_by_layer_id() -> io::Result<()> {
        let mut spec = paged(64, 0..3);
        spec.groups[0].layers = vec![0, 2];
        spec.groups.push(Group {
            pool: 0,
            layers: vec![1],
            logical_group: 1,
            kind: Kind::Paged { window: None },
        });
        let device = furiosa_opt_models::tests::open(furiosa_opt_std::prelude::Topology {
            chips: 1,
            pes: 8,
        });
        let cache = Cache::new(&device, &spec, 3)?;
        let layers = cache.layers();
        assert_eq!(
            layers.iter().map(HbmBuffer::size).collect::<Vec<_>>(),
            [192, 192, 192]
        );
        assert_eq!(layers[0].addr() + layers[0].size(), layers[2].addr());
        Ok(())
    }

    /// Each rule refuses a cache that breaks only it, as invalid input with its own message.
    #[test]
    fn refuses_unallocatable_caches() {
        let mut orphan = paged(64, 0..1);
        orphan.groups[0].pool = 1;
        let mut empty_pool = paged(64, 0..1);
        empty_pool.pools[0].bytes = 0;
        let mut tokenless = paged(64, 0..1);
        tokenless.pools[0].block = 0;
        let cases = [
            (
                paged(64, 0..1),
                0,
                "cache block count must be positive; got 0",
            ),
            (
                orphan,
                1,
                "cache group 0 references pool 1, but pool_count is 1",
            ),
            (
                empty_pool,
                1,
                "cache pool 0 needs positive block and page_bytes; got block=16, page_bytes=0",
            ),
            (
                tokenless,
                1,
                "cache pool 0 needs positive block and page_bytes; got block=0, page_bytes=64",
            ),
            (
                paged(64, 0..1),
                (1 << 25) + 1,
                "cache layer 0 allocation needs 2147483712 bytes for 33554433 blocks of 64 bytes; I32 offsets allow at most 2147483648 bytes",
            ),
            (
                paged(64, 0..1),
                usize::MAX,
                "cache layer 0 allocation overflows usize for 18446744073709551615 blocks of 64 bytes; I32 offsets allow at most 2147483648 bytes",
            ),
        ];
        for (spec, blocks, message) in cases {
            let error = spec.layer_sizes(blocks).expect_err(message);
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput, "{message}");
            assert_eq!(error.to_string(), message);
        }
        assert!(paged(64, 0..1).layer_sizes(1 << 25).is_ok());
    }

    /// A cache spec without model layers or storage groups is invalid before allocation.
    #[test]
    fn refuses_cache_specs_without_layers_or_groups() {
        let cases = [
            (
                CacheSpec {
                    layer_count: 0,
                    pools: Vec::new(),
                    groups: Vec::new(),
                },
                "cache spec needs positive layer_count and at least one group; got layer_count=0, group_count=0",
            ),
            (
                CacheSpec {
                    layer_count: 1,
                    pools: vec![pool(16, 64)],
                    groups: Vec::new(),
                },
                "cache spec needs positive layer_count and at least one group; got layer_count=1, group_count=0",
            ),
        ];
        for (spec, expected) in cases {
            let error = spec.validate().unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(error.to_string(), expected);
        }
    }

    /// Descriptors cover every stable model layer once, and logical groups have one block size,
    /// attention kind, and window even when engine groups use different page formats.
    #[test]
    fn validates_layer_and_logical_group_mapping() {
        let mut spec = CacheSpec {
            layer_count: 3,
            pools: vec![pool(16, 64), pool(16, 32)],
            groups: vec![
                Group {
                    pool: 0,
                    layers: vec![0, 2],
                    logical_group: 0,
                    kind: Kind::Paged { window: None },
                },
                Group {
                    pool: 1,
                    layers: vec![1],
                    logical_group: 0,
                    kind: Kind::Paged { window: None },
                },
            ],
        };
        assert!(spec.validate().is_ok());

        spec.groups[1].layers = vec![2];
        assert_eq!(
            spec.validate().unwrap_err().to_string(),
            "cache layer 2 is assigned to groups 0 and 1"
        );
        spec.groups[1].layers = vec![1];
        spec.groups[1].kind = Kind::Paged {
            window: NonZeroUsize::new(8),
        };
        assert_eq!(
            spec.validate().unwrap_err().to_string(),
            "logical cache group 0 disagrees between groups 0 and 1: (block=16, kind=Paged { window: None }) vs (block=16, kind=Paged { window: Some(8) })"
        );
        spec.groups[1].kind = Kind::Paged { window: None };
        spec.groups[1].logical_group = 2;
        assert_eq!(
            spec.validate().unwrap_err().to_string(),
            "logical cache group IDs must be contiguous from 0; expected 1, found 2"
        );
        spec.groups[1].logical_group = 0;
        spec.groups[1].layers.clear();
        assert_eq!(
            spec.validate().unwrap_err().to_string(),
            "cache group 1 has no layers"
        );
        spec.groups[1].layers = vec![1];
        spec.layer_count = 4;
        assert_eq!(
            spec.validate().unwrap_err().to_string(),
            "cache layer 3 has no group; layer_count is 4"
        );
    }

    /// Page tensor metadata cannot alias elements or claim a span different from its pool page.
    #[test]
    fn validates_page_shapes_and_byte_strides() {
        let mut spec = paged(64, 0..1);
        spec.pools[0].format.shape = vec![16, 2];
        spec.pools[0].format.strides = vec![1, 1];
        assert_eq!(
            spec.validate().unwrap_err().to_string(),
            "cache pool 0: cache page axis 1 overlaps earlier elements: stride=1, occupied_extent=16"
        );
        spec.pools[0].format = PageFormat {
            element_bytes: 2,
            shape: vec![16, 2],
            strides: vec![8, 2],
            encoding: Encoding::Native,
        };
        assert_eq!(
            spec.validate().unwrap_err().to_string(),
            "cache pool 0: cache page format spans 124 bytes, but its pool page has 64 bytes"
        );
        spec.pools[0].format = PageFormat {
            element_bytes: 2,
            shape: vec![8, 8],
            strides: vec![16, 2],
            encoding: Encoding::Native,
        };
        assert_eq!(
            spec.validate().unwrap_err().to_string(),
            "cache pool 0: cache page format shape [8, 8] has token block 8, expected 16, and all dimensions must be positive"
        );
    }

    /// A valid cache page can permute its physical axes without aliasing its logical elements.
    #[test]
    fn validates_permuted_page_strides() {
        let shape = [4, 2, 3, 5];
        let orders = [[0, 1, 2, 3], [0, 2, 1, 3], [1, 0, 2, 3]];
        for order in orders {
            let mut strides = [0; 4];
            let mut stride = 2;
            for axis in order.into_iter().rev() {
                strides[axis] = stride;
                stride *= shape[axis];
            }
            let spec = CacheSpec {
                layer_count: 1,
                pools: vec![Pool {
                    block: shape[0],
                    bytes: stride,
                    format: PageFormat {
                        element_bytes: 2,
                        shape: shape.to_vec(),
                        strides: strides.to_vec(),
                        encoding: Encoding::Native,
                    },
                }],
                groups: vec![Group {
                    pool: 0,
                    layers: vec![0],
                    logical_group: 0,
                    kind: Kind::Paged { window: None },
                }],
            };
            assert!(spec.validate().is_ok(), "order {order:?}");
        }
    }

    /// Recurrent state and encoder cache kinds are rejected before allocation or call setup.
    #[test]
    fn refuses_unserved_cache_kinds() {
        for kind in [Kind::State, Kind::Cross { length: 32 }] {
            let mut spec = paged(64, 0..1);
            spec.groups[0].kind = kind;
            let error = spec.validate_for_serving().unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::Unsupported);
            assert_eq!(
                error.to_string(),
                format!(
                    "decoder serving supports paged cache groups only; group 0 (logical group 0) has kind {kind:?}"
                )
            );
        }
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
}
