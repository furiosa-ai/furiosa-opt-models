//! The KV cache layout: blocks of token rows, each token's key and value stored together, the
//! bytes they span, and one layer's range of a cache that holds several.

use super::{Chip, live::Live};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer as Buffer;
use std::fmt;
use std::ops::{Index, IndexMut};
#[cfg(test)]
use std::{error::Error, ops::Range};

axes![
    Block = 16,   // token rows one cache block stores
    KeyValue = 2, // the key and the value each token stores
];

/// A runtime-sized cache of one layer or of several, each layer's blocks an equal range after the
/// previous layer's, with each token's key and value stored together, `Block` tokens a block.
///
/// Kernels look up its rows by offsets that they do not check, so making one is a promise about them,
/// and no other owner holds its memory:
///
/// ```no_run
/// # use furiosa_opt_kernels::{Error, tensor::{Buffer, cache::Blocks}};
/// # use furiosa_opt_std::prelude::*;
/// # axes![Heads = 8, Head = 128];
/// fn cache(layer: Buffer) -> Result<Blocks<Heads, Head>, Error> {
///     // SAFETY: this program looks up nothing in it.
///     unsafe { Blocks::from_buffers([layer]) }
/// }
/// ```
///
/// ```compile_fail,E0133
/// # use furiosa_opt_kernels::{Error, tensor::{Buffer, cache::Blocks}};
/// # use furiosa_opt_std::prelude::*;
/// # axes![Heads = 8, Head = 128];
/// fn cache(layer: Buffer) -> Result<Blocks<Heads, Head>, Error> {
///     Blocks::from_buffers([layer])
/// }
/// ```
///
/// ```compile_fail,E0451
/// # use furiosa_opt_kernels::tensor::cache::Blocks;
/// # use furiosa_opt_std::prelude::*;
/// # axes![Heads = 8, Head = 128];
/// fn cache() -> Blocks<Heads, Head> {
///     Blocks { tokens: [].into_iter().collect() }
/// }
/// ```
#[derive(DeviceSend)]
pub struct Blocks<
    Heads: AxisName,
    Dimension: AxisName,
    Block: AxisName = self::Block,
    D: Scalar = bf16,
    Chip: M = m![1],
> {
    /// Interleaved key/value blocks in physical allocation order, layer by layer.
    pub(crate) tokens: Slice<HbmTensor<D, Chip, m![Block, KeyValue, Heads, Dimension]>>,
}

impl<Heads: AxisName, Dimension: AxisName, Block: AxisName, D: Scalar, Chip: M>
    Blocks<Heads, Dimension, Block, D, Chip>
{
    /// Bytes of one block on each chip, what a table entry is scaled by.
    pub const BLOCK_BYTES: usize =
        HbmTensor::<D, Chip, m![Block, KeyValue, Heads, Dimension]>::size() / Chip::SIZE;

    /// Bytes of one token's interleaved key and value on each chip.
    pub const ROW_BYTES: usize = Self::BLOCK_BYTES / Block::SIZE;

    /// Maximum block count whose byte offsets fit the device's signed index range.
    pub const CAPACITY: usize = (i32::MAX as usize + 1) / Self::BLOCK_BYTES;

    /// The layers' storages split into blocks, one layer's after another; refuse a partial or
    /// unaligned block, layers of unequal blocks, or more blocks a layer than signed byte offsets
    /// reach.
    ///
    /// # Safety
    ///
    /// Every row that a launch looks up in the cache, by a layer and a byte offset, lies in that layer:
    /// the host that fills the offsets bounds them.
    pub unsafe fn from_buffers(
        layers: impl IntoIterator<Item = Buffer>,
    ) -> Result<Self, crate::Error> {
        let bytes = Self::BLOCK_BYTES;
        let layers: Slice<Buffer> = layers.into_iter().collect();
        let whole =
            |layer: &Buffer| layer.addr().is_multiple_of(8) && layer.size().is_multiple_of(bytes);
        if !layers.iter().all(whole) {
            return Err(crate::Error::invalid(
                "storage does not contain complete aligned blocks",
            ));
        }
        let size = layers.first().map_or(0, Buffer::size);
        if layers.iter().any(|layer| layer.size() != size) {
            return Err(crate::Error::invalid("cache layers hold unequal blocks"));
        }
        if size / bytes > Self::CAPACITY {
            return Err(crate::Error::invalid(
                "cache blocks exceed signed byte offsets",
            ));
        }
        let blocks = (layers.iter())
            .flat_map(|layer| (0..size / bytes).map(move |at| (layer, at * bytes)))
            .map(|(layer, at)| Ok(layer.alias(at..at + bytes)?.try_into()?));
        Ok(Self {
            tokens: blocks.collect::<Result<_, crate::Error>>()?,
        })
    }
}

impl<Heads: AxisName, Dimension: AxisName, Block: AxisName, D: Scalar, Chip: M> fmt::Debug
    for Blocks<Heads, Dimension, Block, D, Chip>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Blocks")
            .field("tokens", &self.tokens)
            .finish()
    }
}

/// A runtime number of tables of one mapping, each an entry that a launch names by its byte offset,
/// one layer's after another.
///
/// As with [`Blocks`], no kernel checks an offset, so making one is a promise about them.
#[derive(DeviceSend)]
pub struct Pool<D: Scalar, Chip: M, Table: M> {
    pub(crate) tables: Slice<HbmTensor<D, Chip, Table>>,
}

impl<D: Scalar, Chip: M, Table: M> Pool<D, Chip, Table> {
    /// Bytes of a table on each chip.
    pub const TABLE_BYTES: usize = HbmTensor::<D, Chip, Table>::size() / Chip::SIZE;

    /// The tables of `storage`, in order; refuses a partial or unaligned one.
    ///
    /// # Safety
    ///
    /// Every table that a launch looks up, by a first one and a byte offset, lies in the pool: the
    /// host that fills the offsets bounds them.
    pub unsafe fn from_buffer(storage: Buffer) -> Result<Self, crate::Error> {
        let bytes = Self::TABLE_BYTES;
        if !storage.addr().is_multiple_of(8) || !storage.size().is_multiple_of(bytes) {
            return Err(crate::Error::invalid(
                "storage does not contain complete aligned tables",
            ));
        }
        let tables = (0..storage.size() / bytes)
            .map(|at| Ok(storage.alias(at * bytes..(at + 1) * bytes)?.try_into()?));
        Ok(Self {
            tables: tables.collect::<Result<_, crate::Error>>()?,
        })
    }

    #[inline(always)]
    pub fn count(&self) -> usize {
        self.tables.len()
    }
}

impl<D: Scalar, Chip: M, Table: M> Index<usize> for Pool<D, Chip, Table> {
    type Output = HbmTensor<D, Chip, Table>;

    #[inline(always)]
    fn index(&self, at: usize) -> &Self::Output {
        &self.tables[at]
    }
}

impl<D: Scalar, Chip: M, Table: M> IndexMut<usize> for Pool<D, Chip, Table> {
    #[inline(always)]
    fn index_mut(&mut self, at: usize) -> &mut Self::Output {
        &mut self.tables[at]
    }
}

/// One layer's range of a cache's blocks: the blocks, borrowed as `B`, and the range's first
/// entry, which a write or read through it addresses its byte offsets from.
#[derive(Clone, Copy, Debug)]
pub struct Layer<B> {
    pub blocks: B,
    pub entry: usize,
}

impl<Heads: AxisName, Dimension: AxisName, Block: AxisName, D: Scalar, Chip: M>
    Layer<&mut Blocks<Heads, Dimension, Block, D, Chip>>
{
    /// The same range, to read.
    pub fn read(&self) -> Layer<&Blocks<Heads, Dimension, Block, D, Chip>> {
        Layer {
            blocks: &*self.blocks,
            entry: self.entry,
        }
    }

    /// The same range, to write.
    pub fn write(&mut self) -> Layer<&mut Blocks<Heads, Dimension, Block, D, Chip>> {
        Layer {
            blocks: &mut *self.blocks,
            entry: self.entry,
        }
    }
}

/// A cache of several layers: the blocks of layer `l` start at entry `l * stride`.
pub struct LayerPool<'a, Heads: AxisName, Head: AxisName, D: Scalar = bf16, Chips: M = Chip> {
    pub blocks: &'a mut Blocks<Heads, Head, Block, D, Chips>,
    pub stride: usize,
}

/// The cache a launch's layers write and attend in turn: the blocks of layer `l` from entry
/// `l * stride`, the slot each of the launch's rows writes in a layer, and its live rows.
pub struct Cache<'a, Heads: AxisName, Head: AxisName, Reach: AxisName, R: AxisName> {
    pub blocks: &'a mut Blocks<Heads, Head>,
    pub slots: &'a HbmTensor<i32, Chip, m![Reach]>,
    pub rows: Live<(), R>,
    pub stride: usize,
}

#[cfg(test)]
impl<Heads: AxisName, Dimension: AxisName> Blocks<Heads, Dimension> {
    pub(crate) async fn write(
        &mut self,
        device: &mut Device,
        blocks: Range<usize>,
        values: impl IntoIterator<Item = bf16>,
    ) -> Result<(), Box<dyn Error>> {
        let values: Vec<_> = values.into_iter().collect();
        let width = Self::BLOCK_BYTES / size_of::<bf16>();
        assert_eq!(values.len(), blocks.len() * width);
        for (block, values) in blocks.zip(values.chunks_exact(width)) {
            HostTensor::<bf16, m![Block, KeyValue, Heads, Dimension]>::from_vec(
                values.iter().copied(),
            )
            .to_hbm(&mut device.pdma)
            .output(&mut self.tokens[block])
            .await?;
        }
        Ok(())
    }

    pub(crate) async fn read(
        &self,
        device: &mut Device,
        blocks: Range<usize>,
    ) -> Result<Vec<bf16>, Box<dyn Error>> {
        let mut values = Vec::new();
        for block in blocks {
            values.extend(
                self.tokens[block]
                    .to_host::<m![Block, KeyValue, Heads, Dimension]>(&mut device.pdma)
                    .await?
                    .into_vec(),
            );
        }
        Ok(values)
    }

    pub(crate) async fn from_rows(device: &mut Device, values: Vec<bf16>) -> Self {
        let width = Self::BLOCK_BYTES / size_of::<bf16>();
        assert!(values.len().is_multiple_of(width));
        let layer = Buffer::alloc(device, values.len() * size_of::<bf16>()).unwrap();
        // SAFETY: a test names only the blocks it writes here.
        let mut blocks = unsafe { Self::from_buffers([layer]) }.unwrap();
        blocks
            .write(device, 0..values.len() / width, values)
            .await
            .unwrap();
        blocks
    }
}
