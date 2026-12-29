//! The KV cache layout: blocks of token rows, each token's key and value stored together, the
//! bytes they span, and one layer's range of a cache that holds several.

use super::Chip;
use super::live::Rows;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer as Buffer;
use std::fmt;
#[cfg(test)]
use std::{error::Error, ops::Range};

axes![
    KeyValue = 2, // the key and the value each token stores
];

/// The token rows one block stores in the caches the index tables address.
pub type Block = Rows<16>;

/// A runtime-sized cache of one layer or of several, each layer's blocks an equal range after the
/// previous layer's, with each token's key and value stored together, `Block` tokens a block.
#[derive(DeviceSend)]
pub struct Blocks<
    Heads: AxisName,
    Dimension: AxisName,
    Block: AxisName = Rows<16>,
    D: Scalar = bf16,
    Chip: M = m![1],
> {
    /// Interleaved key/value blocks in physical allocation order, layer by layer.
    pub tokens: Slice<HbmTensor<D, Chip, m![Block, KeyValue, Heads, Dimension]>>,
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
    pub fn from_buffers(layers: impl IntoIterator<Item = Buffer>) -> Result<Self, crate::Error> {
        let layers = (layers.into_iter())
            .map(Self::split)
            .collect::<Result<Vec<Vec<_>>, _>>()?;
        let entries = layers.first().map_or(0, Vec::len);
        if layers.iter().any(|layer| layer.len() != entries) {
            return Err(crate::Error::invalid("cache layers hold unequal blocks"));
        }
        if entries > Self::CAPACITY {
            return Err(crate::Error::invalid(
                "cache blocks exceed signed byte offsets",
            ));
        }
        Ok(Self {
            tokens: layers.into_iter().flatten().collect(),
        })
    }

    /// The blocks of one layer's storage, in order.
    fn split(
        buffer: Buffer,
    ) -> Result<Vec<HbmTensor<D, Chip, m![Block, KeyValue, Heads, Dimension]>>, crate::Error> {
        let bytes = Self::BLOCK_BYTES;
        if !buffer.addr().is_multiple_of(8) || !buffer.size().is_multiple_of(bytes) {
            return Err(crate::Error::invalid(
                "storage does not contain complete aligned blocks",
            ));
        }
        let count = buffer.size() / bytes;
        let (blocks, _) = (0..count).try_fold(
            (Vec::with_capacity(count), buffer),
            |(mut blocks, rest), _| {
                let (block, rest) = rest.split_at(bytes)?;
                blocks.push(HbmTensor::try_from(block)?);
                Ok::<_, crate::Error>((blocks, rest))
            },
        )?;
        Ok(blocks)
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
        let mut blocks =
            Self::from_buffers([Buffer::alloc(device, values.len() * size_of::<bf16>()).unwrap()])
                .unwrap();
        blocks
            .write(device, 0..values.len() / width, values)
            .await
            .unwrap();
        blocks
    }
}
