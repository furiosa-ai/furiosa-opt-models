//! Checked prompt metadata format for the four-chip H3 text encoder.

use super::super::packing::DEFAULT_MAX_TEXT;
use super::{
    self as text,
    launch::{Cache, ChunkRows, Row, Tokens, Windows},
};
use crate::models::decoder::attention::Head;
use crate::ops::{attention::gqa, index::table::BlockIndex};
use crate::tensor::{cache::Block, memory::alias};
use furiosa_opt_std::prelude::*;
use std::{io, ops::Range};

/// Checked host image. Alignment is shared by sizing and alias construction; no independent
/// list of byte offsets can drift from the array dimensions.
pub struct Prepared {
    image: Vec<u8>,
    layout: Layout,
}

pub struct Layout {
    position: Range<usize>,
    slot: Range<usize>,
    blocks: Range<usize>,
    lengths: Range<usize>,
    bias: Range<usize>,
    rest: Range<usize>,
    stride: usize,
    rows: usize,
    cache_bytes: usize,
}

const TOKEN_IDS_OFFSET: usize = 8 * size_of::<i32>();
const TOKEN_CHUNK_BYTES: usize = TOKEN_IDS_OFFSET + ChunkRows::SIZE * size_of::<i32>();

impl Layout {
    pub fn new(rows: usize, capacity: usize) -> io::Result<Self> {
        if !(1..=DEFAULT_MAX_TEXT).contains(&capacity) || rows == 0 || rows > capacity {
            return Err(invalid_tokens());
        }
        let mut end = 0_usize;
        let mut take = |words: usize| {
            let start = end.next_multiple_of(8);
            end = start + words * size_of::<i32>();
            start..end
        };
        let position = take(Head::SIZE);
        let slot = take(1);
        let blocks = take(Windows::SIZE * BlockIndex::SIZE);
        let lengths = take(Windows::SIZE);
        let bias = take(Windows::SIZE * gqa::Cache::SIZE);
        let rest = take(1);
        Ok(Self {
            position,
            slot,
            blocks,
            lengths,
            bias,
            rest,
            stride: end.next_multiple_of(8),
            rows,
            cache_bytes: rows.div_ceil(Block::SIZE) * Cache::BLOCK_STRIDE as usize,
        })
    }

    /// Bytes per chip for the packed prompt metadata image.
    pub fn image_bytes(&self) -> usize {
        self.rows * self.stride + self.rows.div_ceil(ChunkRows::SIZE) * TOKEN_CHUNK_BYTES
    }

    /// Bytes per chip for the KV backing storage.
    pub fn cache_bytes(&self) -> usize {
        self.cache_bytes
    }

    /// Interpret uploaded metadata using the same layout used to encode it.
    pub fn bind_rows(&self, image: &HbmBuffer) -> io::Result<Vec<Row>> {
        (0..self.rows)
            .map(|at| {
                let shifted = |range: &Range<usize>| {
                    at * self.stride + range.start..at * self.stride + range.end
                };
                Ok(Row {
                    position: alias(image, shifted(&self.position))?,
                    slot: alias(image, shifted(&self.slot))?,
                    history: gqa::Read {
                        blocks: alias(image, shifted(&self.blocks))?,
                        lengths: alias(image, shifted(&self.lengths))?,
                        bias: alias(image, shifted(&self.bias))?,
                        rest: alias(image, shifted(&self.rest))?,
                    },
                })
            })
            .collect()
    }

    /// Borrow the padded ID packets and live row counts in prompt order.
    pub fn bind_tokens(&self, image: &HbmBuffer) -> io::Result<Vec<Tokens>> {
        (self.rows * self.stride..self.image_bytes())
            .step_by(TOKEN_CHUNK_BYTES)
            .map(|at| {
                Ok(Tokens {
                    count: alias(image, at..at + size_of::<i32>())?,
                    ids: alias(image, at + TOKEN_IDS_OFFSET..at + TOKEN_CHUNK_BYTES)?,
                })
            })
            .collect()
    }
}

impl Prepared {
    /// Count formatted tokens before padding; refuse over-capacity and invalid IDs before any
    /// allocation on the device. Execution uses the actual count with the one maximum envelope.
    pub fn new(tokens: &[i32], capacity: usize) -> io::Result<Self> {
        let layout = Layout::new(tokens.len(), capacity)?;
        if tokens
            .iter()
            .any(|&id| id < 0 || id as usize >= text::Vocabulary::SIZE)
        {
            return Err(invalid_tokens());
        }
        let rows = tokens.len();
        let blocks = rows.div_ceil(Block::SIZE);
        let mut image = vec![0; layout.image_bytes()];
        let (metadata, packets) = image.split_at_mut(rows * layout.stride);
        for (position, row) in metadata.chunks_exact_mut(layout.stride).enumerate() {
            let write =
                |row: &mut [u8], range: Range<usize>, values: &mut dyn Iterator<Item = [u8; 4]>| {
                    for (word, value) in row[range].chunks_exact_mut(4).zip(values) {
                        word.copy_from_slice(&value);
                    }
                };
            write(
                row,
                layout.position.clone(),
                &mut std::iter::repeat((position as f32).to_le_bytes()),
            );
            write(
                row,
                layout.slot.clone(),
                &mut std::iter::once((position as i32 * Cache::ROW_STRIDE).to_le_bytes()),
            );
            write(
                row,
                layout.blocks.clone(),
                &mut (0..Windows::SIZE * BlockIndex::SIZE).map(|at| {
                    let offset = if at < blocks {
                        at as i32 * Cache::BLOCK_STRIDE
                    } else {
                        0
                    };
                    offset.to_le_bytes()
                }),
            );
            write(
                row,
                layout.lengths.clone(),
                &mut (0..Windows::SIZE).map(|window| {
                    let count = (position + 1)
                        .saturating_sub(window * gqa::Cache::SIZE)
                        .min(gqa::Cache::SIZE);
                    (count.div_ceil(Block::SIZE) as i32).to_le_bytes()
                }),
            );
            write(
                row,
                layout.bias.clone(),
                &mut (0..Windows::SIZE * gqa::Cache::SIZE).map(|at| {
                    (if at <= position {
                        0.0_f32
                    } else {
                        f32::NEG_INFINITY
                    })
                    .to_le_bytes()
                }),
            );
            write(
                row,
                layout.rest.clone(),
                &mut std::iter::once(((position / gqa::Cache::SIZE) as i32).to_le_bytes()),
            );
        }
        for (ids, packet) in tokens
            .chunks(ChunkRows::SIZE)
            .zip(packets.chunks_exact_mut(TOKEN_CHUNK_BYTES))
        {
            packet[..size_of::<i32>()].copy_from_slice(&(ids.len() as i32).to_le_bytes());
            for (&id, word) in ids
                .iter()
                .zip(packet[TOKEN_IDS_OFFSET..].chunks_exact_mut(size_of::<i32>()))
            {
                word.copy_from_slice(&id.to_le_bytes());
            }
        }
        Ok(Self { image, layout })
    }

    /// Supply the checked transfer image and its layout to the request owner.
    pub fn into_parts(self) -> (Layout, Vec<u8>) {
        (self.layout, self.image)
    }
}

fn invalid_tokens() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "H3 text requires nonempty in-vocabulary tokens within its configured capacity (at most 2048)",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_formatted_tokens_before_device_allocation() {
        for tokens in [
            vec![0],
            vec![(text::Vocabulary::SIZE - 1) as i32; DEFAULT_MAX_TEXT],
        ] {
            assert!(Prepared::new(&tokens, DEFAULT_MAX_TEXT).is_ok());
        }
        for (tokens, capacity) in [
            (vec![], DEFAULT_MAX_TEXT),
            (vec![-1], DEFAULT_MAX_TEXT),
            (vec![text::Vocabulary::SIZE as i32], DEFAULT_MAX_TEXT),
            (vec![0; DEFAULT_MAX_TEXT + 1], DEFAULT_MAX_TEXT),
            (vec![0, 1], 1),
            (vec![0], 0),
            (vec![0], DEFAULT_MAX_TEXT + 1),
        ] {
            let error = Prepared::new(&tokens, capacity)
                .err()
                .expect("invalid text accepted");
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        }
    }
}
