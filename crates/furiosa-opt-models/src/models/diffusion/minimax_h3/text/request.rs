//! Checked prompt metadata shared by the streamed layers.

use super::super::packing::DEFAULT_MAX_TEXT;
use super::{
    self as text, Head,
    launch::{Cache, Chunk, ChunkRows, Table, Tokens},
};
use crate::tensor::{cache::Block, memory::alias};
use furiosa_opt_std::prelude::*;
use std::{io, ops::Range};

pub struct Prepared {
    image: Vec<u8>,
    layout: Layout,
}

pub struct Layout {
    rows: usize,
}

const COUNT: usize = 0;
const HISTORY: usize = 8 * size_of::<i32>();
const IDS: usize = HISTORY + 8 * size_of::<i32>();
const POSITIONS: usize = IDS + ChunkRows::SIZE * size_of::<i32>();
const SLOTS: usize = POSITIONS + ChunkRows::SIZE * Head::SIZE * size_of::<f32>();
const CHUNK_BYTES: usize = SLOTS + ChunkRows::SIZE * size_of::<i32>();
const TABLE_BYTES: usize = <Table as M>::SIZE * size_of::<i32>();

impl Layout {
    pub fn new(rows: usize, capacity: usize) -> io::Result<Self> {
        if !(1..=DEFAULT_MAX_TEXT).contains(&capacity) || !(1..=capacity).contains(&rows) {
            return Err(invalid_tokens());
        }
        Ok(Self { rows })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn image_bytes(&self) -> usize {
        TABLE_BYTES + self.rows.div_ceil(ChunkRows::SIZE) * CHUNK_BYTES
    }

    pub fn cache_bytes(&self) -> usize {
        self.rows.div_ceil(Block::SIZE) * Cache::BLOCK_STRIDE as usize
    }

    pub fn bind_chunks(&self, image: &HbmBuffer) -> io::Result<Vec<Chunk>> {
        (TABLE_BYTES..self.image_bytes())
            .step_by(CHUNK_BYTES)
            .map(|at| {
                let field = |range: Range<usize>| at + range.start..at + range.end;
                Ok(Chunk {
                    tokens: Tokens {
                        count: alias(image, field(COUNT..COUNT + 4))?,
                        ids: alias(image, field(IDS..POSITIONS))?,
                    },
                    history: alias(image, field(HISTORY..HISTORY + 4))?,
                    positions: alias(image, field(POSITIONS..SLOTS))?,
                    slots: alias(image, field(SLOTS..CHUNK_BYTES))?,
                    table: alias(image, 0..TABLE_BYTES)?,
                })
            })
            .collect()
    }
}

impl Prepared {
    pub fn new(tokens: &[i32], capacity: usize) -> io::Result<Self> {
        let layout = Layout::new(tokens.len(), capacity)?;
        if tokens
            .iter()
            .any(|&id| !(0..text::Vocabulary::SIZE as i32).contains(&id))
        {
            return Err(invalid_tokens());
        }
        let mut image = vec![0; layout.image_bytes()];
        let (table, chunks) = image.split_at_mut(TABLE_BYTES);
        for (index, entry) in table
            .chunks_exact_mut(4)
            .take(tokens.len().div_ceil(Block::SIZE))
            .enumerate()
        {
            entry.copy_from_slice(&(index as i32 * Cache::BLOCK_STRIDE).to_le_bytes());
        }
        for (at, (ids, chunk)) in tokens
            .chunks(ChunkRows::SIZE)
            .zip(chunks.chunks_exact_mut(CHUNK_BYTES))
            .enumerate()
        {
            chunk[COUNT..COUNT + 4].copy_from_slice(&(ids.len() as i32).to_le_bytes());
            chunk[HISTORY..HISTORY + 4].copy_from_slice(&(at as i32).to_le_bytes());
            for (row, &id) in ids.iter().enumerate() {
                let position = at * ChunkRows::SIZE + row;
                let slot = position as i32 * Cache::ROW_STRIDE;
                chunk[IDS + row * 4..IDS + (row + 1) * 4].copy_from_slice(&id.to_le_bytes());
                chunk[SLOTS + row * 4..SLOTS + (row + 1) * 4].copy_from_slice(&slot.to_le_bytes());
                for coordinate in chunk
                    [POSITIONS + row * Head::SIZE * 4..POSITIONS + (row + 1) * Head::SIZE * 4]
                    .chunks_exact_mut(4)
                {
                    coordinate.copy_from_slice(&(position as f32).to_le_bytes());
                }
            }
        }
        Ok(Self { image, layout })
    }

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
