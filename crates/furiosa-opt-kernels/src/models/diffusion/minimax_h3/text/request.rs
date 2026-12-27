//! Checked prompt metadata shared by the streamed layers.

use super::super::packing::DEFAULT_MAX_TEXT;
use super::{
    self as text,
    launch::{ChunkRows, KeyPanel, Tokens},
};
use crate::{Error, tensor::mapping::Packet};
use furiosa_opt_std::prelude::*;
use std::fmt;

pub struct Prepared {
    image: Vec<u8>,
    rows: usize,
}

impl fmt::Debug for Prepared {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Prepared")
            .field("rows", &self.rows)
            .finish_non_exhaustive()
    }
}

const WORD: usize = size_of::<i32>();
const IDS: usize = Packet::<i32>::SIZE * WORD;
const BYTES: usize = IDS + ChunkRows::SIZE * WORD;

impl Prepared {
    /// The fixed allocation for prompt metadata, including padding for a full panel.
    pub const IMAGE_BYTES: usize = BYTES;

    pub fn new(tokens: &[i32], capacity: usize) -> Result<Self, Error> {
        let rows = tokens.len();
        if !(1..=DEFAULT_MAX_TEXT).contains(&capacity)
            || !(1..=capacity).contains(&rows)
            || tokens
                .iter()
                .any(|&id| !(0..text::Vocabulary::SIZE as i32).contains(&id))
        {
            return Err(invalid_tokens());
        }
        let mut image = vec![0; Self::IMAGE_BYTES];
        let blocks = rows.div_ceil(KeyPanel::SIZE) as i32;
        image[..WORD].copy_from_slice(&blocks.to_le_bytes());
        for (row, &id) in tokens.iter().enumerate() {
            image[IDS + row * WORD..IDS + (row + 1) * WORD].copy_from_slice(&id.to_le_bytes());
        }
        Ok(Self { image, rows })
    }

    /// Host image to replicate on the selected chips.
    pub fn image(&self) -> &[u8] {
        &self.image
    }

    /// Bind the launch operands after uploading this prompt's image.
    pub fn bind(self, storage: &HbmBuffer) -> Result<(usize, Tokens), Error> {
        let tokens = Tokens {
            blocks: HbmTensor::try_from(storage.alias(0..WORD)?)?,
            ids: HbmTensor::try_from(storage.alias(IDS..Self::IMAGE_BYTES)?)?,
        };
        Ok((self.rows, tokens))
    }
}

fn invalid_tokens() -> Error {
    Error::invalid(
        "H3 text requires nonempty in-vocabulary tokens within its configured capacity (at most 2048)",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_panel_count_and_preserves_token_order() {
        for (rows, panels) in [(1, 1), (128, 1), (129, 2), (DEFAULT_MAX_TEXT, 16)] {
            let tokens: Vec<i32> = (1..=rows as i32).collect();
            let prompt = Prepared::new(&tokens, DEFAULT_MAX_TEXT).unwrap();
            let word = |offset| {
                i32::from_le_bytes(prompt.image()[offset..offset + WORD].try_into().unwrap())
            };

            assert_eq!(word(0), panels);
            for (row, expected) in tokens
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0, DEFAULT_MAX_TEXT - rows))
                .enumerate()
            {
                assert_eq!(word(IDS + row * WORD), expected);
            }
        }
    }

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
            assert!(matches!(error, Error::Invalid(_)));
        }
    }
}
