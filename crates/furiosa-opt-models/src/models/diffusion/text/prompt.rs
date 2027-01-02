//! What the encoder's launches read beside its parameters, packed on the host: a prompt's tokens, and
//! the rotary table and causal mask that every prompt shares.

use crate::Error;
use crate::rotary::{PairFrequencies, turns};
use furiosa_opt_kernels::models::diffusion::minimax_h3::text_encoder::{
    ChunkRows, Head, KeyPanel, MaskRows, Tokens, Vocabulary,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::Chips;
use furiosa_opt_kernels::tensor::layout::Packet;
use furiosa_opt_std::prelude::*;

const WORD: usize = size_of::<i32>();
/// Where the IDs lie: the count before them takes a whole packet.
const IDS: usize = Packet::<i32>::SIZE * WORD;

/// One prompt as a chip holds it: its key panels' count, then its IDs, zeros after them.
pub(super) struct Image(Vec<u8>);

impl Image {
    /// Bytes of a chip's copy, whatever the prompt.
    pub(super) const BYTES: usize = IDS + ChunkRows::SIZE * WORD;

    /// That of `tokens`; refuses none, more than the compiled rows, and one outside the vocabulary.
    pub(super) fn new(tokens: &[i32]) -> Result<Self, Error> {
        let known = |id: &i32| (0..Vocabulary::SIZE as i32).contains(id);
        if !(1..=ChunkRows::SIZE).contains(&tokens.len()) || !tokens.iter().all(known) {
            return Err(Error::InvalidInput(format!(
                "H3 text requires 1..={} tokens in its vocabulary",
                ChunkRows::SIZE
            )));
        }
        let mut image = vec![0; Self::BYTES];
        let blocks = tokens.len().div_ceil(KeyPanel::SIZE) as i32;
        image[..WORD].copy_from_slice(&blocks.to_le_bytes());
        for (word, id) in image[IDS..].chunks_exact_mut(WORD).zip(tokens) {
            word.copy_from_slice(&id.to_le_bytes());
        }
        Ok(Self(image))
    }

    /// Copies the prompt to every chip.
    pub(super) async fn upload(self, device: &mut Device) -> Result<Tokens, Error> {
        let image = HostBuffer::from_vec(self.0.repeat(Chips::SIZE));
        let storage = image.to_hbm(&mut device.pdma).await?;
        Ok(Tokens {
            blocks: storage.alias(..WORD)?.try_into()?,
            ids: storage.alias(IDS..Self::BYTES)?.try_into()?,
        })
    }
}

/// The low and high rotations of every row by base `theta`, as the kernels' `Rotation` holds them.
pub(super) fn rotation(theta: f32) -> [HostTensor<bf16, m![ChunkRows, Head]>; 2] {
    let pairs = PairFrequencies::<Head>::rounded(theta);
    let rows: Vec<_> = (0..ChunkRows::SIZE)
        .map(|row| turns(pairs.pairs(), row))
        .collect();
    [0, 1].map(|half| HostTensor::from_vec(rows.iter().flat_map(|row| row[half].iter().copied())))
}

/// The additive mask of the diagonal key panel: a row sees the keys up to its own.
pub(super) fn mask() -> HostTensor<f32, MaskRows> {
    HostTensor::from_vec((0..KeyPanel::SIZE * KeyPanel::SIZE).map(|at| {
        match at % KeyPanel::SIZE <= at / KeyPanel::SIZE {
            true => 0.0,
            false => f32::NEG_INFINITY,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt's panels round up, and its IDs keep their order before the zeros.
    #[test]
    fn encodes_panel_count_and_token_order() {
        for (rows, panels) in [(1, 1), (128, 1), (129, 2), (ChunkRows::SIZE, 16)] {
            let tokens: Vec<i32> = (1..=rows as i32).collect();
            let image = Image::new(&tokens).unwrap();
            let words: Vec<_> = (image.0.chunks_exact(WORD))
                .map(|word| i32::from_le_bytes(word.try_into().unwrap()))
                .collect();
            assert_eq!(words[0], panels);
            let mut expected = tokens;
            expected.resize(ChunkRows::SIZE, 0);
            assert_eq!(words[IDS / WORD..], expected);
        }
    }

    /// Only a prompt the compiled rows hold, of IDs in the vocabulary, is packed.
    #[test]
    fn refuses_tokens_before_device_allocation() {
        let last = Vocabulary::SIZE as i32 - 1;
        for tokens in [vec![0], vec![last; ChunkRows::SIZE]] {
            assert!(Image::new(&tokens).is_ok());
        }
        for tokens in [
            vec![],
            vec![-1],
            vec![last + 1],
            vec![0; ChunkRows::SIZE + 1],
        ] {
            let error = Image::new(&tokens).err().expect("invalid text accepted");
            assert!(matches!(error, Error::InvalidInput(_)), "{error:?}");
        }
    }
}
