//! Where the text, audio and video rows of one request lie on the four chips.
//!
//! Each chip holds a part: a run of every modality's rows, padded to a length the parts share, then
//! guard rows up to a whole projection block. Padding holds no token and so no position.
//! Consumers must initialize computed padding before reading it.

pub(super) mod positions;

use crate::Error;
pub(super) use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::{
    AUDIO_ROWS, DEFAULT_MAX_TEXT, PARTS, VIDEO_ROWS,
};
use furiosa_opt_kernels::tensor::live::Rows;
use furiosa_opt_std::prelude::AxisName;
use std::ops::Range;

/// Joined text, audio and video rows of one chip: the gather's short first tile and ten more.
pub(super) type JointRows = Rows<{ ROW_BLOCK + 10 * 1024 }>;
pub(super) type TextRows = Rows<512>;
pub(super) type AudioRows = Rows<128>;
pub(super) type VideoRows = Rows<9344>;

const TEXT_STRIP: usize = 16;
const ROW_BLOCK: usize = 256;

pub(super) const AUDIO_TOKENS: usize = 414;
pub(super) const VIDEO_TOKENS: usize = 37_296;

const _: () = {
    let longest = Packing {
        text_tokens: DEFAULT_MAX_TEXT,
    };
    assert!(longest.text_rows() <= TextRows::SIZE && longest.work_rows() <= JointRows::SIZE);
    assert!(AUDIO_ROWS <= AudioRows::SIZE && VIDEO_ROWS <= VideoRows::SIZE);
    assert!(AUDIO_TOKENS <= PARTS * AUDIO_ROWS && VIDEO_TOKENS <= PARTS * VIDEO_ROWS);
};

/// The packing of a request, which its prompt's length alone decides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Packing {
    text_tokens: usize,
}

impl Packing {
    /// That of a prompt of `text_tokens`; refuses an empty one and one past the compiled rows.
    pub(super) fn new(text_tokens: usize) -> Result<Self, Error> {
        if !(1..=DEFAULT_MAX_TEXT).contains(&text_tokens) {
            return Err(Error::InvalidInput(format!(
                "text_tokens: {text_tokens} is outside 1..={DEFAULT_MAX_TEXT}"
            )));
        }
        Ok(Self { text_tokens })
    }

    pub(super) const fn text_tokens(&self) -> usize {
        self.text_tokens
    }

    /// Text rows of one part, with their strip padding.
    pub(super) const fn text_rows(&self) -> usize {
        self.text_tokens.div_ceil(PARTS * TEXT_STRIP) * TEXT_STRIP
    }

    /// Text and media rows of one part, before block padding.
    pub(super) const fn packed_rows(&self) -> usize {
        self.text_rows() + AUDIO_ROWS + VIDEO_ROWS
    }

    /// Computed rows of one part, in whole projection blocks.
    pub(super) const fn work_rows(&self) -> usize {
        self.packed_rows().next_multiple_of(ROW_BLOCK)
    }

    /// Tokens of every modality, each of which has a position and is a visible key.
    pub(super) const fn key_count(&self) -> usize {
        self.text_tokens + AUDIO_TOKENS + VIDEO_TOKENS
    }

    /// The words of a `RowInputs`: the text, audio and video rows of a part copied whole to where
    /// they lie in it. A source holds its padding too, and the join clears the guard after them.
    pub(super) fn counts(&self) -> [i32; 10] {
        let [text, audio, video] = self.spans().map(|(rows, _)| rows);
        // The compiled rows bound every count, so each fits I32.
        [
            0,
            0,
            0,
            text.len(),
            audio.len(),
            video.len(),
            text.start,
            audio.start,
            video.start,
            self.work_rows(),
        ]
        .map(|count| count as i32)
    }

    /// The token at `row` of `part`, counted in text, audio and video order as their positions are;
    /// none for a row of padding.
    pub(super) fn token(&self, part: usize, row: usize) -> Option<usize> {
        let (rows, tokens) = (self.spans().into_iter()).find(|(rows, _)| rows.contains(&row))?;
        let token = tokens.start + part * rows.len() + row - rows.start;
        tokens.contains(&token).then_some(token)
    }

    /// The rows that text, audio and video each take in every part, and their tokens.
    fn spans(&self) -> [(Range<usize>, Range<usize>); 3] {
        let (text, audio) = (self.text_rows(), self.text_rows() + AUDIO_ROWS);
        let media = self.text_tokens + AUDIO_TOKENS;
        [
            (0..text, 0..self.text_tokens),
            (text..audio, self.text_tokens..media),
            (audio..self.packed_rows(), media..self.key_count()),
        ]
    }
}

/// Splits the `width` values of each token of `source` into parts of `rows` rows, each at the front
/// of its `R` rows of `parts`; the rest of those are zeros.
pub(super) fn split<R: AxisName>(source: &[f32], rows: usize, width: usize, parts: &mut [f32]) {
    parts.fill(0.0);
    let parts = parts.chunks_exact_mut(R::SIZE * width);
    for (part, source) in parts.zip(source.chunks(rows * width)) {
        part[..source.len()].copy_from_slice(source);
    }
}

/// The values of the `tokens` tokens that [`split`] laid out in `parts`.
pub(super) fn gather<R: AxisName>(
    parts: &[f32],
    rows: usize,
    width: usize,
    tokens: usize,
) -> Vec<f32> {
    let parts = parts.chunks_exact(R::SIZE * width);
    let values = parts.flat_map(|part| &part[..rows * width]);
    values.take(tokens * width).copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tokens lie part by part in text, audio and video order.
    #[test]
    fn places_the_tokens_of_a_77_token_prompt() {
        let packing = Packing::new(77).unwrap();
        for (part, row, token) in [(2, 12, 76), (3, 109, 490), (0, 144, 491), (3, 9455, 37786)] {
            assert_eq!(packing.token(part, row), Some(token));
        }
        for (rows, valid) in [
            (0..32, [32, 32, 13, 0]),
            (32..144, [112, 112, 112, 78]),
            (144..9472, [9328, 9328, 9328, 9312]),
        ] {
            let held = |part| {
                (rows.clone())
                    .filter(|&row| packing.token(part, row).is_some())
                    .count()
            };
            assert_eq!([0, 1, 2, 3].map(held), valid);
        }
    }

    /// Computed rows grow with the prompt by whole blocks.
    #[test]
    fn rounds_rows_to_strips_and_blocks() {
        for (tokens, text, packed, work, keys) in [
            (1, 16, 9456, 9472, 37711),
            (63, 16, 9456, 9472, 37773),
            (64, 16, 9456, 9472, 37774),
            (65, 32, 9472, 9472, 37775),
            (127, 32, 9472, 9472, 37837),
            (128, 32, 9472, 9472, 37838),
            (129, 48, 9488, 9728, 37839),
            (1152, 288, 9728, 9728, 38862),
            (1153, 304, 9744, 9984, 38863),
            (2048, 512, 9952, 9984, 39758),
        ] {
            let packing = Packing::new(tokens).unwrap();
            assert_eq!(
                (
                    packing.text_rows(),
                    packing.packed_rows(),
                    packing.work_rows(),
                    packing.key_count()
                ),
                (text, packed, work, keys)
            );
        }
    }

    /// The kernels read three first rows, three counts and three destinations, then the work.
    #[test]
    fn lists_the_copies_in_the_order_a_launch_reads_them() {
        for (tokens, counts) in [
            (1, [0, 0, 0, 16, 112, 9328, 0, 16, 128, 9472]),
            (129, [0, 0, 0, 48, 112, 9328, 0, 48, 160, 9728]),
            (2048, [0, 0, 0, 512, 112, 9328, 0, 512, 624, 9984]),
        ] {
            assert_eq!(Packing::new(tokens).unwrap().counts(), counts);
        }
    }

    /// Every token has one row, and no padding, guard or unused row has a token.
    #[test]
    fn gives_every_token_one_row() {
        for text in [1, 64, 65, 77, 128, 129, 2048] {
            let packing = Packing::new(text).unwrap();
            let rows = (0..PARTS).flat_map(|part| (0..JointRows::SIZE).map(move |row| (part, row)));
            let mut tokens: Vec<_> = rows
                .filter_map(|(part, row)| packing.token(part, row))
                .collect();
            tokens.sort_unstable();
            assert!(tokens.into_iter().eq(0..text + 414 + 37296));
        }
    }

    /// An empty prompt and one past the compiled rows are refused.
    #[test]
    fn refuses_prompts_the_rows_do_not_hold() {
        for tokens in [0, 2049, usize::MAX] {
            let error = Packing::new(tokens).unwrap_err();
            assert!(matches!(error, Error::InvalidInput(_)), "{error:?}");
            assert!(error.to_string().contains("text_tokens"));
        }
    }

    /// Media lie in the rows their positions do, zeros between, and gather back unchanged.
    #[test]
    fn round_trips_media() {
        let width = 2;
        let audio: Vec<f32> = (0..AUDIO_TOKENS * width).map(|v| v as f32 + 1.0).collect();
        let mut parts = vec![99.0; PARTS * AudioRows::SIZE * width];
        split::<AudioRows>(&audio, AUDIO_ROWS, width, &mut parts);
        let packing = Packing::new(5).unwrap();
        for (at, values) in parts.chunks_exact(width).enumerate() {
            let (part, row) = (at / AudioRows::SIZE, at % AudioRows::SIZE);
            let token = match row < AUDIO_ROWS {
                true => packing.token(part, packing.text_rows() + row),
                false => None,
            };
            let expected = token.map_or(&[0.0; 2][..], |token| &audio[(token - 5) * width..][..2]);
            assert_eq!(values, expected);
        }
        let gathered = gather::<AudioRows>(&parts, AUDIO_ROWS, width, AUDIO_TOKENS);
        assert_eq!(gathered, audio);
    }
}
