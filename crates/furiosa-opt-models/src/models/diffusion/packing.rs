//! Checked host geometry for one packed text/audio/video request on four parts.
//!
//! Allocation strides, computed rows, and valid tokens are separate. Local buffers and gathered
//! parts retain the allocation stride; compact projection writes computed parts at the
//! runtime work stride. This descriptor specifies addresses, not a kernel or exchange dispatch.
//! Padding has no semantic position. Consumers must initialize computed padding before reading it.

mod layout;
pub(super) mod positions;

use crate::Error;
use furiosa_opt_kernels::models::diffusion::minimax_h3::RowLayout;
pub(super) use furiosa_opt_kernels::models::diffusion::minimax_h3::geometry::{
    AUDIO_ROWS, DEFAULT_MAX_TEXT, PARTS, VIDEO_ROWS,
};
use furiosa_opt_kernels::tensor::live::Rows;
use furiosa_opt_std::prelude::AxisName;
use std::ops::Range;

/// Joined text, audio and video rows of one chip.
pub(super) type JointRows = Rows<{ DEFAULT_GATHER_ROWS }>;
pub(super) type TextRows = Rows<512>;
pub(super) type AudioRows = Rows<128>;
pub(super) type VideoRows = Rows<9344>;

const TEXT_STRIP: usize = 16;
const ROW_BLOCK: usize = 256;

/// Checked runtime work within one capacity; valid text is counted before any padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Packing {
    capacity: Capacity,
    text_tokens: usize,
    text_rows: usize,
    packed_rows: usize,
    work_rows: usize,
    key_count: usize,
}

impl Packing {
    pub(super) fn capacity(&self) -> Capacity {
        self.capacity
    }

    pub(super) fn text_tokens(&self) -> usize {
        self.text_tokens
    }

    /// Text rows of one part, with their strip padding.
    pub(super) fn text_rows(&self) -> usize {
        self.text_rows
    }

    /// Text and media rows of one part, before block padding.
    pub(super) fn packed_rows(&self) -> usize {
        self.packed_rows
    }

    /// Computed rows of one part, in whole projection blocks.
    pub(super) fn work_rows(&self) -> usize {
        self.work_rows
    }

    /// Pack prepared per-chip text and media rows into the same allocation used by the blocks.
    /// Sources must initialize each padded modality span, including text padding after its valid
    /// tokens. Join clears the final work guard; The heads extract the same media spans for the heads.
    pub(super) fn row_layout<R: AxisName, T: AxisName, A: AxisName, V: AxisName>(
        &self,
    ) -> Result<RowLayout<R, T, A, V>, Error> {
        let spans = [Modality::Text, Modality::Audio, Modality::Video]
            .map(|modality| self.coordinates(modality).0);
        Ok(RowLayout::try_new(
            std::array::from_fn(|i| 0..spans[i].rows),
            std::array::from_fn(|i| (0..spans[i].rows, spans[i].start)),
            self.work_rows,
        )?)
    }

    /// Joined rows written by compact projection, including finite computed padding.
    #[cfg(test)]
    fn query_rows(&self) -> usize {
        PARTS * self.work_rows
    }

    /// Visible keys only after K/V are packed in video/audio/text order.
    pub(super) fn key_count(&self) -> usize {
        self.key_count
    }

    pub(super) fn part(&self, index: usize) -> Option<Part<'_>> {
        (index < PARTS).then_some(Part {
            packing: self,
            index,
        })
    }

    /// The token at a local row, or none for modality padding, guard rows, or invalid coordinates.
    pub(super) fn token(&self, part: usize, local_row: usize) -> Option<Token> {
        let part = self.part(part)?;
        for modality in [Modality::Text, Modality::Audio, Modality::Video] {
            let span = part.span(modality);
            if span.valid_rows().contains(&local_row) {
                let row = part.index * span.rows + local_row - span.start;
                return self.locate(modality, row);
            }
        }
        None
    }

    /// Locate a valid semantic token. All address arithmetic is bounded by the checked capacity.
    pub(super) fn locate(&self, modality: Modality, row: usize) -> Option<Token> {
        let (span, upstream_start) = self.coordinates(modality);
        if row >= span.valid {
            return None;
        }
        let part = row / span.rows;
        let local_row = span.start + row % span.rows;
        Some(Token {
            modality_row: row,
            part,
            local_row,
            upstream_row: upstream_start + row,
            query_row: part * self.work_rows + local_row,
        })
    }

    /// Where a modality's rows lie in the first part, all its valid ones counted there, and the first
    /// of their supplied positions: one source of both for forward and reverse lookups.
    fn coordinates(&self, modality: Modality) -> (Span, usize) {
        let (start, rows, valid, upstream_start) = match modality {
            Modality::Text => (0, self.text_rows, self.text_tokens, 0),
            Modality::Audio => (self.text_rows, AUDIO_ROWS, AUDIO_TOKENS, self.text_tokens),
            Modality::Video => (
                self.text_rows + AUDIO_ROWS,
                VIDEO_ROWS,
                VIDEO_TOKENS,
                self.text_tokens + AUDIO_TOKENS,
            ),
        };
        (Span { start, rows, valid }, upstream_start)
    }

    /// The text, the packed and the computed rows of a part that `text_tokens` take.
    fn rows(text_tokens: usize) -> Result<[usize; 3], Error> {
        let text = multiply(
            text_tokens.div_ceil(PARTS * TEXT_STRIP),
            TEXT_STRIP,
            "working text rows per part",
        )?;
        let packed = add(text, AUDIO_ROWS + VIDEO_ROWS, "packed rows per part")?;
        Ok([
            text,
            packed,
            round_up(packed, ROW_BLOCK, "computed rows per part")?,
        ])
    }
}

/// One compiled allocation's row limits. A larger text limit changes geometry, not model choice.
/// These host bounds do not establish executable kernel support for every configured limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Capacity {
    max_text: usize,
    gather_rows: usize,
    gathered_rows: usize,
}

impl Capacity {
    /// Derive the smallest allocation holding a 256-row first gather and 1024-row bodies.
    #[cfg(test)]
    pub(super) fn new(max_text: usize) -> Result<Self, Error> {
        Self::checked(max_text, None)
    }

    /// Check a caller's compiled per-part allocation against its maximum text limit and gather
    /// equation. The allocation may exceed the minimum, but may not truncate computed rows.
    #[cfg(test)]
    pub(super) fn with_gather_rows(max_text: usize, gather_rows: usize) -> Result<Self, Error> {
        Self::checked(max_text, Some(gather_rows))
    }

    pub(super) fn check_rows<R: AxisName>(&self) -> Result<(), Error> {
        if R::SIZE != self.gather_rows {
            return Err(Error::InvalidInput(format!(
                "compiled allocation {} differs from packing allocation {}",
                R::SIZE,
                self.gather_rows
            )));
        }
        Ok(())
    }

    pub(super) fn max_text(&self) -> usize {
        self.max_text
    }

    /// Allocation envelope used for joined QKV/query tensors. Only a request's computed prefix
    /// is initialized by compact stores; allocation capacity is not an active row count.
    pub(super) fn query_capacity(&self) -> usize {
        self.gathered_rows
    }

    /// Reject empty or over-capacity requests before deriving any row addresses.
    pub(super) fn pack(&self, text_tokens: usize) -> Result<Packing, Error> {
        if text_tokens == 0 || text_tokens > self.max_text {
            return Err(Error::InvalidInput(format!(
                "text_tokens: {text_tokens} is outside 1..={}",
                self.max_text
            )));
        }
        let [text_rows, packed_rows, work_rows] = Packing::rows(text_tokens)?;
        Ok(Packing {
            capacity: *self,
            text_tokens,
            text_rows,
            packed_rows,
            work_rows,
            key_count: add(MEDIA_TOKENS, text_tokens, "valid key count")?,
        })
    }

    fn checked(max_text: usize, gather_rows: Option<usize>) -> Result<Self, Error> {
        if max_text == 0 {
            return Err(Error::InvalidInput(
                "max_text: must be greater than zero".into(),
            ));
        }
        add(MEDIA_TOKENS, max_text, "maximum valid key count")?;
        let [_, _, max_rows] = Packing::rows(max_text)?;
        let bodies = round_up(max_rows - GATHER_HEAD, GATHER_BODY, "gather bodies")?;
        let minimum = add(GATHER_HEAD, bodies, "gather allocation rows")?;
        let gather_rows = gather_rows.unwrap_or(minimum);
        if gather_rows < max_rows {
            return Err(Error::InvalidInput(format!(
                "gather_rows: {gather_rows} cannot hold {} computed rows per part",
                max_rows
            )));
        }
        if !(gather_rows - GATHER_HEAD).is_multiple_of(GATHER_BODY) {
            return Err(Error::InvalidInput(format!(
                "gather_rows: {gather_rows} must be {GATHER_HEAD} + n * {GATHER_BODY}"
            )));
        }
        Ok(Self {
            max_text,
            gather_rows,
            gathered_rows: multiply(PARTS, gather_rows, "gathered allocation rows")?,
        })
    }
}

impl Default for Capacity {
    fn default() -> Self {
        Self::checked(DEFAULT_MAX_TEXT, Some(DEFAULT_GATHER_ROWS))
            .expect("the default packing capacity has bounded geometry")
    }
}

/// Semantic modality, independent of its physical or attention-key ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Modality {
    Text,
    Audio,
    Video,
}

/// One part's layout, derived from its request packing rather than a second inventory of its rows.
#[derive(Clone, Copy, Debug)]
pub(super) struct Part<'a> {
    packing: &'a Packing,
    index: usize,
}

impl Part<'_> {
    pub(super) fn span(&self, modality: Modality) -> Span {
        let (span, _) = self.packing.coordinates(modality);
        let before = self.index * span.rows;
        Span {
            valid: span.valid.saturating_sub(before).min(span.rows),
            ..span
        }
    }
}

/// A modality's local storage interval with a valid prefix; padding is not a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Span {
    start: usize,
    rows: usize,
    valid: usize,
}

impl Span {
    pub(super) fn rows(&self) -> Range<usize> {
        self.start..self.start + self.rows
    }

    pub(super) fn valid_rows(&self) -> Range<usize> {
        self.start..self.start + self.valid
    }
}

/// One valid token's source position and compact query address.
/// `upstream_row` indexes supplied positions in text/audio/video order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Token {
    modality_row: usize,
    part: usize,
    local_row: usize,
    upstream_row: usize,
    query_row: usize,
}

impl Token {
    pub(super) fn modality_row(&self) -> usize {
        self.modality_row
    }

    pub(super) fn part(&self) -> usize {
        self.part
    }

    pub(super) fn local_row(&self) -> usize {
        self.local_row
    }

    pub(super) fn upstream_row(&self) -> usize {
        self.upstream_row
    }

    /// Destination row once compact projection stores have established the packed work order.
    pub(super) fn query_row(&self) -> usize {
        self.query_row
    }
}

pub(super) const GATHER_HEAD: usize = ROW_BLOCK;
pub(super) const GATHER_BODY: usize = 1024;
/// Compiled maximum-text profile: one short first tile, then ten body tiles.
pub(super) const DEFAULT_GATHER_TILES: usize = 11;
/// Per-part allocation shared by the default packing, gather and engine row axis.
pub(super) const DEFAULT_GATHER_ROWS: usize =
    GATHER_HEAD + (DEFAULT_GATHER_TILES - 1) * GATHER_BODY;
pub(super) const AUDIO_TOKENS: usize = 414;
pub(super) const VIDEO_TOKENS: usize = 37_296;

const MEDIA_TOKENS: usize = AUDIO_TOKENS + VIDEO_TOKENS;

fn add(left: usize, right: usize, field: &str) -> Result<usize, Error> {
    left.checked_add(right)
        .ok_or_else(|| Error::invalid(format!("{field}: overflows usize")))
}

fn multiply(left: usize, right: usize, field: &str) -> Result<usize, Error> {
    left.checked_mul(right)
        .ok_or_else(|| Error::invalid(format!("{field}: overflows usize")))
}

fn round_up(rows: usize, alignment: usize, field: &str) -> Result<usize, Error> {
    multiply(rows.div_ceil(alignment), alignment, field)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn matches_the_77_token_row_order_and_distinguishes_storage_from_work() {
        let capacity = Capacity::default();
        let packing = capacity.pack(77).unwrap();
        assert_eq!(capacity.query_capacity(), 41984);
        assert_eq!(
            (
                packing.text_rows(),
                packing.packed_rows(),
                packing.work_rows(),
                packing.query_rows(),
                packing.key_count()
            ),
            (32, 9472, 9472, 37888, 37787)
        );
        assert_eq!(
            [0, 1, 2, 3].map(|part| packing
                .part(part)
                .unwrap()
                .span(Modality::Text)
                .valid_rows()
                .len()),
            [32, 32, 13, 0]
        );
        assert_eq!(
            [0, 1, 2, 3].map(|part| packing
                .part(part)
                .unwrap()
                .span(Modality::Audio)
                .valid_rows()
                .len()),
            [112, 112, 112, 78]
        );
        assert_eq!(
            [0, 1, 2, 3].map(|part| packing
                .part(part)
                .unwrap()
                .span(Modality::Video)
                .valid_rows()
                .len()),
            [9328, 9328, 9328, 9312]
        );
        // Explicit upstream/media-order anchors, independent of the inverse lookup.
        for (modality, row, part, local, upstream, query) in [
            (Modality::Text, 76, 2, 12, 76, 18956),
            (Modality::Audio, 413, 3, 109, 490, 28525),
            (Modality::Video, 0, 0, 144, 491, 144),
            (Modality::Video, 37295, 3, 9455, 37786, 37871),
        ] {
            let token = packing.locate(modality, row).unwrap();
            assert_eq!(
                (
                    token.part(),
                    token.local_row(),
                    token.upstream_row(),
                    token.query_row()
                ),
                (part, local, upstream, query)
            );
        }
    }

    #[test]
    fn request_boundaries_select_work_extents_without_a_bucket_enum() {
        let capacity = Capacity::default();
        for (tokens, text, packed, work, queries, keys) in [
            (1, 16, 9456, 9472, 37888, 37711),
            (63, 16, 9456, 9472, 37888, 37773),
            (64, 16, 9456, 9472, 37888, 37774),
            (65, 32, 9472, 9472, 37888, 37775),
            (127, 32, 9472, 9472, 37888, 37837),
            (128, 32, 9472, 9472, 37888, 37838),
            (129, 48, 9488, 9728, 38912, 37839),
            (1152, 288, 9728, 9728, 38912, 38862),
            (1153, 304, 9744, 9984, 39936, 38863),
            (2048, 512, 9952, 9984, 39936, 39758),
        ] {
            let packing = capacity.pack(tokens).unwrap();
            assert_eq!(
                (
                    packing.text_rows(),
                    packing.packed_rows(),
                    packing.work_rows(),
                    packing.query_rows(),
                    packing.key_count()
                ),
                (text, packed, work, queries, keys)
            );
        }
        let extents: BTreeSet<_> = (1..=2048)
            .map(|tokens| capacity.pack(tokens).unwrap().work_rows())
            .collect();
        assert_eq!(extents, BTreeSet::from([9472, 9728, 9984]));
    }

    #[test]
    fn all_valid_tokens_have_unique_source_and_query_addresses() {
        let capacity = Capacity::default();
        for text in [1, 64, 65, 77, 128, 129, 2048] {
            let packing = capacity.pack(text).unwrap();
            let (mut source, mut queries) = (BTreeSet::new(), BTreeSet::new());
            for part in 0..4 {
                for row in 0..packing.work_rows() {
                    if let Some(token) = packing.token(part, row) {
                        assert!(source.insert(token.upstream_row()));
                        assert!(queries.insert(token.query_row()));
                        assert!(token.query_row() < packing.query_rows());
                    }
                }
            }
            assert!(source.into_iter().eq(0..text + 414 + 37296));
            assert_eq!(queries.len(), text + 414 + 37296);
        }
    }

    #[test]
    fn guard_padding_and_capacity_tail_never_acquire_semantic_positions() {
        let packing = Capacity::default().pack(129).unwrap();
        assert!(packing.token(3, 0).is_none()); // This part has no text tokens.
        assert!(packing.token(3, 48 + 78).is_none()); // Last-part audio padding.
        for row in 9472..10496 {
            assert!(packing.token(3, row).is_none());
        }
        assert!(packing.part(4).is_none());
        assert!(packing.token(usize::MAX, usize::MAX).is_none());
        assert!(packing.locate(Modality::Text, 129).is_none());
        assert!(packing.locate(Modality::Audio, 414).is_none());
        assert!(packing.locate(Modality::Video, 37296).is_none());
    }

    #[test]
    fn capacity_is_configurable_and_allocation_geometry_is_checked() {
        let capacity = Capacity::new(513).unwrap();
        assert_eq!(capacity.pack(513).unwrap().text_rows(), 144);
        assert!(capacity.pack(514).is_err());
        let larger = Capacity::with_gather_rows(513, 11520).unwrap();
        assert_eq!(
            larger.pack(513).unwrap().key_count(),
            capacity.pack(513).unwrap().key_count()
        );
        let beyond_default = Capacity::new(4096).unwrap();
        assert_eq!(beyond_default.pack(4096).unwrap().query_rows(), 41984);
        for rows in [0, 9472, 9952, 9984, 10495] {
            assert!(matches!(
                Capacity::with_gather_rows(2048, rows),
                Err(Error::InvalidInput(_))
            ));
        }
    }

    #[test]
    fn refuses_invalid_lengths_and_row_arithmetic_overflow() {
        assert!(matches!(Capacity::new(0), Err(Error::InvalidInput(_))));
        for tokens in [0, 2049, usize::MAX] {
            let error = Capacity::default().pack(tokens).unwrap_err();
            assert!(matches!(error, Error::InvalidInput(_)), "{error:?}");
            assert!(error.to_string().contains("text_tokens"));
        }
        for max_text in [usize::MAX, usize::MAX - 37710] {
            let error = Capacity::new(max_text).unwrap_err();
            assert!(error.to_string().contains("overflows usize"), "{error}");
        }
        let huge_gather = usize::MAX / GATHER_BODY * GATHER_BODY + GATHER_HEAD;
        let error = Capacity::with_gather_rows(2048, huge_gather).unwrap_err();
        assert!(error.to_string().contains("overflows usize"), "{error}");
    }
}
