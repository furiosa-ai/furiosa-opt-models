//! Checked host geometry for one packed text/audio/video request on four parts.
//!
//! Allocation strides, computed rows, and valid tokens are separate. Local buffers and gathered
//! parts retain the allocation stride; compact projection writes computed parts at the
//! runtime work stride. This descriptor specifies addresses, not a kernel or exchange dispatch.
//! Padding has no semantic position. Consumers must initialize computed padding before reading it.

use crate::Error;
use crate::ops::index::packed::{RowPlan, SpanPlan};
use crate::tensor::live::{Live, Rows};
use furiosa_opt_std::prelude::AxisName;
use std::ops::Range;

pub use geometry::{AUDIO_ROWS, DEFAULT_MAX_TEXT, PARTS, ROW_BLOCK, TEXT_STRIP, VIDEO_ROWS};
pub(crate) use geometry::{FIRST_TRANSFER, LAST_TRANSFER};

mod geometry;

/// Modulation table rows for H3's text, audio and video spans.
pub(super) const TABLE_ROWS: [usize; 3] = [1, 5, 0];

/// Checked runtime work within one capacity; valid text is counted before any padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packing {
    capacity: Capacity,
    text_tokens: usize,
    work: Work,
    query_rows: usize,
    key_count: usize,
}

impl Packing {
    pub fn capacity(&self) -> Capacity {
        self.capacity
    }

    pub fn text_tokens(&self) -> usize {
        self.text_tokens
    }

    /// Text rows of one part, with their strip padding.
    pub fn text_rows(&self) -> usize {
        self.work.text
    }

    /// Text and media rows of one part, before block padding.
    pub fn packed_rows(&self) -> usize {
        self.work.packed
    }

    /// Computed rows of one part, in whole projection blocks.
    pub fn work_rows(&self) -> usize {
        self.work.computed
    }

    /// Runtime modulation work for one local residual allocation. Refuse an envelope from a
    /// different compiled capacity before it can change the gather stride or allocation tail.
    pub fn span_layout<R: AxisName>(&self) -> Result<SpanPlan<R, TEXT_STRIP, TABLE_ROWS>, Error> {
        self.capacity.check_rows::<R>()?;
        self.spans()
    }

    pub(super) fn spans<R: AxisName>(&self) -> Result<SpanPlan<R, TEXT_STRIP, TABLE_ROWS>, Error> {
        SpanPlan::try_packed([self.work.text, AUDIO_ROWS, VIDEO_ROWS], self.work.computed)
    }

    /// Projection/FFN work for the same local allocation and interval as [`Self::span_layout`].
    /// Derive both from this request before upload; neither text length nor allocation capacity
    /// is a projection block count. No rounding occurs at this boundary.
    pub fn block_prefix<R: AxisName>(&self) -> Result<Live<(), R, Rows<ROW_BLOCK>>, Error> {
        self.capacity.check_rows::<R>()?;
        Live::try_blocks(self.work.computed).ok_or_else(|| {
            Error::invalid("block_prefix: work must consist of whole projection blocks")
        })
    }

    /// Pack prepared per-chip text and media rows into the same allocation used by the blocks.
    /// Sources must initialize each padded modality span, including text padding after its valid
    /// tokens. Join clears the final work guard; The heads extract the same media spans for the heads.
    pub(super) fn row_layout<R: AxisName, T: AxisName, A: AxisName, V: AxisName>(
        &self,
    ) -> Result<RowPlan<R, T, A, V>, Error> {
        let spans = [Modality::Text, Modality::Audio, Modality::Video]
            .map(|modality| self.coordinates(modality));
        RowPlan::try_new(
            std::array::from_fn(|i| 0..spans[i].stride),
            std::array::from_fn(|i| (0..spans[i].stride, spans[i].local_start)),
            self.work.computed,
        )
    }

    /// Joined rows written by compact projection, including finite computed padding.
    pub fn query_rows(&self) -> usize {
        self.query_rows
    }

    /// Visible keys only after K/V are packed in video/audio/text order.
    pub fn key_count(&self) -> usize {
        self.key_count
    }

    /// Valid-only transfers in video/audio/text order. Source rows use the compact projection's
    /// runtime part stride; destination rows form a contiguous prefix without modality padding.
    /// The remaining key allocation must be initialized separately before attention reads it.
    pub fn key_runs(&self) -> impl Iterator<Item = KeyRun> + '_ {
        [Modality::Video, Modality::Audio, Modality::Text]
            .into_iter()
            .flat_map(move |modality| {
                let coordinates = self.coordinates(modality);
                (0..PARTS).filter_map(move |part| {
                    let valid = coordinates
                        .valid
                        .saturating_sub(part * coordinates.stride)
                        .min(coordinates.stride);
                    if valid == 0 {
                        return None;
                    }
                    let source = part * self.work.computed + coordinates.local_start;
                    let destination = coordinates.key_start + part * coordinates.stride;
                    Some(KeyRun {
                        source: source..source + valid,
                        destination: destination..destination + valid,
                    })
                })
            })
    }

    pub fn part(&self, index: usize) -> Option<Part<'_>> {
        (index < PARTS).then_some(Part {
            packing: self,
            index,
        })
    }

    /// The token at a local row, or none for modality padding, guard rows, or invalid coordinates.
    pub fn token(&self, part: usize, local_row: usize) -> Option<Token> {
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
    pub fn locate(&self, modality: Modality, row: usize) -> Option<Token> {
        let coordinates = self.coordinates(modality);
        if row >= coordinates.valid {
            return None;
        }
        let part = row / coordinates.stride;
        let local_row = coordinates.local_start + row % coordinates.stride;
        Some(Token {
            modality_row: row,
            part,
            local_row,
            upstream_row: coordinates.upstream_start + row,
            query_row: part * self.work.computed + local_row,
        })
    }

    fn coordinates(&self, modality: Modality) -> Coordinates {
        match modality {
            Modality::Text => Coordinates {
                valid: self.text_tokens,
                stride: self.work.text,
                local_start: 0,
                upstream_start: 0,
                key_start: MEDIA_TOKENS,
            },
            Modality::Audio => Coordinates {
                valid: AUDIO_TOKENS,
                stride: AUDIO_ROWS,
                local_start: self.work.text,
                upstream_start: self.text_tokens,
                key_start: VIDEO_TOKENS,
            },
            Modality::Video => Coordinates {
                valid: VIDEO_TOKENS,
                stride: VIDEO_ROWS,
                local_start: self.work.text + AUDIO_ROWS,
                upstream_start: self.text_tokens + AUDIO_TOKENS,
                key_start: 0,
            },
        }
    }
}

/// One compiled allocation's row limits. A larger text limit changes geometry, not model choice.
/// These host bounds do not establish executable kernel support for every configured limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capacity {
    max_text: usize,
    gather_rows: usize,
    gathered_rows: usize,
    key_rows: usize,
}

impl Capacity {
    /// Derive the smallest allocation holding a 256-row first gather and 1024-row bodies.
    pub fn new(max_text: usize) -> Result<Self, Error> {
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
            return Err(Error::invalid(format!(
                "compiled allocation {} differs from packing allocation {}",
                R::SIZE,
                self.gather_rows
            )));
        }
        Ok(())
    }

    pub fn max_text(&self) -> usize {
        self.max_text
    }

    /// Allocation envelope used for joined QKV/query tensors. Only a request's computed prefix
    /// is initialized by compact stores; allocation capacity is not an active row count.
    pub fn query_capacity(&self) -> usize {
        self.gathered_rows
    }

    /// K/V allocation extent rounded to whole key spans; visibility uses the request's key count.
    pub fn key_rows(&self) -> usize {
        self.key_rows
    }

    pub fn key_spans(&self) -> usize {
        self.key_rows / KEY_SPAN
    }

    /// Reject empty or over-capacity requests before deriving any row addresses.
    pub fn pack(&self, text_tokens: usize) -> Result<Packing, Error> {
        if text_tokens == 0 || text_tokens > self.max_text {
            return Err(Error::invalid(format!(
                "text_tokens: {text_tokens} is outside 1..={}",
                self.max_text
            )));
        }
        let work = Work::new(text_tokens)?;
        Ok(Packing {
            capacity: *self,
            text_tokens,
            work,
            query_rows: Work::multiply(PARTS, work.computed, "query work rows")?,
            key_count: Work::add(MEDIA_TOKENS, text_tokens, "valid key count")?,
        })
    }

    fn checked(max_text: usize, gather_rows: Option<usize>) -> Result<Self, Error> {
        if max_text == 0 {
            return Err(Error::invalid("max_text: must be greater than zero"));
        }
        let key_count = Work::add(MEDIA_TOKENS, max_text, "maximum valid key count")?;
        let max_work = Work::new(max_text)?;
        let bodies = Work::round_up(
            max_work.computed - GATHER_HEAD,
            GATHER_BODY,
            "gather bodies",
        )?;
        let minimum = Work::add(GATHER_HEAD, bodies, "gather allocation rows")?;
        let gather_rows = gather_rows.unwrap_or(minimum);
        if gather_rows < max_work.computed {
            return Err(Error::invalid(format!(
                "gather_rows: {gather_rows} cannot hold {} computed rows per part",
                max_work.computed
            )));
        }
        if !(gather_rows - GATHER_HEAD).is_multiple_of(GATHER_BODY) {
            return Err(Error::invalid(format!(
                "gather_rows: {gather_rows} must be {GATHER_HEAD} + n * {GATHER_BODY}"
            )));
        }
        Ok(Self {
            max_text,
            gather_rows,
            gathered_rows: Work::multiply(PARTS, gather_rows, "gathered allocation rows")?,
            key_rows: Work::round_up(key_count, KEY_SPAN, "key capacity")?,
        })
    }
}

impl Default for Capacity {
    fn default() -> Self {
        Self::checked(DEFAULT_MAX_TEXT, Some(DEFAULT_GATHER_ROWS))
            .expect("the default packing capacity has bounded geometry")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Work {
    text: usize,
    packed: usize,
    computed: usize,
}

impl Work {
    fn new(text_tokens: usize) -> Result<Self, Error> {
        let text = Self::multiply(
            text_tokens.div_ceil(PARTS * TEXT_STRIP),
            TEXT_STRIP,
            "working text rows per part",
        )?;
        let packed = Self::add(text, AUDIO_ROWS + VIDEO_ROWS, "packed rows per part")?;
        Ok(Self {
            text,
            packed,
            computed: Self::round_up(packed, ROW_BLOCK, "computed rows per part")?,
        })
    }

    fn add(left: usize, right: usize, field: &str) -> Result<usize, Error> {
        left.checked_add(right)
            .ok_or_else(|| Error::invalid(format!("{field}: row arithmetic overflows usize")))
    }

    fn multiply(left: usize, right: usize, field: &str) -> Result<usize, Error> {
        left.checked_mul(right)
            .ok_or_else(|| Error::invalid(format!("{field}: row arithmetic overflows usize")))
    }

    fn round_up(rows: usize, alignment: usize, field: &str) -> Result<usize, Error> {
        Self::multiply(rows.div_ceil(alignment), alignment, field)
    }
}

/// One source of modality counts and offsets for both forward and reverse semantic lookups.
struct Coordinates {
    valid: usize,
    stride: usize,
    local_start: usize,
    upstream_start: usize,
    key_start: usize,
}

/// Semantic modality, independent of its physical or attention-key ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modality {
    Text,
    Audio,
    Video,
}

/// One part's layout, derived from its request packing rather than a second inventory of its rows.
#[derive(Clone, Copy, Debug)]
pub struct Part<'a> {
    packing: &'a Packing,
    index: usize,
}

impl Part<'_> {
    pub fn index(&self) -> usize {
        self.index
    }

    pub fn span(&self, modality: Modality) -> Span {
        let coordinates = self.packing.coordinates(modality);
        Span {
            start: coordinates.local_start,
            rows: coordinates.stride,
            valid: coordinates
                .valid
                .saturating_sub(self.index * coordinates.stride)
                .min(coordinates.stride),
        }
    }
}

/// A modality's local storage interval with a valid prefix; padding is not a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    start: usize,
    rows: usize,
    valid: usize,
}

impl Span {
    pub fn rows(&self) -> Range<usize> {
        self.start..self.start + self.rows
    }

    pub fn valid_rows(&self) -> Range<usize> {
        self.start..self.start + self.valid
    }
}

/// One valid token's source position and compact query address.
/// `upstream_row` indexes supplied positions in text/audio/video order. Packed key addresses
/// come from [`Packing::key_runs`]. No rotary coordinates or coefficients are synthesized here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token {
    modality_row: usize,
    part: usize,
    local_row: usize,
    upstream_row: usize,
    query_row: usize,
}

impl Token {
    pub fn modality_row(&self) -> usize {
        self.modality_row
    }

    pub fn part(&self) -> usize {
        self.part
    }

    pub fn local_row(&self) -> usize {
        self.local_row
    }

    pub fn upstream_row(&self) -> usize {
        self.upstream_row
    }

    /// Destination row once compact projection stores have established the packed work order.
    pub fn query_row(&self) -> usize {
        self.query_row
    }
}

/// One contiguous valid run from compact joined Q/K/V rows into the packed key prefix.
/// No modality padding or guard rows belong to either interval.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyRun {
    source: Range<usize>,
    destination: Range<usize>,
}

impl KeyRun {
    /// Rows of the compact joined projection, before key feature/head transposition.
    pub fn source(&self) -> Range<usize> {
        self.source.clone()
    }

    /// Rows of the video/audio/text key prefix, before its unused allocation suffix.
    pub fn destination(&self) -> Range<usize> {
        self.destination.clone()
    }
}

pub const GATHER_HEAD: usize = ROW_BLOCK;
pub const GATHER_BODY: usize = 1024;
/// Compiled maximum-text profile: one short first tile, then ten body tiles.
pub const DEFAULT_GATHER_TILES: usize = 11;
/// Per-part allocation shared by the default packing, gather and engine row axis.
pub const DEFAULT_GATHER_ROWS: usize = GATHER_HEAD + (DEFAULT_GATHER_TILES - 1) * GATHER_BODY;
pub const KEY_SPAN: usize = 2048;
pub const AUDIO_TOKENS: usize = 414;
pub const VIDEO_TOKENS: usize = 37_296;
const MEDIA_TOKENS: usize = AUDIO_TOKENS + VIDEO_TOKENS;

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::ops::attention::full::PackPlan;
    use crate::tensor::live;
    use std::collections::BTreeSet;

    /// A fixture describes the supported layout independently of the packing.
    pub(in super::super) struct RequestRows {
        text_tokens: usize,
        text_rows: usize,
        pub(in super::super) work: usize,
    }

    impl RequestRows {
        pub(in super::super) fn new(text_tokens: usize) -> Self {
            let text_rows = text_tokens.div_ceil(4 * 16) * 16;
            let work = (text_rows + 112 + 9328).next_multiple_of(256);
            Self {
                text_tokens,
                text_rows,
                work,
            }
        }

        pub(in super::super) fn modality(&self, local: usize) -> Option<Modality> {
            if local < self.text_rows {
                Some(Modality::Text)
            } else if local < self.text_rows + 112 {
                Some(Modality::Audio)
            } else if local < self.text_rows + 112 + 9328 {
                Some(Modality::Video)
            } else {
                None
            }
        }

        /// The key order is video, audio, text. Within each stream, consecutive
        /// token ranges occupy successive chips' slots in text/audio/video query order.
        pub(in super::super) fn keys(&self) -> impl Iterator<Item = (Modality, usize, usize)> + '_ {
            [
                (Modality::Video, 37296, 9328, self.text_rows + 112),
                (Modality::Audio, 414, 112, self.text_rows),
                (Modality::Text, self.text_tokens, self.text_rows, 0),
            ]
            .into_iter()
            .flat_map(move |(modality, count, stride, start)| {
                (0..count).map(move |token| {
                    let query = (token / stride) * self.work + start + token % stride;
                    (modality, token, query)
                })
            })
        }
    }

    pub(super) fn key_layout<S: AxisName>(model: Packing) -> PackPlan<live::Rows<41984>, S, 12> {
        assert_eq!(model.capacity().query_capacity(), 41984);
        assert_eq!(model.capacity().key_rows(), S::SIZE * KEY_SPAN);
        let pack = PackPlan::try_from_runs(
            0..model.query_rows(),
            model
                .key_runs()
                .map(|run| (run.source(), run.destination())),
        )
        .unwrap();
        assert_eq!(pack.key_count(), model.key_count());
        pack
    }

    /// A 77-token request splits, pads and addresses its rows as the upstream row order does.
    #[test]
    fn matches_the_77_token_row_order_and_distinguishes_storage_from_work() {
        let capacity = Capacity::default();
        let packing = capacity.pack(77).unwrap();
        assert_eq!(
            (capacity.query_capacity(), capacity.key_rows()),
            (41984, 40960)
        );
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

    /// Row counts match hand-computed ones at each text boundary, and work takes three extents.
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

    /// Every token of the request has exactly one upstream row and one query row.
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

    /// Padding, unused capacity and out-of-range addresses name no token.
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

    /// Modulation spans follow the packing's modalities; another compiled allocation is refused.
    #[test]
    fn modulation_spans_preserve_packing_boundaries_and_refuse_a_different_allocation() {
        for tokens in [1, 64, 65, 77, 128, 129, 1152, 1153, 2048] {
            let packing = Capacity::default().pack(tokens).unwrap();
            let spans = packing.span_layout::<live::Rows<10496>>().unwrap();
            let part = packing.part(0).unwrap();
            let mut first = 0;
            for (modality, rows) in [Modality::Text, Modality::Audio, Modality::Video]
                .into_iter()
                .zip(spans.span_rows())
            {
                assert_eq!(first..first + rows, part.span(modality).rows());
                first += rows;
            }
            assert_eq!(spans.packed_rows(), packing.packed_rows());
            assert_eq!(spans.work_rows(), packing.work_rows());
            assert_eq!(
                spans.guards().start()..spans.work_rows(),
                packing.packed_rows()..packing.work_rows()
            );
            assert_eq!(spans.allocation_tail(), packing.work_rows()..10496);
            for error in [
                packing.span_layout::<live::Rows<9984>>().unwrap_err(),
                packing.span_layout::<live::Rows<11520>>().unwrap_err(),
            ] {
                assert!(matches!(error, Error::Invalid(_)));
                assert!(error.to_string().contains("compiled allocation"));
            }
        }
        let packing = Capacity::with_gather_rows(513, 11520)
            .unwrap()
            .pack(513)
            .unwrap();
        let spans = packing.span_layout::<live::Rows<11520>>().unwrap();
        assert_eq!(spans.span_rows(), [144, 112, 9328]);
        assert_eq!(spans.allocation_tail(), 9728..11520);
    }

    /// Projection and modulation cover the same work; another compiled allocation is refused.
    #[test]
    fn projection_blocks_and_modulation_use_the_same_checked_request_work() {
        for tokens in 1..=DEFAULT_MAX_TEXT {
            let packing = Capacity::default().pack(tokens).unwrap();
            let prefix = packing.block_prefix::<live::Rows<10496>>().unwrap();
            let spans = packing.span_layout::<live::Rows<10496>>().unwrap();
            assert_eq!(prefix.rows(), spans.work_rows());
            assert_eq!(prefix.blocks() * ROW_BLOCK, packing.work_rows());
            assert_eq!(prefix.interval().start(), 0);
        }
        let packing = Capacity::default().pack(129).unwrap();
        for result in [
            packing.block_prefix::<live::Rows<9984>>().map(|_| ()),
            packing.block_prefix::<live::Rows<11520>>().map(|_| ()),
        ] {
            assert!(matches!(result, Err(Error::Invalid(_))));
        }
        let packing = Capacity::with_gather_rows(513, 11520)
            .unwrap()
            .pack(513)
            .unwrap();
        assert_eq!(
            packing.block_prefix::<live::Rows<11520>>().unwrap().rows(),
            9728
        );
    }

    /// Key transfers copy every valid row, video then audio then text, without gaps.
    #[test]
    fn valid_keys_fill_checked_transfers_without_modality_padding() {
        fn check<S: AxisName>(model: Packing) {
            let pack = key_layout::<S>(model);
            let expected: Vec<_> = RequestRows::new(model.text_tokens())
                .keys()
                .map(|(_, _, query)| query)
                .collect();
            let mut end = 0;
            let mut actual = Vec::new();
            for (source, destination) in pack.runs() {
                assert_eq!(destination.start, end);
                assert_eq!(source.len(), destination.len());
                assert!(source.end <= model.query_rows());
                assert!(destination.end <= model.capacity().key_rows());
                end = destination.end;
                actual.extend(source);
            }
            assert_eq!(actual, expected);
            assert_eq!(end, model.key_count());
        }
        for text in [1, 64, 77, 128, 129, 1153, 1202, 2048] {
            check::<live::Rows<20>>(Capacity::default().pack(text).unwrap());
        }
        let model = Capacity::new(1202).unwrap().pack(1202).unwrap();
        assert_eq!(model.key_count(), model.capacity().key_rows());
        check::<live::Rows<19>>(model);
    }

    /// A capacity bounds the text it packs, and refuses gather rows its tiles cannot hold.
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
        assert_eq!(beyond_default.key_rows(), 43008);
        for rows in [0, 9472, 9952, 9984, 10495] {
            assert!(matches!(
                Capacity::with_gather_rows(2048, rows),
                Err(Error::Invalid(_))
            ));
        }
    }

    /// Empty or oversized text and capacities whose row counts overflow are refused.
    #[test]
    fn refuses_invalid_lengths_and_row_arithmetic_overflow() {
        assert!(matches!(Capacity::new(0), Err(Error::Invalid(_))));
        for tokens in [0, 2049, usize::MAX] {
            let error = Capacity::default().pack(tokens).unwrap_err();
            assert!(matches!(error, Error::Invalid(_)), "{error:?}");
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

#[cfg(test)]
mod device_tests {
    use super::{
        Capacity,
        tests::{RequestRows, key_layout},
    };
    use crate::ops::attention::full::pack::tests::run;
    use crate::ops::index::packed::{
        RowPlan,
        row_tests::{Case, cases},
    };
    use crate::tensor::live;
    use furiosa_opt_std::prelude::*;

    async fn run_keys<S: AxisName>(device: &mut Device, texts: &[usize], maximum: usize) {
        let packs = texts.iter().map(|&text| {
            let model = Capacity::new(maximum).unwrap().pack(text).unwrap();
            let sources = RequestRows::new(model.text_tokens())
                .keys()
                .map(|(_, _, query)| query)
                .collect();
            (key_layout::<S>(model), sources)
        });
        run::<live::Rows<41984>, S, live::Rows<1792>>(device, packs).await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn h3_valid_runs_pack_exactly_and_clear_stale_keys() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 4, pes: 8 });
        run_keys::<live::Rows<20>>(&mut device, &[77, 2048, 129, 77], 2048).await;
        run_keys::<live::Rows<19>>(&mut device, &[1202], 1202).await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn checked_join_split_preserve_addresses_and_work_guards() {
        let _lease = crate::tests::DEVICE.lock().await;
        type Transfers =
            RowPlan<live::Rows<10496>, live::Rows<512>, live::Rows<112>, live::Rows<9328>>;
        let mut device = crate::tests::open(Topology { chips: 4, pes: 8 });
        let requests: Vec<_> = [77usize, 129, 2048, 1, 77]
            .into_iter()
            .map(|tokens| {
                let text = tokens.div_ceil(64) * 16;
                let work = (text + 112 + 9328).div_ceil(256) * 256;
                let expected = Case {
                    initialized: [0..text, 0..112, 0..9328],
                    copies: [(0..text, 0), (0..112, text), (0..9328, text + 112)],
                    work,
                };
                let rows = Capacity::default()
                    .pack(tokens)
                    .unwrap()
                    .row_layout()
                    .unwrap();
                (expected, rows)
            })
            .chain([(
                Case {
                    initialized: [0..0, 0..0, 0..0],
                    copies: [(0..0, 0), (0..0, 0), (0..0, 0)],
                    work: 0,
                },
                Transfers::try_new([0..0, 0..0, 0..0], [(0..0, 0), (0..0, 0), (0..0, 0)], 0)
                    .unwrap(),
            )])
            .collect();
        cases::<live::Rows<10496>, live::Rows<512>, live::Rows<112>, live::Rows<9328>>(
            &mut device,
            &requests,
        )
        .await;
    }
}
