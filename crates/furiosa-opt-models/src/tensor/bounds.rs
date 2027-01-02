//! The range that the I32 values of device memory are known to lie in.

use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

/// The spans of an allocation whose I32 values the host knows to lie in `0..end`: it read them
/// before their copy, or the launch that writes them selects no other.
///
/// Every tensor of the allocation shares them, and each copy into it tells them what it wrote, so
/// they hold for whatever a later launch reads.
#[derive(Clone, Debug, Default)]
pub(super) struct Bounds(Arc<Mutex<Known>>);

#[derive(Debug, Default)]
struct Known {
    /// Device addresses, in order, with a gap between each and the next.
    spans: Vec<Range<usize>>,
    end: usize,
}

impl Bounds {
    /// Whether these are the spans of the allocation that `other` are of.
    pub(super) fn shares(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// `span` now holds I32 values of `0..end`, or unknown ones.
    pub(super) fn write(&self, span: Range<usize>, end: Option<usize>) {
        let mut known = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        known.spans = (known.spans.iter())
            .flat_map(|held| {
                [
                    held.start..held.end.min(span.start),
                    held.start.max(span.end)..held.end,
                ]
            })
            .filter(|rest| !rest.is_empty())
            .collect();
        let Some(end) = end else { return };
        known.end = match known.spans.is_empty() {
            true => end,
            false => known.end.max(end),
        };
        let at = (known.spans).partition_point(|held| held.start < span.start);
        known.spans.insert(at, span);
        known.spans.dedup_by(|next, held| {
            let adjacent = held.end == next.start;
            if adjacent {
                held.end = next.end;
            }
            adjacent
        });
    }

    /// An `end` that every I32 value of `span` is known to lie below, from 0.
    pub(super) fn end(&self, span: Range<usize>) -> Option<usize> {
        let known = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        (known.spans.iter())
            .any(|held| held.start <= span.start && span.end <= held.end)
            .then_some(known.end)
    }

    /// The least `end` that the I32 values of little-endian `bytes` lie below, from 0; a negative
    /// one counts as its unsigned value, past every vocabulary.
    pub(super) fn of(bytes: &[u8]) -> usize {
        let values = bytes.as_chunks::<4>().0.iter();
        (values.map(|&word| u32::from_le_bytes(word)).max()).map_or(0, |last| last as usize + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A span is known once writes of known values cover it, until one of unknown values.
    #[test]
    fn knows_what_the_last_writes_covered() {
        let bounds = Bounds::default();
        assert_eq!(bounds.end(0..4), None);
        for start in [8, 0, 4] {
            assert_eq!(bounds.end(0..12), None);
            bounds.write(start..start + 4, Some(10 + start));
        }
        assert_eq!(bounds.end(0..12), Some(18));
        bounds.write(4..8, None);
        assert_eq!([0..4, 8..12].map(|span| bounds.end(span)), [Some(18); 2]);
        assert_eq!([0..12, 4..8, 2..6].map(|span| bounds.end(span)), [None; 3]);
        bounds.write(0..12, Some(3));
        assert_eq!(bounds.end(0..12), Some(3));
    }

    /// Negative values lie below no vocabulary.
    #[test]
    fn bounds_signed_values() {
        let end = |values: &[i32]| {
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            Bounds::of(&bytes)
        };
        assert_eq!([end(&[]), end(&[0]), end(&[7, 3])], [0, 1, 8]);
        assert!(end(&[1, -1]) > i32::MAX as usize);
    }
}
