//! How a stream enters the stages: scaled as it is fetched, then under the tags of its values.

use furiosa_opt_std::prelude::stage::{InterSliceReduce, Tag, VeOrder::InterFirst, Way::Way8};
use furiosa_opt_std::prelude::*;

use super::value::{Eight, Fetched, Past8, Stream, Value};

impl<'l, const T: Tu, X: M, C: M, S: M, Time: M, Packet: M> Fetched<'l, T, X, C, S, Time, Packet> {
    /// The stream under no tag.
    pub fn plain(self) -> Eight<'l, T, Tag, X, C, S, Time, Packet> {
        Value(self.0.vector_intra_slice_tag(TagMode::Zero))
    }

    /// Each value tagged by the four `comparisons` it passes, for guarded operands.
    pub fn compared(self, comparisons: [Cmp<f32>; 4]) -> Eight<'l, T, Tag, X, C, S, Time, Packet> {
        Value(
            self.0
                .vector_intra_slice_tag(TagMode::Comparison(comparisons)),
        )
    }

    /// Each value under the tag that `tags` holds at its place.
    pub fn tagged<Element: M>(
        self,
        tags: &VrfTensor<i4, X, C, S, Element>,
    ) -> Eight<'l, T, Tag, X, C, S, Time, Packet> {
        Value(self.0.vector_tagged(tags))
    }

    /// Every value times `factor`, on the unit before the lanes, which reduces slices otherwise.
    pub fn scale(
        self,
        factor: f32,
    ) -> Past8<'l, T, InterSliceReduce, X, C, S, Time, Packet, f32, Fresh, { InterFirst }> {
        Value(self.0.vector_scale(factor))
    }
}

/// Stages after the slices combined.
impl<'l, const T: Tu, X: M, C: M, S: M, Time: M, Packet: M>
    Stream<
        'l,
        T,
        InterSliceReduce,
        X,
        C,
        S,
        Time,
        Packet,
        f32,
        Fresh,
        stage::Standalone,
        { InterFirst },
        { Way8 },
    >
{
    /// The stream under no tag.
    pub fn plain(self) -> Past8<'l, T, Tag, X, C, S, Time, Packet, f32, Fresh, { InterFirst }> {
        Value(self.0.vector_intra_slice_tag(TagMode::Zero))
    }
}
