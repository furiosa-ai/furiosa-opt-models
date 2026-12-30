//! The live rows of a launch: an envelope of rows compiled once, and the rows each call fills.
//!
//! - The step reads the live rows once from a count in HBM ([`Live::read`]); leaves take the rows,
//!   never the count.
//! - A leaf derives every loop count from the live rows, so a row past them costs no iteration and
//!   takes no effect: 9 live rows of a 64-row envelope are two tiles of 8 rows, one whole.
//! - Live rows may start past the envelope's first row; a leaf finds the groups of rows they touch
//!   with [`Live::groups`].
//! - A leaf that computes whole blocks takes live rows in blocks of `B`, bounded and aligned where
//!   they are made ([`Live::try_blocks`], [`Live::read_blocks`]).
//! - A module that reads its live rows in tiles of its own sizes runs its work on each
//!   (`Live::tiles`).

use super::scalar::Value;
use core::fmt;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Compiled row count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rows<const N: usize>;

impl<const N: usize> AxisName for Rows<N> {
    const NAME: Ident = Ident::new("Rows");
    const SIZE: usize = N;
}

/// `value` and its live rows: `rows` rows from row `start` of an envelope of `R` rows, never past
/// it. A leaf computes those rows of `value`; a row outside them is padding nothing reads.
///
/// Rows in blocks of `B` are whole blocks from the envelope's first row. They are the computed
/// work, which includes initialized padding.
pub struct Live<X, R, B = Rows<1>> {
    value: X,
    rows: usize,
    start: usize,
    envelope: PhantomData<(R, B)>,
}

/// Written out, as a derive would ask the envelope to be `Clone` too.
impl<X: Clone, R, B> Clone for Live<X, R, B> {
    fn clone(&self) -> Self {
        Self {
            value: self.value.clone(),
            rows: self.rows,
            start: self.start,
            envelope: PhantomData,
        }
    }
}

impl<X: Copy, R, B> Copy for Live<X, R, B> {}

impl<X: fmt::Debug, R, B> fmt::Debug for Live<X, R, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Live")
            .field("value", &self.value)
            .field("rows", &self.rows)
            .field("start", &self.start)
            .finish()
    }
}

impl<R: AxisName> Live<(), R> {
    /// The live rows a step's count names, at most `R`; leaves take these rows, never the count,
    /// so only the code that binds the step reads it.
    pub fn read(count: &Value<impl M>) -> Self {
        Self::first(count.extent::<m![{ Symbol<R> }]>())
    }

    /// Every row of the envelope.
    pub fn all() -> Self {
        Self::first(R::SIZE)
    }

    /// The first `rows` rows of a count the host holds, or `None` when they exceed `R`.
    pub fn try_over(rows: usize) -> Option<Self> {
        (rows <= R::SIZE).then(|| Self::first(rows))
    }

    /// The first `rows` rows of a count the host holds, which must be at most `R`.
    pub fn over(rows: usize) -> Self {
        Self::try_over(rows).expect("live rows fit the envelope")
    }
}

impl<R: AxisName, B: AxisName> Live<(), R, B> {
    /// The first `rows` rows of a count the host holds, or `None` when they exceed `R` or split a
    /// block.
    pub fn try_blocks(rows: usize) -> Option<Self> {
        const { assert!(B::SIZE > 0 && R::SIZE.is_multiple_of(B::SIZE)) };
        (rows <= R::SIZE && rows.is_multiple_of(B::SIZE)).then(|| Self::first(rows))
    }

    /// The rows of the blocks a step's count names, at most those of `R`. The count is in blocks,
    /// so bounding it on the device keeps the rows whole blocks.
    pub fn read_blocks(count: &Value<impl M>) -> Self {
        const { assert!(B::SIZE > 0 && R::SIZE.is_multiple_of(B::SIZE)) };
        Self::first(count.extent::<m![R / B]>() * B::SIZE)
    }

    /// The first `rows` rows, whole blocks of at most `R` rows.
    fn first(rows: usize) -> Self {
        Self {
            value: (),
            rows,
            start: 0,
            envelope: PhantomData,
        }
    }
}

impl<X, R: AxisName, B: AxisName> Live<X, R, B> {
    /// The value these rows are live in.
    pub fn value(&self) -> &X {
        &self.value
    }

    /// The value, without its live rows.
    pub fn into_value(self) -> X {
        self.value
    }

    /// How many rows are live.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The envelope row the live rows start at.
    pub fn start(&self) -> usize {
        self.start
    }

    /// How many blocks hold the live rows.
    pub fn blocks(&self) -> usize {
        self.rows / B::SIZE
    }

    /// These rows on their own, for a leaf that takes them one at a time.
    pub fn interval(&self) -> Live<(), R> {
        Live {
            value: (),
            rows: self.rows,
            start: self.start,
            envelope: PhantomData,
        }
    }

    /// These live rows, holding `value`.
    pub fn with<Y>(&self, value: Y) -> Live<Y, R, B> {
        Live {
            value,
            rows: self.rows,
            start: self.start,
            envelope: PhantomData,
        }
    }

    /// These rows restricted to a relative row interval; rows outside it remain padding.
    pub fn subrange(&self, start: usize, rows: usize) -> Live<(), R> {
        let start = start.min(self.rows);
        Live {
            value: (),
            rows: rows.min(self.rows - start),
            start: self.start + start,
            envelope: PhantomData,
        }
    }

    /// Live tile `index` of `T` rows, for `index` below [`Self::count`]: the tiles start with
    /// these rows and are whole but the last.
    pub fn tile<T: AxisName>(&self, index: usize) -> Live<(), R> {
        let tiles = const {
            assert!(T::SIZE > 0 && R::SIZE.is_multiple_of(T::SIZE));
            R::SIZE / T::SIZE
        };
        let whole = (self.count::<T>() + tiles - 1 - index) / (tiles + 1);
        let tail = (self.rows + T::SIZE - 1) % T::SIZE + 1;
        Live {
            value: (),
            rows: tail + whole * (T::SIZE - tail),
            start: self.start + index * T::SIZE,
            envelope: PhantomData,
        }
    }

    /// The rows of [`Self::tile`] `index` as an envelope of `T` rows of their own.
    pub(crate) fn within<T: AxisName>(&self, index: usize) -> Live<(), T> {
        Live {
            value: (),
            rows: self.tile::<T>(index).rows,
            start: 0,
            envelope: PhantomData,
        }
    }

    /// The tiles of `T` rows holding live rows, the last possibly partial. Rounded up by addition,
    /// so a loop over them is allocated for exactly the envelope's tiles.
    #[expect(
        clippy::manual_div_ceil,
        reason = "a loop over a sum is allocated for exactly the envelope's trips"
    )]
    pub fn count<T: AxisName>(&self) -> usize {
        (self.rows + T::SIZE - 1) / T::SIZE
    }

    /// The groups of `L` envelope rows the live rows touch, as `(first, count)`; none for no rows.
    /// The count subtracts nothing, so a loop over it stays bounded for a runtime start.
    #[expect(
        clippy::manual_div_ceil,
        reason = "a loop over a sum is allocated for exactly the envelope's trips"
    )]
    pub fn groups<L: AxisName>(&self) -> (usize, usize) {
        const { assert!(L::SIZE > 0 && R::SIZE.is_multiple_of(L::SIZE)) };
        let count = if self.rows == 0 {
            0
        } else {
            (self.start % L::SIZE + self.rows + L::SIZE - 1) / L::SIZE
        };
        (self.start / L::SIZE, count)
    }

    /// Runs `every` when all `R` rows are live; otherwise `whole` on each tile of `T` rows whose
    /// rows are all live, then `row` on each other live row, each row's effect issuing once.
    pub fn cover<T: AxisName, D>(
        &self,
        context: &mut D,
        (every, mut whole, mut row): (
            impl FnOnce(&mut D),
            impl FnMut(&mut D, usize),
            impl FnMut(&mut D, usize),
        ),
    ) {
        if self.rows == R::SIZE {
            every(context);
        } else {
            let first = (T::SIZE - self.start % T::SIZE) % T::SIZE;
            let first = first.min(self.rows);
            for lane in 0..first {
                row(context, self.start + lane);
            }
            let tiles = (self.rows - first) / T::SIZE;
            for tile in 0..tiles {
                whole(context, (self.start + first) / T::SIZE + tile);
            }
            for lane in 0..(self.rows - first) % T::SIZE {
                row(context, self.start + first + tiles * T::SIZE + lane);
            }
        }
    }

    /// Covers these rows with tiles of `Large` rows while more than `Medium` remain, then one of
    /// `Medium` rows if more than `Small` remain, else one of `Small` rows if any: a loop each.
    /// Each closure takes its tile's index, counted in tiles of its own size.
    pub(crate) fn tiles<D, Large: AxisName, Medium: AxisName, Small: AxisName>(
        &self,
        context: &mut D,
        (mut large, mut medium, mut small): (
            impl FnMut(&mut D, usize),
            impl FnMut(&mut D, usize),
            impl FnMut(&mut D, usize),
        ),
    ) {
        const {
            assert!(Large::SIZE == 2 * Medium::SIZE && Small::SIZE < Medium::SIZE);
            assert!(Large::SIZE.is_multiple_of(Small::SIZE));
        };
        // Spelled without comparisons, as the rows are a runtime count; no step goes negative.
        let count = (self.rows + const { Medium::SIZE - 1 }) / const { Large::SIZE };
        let rest = (self.rows % const { Large::SIZE } + const { Large::SIZE - Small::SIZE - 1 })
            % const { Large::SIZE };
        for index in 0..count {
            large(context, index);
        }
        for _ in 0..(rest + const { Large::SIZE - Medium::SIZE + Small::SIZE })
            % const { Large::SIZE }
            / const { Large::SIZE - Medium::SIZE + Small::SIZE }
        {
            medium(context, const { Large::SIZE / Medium::SIZE } * count);
        }
        for _ in 0..rest / const { Large::SIZE - Small::SIZE } {
            small(context, const { Large::SIZE / Small::SIZE } * count);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::primitives::hardware::layout::{Eight, Sixteen};

    /// Whole blocks refuse nonaligned and oversized host counts instead of rounding them.
    #[test]
    fn whole_blocks_keep_their_bounds_and_units() {
        for rows in [0, 8, 16, 56, 64] {
            let live = Live::<(), Rows<64>, Eight>::try_blocks(rows).unwrap();
            assert_eq!(live.rows(), rows);
            assert_eq!(live.blocks(), rows / 8);
            assert_eq!((live.interval().start(), live.interval().rows()), (0, rows));
            let rows = live.with("rows");
            assert_eq!(rows.value(), &"rows");
            assert_eq!(rows.into_value(), "rows");
        }
        for rows in [1, 7, 9, 63, 65, usize::MAX] {
            assert!(Live::<(), Rows<64>, Eight>::try_blocks(rows).is_none());
        }
    }

    /// A step's count, to upload.
    pub(crate) fn count(value: usize) -> HostTensor<i32, m![1]> {
        HostTensor::from_vec([i32::try_from(value).expect("counts fit I32")])
    }

    /// The live rows `(start, rows)` of a 16-row envelope that every row op is tested on, besides
    /// a prefix: one starting at a group boundary, one crossing it.
    pub(crate) fn origins() -> [Live<(), Sixteen>; 2] {
        [(8, 2), (7, 2)].map(|(start, rows)| Live::over(16).subrange(start, rows))
    }

    /// Restricted rows cover only their intersection with the parent's live rows; a value keeps
    /// them, and their tiles start and end with them.
    #[test]
    fn restricts_live_rows() {
        for live in [0, 1, 7, 8, 9, 63, 64] {
            for start in 0..=Rows::<64>::SIZE {
                for rows in [0, 1, 7, 8, 9, 64] {
                    let restricted = Live::<(), Rows<64>>::over(live)
                        .with('x')
                        .subrange(start, rows);
                    let mut covered = Vec::new();
                    restricted.cover::<Eight, _>(
                        &mut covered,
                        (
                            |out| out.extend(0..Rows::<64>::SIZE),
                            |out, at| out.extend(at * Eight::SIZE..(at + 1) * Eight::SIZE),
                            |out, at| out.push(at),
                        ),
                    );
                    let begin = start.min(live);
                    let end = begin + rows.min(live - begin);
                    assert_eq!(covered, (begin..end).collect::<Vec<_>>());
                    assert_eq!(
                        (restricted.start(), restricted.rows()),
                        (begin, end - begin)
                    );
                    let nested = restricted.subrange(1, 64);
                    let skipped = 1.min(end - begin);
                    assert_eq!(
                        (nested.start(), nested.rows()),
                        (begin + skipped, end - begin - skipped)
                    );
                    assert_eq!(
                        restricted.count::<Eight>(),
                        (end - begin).div_ceil(Eight::SIZE)
                    );
                    for at in 0..restricted.count::<Eight>() {
                        let tile = restricted.tile::<Eight>(at);
                        assert_eq!(tile.start(), begin + at * Eight::SIZE);
                        assert_eq!(tile.rows(), (end - tile.start()).min(Eight::SIZE));
                    }
                }
            }
        }
    }

    /// The groups live rows touch are those holding one of their rows, counted from the first
    /// such group; rows that are not live touch none.
    #[test]
    fn touches_the_groups_holding_live_rows() {
        for start in 0..=Rows::<64>::SIZE {
            for rows in 0..=Rows::<64>::SIZE - start {
                let live = Live::<(), Rows<64>>::over(64).subrange(start, rows);
                let touched: Vec<usize> = (start..start + rows).map(|row| row / 8).fold(
                    Vec::new(),
                    |mut groups, group| {
                        if groups.last() != Some(&group) {
                            groups.push(group);
                        }
                        groups
                    },
                );
                let (first, count) = live.groups::<Eight>();
                assert_eq!(
                    (first..first + count).collect::<Vec<_>>(),
                    touched,
                    "{start}, {rows}"
                );
            }
        }
        let [aligned, crossing] = origins();
        assert_eq!(
            (aligned.groups::<Eight>(), crossing.groups::<Eight>()),
            ((1, 1), (0, 2))
        );
    }
}
