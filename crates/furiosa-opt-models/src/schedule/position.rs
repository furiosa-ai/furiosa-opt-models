//! Loop coordinates and iteration ranges for `forward<S: Sequencer>` schedules.

use core::marker::PhantomData;
use core::num::NonZeroUsize;
use core::ops::{Add, Sub};

use furiosa_opt_std::prelude::{Broadcast, DmTensor, HbmTensor, M, m};
use serde::{Deserialize, Serialize};

use super::quote::{SingleTensor, TensorDesc, ToMapping, ValueType};
use super::sequencer::{Handle, LoopAxis, QuoteRepr, Sequencer, Tile, ValId};

/// Projection turning a produced SSA count element into a loop trip bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum CountProjection {
    /// Direct scalar element at `index` (unit 1).
    Element { index: usize },
    /// Ceiling division of scalar at `index` by positive `unit` (`ceil(v[index] / unit)`).
    CeilDiv { index: usize, unit: NonZeroUsize },
}

impl CountProjection {
    pub const fn element(index: usize) -> Self {
        Self::Element { index }
    }

    pub const fn ceil_div(index: usize, unit: usize) -> Self {
        let Some(unit) = NonZeroUsize::new(unit) else {
            panic!("count projection divisor must be positive");
        };
        Self::CeilDiv { index, unit }
    }

    pub const fn index(self) -> usize {
        match self {
            Self::Element { index } | Self::CeilDiv { index, .. } => index,
        }
    }

    pub const fn unit(self) -> usize {
        match self {
            Self::Element { .. } => 1,
            Self::CeilDiv { unit, .. } => unit.get(),
        }
    }

    pub const fn apply(self, raw: usize) -> usize {
        match self {
            Self::Element { .. } => raw,
            Self::CeilDiv { unit, .. } => raw.div_ceil(unit.get()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OriginKind {
    Start,
    Loop,
    End,
    Count,
}

/// Flat scalar origin metadata so `#[device]` MIR lowering avoids nested enum niches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Origin {
    kind: OriginKind,
    var: &'static str,
    val_id: usize,
    proj_index: usize,
    proj_unit: usize,
    upper: usize,
}

impl Origin {
    const fn start() -> Self {
        Self {
            kind: OriginKind::Start,
            var: "",
            val_id: 0,
            proj_index: 0,
            proj_unit: 0,
            upper: 0,
        }
    }

    const fn end() -> Self {
        Self {
            kind: OriginKind::End,
            var: "",
            val_id: 0,
            proj_index: 0,
            proj_unit: 0,
            upper: 0,
        }
    }

    const fn loop_var(var: &'static str) -> Self {
        Self {
            kind: OriginKind::Loop,
            var,
            val_id: 0,
            proj_index: 0,
            proj_unit: 0,
            upper: 0,
        }
    }

    const fn count(value: ValId, projection: CountProjection, upper: usize) -> Self {
        let (proj_index, proj_unit) = match projection {
            CountProjection::Element { index } => (index, 0),
            CountProjection::CeilDiv { index, unit } => (index, unit.get()),
        };
        Self {
            kind: OriginKind::Count,
            var: "",
            val_id: value.0,
            proj_index,
            proj_unit,
            upper,
        }
    }
}

/// Symbolic loop index serialized into canonical v1 `ScheduleIr`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum IdxExpr {
    Start {
        axis: String,
        off: isize,
    },
    Loop {
        var: String,
        off: isize,
    },
    End {
        axis: String,
        off: isize,
    },
    Count {
        value: ValId,
        projection: CountProjection,
        upper: usize,
        off: isize,
    },
}

/// Coordinate along `Axis` carrying a runtime offset for `Eval` and symbolic origin for `Quote`.
#[derive(Debug)]
pub struct Index<Axis> {
    base: usize,
    off: isize,
    origin: Origin,
    axis: PhantomData<fn() -> Axis>,
}

impl<Axis> Clone for Index<Axis> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Axis> Copy for Index<Axis> {}

impl<Axis> PartialEq for Index<Axis> {
    fn eq(&self, other: &Self) -> bool {
        self.base == other.base && self.off == other.off && self.origin == other.origin
    }
}

impl<Axis> Eq for Index<Axis> {}

const fn apply_off(base: usize, off: isize) -> usize {
    if off >= 0 {
        base + off as usize
    } else {
        let neg = (-off) as usize;
        if base > neg { base - neg } else { 0 }
    }
}

impl<Axis> Index<Axis> {
    pub(super) const fn start(base: usize) -> Self {
        Self {
            base,
            off: 0,
            origin: Origin::start(),
            axis: PhantomData,
        }
    }

    pub(super) const fn end(base: usize) -> Self {
        Self {
            base,
            off: 0,
            origin: Origin::end(),
            axis: PhantomData,
        }
    }

    pub(super) const fn loop_var(base: usize, var: &'static str) -> Self {
        Self {
            base,
            off: 0,
            origin: Origin::loop_var(var),
            axis: PhantomData,
        }
    }

    const fn count(
        projected: usize,
        value: ValId,
        projection: CountProjection,
        upper: usize,
    ) -> Self {
        Self {
            base: projected,
            off: 0,
            origin: Origin::count(value, projection, upper),
            axis: PhantomData,
        }
    }

    const fn cast<Target>(self) -> Index<Target> {
        Index {
            base: self.base,
            off: self.off,
            origin: self.origin,
            axis: PhantomData,
        }
    }

    pub(super) fn expr(self, axis: &'static str) -> IdxExpr {
        match self.origin.kind {
            OriginKind::Start => IdxExpr::Start {
                axis: axis.to_owned(),
                off: self.off,
            },
            OriginKind::Loop => IdxExpr::Loop {
                var: self.origin.var.to_owned(),
                off: self.off,
            },
            OriginKind::End => IdxExpr::End {
                axis: axis.to_owned(),
                off: self.off,
            },
            OriginKind::Count => {
                let projection = match NonZeroUsize::new(self.origin.proj_unit) {
                    Some(unit) => CountProjection::CeilDiv {
                        index: self.origin.proj_index,
                        unit,
                    },
                    None => CountProjection::Element {
                        index: self.origin.proj_index,
                    },
                };
                IdxExpr::Count {
                    value: ValId(self.origin.val_id),
                    projection,
                    upper: self.origin.upper,
                    off: self.off,
                }
            }
        }
    }
}

impl<Axis: LoopAxis> Index<Axis> {
    pub const fn value(self) -> usize {
        let base = match self.origin.kind {
            // Loop induction variables are already stepped in `Axis` units by `Eval::fold`.
            OriginKind::Loop => self.base,
            OriginKind::Start | OriginKind::End | OriginKind::Count => match Axis::TILE {
                Some(tile) => self.base.div_ceil(tile),
                None => self.base,
            },
        };
        apply_off(base, self.off)
    }
}

impl<Axis> Add<usize> for Index<Axis> {
    type Output = Self;

    fn add(self, rhs: usize) -> Self {
        Self {
            base: self.base,
            off: self.off + rhs as isize,
            origin: self.origin,
            axis: PhantomData,
        }
    }
}

impl<Axis> Sub<usize> for Index<Axis> {
    type Output = Self;

    fn sub(self, rhs: usize) -> Self {
        Self {
            base: self.base,
            off: self.off - rhs as isize,
            origin: self.origin,
            axis: PhantomData,
        }
    }
}

/// Half-open iteration range `[start, end)` along `Axis`.
#[derive(Debug)]
pub struct Range<Axis> {
    pub start: Index<Axis>,
    pub end: Index<Axis>,
}

impl<Axis> Clone for Range<Axis> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Axis> Copy for Range<Axis> {}

impl<Axis> PartialEq for Range<Axis> {
    fn eq(&self, other: &Self) -> bool {
        self.start == other.start && self.end == other.end
    }
}

impl<Axis> Eq for Range<Axis> {}

impl<Axis> Range<Axis> {
    pub const fn new(len: usize) -> Self {
        Self {
            start: Index::start(0),
            end: Index::end(len),
        }
    }

    pub const fn symbolic() -> Self {
        Self {
            start: Index::start(0),
            end: Index::end(0),
        }
    }

    pub(crate) const fn bounded_count(
        raw: usize,
        value: ValId,
        projection: CountProjection,
        upper: usize,
    ) -> Self {
        let projected = projection.apply(raw);
        assert!(
            projected <= upper,
            "projected count exceeds static upper bound"
        );
        Self {
            start: Index::start(0),
            end: Index::count(projected, value, projection, upper),
        }
    }

    pub(crate) const fn device_count(
        raw: usize,
        value: ValId,
        projection: CountProjection,
        upper: usize,
    ) -> Self {
        let projected = projection.apply(raw);
        let bounded = if projected <= upper { projected } else { upper };
        Self {
            start: Index::start(0),
            end: Index::count(bounded, value, projection, upper),
        }
    }

    pub fn from_count<S: CountRange<T>, T: CountCarrier>(
        handle: &Handle<S, T>,
        projection: CountProjection,
        upper: usize,
    ) -> Self {
        S::count_range(handle, projection, upper)
    }

    pub fn from_quote_count<S: QuoteRepr, T: CountCarrier>(
        handle: &Handle<S, T>,
        projection: CountProjection,
        upper: usize,
    ) -> Self {
        assert!(
            projection.index() < T::EXTENT,
            "count projection index {} exceeds carrier extent {}",
            projection.index(),
            T::EXTENT,
        );
        Self::bounded_count(0, S::handle_id(handle), projection, upper)
    }
}

/// Checked `i32` tensor carrier permitted to drive [`Range::from_count`].
pub trait CountCarrier: TensorDesc {
    const EXTENT: usize;
}

impl<X: ToMapping, C: ToMapping, S: ToMapping, E: ToMapping> CountCarrier
    for DmTensor<i32, X, C, S, E>
{
    const EXTENT: usize = E::SIZE;
}

impl<X: ToMapping, E: ToMapping> CountCarrier for HbmTensor<i32, X, E> {
    const EXTENT: usize = E::SIZE;
}

/// Stack-only non-negative `i32` scalar count carrier compatible with `#[device]` MIR lowering.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceScalarCount(i32);

impl DeviceScalarCount {
    pub const fn new(value: i32) -> Self {
        Self(if value > 0 { value } else { 0 })
    }

    pub const fn value(self) -> i32 {
        self.0
    }

    pub const fn as_usize(self) -> usize {
        if self.0 > 0 { self.0 as usize } else { 0 }
    }
}

impl TensorDesc for DeviceScalarCount {
    fn describe() -> ValueType {
        HbmTensor::<i32, m![1], m![1]>::describe()
    }
}

impl SingleTensor for DeviceScalarCount {}

impl CountCarrier for DeviceScalarCount {
    const EXTENT: usize = 1;
}

impl ScalarCount for DeviceScalarCount {
    fn count_at(&self, index: usize) -> usize {
        assert!(index == 0, "DeviceScalarCount only holds index 0");
        self.as_usize()
    }
}

/// Host-staged checked non-negative `i32` count vector driving both `Quote` and `Eval`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedCount<E: M> {
    values: Vec<i32>,
    extent: PhantomData<fn() -> E>,
}

impl<E: M> StagedCount<E> {
    pub fn new(values: impl Into<Vec<i32>>) -> Self {
        let values = values.into();
        assert_eq!(
            values.len(),
            E::SIZE,
            "StagedCount length {} must match extent {}",
            values.len(),
            E::SIZE,
        );
        for (idx, &v) in values.iter().enumerate() {
            assert!(v >= 0, "StagedCount element {idx} is negative ({v})");
        }
        Self {
            values,
            extent: PhantomData,
        }
    }

    pub fn values(&self) -> &[i32] {
        &self.values
    }
}

impl<E: ToMapping> TensorDesc for StagedCount<E> {
    fn describe() -> ValueType {
        HbmTensor::<i32, m![1], E>::describe()
    }
}

impl<E: ToMapping> SingleTensor for StagedCount<E> {}

impl<E: ToMapping> CountCarrier for StagedCount<E> {
    const EXTENT: usize = E::SIZE;
}

/// Resolves a produced count handle into a bounded [`Range`] without extending [`Sequencer`].
pub trait CountRange<T: CountCarrier>: Sequencer {
    fn count_range<Axis>(
        handle: &Handle<Self, T>,
        projection: CountProjection,
        upper: usize,
    ) -> Range<Axis>;
}

/// Host-readable runtime count carrier for [`crate::schedule::eval::Eval`].
pub trait ScalarCount: CountCarrier {
    fn count_at(&self, index: usize) -> usize;
}

impl<E: ToMapping> ScalarCount for StagedCount<E> {
    fn count_at(&self, index: usize) -> usize {
        assert!(
            index < E::SIZE,
            "count index {index} exceeds staged carrier extent {}",
            E::SIZE,
        );
        usize::try_from(self.values[index]).expect("staged count is non-negative")
    }
}

impl<Axis: LoopAxis> Range<Axis> {
    pub const fn len(self) -> usize {
        let start = self.start.value();
        let end = self.end.value();
        if end > start { end - start } else { 0 }
    }
}

impl<Axis: LoopAxis<Base = Axis>> Range<Axis> {
    pub const fn tiled<const N: usize>(self) -> Range<Tile<Axis, N>> {
        Range {
            start: self.start.cast(),
            end: self.end.cast(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::sequencer::{Layer, Row, Tile};
    use super::*;

    /// `Index` resolves tiled and untiled coordinates consistently for `Eval` and `Quote`.
    #[test]
    fn tracks_eval_and_symbolic_offsets() {
        let rows = Range::<Row>::new(128);
        assert_eq!(rows.len(), 128);
        assert_eq!(rows.start.value(), 0);
        assert_eq!((rows.start + 1).value(), 1);
        assert_eq!((rows.end - 1).value(), 127);
        assert_eq!((rows.start - 5).value(), 0);

        assert_eq!(
            (rows.start + 1).expr(Row::NAME),
            IdxExpr::Start {
                axis: "Row".to_owned(),
                off: 1,
            }
        );
        assert_eq!(
            (rows.end - 1).expr(Row::NAME),
            IdxExpr::End {
                axis: "Row".to_owned(),
                off: -1,
            }
        );

        let tiled = Range::<Row>::new(1024).tiled::<64>();
        assert_eq!(tiled.len(), 16);
        assert_eq!(tiled.start.value(), 0);
        assert_eq!((tiled.end - 1).value(), 15);
        assert_eq!((Range::<Row>::new(65).tiled::<64>().end - 1).value(), 1);
        assert_eq!((Range::<Row>::new(1).tiled::<64>().end - 1).value(), 0);

        let loop_idx = Index::<Tile<Row, 64>>::loop_var(3, Tile::<Row, 64>::VAR);
        assert_eq!((loop_idx + 1).value(), 4);
        assert_eq!(
            (loop_idx + 1).expr(Tile::<Row, 64>::NAME),
            IdxExpr::Loop {
                var: "t".to_owned(),
                off: 1,
            }
        );

        let layers = Range::<Layer>::new(36);
        assert_eq!(layers.start.value(), 0);
        assert_eq!((layers.end - 1).value(), 35);

        let sym = Range::<Row>::symbolic();
        assert_eq!(sym.len(), 0);
        assert_eq!(
            sym.end.expr(Row::NAME),
            IdxExpr::End {
                axis: "Row".to_owned(),
                off: 0,
            }
        );
    }
}
