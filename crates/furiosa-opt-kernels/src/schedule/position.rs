//! Loop axes, coordinates, iteration ranges, and branch conditions for scheduled execution.

use core::marker::PhantomData;
use core::num::NonZeroUsize;
use core::ops::{Add, Sub};

use furiosa_opt_std::prelude::{Broadcast, DmTensor, HbmTensor, M, m};
use serde::{Deserialize, Serialize};

use super::sequencer::{Handle, QuoteRepr, Sequencer, ValId};
use crate::tensor::describe::{SingleTensor, TensorDesc, ValueType};
use crate::tensor::map::ToMapping;

/// Iteration axis metadata shared by `Eval` and `Quote`.
pub trait Axis {
    type Base: Axis<Base = Self::Base>;
    const NAME: &'static str;
    const TILE: Option<usize>;
    const VAR: &'static str;
}

/// Model layer axis (`l`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer;

impl Axis for Layer {
    type Base = Self;
    const NAME: &'static str = "Layer";
    const TILE: Option<usize> = None;
    const VAR: &'static str = "l";
}

/// Token row axis (`t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row;

impl Axis for Row {
    type Base = Self;
    const NAME: &'static str = "Row";
    const TILE: Option<usize> = None;
    const VAR: &'static str = "t";
}

/// Output feature axis (`o`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Out;

impl Axis for Out {
    type Base = Self;
    const NAME: &'static str = "Out";
    const TILE: Option<usize> = None;
    const VAR: &'static str = "o";
}

/// Reduction axis (`k`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reduce;

impl Axis for Reduce {
    type Base = Self;
    const NAME: &'static str = "Reduce";
    const TILE: Option<usize> = None;
    const VAR: &'static str = "k";
}

/// Tiled view of `A` stepping by `N` elements per iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile<A, const N: usize>(PhantomData<A>);

impl<A: Axis<Base = A>, const N: usize> Axis for Tile<A, N> {
    type Base = A;
    const NAME: &'static str = A::NAME;
    const TILE: Option<usize> = {
        assert!(N > 0, "tile size must be non-zero");
        Some(N)
    };
    const VAR: &'static str = A::VAR;
}

/// Projection turning a produced SSA count element into a loop trip bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum CountProjection {
    Element { index: usize },
    CeilDiv { index: usize, unit: NonZeroUsize },
    FloorDiv { index: usize, unit: NonZeroUsize },
    Rem { index: usize, unit: NonZeroUsize },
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

    pub const fn floor_div(index: usize, unit: usize) -> Self {
        let Some(unit) = NonZeroUsize::new(unit) else {
            panic!("count projection divisor must be positive");
        };
        Self::FloorDiv { index, unit }
    }

    pub const fn rem(index: usize, unit: usize) -> Self {
        let Some(unit) = NonZeroUsize::new(unit) else {
            panic!("count projection divisor must be positive");
        };
        Self::Rem { index, unit }
    }

    pub const fn index(self) -> usize {
        match self {
            Self::Element { index }
            | Self::CeilDiv { index, .. }
            | Self::FloorDiv { index, .. }
            | Self::Rem { index, .. } => index,
        }
    }

    pub const fn unit(self) -> usize {
        match self {
            Self::Element { .. } => 1,
            Self::CeilDiv { unit, .. } | Self::FloorDiv { unit, .. } | Self::Rem { unit, .. } => {
                unit.get()
            }
        }
    }

    pub const fn apply(self, raw: usize) -> usize {
        match self {
            Self::Element { .. } => raw,
            Self::CeilDiv { unit, .. } => {
                let step = unit.get();
                if raw == 0 { 0 } else { (raw - 1) / step + 1 }
            }
            Self::FloorDiv { unit, .. } => raw / unit.get(),
            Self::Rem { unit, .. } => raw % unit.get(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OriginKind {
    Start,
    End,
    Loop,
    Const,
    Count,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProjKind {
    Element,
    CeilDiv,
    FloorDiv,
    Rem,
}

// Flat scalar metadata keeps device MIR lowering free of nested enum niches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Origin {
    kind: OriginKind,
    var: &'static str,
    val_id: usize,
    proj_kind: ProjKind,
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
            proj_kind: ProjKind::Element,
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
            proj_kind: ProjKind::Element,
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
            proj_kind: ProjKind::Element,
            proj_index: 0,
            proj_unit: 0,
            upper: 0,
        }
    }

    const fn constant() -> Self {
        Self {
            kind: OriginKind::Const,
            var: "",
            val_id: 0,
            proj_kind: ProjKind::Element,
            proj_index: 0,
            proj_unit: 0,
            upper: 0,
        }
    }

    const fn count(value: ValId, projection: CountProjection, upper: usize) -> Self {
        let (proj_kind, proj_index, proj_unit) = match projection {
            CountProjection::Element { index } => (ProjKind::Element, index, 0),
            CountProjection::CeilDiv { index, unit } => (ProjKind::CeilDiv, index, unit.get()),
            CountProjection::FloorDiv { index, unit } => (ProjKind::FloorDiv, index, unit.get()),
            CountProjection::Rem { index, unit } => (ProjKind::Rem, index, unit.get()),
        };
        Self {
            kind: OriginKind::Count,
            var: "",
            val_id: value.0,
            proj_kind,
            proj_index,
            proj_unit,
            upper,
        }
    }
}

/// Symbolic loop index serialized into canonical v1 schedule IR.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum IdxExpr {
    Start {
        axis: String,
        off: isize,
    },
    End {
        axis: String,
        off: isize,
    },
    Loop {
        var: String,
        #[serde(default = "default_stride", skip_serializing_if = "is_unit_stride")]
        stride: usize,
        off: isize,
    },
    Const {
        value: usize,
    },
    Count {
        value: ValId,
        projection: CountProjection,
        upper: usize,
        off: isize,
    },
}

/// Coordinate along `A` carrying a runtime offset for `Eval` and symbolic origin for `Quote`.
#[derive(Debug)]
pub struct Index<A> {
    base: usize,
    stride: usize,
    off: isize,
    origin: Origin,
    axis: PhantomData<fn() -> A>,
}

impl<A> Clone for Index<A> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<A> Copy for Index<A> {}

impl<A> PartialEq for Index<A> {
    fn eq(&self, other: &Self) -> bool {
        self.base == other.base
            && self.stride == other.stride
            && self.off == other.off
            && self.origin == other.origin
    }
}

impl<A> Eq for Index<A> {}

const fn apply_off(base: usize, off: isize) -> usize {
    if off >= 0 {
        base + off as usize
    } else {
        let dec = (-off) as usize;
        if base > dec { base - dec } else { 0 }
    }
}

fn default_stride() -> usize {
    1
}

fn is_unit_stride(stride: &usize) -> bool {
    *stride == 1
}

impl<A> Index<A> {
    pub const fn constant(value: usize) -> Self {
        Self {
            base: value,
            stride: 1,
            off: 0,
            origin: Origin::constant(),
            axis: PhantomData,
        }
    }

    pub(super) const fn start(base: usize) -> Self {
        Self {
            base,
            stride: 1,
            off: 0,
            origin: Origin::start(),
            axis: PhantomData,
        }
    }

    pub(super) const fn end(base: usize) -> Self {
        Self {
            base,
            stride: 1,
            off: 0,
            origin: Origin::end(),
            axis: PhantomData,
        }
    }

    pub(super) const fn loop_var(base: usize, var: &'static str) -> Self {
        Self {
            base,
            stride: 1,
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
            stride: 1,
            off: 0,
            origin: Origin::count(value, projection, upper),
            axis: PhantomData,
        }
    }

    const fn cast<Target>(self) -> Index<Target> {
        Index {
            base: self.base,
            stride: self.stride,
            off: self.off,
            origin: self.origin,
            axis: PhantomData,
        }
    }

    /// Affine re-indexing `self * stride + off` targeting `Target`.
    pub const fn affine<Target>(self, stride: usize, off: isize) -> Index<Target> {
        assert!(stride > 0, "index affine stride must be positive");
        Index {
            base: self.base,
            stride: self.stride * stride,
            off: self.off * stride as isize + off,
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
            OriginKind::End => IdxExpr::End {
                axis: axis.to_owned(),
                off: self.off,
            },
            OriginKind::Loop => IdxExpr::Loop {
                var: self.origin.var.to_owned(),
                stride: self.stride,
                off: self.off,
            },
            OriginKind::Const => IdxExpr::Const {
                value: apply_off(self.base * self.stride, self.off),
            },
            OriginKind::Count => {
                let projection = match self.origin.proj_kind {
                    ProjKind::Element => CountProjection::Element {
                        index: self.origin.proj_index,
                    },
                    ProjKind::CeilDiv => CountProjection::CeilDiv {
                        index: self.origin.proj_index,
                        unit: NonZeroUsize::new(self.origin.proj_unit)
                            .expect("non-zero count projection divisor"),
                    },
                    ProjKind::FloorDiv => CountProjection::FloorDiv {
                        index: self.origin.proj_index,
                        unit: NonZeroUsize::new(self.origin.proj_unit)
                            .expect("non-zero count projection divisor"),
                    },
                    ProjKind::Rem => CountProjection::Rem {
                        index: self.origin.proj_index,
                        unit: NonZeroUsize::new(self.origin.proj_unit)
                            .expect("non-zero count projection divisor"),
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

impl<A: Axis> Index<A> {
    pub const fn value(self) -> usize {
        let base = match self.origin.kind {
            // Loop variables and constants are already expressed in `A` units.
            OriginKind::Loop | OriginKind::Const => self.base,
            OriginKind::Start | OriginKind::End | OriginKind::Count => match A::TILE {
                Some(tile) => {
                    if self.base == 0 {
                        0
                    } else {
                        (self.base - 1) / tile + 1
                    }
                }
                None => self.base,
            },
        };
        let scaled = if self.stride == 1 {
            base
        } else {
            base * self.stride
        };
        if self.off == 0 {
            scaled
        } else {
            apply_off(scaled, self.off)
        }
    }
}

impl<A> Add<usize> for Index<A> {
    type Output = Self;

    fn add(self, rhs: usize) -> Self {
        Self {
            base: self.base,
            stride: self.stride,
            off: self.off + rhs as isize,
            origin: self.origin,
            axis: PhantomData,
        }
    }
}

impl<A> Sub<usize> for Index<A> {
    type Output = Self;

    fn sub(self, rhs: usize) -> Self {
        Self {
            base: self.base,
            stride: self.stride,
            off: self.off - rhs as isize,
            origin: self.origin,
            axis: PhantomData,
        }
    }
}

/// Half-open iteration range `[start, end)` along `A`.
#[derive(Debug)]
pub struct Range<A> {
    pub start: Index<A>,
    pub end: Index<A>,
}

impl<A> Clone for Range<A> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<A> Copy for Range<A> {}

impl<A> PartialEq for Range<A> {
    fn eq(&self, other: &Self) -> bool {
        self.start == other.start && self.end == other.end
    }
}

impl<A> Eq for Range<A> {}

impl<A> Range<A> {
    pub const fn new(len: usize) -> Self {
        Self {
            start: Index::start(0),
            end: Index::end(len),
        }
    }

    pub const fn symbolic() -> Self {
        Self::new(0)
    }

    pub(super) const fn bounded_count(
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

    pub(super) const fn device_count(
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

impl<A: Axis> Range<A> {
    pub const fn len(self) -> usize {
        let start = self.start.value();
        let end = self.end.value();
        if end > start { end - start } else { 0 }
    }

    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }
}

impl<A: Axis<Base = A>> Range<A> {
    pub const fn tiled<const N: usize>(self) -> Range<Tile<A, N>> {
        Range {
            start: self.start.cast(),
            end: self.end.cast(),
        }
    }
}

/// Runtime branch predicate over an axis range or index.
#[derive(Debug)]
pub enum Condition<A> {
    AtMost { range: Range<A>, threshold: usize },
    HasNext { index: Index<A>, range: Range<A> },
    Eq { index: Index<A>, value: usize },
    Even { index: Index<A> },
}

impl<A> Clone for Condition<A> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<A> Copy for Condition<A> {}

impl<A> PartialEq for Condition<A> {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (
                Self::AtMost { range, threshold },
                Self::AtMost {
                    range: other_range,
                    threshold: other_threshold,
                },
            ) => range == other_range && threshold == other_threshold,
            (
                Self::HasNext { index, range },
                Self::HasNext {
                    index: other_index,
                    range: other_range,
                },
            ) => index == other_index && range == other_range,
            (
                Self::Eq { index, value },
                Self::Eq {
                    index: other_index,
                    value: other_value,
                },
            ) => index == other_index && value == other_value,
            (Self::Even { index }, Self::Even { index: other_index }) => index == other_index,
            _ => false,
        }
    }
}

impl<A> Eq for Condition<A> {}

impl<A: Axis> Condition<A> {
    pub const fn eval(self) -> bool {
        match self {
            Self::AtMost { range, threshold } => range.len() <= threshold,
            Self::HasNext { index, range } => index.value() + 1 < range.end.value(),
            Self::Eq { index, value } => index.value() == value,
            Self::Even { index } => index.value() % 2 == 0,
        }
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

/// Resolves a produced count handle into a bounded [`Range`] without extending [`Sequencer`].
pub trait CountRange<T: CountCarrier>: Sequencer {
    fn count_range<A>(
        handle: &Handle<Self, T>,
        projection: CountProjection,
        upper: usize,
    ) -> Range<A>;
}

/// Host-readable runtime count carrier for device evaluation.
pub trait ScalarCount: CountCarrier {
    fn count_at(&self, index: usize) -> usize;
}

/// Stack-only non-negative `i32` scalar count carrier compatible with device MIR lowering.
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiled and untiled coordinates resolve matching runtime values and symbolic expressions.
    #[test]
    fn tracks_eval_and_symbolic_coordinates() {
        let rows = Range::<Row>::new(128);
        assert_eq!(rows.len(), 128);
        assert!(!rows.is_empty());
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

        let tiled = Range::<Row>::new(65).tiled::<64>();
        assert_eq!(tiled.len(), 2);
        assert_eq!((tiled.end - 1).value(), 1);

        let step = Index::<Tile<Row, 64>>::loop_var(3, Tile::<Row, 64>::VAR);
        assert_eq!((step + 1).value(), 4);
        assert_eq!(
            (step + 1).expr(Tile::<Row, 64>::NAME),
            IdxExpr::Loop {
                var: "t".to_owned(),
                stride: 1,
                off: 1,
            }
        );

        let fixed = Index::<Out>::constant(2);
        assert_eq!((fixed + 3).value(), 5);
        assert_eq!((fixed + 3).expr(Out::NAME), IdxExpr::Const { value: 5 });

        let affine_loop = Index::<Layer>::loop_var(4, Layer::VAR).affine::<Layer>(2, 3);
        assert_eq!(affine_loop.value(), 11);
        assert_eq!(
            affine_loop.expr(Layer::NAME),
            IdxExpr::Loop {
                var: "l".to_owned(),
                stride: 2,
                off: 3,
            }
        );
        let chained = affine_loop.affine::<Out>(3, -1);
        assert_eq!(chained.value(), 32);
        assert_eq!(
            chained.expr(Out::NAME),
            IdxExpr::Loop {
                var: "l".to_owned(),
                stride: 6,
                off: 8,
            }
        );
        let affine_const = fixed.affine::<Out>(3, -1);
        assert_eq!(affine_const.value(), 5);
        assert_eq!(affine_const.expr(Out::NAME), IdxExpr::Const { value: 5 });
    }

    /// All four `Condition` variants evaluate consistently on untiled and tiled ranges.
    #[test]
    fn evaluates_branch_conditions() {
        let layers = Range::<Layer>::new(4);
        assert!(
            Condition::AtMost {
                range: layers,
                threshold: 4,
            }
            .eval()
        );
        assert!(
            !Condition::AtMost {
                range: layers,
                threshold: 3,
            }
            .eval()
        );

        let mid = Index::<Layer>::loop_var(2, Layer::VAR);
        let last = Index::<Layer>::loop_var(3, Layer::VAR);
        assert!(
            Condition::HasNext {
                index: mid,
                range: layers,
            }
            .eval()
        );
        assert!(
            !Condition::HasNext {
                index: last,
                range: layers,
            }
            .eval()
        );
        assert!(
            Condition::Eq {
                index: mid,
                value: 2,
            }
            .eval()
        );
        assert!(
            !Condition::Eq {
                index: last,
                value: 2,
            }
            .eval()
        );
        assert!(Condition::Even { index: mid }.eval());
        assert!(!Condition::Even { index: last }.eval());

        let zero = Range::<Reduce>::new(0);
        assert!(zero.is_empty());
        assert!(
            !Condition::HasNext {
                index: zero.start,
                range: zero,
            }
            .eval()
        );
    }

    /// Count projections and scalar count carriers clamp negatives and apply ceiling division.
    #[test]
    fn projects_and_validates_count_carriers() {
        let proj = CountProjection::ceil_div(0, 64);
        assert_eq!(proj.index(), 0);
        assert_eq!(proj.unit(), 64);
        assert_eq!(proj.apply(0), 0);
        assert_eq!(proj.apply(65), 2);

        let floor = CountProjection::floor_div(1, 8);
        assert_eq!(floor.index(), 1);
        assert_eq!(floor.unit(), 8);
        assert_eq!(floor.apply(23), 2);
        assert_eq!(floor.apply(24), 3);

        let rem = CountProjection::rem(2, 8);
        assert_eq!(rem.index(), 2);
        assert_eq!(rem.unit(), 8);
        assert_eq!(rem.apply(23), 7);
        assert_eq!(rem.apply(24), 0);

        let floor_range = Range::<Row>::bounded_count(23, ValId(4), floor, 16);
        assert_eq!(floor_range.len(), 2);
        assert_eq!(
            floor_range.end.expr(Row::NAME),
            IdxExpr::Count {
                value: ValId(4),
                projection: floor,
                upper: 16,
                off: 0,
            }
        );
        let rem_range = Range::<Row>::bounded_count(23, ValId(5), rem, 8);
        assert_eq!(rem_range.len(), 7);
        assert_eq!(
            rem_range.end.expr(Row::NAME),
            IdxExpr::Count {
                value: ValId(5),
                projection: rem,
                upper: 8,
                off: 0,
            }
        );

        let neg = DeviceScalarCount::new(-7);
        assert_eq!(neg.value(), 0);
        assert_eq!(neg.count_at(0), 0);

        let pos = DeviceScalarCount::new(130);
        assert_eq!(pos.count_at(0), 130);

        let staged = StagedCount::<m![1]>::new(vec![12]);
        assert_eq!(staged.values(), &[12]);
        assert_eq!(staged.count_at(0), 12);
    }
}
