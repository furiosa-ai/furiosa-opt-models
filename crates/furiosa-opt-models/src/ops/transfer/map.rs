//! Compile-time structural reflection of `furiosa_mapping::M` expressions.

use core::any::type_name;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

const MAX_ATOMS: usize = 32;

/// One normalized axis digit or broadcast factor inside a compile-time mapping.
#[derive(Clone, Copy, Debug)]
pub struct ConstAtom {
    pub axis: &'static str,
    pub ident: Ident,
    pub full_size: usize,
    pub stride: usize,
    pub extent: usize,
    pub padded: bool,
}

impl ConstAtom {
    const EMPTY: Self = Self {
        axis: "",
        ident: Ident::new("B"),
        full_size: 1,
        stride: 0,
        extent: 1,
        padded: false,
    };
}

/// Fixed-capacity compile-time representation of a `furiosa_mapping::M` expression.
#[derive(Clone, Copy, Debug)]
pub struct ConstMap {
    atoms: [ConstAtom; MAX_ATOMS],
    len: usize,
}

impl ConstMap {
    pub const fn unit() -> Self {
        Self {
            atoms: [ConstAtom::EMPTY; MAX_ATOMS],
            len: 0,
        }
    }

    pub const fn broadcast(extent: usize) -> Self {
        let mut map = Self::unit();
        map.push(ConstAtom {
            axis: "",
            ident: Ident::new("B"),
            full_size: 1,
            stride: 0,
            extent,
            padded: false,
        });
        map
    }

    pub const fn padding(extent: usize) -> Self {
        let mut map = Self::unit();
        map.push(ConstAtom {
            axis: "",
            ident: Ident::new("P"),
            full_size: 1,
            stride: 0,
            extent,
            padded: true,
        });
        map
    }

    pub const fn symbol<A: AxisName>() -> Self {
        let mut map = Self::unit();
        map.push(ConstAtom {
            axis: type_name::<A>(),
            ident: A::NAME,
            full_size: A::SIZE,
            stride: 1,
            extent: A::SIZE,
            padded: false,
        });
        map
    }

    pub const fn size(&self) -> usize {
        let mut prod = 1;
        let mut i = 0;
        while i < self.len {
            prod *= self.atoms[i].extent;
            i += 1;
        }
        prod
    }

    pub const fn eq(self, other: Self) -> bool {
        if self.len != other.len {
            return false;
        }
        let mut i = 0;
        while i < self.len {
            let (a, b) = (self.atoms[i], other.atoms[i]);
            if !str_eq(a.axis, b.axis)
                || a.stride != b.stride
                || a.extent != b.extent
                || a.padded != b.padded
            {
                return false;
            }
            i += 1;
        }
        true
    }

    const fn disjoint_atom(self, atom: ConstAtom) -> bool {
        if atom.axis.is_empty() {
            return true;
        }
        let mut j = 0;
        while j < self.len {
            let b = self.atoms[j];
            if str_eq(atom.axis, b.axis) {
                let (a_end, b_end) = (atom.stride * atom.extent, b.stride * b.extent);
                if a_end > b.stride && b_end > atom.stride {
                    return false;
                }
            }
            j += 1;
        }
        true
    }

    pub const fn matches_broadcast(self, dst: Self, in_slice: Self, in_time: Self) -> bool {
        if self.len != dst.len {
            return false;
        }
        let mut i = 0;
        while i < self.len {
            let (a, b) = (self.atoms[i], dst.atoms[i]);
            let same = str_eq(a.axis, b.axis)
                && a.stride == b.stride
                && a.extent == b.extent
                && a.padded == b.padded;
            let bcast = a.axis.is_empty()
                && !a.padded
                && a.extent == b.extent
                && in_slice.disjoint_atom(b)
                && in_time.disjoint_atom(b);
            if !same && !bcast {
                return false;
            }
            i += 1;
        }
        true
    }

    /// True when no named axis digit in `self` overlaps any named digit in `other`.
    pub const fn disjoint(self, other: Self) -> bool {
        let mut i = 0;
        while i < self.len {
            if !other.disjoint_atom(self.atoms[i]) {
                return false;
            }
            i += 1;
        }
        true
    }

    pub const fn is_broadcast_only(self) -> bool {
        let mut i = 0;
        while i < self.len {
            if !self.atoms[i].axis.is_empty() {
                return false;
            }
            i += 1;
        }
        true
    }

    /// True when every named atom in `sub` is covered by `self`, ignoring broadcasts in `sub`.
    pub const fn covers_named(self, sub: Self) -> bool {
        let mut i = 0;
        while i < sub.len {
            if !sub.atoms[i].axis.is_empty() && !self.contains_atom(sub.atoms[i]) {
                return false;
            }
            i += 1;
        }
        true
    }

    /// First named axis in `self` absent from `other`, preferring `local_extent > 1` over unit axes.
    pub const fn disjoint_axis(self, other: Self) -> Option<(Ident, usize, usize)> {
        let mut unit = None;
        let mut i = 0;
        while i < self.len {
            let atom = self.atoms[i];
            if !atom.axis.is_empty() && !other.has_axis(atom.axis) {
                let ext = self.axis_extent(atom.axis);
                if ext > 1 {
                    return Some((atom.ident, atom.full_size, ext));
                }
                if ext == 1 && unit.is_none() {
                    unit = Some((atom.ident, atom.full_size, ext));
                }
            }
            i += 1;
        }
        unit
    }

    /// First named axis in `self` absent from `other` whose local extent divides `cap`, preferring extent > 1.
    pub const fn disjoint_axis_dividing(
        self,
        other: Self,
        cap: usize,
    ) -> Option<(Ident, usize, usize)> {
        let mut unit = None;
        let mut i = 0;
        while i < self.len {
            let atom = self.atoms[i];
            if !atom.axis.is_empty() && !other.has_axis(atom.axis) {
                let ext = self.axis_extent(atom.axis);
                if ext > 1 && ext == atom.full_size && cap.is_multiple_of(ext) {
                    return Some((atom.ident, atom.full_size, ext));
                }
                if ext == 1 && unit.is_none() {
                    unit = Some((atom.ident, atom.full_size, ext));
                }
            }
            i += 1;
        }
        unit
    }

    pub const fn scaled_axis(self, other: Self, scale: usize) -> Option<(Ident, usize, usize)> {
        let mut i = 0;
        while i < self.len {
            let atom = self.atoms[i];
            if !atom.axis.is_empty() {
                let local = self.axis_extent(atom.axis);
                if other.axis_extent(atom.axis) == local * scale {
                    return Some((atom.ident, atom.full_size, local));
                }
            }
            i += 1;
        }
        None
    }

    /// Resolves `(ident, full_size, local_half, inner_after)` for gathering `chips` copies of one
    /// axis in `self` into a contiguous axis inside `hbm`, preserving any leading outer prefix.
    pub const fn join_axis(self, hbm: Self, chips: usize) -> Option<(Ident, usize, usize, usize)> {
        let mut i = 0;
        while i < self.len {
            let atom = self.atoms[i];
            if !atom.axis.is_empty() && !hbm.has_axis(atom.axis) {
                let half = self.axis_extent(atom.axis);
                if let Some(inner) = self.trailing_after(hbm, "", chips * half) {
                    return Some((atom.ident, atom.full_size, half, inner));
                }
            }
            i += 1;
        }
        let mut i = 0;
        while i < self.len {
            let atom = self.atoms[i];
            if !atom.axis.is_empty() {
                let half = self.axis_extent(atom.axis);
                if hbm.axis_extent(atom.axis) == half * chips
                    && let Some(inner) = self.trailing_after(hbm, atom.axis, chips * half)
                {
                    return Some((atom.ident, atom.full_size, half, inner));
                }
            }
            i += 1;
        }
        None
    }

    const fn trailing_after(self, hbm: Self, axis: &'static str, extent: usize) -> Option<usize> {
        let mut i = 0;
        while i < hbm.len {
            let atom = hbm.atoms[i];
            let matched = if axis.is_empty() {
                !atom.axis.is_empty() && !self.has_axis(atom.axis)
            } else {
                str_eq(atom.axis, axis)
            };
            if matched && atom.extent == extent {
                let mut inner = 1;
                let mut j = i + 1;
                while j < hbm.len {
                    inner *= hbm.atoms[j].extent;
                    j += 1;
                }
                return Some(inner);
            }
            i += 1;
        }
        None
    }

    pub const fn has_axis(self, axis: &'static str) -> bool {
        let mut i = 0;
        while i < self.len {
            if str_eq(self.atoms[i].axis, axis) {
                return true;
            }
            i += 1;
        }
        false
    }

    pub const fn shares_axis(self, other: Self) -> bool {
        let mut i = 0;
        while i < self.len {
            if !self.atoms[i].axis.is_empty() && other.has_axis(self.atoms[i].axis) {
                return true;
            }
            i += 1;
        }
        false
    }

    const fn axis_position(self, axis: &'static str) -> Option<usize> {
        let mut i = 0;
        while i < self.len {
            if str_eq(self.atoms[i].axis, axis) {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    pub const fn descending_strides(self) -> bool {
        let mut i = 0;
        while i < self.len {
            let a = self.atoms[i];
            if !a.axis.is_empty() && !a.padded {
                let mut j = i + 1;
                while j < self.len {
                    let b = self.atoms[j];
                    if !b.axis.is_empty()
                        && !b.padded
                        && str_eq(a.axis, b.axis)
                        && a.stride <= b.stride
                    {
                        return false;
                    }
                    j += 1;
                }
            }
            i += 1;
        }
        true
    }

    pub const fn preserves_row_major_order(self, chunk: Self) -> bool {
        let mut last_pos = 0;
        let mut i = 0;
        while i < chunk.len {
            let a = chunk.atoms[i];
            if !a.axis.is_empty()
                && !a.padded
                && let Some(pos) = self.axis_position(a.axis)
            {
                if pos < last_pos {
                    return false;
                }
                if pos == last_pos {
                    let mut prev = i;
                    while prev > 0 {
                        prev -= 1;
                        let p = chunk.atoms[prev];
                        if !p.axis.is_empty() && !p.padded && str_eq(p.axis, a.axis) {
                            if p.stride <= a.stride {
                                return false;
                            }
                            break;
                        }
                    }
                }
                last_pos = pos;
            }
            i += 1;
        }
        true
    }

    pub const fn axis_extent(self, axis: &'static str) -> usize {
        let mut prod = 1;
        let mut i = 0;
        while i < self.len {
            if str_eq(self.atoms[i].axis, axis) {
                prod *= self.atoms[i].extent;
            }
            i += 1;
        }
        prod
    }

    /// True when `dst` shrinks only digits of `axis` while preserving all other named atoms.
    pub const fn reduces_only_axis(self, dst: Self, axis: &'static str) -> bool {
        let (src_ext, dst_ext) = (self.axis_extent(axis), dst.axis_extent(axis));
        if src_ext <= 1 || dst_ext >= src_ext {
            return false;
        }
        let mut i = 0;
        let mut j = 0;
        while i < self.len || j < dst.len {
            while i < self.len
                && (self.atoms[i].axis.is_empty() || str_eq(self.atoms[i].axis, axis))
            {
                i += 1;
            }
            while j < dst.len && (dst.atoms[j].axis.is_empty() || str_eq(dst.atoms[j].axis, axis)) {
                j += 1;
            }
            if i == self.len && j == dst.len {
                break;
            }
            if i == self.len || j == dst.len {
                return false;
            }
            let (a, b) = (self.atoms[i], dst.atoms[j]);
            if !str_eq(a.axis, b.axis) || a.stride != b.stride || a.extent != b.extent {
                return false;
            }
            i += 1;
            j += 1;
        }
        let mut k = 0;
        while k < dst.len {
            if str_eq(dst.atoms[k].axis, axis) && !self.contains_atom(dst.atoms[k]) {
                return false;
            }
            k += 1;
        }
        true
    }

    /// True when every named axis in `self` appears in `a`, `b`, or `c`.
    pub const fn axes_in(self, a: Self, b: Self, c: Self) -> bool {
        let mut i = 0;
        while i < self.len {
            let axis = self.atoms[i].axis;
            if !axis.is_empty() && !a.has_axis(axis) && !b.has_axis(axis) && !c.has_axis(axis) {
                return false;
            }
            i += 1;
        }
        true
    }

    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    pub const fn contains_atom(self, atom: ConstAtom) -> bool {
        if atom.axis.is_empty() {
            let mut i = 0;
            while i < self.len {
                if self.atoms[i].axis.is_empty() && self.atoms[i].extent >= atom.extent {
                    return true;
                }
                i += 1;
            }
            return false;
        }
        let target_end = atom.stride * atom.extent;
        let mut pos = atom.stride;
        while pos < target_end {
            let mut next = pos;
            let mut i = 0;
            while i < self.len {
                let b = self.atoms[i];
                if str_eq(atom.axis, b.axis) {
                    let b_end = b.stride * b.extent;
                    if b.stride <= pos && b_end > next {
                        next = b_end;
                    }
                }
                i += 1;
            }
            if next == pos {
                return false;
            }
            pos = next;
        }
        true
    }

    pub const fn contains_map(self, sub: Self) -> bool {
        let mut i = 0;
        while i < sub.len {
            if !self.contains_atom(sub.atoms[i]) {
                return false;
            }
            i += 1;
        }
        true
    }

    pub const fn split_leading_disjoint(self, other: Self) -> (Self, Self) {
        let mut head = Self::unit();
        let mut tail = Self::unit();
        let mut i = 0;
        while i < self.len && other.disjoint_atom(self.atoms[i]) {
            head.push(self.atoms[i]);
            i += 1;
        }
        while i < self.len {
            tail.push(self.atoms[i]);
            i += 1;
        }
        (head, tail)
    }

    pub const fn split_trailing_disjoint(self, other: Self) -> (Self, Self) {
        let mut split = self.len;
        while split > 0 && other.disjoint_atom(self.atoms[split - 1]) {
            split -= 1;
        }
        let mut head = Self::unit();
        let mut tail = Self::unit();
        let mut i = 0;
        while i < split {
            head.push(self.atoms[i]);
            i += 1;
        }
        while i < self.len {
            tail.push(self.atoms[i]);
            i += 1;
        }
        (head, tail)
    }

    /// Product of leading atoms in `self` whose axes are disjoint from `other`.
    pub const fn leading_disjoint_size(self, other: Self) -> usize {
        let mut prod = 1;
        let mut i = 0;
        while i < self.len {
            let atom = self.atoms[i];
            if !other.disjoint_atom(atom) {
                break;
            }
            prod *= atom.extent;
            i += 1;
        }
        prod
    }

    /// Product of trailing atoms in `self` whose axes are disjoint from `other`.
    pub const fn trailing_disjoint_size(self, other: Self) -> usize {
        let mut prod = 1;
        let mut i = self.len;
        while i > 0 {
            i -= 1;
            let atom = self.atoms[i];
            if !other.disjoint_atom(atom) {
                break;
            }
            prod *= atom.extent;
        }
        prod
    }

    pub const fn concat(mut self, rhs: Self) -> Self {
        let mut i = 0;
        while i < rhs.len {
            self.push(rhs.atoms[i]);
            i += 1;
        }
        self
    }

    /// Splits `self` into `(outer, inner)` with `inner.size() == factor`, or `None` if indivisible.
    pub const fn try_split_inner(self, factor: usize) -> Option<(Self, Self)> {
        let total = self.size();
        if factor == 0 || !total.is_multiple_of(factor) {
            return None;
        }
        if factor == 1 {
            return Some((self, Self::unit()));
        }
        if factor == total {
            return Some((Self::unit(), self));
        }
        let mut out_rev = [ConstAtom::EMPTY; MAX_ATOMS];
        let mut out_len = 0;
        let mut in_rev = [ConstAtom::EMPTY; MAX_ATOMS];
        let mut in_len = 0;
        let mut rem = factor;
        let mut i = self.len;
        while i > 0 {
            i -= 1;
            let atom = self.atoms[i];
            if rem == 1 {
                out_rev[out_len] = atom;
                out_len += 1;
            } else if rem.is_multiple_of(atom.extent) {
                in_rev[in_len] = atom;
                in_len += 1;
                rem /= atom.extent;
            } else if atom.extent.is_multiple_of(rem) {
                in_rev[in_len] = ConstAtom {
                    axis: atom.axis,
                    ident: atom.ident,
                    full_size: atom.full_size,
                    stride: atom.stride,
                    extent: rem,
                    padded: atom.padded,
                };
                in_len += 1;
                out_rev[out_len] = ConstAtom {
                    axis: atom.axis,
                    ident: atom.ident,
                    full_size: atom.full_size,
                    stride: atom.stride * rem,
                    extent: atom.extent / rem,
                    padded: atom.padded,
                };
                out_len += 1;
                rem = 1;
            } else {
                return None;
            }
        }
        if rem != 1 {
            return None;
        }
        Some((
            from_reversed(&out_rev, out_len),
            from_reversed(&in_rev, in_len),
        ))
    }

    /// Splits `self` into `(outer, inner)` with `inner.size() == factor`.
    pub const fn split_inner(self, factor: usize) -> (Self, Self) {
        match self.try_split_inner(factor) {
            Some(parts) => parts,
            None => panic!("split factor must divide mapping cleanly"),
        }
    }

    const fn push(&mut self, atom: ConstAtom) {
        if atom.extent == 1 {
            return;
        }
        if self.len > 0 {
            let prev = self.atoms[self.len - 1];
            if prev.axis.is_empty() && atom.axis.is_empty() && prev.padded == atom.padded {
                self.atoms[self.len - 1].extent *= atom.extent;
                return;
            }
            if !prev.axis.is_empty()
                && str_eq(prev.axis, atom.axis)
                && prev.stride == atom.stride * atom.extent
            {
                self.atoms[self.len - 1].stride = atom.stride;
                self.atoms[self.len - 1].extent *= atom.extent;
                return;
            }
        }
        assert!(self.len < MAX_ATOMS, "mapping exceeds ConstMap capacity");
        self.atoms[self.len] = atom;
        self.len += 1;
    }
}

/// Compile-time structural reflection for every `furiosa_mapping::M` expression.
pub trait ConstMapping: M + 'static {
    type Live: M;
    const MAP: ConstMap;
}

impl<const SIZE: usize> ConstMapping for Broadcast<SIZE> {
    type Live = Broadcast<1>;
    const MAP: ConstMap = ConstMap::broadcast(SIZE);
}

impl<S: AxisName> ConstMapping for Symbol<S> {
    type Live = Self;
    const MAP: ConstMap = ConstMap::symbol::<S>();
}

impl<L: ConstMapping, R: ConstMapping> ConstMapping for Pair<L, R> {
    type Live = Pair<L::Live, R::Live>;
    const MAP: ConstMap = L::MAP.concat(R::MAP);
}

impl<L: ConstMapping, F: Count + 'static> ConstMapping for Stride<L, F> {
    type Live = Self;
    const MAP: ConstMap = L::MAP.split_inner(F::SIZE).0;
}

impl<L: ConstMapping, F: Count + 'static> ConstMapping for Modulo<L, F> {
    type Live = Self;
    const MAP: ConstMap = L::MAP.split_inner(F::SIZE).1;
}

impl<L: ConstMapping, F: Count + 'static> ConstMapping for Resize<L, F> {
    type Live = Self;
    const MAP: ConstMap = L::MAP.split_inner(F::SIZE).1;
}

impl<L: ConstMapping, F: Count + 'static, const KIND: PaddingKind> ConstMapping
    for Padding<L, F, KIND>
{
    type Live = L::Live;
    const MAP: ConstMap = if F::SIZE == L::SIZE {
        L::MAP
    } else if L::SIZE == 1 {
        ConstMap::padding(F::SIZE)
    } else if F::SIZE.is_multiple_of(L::SIZE) {
        ConstMap::padding(F::SIZE / L::SIZE).concat(L::MAP)
    } else {
        ConstMap::padding(F::SIZE)
    };
}

/// Single-axis mapping (`Symbol`, `Modulo`, `Stride`, `Resize`, or `Padding`) exposing its base
/// `AxisName` for reductions.
pub trait AxisFactor: ConstMapping {
    type Axis: AxisName;
}

impl<A: AxisName> AxisFactor for Symbol<A> {
    type Axis = A;
}

impl<L: AxisFactor, F: Count + 'static> AxisFactor for Modulo<L, F> {
    type Axis = L::Axis;
}

impl<L: AxisFactor, F: Count + 'static> AxisFactor for Stride<L, F> {
    type Axis = L::Axis;
}

impl<L: AxisFactor, F: Count + 'static> AxisFactor for Resize<L, F> {
    type Axis = L::Axis;
}

impl<L: AxisFactor, F: Count + 'static, const KIND: PaddingKind> AxisFactor
    for Padding<L, F, KIND>
{
    type Axis = L::Axis;
}

/// `AxisName` carrying the static size of any mapping `E`, usable as a `Count` factor.
#[derive(Clone, Debug)]
pub struct SizeOf<E>(PhantomData<E>);

impl<E: M + 'static> AxisName for SizeOf<E> {
    const NAME: Ident = Ident::new("SizeOf");
    const SIZE: usize = E::SIZE;
}

const fn from_reversed(buf: &[ConstAtom; MAX_ATOMS], len: usize) -> ConstMap {
    let mut map = ConstMap::unit();
    let mut i = len;
    while i > 0 {
        i -= 1;
        map.push(buf[i]);
    }
    map
}

const fn str_eq(a: &str, b: &str) -> bool {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    if ab.len() != bb.len() {
        return false;
    }
    let mut i = 0;
    while i < ab.len() {
        if ab[i] != bb[i] {
            return false;
        }
        i += 1;
    }
    true
}
