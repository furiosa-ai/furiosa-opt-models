//! What a mapping places where that is no product of digits: padding to no multiple of what is
//! inside, as in `m![A # 8]` where `A` is 3, and any other cut through digits.

use core::any::TypeId;

use furiosa_opt_std::prelude::*;

use super::relate::{has_axis, has_bottom, has_distinct_digits, pads, renames};

/// A mapping whose uneven parts are known by more than their size.
pub trait Cells: M + 'static {
    const PLACED: Placed;
}

impl<const SIZE: usize> Cells for Broadcast<SIZE> {
    const PLACED: Placed = Placed::typed::<Self>();
}

impl<A: AxisName> Cells for Symbol<A> {
    const PLACED: Placed = Placed::typed::<Self>();
}

impl<L: M + 'static, F: Count + 'static> Cells for Stride<L, F> {
    const PLACED: Placed = Placed::typed::<Self>();
}

impl<L: M + 'static, F: Count + 'static> Cells for Modulo<L, F> {
    const PLACED: Placed = Placed::typed::<Self>();
}

impl<L: M + 'static, F: Count + 'static> Cells for Resize<L, F> {
    const PLACED: Placed = Placed::typed::<Self>();
}

impl<L: M + 'static, F: Count + 'static, const KIND: PaddingKind> Cells for Padding<L, F, KIND> {
    const PLACED: Placed = if opaques(Self::CONST) > 0 && opaques(L::CONST) == 0 && L::SIZE > 0 {
        Placed::part(
            Self::SIZE,
            Uneven::Padded {
                live: L::CONST,
                kind: KIND,
            },
        )
    } else {
        Placed::typed::<Self>()
    };
}

impl<L: Cells, R: Cells> Cells for Pair<L, R> {
    const PLACED: Placed = L::PLACED.concat(R::PLACED);
}

/// A part of a mapping that is no product of digits.
#[derive(Clone, Copy, Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "a constant holds no box, and only constants are of this type"
)]
enum Uneven {
    /// `live`, once, then padding.
    Padded {
        live: ConstMapping,
        kind: PaddingKind,
    },
    /// The cells of a type, which may be of any axis.
    Typed(TypeId),
    /// Any cells.
    Unknown,
}

/// The uneven parts that one mapping may have.
const PARTS: usize = 4;

/// The factors of a mapping, and what is in each [`Factor::Opaque`] of them.
#[derive(Clone, Copy, Debug)]
pub struct Placed {
    map: ConstMapping,
    /// One for each opaque factor of `map`, outermost first.
    parts: [Uneven; PARTS],
    len: usize,
}

impl Placed {
    /// The factors of `T`, of whose uneven parts nothing is known.
    pub(crate) const fn of<T: M>() -> Self {
        Self {
            map: T::CONST,
            parts: [Uneven::Unknown; PARTS],
            len: opaques(T::CONST),
        }
    }

    /// The factors of `T`, or `T` as one uneven part.
    const fn typed<T: M + 'static>() -> Self {
        if opaques(T::CONST) == 0 {
            Self::of::<T>()
        } else {
            Self::part(T::SIZE, Uneven::Typed(TypeId::of::<T>()))
        }
    }

    const fn part(extent: usize, part: Uneven) -> Self {
        let map = ConstMapping::of(Factor::Opaque { extent });
        Self {
            map,
            parts: [part; PARTS],
            len: opaques(map),
        }
    }

    /// The mapping `m![self, inner]`.
    pub(crate) const fn concat(mut self, inner: Self) -> Self {
        self.map = self.map.concat(inner.map);
        let mut i = 0;
        while i < inner.len {
            self.parts[self.len] = inner.parts[i];
            self.len += 1;
            i += 1;
        }
        self
    }

    /// Whether `to` [names](renames) the elements of a tensor of this mapping where they lie.
    ///
    /// An uneven part of `to` lies over one of its size here, or over factors that make it up: what
    /// is inside names the first of the elements there, and the rest may be taken for its padding.
    pub(crate) const fn renames<const WRITES: bool>(self, to: Self) -> bool {
        let (mut from, mut named) = (self.map, to.map);
        // The digits here that each part of `to` lies over.
        let mut under = [ConstMapping::unit(); PARTS];
        let (mut n, mut matched) = (0, 0);
        while n < to.len {
            let (outer, extent, inner) = Self::split_opaque(named);
            let Some((above, rest)) = from.try_split_tail(extent * inner.size()) else {
                return false;
            };
            let Some((held, below)) = rest.try_split_tail(inner.size()) else {
                return false;
            };
            let fits = if opaques(held) == 0 {
                under[n] = held;
                to.parts[n].covers::<WRITES>(held, has_bottom(below))
            } else {
                let at = matched + opaques(above);
                if opaques(held) > 1 || held.factors().len() > 1 || at >= self.len {
                    return false;
                }
                under[n] = self.parts[at].names();
                matched += 1;
                self.parts[at].fits::<WRITES>(to.parts[n])
            };
            let dead = has_bottom(held) || to.parts[n].has_bottom();
            if !fits {
                return false;
            }
            // The part is settled, and so is a pair of equal factors in its place.
            let settled = ConstMapping::of(if dead {
                let kind = PaddingKind::Bottom;
                Factor::Padding { kind, extent }
            } else {
                Factor::Copies { extent }
            });
            from = above.concat(settled).concat(below);
            named = outer.concat(settled).concat(inner);
            n += 1;
        }
        renames::<WRITES>(from, named) && self.keeps_names(to, from, named, under)
    }

    /// Whether some of its cells may be padding that may not be read.
    pub(crate) const fn has_bottom(self) -> bool {
        let (mut found, mut i) = (has_bottom(self.map), 0);
        while i < self.len {
            found |= self.parts[i].has_bottom();
            i += 1;
        }
        found
    }

    /// The factors outside the outermost opaque one of `map`, its extent, and those inside.
    const fn split_opaque(map: ConstMapping) -> (ConstMapping, usize, ConstMapping) {
        let (mut outer, mut inner) = (ConstMapping::unit(), ConstMapping::unit());
        let (mut extent, mut i) = (1, 0);
        while i < map.factors().len() {
            let factor = map.factors()[i];
            if extent > 1 {
                inner = inner.concat(ConstMapping::of(factor));
            } else if matches!(factor, Factor::Opaque { .. }) {
                extent = factor.extent();
            } else {
                outer = outer.concat(ConstMapping::of(factor));
            }
            i += 1;
        }
        (outer, extent, inner)
    }

    /// Whether `to` names no digit twice, nor one that lies elsewhere here: `from` and `named` are
    /// the factors beside the parts of `to`, and `under` the digits that each of those lies over.
    const fn keeps_names(
        self,
        to: Self,
        from: ConstMapping,
        named: ConstMapping,
        under: [ConstMapping; PARTS],
    ) -> bool {
        if !has_distinct_digits(self.names()) || !has_distinct_digits(to.names()) {
            return false;
        }
        let mut n = 0;
        while n < to.len {
            let names = to.parts[n].names();
            if overlap(from, names) || overlap(under[n], named) {
                return false;
            }
            let mut other = 0;
            while other < to.len {
                if other != n && overlap(under[other], names) {
                    return false;
                }
                other += 1;
            }
            // Its cells may be of any axis but one that lies beside them already.
            if matches!(to.parts[n], Uneven::Typed(_)) && !self.holds_axes(to) {
                return false;
            }
            n += 1;
        }
        true
    }

    /// Whether every axis of `to` is one here.
    const fn holds_axes(self, to: Self) -> bool {
        let (held, names) = (self.names(), to.names());
        let mut i = 0;
        while i < names.factors().len() {
            let name = names.factors()[i];
            if matches!(name, Factor::Axis { .. }) && !has_axis(held, name) {
                return false;
            }
            i += 1;
        }
        true
    }

    /// The digits of the mapping, those of its uneven parts too.
    const fn names(self) -> ConstMapping {
        let (mut names, mut i, mut part) = (ConstMapping::unit(), 0, 0);
        while i < self.map.factors().len() {
            let factor = self.map.factors()[i];
            match factor {
                Factor::Axis { .. } => names = names.concat(ConstMapping::of(factor)),
                Factor::Opaque { .. } => {
                    names = names.concat(self.parts[part].names());
                    part += 1;
                }
                Factor::Copies { .. } | Factor::Padding { .. } => {}
            }
            i += 1;
        }
        names
    }
}

impl Uneven {
    /// Whether cells of this part are what `to` says, both of one size.
    const fn fits<const WRITES: bool>(self, to: Self) -> bool {
        match (self, to) {
            (
                Self::Padded { live, kind },
                Self::Padded {
                    live: named,
                    kind: read,
                },
            ) => {
                let padding = Factor::Padding { kind, extent: 2 };
                live.size() == named.size()
                    && renames::<WRITES>(live, named)
                    && pads::<WRITES>(padding, read, false)
            }
            (Self::Typed(from), Self::Typed(to)) => from == to,
            _ => false,
        }
    }

    /// Whether the elements of `held` are what this part says, both of one size; some cells inside them
    /// may not be read where those are `dead`.
    const fn covers<const WRITES: bool>(self, held: ConstMapping, dead: bool) -> bool {
        let Self::Padded { live, kind } = self else {
            return false;
        };
        let mut i = 0;
        while i < held.factors().len() {
            if !pads::<WRITES>(held.factors()[i], kind, dead) {
                return false;
            }
            i += 1;
        }
        match held.try_prefix(live.size()) {
            Some(first) => renames::<WRITES>(first, live),
            None => false,
        }
    }

    const fn names(self) -> ConstMapping {
        match self {
            Self::Padded { live, .. } => live,
            Self::Typed(_) | Self::Unknown => ConstMapping::unit(),
        }
    }

    /// Whether some of its cells may be padding that may not be read.
    const fn has_bottom(self) -> bool {
        match self {
            Self::Padded { live, kind } => matches!(kind, PaddingKind::Bottom) || has_bottom(live),
            Self::Typed(_) | Self::Unknown => true,
        }
    }
}

const fn opaques(map: ConstMapping) -> usize {
    let (mut count, mut i) = (0, 0);
    while i < map.factors().len() {
        count += matches!(map.factors()[i], Factor::Opaque { .. }) as usize;
        i += 1;
    }
    count
}

/// Whether a digit of `part` lies in `map` too. An axis of one's name and another size is another.
const fn overlap(map: ConstMapping, part: ConstMapping) -> bool {
    let mut i = 0;
    while i < part.factors().len() {
        let digit = part.factors()[i];
        if has_axis(map, digit) && !map.disjoint(ConstMapping::of(digit)) {
            return true;
        }
        i += 1;
    }
    false
}
