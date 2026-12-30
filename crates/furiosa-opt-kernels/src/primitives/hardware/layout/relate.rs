//! What two mappings have in common: the axes, the copies and the digits of each.

use furiosa_opt_std::prelude::*;

use super::map::{ConstAtom, ConstMap};

impl ConstMap {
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

    pub const fn shares_axis(self, other: Self) -> bool {
        let mut i = 0;
        while i < self.len {
            if self.atoms[i].named && other.holds(self.atoms[i]) {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Whether `dst` is `self` with its copies named by axes that nothing else depends on: neither
    /// another digit of `dst` nor `held`, what the levels beside it name.
    pub const fn names_copies(self, dst: Self, held: Self) -> bool {
        let (mut at, mut copies) = (0, 1);
        let mut i = 0;
        while i < dst.len {
            let name = dst.atoms[i];
            i += 1;
            if copies == 1 {
                if at == self.len {
                    return false;
                }
                let atom = self.atoms[at];
                at += 1;
                if atom.eq(name) {
                    continue;
                }
                if atom.named || atom.is_padding() {
                    return false;
                }
                copies = atom.extent;
            }
            let (outer, inner) = dst.split_at(i - 1);
            if name.is_padding()
                || !copies.is_multiple_of(name.extent)
                || !held.disjoint_atom(name)
                || !outer.disjoint_atom(name)
                || !inner.split_at(1).1.disjoint_atom(name)
            {
                return false;
            }
            copies /= name.extent;
        }
        copies == 1 && at == self.len
    }

    pub(crate) const fn matches_broadcast(self, dst: Self, in_slice: Self, in_time: Self) -> bool {
        if self.len != dst.len {
            return false;
        }
        let mut i = 0;
        while i < self.len {
            let (a, b) = (self.atoms[i], dst.atoms[i]);
            let bcast = !a.named
                && !a.is_padding()
                && a.extent == b.extent
                && in_slice.disjoint_atom(b)
                && in_time.disjoint_atom(b);
            if !a.eq(b) && !bcast {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Whether more than one copy of the axes lies in `self`.
    pub(crate) const fn has_copies(self) -> bool {
        let mut i = 0;
        while i < self.len {
            let atom = self.atoms[i];
            if !atom.named && !atom.is_padding() && atom.extent > 1 {
                return true;
            }
            i += 1;
        }
        false
    }

    /// True when `dst` shrinks only digits of `A` while preserving all other named atoms.
    pub(crate) const fn reduces_only_axis<A: AxisName>(self, dst: Self) -> bool {
        let axis = ConstAtom::of::<A>();
        let (src_ext, dst_ext) = (self.extent_of(axis), dst.extent_of(axis));
        if src_ext <= 1 || dst_ext >= src_ext {
            return false;
        }
        let mut i = 0;
        let mut j = 0;
        while i < self.len || j < dst.len {
            while i < self.len && (!self.atoms[i].named || self.atoms[i].same_axis(axis)) {
                i += 1;
            }
            while j < dst.len && (!dst.atoms[j].named || dst.atoms[j].same_axis(axis)) {
                j += 1;
            }
            if i == self.len && j == dst.len {
                break;
            }
            if i == self.len || j == dst.len {
                return false;
            }
            let (a, b) = (self.atoms[i], dst.atoms[j]);
            if !a.same_axis(b) || a.stride != b.stride || a.extent != b.extent {
                return false;
            }
            i += 1;
            j += 1;
        }
        let mut k = 0;
        while k < dst.len {
            if dst.atoms[k].same_axis(axis) && !self.contains_atom(dst.atoms[k]) {
                return false;
            }
            k += 1;
        }
        true
    }

    /// The axis of the outermost digit, and the axis behind it.
    pub(crate) const fn leading_axes(self) -> (Option<ConstAtom>, Option<ConstAtom>) {
        let mut lead = None;
        let mut i = 0;
        while i < self.len {
            let atom = self.atoms[i];
            i += 1;
            if atom.is_padding() {
                continue;
            }
            match lead {
                _ if !atom.named => return (lead, None),
                None => lead = Some(atom),
                Some(axis) if atom.same_axis(axis) => {}
                Some(_) => return (lead, Some(atom)),
            }
        }
        (lead, None)
    }

    pub(crate) const fn split_trailing_disjoint(self, other: Self) -> (Self, Self) {
        let mut split = self.len;
        while split > 0 && other.disjoint_atom(self.atoms[split - 1]) {
            split -= 1;
        }
        self.split_at(split)
    }

    pub(crate) const fn leading_disjoint_size(self, other: Self) -> usize {
        let mut split = 0;
        while split < self.len && other.disjoint_atom(self.atoms[split]) {
            split += 1;
        }
        self.split_at(split).0.size()
    }

    pub(crate) const fn trailing_disjoint_size(self, other: Self) -> usize {
        self.split_trailing_disjoint(other).1.size()
    }

    pub(crate) const fn holds(self, atom: ConstAtom) -> bool {
        self.position_of(atom).is_some()
    }

    /// The extent of every digit of `atom`'s axis.
    pub(crate) const fn extent_of(self, atom: ConstAtom) -> usize {
        let mut prod = 1;
        let mut i = 0;
        while i < self.len {
            if self.atoms[i].same_axis(atom) {
                prod *= self.atoms[i].extent;
            }
            i += 1;
        }
        prod
    }

    /// Whether both say all that their mappings do, padding of one kind at the same places.
    pub(super) const fn fills_like(self, other: Self) -> bool {
        let (mut i, mut j) = (0, 0);
        loop {
            while i < self.len && !self.atoms[i].is_padding() {
                i += 1;
            }
            while j < other.len && !other.atoms[j].is_padding() {
                j += 1;
            }
            if i == self.len || j == other.len {
                return self.exact && other.exact && i == self.len && j == other.len;
            }
            if !self.atoms[i].fills_like(other.atoms[j]) {
                return false;
            }
            i += 1;
            j += 1;
        }
    }

    const fn contains_atom(self, atom: ConstAtom) -> bool {
        if !atom.named {
            let mut i = 0;
            while i < self.len {
                if !self.atoms[i].named && self.atoms[i].extent >= atom.extent {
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
                if atom.same_axis(b) {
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

    const fn disjoint_atom(self, atom: ConstAtom) -> bool {
        if !atom.named {
            return true;
        }
        let mut j = 0;
        while j < self.len {
            let b = self.atoms[j];
            if atom.same_axis(b) {
                let (a_end, b_end) = (atom.stride * atom.extent, b.stride * b.extent);
                if a_end > b.stride && b_end > atom.stride {
                    return false;
                }
            }
            j += 1;
        }
        true
    }

    const fn position_of(self, atom: ConstAtom) -> Option<usize> {
        let mut i = 0;
        while i < self.len {
            if self.atoms[i].same_axis(atom) {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}
