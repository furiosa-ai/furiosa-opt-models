//! Axes that span chips or an outer split, resolved from two mappings at compile time.

use furiosa_opt_std::prelude::Ident;

use super::map::{ConstAtom, ConstMap};

impl ConstMap {
    /// First named axis in `self` absent from `other` whose full extent divides `cap`.
    pub(crate) const fn disjoint_axis_dividing(
        self,
        other: Self,
        cap: usize,
    ) -> Option<(Ident, usize, usize)> {
        let mut unit = None;
        let mut i = 0;
        while i < self.len {
            let atom = self.atoms[i];
            if atom.named && !other.holds(atom) {
                let ext = self.extent_of(atom);
                let fits = ext == atom.full_size && cap.is_multiple_of(ext);
                if ext > 1 && fits {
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

    /// Resolves `(ident, full_size, local_half, chunk, rest)` when `hbm`'s leading factor is a
    /// strided outer split of an axis whose local half lives in `self` (`chips * local == full`).
    pub(crate) const fn split_outer_join(
        self,
        hbm: Self,
        chips: usize,
    ) -> Option<(Ident, usize, usize, usize, usize)> {
        if hbm.len < 2 {
            return None;
        }
        let lead = hbm.atoms[0];
        if !lead.named
            || lead.stride <= 1
            || !lead.extent.is_multiple_of(chips)
            || !lead.full_size.is_multiple_of(chips)
        {
            return None;
        }
        if self.extent_of(lead) * chips != hbm.extent_of(lead) {
            return None;
        }
        let mut rest = 1;
        let mut i = 1;
        while i < hbm.len {
            rest *= hbm.atoms[i].extent;
            i += 1;
        }
        Some((
            lead.ident,
            lead.full_size,
            lead.full_size / chips,
            lead.stride,
            rest,
        ))
    }

    /// Resolves `(ident, full_size, local_half, inner_after)` for gathering `chips` copies of one
    /// axis in `self` into a contiguous axis inside `hbm`, preserving any leading outer prefix.
    pub(crate) const fn join_axis(
        self,
        hbm: Self,
        chips: usize,
    ) -> Option<(Ident, usize, usize, usize)> {
        let mut i = 0;
        while i < self.len {
            let atom = self.atoms[i];
            if atom.named && !hbm.holds(atom) {
                let half = self.extent_of(atom);
                if let Some(inner) = self.trailing_after(hbm, None, chips * half) {
                    return Some((atom.ident, atom.full_size, half, inner));
                }
            }
            i += 1;
        }
        let mut i = 0;
        while i < self.len {
            let atom = self.atoms[i];
            if atom.named {
                let half = self.extent_of(atom);
                if hbm.extent_of(atom) == half * chips
                    && let Some(inner) = self.trailing_after(hbm, Some(atom), chips * half)
                {
                    return Some((atom.ident, atom.full_size, half, inner));
                }
            }
            i += 1;
        }
        None
    }

    /// The elements of `hbm` inside its digit of `extent`: `axis`'s, or one `self` does not name.
    const fn trailing_after(
        self,
        hbm: Self,
        axis: Option<ConstAtom>,
        extent: usize,
    ) -> Option<usize> {
        let mut i = 0;
        while i < hbm.len {
            let atom = hbm.atoms[i];
            let matched = match axis {
                Some(axis) => atom.same_axis(axis),
                None => atom.named && !self.holds(atom),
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
}
