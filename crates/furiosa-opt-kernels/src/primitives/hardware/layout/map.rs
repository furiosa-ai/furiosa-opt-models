//! A mapping as the digits it is a product of, for the compile-time decisions of a primitive.

use core::mem::transmute;

use furiosa_opt_std::prelude::*;

const MAX_ATOMS: usize = 32;

/// One digit of an axis, or a factor of copies or of padding.
#[derive(Clone, Copy, Debug)]
pub struct ConstAtom {
    /// Whether it is a digit of an axis; copies and padding have none.
    pub named: bool,
    pub ident: Ident,
    pub full_size: usize,
    pub stride: usize,
    pub extent: usize,
    pub padding: Option<PaddingKind>,
}

impl ConstAtom {
    const EMPTY: Self = Self {
        named: false,
        ident: Ident::new("B"),
        full_size: 1,
        stride: 0,
        extent: 1,
        padding: None,
    };

    pub(crate) const fn of<A: AxisName>() -> Self {
        Self {
            named: true,
            ident: A::NAME,
            full_size: A::SIZE,
            stride: 1,
            extent: A::SIZE,
            padding: None,
        }
    }

    pub(super) const fn eq(self, other: Self) -> bool {
        self.same_axis(other)
            && self.stride == other.stride
            && self.extent == other.extent
            && self.is_padding() == other.is_padding()
    }

    pub(super) const fn is_padding(self) -> bool {
        self.padding.is_some()
    }

    /// Whether what lies past the values of the one is what lies past those of the other.
    pub(super) const fn fills_like(self, other: Self) -> bool {
        match (self.padding, other.padding) {
            (Some(one), Some(other)) => one as u8 == other as u8,
            (None, None) => true,
            _ => false,
        }
    }

    /// Whether the device takes both for one axis: it knows an axis by its name and size alone, so
    /// two types that share both are the same axis.
    pub(super) const fn same_axis(self, other: Self) -> bool {
        // SAFETY: `Ident` is a `repr(C)` struct of one `&'static str`.
        let (name, named) = unsafe {
            (
                transmute::<Ident, &'static str>(self.ident).as_bytes(),
                transmute::<Ident, &'static str>(other.ident).as_bytes(),
            )
        };
        if self.named != other.named
            || self.full_size != other.full_size
            || name.len() != named.len()
        {
            return false;
        }
        let mut i = 0;
        while i < name.len() {
            if name[i] != named[i] {
                return false;
            }
            i += 1;
        }
        true
    }
}

/// Fixed-capacity compile-time representation of a `furiosa_mapping::M` expression.
#[derive(Clone, Copy, Debug)]
pub struct ConstMap {
    pub(super) atoms: [ConstAtom; MAX_ATOMS],
    pub(super) len: usize,
    /// Whether the atoms say all that the mapping does: not where values end partway through a
    /// digit of padding, nor where padding of two kinds is one factor.
    pub(super) exact: bool,
}

impl ConstMap {
    pub const fn of<T: super::ConstMapping>() -> Self {
        T::MAP
    }

    pub const fn symbol<A: AxisName>() -> Self {
        let mut map = Self::unit();
        map.push(ConstAtom::of::<A>());
        map
    }

    pub(super) const fn broadcast(extent: usize) -> Self {
        let mut map = Self::unit();
        map.push(ConstAtom {
            extent,
            ..ConstAtom::EMPTY
        });
        map
    }

    pub(super) const fn padding(extent: usize, kind: PaddingKind) -> Self {
        let mut map = Self::unit();
        map.push(ConstAtom {
            ident: Ident::new("P"),
            extent,
            padding: Some(kind),
            ..ConstAtom::EMPTY
        });
        map
    }

    /// `extent` elements whose values end partway through.
    pub(super) const fn partial(extent: usize) -> Self {
        Self {
            exact: false,
            ..Self::padding(extent, PaddingKind::Top)
        }
    }

    /// The digits and factors, outermost first.
    pub fn atoms(&self) -> &[ConstAtom] {
        &self.atoms[..self.len]
    }

    pub const fn is_empty(self) -> bool {
        self.len == 0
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
            if !self.atoms[i].eq(other.atoms[i]) {
                return false;
            }
            i += 1;
        }
        true
    }

    pub const fn concat(mut self, rhs: Self) -> Self {
        self.exact &= rhs.exact;
        let mut i = 0;
        while i < rhs.len {
            self.push(rhs.atoms[i]);
            i += 1;
        }
        self
    }

    /// The first `size` elements of `self`, or `None` when they are no product of digits: they end
    /// partway through the inner digits, or past the mapping.
    pub const fn try_prefix(self, size: usize) -> Option<Self> {
        if size == 0 {
            return None;
        }
        let mut rev = [ConstAtom::EMPTY; MAX_ATOMS];
        let mut len = 0;
        let mut rem = size;
        let mut i = self.len;
        while i > 0 && rem > 1 {
            i -= 1;
            let atom = self.atoms[i];
            let extent = if rem < atom.extent { rem } else { atom.extent };
            if !rem.is_multiple_of(extent) {
                return None;
            }
            rev[len] = ConstAtom { extent, ..atom };
            len += 1;
            rem /= extent;
        }
        if rem > 1 {
            return None;
        }
        Some(self.keep(&rev, len))
    }

    /// Splits `self` into `(outer, inner)` with `inner.size() == factor`, or `None` if indivisible.
    pub const fn try_split_tail(self, factor: usize) -> Option<(Self, Self)> {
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
                    extent: rem,
                    ..atom
                };
                in_len += 1;
                out_rev[out_len] = ConstAtom {
                    stride: atom.stride * rem,
                    extent: atom.extent / rem,
                    ..atom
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
        Some((self.keep(&out_rev, out_len), self.keep(&in_rev, in_len)))
    }

    /// Splits `self` into `(outer, inner)` with `inner.size() == factor`.
    pub const fn split_tail(self, factor: usize) -> (Self, Self) {
        match self.try_split_tail(factor) {
            Some(parts) => parts,
            None => panic!("split factor must divide mapping cleanly"),
        }
    }

    pub(crate) const fn unit() -> Self {
        Self {
            atoms: [ConstAtom::EMPTY; MAX_ATOMS],
            len: 0,
            exact: true,
        }
    }

    pub(super) const fn split_at(self, split: usize) -> (Self, Self) {
        let (mut head, mut tail) = (self.keep(&[], 0), self.keep(&[], 0));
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

    /// The atoms of `buf`, innermost first, as a part of `self`.
    const fn keep(self, buf: &[ConstAtom], len: usize) -> Self {
        let mut map = Self {
            exact: self.exact,
            ..Self::unit()
        };
        let mut i = len;
        while i > 0 {
            i -= 1;
            map.push(buf[i]);
        }
        map
    }

    const fn push(&mut self, atom: ConstAtom) {
        if atom.extent == 1 {
            return;
        }
        if self.len > 0 {
            let prev = self.atoms[self.len - 1];
            if !prev.named && !atom.named && prev.is_padding() == atom.is_padding() {
                self.exact &= prev.fills_like(atom);
                self.atoms[self.len - 1].extent *= atom.extent;
                return;
            }
            if prev.named && prev.same_axis(atom) && prev.stride == atom.stride * atom.extent {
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
