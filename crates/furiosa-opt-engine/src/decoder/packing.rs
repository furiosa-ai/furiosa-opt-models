//! Opt-in sub-page unit packing for paged KV caches.
//!
//! - A `Units` geometry packs `slots` logical blocks of a smaller or windowed group into `pages`
//!   physical pages of a shared page pool.
//! - `Packing::new` lays a chip's logical run either disjointly past unpacked pages (`Mode::Static`)
//!   or overlapping physical pages `1..=from - 1` (`Mode::Dynamic`, zero extra HBM pages).
//! - `Ownership` tracks per-batch physical-page claims so unpacked pages and overlapping packed
//!   units cannot alias in one call while distinct packed slots share a unit safely.

use std::io;
use std::ops::Range;

/// Whether packed units occupy separate physical pages or share the unpacked page pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Packed units follow the run's unpacked physical pages (`first = spares + from`).
    Static,
    /// Packed units overlap physical pages `1..from` (`first = spares + 1`), needing no extra HBM.
    Dynamic,
}

/// Geometry for packing `slots` logical blocks into `pages` physical pages of a shared pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Units {
    pages: usize,
    slots: usize,
}

impl Units {
    /// Validate a positive `(pages, slots)` packing geometry.
    pub fn new(pages: usize, slots: usize) -> io::Result<Self> {
        if pages == 0 || slots == 0 {
            return Err(invalid("packing units require positive pages and slots"));
        }
        Ok(Self { pages, slots })
    }

    pub const fn pages(self) -> usize {
        self.pages
    }

    pub const fn slots(self) -> usize {
        self.slots
    }
}

/// Where a logical block place within a chip's run resides in bound page coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// A full unpacked physical page at bound index `page`.
    Page(usize),
    /// Sub-page `slot` inside the multi-page unit starting at bound index `first`.
    Unit { first: usize, slot: usize },
}

/// A chip's logical block run sized for sub-page packing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    /// Total logical block places in one chip's run (spare 0, unpacked pages, then packed blocks).
    pub blocks: usize,
    /// Trailing logical blocks laid into packed units.
    pub packed: usize,
    /// Spare pages kept before place 1 in bound page coordinates.
    pub spares: usize,
}

/// Validated per-chip sub-page packing plan for a logical block run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packing {
    from: u32,
    first: u32,
    spares: u32,
    pages: u32,
    slots: u32,
    physical_run: usize,
}

impl Packing {
    /// Build a packing plan for `run`'s trailing `packed` blocks laid into `units`.
    pub fn new(units: Units, run: Run, mode: Mode) -> io::Result<Self> {
        if run.packed == 0 {
            return Err(invalid("packed block count must be positive"));
        }
        if run.packed.checked_add(2).is_none_or(|min| min > run.blocks) {
            return Err(invalid(
                "packed blocks must leave a spare block and at least one unpacked page",
            ));
        }
        let from = run.blocks - run.packed;
        let packed_pages = run
            .packed
            .div_ceil(units.slots)
            .checked_mul(units.pages)
            .ok_or_else(|| invalid("packed physical page count overflows"))?;
        let (physical_run, first_phys) = match mode {
            Mode::Dynamic => {
                if 1usize
                    .checked_add(packed_pages)
                    .is_none_or(|end| end > from)
                {
                    return Err(invalid(
                        "dynamic packed units exceed the run's physical pages",
                    ));
                }
                (from, 1)
            }
            Mode::Static => {
                let total = from
                    .checked_add(packed_pages)
                    .ok_or_else(|| invalid("static packed units overflow physical pages"))?;
                (total, from)
            }
        };
        let first = run
            .spares
            .checked_add(first_phys)
            .ok_or_else(|| invalid("bound unit start overflows"))?;
        let narrow = |v: usize| u32::try_from(v).map_err(|_| invalid("packing index exceeds u32"));
        Ok(Self {
            from: narrow(from)?,
            first: narrow(first)?,
            spares: narrow(run.spares)?,
            pages: narrow(units.pages)?,
            slots: narrow(units.slots)?,
            physical_run,
        })
    }

    pub const fn physical_run(self) -> usize {
        self.physical_run
    }
    pub const fn from(self) -> u32 {
        self.from
    }
    pub const fn first(self) -> u32 {
        self.first
    }
    pub const fn physical_first(self) -> usize {
        (self.first - self.spares) as usize
    }
    pub const fn pages(self) -> u32 {
        self.pages
    }
    pub const fn slots(self) -> u32 {
        self.slots
    }
    pub const fn overlaps(self) -> bool {
        self.first < self.spares + self.from
    }

    /// Map a packed logical `place` to `(bound_first, slot)`; `None` when `place < from`.
    pub const fn unit(self, place: u32) -> Option<(u32, u32)> {
        let Some(at) = place.checked_sub(self.from) else {
            return None;
        };
        Some((self.first + at / self.slots * self.pages, at % self.slots))
    }

    /// Map any logical `place` in a chip's run to its bound `Place`.
    pub const fn locate(self, place: u32) -> Place {
        match self.unit(place) {
            Some((first, slot)) => Place::Unit {
                first: first as usize,
                slot: slot as usize,
            },
            None => Place::Page((self.spares + place) as usize),
        }
    }

    /// Physical page range covered by `place` for shared-page zeroing; static packed blocks are
    /// refused while overlapping dynamic packed blocks expand to their unit.
    pub fn shared_pages(self, place: u32) -> io::Result<Range<u32>> {
        if let Some((bound_first, _)) = self.unit(place) {
            if !self.overlaps() {
                return Err(invalid("a packed block holds one table's pages"));
            }
            let phys = bound_first - self.spares;
            return Ok(phys..phys + self.pages);
        }
        Ok(place..place + 1)
    }
}

/// Generational per-batch physical-page ownership table for dynamic buddy pools.
pub struct Ownership {
    entries: Vec<u64>,
    generation: u64,
    overlap: Option<Packing>,
}

impl Ownership {
    pub fn new(physical_blocks: usize, packing: Option<Packing>) -> Self {
        Self {
            entries: vec![0; physical_blocks],
            generation: 0,
            overlap: packing.filter(|plan| plan.overlaps()),
        }
    }

    pub fn next_batch(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.entries.fill(0);
            self.generation = 1;
        }
    }

    /// Claim physical page(s) for `(chip_base, place)` under `table`; fails on table or mode clash.
    pub fn claim(&mut self, chip_base: usize, place: u32, table: u16) -> bool {
        if table >= (1 << 15) {
            return false;
        }
        let stamp =
            |packed: bool| (self.generation << 16) | (u64::from(packed) << 15) | u64::from(table);
        let mut mark = |index: usize, tag: u64| {
            let Some(entry) = self.entries.get_mut(index) else {
                return false;
            };
            if *entry >> 16 != self.generation {
                *entry = tag;
                true
            } else {
                *entry == tag
            }
        };
        if let Some(packing) = self.overlap
            && let Some((bound_first, _)) = packing.unit(place)
        {
            let phys = (bound_first - packing.spares) as usize;
            let tag = stamp(true);
            return (0..packing.pages as usize).all(|offset| mark(chip_base + phys + offset, tag));
        }
        mark(chip_base + place as usize, stamp(false))
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(blocks: usize, packed: usize, spares: usize) -> Run {
        Run {
            blocks,
            packed,
            spares,
        }
    }

    /// Dynamic packing overlaps physical pages `1..=phys` with zero extra HBM pages, exposes
    /// `physical_first() == 1`, and expands packed blocks in `shared_pages`; static packing stays
    /// disjoint and refuses packed blocks in `shared_pages`.
    #[test]
    fn dynamic_and_static_packing_map_places_and_shared_pages() -> io::Result<()> {
        let units = Units::new(2, 3)?;
        let spec = run(1 + 64 + 96, 96, 1);

        let d = Packing::new(units, spec, Mode::Dynamic)?;
        assert_eq!((d.physical_run(), d.from(), d.first()), (65, 65, 2));
        assert_eq!((d.physical_first(), d.overlaps()), (1, true));
        assert_eq!((d.locate(1), d.locate(2)), (Place::Page(2), Place::Page(3)));
        for slot in 0..3u32 {
            let expected = Place::Unit {
                first: 2,
                slot: slot as usize,
            };
            assert_eq!(d.locate(d.from() + slot), expected);
            assert_eq!(d.shared_pages(d.from() + slot)?, 1..3);
        }
        assert_eq!(d.locate(d.from() + 17), Place::Unit { first: 12, slot: 2 });
        assert_eq!(
            (d.shared_pages(d.from() + 17)?, d.shared_pages(11)?),
            (11..13, 11..12)
        );

        let s = Packing::new(units, spec, Mode::Static)?;
        assert_eq!(
            (s.physical_run(), s.physical_first(), s.overlaps()),
            (129, 65, false)
        );
        assert!(s.shared_pages(s.from()).is_err());
        Ok(())
    }

    /// Invalid packing geometries and overflowed dynamic allocations are refused as `InvalidInput`.
    #[test]
    fn refuses_invalid_units_and_overflowed_dynamic_runs() {
        assert!(Units::new(0, 3).is_err() && Units::new(2, 0).is_err());
        let units = Units::new(2, 3).unwrap();
        for bad in [run(10, 0, 1), run(10, 9, 1), run(1 + 64 + 99, 99, 1)] {
            let kind = Packing::new(units, bad, Mode::Dynamic).unwrap_err().kind();
            assert_eq!(kind, io::ErrorKind::InvalidInput);
        }
    }

    /// Dynamic ownership prevents unpacked and packed claims from aliasing the same physical buddy
    /// pages within one batch, while distinct packed slots of one table share the buddy safely.
    #[test]
    fn ownership_rejects_cross_mode_aliasing_and_allows_unit_mates() -> io::Result<()> {
        let d = Packing::new(Units::new(2, 3)?, run(1 + 64 + 96, 96, 1), Mode::Dynamic)?;
        let mut own = Ownership::new(d.physical_run(), Some(d));
        own.next_batch();
        assert!((0..3u32).all(|slot| own.claim(0, d.from() + slot, 1)));
        assert!(!own.claim(0, 1, 1) && !own.claim(0, 2, 0) && !own.claim(0, d.from(), 0));
        assert!(own.claim(0, 3, 0) && !own.claim(0, d.from() + 3, 1));
        own.next_batch();
        assert!(own.claim(0, 1, 0));
        Ok(())
    }
}
