//! Opt-in sub-page unit packing for paged KV caches.
//!
//! - A `Units` geometry packs `slots` logical blocks of a smaller or windowed group into `pages`
//!   physical pages of a shared page pool.
//! - `Packing::new` lays a chip's logical run either disjointly past unpacked pages (`Mode::Static`)
//!   or overlapping physical pages `1..=from - 1` (`Mode::Dynamic`, zero extra HBM pages).
//! - `Ownership` tracks per-batch physical-page claims so unpacked pages and overlapping packed
//!   units cannot alias in one call while distinct packed slots share a unit safely.

use std::fmt;
use std::io;
use std::ops::Range;

const MAX_GENERATION: u64 = (1u64 << 48) - 1;
const MAX_TABLE: u16 = (1u16 << 15) - 1;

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
    blocks: u32,
    from: u32,
    first: u32,
    spares: u32,
    pages: u32,
    slots: u32,
    physical_run: u32,
    mode: Mode,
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
        let bound_end = run
            .spares
            .checked_add(physical_run)
            .ok_or_else(|| invalid("bound page range overflows"))?;
        let narrow = |v: usize| u32::try_from(v).map_err(|_| invalid("packing index exceeds u32"));
        // Bounding `spares + physical_run` and `blocks` within `u32` keeps every derived coordinate
        // in `unit`, `locate`, and `shared_pages` free of overflow.
        let _ = narrow(bound_end)?;
        Ok(Self {
            blocks: narrow(run.blocks)?,
            from: narrow(from)?,
            first: narrow(run.spares + first_phys)?,
            spares: narrow(run.spares)?,
            pages: narrow(units.pages)?,
            slots: narrow(units.slots)?,
            physical_run: narrow(physical_run)?,
            mode,
        })
    }

    pub const fn physical_run(self) -> usize {
        self.physical_run as usize
    }

    pub const fn blocks(self) -> u32 {
        self.blocks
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

    pub const fn units(self) -> Units {
        Units {
            pages: self.pages as usize,
            slots: self.slots as usize,
        }
    }

    pub const fn overlaps(self) -> bool {
        matches!(self.mode, Mode::Dynamic)
    }

    /// Map a packed logical `place` in `from..blocks` to `(bound_first, slot)`.
    pub const fn unit(self, place: u32) -> Option<(u32, u32)> {
        if place < self.from || place >= self.blocks {
            return None;
        }
        let at = place - self.from;
        Some((self.first + at / self.slots * self.pages, at % self.slots))
    }

    /// Map a logical `place` in `1..blocks` to its bound `Place`.
    pub fn locate(self, place: u32) -> io::Result<Place> {
        if place == 0 || place >= self.blocks {
            return Err(invalid("logical block place is outside the run"));
        }
        Ok(match self.unit(place) {
            Some((first, slot)) => Place::Unit {
                first: first as usize,
                slot: slot as usize,
            },
            None => Place::Page((self.spares + place) as usize),
        })
    }

    /// Physical page range covered by `place` in `1..blocks` for shared-page zeroing; static
    /// packed blocks are refused while overlapping dynamic packed blocks expand to their unit.
    pub fn shared_pages(self, place: u32) -> io::Result<Range<u32>> {
        if place == 0 || place >= self.blocks {
            return Err(invalid("logical block place is outside the run"));
        }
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

/// Reason an [`Ownership::claim`] is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimError {
    InvalidChip,
    InvalidPlace,
    InvalidTable,
    Conflict,
}

impl fmt::Display for ClaimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidChip => "chip index is outside the ownership table",
            Self::InvalidPlace => "logical block place is outside the chip run",
            Self::InvalidTable => "table identifier exceeds 15-bit tag range",
            Self::Conflict => "physical page is already claimed by another table or mode",
        })
    }
}

impl std::error::Error for ClaimError {}

/// Generational per-batch physical-page ownership table for dynamic buddy pools.
pub struct Ownership {
    entries: Vec<u64>,
    chips: usize,
    physical_run: usize,
    generation: u64,
    overlap: Option<Packing>,
}

impl Ownership {
    /// Build an ownership table for `chips` chips, each with `physical_run` physical pages.
    pub fn new(chips: usize, physical_run: usize, packing: Option<Packing>) -> io::Result<Self> {
        if chips == 0 || physical_run == 0 {
            return Err(invalid(
                "ownership requires positive chips and physical run",
            ));
        }
        if let Some(plan) = packing
            && plan.physical_run() != physical_run
        {
            return Err(invalid(
                "packing physical run does not match ownership table",
            ));
        }
        let total = chips
            .checked_mul(physical_run)
            .ok_or_else(|| invalid("ownership table size overflows"))?;
        Ok(Self {
            entries: vec![0; total],
            chips,
            physical_run,
            // Start at 1 so zero-initialized entries never match the initial generation.
            generation: 1,
            overlap: packing.filter(|plan| plan.overlaps()),
        })
    }

    pub fn next_batch(&mut self) {
        if self.generation == MAX_GENERATION {
            self.entries.fill(0);
            self.generation = 1;
        } else {
            self.generation += 1;
        }
    }

    /// Claim physical page(s) for `(chip, place)` under `table` atomically; fails without mutating
    /// any entry on invalid coordinates or table/mode conflict.
    pub fn claim(&mut self, chip: usize, place: u32, table: u16) -> Result<(), ClaimError> {
        if chip >= self.chips {
            return Err(ClaimError::InvalidChip);
        }
        if table > MAX_TABLE {
            return Err(ClaimError::InvalidTable);
        }
        let (phys_range, packed) = match self.overlap {
            Some(plan) => {
                if place == 0 || place >= plan.blocks {
                    return Err(ClaimError::InvalidPlace);
                }
                match plan.unit(place) {
                    Some((bound_first, _)) => {
                        let phys = (bound_first - plan.spares) as usize;
                        (phys..phys + plan.pages as usize, true)
                    }
                    None => {
                        let phys = place as usize;
                        (phys..phys + 1, false)
                    }
                }
            }
            None => {
                let phys = place as usize;
                if place == 0 || phys >= self.physical_run {
                    return Err(ClaimError::InvalidPlace);
                }
                (phys..phys + 1, false)
            }
        };
        let base = chip * self.physical_run;
        let slice = &mut self.entries[base + phys_range.start..base + phys_range.end];
        let tag = (self.generation << 16) | (u64::from(packed) << 15) | u64::from(table);
        if slice
            .iter()
            .any(|&entry| (entry >> 16) == self.generation && entry != tag)
        {
            return Err(ClaimError::Conflict);
        }
        slice.fill(tag);
        Ok(())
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

    /// Dynamic packing overlaps physical pages `1..=phys` with zero extra HBM pages and expands
    /// packed blocks in `shared_pages`; static packing stays disjoint, maps packed blocks past
    /// unpacked pages, and refuses packed blocks in `shared_pages`.
    #[test]
    fn dynamic_and_static_packing_map_places_and_shared_pages() -> io::Result<()> {
        let units = Units::new(2, 3)?;
        let spec = run(1 + 64 + 96, 96, 1);

        let d = Packing::new(units, spec, Mode::Dynamic)?;
        assert_eq!(
            (d.physical_run(), d.blocks(), d.from(), d.first()),
            (65, 161, 65, 2)
        );
        assert_eq!(
            (d.physical_first(), d.overlaps(), d.units()),
            (1, true, units)
        );
        assert_eq!(
            (d.locate(1)?, d.locate(2)?),
            (Place::Page(2), Place::Page(3))
        );
        for slot in 0..3u32 {
            let expected = Place::Unit {
                first: 2,
                slot: slot as usize,
            };
            assert_eq!(d.locate(d.from() + slot)?, expected);
            assert_eq!(d.shared_pages(d.from() + slot)?, 1..3);
        }
        assert_eq!(d.locate(d.from() + 17)?, Place::Unit { first: 12, slot: 2 });
        assert_eq!(
            (d.shared_pages(d.from() + 17)?, d.shared_pages(11)?),
            (11..13, 11..12)
        );

        let s = Packing::new(units, spec, Mode::Static)?;
        assert_eq!(
            (s.physical_run(), s.physical_first(), s.overlaps()),
            (129, 65, false)
        );
        assert_eq!(s.locate(1)?, Place::Page(2));
        assert_eq!(s.unit(s.from()), Some((66, 0)));
        assert_eq!(s.locate(s.from())?, Place::Unit { first: 66, slot: 0 });
        assert_eq!(
            s.locate(s.blocks() - 1)?,
            Place::Unit {
                first: 128,
                slot: 2
            }
        );
        assert_eq!(s.shared_pages(11)?, 11..12);
        assert_eq!(
            s.shared_pages(s.from()).unwrap_err().to_string(),
            "a packed block holds one table's pages"
        );
        Ok(())
    }

    /// Invalid geometries, overflowed dynamic or `u32` bound coordinates, spare block `0`, and
    /// out-of-range logical places are all refused as `InvalidInput`.
    #[test]
    fn refuses_invalid_geometries_u32_overflows_and_out_of_range_places() -> io::Result<()> {
        assert_eq!(
            Units::new(0, 3).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            Units::new(2, 0).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        let units = Units::new(2, 3)?;
        for (bad, mode) in [
            (run(10, 0, 1), Mode::Dynamic),
            (run(10, 9, 1), Mode::Dynamic),
            (run(1 + 64 + 99, 99, 1), Mode::Dynamic),
            (run(1 + 20 + 6, 6, u32::MAX as usize - 10), Mode::Dynamic),
            (run(1 + 20 + 6, 6, u32::MAX as usize - 20), Mode::Static),
            (run(u32::MAX as usize + 1, 3, 0), Mode::Static),
        ] {
            let err = Packing::new(units, bad, mode).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "{bad:?} {mode:?}");
        }

        let plan = Packing::new(units, run(1 + 64 + 96, 96, 1), Mode::Dynamic)?;
        for bad_place in [0, plan.blocks(), plan.blocks() + 10] {
            assert_eq!(plan.unit(bad_place), None);
            assert_eq!(
                plan.locate(bad_place).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
            assert_eq!(
                plan.shared_pages(bad_place).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
        }
        Ok(())
    }

    /// Ownership claims immediately before `next_batch`, rejects aliasing atomically, isolates
    /// chips, validates inputs, and resets cleanly on 48-bit generation wraparound.
    #[test]
    fn ownership_enforces_atomicity_bounds_and_generation_wraparound() -> io::Result<()> {
        let d = Packing::new(Units::new(2, 3)?, run(1 + 64 + 96, 96, 1), Mode::Dynamic)?;
        assert!(Ownership::new(0, d.physical_run(), Some(d)).is_err());
        assert!(Ownership::new(1, d.physical_run() + 1, Some(d)).is_err());

        let mut own = Ownership::new(2, d.physical_run(), Some(d))?;
        for slot in 0..3u32 {
            assert_eq!(own.claim(0, d.from() + slot, 1), Ok(()));
        }
        assert_eq!(own.claim(0, 1, 1), Err(ClaimError::Conflict));
        assert_eq!(own.claim(0, 2, 0), Err(ClaimError::Conflict));
        assert_eq!(own.claim(0, d.from(), 0), Err(ClaimError::Conflict));

        assert_eq!(own.claim(0, 4, 0), Ok(()));
        assert_eq!(own.claim(0, d.from() + 3, 1), Err(ClaimError::Conflict));
        assert_eq!(own.claim(0, 3, 2), Ok(()));

        assert_eq!(own.claim(1, 1, 0), Ok(()));
        assert_eq!(own.claim(2, 1, 0), Err(ClaimError::InvalidChip));
        assert_eq!(own.claim(0, 0, 0), Err(ClaimError::InvalidPlace));
        assert_eq!(own.claim(0, d.blocks(), 0), Err(ClaimError::InvalidPlace));
        assert_eq!(
            own.claim(0, 1, MAX_TABLE + 1),
            Err(ClaimError::InvalidTable)
        );

        own.generation = MAX_GENERATION;
        assert_eq!(own.claim(0, 10, 7), Ok(()));
        assert_eq!(own.claim(0, 10, 8), Err(ClaimError::Conflict));
        own.next_batch();
        assert_eq!(own.generation, 1);
        assert_eq!(own.claim(0, 10, 8), Ok(()));

        let mut plain = Ownership::new(2, 8, None)?;
        assert_eq!(plain.claim(0, 8, 0), Err(ClaimError::InvalidPlace));
        assert_eq!(plain.claim(0, 0, 0), Err(ClaimError::InvalidPlace));
        assert_eq!(plain.claim(0, 7, 0), Ok(()));
        assert_eq!(plain.claim(1, 7, 1), Ok(()));
        Ok(())
    }
}
