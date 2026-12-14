use super::{Packing, invalid};
use std::fmt;
use std::io;

const MAX_GENERATION: u64 = (1u64 << 48) - 1;
const MAX_TABLE: u16 = (1u16 << 15) - 1;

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

/// Generational per-batch physical-page ownership table for packed or unpacked page pools.
pub struct Ownership {
    entries: Vec<u64>,
    chips: usize,
    physical_run: usize,
    generation: u64,
    packing: Option<Packing>,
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
            packing,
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
        let (phys_range, packed) = match self.packing {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::packing::{Mode, Run, Units};

    fn run(blocks: usize, packed: usize, spares: usize) -> Run {
        Run {
            blocks,
            packed,
            spares,
        }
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

    /// Static packing preserves unit-level table isolation and accepts logical places past
    /// `physical_run` up to `blocks - 1` while keeping unpacked pages disjoint from packed units.
    #[test]
    fn static_ownership_detects_unit_conflicts_and_accepts_full_logical_range() -> io::Result<()> {
        let s = Packing::new(Units::new(2, 3)?, run(1 + 64 + 96, 96, 1), Mode::Static)?;
        let mut own = Ownership::new(2, s.physical_run(), Some(s))?;

        assert_eq!(own.claim(0, s.from(), 1), Ok(()));
        assert_eq!(own.claim(0, s.from() + 1, 1), Ok(()));
        assert_eq!(own.claim(0, s.from() + 1, 2), Err(ClaimError::Conflict));
        assert_eq!(own.claim(0, s.from() + 2, 2), Err(ClaimError::Conflict));
        assert_eq!(own.claim(0, s.from() + 3, 2), Ok(()));

        let last = s.blocks() - 1;
        assert!(last as usize >= s.physical_run());
        assert_eq!(own.claim(0, s.physical_run() as u32, 3), Ok(()));
        assert_eq!(own.claim(0, last, 4), Ok(()));
        assert_eq!(own.claim(0, last - 1, 5), Err(ClaimError::Conflict));

        assert_eq!(own.claim(0, 1, 0), Ok(()));
        assert_eq!(own.claim(0, 1, 1), Err(ClaimError::Conflict));
        assert_eq!(own.claim(1, s.from(), 2), Ok(()));
        assert_eq!(own.claim(0, 0, 0), Err(ClaimError::InvalidPlace));
        assert_eq!(own.claim(0, s.blocks(), 0), Err(ClaimError::InvalidPlace));

        own.next_batch();
        assert_eq!(own.claim(0, s.from(), 2), Ok(()));
        Ok(())
    }
}
