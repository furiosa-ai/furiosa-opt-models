//! The chips a process sees, as a framework numbers them.

use crate::Error;
use furiosa_opt_std::{ToPlacements, Topology};
use std::env::{self, VarError};
use std::{fmt, io};

/// The variable that lists the chips a process sees.
const VARIABLE: &str = "FURIOSA_VISIBLE_CHIPS";

/// The physical chips a process sees, by position: those `FURIOSA_VISIBLE_CHIPS` lists, or every
/// installed one while it lists none. It prints as the count and the source of its chips.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisibleChips {
    chips: Vec<usize>,
    source: &'static str,
}

impl VisibleChips {
    /// Reads the variable, and the installed chips only while it lists none; an entry that is no
    /// chip index is invalid input.
    pub fn read() -> Result<Self, Error> {
        // The runtime lists the installed chips; one placement a chip and PE names each chip once.
        Self::listed(env::var(VARIABLE), || {
            let topology = Topology { chips: 1, pes: 1 };
            let placements = <Topology as ToPlacements>::to_placements(&topology)
                .map_err(|why| io::Error::new(io::ErrorKind::NotFound, why.to_string()))?;
            let mut chips: Vec<usize> = (placements.into_iter())
                .flat_map(|placement| placement.chips)
                .map(usize::from)
                .collect();
            chips.dedup();
            Ok(chips)
        })
    }

    /// The chip at `position`, if the process sees that many.
    pub fn get(&self, position: usize) -> Option<usize> {
        self.chips.get(position).copied()
    }

    /// The chips while the variable holds `value`, read as the runtime reads it: split at commas,
    /// entries trimmed, empty ones skipped.
    fn listed(
        value: Result<String, VarError>,
        installed: impl FnOnce() -> Result<Vec<usize>, Error>,
    ) -> Result<Self, Error> {
        let invalid = |reason: String| Error::InvalidInput(format!("{VARIABLE}: {reason}"));
        let value = match value {
            Err(VarError::NotPresent) => String::new(),
            value => value.map_err(|why| invalid(why.to_string()))?,
        };
        let chips = (value.split(',').map(str::trim))
            .filter(|entry| !entry.is_empty())
            .map(|entry| {
                (entry.parse::<u8>().map(usize::from))
                    .map_err(|_| invalid(format!("`{entry}` is not a chip index")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(match chips.is_empty() {
            true => Self {
                chips: installed()?,
                source: "are installed",
            },
            false => Self {
                chips,
                source: "are listed in FURIOSA_VISIBLE_CHIPS",
            },
        })
    }
}

impl fmt::Display for VisibleChips {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} chips {}", self.chips.len(), self.source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The listed chips are seen in their order, read as the runtime reads the list, and the
    /// installed ones only while none is listed; an entry that is no chip index is refused.
    #[test]
    fn sees_listed_chips_before_installed_ones() -> Result<(), Error> {
        let read = |value: &str| {
            VisibleChips::listed(Ok(value.into()), || {
                unreachable!("the variable lists chips")
            })
        };
        let listed = read(" 6, ,2,")?;
        assert_eq!([0, 1, 2].map(|at| listed.get(at)), [Some(6), Some(2), None]);
        assert_eq!(
            listed.to_string(),
            "2 chips are listed in FURIOSA_VISIBLE_CHIPS"
        );
        for value in [Err(VarError::NotPresent), Ok(" ,".into())] {
            let installed = VisibleChips::listed(value, || Ok(vec![4, 5]))?;
            assert_eq!(installed.get(1), Some(5));
            assert_eq!(installed.to_string(), "2 chips are installed");
        }
        for (value, entry) in [("0,npu1", "npu1"), ("256", "256"), ("-1", "-1")] {
            let refused = read(value).unwrap_err();
            assert!(matches!(refused, Error::InvalidInput(_)));
            assert_eq!(
                refused.to_string(),
                format!("FURIOSA_VISIBLE_CHIPS: `{entry}` is not a chip index")
            );
        }
        Ok(())
    }
}
