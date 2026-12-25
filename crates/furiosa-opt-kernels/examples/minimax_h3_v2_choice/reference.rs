//! Every live row of the block against the published PyTorch block's FP64 output.

use std::fs::File;
use std::path::Path;

use furiosa_opt_std::prelude::bf16;
use memmap2::Mmap;

use crate::weights::{CHIPS, WIDTH, hidden_row};

/// Sums over the rows of one chip.
#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    error: f64,
    want: f64,
    got: f64,
    dot: f64,
    nonfinite: usize,
}

impl Sums {
    fn row(self, got: &[bf16], want: &[u8]) -> Self {
        got.iter()
            .zip(want.chunks_exact(4))
            .fold(self, |sums, (got, want)| {
                let got = f64::from(got.to_f32());
                let want = f64::from(f32::from_le_bytes(want.try_into().expect("four bytes")));
                if !got.is_finite() {
                    return Self {
                        nonfinite: sums.nonfinite + 1,
                        ..sums
                    };
                }
                Self {
                    error: sums.error + (got - want).powi(2),
                    want: sums.want + want * want,
                    got: sums.got + got * got,
                    dot: sums.dot + got * want,
                    ..sums
                }
            })
    }

    fn merge(self, other: Self) -> Self {
        Self {
            error: self.error + other.error,
            want: self.want + other.want,
            got: self.got + other.got,
            dot: self.dot + other.dot,
            nonfinite: self.nonfinite + other.nonfinite,
        }
    }

    fn rel_l2(self) -> f64 {
        (self.error / self.want).sqrt()
    }
}

pub struct Parity {
    pub cosine: f64,
    pub rel_l2: f64,
    pub chip_rel_l2: Vec<f64>,
    pub worst_row_rel_l2: f64,
    pub nonfinite: usize,
}

/// The output `official.py` wrote for one block, rows of all chips in order.
pub struct Official(Mmap);

impl Official {
    pub fn open(dir: &Path, block: usize, rows: usize) -> std::io::Result<Self> {
        let path = dir.join(format!("official_{block}_{rows}.f32"));
        // SAFETY: nothing writes the file while the example runs.
        let map = unsafe { Mmap::map(&File::open(path)?)? };
        assert_eq!(map.len(), CHIPS * rows * WIDTH * 4, "one FP32 a feature");
        Ok(Self(map))
    }

    /// Compares every row of `image`, the hidden image of all chips.
    pub fn compare(&self, image: &[bf16]) -> Parity {
        let row_bytes = WIDTH * 4;
        let rows = self.0.len() / row_bytes / CHIPS;
        let part = rows.div_ceil(32);
        let chips: Vec<(Sums, f64)> = (0..CHIPS)
            .map(|chip| {
                let want = &self.0[chip * rows * row_bytes..][..rows * row_bytes];
                std::thread::scope(|scope| {
                    let parts: Vec<_> = want
                        .chunks(part * row_bytes)
                        .enumerate()
                        .map(|(at, want)| {
                            scope.spawn(move || {
                                want.chunks_exact(row_bytes).enumerate().fold(
                                    (Sums::default(), 0.0_f64),
                                    |(sums, worst), (row, want)| {
                                        let got = hidden_row(image, chip, at * part + row);
                                        let row = Sums::default().row(&got, want);
                                        (sums.merge(row), worst.max(row.rel_l2()))
                                    },
                                )
                            })
                        })
                        .collect();
                    parts
                        .into_iter()
                        .map(|part| part.join().expect("a comparison thread"))
                        .fold((Sums::default(), 0.0_f64), |a, b| {
                            (a.0.merge(b.0), a.1.max(b.1))
                        })
                })
            })
            .collect();
        let all = chips
            .iter()
            .fold(Sums::default(), |sums, chip| sums.merge(chip.0));
        Parity {
            cosine: all.dot / (all.got.sqrt() * all.want.sqrt()),
            rel_l2: all.rel_l2(),
            chip_rel_l2: chips.iter().map(|chip| chip.0.rel_l2()).collect(),
            worst_row_rel_l2: chips.iter().map(|chip| chip.1).fold(0.0, f64::max),
            nonfinite: all.nonfinite,
        }
    }
}
