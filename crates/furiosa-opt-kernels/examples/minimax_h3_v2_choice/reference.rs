//! Every token's row of the block against the published PyTorch block's FP64 output.

use std::fs::File;
use std::path::Path;

use furiosa_opt_std::prelude::bf16;
use memmap2::Mmap;

use crate::weights::{CHIPS, WIDTH};

/// Sums over some rows.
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
    pub worst_row_rel_l2: f64,
    pub nonfinite: usize,
}

/// The output `official.py` wrote for one block, a row a token in upstream order.
pub struct Official(Mmap);

impl Official {
    pub fn open(dir: &Path, block: usize) -> std::io::Result<Self> {
        let path = dir.join(format!("official_{block}.f32"));
        // SAFETY: nothing writes the file while the example runs.
        Ok(Self(unsafe { Mmap::map(&File::open(path)?)? }))
    }

    /// Compares the rows of `tokens`, which follow `skip` others, at `(chip, row)` of `image`, the
    /// packed rows of all chips.
    pub fn compare(&self, image: &[bf16], tokens: &[(usize, usize)], skip: usize) -> Parity {
        const ROW: usize = WIDTH * 4;
        let want = &self.0[skip * ROW..][..tokens.len() * ROW];
        let capacity = image.len() / CHIPS / WIDTH;
        let part = tokens.len().div_ceil(64);
        let (all, worst) = std::thread::scope(|scope| {
            let parts: Vec<_> = tokens
                .chunks(part)
                .zip(want.chunks(part * ROW))
                .map(|(tokens, want)| {
                    scope.spawn(move || {
                        tokens.iter().zip(want.chunks_exact(ROW)).fold(
                            (Sums::default(), 0.0_f64),
                            |(sums, worst), (&(chip, row), want)| {
                                let got = &image[(chip * capacity + row) * WIDTH..][..WIDTH];
                                let row = Sums::default().row(got, want);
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
        });
        Parity {
            cosine: all.dot / (all.got.sqrt() * all.want.sqrt()),
            rel_l2: all.rel_l2(),
            worst_row_rel_l2: worst,
            nonfinite: all.nonfinite,
        }
    }
}
