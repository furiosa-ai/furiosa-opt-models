//! What a request computes on host: positions and the modulations of every step.
//!
//! Source: <https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/pipelines/qwenimage/pipeline_qwenimage.py>

use super::weights::{Dense, Host, Weights};
use super::{AXES, BLOCKS, HEAD, Hidden, Sinusoid};
use crate::tensor::memory::Memory;
use furiosa_opt_std::prelude::{AxisName, bf16};
use rayon::prelude::*;

/// Base of the rotary and of the timestep frequencies.
const THETA: f64 = 10_000.0;

/// The rows of the packed latents of an image, `height` by `width` patches of 2×2 latents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub height: usize,
    pub width: usize,
}

impl Grid {
    /// Image rows of the transformer.
    pub const fn rows(self) -> usize {
        self.height * self.width
    }

    /// The frame, row and column of image row `row`: both axes are centered, the larger half
    /// before zero.
    pub fn image(self, row: usize) -> [i32; 3] {
        let centered = |at: usize, count: usize| at as i32 - (count - count / 2) as i32;
        [
            0,
            centered(row / self.width, self.height),
            centered(row % self.width, self.width),
        ]
    }

    /// The coordinate text token `row` takes on every axis: past the image's larger half.
    pub fn text(self, row: usize) -> [i32; 3] {
        [(self.height.max(self.width) / 2 + row) as i32; 3]
    }
}

/// The rotation tables of a joint sequence, one row of `HEAD` features a position: `low` holds
/// `[cos | sin]`, `high` `[-sin | cos]`, for head features in the order of
/// [`paired`](super::weights::paired).
pub struct Positions {
    pub low: Vec<bf16>,
    pub high: Vec<bf16>,
}

impl Positions {
    /// The tables of the image's rows, then of `tokens` text rows, then zeros to `text` rows.
    ///
    /// A zero row turns its query and key to zero. The attention takes its maximum over every key
    /// and only then leaves out the absent ones, so a padding key must score the same however far
    /// the text is padded.
    pub fn new(grid: Grid, tokens: usize, text: usize) -> Self {
        let positions = (0..grid.rows())
            .map(|row| grid.image(row))
            .chain((0..tokens).map(|row| grid.text(row)));
        let capacity = (grid.rows() + text) * HEAD;
        let (mut low, mut high) = (Vec::with_capacity(capacity), Vec::with_capacity(capacity));
        for position in positions {
            let angles = angles(position);
            let cosine = angles.map(|angle| bf16::from_f32(angle.cos()));
            let sine = angles.map(|angle| bf16::from_f32(angle.sin()));
            low.extend(cosine);
            low.extend(sine);
            high.extend(angles.map(|angle| bf16::from_f32(-angle.sin())));
            high.extend(cosine);
        }
        low.resize(capacity, bf16::from_f32(0.0));
        high.resize(capacity, bf16::from_f32(0.0));
        Self { low, high }
    }
}

/// The modulations of one step, for every block and the velocity head.
pub struct Modulation {
    /// `BLOCKS * 2 * 4 + 2` rows of `Hidden` features: for each block, its image then its text
    /// stream, the attention's shift and `1 + scale`, then the feed-forward's; last the velocity
    /// head's shift and `1 + scale`.
    pub norms: Vec<bf16>,
    /// `BLOCKS * 2 * 2` rows of `Hidden` features: for each block and stream, the attention's
    /// gate, then the feed-forward's.
    pub gates: Vec<f32>,
}

impl Modulation {
    /// The modulations of every noise level of `levels`, each weight read once for all of them.
    ///
    /// `t = linear_2(silu(linear_1(sinusoid(1000 * level))))`, then each block's
    /// `linear(silu(t))`, in FP32 on the checkpoint's BF16 weights.
    pub fn schedule<X: Memory>(weights: &Weights<X, Host>, levels: &[f32]) -> Vec<Self> {
        let condition = conditions(weights, levels);
        let mut steps: Vec<Self> = (levels.iter())
            .map(|_| Self {
                norms: Vec::with_capacity((BLOCKS * 8 + 2) * Hidden::SIZE),
                gates: Vec::with_capacity(BLOCKS * 4 * Hidden::SIZE),
            })
            .collect();
        for layer in &weights.layers {
            for stream in [&layer.image.0, &layer.text.0] {
                for (step, rows) in steps.iter_mut().zip(stream.apply(&condition)) {
                    let mut chunks = rows.chunks_exact(Hidden::SIZE);
                    for _ in 0..2 {
                        let mut chunk = || chunks.next().expect("six chunks a stream");
                        let (shift, scale, gate) = (chunk(), chunk(), chunk());
                        step.norm(shift, scale);
                        step.gates.extend(gate);
                    }
                }
            }
        }
        for (step, rows) in steps.iter_mut().zip(weights.readout.0.apply(&condition)) {
            let (scale, shift) = rows.split_at(Hidden::SIZE);
            step.norm(shift, scale);
        }
        steps
    }

    fn norm(&mut self, shift: &[f32], scale: &[f32]) {
        self.norms.extend(shift.iter().copied().map(bf16::from_f32));
        let scale = scale.iter().map(|scale| bf16::from_f32(1.0 + scale));
        self.norms.extend(scale);
    }
}

impl<In: AxisName, Out: AxisName> Dense<In, Out, Host> {
    /// `weight * x + bias` of each input `x`, FP32 sums over BF16 weights.
    pub fn apply(&self, inputs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let rows: Vec<Vec<f32>> = (self.weight.0.par_chunks_exact(In::SIZE))
            .zip(&self.bias.0)
            .map_init(
                || vec![0.0; In::SIZE],
                |row, (weight, bias)| {
                    for (value, weight) in row.iter_mut().zip(weight) {
                        *value = weight.to_f32();
                    }
                    inputs.iter().map(|input| dot(row, input) + bias).collect()
                },
            )
            .collect();
        (0..inputs.len())
            .map(|input| rows.iter().map(|row| row[input]).collect())
            .collect()
    }
}

/// The angle of each feature pair of a head at `position`, in FP32 as the reference rounds them.
pub fn angles(position: [i32; 3]) -> [f32; HEAD / 2] {
    let mut angles = [0.0; HEAD / 2];
    let mut at = 0;
    for (coordinate, features) in position.into_iter().zip(AXES) {
        for pair in 0..features / 2 {
            let exponent = (2 * pair) as f32 / features as f32;
            let frequency = 1.0 / THETA.powf(f64::from(exponent)) as f32;
            angles[at] = coordinate as f32 * frequency;
            at += 1;
        }
    }
    angles
}

/// `silu` of the time embedding of each noise level.
fn conditions<X: Memory>(weights: &Weights<X, Host>, levels: &[f32]) -> Vec<Vec<f32>> {
    let time = &weights.time.0;
    let sinusoids: Vec<_> = levels.iter().map(|&level| sinusoid(level)).collect();
    let hidden = silu(time.input.apply(&sinusoids));
    silu(time.output.apply(&hidden))
}

/// Cosines, then sines, of `1000 * level` at frequencies `10000^(-i / 128)`.
pub fn sinusoid(level: f32) -> Vec<f32> {
    const HALF: usize = Sinusoid::SIZE / 2;
    let angle = |at: usize| {
        let exponent = -(THETA.ln() as f32) * at as f32 / HALF as f32;
        1000.0 * (level * f64::from(exponent).exp() as f32)
    };
    let cosines = (0..HALF).map(|at| angle(at).cos());
    cosines.chain((0..HALF).map(|at| angle(at).sin())).collect()
}

pub(super) fn silu(rows: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
    let silu = |value: f32| value / (1.0 + (-value).exp());
    (rows.into_iter())
        .map(|row| row.into_iter().map(silu).collect())
        .collect()
}

/// The sum of products, sixteen running sums at a time.
pub(super) fn dot(left: &[f32], right: &[f32]) -> f32 {
    let mut sums = [0.0; 16];
    let (left, right) = (left.as_chunks::<16>().0, right.as_chunks::<16>().0);
    for (left, right) in left.iter().zip(right) {
        for lane in 0..16 {
            sums[lane] += left[lane] * right[lane];
        }
    }
    sums.iter().sum()
}

#[cfg(test)]
mod tests {
    use super::super::weights::paired;
    use super::*;

    /// The four corners and the center of an uneven grid, and text past the larger half.
    #[test]
    fn centers_image_and_places_text_past_it() {
        let grid = Grid {
            height: 5,
            width: 4,
        };
        assert_eq!(grid.image(0), [0, -3, -2]);
        assert_eq!(grid.image(3), [0, -3, 1]);
        assert_eq!(grid.image(19), [0, 1, 1]);
        assert_eq!(grid.image(3 * 4 + 2), [0, 0, 0]);
        assert_eq!(grid.text(0), [2; 3]);
        assert_eq!(grid.text(7), [9; 3]);
    }

    /// The tables applied to features in the kernel's order turn each adjacent checkpoint pair by
    /// its angle: `(a + bi) * e^(i angle)`, evaluated in FP64 on the definition.
    #[test]
    fn tables_rotate_adjacent_checkpoint_pairs() {
        let grid = Grid {
            height: 6,
            width: 10,
        };
        let positions = Positions::new(grid, 3, 5);
        let head: Vec<f64> = (0..HEAD)
            .map(|d| (d * 37 % 29) as f64 / 7.0 - 2.0)
            .collect();
        for row in 0..grid.rows() + 3 {
            let coordinates = match row.checked_sub(grid.rows()) {
                None => grid.image(row),
                Some(row) => grid.text(row),
            };
            let table = |table: &[bf16], at: usize| f64::from(table[row * HEAD + at].to_f32());
            let mut rotated = [0.0; HEAD];
            for at in 0..HEAD {
                let pair = at % (HEAD / 2);
                let halves = [pair, pair + HEAD / 2].map(|at| head[paired(at)]);
                rotated[paired(at)] =
                    halves[0] * table(&positions.low, at) + halves[1] * table(&positions.high, at);
            }
            let mut first = 0;
            for (coordinate, features) in coordinates.into_iter().zip(AXES) {
                for pair in 0..features / 2 {
                    let angle = f64::from(coordinate)
                        / 10_000_f64.powf(2.0 * pair as f64 / features as f64);
                    let at = first + 2 * pair;
                    let expected = [
                        head[at] * angle.cos() - head[at + 1] * angle.sin(),
                        head[at] * angle.sin() + head[at + 1] * angle.cos(),
                    ];
                    for (got, expected) in rotated[at..].iter().zip(expected) {
                        assert!(
                            (got - expected).abs() < 0.02,
                            "{row} {at}: {got} {expected}"
                        );
                    }
                }
                first += features;
            }
        }
        for table in [positions.low, positions.high] {
            assert_eq!(table.len(), (grid.rows() + 5) * HEAD);
            let padding = &table[(grid.rows() + 3) * HEAD..];
            assert!(padding.iter().all(|value| value.to_f32() == 0.0));
        }
    }
}
