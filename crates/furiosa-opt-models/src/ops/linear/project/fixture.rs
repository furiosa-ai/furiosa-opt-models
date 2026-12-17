//! A cancellation row from Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca.
//! The normalized BF16 prompt rows 6, 10, 9 and online per-channel V weight rows 67, 72,
//! 396, 418 are stored as little-endian BF16 input/code values, then four FP32 scales.
//! Each code is an exact E4M3 value; restoring it rounds once to BF16 as Matrix::tile does.

use furiosa_opt_std::prelude::{bf16, f8e4m3};

pub(super) const WIDTH: usize = 1024;
pub(super) const INPUTS: usize = 3;
pub(super) const WEIGHTS: usize = 4;
const DATA: &[u8; (INPUTS + WEIGHTS) * WIDTH * 2 + WEIGHTS * 4] =
    include_bytes!("kv-cancellation.bin");

pub(super) struct Fixture {
    pub input: [bf16; INPUTS * WIDTH],
    pub codes: [bf16; WEIGHTS * WIDTH],
    pub scales: [f32; WEIGHTS],
}

impl Fixture {
    pub fn new() -> Self {
        let read =
            |at: usize| bf16::from_bits(u16::from_le_bytes([DATA[at * 2], DATA[at * 2 + 1]]));
        Self {
            input: core::array::from_fn(read),
            codes: core::array::from_fn(|at| read(INPUTS * WIDTH + at)),
            scales: core::array::from_fn(|at| {
                let offset = (INPUTS + WEIGHTS) * WIDTH * 2 + at * 4;
                f32::from_le_bytes(DATA[offset..offset + 4].try_into().unwrap())
            }),
        }
    }

    pub fn restored(&self, row: usize, feature: usize) -> bf16 {
        bf16::from_f32(self.codes[row * WIDTH + feature].to_f32() * self.scales[row])
    }

    pub fn expected(&self, input: usize, output: usize) -> f64 {
        (0..WIDTH)
            .map(|feature| {
                f64::from(self.input[input * WIDTH + feature].to_f32())
                    * f64::from(self.restored(output, feature).to_f32())
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cancellation_fixture_has_exact_non_tie_oracles() {
        let fixture = Fixture::new();
        assert!(
            fixture
                .scales
                .iter()
                .all(|scale| scale.is_finite() && *scale > 0.0)
        );
        for code in fixture.codes {
            assert_eq!(f8e4m3::from_f32(code.to_f32()).to_f32(), code.to_f32());
        }
        let value = fixture.expected(0, 0);
        assert_eq!(value, 0.007553118452051422);
        let midpoint = (0.007537841796875 + 0.007568359375) / 2.0;
        assert!(value > midpoint && value - midpoint > 1.7e-8);
        assert_eq!(bf16::from_f32(value as f32).to_f32(), 0.007568359375);
        assert_eq!(
            bf16::from_f32(fixture.expected(1, 1) as f32).to_f32(),
            -1.5020370483398438e-5
        );
        assert_eq!(
            bf16::from_f32(fixture.expected(1, 2) as f32).to_f32(),
            -4.738569259643555e-6
        );
        assert_eq!(
            bf16::from_f32(fixture.expected(2, 3) as f32).to_f32(),
            -8.344650268554688e-6
        );
    }

    /// Both the stored NPU cancellation row and independent FP64 dot products bound the
    /// final BF16 answer. Keep the discarded part of each partial sum through reduction.
    #[test]
    fn kv_cancellation_parts_retain_their_bf16_rounding_residuals() {
        fn sum(values: &[f32], order: usize) -> f32 {
            match order {
                0 => values.iter().copied().sum(),
                1 => values.iter().rev().copied().sum(),
                2 => values
                    .iter()
                    .step_by(2)
                    .chain(values.iter().skip(1).step_by(2))
                    .copied()
                    .sum(),
                3 => {
                    let mut values = values.to_vec();
                    while values.len() > 1 {
                        values = values.chunks_exact(2).map(|p| p[0] + p[1]).collect();
                    }
                    values[0]
                }
                4 => {
                    let mut lanes = [0.0f32; 8];
                    for chunk in values.chunks_exact(8) {
                        for (lane, &value) in lanes.iter_mut().zip(chunk) {
                            *lane += value;
                        }
                    }
                    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
                        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
                }
                _ => unreachable!(),
            }
        }
        let fixture = Fixture::new();
        let partials = |input: usize, output: usize, order: usize| {
            (0..WIDTH / 32)
                .map(|part| {
                    let products = core::array::from_fn::<_, 32, _>(|at| {
                        let at = 32 * part + at;
                        fixture.input[input * WIDTH + at].to_f32()
                            * fixture.restored(output, at).to_f32()
                    });
                    sum(&products, order)
                })
                .collect::<Vec<_>>()
        };
        // This independent eight-lane sum reproduces the captured row10/column72 failure.
        let ordinary = sum(&partials(1, 1, 4), 4);
        assert_eq!(bf16::from_f32(ordinary).to_f32(), -1.5079975128173828e-5);
        assert_ne!(
            bf16::from_f32(ordinary),
            bf16::from_f32(fixture.expected(1, 1) as f32)
        );
        for inner in 0..5 {
            for outer in 0..5 {
                for input in 0..INPUTS {
                    for output in 0..WEIGHTS {
                        let partial = partials(input, output, inner);
                        let high = partial
                            .iter()
                            .map(|&p| bf16::from_f32(p).to_f32())
                            .collect::<Vec<_>>();
                        let low = partial
                            .iter()
                            .zip(&high)
                            .map(|(&p, &h)| p - h)
                            .collect::<Vec<_>>();
                        let actual = bf16::from_f32(sum(&high, outer) + sum(&low, outer));
                        let expected = bf16::from_f32(fixture.expected(input, output) as f32);
                        assert_eq!(
                            actual, expected,
                            "input{input} output{output} inner{inner} outer{outer}"
                        );
                    }
                }
            }
        }
    }
}
