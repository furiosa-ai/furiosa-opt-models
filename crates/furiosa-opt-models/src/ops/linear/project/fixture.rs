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
}
