//! Contract two gate/up weights from one input tile and store their rounded SwiGLU product.

use super::live::{Projection, Slab};
use super::{B, Load, Nr, Offset, Result, Rows, Store};
use crate::functional::activation::swiglu;
use crate::tensor::{dm, live::Live, prelude::*};
use core::marker::PhantomData;

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Projection<'_, I, O, R, Chips, ()> {
    /// Project a SwiGLU pair from a shared input register and store only its rounded product.
    pub(crate) fn gate<LE, X, Y, U>(
        &self,
        device: &mut Device,
        up_weight: &HbmTensor<bf16, Chips, m![O, I]>,
        rows: &X,
        work: &Live<(), X::Envelope, U>,
        output: &mut Y,
    ) where
        LE: M,
        X: Load<I, O, R, Chips, Order = LE>,
        Y: Store<bf16, I, O, R, Chips, Envelope = X::Envelope, Order = Rows<I, O, R>>,
        U: AxisName,
    {
        type Time<I, O, R> = m![{ B<R> } % 8, O % ({ Nr<I, O, R> }) / 8];
        self.run(
            device,
            rows,
            work.with(()),
            output,
            |device, pass| {
                let gate: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = dm();
                let up: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = dm();
                (
                    self.weight.slab(device, pass),
                    up_weight.slab(device, pass),
                    gate,
                    up,
                )
            },
            |device, (gate_weights, up_weights, gate, up), (), register, product| {
                <() as Offset<I, O, R, Chips>>::contract(
                    device,
                    (gate_weights, &()),
                    register,
                    gate,
                );
                <() as Offset<I, O, R, Chips>>::contract(device, (up_weights, &()), register, up);
                swiglu(
                    device,
                    ((&*gate, &*up), product, PhantomData::<(O, Time<I, O, R>)>),
                );
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::Passes;
    use super::*;
    use crate::Module;
    use crate::functional::linear::linear;
    use crate::functional::linear::panels::FeaturePanels;
    use crate::functional::normalization::EPSILON;
    use crate::modules::normalization::RmsNorm;
    use crate::tensor::scalar::{F32, Index};
    use crate::tensor::{Ones, Parameter};
    use furiosa_opt_std::runtime::launch;

    axes![Capacity = 512, Tile = 128, Width = 4096, Expansion = 5120];
    type Chip = m![1];
    type Norm = RmsNorm<Width, F32<EPSILON>, Chip, Ones<Parameter<m![Width]>>>;
    type Prompt = HbmTensor<bf16, Chip, m![Capacity, Width]>;
    type GateOrUp = HbmTensor<bf16, Chip, m![Expansion, Width]>;
    type Down = HbmTensor<bf16, Chip, m![Width, Expansion]>;

    #[device(chip = 1)]
    fn feed_forward(
        device: &mut Device,
        norm: &Norm,
        rows: &Prompt,
        gate: &GateOrUp,
        up: &GateOrUp,
        down: &Down,
        count: &Index<Chip>,
    ) -> Prompt {
        const {
            assert!(Passes::<Width, Expansion, Tile>::SIZE > 1);
            assert!(Passes::<Expansion, Width, Tile>::SIZE > 1);
        }
        let work = Live::<(), Capacity, Tile>::read_blocks(count);
        let normalized = FeaturePanels::normalize(
            device,
            |device, rows| norm.forward(device, rows),
            rows,
            &work,
        );
        let product = crate::functional::activation::swiglu(device, (gate, up, &normalized, &work));
        linear(device, (&work.with(product), down, &())).into_value()
    }

    fn dense<I: AxisName, O: AxisName>(seed: usize) -> Vec<bf16> {
        (0..O::SIZE * I::SIZE)
            .map(|at| {
                let row = at / I::SIZE;
                let column = at % I::SIZE;
                let value =
                    ((row * 31 + column * 17 + (row ^ column) * 7 + seed) % 61) as f32 - 30.0;
                bf16::from_f32(value / 1024.0)
            })
            .collect()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn projects_normalized_rows_and_rounded_swiglu_products() {
        let mut device = crate::tests::open(feed_forward.topology());
        let input: Vec<bf16> = (0..Capacity::SIZE * Width::SIZE)
            .map(|at| {
                let row = at / Width::SIZE;
                let feature = at % Width::SIZE;
                let value = ((row * 19 + feature * 13 + (row ^ feature) * 5) % 53) as f32 - 26.0;
                bf16::from_f32(value / 32.0)
            })
            .collect();
        let gate_data = dense::<Width, Expansion>(11);
        let up_data = dense::<Width, Expansion>(29);
        let down_data = dense::<Expansion, Width>(47);

        let rows = HostTensor::<bf16, m![Capacity, Width]>::from_vec(input.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let gate = HostTensor::<bf16, m![Expansion, Width]>::from_vec(gate_data.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let up = HostTensor::<bf16, m![Expansion, Width]>::from_vec(up_data.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let down = HostTensor::<bf16, m![Width, Expansion]>::from_vec(down_data.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let gain = HostTensor::<bf16, m![Width]>::from_vec(vec![bf16::from_f32(1.0); Width::SIZE])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let norm = Norm::new(Ones(Parameter::new(gain)));

        let checked_offsets = [0, 7, 63, 64, 127];
        let epsilon = f64::from(f32::from_bits(EPSILON as u32));
        let checked_rows: Vec<usize> = (0..Capacity::SIZE / Tile::SIZE)
            .flat_map(|panel| {
                checked_offsets
                    .into_iter()
                    .map(move |off| panel * Tile::SIZE + off)
            })
            .collect();
        let expected: Vec<Vec<f32>> = checked_rows
            .iter()
            .map(|&row| {
                let slice = &input[row * Width::SIZE..(row + 1) * Width::SIZE];
                let mean_sq = slice
                    .iter()
                    .map(|v| {
                        let x = f64::from(v.to_f32());
                        x * x
                    })
                    .sum::<f64>()
                    / Width::SIZE as f64;
                let inv = 1.0 / (mean_sq + epsilon).sqrt();
                let normed: Vec<f32> = slice
                    .iter()
                    .map(|v| bf16::from_f32((f64::from(v.to_f32()) * inv) as f32).to_f32())
                    .collect();
                let gated: Vec<f32> = (0..Expansion::SIZE)
                    .map(|out| {
                        let g_row = &gate_data[out * Width::SIZE..(out + 1) * Width::SIZE];
                        let u_row = &up_data[out * Width::SIZE..(out + 1) * Width::SIZE];
                        let g_sum: f64 = normed
                            .iter()
                            .zip(g_row)
                            .map(|(&x, w)| f64::from(x) * f64::from(w.to_f32()))
                            .sum();
                        let u_sum: f64 = normed
                            .iter()
                            .zip(u_row)
                            .map(|(&x, w)| f64::from(x) * f64::from(w.to_f32()))
                            .sum();
                        let g = bf16::from_f32(g_sum as f32).to_f32();
                        let u = bf16::from_f32(u_sum as f32).to_f32();
                        let silu = bf16::from_f32(g / (1.0 + (-g).exp())).to_f32();
                        bf16::from_f32(silu * u).to_f32()
                    })
                    .collect();
                (0..Width::SIZE)
                    .map(|out| {
                        let d_row = &down_data[out * Expansion::SIZE..(out + 1) * Expansion::SIZE];
                        let sum: f64 = gated
                            .iter()
                            .zip(d_row)
                            .map(|(&x, w)| f64::from(x) * f64::from(w.to_f32()))
                            .sum();
                        bf16::from_f32(sum as f32).to_f32()
                    })
                    .collect()
            })
            .collect();

        // Cover empty prefix, odd epilogues (1, 3), even epilogues (2, 4), and the main pair loop (3, 4).
        for blocks in [0usize, 1, 2, 3, 4] {
            let count = HostTensor::<i32, m![1]>::from_vec(vec![blocks as i32])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let output = launch(
                feed_forward,
                (&mut device, &norm, &rows, &gate, &up, &down, &count),
            )
            .await
            .unwrap()
            .to_host::<m![Capacity, Width]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
            for (index, &row) in checked_rows
                .iter()
                .enumerate()
                .take(blocks * checked_offsets.len())
            {
                for feature in 0..Width::SIZE {
                    let got = output[row * Width::SIZE + feature].to_f32();
                    let want = expected[index][feature];
                    let tolerance = want.abs() * 0.02 + 1.0 / 64.0;
                    assert!(
                        (got - want).abs() <= tolerance,
                        "blocks {blocks}, row {row}, feature {feature}: {got} != {want}"
                    );
                }
            }
        }
    }
}
