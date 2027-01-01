//! What attention over whole rows is made of: its heads, and the rows a launch packs.

use crate::tensor::prelude::*;
use core::marker::PhantomData;

pub mod head;

/// A row's query, key and value columns, `W` each, in that order.
#[derive(Clone, Debug)]
pub struct Joint<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Joint<W> {
    const NAME: Ident = Ident::new("Joint");
    const SIZE: usize = 3 * W::SIZE;
}

/// How many whole `Of`s an `All` holds.
#[derive(Clone, Debug)]
pub struct Pieces<All, Of>(PhantomData<(All, Of)>);

impl<All: AxisName, Of: AxisName> AxisName for Pieces<All, Of> {
    const NAME: Ident = Ident::new("Pieces");
    const SIZE: usize = {
        assert!(All::SIZE.is_multiple_of(Of::SIZE));
        All::SIZE / Of::SIZE
    };
}

pub(crate) mod heads;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::functional::attention::Rows;
    use crate::functional::normalization::tests::random;
    use crate::modules::normalization::RmsNorm;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    type HeadNorm<H> =
        RmsNorm<H, HbmTensor<f32, m![1], m![1]>, m![1], HbmTensor<f32, m![1], m![H]>>;

    struct Fixture;

    axes![
        Head = 128,
        Width = 7168,
        Count = 512,
        Shard = 1792,
        Sharded = 2048,
        TileWidth = 2048,
        ShortHead = 64
    ];

    axes![
        Input = 5376,
        Bundle = 128,
        Double = 256,
        Query = 7168,
        Local = 1792
    ];

    impl Fixture {
        async fn heads_normalize_alone<Width: AxisName, Count: AxisName, Head: AxisName>() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let inputs: Vec<bf16> = random(Count::SIZE * Width::SIZE, 0x2545_f491_4f6c_dd1d)
                .iter()
                .enumerate()
                .map(|(index, v)| {
                    bf16::from_f32(v.to_f32() * (1 << (index / Head::SIZE % 10)) as f32)
                })
                .collect();
            let weight: Vec<f32> = random(Head::SIZE, 0x9e37_79b9_7f4a_7c15)
                .iter()
                .map(|v| v.to_f32())
                .collect();
            let norm: HeadNorm<Head> = RmsNorm {
                weight: HostTensor::<f32, m![Head]>::from_vec(weight.clone())
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                epsilon: HostTensor::<f32, m![1]>::from_vec(vec![1e-5])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                features: PhantomData,
            };
            let input = HostTensor::<bf16, m![Count, Width]>::from_vec(inputs.clone())
                .to_hbm::<m![1], m![Count, Width]>(&mut device.pdma)
                .await
                .unwrap();
            let output = launch(normalized, (&mut device, &norm, &input))
                .await
                .unwrap()
                .to_host::<m![Count, Width]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (head, values) in inputs.chunks_exact(Head::SIZE).enumerate() {
                let mean = values
                    .iter()
                    .map(|v| f64::from(v.to_f32()).powi(2))
                    .sum::<f64>()
                    / Head::SIZE as f64;
                let inverse = 1.0 / (mean + 1e-5).sqrt();
                for (dim, value) in values.iter().enumerate() {
                    let expected = f64::from(value.to_f32()) * inverse * f64::from(weight[dim]);
                    let got = f64::from(output[head * Head::SIZE + dim].to_f32());
                    assert!(
                        (got - expected).abs() <= expected.abs() / 128.0 + 1e-3,
                        "row {} head {} dim {dim}: {got} vs {expected}",
                        head / (Width::SIZE / Head::SIZE),
                        head % (Width::SIZE / Head::SIZE),
                    );
                }
            }
        }
    }

    #[device(chip = 1)]
    fn normalized<W: AxisName, C: AxisName, H: AxisName>(
        device: &mut Device,
        norm: &HeadNorm<H>,
        input: &Rows<bf16, C, W>,
    ) -> Rows<bf16, C, W> {
        Module::forward(norm, device, input)
    }

    /// Each head of each row is RMS-normalized alone, as the FP64 definition rounded once to BF16;
    /// a row's heads differ in magnitude by up to 2^9, so a statistic shared across heads fails.
    #[tokio::test(flavor = "current_thread")]
    async fn normalizes_each_head_alone() {
        Fixture::heads_normalize_alone::<Width, Count, Head>().await;
        Fixture::heads_normalize_alone::<Shard, Sharded, Head>().await;
        Fixture::heads_normalize_alone::<TileWidth, Sharded, ShortHead>().await;
    }
}
