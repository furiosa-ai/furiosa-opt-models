//! Stream a contiguous quarter of the vocabulary per chip. Only maxima and global
//! reverse token ranks cross chip boundaries.
use super::{Chips, Hidden, Vocabulary};
use crate::Op;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::linear::stream::{self, ToDm};
use crate::ops::normalization::Spread;
use crate::ops::reduction::Argmax;
use crate::tensor::parallel::Part;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

type Local = Part<Vocabulary, 4>;
type Matrix = HbmTensor<bf16, Chips, stream::Ordered<Hidden, Local>>;

#[derive(DeviceSend)]
struct Packed {
    matrix: Matrix,
}

impl<'a> Load<&'a Checkpoint> for Packed {
    fn load(cx: &mut Context<'_>, src: &'a Checkpoint) -> Result<Self, LoadError> {
        cx.checkpoint(src, |cx| {
            cx.compare(src)?;
            let rows = src
                .host::<bf16, m![Vocabulary, Hidden], m![Vocabulary, Hidden]>(cx)?
                .into_vec();
            type Block = stream::Block<Hidden, Local>;
            type Pass = stream::PassRows<Hidden, Local>;
            type Chunk = stream::Chunk<Hidden>;
            let mut packed = Vec::with_capacity(rows.len());
            for chip in rows.chunks_exact(Local::SIZE * Hidden::SIZE) {
                for pass in (0..Block::SIZE).step_by(Pass::SIZE) {
                    for block in chip.chunks_exact(Block::SIZE * Hidden::SIZE) {
                        for feature in (0..Hidden::SIZE).step_by(Chunk::SIZE) {
                            for output in pass..pass + Pass::SIZE {
                                let start = output * Hidden::SIZE + feature;
                                packed.extend_from_slice(&block[start..start + Chunk::SIZE]);
                            }
                        }
                    }
                }
            }
            Ok(Self {
                matrix: Matrix::load(
                    cx,
                    HostTensor::<bf16, m![{Chips},{stream::Ordered<Hidden,Local>}]>::from_vec(
                        packed,
                    ),
                )?,
            })
        })
    }
}
type Column<D> = HbmTensor<D, Chips, m![Local]>;

#[derive(DeviceSend, Load)]
pub struct Head {
    weight: Packed,
    #[load(with = zero)]
    bias: Column<f32>,
    #[load(with = ranks)]
    indices: Column<i32>,
}

impl<R: AxisName> Op<&HbmTensor<bf16, Chips, m![R, Hidden]>> for Head {
    type Output = HbmTensor<i32, Chips, m![R]>;
    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![R, Hidden]>,
    ) -> Self::Output {
        let hidden: Spread<Hidden, R, Chips> = input.to_dm(&mut device.tdma);
        let columns = ToDm::<Hidden>(PhantomData);
        let bias = columns.forward(device, &self.bias);
        let ranks = columns.forward(device, &self.indices);
        let select = Argmax::<Local, Chips, _>::new(ranks);
        let mut candidates = select.candidates::<R>();
        stream::ordered::<Hidden, Local, R, Chips>(
            device,
            &self.weight.matrix,
            &hidden,
            &bias,
            &mut candidates,
        );
        candidates
            .sharded::<Vocabulary>(device)
            .to_hbm(&mut device.tdma)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::axis::Rows;
    use safetensors::Dtype;

    #[device(chip = 4)]
    fn predict<R: AxisName>(
        device: &mut Device,
        head: &Head,
        input: &HbmTensor<bf16, Chips, m![R, Hidden]>,
    ) -> HbmTensor<i32, Chips, m![R]> {
        head.forward(device, input)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn greedy_selects_across_shards() {
        let mut device = crate::tests::open(predict.topology());
        let mut checkpoint = Checkpoint::default();
        let mut matrix = vec![0u8; Vocabulary::SIZE * Hidden::SIZE * 2];
        let winners = [153599, 38400, 77001, 144];
        for (j, &t) in winners.iter().enumerate() {
            let pos = (t * Hidden::SIZE + j) * 2;
            matrix[pos..pos + 2].copy_from_slice(&bf16::from_f32(1.).to_bits().to_le_bytes());
        }
        let tie = (140000 * Hidden::SIZE + 3) * 2;
        matrix[tie..tie + 2].copy_from_slice(&bf16::from_f32(1.).to_bits().to_le_bytes());
        checkpoint
            .insert(
                "weight",
                Dtype::BF16,
                &[Vocabulary::SIZE, Hidden::SIZE],
                matrix,
            )
            .unwrap();
        let head = checkpoint.load::<Head>(&mut device).unwrap();
        drop(checkpoint);
        async fn run<R: AxisName>(device: &mut Device, head: &Head, expected: &[usize]) {
            let mut data = vec![bf16::from_f32(0.); R::SIZE * Hidden::SIZE];
            for i in 0..R::SIZE {
                data[i * Hidden::SIZE + i % 4] = bf16::from_f32(1.);
            }
            let x = HostTensor::<bf16, m![{ Chips }, R, Hidden]>::from_vec(data.repeat(4))
                .to_hbm::<Chips, m![R, Hidden]>(&mut device.pdma)
                .await
                .unwrap();
            let got = launch(predict, (&mut *device, head, &x))
                .await
                .unwrap()
                .to_host::<m![{ Chips }, R]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (i, t) in got.into_iter().enumerate() {
                assert_eq!(t as usize, expected[i % R::SIZE % 4]);
            }
        }
        run::<Rows<1>>(&mut device, &head, &winners).await;
        run::<Rows<4>>(&mut device, &head, &winners).await;
        run::<Rows<16>>(&mut device, &head, &winners).await;
        run::<Rows<128>>(&mut device, &head, &winners).await;
    }
}

fn zero(_: &Checkpoint, cx: &mut Context<'_>) -> Result<Column<f32>, LoadError> {
    Column::load(
        cx,
        HostTensor::<f32, m![{ Chips }, Local]>::from_vec(vec![0.; Vocabulary::SIZE]),
    )
}

fn ranks(_: &Checkpoint, cx: &mut Context<'_>) -> Result<Column<i32>, LoadError> {
    let ranks: Vec<_> = (0..Vocabulary::SIZE as i32).rev().collect();
    Column::load(cx, HostTensor::<i32, m![{ Chips }, Local]>::from_vec(ranks))
}
