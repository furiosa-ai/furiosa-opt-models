#![feature(register_tool)]
#![register_tool(furiosa_opt)]

//! Cross-chip greedy selection on full-width BF16 vocabulary shards.
use furiosa_opt_models::{
    Op,
    load::Checkpoint,
    models::decoder::attention::exaone_moe::{Chips, Hidden, Vocabulary, head::Head},
    tensor::axis::Rows,
};
use furiosa_opt_std::prelude::*;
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
    let mut device = Device::new(Topology { chips: 4, pes: 8 }).unwrap();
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
