use super::super::fp8;
use super::{Project, fixture};
use crate::tensor::live::Live;
use crate::tensor::parallel::Chip;
use crate::tests::DEVICE;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;

axes![InputFeatures = 1024, OutputFeatures = 1024, SampleRows = 64];

type Input = HbmTensor<bf16, Chip, m![SampleRows, InputFeatures]>;
type Output = HbmTensor<bf16, Chip, m![SampleRows, OutputFeatures]>;
type Dense = HbmTensor<bf16, Chip, m![OutputFeatures, InputFeatures]>;
type Coded = fp8::ChannelScaled<InputFeatures, OutputFeatures>;

#[device(chip = 1)]
fn project_dense(device: &mut Device, weight: &Dense, input: &Input, output: &mut Output) {
    weight.project(device, Live::all(), input, output);
}

#[device(chip = 1)]
fn project_fp8(device: &mut Device, weight: &Coded, input: &Input, output: &mut Output) {
    weight.project(device, Live::all(), input, output);
}

async fn check_cancellation(coded: bool) {
    let _lease = DEVICE.lock().await;
    let mut device = crate::tests::open(project_dense.topology());
    let fixture = fixture::Fixture::new();
    let input: Vec<_> = (0..SampleRows::SIZE)
        .flat_map(|row| {
            fixture.input[row % fixture::INPUTS * fixture::WIDTH..][..fixture::WIDTH]
                .iter()
                .copied()
        })
        .collect();
    let input = HostTensor::<bf16, m![SampleRows, InputFeatures]>::from_vec(input)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    // Host allocations reach HBM through PDMA; `Output::new()` is device scratch.
    // A sentinel also proves the projection writes every row and the zero weight tail.
    let mut output: Output = HostTensor::<bf16, m![SampleRows, OutputFeatures]>::from_vec(vec![
        bf16::from_f32(-123.0);
        SampleRows::SIZE * OutputFeatures::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    if coded {
        let codes: Vec<_> = (0..OutputFeatures::SIZE * InputFeatures::SIZE)
            .map(|at| {
                f8e4m3::from_f32(if at / InputFeatures::SIZE < fixture::WEIGHTS {
                    fixture.codes[at].to_f32()
                } else {
                    0.0
                })
            })
            .collect();
        let scales: Vec<_> = (0..OutputFeatures::SIZE * 8)
            .map(|at| {
                if at / 8 < fixture::WEIGHTS {
                    fixture.scales[at / 8]
                } else {
                    1.0
                }
            })
            .collect();
        let weight = Coded::new(
            HostTensor::<f8e4m3, m![OutputFeatures, InputFeatures]>::from_vec(codes)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            HostTensor::<f32, m![OutputFeatures, 1 # 8]>::from_vec(scales)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            (),
        );
        launch(project_fp8, (&mut device, &weight, &input, &mut output))
            .await
            .unwrap();
    } else {
        let values: Vec<_> = (0..OutputFeatures::SIZE * InputFeatures::SIZE)
            .map(|at| {
                if at / InputFeatures::SIZE < fixture::WEIGHTS {
                    fixture.restored(at / InputFeatures::SIZE, at % InputFeatures::SIZE)
                } else {
                    bf16::from_f32(0.0)
                }
            })
            .collect();
        let weight = HostTensor::<bf16, m![OutputFeatures, InputFeatures]>::from_vec(values)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        launch(project_dense, (&mut device, &weight, &input, &mut output))
            .await
            .unwrap();
    }
    let got = output
        .to_host::<m![SampleRows, OutputFeatures]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    for row in 0..SampleRows::SIZE {
        for column in 0..fixture::WEIGHTS {
            let expected = bf16::from_f32(fixture.expected(row % fixture::INPUTS, column) as f32);
            assert_eq!(
                got[row * OutputFeatures::SIZE + column],
                expected,
                "row {row}, output {column}, coded {coded}"
            );
        }
        assert!(
            got[row * OutputFeatures::SIZE + fixture::WEIGHTS..]
                [..OutputFeatures::SIZE - fixture::WEIGHTS]
                .iter()
                .all(|value| value.to_f32() == 0.0)
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn dense_kv_projection_rounds_cancellation_rows_as_fp64_oracle() {
    check_cancellation(false).await;
}

#[tokio::test(flavor = "current_thread")]
async fn fp8_kv_projection_rounds_cancellation_rows_as_fp64_oracle() {
    check_cancellation(true).await;
}
