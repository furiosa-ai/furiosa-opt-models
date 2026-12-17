//! Verify four-chip reduction of K-EXAONE row shards against the canonical FP32 tree.
#![cfg(feature = "test-support")]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]

use furiosa_opt_models::Op;
use furiosa_opt_models::models::decoder::attention::exaone_moe::{Chips, Hidden};
use furiosa_opt_models::ops::collective::AllReduce;
use furiosa_opt_models::tensor::{axis::Rows, parallel::Parallel};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;

type Partial<R> = HbmTensor<bf16, Chips, m![R, Hidden]>;

#[device(chip = 4)]
fn sum<R: AxisName>(device: &mut Device, residual: &Partial<R>, input: Partial<R>) -> Partial<R> {
    AllReduce::<Parallel<4>>::default().forward(device, (residual, input))
}

#[device(chip = 4)]
fn combined<R: AxisName>(
    device: &mut Device,
    residual: &Partial<R>,
    routed: &Partial<R>,
    shared: &Partial<R>,
) -> Partial<R> {
    AllReduce::<Parallel<4>>::default().forward(device, (residual, (routed, shared)))
}

async fn check<R: AxisName>(device: &mut Device, paired: bool) {
    let cells = R::SIZE * Hidden::SIZE;
    let input: Vec<_> = (0..4 * cells)
        .map(|i| {
            let chip = i / cells;
            let cell = i % cells;
            // The small terms disappear if the two large terms are not summed first.
            if cell % 13 == 0 {
                return bf16::from_f32([67108864., -67108864., 1., 0.125][chip]);
            }
            // After the opposite signs cancel exactly, the update is halfway
            // between adjacent BF16 values. Exercise both directions of ties-to-even.
            if cell % 17 == 0 {
                let base = if cell % 2 == 0 { 1. } else { 1.0078125 };
                return bf16::from_f32([67108864., -67108864., base, 1. / 256.][chip]);
            }
            let word = (cell as u32 ^ ((chip as u32 + 1) << 26)).wrapping_mul(0x9e3779b9);
            let sign = (word >> 16) as u16 & 0x8000;
            let exponent = 102 + ((word >> 7) % 51) as u16;
            bf16::from_bits(sign | (exponent << 7) | (word as u16 & 127))
        })
        .collect();
    let prior: Vec<_> = (0..cells)
        .map(|i| {
            if i % 17 == 0 {
                bf16::from_f32(0.)
            } else {
                bf16::from_f32((i % 137) as f32 / 8. - 8.)
            }
        })
        .collect();
    let shared = |i: usize| bf16::from_f32((i % 1539) as f32 / 256. - 3.);
    let expected: Vec<_> = (0..cells)
        .map(|cell| {
            let val = |k: usize| {
                let i = k * cells + cell;
                let routed = input[i].to_f32();
                if paired {
                    // The shared and routed parts round together on each
                    // chip before entering the cross-chip FP32 reduction.
                    bf16::from_f32(routed + shared(i).to_f32()).to_f32()
                } else {
                    routed
                }
            };
            let update = bf16::from_f32((val(0) + val(1)) + (val(2) + val(3)));
            bf16::from_f32(prior[cell].to_f32() + update.to_f32())
        })
        .collect();
    let partial: Partial<R> = HostTensor::<bf16, m![{ Chips }, R, Hidden]>::from_vec(input)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let residual: Partial<R> =
        HostTensor::<bf16, m![{ Chips }, R, Hidden]>::from_vec(prior.repeat(4))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let output = if paired {
        let other = HostTensor::<bf16, m![{ Chips }, R, Hidden]>::from_vec(
            (0..4 * cells).map(shared).collect::<Vec<_>>(),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        launch(combined, (&mut *device, &residual, &partial, &other))
            .await
            .unwrap()
    } else {
        launch(sum, (&mut *device, &residual, partial))
            .await
            .unwrap()
    };
    let total = output
        .to_host::<m![{ Chips }, R, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    assert_eq!(total.len(), 4 * cells);
    for (i, got) in total.into_iter().enumerate() {
        assert_eq!(
            got.to_bits(),
            expected[i % cells].to_bits(),
            "paired {paired} rows {} chip {} cell {}, expected {} got {}",
            R::SIZE,
            i / cells,
            i % cells,
            expected[i % cells].to_f32(),
            got.to_f32()
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn reduction_matches_pairwise_f32() {
    let mut device = furiosa_opt_models::tests::open(sum.topology());
    for paired in [false, true] {
        check::<Rows<1>>(&mut device, paired).await;
        check::<Rows<4>>(&mut device, paired).await;
        check::<Rows<8>>(&mut device, paired).await;
        check::<Rows<16>>(&mut device, paired).await;
        check::<Rows<32>>(&mut device, paired).await;
        check::<Rows<64>>(&mut device, paired).await;
        check::<Rows<128>>(&mut device, paired).await;
        check::<Rows<256>>(&mut device, paired).await;
        check::<Rows<512>>(&mut device, paired).await;
        check::<Rows<1024>>(&mut device, paired).await;
    }
}
