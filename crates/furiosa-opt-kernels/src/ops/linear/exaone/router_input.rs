//! Prefill gate scores for the 6,144-wide router.
//!
//! Each cluster owns 64 experts during the projection. Use one row
//! group per four experts in each block, up to sixteen groups and
//! a full block of 64 experts for a 512-row projection.
//!
//! A slice still sums 384 consecutive inputs. The sixteen partitions
//! reduce in their original order, preserving FP32 scores before top-k.

use super::{Chips, E, Each, Tokens};
use crate::ops::linear::kernel::{Contraction, Unrounded};
use furiosa_opt_std::prelude::*;

type C = m![E / 64];
type S<R, H, const N: usize, const B: usize> = m![R / (R / { N }), E % 64 / { B }, H / 384];
type Red<R, const N: usize, const B: usize> = m![R/(R/{N}),E%64/{B},1#16];

type Bank<R, H, const N: usize, const B: usize> =
    DmTensor<bf16, Chips, C, S<R, H, N, B>, m![E % { B }, H % 384]>;

type Input<R, H, const N: usize, const B: usize> =
    DmTensor<bf16, Chips, C, S<R, H, N, B>, m![R % (R / { N }), H % 384]>;

fn project<R: AxisName, H: AxisName, const N: usize, const B: usize>(
    device: &mut Device,
    x: &Input<R, H, N, B>,
    w: &Bank<R, H, N, B>,
) -> DmTensor<f32, Chips, C, Red<R, N, B>, m![R % (R / { N }), E % { B } / 2, E % 2]> {
    const {
        assert!(
            H::SIZE == 6144 && E::SIZE == 128 && R::SIZE.is_multiple_of(N * 8) && N * 64 == B * 16
        );
    }
    let lanes: TrfTensor<
        bf16,
        Chips,
        C,
        S<R, H, N, B>,
        m![R % 8],
        m![R % (R / { N }) / 8, H % 384],
    > = device
        .sub
        .begin(x.view())
        .fetch::<m![R % 8, R % (R / { N }) / 8, H % 384 / 16], m![H % 16]>()
        .collect::<m![R % 8, R % (R / { N }) / 8, H % 384 / 16], m![H % 16]>()
        .to_trf();
    let sums = Contraction::<H, E>::sums::<
        bf16,
        C,
        S<R, H, N, B>,
        m![E % { B }],
        m![H % 384],
        m![R % (R / { N }) / 8],
        m![R % 8],
        Chips,
    >(device, w, &lanes);
    let output: DmTensor<f32, Chips, C, Red<R, N, B>, m![R % (R / { N }), E % { B } / 2, E % 2]> =
        Unrounded::finish::<
            _,
            _,
            Red<R, N, B>,
            _,
            _,
            _,
            m![E % { B } / 2, R % (R / { N }) / 8, R % 8],
            m![E % 2],
            _,
        >(sums)
        .commit();
    output
}

pub(super) fn scores<R: AxisName, H: AxisName>(
    device: &mut Device,
    input: &Tokens<R, H>,
    gate: &HbmTensor<bf16, Chips, m![E, H]>,
) -> Each<f32, R> {
    if const { matches!(R::SIZE, 32 | 64) } {
        let x = input.to_dm(&mut device.tdma);
        let w = gate.to_dm(&mut device.tdma);
        return project::<R, H, 4, 16>(device, &x, &w).to_dm(&mut device.tdma);
    }
    let x = input.to_dm(&mut device.tdma);
    let w = gate.to_dm(&mut device.tdma);
    project::<R, H, 8, 32>(device, &x, &w).to_dm(&mut device.tdma)
}
/// Each cluster selects the top eight experts for 256 consecutive rows.
/// Keep a 32-row transpose by using 16 row groups and 64 experts per block.
pub(super) fn wide<R: AxisName, H: AxisName>(
    device: &mut Device,
    input: &Input<R, H, 16, 64>,
    gate: &Bank<R, H, 16, 64>,
) -> DmTensor<f32, Chips, m![R / 256], m![R % 256], m![E]> {
    const {
        assert!(R::SIZE == 512);
    }
    project::<R, H, 16, 64>(device, input, gate).to_dm(&mut device.tdma)
}
