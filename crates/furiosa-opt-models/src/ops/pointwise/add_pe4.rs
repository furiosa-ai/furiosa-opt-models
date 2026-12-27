//! 1-cluster (`m![1]`, 256-slice) FP32-accumulated BF16 elementwise addition for 4-PE half-chip
//! launches.

use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::tensor::parallel::Chip;

/// 1-cluster (`m![1]`, 256-slice) FP32-accumulated BF16 elementwise add `[R, W] + [R, W]`.
/// Requires `R <= 128` (`R * 8 <= 1024` FP32 = `4 KB` VRF per slice) and `W == 2048`.
#[derive(Default, Clone, Copy, DeviceSend)]
pub struct AddPe4;

impl<R: AxisName, W: AxisName>
    Op<(
        &HbmTensor<bf16, Chip, m![R, W]>,
        &HbmTensor<bf16, Chip, m![R, W]>,
    )> for AddPe4
{
    type Output = HbmTensor<bf16, Chip, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &HbmTensor<bf16, Chip, m![R, W]>,
            &HbmTensor<bf16, Chip, m![R, W]>,
        ),
    ) -> Self::Output {
        const { assert!(R::SIZE <= 128 && W::SIZE == 2048) };
        let lhs_dm = lhs.to_dm(&mut device.tdma);
        let rhs_dm = rhs.to_dm(&mut device.tdma);
        add_bf16_pe4::<R, W>(device, &lhs_dm, &rhs_dm).to_hbm(&mut device.tdma)
    }
}

/// Device-memory FP32-accumulated BF16 add across 256 slices (`m![W / 8]`), rounded once to BF16.
pub(crate) fn add_bf16_pe4<R: AxisName, W: AxisName>(
    device: &mut Device,
    lhs_dm: &DmTensor<bf16, Chip, m![1], m![W / 8], m![R, W % 8]>,
    rhs_dm: &DmTensor<bf16, Chip, m![1], m![W / 8], m![R, W % 8]>,
) -> DmTensor<bf16, Chip, m![1], m![W / 8], m![R, W % 8]> {
    let rhs_vrf: VrfTensor<f32, Chip, m![1], m![W / 8], m![R, W % 8]> = device
        .sub
        .begin(rhs_dm.view())
        .fetch::<m![R], m![W % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![R], m![W % 8]>()
        .to_vrf();
    device
        .main
        .begin(lhs_dm.view())
        .fetch::<m![R], m![W % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![R], m![W % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R, W % 8 / 4], m![W % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &rhs_vrf)
        .vector_widen_concat::<m![R], m![W % 8]>()
        .vector_final()
        .cast::<bf16, m![W % 8 # 16]>()
        .commit_trim::<m![W % 8]>()
        .commit()
}

#[cfg(test)]
#[allow(clippy::arbitrary_source_item_ordering)]
mod tests {
    use furiosa_opt_std::prelude::*;

    axes![R32 = 32, R128 = 128, W2048 = 2048];

    #[test]
    fn add_pe4_vrf_and_slice_budget() {
        assert_eq!(W2048::SIZE / 8, 256);
        const {
            assert!(R32::SIZE * 8 <= 1024);
        }
        const {
            assert!(R128::SIZE * 8 <= 1024);
        }
    }
}
