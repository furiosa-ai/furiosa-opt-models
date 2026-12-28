//! 1-cluster (`m![1]`, 4-PE) row gather by byte offsets.

use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::tensor::mapping::Rows as RowLayout;

/// 1-cluster (`m![1]`) row gather by byte offsets, mirroring [`crate::ops::index::gather::Gather`]
/// without `m![1 # 2]` dual-cluster padding.
#[derive(Default, Clone, Copy, DeviceSend)]
pub struct GatherPe4;

type SelectedPe4<Chips, W, R, D> =
    DmTensor<D, Chips, m![1], m![{ RowLayout<R>::Lanes } # 256], m![W]>;
type IndicesPe4<Chips, R> = HbmTensor<i32, Chips, m![{ RowLayout<R>::Lanes }]>;
type GroupsPe4<R> = RowLayout<R>::Groups;
type WritePe4<W, R> = RowLayout<R>::GroupMut<m![W]>;

impl<W: AxisName, R: M, D: MaterializableScalar, C: AxisName, Chips: M + 'static>
    Op<(
        &HbmTensor<D, Chips, m![{ R }, W]>,
        &HbmTensor<i32, Chips, m![C]>,
    )> for GatherPe4
{
    type Output = HbmTensor<D, Chips, m![C, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, offsets): (
            &HbmTensor<D, Chips, m![{ R }, W]>,
            &HbmTensor<i32, Chips, m![C]>,
        ),
    ) -> Self::Output {
        if const { <GroupsPe4<C> as M>::SIZE == 1 } {
            let selected: SelectedPe4<Chips, W, C, D> = input
                .gather::<R, m![W]>()
                .by_byte_offsets(offsets)
                .to_dm(&mut device.tdma);
            selected.to_hbm(&mut device.tdma)
        } else {
            let mut output = HbmTensor::new();
            for group in 0..<GroupsPe4<C> as M>::SIZE {
                let mut index: IndicesPe4<Chips, C> = HbmTensor::new();
                offsets
                    .view()
                    .tile::<GroupsPe4<C>, 1, m![{ RowLayout<C>::Selected }, { RowLayout<C>::Lanes }]>(
                        group,
                    )
                    .to_hbm_view(&mut device.tdma, index.view_mut());
                let selected: SelectedPe4<Chips, W, C, D> = input
                    .gather::<R, m![W]>()
                    .by_byte_offsets(&index)
                    .to_dm(&mut device.tdma);
                selected.view().to_hbm_view(
                    &mut device.tdma,
                    output
                        .view_mut()
                        .tile::<GroupsPe4<C>, 1, WritePe4<W, C>>(group),
                );
            }
            output
        }
    }
}

#[cfg(test)]
mod tests {
    use super::GroupsPe4;
    use crate::tensor::mapping::Rows as RowLayout;
    use furiosa_opt_std::prelude::*;

    axes![R8 = 8, R32 = 32, R128 = 128, R256 = 256];

    #[test]
    fn gather_pe4_group_and_lane_partitions() {
        assert_eq!(<GroupsPe4<R8> as M>::SIZE, 1);
        assert_eq!(
            <GroupsPe4<R32> as M>::SIZE * <RowLayout<R32>::Lanes as M>::SIZE,
            R32::SIZE
        );
        assert_eq!(
            <GroupsPe4<R128> as M>::SIZE * <RowLayout<R128>::Lanes as M>::SIZE,
            R128::SIZE
        );
        assert_eq!(
            <GroupsPe4<R256> as M>::SIZE * <RowLayout<R256>::Lanes as M>::SIZE,
            R256::SIZE
        );
    }
}
