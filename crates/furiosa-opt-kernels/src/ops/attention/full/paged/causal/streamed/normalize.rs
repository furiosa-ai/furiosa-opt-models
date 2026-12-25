//! Attended rows out of a block's running products.

use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;

/// Holds each row's softmax mass, which its ones channels summed.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Mass;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<&Product<Chips, KvHeads, Groups, Head>> for Mass
{
    type Output = Share<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        product: &Product<Chips, KvHeads, Groups, Head>,
    ) -> Self::Output {
        let ones = product
        .view()
        .tile::<m![{ C<Head> }], 8, m![{ Q<KvHeads> } % 4, Groups, { C<Head> } = 8 # ({ C<Head> })]>(
            Head::SIZE,
        );
        // SAFETY: every ones channel carries the row's mass.
        let mass = unsafe {
            ones.reshape::<Chips, Cluster<KvHeads>, Slices<KvHeads>, m![
                { Q<KvHeads> } % 4,
                Groups,
                [1 # 8] # ({ C<Head> })
            ]>()
        };
        device
            .sub
            .begin(mass)
            .fetch::<m![{ Q<KvHeads> } % 4, Groups], m![1 # 8]>()
            .collect::<m![{ Q<KvHeads> } % 4, Groups], m![1 # 8]>()
            .to_vrf()
    }
}

/// Attended rows: a block's products over its mass, times one factor, coded in FP8.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct NormalizeCoded;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName, Inv: M>
    Module<(
        &Product<Chips, KvHeads, Groups, Head>,
        &Share<Chips, KvHeads, Groups>,
        &VrfTensor<f32, Chips, Cluster<KvHeads>, Slices<KvHeads>, Inv>,
    )> for NormalizeCoded
{
    type Output = Coded<Chips, KvHeads, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (product, mass, inv): (
            &Product<Chips, KvHeads, Groups, Head>,
            &Share<Chips, KvHeads, Groups>,
            &VrfTensor<f32, Chips, Cluster<KvHeads>, Slices<KvHeads>, Inv>,
        ),
    ) -> Self::Output {
        // SAFETY: value channels precede the ones channels.
        let values = unsafe {
            product
                .view()
                .reshape::<Chips, Cluster<KvHeads>, Slices<KvHeads>, m![
                    { Q<KvHeads> } % 4,
                    Groups,
                    Head # ({ C<Head> })
                ]>()
        };
        device
            .main
            .begin(values)
            .fetch::<m![{ Q<KvHeads> } % 4, Groups, Head / 8], m![Head % 8]>()
            .collect::<m![{ Q<KvHeads> } % 4, Groups, Head / 8], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Q<KvHeads> } % 4, Groups, Head / 4], m![Head % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv)
            .vector_fp_div(mass)
            .vector_widen_concat::<m![{ Q<KvHeads> } % 4, Groups, Head / 8], m![Head % 8]>()
            .vector_final()
            .cast::<f8e4m3, m![Head % 8 # 32]>()
            .commit_trim::<m![Head % 8]>()
            .commit()
    }
}

/// Puts the rows of each half head side by side, as the next projection reads them.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct RegroupRows;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<&Coded<Chips, KvHeads, Groups, Head>> for RegroupRows
{
    type Output = Grouped<Chips, KvHeads, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        coded: &Coded<Chips, KvHeads, Groups, Head>,
    ) -> Self::Output {
        device
            .main
            .begin(coded.view())
            .fetch::<m![Groups, Head / 64, { Q<KvHeads> } % 4, Head % 64 / 32], m![Head % 32]>()
            .collect::<m![Groups, Head / 64, { Q<KvHeads> } % 4, Head % 64 / 32], m![Head % 32]>()
            .commit_trim::<m![Head % 32]>()
            .commit()
    }
}

/// Stores block `.2` of the attended rows by tiles of 256 rows, half heads first.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct StoreRows;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName, All: AxisName>
    Module<(
        &Grouped<Chips, KvHeads, Groups, Head>,
        &mut HeadSpill<Chips, All, KvHeads, Groups, Head>,
        usize,
    )> for StoreRows
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (rows, spill, block): (
            &Grouped<Chips, KvHeads, Groups, Head>,
            &mut HeadSpill<Chips, All, KvHeads, Groups, Head>,
            usize,
        ),
    ) -> Self::Output {
        // SAFETY: a block is consecutive tiles of 256 rows.
        let to = unsafe {
            spill.view_mut().reshape::<Chips, m![{ B<All, KvHeads> }, { Q<KvHeads> } / 256, KvHeads, Groups, Head / 64, { Q<KvHeads> } % 256, Head % 64]>()
        }
        .tile::<m![{ B<All, KvHeads> }], 1, m![{ B<All, KvHeads> } = 1 #{!} ({ B<All, KvHeads> }), { Q<KvHeads> } / 256, KvHeads, Groups, Head / 64, { Q<KvHeads> } % 256, Head % 64]>(block);
        rows.view().to_hbm_view(&mut device.tdma, to);
    }
}
