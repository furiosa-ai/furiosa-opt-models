//! Attended rows out of a block's running products.

use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;

/// Holds each row's softmax mass, which its ones channels summed.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Mass;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<&Output<Chips, KvHeads, Groups, Head>> for Mass
{
    type Output = Operand<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        product: &Output<Chips, KvHeads, Groups, Head>,
    ) -> Self::Output {
        let ones = product.view().tile::<m![{ Ch<Head> }], 8, m![
            KvHeads % 2,
            { Row },
            { Ch<Head> } = 8 # ({ Ch<Head> })
        ]>(Head::SIZE);
        // SAFETY: every ones channel carries the row's softmax mass.
        let mass = unsafe {
            ones.reshape::<Chips, Cluster<KvHeads>, QuerySlices<Groups>, m![
                KvHeads % 2,
                { Row },
                [1 # 8] # ({ Ch<Head> })
            ]>()
        };
        device
            .sub
            .begin(mass)
            .fetch::<m![KvHeads % 2, { Row }], m![1 # 8]>()
            .collect::<m![KvHeads % 2, { Row }], m![1 # 8]>()
            .to_vrf()
    }
}

/// Attended rows: a block's products over its mass, times one factor, coded in FP8.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct NormalizeCoded;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName, Inv: M>
    Module<(
        &Output<Chips, KvHeads, Groups, Head>,
        &Operand<Chips, KvHeads, Groups>,
        &VrfTensor<f32, Chips, Cluster<KvHeads>, QuerySlices<Groups>, Inv>,
    )> for NormalizeCoded
{
    type Output = Coded<Chips, KvHeads, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (product, mass, inv): (
            &Output<Chips, KvHeads, Groups, Head>,
            &Operand<Chips, KvHeads, Groups>,
            &VrfTensor<f32, Chips, Cluster<KvHeads>, QuerySlices<Groups>, Inv>,
        ),
    ) -> Self::Output {
        // SAFETY: value channels precede the 16 ones channels.
        let values = unsafe {
            product
                .view()
                .reshape::<Chips, Cluster<KvHeads>, QuerySlices<Groups>, m![
                    KvHeads % 2,
                    { Row },
                    Head # ({ Ch<Head> })
                ]>()
        };
        device
            .main
            .begin(values)
            .fetch::<m![KvHeads % 2, { Row }, Head / 8], m![Head % 8]>()
            .collect::<m![KvHeads % 2, { Row }, Head / 8], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![KvHeads % 2, { Row }, Head / 4], m![Head % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv)
            .vector_fp_div(mass)
            .vector_widen_concat::<m![KvHeads % 2, { Row }, Head / 8], m![Head % 8]>()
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
            .fetch::<m![KvHeads % 2, Head / 64, { Row }, Head % 64 / 32], m![Head % 32]>()
            .collect::<m![KvHeads % 2, Head / 64, { Row }, Head % 64 / 32], m![Head % 32]>()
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
            spill.view_mut().reshape::<Chips, m![{ QB<All> }, Queries / 256, KvHeads, Groups, Head / 64, Queries % 256, Head % 64]>()
        }
        .tile::<m![{ QB<All> }], 1, m![{ QB<All> } = 1 #{!} ({ QB<All> }), Queries / 256, KvHeads, Groups, Head / 64, Queries % 256, Head % 64]>(block);
        rows.view().to_hbm_view(&mut device.tdma, to);
    }
}
