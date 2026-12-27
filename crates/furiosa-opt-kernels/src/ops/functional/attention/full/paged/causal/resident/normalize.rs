//! Attended rows out of a block's running products.

use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::ops::primitives::{Contramap, ZipWith};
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
        Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(device, mass)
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
        ZipWith::<Self::Output>::on(Main, |x, (inv, mass)| x.mul(inv).div(mass))
            .forward(device, (values, (inv, mass)))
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
        Contramap::<_, Direct<Main>>::new().forward(device, coded.view())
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
