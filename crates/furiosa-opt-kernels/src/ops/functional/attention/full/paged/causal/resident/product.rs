//! Running unnormalized products of a query block.

use crate::ops::primitives::method::{Direct, Main};
use crate::ops::primitives::{Contramap, Interleave, ZipWith};
use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;

/// Keeps a block's unnormalized products as its running ones.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct KeepProduct;

impl<Chips: M + 'static, All: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        &Output<Chips, KvHeads, Groups, Head>,
        &mut Products<Chips, All, KvHeads, Groups, Head>,
        usize,
    )> for KeepProduct
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (product, sums, block): (
            &Output<Chips, KvHeads, Groups, Head>,
            &mut Products<Chips, All, KvHeads, Groups, Head>,
            usize,
        ),
    ) -> Self::Output {
        let cells = sums.view_mut().tile::<QB<All>, 1, m![
            { QB<All> } = 1 #{!} ({ QB<All> }),
            KvHeads % 2,
            { Row },
            { Ch<Head> }
        ]>(block);
        Contramap::<DmTensor<_, _, _, _, m![KvHeads % 2, { Row }, { Ch<Head> }]>, Direct<Main>>::new()
        .forward(device, (product.view(), cells));
    }
}
/// Reads the running products of block `.1`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct HeldProduct;

impl<Chips: M + 'static, All: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(&Products<Chips, All, KvHeads, Groups, Head>, usize)> for HeldProduct
{
    type Output = Output<Chips, KvHeads, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (sums, block): (&Products<Chips, All, KvHeads, Groups, Head>, usize),
    ) -> Self::Output {
        let cells = sums.view().tile::<QB<All>, 1, m![
            { QB<All> } = 1 # ({ QB<All> }),
            KvHeads % 2,
            { Row },
            { Ch<Head> }
        ]>(block);
        Contramap::<Self::Output, Direct<Main>>::new().forward(device, cells)
    }
}
/// Sum of two products.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct AddProducts;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        &Output<Chips, KvHeads, Groups, Head>,
        &Output<Chips, KvHeads, Groups, Head>,
    )> for AddProducts
{
    type Output = Output<Chips, KvHeads, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (earlier, product): (
            &Output<Chips, KvHeads, Groups, Head>,
            &Output<Chips, KvHeads, Groups, Head>,
        ),
    ) -> Self::Output {
        ZipWith::<Self::Output, Interleave<m![KvHeads % 2, { Row }], m![{ Ch<Head> } / 8]>>::eights(
            Main,
            |pair, ()| pair.zip_add(),
        )
        .forward(device, (earlier.view(), product.view(), ()))
    }
}
