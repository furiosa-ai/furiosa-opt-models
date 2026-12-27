//! Running unnormalized products of a query block.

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
        device
            .main
            .begin(product.view())
            .fetch::<m![KvHeads % 2, { Row }, { Ch<Head> } / 8], m![{ Ch<Head> } % 8]>()
            .collect::<m![KvHeads % 2, { Row }, { Ch<Head> } / 8], m![{ Ch<Head> } % 8]>()
            .commit_trim::<m![{ Ch<Head> } % 8]>()
            .commit_view(cells);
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
        device
            .main
            .begin(cells)
            .fetch::<m![KvHeads % 2, { Row }, { Ch<Head> } / 8], m![{ Ch<Head> } % 8]>()
            .collect::<m![KvHeads % 2, { Row }, { Ch<Head> } / 8], m![{ Ch<Head> } % 8]>()
            .commit_trim::<m![{ Ch<Head> } % 8]>()
            .commit()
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
        device
            .main
            .begin_interleaved::<Summand, _, _, _, _, _>(earlier.view(), product.view())
            .fetch::<m![KvHeads % 2, { Row }, Summand, { Ch<Head> } / 8], m![{ Ch<Head> } % 8]>()
            .collect::<m![KvHeads % 2, { Row }, Summand, { Ch<Head> } / 8], m![{ Ch<Head> } % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Summand, m![KvHeads % 2, { Row }, { Ch<Head> } / 8]>()
            .vector_clip_zip(ClipBinaryOpF32::Add)
            .vector_final()
            .commit_trim::<m![{ Ch<Head> } % 8]>()
            .commit()
    }
}
