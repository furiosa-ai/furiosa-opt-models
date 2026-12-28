//! Running unnormalized products of a query block.

use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Main};
use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;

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
