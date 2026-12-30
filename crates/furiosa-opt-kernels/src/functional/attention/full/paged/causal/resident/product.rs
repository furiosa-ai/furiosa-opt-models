//! Running unnormalized products of a query block.

use crate::primitives::{Transport, contramap};
use furiosa_opt_std::prelude::*;

use super::*;

/// Reads the running products of block `.1`.
pub fn held_product<
    Chips: M + 'static,
    All: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
>(
    device: &mut Device,
    sums: &Products<Chips, All, KvHeads, Groups, Head>,
    block: usize,
) -> Output<Chips, KvHeads, Groups, Head> {
    let cells = sums.view().tile::<QB<All>, 1, m![
        { QB<All> } = 1 # ({ QB<All> }),
        KvHeads % 2,
        { Row },
        { Ch<Head> }
    ]>(block);
    contramap::<Output<Chips, KvHeads, Groups, Head>, { Transport::Direct(Tu::Main) }, (), _>(
        device, cells,
    )
}
