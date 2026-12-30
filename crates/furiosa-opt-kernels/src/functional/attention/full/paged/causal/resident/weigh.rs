//! The values a block's weights sum.

use furiosa_opt_std::prelude::*;

use super::*;
use crate::primitives::contract::Nest;
use crate::primitives::hardware::ve::Packets;
use crate::primitives::{Contract, Monoid, Transport, contract};

/// Sums a span's values and ones by the weights of head `.0.1`.
pub fn weigh<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    device: &mut Device,
    (weights, head): (&Weights<Chips, KvHeads, Groups>, usize),
    value: ValueRegister<Chips, KvHeads, Head>,
    product: &mut Output<Chips, KvHeads, Groups, Head>,
) {
    type Fetch<Groups, Head> =
        m![{ Row }, { Ch<Head> } / 16, { RowGroup }, Groups / 2, Keys % { SLICE_KEYS } / 16];
    type Steps<Groups, Head> = m![{ Fetch<Groups, Head> }, { Ch<Head> } % 16 / 8];
    type Sums<Groups, Head> =
        m![{ Row }, { Ch<Head> } / 16, { RowGroup }, Groups / 2, { Ch<Head> } % 16 / 8];
    let weights = weights.view().tile::<m![KvHeads % 2], 1, m![
        KvHeads % 2 = 1 # 2,
        Groups,
        Queries % { TILE_ROWS },
        Keys % { SLICE_KEYS }
    ]>(head);
    let product = product.view_mut().tile::<m![KvHeads % 2], 1, m![
        KvHeads % 2 = 1 #{!} 2,
        { Row },
        { Ch<Head> }
    ]>(head);
    contract(
        device,
        Contract::<
            Output<Chips, KvHeads, Groups, Head>,
            { Transport::Direct(Tu::Main) },
            Nest<
                Packets<
                    m![{ Fetch<Groups, Head> }, Groups % 2],
                    m![Keys % 16],
                    m![Keys % 16],
                    Fetch<Groups, Head>,
                    m![Groups % 2, Keys % 16],
                >,
                Packets<Steps<Groups, Head>, m![Groups % 2, Keys % 16]>,
                Packets<Sums<Groups, Head>, m![Groups % 2]>,
                Packets<m![{ Sums<Groups, Head> }, Groups % 2], m![{ Ch<Head> } % 8]>,
            >,
        >::then(LaneMode::Interleaved, |x| {
            x.reduce_slices::<{ Monoid::Sum }, _, m![{ Row }, { Ch<Head> } / 8]>()
        }),
        (weights, &value, product),
    );
}
