//! The values a block's weights sum.

use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;

/// Sums a span's values and ones by the weights of head `.0.1`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Weigh;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        (&Weights<Chips, KvHeads, Groups>, usize),
        ValueRegister<Chips, KvHeads, Head>,
        &mut Output<Chips, KvHeads, Groups, Head>,
    )> for Weigh
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        ((weights, head), value, product): (
            (&Weights<Chips, KvHeads, Groups>, usize),
            ValueRegister<Chips, KvHeads, Head>,
            &mut Output<Chips, KvHeads, Groups, Head>,
        ),
    ) -> Self::Output {
        type Fetch<Groups, Head> =
            m![{ Row }, { Ch<Head> } / 16, { RowGroup }, Groups / 2, Keys % { SLICE_KEYS } / 16];
        type Steps<Groups, Head> = m![{ Fetch<Groups, Head> }, { Ch<Head> } % 16 / 8];
        type Sums<Groups, Head> =
            m![{ Row }, { Ch<Head> } / 16, { RowGroup }, Groups / 2, { Ch<Head> } % 16 / 8];
        device
            .main
            .begin(weights.view().tile::<m![KvHeads % 2], 1, m![
                KvHeads % 2 = 1 # 2,
                Groups,
                Queries % { TILE_ROWS },
                Keys % { SLICE_KEYS }
            ]>(head))
            .fetch::<Fetch<Groups, Head>, m![Groups % 2, Keys % 16]>()
            .collect::<m![{ Fetch<Groups, Head> }, Groups % 2], m![Keys % 16]>()
            .contract_outer::<Steps<Groups, Head>, m![Groups % 2, Keys % 16], _, _, _>(&value)
            .contract_packet::<m![Groups % 2]>()
            .contract_time::<Sums<Groups, Head>>()
            .contract_lane::<m![{ Sums<Groups, Head> }, Groups % 2], m![{ Ch<Head> } % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_inter_slice_reduce::<QuerySlices<Groups>, m![{ Row }, { Ch<Head> } / 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .commit_trim::<m![{ Ch<Head> } % 8]>()
            .commit_view(product.view_mut().tile::<m![KvHeads % 2], 1, m![
                KvHeads % 2 = 1 #{!} 2,
                { Row },
                { Ch<Head> }
            ]>(head));
    }
}
