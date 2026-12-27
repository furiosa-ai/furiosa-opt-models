//! Sum each frame's sixteen adjacent gathered codebook rows in FP32, rounding once to BF16.

use crate::Module;
use crate::tensor::axis::{self, Sixteen};
use crate::tensor::cache::Block;
use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

type Picks = axis::Rows<{ Block::SIZE * Sixteen::SIZE }>;
type FeatureTile = axis::Rows<32>;
type FeatureTiles<Width> = m![Width / FeatureTile];

/// Sum one frame's sixteen adjacent gathered codebook rows in FP32, rounding once to BF16.
#[derive(Default, DeviceSend)]
pub struct SumCodebooks;

impl<Width: AxisName> Module<&HbmTensor<bf16, Chip, m![Picks, Width]>, (), &mut ()>
    for SumCodebooks
{
    type Output = HbmTensor<bf16, Chip, m![Block, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        _: &mut (),
        rows: &HbmTensor<bf16, Chip, m![Picks, Width]>,
    ) -> Self::Output {
        let mut output = HbmTensor::<bf16, Chip, m![Block, Width]>::new();
        let source =
            // SAFETY: gather offsets use `frame * Sixteen + codebook`, matching this row-major
            // view; the product and element order are unchanged by the reshape.
            unsafe { rows.view().reshape::<Chip, m![Block, Sixteen, Width]>() };
        for tile in 0..<FeatureTiles<Width> as M>::SIZE {
            let rows = source.tile::<FeatureTiles<Width>, 1, m![
                Block,
                Sixteen,
                Width / FeatureTile = 1 # (Width / FeatureTile),
                Width % FeatureTile
            ]>(tile);
            let rows = rows
                .to_dm::<m![1 # 2], m![1 # 256], m![Block, Sixteen, Width % FeatureTile]>(
                    &mut device.tdma,
                );
            let reduced = device
                .main
                .begin(rows.view())
                .fetch::<
                    m![Block, Sixteen, (Width % FeatureTile) / 8],
                    m![(Width % FeatureTile) % 8],
                >()
                .fetch_cast::<f32>()
                .collect::<
                    m![Block, Sixteen, (Width % FeatureTile) / 8],
                    m![(Width % FeatureTile) % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Block, Sixteen, (Width % FeatureTile) / 4],
                    m![(Width % FeatureTile) % 4],
                >()
                .vector_intra_slice_reduce::<
                    Sixteen,
                    m![Block, (Width % FeatureTile) / 4],
                    m![(Width % FeatureTile) % 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<
                    m![Block, (Width % FeatureTile) / 8],
                    m![(Width % FeatureTile) % 8],
                >()
                .vector_final()
                .cast::<bf16, m![(Width % FeatureTile) % 8 # 16]>()
                .commit_trim::<m![(Width % FeatureTile) % 8]>()
                .commit::<m![Block, Width % FeatureTile]>();
            reduced.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<FeatureTiles<Width>, 1, m![
                    Block,
                    Width / FeatureTile = 1 #{!} (Width / FeatureTile),
                    Width % FeatureTile
                ]>(tile),
            );
        }
        output
    }
}
