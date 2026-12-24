//! Projection of selected rows with early NVFP4 dequantization on each chip.
use super::{Chips, Eight, Tokens};
use crate::tensor::quant::exaone::{Experts, Local};
use furiosa_opt_std::prelude::*;

type Table<N> = HbmTensor<i32, Chips, m![N]>;

impl<H: AxisName> Experts<H> {
    /// Keep the eight down projections in slice memory. Each cluster owns
    /// half the features and splits each row across 32 slices of 96 features.
    pub(crate) fn weighted<R: AxisName, T, U, F: FnOnce(&mut Device) -> U>(
        &self,
        device: &mut Device,
        input: &Tokens<R, H>,
        indices: &super::Slots<i32, R>,
        weights: &super::Slots<f32, R>,
        project_shared: impl FnOnce(&mut Device) -> F,
        next: impl FnOnce(&mut Device) -> T,
    ) -> (
        DmTensor<bf16, Chips, m![H / 3072], m![R #8,H%3072/96], m![H % 96]>,
        U,
        T,
    ) {
        let [codes, blocks, factors] =
            byte_offsets::<R, super::octet::MaxGroups<R>>(device, indices);
        let (partials, (shared, probs), staged) = self.octet(
            device,
            input,
            &codes,
            &blocks,
            &factors,
            |device| {
                let finish = project_shared(device);
                let copies: DmTensor<f32, Chips, m![2], m![R #8,32], m![Eight,1#2]> =
                    weights.to_dm(&mut device.tdma);
                // SAFETY: each of the 64 feature chunks receives its row's probabilities.
                let weights: DmTensor<f32, Chips, m![H / 3072], m![R #8,H%3072/96], m![Eight,1#2]> =
                    unsafe { copies.reshape() };

                // Load probabilities while the next query is in flight.
                move |device: &mut Device| {
                    (
                        finish(device),
                        super::prefill::register(device, weights.view()),
                    )
                }
            },
            next,
        );
        (
            super::prefill::reduced::<H, _, _, m![H % 96]>(device, &partials, probs),
            shared,
            staged,
        )
    }
}

/// Every projection has the same number of weights per expert. The three
/// offsets address packed nibbles, E4M3 block scales, and padded FP32 factors.
fn byte_offsets<R: AxisName, N: AxisName>(
    device: &mut Device,
    ids: &super::Slots<i32, R>,
) -> [Table<N>; 3] {
    fn table<R: AxisName, N: AxisName, const STRIDE: i32>(
        device: &mut Device,
        idx: &super::Slots<i32, R>,
    ) -> Table<N> {
        let out: DmTensor<i32, Chips, m![1 #2], m![R #256], m![Eight]> = device
            .main
            .begin(idx.view())
            .fetch::<m![Eight], m![1 # 2]>()
            .collect::<m![Eight], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::MulInt, STRIDE)
            .vector_final()
            .transpose::<m![Eight / 2], m![Eight%2 #8]>()
            .commit_trim::<m![Eight % 2]>()
            .commit();
        let table = out.to_hbm::<m![R, Eight]>(&mut device.tdma);
        // SAFETY: the N slots are the eight contiguous offsets of each row, in token order.
        unsafe { table.reshape() }
    }
    const {
        assert!(R::SIZE * 8 == N::SIZE);
    }
    const WEIGHTS: i32 = (Local::SIZE * 6144) as i32;
    [
        table::<R, N, { WEIGHTS / 2 }>(device, ids),
        table::<R, N, { WEIGHTS / 16 }>(device, ids),
        table::<R, N, { (8 * size_of::<f32>()) as i32 }>(device, ids),
    ]
}
