//! FP32 tile blends used by MiniMax H3's spatial video stitcher.

use crate::Module;
use crate::ops::{
    SLICES,
    pointwise::{Part, Window},
};
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

// The two interleaved terms in one weighted contribution.
axes![Term = 2];

/// A single flattened axis retains the original tensor's contiguous mapping.
#[derive(Clone, Copy, Debug)]
struct Flat<S>(PhantomData<S>);

impl<S: M + 'static> AxisName for Flat<S> {
    const NAME: Ident = Ident::new("Flat");
    const SIZE: usize = S::SIZE;
}

#[derive(Clone, Copy, Debug, DeviceSend, Transfer)]
pub struct WeightedAdd<S>(PhantomData<S>);

impl<S> Default for WeightedAdd<S> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

type Width<S> = Symbol<Flat<S>>;
type Extent<S> = Symbol<Window<Width<S>>>;
type Segment<S> = Symbol<Part<Width<S>>>;
type Batch<S> = m![
    { Width<S> } / ({ Extent<S> }) = 1 # ({ Width<S> } / ({ Extent<S> })),
    { Width<S> } % ({ Extent<S> })
];
type BatchMut<S> = m![
    { Width<S> } / ({ Extent<S> }) = 1 #{!} ({ Width<S> } / ({ Extent<S> })),
    { Width<S> } % ({ Extent<S> })
];
type Slices<S> = m![{ Width<S> } % ({ Extent<S> }) / ({ Segment<S> }) # { SLICES }];
type Elements<S> = m![{ Width<S> } % ({ Segment<S> })];
type Rows<S, Chips> = DmTensor<f32, Chips, m![1 # 2], Slices<S>, Elements<S>>;
type Registers<S, Chips> = VrfTensor<f32, Chips, m![1 # 2], Slices<S>, Elements<S>>;

/// FP32 products and sum, each rounded separately, for one pair of weights and inputs.
impl<S: M + 'static, Chips: M + 'static>
    Module<(
        &HbmTensor<f32, Chips, S>,
        &HbmTensor<f32, Chips, S>,
        &HbmTensor<f32, Chips, S>,
        &HbmTensor<f32, Chips, S>,
    )> for WeightedAdd<S>
{
    type Output = HbmTensor<f32, Chips, S>;

    fn forward(
        &self,
        device: &mut Device,
        (previous, previous_weight, current, current_weight): (
            &HbmTensor<f32, Chips, S>,
            &HbmTensor<f32, Chips, S>,
            &HbmTensor<f32, Chips, S>,
            &HbmTensor<f32, Chips, S>,
        ),
    ) -> Self::Output {
        const {
            assert!(S::SIZE.is_multiple_of(8));
        }
        let mut result = HbmTensor::<f32, Chips, Width<S>>::new();
        for index in 0..S::SIZE / Extent::<S>::SIZE {
            let previous = rows(previous, device, index);
            let previous_weight = rows(previous_weight, device, index);
            let current = rows(current, device, index);
            let current_weight = rows(current_weight, device, index);

            let current = product(&mut device.sub, current, current_weight);
            let output: Rows<S, Chips> = device
                .main
                .begin_interleaved::<Term, _, _, _, _, _>(previous.view(), previous_weight.view())
                .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8, Term], m![{ Width<S> } % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8, Term], m![{ Width<S> } % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<
                    Term,
                    m![{ Width<S> } % ({ Segment<S> }) / 8],
                >()
                .vector_narrow_split::<
                    m![{ Width<S> } % ({ Segment<S> }) / 4],
                    m![{ Width<S> } % 4],
                >()
                .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
                .vector_fp_binary(FpBinaryOp::AddF, &current)
                .vector_widen_concat::<
                    m![{ Width<S> } % ({ Segment<S> }) / 8],
                    m![{ Width<S> } % 8],
                >()
                .vector_final()
                .commit_trim::<m![{ Width<S> } % 8]>()
                .commit();
            output.view().to_hbm_view(
                &mut device.tdma,
                result
                    .view_mut()
                    .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, BatchMut<S>>(index),
            );
        }
        // SAFETY: flattening preserves the original contiguous element order.
        unsafe { result.reshape() }
    }
}

fn rows<S: M + 'static, Chips: M>(
    input: &HbmTensor<f32, Chips, S>,
    device: &mut Device,
    index: usize,
) -> Rows<S, Chips> {
    // SAFETY: flattening preserves contiguous row-major order.
    unsafe { input.view().reshape::<Chips, Width<S>>() }
        .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>>(index)
        .to_dm(&mut device.tdma)
}

fn product<S: M + 'static, Chips: M>(
    source: &mut TuContext<{ Tu::Sub }>,
    input: Rows<S, Chips>,
    weight: Rows<S, Chips>,
) -> Registers<S, Chips> {
    let product = source
        .begin_interleaved::<Term, _, _, _, _, _>(input.view(), weight.view())
        .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8, Term], m![{ Width<S> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8, Term], m![{ Width<S> } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ Width<S> } % ({ Segment<S> }) / 8]>()
        .vector_narrow_split::<m![{ Width<S> } % ({ Segment<S> }) / 4], m![{ Width<S> } % 4]>()
        .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_widen_concat::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
        .vector_final()
        .to_vrf();
    product
}
