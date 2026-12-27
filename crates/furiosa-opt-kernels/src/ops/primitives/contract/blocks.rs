//! One group of eight rows by E2M1 codes under a scale a block of 16 inputs, the codes multiplied
//! as they stream.
//!
//! - A block's FP32 partial takes its scale, then the tensor's, and the row's blocks sum, so no
//!   coefficient rounds; the output rounds once.
//! - The vector engine meets one partial a row and block where a restoration meets the block's 16
//!   codes, so up to eight rows cost less than restoring the weight alone.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{LANES, VRF_SCALE_LIMIT};
use crate::Module;
use crate::tensor::mapping::Flat;

/// Inputs under one block scale.
const BLOCK: usize = 16;

/// Outputs whose block scales fit the register together.
#[derive(Clone, Debug)]
struct Pass<Out, Chunk>(PhantomData<fn() -> (Out, Chunk)>);

impl<Out: M + 'static, Chunk: M + 'static> AxisName for Pass<Out, Chunk> {
    const NAME: Ident = Ident::new("Pass");
    const SIZE: usize = {
        let mut passes = 1;
        while !Out::SIZE.is_multiple_of(passes * LANES)
            || Out::SIZE / passes * (Chunk::SIZE / BLOCK) * size_of::<f32>() > VRF_SCALE_LIMIT
        {
            passes += 1;
            assert!(passes <= Out::SIZE, "a pass takes whole packets of outputs");
        }
        Out::SIZE / passes
    };
}

/// `Chunk` of the inputs `In`, those a slice multiplies.
type Inputs<In, Chunk> = m![In % ({ Chunk })];
type Passes<Out, Chunk> = m![{ Out } / ({ Symbol<Pass<Out, Chunk>> })];
type Outs<Out, Chunk> = m![{ Out } % ({ Symbol<Pass<Out, Chunk>> })];

/// A pass's block scales.
type Scales<Out, In, Chunk> = m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16];

/// `rows * (codes * block scales * tensor scale)`, `Dst` one group of eight rows by its outputs.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ContractBlocks<Dst>(PhantomData<fn() -> Dst>);

impl<Dst> ContractBlocks<Dst> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// A slice's codes, their block scales and the tensor scale.
type Weight<'w, X, C, S, Out, In, Chunk> = (
    DmTensorView<'w, f4e2m1, X, C, S, m![{ Out }, { Inputs<In, Chunk> }]>,
    DmTensorView<'w, f8e4m3, X, C, S, m![{ Out }, { Inputs<In, Chunk> } / 16]>,
    &'w DmTensor<f32, X, C, S, m![1 # 8]>,
);

impl<'a, X, C, S, DstS, Lane, Group, Out, In, Chunk>
    Module<(
        &'a TrfTensor<bf16, X, C, S, Lane, m![{ Group }, { Inputs<In, Chunk> }]>,
        Weight<'a, X, C, S, Out, In, Chunk>,
    )> for ContractBlocks<DmTensor<bf16, X, C, DstS, m![{ Lane }, { Out }]>>
where
    X: M,
    C: M,
    S: M,
    DstS: M,
    Lane: M,
    Group: M,
    Out: M + 'static,
    In: AxisName,
    Chunk: M + Count + 'static,
{
    type Output = DmTensor<bf16, X, C, DstS, m![{ Lane }, { Out }]>;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (rows, (codes, scales, factor)): (
            &'a TrfTensor<bf16, X, C, S, Lane, m![{ Group }, { Inputs<In, Chunk> }]>,
            Weight<'a, X, C, S, Out, In, Chunk>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Lane::SIZE == LANES && Group::SIZE == 1 && Chunk::SIZE.is_multiple_of(2 * BLOCK),
                "ContractBlocks takes one group of eight rows and whole packets of codes"
            );
        }
        let mut output: Self::Output = DmTensor::new();
        // SAFETY: a slice's outputs split into its passes in order.
        let codes = unsafe {
            codes.reshape::<X, C, S, m![{ Passes<Out, Chunk> }, { Outs<Out, Chunk> }, { Inputs<In, Chunk> }]>()
        };
        // SAFETY: as the codes.
        let scales = unsafe {
            scales.reshape::<X, C, S, m![{ Passes<Out, Chunk> }, { Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16]>()
        };
        #[unroll]
        for pass in 0..<Passes<Out, Chunk> as M>::SIZE {
            let scales = scales.clone().tile::<Passes<Out, Chunk>, 1, m![
                { Passes<Out, Chunk> } = 1 # ({ Passes<Out, Chunk> }),
                { Scales<Out, In, Chunk> }
            ]>(pass);
            // SAFETY: a pass's scales in turn, whole flits of them.
            let scales = unsafe {
                scales.reshape::<X, C, S, m![
                    1 # ({ Passes<Out, Chunk> }),
                    { Symbol<Flat<Scales<Out, In, Chunk>>> }
                ]>()
            };
            let scales: VrfTensor<f32, X, C, S, Symbol<Flat<Scales<Out, In, Chunk>>>> = device
                .sub
                .begin(scales)
                .fetch::<
                    m![{ Symbol<Flat<Scales<Out, In, Chunk>>> } / 8],
                    m![{ Symbol<Flat<Scales<Out, In, Chunk>>> } % 8],
                >()
                .fetch_cast::<f32>()
                .collect::<
                    m![{ Symbol<Flat<Scales<Out, In, Chunk>>> } / 8],
                    m![{ Symbol<Flat<Scales<Out, In, Chunk>>> } % 8],
                >()
                .to_vrf();
            // SAFETY: inverse of the flattening above.
            let scales: VrfTensor<f32, X, C, S, Scales<Out, In, Chunk>> =
                unsafe { scales.reshape() };
            device
                .main
                .begin(codes.clone().tile::<Passes<Out, Chunk>, 1, m![
                    { Passes<Out, Chunk> } = 1 # ({ Passes<Out, Chunk> }),
                    { Outs<Out, Chunk> },
                    { Inputs<In, Chunk> }
                ]>(pass))
                .fetch::<m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 32], m![{ Inputs<In, Chunk> } % 32]>()
                .fetch_table_lookup::<bf16>()
                .collect::<m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16], m![{ Inputs<In, Chunk> } % 16]>()
                .contract_outer::<m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16, { Group }], m![{ Inputs<In, Chunk> } % 16], _, _, _>(
                    rows,
                )
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16, { Group }]>()
                .contract_lane::<m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16, { Group }], Lane>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16, { Group }, { Lane } / 4], m![{ Lane } % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scales)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), factor)
                .vector_intra_slice_reduce::<In, m![{ Outs<Out, Chunk> }, { Group }, { Lane } / 4], m![{ Lane } % 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_concat::<m![{ Outs<Out, Chunk> }, { Group }], Lane>()
                .vector_inter_slice_reduce::<DstS, Outs<Out, Chunk>>(InterSliceReduceOpF32::Add)
                .vector_final()
                .cast::<bf16, m![{ Lane } # 16]>()
                .transpose::<m![{ Outs<Out, Chunk> } / 4, { Lane }], m![{ Outs<Out, Chunk> } % 4 # 16]>()
                .commit_trim::<m![{ Outs<Out, Chunk> } % 4]>()
                .commit_view(output.view_mut().tile::<Passes<Out, Chunk>, 1, m![
                    { Lane },
                    { Passes<Out, Chunk> } = 1 #{!} ({ Passes<Out, Chunk> }),
                    { Outs<Out, Chunk> }
                ]>(pass));
        }
        output
    }
}
