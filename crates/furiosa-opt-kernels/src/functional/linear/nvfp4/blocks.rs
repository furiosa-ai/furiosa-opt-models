//! One group of eight rows by E2M1 codes under a scale a block of 16 inputs, the codes multiplied
//! as they stream.
//!
//! - A block's FP32 partial takes its scale, then the tensor's, and the row's blocks sum, so no
//!   coefficient rounds; the output rounds once.
//! - The vector engine meets one partial a row and block where a restoration meets the block's 16
//!   codes, so up to eight rows cost less than restoring the weight alone.

use crate::primitives::hardware::layout::Flat;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::primitives::contract::Nest;
use crate::primitives::hardware::engine::VRF;

use crate::primitives::hardware::ve::{Looked, Packets, Turned};
use crate::primitives::{Contract, Monoid, Transport, contract, contramap};

/// Rows that the lanes of a register hold.
const LANES: usize = 8;

/// Bytes of block scales a pass holds, beside a register file's cache.
const SCALES: usize = VRF - 1024;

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
            || Out::SIZE / passes * (Chunk::SIZE / BLOCK) * size_of::<f32>() > SCALES
        {
            passes += 1;
            assert!(passes <= Out::SIZE, "a pass takes whole packets of outputs");
        }
        Out::SIZE / passes
    };
}

/// `Chunk` of the inputs `In`, those a slice multiplies.
pub(crate) type Inputs<In, Chunk> = m![In % ({ Chunk })];
type Passes<Out, Chunk> = m![{ Out } / ({ Symbol<Pass<Out, Chunk>> })];
type Outs<Out, Chunk> = m![{ Out } % ({ Symbol<Pass<Out, Chunk>> })];

/// A pass's block scales.
type Scales<Out, In, Chunk> = m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16];

/// A slice's codes, their block scales and the tensor scale.
type Weight<'w, X, C, S, Out, In, Chunk> = (
    DmTensorView<'w, f4e2m1, X, C, S, m![{ Out }, { Inputs<In, Chunk> }]>,
    DmTensorView<'w, f8e4m3, X, C, S, m![{ Out }, { Inputs<In, Chunk> } / 16]>,
    &'w DmTensor<f32, X, C, S, m![1 # 8]>,
);

/// `rows * (codes * block scales * tensor scale)`, one group of eight rows by its outputs.
#[inline]
pub(crate) fn contract_blocks<X, C, S, DstS, Lane, Group, Out, In, Chunk>(
    device: &mut Device,
    rows: &TrfTensor<bf16, X, C, S, Lane, m![{ Group }, { Inputs<In, Chunk> }]>,
    (codes, scales, factor): Weight<'_, X, C, S, Out, In, Chunk>,
) -> DmTensor<bf16, X, C, DstS, m![{ Lane }, { Out }]>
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
    const {
        assert!(
            Lane::SIZE == LANES && Group::SIZE == 1 && Chunk::SIZE.is_multiple_of(2 * BLOCK),
            "a block contraction takes one group of eight rows and whole packets of codes"
        );
    }
    let mut output: DmTensor<bf16, X, C, DstS, m![{ Lane }, { Out }]> = DmTensor::new();
    // SAFETY: a slice's outputs split into its passes in order.
    let codes = unsafe {
        codes.reshape::<X, C, S, m![
            { Passes<Out, Chunk> },
            { Outs<Out, Chunk> },
            { Inputs<In, Chunk> }
        ]>()
    };
    // SAFETY: as the codes.
    let scales = unsafe {
        scales.reshape::<X, C, S, m![
            { Passes<Out, Chunk> },
            { Outs<Out, Chunk> },
            { Inputs<In, Chunk> } / 16
        ]>()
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
        let scales: VrfTensor<f32, X, C, S, Symbol<Flat<Scales<Out, In, Chunk>>>> =
            contramap::<
                VrfTensor<_, _, _, _, _>,
                { Transport::Direct(Tu::Sub) },
                Packets<
                    m![{ Symbol<Flat<Scales<Out, In, Chunk>>> } / 8],
                    m![{ Symbol<Flat<Scales<Out, In, Chunk>>> } % 8],
                >,
                _,
            >(device, scales);
        // SAFETY: inverse of the flattening above.
        let scales: VrfTensor<f32, X, C, S, Scales<Out, In, Chunk>> = unsafe { scales.reshape() };
        contract(
            &mut *device,
            Contract::<
                DmTensor<bf16, X, C, DstS, m![1]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Looked<
                        bf16,
                        Packets<
                            m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16],
                            m![{ Inputs<In, Chunk> } % 16],
                            m![{ Inputs<In, Chunk> } % 16],
                            m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 32],
                            m![{ Inputs<In, Chunk> } % 32],
                        >,
                    >,
                    Packets<
                        m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16, { Group }],
                        m![{ Inputs<In, Chunk> } % 16],
                    >,
                    Packets<m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16, { Group }], m![1]>,
                    Packets<
                        m![{ Outs<Out, Chunk> }, { Inputs<In, Chunk> } / 16, { Group }],
                        Lane,
                        Turned<
                            m![{ Outs<Out, Chunk> } / 4, { Lane }],
                            m![{ Outs<Out, Chunk> } % 4],
                        >,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain()
                    .narrow()
                    .mul(&scales)
                    .mul1(factor)
                    .reduce::<
                        { Monoid::Sum },
                        In,
                        m![{ m![{ Outs<Out, Chunk> }, { Group }] }, { Lane } / 4],
                        m![{ Lane } % 4],
                    >()
                    .widen()
                    .reduce_slices::<{ Monoid::Sum }, _, Outs<Out, Chunk>>()
            }),
            (
                codes.clone().tile::<Passes<Out, Chunk>, 1, m![
                    { Passes<Out, Chunk> } = 1 # ({ Passes<Out, Chunk> }),
                    { Outs<Out, Chunk> },
                    { Inputs<In, Chunk> }
                ]>(pass),
                rows,
                output.view_mut().tile::<Passes<Out, Chunk>, 1, m![
                    { Lane },
                    { Passes<Out, Chunk> } = 1 #{!} ({ Passes<Out, Chunk> }),
                    { Outs<Out, Chunk> }
                ]>(pass),
            ),
        );
    }
    output
}
