//! Rows projected by a register of them, past which the weights stream.
//!
//! - A slice's register holds eight lanes of `Groups` row groups over one chunk of the inputs, so
//!   a weight packet of eight outputs by four inputs meets every row in turn.
//! - The slices of an input group sum their FP32 partials in the inter-slice reduction of the
//!   same command, and each output rounds to BF16 once.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::linear::kernel::{Contraction, Rounded};

/// `Lane` by `Groups` rows of `In % Chunk` inputs, input quads outermost.
pub type RowRegister<X, C, S, Lane, Groups, In, Chunk> = TrfTensor<
    bf16,
    X,
    C,
    S,
    Lane,
    m![In % ({ Chunk }) / 4, { Groups } / 4, { Groups } % 4, In % 4],
>;

/// Loads a [`RowRegister`] from rows in any order of the same slices.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct FillRows<Register>(PhantomData<fn() -> Register>);

impl<Register> FillRows<Register> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, X: M, C: M, S: M, E: M, Lane: M, Groups: M, In: AxisName, Chunk: Count>
    Module<DmTensorView<'a, bf16, X, C, S, E>>
    for FillRows<RowRegister<X, C, S, Lane, Groups, In, Chunk>>
{
    type Output = RowRegister<X, C, S, Lane, Groups, In, Chunk>;

    fn forward(
        &self,
        device: &mut Device,
        rows: DmTensorView<'a, bf16, X, C, S, E>,
    ) -> Self::Output {
        device
            .sub
            .begin(rows)
            .fetch::<
                m![{ Lane }, In % ({ Chunk }) / 4, { Groups } / 4],
                m![{ Groups } % 4, In % 4],
            >()
            .collect::<
                m![{ Lane }, In % ({ Chunk }) / 4, { Groups } / 4],
                m![{ Groups } % 4, In % 4],
            >()
            .to_trf()
    }
}

/// Projects a [`RowRegister`] into `Kept` outputs a slice of `DstS` for each of its eight rows.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ProjectRows<const KEPT: usize>;

impl<const KEPT: usize> ProjectRows<KEPT> {
    pub const fn new() -> Self {
        Self
    }
}

impl<
    'a,
    const KEPT: usize,
    X: M,
    C: M,
    S: M,
    DstS: M,
    E: M,
    Lane: M,
    Groups: M,
    In: AxisName,
    Chunk: Count,
    Out: M,
>
    Module<(
        &'a RowRegister<X, C, S, Lane, Groups, In, Chunk>,
        &'a DmTensor<bf16, X, C, S, Pair<Out, Modulo<Symbol<In>, Chunk>>>,
        DmTensorViewMut<'a, bf16, X, C, DstS, E>,
    )> for ProjectRows<KEPT>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (register, weight, into): (
            &'a RowRegister<X, C, S, Lane, Groups, In, Chunk>,
            &'a DmTensor<bf16, X, C, S, Pair<Out, Modulo<Symbol<In>, Chunk>>>,
            DmTensorViewMut<'a, bf16, X, C, DstS, E>,
        ),
    ) {
        type Kept<const N: usize> = Broadcast<N>;
        const {
            assert!(
                Lane::SIZE == 8 && KEPT.is_multiple_of(8) && Out::SIZE.is_multiple_of(KEPT),
                "a slice keeps whole packets of eight outputs for eight rows"
            );
            assert!(
                Lane::SIZE * Groups::SIZE * Chunk::SIZE * 2 <= 32 * 1024,
                "a row register fills at most one of the two register banks"
            );
        }
        // The outputs stay one stream digit until the lane fold, which splits off the reduced one.
        let sums = Contraction::<In, In>::packets::<
            m![{ Out } / 8],
            m![In % ({ Chunk }) / 4],
            m![{ Out } % 8],
            Groups,
            m![
                { Out } / ({ Kept<KEPT> }),
                { Out } % ({ Kept<KEPT> }) / 8,
                { Groups },
                { Out } % 8
            ],
            Lane,
            4,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, weight, register)
        .vector_init()
        .vector_inter_slice_reduce::<DstS, m![{ Out } % ({ Kept<KEPT> }) / 8, { Out } % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final();
        Rounded::tail::<
            _,
            _,
            _,
            _,
            Lane,
            m![{ Out } % ({ Kept<KEPT> }) / 4, { Lane }],
            m![{ Out } % 4],
            _,
            _,
        >(sums, into);
    }
}
