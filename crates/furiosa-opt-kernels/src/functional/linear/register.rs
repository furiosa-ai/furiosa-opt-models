//! Rows projected by a register of them, past which the weights stream.
//!
//! - A slice's register holds eight lanes of `Groups` row groups over one chunk of the inputs, so
//!   a weight packet of eight outputs by four inputs meets every row in turn.
//! - The slices of an input group sum their FP32 partials in the inter-slice reduction of the
//!   same command, and each output rounds to BF16 once.

use furiosa_opt_std::prelude::*;

use crate::primitives::contract::Nest;
use crate::primitives::hardware::ve::{Packets, Turned};
use crate::primitives::{Contract, Monoid, Transport, contract};

/// `Lane` by `Groups` rows of `In % Chunk` inputs, input quads outermost.
pub(crate) type RowRegister<X, C, S, Lane, Groups, In, Chunk> = TrfTensor<
    bf16,
    X,
    C,
    S,
    Lane,
    m![In % ({ Chunk }) / 4, { Groups } / 4, { Groups } % 4, In % 4],
>;

type Weight<X, C, S, Out, In, Chunk> =
    DmTensor<bf16, X, C, S, Pair<Out, Modulo<Symbol<In>, Chunk>>>;

/// The outputs a slice keeps, eight a packet, once the input groups' partials are summed.
type Kept<Out, const KEPT: usize> = m![{ Out } % ({ Broadcast<KEPT> }) / 8, { Out } % 8];

/// The packets of a projection. The outputs stay one digit until the reduction splits off the kept
/// ones.
type Loops<Lane, Groups, In, Chunk, Out, const KEPT: usize> = Nest<
    Packets<
        m![
            ({ Out } / 8, In % ({ Chunk }) / 4),
            { Out } % 8 / ({ Out } % 8 / 2)
        ],
        m![{ Out } % 8 % ({ Out } % 8 / 2), In % 4],
        m![{ Out } % 8 % ({ Out } % 8 / 2), In % 4],
        m![{ Out } / 8, In % ({ Chunk }) / 4],
        m![{ Out } % 8, In % 4],
    >,
    Packets<m![{ Out } / 8, In % ({ Chunk }) / 4, { Groups }], m![{ Out } % 8, In % 4]>,
    Packets<m![{ Out } / 8, { Groups }], m![{ Out } % 8]>,
    Packets<
        m![
            { Out } / ({ Broadcast<KEPT> }),
            { Out } % ({ Broadcast<KEPT> }) / 8,
            { Groups },
            { Out } % 8
        ],
        Lane,
        Turned<m![{ Out } % ({ Broadcast<KEPT> }) / 4, { Lane }], m![{ Out } % 4]>,
    >,
>;

/// A slice keeps whole packets of outputs, and its rows fit a bank of its registers.
const fn check<const KEPT: usize, Lane: M, Groups: M, Chunk: Count, Out: M>() {
    assert!(
        Lane::SIZE == 8 && KEPT.is_multiple_of(8) && Out::SIZE.is_multiple_of(KEPT),
        "a slice keeps whole packets of eight outputs for eight rows"
    );
    assert!(
        Lane::SIZE * Groups::SIZE * Chunk::SIZE * 2 <= 32 * 1024,
        "a row register fills at most one of the two register banks"
    );
}

/// Projects a [`RowRegister`] into `KEPT` outputs a slice of the destination for each of its eight
/// rows. A bias, held over the count of input groups that sum, joins their partials before the
/// rounding.
pub(crate) fn project_rows<
    'a,
    const KEPT: usize,
    X: M,
    C: M,
    S: M,
    DstS: M,
    E: M,
    Lane: M,
    Groups: M,
    In,
    Chunk,
    Out: M,
>(
    device: &mut Device,
    register: &'a RowRegister<X, C, S, Lane, Groups, In, Chunk>,
    weight: &'a Weight<X, C, S, Out, In, Chunk>,
    into: DmTensorViewMut<'a, bf16, X, C, DstS, E>,
) where
    In: AxisName,
    Chunk: Count,
{
    const { check::<KEPT, Lane, Groups, Chunk, Out>() };
    contract(
        device,
        Contract::<
            DmTensor<bf16, X, C, DstS, m![1]>,
            { Transport::Direct(Tu::Main) },
            Loops<Lane, Groups, In, Chunk, Out, KEPT>,
        >::then(LaneMode::Interleaved, |x| {
            x.reduce_slices::<{ Monoid::Sum }, _, Kept<Out, KEPT>>()
        }),
        (weight.view(), register, into),
    );
}
