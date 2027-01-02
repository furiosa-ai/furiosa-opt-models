//! Two tensors multiplied and summed over the axes that their products share.
//!
//! - [`Contract`] derives the packets of BF16, `Fp8Channel` and `Fp8Tensor` operands from their
//!   mappings, across `[Row, Out]` and `[Out, Row]` layouts.
//! - With a [`Nest`] the caller names the packets, and may map the sums as they leave.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Command;
use super::hardware::engine::{TRF, Transport, VRF};
use crate::tensor::layout::AxisFactor;
pub use furiosa_opt_std::prelude::LaneMode;
pub use packets::Nest;

mod fp8;
mod layout;
mod native;
mod packets;
mod streams;

/// TRF ping-pong half-bank budget per slice (`32 KiB`).
pub(crate) const TRF_HALF: usize = TRF / 2;

/// Hardware DPE temporal accumulator capacity in elements per slice (`8 * InnerTime * Po <= 1024`).
pub(crate) const DPE_ACC_CAPACITY: usize = 1024;

/// VRF scale budget per contraction pass (`8 KiB - 1 KiB` register cache).
pub(super) const VRF_SCALE_LIMIT: usize = VRF - 1024;

/// DPE reduction chunk width in bytes (`64 B`).
pub(super) const DPE_CHUNK_BYTES: usize = 64;

/// Hardware DPE lane count per slice.
pub(super) const LANES: usize = 8;

/// The elements of an operand: rows of the reduction axis `K`, whole as `[Rows, K]`, or in packets of
/// `Pk` (`WEIGHT = false` for activations, `WEIGHT = true` for weights).
pub(crate) trait Operand<const WEIGHT: bool = false>: M + 'static {
    type Rows: M + 'static;
    /// The rows that share a packet of `K`.
    type Inner: M + 'static;
    type K: AxisFactor;
    /// Elements of `K` in a packet, or none where it is whole.
    const SPLIT: usize;
    const VALID: () = ();
}

impl<Rows: M + 'static, K: AxisFactor, const WEIGHT: bool> Operand<WEIGHT> for Pair<Rows, K> {
    type Rows = Rows;
    type Inner = Rows;
    type K = K;
    const SPLIT: usize = 0;
}

impl<Inner: M + 'static, K: AxisFactor, Pk: Count + 'static, KLow: AxisFactor> Operand<false>
    for Pair<Stride<K, Pk>, Pair<Inner, KLow>>
{
    type Rows = Inner;
    type Inner = Inner;
    type K = K;
    const SPLIT: usize = Pk::SIZE;
    const VALID: () = assert!(
        K::CONST
            .try_split_tail(Pk::SIZE)
            .expect("a whole tail")
            .1
            .eq(KLow::CONST),
        "the innermost elements of an operand that splits K are K % Pk"
    );
}

impl<A: M + 'static, B: M + 'static, K: AxisFactor> Operand<true> for Pair<A, Pair<B, K>> {
    type Rows = Pair<A, B>;
    type Inner = Pair<A, B>;
    type K = K;
    const SPLIT: usize = 0;
    const VALID: () = assert!(
        !A::CONST.concat(B::CONST).shares_axis(K::CONST),
        "an operand that splits its reduction axis is [Outer, K / Pk, Inner, K % Pk]"
    );
}

impl<
    Outer: M + 'static,
    Inner: M + 'static,
    K: AxisFactor,
    Pk: Count + 'static,
    KLow: AxisFactor,
    const WEIGHT: bool,
> Operand<WEIGHT> for Pair<Outer, Pair<Stride<K, Pk>, Pair<Inner, KLow>>>
{
    type Rows = Pair<Outer, Inner>;
    type Inner = Inner;
    type K = K;
    const SPLIT: usize = Pk::SIZE;
    const VALID: () = assert!(
        K::CONST
            .try_split_tail(Pk::SIZE)
            .expect("a whole tail")
            .1
            .eq(KLow::CONST),
        "the innermost elements of an operand that splits K are K % Pk"
    );
}

/// A contraction into `Dst`: the order of its packets, and what becomes of its sums. `BY` says how
/// the streamed one arrives, past the switch or not: only `Main` contracts.
///
/// The sums of a [`Nest`] end as `(f, lanes, steps)`: what `f` makes of them, the place of the lanes,
/// and the first steps to add where not all are, a number known at run time.
#[derive(DeviceSend)]
pub struct Contract<
    Dst,
    const BY: Transport = { Transport::Direct(Tu::Main) },
    Order = (),
    End = (),
>(End, PhantomData<fn() -> (Dst, Order)>);

impl<Dst, const BY: Transport, Order, End: Clone> Clone for Contract<Dst, BY, Order, End> {
    fn clone(&self) -> Self {
        Self(self.0.clone(), PhantomData)
    }
}

impl<Dst, const BY: Transport, Order, End: Copy> Copy for Contract<Dst, BY, Order, End> {}

impl<Dst, const BY: Transport> Contract<Dst, BY> {
    pub const fn new() -> Self {
        Self((), PhantomData)
    }
}

impl<Dst, const BY: Transport> Default for Contract<Dst, BY> {
    fn default() -> Self {
        Self::new()
    }
}

/// The products of two operands, one streamed and one held in registers, summed over the axes that
/// they share, as `pass` says.
///
/// - With no packets named, `args` is the operands `(registers, streamed)`, or `(streamed,
///   registers)` where the register holds weights, then the scales of FP8 codes:
///   `contract(device, Contract::<Dst>::new(), (&rows, &weight))`.
/// - With a [`Nest`], `args` is `(streamed, registers, place)`, where a tensor of its own is `()`.
pub fn contract<Dst, const BY: Transport, Order, End, Args>(
    device: &mut Device,
    pass: Contract<Dst, BY, Order, End>,
    args: Args,
) -> <Contract<Dst, BY, Order, End> as Command<Args>>::Output
where
    Contract<Dst, BY, Order, End>: Command<Args>,
{
    pass.execute(device, args)
}

/// [`contract`] in the packets that its operands' mappings derive, into the type that the sums are
/// bound to.
#[inline]
pub(crate) fn product<Dst, Args>(device: &mut Device, args: Args) -> Dst
where
    Contract<Dst>: Command<Args, Output = Dst>,
{
    Contract::<Dst>::new().execute(device, args)
}
