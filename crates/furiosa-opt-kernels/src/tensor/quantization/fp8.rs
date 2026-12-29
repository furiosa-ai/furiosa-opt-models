//! The FP8 block contract of a [`BlockScaled`](super::BlockScaled) weight: E4M3 codes with one
//! FP32 scale per 128 x 128 block, whose inputs quantize at run time in groups of 128.
//!
//! - A group's scale is its largest magnitude times the reciprocal of the largest E4M3 value, never
//!   below `1e-10` times it, so an all-zero group quantizes to zeros instead of dividing by zero.
//! - Each 128-input block contracts on its own; its FP32 sum takes the block's activation scale,
//!   then its weight scale, before the blocks add up.

use crate::tensor::memory::Transfer;
use core::fmt;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

// The inputs of one quantization group, apart from the group they belong to.
axes![Group = 128];

/// Inputs that share one activation scale, and each side of a weight block.
pub const GROUP: usize = Group::SIZE;

/// Each 128-input block's FP32 sum takes its activation scale, then its weight scale, before the
/// blocks add up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Transfer)]
pub struct Block;

/// One FP32 weight scale per four output rows and 128 inputs, in [output, input] order, with the
/// blocks of each input half padded to an even count: a checkpoint's 128 x 128 block scale repeats
/// over the 32 four-row tiles of its block.
pub type Scales<In, Out> =
    m![Out / 4, In / (In / 2), In % (In / 2) / 128 # ({ Symbol<Blocks<In>> })];

/// The 128-input blocks of one input half, padded to an even count so that a row of FP32 scales
/// fills whole 8-byte SRAM words.
pub struct Blocks<In>(PhantomData<In>);

impl<In: AxisName> AxisName for Blocks<In> {
    const NAME: Ident = Ident::new("Blocks");
    const SIZE: usize = (In::SIZE / (2 * GROUP)).next_multiple_of(2);
}

/// An E4M3 projection of `In` inputs and `Out` outputs in its row-scaled device form: codes `W`
/// and channel scales `S`. `Block` folds checkpoint block scales under each row's largest;
/// `Channel` preserves native checkpoint codes and scales. A form without row scales (`S = ()`)
/// holds each row's scale in its codes, exactly.
#[derive(DeviceSend, Transfer)]
pub struct ChannelScaled<In, Out, W, S = (), Format = Block>(
    pub W,
    pub S,
    PhantomData<fn() -> (In, Out, Format)>,
);

impl<In, Out, W, S, Format> ChannelScaled<In, Out, W, S, Format> {
    /// Holds `codes` and their `scales`, both already in the device form.
    pub const fn new(codes: W, scales: S) -> Self {
        Self(codes, scales, PhantomData)
    }
}

impl<In, Out, W: fmt::Debug, S: fmt::Debug, Format> fmt::Debug
    for ChannelScaled<In, Out, W, S, Format>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ChannelScaled")
            .field(&self.0)
            .field(&self.1)
            .finish()
    }
}

/// Native E4M3 codes with separate per-output-channel scales: loading changes only their layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Channel;

/// The row scales of a projection whose rows of one head share one row scale: none kept, as a
/// head norm of the rows its codes give cancels each head's scale but in epsilon.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Transfer)]
pub struct Cancelled;
