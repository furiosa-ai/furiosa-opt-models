//! One value on every chip, or one fixed when the kernel compiles.

use furiosa_opt_std::prelude::*;
use std::iter::repeat_n;

use super::Chip;
use super::layout::{BroadcastClusters, BroadcastSlices};
use super::memory::Transfer;

/// A norm's epsilon, an attention scale or a learned gate.
pub type Scalar<D, Chip = m![1]> = HbmTensor<D, Chip, m![1]>;

/// A row index or a position.
pub type Index<Chips = Chip> = HbmTensor<i32, Chips, m![1]>;

/// An FP32 fixed when the kernel compiles, as its bits: a score multiplier or a norm epsilon.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Transfer)]
pub struct F32<const BITS: usize>;

impl<const BITS: usize> From<F32<BITS>> for f32 {
    fn from(_: F32<BITS>) -> Self {
        f32::from_bits(
            const {
                assert!(BITS <= u32::MAX as usize);
                BITS as u32
            },
        )
    }
}

impl<const BITS: usize> F32<BITS> {
    /// The divisor whose reciprocal is exactly this value.
    pub(crate) const DIVISOR: f32 = {
        let scale = f32::from_bits(BITS as u32);
        let divisor = 1.0 / scale;
        assert!(
            scale.is_finite() && scale > 0.0 && (1.0 / divisor).to_bits() == scale.to_bits(),
            "the score scale must be a positive f32 whose reciprocal divisor inverts back to it"
        );
        divisor
    };

    /// The value in every element on every chip of `C`, for a leaf a load places, as no
    /// checkpoint stores it.
    pub fn host<C: M + 'static, S: M + 'static>() -> HostTensor<f32, m![{ C }, { S }]> {
        HostTensor::from_vec(repeat_n(f32::from(Self), C::SIZE * S::SIZE))
    }
}

/// Scalar repeated over the eight cells of a vector packet in both clusters and 256 slices.
pub(crate) type Packet<D = i32, Chips = Chip> =
    DmTensor<D, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]>;

/// One value for every element of the tensor beside it. It is no `Broadcast`, as `m![1]` names the
/// mapping of that name.
#[derive(Clone, Copy, Debug)]
pub struct Repeated<T>(pub T);

/// A scalar that a pass reads as FP32 and stores from FP32.
pub trait Float: CommitScalar<Lane = f32> + FetchCast<f32> {}

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>> Float for D {}

/// A scalar that a pass reads as FP32.
pub trait Readable: MaterializableScalar + FetchCast<f32> {}

impl<D: MaterializableScalar + FetchCast<f32>> Readable for D {}

/// A scalar that a pass reads as BF16.
pub trait Bf16In: MaterializableScalar + FetchCast<bf16> {}

impl<D: MaterializableScalar + FetchCast<bf16>> Bf16In for D {}

/// A weight that a contraction multiplies with others of its kind, into an FP32 sum.
pub(crate) trait Multiplied:
    MaterializableScalar + ContractionCast<Output = f32> + ContractionWeight<Self> + Cast<f32>
{
}

impl<D> Multiplied for D where
    D: MaterializableScalar + ContractionCast<Output = f32> + ContractionWeight<D> + Cast<f32>
{
}

/// A scalar that the cast engine rounds FP32 to.
pub trait Code: MaterializableScalar {
    /// `stream` rounded, each packet padded to one of the engine.
    #[doc(hidden)]
    fn round<'l, const T: Tu, P, X: M, C: M, S: M, Time: M, Packet: M, Padded: M>(
        stream: TuTensor<'l, T, P, f32, X, C, S, Time, Packet>,
    ) -> CastTensor<'l, T, Self, X, C, S, Time, Padded>
    where
        P: CanApplyCast;
}

impl<D: MaterializableScalar> Code for D
where
    f32: CastEngineCast<D>,
{
    #[inline(always)]
    fn round<'l, const T: Tu, P, X: M, C: M, S: M, Time: M, Packet: M, Padded: M>(
        stream: TuTensor<'l, T, P, f32, X, C, S, Time, Packet>,
    ) -> CastTensor<'l, T, D, X, C, S, Time, Padded>
    where
        P: CanApplyCast,
    {
        stream.cast::<D, Padded>()
    }
}

/// A narrow float format, by the largest finite magnitude its quantizers scale a group to.
pub(crate) trait Finite {
    const LARGEST: f32;
}

impl Finite for f8e4m3 {
    const LARGEST: f32 = 448.0;
}

impl Finite for f4e2m1 {
    const LARGEST: f32 = 6.0;
}
