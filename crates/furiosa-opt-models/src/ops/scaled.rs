//! Sealed scaled-tensor formats and their paired `(codes, scales)` carrier.

use core::marker::PhantomData;
use core::ops::Deref;

use furiosa_opt_std::prelude::*;
use serde::{Deserialize, Serialize};

use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::tensor::form::fp8;
use crate::tensor::parallel::Chip;

mod sealed {
    pub trait Sealed {}
}

/// Quantization format tag identifying `F` in [`Scaled<Codes, Scales, F>`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FormatKind {
    Fp8Block,
    Fp8Channel,
    NvFp4,
}

/// Sealed quantization format pinning code scalar, scale scalar, and group size.
pub trait ScaleFormat: sealed::Sealed + Copy + Default + 'static {
    /// Element scalar type of the quantized codes tensor.
    type Code: MaterializableScalar;
    /// Element scalar type of the companion scales tensor.
    type Scale: MaterializableScalar;
    /// Elements per scale group (`0` denotes per-channel scaling across the full reduction axis).
    const GROUP: usize;
    /// Canonical serialization tag preserved across `ScheduleIr` quoting and unquoting.
    const KIND: FormatKind;
}

/// FP8 E4M3 codes with FP32 scales per 128-element block.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Fp8Block;

/// FP8 E4M3 codes with per-channel FP32 scales across the full reduction axis.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Fp8Channel;

/// NVFP4 E2M1 codes with FP8 E4M3 scales per 16-element block.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct NvFp4;

impl sealed::Sealed for Fp8Block {}
impl sealed::Sealed for Fp8Channel {}
impl sealed::Sealed for NvFp4 {}

impl ScaleFormat for Fp8Block {
    type Code = f8e4m3;
    type Scale = f32;
    const GROUP: usize = 128;
    const KIND: FormatKind = FormatKind::Fp8Block;
}

impl ScaleFormat for Fp8Channel {
    type Code = f8e4m3;
    type Scale = f32;
    const GROUP: usize = 0;
    const KIND: FormatKind = FormatKind::Fp8Channel;
}

impl ScaleFormat for NvFp4 {
    type Code = f4e2m1;
    type Scale = f8e4m3;
    const GROUP: usize = 16;
    const KIND: FormatKind = FormatKind::NvFp4;
}

/// Quantized tensor pairing `codes` and `scales` under a sealed [`ScaleFormat`].
#[derive(Clone, Copy, Debug, DeviceSend)]
pub struct Scaled<Codes, Scales, Format: ScaleFormat> {
    pub codes: Codes,
    pub scales: Scales,
    format: PhantomData<Format>,
}

impl<Codes, Scales, Format: ScaleFormat> Scaled<Codes, Scales, Format> {
    pub const fn new(codes: Codes, scales: Scales) -> Self {
        Self {
            codes,
            scales,
            format: PhantomData,
        }
    }
}

pub type Fp8Hbm<CE, SE, Chips = Chip> =
    Scaled<HbmTensor<f8e4m3, Chips, CE>, HbmTensor<f32, Chips, SE>, Fp8Block>;

pub type Fp8WeightHbm<C, S, CE, SE, Chips = Chip> =
    Fp8Hbm<m![{ C }, { S }, { CE }], m![{ C }, { S }, { SE }], Chips>;

pub type Fp8BlockHbm<C, S, Out, K, Chips = Chip> =
    Fp8Hbm<m![{ C }, { S }, { Out }, { K }], m![{ C }, { S }, { Out }, { K } / 128], Chips>;

pub type Fp8BlockDm<C, S, Out, K, Chips = Chip> =
    Fp8Dm<C, S, m![{ Out }, { K }], m![{ Out }, { K } / 128], Chips>;

pub type Fp8BlockSc<C, S, Out, K, Chips = Chip> =
    VrfTensor<f32, Chips, C, S, m![{ Out }, { K } / 128]>;

pub type Fp8Dm<C, S, CE, SE, Chips = Chip> =
    Scaled<DmTensor<f8e4m3, Chips, C, S, CE>, DmTensor<f32, Chips, C, S, SE>, Fp8Block>;

pub type Fp8Trf<C, S, L, CE, SE, Chips = Chip> =
    Scaled<TrfTensor<f8e4m3, Chips, C, S, L, CE>, VrfTensor<f32, Chips, C, S, SE>, Fp8Block>;

pub type Fp8ActDm<C, S, R, In, Chips = Chip> =
    Fp8Dm<C, S, m![R % 8, R / 8, { In }], m![{ In } / 128, R], Chips>;

pub type Fp8ActTrf<C, S, R, In, Chips = Chip> =
    Fp8Trf<C, S, m![R % 8], m![R / 8, { In }], m![{ In } / 128, R], Chips>;

pub type Fp8ChannelHbm<CE, SE, Chips = Chip> =
    Scaled<HbmTensor<f8e4m3, Chips, CE>, HbmTensor<f32, Chips, SE>, Fp8Channel>;

pub type Fp8ChannelWeightHbm<C, S, Out, K, Chips = Chip> =
    Fp8ChannelHbm<m![{ C }, { S }, { Out }, { K }], m![{ C }, { S }, { Out }], Chips>;

pub type Fp8ChannelDm<C, S, CE, SE, Chips = Chip> =
    Scaled<DmTensor<f8e4m3, Chips, C, S, CE>, DmTensor<f32, Chips, C, S, SE>, Fp8Channel>;

pub type Fp8ChannelTrf<C, S, L, CE, SE, Chips = Chip> =
    Scaled<TrfTensor<f8e4m3, Chips, C, S, L, CE>, VrfTensor<f32, Chips, C, S, SE>, Fp8Channel>;

impl<Chips, CE, SE, HostCE, HostSE, F> Load<(HostTensor<f8e4m3, HostCE>, HostTensor<f32, HostSE>)>
    for Scaled<HbmTensor<f8e4m3, Chips, CE>, HbmTensor<f32, Chips, SE>, F>
where
    Chips: M + 'static,
    CE: M + 'static,
    SE: M + 'static,
    HostCE: M,
    HostSE: M,
    F: ScaleFormat<Code = f8e4m3, Scale = f32>,
{
    fn load(
        context: &mut Context<'_>,
        (codes, scales): (HostTensor<f8e4m3, HostCE>, HostTensor<f32, HostSE>),
    ) -> Result<Self, LoadError> {
        Ok(Self::new(
            context.field("codes", "", |cx| Load::load(cx, codes))?,
            context.field("scales", "", |cx| Load::load(cx, scales))?,
        ))
    }
}

/// Checkpoint weight source tags for generic [`QuantizedWeight`] loading.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct BlockCheckpoint;

#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ChannelCheckpoint;

#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Bf16Checkpoint;

/// Generic checkpoint-to-HBM loader pairing logical `(In, Out)` axes and checkpoint source format
/// with any target device weight carrier `T` (arbitrary physical HBM layout and [`ScaleFormat`]).
#[derive(Clone, Copy, Debug, DeviceSend)]
pub struct QuantizedWeight<In, Out, Source, T>(pub T, PhantomData<fn() -> (In, Out, Source)>);

impl<In, Out, Source, T> QuantizedWeight<In, Out, Source, T> {
    pub const fn new(inner: T) -> Self {
        Self(inner, PhantomData)
    }

    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<In, Out, Source, T> Deref for QuantizedWeight<In, Out, Source, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'a, In, Out, CE, SE> Load<&'a Checkpoint>
    for QuantizedWeight<In, Out, BlockCheckpoint, Fp8ChannelHbm<CE, SE>>
where
    In: M + 'static,
    Out: M + 'static,
    CE: M + 'static,
    SE: M + 'static,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let (codes, scales) = fp8::folded::<In, Out>(from, context)?;
        let codes = HostTensor::<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>::from_vec(
            codes.repeat(Chip::SIZE),
        );
        let scales = HostTensor::<f32, m![{ Chip }, { Out }]>::from_vec(scales.repeat(Chip::SIZE));
        Ok(Self::new(Load::load(context, (codes, scales))?))
    }
}

impl<'a, In, Out, CE, SE> Load<&'a Checkpoint>
    for QuantizedWeight<In, Out, ChannelCheckpoint, Fp8ChannelHbm<CE, SE>>
where
    In: M + 'static,
    Out: M + 'static,
    CE: M + 'static,
    SE: M + 'static,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let (codes, scales) = fp8::channels::<In, Out>(from, context)?;
        let codes = HostTensor::<f8e4m3, m![{ Chip }, { m![{ Out }, { In }] }]>::from_vec(
            codes.repeat(Chip::SIZE),
        );
        let scales = HostTensor::<f32, m![{ Chip }, { Out }]>::from_vec(scales.repeat(Chip::SIZE));
        Ok(Self::new(Load::load(context, (codes, scales))?))
    }
}

impl<'a, In, Out, CE, SE> Load<&'a Checkpoint>
    for QuantizedWeight<In, Out, Bf16Checkpoint, Fp8ChannelHbm<CE, SE>>
where
    In: AxisName,
    Out: AxisName,
    CE: M + 'static,
    SE: M + 'static,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let finite = from.unquantized::<In, Out>(context)?;
        let (codes, scales) = from.channel_scaled::<In, Out, Chip>(context, finite)?;
        Ok(Self::new(Load::load(context, (codes, scales))?))
    }
}
