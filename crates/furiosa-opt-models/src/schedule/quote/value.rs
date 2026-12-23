//! Structural reflection of `furiosa_mapping::M` expressions and tensor value types for `Quote`.

use furiosa_opt_std::prelude::*;
use serde::{Deserialize, Serialize};

use crate::ops::attention::full::paged;
use crate::ops::normalization::RmsNorm;
use crate::ops::rotary::Rotation;
pub use crate::ops::scaled::FormatKind as ScaleFormatKind;
use crate::ops::scaled::{ScaleFormat, Scaled};
use crate::tensor::form::Weight;

/// Padding kind in a serialized mapping node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PadKind {
    Top,
    Bottom,
    Zero,
}

/// Scalar dtype tag serialized on tensor value types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScalarKind {
    Bf16,
    F32,
    F8e4m3,
    F8e5m2,
    F4e2m1,
    I32,
    I8,
    U8,
}

/// Mapping AST node serialized in canonical v1 `ScheduleIr`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum MappingSpec {
    Symbol {
        symbol: String,
        size: usize,
    },
    Broadcast {
        size: usize,
    },
    Stride {
        inner: Box<MappingSpec>,
        stride: usize,
    },
    Modulo {
        inner: Box<MappingSpec>,
        modulo: usize,
    },
    Resize {
        inner: Box<MappingSpec>,
        resize: usize,
    },
    Padding {
        inner: Box<MappingSpec>,
        padding: usize,
        padding_kind: PadKind,
    },
    Pair {
        left: Box<MappingSpec>,
        right: Box<MappingSpec>,
    },
}

pub trait ToMapping: M {
    fn mapping() -> MappingSpec;
}

impl<const SIZE: usize> ToMapping for Broadcast<SIZE> {
    fn mapping() -> MappingSpec {
        MappingSpec::Broadcast { size: SIZE }
    }
}
impl<A: AxisName> ToMapping for Symbol<A> {
    fn mapping() -> MappingSpec {
        MappingSpec::Symbol {
            symbol: A::NAME.as_str().to_owned(),
            size: A::SIZE,
        }
    }
}
impl<L: ToMapping, R: ToMapping> ToMapping for Pair<L, R> {
    fn mapping() -> MappingSpec {
        MappingSpec::Pair {
            left: Box::new(L::mapping()),
            right: Box::new(R::mapping()),
        }
    }
}
impl<L: ToMapping, F: Count> ToMapping for Stride<L, F> {
    fn mapping() -> MappingSpec {
        MappingSpec::Stride {
            inner: Box::new(L::mapping()),
            stride: F::SIZE,
        }
    }
}
impl<L: ToMapping, F: Count> ToMapping for Modulo<L, F> {
    fn mapping() -> MappingSpec {
        MappingSpec::Modulo {
            inner: Box::new(L::mapping()),
            modulo: F::SIZE,
        }
    }
}
impl<L: ToMapping, F: Count> ToMapping for Resize<L, F> {
    fn mapping() -> MappingSpec {
        MappingSpec::Resize {
            inner: Box::new(L::mapping()),
            resize: F::SIZE,
        }
    }
}
impl<L: ToMapping, F: Count, const KIND: PaddingKind> ToMapping for Padding<L, F, KIND> {
    fn mapping() -> MappingSpec {
        let padding_kind = match KIND {
            PaddingKind::Top => PadKind::Top,
            PaddingKind::Bottom => PadKind::Bottom,
            PaddingKind::Zero => PadKind::Zero,
        };
        MappingSpec::Padding {
            inner: Box::new(L::mapping()),
            padding: F::SIZE,
            padding_kind,
        }
    }
}

pub trait ScalarTag: Scalar {
    const TAG: ScalarKind;
}

impl ScalarTag for bf16 {
    const TAG: ScalarKind = ScalarKind::Bf16;
}
impl ScalarTag for f32 {
    const TAG: ScalarKind = ScalarKind::F32;
}
impl ScalarTag for f8e4m3 {
    const TAG: ScalarKind = ScalarKind::F8e4m3;
}
impl ScalarTag for f8e5m2 {
    const TAG: ScalarKind = ScalarKind::F8e5m2;
}
impl ScalarTag for f4e2m1 {
    const TAG: ScalarKind = ScalarKind::F4e2m1;
}
impl ScalarTag for i32 {
    const TAG: ScalarKind = ScalarKind::I32;
}
impl ScalarTag for i8 {
    const TAG: ScalarKind = ScalarKind::I8;
}
impl ScalarTag for u8 {
    const TAG: ScalarKind = ScalarKind::U8;
}

/// Unscaled device tensor layout embedded directly or inside [`ValueType::Scaled`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum UnscaledTensor {
    Hbm {
        scalar: ScalarKind,
        chip: MappingSpec,
        element: MappingSpec,
    },
    Dm {
        scalar: ScalarKind,
        chip: MappingSpec,
        cluster: MappingSpec,
        slice: MappingSpec,
        element: MappingSpec,
    },
    Spm {
        scalar: ScalarKind,
        chip: MappingSpec,
        cluster: MappingSpec,
        pe: MappingSpec,
        element: MappingSpec,
    },
    Trf {
        scalar: ScalarKind,
        chip: MappingSpec,
        cluster: MappingSpec,
        slice: MappingSpec,
        lane: MappingSpec,
        element: MappingSpec,
    },
    Vrf {
        scalar: ScalarKind,
        chip: MappingSpec,
        cluster: MappingSpec,
        slice: MappingSpec,
        element: MappingSpec,
    },
}

/// Canonical v1 SSA value type stored in `ScheduleIr::values`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum ValueType {
    Hbm {
        scalar: ScalarKind,
        chip: MappingSpec,
        element: MappingSpec,
    },
    Dm {
        scalar: ScalarKind,
        chip: MappingSpec,
        cluster: MappingSpec,
        slice: MappingSpec,
        element: MappingSpec,
    },
    Spm {
        scalar: ScalarKind,
        chip: MappingSpec,
        cluster: MappingSpec,
        pe: MappingSpec,
        element: MappingSpec,
    },
    Trf {
        scalar: ScalarKind,
        chip: MappingSpec,
        cluster: MappingSpec,
        slice: MappingSpec,
        lane: MappingSpec,
        element: MappingSpec,
    },
    Vrf {
        scalar: ScalarKind,
        chip: MappingSpec,
        cluster: MappingSpec,
        slice: MappingSpec,
        element: MappingSpec,
    },
    Scaled {
        data: Box<UnscaledTensor>,
        scale: Box<UnscaledTensor>,
        format: ScaleFormatKind,
    },
    Opaque {
        rust_type: String,
    },
}

impl From<UnscaledTensor> for ValueType {
    fn from(tensor: UnscaledTensor) -> Self {
        match tensor {
            UnscaledTensor::Hbm {
                scalar,
                chip,
                element,
            } => Self::Hbm {
                scalar,
                chip,
                element,
            },
            UnscaledTensor::Dm {
                scalar,
                chip,
                cluster,
                slice,
                element,
            } => Self::Dm {
                scalar,
                chip,
                cluster,
                slice,
                element,
            },
            UnscaledTensor::Spm {
                scalar,
                chip,
                cluster,
                pe,
                element,
            } => Self::Spm {
                scalar,
                chip,
                cluster,
                pe,
                element,
            },
            UnscaledTensor::Trf {
                scalar,
                chip,
                cluster,
                slice,
                lane,
                element,
            } => Self::Trf {
                scalar,
                chip,
                cluster,
                slice,
                lane,
                element,
            },
            UnscaledTensor::Vrf {
                scalar,
                chip,
                cluster,
                slice,
                element,
            } => Self::Vrf {
                scalar,
                chip,
                cluster,
                slice,
                element,
            },
        }
    }
}

/// Static value description for any handle carried by a [`crate::schedule::sequencer::Sequencer`].
pub trait TensorDesc {
    fn describe() -> ValueType;
}

/// Static layout description for unscaled tensors that can sit inside [`Scaled`].
pub trait UnscaledDesc: TensorDesc {
    fn describe_unscaled() -> UnscaledTensor;
}

/// Marker for a single value (including [`Scaled`] and opaque handles) binding to one `ValId`.
pub trait SingleTensor: TensorDesc {}

impl<D: ScalarTag + MaterializableScalar, X: ToMapping, E: ToMapping> UnscaledDesc
    for HbmTensor<D, X, E>
{
    fn describe_unscaled() -> UnscaledTensor {
        UnscaledTensor::Hbm {
            scalar: D::TAG,
            chip: X::mapping(),
            element: E::mapping(),
        }
    }
}
impl<D: ScalarTag + MaterializableScalar, X: ToMapping, E: ToMapping> TensorDesc
    for HbmTensor<D, X, E>
{
    fn describe() -> ValueType {
        Self::describe_unscaled().into()
    }
}
impl<D: ScalarTag + MaterializableScalar, X: ToMapping, E: ToMapping> SingleTensor
    for HbmTensor<D, X, E>
{
}

impl<D: ScalarTag + MaterializableScalar, X: ToMapping, C: ToMapping, S: ToMapping, E: ToMapping>
    UnscaledDesc for DmTensor<D, X, C, S, E>
{
    fn describe_unscaled() -> UnscaledTensor {
        UnscaledTensor::Dm {
            scalar: D::TAG,
            chip: X::mapping(),
            cluster: C::mapping(),
            slice: S::mapping(),
            element: E::mapping(),
        }
    }
}
impl<D: ScalarTag + MaterializableScalar, X: ToMapping, C: ToMapping, S: ToMapping, E: ToMapping>
    TensorDesc for DmTensor<D, X, C, S, E>
{
    fn describe() -> ValueType {
        Self::describe_unscaled().into()
    }
}
impl<D: ScalarTag + MaterializableScalar, X: ToMapping, C: ToMapping, S: ToMapping, E: ToMapping>
    SingleTensor for DmTensor<D, X, C, S, E>
{
}

impl<D: ScalarTag, X: ToMapping, C: ToMapping, P: ToMapping, E: ToMapping> UnscaledDesc
    for SpmTensor<D, X, C, P, E>
{
    fn describe_unscaled() -> UnscaledTensor {
        UnscaledTensor::Spm {
            scalar: D::TAG,
            chip: X::mapping(),
            cluster: C::mapping(),
            pe: P::mapping(),
            element: E::mapping(),
        }
    }
}
impl<D: ScalarTag, X: ToMapping, C: ToMapping, P: ToMapping, E: ToMapping> TensorDesc
    for SpmTensor<D, X, C, P, E>
{
    fn describe() -> ValueType {
        Self::describe_unscaled().into()
    }
}
impl<D: ScalarTag, X: ToMapping, C: ToMapping, P: ToMapping, E: ToMapping> SingleTensor
    for SpmTensor<D, X, C, P, E>
{
}

impl<D: ScalarTag, X: ToMapping, C: ToMapping, S: ToMapping, L: ToMapping, E: ToMapping>
    UnscaledDesc for TrfTensor<D, X, C, S, L, E>
{
    fn describe_unscaled() -> UnscaledTensor {
        UnscaledTensor::Trf {
            scalar: D::TAG,
            chip: X::mapping(),
            cluster: C::mapping(),
            slice: S::mapping(),
            lane: L::mapping(),
            element: E::mapping(),
        }
    }
}
impl<D: ScalarTag, X: ToMapping, C: ToMapping, S: ToMapping, L: ToMapping, E: ToMapping> TensorDesc
    for TrfTensor<D, X, C, S, L, E>
{
    fn describe() -> ValueType {
        Self::describe_unscaled().into()
    }
}
impl<D: ScalarTag, X: ToMapping, C: ToMapping, S: ToMapping, L: ToMapping, E: ToMapping>
    SingleTensor for TrfTensor<D, X, C, S, L, E>
{
}

impl<D: ScalarTag + MaterializableScalar, X: ToMapping, C: ToMapping, S: ToMapping, E: ToMapping>
    UnscaledDesc for VrfTensor<D, X, C, S, E>
{
    fn describe_unscaled() -> UnscaledTensor {
        UnscaledTensor::Vrf {
            scalar: D::TAG,
            chip: X::mapping(),
            cluster: C::mapping(),
            slice: S::mapping(),
            element: E::mapping(),
        }
    }
}
impl<D: ScalarTag + RuntimeScalar + MaterializableScalar> TensorDesc for HbmScalar<D> {
    fn describe() -> ValueType {
        HbmTensor::<D, m![1], m![1]>::describe()
    }
}
impl<D: ScalarTag + RuntimeScalar + MaterializableScalar> SingleTensor for HbmScalar<D> {}

impl<D: ScalarTag + MaterializableScalar, X: ToMapping, C: ToMapping, S: ToMapping, E: ToMapping>
    TensorDesc for VrfTensor<D, X, C, S, E>
{
    fn describe() -> ValueType {
        Self::describe_unscaled().into()
    }
}
impl<D: ScalarTag + MaterializableScalar, X: ToMapping, C: ToMapping, S: ToMapping, E: ToMapping>
    SingleTensor for VrfTensor<D, X, C, S, E>
{
}

impl<C: UnscaledDesc, Sc: UnscaledDesc, F: ScaleFormat> TensorDesc for Scaled<C, Sc, F> {
    fn describe() -> ValueType {
        ValueType::Scaled {
            data: Box::new(C::describe_unscaled()),
            scale: Box::new(Sc::describe_unscaled()),
            format: F::KIND,
        }
    }
}
impl<C: UnscaledDesc, Sc: UnscaledDesc, F: ScaleFormat> SingleTensor for Scaled<C, Sc, F> {}

impl<Width: AxisName, const EPS: usize, Chips: ToMapping> TensorDesc
    for RmsNorm<Width, EPS, Chips, Weight<m![Width], Chips>>
{
    fn describe() -> ValueType {
        HbmTensor::<bf16, Chips, m![Width]>::describe()
    }
}

impl<E: ToMapping, Chips: ToMapping> TensorDesc for Weight<E, Chips> {
    fn describe() -> ValueType {
        HbmTensor::<bf16, Chips, E>::describe()
    }
}

impl<R: AxisName, X: ToMapping, Rows: AxisName> TensorDesc for Rotation<R, X, Rows> {
    fn describe() -> ValueType {
        HbmTensor::<bf16, X, m![Rows, R]>::describe()
    }
}

impl<H: AxisName, D: AxisName, R: AxisName, const L: usize> TensorDesc
    for paged::KvState<'_, H, D, R, L>
{
    fn describe() -> ValueType {
        ValueType::Opaque {
            rust_type: format!(
                "KvState<{}, {}, {}, {L}>",
                H::NAME.as_str(),
                D::NAME.as_str(),
                R::NAME.as_str(),
            ),
        }
    }
}
impl<H: AxisName, D: AxisName, R: AxisName, const L: usize> SingleTensor
    for paged::KvState<'_, H, D, R, L>
{
}

impl<
    Sequences: AxisName,
    KvHeads: AxisName,
    G: AxisName,
    Head: AxisName,
    Waves: AxisName,
    W: AxisName,
    R: AxisName,
> TensorDesc for paged::Context<'_, Sequences, KvHeads, G, Head, Waves, W, R>
{
    fn describe() -> ValueType {
        ValueType::Opaque {
            rust_type: format!(
                "paged::Context<{}, {}, {}, {}, {}, {}, {}>",
                Sequences::NAME.as_str(),
                KvHeads::NAME.as_str(),
                G::NAME.as_str(),
                Head::NAME.as_str(),
                Waves::NAME.as_str(),
                W::NAME.as_str(),
                R::NAME.as_str(),
            ),
        }
    }
}

impl<T: TensorDesc> TensorDesc for &T {
    fn describe() -> ValueType {
        T::describe()
    }
}
impl<T: TensorDesc> TensorDesc for &mut T {
    fn describe() -> ValueType {
        T::describe()
    }
}
