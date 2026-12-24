//! Structural reflection of device tensor value types and uninitialized storage allocation.

use furiosa_opt_std::prelude::*;
use serde::{Deserialize, Serialize};

use super::cache::Blocks;
use super::map::{MappingSpec, ToMapping};
use super::memory::{StackedTensor, SymbolicStacked, SymbolicTensor};
use super::scaled::{FormatKind, ScaleFormat, Scaled};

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

/// Compile-time mapping from a device [`Scalar`] type to its serialized [`ScalarKind`].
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

/// Canonical SSA value type stored in serialized schedule IR.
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
        format: FormatKind,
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

/// Static value description for any tensor or handle carried through a schedule.
pub trait TensorDesc {
    /// True for shared borrow handles (`&T`), which never alias an output in place.
    const BORROWED: bool = false;

    fn describe() -> ValueType;
}

/// Static layout description for unscaled tensors that can sit inside [`Scaled`].
pub trait UnscaledDesc: TensorDesc {
    fn describe_unscaled() -> UnscaledTensor;
}

/// Marker for a single value (including [`Scaled`] and opaque handles) binding to one value id.
pub trait SingleTensor: TensorDesc {}

/// Tensor storage that can be declared uninitialized without emitting an operation.
pub trait Alloc: SingleTensor + Sized {
    fn alloc() -> Self;
}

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

impl<D: ScalarTag + MaterializableScalar, X: ToMapping, E: ToMapping> Alloc for HbmTensor<D, X, E> {
    fn alloc() -> Self {
        Self::new()
    }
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

impl<D: ScalarTag + MaterializableScalar, X: ToMapping, C: ToMapping, S: ToMapping, E: ToMapping>
    Alloc for DmTensor<D, X, C, S, E>
{
    fn alloc() -> Self {
        Self::new()
    }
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

impl<D: ScalarTag + RuntimeScalar + MaterializableScalar> TensorDesc for HbmScalar<D> {
    fn describe() -> ValueType {
        HbmTensor::<D, m![1], m![1]>::describe()
    }
}

impl<D: ScalarTag + RuntimeScalar + MaterializableScalar> SingleTensor for HbmScalar<D> {}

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

impl<C: Alloc + UnscaledDesc, Sc: Alloc + UnscaledDesc, F: ScaleFormat> Alloc for Scaled<C, Sc, F> {
    fn alloc() -> Self {
        Self::new(C::alloc(), Sc::alloc())
    }
}

impl<Heads: AxisName, Dimension: AxisName, D: Scalar, Chips: M> TensorDesc
    for Blocks<Heads, Dimension, D, Chips>
{
    fn describe() -> ValueType {
        ValueType::Opaque {
            rust_type: format!(
                "Blocks<{}, {}>",
                Heads::NAME.as_str(),
                Dimension::NAME.as_str(),
            ),
        }
    }
}

impl<Heads: AxisName, Dimension: AxisName, D: Scalar, Chips: M> SingleTensor
    for Blocks<Heads, Dimension, D, Chips>
{
}

impl<
    D: ScalarTag + MaterializableScalar,
    C: ToMapping + 'static,
    S: ToMapping + 'static,
    const N: usize,
> UnscaledDesc for StackedTensor<D, C, S, N>
{
    fn describe_unscaled() -> UnscaledTensor {
        HbmTensor::<D, C, S>::describe_unscaled()
    }
}

impl<
    D: ScalarTag + MaterializableScalar,
    C: ToMapping + 'static,
    S: ToMapping + 'static,
    const N: usize,
> TensorDesc for StackedTensor<D, C, S, N>
{
    fn describe() -> ValueType {
        Self::describe_unscaled().into()
    }
}

impl<
    D: ScalarTag + MaterializableScalar,
    C: ToMapping + 'static,
    S: ToMapping + 'static,
    const N: usize,
> SingleTensor for StackedTensor<D, C, S, N>
{
}

impl<D: ScalarTag + MaterializableScalar, C: ToMapping + 'static, S: ToMapping + 'static>
    UnscaledDesc for SymbolicTensor<D, C, S>
{
    fn describe_unscaled() -> UnscaledTensor {
        HbmTensor::<D, C, S>::describe_unscaled()
    }
}

impl<D: ScalarTag + MaterializableScalar, C: ToMapping + 'static, S: ToMapping + 'static> TensorDesc
    for SymbolicTensor<D, C, S>
{
    fn describe() -> ValueType {
        Self::describe_unscaled().into()
    }
}

impl<D: ScalarTag + MaterializableScalar, C: ToMapping + 'static, S: ToMapping + 'static>
    SingleTensor for SymbolicTensor<D, C, S>
{
}

impl<D: ScalarTag + MaterializableScalar, C: ToMapping + 'static, S: ToMapping + 'static> Alloc
    for SymbolicTensor<D, C, S>
{
    fn alloc() -> Self {
        Self::default()
    }
}

impl<
    D: ScalarTag + MaterializableScalar,
    C: ToMapping + 'static,
    S: ToMapping + 'static,
    const N: usize,
> UnscaledDesc for SymbolicStacked<D, C, S, N>
{
    fn describe_unscaled() -> UnscaledTensor {
        HbmTensor::<D, C, S>::describe_unscaled()
    }
}

impl<
    D: ScalarTag + MaterializableScalar,
    C: ToMapping + 'static,
    S: ToMapping + 'static,
    const N: usize,
> TensorDesc for SymbolicStacked<D, C, S, N>
{
    fn describe() -> ValueType {
        Self::describe_unscaled().into()
    }
}

impl<
    D: ScalarTag + MaterializableScalar,
    C: ToMapping + 'static,
    S: ToMapping + 'static,
    const N: usize,
> SingleTensor for SymbolicStacked<D, C, S, N>
{
}

impl<
    D: ScalarTag + MaterializableScalar,
    C: ToMapping + 'static,
    S: ToMapping + 'static,
    const N: usize,
> Alloc for SymbolicStacked<D, C, S, N>
{
    fn alloc() -> Self {
        Self::default()
    }
}

impl<const N: usize, T: TensorDesc> TensorDesc for [T; N] {
    fn describe() -> ValueType {
        T::describe()
    }
}

impl<T: TensorDesc> TensorDesc for &T {
    const BORROWED: bool = true;

    fn describe() -> ValueType {
        T::describe()
    }
}

impl<T: TensorDesc> TensorDesc for &mut T {
    fn describe() -> ValueType {
        T::describe()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::memory::{Layered, Memory, Symbolic};
    use crate::tensor::scaled::{Fp8Block, Fp8Hbm};

    axes![Rows = 16, Width = 128, Heads = 8, Head = 64];

    /// Device and scaled tensor descriptors serialize to the scheduler's `kind`-tagged wire JSON.
    #[test]
    fn value_type_json_wire_format_roundtrips() {
        let hbm = HbmTensor::<bf16, m![1], m![Rows, Width]>::describe();
        let hbm_json = serde_json::to_value(&hbm).expect("serialize Hbm");
        assert_eq!(hbm_json["kind"], "Hbm");
        assert_eq!(hbm_json["scalar"], "bf16");
        assert_eq!(
            serde_json::from_value::<ValueType>(hbm_json).expect("deserialize Hbm"),
            hbm
        );

        let scaled = Fp8Hbm::<m![Rows, Width], m![Rows, Width / 128]>::describe();
        let scaled_json = serde_json::to_value(&scaled).expect("serialize Scaled");
        assert_eq!(scaled_json["kind"], "Scaled");
        assert_eq!(scaled_json["format"], "Fp8Block");
        assert_eq!(scaled_json["data"]["scalar"], "f8e4m3");
        assert_eq!(scaled_json["scale"]["scalar"], "f32");
        assert_eq!(
            serde_json::from_value::<ValueType>(scaled_json).expect("deserialize Scaled"),
            scaled
        );

        let cache = Blocks::<Heads, Head>::describe();
        let cache_json = serde_json::to_value(&cache).expect("serialize Blocks");
        assert_eq!(cache_json["kind"], "Opaque");
        assert_eq!(cache_json["rust_type"], "Blocks<Heads, Head>");
    }

    /// Symbolic leaves match HBM descriptors, are non-ZST, and yield unique field addresses.
    #[test]
    fn symbolic_memory_has_unique_addresses_and_hbm_descriptors() {
        type SymLeaf = <Symbolic as Memory>::Tensor<bf16, m![1], m![Rows, Width]>;
        type SymLayer = <Layered<4, Symbolic> as Memory>::Tensor<f8e4m3, m![1], m![Rows, Width]>;

        assert_eq!(
            SymLeaf::describe(),
            HbmTensor::<bf16, m![1], m![Rows, Width]>::describe()
        );
        assert_eq!(
            SymLayer::describe(),
            StackedTensor::<f8e4m3, m![1], m![Rows, Width], 4>::describe()
        );
        assert!(size_of::<SymLeaf>() > 0);
        assert!(size_of::<SymLayer>() > 0);

        let pair = (SymLeaf::alloc(), SymLeaf::alloc());
        assert_ne!(
            &pair.0 as *const SymLeaf as usize,
            &pair.1 as *const SymLeaf as usize
        );

        let scaled: Scaled<SymLeaf, SymLeaf, Fp8Block> = Alloc::alloc();
        assert_ne!(
            &scaled.codes as *const SymLeaf as usize,
            &scaled.scales as *const SymLeaf as usize
        );
    }
}
