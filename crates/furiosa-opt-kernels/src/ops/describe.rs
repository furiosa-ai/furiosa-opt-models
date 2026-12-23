//! Structural reflection of execution methods and typed operation parameters for schedule quoting.

use furiosa_opt_std::prelude::{AxisName, SwitchConfig};
use serde::{Deserialize, Serialize};

use super::method::{Main, Sub, TensorUnit};
use crate::tensor::describe::{ScalarKind, TensorDesc, ValueType};
use crate::tensor::map::MappingSpec;
use crate::tensor::mapping::Reshape;
use crate::tensor::scaled::FormatKind;

/// Tensor unit target serialized on compute execution methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComputeUnit {
    Main,
    Sub,
}

/// Compile-time mapping from a sealed [`TensorUnit`] marker to its [`ComputeUnit`] tag.
pub trait UnitTag: TensorUnit {
    const UNIT: ComputeUnit;
}

impl UnitTag for Main {
    const UNIT: ComputeUnit = ComputeUnit::Main;
}

impl UnitTag for Sub {
    const UNIT: ComputeUnit = ComputeUnit::Sub;
}

/// Switch fabric routing configuration serialized on `Switch` methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum SwitchSpec {
    Forwarding,
    Broadcast01 {
        slice1: usize,
        slice0: usize,
        time0: usize,
    },
    Broadcast1 {
        slice1: usize,
        slice0: usize,
    },
    Transpose {
        slice1: usize,
        slice0: usize,
    },
    InterTranspose {
        slice1: usize,
        slice0: usize,
        time0: usize,
    },
    CustomBroadcast {
        ring_size: usize,
    },
    TransposedBroadcast1 {
        slice1: usize,
        slice0: usize,
    },
}

impl From<SwitchConfig> for SwitchSpec {
    fn from(cfg: SwitchConfig) -> Self {
        match cfg {
            SwitchConfig::Forwarding => Self::Forwarding,
            SwitchConfig::Broadcast01 {
                slice1,
                slice0,
                time0,
            } => Self::Broadcast01 {
                slice1,
                slice0,
                time0,
            },
            SwitchConfig::Broadcast1 { slice1, slice0 } => Self::Broadcast1 { slice1, slice0 },
            SwitchConfig::Transpose { slice1, slice0 } => Self::Transpose { slice1, slice0 },
            SwitchConfig::InterTranspose {
                slice1,
                slice0,
                time0,
            } => Self::InterTranspose {
                slice1,
                slice0,
                time0,
            },
            SwitchConfig::CustomBroadcast { ring_size } => Self::CustomBroadcast { ring_size },
            SwitchConfig::TransposedBroadcast1 { slice1, slice0 } => {
                Self::TransposedBroadcast1 { slice1, slice0 }
            }
        }
    }
}

/// Execution method ADT serialized on a quoted operation statement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum MethodSpec {
    Direct { tu: ComputeUnit },
    Switch { tu: ComputeUnit, switch: SwitchSpec },
    Tdma,
    Pdma,
    HbmMulticast,
    ClusterSwap,
}

/// Axis descriptor carried by [`Param::Axis`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AxisSpec {
    pub symbol: String,
    pub size: usize,
}

/// Typed compile-time operation parameter serialized on a quoted operation statement.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Param {
    Axis { axis: AxisSpec },
    Mapping { mapping: MappingSpec },
    Tensor { tensor: ValueType },
    Int { value: usize },
    Scalar { scalar: ScalarKind },
    Format { format: FormatKind },
}

impl Param {
    pub fn axis<A: AxisName>() -> Self {
        Self::Axis {
            axis: AxisSpec {
                symbol: A::NAME.as_str().to_owned(),
                size: A::SIZE,
            },
        }
    }
}

/// Metadata emitted by [`Describe`] for one quoted operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpDesc {
    pub op: &'static str,
    pub params: Vec<Param>,
    pub method: MethodSpec,
}

impl OpDesc {
    /// Builds a direct tensor-unit description appending `Dst` as its trailing tensor parameter.
    pub fn direct<Dst: TensorDesc, U: UnitTag>(op: &'static str, mut params: Vec<Param>) -> Self {
        params.push(Param::Tensor {
            tensor: Dst::describe(),
        });
        Self {
            op,
            params,
            method: MethodSpec::Direct { tu: U::UNIT },
        }
    }
}

/// Structural reflection of an operation for host-side schedule quoting.
pub trait Describe<Args> {
    fn describe(&self) -> OpDesc;
}

impl<Args, T: Describe<Args> + ?Sized> Describe<Args> for &T {
    fn describe(&self) -> OpDesc {
        (**self).describe()
    }
}

impl<Output: TensorDesc, A> Describe<A> for Reshape<Output> {
    fn describe(&self) -> OpDesc {
        OpDesc::direct::<Output, Main>("Reshape", Vec::new())
    }
}
