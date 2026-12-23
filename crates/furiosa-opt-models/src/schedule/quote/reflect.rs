//! Structural reflection of `src/ops/` execution methods and typed op parameters for `Quote`.

use furiosa_opt_std::prelude::*;
use serde::{Deserialize, Serialize};

use super::value::{MappingSpec, ScalarKind, ScalarTag, ScaleFormatKind, ToMapping, ValueType};
use crate::ops::attention::full::paged;
use crate::ops::index::scatter::Scatter;
use crate::ops::linear::contract::Contract;
use crate::ops::method::{
    AllGather, ChipSlice, ClusterSwap, Direct, HbmMulticast, Main, Pdma, Sub, Switch, Tdma,
    TensorUnit,
};
use crate::ops::normalization::RmsNorm;
use crate::ops::normalization::rms_norm::Normalize;
use crate::ops::pointwise::{SwiGlu, add::Add};
use crate::ops::rotary::Rotary;
use crate::ops::scaled::{Fp8Block, ScaleFormat, Scaled};
use crate::ops::transfer::{
    AxisFactor, ConstMapping, QuantCodes, SizeOf, Transfer, route, switch_config,
};
use crate::tensor::mapping::Packet;

/// Tensor unit target serialized on compute execution methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComputeUnit {
    Main,
    Sub,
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

/// Execution method ADT serialized on `Stmt::Op`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum ExecMethodSpec {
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

/// Typed compile-time op parameter serialized on `Stmt::Op`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Param {
    Axis { axis: AxisSpec },
    Mapping { mapping: MappingSpec },
    Tensor { tensor: ValueType },
    Int { value: usize },
    Scalar { scalar: ScalarKind },
    Format { format: ScaleFormatKind },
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

/// Metadata emitted by [`DescribeOp`] for one `Stmt::Op`.
#[derive(Clone, Debug)]
pub struct OpDesc {
    pub op: &'static str,
    pub params: Vec<Param>,
    pub method: ExecMethodSpec,
}

pub trait UnitTag: TensorUnit {
    const UNIT: ComputeUnit;
}
impl UnitTag for Main {
    const UNIT: ComputeUnit = ComputeUnit::Main;
}
impl UnitTag for Sub {
    const UNIT: ComputeUnit = ComputeUnit::Sub;
}

pub(super) fn direct_desc<Dst: super::TensorDesc, U: UnitTag>(
    op: &'static str,
    mut params: Vec<Param>,
) -> OpDesc {
    params.push(Param::Tensor {
        tensor: Dst::describe(),
    });
    OpDesc {
        op,
        params,
        method: ExecMethodSpec::Direct { tu: U::UNIT },
    }
}

pub trait DescribeOp<Args> {
    fn describe(&self) -> OpDesc;
}

pub trait SwitchOf<Args> {
    fn switch_spec() -> SwitchSpec;
}

impl<Dst, U: UnitTag, A> DescribeOp<A> for Transfer<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Transfer",
            params: Vec::new(),
            method: ExecMethodSpec::Direct { tu: U::UNIT },
        }
    }
}
impl<Dst, A> DescribeOp<A> for Transfer<Dst, Tdma> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Transfer",
            params: Vec::new(),
            method: ExecMethodSpec::Tdma,
        }
    }
}
impl<Dst, A> DescribeOp<A> for Transfer<Dst, Pdma> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Transfer",
            params: Vec::new(),
            method: ExecMethodSpec::Pdma,
        }
    }
}
impl<Dst, A> DescribeOp<A> for Transfer<Dst, HbmMulticast> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Transfer",
            params: Vec::new(),
            method: ExecMethodSpec::HbmMulticast,
        }
    }
}
impl<Dst, A> DescribeOp<A> for Transfer<Dst, ClusterSwap> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Transfer",
            params: Vec::new(),
            method: ExecMethodSpec::ClusterSwap,
        }
    }
}
impl<Dst, A> DescribeOp<A> for Transfer<Dst, ChipSlice> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Transfer",
            params: Vec::new(),
            method: ExecMethodSpec::Tdma,
        }
    }
}
impl<Dst, A> DescribeOp<A> for Transfer<Dst, AllGather> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Transfer",
            params: Vec::new(),
            method: ExecMethodSpec::Tdma,
        }
    }
}
impl<U: UnitTag, Dst, A> DescribeOp<A> for Transfer<Dst, Switch<U>>
where
    Self: SwitchOf<A>,
{
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Transfer",
            params: Vec::new(),
            method: ExecMethodSpec::Switch {
                tu: U::UNIT,
                switch: Self::switch_spec(),
            },
        }
    }
}

impl<
    'a,
    D: MaterializableScalar,
    X: M,
    C: M,
    SrcS: ConstMapping,
    SrcE: ConstMapping,
    DstS: ConstMapping,
    DstE: ConstMapping,
    U: TensorUnit,
> SwitchOf<&'a DmTensor<D, X, C, SrcS, SrcE>>
    for Transfer<DmTensor<D, X, C, DstS, DstE>, Switch<U>>
{
    fn switch_spec() -> SwitchSpec {
        route::<SrcS, SrcE, DstS, DstE, Symbol<Packet<D>>>().into()
    }
}
impl<
    'a,
    D: MaterializableScalar,
    X: M,
    SrcC: M,
    DstC: M,
    SrcS: ConstMapping,
    SrcE: ConstMapping,
    DstS: ConstMapping,
    DstE: ConstMapping,
    U: TensorUnit,
> SwitchOf<&'a DmTensor<D, X, SrcC, SrcS, SrcE>>
    for Transfer<VrfTensor<D, X, DstC, DstS, DstE>, Switch<U>>
{
    fn switch_spec() -> SwitchSpec {
        route::<SrcS, SrcE, DstS, DstE, Symbol<Packet<D>>>().into()
    }
}
impl<
    'a,
    SrcC,
    D: MaterializableScalar,
    X: M,
    InC: M,
    DstC: M,
    SrcS: ConstMapping,
    SrcE: ConstMapping,
    DstS: ConstMapping,
    DstE: ConstMapping,
    F: ScaleFormat,
    U: TensorUnit,
> SwitchOf<&'a Scaled<SrcC, DmTensor<D, X, InC, SrcS, SrcE>, F>>
    for Transfer<VrfTensor<D, X, DstC, DstS, DstE>, Switch<U>>
{
    fn switch_spec() -> SwitchSpec {
        route::<SrcS, SrcE, DstS, DstE, Symbol<Packet<D>>>().into()
    }
}
impl<
    'a,
    D: MaterializableScalar,
    X: M,
    C: M,
    SrcS: ConstMapping,
    SrcE: ConstMapping,
    DstS: ConstMapping,
    L: ConstMapping,
    DstE: ConstMapping,
    U: TensorUnit,
> SwitchOf<&'a DmTensor<D, X, C, SrcS, SrcE>>
    for Transfer<TrfTensor<D, X, C, DstS, L, DstE>, Switch<U>>
{
    fn switch_spec() -> SwitchSpec {
        switch_config::<
            SrcS,
            m![{ SrcE } / ({ Symbol<Packet<D>> })],
            DstS,
            m![{ L }, { DstE } / ({ Symbol<Packet<D>> })],
        >()
        .into()
    }
}
impl<'a, SrcC, SrcS, DstC, DstS, F: ScaleFormat, U: TensorUnit> SwitchOf<&'a Scaled<SrcC, SrcS, F>>
    for Transfer<Scaled<DstC, DstS, F>, Switch<U>>
where
    Transfer<DstC, Switch<U>>: SwitchOf<&'a SrcC>,
{
    fn switch_spec() -> SwitchSpec {
        <Transfer<DstC, Switch<U>> as SwitchOf<&'a SrcC>>::switch_spec()
    }
}
impl<
    'a,
    X: M,
    C: M,
    SrcS: ConstMapping,
    SrcE: ConstMapping,
    DstS: ConstMapping,
    CodesE: QuantCodes,
    ScaleE: M,
    F: ScaleFormat,
> SwitchOf<&'a DmTensor<bf16, X, C, SrcS, SrcE>>
    for Transfer<
        Scaled<DmTensor<f8e4m3, X, C, DstS, CodesE>, DmTensor<f32, X, C, DstS, ScaleE>, F>,
        Switch<Main>,
    >
{
    fn switch_spec() -> SwitchSpec {
        route::<SrcS, SrcE, DstS, m![{ CodesE::Rows }, { CodesE::K }], Symbol<Packet<bf16>>>()
            .into()
    }
}

impl<Dst, A> DescribeOp<A> for Contract<Dst, Direct<Main>> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Contract",
            params: Vec::new(),
            method: ExecMethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}
impl<Dst, F: ScaleFormat, A> DescribeOp<A> for Contract<Dst, Direct<Main, F>> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Contract",
            params: vec![Param::Format { format: F::KIND }],
            method: ExecMethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}
impl<Dst, A> DescribeOp<A> for Contract<Dst, Switch<Main>>
where
    Self: SwitchOf<A>,
{
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Contract",
            params: Vec::new(),
            method: ExecMethodSpec::Switch {
                tu: ComputeUnit::Main,
                switch: Self::switch_spec(),
            },
        }
    }
}
impl<
    'a,
    'b,
    'c,
    'd,
    DstD: Scalar,
    X: M,
    C: M,
    SrcS: ConstMapping,
    S: ConstMapping,
    DstS: M,
    LocalRows: ConstMapping + 'static,
    MovedRows: ConstMapping + 'static,
    DstOut: ConstMapping + 'static,
    ActSc: M,
    L: M,
    TrfOut: M,
    K: AxisFactor + 'static,
    WtSc: M,
>
    SwitchOf<(
        &'a DmTensor<f8e4m3, X, C, SrcS, Pair<LocalRows, K>>,
        &'b VrfTensor<f32, X, C, DstS, ActSc>,
        &'c TrfTensor<f8e4m3, X, C, S, L, Pair<TrfOut, K>>,
        &'d VrfTensor<f32, X, C, DstS, WtSc>,
    )>
    for Contract<DmTensor<DstD, X, C, DstS, Pair<LocalRows, Pair<MovedRows, DstOut>>>, Switch<Main>>
{
    fn switch_spec() -> SwitchSpec {
        switch_config::<
            SrcS,
            m![{ LocalRows }, { K } / 64],
            S,
            m![{ LocalRows }, { K } / 64, { MovedRows }],
        >()
        .into()
    }
}
impl<
    'a,
    'b,
    DstD: Scalar,
    X: M,
    C: M,
    SrcS: ConstMapping,
    S: ConstMapping,
    DstS: M,
    ActE: ConstMapping + 'static,
    ActSc: M,
    L: M,
    TrfOut: M,
    K: AxisFactor + 'static,
    WtSc: M,
    D0: ConstMapping + 'static,
    D1: ConstMapping + 'static,
    D2: ConstMapping + 'static,
>
    SwitchOf<(
        &'a Scaled<DmTensor<f8e4m3, X, C, SrcS, ActE>, VrfTensor<f32, X, C, S, ActSc>, Fp8Block>,
        &'b Scaled<
            TrfTensor<f8e4m3, X, C, S, L, Pair<TrfOut, K>>,
            VrfTensor<f32, X, C, S, WtSc>,
            Fp8Block,
        >,
    )> for Contract<DmTensor<DstD, X, C, DstS, Pair<D0, Pair<D1, D2>>>, Switch<Main>>
{
    fn switch_spec() -> SwitchSpec {
        type LocalRows<A, K> = m![{ A } / ({ Symbol<SizeOf<K>> })];
        if const { D0::MAP.eq(LocalRows::<ActE, K>::MAP) } {
            switch_config::<
                SrcS,
                m![{ LocalRows<ActE, K> }, { K } / 64],
                S,
                m![{ LocalRows<ActE, K> }, { K } / 64, { D1 }],
            >()
            .into()
        } else {
            switch_config::<
                SrcS,
                m![{ LocalRows<ActE, K> }, { K } / 64],
                S,
                m![{ LocalRows<ActE, K> }, { K } / 64, { D2 }],
            >()
            .into()
        }
    }
}
impl<
    'a,
    'b,
    'c,
    DstD: Scalar,
    X: M,
    ActC: M,
    C: M,
    DstC: M,
    SrcS: ConstMapping,
    S: ConstMapping,
    DstS: M,
    Rows: AxisName,
    Split: Count + 'static,
    DstRows: M,
    RawSc: M,
    ActSc: M,
    L: M,
    TrfOut: M,
    K: AxisFactor + 'static,
    WtSc: M,
    Out: ConstMapping + 'static,
>
    SwitchOf<(
        &'a Scaled<
            DmTensor<f8e4m3, X, ActC, SrcS, Pair<Stride<Symbol<Rows>, Split>, K>>,
            DmTensor<f32, X, ActC, SrcS, RawSc>,
            Fp8Block,
        >,
        &'b VrfTensor<f32, X, C, S, ActSc>,
        &'c Scaled<
            TrfTensor<f8e4m3, X, C, S, L, Pair<TrfOut, K>>,
            VrfTensor<f32, X, C, S, WtSc>,
            Fp8Block,
        >,
    )> for Contract<DmTensor<DstD, X, DstC, DstS, Pair<DstRows, Out>>, Switch<Main>>
{
    fn switch_spec() -> SwitchSpec {
        switch_config::<
            SrcS,
            m![Rows / ({ Split }), { K } / 64],
            S,
            m![Rows / ({ Split }), { K } / 64, Rows % ({ Split })],
        >()
        .into()
    }
}
impl<
    'a,
    'b,
    'c,
    DstD: Scalar,
    X: M,
    ActC: M,
    C: M,
    DstC: M,
    SrcS: ConstMapping,
    S: ConstMapping,
    DstS: M,
    Rows: AxisName,
    Split: Count + 'static,
    DstRows: M,
    RawSc: M,
    L: M,
    TrfOut: M,
    K: AxisFactor + 'static,
    WtSc: M,
    ActScC: M,
    ActScS: M,
    ActScA: M,
    Out: ConstMapping + 'static,
>
    SwitchOf<(
        &'a Scaled<
            DmTensor<f8e4m3, X, ActC, SrcS, Pair<Stride<Symbol<Rows>, Split>, K>>,
            DmTensor<f32, X, ActC, SrcS, RawSc>,
            Fp8Block,
        >,
        &'b Scaled<
            TrfTensor<f8e4m3, X, C, S, L, Pair<TrfOut, K>>,
            VrfTensor<f32, X, C, S, WtSc>,
            Fp8Block,
        >,
        &'c VrfTensor<f32, X, ActScC, ActScS, ActScA>,
    )> for Contract<DmTensor<DstD, X, DstC, DstS, Pair<DstRows, Out>>, Switch<Main>>
{
    fn switch_spec() -> SwitchSpec {
        switch_config::<
            SrcS,
            m![Rows / ({ Split }), { K } / 64],
            S,
            m![Rows / ({ Split }), { K } / 64, Rows % ({ Split })],
        >()
        .into()
    }
}

impl<W: AxisName, const EPS: usize, X: M, P, A> DescribeOp<A> for RmsNorm<W, EPS, X, P> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "RmsNorm",
            params: vec![Param::axis::<W>(), Param::Int { value: EPS }],
            method: ExecMethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}
impl<W: AxisName, const EPS: usize, U: UnitTag, A> DescribeOp<A> for Normalize<W, EPS, Direct<U>> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Normalize",
            params: vec![Param::axis::<W>(), Param::Int { value: EPS }],
            method: ExecMethodSpec::Direct { tu: U::UNIT },
        }
    }
}
impl<U: UnitTag, A> DescribeOp<A> for SwiGlu<Direct<U>> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "SwiGlu",
            params: Vec::new(),
            method: ExecMethodSpec::Direct { tu: U::UNIT },
        }
    }
}
impl<Dst: super::TensorDesc, A> DescribeOp<A> for crate::ops::pointwise::add::Zero<Dst> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Zero",
            params: vec![Param::Tensor {
                tensor: Dst::describe(),
            }],
            method: ExecMethodSpec::Direct {
                tu: ComputeUnit::Sub,
            },
        }
    }
}
impl<U: UnitTag, A> DescribeOp<A> for Add<Direct<U>> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Add",
            params: Vec::new(),
            method: ExecMethodSpec::Direct { tu: U::UNIT },
        }
    }
}
impl<H: AxisName, R: AxisName, D: ScalarTag, X: ToMapping, A> DescribeOp<A> for Rotary<H, R, D, X> {
    fn describe(&self) -> OpDesc {
        let mut params = vec![Param::axis::<H>(), Param::axis::<R>()];
        if X::SIZE > 1 {
            params.push(Param::Scalar { scalar: D::TAG });
            params.push(Param::Mapping {
                mapping: X::mapping(),
            });
        } else if D::TAG != ScalarKind::Bf16 {
            params.push(Param::Scalar { scalar: D::TAG });
        }
        OpDesc {
            op: "Rotary",
            params,
            method: ExecMethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}
impl<A> DescribeOp<A> for Scatter {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Scatter",
            params: Vec::new(),
            method: ExecMethodSpec::Tdma,
        }
    }
}
impl<Heads: AxisName, Groups: AxisName, Head: AxisName, const SCALE: usize, A> DescribeOp<A>
    for paged::PagedAttend<Heads, Groups, Head, SCALE>
{
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "PagedAttend",
            params: vec![
                Param::axis::<Heads>(),
                Param::axis::<Groups>(),
                Param::axis::<Head>(),
                Param::Int { value: SCALE },
            ],
            method: ExecMethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}
