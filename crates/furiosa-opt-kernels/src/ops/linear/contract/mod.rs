//! Generic 2-operand contraction `Contract<Dst, Method>` over native BF16, `Fp8Block`, and
//! `Fp8Channel` across arbitrary 5-level mappings and `[Row, Out]` / `[Out, Row]` layouts.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

pub use batched::{
    SplitActWt, layout_valid as batched_layout_valid,
    layout_valid_packed as batched_layout_valid_packed, scales_valid as batched_scales_valid,
};
pub use layout::Packet;
pub use native::{INTER_SLICE_VRF_MAX, vrf_reduce_fits};

use crate::ops::describe::{ComputeUnit, Describe, MethodSpec, OpDesc, Param, SwitchSpec};
use crate::ops::method::{ContractMethod, Direct, Main, Switch};
use crate::ops::transfer::route::{SwitchOf, switch_config};
use crate::specialize::{TRF, VRF};
use crate::tensor::map::{AxisFactor, ConstMapping, SizeOf};
use crate::tensor::scaled::{Fp8Block, ScaleFormat, Scaled};

mod batched;
mod fp8_block;
mod fp8_channel;
mod layout;
mod native;

/// TRF ping-pong half-bank budget per slice (`32 KiB`).
pub const TRF_HALF: usize = TRF / 2;

/// Hardware DPE temporal accumulator capacity in elements per slice (`8 * InnerTime * Po <= 1024`).
pub const DPE_ACC_CAPACITY: usize = 1024;

/// Maximum per-pass width keeping VE intra-slice reduce accumulators within `acc_max_size = 8`.
pub const OUT_PASS_MAX: usize = 32;

/// VRF scale budget per contraction pass (`8 KiB - 1 KiB` register cache).
pub(super) const VRF_SCALE_LIMIT: usize = VRF - 1024;

/// DPE reduction chunk width in bytes (`64 B`).
pub(super) const DPE_CHUNK_BYTES: usize = 64;

/// Hardware DPE lane count per slice.
pub(super) const LANES: usize = 8;

/// TRF activation element layout exposing row, reduction, and optional split-K packet axes across
/// contiguous `[TrfRows, K]` and split-K `[K / Pk, TrfRows, K % Pk]` /
/// `[OuterRows, K / Pk, InnerRows, K % Pk]` forms.
pub trait ActTrfElem: ConstMapping + 'static {
    type TrfRows: ConstMapping + 'static;
    type InnerRows: ConstMapping + 'static;
    type K: AxisFactor + 'static;
    /// Reduction elements per packet (`0` when contiguous `[TrfRows, K]`, else `Pk`).
    const SPLIT_PK: usize;
    const VALID: () = ();
}

impl<TrfRows: ConstMapping + 'static, K: AxisFactor + 'static> ActTrfElem for Pair<TrfRows, K> {
    type TrfRows = TrfRows;
    type InnerRows = TrfRows;
    type K = K;
    const SPLIT_PK: usize = 0;
}

impl<
    TrfRows: ConstMapping + 'static,
    K: AxisFactor + 'static,
    Pk: Count + 'static,
    KLow: AxisFactor + 'static,
> ActTrfElem for Pair<Stride<K, Pk>, Pair<TrfRows, KLow>>
{
    type TrfRows = TrfRows;
    type InnerRows = TrfRows;
    type K = K;
    const SPLIT_PK: usize = Pk::SIZE;
    const VALID: () = assert!(
        K::MAP.split_tail(Pk::SIZE).1.eq(KLow::MAP),
        "split-K TRF element tail must equal K % Pk"
    );
}

impl<
    OuterRows: ConstMapping + 'static,
    InnerRows: ConstMapping + 'static,
    K: AxisFactor + 'static,
    Pk: Count + 'static,
    KLow: AxisFactor + 'static,
> ActTrfElem for Pair<OuterRows, Pair<Stride<K, Pk>, Pair<InnerRows, KLow>>>
{
    type TrfRows = Pair<OuterRows, InnerRows>;
    type InnerRows = InnerRows;
    type K = K;
    const SPLIT_PK: usize = Pk::SIZE;
    const VALID: () = assert!(
        K::MAP.split_tail(Pk::SIZE).1.eq(KLow::MAP),
        "split-K TRF element tail must equal K % Pk"
    );
}

/// DM weight element layout exposing output axis `Out`, reduction axis `K`, and optional `(Po, Pk)`
/// packet-packing across unpacked `[..., Out, K]` and packed `[Out / Po, K / Pk, Out % Po, K % Pk]`.
pub trait WeightDmElem: ConstMapping + 'static {
    type Out: ConstMapping + 'static;
    type K: AxisFactor + 'static;
    /// Packed output elements per DPE packet (`1` when unpacked, else `Po`).
    const PACKED_PO: usize;
    /// Packed reduction elements per DPE packet (`0` when unpacked, else `Pk`).
    const PACKED_PK: usize;
    const VALID: () = ();
}

impl<Out: ConstMapping + 'static, K: AxisFactor + 'static> WeightDmElem for Pair<Out, K> {
    type Out = Out;
    type K = K;
    const PACKED_PO: usize = 1;
    const PACKED_PK: usize = 0;
}

impl<A: ConstMapping + 'static, B: ConstMapping + 'static, K: AxisFactor + 'static> WeightDmElem
    for Pair<A, Pair<B, K>>
{
    type Out = Pair<A, B>;
    type K = K;
    const PACKED_PO: usize = 1;
    const PACKED_PK: usize = 0;
}

impl<
    OutOuter: ConstMapping + 'static,
    K: AxisFactor + 'static,
    Pk: Count + 'static,
    OutInner: ConstMapping + 'static,
    KLow: AxisFactor + 'static,
> WeightDmElem for Pair<OutOuter, Pair<Stride<K, Pk>, Pair<OutInner, KLow>>>
{
    type Out = Pair<OutOuter, OutInner>;
    type K = K;
    const PACKED_PO: usize = OutInner::SIZE;
    const PACKED_PK: usize = Pk::SIZE;
    const VALID: () = assert!(
        K::MAP.split_tail(Pk::SIZE).1.eq(KLow::MAP),
        "packet-packed weight DM element tail must equal K % Pk"
    );
}

/// Output scalar supported by [`Contract`] (`f32` keeps full accumulator precision; `bf16` rounds
/// once at commit).
pub trait ContractScalar: MaterializableScalar {
    /// Maximum inner time extent that fits a single-flit fused transpose (`32B / (8 * sizeof)`).
    const FUSED_MAX_INNER: usize;

    fn commit_owned<'l, P, Chips, Cluster, Slice, Time, Pkt, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Elem>
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        Time: M,
        Pkt: M,
        Elem: M;

    fn commit_view<'l, P, Chips, Cluster, Slice, DstSlice, Time, Pkt, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
        dst: DmTensorViewMut<'l, Self, Chips, Cluster, DstSlice, Elem>,
    ) where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        DstSlice: M,
        Time: M,
        Pkt: M,
        Elem: M;

    fn commit_transposed<'l, P, Chips, Cluster, Slice, DstSlice, Time, Pkt, Outer, Inner, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
        dst: DmTensorViewMut<'l, Self, Chips, Cluster, DstSlice, Elem>,
    ) where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        DstSlice: M,
        Time: M,
        Pkt: M,
        Outer: M,
        Inner: M,
        Elem: M;

    fn transpose_dm<Chips, Cluster, Slice, Outer, Inner, Pkt, SrcElem, DstElem>(
        device: &mut Device,
        src: DmTensorView<'_, Self, Chips, Cluster, Slice, SrcElem>,
        dst: DmTensorViewMut<'_, Self, Chips, Cluster, Slice, DstElem>,
    ) where
        Chips: M,
        Cluster: M,
        Slice: M,
        Outer: M,
        Inner: M,
        Pkt: M,
        SrcElem: M,
        DstElem: M;
}

impl ContractScalar for f32 {
    const FUSED_MAX_INNER: usize = 1;

    fn commit_owned<'l, P, Chips, Cluster, Slice, Time, Pkt, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Elem>
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        Time: M,
        Pkt: M,
        Elem: M,
    {
        stream.commit_trim::<Pkt>().commit()
    }

    fn commit_view<'l, P, Chips, Cluster, Slice, DstSlice, Time, Pkt, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
        dst: DmTensorViewMut<'l, Self, Chips, Cluster, DstSlice, Elem>,
    ) where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        DstSlice: M,
        Time: M,
        Pkt: M,
        Elem: M,
    {
        stream.commit_trim::<Pkt>().commit_view(dst);
    }

    fn commit_transposed<'l, P, Chips, Cluster, Slice, DstSlice, Time, Pkt, Outer, Inner, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
        dst: DmTensorViewMut<'l, Self, Chips, Cluster, DstSlice, Elem>,
    ) where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        DstSlice: M,
        Time: M,
        Pkt: M,
        Outer: M,
        Inner: M,
        Elem: M,
    {
        stream
            .transpose::<m![{ Outer } / 2, { Inner }, { Pkt }], m![{ Outer } % 2 # 8]>()
            .commit_trim::<m![{ Outer } % 2]>()
            .commit_view(dst);
    }

    fn transpose_dm<Chips, Cluster, Slice, Outer, Inner, Pkt, SrcElem, DstElem>(
        device: &mut Device,
        src: DmTensorView<'_, Self, Chips, Cluster, Slice, SrcElem>,
        dst: DmTensorViewMut<'_, Self, Chips, Cluster, Slice, DstElem>,
    ) where
        Chips: M,
        Cluster: M,
        Slice: M,
        Outer: M,
        Inner: M,
        Pkt: M,
        SrcElem: M,
        DstElem: M,
    {
        device
            .main
            .begin(src)
            .fetch::<m![{ Inner }, { Outer }], Pkt>()
            .collect::<m![{ Inner }, { Outer }], Pkt>()
            .transpose::<m![{ Inner }, { Outer } / 2, { Pkt }], m![{ Outer } % 2 # 8]>()
            .commit_trim::<m![{ Outer } % 2]>()
            .commit_view(dst);
    }
}

impl ContractScalar for bf16 {
    const FUSED_MAX_INNER: usize = 2;

    fn commit_owned<'l, P, Chips, Cluster, Slice, Time, Pkt, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
    ) -> DmTensor<Self, Chips, Cluster, Slice, Elem>
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        Time: M,
        Pkt: M,
        Elem: M,
    {
        stream
            .cast::<bf16, m![{ Pkt } # 16]>()
            .commit_trim::<Pkt>()
            .commit()
    }

    fn commit_view<'l, P, Chips, Cluster, Slice, DstSlice, Time, Pkt, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
        dst: DmTensorViewMut<'l, Self, Chips, Cluster, DstSlice, Elem>,
    ) where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        DstSlice: M,
        Time: M,
        Pkt: M,
        Elem: M,
    {
        stream
            .cast::<bf16, m![{ Pkt } # 16]>()
            .commit_trim::<Pkt>()
            .commit_view(dst);
    }

    fn commit_transposed<'l, P, Chips, Cluster, Slice, DstSlice, Time, Pkt, Outer, Inner, Elem>(
        stream: TuTensor<'l, { Tu::Main }, P, f32, Chips, Cluster, Slice, Time, Pkt>,
        dst: DmTensorViewMut<'l, Self, Chips, Cluster, DstSlice, Elem>,
    ) where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Chips: M,
        Cluster: M,
        Slice: M,
        DstSlice: M,
        Time: M,
        Pkt: M,
        Outer: M,
        Inner: M,
        Elem: M,
    {
        stream
            .cast::<bf16, m![{ Pkt } # 16]>()
            .transpose::<m![{ Outer } / 4, { Inner }, { Pkt }], m![{ Outer } % 4 # 16]>()
            .commit_trim::<m![{ Outer } % 4]>()
            .commit_view(dst);
    }

    fn transpose_dm<Chips, Cluster, Slice, Outer, Inner, Pkt, SrcElem, DstElem>(
        device: &mut Device,
        src: DmTensorView<'_, Self, Chips, Cluster, Slice, SrcElem>,
        dst: DmTensorViewMut<'_, Self, Chips, Cluster, Slice, DstElem>,
    ) where
        Chips: M,
        Cluster: M,
        Slice: M,
        Outer: M,
        Inner: M,
        Pkt: M,
        SrcElem: M,
        DstElem: M,
    {
        device
            .main
            .begin(src)
            .fetch::<m![{ Inner }, { Outer }], Pkt>()
            .collect::<m![{ Inner }, { Outer }], m![{ Pkt } # 16]>()
            .transpose::<m![{ Inner }, { Outer } / 4, { Pkt }], m![{ Outer } % 4 # 16]>()
            .commit_trim::<m![{ Outer } % 4]>()
            .commit_view(dst);
    }
}

/// Generic 2-operand contraction operator writing destination `Dst` under sealed `Method`.
///
/// Only `Direct<Main>` and `Switch<Main>` implement [`ContractMethod`]:
///
/// ```compile_fail,E0277
/// use furiosa_opt_kernels::ops::linear::contract::Contract;
/// use furiosa_opt_kernels::ops::method::Tdma;
/// let _ = Contract::<(), Tdma>::new();
/// ```
///
/// ```compile_fail,E0277
/// use furiosa_opt_kernels::ops::linear::contract::Contract;
/// use furiosa_opt_kernels::ops::method::{Direct, Sub};
/// let _ = Contract::<(), Direct<Sub>>::new();
/// ```
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Contract<Dst, Method: ContractMethod>(PhantomData<fn() -> (Dst, Method)>);

impl<Dst, Method: ContractMethod> Contract<Dst, Method> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<Dst, Args> Describe<Args> for Contract<Dst, Direct<Main>> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Contract",
            params: Vec::new(),
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

impl<Dst, F: ScaleFormat, Args> Describe<Args> for Contract<Dst, Direct<Main, F>> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Contract",
            params: vec![Param::Format { format: F::KIND }],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

impl<Dst, Args> Describe<Args> for Contract<Dst, Switch<Main>>
where
    Self: SwitchOf<Args>,
{
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Contract",
            params: Vec::new(),
            method: MethodSpec::Switch {
                tu: ComputeUnit::Main,
                switch: Self::switch_spec(),
            },
        }
    }
}

impl<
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
        &DmTensor<f8e4m3, X, C, SrcS, Pair<LocalRows, K>>,
        &VrfTensor<f32, X, C, DstS, ActSc>,
        &TrfTensor<f8e4m3, X, C, S, L, Pair<TrfOut, K>>,
        &VrfTensor<f32, X, C, DstS, WtSc>,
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
        &Scaled<DmTensor<f8e4m3, X, C, SrcS, ActE>, VrfTensor<f32, X, C, S, ActSc>, Fp8Block>,
        &Scaled<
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
        &Scaled<
            DmTensor<f8e4m3, X, ActC, SrcS, Pair<Stride<Symbol<Rows>, Split>, K>>,
            DmTensor<f32, X, ActC, SrcS, RawSc>,
            Fp8Block,
        >,
        &VrfTensor<f32, X, C, S, ActSc>,
        &Scaled<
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
        &Scaled<
            DmTensor<f8e4m3, X, ActC, SrcS, Pair<Stride<Symbol<Rows>, Split>, K>>,
            DmTensor<f32, X, ActC, SrcS, RawSc>,
            Fp8Block,
        >,
        &Scaled<
            TrfTensor<f8e4m3, X, C, S, L, Pair<TrfOut, K>>,
            VrfTensor<f32, X, C, S, WtSc>,
            Fp8Block,
        >,
        &VrfTensor<f32, X, ActScC, ActScS, ActScA>,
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
