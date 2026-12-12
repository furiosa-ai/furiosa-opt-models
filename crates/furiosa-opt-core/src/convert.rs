//! Typed boundary conversions between five-level [`Mapping`] placements over [`Transfer`].

use crate::{Context, Mapping, Method, Module, Op, Quant, Transfer, is_hbm, is_legal_convert};
use furiosa_opt_std::prelude::{
    Device, DeviceSend, DmTensor, Dma, HbmTensor, M, MaterializableScalar, Pair, Scalar,
    SwitchConfig, m, same_layout,
};
use std::marker::PhantomData;

/// Returns whether `From` and `To` share chip, cluster, and slice counts for on-chip Switch.
pub const fn is_legal_switch<From: Mapping, To: Mapping>() -> bool {
    is_legal_convert::<From, To>(Transfer::Switch)
        && !is_hbm::<From>()
        && !is_hbm::<To>()
        && From::Chip::SIZE == To::Chip::SIZE
        && From::Cluster::SIZE == To::Cluster::SIZE
        && From::Slice::SIZE == To::Slice::SIZE
}

fn dispatch_dm<From: Mapping, To: Mapping, D: Scalar, const TRANSFER: Transfer>(
    device: &mut Device,
    input: &DmTensor<D, From::Chip, From::Cluster, From::Slice, From::InSlice>,
) -> DmOf<D, To> {
    if const { matches!(TRANSFER, Transfer::Noop) } {
        assert!(
            same_layout::<
                m![{ From::Chip }, { From::Cluster }, { From::Slice }, {
                    From::InSlice
                }],
                m![{ To::Chip }, { To::Cluster }, { To::Slice }, {
                    To::InSlice
                }],
            >(),
            "Transfer::Noop requires identical physical DM layout"
        );
        input.to_dm::<To::Chip, To::Cluster, To::Slice, To::InSlice>(&mut device.tdma)
    } else if const { matches!(TRANSFER, Transfer::Switch) } {
        // Generic repartition has no SwitchConfig; explicit switch callers use Convert::switch.
        input.to_dm::<To::Chip, To::Cluster, To::Slice, To::InSlice>(&mut device.tdma)
    } else if const { matches!(TRANSFER, Transfer::Pdma) } {
        // DmTensor::to_dm exposes Dma::Tensor only; PDMA applies to HBM repack.
        input.to_dm::<To::Chip, To::Cluster, To::Slice, To::InSlice>(&mut device.tdma)
    } else {
        input.to_dm::<To::Chip, To::Cluster, To::Slice, To::InSlice>(&mut device.tdma)
    }
}

const fn same_transfer(a: Transfer, b: Transfer) -> bool {
    matches!(
        (a, b),
        (Transfer::Noop, Transfer::Noop)
            | (Transfer::Switch, Transfer::Switch)
            | (Transfer::Tdma, Transfer::Tdma)
            | (Transfer::Pdma, Transfer::Pdma)
            | (Transfer::Hbm, Transfer::Hbm)
    )
}

/// HBM tensor whose chip and layout levels come from [`Mapping`] `Map`.
pub type HbmOf<D, Map> = HbmTensor<D, <Map as Mapping>::Chip, <Map as Mapping>::InSlice>;

/// DM tensor whose chip, cluster, slice, and in-slice levels come from [`Mapping`] `Map`.
pub type DmOf<D, Map> = DmTensor<
    D,
    <Map as Mapping>::Chip,
    <Map as Mapping>::Cluster,
    <Map as Mapping>::Slice,
    <Map as Mapping>::InSlice,
>;

/// Owned or borrowed HBM tensor view used to infer scalar type `D` across marker conversions.
pub trait AsHbm<Chip: M, Element: M> {
    type Scalar: Scalar;

    fn as_hbm(&self) -> &HbmTensor<Self::Scalar, Chip, Element>;
}

impl<D: Scalar, Chip: M, Element: M> AsHbm<Chip, Element> for HbmTensor<D, Chip, Element> {
    type Scalar = D;

    fn as_hbm(&self) -> &HbmTensor<D, Chip, Element> {
        self
    }
}

impl<D: Scalar, Chip: M, Element: M> AsHbm<Chip, Element> for &HbmTensor<D, Chip, Element> {
    type Scalar = D;

    fn as_hbm(&self) -> &HbmTensor<D, Chip, Element> {
        self
    }
}

/// Owned or borrowed DM tensor view used to infer scalar type `D` across marker conversions.
pub trait AsDm<Chip: M, Cluster: M, Slice: M, Element: M> {
    type Scalar: Scalar;

    fn as_dm(&self) -> &DmTensor<Self::Scalar, Chip, Cluster, Slice, Element>;
}

impl<D: Scalar, Chip: M, Cluster: M, Slice: M, Element: M> AsDm<Chip, Cluster, Slice, Element>
    for DmTensor<D, Chip, Cluster, Slice, Element>
{
    type Scalar = D;

    fn as_dm(&self) -> &DmTensor<D, Chip, Cluster, Slice, Element> {
        self
    }
}

impl<D: Scalar, Chip: M, Cluster: M, Slice: M, Element: M> AsDm<Chip, Cluster, Slice, Element>
    for &DmTensor<D, Chip, Cluster, Slice, Element>
{
    type Scalar = D;

    fn as_dm(&self) -> &DmTensor<D, Chip, Cluster, Slice, Element> {
        self
    }
}

/// Typed boundary conversion from [`Mapping`] `From` into `To` over `TRANSFER`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend)]
pub struct Convert<From: Mapping, To: Mapping, const TRANSFER: Transfer>(PhantomData<(From, To)>);

impl<From: Mapping, To: Mapping, const TRANSFER: Transfer, I> !Op<I>
    for Convert<From, To, TRANSFER>
{
}

impl<From: Mapping, To: Mapping, const TRANSFER: Transfer> Convert<From, To, TRANSFER> {
    /// Constructs a zero-sized boundary conversion checked at compile time.
    pub const fn new() -> Self {
        const {
            assert!(
                is_legal_convert::<From, To>(TRANSFER),
                "illegal Mapping conversion for the selected Transfer"
            );
        }
        Self(PhantomData)
    }

    /// Returns whether converting `From` into `To` over `TRANSFER` satisfies boundary rules.
    pub const fn is_legal() -> bool {
        is_legal_convert::<From, To>(TRANSFER)
    }

    /// Passes an already-aligned value through with zero DMA under `Transfer::Noop`.
    #[inline(always)]
    pub fn noop<T>(input: T) -> T {
        const {
            assert!(
                is_legal_convert::<From, To>(TRANSFER) && matches!(TRANSFER, Transfer::Noop),
                "noop requires identical mappings and Transfer::Noop"
            );
        }
        input
    }

    /// Stages an HBM tensor in `From` into a DM tensor in `To` via TDMA.
    pub fn to_dm<I>(device: &mut Device, input: I) -> DmOf<I::Scalar, To>
    where
        From: Mapping<Chip = To::Chip>,
        I: AsHbm<From::Chip, From::InSlice>,
    {
        const {
            assert!(
                is_legal_convert::<From, To>(TRANSFER),
                "illegal Mapping conversion for HBM -> DM"
            );
            assert!(
                is_hbm::<From>() && matches!(TRANSFER, Transfer::Tdma),
                "HBM -> DM conversion requires an HBM source and Transfer::Tdma"
            );
        }
        input
            .as_hbm()
            .to_dm::<To::Cluster, To::Slice, To::InSlice>(&mut device.tdma)
    }

    /// Commits a DM tensor in `From` into an HBM tensor in `To` via TDMA.
    pub fn to_hbm<I>(device: &mut Device, input: I) -> HbmOf<I::Scalar, To>
    where
        From: Mapping<Chip = To::Chip>,
        I: AsDm<From::Chip, From::Cluster, From::Slice, From::InSlice>,
    {
        const {
            assert!(
                is_legal_convert::<From, To>(TRANSFER),
                "illegal Mapping conversion for DM -> HBM"
            );
            assert!(
                is_hbm::<To>() && matches!(TRANSFER, Transfer::Tdma),
                "DM -> HBM conversion requires an HBM destination and Transfer::Tdma"
            );
        }
        input.as_dm().to_hbm::<To::InSlice>(&mut device.tdma)
    }

    /// Repartitions a DM tensor from `From` into `To` via Noop, TDMA, Switch, or PDMA.
    pub fn repartition<I>(device: &mut Device, input: I) -> DmOf<I::Scalar, To>
    where
        I: AsDm<From::Chip, From::Cluster, From::Slice, From::InSlice>,
    {
        const {
            assert!(
                is_legal_convert::<From, To>(TRANSFER),
                "illegal Mapping conversion for DM -> DM"
            );
            assert!(
                matches!(
                    TRANSFER,
                    Transfer::Noop | Transfer::Tdma | Transfer::Switch | Transfer::Pdma
                ),
                "DM -> DM repartition requires Transfer::Noop, Transfer::Tdma, Transfer::Switch, or Transfer::Pdma"
            );
            if matches!(TRANSFER, Transfer::Switch) {
                assert!(
                    is_legal_switch::<From, To>(),
                    "Transfer::Switch requires matching non-HBM Chip, Cluster, and Slice counts"
                );
            }
        }
        dispatch_dm::<From, To, I::Scalar, TRANSFER>(device, input.as_dm())
    }

    /// Repartitions a DM tensor through the on-chip switch fabric on `device.sub`.
    pub fn switch<I, InTime, Packet, OutTime, CollectTime, FlitPacket, TrimPacket>(
        device: &mut Device,
        input: I,
        config: SwitchConfig,
    ) -> DmOf<I::Scalar, To>
    where
        From: Mapping<Chip = To::Chip, Cluster = To::Cluster>,
        I: AsDm<From::Chip, From::Cluster, From::Slice, From::InSlice>,
        I::Scalar: MaterializableScalar,
        InTime: M,
        Packet: M,
        OutTime: M,
        CollectTime: M,
        FlitPacket: M,
        TrimPacket: M,
    {
        const {
            assert!(
                matches!(TRANSFER, Transfer::Switch),
                "Convert::switch requires Transfer::Switch"
            );
            assert!(
                is_legal_switch::<From, To>(),
                "Transfer::Switch requires matching non-HBM Chip, Cluster, and Slice counts"
            );
        }
        device
            .sub
            .begin(input.as_dm().view())
            .fetch::<InTime, Packet>()
            .switch::<To::Slice, OutTime>(config)
            .collect::<CollectTime, FlitPacket>()
            .commit_trim::<TrimPacket>()
            .commit::<To::InSlice>()
    }

    /// Repacks an HBM tensor from `From` into `To` via TDMA (`Hbm`/`Tdma`) or PDMA (`Pdma`).
    pub fn repack<I>(device: &mut Device, input: I) -> HbmOf<I::Scalar, To>
    where
        From: Mapping<Chip = To::Chip>,
        I: AsHbm<From::Chip, From::InSlice>,
        I::Scalar: MaterializableScalar,
    {
        const {
            assert!(
                is_legal_convert::<From, To>(TRANSFER),
                "illegal Mapping conversion for HBM -> HBM"
            );
            assert!(
                is_hbm::<From>()
                    && is_hbm::<To>()
                    && matches!(TRANSFER, Transfer::Hbm | Transfer::Tdma | Transfer::Pdma),
                "HBM -> HBM repack requires HBM endpoints and Hbm, Tdma, or Pdma transfer"
            );
        }
        if const { matches!(TRANSFER, Transfer::Pdma) } {
            input
                .as_hbm()
                .to_hbm::<{ Dma::Pcie }, To::InSlice>(&mut device.pdma)
        } else {
            input
                .as_hbm()
                .to_hbm::<{ Dma::Tensor }, To::InSlice>(&mut device.tdma)
        }
    }
}

impl<From: Mapping, To: Mapping, const TRANSFER: Transfer> Default for Convert<From, To, TRANSFER> {
    fn default() -> Self {
        Self::new()
    }
}

/// Environment accepted by [`Convert`]: either plain `()` or a compatible [`Method`].
pub trait ConvertEnv {
    const CHECK_TRANSFER: Option<Transfer>;
}

impl ConvertEnv for () {
    const CHECK_TRANSFER: Option<Transfer> = None;
}

impl<const CTX: Context, const TR: Transfer, const Q: Quant> ConvertEnv for Method<CTX, TR, Q> {
    const CHECK_TRANSFER: Option<Transfer> = Some(TR);
}

const fn assert_convert_env<From: Mapping, To: Mapping, E: ConvertEnv, const TRANSFER: Transfer>() {
    assert!(is_legal_convert::<From, To>(TRANSFER));
    if let Some(tr) = E::CHECK_TRANSFER {
        assert!(
            matches!(tr, Transfer::Noop) || same_transfer(tr, TRANSFER),
            "Method Transfer conflicts with Convert Transfer"
        );
    }
}

impl<D: Scalar, C: M, E1: M, K2: M, S2: M, E2: M, E: ConvertEnv, const TRANSFER: Transfer>
    Module<HbmTensor<D, C, E1>, E, &mut ()>
    for Convert<HbmTensor<D, C, E1>, DmTensor<D, C, K2, S2, E2>, TRANSFER>
{
    type Output = DmTensor<D, C, K2, S2, E2>;

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: &mut (),
        input: HbmTensor<D, C, E1>,
    ) -> Self::Output {
        self.forward(device, env, state, &input)
    }
}

impl<D: Scalar, C: M, E1: M, K2: M, S2: M, E2: M, E: ConvertEnv, const TRANSFER: Transfer>
    Module<&HbmTensor<D, C, E1>, E, &mut ()>
    for Convert<HbmTensor<D, C, E1>, DmTensor<D, C, K2, S2, E2>, TRANSFER>
{
    type Output = DmTensor<D, C, K2, S2, E2>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &HbmTensor<D, C, E1>,
    ) -> Self::Output {
        const {
            assert_convert_env::<HbmTensor<D, C, E1>, DmTensor<D, C, K2, S2, E2>, E, TRANSFER>();
            assert!(
                matches!(TRANSFER, Transfer::Tdma),
                "HBM -> DM Convert requires Transfer::Tdma"
            );
        }
        input.to_dm::<K2, S2, E2>(&mut device.tdma)
    }
}

impl<D: Scalar, C: M, K1: M, S1: M, E1: M, E2: M, E: ConvertEnv, const TRANSFER: Transfer>
    Module<DmTensor<D, C, K1, S1, E1>, E, &mut ()>
    for Convert<DmTensor<D, C, K1, S1, E1>, HbmTensor<D, C, E2>, TRANSFER>
{
    type Output = HbmTensor<D, C, E2>;

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: &mut (),
        input: DmTensor<D, C, K1, S1, E1>,
    ) -> Self::Output {
        self.forward(device, env, state, &input)
    }
}

impl<D: Scalar, C: M, K1: M, S1: M, E1: M, E2: M, E: ConvertEnv, const TRANSFER: Transfer>
    Module<&DmTensor<D, C, K1, S1, E1>, E, &mut ()>
    for Convert<DmTensor<D, C, K1, S1, E1>, HbmTensor<D, C, E2>, TRANSFER>
{
    type Output = HbmTensor<D, C, E2>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &DmTensor<D, C, K1, S1, E1>,
    ) -> Self::Output {
        const {
            assert_convert_env::<DmTensor<D, C, K1, S1, E1>, HbmTensor<D, C, E2>, E, TRANSFER>();
            assert!(
                matches!(TRANSFER, Transfer::Tdma),
                "DM -> HBM Convert requires Transfer::Tdma"
            );
        }
        input.to_hbm::<E2>(&mut device.tdma)
    }
}

const fn assert_dm_convert<
    D: Scalar,
    C1: M,
    K1: M,
    S1: M,
    E1: M,
    C2: M,
    K2: M,
    S2: M,
    E2: M,
    E: ConvertEnv,
    const TRANSFER: Transfer,
>() {
    assert_convert_env::<DmTensor<D, C1, K1, S1, E1>, DmTensor<D, C2, K2, S2, E2>, E, TRANSFER>();
    assert!(
        matches!(
            TRANSFER,
            Transfer::Noop | Transfer::Tdma | Transfer::Switch | Transfer::Pdma
        ),
        "DM -> DM Convert requires Transfer::Noop, Transfer::Tdma, Transfer::Switch, or Transfer::Pdma"
    );
    if matches!(TRANSFER, Transfer::Switch) {
        assert!(
            is_legal_switch::<DmTensor<D, C1, K1, S1, E1>, DmTensor<D, C2, K2, S2, E2>>(),
            "Transfer::Switch requires matching non-HBM Chip, Cluster, and Slice counts"
        );
    }
}

impl<
    D: Scalar,
    C1: M,
    K1: M,
    S1: M,
    E1: M,
    C2: M,
    K2: M,
    S2: M,
    E2: M,
    E: ConvertEnv,
    const TRANSFER: Transfer,
> Module<DmTensor<D, C1, K1, S1, E1>, E, &mut ()>
    for Convert<DmTensor<D, C1, K1, S1, E1>, DmTensor<D, C2, K2, S2, E2>, TRANSFER>
{
    type Output = DmTensor<D, C2, K2, S2, E2>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: DmTensor<D, C1, K1, S1, E1>,
    ) -> Self::Output {
        const { assert_dm_convert::<D, C1, K1, S1, E1, C2, K2, S2, E2, E, TRANSFER>() }
        if const { matches!(TRANSFER, Transfer::Noop) } {
            assert!(
                same_layout::<m![{ C1 }, { K1 }, { S1 }, { E1 }], m![{ C2 }, { K2 }, { S2 }, { E2 }]>(
                ),
                "Transfer::Noop requires identical physical DM layout"
            );
            // SAFETY: identical wire layout was verified by same_layout above.
            unsafe { input.reshape::<C2, K2, S2, E2>() }
        } else {
            dispatch_dm::<DmTensor<D, C1, K1, S1, E1>, DmTensor<D, C2, K2, S2, E2>, D, TRANSFER>(
                device, &input,
            )
        }
    }
}

impl<
    D: Scalar,
    C1: M,
    K1: M,
    S1: M,
    E1: M,
    C2: M,
    K2: M,
    S2: M,
    E2: M,
    E: ConvertEnv,
    const TRANSFER: Transfer,
> Module<&DmTensor<D, C1, K1, S1, E1>, E, &mut ()>
    for Convert<DmTensor<D, C1, K1, S1, E1>, DmTensor<D, C2, K2, S2, E2>, TRANSFER>
{
    type Output = DmTensor<D, C2, K2, S2, E2>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &DmTensor<D, C1, K1, S1, E1>,
    ) -> Self::Output {
        const { assert_dm_convert::<D, C1, K1, S1, E1, C2, K2, S2, E2, E, TRANSFER>() }
        dispatch_dm::<DmTensor<D, C1, K1, S1, E1>, DmTensor<D, C2, K2, S2, E2>, D, TRANSFER>(
            device, input,
        )
    }
}

impl<D: MaterializableScalar, C: M, E1: M, E2: M, E: ConvertEnv, const TRANSFER: Transfer>
    Module<HbmTensor<D, C, E1>, E, &mut ()>
    for Convert<HbmTensor<D, C, E1>, HbmTensor<D, C, E2>, TRANSFER>
{
    type Output = HbmTensor<D, C, E2>;

    fn forward(
        &self,
        device: &mut Device,
        env: E,
        state: &mut (),
        input: HbmTensor<D, C, E1>,
    ) -> Self::Output {
        self.forward(device, env, state, &input)
    }
}

impl<D: MaterializableScalar, C: M, E1: M, E2: M, E: ConvertEnv, const TRANSFER: Transfer>
    Module<&HbmTensor<D, C, E1>, E, &mut ()>
    for Convert<HbmTensor<D, C, E1>, HbmTensor<D, C, E2>, TRANSFER>
{
    type Output = HbmTensor<D, C, E2>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &HbmTensor<D, C, E1>,
    ) -> Self::Output {
        const {
            assert_convert_env::<HbmTensor<D, C, E1>, HbmTensor<D, C, E2>, E, TRANSFER>();
            assert!(
                matches!(TRANSFER, Transfer::Hbm | Transfer::Tdma | Transfer::Pdma),
                "HBM -> HBM Convert requires Transfer::Hbm, Transfer::Tdma, or Transfer::Pdma"
            );
        }
        if const { matches!(TRANSFER, Transfer::Pdma) } {
            input.to_hbm::<{ Dma::Pcie }, E2>(&mut device.pdma)
        } else {
            input.to_hbm::<{ Dma::Tensor }, E2>(&mut device.tdma)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Convert, DmOf, HbmOf, is_legal_switch};
    use crate::prelude::*;
    use crate::{Context, Mapping, Method, Module, Transfer, is_legal_convert};
    use furiosa_opt_std::prelude::{HostTensor, SwitchConfig, Topology};
    use std::pin::pin;
    use std::task::{Context as TaskContext, Poll, Waker};

    axes![Rows = 8, Hidden = 512];

    type HbmRows = HbmTensor<bf16, m![1], m![Rows, Hidden]>;
    type HbmCols = HbmTensor<bf16, m![1], m![Hidden / 64, Rows, Hidden % 64]>;
    type DmSplit2 =
        DmTensor<bf16, m![1], m![Hidden / 256], m![Hidden % 256 / 16 # 64], m![Rows, Hidden % 16]>;
    type DmSplit4 =
        DmTensor<bf16, m![1], m![Hidden / 256], m![Hidden % 256 / 8 # 64], m![Rows, Hidden % 8]>;

    struct HbmMarker;
    impl Mapping for HbmMarker {
        type Sequence = m![1];
        type Chip = m![1];
        type Cluster = m![1];
        type Slice = m![1];
        type InSlice = m![Rows, Hidden];
    }

    struct DmMarkerA;
    impl Mapping for DmMarkerA {
        type Sequence = m![1];
        type Chip = m![1];
        type Cluster = m![Hidden / 256];
        type Slice = m![Hidden % 256 / 16 # 64];
        type InSlice = m![Rows, Hidden % 16];
    }

    struct DmMarkerB;
    impl Mapping for DmMarkerB {
        type Sequence = m![1];
        type Chip = m![1];
        type Cluster = m![Hidden / 256];
        type Slice = m![Hidden % 256 / 8 # 64];
        type InSlice = m![Rows, Hidden % 8];
    }

    fn poll_ready<F: IntoFuture>(fut: F) -> F::Output {
        match pin!(fut.into_future()).poll(&mut TaskContext::from_waker(Waker::noop())) {
            Poll::Ready(val) => val,
            Poll::Pending => panic!("CPU simulator transfer must complete immediately"),
        }
    }

    /// Concrete tensor Convert executes HBM -> DM -> DM -> HBM -> HBM transfers preserving exact bits.
    #[test]
    fn concrete_convert_executes_real_dma_roundtrip() {
        let mut device = Device::new(Topology { chips: 1, pes: 8 }).unwrap();
        let data: Vec<bf16> = (0..Rows::SIZE * Hidden::SIZE)
            .map(|i| bf16::from_f32((i % 251) as f32 * 0.125 - 15.0))
            .collect();
        let hbm: HbmRows = poll_ready(
            HostTensor::<bf16, m![Rows, Hidden]>::from_vec(data.clone()).to_hbm(&mut device.pdma),
        )
        .unwrap();

        let dm_a: DmSplit2 = Convert::<HbmRows, DmSplit2, { Transfer::Tdma }>::new().forward(
            &mut device,
            Method::<{ Context::Tdma }, { Transfer::Tdma }>,
            &mut (),
            &hbm,
        );
        let dm_b: DmSplit4 = Convert::<DmSplit2, DmSplit4, { Transfer::Switch }>::new().forward(
            &mut device,
            Method::<{ Context::Sub }, { Transfer::Switch }>,
            &mut (),
            &dm_a,
        );
        let back: HbmRows = Convert::<DmSplit4, HbmRows, { Transfer::Tdma }>::new().forward(
            &mut device,
            Method::<{ Context::Tdma }, { Transfer::Tdma }>,
            &mut (),
            dm_b,
        );
        let repacked: HbmCols = Convert::<HbmRows, HbmCols, { Transfer::Hbm }>::new().forward(
            &mut device,
            Method::<{ Context::Pdma }, { Transfer::Hbm }>,
            &mut (),
            &back,
        );
        let restored: HbmRows = Convert::<HbmCols, HbmRows, { Transfer::Pdma }>::new().forward(
            &mut device,
            Method::<{ Context::Pdma }, { Transfer::Pdma }>,
            &mut (),
            repacked,
        );

        let got = poll_ready(restored.to_host::<m![Rows, Hidden]>(&mut device.pdma))
            .unwrap()
            .into_vec();
        assert_eq!(got.len(), data.len());
        for (idx, (g, e)) in got.iter().zip(&data).enumerate() {
            assert_eq!(g.to_bits(), e.to_bits(), "mismatch at {idx}");
        }
    }

    /// Marker-struct Convert methods execute real HBM <-> DM <-> DM transfers without losing data.
    #[test]
    fn marker_convert_executes_real_dma_roundtrip() {
        let mut device = Device::new(Topology { chips: 1, pes: 8 }).unwrap();
        let data: Vec<bf16> = (0..Rows::SIZE * Hidden::SIZE)
            .map(|i| bf16::from_f32((i % 199) as f32 * 0.25 - 24.0))
            .collect();
        let hbm: HbmOf<bf16, HbmMarker> = poll_ready(
            HostTensor::<bf16, m![Rows, Hidden]>::from_vec(data.clone()).to_hbm(&mut device.pdma),
        )
        .unwrap();

        let dm_a: DmOf<bf16, DmMarkerA> =
            Convert::<HbmMarker, DmMarkerA, { Transfer::Tdma }>::to_dm(&mut device, &hbm);
        let dm_b: DmOf<bf16, DmMarkerB> =
            Convert::<DmMarkerA, DmMarkerB, { Transfer::Switch }>::repartition(&mut device, dm_a);
        let back: HbmOf<bf16, HbmMarker> =
            Convert::<DmMarkerB, HbmMarker, { Transfer::Tdma }>::to_hbm(&mut device, &dm_b);

        let got = poll_ready(back.to_host::<m![Rows, Hidden]>(&mut device.pdma))
            .unwrap()
            .into_vec();
        for (idx, (g, e)) in got.iter().zip(&data).enumerate() {
            assert_eq!(g.to_bits(), e.to_bits(), "mismatch at {idx}");
        }
    }

    /// `is_legal_switch` enforces intra-chip, intra-cluster, equal-slice DM endpoints alongside `is_legal_convert`.
    #[test]
    fn switch_legality_and_transfer_matrix() {
        type DmCluster1 =
            DmTensor<bf16, m![1], m![1], m![Hidden % 256 / 16 # 64], m![Rows, Hidden % 16]>;
        type DmSlice128 = DmTensor<
            bf16,
            m![1],
            m![Hidden / 256],
            m![Hidden % 256 / 16 # 128],
            m![Rows, Hidden % 16],
        >;
        type DmChip2 = DmTensor<
            bf16,
            m![2],
            m![Hidden / 256],
            m![Hidden % 256 / 16 # 64],
            m![Rows, Hidden % 16],
        >;

        assert!(is_legal_convert::<DmSplit2, DmSplit2>(Transfer::Noop));
        assert!(!is_legal_convert::<DmSplit2, DmSplit4>(Transfer::Noop));
        assert!(is_legal_convert::<DmSplit2, DmSplit4>(Transfer::Tdma));
        assert!(is_legal_convert::<DmSplit2, DmSplit4>(Transfer::Switch));
        assert!(is_legal_convert::<DmSplit2, DmSplit4>(Transfer::Pdma));

        assert!(is_legal_switch::<DmSplit2, DmSplit4>());
        assert!(is_legal_switch::<DmMarkerA, DmMarkerB>());
        assert!(!is_legal_switch::<DmSplit2, DmCluster1>());
        assert!(!is_legal_switch::<DmSplit2, DmSlice128>());
        assert!(!is_legal_switch::<DmSplit2, DmChip2>());
        assert!(!is_legal_switch::<HbmRows, DmSplit2>());
        assert!(!is_legal_switch::<DmSplit2, HbmRows>());

        assert!(is_legal_convert::<DmSplit2, DmChip2>(Transfer::Pdma));
        assert!(!is_legal_convert::<DmSplit2, DmChip2>(Transfer::Tdma));
        assert!(!is_legal_convert::<DmSplit2, DmChip2>(Transfer::Switch));
    }

    /// DM Convert dispatches Noop (owned zero-DMA reshape), Tdma, and Pdma preserving exact bits.
    #[test]
    fn dm_convert_dispatches_noop_tdma_and_pdma() {
        let mut device = Device::new(Topology { chips: 1, pes: 8 }).unwrap();
        let data: Vec<bf16> = (0..Rows::SIZE * Hidden::SIZE)
            .map(|i| bf16::from_f32((i % 173) as f32 * 0.125 - 10.0))
            .collect();
        let hbm: HbmRows = poll_ready(
            HostTensor::<bf16, m![Rows, Hidden]>::from_vec(data.clone()).to_hbm(&mut device.pdma),
        )
        .unwrap();

        let dm_a: DmSplit2 = Convert::<HbmRows, DmSplit2, { Transfer::Tdma }>::new().forward(
            &mut device,
            Method::<{ Context::Tdma }, { Transfer::Tdma }>,
            &mut (),
            &hbm,
        );
        let dm_noop: DmSplit2 = Convert::<DmSplit2, DmSplit2, { Transfer::Noop }>::new().forward(
            &mut device,
            Method::<{ Context::Sub }, { Transfer::Noop }>,
            &mut (),
            dm_a,
        );
        let dm_pass: DmSplit2 = Convert::<DmSplit2, DmSplit2, { Transfer::Noop }>::noop(dm_noop);
        let dm_tdma: DmSplit4 =
            Convert::<DmSplit2, DmSplit4, { Transfer::Tdma }>::repartition(&mut device, &dm_pass);
        let dm_pdma: DmSplit2 =
            Convert::<DmSplit4, DmSplit2, { Transfer::Pdma }>::repartition(&mut device, &dm_tdma);
        let back: HbmRows =
            Convert::<DmSplit2, HbmRows, { Transfer::Tdma }>::to_hbm(&mut device, &dm_pdma);

        let got = poll_ready(back.to_host::<m![Rows, Hidden]>(&mut device.pdma))
            .unwrap()
            .into_vec();
        for (idx, (g, e)) in got.iter().zip(&data).enumerate() {
            assert_eq!(g.to_bits(), e.to_bits(), "mismatch at {idx}");
        }
    }

    /// `Convert::switch` routes through `device.sub` switch fabric for real `SwitchConfig` broadcast.
    #[test]
    fn switch_executes_real_sub_switch_fabric() {
        axes![Group = 64, Copies = 4, Step = 4, Flit = 16];
        type SwIn = DmTensor<bf16, m![1], m![1 # 2], m![Group, 1 # 4], m![Step, Flit]>;
        type SwOut = DmTensor<bf16, m![1], m![1 # 2], m![Group, Copies], m![Step, Flit]>;

        let mut device = Device::new(Topology { chips: 1, pes: 8 }).unwrap();
        let data: Vec<bf16> = (0..Group::SIZE * Step::SIZE * Flit::SIZE)
            .map(|i| bf16::from_f32((i % 131) as f32 * 0.25 - 16.0))
            .collect();
        let hbm: HbmTensor<bf16, m![1], m![Group, Step, Flit]> = poll_ready(
            HostTensor::<bf16, m![Group, Step, Flit]>::from_vec(data.clone())
                .to_hbm(&mut device.pdma),
        )
        .unwrap();
        let dm_in: SwIn = hbm.to_dm(&mut device.tdma);
        let dm_out: SwOut = Convert::<SwIn, SwOut, { Transfer::Switch }>::switch::<
            _,
            m![Step],
            m![Flit],
            m![Step],
            m![Step],
            m![Flit],
            m![Flit],
        >(
            &mut device,
            &dm_in,
            SwitchConfig::CustomBroadcast { ring_size: 4 },
        );
        let back: HbmTensor<bf16, m![1], m![Group, Copies, Step, Flit]> =
            dm_out.to_hbm(&mut device.tdma);

        let got = poll_ready(back.to_host::<m![Group, Copies, Step, Flit]>(&mut device.pdma))
            .unwrap()
            .into_vec();
        let stride = Step::SIZE * Flit::SIZE;
        assert_eq!(got.len(), Group::SIZE * Copies::SIZE * stride);
        for g in 0..Group::SIZE {
            for c in 0..Copies::SIZE {
                for s in 0..stride {
                    let out_idx = (g * Copies::SIZE + c) * stride + s;
                    let src_idx = g * stride + s;
                    assert_eq!(got[out_idx].to_bits(), data[src_idx].to_bits());
                }
            }
        }
    }
}
