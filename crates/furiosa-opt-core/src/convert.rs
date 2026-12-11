//! Typed boundary conversions between five-level [`Mapping`] placements over [`Transfer`].

use crate::{Context, Mapping, Method, Module, Op, Quant, Transfer, is_hbm, is_legal_convert};
use furiosa_opt_std::prelude::{
    Device, DeviceSend, DmTensor, Dma, HbmTensor, M, MaterializableScalar, Scalar,
};
use std::marker::PhantomData;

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

    /// Repartitions a DM tensor from `From` into `To` via TDMA, Switch, or PDMA.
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
                matches!(TRANSFER, Transfer::Tdma | Transfer::Switch | Transfer::Pdma),
                "DM -> DM repartition requires Transfer::Tdma, Transfer::Switch, or Transfer::Pdma"
            );
        }
        input
            .as_dm()
            .to_dm::<To::Chip, To::Cluster, To::Slice, To::InSlice>(&mut device.tdma)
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

macro_rules! impl_convert_pair {
    (
        $from:ty => $to:ty,
        [$($gen:tt)*],
        check: |$tr:ident| $check:expr,
        run: |$device:ident, $input:ident| $body:expr
    ) => {
        impl<$($gen)*, const TRANSFER: Transfer, const CTX: Context, const TR: Transfer, const Q: Quant>
            Module<$from, Method<CTX, TR, Q>, &mut ()> for Convert<$from, $to, TRANSFER>
        {
            type Output = $to;

            fn forward(
                &self,
                $device: &mut Device,
                _: Method<CTX, TR, Q>,
                _: &mut (),
                $input: $from,
            ) -> Self::Output {
                const {
                    assert!(is_legal_convert::<$from, $to>(TRANSFER));
                    assert!(
                        matches!(TR, Transfer::Noop) || same_transfer(TR, TRANSFER),
                        "Method Transfer conflicts with Convert Transfer"
                    );
                    let $tr = TRANSFER;
                    $check;
                }
                let $input = &$input;
                $body
            }
        }

        impl<$($gen)*, const TRANSFER: Transfer, const CTX: Context, const TR: Transfer, const Q: Quant>
            Module<&$from, Method<CTX, TR, Q>, &mut ()> for Convert<$from, $to, TRANSFER>
        {
            type Output = $to;

            fn forward(
                &self,
                $device: &mut Device,
                _: Method<CTX, TR, Q>,
                _: &mut (),
                $input: &$from,
            ) -> Self::Output {
                const {
                    assert!(is_legal_convert::<$from, $to>(TRANSFER));
                    assert!(
                        matches!(TR, Transfer::Noop) || same_transfer(TR, TRANSFER),
                        "Method Transfer conflicts with Convert Transfer"
                    );
                    let $tr = TRANSFER;
                    $check;
                }
                $body
            }
        }

        impl<$($gen)*, const TRANSFER: Transfer> Module<$from, (), &mut ()>
            for Convert<$from, $to, TRANSFER>
        {
            type Output = $to;

            fn forward(&self, $device: &mut Device, _: (), _: &mut (), $input: $from) -> Self::Output {
                const {
                    assert!(is_legal_convert::<$from, $to>(TRANSFER));
                    let $tr = TRANSFER;
                    $check;
                }
                let $input = &$input;
                $body
            }
        }

        impl<$($gen)*, const TRANSFER: Transfer> Module<&$from, (), &mut ()>
            for Convert<$from, $to, TRANSFER>
        {
            type Output = $to;

            fn forward(&self, $device: &mut Device, _: (), _: &mut (), $input: &$from) -> Self::Output {
                const {
                    assert!(is_legal_convert::<$from, $to>(TRANSFER));
                    let $tr = TRANSFER;
                    $check;
                }
                $body
            }
        }
    };
}

// HBM -> DM via TDMA.
impl_convert_pair!(
    HbmTensor<D, C, E1> => DmTensor<D, C, K2, S2, E2>,
    [D: Scalar, C: M, E1: M, K2: M, S2: M, E2: M],
    check: |tr| assert!(
        matches!(tr, Transfer::Tdma),
        "HBM -> DM Convert requires Transfer::Tdma"
    ),
    run: |device, input| input.to_dm::<K2, S2, E2>(&mut device.tdma)
);

// DM -> HBM via TDMA.
impl_convert_pair!(
    DmTensor<D, C, K1, S1, E1> => HbmTensor<D, C, E2>,
    [D: Scalar, C: M, K1: M, S1: M, E1: M, E2: M],
    check: |tr| assert!(
        matches!(tr, Transfer::Tdma),
        "DM -> HBM Convert requires Transfer::Tdma"
    ),
    run: |device, input| input.to_hbm::<E2>(&mut device.tdma)
);

// DM -> DM via TDMA, Switch, or cross-chip PDMA.
impl_convert_pair!(
    DmTensor<D, C1, K1, S1, E1> => DmTensor<D, C2, K2, S2, E2>,
    [D: Scalar, C1: M, K1: M, S1: M, E1: M, C2: M, K2: M, S2: M, E2: M],
    check: |tr| assert!(
        matches!(tr, Transfer::Tdma | Transfer::Switch | Transfer::Pdma),
        "DM -> DM Convert requires Transfer::Tdma, Transfer::Switch, or Transfer::Pdma"
    ),
    run: |device, input| input.to_dm::<C2, K2, S2, E2>(&mut device.tdma)
);

// HBM -> HBM repack via Hbm/Tdma (TDMA) or Pdma (PDMA).
impl_convert_pair!(
    HbmTensor<D, C, E1> => HbmTensor<D, C, E2>,
    [D: MaterializableScalar, C: M, E1: M, E2: M],
    check: |tr| assert!(
        matches!(tr, Transfer::Hbm | Transfer::Tdma | Transfer::Pdma),
        "HBM -> HBM Convert requires Transfer::Hbm, Transfer::Tdma, or Transfer::Pdma"
    ),
    run: |device, input| if const { matches!(TRANSFER, Transfer::Pdma) } {
        input.to_hbm::<{ Dma::Pcie }, E2>(&mut device.pdma)
    } else {
        input.to_hbm::<{ Dma::Tensor }, E2>(&mut device.tdma)
    }
);

#[cfg(test)]
mod tests {
    use super::{Convert, DmOf, HbmOf};
    use crate::prelude::*;
    use crate::{Context, Mapping, Method, Module, Transfer};
    use furiosa_opt_std::prelude::{HostTensor, Topology};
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
}
