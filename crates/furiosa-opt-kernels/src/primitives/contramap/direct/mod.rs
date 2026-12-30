//! [`Transport::Direct`]: a pass whose values stay in their slice, into data memory or vector
//! registers, here, or into contraction registers, in `registers`.

use furiosa_opt_std::prelude::*;

use super::Contramap;
use crate::primitives::Command;
use crate::primitives::hardware::engine::{Transport, VRF};
use crate::primitives::hardware::layout::Packet;
use crate::primitives::hardware::ve::{Alone, Call, Order, VeOutput};
use crate::tensor::quantization::{Quantization, Scaled};

mod registers;

const MAIN: Transport = Transport::Direct(Tu::Main);
const SUB: Transport = Transport::Direct(Tu::Sub);

impl<SrcD, DstD, Chips, SrcCluster, DstCluster, SrcSlice, DstSlice, SrcElem, DstElem>
    Command<&DmTensor<SrcD, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<VrfTensor<DstD, Chips, DstCluster, DstSlice, DstElem>, { SUB }>
where
    SrcD: MaterializableScalar + FetchCast<DstD>,
    DstD: VeScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: M,
    DstSlice: M,
    SrcElem: M,
    DstElem: M,
{
    type Output = VrfTensor<DstD, Chips, DstCluster, DstSlice, DstElem>;

    fn execute(
        self,
        device: &mut Device,
        input: &DmTensor<SrcD, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE
                    && SrcSlice::SIZE == DstSlice::SIZE
                    && SrcElem::SIZE == DstElem::SIZE,
                "Direct Dm -> Vrf cluster, slice, and element counts must match"
            );
        }
        check_vrf::<DstD, DstElem>();
        // SAFETY: equivalent physical cluster/slice/element counts; preserves per-slice elements.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, DstCluster, DstSlice, DstElem>()
        };
        self.execute(device, view)
    }
}

impl<
    C,
    D,
    Chips,
    SrcCluster,
    DstCluster,
    SrcSlice,
    DstSlice,
    SrcElem,
    DstElem,
    const Q: Quantization,
> Command<&Scaled<C, DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, Q>>
    for Contramap<VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>, { SUB }>
where
    D: MaterializableScalar + VeScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: M,
    DstSlice: M,
    SrcElem: M,
    DstElem: M,
{
    type Output = VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn execute(
        self,
        device: &mut Device,
        input: &Scaled<C, DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, Q>,
    ) -> Self::Output {
        self.execute(device, &input.scales)
    }
}

/// Values can widen on their way.
impl<'a, D, V: VeScalar, X: M, C: M, S: M, Source: M, Elem: M, O>
    Command<DmTensorView<'a, D, X, C, S, Source>>
    for Contramap<VrfTensor<V, X, C, S, Elem>, { SUB }, O>
where
    D: MaterializableScalar + FetchCast<V>,
    O: Order<D, VrfTensor<V, X, C, S, Elem>>,
{
    type Output = VrfTensor<V, X, C, S, Elem>;

    fn execute(
        self,
        device: &mut Device,
        source: DmTensorView<'a, D, X, C, S, Source>,
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<O::FetchTime, O::Fetch>()
            .fetch_cast::<V>()
            .collect::<O::Time, O::Packet>()
            .to_vrf()
    }
}

/// Values can widen on their way.
impl<'a, Args, K, R, D, V, X: M, C: M, S: M, Source: M, Elem: M, O> Command<Args>
    for Contramap<DmTensor<V, X, C, S, Elem>, { MAIN }, O>
where
    Args: Call<Alone, Inputs = DmTensorView<'a, D, X, C, S, Source>, Sink = K>,
    K: VeOutput<Elem> + CommitTarget<V, X, C, S, <K as VeOutput<Elem>>::Element, Output = R>,
    D: MaterializableScalar + FetchCast<V>,
    V: MaterializableScalar,
    O: Order<D, DmTensor<V, X, C, S, Elem>, Kept: M>,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let (source, sink) = args.split();
        copy::<_, O, _, _, _, _, _, _, Elem, _>(&mut device.main, source, sink)
    }
}

/// Values can widen on their way.
impl<'a, Args, K, R, D, V, X: M, C: M, S: M, Source: M, Elem: M, O> Command<Args>
    for Contramap<DmTensor<V, X, C, S, Elem>, { SUB }, O>
where
    Args: Call<Alone, Inputs = DmTensorView<'a, D, X, C, S, Source>, Sink = K>,
    K: VeOutput<Elem> + CommitTarget<V, X, C, S, <K as VeOutput<Elem>>::Element, Output = R>,
    D: MaterializableScalar + FetchCast<V>,
    V: MaterializableScalar,
    O: Order<D, DmTensor<V, X, C, S, Elem>, Kept: M>,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let (source, sink) = args.split();
        copy::<_, O, _, _, _, _, _, _, Elem, _>(&mut device.sub, source, sink)
    }
}

/// [`contramap`](super::contramap) in the order `O` on unit `T`, for a function over either unit:
/// no transport can be named by a parameter.
pub(crate) fn direct<const T: Tu, Dst, O, Args, R>(device: &mut Device, args: Args) -> R
where
    Contramap<Dst, { MAIN }, O>: Command<Args, Output = R>,
    Contramap<Dst, { SUB }, O>: Command<Args, Output = R>,
{
    if const { matches!(T, Tu::Main) } {
        Contramap::<Dst, { MAIN }, O>::new().execute(device, args)
    } else {
        Contramap::<Dst, { SUB }, O>::new().execute(device, args)
    }
}

fn copy<const T: Tu, O, D, V, X: M, C: M, S: M, Source: M, Elem: M, K>(
    unit: &mut TuContext<T>,
    source: DmTensorView<'_, D, X, C, S, Source>,
    sink: K,
) -> K::Output
where
    O: Order<D, DmTensor<V, X, C, S, Elem>, Kept: M>,
    D: MaterializableScalar + FetchCast<V>,
    V: MaterializableScalar,
    K: VeOutput<Elem> + CommitTarget<V, X, C, S, <K as VeOutput<Elem>>::Element>,
{
    unit.begin(source)
        .fetch::<O::FetchTime, O::Fetch>()
        .fetch_cast::<V>()
        .collect::<O::Time, O::Packet>()
        .commit_trim::<O::Kept>()
        .commit_to(sink)
}

pub(super) fn check_vrf<DstD: VeScalar, Elem: M>() {
    const {
        let bytes = Elem::SIZE * DstD::BITS / 8;
        assert!(bytes <= VRF, "VRF transfer exceeds 8 KiB per slice");
        assert!(
            Elem::SIZE.is_multiple_of(Packet::<DstD>::SIZE),
            "VRF transfer must be flit-aligned"
        );
    }
}
