//! [`Transport::Direct`] into contraction registers.
//!
//! `Sub` fills them beside a pass of `Main`. A fill by `Main` holds up `Sub` too.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::{Contramap, PktElem, PktTime};
use super::{MAIN, SUB};
use crate::primitives::Command;
use crate::primitives::hardware::engine::{Prefix, TRF};
use crate::primitives::hardware::layout::ConstMapping;
use crate::primitives::hardware::layout::Packet;
use crate::primitives::hardware::ve::{Interleaved, Order};

#[derive(Clone, Debug)]
struct HalfPacket<D>(PhantomData<D>);

impl<D: MaterializableScalar + 'static> AxisName for HalfPacket<D> {
    const NAME: Ident = Ident::new("HalfPacket");
    const SIZE: usize = if D::BITS == 8 { 16 } else { Packet::<D>::SIZE };
}

impl<D, X, SrcC, C, SrcS, S, Source, Lane, Elem> Command<&DmTensor<D, X, SrcC, SrcS, Source>>
    for Contramap<TrfTensor<D, X, C, S, Lane, Elem>, { MAIN }>
where
    D: MaterializableScalar,
    X: M,
    SrcC: M,
    C: M,
    SrcS: M,
    S: M,
    Source: ConstMapping,
    Lane: ConstMapping,
    Elem: ConstMapping,
{
    type Output = TrfTensor<D, X, C, S, Lane, Elem>;

    fn execute(
        self,
        device: &mut Device,
        input: &DmTensor<D, X, SrcC, SrcS, Source>,
    ) -> Self::Output {
        whole(&mut device.main, input)
    }
}

impl<D, X, SrcC, C, SrcS, S, Source, Lane, Elem> Command<&DmTensor<D, X, SrcC, SrcS, Source>>
    for Contramap<TrfTensor<D, X, C, S, Lane, Elem>, { SUB }>
where
    D: MaterializableScalar,
    X: M,
    SrcC: M,
    C: M,
    SrcS: M,
    S: M,
    Source: ConstMapping,
    Lane: ConstMapping,
    Elem: ConstMapping,
{
    type Output = TrfTensor<D, X, C, S, Lane, Elem>;

    fn execute(
        self,
        device: &mut Device,
        input: &DmTensor<D, X, SrcC, SrcS, Source>,
    ) -> Self::Output {
        whole(&mut device.sub, input)
    }
}

impl<'a, D, Lane: M, X: M, C: M, S: M, Source: M, Elem: M, O>
    Command<DmTensorView<'a, D, X, C, S, Source>>
    for Contramap<TrfTensor<D, X, C, S, Lane, Elem>, { MAIN }, O>
where
    D: MaterializableScalar,
    O: Order<D, TrfTensor<D, X, C, S, Lane, Elem>>,
{
    type Output = TrfTensor<D, X, C, S, Lane, Elem>;

    fn execute(
        self,
        device: &mut Device,
        source: DmTensorView<'a, D, X, C, S, Source>,
    ) -> Self::Output {
        fill::<_, O, _, _, _, _, _, _, _, _>(device.main.begin(source))
    }
}

impl<'a, D, Lane: M, X: M, C: M, S: M, Source: M, Elem: M, O>
    Command<DmTensorView<'a, D, X, C, S, Source>>
    for Contramap<TrfTensor<D, X, C, S, Lane, Elem>, { SUB }, O>
where
    D: MaterializableScalar,
    O: Order<D, TrfTensor<D, X, C, S, Lane, Elem>>,
{
    type Output = TrfTensor<D, X, C, S, Lane, Elem>;

    fn execute(
        self,
        device: &mut Device,
        source: DmTensorView<'a, D, X, C, S, Source>,
    ) -> Self::Output {
        fill::<_, O, _, _, _, _, _, _, _, _>(device.sub.begin(source))
    }
}

/// Fills the first `Row`s of contraction registers, a number known at run time. The rest keep what
/// they held.
impl<'a, D, Lane: M, Row: M, X: M, C: M, S: M, Source: M, Elem: M, O>
    Command<(DmTensorView<'a, D, X, C, S, Source>, Prefix<Row>)>
    for Contramap<TrfTensor<D, X, C, S, Lane, Elem>, { SUB }, O>
where
    D: MaterializableScalar,
    O: Order<D, TrfTensor<D, X, C, S, Lane, Elem>>,
{
    type Output = TrfTensor<D, X, C, S, Lane, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (source, rows): (DmTensorView<'a, D, X, C, S, Source>, Prefix<Row>),
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<O::FetchTime, O::Fetch>()
            .collect::<O::Time, O::Packet>()
            .to_trf_prefix::<Row, _, _>(rows.0)
    }
}

impl<'a, 'b, D, Lane: M, X: M, C: M, S: M, Source: M, Elem: M, Axis: AxisName, O>
    Command<(
        DmTensorView<'a, D, X, C, S, Source>,
        DmTensorView<'b, D, X, C, S, Source>,
    )> for Contramap<TrfTensor<D, X, C, S, Lane, Elem>, { SUB }, Interleaved<Axis, O>>
where
    D: MaterializableScalar,
    O: Order<D, TrfTensor<D, X, C, S, Lane, Elem>>,
{
    type Output = TrfTensor<D, X, C, S, Lane, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (left, right): (
            DmTensorView<'a, D, X, C, S, Source>,
            DmTensorView<'b, D, X, C, S, Source>,
        ),
    ) -> Self::Output {
        fill::<_, O, _, _, _, _, _, _, _, _>(
            device
                .sub
                .begin_interleaved::<Axis, _, _, _, _, _>(left, right),
        )
    }
}

/// Contraction registers filled with the packets of `O`.
fn fill<const T: Tu, O, D, X: M, C: M, S: M, Begun: M, Source: M, Lane: M, Elem: M>(
    begun: BeginTensor<'_, T, D, X, C, S, Begun, Source>,
) -> TrfTensor<D, X, C, S, Lane, Elem>
where
    O: Order<D, TrfTensor<D, X, C, S, Lane, Elem>>,
    D: MaterializableScalar,
{
    begun
        .fetch::<O::FetchTime, O::Fetch>()
        .collect::<O::Time, O::Packet>()
        .to_trf()
}

/// All of `input`, `Lane` by `Lane`, whatever its clusters and slices are named. Sixteen values of a
/// byte each fill half a packet.
fn whole<const T: Tu, D, X, SrcC, C, SrcS, S, Source, Lane, Elem>(
    unit: &mut TuContext<T>,
    input: &DmTensor<D, X, SrcC, SrcS, Source>,
) -> TrfTensor<D, X, C, S, Lane, Elem>
where
    D: MaterializableScalar,
    X: M,
    SrcC: M,
    C: M,
    SrcS: M,
    S: M,
    Source: ConstMapping,
    Lane: ConstMapping,
    Elem: ConstMapping,
{
    const fn is_half_flit<D: Scalar, Source: M, Lane: M, Elem: M>() -> bool {
        let per_lane = if Lane::SIZE > 0 && Source::SIZE.is_multiple_of(Lane::SIZE) {
            Source::SIZE / Lane::SIZE
        } else {
            0
        };
        D::BITS == 8
            && per_lane > 0
            && !per_lane.is_multiple_of(Packet::<D>::SIZE)
            && per_lane.is_multiple_of(16)
            && Source::SIZE * 2 == Lane::SIZE * Elem::SIZE
    }
    const {
        assert!(
            SrcC::SIZE == C::SIZE && SrcS::SIZE == S::SIZE,
            "Direct Dm -> Trf cluster and slice counts must match"
        );
        let bytes = Lane::SIZE * Elem::SIZE * D::BITS / 8;
        assert!(bytes <= TRF, "Direct TRF transfer exceeds 64 KiB per slice");
        assert!(
            is_half_flit::<D, Source, Lane, Elem>() || Source::SIZE == Lane::SIZE * Elem::SIZE,
            "Direct Dm -> Trf element count must match"
        );
        assert!(
            Elem::SIZE.is_multiple_of(Packet::<D>::SIZE),
            "Direct TRF transfer must be flit-aligned"
        );
    }
    // SAFETY: equivalent physical cluster/slice counts; preserves per-slice data ownership.
    let input = unsafe { input.view().reshape::<X, C, S, Source>() };
    if const { is_half_flit::<D, Source, Lane, Elem>() } {
        type Time16<D, Source> = m![{ Source } / ({ Symbol<HalfPacket<D>> })];
        type Pkt16<D, Source> = m![{ Source } % ({ Symbol<HalfPacket<D>> })];
        type PadPkt<D, Source> =
            m![{ Source } % ({ Symbol<HalfPacket<D>> }) # ({ Symbol<Packet<D>> })];
        unit.begin(input)
            .fetch::<Time16<D, Source>, Pkt16<D, Source>>()
            .collect::<Time16<D, Source>, PadPkt<D, Source>>()
            .to_trf()
    } else {
        unit.begin(input)
            .fetch::<m![{ Lane }, { PktTime<D, Elem> }], PktElem<D, Elem>>()
            .collect::<m![{ Lane }, { PktTime<D, Elem> }], PktElem<D, Elem>>()
            .to_trf()
    }
}
