use super::super::single::{Channel, Head, Quad, Rows, Tokens, TokensView, Visible};
use super::{Cluster, Duo, Keyed, OnlineSoftmax, Seen, Span, SpanStep};

use crate::functional::attention::ScaledDotProductAttention;
use crate::primitives::{Transport, contramap};
use crate::tensor::{alloc, prelude::*, scalar::F32, view};

/// Four heads by two query groups of 1,024 rows.
type Groups = m![Quad, Rows / { GROUP }];
/// Rows of a query group and of each of its 32 key slices.
const GROUP: usize = SpanStep::<Head>::GROUP;
const SLICE: usize = SpanStep::<Head>::SLICE;
/// The span's keys or values, written in both query groups of their head.
type Copies = m![Quad, 2, Span / 64];

type Query<Chips> = super::Query<Chips, Groups, Rows, Head, GROUP, SLICE>;
type Key<Chips> = super::Key<Chips, Groups, Head>;
/// A slice's values channel-major, each head channel followed by the 16 channels of visibility.
type ChannelMajor<Chips> = super::ChannelMajor<Chips, Groups, Channel>;
type Attended<Chips> = super::Attended<Chips, Groups, Rows, Head, GROUP, SLICE>;
/// A trip, a unit of one span: its queries and its span's keys and values.
type InDm<Chips> = super::InDm<Chips, (), Groups, Rows, Head, GROUP, SLICE>;
type Ready<Chips> = super::Ready<Chips, (), Groups, Rows, Head, GROUP, SLICE>;

/// A call's sweep over trips of one span: the span's visibility in every slice that holds its
/// keys, and the FP32 scale.
struct Sweep<Chips: M> {
    seen: Seen<Chips, Groups>,
    scale: f32,
}

impl<Chips: M> Sweep<Chips> {
    /// `values` with every absent key's cleared, channel-major into `transposed`, whose mass
    /// channels take the keys' visibility.
    fn stage(
        &self,
        device: &mut Device,
        values: &Key<Chips>,
        transposed: &mut ChannelMajor<Chips>,
    ) {
        let kept = Keyed::clear(device, values, &self.seen);
        Keyed::visible_values::<{ Head::SIZE }, _, _, _>(device, (&kept, &self.seen), transposed);
    }

    /// A trip of one span from `ready`, its values staged: weighed from the softmax's start, so
    /// its empty sum's decay is a no-op, while `score` scores the trip it hands on, whose first
    /// values `stage` lays out; `store` takes rows.
    fn trip<Next, First>(
        &self,
        device: &mut Device,
        (ready, transposed): (Ready<Chips>, &mut ChannelMajor<Chips>),
        (score, stage): (
            impl FnOnce(&mut Device) -> (Next, First),
            impl FnOnce(&mut Device, First, &mut ChannelMajor<Chips>),
        ),
        store: impl FnOnce(&mut Device, &Attended<Chips>),
    ) -> Next {
        let super::Ready {
            rows,
            scored,
            second: (),
        } = ready;
        drop(rows);
        let (softmax, previous) = OnlineSoftmax::start(device);
        SpanStep::<Head>::finish::<{ Head::SIZE }, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _>(
            device,
            (softmax, (scored, previous), self.scale),
            (
                |device: &mut Device, transposed: &ChannelMajor<Chips>| {
                    Keyed::register(device, transposed)
                },
                (),
            ),
            (score, stage, transposed),
            store,
        )
    }
}

/// softmax(scale * QKᵀ)V of every head over the visible keys, `SCALE` the bits of the FP32
/// scale: each trip of eight heads is a unit of one span, whose last-span step is its sweep.
impl<Trips: AxisName, Chips: M, const SCALE: usize> ScaledDotProductAttention
    for (
        (
            TokensView<'_, Trips, Chips>,
            TokensView<'_, Trips, Chips>,
            TokensView<'_, Trips, Chips>,
        ),
        &Visible<Chips>,
        F32<SCALE>,
    )
{
    type Output = Tokens<Trips, Chips>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let ((query, key, value), visible, _) = self;
        let mut output = alloc::<Tokens<Trips, Chips>>();
        let seen = contramap::<
            DmTensor<bf16, Chips, m![2], m![4, 2, Span / 64], m![Span % 64]>,
            { Transport::Tdma },
            (),
            _,
        >(device, visible);
        let sweep = Sweep {
            seen: view::relabel(seen),
            scale: const { f32::from_bits(SCALE as u32) },
        };
        let queries = |device: &mut Device,
                       tokens: &TokensView<'_, Trips, Chips>,
                       trip: usize|
         -> Query<Chips> {
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<m![Trips], 1, m![Trips = 1 # Trips, Duo, Quad, Rows, Head], _>(
                    tokens.clone(),
                    trip,
                ),
            )
        };
        let tokens =
            |device: &mut Device, rows: &TokensView<'_, Trips, Chips>, trip: usize| -> Key<Chips> {
                let in_dm = contramap::<
                    DmTensor<bf16, Chips, Cluster, Copies, m![Span % 64, Head]>,
                    { Transport::Tdma },
                    (),
                    _,
                >(
                    device,
                    view::relabel::<
                        HbmTensorView<_, Chips, m![Trips = 1 # Trips, Duo, Quad, Span, Head]>,
                        _,
                    >(view::tile::<
                        m![Trips],
                        1,
                        m![Trips = 1 # Trips, Duo, Quad, Rows, Head],
                        _,
                    >(rows.clone(), trip)),
                );
                view::relabel(in_dm)
            };
        let stage = |device: &mut Device, trip: usize| -> InDm<Chips> {
            super::InDm {
                rows: queries(device, &query, trip),
                keys: tokens(device, &key, trip),
                first: tokens(device, &value, trip),
                second: (),
            }
        };
        let mut transposed = ChannelMajor::<Chips>::new();
        let (mut ready, first) = stage(device, 0).score(device);
        sweep.stage(device, &first, &mut transposed);
        drop(first);
        // Each trip scores the next one's span under its own; the last hands on nothing.
        #[unroll]
        for trip in 0..Trips::SIZE - 1 {
            let following = stage(device, trip + 1);
            ready = sweep.trip(
                device,
                (ready, &mut transposed),
                (
                    |device: &mut Device| following.score(device),
                    |device: &mut Device,
                     first: Key<Chips>,
                     transposed: &mut ChannelMajor<Chips>| {
                        sweep.stage(device, &first, transposed)
                    },
                ),
                |device: &mut Device, attended: &Attended<Chips>| {
                    let heads = view::tile::<
                        m![Trips],
                        1,
                        m![ Trips = 1 #{!} Trips, Duo, Quad, Rows, Head ],
                        _,
                    >(output.view_mut(), trip);
                    contramap::<_, { Transport::Tdma }, (), _>(device, (attended.view(), heads));
                },
            );
        }
        let last = Trips::SIZE - 1;
        sweep.trip(
            device,
            (ready, &mut transposed),
            (
                |_: &mut Device| ((), ()),
                |_: &mut Device, (): (), _: &mut ChannelMajor<Chips>| {},
            ),
            |device: &mut Device, attended: &Attended<Chips>| {
                let heads = view::tile::<
                    m![Trips],
                    1,
                    m![ Trips = 1 #{!} Trips, Duo, Quad, Rows, Head ],
                    _,
                >(output.view_mut(), last);
                contramap::<_, { Transport::Tdma }, (), _>(device, (attended.view(), heads));
            },
        );
        output
    }
}
