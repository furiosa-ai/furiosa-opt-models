//! The slot domain: each row keeps one slot through the domain's waves, and the slot carries the
//! row's softmax from wave to wave.
//!
//! - Each cluster's 16 columns of 16 token slices hold two slots each ([`Slot`]), half a launch's
//!   64 slots. A launch's slots each span the same number of columns, one to 16, the most that
//!   leaves a slot for every row.
//! - Every wave gathers a [`Run`] of cache blocks per slot, scores against the row's query, and
//!   folds into the slot's running peak, mass and weighted sum so no partial leaves the chip.
//! - Over records that take slots ([`Records`]), the host routes a launch to slots when its blocks
//!   fill at least half the runs of its waves.

pub(super) use super::wide::{Column, ColumnSlices};
use super::*;
use crate::functional::attention::table::FIELDS;
use crate::primitives::Prefix;
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::order::{Looked, Packets, Turned};
use crate::primitives::tag;
use crate::primitives::{Contract, Map, Transport, ZipWith, contract, contramap, map, zip_with};
use crate::tensor::{Buffer, cache::Block, dm, scalar::Readable};
use std::{io, iter};

mod attend;
pub(super) mod packing;

axes![Lane = 8, Half = 2, SlotGroups = 4];
axes![Span = 4];

const COLUMN: usize = Block::SIZE.ilog2() as usize;
const RECORDS: usize = 64 * 1024 / (KeyValue::SIZE * 128);

/// Slots per column of a cluster: two when two runs of 16 blocks fit 64 KiB/slice, else one.
#[derive(Clone, Debug)]
pub(crate) struct Slot<KvHeads, D>(PhantomData<(KvHeads, D)>);

impl<KvHeads: AxisName, D: Scalar> AxisName for Slot<KvHeads, D> {
    const NAME: Ident = Ident::new("Slot");
    const SIZE: usize = if RECORDS / (2 * KvHeads::SIZE * D::BITS / 8) >= 16 {
        2
    } else {
        1
    };
}

/// Cache blocks of a row gathered into one slot per wave, filling 64 KiB/slice across all slots.
#[derive(Clone, Debug)]
pub(crate) struct Run<KvHeads, D>(PhantomData<(KvHeads, D)>);

impl<KvHeads: AxisName, D: Scalar> AxisName for Run<KvHeads, D> {
    const NAME: Ident = Ident::new("Run");
    const SIZE: usize = RECORDS / (Slot::<KvHeads, D>::SIZE * KvHeads::SIZE * D::BITS / 8);
}

/// Host-packed slot tables for `Waves` waves of `T`-block runs and `J` slots per column.
#[derive(DeviceSend)]
pub(crate) struct Slots<
    KvHeads: AxisName,
    Head: AxisName,
    Waves: AxisName,
    T: AxisName,
    J: AxisName,
    Chips: M + 'static = Chip,
> {
    groups: Index<Chips>,
    waves: Index<Chips>,
    depth: Index<Chips>,
    entries: HbmTensor<i32, Chips, m![Waves, T, Half, J, Column]>,
    lengths: HbmTensor<i32, Chips, m![Waves, Half, J, Column]>,
    queries: HbmTensor<i32, Chips, m![SlotGroups, Half, Column, J]>,
    outputs: HbmTensor<i32, Chips, m![SlotGroups, Half, Column, J]>,
    limits: Limits<Chips, Waves, J>,
    positions: HbmTensor<i32, Chips, m![Block, T]>,
    geometry: PhantomData<(KvHeads, Head, Waves, T, J)>,
}

type Limits<Chips, Waves, J> = HbmTensor<i32, Chips, m![Half, Column, Waves, J, 1 # 8]>;

/// Runtime loop counts of a [`Slots`], read once per launch.
#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub groups: usize,
    pub waves: usize,
    pub slices: usize,
}

impl<
    KvHeads: AxisName,
    Head: AxisName,
    Waves: AxisName,
    T: AxisName,
    J: AxisName,
    Chips: M + 'static,
> Slots<KvHeads, Head, Waves, T, J, Chips>
{
    pub(super) fn bind(next: &mut impl FnMut() -> io::Result<Buffer>) -> io::Result<Self> {
        let mut next = Arrays(next);
        Ok(Self {
            groups: next.tensor()?,
            waves: next.tensor()?,
            depth: next.tensor()?,
            entries: next.tensor()?,
            lengths: next.tensor()?,
            queries: next.tensor()?,
            outputs: next.tensor()?,
            limits: next.tensor()?,
            positions: next.tensor()?,
            geometry: PhantomData,
        })
    }

    pub(super) fn shape(&self) -> Shape {
        Shape {
            groups: self.groups.extent::<m![SlotGroups]>(),
            waves: self.waves.extent::<m![Waves]>(),
            slices: self.depth.extent::<m![Span]>() + COLUMN,
        }
    }
}

#[allow(
    dead_code,
    reason = "the lint misses uses of inherent associated types"
)]
impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Scoring<KvHeads, Groups, Head> {
    type SlotsDm<Chips: M, D: Scalar, E: M> =
        DmTensor<D, Chips, m![Half], ColumnSlices<m![Block]>, E>;
    type SlotsVrf<Chips: M, D: MaterializableScalar, E: M> =
        VrfTensor<D, Chips, m![Half], ColumnSlices<m![Block]>, E>;
    type SlotsInDm<Chips: M, D: Scalar, T: AxisName, J: AxisName> =
        Self::SlotsDm<Chips, D, m![J, T, KeyValue, KvHeads, Head]>;
    type SlotsDecoded<Chips: M, T: AxisName, J: AxisName> =
        Self::SlotsDm<Chips, bf16, m![J, KvHeads, T, Head]>;
    type SlotsQueries<Chips: M, J: AxisName> =
        DmTensor<bf16, Chips, m![Half], ColumnSlices<m![1 # 16]>, m![J, KvHeads, Groups, Head]>;
    type SlotsRows<J: AxisName> = m![J, KvHeads, Groups];
    type SlotsScores<Chips: M, T: AxisName, J: AxisName> =
        Self::SlotsDm<Chips, f32, m![{ Self::SlotsRows<J> }, T]>;
    type SlotsWeights<Chips: M, T: AxisName, J: AxisName> =
        Self::SlotsDm<Chips, bf16, m![{ Self::SlotsRows<J> }, T]>;
    type SlotsLocal<Chips: M, J: AxisName> =
        Self::SlotsDm<Chips, f32, m![{ Self::SlotsRows<J> }, 1 # 8]>;
    type SlotsOperand<Chips: M, J: AxisName> =
        Self::SlotsVrf<Chips, f32, m![{ Self::SlotsRows<J> }, 1 # 8]>;
    type SlotsPartial<Chips: M, J: AxisName> =
        Self::SlotsDm<Chips, f32, m![{ Self::SlotsRows<J> }, Head]>;
    type SlotsView<'a, Chips: M, E: M> =
        DmTensorView<'a, f32, Chips, m![Half], ColumnSlices<m![Block]>, E>;
    type SlotsViewMut<'a, Chips: M, E: M> =
        DmTensorViewMut<'a, f32, Chips, m![Half], ColumnSlices<m![Block]>, E>;
    type SlotsLimits<Chips: M, Waves: AxisName, J: AxisName> =
        DmTensor<i32, Chips, m![Half], ColumnSlices<m![1 # 16]>, m![Waves, J, 1 # 8]>;
    /// What every wave of a group reads beside its keys and values: the keys' positions, the rows'
    /// limits and queries, and the slices of a column in use.
    type SlotsTables<'a, Chips: M + 'a, T: AxisName, J: AxisName, Waves: AxisName> = (
        (
            &'a Self::SlotsDm<Chips, i32, m![T]>,
            &'a Self::SlotsLimits<Chips, Waves, J>,
            &'a Self::SlotsDm<Chips, bf16, m![{ Self::SlotsRows<J> }, Head]>,
        ),
        usize,
    );
}

pub(crate) type Input<'a, KvHeads, Groups, Head, Waves, QRows, ORows, D, H, Chips> = (
    (
        &'a HeadRows<QRows, KvHeads, Groups, Head, Chips>,
        &'a mut HeadRows<ORows, KvHeads, Groups, Head, Chips>,
    ),
    (
        &'a <D as Records>::Slots<KvHeads, Head, Waves, Chips>,
        <D as Records>::Shape,
        Layer<&'a Blocks<KvHeads, Head, Block, D, Chips>>,
    ),
    (&'a mut H, usize),
);

/// Cache record scalar selecting whether launches may use the slot domain (8-bit records) or
/// stay purely packed/wide (BF16 records), and the schedule that fits its fetch rate.
pub(crate) trait Records: Readable {
    type Packing;
    type Slots<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static>: DeviceSend;
    type Shape: Copy;
    /// The factors of slots `T` outside and inside a head's 32-channel chunk of prepared values.
    type Outer<T: AxisName>: M;
    type Inner<T: AxisName>: M;
    /// Whether waves no row merges run a loop of their own, which keeps nothing for a merge and
    /// repeats the commands of the loop that does.
    const SPLIT_LOOP: bool;

    fn holds<KvHeads: AxisName, Waves: AxisName>(keys: &[i32], tiling: Tiling) -> bool;

    fn pack<KvHeads: AxisName, G: AxisName, Head: AxisName, Waves: AxisName, Reach: AxisName>(
        segments: &[&[i32; FIELDS]],
        ids: &[i32],
    ) -> Self::Packing;

    fn reads(packing: &Self::Packing) -> impl Iterator<Item = (&[i32], usize)>;

    fn bind<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static>(
        next: &mut impl FnMut() -> io::Result<Buffer>,
    ) -> io::Result<Self::Slots<KvHeads, Head, Waves, Chips>>;

    fn shape<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static>(
        slots: &Self::Slots<KvHeads, Head, Waves, Chips>,
    ) -> Self::Shape;

    fn last(wide: usize, slots: Self::Shape) -> [usize; 2];

    fn attend<KvHeads, Groups, Head, Waves, QRows, ORows, H, Chips>(
        attention: &Scoring<KvHeads, Groups, Head>,
        context: &mut Device,
        input: Input<'_, KvHeads, Groups, Head, Waves, QRows, ORows, Self, H, Chips>,
    ) where
        KvHeads: AxisName,
        Groups: AxisName,
        Head: AxisName,
        Waves: AxisName,
        QRows: AxisName,
        ORows: AxisName,
        Chips: M + 'static,
        H: FnMut(&mut Device);

    fn score_keys<
        KvHeads: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
        L: M,
        R: M,
    >(
        context: &mut Device,
        keys: DmTensorView<
            '_,
            Self,
            Chips,
            Cluster,
            S,
            m![T, KeyValue = 1 # 2, KvHeads % ({ Local<KvHeads> }), Head],
        >,
        heads: DmTensorView<'_, bf16, Chips, Cluster, S, m![{ R }, Head]>,
        scale: f32,
        units: usize,
        raw: DmTensorViewMut<'_, f32, Chips, Cluster, S, m![T / 8, { R }, T % 8]>,
    );

    /// The values of the first `units` units, every non-finite one zero.
    fn prepare_values<KvHeads: AxisName, Head: AxisName, Chips: M, Cluster: M, S: M, T: AxisName>(
        context: &mut Device,
        vals: DmTensorView<
            '_,
            Self,
            Chips,
            Cluster,
            S,
            m![T, KeyValue = 1 # 2, KvHeads % ({ Local<KvHeads> }), Head],
        >,
        units: usize,
    ) -> DmTensor<
        bf16,
        Chips,
        Cluster,
        S,
        m![
            { Self::Outer<T> },
            KvHeads % ({ Local<KvHeads> }),
            Head / 32,
            { Self::Inner<T> },
            Head % 32
        ],
    >;

    fn score_slots<
        KvHeads: AxisName,
        Groups: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
        J: AxisName,
    >(
        context: &mut Device,
        keys: DmTensorView<'_, Self, Chips, Cluster, S, m![J, T, KeyValue = 1 # 2, KvHeads, Head]>,
        heads: DmTensorView<'_, bf16, Chips, Cluster, S, m![{ m![J, KvHeads, Groups] }, Head]>,
        scale: f32,
    ) -> DmTensor<f32, Chips, Cluster, S, m![{ m![J, KvHeads, Groups] }, T]>;
}

impl Records for bf16 {
    type Packing = ();
    type Slots<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static> = ();
    type Shape = ();
    type Outer<T: AxisName> = m![1];
    type Inner<T: AxisName> = m![T];
    const SPLIT_LOOP: bool = false;

    fn holds<KvHeads: AxisName, Waves: AxisName>(_: &[i32], _: Tiling) -> bool {
        false
    }

    fn pack<KvHeads: AxisName, G: AxisName, Head: AxisName, Waves: AxisName, Reach: AxisName>(
        _: &[&[i32; FIELDS]],
        _: &[i32],
    ) {
    }

    fn reads((): &()) -> impl Iterator<Item = (&[i32], usize)> {
        iter::empty()
    }

    fn bind<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static>(
        _: &mut impl FnMut() -> io::Result<Buffer>,
    ) -> io::Result<()> {
        Ok(())
    }

    fn shape<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static>(_: &()) {}

    fn last(wide: usize, (): ()) -> [usize; 2] {
        [1 - wide.min(1), 1]
    }

    fn attend<KvHeads, Groups, Head, Waves, QRows, ORows, H, Chips>(
        _: &Scoring<KvHeads, Groups, Head>,
        _: &mut Device,
        _: Input<'_, KvHeads, Groups, Head, Waves, QRows, ORows, Self, H, Chips>,
    ) where
        KvHeads: AxisName,
        Groups: AxisName,
        Head: AxisName,
        Waves: AxisName,
        QRows: AxisName,
        ORows: AxisName,
        Chips: M + 'static,
        H: FnMut(&mut Device),
    {
    }

    #[inline(always)]
    fn score_keys<
        KvHeads: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
        L: M,
        R: M,
    >(
        context: &mut Device,
        keys: DmTensorView<
            '_,
            Self,
            Chips,
            Cluster,
            S,
            m![T, KeyValue = 1 # 2, KvHeads % ({ Local<KvHeads> }), Head],
        >,
        heads: DmTensorView<'_, bf16, Chips, Cluster, S, m![{ R }, Head]>,
        scale: f32,
        units: usize,
        raw: DmTensorViewMut<'_, f32, Chips, Cluster, S, m![T / 8, { R }, T % 8]>,
    ) {
        let lanes: TrfTensor<bf16, Chips, Cluster, S, L, m![KvHeads % ({ Local<KvHeads> }), Head]> =
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                context, heads,
            );
        type Keys<T, KvHeads> = m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8];
        type Fetches<T, KvHeads, Head> =
            Packets<m![{ Keys<T, KvHeads> }, Head / 16], m![Head % 16]>;
        contract(
            &mut *context,
            Contract::<
                DmTensor<f32, _, _, _, m![1]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Fetches<T, KvHeads, Head>,
                    Packets<m![{ Keys<T, KvHeads> }, Head / 32], m![Head % 32]>,
                    Packets<Keys<T, KvHeads>, m![1]>,
                    Packets<
                        Keys<T, KvHeads>,
                        m![{ L } # 8],
                        Turned<
                            m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8 / 2, { L }],
                            m![T % 2],
                        >,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| x.scale(scale)),
            (keys, &lanes, (raw, Prefix::<m![T / 8]>::new(units))),
        );
    }

    #[inline(always)]
    fn prepare_values<
        KvHeads: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
    >(
        context: &mut Device,
        vals: DmTensorView<
            '_,
            Self,
            Chips,
            Cluster,
            S,
            m![T, KeyValue = 1 # 2, KvHeads % ({ Local<KvHeads> }), Head],
        >,
        _: usize,
    ) -> DmTensor<
        bf16,
        Chips,
        Cluster,
        S,
        m![1, KvHeads % ({ Local<KvHeads> }), Head / 32, T, Head % 32],
    > {
        zip_with(
            context,
            ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, ()| {
                x.compared([
                    Cmp::Less(f32::INFINITY),
                    Cmp::Greater(f32::NEG_INFINITY),
                    Cmp::False,
                    Cmp::False,
                ])
                .and(tag::two_imm((CLEARED, 0.0f32), (SECOND_CLEARED, 0.0f32)))
            }),
            (vals, ()),
        )
    }

    #[inline(always)]
    fn score_slots<
        KvHeads: AxisName,
        Groups: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
        J: AxisName,
    >(
        context: &mut Device,
        keys: DmTensorView<'_, Self, Chips, Cluster, S, m![J, T, KeyValue = 1 # 2, KvHeads, Head]>,
        heads: DmTensorView<'_, bf16, Chips, Cluster, S, m![{ m![J, KvHeads, Groups] }, Head]>,
        scale: f32,
    ) -> DmTensor<f32, Chips, Cluster, S, m![{ m![J, KvHeads, Groups] }, T]> {
        let lanes: TrfTensor<bf16, Chips, Cluster, S, m![Groups], m![J, KvHeads, Head]> =
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                context, heads,
            );
        contract(
            &mut *context,
            Contract::<
                DmTensor<f32, _, _, _, _>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![J, KvHeads, T, Head / 16], m![Head % 16]>,
                    Packets<m![J, KvHeads, T, Head / 32], m![Head % 32]>,
                    Packets<m![J, KvHeads, T], m![1]>,
                    Packets<
                        m![J, KvHeads, T],
                        m![Groups # 8],
                        Turned<m![J, KvHeads, T / 2, Groups], m![T % 2]>,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| x.scale(scale)),
            (keys, &lanes, ()),
        )
    }
}

impl Records for f8e4m3 {
    type Packing = packing::Packing;
    type Slots<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static> =
        Slots<KvHeads, Head, Waves, Run<KvHeads, Self>, Slot<KvHeads, Self>, Chips>;
    type Shape = Shape;
    type Outer<T: AxisName> = m![T / 8];
    type Inner<T: AxisName> = m![T % 8];
    const SPLIT_LOOP: bool = true;

    fn holds<KvHeads: AxisName, Waves: AxisName>(keys: &[i32], tiling: Tiling) -> bool {
        tiling == Tiling::Adaptive
            && packing::Packing::holds::<Run<KvHeads, Self>, Slot<KvHeads, Self>, Waves>(keys)
    }

    fn pack<KvHeads: AxisName, G: AxisName, Head: AxisName, Waves: AxisName, Reach: AxisName>(
        segments: &[&[i32; FIELDS]],
        ids: &[i32],
    ) -> packing::Packing {
        packing::Packing::new::<
            KvHeads,
            G,
            Head,
            Waves,
            Reach,
            Self,
            Run<KvHeads, Self>,
            Slot<KvHeads, Self>,
        >(segments, ids)
    }

    fn reads(packing: &packing::Packing) -> impl Iterator<Item = (&[i32], usize)> {
        packing.reads()
    }

    fn bind<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static>(
        next: &mut impl FnMut() -> io::Result<Buffer>,
    ) -> io::Result<Self::Slots<KvHeads, Head, Waves, Chips>> {
        Slots::bind(next)
    }

    fn shape<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static>(
        slots: &Self::Slots<KvHeads, Head, Waves, Chips>,
    ) -> Shape {
        slots.shape()
    }

    fn last(wide: usize, slots: Shape) -> [usize; 2] {
        let last = 1 - slots.waves.min(1);
        [1 - (wide + slots.waves).min(1), last]
    }

    fn attend<KvHeads, Groups, Head, Waves, QRows, ORows, H, Chips>(
        attention: &Scoring<KvHeads, Groups, Head>,
        context: &mut Device,
        input: Input<'_, KvHeads, Groups, Head, Waves, QRows, ORows, Self, H, Chips>,
    ) where
        KvHeads: AxisName,
        Groups: AxisName,
        Head: AxisName,
        Waves: AxisName,
        QRows: AxisName,
        ORows: AxisName,
        Chips: M + 'static,
        H: FnMut(&mut Device),
    {
        attention.slots(context, input);
    }

    #[inline(always)]
    fn score_keys<
        KvHeads: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
        L: M,
        R: M,
    >(
        context: &mut Device,
        keys: DmTensorView<
            '_,
            Self,
            Chips,
            Cluster,
            S,
            m![T, KeyValue = 1 # 2, KvHeads % ({ Local<KvHeads> }), Head],
        >,
        heads: DmTensorView<'_, bf16, Chips, Cluster, S, m![{ R }, Head]>,
        scale: f32,
        units: usize,
        raw: DmTensorViewMut<'_, f32, Chips, Cluster, S, m![T / 8, { R }, T % 8]>,
    ) {
        let lanes: TrfTensor<bf16, Chips, Cluster, S, L, m![KvHeads % ({ Local<KvHeads> }), Head]> =
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                context, heads,
            );
        contract(
            context,
            Contract::<
                DmTensor<f32, Chips, Cluster, S, m![T / 8, { R }, T % 8]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Looked<
                        bf16,
                        Packets<
                            m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8, Head / 16],
                            m![Head % 16],
                        >,
                    >,
                    Packets<
                        m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8, Head / 32],
                        m![Head % 32],
                    >,
                    Packets<m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8], m![1]>,
                    Packets<
                        m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8],
                        m![{ L } # 8],
                        Turned<
                            m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8 / 2, { L }],
                            m![T % 2],
                        >,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| x.scale(scale)),
            (keys, &lanes, (raw, Prefix::<m![T / 8]>::new(units))),
        );
    }

    #[inline(always)]
    fn prepare_values<
        KvHeads: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
    >(
        context: &mut Device,
        vals: DmTensorView<
            '_,
            Self,
            Chips,
            Cluster,
            S,
            m![T, KeyValue = 1 # 2, KvHeads % ({ Local<KvHeads> }), Head],
        >,
        units: usize,
    ) -> DmTensor<
        bf16,
        Chips,
        Cluster,
        S,
        m![T / 8, KvHeads % ({ Local<KvHeads> }), Head / 32, T % 8, Head % 32],
    > {
        let mut out: DmTensor<
            bf16,
            Chips,
            Cluster,
            S,
            m![T / 8, KvHeads % ({ Local<KvHeads> }), Head / 32, T % 8, Head % 32],
        > = dm();
        map(
            context,
            Map::<
                DmTensor<
                    bf16,
                    Chips,
                    Cluster,
                    S,
                    m![T / 8, KvHeads % ({ Local<KvHeads> }), Head / 32, T % 8, Head % 32],
                >,
                Packets<
                    m![T / 8, KvHeads % ({ Local<KvHeads> }), Head / 32, T % 8, Head % 32 / 8],
                    m![Head % 8],
                >,
            >::on(|x| x),
            (vals, (out.view_mut(), Prefix::<m![T / 8]>::new(units))),
        );
        out
    }

    #[inline(always)]
    fn score_slots<
        KvHeads: AxisName,
        Groups: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
        J: AxisName,
    >(
        context: &mut Device,
        keys: DmTensorView<'_, Self, Chips, Cluster, S, m![J, T, KeyValue = 1 # 2, KvHeads, Head]>,
        heads: DmTensorView<'_, bf16, Chips, Cluster, S, m![{ m![J, KvHeads, Groups] }, Head]>,
        scale: f32,
    ) -> DmTensor<f32, Chips, Cluster, S, m![{ m![J, KvHeads, Groups] }, T]> {
        let lanes: TrfTensor<bf16, Chips, Cluster, S, m![Groups], m![J, KvHeads, Head]> =
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                context, heads,
            );
        contract(
            context,
            Contract::<
                DmTensor<f32, Chips, Cluster, S, m![{ m![J, KvHeads, Groups] }, T]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Looked<bf16, Packets<m![J, KvHeads, T, Head / 16], m![Head % 16]>>,
                    Packets<m![J, KvHeads, T, Head / 32], m![Head % 32]>,
                    Packets<m![J, KvHeads, T], m![1]>,
                    Packets<
                        m![J, KvHeads, T],
                        m![Groups # 8],
                        Turned<m![J, KvHeads, T / 2, Groups], m![T % 2]>,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| x.scale(scale)),
            (keys, &lanes, ()),
        )
    }
}

struct Running<P, S> {
    peak: P,
    mass: P,
    sum: S,
}
