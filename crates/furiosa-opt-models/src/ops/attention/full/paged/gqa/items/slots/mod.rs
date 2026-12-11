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

use super::*;
use crate::Module;
use crate::ops::index::table::FIELDS;
use std::{io, iter};

pub(super) use super::wide::{Column, ColumnSlices};

mod attend;
pub(super) mod plan;

axes![Lane = 8, Half = 2, SlotGroups = 4];
axes![Span = 4];

const COLUMN: usize = Block::SIZE.ilog2() as usize;
const RECORDS: usize = 64 * 1024 / (KeyValue::SIZE * 128);

/// Slots per column of a cluster: two when two runs of 16 blocks fit 64 KiB/slice, else one.
#[derive(Clone, Debug)]
pub struct Slot<KvHeads, D>(PhantomData<(KvHeads, D)>);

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
pub struct Run<KvHeads, D>(PhantomData<(KvHeads, D)>);

impl<KvHeads: AxisName, D: Scalar> AxisName for Run<KvHeads, D> {
    const NAME: Ident = Ident::new("Run");
    const SIZE: usize = RECORDS / (Slot::<KvHeads, D>::SIZE * KvHeads::SIZE * D::BITS / 8);
}

/// Host-planned slot tables for `Waves` waves of `T`-block runs and `J` slots per column.
#[derive(DeviceSend)]
pub struct Slots<
    KvHeads: AxisName,
    Head: AxisName,
    Waves: AxisName,
    T: AxisName,
    J: AxisName,
    Chips: M + 'static = Chip,
> {
    groups: Value<Chips>,
    waves: Value<Chips>,
    depth: Value<Chips>,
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
pub struct Shape {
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
    pub(super) fn bind(next: &mut impl FnMut() -> io::Result<HbmBuffer>) -> io::Result<Self> {
        Ok(Self {
            groups: alias(&next()?, ..)?,
            waves: alias(&next()?, ..)?,
            depth: alias(&next()?, ..)?,
            entries: alias(&next()?, ..)?,
            lengths: alias(&next()?, ..)?,
            queries: alias(&next()?, ..)?,
            outputs: alias(&next()?, ..)?,
            limits: alias(&next()?, ..)?,
            positions: alias(&next()?, ..)?,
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

    fn group<Cells: M>(
        table: &HbmTensor<i32, Chips, m![SlotGroups, { Cells }]>,
        group: usize,
    ) -> HbmTensor<i32, Chips, Cells> {
        // SAFETY: one group's row of a read-only launch table.
        unsafe {
            table
                .view()
                .tile::<m![SlotGroups], 1, m![SlotGroups = 1 # SlotGroups, { Cells }]>(group)
                .alias()
        }
    }

    fn wave<Cells: M>(
        table: &HbmTensor<i32, Chips, m![Waves, { Cells }]>,
        wave: usize,
    ) -> HbmTensor<i32, Chips, Cells> {
        // SAFETY: one wave's row of a read-only launch table.
        unsafe {
            table
                .view()
                .tile::<m![Waves], 1, m![Waves = 1 # Waves, { Cells }]>(wave)
                .alias()
        }
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Attention<KvHeads, Groups, Head> {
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
}

pub(crate) type Input<'a, KvHeads, Groups, Head, Waves, QRows, ORows, D, H, S, Chips> = (
    (
        &'a HeadRows<QRows, KvHeads, Groups, Head, Chips>,
        &'a mut HeadRows<ORows, KvHeads, Groups, Head, Chips>,
    ),
    (
        &'a <D as Records>::Slots<KvHeads, Head, Waves, Chips>,
        <D as Records>::Shape,
        Layer<&'a Blocks<KvHeads, Head, D, Chips>>,
    ),
    ((&'a H, &'a mut S), usize),
);

/// Cache record scalar selecting whether launches may use the slot domain (8-bit records) or
/// stay purely packed/wide (BF16 records).
pub trait Records: ItemKvScalar {
    type Plan;
    type Slots<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static>: DeviceSend;
    type Shape: Copy;

    fn holds<KvHeads: AxisName, Waves: AxisName>(keys: &[i32], tiling: Tiling) -> bool;

    fn plan<KvHeads: AxisName, G: AxisName, Head: AxisName, Waves: AxisName, Reach: AxisName>(
        segments: &[&[i32; FIELDS]],
        ids: &[i32],
    ) -> Self::Plan;

    fn reads(plan: &Self::Plan) -> impl Iterator<Item = (&[i32], usize)>;

    fn bind<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static>(
        next: &mut impl FnMut() -> io::Result<HbmBuffer>,
    ) -> io::Result<Self::Slots<KvHeads, Head, Waves, Chips>>;

    fn shape<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static>(
        slots: &Self::Slots<KvHeads, Head, Waves, Chips>,
    ) -> Self::Shape;

    fn last(wide: usize, slots: Self::Shape) -> [usize; 2];

    fn attend<KvHeads, Groups, Head, Waves, QRows, ORows, H, S, Env, Chips>(
        attention: &Attention<KvHeads, Groups, Head>,
        context: &mut Device,
        env: Env,
        input: Input<'_, KvHeads, Groups, Head, Waves, QRows, ORows, Self, H, S, Chips>,
    ) where
        KvHeads: AxisName,
        Groups: AxisName,
        Head: AxisName,
        Waves: AxisName,
        QRows: AxisName,
        ORows: AxisName,
        Chips: M + 'static,
        Env: Copy,
        H: for<'d, 's> Module<&'s mut S, Env, &'d mut (), Output = ()>;
}

impl Records for bf16 {
    type Plan = ();
    type Slots<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static> = ();
    type Shape = ();

    fn holds<KvHeads: AxisName, Waves: AxisName>(_: &[i32], _: Tiling) -> bool {
        false
    }

    fn plan<KvHeads: AxisName, G: AxisName, Head: AxisName, Waves: AxisName, Reach: AxisName>(
        _: &[&[i32; FIELDS]],
        _: &[i32],
    ) {
    }

    fn reads((): &()) -> impl Iterator<Item = (&[i32], usize)> {
        iter::empty()
    }

    fn bind<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static>(
        _: &mut impl FnMut() -> io::Result<HbmBuffer>,
    ) -> io::Result<()> {
        Ok(())
    }

    fn shape<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static>(_: &()) {}

    fn last(wide: usize, (): ()) -> [usize; 2] {
        [1 - wide.min(1), 1]
    }

    fn attend<KvHeads, Groups, Head, Waves, QRows, ORows, H, S, Env, Chips>(
        _: &Attention<KvHeads, Groups, Head>,
        _: &mut Device,
        _: Env,
        _: Input<'_, KvHeads, Groups, Head, Waves, QRows, ORows, Self, H, S, Chips>,
    ) where
        KvHeads: AxisName,
        Groups: AxisName,
        Head: AxisName,
        Waves: AxisName,
        QRows: AxisName,
        ORows: AxisName,
        Chips: M + 'static,
        Env: Copy,
        H: for<'d, 's> Module<&'s mut S, Env, &'d mut (), Output = ()>,
    {
    }
}

impl Records for f8e4m3 {
    type Plan = plan::Plan;
    type Slots<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static> =
        Slots<KvHeads, Head, Waves, Run<KvHeads, Self>, Slot<KvHeads, Self>, Chips>;
    type Shape = Shape;

    fn holds<KvHeads: AxisName, Waves: AxisName>(keys: &[i32], tiling: Tiling) -> bool {
        tiling == Tiling::Adaptive
            && plan::Plan::holds::<Run<KvHeads, Self>, Slot<KvHeads, Self>, Waves>(keys)
    }

    fn plan<KvHeads: AxisName, G: AxisName, Head: AxisName, Waves: AxisName, Reach: AxisName>(
        segments: &[&[i32; FIELDS]],
        ids: &[i32],
    ) -> plan::Plan {
        plan::Plan::new::<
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

    fn reads(plan: &plan::Plan) -> impl Iterator<Item = (&[i32], usize)> {
        plan.reads()
    }

    fn bind<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M + 'static>(
        next: &mut impl FnMut() -> io::Result<HbmBuffer>,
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

    fn attend<KvHeads, Groups, Head, Waves, QRows, ORows, H, S, Env, Chips>(
        attention: &Attention<KvHeads, Groups, Head>,
        context: &mut Device,
        env: Env,
        input: Input<'_, KvHeads, Groups, Head, Waves, QRows, ORows, Self, H, S, Chips>,
    ) where
        KvHeads: AxisName,
        Groups: AxisName,
        Head: AxisName,
        Waves: AxisName,
        QRows: AxisName,
        ORows: AxisName,
        Chips: M + 'static,
        Env: Copy,
        H: for<'d, 's> Module<&'s mut S, Env, &'d mut (), Output = ()>,
    {
        attention.forward(context, env, &mut (), input);
    }
}

struct Running<P, S> {
    peak: P,
    mass: P,
    sum: S,
}
