//! How a call's KV cache reaches its layers: the context a call's preparation builds from its
//! history (rotations, write slots, block tables), which every layer reads beside its own blocks.

use super::Context;
use crate::Module;
use crate::modules::language::Selected;
use crate::ops::functional::attention::full::paged;
use crate::ops::functional::attention::table::Fields;
use crate::ops::functional::linear::query::Tile;
use crate::ops::functional::rotary::{self, SplitHalf, group};
use crate::tensor::{live::Live, parallel::Chip};
use furiosa_opt_std::prelude::*;
use std::fmt;
use std::marker::PhantomData;

/// Logical history operands, a copy on each chip of `Chips`; extents name segments, stored blocks
/// and selected rows, not live rows.
#[derive(DeviceSend)]
pub struct History<Segments: AxisName, Blocks: AxisName, Selected: AxisName, Chips: M = Chip> {
    pub segments: HbmTensor<i32, Chips, m![Segments, Fields]>,
    pub blocks: HbmTensor<i32, Chips, m![Blocks]>,
    pub selected: HbmTensor<i32, Chips, m![Selected]>,
    pub extents: HbmTensor<i32, Chips, m![3]>,
}

impl<Segments: AxisName, Blocks: AxisName, Selected: AxisName, Chips: M> fmt::Debug
    for History<Segments, Blocks, Selected, Chips>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("History")
            .field("segments", &self.segments)
            .field("blocks", &self.blocks)
            .field("selected", &self.selected)
            .field("extents", &self.extents)
            .finish()
    }
}

#[derive(DeviceSend)]
pub struct Batch<Capacity: AxisName, Reach: AxisName, Chips: M + 'static = Chip> {
    pub positions: HbmTensor<i32, Chips, m![Capacity]>,
    pub slot: HbmTensor<i32, Chips, m![Reach]>,
}

#[derive(DeviceSend)]
pub struct Operands<
    Capacity: AxisName,
    Reach: AxisName,
    Sequences: AxisName,
    Slots,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    W: AxisName,
    Chips: M + 'static = Chip,
> {
    pub batch: Batch<Capacity, Reach, Chips>,
    pub work: paged::Work<Sequences, Heads, Groups, Head, Waves, W>,
    pub selected: Selected<Capacity>,
    pub slots: PhantomData<Slots>,
}

impl<'a, R, Reach, Sequences, Slots, Heads, Groups, Head, F, Waves, W>
    Module<(
        Live<(), R>,
        &mut &'a Operands<R, Reach, Sequences, Slots, Heads, Groups, Head, Waves, W>,
    )> for SplitHalf<Head, F>
where
    F: group::Rotations<Half = rotary::Row<Head>>,
    R: AxisName,
    Reach: AxisName,
    Sequences: AxisName,
    Slots: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    W: AxisName,
{
    type Output = (
        Context<
            SplitHalf<Head, group::Rotation<Slots, rotary::Row<Head>>>,
            &'a HbmTensor<i32, Chip, m![Reach]>,
            paged::Context<'a, Sequences, Heads, Groups, Head, Waves, W, R>,
        >,
        &'a Selected<R>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (live, operands): (
            Live<(), R>,
            &mut &'a Operands<R, Reach, Sequences, Slots, Heads, Groups, Head, Waves, W>,
        ),
    ) -> Self::Output {
        const {
            assert!(Reach::SIZE >= R::SIZE);
            assert!(
                Slots::SIZE == R::SIZE.div_ceil(Tile::SIZE)
                    || Slots::SIZE == 2 * R::SIZE.div_ceil(Tile::SIZE)
            );
        };
        let operands: &'a Operands<_, _, _, _, _, _, _, Waves, W> = operands;
        let work = operands.work.read::<R>();
        let mut rotation = SplitHalf {
            frequency: HbmTensor::new(),
            head: PhantomData,
        };
        let live = live.count::<Tile>();
        Module::forward(
            self,
            &mut *device,
            group::Gather {
                positions: &operands.batch.positions,
                coefficients: &mut rotation.frequency,
                start: 0,
                live,
            },
        );
        // The queries' own rotations follow every position's in the table, and the keys' in the
        // slots.
        if const { Slots::SIZE > R::SIZE.div_ceil(Tile::SIZE) } {
            let positions = group::Tempered::<F::Position>(PhantomData)
                .forward(&mut *device, &operands.batch.positions);
            Module::forward(
                self,
                &mut *device,
                group::Gather {
                    positions: &positions,
                    coefficients: &mut rotation.frequency,
                    start: const { R::SIZE.div_ceil(Tile::SIZE) },
                    live,
                },
            );
        }
        (
            Context {
                positions: rotation,
                write: &operands.batch.slot,
                read: work,
            },
            &operands.selected,
        )
    }
}
