//! How a call's KV cache reaches its layers: the context a call's preparation builds from its
//! history (rotations, write slots, block tables), which every layer reads beside its own blocks.

use super::Context;
use crate::Module;
use crate::functional::attention::full::paged;
use crate::functional::elementwise::add;
use crate::functional::elementwise::complex::{Gathered, Row, Tile};
use crate::functional::embedding::embedding;
use crate::modules::language::Selected;
use crate::modules::rotary::{SplitHalf, Table};
use crate::tensor::{Chip, hbm, live::Live, prelude::*};
use std::marker::PhantomData;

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

impl<'a, R, Reach, Sequences, Slots, Heads, Groups, Head, Position, Waves, W>
    Module<(
        Live<(), R>,
        &mut &'a Operands<R, Reach, Sequences, Slots, Heads, Groups, Head, Waves, W>,
    )> for SplitHalf<Head, &Table<Position, Row<Head>>>
where
    Position: AxisName,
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
            SplitHalf<Head, Gathered<Slots, Row<Head>>>,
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
            frequency: hbm(),
            head: PhantomData,
        };
        let live = live.count::<Tile>();
        embedding::<(), _>(
            &mut *device,
            (
                self.frequency,
                &operands.batch.positions,
                (&mut rotation.frequency, 0),
                live,
            ),
        );
        // The queries' own rotations follow every position's in the table, and the keys' in the
        // slots.
        if const { Slots::SIZE > R::SIZE.div_ceil(Tile::SIZE) } {
            let offset = const { (Position::SIZE / 2) as i32 };
            let tiles = const { R::SIZE.div_ceil(Tile::SIZE) };
            let positions = add(&mut *device, (&operands.batch.positions, offset));
            embedding::<(), _>(
                &mut *device,
                (
                    self.frequency,
                    &positions,
                    (&mut rotation.frequency, tiles),
                    live,
                ),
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
