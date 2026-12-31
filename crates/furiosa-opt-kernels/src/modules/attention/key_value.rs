//! How a call's KV cache reaches its layers: the context a call's preparation builds from its
//! history (rotations, write slots, block tables), which every layer reads beside its own blocks.

use super::Context;
use crate::Module;
use crate::functional::attention::full::paged;
use crate::functional::rotary;
use crate::functional::rotary::group;
use crate::functional::rotary::group::Tile;
use crate::modules::language::Selected;
use crate::modules::rotary::SplitHalf;
use crate::tensor::Chip;
use crate::tensor::live::Live;
use furiosa_opt_std::prelude::*;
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
    )> for SplitHalf<Head, &group::Table<Position, rotary::Row<Head>>>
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
            let positions = group::Tempered::<Position>(PhantomData)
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
