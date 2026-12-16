//! Checkpoint column and row sharding for the text tower's four-chip projections.

use super::{Chips, Hidden, Part, Read, Rows, Tile, Tiles, Write};
use crate::Op;
use crate::load::Load;
use crate::ops::collective::AllReduce;
use crate::ops::linear::rows::grouped::{Output, Packed};
use crate::ops::linear::{Linear, LiveProjection};
use crate::ops::pointwise::cast::convert;
use crate::tensor::form::{grouped::Grouped, sharded::Sharded};
use crate::tensor::parallel::Parallel;
use furiosa_opt_std::prelude::*;

/// Each chip computes its share of the output channels with a grouped linear layer.
#[derive(DeviceSend, Load)]
pub(super) struct Column<O: AxisName> {
    #[load(rename = "weight")]
    projection: Sharded<Hidden, Part<O, 4>, Hidden, O, Chips, GroupedLinear<Part<O, 4>>>,
}

type GroupedLinear<O> = Linear<Hidden, O, Chips, Grouped<Hidden, O, Chips>>;

impl<O: AxisName, R: AxisName> Op<&Rows<R, Hidden>> for Column<O> {
    type Output = Rows<R, Part<O, 4>>;

    fn forward(&self, device: &mut Device, input: &Rows<R, Hidden>) -> Self::Output {
        self.projection.local().forward(device, input)
    }
}

/// Each chip holds the coefficients for its share of the input channels.
#[derive(DeviceSend, Load)]
pub(super) struct Row<I: AxisName> {
    weight: Sharded<Part<I, 4>, Hidden, I, Hidden, Chips, Grouped<Part<I, 4>, Hidden, Chips>>,
}

/// Sum the FP32 partials of a row-parallel projection before rounding to BF16.
impl<I: AxisName, R: AxisName> Op<&Rows<R, Part<I, 4>>> for Row<I> {
    type Output = Rows<R, Hidden>;

    fn forward(&self, device: &mut Device, input: &Rows<R, Part<I, 4>>) -> Self::Output {
        let weight = Packed(self.weight.local().tensor());
        let mut partial = Rows::<R, Hidden, f32>::new();
        LiveProjection::<Part<I, 4>, Hidden, R, Chips, (), f32, _>::new(&weight, &())
            .forward(&mut *device, (input, &mut Output(&mut partial)));
        let sum = AllReduce::<Parallel<4>>::default().forward(&mut *device, partial);
        round(device, &sum)
    }
}

fn round<R: AxisName>(device: &mut Device, input: &Rows<R, Hidden, f32>) -> Rows<R, Hidden> {
    const { assert!(R::SIZE.is_multiple_of(16) && Hidden::SIZE == 4096) };
    let mut output = Rows::<R, Hidden>::new();
    for tile in 0..R::SIZE / 16 {
        let source: Tile<R, Hidden, f32> = input
            .view()
            .tile::<Tiles<R>, 1, Read<R>>(tile)
            .to_dm(&mut device.tdma);
        let rounded = convert::<_, bf16, _, _, _, _>(device, source);
        rounded.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<Tiles<R>, 1, Write<R>>(tile),
        );
    }
    output
}
