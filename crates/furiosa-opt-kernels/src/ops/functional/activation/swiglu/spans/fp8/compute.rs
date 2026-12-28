use super::channel_compute::{
    Sweep, add_both, channel_scales, finish_slab, last_panel, quantize_input,
};
use super::*;
use crate::tensor::axis;
use crate::tensor::live::Live;
use core::marker::PhantomData;

/// A span's gate and up projections contracted up to their last pair: the rows quantized as the
/// contractions read them, the first three pairs' summed partial sums, the last pair landed, and
/// the row and channel scales the sums take.
pub struct Contracted<Hidden: AxisName, Intermediate: AxisName, Rows: AxisName> {
    quantized: Input<Hidden, Intermediate, Rows>,
    lanes: Lanes<Hidden, Intermediate, Rows>,
    sums: Both<Intermediate, Rows>,
    last: (Panel<Hidden, Intermediate>, Panel<Hidden, Intermediate>),
    scale: RowScale<Intermediate, Rows>,
    channels: (Channels<Intermediate, Rows>, Channels<Intermediate, Rows>),
    waves: (usize, usize),
}

/// The gate and up projections of a span's live rows begun: its rows as E4M3 by their row scales,
/// each pair of 1024-input weight panels but the last contracted with them in turn, the next pair
/// landing during the current one's contraction. The channel scales land first and the last pair
/// right behind the third, so the next step lands nothing and what lands between the steps delays
/// none of its inputs.
impl<'t, Hidden: AxisName, Intermediate: AxisName, Rows: AxisName, Capacity: AxisName>
    Module<
        Begin<(
            GateUp<Hidden, Intermediate>,
            Live<&'t Owned<Hidden, Rows>, Capacity>,
        )>,
    > for GateUpWeights<Hidden, Intermediate>
{
    type Output = Contracted<Hidden, Intermediate, Rows>;

    fn forward(
        &self,
        context: &mut Device,
        Begin((first, normalized)): Begin<(
            GateUp<Hidden, Intermediate>,
            Live<&'t Owned<Hidden, Rows>, Capacity>,
        )>,
    ) -> Self::Output {
        const { assert!(Hidden::SIZE / 1024 == 4, "written for four passes") };
        let sweep = Sweep { compact: false };
        let waves = (normalized.count::<axis::Rows<128>>(), normalized.rows());
        let (live, rows) = waves;
        let normalized = *normalized.value();
        let channels = (
            channel_scales(context, &self.1, 0),
            channel_scales(context, &self.1, 1),
        );
        // The row scales' pass runs before the rows' store, which queues behind the first pair's
        // transfer.
        let scales = InputScales.forward(&mut *context, normalized);
        let packed =
            gate::Pack::<Rows, Hidden, _, _>(PhantomData).forward(&mut *context, normalized.view());
        let stored = gate::Store.forward(&mut *context, (&packed, (live, rows)));
        let scales: DmTensor<
            bf16,
            Chip,
            Cluster<Intermediate>,
            Slice<Intermediate, Rows>,
            m![Rows % (Rows / 8)],
        > = scales.to_dm(&mut context.tdma);
        let input =
            Tiles::<Intermediate>(PhantomData).forward(&mut *context, (&stored, (live, rows)));
        let second = self.forward(context, Begin(1));
        let (scale, l, quantized) = quantize_input(context, scales, &input, false);
        let mut b0: Both<Intermediate, Rows> = DmTensor::new();
        let l = sweep.forward(&mut *context, (&quantized, &first, &mut b0, (0, l), waves));
        let third = self.forward(context, Begin(2));
        let mut b1: Both<Intermediate, Rows> = DmTensor::new();
        let l = sweep.forward(&mut *context, (&quantized, &second, &mut b1, (1, l), waves));
        let last = (
            last_panel(context, &self.0, 0),
            last_panel(context, &self.0, 1),
        );
        let sums = add_both(context, (&b0, &b1));
        let mut b2: Both<Intermediate, Rows> = DmTensor::new();
        let lanes = sweep.forward(&mut *context, (&quantized, &third, &mut b2, (2, l), waves));
        Contracted {
            sums: add_both(context, (&sums, &b2)),
            quantized,
            lanes,
            last,
            scale,
            channels,
            waves,
        }
    }
}

/// The begun projections' last pair contracted and each term's summed panels scaled by the row
/// and channel scales.
impl<'t, 'x, Hidden: AxisName, Intermediate: AxisName, Rows: AxisName, Capacity: AxisName>
    Module<(
        (
            Contracted<Hidden, Intermediate, Rows>,
            Live<&'t Owned<Hidden, Rows>, Capacity>,
        ),
        &'x mut (),
    )> for GateUpWeights<Hidden, Intermediate>
{
    type Output = (
        Projection<Intermediate, Rows>,
        Projection<Intermediate, Rows>,
    );

    fn forward(
        &self,
        context: &mut Device,
        ((contracted, _), ()): (
            (
                Contracted<Hidden, Intermediate, Rows>,
                Live<&'t Owned<Hidden, Rows>, Capacity>,
            ),
            &'x mut (),
        ),
    ) -> Self::Output {
        let Contracted {
            quantized,
            lanes,
            sums,
            last: (g3, u3),
            scale,
            channels: (gate_ch, up_ch),
            waves,
        } = contracted;
        finish_slab(
            context,
            Sweep { compact: false },
            &quantized,
            lanes,
            (&sums, (&g3, &u3)),
            (&scale, |_| gate_ch, |_| up_ch),
            waves,
        )
    }
}
