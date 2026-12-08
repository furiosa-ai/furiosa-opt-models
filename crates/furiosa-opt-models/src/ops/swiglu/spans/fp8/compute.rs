use super::*;
use crate::Op;
use crate::tensor::axis;
use crate::tensor::live::Live;
use core::marker::PhantomData;

pub(super) struct Sweep {
    compact: bool,
}

impl<'a, Hidden: AxisName, Intermediate: AxisName, Rows: AxisName>
    Op<(
        &'a Input<Hidden, Intermediate, Rows>,
        &'a Panel<Hidden, Intermediate>,
        (&'a mut Both<Intermediate, Rows>, usize),
        (usize, Lanes<Hidden, Intermediate, Rows>),
        (usize, usize),
    )> for Sweep
{
    type Output = Lanes<Hidden, Intermediate, Rows>;

    fn forward(
        &self,
        context: &mut Device,
        (input, weight, (output, term), (panel, first), (live, rows)): (
            &'a Input<Hidden, Intermediate, Rows>,
            &'a Panel<Hidden, Intermediate>,
            (&'a mut Both<Intermediate, Rows>, usize),
            (usize, Lanes<Hidden, Intermediate, Rows>),
            (usize, usize),
        ),
    ) -> Self::Output {
        if self.compact && rows <= 16 {
            short_single(context, weight, input, panel, output, term, rows);
            return first;
        }
        let mut current = first;
        for wave in 0..live {
            let next = (wave + 5 - live) / 4;
            let filled = Fill.forward(&mut *context, (input, (panel, wave + 1 - next * live)));
            Contract.forward(
                &mut *context,
                ((weight, &current), (&mut *output, term, wave), rows),
            );
            current = filled;
        }
        current
    }
}

impl<'a, Hidden: AxisName, Intermediate: AxisName, Rows: AxisName>
    Op<(
        &'a Input<Hidden, Intermediate, Rows>,
        &'a GateUp<Hidden, Intermediate>,
        &'a mut Both<Intermediate, Rows>,
        (usize, Lanes<Hidden, Intermediate, Rows>),
        (usize, usize),
    )> for Sweep
{
    type Output = Lanes<Hidden, Intermediate, Rows>;

    fn forward(
        &self,
        context: &mut Device,
        (input, weight, output, (panel, first), (live, rows)): (
            &'a Input<Hidden, Intermediate, Rows>,
            &'a GateUp<Hidden, Intermediate>,
            &'a mut Both<Intermediate, Rows>,
            (usize, Lanes<Hidden, Intermediate, Rows>),
            (usize, usize),
        ),
    ) -> Self::Output {
        if self.compact && rows <= 16 {
            short_pair(context, weight, input, panel, output, rows);
            return first;
        }
        let mut current = first;
        for wave in 0..live {
            let next = (wave + 5 - live) / 4;
            let filled = Fill.forward(
                &mut *context,
                (input, (panel + next, wave + 1 - next * live)),
            );
            Contract.forward(
                &mut *context,
                ((weight, &current), (&mut *output, wave), rows),
            );
            current = filled;
        }
        current
    }
}

struct Prepared<Hidden: AxisName, Intermediate: AxisName, Rows: AxisName> {
    quantized: Input<Hidden, Intermediate, Rows>,
    lanes: Lanes<Hidden, Intermediate, Rows>,
    sums: Both<Intermediate, Rows>,
    last: (Panel<Hidden, Intermediate>, Panel<Hidden, Intermediate>),
    scale: RowScale<Intermediate, Rows>,
}

pub struct Contracted<Hidden: AxisName, Intermediate: AxisName, Rows: AxisName> {
    prepared: Prepared<Hidden, Intermediate, Rows>,
    channels: (Channels<Intermediate, Rows>, Channels<Intermediate, Rows>),
    waves: (usize, usize),
}

impl<'t, Hidden: AxisName, Intermediate: AxisName, Rows: AxisName, Capacity: AxisName>
    Op<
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
        let waves = (normalized.count::<axis::Rows<128>>(), normalized.rows());
        let (live, rows) = waves;
        let normalized = *normalized.value();
        let channels = (
            channel_scales(context, &self.1, 0),
            channel_scales(context, &self.1, 1),
        );
        let scales = InputScales.forward(&mut *context, normalized);
        let packed =
            gate::Pack::<Rows, Hidden, _, _>(PhantomData).forward(&mut *context, normalized.view());
        let stored = gate::Store.forward(&mut *context, (&packed, (live, rows)));
        let prepared = prepare_slabs(context, &self.0, first, &stored, &scales, waves, false);
        Contracted {
            prepared,
            channels,
            waves,
        }
    }
}

impl<'t, Hidden: AxisName, Intermediate: AxisName, Rows: AxisName, Capacity: AxisName>
    Op<(
        Contracted<Hidden, Intermediate, Rows>,
        Live<&'t Owned<Hidden, Rows>, Capacity>,
    )> for GateUpWeights<Hidden, Intermediate>
{
    type Output = (
        Projection<Intermediate, Rows>,
        Projection<Intermediate, Rows>,
    );

    fn forward(
        &self,
        context: &mut Device,
        (contracted, _): (
            Contracted<Hidden, Intermediate, Rows>,
            Live<&'t Owned<Hidden, Rows>, Capacity>,
        ),
    ) -> Self::Output {
        let Contracted {
            prepared,
            channels: (gate, up),
            waves,
        } = contracted;
        finish_slabs(context, prepared, waves, false, |_| gate, |_| up)
    }
}

fn prepare_slabs<
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    D: MaterializableScalar + FetchCast<f32>,
>(
    context: &mut Device,
    weights: &HbmTensor<f8e4m3, Chip, Blocked<Hidden, Intermediate>>,
    first: GateUp<Hidden, Intermediate>,
    stored: &gate::Normalized<Hidden, Rows, Chip>,
    scales: &HbmTensor<D, Chip, m![Rows]>,
    waves: (usize, usize),
    compact: bool,
) -> Prepared<Hidden, Intermediate, Rows> {
    const { assert!(Hidden::SIZE / 1024 == 4, "written for four passes") };
    let (live, rows) = waves;
    let sweep = Sweep { compact };
    let scales: DmTensor<
        D,
        Chip,
        Cluster<Intermediate>,
        Slice<Intermediate, Rows>,
        m![Rows % (Rows / 8)],
    > = scales.to_dm(&mut context.tdma);
    let input = Tiles::<Intermediate>(PhantomData).forward(&mut *context, (stored, (live, rows)));
    let second = stage_gate_up(context, weights, 1);
    let scale = FetchRows.forward(&mut *context, scales.view());
    // SAFETY: both partitions copy rows over the outer digit and keep rows in the inner digit.
    let scales = unsafe {
        scales.reshape::<
            Chip,
            Cluster<Intermediate>,
            m![Hidden % 1024 / 32, Rows / (Rows / 8)],
            m![Rows % (Rows / 8)],
        >()
    };
    let tiles = [
        FetchTile.forward(&mut *context, (&scales, 0)),
        FetchTile.forward(&mut *context, (&scales, 1)),
        FetchTile.forward(&mut *context, (&scales, 2)),
        FetchTile.forward(&mut *context, (&scales, 3)),
    ];
    let mut first_tile = Input::<Hidden, Intermediate, Rows>::new();
    Quantize.forward(&mut *context, (&input[0], (&tiles[0], 0), &mut first_tile));
    let l = Fill.forward(&mut *context, (&first_tile, (0, 0)));
    let quantized = if compact && rows <= 16 {
        first_tile
    } else {
        let mut quantized = Input::<Hidden, Intermediate, Rows>::new();
        #[unroll]
        for wave in 0..4 {
            Quantize.forward(
                &mut *context,
                (&input[wave], (&tiles[wave], wave), &mut quantized),
            );
        }
        quantized
    };
    let panel = |context: &mut Device, term: usize| -> Panel<Hidden, Intermediate> {
        weights
            .view()
            .tile::<m![Term], 1, m![
                Term = 1 # 2,
                Hidden / 1024,
                Intermediate / (Intermediate / 64),
                Hidden % 1024 / 128,
                { Out<Intermediate> },
                Hidden % 128
            ]>(term)
            .tile::<m![Hidden / 1024], 1, m![
                Term = 1 # 2,
                Hidden / 1024 = 1 # (Hidden / 1024),
                Intermediate / (Intermediate / 64),
                Hidden % 1024 / 128,
                { Out<Intermediate> },
                Hidden % 128
            ]>(const { Hidden::SIZE / 1024 - 1 })
            .to_dm(&mut context.tdma)
    };
    let add = |context: &mut Device,
               (left, right): (&Both<Intermediate, Rows>, &Both<Intermediate, Rows>)|
     -> Both<Intermediate, Rows> {
        let mut sums: Both<Intermediate, Rows> = DmTensor::new();
        Add::of::<
            m![Rows % (Rows / 8), Term],
            m![{ Out<Intermediate> } / 8],
            m![{ Out<Intermediate> } % 8],
            Side,
            _,
            _,
            _,
            _,
        >(&mut *context, (left, right))
        .commit_view(sums.view_mut());
        sums
    };
    let mut b0: Both<Intermediate, Rows> = DmTensor::new();
    let l = sweep.forward(&mut *context, (&quantized, &first, &mut b0, (0, l), waves));
    let third = stage_gate_up(context, weights, 2);
    let mut b1: Both<Intermediate, Rows> = DmTensor::new();
    let l = sweep.forward(&mut *context, (&quantized, &second, &mut b1, (1, l), waves));
    let last = (panel(context, 0), panel(context, 1));
    let sums = add(context, (&b0, &b1));
    let mut b2: Both<Intermediate, Rows> = DmTensor::new();
    let lanes = sweep.forward(&mut *context, (&quantized, &third, &mut b2, (2, l), waves));
    Prepared {
        sums: add(context, (&sums, &b2)),
        quantized,
        lanes,
        last,
        scale,
    }
}

fn finish_slabs<
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    S: MaterializableScalar + FetchCast<f32>,
>(
    context: &mut Device,
    prepared: Prepared<Hidden, Intermediate, Rows>,
    waves: (usize, usize),
    compact: bool,
    gate_channels: impl FnOnce(&mut Device) -> Channels<Intermediate, Rows, S>,
    up_channels: impl FnOnce(&mut Device) -> Channels<Intermediate, Rows, S>,
) -> (
    Projection<Intermediate, Rows>,
    Projection<Intermediate, Rows>,
) {
    let Prepared {
        quantized,
        lanes,
        sums,
        last: (g3, u3),
        scale,
    } = prepared;
    let sweep = Sweep { compact };
    let mut b3: Both<Intermediate, Rows> = DmTensor::new();
    let lanes = sweep.forward(
        &mut *context,
        (&quantized, &g3, (&mut b3, 0), (3, lanes), waves),
    );
    let gate_channels = gate_channels(context);
    let channel = FetchChannels.forward(&mut *context, &gate_channels);
    let gate = Combine.forward(
        &mut *context,
        ((&sums, &b3, 0), (&scale, &channel), waves.1),
    );
    sweep.forward(
        &mut *context,
        (&quantized, &u3, (&mut b3, 1), (3, lanes), waves),
    );
    let up_channels = up_channels(context);
    let channel = FetchChannels.forward(&mut *context, &up_channels);
    let up = Combine.forward(
        &mut *context,
        ((&sums, &b3, 1), (&scale, &channel), waves.1),
    );
    (gate, up)
}

pub(super) fn channel_scales<I: AxisName, R: AxisName, S: MaterializableScalar>(
    device: &mut Device,
    weights: &HbmTensor<S, Chip, m![Term, I]>,
    term: usize,
) -> Channels<I, R, S> {
    weights
        .view()
        .tile::<m![Term], 1, m![Term = 1 # 2, I]>(term)
        .to_dm(&mut device.tdma)
}

pub(super) fn forward<
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Capacity: AxisName,
    D: MaterializableScalar + FetchCast<f32>,
    S: MaterializableScalar + FetchCast<f32>,
    P,
>(
    context: &mut Device,
    weights: &HbmTensor<f8e4m3, Chip, Blocked<Hidden, Intermediate>>,
    first: GateUp<Hidden, Intermediate>,
    normalized: Live<&Owned<Hidden, Rows>, Capacity>,
    compact: bool,
    (scales, gate_channels, up_channels, before_final_slab): (
        impl FnOnce(&mut Device, &Owned<Hidden, Rows>, usize) -> HbmTensor<D, Chip, m![Rows]>,
        impl FnOnce(&mut Device) -> Channels<Intermediate, Rows, S>,
        impl FnOnce(&mut Device) -> Channels<Intermediate, Rows, S>,
        impl FnOnce(&mut Device) -> P,
    ),
) -> (
    (
        Projection<Intermediate, Rows>,
        Projection<Intermediate, Rows>,
    ),
    P,
) {
    let waves = (normalized.count::<axis::Rows<128>>(), normalized.rows());
    let (live, rows) = waves;
    let normalized = *normalized.value();
    let packed =
        gate::Pack::<Rows, Hidden, _, _>(PhantomData).forward(&mut *context, normalized.view());
    let stored = gate::Store.forward(&mut *context, (&packed, (live, rows)));
    let scales = scales(&mut *context, normalized, rows);
    let prepared = prepare_slabs(context, weights, first, &stored, &scales, waves, compact);
    let prefetched = before_final_slab(context);
    let out = finish_slabs(
        context,
        prepared,
        waves,
        compact,
        gate_channels,
        up_channels,
    );
    (out, prefetched)
}
