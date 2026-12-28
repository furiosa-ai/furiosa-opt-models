use super::*;
use crate::tensor::axis;
use crate::tensor::live::Live;
use core::marker::PhantomData;

/// A panel's contraction over the live waves, each wave's TRF fill one wave ahead.
pub(super) struct Sweep {
    pub(super) compact: bool,
}

impl<'a, Hidden: AxisName, Intermediate: AxisName, Rows: AxisName>
    Module<(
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
                context,
                ((weight, &current), (&mut *output, term, wave), rows),
            );
            current = filled;
        }
        current
    }
}

impl<'a, Hidden: AxisName, Intermediate: AxisName, Rows: AxisName>
    Module<(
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
            Contract.forward(context, ((weight, &current), (&mut *output, wave), rows));
            current = filled;
        }
        current
    }
}

/// The gate and up projections of a span's live rows: its rows as E4M3 by their row scales, each
/// pair of 1024-input weight panels contracted with them in turn, the next pair landing during the
/// current one's contraction, and the channel scales applied to the summed panels. A pair's
/// partial sums are added as soon as the next pair's are, so at most two of them are held.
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

pub(super) fn quantize_input<
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    D: MaterializableScalar + FetchCast<f32>,
>(
    context: &mut Device,
    scales: DmTensor<
        D,
        Chip,
        Cluster<Intermediate>,
        Slice<Intermediate, Rows>,
        m![Rows % (Rows / 8)],
    >,
    input: &[input::Tile<Hidden, Intermediate, Rows>; 4],
    compact_short: bool,
) -> (
    RowScale<Intermediate, Rows>,
    Lanes<Hidden, Intermediate, Rows>,
    Input<Hidden, Intermediate, Rows>,
) {
    let scale = FetchRows.forward(&mut *context, scales.view());
    // SAFETY: both partitions copy rows over the outer digit and keep rows in the inner digit.
    let scales = unsafe {
        scales.reshape::<Chip, Cluster<Intermediate>,
            m![Hidden % 1024 / 32, Rows / (Rows / 8)], m![Rows % (Rows / 8)]>()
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
    let quantized = if compact_short {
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
    (scale, l, quantized)
}

pub(super) fn last_panel<Hidden: AxisName, Intermediate: AxisName>(
    context: &mut Device,
    weights: &HbmTensor<f8e4m3, Chip, Blocked<Hidden, Intermediate>>,
    term: usize,
) -> Panel<Hidden, Intermediate> {
    weights
        .view()
        .tile::<m![Term], 1, m![Term = 1 # 2, Hidden / 1024,
            Intermediate / (Intermediate / 64), Hidden % 1024 / 128,
            { Out<Intermediate> }, Hidden % 128]>(term)
        .tile::<m![Hidden / 1024], 1, m![Term = 1 # 2,
            Hidden / 1024 = 1 # (Hidden / 1024), Intermediate / (Intermediate / 64),
            Hidden % 1024 / 128, { Out<Intermediate> }, Hidden % 128]>(
            const { Hidden::SIZE / 1024 - 1 },
        )
        .to_dm(&mut context.tdma)
}

pub(super) fn add_both<Intermediate: AxisName, Rows: AxisName>(
    context: &mut Device,
    (left, right): (&Both<Intermediate, Rows>, &Both<Intermediate, Rows>),
) -> Both<Intermediate, Rows> {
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
        _,
    >(&mut *context, (left, right), sums.view_mut());
    sums
}

pub(super) fn finish_slab<
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    S: MaterializableScalar + FetchCast<f32>,
>(
    context: &mut Device,
    sweep: Sweep,
    quantized: &Input<Hidden, Intermediate, Rows>,
    lanes: Lanes<Hidden, Intermediate, Rows>,
    (sums, (g3, u3)): (
        &Both<Intermediate, Rows>,
        (&Panel<Hidden, Intermediate>, &Panel<Hidden, Intermediate>),
    ),
    (scale, gate_channels, up_channels): (
        &RowScale<Intermediate, Rows>,
        impl FnOnce(&mut Device) -> Channels<Intermediate, Rows, S>,
        impl FnOnce(&mut Device) -> Channels<Intermediate, Rows, S>,
    ),
    waves: (usize, usize),
) -> (
    Projection<Intermediate, Rows>,
    Projection<Intermediate, Rows>,
) {
    let mut b3: Both<Intermediate, Rows> = DmTensor::new();
    let lanes = sweep.forward(
        &mut *context,
        (quantized, g3, (&mut b3, 0), (3, lanes), waves),
    );
    let gate_channels = gate_channels(context);
    let channel = FetchChannels.forward(&mut *context, &gate_channels);
    let gate = Combine.forward(&mut *context, ((sums, &b3, 0), (scale, &channel), waves.1));
    sweep.forward(
        &mut *context,
        (quantized, u3, (&mut b3, 1), (3, lanes), waves),
    );
    let up_channels = up_channels(context);
    let channel = FetchChannels.forward(&mut *context, &up_channels);
    let up = Combine.forward(&mut *context, ((sums, &b3, 1), (scale, &channel), waves.1));
    (gate, up)
}

/// The shared slab schedule, with an optional compact contraction for token-scaled inputs.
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
    const { assert!(Hidden::SIZE / 1024 == 4, "written for four passes") };
    let sweep = Sweep { compact };
    let waves = (normalized.count::<axis::Rows<128>>(), normalized.rows());
    let (live, rows) = waves;
    let normalized = *normalized.value();
    let packed =
        gate::Pack::<Rows, Hidden, _, _>(PhantomData).forward(&mut *context, normalized.view());
    let stored = gate::Store.forward(&mut *context, (&packed, (live, rows)));
    let scales = scales(&mut *context, normalized, rows);
    let scales: DmTensor<
        D,
        Chip,
        Cluster<Intermediate>,
        Slice<Intermediate, Rows>,
        m![Rows % (Rows / 8)],
    > = scales.to_dm(&mut context.tdma);
    let input = Tiles::<Intermediate>(PhantomData).forward(&mut *context, (&stored, (live, rows)));
    let second = stage_gate_up(context, weights, 1);
    let (scale, l, quantized) = quantize_input(context, scales, &input, compact && rows <= 16);
    let mut b0: Both<Intermediate, Rows> = DmTensor::new();
    let l = sweep.forward(&mut *context, (&quantized, &first, &mut b0, (0, l), waves));
    let third = stage_gate_up(context, weights, 2);
    let mut b1: Both<Intermediate, Rows> = DmTensor::new();
    let l = sweep.forward(&mut *context, (&quantized, &second, &mut b1, (1, l), waves));
    let (sums, (g3, u3)) = if compact {
        let last = (
            last_panel(context, weights, 0),
            last_panel(context, weights, 1),
        );
        (add_both(context, (&b0, &b1)), last)
    } else {
        (
            add_both(context, (&b0, &b1)),
            (
                last_panel(context, weights, 0),
                last_panel(context, weights, 1),
            ),
        )
    };
    let mut b2: Both<Intermediate, Rows> = DmTensor::new();
    let l = sweep.forward(&mut *context, (&quantized, &third, &mut b2, (2, l), waves));
    let sums = add_both(context, (&sums, &b2));
    let prefetched = before_final_slab(context);
    let projections = finish_slab(
        context,
        sweep,
        &quantized,
        l,
        (&sums, (&g3, &u3)),
        (&scale, gate_channels, up_channels),
        waves,
    );
    (projections, prefetched)
}
