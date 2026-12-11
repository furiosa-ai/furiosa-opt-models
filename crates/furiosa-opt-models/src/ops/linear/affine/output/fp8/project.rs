use super::channel_project::{exchange, input_rows, sum_halves};
use super::*;
use crate::Op;

/// A launch's attended rows in HBM: `Groups` query heads of `Head` features for each of `KvHeads`.
type Attended<Reach, KvHeads, Groups, Head> =
    HbmTensor<bf16, Chip, m![Reach, KvHeads, Groups, Head]>;

/// What the second step leaves the third: the half of the sums a cluster keeps, the half it
/// received, and the waves.
type Second<Hidden, QWidth, Rows> = (
    tiles::Half<Hidden, QWidth, Rows>,
    tiles::Half<Hidden, QWidth, Rows>,
    usize,
);

/// The quantized projection landed: its weights, staged once, the step of the tile in progress
/// and what each step leaves the next. A tile takes three steps, one a phase: the tile's rows
/// landed in DM, then the passes and the exchange of one half of the clusters' partial sums, then
/// the sum, which it gives.
pub struct BlockLanded<Hidden: AxisName, QWidth: AxisName, Rows: AxisName> {
    staged: Staged<Hidden, QWidth>,
    step: usize,
    first: Option<InDm<Hidden, QWidth, Rows>>,
    second: Option<Second<Hidden, QWidth, Rows>>,
}

/// The projection begun before any attended row arrives: the place its weights and their channel
/// scales land in, which they do when the landed projection is given back, e.g. during the layer
/// before's last period.
impl<Hidden: AxisName, QWidth: AxisName> Op<Begin<()>> for Stored<Hidden, QWidth> {
    type Output = BlockLanded<Hidden, QWidth, Span>;

    fn forward(&self, _: &mut Device, _: Begin<()>) -> Self::Output {
        BlockLanded {
            staged: Affine::new((Weight::new(), Channels::new()), ()),
            step: 0,
            first: None,
            second: None,
        }
    }
}

/// The weights and their channel scales written in the staged form the projection reads.
impl<Hidden: AxisName, QWidth: AxisName> Op<&mut BlockLanded<Hidden, QWidth, Span>>
    for Stored<Hidden, QWidth>
{
    type Output = ();

    fn forward(&self, context: &mut Device, landed: &mut BlockLanded<Hidden, QWidth, Span>) {
        let (weight, channels) = &mut landed.staged.weight;
        self.weight
            .1
            .view()
            .to_dm_view(&mut context.tdma, channels.view_mut());
        self.weight
            .0
            .view()
            .to_dm_view(&mut context.tdma, weight.view_mut());
    }
}

/// Span tile `attended` of the attended rows as the steps take it, with what the projection landed.
type Tile<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head> = (
    &'l mut BlockLanded<Hidden, QWidth, Span>,
    Live<&'a Attended<Reach, KvHeads, Groups, Head>, Capacity>,
);

/// A tile begun: its rows landed; given back, it takes its second step.
impl<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>
    Op<Begin<Begin<Tile<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>>>>
    for Stored<Hidden, QWidth>
where
    Hidden: AxisName,
    QWidth: AxisName,
    Capacity: AxisName,
    Reach: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
{
    type Output = Begin<Tile<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>>;

    fn forward(
        &self,
        context: &mut Device,
        Begin(Begin((landed, attended))): Begin<
            Begin<Tile<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>>,
        >,
    ) -> Self::Output {
        let _ = Op::forward(
            self,
            context,
            (&mut *landed, attended.into_value(), attended.with(())),
        );
        Begin((landed, attended))
    }
}

/// A tile's second step: the passes and the exchange of one half of the clusters' partial sums;
/// given back, it takes its last.
impl<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>
    Op<Begin<Tile<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>>>
    for Stored<Hidden, QWidth>
where
    Hidden: AxisName,
    QWidth: AxisName,
    Capacity: AxisName,
    Reach: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
{
    type Output = Tile<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>;

    fn forward(
        &self,
        context: &mut Device,
        Begin((landed, attended)): Begin<
            Tile<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>,
        >,
    ) -> Self::Output {
        let _ = Op::forward(
            self,
            context,
            (&mut *landed, attended.into_value(), attended.with(())),
        );
        (landed, attended)
    }
}

/// A tile's last step, the sum: its rows.
impl<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>
    Op<Tile<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>>
    for Stored<Hidden, QWidth>
where
    Hidden: AxisName,
    QWidth: AxisName,
    Capacity: AxisName,
    Reach: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
{
    type Output = Owned<Hidden, Span>;

    fn forward(
        &self,
        context: &mut Device,
        (landed, attended): Tile<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>,
    ) -> Self::Output {
        match Op::forward(
            self,
            context,
            (landed, attended.into_value(), attended.with(())),
        ) {
            Poll::Ready(rows) => rows,
            Poll::Pending => Owned::new(),
        }
    }
}

/// One step of span tile `tile` of the attended rows; the sum once the third step gives it.
impl<'l, 'a, Hidden, QWidth, Capacity, Reach, KvHeads, Groups, Head>
    Op<(
        &'l mut BlockLanded<Hidden, QWidth, Span>,
        &'a Attended<Reach, KvHeads, Groups, Head>,
        Live<(), Capacity>,
    )> for Stored<Hidden, QWidth>
where
    Hidden: AxisName,
    QWidth: AxisName,
    Capacity: AxisName,
    Reach: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
{
    type Output = Poll<Owned<Hidden, Span>>;

    fn forward(
        &self,
        context: &mut Device,
        (landed, attended, tile): (
            &'l mut BlockLanded<Hidden, QWidth, Span>,
            &'a Attended<Reach, KvHeads, Groups, Head>,
            Live<(), Capacity>,
        ),
    ) -> Self::Output {
        let rows = tile.rows();
        let staged = &landed.staged;
        if landed.step < 1 {
            landed.first = Some(input_rows::<
                Hidden,
                QWidth,
                Capacity,
                Reach,
                KvHeads,
                Groups,
                Head,
            >(context, attended, tile));
            landed.step = 1;
            return Poll::Pending;
        }
        if landed.step < 2 {
            landed.step = 2;
            if let Some(in_dm) = landed.first.take() {
                let (weight, channels) = &staged.weight;
                let mut source = Source::new();
                let mut scales = ReplicatedScales::new();
                let resident = Op::forward(&contract::Stage, &mut *context, weight);
                let waves = (rows + 31) / 32;
                Op::forward(
                    &quantize::First,
                    &mut *context,
                    (&in_dm, (&mut source, &mut scales)),
                );
                let (whole, tail) = (waves / 4, waves % 4);
                let first = (whole + 3) / 4;
                let single = if whole < 1 { 1 } else { 0 };
                let mut partial = tiles::Partial::new();
                if first > 0 {
                    Op::forward(
                        &contract::Pass::<32>,
                        &mut *context,
                        ((&resident, &source), (&mut partial, 0)),
                    );
                } else {
                    Op::forward(
                        &contract::Pass::<8>,
                        &mut *context,
                        ((&resident, &source), (&mut partial, 0)),
                    );
                }
                if waves > 4 {
                    Op::forward(
                        &quantize::All,
                        &mut *context,
                        ((&in_dm, (&mut source, &mut scales)), waves),
                    );
                }
                for block in 0..3 * whole / 4 {
                    Op::forward(
                        &contract::Pass::<32>,
                        &mut *context,
                        ((&resident, &source), (&mut partial, block + 1)),
                    );
                }
                for wave in 0..(tail + 3 + first) % 4 {
                    Op::forward(
                        &contract::Pass::<8>,
                        &mut *context,
                        (
                            (&resident, &source),
                            (&mut partial, 4 * whole + single + wave),
                        ),
                    );
                }
                landed.second = Some(exchange::<Hidden, QWidth, bf16, f32, m![16]>(
                    context, &partial, &scales, channels, rows, waves,
                ));
            }
            return Poll::Pending;
        }
        landed.step = 0;
        Poll::Ready(sum_halves(context, landed.second.take(), rows))
    }
}
