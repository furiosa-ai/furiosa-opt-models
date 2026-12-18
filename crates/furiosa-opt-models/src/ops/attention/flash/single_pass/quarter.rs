//! A unit's last span when its live keys fit the span's first quarter: those 512 keys over the
//! same 32 key slices, 16 a slice, as [`super::half`] takes a half span.

use furiosa_opt_std::prelude::*;

use super::{
    Absorb, Accumulate, Agreed, AgreedTop, Attended, Calculate, Channel, Cluster, Decay, Duo, Head,
    Landed, LoadScore, Maximum, Multiply, OnlineSoftmax, Peak, Product, Query, QuerySlices, Raise,
    Ready, Register, Rows, Span, Sweep, Tail, Tokens, Trip, Unit, Visibility, Weigh, Whole,
};
use crate::Op;
use crate::tensor::parallel::Chip;

axes![QuarterSpan = 512];

/// Eight query groups of 512 rows by the quarter span's 32 key slices of 16 keys.
type Slices = m![Rows / 512, QuarterSpan / 16];
/// The quarter span's keys or values, landed in every query group.
type Copies = m![8, QuarterSpan / 16];

/// A unit's quarter span of keys or values in its query groups.
pub(super) type Key<Chips = Chip> =
    DmTensor<bf16, Chips, Cluster, Slices, m![QuarterSpan % 16, Head]>;
type Transposed<Chips = Chip> =
    DmTensor<bf16, Chips, Cluster, Slices, m![Channel, QuarterSpan % 16]>;
type KeyRegister<Chips = Chip> = TrfTensor<
    bf16,
    Chips,
    Cluster,
    Slices,
    m![QuarterSpan % 8],
    m![
        QuarterSpan % 16 / 16,
        Head / 16,
        QuarterSpan % 16 / 8,
        Head % 16
    ],
>;
type ValueRegister<Chips = Chip> = TrfTensor<
    bf16,
    Chips,
    Cluster,
    Slices,
    m![Channel % 8],
    m![QuarterSpan % 16 / 16, Channel / 8, QuarterSpan % 16],
>;
type Scores<Chips = Chip> =
    DmTensor<bf16, Chips, Cluster, Slices, m![Rows % 512, QuarterSpan % 16]>;
type Seen<Chips = Chip> = DmTensor<bf16, Chips, Cluster, Slices, m![QuarterSpan % 16]>;

/// What a unit lands of its quarter span.
pub(super) trait Quarters<Pairs: AxisName>: Unit<Pairs> {
    /// The first quarter of span `span`'s keys or values of unit `unit`'s pairs, in their query
    /// groups.
    fn quarter<Spans: AxisName, Chips: M>(
        device: &mut Device,
        tokens: &Tokens<Spans, Pairs, Chips>,
        unit: usize,
        span: usize,
    ) -> Key<Chips>;
}

impl<Pairs: AxisName> Quarters<Pairs> for Whole {
    fn quarter<Spans: AxisName, Chips: M>(
        device: &mut Device,
        tokens: &Tokens<Spans, Pairs, Chips>,
        pair: usize,
        span: usize,
    ) -> Key<Chips> {
        let keys = tokens
            .view()
            .tile::<m![Pairs], 1, m![Pairs = 1 # Pairs, Duo, Spans, Span, Head]>(pair)
            .tile::<m![Spans], 1, m![Pairs = 1 # Pairs, Duo, Spans = 1 # Spans, Span, Head]>(span)
            .tile::<m![Span], { QuarterSpan::SIZE }, m![
                Pairs = 1 # Pairs,
                Duo,
                Spans = 1 # Spans,
                Span = 512 # Span,
                Head
            ]>(0);
        // SAFETY: the tile's keys are the span's first quarter in order; only the axis is renamed.
        let keys = unsafe {
            keys.reshape::<Chips, m![Pairs = 1 # Pairs, Duo, Spans = 1 # Spans, QuarterSpan # Span, Head]>()
        };
        let landed: DmTensor<bf16, Chips, Cluster, Copies, m![QuarterSpan % 16, Head]> =
            keys.to_dm(&mut device.tdma);
        // SAFETY: every query group holds the same keys; only the broadcast axis is named.
        unsafe { landed.reshape() }
    }
}

impl<Pairs: AxisName> Quarters<Pairs> for Tail {
    fn quarter<Spans: AxisName, Chips: M>(
        device: &mut Device,
        tokens: &Tokens<Spans, Pairs, Chips>,
        unit: usize,
        span: usize,
    ) -> Key<Chips> {
        let pairs = tokens
            .view()
            .tile::<m![Pairs], 4, m![Pairs = 4 # Pairs, Duo, Spans, Span, Head]>(
                (4 * unit).min(Pairs::SIZE - 4),
            );
        // SAFETY: pair p of the unit serves query rows p * 1024..; only the axis is renamed.
        let pairs =
            unsafe { pairs.reshape::<Chips, m![Rows / 1024 # Pairs, Duo, Spans, Span, Head]>() };
        let keys = pairs
            .tile::<m![Spans], 1, m![Rows / 1024 # Pairs, Duo, Spans = 1 # Spans, Span, Head]>(span)
            .tile::<m![Span], { QuarterSpan::SIZE }, m![
                Rows / 1024 # Pairs,
                Duo,
                Spans = 1 # Spans,
                Span = 512 # Span,
                Head
            ]>(0);
        // SAFETY: as for a whole unit's quarter.
        let keys = unsafe {
            keys.reshape::<Chips, m![Rows / 1024 # Pairs, Duo, Spans = 1 # Spans, QuarterSpan # Span, Head]>()
        };
        let landed: DmTensor<
            bf16,
            Chips,
            Cluster,
            m![Rows / 1024, 2, QuarterSpan / 16],
            m![QuarterSpan % 16, Head],
        > = keys.to_dm(&mut device.tdma);
        // SAFETY: a pair's two query groups hold the same keys; only the broadcast axis is named.
        unsafe { landed.reshape() }
    }
}

struct Score<Chips: M>(KeyRegister<Chips>);

struct LoadQuarter;

impl<Chips: M> Op<Key<Chips>> for LoadQuarter {
    type Output = Score<Chips>;

    fn forward(&self, device: &mut Device, key: Key<Chips>) -> Self::Output {
        Score(
            device
                .sub
                .begin(key.view())
                .fetch::<m![
                    QuarterSpan % 8,
                    QuarterSpan % 16 / 16,
                    Head / 16,
                    QuarterSpan % 16 / 8
                ], m![Head % 16]>()
                .collect::<m![
                    QuarterSpan % 8,
                    QuarterSpan % 16 / 16,
                    Head / 16,
                    QuarterSpan % 16 / 8
                ], m![Head % 16]>()
                .to_trf(),
        )
    }
}

struct CalculateQuarter;

impl<Chips: M> Op<(Score<Chips>, &Query<Chips>)> for CalculateQuarter {
    type Output = Scores<Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (score, query): (Score<Chips>, &Query<Chips>),
    ) -> Self::Output {
        type Stream = m![
            Rows % 16 / 2,
            QuarterSpan % 16 / 16,
            Rows % 512 / 16,
            Head / 16
        ];
        type Steps = m![{ Stream }, QuarterSpan % 16 / 8];
        type Sums = m![
            Rows % 16 / 2,
            QuarterSpan % 16 / 16,
            Rows % 512 / 16,
            QuarterSpan % 16 / 8
        ];
        let mut scores = Scores::<Chips>::new();
        device
            .main
            .begin(query.view())
            .fetch::<m![Rows % 16 / 2, QuarterSpan % 16 / 16, Head / 16], m![Rows % 2, Head % 16]>()
            .switch::<Slices, Stream>(SwitchConfig::Broadcast01 {
                slice1: 32,
                slice0: 1,
                time0: 8,
            })
            .collect::<m![{ Stream }, Rows % 2], m![Head % 16]>()
            .contract_outer::<Steps, m![Rows % 2, Head % 16], _, _, _>(&score.0)
            .contract_packet::<m![Rows % 2]>()
            .contract_time::<Sums>()
            .contract_lane::<m![{ Sums }, Rows % 2], m![QuarterSpan % 8]>(LaneMode::Interleaved)
            .commit_trim::<m![QuarterSpan % 8]>()
            .commit_cast::<bf16>()
            .commit_view(scores.view_mut());
        scores
    }
}

struct Weights<Chips: M> {
    values: Scores<Chips>,
}

struct RaiseQuarter;

impl<Chips: M> Op<(&Scores<Chips>, AgreedTop<Chips>, f32)> for RaiseQuarter {
    type Output = Peak<Chips>;

    /// As [`Raise`] over the quarter span's keys.
    fn forward(
        &self,
        device: &mut Device,
        (scores, held, scale): (&Scores<Chips>, AgreedTop<Chips>, f32),
    ) -> Self::Output {
        // SAFETY: a group's key slices hold the same running maximum; only the slice axis is renamed.
        let held: VrfTensor<f32, Chips, Cluster, Slices, m![Rows % 512]> =
            unsafe { held.reshape() };
        let raised: DmTensor<f32, Chips, Cluster, Agreed, m![Rows % 512]> = device
            .sub
            .begin(scores.view())
            .fetch::<m![Rows % 512, QuarterSpan % 16 / 16], m![QuarterSpan % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Rows % 512, QuarterSpan % 16 / 8], m![QuarterSpan % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Rows % 512, QuarterSpan % 16 / 4], m![QuarterSpan % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_intra_slice_reduce::<QuarterSpan, m![Rows % 512], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, &held)
            .vector_inter_slice_reduce::<Agreed, m![Rows % 512]>(InterSliceReduceOpF32::Max)
            .vector_final()
            .transpose::<m![Rows % 512 / 2], m![Rows % 2 # 8]>()
            .commit_trim::<m![Rows % 2]>()
            .commit();
        // SAFETY: every key slice of a group received the same maximum.
        unsafe { raised.reshape() }
    }
}

struct WeighQuarter;

impl<Chips: M> Op<(OnlineSoftmax<Chips>, (Scores<Chips>, Peak<Chips>), f32)> for WeighQuarter {
    type Output = (
        Weights<Chips>,
        OnlineSoftmax<Chips, (Peak<Chips>, Peak<Chips>)>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (softmax, (scores, top), scale): (OnlineSoftmax<Chips>, (Scores<Chips>, Peak<Chips>), f32),
    ) -> Self::Output {
        let values = {
            // SAFETY: a group's key slices hold the same maximum; only the slice axis is renamed.
            let peak = unsafe {
                top.view()
                    .reshape::<Chips, Cluster, Slices, m![Rows % 512]>()
            };
            let operand: VrfTensor<f32, Chips, Cluster, Slices, m![Rows % 512]> = device
                .sub
                .begin(peak)
                .fetch::<m![Rows % 512 / 8], m![Rows % 8]>()
                .collect::<m![Rows % 512 / 8], m![Rows % 8]>()
                .to_vrf();
            device
                .sub
                .begin(scores.view())
                .fetch::<m![Rows % 512, QuarterSpan % 16 / 16], m![QuarterSpan % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Rows % 512, QuarterSpan % 16 / 8], m![QuarterSpan % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Rows % 512, QuarterSpan % 16 / 4], m![QuarterSpan % 4]>()
                .vector_fp_ternary_with_mode(
                    FpTernaryOp::FmaF,
                    TernaryArgMode::Mode021,
                    (&operand, -scale),
                )
                .vector_fp_unary(FpUnaryOp::NegExp)
                .vector_widen_concat::<m![Rows % 512, QuarterSpan % 16 / 8], m![QuarterSpan % 8]>()
                .vector_final()
                .cast::<bf16, m![QuarterSpan % 8 # 16]>()
                .commit_trim::<m![QuarterSpan % 8]>()
                .commit()
        };
        (
            Weights { values },
            OnlineSoftmax {
                max: (softmax.max, top),
                sum: softmax.sum,
            },
        )
    }
}

struct RegisterQuarter;

impl<Chips: M> Op<&Transposed<Chips>> for RegisterQuarter {
    type Output = ValueRegister<Chips>;

    fn forward(&self, device: &mut Device, value: &Transposed<Chips>) -> Self::Output {
        device
            .main
            .begin(value.view())
            .fetch::<m![Channel % 8, QuarterSpan % 16 / 16, Channel / 8], m![QuarterSpan % 16]>()
            .collect::<m![Channel % 8, QuarterSpan % 16 / 16, Channel / 8], m![QuarterSpan % 16]>()
            .to_trf()
    }
}

struct VisibleQuarter;

impl<Chips: M> Op<(&Key<Chips>, Seen<Chips>)> for VisibleQuarter {
    type Output = Transposed<Chips>;

    /// `value`, a span's quarter, channel-major with every absent key's values cleared, its mass
    /// channels the keys' visibility `seen`.
    fn forward(
        &self,
        device: &mut Device,
        (value, seen): (&Key<Chips>, Seen<Chips>),
    ) -> Self::Output {
        let keep: VrfTensor<f32, Chips, Cluster, Slices, m![QuarterSpan % 16]> = device
            .sub
            .begin(seen.view())
            .fetch::<m![QuarterSpan % 16 / 16], m![QuarterSpan % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![QuarterSpan % 16 / 8], m![QuarterSpan % 8]>()
            .to_vrf();
        let kept: Key<Chips> = device
            .sub
            .begin(value.view())
            .fetch::<m![QuarterSpan % 16, Head / 16], m![Head % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![QuarterSpan % 16, Head / 8], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![QuarterSpan % 16, Head / 4], m![Head % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &keep)
            .vector_widen_concat::<m![QuarterSpan % 16, Head / 8], m![Head % 8]>()
            .vector_final()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit();
        let mut transposed = Transposed::<Chips>::new();
        device
            .sub
            .begin(kept.view())
            .fetch::<m![Head / 16, QuarterSpan % 16], m![Head % 16]>()
            .collect::<m![Head / 16, QuarterSpan % 16], m![Head % 16]>()
            .transpose::<m![Head / 16, QuarterSpan % 16 / 4, Head % 16], m![QuarterSpan % 4 # 16]>()
            .commit_trim::<m![QuarterSpan % 4]>()
            .commit_view({
                let channels = transposed
                    .view_mut()
                    .tile::<m![Channel], { Head::SIZE }, m![Channel = 128 #{!} Channel, QuarterSpan % 16]>(0);
                // SAFETY: the value channels are consecutive; only the axis is renamed.
                unsafe {
                    channels.reshape::<Chips, Cluster, Slices, m![Head #{!} Channel, QuarterSpan % 16]>()
                }
            });
        let mass = transposed
            .view_mut()
            .tile::<m![Channel], 8, m![Channel = 8 #{!} Channel, QuarterSpan % 16]>(Head::SIZE);
        // SAFETY: each mass channel holds the same visibility; only the broadcast axis is renamed.
        let mass = unsafe {
            mass.reshape::<Chips, Cluster, Slices, m![[8] #{!} Channel, QuarterSpan % 16]>()
        };
        device
            .sub
            .begin(seen.view())
            .fetch::<m![8, QuarterSpan % 16 / 16], m![QuarterSpan % 16]>()
            .collect::<m![8, QuarterSpan % 16 / 16], m![QuarterSpan % 16]>()
            .commit_trim::<m![QuarterSpan % 16]>()
            .commit_view(mass);
        transposed
    }
}

struct MultiplyQuarter;

impl<Chips: M> Op<(Weights<Chips>, ValueRegister<Chips>)> for MultiplyQuarter {
    type Output = Product<Chips>;

    /// As the full span's products: every row's weighted values and mass, summed over the group's
    /// key slices onto the row's own slice.
    fn forward(
        &self,
        device: &mut Device,
        (weights, value): (Weights<Chips>, ValueRegister<Chips>),
    ) -> Self::Output {
        let weights = weights.values;
        type Fetch = m![Rows % 16 / 2, Rows % 512 / 16, QuarterSpan % 16 / 16];
        type Steps = m![{ Fetch }, Channel / 8];
        type Sums = m![Rows % 16 / 2, Rows % 512 / 16, Channel / 8];
        let mut product = Product::<Chips>::new();
        device
            .main
            .begin(weights.view())
            .fetch::<Fetch, m![Rows % 2, QuarterSpan % 16]>()
            .collect::<m![{ Fetch }, Rows % 2], m![QuarterSpan % 16]>()
            .contract_outer::<Steps, m![Rows % 2, QuarterSpan % 16], _, _, _>(&value)
            .contract_packet::<m![Rows % 2]>()
            .contract_time::<Sums>()
            .contract_lane::<m![{ Sums }, Rows % 2], m![Channel % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<QuerySlices, m![Rows % 16 / 2, Channel / 8, Rows % 2]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .commit_trim::<m![Channel % 8]>()
            .commit_view(product.view_mut());
        product
    }
}

/// A unit's last trips when its last span holds no live key past its first quarter: the next unit
/// lands under the span before it, whose trip lands the quarter; Main scores the quarter and then
/// the next unit's first span while Sub weighs the span before; then the quarter.
pub(super) struct Finish<'a, U, S>(pub(super) core::marker::PhantomData<U>, pub(super) &'a S);

impl<
    Spans: AxisName,
    Pairs: AxisName,
    V: Visibility<Spans, Chips>,
    Chips: M,
    const SCALE: usize,
    const SHORT: usize,
    U: Quarters<Pairs>,
    F: FnOnce(&mut Device) -> Landed<Chips>,
    S: FnOnce(&mut Device, &Attended<Chips>),
>
    Op<(
        (Trip<Chips>, Query<Chips>, &mut super::Transposed<Chips>),
        (usize, F),
        S,
    )> for Finish<'_, U, Sweep<'_, Spans, Pairs, V, Chips, SCALE, SHORT>>
{
    type Output = Ready<Chips>;

    fn forward(
        &self,
        device: &mut Device,
        ((trip, rows, transposed), (unit, following), store): (
            (Trip<Chips>, Query<Chips>, &mut super::Transposed<Chips>),
            (usize, F),
            S,
        ),
    ) -> Ready<Chips> {
        let (key, value, visible, live) = (self.1.key, self.1.value, self.1.visible, self.1.live);
        let scale = const { f32::from_bits(SCALE as u32) };
        // Trip live - 3: span live - 2's scores and span live - 3's values, landing the quarter.
        let short = (
            U::quarter(device, key, unit, live - 1),
            U::quarter(device, value, unit, live - 1),
        );
        // The quarter's visibility lands ahead of the next unit, whose landings it would queue behind.
        let seen: Seen<Chips> = {
            let seen = visible
                .keys()
                .view()
                .tile::<m![Spans], 1, m![Spans = 1 # Spans, Span]>(live - 1)
                .tile::<m![Span], { QuarterSpan::SIZE }, m![Spans = 1 # Spans, Span = 512 # Span]>(
                    0,
                );
            // SAFETY: the tile's keys are the span's first quarter in order; only the axis is renamed.
            let seen =
                unsafe { seen.reshape::<Chips, m![Spans = 1 # Spans, QuarterSpan # Span]>() };
            let seen: DmTensor<bf16, Chips, m![2], Copies, m![QuarterSpan % 16]> =
                seen.to_dm(&mut device.tdma);
            // SAFETY: both clusters and every query group hold the same visibility; only broadcast
            // axes are named.
            unsafe { seen.reshape() }
        };
        // The next unit lands under this unit's spans; its first span's keys load ahead of the
        // quarter's scores, so Main scores that span while Sub weighs span live - 2, which the
        // short quarter would not hide.
        let Landed {
            rows: next_rows,
            keys,
            first,
            later,
            values: next_values,
        } = following(device);
        let Trip {
            score,
            scored,
            previous,
            values,
            softmax,
        } = trip;
        let top = Raise.forward(device, (&scored, previous, scale));
        let next = Calculate.forward(device, (score, &rows));
        let (weights, softmax) = Weigh.forward(device, (softmax, (scored, top), scale));
        let vreg = Register.forward(device, &*transposed);
        let product = Multiply.forward(device, (weights, vreg));
        visible.stage(device, &values, live - 2, transposed);
        drop(values);
        let score = LoadQuarter.forward(device, short.0);
        let (softmax, previous, _sum) = Absorb.forward(device, (softmax, product));
        let (scored, values) = (next, short.1);
        let next_score = LoadScore.forward(&mut device.sub, keys);
        let top = Raise.forward(device, (&scored, previous, scale));
        let quarter = CalculateQuarter.forward(device, (score, &rows));
        drop(rows);
        let next = Calculate.forward(device, (next_score, &next_rows));
        let (weights, softmax) = Weigh.forward(device, (softmax, (scored, top), scale));
        let vreg = Register.forward(device, &*transposed);
        let product = Multiply.forward(device, (weights, vreg));
        let cleared = VisibleQuarter.forward(device, (&values, seen));
        drop(values);
        let (softmax, previous, retired) = Absorb.forward(device, (softmax, product));
        let (rows, values) = (next_rows, next_values);
        // The quarter, after the next unit's first scores.
        let top = RaiseQuarter.forward(device, (&quarter, previous, scale));
        let (weights, softmax) = WeighQuarter.forward(device, (softmax, (quarter, top), scale));
        let vreg = RegisterQuarter.forward(device, &cleared);
        drop(cleared);
        let product = MultiplyQuarter.forward(device, (weights, vreg));
        {
            let first = first;
            visible.stage(device, &first, 0, transposed);
        }
        let (finished, sum) = {
            let OnlineSoftmax {
                max: (held, top),
                sum,
            } = softmax;
            let raised = Maximum.forward(device, &top);
            let factor = Decay.forward(device, (&held, &raised));
            drop((held, top, raised));
            let next = Accumulate.forward(&mut *device, (&sum, &product, &factor));
            drop((factor, product));
            let finished = {
                let softmax = OnlineSoftmax { max: (), sum: next };
                let sum = &softmax.sum;
                let ones = sum
                    .view()
                    .tile::<m![Channel], 8, m![Rows % 16, Channel = 8 # Channel]>(Head::SIZE);
                // SAFETY: every ones channel holds the row's mass.
                let mass = unsafe {
                    ones.reshape::<Chips, Cluster, QuerySlices, m![Rows % 16, [1 # 8] # Channel]>()
                };
                let total: VrfTensor<f32, Chips, Cluster, QuerySlices, m![Rows % 16, 1 # 8]> =
                    device
                        .sub
                        .begin(mass)
                        .fetch::<m![Rows % 16], m![1 # 8]>()
                        .collect::<m![Rows % 16], m![1 # 8]>()
                        .to_vrf();
                let values = sum
                    .view()
                    .tile::<m![Channel], { Head::SIZE }, m![Rows % 16, Channel = 128 # Channel]>(0);
                // SAFETY: the value channels are consecutive; only the axis is renamed.
                let values = unsafe {
                    values.reshape::<Chips, Cluster, QuerySlices, m![Rows % 16, Head # Channel]>()
                };
                device
                    .main
                    .begin(values)
                    .fetch::<m![Rows % 16, Head / 8], m![Head % 8]>()
                    .collect::<m![Rows % 16, Head / 8], m![Head % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Rows % 16, Head / 4], m![Head % 4]>()
                    .vector_fp_div(&total)
                    .vector_widen_concat::<m![Rows % 16, Head / 8], m![Head % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Head % 8 # 16]>()
                    .commit_trim::<m![Head % 8]>()
                    .commit()
            };
            (finished, sum)
        };
        // Retired sums keep their original allocation lifetimes through the unit's store.
        let _sums = (sum, retired);
        store(device, &finished);
        Ready {
            rows,
            scored: next,
            later,
            values,
        }
    }
}
