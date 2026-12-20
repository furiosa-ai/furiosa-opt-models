//! Cross-attention over one key span with 128 features per head.

use super::{
    Attended, Calculate, Channel, ChannelMajor, Duo, Groups, Head, Key, Last, LoadScore,
    OnlineSoftmax, Queries, Register, Rows, Span, Tail, TailRows, Tokens as FullTokens, Transpose,
    Unit, Whole,
};
use crate::Op;
use crate::tensor::axis::Single;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

axes![Keys = 512];
/// This operation consumes exactly the first quarter of one packed key span.
pub(crate) const KEY_ROWS: usize = Keys::SIZE;
const KEYS_PER_SLICE: usize = KEY_ROWS / 32;
/// Exactly the 512 keys consumed by this kernel, with no unused 1,536-row suffix.
pub(crate) type Tokens<Pairs, Chips> = FullTokens<Single, Pairs, Chips, Keys>;

type Inputs<'a, R, Pairs, Chips> = (
    &'a Queries<R, Pairs, Chips>,
    &'a Tokens<Pairs, Chips>,
    &'a Tokens<Pairs, Chips>,
);

/// Retain only the prefix each head consumes, preserving head-major row order.
pub(crate) fn compact<Pairs: AxisName, Chips: M>(
    device: &mut Device,
    source: &FullTokens<Single, Pairs, Chips>,
) -> Tokens<Pairs, Chips> {
    let prefix = source
        .view()
        .tile::<m![Span], { KEY_ROWS }, m![Pairs, Duo, Single, Span = { KEY_ROWS } # Span, Head]>(
            0,
        );
    // SAFETY: only the 512-row storage axis is renamed; every head keeps its first 512 rows.
    let prefix = unsafe { prefix.reshape::<Chips, m![Pairs, Duo, Single, Keys # Span, Head]>() };
    let mut compact: Tokens<Pairs, Chips> = HbmTensor::new();
    prefix.to_hbm_view(&mut device.tdma, compact.view_mut());
    compact
}



/// Attend each query to exactly the first KEY_ROWS packed keys. Every key participates.
/// The FP32 scores round to BF16 before scaling, and the softmax statistics
/// and value products accumulate in FP32.
pub(crate) fn attend<R: AxisName, Pairs: AxisName, Chips: M>(
    device: &mut Device,
    query: &Queries<R, Pairs, Chips>,
    key: &Tokens<Pairs, Chips>,
    value: &Tokens<Pairs, Chips>,
    scale: f32,
) -> Queries<R, Pairs, Chips> {
    const {
        assert!(R::SIZE >= TailRows::SIZE && Pairs::SIZE > 0);
        assert!(R::SIZE >= Rows::SIZE || Pairs::SIZE >= <Tail as Unit<Pairs>>::PAIRS);
    }
    let mut output = HbmTensor::new();
    if const { R::SIZE < Rows::SIZE } {
        // With few video rows, use four head pairs per 1,024-row tile. The
        // last overlapping tile writes identical values for repeated queries.
        for tile in 0..R::SIZE.div_ceil(TailRows::SIZE) {
            let from = (tile * TailRows::SIZE).min(R::SIZE - TailRows::SIZE);
            attend_tile::<Tail, _, _, _>(device, (query, key, value), scale, (&mut output, from));
        }
    } else {
        let tail = const {
            R::SIZE % Rows::SIZE == TailRows::SIZE && Pairs::SIZE >= <Tail as Unit<Pairs>>::PAIRS
        };
        let tiles = if tail {
            R::SIZE / Rows::SIZE
        } else {
            R::SIZE.div_ceil(Rows::SIZE)
        };
        for tile in 0..tiles {
            let from = (tile * Rows::SIZE).min(R::SIZE - Rows::SIZE);
            attend_tile::<Whole, _, _, _>(device, (query, key, value), scale, (&mut output, from));
        }
        if tail {
            attend_tile::<Tail, _, _, _>(
                device,
                (query, key, value),
                scale,
                (&mut output, R::SIZE - TailRows::SIZE),
            );
        }
    }
    output
}

fn attend_tile<U: Unit<Pairs>, R: AxisName, Pairs: AxisName, Chips: M>(
    device: &mut Device,
    (query, key, value): Inputs<'_, R, Pairs, Chips>,
    scale: f32,
    (output, from): (&mut Queries<R, Pairs, Chips>, usize),
) {
    for unit in 0..Pairs::SIZE.div_ceil(U::PAIRS) {
        let query = U::queries(device, query, from, unit);
        let key = U::tokens::<Single, Chips, Keys, KEYS_PER_SLICE, { Keys::SIZE }, _>(
            device, key, unit, 0,
        );
        let value = U::tokens::<Single, Chips, Keys, KEYS_PER_SLICE, { Keys::SIZE }, _>(
            device, value, unit, 0,
        );
        let score = LoadScore.forward(device, key);
        let scored = Calculate.forward(device, (score, &query));
        drop(query);
        // A complete span needs only a transpose and unit mass channels.
        let mut value_layout = ChannelMajor::<Chips, Groups, Channel, Keys, KEYS_PER_SLICE>::new();
        value_layout
            .view_mut()
            .tile::<m![Channel], 16, m![Channel = 16 #{!} Channel, Keys % { KEYS_PER_SLICE }]>(
                Head::SIZE,
            )
            .memset(const { bf16::from_f32(1.0) }, &mut device.sub);
        Transpose::<{ Head::SIZE }>.forward(device, (&value, &mut value_layout));
        let mut transposed = ChannelMajor::<Chips>::new();
        let (softmax, previous) = OnlineSoftmax::start(device);
        let register =
            |device: &mut Device, _: &ChannelMajor<Chips>| Register.forward(device, &value_layout);
        let stage = |_: &mut Device, _: &Key<Chips>, _: &mut ChannelMajor<Chips>| {};
        Last::<Head, { Head::SIZE }>(PhantomData).forward(
            device,
            (
                (softmax, (scored, previous), scale),
                (register, ()),
                ((), stage, &mut transposed),
                |device: &mut Device, attended: &Attended<Chips>| {
                    U::store(device, attended, (&mut *output, from), unit)
                },
            ),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::attention::flash::{Duo, HeadPairs};
    use crate::ops::attention::full::{PackInputs, PackKeys, PackPlan};
    use crate::ops::collective::{AllGather, Pieces};
    use crate::tensor::parallel::{Parallel, Shard};
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Local = 128, Width = 1024, VideoRows = 1280];
    type Chips = m![{ Symbol<Shard<4>> }];
    type Pairs = HeadPairs<Width>;
    type Prompt = HbmTensor<bf16, Chips, m![Local, Width]>;
    type Packing = PackInputs<Pieces<Local, 4>, Single, Chips, 1>;
    type Video = Queries<VideoRows, Pairs, Chips>;
    const SCALE: f32 = std::f32::consts::FRAC_1_SQRT_2 / 8.0;

    #[test]
    fn retained_prompt_storage_has_exactly_the_attended_prefix_per_head() {
        type Full = m![Pairs, Duo, Single, Span, Head];
        type Compact = m![Pairs, Duo, Single, Keys, Head];
        assert_eq!(Compact::SIZE * 4, Full::SIZE);
        assert_eq!(Keys::SIZE, 512);
        // Each head keeps its own 512-row prefix, not the first 512 rows of a flattened buffer.
        let source: Vec<usize> = (0..Full::SIZE).collect();
        let retained: Vec<usize> = source
            .chunks_exact(Span::SIZE * Head::SIZE)
            .flat_map(|head| head[..KEY_ROWS * Head::SIZE].iter().copied())
            .collect();
        assert_eq!(retained.len(), Compact::SIZE);
        for (head, values) in retained.chunks_exact(KEY_ROWS * Head::SIZE).enumerate() {
            assert_eq!(values[0], head * Span::SIZE * Head::SIZE);
            assert_eq!(
                values[values.len() - 1],
                head * Span::SIZE * Head::SIZE + KEY_ROWS * Head::SIZE - 1
            );
        }
    }

    #[device(chip = 4)]
    fn attend_prompt(
        device: &mut Device,
        query: &Video,
        key: &Prompt,
        value: &Prompt,
        inputs: &Packing,
    ) -> Video {
        let plan = inputs.read();
        let work = plan.source_work();
        let gather = AllGather::<Parallel<4>>::default();
        let key = gather.forward(device, key);
        let value = gather.forward(device, value);
        let pack = PackKeys::<Single>::default();
        let key = pack.forward(device, (work.with(&key), &plan));
        let value = pack.forward(device, (work.with(&value), &plan));
        let key = compact(device, &key);
        let value = compact(device, &value);
        attend(device, query, &key, &value, SCALE)
    }

    /// Only the last key of each gathered part has a nonzero score and value.
    #[tokio::test(flavor = "current_thread")]
    async fn attends_to_every_gathered_part_including_the_last_key() {
        type QueryShape = m![{ Chips }, VideoRows, Pairs, Duo, Head];
        type PromptShape = m![{ Chips }, Local, Width];
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(attend_prompt.topology());
        let plan = PackPlan::try_from_runs(0..512, [(0..512, 0..512)]).unwrap();
        let inputs = Packing::upload(&mut device, &plan).await.unwrap();
        let amplitude = |at: usize| (3 + at % 7) as f32;
        let feature = |column: usize| (1 + column % 127) as f32 / 128.0;
        let mut q = vec![bf16::from_f32(0.0); QueryShape::SIZE];
        for (at, head) in q.chunks_exact_mut(Head::SIZE).enumerate() {
            head[0] = bf16::from_f32(amplitude(at));
        }
        let mut k = vec![bf16::from_f32(0.0); PromptShape::SIZE];
        let mut v = k.clone();
        for part in 0..Chips::SIZE {
            let last = ((part + 1) * Local::SIZE - 1) * Width::SIZE;
            for column in 0..Width::SIZE {
                if column % Head::SIZE == 0 {
                    k[last + column] = bf16::from_f32(8.0);
                }
                v[last + column] = bf16::from_f32((1 << part) as f32 * feature(column));
            }
        }
        let query = HostTensor::<bf16, QueryShape>::from_vec(q)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let key = HostTensor::<bf16, PromptShape>::from_vec(k)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let value = HostTensor::<bf16, PromptShape>::from_vec(v)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(attend_prompt, (&mut device, &query, &key, &value, &inputs))
            .await
            .unwrap()
            .to_host::<QueryShape>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();

        // The marked keys have equal weight and values proportional to 1, 2, 4, 8.
        // Every other key adds one to the denominator and zero to the numerator.
        // Exact dot products leave two BF16 roundings, on the weights and the final result.
        let heads = Width::SIZE / Head::SIZE;
        for (at, values) in output.chunks_exact(Head::SIZE).enumerate() {
            let (row, head) = (at / heads, at % heads);
            let marked = Chips::SIZE;
            let weight = (f64::from(amplitude(at)) * 8.0 * f64::from(SCALE)).exp();
            let mass = (KEY_ROWS - marked) as f64 + marked as f64 * weight;
            let factor = ((1 << marked) - 1) as f64 * weight / mass;
            for (channel, actual) in values.iter().enumerate() {
                let expected = factor * f64::from(feature(head * Head::SIZE + channel));
                let actual = f64::from(actual.to_f32());
                assert!(
                    (actual - expected).abs() < 1e-2 * expected,
                    "row {row}, head {head}, channel {channel}: {actual} vs {expected}"
                );
            }
        }
    }
}
