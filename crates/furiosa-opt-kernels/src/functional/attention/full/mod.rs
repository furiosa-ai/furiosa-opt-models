//! Dense attention over caller-supplied visible keys.

use super::flash;
use crate::functional::linear::{Linear, linear};
use crate::functional::shape::packed;
use crate::primitives::{Transport, contramap};
use crate::tensor::{Weight, hbm, memory::Transfer, prelude::*, view};
use core::borrow::Borrow;
use core::marker::PhantomData;

pub mod head;
pub mod paged;

/// A row's query, key and value columns, `W` each, in that order.
#[derive(Clone, Debug)]
pub struct Joint<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Joint<W> {
    const NAME: Ident = Ident::new("Joint");
    const SIZE: usize = 3 * W::SIZE;
}

/// The `weight` of a joint projection, [`Joint`] rows of coefficients held as `P`; a load orders the
/// head-major rows by part, pairing query and key features by `Rotated`, each chip its heads.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct JointWeight<P, Head, Rotated = Head> {
    pub parts: P,
    order: PhantomData<fn() -> (Head, Rotated)>,
}

impl<P, Head, Rotated> JointWeight<P, Head, Rotated> {
    pub const fn new(parts: P) -> Self {
        Self {
            parts,
            order: PhantomData,
        }
    }
}

/// Rows projected once into query, key and value columns, each returned as rows.
impl<In: AxisName, W: AxisName, R: AxisName, Chips: M, T, Head, Rotated> Linear
    for (
        &HbmTensor<bf16, Chips, m![R, In]>,
        &JointWeight<Weight<In, Joint<W>, Chips, T>, Head, Rotated>,
        &(),
    )
where
    T: Borrow<HbmTensor<bf16, Chips, m![{ Symbol<Joint<W>> }, In]>>,
{
    type Output = (
        HbmTensor<bf16, Chips, m![R, W]>,
        HbmTensor<bf16, Chips, m![R, W]>,
        HbmTensor<bf16, Chips, m![R, W]>,
    );

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, weight, bias) = self;
        let mut parts = [hbm(), hbm(), hbm()];
        linear(device, (input, weight.parts.tensor(), bias, &mut parts));
        let [query, key, value] = parts;
        (query, key, value)
    }
}

#[derive(Clone, Debug)]
struct KeyRows<Spans>(PhantomData<Spans>);

impl<Spans: AxisName> AxisName for KeyRows<Spans> {
    const NAME: Ident = Ident::new("Keys");
    const SIZE: usize = Spans::SIZE * flash::Span::SIZE;
}

/// How many whole `Of`s an `All` holds.
#[derive(Clone, Debug)]
pub struct Pieces<All, Of>(PhantomData<(All, Of)>);

impl<All: AxisName, Of: AxisName> AxisName for Pieces<All, Of> {
    const NAME: Ident = Ident::new("Pieces");
    const SIZE: usize = {
        assert!(All::SIZE.is_multiple_of(Of::SIZE));
        All::SIZE / Of::SIZE
    };
}

#[derive(Clone, Debug)]
struct Run<const N: usize>;

impl<const N: usize> AxisName for Run<N> {
    const NAME: Ident = Ident::new("Run");
    const SIZE: usize = N;
}

/// One span's rows, as a text envelope holds them.
pub(crate) type Text<const LIVE: usize, const ROWS: usize> = packed::Span<LIVE, ROWS>;

pub(crate) mod heads;

impl<const LIVE: usize, const ROWS: usize> Text<LIVE, ROWS> {
    /// Copies the span's rows into `tokens` as its keys from key `to`.
    pub(crate) fn spread<Spans: AxisName, W: AxisName, Chips: M>(
        device: &mut Device,
        rows: &HbmTensor<bf16, Chips, m![{ Symbol<Self> }, W]>,
        tokens: &mut flash::Tokens<Spans, flash::HeadPairs<W>, Chips>,
        to: usize,
    ) {
        type R<const LIVE: usize, const ROWS: usize> = Symbol<Text<LIVE, ROWS>>;
        use super::flash::{Duo, Head, HeadPairs};
        type P<W> = Symbol<HeadPairs<W>>;
        type K<Spans> = Symbol<KeyRows<Spans>>;
        type L<const N: usize> = Symbol<Run<N>>;
        // A row is its heads in order, two a pair.
        let source = view::tile::<
            m![{ R<LIVE, ROWS> }],
            ROWS,
            m![{ R<LIVE, ROWS> } = ({ L<ROWS> }) # ({ R<LIVE, ROWS> }), { P<W> }, Duo, Head],
            _,
        >(
            view::relabel::<HbmTensorView<_, Chips, m![{ R<LIVE, ROWS> }, { P<W> }, Duo, Head]>, _>(
                rows.view(),
            ),
            0,
        );
        // The tile's rows are the run's in order; only the row axis is renamed.
        let source = view::relabel::<
            HbmTensorView<_, Chips, m![{ L<ROWS> } # ({ R<LIVE, ROWS> }), { P<W> }, Duo, Head]>,
            _,
        >(source);
        // A head's keys of every span are its keys in order.
        let target = view::tile::<
            m![{ K<Spans> }],
            ROWS,
            m![ { P<W> }, Duo, { K<Spans> } = ({ L<ROWS> }) #{!} ({ K<Spans> }), Head ],
            _,
        >(
            view::relabel::<HbmTensorViewMut<_, Chips, m![{ P<W> }, Duo, { K<Spans> }, Head]>, _>(
                tokens.view_mut(),
            ),
            to,
        );
        // The tile's keys are the run's in order; only the key axis is renamed.
        let target = view::relabel::<
            HbmTensorViewMut<_, Chips, m![{ P<W> }, Duo, { L<ROWS> } #{!} ({ K<Spans> }), Head]>,
            _,
        >(target);
        contramap::<_, { Transport::Tdma }, (), _>(device, (source, target));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::functional::attention::flash::{KeyCount, Span as KeySpan, Visible};
    use crate::functional::attention::{Flash, Rows, Strategy};
    use crate::functional::normalization::tests::random;
    use crate::modules::attention::dot_product::DotProduct;
    use crate::modules::linear::Linear;
    use crate::modules::normalization::head::HeadNorm;
    use crate::tensor::{Parameter, scalar::F32};
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;
    use std::f32::consts::FRAC_1_SQRT_2;

    struct Fixture;

    axes![
        Head = 128,
        Width = 7168,
        Count = 512,
        Shard = 1792,
        Sharded = 2048,
        TileWidth = 2048,
        ShortHead = 64
    ];

    axes![
        Input = 5376,
        Bundle = 128,
        Double = 256,
        Query = 7168,
        Local = 1792
    ];

    impl Fixture {
        async fn fused_parts<R: AxisName, W: AxisName>() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(project_joint.topology());
            let weight = HostTensor::<bf16, m![{ Symbol<Joint<W>> }, Input]>::from_vec(random(
                Joint::<W>::SIZE * Input::SIZE,
                7,
            ))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let rows: Rows<bf16, R, Input> =
                HostTensor::<bf16, m![R, Input]>::from_vec(random(R::SIZE * Input::SIZE, 11))
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
            let projection = Linear::new(JointWeight::new(Parameter::new(weight)), ());
            let whole: Vec<bf16> = launch(project_joint, (&mut device, &projection, &rows))
                .await
                .unwrap()
                .to_host::<m![R, { Symbol<Joint<W>> }]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let (query, key, value): (Rows<bf16, R, W>, Rows<bf16, R, W>, Rows<bf16, R, W>) =
                launch(project_parts, (&mut device, &projection, &rows))
                    .await
                    .unwrap();
            for (part, rows) in [query, key, value].into_iter().enumerate() {
                let got = rows
                    .to_host::<m![R, W]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                for (at, value) in got.iter().enumerate() {
                    let (row, column) = (at / W::SIZE, at % W::SIZE);
                    let want = whole[row * Joint::<W>::SIZE + part * W::SIZE + column];
                    assert_eq!(
                        value.to_bits(),
                        want.to_bits(),
                        "part {part} row {row} column {column}"
                    );
                }
            }
        }
    }

    impl Fixture {
        async fn heads_normalize_alone<Width: AxisName, Count: AxisName, Head: AxisName>() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let inputs: Vec<bf16> = random(Count::SIZE * Width::SIZE, 0x2545_f491_4f6c_dd1d)
                .iter()
                .enumerate()
                .map(|(index, v)| {
                    bf16::from_f32(v.to_f32() * (1 << (index / Head::SIZE % 10)) as f32)
                })
                .collect();
            let weight: Vec<f32> = random(Head::SIZE, 0x9e37_79b9_7f4a_7c15)
                .iter()
                .map(|v| v.to_f32())
                .collect();
            let norm = HeadNorm {
                weight: HostTensor::<f32, m![Head]>::from_vec(weight.clone())
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                epsilon: HostTensor::<f32, m![1]>::from_vec(vec![1e-5])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                head: PhantomData,
            };
            let input = HostTensor::<bf16, m![Count, Width]>::from_vec(inputs.clone())
                .to_hbm::<m![1], m![Count, Width]>(&mut device.pdma)
                .await
                .unwrap();
            let row_major = launch(normalized, (&mut device, &norm, &input))
                .await
                .unwrap()
                .to_host::<m![Count, Width]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let major = HostTensor::<bf16, m![Count, Width]>::from_vec(inputs.clone())
                .to_hbm::<m![1], m![Width / ({ Symbol<Head> }), Count, Width % ({ Symbol<Head> })]>(
                    &mut device.pdma,
                )
                .await
                .unwrap();
            let ordinary = launch(normalized_major, (&mut device, &norm, &major))
                .await
                .unwrap();
            let outputs = [
                row_major,
                ordinary
                    .to_host::<m![Count, Width]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec(),
            ];
            for (variant, output) in outputs.iter().enumerate() {
                for (head, values) in inputs.chunks_exact(Head::SIZE).enumerate() {
                    let mean = values
                        .iter()
                        .map(|v| f64::from(v.to_f32()).powi(2))
                        .sum::<f64>()
                        / Head::SIZE as f64;
                    let inverse = 1.0 / (mean + 1e-5).sqrt();
                    for (dim, value) in values.iter().enumerate() {
                        let expected = f64::from(value.to_f32()) * inverse * f64::from(weight[dim]);
                        let got = f64::from(output[head * Head::SIZE + dim].to_f32());
                        assert!(
                            (got - expected).abs() <= expected.abs() / 128.0 + 1e-3,
                            "variant {variant} row {} head {} dim {dim}: {got} vs {expected}",
                            head / (Width::SIZE / Head::SIZE),
                            head % (Width::SIZE / Head::SIZE),
                        );
                    }
                }
            }
        }
    }
    axes![PairWidth = 256, Three = 3, Two = 2];

    /// The score multiplier of 128-wide heads, `1 / sqrt(128)`.
    const INVERSE_ROOT: usize = (FRAC_1_SQRT_2 / 8.0).to_bits() as usize;

    type Envelope = Text<128, 128>;

    #[device(chip = 1)]
    fn project_joint<R: AxisName, W: AxisName>(
        device: &mut Device,
        projection: &Linear<JointWeight<Weight<Input, Joint<W>>, Head>>,
        rows: &Rows<bf16, R, Input>,
    ) -> Rows<bf16, R, Joint<W>> {
        linear(device, (rows, &projection.weight.parts, &()))
    }

    #[device(chip = 1)]
    fn project_parts<R: AxisName, W: AxisName>(
        device: &mut Device,
        projection: &Linear<JointWeight<Weight<Input, Joint<W>>, Head>>,
        rows: &Rows<bf16, R, Input>,
    ) -> (Rows<bf16, R, W>, Rows<bf16, R, W>, Rows<bf16, R, W>) {
        Module::forward(projection, device, rows)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn fused_parts_are_the_joint_columns() {
        Fixture::fused_parts::<Bundle, Query>().await;
    }

    #[device(chip = 1)]
    fn normalized<W: AxisName, C: AxisName, H: AxisName>(
        device: &mut Device,
        norm: &HeadNorm<H>,
        input: &Rows<bf16, C, W>,
    ) -> Rows<bf16, C, W> {
        Module::forward(norm, device, input)
    }

    #[device(chip = 1)]
    fn normalized_major<W: AxisName, C: AxisName, H: AxisName>(
        device: &mut Device,
        norm: &HeadNorm<H>,
        input: &heads::tiles::Major<C, W, H, m![1]>,
    ) -> heads::tiles::Major<C, W, H, m![1]> {
        Module::forward(norm, device, input)
    }

    /// Each head of each row is RMS-normalized alone, as the FP64 definition rounded once to BF16;
    /// a row's heads differ in magnitude by up to 2^9, so a statistic shared across heads fails.
    #[tokio::test(flavor = "current_thread")]
    async fn normalizes_each_head_alone() {
        Fixture::heads_normalize_alone::<Width, Count, Head>().await;
        Fixture::heads_normalize_alone::<Shard, Sharded, Head>().await;
        Fixture::heads_normalize_alone::<TileWidth, Sharded, ShortHead>().await;
    }

    #[device(chip = 1)]
    fn text_attended(
        device: &mut Device,
        (query, key, value): (
            &Rows<bf16, Envelope, PairWidth>,
            &Rows<bf16, Envelope, PairWidth>,
            &Rows<bf16, Envelope, PairWidth>,
        ),
        visible: &Visible<Three>,
        live: &KeyCount<Three>,
    ) -> Rows<bf16, Envelope, PairWidth> {
        Module::forward(
            &DotProduct::<
                PhantomData<Two>,
                F32<INVERSE_ROOT>,
                { Strategy::Items },
                { Flash::SinglePass },
            >::default(),
            device,
            (query, key, value, (visible, live)),
        )
    }
    /// Every live row of a text envelope attends its live keys alone, against an FP64 softmax with
    /// BF16-rounded scores; pad rows are four times larger, so a leak shows.
    #[tokio::test(flavor = "current_thread")]
    async fn text_rows_attend_the_live_keys() {
        const LIVE: usize = 77;
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(text_attended.topology());
        let (rows, width, head) = (Envelope::SIZE, PairWidth::SIZE, 128);
        let operand = |seed: u64, gain: f32| -> Vec<bf16> {
            random(rows * width, seed)
                .into_iter()
                .enumerate()
                .map(|(at, x)| {
                    let pad = if at / width < LIVE { 1.0 } else { 4.0 };
                    bf16::from_f32(x.to_f32() * gain * pad)
                })
                .collect()
        };
        let (q, k, v) = (
            operand(0x9e37_79b9_7f4a_7c15, 8.0),
            operand(0x2545_f491_4f6c_dd1d, 1.0),
            operand(0x1405_7b7e_f767_814f, 1.0),
        );
        let upload = async |device: &mut Device, values: &[bf16]| {
            HostTensor::<bf16, m![Envelope, PairWidth]>::from_vec(values.to_vec())
                .to_hbm::<m![1], m![Envelope, PairWidth]>(&mut device.pdma)
                .await
                .unwrap()
        };
        let visible: Visible<Three> = HostTensor::<bf16, m![Three, KeySpan]>::from_vec(
            (0..3 * 2048)
                .map(|at| bf16::from_f32(if at < LIVE { 1.0 } else { 0.0 }))
                .collect::<Vec<_>>(),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let live = KeyCount::upload(&mut device, Three::SIZE * KeySpan::SIZE)
            .await
            .unwrap();
        let operands = (
            upload(&mut device, &q).await,
            upload(&mut device, &k).await,
            upload(&mut device, &v).await,
        );
        let got = launch(
            text_attended,
            (
                &mut device,
                (&operands.0, &operands.1, &operands.2),
                &visible,
                &live,
            ),
        )
        .await
        .unwrap()
        .to_host::<m![Envelope, PairWidth]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
        let at = |t: &[bf16], row: usize, h: usize, d: usize| {
            f64::from(t[row * width + h * head + d].to_f32())
        };
        let scale = f64::from(f32::from_bits(INVERSE_ROOT as u32));
        let (mut error, mut norm) = (0.0f64, 0.0f64);
        for h in 0..2 {
            for row in 0..LIVE {
                let scores: Vec<f64> = (0..LIVE)
                    .map(|key| {
                        let dot: f64 = (0..head)
                            .map(|d| at(&q, row, h, d) * at(&k, key, h, d))
                            .sum();
                        scale * f64::from(bf16::from_f32(dot as f32).to_f32())
                    })
                    .collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let mass: f64 = weights.iter().sum();
                for d in 0..head {
                    let want = weights
                        .iter()
                        .enumerate()
                        .map(|(key, w)| w * at(&v, key, h, d))
                        .sum::<f64>()
                        / mass;
                    let found = at(&got, row, h, d);
                    assert!(found.is_finite(), "row {row} head {h} channel {d}: {found}");
                    error += (found - want).powi(2);
                    norm += want.powi(2);
                }
            }
        }
        let relative = (error / norm).sqrt();
        eprintln!("text attention: relative L2 {relative:.3e}");
        assert!(relative < 1e-2, "relative L2 {relative}");
    }
}

#[cfg(test)]
mod envelope_tests {
    //! Replicated refiner attention with one 2048-row envelope and explicit scattered key visibility.
    //!
    //! Synthetic finite Q/K/V exercise all 56 heads on every chip. Both single-pass and ordinary
    //! attention use the shared envelope preparation and are checked against independent FP64
    //! softmax values. This is an attention boundary contract, not an owning-refiner execution test.

    use crate::Module;
    use crate::functional::attention::flash::{Head, KeyCount, Span, Visible};
    use crate::functional::attention::{Flash, Strategy};
    use crate::functional::collective::Shard;
    use crate::functional::shape::packed;
    use crate::modules::attention::dot_product::DotProduct;
    use crate::tensor::scalar::F32;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;
    use std::marker::PhantomData;

    axes![Width = 7168, Heads = 56, Spans = 3];

    type Envelope = packed::Span<2048, 2048>;
    type Chips = m![{ Symbol<Shard<4>> }];
    type Rows = packed::Rows<Envelope, Width, Chips>;
    type Mask = Visible<Spans, Chips>;
    type Operands<'a, B> = (&'a Rows, &'a Rows, &'a Rows, &'a Mask, &'a B);

    const SCALE: usize = (std::f32::consts::FRAC_1_SQRT_2 / 8.).to_bits() as usize;
    const KEY_BOUND: usize = 6144;
    const CLASSES: usize = 7;
    // Existing permanent attention gates use a 1e-2 relative RMS bound.
    const LIMIT: f64 = 1e-2;

    #[derive(Clone, Copy, Debug)]
    struct Case {
        valid: usize,
        scattered: bool,
        uniform: bool,
    }

    #[device(chip = 4)]
    fn attend<A, B>(
        device: &mut Device,
        attention: &A,
        (q, k, v, mask, bound): Operands<'_, B>,
    ) -> Rows
    where
        A: DeviceSend,
        A: for<'a> Module<(&'a Rows, &'a Rows, &'a Rows, (&'a Mask, &'a B)), Output = Rows>,
        B: DeviceSend,
    {
        attention.forward(device, (q, k, v, (mask, bound)))
    }

    fn amplitude(chip: usize, row: usize, head: usize, uniform: bool) -> bf16 {
        let integer = (row % CLASSES) as i32 - 3 + (head % 3) as i32 - (chip % 2) as i32;
        bf16::from_f32(if uniform { 0. } else { integer as f32 * 4. })
    }

    fn key(row: usize, valid: usize, channel: usize) -> bf16 {
        let value = if channel != 0 {
            0.
        } else if row < valid {
            [-1., -0.5, 0.5, 1.][row % 4]
        } else {
            // Distracting padding is finite, and would dominate an accidentally unmasked key.
            6. + (row % 3) as f32
        };
        bf16::from_f32(value)
    }

    fn value(chip: usize, row: usize, head: usize, channel: usize, valid: usize) -> bf16 {
        let base = (32 + (chip * 5 + head * 3 + channel * 7) % 29) as f32 / 64.;
        let part = [-3., -1., 1., 3.][row % 4] / 16.;
        bf16::from_f32(base + part + if row < valid { 0. } else { 16. })
    }

    fn visible(case: Case, position: usize) -> bool {
        if case.scattered {
            // First/last keys of all three spans. A token-count bound would miss later spans.
            [0, 2047, 2048, 4095, 4096, 6143].contains(&position)
        } else {
            position < case.valid
        }
    }

    async fn upload(device: &mut Device, target: &mut Rows, case: Case, term: usize) {
        let values = (0..4).flat_map(|chip| {
            (0..Envelope::SIZE).flat_map(move |row| {
                (0..Width::SIZE).map(move |column| {
                    let (head, channel) = (column / Head::SIZE, column % Head::SIZE);
                    match term {
                        0 if channel == 0 => amplitude(chip, row, head, case.uniform),
                        0 => bf16::from_f32(0.),
                        1 => key(row, case.valid, channel),
                        _ => value(chip, row, head, channel, case.valid),
                    }
                })
            })
        });
        HostTensor::<bf16, m![{ Chips }, Envelope, Width]>::from_vec(values)
            .to_hbm(&mut device.pdma)
            .output(target)
            .await
            .unwrap();
    }

    // The source formula has four key/value classes. Count actual visible key positions, including
    // repeated source rows in later spans; no production packing or attention helper is used here.
    fn oracle(case: Case) -> Vec<f64> {
        let mut counts = [0usize; 4];
        for position in 0..KEY_BOUND {
            if visible(case, position) {
                counts[position % Envelope::SIZE % 4] += 1;
            }
        }
        assert!(counts.iter().sum::<usize>() > 0);
        let mut result = Vec::with_capacity(4 * Heads::SIZE * CLASSES * Head::SIZE);
        for chip in 0..4 {
            for head in 0..Heads::SIZE {
                for class in 0..CLASSES {
                    let q = f64::from(amplitude(chip, class, head, case.uniform).to_f32());
                    let masses: [f64; 4] = std::array::from_fn(|kind| {
                        let k = f64::from(key(kind, 2048, 0).to_f32());
                        counts[kind] as f64
                            * (q * k * f64::from(f32::from_bits(SCALE as u32))).exp()
                    });
                    let denominator = masses.iter().sum::<f64>();
                    for channel in 0..Head::SIZE {
                        let numerator = (0..4)
                            .map(|kind| {
                                masses[kind]
                                    * f64::from(value(chip, kind, head, channel, 2048).to_f32())
                            })
                            .sum::<f64>();
                        result.push(numerator / denominator);
                    }
                }
            }
        }
        result
    }

    fn check(actual: &[bf16], expected: &[f64], case: Case, variant: &str) {
        assert_eq!(actual.len(), 4 * Envelope::SIZE * Width::SIZE);
        for chip in 0..4 {
            for row in 0..Envelope::SIZE {
                for head in 0..Heads::SIZE {
                    let mut error = 0.;
                    let mut square = 0.;
                    for channel in 0..Head::SIZE {
                        let at = ((chip * Heads::SIZE + head) * CLASSES + row % CLASSES)
                            * Head::SIZE
                            + channel;
                        let want = expected[at];
                        let column = head * Head::SIZE + channel;
                        let got = f64::from(
                            actual[(chip * Envelope::SIZE + row) * Width::SIZE + column].to_f32(),
                        );
                        assert!(
                            got.is_finite(),
                            "{variant} {case:?} chip={chip} row={row} head={head} channel={channel}"
                        );
                        error += (got - want).powi(2);
                        square += want.powi(2);
                    }
                    let relative = (error / square).sqrt();
                    assert!(
                        relative <= LIMIT,
                        "{variant} {case:?} chip={chip} row={row} head={head} relative_RMS={relative}, limit={LIMIT}"
                    );
                }
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn compact_and_ordinary_refiner_envelopes_preserve_masks_and_values() {
        let _lease = crate::tests::DEVICE.lock().await;
        const {
            assert!(
                Heads::SIZE * Head::SIZE == Width::SIZE && Spans::SIZE * Span::SIZE == KEY_BOUND
            )
        };
        let mut device = crate::tests::open(Topology { chips: 4, pes: 8 });
        let mut q = Rows::alloc(&device).unwrap();
        let mut k = Rows::alloc(&device).unwrap();
        let mut v = Rows::alloc(&device).unwrap();
        let mut mask = Mask::alloc(&device).unwrap();
        let bound = KeyCount::<Spans, Chips>::upload(&mut device, KEY_BOUND)
            .await
            .unwrap();
        let single_pass = DotProduct::<
            PhantomData<Heads>,
            F32<SCALE>,
            { Strategy::Items },
            { Flash::SinglePass },
        >::default();
        let mut cases: Vec<_> = [128, 129, 511, 1025, 2047, 2048, 1, 128, 2048, 129, 128]
            .into_iter()
            .enumerate()
            .map(|(index, valid)| Case {
                valid,
                scattered: false,
                uniform: index == 0,
            })
            .collect();
        cases.insert(
            6,
            Case {
                valid: 2048,
                scattered: true,
                uniform: false,
            },
        );
        for case in cases {
            upload(&mut device, &mut q, case, 0).await;
            upload(&mut device, &mut k, case, 1).await;
            upload(&mut device, &mut v, case, 2).await;
            HostTensor::<bf16, m![{ Chips }, Spans, Span]>::from_vec((0..4).flat_map(|_| {
                (0..KEY_BOUND).map(|position| bf16::from_f32(f32::from(visible(case, position))))
            }))
            .to_hbm(&mut device.pdma)
            .output(&mut mask)
            .await
            .unwrap();
            let expected = oracle(case);
            let output = launch(
                attend,
                (&mut device, &single_pass, (&q, &k, &v, &mask, &bound)),
            )
            .await
            .unwrap();
            output.ready().await.unwrap();
            let values = output
                .to_host::<m![{ Chips }, Envelope, Width]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            check(&values, &expected, case, "single-pass");
            drop(output);
        }
    }
}
