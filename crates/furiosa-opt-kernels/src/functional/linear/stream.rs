//! A projection onto more outputs than data memory holds, such as a vocabulary: each slice keeps
//! one pass of its block of weight rows at a time, and each pass issues the next pass's weights
//! before its own contraction, so the weights stream under the compute.
//!
//! - A pass's logits, each plus its bias, go to a consumer while the pass is live: argmax's
//!   candidates, or the rows' scores in HBM.
//! - Every row of the input's envelope is projected. Candidates stage the rows' lanes once a
//!   call; scores stage a 32-row tile's lanes each pass, the most a transposition takes.

use crate::Module;
use crate::functional::embedding::gather;
use crate::functional::linear::argmax::Candidates;
use crate::functional::linear::{Affine, Groups, kernel};
use crate::functional::normalization;
use crate::functional::normalization::{FeatureSlices, Spread};
use crate::primitives::hardware::layout::{RowGroups as Layout, Tile};
use crate::primitives::hardware::ve::{Packets, Turned};
use crate::primitives::{Monoid, Transport, contramap};
use crate::tensor::Chip;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;

/// A slice's data memory is sixteen pages of 32 KiB.
const PAGE: usize = 32 * 1024;

/// Data memory two passes of BF16 weights may take: the rest holds a pass's FP32 logits, the
/// resident per-vocabulary vectors and the staged rows.
const WEIGHTS: usize = 9 * PAGE;

/// The most vocabulary rows a pass holds.
const ROWS: usize = 264;

/// The most passes unrolled together: each keeps the address of its own slot in the scratchpad,
/// which holds fewer than 64 of them.
const RUN: usize = 48;

/// A pass's rows come eight at a time, since a per-vocabulary vector holds eight rows a word.
const STEP: usize = 8;

/// A slice's vocabulary rows one pass holds: the most rows, at most `ROWS`, whole multiples of
/// `STEP` and two passes within `WEIGHTS`, that split the slice's block of rows into passes.
#[derive(Clone, Debug)]
pub(crate) struct Pass<Hidden, V>(PhantomData<(Hidden, V)>);

impl<Hidden: AxisName, V: AxisName> AxisName for Pass<Hidden, V> {
    const NAME: Ident = Ident::new("Pass");

    const SIZE: usize = {
        let fit = WEIGHTS / (2 * 2 * <Chunk<Hidden> as M>::SIZE);
        let most = if fit < ROWS { fit } else { ROWS };
        pass(<Block<Hidden, V> as M>::SIZE, most, STEP)
    };
}

pub(crate) type PassRows<Hidden, V> = Symbol<Pass<Hidden, V>>;

/// The hidden features each slice contracts, its block of every hidden row.
#[derive(Clone, Debug)]
pub(crate) struct Contraction<Hidden>(PhantomData<Hidden>);

impl<Hidden: AxisName> AxisName for Contraction<Hidden> {
    const NAME: Ident = Ident::new("Contraction");

    const SIZE: usize = chunk(
        Hidden::SIZE,
        <normalization::Chunk<Hidden> as AxisName>::SIZE,
    );
}

type Chunk<Hidden> = Symbol<Contraction<Hidden>>;

/// The features of each input row that one slice of a [`Spread`] holds.
type Feature<Hidden> = Symbol<normalization::Chunk<Hidden>>;

/// The slices sharing one row's contraction, `Hidden / chunk`.
type Parts<Hidden> = m![Hidden / ({ Chunk<Hidden> })];
/// The vocabulary rows one slice writes over every pass, `V * parts / 512`: its block of the
/// rows, `PassRows` a pass, since the blocks fill the `256 / parts` slots of both clusters.
pub(crate) type Block<Hidden, V> = m![(V, { Parts<Hidden> }) / 512];
/// The passes a slice's block takes.
pub(crate) type Passes<Hidden, V> = m![{ Block<Hidden, V> } / ({ PassRows<Hidden, V> })];

pub(crate) type Cluster<V> = m![V / (V / 2)];
type Slice<Hidden, V> =
    m![V % (V / 2) / ({ Block<Hidden, V> }), 1 # ({ m![1] }), { Parts<Hidden> }];
pub(crate) type Reduced<Hidden, V> = m![
    V % (V / 2) / ({ Block<Hidden, V> }),
    1 # ({ m![1] }),
    { m![1 # ({ Parts<Hidden> })] }
];

/// A vocabulary row's row groups, padded by one: a 512-byte step would hit the same four of a
/// slice's sixteen banks each cycle, which the emitter serializes against the weight stream.
type PaddedGroups = m![17];

/// One pass's logits of every row, in its vocabulary block's reduced slice.
pub(crate) type Logits<Hidden, V, Rows, Chips = Chip> = DmTensor<
    f32,
    Chips,
    Cluster<V>,
    Reduced<Hidden, V>,
    m![
        V % ({ PassRows<Hidden, V> }),
        { Groups<Rows> } # ({ PaddedGroups }),
        { Layout<Rows>::Lanes } # 8
    ],
>;

type Weights<Chips, Hidden, V> = DmTensor<
    bf16,
    Chips,
    Cluster<V>,
    Slice<Hidden, V>,
    m![
        V % ({ PassRows<Hidden, V> }),
        Hidden % ({ Chunk<Hidden> })
    ],
>;

/// `Count` lane groups of the rows as the tensor-register lanes of every slice, each slice the
/// rows' features in its chunk.
type Lanes<Chips, Hidden, V, Rows, Count> = TrfTensor<
    bf16,
    Chips,
    Cluster<V>,
    Slice<Hidden, V>,
    m![{ Layout<Rows>::Lanes }],
    m![{ Count }, Hidden % ({ Chunk<Hidden> })],
>;

/// A tile of at most 32 rows, the most lanes a transposition of the logits takes.
type RowTile<Rows> = Symbol<Tile<Rows, 32>>;

/// One per-vocabulary vector, every pass of each slice's block resident at once.
pub(crate) type Columns<Hidden, V, D, Chips = Chip> = DmTensor<
    D,
    Chips,
    Cluster<V>,
    Reduced<Hidden, V>,
    m![
        V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> }),
        V % ({ PassRows<Hidden, V> })
    ],
>;
/// One pass of a resident per-vocabulary vector.
pub(crate) type Column<Hidden, V> = m![
    1 # (V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })),
    V % ({ PassRows<Hidden, V> })
];

/// Every row's logits into `candidates`, pass by pass while each pass is live.
impl<'c, Hidden, V, Rows, Matrix, Offset, Chips: M + 'static>
    Module<(
        &Spread<Hidden, Rows, Chips>,
        &mut Candidates<'c, Hidden, V, Rows, Chips>,
    )> for Affine<Matrix, Offset>
where
    Hidden: AxisName,
    V: AxisName,
    Rows: AxisName,
    Matrix: Borrow<HbmTensor<bf16, Chips, m![V, Hidden]>>,
    Offset: Borrow<Columns<Hidden, V, f32, Chips>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, candidates): (
            &Spread<Hidden, Rows, Chips>,
            &mut Candidates<'c, Hidden, V, Rows, Chips>,
        ),
    ) {
        let bias = self.bias.borrow();
        let lanes = stage::<Hidden, V, Rows, Groups<Rows>, _, _>(device, input.view());
        stream(device, self.weight.borrow(), |device, weight, pass| {
            let bias = offsets(device, bias, pass);
            let logits: Logits<Hidden, V, Rows, Chips> =
                kernel::Contraction::<Hidden, V>::contract_then::<
                    m![{ Layout<Rows>::Lanes } # 8],
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                >(
                    &mut *device,
                    (weight, &lanes),
                    |x| {
                        x.reduce_slices::<{ Monoid::Sum }, _, m![
                            V % ({ PassRows<Hidden, V> }),
                            { Groups<Rows> }
                        ]>()
                        .plain()
                        .narrow()
                        .add(&bias)
                        .widen()
                    },
                    (),
                );
            candidates.push(device, &logits, pass);
        });
    }
}

/// Every row's scores into `scores`, a pass's columns while the pass is live.
impl<Hidden, V, Rows, Matrix, Offset, Chips: M + 'static>
    Module<(
        &Spread<Hidden, Rows, Chips>,
        &mut HbmTensor<f32, Chips, m![Rows, V]>,
    )> for Affine<Matrix, Offset>
where
    Hidden: AxisName,
    V: AxisName,
    Rows: AxisName,
    Matrix: Borrow<HbmTensor<bf16, Chips, m![V, Hidden]>>,
    Offset: Borrow<Columns<Hidden, V, f32, Chips>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, scores): (
            &Spread<Hidden, Rows, Chips>,
            &mut HbmTensor<f32, Chips, m![Rows, V]>,
        ),
    ) {
        let bias = self.bias.borrow();
        stream(device, self.weight.borrow(), |device, weight, pass| {
            for tile in 0..<m![Rows / ({ RowTile<Rows> })] as M>::SIZE {
                let input = input.view().tile::<m![Rows / ({ RowTile<Rows> })], 1, m![
                    Rows / ({ RowTile<Rows> }) = 1 # (Rows / ({ RowTile<Rows> })),
                    Rows % ({ RowTile<Rows> }),
                    Hidden % ({ Feature<Hidden> })
                ]>(tile);
                let lanes = stage::<Hidden, V, Rows, m![Rows % ({ RowTile<Rows> }) / 8], _, _>(
                    &mut *device,
                    input,
                );
                let bias = offsets(&mut *device, bias, pass);
                let logits: DmTensor<
                    f32,
                    Chips,
                    Cluster<V>,
                    Reduced<Hidden, V>,
                    m![Rows % ({ RowTile<Rows> }), V % ({ PassRows<Hidden, V> })],
                > = kernel::Contraction::<Hidden, V>::contract_then::<
                    Turned<
                        m![V % ({ PassRows<Hidden, V> }) / 2, Rows % ({ RowTile<Rows> })],
                        m![V % 2],
                    >,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                >(
                    &mut *device,
                    (weight, &lanes),
                    |x| {
                        x.reduce_slices::<{ Monoid::Sum }, _, m![
                            V % ({ PassRows<Hidden, V> }),
                            Rows % ({ RowTile<Rows> }) / 8
                        ]>()
                        .plain()
                        .narrow()
                        .add(&bias)
                        .widen()
                    },
                    (),
                );
                contramap::<_, { Transport::Tdma }, (), _>(device, (logits.view(), scores
                        .view_mut()
                        .tile::<m![V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })], 1, m![
                            Rows,
                            V / ({ Block<Hidden, V> }),
                            1 #{!} ({ Passes<Hidden, V> }),
                            V % ({ PassRows<Hidden, V> })
                        ]>(pass)
                        .tile::<m![Rows / ({ RowTile<Rows> })], 1, m![
                            1 #{!} (Rows / ({ RowTile<Rows> })),
                            Rows % ({ RowTile<Rows> }),
                            V / ({ Block<Hidden, V> }),
                            1 #{!} ({ Passes<Hidden, V> }),
                            V % ({ PassRows<Hidden, V> })
                        ]>(tile)));
            }
        });
    }
}

/// Each row's scores of the padded vocabulary, as a borrowed tree's head projects them; every row
/// of the envelope is projected.
impl<'w, H: AxisName, V: AxisName, R: AxisName> Module<&mut gather::Rows<'_, bf16, H, R>>
    for Affine<&'w HbmTensor<bf16, Chip, m![V, H]>, &'w HbmTensor<f32, Chip, m![V]>>
{
    type Output = HbmTensor<f32, Chip, m![R, V]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &mut gather::Rows<'_, bf16, H, R>,
    ) -> Self::Output {
        let hidden = land_rows(device, &*input);
        let bias = land_columns::<H, _, _, _>(device, self.bias);
        let mut scores = HbmTensor::new();
        Affine::new(self.weight, bias).forward(device, (&hidden, &mut scores));
        scores
    }
}

/// Writes a per-vocabulary vector in DM as columns.
pub(crate) fn land_columns<
    Hidden: AxisName,
    V: AxisName,
    D: MaterializableScalar,
    Chips: M + 'static,
>(
    device: &mut Device,
    vector: &HbmTensor<D, Chips, m![V]>,
) -> Columns<Hidden, V, D, Chips> {
    contramap::<Columns<Hidden, V, D, Chips>, { Transport::Tdma }, (), _>(device, vector.view())
}

/// Writes a call's live rows in DM, spread over their feature slices, the later rows unspecified.
pub(crate) fn land_rows<Hidden: AxisName, R: AxisName, Chips: M + 'static>(
    device: &mut Device,
    input: &gather::Rows<'_, bf16, Hidden, R, Chips>,
) -> Spread<Hidden, R, Chips> {
    let (hidden, _) = input.stage(device);
    contramap::<Spread<Hidden, R, Chips>, { Transport::Tdma }, (), _>(device, &hidden)
}

/// Runs `pass` on each pass's written weights, pass `p + 1`'s weights issued before pass `p` runs.
fn stream<Hidden: AxisName, V: AxisName, Chips: M + 'static>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chips, m![V, Hidden]>,
    mut pass: impl FnMut(&mut Device, &Weights<Chips, Hidden, V>, usize),
) {
    let mut run = |device: &mut Device, start: usize| {
        let mut current = contramap::<Weights<Chips, Hidden, V>, { Transport::Tdma }, (), _>(
            device,
            weight
                .view()
                .tile::<m![V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })], 1, m![
                    V / ({ Block<Hidden, V> }),
                    V % ({ PassRows<Hidden, V> }) # ({ Block<Hidden, V> }), Hidden
                ]>(start),
        );
        #[unroll]
        for step in 0..const { together(<Passes<Hidden, V> as M>::SIZE) } {
            let mut next: Weights<Chips, Hidden, V> = DmTensor::new();
            if step + 1 < const { together(<Passes<Hidden, V> as M>::SIZE) } {
                contramap::<_, { Transport::Tdma }, (), _>(device, (weight
                    .view()
                    .tile::<m![V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })], 1, m![
                        V / ({ Block<Hidden, V> }),
                        V % ({ PassRows<Hidden, V> }) # ({ Block<Hidden, V> }), Hidden
                    ]>(start + step + 1), next.view_mut()));
            }
            pass(&mut *device, &current, start + step);
            current = next;
        }
    };
    if const { <Passes<Hidden, V> as M>::SIZE <= RUN } {
        run(device, 0);
    } else {
        for at in
            0..const { <Passes<Hidden, V> as M>::SIZE / together(<Passes<Hidden, V> as M>::SIZE) }
        {
            run(
                &mut *device,
                at * const { together(<Passes<Hidden, V> as M>::SIZE) },
            );
        }
    }
}

/// The bias of pass `at`'s outputs.
fn offsets<Hidden: AxisName, V: AxisName, Chips: M + 'static>(
    device: &mut Device,
    bias: &Columns<Hidden, V, f32, Chips>,
    at: usize,
) -> VrfTensor<f32, Chips, Cluster<V>, Reduced<Hidden, V>, m![V % ({ PassRows<Hidden, V> })]> {
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(device, bias.view()
                .tile::<
                    m![V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })],
                    1,
                    Column<Hidden, V>,
                >(at))
}

/// `Count` lane groups of the input rows as the tensor-register lanes of every slice, each slice
/// the rows' features in its chunk.
fn stage<
    'i,
    Hidden: AxisName,
    V: AxisName,
    Rows: AxisName,
    Count: M,
    Element: M,
    Chips: M + 'static,
>(
    device: &mut Device,
    input: DmTensorView<'i, bf16, Chips, normalization::Cluster, FeatureSlices<Hidden>, Element>,
) -> Lanes<Chips, Hidden, V, Rows, Count> {
    type C<Hidden> = Chunk<Hidden>;
    type Slices<Hidden, V> = Slice<Hidden, V>;
    if const { Hidden::SIZE == 16 * 256 } {
        // Every slice holds sixteen features in both clusters, preserving the source addresses.
        // SAFETY: both clusters hold every row, so only the cluster axis is renamed.
        let input = unsafe { input.reshape::<Chips, Cluster<V>, m![Hidden / 16 # 256], Element>() };
        contramap::<
            TrfTensor<_, _, _, _, _, _>,
            { Transport::Switch(Tu::Sub) },
            Packets<
                m![
                    { Layout<Rows>::Lanes },
                    { Count },
                    Hidden % ({ C<Hidden> }) / 16
                ],
                m![Hidden % 16],
                m![Hidden % 16],
                m![{ Layout<Rows>::Lanes }, { Count }],
                m![Hidden % 16],
            >,
            _,
        >(
            device,
            (
                input,
                SwitchConfig::TransposedBroadcast1 {
                    slice1: Hidden::SIZE / <C<Hidden> as M>::SIZE,
                    slice0: <C<Hidden> as M>::SIZE / 16,
                },
            ),
        )
    } else if const { Hidden::SIZE > 16 * 256 } {
        // A slice holds several switch packets, delivered with other slices' parts innermost, so
        // the parts are written in DM before their lanes fill in feature order.
        // SAFETY: both clusters hold every row, so only the cluster axis is renamed.
        let input = unsafe { input.reshape::<Chips, Cluster<V>, FeatureSlices<Hidden>, Element>() };
        let mut staged: DmTensor<
            bf16,
            Chips,
            Cluster<V>,
            Slices<Hidden, V>,
            m![{ Count }, { Layout<Rows>::Lanes }, Hidden % ({ C<Hidden> })],
        > = DmTensor::new();
        contramap::<
            DmTensor<_, _, _, Slices<Hidden, V>, m![1]>,
            { Transport::Switch(Tu::Sub) },
            Packets<
                m![
                    { Layout<Rows>::Lanes },
                    { Count },
                    Hidden % ({ Feature<Hidden> }) / 16,
                    Hidden % ({ C<Hidden> }) / ({ Feature<Hidden> })
                ],
                m![Hidden % 16],
                m![Hidden % 16],
                m![
                    { Layout<Rows>::Lanes },
                    { Count },
                    Hidden % ({ Feature<Hidden> }) / 16
                ],
                m![Hidden % 16],
            >,
            _,
        >(
            &mut *device,
            (
                input,
                SwitchConfig::CustomBroadcast { ring_size: 256 },
                staged.view_mut(),
            ),
        );
        contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            staged.view(),
        )
    } else {
        // Both physical clusters already hold every row; only the logical cluster axis changes.
        // SAFETY: both clusters hold every row, so only the cluster axis is renamed.
        let input = unsafe { input.reshape::<Chips, Cluster<V>, m![Hidden / 16 # 256], Element>() };
        contramap::<
            TrfTensor<_, _, _, _, _, _>,
            { Transport::Switch(Tu::Sub) },
            Packets<
                m![
                    { Layout<Rows>::Lanes },
                    { Count },
                    Hidden % ({ C<Hidden> }) / 16
                ],
                m![Hidden % 16],
                m![Hidden % 16],
                m![{ Layout<Rows>::Lanes }, { Count }],
                m![Hidden % 16],
            >,
            _,
        >(
            device,
            (input, SwitchConfig::CustomBroadcast { ring_size: 256 }),
        )
    }
}

/// Hidden features each slice contracts: whole runs of the `feature` ones a slice of the input
/// rows holds.
const fn chunk(hidden: usize, feature: usize) -> usize {
    let mut chunk = match 2 * ROWS * (hidden / 16) * 2 <= WEIGHTS {
        true => hidden / 16,
        false => hidden / 32,
    };
    while !chunk.is_multiple_of(feature) {
        chunk *= 2;
    }
    chunk
}

/// The passes unrolled together of `passes`: the most, at most [`RUN`], that split them evenly.
const fn together(passes: usize) -> usize {
    let mut run = if passes < RUN { passes } else { RUN };
    while !passes.is_multiple_of(run) {
        run -= 1;
    }
    run
}

/// The rows a pass holds: the most rows, at most `most` and a multiple of `step`, that split a
/// slice's `block` of vocabulary rows into whole passes.
const fn pass(block: usize, most: usize, step: usize) -> usize {
    let mut rows = most - most % step;
    while rows > 0 && !block.is_multiple_of(rows) {
        rows -= step;
    }
    assert!(
        rows > 0,
        "no pass of whole steps splits the vocabulary block"
    );
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::attention::geometry::Hidden;
    use crate::functional::linear::Biased;
    use crate::tensor::live::Rows;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Vocabulary = 8192];

    #[device(chip = 1)]
    fn scored<H: AxisName, V: AxisName, R: AxisName>(
        device: &mut Device,
        head: &Biased<H, V>,
        input: &HbmTensor<bf16, Chip, m![R, H]>,
    ) -> HbmTensor<f32, Chip, m![R, V]> {
        let input: Spread<H, R> = input.to_dm(&mut device.tdma);
        let bias: Columns<H, V, f32> = head.bias.view().to_dm(&mut device.tdma);
        let mut scores = HbmTensor::new();
        Affine::new(&head.weight, bias).forward(device, (&input, &mut scores));
        scores
    }

    /// Each row's scores are its features' products with each token's weights plus the token's
    /// bias, exactly, whether a slice holds sixteen features of a row or more.
    #[tokio::test(flavor = "current_thread")]
    async fn scores_each_row_at_any_hidden_width() {
        let _lease = DEVICE.lock().await;
        scores_each_row::<Hidden<1024>>().await;
        scores_each_row::<Hidden<5120>>().await;
    }

    /// Row `r` holds 1 at the last feature of slice `r` and 2 near the row's end; weights are
    /// sixteenths and biases carry bits BF16 drops, so every score is exact in FP32.
    async fn scores_each_row<H: AxisName>() {
        type R = Rows<16>;
        let slice = <Symbol<normalization::Chunk<H>> as M>::SIZE;
        let features = |row: usize| [row * slice + slice - 1, H::SIZE - 1 - row * (slice + 1)];
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let weight: Vec<bf16> = (0..Vocabulary::SIZE * H::SIZE)
            .map(|_| bf16::from_f32((next() >> 60) as f32 / 16.0 - 0.5))
            .collect();
        let bias: Vec<f32> = (0..Vocabulary::SIZE)
            .map(|_| (next() >> 54) as f32 / 1024.0 - 0.5)
            .collect();
        let mut input = vec![bf16::from_f32(0.0); R::SIZE * H::SIZE];
        for row in 0..R::SIZE {
            let [first, second] = features(row);
            input[row * H::SIZE + first] = bf16::from_f32(1.0);
            input[row * H::SIZE + second] = bf16::from_f32(2.0);
        }
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let head = Biased::<H, Vocabulary>::new(
            HostTensor::<bf16, m![Vocabulary, H]>::from_vec(weight.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            HostTensor::<f32, m![Vocabulary]>::from_vec(bias.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        );
        let input = HostTensor::<bf16, m![R, H]>::from_vec(input)
            .to_hbm::<Chip, m![R, H]>(&mut device.pdma)
            .await
            .unwrap();
        let scores = launch(scored, (&mut device, &head, &input))
            .await
            .unwrap()
            .to_host::<m![R, Vocabulary]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for row in 0..R::SIZE {
            let [first, second] = features(row);
            for token in 0..Vocabulary::SIZE {
                let coefficient = |feature: usize| weight[token * H::SIZE + feature].to_f32();
                assert_eq!(
                    scores[row * Vocabulary::SIZE + token],
                    coefficient(first) + 2.0 * coefficient(second) + bias[token],
                    "width {}, row {row}, token {token}",
                    H::SIZE,
                );
            }
        }
    }
}
