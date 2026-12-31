//! A projection onto more outputs than data memory holds, such as a vocabulary: each slice keeps
//! one pass of its block of weight rows at a time, and each pass issues the next pass's weights
//! before its own contraction, so the weights stream under the compute.
//!
//! - A pass's logits, each plus its bias, go to a consumer while the pass is live: argmax's
//!   candidates, or the rows' scores in HBM.
//! - Every row of the input's envelope is projected. Candidates stage the rows' lanes once a
//!   call; scores stage a 32-row tile's lanes each pass, the most a transposition takes.

use crate::functional::linear::Linear;
use crate::functional::linear::argmax::Candidates;
use crate::functional::linear::{Groups, kernel};
use crate::functional::normalization;
use crate::functional::normalization::{FeatureSlices, Spread};
use crate::primitives::contramap::SwitchConfig;
use crate::primitives::hardware::engine::TRF;
use crate::primitives::order::{Lanes as _, Packets, Turned};
use crate::primitives::{Transport, contramap};
use crate::tensor::layout::{RowGroups as Layout, Tile};
use crate::tensor::{Chip, dm, prelude::*, view};
use core::marker::PhantomData;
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

/// Bytes that memory moves at once.
const BURST: usize = 256;

/// A slice's vocabulary rows one pass holds: the most rows, at most `ROWS`, whole multiples of
/// `STEP` and two passes within `WEIGHTS`, that split the slice's block of rows into passes.
#[derive(Clone, Debug)]
pub(crate) struct Pass<Hidden, V>(PhantomData<(Hidden, V)>);

impl<Hidden: AxisName, V: AxisName> AxisName for Pass<Hidden, V> {
    const NAME: Ident = Ident::new("Pass");

    const SIZE: usize = {
        let fit = WEIGHTS / (2 * 2 * <Chunk<Hidden> as M>::SIZE);
        let most = if fit < ROWS { fit } else { ROWS };
        let block = <Block<Hidden, V> as M>::SIZE;
        let mut rows = most - most % STEP;
        while rows > 0 && !block.is_multiple_of(rows) {
            rows -= STEP;
        }
        assert!(
            rows > 0,
            "no pass of whole steps splits the vocabulary block"
        );
        rows
    };
}

pub(crate) type PassRows<Hidden, V> = Symbol<Pass<Hidden, V>>;

/// The hidden features each slice contracts, its block of every hidden row.
#[derive(Clone, Debug)]
pub(crate) struct StreamTile<Hidden>(PhantomData<Hidden>);

impl<Hidden: AxisName> AxisName for StreamTile<Hidden> {
    const NAME: Ident = Ident::new("Contraction");

    const SIZE: usize = {
        let feature = <normalization::Chunk<Hidden> as AxisName>::SIZE;
        let mut chunk = match 2 * ROWS * (Hidden::SIZE / 16) * 2 <= WEIGHTS {
            true => Hidden::SIZE / 16,
            false => Hidden::SIZE / 32,
        };
        loop {
            // Slices share bursts evenly, or two bursts at least are a slice's own: of any other
            // share, memory reads the rest of a burst for no slice.
            let bytes = chunk * size_of::<bf16>();
            let whole =
                bytes.is_multiple_of(BURST) || BURST.is_multiple_of(bytes) || bytes > 2 * BURST;
            if chunk.is_multiple_of(feature) && whole {
                break chunk;
            }
            chunk *= 2;
        }
    };
}

type Chunk<Hidden> = Symbol<StreamTile<Hidden>>;

/// One of `PARTS` equal parts of the rows a projection's registers hold at once, 128 at most.
#[derive(Clone, Debug)]
pub(crate) struct Held<Hidden, const PARTS: usize = 1>(PhantomData<Hidden>);

impl<Hidden: AxisName, const PARTS: usize> AxisName for Held<Hidden, PARTS> {
    const NAME: Ident = Ident::new("Rows");
    const SIZE: usize = {
        let mut rows = 128;
        while rows * <Chunk<Hidden> as M>::SIZE * size_of::<bf16>() > TRF {
            rows /= 2;
        }
        rows / PARTS
    };
}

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
impl<Hidden, V, Rows, Matrix, Offset, Chips: M + 'static> Linear
    for (
        &Spread<Hidden, Rows, Chips>,
        &Matrix,
        &Offset,
        &mut Candidates<'_, Hidden, V, Rows, Chips>,
    )
where
    Hidden: AxisName,
    V: AxisName,
    Rows: AxisName,
    Matrix: Borrow<HbmTensor<bf16, Chips, m![V, Hidden]>>,
    Offset: Borrow<Columns<Hidden, V, f32, Chips>>,
{
    type Output = ();

    #[inline(always)]
    fn execute(self, device: &mut Device) {
        let (input, weight, bias, candidates) = self;
        let bias = bias.borrow();
        let lanes = Pass::<Hidden, V>::lanes::<Rows, Groups<Rows>, _, _>(device, input.view());
        Pass::<Hidden, V>::each(device, weight.borrow(), |device, weight, pass| {
            let bias = Pass::<Hidden, V>::offsets(device, bias, pass);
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
                        x.reduce_slices::<{ ReduceOp::Sum }, _, m![
                            V % ({ PassRows<Hidden, V> }),
                            { Groups<Rows> }
                        ]>()
                        .plain()
                        .fp(|x| x.add(&bias))
                    },
                    (),
                );
            candidates.push(device, &logits, pass);
        });
    }
}

/// Every row's scores into `scores`, a pass's columns while the pass is live.
impl<Hidden, V, Rows, Matrix, Offset, Chips: M + 'static> Linear
    for (
        &Spread<Hidden, Rows, Chips>,
        &Matrix,
        &Offset,
        &mut HbmTensor<f32, Chips, m![Rows, V]>,
    )
where
    Hidden: AxisName,
    V: AxisName,
    Rows: AxisName,
    Matrix: Borrow<HbmTensor<bf16, Chips, m![V, Hidden]>>,
    Offset: Borrow<Columns<Hidden, V, f32, Chips>>,
{
    type Output = ();

    #[inline(always)]
    fn execute(self, device: &mut Device) {
        let (input, weight, bias, scores) = self;
        let bias = bias.borrow();
        Pass::<Hidden, V>::each(device, weight.borrow(), |device, weight, pass| {
            for tile in 0..<m![Rows / ({ RowTile<Rows> })] as M>::SIZE {
                let input = view::tile::<
                    m![Rows / ({ RowTile<Rows> })],
                    1,
                    m![ Rows / ({ RowTile<Rows> }) = 1 # (Rows / ({ RowTile<Rows> })), Rows % ({ RowTile<Rows> }), Hidden % ({ Feature<Hidden> }) ],
                    _,
                >(input.view(), tile);
                let lanes =
                    Pass::<Hidden, V>::lanes::<Rows, m![Rows % ({ RowTile<Rows> }) / 8], _, _>(
                        &mut *device,
                        input,
                    );
                let bias = Pass::<Hidden, V>::offsets(&mut *device, bias, pass);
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
                        x.reduce_slices::<{ ReduceOp::Sum }, _, m![
                            V % ({ PassRows<Hidden, V> }),
                            Rows % ({ RowTile<Rows> }) / 8
                        ]>()
                        .plain()
                        .fp(|x| x.add(&bias))
                    },
                    (),
                );
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        logits.view(),
                        view::tile::<
                            m![Rows / ({ RowTile<Rows> })],
                            1,
                            m![ 1 #{!} (Rows / ({ RowTile<Rows> })), Rows % ({ RowTile<Rows> }), V / ({ Block<Hidden, V> }), 1 #{!} ({ Passes<Hidden, V> }), V % ({ PassRows<Hidden, V> }) ],
                            _,
                        >(
                            view::tile::<
                                m![V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })],
                                1,
                                m![ Rows, V / ({ Block<Hidden, V> }), 1 #{!} ({ Passes<Hidden, V> }), V % ({ PassRows<Hidden, V> }) ],
                                _,
                            >(scores.view_mut(), pass),
                            tile,
                        ),
                    ),
                );
            }
        });
    }
}

impl<Hidden: AxisName, V: AxisName> Pass<Hidden, V> {
    /// The passes unrolled together: the most, at most [`RUN`], that split them evenly.
    const TOGETHER: usize = {
        let passes = <Passes<Hidden, V> as M>::SIZE;
        let mut run = if passes < RUN { passes } else { RUN };
        while !passes.is_multiple_of(run) {
            run -= 1;
        }
        run
    };

    /// Writes a per-vocabulary vector in DM as columns.
    #[inline(always)]
    pub(crate) fn land<D: MaterializableScalar, Chips: M + 'static>(
        device: &mut Device,
        vector: &HbmTensor<D, Chips, m![V]>,
    ) -> Columns<Hidden, V, D, Chips> {
        contramap::<Columns<Hidden, V, D, Chips>, { Transport::Tdma }, (), _>(device, vector.view())
    }

    /// Runs `pass` on each pass's written weights, pass `p + 1`'s weights issued before pass `p` runs.
    #[inline(always)]
    pub(crate) fn each<Chips: M + 'static>(
        device: &mut Device,
        weight: &HbmTensor<bf16, Chips, m![V, Hidden]>,
        mut pass: impl FnMut(&mut Device, &Weights<Chips, Hidden, V>, usize),
    ) {
        let mut run = |device: &mut Device, start: usize| {
            let mut current = contramap::<Weights<Chips, Hidden, V>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<
                    m![V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })],
                    1,
                    m![ V / ({ Block<Hidden, V> }), V % ({ PassRows<Hidden, V> }) # ({ Block<Hidden, V> }), Hidden ],
                    _,
                >(weight.view(), start),
            );
            #[unroll]
            for step in 0..const { Self::TOGETHER } {
                let mut next: Weights<Chips, Hidden, V> = dm();
                if step + 1 < const { Self::TOGETHER } {
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            view::tile::<
                                m![V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })],
                                1,
                                m![ V / ({ Block<Hidden, V> }), V % ({ PassRows<Hidden, V> }) # ({ Block<Hidden, V> }), Hidden ],
                                _,
                            >(weight.view(), start + step + 1),
                            next.view_mut(),
                        ),
                    );
                }
                pass(&mut *device, &current, start + step);
                current = next;
            }
        };
        if const { <Passes<Hidden, V> as M>::SIZE <= RUN } {
            run(device, 0);
        } else {
            for at in 0..const { <Passes<Hidden, V> as M>::SIZE / Self::TOGETHER } {
                run(&mut *device, at * const { Self::TOGETHER });
            }
        }
    }

    /// The bias of pass `at`'s outputs.
    #[inline(always)]
    fn offsets<Chips: M + 'static>(
        device: &mut Device,
        bias: &Columns<Hidden, V, f32, Chips>,
        at: usize,
    ) -> VrfTensor<f32, Chips, Cluster<V>, Reduced<Hidden, V>, m![V % ({ PassRows<Hidden, V> })]>
    {
        contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            view::tile::<
                m![V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })],
                1,
                Column<Hidden, V>,
                _,
            >(bias.view(), at),
        )
    }

    /// `Count` lane groups of the input rows as the tensor-register lanes of every slice, each slice
    /// the rows' features in its chunk.
    #[inline(always)]
    fn lanes<'i, Rows: AxisName, Count: M, Element: Cells, Chips: M + 'static>(
        device: &mut Device,
        input: DmTensorView<
            'i,
            bf16,
            Chips,
            normalization::Cluster,
            FeatureSlices<Hidden>,
            Element,
        >,
    ) -> Lanes<Chips, Hidden, V, Rows, Count> {
        type C<Hidden> = Chunk<Hidden>;
        type Slices<Hidden, V> = Slice<Hidden, V>;
        if const { Hidden::SIZE == 16 * 256 } {
            // Every slice holds sixteen features in both clusters, preserving the source addresses.
            let input: DmTensorView<_, _, Cluster<V>, m![Hidden / 16 # 256], Element> =
                view::relabel(input);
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
            let input = view::relabel::<
                DmTensorView<_, Chips, Cluster<V>, FeatureSlices<Hidden>, Element>,
                _,
            >(input);
            let mut staged: DmTensor<
                bf16,
                Chips,
                Cluster<V>,
                Slices<Hidden, V>,
                m![{ Count }, { Layout<Rows>::Lanes }, Hidden % ({ C<Hidden> })],
            > = dm();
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
            let input = view::relabel::<
                DmTensorView<_, Chips, Cluster<V>, m![Hidden / 16 # 256], Element>,
                _,
            >(input);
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::functional::attention::geometry::Hidden;
    use crate::modules::linear::Linear;
    use crate::tensor::live::Rows;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Vocabulary = 8192];

    #[device(chip = 1)]
    fn scored<H: AxisName, V: AxisName, R: AxisName>(
        device: &mut Device,
        head: &Linear<HbmTensor<bf16, Chip, m![V, H]>, HbmTensor<f32, Chip, m![V]>>,
        input: &HbmTensor<bf16, Chip, m![R, H]>,
    ) -> HbmTensor<f32, Chip, m![R, V]> {
        let input = contramap::<Spread<H, R>, { Transport::Tdma }, (), _>(device, input);
        let bias =
            contramap::<Columns<H, V, f32>, { Transport::Tdma }, (), _>(device, head.bias.view());
        let mut scores = HbmTensor::new();
        Linear::new(&head.weight, bias).forward(device, (&input, &mut scores));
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
        let head = Linear::new(
            HostTensor::<bf16, m![Vocabulary, H]>::from_vec(weight.clone())
                .to_hbm::<Chip, m![Vocabulary, H]>(&mut device.pdma)
                .await
                .unwrap(),
            HostTensor::<f32, m![Vocabulary]>::from_vec(bias.clone())
                .to_hbm::<Chip, m![Vocabulary]>(&mut device.pdma)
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
