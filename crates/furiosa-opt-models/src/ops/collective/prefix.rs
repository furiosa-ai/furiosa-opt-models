//! Whole compact-prefix exchanges inside one capacity and one runtime operation.

use super::{ChipMap, Exchange, InTiles, O, Pieces, Rows, TileRows};
use crate::tensor::{
    live::{Extents, Live, PrefixPlan},
    parallel::{Parallel, Part, Shard},
};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

impl<const N: usize, const T: usize, const K: usize, const HEAD: usize>
    Exchange<Parallel<N>, InTiles<T, K, HEAD>>
{
    /// Exchanges one `T`-row tile `tile` into its corresponding slice of `output` so callers can
    /// overlap tile transfers with downstream contractions in plain Rust.
    pub fn write_tile<D: MaterializableScalar, C: AxisName, W: AxisName>(
        &self,
        device: &mut Device,
        input: &Split<D, N, C, W>,
        output: &mut Rows<D, N, C, W>,
        tile: usize,
    ) {
        const {
            assert!(N > 0 && T > 0 && K > 0 && C::SIZE.is_multiple_of(T));
        }
        type Tiles<C, const T: usize> = m![C / ({ Symbol<TileRows<T>> })];
        type L<W, const N: usize> = Symbol<Part<W, N>>;
        // SAFETY: `C` divides evenly by `T`; each tile holds contiguous rows in chip order.
        let source = unsafe {
            input.view().reshape::<ChipMap<N>, m![
                { O<N> },
                { Tiles<C, T> },
                { Symbol<TileRows<T>> },
                { L<W, N> }
            ]>()
        }
        .tile::<Tiles<C, T>, 1, m![
            { O<N> },
            { Tiles<C, T> } = 1 # ({ Tiles<C, T> }),
            { Symbol<TileRows<T>> },
            { L<W, N> }
        ]>(tile);
        // SAFETY: destination splits rows into `C / T` tiles of `T` rows with columns in chip order.
        let destination = unsafe {
            output.view_mut().reshape::<m![{ O<N> }], m![
                { Tiles<C, T> },
                { Symbol<TileRows<T>> },
                { Symbol<Shard<N>> },
                { L<W, N> }
            ]>()
        }
        .tile::<Tiles<C, T>, 1, m![
            { Tiles<C, T> } = 1 #{!} ({ Tiles<C, T> }),
            { Symbol<TileRows<T>> },
            { Symbol<Shard<N>> },
            { L<W, N> }
        ]>(tile);
        source.to_hbm_view(&mut device.tdma, destination);
    }
}

impl<const N: usize> Exchange<Parallel<N>> {
    /// Exchange one initialized prefix with one whole TDMA copy, preserving destination tails.
    /// The checked prefix guarantees a zero start and membership in `G`.
    /// Source parts use that compact row count as their stride, within allocation capacity `C`.
    /// Only the DMA mapping varies internally; callers use the same operation for every request.
    pub fn write_prefix<
        D: MaterializableScalar,
        C: AxisName,
        W: AxisName,
        G: Extents,
        B: AxisName,
    >(
        &self,
        device: &mut Device,
        input: &PrefixPlan<&Split<D, N, C, W>, C, G, B>,
        output: &mut Rows<D, N, C, W>,
    ) {
        const {
            assert!(
                G::Step::SIZE > 0
                    && G::First::SIZE <= G::Last::SIZE
                    && (G::Last::SIZE - G::First::SIZE) / G::Step::SIZE
                        < <ExtentTree as Select<N, D, C, W, G>>::SPAN
            );
        }
        let prefix = input.prefix();
        <ExtentTree as Select<N, D, C, W, G>>::run::<Zero>(
            self,
            device,
            &prefix.interval().with(prefix.value()),
            output,
        );
    }

    fn write_extent<D: MaterializableScalar, S: AxisName, C: AxisName, W: AxisName>(
        &self,
        device: &mut Device,
        input: &Split<D, N, C, W>,
        output: &mut Rows<D, N, C, W>,
    ) {
        const { assert!(N > 0 && W::SIZE > 0 && S::SIZE > 0 && S::SIZE <= C::SIZE) };
        type L<W, const N: usize> = Symbol<Part<W, N>>;
        // SAFETY: the first alias keeps the full physical extent and declares explicit outer
        // padding. The second names only that initialized contiguous prefix, preserving byte
        // order. Neither alias writes, and the original input owner stays borrowed throughout.
        let padded: PaddedRows<D, N, S, C, W> = unsafe { input.view().alias() };
        let compact: Rows<D, N, Pieces<S, N>, Part<W, N>> = unsafe { padded.view().alias() };
        // SAFETY: the compact parts are in chip order, each its rows in order.
        let source = unsafe {
            compact
                .view()
                .reshape::<ChipMap<N>, m![{ O<N> }, S, { L<W, N> }]>()
        };
        // SAFETY: this declares only outer padding; the physical extent and row-major byte
        // order remain C * W. The selected prefix keeps the original mutable borrow.
        let destination = unsafe { output.view_mut().reshape::<ChipMap<N>, m![S # C, W]>() };
        // SAFETY: a row's columns are the source chips' contiguous parts. Retain the outer
        // allocation padding so the view keeps the original destination's writable provenance.
        let destination = unsafe {
            destination.reshape::<m![{ O<N> }], m![S # C, { Symbol<Shard<N>> }, { L<W, N> }]>()
        };
        source.to_hbm_view(&mut device.tdma, destination);
    }
}

type Split<D, const N: usize, C, W> = Rows<D, N, Pieces<C, N>, Part<W, N>>;

type PaddedRows<D, const N: usize, S, C, W> = HbmTensor<
    D,
    ChipMap<N>,
    m![{ Symbol<Pieces<S, N>> } # ({ Symbol<Pieces<C, N>> }), { Symbol<Part<W, N>> }],
>;

// Bounded binary selection terminates monomorphization even when MIR const-branch pruning is off.
type ExtentTree = Node<Node<Node<Node<Node<Leaf>>>>>;

trait Index: Clone + core::fmt::Debug + 'static {
    const VALUE: usize;
}

#[derive(Clone, Debug)]
struct Zero;
#[derive(Clone, Debug)]
struct Even<I>(PhantomData<I>);
#[derive(Clone, Debug)]
struct Odd<I>(PhantomData<I>);

impl Index for Zero {
    const VALUE: usize = 0;
}

impl<I: Index> Index for Even<I> {
    const VALUE: usize = I::VALUE * 2;
}

impl<I: Index> Index for Odd<I> {
    const VALUE: usize = I::VALUE * 2 + 1;
}

#[derive(Clone, Debug)]
struct Extent<First, Last, Step, At>(PhantomData<(First, Last, Step, At)>);

impl<First: AxisName, Last: AxisName, Step: AxisName, At: Index> AxisName
    for Extent<First, Last, Step, At>
{
    const NAME: Ident = Ident::new("PrefixExtent");
    const SIZE: usize = {
        let candidate = First::SIZE.saturating_add(At::VALUE.saturating_mul(Step::SIZE));
        if candidate <= Last::SIZE {
            candidate
        } else {
            Last::SIZE
        }
    };
}

trait Select<const N: usize, D: MaterializableScalar, C: AxisName, W: AxisName, G: Extents> {
    const SPAN: usize;

    fn run<At: Index>(
        exchange: &Exchange<Parallel<N>>,
        device: &mut Device,
        input: &Live<&Split<D, N, C, W>, C>,
        output: &mut Rows<D, N, C, W>,
    );
}

struct Leaf;
struct Node<Sub>(PhantomData<Sub>);

impl<const N: usize, D: MaterializableScalar, C: AxisName, W: AxisName, G: Extents>
    Select<N, D, C, W, G> for Leaf
{
    const SPAN: usize = 1;

    fn run<At: Index>(
        exchange: &Exchange<Parallel<N>>,
        device: &mut Device,
        input: &Live<&Split<D, N, C, W>, C>,
        output: &mut Rows<D, N, C, W>,
    ) {
        exchange.write_extent::<D, Extent<G::First, G::Last, G::Step, At>, C, W>(
            device,
            input.value(),
            output,
        );
    }
}

impl<const N: usize, D: MaterializableScalar, C: AxisName, W: AxisName, G: Extents, Sub>
    Select<N, D, C, W, G> for Node<Sub>
where
    Sub: Select<N, D, C, W, G>,
{
    const SPAN: usize = Sub::SPAN * 2;

    fn run<At: Index>(
        exchange: &Exchange<Parallel<N>>,
        device: &mut Device,
        input: &Live<&Split<D, N, C, W>, C>,
        output: &mut Rows<D, N, C, W>,
    ) {
        if const {
            G::First::SIZE.saturating_add(
                (At::VALUE * 2 + 1)
                    .saturating_mul(Sub::SPAN)
                    .saturating_mul(G::Step::SIZE),
            ) <= G::Last::SIZE
        } {
            let mid = G::First::SIZE + (At::VALUE * 2 + 1) * Sub::SPAN * G::Step::SIZE;
            if input.rows() < mid {
                Sub::run::<Even<At>>(exchange, device, input, output);
            } else {
                Sub::run::<Odd<At>>(exchange, device, input, output);
            }
        } else {
            Sub::run::<Even<At>>(exchange, device, input, output);
        }
    }
}

#[cfg(test)]
mod tests {
    //! Whole TDMA exchange of compact parts inside capacity-backed allocations.

    use super::super::tests::{Chips, Input, Narrow, Output, Width, assert_output, buffers};
    use crate::ops::collective::Exchange;
    use crate::tensor::axis::Rows;
    use crate::tensor::live::{BlockPrefix, ExtentRange, PrefixInputs, PrefixPlan};
    use crate::tensor::parallel::Parallel;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    mod attention {
        //! Live attention with single-pass maximum updates and whole prefix exchange in one four-chip module call.

        use crate::ops::attention::Attention;
        use crate::ops::attention::flash::{Duo, Head, KeyCount, Queries, Span, Tokens, Visible};
        use crate::ops::collective::{Exchange, Pieces};
        use crate::specialize::attention::{Flash, Strategy};
        use crate::tensor::axis::Rows;
        use crate::tensor::live::{BlockPrefix, ExtentRange, Live, PrefixInputs, PrefixPlan};
        use crate::tensor::parallel::{Parallel, Part, Shard};
        use crate::tensor::scalar::F32;
        use crate::tests::DEVICE;
        use crate::{Module, Op};
        use furiosa_opt_std::prelude::*;
        use furiosa_opt_std::runtime::{HbmBuffer, launch};
        use std::marker::PhantomData;

        axes![Pairs = 7, Heads = 14, Spans = 20, Width = 7168];

        type Chips = m![{ Symbol<Shard<4>> }];
        type Capacity = Rows<10496>;
        type QueryRows = Pieces<Capacity, 4>;
        type Query = Queries<QueryRows, Pairs, Chips>;
        type Kv = Tokens<Spans, Pairs, Chips>;
        type Visibility = Visible<Spans, Chips>;
        type Split = HbmTensor<bf16, Chips, m![{ Symbol<QueryRows> }, { Symbol<Part<Width, 4>> }]>;
        type Output = HbmTensor<bf16, Chips, m![Capacity, Width]>;
        type Transfers = ExtentRange<Rows<9472>, Rows<9984>, Rows<256>>;
        type Work = PrefixInputs<Capacity, Transfers, Rows<1>, Chips>;
        type Operands<'a> = (
            &'a Query,
            &'a Kv,
            &'a Kv,
            &'a Visibility,
            &'a KeyCount<Spans, Chips>,
            &'a Work,
        );

        const CHIPS: usize = 4;
        const SCALE: usize = (std::f32::consts::FRAC_1_SQRT_2 / 8.0).to_bits() as usize;
        const POISON: u16 = 0x7fc1;
        const LIMIT: f64 = 1e-2;
        const GROUPS: usize = CHIPS * CHIPS * Heads::SIZE;

        #[derive(DeviceSend)]
        struct AttentionExchange;

        impl<'a> Module<Operands<'a>, (), &'a mut Output> for AttentionExchange {
            type Output = ();

            fn forward(
                &self,
                device: &mut Device,
                _: (),
                output: &'a mut Output,
                (query, key, value, visible, keys, work): Operands<'a>,
            ) {
                const {
                    assert!(QueryRows::SIZE == 41984);
                    assert!(Heads::SIZE == Pairs::SIZE * Duo::SIZE);
                    assert!(Heads::SIZE * Head::SIZE == Part::<Width, 4>::SIZE);
                }
                let checked = work.read();
                let work = checked.prefix().rows();
                let interval = Live::<(), QueryRows>::all().subrange(0, CHIPS * work);
                let attended = Op::forward(
                    &Attention::<
                        PhantomData<Heads>,
                        F32<SCALE>,
                        { Strategy::Items },
                        { Flash::SinglePass },
                    >::default(),
                    device,
                    (interval.with(query), key, value, (visible, keys)),
                )
                .into_value();
                // SAFETY: every query row contains seven consecutive pairs of 128-wide heads. Folding
                // those axes gives the chip's 1792 columns; capacity and physical row order stay intact.
                let attended: Split = unsafe { attended.reshape() };
                let exchange = Exchange::<Parallel<4>>::default();
                // The actual owned attention result feeds one Live exchange, within one compiled entry.
                exchange.write_prefix::<bf16, Capacity, Width, Transfers, Rows<1>>(
                    device,
                    &checked.with(&attended),
                    output,
                );
            }
        }

        #[device(chip = 4)]
        fn attention_exchange(
            device: &mut Device,
            module: &AttentionExchange,
            inputs: Operands<'_>,
            output: &mut Output,
        ) {
            module.forward(device, (), output, inputs);
        }

        fn amplitude(row: usize, chip: usize, head: usize) -> f32 {
            ((row * 7 + chip * 5 + head * 3) % 17) as f32 - 8.0
        }

        fn base(chip: usize, head: usize, channel: usize) -> f32 {
            (((chip * 29 + head * 11 + channel * 3) % 61) as f32 - 30.0) / 64.0
        }

        /// Visible even and odd keys have scores +a and -a and values base +/- 1/4. Inputs are exactly
        /// representable in BF16; no kernel output or other attention implementation supplies this oracle.
        fn shifts(keys: usize) -> [f64; 17] {
            let scale = f64::from(f32::from_bits(SCALE as u32));
            std::array::from_fn(|i| {
                let score = (i as f64 - 8.0) * scale;
                let positive = keys.div_ceil(2) as f64 * score.exp();
                let negative = (keys / 2) as f64 * (-score).exp();
                0.25 * (positive - negative) / (positive + negative)
            })
        }

        fn expected(
            row: usize,
            chip: usize,
            head: usize,
            channel: usize,
            shifts: &[f64; 17],
        ) -> f64 {
            let class = (row * 7 + chip * 5 + head * 3) % shifts.len();
            f64::from(base(chip, head, channel)) + shifts[class]
        }

        async fn inputs(
            device: &mut Device,
            work: usize,
            keys: usize,
        ) -> (Query, Kv, Kv, Visibility) {
            let query =
                HostTensor::<bf16, m![{ Chips }, { Symbol<QueryRows> }, Pairs, Duo, Head]>::from_vec(
                    (0..CHIPS * QueryRows::SIZE * Heads::SIZE * Head::SIZE).map(|at| {
                        let chip = at / (QueryRows::SIZE * Heads::SIZE * Head::SIZE);
                        let row = at / (Heads::SIZE * Head::SIZE) % QueryRows::SIZE;
                        let head = at / Head::SIZE % Heads::SIZE;
                        if row >= CHIPS * work {
                            bf16::from_bits(POISON)
                        } else {
                            bf16::from_f32(if at % Head::SIZE == 0 {
                                amplitude(row, chip, head)
                            } else {
                                0.0
                            })
                        }
                    }),
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let kv_per_chip = Heads::SIZE * Spans::SIZE * Span::SIZE * Head::SIZE;
            let key = HostTensor::<bf16, m![{ Chips }, Pairs, Duo, Spans, Span, Head]>::from_vec(
                (0..CHIPS * kv_per_chip).map(|at| {
                    let token = at / Head::SIZE % (Spans::SIZE * Span::SIZE);
                    bf16::from_f32(if at % Head::SIZE != 0 {
                        0.0
                    } else if token >= keys {
                        32.0
                    } else if token % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    })
                }),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let value = HostTensor::<bf16, m![{ Chips }, Pairs, Duo, Spans, Span, Head]>::from_vec(
                (0..CHIPS * kv_per_chip).map(|at| {
                    let chip = at / kv_per_chip;
                    let head = at / (Spans::SIZE * Span::SIZE * Head::SIZE) % Heads::SIZE;
                    let token = at / Head::SIZE % (Spans::SIZE * Span::SIZE);
                    // Masked padding is finite and adversarial. It must not contribute to the mass or
                    // values, including in the last partial span and the unvisited allocation suffix.
                    bf16::from_f32(if token >= keys {
                        8.0 + chip as f32
                    } else {
                        base(chip, head, at % Head::SIZE)
                            + if token % 2 == 0 { 0.25 } else { -0.25 }
                    })
                }),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let visible = HostTensor::<bf16, m![{ Chips }, Spans, Span]>::from_vec(
                (0..CHIPS * Spans::SIZE * Span::SIZE)
                    .map(|at| bf16::from_f32(f32::from(at % (Spans::SIZE * Span::SIZE) < keys))),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            (query, key, value, visible)
        }

        async fn check(device: &mut Device, buffer: &HbmBuffer, work: usize, keys: usize) {
            let shifts = shifts(keys);
            let mut error = [0.0_f64; GROUPS];
            let mut norm = [0.0_f64; GROUPS];
            let mut worst = 0.0_f64;
            let row_bytes = Width::SIZE * size_of::<bf16>();
            // Bound host readback memory. This reads only the final exchanged output, after the single
            // module launch finishes; there is no host-visible attention intermediate.
            for first in (0..Capacity::SIZE).step_by(512) {
                let rows = (Capacity::SIZE - first).min(512);
                let bytes = buffer
                    .slice(.., first * row_bytes..(first + rows) * row_bytes)
                    .unwrap()
                    .to_host(&mut device.pdma)
                    .await
                    .unwrap();
                assert_eq!(bytes.len(), CHIPS * rows * row_bytes);
                for destination in 0..CHIPS {
                    for row in first..first + rows {
                        let offset = (destination * rows + row - first) * row_bytes;
                        let values = &bytes[offset..offset + row_bytes];
                        if row >= work {
                            for pair in values.chunks_exact(2) {
                                assert_eq!(
                                    u16::from_le_bytes([pair[0], pair[1]]),
                                    POISON,
                                    "tail row {row}"
                                );
                            }
                            continue;
                        }
                        let query_row = destination * work + row;
                        for (column, pair) in values.chunks_exact(2).enumerate() {
                            let source = column / (Heads::SIZE * Head::SIZE);
                            let head = column / Head::SIZE % Heads::SIZE;
                            let channel = column % Head::SIZE;
                            let actual = f64::from(
                                bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32(),
                            );
                            assert!(
                                actual.is_finite(),
                                "work {work}, destination {destination}, row {row}, column {column}"
                            );
                            let expected = expected(query_row, source, head, channel, &shifts);
                            let difference = actual - expected;
                            let group = (destination * CHIPS + source) * Heads::SIZE + head;
                            error[group] += difference * difference;
                            norm[group] += expected * expected;
                            worst = worst.max(difference.abs());
                        }
                    }
                }
            }
            let mut maximum = 0.0_f64;
            for group in 0..GROUPS {
                let relative = (error[group] / norm[group]).sqrt();
                assert!(
                    relative < LIMIT,
                    "work {work}, keys {keys}, destination/source/head group {group}: relative L2 {relative}"
                );
                maximum = maximum.max(relative);
            }
            eprintln!(
                "attention/exchange work {work}, queries {}, keys {keys}: {} checked values, max group relative L2 {maximum:.3e}, worst absolute {worst:.3e}",
                CHIPS * work,
                CHIPS * Capacity::SIZE * Width::SIZE
            );
        }

        #[tokio::test(flavor = "current_thread")]
        async fn compact_live_attention_feeds_whole_exchange_in_one_module_launch() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(Topology { chips: 4, pes: 8 });
            let module = AttentionExchange;
            let mut buffer =
                HbmBuffer::alloc_shared(&device, Capacity::SIZE * Width::SIZE * 2).unwrap();
            // One compiled entry and one destination allocation: grow, then shrink runtime work.
            for (work, keys) in [(9472, 37787), (9984, 39758), (9728, 37839)] {
                let mut output: Output = buffer.try_into().unwrap();
                let (query, key, value, visible) = inputs(&mut device, work, keys).await;
                let key_count = KeyCount::upload(&mut device, keys).await.unwrap();
                let plan = PrefixPlan::<(), Capacity, Transfers, Rows<1>>::new(
                    BlockPrefix::try_over(work).unwrap(),
                )
                .unwrap();
                let work_count = Work::upload(&mut device, &plan).await.unwrap();
                HostTensor::<bf16, m![{ Chips }, Capacity, Width]>::from_vec(std::iter::repeat_n(
                    bf16::from_bits(POISON),
                    CHIPS * Capacity::SIZE * Width::SIZE,
                ))
                .to_hbm(&mut device.pdma)
                .output(&mut output)
                .await
                .unwrap();
                launch(
                    attention_exchange,
                    (
                        &mut device,
                        &module,
                        (&query, &key, &value, &visible, &key_count, &work_count),
                        &mut output,
                    ),
                )
                .await
                .unwrap();
                buffer = output.into_buffer();
                check(&mut device, &buffer, work, keys).await;
            }
        }
    }

    type Work<C, First, Last, Step> =
        PrefixInputs<C, ExtentRange<First, Last, Step>, Rows<1>, Chips>;

    #[device(chip = 4)]
    fn device_prefix<C: AxisName, W: AxisName, First: AxisName, Last: AxisName, Step: AxisName>(
        device: &mut Device,
        input: &Input<C, W>,
        output: &mut Output<C, W>,
        rows: &Work<C, First, Last, Step>,
        _geometries: &std::marker::PhantomData<(First, Last, Step)>,
    ) {
        let rows = rows.read();
        Exchange::<Parallel<4>>::default()
            .write_prefix::<bf16, C, W, ExtentRange<First, Last, Step>, Rows<1>>(
                device,
                &rows.with(input),
                output,
            );
    }

    async fn check_device_prefix<
        C: AxisName,
        W: AxisName,
        First: AxisName,
        Last: AxisName,
        Step: AxisName,
    >() {
        let mut device = crate::tests::open(Topology { chips: 4, pes: 8 });
        let geometries = std::marker::PhantomData::<(First, Last, Step)>;
        // One compiled entry serves alternating sizes, including a return to the first size.
        for work in [
            First::SIZE,
            Last::SIZE,
            First::SIZE + Step::SIZE,
            First::SIZE,
        ] {
            let (input, mut output) = buffers::<C, W>(&mut device, work).await;
            let plan = PrefixPlan::<(), C, ExtentRange<First, Last, Step>, Rows<1>>::new(
                BlockPrefix::try_over(work).unwrap(),
            )
            .unwrap();
            let rows = Work::<C, First, Last, Step>::upload(&mut device, &plan)
                .await
                .unwrap();
            for _ in 0..2 {
                launch(
                    device_prefix,
                    (&mut device, &input, &mut output, &rows, &geometries),
                )
                .await
                .unwrap();
            }
            assert_output(&mut device, &output, work).await;
        }
    }

    /// The same prefix can come from a preceding operation's capacity-shaped output inside a launch.
    #[tokio::test(flavor = "current_thread")]
    async fn device_prefix_exchange_preserves_rows_and_capacity_tail() {
        let _lease = crate::tests::DEVICE.lock().await;
        check_device_prefix::<Rows<1280>, Narrow, Rows<256>, Rows<1280>, Rows<512>>().await;
        check_device_prefix::<Rows<10496>, Width, Rows<9472>, Rows<9984>, Rows<256>>().await;
    }
}
