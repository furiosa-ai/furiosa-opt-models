//! Project output rows after the compact head-to-row exchange.

use crate::Module;
use crate::modules::parallel::Exchanged;
use crate::ops::collective::{Exchange, Pieces};
use crate::tensor::axis::Rows;
use crate::tensor::live::{BlockPrefix, Extents, Live, PrefixPlan};
use crate::tensor::parallel::{Parallel, Parallelism as Placement, Part, Shard};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

type ChipMap<const N: usize> = m![{ Symbol<Shard<N>> }];
type Split<R, W, const N: usize> =
    HbmTensor<bf16, ChipMap<N>, m![{ Symbol<Pieces<R, N>> }, { Symbol<Part<W, N>> }]>;
type Local<R, W, const N: usize> = HbmTensor<bf16, ChipMap<N>, m![R, W]>;

/// A borrowed [`Exchanged`] call for the fixed extent list `G` and runtime compact work.
///
/// The checked input's [`BlockPrefix`] describes local work within capacity `R`; its tensor holds `N` compact parts of that work in a `Pieces<R,N>` allocation.
/// The child's returned [`Live`] value cannot borrow the temporary exchange destination.
pub(super) struct ExchangedPrefix<'a, L, G, const N: usize> {
    operation: &'a L,
    work: PhantomData<G>,
}

impl<'a, L, G: Extents, const N: usize> ExchangedPrefix<'a, L, G, N>
where
    Parallel<N>: Placement,
{
    /// Lend the existing output projection to the request's checked compact exchange.
    pub(super) fn new(exchanged: &'a Exchanged<L, Parallel<N>>) -> Self {
        Self {
            operation: &exchanged.operation,
            work: PhantomData,
        }
    }
}

impl<'i, 'p, R: AxisName, W: AxisName, G: Extents, L, O, const N: usize>
    Module<&'p PrefixPlan<&'i Split<R, W, N>, R, G, Rows<256>>> for ExchangedPrefix<'_, L, G, N>
where
    Parallel<N>: Placement,
    L: for<'x, 'v> Module<&'v BlockPrefix<&'x Local<R, W, N>, R, Rows<256>>, Output = Live<O, R>>,
{
    type Output = Live<O, R>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'p PrefixPlan<&'i Split<R, W, N>, R, G, Rows<256>>,
    ) -> Self::Output {
        let mut exchanged = Local::<R, W, N>::new();
        Exchange::<Parallel<N>>::default().write_prefix::<bf16, R, W, G, Rows<256>>(
            device,
            input,
            &mut exchanged,
        );
        self.operation
            .forward(device, &input.prefix().with(&exchanged))
    }
}

impl<'i, 'p, R: AxisName, W: AxisName, G: Extents, L, E, State, O, const N: usize>
    Module<(
        &'p PrefixPlan<&'i Split<R, W, N>, R, G, Rows<256>>,
        E,
        State,
    )> for ExchangedPrefix<'_, L, G, N>
where
    Parallel<N>: Placement,
    L: for<'x, 'v> Module<
            (&'v BlockPrefix<&'x Local<R, W, N>, R, Rows<256>>, E, State),
            Output = Live<O, R>,
        >,
{
    type Output = Live<O, R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, state): (
            &'p PrefixPlan<&'i Split<R, W, N>, R, G, Rows<256>>,
            E,
            State,
        ),
    ) -> Self::Output {
        let mut exchanged = Local::<R, W, N>::new();
        Exchange::<Parallel<N>>::default().write_prefix::<bf16, R, W, G, Rows<256>>(
            device,
            input,
            &mut exchanged,
        );
        self.operation
            .forward(device, (&input.prefix().with(&exchanged), env, state))
    }
}

#[cfg(test)]
mod tests {
    //! Whole exchange of compact parts and bounded grouped projection through a borrowed Module view.

    use super::{Exchanged, ExchangedPrefix};
    use crate::Module;
    use crate::load::{Checkpoint, Context, Load, Named};
    use crate::ops::attention::geometry::{Hidden, ProjectionWidth};
    use crate::ops::collective::Pieces;
    use crate::ops::linear::Linear;
    use crate::tensor::axis::Rows;
    use crate::tensor::form::grouped::{Grouped, Layout};
    use crate::tensor::live::{BlockPrefix, ExtentRange, Extents, Live, PrefixInputs, PrefixPlan};
    use crate::tensor::parallel::{Parallel, Part, Shard};
    use crate::tensor::scalar::Value;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    const CHIPS: usize = 4;
    const ROW_CLASSES: usize = 29;
    const COLUMN_CLASSES: usize = 31;
    const POISON: u16 = 0x7fc1;
    type Chips = m![{ Symbol<Shard<4>> }];
    type B = Rows<256>;
    type Split<R, I> = HbmTensor<bf16, Chips, m![{ Symbol<Pieces<R, 4>> }, { Symbol<Part<I, 4>> }]>;
    type Local<R, W> = HbmTensor<bf16, Chips, m![R, W]>;
    type Owned<I, O> =
        Exchanged<Named<"projection", Linear<I, O, Chips, Grouped<I, O, Chips>>>, Parallel<4>>;
    type Borrowed<'a, I, O> = Exchanged<
        Named<
            "projection",
            Linear<I, O, Chips, Grouped<I, O, Chips, &'a HbmTensor<bf16, Chips, Layout<I, O>>>>,
        >,
        Parallel<4>,
    >;
    type State<R, O> = (Local<R, O>, Value<Chips>);

    // Deliberately not Copy: the view must pass this reader through exactly as supplied.
    struct Reader<'a>(&'a Value<Chips>);

    /// The real named projection writes caller-owned output. A separate per-chip scalar copy
    /// witnesses that the view passes a non-Copy environment and mutable child state through.
    struct Writing<L>(L);

    impl<'i, 'p, 'e, 's, R: AxisName, I: AxisName, O: AxisName, L>
        Module<(
            &'p BlockPrefix<&'i Local<R, I>, R, B>,
            Reader<'e>,
            &'s mut State<R, O>,
        )> for Writing<L>
    where
        L: for<'x, 'v, 'o> Module<
                (&'v BlockPrefix<&'x Local<R, I>, R, B>, &'o mut Local<R, O>),
                Output = Live<(), R>,
            >,
    {
        type Output = Live<(), R>;

        fn forward(
            &self,
            device: &mut Device,
            (input, env, state): (
                &'p BlockPrefix<&'i Local<R, I>, R, B>,
                Reader<'e>,
                &'s mut State<R, O>,
            ),
        ) -> Self::Output {
            env.0
                .view()
                .to_hbm_view(&mut device.tdma, state.1.view_mut());
            self.0.forward(device, (input, &mut state.0))
        }
    }

    #[device(chip = 4)]
    fn borrowed<R: AxisName, I: AxisName, O: AxisName, G: Extents>(
        device: &mut Device,
        weights: &Borrowed<'_, I, O>,
        input: &Split<R, I>,
        blocks: &PrefixInputs<R, G, B, Chips>,
        env: &Value<Chips>,
        state: &mut State<R, O>,
    ) {
        let prefix = blocks.read().with(input);
        let model = Exchanged::<_, Parallel<4>>::new(Writing(&weights.operation));
        ExchangedPrefix::<_, G, 4>::new(&model).forward(device, (&prefix, Reader(env), state));
    }

    #[device(chip = 4)]
    fn owned<R: AxisName, I: AxisName, O: AxisName, S: AxisName>(
        device: &mut Device,
        weights: &Owned<I, O>,
        input: &Split<R, I>,
        blocks: &PrefixInputs<R, ExtentRange<S, S, B>, B, Chips>,
    ) -> Local<R, O> {
        let prefix = blocks.read().with(input);
        ExchangedPrefix::<_, ExtentRange<S, S, B>, 4>::new(weights)
            .forward(device, &prefix)
            .into_value()
    }

    fn source(source_chip: usize, target_chip: usize, row: usize, column: usize) -> bf16 {
        bf16::from_f32(
            ((row * 11 + column * 5 + source_chip * 17 + target_chip * 3) % ROW_CLASSES) as f32
                / 16.0
                - 14.0 / 16.0,
        )
    }

    fn coefficient(column: usize, k: usize) -> bf16 {
        bf16::from_f32(((column * 17 + k * 7) % COLUMN_CLASSES) as f32 / 64.0 - 15.0 / 64.0)
    }

    /// Desired target rows join the corresponding local row from all source chips. This computes
    /// that logical operation directly, independently of TDMA layouts, aliases and Grouped packing.
    /// Dyadic terms and bounded partial sums are exact in FP32, making BF16 bits a strict oracle.
    fn reference<I: AxisName>() -> Vec<bf16> {
        (0..CHIPS * ROW_CLASSES * COLUMN_CLASSES)
            .map(|at| {
                let chip = at / (ROW_CLASSES * COLUMN_CLASSES);
                let row = at / COLUMN_CLASSES % ROW_CLASSES;
                let column = at % COLUMN_CLASSES;
                let sum = (0..I::SIZE)
                    .map(|k| {
                        f64::from(
                            source(k / (I::SIZE / CHIPS), chip, row, k % (I::SIZE / CHIPS))
                                .to_f32(),
                        ) * f64::from(coefficient(column, k).to_f32())
                    })
                    .sum::<f64>();
                bf16::from_f32(sum as f32)
            })
            .collect()
    }

    fn expected(reference: &[bf16], chip: usize, row: usize, column: usize) -> bf16 {
        reference
            [(chip * ROW_CLASSES + row % ROW_CLASSES) * COLUMN_CLASSES + column % COLUMN_CLASSES]
    }

    fn checkpoint<I: AxisName, O: AxisName>() -> (tempfile::TempDir, Checkpoint) {
        let directory = tempfile::tempdir().unwrap();
        let bytes = bf16::to_buf(
            &(0..O::SIZE * I::SIZE)
                .map(|at| coefficient(at / I::SIZE, at % I::SIZE))
                .collect::<Vec<_>>(),
        );
        let view = safetensors::tensor::TensorView::new(
            safetensors::Dtype::BF16,
            vec![O::SIZE, I::SIZE],
            &bytes,
        )
        .unwrap();
        safetensors::serialize_to_file(
            [("projection.weight", view)],
            &None,
            &directory.path().join("weights.safetensors"),
        )
        .unwrap();
        let checkpoint = Checkpoint::new(directory.path(), Some(serde_json::json!({}))).unwrap();
        (directory, checkpoint)
    }

    async fn scalar(device: &mut Device, values: [i32; CHIPS]) -> Value<Chips> {
        HostTensor::<i32, m![{ Chips }, 1]>::from_vec(values)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
    }

    async fn input<R: AxisName, I: AxisName>(device: &mut Device, work: usize) -> Split<R, I> {
        let width = I::SIZE / CHIPS;
        let per_chip = CHIPS * R::SIZE * width;
        HostTensor::<bf16, m![{ Chips }, { Symbol<Pieces<R, 4>> }, { Symbol<Part<I, 4>> }]>::from_vec(
            (0..CHIPS * per_chip).map(|at| {
                let source_chip = at / per_chip;
                let compact_row = at / width % (CHIPS * R::SIZE);
                if compact_row < CHIPS * work {
                    source(
                        source_chip,
                        compact_row / work,
                        compact_row % work,
                        at % width,
                    )
                } else {
                    bf16::from_bits(POISON)
                }
            }),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
    }

    async fn check<R: AxisName, I: AxisName, O: AxisName, G: Extents>(works: &[usize]) {
        let mut device = crate::tests::open(Topology {
            chips: CHIPS as u8,
            pes: 8,
        });
        let (_directory, checkpoint) = checkpoint::<I, O>();
        let weights: Owned<I, O> = checkpoint.load(&mut device).unwrap();
        let borrowed_weights = Borrowed::load(&mut Context::new(None), &weights).unwrap();
        let reference = reference::<I>();
        for &work in works {
            let prefix = BlockPrefix::<(), R, B>::try_over(work).unwrap();
            let plan = PrefixPlan::<(), R, G, B>::new(prefix).unwrap();
            let count = PrefixInputs::<R, G, B, Chips>::upload(&mut device, &plan)
                .await
                .unwrap();
            let input = input::<R, I>(&mut device, work).await;
            let witness = [11, 19, 23, 31];
            let env = scalar(&mut device, witness).await;
            let output = HostTensor::<bf16, m![{ Chips }, R, O]>::from_vec(std::iter::repeat_n(
                bf16::from_bits(POISON),
                CHIPS * R::SIZE * O::SIZE,
            ))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let mut state: State<R, O> = (output, scalar(&mut device, [0; CHIPS]).await);
            launch(
                borrowed,
                (
                    &mut device,
                    &borrowed_weights,
                    &input,
                    &count,
                    &env,
                    &mut state,
                ),
            )
            .await
            .unwrap();
            let got = state
                .0
                .to_host::<m![{ Chips }, R, O]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let marker = state
                .1
                .to_host::<m![{ Chips }, 1]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            assert_eq!(marker, witness, "environment/state routing at work {work}");
            for (at, value) in got.iter().enumerate() {
                let chip = at / (R::SIZE * O::SIZE);
                let row = at / O::SIZE % R::SIZE;
                let column = at % O::SIZE;
                let want = if row < work {
                    expected(&reference, chip, row, column).to_bits()
                } else {
                    POISON
                };
                assert_eq!(
                    value.to_bits(),
                    want,
                    "chip {chip}, row {row}, column {column}, work {work}"
                );
            }
            if work == G::First::SIZE {
                let plan = PrefixPlan::<(), R, ExtentRange<G::First, G::First, B>, B>::new(
                    BlockPrefix::try_over(work).unwrap(),
                )
                .unwrap();
                let owned_count =
                    PrefixInputs::<R, ExtentRange<G::First, G::First, B>, B, Chips>::upload(
                        &mut device,
                        &plan,
                    )
                    .await
                    .unwrap();
                let output = launch(owned, (&mut device, &weights, &input, &owned_count))
                    .await
                    .unwrap();
                // Only the initialized prefix is read: owned allocation tails are unspecified.
                let bytes = output
                    .into_buffer()
                    .slice(.., ..work * O::SIZE * 2)
                    .unwrap()
                    .to_host(&mut device.pdma)
                    .await
                    .unwrap();
                for (at, bytes) in bytes.chunks_exact(2).enumerate() {
                    let chip = at / (work * O::SIZE);
                    let row = at / O::SIZE % work;
                    let column = at % O::SIZE;
                    assert_eq!(
                        u16::from_le_bytes([bytes[0], bytes[1]]),
                        expected(&reference, chip, row, column).to_bits(),
                        "owned chip {chip}, row {row}, column {column}, work {work}"
                    );
                }
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn full_width_exchange_projection_matches_fp64_at_one_block() {
        let _lease = crate::tests::DEVICE.lock().await;
        check::<
            Rows<768>,
            Hidden<7168>,
            ProjectionWidth<5376>,
            ExtentRange<Rows<256>, Rows<256>, B>,
        >(&[256])
        .await;
    }
}
