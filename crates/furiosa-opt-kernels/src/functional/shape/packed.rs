//! Text, audio and video rows packed into one sequence, and the copies between the sequence and
//! its spans.
//!
//! - The spans are text, audio, video, in that order, each a whole number of 64-row tiles (16-row
//!   ones in a chip's part of a sequence split over chips), so a tile never mixes modalities.
//! - A modulation table holds one row per timestep and modality, row `timestep * 3 + modality`
//!   (video 0, text 1, audio 2). Text and video rows take the video timestep 0, audio rows the
//!   audio timestep 1, so a span's table row is a constant.

use crate::functional::shape::Reshape;
use crate::primitives::{Transport, contramap};
use crate::tensor::{hbm, live::Live, prelude::*, view};
pub use rows::{RowInputs, RowLayout};

mod rows;

axes![Group = 6, Timestep = 2, Modality = 3];

/// A modality's span: `LIVE` rows of tokens, then pad rows up to `ROWS`, a whole number of 16-row
/// tiles.
#[derive(Clone, Copy, Debug, DeviceSend)]
pub struct Span<const LIVE: usize, const ROWS: usize>;

impl<const LIVE: usize, const ROWS: usize> AxisName for Span<LIVE, ROWS> {
    const NAME: Ident = Ident::new("Span");

    const SIZE: usize = {
        assert!(LIVE <= ROWS && ROWS.is_multiple_of(16));
        ROWS
    };
}

/// BF16 rows in HBM, a copy or a part on each chip of `Chips`.
pub type Rows<R, W, Chips = m![1]> = HbmTensor<bf16, Chips, m![R, W]>;

type SpanRows<const LIVE: usize, const ROWS: usize> = Symbol<Span<LIVE, ROWS>>;

impl<const LIVE: usize, const ROWS: usize> Span<LIVE, ROWS> {
    /// Writes the rows of `span` as rows `at..` of `packed`.
    #[inline(always)]
    pub(crate) fn write<R: AxisName, W: AxisName, Chips: M>(
        device: &mut Device,
        span: &Rows<Span<LIVE, ROWS>, W, Chips>,
        packed: &mut Rows<R, W, Chips>,
        at: usize,
    ) {
        let rows = view::tile::<m![R], ROWS, m![R = ({ SpanRows<LIVE, ROWS> }) #{!} R, W], _>(
            packed.view_mut(),
            at,
        );
        // The tile's rows are the span's in order; only the row axis is renamed.
        let rows = view::relabel::<
            HbmTensorViewMut<_, Chips, m![{ SpanRows<LIVE, ROWS> } #{!} R, W]>,
            _,
        >(rows);
        contramap::<_, { Transport::Tdma }, (), _>(device, (span.view(), rows));
    }
}

impl<const LIVE: usize, const ROWS: usize> Span<LIVE, ROWS> {
    /// The span's rows from row `at` of `packed`.
    #[inline(always)]
    pub(crate) fn read<R: AxisName, W: AxisName, Chips: M>(
        device: &mut Device,
        packed: &Rows<R, W, Chips>,
        at: usize,
    ) -> Rows<Span<LIVE, ROWS>, W, Chips> {
        let rows = view::tile::<m![R], ROWS, m![R = ({ SpanRows<LIVE, ROWS> }) # R, W], _>(
            packed.view(),
            at,
        );
        // The tile's rows are the span's in order; only the row axis is renamed.
        let rows =
            view::relabel::<HbmTensorView<_, Chips, m![{ SpanRows<LIVE, ROWS> } # R, W]>, _>(rows);
        let mut span = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(device, (rows, span.view_mut()));
        span
    }
}

/// The live rows alone: the timesteps of a step out of a time embedding over a whole strip of rows.
impl<R: AxisName, W: AxisName, Chips: M> Reshape<HbmTensor<f32, Chips, m![Timestep, W]>>
    for Live<&HbmTensor<f32, Chips, m![R, W]>, R>
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> HbmTensor<f32, Chips, m![Timestep, W]> {
        let mut kept = hbm();
        let rows = view::tile::<m![R], { Timestep::SIZE }, m![R = (Timestep) # R, W], _>(
            self.value().view(),
            self.start(),
        );
        // The tile's rows are the live ones in order; only the row axis is renamed.
        let rows = view::relabel::<HbmTensorView<_, Chips, m![Timestep # R, W]>, _>(rows);
        contramap::<_, { Transport::Tdma }, (), _>(device, (rows, kept.view_mut()));
        kept
    }
}

#[cfg(test)]
mod row_tests {
    //! Checked row transfers against host addresses, independently for Join and Split.
    //!
    //! No checkpoint data is used. Sources outside the declared initialized intervals are NaN;
    //! copies preserve all BF16 bits, gaps become positive zero, and retained allocation tails keep
    //! their previous values. Head outputs initialize their aligned extensions.

    use crate::functional::collective::Shard;
    use crate::functional::shape::cat;
    use crate::functional::shape::packed::{RowInputs, Rows};
    use crate::tensor::live;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;
    use std::marker::PhantomData;
    use std::ops::Range;

    type Chips = m![{ Symbol<Shard<4>> }];
    axes![Width = 128];
    type Media<A, V> = (Rows<V, Width, Chips>, Rows<A, Width, Chips>);
    type Header<R, T, A, V> = RowInputs<R, T, A, V, Chips>;

    #[derive(Clone, Debug)]
    struct Case {
        initialized: [Range<usize>; 3],
        copies: [(Range<usize>, usize); 3],
        work: usize,
    }

    impl Case {
        /// The case's copies and work as a launch reads them.
        async fn upload<R, T, A, V>(&self, device: &mut Device) -> Header<R, T, A, V> {
            let copies = self.copies.iter();
            let words = (copies.clone().map(|(from, _)| from.start))
                .chain(copies.clone().map(|(from, _)| from.len()))
                .chain(copies.map(|(_, at)| *at))
                .chain([self.work]);
            let mut counts = Vec::new();
            for word in words {
                let count = HostTensor::<i32, m![1]>::from_vec([word as i32]);
                counts.push(count.to_hbm(&mut device.pdma).await.unwrap());
            }
            RowInputs {
                counts: counts.try_into().unwrap(),
                shape: PhantomData,
            }
        }
    }

    #[device(chip = 4)]
    fn join<R: AxisName, T: AxisName, A: AxisName, V: AxisName>(
        device: &mut Device,
        media: &Media<A, V>,
        text: &Rows<T, Width, Chips>,
        header: &Header<R, T, A, V>,
        output: &mut Rows<R, Width, Chips>,
    ) {
        let layout = header.read();
        cat(device, ((text, &media.1, &media.0), output, &layout));
    }

    #[device(chip = 4)]
    fn join_owned<R: AxisName, T: AxisName, A: AxisName, V: AxisName>(
        device: &mut Device,
        media: &Media<A, V>,
        text: &Rows<T, Width, Chips>,
        header: &Header<R, T, A, V>,
    ) -> Rows<R, Width, Chips> {
        let layout = header.read();
        cat(device, ((text, &media.1, &media.0), &layout)).into_value()
    }

    #[device(chip = 4)]
    fn split<R: AxisName, T: AxisName, A: AxisName, V: AxisName>(
        device: &mut Device,
        input: &Rows<R, Width, Chips>,
        header: &Header<R, T, A, V>,
    ) -> Media<A, V> {
        let layout = header.read();
        let (mut video, mut audio) = (HbmTensor::new(), HbmTensor::new());
        layout.extract_into::<2, V, _, _>(device, input, &mut video);
        layout.extract_into::<1, A, _, _>(device, input, &mut audio);
        (video, audio)
    }

    fn source(chip: usize, modality: usize, row: usize, column: usize) -> bf16 {
        // Some copied values are signed zero or NaN payloads: this boundary copies, not computes.
        match (row * 17 + column * 7 + chip * 3 + modality) % 257 {
            0 => bf16::from_bits(0x8000),
            1 => bf16::from_bits(0x7fc5),
            _ => bf16::from_f32(
                ((chip * 73 + modality * 53 + row * 11 + column * 7) % 251) as f32 / 16. - 8.,
            ),
        }
    }

    fn independent_packed(chip: usize, row: usize, column: usize) -> bf16 {
        bf16::from_f32(((chip * 101 + row * 23 + column * 13) % 509) as f32 / 32. - 7.)
    }

    fn untouched(chip: usize, row: usize, column: usize) -> bf16 {
        if (row + column + chip).is_multiple_of(7) {
            bf16::from_bits(0x7fc3)
        } else {
            bf16::from_f32(-32. - ((row + column + chip) % 32) as f32)
        }
    }

    async fn upload<R: AxisName, W: AxisName>(
        device: &mut Device,
        values: impl IntoIterator<Item = bf16>,
    ) -> Rows<R, W, Chips> {
        HostTensor::<bf16, m![{ Chips }, R, W]>::from_vec(values)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
    }

    async fn download<R: AxisName, W: AxisName>(
        device: &mut Device,
        values: &Rows<R, W, Chips>,
    ) -> Vec<bf16> {
        values
            .to_host::<m![{ Chips }, R, W]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec()
    }

    fn assert_bits(actual: &[bf16], expected: &[bf16], label: &str, case: usize) {
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{label}, case {case}, cell {index}"
            );
        }
    }

    async fn cases<R: AxisName, T: AxisName, A: AxisName, V: AxisName>(
        device: &mut Device,
        cases: &[Case],
    ) {
        let mut expected: Vec<_> = (0..4)
            .flat_map(|chip| {
                (0..R::SIZE).flat_map(move |row| {
                    (0..Width::SIZE).map(move |column| untouched(chip, row, column))
                })
            })
            .collect();
        // Reuse the same allocation while work grows and shrinks, without resetting its tail.
        let mut output = upload::<R, Width>(device, expected.clone()).await;
        for (case_index, case) in cases.iter().enumerate() {
            let header = case.upload::<R, T, A, V>(device).await;
            let values = |modality: usize, capacity: usize| {
                (0..4).flat_map(move |chip| {
                    (0..capacity).flat_map(move |row| {
                        (0..Width::SIZE).map(move |column| {
                            if case.initialized[modality].contains(&row) {
                                source(chip, modality, row, column)
                            } else {
                                bf16::from_bits(0x7fc1)
                            }
                        })
                    })
                })
            };
            let text = upload::<T, Width>(device, values(0, T::SIZE)).await;
            let media = (
                upload::<V, Width>(device, values(2, V::SIZE)).await,
                upload::<A, Width>(device, values(1, A::SIZE)).await,
            );
            launch(join, (&mut *device, &media, &text, &header, &mut output))
                .await
                .unwrap();
            // Host address oracle: initialize the work prefix, then place each source cell at its
            // destination. This does not use Join, Split, layout accessors or production strip logic.
            for chip in 0..4 {
                let start = chip * R::SIZE * Width::SIZE;
                expected[start..start + case.work * Width::SIZE].fill(bf16::from_bits(0));
                for (modality, (range, at)) in case.copies.iter().enumerate() {
                    for (offset, row) in range.clone().enumerate() {
                        for column in 0..Width::SIZE {
                            expected[start + (at + offset) * Width::SIZE + column] =
                                source(chip, modality, row, column);
                        }
                    }
                }
            }
            assert_bits(
                &download(device, &output).await,
                &expected,
                "Join",
                case_index,
            );
            if case_index == 1 {
                let owned = launch(join_owned, (&mut *device, &media, &text, &header))
                    .await
                    .unwrap();
                // An owned Join deliberately leaves its tail uninitialized: read only work on each
                // chip, keeping the allocation-capacity stride rather than globally truncating.
                let owned = owned.into_buffer();
                for chip in 0..4 {
                    let buffer = owned
                        .slice(chip..chip + 1, ..case.work * Width::SIZE * 2)
                        .unwrap();
                    let bytes = buffer.to_host(&mut device.pdma).await.unwrap();
                    let actual: Vec<_> = bytes
                        .chunks_exact(2)
                        .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                        .collect();
                    let at = chip * R::SIZE * Width::SIZE;
                    assert_bits(
                        &actual,
                        &expected[at..at + case.work * Width::SIZE],
                        "owned Join",
                        case_index,
                    );
                }
            }
            // Split receives an independent host tensor, so an inverse Join bug cannot cancel a
            // Split bug. Gaps and the uncomputed tail are NaN and must never appear in its outputs.
            let packed = upload::<R, Width>(
                device,
                (0..4).flat_map(|chip| {
                    (0..R::SIZE).flat_map(move |row| {
                        (0..Width::SIZE).map(move |column| {
                            if case
                                .copies
                                .iter()
                                .any(|(range, at)| (*at..at + range.len()).contains(&row))
                            {
                                independent_packed(chip, row, column)
                            } else {
                                bf16::from_bits(0x7fc7)
                            }
                        })
                    })
                }),
            )
            .await;
            let extracted = launch(split, (&mut *device, &packed, &header))
                .await
                .unwrap();
            for (modality, capacity, actual) in [
                (2, V::SIZE, download(device, &extracted.0).await),
                (1, A::SIZE, download(device, &extracted.1).await),
            ] {
                let (range, at) = &case.copies[modality];
                let mut expected = Vec::with_capacity(4 * capacity * Width::SIZE);
                for chip in 0..4 {
                    for row in 0..capacity {
                        for column in 0..Width::SIZE {
                            expected.push(if range.contains(&row) {
                                independent_packed(chip, at + row - range.start, column)
                            } else {
                                bf16::from_bits(0)
                            });
                        }
                    }
                }
                assert_bits(&actual, &expected, "independent Split", case_index);
            }
        }
    }

    /// Joins and splits over work that grows and shrinks touch only the rows they name.
    #[tokio::test(flavor = "current_thread")]
    async fn checked_join_split_preserve_addresses_and_work_guards() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 4, pes: 8 });
        let requests =
            [(32, 9472), (48, 9728), (512, 9984), (16, 9472), (32, 9472)].map(|(text, work)| {
                Case {
                    initialized: [0..text, 0..112, 0..9328],
                    copies: [(0..text, 0), (0..112, text), (0..9328, text + 112)],
                    work,
                }
            });
        let empty = Case {
            initialized: [0..0, 0..0, 0..0],
            copies: [(0..0, 0), (0..0, 0), (0..0, 0)],
            work: 0,
        };
        let requests: Vec<_> = requests.into_iter().chain([empty]).collect();
        cases::<live::Rows<10496>, live::Rows<512>, live::Rows<112>, live::Rows<9328>>(
            &mut device,
            &requests,
        )
        .await;
    }
}
