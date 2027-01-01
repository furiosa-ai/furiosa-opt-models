//! Every chip's part on every chip, the parts in chip order: chip-local vectors joined into one
//! vector, or the rows of each chip stacked into the rows of all chips.

use crate::functional::collective::{AllGather, ChipMap, Part, Rows, Shard};
use crate::primitives::{Transport, contramap};
use crate::tensor::{hbm, prelude::*, view};
use std::marker::PhantomData;

/// The rows of `N` chips' parts of `S` rows each, the parts in chip order.
#[derive(Clone, Debug)]
pub struct Pieces<S, const N: usize>(PhantomData<S>);

impl<S: AxisName, const N: usize> AxisName for Pieces<S, N> {
    const NAME: Ident = Ident::new("Pieces");
    const SIZE: usize = N * S::SIZE;
}

/// Each chip's part of the vector `V`, joined into `V` on every chip.
impl<D: MaterializableScalar, V: AxisName, const N: usize>
    AllGather<HbmTensor<D, ChipMap<N>, m![V]>>
    for HbmTensor<D, ChipMap<N>, m![{ Symbol<Part<V, N>> }]>
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> HbmTensor<D, ChipMap<N>, m![V]> {
        let input = self;
        const {
            assert!(V::SIZE == Part::<V, N>::SIZE * N);
            assert!(Part::<V, N>::SIZE > 0 && Part::<V, N>::SIZE % 1024 == 0);
        }
        let input = contramap::<
            DmTensor<
                D,
                ChipMap<N>,
                m![1 # 2],
                m![{ Symbol<Part<V, N>> } % 1024 / 4],
                m![{ Symbol<Part<V, N>> } / 1024, { Symbol<Part<V, N>> } % 4],
            >,
            { Transport::Tdma },
            (),
            _,
        >(device, &input);
        let parts = contramap::<
            DmTensor<
                _,
                Broadcast<N>,
                m![1 # 2],
                m![{ Symbol<Part<V, N>> } % 1024 / 4],
                m![
                    { Symbol<Shard<N>> }, { Symbol<Part<V, N>> } / 1024, { Symbol<Part<V, N>> } % 4
                ],
            >,
            { Transport::Tdma },
            (),
            _,
        >(device, &input);
        let output = contramap::<
            HbmTensor<_, _, m![{ Symbol<Shard<N>> }, { Symbol<Part<V, N>> }]>,
            { Transport::Tdma },
            (),
            _,
        >(device, &parts);
        // The chips take the name that the parts lose.
        let whole: HbmTensor<_, Broadcast<N>, m![V]> = view::relabel(output);
        view::relabel(whole)
    }
}

/// Each chip's `S` rows, stacked into the rows of all chips on every chip.
impl<D: MaterializableScalar, S: AxisName, W: AxisName, const N: usize>
    AllGather<Rows<D, N, Pieces<S, N>, W>> for &Rows<D, N, S, W>
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> Rows<D, N, Pieces<S, N>, W> {
        let input = self;
        let mut output: HbmTensor<D, Broadcast<N>, m![{ Symbol<Shard<N>> }, S, W]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(device, (input.view(), output.view_mut()));
        let whole: HbmTensor<D, Broadcast<N>, m![{ Symbol<Pieces<S, N>> }, W]> =
            view::relabel(output);
        view::relabel(whole)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::functional::collective::tests::{Small, value};
    use crate::modules::collective::AllGather;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Vocabulary = 131072, Width = 5376];

    #[device(chip = 2)]
    fn gather(
        device: &mut Device,
        input: HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Part<Vocabulary, 2>> }]>,
    ) -> HbmTensor<bf16, ChipMap<2>, m![Vocabulary]> {
        AllGather::<2>::default().forward(device, input)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn preserves_vocabulary_order() {
        type Local = Part<Vocabulary, 2>;
        let mut device = crate::tests::open(gather.topology());
        let values: Vec<_> = (0..Vocabulary::SIZE)
            .map(|i| {
                bf16::from_f32(
                    f32::from(u16::try_from(i % 251).unwrap())
                        + 512.0 * f32::from(u16::try_from(i / Local::SIZE).unwrap()),
                )
            })
            .collect();
        let input: HbmTensor<bf16, ChipMap<2>, m![Local]> =
            HostTensor::<bf16, m![{ Symbol<Shard<2>> }, Local]>::from_vec(values.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let output = launch(gather, (&mut device, input)).await.unwrap();
        let output = output
            .to_host::<m![{ Symbol<Shard<2>> }, Vocabulary]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for chip in output.chunks_exact(Vocabulary::SIZE) {
            assert_eq!(chip, values);
        }
    }

    #[device(chip = 4)]
    fn gather_small(
        device: &mut Device,
        input: &Rows<bf16, 4, Small, Width>,
    ) -> Rows<bf16, 4, Pieces<Small, 4>, Width> {
        AllGather::<4>::default().forward(device, input)
    }

    /// The gathered rows are every chip's part in chip order, on every chip.
    #[tokio::test(flavor = "current_thread")]
    async fn gathers_the_parts() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(gather_small.topology());
        let (rows, width) = (Small::SIZE, Width::SIZE);
        let parts: Vec<bf16> = (0..4 * rows)
            .flat_map(|row| (0..width).map(move |column| value(row, column)))
            .collect();
        let input = HostTensor::<bf16, m![{ Symbol<Shard<4>> }, Small, Width]>::from_vec(parts)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let gathered = launch(gather_small, (&mut device, &input))
            .await
            .unwrap()
            .to_host::<m![{ Symbol<Shard<4>> }, { Symbol<Pieces<Small, 4>> }, Width]>(
                &mut device.pdma,
            )
            .await
            .unwrap()
            .into_vec();
        for (chip, rows) in gathered.chunks_exact(4 * rows * width).enumerate() {
            for (at, got) in rows.iter().enumerate() {
                assert_eq!(
                    *got,
                    value(at / width, at % width),
                    "chip {chip} element {at}"
                );
            }
        }
    }
}
