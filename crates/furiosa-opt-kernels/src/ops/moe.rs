//! The sums of a mixture of experts: each row's selected probabilities, and its selected rows
//! weighted by them.
//!
//! - Probabilities and the weighted sums are FP32, a sum in choice order; a BF16 sum rounds once.
//! - Every op is generic over the chips its tensors lie on.

use crate::Module;
use crate::ops::collective::AllReduce;
use crate::ops::lanes::RowGroups as Layout;
use crate::ops::linear::experts::Rows;
use crate::ops::normalization::{Chunk, FeatureSlices};
use crate::tensor::Chip;
use crate::tensor::mapping::BroadcastClusters as Cluster;
use crate::tensor::memory::Transfer;
use crate::tensor::parallel::{Parallel, Parallelism};
use crate::tensor::scalar;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Each row's FP32 probabilities, paired with its selected experts, each in the first word of an
/// eight-byte pair.
pub type Probabilities<R, K, C = Chip> = HbmTensor<f32, C, m![R, K, 1 # 2]>;

/// One value a row.
type PerRow<D, R, C> = DmTensor<D, C, Cluster, m![R # 256], m![1 # 8]>;

/// One value a row and selection, each in an eight-byte pair.
type PerSelection<D, R, K, C> = DmTensor<D, C, Cluster, m![R # 256], m![K, 1 # 2]>;

/// Divide each row's selected probabilities by their FP32 sum.
#[derive(Default, DeviceSend, Transfer)]
pub struct Normalize;

impl<R: AxisName, K: AxisName, C: M> Module<Probabilities<R, K, C>> for Normalize {
    type Output = Probabilities<R, K, C>;

    fn forward(&self, device: &mut Device, probabilities: Probabilities<R, K, C>) -> Self::Output {
        const { assert!(R::SIZE <= 256) };
        let probabilities: PerSelection<f32, R, K, C> = probabilities.to_dm(&mut device.tdma);
        let sum: PerRow<f32, R, C> = device
            .main
            .begin(probabilities.view())
            .fetch::<m![K], m![1 # 2]>()
            .collect::<m![K], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_intra_slice_reduce::<K, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let sum = scalar::register(device, &sum);
        let normalized: PerSelection<f32, R, K, C> = device
            .main
            .begin(probabilities.view())
            .fetch::<m![K], m![1 # 2]>()
            .collect::<m![K], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_div(&sum)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        normalized.to_hbm(&mut device.tdma)
    }
}

/// Sum each row's selected expert rows weighted by their FP32 probabilities, in FP32 in choice
/// order, rounded once to BF16. The selections spread over the chips of `P`, each chip's rows -0 for
/// the others' experts: the chips' rows add first, exactly, so every chip folds one chip's rows.
#[derive(DeviceSend, Transfer)]
pub struct Reduce<P = Parallel<1>>(pub PhantomData<P>);

impl<P> Default for Reduce<P> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// Every row's selections, row after row.
#[derive(Clone, Debug)]
pub struct Selections<R, K>(PhantomData<(R, K)>);

impl<R: AxisName, K: AxisName> AxisName for Selections<R, K> {
    const NAME: Ident = Ident::new("Selections");
    const SIZE: usize = R::SIZE * K::SIZE;
}

impl<R: AxisName, K: AxisName, W: AxisName, P: Parallelism>
    Module<(&Rows<R, K, W, P::Chip>, &Probabilities<R, K, P::Chip>)> for Reduce<P>
where
    AllReduce<P>: Module<
            HbmTensor<bf16, P::Chip, m![{ Symbol<Selections<R, K>> }, W]>,
            Output = HbmTensor<bf16, P::Chip, m![{ Symbol<Selections<R, K>> }, W]>,
        >,
{
    type Output = HbmTensor<bf16, P::Chip, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, probabilities): (&Rows<R, K, W, P::Chip>, &Probabilities<R, K, P::Chip>),
    ) -> Self::Output {
        type C<P> = <P as Parallelism>::Chip;
        type Flat<R, K> = Symbol<Selections<R, K>>;
        if const { <P::Chip as M>::SIZE > 1 } {
            // A selection's row is nonzero on one chip, so the chips' rows add exactly.
            // SAFETY: the rows' selections in order; every cell keeps its address.
            let flat: HbmTensor<bf16, C<P>, m![{ Flat<R, K> }, W]> = unsafe { rows.view().alias() };
            let flat = AllReduce::<P>::default().forward(&mut *device, flat);
            // SAFETY: as above, back to the rows' selections.
            let rows: Rows<R, K, W, C<P>> = unsafe { flat.view().alias() };
            return fold(device, &rows, probabilities);
        }
        fold(device, rows, probabilities)
    }
}

/// Each row's selected rows weighted by their probabilities, folded in FP32 in choice order and
/// rounded once, on every chip of `C` its own rows.
fn fold<R: AxisName, K: AxisName, W: AxisName, C: M>(
    device: &mut Device,
    rows: &Rows<R, K, W, C>,
    probabilities: &Probabilities<R, K, C>,
) -> HbmTensor<bf16, C, m![R, W]> {
    type Cs<W> = Symbol<Chunk<W>>;
    type Lanes<R> = m![{ Layout<R>::Lanes }];
    let rows: DmTensor<bf16, C, Cluster, FeatureSlices<W>, m![R, K, W % ({ Cs<W> })]> =
        rows.to_dm(&mut device.tdma);
    let probabilities: DmTensor<f32, C, Cluster, m![256], m![R, K, 1 # 2]> =
        probabilities.to_dm(&mut device.tdma);
    // SAFETY: every slice holds every probability; only the slice label changes.
    let probabilities: DmTensor<f32, C, Cluster, FeatureSlices<W>, m![R, K, 1 # 2]> =
        unsafe { probabilities.reshape() };
    let mut sums: DmTensor<f32, C, Cluster, FeatureSlices<W>, m![R, W % ({ Cs<W> })]> =
        DmTensor::new();
    // A group's probabilities take a 32-byte VRF packet each, so each group loads its own.
    for group in 0..<Layout<R>::Groups as M>::SIZE {
        let weight: VrfTensor<f32, C, Cluster, FeatureSlices<W>, m![{ Lanes<R> }, K, 1 # 8]> =
            device
                .sub
                .begin(
                    probabilities
                        .view()
                        .tile::<Layout<R>::Groups, 1, Layout<R>::Elements<m![K, 1 # 2]>>(group),
                )
                .fetch::<m![{ Lanes<R> }, K], m![1 # 2]>()
                .collect::<m![{ Lanes<R> }, K], m![1 # 8]>()
                .to_vrf();
        device
            .main
            .begin(
                rows.view()
                    .tile::<Layout<R>::Groups, 1, Layout<R>::Elements<m![K, W % ({ Cs<W> })]>>(
                        group,
                    ),
            )
            .fetch::<m![{ Lanes<R> }, K, W % ({ Cs<W> }) / 8], m![W % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Lanes<R> }, K, W % ({ Cs<W> }) / 8], m![W % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Lanes<R> }, K, W % ({ Cs<W> }) / 4], m![W % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &weight)
            .vector_intra_slice_reduce::<K, m![{ Lanes<R> }, W % ({ Cs<W> }) / 4], m![W % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![{ Lanes<R> }, W % ({ Cs<W> }) / 8], m![W % 8]>()
            .vector_final()
            .commit_trim::<m![W % 8]>()
            .commit_view(
                sums.view_mut()
                    .tile::<Layout<R>::Groups, 1, Layout<R>::GroupMut<m![W % ({ Cs<W> })]>>(group),
            );
    }
    let rounded: DmTensor<bf16, C, Cluster, FeatureSlices<W>, m![R, W % ({ Cs<W> })]> = device
        .main
        .begin(sums.view())
        .fetch::<m![R, W % ({ Cs<W> }) / 8], m![W % 8]>()
        .collect::<m![R, W % ({ Cs<W> }) / 8], m![W % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![W % 8 # 16]>()
        .commit_trim::<m![W % 8]>()
        .commit();
    rounded.to_hbm(&mut device.tdma)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::normalization::tests::random;
    use crate::tensor::live;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Selected = 8, Hidden = 2048];

    type Rows = live::Rows<64>;

    axes![Model = 1024, Picked = 4, Eight = 8];

    type Chips<const N: usize> = <Parallel<N> as Parallelism>::Chip;

    #[device(chip = 1)]
    fn normalize(
        device: &mut Device,
        probabilities: Probabilities<Rows, Selected>,
    ) -> Probabilities<Rows, Selected> {
        Normalize.forward(device, probabilities)
    }

    #[device(chip = 1)]
    fn reduce(
        device: &mut Device,
        rows: &super::Rows<Rows, Selected, Hidden>,
        probabilities: &Probabilities<Rows, Selected>,
    ) -> HbmTensor<bf16, Chip, m![Rows, Hidden]> {
        Reduce::<Parallel<1>>::default().forward(device, (rows, probabilities))
    }

    /// Each row's selected probabilities divide by their FP32 sum.
    #[tokio::test(flavor = "current_thread")]
    async fn normalizes_each_row_to_one() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(normalize.topology());
        let values: Vec<f32> = random(Rows::SIZE * Selected::SIZE, 0x51ed)
            .into_iter()
            .map(|v| (v.to_f32() + 1.0) / 4.0 + 1e-3)
            .collect();
        let input = HostTensor::<f32, m![Rows, Selected]>::from_vec(values.clone())
            .to_hbm::<Chip, m![Rows, Selected, 1 # 2]>(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(normalize, (&mut device, input))
            .await
            .unwrap()
            .to_host::<m![Rows, Selected]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (row, (got, values)) in output
            .chunks_exact(Selected::SIZE)
            .zip(values.chunks_exact(Selected::SIZE))
            .enumerate()
        {
            let sum = values.iter().fold(0.0_f32, |sum, v| sum + v);
            for (at, (got, value)) in got.iter().zip(values).enumerate() {
                let expected = value / sum;
                assert!(
                    (got - expected).abs() <= expected * f32::EPSILON,
                    "row {row} selection {at}: {got} vs {expected}"
                );
            }
        }
    }

    /// Each row's sum is the FP32 fold of `probability * row` in choice order rounded once to BF16,
    /// selections of zero probability included.
    #[tokio::test(flavor = "current_thread")]
    async fn sums_the_weighted_selections_in_fp32() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(reduce.topology());
        let rows = random(Rows::SIZE * Selected::SIZE * Hidden::SIZE, 0x9e37);
        let weights: Vec<f32> = (random(Rows::SIZE * Selected::SIZE, 0x7f4a).into_iter())
            .enumerate()
            .map(|(at, v)| {
                if at % 11 == 3 {
                    0.0
                } else {
                    v.to_f32().abs() + 0.25
                }
            })
            .collect();
        let expected: Vec<bf16> = (0..Rows::SIZE * Hidden::SIZE)
            .map(|at| {
                let (row, feature) = (at / Hidden::SIZE, at % Hidden::SIZE);
                let term = |k: usize| {
                    let selection = row * Selected::SIZE + k;
                    weights[selection] * rows[selection * Hidden::SIZE + feature].to_f32()
                };
                bf16::from_f32((0..Selected::SIZE).fold(0.0, |sum, k| sum + term(k)))
            })
            .collect();
        let input = HostTensor::<bf16, m![Rows, Selected, Hidden]>::from_vec(rows)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let weights = HostTensor::<f32, m![Rows, Selected]>::from_vec(weights)
            .to_hbm::<Chip, m![Rows, Selected, 1 # 2]>(&mut device.pdma)
            .await
            .unwrap();
        let sums = launch(reduce, (&mut device, &input, &weights))
            .await
            .unwrap()
            .to_host::<m![Rows, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let differ = (sums.iter().zip(&expected))
            .filter(|(got, want)| got.to_bits() != want.to_bits())
            .count();
        assert_eq!(differ, 0, "{differ} of {} sums differ", sums.len());
    }

    #[device(chip = 2)]
    fn reduce_two(
        device: &mut Device,
        rows: &super::Rows<Eight, Picked, Model, Chips<2>>,
        probabilities: &Probabilities<Eight, Picked, Chips<2>>,
    ) -> HbmTensor<bf16, Chips<2>, m![Eight, Model]> {
        Reduce::<Parallel<2>>::default().forward(device, (rows, probabilities))
    }

    /// A split set's weighted rows fold on every chip in choice order, as one chip folds them, where
    /// the order decides the sum: selections alternate between two chips, and of the terms
    /// `[2^24 s, s, -2^24 s, s]` the choice-order fold is `s`, the sum of the chips' folds `2 s`.
    #[tokio::test(flavor = "current_thread")]
    async fn folds_split_selections_in_choice_order() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(reduce_two.topology());
        let negative = bf16::from_f32(-0.0);
        // Rows 0..4 cancel at every feature, at its own scale and sign; the others are random, a
        // row of -0 at their first feature.
        let random_rows = random(Eight::SIZE * Picked::SIZE * Model::SIZE, 0x3c6e);
        let rows: Vec<bf16> = (0..Eight::SIZE * Picked::SIZE * Model::SIZE)
            .map(|at| {
                let (row, k, feature) = (
                    at / (Picked::SIZE * Model::SIZE),
                    at / Model::SIZE % Picked::SIZE,
                    at % Model::SIZE,
                );
                let scale =
                    2f32.powi(feature as i32 % 48 - 24) * if feature % 2 == 0 { 1.0 } else { -1.0 };
                match (row, k) {
                    (0..4, _) => {
                        let [big, small] = [2f32.powi(24) * scale, scale];
                        let terms = match row % 2 {
                            0 => [big, small, -big, small],
                            _ => [small, big, small, -big],
                        };
                        bf16::from_f32(terms[k])
                    }
                    _ if feature == 0 => negative,
                    _ => random_rows[at],
                }
            })
            .collect();
        let probabilities: Vec<f32> = (random(Eight::SIZE * Picked::SIZE, 0x5a17).into_iter())
            .enumerate()
            .map(|(at, v)| {
                if at < 4 * Picked::SIZE {
                    1.0
                } else {
                    v.to_f32().abs() + 0.125
                }
            })
            .collect();
        let expected: Vec<u16> = (0..Eight::SIZE * Model::SIZE)
            .map(|at| {
                let (row, feature) = (at / Model::SIZE, at % Model::SIZE);
                let term = |k: usize| {
                    let selection = row * Picked::SIZE + k;
                    probabilities[selection] * rows[selection * Model::SIZE + feature].to_f32()
                };
                bf16::from_f32((0..Picked::SIZE).fold(0.0, |sum, k| sum + term(k))).to_bits()
            })
            .collect();
        // Chip `c` holds selection `k` when `k % 2 == c`, as an expert split makes it: -0 elsewhere.
        let shares: Vec<bf16> = (0..2)
            .flat_map(|chip| {
                let rows = &rows;
                (0..rows.len()).map(
                    move |at| match at / Model::SIZE % Picked::SIZE % 2 == chip {
                        true => rows[at],
                        false => negative,
                    },
                )
            })
            .collect();
        let input = HostTensor::<bf16, m![{ Chips<2> }, Eight, Picked, Model]>::from_vec(shares)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let weights =
            HostTensor::<f32, m![{ Chips<2> }, Eight, Picked]>::from_vec(probabilities.repeat(2))
                .to_hbm::<Chips<2>, m![Eight, Picked, 1 # 2]>(&mut device.pdma)
                .await
                .unwrap();
        let sums = launch(reduce_two, (&mut device, &input, &weights))
            .await
            .unwrap()
            .to_host::<m![{ Chips<2> }, Eight, Model]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let bits: Vec<u16> = sums.iter().map(|v| v.to_bits()).collect();
        for (chip, bits) in bits.chunks_exact(expected.len()).enumerate() {
            let differ: Vec<_> = (bits.iter().zip(&expected).enumerate())
                .filter(|(_, (got, want))| got != want)
                .collect();
            let first = differ.first();
            assert!(
                differ.is_empty(),
                "chip {chip}: {} sums differ, first {first:?}",
                differ.len()
            );
        }
    }
}
