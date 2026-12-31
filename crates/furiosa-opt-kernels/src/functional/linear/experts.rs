//! Per-expert matrices selected by device-resident routing indices.
//!
//! - A chip holds `COUNT` whole experts, the router's experts `first..first + COUNT`; a selection
//!   of another chip's expert yields a row of -0, which adds to any value without changing it, so
//!   the chips' rows add up to its owner's row.
//! - A selected row projects through its expert's matrix in FP32 and rounds once to BF16.
//! - A row's selected rows add in FP32 in choice order, each times its probability, and the sum
//!   rounds once to BF16.

use crate::functional::collective::{AllReduce, ChipMap, all_reduce};
use crate::functional::linear::{Linear, linear};
use crate::functional::normalization::{Chunk, FeatureSlices};
use crate::functional::routing::{OfSelection, Probabilities};
use crate::primitives;
use crate::primitives::order::Packets;
use crate::primitives::reduce::Down;
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};
use crate::tensor::layout::{BroadcastClusters as Cluster, RowGroups as Layout};
use crate::tensor::{Chip, live};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Each row's selected experts, best first, each in the first word of an eight-byte pair.
pub(crate) type Indices<R, K, C = Chip> = HbmTensor<i32, C, m![R, K, 1 # 2]>;

/// Each row's `Width` features for each of its `K` selected experts.
pub(crate) type Rows<R, K, Width, C = Chip> = HbmTensor<bf16, C, m![R, K, Width]>;

/// One value a row and selection, in the first word of an eight-byte pair.
type Slots<D, R, K, C> = HbmTensor<D, C, m![R, K, 1 # 2]>;

/// The rows a projection writes at once beside its resident weight; a selected row takes the first.
type Band = live::Rows<64>;

/// Every row's selections, row after row.
#[derive(Clone, Debug)]
struct Selections<R, K>(PhantomData<(R, K)>);

impl<R: AxisName, K: AxisName> AxisName for Selections<R, K> {
    const NAME: Ident = Ident::new("Selections");
    const SIZE: usize = R::SIZE * K::SIZE;
}

impl<R: AxisName, K: AxisName> Selections<R, K> {
    /// Each selection's expert among `weights`, clamped into them for another chip's expert, and
    /// its mask: all ones for an expert of `weights`, zero for the others.
    #[inline(always)]
    fn locate<const N: usize, C: M>(
        device: &mut Device,
        indices: &Indices<R, K, C>,
        first: &HbmTensor<i32, C, m![1 # 8]>,
    ) -> (Slots<i32, R, K, C>, Slots<i32, R, K, C>) {
        use BitReq::{Ignore, Zero};
        type Each<D, R, K, C> = DmTensor<D, C, Cluster, m![1 # 256], m![R, K, 1 # 2]>;
        /// One value a packet, so no count of rows or selections has to fill one.
        type Packets<D, R, K, C> = DmTensor<D, C, Cluster, m![1 # 256], m![R, K, 1 # 8]>;
        let first = contramap::<
            DmTensor<i32, C, Cluster, m![1 # 256], m![1 # 8]>,
            { Transport::Tdma },
            (),
            _,
        >(device, first);
        let first =
            contramap::<VrfTensor<i32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                first.view(),
            );
        let indices = contramap::<Each<i32, R, K, C>, { Transport::Tdma }, (), _>(device, indices);
        let local = zip_with(
            device,
            ZipWith::<Packets<i32, R, K, C>>::words(|x, first| x.sub(first)),
            (indices.view(), &first),
        );
        let index = map(
            device,
            Map::<Packets<i32, R, K, C>>::words(|x| x.max(0).min(N as i32 - 1)),
            local.view(),
        );
        let mask = map(
            device,
            Map::<Packets<i32, R, K, C>>::tagged(
                [
                    Cmp::Less(0),
                    Cmp::Greater(N as i32 - 1),
                    Cmp::False,
                    Cmp::False,
                ],
                |x| {
                    x.and(0).or(Branched::imm(
                        TagGuard::matches([Zero, Zero, Ignore, Ignore]),
                        -1,
                    ))
                },
            ),
            local.view(),
        );
        (
            contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &index),
            contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &mask),
        )
    }
}

/// `output[r][k] = weights[indices[r][k] - first] @ row(r, k)`; -0 for an index outside
/// `first..first + N`.
impl<
    'x,
    Row: Fn(usize, usize) -> HbmTensorView<'x, bf16, C, E>,
    I: AxisName,
    Out: AxisName,
    R: AxisName,
    K: AxisName,
    E: M,
    const N: usize,
    C: M,
> Linear
    for (
        (Row, &Indices<R, K, C>, &HbmTensor<i32, C, m![1 # 8]>),
        &[HbmTensor<bf16, C, m![Out, I]>; N],
        &(),
    )
{
    type Output = Rows<R, K, Out, C>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Rows<R, K, Out, C> {
        let ((row, indices, first), weights, bias) = self;
        type Cs<W> = Symbol<Chunk<W>>;
        const { assert!(N > 0 && K::SIZE > 0) };
        let (index, mask) = Selections::locate::<N, _>(device, indices, first);
        let mut output = Rows::<R, K, Out, C>::new();
        let mut band: HbmTensor<bf16, C, m![Band, I]> = HbmTensor::new();
        for r in 0..R::SIZE {
            for k in 0..K::SIZE {
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        row(r, k),
                        band.view_mut()
                            .tile::<m![Band], 1, m![Band = 1 #{!} Band, I]>(0),
                    ),
                );
                let mut at: HbmTensor<i32, C, m![1]> = HbmTensor::new();
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        index
                            .view()
                            .tile::<m![R], 1, m![R = 1 # R, K, 1 # 2]>(r)
                            .tile::<m![K], 1, m![R = 1 # R, K = 1 # K, 1 # 2]>(k),
                        at.view_mut(),
                    ),
                );
                let expert =
                    contramap::<i32, { Transport::Tdma }, (), _>(device, at.view()) as usize;
                let mut sums: HbmTensor<f32, C, m![Band, Out]> = HbmTensor::new();
                linear(&mut *device, (&band, &weights[expert], bias, &mut sums));
                let mut first: HbmTensor<f32, C, m![Out]> = HbmTensor::new();
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        sums.view().tile::<m![Band], 1, m![Band = 1 # Band, Out]>(0),
                        first.view_mut(),
                    ),
                );
                let mut keep: HbmTensor<i32, C, m![1 # 2]> = HbmTensor::new();
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        mask.view()
                            .tile::<m![R], 1, m![R = 1 # R, K, 1 # 2]>(r)
                            .tile::<m![K], 1, m![R = 1 # R, K = 1 # K, 1 # 2]>(k),
                        keep.view_mut(),
                    ),
                );
                let keep = contramap::<
                    DmTensor<i32, C, Cluster, m![256], m![1 # 8]>,
                    { Transport::Tdma },
                    (),
                    _,
                >(device, keep.view().pad::<m![1 # 8]>());
                // SAFETY: every slice holds the mask; only the slice label changes.
                let keep: DmTensor<i32, C, Cluster, FeatureSlices<Out>, m![1 # 8]> =
                    unsafe { keep.reshape() };
                let keep = contramap::<
                    VrfTensor<i32, _, _, _, m![1 # 8]>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, keep.view());
                let first = contramap::<
                    DmTensor<f32, C, Cluster, FeatureSlices<Out>, m![Out % ({ Cs<Out> })]>,
                    { Transport::Tdma },
                    (),
                    _,
                >(device, &first);
                // The mask keeps the sum or clears it between two sign flips, so a cleared row is
                // -0 whatever the stand-in matrix made, Inf and NaN included.
                let rounded: DmTensor<
                    bf16,
                    C,
                    Cluster,
                    FeatureSlices<Out>,
                    m![Out % ({ Cs<Out> })],
                > = zip_with(
                    device,
                    ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, keep| {
                        x.plain()
                            .bits()
                            .xor(i32::MIN)
                            .and(keep)
                            .floats()
                            .narrow()
                            .mul(-1_f32)
                            .widen()
                    }),
                    (first.view(), &keep),
                );
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        rounded.view(),
                        output
                            .view_mut()
                            .tile::<m![R], 1, m![R = 1 #{!} R, K, Out]>(r)
                            .tile::<m![K], 1, m![R = 1 #{!} R, K = 1 #{!} K, Out]>(k),
                    ),
                );
            }
        }
        output
    }
}

/// Each row's selected rows weighted by their probabilities, folded in FP32 in choice order and
/// rounded once, on every chip of `C` its own rows.
impl<R: AxisName, K: AxisName, W: AxisName, C: M> Linear
    for (&Rows<R, K, W, C>, &Probabilities<R, K, C>, &())
{
    type Output = HbmTensor<bf16, C, m![R, W]>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> HbmTensor<bf16, C, m![R, W]> {
        let (rows, probabilities, ()) = self;
        type Cs<W> = Symbol<Chunk<W>>;
        type Lanes<R> = m![{ Layout<R>::Lanes }];
        let rows = contramap::<
            DmTensor<bf16, C, Cluster, FeatureSlices<W>, m![R, K, W % ({ Cs<W> })]>,
            { Transport::Tdma },
            (),
            _,
        >(device, rows);
        let probabilities = contramap::<
            DmTensor<f32, C, Cluster, m![256], m![R, K, 1 # 2]>,
            { Transport::Tdma },
            (),
            _,
        >(device, probabilities);
        // SAFETY: every slice holds every probability; only the slice label changes.
        let probabilities: DmTensor<f32, C, Cluster, FeatureSlices<W>, m![R, K, 1 # 2]> =
            unsafe { probabilities.reshape() };
        let mut sums: DmTensor<f32, C, Cluster, FeatureSlices<W>, m![R, W % ({ Cs<W> })]> =
            DmTensor::new();
        // A group's probabilities take a 32-byte VRF packet each, so each group loads its own.
        for group in 0..<Layout<R>::Groups as M>::SIZE {
            let weight = contramap::<
                VrfTensor<f32, C, Cluster, FeatureSlices<W>, m![{ Lanes<R> }, K, 1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                OfSelection<m![{ Lanes<R> }, K], m![1 # 8]>,
                _,
            >(
                &mut *device,
                probabilities
                    .view()
                    .tile::<Layout<R>::Groups, 1, Layout<R>::Elements<m![K, 1 # 2]>>(group),
            );
            type Order<R, K, W> = Packets<m![{ Lanes<R> }, K, W % ({ Cs<W> }) / 8], m![W % 8]>;
            type Place<R, W> = Layout<R>::GroupMut<m![W % ({ Cs<W> })]>;
            primitives::reduce(
                &mut *device,
                primitives::Reduce::<
                    { ReduceOp::Sum },
                    DmTensor<f32, C, Cluster, FeatureSlices<W>, Place<R, W>>,
                    Down<K, Order<R, K, W>, m![{ Lanes<R> }, W % ({ Cs<W> }) / 8], m![W % 8]>,
                >::on(|x| x.narrow().mul(&weight), |sum| sum.widen()),
                (
                    rows.view()
                        .tile::<Layout<R>::Groups, 1, Layout<R>::Elements<m![K, W % ({ Cs<W> })]>>(
                            group,
                        ),
                    sums.view_mut()
                        .tile::<Layout<R>::Groups, 1, Place<R, W>>(group),
                ),
            );
        }
        let rounded = map(
            &mut *device,
            Map::<
                DmTensor<bf16, C, Cluster, FeatureSlices<W>, m![R, W % ({ Cs<W> })]>,
                Packets<m![R, W % ({ Cs<W> }) / 8], m![W % 8]>,
            >::on(|sum| sum),
            sums.view(),
        );
        contramap::<HbmTensor<bf16, C, m![R, W]>, { Transport::Tdma }, (), _>(device, &rounded)
    }
}

/// The selected rows of every chip. A selection's row is nonzero on one chip, so they add exactly.
impl<R: AxisName, K: AxisName, W: AxisName, const N: usize> AllReduce
    for &Rows<R, K, W, ChipMap<N>>
{
    type Output = Rows<R, K, W, ChipMap<N>>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        type Flat<R, K> = Symbol<Selections<R, K>>;
        // SAFETY: the rows' selections in order; every cell keeps its address.
        let flat: HbmTensor<bf16, ChipMap<N>, m![{ Flat<R, K> }, W]> =
            unsafe { self.view().alias() };
        let flat = all_reduce(device, flat);
        // SAFETY: as above, back to the rows' selections.
        unsafe { flat.reshape() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::functional::normalization::tests::random;
    use crate::modules::feedforward::experts::Experts;
    use crate::tensor::layout::Eight;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![In = 256, Out = 128, Two = 2];

    /// Eight experts on this chip, the router's experts `FIRST..FIRST + 8` of sixteen.
    const FIRST: i32 = 4;

    /// Each row's two selections: one of this chip's experts and one of another chip's, never this
    /// chip's first or last expert, the stand-ins another chip's expert clamps to.
    const SELECTED: [i32; 16] = [5, 0, 6, 12, 7, 1, 8, 13, 9, 2, 10, 14, 6, 3, 9, 15];

    /// 2^127, the stand-ins' first column: times a row's first feature, 4, it overflows FP32.
    const HUGE: f32 = 1.7014118e38;

    #[device(chip = 1)]
    fn project(
        device: &mut Device,
        experts: &Experts<In, Out, 8>,
        input: &HbmTensor<bf16, Chip, m![Eight, In]>,
        indices: &Indices<Eight, Two>,
    ) -> Rows<Eight, Two, Out> {
        experts.forward(device, (input, indices))
    }

    /// A selection of one of this chip's experts is its matrix's product with the row, rounded
    /// once; a selection of another chip's expert is a row of -0, though its stand-in's FP32
    /// product overflows.
    #[tokio::test(flavor = "current_thread")]
    async fn projects_each_selection_through_its_expert() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(project.topology());
        let matrices: Vec<Vec<bf16>> = (0..8)
            .map(|expert| {
                let mut matrix = random(Out::SIZE * In::SIZE, 0x1234 + expert);
                if expert == 0 || expert == 7 {
                    matrix
                        .iter_mut()
                        .step_by(In::SIZE)
                        .for_each(|v| *v = bf16::from_f32(HUGE));
                }
                matrix
            })
            .collect();
        let mut weights = Vec::new();
        for matrix in &matrices {
            let matrix = HostTensor::<bf16, m![Out, In]>::from_vec(matrix.clone());
            weights.push(matrix.to_hbm(&mut device.pdma).await.unwrap());
        }
        let experts = Experts::<In, Out, 8> {
            weights: weights.try_into().unwrap(),
            first: HostTensor::<i32, m![1]>::from_vec(vec![FIRST])
                .to_hbm::<Chip, m![1 # 8]>(&mut device.pdma)
                .await
                .unwrap(),
        };
        let mut rows = random(Eight::SIZE * In::SIZE, 0x777);
        rows.iter_mut()
            .step_by(In::SIZE)
            .for_each(|v| *v = bf16::from_f32(4.0));
        let product = |matrix: &[bf16], row: usize, o: usize| -> f64 {
            (0..In::SIZE)
                .map(|i| {
                    f64::from(matrix[o * In::SIZE + i].to_f32())
                        * f64::from(rows[row * In::SIZE + i].to_f32())
                })
                .sum()
        };
        let overflows = |e: usize| {
            (0..Eight::SIZE).all(|row| product(&matrices[e], row, 0) > f64::from(f32::MAX))
        };
        assert!(
            overflows(0) && overflows(7),
            "each stand-in's product overflows FP32"
        );
        let input = HostTensor::<bf16, m![Eight, In]>::from_vec(rows.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let indices = HostTensor::<i32, m![Eight, Two]>::from_vec(SELECTED)
            .to_hbm::<Chip, m![Eight, Two, 1 # 2]>(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(project, (&mut device, &experts, &input, &indices))
            .await
            .unwrap()
            .to_host::<m![Eight, Two, Out]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (at, &index) in SELECTED.iter().enumerate() {
            let (row, local) = (at / Two::SIZE, index - FIRST);
            let got = &output[at * Out::SIZE..][..Out::SIZE];
            let Some(matrix) = usize::try_from(local)
                .ok()
                .and_then(|local| matrices.get(local))
            else {
                let negative = bf16::from_f32(-0.0).to_bits();
                let wrong = got.iter().find(|v| v.to_bits() != negative);
                assert!(wrong.is_none(), "selection {at}: {wrong:?} is not -0");
                continue;
            };
            for (o, got) in got.iter().enumerate() {
                // The FP32 sum's order differs from the f64 one's: allow its rounding a step.
                let want = bf16::from_f32(product(matrix, row, o) as f32).to_f32();
                let step = (want.abs() * 2f32.powi(-7)).max(f32::MIN_POSITIVE);
                assert!(
                    (got.to_f32() - want).abs() <= step,
                    "selection {at} output {o}"
                );
            }
        }
    }
}
