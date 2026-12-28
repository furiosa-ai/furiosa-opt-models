//! One BF16 row projected by NVFP4 weights under the experimental summed contract, without
//! restoring them: the fetch table lookup decodes each E2M1 code straight to BF16 into the
//! contraction, which sums every 16-input block; the vector engine multiplies each block sum by its
//! E4M3 scale, adds a row's blocks, divides by the tensor scale and adds the slices that hold parts
//! of the row. The live rows of a launch through such a weight are a todo.
//!
//! - A row splits into the input parts [`tiling::summed_parts`] derives, each in a slice.
//! - Each cluster keeps half of the outputs in the blocks [`tiling::summed_blocks`] derives, a
//!   block's parts in adjacent slices; the slices no block fills idle.

use super::Vector;
use crate::Module;
use crate::ops::functional::linear::tiling::{self, SUMMED};
use crate::ops::functional::normalization::Spread;
use crate::ops::primitives::method::{Direct, SLICES, Sub};
use crate::ops::primitives::scalar;
use crate::ops::primitives::{Contramap, Ordered, Packets};
use crate::tensor::live::Live;
use crate::tensor::memory::Memory;
use crate::tensor::parallel::Chip;
use crate::tensor::quant::BlockScaled;
use crate::tensor::quant::nvfp4::{Held, Scale, Scales, Summed, W4A16};
use core::borrow::Borrow;
use furiosa_opt_std::prelude::*;

/// Ways a row's inputs split over slices.
#[derive(Clone, Debug)]
struct Parts<I>(std::marker::PhantomData<I>);

impl<I: AxisName> AxisName for Parts<I> {
    const NAME: Ident = Ident::new("Parts");
    const SIZE: usize = tiling::summed_parts(I::SIZE);
}

/// Blocks each cluster keeps.
#[derive(Clone, Debug)]
struct Blocks<I, O>(std::marker::PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for Blocks<I, O> {
    const NAME: Ident = Ident::new("Blocks");
    const SIZE: usize = tiling::summed_blocks(I::SIZE, O::SIZE);
}

/// Slices of a block's span no part fills, so the blocks span a cluster's slices.
#[derive(Clone, Debug)]
struct Idle<I, O>(std::marker::PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for Idle<I, O> {
    const NAME: Ident = Ident::new("Idle");
    const SIZE: usize = SLICES / <Blocks<I, O> as AxisName>::SIZE / <Parts<I> as AxisName>::SIZE;
}

/// Rows of a block: each cluster keeps half of the outputs in its blocks.
#[derive(Clone, Debug)]
struct Rows<I, O>(std::marker::PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for Rows<I, O> {
    const NAME: Ident = Ident::new("Rows");
    const SIZE: usize = O::SIZE / 2 / <Blocks<I, O> as AxisName>::SIZE;
}

type Block<I, O> = Symbol<Rows<I, O>>;
type Ways<I> = Symbol<Parts<I>>;
type Spare<I, O> = Symbol<Idle<I, O>>;
/// The first half of the outputs in cluster 0, the second in cluster 1.
type Cluster<O> = m![O / (O / 2)];
/// A slice keeps one part of the rows of one block; the parts of a block are adjacent, innermost,
/// for the inter-slice reducer.
type Slices<I, O> =
    m![O % (O / 2) / ({ Block<I, O> }), 1 # ({ Spare<I, O> }), I / (I / ({ Ways<I> }))];
type Reduced<I, O> = m![O % (O / 2) / ({ Block<I, O> }), 1 # ({ Spare<I, O> }), 1 # ({ Ways<I> })];
/// A slice's part of a row's inputs.
type Part<I> = m![I % (I / ({ Ways<I> }))];
/// The rows of every block one pass covers.
type Elements<I, O> = m![O % ({ Block<I, O> }) = { SUMMED }];

/// One contiguous BF16 row through a weight under the summed contract.
impl<I: AxisName, O: AxisName, X: Memory, Y: Memory> Module<&Vector<I>>
    for BlockScaled<I, O, f4e2m1, f8e4m3, Scales<I, O>, Summed<W4A16, Y>, Chip, X>
where
    X::Tensor<f4e2m1, Chip, m![O, I]>: Borrow<HbmTensor<f4e2m1, Chip, m![O, I]>>,
    X::Tensor<f8e4m3, Chip, Scales<I, O>>: Borrow<HbmTensor<f8e4m3, Chip, Scales<I, O>>>,
    Held<Y>: Borrow<Scale>,
{
    type Output = Vector<O>;

    /// The codes decode to BF16 straight into the contraction, and the scales apply to the block
    /// sums, so no tile is restored.
    fn forward(&self, device: &mut Device, input: &Vector<I>) -> Self::Output {
        let global: &Scale = self.contract.scale.borrow();
        project(device, self.codes(), self.scales(), global, input.view())
    }
}

/// The live rows of a launch in HBM through a weight under the summed contract, into HBM.
impl<I: AxisName, O: AxisName, R: AxisName, X: Memory, Y: Memory>
    Module<(Live<(), R>, &HbmTensor<bf16, Chip, m![R, I]>)>
    for BlockScaled<I, O, f4e2m1, f8e4m3, Scales<I, O>, Summed<W4A16, Y>, Chip, X>
where
    X::Tensor<f4e2m1, Chip, m![O, I]>: Borrow<HbmTensor<f4e2m1, Chip, m![O, I]>>,
    X::Tensor<f8e4m3, Chip, Scales<I, O>>: Borrow<HbmTensor<f8e4m3, Chip, Scales<I, O>>>,
    Held<Y>: Borrow<Scale>,
{
    type Output = HbmTensor<bf16, Chip, m![R, O]>;

    fn forward(
        &self,
        _: &mut Device,
        _: (Live<(), R>, &HbmTensor<bf16, Chip, m![R, I]>),
    ) -> Self::Output {
        todo!("NPU summed NVFP4 projection of a launch's live rows, the codes left unrestored")
    }
}

/// The live rows of a launch on chip through a weight under the summed contract, into the feature
/// slices the next projection reads.
impl<'x, I: AxisName, O: AxisName, R: AxisName, C: M, S: M, F: M, X: Memory, Y: Memory>
    Module<&'x Live<DmTensor<bf16, Chip, C, S, m![R, { F }]>, R>>
    for BlockScaled<I, O, f4e2m1, f8e4m3, Scales<I, O>, Summed<W4A16, Y>, Chip, X>
where
    X::Tensor<f4e2m1, Chip, m![O, I]>: Borrow<HbmTensor<f4e2m1, Chip, m![O, I]>>,
    X::Tensor<f8e4m3, Chip, Scales<I, O>>: Borrow<HbmTensor<f8e4m3, Chip, Scales<I, O>>>,
    Held<Y>: Borrow<Scale>,
{
    type Output = Live<Spread<O, R>, R>;

    fn forward(
        &self,
        _: &mut Device,
        _: &'x Live<DmTensor<bf16, Chip, C, S, m![R, { F }]>, R>,
    ) -> Self::Output {
        todo!("NPU summed NVFP4 projection of a launch's live rows, the codes left unrestored")
    }
}

/// Every output `bf16(sum_b scale_b (sum_{k in b} code_k x_k) / global)`, the sums in FP32 and the
/// result rounded once. Each pass lands four rows of every block; the block scales land once.
fn project<I: AxisName, O: AxisName>(
    device: &mut Device,
    codes: &HbmTensor<f4e2m1, Chip, m![O, I]>,
    scales: &HbmTensor<f8e4m3, Chip, Scales<I, O>>,
    global: &Scale,
    input: HbmTensorView<'_, bf16, Chip, m![I]>,
) -> HbmTensor<bf16, Chip, m![O]> {
    // Every slice of a block's part holds that part of the row, in both clusters.
    let input: DmTensor<
        bf16,
        Chip,
        m![2],
        m![{ Symbol<Blocks<I, O>> }, 1 # ({ Spare<I, O> }), I / (I / ({ Ways<I> }))],
        Part<I>,
    > = input.to_dm(&mut device.tdma);
    // SAFETY: the copies of a block's part of the row sit where its slices are.
    let input: DmTensor<bf16, Chip, Cluster<O>, Slices<I, O>, Part<I>> = unsafe { input.reshape() };
    let input: TrfTensor<bf16, Chip, Cluster<O>, Slices<I, O>, m![1], m![1, { Part<I> }]> =
        Contramap::<TrfTensor<_, _, _, _, _, _>, Direct<Sub>>::new().forward(device, input.view());
    let global: DmTensor<f32, Chip, Cluster<O>, Slices<I, O>, m![1 # 8]> =
        global.to_dm(&mut device.tdma);
    let global = scalar::register(device, &global);
    let scales: DmTensor<
        f8e4m3,
        Chip,
        Cluster<O>,
        Slices<I, O>,
        m![O % ({ Block<I, O> }), { Part<I> } / 16],
    > = scales.to_dm(&mut device.tdma);
    let mut output: DmTensor<bf16, Chip, Cluster<O>, Reduced<I, O>, m![O % ({ Block<I, O> })]> =
        DmTensor::new();
    #[unroll]
    for pass in 0..(<Rows<I, O> as AxisName>::SIZE / SUMMED) {
        let at = SUMMED * pass;
        let scale: VrfTensor<f32, Chip, Cluster<O>, Slices<I, O>, m![{ Elements<I, O> }, { Part<I> } / 16]> = Contramap::<
            VrfTensor<_, _, _, _, _>,
            Ordered<
                Packets<
                    m![{ Elements<I, O> }, { Part<I> } / 128],
                    m![I / 16 % 8],
                    m![I / 16 % 8],
                    Elements<I, O>,
                    m![{ Part<I> } / 16],
                >,
                Sub,
            >,
        >::new()
        .forward(
            &mut *device,
            scales.view().tile::<m![O % ({ Block<I, O> })], SUMMED, m![{ Elements<I, O> } # ({ Block<I, O> }), { Part<I> } / 16]>(at),
        );
        let codes: DmTensor<f4e2m1, Chip, Cluster<O>, Slices<I, O>, m![{ Elements<I, O> }, { Part<I> }]> = codes
            .view()
            .tile::<m![O % ({ Block<I, O> })], SUMMED, m![O / (O / 2), O % (O / 2) / ({ Block<I, O> }), { Elements<I, O> } # ({ Block<I, O> }), I]>(at)
            .to_dm(&mut device.tdma);
        // A packet is one block of 16 BF16 values, which the packet reducer sums, so each block
        // sum meets its scale as a broadcast VRF read.
        device
            .main
            .begin(codes.view())
            .fetch::<m![{ Elements<I, O> }, { Part<I> } / 64], m![I % 64]>()
            .fetch_table_lookup::<bf16>()
            .collect::<m![{ Elements<I, O> }, { Part<I> } / 16], m![I % 16]>()
            .contract_outer::<m![{ Elements<I, O> }, { Part<I> } / 16, 1], m![I % 16], _, _, _>(&input)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Elements<I, O> }, { Part<I> } / 16, 1]>()
            .contract_lane::<m![{ Elements<I, O> }, { Part<I> } / 16, 1], m![1 # 8]>(LaneMode::Sequential)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale)
            .vector_intra_slice_reduce::<I, m![{ Elements<I, O> }, 1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_fp_div(&global)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<Reduced<I, O>, m![{ Elements<I, O> }, 1]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .cast::<bf16, m![1 # 16]>()
            .transpose::<m![1], m![{ Elements<I, O> } # 16]>()
            .commit_trim::<Elements<I, O>>()
            .commit_view(
                output
                    .view_mut()
                    .tile::<m![O % ({ Block<I, O> })], SUMMED, m![{ Elements<I, O> } #{!} ({ Block<I, O> })]>(at),
            );
    }
    output.to_hbm(&mut device.tdma)
}

#[cfg(test)]
mod tests {
    use crate::Module;
    use crate::tensor::parallel::Chip;
    use crate::tensor::quant::BlockScaled;
    use crate::tensor::quant::nvfp4::{Scales, Summed, W4A16};
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;
    use std::iter;

    axes![
        Hidden = 3840,
        Intermediate = 15360,
        Width = 4096,
        Span = 12288,
        Narrow = 2560,
        Uneven = 9728
    ];

    type Coded<I, O> = BlockScaled<I, O, f4e2m1, f8e4m3, Scales<I, O>, Summed<W4A16>>;

    #[device(chip = 1)]
    fn projected<I: AxisName, O: AxisName>(
        device: &mut Device,
        linear: &Coded<I, O>,
        input: &HbmTensor<bf16, Chip, m![I]>,
    ) -> HbmTensor<bf16, Chip, m![O]> {
        linear.forward(device, input)
    }

    /// Uniform values in `[0, 1)` from a xorshift state.
    fn uniform(count: usize, mut state: u64) -> impl Iterator<Item = f64> {
        (0..count).map(move |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        })
    }

    /// Random codes, E4M3 scales from 8 to 448 and a row in `[-2, 2)` project within one rounding
    /// to BF16 of the FP64 product, plus the FP32 sums' error: `2^-9` of the outputs' RMS.
    async fn rounds_the_product<I: AxisName, O: AxisName>(device: &mut Device, seed: u64) {
        let (i, o) = (I::SIZE, O::SIZE);
        let codes: Vec<f4e2m1> = uniform(o * i, seed)
            .map(|u| f4e2m1::from_bits((u * 16.0) as u8))
            .collect();
        let scales: Vec<f8e4m3> = uniform(o * i / 16, seed + 1)
            .map(|u| f8e4m3::from_f32((8.0 + 440.0 * u) as f32))
            .collect();
        let global = 2f32.powi(14) * 1.37;
        let row: Vec<bf16> = uniform(i, seed + 2)
            .map(|u| bf16::from_f32((4.0 * u - 2.0) as f32))
            .collect();
        let exact: Vec<f64> = (0..o)
            .map(|r| {
                (0..i)
                    .map(|c| {
                        let weight = f64::from(codes[r * i + c].to_f32())
                            * f64::from(scales[(r * i + c) / 16].to_f32())
                            / f64::from(global);
                        weight * f64::from(f32::from(row[c]))
                    })
                    .sum()
            })
            .collect();
        let linear = Coded::<I, O>::new(
            HostTensor::<f4e2m1, m![O, I]>::from_vec(codes)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            HostTensor::<f8e4m3, Scales<I, O>>::from_vec(scales)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            Summed::new(
                W4A16,
                HostTensor::<f32, m![1 # 8]>::from_vec(iter::once(global).chain([0.0; 7]))
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            ),
        );
        let input = HostTensor::<bf16, m![I]>::from_vec(row)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(projected, (&mut *device, &linear, &input))
            .await
            .unwrap()
            .to_host::<m![O]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let rms = (exact.iter().map(|e| e * e).sum::<f64>() / o as f64).sqrt();
        for (at, (got, want)) in output.iter().zip(&exact).enumerate() {
            let got = f64::from(f32::from(*got));
            assert!(
                (got - want).abs() <= want.abs() / 256.0 + rms / 512.0,
                "{}x{} output {at}: {got} for {want}",
                I::SIZE,
                O::SIZE
            );
        }
    }

    /// Gemma-4 12B's MLP projections: the up and gate projections keep a row's inputs whole in a
    /// slice, the down projection splits them in four.
    #[tokio::test(flavor = "current_thread")]
    async fn projects_gemma4_mlp_rows() {
        let mut device = crate::tests::open(projected.topology());
        rounds_the_product::<Hidden, Intermediate>(&mut device, 1).await;
        rounds_the_product::<Intermediate, Hidden>(&mut device, 4).await;
    }

    /// A Gemma 4 row stays whole beside 128 blocks a cluster, and its down projection's splits in
    /// four beside 32; an output that 128 blocks of whole passes do not split takes fewer blocks,
    /// and one that 256 split takes every slice.
    #[test]
    fn derives_the_widest_tiling() {
        use crate::ops::functional::linear::tiling::{summed_blocks, summed_parts};
        let tiling = |i, o| (summed_parts(i), summed_blocks(i, o));
        assert_eq!(tiling(3840, 15360), (1, 128));
        assert_eq!(tiling(15360, 3840), (4, 32));
        assert_eq!(tiling(4096, 12288), (1, 256));
        assert_eq!(tiling(2560, 9728), (1, 64));
    }

    /// Qwen3 8B's and 4B's up projections: a block in every slice, and blocks that leave three of a
    /// cluster's four slices idle.
    #[tokio::test(flavor = "current_thread")]
    async fn projects_rows_over_each_derived_tiling() {
        let mut device = crate::tests::open(projected.topology());
        rounds_the_product::<Width, Span>(&mut device, 7).await;
        rounds_the_product::<Narrow, Uneven>(&mut device, 10).await;
    }
}
