//! Wan residuals operate on the whole 256- or 512-row blocks produced by the video grid.

use super::attention::Rows as TokenRows;
use super::{Chips, Hidden};
use crate::Op;
use crate::load::Load;
use crate::ops::normalization::adaptive::blocks::{Block, Blocks, Halves, Lanes, Part};
use crate::ops::pointwise::add::{Add, Term};
use crate::specialize::diffusion::Run;
use crate::tensor::memory::{Hbm, Memory, residency::Residency};
use furiosa_opt_std::prelude::*;

/// Affine-free layer normalization with a timestep-dependent shift and scale.
#[derive(DeviceSend)]
pub(super) struct AdaptiveNorm;

/// Gate the self-attention residual and apply the learned cross-attention norm
/// to the same rounded rows in SRAM. Both results feed the next branch.
#[derive(DeviceSend, Load, Residency)]
#[residency(memory(X))]
pub(super) struct GatedNorm<X: Memory = Hbm> {
    weight: X::Tensor<bf16, Chips, m![Hidden]>,
    bias: X::Tensor<bf16, Chips, m![Hidden]>,
}

/// The two normalized branches and their output gates, in checkpoint order.
#[derive(DeviceSend)]
pub(super) struct Shifts {
    pub(super) self_norm: ShiftScale,
    pub(super) self_gate: Feature,
    pub(super) ffn_norm: ShiftScale,
    pub(super) ffn_gate: Feature,
}

/// The scale is an offset from one.
#[derive(DeviceSend)]
pub(super) struct ShiftScale {
    pub(super) shift: Feature,
    pub(super) scale: Feature,
}

type Feature = HbmTensor<bf16, Chips, m![Hidden]>;

type Tile<R> = Part<bf16, R, Hidden, Chips>;
type Terms<R> = (Tile<R>, Tile<R>);
type B<R> = Symbol<Block<R>>;
type Half<R> = Symbol<Halves<R>>;
type Rows<R> = Symbol<Lanes<R>>;
type Chunk = Symbol<Run<Hidden>>;
type Clusters<R> = m![{ B<R> } / ({ Half<R> })];
type Slices<R> = m![{ B<R> } % ({ Half<R> }) / ({ Rows<R> }), Hidden / ({ Chunk }) # 8];
type Features = m![Hidden % ({ Chunk })];
type FeatureTile<R> = DmTensor<bf16, Chips, Clusters<R>, Slices<R>, Features>;
type NormOperand<R> = VrfTensor<f32, Chips, Clusters<R>, Slices<R>, Features>;
type Packets<R> = normalization::RowPackets<m![{ B<R> } % ({ Rows<R> })], Run<Hidden>>;

impl<R: AxisName> Op<(&TokenRows<R>, &ShiftScale)> for AdaptiveNorm {
    type Output = TokenRows<R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, modulation): (&TokenRows<R>, &ShiftScale),
    ) -> Self::Output {
        let block = Block::<R>::new();
        let (shift, gain) = norm_operands::<R>(device, modulation);
        map_blocks::<R, Tile<R>>(
            device,
            tiles(),
            |device, at, tile| block.forward(device, (input, at, tile)),
            |device, _, tile, normalized| {
                normalization::apply(device, tile, &shift, &gain, normalized)
            },
        )
    }
}

impl<R: AxisName> Op<(&TokenRows<R>, &TokenRows<R>, &Feature)> for GatedNorm {
    type Output = (TokenRows<R>, TokenRows<R>);

    fn forward(
        &self,
        device: &mut Device,
        (input, branch, gate): (&TokenRows<R>, &TokenRows<R>, &Feature),
    ) -> Self::Output {
        let block = Block::<R>::new();
        let shift = block.forward(&mut *device, self.bias.view());
        let gate: FeatureTile<R> = gate.view().to_dm(&mut device.tdma);
        let scale: FeatureTile<R> = self.weight.view().to_dm(&mut device.tdma);
        // Keep both in SRAM. Release the gate register before loading the learned gain.
        let mut hidden = HbmTensor::new();
        let output = map_blocks::<R, Terms<R>>(
            device,
            (tiles(), tiles()),
            |device, at, terms| block.forward(device, ((input, branch), at, terms)),
            |device, at, terms, normalized| {
                let mut sum: Tile<R> = DmTensor::new();
                let gate = normalization::register(device, &gate);
                block.forward(device, ((&terms.0, &terms.1), &gate, &mut sum));
                drop(gate);
                block.forward(device, (&sum, &mut hidden, at));
                let gain = normalization::register(device, &scale);
                normalization::apply(device, &sum, &shift, &gain, normalized);
            },
        );
        (hidden, output)
    }
}

/// Return the rounded cross-attention residual and its adaptive normalization.
/// Both consumers use the same BF16 sum, and the normalization reads it in DM.
pub(super) fn residual_and_norm<R: AxisName>(
    device: &mut Device,
    input: &TokenRows<R>,
    branch: &TokenRows<R>,
    modulation: &ShiftScale,
) -> (TokenRows<R>, TokenRows<R>) {
    let block = Block::<R>::new();
    let (shift, gain) = norm_operands::<R>(device, modulation);
    let mut hidden = HbmTensor::new();
    let output = map_blocks::<R, Terms<R>>(
        device,
        (tiles(), tiles()),
        |device, at, terms| block.forward(device, ((input, branch), at, terms)),
        |device, at, terms, normalized| {
            let mut sum: Tile<R> = DmTensor::new();
            Add::of::<Packets<R>, m![1], m![Hidden % 8], Term, _, _, _, _>(
                device,
                (&terms.0, &terms.1),
            )
            .commit_view(sum.view_mut());
            block.forward(device, (&sum, &mut hidden, at));
            normalization::apply(device, &sum, &shift, &gain, normalized);
        },
    );
    (hidden, output)
}

fn norm_operands<R: AxisName>(
    device: &mut Device,
    ShiftScale { shift, scale }: &ShiftScale,
) -> (NormOperand<R>, NormOperand<R>) {
    let shift = Block::<R>::new().forward(&mut *device, shift.view());
    let scale: FeatureTile<R> = scale.view().to_dm(&mut device.tdma);
    (shift, normalization::gain(device, &scale))
}

/// Compute `input + gate * branch` in FP32 and round to BF16. Each chip must hold a
/// positive multiple of 256 rows, with the same row layout for both inputs.
pub(super) fn gated_residual<R: AxisName>(
    device: &mut Device,
    input: &TokenRows<R>,
    branch: &TokenRows<R>,
    gate: &Feature,
) -> TokenRows<R> {
    let block = Block::<R>::new();
    let gate = block.forward(&mut *device, gate.view());
    map_blocks::<R, Terms<R>>(
        device,
        (tiles(), tiles()),
        |device, at, terms| block.forward(device, ((input, branch), at, terms)),
        |device, _, terms, sum| block.forward(device, ((&terms.0, &terms.1), &gate, sum)),
    )
}

fn tiles<R: AxisName>() -> (Tile<R>, Tile<R>) {
    (DmTensor::new(), DmTensor::new())
}

/// Alternate two input slots and two output slots. Refill an input after its last reader.
fn map_blocks<R: AxisName, T>(
    device: &mut Device,
    (mut first, mut second): (T, T),
    load: impl Fn(&mut Device, usize, &mut T),
    mut apply: impl FnMut(&mut Device, usize, &T, &mut Tile<R>),
) -> TokenRows<R> {
    let count = const {
        assert!(R::SIZE > 0 && R::SIZE.is_multiple_of(Block::<R>::SIZE));
        assert!(Run::<Hidden>::SIZE * 8 == Hidden::SIZE);
        Blocks::<R>::SIZE
    };
    let block = Block::<R>::new();
    let mut output = HbmTensor::new();
    let (mut kept, mut held) = tiles::<R>();
    load(device, 0, &mut first);
    if const { Blocks::<R>::SIZE > 1 } {
        load(device, 1, &mut second);
    }
    for pair in 0..(count - 1) / 2 {
        let at = 2 * pair;
        apply(device, at, &first, &mut kept);
        load(device, at + 2, &mut first);
        block.forward(device, (&kept, &mut output, at));
        apply(device, at + 1, &second, &mut held);
        load(device, (at + 3).min(count - 1), &mut second);
        block.forward(device, (&held, &mut output, at + 1));
    }
    let at = (count - 1) / 2 * 2;
    apply(device, at, &first, &mut kept);
    block.forward(device, (&kept, &mut output, at));
    if const { Blocks::<R>::SIZE.is_multiple_of(2) } {
        apply(device, at + 1, &second, &mut held);
        block.forward(device, (&held, &mut output, at + 1));
    }
    output
}

pub(super) mod normalization {
    //! Centered LayerNorm for Wan's residual blocks and output head.
    //!
    //! Each slice holds a consecutive run of features for one or more rows.
    //! The tile fixes which slices reduce together, so each pass uses the original SRAM layout.

    use super::super::{Chips, EPSILON, Hidden};
    use crate::ops::normalization::Root;
    use furiosa_opt_std::prelude::*;

    type Features<E> = m![Hidden % ({ Symbol<E> })];
    type Packets<E> = m![{ Features<E> } / 8];
    type Lanes = m![Hidden % 8];
    pub(in crate::models::diffusion::wan::denoiser) type RowPackets<R, E> =
        m![{ R }, { Packets<E> }];
    type Quarters<R, E> = m![{ RowPackets<R, E> }, Hidden % 8 / 4 % 2];
    type FeaturePackets<R, E> = m![{ Packets<E> }, { R }];
    type FeatureQuarters<R, E> = m![{ FeaturePackets<R, E> }, Hidden % 8 / 4 % 2];
    type Statistics<R> = m![{ R }, 1 # 8];
    type Slices<G, E, const N: usize> = m![{ G }, Hidden / ({ Symbol<E> }) # { N }];
    type Groups<G, const N: usize> = m![{ G }, { Broadcast<N> }];
    type Operand<C, S, E> = VrfTensor<f32, Chips, C, S, Features<E>>;

    /// The head stores one feature run per slice. Residual tiles also carry a row axis.
    pub(in crate::models::diffusion::wan::denoiser) trait Layout<E: AxisName>:
        M
    {
        type Rows: M;
    }

    impl<E: AxisName> Layout<E> for Features<E> {
        type Rows = m![1];
    }

    impl<R: M, E: AxisName> Layout<E> for m![{ R }, { Features<E> }] {
        type Rows = R;
    }

    /// Load a per-feature operand for the pass that reads it.
    pub(in crate::models::diffusion::wan::denoiser) fn register<
        D: MaterializableScalar + FetchCast<f32>,
        C: M,
        S: M,
        E: AxisName,
    >(
        device: &mut Device,
        feature: &DmTensor<D, Chips, C, S, Features<E>>,
    ) -> Operand<C, S, E> {
        device
            .sub
            .begin(feature.view())
            .fetch::<Packets<E>, Lanes>()
            .fetch_cast::<f32>()
            .collect::<Packets<E>, Lanes>()
            .to_vrf()
    }

    /// Timestep scales are offsets from one. Keep the gain in FP32 through modulation.
    pub(in crate::models::diffusion::wan::denoiser) fn gain<
        D: MaterializableScalar + FetchCast<f32>,
        C: M,
        S: M,
        E: AxisName,
    >(
        device: &mut Device,
        scale: &DmTensor<D, Chips, C, S, Features<E>>,
    ) -> Operand<C, S, E> {
        device
            .main
            .begin(scale.view())
            .fetch::<Packets<E>, Lanes>()
            .fetch_cast::<f32>()
            .collect::<Packets<E>, Lanes>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, 1.0_f32)
            .vector_final()
            .to_vrf(&mut device.sub)
    }

    /// Reduce over each complete hidden row in FP32, then apply gain and shift and round to BF16.
    /// The N slices in each group cover the hidden width in runs of E features.
    pub(in crate::models::diffusion::wan::denoiser) fn apply<
        G: M,
        C: M,
        E: AxisName,
        T: Layout<E>,
        const N: usize,
    >(
        device: &mut Device,
        tile: &DmTensor<bf16, Chips, C, Slices<G, E, N>, T>,
        shift: &Operand<C, Slices<G, E, N>, E>,
        gain: &Operand<C, Slices<G, E, N>, E>,
        normalized: &mut DmTensor<bf16, Chips, C, Slices<G, E, N>, T>,
    ) {
        const {
            assert!(E::SIZE * N == Hidden::SIZE);
        }
        let mean: DmTensor<f32, Chips, C, Groups<G, N>, Statistics<T::Rows>> = device
            .main
            .begin(tile.view())
            .fetch::<RowPackets<T::Rows, E>, Lanes>()
            .fetch_cast::<f32>()
            .collect::<RowPackets<T::Rows, E>, Lanes>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<Quarters<T::Rows, E>, m![Hidden % 4]>()
            .vector_intra_slice_reduce::<Hidden, T::Rows, m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_fp_div(const { Hidden::SIZE as f32 })
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<Groups<G, N>, T::Rows>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: each row's reduced mean is replicated to its feature slices.
        let mean: DmTensor<f32, Chips, C, Slices<G, E, N>, Statistics<T::Rows>> =
            unsafe { mean.reshape() };
        let mean = device
            .sub
            .begin(mean.view())
            .fetch::<T::Rows, m![1 # 8]>()
            .collect::<T::Rows, m![1 # 8]>()
            .to_vrf::<Statistics<T::Rows>>();
        // Center twice from the same BF16 tile to avoid storing an FP32 tile between passes.
        let variance: DmTensor<f32, Chips, C, Groups<G, N>, Statistics<T::Rows>> = device
            .main
            .begin(tile.view())
            .fetch::<RowPackets<T::Rows, E>, Lanes>()
            .fetch_cast::<f32>()
            .collect::<RowPackets<T::Rows, E>, Lanes>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<Quarters<T::Rows, E>, m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &mean)
            .vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            .vector_intra_slice_reduce::<Hidden, T::Rows, m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_fp_div(const { Hidden::SIZE as f32 })
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<Groups<G, N>, T::Rows>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: each row's reduced variance is replicated to its feature slices.
        let variance: DmTensor<f32, Chips, C, Slices<G, E, N>, Statistics<T::Rows>> =
            unsafe { variance.reshape() };
        let inverse = Root::<T::Rows, m![1 # 8]>::of(&mut device.sub, variance.view(), |square| {
            square.vector_fp_binary(FpBinaryOp::AddF, EPSILON)
        })
        .to_vrf::<Statistics<T::Rows>>();
        device
            .main
            .begin(tile.view())
            .fetch::<FeaturePackets<T::Rows, E>, Lanes>()
            .fetch_cast::<f32>()
            .collect::<FeaturePackets<T::Rows, E>, Lanes>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<FeatureQuarters<T::Rows, E>, m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &mean)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain)
            .vector_widen_concat::<FeaturePackets<T::Rows, E>, Lanes>()
            .vector_clip(ClipBinaryOpF32::Add, shift)
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<Lanes>()
            .commit_view(normalized.view_mut());
    }
}

pub(super) mod modulation {
    //! Wan's learned timestep modulation tables and their per-feature device layout.

    use super::super::{Chips, Hidden};
    use crate::load::{Checkpoint, Context, Load, LoadError};
    use crate::tensor::memory::{Hbm, Memory, residency::Residency};
    use furiosa_opt_std::prelude::*;

    #[derive(DeviceSend, Load, Residency)]
    #[residency(memory(X))]
    #[load(tree)]
    pub(in crate::models::diffusion::wan::denoiser) struct Table<T: AxisName, X: Memory = Hbm>(
        X::Tensor<f32, Chips, m![T, Hidden]>,
    );

    impl<T: AxisName, X: Memory> Load<&Checkpoint> for Table<T, X>
    where
        X::Tensor<f32, Chips, m![T, Hidden]>: Load<HostTensor<f32, m![T, Hidden]>>,
    {
        fn load(context: &mut Context<'_>, source: &Checkpoint) -> Result<Self, LoadError> {
            context.checkpoint(source, |cx| {
                let values = cx.floats(source, &[1, T::SIZE, Hidden::SIZE])?;
                let host = HostTensor::<f32, m![T, Hidden]>::from_vec(values);
                Load::load(cx, host).map(Self)
            })
        }
    }

    pub(in crate::models::diffusion::wan::denoiser) type FeaturePart<D> =
        DmTensor<D, Chips, m![1 # 2], m![Hidden / 128 # 256], m![Hidden % 128]>;

    impl<T: AxisName> Table<T> {
        pub(in crate::models::diffusion::wan::denoiser) fn sum(
            &self,
            device: &mut Device,
            index: usize,
            timestep: &FeaturePart<bf16>,
        ) -> FeaturePart<f32> {
            let table: FeaturePart<f32> = self
                .0
                .view()
                .tile::<m![T], 1, m![T = 1 # T, Hidden]>(index)
                .to_dm(&mut device.tdma);
            let timestep = device
                .sub
                .begin(timestep.view())
                .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
                .to_vrf::<m![Hidden % 128]>();
            device
                .main
                .begin(table.view())
                .fetch::<m![Hidden % 128 / 8], m![Hidden % 8]>()
                .collect::<m![Hidden % 128 / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &timestep)
                .vector_final()
                .commit_trim::<m![Hidden % 8]>()
                .commit()
        }
    }
}
