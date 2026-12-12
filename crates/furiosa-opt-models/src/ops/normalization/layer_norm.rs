//! `(x - mean(x)) / sqrt(var(x) + epsilon) * w + b` per row.

use core::borrow::Borrow;

use super::{
    Chunk, Cluster, FeatureSlices, InDm, Learned, Lines, Root, Spread, Tile, TilePart, TileParts,
    TileRows,
};
use crate::load::{Checkpoint, Children, Context, Load, LoadError};
use crate::schedule::algebra::{Context as ExecContext, Method, Quant, Transfer, is_legal_mapping};
use crate::tensor::live::Live;
use crate::tensor::memory::residency::Residency;
use crate::tensor::scalar::F32;
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;

/// FP32 bits of the epsilon a [`LayerNorm`] adds when its type names none, `torch.nn.LayerNorm`'s.
pub(crate) const EPSILON: usize = 1e-5_f32.to_bits() as usize;

/// Per-row mean/variance normalization, then the checkpoint's `weight` scale and `bias`; `EPSILON`
/// holds epsilon's FP32 bits, which a load places in the `Epsilon` leaf.
#[derive(DeviceSend, Load, Residency)]
#[load(tree)]
#[residency(children(Weight, Epsilon))]
pub struct LayerNorm<Weight, Epsilon, const EPSILON: usize = { self::EPSILON }> {
    /// Learned scale per feature.
    pub weight: Weight,
    /// Learned offset per feature.
    pub bias: Weight,
    /// Scalar added to the variance before taking its square root.
    pub epsilon: Epsilon,
}

impl<Weight, Epsilon, const EPSILON: usize> LayerNorm<Weight, Epsilon, EPSILON> {
    pub fn new(weight: Weight, bias: Weight, epsilon: Epsilon) -> Self {
        Self {
            weight,
            bias,
            epsilon,
        }
    }
}

/// The scale and offset under `weight` and `bias`, the epsilon placed from `EPSILON`. By hand, with
/// the update below: a derived `with` field would rebuild the epsilon in every update.
impl<'a, Weight, Epsilon, const EPSILON: usize> Load<&'a Checkpoint>
    for LayerNorm<Weight, Epsilon, EPSILON>
where
    Weight: Load<&'a Checkpoint>,
    // TODO: place the epsilon on several chips from one host copy.
    Epsilon: Load<HostTensor<f32, m![{ m![1] }, { m![1] }]>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let mut children = Children::default();
            let weight = children.ask(cx.field("weight", "weight", |cx| Weight::load(cx, from)))?;
            let bias = children.ask(cx.field("bias", "bias", |cx| Weight::load(cx, from)))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            let epsilon = cx.field("epsilon", "epsilon", |cx| {
                Epsilon::load(cx, F32::<EPSILON>::host::<m![1], m![1]>())
            })?;
            Ok(Self::new(weight, bias, epsilon))
        })
    }
}

/// The scale and offset written in place, two rules of an update; the epsilon is no update
/// target.
impl<'t, 's, Weight, Epsilon, const EPSILON: usize>
    Load<(&'t mut LayerNorm<Weight, Epsilon, EPSILON>, &'s Checkpoint)>
    for &'t mut LayerNorm<Weight, Epsilon, EPSILON>
where
    for<'u> &'u mut Weight: Load<(&'u mut Weight, &'s Checkpoint)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (&'t mut LayerNorm<Weight, Epsilon, EPSILON>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            cx.field("weight", "weight", |cx| {
                <&mut Weight as Load<_>>::load(cx, (&mut into.weight, from))
            })?;
            cx.field("bias", "bias", |cx| {
                <&mut Weight as Load<_>>::load(cx, (&mut into.bias, from))
            })
            .map(drop)
        })?;
        Ok(into)
    }
}

impl<Weight, Epsilon, const EPSILON: usize, I> !Op<I> for LayerNorm<Weight, Epsilon, EPSILON> {}

impl<
    Width: AxisName,
    Rows: AxisName,
    const EPSILON: usize,
    const CONTEXT: ExecContext,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&HbmTensor<f32, m![1], m![Rows, Width]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for LayerNorm<HbmTensor<f32, m![1], m![Width]>, HbmTensor<f32, m![1], m![1]>, EPSILON>
{
    type Output = HbmTensor<f32, m![1], m![Rows, Width]>;

    fn forward(
        &self,
        _: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        _: &HbmTensor<f32, m![1], m![Rows, Width]>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, ExecContext::Main | ExecContext::Sub),
                "LayerNorm executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "LayerNorm on HBM requires Transfer::Noop or Transfer::Tdma"
            );
        }
        todo!("NPU layer normalization of FP32 rows with FP32 parameters")
    }
}

impl<
    Width: AxisName,
    Rows: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const EPSILON: usize,
> crate::Module<&HbmTensor<f32, m![1], m![Rows, Width]>, PlainEnvArg, &mut ()>
    for LayerNorm<HbmTensor<f32, m![1], m![Width]>, HbmTensor<f32, m![1], m![1]>, EPSILON>
{
    type Output = HbmTensor<f32, m![1], m![Rows, Width]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &HbmTensor<f32, m![1], m![Rows, Width]>,
    ) -> HbmTensor<f32, m![1], m![Rows, Width]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ ExecContext::Main }>>::default(),
            state,
            input,
        )
    }
}

/// The FP32 vectors of the features the normalizing pass keeps in its registers: weight and bias.
const VECTORS: usize = 2;

/// The owned norm runs as its borrowed view.
impl<
    D,
    W: AxisName,
    R: AxisName,
    Chips: M,
    const EPSILON: usize,
    const CONTEXT: ExecContext,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&HbmTensor<D, Chips, m![R, W]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for LayerNorm<HbmTensor<bf16, Chips, m![W]>, HbmTensor<f32, Chips, m![1]>, EPSILON>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    type Output = HbmTensor<bf16, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        input: &HbmTensor<D, Chips, m![R, W]>,
    ) -> Self::Output {
        let view: LayerNorm<_, _, EPSILON> =
            LayerNorm::new(&self.weight, &self.bias, &self.epsilon);
        Module::forward(&view, device, method, state, input)
    }
}

impl<
    D,
    W: AxisName,
    R: AxisName,
    Chips: M,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const EPSILON: usize,
> crate::Module<&HbmTensor<D, Chips, m![R, W]>, PlainEnvArg, &mut ()>
    for LayerNorm<HbmTensor<bf16, Chips, m![W]>, HbmTensor<f32, Chips, m![1]>, EPSILON>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    type Output = HbmTensor<bf16, Chips, m![R, W]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &HbmTensor<D, Chips, m![R, W]>,
    ) -> HbmTensor<bf16, Chips, m![R, W]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ ExecContext::Main }>>::default(),
            state,
            input,
        )
    }
}

fn tile_mean_on<const U: Tu, D, R: AxisName, W: AxisName, Chips: M>(
    tu: &mut TuContext<U>,
    rows: &Tile<D, R, W, VECTORS, Chips>,
) -> DmTensor<
    f32,
    Chips,
    m![R % ({ Symbol<TileRows<W, VECTORS>> }) / ({ Symbol<Lines<W, VECTORS>> })],
    m![R % ({ Symbol<Lines<W, VECTORS>> }), { Symbol<TileParts<W, VECTORS>> }],
    m![1 # 8],
>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    tu.begin(rows.view())
        .fetch::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ TilePart<W, VECTORS> } / 8, W % 8 / 4 % 2], m![W % 4]>()
        .vector_intra_slice_reduce::<W, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(const { W::SIZE as f32 })
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<
            m![R % ({ Symbol<Lines<W, VECTORS>> }), { Symbol<TileParts<W, VECTORS>> }],
            m![1],
        >(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

type TileVrf<R, W, Chips, E> = VrfTensor<
    f32,
    Chips,
    m![R % ({ Symbol<TileRows<W, VECTORS>> }) / ({ Symbol<Lines<W, VECTORS>> })],
    m![R % ({ Symbol<Lines<W, VECTORS>> }), W / (W / ({ Symbol<TileParts<W, VECTORS>> }))],
    E,
>;

fn tile_variance_on<const U: Tu, D, R: AxisName, W: AxisName, Chips: M>(
    tu: &mut TuContext<U>,
    rows: &Tile<D, R, W, VECTORS, Chips>,
    mean: &TileVrf<R, W, Chips, m![1 # 8]>,
) -> DmTensor<
    f32,
    Chips,
    m![R % ({ Symbol<TileRows<W, VECTORS>> }) / ({ Symbol<Lines<W, VECTORS>> })],
    m![R % ({ Symbol<Lines<W, VECTORS>> }), { Symbol<TileParts<W, VECTORS>> }],
    m![1 # 8],
>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    tu.begin(rows.view())
        .fetch::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ TilePart<W, VECTORS> } / 8, W % 8 / 4 % 2], m![W % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<W, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(const { W::SIZE as f32 })
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<
            m![R % ({ Symbol<Lines<W, VECTORS>> }), { Symbol<TileParts<W, VECTORS>> }],
            m![1],
        >(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn tile_apply_on<const U: Tu, D, R: AxisName, W: AxisName, Chips: M>(
    tu: &mut TuContext<U>,
    rows: &Tile<D, R, W, VECTORS, Chips>,
    mean: &TileVrf<R, W, Chips, m![1 # 8]>,
    inverse: &TileVrf<R, W, Chips, m![1 # 8]>,
    weight: &TileVrf<R, W, Chips, m![{ TilePart<W, VECTORS> }]>,
    bias: &TileVrf<R, W, Chips, m![{ TilePart<W, VECTORS> }]>,
    normalized: &mut Tile<bf16, R, W, VECTORS, Chips>,
) where
    D: MaterializableScalar + FetchCast<f32>,
{
    tu.begin(rows.view())
        .fetch::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ TilePart<W, VECTORS> } / 8, W % 8 / 4 % 2], m![W % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight)
        .vector_widen_concat::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, bias)
        .vector_final()
        .cast::<bf16, m![W % 8 # 16]>()
        .commit_trim::<m![W % 8]>()
        .commit_view(normalized.view_mut());
}

/// Rows of `D` as `bf16((x - mean) / sqrt(var + eps) * w + b)`, the variance of the centered rows,
/// FP32 inside, tile `t` computing while `t + 1` arrives and `t - 1` is stored.
impl<
    'w,
    D,
    W: AxisName,
    R: AxisName,
    Chips: M,
    const EPSILON: usize,
    const CONTEXT: ExecContext,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&HbmTensor<D, Chips, m![R, W]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for LayerNorm<&'w HbmTensor<bf16, Chips, m![W]>, &'w HbmTensor<f32, Chips, m![1]>, EPSILON>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    type Output = HbmTensor<bf16, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: &HbmTensor<D, Chips, m![R, W]>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, ExecContext::Main | ExecContext::Sub),
                "LayerNorm executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "LayerNorm on HBM requires Transfer::Noop or Transfer::Tdma"
            );
        }
        let weight = super::tile_feature::<R, W, VECTORS, Chips>(device, self.weight);
        let bias = super::tile_feature::<R, W, VECTORS, Chips>(device, self.bias);
        let epsilon: Tile<f32, R, W, VECTORS, Chips, m![1 # 8]> = self
            .epsilon
            .view()
            .pad::<m![1 # 8]>()
            .to_dm(&mut device.tdma);
        let epsilon = device
            .sub
            .begin(epsilon.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf::<m![1 # 8]>();
        type Statistic<R, W, Chips> = DmTensor<
            f32,
            Chips,
            m![R % ({ Symbol<TileRows<W, VECTORS>> }) / ({ Symbol<Lines<W, VECTORS>> })],
            m![R % ({ Symbol<Lines<W, VECTORS>> }), { Symbol<TileParts<W, VECTORS>> }],
            m![1 # 8],
        >;
        super::tile_loop::<D, R, W, VECTORS, Chips>(device, input, |device, rows, normalized| {
            // SAFETY: every slice of a row holds the same statistic.
            let agree =
                |sums: Statistic<R, W, Chips>| -> Tile<f32, R, W, VECTORS, Chips, m![1 # 8]> {
                    unsafe { sums.reshape() }
                };
            let total = if const { matches!(CONTEXT, ExecContext::Sub) } {
                tile_mean_on::<{ Tu::Sub }, D, R, W, Chips>(&mut device.sub, rows)
            } else {
                tile_mean_on::<{ Tu::Main }, D, R, W, Chips>(&mut device.main, rows)
            };
            let total = agree(total);
            let mean = device
                .sub
                .begin(total.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf::<m![1 # 8]>();
            let spread = if const { matches!(CONTEXT, ExecContext::Sub) } {
                tile_variance_on::<{ Tu::Sub }, D, R, W, Chips>(&mut device.sub, rows, &mean)
            } else {
                tile_variance_on::<{ Tu::Main }, D, R, W, Chips>(&mut device.main, rows, &mean)
            };
            let spread = agree(spread);
            let inverse = device
                .sub
                .begin(spread.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &epsilon)
                .vector_fp_unary(FpUnaryOp::Sqrt)
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .to_vrf::<m![1 # 8]>();
            if const { matches!(CONTEXT, ExecContext::Sub) } {
                tile_apply_on::<{ Tu::Sub }, D, R, W, Chips>(
                    &mut device.sub,
                    rows,
                    &mean,
                    &inverse,
                    &weight,
                    &bias,
                    normalized,
                );
            } else {
                tile_apply_on::<{ Tu::Main }, D, R, W, Chips>(
                    &mut device.main,
                    rows,
                    &mean,
                    &inverse,
                    &weight,
                    &bias,
                    normalized,
                );
            }
        })
    }
}

impl<
    'w,
    D,
    W: AxisName,
    R: AxisName,
    Chips: M,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const EPSILON: usize,
> crate::Module<&HbmTensor<D, Chips, m![R, W]>, PlainEnvArg, &mut ()>
    for LayerNorm<&'w HbmTensor<bf16, Chips, m![W]>, &'w HbmTensor<f32, Chips, m![1]>, EPSILON>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    type Output = HbmTensor<bf16, Chips, m![R, W]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &HbmTensor<D, Chips, m![R, W]>,
    ) -> HbmTensor<bf16, Chips, m![R, W]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ ExecContext::Main }>>::default(),
            state,
            input,
        )
    }
}

fn spread_mean_on<const U: Tu, Width: AxisName, Rows: M, Chips: M, E: M>(
    tu: &mut TuContext<U>,
    input: DmTensorView<'_, bf16, Chips, Cluster, FeatureSlices<Width>, E>,
) -> DmTensor<f32, Chips, Cluster, m![1 # 256], m![{ Rows }, 1 # 8]> {
    type Reduced = m![1 # 256];
    type Time<W, R> = m![{ R }, W % ({ Symbol<Chunk<W>> }) / 8];
    type Narrow<W, R> = m![{ R }, W % ({ Symbol<Chunk<W>> }) / 4];
    tu.begin(input)
        .fetch::<Time<Width, Rows>, m![Width % 8]>()
        .fetch_cast::<f32>()
        .collect::<Time<Width, Rows>, m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Narrow<Width, Rows>, m![Width % 4]>()
        .vector_intra_slice_reduce::<Width, Rows, m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(const { Width::SIZE as f32 })
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<Reduced, Rows>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn spread_variance_on<const U: Tu, Width: AxisName, Rows: M, Chips: M, E: M>(
    tu: &mut TuContext<U>,
    input: DmTensorView<'_, bf16, Chips, Cluster, FeatureSlices<Width>, E>,
    mean: &VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![{ Rows }, 1 # 8]>,
) -> DmTensor<f32, Chips, Cluster, m![1 # 256], m![{ Rows }, 1 # 8]> {
    type Reduced = m![1 # 256];
    type Time<W, R> = m![{ R }, W % ({ Symbol<Chunk<W>> }) / 8];
    type Narrow<W, R> = m![{ R }, W % ({ Symbol<Chunk<W>> }) / 4];
    tu.begin(input)
        .fetch::<Time<Width, Rows>, m![Width % 8]>()
        .fetch_cast::<f32>()
        .collect::<Time<Width, Rows>, m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Narrow<Width, Rows>, m![Width % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Width, Rows, m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(const { Width::SIZE as f32 })
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<Reduced, Rows>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn spread_apply_on<const U: Tu, Width: AxisName, Rows: M, Chips: M, E: M, O: M>(
    tu: &mut TuContext<U>,
    input: DmTensorView<'_, bf16, Chips, Cluster, FeatureSlices<Width>, E>,
    mean: &VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![{ Rows }, 1 # 8]>,
    inverse: &VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![{ Rows }, 1 # 8]>,
    weight: &VrfTensor<
        f32,
        Chips,
        Cluster,
        FeatureSlices<Width>,
        m![Width % ({ Symbol<Chunk<Width>> })],
    >,
    bias: &VrfTensor<
        f32,
        Chips,
        Cluster,
        FeatureSlices<Width>,
        m![Width % ({ Symbol<Chunk<Width>> })],
    >,
    output: DmTensorViewMut<'_, bf16, Chips, Cluster, FeatureSlices<Width>, O>,
) {
    type Time<W, R> = m![{ R }, W % ({ Symbol<Chunk<W>> }) / 8];
    type Narrow<W, R> = m![{ R }, W % ({ Symbol<Chunk<W>> }) / 4];
    tu.begin(input)
        .fetch::<Time<Width, Rows>, m![Width % 8]>()
        .fetch_cast::<f32>()
        .collect::<Time<Width, Rows>, m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Narrow<Width, Rows>, m![Width % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight)
        .vector_widen_concat::<Time<Width, Rows>, m![Width % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, bias)
        .vector_final()
        .cast::<bf16, m![Width % 8 # 16]>()
        .commit_trim::<m![Width % 8]>()
        .commit_view(output);
}

impl<Width: AxisName, const EPSILON: usize, Chips: M>
    LayerNorm<HbmTensor<bf16, Chips, m![Width]>, HbmTensor<f32, Chips, m![1]>, EPSILON>
{
    fn normalize_spread<const CONTEXT: ExecContext, Rows: M, E: M, O: M>(
        &self,
        device: &mut Device,
        weight_dm: &InDm<Width, Chips>,
        bias_dm: &InDm<Width, Chips>,
        eps_dm: &DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![1 # 8]>,
        input: DmTensorView<'_, bf16, Chips, Cluster, FeatureSlices<Width>, E>,
        output: DmTensorViewMut<'_, bf16, Chips, Cluster, FeatureSlices<Width>, O>,
    ) {
        let total = if const { matches!(CONTEXT, ExecContext::Sub) } {
            spread_mean_on::<{ Tu::Sub }, Width, Rows, Chips, E>(&mut device.sub, input.clone())
        } else {
            spread_mean_on::<{ Tu::Main }, Width, Rows, Chips, E>(&mut device.main, input.clone())
        };
        // SAFETY: every feature slice holds the same reduced row mean.
        let total: DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![{ Rows }, 1 # 8]> =
            unsafe { total.reshape() };
        let mean: VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![{ Rows }, 1 # 8]> =
            device
                .sub
                .begin(total.view())
                .fetch::<Rows, m![1 # 8]>()
                .collect::<Rows, m![1 # 8]>()
                .to_vrf();

        let spread = if const { matches!(CONTEXT, ExecContext::Sub) } {
            spread_variance_on::<{ Tu::Sub }, Width, Rows, Chips, E>(
                &mut device.sub,
                input.clone(),
                &mean,
            )
        } else {
            spread_variance_on::<{ Tu::Main }, Width, Rows, Chips, E>(
                &mut device.main,
                input.clone(),
                &mean,
            )
        };
        // SAFETY: every feature slice holds the same reduced row variance.
        let spread: DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![{ Rows }, 1 # 8]> =
            unsafe { spread.reshape() };
        let epsilon: VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![1 # 8]> = device
            .sub
            .begin(eps_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let inverse: VrfTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![{ Rows }, 1 # 8]> =
            Root::<Rows, m![1 # 8]>::of(&mut device.sub, spread.view(), |sq| {
                sq.vector_fp_binary(FpBinaryOp::AddF, &epsilon)
            })
            .to_vrf();
        let weight = weight_dm.lanes(device);
        let bias = bias_dm.lanes(device);

        if const { matches!(CONTEXT, ExecContext::Sub) } {
            spread_apply_on::<{ Tu::Sub }, Width, Rows, Chips, E, O>(
                &mut device.sub,
                input,
                &mean,
                &inverse,
                &weight,
                &bias,
                output,
            );
        } else {
            spread_apply_on::<{ Tu::Main }, Width, Rows, Chips, E, O>(
                &mut device.main,
                input,
                &mean,
                &inverse,
                &weight,
                &bias,
                output,
            );
        }
    }
}

fn row_dm_mean_on<const U: Tu, D, Chips: M, Cl: M, Sl: M, P: M, Width: AxisName>(
    tu: &mut TuContext<U>,
    input: DmTensorView<'_, D, Chips, Cl, Sl, m![{ P }, Width]>,
) -> DmTensor<f32, Chips, Cl, Sl, m![{ P }, 1 # 8]>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    tu.begin(input)
        .fetch::<m![{ P }, Width / 8], m![Width % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ P }, Width / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ P }, Width / 8, Width % 8 / 4 % 2], m![Width % 4]>()
        .vector_intra_slice_reduce::<Width, P, m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(const { Width::SIZE as f32 })
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn row_dm_variance_on<const U: Tu, D, Chips: M, Cl: M, Sl: M, P: M, Width: AxisName>(
    tu: &mut TuContext<U>,
    input: DmTensorView<'_, D, Chips, Cl, Sl, m![{ P }, Width]>,
    mean: &VrfTensor<f32, Chips, Cl, Sl, m![{ P }, 1 # 8]>,
) -> DmTensor<f32, Chips, Cl, Sl, m![{ P }, 1 # 8]>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    tu.begin(input)
        .fetch::<m![{ P }, Width / 8], m![Width % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ P }, Width / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ P }, Width / 8, Width % 8 / 4 % 2], m![Width % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Width, P, m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(const { Width::SIZE as f32 })
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn row_dm_apply_on<const U: Tu, D, Chips: M, Cl: M, Sl: M, P: M, Width: AxisName>(
    tu: &mut TuContext<U>,
    input: DmTensorView<'_, D, Chips, Cl, Sl, m![{ P }, Width]>,
    mean: &VrfTensor<f32, Chips, Cl, Sl, m![{ P }, 1 # 8]>,
    inverse: &VrfTensor<f32, Chips, Cl, Sl, m![{ P }, 1 # 8]>,
    weight: &VrfTensor<f32, Chips, Cl, Sl, m![Width]>,
    bias: &VrfTensor<f32, Chips, Cl, Sl, m![Width]>,
) -> DmTensor<bf16, Chips, Cl, Sl, m![{ P }, Width]>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    tu.begin(input)
        .fetch::<m![{ P }, Width / 8], m![Width % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ P }, Width / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ P }, Width / 8, Width % 8 / 4 % 2], m![Width % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, mean)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight)
        .vector_widen_concat::<m![{ P }, Width / 8], m![Width % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, bias)
        .vector_final()
        .cast::<bf16, m![Width % 8 # 16]>()
        .commit_trim::<m![Width % 8]>()
        .commit()
}

impl<
    'x,
    D,
    Cl: M,
    Sl: M,
    P: M,
    Width: AxisName,
    const EPSILON: usize,
    Chips: M,
    W,
    E,
    const CONTEXT: ExecContext,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        &'x DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>,
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for LayerNorm<W, E, EPSILON>
where
    D: MaterializableScalar + FetchCast<f32>,
    W: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
    E: Borrow<HbmTensor<f32, Chips, m![1]>>,
{
    type Output = DmTensor<bf16, Chips, Cl, Sl, m![{ P }, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: &'x DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>,
    ) -> Self::Output {
        const {
            assert!(
                is_legal_mapping::<DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>>(),
                "LayerNorm DM input must satisfy five-level Mapping bounds"
            );
            assert!(
                matches!(CONTEXT, ExecContext::Main | ExecContext::Sub),
                "LayerNorm executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop),
                "LayerNorm on DM preserves mapping and requires Transfer::Noop"
            );
        }
        let total = if const { matches!(CONTEXT, ExecContext::Sub) } {
            row_dm_mean_on::<{ Tu::Sub }, D, Chips, Cl, Sl, P, Width>(&mut device.sub, input.view())
        } else {
            row_dm_mean_on::<{ Tu::Main }, D, Chips, Cl, Sl, P, Width>(
                &mut device.main,
                input.view(),
            )
        };
        let mean: VrfTensor<f32, Chips, Cl, Sl, m![{ P }, 1 # 8]> = device
            .sub
            .begin(total.view())
            .fetch::<P, m![1 # 8]>()
            .collect::<P, m![1 # 8]>()
            .to_vrf();
        let spread = if const { matches!(CONTEXT, ExecContext::Sub) } {
            row_dm_variance_on::<{ Tu::Sub }, D, Chips, Cl, Sl, P, Width>(
                &mut device.sub,
                input.view(),
                &mean,
            )
        } else {
            row_dm_variance_on::<{ Tu::Main }, D, Chips, Cl, Sl, P, Width>(
                &mut device.main,
                input.view(),
                &mean,
            )
        };
        let eps_dm: DmTensor<f32, Chips, Cl, Sl, m![1 # 8]> = self
            .epsilon
            .borrow()
            .view()
            .pad::<m![1 # 8]>()
            .to_dm(&mut device.tdma);
        let epsilon: VrfTensor<f32, Chips, Cl, Sl, m![1 # 8]> = device
            .sub
            .begin(eps_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let inverse: VrfTensor<f32, Chips, Cl, Sl, m![{ P }, 1 # 8]> =
            Root::<P, m![1 # 8]>::of(&mut device.sub, spread.view(), |sq| {
                sq.vector_fp_binary(FpBinaryOp::AddF, &epsilon)
            })
            .to_vrf();
        let weight_dm: DmTensor<bf16, Chips, Cl, Sl, m![Width]> =
            self.weight.borrow().to_dm(&mut device.tdma);
        let weight: VrfTensor<f32, Chips, Cl, Sl, m![Width]> = device
            .sub
            .begin(weight_dm.view())
            .fetch::<m![Width / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width / 8], m![Width % 8]>()
            .to_vrf();
        let bias_dm: DmTensor<bf16, Chips, Cl, Sl, m![Width]> =
            self.bias.borrow().to_dm(&mut device.tdma);
        let bias: VrfTensor<f32, Chips, Cl, Sl, m![Width]> = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![Width / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width / 8], m![Width % 8]>()
            .to_vrf();
        if const { matches!(CONTEXT, ExecContext::Sub) } {
            row_dm_apply_on::<{ Tu::Sub }, D, Chips, Cl, Sl, P, Width>(
                &mut device.sub,
                input.view(),
                &mean,
                &inverse,
                &weight,
                &bias,
            )
        } else {
            row_dm_apply_on::<{ Tu::Main }, D, Chips, Cl, Sl, P, Width>(
                &mut device.main,
                input.view(),
                &mean,
                &inverse,
                &weight,
                &bias,
            )
        }
    }
}

impl<
    D,
    Cl: M,
    Sl: M,
    P: M,
    Width: AxisName,
    const EPSILON: usize,
    Chips: M,
    W,
    E,
    const CONTEXT: ExecContext,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for LayerNorm<W, E, EPSILON>
where
    D: MaterializableScalar + FetchCast<f32>,
    W: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
    E: Borrow<HbmTensor<f32, Chips, m![1]>>,
{
    type Output = DmTensor<bf16, Chips, Cl, Sl, m![{ P }, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        input: DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>,
    ) -> Self::Output {
        Module::forward(self, device, method, state, &input)
    }
}

impl<
    'x,
    D,
    Cl: M,
    Sl: M,
    P: M,
    Width: AxisName,
    Chips: M,
    W,
    E,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const EPSILON: usize,
> crate::Module<&'x DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>, PlainEnvArg, &mut ()>
    for LayerNorm<W, E, EPSILON>
where
    D: MaterializableScalar + FetchCast<f32>,
    W: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
    E: Borrow<HbmTensor<f32, Chips, m![1]>>,
{
    type Output = DmTensor<bf16, Chips, Cl, Sl, m![{ P }, Width]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &'x DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>,
    ) -> DmTensor<bf16, Chips, Cl, Sl, m![{ P }, Width]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ ExecContext::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<
    D,
    Cl: M,
    Sl: M,
    P: M,
    Width: AxisName,
    Chips: M,
    W,
    E,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const EPSILON: usize,
> crate::Module<DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>, PlainEnvArg, &mut ()>
    for LayerNorm<W, E, EPSILON>
where
    D: MaterializableScalar + FetchCast<f32>,
    W: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
    E: Borrow<HbmTensor<f32, Chips, m![1]>>,
{
    type Output = DmTensor<bf16, Chips, Cl, Sl, m![{ P }, Width]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: DmTensor<D, Chips, Cl, Sl, m![{ P }, Width]>,
    ) -> DmTensor<bf16, Chips, Cl, Sl, m![{ P }, Width]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ ExecContext::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<
    'x,
    Width: AxisName,
    Rows: AxisName,
    const EPSILON: usize,
    Chips: M,
    const CONTEXT: ExecContext,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&'x Spread<Width, Rows, Chips>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for LayerNorm<HbmTensor<bf16, Chips, m![Width]>, HbmTensor<f32, Chips, m![1]>, EPSILON>
{
    type Output = Spread<Width, Rows, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: &'x Spread<Width, Rows, Chips>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, ExecContext::Main | ExecContext::Sub),
                "LayerNorm executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "LayerNorm on Spread requires Transfer::Noop or Transfer::Tdma"
            );
        }
        let weight_dm: InDm<Width, Chips> = self.weight.to_dm(&mut device.tdma);
        let bias_dm: InDm<Width, Chips> = self.bias.to_dm(&mut device.tdma);
        let eps_dm: DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![1 # 8]> = self
            .epsilon
            .view()
            .pad::<m![1 # 8]>()
            .to_dm(&mut device.tdma);
        let mut output = Spread::<Width, Rows, Chips>::new();
        self.normalize_spread::<CONTEXT, m![Rows], _, _>(
            device,
            &weight_dm,
            &bias_dm,
            &eps_dm,
            input.view(),
            output.view_mut(),
        );
        output
    }
}

impl<
    'x,
    Width: AxisName,
    Rows: AxisName,
    Chips: M,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const EPSILON: usize,
> crate::Module<&'x Spread<Width, Rows, Chips>, PlainEnvArg, &mut ()>
    for LayerNorm<HbmTensor<bf16, Chips, m![Width]>, HbmTensor<f32, Chips, m![1]>, EPSILON>
{
    type Output = Spread<Width, Rows, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &'x Spread<Width, Rows, Chips>,
    ) -> Spread<Width, Rows, Chips> {
        crate::Module::forward(
            self,
            device,
            <Method<{ ExecContext::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<
    'x,
    Width: AxisName,
    Rows: AxisName,
    const EPSILON: usize,
    Chips: M,
    const CONTEXT: ExecContext,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&'x Live<Spread<Width, Rows, Chips>, Rows>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for LayerNorm<HbmTensor<bf16, Chips, m![Width]>, HbmTensor<f32, Chips, m![1]>, EPSILON>
{
    type Output = Live<Spread<Width, Rows, Chips>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        input: &'x Live<Spread<Width, Rows, Chips>, Rows>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, ExecContext::Main | ExecContext::Sub),
                "LayerNorm executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "LayerNorm on Live<Spread> requires Transfer::Noop or Transfer::Tdma"
            );
        }
        if const { Rows::SIZE > 64 && Rows::SIZE.is_multiple_of(64) } {
            let weight_dm: InDm<Width, Chips> = self.weight.to_dm(&mut device.tdma);
            let bias_dm: InDm<Width, Chips> = self.bias.to_dm(&mut device.tdma);
            let eps_dm: DmTensor<f32, Chips, Cluster, FeatureSlices<Width>, m![1 # 8]> = self
                .epsilon
                .view()
                .pad::<m![1 # 8]>()
                .to_dm(&mut device.tdma);
            let mut output = Spread::<Width, Rows, Chips>::new();
            let bands = input.count::<crate::ops::linear::kernel::Band<Rows>>();
            for band in 0..bands {
                let slice = input.value().view().tile::<
                    m![Rows / 64],
                    1,
                    m![Rows / 64 = 1 # (Rows / 64), Rows % 64, Width % ({ Symbol<Chunk<Width>> })],
                >(band);
                let dst = output.view_mut().tile::<
                    m![Rows / 64],
                    1,
                    m![Rows / 64 = 1 #{!} (Rows / 64), Rows % 64, Width % ({ Symbol<Chunk<Width>> })],
                >(band);
                self.normalize_spread::<CONTEXT, m![Rows % 64], _, _>(
                    device, &weight_dm, &bias_dm, &eps_dm, slice, dst,
                );
            }
            return input.with(output);
        }
        input.with(Module::forward(self, device, method, state, input.value()))
    }
}

impl<
    'x,
    Width: AxisName,
    Rows: AxisName,
    Chips: M,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const EPSILON: usize,
> crate::Module<&'x Live<Spread<Width, Rows, Chips>, Rows>, PlainEnvArg, &mut ()>
    for LayerNorm<HbmTensor<bf16, Chips, m![Width]>, HbmTensor<f32, Chips, m![1]>, EPSILON>
{
    type Output = Live<Spread<Width, Rows, Chips>, Rows>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &'x Live<Spread<Width, Rows, Chips>, Rows>,
    ) -> Live<Spread<Width, Rows, Chips>, Rows> {
        crate::Module::forward(
            self,
            device,
            <Method<{ ExecContext::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<
    Width: AxisName,
    Rows: AxisName,
    const EPSILON: usize,
    Chips: M,
    const CONTEXT: ExecContext,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<Live<Spread<Width, Rows, Chips>, Rows>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for LayerNorm<HbmTensor<bf16, Chips, m![Width]>, HbmTensor<f32, Chips, m![1]>, EPSILON>
{
    type Output = Live<Spread<Width, Rows, Chips>, Rows>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        input: Live<Spread<Width, Rows, Chips>, Rows>,
    ) -> Self::Output {
        Module::forward(self, device, method, state, &input)
    }
}

#[cfg(test)]
mod tests {
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    use super::{LayerNorm, Spread};
    use crate::Module;
    use crate::ops::normalization::tests::{random, residual};
    use crate::schedule::algebra::{Context as ExecContext, Method, Transfer};
    use crate::tensor::parallel::Chip;
    use crate::tests::DEVICE;

    axes![Width = 2048, Wide = 6912, Count = 2048, Rows = 256];

    type Standard<W> = LayerNorm<HbmTensor<bf16, Chip, m![W]>, HbmTensor<f32, Chip, m![1]>>;

    #[device(chip = 1)]
    fn standardized<D: MaterializableScalar + FetchCast<f32>, R: AxisName, W: AxisName>(
        device: &mut Device,
        norm: &Standard<W>,
        input: &HbmTensor<D, Chip, m![R, W]>,
    ) -> HbmTensor<bf16, Chip, m![R, W]> {
        Module::forward(norm, device, (), &mut (), input)
    }

    /// `LayerNorm` honors `Method<{ Context::Main | Sub }>` over arbitrary row-complete DM, `Spread`, and HBM.
    #[test]
    fn layer_norm_honors_method_main_and_sub() {
        axes![DmSlice = 16, DmRows = 2, DmWidth = 256];
        type RowDm = DmTensor<bf16, Chip, m![1 # 2], m![DmSlice # 256], m![DmRows, DmWidth]>;
        let _check: fn(
            &mut Device,
            &Standard<DmWidth>,
            &Standard<Width>,
            &RowDm,
            &Spread<Width, DmRows, Chip>,
            &HbmTensor<bf16, Chip, m![Rows, Width]>,
        ) -> (
            RowDm,
            Spread<Width, DmRows, Chip>,
            HbmTensor<bf16, Chip, m![Rows, Width]>,
        ) = |device, dm_norm, norm, row_dm, spread, hbm| {
            let dm_main = Module::forward(
                dm_norm,
                device,
                Method::<{ ExecContext::Main }>,
                &mut (),
                row_dm,
            );
            let dm_sub = Module::forward(
                dm_norm,
                device,
                Method::<{ ExecContext::Sub }>,
                &mut (),
                &dm_main,
            );
            let sp_sub = Module::forward(
                norm,
                device,
                Method::<{ ExecContext::Sub }>,
                &mut (),
                spread,
            );
            let hbm_sub = Module::forward(
                norm,
                device,
                Method::<{ ExecContext::Sub }, { Transfer::Tdma }>,
                &mut (),
                hbm,
            );
            (dm_sub, sp_sub, hbm_sub)
        };
    }

    /// Each row of `D`, its mean far from zero, is standardized, scaled and shifted, as the FP64
    /// definition rounded once to BF16.
    async fn standardizes<D: MaterializableScalar + FetchCast<f32>, R: AxisName, W: AxisName>(
        cast: fn(f32) -> D,
        round: fn(f32) -> f32,
    ) {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let values: Vec<f32> = residual(R::SIZE, W::SIZE)
            .iter()
            .enumerate()
            .map(|(index, v)| round(v + (index / W::SIZE % 13) as f32 - 6.0))
            .collect();
        let feature = |seed: u64, offset: f32| -> Vec<bf16> {
            random(W::SIZE, seed)
                .iter()
                .map(|v| bf16::from_f32(offset + v.to_f32() / 2.0))
                .collect()
        };
        let (weight, bias) = (
            feature(0x9e37_79b9_7f4a_7c15, 1.0),
            feature(0x1405_7b7e_f767_814f, 0.0),
        );
        let upload = async |device: &mut Device, values: &[bf16]| {
            HostTensor::<bf16, m![W]>::from_vec(values.to_vec())
                .to_hbm::<Chip, m![W]>(&mut device.pdma)
                .await
                .unwrap()
        };
        let norm = LayerNorm::new(
            upload(&mut device, &weight).await,
            upload(&mut device, &bias).await,
            HostTensor::<f32, m![1]>::from_vec(vec![1e-5])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        );
        let input = HostTensor::<D, m![R, W]>::from_vec(
            values.iter().map(|v| cast(*v)).collect::<Vec<_>>(),
        )
        .to_hbm::<Chip, m![R, W]>(&mut device.pdma)
        .await
        .unwrap();
        let output = launch(standardized, (&mut device, &norm, &input))
            .await
            .unwrap()
            .to_host::<m![R, W]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (row, values) in values.chunks_exact(W::SIZE).enumerate() {
            let values: Vec<f64> = values.iter().map(|v| f64::from(*v)).collect();
            let mean = values.iter().sum::<f64>() / W::SIZE as f64;
            let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / W::SIZE as f64;
            let inverse = 1.0 / (variance + 1e-5).sqrt();
            for (column, value) in values.iter().enumerate() {
                let expected = (value - mean) * inverse * f64::from(weight[column].to_f32())
                    + f64::from(bias[column].to_f32());
                let got = f64::from(output[row * W::SIZE + column].to_f32());
                assert!(
                    (got - expected).abs() <= expected.abs() / 256.0 + 1e-3,
                    "row {row} column {column}: {got} vs {expected}"
                );
            }
        }
    }

    /// FP32 rows, a quarter of a row a slice.
    #[tokio::test(flavor = "current_thread")]
    async fn standardizes_fp32_rows_into_bf16() {
        standardizes::<f32, Count, Width>(|v| v, |v| v).await;
    }

    /// BF16 rows too wide for a quarter of a row's weight and bias in the registers.
    #[tokio::test(flavor = "current_thread")]
    async fn standardizes_wide_bf16_rows() {
        standardizes::<bf16, Rows, Wide>(bf16::from_f32, |v| bf16::from_f32(v).to_f32()).await;
    }
}
