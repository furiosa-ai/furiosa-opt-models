//! Group-limited sigmoid mixture-of-experts router.
//!
//! - Computes FP32 `sigmoid(logits)` and adds a per-expert selection bias excluded from weights.
//! - When `TopGroups < Groups`, scores each group by the sum of its two largest biased scores and
//!   keeps only experts in the `TopGroups` highest-scoring groups.
//! - Selects the `TopK` experts with highest biased score (ties broken to the lower expert index)
//!   and outputs their unbiased sigmoid scores, optionally renormalized and scaled.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::BitReq::{Ignore, One};
use furiosa_opt_std::prelude::*;

use super::{DmRoutes, Routes};
use crate::load::Load;
use crate::ops::pointwise::Float;
use crate::schedule::algebra::{
    Context, Method, Quant, Transfer, is_legal_convert, is_legal_mapping,
};
use crate::tensor::mapping::BroadcastClusters as Cluster;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;
use crate::{Module, Op};

/// FP32 bit pattern of the default unity routing weight scale.
pub const UNIT_SCALE: u32 = 1.0_f32.to_bits();

/// FP32 bit pattern of the denominator floor preventing division by zero during renormalization.
pub const NORM_FLOOR: u32 = 1e-20_f32.to_bits();

axes![Lane = 2, DualRows = 512];

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const NEGATIVE: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const ZERO: TagGuard = TagGuard::matches([Ignore, One, Ignore, Ignore]);

/// Experts per routing group (`Experts / Groups`).
#[derive(Clone, Debug)]
struct GroupWidth<Experts, Groups>(PhantomData<(Experts, Groups)>);

impl<Experts: AxisName, Groups: AxisName> AxisName for GroupWidth<Experts, Groups> {
    const NAME: Ident = Ident::new("GroupWidth");
    const SIZE: usize = {
        assert!(Groups::SIZE > 0 && Experts::SIZE.is_multiple_of(Groups::SIZE));
        Experts::SIZE / Groups::SIZE
    };
}

type Gw<E, G> = Symbol<GroupWidth<E, G>>;
pub(super) type PerExpert<D, R, E, C> = DmTensor<D, C, Cluster, m![R # 256], m![E]>;
pub(super) type OpExpert<D, R, E, C> = VrfTensor<D, C, Cluster, m![R # 256], m![E]>;
pub(super) type PerRow<D, R, C> = DmTensor<D, C, Cluster, m![R # 256], m![1 # 8]>;
pub(super) type OpRow<D, R, C> = VrfTensor<D, C, Cluster, m![R # 256], m![1 # 8]>;
type PerSelection<D, R, K, C> = DmTensor<D, C, Cluster, m![R # 256], m![K, 1 # 2]>;
type Grouped<D, R, E, G, C> = DmTensor<D, C, Cluster, m![R # 256], m![G, { Gw<E, G> }]>;
type GroupedView<'a, D, R, E, G, C> =
    DmTensorView<'a, D, C, Cluster, m![R # 256], m![G, { Gw<E, G> }]>;
type OpGrouped<D, R, E, G, C> = VrfTensor<D, C, Cluster, m![R # 256], m![G, { Gw<E, G> }]>;
type PerGroup<D, R, G, C> = DmTensor<D, C, Cluster, m![R # 256], m![G, 1 # 8]>;
type OpGroup<D, R, G, C> = VrfTensor<D, C, Cluster, m![R # 256], m![G, 1 # 8]>;
type RouterShape<E, G, TG, K, C> = PhantomData<fn() -> (E, G, TG, K, C)>;

/// Sigmoid + additive-bias + group-limited top-K router leaf.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Bias, Ranks))]
pub struct GroupScoreRouter<
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    TopK: AxisName,
    const RENORMALIZE: bool = true,
    const SCALE: u32 = UNIT_SCALE,
    Chips: M = Chip,
    Bias = HbmTensor<f32, Chips, m![Experts]>,
    Ranks = HbmTensor<i32, Chips, m![Experts]>,
> {
    /// Additive selection bias per expert; excluded from output combine weights.
    pub bias: Bias,
    /// Reversed expert indices `Experts::SIZE - 1 - e` for deterministic lowest-index tie-breaks.
    pub ranks: Ranks,
    shape: RouterShape<Experts, Groups, TopGroups, TopK, Chips>,
}

impl<
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    TopK: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
    Bias,
    Ranks,
> GroupScoreRouter<Experts, Groups, TopGroups, TopK, RENORMALIZE, SCALE, Chips, Bias, Ranks>
{
    /// Constructs a group-score router over retained per-expert `bias` and reversed `ranks`.
    pub const fn new(bias: Bias, ranks: Ranks) -> Self {
        Self {
            bias,
            ranks,
            shape: PhantomData,
        }
    }

    /// Output weight multiplier decoded from `SCALE`.
    pub const fn scale() -> f32 {
        f32::from_bits(SCALE)
    }

    fn route_dm_on<const CONTEXT: Context, D: Float, Rows: AxisName>(
        &self,
        device: &mut Device,
        logits: DmTensorView<'_, D, Chips, Cluster, m![Rows # 256], m![Experts]>,
    ) -> DmRoutes<Rows, TopK, Chips>
    where
        Bias: Borrow<HbmTensor<f32, Chips, m![Experts]>>,
        Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
    {
        const {
            assert!(Rows::SIZE > 0 && Rows::SIZE <= 256);
            assert!(Experts::SIZE > 0 && Experts::SIZE <= 512 && Experts::SIZE.is_multiple_of(8));
            assert!(Groups::SIZE > 0 && Experts::SIZE.is_multiple_of(Groups::SIZE));
            assert!(TopGroups::SIZE > 0 && TopGroups::SIZE <= Groups::SIZE);
            assert!(TopK::SIZE > 0 && TopK::SIZE <= Experts::SIZE);
            assert!(
                TopGroups::SIZE == Groups::SIZE
                    || (Experts::SIZE / Groups::SIZE >= 8
                        && (Experts::SIZE / Groups::SIZE).is_multiple_of(8))
            );
        }

        let bias: PerExpert<f32, Rows, Experts, Chips> = self.bias.borrow().to_dm(&mut device.tdma);
        let bias: OpExpert<f32, Rows, Experts, Chips> = device
            .sub
            .begin(bias.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .to_vrf();

        let ranks_dm: PerExpert<i32, Rows, Experts, Chips> =
            self.ranks.borrow().to_dm(&mut device.tdma);
        let ranks_vrf: OpExpert<i32, Rows, Experts, Chips> = device
            .sub
            .begin(ranks_dm.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .to_vrf();

        let (scores, biased) = if const { matches!(CONTEXT, Context::Sub) } {
            scores_and_bias_on::<{ Tu::Sub }, D, Rows, Experts, Chips>(
                &mut device.sub,
                logits,
                &bias,
            )
        } else {
            scores_and_bias_on::<{ Tu::Main }, D, Rows, Experts, Chips>(
                &mut device.main,
                logits,
                &bias,
            )
        };

        let mut eligible = ordered_keys::<Rows, Experts, Chips>(device, &biased);
        if const { TopGroups::SIZE < Groups::SIZE } {
            eligible = filter_groups::<Rows, Experts, Groups, TopGroups, Chips>(
                device, eligible, &biased, &ranks_dm,
            );
        }

        select_topk_dm::<Rows, Experts, TopK, RENORMALIZE, SCALE, Chips>(
            device, &scores, eligible, &ranks_dm, &ranks_vrf,
        )
    }

    fn route_dm<D: Float, Rows: AxisName>(
        &self,
        device: &mut Device,
        logits: &PerExpert<D, Rows, Experts, Chips>,
    ) -> DmRoutes<Rows, TopK, Chips>
    where
        Bias: Borrow<HbmTensor<f32, Chips, m![Experts]>>,
        Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
    {
        self.route_dm_on::<{ Context::Main }, D, Rows>(device, logits.view())
    }
}

fn scores_and_bias_on<const U: Tu, D: Float, Rows: AxisName, Experts: AxisName, Chips: M>(
    tu: &mut TuContext<U>,
    logits: DmTensorView<'_, D, Chips, Cluster, m![Rows # 256], m![Experts]>,
    bias: &OpExpert<f32, Rows, Experts, Chips>,
) -> (
    PerExpert<f32, Rows, Experts, Chips>,
    PerExpert<f32, Rows, Experts, Chips>,
) {
    let scores: PerExpert<f32, Rows, Experts, Chips> = tu
        .begin(logits)
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();

    let biased: PerExpert<f32, Rows, Experts, Chips> = tu
        .begin(scores.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, bias)
        .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();

    (scores, biased)
}

impl<
    D: Float,
    Rows: AxisName,
    Cl: M,
    E: M,
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    TopK: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
    Bias,
    Ranks,
> !Op<&DmTensor<D, Chips, Cl, m![Rows # 256], E>>
    for GroupScoreRouter<Experts, Groups, TopGroups, TopK, RENORMALIZE, SCALE, Chips, Bias, Ranks>
{
}

impl<
    D: Float,
    Rows: AxisName,
    Cl: M,
    E: M,
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    TopK: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
    Bias,
    Ranks,
> !Op<DmTensor<D, Chips, Cl, m![Rows # 256], E>>
    for GroupScoreRouter<Experts, Groups, TopGroups, TopK, RENORMALIZE, SCALE, Chips, Bias, Ranks>
{
}

impl<
    D: Float,
    Rows: AxisName,
    Cl: M,
    E: M,
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    TopK: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
    Bias,
    Ranks,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&DmTensor<D, Chips, Cl, m![Rows # 256], E>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for GroupScoreRouter<Experts, Groups, TopGroups, TopK, RENORMALIZE, SCALE, Chips, Bias, Ranks>
where
    Bias: Borrow<HbmTensor<f32, Chips, m![Experts]>>,
    Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
{
    type Output = DmRoutes<Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        logits: &DmTensor<D, Chips, Cl, m![Rows # 256], E>,
    ) -> Self::Output {
        type InDm<D, C, Cl, R, E> = DmTensor<D, C, Cl, m![R # 256], E>;
        const {
            assert!(
                is_legal_mapping::<InDm<D, Chips, Cl, Rows, E>>(),
                "GroupScoreRouter DM input must satisfy five-level Mapping bounds"
            );
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "GroupScoreRouter executes on Main or Sub"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "GroupScoreRouter requires Quant::Inherit or Quant::Bf16"
            );
            assert!(
                is_legal_convert::<InDm<D, Chips, Cl, Rows, E>, PerExpert<D, Rows, Experts, Chips>>(
                    TRANSFER
                ),
                "GroupScoreRouter DM input requires matching mapping for Transfer::Noop or an explicit Transfer"
            );
        }
        if const { matches!(TRANSFER, Transfer::Noop) } {
            // SAFETY: `is_legal_convert(..., Transfer::Noop)` enforces identical per-level sizes.
            let view = unsafe {
                logits
                    .view()
                    .reshape::<Chips, Cluster, m![Rows # 256], m![Experts]>()
            };
            self.route_dm_on::<CONTEXT, D, Rows>(device, view)
        } else {
            let staged: PerExpert<D, Rows, Experts, Chips> =
                logits.to_dm::<Chips, Cluster, m![Rows # 256], m![Experts]>(&mut device.tdma);
            self.route_dm_on::<CONTEXT, D, Rows>(device, staged.view())
        }
    }
}

impl<
    D: Float,
    Rows: AxisName,
    Cl: M,
    E: M,
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    TopK: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
    Bias,
    Ranks,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<DmTensor<D, Chips, Cl, m![Rows # 256], E>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for GroupScoreRouter<Experts, Groups, TopGroups, TopK, RENORMALIZE, SCALE, Chips, Bias, Ranks>
where
    Bias: Borrow<HbmTensor<f32, Chips, m![Experts]>>,
    Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
{
    type Output = DmRoutes<Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        logits: DmTensor<D, Chips, Cl, m![Rows # 256], E>,
    ) -> Self::Output {
        Module::forward(self, device, method, state, &logits)
    }
}

impl<
    D: Float,
    Rows: AxisName,
    Cl: M,
    E: M,
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    TopK: AxisName,
    Chips: M,
    Bias,
    Ranks,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const RENORMALIZE: bool,
    const SCALE: u32,
> crate::Module<&DmTensor<D, Chips, Cl, m![Rows # 256], E>, PlainEnvArg, &mut ()>
    for GroupScoreRouter<Experts, Groups, TopGroups, TopK, RENORMALIZE, SCALE, Chips, Bias, Ranks>
where
    Bias: Borrow<HbmTensor<f32, Chips, m![Experts]>>,
    Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
{
    type Output = DmRoutes<Rows, TopK, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &DmTensor<D, Chips, Cl, m![Rows # 256], E>,
    ) -> DmRoutes<Rows, TopK, Chips> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Inherit }>>::default(),
            state,
            input,
        )
    }
}

impl<
    D: Float,
    Rows: AxisName,
    Cl: M,
    E: M,
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    TopK: AxisName,
    Chips: M,
    Bias,
    Ranks,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const RENORMALIZE: bool,
    const SCALE: u32,
> crate::Module<DmTensor<D, Chips, Cl, m![Rows # 256], E>, PlainEnvArg, &mut ()>
    for GroupScoreRouter<Experts, Groups, TopGroups, TopK, RENORMALIZE, SCALE, Chips, Bias, Ranks>
where
    Bias: Borrow<HbmTensor<f32, Chips, m![Experts]>>,
    Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
{
    type Output = DmRoutes<Rows, TopK, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: DmTensor<D, Chips, Cl, m![Rows # 256], E>,
    ) -> DmRoutes<Rows, TopK, Chips> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Inherit }>>::default(),
            state,
            input,
        )
    }
}

/// Single-wave tile height (`Rows` when `<= 256`, else `256`) so `Rows / RouterTile` always divides cleanly.
#[derive(Clone, Debug)]
struct RouterTile<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for RouterTile<Rows> {
    const NAME: Ident = Ident::new("RouterTile");
    const SIZE: usize = if Rows::SIZE <= 256 {
        Rows::SIZE
    } else {
        assert!(Rows::SIZE.is_multiple_of(256));
        256
    };
}

impl<
    D: Float,
    Rows: AxisName,
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    TopK: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
    Bias,
    Ranks,
> Op<&HbmTensor<D, Chips, m![Rows, Experts]>>
    for GroupScoreRouter<Experts, Groups, TopGroups, TopK, RENORMALIZE, SCALE, Chips, Bias, Ranks>
where
    Bias: Borrow<HbmTensor<f32, Chips, m![Experts]>>,
    Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
{
    type Output = Routes<Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        logits: &HbmTensor<D, Chips, m![Rows, Experts]>,
    ) -> Self::Output {
        type Tile<R> = RouterTile<R>;
        type Ts<R> = Symbol<Tile<R>>;
        if const { Rows::SIZE <= 256 } {
            let tiled = unsafe {
                logits
                    .view()
                    .reshape::<Chips, m![Rows / ({ Ts<Rows> }), { Ts<Rows> }, Experts]>()
            };
            let tile_dm: PerExpert<D, Tile<Rows>, Experts, Chips> = tiled
                .tile::<
                    m![Rows / ({ Ts<Rows> })],
                    1,
                    m![Rows / ({ Ts<Rows> }) = 1 # (Rows / ({ Ts<Rows> })), { Ts<Rows> }, Experts],
                >(0)
                .to_dm(&mut device.tdma);
            let dm = self.route_dm(device, &tile_dm);
            let mut indices: HbmTensor<
                i32,
                Chips,
                m![Rows / ({ Ts<Rows> }), { Ts<Rows> }, TopK, Lane],
            > = HbmTensor::new();
            let mut weights: HbmTensor<
                f32,
                Chips,
                m![Rows / ({ Ts<Rows> }), { Ts<Rows> }, TopK, Lane],
            > = HbmTensor::new();
            unsafe {
                dm.indices
                    .view()
                    .reshape::<Chips, Cluster, m![{ Ts<Rows> } # 256], m![TopK, Lane]>()
                    .to_hbm_view(
                        &mut device.tdma,
                        indices.view_mut().tile::<
                            m![Rows / ({ Ts<Rows> })],
                            1,
                            m![Rows / ({ Ts<Rows> }) = 1 #{!} (Rows / ({ Ts<Rows> })), { Ts<Rows> }, TopK, Lane],
                        >(0),
                    );
                dm.weights
                    .view()
                    .reshape::<Chips, Cluster, m![{ Ts<Rows> } # 256], m![TopK, Lane]>()
                    .to_hbm_view(
                        &mut device.tdma,
                        weights.view_mut().tile::<
                            m![Rows / ({ Ts<Rows> })],
                            1,
                            m![Rows / ({ Ts<Rows> }) = 1 #{!} (Rows / ({ Ts<Rows> })), { Ts<Rows> }, TopK, Lane],
                        >(0),
                    );
                return Routes {
                    indices: indices.reshape(),
                    weights: weights.reshape(),
                };
            }
        }
        let tiles = Rows::SIZE / Tile::<Rows>::SIZE;
        let mut indices: HbmTensor<
            i32,
            Chips,
            m![Rows / ({ Ts<Rows> }), { Ts<Rows> }, TopK, Lane],
        > = HbmTensor::new();
        let mut weights: HbmTensor<
            f32,
            Chips,
            m![Rows / ({ Ts<Rows> }), { Ts<Rows> }, TopK, Lane],
        > = HbmTensor::new();
        // SAFETY: `Rows == (Rows / Tile) * Tile` splits outer rows into contiguous <=256-row waves.
        let tiled_logits = unsafe {
            logits
                .view()
                .reshape::<Chips, m![Rows / ({ Ts<Rows> }), { Ts<Rows> }, Experts]>()
        };
        for t in 0..tiles {
            let tile_dm: PerExpert<D, Tile<Rows>, Experts, Chips> = tiled_logits
                .tile::<
                    m![Rows / ({ Ts<Rows> })],
                    1,
                    m![Rows / ({ Ts<Rows> }) = 1 # (Rows / ({ Ts<Rows> })), { Ts<Rows> }, Experts],
                >(t)
                .to_dm(&mut device.tdma);
            let dm = self.route_dm(device, &tile_dm);
            unsafe {
                dm.indices
                    .view()
                    .reshape::<Chips, Cluster, m![{ Ts<Rows> } # 256], m![TopK, Lane]>()
                    .to_hbm_view(
                        &mut device.tdma,
                        indices.view_mut().tile::<
                            m![Rows / ({ Ts<Rows> })],
                            1,
                            m![Rows / ({ Ts<Rows> }) = 1 #{!} (Rows / ({ Ts<Rows> })), { Ts<Rows> }, TopK, Lane],
                        >(t),
                    );
                dm.weights
                    .view()
                    .reshape::<Chips, Cluster, m![{ Ts<Rows> } # 256], m![TopK, Lane]>()
                    .to_hbm_view(
                        &mut device.tdma,
                        weights.view_mut().tile::<
                            m![Rows / ({ Ts<Rows> })],
                            1,
                            m![Rows / ({ Ts<Rows> }) = 1 #{!} (Rows / ({ Ts<Rows> })), { Ts<Rows> }, TopK, Lane],
                        >(t),
                    );
            }
        }
        // SAFETY: inverse of the contiguous wave reshaping above.
        unsafe { Routes::new(indices.reshape(), weights.reshape()) }
    }
}

#[derive(Clone, Debug)]
struct PrefixRows<const P: usize>;

impl<const P: usize> AxisName for PrefixRows<P> {
    const NAME: Ident = Ident::new("RouterPrefixRows");
    const SIZE: usize = P;
}

impl<
    D: Float,
    Rows: AxisName,
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    TopK: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
    Bias,
    Ranks,
> Op<(&HbmTensor<D, Chips, m![Rows, Experts]>, &Value<Chips>)>
    for GroupScoreRouter<Experts, Groups, TopGroups, TopK, RENORMALIZE, SCALE, Chips, Bias, Ranks>
where
    Bias: Borrow<HbmTensor<f32, Chips, m![Experts]>>,
    Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
{
    type Output = Routes<Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (logits, count): (&HbmTensor<D, Chips, m![Rows, Experts]>, &Value<Chips>),
    ) -> Self::Output {
        let live = count.extent::<m![Rows]>();
        if const { Rows::SIZE > 1 } && live <= 1 {
            self.forward_prefix::<D, Rows, 1>(device, logits)
        } else if const { Rows::SIZE > 8 && Rows::SIZE.is_multiple_of(8) } && live <= 8 {
            self.forward_prefix::<D, Rows, 8>(device, logits)
        } else if const { Rows::SIZE > 16 && Rows::SIZE.is_multiple_of(16) } && live <= 16 {
            self.forward_prefix::<D, Rows, 16>(device, logits)
        } else if const { Rows::SIZE > 64 && Rows::SIZE.is_multiple_of(64) } && live <= 64 {
            self.forward_prefix::<D, Rows, 64>(device, logits)
        } else {
            type Tile<R> = RouterTile<R>;
            type Ts<R> = Symbol<Tile<R>>;
            let tiles = (live + Tile::<Rows>::SIZE - 1) / Tile::<Rows>::SIZE;
            let mut indices: HbmTensor<
                i32,
                Chips,
                m![Rows / ({ Ts<Rows> }), { Ts<Rows> }, TopK, Lane],
            > = HbmTensor::new();
            let mut weights: HbmTensor<
                f32,
                Chips,
                m![Rows / ({ Ts<Rows> }), { Ts<Rows> }, TopK, Lane],
            > = HbmTensor::new();
            let tiled_logits = unsafe {
                logits
                    .view()
                    .reshape::<Chips, m![Rows / ({ Ts<Rows> }), { Ts<Rows> }, Experts]>()
            };
            for t in 0..tiles {
                let tile_dm: PerExpert<D, Tile<Rows>, Experts, Chips> = tiled_logits
                    .tile::<
                        m![Rows / ({ Ts<Rows> })],
                        1,
                        m![Rows / ({ Ts<Rows> }) = 1 # (Rows / ({ Ts<Rows> })), { Ts<Rows> }, Experts],
                    >(t)
                    .to_dm(&mut device.tdma);
                let dm = self.route_dm(device, &tile_dm);
                unsafe {
                    dm.indices
                        .view()
                        .reshape::<Chips, Cluster, m![{ Ts<Rows> } # 256], m![TopK, Lane]>()
                        .to_hbm_view(
                            &mut device.tdma,
                            indices.view_mut().tile::<
                                m![Rows / ({ Ts<Rows> })],
                                1,
                                m![Rows / ({ Ts<Rows> }) = 1 #{!} (Rows / ({ Ts<Rows> })), { Ts<Rows> }, TopK, Lane],
                            >(t),
                        );
                    dm.weights
                        .view()
                        .reshape::<Chips, Cluster, m![{ Ts<Rows> } # 256], m![TopK, Lane]>()
                        .to_hbm_view(
                            &mut device.tdma,
                            weights.view_mut().tile::<
                                m![Rows / ({ Ts<Rows> })],
                                1,
                                m![Rows / ({ Ts<Rows> }) = 1 #{!} (Rows / ({ Ts<Rows> })), { Ts<Rows> }, TopK, Lane],
                            >(t),
                        );
                }
            }
            unsafe { Routes::new(indices.reshape(), weights.reshape()) }
        }
    }
}

impl<
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    TopK: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
    Bias,
    Ranks,
> GroupScoreRouter<Experts, Groups, TopGroups, TopK, RENORMALIZE, SCALE, Chips, Bias, Ranks>
where
    Bias: Borrow<HbmTensor<f32, Chips, m![Experts]>>,
    Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
{
    fn forward_prefix<D: Float, Rows: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        logits: &HbmTensor<D, Chips, m![Rows, Experts]>,
    ) -> Routes<Rows, TopK, Chips> {
        type Pr<const P: usize> = Symbol<PrefixRows<P>>;
        // SAFETY: aliasing outer `Rows` as `P # Rows` then compact `P` views the first `P` rows without copying.
        let small_logits: HbmTensor<D, Chips, m![{ Pr<P> }, Experts]> = unsafe {
            let pad: HbmTensor<D, Chips, m![{ Pr<P> } # Rows, Experts]> = logits.view().alias();
            pad.view().alias()
        };
        let small_dm: PerExpert<D, PrefixRows<P>, Experts, Chips> =
            small_logits.to_dm(&mut device.tdma);
        let dm = self.route_dm(device, &small_dm);
        let mut indices: HbmTensor<i32, Chips, m![Rows, TopK, Lane]> = HbmTensor::new();
        let mut weights: HbmTensor<f32, Chips, m![Rows, TopK, Lane]> = HbmTensor::new();
        // SAFETY: `1 # 2` and `Lane` (= 2) share identical 8-byte slots in DM and HBM.
        unsafe {
            dm.indices
                .view()
                .reshape::<Chips, Cluster, m![{ Pr<P> } # 256], m![TopK, Lane]>()
                .to_hbm_view(
                    &mut device.tdma,
                    indices
                        .view_mut()
                        .reshape::<Chips, m![{ Pr<P> } # Rows, TopK, Lane]>(),
                );
            dm.weights
                .view()
                .reshape::<Chips, Cluster, m![{ Pr<P> } # 256], m![TopK, Lane]>()
                .to_hbm_view(
                    &mut device.tdma,
                    weights
                        .view_mut()
                        .reshape::<Chips, m![{ Pr<P> } # Rows, TopK, Lane]>(),
                );
            Routes::new(indices.reshape(), weights.reshape())
        }
    }

    pub fn forward_dual_into<D: Float, Rows: AxisName>(
        &self,
        device: &mut Device,
        logits: &HbmTensor<D, Chips, m![Rows, Experts]>,
        count: &Value<Chips>,
        out_indices: &mut super::RouteSlots<i32, Rows, TopK, Chips>,
        out_weights: &mut super::RouteSlots<f32, Rows, TopK, Chips>,
    ) {
        const {
            assert!(Rows::SIZE >= DualRows::SIZE && Rows::SIZE.is_multiple_of(DualRows::SIZE));
            assert!(Experts::SIZE > 0 && Experts::SIZE <= 512 && Experts::SIZE.is_multiple_of(8));
            assert!(Groups::SIZE > 0 && Experts::SIZE.is_multiple_of(Groups::SIZE));
            assert!(TopGroups::SIZE > 0 && TopGroups::SIZE <= Groups::SIZE);
            assert!(TopK::SIZE > 0 && TopK::SIZE <= Experts::SIZE);
            assert!(
                TopGroups::SIZE == Groups::SIZE
                    || (Experts::SIZE / Groups::SIZE >= 8
                        && (Experts::SIZE / Groups::SIZE).is_multiple_of(8))
            );
        }
        let live = count.extent::<m![Rows]>();
        if live == 0 {
            return;
        }
        if live <= 16 {
            let routes = self.forward_prefix::<D, Rows, 16>(device, logits);
            unsafe {
                routes
                    .indices
                    .view()
                    .reshape::<Chips, m![Rows / 16, 16, TopK, Lane]>()
                    .tile::<m![Rows / 16], 1, m![Rows / 16 = 1 # (Rows / 16), 16, TopK, Lane]>(0)
                    .to_hbm_view(
                        &mut device.tdma,
                        out_indices
                            .view_mut()
                            .reshape::<Chips, m![Rows / 16, 16, TopK, Lane]>()
                            .tile::<m![Rows / 16], 1, m![Rows / 16 = 1 #{!} (Rows / 16), 16, TopK, Lane]>(0),
                    );
                routes
                    .weights
                    .view()
                    .reshape::<Chips, m![Rows / 16, 16, TopK, Lane]>()
                    .tile::<m![Rows / 16], 1, m![Rows / 16 = 1 # (Rows / 16), 16, TopK, Lane]>(0)
                    .to_hbm_view(
                        &mut device.tdma,
                        out_weights
                            .view_mut()
                            .reshape::<Chips, m![Rows / 16, 16, TopK, Lane]>()
                            .tile::<m![Rows / 16], 1, m![Rows / 16 = 1 #{!} (Rows / 16), 16, TopK, Lane]>(0),
                    );
            }
            return;
        }

        type DCl = m![DualRows / 256];
        type DSl = m![DualRows % 256];
        let not_matched = TagGuard::matches([BitReq::Zero, Ignore, Ignore, Ignore]);
        let tiles = (live + DualRows::SIZE - 1) / DualRows::SIZE;

        let bias_dm: DmTensor<f32, Chips, DCl, DSl, m![Experts]> =
            self.bias.borrow().to_dm(&mut device.tdma);
        let bias_vrf: VrfTensor<f32, Chips, DCl, DSl, m![Experts]> = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .to_vrf();
        drop(bias_dm);

        let ranks_dm: DmTensor<i32, Chips, DCl, DSl, m![Experts]> =
            self.ranks.borrow().to_dm(&mut device.tdma);
        let ranks_vrf: VrfTensor<i32, Chips, DCl, DSl, m![Experts]> = device
            .sub
            .begin(ranks_dm.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .to_vrf();

        let tiled_logits = unsafe {
            logits
                .view()
                .reshape::<Chips, m![Rows / 512, DualRows, Experts]>()
        };

        for t in 0..tiles {
            let log_dm: DmTensor<D, Chips, DCl, DSl, m![Experts]> = tiled_logits
                .clone()
                .tile::<m![Rows / 512], 1, m![Rows / 512 = 1 # (Rows / 512), DualRows, Experts]>(t)
                .to_dm(&mut device.tdma);

            let scores: DmTensor<f32, Chips, DCl, DSl, m![Experts]> = device
                .main
                .begin(log_dm.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                .vector_fp_unary(FpUnaryOp::Sigmoid)
                .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();
            drop(log_dm);

            let biased: DmTensor<f32, Chips, DCl, DSl, m![Experts]> = device
                .main
                .begin(scores.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &bias_vrf)
                .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();

            let mut eligible: DmTensor<i32, Chips, DCl, DSl, m![Experts]> = device
                .main
                .begin(biased.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(0.0),
                    Cmp::Equal(0.0),
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_reinterpret::<i32>()
                .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(NEGATIVE, i32::MAX))
                .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(ZERO, 0))
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();

            if const { TopGroups::SIZE < Groups::SIZE } {
                let g_keys: DmTensor<i32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> =
                    unsafe { eligible.reshape() };
                let g_ranks_dm: DmTensorView<
                    '_,
                    i32,
                    Chips,
                    DCl,
                    DSl,
                    m![Groups, { Gw<Experts, Groups> }],
                > = unsafe { ranks_dm.view().reshape() };
                let g_ranks_vrf: VrfTensor<
                    i32,
                    Chips,
                    DCl,
                    DSl,
                    m![Groups, { Gw<Experts, Groups> }],
                > = device
                    .sub
                    .begin(g_ranks_dm.clone())
                    .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                    .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                    .to_vrf();
                let g_biased_vrf: VrfTensor<
                    f32,
                    Chips,
                    DCl,
                    DSl,
                    m![Groups, { Gw<Experts, Groups> }],
                > = device
                    .sub
                    .begin(unsafe {
                        biased
                            .view()
                            .reshape::<Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]>()
                    })
                    .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                    .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                    .to_vrf();

                let mut g_elig = g_keys;
                let mut g_sum: DmTensor<f32, Chips, DCl, DSl, m![Groups, 1 # 8]> = DmTensor::new();
                for top2 in 0..2usize {
                    let bk: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
                        .main
                        .begin(g_elig.view())
                        .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                        .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![Groups, { Gw<Experts, Groups> } / 4], m![{ Gw<Experts, Groups> } % 4]>()
                        .vector_intra_slice_reduce::<GroupWidth<Experts, Groups>, m![Groups], m![1 # 4]>(
                            IntraSliceReduceOpI32::Max,
                        )
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    let bk_vrf: VrfTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
                        .sub
                        .begin(bk.view())
                        .fetch::<m![Groups], m![1 # 8]>()
                        .collect::<m![Groups], m![1 # 8]>()
                        .to_vrf();
                    drop(bk);
                    let kd: DmTensor<i32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> =
                        device
                            .main
                            .begin(g_elig.view())
                            .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                            .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_fxp(FxpBinaryOp::SubFxpSat, &bk_vrf)
                            .vector_final()
                            .commit_trim::<m![{ Gw<Experts, Groups> } % 8]>()
                            .commit();
                    drop(bk_vrf);
                    let br: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
                        .main
                        .begin(kd.view())
                        .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                        .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Comparison([
                            Cmp::Equal(0),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ]))
                        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                        .vector_logic(
                            LogicBinaryOpI32::BitOr,
                            Branched::imm(not_matched, i32::MIN).rf(MATCHED, &g_ranks_vrf),
                        )
                        .vector_narrow_split::<m![Groups, { Gw<Experts, Groups> } / 4], m![{ Gw<Experts, Groups> } % 4]>()
                        .vector_intra_slice_reduce::<GroupWidth<Experts, Groups>, m![Groups], m![1 # 4]>(
                            IntraSliceReduceOpI32::Max,
                        )
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    drop(kd);
                    let br_vrf: VrfTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
                        .sub
                        .begin(br.view())
                        .fetch::<m![Groups], m![1 # 8]>()
                        .collect::<m![Groups], m![1 # 8]>()
                        .to_vrf();
                    drop(br);
                    let rd: DmTensor<i32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> =
                        device
                            .main
                            .begin(g_ranks_dm.clone())
                            .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                            .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_fxp(FxpBinaryOp::SubFxpSat, &br_vrf)
                            .vector_final()
                            .commit_trim::<m![{ Gw<Experts, Groups> } % 8]>()
                            .commit();
                    drop(br_vrf);
                    let val: DmTensor<f32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
                        .main
                        .begin(rd.view())
                        .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                        .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Comparison([
                            Cmp::Equal(0),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ]))
                        .vector_reinterpret::<f32>()
                        .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
                        .vector_logic(LogicBinaryOpF32::BitOr, Branched::rf(MATCHED, &g_biased_vrf))
                        .vector_narrow_split::<m![Groups, { Gw<Experts, Groups> } / 4], m![{ Gw<Experts, Groups> } % 4]>()
                        .vector_intra_slice_reduce::<GroupWidth<Experts, Groups>, m![Groups], m![1 # 4]>(
                            IntraSliceReduceOpF32::Add,
                        )
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    if top2 == 0 {
                        g_sum = val;
                        let prev_vrf: VrfTensor<
                            i32,
                            Chips,
                            DCl,
                            DSl,
                            m![Groups, { Gw<Experts, Groups> }],
                        > = device
                            .sub
                            .begin(g_elig.view())
                            .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                            .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                            .to_vrf();
                        g_elig = device
                            .main
                            .begin(rd.view())
                            .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                            .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Comparison([
                                Cmp::Equal(0),
                                Cmp::False,
                                Cmp::False,
                                Cmp::False,
                            ]))
                            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                            .vector_logic(
                                LogicBinaryOpI32::BitOr,
                                Branched::imm(MATCHED, i32::MIN).rf(not_matched, &prev_vrf),
                            )
                            .vector_final()
                            .commit_trim::<m![{ Gw<Experts, Groups> } % 8]>()
                            .commit();
                        drop(prev_vrf);
                    } else {
                        let v2: VrfTensor<f32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
                            .sub
                            .begin(val.view())
                            .fetch::<m![Groups], m![1 # 8]>()
                            .collect::<m![Groups], m![1 # 8]>()
                            .to_vrf();
                        g_sum = device
                            .main
                            .begin(g_sum.view())
                            .fetch::<m![Groups], m![1 # 8]>()
                            .collect::<m![Groups], m![1 # 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_narrow_trim::<m![1 # 4]>()
                            .vector_fp_binary(FpBinaryOp::AddF, &v2)
                            .vector_widen_pad::<m![1 # 8]>()
                            .vector_final()
                            .commit_trim::<m![1 # 8]>()
                            .commit();
                        drop(v2);
                    }
                    drop(rd);
                }
                drop(g_ranks_vrf);
                drop(g_biased_vrf);
                drop(g_elig);

                let mut gs_keys: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
                    .main
                    .begin(g_sum.view())
                    .fetch::<m![Groups], m![1 # 8]>()
                    .collect::<m![Groups], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Less(0.0),
                        Cmp::Equal(0.0),
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_reinterpret::<i32>()
                    .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(NEGATIVE, i32::MAX))
                    .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(ZERO, 0))
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                drop(g_sum);

                let g_id_dm: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
                    .main
                    .begin(g_ranks_dm.clone())
                    .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                    .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Groups, { Gw<Experts, Groups> } / 4], m![{ Gw<Experts, Groups> } % 4]>()
                    .vector_intra_slice_reduce::<GroupWidth<Experts, Groups>, m![Groups], m![1 # 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let g_id_vrf: VrfTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
                    .sub
                    .begin(g_id_dm.view())
                    .fetch::<m![Groups], m![1 # 8]>()
                    .collect::<m![Groups], m![1 # 8]>()
                    .to_vrf();

                for _ in 0..TopGroups::SIZE {
                    let best_g: DmTensor<i32, Chips, DCl, DSl, m![1 # 8]> = device
                        .main
                        .begin(gs_keys.view())
                        .fetch::<m![Groups], m![1 # 8]>()
                        .collect::<m![Groups], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_trim::<m![1 # 4]>()
                        .vector_intra_slice_reduce::<Groups, m![1], m![1 # 4]>(
                            IntraSliceReduceOpI32::Max,
                        )
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    let best_g_vrf: VrfTensor<i32, Chips, DCl, DSl, m![1 # 8]> = device
                        .sub
                        .begin(best_g.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();
                    drop(best_g);
                    let gd: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
                        .main
                        .begin(gs_keys.view())
                        .fetch::<m![Groups], m![1 # 8]>()
                        .collect::<m![Groups], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::SubFxpSat, &best_g_vrf)
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    drop(best_g_vrf);
                    let win_gid: DmTensor<i32, Chips, DCl, DSl, m![1 # 8]> = device
                        .main
                        .begin(gd.view())
                        .fetch::<m![Groups], m![1 # 8]>()
                        .collect::<m![Groups], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Comparison([
                            Cmp::Equal(0),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ]))
                        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                        .vector_logic(
                            LogicBinaryOpI32::BitOr,
                            Branched::imm(not_matched, i32::MIN).rf(MATCHED, &g_id_vrf),
                        )
                        .vector_narrow_trim::<m![1 # 4]>()
                        .vector_intra_slice_reduce::<Groups, m![1], m![1 # 4]>(
                            IntraSliceReduceOpI32::Max,
                        )
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    drop(gd);
                    let win_gid_vrf: VrfTensor<i32, Chips, DCl, DSl, m![1 # 8]> = device
                        .sub
                        .begin(win_gid.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();
                    drop(win_gid);
                    let gid_diff: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
                        .main
                        .begin(g_id_dm.view())
                        .fetch::<m![Groups], m![1 # 8]>()
                        .collect::<m![Groups], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::SubFxpSat, &win_gid_vrf)
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    drop(win_gid_vrf);
                    let prev_gs: VrfTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
                        .sub
                        .begin(gs_keys.view())
                        .fetch::<m![Groups], m![1 # 8]>()
                        .collect::<m![Groups], m![1 # 8]>()
                        .to_vrf();
                    gs_keys = device
                        .main
                        .begin(gid_diff.view())
                        .fetch::<m![Groups], m![1 # 8]>()
                        .collect::<m![Groups], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Comparison([
                            Cmp::Equal(0),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ]))
                        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                        .vector_logic(
                            LogicBinaryOpI32::BitOr,
                            Branched::imm(MATCHED, i32::MIN).rf(not_matched, &prev_gs),
                        )
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    drop(gid_diff);
                    drop(prev_gs);
                }
                drop(g_id_vrf);
                drop(g_id_dm);

                let g_mask: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
                    .main
                    .begin(gs_keys.view())
                    .fetch::<m![Groups], m![1 # 8]>()
                    .collect::<m![Groups], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxpSat, i32::MIN)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                drop(gs_keys);

                let raw_keys: DmTensor<i32, Chips, DCl, DSl, m![Experts]> = device
                    .main
                    .begin(biased.view())
                    .fetch::<m![Experts / 8], m![Experts % 8]>()
                    .collect::<m![Experts / 8], m![Experts % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Less(0.0),
                        Cmp::Equal(0.0),
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_reinterpret::<i32>()
                    .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(NEGATIVE, i32::MAX))
                    .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(ZERO, 0))
                    .vector_final()
                    .commit_trim::<m![Experts % 8]>()
                    .commit();
                let g_mask_vrf: VrfTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
                    .sub
                    .begin(g_mask.view())
                    .fetch::<m![Groups], m![1 # 8]>()
                    .collect::<m![Groups], m![1 # 8]>()
                    .to_vrf();
                drop(g_mask);
                let raw_g: DmTensor<i32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> =
                    unsafe { raw_keys.reshape() };
                let raw_g_vrf: VrfTensor<
                    i32,
                    Chips,
                    DCl,
                    DSl,
                    m![Groups, { Gw<Experts, Groups> }],
                > = device
                    .sub
                    .begin(raw_g.view())
                    .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                    .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                    .to_vrf();
                let expanded_mask: DmTensor<
                    i32,
                    Chips,
                    DCl,
                    DSl,
                    m![Groups, { Gw<Experts, Groups> }],
                > = device
                    .main
                    .begin(raw_g.view())
                    .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                    .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                    .vector_logic(LogicBinaryOpI32::BitOr, &g_mask_vrf)
                    .vector_final()
                    .commit_trim::<m![{ Gw<Experts, Groups> } % 8]>()
                    .commit();
                drop(raw_g);
                drop(g_mask_vrf);
                let g_mask_bc: DmTensor<i32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> =
                    device
                        .main
                        .begin(expanded_mask.view())
                        .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                        .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Comparison([
                            Cmp::Equal(0),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ]))
                        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                        .vector_logic(
                            LogicBinaryOpI32::BitOr,
                            Branched::imm(not_matched, i32::MIN).rf(MATCHED, &raw_g_vrf),
                        )
                        .vector_final()
                        .commit_trim::<m![{ Gw<Experts, Groups> } % 8]>()
                        .commit();
                drop(expanded_mask);
                drop(raw_g_vrf);
                eligible = unsafe { g_mask_bc.reshape() };
            }
            drop(biased);

            let scores_vrf: VrfTensor<f32, Chips, DCl, DSl, m![Experts]> = device
                .sub
                .begin(scores.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .to_vrf();
            drop(scores);

            let mut chosen_ids: DmTensor<i32, Chips, DCl, DSl, m![TopK, 1 # 2]> = DmTensor::new();
            let mut chosen_scores: DmTensor<f32, Chips, DCl, DSl, m![TopK, 1 # 2]> =
                DmTensor::new();

            for at in 0..TopK::SIZE {
                let bk: DmTensor<i32, Chips, DCl, DSl, m![1 # 8]> = device
                    .main
                    .begin(eligible.view())
                    .fetch::<m![Experts / 8], m![Experts % 8]>()
                    .collect::<m![Experts / 8], m![Experts % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                    .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let bk_vrf: VrfTensor<i32, Chips, DCl, DSl, m![1 # 8]> = device
                    .sub
                    .begin(bk.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                drop(bk);
                let kd: DmTensor<i32, Chips, DCl, DSl, m![Experts]> = device
                    .main
                    .begin(eligible.view())
                    .fetch::<m![Experts / 8], m![Experts % 8]>()
                    .collect::<m![Experts / 8], m![Experts % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxpSat, &bk_vrf)
                    .vector_final()
                    .commit_trim::<m![Experts % 8]>()
                    .commit();
                drop(bk_vrf);
                device
                    .main
                    .begin(kd.view())
                    .fetch::<m![Experts / 8], m![Experts % 8]>()
                    .collect::<m![Experts / 8], m![Experts % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Equal(0),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                    .vector_logic(
                        LogicBinaryOpI32::BitOr,
                        Branched::imm(not_matched, i32::MIN).rf(MATCHED, &ranks_vrf),
                    )
                    .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                    .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit_view(
                        chosen_ids
                            .view_mut()
                            .tile::<m![TopK], 1, m![TopK = 1 #{!} (TopK), 1 # 2]>(at),
                    );
                drop(kd);
                let br_vrf: VrfTensor<i32, Chips, DCl, DSl, m![1 # 8]> = device
                    .sub
                    .begin(
                        chosen_ids
                            .view()
                            .tile::<m![TopK], 1, m![TopK = 1 # (TopK), 1 # 2]>(at),
                    )
                    .fetch::<m![1], m![1 # 2]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let rd: DmTensor<i32, Chips, DCl, DSl, m![Experts]> = device
                    .main
                    .begin(ranks_dm.view())
                    .fetch::<m![Experts / 8], m![Experts % 8]>()
                    .collect::<m![Experts / 8], m![Experts % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxpSat, &br_vrf)
                    .vector_final()
                    .commit_trim::<m![Experts % 8]>()
                    .commit();
                drop(br_vrf);
                device
                    .main
                    .begin(rd.view())
                    .fetch::<m![Experts / 8], m![Experts % 8]>()
                    .collect::<m![Experts / 8], m![Experts % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Equal(0),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_reinterpret::<f32>()
                    .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
                    .vector_logic(LogicBinaryOpF32::BitOr, Branched::rf(MATCHED, &scores_vrf))
                    .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                    .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(
                        IntraSliceReduceOpF32::Add,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit_view(
                        chosen_scores
                            .view_mut()
                            .tile::<m![TopK], 1, m![TopK = 1 #{!} (TopK), 1 # 2]>(at),
                    );
                if at + 1 < TopK::SIZE {
                    let prev_vrf: VrfTensor<i32, Chips, DCl, DSl, m![Experts]> = device
                        .sub
                        .begin(eligible.view())
                        .fetch::<m![Experts / 8], m![Experts % 8]>()
                        .collect::<m![Experts / 8], m![Experts % 8]>()
                        .to_vrf();
                    eligible = device
                        .main
                        .begin(rd.view())
                        .fetch::<m![Experts / 8], m![Experts % 8]>()
                        .collect::<m![Experts / 8], m![Experts % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Comparison([
                            Cmp::Equal(0),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ]))
                        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                        .vector_logic(
                            LogicBinaryOpI32::BitOr,
                            Branched::imm(MATCHED, i32::MIN).rf(not_matched, &prev_vrf),
                        )
                        .vector_final()
                        .commit_trim::<m![Experts % 8]>()
                        .commit();
                    drop(prev_vrf);
                }
                drop(rd);
            }
            drop(scores_vrf);

            let out_ids_dm: DmTensor<i32, Chips, DCl, DSl, m![TopK, 1 # 2]> = device
                .main
                .begin(chosen_ids.view())
                .fetch::<m![TopK], m![1 # 2]>()
                .collect::<m![TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp_with_mode(
                    FxpBinaryOp::SubFxp,
                    BinaryArgMode::Mode10,
                    (Experts::SIZE - 1) as i32,
                )
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            drop(chosen_ids);

            let scale = f32::from_bits(SCALE);
            let out_w_dm: DmTensor<f32, Chips, DCl, DSl, m![TopK, 1 # 2]> = if const { RENORMALIZE }
            {
                let total: DmTensor<f32, Chips, DCl, DSl, m![1 # 8]> = device
                    .main
                    .begin(chosen_scores.view())
                    .fetch::<m![TopK], m![1 # 2]>()
                    .collect::<m![TopK], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_intra_slice_reduce::<TopK, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_clip(ClipBinaryOpF32::Add, f32::from_bits(NORM_FLOOR))
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let total_vrf: VrfTensor<f32, Chips, DCl, DSl, m![1 # 8]> = device
                    .sub
                    .begin(total.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                drop(total);
                let shares: DmTensor<f32, Chips, DCl, DSl, m![TopK, 1 # 2]> = device
                    .main
                    .begin(chosen_scores.view())
                    .fetch::<m![TopK], m![1 # 2]>()
                    .collect::<m![TopK], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_div(&total_vrf)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit();
                drop(total_vrf);
                device
                    .main
                    .begin(shares.view())
                    .fetch::<m![TopK], m![1 # 2]>()
                    .collect::<m![TopK], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit()
            } else {
                device
                    .main
                    .begin(chosen_scores.view())
                    .fetch::<m![TopK], m![1 # 2]>()
                    .collect::<m![TopK], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit()
            };
            drop(chosen_scores);

            unsafe {
                out_ids_dm
                    .view()
                    .reshape::<Chips, DCl, DSl, m![TopK, Lane]>()
                    .to_hbm_view(
                        &mut device.tdma,
                        out_indices
                            .view_mut()
                            .reshape::<Chips, m![Rows / 512, DualRows, TopK, Lane]>()
                            .tile::<
                                m![Rows / 512],
                                1,
                                m![Rows / 512 = 1 #{!} (Rows / 512), DualRows, TopK, Lane],
                            >(t),
                    );
                out_w_dm
                    .view()
                    .reshape::<Chips, DCl, DSl, m![TopK, Lane]>()
                    .to_hbm_view(
                        &mut device.tdma,
                        out_weights
                            .view_mut()
                            .reshape::<Chips, m![Rows / 512, DualRows, TopK, Lane]>()
                            .tile::<
                                m![Rows / 512],
                                1,
                                m![Rows / 512 = 1 #{!} (Rows / 512), DualRows, TopK, Lane],
                            >(t),
                    );
            }
        }
        drop(bias_vrf);
        drop(ranks_vrf);
        drop(ranks_dm);
    }
}

/// Composes directly with `GroupedMoe` when the layer input carries `(activations, logits, count)`.
impl<
    D: Float,
    Act,
    Rows: AxisName,
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    TopK: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
    Bias,
    Ranks,
> Op<&(Act, HbmTensor<D, Chips, m![Rows, Experts]>, Value<Chips>)>
    for GroupScoreRouter<Experts, Groups, TopGroups, TopK, RENORMALIZE, SCALE, Chips, Bias, Ranks>
where
    Bias: Borrow<HbmTensor<f32, Chips, m![Experts]>>,
    Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
{
    type Output = Routes<Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (_, logits, _): &(Act, HbmTensor<D, Chips, m![Rows, Experts]>, Value<Chips>),
    ) -> Self::Output {
        Op::forward(self, device, logits)
    }
}

pub(super) fn select_topk<
    Rows: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
>(
    device: &mut Device,
    scores: &PerExpert<f32, Rows, Experts, Chips>,
    eligible: PerExpert<i32, Rows, Experts, Chips>,
    ranks_dm: &PerExpert<i32, Rows, Experts, Chips>,
    ranks_vrf: &OpExpert<i32, Rows, Experts, Chips>,
) -> Routes<Rows, TopK, Chips> {
    select_topk_dm::<Rows, Experts, TopK, RENORMALIZE, SCALE, Chips>(
        device, scores, eligible, ranks_dm, ranks_vrf,
    )
    .to_hbm(device)
}

pub(super) fn select_topk_dm<
    Rows: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
>(
    device: &mut Device,
    scores: &PerExpert<f32, Rows, Experts, Chips>,
    mut eligible: PerExpert<i32, Rows, Experts, Chips>,
    ranks_dm: &PerExpert<i32, Rows, Experts, Chips>,
    ranks_vrf: &OpExpert<i32, Rows, Experts, Chips>,
) -> DmRoutes<Rows, TopK, Chips> {
    let scores_vrf: OpExpert<f32, Rows, Experts, Chips> = device
        .sub
        .begin(scores.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .to_vrf();

    let mut chosen_ids: PerSelection<i32, Rows, TopK, Chips> = DmTensor::new();
    let mut chosen_scores: PerSelection<f32, Rows, TopK, Chips> = DmTensor::new();
    let not_matched = TagGuard::matches([BitReq::Zero, Ignore, Ignore, Ignore]);

    #[unroll]
    for at in 0..TopK::SIZE {
        let best_key: PerRow<i32, Rows, Chips> = device
            .main
            .begin(eligible.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let best_key: OpRow<i32, Rows, Chips> = device
            .sub
            .begin(best_key.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let key_diff: PerExpert<i32, Rows, Experts, Chips> = device
            .main
            .begin(eligible.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &best_key)
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();
        // Store `best_rank` directly into `chosen_ids[at]`; convert to expert IDs once after the loop.
        device
            .main
            .begin(key_diff.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(not_matched, i32::MIN).rf(MATCHED, ranks_vrf),
            )
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(
                chosen_ids
                    .view_mut()
                    .tile::<m![TopK], 1, m![TopK = 1 #{!} (TopK), 1 # 2]>(at),
            );
        let best_rank_vrf: OpRow<i32, Rows, Chips> = device
            .sub
            .begin(
                chosen_ids
                    .view()
                    .tile::<m![TopK], 1, m![TopK = 1 # (TopK), 1 # 2]>(at),
            )
            .fetch::<m![1], m![1 # 2]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let rank_diff: PerExpert<i32, Rows, Experts, Chips> = device
            .main
            .begin(ranks_dm.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &best_rank_vrf)
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();
        device
            .main
            .begin(rank_diff.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_reinterpret::<f32>()
            .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
            .vector_logic(LogicBinaryOpF32::BitOr, Branched::rf(MATCHED, &scores_vrf))
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(
                chosen_scores
                    .view_mut()
                    .tile::<m![TopK], 1, m![TopK = 1 #{!} (TopK), 1 # 2]>(at),
            );
        if at + 1 < TopK::SIZE {
            let prev: OpExpert<i32, Rows, Experts, Chips> = device
                .sub
                .begin(eligible.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .to_vrf();
            eligible = device
                .main
                .begin(rank_diff.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(MATCHED, i32::MIN).rf(not_matched, &prev),
                )
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();
        }
    }

    let chosen_ids: PerSelection<i32, Rows, TopK, Chips> = device
        .main
        .begin(chosen_ids.view())
        .fetch::<m![TopK], m![1 # 2]>()
        .collect::<m![TopK], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp_with_mode(
            FxpBinaryOp::SubFxp,
            BinaryArgMode::Mode10,
            (Experts::SIZE - 1) as i32,
        )
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();

    let scale = f32::from_bits(SCALE);
    let weights: PerSelection<f32, Rows, TopK, Chips> = if const { RENORMALIZE } {
        let total: PerRow<f32, Rows, Chips> = device
            .main
            .begin(chosen_scores.view())
            .fetch::<m![TopK], m![1 # 2]>()
            .collect::<m![TopK], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_intra_slice_reduce::<TopK, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, f32::from_bits(NORM_FLOOR))
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let total: OpRow<f32, Rows, Chips> = device
            .sub
            .begin(total.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let shares: PerSelection<f32, Rows, TopK, Chips> = device
            .main
            .begin(chosen_scores.view())
            .fetch::<m![TopK], m![1 # 2]>()
            .collect::<m![TopK], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_div(&total)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        device
            .main
            .begin(shares.view())
            .fetch::<m![TopK], m![1 # 2]>()
            .collect::<m![TopK], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit()
    } else {
        device
            .main
            .begin(chosen_scores.view())
            .fetch::<m![TopK], m![1 # 2]>()
            .collect::<m![TopK], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit()
    };

    DmRoutes::new(chosen_ids, weights)
}

/// Maps finite FP32 values to signed i32 keys preserving IEEE-754 order, with `i32::MIN` unused.
pub(super) fn ordered_keys<R: AxisName, E: AxisName, C: M>(
    device: &mut Device,
    values: &PerExpert<f32, R, E, C>,
) -> PerExpert<i32, R, E, C> {
    device
        .main
        .begin(values.view())
        .fetch::<m![E / 8], m![E % 8]>()
        .collect::<m![E / 8], m![E % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0),
            Cmp::Equal(0.0),
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(NEGATIVE, i32::MAX))
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(ZERO, 0))
        .vector_final()
        .commit_trim::<m![E % 8]>()
        .commit()
}

/// Maps per-group FP32 scores (`[Groups, 1 # 8]`) to signed order-preserving i32 keys.
fn group_keys<R: AxisName, G: AxisName, C: M>(
    device: &mut Device,
    values: &PerGroup<f32, R, G, C>,
) -> PerGroup<i32, R, G, C> {
    device
        .main
        .begin(values.view())
        .fetch::<m![G], m![1 # 8]>()
        .collect::<m![G], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0),
            Cmp::Equal(0.0),
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(NEGATIVE, i32::MAX))
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(ZERO, 0))
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

/// Reduces the maximum key and highest tied rank inside each group of `Gw` experts.
fn group_best<R: AxisName, E: AxisName, G: AxisName, C: M>(
    device: &mut Device,
    keys: &Grouped<i32, R, E, G, C>,
    ranks: &OpGrouped<i32, R, E, G, C>,
) -> PerGroup<i32, R, G, C> {
    let best_key: PerGroup<i32, R, G, C> = device
        .main
        .begin(keys.view())
        .fetch::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .collect::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G, { Gw<E, G> } / 4], m![{ Gw<E, G> } % 4]>()
        .vector_intra_slice_reduce::<GroupWidth<E, G>, m![G], m![1 # 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let best_key: OpGroup<i32, R, G, C> = device
        .sub
        .begin(best_key.view())
        .fetch::<m![G], m![1 # 8]>()
        .collect::<m![G], m![1 # 8]>()
        .to_vrf();
    let diff: Grouped<i32, R, E, G, C> = device
        .main
        .begin(keys.view())
        .fetch::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .collect::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxpSat, &best_key)
        .vector_final()
        .commit_trim::<m![{ Gw<E, G> } % 8]>()
        .commit();
    device
        .main
        .begin(diff.view())
        .fetch::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .collect::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(
                TagGuard::matches([BitReq::Zero, Ignore, Ignore, Ignore]),
                i32::MIN,
            )
            .rf(MATCHED, ranks),
        )
        .vector_narrow_split::<m![G, { Gw<E, G> } / 4], m![{ Gw<E, G> } % 4]>()
        .vector_intra_slice_reduce::<GroupWidth<E, G>, m![G], m![1 # 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn group_gather<R: AxisName, E: AxisName, G: AxisName, C: M>(
    device: &mut Device,
    ranks: GroupedView<'_, i32, R, E, G, C>,
    target: &OpGroup<i32, R, G, C>,
    biased: &OpGrouped<f32, R, E, G, C>,
) -> PerGroup<f32, R, G, C> {
    let diff: Grouped<i32, R, E, G, C> = device
        .main
        .begin(ranks)
        .fetch::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .collect::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxpSat, target)
        .vector_final()
        .commit_trim::<m![{ Gw<E, G> } % 8]>()
        .commit();
    device
        .main
        .begin(diff.view())
        .fetch::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .collect::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<f32>()
        .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
        .vector_logic(LogicBinaryOpF32::BitOr, Branched::rf(MATCHED, biased))
        .vector_narrow_split::<m![G, { Gw<E, G> } / 4], m![{ Gw<E, G> } % 4]>()
        .vector_intra_slice_reduce::<GroupWidth<E, G>, m![G], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn filter_groups<R: AxisName, E: AxisName, G: AxisName, TG: AxisName, C: M>(
    device: &mut Device,
    keys: PerExpert<i32, R, E, C>,
    biased: &PerExpert<f32, R, E, C>,
    ranks_dm: &PerExpert<i32, R, E, C>,
) -> PerExpert<i32, R, E, C> {
    // SAFETY: Experts::SIZE == Groups::SIZE * GroupWidth::SIZE, same contiguous element order.
    let g_keys: Grouped<i32, R, E, G, C> = unsafe { keys.reshape() };
    let g_ranks_view =
        || -> GroupedView<'_, i32, R, E, G, C> { unsafe { ranks_dm.view().reshape() } };
    let g_ranks: OpGrouped<i32, R, E, G, C> = device
        .sub
        .begin(g_ranks_view())
        .fetch::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .collect::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .to_vrf();
    let g_biased: OpGrouped<f32, R, E, G, C> = device
        .sub
        .begin(unsafe {
            biased
                .view()
                .reshape::<C, Cluster, m![R # 256], m![G, { Gw<E, G> }]>()
        })
        .fetch::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .collect::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .to_vrf();

    let rank1 = group_best::<R, E, G, C>(device, &g_keys, &g_ranks);
    let rank1_vrf: OpGroup<i32, R, G, C> = device
        .sub
        .begin(rank1.view())
        .fetch::<m![G], m![1 # 8]>()
        .collect::<m![G], m![1 # 8]>()
        .to_vrf();
    let first_val = group_gather::<R, E, G, C>(device, g_ranks_view(), &rank1_vrf, &g_biased);

    let rank_diff: Grouped<i32, R, E, G, C> = device
        .main
        .begin(g_ranks_view())
        .fetch::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .collect::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxpSat, &rank1_vrf)
        .vector_final()
        .commit_trim::<m![{ Gw<E, G> } % 8]>()
        .commit();
    let g_keys_vrf: OpGrouped<i32, R, E, G, C> = device
        .sub
        .begin(g_keys.view())
        .fetch::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .collect::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .to_vrf();
    let remaining: Grouped<i32, R, E, G, C> = device
        .main
        .begin(rank_diff.view())
        .fetch::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .collect::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(MATCHED, i32::MIN).rf(
                TagGuard::matches([BitReq::Zero, Ignore, Ignore, Ignore]),
                &g_keys_vrf,
            ),
        )
        .vector_final()
        .commit_trim::<m![{ Gw<E, G> } % 8]>()
        .commit();

    let rank2 = group_best::<R, E, G, C>(device, &remaining, &g_ranks);
    let rank2_vrf: OpGroup<i32, R, G, C> = device
        .sub
        .begin(rank2.view())
        .fetch::<m![G], m![1 # 8]>()
        .collect::<m![G], m![1 # 8]>()
        .to_vrf();
    let second_val = group_gather::<R, E, G, C>(device, g_ranks_view(), &rank2_vrf, &g_biased);
    let second_vrf: OpGroup<f32, R, G, C> = device
        .sub
        .begin(second_val.view())
        .fetch::<m![G], m![1 # 8]>()
        .collect::<m![G], m![1 # 8]>()
        .to_vrf();
    let scores: PerGroup<f32, R, G, C> = device
        .main
        .begin(first_val.view())
        .fetch::<m![G], m![1 # 8]>()
        .collect::<m![G], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &second_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let g_tie_dm: PerGroup<i32, R, G, C> = device
        .main
        .begin(g_ranks_view())
        .fetch::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .collect::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G, { Gw<E, G> } / 4], m![{ Gw<E, G> } % 4]>()
        .vector_intra_slice_reduce::<GroupWidth<E, G>, m![G], m![1 # 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let g_tie_vrf: OpGroup<i32, R, G, C> = device
        .sub
        .begin(g_tie_dm.view())
        .fetch::<m![G], m![1 # 8]>()
        .collect::<m![G], m![1 # 8]>()
        .to_vrf();

    let mut cur_keys = group_keys::<R, G, C>(device, &scores);
    let mut allowed: PerGroup<i32, R, G, C> = device
        .main
        .begin(cur_keys.view())
        .fetch::<m![G], m![1 # 8]>()
        .collect::<m![G], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let not_matched = TagGuard::matches([BitReq::Zero, Ignore, Ignore, Ignore]);
    #[unroll]
    for step in 0..TG::SIZE {
        let best_k: PerRow<i32, R, C> = device
            .main
            .begin(cur_keys.view())
            .fetch::<m![G], m![1 # 8]>()
            .collect::<m![G], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_intra_slice_reduce::<G, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let best_k: OpRow<i32, R, C> = device
            .sub
            .begin(best_k.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let k_diff: PerGroup<i32, R, G, C> = device
            .main
            .begin(cur_keys.view())
            .fetch::<m![G], m![1 # 8]>()
            .collect::<m![G], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &best_k)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let best_t: PerRow<i32, R, C> = device
            .main
            .begin(k_diff.view())
            .fetch::<m![G], m![1 # 8]>()
            .collect::<m![G], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(not_matched, i32::MIN).rf(MATCHED, &g_tie_vrf),
            )
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_intra_slice_reduce::<G, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let best_t: OpRow<i32, R, C> = device
            .sub
            .begin(best_t.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let t_diff: PerGroup<i32, R, G, C> = device
            .main
            .begin(g_tie_dm.view())
            .fetch::<m![G], m![1 # 8]>()
            .collect::<m![G], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &best_t)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let prev_allowed: OpGroup<i32, R, G, C> = device
            .sub
            .begin(allowed.view())
            .fetch::<m![G], m![1 # 8]>()
            .collect::<m![G], m![1 # 8]>()
            .to_vrf();
        allowed = device
            .main
            .begin(t_diff.view())
            .fetch::<m![G], m![1 # 8]>()
            .collect::<m![G], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(MATCHED, -1).rf(not_matched, &prev_allowed),
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        if step + 1 < TG::SIZE {
            let cur_vrf: OpGroup<i32, R, G, C> = device
                .sub
                .begin(cur_keys.view())
                .fetch::<m![G], m![1 # 8]>()
                .collect::<m![G], m![1 # 8]>()
                .to_vrf();
            cur_keys = device
                .main
                .begin(t_diff.view())
                .fetch::<m![G], m![1 # 8]>()
                .collect::<m![G], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(MATCHED, i32::MIN).rf(not_matched, &cur_vrf),
                )
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
        }
    }

    let allowed_vrf: OpGroup<i32, R, G, C> = device
        .sub
        .begin(allowed.view())
        .fetch::<m![G], m![1 # 8]>()
        .collect::<m![G], m![1 # 8]>()
        .to_vrf();
    let masked: Grouped<i32, R, E, G, C> = device
        .main
        .begin(g_keys.view())
        .fetch::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .collect::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, &allowed_vrf)
        .vector_final()
        .commit_trim::<m![{ Gw<E, G> } % 8]>()
        .commit();
    // Replace zeroed rejected-group entries with `i32::MIN` while preserving allowed group keys.
    let masked_keys: Grouped<i32, R, E, G, C> = device
        .main
        .begin(masked.view())
        .fetch::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .collect::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, &allowed_vrf)
        .vector_final()
        .commit_trim::<m![{ Gw<E, G> } % 8]>()
        .commit();
    let filtered: Grouped<i32, R, E, G, C> = device
        .main
        .begin(masked_keys.view())
        .fetch::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .collect::<m![G, { Gw<E, G> } / 8], m![{ Gw<E, G> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(MATCHED, i32::MIN).rf(not_matched, &g_keys_vrf),
        )
        .vector_final()
        .commit_trim::<m![{ Gw<E, G> } % 8]>()
        .commit();
    // SAFETY: Inverse of the initial reshape from `m![E]` to `m![G, Gw]`.
    unsafe { filtered.reshape() }
}

/// Pure-Rust reference for sigmoid + bias + group-limited top-K routing on one row.
pub fn route_group_score(
    logits: &[f32],
    bias: &[f32],
    groups: usize,
    top_groups: usize,
    top_k: usize,
    renormalize: bool,
    scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    let experts = logits.len();
    assert_eq!(bias.len(), experts);
    assert!(groups > 0 && experts.is_multiple_of(groups));
    assert!(top_groups > 0 && top_groups <= groups);
    assert!(top_k > 0 && top_k <= experts);

    let scores: Vec<f32> = logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
    let biased: Vec<f32> = scores.iter().zip(bias).map(|(&s, &b)| s + b).collect();

    let group_width = experts / groups;
    let mut allowed = vec![true; groups];
    if top_groups < groups {
        let mut group_scores: Vec<(usize, f32)> = (0..groups)
            .map(|g| {
                let mut vals: Vec<f32> = biased[g * group_width..(g + 1) * group_width].to_vec();
                vals.sort_by(|a, b| b.total_cmp(a));
                let score = if vals.len() >= 2 {
                    vals[0] + vals[1]
                } else {
                    vals[0]
                };
                (g, score)
            })
            .collect();
        group_scores.sort_by(|(ga, sa), (gb, sb)| sb.total_cmp(sa).then_with(|| ga.cmp(gb)));
        allowed.fill(false);
        for &(g, _) in group_scores.iter().take(top_groups) {
            allowed[g] = true;
        }
    }

    let mut candidates: Vec<(usize, f32)> = (0..experts)
        .filter(|&e| allowed[e / group_width])
        .map(|e| (e, biased[e]))
        .collect();
    candidates.sort_by(|(ea, sa), (eb, sb)| sb.total_cmp(sa).then_with(|| ea.cmp(eb)));
    candidates.truncate(top_k);

    let indices: Vec<i32> = candidates.iter().map(|&(e, _)| e as i32).collect();
    let mut weights: Vec<f32> = candidates.iter().map(|&(e, _)| scores[e]).collect();
    if renormalize {
        let denom = weights.iter().copied().sum::<f32>() + f32::from_bits(NORM_FLOOR);
        for w in &mut weights {
            *w = (*w / denom) * scale;
        }
    } else {
        for w in &mut weights {
            *w *= scale;
        }
    }
    (indices, weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Group filtering selects the top groups by sum of top-2 biased scores, then selects top-K
    /// experts with lowest-index tie-breaking and unbiased renormalized weights.
    #[test]
    fn group_score_selection_and_renormalization_match_definition() {
        let logits = vec![
            0.2, 0.2, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, // group 0
            2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, // group 1
            1.0, 1.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, // group 2
            -3.0, -3.0, -3.0, -3.0, -3.0, -3.0, -3.0, -3.0, // group 3
        ];
        let mut bias = vec![0.0; 32];
        bias[0] = 0.4;
        bias[1] = 0.4;
        bias[16] = 0.5;
        bias[17] = 0.5;

        let (indices, weights) = route_group_score(&logits, &bias, 4, 2, 4, true, 1.5);
        // Group 2 (2*(sig(1)+0.5) ~ 2.46) and Group 0 (2*(sig(0.2)+0.4) ~ 1.90) beat Group 1 (~1.00).
        assert_eq!(indices, vec![16, 17, 0, 1]);
        let sum: f32 = weights.iter().sum();
        assert!((sum - 1.5).abs() < 1e-5, "scaled sum was {sum}");
        assert!(weights[0] > weights[2]);
        assert!((weights[0] - weights[1]).abs() < 1e-6);
    }

    /// Flat routing (`top_groups == groups`) keeps exact tie-breaking and unnormalized scaling.
    #[test]
    fn flat_routing_unnormalized_preserves_sigmoid_scores() {
        let logits = vec![0.0; 16];
        let bias = vec![0.0; 16];
        let (indices, weights) = route_group_score(&logits, &bias, 1, 1, 4, false, 2.0);
        assert_eq!(indices, vec![0, 1, 2, 3]);
        for w in weights {
            assert!(
                (w - 1.0).abs() < 1e-6,
                "expected 2 * sigmoid(0) = 1.0, got {w}"
            );
        }
    }

    /// `GroupScoreRouter` honors `Method<{ Context::Main | Sub }, Noop | Tdma>` on DM logits.
    #[test]
    fn group_score_router_dm_honors_method_and_plain_env() {
        axes![R = 8, E = 32, G = 4, TG = 2, K = 4];
        type Router = GroupScoreRouter<E, G, TG, K>;
        type Matched = PerExpert<bf16, R, E, Chip>;
        type Other = DmTensor<bf16, Chip, m![1 # 2], m![R # 256], m![E]>;
        let _check: fn(&mut Device, &Router, &Matched, &Other) -> DmRoutes<R, K, Chip> =
            |device, router, matched, other| {
                let _ = Module::forward(
                    router,
                    device,
                    Method::<{ Context::Main }, { Transfer::Noop }, { Quant::Inherit }>,
                    &mut (),
                    matched,
                );
                let _ = Module::forward(
                    router,
                    device,
                    Method::<{ Context::Sub }, { Transfer::Tdma }, { Quant::Bf16 }>,
                    &mut (),
                    other,
                );
                Module::forward(router, device, (), &mut (), matched)
            };
    }
}
