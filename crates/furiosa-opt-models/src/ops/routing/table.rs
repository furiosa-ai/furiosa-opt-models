//! Deterministic token-ID-to-expert-ID table router.
//!
//! - Looks up each token's `TopK` expert indices directly from a device-resident table.
//! - Supports both fixed unit/configured routing weights and score-normalized weights gathered
//!   from caller-supplied per-expert scores.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::BitReq::{Ignore, One};
use furiosa_opt_std::prelude::*;

use super::Routes;
use super::group_score::{NORM_FLOOR, UNIT_SCALE};
use crate::load::Load;
use crate::schedule::algebra::{Context, Method, PlainEnv, Quant, Transfer};
use crate::tensor::mapping::BroadcastClusters as Cluster;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;
use crate::{Module, Op};

axes![Lane = 2, DualTableRows = 512];

/// HBM layout `[Vocabulary, TopK, 2]` of a [`TableRouter`] lookup table.
pub type TableMapping<Vocabulary, TopK> = m![Vocabulary, TopK, Lane];

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);

type PerSelection<D, R, K, C> = DmTensor<D, C, Cluster, m![R # 256], m![K, 1 # 2]>;
type PerExpert<D, R, E, C> = DmTensor<D, C, Cluster, m![R # 256], m![E]>;
type OpExpert<D, R, E, C> = VrfTensor<D, C, Cluster, m![R # 256], m![E]>;
type PerRow<D, R, C> = DmTensor<D, C, Cluster, m![R # 256], m![1 # 8]>;
type OpRow<D, R, C> = VrfTensor<D, C, Cluster, m![R # 256], m![1 # 8]>;
type TokenDm<R, C> = DmTensor<i32, C, Cluster, m![R # 256], m![1 # 2]>;
type GatheredDm<R, K, C> = DmTensor<i32, C, Cluster, m![R # 256], m![K, Lane]>;
type TableShape<K, V, C> = PhantomData<fn() -> (K, V, C)>;

/// Deterministic token-ID table router: `token_id -> [TopK]` expert IDs with configured weights.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Table))]
pub struct TableRouter<
    TopK: AxisName,
    Vocabulary: AxisName,
    const WEIGHT: u32 = UNIT_SCALE,
    Chips: M = Chip,
    Table = HbmTensor<i32, Chips, m![Vocabulary, TopK, Lane]>,
> {
    /// Per-token selected expert IDs, each in the first word of a two-word lane pair.
    pub table: Table,
    shape: TableShape<TopK, Vocabulary, Chips>,
}

impl<TopK: AxisName, Vocabulary: AxisName, const WEIGHT: u32, Chips: M, Table>
    TableRouter<TopK, Vocabulary, WEIGHT, Chips, Table>
{
    /// Constructs a table router from its retained `[Vocabulary, TopK, 2]` expert lookup table.
    pub const fn new(table: Table) -> Self {
        Self {
            table,
            shape: PhantomData,
        }
    }

    /// Configured routing weight multiplier decoded from `WEIGHT`.
    pub const fn weight() -> f32 {
        f32::from_bits(WEIGHT)
    }

    fn lookup<Rows: AxisName>(
        &self,
        device: &mut Device,
        tokens: &HbmTensor<i32, Chips, m![Rows]>,
    ) -> PerSelection<i32, Rows, TopK, Chips>
    where
        Table: Borrow<HbmTensor<i32, Chips, m![Vocabulary, TopK, Lane]>>,
    {
        const {
            assert!(Rows::SIZE > 0 && Rows::SIZE <= 256);
            assert!(TopK::SIZE > 0 && Vocabulary::SIZE > 0);
        }
        let ids: TokenDm<Rows, Chips> = tokens.to_dm(&mut device.tdma);
        let gathered: GatheredDm<Rows, TopK, Chips> = self.table.borrow().dma_gather_unscaled(&ids);
        // SAFETY: The second word of each gathered lane pair is padding matching `1 # 2`.
        unsafe { gathered.reshape() }
    }
}

/// Deterministic lookup assigning every selected expert the configured constant `WEIGHT`.
impl<Rows: AxisName, TopK: AxisName, Vocabulary: AxisName, const WEIGHT: u32, Chips: M, Table>
    !Op<&HbmTensor<i32, Chips, m![Rows]>> for TableRouter<TopK, Vocabulary, WEIGHT, Chips, Table>
{
}

impl<
    Rows: AxisName,
    TopK: AxisName,
    Vocabulary: AxisName,
    const WEIGHT: u32,
    Chips: M,
    Table,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&HbmTensor<i32, Chips, m![Rows]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for TableRouter<TopK, Vocabulary, WEIGHT, Chips, Table>
where
    Table: Borrow<HbmTensor<i32, Chips, m![Vocabulary, TopK, Lane]>>,
{
    type Output = Routes<Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        tokens: &HbmTensor<i32, Chips, m![Rows]>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "TableRouter executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "TableRouter requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "TableRouter requires Quant::Inherit or Quant::Bf16"
            );
        }
        let chosen = self.lookup(device, tokens);
        let weights: PerSelection<f32, Rows, TopK, Chips> = device
            .main
            .begin(chosen.view())
            .fetch::<m![TopK], m![1 # 2]>()
            .collect::<m![TopK], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(LogicBinaryOpI32::BitOr, WEIGHT as i32)
            .vector_reinterpret::<f32>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        Routes::new(
            chosen.to_hbm(&mut device.tdma),
            weights.to_hbm(&mut device.tdma),
        )
    }
}

impl<
    Rows: AxisName,
    TopK: AxisName,
    Vocabulary: AxisName,
    const WEIGHT: u32,
    Chips: M,
    Table,
    PlainEnvArg: PlainEnv,
> Module<&HbmTensor<i32, Chips, m![Rows]>, PlainEnvArg, &mut ()>
    for TableRouter<TopK, Vocabulary, WEIGHT, Chips, Table>
where
    Table: Borrow<HbmTensor<i32, Chips, m![Vocabulary, TopK, Lane]>>,
{
    type Output = Routes<Rows, TopK, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &HbmTensor<i32, Chips, m![Rows]>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Inherit }>>::default(),
            state,
            input,
        )
    }
}

impl<Act, Rows: AxisName, TopK: AxisName, Vocabulary: AxisName, const WEIGHT: u32, Chips: M, Table>
    Op<&(Act, HbmTensor<i32, Chips, m![Rows]>, Value<Chips>)>
    for TableRouter<TopK, Vocabulary, WEIGHT, Chips, Table>
where
    Table: Borrow<HbmTensor<i32, Chips, m![Vocabulary, TopK, Lane]>>,
{
    type Output = Routes<Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (_, tokens, _): &(Act, HbmTensor<i32, Chips, m![Rows]>, Value<Chips>),
    ) -> Self::Output {
        Module::forward(self, device, (), &mut (), tokens)
    }
}

#[derive(Clone, Debug)]
struct TableTile<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for TableTile<Rows> {
    const NAME: Ident = Ident::new("TableTile");
    const SIZE: usize = if Rows::SIZE <= 256 {
        Rows::SIZE
    } else {
        assert!(Rows::SIZE.is_multiple_of(256));
        256
    };
}

impl<Rows: AxisName, TopK: AxisName, Vocabulary: AxisName, const WEIGHT: u32, Chips: M, Table>
    Op<(&HbmTensor<i32, Chips, m![Rows]>, &Value<Chips>)>
    for TableRouter<TopK, Vocabulary, WEIGHT, Chips, Table>
where
    Table: Borrow<HbmTensor<i32, Chips, m![Vocabulary, TopK, Lane]>>,
{
    type Output = Routes<Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (tokens, count): (&HbmTensor<i32, Chips, m![Rows]>, &Value<Chips>),
    ) -> Self::Output {
        type Tile<R> = TableTile<R>;
        type Ts<R> = Symbol<Tile<R>>;
        let live = count.extent::<m![Rows]>();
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
        let tiled_tokens = unsafe {
            tokens
                .view()
                .reshape::<Chips, m![Rows / ({ Ts<Rows> }), { Ts<Rows> }]>()
        };
        for t in 0..tiles {
            let tok_tile: HbmTensor<i32, Chips, m![{ Ts<Rows> }]> = unsafe {
                tiled_tokens
                    .tile::<
                        m![Rows / ({ Ts<Rows> })],
                        1,
                        m![Rows / ({ Ts<Rows> }) = 1 # (Rows / ({ Ts<Rows> })), { Ts<Rows> }],
                    >(t)
                    .alias()
            };
            let chosen = self.lookup::<Tile<Rows>>(device, &tok_tile);
            let w_dm: PerSelection<f32, Tile<Rows>, TopK, Chips> = device
                .main
                .begin(chosen.view())
                .fetch::<m![TopK], m![1 # 2]>()
                .collect::<m![TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, WEIGHT as i32)
                .vector_reinterpret::<f32>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            unsafe {
                chosen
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
                w_dm.view()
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

impl<TopK: AxisName, Vocabulary: AxisName, const WEIGHT: u32, Chips: M, Table>
    TableRouter<TopK, Vocabulary, WEIGHT, Chips, Table>
where
    Table: Borrow<HbmTensor<i32, Chips, m![Vocabulary, TopK, Lane]>>,
{
    pub fn forward_into<Rows: AxisName>(
        &self,
        device: &mut Device,
        tokens: &HbmTensor<i32, Chips, m![Rows]>,
        count: &Value<Chips>,
        out_indices: &mut super::RouteSlots<i32, Rows, TopK, Chips>,
        out_weights: &mut super::RouteSlots<f32, Rows, TopK, Chips>,
    ) {
        const {
            assert!(
                Rows::SIZE >= DualTableRows::SIZE && Rows::SIZE.is_multiple_of(DualTableRows::SIZE)
            );
            assert!(TopK::SIZE > 0 && Vocabulary::SIZE > 0);
        }
        type DualCl = m![DualTableRows / 256];
        type DualSl = m![DualTableRows % 256];
        let live = count.extent::<m![Rows]>();
        let tiles = (live + DualTableRows::SIZE - 1) / DualTableRows::SIZE;
        if tiles == 0 {
            return;
        }
        let tiled_tokens = unsafe {
            tokens
                .view()
                .reshape::<Chips, m![Rows / 512, DualTableRows]>()
        };
        for t in 0..tiles {
            let tok_dm: DmTensor<i32, Chips, DualCl, DualSl, m![1 # 2]> = tiled_tokens
                .clone()
                .tile::<m![Rows / 512], 1, m![Rows / 512 = 1 # (Rows / 512), DualTableRows]>(t)
                .to_dm(&mut device.tdma);
            let gathered: DmTensor<i32, Chips, DualCl, DualSl, m![TopK, Lane]> =
                self.table.borrow().dma_gather_unscaled(&tok_dm);
            let chosen: DmTensor<i32, Chips, DualCl, DualSl, m![TopK, 1 # 2]> =
                unsafe { gathered.reshape() };
            let w_dm: DmTensor<f32, Chips, DualCl, DualSl, m![TopK, 1 # 2]> = device
                .main
                .begin(chosen.view())
                .fetch::<m![TopK], m![1 # 2]>()
                .collect::<m![TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, WEIGHT as i32)
                .vector_reinterpret::<f32>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            unsafe {
                chosen
                    .view()
                    .reshape::<Chips, DualCl, DualSl, m![TopK, Lane]>()
                    .to_hbm_view(
                        &mut device.tdma,
                        out_indices
                            .view_mut()
                            .reshape::<Chips, m![Rows / 512, DualTableRows, TopK, Lane]>()
                            .tile::<
                                m![Rows / 512],
                                1,
                                m![Rows / 512 = 1 #{!} (Rows / 512), DualTableRows, TopK, Lane],
                            >(t),
                    );
                w_dm.view()
                    .reshape::<Chips, DualCl, DualSl, m![TopK, Lane]>()
                    .to_hbm_view(
                        &mut device.tdma,
                        out_weights
                            .view_mut()
                            .reshape::<Chips, m![Rows / 512, DualTableRows, TopK, Lane]>()
                            .tile::<
                                m![Rows / 512],
                                1,
                                m![Rows / 512 = 1 #{!} (Rows / 512), DualTableRows, TopK, Lane],
                            >(t),
                    );
            }
        }
    }
}

/// Deterministic lookup gathering each chosen expert's score, renormalizing, and scaling by `WEIGHT`.
impl<
    Rows: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Vocabulary: AxisName,
    const WEIGHT: u32,
    Chips: M,
    Table,
>
    Op<(
        &HbmTensor<i32, Chips, m![Rows]>,
        &HbmTensor<f32, Chips, m![Rows, Experts]>,
        &HbmTensor<i32, Chips, m![Experts]>,
    )> for TableRouter<TopK, Vocabulary, WEIGHT, Chips, Table>
where
    Table: Borrow<HbmTensor<i32, Chips, m![Vocabulary, TopK, Lane]>>,
{
    type Output = Routes<Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (tokens, scores, iota): (
            &HbmTensor<i32, Chips, m![Rows]>,
            &HbmTensor<f32, Chips, m![Rows, Experts]>,
            &HbmTensor<i32, Chips, m![Experts]>,
        ),
    ) -> Self::Output {
        const {
            assert!(Experts::SIZE > 0 && Experts::SIZE.is_multiple_of(8));
        }
        let chosen = self.lookup(device, tokens);
        let scores: PerExpert<f32, Rows, Experts, Chips> = scores.to_dm(&mut device.tdma);
        let scores_vrf: OpExpert<f32, Rows, Experts, Chips> = device
            .sub
            .begin(scores.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .to_vrf();
        let iota: DmTensor<i32, Chips, Cluster, m![256], m![Experts]> =
            iota.to_dm(&mut device.tdma);
        // SAFETY: Every slice holds the same `0..Experts::SIZE` vector.
        let iota: PerExpert<i32, Rows, Experts, Chips> = unsafe { iota.reshape() };

        let mut gathered: PerSelection<f32, Rows, TopK, Chips> = DmTensor::new();
        #[unroll]
        for at in 0..TopK::SIZE {
            let target: OpRow<i32, Rows, Chips> = device
                .sub
                .begin(
                    chosen
                        .view()
                        .tile::<m![TopK], 1, m![TopK = 1 # (TopK), 1 # 2]>(at),
                )
                .fetch::<m![1], m![1 # 2]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let diff: PerExpert<i32, Rows, Experts, Chips> = device
                .main
                .begin(iota.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &target)
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();
            device
                .main
                .begin(diff.view())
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
                    gathered
                        .view_mut()
                        .tile::<m![TopK], 1, m![TopK = 1 #{!} (TopK), 1 # 2]>(at),
                );
        }

        let total: PerRow<f32, Rows, Chips> = device
            .main
            .begin(gathered.view())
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
            .begin(gathered.view())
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
        let weights: PerSelection<f32, Rows, TopK, Chips> = device
            .main
            .begin(shares.view())
            .fetch::<m![TopK], m![1 # 2]>()
            .collect::<m![TopK], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), f32::from_bits(WEIGHT))
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        Routes::new(
            chosen.to_hbm(&mut device.tdma),
            weights.to_hbm(&mut device.tdma),
        )
    }
}

/// Pure-Rust reference for deterministic table routing with fixed or score-normalized weights.
pub fn route_table(
    tokens: &[i32],
    table: &[i32],
    top_k: usize,
    scores: Option<&[f32]>,
    experts: usize,
    scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    assert!(top_k > 0 && table.len().is_multiple_of(top_k));
    let vocab = table.len() / top_k;
    let mut indices = Vec::with_capacity(tokens.len() * top_k);
    let mut weights = Vec::with_capacity(tokens.len() * top_k);

    for (row, &tid) in tokens.iter().enumerate() {
        let tid = usize::try_from(tid).expect("token id must be non-negative");
        assert!(
            tid < vocab,
            "token id {tid} out of bounds for vocab {vocab}"
        );
        let row_experts = &table[tid * top_k..(tid + 1) * top_k];
        indices.extend_from_slice(row_experts);

        match scores {
            None => weights.extend(core::iter::repeat_n(scale, top_k)),
            Some(all) => {
                let row_scores = &all[row * experts..(row + 1) * experts];
                let picked: Vec<f32> = row_experts
                    .iter()
                    .map(|&e| row_scores[e as usize])
                    .collect();
                let denom = picked.iter().copied().sum::<f32>() + f32::from_bits(NORM_FLOOR);
                weights.extend(picked.into_iter().map(|s| (s / denom) * scale));
            }
        }
    }
    (indices, weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Table lookup maps each token ID to its deterministic expert slice with configured weights.
    #[test]
    fn deterministic_table_lookup_unit_and_scored_weights() {
        let table = vec![
            0, 2, 4, // token 0
            1, 3, 5, // token 1
            7, 6, 0, // token 2
        ];
        let tokens = vec![2, 0, 1];
        let (ids, fixed) = route_table(&tokens, &table, 3, None, 8, 1.0);
        assert_eq!(ids, vec![7, 6, 0, 0, 2, 4, 1, 3, 5]);
        assert!(fixed.iter().all(|&w| (w - 1.0).abs() < 1e-6));

        let scores: Vec<f32> = (0..24).map(|i| (i % 8 + 1) as f32).collect();
        let (scored_ids, weights) = route_table(&tokens, &table, 3, Some(&scores), 8, 1.5);
        assert_eq!(scored_ids, ids);
        for row in weights.chunks_exact(3) {
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.5).abs() < 1e-5, "row sum was {sum}");
        }
        // Row 0 chose experts [7, 6, 0] with scores [8, 7, 1], sum = 16.
        assert!((weights[0] - 1.5 * 8.0 / 16.0).abs() < 1e-5);
        assert!((weights[1] - 1.5 * 7.0 / 16.0).abs() < 1e-5);
        assert!((weights[2] - 1.5 * 1.0 / 16.0).abs() < 1e-5);
    }
}
