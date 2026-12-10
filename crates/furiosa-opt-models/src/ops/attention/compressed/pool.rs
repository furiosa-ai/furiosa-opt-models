//! Model-agnostic online log-sum-exp gated KV pooling over arbitrary compression ratios.
//!
//! - [`OnlinePool`] folds `(z, v)` items into `(m, l, a)` in FP32 and emits
//!   `rms_norm(bf16(a / l))` when a `RATIO`-token window closes.
//! - Multi-chunk spans reduce into associative virtual rows `(z* = top + ln L, v* = sum(w * v))`
//!   that fold into the same `(m, l, a)` accumulator.

use crate::load::Load;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};
use furiosa_opt_core::{Context, Mapping};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

axes![StateField = 3, GateValue = 2];

/// Default RMS-norm epsilon bit pattern (`1e-6` in FP32).
pub const EPSILON: usize = 1e-6_f32.to_bits() as usize;

/// Empty accumulator maximum logit (`-inf`), identity for `max(m, z)`.
pub const EMPTY_MAX: f32 = f32::NEG_INFINITY;

/// Empty accumulator normalizer (`0.0`).
pub const EMPTY_SUM: f32 = 0.0;

/// Empty accumulator weighted value sum (`0.0`).
pub const EMPTY_ACCUM: f32 = 0.0;

/// Online accumulator state `[m, l, a]` over `Dim` channels in DM.
pub type State<Dim, Chips, Cl, Sl> = DmTensor<f32, Chips, Cl, Sl, m![StateField, Dim]>;

/// Incoming gate-logit and value pair `[z, v]` over `Dim` channels in DM.
pub type Item<Dim, Chips, Cl, Sl> = DmTensor<f32, Chips, Cl, Sl, m![GateValue, Dim]>;

/// Closed, RMS-normalized BF16 entry over `Dim` channels in DM.
pub type Entry<Dim, Chips, Cl, Sl> = DmTensor<bf16, Chips, Cl, Sl, m![Dim]>;

/// Per-channel FP32 RMS-norm gain resident in VRF.
pub type Gain<Dim, Chips, Cl, Sl> = VrfTensor<f32, Chips, Cl, Sl, m![Dim]>;

/// Chunk of `Terms` `(z, v)` items over `Dim` channels in DM.
pub type Chunk<Terms, Dim, Chips, Cl, Sl> = DmTensor<f32, Chips, Cl, Sl, m![GateValue, Terms, Dim]>;

/// HBM pool of online accumulator states indexed by `Slots`.
pub type StatePool<Slots, Dim, Chips> = HbmTensor<f32, Chips, m![Slots, StateField, Dim]>;

/// HBM pool of `(z, v)` item records indexed by `Records`.
pub type ItemPool<Records, Dim, Chips> = HbmTensor<f32, Chips, m![Records, GateValue, Dim]>;

/// Per-item byte-offset table for TDMA gather or scatter.
pub type Offsets<Items, Chips> = HbmTensor<i32, Chips, m![Items]>;

/// Gather and scatter byte-offset tables `(old_slots, items, new_slots)` for [`OnlinePool::gather_fold`].
pub type FoldOffsets<'a, Items, Chips> = (
    &'a Offsets<Items, Chips>,
    &'a Offsets<Items, Chips>,
    &'a Offsets<Items, Chips>,
);

/// Single-cluster DM slice coordinate mapping up to 256 items one per slice.
pub type ItemSlice<Items> = m![Items # 256];

/// Per-cluster item count (`Items / 2` when even, else `Items`) for two-cluster DM pooling.
#[derive(Clone, Debug)]
pub struct HalfItems<Items>(PhantomData<Items>);

impl<Items: AxisName> AxisName for HalfItems<Items> {
    const NAME: Ident = Ident::new("HalfItems");
    const SIZE: usize = if Items::SIZE >= 2 && Items::SIZE.is_multiple_of(2) {
        Items::SIZE / 2
    } else {
        Items::SIZE
    };
}

/// Two-cluster DM cluster coordinate for up to 512 pooled items.
pub type PoolCluster<Items> = m![Items / ({ Symbol<HalfItems<Items>> }) # 2];

/// Two-cluster DM slice coordinate for up to 512 pooled items.
pub type PoolSlice<Items> = m![Items % ({ Symbol<HalfItems<Items>> }) # 256];

/// Per-item VRF RMS-norm gain matching [`ItemSlice`].
pub type ItemGain<Dim, Chips, Items> = Gain<Dim, Chips, m![1 # 2], ItemSlice<Items>>;

type Vector<Dim, Chips, Cl, Sl> = DmTensor<f32, Chips, Cl, Sl, m![Dim]>;
type Reg<Dim, Chips, Cl, Sl> = VrfTensor<f32, Chips, Cl, Sl, m![Dim]>;
type ScalarReg<Chips, Cl, Sl> = VrfTensor<f32, Chips, Cl, Sl, m![1 # 8]>;

/// Five-level DM hardware placement for online KV pooling across `Chips`.
pub struct PoolMap<Items, Dim, Chips = Chip>(PhantomData<(Items, Dim, Chips)>);

impl<Items: AxisName, Dim: AxisName, Chips: M> Mapping for PoolMap<Items, Dim, Chips> {
    type Sequence = m![1];
    type Chip = Chips;
    type Cluster = m![1 # 2];
    type Slice = ItemSlice<Items>;
    type InSlice = m![StateField, Dim];
}

const _: () = {
    assert!(matches!(context(Context::Main), Context::Main));
    assert!(matches!(context(Context::Sub), Context::Sub));
};

/// Online log-sum-exp gated KV pooling leaf over `RATIO`-token windows of `Dim` channels.
///
/// Updates `(m, l, a)` with `m' = max(m, z)`, `l' = l * exp(m - m') + exp(z - m')`,
/// `a' = a * exp(m - m') + v * exp(z - m')`, and emits `rms_norm(bf16(a' / l'))` on closure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct OnlinePool<
    const RATIO: usize,
    Dim: AxisName,
    Chips: M = Chip,
    const EPSILON: usize = { self::EPSILON },
> {
    marker: PhantomData<(Dim, Chips)>,
}

impl<const RATIO: usize, Dim: AxisName, Chips: M, const EPSILON: usize> Default
    for OnlinePool<RATIO, Dim, Chips, EPSILON>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const RATIO: usize, Dim: AxisName, Chips: M, const EPSILON: usize>
    OnlinePool<RATIO, Dim, Chips, EPSILON>
{
    /// Constructs a zero-sized online pooling leaf.
    pub const fn new() -> Self {
        Self {
            marker: PhantomData,
        }
    }

    /// Compression window length in tokens.
    pub const fn ratio() -> usize {
        RATIO
    }

    /// RMS-norm epsilon applied when emitting a closed window.
    pub const fn epsilon() -> f32 {
        f32::from_bits(EPSILON as u32)
    }

    /// Folds one `(z, v)` item into `(m, l, a)` in FP32 on the device.
    pub fn fold<Cl: M, Sl: M>(
        &self,
        device: &mut Device,
        state: &State<Dim, Chips, Cl, Sl>,
        item: &Item<Dim, Chips, Cl, Sl>,
    ) -> State<Dim, Chips, Cl, Sl> {
        const {
            assert!(RATIO > 0);
            assert!(Dim::SIZE > 0 && Dim::SIZE.is_multiple_of(16));
        }
        let field = |k: usize| {
            state
                .view()
                .tile::<m![StateField], 1, m![StateField = 1 # 3, Dim]>(k)
        };
        let pair = |k: usize| {
            item.view()
                .tile::<m![GateValue], 1, m![GateValue = 1 # 2, Dim]>(k)
        };
        let (m_old, l_old, a_old) = (field(0), field(1), field(2));
        let (z, v) = (pair(0), pair(1));

        let mut next: State<Dim, Chips, Cl, Sl> = DmTensor::new();
        let m_reg = Self::to_vrf(device, m_old.clone());
        Self::maximum(
            device,
            z.clone(),
            &m_reg,
            next.view_mut()
                .tile::<m![StateField], 1, m![StateField = 1 #{!} 3, Dim]>(0),
        );
        let m_new_reg = Self::to_vrf(
            device,
            next.view()
                .tile::<m![StateField], 1, m![StateField = 1 # 3, Dim]>(0),
        );

        let mut s1: Vector<Dim, Chips, Cl, Sl> = DmTensor::new();
        let mut s2: Vector<Dim, Chips, Cl, Sl> = DmTensor::new();
        let mut scaled_v: Vector<Dim, Chips, Cl, Sl> = DmTensor::new();
        Self::exp_diff(device, m_old, &m_new_reg, s1.view_mut());
        Self::exp_diff(device, z, &m_new_reg, s2.view_mut());
        let s1_reg = Self::to_vrf(device, s1.view());
        let s2_reg = Self::to_vrf(device, s2.view());

        Self::fma(
            device,
            l_old,
            &s1_reg,
            &s2_reg,
            next.view_mut()
                .tile::<m![StateField], 1, m![StateField = 1 #{!} 3, Dim]>(1),
        );
        Self::mul(device, v, &s2_reg, scaled_v.view_mut());
        let scaled_v_reg = Self::to_vrf(device, scaled_v.view());
        Self::fma(
            device,
            a_old,
            &s1_reg,
            &scaled_v_reg,
            next.view_mut()
                .tile::<m![StateField], 1, m![StateField = 1 #{!} 3, Dim]>(2),
        );
        next
    }

    /// Emits `rms_norm(bf16(a / l))` from a closed accumulator state.
    pub fn close<Cl: M, Sl: M>(
        &self,
        device: &mut Device,
        state: &State<Dim, Chips, Cl, Sl>,
        gain: Option<&Gain<Dim, Chips, Cl, Sl>>,
    ) -> Entry<Dim, Chips, Cl, Sl> {
        const {
            assert!(RATIO > 0);
            assert!(Dim::SIZE > 0 && Dim::SIZE.is_multiple_of(16));
        }
        let l_reg = Self::to_vrf(
            device,
            state
                .view()
                .tile::<m![StateField], 1, m![StateField = 1 # 3, Dim]>(1),
        );
        let entry = Self::quotient(
            device,
            state
                .view()
                .tile::<m![StateField], 1, m![StateField = 1 # 3, Dim]>(2),
            &l_reg,
        );
        Self::rms_norm(device, &entry, gain)
    }

    /// Reduces a `Terms`-row chunk `(z, v)` into one associative virtual row `(z*, v*)`.
    ///
    /// Computes `top = max_t z`, `ex = exp(z - top)`, `L = sum_t ex`, `w = ex / L`,
    /// `z* = top + ln(L)`, and `v* = sum_t (v * w)`.
    pub fn pool_chunk<Terms: AxisName, Cl: M, Sl: M>(
        &self,
        device: &mut Device,
        chunk: &Chunk<Terms, Dim, Chips, Cl, Sl>,
    ) -> Item<Dim, Chips, Cl, Sl> {
        const {
            assert!(RATIO > 0 && Terms::SIZE > 0);
            assert!(Dim::SIZE > 0 && Dim::SIZE.is_multiple_of(16));
        }
        let z = chunk
            .view()
            .tile::<m![GateValue], 1, m![GateValue = 1 # 2, Terms, Dim]>(0);
        let v = chunk
            .view()
            .tile::<m![GateValue], 1, m![GateValue = 1 # 2, Terms, Dim]>(1);
        let top =
            Self::reduce_terms::<Terms, Cl, Sl, _>(device, z.clone(), IntraSliceReduceOpF32::Max);
        let top_reg = Self::to_vrf(device, top.view());

        let ex: DmTensor<f32, Chips, Cl, Sl, m![Terms, Dim]> = device
            .main
            .begin(z)
            .fetch::<m![Terms, Dim / 8], m![Dim % 8]>()
            .collect::<m![Terms, Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Terms, Dim / 4], m![Dim % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &top_reg)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![Terms, Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit();

        let total =
            Self::reduce_terms::<Terms, Cl, Sl, _>(device, ex.view(), IntraSliceReduceOpF32::Add);
        let total_reg = Self::to_vrf(device, total.view());

        let weights: DmTensor<f32, Chips, Cl, Sl, m![Terms, Dim]> = device
            .main
            .begin(ex.view())
            .fetch::<m![Terms, Dim / 8], m![Dim % 8]>()
            .collect::<m![Terms, Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Terms, Dim / 4], m![Dim % 4]>()
            .vector_fp_div(&total_reg)
            .vector_widen_concat::<m![Terms, Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit();

        // SAFETY: drops the size-1 tiled `GateValue` axis so `v` matches `weights`.
        let values = unsafe { v.reshape::<Chips, Cl, Sl, m![Terms, Dim]>() };
        let products: DmTensor<f32, Chips, Cl, Sl, m![Terms, Dim]> = device
            .main
            .begin_interleaved::<GateValue, _, _, _, _, _>(values, weights.view())
            .fetch::<m![Terms, Dim / 8, GateValue], m![Dim % 8]>()
            .collect::<m![Terms, Dim / 8, GateValue], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<GateValue, m![Terms, Dim / 8]>()
            .vector_narrow_split::<m![Terms, Dim / 4], m![Dim % 4]>()
            .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_widen_concat::<m![Terms, Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit();

        let mut out: Item<Dim, Chips, Cl, Sl> = DmTensor::new();
        device
            .main
            .begin(total.view())
            .fetch::<m![Dim / 8], m![Dim % 8]>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
            .vector_fp_unary(FpUnaryOp::Log)
            .vector_fp_binary(FpBinaryOp::AddF, &top_reg)
            .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit_view(
                out.view_mut()
                    .tile::<m![GateValue], 1, m![GateValue = 1 #{!} 2, Dim]>(0),
            );
        device
            .main
            .begin(products.view())
            .fetch::<m![Dim / 8, Terms], m![Dim % 8]>()
            .collect::<m![Dim / 8, Terms], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dim / 8, Terms, Dim % 8 / 4], m![Dim % 4]>()
            .vector_intra_slice_reduce::<Terms, m![Dim / 8, Dim % 8 / 4], m![Dim % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit_view(
                out.view_mut()
                    .tile::<m![GateValue], 1, m![GateValue = 1 #{!} 2, Dim]>(1),
            );
        out
    }

    /// Gathers live states and items from HBM via TDMA, folds in DM, scatters updated states back,
    /// and returns closed RMS-normalized BF16 entries.
    pub fn gather_fold<Slots: AxisName, Records: AxisName, Items: AxisName>(
        &self,
        device: &mut Device,
        states: &mut StatePool<Slots, Dim, Chips>,
        items: &ItemPool<Records, Dim, Chips>,
        (old_slots, item_offsets, new_slots): FoldOffsets<'_, Items, Chips>,
        live: &HbmTensor<i32, Chips, m![1]>,
        gain: Option<&ItemGain<Dim, Chips, Items>>,
    ) -> Entry<Dim, Chips, m![1 # 2], ItemSlice<Items>>
    where
        Chips: 'static,
    {
        const {
            assert!(Items::SIZE > 0 && Items::SIZE <= 256);
        }
        let mut state: State<Dim, Chips, m![1 # 2], ItemSlice<Items>> = DmTensor::new();
        states
            .view()
            .gather::<m![Slots], m![StateField, Dim]>()
            .by_byte_offsets::<m![Items]>(old_slots)
            .prefix::<m![Items], _>(live, 0)
            .to_dm_view(&mut device.tdma, state.view_mut());
        let mut item: Item<Dim, Chips, m![1 # 2], ItemSlice<Items>> = DmTensor::new();
        items
            .gather::<m![Records], m![GateValue, Dim]>()
            .by_byte_offsets::<m![Items]>(item_offsets)
            .prefix::<m![Items], _>(live, 0)
            .to_dm_view(&mut device.tdma, item.view_mut());
        let next = self.fold(device, &state, &item);
        let entry = self.close(device, &next, gain);
        states
            .view_mut()
            .scatter::<m![Slots], m![StateField, Dim]>()
            .by_byte_offsets::<m![Items]>(new_slots.view())
            .from_dm(&mut device.tdma, next);
        entry
    }

    fn to_vrf<Cl: M, Sl: M, X: M>(
        device: &mut Device,
        x: DmTensorView<'_, f32, Chips, Cl, Sl, X>,
    ) -> Reg<Dim, Chips, Cl, Sl> {
        device
            .sub
            .begin(x)
            .fetch::<m![Dim / 8], m![Dim % 8]>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .to_vrf()
    }

    fn maximum<Cl: M, Sl: M, X: M, O: M>(
        device: &mut Device,
        x: DmTensorView<'_, f32, Chips, Cl, Sl, X>,
        y: &Reg<Dim, Chips, Cl, Sl>,
        out: DmTensorViewMut<'_, f32, Chips, Cl, Sl, O>,
    ) {
        device
            .main
            .begin(x)
            .fetch::<m![Dim / 8], m![Dim % 8]>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Max, y)
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit_view(out);
    }

    fn exp_diff<Cl: M, Sl: M, X: M, O: M>(
        device: &mut Device,
        x: DmTensorView<'_, f32, Chips, Cl, Sl, X>,
        y: &Reg<Dim, Chips, Cl, Sl>,
        out: DmTensorViewMut<'_, f32, Chips, Cl, Sl, O>,
    ) {
        device
            .main
            .begin(x)
            .fetch::<m![Dim / 8], m![Dim % 8]>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, y)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit_view(out);
    }

    fn mul<Cl: M, Sl: M, X: M, O: M>(
        device: &mut Device,
        x: DmTensorView<'_, f32, Chips, Cl, Sl, X>,
        y: &Reg<Dim, Chips, Cl, Sl>,
        out: DmTensorViewMut<'_, f32, Chips, Cl, Sl, O>,
    ) {
        device
            .main
            .begin(x)
            .fetch::<m![Dim / 8], m![Dim % 8]>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), y)
            .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit_view(out);
    }

    fn fma<Cl: M, Sl: M, X: M, O: M>(
        device: &mut Device,
        x: DmTensorView<'_, f32, Chips, Cl, Sl, X>,
        scale: &Reg<Dim, Chips, Cl, Sl>,
        addend: &Reg<Dim, Chips, Cl, Sl>,
        out: DmTensorViewMut<'_, f32, Chips, Cl, Sl, O>,
    ) {
        device
            .main
            .begin(x)
            .fetch::<m![Dim / 8], m![Dim % 8]>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_fp_binary(FpBinaryOp::AddF, addend)
            .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit_view(out);
    }

    fn quotient<Cl: M, Sl: M, X: M>(
        device: &mut Device,
        accum: DmTensorView<'_, f32, Chips, Cl, Sl, X>,
        denom: &Reg<Dim, Chips, Cl, Sl>,
    ) -> Entry<Dim, Chips, Cl, Sl> {
        device
            .main
            .begin(accum)
            .fetch::<m![Dim / 8], m![Dim % 8]>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
            .vector_fp_div(denom)
            .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
            .vector_final()
            .cast::<bf16, m![Dim % 8 # 16]>()
            .commit_trim::<m![Dim % 8]>()
            .commit()
    }

    fn rms_norm<Cl: M, Sl: M>(
        device: &mut Device,
        entry: &Entry<Dim, Chips, Cl, Sl>,
        gain: Option<&Gain<Dim, Chips, Cl, Sl>>,
    ) -> Entry<Dim, Chips, Cl, Sl> {
        let eps = Self::epsilon();
        let mean_sq: DmTensor<f32, Chips, Cl, Sl, m![1 # 8]> = device
            .main
            .begin(entry.view())
            .fetch::<m![Dim / 16], m![Dim % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                BinaryArgMode::Mode00,
                0.0f32,
            )
            .vector_intra_slice_reduce::<Dim, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_fp_div(const { Dim::SIZE as f32 })
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, eps)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let root: DmTensor<f32, Chips, Cl, Sl, m![1 # 8]> = device
            .main
            .begin(mean_sq.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let rms: ScalarReg<Chips, Cl, Sl> = device
            .sub
            .begin(root.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        match gain {
            Some(scale) => device
                .main
                .begin(entry.view())
                .fetch::<m![Dim / 16], m![Dim % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Dim / 8], m![Dim % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                .vector_fp_div(&rms)
                .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
                .vector_final()
                .cast::<bf16, m![Dim % 8 # 16]>()
                .commit_trim::<m![Dim % 8]>()
                .commit(),
            None => device
                .main
                .begin(entry.view())
                .fetch::<m![Dim / 16], m![Dim % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Dim / 8], m![Dim % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
                .vector_fp_div(&rms)
                .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
                .vector_final()
                .cast::<bf16, m![Dim % 8 # 16]>()
                .commit_trim::<m![Dim % 8]>()
                .commit(),
        }
    }

    fn reduce_terms<Terms: AxisName, Cl: M, Sl: M, X: M>(
        device: &mut Device,
        x: DmTensorView<'_, f32, Chips, Cl, Sl, X>,
        op: IntraSliceReduceOpF32,
    ) -> Vector<Dim, Chips, Cl, Sl> {
        device
            .main
            .begin(x)
            .fetch::<m![Dim / 8, Terms], m![Dim % 8]>()
            .collect::<m![Dim / 8, Terms], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dim / 8, Terms, Dim % 8 / 4], m![Dim % 4]>()
            .vector_intra_slice_reduce::<Terms, m![Dim / 8, Dim % 8 / 4], m![Dim % 4]>(op)
            .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit()
    }
}

impl<const RATIO: usize, Dim: AxisName, Chips: M, const EPSILON: usize, Cl: M, Sl: M>
    Op<(State<Dim, Chips, Cl, Sl>, Item<Dim, Chips, Cl, Sl>)>
    for OnlinePool<RATIO, Dim, Chips, EPSILON>
{
    type Output = State<Dim, Chips, Cl, Sl>;

    fn forward(
        &self,
        device: &mut Device,
        (state, item): (State<Dim, Chips, Cl, Sl>, Item<Dim, Chips, Cl, Sl>),
    ) -> Self::Output {
        self.fold(device, &state, &item)
    }
}

impl<'a, const RATIO: usize, Dim: AxisName, Chips: M, const EPSILON: usize, Cl: M, Sl: M>
    Op<(&'a State<Dim, Chips, Cl, Sl>, &'a Item<Dim, Chips, Cl, Sl>)>
    for OnlinePool<RATIO, Dim, Chips, EPSILON>
{
    type Output = State<Dim, Chips, Cl, Sl>;

    fn forward(
        &self,
        device: &mut Device,
        (state, item): (&'a State<Dim, Chips, Cl, Sl>, &'a Item<Dim, Chips, Cl, Sl>),
    ) -> Self::Output {
        self.fold(device, state, item)
    }
}

impl<const RATIO: usize, Dim: AxisName, Chips: M, const EPSILON: usize, Cl: M, Sl: M>
    Op<State<Dim, Chips, Cl, Sl>> for OnlinePool<RATIO, Dim, Chips, EPSILON>
{
    type Output = Entry<Dim, Chips, Cl, Sl>;

    fn forward(&self, device: &mut Device, state: State<Dim, Chips, Cl, Sl>) -> Self::Output {
        self.close(device, &state, None)
    }
}

impl<'a, const RATIO: usize, Dim: AxisName, Chips: M, const EPSILON: usize, Cl: M, Sl: M>
    Op<&'a State<Dim, Chips, Cl, Sl>> for OnlinePool<RATIO, Dim, Chips, EPSILON>
{
    type Output = Entry<Dim, Chips, Cl, Sl>;

    fn forward(&self, device: &mut Device, state: &'a State<Dim, Chips, Cl, Sl>) -> Self::Output {
        self.close(device, state, None)
    }
}

impl<'a, const RATIO: usize, Dim: AxisName, Chips: M, const EPSILON: usize, Cl: M, Sl: M>
    Op<(
        &'a mut State<Dim, Chips, Cl, Sl>,
        &'a Item<Dim, Chips, Cl, Sl>,
    )> for OnlinePool<RATIO, Dim, Chips, EPSILON>
{
    type Output = Entry<Dim, Chips, Cl, Sl>;

    fn forward(
        &self,
        device: &mut Device,
        (state, item): (
            &'a mut State<Dim, Chips, Cl, Sl>,
            &'a Item<Dim, Chips, Cl, Sl>,
        ),
    ) -> Self::Output {
        *state = self.fold(device, state, item);
        self.close(device, state, None)
    }
}

impl<'a, const RATIO: usize, Dim: AxisName, Chips: M, const EPSILON: usize, Cl: M, Sl: M>
    Op<(
        &'a mut State<Dim, Chips, Cl, Sl>,
        &'a Item<Dim, Chips, Cl, Sl>,
        &'a Gain<Dim, Chips, Cl, Sl>,
    )> for OnlinePool<RATIO, Dim, Chips, EPSILON>
{
    type Output = Entry<Dim, Chips, Cl, Sl>;

    fn forward(
        &self,
        device: &mut Device,
        (state, item, gain): (
            &'a mut State<Dim, Chips, Cl, Sl>,
            &'a Item<Dim, Chips, Cl, Sl>,
            &'a Gain<Dim, Chips, Cl, Sl>,
        ),
    ) -> Self::Output {
        *state = self.fold(device, state, item);
        self.close(device, state, Some(gain))
    }
}

impl<'a, const RATIO: usize, Dim: AxisName, Chips: M, const EPSILON: usize, Cl: M, Sl: M>
    Op<(&'a State<Dim, Chips, Cl, Sl>, &'a Gain<Dim, Chips, Cl, Sl>)>
    for OnlinePool<RATIO, Dim, Chips, EPSILON>
{
    type Output = Entry<Dim, Chips, Cl, Sl>;

    fn forward(
        &self,
        device: &mut Device,
        (state, gain): (&'a State<Dim, Chips, Cl, Sl>, &'a Gain<Dim, Chips, Cl, Sl>),
    ) -> Self::Output {
        self.close(device, state, Some(gain))
    }
}

impl<
    const RATIO: usize,
    Dim: AxisName,
    Chips: M,
    const EPSILON: usize,
    Terms: AxisName,
    Cl: M,
    Sl: M,
> Op<DmTensor<f32, Chips, Cl, Sl, m![GateValue, Terms, Dim]>>
    for OnlinePool<RATIO, Dim, Chips, EPSILON>
{
    type Output = Item<Dim, Chips, Cl, Sl>;

    fn forward(
        &self,
        device: &mut Device,
        chunk: DmTensor<f32, Chips, Cl, Sl, m![GateValue, Terms, Dim]>,
    ) -> Self::Output {
        self.pool_chunk(device, &chunk)
    }
}

impl<const RATIO: usize, Dim: AxisName, Chips: M, const EPSILON: usize, Cl: M, Sl: M, Env: Copy>
    Module<Item<Dim, Chips, Cl, Sl>, Env, &mut State<Dim, Chips, Cl, Sl>>
    for OnlinePool<RATIO, Dim, Chips, EPSILON>
{
    type Output = Entry<Dim, Chips, Cl, Sl>;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        state: &mut State<Dim, Chips, Cl, Sl>,
        item: Item<Dim, Chips, Cl, Sl>,
    ) -> Self::Output {
        *state = self.fold(device, state, &item);
        self.close(device, state, None)
    }
}

impl<'a, const RATIO: usize, Dim: AxisName, Chips: M, const EPSILON: usize, Cl: M, Sl: M, Env: Copy>
    Module<&'a Item<Dim, Chips, Cl, Sl>, Env, &mut State<Dim, Chips, Cl, Sl>>
    for OnlinePool<RATIO, Dim, Chips, EPSILON>
{
    type Output = Entry<Dim, Chips, Cl, Sl>;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        state: &mut State<Dim, Chips, Cl, Sl>,
        item: &'a Item<Dim, Chips, Cl, Sl>,
    ) -> Self::Output {
        *state = self.fold(device, state, item);
        self.close(device, state, None)
    }
}

impl<'a, const RATIO: usize, Dim: AxisName, Chips: M, const EPSILON: usize, Items: AxisName>
    Op<(
        &'a StatePool<Items, Dim, Chips>,
        &'a ItemPool<Items, Dim, Chips>,
    )> for OnlinePool<RATIO, Dim, Chips, EPSILON>
{
    type Output = (
        StatePool<Items, Dim, Chips>,
        HbmTensor<bf16, Chips, m![Items, Dim]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (state, item): (
            &'a StatePool<Items, Dim, Chips>,
            &'a ItemPool<Items, Dim, Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(Items::SIZE > 0 && Items::SIZE <= 512);
        }
        let state_dm: State<Dim, Chips, PoolCluster<Items>, PoolSlice<Items>> =
            state.to_dm(&mut device.tdma);
        let item_dm: Item<Dim, Chips, PoolCluster<Items>, PoolSlice<Items>> =
            item.to_dm(&mut device.tdma);
        let next = self.fold(device, &state_dm, &item_dm);
        let entry = self.close(device, &next, None);
        (
            next.to_hbm(&mut device.tdma),
            entry.to_hbm(&mut device.tdma),
        )
    }
}

impl<
    'a,
    const RATIO: usize,
    Dim: AxisName,
    Chips: M,
    const EPSILON: usize,
    Items: AxisName,
    Env: Copy,
> Module<&'a ItemPool<Items, Dim, Chips>, Env, &mut StatePool<Items, Dim, Chips>>
    for OnlinePool<RATIO, Dim, Chips, EPSILON>
{
    type Output = HbmTensor<bf16, Chips, m![Items, Dim]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        state: &mut StatePool<Items, Dim, Chips>,
        item: &'a ItemPool<Items, Dim, Chips>,
    ) -> Self::Output {
        const {
            assert!(Items::SIZE > 0 && Items::SIZE <= 512);
        }
        let state_dm: State<Dim, Chips, PoolCluster<Items>, PoolSlice<Items>> =
            state.to_dm(&mut device.tdma);
        let item_dm: Item<Dim, Chips, PoolCluster<Items>, PoolSlice<Items>> =
            item.to_dm(&mut device.tdma);
        let next = self.fold(device, &state_dm, &item_dm);
        next.view().to_hbm_view(&mut device.tdma, state.view_mut());
        self.close(device, &next, None).to_hbm(&mut device.tdma)
    }
}

/// Validates execution context for online KV pooling on `Main` or `Sub`.
pub const fn context(context: Context) -> Context {
    assert!(
        matches!(context, Context::Main | Context::Sub),
        "online pooling executes on Main or Sub"
    );
    context
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_core::{
        Method, Quant, Transfer, fits_sram, is_legal_convert, is_legal_mapping,
    };
    use half::bf16 as HostBf16;

    axes![TestDim = 64, TestItems = 32];

    type TestCluster = m![1 # 2];
    type TestSlice = m![TestItems # 256];
    type TestState = State<TestDim, Chip, TestCluster, TestSlice>;
    type TestItem = Item<TestDim, Chip, TestCluster, TestSlice>;
    type TestEntry = Entry<TestDim, Chip, TestCluster, TestSlice>;

    #[derive(Clone, Debug)]
    struct HostState {
        max: Vec<f32>,
        sum: Vec<f32>,
        accum: Vec<f32>,
    }

    impl HostState {
        fn empty(dim: usize) -> Self {
            Self {
                max: vec![EMPTY_MAX; dim],
                sum: vec![EMPTY_SUM; dim],
                accum: vec![EMPTY_ACCUM; dim],
            }
        }

        fn fold(&mut self, z: &[f32], v: &[f32]) {
            for i in 0..self.max.len() {
                let m_next = self.max[i].max(z[i]);
                let s1 = (self.max[i] - m_next).exp();
                let s2 = (z[i] - m_next).exp();
                self.sum[i] = self.sum[i] * s1 + s2;
                self.accum[i] = self.accum[i] * s1 + v[i] * s2;
                self.max[i] = m_next;
            }
        }

        fn close(&self, gain: &[f32], eps: f32) -> Vec<f32> {
            let rounded: Vec<f32> = self
                .accum
                .iter()
                .zip(self.sum.iter())
                .map(|(&a, &l)| HostBf16::from_f32(a / l).to_f32())
                .collect();
            let mean_sq = rounded.iter().map(|&x| x * x).sum::<f32>() / (rounded.len() as f32);
            let rms = (mean_sq + eps).sqrt();
            rounded
                .iter()
                .zip(gain.iter())
                .map(|(&x, &g)| HostBf16::from_f32((x * g) / rms).to_f32())
                .collect()
        }
    }

    fn virtual_row(chunk: &[(Vec<f32>, Vec<f32>)]) -> (Vec<f32>, Vec<f32>) {
        let dim = chunk[0].0.len();
        let mut z_star = vec![0.0f32; dim];
        let mut v_star = vec![0.0f32; dim];
        for c in 0..dim {
            let top = chunk
                .iter()
                .map(|(z, _)| z[c])
                .fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = chunk.iter().map(|(z, _)| (z[c] - top).exp()).collect();
            let total: f32 = exps.iter().sum();
            z_star[c] = top + total.ln();
            v_star[c] = chunk
                .iter()
                .zip(exps.iter())
                .map(|((_, v), &e)| v[c] * (e / total))
                .sum();
        }
        (z_star, v_star)
    }

    fn closed_form(tokens: &[(Vec<f32>, Vec<f32>)], gain: &[f32], eps: f32) -> Vec<f32> {
        let dim = tokens[0].0.len();
        let mut pooled = vec![0.0f32; dim];
        for c in 0..dim {
            let top = tokens
                .iter()
                .map(|(z, _)| f64::from(z[c]))
                .fold(f64::NEG_INFINITY, f64::max);
            let mut denom = 0.0f64;
            let mut numer = 0.0f64;
            for (z, v) in tokens {
                let w = (f64::from(z[c]) - top).exp();
                denom += w;
                numer += w * f64::from(v[c]);
            }
            pooled[c] = HostBf16::from_f32((numer / denom) as f32).to_f32();
        }
        let mean_sq = pooled
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            / (dim as f64);
        let rms = (mean_sq + f64::from(eps)).sqrt() as f32;
        pooled
            .iter()
            .zip(gain.iter())
            .map(|(&x, &g)| HostBf16::from_f32((x * g) / rms).to_f32())
            .collect()
    }

    fn synthetic_tokens(count: usize, dim: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
        (0..count)
            .map(|t| {
                let z = (0..dim)
                    .map(|c| {
                        let phase = ((t * 17 + c * 31) % 97) as f32 - 48.0;
                        phase * 0.25
                    })
                    .collect();
                let v = (0..dim)
                    .map(|c| {
                        let phase = ((t * 13 + c * 7) % 53) as f32 - 26.0;
                        phase * 0.1
                    })
                    .collect();
                (z, v)
            })
            .collect()
    }

    /// Online `(m, l, a)` accumulation and multi-chunk virtual-row folding match closed-form
    /// softmax-weighted pooling with RMS norm across both ratio 4 and ratio 128.
    #[test]
    fn matches_closed_form() {
        let dim = 32;
        let gain: Vec<f32> = (0..dim).map(|c| 0.75 + 0.02 * (c as f32)).collect();
        let eps = OnlinePool::<4, TestDim>::epsilon();

        for (ratio, splits) in [
            (4usize, vec![vec![4], vec![1, 3], vec![2, 2]]),
            (128usize, vec![vec![128], vec![64, 64], vec![37, 51, 40]]),
        ] {
            let tokens = synthetic_tokens(ratio, dim);
            let reference = closed_form(&tokens, &gain, eps);

            let mut sequential = HostState::empty(dim);
            for (z, v) in &tokens {
                sequential.fold(z, v);
            }
            let seq_out = sequential.close(&gain, eps);
            for (c, (&got, &want)) in seq_out.iter().zip(reference.iter()).enumerate() {
                let diff = (got - want).abs();
                let tol = 1e-2 * want.abs().max(1.0);
                assert!(
                    diff <= tol,
                    "ratio {ratio} sequential ch {c}: got {got}, want {want}"
                );
            }

            for plan in splits {
                let mut chunked = HostState::empty(dim);
                let mut offset = 0;
                for size in plan {
                    let (z_star, v_star) = virtual_row(&tokens[offset..offset + size]);
                    chunked.fold(&z_star, &v_star);
                    offset += size;
                }
                assert_eq!(offset, ratio);
                let out = chunked.close(&gain, eps);
                for (c, (&got, &want)) in out.iter().zip(reference.iter()).enumerate() {
                    let diff = (got - want).abs();
                    let tol = 1e-2 * want.abs().max(1.0);
                    assert!(
                        diff <= tol,
                        "ratio {ratio} chunked ch {c}: got {got}, want {want}"
                    );
                }
            }
        }
    }

    /// Empty state `(-inf, 0, 0)` acts as an exact identity when folding masked or first items.
    #[test]
    fn handles_empty_state() {
        let dim = 16;
        let gain = vec![1.0f32; dim];
        let eps = OnlinePool::<128, TestDim>::epsilon();

        let z0 = vec![40.0f32; dim];
        let v0: Vec<f32> = (0..dim).map(|c| (c as f32) + 1.0).collect();
        let masked_z = vec![f32::NEG_INFINITY; dim];
        let masked_v = vec![0.0f32; dim];

        let mut state = HostState::empty(dim);
        state.fold(&z0, &v0);
        state.fold(&masked_z, &masked_v);

        let out = state.close(&gain, eps);
        let expected = closed_form(&[(z0, v0)], &gain, eps);
        assert_eq!(out, expected);
    }

    /// `OnlinePool` satisfies five-level DM mapping legality and composes under `Method`.
    #[test]
    fn composes_online_pool_over_core() {
        type Map1 = PoolMap<TestItems, TestDim, Chip>;
        type Map4 = PoolMap<TestItems, TestDim, m![4]>;
        type MainBf16 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;

        assert!(is_legal_mapping::<Map1>());
        assert!(fits_sram::<f32, Map1>());
        assert!(fits_sram::<f32, Map4>());
        assert!(is_legal_convert::<Map1, Map1>(Transfer::Noop));
        assert!(is_legal_convert::<Map1, Map4>(Transfer::Pdma));
        assert!(!is_legal_convert::<Map1, Map4>(Transfer::Tdma));
        assert_eq!(context(Context::Main), Context::Main);
        assert_eq!(context(Context::Sub), Context::Sub);

        let _compose: fn(&mut Device, TestState, TestItem) -> TestEntry = |device, state, item| {
            let pool = OnlinePool::<128, TestDim>::new();
            let next: TestState = Module::forward(
                &pool,
                &mut *device,
                MainBf16::default(),
                &mut (),
                (state, item),
            );
            Module::forward(&pool, device, MainBf16::default(), &mut (), next)
        };
    }
}
