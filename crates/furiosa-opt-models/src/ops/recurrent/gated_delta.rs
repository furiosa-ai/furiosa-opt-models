//! Chunkwise WY gated-delta recurrence combinator over [`Module`], [`Mapping`], and [`Method`].

use crate::Module;
use crate::load::Load;
use crate::ops::vector::{Silu as _, Zip};
use crate::schedule::algebra::{Context, Mapping, Method, Quant, Transfer};
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Default chunk length in rows for chunkwise WY recurrence execution.
pub const CHUNK_SIZE: u16 = 32;

/// Five-level DM hardware placement of chunkwise gated-delta recurrence tiles.
pub struct GdnMap<Rows, ValHeads, HeadDim, Chips = m![1], const CHUNK: usize = 32>(
    PhantomData<(Rows, ValHeads, HeadDim, Chips)>,
);

impl<Rows: AxisName, ValHeads: AxisName, HeadDim: AxisName, Chips: M, const CHUNK: usize> Mapping
    for GdnMap<Rows, ValHeads, HeadDim, Chips, CHUNK>
{
    type Sequence = m![Rows / { CHUNK }];
    type Chip = Chips;
    type Cluster = m![2];
    type Slice = m![ValHeads];
    type InSlice = m![Rows % { CHUNK }, HeadDim];
}

const _: () = {
    assert!(GatedDelta::<4, 16, 128, 4, (), (), ()>::head_pad() == 16);
    assert!(GatedDelta::<4, 32, 128, 4, (), (), ()>::head_pad() == 32);
    assert!(GatedDelta::<4, 16, 128, 4, (), (), ()>::fast_tiles32());
    assert!(!GatedDelta::<0, 16, 128, 4, (), (), ()>::fast_tiles32());
    assert!(!GatedDelta::<4, 6, 128, 4, (), (), ()>::fast_tiles32());
    assert!(matches!(context(Context::Main), Context::Main));
    assert!(matches!(context(Context::Sub), Context::Sub));
};

/// Linear-time gated-delta recurrence composing `front`, `recurrence`, and `out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
#[residency(children(Front, Recurrence, Out))]
pub struct GatedDelta<
    const KEY_HEADS: usize,
    const VAL_HEADS: usize,
    const HEAD_DIM: usize,
    const TAPS: usize,
    Front,
    Recurrence,
    Out,
> {
    pub front: Front,
    pub recurrence: Recurrence,
    pub out: Out,
}

impl<
    const KEY_HEADS: usize,
    const VAL_HEADS: usize,
    const HEAD_DIM: usize,
    const TAPS: usize,
    Front,
    Recurrence,
    Out,
> GatedDelta<KEY_HEADS, VAL_HEADS, HEAD_DIM, TAPS, Front, Recurrence, Out>
{
    /// Combines `front`, `recurrence`, and `out` into a gated-delta mixer.
    pub const fn new(front: Front, recurrence: Recurrence, out: Out) -> Self {
        Self {
            front,
            recurrence,
            out,
        }
    }

    /// Returns the padded value-head width used by chunkwise DM recurrence tiles.
    pub const fn head_pad() -> usize {
        if VAL_HEADS <= 16 { 16 } else { 32 }
    }

    /// Returns whether the head geometry satisfies the 32-tile fast recurrence path.
    pub const fn fast_tiles32() -> bool {
        VAL_HEADS.is_multiple_of(4) && KEY_HEADS > 0 && VAL_HEADS.is_multiple_of(KEY_HEADS)
    }
}

/// A composition, not an op.
impl<
    X,
    const KEY_HEADS: usize,
    const VAL_HEADS: usize,
    const HEAD_DIM: usize,
    const TAPS: usize,
    Front,
    Recurrence,
    Out,
> !crate::Op<X> for GatedDelta<KEY_HEADS, VAL_HEADS, HEAD_DIM, TAPS, Front, Recurrence, Out>
{
}

impl<
    X,
    A,
    B,
    O,
    S,
    const KEY_HEADS: usize,
    const VAL_HEADS: usize,
    const HEAD_DIM: usize,
    const TAPS: usize,
    Front,
    Recurrence,
    Out,
    Env: Copy,
> Module<X, Env, S> for GatedDelta<KEY_HEADS, VAL_HEADS, HEAD_DIM, TAPS, Front, Recurrence, Out>
where
    Front: for<'d> Module<X, Env, &'d mut (), Output = A>,
    Recurrence: Module<A, Env, S, Output = B>,
    Out: for<'d> Module<B, Env, &'d mut (), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, env: Env, state: S, input: X) -> O {
        const {
            assert!(KEY_HEADS > 0 && VAL_HEADS > 0 && HEAD_DIM > 0 && TAPS > 0);
            assert!(VAL_HEADS.is_multiple_of(KEY_HEADS));
        }
        let prepared = self.front.forward(&mut *device, env, &mut (), input);
        let scanned = self.recurrence.forward(&mut *device, env, state, prepared);
        self.out.forward(device, env, &mut (), scanned)
    }
}

/// Recurrent FP32 state `[K, G, Dv / 8, Dk, Dv % 8]` (4 KiB contiguous per slice) updated in place by [`ChunkWy`].
pub type GdnState<K, G, Dk, Dv, Chips = Chip> = HbmTensor<f32, Chips, m![K, G, Dv / 8, Dk, Dv % 8]>;

/// Per-chunk scalar decay `exp(g)` and step size `beta` for each value head `[Chunks, K, G, 1 # 8]`.
#[derive(DeviceSend)]
pub struct GdnGates<Chunks: AxisName, K: AxisName, G: AxisName, Chips: M = Chip> {
    pub decay: HbmTensor<f32, Chips, m![Chunks, K, G, 1 # 8]>,
    pub beta: HbmTensor<f32, Chips, m![Chunks, K, G, 1 # 8]>,
}

#[derive(Clone, Debug)]
struct GroupPad<K>(PhantomData<K>);

impl<K: AxisName> AxisName for GroupPad<K> {
    const NAME: Ident = Ident::new("GdnGroupPad");
    const SIZE: usize = {
        assert!(K::SIZE >= 2 && K::SIZE.is_multiple_of(2));
        let half = K::SIZE / 2;
        assert!(16usize.is_multiple_of(half));
        16 / half
    };
}

#[derive(Clone, Debug)]
struct HalfKeys<K>(PhantomData<K>);

impl<K: AxisName> AxisName for HalfKeys<K> {
    const NAME: Ident = Ident::new("GdnHalfKeys");
    const SIZE: usize = K::SIZE / 2;
}

axes![GdnPair = 2,];

/// Value projection width `K * G * Dv`.
#[derive(Clone, Debug)]
pub struct ValWidth<K, G, Dv>(PhantomData<(K, G, Dv)>);

impl<K: AxisName, G: AxisName, Dv: AxisName> AxisName for ValWidth<K, G, Dv> {
    const NAME: Ident = Ident::new("GdnValWidth");
    const SIZE: usize = K::SIZE * G::SIZE * Dv::SIZE;
}

/// Chunkwise gated-delta recurrence `S' = decay * S + K^T (beta * (V - K S))`, `O = Q S'`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Load, Residency)]
pub struct ChunkWy<
    K,
    G,
    Dk,
    Dv,
    Chunks,
    ChunkLen,
    ValW = ValWidth<K, G, Dv>,
    const GROUPS: usize = 1,
>(PhantomData<(K, G, Dk, Dv, Chunks, ChunkLen, ValW)>);

impl<K, G, Dk, Dv, Chunks, ChunkLen, ValW, const GROUPS: usize>
    ChunkWy<K, G, Dk, Dv, Chunks, ChunkLen, ValW, GROUPS>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<
    R: AxisName,
    KeyW: AxisName,
    ValW: AxisName,
    K: AxisName,
    G: AxisName,
    Dk: AxisName,
    Dv: AxisName,
    Chunks: AxisName,
    ChunkLen: AxisName,
    Chips: M,
    const GROUPS: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![R, KeyW]>,
            &HbmTensor<bf16, Chips, m![R, KeyW]>,
            &HbmTensor<bf16, Chips, m![R, ValW]>,
            &GdnGates<Chunks, K, G, Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut GdnState<K, G, Dk, Dv, Chips>,
    > for ChunkWy<K, G, Dk, Dv, Chunks, ChunkLen, ValWidth<K, G, Dv>, GROUPS>
{
    type Output = HbmTensor<bf16, Chips, m![R, ValW]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut GdnState<K, G, Dk, Dv, Chips>,
        (q_in, k_in, v_in, gates): (
            &HbmTensor<bf16, Chips, m![R, KeyW]>,
            &HbmTensor<bf16, Chips, m![R, KeyW]>,
            &HbmTensor<bf16, Chips, m![R, ValW]>,
            &GdnGates<Chunks, K, G, Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(matches!(CONTEXT, Context::Main), "ChunkWy executes on Main");
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "ChunkWy requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "ChunkWy requires Quant::Inherit or Quant::Bf16"
            );
        }
        type Hk<K> = Symbol<HalfKeys<K>>;
        type Gp<K> = Symbol<GroupPad<K>>;
        type Cl<K> = m![K / ({ Hk<K> })];
        type Sl<K, G, Dv> = m![K % ({ Hk<K> }), G # ({ Gp<K> }), Dv / 8];
        type StateDm<K, G, Dk, Dv, Chips> =
            DmTensor<f32, Chips, Cl<K>, Sl<K, G, Dv>, m![Dk, Dv % 8]>;
        type StateT<K, G, Dk, Dv, Chips> =
            DmTensor<bf16, Chips, Cl<K>, Sl<K, G, Dv>, m![Dv % 8, Dk]>;
        type ChunkKeyDm<K, G, Dk, Dv, ChunkLen, Chips> =
            DmTensor<bf16, Chips, Cl<K>, Sl<K, G, Dv>, m![ChunkLen, Dk]>;
        type ChunkKeyT<K, G, Dk, Dv, ChunkLen, Chips> =
            DmTensor<bf16, Chips, Cl<K>, Sl<K, G, Dv>, m![Dk, ChunkLen]>;
        type ChunkValDm<D, K, G, Dv, ChunkLen, Chips> =
            DmTensor<D, Chips, Cl<K>, Sl<K, G, Dv>, m![ChunkLen, Dv % 8]>;
        type ChunkValT<K, G, Dv, ChunkLen, Chips> =
            DmTensor<bf16, Chips, Cl<K>, Sl<K, G, Dv>, m![Dv % 8, ChunkLen]>;
        type ChunkBurstDm<K, G, Dv, ChunkLen, Chips> = DmTensor<
            bf16,
            Chips,
            Cl<K>,
            m![K % ({ Hk<K> }), G # ({ Gp<K> }), ChunkLen / (ChunkLen / 16)],
            m![ChunkLen % (ChunkLen / 16), Dv],
        >;
        type ScalarDm<K, G, Dv, Chips> = DmTensor<f32, Chips, Cl<K>, Sl<K, G, Dv>, m![1 # 8]>;

        const {
            assert!(R::SIZE == Chunks::SIZE * ChunkLen::SIZE);
            assert!(KeyW::SIZE == K::SIZE * Dk::SIZE);
            assert!(ValW::SIZE == K::SIZE * G::SIZE * Dv::SIZE);
            assert!(G::SIZE <= GroupPad::<K>::SIZE);
            assert!(Dk::SIZE.is_multiple_of(32) && Dv::SIZE == 128);
            assert!(ChunkLen::SIZE.is_multiple_of(32));
        }

        // SAFETY: reshape row-major `[R, KeyW]` / `[R, ValW]` into `[Chunks, ChunkLen, heads, dim]`.
        let q_chunks = unsafe { q_in.view().reshape::<Chips, m![Chunks, ChunkLen, K, Dk]>() };
        let k_chunks = unsafe { k_in.view().reshape::<Chips, m![Chunks, ChunkLen, K, Dk]>() };
        let v_chunks = unsafe {
            v_in.view()
                .reshape::<Chips, m![Chunks, ChunkLen, K, G, Dv]>()
        };
        let mut out = HbmTensor::<bf16, Chips, m![R, ValW]>::new();

        let mut s_dm: StateDm<K, G, Dk, Dv, Chips> = DmTensor::new();
        state.view().to_dm_view(&mut device.tdma, s_dm.view_mut());

        for c in 0..Chunks::SIZE {
            let mut q_c: ChunkKeyDm<K, G, Dk, Dv, ChunkLen, Chips> = DmTensor::new();
            let mut k_c: ChunkKeyDm<K, G, Dk, Dv, ChunkLen, Chips> = DmTensor::new();
            let mut v_c: ChunkValDm<bf16, K, G, Dv, ChunkLen, Chips> = DmTensor::new();
            let mut decay_dm: ScalarDm<K, G, Dv, Chips> = DmTensor::new();
            let mut beta_dm: ScalarDm<K, G, Dv, Chips> = DmTensor::new();

            q_chunks
                .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, ChunkLen, K, Dk]>(c)
                .to_dm_view(&mut device.tdma, q_c.view_mut());
            k_chunks
                .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, ChunkLen, K, Dk]>(c)
                .to_dm_view(&mut device.tdma, k_c.view_mut());
            let mut v_burst: ChunkBurstDm<K, G, Dv, ChunkLen, Chips> = DmTensor::new();
            v_chunks
                .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, ChunkLen, K, G, Dv]>(c)
                .to_dm_view(&mut device.tdma, v_burst.view_mut());
            v_burst.view().to_dm_view(&mut device.tdma, v_c.view_mut());
            gates
                .decay
                .view()
                .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, K, G, 1 # 8]>(c)
                .to_dm_view(&mut device.tdma, decay_dm.view_mut());
            gates
                .beta
                .view()
                .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, K, G, 1 # 8]>(c)
                .to_dm_view(&mut device.tdma, beta_dm.view_mut());

            let decay_vrf: VrfTensor<f32, Chips, Cl<K>, Sl<K, G, Dv>, m![1 # 8]> = device
                .sub
                .begin(decay_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let beta_vrf: VrfTensor<f32, Chips, Cl<K>, Sl<K, G, Dv>, m![1 # 8]> = device
                .sub
                .begin(beta_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();

            let s_bf16: DmTensor<bf16, Chips, Cl<K>, Sl<K, G, Dv>, m![Dk, Dv % 8]> = device
                .main
                .begin(s_dm.view())
                .fetch::<m![Dk], m![Dv % 8]>()
                .collect::<m![Dk], m![Dv % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![Dv % 8 # 16]>()
                .commit_trim::<m![Dv % 8]>()
                .commit();
            let s_t: StateT<K, G, Dk, Dv, Chips> = device
                .main
                .begin(s_bf16.view())
                .fetch::<m![Dk], m![Dv % 8 # 16]>()
                .collect::<m![Dk], m![Dv % 8 # 16]>()
                .transpose::<m![Dk / 4, Dv % 8], m![Dk % 4 # 16]>()
                .commit_trim::<m![Dk % 4]>()
                .commit();
            let s_trf: TrfTensor<bf16, Chips, Cl<K>, Sl<K, G, Dv>, m![Dv % 8], m![Dk]> = device
                .sub
                .begin(s_t.view())
                .fetch::<m![Dv % 8, Dk / 16], m![Dk % 16]>()
                .collect::<m![Dv % 8, Dk / 16], m![Dk % 16]>()
                .to_trf();

            let r_c: ChunkValDm<f32, K, G, Dv, ChunkLen, Chips> = device
                .main
                .begin(k_c.view())
                .fetch::<m![ChunkLen, Dk / 16], m![Dk % 16]>()
                .collect::<m![ChunkLen, Dk / 16], m![Dk % 16]>()
                .contract_outer::<m![ChunkLen, Dk / 32], m![Dk % 32], _, _, _>(&s_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![ChunkLen]>()
                .contract_lane::<m![ChunkLen], m![Dv % 8]>(LaneMode::Interleaved)
                .commit_trim::<m![Dv % 8]>()
                .commit();

            let v_f32: ChunkValDm<f32, K, G, Dv, ChunkLen, Chips> = device
                .main
                .begin(v_c.view())
                .fetch::<m![ChunkLen], m![Dv % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![ChunkLen], m![Dv % 8]>()
                .commit_trim::<m![Dv % 8]>()
                .commit();
            let diff: ChunkValDm<f32, K, G, Dv, ChunkLen, Chips> = device
                .main
                .begin_interleaved::<GdnPair, _, _, _, _, _>(v_f32.view(), r_c.view())
                .fetch::<m![ChunkLen, GdnPair], m![Dv % 8]>()
                .collect::<m![ChunkLen, GdnPair], m![Dv % 8]>()
                .vector_init()
                .vector_zip::<GdnPair, m![ChunkLen], m![ChunkLen, Dv % 8 / 4], m![Dv % 4]>(
                    FpBinaryOp::SubF,
                )
                .vector_final()
                .commit_trim::<m![Dv % 8]>()
                .commit();
            let u_c: ChunkValDm<bf16, K, G, Dv, ChunkLen, Chips> = device
                .main
                .begin(diff.view())
                .fetch::<m![ChunkLen], m![Dv % 8]>()
                .collect::<m![ChunkLen], m![Dv % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![ChunkLen, Dv % 8 / 4], m![Dv % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &beta_vrf)
                .vector_widen_concat::<m![ChunkLen], m![Dv % 8]>()
                .vector_final()
                .cast::<bf16, m![Dv % 8 # 16]>()
                .commit_trim::<m![Dv % 8]>()
                .commit();

            let u_t: ChunkValT<K, G, Dv, ChunkLen, Chips> = device
                .main
                .begin(u_c.view())
                .fetch::<m![ChunkLen], m![Dv % 8 # 16]>()
                .collect::<m![ChunkLen], m![Dv % 8 # 16]>()
                .transpose::<m![ChunkLen / 4, Dv % 8], m![ChunkLen % 4 # 16]>()
                .commit_trim::<m![ChunkLen % 4]>()
                .commit();
            let k_t: ChunkKeyT<K, G, Dk, Dv, ChunkLen, Chips> = device
                .main
                .begin(k_c.view())
                .fetch::<m![Dk / 8, ChunkLen], m![Dk % 8 # 16]>()
                .collect::<m![Dk / 8, ChunkLen], m![Dk % 8 # 16]>()
                .transpose::<m![Dk / 8, ChunkLen / 4, Dk % 8], m![ChunkLen % 4 # 16]>()
                .commit_trim::<m![ChunkLen % 4]>()
                .commit();
            let u_trf: TrfTensor<bf16, Chips, Cl<K>, Sl<K, G, Dv>, m![Dv % 8], m![ChunkLen]> =
                device
                    .sub
                    .begin(u_t.view())
                    .fetch::<m![Dv % 8, ChunkLen / 16], m![ChunkLen % 16]>()
                    .collect::<m![Dv % 8, ChunkLen / 16], m![ChunkLen % 16]>()
                    .to_trf();

            let delta_s: StateDm<K, G, Dk, Dv, Chips> = device
                .main
                .begin(k_t.view())
                .fetch::<m![Dk, ChunkLen / 16], m![ChunkLen % 16]>()
                .collect::<m![Dk, ChunkLen / 16], m![ChunkLen % 16]>()
                .contract_outer::<m![Dk, ChunkLen / 32], m![ChunkLen % 32], _, _, _>(&u_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Dk]>()
                .contract_lane::<m![Dk], m![Dv % 8]>(LaneMode::Interleaved)
                .commit_trim::<m![Dv % 8]>()
                .commit();

            let decayed: StateDm<K, G, Dk, Dv, Chips> = device
                .main
                .begin(s_dm.view())
                .fetch::<m![Dk], m![Dv % 8]>()
                .collect::<m![Dk], m![Dv % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Dk, Dv % 8 / 4], m![Dv % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &decay_vrf)
                .vector_widen_concat::<m![Dk], m![Dv % 8]>()
                .vector_final()
                .commit_trim::<m![Dv % 8]>()
                .commit();
            device
                .main
                .begin_interleaved::<GdnPair, _, _, _, _, _>(decayed.view(), delta_s.view())
                .fetch::<m![Dk, GdnPair], m![Dv % 8]>()
                .collect::<m![Dk, GdnPair], m![Dv % 8]>()
                .vector_init()
                .vector_zip::<GdnPair, m![Dk], m![Dk, Dv % 8 / 4], m![Dv % 4]>(FpBinaryOp::AddF)
                .vector_final()
                .commit_trim::<m![Dv % 8]>()
                .commit_view(s_dm.view_mut());

            let s_next_bf16: DmTensor<bf16, Chips, Cl<K>, Sl<K, G, Dv>, m![Dk, Dv % 8]> = device
                .main
                .begin(s_dm.view())
                .fetch::<m![Dk], m![Dv % 8]>()
                .collect::<m![Dk], m![Dv % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![Dv % 8 # 16]>()
                .commit_trim::<m![Dv % 8]>()
                .commit();
            let s_next_t: StateT<K, G, Dk, Dv, Chips> = device
                .main
                .begin(s_next_bf16.view())
                .fetch::<m![Dk], m![Dv % 8 # 16]>()
                .collect::<m![Dk], m![Dv % 8 # 16]>()
                .transpose::<m![Dk / 4, Dv % 8], m![Dk % 4 # 16]>()
                .commit_trim::<m![Dk % 4]>()
                .commit();
            let s_next_trf: TrfTensor<bf16, Chips, Cl<K>, Sl<K, G, Dv>, m![Dv % 8], m![Dk]> =
                device
                    .sub
                    .begin(s_next_t.view())
                    .fetch::<m![Dv % 8, Dk / 16], m![Dk % 16]>()
                    .collect::<m![Dv % 8, Dk / 16], m![Dk % 16]>()
                    .to_trf();
            let o_c: ChunkValDm<bf16, K, G, Dv, ChunkLen, Chips> = device
                .main
                .begin(q_c.view())
                .fetch::<m![ChunkLen, Dk / 16], m![Dk % 16]>()
                .collect::<m![ChunkLen, Dk / 16], m![Dk % 16]>()
                .contract_outer::<m![ChunkLen, Dk / 32], m![Dk % 32], _, _, _>(&s_next_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![ChunkLen]>()
                .contract_lane::<m![ChunkLen], m![Dv % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![Dv % 8 # 16]>()
                .commit_trim::<m![Dv % 8]>()
                .commit();
            let mut o_burst: ChunkBurstDm<K, G, Dv, ChunkLen, Chips> = DmTensor::new();
            o_c.view().to_dm_view(&mut device.tdma, o_burst.view_mut());
            o_burst.view().to_hbm_view(
                &mut device.tdma,
                unsafe {
                    out.view_mut()
                        .reshape::<Chips, m![Chunks, ChunkLen, K, G, Dv]>()
                }
                .tile::<m![Chunks], 1, m![Chunks = 1 #{!} Chunks, ChunkLen, K, G, Dv]>(c),
            );
        }

        s_dm.view().to_hbm_view(&mut device.tdma, state.view_mut());
        out
    }
}

impl<
    R: AxisName,
    KeyW: AxisName,
    ValW: AxisName,
    K: AxisName,
    G: AxisName,
    Dk: AxisName,
    Dv: AxisName,
    Chunks: AxisName,
    ChunkLen: AxisName,
    Chips: M,
    const GROUPS: usize,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![R, KeyW]>,
            &HbmTensor<bf16, Chips, m![R, KeyW]>,
            &HbmTensor<bf16, Chips, m![R, ValW]>,
            &GdnGates<Chunks, K, G, Chips>,
        ),
        (),
        &mut GdnState<K, G, Dk, Dv, Chips>,
    > for ChunkWy<K, G, Dk, Dv, Chunks, ChunkLen, ValWidth<K, G, Dv>, GROUPS>
{
    type Output = HbmTensor<bf16, Chips, m![R, ValW]>;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        state: &mut GdnState<K, G, Dk, Dv, Chips>,
        input: (
            &HbmTensor<bf16, Chips, m![R, KeyW]>,
            &HbmTensor<bf16, Chips, m![R, KeyW]>,
            &HbmTensor<bf16, Chips, m![R, ValW]>,
            &GdnGates<Chunks, K, G, Chips>,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            Method::<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>,
            state,
            input,
        )
    }
}

impl<
    'env_ref,
    EnvRef: ?Sized,
    R: AxisName,
    KeyW: AxisName,
    ValW: AxisName,
    K: AxisName,
    G: AxisName,
    Dk: AxisName,
    Dv: AxisName,
    Chunks: AxisName,
    ChunkLen: AxisName,
    Chips: M,
    const GROUPS: usize,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![R, KeyW]>,
            &HbmTensor<bf16, Chips, m![R, KeyW]>,
            &HbmTensor<bf16, Chips, m![R, ValW]>,
            &GdnGates<Chunks, K, G, Chips>,
        ),
        &'env_ref EnvRef,
        &mut GdnState<K, G, Dk, Dv, Chips>,
    > for ChunkWy<K, G, Dk, Dv, Chunks, ChunkLen, ValWidth<K, G, Dv>, GROUPS>
{
    type Output = HbmTensor<bf16, Chips, m![R, ValW]>;

    fn forward(
        &self,
        device: &mut Device,
        _: &'env_ref EnvRef,
        state: &mut GdnState<K, G, Dk, Dv, Chips>,
        input: (
            &HbmTensor<bf16, Chips, m![R, KeyW]>,
            &HbmTensor<bf16, Chips, m![R, KeyW]>,
            &HbmTensor<bf16, Chips, m![R, ValW]>,
            &GdnGates<Chunks, K, G, Chips>,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            Method::<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>,
            state,
            input,
        )
    }
}

#[derive(Clone, Debug)]
struct QkvzSlots<G>(PhantomData<G>);

impl<G: AxisName> AxisName for QkvzSlots<G> {
    const NAME: Ident = Ident::new("GdnQkvzSlots");
    const SIZE: usize = 2 + 2 * G::SIZE;
}

/// Fused chunkwise gated-delta recurrence consuming a single packed `[R, (2 + 2*G) * K * D]`
/// projection with in-chunk `SiLU(q, k, v)`, broadcast `Q/K`, carried state transpose, and fused
/// `SiLU(z) * out` epilogue.
impl<
    R: AxisName,
    QkvzW: AxisName,
    ValW: AxisName,
    K: AxisName,
    G: AxisName,
    Dk: AxisName,
    Dv: AxisName,
    Chunks: AxisName,
    ChunkLen: AxisName,
    Chips: M,
    const GROUPS: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![R, QkvzW]>,
            &GdnGates<Chunks, K, G, Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut GdnState<K, G, Dk, Dv, Chips>,
    > for ChunkWy<K, G, Dk, Dv, Chunks, ChunkLen, ValW, GROUPS>
{
    type Output = HbmTensor<bf16, Chips, m![R, ValW]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut GdnState<K, G, Dk, Dv, Chips>,
        (qkvz_in, gates): (
            &HbmTensor<bf16, Chips, m![R, QkvzW]>,
            &GdnGates<Chunks, K, G, Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(matches!(CONTEXT, Context::Main), "ChunkWy executes on Main");
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "ChunkWy requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "ChunkWy requires Quant::Inherit or Quant::Bf16"
            );
        }
        self.run_chunks(device, state, qkvz_in, gates, Chunks::SIZE)
    }
}

type Hk<K> = Symbol<HalfKeys<K>>;
type Gp<K> = Symbol<GroupPad<K>>;
type Slots<G> = Symbol<QkvzSlots<G>>;
type Cl<K> = m![K / ({ Hk<K> })];
type Sl<K, Dv> = m![K % ({ Hk<K> }), { Gp<K> }, Dv / 8];
type KeyShardSl<K, ChunkLen> = m![K % ({ Hk<K> }), ChunkLen];
type ChunkKeyShardDm<K, Dk, ChunkLen, Chips> =
    DmTensor<bf16, Chips, Cl<K>, KeyShardSl<K, ChunkLen>, m![Dk]>;
type ChunkBurstDm<K, Dv, ChunkLen, Chips> = DmTensor<
    bf16,
    Chips,
    Cl<K>,
    m![K % ({ Hk<K> }), { Gp<K> }, ChunkLen % 16],
    m![ChunkLen / 16, Dv],
>;
type GatesAllDm<Chunks, K, Dv, Chips> = DmTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![Chunks, 1 # 8]>;

impl<
    K: AxisName,
    G: AxisName,
    Dk: AxisName,
    Dv: AxisName,
    Chunks: AxisName,
    ChunkLen: AxisName,
    ValW: AxisName,
    const GROUPS: usize,
> ChunkWy<K, G, Dk, Dv, Chunks, ChunkLen, ValW, GROUPS>
{
    fn run_chunks<R: AxisName, QkvzW: AxisName, Chips: M>(
        &self,
        device: &mut Device,
        state: &mut GdnState<K, G, Dk, Dv, Chips>,
        qkvz_in: &HbmTensor<bf16, Chips, m![R, QkvzW]>,
        gates: &GdnGates<Chunks, K, G, Chips>,
        live_chunks: usize,
    ) -> HbmTensor<bf16, Chips, m![R, ValW]> {
        const {
            assert!(R::SIZE == Chunks::SIZE * ChunkLen::SIZE);
            assert!(QkvzW::SIZE == QkvzSlots::<G>::SIZE * K::SIZE * Dk::SIZE);
            assert!(ValW::SIZE == K::SIZE * G::SIZE * Dv::SIZE);
        }
        let mut decay_all: GatesAllDm<Chunks, K, Dv, Chips> = DmTensor::new();
        let mut beta_all: GatesAllDm<Chunks, K, Dv, Chips> = DmTensor::new();
        gates.decay.view().to_dm_view(
            &mut device.tdma,
            unsafe {
                decay_all
                    .view_mut()
                    .slice_tile::<m![{ Gp<K> }], { GROUPS }, m![
                        K % ({ Hk<K> }),
                        { Gp<K> } = { GROUPS } #{!} ({ Gp<K> }),
                        Dv / 8
                    ]>(0)
                    .reshape::<Chips, Cl<K>, m![K % ({ Hk<K> }), G #{!} ({ Gp<K> }), Dv / 8], m![Chunks, 1 # 8]>()
            },
        );
        gates.beta.view().to_dm_view(
            &mut device.tdma,
            unsafe {
                beta_all
                    .view_mut()
                    .slice_tile::<m![{ Gp<K> }], { GROUPS }, m![
                        K % ({ Hk<K> }),
                        { Gp<K> } = { GROUPS } #{!} ({ Gp<K> }),
                        Dv / 8
                    ]>(0)
                    .reshape::<Chips, Cl<K>, m![K % ({ Hk<K> }), G #{!} ({ Gp<K> }), Dv / 8], m![Chunks, 1 # 8]>()
            },
        );
        let qk_chunks = unsafe {
            qkvz_in
                .view()
                .reshape::<Chips, m![Chunks, ChunkLen, { Slots<G> }, K, Dk]>()
        };
        let vz_chunks = unsafe {
            qkvz_in
                .view()
                .reshape::<Chips, m![Chunks, ChunkLen, { Slots<G> }, K, Dv]>()
        };
        let mut out = HbmTensor::<bf16, Chips, m![R, ValW]>::new();
        self.run_core(
            device,
            state,
            &decay_all,
            &beta_all,
            live_chunks,
            |device, c| {
                let q_shard: ChunkKeyShardDm<K, Dk, ChunkLen, Chips> = qk_chunks
                    .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, ChunkLen, { Slots<G> }, K, Dk]>(c)
                    .tile::<m![{ Slots<G> }], 1, m![
                        Chunks = 1 # Chunks,
                        ChunkLen,
                        { Slots<G> } = 1 # ({ Slots<G> }),
                        K,
                        Dk
                    ]>(0)
                    .to_dm(&mut device.tdma);
                let k_shard: ChunkKeyShardDm<K, Dk, ChunkLen, Chips> = qk_chunks
                    .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, ChunkLen, { Slots<G> }, K, Dk]>(c)
                    .tile::<m![{ Slots<G> }], 1, m![
                        Chunks = 1 # Chunks,
                        ChunkLen,
                        { Slots<G> } = 1 # ({ Slots<G> }),
                        K,
                        Dk
                    ]>(1)
                    .to_dm(&mut device.tdma);
                let mut v_burst: ChunkBurstDm<K, Dv, ChunkLen, Chips> = DmTensor::new();
                let mut z_burst: ChunkBurstDm<K, Dv, ChunkLen, Chips> = DmTensor::new();
                unsafe {
                    vz_chunks
                        .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, ChunkLen, { Slots<G> }, K, Dv]>(
                            c,
                        )
                        .tile::<m![{ Slots<G> }], { GROUPS }, m![
                            Chunks = 1 # Chunks,
                            ChunkLen,
                            { Slots<G> } = { GROUPS } # ({ Slots<G> }),
                            K,
                            Dv
                        ]>(2)
                        .reshape::<Chips, m![Chunks = 1 # Chunks, ChunkLen, G # ({ Slots<G> }), K, Dv]>(
                        )
                }
                .to_dm_view(
                    &mut device.tdma,
                    unsafe {
                        v_burst
                            .view_mut()
                            .slice_tile::<m![{ Gp<K> }], { GROUPS }, m![
                                K % ({ Hk<K> }),
                                { Gp<K> } = { GROUPS } #{!} ({ Gp<K> }),
                                ChunkLen % 16
                            ]>(0)
                            .reshape::<Chips, Cl<K>, m![
                                K % ({ Hk<K> }),
                                G #{!} ({ Gp<K> }),
                                ChunkLen % 16
                            ], m![ChunkLen / 16, Dv]>()
                    },
                );
                unsafe {
                    vz_chunks
                        .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, ChunkLen, { Slots<G> }, K, Dv]>(
                            c,
                        )
                        .tile::<m![{ Slots<G> }], { GROUPS }, m![
                            Chunks = 1 # Chunks,
                            ChunkLen,
                            { Slots<G> } = { GROUPS } # ({ Slots<G> }),
                            K,
                            Dv
                        ]>(2 + G::SIZE)
                        .reshape::<Chips, m![Chunks = 1 # Chunks, ChunkLen, G # ({ Slots<G> }), K, Dv]>(
                        )
                }
                .to_dm_view(
                    &mut device.tdma,
                    unsafe {
                        z_burst
                            .view_mut()
                            .slice_tile::<m![{ Gp<K> }], { GROUPS }, m![
                                K % ({ Hk<K> }),
                                { Gp<K> } = { GROUPS } #{!} ({ Gp<K> }),
                                ChunkLen % 16
                            ]>(0)
                            .reshape::<Chips, Cl<K>, m![
                                K % ({ Hk<K> }),
                                G #{!} ({ Gp<K> }),
                                ChunkLen % 16
                            ], m![ChunkLen / 16, Dv]>()
                    },
                );
                (q_shard, k_shard, v_burst, z_burst)
            },
            |device, c, o_burst| {
                unsafe {
                    o_burst
                        .view()
                        .slice_tile::<m![{ Gp<K> }], { GROUPS }, m![
                            K % ({ Hk<K> }),
                            { Gp<K> } = { GROUPS } # ({ Gp<K> }),
                            ChunkLen % 16
                        ]>(0)
                        .reshape::<Chips, Cl<K>, m![
                            K % ({ Hk<K> }),
                            G # ({ Gp<K> }),
                            ChunkLen % 16
                        ], m![ChunkLen / 16, Dv]>()
                }
                .to_hbm_view(
                    &mut device.tdma,
                    unsafe {
                        out.view_mut()
                            .reshape::<Chips, m![Chunks, ChunkLen, K, G, Dv]>()
                    }
                    .tile::<m![Chunks], 1, m![Chunks = 1 #{!} Chunks, ChunkLen, K, G, Dv]>(c),
                );
            },
        );
        out
    }

    fn run_core<Chips: M>(
        &self,
        device: &mut Device,
        state: &mut GdnState<K, G, Dk, Dv, Chips>,
        decay_all: &GatesAllDm<Chunks, K, Dv, Chips>,
        beta_all: &GatesAllDm<Chunks, K, Dv, Chips>,
        live_chunks: usize,
        mut load_chunk: impl FnMut(
            &mut Device,
            usize,
        ) -> (
            ChunkKeyShardDm<K, Dk, ChunkLen, Chips>,
            ChunkKeyShardDm<K, Dk, ChunkLen, Chips>,
            ChunkBurstDm<K, Dv, ChunkLen, Chips>,
            ChunkBurstDm<K, Dv, ChunkLen, Chips>,
        ),
        mut store_output: impl FnMut(&mut Device, usize, &ChunkBurstDm<K, Dv, ChunkLen, Chips>),
    ) {
        type StateDm<K, Dk, Dv, Chips> = DmTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![Dk, Dv % 8]>;
        type StateT<K, Dk, Dv, Chips> = DmTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![Dv % 8, Dk]>;
        type ChunkKeyDm<K, Dk, Dv, ChunkLen, Chips> =
            DmTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![ChunkLen, Dk]>;
        type ChunkKeyT<K, Dk, Dv, ChunkLen, Chips> =
            DmTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![Dk, ChunkLen]>;
        type ChunkValDm<D, K, Dv, ChunkLen, Chips> =
            DmTensor<D, Chips, Cl<K>, Sl<K, Dv>, m![ChunkLen, Dv % 8]>;
        type ChunkValT<K, Dv, ChunkLen, Chips> =
            DmTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![Dv % 8, ChunkLen]>;

        const {
            assert!(Chunks::SIZE >= 1);
            assert!(Dk::SIZE == Dv::SIZE && Dk::SIZE.is_multiple_of(32) && Dv::SIZE == 128);
            assert!(G::SIZE == GROUPS);
            assert!(G::SIZE <= GroupPad::<K>::SIZE);
            assert!(ChunkLen::SIZE == GroupPad::<K>::SIZE * (Dv::SIZE / 8));
            assert!(ChunkLen::SIZE * 8 * 4 <= crate::specialize::VRF);
        }

        let mut s_dm: StateDm<K, Dk, Dv, Chips> = DmTensor::new();
        state.view().to_dm_view(
            &mut device.tdma,
            unsafe {
                s_dm.view_mut()
                    .slice_tile::<m![{ Gp<K> }], { GROUPS }, m![
                        K % ({ Hk<K> }),
                        { Gp<K> } = { GROUPS } #{!} ({ Gp<K> }),
                        Dv / 8
                    ]>(0)
                    .reshape::<Chips, Cl<K>, m![K % ({ Hk<K> }), G #{!} ({ Gp<K> }), Dv / 8], m![Dk, Dv % 8]>()
            },
        );

        let state_to_t =
            |device: &mut Device, s_cur: &StateDm<K, Dk, Dv, Chips>| -> StateT<K, Dk, Dv, Chips> {
                let s_bf16: DmTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![Dk, Dv % 8]> = device
                    .main
                    .begin(s_cur.view())
                    .fetch::<m![Dk], m![Dv % 8]>()
                    .collect::<m![Dk], m![Dv % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .cast::<bf16, m![Dv % 8 # 16]>()
                    .commit_trim::<m![Dv % 8]>()
                    .commit();
                device
                    .main
                    .begin(s_bf16.view())
                    .fetch::<m![Dk], m![Dv % 8 # 16]>()
                    .collect::<m![Dk], m![Dv % 8 # 16]>()
                    .transpose::<m![Dk / 4, Dv % 8], m![Dk % 4 # 16]>()
                    .commit_trim::<m![Dk % 4]>()
                    .commit()
            };

        let silu_key = |device: &mut Device,
                        shard: &ChunkKeyShardDm<K, Dk, ChunkLen, Chips>|
         -> ChunkKeyShardDm<K, Dk, ChunkLen, Chips> {
            device
                .main
                .begin(shard.view())
                .fetch::<m![Dk / 8], m![Dk % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Dk / 8], m![Dk % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Dk / 4], m![Dk % 4]>()
                .vector_silu()
                .vector_widen_concat::<m![Dk / 8], m![Dk % 8]>()
                .vector_final()
                .cast::<bf16, m![Dk % 8 # 16]>()
                .commit_trim::<m![Dk % 8]>()
                .commit()
        };

        let bcast_key = |device: &mut Device,
                         silu_shard: &ChunkKeyShardDm<K, Dk, ChunkLen, Chips>|
         -> ChunkKeyDm<K, Dk, Dv, ChunkLen, Chips> {
            device
                .sub
                .begin(silu_shard.view())
                .fetch::<m![Dk / 16], m![Dk % 16]>()
                .switch::<Sl<K, Dv>, m![ChunkLen, Dk / 16]>(SwitchConfig::Broadcast01 {
                    slice1: ChunkLen::SIZE,
                    slice0: 1,
                    time0: Dk::SIZE / 16,
                })
                .collect::<m![ChunkLen, Dk / 16], m![Dk % 16]>()
                .commit_trim::<m![Dk % 16]>()
                .commit()
        };

        let mut s_t = state_to_t(device, &s_dm);
        let mut s_trf: TrfTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![Dv % 8], m![Dk]> = device
            .sub
            .begin(s_t.view())
            .fetch::<m![Dv % 8, Dk / 16], m![Dk % 16]>()
            .collect::<m![Dv % 8, Dk / 16], m![Dk % 16]>()
            .to_trf();
        let (mut q_single, mut k_single, mut v_burst, mut z_burst) = load_chunk(device, 0);
        let update_state =
            |device: &mut Device,
             k_c: &ChunkKeyDm<K, Dk, Dv, ChunkLen, Chips>,
             v_burst: &ChunkBurstDm<K, Dv, ChunkLen, Chips>,
             r_c: &ChunkValDm<f32, K, Dv, ChunkLen, Chips>,
             decay_vrf: &VrfTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![1 # 8]>,
             beta_vrf: &VrfTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![1 # 8]>,
             s_dm: &mut StateDm<K, Dk, Dv, Chips>,
             s_t: &mut StateT<K, Dk, Dv, Chips>|
             -> TrfTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![Dv % 8], m![Dk]> {
                let v_f32: ChunkValDm<f32, K, Dv, ChunkLen, Chips> = device
                    .main
                    .begin(v_burst.view())
                    .fetch::<m![Dv / 8, ChunkLen / 16], m![Dv % 8]>()
                    .fetch_cast::<f32>()
                    .switch::<Sl<K, Dv>, m![ChunkLen]>(SwitchConfig::InterTranspose {
                        slice1: 16,
                        slice0: 1,
                        time0: ChunkLen::SIZE / 16,
                    })
                    .collect::<m![ChunkLen], m![Dv % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![ChunkLen, Dv % 8 / 4], m![Dv % 4]>()
                    .vector_silu()
                    .vector_widen_concat::<m![ChunkLen], m![Dv % 8]>()
                    .vector_final()
                    .commit_trim::<m![Dv % 8]>()
                    .commit();
                let u_c: ChunkValDm<bf16, K, Dv, ChunkLen, Chips> = device
                    .main
                    .begin_interleaved::<GdnPair, _, _, _, _, _>(v_f32.view(), r_c.view())
                    .fetch::<m![ChunkLen, GdnPair], m![Dv % 8]>()
                    .collect::<m![ChunkLen, GdnPair], m![Dv % 8]>()
                    .vector_init()
                    .vector_intra_slice_unzip::<GdnPair, m![ChunkLen]>()
                    .vector_narrow_split::<m![ChunkLen, Dv % 8 / 4], m![Dv % 4]>()
                    .vector_fp_zip(FpBinaryOp::SubF)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), beta_vrf)
                    .vector_widen_concat::<m![ChunkLen], m![Dv % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Dv % 8 # 16]>()
                    .commit_trim::<m![Dv % 8]>()
                    .commit();

                let u_t: ChunkValT<K, Dv, ChunkLen, Chips> = device
                    .main
                    .begin(u_c.view())
                    .fetch::<m![ChunkLen], m![Dv % 8 # 16]>()
                    .collect::<m![ChunkLen], m![Dv % 8 # 16]>()
                    .transpose::<m![ChunkLen / 4, Dv % 8], m![ChunkLen % 4 # 16]>()
                    .commit_trim::<m![ChunkLen % 4]>()
                    .commit();
                let u_trf: TrfTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![Dv % 8], m![ChunkLen]> =
                    device
                        .sub
                        .begin(u_t.view())
                        .fetch::<m![Dv % 8, ChunkLen / 16], m![ChunkLen % 16]>()
                        .collect::<m![Dv % 8, ChunkLen / 16], m![ChunkLen % 16]>()
                        .to_trf();
                let k_t: ChunkKeyT<K, Dk, Dv, ChunkLen, Chips> = device
                    .main
                    .begin(k_c.view())
                    .fetch::<m![Dk / 8, ChunkLen], m![Dk % 8 # 16]>()
                    .collect::<m![Dk / 8, ChunkLen], m![Dk % 8 # 16]>()
                    .transpose::<m![Dk / 8, ChunkLen / 4, Dk % 8], m![ChunkLen % 4 # 16]>()
                    .commit_trim::<m![ChunkLen % 4]>()
                    .commit();

                let delta_s: StateDm<K, Dk, Dv, Chips> = device
                    .main
                    .begin(k_t.view())
                    .fetch::<m![Dk, ChunkLen / 16], m![ChunkLen % 16]>()
                    .collect::<m![Dk, ChunkLen / 16], m![ChunkLen % 16]>()
                    .contract_outer::<m![Dk, ChunkLen / 32], m![ChunkLen % 32], _, _, _>(&u_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Dk]>()
                    .contract_lane::<m![Dk], m![Dv % 8]>(LaneMode::Interleaved)
                    .commit_trim::<m![Dv % 8]>()
                    .commit();
                let delta_vrf: VrfTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![Dk, Dv % 8]> = device
                    .sub
                    .begin(delta_s.view())
                    .fetch::<m![Dk], m![Dv % 8]>()
                    .collect::<m![Dk], m![Dv % 8]>()
                    .to_vrf();
                let next_s: StateDm<K, Dk, Dv, Chips> = device
                    .main
                    .begin(s_dm.view())
                    .fetch::<m![Dk], m![Dv % 8]>()
                    .collect::<m![Dk], m![Dv % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Dk, Dv % 8 / 4], m![Dv % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), decay_vrf)
                    .vector_fp_binary(FpBinaryOp::AddF, &delta_vrf)
                    .vector_widen_concat::<m![Dk], m![Dv % 8]>()
                    .vector_final()
                    .commit_trim::<m![Dv % 8]>()
                    .commit();
                *s_dm = next_s;

                *s_t = state_to_t(device, s_dm);
                device
                    .sub
                    .begin(s_t.view())
                    .fetch::<m![Dv % 8, Dk / 16], m![Dk % 16]>()
                    .collect::<m![Dv % 8, Dk / 16], m![Dk % 16]>()
                    .to_trf()
            };

        let mut emit_output = |device: &mut Device,
                               c: usize,
                               q_c: &ChunkKeyDm<K, Dk, Dv, ChunkLen, Chips>,
                               z_burst: &ChunkBurstDm<K, Dv, ChunkLen, Chips>,
                               s_next_trf: &TrfTensor<
            bf16,
            Chips,
            Cl<K>,
            Sl<K, Dv>,
            m![Dv % 8],
            m![Dk],
        >| {
            let z_silu_dm: ChunkValDm<f32, K, Dv, ChunkLen, Chips> = device
                .main
                .begin(z_burst.view())
                .fetch::<m![Dv / 8, ChunkLen / 16], m![Dv % 8]>()
                .fetch_cast::<f32>()
                .switch::<Sl<K, Dv>, m![ChunkLen]>(SwitchConfig::InterTranspose {
                    slice1: 16,
                    slice0: 1,
                    time0: ChunkLen::SIZE / 16,
                })
                .collect::<m![ChunkLen], m![Dv % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![ChunkLen, Dv % 8 / 4], m![Dv % 4]>()
                .vector_silu()
                .vector_widen_concat::<m![ChunkLen], m![Dv % 8]>()
                .vector_final()
                .commit_trim::<m![Dv % 8]>()
                .commit();
            let z_silu_vrf: VrfTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![ChunkLen, Dv % 8]> = device
                .sub
                .begin(z_silu_dm.view())
                .fetch::<m![ChunkLen], m![Dv % 8]>()
                .collect::<m![ChunkLen], m![Dv % 8]>()
                .to_vrf();
            let o_f32: ChunkValDm<f32, K, Dv, ChunkLen, Chips> = device
                .main
                .begin(q_c.view())
                .fetch::<m![ChunkLen, Dk / 16], m![Dk % 16]>()
                .collect::<m![ChunkLen, Dk / 16], m![Dk % 16]>()
                .contract_outer::<m![ChunkLen, Dk / 32], m![Dk % 32], _, _, _>(s_next_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![ChunkLen]>()
                .contract_lane::<m![ChunkLen], m![Dv % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![ChunkLen, Dv % 8 / 4], m![Dv % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &z_silu_vrf)
                .vector_widen_concat::<m![ChunkLen], m![Dv % 8]>()
                .vector_final()
                .commit_trim::<m![Dv % 8]>()
                .commit();
            let o_burst: ChunkBurstDm<K, Dv, ChunkLen, Chips> = device
                .main
                .begin(o_f32.view())
                .fetch::<m![ChunkLen / 16, ChunkLen % 16], m![Dv % 8]>()
                .switch::<m![K % ({ Hk<K> }), { Gp<K> }, ChunkLen % 16], m![ChunkLen / 16, Dv / 8]>(
                    SwitchConfig::InterTranspose {
                        slice1: 16,
                        slice0: 1,
                        time0: 1,
                    },
                )
                .collect::<m![ChunkLen / 16, Dv / 8], m![Dv % 8]>()
                .cast::<bf16, m![Dv % 8 # 16]>()
                .commit_trim::<m![Dv % 8]>()
                .commit();
            store_output(device, c, &o_burst);
        };

        let chunk_prologue =
            |device: &mut Device,
             c: usize,
             q_shard: &ChunkKeyShardDm<K, Dk, ChunkLen, Chips>,
             k_shard: &ChunkKeyShardDm<K, Dk, ChunkLen, Chips>,
             s_trf: &TrfTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![Dv % 8], m![Dk]>|
             -> (
                ChunkKeyDm<K, Dk, Dv, ChunkLen, Chips>,
                ChunkKeyDm<K, Dk, Dv, ChunkLen, Chips>,
                ChunkValDm<f32, K, Dv, ChunkLen, Chips>,
                VrfTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![1 # 8]>,
                VrfTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![1 # 8]>,
            ) {
                let k_silu = silu_key(device, k_shard);
                let k_c = bcast_key(device, &k_silu);
                let q_silu = silu_key(device, q_shard);
                let decay_vrf: VrfTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![1 # 8]> = device
                    .sub
                    .begin(
                        decay_all
                            .view()
                            .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, 1 # 8]>(c),
                    )
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let beta_vrf: VrfTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![1 # 8]> = device
                    .sub
                    .begin(
                        beta_all
                            .view()
                            .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, 1 # 8]>(c),
                    )
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let r_c: ChunkValDm<f32, K, Dv, ChunkLen, Chips> = device
                    .main
                    .begin(k_c.view())
                    .fetch::<m![ChunkLen, Dk / 16], m![Dk % 16]>()
                    .collect::<m![ChunkLen, Dk / 16], m![Dk % 16]>()
                    .contract_outer::<m![ChunkLen, Dk / 32], m![Dk % 32], _, _, _>(s_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![ChunkLen]>()
                    .contract_lane::<m![ChunkLen], m![Dv % 8]>(LaneMode::Interleaved)
                    .commit_trim::<m![Dv % 8]>()
                    .commit();
                let q_c = bcast_key(device, &q_silu);
                (q_c, k_c, r_c, decay_vrf, beta_vrf)
            };

        for c in 0..live_chunks - 1 {
            let (q_c, k_c, r_c, decay_vrf, beta_vrf) =
                chunk_prologue(device, c, &q_single, &k_single, &s_trf);
            let s_next_trf = update_state(
                device, &k_c, &v_burst, &r_c, &decay_vrf, &beta_vrf, &mut s_dm, &mut s_t,
            );
            let (nq, nk, nv, nz) = load_chunk(device, c + 1);
            emit_output(device, c, &q_c, &z_burst, &s_next_trf);
            s_trf = s_next_trf;
            q_single = nq;
            k_single = nk;
            v_burst = nv;
            z_burst = nz;
        }
        let last = live_chunks - 1;
        let (q_c, k_c, r_c, decay_vrf, beta_vrf) =
            chunk_prologue(device, last, &q_single, &k_single, &s_trf);
        let s_next_trf = update_state(
            device, &k_c, &v_burst, &r_c, &decay_vrf, &beta_vrf, &mut s_dm, &mut s_t,
        );
        // SAFETY: first `G` of `Gp` slice slots match `G # Gp` with identical stride.
        unsafe {
            s_dm.view()
                .slice_tile::<m![{ Gp<K> }], { GROUPS }, m![
                    K % ({ Hk<K> }),
                    { Gp<K> } = { GROUPS } # ({ Gp<K> }),
                    Dv / 8
                ]>(0)
                .reshape::<Chips, Cl<K>, m![K % ({ Hk<K> }), G # ({ Gp<K> }), Dv / 8], m![Dk, Dv % 8]>()
        }
        .to_hbm_view(&mut device.tdma, state.view_mut());
        emit_output(device, last, &q_c, &z_burst, &s_next_trf);
    }
}

impl<
    R: AxisName,
    QkvzW: AxisName,
    ValW: AxisName,
    K: AxisName,
    G: AxisName,
    Dk: AxisName,
    Dv: AxisName,
    Chunks: AxisName,
    ChunkLen: AxisName,
    Chips: M,
    const GROUPS: usize,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![R, QkvzW]>,
            &GdnGates<Chunks, K, G, Chips>,
        ),
        (),
        &mut GdnState<K, G, Dk, Dv, Chips>,
    > for ChunkWy<K, G, Dk, Dv, Chunks, ChunkLen, ValW, GROUPS>
{
    type Output = HbmTensor<bf16, Chips, m![R, ValW]>;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        state: &mut GdnState<K, G, Dk, Dv, Chips>,
        input: (
            &HbmTensor<bf16, Chips, m![R, QkvzW]>,
            &GdnGates<Chunks, K, G, Chips>,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            Method::<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>,
            state,
            input,
        )
    }
}

impl<
    'env_ref,
    EnvRef: ?Sized,
    R: AxisName,
    QkvzW: AxisName,
    ValW: AxisName,
    K: AxisName,
    G: AxisName,
    Dk: AxisName,
    Dv: AxisName,
    Chunks: AxisName,
    ChunkLen: AxisName,
    Chips: M,
    const GROUPS: usize,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![R, QkvzW]>,
            &GdnGates<Chunks, K, G, Chips>,
        ),
        &'env_ref EnvRef,
        &mut GdnState<K, G, Dk, Dv, Chips>,
    > for ChunkWy<K, G, Dk, Dv, Chunks, ChunkLen, ValW, GROUPS>
{
    type Output = HbmTensor<bf16, Chips, m![R, ValW]>;

    fn forward(
        &self,
        device: &mut Device,
        _: &'env_ref EnvRef,
        state: &mut GdnState<K, G, Dk, Dv, Chips>,
        input: (
            &HbmTensor<bf16, Chips, m![R, QkvzW]>,
            &GdnGates<Chunks, K, G, Chips>,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            Method::<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>,
            state,
            input,
        )
    }
}

/// Validates execution context for gated-delta recurrence on `Main` or `Sub`.
pub const fn context(context: Context) -> Context {
    assert!(
        matches!(context, Context::Main | Context::Sub),
        "gated-delta executes on Main or Sub"
    );
    context
}

#[derive(Clone, Debug)]
struct SmallPad<R>(PhantomData<R>);

impl<R: AxisName> AxisName for SmallPad<R> {
    const NAME: Ident = Ident::new("SmallPad");
    const SIZE: usize = 4 * R::SIZE;
}

#[derive(Clone, Debug)]
struct SmallBurstTake<R>(PhantomData<R>);

impl<R: AxisName> AxisName for SmallBurstTake<R> {
    const NAME: Ident = Ident::new("SmallBurstTake");
    const SIZE: usize = if R::SIZE <= 8 { R::SIZE } else { 8 };
}

axes![OneChunk = 1, ChunkHalf = 2, SmallPad4 = 4];

impl<
    K: AxisName,
    G: AxisName,
    Dk: AxisName,
    Dv: AxisName,
    Chunks: AxisName,
    ChunkLen: AxisName,
    ValW: AxisName,
    R: AxisName,
    QkvzW: AxisName,
    Chips: M,
    Env: Copy,
    const GROUPS: usize,
>
    Module<
        (
            &crate::tensor::live::Small<HbmTensor<bf16, Chips, m![R, QkvzW]>>,
            &GdnGates<Chunks, K, G, Chips>,
        ),
        Env,
        &mut GdnState<K, G, Dk, Dv, Chips>,
    > for ChunkWy<K, G, Dk, Dv, Chunks, ChunkLen, ValW, GROUPS>
{
    type Output = crate::tensor::live::Small<HbmTensor<bf16, Chips, m![R, ValW]>>;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut GdnState<K, G, Dk, Dv, Chips>,
        (qkvz_in, gates): (
            &crate::tensor::live::Small<HbmTensor<bf16, Chips, m![R, QkvzW]>>,
            &GdnGates<Chunks, K, G, Chips>,
        ),
    ) -> Self::Output {
        if const { R::SIZE == ChunkLen::SIZE || ChunkLen::SIZE == 2 * R::SIZE } {
            const {
                assert!(R::SIZE / 2 <= 64 && QkvzW::SIZE.is_multiple_of(32));
            }
            // SAFETY: Chunk 0 occupies the contiguous prefix of `decay` and `beta`.
            let single_gates = GdnGates::<OneChunk, K, G, Chips> {
                decay: unsafe {
                    gates
                        .decay
                        .view()
                        .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, K, G, 1 # 8]>(0)
                        .alias()
                },
                beta: unsafe {
                    gates
                        .beta
                        .view()
                        .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, K, G, 1 # 8]>(0)
                        .alias()
                },
            };
            if const { R::SIZE == ChunkLen::SIZE } {
                // SAFETY: `R::SIZE == ChunkLen::SIZE` preserves exact contiguous row layout.
                let chunk_in: HbmTensor<bf16, Chips, m![ChunkLen, QkvzW]> =
                    unsafe { qkvz_in.0.view().alias::<Chips, m![ChunkLen, QkvzW]>() };
                let chunk_out: HbmTensor<bf16, Chips, m![ChunkLen, ValW]> =
                    ChunkWy::<K, G, Dk, Dv, OneChunk, ChunkLen, ValW, GROUPS>::new().forward(
                        device,
                        (),
                        state,
                        (&chunk_in, &single_gates),
                    );
                // SAFETY: `ChunkLen::SIZE == R::SIZE` preserves exact contiguous row layout.
                return crate::tensor::live::Small(unsafe {
                    chunk_out.view().alias::<Chips, m![R, ValW]>()
                });
            }
            let mut padded: HbmTensor<bf16, Chips, m![ChunkLen, QkvzW]> = HbmTensor::new();
            qkvz_in.0.view().to_hbm_view(
                &mut device.tdma,
                // SAFETY: `ChunkLen` is a multiple of `R`; tile 0 holds the live `R` rows.
                unsafe {
                    padded
                        .view_mut()
                        .reshape::<Chips, m![ChunkLen / R, R, QkvzW]>()
                }
                .tile::<m![ChunkLen / R], 1, m![ChunkLen / R = 1 #{!} (ChunkLen / R), R, QkvzW]>(0),
            );
            if const { ChunkLen::SIZE == 2 * R::SIZE } {
                type ZeroDm<R, QkvzW, Chips> = DmTensor<
                    bf16,
                    Chips,
                    m![R / (R / 2)],
                    m![R % (R / 2) # 64, QkvzW / (QkvzW / 4)],
                    m![QkvzW % (QkvzW / 4)],
                >;
                let src: ZeroDm<R, QkvzW, Chips> = qkvz_in.0.view().to_dm(&mut device.tdma);
                let zero_tile: ZeroDm<R, QkvzW, Chips> = device
                    .main
                    .begin(src.view())
                    .fetch::<m![QkvzW % (QkvzW / 4) / 8], m![QkvzW % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![QkvzW % (QkvzW / 4) / 8], m![QkvzW % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![QkvzW % (QkvzW / 4) / 4], m![QkvzW % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0)
                    .vector_widen_concat::<m![QkvzW % (QkvzW / 4) / 8], m![QkvzW % 8]>()
                    .vector_final()
                    .cast::<bf16, m![QkvzW % 8 # 16]>()
                    .commit_trim::<m![QkvzW % 8]>()
                    .commit();
                // SAFETY: `ChunkLen == 2 * R`, writing zeros to the second `R`-row half.
                let dst_zero = unsafe {
                    padded
                        .view_mut()
                        .reshape::<Chips, m![ChunkLen / R, R, QkvzW]>()
                }
                .tile::<m![ChunkLen / R], 1, m![ChunkLen / R = 1 #{!} (ChunkLen / R), R, QkvzW]>(1);
                zero_tile.view().to_hbm_view(&mut device.tdma, dst_zero);
            }
            let chunk_out: HbmTensor<bf16, Chips, m![ChunkLen, ValW]> =
                ChunkWy::<K, G, Dk, Dv, OneChunk, ChunkLen, ValW, GROUPS>::new().forward(
                    device,
                    (),
                    state,
                    (&padded, &single_gates),
                );
            let mut out: HbmTensor<bf16, Chips, m![R, ValW]> = HbmTensor::new();
            // SAFETY: tile 0 of `[ChunkLen / R, R, ValW]` holds the first `R` contiguous rows.
            unsafe {
                chunk_out
                    .view()
                    .reshape::<Chips, m![ChunkLen / R, R, ValW]>()
            }
            .tile::<m![ChunkLen / R], 1, m![ChunkLen / R = 1 # (ChunkLen / R), R, ValW]>(0)
            .to_hbm_view(&mut device.tdma, out.view_mut());
            return crate::tensor::live::Small(out);
        }

        type StateDm<K, Dk, Dv, Chips> = DmTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![Dk, Dv % 8]>;
        type StateT<K, Dk, Dv, Chips> = DmTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![Dv % 8, Dk]>;
        type SmallKeyDm<K, Dk, Dv, R, Chips> = DmTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![R, Dk]>;
        type SmallValDm<D, K, Dv, R, Chips> = DmTensor<D, Chips, Cl<K>, Sl<K, Dv>, m![R, Dv % 8]>;
        type Sbt<R> = Symbol<SmallBurstTake<R>>;
        type SmallBurstDm<K, Dv, R, Chips> =
            DmTensor<bf16, Chips, Cl<K>, m![K % ({ Hk<K> }), { Gp<K> }, { Sbt<R> } # 16], m![Dv]>;
        type ScalarDm<K, Dv, Chips> = DmTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![1 # 8]>;
        type Sp<R> = Symbol<SmallPad<R>>;

        assert!(R::SIZE == 8, "direct small ChunkWy expects R == 8");
        const {
            assert!(Dk::SIZE == Dv::SIZE && Dk::SIZE.is_multiple_of(32) && Dv::SIZE == 128);
            assert!(G::SIZE == GROUPS && G::SIZE <= GroupPad::<K>::SIZE);
            assert!(QkvzW::SIZE == QkvzSlots::<G>::SIZE * K::SIZE * Dk::SIZE);
            assert!(ValW::SIZE == K::SIZE * G::SIZE * Dv::SIZE);
        }

        let mut decay_dm: ScalarDm<K, Dv, Chips> = DmTensor::new();
        let mut beta_dm: ScalarDm<K, Dv, Chips> = DmTensor::new();
        gates
            .decay
            .view()
            .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, K, G, 1 # 8]>(0)
            .to_dm_view(&mut device.tdma, unsafe {
                decay_dm
                    .view_mut()
                    .slice_tile::<m![{ Gp<K> }], { GROUPS }, m![
                        K % ({ Hk<K> }),
                        { Gp<K> } = { GROUPS } #{!} ({ Gp<K> }),
                        Dv / 8
                    ]>(0)
                    .reshape::<Chips, Cl<K>, m![K % ({ Hk<K> }), G #{!} ({ Gp<K> }), Dv / 8], m![1 # 8]>()
            });
        gates
            .beta
            .view()
            .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, K, G, 1 # 8]>(0)
            .to_dm_view(&mut device.tdma, unsafe {
                beta_dm
                    .view_mut()
                    .slice_tile::<m![{ Gp<K> }], { GROUPS }, m![
                        K % ({ Hk<K> }),
                        { Gp<K> } = { GROUPS } #{!} ({ Gp<K> }),
                        Dv / 8
                    ]>(0)
                    .reshape::<Chips, Cl<K>, m![K % ({ Hk<K> }), G #{!} ({ Gp<K> }), Dv / 8], m![1 # 8]>()
            });

        // SAFETY: row-major `[R, QkvzW]` splits cleanly into `[R, Slots<G>, K, Dk]`.
        let qk_half = unsafe {
            qkvz_in
                .0
                .view()
                .reshape::<Chips, m![R, { Slots<G> }, K, Dk]>()
        };
        let vz_half = unsafe {
            qkvz_in
                .0
                .view()
                .reshape::<Chips, m![R, { Slots<G> }, K, Dv]>()
        };

        let mut q_raw: SmallKeyDm<K, Dk, Dv, R, Chips> = DmTensor::new();
        let mut k_raw: SmallKeyDm<K, Dk, Dv, R, Chips> = DmTensor::new();
        qk_half
            .tile::<m![{ Slots<G> }], 1, m![R, { Slots<G> } = 1 # ({ Slots<G> }), K, Dk]>(0)
            .to_dm_view(&mut device.tdma, q_raw.view_mut());
        qk_half
            .tile::<m![{ Slots<G> }], 1, m![R, { Slots<G> } = 1 # ({ Slots<G> }), K, Dk]>(1)
            .to_dm_view(&mut device.tdma, k_raw.view_mut());

        let mut s_dm: StateDm<K, Dk, Dv, Chips> = DmTensor::new();
        state.view().to_dm_view(&mut device.tdma, unsafe {
            s_dm.view_mut()
                .slice_tile::<m![{ Gp<K> }], { GROUPS }, m![
                    K % ({ Hk<K> }),
                    { Gp<K> } = { GROUPS } #{!} ({ Gp<K> }),
                    Dv / 8
                ]>(0)
                .reshape::<Chips, Cl<K>, m![K % ({ Hk<K> }), G #{!} ({ Gp<K> }), Dv / 8], m![Dk, Dv % 8]>()
        });

        let state_to_t =
            |device: &mut Device, s_cur: &StateDm<K, Dk, Dv, Chips>| -> StateT<K, Dk, Dv, Chips> {
                let s_bf16: DmTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![Dk, Dv % 8]> = device
                    .main
                    .begin(s_cur.view())
                    .fetch::<m![Dk], m![Dv % 8]>()
                    .collect::<m![Dk], m![Dv % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .cast::<bf16, m![Dv % 8 # 16]>()
                    .commit_trim::<m![Dv % 8]>()
                    .commit();
                device
                    .main
                    .begin(s_bf16.view())
                    .fetch::<m![Dk], m![Dv % 8 # 16]>()
                    .collect::<m![Dk], m![Dv % 8 # 16]>()
                    .transpose::<m![Dk / 4, Dv % 8], m![Dk % 4 # 16]>()
                    .commit_trim::<m![Dk % 4]>()
                    .commit()
            };

        let s_t = state_to_t(device, &s_dm);
        let s_trf: TrfTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![Dv % 8], m![Dk]> = device
            .sub
            .begin(s_t.view())
            .fetch::<m![Dv % 8, Dk / 16], m![Dk % 16]>()
            .collect::<m![Dv % 8, Dk / 16], m![Dk % 16]>()
            .to_trf();

        let load_vz = |device: &mut Device, slot_base: usize| -> SmallBurstDm<K, Dv, R, Chips> {
            let mut burst: SmallBurstDm<K, Dv, R, Chips> = DmTensor::new();
            unsafe {
                vz_half
                    .tile::<m![{ Slots<G> }], { GROUPS }, m![
                        R,
                        { Slots<G> } = { GROUPS } # ({ Slots<G> }),
                        K,
                        Dv
                    ]>(slot_base)
                    .reshape::<Chips, m![R / ({ Sbt<R> }), { Sbt<R> }, G # ({ Slots<G> }), K, Dv]>()
                    .tile::<m![R / ({ Sbt<R> })], 1, m![
                        R / ({ Sbt<R> }) = 1 # (R / ({ Sbt<R> })),
                        { Sbt<R> },
                        G # ({ Slots<G> }),
                        K,
                        Dv
                    ]>(0)
            }
            .to_dm_view(&mut device.tdma, unsafe {
                burst
                    .view_mut()
                    .slice_tile::<m![{ Gp<K> }], { GROUPS }, m![
                        K % ({ Hk<K> }),
                        { Gp<K> } = { GROUPS } #{!} ({ Gp<K> }),
                        { Sbt<R> } # 16
                    ]>(0)
                    .reshape::<
                        Chips,
                        Cl<K>,
                        m![K % ({ Hk<K> }), G #{!} ({ Gp<K> }), { Sbt<R> } # 16],
                        m![Dv],
                    >()
            });
            burst
        };

        let v_burst = load_vz(device, 2);
        let z_burst = load_vz(device, 2 + G::SIZE);

        let silu_key = |device: &mut Device,
                        raw: &SmallKeyDm<K, Dk, Dv, R, Chips>|
         -> SmallKeyDm<K, Dk, Dv, R, Chips> {
            device
                .main
                .begin(raw.view())
                .fetch::<m![R, Dk / 8], m![Dk % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![R, Dk / 8], m![Dk % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![R, Dk / 4], m![Dk % 4]>()
                .vector_silu()
                .vector_widen_concat::<m![R, Dk / 8], m![Dk % 8]>()
                .vector_final()
                .cast::<bf16, m![Dk % 8 # 16]>()
                .commit_trim::<m![Dk % 8]>()
                .commit()
        };

        let k_c = silu_key(device, &k_raw);
        let q_c = silu_key(device, &q_raw);

        let decay_vrf: VrfTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![1 # 8]> = device
            .sub
            .begin(decay_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let beta_vrf: VrfTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![1 # 8]> = device
            .sub
            .begin(beta_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();

        let r_c: SmallValDm<f32, K, Dv, R, Chips> = device
            .main
            .begin(k_c.view())
            .fetch::<m![R, Dk / 16], m![Dk % 16]>()
            .collect::<m![R, Dk / 16], m![Dk % 16]>()
            .contract_outer::<m![R, Dk / 32], m![Dk % 32], _, _, _>(&s_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![R]>()
            .contract_lane::<m![R], m![Dv % 8]>(LaneMode::Interleaved)
            .commit_trim::<m![Dv % 8]>()
            .commit();

        let silu_burst = |device: &mut Device,
                          burst: &SmallBurstDm<K, Dv, R, Chips>|
         -> SmallValDm<f32, K, Dv, R, Chips> {
            let padded: DmTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![{ Sbt<R> } # 16, Dv % 8]> =
                device
                    .main
                    .begin(burst.view())
                    .fetch::<m![Dv / 8], m![Dv % 8]>()
                    .fetch_cast::<f32>()
                    .switch::<Sl<K, Dv>, m![{ Sbt<R> } # 16]>(SwitchConfig::InterTranspose {
                        slice1: 16,
                        slice0: 1,
                        time0: 1,
                    })
                    .collect::<m![{ Sbt<R> } # 16], m![Dv % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ Sbt<R> } # 16, Dv % 8 / 4], m![Dv % 4]>()
                    .vector_silu()
                    .vector_widen_concat::<m![{ Sbt<R> } # 16], m![Dv % 8]>()
                    .vector_final()
                    .commit_trim::<m![Dv % 8]>()
                    .commit();
            let mut val: SmallValDm<f32, K, Dv, R, Chips> = DmTensor::new();
            padded
                .view()
                .tile::<m![{ Sbt<R> } # 16], 8, m![{ Sbt<R> } # 16 = 8 # 16, Dv % 8]>(0)
                .to_dm_view(&mut device.tdma, unsafe {
                    val.view_mut()
                        .reshape::<Chips, Cl<K>, Sl<K, Dv>, m![
                            R / ({ Sbt<R> }),
                            { Sbt<R> },
                            Dv % 8
                        ]>()
                        .tile::<m![R / ({ Sbt<R> })], 1, m![
                            R / ({ Sbt<R> }) = 1 #{!} (R / ({ Sbt<R> })),
                            { Sbt<R> },
                            Dv % 8
                        ]>(0)
                });
            val
        };

        let v_f32 = silu_burst(device, &v_burst);

        let u_c: SmallValDm<bf16, K, Dv, R, Chips> = device
            .main
            .begin_interleaved::<GdnPair, _, _, _, _, _>(v_f32.view(), r_c.view())
            .fetch::<m![R, GdnPair], m![Dv % 8]>()
            .collect::<m![R, GdnPair], m![Dv % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<GdnPair, m![R]>()
            .vector_narrow_split::<m![R, Dv % 8 / 4], m![Dv % 4]>()
            .vector_fp_zip(FpBinaryOp::SubF)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &beta_vrf)
            .vector_widen_concat::<m![R], m![Dv % 8]>()
            .vector_final()
            .cast::<bf16, m![Dv % 8 # 16]>()
            .commit_trim::<m![Dv % 8]>()
            .commit();

        let zero_u: SmallValDm<bf16, K, Dv, R, Chips> = device
            .main
            .begin(u_c.view())
            .fetch::<m![R], m![Dv % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![R], m![Dv % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![R, Dv % 8 / 4], m![Dv % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.0)
            .vector_widen_concat::<m![R], m![Dv % 8]>()
            .vector_final()
            .cast::<bf16, m![Dv % 8 # 16]>()
            .commit_trim::<m![Dv % 8]>()
            .commit();

        // Place SmallPad4 outermost before transpose so k_c (2 KiB) and u_c (128 B) copy contiguously.
        let mut u_pad_pre: DmTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![SmallPad4, R, Dv % 8]> =
            DmTensor::new();
        zero_u
            .view()
            .to_dm_view(&mut device.tdma, u_pad_pre.view_mut());
        u_c.view().to_dm_view(
            &mut device.tdma,
            u_pad_pre
                .view_mut()
                .tile::<m![SmallPad4], 1, m![SmallPad4 = 1 #{!} 4, R, Dv % 8]>(0),
        );
        // SAFETY: `SmallPad4 * R == SmallPad<R>`.
        let u_pad32_pre: DmTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![{ Sp<R> }, Dv % 8]> =
            unsafe { u_pad_pre.reshape() };

        let u_pad32: DmTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![Dv % 8, { Sp<R> }]> = device
            .main
            .begin(u_pad32_pre.view())
            .fetch::<m![{ Sp<R> }], m![Dv % 8 # 16]>()
            .collect::<m![{ Sp<R> }], m![Dv % 8 # 16]>()
            .transpose::<m![{ Sp<R> } / 4, Dv % 8], m![{ Sp<R> } % 4 # 16]>()
            .commit_trim::<m![{ Sp<R> } % 4]>()
            .commit();
        let u_trf: TrfTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![Dv % 8], m![{ Sp<R> }]> = device
            .sub
            .begin(u_pad32.view())
            .fetch::<m![Dv % 8, { Sp<R> } / 16], m![{ Sp<R> } % 16]>()
            .collect::<m![Dv % 8, { Sp<R> } / 16], m![{ Sp<R> } % 16]>()
            .to_trf();
        let decayed: StateDm<K, Dk, Dv, Chips> = device
            .main
            .begin(s_dm.view())
            .fetch::<m![Dk], m![Dv % 8]>()
            .collect::<m![Dk], m![Dv % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dk, Dv % 8 / 4], m![Dv % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &decay_vrf)
            .vector_widen_concat::<m![Dk], m![Dv % 8]>()
            .vector_final()
            .commit_trim::<m![Dv % 8]>()
            .commit();
        let mut k_pad32: DmTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![Dk, { Sp<R> }]> =
            DmTensor::new();
        for slot in 0..4 {
            device
                .main
                .begin(k_c.view())
                .fetch::<m![Dk / 8, R], m![Dk % 8 # 16]>()
                .collect::<m![Dk / 8, R], m![Dk % 8 # 16]>()
                .transpose::<m![Dk / 8, R / 4, Dk % 8], m![R % 4 # 16]>()
                .commit_trim::<m![R % 4]>()
                .commit_view(unsafe {
                    k_pad32
                        .view_mut()
                        .reshape::<Chips, Cl<K>, Sl<K, Dv>, m![Dk, SmallPad4, R]>()
                        .tile::<m![SmallPad4], 1, m![Dk, SmallPad4 = 1 #{!} 4, R]>(slot)
                });
        }

        let delta_s: StateDm<K, Dk, Dv, Chips> = device
            .main
            .begin(k_pad32.view())
            .fetch::<m![Dk, { Sp<R> } / 16], m![{ Sp<R> } % 16]>()
            .collect::<m![Dk, { Sp<R> } / 16], m![{ Sp<R> } % 16]>()
            .contract_outer::<m![Dk, { Sp<R> } / 32], m![{ Sp<R> } % 32], _, _, _>(&u_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![Dk]>()
            .contract_lane::<m![Dk], m![Dv % 8]>(LaneMode::Interleaved)
            .commit_trim::<m![Dv % 8]>()
            .commit();

        device
            .main
            .begin_interleaved::<GdnPair, _, _, _, _, _>(decayed.view(), delta_s.view())
            .fetch::<m![Dk, GdnPair], m![Dv % 8]>()
            .collect::<m![Dk, GdnPair], m![Dv % 8]>()
            .vector_init()
            .vector_zip::<GdnPair, m![Dk], m![Dk, Dv % 8 / 4], m![Dv % 4]>(FpBinaryOp::AddF)
            .vector_final()
            .commit_trim::<m![Dv % 8]>()
            .commit_view(s_dm.view_mut());

        // SAFETY: first `G` of `Gp` slice slots match `G # Gp` with identical stride.
        unsafe {
            s_dm.view()
                .slice_tile::<m![{ Gp<K> }], { GROUPS }, m![
                    K % ({ Hk<K> }),
                    { Gp<K> } = { GROUPS } # ({ Gp<K> }),
                    Dv / 8
                ]>(0)
                .reshape::<Chips, Cl<K>, m![K % ({ Hk<K> }), G # ({ Gp<K> }), Dv / 8], m![Dk, Dv % 8]>()
        }
        .to_hbm_view(&mut device.tdma, state.view_mut());

        let s_next_t = state_to_t(device, &s_dm);
        let s_next_trf: TrfTensor<bf16, Chips, Cl<K>, Sl<K, Dv>, m![Dv % 8], m![Dk]> = device
            .sub
            .begin(s_next_t.view())
            .fetch::<m![Dv % 8, Dk / 16], m![Dk % 16]>()
            .collect::<m![Dv % 8, Dk / 16], m![Dk % 16]>()
            .to_trf();

        let z_silu_dm = silu_burst(device, &z_burst);
        let z_silu_vrf: VrfTensor<f32, Chips, Cl<K>, Sl<K, Dv>, m![R, Dv % 8]> = device
            .sub
            .begin(z_silu_dm.view())
            .fetch::<m![R], m![Dv % 8]>()
            .collect::<m![R], m![Dv % 8]>()
            .to_vrf();

        let o_dm: SmallValDm<bf16, K, Dv, R, Chips> = device
            .main
            .begin(q_c.view())
            .fetch::<m![R, Dk / 16], m![Dk % 16]>()
            .collect::<m![R, Dk / 16], m![Dk % 16]>()
            .contract_outer::<m![R, Dk / 32], m![Dk % 32], _, _, _>(&s_next_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![R]>()
            .contract_lane::<m![R], m![Dv % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![R, Dv % 8 / 4], m![Dv % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &z_silu_vrf)
            .vector_widen_concat::<m![R], m![Dv % 8]>()
            .vector_final()
            .cast::<bf16, m![Dv % 8 # 16]>()
            .commit_trim::<m![Dv % 8]>()
            .commit();

        let mut o_burst: SmallBurstDm<K, Dv, R, Chips> = DmTensor::new();
        unsafe {
            o_dm.view()
                .reshape::<Chips, Cl<K>, Sl<K, Dv>, m![R / ({ Sbt<R> }), { Sbt<R> }, Dv % 8]>()
                .tile::<m![R / ({ Sbt<R> })], 1, m![
                    R / ({ Sbt<R> }) = 1 # (R / ({ Sbt<R> })),
                    { Sbt<R> },
                    Dv % 8
                ]>(0)
        }
        .to_dm_view(&mut device.tdma, o_burst.view_mut());
        let mut out = HbmTensor::<bf16, Chips, m![R, ValW]>::new();
        unsafe {
            o_burst
                .view()
                .slice_tile::<m![{ Gp<K> }], { GROUPS }, m![
                    K % ({ Hk<K> }),
                    { Gp<K> } = { GROUPS } # ({ Gp<K> }),
                    { Sbt<R> } # 16
                ]>(0)
                .reshape::<Chips, Cl<K>, m![K % ({ Hk<K> }), G # ({ Gp<K> }), { Sbt<R> } # 16], m![Dv]>()
        }
        .to_hbm_view(&mut device.tdma, unsafe {
            out.view_mut()
                .reshape::<Chips, m![R / ({ Sbt<R> }), { Sbt<R> }, K, G, Dv]>()
                .tile::<m![R / ({ Sbt<R> })], 1, m![
                    R / ({ Sbt<R> }) = 1 #{!} (R / ({ Sbt<R> })),
                    { Sbt<R> },
                    K,
                    G,
                    Dv
                ]>(0)
        });

        crate::tensor::live::Small(out)
    }
}

#[derive(Clone, Debug)]
struct GdnLivePrefix<const P: usize>;

impl<const P: usize> AxisName for GdnLivePrefix<P> {
    const NAME: Ident = Ident::new("GdnLivePrefix");
    const SIZE: usize = P;
}

#[derive(Clone, Debug)]
struct ZeroRowsHalf<R>(PhantomData<R>);

impl<R: AxisName> AxisName for ZeroRowsHalf<R> {
    const NAME: Ident = Ident::new("GdnZeroRowsHalf");
    const SIZE: usize = {
        assert!(R::SIZE >= 128 && R::SIZE.is_multiple_of(128));
        R::SIZE / 2
    };
}

#[derive(Clone, Debug)]
struct ZeroRowsLocal<R>(PhantomData<R>);

impl<R: AxisName> AxisName for ZeroRowsLocal<R> {
    const NAME: Ident = Ident::new("GdnZeroRowsLocal");
    const SIZE: usize = R::SIZE / 128;
}

#[derive(Clone, Debug)]
struct ZeroColsPart<W>(PhantomData<W>);

impl<W: AxisName> AxisName for ZeroColsPart<W> {
    const NAME: Ident = Ident::new("GdnZeroColsPart");
    const SIZE: usize = {
        assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(128));
        let mut p = 4;
        while p > 1 && (!W::SIZE.is_multiple_of(p) || !((W::SIZE / p) * 2).is_multiple_of(256)) {
            p /= 2;
        }
        p
    };
}

#[derive(Clone, Debug)]
struct ZeroColsChunk<W>(PhantomData<W>);

impl<W: AxisName> AxisName for ZeroColsChunk<W> {
    const NAME: Ident = Ident::new("GdnZeroColsChunk");
    const SIZE: usize = W::SIZE / ZeroColsPart::<W>::SIZE;
}

fn zero_padded_qkvz<R: AxisName, W: AxisName, Chips: M, const P: usize>(
    device: &mut Device,
    qkvz_in: &HbmTensor<bf16, Chips, m![R, W]>,
) -> HbmTensor<bf16, Chips, m![R, W]> {
    type Pr<const P: usize> = Symbol<GdnLivePrefix<P>>;
    type Zh<R> = Symbol<ZeroRowsHalf<R>>;
    type Zl<R> = Symbol<ZeroRowsLocal<R>>;
    type Zc<W> = Symbol<ZeroColsChunk<W>>;
    assert!(R::SIZE >= 128 && P < R::SIZE);
    let mut clean: HbmTensor<bf16, Chips, m![R, W]> = HbmTensor::new();
    let seed_dm: DmTensor<
        bf16,
        Chips,
        m![R / ({ Zh<R> })],
        m![R % ({ Zh<R> }) / ({ Zl<R> }), W / ({ Zc<W> })],
        m![R % ({ Zl<R> }), W % ({ Zc<W> })],
    > = qkvz_in.to_dm(&mut device.tdma);
    let zeros_dm: DmTensor<
        bf16,
        Chips,
        m![R / ({ Zh<R> })],
        m![R % ({ Zh<R> }) / ({ Zl<R> }), W / ({ Zc<W> })],
        m![R % ({ Zl<R> }), W % ({ Zc<W> })],
    > = device
        .main
        .begin(seed_dm.view())
        .fetch::<m![R % ({ Zl<R> }), W % ({ Zc<W> }) / 16], m![W % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![R % ({ Zl<R> }), W % ({ Zc<W> }) / 8], m![W % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
        .vector_final()
        .cast::<bf16, m![W % 8 # 16]>()
        .commit_trim::<m![W % 8]>()
        .commit();
    zeros_dm
        .view()
        .to_hbm_view(&mut device.tdma, clean.view_mut());
    // SAFETY: `Pr<P> # R` copies only the first `P` live rows over the zeroed buffer.
    unsafe {
        qkvz_in
            .view()
            .reshape::<Chips, m![{ Pr<P> } # R, W]>()
            .to_hbm_view(
                &mut device.tdma,
                clean.view_mut().reshape::<Chips, m![{ Pr<P> } # R, W]>(),
            );
    }
    clean
}

impl<
    R: AxisName,
    QkvzW: AxisName,
    K: AxisName,
    G: AxisName,
    Dk: AxisName,
    Dv: AxisName,
    Chunks: AxisName,
    ChunkLen: AxisName,
    ValW: AxisName,
    Chips: M,
    Env,
    const GROUPS: usize,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![R, QkvzW]>,
            &GdnGates<Chunks, K, G, Chips>,
            &Value<Chips>,
        ),
        Env,
        &mut GdnState<K, G, Dk, Dv, Chips>,
    > for ChunkWy<K, G, Dk, Dv, Chunks, ChunkLen, ValW, GROUPS>
{
    type Output = HbmTensor<bf16, Chips, m![R, ValW]>;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut GdnState<K, G, Dk, Dv, Chips>,
        (qkvz_in, gates, count): (
            &HbmTensor<bf16, Chips, m![R, QkvzW]>,
            &GdnGates<Chunks, K, G, Chips>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        let method = Method::<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
        let live = count.extent::<m![R]>();
        if const { Chunks::SIZE == 1 && R::SIZE == 128 } && live <= 8 {
            let clean = zero_padded_qkvz::<R, QkvzW, Chips, 8>(device, qkvz_in);
            Module::forward(self, device, method, state, (&clean, gates))
        } else if const { Chunks::SIZE == 1 && R::SIZE == 128 } && live <= 16 {
            let clean = zero_padded_qkvz::<R, QkvzW, Chips, 16>(device, qkvz_in);
            Module::forward(self, device, method, state, (&clean, gates))
        } else if const { Chunks::SIZE == 1 && R::SIZE == 128 } && live <= 64 {
            let clean = zero_padded_qkvz::<R, QkvzW, Chips, 64>(device, qkvz_in);
            Module::forward(self, device, method, state, (&clean, gates))
        } else if const { Chunks::SIZE > 1 } {
            let live_chunks = live.div_ceil(ChunkLen::SIZE).clamp(1, Chunks::SIZE);
            self.run_chunks(device, state, qkvz_in, gates, live_chunks)
        } else {
            Module::forward(self, device, method, state, (qkvz_in, gates))
        }
    }
}

impl<
    K: AxisName,
    G: AxisName,
    Dk: AxisName,
    Dv: AxisName,
    Chunks: AxisName,
    ChunkLen: AxisName,
    ValW: AxisName,
    R: AxisName,
    QkvzW: AxisName,
    Chips: M,
    Env: Copy,
    const GROUPS: usize,
>
    Module<
        (
            HbmTensor<bf16, Chips, m![R, QkvzW]>,
            &GdnGates<Chunks, K, G, Chips>,
            PhantomData<crate::tensor::live::Small<()>>,
        ),
        Env,
        &mut GdnState<K, G, Dk, Dv, Chips>,
    > for ChunkWy<K, G, Dk, Dv, Chunks, ChunkLen, ValW, GROUPS>
{
    type Output = crate::tensor::live::Small<HbmTensor<bf16, Chips, m![R, ValW]>>;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        state: &mut GdnState<K, G, Dk, Dv, Chips>,
        (qkvz_in, gates, _): (
            HbmTensor<bf16, Chips, m![R, QkvzW]>,
            &GdnGates<Chunks, K, G, Chips>,
            PhantomData<crate::tensor::live::Small<()>>,
        ),
    ) -> Self::Output {
        let wrapped = crate::tensor::live::Small(qkvz_in);
        self.forward(device, env, state, (&wrapped, gates))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::algebra::{Method, fits_sram, is_legal_mapping};
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::{Ident, Topology, axes, bf16};
    use std::cell::RefCell;

    axes![Rows = 256, ValHeads = 16, HeadDim = 128];

    struct Stage(&'static str, i32);

    impl Module<i32, &RefCell<Vec<&'static str>>, &mut ()> for Stage {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            trace: &RefCell<Vec<&'static str>>,
            _: &mut (),
            input: i32,
        ) -> i32 {
            trace.borrow_mut().push(self.0);
            input + self.1
        }
    }

    impl<const CTX: Context> Module<i32, Method<CTX>, &mut ()> for Stage {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: Method<CTX>, _: &mut (), input: i32) -> i32 {
            input + self.1
        }
    }

    struct StatefulScan;

    impl Module<i32, &RefCell<Vec<&'static str>>, &mut i32> for StatefulScan {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            trace: &RefCell<Vec<&'static str>>,
            state: &mut i32,
            input: i32,
        ) -> i32 {
            trace.borrow_mut().push("recurrence");
            *state += input;
            *state
        }
    }

    /// `GdnMap` satisfies five-level legality and SRAM bounds across chip counts.
    #[test]
    fn mapping_and_context_contract() {
        assert!(is_legal_mapping::<GdnMap<Rows, ValHeads, HeadDim>>());
        assert!(fits_sram::<bf16, GdnMap<Rows, ValHeads, HeadDim, m![4]>>());
        assert_eq!(context(Context::Main), Context::Main);
        assert_eq!(context(Context::Sub), Context::Sub);
    }

    /// `GatedDelta` executes `front -> recurrence(state) -> out` and accepts `Method` env.
    #[test]
    fn executes_front_recurrence_out_and_method_env() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });

        let trace = RefCell::new(Vec::new());
        let mut state = 10;
        let gdn = GatedDelta::<4, 16, 128, 4, _, _, _>::new(
            Stage("front", 2),
            StatefulScan,
            Stage("out", 3),
        );
        let out = gdn.forward(device, &trace, &mut state, 5);
        assert_eq!(out, 20);
        assert_eq!(state, 17);
        assert_eq!(*trace.borrow(), ["front", "recurrence", "out"]);

        let plain = GatedDelta::<4, 16, 128, 4, _, _, _>::new(
            Stage("front", 2),
            Stage("rec", 4),
            Stage("out", 3),
        );
        assert_eq!(
            plain.forward(device, Method::<{ Context::Main }>, &mut (), 5),
            14
        );
    }

    /// `ChunkWy` honors `Method<{ Context::Main }, { Transfer::Noop|Tdma }, { Quant::Bf16|Inherit }>` and plain env.
    #[test]
    fn chunk_wy_honors_method_and_plain_env() {
        axes![
            SeqR = 32,
            Chunks = 1,
            ChunkLen = 32,
            KeyH = 4,
            Grp = 2,
            Dk = 128,
            Dv = 128,
            KeyW = 512,
            ValW = 1024
        ];
        type Leaf = ChunkWy<KeyH, Grp, Dk, Dv, Chunks, ChunkLen, ValWidth<KeyH, Grp, Dv>, 2>;
        type St = GdnState<KeyH, Grp, Dk, Dv, Chip>;
        type MainBf16 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
        type MainTdma = Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Inherit }>;

        let _witness: fn(
            &mut Device,
            &mut St,
            &HbmTensor<bf16, Chip, m![SeqR, KeyW]>,
            &HbmTensor<bf16, Chip, m![SeqR, KeyW]>,
            &HbmTensor<bf16, Chip, m![SeqR, ValW]>,
            &GdnGates<Chunks, KeyH, Grp, Chip>,
        ) -> HbmTensor<bf16, Chip, m![SeqR, ValW]> = |device, state, q, k, v, gates| {
            let leaf = Leaf::new();
            let _a = Module::forward(
                &leaf,
                &mut *device,
                MainBf16::default(),
                &mut *state,
                (q, k, v, gates),
            );
            let _b = Module::forward(
                &leaf,
                &mut *device,
                MainTdma::default(),
                &mut *state,
                (q, k, v, gates),
            );
            Module::forward(&leaf, device, (), state, (q, k, v, gates))
        };
        let _ = _witness;
    }

    axes![
        TestK = 8,
        TestG = 3,
        TestD = 128,
        TestChunks = 1,
        TestChunkLen = 64,
        TestSmallR = 8,
        TestQkvz = 8192,
        TestVal = 3072
    ];

    #[device(chip = 1)]
    fn small_chunk_wy(
        device: &mut Device,
        op: &ChunkWy<TestK, TestG, TestD, TestD, TestChunks, TestChunkLen, TestVal, 3>,
        state: &mut GdnState<TestK, TestG, TestD, TestD, Chip>,
        qkvz: &HbmTensor<bf16, Chip, m![TestSmallR, TestQkvz]>,
        gates: &GdnGates<TestChunks, TestK, TestG, Chip>,
    ) -> HbmTensor<bf16, Chip, m![TestSmallR, TestVal]> {
        let mut owned: HbmTensor<bf16, Chip, m![TestSmallR, TestQkvz]> = HbmTensor::new();
        qkvz.view().to_hbm_view(&mut device.tdma, owned.view_mut());
        op.forward(
            device,
            (),
            state,
            (&crate::tensor::live::Small(owned), gates),
        )
        .0
    }

    /// Direct R=8 Small ChunkWy matches the exact gated-delta state update and silu-gated output.
    #[tokio::test(flavor = "current_thread")]
    async fn small_chunk_wy_matches_gated_delta_math() {
        let mut device = crate::tests::open(small_chunk_wy.topology());
        let op = ChunkWy::<TestK, TestG, TestD, TestD, TestChunks, TestChunkLen, TestVal, 3>::new();
        let state_elems = <m![TestK, TestG, TestD / 8, TestD, TestD % 8] as M>::SIZE;
        let mut state: GdnState<TestK, TestG, TestD, TestD, Chip> =
            HostTensor::<f32, m![TestK, TestG, TestD / 8, TestD, TestD % 8]>::from_vec(vec![
                0.0;
                state_elems
            ])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let qkvz_vals = vec![bf16::from_f32(0.25); TestSmallR::SIZE * TestQkvz::SIZE];
        let qkvz = HostTensor::<bf16, m![TestSmallR, TestQkvz]>::from_vec(qkvz_vals)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let gate_elems = <m![TestChunks, TestK, TestG, 1 # 8] as M>::SIZE;
        let gates = GdnGates {
            decay: HostTensor::<f32, m![TestChunks, TestK, TestG, 1 # 8]>::from_vec(vec![
                0.9;
                gate_elems
            ])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
            beta: HostTensor::<f32, m![TestChunks, TestK, TestG, 1 # 8]>::from_vec(vec![
                0.05;
                gate_elems
            ])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        };
        let out = launch(
            small_chunk_wy,
            (&mut device, &op, &mut state, &qkvz, &gates),
        )
        .await
        .unwrap()
        .to_host::<m![TestSmallR, TestVal]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
        let silu = |x: f32| x / (1.0 + (-x).exp());
        let q_s = silu(0.25);
        let k_s = q_s;
        let v_s = q_s;
        let z_s = q_s;
        let u = v_s * 0.05;
        let s_entry = (TestSmallR::SIZE as f32) * k_s * u;
        let expected = (TestD::SIZE as f32) * q_s * s_entry * z_s;
        let max_err = out
            .iter()
            .map(|v| (v.to_f32() - expected).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 2e-2,
            "expected={expected:.6} got={} max_err={max_err:.6}",
            out[0].to_f32()
        );
    }
}
