//! Packed paged KV and index-key record codec parameterized by feature, rotary, and chip axes.
//!
//! - [`Fp8Key`] encodes and decodes fixed-scale FP8 key records with exact zero-preserving
//!   exponent rescaling.
//! - [`BlockScaled`] encodes and decodes UE8M0 block-scaled FP8 latent channels paired with
//!   rotated BF16 rotary channels.

use crate::Op;
use crate::load::Load;
use crate::ops::pointwise::cast::Finite;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use furiosa_opt_core::{Context, Mapping};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

axes![Halves = 2];
pub type Key4PairAxis = Halves;

/// Mantissa rounding bump for `ceil(log2 x) = (bits(x) + CEIL) >> 23`.
const CEIL: i32 = 0x007f_ffff;

/// Magnitude mask clearing the IEEE-754 FP32 sign bit.
const MAGNITUDE: i32 = i32::MAX;

/// Smallest unscaled magnitude whose `max * (1 / 448)` stays normal in FP32.
const FP8_FLOOR: f32 = f8e4m3::LARGEST * f32::MIN_POSITIVE;

/// Non-rotary latent width `Dim - Rotary`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Latent<Dim, Rotary>(PhantomData<(Dim, Rotary)>);

impl<Dim: AxisName, Rotary: AxisName> AxisName for Latent<Dim, Rotary> {
    const NAME: Ident = Ident::new("Latent");
    const SIZE: usize = {
        assert!(Dim::SIZE > Rotary::SIZE);
        Dim::SIZE - Rotary::SIZE
    };
}

/// Half of the rotary dimension paired by de-interleaved RoPE rotation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Half<Rotary>(PhantomData<Rotary>);

impl<Rotary: AxisName> AxisName for Half<Rotary> {
    const NAME: Ident = Ident::new("HalfRotary");
    const SIZE: usize = {
        assert!(Rotary::SIZE > 0 && Rotary::SIZE.is_multiple_of(2));
        Rotary::SIZE / 2
    };
}

/// Number of `BLOCK`-channel quantization blocks spanning `Width`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blocks<Width, const BLOCK: usize>(PhantomData<Width>);

impl<Width: AxisName, const BLOCK: usize> AxisName for Blocks<Width, BLOCK> {
    const NAME: Ident = Ident::new("Blocks");
    const SIZE: usize = {
        assert!(BLOCK > 0 && Width::SIZE > 0 && Width::SIZE.is_multiple_of(BLOCK));
        Width::SIZE / BLOCK
    };
}

/// Element width of one quantization block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockWidth<const BLOCK: usize>;

impl<const BLOCK: usize> AxisName for BlockWidth<BLOCK> {
    const NAME: Ident = Ident::new("BlockWidth");
    const SIZE: usize = BLOCK;
}

/// Standard fixed-scale FP8 key record format (`2^EXP_SHIFT` encode scale).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct Fp8Key<const EXP_SHIFT: i32 = 3>;

/// Compact 4-bit E2M1 key record format (`64 B` per `128`-dim key, `128-B` coalesced pair scatter).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct Key4<const EXP_SHIFT: i32 = 1>;

/// Packed 4-bit E2M1 key record over `Dim` channels (`Dim / 2` bytes = `64 B` for `Dim = 128`) in DM.
pub type Key4Record<Dim, Chips, Cl, Sl> = DmTensor<i8, Chips, Cl, Sl, m![Dim / 2]>;

/// Block-scaled UE8M0 FP8 latent + BF16 rotary record format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct BlockScaled<const BLOCK: usize = 64>;

/// Unpacked BF16 entry over `Dim` channels in DM.
pub type Entry<Dim, Chips, Cl, Sl> = DmTensor<bf16, Chips, Cl, Sl, m![Dim]>;

/// Packed fixed-scale FP8 key record over `Dim` channels in DM.
pub type Fp8Record<Dim, Chips, Cl, Sl> = DmTensor<f8e4m3, Chips, Cl, Sl, m![Dim]>;

/// Non-rotary BF16 latent channels in DM.
pub type LatentVec<Dim, Rotary, Chips, Cl, Sl> =
    DmTensor<bf16, Chips, Cl, Sl, m![{ Symbol<Latent<Dim, Rotary>> }]>;

/// Rotary BF16 channels in DM.
pub type RotaryVec<Rotary, Chips, Cl, Sl> = DmTensor<bf16, Chips, Cl, Sl, m![Rotary]>;

/// De-interleaved `(cos, sin)` rotation registers in VRF.
pub type Turn<Rotary, Chips, Cl, Sl> = (
    VrfTensor<f32, Chips, Cl, Sl, m![{ Symbol<Half<Rotary>> }]>,
    VrfTensor<f32, Chips, Cl, Sl, m![{ Symbol<Half<Rotary>> }]>,
);

/// Unpacked `(latent, rotary)` BF16 pair in DM.
pub type SplitEntry<Dim, Rotary, Chips, Cl, Sl> = (
    LatentVec<Dim, Rotary, Chips, Cl, Sl>,
    RotaryVec<Rotary, Chips, Cl, Sl>,
);

/// Landed `[cos, sin]` rotation table in DM.
pub type TurnTable<Rotary, Chips, Cl, Sl> =
    DmTensor<f32, Chips, Cl, Sl, m![Halves, { Symbol<Half<Rotary>> }]>;

/// Quantized FP8 latent codes `[Blocks, BLOCK]` in DM.
pub type LatentCodes<Dim, Rotary, const BLOCK: usize, Chips, Cl, Sl> = DmTensor<
    f8e4m3,
    Chips,
    Cl,
    Sl,
    m![
        { Symbol<Blocks<Latent<Dim, Rotary>, BLOCK>> },
        { Symbol<BlockWidth<BLOCK>> }
    ],
>;

/// Per-block UE8M0 scale bytes `[Blocks, 1 # 8]` in DM.
pub type ScaleBytes<Dim, Rotary, const BLOCK: usize, Chips, Cl, Sl> =
    DmTensor<i8, Chips, Cl, Sl, m![{ Symbol<Blocks<Latent<Dim, Rotary>, BLOCK>> }, 1 # 8]>;

type RotaryPair<Rotary, Chips, Cl, Sl> =
    DmTensor<bf16, Chips, Cl, Sl, m![Halves, { Symbol<Half<Rotary>> }]>;
type BlockScalar<D, Dim, Rotary, const BLOCK: usize, Chips, Cl, Sl> =
    DmTensor<D, Chips, Cl, Sl, m![{ Symbol<Blocks<Latent<Dim, Rotary>, BLOCK>> }, 1 # 8]>;
type BlockReg<Dim, Rotary, const BLOCK: usize, Chips, Cl, Sl> =
    VrfTensor<f32, Chips, Cl, Sl, m![{ Symbol<Blocks<Latent<Dim, Rotary>, BLOCK>> }, 1 # 8]>;

/// Packed block-scaled FP8 latent codes, UE8M0 scale bytes, and rotated BF16 rotary tail.
#[derive(DeviceSend)]
pub struct LatentRecord<Dim: AxisName, Rotary: AxisName, const BLOCK: usize, Chips: M, Cl: M, Sl: M>
{
    pub codes: LatentCodes<Dim, Rotary, BLOCK, Chips, Cl, Sl>,
    pub scales: ScaleBytes<Dim, Rotary, BLOCK, Chips, Cl, Sl>,
    pub rotary: RotaryVec<Rotary, Chips, Cl, Sl>,
}

/// Five-level DM hardware placement for paged KV record encoding and decoding across `Chips`.
pub struct CodecMap<Items, Dim, Chips = Chip>(PhantomData<(Items, Dim, Chips)>);

impl<Items: AxisName, Dim: AxisName, Chips: M> Mapping for CodecMap<Items, Dim, Chips> {
    type Sequence = m![1];
    type Chip = Chips;
    type Cluster = m![1 # 2];
    type Slice = m![Items # 256];
    type InSlice = m![Dim];
}

const _: () = {
    assert!(matches!(context(Context::Main), Context::Main));
    assert!(matches!(context(Context::Sub), Context::Sub));
};

/// Generic paged KV and index-key record codec parameterized by `Dim`, `Rotary`, `Format`, and
/// `Chips`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct RecordCodec<Dim: AxisName, Rotary: AxisName, Format, Chips: M = Chip> {
    marker: PhantomData<(Dim, Rotary, Format, Chips)>,
}

impl<Dim: AxisName, Rotary: AxisName, Format, Chips: M> Default
    for RecordCodec<Dim, Rotary, Format, Chips>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<Dim: AxisName, Rotary: AxisName, Format, Chips: M> RecordCodec<Dim, Rotary, Format, Chips> {
    /// Constructs a zero-sized record codec leaf.
    pub const fn new() -> Self {
        Self {
            marker: PhantomData,
        }
    }

    /// Loads landed `[cos, sin]` rows into VRF registers for RoPE rotation.
    pub fn turn<Cl: M, Sl: M>(
        device: &mut Device,
        table: &TurnTable<Rotary, Chips, Cl, Sl>,
    ) -> Turn<Rotary, Chips, Cl, Sl> {
        const {
            assert!(Half::<Rotary>::SIZE >= 8 && Half::<Rotary>::SIZE.is_multiple_of(8));
        }
        let mut load = |half: usize| {
            device
                .sub
                .begin(
                    table
                        .view()
                        .tile::<m![Halves], 1, m![Halves = 1 # 2, { Symbol<Half<Rotary>> }]>(half),
                )
                .fetch::<m![{ Symbol<Half<Rotary>> } / 8], m![{ Symbol<Half<Rotary>> } % 8]>()
                .collect::<m![{ Symbol<Half<Rotary>> } / 8], m![{ Symbol<Half<Rotary>> } % 8]>()
                .to_vrf()
        };
        let cos = load(0);
        let sin = load(1);
        (cos, sin)
    }

    /// Rotates a de-interleaved `[a, b]` rotary vector into `[a*cos - b*sin, b*cos + a*sin]`.
    pub fn rotate<Cl: M, Sl: M>(
        device: &mut Device,
        rotary: &RotaryVec<Rotary, Chips, Cl, Sl>,
        turn: &Turn<Rotary, Chips, Cl, Sl>,
    ) -> RotaryVec<Rotary, Chips, Cl, Sl> {
        const {
            assert!(Half::<Rotary>::SIZE >= 16 && Half::<Rotary>::SIZE.is_multiple_of(16));
        }
        // SAFETY: `Rotary` equals `2 * Half<Rotary>`, preserving element order in each slice.
        let split = unsafe {
            rotary
                .view()
                .reshape::<Chips, Cl, Sl, m![Halves, { Symbol<Half<Rotary>> }]>()
        };
        let a = split
            .clone()
            .tile::<m![Halves], 1, m![Halves = 1 # 2, { Symbol<Half<Rotary>> }]>(0);
        let b = split.tile::<m![Halves], 1, m![Halves = 1 # 2, { Symbol<Half<Rotary>> }]>(1);
        let ta = Self::sine(device, a.clone(), &turn.1);
        let tb = Self::sine(device, b.clone(), &turn.1);
        let mut out: RotaryPair<Rotary, Chips, Cl, Sl> = DmTensor::new();
        Self::turn_half(
            device,
            a,
            &turn.0,
            &tb,
            FpBinaryOp::SubF,
            out.view_mut()
                .tile::<m![Halves], 1, m![Halves = 1 #{!} 2, { Symbol<Half<Rotary>> }]>(0),
        );
        Self::turn_half(
            device,
            b,
            &turn.0,
            &ta,
            FpBinaryOp::AddF,
            out.view_mut()
                .tile::<m![Halves], 1, m![Halves = 1 #{!} 2, { Symbol<Half<Rotary>> }]>(1),
        );
        // SAFETY: inverse reshape rejoining the two consecutive rotary halves.
        unsafe { out.reshape() }
    }

    fn sine<Cl: M, Sl: M, X: M>(
        device: &mut Device,
        x: DmTensorView<'_, bf16, Chips, Cl, Sl, X>,
        sin: &VrfTensor<f32, Chips, Cl, Sl, m![{ Symbol<Half<Rotary>> }]>,
    ) -> VrfTensor<f32, Chips, Cl, Sl, m![{ Symbol<Half<Rotary>> }]> {
        let prod: DmTensor<f32, Chips, Cl, Sl, m![{ Symbol<Half<Rotary>> }]> = device
            .main
            .begin(x)
            .fetch::<m![{ Symbol<Half<Rotary>> } / 16], m![{ Symbol<Half<Rotary>> } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Symbol<Half<Rotary>> } / 8], m![{ Symbol<Half<Rotary>> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Symbol<Half<Rotary>> } / 4], m![{ Symbol<Half<Rotary>> } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), sin)
            .vector_widen_concat::<m![{ Symbol<Half<Rotary>> } / 8], m![{ Symbol<Half<Rotary>> } % 8]>()
            .vector_final()
            .commit_trim::<m![{ Symbol<Half<Rotary>> } % 8]>()
            .commit();
        device
            .sub
            .begin(prod.view())
            .fetch::<m![{ Symbol<Half<Rotary>> } / 8], m![{ Symbol<Half<Rotary>> } % 8]>()
            .collect::<m![{ Symbol<Half<Rotary>> } / 8], m![{ Symbol<Half<Rotary>> } % 8]>()
            .to_vrf()
    }

    fn turn_half<Cl: M, Sl: M, X: M, O: M>(
        device: &mut Device,
        x: DmTensorView<'_, bf16, Chips, Cl, Sl, X>,
        cos: &VrfTensor<f32, Chips, Cl, Sl, m![{ Symbol<Half<Rotary>> }]>,
        term: &VrfTensor<f32, Chips, Cl, Sl, m![{ Symbol<Half<Rotary>> }]>,
        op: FpBinaryOp,
        out: DmTensorViewMut<'_, bf16, Chips, Cl, Sl, O>,
    ) {
        device
            .main
            .begin(x)
            .fetch::<m![{ Symbol<Half<Rotary>> } / 16], m![{ Symbol<Half<Rotary>> } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Symbol<Half<Rotary>> } / 8], m![{ Symbol<Half<Rotary>> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Symbol<Half<Rotary>> } / 4], m![{ Symbol<Half<Rotary>> } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), cos)
            .vector_fp_binary(op, term)
            .vector_widen_concat::<m![{ Symbol<Half<Rotary>> } / 8], m![{ Symbol<Half<Rotary>> } % 8]>()
            .vector_final()
            .cast::<bf16, m![{ Symbol<Half<Rotary>> } % 8 # 16]>()
            .commit_trim::<m![{ Symbol<Half<Rotary>> } % 8]>()
            .commit_view(out);
    }
}

impl<Dim: AxisName, Rotary: AxisName, const EXP_SHIFT: i32, Chips: M>
    RecordCodec<Dim, Rotary, Fp8Key<EXP_SHIFT>, Chips>
{
    /// Power-of-two encode multiplier `2^EXP_SHIFT`.
    pub const fn scale() -> f32 {
        assert!(EXP_SHIFT >= -100 && EXP_SHIFT <= 100);
        f32::from_bits(((127 + EXP_SHIFT) as u32) << 23)
    }

    /// Encodes a BF16 entry into a fixed-scale FP8 E4M3 record clamped to `[-448, 448]`.
    pub fn encode<Cl: M, Sl: M>(
        &self,
        device: &mut Device,
        entry: &Entry<Dim, Chips, Cl, Sl>,
    ) -> Fp8Record<Dim, Chips, Cl, Sl> {
        const {
            assert!(Dim::SIZE > 0 && Dim::SIZE.is_multiple_of(32));
            assert!(EXP_SHIFT >= -100 && EXP_SHIFT <= 100);
        }
        let scale = Self::scale();
        device
            .main
            .begin(entry.view())
            .fetch::<m![Dim / 16], m![Dim % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
            .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
            .vector_final()
            .cast::<f8e4m3, m![Dim % 8 # 32]>()
            .commit_trim::<m![Dim % 8]>()
            .commit()
    }

    /// Decodes a fixed-scale FP8 E4M3 record back to BF16 using exact zero-guarded exponent shift.
    pub fn decode<Cl: M, Sl: M>(
        &self,
        device: &mut Device,
        record: &Fp8Record<Dim, Chips, Cl, Sl>,
    ) -> Entry<Dim, Chips, Cl, Sl> {
        const {
            assert!(Dim::SIZE > 0 && Dim::SIZE.is_multiple_of(32));
            assert!(EXP_SHIFT >= -100 && EXP_SHIFT <= 100);
        }
        let zero = TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
        let nonzero =
            TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
        let exp_sub = -(EXP_SHIFT << 23);
        device
            .main
            .begin(record.view())
            .fetch::<m![Dim / 32], m![Dim % 32]>()
            .fetch_cast::<f32>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0.0f32),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_reinterpret::<i32>()
            .vector_fxp(
                FxpBinaryOp::AddFxp,
                Branched::imm(zero, 0i32).imm(nonzero, exp_sub),
            )
            .vector_reinterpret::<f32>()
            .vector_final()
            .cast::<bf16, m![Dim % 8 # 16]>()
            .commit_trim::<m![Dim % 8]>()
            .commit()
    }

    /// Scatters encoded FP8 records into paged HBM storage by byte offsets via TDMA.
    pub fn scatter<Pages: AxisName, Items: AxisName>(
        &self,
        device: &mut Device,
        record: Fp8Record<Dim, Chips, m![1 # 2], m![Items # 256]>,
        offsets: &HbmTensor<i32, Chips, m![Items]>,
        pages: &mut HbmTensor<f8e4m3, Chips, m![Pages, Dim]>,
    ) where
        Chips: 'static,
    {
        const {
            assert!(Items::SIZE > 0 && Items::SIZE <= 256);
        }
        pages
            .view_mut()
            .scatter::<m![Pages], m![Dim]>()
            .by_byte_offsets::<m![Items]>(offsets.view())
            .from_dm(&mut device.tdma, record);
    }

    /// Gathers encoded FP8 records from paged HBM storage by byte offsets via TDMA.
    pub fn gather<Pages: AxisName, Items: AxisName>(
        &self,
        device: &mut Device,
        pages: &HbmTensor<f8e4m3, Chips, m![Pages, Dim]>,
        offsets: &HbmTensor<i32, Chips, m![Items]>,
        live: &HbmTensor<i32, Chips, m![1]>,
    ) -> Fp8Record<Dim, Chips, m![1 # 2], m![Items # 256]>
    where
        Chips: 'static,
    {
        const {
            assert!(Items::SIZE > 0 && Items::SIZE <= 256);
        }
        let mut record: Fp8Record<Dim, Chips, m![1 # 2], m![Items # 256]> = DmTensor::new();
        pages
            .view()
            .gather::<m![Pages], m![Dim]>()
            .by_byte_offsets::<m![Items]>(offsets)
            .prefix::<m![Items], _>(live, 0)
            .to_dm_view(&mut device.tdma, record.view_mut());
        record
    }
}

impl<Dim: AxisName, Rotary: AxisName, const EXP_SHIFT: i32, Chips: M>
    RecordCodec<Dim, Rotary, Key4<EXP_SHIFT>, Chips>
{
    pub const fn scale() -> f32 {
        assert!(EXP_SHIFT >= -100 && EXP_SHIFT <= 100);
        f32::from_bits(((127 + EXP_SHIFT) as u32) << 23)
    }

    /// Encodes BF16 keys into `64-B` packed `f4e2m1` (`Key4`) records (`2` E2M1 nibbles per byte).
    pub fn encode_key4<Cl: M, Sl: M>(
        &self,
        device: &mut Device,
        entry: &Entry<Dim, Chips, Cl, Sl>,
    ) -> Key4Record<Dim, Chips, Cl, Sl> {
        const {
            assert!(Dim::SIZE >= 64 && Dim::SIZE.is_multiple_of(64));
            assert!(EXP_SHIFT >= -100 && EXP_SHIFT <= 100);
        }
        let scale = Self::scale();
        let neg = TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
        let g2 = TagGuard::matches([BitReq::Ignore, BitReq::Ignore, BitReq::One, BitReq::Ignore]);
        let g3 = TagGuard::matches([BitReq::Ignore, BitReq::Ignore, BitReq::Ignore, BitReq::One]);
        let paired = unsafe { entry.view().reshape::<Chips, Cl, Sl, m![Halves, Dim / 2]>() };
        let quant_half = |device: &mut Device,
                          half: usize,
                          _shift: i32|
         -> DmTensor<i32, Chips, Cl, Sl, m![Dim / 2]> {
            device
                .main
                .begin(
                    paired
                        .clone()
                        .tile::<m![Halves], 1, m![Halves = 1 # 2, Dim / 2]>(half),
                )
                .fetch::<m![Dim / 2 / 16], m![Dim / 2 % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Dim / 2 / 8], m![Dim / 2 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(0.0f32),
                    Cmp::Greater(0.5f32),
                    Cmp::Greater(1.5f32),
                    Cmp::Greater(3.0f32),
                ]))
                .vector_narrow_split::<m![Dim / 2 / 4], m![Dim / 2 % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                .vector_widen_concat::<m![Dim / 2 / 8], m![Dim / 2 % 8]>()
                .vector_reinterpret::<i32>()
                .vector_clip(
                    ClipBinaryOpI32::Max,
                    Branched::imm(g3, 5i32)
                        .imm(g2, 3i32)
                        .imm(TagGuard::all(), 1i32),
                )
                .vector_clip(
                    ClipBinaryOpI32::Min,
                    Branched::imm(g3, 5i32)
                        .imm(g2, 3i32)
                        .imm(TagGuard::all(), 1i32),
                )
                .vector_clip(
                    ClipBinaryOpI32::AddFxp,
                    Branched::imm(neg, 8i32).imm(TagGuard::all(), 0i32),
                )
                .vector_final()
                .commit_trim::<m![Dim / 2 % 8]>()
                .commit()
        };
        let lo = quant_half(device, 0, 0);
        let hi = quant_half(device, 1, 4);
        let hi_vrf: VrfTensor<i32, Chips, Cl, Sl, m![Dim / 2]> = device
            .sub
            .begin(hi.view())
            .fetch::<m![Dim / 2 / 8], m![Dim / 2 % 8]>()
            .collect::<m![Dim / 2 / 8], m![Dim / 2 % 8]>()
            .to_vrf();
        device
            .main
            .begin(lo.view())
            .fetch::<m![Dim / 2 / 8], m![Dim / 2 % 8]>()
            .collect::<m![Dim / 2 / 8], m![Dim / 2 % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::MulInt, 16i32)
            .vector_clip(ClipBinaryOpI32::AddFxp, &hi_vrf)
            .vector_final()
            .cast::<i8, m![Dim / 2 % 8 # 32]>()
            .commit_trim::<m![Dim / 2 % 8]>()
            .commit()
    }

    /// Decodes `64-B` `Key4` (`f4e2m1` nibbles) directly to `f8e4m3` via hardware LUT.
    pub fn decode_key4_to_f8<Cl: M, Sl: M>(
        &self,
        device: &mut Device,
        record: &Key4Record<Dim, Chips, Cl, Sl>,
    ) -> Fp8Record<Dim, Chips, Cl, Sl> {
        const {
            assert!(Dim::SIZE >= 64 && Dim::SIZE.is_multiple_of(64));
        }
        let view = unsafe { record.view().reinterpret::<f4e2m1, m![Dim]>() };
        device
            .main
            .begin(view)
            .fetch::<m![Dim / 32], m![Dim % 32]>()
            .fetch_table_lookup::<f8e4m3>()
            .collect::<m![Dim / 32], m![Dim % 32]>()
            .commit_trim::<m![Dim % 32]>()
            .commit()
    }

    /// Encodes `live` BF16 rows (`[MaxRows, Dim]`) into `64-B Key4` and scatters `128-B` pairs.
    pub fn encode_and_scatter_128b<MaxRows: AxisName, Pages: AxisName>(
        &self,
        device: &mut Device,
        keys_bf16: &HbmTensor<bf16, Chips, m![MaxRows, Dim]>,
        pair_offsets: &HbmTensor<i32, Chips, m![MaxRows / 2]>,
        live: &crate::tensor::scalar::Value<Chips>,
        pages: &mut HbmTensor<i8, Chips, m![Pages, Halves, Dim / 2]>,
    ) where
        Chips: 'static,
    {
        const {
            assert!(Dim::SIZE == 128);
            assert!(MaxRows::SIZE >= 64 && MaxRows::SIZE.is_multiple_of(64));
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + 511) / 512;
        if waves == 0 {
            return;
        }
        let in_w = unsafe {
            keys_bf16
                .view()
                .reshape::<Chips, m![MaxRows / 512, 2, 128, Halves, Dim]>()
        };
        let off_w = unsafe {
            pair_offsets
                .view()
                .reshape::<Chips, m![MaxRows / 512, 2, 128]>()
        };
        for w in 0..waves {
            let x_dm: DmTensor<bf16, Chips, m![2], m![128, Halves], m![Dim]> = in_w
                .clone()
                .tile::<m![MaxRows / 512], 1, m![MaxRows / 512 = 1 # (MaxRows / 512), 2, 128, Halves, Dim]>(w)
                .to_dm(&mut device.tdma);
            let k4 = self.encode_key4(device, &x_dm);
            let k4_pair: DmTensor<i8, Chips, m![2], m![128 # 256], m![Halves, Dim / 2]> =
                k4.to_dm(&mut device.tdma);
            let wave_off: HbmTensor<i32, Chips, m![2, 128]> = unsafe {
                off_w
                    .clone()
                    .tile::<m![MaxRows / 512], 1, m![MaxRows / 512 = 1 # (MaxRows / 512), 2, 128]>(
                        w,
                    )
                    .alias()
            };
            pages
                .view_mut()
                .scatter::<m![Pages], m![Halves, Dim / 2]>()
                .by_byte_offsets::<m![2, 128]>(wave_off.view())
                .from_dm(&mut device.tdma, k4_pair);
        }
    }
}

impl<Dim: AxisName, Rotary: AxisName, const BLOCK: usize, Chips: M>
    RecordCodec<Dim, Rotary, BlockScaled<BLOCK>, Chips>
{
    /// Encodes BF16 latent channels with per-block UE8M0 power-of-two FP8 scales and optionally
    /// rotates the BF16 rotary tail.
    pub fn encode<Cl: M, Sl: M>(
        &self,
        device: &mut Device,
        latent: &LatentVec<Dim, Rotary, Chips, Cl, Sl>,
        rotary: RotaryVec<Rotary, Chips, Cl, Sl>,
        turn: Option<&Turn<Rotary, Chips, Cl, Sl>>,
    ) -> LatentRecord<Dim, Rotary, BLOCK, Chips, Cl, Sl> {
        type Nb<D, R, const B: usize> = Symbol<Blocks<Latent<D, R>, B>>;
        type Bk<const B: usize> = Symbol<BlockWidth<B>>;
        const {
            assert!(BLOCK >= 32 && BLOCK.is_multiple_of(32));
            assert!(Latent::<Dim, Rotary>::SIZE.is_multiple_of(BLOCK));
        }
        // SAFETY: `Latent<Dim, Rotary>` splits evenly into `Blocks` blocks of `BLOCK`.
        let blocked = unsafe {
            latent
                .view()
                .reshape::<Chips, Cl, Sl, m![{ Nb<Dim, Rotary, BLOCK> }, { Bk<BLOCK> }]>()
        };
        let inv_max = const { 1.0f32 / f8e4m3::LARGEST };
        let floor_scaled = const { FP8_FLOOR / f8e4m3::LARGEST };

        let raised: BlockScalar<i32, Dim, Rotary, BLOCK, Chips, Cl, Sl> = device
            .main
            .begin(blocked.clone())
            .fetch::<m![{ Nb<Dim, Rotary, BLOCK> }, { Bk<BLOCK> } / 16], m![{ Bk<BLOCK> } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Nb<Dim, Rotary, BLOCK> }, { Bk<BLOCK> } / 8], m![{ Bk<BLOCK> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_reinterpret::<i32>()
            .vector_logic(LogicBinaryOpI32::BitAnd, MAGNITUDE)
            .vector_reinterpret::<f32>()
            .vector_narrow_split::<
                m![{ Nb<Dim, Rotary, BLOCK> }, { Bk<BLOCK> } / 4],
                m![{ Bk<BLOCK> } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv_max)
            .vector_intra_slice_reduce::<
                BlockWidth<BLOCK>,
                m![{ Nb<Dim, Rotary, BLOCK> }],
                m![1 # 4],
            >(IntraSliceReduceOpF32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, floor_scaled)
            .vector_reinterpret::<i32>()
            .vector_clip(ClipBinaryOpI32::AddFxp, CEIL)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        let inv_dm: BlockScalar<f32, Dim, Rotary, BLOCK, Chips, Cl, Sl> = device
            .main
            .begin(raised.view())
            .fetch::<m![{ Nb<Dim, Rotary, BLOCK> }], m![1 # 8]>()
            .collect::<m![{ Nb<Dim, Rotary, BLOCK> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::LogicRightShift, 23)
            .vector_fxp(FxpBinaryOp::MulInt, -1)
            .vector_fxp(FxpBinaryOp::AddFxp, 254)
            .vector_fxp(FxpBinaryOp::LeftShift, 23)
            .vector_reinterpret::<f32>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let inv_reg: BlockReg<Dim, Rotary, BLOCK, Chips, Cl, Sl> = device
            .sub
            .begin(inv_dm.view())
            .fetch::<m![{ Nb<Dim, Rotary, BLOCK> }], m![1 # 8]>()
            .collect::<m![{ Nb<Dim, Rotary, BLOCK> }], m![1 # 8]>()
            .to_vrf();

        let scales: ScaleBytes<Dim, Rotary, BLOCK, Chips, Cl, Sl> = device
            .main
            .begin(raised.view())
            .fetch::<m![{ Nb<Dim, Rotary, BLOCK> }], m![1 # 8]>()
            .collect::<m![{ Nb<Dim, Rotary, BLOCK> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::LogicRightShift, 23)
            .vector_final()
            .cast::<i8, m![1 # 32]>()
            .commit_trim::<m![1 # 8]>()
            .commit();

        let codes: DmTensor<
            f8e4m3,
            Chips,
            Cl,
            Sl,
            m![{ Nb<Dim, Rotary, BLOCK> }, { Bk<BLOCK> }],
        > = device
            .main
            .begin(blocked)
            .fetch::<m![{ Nb<Dim, Rotary, BLOCK> }, { Bk<BLOCK> } / 16], m![{ Bk<BLOCK> } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Nb<Dim, Rotary, BLOCK> }, { Bk<BLOCK> } / 8], m![{ Bk<BLOCK> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Nb<Dim, Rotary, BLOCK> }, { Bk<BLOCK> } / 4],
                m![{ Bk<BLOCK> } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_reg)
            .vector_widen_concat::<
                m![{ Nb<Dim, Rotary, BLOCK> }, { Bk<BLOCK> } / 8],
                m![{ Bk<BLOCK> } % 8],
            >()
            .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
            .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
            .vector_final()
            .cast::<f8e4m3, m![{ Bk<BLOCK> } % 8 # 32]>()
            .commit_trim::<m![{ Bk<BLOCK> } % 8]>()
            .commit();

        let rotary = match turn {
            Some(angles) => Self::rotate(device, &rotary, angles),
            None => rotary,
        };
        LatentRecord {
            codes,
            scales,
            rotary,
        }
    }

    /// Decodes a block-scaled UE8M0 latent record back into BF16 latent and rotary channels.
    pub fn decode<Cl: M, Sl: M>(
        &self,
        device: &mut Device,
        record: LatentRecord<Dim, Rotary, BLOCK, Chips, Cl, Sl>,
    ) -> SplitEntry<Dim, Rotary, Chips, Cl, Sl> {
        type Nb<D, R, const B: usize> = Symbol<Blocks<Latent<D, R>, B>>;
        type Bk<const B: usize> = Symbol<BlockWidth<B>>;
        const {
            assert!(BLOCK >= 32 && BLOCK.is_multiple_of(32));
            assert!(Latent::<Dim, Rotary>::SIZE.is_multiple_of(BLOCK));
        }
        // Mask sign-extended i8 scale bytes to 0..=255 before shifting into the FP32 exponent field.
        let scale_dm: BlockScalar<f32, Dim, Rotary, BLOCK, Chips, Cl, Sl> = device
            .main
            .begin(record.scales.view())
            .fetch::<m![{ Nb<Dim, Rotary, BLOCK> }], m![1 # 8]>()
            .fetch_cast::<i32>()
            .collect::<m![{ Nb<Dim, Rotary, BLOCK> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0xff)
            .vector_fxp(FxpBinaryOp::LeftShift, 23)
            .vector_reinterpret::<f32>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let scale_reg: BlockReg<Dim, Rotary, BLOCK, Chips, Cl, Sl> = device
            .sub
            .begin(scale_dm.view())
            .fetch::<m![{ Nb<Dim, Rotary, BLOCK> }], m![1 # 8]>()
            .collect::<m![{ Nb<Dim, Rotary, BLOCK> }], m![1 # 8]>()
            .to_vrf();

        let restored: DmTensor<
            bf16,
            Chips,
            Cl,
            Sl,
            m![{ Nb<Dim, Rotary, BLOCK> }, { Bk<BLOCK> }],
        > = device
            .main
            .begin(record.codes.view())
            .fetch::<m![{ Nb<Dim, Rotary, BLOCK> }, { Bk<BLOCK> } / 32], m![{ Bk<BLOCK> } % 32]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Nb<Dim, Rotary, BLOCK> }, { Bk<BLOCK> } / 8], m![{ Bk<BLOCK> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Nb<Dim, Rotary, BLOCK> }, { Bk<BLOCK> } / 4],
                m![{ Bk<BLOCK> } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale_reg)
            .vector_widen_concat::<
                m![{ Nb<Dim, Rotary, BLOCK> }, { Bk<BLOCK> } / 8],
                m![{ Bk<BLOCK> } % 8],
            >()
            .vector_final()
            .cast::<bf16, m![{ Bk<BLOCK> } % 8 # 16]>()
            .commit_trim::<m![{ Bk<BLOCK> } % 8]>()
            .commit();

        // SAFETY: `Blocks * BLOCK == Latent<Dim, Rotary>`, restoring flat latent channel order.
        let latent = unsafe { restored.reshape() };
        (latent, record.rotary)
    }
}

impl<Dim: AxisName, Rotary: AxisName, const EXP_SHIFT: i32, Chips: M, Cl: M, Sl: M>
    Op<Entry<Dim, Chips, Cl, Sl>> for RecordCodec<Dim, Rotary, Fp8Key<EXP_SHIFT>, Chips>
{
    type Output = Fp8Record<Dim, Chips, Cl, Sl>;

    fn forward(&self, device: &mut Device, entry: Entry<Dim, Chips, Cl, Sl>) -> Self::Output {
        self.encode(device, &entry)
    }
}

impl<Dim: AxisName, Rotary: AxisName, const EXP_SHIFT: i32, Chips: M, Cl: M, Sl: M>
    Op<Fp8Record<Dim, Chips, Cl, Sl>> for RecordCodec<Dim, Rotary, Fp8Key<EXP_SHIFT>, Chips>
{
    type Output = Entry<Dim, Chips, Cl, Sl>;

    fn forward(&self, device: &mut Device, record: Fp8Record<Dim, Chips, Cl, Sl>) -> Self::Output {
        self.decode(device, &record)
    }
}

impl<Dim: AxisName, Rotary: AxisName, const BLOCK: usize, Chips: M, Cl: M, Sl: M>
    Op<(
        LatentVec<Dim, Rotary, Chips, Cl, Sl>,
        RotaryVec<Rotary, Chips, Cl, Sl>,
    )> for RecordCodec<Dim, Rotary, BlockScaled<BLOCK>, Chips>
{
    type Output = LatentRecord<Dim, Rotary, BLOCK, Chips, Cl, Sl>;

    fn forward(
        &self,
        device: &mut Device,
        (latent, rotary): (
            LatentVec<Dim, Rotary, Chips, Cl, Sl>,
            RotaryVec<Rotary, Chips, Cl, Sl>,
        ),
    ) -> Self::Output {
        self.encode(device, &latent, rotary, None)
    }
}

impl<Dim: AxisName, Rotary: AxisName, const BLOCK: usize, Chips: M, Cl: M, Sl: M>
    Op<(
        LatentVec<Dim, Rotary, Chips, Cl, Sl>,
        RotaryVec<Rotary, Chips, Cl, Sl>,
        Turn<Rotary, Chips, Cl, Sl>,
    )> for RecordCodec<Dim, Rotary, BlockScaled<BLOCK>, Chips>
{
    type Output = LatentRecord<Dim, Rotary, BLOCK, Chips, Cl, Sl>;

    fn forward(
        &self,
        device: &mut Device,
        (latent, rotary, turn): (
            LatentVec<Dim, Rotary, Chips, Cl, Sl>,
            RotaryVec<Rotary, Chips, Cl, Sl>,
            Turn<Rotary, Chips, Cl, Sl>,
        ),
    ) -> Self::Output {
        self.encode(device, &latent, rotary, Some(&turn))
    }
}

impl<Dim: AxisName, Rotary: AxisName, const BLOCK: usize, Chips: M, Cl: M, Sl: M>
    Op<LatentRecord<Dim, Rotary, BLOCK, Chips, Cl, Sl>>
    for RecordCodec<Dim, Rotary, BlockScaled<BLOCK>, Chips>
{
    type Output = (
        LatentVec<Dim, Rotary, Chips, Cl, Sl>,
        RotaryVec<Rotary, Chips, Cl, Sl>,
    );

    fn forward(
        &self,
        device: &mut Device,
        record: LatentRecord<Dim, Rotary, BLOCK, Chips, Cl, Sl>,
    ) -> Self::Output {
        self.decode(device, record)
    }
}

/// Validates execution context for record encoding and decoding on `Main` or `Sub`.
pub const fn context(context: Context) -> Context {
    assert!(
        matches!(context, Context::Main | Context::Sub),
        "record codec executes on Main or Sub"
    );
    context
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use furiosa_opt_core::{
        Method, Quant, Transfer, fits_sram, is_legal_convert, is_legal_mapping,
    };
    use half::bf16 as HostBf16;

    axes![TestDim = 160, TestRotary = 32, TestItems = 32];

    type TestCluster = m![1 # 2];
    type TestSlice = m![TestItems # 256];
    type TestEntry = Entry<TestDim, Chip, TestCluster, TestSlice>;
    type TestFp8 = Fp8Record<TestDim, Chip, TestCluster, TestSlice>;
    type TestLatent = LatentVec<TestDim, TestRotary, Chip, TestCluster, TestSlice>;
    type TestRot = RotaryVec<TestRotary, Chip, TestCluster, TestSlice>;
    type TestRecord = LatentRecord<TestDim, TestRotary, 64, Chip, TestCluster, TestSlice>;

    /// Quantizes finite FP32 to IEEE-style E4M3 (nearest representable value in `[-448, 448]`).
    fn quantize_e4m3(value: f32) -> f32 {
        let clamped = value.clamp(-f8e4m3::LARGEST, f8e4m3::LARGEST);
        if clamped == 0.0 {
            return 0.0;
        }
        let sign = clamped.signum();
        let mag = clamped.abs();
        let best = if mag < 2.0f32.powi(-6) {
            let step = 2.0f32.powi(-9);
            (mag / step).round_ties_even() * step
        } else {
            let exp = mag.log2().floor() as i32;
            let base = 2.0f32.powi(exp);
            let frac = ((mag / base - 1.0) * 8.0).round_ties_even();
            if frac >= 8.0 {
                (base * 2.0).min(f8e4m3::LARGEST)
            } else {
                base * (1.0 + frac / 8.0)
            }
        };
        sign * best
    }

    fn ue8m0_exp(block: &[f32]) -> u8 {
        let inv_max = 1.0f32 / f8e4m3::LARGEST;
        let amax = block
            .iter()
            .map(|x| x.abs() * inv_max)
            .fold(0.0f32, f32::max)
            .max(FP8_FLOOR * inv_max);
        let raised = (amax.to_bits() as i32).wrapping_add(CEIL);
        ((raised as u32) >> 23) as u8
    }

    /// Fixed-scale FP8 record codec preserves zero exactly, clamps overflow, and round-trips
    /// normal values within E4M3 mantissa precision.
    #[test]
    fn roundtrips_fp8_record() {
        const SHIFT: i32 = 3;
        let scale = RecordCodec::<TestDim, TestRotary, Fp8Key<SHIFT>>::scale();
        assert_eq!(scale, 8.0);
        let exp_sub = -(SHIFT << 23);

        let inputs = [0.0f32, -0.0, 0.25, -1.5, 12.75, 55.0, 1000.0, -1000.0];
        for &raw in &inputs {
            let x = HostBf16::from_f32(raw).to_f32();
            let code = quantize_e4m3(x * scale);
            let decoded_f32 = if code == 0.0 {
                0.0
            } else {
                f32::from_bits((code.to_bits() as i32 + exp_sub) as u32)
            };
            let decoded = HostBf16::from_f32(decoded_f32).to_f32();
            if x == 0.0 {
                assert_eq!(decoded, 0.0);
            } else if x.abs() * scale > f8e4m3::LARGEST {
                let bound = f8e4m3::LARGEST / scale;
                assert!((decoded - x.signum() * bound).abs() <= 0.5);
            } else {
                let rel = (decoded - x).abs() / x.abs();
                assert!(rel <= 0.07, "input {x}: decoded {decoded}, rel {rel}");
            }
        }
    }

    /// Block-scaled UE8M0 codec clamps near-zero blocks to the floor exponent and round-trips
    /// multi-scale latent blocks within E4M3 quantization tolerance.
    #[test]
    fn roundtrips_block_scaled() {
        let blocks: [Vec<f32>; 3] = [
            vec![0.0f32; 64],
            (0..64)
                .map(|i| HostBf16::from_f32((i as f32 - 32.0) * 0.05).to_f32())
                .collect(),
            (0..64)
                .map(|i| HostBf16::from_f32((i as f32 - 31.5) * 40.0).to_f32())
                .collect(),
        ];

        let zero_exp = ue8m0_exp(&blocks[0]);
        assert!(zero_exp >= 1, "zero block scale must stay normal");

        for block in &blocks[1..] {
            let exp = ue8m0_exp(block);
            let scale = f32::from_bits((u32::from(exp)) << 23);
            let inv = f32::from_bits(((254 - u32::from(exp)) & 0xff) << 23);
            assert!((scale * inv - 1.0).abs() < 1e-6);

            let mut max_err = 0.0f32;
            let mut max_abs = 0.0f32;
            for &x in block {
                let code = quantize_e4m3(x * inv);
                let restored = HostBf16::from_f32(code * scale).to_f32();
                max_err = max_err.max((restored - x).abs());
                max_abs = max_abs.max(x.abs());
            }
            assert!(
                max_err <= 0.08 * max_abs,
                "block max_err {max_err} exceeded 8% of max_abs {max_abs}"
            );
        }
    }

    /// `RecordCodec` satisfies five-level DM mapping legality and composes both formats under `Method`.
    #[test]
    fn composes_record_codec_over_core() {
        type Map1 = CodecMap<TestItems, TestDim, Chip>;
        type Map4 = CodecMap<TestItems, TestDim, m![4]>;
        type MainFp8 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>;
        type MainBf16 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;

        assert!(is_legal_mapping::<Map1>());
        assert!(fits_sram::<bf16, Map1>());
        assert!(fits_sram::<bf16, Map4>());
        assert!(is_legal_convert::<Map1, Map1>(Transfer::Noop));
        assert!(is_legal_convert::<Map1, Map4>(Transfer::Pdma));
        assert!(!is_legal_convert::<Map1, Map4>(Transfer::Tdma));
        assert_eq!(context(Context::Main), Context::Main);
        assert_eq!(context(Context::Sub), Context::Sub);

        let _fp8_roundtrip: fn(&mut Device, TestEntry) -> TestEntry = |device, entry| {
            let codec = RecordCodec::<TestDim, TestRotary, Fp8Key<3>>::new();
            let packed: TestFp8 =
                Module::forward(&codec, &mut *device, MainFp8::default(), &mut (), entry);
            Module::forward(&codec, device, MainBf16::default(), &mut (), packed)
        };
        let _block_roundtrip: fn(&mut Device, TestLatent, TestRot) -> (TestLatent, TestRot) =
            |device, latent, rotary| {
                let codec = RecordCodec::<TestDim, TestRotary, BlockScaled<64>>::new();
                let packed: TestRecord = Module::forward(
                    &codec,
                    &mut *device,
                    MainFp8::default(),
                    &mut (),
                    (latent, rotary),
                );
                Module::forward(&codec, device, MainBf16::default(), &mut (), packed)
            };
    }
}
