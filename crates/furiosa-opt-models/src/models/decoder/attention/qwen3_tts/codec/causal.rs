//! Causal 1D dense convolution over time-major BF16 signals `[R, In] -> [R, Out]` for Qwen3-TTS's
//! speech decoder:
//! - Weights are pre-packed at load time into `[Tap, Out/OutBlock, In/InPart, Out%OutBlock, In%InPart]`
//!   so every slice loads ONE contiguous 18-24 KB burst from HBM instead of strided 96 B slices.
//! - Input channels use wide contiguous bursts (`InPart = min(In, 192)`: full-row for `Fifth=96`
//!   and `Fourth=192`, 384 B bursts for `Third=384` and `Second=768`), and outputs use wide
//!   `OutBlock = 96` (full-row for `Fifth`) or `64` (128 B aligned for `Fourth`/`Third`/`Second`).
//! - Taps accumulate in FP32 DM one tap at a time (`Tiles = 1` across all four residual blocks),
//!   followed by a single inter-slice reduction (when `In > 192`), bias add, optional residual add
//!   for `UnitTail`, and one final BF16 rounding.

use core::f32::consts::TAU;
use core::marker::PhantomData;
use core::mem;

use furiosa_opt_std::prelude::*;

use crate::load::{Context, Load, LoadError};
use crate::ops::pointwise::add::Add;
use crate::ops::pointwise::snake::Periodic;
use crate::ops::vector::Silu;
use crate::specialize::{SLICES, TRF};
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

/// Largest divisor of `R::SIZE` whose `[chunk, W::SIZE]` FP32 VRF tile fits `MAX_FLOATS`.
#[derive(Clone, Debug)]
struct VrfChunk<R, W, const MAX_FLOATS: usize>(PhantomData<(R, W)>);

impl<R: AxisName, W: AxisName, const MAX_FLOATS: usize> AxisName for VrfChunk<R, W, MAX_FLOATS> {
    const NAME: Ident = Ident::new("VrfChunk");
    const SIZE: usize = {
        let max_rows = MAX_FLOATS / W::SIZE;
        assert!(max_rows >= 1, "even a single row exceeds VRF float budget");
        let mut c = if R::SIZE < max_rows {
            R::SIZE
        } else {
            max_rows
        };
        while !R::SIZE.is_multiple_of(c) {
            c -= 1;
        }
        c
    };
}

/// Number of `VrfChunk` groups partitioning `R::SIZE`.
#[derive(Clone, Debug)]
struct VrfGroups<R, W, const MAX_FLOATS: usize>(PhantomData<(R, W)>);

impl<R: AxisName, W: AxisName, const MAX_FLOATS: usize> AxisName for VrfGroups<R, W, MAX_FLOATS> {
    const NAME: Ident = Ident::new("VrfGroups");
    const SIZE: usize = R::SIZE / VrfChunk::<R, W, MAX_FLOATS>::SIZE;
}

const SNAKE_INTEGER: u32 = 10;
const SNAKE_DROPPED: u32 = SNAKE_INTEGER + 1;

axes![
    Half = 2,
    Tap2 = 2,
    Tap3 = 3,
    Tap7 = 7,
    GateUpSplit = 2,
    SwiGluSplits = 8,
    Out8 = 8,
    Win14 = 14,
    OutRow240 = 240,
    OutExt246 = 246,
    OutGroups30 = 30,
    Row3 = 3,
    Four = 4,
    Pad8 = 8,
    Pad16 = 16,
    Pad32 = 32,
    Pad128 = 128,
    Pad160 = 160,
    Pad480 = 480,
    CopyTile24 = 24,
    CopyTile32 = 32
];

/// Cluster-count axis (`2` for 8-PE dual-cluster, `1` for 4-PE single-cluster).
#[derive(Clone, Debug)]
pub struct ClusterOf<const CL: usize>;

impl<const CL: usize> AxisName for ClusterOf<CL> {
    const NAME: Ident = Ident::new("ClusterOf");
    const SIZE: usize = {
        assert!(CL == 1 || CL == 2, "CL must be 1 (4-PE) or 2 (8-PE)");
        CL
    };
}

type Cl<const CL: usize> = Symbol<ClusterOf<CL>>;

const REGISTER: usize = TRF / mem::size_of::<bf16>();

/// Input channel chunk per slice: `96` for `Fifth` (full row, 1 chunk), `128` for `Expanded=4096`
/// (32 chunks), `64` for power-of-two widths (`Narrow=512 -> 8`, `Latent/Attention/Inner=1024 -> 16`),
/// and `48` for decoder residual widths (`Fourth=192 -> 4`, `Third=384 -> 8`, `Second=768 -> 16`).
#[derive(Clone, Debug)]
pub struct InPart<In>(PhantomData<In>);

impl<In: AxisName> AxisName for InPart<In> {
    const NAME: Ident = Ident::new("InPart");
    const SIZE: usize = {
        if In::SIZE <= 96 {
            assert!(In::SIZE.is_multiple_of(16), "In must be a multiple of 16");
            In::SIZE
        } else if In::SIZE == 4096 {
            128
        } else if In::SIZE == 3072 {
            96
        } else if In::SIZE == 1280 || In::SIZE == 640 {
            80
        } else if In::SIZE.is_multiple_of(64) && (In::SIZE / 64).is_power_of_two() {
            64
        } else {
            assert!(
                In::SIZE.is_multiple_of(48) && (In::SIZE / 48).is_power_of_two(),
                "In > 96 must be 4096 or a power-of-two multiple of 48 or 64"
            );
            48
        }
    };
}

/// Output channels computed per slice for ONE tap: largest multiple of 8 dividing `Out` whose
/// `block * InPart` weights fit one slice's TRF (`96` for `Fifth`, `64` for `Fourth`/`Third`/`Second`).
#[derive(Clone, Debug)]
pub struct OutBlock<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for OutBlock<In, Out> {
    const NAME: Ident = Ident::new("OutBlock");
    const SIZE: usize = {
        assert!(Out::SIZE.is_multiple_of(8));
        let part = InPart::<In>::SIZE;
        // Keep full TRF (`REGISTER = 32768`) for waveform residual/transpose layers (`InPart = 48/96`),
        // and cap to half TRF (`16384`, `OutBlock <= 256`) for `PreTransformer`/`decoder.0` (`InPart >= 64`)
        // so `gate_up (512 -> 2048)` packs `[gate(128), up(128)]` and `decoder.0` fits slice DM.
        let cap = if part >= 64
            && !(In::SIZE == 1024 && Out::SIZE == 6144)
            && !(In::SIZE == 4096 && Out::SIZE == 2048)
            && !(In::SIZE == 2048 && Out::SIZE == 4096)
        {
            REGISTER / 2
        } else {
            REGISTER
        };
        let mut block = Out::SIZE;
        while block * part > cap || Out::SIZE % block != 0 || !(Out::SIZE / block).is_power_of_two()
        {
            block -= 8;
            assert!(block > 0, "no output block fits TRF");
        }
        block
    };
}

/// Rows computed per slice within one cluster's `Tile` rows.
#[derive(Clone, Debug)]
pub struct RowGroup<In, Out, Tile>(PhantomData<(In, Out, Tile)>);

impl<In: AxisName, Out: AxisName, Tile: AxisName> AxisName for RowGroup<In, Out, Tile> {
    const NAME: Ident = Ident::new("RowGroup");
    const SIZE: usize = {
        let chunks = In::SIZE / InPart::<In>::SIZE;
        assert!(chunks.is_power_of_two());
        let others = (Out::SIZE / OutBlock::<In, Out>::SIZE) * chunks;
        assert!(
            others <= SLICES,
            "output blocks and input chunks exceed a cluster"
        );
        let mut groups = SLICES / others;
        while Tile::SIZE % groups != 0 {
            groups -= 1;
        }
        Tile::SIZE / groups
    };
}

/// Number of sequential `(Half * Tile)` tiles in `R`.
#[derive(Clone, Debug)]
pub struct Tiles<R, Tile, const CL: usize = 2>(PhantomData<(R, Tile)>);

impl<R: AxisName, Tile: AxisName, const CL: usize> AxisName for Tiles<R, Tile, CL> {
    const NAME: Ident = Ident::new("Tiles");
    const SIZE: usize = {
        assert!(
            R::SIZE.is_multiple_of(CL * Tile::SIZE),
            "rows must divide into whole cluster tiles"
        );
        R::SIZE / (CL * Tile::SIZE)
    };
}

type Part<In> = Symbol<InPart<In>>;
type Block<In, Out> = Symbol<OutBlock<In, Out>>;
type Rows<In, Out, Tile> = Symbol<RowGroup<In, Out, Tile>>;
type Within<In, Out> = m![Out % ({ Block<In, Out> })];
type Blocks<In, Out> = m![Out / ({ Block<In, Out> })];
type Chunks<In> = m![In / ({ Part<In> })];
type PartIn<In> = m![In % ({ Part<In> })];
type SubK<In> = m![In % ({ Part<In> }) / 16];
type FlitIn<In> = m![In % 16];
type FlitPad<In> = m![In % 16 # 16];
type Lanes<In, Out> = m![{ Within<In, Out> } / 8];
type Slices<In, Out, Tile> = m![[
    Tile / ({ Rows<In, Out, Tile> }),
    { Blocks<In, Out> },
    { Chunks<In> }
] # 256];
type Reduced<In, Out, Tile> = m![[
    Tile / ({ Rows<In, Out, Tile> }),
    { Blocks<In, Out> },
    1 # ({ Chunks<In> })
] # 256];
type Row<In, Out, Tile> = m![Tile % ({ Rows<In, Out, Tile> })];
type Time<In, Out, Tile> = m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }, { SubK<In> }];

/// Pre-packed weight tensor layout `[Tap, Out/OutBlock, In/InPart, Out%OutBlock, In%InPart]`.
pub type PackedWeight<In, Out, Tap> = HbmTensor<
    bf16,
    Chip,
    m![
        Tap,
        { Blocks<In, Out> },
        { Chunks<In> },
        { Within<In, Out> },
        { PartIn<In> }
    ],
>;

/// Weights and bias of a dense 1D causal convolution with `Tap` taps, pre-packed into slice-local
/// contiguous blocks `[Tap, Out/OutBlock, In/InPart, Out%OutBlock, In%InPart]`.
#[derive(DeviceSend)]
pub struct CausalConv<In: AxisName, Out: AxisName, Tap: AxisName> {
    pub weight: PackedWeight<In, Out, Tap>,
    pub bias: HbmTensor<f32, Chip, m![Out]>,
}

impl<In: AxisName, Out: AxisName, Tap: AxisName> CausalConv<In, Out, Tap> {
    /// Packs `[Out, Tap, In]` weights into slice-contiguous `[Tap, Blocks, Chunks, Within, PartIn]`
    /// and uploads weights + FP32 bias to HBM.
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize, usize) -> f32,
        bias_fn: impl Fn(usize) -> f32,
    ) -> Result<Self, LoadError> {
        let part = InPart::<In>::SIZE;
        let block = OutBlock::<In, Out>::SIZE;
        let chunks = In::SIZE / part;
        let blocks = Out::SIZE / block;
        let mut packed = Vec::with_capacity(Tap::SIZE * Out::SIZE * In::SIZE);
        for tap in 0..Tap::SIZE {
            for b in 0..blocks {
                for ch in 0..chunks {
                    for w in 0..block {
                        let out = b * block + w;
                        for p in 0..part {
                            let inp = ch * part + p;
                            packed.push(bf16::from_f32(coeff(out, tap, inp)));
                        }
                    }
                }
            }
        }
        let biases: Vec<f32> = (0..Out::SIZE).map(bias_fn).collect();
        Ok(Self {
            weight: HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![
                        Tap,
                        { Blocks<In, Out> },
                        { Chunks<In> },
                        { Within<In, Out> },
                        { PartIn<In> }
                    ],
                >::from_vec(packed),
            )?,
            bias: HbmTensor::load(cx, HostTensor::<f32, m![Out]>::from_vec(biases))?,
        })
    }
}

/// Shared tile-accumulation core for [`CausalLaunch`] and [`CausalResidualLaunch`].
fn run_causal<R, In, Out, Tap, Tile, const N: usize, const CL: usize>(
    device: &mut Device,
    conv: &CausalConv<In, Out, Tap>,
    windows: &[HbmTensor<bf16, Chip, m![R, In]>; N],
    residual: Option<&HbmTensor<bf16, Chip, m![R, Out]>>,
) -> HbmTensor<bf16, Chip, m![R, Out]>
where
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
{
    const {
        assert!(Tap::SIZE == N, "tap axis must match window count");
        assert!(Out::SIZE.is_multiple_of(8));
        assert!(
            R::SIZE == Tiles::<R, Tile, CL>::SIZE * CL * Tile::SIZE,
            "rows must match Tiles * 2 * Tile"
        );
    };
    type Count<R, Tile, const CL: usize> = Symbol<Tiles<R, Tile, CL>>;

    let bias_dm: DmTensor<
        f32,
        Chip,
        m![{ Cl<CL> }],
        Reduced<In, Out, Tile>,
        m![{ Within<In, Out> }],
    > = conv.bias.to_dm(&mut device.tdma);
    let bias: VrfTensor<
        f32,
        Chip,
        m![{ Cl<CL> }],
        Reduced<In, Out, Tile>,
        m![{ Within<In, Out> }],
    > = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![{ Lanes<In, Out> }], m![Out % 8]>()
        .collect::<m![{ Lanes<In, Out> }], m![Out % 8]>()
        .to_vrf();

    let weights: DmTensor<
        bf16,
        Chip,
        m![{ Cl<CL> }],
        Slices<In, Out, Tile>,
        m![Tap, { Within<In, Out> }, { PartIn<In> }],
    > = conv.weight.to_dm(&mut device.tdma);

    let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, Out]> =
        HbmTensor::new();

    for at in 0..Tiles::<R, Tile, CL>::SIZE {
        let mut acc: DmTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Slices<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
        > = DmTensor::new();

        #[unroll]
        for tap in 0..N {
            let register: TrfTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![Out % 8],
                m![{ Lanes<In, Out> }, { SubK<In> }, { FlitPad<In> }],
            > = device
                .sub
                .begin(
                    weights
                        .view()
                        .tile::<m![Tap], 1, m![Tap = 1 # Tap, { Within<In, Out> }, { PartIn<In> }]>(
                            tap,
                        ),
                )
                .fetch::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitIn<In>>()
                .collect::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitPad<In>>()
                .to_trf();

            // SAFETY: `R == Tiles * Half * Tile`, verified by const assertion above.
            let win_view: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In],
            > = unsafe { windows[tap].view().reshape() };
            let col_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { PartIn<In> }],
            > = win_view
                .tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    In
                ]>(at)
                .to_dm(&mut device.tdma);

            let partial: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = device
                .main
                .begin(col_dm.view())
                .fetch::<Time<In, Out, Tile>, FlitIn<In>>()
                .collect::<Time<In, Out, Tile>, FlitPad<In>>()
                .contract_outer::<Time<In, Out, Tile>, FlitPad<In>, _, _, _>(&register)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }]>()
                .contract_lane::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();

            acc = if tap == 0 {
                partial
            } else {
                Op::forward(&Add, &mut *device, (acc.view(), partial.view()))
            };
        }

        let result: DmTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Reduced<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
        > = if let Some(res) = residual {
            let biased: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = device
                .main
                .begin(acc.view())
                .fetch::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .collect::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .vector_init()
                .vector_inter_slice_reduce::<
                    Reduced<In, Out, Tile>,
                    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &bias)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();

            // SAFETY: `R == Tiles * Half * Tile`, verified by const assertion above.
            let res_view: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, Out],
            > = unsafe { res.view().reshape() };
            let res_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = res_view
                .tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    Out
                ]>(at)
                .to_dm(&mut device.tdma);
            let res_f32: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = device
                .main
                .begin(res_dm.view())
                .fetch::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();
            let sum_f32 = Op::forward(&Add, &mut *device, (biased.view(), res_f32.view()));
            device
                .main
                .begin(sum_f32.view())
                .fetch::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .collect::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit()
        } else {
            device
                .main
                .begin(acc.view())
                .fetch::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .collect::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .vector_init()
                .vector_inter_slice_reduce::<
                    Reduced<In, Out, Tile>,
                    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &bias)
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit()
        };

        result.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<Count<R, Tile, CL>, 1, m![
                { Count<R, Tile, CL> } = 1 #{!} ({ Count<R, Tile, CL> }),
                { Cl<CL> },
                Tile,
                Out
            ]>(at),
        );
    }

    // SAFETY: `Tiles * Half * Tile == R`, flattening the tile dims back to `[R, Out]`.
    unsafe { output.reshape() }
}

/// Fused `SnakeBeta -> 1x1 CausalConv -> bias -> residual add` with weights and SnakeBeta params
/// hoisted ONCE outside the tile loop and zero intermediate HBM roundtrip for the activation.
#[derive(DeviceSend)]
pub struct CausalSnakeResidualLaunch<
    'a,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const CL: usize = 2,
> {
    pub snake: &'a Periodic<In, Chip>,
    pub conv: &'a CausalConv<In, Out, Tap>,
    pub tile: PhantomData<Tile>,
}

impl<X, In: AxisName, Out: AxisName, Tap: AxisName, Tile: AxisName, const CL: usize> !Op<X>
    for CausalSnakeResidualLaunch<'_, In, Out, Tap, Tile, CL>
{
}

impl<
    'x,
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const CL: usize,
    E,
>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, Out]>,
        ),
        E,
        &mut (),
    > for CausalSnakeResidualLaunch<'_, In, Out, Tap, Tile, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (input, residual): (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, Out]>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Tap::SIZE == 1,
                "CausalSnakeResidualLaunch requires Tap1 (1x1)"
            );
            assert!(Out::SIZE.is_multiple_of(8));
            assert!(
                R::SIZE == Tiles::<R, Tile, CL>::SIZE * CL * Tile::SIZE,
                "rows must match Tiles * 2 * Tile"
            );
        };
        type Count<R, Tile, const CL: usize> = Symbol<Tiles<R, Tile, CL>>;

        let bias_dm: DmTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Reduced<In, Out, Tile>,
            m![{ Within<In, Out> }],
        > = self.conv.bias.to_dm(&mut device.tdma);
        let bias: VrfTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Reduced<In, Out, Tile>,
            m![{ Within<In, Out> }],
        > = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .collect::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .to_vrf();

        let load_param = |device: &mut Device, v: &HbmTensor<f32, Chip, m![In]>| {
            let dm: DmTensor<f32, Chip, m![{ Cl<CL> }], Slices<In, Out, Tile>, m![{ PartIn<In> }]> =
                v.to_dm(&mut device.tdma);
            device
                .sub
                .begin(dm.view())
                .fetch::<m![{ PartIn<In> } / 8], m![In % 8]>()
                .collect::<m![{ PartIn<In> } / 8], m![In % 8]>()
                .to_vrf::<m![{ PartIn<In> }]>()
        };
        let frequency = load_param(device, &self.snake.frequency);
        let scale = load_param(device, &self.snake.scale);
        let weight_p = load_param(device, &self.snake.weight);

        let w_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices<In, Out, Tile>,
            m![{ Within<In, Out> }, { PartIn<In> }],
        > = self
            .conv
            .weight
            .view()
            .tile::<m![Tap], 1, m![
                Tap = 1 # Tap,
                { Blocks<In, Out> },
                { Chunks<In> },
                { Within<In, Out> },
                { PartIn<In> }
            ]>(0)
            .to_dm(&mut device.tdma);
        let register: TrfTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices<In, Out, Tile>,
            m![Out % 8],
            m![{ Lanes<In, Out> }, { SubK<In> }, { FlitPad<In> }],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitIn<In>>()
            .collect::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitPad<In>>()
            .to_trf();
        drop(w_dm);

        // SAFETY: `R == Tiles * Half * Tile`, verified by const assertion above.
        let in_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In],
        > = unsafe { input.view().reshape() };
        let res_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, Out],
        > = unsafe { residual.view().reshape() };
        let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, Out]> =
            HbmTensor::new();

        for at in 0..Tiles::<R, Tile, CL>::SIZE {
            let col_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { PartIn<In> }],
            > = in_view
                .tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    In
                ]>(at)
                .to_dm(&mut device.tdma);

            let turns: DmTensor<
                i32,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { PartIn<In> }],
            > = device
                .main
                .begin(col_dm.view())
                .fetch::<m![{ Row<In, Out, Tile> }, { PartIn<In> } / 8], m![In % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Row<In, Out, Tile> }, { PartIn<In> } / 8], m![In % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Row<In, Out, Tile> }, { PartIn<In> } / 8, In % 8 / 4 % 2],
                    m![In % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &frequency)
                .vector_widen_concat::<m![{ Row<In, Out, Tile> }, { PartIn<In> } / 8], m![In % 8]>()
                .vector_fp_to_fxp(SNAKE_INTEGER)
                .vector_final()
                .commit_trim::<m![In % 8]>()
                .commit();

            // Fused Pass 2+3: `(cos(TAU * frac(turns)) * weight_p + scale) + col_dm -> bf16`,
            // eliminating the FP32 `term_f32` DM tensor and its extra pass.
            type XChk<In, Out, Tile> = Symbol<VrfChunk<RowGroup<In, Out, Tile>, InPart<In>, 1024>>;
            type XGrp<In, Out, Tile> = Symbol<VrfGroups<RowGroup<In, Out, Tile>, InPart<In>, 1024>>;
            // SAFETY: `XGrp * XChk == RowGroup`.
            let col_q: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ XGrp<In, Out, Tile> }, { XChk<In, Out, Tile> }, { PartIn<In> }],
            > = unsafe { col_dm.reshape() };
            let turns_q: DmTensor<
                i32,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ XGrp<In, Out, Tile> }, { XChk<In, Out, Tile> }, { PartIn<In> }],
            > = unsafe { turns.reshape() };
            let mut act_q: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ XGrp<In, Out, Tile> }, { XChk<In, Out, Tile> }, { PartIn<In> }],
            > = DmTensor::new();
            for c in 0..VrfGroups::<RowGroup<In, Out, Tile>, InPart<In>, 1024>::SIZE {
                let x_vrf: VrfTensor<
                    f32,
                    Chip,
                    m![{ Cl<CL> }],
                    Slices<In, Out, Tile>,
                    m![{ XChk<In, Out, Tile> }, { PartIn<In> }],
                > = device
                    .sub
                    .begin(col_q.view().tile::<XGrp<In, Out, Tile>, 1, m![
                        { XGrp<In, Out, Tile> } = 1 # ({ XGrp<In, Out, Tile> }),
                        { XChk<In, Out, Tile> },
                        { PartIn<In> }
                    ]>(c))
                    .fetch::<m![{ XChk<In, Out, Tile> }, { PartIn<In> } / 8], m![In % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ XChk<In, Out, Tile> }, { PartIn<In> } / 8], m![In % 8]>()
                    .to_vrf();
                device
                    .main
                    .begin(turns_q.view().tile::<
                        XGrp<In, Out, Tile>,
                        1,
                        m![
                            { XGrp<In, Out, Tile> } = 1 # ({ XGrp<In, Out, Tile> }),
                            { XChk<In, Out, Tile> },
                            { PartIn<In> }
                        ],
                    >(c))
                    .fetch::<m![{ XChk<In, Out, Tile> }, { PartIn<In> } / 8], m![In % 8]>()
                    .collect::<m![{ XChk<In, Out, Tile> }, { PartIn<In> } / 8], m![In % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::LeftShift, SNAKE_DROPPED as i32)
                    .vector_fxp(FxpBinaryOp::LogicRightShift, SNAKE_DROPPED as i32)
                    .vector_fxp_to_fp(SNAKE_INTEGER)
                    .vector_narrow_split::<
                        m![{ XChk<In, Out, Tile> }, { PartIn<In> } / 8, In % 8 / 4 % 2],
                        m![In % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), TAU)
                    .vector_fp_unary(FpUnaryOp::Cos)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &weight_p)
                    .vector_fp_binary(FpBinaryOp::AddF, &scale)
                    .vector_widen_concat::<
                        m![{ XChk<In, Out, Tile> }, { PartIn<In> } / 8],
                        m![In % 8],
                    >()
                    .vector_clip(ClipBinaryOpF32::Add, &x_vrf)
                    .vector_final()
                    .cast::<bf16, m![In % 8 # 16]>()
                    .commit_trim::<m![In % 8]>()
                    .commit_view(act_q.view_mut().tile::<
                        XGrp<In, Out, Tile>,
                        1,
                        m![
                            { XGrp<In, Out, Tile> } = 1 #{!} ({ XGrp<In, Out, Tile> }),
                            { XChk<In, Out, Tile> },
                            { PartIn<In> }
                        ],
                    >(c));
            }
            drop(col_q);
            drop(turns_q);
            // SAFETY: `XGrp * XChk == RowGroup`.
            let act_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { PartIn<In> }],
            > = unsafe { act_q.reshape() };

            // Prefetch residual DMA before contraction so TDMA overlaps with `device.main`.
            let res_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = res_view
                .tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    Out
                ]>(at)
                .to_dm(&mut device.tdma);

            let biased: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = device
                .main
                .begin(act_dm.view())
                .fetch::<Time<In, Out, Tile>, FlitIn<In>>()
                .collect::<Time<In, Out, Tile>, FlitPad<In>>()
                .contract_outer::<Time<In, Out, Tile>, FlitPad<In>, _, _, _>(&register)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }]>()
                .contract_lane::<
                    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
                    m![Out % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Reduced<In, Out, Tile>,
                    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &bias)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(act_dm);

            // Chunked VRF `biased + res_dm -> bf16` (1 pass, zero `Op::forward(&Add)`).
            type RChk<In, Out, Tile> =
                Symbol<VrfChunk<RowGroup<In, Out, Tile>, OutBlock<In, Out>, 1024>>;
            type RGrp<In, Out, Tile> =
                Symbol<VrfGroups<RowGroup<In, Out, Tile>, OutBlock<In, Out>, 1024>>;
            // SAFETY: `RGrp * RChk == RowGroup`.
            let biased_q: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ RGrp<In, Out, Tile> }, { RChk<In, Out, Tile> }, { Within<In, Out> }],
            > = unsafe { biased.reshape() };
            let res_q: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ RGrp<In, Out, Tile> }, { RChk<In, Out, Tile> }, { Within<In, Out> }],
            > = unsafe { res_dm.reshape() };
            let mut result_q: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ RGrp<In, Out, Tile> }, { RChk<In, Out, Tile> }, { Within<In, Out> }],
            > = DmTensor::new();
            for c in 0..VrfGroups::<RowGroup<In, Out, Tile>, OutBlock<In, Out>, 1024>::SIZE {
                let res_vrf: VrfTensor<
                    f32,
                    Chip,
                    m![{ Cl<CL> }],
                    Reduced<In, Out, Tile>,
                    m![{ RChk<In, Out, Tile> }, { Within<In, Out> }],
                > = device
                    .sub
                    .begin(res_q.view().tile::<RGrp<In, Out, Tile>, 1, m![
                        { RGrp<In, Out, Tile> } = 1 # ({ RGrp<In, Out, Tile> }),
                        { RChk<In, Out, Tile> },
                        { Within<In, Out> }
                    ]>(c))
                    .fetch::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                    .to_vrf();
                device
                    .main
                    .begin(biased_q.view().tile::<RGrp<In, Out, Tile>, 1, m![
                        { RGrp<In, Out, Tile> } = 1 # ({ RGrp<In, Out, Tile> }),
                        { RChk<In, Out, Tile> },
                        { Within<In, Out> }
                    ]>(c))
                    .fetch::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                    .collect::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpF32::Add, &res_vrf)
                    .vector_final()
                    .cast::<bf16, m![Out % 8 # 16]>()
                    .commit_trim::<m![Out % 8]>()
                    .commit_view(result_q.view_mut().tile::<RGrp<In, Out, Tile>, 1, m![
                        { RGrp<In, Out, Tile> } = 1 #{!} ({ RGrp<In, Out, Tile> }),
                        { RChk<In, Out, Tile> },
                        { Within<In, Out> }
                    ]>(c));
            }
            drop(biased_q);
            drop(res_q);
            // SAFETY: `RGrp * RChk == RowGroup`.
            let result: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = unsafe { result_q.reshape() };

            result.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 #{!} ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    Out
                ]>(at),
            );
        }

        // SAFETY: `Tiles * Half * Tile == R`, flattening the tile dims back to `[R, Out]`.
        unsafe { output.reshape() }
    }
}

/// 1-tap dense linear op (`[R, In] -> [R, Out]`) taking borrowed [`PackedWeight`] and FP32 bias
/// tensors directly (for runtime-indexed `Slice<PackedWeight<...>>` such as `lm_heads`).
#[derive(DeviceSend)]
pub struct CausalDense1Parts<
    'a,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const CL: usize = 2,
> {
    pub weight: &'a PackedWeight<In, Out, Tap>,
    pub bias: &'a HbmTensor<f32, Chip, m![Out]>,
    pub tile: PhantomData<Tile>,
}

impl<'x, R: AxisName, In: AxisName, Out: AxisName, Tap: AxisName, Tile: AxisName, const CL: usize>
    Op<&'x HbmTensor<bf16, Chip, m![R, In]>> for CausalDense1Parts<'_, In, Out, Tap, Tile, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chip, m![R, In]>,
    ) -> Self::Output {
        run_dense1::<R, In, Out, Tap, Tile, CL>(device, self.weight, self.bias, input, None)
    }
}

/// 1-tap dense linear/pointwise op (`[R, In] -> [R, Out]`) using [`CausalConv`] with weights
/// hoisted in TRF across all `Tiles`, callable directly inside larger single-launch kernels
/// (`PreTransformer`, `ConvNeXtLaunch`).
#[derive(DeviceSend)]
pub struct CausalDense1<
    'a,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const CL: usize = 2,
> {
    pub conv: &'a CausalConv<In, Out, Tap>,
    pub tile: PhantomData<Tile>,
}

impl<'x, R: AxisName, In: AxisName, Out: AxisName, Tap: AxisName, Tile: AxisName, const CL: usize>
    Op<&'x HbmTensor<bf16, Chip, m![R, In]>> for CausalDense1<'_, In, Out, Tap, Tile, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chip, m![R, In]>,
    ) -> Self::Output {
        run_dense1::<R, In, Out, Tap, Tile, CL>(
            device,
            &self.conv.weight,
            &self.conv.bias,
            input,
            None,
        )
    }
}

/// 1-tap dense linear/pointwise op with fused FP32 residual addition (`conv(x) + residual`).
#[derive(DeviceSend)]
pub struct CausalDense1Residual<
    'a,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const CL: usize = 2,
> {
    pub conv: &'a CausalConv<In, Out, Tap>,
    pub tile: PhantomData<Tile>,
}

impl<'x, R: AxisName, In: AxisName, Out: AxisName, Tap: AxisName, Tile: AxisName, const CL: usize>
    Op<(
        &'x HbmTensor<bf16, Chip, m![R, In]>,
        &'x HbmTensor<bf16, Chip, m![R, Out]>,
    )> for CausalDense1Residual<'_, In, Out, Tap, Tile, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, residual): (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, Out]>,
        ),
    ) -> Self::Output {
        run_dense1::<R, In, Out, Tap, Tile, CL>(
            device,
            &self.conv.weight,
            &self.conv.bias,
            input,
            Some(residual),
        )
    }
}

fn run_dense1<R, In, Out, Tap, Tile, const CL: usize>(
    device: &mut Device,
    weight: &PackedWeight<In, Out, Tap>,
    conv_bias: &HbmTensor<f32, Chip, m![Out]>,
    input: &HbmTensor<bf16, Chip, m![R, In]>,
    residual: Option<&HbmTensor<bf16, Chip, m![R, Out]>>,
) -> HbmTensor<bf16, Chip, m![R, Out]>
where
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
{
    const {
        assert!(Tap::SIZE == 1, "CausalDense1 requires Tap1");
        assert!(Out::SIZE.is_multiple_of(8));
        assert!(
            R::SIZE == Tiles::<R, Tile, CL>::SIZE * CL * Tile::SIZE,
            "rows must match Tiles * 2 * Tile"
        );
    };
    type Count<R, Tile, const CL: usize> = Symbol<Tiles<R, Tile, CL>>;

    let bias_dm: DmTensor<
        f32,
        Chip,
        m![{ Cl<CL> }],
        Reduced<In, Out, Tile>,
        m![{ Within<In, Out> }],
    > = conv_bias.to_dm(&mut device.tdma);
    let bias: VrfTensor<
        f32,
        Chip,
        m![{ Cl<CL> }],
        Reduced<In, Out, Tile>,
        m![{ Within<In, Out> }],
    > = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![{ Lanes<In, Out> }], m![Out % 8]>()
        .collect::<m![{ Lanes<In, Out> }], m![Out % 8]>()
        .to_vrf();

    let w_dm: DmTensor<
        bf16,
        Chip,
        m![{ Cl<CL> }],
        Slices<In, Out, Tile>,
        m![{ Within<In, Out> }, { PartIn<In> }],
    > = weight
        .view()
        .tile::<m![Tap], 1, m![
            Tap = 1 # Tap,
            { Blocks<In, Out> },
            { Chunks<In> },
            { Within<In, Out> },
            { PartIn<In> }
        ]>(0)
        .to_dm(&mut device.tdma);
    let register: TrfTensor<
        bf16,
        Chip,
        m![{ Cl<CL> }],
        Slices<In, Out, Tile>,
        m![Out % 8],
        m![{ Lanes<In, Out> }, { SubK<In> }, { FlitPad<In> }],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitIn<In>>()
        .collect::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitPad<In>>()
        .to_trf();
    drop(w_dm);

    // SAFETY: `R == Tiles * Half * Tile`, verified by const assertion above.
    let in_view: HbmTensorView<'_, bf16, Chip, m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In]> =
        unsafe { input.view().reshape() };
    let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, Out]> =
        HbmTensor::new();

    for at in 0..Tiles::<R, Tile, CL>::SIZE {
        let col_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { PartIn<In> }],
        > = in_view
            .tile::<Count<R, Tile, CL>, 1, m![
                { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                { Cl<CL> },
                Tile,
                In
            ]>(at)
            .to_dm(&mut device.tdma);

        let result: DmTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Reduced<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
        > = if let Some(res) = residual {
            // SAFETY: `R == Tiles * Half * Tile`.
            let res_view: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, Out],
            > = unsafe { res.view().reshape() };
            let res_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = res_view
                .tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    Out
                ]>(at)
                .to_dm(&mut device.tdma);

            let biased: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = device
                .main
                .begin(col_dm.view())
                .fetch::<Time<In, Out, Tile>, FlitIn<In>>()
                .collect::<Time<In, Out, Tile>, FlitPad<In>>()
                .contract_outer::<Time<In, Out, Tile>, FlitPad<In>, _, _, _>(&register)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }]>()
                .contract_lane::<
                    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
                    m![Out % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Reduced<In, Out, Tile>,
                    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &bias)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(col_dm);

            type RChk<In, Out, Tile> =
                Symbol<VrfChunk<RowGroup<In, Out, Tile>, OutBlock<In, Out>, 1024>>;
            type RGrp<In, Out, Tile> =
                Symbol<VrfGroups<RowGroup<In, Out, Tile>, OutBlock<In, Out>, 1024>>;
            // SAFETY: `RGrp * RChk == RowGroup`.
            let biased_q: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ RGrp<In, Out, Tile> }, { RChk<In, Out, Tile> }, { Within<In, Out> }],
            > = unsafe { biased.reshape() };
            let res_q: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ RGrp<In, Out, Tile> }, { RChk<In, Out, Tile> }, { Within<In, Out> }],
            > = unsafe { res_dm.reshape() };
            let mut out_q: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ RGrp<In, Out, Tile> }, { RChk<In, Out, Tile> }, { Within<In, Out> }],
            > = DmTensor::new();
            for c in 0..VrfGroups::<RowGroup<In, Out, Tile>, OutBlock<In, Out>, 1024>::SIZE {
                let res_vrf: VrfTensor<
                    f32,
                    Chip,
                    m![{ Cl<CL> }],
                    Reduced<In, Out, Tile>,
                    m![{ RChk<In, Out, Tile> }, { Within<In, Out> }],
                > = device
                    .sub
                    .begin(res_q.view().tile::<RGrp<In, Out, Tile>, 1, m![
                        { RGrp<In, Out, Tile> } = 1 # ({ RGrp<In, Out, Tile> }),
                        { RChk<In, Out, Tile> },
                        { Within<In, Out> }
                    ]>(c))
                    .fetch::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                    .to_vrf();
                device
                    .main
                    .begin(biased_q.view().tile::<RGrp<In, Out, Tile>, 1, m![
                        { RGrp<In, Out, Tile> } = 1 # ({ RGrp<In, Out, Tile> }),
                        { RChk<In, Out, Tile> },
                        { Within<In, Out> }
                    ]>(c))
                    .fetch::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                    .collect::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpF32::Add, &res_vrf)
                    .vector_final()
                    .cast::<bf16, m![Out % 8 # 16]>()
                    .commit_trim::<m![Out % 8]>()
                    .commit_view(out_q.view_mut().tile::<RGrp<In, Out, Tile>, 1, m![
                        { RGrp<In, Out, Tile> } = 1 #{!} ({ RGrp<In, Out, Tile> }),
                        { RChk<In, Out, Tile> },
                        { Within<In, Out> }
                    ]>(c));
            }
            drop(biased_q);
            drop(res_q);
            // SAFETY: `RGrp * RChk == RowGroup`.
            unsafe { out_q.reshape() }
        } else {
            let out: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = device
                .main
                .begin(col_dm.view())
                .fetch::<Time<In, Out, Tile>, FlitIn<In>>()
                .collect::<Time<In, Out, Tile>, FlitPad<In>>()
                .contract_outer::<Time<In, Out, Tile>, FlitPad<In>, _, _, _>(&register)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }]>()
                .contract_lane::<
                    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
                    m![Out % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Reduced<In, Out, Tile>,
                    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &bias)
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(col_dm);
            out
        };

        result.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<Count<R, Tile, CL>, 1, m![
                { Count<R, Tile, CL> } = 1 #{!} ({ Count<R, Tile, CL> }),
                { Cl<CL> },
                Tile,
                Out
            ]>(at),
        );
    }

    // SAFETY: `Tiles * Half * Tile == R`, flattening the tile dims back to `[R, Out]`.
    unsafe { output.reshape() }
}

/// 1-tap dense linear/pointwise op with fused single-pass `2 * GELU(x) = x * (1 + erf(x / sqrt(2)))`
/// epilogue in DM. Callers pair this with a `0.5` factor pre-baked into the consumer's weights.
#[derive(DeviceSend)]
pub struct CausalDense1Gelu2x<
    'a,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const CL: usize = 2,
> {
    pub conv: &'a CausalConv<In, Out, Tap>,
    pub tile: PhantomData<Tile>,
}

impl<'x, R: AxisName, In: AxisName, Out: AxisName, Tap: AxisName, Tile: AxisName, const CL: usize>
    Op<&'x HbmTensor<bf16, Chip, m![R, In]>> for CausalDense1Gelu2x<'_, In, Out, Tap, Tile, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chip, m![R, In]>,
    ) -> Self::Output {
        const {
            assert!(Tap::SIZE == 1, "CausalDense1Gelu2x requires Tap1");
            assert!(Out::SIZE.is_multiple_of(8));
            assert!(
                R::SIZE == Tiles::<R, Tile, CL>::SIZE * CL * Tile::SIZE,
                "rows must match Tiles * 2 * Tile"
            );
        };
        type Count<R, Tile, const CL: usize> = Symbol<Tiles<R, Tile, CL>>;

        let bias_dm: DmTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Reduced<In, Out, Tile>,
            m![{ Within<In, Out> }],
        > = self.conv.bias.to_dm(&mut device.tdma);
        let bias: VrfTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Reduced<In, Out, Tile>,
            m![{ Within<In, Out> }],
        > = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .collect::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .to_vrf();

        let w_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices<In, Out, Tile>,
            m![{ Within<In, Out> }, { PartIn<In> }],
        > = self
            .conv
            .weight
            .view()
            .tile::<m![Tap], 1, m![
                Tap = 1 # Tap,
                { Blocks<In, Out> },
                { Chunks<In> },
                { Within<In, Out> },
                { PartIn<In> }
            ]>(0)
            .to_dm(&mut device.tdma);
        let register: TrfTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices<In, Out, Tile>,
            m![Out % 8],
            m![{ Lanes<In, Out> }, { SubK<In> }, { FlitPad<In> }],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitIn<In>>()
            .collect::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitPad<In>>()
            .to_trf();
        drop(w_dm);

        // SAFETY: `R == Tiles * Half * Tile`, verified by const assertion above.
        let in_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In],
        > = unsafe { input.view().reshape() };
        let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, Out]> =
            HbmTensor::new();

        for at in 0..Tiles::<R, Tile, CL>::SIZE {
            let col_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { PartIn<In> }],
            > = in_view
                .tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    In
                ]>(at)
                .to_dm(&mut device.tdma);

            let biased: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = device
                .main
                .begin(col_dm.view())
                .fetch::<Time<In, Out, Tile>, FlitIn<In>>()
                .collect::<Time<In, Out, Tile>, FlitPad<In>>()
                .contract_outer::<Time<In, Out, Tile>, FlitPad<In>, _, _, _>(&register)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }]>()
                .contract_lane::<
                    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
                    m![Out % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Reduced<In, Out, Tile>,
                    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &bias)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(col_dm);

            let result: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = device
                .main
                .begin(biased.view())
                .fetch::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .collect::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }, Out % 8 / 4],
                    m![Out % 4],
                >()
                .vector_stash()
                .vector_fp_binary(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    core::f32::consts::FRAC_1_SQRT_2,
                )
                .vector_fp_unary(FpUnaryOp::Erf)
                .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
                .vector_fp_binary_with_mode(
                    FpBinaryOp::MulF(FpMulAlu::Mul1),
                    BinaryArgMode::Mode10,
                    Stash,
                )
                .vector_widen_concat::<
                    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
                    m![Out % 8],
                >()
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit();

            result.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 #{!} ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    Out
                ]>(at),
            );
        }

        // SAFETY: `Tiles * Half * Tile == R`, flattening the tile dims back to `[R, Out]`.
        unsafe { output.reshape() }
    }
}

/// Fused 1-tap `gate_up_proj + silu(gate) * up` in DM (`[R, In] -> [R, Out]`), where `DoubleOut`
/// has `2 * Out` channels packed per block as `[gate(half), up(half)]` with zero bias.
#[derive(DeviceSend)]
pub struct CausalDense1SwiGlu<
    'a,
    In: AxisName,
    DoubleOut: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const CL: usize = 2,
> {
    pub conv: &'a CausalConv<In, DoubleOut, Tap>,
    pub marker: PhantomData<(Out, Tile)>,
}

impl<
    'x,
    R: AxisName,
    In: AxisName,
    DoubleOut: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const CL: usize,
> Op<&'x HbmTensor<bf16, Chip, m![R, In]>>
    for CausalDense1SwiGlu<'_, In, DoubleOut, Out, Tap, Tile, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chip, m![R, In]>,
    ) -> Self::Output {
        const {
            assert!(Tap::SIZE == 1, "CausalDense1SwiGlu requires Tap1");
            assert!(DoubleOut::SIZE == 2 * Out::SIZE);
            assert!(OutBlock::<In, DoubleOut>::SIZE.is_multiple_of(16));
            assert!(
                R::SIZE == Tiles::<R, Tile, CL>::SIZE * CL * Tile::SIZE,
                "rows must match Tiles * 2 * Tile"
            );
        };
        type Count<R, Tile, const CL: usize> = Symbol<Tiles<R, Tile, CL>>;
        type HalfBlock<In, DoubleOut> = Symbol<HalfOutBlock<In, DoubleOut>>;
        type ReducedHalf<In, DoubleOut, Out, Tile> = m![[
            Tile / ({ Rows<In, DoubleOut, Tile> }),
            Out / ({ HalfBlock<In, DoubleOut> }),
            1 # ({ Chunks<In> })
        ] # 256];

        let w_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices<In, DoubleOut, Tile>,
            m![{ Within<In, DoubleOut> }, { PartIn<In> }],
        > = self
            .conv
            .weight
            .view()
            .tile::<m![Tap], 1, m![
                Tap = 1 # Tap,
                { Blocks<In, DoubleOut> },
                { Chunks<In> },
                { Within<In, DoubleOut> },
                { PartIn<In> }
            ]>(0)
            .to_dm(&mut device.tdma);
        let register: TrfTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices<In, DoubleOut, Tile>,
            m![DoubleOut % 8],
            m![{ Lanes<In, DoubleOut> }, { SubK<In> }, { FlitPad<In> }],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![DoubleOut % 8, { Lanes<In, DoubleOut> }, { SubK<In> }], FlitIn<In>>()
            .collect::<m![DoubleOut % 8, { Lanes<In, DoubleOut> }, { SubK<In> }], FlitPad<In>>()
            .to_trf();

        // SAFETY: `R == Tiles * Half * Tile`.
        let in_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In],
        > = unsafe { input.view().reshape() };
        let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, Out]> =
            HbmTensor::new();

        for at in 0..Tiles::<R, Tile, CL>::SIZE {
            let col_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, DoubleOut, Tile>,
                m![{ Row<In, DoubleOut, Tile> }, { PartIn<In> }],
            > = in_view
                .tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    In
                ]>(at)
                .to_dm(&mut device.tdma);

            let reduced: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, DoubleOut, Tile>,
                m![{ Row<In, DoubleOut, Tile> }, { Within<In, DoubleOut> }],
            > = device
                .main
                .begin(col_dm.view())
                .fetch::<Time<In, DoubleOut, Tile>, FlitIn<In>>()
                .collect::<Time<In, DoubleOut, Tile>, FlitPad<In>>()
                .contract_outer::<Time<In, DoubleOut, Tile>, FlitPad<In>, _, _, _>(&register)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row<In, DoubleOut, Tile> }, { Lanes<In, DoubleOut> }]>()
                .contract_lane::<
                    m![{ Row<In, DoubleOut, Tile> }, { Lanes<In, DoubleOut> }],
                    m![DoubleOut % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Reduced<In, DoubleOut, Tile>,
                    m![{ Row<In, DoubleOut, Tile> }, { Lanes<In, DoubleOut> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![DoubleOut % 8]>()
                .commit();
            drop(col_dm);

            // SAFETY: `DoubleOut / Block == Out / HalfBlock`, `Within == 2 * HalfBlock`, and
            // `Row` is a multiple of 8 (`SwiGluSplits`), keeping `up_vrf` <= 3 KB/slice.
            let gu: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                ReducedHalf<In, DoubleOut, Out, Tile>,
                m![
                    SwiGluSplits,
                    { Row<In, DoubleOut, Tile> } / 8,
                    GateUpSplit,
                    Out % ({ HalfBlock<In, DoubleOut> })
                ],
            > = unsafe { reduced.reshape() };

            let mut out_q: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                ReducedHalf<In, DoubleOut, Out, Tile>,
                m![
                    SwiGluSplits,
                    { Row<In, DoubleOut, Tile> } / 8,
                    Out % ({ HalfBlock<In, DoubleOut> })
                ],
            > = DmTensor::new();

            #[unroll]
            for q in 0..SwiGluSplits::SIZE {
                let up_vrf: VrfTensor<
                    f32,
                    Chip,
                    m![{ Cl<CL> }],
                    ReducedHalf<In, DoubleOut, Out, Tile>,
                    m![{ Row<In, DoubleOut, Tile> } / 8, Out % ({ HalfBlock<In, DoubleOut> })],
                > = device
                    .sub
                    .begin(
                        gu.view()
                            .tile::<m![SwiGluSplits], 1, m![
                                SwiGluSplits = 1 # 8,
                                { Row<In, DoubleOut, Tile> } / 8,
                                GateUpSplit,
                                Out % ({ HalfBlock<In, DoubleOut> })
                            ]>(q)
                            .tile::<m![GateUpSplit], 1, m![
                                SwiGluSplits = 1 # 8,
                                { Row<In, DoubleOut, Tile> } / 8,
                                GateUpSplit = 1 # 2,
                                Out % ({ HalfBlock<In, DoubleOut> })
                            ]>(1),
                    )
                    .fetch::<m![
                        { Row<In, DoubleOut, Tile> } / 8,
                        Out % ({ HalfBlock<In, DoubleOut> }) / 8
                    ], m![Out % 8]>()
                    .collect::<m![
                        { Row<In, DoubleOut, Tile> } / 8,
                        Out % ({ HalfBlock<In, DoubleOut> }) / 8
                    ], m![Out % 8]>()
                    .to_vrf();

                device
                    .main
                    .begin(
                        gu.view()
                            .tile::<m![SwiGluSplits], 1, m![
                                SwiGluSplits = 1 # 8,
                                { Row<In, DoubleOut, Tile> } / 8,
                                GateUpSplit,
                                Out % ({ HalfBlock<In, DoubleOut> })
                            ]>(q)
                            .tile::<m![GateUpSplit], 1, m![
                                SwiGluSplits = 1 # 8,
                                { Row<In, DoubleOut, Tile> } / 8,
                                GateUpSplit = 1 # 2,
                                Out % ({ HalfBlock<In, DoubleOut> })
                            ]>(0),
                    )
                    .fetch::<m![
                        { Row<In, DoubleOut, Tile> } / 8,
                        Out % ({ HalfBlock<In, DoubleOut> }) / 8
                    ], m![Out % 8]>()
                    .collect::<m![
                        { Row<In, DoubleOut, Tile> } / 8,
                        Out % ({ HalfBlock<In, DoubleOut> }) / 8
                    ], m![Out % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![
                        { Row<In, DoubleOut, Tile> } / 8,
                        Out % ({ HalfBlock<In, DoubleOut> }) / 4
                    ], m![Out % 4]>()
                    .vector_silu()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                    .vector_widen_concat::<m![
                        { Row<In, DoubleOut, Tile> } / 8,
                        Out % ({ HalfBlock<In, DoubleOut> }) / 8
                    ], m![Out % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Out % 8 # 16]>()
                    .commit_trim::<m![Out % 8]>()
                    .commit_view(out_q.view_mut().tile::<m![SwiGluSplits], 1, m![
                        SwiGluSplits = 1 #{!} 8,
                        { Row<In, DoubleOut, Tile> } / 8,
                        Out % ({ HalfBlock<In, DoubleOut> })
                    ]>(q));
            }

            // SAFETY: `SwiGluSplits * (Row / 8) == Row`.
            let result: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                ReducedHalf<In, DoubleOut, Out, Tile>,
                m![{ Row<In, DoubleOut, Tile> }, Out % ({ HalfBlock<In, DoubleOut> })],
            > = unsafe { out_q.reshape() };

            result.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 #{!} ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    Out
                ]>(at),
            );
        }

        // SAFETY: `Tiles * Half * Tile == R`.
        unsafe { output.reshape() }
    }
}

/// Half of `OutBlock<In, DoubleOut>` for fused `[gate, up]` SwiGLU projections.
#[derive(Clone, Debug)]
pub struct HalfOutBlock<In, DoubleOut>(PhantomData<(In, DoubleOut)>);

impl<In: AxisName, DoubleOut: AxisName> AxisName for HalfOutBlock<In, DoubleOut> {
    const NAME: Ident = Ident::new("HalfOutBlock");
    const SIZE: usize = OutBlock::<In, DoubleOut>::SIZE / 2;
}

/// Launches `CausalConv` over `N == Tap::SIZE` pre-windowed HBM slices `[R, In]` tiled by `Tile`
/// rows per cluster.
#[derive(DeviceSend)]
pub struct CausalLaunch<
    'a,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const N: usize,
    const CL: usize = 2,
> {
    pub conv: &'a CausalConv<In, Out, Tap>,
    pub tile: PhantomData<Tile>,
}

impl<X, In: AxisName, Out: AxisName, Tap: AxisName, Tile: AxisName, const N: usize, const CL: usize>
    !Op<X> for CausalLaunch<'_, In, Out, Tap, Tile, N, CL>
{
}

impl<
    'x,
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const N: usize,
    const CL: usize,
    E,
> Module<&'x [HbmTensor<bf16, Chip, m![R, In]>; N], E, &mut ()>
    for CausalLaunch<'_, In, Out, Tap, Tile, N, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        windows: &'x [HbmTensor<bf16, Chip, m![R, In]>; N],
    ) -> Self::Output {
        run_causal::<R, In, Out, Tap, Tile, N, CL>(device, self.conv, windows, None)
    }
}

/// Launches `CausalConv` with a fused FP32 residual addition (`conv(windows) + residual`),
/// eliminating the separate HBM `Add` roundtrip in [`super::UnitTail`].
#[derive(DeviceSend)]
pub struct CausalResidualLaunch<
    'a,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const N: usize,
    const CL: usize = 2,
> {
    pub conv: &'a CausalConv<In, Out, Tap>,
    pub tile: PhantomData<Tile>,
}

impl<X, In: AxisName, Out: AxisName, Tap: AxisName, Tile: AxisName, const N: usize, const CL: usize>
    !Op<X> for CausalResidualLaunch<'_, In, Out, Tap, Tile, N, CL>
{
}

impl<
    'x,
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const N: usize,
    const CL: usize,
    E,
>
    Module<
        (
            &'x [HbmTensor<bf16, Chip, m![R, In]>; N],
            &'x HbmTensor<bf16, Chip, m![R, Out]>,
        ),
        E,
        &mut (),
    > for CausalResidualLaunch<'_, In, Out, Tap, Tile, N, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (windows, residual): (
            &'x [HbmTensor<bf16, Chip, m![R, In]>; N],
            &'x HbmTensor<bf16, Chip, m![R, Out]>,
        ),
    ) -> Self::Output {
        run_causal::<R, In, Out, Tap, Tile, N, CL>(device, self.conv, windows, Some(residual))
    }
}

/// Fixed 48-channel input partition for grouped `3+3+1` 7-tap causal convolutions, allowing 3 taps
/// (`3 * 96 * 48 = 13,824 <= 16,384`) to fit simultaneously in each slice's TRF across all four
/// decoder blocks (`Second=768`, `Third=384`, `Fourth=192`, `Fifth=96`).
#[derive(Clone, Debug)]
pub struct InPart7<In>(PhantomData<In>);

impl<In: AxisName> AxisName for InPart7<In> {
    const NAME: Ident = Ident::new("InPart7");
    const SIZE: usize = {
        assert!(
            In::SIZE.is_multiple_of(48) && (In::SIZE / 48).is_power_of_two(),
            "In must be a power-of-two multiple of 48"
        );
        48
    };
}

/// Output channels per slice for grouped 3-tap contractions (`96` for every block -> coalesced
/// 192 B HBM writes and `3 * 96 * 48 = 13,824 <= REGISTER`).
#[derive(Clone, Debug)]
pub struct OutBlock7<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for OutBlock7<In, Out> {
    const NAME: Ident = Ident::new("OutBlock7");
    const SIZE: usize = {
        assert!(Out::SIZE.is_multiple_of(8));
        let trip = Tap3::SIZE * InPart7::<In>::SIZE;
        let mut block = Out::SIZE;
        while block * trip > REGISTER
            || Out::SIZE % block != 0
            || !(Out::SIZE / block).is_power_of_two()
        {
            block -= 8;
            assert!(block > 0, "no 3-tap output block fits TRF");
        }
        block
    };
}

/// Rows computed per slice for grouped 3-tap convolutions.
#[derive(Clone, Debug)]
pub struct RowGroup7<In, Out, Tile>(PhantomData<(In, Out, Tile)>);

impl<In: AxisName, Out: AxisName, Tile: AxisName> AxisName for RowGroup7<In, Out, Tile> {
    const NAME: Ident = Ident::new("RowGroup7");
    const SIZE: usize = {
        let chunks = In::SIZE / InPart7::<In>::SIZE;
        assert!(chunks.is_power_of_two());
        let others = (Out::SIZE / OutBlock7::<In, Out>::SIZE) * chunks;
        assert!(
            others <= SLICES,
            "output blocks and input chunks exceed a cluster"
        );
        let mut groups = SLICES / others;
        while Tile::SIZE % groups != 0 {
            groups -= 1;
        }
        Tile::SIZE / groups
    };
}

type Part7<In> = Symbol<InPart7<In>>;
type Block7<In, Out> = Symbol<OutBlock7<In, Out>>;
type Rows7<In, Out, Tile> = Symbol<RowGroup7<In, Out, Tile>>;
type Within7<In, Out> = m![Out % ({ Block7<In, Out> })];
type Blocks7<In, Out> = m![Out / ({ Block7<In, Out> })];
type Chunks7<In> = m![In / ({ Part7<In> })];
type PartIn7<In> = m![In % ({ Part7<In> })];
type SubK7<In> = m![In % ({ Part7<In> }) / 16];
type Lanes7<In, Out> = m![{ Within7<In, Out> } / 8];
type Slices7<In, Out, Tile> = m![[
    Tile / ({ Rows7<In, Out, Tile> }),
    { Blocks7<In, Out> },
    { Chunks7<In> }
] # 256];
type Reduced7<In, Out, Tile> = m![[
    Tile / ({ Rows7<In, Out, Tile> }),
    { Blocks7<In, Out> },
    1 # ({ Chunks7<In> })
] # 256];
type Row7<In, Out, Tile> = m![Tile % ({ Rows7<In, Out, Tile> })];
type Time7Triple<In, Out, Tile> =
    m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }, Tap3, { SubK7<In> }];
type Time7Single<In, Out, Tile> = m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }, { SubK7<In> }];

/// Pre-packed `3+3+1` grouped 7-tap causal convolution weights. Packing 3 taps into one TRF load
/// cuts contractions per tile from 7 to 3 and FP32 DM `Add` passes from 6 to 2 (-67%).
#[derive(DeviceSend)]
pub struct CausalConv7<In: AxisName, Out: AxisName> {
    pub g0: HbmTensor<
        bf16,
        Chip,
        m![{ Blocks7<In, Out> }, { Chunks7<In> }, { Within7<In, Out> }, Tap3, { PartIn7<In> }],
    >,
    pub g1: HbmTensor<
        bf16,
        Chip,
        m![{ Blocks7<In, Out> }, { Chunks7<In> }, { Within7<In, Out> }, Tap3, { PartIn7<In> }],
    >,
    pub g2: HbmTensor<
        bf16,
        Chip,
        m![{ Blocks7<In, Out> }, { Chunks7<In> }, { Within7<In, Out> }, { PartIn7<In> }],
    >,
    pub bias: HbmTensor<f32, Chip, m![Out]>,
}

impl<In: AxisName, Out: AxisName> CausalConv7<In, Out> {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize, usize) -> f32,
        bias_fn: impl Fn(usize) -> f32,
    ) -> Result<Self, LoadError> {
        let part = InPart7::<In>::SIZE;
        let block = OutBlock7::<In, Out>::SIZE;
        let chunks = In::SIZE / part;
        let blocks = Out::SIZE / block;
        let pack_triple = |tap_base: usize| {
            let mut v = Vec::with_capacity(Tap3::SIZE * Out::SIZE * In::SIZE);
            for b in 0..blocks {
                for ch in 0..chunks {
                    for w in 0..block {
                        let out = b * block + w;
                        for t in 0..Tap3::SIZE {
                            for p in 0..part {
                                let inp = ch * part + p;
                                v.push(bf16::from_f32(coeff(out, tap_base + t, inp)));
                            }
                        }
                    }
                }
            }
            v
        };
        let mut g2 = Vec::with_capacity(Out::SIZE * In::SIZE);
        for b in 0..blocks {
            for ch in 0..chunks {
                for w in 0..block {
                    let out = b * block + w;
                    for p in 0..part {
                        let inp = ch * part + p;
                        g2.push(bf16::from_f32(coeff(out, 6, inp)));
                    }
                }
            }
        }
        let biases: Vec<f32> = (0..Out::SIZE).map(bias_fn).collect();
        Ok(Self {
            g0: HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![
                        { Blocks7<In, Out> },
                        { Chunks7<In> },
                        { Within7<In, Out> },
                        Tap3,
                        { PartIn7<In> }
                    ],
                >::from_vec(pack_triple(0)),
            )?,
            g1: HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![
                        { Blocks7<In, Out> },
                        { Chunks7<In> },
                        { Within7<In, Out> },
                        Tap3,
                        { PartIn7<In> }
                    ],
                >::from_vec(pack_triple(3)),
            )?,
            g2: HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![{ Blocks7<In, Out> }, { Chunks7<In> }, { Within7<In, Out> }, { PartIn7<In> }],
                >::from_vec(g2),
            )?,
            bias: HbmTensor::load(cx, HostTensor::<f32, m![Out]>::from_vec(biases))?,
        })
    }
}

/// Launches [`CausalConv7`] with `3+3+1` grouped TRF contractions.
#[derive(DeviceSend)]
pub struct CausalLaunch7<'a, In: AxisName, Out: AxisName, Tile: AxisName, const CL: usize = 2> {
    pub conv: &'a CausalConv7<In, Out>,
    pub tile: PhantomData<Tile>,
}

impl<X, In: AxisName, Out: AxisName, Tile: AxisName, const CL: usize> !Op<X>
    for CausalLaunch7<'_, In, Out, Tile, CL>
{
}

impl<'x, R: AxisName, In: AxisName, Out: AxisName, Tile: AxisName, const CL: usize, E>
    Module<&'x [HbmTensor<bf16, Chip, m![R, In]>; 7], E, &mut ()>
    for CausalLaunch7<'_, In, Out, Tile, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        windows: &'x [HbmTensor<bf16, Chip, m![R, In]>; 7],
    ) -> Self::Output {
        const {
            assert!(Out::SIZE.is_multiple_of(8));
            assert!(
                R::SIZE == Tiles::<R, Tile, CL>::SIZE * CL * Tile::SIZE,
                "rows must match Tiles * 2 * Tile"
            );
        };
        type Count<R, Tile, const CL: usize> = Symbol<Tiles<R, Tile, CL>>;

        let bias_dm: DmTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Reduced7<In, Out, Tile>,
            m![{ Within7<In, Out> }],
        > = self.conv.bias.to_dm(&mut device.tdma);
        let bias: VrfTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Reduced7<In, Out, Tile>,
            m![{ Within7<In, Out> }],
        > = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![{ Lanes7<In, Out> }], m![Out % 8]>()
            .collect::<m![{ Lanes7<In, Out> }], m![Out % 8]>()
            .to_vrf();

        let w0_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices7<In, Out, Tile>,
            m![{ Within7<In, Out> }, Tap3, { PartIn7<In> }],
        > = self.conv.g0.to_dm(&mut device.tdma);
        let w1_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices7<In, Out, Tile>,
            m![{ Within7<In, Out> }, Tap3, { PartIn7<In> }],
        > = self.conv.g1.to_dm(&mut device.tdma);
        let w2_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices7<In, Out, Tile>,
            m![{ Within7<In, Out> }, { PartIn7<In> }],
        > = self.conv.g2.to_dm(&mut device.tdma);

        let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, Out]> =
            HbmTensor::new();

        for at in 0..Tiles::<R, Tile, CL>::SIZE {
            // Group 0: taps 0..3 in one TRF contraction.
            let reg0: TrfTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![Out % 8],
                m![{ Lanes7<In, Out> }, Tap3, { SubK7<In> }, { FlitPad<In> }],
            > = device
                .sub
                .begin(w0_dm.view())
                .fetch::<m![Out % 8, { Lanes7<In, Out> }, Tap3, { SubK7<In> }], FlitIn<In>>()
                .collect::<m![Out % 8, { Lanes7<In, Out> }, Tap3, { SubK7<In> }], FlitPad<In>>()
                .to_trf();

            let mut col0: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![Tap3, { Row7<In, Out, Tile> }, { PartIn7<In> }],
            > = DmTensor::new();
            #[unroll]
            for t in 0..3 {
                // SAFETY: `R == Tiles * Half * Tile`, verified by const assertion above.
                let wv: HbmTensorView<
                    '_,
                    bf16,
                    Chip,
                    m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In],
                > = unsafe { windows[t].view().reshape() };
                wv.tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    In
                ]>(at)
                    .to_dm_view(
                        &mut device.tdma,
                        col0.view_mut().tile::<m![Tap3], 1, m![
                            Tap3 = 1 #{!} 3,
                            { Row7<In, Out, Tile> },
                            { PartIn7<In> }
                        ]>(t),
                    );
            }
            let p0: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![{ Row7<In, Out, Tile> }, { Within7<In, Out> }],
            > = device
                .main
                .begin(col0.view())
                .fetch::<Time7Triple<In, Out, Tile>, FlitIn<In>>()
                .collect::<Time7Triple<In, Out, Tile>, FlitPad<In>>()
                .contract_outer::<Time7Triple<In, Out, Tile>, FlitPad<In>, _, _, _>(&reg0)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }]>()
                .contract_lane::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }], m![Out % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();

            // Group 1: taps 3..6 in one TRF contraction.
            let reg1: TrfTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![Out % 8],
                m![{ Lanes7<In, Out> }, Tap3, { SubK7<In> }, { FlitPad<In> }],
            > = device
                .sub
                .begin(w1_dm.view())
                .fetch::<m![Out % 8, { Lanes7<In, Out> }, Tap3, { SubK7<In> }], FlitIn<In>>()
                .collect::<m![Out % 8, { Lanes7<In, Out> }, Tap3, { SubK7<In> }], FlitPad<In>>()
                .to_trf();

            let mut col1: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![Tap3, { Row7<In, Out, Tile> }, { PartIn7<In> }],
            > = DmTensor::new();
            #[unroll]
            for t in 0..3 {
                // SAFETY: `R == Tiles * Half * Tile`, verified by const assertion above.
                let wv: HbmTensorView<
                    '_,
                    bf16,
                    Chip,
                    m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In],
                > = unsafe { windows[3 + t].view().reshape() };
                wv.tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    In
                ]>(at)
                    .to_dm_view(
                        &mut device.tdma,
                        col1.view_mut().tile::<m![Tap3], 1, m![
                            Tap3 = 1 #{!} 3,
                            { Row7<In, Out, Tile> },
                            { PartIn7<In> }
                        ]>(t),
                    );
            }
            let p1: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![{ Row7<In, Out, Tile> }, { Within7<In, Out> }],
            > = device
                .main
                .begin(col1.view())
                .fetch::<Time7Triple<In, Out, Tile>, FlitIn<In>>()
                .collect::<Time7Triple<In, Out, Tile>, FlitPad<In>>()
                .contract_outer::<Time7Triple<In, Out, Tile>, FlitPad<In>, _, _, _>(&reg1)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }]>()
                .contract_lane::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }], m![Out % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();
            let acc01 = Op::forward(&Add, &mut *device, (p0.view(), p1.view()));

            // Group 2: tap 6.
            let reg2: TrfTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![Out % 8],
                m![{ Lanes7<In, Out> }, { SubK7<In> }, { FlitPad<In> }],
            > = device
                .sub
                .begin(w2_dm.view())
                .fetch::<m![Out % 8, { Lanes7<In, Out> }, { SubK7<In> }], FlitIn<In>>()
                .collect::<m![Out % 8, { Lanes7<In, Out> }, { SubK7<In> }], FlitPad<In>>()
                .to_trf();
            // SAFETY: `R == Tiles * Half * Tile`, verified by const assertion above.
            let wv6: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In],
            > = unsafe { windows[6].view().reshape() };
            let col2: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![{ Row7<In, Out, Tile> }, { PartIn7<In> }],
            > = wv6
                .tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    In
                ]>(at)
                .to_dm(&mut device.tdma);
            let p2: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![{ Row7<In, Out, Tile> }, { Within7<In, Out> }],
            > = device
                .main
                .begin(col2.view())
                .fetch::<Time7Single<In, Out, Tile>, FlitIn<In>>()
                .collect::<Time7Single<In, Out, Tile>, FlitPad<In>>()
                .contract_outer::<Time7Single<In, Out, Tile>, FlitPad<In>, _, _, _>(&reg2)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }]>()
                .contract_lane::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }], m![Out % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();
            let acc = Op::forward(&Add, &mut *device, (acc01.view(), p2.view()));

            let result: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Reduced7<In, Out, Tile>,
                m![{ Row7<In, Out, Tile> }, { Within7<In, Out> }],
            > = device
                .main
                .begin(acc.view())
                .fetch::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }], m![Out % 8]>()
                .collect::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }], m![Out % 8]>()
                .vector_init()
                .vector_inter_slice_reduce::<
                    Reduced7<In, Out, Tile>,
                    m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }, Out % 8 / 4],
                    m![Out % 4],
                >()
                .vector_fp_binary(FpBinaryOp::AddF, &bias)
                .vector_widen_concat::<
                    m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }],
                    m![Out % 8],
                >()
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit();

            result.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 #{!} ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    Out
                ]>(at),
            );
        }

        // SAFETY: `Tiles * Half * Tile == R`, flattening the tile dims back to `[R, Out]`.
        unsafe { output.reshape() }
    }
}

/// Extended per-slice row count holding `H = 6 * D` leading causal halo rows plus `RW = RowGroup7`
/// body rows.
#[derive(Clone, Debug)]
pub struct ExtRow7<const H: usize, const RW: usize>;

impl<const H: usize, const RW: usize> AxisName for ExtRow7<H, RW> {
    const NAME: Ident = Ident::new("ExtRow7");
    const SIZE: usize = RW + H;
}

type Ext7<const H: usize, const RW: usize> = Symbol<ExtRow7<H, RW>>;

/// Chunked fused SnakeBeta Pass 2+3: `(cos(TAU * frac(turns)) * weight_p + scale) + input -> bf16`
/// committed directly into `act_dm[offset..offset+N]` without materializing an FP32 `term_f32` DM tensor.
#[allow(clippy::too_many_arguments)]
fn snake_pass2_chunked<
    In: AxisName,
    P: AxisName,
    Sl: M,
    const H: usize,
    const RW: usize,
    const N: usize,
    const C: usize,
    const CL: usize,
>(
    device: &mut Device,
    input: DmTensor<
        bf16,
        Chip,
        m![{ Cl<CL> }],
        Sl,
        m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> })],
    >,
    turns: DmTensor<
        i32,
        Chip,
        m![{ Cl<CL> }],
        Sl,
        m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> })],
    >,
    scale: &VrfTensor<f32, Chip, m![{ Cl<CL> }], Sl, m![In % ({ Symbol<P> })]>,
    weight_p: &VrfTensor<f32, Chip, m![{ Cl<CL> }], Sl, m![In % ({ Symbol<P> })]>,
    act_dm: &mut DmTensor<
        bf16,
        Chip,
        m![{ Cl<CL> }],
        Sl,
        m![{ Ext7<H, RW> }, In % ({ Symbol<P> })],
    >,
    offset: usize,
) {
    const {
        assert!(N.is_multiple_of(C));
    }
    for c in 0..(N / C) {
        let x_vrf: VrfTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Sl,
            m![{ Ext7<H, RW> } = { C }, In % ({ Symbol<P> })],
        > = device
            .sub
            .begin(input.view().tile::<
                m![{ Ext7<H, RW> } = { N }],
                C,
                m![{ Ext7<H, RW> } = { C } # { N }, In % ({ Symbol<P> })],
            >(c * C))
            .fetch::<m![{ Ext7<H, RW> } = { C }, In % ({ Symbol<P> }) / 8], m![In % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Ext7<H, RW> } = { C }, In % ({ Symbol<P> }) / 8], m![In % 8]>()
            .to_vrf();
        device
            .main
            .begin(turns.view().tile::<
                m![{ Ext7<H, RW> } = { N }],
                C,
                m![{ Ext7<H, RW> } = { C } # { N }, In % ({ Symbol<P> })],
            >(c * C))
            .fetch::<m![{ Ext7<H, RW> } = { C }, In % ({ Symbol<P> }) / 8], m![In % 8]>()
            .collect::<m![{ Ext7<H, RW> } = { C }, In % ({ Symbol<P> }) / 8], m![In % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::LeftShift, SNAKE_DROPPED as i32)
            .vector_fxp(FxpBinaryOp::LogicRightShift, SNAKE_DROPPED as i32)
            .vector_fxp_to_fp(SNAKE_INTEGER)
            .vector_narrow_split::<
                m![{ Ext7<H, RW> } = { C }, In % ({ Symbol<P> }) / 8, In % 8 / 4 % 2],
                m![In % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), TAU)
            .vector_fp_unary(FpUnaryOp::Cos)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight_p)
            .vector_fp_binary(FpBinaryOp::AddF, scale)
            .vector_widen_concat::<
                m![{ Ext7<H, RW> } = { C }, In % ({ Symbol<P> }) / 8],
                m![In % 8],
            >()
            .vector_clip(ClipBinaryOpF32::Add, &x_vrf)
            .vector_final()
            .cast::<bf16, m![In % 8 # 16]>()
            .commit_trim::<m![In % 8]>()
            .commit_view(act_dm.view_mut().tile::<
                Ext7<H, RW>,
                C,
                m![{ Ext7<H, RW> } = { C } #{!} ({ Ext7<H, RW> }), In % ({ Symbol<P> })],
            >(offset + c * C));
    }
    drop(input);
    drop(turns);
}

/// In-DM `SnakeBeta` over `[N, In % P]` slices committed directly into `act_dm[offset..offset+N]`.
#[allow(clippy::too_many_arguments)]
fn snake_into_ext<
    In: AxisName,
    P: AxisName,
    Sl: M,
    const H: usize,
    const RW: usize,
    const N: usize,
    const CL: usize,
>(
    device: &mut Device,
    input: DmTensor<
        bf16,
        Chip,
        m![{ Cl<CL> }],
        Sl,
        m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> })],
    >,
    frequency: &VrfTensor<f32, Chip, m![{ Cl<CL> }], Sl, m![In % ({ Symbol<P> })]>,
    scale: &VrfTensor<f32, Chip, m![{ Cl<CL> }], Sl, m![In % ({ Symbol<P> })]>,
    weight_p: &VrfTensor<f32, Chip, m![{ Cl<CL> }], Sl, m![In % ({ Symbol<P> })]>,
    act_dm: &mut DmTensor<
        bf16,
        Chip,
        m![{ Cl<CL> }],
        Sl,
        m![{ Ext7<H, RW> }, In % ({ Symbol<P> })],
    >,
    offset: usize,
) {
    let turns: DmTensor<
        i32,
        Chip,
        m![{ Cl<CL> }],
        Sl,
        m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> })],
    > = device
        .main
        .begin(input.view())
        .fetch::<m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> }) / 8], m![In % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> }) / 8], m![In % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> }) / 8, In % 8 / 4 % 2],
            m![In % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), frequency)
        .vector_widen_concat::<m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> }) / 8], m![In % 8]>()
        .vector_fp_to_fxp(SNAKE_INTEGER)
        .vector_final()
        .commit_trim::<m![In % 8]>()
        .commit();

    if const { N <= 20 } {
        let x_vrf: VrfTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Sl,
            m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> })],
        > = device
            .sub
            .begin(input.view())
            .fetch::<m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> }) / 8], m![In % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> }) / 8], m![In % 8]>()
            .to_vrf();
        drop(input);
        device
            .main
            .begin(turns.view())
            .fetch::<m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> }) / 8], m![In % 8]>()
            .collect::<m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> }) / 8], m![In % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::LeftShift, SNAKE_DROPPED as i32)
            .vector_fxp(FxpBinaryOp::LogicRightShift, SNAKE_DROPPED as i32)
            .vector_fxp_to_fp(SNAKE_INTEGER)
            .vector_narrow_split::<
                m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> }) / 8, In % 8 / 4 % 2],
                m![In % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), TAU)
            .vector_fp_unary(FpUnaryOp::Cos)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight_p)
            .vector_fp_binary(FpBinaryOp::AddF, scale)
            .vector_widen_concat::<
                m![{ Ext7<H, RW> } = { N }, In % ({ Symbol<P> }) / 8],
                m![In % 8],
            >()
            .vector_clip(ClipBinaryOpF32::Add, &x_vrf)
            .vector_final()
            .cast::<bf16, m![In % 8 # 16]>()
            .commit_trim::<m![In % 8]>()
            .commit_view(act_dm.view_mut().tile::<
                Ext7<H, RW>,
                N,
                m![{ Ext7<H, RW> } = { N } #{!} ({ Ext7<H, RW> }), In % ({ Symbol<P> })],
            >(offset));
        drop(turns);
    } else if const { N.is_multiple_of(20) } {
        snake_pass2_chunked::<In, P, Sl, H, RW, N, 20, CL>(
            device, input, turns, scale, weight_p, act_dm, offset,
        );
    } else if const { N.is_multiple_of(16) } {
        snake_pass2_chunked::<In, P, Sl, H, RW, N, 16, CL>(
            device, input, turns, scale, weight_p, act_dm, offset,
        );
    } else if const { N.is_multiple_of(15) } {
        snake_pass2_chunked::<In, P, Sl, H, RW, N, 15, CL>(
            device, input, turns, scale, weight_p, act_dm, offset,
        );
    } else if const { N.is_multiple_of(12) } {
        snake_pass2_chunked::<In, P, Sl, H, RW, N, 12, CL>(
            device, input, turns, scale, weight_p, act_dm, offset,
        );
    } else {
        snake_pass2_chunked::<In, P, Sl, H, RW, N, 10, CL>(
            device, input, turns, scale, weight_p, act_dm, offset,
        );
    }
}

/// Fused 1-read DM-sliding `act1 (SnakeBeta) -> 7-tap dilated causal conv (3+3+1 TRF)` launch.
///
/// `D` is the dilation (`1`, `3`, `9`), `H` is the loaded causal halo length (`H >= 6 * D`,
/// `RW % H == 0` so inner-digit `.tile` factorizes cleanly on HBM->DM DMA), and
/// `RW = RowGroup7::<In, Out, Tile>::SIZE` is the per-slice body row count.
#[derive(DeviceSend)]
pub struct CausalSnakeLaunch7<
    'a,
    In: AxisName,
    Out: AxisName,
    Tile: AxisName,
    const D: usize,
    const H: usize,
    const RW: usize,
    const CL: usize = 2,
> {
    pub snake: &'a Periodic<In, Chip>,
    pub conv: &'a CausalConv7<In, Out>,
    pub tile: PhantomData<Tile>,
}

impl<
    X,
    In: AxisName,
    Out: AxisName,
    Tile: AxisName,
    const D: usize,
    const H: usize,
    const RW: usize,
    const CL: usize,
> !Op<X> for CausalSnakeLaunch7<'_, In, Out, Tile, D, H, RW, CL>
{
}

impl<
    'x,
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Tile: AxisName,
    const D: usize,
    const H: usize,
    const RW: usize,
    const CL: usize,
    E,
>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
        E,
        &mut (),
    > for CausalSnakeLaunch7<'_, In, Out, Tile, D, H, RW, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (body, halo): (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
    ) -> Self::Output {
        const {
            assert!(Out::SIZE.is_multiple_of(8));
            assert!(H >= 6 * D, "halo H must be >= 6 * D");
            assert!(H <= RW, "halo H must be <= RW for 2-DMA Halo+Body loading");
            assert!(
                RW.is_multiple_of(H),
                "halo H must divide RW for inner-digit tiled HBM->DM DMA"
            );
            assert!(
                RW == RowGroup7::<In, Out, Tile>::SIZE,
                "RW must equal RowGroup7::<In, Out, Tile>::SIZE"
            );
            assert!(
                R::SIZE == Tiles::<R, Tile, CL>::SIZE * CL * Tile::SIZE,
                "rows must match Tiles * 2 * Tile"
            );
        };
        type Count<R, Tile, const CL: usize> = Symbol<Tiles<R, Tile, CL>>;

        let bias_dm: DmTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Reduced7<In, Out, Tile>,
            m![{ Within7<In, Out> }],
        > = self.conv.bias.to_dm(&mut device.tdma);
        let bias: VrfTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Reduced7<In, Out, Tile>,
            m![{ Within7<In, Out> }],
        > = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![{ Lanes7<In, Out> }], m![Out % 8]>()
            .collect::<m![{ Lanes7<In, Out> }], m![Out % 8]>()
            .to_vrf();

        let load_param = |device: &mut Device, v: &HbmTensor<f32, Chip, m![In]>| {
            let dm: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![{ PartIn7<In> }],
            > = v.to_dm(&mut device.tdma);
            device
                .sub
                .begin(dm.view())
                .fetch::<m![{ PartIn7<In> } / 8], m![In % 8]>()
                .collect::<m![{ PartIn7<In> } / 8], m![In % 8]>()
                .to_vrf::<m![{ PartIn7<In> }]>()
        };
        let frequency = load_param(device, &self.snake.frequency);
        let scale = load_param(device, &self.snake.scale);
        let weight_p = load_param(device, &self.snake.weight);

        let w0_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices7<In, Out, Tile>,
            m![{ Within7<In, Out> }, Tap3, { PartIn7<In> }],
        > = self.conv.g0.to_dm(&mut device.tdma);
        let w1_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices7<In, Out, Tile>,
            m![{ Within7<In, Out> }, Tap3, { PartIn7<In> }],
        > = self.conv.g1.to_dm(&mut device.tdma);
        let w2_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices7<In, Out, Tile>,
            m![{ Within7<In, Out> }, { PartIn7<In> }],
        > = self.conv.g2.to_dm(&mut device.tdma);

        // SAFETY: `R == Tiles * Half * Tile`, verified by const assertion above.
        let body_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In],
        > = unsafe { body.view().reshape() };
        let halo_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In],
        > = unsafe { halo.view().reshape() };
        let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, Out]> =
            HbmTensor::new();

        for at in 0..Tiles::<R, Tile, CL>::SIZE {
            let h_ext: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![{ Ext7<H, RW> } = { H }, { PartIn7<In> }],
            > = if const { H == RW } {
                let dm: DmTensor<
                    bf16,
                    Chip,
                    m![{ Cl<CL> }],
                    Slices7<In, Out, Tile>,
                    m![{ Row7<In, Out, Tile> }, { PartIn7<In> }],
                > = halo_view
                    .tile::<Count<R, Tile, CL>, 1, m![
                        { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                        { Cl<CL> },
                        Tile,
                        In
                    ]>(at)
                    .to_dm(&mut device.tdma);
                // SAFETY: `H == RW`, same slice ownership and contiguous `H * PartIn7` elements.
                unsafe { dm.reshape() }
            } else {
                let dm: DmTensor<
                    bf16,
                    Chip,
                    m![{ Cl<CL> }],
                    Slices7<In, Out, Tile>,
                    m![Tile % ({ Rows7<In, Out, Tile> }) = { H }, { PartIn7<In> }],
                > = halo_view
                    .tile::<Count<R, Tile, CL>, 1, m![
                        { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                        { Cl<CL> },
                        Tile,
                        In
                    ]>(at)
                    .tile::<Row7<In, Out, Tile>, H, m![
                        { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                        { Cl<CL> },
                        Tile / ({ Rows7<In, Out, Tile> }),
                        Tile % ({ Rows7<In, Out, Tile> }) = { H } # ({ Rows7<In, Out, Tile> }),
                        In
                    ]>(0)
                    .to_dm(&mut device.tdma);
                // SAFETY: same slice ownership and contiguous `H * PartIn7` elements.
                unsafe { dm.reshape() }
            };

            let body_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![{ Row7<In, Out, Tile> }, { PartIn7<In> }],
            > = body_view
                .tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    In
                ]>(at)
                .to_dm(&mut device.tdma);

            let mut act_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![{ Ext7<H, RW> }, { PartIn7<In> }],
            > = DmTensor::new();

            // Halo SnakeBeta -> `act_dm[0 .. H]`.
            snake_into_ext::<In, InPart7<In>, Slices7<In, Out, Tile>, H, RW, H, CL>(
                device,
                h_ext,
                &frequency,
                &scale,
                &weight_p,
                &mut act_dm,
                0,
            );

            // Body SnakeBeta -> `act_dm[H .. H + RW]`.
            // SAFETY: same slice ownership and contiguous `RW * PartIn7` elements.
            let b_ext: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![{ Ext7<H, RW> } = { RW }, { PartIn7<In> }],
            > = unsafe { body_dm.reshape() };
            snake_into_ext::<In, InPart7<In>, Slices7<In, Out, Tile>, H, RW, RW, CL>(
                device,
                b_ext,
                &frequency,
                &scale,
                &weight_p,
                &mut act_dm,
                H,
            );

            // Group 0: pack taps `0..3` from `act_dm` in SRAM and contract with `reg0`.
            let reg0: TrfTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![Out % 8],
                m![{ Lanes7<In, Out> }, Tap3, { SubK7<In> }, { FlitPad<In> }],
            > = device
                .sub
                .begin(w0_dm.view())
                .fetch::<m![Out % 8, { Lanes7<In, Out> }, Tap3, { SubK7<In> }], FlitIn<In>>()
                .collect::<m![Out % 8, { Lanes7<In, Out> }, Tap3, { SubK7<In> }], FlitPad<In>>()
                .to_trf();

            let mut col0_ext: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![Tap3, { Ext7<H, RW> } = { RW }, { PartIn7<In> }],
            > = DmTensor::new();
            let base_off = H - 6 * D;
            #[unroll]
            for t in 0..3 {
                device
                    .main
                    .begin(act_dm.view().tile::<
                        Ext7<H, RW>,
                        RW,
                        m![{ Ext7<H, RW> } = { RW } # ({ Ext7<H, RW> }), { PartIn7<In> }],
                    >(base_off + t * D))
                    .fetch::<m![{ Ext7<H, RW> } = { RW }, { SubK7<In> }], FlitIn<In>>()
                    .collect::<m![{ Ext7<H, RW> } = { RW }, { SubK7<In> }], FlitIn<In>>()
                    .commit_trim::<FlitIn<In>>()
                    .commit_view(col0_ext.view_mut().tile::<m![Tap3], 1, m![
                        Tap3 = 1 #{!} 3,
                        { Ext7<H, RW> } = { RW },
                        { PartIn7<In> }
                    ]>(t));
            }
            // SAFETY: same slice ownership and contiguous `3 * RW * PartIn7` elements.
            let col0: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![Tap3, { Row7<In, Out, Tile> }, { PartIn7<In> }],
            > = unsafe { col0_ext.reshape() };
            let p0: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![{ Row7<In, Out, Tile> }, { Within7<In, Out> }],
            > = device
                .main
                .begin(col0.view())
                .fetch::<Time7Triple<In, Out, Tile>, FlitIn<In>>()
                .collect::<Time7Triple<In, Out, Tile>, FlitPad<In>>()
                .contract_outer::<Time7Triple<In, Out, Tile>, FlitPad<In>, _, _, _>(&reg0)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }]>()
                .contract_lane::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }], m![Out % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(col0);

            // Group 1: pack taps `3..6` from `act_dm` in SRAM and contract with `reg1`.
            let reg1: TrfTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![Out % 8],
                m![{ Lanes7<In, Out> }, Tap3, { SubK7<In> }, { FlitPad<In> }],
            > = device
                .sub
                .begin(w1_dm.view())
                .fetch::<m![Out % 8, { Lanes7<In, Out> }, Tap3, { SubK7<In> }], FlitIn<In>>()
                .collect::<m![Out % 8, { Lanes7<In, Out> }, Tap3, { SubK7<In> }], FlitPad<In>>()
                .to_trf();

            let mut col1_ext: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![Tap3, { Ext7<H, RW> } = { RW }, { PartIn7<In> }],
            > = DmTensor::new();
            #[unroll]
            for t in 0..3 {
                device
                    .main
                    .begin(act_dm.view().tile::<
                        Ext7<H, RW>,
                        RW,
                        m![{ Ext7<H, RW> } = { RW } # ({ Ext7<H, RW> }), { PartIn7<In> }],
                    >(base_off + (3 + t) * D))
                    .fetch::<m![{ Ext7<H, RW> } = { RW }, { SubK7<In> }], FlitIn<In>>()
                    .collect::<m![{ Ext7<H, RW> } = { RW }, { SubK7<In> }], FlitIn<In>>()
                    .commit_trim::<FlitIn<In>>()
                    .commit_view(col1_ext.view_mut().tile::<m![Tap3], 1, m![
                        Tap3 = 1 #{!} 3,
                        { Ext7<H, RW> } = { RW },
                        { PartIn7<In> }
                    ]>(t));
            }
            // SAFETY: same slice ownership and contiguous `3 * RW * PartIn7` elements.
            let col1: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![Tap3, { Row7<In, Out, Tile> }, { PartIn7<In> }],
            > = unsafe { col1_ext.reshape() };
            let p1: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![{ Row7<In, Out, Tile> }, { Within7<In, Out> }],
            > = device
                .main
                .begin(col1.view())
                .fetch::<Time7Triple<In, Out, Tile>, FlitIn<In>>()
                .collect::<Time7Triple<In, Out, Tile>, FlitPad<In>>()
                .contract_outer::<Time7Triple<In, Out, Tile>, FlitPad<In>, _, _, _>(&reg1)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }]>()
                .contract_lane::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }], m![Out % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(col1);
            let acc01 = Op::forward(&Add, &mut *device, (p0.view(), p1.view()));
            drop(p0);
            drop(p1);

            // Group 2: tap 6 (`act_dm[H .. H + RW]`), directly sliced in DM with zero copy.
            let reg2: TrfTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![Out % 8],
                m![{ Lanes7<In, Out> }, { SubK7<In> }, { FlitPad<In> }],
            > = device
                .sub
                .begin(w2_dm.view())
                .fetch::<m![Out % 8, { Lanes7<In, Out> }, { SubK7<In> }], FlitIn<In>>()
                .collect::<m![Out % 8, { Lanes7<In, Out> }, { SubK7<In> }], FlitPad<In>>()
                .to_trf();
            let tap6_view = act_dm.view().tile::<
                Ext7<H, RW>,
                RW,
                m![{ Ext7<H, RW> } = { RW } # ({ Ext7<H, RW> }), { PartIn7<In> }],
            >(H);
            let p2_ext: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![{ Ext7<H, RW> } = { RW }, { Within7<In, Out> }],
            > = device
                .main
                .begin(tap6_view)
                .fetch::<
                    m![{ Ext7<H, RW> } = { RW }, { Lanes7<In, Out> }, { SubK7<In> }],
                    FlitIn<In>,
                >()
                .collect::<
                    m![{ Ext7<H, RW> } = { RW }, { Lanes7<In, Out> }, { SubK7<In> }],
                    FlitPad<In>,
                >()
                .contract_outer::<
                    m![{ Ext7<H, RW> } = { RW }, { Lanes7<In, Out> }, { SubK7<In> }],
                    FlitPad<In>,
                    _,
                    _,
                    _,
                >(&reg2)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Ext7<H, RW> } = { RW }, { Lanes7<In, Out> }]>()
                .contract_lane::<
                    m![{ Ext7<H, RW> } = { RW }, { Lanes7<In, Out> }],
                    m![Out % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(act_dm);
            // SAFETY: same slice ownership and contiguous `RW * Within7` elements.
            let p2: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Slices7<In, Out, Tile>,
                m![{ Row7<In, Out, Tile> }, { Within7<In, Out> }],
            > = unsafe { p2_ext.reshape() };
            let acc = Op::forward(&Add, &mut *device, (acc01.view(), p2.view()));
            drop(acc01);
            drop(p2);

            let result: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Reduced7<In, Out, Tile>,
                m![{ Row7<In, Out, Tile> }, { Within7<In, Out> }],
            > = device
                .main
                .begin(acc.view())
                .fetch::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }], m![Out % 8]>()
                .collect::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }], m![Out % 8]>()
                .vector_init()
                .vector_inter_slice_reduce::<
                    Reduced7<In, Out, Tile>,
                    m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &bias)
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(acc);

            result.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 #{!} ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    Out
                ]>(at),
            );
        }

        // SAFETY: `Tiles * Half * Tile == R`, flattening the tile dims back to `[R, Out]`.
        unsafe { output.reshape() }
    }
}

/// Output channels per slice for single-TRF 7-tap convolutions (`96` for `Second` and `Fifth`:
/// `7 * 96 * 48 = 32,256 <= REGISTER`).
#[derive(Clone, Debug)]
pub struct OutBlock7Full<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for OutBlock7Full<In, Out> {
    const NAME: Ident = Ident::new("OutBlock7Full");
    const SIZE: usize = {
        assert!(Out::SIZE.is_multiple_of(8));
        let seven = Tap7::SIZE * InPart7::<In>::SIZE;
        let mut block = Out::SIZE;
        while block * seven > REGISTER
            || Out::SIZE % block != 0
            || !(Out::SIZE / block).is_power_of_two()
        {
            block -= 8;
            assert!(block > 0, "no 7-tap output block fits TRF");
        }
        block
    };
}

/// Rows computed per slice for single-TRF 7-tap convolutions.
#[derive(Clone, Debug)]
pub struct RowGroup7Full<In, Out, Tile>(PhantomData<(In, Out, Tile)>);

impl<In: AxisName, Out: AxisName, Tile: AxisName> AxisName for RowGroup7Full<In, Out, Tile> {
    const NAME: Ident = Ident::new("RowGroup7Full");
    const SIZE: usize = {
        let chunks = In::SIZE / InPart7::<In>::SIZE;
        assert!(chunks.is_power_of_two());
        let others = (Out::SIZE / OutBlock7Full::<In, Out>::SIZE) * chunks;
        assert!(
            others <= SLICES,
            "output blocks and input chunks exceed a cluster"
        );
        let mut groups = SLICES / others;
        while Tile::SIZE % groups != 0 {
            groups -= 1;
        }
        Tile::SIZE / groups
    };
}

type Block7Full<In, Out> = Symbol<OutBlock7Full<In, Out>>;
type Rows7Full<In, Out, Tile> = Symbol<RowGroup7Full<In, Out, Tile>>;
type Within7Full<In, Out> = m![Out % ({ Block7Full<In, Out> })];
type Blocks7Full<In, Out> = m![Out / ({ Block7Full<In, Out> })];
type Lanes7Full<In, Out> = m![{ Within7Full<In, Out> } / 8];
type Slices7Full<In, Out, Tile> = m![[
    Tile / ({ Rows7Full<In, Out, Tile> }),
    { Blocks7Full<In, Out> },
    { Chunks7<In> }
] # 256];
type Reduced7Full<In, Out, Tile> = m![[
    Tile / ({ Rows7Full<In, Out, Tile> }),
    { Blocks7Full<In, Out> },
    1 # ({ Chunks7<In> })
] # 256];
type Row7Full<In, Out, Tile> = m![Tile % ({ Rows7Full<In, Out, Tile> })];
type Time7Full<In, Out, Tile> =
    m![{ Row7Full<In, Out, Tile> }, { Lanes7Full<In, Out> }, Tap7, { SubK7<In> }];

/// Pre-packed single-TRF 7-tap causal convolution weights (`[Blocks, Chunks, Within, Tap7, PartIn]`)
/// for stages whose `OutBlock = 96` preserves fast HBM store contiguity (`Second` and `Fifth`).
#[derive(DeviceSend)]
pub struct CausalConv7Full<In: AxisName, Out: AxisName> {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            { Blocks7Full<In, Out> },
            { Chunks7<In> },
            { Within7Full<In, Out> },
            Tap7,
            { PartIn7<In> }
        ],
    >,
    pub bias: HbmTensor<f32, Chip, m![Out]>,
}

impl<In: AxisName, Out: AxisName> CausalConv7Full<In, Out> {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize, usize) -> f32,
        bias_fn: impl Fn(usize) -> f32,
    ) -> Result<Self, LoadError> {
        let part = InPart7::<In>::SIZE;
        let block = OutBlock7Full::<In, Out>::SIZE;
        let chunks = In::SIZE / part;
        let blocks = Out::SIZE / block;
        let mut packed = Vec::with_capacity(Tap7::SIZE * Out::SIZE * In::SIZE);
        for b in 0..blocks {
            for ch in 0..chunks {
                for w in 0..block {
                    let out = b * block + w;
                    for t in 0..Tap7::SIZE {
                        for p in 0..part {
                            let inp = ch * part + p;
                            packed.push(bf16::from_f32(coeff(out, t, inp)));
                        }
                    }
                }
            }
        }
        let biases: Vec<f32> = (0..Out::SIZE).map(bias_fn).collect();
        Ok(Self {
            weight: HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![
                        { Blocks7Full<In, Out> },
                        { Chunks7<In> },
                        { Within7Full<In, Out> },
                        Tap7,
                        { PartIn7<In> }
                    ],
                >::from_vec(packed),
            )?,
            bias: HbmTensor::load(cx, HostTensor::<f32, m![Out]>::from_vec(biases))?,
        })
    }
}

/// Fused 1-read DM-sliding `act1 (SnakeBeta) -> 7-tap dilated causal conv` hoisting ALL 7 taps in
/// ONE TRF register across all tiles, with a single contraction and fused inter-slice reduction +
/// bias + BF16 cast (zero `Op::forward(&Add)` passes, zero per-tile TRF reloads).
#[derive(DeviceSend)]
pub struct CausalSnakeLaunch7Full<
    'a,
    In: AxisName,
    Out: AxisName,
    Tile: AxisName,
    const D: usize,
    const H: usize,
    const RW: usize,
    const CL: usize = 2,
> {
    pub snake: &'a Periodic<In, Chip>,
    pub conv: &'a CausalConv7Full<In, Out>,
    pub tile: PhantomData<Tile>,
}

impl<
    X,
    In: AxisName,
    Out: AxisName,
    Tile: AxisName,
    const D: usize,
    const H: usize,
    const RW: usize,
    const CL: usize,
> !Op<X> for CausalSnakeLaunch7Full<'_, In, Out, Tile, D, H, RW, CL>
{
}

impl<
    'x,
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Tile: AxisName,
    const D: usize,
    const H: usize,
    const RW: usize,
    const CL: usize,
    E,
>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
        E,
        &mut (),
    > for CausalSnakeLaunch7Full<'_, In, Out, Tile, D, H, RW, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (body, halo): (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
    ) -> Self::Output {
        const {
            assert!(Out::SIZE.is_multiple_of(8));
            assert!(H >= 6 * D, "halo H must be >= 6 * D");
            assert!(H <= RW, "halo H must be <= RW for 2-DMA Halo+Body loading");
            assert!(
                RW.is_multiple_of(H),
                "halo H must divide RW for inner-digit tiled HBM->DM DMA"
            );
            assert!(
                RW == RowGroup7Full::<In, Out, Tile>::SIZE,
                "RW must equal RowGroup7Full::<In, Out, Tile>::SIZE"
            );
            assert!(
                R::SIZE == Tiles::<R, Tile, CL>::SIZE * CL * Tile::SIZE,
                "rows must match Tiles * 2 * Tile"
            );
        };
        type Count<R, Tile, const CL: usize> = Symbol<Tiles<R, Tile, CL>>;

        let bias_dm: DmTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Reduced7Full<In, Out, Tile>,
            m![{ Within7Full<In, Out> }],
        > = self.conv.bias.to_dm(&mut device.tdma);
        let bias: VrfTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Reduced7Full<In, Out, Tile>,
            m![{ Within7Full<In, Out> }],
        > = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![{ Lanes7Full<In, Out> }], m![Out % 8]>()
            .collect::<m![{ Lanes7Full<In, Out> }], m![Out % 8]>()
            .to_vrf();

        let load_param = |device: &mut Device, v: &HbmTensor<f32, Chip, m![In]>| {
            let dm: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Slices7Full<In, Out, Tile>,
                m![{ PartIn7<In> }],
            > = v.to_dm(&mut device.tdma);
            device
                .sub
                .begin(dm.view())
                .fetch::<m![{ PartIn7<In> } / 8], m![In % 8]>()
                .collect::<m![{ PartIn7<In> } / 8], m![In % 8]>()
                .to_vrf::<m![{ PartIn7<In> }]>()
        };
        let frequency = load_param(device, &self.snake.frequency);
        let scale = load_param(device, &self.snake.scale);
        let weight_p = load_param(device, &self.snake.weight);

        let w_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices7Full<In, Out, Tile>,
            m![{ Within7Full<In, Out> }, Tap7, { PartIn7<In> }],
        > = self.conv.weight.to_dm(&mut device.tdma);
        let reg: TrfTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices7Full<In, Out, Tile>,
            m![Out % 8],
            m![{ Lanes7Full<In, Out> }, Tap7, { SubK7<In> }, { FlitPad<In> }],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![Out % 8, { Lanes7Full<In, Out> }, Tap7, { SubK7<In> }], FlitIn<In>>()
            .collect::<m![Out % 8, { Lanes7Full<In, Out> }, Tap7, { SubK7<In> }], FlitPad<In>>()
            .to_trf();
        drop(w_dm);

        // SAFETY: `R == Tiles * Half * Tile`, verified by const assertion above.
        let body_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In],
        > = unsafe { body.view().reshape() };
        let halo_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In],
        > = unsafe { halo.view().reshape() };
        let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, Out]> =
            HbmTensor::new();

        for at in 0..Tiles::<R, Tile, CL>::SIZE {
            let h_ext: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7Full<In, Out, Tile>,
                m![{ Ext7<H, RW> } = { H }, { PartIn7<In> }],
            > = if const { H == RW } {
                let dm: DmTensor<
                    bf16,
                    Chip,
                    m![{ Cl<CL> }],
                    Slices7Full<In, Out, Tile>,
                    m![{ Row7Full<In, Out, Tile> }, { PartIn7<In> }],
                > = halo_view
                    .tile::<Count<R, Tile, CL>, 1, m![
                        { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                        { Cl<CL> },
                        Tile,
                        In
                    ]>(at)
                    .to_dm(&mut device.tdma);
                // SAFETY: `H == RW`, same slice ownership and contiguous `H * PartIn7` elements.
                unsafe { dm.reshape() }
            } else {
                let dm: DmTensor<
                    bf16,
                    Chip,
                    m![{ Cl<CL> }],
                    Slices7Full<In, Out, Tile>,
                    m![Tile % ({ Rows7Full<In, Out, Tile> }) = { H }, { PartIn7<In> }],
                > = halo_view
                    .tile::<Count<R, Tile, CL>, 1, m![
                        { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                        { Cl<CL> },
                        Tile,
                        In
                    ]>(at)
                    .tile::<Row7Full<In, Out, Tile>, H, m![
                        { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                        { Cl<CL> },
                        Tile / ({ Rows7Full<In, Out, Tile> }),
                        Tile % ({ Rows7Full<In, Out, Tile> }) = { H } # ({ Rows7Full<In, Out, Tile> }),
                        In
                    ]>(0)
                    .to_dm(&mut device.tdma);
                // SAFETY: same slice ownership and contiguous `H * PartIn7` elements.
                unsafe { dm.reshape() }
            };

            let body_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7Full<In, Out, Tile>,
                m![{ Row7Full<In, Out, Tile> }, { PartIn7<In> }],
            > = body_view
                .tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    In
                ]>(at)
                .to_dm(&mut device.tdma);

            let mut act_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7Full<In, Out, Tile>,
                m![{ Ext7<H, RW> }, { PartIn7<In> }],
            > = DmTensor::new();

            snake_into_ext::<In, InPart7<In>, Slices7Full<In, Out, Tile>, H, RW, H, CL>(
                device,
                h_ext,
                &frequency,
                &scale,
                &weight_p,
                &mut act_dm,
                0,
            );

            // SAFETY: same slice ownership and contiguous `RW * PartIn7` elements.
            let b_ext: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7Full<In, Out, Tile>,
                m![{ Ext7<H, RW> } = { RW }, { PartIn7<In> }],
            > = unsafe { body_dm.reshape() };
            snake_into_ext::<In, InPart7<In>, Slices7Full<In, Out, Tile>, H, RW, RW, CL>(
                device,
                b_ext,
                &frequency,
                &scale,
                &weight_p,
                &mut act_dm,
                H,
            );

            let mut col7_ext: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7Full<In, Out, Tile>,
                m![Tap7, { Ext7<H, RW> } = { RW }, { PartIn7<In> }],
            > = DmTensor::new();
            let base_off = H - 6 * D;
            #[unroll]
            for t in 0..7 {
                device
                    .main
                    .begin(act_dm.view().tile::<
                        Ext7<H, RW>,
                        RW,
                        m![{ Ext7<H, RW> } = { RW } # ({ Ext7<H, RW> }), { PartIn7<In> }],
                    >(base_off + t * D))
                    .fetch::<m![{ Ext7<H, RW> } = { RW }, { SubK7<In> }], FlitIn<In>>()
                    .collect::<m![{ Ext7<H, RW> } = { RW }, { SubK7<In> }], FlitIn<In>>()
                    .commit_trim::<FlitIn<In>>()
                    .commit_view(col7_ext.view_mut().tile::<m![Tap7], 1, m![
                        Tap7 = 1 #{!} 7,
                        { Ext7<H, RW> } = { RW },
                        { PartIn7<In> }
                    ]>(t));
            }
            drop(act_dm);

            // SAFETY: same slice ownership and contiguous `7 * RW * PartIn7` elements.
            let col7: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices7Full<In, Out, Tile>,
                m![Tap7, { Row7Full<In, Out, Tile> }, { PartIn7<In> }],
            > = unsafe { col7_ext.reshape() };

            let result: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Reduced7Full<In, Out, Tile>,
                m![{ Row7Full<In, Out, Tile> }, { Within7Full<In, Out> }],
            > = device
                .main
                .begin(col7.view())
                .fetch::<Time7Full<In, Out, Tile>, FlitIn<In>>()
                .collect::<Time7Full<In, Out, Tile>, FlitPad<In>>()
                .contract_outer::<Time7Full<In, Out, Tile>, FlitPad<In>, _, _, _>(&reg)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row7Full<In, Out, Tile> }, { Lanes7Full<In, Out> }]>()
                .contract_lane::<
                    m![{ Row7Full<In, Out, Tile> }, { Lanes7Full<In, Out> }],
                    m![Out % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Reduced7Full<In, Out, Tile>,
                    m![{ Row7Full<In, Out, Tile> }, { Lanes7Full<In, Out> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &bias)
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(col7);

            result.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 #{!} ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    Out
                ]>(at),
            );
        }

        // SAFETY: `Tiles * Half * Tile == R`, flattening the tile dims back to `[R, Out]`.
        unsafe { output.reshape() }
    }
}

/// Pre-packed single-TRF 2-tap causal convolution weights (`[Blocks, Chunks, Within, Tap2, PartIn]`)
/// for stages whose `2 * OutBlock * InPart <= REGISTER` (`block4.transpose`: `2 * 288 * 48 = 27,648`).
#[derive(DeviceSend)]
pub struct CausalConv2Full<In: AxisName, Out: AxisName> {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            { Blocks<In, Out> },
            { Chunks<In> },
            { Within<In, Out> },
            Tap2,
            { PartIn<In> }
        ],
    >,
    pub bias: HbmTensor<f32, Chip, m![Out]>,
}

impl<In: AxisName, Out: AxisName> CausalConv2Full<In, Out> {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize, usize) -> f32,
        bias_fn: impl Fn(usize) -> f32,
    ) -> Result<Self, LoadError> {
        const {
            assert!(
                Tap2::SIZE * OutBlock::<In, Out>::SIZE * InPart::<In>::SIZE <= REGISTER,
                "2 taps must fit in one TRF"
            );
        }
        let part = InPart::<In>::SIZE;
        let block = OutBlock::<In, Out>::SIZE;
        let chunks = In::SIZE / part;
        let blocks = Out::SIZE / block;
        let mut packed = Vec::with_capacity(Tap2::SIZE * Out::SIZE * In::SIZE);
        for b in 0..blocks {
            for ch in 0..chunks {
                for w in 0..block {
                    let out = b * block + w;
                    for t in 0..Tap2::SIZE {
                        for p in 0..part {
                            let inp = ch * part + p;
                            packed.push(bf16::from_f32(coeff(out, t, inp)));
                        }
                    }
                }
            }
        }
        let biases: Vec<f32> = (0..Out::SIZE).map(bias_fn).collect();
        Ok(Self {
            weight: HbmTensor::load(
                cx,
                HostTensor::<
                    bf16,
                    m![
                        { Blocks<In, Out> },
                        { Chunks<In> },
                        { Within<In, Out> },
                        Tap2,
                        { PartIn<In> }
                    ],
                >::from_vec(packed),
            )?,
            bias: HbmTensor::load(cx, HostTensor::<f32, m![Out]>::from_vec(biases))?,
        })
    }
}

type Time2Full<In, Out, Tile> = m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }, Tap2, { SubK<In> }];

/// Fused 1-read `SnakeBeta -> single-TRF 2-tap transposed conv` (`block4.transpose`), hoisting
/// both taps in ONE TRF across all tiles with fused inter-slice reduction + bias + BF16 cast.
#[derive(DeviceSend)]
pub struct CausalSnakeLaunch2Full<
    'a,
    In: AxisName,
    Out: AxisName,
    Tile: AxisName,
    const RW: usize,
    const CL: usize = 2,
> {
    pub snake: &'a Periodic<In, Chip>,
    pub conv: &'a CausalConv2Full<In, Out>,
    pub tile: PhantomData<Tile>,
}

impl<X, In: AxisName, Out: AxisName, Tile: AxisName, const RW: usize, const CL: usize> !Op<X>
    for CausalSnakeLaunch2Full<'_, In, Out, Tile, RW, CL>
{
}

impl<
    'x,
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Tile: AxisName,
    const RW: usize,
    const CL: usize,
    E,
>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
        E,
        &mut (),
    > for CausalSnakeLaunch2Full<'_, In, Out, Tile, RW, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (body, halo): (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
    ) -> Self::Output {
        const {
            assert!(Out::SIZE.is_multiple_of(8));
            assert!(
                RW == RowGroup::<In, Out, Tile>::SIZE,
                "RW must equal RowGroup::<In, Out, Tile>::SIZE"
            );
            assert!(
                R::SIZE == Tiles::<R, Tile, CL>::SIZE * CL * Tile::SIZE,
                "rows must match Tiles * 2 * Tile"
            );
        };
        type Count<R, Tile, const CL: usize> = Symbol<Tiles<R, Tile, CL>>;

        let bias_dm: DmTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Reduced<In, Out, Tile>,
            m![{ Within<In, Out> }],
        > = self.conv.bias.to_dm(&mut device.tdma);
        let bias: VrfTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Reduced<In, Out, Tile>,
            m![{ Within<In, Out> }],
        > = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .collect::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .to_vrf();
        drop(bias_dm);

        let load_param = |device: &mut Device, v: &HbmTensor<f32, Chip, m![In]>| {
            let dm: DmTensor<f32, Chip, m![{ Cl<CL> }], Slices<In, Out, Tile>, m![{ PartIn<In> }]> =
                v.to_dm(&mut device.tdma);
            device
                .sub
                .begin(dm.view())
                .fetch::<m![{ PartIn<In> } / 8], m![In % 8]>()
                .collect::<m![{ PartIn<In> } / 8], m![In % 8]>()
                .to_vrf::<m![{ PartIn<In> }]>()
        };
        let frequency = load_param(device, &self.snake.frequency);
        let scale = load_param(device, &self.snake.scale);
        let weight_p = load_param(device, &self.snake.weight);

        let w_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices<In, Out, Tile>,
            m![{ Within<In, Out> }, Tap2, { PartIn<In> }],
        > = self.conv.weight.to_dm(&mut device.tdma);
        let reg: TrfTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices<In, Out, Tile>,
            m![Out % 8],
            m![{ Lanes<In, Out> }, Tap2, { SubK<In> }, { FlitPad<In> }],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![Out % 8, { Lanes<In, Out> }, Tap2, { SubK<In> }], FlitIn<In>>()
            .collect::<m![Out % 8, { Lanes<In, Out> }, Tap2, { SubK<In> }], FlitPad<In>>()
            .to_trf();
        drop(w_dm);

        // SAFETY: `R == Tiles * Half * Tile`, verified by const assertion above.
        let body_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In],
        > = unsafe { body.view().reshape() };
        let halo_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In],
        > = unsafe { halo.view().reshape() };
        let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, Out]> =
            HbmTensor::new();

        for at in 0..Tiles::<R, Tile, CL>::SIZE {
            let halo_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![Tile % ({ Rows<In, Out, Tile> }) = 1, { PartIn<In> }],
            > = halo_view
                .tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    In
                ]>(at)
                .tile::<Row<In, Out, Tile>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile / ({ Rows<In, Out, Tile> }),
                    Tile % ({ Rows<In, Out, Tile> }) = 1 # ({ Rows<In, Out, Tile> }),
                    In
                ]>(0)
                .to_dm(&mut device.tdma);
            // SAFETY: same slice ownership and contiguous `1 * PartIn` elements.
            let h_ext: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Ext7<1, RW> } = 1, { PartIn<In> }],
            > = unsafe { halo_dm.reshape() };

            let body_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { PartIn<In> }],
            > = body_view
                .tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    In
                ]>(at)
                .to_dm(&mut device.tdma);

            let mut act_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Ext7<1, RW> }, { PartIn<In> }],
            > = DmTensor::new();

            snake_into_ext::<In, InPart<In>, Slices<In, Out, Tile>, 1, RW, 1, CL>(
                device,
                h_ext,
                &frequency,
                &scale,
                &weight_p,
                &mut act_dm,
                0,
            );
            // SAFETY: same slice ownership and contiguous `RW * PartIn` elements.
            let b_ext: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Ext7<1, RW> } = { RW }, { PartIn<In> }],
            > = unsafe { body_dm.reshape() };
            snake_into_ext::<In, InPart<In>, Slices<In, Out, Tile>, 1, RW, RW, CL>(
                device,
                b_ext,
                &frequency,
                &scale,
                &weight_p,
                &mut act_dm,
                1,
            );

            let mut col2_ext: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![Tap2, { Ext7<1, RW> } = { RW }, { PartIn<In> }],
            > = DmTensor::new();
            #[unroll]
            for t in 0..2 {
                device
                    .main
                    .begin(act_dm.view().tile::<
                        Ext7<1, RW>,
                        RW,
                        m![{ Ext7<1, RW> } = { RW } # ({ Ext7<1, RW> }), { PartIn<In> }],
                    >(t))
                    .fetch::<m![{ Ext7<1, RW> } = { RW }, { SubK<In> }], FlitIn<In>>()
                    .collect::<m![{ Ext7<1, RW> } = { RW }, { SubK<In> }], FlitIn<In>>()
                    .commit_trim::<FlitIn<In>>()
                    .commit_view(col2_ext.view_mut().tile::<m![Tap2], 1, m![
                        Tap2 = 1 #{!} 2,
                        { Ext7<1, RW> } = { RW },
                        { PartIn<In> }
                    ]>(t));
            }
            drop(act_dm);

            // SAFETY: same slice ownership and contiguous `2 * RW * PartIn` elements.
            let col2: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![Tap2, { Row<In, Out, Tile> }, { PartIn<In> }],
            > = unsafe { col2_ext.reshape() };

            let result: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = device
                .main
                .begin(col2.view())
                .fetch::<Time2Full<In, Out, Tile>, FlitIn<In>>()
                .collect::<Time2Full<In, Out, Tile>, FlitPad<In>>()
                .contract_outer::<Time2Full<In, Out, Tile>, FlitPad<In>, _, _, _>(&reg)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }]>()
                .contract_lane::<
                    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
                    m![Out % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    Reduced<In, Out, Tile>,
                    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &bias)
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(col2);

            result.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 #{!} ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    Out
                ]>(at),
            );
        }

        // SAFETY: `Tiles * Half * Tile == R`, flattening the tile dims back to `[R, Out]`.
        unsafe { output.reshape() }
    }
}

/// Fused 1-read `SnakeBeta -> 2-tap transposed conv` (`block2.transpose`, `block3.transpose`)
/// keeping full `OutBlock` store contiguity and zero DM copy for tap slicing.
#[derive(DeviceSend)]
pub struct CausalSnakeLaunch2Split<
    'a,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const RW: usize,
    const CL: usize = 2,
> {
    pub snake: &'a Periodic<In, Chip>,
    pub conv: &'a CausalConv<In, Out, Tap>,
    pub tile: PhantomData<Tile>,
}

impl<
    X,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const RW: usize,
    const CL: usize,
> !Op<X> for CausalSnakeLaunch2Split<'_, In, Out, Tap, Tile, RW, CL>
{
}

impl<
    'x,
    R: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const RW: usize,
    const CL: usize,
    E,
>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
        E,
        &mut (),
    > for CausalSnakeLaunch2Split<'_, In, Out, Tap, Tile, RW, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (body, halo): (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
    ) -> Self::Output {
        const {
            assert!(Tap::SIZE == 2, "CausalSnakeLaunch2Split requires Tap2");
            assert!(Out::SIZE.is_multiple_of(8));
            assert!(
                RW == RowGroup::<In, Out, Tile>::SIZE,
                "RW must equal RowGroup::<In, Out, Tile>::SIZE"
            );
            assert!(
                R::SIZE == Tiles::<R, Tile, CL>::SIZE * CL * Tile::SIZE,
                "rows must match Tiles * 2 * Tile"
            );
        };
        type Count<R, Tile, const CL: usize> = Symbol<Tiles<R, Tile, CL>>;

        let bias_dm: DmTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Reduced<In, Out, Tile>,
            m![{ Within<In, Out> }],
        > = self.conv.bias.to_dm(&mut device.tdma);
        let bias: VrfTensor<
            f32,
            Chip,
            m![{ Cl<CL> }],
            Reduced<In, Out, Tile>,
            m![{ Within<In, Out> }],
        > = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .collect::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .to_vrf();

        let load_param = |device: &mut Device, v: &HbmTensor<f32, Chip, m![In]>| {
            let dm: DmTensor<f32, Chip, m![{ Cl<CL> }], Slices<In, Out, Tile>, m![{ PartIn<In> }]> =
                v.to_dm(&mut device.tdma);
            device
                .sub
                .begin(dm.view())
                .fetch::<m![{ PartIn<In> } / 8], m![In % 8]>()
                .collect::<m![{ PartIn<In> } / 8], m![In % 8]>()
                .to_vrf::<m![{ PartIn<In> }]>()
        };
        let frequency = load_param(device, &self.snake.frequency);
        let scale = load_param(device, &self.snake.scale);
        let weight_p = load_param(device, &self.snake.weight);

        let weights: DmTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            Slices<In, Out, Tile>,
            m![Tap, { Within<In, Out> }, { PartIn<In> }],
        > = self.conv.weight.to_dm(&mut device.tdma);

        // SAFETY: `R == Tiles * Half * Tile`, verified by const assertion above.
        let body_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In],
        > = unsafe { body.view().reshape() };
        let halo_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, In],
        > = unsafe { halo.view().reshape() };
        let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile, CL> }, { Cl<CL> }, Tile, Out]> =
            HbmTensor::new();

        for at in 0..Tiles::<R, Tile, CL>::SIZE {
            let halo_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![Tile % ({ Rows<In, Out, Tile> }) = 1, { PartIn<In> }],
            > = halo_view
                .tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    In
                ]>(at)
                .tile::<Row<In, Out, Tile>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile / ({ Rows<In, Out, Tile> }),
                    Tile % ({ Rows<In, Out, Tile> }) = 1 # ({ Rows<In, Out, Tile> }),
                    In
                ]>(0)
                .to_dm(&mut device.tdma);
            // SAFETY: same slice ownership and contiguous `1 * PartIn` elements.
            let h_ext: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Ext7<1, RW> } = 1, { PartIn<In> }],
            > = unsafe { halo_dm.reshape() };

            let body_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { PartIn<In> }],
            > = body_view
                .tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 # ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    In
                ]>(at)
                .to_dm(&mut device.tdma);

            let mut act_dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Ext7<1, RW> }, { PartIn<In> }],
            > = DmTensor::new();

            snake_into_ext::<In, InPart<In>, Slices<In, Out, Tile>, 1, RW, 1, CL>(
                device,
                h_ext,
                &frequency,
                &scale,
                &weight_p,
                &mut act_dm,
                0,
            );
            // SAFETY: same slice ownership and contiguous `RW * PartIn` elements.
            let b_ext: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Ext7<1, RW> } = { RW }, { PartIn<In> }],
            > = unsafe { body_dm.reshape() };
            snake_into_ext::<In, InPart<In>, Slices<In, Out, Tile>, 1, RW, RW, CL>(
                device,
                b_ext,
                &frequency,
                &scale,
                &weight_p,
                &mut act_dm,
                1,
            );

            // Tap 0 (row `r - 1`): directly sliced `act_dm[0 .. RW]`.
            let reg0: TrfTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![Out % 8],
                m![{ Lanes<In, Out> }, { SubK<In> }, { FlitPad<In> }],
            > = device
                .sub
                .begin(
                    weights
                        .view()
                        .tile::<m![Tap], 1, m![Tap = 1 # Tap, { Within<In, Out> }, { PartIn<In> }]>(
                            0,
                        ),
                )
                .fetch::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitIn<In>>()
                .collect::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitPad<In>>()
                .to_trf();
            let p0_ext: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Ext7<1, RW> } = { RW }, { Within<In, Out> }],
            > = device
                .main
                .begin(act_dm.view().tile::<
                    Ext7<1, RW>,
                    RW,
                    m![{ Ext7<1, RW> } = { RW } # ({ Ext7<1, RW> }), { PartIn<In> }],
                >(0))
                .fetch::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }, { SubK<In> }], FlitIn<In>>()
                .collect::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }, { SubK<In> }], FlitPad<In>>()
                .contract_outer::<
                    m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }, { SubK<In> }],
                    FlitPad<In>,
                    _,
                    _,
                    _,
                >(&reg0)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }]>()
                .contract_lane::<
                    m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }],
                    m![Out % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();
            // SAFETY: same slice ownership and contiguous `RW * Within` elements.
            let p0: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = unsafe { p0_ext.reshape() };

            // Tap 1 (row `r`): directly sliced `act_dm[1 .. 1 + RW]`.
            let reg1: TrfTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![Out % 8],
                m![{ Lanes<In, Out> }, { SubK<In> }, { FlitPad<In> }],
            > = device
                .sub
                .begin(
                    weights
                        .view()
                        .tile::<m![Tap], 1, m![Tap = 1 # Tap, { Within<In, Out> }, { PartIn<In> }]>(
                            1,
                        ),
                )
                .fetch::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitIn<In>>()
                .collect::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitPad<In>>()
                .to_trf();
            let p1_ext: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Ext7<1, RW> } = { RW }, { Within<In, Out> }],
            > = device
                .main
                .begin(act_dm.view().tile::<
                    Ext7<1, RW>,
                    RW,
                    m![{ Ext7<1, RW> } = { RW } # ({ Ext7<1, RW> }), { PartIn<In> }],
                >(1))
                .fetch::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }, { SubK<In> }], FlitIn<In>>()
                .collect::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }, { SubK<In> }], FlitPad<In>>()
                .contract_outer::<
                    m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }, { SubK<In> }],
                    FlitPad<In>,
                    _,
                    _,
                    _,
                >(&reg1)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }]>()
                .contract_lane::<
                    m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }],
                    m![Out % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(act_dm);
            // SAFETY: same slice ownership and contiguous `RW * Within` elements.
            let p1: DmTensor<
                f32,
                Chip,
                m![{ Cl<CL> }],
                Slices<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = unsafe { p1_ext.reshape() };

            let acc = Op::forward(&Add, &mut *device, (p0.view(), p1.view()));
            drop(p0);
            drop(p1);

            let result: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
            > = device
                .main
                .begin(acc.view())
                .fetch::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .collect::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .vector_init()
                .vector_inter_slice_reduce::<
                    Reduced<In, Out, Tile>,
                    m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &bias)
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(acc);

            result.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<Count<R, Tile, CL>, 1, m![
                    { Count<R, Tile, CL> } = 1 #{!} ({ Count<R, Tile, CL> }),
                    { Cl<CL> },
                    Tile,
                    Out
                ]>(at),
            );
        }

        // SAFETY: `Tiles * Half * Tile == R`, flattening the tile dims back to `[R, Out]`.
        unsafe { output.reshape() }
    }
}

/// Active slices per cluster for [`OutputSnakeConv7Clamp`] (`64`, `128`, or `256`, each owning
/// `OutRow240 = 240` contiguous samples = `15` full 32B flits).
#[derive(Clone, Debug)]
pub struct OutWaves<R, const CL: usize = 2>(PhantomData<R>);

impl<R: AxisName, const CL: usize> AxisName for OutWaves<R, CL> {
    const NAME: Ident = Ident::new("OutWaves");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(CL * OutRow240::SIZE));
        let total = R::SIZE / (CL * OutRow240::SIZE);
        let mut slices = 1;
        while slices * 2 <= SLICES && total.is_multiple_of(slices * 2) {
            slices *= 2;
        }
        total / slices
    };
}

#[derive(Clone, Debug)]
pub struct OutSlices<R, const CL: usize = 2>(PhantomData<R>);

impl<R: AxisName, const CL: usize> AxisName for OutSlices<R, CL> {
    const NAME: Ident = Ident::new("OutSlices");
    const SIZE: usize = {
        let total = R::SIZE / (CL * OutRow240::SIZE);
        let slices = total / OutWaves::<R, CL>::SIZE;
        assert!(slices <= SLICES && slices.is_power_of_two());
        slices
    };
}

type OutSl<R, const CL: usize> = m![{ Symbol<OutSlices<R, CL>> } # 256];

/// Packed 7-tap causal 1-channel waveform head weights (`[8, 14, In]` BF16 = 21.5 KB for `Fifth=96`),
/// mapping a 14-row sliding window of activated channels directly to 8 consecutive output samples in
/// one TRF contraction.
#[derive(DeviceSend)]
pub struct OutputConv7<In: AxisName> {
    pub weight: HbmTensor<bf16, Chip, m![Out8, Win14, In]>,
    pub bias: HbmTensor<f32, Chip, m![Out8]>,
}

impl<In: AxisName> OutputConv7<In> {
    pub fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
        bias_val: f32,
    ) -> Result<Self, LoadError> {
        const {
            assert!(In::SIZE.is_multiple_of(16));
        }
        let mut packed = Vec::with_capacity(Out8::SIZE * Win14::SIZE * In::SIZE);
        for j in 0..Out8::SIZE {
            for r in 0..Win14::SIZE {
                for c in 0..In::SIZE {
                    let v = if r >= j && r < j + 7 {
                        coeff(r - j, c)
                    } else {
                        0.0
                    };
                    packed.push(bf16::from_f32(v));
                }
            }
        }
        Ok(Self {
            weight: HbmTensor::load(
                cx,
                HostTensor::<bf16, m![Out8, Win14, In]>::from_vec(packed),
            )?,
            bias: HbmTensor::load(
                cx,
                HostTensor::<f32, m![Out8]>::from_vec(vec![bias_val; Out8::SIZE]),
            )?,
        })
    }
}

/// Fused final `SnakeBeta -> 7-tap causal 1-ch conv -> [-1, 1] clamp` launch reading `framed.fifth_b`
/// directly (1x HBM input read, 21.5 KB TRF weights, contiguous 480 B/slice output store).
#[derive(DeviceSend)]
pub struct OutputSnakeConv7Clamp<'a, In: AxisName, const CL: usize = 2> {
    pub snake: &'a Periodic<In, Chip>,
    pub conv: &'a OutputConv7<In>,
}

impl<X, In: AxisName, const CL: usize> !Op<X> for OutputSnakeConv7Clamp<'_, In, CL> {}

#[allow(clippy::too_many_arguments)]
fn snake_into_out246<R: AxisName, In: AxisName, const N: usize, const CL: usize>(
    device: &mut Device,
    input: DmTensor<bf16, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![OutExt246 = { N }, In]>,
    frequency: &VrfTensor<f32, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![In]>,
    scale: &VrfTensor<f32, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![In]>,
    weight_p: &VrfTensor<f32, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![In]>,
    act_dm: &mut DmTensor<bf16, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![OutExt246, In]>,
    offset: usize,
) {
    let turns: DmTensor<i32, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![OutExt246 = { N }, In]> =
        device
            .main
            .begin(input.view())
            .fetch::<m![OutExt246 = { N }, In / 8], m![In % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![OutExt246 = { N }, In / 8], m![In % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![OutExt246 = { N }, In / 8, In % 8 / 4 % 2], m![In % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), frequency)
            .vector_widen_concat::<m![OutExt246 = { N }, In / 8], m![In % 8]>()
            .vector_fp_to_fxp(SNAKE_INTEGER)
            .vector_final()
            .commit_trim::<m![In % 8]>()
            .commit();

    if const { N <= 12 } {
        let x_vrf: VrfTensor<f32, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![OutExt246 = { N }, In]> =
            device
                .sub
                .begin(input.view())
                .fetch::<m![OutExt246 = { N }, In / 8], m![In % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![OutExt246 = { N }, In / 8], m![In % 8]>()
                .to_vrf();
        drop(input);
        device
            .main
            .begin(turns.view())
            .fetch::<m![OutExt246 = { N }, In / 8], m![In % 8]>()
            .collect::<m![OutExt246 = { N }, In / 8], m![In % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::LeftShift, SNAKE_DROPPED as i32)
            .vector_fxp(FxpBinaryOp::LogicRightShift, SNAKE_DROPPED as i32)
            .vector_fxp_to_fp(SNAKE_INTEGER)
            .vector_narrow_split::<m![OutExt246 = { N }, In / 8, In % 8 / 4 % 2], m![In % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), TAU)
            .vector_fp_unary(FpUnaryOp::Cos)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight_p)
            .vector_fp_binary(FpBinaryOp::AddF, scale)
            .vector_widen_concat::<m![OutExt246 = { N }, In / 8], m![In % 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &x_vrf)
            .vector_final()
            .cast::<bf16, m![In % 8 # 16]>()
            .commit_trim::<m![In % 8]>()
            .commit_view(
                act_dm
                    .view_mut()
                    .tile::<m![OutExt246], N, m![OutExt246 = { N } #{!} 246, In]>(offset),
            );
        drop(turns);
    } else {
        const CHUNK: usize = 12;
        const {
            assert!(N.is_multiple_of(CHUNK));
        }
        for c in 0..(N / CHUNK) {
            let x_vrf: VrfTensor<f32, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![OutExt246 = { CHUNK }, In]> =
                device
                    .sub
                    .begin(input.view().tile::<
                        m![OutExt246 = { N }],
                        CHUNK,
                        m![OutExt246 = { CHUNK } # { N }, In],
                    >(c * CHUNK))
                    .fetch::<m![OutExt246 = { CHUNK }, In / 8], m![In % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![OutExt246 = { CHUNK }, In / 8], m![In % 8]>()
                    .to_vrf();
            device
                .main
                .begin(turns.view().tile::<
                    m![OutExt246 = { N }],
                    CHUNK,
                    m![OutExt246 = { CHUNK } # { N }, In],
                >(c * CHUNK))
                .fetch::<m![OutExt246 = { CHUNK }, In / 8], m![In % 8]>()
                .collect::<m![OutExt246 = { CHUNK }, In / 8], m![In % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::LeftShift, SNAKE_DROPPED as i32)
                .vector_fxp(FxpBinaryOp::LogicRightShift, SNAKE_DROPPED as i32)
                .vector_fxp_to_fp(SNAKE_INTEGER)
                .vector_narrow_split::<m![OutExt246 = { CHUNK }, In / 8, In % 8 / 4 % 2], m![In % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), TAU)
                .vector_fp_unary(FpUnaryOp::Cos)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight_p)
                .vector_fp_binary(FpBinaryOp::AddF, scale)
                .vector_widen_concat::<m![OutExt246 = { CHUNK }, In / 8], m![In % 8]>()
                .vector_clip(ClipBinaryOpF32::Add, &x_vrf)
                .vector_final()
                .cast::<bf16, m![In % 8 # 16]>()
                .commit_trim::<m![In % 8]>()
                .commit_view(act_dm.view_mut().tile::<
                    m![OutExt246],
                    CHUNK,
                    m![OutExt246 = { CHUNK } #{!} 246, In],
                >(offset + c * CHUNK));
        }
        drop(input);
        drop(turns);
    }
}

impl<'x, R: AxisName, In: AxisName, const CL: usize, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
        E,
        &mut (),
    > for OutputSnakeConv7Clamp<'_, In, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (body, halo): (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
    ) -> Self::Output {
        const {
            assert!(In::SIZE.is_multiple_of(16));
            assert!(
                R::SIZE
                    == OutWaves::<R, CL>::SIZE * CL * OutSlices::<R, CL>::SIZE * OutRow240::SIZE
            );
        }
        type Waves<R, const CL: usize> = Symbol<OutWaves<R, CL>>;

        let bias_dm: DmTensor<f32, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![Out8]> =
            self.conv.bias.to_dm(&mut device.tdma);
        let bias: VrfTensor<f32, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![Out8]> = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![1], m![Out8]>()
            .collect::<m![1], m![Out8]>()
            .to_vrf();

        let load_param = |device: &mut Device, v: &HbmTensor<f32, Chip, m![In]>| {
            let dm: DmTensor<f32, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![In]> =
                v.to_dm(&mut device.tdma);
            device
                .sub
                .begin(dm.view())
                .fetch::<m![In / 8], m![In % 8]>()
                .collect::<m![In / 8], m![In % 8]>()
                .to_vrf::<m![In]>()
        };
        let frequency = load_param(device, &self.snake.frequency);
        let scale = load_param(device, &self.snake.scale);
        let weight_p = load_param(device, &self.snake.weight);

        let w_dm: DmTensor<bf16, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![Out8, Win14, In]> =
            self.conv.weight.to_dm(&mut device.tdma);
        let w_trf: TrfTensor<
            bf16,
            Chip,
            m![{ Cl<CL> }],
            OutSl<R, CL>,
            m![Out8],
            m![Win14, In / 16, In % 16 # 16],
        > = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![Out8, Win14, In / 16], m![In % 16]>()
            .collect::<m![Out8, Win14, In / 16], m![In % 16 # 16]>()
            .to_trf();
        drop(w_dm);

        // SAFETY: `R == OutWaves * CL * OutSlices * OutRow240`.
        let body_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Waves<R, CL> }, { Cl<CL> }, { Symbol<OutSlices<R, CL>> }, OutRow240, In],
        > = unsafe { body.view().reshape() };
        let halo_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Waves<R, CL> }, { Cl<CL> }, { Symbol<OutSlices<R, CL>> }, OutRow240, In],
        > = unsafe { halo.view().reshape() };
        let mut out_hbm: HbmTensor<
            bf16,
            Chip,
            m![{ Waves<R, CL> }, { Cl<CL> }, { Symbol<OutSlices<R, CL>> }, OutRow240],
        > = HbmTensor::new();

        for wave in 0..OutWaves::<R, CL>::SIZE {
            let halo_dm: DmTensor<bf16, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![OutRow240 = 6, In]> = halo_view
            .tile::<Waves<R, CL>, 1, m![{ Waves<R, CL> } = 1 # ({ Waves<R, CL> }), { Cl<CL> }, { Symbol<OutSlices<R, CL>> }, OutRow240, In]>(wave)
            .tile::<m![OutRow240], 6, m![{ Waves<R, CL> } = 1 # ({ Waves<R, CL> }), { Cl<CL> }, { Symbol<OutSlices<R, CL>> }, OutRow240 = 6 # 240, In]>(0)
            .to_dm(&mut device.tdma);
            let body_dm: DmTensor<bf16, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![OutRow240, In]> = body_view
            .tile::<Waves<R, CL>, 1, m![{ Waves<R, CL> } = 1 # ({ Waves<R, CL> }), { Cl<CL> }, { Symbol<OutSlices<R, CL>> }, OutRow240, In]>(wave)
            .to_dm(&mut device.tdma);

            let mut act_dm: DmTensor<bf16, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![OutExt246, In]> =
                DmTensor::new();

            // SAFETY: same slice ownership and contiguous `6 * In` / `240 * In` elements.
            let h_ext: DmTensor<bf16, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![OutExt246 = 6, In]> =
                unsafe { halo_dm.reshape() };
            snake_into_out246::<R, In, 6, CL>(
                device,
                h_ext,
                &frequency,
                &scale,
                &weight_p,
                &mut act_dm,
                0,
            );

            let b_ext: DmTensor<bf16, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![OutExt246 = 240, In]> =
                unsafe { body_dm.reshape() };
            snake_into_out246::<R, In, 240, CL>(
                device,
                b_ext,
                &frequency,
                &scale,
                &weight_p,
                &mut act_dm,
                6,
            );

            let mut col14_ext: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                OutSl<R, CL>,
                m![OutGroups30, OutExt246 = 14, In],
            > = DmTensor::new();
            for g in 0..OutGroups30::SIZE {
                device
                .main
                .begin(act_dm.view().tile::<m![OutExt246], 14, m![OutExt246 = 14 # 246, In]>(
                    g * Out8::SIZE,
                ))
                .fetch::<m![OutExt246 = 14, In / 16], m![In % 16]>()
                .collect::<m![OutExt246 = 14, In / 16], m![In % 16]>()
                .commit_trim::<m![In % 16]>()
                .commit_view(col14_ext.view_mut().tile::<
                    m![OutGroups30],
                    1,
                    m![OutGroups30 = 1 #{!} 30, OutExt246 = 14, In],
                >(g));
            }
            drop(act_dm);
            // SAFETY: same slice ownership and contiguous `30 * 14 * In` elements.
            let col14: DmTensor<
                bf16,
                Chip,
                m![{ Cl<CL> }],
                OutSl<R, CL>,
                m![OutGroups30, Win14, In],
            > = unsafe { col14_ext.reshape() };

            let out_dm: DmTensor<bf16, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![OutGroups30, Out8]> =
                device
                    .main
                    .begin(col14.view())
                    .fetch::<m![OutGroups30, Win14, In / 16], m![In % 16]>()
                    .collect::<m![OutGroups30, Win14, In / 16], m![In % 16 # 16]>()
                    .contract_outer::<m![OutGroups30, Win14, In / 16], m![In % 16 # 16], _, _, _>(
                        &w_trf,
                    )
                    .contract_packet::<m![1]>()
                    .contract_time::<m![OutGroups30]>()
                    .contract_lane::<m![OutGroups30], m![Out8]>(LaneMode::Interleaved)
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpF32::Add, &bias)
                    .vector_clip(ClipBinaryOpF32::Max, -1.0f32)
                    .vector_clip(ClipBinaryOpF32::Min, 1.0f32)
                    .vector_final()
                    .cast::<bf16, m![Out8 # 16]>()
                    .commit_trim::<m![Out8]>()
                    .commit();
            drop(col14);

            // SAFETY: `OutGroups30 * Out8 == OutRow240 == 240` (15 full 32B flits per slice).
            let out_240: DmTensor<bf16, Chip, m![{ Cl<CL> }], OutSl<R, CL>, m![OutRow240]> =
                unsafe { out_dm.reshape() };
            out_240.view().to_hbm_view(
                &mut device.tdma,
                out_hbm.view_mut().tile::<Waves<R, CL>, 1, m![
                    { Waves<R, CL> } = 1 #{!} ({ Waves<R, CL> }),
                    { Cl<CL> },
                    { Symbol<OutSlices<R, CL>> },
                    OutRow240
                ]>(wave),
            );
        }
        // SAFETY: `OutWaves * CL * OutSlices * OutRow240 == R`.
        unsafe { out_hbm.reshape() }
    }
}

/// 4-PE single-cluster (`m![1]`, 256 slices) fused `SnakeBeta -> 2-tap transposed conv` for
/// `block1` (`In=First(1536) -> Phased1(6144) = 4 * FirstOut(1536)`), hoisting each quarter's
/// weights once across all row tiles and writing interleaved `[R, Phased1]` directly into
/// `framed.second[LEAD..]`.
#[derive(DeviceSend)]
pub struct Block1SnakeTransposePe4<
    'a,
    In: AxisName,
    QOut: AxisName,
    Phased: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const RW: usize,
> {
    pub snake: &'a Periodic<In, Chip>,
    pub convs: &'a [CausalConv<In, QOut, Tap>; 4],
    pub marker: PhantomData<(Phased, Tile)>,
}

impl<
    X,
    In: AxisName,
    QOut: AxisName,
    Phased: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const RW: usize,
> !Op<X> for Block1SnakeTransposePe4<'_, In, QOut, Phased, Tap, Tile, RW>
{
}

impl<
    'x,
    R: AxisName,
    In: AxisName,
    QOut: AxisName,
    Phased: AxisName,
    Tap: AxisName,
    Tile: AxisName,
    const RW: usize,
    E,
>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
        E,
        &mut (),
    > for Block1SnakeTransposePe4<'_, In, QOut, Phased, Tap, Tile, RW>
{
    type Output = HbmTensor<bf16, Chip, m![R, Phased]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (body, halo): (
            &'x HbmTensor<bf16, Chip, m![R, In]>,
            &'x HbmTensor<bf16, Chip, m![R, In]>,
        ),
    ) -> Self::Output {
        const {
            assert!(Tap::SIZE == 2, "Block1SnakeTransposePe4 requires Tap2");
            assert!(QOut::SIZE.is_multiple_of(8));
            assert!(Phased::SIZE == Four::SIZE * QOut::SIZE);
            assert!(
                RW == RowGroup::<In, QOut, Tile>::SIZE,
                "RW must equal RowGroup::<In, QOut, Tile>::SIZE"
            );
            assert!(
                R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE,
                "rows must match Tiles * Tile"
            );
        };
        type Count<R, Tile> = Symbol<Tiles<R, Tile, 1>>;

        let load_param = |device: &mut Device, v: &HbmTensor<f32, Chip, m![In]>| {
            let dm: DmTensor<f32, Chip, m![{ Cl<1> }], Slices<In, QOut, Tile>, m![{ PartIn<In> }]> =
                v.to_dm(&mut device.tdma);
            device
                .sub
                .begin(dm.view())
                .fetch::<m![{ PartIn<In> } / 8], m![In % 8]>()
                .collect::<m![{ PartIn<In> } / 8], m![In % 8]>()
                .to_vrf::<m![{ PartIn<In> }]>()
        };
        let frequency = load_param(device, &self.snake.frequency);
        let scale = load_param(device, &self.snake.scale);
        let weight_p = load_param(device, &self.snake.weight);

        // SAFETY: `R == Tiles * 1 * Tile`, verified by const assertion above.
        let body_view: HbmTensorView<'_, bf16, Chip, m![{ Count<R, Tile> }, { Cl<1> }, Tile, In]> =
            unsafe { body.view().reshape() };
        let halo_view: HbmTensorView<'_, bf16, Chip, m![{ Count<R, Tile> }, { Cl<1> }, Tile, In]> =
            unsafe { halo.view().reshape() };
        let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile> }, { Cl<1> }, Tile, Four, QOut]> =
            HbmTensor::new();

        #[unroll]
        for q in 0..4 {
            let conv = &self.convs[q];
            let bias_dm: DmTensor<
                f32,
                Chip,
                m![{ Cl<1> }],
                Reduced<In, QOut, Tile>,
                m![{ Within<In, QOut> }],
            > = conv.bias.to_dm(&mut device.tdma);
            let bias: VrfTensor<
                f32,
                Chip,
                m![{ Cl<1> }],
                Reduced<In, QOut, Tile>,
                m![{ Within<In, QOut> }],
            > = device
                .sub
                .begin(bias_dm.view())
                .fetch::<m![{ Lanes<In, QOut> }], m![QOut % 8]>()
                .collect::<m![{ Lanes<In, QOut> }], m![QOut % 8]>()
                .to_vrf();
            drop(bias_dm);

            let weights: DmTensor<
                bf16,
                Chip,
                m![{ Cl<1> }],
                Slices<In, QOut, Tile>,
                m![Tap, { Within<In, QOut> }, { PartIn<In> }],
            > = conv.weight.to_dm(&mut device.tdma);

            for at in 0..Tiles::<R, Tile, 1>::SIZE {
                let halo_dm: DmTensor<
                    bf16,
                    Chip,
                    m![{ Cl<1> }],
                    Slices<In, QOut, Tile>,
                    m![Tile % ({ Rows<In, QOut, Tile> }) = 1, { PartIn<In> }],
                > = halo_view
                    .tile::<Count<R, Tile>, 1, m![
                        { Count<R, Tile> } = 1 # ({ Count<R, Tile> }),
                        { Cl<1> },
                        Tile,
                        In
                    ]>(at)
                    .tile::<Row<In, QOut, Tile>, 1, m![
                        { Count<R, Tile> } = 1 # ({ Count<R, Tile> }),
                        { Cl<1> },
                        Tile / ({ Rows<In, QOut, Tile> }),
                        Tile % ({ Rows<In, QOut, Tile> }) = 1 # ({ Rows<In, QOut, Tile> }),
                        In
                    ]>(0)
                    .to_dm(&mut device.tdma);
                // SAFETY: same slice ownership and contiguous `1 * PartIn` elements.
                let h_ext: DmTensor<
                    bf16,
                    Chip,
                    m![{ Cl<1> }],
                    Slices<In, QOut, Tile>,
                    m![{ Ext7<1, RW> } = 1, { PartIn<In> }],
                > = unsafe { halo_dm.reshape() };

                let body_dm: DmTensor<
                    bf16,
                    Chip,
                    m![{ Cl<1> }],
                    Slices<In, QOut, Tile>,
                    m![{ Row<In, QOut, Tile> }, { PartIn<In> }],
                > = body_view
                    .tile::<Count<R, Tile>, 1, m![
                        { Count<R, Tile> } = 1 # ({ Count<R, Tile> }),
                        { Cl<1> },
                        Tile,
                        In
                    ]>(at)
                    .to_dm(&mut device.tdma);

                let mut act_dm: DmTensor<
                    bf16,
                    Chip,
                    m![{ Cl<1> }],
                    Slices<In, QOut, Tile>,
                    m![{ Ext7<1, RW> }, { PartIn<In> }],
                > = DmTensor::new();

                snake_into_ext::<In, InPart<In>, Slices<In, QOut, Tile>, 1, RW, 1, 1>(
                    device,
                    h_ext,
                    &frequency,
                    &scale,
                    &weight_p,
                    &mut act_dm,
                    0,
                );
                // SAFETY: same slice ownership and contiguous `RW * PartIn` elements.
                let b_ext: DmTensor<
                    bf16,
                    Chip,
                    m![{ Cl<1> }],
                    Slices<In, QOut, Tile>,
                    m![{ Ext7<1, RW> } = { RW }, { PartIn<In> }],
                > = unsafe { body_dm.reshape() };
                snake_into_ext::<In, InPart<In>, Slices<In, QOut, Tile>, 1, RW, RW, 1>(
                    device,
                    b_ext,
                    &frequency,
                    &scale,
                    &weight_p,
                    &mut act_dm,
                    1,
                );

                // Tap 0 (row `r - 1`): directly sliced `act_dm[0 .. RW]`.
                let reg0: TrfTensor<
                    bf16,
                    Chip,
                    m![{ Cl<1> }],
                    Slices<In, QOut, Tile>,
                    m![QOut % 8],
                    m![{ Lanes<In, QOut> }, { SubK<In> }, { FlitPad<In> }],
                > = device
                    .sub
                    .begin(weights.view().tile::<
                        m![Tap],
                        1,
                        m![Tap = 1 # Tap, { Within<In, QOut> }, { PartIn<In> }],
                    >(0))
                    .fetch::<m![QOut % 8, { Lanes<In, QOut> }, { SubK<In> }], FlitIn<In>>()
                    .collect::<m![QOut % 8, { Lanes<In, QOut> }, { SubK<In> }], FlitPad<In>>()
                    .to_trf();
                let p0_ext: DmTensor<
                    f32,
                    Chip,
                    m![{ Cl<1> }],
                    Slices<In, QOut, Tile>,
                    m![{ Ext7<1, RW> } = { RW }, { Within<In, QOut> }],
                > = device
                    .main
                    .begin(act_dm.view().tile::<
                        Ext7<1, RW>,
                        RW,
                        m![{ Ext7<1, RW> } = { RW } # ({ Ext7<1, RW> }), { PartIn<In> }],
                    >(0))
                    .fetch::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, QOut> }, { SubK<In> }], FlitIn<In>>()
                    .collect::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, QOut> }, { SubK<In> }], FlitPad<In>>()
                    .contract_outer::<
                        m![{ Ext7<1, RW> } = { RW }, { Lanes<In, QOut> }, { SubK<In> }],
                        FlitPad<In>,
                        _,
                        _,
                        _,
                    >(&reg0)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, QOut> }]>()
                    .contract_lane::<
                        m![{ Ext7<1, RW> } = { RW }, { Lanes<In, QOut> }],
                        m![QOut % 8],
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .commit_trim::<m![QOut % 8]>()
                    .commit();
                // SAFETY: same slice ownership and contiguous `RW * Within` elements.
                let p0: DmTensor<
                    f32,
                    Chip,
                    m![{ Cl<1> }],
                    Slices<In, QOut, Tile>,
                    m![{ Row<In, QOut, Tile> }, { Within<In, QOut> }],
                > = unsafe { p0_ext.reshape() };

                // Tap 1 (row `r`): directly sliced `act_dm[1 .. 1 + RW]`.
                let reg1: TrfTensor<
                    bf16,
                    Chip,
                    m![{ Cl<1> }],
                    Slices<In, QOut, Tile>,
                    m![QOut % 8],
                    m![{ Lanes<In, QOut> }, { SubK<In> }, { FlitPad<In> }],
                > = device
                    .sub
                    .begin(weights.view().tile::<
                        m![Tap],
                        1,
                        m![Tap = 1 # Tap, { Within<In, QOut> }, { PartIn<In> }],
                    >(1))
                    .fetch::<m![QOut % 8, { Lanes<In, QOut> }, { SubK<In> }], FlitIn<In>>()
                    .collect::<m![QOut % 8, { Lanes<In, QOut> }, { SubK<In> }], FlitPad<In>>()
                    .to_trf();
                let p1_ext: DmTensor<
                    f32,
                    Chip,
                    m![{ Cl<1> }],
                    Slices<In, QOut, Tile>,
                    m![{ Ext7<1, RW> } = { RW }, { Within<In, QOut> }],
                > = device
                    .main
                    .begin(act_dm.view().tile::<
                        Ext7<1, RW>,
                        RW,
                        m![{ Ext7<1, RW> } = { RW } # ({ Ext7<1, RW> }), { PartIn<In> }],
                    >(1))
                    .fetch::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, QOut> }, { SubK<In> }], FlitIn<In>>()
                    .collect::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, QOut> }, { SubK<In> }], FlitPad<In>>()
                    .contract_outer::<
                        m![{ Ext7<1, RW> } = { RW }, { Lanes<In, QOut> }, { SubK<In> }],
                        FlitPad<In>,
                        _,
                        _,
                        _,
                    >(&reg1)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, QOut> }]>()
                    .contract_lane::<
                        m![{ Ext7<1, RW> } = { RW }, { Lanes<In, QOut> }],
                        m![QOut % 8],
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .commit_trim::<m![QOut % 8]>()
                    .commit();
                drop(act_dm);
                // SAFETY: same slice ownership and contiguous `RW * Within` elements.
                let p1: DmTensor<
                    f32,
                    Chip,
                    m![{ Cl<1> }],
                    Slices<In, QOut, Tile>,
                    m![{ Row<In, QOut, Tile> }, { Within<In, QOut> }],
                > = unsafe { p1_ext.reshape() };

                let acc = Op::forward(&Add, &mut *device, (p0.view(), p1.view()));
                drop(p0);
                drop(p1);

                let result: DmTensor<
                    bf16,
                    Chip,
                    m![{ Cl<1> }],
                    Reduced<In, QOut, Tile>,
                    m![{ Row<In, QOut, Tile> }, { Within<In, QOut> }],
                > = device
                    .main
                    .begin(acc.view())
                    .fetch::<m![{ Row<In, QOut, Tile> }, { Lanes<In, QOut> }], m![QOut % 8]>()
                    .collect::<m![{ Row<In, QOut, Tile> }, { Lanes<In, QOut> }], m![QOut % 8]>()
                    .vector_init()
                    .vector_inter_slice_reduce::<
                        Reduced<In, QOut, Tile>,
                        m![{ Row<In, QOut, Tile> }, { Lanes<In, QOut> }],
                    >(InterSliceReduceOpF32::Add)
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpF32::Add, &bias)
                    .vector_final()
                    .cast::<bf16, m![QOut % 8 # 16]>()
                    .commit_trim::<m![QOut % 8]>()
                    .commit();
                drop(acc);

                result.view().to_hbm_view(
                    &mut device.tdma,
                    output
                        .view_mut()
                        .tile::<Count<R, Tile>, 1, m![
                            { Count<R, Tile> } = 1 #{!} ({ Count<R, Tile> }),
                            { Cl<1> },
                            Tile,
                            Four,
                            QOut
                        ]>(at)
                        .tile::<m![Four], 1, m![
                            { Count<R, Tile> } = 1 #{!} ({ Count<R, Tile> }),
                            { Cl<1> },
                            Tile,
                            Four = 1 #{!} 4,
                            QOut
                        ]>(q),
                );
            }
        }

        // SAFETY: `Tiles * 1 * Tile * Four * QOut == R * Phased`.
        unsafe { output.reshape() }
    }
}

// ============================================================================
// Framed in-launch 4-PE (`CL = 1`) building blocks for single-launch Waveform
// ============================================================================

/// Axis of `R::SIZE + PAD` rows for an in-launch zero-padded framed HBM buffer.
#[derive(Clone, Debug)]
pub struct FramedAxis<R, const PAD: usize>(PhantomData<R>);

impl<R: AxisName, const PAD: usize> AxisName for FramedAxis<R, PAD> {
    const NAME: Ident = Ident::new("FramedAxis");
    const SIZE: usize = R::SIZE + PAD;
}

/// Exact integer quotient `A::SIZE / B::SIZE`.
#[derive(Clone, Debug)]
pub(super) struct DivAxis<A, B>(PhantomData<(A, B)>);

impl<A: AxisName, B: AxisName> AxisName for DivAxis<A, B> {
    const NAME: Ident = Ident::new("DivAxis");
    const SIZE: usize = {
        assert!(A::SIZE.is_multiple_of(B::SIZE));
        A::SIZE / B::SIZE
    };
}

/// Output rows per wave for 4-PE `OutputSnakeConv7Clamp` (`OutSlices<R, 1> * OutRow240`).
#[derive(Clone, Debug)]
struct OutWaveRowsPe4<R>(PhantomData<R>);

impl<R: AxisName> AxisName for OutWaveRowsPe4<R> {
    const NAME: Ident = Ident::new("OutWaveRowsPe4");
    const SIZE: usize = OutSlices::<R, 1>::SIZE * OutRow240::SIZE;
}

/// Axis whose static size can slice a framed HBM buffer without `generic_const_exprs`.
pub trait FramedSlice: AxisName {
    fn slice_framed<'a, FR: AxisName, C: AxisName>(
        buf: &'a HbmTensor<bf16, Chip, m![FR, C]>,
        start: usize,
    ) -> HbmTensorView<'a, bf16, Chip, m![Self # FR, C]>;

    fn slice_framed_mut<'a, FR: AxisName, C: AxisName>(
        buf: &'a mut HbmTensor<bf16, Chip, m![FR, C]>,
        start: usize,
    ) -> HbmTensorViewMut<'a, bf16, Chip, m![Self #{!} FR, C]>;

    fn slice_framed_phase_mut<'a, FR: AxisName, C: AxisName>(
        buf: &'a mut HbmTensor<bf16, Chip, m![FR, Four, C]>,
        start: usize,
        q: usize,
    ) -> HbmTensorViewMut<'a, bf16, Chip, m![Self #{!} FR, Four = 1 #{!} 4, C]>;
}

#[macro_export]
macro_rules! impl_framed_slice {
    ($($ty:ty => $n:literal),* $(,)?) => {
        $(
            impl $crate::models::decoder::attention::qwen3_tts::codec::causal::FramedSlice for $ty {
                fn slice_framed<'a, FR: furiosa_opt_std::prelude::AxisName, C: furiosa_opt_std::prelude::AxisName>(
                    buf: &'a furiosa_opt_std::prelude::HbmTensor<
                        furiosa_opt_std::prelude::bf16,
                        $crate::tensor::parallel::Chip,
                        furiosa_opt_std::prelude::m![FR, C],
                    >,
                    start: usize,
                ) -> furiosa_opt_std::prelude::HbmTensorView<
                    'a,
                    furiosa_opt_std::prelude::bf16,
                    $crate::tensor::parallel::Chip,
                    furiosa_opt_std::prelude::m![Self # FR, C],
                > {
                    const { assert!(<$ty as furiosa_opt_std::prelude::AxisName>::SIZE == $n) };
                    let w = buf
                        .view()
                        .tile::<furiosa_opt_std::prelude::m![FR], $n, furiosa_opt_std::prelude::m![FR = $n # FR, C]>(start);
                    // SAFETY: `$n == Self::SIZE`; contiguous window starting at `start`.
                    unsafe { w.reshape() }
                }

                fn slice_framed_mut<'a, FR: furiosa_opt_std::prelude::AxisName, C: furiosa_opt_std::prelude::AxisName>(
                    buf: &'a mut furiosa_opt_std::prelude::HbmTensor<
                        furiosa_opt_std::prelude::bf16,
                        $crate::tensor::parallel::Chip,
                        furiosa_opt_std::prelude::m![FR, C],
                    >,
                    start: usize,
                ) -> furiosa_opt_std::prelude::HbmTensorViewMut<
                    'a,
                    furiosa_opt_std::prelude::bf16,
                    $crate::tensor::parallel::Chip,
                    furiosa_opt_std::prelude::m![Self #{!} FR, C],
                > {
                    const { assert!(<$ty as furiosa_opt_std::prelude::AxisName>::SIZE == $n) };
                    let w = buf
                        .view_mut()
                        .tile::<furiosa_opt_std::prelude::m![FR], $n, furiosa_opt_std::prelude::m![FR = $n #{!} FR, C]>(start);
                    // SAFETY: `$n == Self::SIZE`; contiguous window starting at `start`.
                    unsafe { w.reshape() }
                }

                fn slice_framed_phase_mut<'a, FR: furiosa_opt_std::prelude::AxisName, C: furiosa_opt_std::prelude::AxisName>(
                    buf: &'a mut furiosa_opt_std::prelude::HbmTensor<
                        furiosa_opt_std::prelude::bf16,
                        $crate::tensor::parallel::Chip,
                        furiosa_opt_std::prelude::m![
                            FR,
                            { furiosa_opt_std::prelude::Symbol<$crate::models::decoder::attention::qwen3_tts::codec::causal::Four> },
                            C
                        ],
                    >,
                    start: usize,
                    q: usize,
                ) -> furiosa_opt_std::prelude::HbmTensorViewMut<
                    'a,
                    furiosa_opt_std::prelude::bf16,
                    $crate::tensor::parallel::Chip,
                    furiosa_opt_std::prelude::m![
                        Self #{!} FR,
                        { furiosa_opt_std::prelude::Symbol<$crate::models::decoder::attention::qwen3_tts::codec::causal::Four> } = 1 #{!} 4,
                        C
                    ],
                > {
                    const { assert!(<$ty as furiosa_opt_std::prelude::AxisName>::SIZE == $n) };
                    let w = buf
                        .view_mut()
                        .tile::<
                            furiosa_opt_std::prelude::m![FR],
                            $n,
                            furiosa_opt_std::prelude::m![
                                FR = $n #{!} FR,
                                { furiosa_opt_std::prelude::Symbol<$crate::models::decoder::attention::qwen3_tts::codec::causal::Four> },
                                C
                            ],
                        >(start)
                        .tile::<
                            furiosa_opt_std::prelude::m![{ furiosa_opt_std::prelude::Symbol<$crate::models::decoder::attention::qwen3_tts::codec::causal::Four> }],
                            1,
                            furiosa_opt_std::prelude::m![
                                FR = $n #{!} FR,
                                { furiosa_opt_std::prelude::Symbol<$crate::models::decoder::attention::qwen3_tts::codec::causal::Four> } = 1 #{!} 4,
                                C
                            ],
                        >(q);
                    // SAFETY: `$n == Self::SIZE`; contiguous window for phase `q`.
                    unsafe { w.reshape() }
                }
            }
        )*
    };
}

impl_framed_slice!(
    Pad8 => 8,
    Pad16 => 16,
    Pad32 => 32,
    Pad128 => 128,
    Pad160 => 160,
    Pad480 => 480,
    CopyTile24 => 24,
    CopyTile32 => 32,
);

/// Zeroes `Pad` rows starting at row `start` of a framed 4-PE HBM buffer `[FR, C]` in DM -> HBM.
pub fn zero_lead_at_pe4<FR: AxisName, Pad: FramedSlice, C: AxisName>(
    device: &mut Device,
    buf: &mut HbmTensor<bf16, Chip, m![FR, C]>,
    start: usize,
) {
    const {
        assert!(Pad::SIZE.is_multiple_of(2) && Pad::SIZE / 2 <= SLICES);
        assert!(FR::SIZE.is_multiple_of(Pad::SIZE));
    }
    let mut zeros: DmTensor<bf16, Chip, m![{ Cl<1> }], m![Pad / 2 # 256], m![Pad % 2, C]> =
        DmTensor::new();
    zeros
        .view_mut()
        .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
    let dst = Pad::slice_framed_mut(buf, start);
    zeros.view().to_hbm_view(&mut device.tdma, dst);
}

/// Zeroes the leading `Pad` rows of a framed 4-PE HBM buffer `[FR, C]` in DM -> HBM.
pub fn zero_lead_pe4<FR: AxisName, Pad: FramedSlice, C: AxisName>(
    device: &mut Device,
    buf: &mut HbmTensor<bf16, Chip, m![FR, C]>,
) {
    zero_lead_at_pe4::<FR, Pad, C>(device, buf, 0);
}

/// Framed 4-PE `CausalSnakeLaunch2Split`: reads `in_buf[PAD_IN..]` and `[PAD_IN-1..]`, writes
/// `out_buf[OUT_PAD..]` (in phased rows).
pub fn run_snake2_split_framed_pe4<
    R: AxisName,
    FRIn: AxisName,
    FROut: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: FramedSlice,
    const PAD_IN: usize,
    const OUT_PAD: usize,
    const RW: usize,
>(
    device: &mut Device,
    snake: &Periodic<In, Chip>,
    conv: &CausalConv<In, Out, Tap>,
    in_buf: &HbmTensor<bf16, Chip, m![FRIn, In]>,
    out_buf: &mut HbmTensor<bf16, Chip, m![FROut, Out]>,
) {
    const {
        assert!(Tap::SIZE == 2);
        assert!(Out::SIZE.is_multiple_of(8));
        assert!(RW == RowGroup::<In, Out, Tile>::SIZE);
        assert!(R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE);
        assert!(FRIn::SIZE.is_multiple_of(RW));
        assert!(FROut::SIZE.is_multiple_of(RW));
        assert!(PAD_IN >= 1);
    };

    let bias_dm: DmTensor<
        f32,
        Chip,
        m![{ Cl<1> }],
        Reduced<In, Out, Tile>,
        m![{ Within<In, Out> }],
    > = conv.bias.to_dm(&mut device.tdma);
    let bias: VrfTensor<f32, Chip, m![{ Cl<1> }], Reduced<In, Out, Tile>, m![{ Within<In, Out> }]> =
        device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .collect::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .to_vrf();
    drop(bias_dm);

    let load_param = |device: &mut Device, v: &HbmTensor<f32, Chip, m![In]>| {
        let dm: DmTensor<f32, Chip, m![{ Cl<1> }], Slices<In, Out, Tile>, m![{ PartIn<In> }]> =
            v.to_dm(&mut device.tdma);
        device
            .sub
            .begin(dm.view())
            .fetch::<m![{ PartIn<In> } / 8], m![In % 8]>()
            .collect::<m![{ PartIn<In> } / 8], m![In % 8]>()
            .to_vrf::<m![{ PartIn<In> }]>()
    };
    let frequency = load_param(device, &snake.frequency);
    let scale = load_param(device, &snake.scale);
    let weight_p = load_param(device, &snake.weight);

    let weights: DmTensor<
        bf16,
        Chip,
        m![{ Cl<1> }],
        Slices<In, Out, Tile>,
        m![Tap, { Within<In, Out> }, { PartIn<In> }],
    > = conv.weight.to_dm(&mut device.tdma);

    for at in 0..Tiles::<R, Tile, 1>::SIZE {
        let halo_tile = Tile::slice_framed(in_buf, PAD_IN - 1 + at * Tile::SIZE);
        let halo_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![Tile % ({ Rows<In, Out, Tile> }) = 1, { PartIn<In> }],
        > = halo_tile
            .tile::<Row<In, Out, Tile>, 1, m![
                Tile / ({ Rows<In, Out, Tile> }) # ({ Symbol<DivAxis<FRIn, RowGroup<In, Out, Tile>>> }),
                Tile % ({ Rows<In, Out, Tile> }) = 1 # ({ Rows<In, Out, Tile> }),
                In
            ]>(0)
            .to_dm(&mut device.tdma);
        let h_ext: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Ext7<1, RW> } = 1, { PartIn<In> }],
        > = unsafe { halo_dm.reshape() };

        let body_tile = Tile::slice_framed(in_buf, PAD_IN + at * Tile::SIZE);
        let body_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { PartIn<In> }],
        > = body_tile.to_dm(&mut device.tdma);

        let mut act_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Ext7<1, RW> }, { PartIn<In> }],
        > = DmTensor::new();

        snake_into_ext::<In, InPart<In>, Slices<In, Out, Tile>, 1, RW, 1, 1>(
            device,
            h_ext,
            &frequency,
            &scale,
            &weight_p,
            &mut act_dm,
            0,
        );
        let b_ext: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Ext7<1, RW> } = { RW }, { PartIn<In> }],
        > = unsafe { body_dm.reshape() };
        snake_into_ext::<In, InPart<In>, Slices<In, Out, Tile>, 1, RW, RW, 1>(
            device,
            b_ext,
            &frequency,
            &scale,
            &weight_p,
            &mut act_dm,
            1,
        );

        let reg0: TrfTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![Out % 8],
            m![{ Lanes<In, Out> }, { SubK<In> }, { FlitPad<In> }],
        > = device
            .sub
            .begin(
                weights
                    .view()
                    .tile::<m![Tap], 1, m![Tap = 1 # Tap, { Within<In, Out> }, { PartIn<In> }]>(0),
            )
            .fetch::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitIn<In>>()
            .collect::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitPad<In>>()
            .to_trf();
        let p0_ext: DmTensor<
            f32,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Ext7<1, RW> } = { RW }, { Within<In, Out> }],
        > = device
            .main
            .begin(act_dm.view().tile::<
                Ext7<1, RW>,
                RW,
                m![{ Ext7<1, RW> } = { RW } # ({ Ext7<1, RW> }), { PartIn<In> }],
            >(0))
            .fetch::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }, { SubK<In> }], FlitIn<In>>()
            .collect::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }, { SubK<In> }], FlitPad<In>>()
            .contract_outer::<
                m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }, { SubK<In> }],
                FlitPad<In>,
                _,
                _,
                _,
            >(&reg0)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }]>()
            .contract_lane::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }], m![Out % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![Out % 8]>()
            .commit();
        let p0: DmTensor<
            f32,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
        > = unsafe { p0_ext.reshape() };

        let reg1: TrfTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![Out % 8],
            m![{ Lanes<In, Out> }, { SubK<In> }, { FlitPad<In> }],
        > = device
            .sub
            .begin(
                weights
                    .view()
                    .tile::<m![Tap], 1, m![Tap = 1 # Tap, { Within<In, Out> }, { PartIn<In> }]>(1),
            )
            .fetch::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitIn<In>>()
            .collect::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitPad<In>>()
            .to_trf();
        let p1_ext: DmTensor<
            f32,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Ext7<1, RW> } = { RW }, { Within<In, Out> }],
        > = device
            .main
            .begin(act_dm.view().tile::<
                Ext7<1, RW>,
                RW,
                m![{ Ext7<1, RW> } = { RW } # ({ Ext7<1, RW> }), { PartIn<In> }],
            >(1))
            .fetch::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }, { SubK<In> }], FlitIn<In>>()
            .collect::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }, { SubK<In> }], FlitPad<In>>()
            .contract_outer::<
                m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }, { SubK<In> }],
                FlitPad<In>,
                _,
                _,
                _,
            >(&reg1)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }]>()
            .contract_lane::<m![{ Ext7<1, RW> } = { RW }, { Lanes<In, Out> }], m![Out % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![Out % 8]>()
            .commit();
        drop(act_dm);
        let p1: DmTensor<
            f32,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
        > = unsafe { p1_ext.reshape() };

        let acc = Op::forward(&Add, &mut *device, (p0.view(), p1.view()));
        drop(p0);
        drop(p1);

        let result: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
        > = device
            .main
            .begin(acc.view())
            .fetch::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
            .collect::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
            >(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias)
            .vector_final()
            .cast::<bf16, m![Out % 8 # 16]>()
            .commit_trim::<m![Out % 8]>()
            .commit();
        drop(acc);

        let dst_tile = Tile::slice_framed_mut(out_buf, OUT_PAD + at * Tile::SIZE);
        result.view().to_hbm_view(&mut device.tdma, dst_tile);
    }
}

/// Framed 4-PE `CausalSnakeLaunch2Full`: reads `in_buf[PAD_IN..]` and `[PAD_IN-1..]`, writes
/// `out_buf[OUT_PAD..]` (in phased rows).
pub fn run_snake2_full_framed_pe4<
    R: AxisName,
    FRIn: AxisName,
    FROut: AxisName,
    In: AxisName,
    Out: AxisName,
    Tile: FramedSlice,
    const PAD_IN: usize,
    const OUT_PAD: usize,
    const RW: usize,
>(
    device: &mut Device,
    snake: &Periodic<In, Chip>,
    conv: &CausalConv2Full<In, Out>,
    in_buf: &HbmTensor<bf16, Chip, m![FRIn, In]>,
    out_buf: &mut HbmTensor<bf16, Chip, m![FROut, Out]>,
) {
    const {
        assert!(Out::SIZE.is_multiple_of(8));
        assert!(RW == RowGroup::<In, Out, Tile>::SIZE);
        assert!(R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE);
        assert!(FRIn::SIZE.is_multiple_of(RW));
        assert!(FROut::SIZE.is_multiple_of(RW));
        assert!(PAD_IN >= 1);
    };

    let bias_dm: DmTensor<
        f32,
        Chip,
        m![{ Cl<1> }],
        Reduced<In, Out, Tile>,
        m![{ Within<In, Out> }],
    > = conv.bias.to_dm(&mut device.tdma);
    let bias: VrfTensor<f32, Chip, m![{ Cl<1> }], Reduced<In, Out, Tile>, m![{ Within<In, Out> }]> =
        device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .collect::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .to_vrf();
    drop(bias_dm);

    let load_param = |device: &mut Device, v: &HbmTensor<f32, Chip, m![In]>| {
        let dm: DmTensor<f32, Chip, m![{ Cl<1> }], Slices<In, Out, Tile>, m![{ PartIn<In> }]> =
            v.to_dm(&mut device.tdma);
        device
            .sub
            .begin(dm.view())
            .fetch::<m![{ PartIn<In> } / 8], m![In % 8]>()
            .collect::<m![{ PartIn<In> } / 8], m![In % 8]>()
            .to_vrf::<m![{ PartIn<In> }]>()
    };
    let frequency = load_param(device, &snake.frequency);
    let scale = load_param(device, &snake.scale);
    let weight_p = load_param(device, &snake.weight);

    let w_dm: DmTensor<
        bf16,
        Chip,
        m![{ Cl<1> }],
        Slices<In, Out, Tile>,
        m![{ Within<In, Out> }, Tap2, { PartIn<In> }],
    > = conv.weight.to_dm(&mut device.tdma);
    let reg: TrfTensor<
        bf16,
        Chip,
        m![{ Cl<1> }],
        Slices<In, Out, Tile>,
        m![Out % 8],
        m![{ Lanes<In, Out> }, Tap2, { SubK<In> }, { FlitPad<In> }],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Out % 8, { Lanes<In, Out> }, Tap2, { SubK<In> }], FlitIn<In>>()
        .collect::<m![Out % 8, { Lanes<In, Out> }, Tap2, { SubK<In> }], FlitPad<In>>()
        .to_trf();
    drop(w_dm);

    for at in 0..Tiles::<R, Tile, 1>::SIZE {
        let halo_tile = Tile::slice_framed(in_buf, PAD_IN - 1 + at * Tile::SIZE);
        let halo_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![Tile % ({ Rows<In, Out, Tile> }) = 1, { PartIn<In> }],
        > = halo_tile
            .tile::<Row<In, Out, Tile>, 1, m![
                Tile / ({ Rows<In, Out, Tile> }) # ({ Symbol<DivAxis<FRIn, RowGroup<In, Out, Tile>>> }),
                Tile % ({ Rows<In, Out, Tile> }) = 1 # ({ Rows<In, Out, Tile> }),
                In
            ]>(0)
            .to_dm(&mut device.tdma);
        let h_ext: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Ext7<1, RW> } = 1, { PartIn<In> }],
        > = unsafe { halo_dm.reshape() };

        let body_tile = Tile::slice_framed(in_buf, PAD_IN + at * Tile::SIZE);
        let body_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { PartIn<In> }],
        > = body_tile.to_dm(&mut device.tdma);

        let mut act_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Ext7<1, RW> }, { PartIn<In> }],
        > = DmTensor::new();

        snake_into_ext::<In, InPart<In>, Slices<In, Out, Tile>, 1, RW, 1, 1>(
            device,
            h_ext,
            &frequency,
            &scale,
            &weight_p,
            &mut act_dm,
            0,
        );
        let b_ext: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Ext7<1, RW> } = { RW }, { PartIn<In> }],
        > = unsafe { body_dm.reshape() };
        snake_into_ext::<In, InPart<In>, Slices<In, Out, Tile>, 1, RW, RW, 1>(
            device,
            b_ext,
            &frequency,
            &scale,
            &weight_p,
            &mut act_dm,
            1,
        );

        let mut col2_ext: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![Tap2, { Ext7<1, RW> } = { RW }, { PartIn<In> }],
        > = DmTensor::new();
        #[unroll]
        for t in 0..2 {
            device
                .main
                .begin(act_dm.view().tile::<
                    Ext7<1, RW>,
                    RW,
                    m![{ Ext7<1, RW> } = { RW } # ({ Ext7<1, RW> }), { PartIn<In> }],
                >(t))
                .fetch::<m![{ Ext7<1, RW> } = { RW }, { SubK<In> }], FlitIn<In>>()
                .collect::<m![{ Ext7<1, RW> } = { RW }, { SubK<In> }], FlitIn<In>>()
                .commit_trim::<FlitIn<In>>()
                .commit_view(col2_ext.view_mut().tile::<m![Tap2], 1, m![
                    Tap2 = 1 #{!} 2,
                    { Ext7<1, RW> } = { RW },
                    { PartIn<In> }
                ]>(t));
        }
        drop(act_dm);

        let col2: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![Tap2, { Row<In, Out, Tile> }, { PartIn<In> }],
        > = unsafe { col2_ext.reshape() };

        let result: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
        > = device
            .main
            .begin(col2.view())
            .fetch::<Time2Full<In, Out, Tile>, FlitIn<In>>()
            .collect::<Time2Full<In, Out, Tile>, FlitPad<In>>()
            .contract_outer::<Time2Full<In, Out, Tile>, FlitPad<In>, _, _, _>(&reg)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }]>()
            .contract_lane::<
                m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
                m![Out % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
            >(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias)
            .vector_final()
            .cast::<bf16, m![Out % 8 # 16]>()
            .commit_trim::<m![Out % 8]>()
            .commit();
        drop(col2);

        let dst_tile = Tile::slice_framed_mut(out_buf, OUT_PAD + at * Tile::SIZE);
        result.view().to_hbm_view(&mut device.tdma, dst_tile);
    }
}

/// Applies `SnakeBeta` ONCE to `[R0, C]` (`C = First = 1536`, `InPart = 48`, 32 chunks x 8 row
/// groups = 256 slices, `CRW` rows/slice) and writes `[PAD..PAD+R0]` into `dst` with at least the
/// trailing 8 rows before `PAD` zeroed (`SnakeBeta(0.0) == 0.0` exact since `weight == -scale`).
pub fn frame_snake_input_pe4<
    R0: AxisName,
    FR0: AxisName,
    CopyTile: FramedSlice,
    RowStep: AxisName,
    C: AxisName,
    const PAD: usize,
    const CRW: usize,
>(
    device: &mut Device,
    snake: &Periodic<C, Chip>,
    src: &HbmTensor<bf16, Chip, m![R0, C]>,
    dst: &mut HbmTensor<bf16, Chip, m![FR0, C]>,
) {
    const {
        assert!(R0::SIZE.is_multiple_of(CopyTile::SIZE));
        assert!(FR0::SIZE == R0::SIZE + PAD);
        assert!(PAD >= Pad8::SIZE && FR0::SIZE.is_multiple_of(Pad8::SIZE));
        assert!(RowStep::SIZE == CRW && CopyTile::SIZE == 8 * CRW);
        assert!(C::SIZE / InPart::<C>::SIZE == 32);
    }
    type Sl<CopyTile, RowStep, C> = m![[CopyTile / RowStep, { Chunks<C> }] # 256];

    zero_lead_at_pe4::<FR0, Pad8, C>(device, dst, PAD - Pad8::SIZE);

    let load_param = |device: &mut Device, v: &HbmTensor<f32, Chip, m![C]>| {
        let dm: DmTensor<f32, Chip, m![{ Cl<1> }], Sl<CopyTile, RowStep, C>, m![{ PartIn<C> }]> =
            v.to_dm(&mut device.tdma);
        device
            .sub
            .begin(dm.view())
            .fetch::<m![{ PartIn<C> } / 8], m![C % 8]>()
            .collect::<m![{ PartIn<C> } / 8], m![C % 8]>()
            .to_vrf::<m![{ PartIn<C> }]>()
    };
    let frequency = load_param(device, &snake.frequency);
    let scale = load_param(device, &snake.scale);
    let weight_p = load_param(device, &snake.weight);

    for at in 0..(R0::SIZE / CopyTile::SIZE) {
        let src_tile = CopyTile::slice_framed(src, at * CopyTile::SIZE);
        let dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Sl<CopyTile, RowStep, C>,
            m![CopyTile % RowStep, { PartIn<C> }],
        > = src_tile.to_dm(&mut device.tdma);
        let in_ext: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Sl<CopyTile, RowStep, C>,
            m![{ Ext7<0, CRW> } = { CRW }, { PartIn<C> }],
        > = unsafe { dm.reshape() };
        let mut act_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Sl<CopyTile, RowStep, C>,
            m![{ Ext7<0, CRW> }, { PartIn<C> }],
        > = DmTensor::new();
        snake_into_ext::<C, InPart<C>, Sl<CopyTile, RowStep, C>, 0, CRW, CRW, 1>(
            device,
            in_ext,
            &frequency,
            &scale,
            &weight_p,
            &mut act_dm,
            0,
        );
        let out_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Sl<CopyTile, RowStep, C>,
            m![CopyTile % RowStep, { PartIn<C> }],
        > = unsafe { act_dm.reshape() };
        let dst_tile = CopyTile::slice_framed_mut(dst, PAD + at * CopyTile::SIZE);
        out_dm.view().to_hbm_view(&mut device.tdma, dst_tile);
    }
}

/// Framed 4-PE split 2-tap `block1.transpose` reading pre-snaked `snaked_buf` (`SnakeBeta` already
/// computed once by [`frame_snake_input_pe4`]), preserving bit-exact `1 + 1` tap FP32 accumulation
/// and full `OutBlock = 384` (`RowGroups = 2`) HBM store contiguity.
pub fn run_block1_transpose_presnaked_pe4<
    R: AxisName,
    FRIn: AxisName,
    FROutPhased: AxisName,
    In: AxisName,
    QOut: AxisName,
    Tap: AxisName,
    Tile: FramedSlice,
    const PAD_IN: usize,
    const OUT_PAD: usize,
>(
    device: &mut Device,
    convs: &[CausalConv<In, QOut, Tap>; 4],
    snaked_buf: &HbmTensor<bf16, Chip, m![FRIn, In]>,
    out_phased: &mut HbmTensor<bf16, Chip, m![FROutPhased, Four, QOut]>,
) {
    const {
        assert!(Tap::SIZE == 2);
        assert!(QOut::SIZE.is_multiple_of(8));
        assert!(R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE);
        assert!(FRIn::SIZE.is_multiple_of(Tile::SIZE));
        assert!(FROutPhased::SIZE.is_multiple_of(Tile::SIZE));
        assert!(PAD_IN >= 1);
    };

    #[unroll]
    for q in 0..4 {
        let conv = &convs[q];
        let bias_dm: DmTensor<
            f32,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, QOut, Tile>,
            m![{ Within<In, QOut> }],
        > = conv.bias.to_dm(&mut device.tdma);
        let bias: VrfTensor<
            f32,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, QOut, Tile>,
            m![{ Within<In, QOut> }],
        > = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![{ Lanes<In, QOut> }], m![QOut % 8]>()
            .collect::<m![{ Lanes<In, QOut> }], m![QOut % 8]>()
            .to_vrf();
        drop(bias_dm);

        let weights: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, QOut, Tile>,
            m![Tap, { Within<In, QOut> }, { PartIn<In> }],
        > = conv.weight.to_dm(&mut device.tdma);

        for at in 0..Tiles::<R, Tile, 1>::SIZE {
            let reg0: TrfTensor<
                bf16,
                Chip,
                m![{ Cl<1> }],
                Slices<In, QOut, Tile>,
                m![QOut % 8],
                m![{ Lanes<In, QOut> }, { SubK<In> }, { FlitPad<In> }],
            > = device
                .sub
                .begin(weights.view().tile::<
                    m![Tap],
                    1,
                    m![Tap = 1 # Tap, { Within<In, QOut> }, { PartIn<In> }],
                >(0))
                .fetch::<m![QOut % 8, { Lanes<In, QOut> }, { SubK<In> }], FlitIn<In>>()
                .collect::<m![QOut % 8, { Lanes<In, QOut> }, { SubK<In> }], FlitPad<In>>()
                .to_trf();
            let col0: DmTensor<
                bf16,
                Chip,
                m![{ Cl<1> }],
                Slices<In, QOut, Tile>,
                m![{ Row<In, QOut, Tile> }, { PartIn<In> }],
            > = Tile::slice_framed(snaked_buf, PAD_IN - 1 + at * Tile::SIZE)
                .to_dm(&mut device.tdma);
            let p0: DmTensor<
                f32,
                Chip,
                m![{ Cl<1> }],
                Slices<In, QOut, Tile>,
                m![{ Row<In, QOut, Tile> }, { Within<In, QOut> }],
            > = device
                .main
                .begin(col0.view())
                .fetch::<Time<In, QOut, Tile>, FlitIn<In>>()
                .collect::<Time<In, QOut, Tile>, FlitPad<In>>()
                .contract_outer::<Time<In, QOut, Tile>, FlitPad<In>, _, _, _>(&reg0)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row<In, QOut, Tile> }, { Lanes<In, QOut> }]>()
                .contract_lane::<m![{ Row<In, QOut, Tile> }, { Lanes<In, QOut> }], m![QOut % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![QOut % 8]>()
                .commit();
            drop(col0);
            drop(reg0);

            let reg1: TrfTensor<
                bf16,
                Chip,
                m![{ Cl<1> }],
                Slices<In, QOut, Tile>,
                m![QOut % 8],
                m![{ Lanes<In, QOut> }, { SubK<In> }, { FlitPad<In> }],
            > = device
                .sub
                .begin(weights.view().tile::<
                    m![Tap],
                    1,
                    m![Tap = 1 # Tap, { Within<In, QOut> }, { PartIn<In> }],
                >(1))
                .fetch::<m![QOut % 8, { Lanes<In, QOut> }, { SubK<In> }], FlitIn<In>>()
                .collect::<m![QOut % 8, { Lanes<In, QOut> }, { SubK<In> }], FlitPad<In>>()
                .to_trf();
            let col1: DmTensor<
                bf16,
                Chip,
                m![{ Cl<1> }],
                Slices<In, QOut, Tile>,
                m![{ Row<In, QOut, Tile> }, { PartIn<In> }],
            > = Tile::slice_framed(snaked_buf, PAD_IN + at * Tile::SIZE).to_dm(&mut device.tdma);
            let p1: DmTensor<
                f32,
                Chip,
                m![{ Cl<1> }],
                Slices<In, QOut, Tile>,
                m![{ Row<In, QOut, Tile> }, { Within<In, QOut> }],
            > = device
                .main
                .begin(col1.view())
                .fetch::<Time<In, QOut, Tile>, FlitIn<In>>()
                .collect::<Time<In, QOut, Tile>, FlitPad<In>>()
                .contract_outer::<Time<In, QOut, Tile>, FlitPad<In>, _, _, _>(&reg1)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Row<In, QOut, Tile> }, { Lanes<In, QOut> }]>()
                .contract_lane::<m![{ Row<In, QOut, Tile> }, { Lanes<In, QOut> }], m![QOut % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![QOut % 8]>()
                .commit();
            drop(col1);
            drop(reg1);

            let acc = Op::forward(&Add, &mut *device, (p0.view(), p1.view()));
            drop(p0);
            drop(p1);

            let result: DmTensor<
                bf16,
                Chip,
                m![{ Cl<1> }],
                Reduced<In, QOut, Tile>,
                m![{ Row<In, QOut, Tile> }, { Within<In, QOut> }],
            > = device
                .main
                .begin(acc.view())
                .fetch::<m![{ Row<In, QOut, Tile> }, { Lanes<In, QOut> }], m![QOut % 8]>()
                .collect::<m![{ Row<In, QOut, Tile> }, { Lanes<In, QOut> }], m![QOut % 8]>()
                .vector_init()
                .vector_inter_slice_reduce::<
                    Reduced<In, QOut, Tile>,
                    m![{ Row<In, QOut, Tile> }, { Lanes<In, QOut> }],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &bias)
                .vector_final()
                .cast::<bf16, m![QOut % 8 # 16]>()
                .commit_trim::<m![QOut % 8]>()
                .commit();
            drop(acc);

            let dst_tile = Tile::slice_framed_phase_mut(out_phased, OUT_PAD + at * Tile::SIZE, q);
            result.view().to_hbm_view(&mut device.tdma, dst_tile);
        }
        drop(weights);
        drop(bias);
    }
}

/// Framed 4-PE `CausalSnakeLaunch7` (`3+3+1` TRF): reads `in_buf[PAD..]` and `[PAD-H..]`, returns
/// unframed `[R, Out]`.
pub fn run_snake7_framed_pe4<
    R: AxisName,
    FR: AxisName,
    In: AxisName,
    Out: AxisName,
    Tile: FramedSlice,
    const PAD: usize,
    const D: usize,
    const H: usize,
    const RW: usize,
>(
    device: &mut Device,
    snake: &Periodic<In, Chip>,
    conv: &CausalConv7<In, Out>,
    in_buf: &HbmTensor<bf16, Chip, m![FR, In]>,
) -> HbmTensor<bf16, Chip, m![R, Out]> {
    const {
        assert!(Out::SIZE.is_multiple_of(8));
        assert!(H >= 6 * D && H <= RW && RW.is_multiple_of(H));
        assert!(RW == RowGroup7::<In, Out, Tile>::SIZE);
        assert!(R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE);
        assert!(FR::SIZE.is_multiple_of(RW) && PAD >= H);
    };
    type Count<R, Tile> = Symbol<Tiles<R, Tile, 1>>;

    let bias_dm: DmTensor<
        f32,
        Chip,
        m![{ Cl<1> }],
        Reduced7<In, Out, Tile>,
        m![{ Within7<In, Out> }],
    > = conv.bias.to_dm(&mut device.tdma);
    let bias: VrfTensor<
        f32,
        Chip,
        m![{ Cl<1> }],
        Reduced7<In, Out, Tile>,
        m![{ Within7<In, Out> }],
    > = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![{ Lanes7<In, Out> }], m![Out % 8]>()
        .collect::<m![{ Lanes7<In, Out> }], m![Out % 8]>()
        .to_vrf();
    drop(bias_dm);

    let load_param = |device: &mut Device, v: &HbmTensor<f32, Chip, m![In]>| {
        let dm: DmTensor<f32, Chip, m![{ Cl<1> }], Slices7<In, Out, Tile>, m![{ PartIn7<In> }]> =
            v.to_dm(&mut device.tdma);
        device
            .sub
            .begin(dm.view())
            .fetch::<m![{ PartIn7<In> } / 8], m![In % 8]>()
            .collect::<m![{ PartIn7<In> } / 8], m![In % 8]>()
            .to_vrf::<m![{ PartIn7<In> }]>()
    };
    let frequency = load_param(device, &snake.frequency);
    let scale = load_param(device, &snake.scale);
    let weight_p = load_param(device, &snake.weight);

    let w0_dm: DmTensor<
        bf16,
        Chip,
        m![{ Cl<1> }],
        Slices7<In, Out, Tile>,
        m![{ Within7<In, Out> }, Tap3, { PartIn7<In> }],
    > = conv.g0.to_dm(&mut device.tdma);
    let w1_dm: DmTensor<
        bf16,
        Chip,
        m![{ Cl<1> }],
        Slices7<In, Out, Tile>,
        m![{ Within7<In, Out> }, Tap3, { PartIn7<In> }],
    > = conv.g1.to_dm(&mut device.tdma);
    let w2_dm: DmTensor<
        bf16,
        Chip,
        m![{ Cl<1> }],
        Slices7<In, Out, Tile>,
        m![{ Within7<In, Out> }, { PartIn7<In> }],
    > = conv.g2.to_dm(&mut device.tdma);

    let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile> }, { Cl<1> }, Tile, Out]> =
        HbmTensor::new();

    for at in 0..Tiles::<R, Tile, 1>::SIZE {
        let halo_tile = Tile::slice_framed(in_buf, PAD - H + at * Tile::SIZE);
        let h_ext: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7<In, Out, Tile>,
            m![{ Ext7<H, RW> } = { H }, { PartIn7<In> }],
        > = if const { H == RW } {
            let dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<1> }],
                Slices7<In, Out, Tile>,
                m![{ Row7<In, Out, Tile> }, { PartIn7<In> }],
            > = halo_tile.to_dm(&mut device.tdma);
            unsafe { dm.reshape() }
        } else {
            let dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<1> }],
                Slices7<In, Out, Tile>,
                m![Tile % ({ Rows7<In, Out, Tile> }) = { H }, { PartIn7<In> }],
            > = halo_tile
                .tile::<Row7<In, Out, Tile>, H, m![
                    Tile / ({ Rows7<In, Out, Tile> }) # ({ Symbol<DivAxis<FR, RowGroup7<In, Out, Tile>>> }),
                    Tile % ({ Rows7<In, Out, Tile> }) = { H } # ({ Rows7<In, Out, Tile> }),
                    In
                ]>(0)
                .to_dm(&mut device.tdma);
            unsafe { dm.reshape() }
        };

        let body_tile = Tile::slice_framed(in_buf, PAD + at * Tile::SIZE);
        let body_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7<In, Out, Tile>,
            m![{ Row7<In, Out, Tile> }, { PartIn7<In> }],
        > = body_tile.to_dm(&mut device.tdma);

        let mut act_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7<In, Out, Tile>,
            m![{ Ext7<H, RW> }, { PartIn7<In> }],
        > = DmTensor::new();

        snake_into_ext::<In, InPart7<In>, Slices7<In, Out, Tile>, H, RW, H, 1>(
            device,
            h_ext,
            &frequency,
            &scale,
            &weight_p,
            &mut act_dm,
            0,
        );
        let b_ext: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7<In, Out, Tile>,
            m![{ Ext7<H, RW> } = { RW }, { PartIn7<In> }],
        > = unsafe { body_dm.reshape() };
        snake_into_ext::<In, InPart7<In>, Slices7<In, Out, Tile>, H, RW, RW, 1>(
            device,
            b_ext,
            &frequency,
            &scale,
            &weight_p,
            &mut act_dm,
            H,
        );

        let base_off = H - 6 * D;
        let reg0: TrfTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7<In, Out, Tile>,
            m![Out % 8],
            m![{ Lanes7<In, Out> }, Tap3, { SubK7<In> }, { FlitPad<In> }],
        > = device
            .sub
            .begin(w0_dm.view())
            .fetch::<m![Out % 8, { Lanes7<In, Out> }, Tap3, { SubK7<In> }], FlitIn<In>>()
            .collect::<m![Out % 8, { Lanes7<In, Out> }, Tap3, { SubK7<In> }], FlitPad<In>>()
            .to_trf();
        let mut col0_ext: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7<In, Out, Tile>,
            m![Tap3, { Ext7<H, RW> } = { RW }, { PartIn7<In> }],
        > = DmTensor::new();
        #[unroll]
        for t in 0..3 {
            device
                .main
                .begin(act_dm.view().tile::<
                    Ext7<H, RW>,
                    RW,
                    m![{ Ext7<H, RW> } = { RW } # ({ Ext7<H, RW> }), { PartIn7<In> }],
                >(base_off + t * D))
                .fetch::<m![{ Ext7<H, RW> } = { RW }, { SubK7<In> }], FlitIn<In>>()
                .collect::<m![{ Ext7<H, RW> } = { RW }, { SubK7<In> }], FlitIn<In>>()
                .commit_trim::<FlitIn<In>>()
                .commit_view(col0_ext.view_mut().tile::<m![Tap3], 1, m![
                    Tap3 = 1 #{!} 3,
                    { Ext7<H, RW> } = { RW },
                    { PartIn7<In> }
                ]>(t));
        }
        let col0: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7<In, Out, Tile>,
            m![Tap3, { Row7<In, Out, Tile> }, { PartIn7<In> }],
        > = unsafe { col0_ext.reshape() };
        let p0: DmTensor<
            f32,
            Chip,
            m![{ Cl<1> }],
            Slices7<In, Out, Tile>,
            m![{ Row7<In, Out, Tile> }, { Within7<In, Out> }],
        > = device
            .main
            .begin(col0.view())
            .fetch::<Time7Triple<In, Out, Tile>, FlitIn<In>>()
            .collect::<Time7Triple<In, Out, Tile>, FlitPad<In>>()
            .contract_outer::<Time7Triple<In, Out, Tile>, FlitPad<In>, _, _, _>(&reg0)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }]>()
            .contract_lane::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }], m![Out % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![Out % 8]>()
            .commit();
        drop(col0);

        let reg1: TrfTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7<In, Out, Tile>,
            m![Out % 8],
            m![{ Lanes7<In, Out> }, Tap3, { SubK7<In> }, { FlitPad<In> }],
        > = device
            .sub
            .begin(w1_dm.view())
            .fetch::<m![Out % 8, { Lanes7<In, Out> }, Tap3, { SubK7<In> }], FlitIn<In>>()
            .collect::<m![Out % 8, { Lanes7<In, Out> }, Tap3, { SubK7<In> }], FlitPad<In>>()
            .to_trf();
        let mut col1_ext: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7<In, Out, Tile>,
            m![Tap3, { Ext7<H, RW> } = { RW }, { PartIn7<In> }],
        > = DmTensor::new();
        #[unroll]
        for t in 0..3 {
            device
                .main
                .begin(act_dm.view().tile::<
                    Ext7<H, RW>,
                    RW,
                    m![{ Ext7<H, RW> } = { RW } # ({ Ext7<H, RW> }), { PartIn7<In> }],
                >(base_off + (3 + t) * D))
                .fetch::<m![{ Ext7<H, RW> } = { RW }, { SubK7<In> }], FlitIn<In>>()
                .collect::<m![{ Ext7<H, RW> } = { RW }, { SubK7<In> }], FlitIn<In>>()
                .commit_trim::<FlitIn<In>>()
                .commit_view(col1_ext.view_mut().tile::<m![Tap3], 1, m![
                    Tap3 = 1 #{!} 3,
                    { Ext7<H, RW> } = { RW },
                    { PartIn7<In> }
                ]>(t));
        }
        let col1: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7<In, Out, Tile>,
            m![Tap3, { Row7<In, Out, Tile> }, { PartIn7<In> }],
        > = unsafe { col1_ext.reshape() };
        let p1: DmTensor<
            f32,
            Chip,
            m![{ Cl<1> }],
            Slices7<In, Out, Tile>,
            m![{ Row7<In, Out, Tile> }, { Within7<In, Out> }],
        > = device
            .main
            .begin(col1.view())
            .fetch::<Time7Triple<In, Out, Tile>, FlitIn<In>>()
            .collect::<Time7Triple<In, Out, Tile>, FlitPad<In>>()
            .contract_outer::<Time7Triple<In, Out, Tile>, FlitPad<In>, _, _, _>(&reg1)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }]>()
            .contract_lane::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }], m![Out % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![Out % 8]>()
            .commit();
        drop(col1);
        let acc01 = Op::forward(&Add, &mut *device, (p0.view(), p1.view()));
        drop(p0);
        drop(p1);

        let reg2: TrfTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7<In, Out, Tile>,
            m![Out % 8],
            m![{ Lanes7<In, Out> }, { SubK7<In> }, { FlitPad<In> }],
        > = device
            .sub
            .begin(w2_dm.view())
            .fetch::<m![Out % 8, { Lanes7<In, Out> }, { SubK7<In> }], FlitIn<In>>()
            .collect::<m![Out % 8, { Lanes7<In, Out> }, { SubK7<In> }], FlitPad<In>>()
            .to_trf();
        let tap6_view = act_dm.view().tile::<
            Ext7<H, RW>,
            RW,
            m![{ Ext7<H, RW> } = { RW } # ({ Ext7<H, RW> }), { PartIn7<In> }],
        >(H);
        let p2_ext: DmTensor<
            f32,
            Chip,
            m![{ Cl<1> }],
            Slices7<In, Out, Tile>,
            m![{ Ext7<H, RW> } = { RW }, { Within7<In, Out> }],
        > = device
            .main
            .begin(tap6_view)
            .fetch::<m![{ Ext7<H, RW> } = { RW }, { Lanes7<In, Out> }, { SubK7<In> }], FlitIn<In>>()
            .collect::<m![{ Ext7<H, RW> } = { RW }, { Lanes7<In, Out> }, { SubK7<In> }], FlitPad<In>>()
            .contract_outer::<
                m![{ Ext7<H, RW> } = { RW }, { Lanes7<In, Out> }, { SubK7<In> }],
                FlitPad<In>,
                _,
                _,
                _,
            >(&reg2)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Ext7<H, RW> } = { RW }, { Lanes7<In, Out> }]>()
            .contract_lane::<m![{ Ext7<H, RW> } = { RW }, { Lanes7<In, Out> }], m![Out % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![Out % 8]>()
            .commit();
        drop(act_dm);
        let p2: DmTensor<
            f32,
            Chip,
            m![{ Cl<1> }],
            Slices7<In, Out, Tile>,
            m![{ Row7<In, Out, Tile> }, { Within7<In, Out> }],
        > = unsafe { p2_ext.reshape() };
        let acc = Op::forward(&Add, &mut *device, (acc01.view(), p2.view()));
        drop(acc01);
        drop(p2);

        let result: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Reduced7<In, Out, Tile>,
            m![{ Row7<In, Out, Tile> }, { Within7<In, Out> }],
        > = device
            .main
            .begin(acc.view())
            .fetch::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }], m![Out % 8]>()
            .collect::<m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }], m![Out % 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<
                Reduced7<In, Out, Tile>,
                m![{ Row7<In, Out, Tile> }, { Lanes7<In, Out> }],
            >(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias)
            .vector_final()
            .cast::<bf16, m![Out % 8 # 16]>()
            .commit_trim::<m![Out % 8]>()
            .commit();
        drop(acc);

        result.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<Count<R, Tile>, 1, m![
                { Count<R, Tile> } = 1 #{!} ({ Count<R, Tile> }),
                { Cl<1> },
                Tile,
                Out
            ]>(at),
        );
    }

    unsafe { output.reshape() }
}

/// Framed 4-PE `CausalSnakeLaunch7Full` (single-TRF 7-tap): reads `in_buf[PAD..]` and `[PAD-H..]`,
/// returns unframed `[R, Out]`.
pub fn run_snake7_full_framed_pe4<
    R: AxisName,
    FR: AxisName,
    In: AxisName,
    Out: AxisName,
    Tile: FramedSlice,
    const PAD: usize,
    const D: usize,
    const H: usize,
    const RW: usize,
>(
    device: &mut Device,
    snake: &Periodic<In, Chip>,
    conv: &CausalConv7Full<In, Out>,
    in_buf: &HbmTensor<bf16, Chip, m![FR, In]>,
) -> HbmTensor<bf16, Chip, m![R, Out]> {
    const {
        assert!(Out::SIZE.is_multiple_of(8));
        assert!(H >= 6 * D && H <= RW && RW.is_multiple_of(H));
        assert!(RW == RowGroup7Full::<In, Out, Tile>::SIZE);
        assert!(R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE);
        assert!(FR::SIZE.is_multiple_of(RW) && PAD >= H);
    };
    type Count<R, Tile> = Symbol<Tiles<R, Tile, 1>>;

    let bias_dm: DmTensor<
        f32,
        Chip,
        m![{ Cl<1> }],
        Reduced7Full<In, Out, Tile>,
        m![{ Within7Full<In, Out> }],
    > = conv.bias.to_dm(&mut device.tdma);
    let bias: VrfTensor<
        f32,
        Chip,
        m![{ Cl<1> }],
        Reduced7Full<In, Out, Tile>,
        m![{ Within7Full<In, Out> }],
    > = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![{ Lanes7Full<In, Out> }], m![Out % 8]>()
        .collect::<m![{ Lanes7Full<In, Out> }], m![Out % 8]>()
        .to_vrf();
    drop(bias_dm);

    let load_param = |device: &mut Device, v: &HbmTensor<f32, Chip, m![In]>| {
        let dm: DmTensor<
            f32,
            Chip,
            m![{ Cl<1> }],
            Slices7Full<In, Out, Tile>,
            m![{ PartIn7<In> }],
        > = v.to_dm(&mut device.tdma);
        device
            .sub
            .begin(dm.view())
            .fetch::<m![{ PartIn7<In> } / 8], m![In % 8]>()
            .collect::<m![{ PartIn7<In> } / 8], m![In % 8]>()
            .to_vrf::<m![{ PartIn7<In> }]>()
    };
    let frequency = load_param(device, &snake.frequency);
    let scale = load_param(device, &snake.scale);
    let weight_p = load_param(device, &snake.weight);

    let w_dm: DmTensor<
        bf16,
        Chip,
        m![{ Cl<1> }],
        Slices7Full<In, Out, Tile>,
        m![{ Within7Full<In, Out> }, Tap7, { PartIn7<In> }],
    > = conv.weight.to_dm(&mut device.tdma);
    let reg: TrfTensor<
        bf16,
        Chip,
        m![{ Cl<1> }],
        Slices7Full<In, Out, Tile>,
        m![Out % 8],
        m![{ Lanes7Full<In, Out> }, Tap7, { SubK7<In> }, { FlitPad<In> }],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Out % 8, { Lanes7Full<In, Out> }, Tap7, { SubK7<In> }], FlitIn<In>>()
        .collect::<m![Out % 8, { Lanes7Full<In, Out> }, Tap7, { SubK7<In> }], FlitPad<In>>()
        .to_trf();
    drop(w_dm);

    let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile> }, { Cl<1> }, Tile, Out]> =
        HbmTensor::new();

    for at in 0..Tiles::<R, Tile, 1>::SIZE {
        let halo_tile = Tile::slice_framed(in_buf, PAD - H + at * Tile::SIZE);
        let h_ext: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7Full<In, Out, Tile>,
            m![{ Ext7<H, RW> } = { H }, { PartIn7<In> }],
        > = if const { H == RW } {
            let dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<1> }],
                Slices7Full<In, Out, Tile>,
                m![{ Row7Full<In, Out, Tile> }, { PartIn7<In> }],
            > = halo_tile.to_dm(&mut device.tdma);
            unsafe { dm.reshape() }
        } else {
            let dm: DmTensor<
                bf16,
                Chip,
                m![{ Cl<1> }],
                Slices7Full<In, Out, Tile>,
                m![Tile % ({ Rows7Full<In, Out, Tile> }) = { H }, { PartIn7<In> }],
            > = halo_tile
                .tile::<Row7Full<In, Out, Tile>, H, m![
                    Tile / ({ Rows7Full<In, Out, Tile> }) # ({ Symbol<DivAxis<FR, RowGroup7Full<In, Out, Tile>>> }),
                    Tile % ({ Rows7Full<In, Out, Tile> }) = { H } # ({ Rows7Full<In, Out, Tile> }),
                    In
                ]>(0)
                .to_dm(&mut device.tdma);
            unsafe { dm.reshape() }
        };

        let body_tile = Tile::slice_framed(in_buf, PAD + at * Tile::SIZE);
        let body_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7Full<In, Out, Tile>,
            m![{ Row7Full<In, Out, Tile> }, { PartIn7<In> }],
        > = body_tile.to_dm(&mut device.tdma);

        let mut act_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7Full<In, Out, Tile>,
            m![{ Ext7<H, RW> }, { PartIn7<In> }],
        > = DmTensor::new();

        snake_into_ext::<In, InPart7<In>, Slices7Full<In, Out, Tile>, H, RW, H, 1>(
            device,
            h_ext,
            &frequency,
            &scale,
            &weight_p,
            &mut act_dm,
            0,
        );
        let b_ext: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7Full<In, Out, Tile>,
            m![{ Ext7<H, RW> } = { RW }, { PartIn7<In> }],
        > = unsafe { body_dm.reshape() };
        snake_into_ext::<In, InPart7<In>, Slices7Full<In, Out, Tile>, H, RW, RW, 1>(
            device,
            b_ext,
            &frequency,
            &scale,
            &weight_p,
            &mut act_dm,
            H,
        );

        let mut col7_ext: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7Full<In, Out, Tile>,
            m![Tap7, { Ext7<H, RW> } = { RW }, { PartIn7<In> }],
        > = DmTensor::new();
        let base_off = H - 6 * D;
        #[unroll]
        for t in 0..7 {
            device
                .main
                .begin(act_dm.view().tile::<
                    Ext7<H, RW>,
                    RW,
                    m![{ Ext7<H, RW> } = { RW } # ({ Ext7<H, RW> }), { PartIn7<In> }],
                >(base_off + t * D))
                .fetch::<m![{ Ext7<H, RW> } = { RW }, { SubK7<In> }], FlitIn<In>>()
                .collect::<m![{ Ext7<H, RW> } = { RW }, { SubK7<In> }], FlitIn<In>>()
                .commit_trim::<FlitIn<In>>()
                .commit_view(col7_ext.view_mut().tile::<m![Tap7], 1, m![
                    Tap7 = 1 #{!} 7,
                    { Ext7<H, RW> } = { RW },
                    { PartIn7<In> }
                ]>(t));
        }
        drop(act_dm);

        let col7: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices7Full<In, Out, Tile>,
            m![Tap7, { Row7Full<In, Out, Tile> }, { PartIn7<In> }],
        > = unsafe { col7_ext.reshape() };

        let result: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Reduced7Full<In, Out, Tile>,
            m![{ Row7Full<In, Out, Tile> }, { Within7Full<In, Out> }],
        > = device
            .main
            .begin(col7.view())
            .fetch::<Time7Full<In, Out, Tile>, FlitIn<In>>()
            .collect::<Time7Full<In, Out, Tile>, FlitPad<In>>()
            .contract_outer::<Time7Full<In, Out, Tile>, FlitPad<In>, _, _, _>(&reg)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Row7Full<In, Out, Tile> }, { Lanes7Full<In, Out> }]>()
            .contract_lane::<m![{ Row7Full<In, Out, Tile> }, { Lanes7Full<In, Out> }], m![Out % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_inter_slice_reduce::<
                Reduced7Full<In, Out, Tile>,
                m![{ Row7Full<In, Out, Tile> }, { Lanes7Full<In, Out> }],
            >(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias)
            .vector_final()
            .cast::<bf16, m![Out % 8 # 16]>()
            .commit_trim::<m![Out % 8]>()
            .commit();
        drop(col7);

        result.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<Count<R, Tile>, 1, m![
                { Count<R, Tile> } = 1 #{!} ({ Count<R, Tile> }),
                { Cl<1> },
                Tile,
                Out
            ]>(at),
        );
    }

    unsafe { output.reshape() }
}

/// Framed 4-PE `CausalSnakeResidualLaunch`: reads unframed `input: [R, In]` and framed residual
/// `res_buf[PAD..PAD+R]`, writes into `out_buf[PAD..PAD+R]`.
pub fn run_snake_residual_into_framed_pe4<
    R: AxisName,
    FRRes: AxisName,
    FROut: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: FramedSlice,
    const PAD: usize,
>(
    device: &mut Device,
    snake: &Periodic<In, Chip>,
    conv: &CausalConv<In, Out, Tap>,
    input: &HbmTensor<bf16, Chip, m![R, In]>,
    res_buf: &HbmTensor<bf16, Chip, m![FRRes, In]>,
    out_buf: &mut HbmTensor<bf16, Chip, m![FROut, In]>,
) {
    const {
        assert!(Tap::SIZE == 1);
        assert!(In::SIZE == Out::SIZE && Out::SIZE.is_multiple_of(8));
        assert!(R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE);
        assert!(FRRes::SIZE.is_multiple_of(RowGroup::<In, Out, Tile>::SIZE));
        assert!(FROut::SIZE.is_multiple_of(RowGroup::<In, Out, Tile>::SIZE));
    };
    type Count<R, Tile> = Symbol<Tiles<R, Tile, 1>>;

    let bias_dm: DmTensor<
        f32,
        Chip,
        m![{ Cl<1> }],
        Reduced<In, Out, Tile>,
        m![{ Within<In, Out> }],
    > = conv.bias.to_dm(&mut device.tdma);
    let bias: VrfTensor<f32, Chip, m![{ Cl<1> }], Reduced<In, Out, Tile>, m![{ Within<In, Out> }]> =
        device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .collect::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .to_vrf();
    drop(bias_dm);

    let load_param = |device: &mut Device, v: &HbmTensor<f32, Chip, m![In]>| {
        let dm: DmTensor<f32, Chip, m![{ Cl<1> }], Slices<In, Out, Tile>, m![{ PartIn<In> }]> =
            v.to_dm(&mut device.tdma);
        device
            .sub
            .begin(dm.view())
            .fetch::<m![{ PartIn<In> } / 8], m![In % 8]>()
            .collect::<m![{ PartIn<In> } / 8], m![In % 8]>()
            .to_vrf::<m![{ PartIn<In> }]>()
    };
    let frequency = load_param(device, &snake.frequency);
    let scale = load_param(device, &snake.scale);
    let weight_p = load_param(device, &snake.weight);

    let w_dm: DmTensor<
        bf16,
        Chip,
        m![{ Cl<1> }],
        Slices<In, Out, Tile>,
        m![{ Within<In, Out> }, { PartIn<In> }],
    > = conv
        .weight
        .view()
        .tile::<m![Tap], 1, m![
            Tap = 1 # Tap,
            { Blocks<In, Out> },
            { Chunks<In> },
            { Within<In, Out> },
            { PartIn<In> }
        ]>(0)
        .to_dm(&mut device.tdma);
    let register: TrfTensor<
        bf16,
        Chip,
        m![{ Cl<1> }],
        Slices<In, Out, Tile>,
        m![Out % 8],
        m![{ Lanes<In, Out> }, { SubK<In> }, { FlitPad<In> }],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitIn<In>>()
        .collect::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitPad<In>>()
        .to_trf();
    drop(w_dm);

    let in_view: HbmTensorView<'_, bf16, Chip, m![{ Count<R, Tile> }, { Cl<1> }, Tile, In]> =
        unsafe { input.view().reshape() };

    for at in 0..Tiles::<R, Tile, 1>::SIZE {
        let col_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { PartIn<In> }],
        > = in_view
            .tile::<Count<R, Tile>, 1, m![
                { Count<R, Tile> } = 1 # ({ Count<R, Tile> }),
                { Cl<1> },
                Tile,
                In
            ]>(at)
            .to_dm(&mut device.tdma);

        let turns: DmTensor<
            i32,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { PartIn<In> }],
        > = device
            .main
            .begin(col_dm.view())
            .fetch::<m![{ Row<In, Out, Tile> }, { PartIn<In> } / 8], m![In % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Row<In, Out, Tile> }, { PartIn<In> } / 8], m![In % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Row<In, Out, Tile> }, { PartIn<In> } / 8, In % 8 / 4 % 2],
                m![In % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &frequency)
            .vector_widen_concat::<m![{ Row<In, Out, Tile> }, { PartIn<In> } / 8], m![In % 8]>()
            .vector_fp_to_fxp(SNAKE_INTEGER)
            .vector_final()
            .commit_trim::<m![In % 8]>()
            .commit();

        type XChk<In, Out, Tile> = Symbol<VrfChunk<RowGroup<In, Out, Tile>, InPart<In>, 1024>>;
        type XGrp<In, Out, Tile> = Symbol<VrfGroups<RowGroup<In, Out, Tile>, InPart<In>, 1024>>;
        let col_q: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ XGrp<In, Out, Tile> }, { XChk<In, Out, Tile> }, { PartIn<In> }],
        > = unsafe { col_dm.reshape() };
        let turns_q: DmTensor<
            i32,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ XGrp<In, Out, Tile> }, { XChk<In, Out, Tile> }, { PartIn<In> }],
        > = unsafe { turns.reshape() };
        let mut act_q: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ XGrp<In, Out, Tile> }, { XChk<In, Out, Tile> }, { PartIn<In> }],
        > = DmTensor::new();
        for c in 0..VrfGroups::<RowGroup<In, Out, Tile>, InPart<In>, 1024>::SIZE {
            let x_vrf: VrfTensor<
                f32,
                Chip,
                m![{ Cl<1> }],
                Slices<In, Out, Tile>,
                m![{ XChk<In, Out, Tile> }, { PartIn<In> }],
            > = device
                .sub
                .begin(col_q.view().tile::<XGrp<In, Out, Tile>, 1, m![
                    { XGrp<In, Out, Tile> } = 1 # ({ XGrp<In, Out, Tile> }),
                    { XChk<In, Out, Tile> },
                    { PartIn<In> }
                ]>(c))
                .fetch::<m![{ XChk<In, Out, Tile> }, { PartIn<In> } / 8], m![In % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ XChk<In, Out, Tile> }, { PartIn<In> } / 8], m![In % 8]>()
                .to_vrf();
            device
                .main
                .begin(turns_q.view().tile::<
                    XGrp<In, Out, Tile>,
                    1,
                    m![
                        { XGrp<In, Out, Tile> } = 1 # ({ XGrp<In, Out, Tile> }),
                        { XChk<In, Out, Tile> },
                        { PartIn<In> }
                    ],
                >(c))
                .fetch::<m![{ XChk<In, Out, Tile> }, { PartIn<In> } / 8], m![In % 8]>()
                .collect::<m![{ XChk<In, Out, Tile> }, { PartIn<In> } / 8], m![In % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::LeftShift, SNAKE_DROPPED as i32)
                .vector_fxp(FxpBinaryOp::LogicRightShift, SNAKE_DROPPED as i32)
                .vector_fxp_to_fp(SNAKE_INTEGER)
                .vector_narrow_split::<
                    m![{ XChk<In, Out, Tile> }, { PartIn<In> } / 8, In % 8 / 4 % 2],
                    m![In % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), TAU)
                .vector_fp_unary(FpUnaryOp::Cos)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &weight_p)
                .vector_fp_binary(FpBinaryOp::AddF, &scale)
                .vector_widen_concat::<
                    m![{ XChk<In, Out, Tile> }, { PartIn<In> } / 8],
                    m![In % 8],
                >()
                .vector_clip(ClipBinaryOpF32::Add, &x_vrf)
                .vector_final()
                .cast::<bf16, m![In % 8 # 16]>()
                .commit_trim::<m![In % 8]>()
                .commit_view(act_q.view_mut().tile::<
                    XGrp<In, Out, Tile>,
                    1,
                    m![
                        { XGrp<In, Out, Tile> } = 1 #{!} ({ XGrp<In, Out, Tile> }),
                        { XChk<In, Out, Tile> },
                        { PartIn<In> }
                    ],
                >(c));
        }
        drop(col_q);
        drop(turns_q);
        let act_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { PartIn<In> }],
        > = unsafe { act_q.reshape() };

        let res_tile: HbmTensorView<'_, bf16, Chip, m![Tile # FRRes, Out]> =
            unsafe { Tile::slice_framed(res_buf, PAD + at * Tile::SIZE).reshape() };
        let res_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
        > = res_tile.to_dm(&mut device.tdma);

        let biased: DmTensor<
            f32,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
        > = device
            .main
            .begin(act_dm.view())
            .fetch::<Time<In, Out, Tile>, FlitIn<In>>()
            .collect::<Time<In, Out, Tile>, FlitPad<In>>()
            .contract_outer::<Time<In, Out, Tile>, FlitPad<In>, _, _, _>(&register)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }]>()
            .contract_lane::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_inter_slice_reduce::<
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
            >(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias)
            .vector_final()
            .commit_trim::<m![Out % 8]>()
            .commit();
        drop(act_dm);

        type RChk<In, Out, Tile> =
            Symbol<VrfChunk<RowGroup<In, Out, Tile>, OutBlock<In, Out>, 1024>>;
        type RGrp<In, Out, Tile> =
            Symbol<VrfGroups<RowGroup<In, Out, Tile>, OutBlock<In, Out>, 1024>>;
        let biased_q: DmTensor<
            f32,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, Out, Tile>,
            m![{ RGrp<In, Out, Tile> }, { RChk<In, Out, Tile> }, { Within<In, Out> }],
        > = unsafe { biased.reshape() };
        let res_q: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, Out, Tile>,
            m![{ RGrp<In, Out, Tile> }, { RChk<In, Out, Tile> }, { Within<In, Out> }],
        > = unsafe { res_dm.reshape() };
        let mut result_q: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, Out, Tile>,
            m![{ RGrp<In, Out, Tile> }, { RChk<In, Out, Tile> }, { Within<In, Out> }],
        > = DmTensor::new();
        for c in 0..VrfGroups::<RowGroup<In, Out, Tile>, OutBlock<In, Out>, 1024>::SIZE {
            let res_vrf: VrfTensor<
                f32,
                Chip,
                m![{ Cl<1> }],
                Reduced<In, Out, Tile>,
                m![{ RChk<In, Out, Tile> }, { Within<In, Out> }],
            > = device
                .sub
                .begin(res_q.view().tile::<RGrp<In, Out, Tile>, 1, m![
                    { RGrp<In, Out, Tile> } = 1 # ({ RGrp<In, Out, Tile> }),
                    { RChk<In, Out, Tile> },
                    { Within<In, Out> }
                ]>(c))
                .fetch::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .to_vrf();
            device
                .main
                .begin(biased_q.view().tile::<RGrp<In, Out, Tile>, 1, m![
                    { RGrp<In, Out, Tile> } = 1 # ({ RGrp<In, Out, Tile> }),
                    { RChk<In, Out, Tile> },
                    { Within<In, Out> }
                ]>(c))
                .fetch::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .collect::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &res_vrf)
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit_view(result_q.view_mut().tile::<RGrp<In, Out, Tile>, 1, m![
                    { RGrp<In, Out, Tile> } = 1 #{!} ({ RGrp<In, Out, Tile> }),
                    { RChk<In, Out, Tile> },
                    { Within<In, Out> }
                ]>(c));
        }
        drop(biased_q);
        drop(res_q);
        let result: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
        > = unsafe { result_q.reshape() };

        let dst_tile: HbmTensorViewMut<'_, bf16, Chip, m![Tile #{!} FROut, Out]> =
            unsafe { Tile::slice_framed_mut(out_buf, PAD + at * Tile::SIZE).reshape() };
        result.view().to_hbm_view(&mut device.tdma, dst_tile);
    }
}

/// Framed 4-PE `OutputSnakeConv7Clamp`: reads `in_buf[PAD..]` and `[PAD-6..]`, returns `[R]`.
pub fn run_output_framed_pe4<
    R: AxisName,
    FR: AxisName,
    In: AxisName,
    const PAD: usize,
    const WAVE_ROWS: usize,
>(
    device: &mut Device,
    snake: &Periodic<In, Chip>,
    conv: &OutputConv7<In>,
    in_buf: &HbmTensor<bf16, Chip, m![FR, In]>,
) -> HbmTensor<bf16, Chip, m![R]> {
    const {
        assert!(In::SIZE.is_multiple_of(16));
        assert!(WAVE_ROWS == OutWaveRowsPe4::<R>::SIZE);
        assert!(R::SIZE == OutWaves::<R, 1>::SIZE * WAVE_ROWS);
        assert!(FR::SIZE.is_multiple_of(OutRow240::SIZE) && PAD >= 6);
    }
    type Waves<R> = Symbol<OutWaves<R, 1>>;

    let bias_dm: DmTensor<f32, Chip, m![{ Cl<1> }], OutSl<R, 1>, m![Out8]> =
        conv.bias.to_dm(&mut device.tdma);
    let bias: VrfTensor<f32, Chip, m![{ Cl<1> }], OutSl<R, 1>, m![Out8]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![1], m![Out8]>()
        .collect::<m![1], m![Out8]>()
        .to_vrf();
    drop(bias_dm);

    let load_param = |device: &mut Device, v: &HbmTensor<f32, Chip, m![In]>| {
        let dm: DmTensor<f32, Chip, m![{ Cl<1> }], OutSl<R, 1>, m![In]> = v.to_dm(&mut device.tdma);
        device
            .sub
            .begin(dm.view())
            .fetch::<m![In / 8], m![In % 8]>()
            .collect::<m![In / 8], m![In % 8]>()
            .to_vrf::<m![In]>()
    };
    let frequency = load_param(device, &snake.frequency);
    let scale = load_param(device, &snake.scale);
    let weight_p = load_param(device, &snake.weight);

    let w_dm: DmTensor<bf16, Chip, m![{ Cl<1> }], OutSl<R, 1>, m![Out8, Win14, In]> =
        conv.weight.to_dm(&mut device.tdma);
    let w_trf: TrfTensor<
        bf16,
        Chip,
        m![{ Cl<1> }],
        OutSl<R, 1>,
        m![Out8],
        m![Win14, In / 16, In % 16 # 16],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Out8, Win14, In / 16], m![In % 16]>()
        .collect::<m![Out8, Win14, In / 16], m![In % 16 # 16]>()
        .to_trf();
    drop(w_dm);

    let mut out_hbm: HbmTensor<
        bf16,
        Chip,
        m![{ Waves<R> }, { Cl<1> }, { Symbol<OutSlices<R, 1>> }, OutRow240],
    > = HbmTensor::new();

    for wave in 0..OutWaves::<R, 1>::SIZE {
        let halo_wave: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Symbol<OutSlices<R, 1>> } # ({ Symbol<DivAxis<FR, OutRow240>> }), OutRow240, In],
        > = unsafe {
            in_buf
                .view()
                .tile::<m![FR], WAVE_ROWS, m![FR = { WAVE_ROWS } # FR, In]>(
                    PAD - 6 + wave * WAVE_ROWS,
                )
                .reshape()
        };
        let halo_dm: DmTensor<bf16, Chip, m![{ Cl<1> }], OutSl<R, 1>, m![OutRow240 = 6, In]> =
            halo_wave
                .tile::<m![OutRow240], 6, m![
                    { Symbol<OutSlices<R, 1>> } # ({ Symbol<DivAxis<FR, OutRow240>> }),
                    OutRow240 = 6 # 240,
                    In
                ]>(0)
                .to_dm(&mut device.tdma);

        let body_wave: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Symbol<OutSlices<R, 1>> } # ({ Symbol<DivAxis<FR, OutRow240>> }), OutRow240, In],
        > = unsafe {
            in_buf
                .view()
                .tile::<m![FR], WAVE_ROWS, m![FR = { WAVE_ROWS } # FR, In]>(PAD + wave * WAVE_ROWS)
                .reshape()
        };
        let body_dm: DmTensor<bf16, Chip, m![{ Cl<1> }], OutSl<R, 1>, m![OutRow240, In]> =
            body_wave.to_dm(&mut device.tdma);

        let mut act_dm: DmTensor<bf16, Chip, m![{ Cl<1> }], OutSl<R, 1>, m![OutExt246, In]> =
            DmTensor::new();

        let h_ext: DmTensor<bf16, Chip, m![{ Cl<1> }], OutSl<R, 1>, m![OutExt246 = 6, In]> =
            unsafe { halo_dm.reshape() };
        snake_into_out246::<R, In, 6, 1>(
            device,
            h_ext,
            &frequency,
            &scale,
            &weight_p,
            &mut act_dm,
            0,
        );

        let b_ext: DmTensor<bf16, Chip, m![{ Cl<1> }], OutSl<R, 1>, m![OutExt246 = 240, In]> =
            unsafe { body_dm.reshape() };
        snake_into_out246::<R, In, 240, 1>(
            device,
            b_ext,
            &frequency,
            &scale,
            &weight_p,
            &mut act_dm,
            6,
        );

        let mut col14_ext: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            OutSl<R, 1>,
            m![OutGroups30, OutExt246 = 14, In],
        > = DmTensor::new();
        for g in 0..OutGroups30::SIZE {
            device
                .main
                .begin(act_dm.view().tile::<m![OutExt246], 14, m![OutExt246 = 14 # 246, In]>(
                    g * Out8::SIZE,
                ))
                .fetch::<m![OutExt246 = 14, In / 16], m![In % 16]>()
                .collect::<m![OutExt246 = 14, In / 16], m![In % 16]>()
                .commit_trim::<m![In % 16]>()
                .commit_view(col14_ext.view_mut().tile::<
                    m![OutGroups30],
                    1,
                    m![OutGroups30 = 1 #{!} 30, OutExt246 = 14, In],
                >(g));
        }
        drop(act_dm);
        let col14: DmTensor<bf16, Chip, m![{ Cl<1> }], OutSl<R, 1>, m![OutGroups30, Win14, In]> =
            unsafe { col14_ext.reshape() };

        let out_dm: DmTensor<bf16, Chip, m![{ Cl<1> }], OutSl<R, 1>, m![OutGroups30, Out8]> =
            device
                .main
                .begin(col14.view())
                .fetch::<m![OutGroups30, Win14, In / 16], m![In % 16]>()
                .collect::<m![OutGroups30, Win14, In / 16], m![In % 16 # 16]>()
                .contract_outer::<m![OutGroups30, Win14, In / 16], m![In % 16 # 16], _, _, _>(
                    &w_trf,
                )
                .contract_packet::<m![1]>()
                .contract_time::<m![OutGroups30]>()
                .contract_lane::<m![OutGroups30], m![Out8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &bias)
                .vector_clip(ClipBinaryOpF32::Max, -1.0f32)
                .vector_clip(ClipBinaryOpF32::Min, 1.0f32)
                .vector_final()
                .cast::<bf16, m![Out8 # 16]>()
                .commit_trim::<m![Out8]>()
                .commit();
        drop(col14);

        let out_240: DmTensor<bf16, Chip, m![{ Cl<1> }], OutSl<R, 1>, m![OutRow240]> =
            unsafe { out_dm.reshape() };
        out_240.view().to_hbm_view(
            &mut device.tdma,
            out_hbm.view_mut().tile::<Waves<R>, 1, m![
                { Waves<R> } = 1 #{!} ({ Waves<R> }),
                { Cl<1> },
                { Symbol<OutSlices<R, 1>> },
                OutRow240
            ]>(wave),
        );
    }
    unsafe { out_hbm.reshape() }
}

/// Framed 4-PE 1-tap dense projection (`CausalDense1`) writing `[R, Out]` directly into
/// `out_buf[OUT_PAD..OUT_PAD+R]`.
pub fn run_dense1_into_framed_pe4<
    R: AxisName,
    FROut: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: FramedSlice,
    const OUT_PAD: usize,
>(
    device: &mut Device,
    conv: &CausalConv<In, Out, Tap>,
    input: &HbmTensor<bf16, Chip, m![R, In]>,
    out_buf: &mut HbmTensor<bf16, Chip, m![FROut, Out]>,
) {
    const {
        assert!(Tap::SIZE == 1);
        assert!(Out::SIZE.is_multiple_of(8));
        assert!(R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE);
        assert!(FROut::SIZE.is_multiple_of(Tile::SIZE));
    }
    type Count<R, Tile> = Symbol<Tiles<R, Tile, 1>>;

    let bias_dm: DmTensor<
        f32,
        Chip,
        m![{ Cl<1> }],
        Reduced<In, Out, Tile>,
        m![{ Within<In, Out> }],
    > = conv.bias.to_dm(&mut device.tdma);
    let bias: VrfTensor<f32, Chip, m![{ Cl<1> }], Reduced<In, Out, Tile>, m![{ Within<In, Out> }]> =
        device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .collect::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .to_vrf();
    drop(bias_dm);

    let w_dm: DmTensor<
        bf16,
        Chip,
        m![{ Cl<1> }],
        Slices<In, Out, Tile>,
        m![{ Within<In, Out> }, { PartIn<In> }],
    > = conv
        .weight
        .view()
        .tile::<m![Tap], 1, m![
            Tap = 1 # Tap,
            { Blocks<In, Out> },
            { Chunks<In> },
            { Within<In, Out> },
            { PartIn<In> }
        ]>(0)
        .to_dm(&mut device.tdma);
    let register: TrfTensor<
        bf16,
        Chip,
        m![{ Cl<1> }],
        Slices<In, Out, Tile>,
        m![Out % 8],
        m![{ Lanes<In, Out> }, { SubK<In> }, { FlitPad<In> }],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitIn<In>>()
        .collect::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitPad<In>>()
        .to_trf();
    drop(w_dm);

    let in_view: HbmTensorView<'_, bf16, Chip, m![{ Count<R, Tile> }, { Cl<1> }, Tile, In]> =
        unsafe { input.view().reshape() };

    for at in 0..Tiles::<R, Tile, 1>::SIZE {
        let col_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { PartIn<In> }],
        > = in_view
            .tile::<Count<R, Tile>, 1, m![
                { Count<R, Tile> } = 1 # ({ Count<R, Tile> }),
                { Cl<1> },
                Tile,
                In
            ]>(at)
            .to_dm(&mut device.tdma);

        let out: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
        > = device
            .main
            .begin(col_dm.view())
            .fetch::<Time<In, Out, Tile>, FlitIn<In>>()
            .collect::<Time<In, Out, Tile>, FlitPad<In>>()
            .contract_outer::<Time<In, Out, Tile>, FlitPad<In>, _, _, _>(&register)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }]>()
            .contract_lane::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_inter_slice_reduce::<
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
            >(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias)
            .vector_final()
            .cast::<bf16, m![Out % 8 # 16]>()
            .commit_trim::<m![Out % 8]>()
            .commit();
        drop(col_dm);

        let dst_tile = Tile::slice_framed_mut(out_buf, OUT_PAD + at * Tile::SIZE);
        out.view().to_hbm_view(&mut device.tdma, dst_tile);
    }
}

/// Framed 4-PE 1-tap dense projection with fused FP32 residual addition reading the residual from
/// `res_buf[RES_PAD..RES_PAD+R]` and returning unframed `[R, Out]`.
pub fn run_dense1_res_from_framed_pe4<
    R: AxisName,
    FRRes: AxisName,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    Tile: FramedSlice,
    const RES_PAD: usize,
>(
    device: &mut Device,
    conv: &CausalConv<In, Out, Tap>,
    input: &HbmTensor<bf16, Chip, m![R, In]>,
    res_buf: &HbmTensor<bf16, Chip, m![FRRes, Out]>,
) -> HbmTensor<bf16, Chip, m![R, Out]> {
    const {
        assert!(Tap::SIZE == 1);
        assert!(Out::SIZE.is_multiple_of(8));
        assert!(R::SIZE == Tiles::<R, Tile, 1>::SIZE * Tile::SIZE);
        assert!(FRRes::SIZE.is_multiple_of(Tile::SIZE));
    }
    type Count<R, Tile> = Symbol<Tiles<R, Tile, 1>>;

    let bias_dm: DmTensor<
        f32,
        Chip,
        m![{ Cl<1> }],
        Reduced<In, Out, Tile>,
        m![{ Within<In, Out> }],
    > = conv.bias.to_dm(&mut device.tdma);
    let bias: VrfTensor<f32, Chip, m![{ Cl<1> }], Reduced<In, Out, Tile>, m![{ Within<In, Out> }]> =
        device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .collect::<m![{ Lanes<In, Out> }], m![Out % 8]>()
            .to_vrf();
    drop(bias_dm);

    let w_dm: DmTensor<
        bf16,
        Chip,
        m![{ Cl<1> }],
        Slices<In, Out, Tile>,
        m![{ Within<In, Out> }, { PartIn<In> }],
    > = conv
        .weight
        .view()
        .tile::<m![Tap], 1, m![
            Tap = 1 # Tap,
            { Blocks<In, Out> },
            { Chunks<In> },
            { Within<In, Out> },
            { PartIn<In> }
        ]>(0)
        .to_dm(&mut device.tdma);
    let register: TrfTensor<
        bf16,
        Chip,
        m![{ Cl<1> }],
        Slices<In, Out, Tile>,
        m![Out % 8],
        m![{ Lanes<In, Out> }, { SubK<In> }, { FlitPad<In> }],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitIn<In>>()
        .collect::<m![Out % 8, { Lanes<In, Out> }, { SubK<In> }], FlitPad<In>>()
        .to_trf();
    drop(w_dm);

    let in_view: HbmTensorView<'_, bf16, Chip, m![{ Count<R, Tile> }, { Cl<1> }, Tile, In]> =
        unsafe { input.view().reshape() };
    let mut output: HbmTensor<bf16, Chip, m![{ Count<R, Tile> }, { Cl<1> }, Tile, Out]> =
        HbmTensor::new();

    for at in 0..Tiles::<R, Tile, 1>::SIZE {
        let col_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Slices<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { PartIn<In> }],
        > = in_view
            .tile::<Count<R, Tile>, 1, m![
                { Count<R, Tile> } = 1 # ({ Count<R, Tile> }),
                { Cl<1> },
                Tile,
                In
            ]>(at)
            .to_dm(&mut device.tdma);
        let res_dm: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
        > = Tile::slice_framed(res_buf, RES_PAD + at * Tile::SIZE).to_dm(&mut device.tdma);

        let biased: DmTensor<
            f32,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
        > = device
            .main
            .begin(col_dm.view())
            .fetch::<Time<In, Out, Tile>, FlitIn<In>>()
            .collect::<Time<In, Out, Tile>, FlitPad<In>>()
            .contract_outer::<Time<In, Out, Tile>, FlitPad<In>, _, _, _>(&register)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }]>()
            .contract_lane::<m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_inter_slice_reduce::<
                Reduced<In, Out, Tile>,
                m![{ Row<In, Out, Tile> }, { Lanes<In, Out> }],
            >(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias)
            .vector_final()
            .commit_trim::<m![Out % 8]>()
            .commit();
        drop(col_dm);

        type RChk<In, Out, Tile> =
            Symbol<VrfChunk<RowGroup<In, Out, Tile>, OutBlock<In, Out>, 1024>>;
        type RGrp<In, Out, Tile> =
            Symbol<VrfGroups<RowGroup<In, Out, Tile>, OutBlock<In, Out>, 1024>>;
        let biased_q: DmTensor<
            f32,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, Out, Tile>,
            m![{ RGrp<In, Out, Tile> }, { RChk<In, Out, Tile> }, { Within<In, Out> }],
        > = unsafe { biased.reshape() };
        let res_q: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, Out, Tile>,
            m![{ RGrp<In, Out, Tile> }, { RChk<In, Out, Tile> }, { Within<In, Out> }],
        > = unsafe { res_dm.reshape() };
        let mut out_q: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, Out, Tile>,
            m![{ RGrp<In, Out, Tile> }, { RChk<In, Out, Tile> }, { Within<In, Out> }],
        > = DmTensor::new();
        for c in 0..VrfGroups::<RowGroup<In, Out, Tile>, OutBlock<In, Out>, 1024>::SIZE {
            let res_vrf: VrfTensor<
                f32,
                Chip,
                m![{ Cl<1> }],
                Reduced<In, Out, Tile>,
                m![{ RChk<In, Out, Tile> }, { Within<In, Out> }],
            > = device
                .sub
                .begin(res_q.view().tile::<RGrp<In, Out, Tile>, 1, m![
                    { RGrp<In, Out, Tile> } = 1 # ({ RGrp<In, Out, Tile> }),
                    { RChk<In, Out, Tile> },
                    { Within<In, Out> }
                ]>(c))
                .fetch::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .to_vrf();
            device
                .main
                .begin(biased_q.view().tile::<RGrp<In, Out, Tile>, 1, m![
                    { RGrp<In, Out, Tile> } = 1 # ({ RGrp<In, Out, Tile> }),
                    { RChk<In, Out, Tile> },
                    { Within<In, Out> }
                ]>(c))
                .fetch::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .collect::<m![{ RChk<In, Out, Tile> }, { Lanes<In, Out> }], m![Out % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &res_vrf)
                .vector_final()
                .cast::<bf16, m![Out % 8 # 16]>()
                .commit_trim::<m![Out % 8]>()
                .commit_view(out_q.view_mut().tile::<RGrp<In, Out, Tile>, 1, m![
                    { RGrp<In, Out, Tile> } = 1 #{!} ({ RGrp<In, Out, Tile> }),
                    { RChk<In, Out, Tile> },
                    { Within<In, Out> }
                ]>(c));
        }
        drop(biased_q);
        drop(res_q);
        let result: DmTensor<
            bf16,
            Chip,
            m![{ Cl<1> }],
            Reduced<In, Out, Tile>,
            m![{ Row<In, Out, Tile> }, { Within<In, Out> }],
        > = unsafe { out_q.reshape() };

        result.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<Count<R, Tile>, 1, m![
                { Count<R, Tile> } = 1 #{!} ({ Count<R, Tile> }),
                { Cl<1> },
                Tile,
                Out
            ]>(at),
        );
    }

    unsafe { output.reshape() }
}
