//! Rows in HBM projected by a register-resident row tile.
//!
//! - Each cluster holds its half of a block of rows in the register file, one K group a slice,
//!   while the pass's weight, resident in data memory, streams past it in 64-byte packets of
//!   eight outputs by four features, each packet over every row group of the tile.
//! - Slices are output groups by K groups; the K groups' FP32 partials sum in the inter-slice
//!   reduction of the same command, and each output rounds to BF16 once.
//! - A block's rows are written in every output group's slices; the next block arrives, and the
//!   register of the next fills, while the current block contracts.
//! - A bias adds `bias / parts` to every K group's partial sums before the reduction, so each
//!   output still rounds once; FP32 outputs hold the reduced sums unrounded.

use core::marker::PhantomData;

use super::Matrix;
use super::kernel::{Contraction, Rounded, Tiling, Unrounded};
use crate::Op;
use crate::schedule::algebra::{Context, Mapping, Transfer, is_legal_mapping};
use crate::specialize::contraction::{self, RowConfig};
use furiosa_opt_std::prelude::*;

pub(crate) mod dm;
pub(crate) mod dm_fp8;
pub(crate) mod grouped;
mod live;
mod tiled;

pub(crate) use tiled::QkvPackedSink;

/// Five-level hardware placement of a register-resident row-tile projection weight slab.
pub(crate) struct RowTileMap<I, O, R, Chips = m![1]>(PhantomData<(I, O, R, Chips)>);

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Mapping for RowTileMap<I, O, R, Chips> {
    type Sequence = m![{ Bs<R> }, { Symbol<Passes<I, O, R>> }];
    type Chip = Chips;
    type Cluster = Cluster<R>;
    type Slice = Slices<I, O, R>;
    type InSlice = m![O % ({ Ns<I, O, R> }), I % ({ Ks<I, O, R> })];
}

/// Rows projected by `weight` plus `bias`, block by block, into `Out` rows.
pub(crate) struct Projection<
    'a,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Bias,
    Out = bf16,
    W = HbmTensor<bf16, Chips, m![O, I]>,
> {
    weight: &'a W,
    bias: &'a Bias,
    rows: PhantomData<(I, O, R, Chips, Out)>,
}

impl<'a, I: AxisName, O: AxisName, R: AxisName, Chips: M, Bias, Out, W>
    Projection<'a, I, O, R, Chips, Bias, Out, W>
{
    pub(crate) const fn new(weight: &'a W, bias: &'a Bias) -> Self {
        const {
            assert!(is_legal_mapping::<RowTileMap<I, O, R, Chips>>());
            let _ = (Self::context(), Self::transfer());
        }
        Self {
            weight,
            bias,
            rows: PhantomData,
        }
    }

    pub(crate) const fn context() -> Context {
        contraction::context()
    }

    pub(crate) const fn transfer() -> Transfer {
        Transfer::Tdma
    }
}

/// The storage layout determines how a row projection lands one weight slab and schedules a pass.
pub(crate) trait Slab<I: AxisName, O: AxisName, R: AxisName, Chips: M> {
    type Loaded;
    const SLAB_BYTES: usize;

    fn slab(&self, device: &mut Device, pass: usize) -> Self::Loaded;

    fn slab_quarter(
        &self,
        device: &mut Device,
        pass: usize,
        quarter: usize,
        dst: &mut Self::Loaded,
    ) {
        if quarter == 0 {
            *dst = self.slab(device, pass);
        }
    }

    fn contract<Bias, D, E>(
        device: &mut Device,
        slab: &Self::Loaded,
        offsets: &Bias::Pass,
        register: &Register<I, O, R, Chips>,
        kept: &mut Result<D, I, O, R, Chips, E>,
    ) where
        Bias: Offset<I, O, R, Chips>,
        D: Rounding,
        E: M;

    fn pass<Bias, D, SourceOrder, SinkOrder, S, Store>(
        &self,
        device: &mut Device,
        bias: &Bias,
        pass: usize,
        rows: &S,
        store: Store,
    ) where
        Bias: Offset<I, O, R, Chips>,
        D: Rounding,
        SourceOrder: M,
        SinkOrder: M,
        S: Source<I, O, R, Chips, Order = SourceOrder>,
        Store: FnMut(&mut Device, &Result<D, I, O, R, Chips, SinkOrder>, usize);

    /// Single-block multi-pass schedule: load activations once into TRF and overlap next-pass
    /// slab DMA and prior-pass stores with Main contraction when two slabs fit in DM.
    fn single_block<Bias, D, SourceOrder, SinkOrder, S, Store>(
        &self,
        device: &mut Device,
        bias: &Bias,
        rows: &S,
        mut store: Store,
    ) where
        Bias: Offset<I, O, R, Chips>,
        D: Rounding,
        SourceOrder: M,
        SinkOrder: M,
        S: Source<I, O, R, Chips, Order = SourceOrder>,
        Store: FnMut(&mut Device, &Result<D, I, O, R, Chips, SinkOrder>, usize),
    {
        let passes = <Passes<I, O, R> as AxisName>::SIZE;
        let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        rows.to_dm(device, 0, &mut first);
        let mut slab = self.slab(device, 0);
        let mut offsets = bias.pass(device, 0);
        let register = fill(device, &first);
        let mut kept: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
        if const { 2 * Self::SLAB_BYTES <= 10 * 32 * 1024 } {
            let mut held: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
            Self::contract::<Bias, D, SinkOrder>(device, &slab, &offsets, &register, &mut kept);
            slab = self.slab(device, 1);
            offsets = bias.pass(device, 1);
            #[unroll]
            for pair in 0..(passes - 2) / 2 {
                let odd = 2 * pair + 1;
                Self::contract::<Bias, D, SinkOrder>(device, &slab, &offsets, &register, &mut held);
                store(device, &kept, odd - 1);
                slab = self.slab(device, odd + 1);
                offsets = bias.pass(device, odd + 1);
                let even = odd + 1;
                Self::contract::<Bias, D, SinkOrder>(device, &slab, &offsets, &register, &mut kept);
                store(device, &held, odd);
                slab = self.slab(device, even + 1);
                offsets = bias.pass(device, even + 1);
            }
            if const { <Passes<I, O, R> as AxisName>::SIZE % 2 == 0 } {
                Self::contract::<Bias, D, SinkOrder>(device, &slab, &offsets, &register, &mut held);
                store(device, &kept, passes - 2);
                store(device, &held, passes - 1);
            } else {
                Self::contract::<Bias, D, SinkOrder>(device, &slab, &offsets, &register, &mut held);
                store(device, &kept, passes - 3);
                slab = self.slab(device, passes - 1);
                offsets = bias.pass(device, passes - 1);
                Self::contract::<Bias, D, SinkOrder>(device, &slab, &offsets, &register, &mut kept);
                store(device, &held, passes - 2);
                store(device, &kept, passes - 1);
            }
        } else {
            Self::contract::<Bias, D, SinkOrder>(device, &slab, &offsets, &register, &mut kept);
            store(device, &kept, 0);
            #[unroll]
            for pass in 1..passes {
                slab = self.slab(device, pass);
                offsets = bias.pass(device, pass);
                Self::contract::<Bias, D, SinkOrder>(device, &slab, &offsets, &register, &mut kept);
                store(device, &kept, pass);
            }
        }
    }
}

/// Features of one K group.
#[derive(Clone, Debug)]
pub(crate) struct Chunked<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for Chunked<I, O, R> {
    const NAME: Ident = Ident::new("RowChunk");
    const SIZE: usize = I::SIZE / RowConfig::new(I::SIZE, O::SIZE, R::SIZE).parts;
}

/// Each slice keeps its output group's outputs over one K group; tile `at` is pass `at`.
impl<I: AxisName, O: AxisName, R: AxisName> Tiling<I, O> for Chunked<I, O, R> {
    type Cluster = Cluster<R>;
    type Slices = Slices<I, O, R>;
    type Rows = m![O % ({ Ns<I, O, R> })];
    type Inputs = m![I % ({ Ks<I, O, R> })];
    type Restorations = m![O % ({ Ns<I, O, R> }) / ({ Ns<I, O, R> })];
    type Restored = m![O % ({ Ns<I, O, R> })];

    fn to_dm<D: MaterializableScalar, X: M, K: M, E: M>(
        device: &mut Device,
        tensor: &HbmTensor<D, X, m![O, { K }]>,
        at: usize,
    ) -> DmTensor<D, X, Cluster<R>, Slices<I, O, R>, E> {
        tensor
            .view()
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![O % ({ Np<I, O, R> }) # O, { K }]>(at)
            .to_dm(&mut device.tdma)
    }
}

/// Outputs a slice computes in a pass.
#[derive(Clone, Debug)]
pub struct SliceOutputs<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for SliceOutputs<I, O, R> {
    const NAME: Ident = Ident::new("RowSliceOutputs");
    const SIZE: usize = RowConfig::new(I::SIZE, O::SIZE, R::SIZE).outputs(R::SIZE);
}

/// Outputs a pass computes.
#[derive(Clone, Debug)]
pub struct PassOutputs<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for PassOutputs<I, O, R> {
    const NAME: Ident = Ident::new("RowPassOutputs");
    const SIZE: usize = {
        let tiling = RowConfig::new(I::SIZE, O::SIZE, R::SIZE);
        256 / tiling.parts * tiling.outputs(R::SIZE)
    };
}

/// Outputs a slice keeps of each row after the reduction.
#[derive(Clone, Debug)]
pub struct KeptOutputs<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for KeptOutputs<I, O, R> {
    const NAME: Ident = Ident::new("RowKeptOutputs");
    const SIZE: usize = RowConfig::new(I::SIZE, O::SIZE, R::SIZE).kept;
}

/// Weight passes.
#[derive(Clone, Debug)]
pub struct Passes<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for Passes<I, O, R> {
    const NAME: Ident = Ident::new("RowPasses");
    const SIZE: usize = RowConfig::new(I::SIZE, O::SIZE, R::SIZE).passes;
}

/// Rows a cluster holds of a block.
#[derive(Clone, Debug)]
pub struct Half<R>(PhantomData<(R,)>);

impl<R: AxisName> AxisName for Half<R> {
    const NAME: Ident = Ident::new("RowHalf");
    const SIZE: usize = contraction::half(R::SIZE);
}

/// The rows of one block, both clusters'.
#[derive(Clone, Debug)]
pub struct RowBlock<R>(PhantomData<(R,)>);

impl<R: AxisName> AxisName for RowBlock<R> {
    const NAME: Ident = Ident::new("RowBlock");
    const SIZE: usize = 2 * Half::<R>::SIZE;
}

/// The blocks of the rows, in row order.
#[derive(Clone, Debug)]
pub struct RowBlocks<R>(PhantomData<(R,)>);

impl<R: AxisName> AxisName for RowBlocks<R> {
    const NAME: Ident = Ident::new("RowBlocks");
    const SIZE: usize = R::SIZE / (2 * Half::<R>::SIZE);
}

type Ks<I, O, R> = Symbol<Chunked<I, O, R>>;
type Ns<I, O, R> = Symbol<SliceOutputs<I, O, R>>;
type Np<I, O, R> = Symbol<PassOutputs<I, O, R>>;
type Nr<I, O, R> = Symbol<KeptOutputs<I, O, R>>;
type Hr<R> = Symbol<Half<R>>;
type B<R> = Symbol<RowBlock<R>>;
pub(crate) type Bs<R> = Symbol<RowBlocks<R>>;

/// A whole HBM burst unit, in bytes.
pub(super) const HBM_UNIT: usize = 256;

#[derive(Clone, Debug)]
pub(crate) struct BurstChunk<D, R, W>(PhantomData<(D, R, W)>);

impl<D: Scalar, R: AxisName, W: AxisName> AxisName for BurstChunk<D, R, W> {
    const NAME: Ident = Ident::new("BurstChunk");
    const SIZE: usize = W::SIZE / burst_cols(Half::<R>::SIZE, W::SIZE, D::BITS / 8);
}

#[derive(Clone, Debug)]
pub(crate) struct BurstPeRows<D, R, W>(PhantomData<(D, R, W)>);

impl<D: Scalar, R: AxisName, W: AxisName> AxisName for BurstPeRows<D, R, W> {
    const NAME: Ident = Ident::new("BurstPeRows");
    const SIZE: usize = 4 / burst_cols(Half::<R>::SIZE, W::SIZE, D::BITS / 8);
}

type Bc<D, R, W> = Symbol<BurstChunk<D, R, W>>;
type Bp<D, R, W> = Symbol<BurstPeRows<D, R, W>>;

pub(crate) type BurstDm<D, R, W, Span, Chips> = DmTensor<
    D,
    Chips,
    Cluster<R>,
    m![
        W % ({ Symbol<Span> }) / ({ Bc<D, R, Span> }),
        { B<R> } % ({ Bp<D, R, Span> }),
        { B<R> } % ({ Hr<R> }) / ({ Bp<D, R, Span> }) # 64
    ],
    m![W % ({ Bc<D, R, Span> })],
>;

/// K-part chunk size for K-blocked FP8 activation tensors.
#[derive(Clone, Debug)]
pub struct KChunk<W, const P: usize>(PhantomData<W>);

impl<W: AxisName, const P: usize> AxisName for KChunk<W, P> {
    const NAME: Ident = Ident::new("KChunk");
    const SIZE: usize = W::SIZE / P;
}

#[derive(Clone, Copy, Default, DeviceSend)]
pub struct QuantizeRows<const P: usize>;

impl<const P: usize> AxisName for QuantCopyParts<P> {
    const NAME: Ident = Ident::new("QuantCopyParts");
    const SIZE: usize = P;
}

#[derive(Clone, Debug)]
struct QuantRowSlots<const P: usize>;

impl<const P: usize> AxisName for QuantRowSlots<P> {
    const NAME: Ident = Ident::new("QuantRowSlots");
    const SIZE: usize = 256 / P;
}

impl<const P: usize> QuantizeRows<P> {
    pub const fn new() -> Self {
        Self
    }

    pub(super) fn run_tiles<R: AxisName, W: AxisName, Chips: M>(
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![R, W]>,
        live_tiles: Option<usize>,
    ) -> QuantizedRows<R, W, P, Chips> {
        type Kc<W, const P: usize> = Symbol<KChunk<W, P>>;
        type Cp<const P: usize> = Symbol<QuantCopyParts<P>>;
        type Rs<const P: usize> = Symbol<QuantRowSlots<P>>;
        type StagedDm<D, R, W, const P: usize, Chips> = DmTensor<
            D,
            Chips,
            m![R % 128 / 64],
            m![R % 64 / 8 # ({ Rs<P> }), W / ({ Kc<W, P> })],
            m![R % 8, W % ({ Kc<W, P> })],
        >;

        const {
            assert!(R::SIZE.is_multiple_of(128));
            assert!(W::SIZE.is_multiple_of(P));
            assert!(256usize.is_multiple_of(P));
            assert!(QuantRowSlots::<P>::SIZE >= 8);
            assert!(KChunk::<W, P>::SIZE.is_multiple_of(8));
        }

        if const {
            (P == 16 || P == 32 || P == 64)
                && R::SIZE.is_multiple_of(256)
                && KChunk::<W, P>::SIZE.is_multiple_of(16)
        } {
            #[derive(Clone, Debug)]
            struct Rows256<const P0: usize>;
            impl<const P0: usize> AxisName for Rows256<P0> {
                const NAME: Ident = Ident::new("QuantRows256");
                const SIZE: usize = if P0 == 16 || P0 == 32 || P0 == 64 {
                    P0 / 2
                } else {
                    8
                };
            }
            #[derive(Clone, Debug)]
            struct Parts256<const P0: usize>;
            impl<const P0: usize> AxisName for Parts256<P0> {
                const NAME: Ident = Ident::new("QuantParts256");
                const SIZE: usize = if P0 == 16 || P0 == 32 || P0 == 64 {
                    P0
                } else {
                    16
                };
            }
            type R256<const P0: usize> = Symbol<Rows256<P0>>;
            type Cp256<const P0: usize> = Symbol<Parts256<P0>>;
            type Staged256<D, R, W, const P0: usize, Chips> = DmTensor<
                D,
                Chips,
                m![R % 256 / 128],
                m![R % 128 / ({ R256<P0> }), W / ({ Kc<W, P0> })],
                m![R % ({ R256<P0> }), W % ({ Kc<W, P0> })],
            >;
            let tiles = R::SIZE / 256;
            let mut codes: HbmTensor<
                f8e4m3,
                Chips,
                m![R / 128, W / ({ Kc<W, P> }), R % 128, W % ({ Kc<W, P> })],
            > = HbmTensor::new();
            let mut scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();

            let load_tile =
                |device: &mut Device, at: usize, dst: &mut Staged256<bf16, R, W, P, Chips>| {
                    input
                        .view()
                        .tile::<m![R / 256], 1, m![R / 256 = 1 # (R / 256), R % 256, W]>(at)
                        .to_dm_view(&mut device.tdma, dst.view_mut());
                };
            let mut quant_and_store = |device: &mut Device,
                                       src: &Staged256<bf16, R, W, P, Chips>,
                                       out_f8: &mut Staged256<f8e4m3, R, W, P, Chips>,
                                       at: usize| {
                let scales_dm: DmTensor<
                    f32,
                    Chips,
                    m![R % 256 / 128],
                    m![R % 128 / ({ R256<P> }), { Cp256<P> }],
                    m![R % ({ R256<P> })],
                > = device
                    .main
                    .begin(src.view())
                    .fetch::<m![R % ({ R256<P> }), W % ({ Kc<W, P> }) / 16], m![W % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![R % ({ R256<P> }), W % ({ Kc<W, P> }) / 8], m![W % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
                    .vector_narrow_split::<m![R % ({ R256<P> }), W % ({ Kc<W, P> }) / 4], m![W % 4]>()
                    .vector_intra_slice_reduce::<W, m![R % ({ R256<P> })], m![1 # 4]>(
                        IntraSliceReduceOpF32::Max,
                    )
                    .vector_fp_div(448.0_f32)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
                    .vector_inter_slice_reduce::<
                        m![R % 128 / ({ R256<P> }), { Cp256<P> }],
                        m![R % ({ R256<P> })],
                    >(InterSliceReduceOpF32::Max)
                    .vector_final()
                    .transpose::<m![R % ({ R256<P> }) / 2], m![R % 2 # 8]>()
                    .commit_trim::<m![R % 2]>()
                    .commit();
                let sc_view = unsafe {
                    scales_dm.view().reshape::<Chips, m![R % 256 / 128], m![
                        R % 128 / ({ R256<P> }),
                        W / ({ Kc<W, P> })
                    ], m![R % ({ R256<P> })]>()
                };
                let inv_sc_vrf: VrfTensor<
                    f32,
                    Chips,
                    m![R % 256 / 128],
                    m![R % 128 / ({ R256<P> }), W / ({ Kc<W, P> })],
                    m![R % ({ R256<P> })],
                > = device
                    .sub
                    .begin(sc_view)
                    .fetch::<m![R % ({ R256<P> }) / 8], m![R % 8]>()
                    .collect::<m![R % ({ R256<P> }) / 8], m![R % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![R % ({ R256<P> }) / 4], m![R % 4]>()
                    .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
                    .vector_widen_concat::<m![R % ({ R256<P> }) / 8], m![R % 8]>()
                    .vector_final()
                    .to_vrf();
                device
                    .main
                    .begin(src.view())
                    .fetch::<m![R % ({ R256<P> }), W % ({ Kc<W, P> }) / 16], m![W % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![R % ({ R256<P> }), W % ({ Kc<W, P> }) / 8], m![W % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![R % ({ R256<P> }), W % ({ Kc<W, P> }) / 4], m![W % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_sc_vrf)
                    .vector_widen_concat::<m![R % ({ R256<P> }), W % ({ Kc<W, P> }) / 8], m![W % 8]>()
                    .vector_final()
                    .cast::<f8e4m3, m![W % 8 # 32]>()
                    .commit_trim::<m![W % 8]>()
                    .commit_view(out_f8.view_mut());
                let dst_c = unsafe {
                    codes.view_mut().reshape::<Chips, m![
                        R / 256,
                        R % 256 / 128,
                        W / ({ Kc<W, P> }),
                        R % 128,
                        W % ({ Kc<W, P> })
                    ]>()
                };
                out_f8.view().to_hbm_view(
                    &mut device.tdma,
                    dst_c.tile::<m![R / 256], 1, m![
                        R / 256 = 1 #{!} (R / 256),
                        R % 256 / 128,
                        W / ({ Kc<W, P> }),
                        R % 128,
                        W % ({ Kc<W, P> })
                    ]>(at),
                );
                scales_dm
                    .view()
                    .slice_tile::<m![{ Cp256<P> }], 1, m![
                        R % 128 / ({ R256<P> }),
                        { Cp256<P> } = 1 # ({ Cp256<P> })
                    ]>(0)
                    .to_hbm_view(
                        &mut device.tdma,
                        scales
                            .view_mut()
                            .tile::<m![R / 256], 1, m![R / 256 = 1 #{!} (R / 256), R % 256]>(at),
                    );
            };
            if let Some(count128) = live_tiles {
                let (mut a, mut b): (
                    Staged256<bf16, R, W, P, Chips>,
                    Staged256<bf16, R, W, P, Chips>,
                ) = (DmTensor::new(), DmTensor::new());
                let (mut fa, mut fb): (
                    Staged256<f8e4m3, R, W, P, Chips>,
                    Staged256<f8e4m3, R, W, P, Chips>,
                ) = (DmTensor::new(), DmTensor::new());
                load_tile(device, 0, &mut a);
                let count = (count128 + 1) / 2;
                if count <= 1 {
                    quant_and_store(device, &a, &mut fa, 0);
                } else if count == tiles {
                    load_tile(device, 1, &mut b);
                    #[unroll]
                    for pair in 0..tiles / 2 {
                        let at = 2 * pair;
                        quant_and_store(device, &a, &mut fa, at);
                        load_tile(device, (at + 2).min(tiles - 1), &mut a);
                        quant_and_store(device, &b, &mut fb, at + 1);
                        load_tile(device, (at + 3).min(tiles - 1), &mut b);
                    }
                    if const { (R::SIZE / 256) % 2 == 1 } {
                        quant_and_store(device, &a, &mut fa, tiles - 1);
                    }
                } else {
                    quant_and_store(device, &a, &mut fa, 0);
                    for step in 0..count - 1 {
                        load_tile(device, step + 1, &mut a);
                        quant_and_store(device, &a, &mut fa, step + 1);
                    }
                }
            } else if const { R::SIZE / 256 == 1 } {
                let a: Staged256<bf16, R, W, P, Chips> = input
                    .view()
                    .tile::<m![R / 256], 1, m![R / 256 = 1 # (R / 256), R % 256, W]>(0)
                    .to_dm(&mut device.tdma);
                let mut fa: Staged256<f8e4m3, R, W, P, Chips> = DmTensor::new();
                quant_and_store(device, &a, &mut fa, 0);
            } else {
                let (mut a, mut b): (
                    Staged256<bf16, R, W, P, Chips>,
                    Staged256<bf16, R, W, P, Chips>,
                ) = (DmTensor::new(), DmTensor::new());
                let (mut fa, mut fb): (
                    Staged256<f8e4m3, R, W, P, Chips>,
                    Staged256<f8e4m3, R, W, P, Chips>,
                ) = (DmTensor::new(), DmTensor::new());
                load_tile(device, 0, &mut a);
                load_tile(device, 1, &mut b);
                #[unroll]
                for pair in 0..tiles / 2 {
                    let at = 2 * pair;
                    quant_and_store(device, &a, &mut fa, at);
                    load_tile(device, (at + 2).min(tiles - 1), &mut a);
                    quant_and_store(device, &b, &mut fb, at + 1);
                    load_tile(device, (at + 3).min(tiles - 1), &mut b);
                }
                if const { (R::SIZE / 256) % 2 == 1 } {
                    quant_and_store(device, &a, &mut fa, tiles - 1);
                }
            }
            return QuantizedRows { codes, scales };
        }

        let tiles = R::SIZE / 128;
        let mut codes: HbmTensor<
            f8e4m3,
            Chips,
            m![R / 128, W / ({ Kc<W, P> }), R % 128, W % ({ Kc<W, P> })],
        > = HbmTensor::new();
        let mut scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();

        let load_tile =
            |device: &mut Device, at: usize, dst: &mut StagedDm<bf16, R, W, P, Chips>| {
                input
                    .view()
                    .tile::<m![R / 128], 1, m![R / 128 = 1 # (R / 128), R % 128, W]>(at)
                    .to_dm_view(&mut device.tdma, dst.view_mut());
            };
        let mut quant_and_store = |device: &mut Device,
                                   src: &StagedDm<bf16, R, W, P, Chips>,
                                   out_f8: &mut StagedDm<f8e4m3, R, W, P, Chips>,
                                   at: usize| {
            let scales_dm: DmTensor<
                f32,
                Chips,
                m![R % 128 / 64],
                m![R % 64 / 8 # ({ Rs<P> }), { Cp<P> }],
                m![R % 8],
            > = device
                .main
                .begin(src.view())
                .fetch::<m![R % 8, W % ({ Kc<W, P> }) / 16], m![W % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![R % 8, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
                .vector_narrow_split::<m![R % 8, W % ({ Kc<W, P> }) / 4], m![W % 4]>()
                .vector_intra_slice_reduce::<W, m![R % 8], m![1 # 4]>(IntraSliceReduceOpF32::Max)
                .vector_fp_div(448.0_f32)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
                .vector_inter_slice_reduce::<m![R % 64 / 8 # ({ Rs<P> }), { Cp<P> }], m![R % 8]>(
                    InterSliceReduceOpF32::Max,
                )
                .vector_final()
                .transpose::<m![R % 8 / 2], m![R % 2 # 8]>()
                .commit_trim::<m![R % 2]>()
                .commit();
            let sc_view = unsafe {
                scales_dm.view().reshape::<Chips, m![R % 128 / 64], m![
                    R % 64 / 8 # ({ Rs<P> }),
                    W / ({ Kc<W, P> })
                ], m![R % 8]>()
            };
            let inv_sc_vrf: VrfTensor<
                f32,
                Chips,
                m![R % 128 / 64],
                m![R % 64 / 8 # ({ Rs<P> }), W / ({ Kc<W, P> })],
                m![R % 8],
            > = device
                .sub
                .begin(sc_view)
                .fetch::<m![1], m![R % 8]>()
                .collect::<m![1], m![R % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![R % 8 / 4], m![R % 4]>()
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
                .vector_widen_concat::<m![1], m![R % 8]>()
                .vector_final()
                .to_vrf();
            device
                .main
                .begin(src.view())
                .fetch::<m![R % 8, W % ({ Kc<W, P> }) / 16], m![W % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![R % 8, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![R % 8, W % ({ Kc<W, P> }) / 4], m![W % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_sc_vrf)
                .vector_widen_concat::<m![R % 8, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
                .vector_final()
                .cast::<f8e4m3, m![W % 8 # 32]>()
                .commit_trim::<m![W % 8]>()
                .commit_view(out_f8.view_mut());
            out_f8.view().to_hbm_view(
                &mut device.tdma,
                codes.view_mut().tile::<m![R / 128], 1, m![
                    R / 128 = 1 #{!} (R / 128),
                    W / ({ Kc<W, P> }),
                    R % 128,
                    W % ({ Kc<W, P> })
                ]>(at),
            );
            scales_dm
                .view()
                .slice_tile::<m![{ Cp<P> }], 1, m![
                    R % 64 / 8 # ({ Rs<P> }),
                    { Cp<P> } = 1 # ({ Cp<P> })
                ]>(0)
                .to_hbm_view(
                    &mut device.tdma,
                    scales
                        .view_mut()
                        .tile::<m![R / 128], 1, m![R / 128 = 1 #{!} (R / 128), R % 128]>(at),
                );
        };

        let (mut a, mut b): (
            StagedDm<bf16, R, W, P, Chips>,
            StagedDm<bf16, R, W, P, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        let (mut fa, mut fb): (
            StagedDm<f8e4m3, R, W, P, Chips>,
            StagedDm<f8e4m3, R, W, P, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        load_tile(device, 0, &mut a);
        if let Some(count) = live_tiles {
            if count <= 1 {
                quant_and_store(device, &a, &mut fa, 0);
            } else if count == tiles {
                load_tile(device, 1, &mut b);
                #[unroll]
                for pair in 0..tiles / 2 {
                    let at = 2 * pair;
                    quant_and_store(device, &a, &mut fa, at);
                    load_tile(device, (at + 2).min(tiles - 1), &mut a);
                    quant_and_store(device, &b, &mut fb, at + 1);
                    load_tile(device, (at + 3).min(tiles - 1), &mut b);
                }
                if const { (R::SIZE / 128) % 2 == 1 } {
                    quant_and_store(device, &a, &mut fa, tiles - 1);
                }
            } else {
                quant_and_store(device, &a, &mut fa, 0);
                for step in 0..count - 1 {
                    load_tile(device, step + 1, &mut a);
                    quant_and_store(device, &a, &mut fa, step + 1);
                }
            }
        } else if const { R::SIZE / 128 == 1 } {
            quant_and_store(device, &a, &mut fa, 0);
        } else {
            load_tile(device, 1, &mut b);
            #[unroll]
            for pair in 0..tiles / 2 {
                let at = 2 * pair;
                quant_and_store(device, &a, &mut fa, at);
                load_tile(device, (at + 2).min(tiles - 1), &mut a);
                quant_and_store(device, &b, &mut fb, at + 1);
                load_tile(device, (at + 3).min(tiles - 1), &mut b);
            }
            if const { (R::SIZE / 128) % 2 == 1 } {
                quant_and_store(device, &a, &mut fa, tiles - 1);
            }
        }
        QuantizedRows { codes, scales }
    }
}

#[derive(Clone, Debug)]
struct QuantCopyParts<const P: usize>;

#[derive(Clone, Debug)]
struct QuantStageRows<const P: usize>;

impl<const P: usize> AxisName for QuantStageRows<P> {
    const NAME: Ident = Ident::new("QuantStageRows");
    const SIZE: usize = 64 / (256 / P);
}

impl<R: AxisName, W: AxisName, const P: usize, Chips: M> Op<&HbmTensor<bf16, Chips, m![R, W]>>
    for QuantizeRows<P>
{
    type Output = QuantizedRows<R, W, P, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![R, W]>,
    ) -> Self::Output {
        Self::run_tiles(device, input, None)
    }
}

#[derive(Clone, Debug)]
struct QuantTinyRows;

impl AxisName for QuantTinyRows {
    const NAME: Ident = Ident::new("QuantTinyRows");
    const SIZE: usize = 8;
}

impl<R: AxisName, W: AxisName, const P: usize, Chips: M>
    Op<(
        &HbmTensor<bf16, Chips, m![R, W]>,
        &crate::tensor::scalar::Value<Chips>,
    )> for QuantizeRows<P>
{
    type Output = QuantizedRows<R, W, P, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (input, count): (
            &HbmTensor<bf16, Chips, m![R, W]>,
            &crate::tensor::scalar::Value<Chips>,
        ),
    ) -> Self::Output {
        let live = count.extent::<m![R]>();
        if const { R::SIZE >= 128 && P == 32 } && live <= 8 {
            type Kc<W, const P: usize> = Symbol<KChunk<W, P>>;
            type Cp<const P: usize> = Symbol<QuantCopyParts<P>>;
            type Qr = Symbol<QuantTinyRows>;
            let mut codes: HbmTensor<
                f8e4m3,
                Chips,
                m![R / 128, W / ({ Kc<W, P> }), R % 128, W % ({ Kc<W, P> })],
            > = HbmTensor::new();
            let mut scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();
            let mut src: DmTensor<
                bf16,
                Chips,
                m![1 # 2],
                m![{ Qr }, W / ({ Kc<W, P> })],
                m![1, W % ({ Kc<W, P> })],
            > = DmTensor::new();
            // SAFETY: `Qr # R` selects rows `0..8` across all 256 slices of Cluster 0 (`1` row/slice).
            unsafe { input.view().reshape::<Chips, m![{ Qr } # R, W]>() }
                .to_dm_view(&mut device.tdma, src.view_mut());
            let scales_dm: DmTensor<f32, Chips, m![1 # 2], m![{ Qr }, { Cp<P> }], m![1 # 8]> =
                device
                    .main
                    .begin(src.view())
                    .fetch::<m![1, W % ({ Kc<W, P> }) / 16], m![W % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![1, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
                    .vector_narrow_split::<m![1, W % ({ Kc<W, P> }) / 4], m![W % 4]>()
                    .vector_intra_slice_reduce::<W, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
                    .vector_fp_div(448.0_f32)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
                    .vector_inter_slice_reduce::<m![{ Qr }, { Cp<P> }], m![1]>(
                        InterSliceReduceOpF32::Max,
                    )
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            // SAFETY: every K-part slice holds the same reduced FP8 row scale.
            let sc_view = unsafe {
                scales_dm
                    .view()
                    .reshape::<Chips, m![1 # 2], m![{ Qr }, W / ({ Kc<W, P> })], m![1 # 8]>()
            };
            let inv_sc_vrf: VrfTensor<
                f32,
                Chips,
                m![1 # 2],
                m![{ Qr }, W / ({ Kc<W, P> })],
                m![1 # 8],
            > = device
                .sub
                .begin(sc_view)
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .to_vrf();
            let mut out_f8: DmTensor<
                f8e4m3,
                Chips,
                m![1 # 2],
                m![{ Qr }, W / ({ Kc<W, P> })],
                m![1, W % ({ Kc<W, P> })],
            > = DmTensor::new();
            device
                .main
                .begin(src.view())
                .fetch::<m![1, W % ({ Kc<W, P> }) / 16], m![W % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![1, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![1, W % ({ Kc<W, P> }) / 4], m![W % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_sc_vrf)
                .vector_widen_concat::<m![1, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
                .vector_final()
                .cast::<f8e4m3, m![W % 8 # 32]>()
                .commit_trim::<m![W % 8]>()
                .commit_view(out_f8.view_mut());
            // SAFETY: tile 0 holds rows `0..128` per K chunk; `Qr # 128` writes rows `0..8`.
            let dst_codes = unsafe {
                codes
                    .view_mut()
                    .tile::<m![R / 128], 1, m![
                        R / 128 = 1 #{!} (R / 128),
                        W / ({ Kc<W, P> }),
                        R % 128,
                        W % ({ Kc<W, P> })
                    ]>(0)
                    .reshape::<Chips, m![
                        R / 128 = 1 #{!} (R / 128),
                        W / ({ Kc<W, P> }),
                        { Qr } # 128,
                        W % ({ Kc<W, P> })
                    ]>()
            };
            out_f8.view().to_hbm_view(&mut device.tdma, dst_codes);
            let mut gathered: DmTensor<f32, Chips, m![1 # 2], m![1 # 256], m![{ Qr }, 1 # 8]> =
                DmTensor::new();
            scales_dm
                .view()
                .slice_tile::<m![{ Cp<P> }], 1, m![{ Qr }, { Cp<P> } = 1 # ({ Cp<P> })]>(0)
                .to_dm_view(&mut device.tdma, gathered.view_mut());
            let packed: DmTensor<f32, Chips, m![1 # 2], m![1 # 256], m![{ Qr }]> = device
                .main
                .begin(gathered.view())
                .fetch::<m![{ Qr }], m![1 # 8]>()
                .collect::<m![{ Qr }], m![1 # 8]>()
                .transpose::<m![{ Qr } / 2], m![{ Qr } % 2 # 8]>()
                .commit_trim::<m![{ Qr } % 2]>()
                .commit();
            // SAFETY: `Qr # R` writes scales for rows `0..8`.
            let dst_sc = unsafe { scales.view_mut().reshape::<Chips, m![{ Qr } # R]>() };
            packed.view().to_hbm_view(&mut device.tdma, dst_sc);
            QuantizedRows { codes, scales }
        } else if const { R::SIZE >= 128 && P == 32 } && live <= 32 {
            type Kc<W, const P: usize> = Symbol<KChunk<W, P>>;
            type Cp<const P: usize> = Symbol<QuantCopyParts<P>>;
            #[derive(Clone, Debug)]
            struct SmallRows;
            impl AxisName for SmallRows {
                const NAME: Ident = Ident::new("QuantSmallRows");
                const SIZE: usize = 32;
            }
            type Qr = Symbol<SmallRows>;
            let mut codes: HbmTensor<
                f8e4m3,
                Chips,
                m![R / 128, W / ({ Kc<W, P> }), R % 128, W % ({ Kc<W, P> })],
            > = HbmTensor::new();
            let mut scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();
            let mut src: DmTensor<
                bf16,
                Chips,
                m![1 # 2],
                m![{ Qr } / 8 # 8, W / ({ Kc<W, P> })],
                m![{ Qr } % 8, W % ({ Kc<W, P> })],
            > = DmTensor::new();
            // SAFETY: `Qr # R` selects rows `0..32` into Cluster 0.
            unsafe { input.view().reshape::<Chips, m![{ Qr } # R, W]>() }
                .to_dm_view(&mut device.tdma, src.view_mut());
            let scales_dm: DmTensor<
                f32,
                Chips,
                m![1 # 2],
                m![{ Qr } / 8 # 8, { Cp<P> }],
                m![{ Qr } % 8],
            > = device
                .main
                .begin(src.view())
                .fetch::<m![{ Qr } % 8, W % ({ Kc<W, P> }) / 16], m![W % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Qr } % 8, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
                .vector_narrow_split::<m![{ Qr } % 8, W % ({ Kc<W, P> }) / 4], m![W % 4]>()
                .vector_intra_slice_reduce::<W, m![{ Qr } % 8], m![1 # 4]>(
                    IntraSliceReduceOpF32::Max,
                )
                .vector_fp_div(448.0_f32)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
                .vector_inter_slice_reduce::<m![{ Qr } / 8 # 8, { Cp<P> }], m![{ Qr } % 8]>(
                    InterSliceReduceOpF32::Max,
                )
                .vector_final()
                .transpose::<m![{ Qr } % 8 / 2], m![{ Qr } % 2 # 8]>()
                .commit_trim::<m![{ Qr } % 2]>()
                .commit();
            // SAFETY: every K-part slice holds the same reduced FP8 row scales.
            let sc_view = unsafe {
                scales_dm.view().reshape::<Chips, m![1 # 2], m![
                    { Qr } / 8 # 8,
                    W / ({ Kc<W, P> })
                ], m![{ Qr } % 8]>()
            };
            let inv_sc_vrf: VrfTensor<
                f32,
                Chips,
                m![1 # 2],
                m![{ Qr } / 8 # 8, W / ({ Kc<W, P> })],
                m![{ Qr } % 8],
            > = device
                .sub
                .begin(sc_view)
                .fetch::<m![1], m![{ Qr } % 8]>()
                .collect::<m![1], m![{ Qr } % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ Qr } % 8 / 4], m![{ Qr } % 4]>()
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
                .vector_widen_concat::<m![1], m![{ Qr } % 8]>()
                .vector_final()
                .to_vrf();
            let mut out_f8: DmTensor<
                f8e4m3,
                Chips,
                m![1 # 2],
                m![{ Qr } / 8 # 8, W / ({ Kc<W, P> })],
                m![{ Qr } % 8, W % ({ Kc<W, P> })],
            > = DmTensor::new();
            device
                .main
                .begin(src.view())
                .fetch::<m![{ Qr } % 8, W % ({ Kc<W, P> }) / 16], m![W % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Qr } % 8, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ Qr } % 8, W % ({ Kc<W, P> }) / 4], m![W % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_sc_vrf)
                .vector_widen_concat::<m![{ Qr } % 8, W % ({ Kc<W, P> }) / 8], m![W % 8]>()
                .vector_final()
                .cast::<f8e4m3, m![W % 8 # 32]>()
                .commit_trim::<m![W % 8]>()
                .commit_view(out_f8.view_mut());
            // SAFETY: tile 0 holds rows `0..128` per K chunk; `Qr # 128` writes rows `0..32`.
            let dst_codes = unsafe {
                codes
                    .view_mut()
                    .tile::<m![R / 128], 1, m![
                        R / 128 = 1 #{!} (R / 128),
                        W / ({ Kc<W, P> }),
                        R % 128,
                        W % ({ Kc<W, P> })
                    ]>(0)
                    .reshape::<Chips, m![
                        R / 128 = 1 #{!} (R / 128),
                        W / ({ Kc<W, P> }),
                        { Qr } # 128,
                        W % ({ Kc<W, P> })
                    ]>()
            };
            out_f8.view().to_hbm_view(&mut device.tdma, dst_codes);
            // SAFETY: `Qr # R` writes scales for rows `0..32`.
            let dst_sc = unsafe { scales.view_mut().reshape::<Chips, m![{ Qr } # R]>() };
            scales_dm
                .view()
                .slice_tile::<m![{ Cp<P> }], 1, m![
                    { Qr } / 8 # 8,
                    { Cp<P> } = 1 # ({ Cp<P> })
                ]>(0)
                .to_hbm_view(&mut device.tdma, dst_sc);
            QuantizedRows { codes, scales }
        } else {
            let live_tiles = if live == 0 { 1 } else { (live + 127) / 128 };
            Self::run_tiles(device, input, Some(live_tiles))
        }
    }
}

#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Quantized<T, const P: usize>(pub T);

#[derive(Clone, Copy, Default, DeviceSend)]
pub struct ColumnSlice<T, Width, const OFFSET: usize, const COUNT: usize>(
    pub T,
    PhantomData<Width>,
);

impl<T, Width, const OFFSET: usize, const COUNT: usize> ColumnSlice<T, Width, OFFSET, COUNT> {
    pub const fn new(inner: T) -> Self {
        Self(inner, PhantomData)
    }
}

#[derive(Clone, Copy, Default, DeviceSend)]
pub struct ExtractUnits<Out, Unit, const OFFSET: usize, const COUNT: usize>(
    PhantomData<(Out, Unit)>,
);

impl<Out, Unit, const OFFSET: usize, const COUNT: usize> ExtractUnits<Out, Unit, OFFSET, COUNT> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    pub(crate) fn write_into<R: AxisName, Total: AxisName, Chips: M>(
        &self,
        device: &mut Device,
        joint: &HbmTensor<bf16, Chips, m![R, Total]>,
        out: &mut HbmTensor<bf16, Chips, m![R, Out]>,
    ) where
        Out: AxisName,
        Unit: AxisName,
    {
        type U<Total, Unit> = Symbol<SplitUnits<Total, Unit>>;
        type C<const N: usize> = Symbol<SplitCount<N>>;
        const {
            assert!(Total::SIZE.is_multiple_of(Unit::SIZE));
            assert!(Out::SIZE == COUNT * Unit::SIZE);
            assert!(OFFSET + COUNT <= Total::SIZE / Unit::SIZE);
        }
        // SAFETY: `Total == SplitUnits * Unit`, preserving row-major cell order.
        let units = unsafe {
            joint
                .view()
                .reshape::<Chips, m![R, { U<Total, Unit> }, Unit]>()
        };
        // SAFETY: `Out == COUNT * Unit`, preserving row-major cell order.
        let dst = unsafe { out.view_mut().reshape::<Chips, m![R, { C<COUNT> }, Unit]>() };
        // SAFETY: `COUNT` contiguous units inside `SplitUnits` match `SplitCount<COUNT> # SplitUnits`.
        unsafe {
            units
                .tile::<m![{ U<Total, Unit> }], COUNT, m![
                    R,
                    { U<Total, Unit> } = { COUNT } # ({ U<Total, Unit> }),
                    Unit
                ]>(OFFSET)
                .reshape::<Chips, m![R, { C<COUNT> } # ({ U<Total, Unit> }), Unit]>()
        }
        .to_hbm_view(&mut device.tdma, dst);
    }
}

#[derive(Clone, Copy, Default, DeviceSend)]
pub struct ReadLive<R>(PhantomData<R>);

impl<R> ReadLive<R> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<R: AxisName, Chips: M> Op<&crate::tensor::scalar::Value<Chips>> for ReadLive<R> {
    type Output = usize;

    fn forward(&self, _device: &mut Device, count: &crate::tensor::scalar::Value<Chips>) -> usize {
        count.extent::<m![R]>()
    }
}

impl<
    R: AxisName,
    Total: AxisName,
    Out: AxisName,
    Unit: AxisName,
    Chips: M,
    const OFFSET: usize,
    const COUNT: usize,
> Op<&HbmTensor<bf16, Chips, m![R, Total]>> for ExtractUnits<Out, Unit, OFFSET, COUNT>
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        joint: &HbmTensor<bf16, Chips, m![R, Total]>,
    ) -> Self::Output {
        let mut out: HbmTensor<bf16, Chips, m![R, Out]> = HbmTensor::new();
        self.write_into(device, joint, &mut out);
        out
    }
}

impl<
    R: AxisName,
    Total: AxisName,
    Out: AxisName,
    Unit: AxisName,
    Chips: M,
    const OFFSET: usize,
    const COUNT: usize,
> Op<(&HbmTensor<bf16, Chips, m![R, Total]>, usize)> for ExtractUnits<Out, Unit, OFFSET, COUNT>
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        (joint, live): (&HbmTensor<bf16, Chips, m![R, Total]>, usize),
    ) -> Self::Output {
        type U<Total, Unit> = Symbol<SplitUnits<Total, Unit>>;
        type C<const N: usize> = Symbol<SplitCount<N>>;
        const {
            assert!(R::SIZE.is_multiple_of(256));
            assert!(Total::SIZE.is_multiple_of(Unit::SIZE));
            assert!(Out::SIZE == COUNT * Unit::SIZE);
            assert!(OFFSET + COUNT <= Total::SIZE / Unit::SIZE);
        }
        let mut out: HbmTensor<bf16, Chips, m![R, Out]> = HbmTensor::new();
        if live <= 8 {
            // SAFETY: `R == (R / 8) * 8` and `Total == SplitUnits * Unit`.
            let src = unsafe {
                joint
                    .view()
                    .reshape::<Chips, m![R / 8, R % 8, { U<Total, Unit> }, Unit]>()
                    .tile::<m![R / 8], 1, m![R / 8 = 1 # (R / 8), R % 8, { U<Total, Unit> }, Unit]>(
                        0,
                    )
                    .tile::<m![{ U<Total, Unit> }], COUNT, m![
                        R / 8 = 1 # (R / 8),
                        R % 8,
                        { U<Total, Unit> } = { COUNT } # ({ U<Total, Unit> }),
                        Unit
                    ]>(OFFSET)
                    .reshape::<Chips, m![
                        R / 8 = 1 # (R / 8),
                        R % 8,
                        { C<COUNT> } # ({ U<Total, Unit> }),
                        Unit
                    ]>()
            };
            // SAFETY: `Out == COUNT * Unit`, preserving row-major order.
            let dst = unsafe {
                out.view_mut()
                    .reshape::<Chips, m![R / 8, R % 8, { C<COUNT> }, Unit]>()
            }
            .tile::<m![R / 8], 1, m![R / 8 = 1 #{!} (R / 8), R % 8, { C<COUNT> }, Unit]>(0);
            src.to_hbm_view(&mut device.tdma, dst);
        } else if live <= 16 {
            // SAFETY: `R == (R / 16) * 16` and `Total == SplitUnits * Unit`.
            let src = unsafe {
                joint
                    .view()
                    .reshape::<Chips, m![R / 16, R % 16, { U<Total, Unit> }, Unit]>()
                    .tile::<m![R / 16], 1, m![R / 16 = 1 # (R / 16), R % 16, { U<Total, Unit> }, Unit]>(0)
                    .tile::<m![{ U<Total, Unit> }], COUNT, m![
                        R / 16 = 1 # (R / 16),
                        R % 16,
                        { U<Total, Unit> } = { COUNT } # ({ U<Total, Unit> }),
                        Unit
                    ]>(OFFSET)
                    .reshape::<Chips, m![
                        R / 16 = 1 # (R / 16),
                        R % 16,
                        { C<COUNT> } # ({ U<Total, Unit> }),
                        Unit
                    ]>()
            };
            // SAFETY: `Out == COUNT * Unit`, preserving row-major order.
            let dst = unsafe {
                out.view_mut()
                    .reshape::<Chips, m![R / 16, R % 16, { C<COUNT> }, Unit]>()
            }
            .tile::<m![R / 16], 1, m![R / 16 = 1 #{!} (R / 16), R % 16, { C<COUNT> }, Unit]>(0);
            src.to_hbm_view(&mut device.tdma, dst);
        } else if live <= 32 {
            // SAFETY: `R == (R / 32) * 32` and `Total == SplitUnits * Unit`.
            let src = unsafe {
                joint
                    .view()
                    .reshape::<Chips, m![R / 32, R % 32, { U<Total, Unit> }, Unit]>()
                    .tile::<m![R / 32], 1, m![R / 32 = 1 # (R / 32), R % 32, { U<Total, Unit> }, Unit]>(0)
                    .tile::<m![{ U<Total, Unit> }], COUNT, m![
                        R / 32 = 1 # (R / 32),
                        R % 32,
                        { U<Total, Unit> } = { COUNT } # ({ U<Total, Unit> }),
                        Unit
                    ]>(OFFSET)
                    .reshape::<Chips, m![
                        R / 32 = 1 # (R / 32),
                        R % 32,
                        { C<COUNT> } # ({ U<Total, Unit> }),
                        Unit
                    ]>()
            };
            // SAFETY: `Out == COUNT * Unit`, preserving row-major order.
            let dst = unsafe {
                out.view_mut()
                    .reshape::<Chips, m![R / 32, R % 32, { C<COUNT> }, Unit]>()
            }
            .tile::<m![R / 32], 1, m![R / 32 = 1 #{!} (R / 32), R % 32, { C<COUNT> }, Unit]>(0);
            src.to_hbm_view(&mut device.tdma, dst);
        } else if live <= 64 {
            // SAFETY: `R == (R / 64) * 64` and `Total == SplitUnits * Unit`.
            let src = unsafe {
                joint
                    .view()
                    .reshape::<Chips, m![R / 64, R % 64, { U<Total, Unit> }, Unit]>()
                    .tile::<m![R / 64], 1, m![R / 64 = 1 # (R / 64), R % 64, { U<Total, Unit> }, Unit]>(0)
                    .tile::<m![{ U<Total, Unit> }], COUNT, m![
                        R / 64 = 1 # (R / 64),
                        R % 64,
                        { U<Total, Unit> } = { COUNT } # ({ U<Total, Unit> }),
                        Unit
                    ]>(OFFSET)
                    .reshape::<Chips, m![
                        R / 64 = 1 # (R / 64),
                        R % 64,
                        { C<COUNT> } # ({ U<Total, Unit> }),
                        Unit
                    ]>()
            };
            // SAFETY: `Out == COUNT * Unit`, preserving row-major order.
            let dst = unsafe {
                out.view_mut()
                    .reshape::<Chips, m![R / 64, R % 64, { C<COUNT> }, Unit]>()
            }
            .tile::<m![R / 64], 1, m![R / 64 = 1 #{!} (R / 64), R % 64, { C<COUNT> }, Unit]>(0);
            if const {
                COUNT == 1
                    && Unit::SIZE.is_multiple_of(32)
                    && (Unit::SIZE / 32) * 8 == crate::specialize::SLICES
            } {
                let stage: DmTensor<
                    bf16,
                    Chips,
                    m![R % 64 / 32],
                    m![R % 32 / 4, Unit / 32],
                    m![R % 4, Unit % 32],
                > = src.to_dm(&mut device.tdma);
                stage.view().to_hbm_view(&mut device.tdma, dst);
            } else {
                src.to_hbm_view(&mut device.tdma, dst);
            }
        } else {
            let fills = live.div_ceil(256).min(R::SIZE / 256);
            // SAFETY: `R == (R / 256) * 256` and `Total == SplitUnits * Unit`.
            let src_all = unsafe {
                joint
                    .view()
                    .reshape::<Chips, m![R / 256, R % 256, { U<Total, Unit> }, Unit]>()
            };
            for f in 0..fills {
                // SAFETY: `COUNT` contiguous units inside `SplitUnits` match `C<COUNT> # U`.
                let src = unsafe {
                    src_all
                        .tile::<m![R / 256], 1, m![
                            R / 256 = 1 # (R / 256),
                            R % 256,
                            { U<Total, Unit> },
                            Unit
                        ]>(f)
                        .tile::<m![{ U<Total, Unit> }], COUNT, m![
                            R / 256 = 1 # (R / 256),
                            R % 256,
                            { U<Total, Unit> } = { COUNT } # ({ U<Total, Unit> }),
                            Unit
                        ]>(OFFSET)
                        .reshape::<Chips, m![
                            R / 256 = 1 # (R / 256),
                            R % 256,
                            { C<COUNT> } # ({ U<Total, Unit> }),
                            Unit
                        ]>()
                };
                // SAFETY: `Out == COUNT * Unit`, preserving row-major order.
                let dst = unsafe {
                    out.view_mut()
                        .reshape::<Chips, m![R / 256, R % 256, { C<COUNT> }, Unit]>()
                }
                .tile::<m![R / 256], 1, m![
                    R / 256 = 1 #{!} (R / 256),
                    R % 256,
                    { C<COUNT> },
                    Unit
                ]>(f);
                src.to_hbm_view(&mut device.tdma, dst);
            }
        }
        out
    }
}

/// Row-wise dynamic-FP8 activations laid out in K-chunk-contiguous 128-row blocks for burst-aligned
/// HBM loads and half-byte cross-chip `AllGather`.
pub struct QuantizedRows<R: AxisName, W: AxisName, const P: usize, Chips: M = m![1]> {
    pub codes: HbmTensor<
        f8e4m3,
        Chips,
        m![
            R / 128,
            W / ({ Symbol<KChunk<W, P>> }),
            R % 128,
            W % ({ Symbol<KChunk<W, P>> })
        ],
    >,
    pub scales: HbmTensor<f32, Chips, m![R]>,
}

pub type RowDm<D, R, W, Chips = m![1]> =
    DmTensor<D, Chips, m![R / ({ Hr<R> })], m![R % ({ Hr<R> }), W / (W / 2)], m![W % (W / 2)]>;

pub type KeptDm<D, I, O, R, Chips = m![1]> = DmTensor<
    D,
    Chips,
    Cluster<R>,
    Kept<I, O, R>,
    m![{ Bs<R> }, O / ({ Np<I, O, R> }), { B<R> } % 8, O % ({ Nr<I, O, R> })],
>;

/// The rows as blocks.
type Blocked<R, W> = m![{ Bs<R> }, { B<R> }, W];

pub(crate) type Cluster<R> = m![{ B<R> } / ({ Hr<R> })];
/// Output groups by K groups.
pub(crate) type Slices<I, O, R> =
    m![O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }), I / ({ Ks<I, O, R> })];
/// After the reduction: output groups, the outputs the K groups spread over, row groups.
pub(crate) type Kept<I, O, R> = m![
    O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }),
    O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }),
    { B<R> } % ({ Hr<R> }) / 8
];

pub(crate) type Weight<I, O, R, Chips> = DmTensor<
    bf16,
    Chips,
    Cluster<R>,
    Slices<I, O, R>,
    m![O % ({ Ns<I, O, R> }), I % ({ Ks<I, O, R> })],
>;
pub(super) type Fp8Weight<I, O, R, Chips, Tile = crate::tensor::form::grouped::DefaultTile> =
    DmTensor<
        f8e4m3,
        Chips,
        Cluster<R>,
        Slices<I, O, R>,
        m![
            O % ({ Ns<I, O, R> }) / ({ Symbol<crate::tensor::form::grouped::PacketOut<I, O, Tile>> }),
            I % ({ Ks<I, O, R> }) / ({ Symbol<crate::tensor::form::grouped::PacketK<I, O, Tile>> }),
            O % ({ Symbol<crate::tensor::form::grouped::PacketOut<I, O, Tile>> }),
            I % ({ Symbol<crate::tensor::form::grouped::PacketK<I, O, Tile>> })
        ],
    >;
/// A block's rows, a copy in every output group, in the order `E` the rows arrive in.
type InDm<I, O, R, Chips, E> = DmTensor<bf16, Chips, Cluster<R>, Slices<I, O, R>, E>;
/// A cluster's rows of a block, row-major.
type Lines<I, O, R> = m![{ B<R> } % ({ Hr<R> }), I % ({ Ks<I, O, R> })];
/// A cluster's rows of a block, head-major as heads of `H` features.
type Columns<I, O, R, H> = m![
    I % ({ Ks<I, O, R> }) / ({ Symbol<H> }),
    { B<R> } % ({ Hr<R> }),
    I % ({ Symbol<H> })
];
/// A cluster's rows of a block, eight a lane: K quads outermost, then row groups.
pub(crate) type Register<I, O, R, Chips> = TrfTensor<
    bf16,
    Chips,
    Cluster<R>,
    Slices<I, O, R>,
    m![{ B<R> } % 8],
    m![I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32, { B<R> } % 32 / 8, I % 4],
>;
#[derive(Clone, Debug)]
pub(crate) struct Fp8WeightFetchOut<I, O, Tile = crate::tensor::form::grouped::DefaultTile>(
    PhantomData<(I, O, Tile)>,
);

impl<I: AxisName, O: AxisName, Tile: AxisName> AxisName for Fp8WeightFetchOut<I, O, Tile> {
    const NAME: Ident = Ident::new("Fp8WeightFetchOut");
    const SIZE: usize = if crate::tensor::form::grouped::PacketK::<I, O, Tile>::SIZE == 32 {
        2
    } else {
        32 / crate::tensor::form::grouped::PacketK::<I, O, Tile>::SIZE
    };
}

#[derive(Clone, Debug)]
pub(crate) struct Fp8CollectOut<I, O, Tile = crate::tensor::form::grouped::DefaultTile>(
    PhantomData<(I, O, Tile)>,
);

impl<I: AxisName, O: AxisName, Tile: AxisName> AxisName for Fp8CollectOut<I, O, Tile> {
    const NAME: Ident = Ident::new("Fp8CollectOut");
    const SIZE: usize = if crate::tensor::form::grouped::PacketK::<I, O, Tile>::SIZE == 32 {
        1
    } else {
        32 / crate::tensor::form::grouped::PacketK::<I, O, Tile>::SIZE
    };
}

pub(super) type FoldedFp8<I, O, R, Tile = crate::tensor::form::grouped::DefaultTile> = m![
    O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }),
    O % ({ Nr<I, O, R> }) / ({ Symbol<crate::tensor::form::grouped::PacketOut<I, O, Tile>> }),
    { B<R> } % ({ Hr<R> }) / 8,
    O % ({ Symbol<crate::tensor::form::grouped::PacketOut<I, O, Tile>> })
];

#[derive(Clone, Debug)]
pub(super) struct Fp8FetchRows<I, O, Tile = crate::tensor::form::grouped::DefaultTile>(
    PhantomData<(I, O, Tile)>,
);

impl<I: AxisName, O: AxisName, Tile: AxisName> AxisName for Fp8FetchRows<I, O, Tile> {
    const NAME: Ident = Ident::new("Fp8FetchRows");
    const SIZE: usize = 32 / crate::tensor::form::grouped::PacketK::<I, O, Tile>::SIZE;
}

#[derive(Clone, Debug)]
pub(crate) struct Fp8FillBlock<I, O, Tile = crate::tensor::form::grouped::DefaultTile>(
    PhantomData<(I, O, Tile)>,
);

impl<I: AxisName, O: AxisName, Tile: AxisName> AxisName for Fp8FillBlock<I, O, Tile> {
    const NAME: Ident = Ident::new("Fp8FillBlock");
    const SIZE: usize = 8 * Fp8FetchRows::<I, O, Tile>::SIZE;
}

pub(crate) type Fp8Register<I, O, R, Chips, Tile = crate::tensor::form::grouped::DefaultTile> =
    TrfTensor<
        f8e4m3,
        Chips,
        Cluster<R>,
        Slices<I, O, R>,
        m![{ B<R> } % 8],
        m![
            I % ({ Ks<I, O, R> }) / ({ Symbol<crate::tensor::form::grouped::PacketK<I, O, Tile>> }),
            { B<R> } % ({ Hr<R> }) / ({ Symbol<Fp8FillBlock<I, O, Tile>> }),
            { B<R> } % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8,
            I % ({ Symbol<crate::tensor::form::grouped::PacketK<I, O, Tile>> })
        ],
    >;
/// Eight rows of a slice and their kept outputs, in the order `E` the rows leave in.
type Result<D, I, O, R, Chips, E> = DmTensor<D, Chips, Cluster<R>, Kept<I, O, R>, E>;
/// Eight rows of a slice, each with its kept outputs in order.
type Rows<I, O, R> = m![{ B<R> } % 8, O % ({ Nr<I, O, R> })];
/// The kept outputs of eight rows head by head, each head's rows in order.
type Heads<I, O, R, H> = m![
    O % ({ Nr<I, O, R> }) / ({ Symbol<H> }),
    { B<R> } % 8,
    O % ({ Symbol<H> })
];

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Slab<I, O, R, Chips>
    for HbmTensor<bf16, Chips, m![O, I]>
{
    type Loaded = Weight<I, O, R, Chips>;
    const SLAB_BYTES: usize =
        <SliceOutputs<I, O, R> as AxisName>::SIZE * <Chunked<I, O, R> as AxisName>::SIZE * 2;

    fn slab(&self, device: &mut Device, pass: usize) -> Weight<I, O, R, Chips> {
        self.tile::<Chunked<I, O, R>>(device, pass)
    }

    fn contract<Bias, D, E>(
        device: &mut Device,
        slab: &Weight<I, O, R, Chips>,
        offsets: &Bias::Pass,
        register: &Register<I, O, R, Chips>,
        kept: &mut Result<D, I, O, R, Chips, E>,
    ) where
        Bias: Offset<I, O, R, Chips>,
        D: Rounding,
        E: M,
    {
        Bias::contract::<D, E>(device, (slab, offsets), register, kept);
    }

    fn pass<Bias, D, SourceOrder, SinkOrder, S, Store>(
        &self,
        device: &mut Device,
        bias: &Bias,
        pass: usize,
        rows: &S,
        mut store: Store,
    ) where
        Bias: Offset<I, O, R, Chips>,
        D: Rounding,
        SourceOrder: M,
        SinkOrder: M,
        S: Source<I, O, R, Chips, Order = SourceOrder>,
        Store: FnMut(&mut Device, &Result<D, I, O, R, Chips, SinkOrder>, usize),
    {
        let blocks = <Bs<R> as M>::SIZE;
        let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        let mut second: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        // Two results, so that a block contracts while the block before it is stored.
        let mut kept: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
        let mut held: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
        // The first rows are written ahead of the weight, which the first contraction waits for
        // anyway.
        rows.to_dm(device, 0, &mut first);
        let slab = self.slab(device, pass);
        let offsets = bias.pass(device, pass);
        if const { <Bs<R> as M>::SIZE == 2 } {
            let register = fill(device, &first);
            rows.to_dm(device, 1, &mut second);
            Bias::contract::<D, SinkOrder>(device, (&slab, &offsets), &register, &mut kept);
            let next = fill(device, &second);
            store(device, &kept, 0);
            Bias::contract::<D, SinkOrder>(device, (&slab, &offsets), &next, &mut held);
            store(device, &held, 1);
            return;
        }
        if const { <Bs<R> as M>::SIZE > 1 } {
            rows.to_dm(device, 1, &mut second);
        }
        // Block b contracts while block b + 1 fills and block b + 2 arrives.
        for pair in 0..blocks / 2 {
            let block = 2 * pair;
            let register = fill(device, &first);
            Bias::contract::<D, SinkOrder>(device, (&slab, &offsets), &register, &mut kept);
            let next = fill(device, &second);
            rows.to_dm(device, (block + 2).min(blocks - 1), &mut first);
            store(device, &kept, block);
            Bias::contract::<D, SinkOrder>(device, (&slab, &offsets), &next, &mut held);
            rows.to_dm(device, (block + 3).min(blocks - 1), &mut second);
            store(device, &held, block + 1);
        }
        if const { <Bs<R> as M>::SIZE % 2 == 1 } {
            let register = fill(device, &first);
            Bias::contract::<D, SinkOrder>(device, (&slab, &offsets), &register, &mut kept);
            store(device, &kept, blocks - 1);
        }
    }
}

impl<'s, 't, I, O, R, Chips, Bias, Out, W, SourceOrder, SinkOrder, S, T> Op<(&'s S, &'t mut T)>
    for Projection<'_, I, O, R, Chips, Bias, Out, W>
where
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Bias: Offset<I, O, R, Chips>,
    Out: Rounding,
    W: Slab<I, O, R, Chips>,
    SourceOrder: M,
    SinkOrder: M,
    S: Source<I, O, R, Chips, Order = SourceOrder>,
    T: Sink<Out, I, O, R, Chips, Order = SinkOrder>,
{
    type Output = ();

    fn forward(&self, device: &mut Device, (rows, output): (&'s S, &'t mut T)) {
        if const { <Bs<R> as M>::SIZE == 1 && <Passes<I, O, R> as AxisName>::SIZE > 1 } {
            self.weight
                .single_block::<Bias, Out, SourceOrder, SinkOrder, S, _>(
                    device,
                    self.bias,
                    rows,
                    |device, kept, pass| output.store(device, kept, (0, pass)),
                );
        } else if const { <Passes<I, O, R> as AxisName>::SIZE == 1 } {
            self.weight.pass::<Bias, Out, SourceOrder, SinkOrder, S, _>(
                device,
                self.bias,
                0,
                rows,
                |device, kept, block| output.store(device, kept, (block, 0)),
            );
        } else {
            for pass in 0..<Passes<I, O, R> as AxisName>::SIZE {
                self.weight.pass::<Bias, Out, SourceOrder, SinkOrder, S, _>(
                    device,
                    self.bias,
                    pass,
                    rows,
                    |device, kept, block| output.store(device, kept, (block, pass)),
                );
            }
        }
    }
}

axes![Parts = 3];

impl<'i, 'o, I, O, R, Chips, Width, W>
    Op<(
        &'i HbmTensor<bf16, Chips, m![R, I]>,
        (
            &'o mut HbmTensor<bf16, Chips, m![R, Width]>,
            &'o mut HbmTensor<bf16, Chips, m![R, Width]>,
            &'o mut HbmTensor<bf16, Chips, m![R, Width]>,
        ),
    )> for Projection<'_, I, O, R, Chips, (), bf16, W>
where
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Width: AxisName,
    W: Slab<I, O, R, Chips>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, (first, second, third)): (
            &'i HbmTensor<bf16, Chips, m![R, I]>,
            (
                &'o mut HbmTensor<bf16, Chips, m![R, Width]>,
                &'o mut HbmTensor<bf16, Chips, m![R, Width]>,
                &'o mut HbmTensor<bf16, Chips, m![R, Width]>,
            ),
        ),
    ) {
        const { assert!(O::SIZE == 3 * Width::SIZE) };
        if const {
            <Passes<I, O, R> as AxisName>::SIZE == 3
                && <PassOutputs<I, O, R> as AxisName>::SIZE == Width::SIZE
        } {
            let run = |device: &mut Device,
                       pass: usize,
                       output: &mut HbmTensor<bf16, Chips, m![R, Width]>| {
                self.weight
                    .pass::<(), bf16, Lines<I, O, R>, Rows<I, O, R>, _, _>(
                        device,
                        &(),
                        pass,
                        input,
                        |device, kept, block| {
                            // SAFETY: the blocks split the rows in order, and a part's columns are
                            // its pass's outputs.
                            let blocked = unsafe {
                                output.view_mut().reshape::<Chips, m![
                                    { Bs<R> }, { B<R> }, O % ({ Np<I, O, R> })
                                ]>()
                            };
                            let tile = blocked.tile::<m![{ Bs<R> }], 1, m![
                                { Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, O % ({ Np<I, O, R> })
                            ]>(block);
                            kept.view().to_hbm_view(&mut device.tdma, tile);
                        },
                    );
            };
            run(device, 0, first);
            run(device, 1, second);
            run(device, 2, third);
        } else {
            let mut joint: HbmTensor<bf16, Chips, m![R, O]> = HbmTensor::new();
            self.forward(&mut *device, (input, &mut joint));
            // SAFETY: a row's outputs are its three parts in order.
            let parts = unsafe { joint.view().reshape::<Chips, m![R, Parts, Width]>() };
            parts
                .tile::<m![Parts], 1, m![R, Parts = 1 # 3, Width]>(0)
                .to_hbm_view(&mut device.tdma, first.view_mut());
            parts
                .tile::<m![Parts], 1, m![R, Parts = 1 # 3, Width]>(1)
                .to_hbm_view(&mut device.tdma, second.view_mut());
            parts
                .tile::<m![Parts], 1, m![R, Parts = 1 # 3, Width]>(2)
                .to_hbm_view(&mut device.tdma, third.view_mut());
        }
    }
}

#[derive(Clone, Debug)]
struct SplitUnits<Total, Unit>(PhantomData<(Total, Unit)>);

impl<Total: AxisName, Unit: AxisName> AxisName for SplitUnits<Total, Unit> {
    const NAME: Ident = Ident::new("SplitUnits");
    const SIZE: usize = Total::SIZE / Unit::SIZE;
}

/// Splits a row-major fused projection `[R, (F + S + T) * Unit]` into three contiguous outputs.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Split3<First, Second, Third, Unit, const F: usize, const S: usize, const T: usize>(
    PhantomData<(First, Second, Third, Unit)>,
);

impl<First, Second, Third, Unit, const F: usize, const S: usize, const T: usize>
    Split3<First, Second, Third, Unit, F, S, T>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

#[derive(Clone, Debug)]
struct SplitCount<const N: usize>;

impl<const N: usize> AxisName for SplitCount<N> {
    const NAME: Ident = Ident::new("SplitCount");
    const SIZE: usize = N;
}

impl<
    R: AxisName,
    Total: AxisName,
    First: AxisName,
    Second: AxisName,
    Third: AxisName,
    Unit: AxisName,
    Chips: M,
    const F: usize,
    const S: usize,
    const T: usize,
> Op<&HbmTensor<bf16, Chips, m![R, Total]>> for Split3<First, Second, Third, Unit, F, S, T>
{
    type Output = (
        HbmTensor<bf16, Chips, m![R, First]>,
        HbmTensor<bf16, Chips, m![R, Second]>,
        HbmTensor<bf16, Chips, m![R, Third]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        joint: &HbmTensor<bf16, Chips, m![R, Total]>,
    ) -> Self::Output {
        type U<Total, Unit> = Symbol<SplitUnits<Total, Unit>>;
        type Cf<const N: usize> = Symbol<SplitCount<N>>;
        const {
            assert!(Total::SIZE == (F + S + T) * Unit::SIZE);
            assert!(First::SIZE == F * Unit::SIZE);
            assert!(Second::SIZE == S * Unit::SIZE);
            assert!(Third::SIZE == T * Unit::SIZE);
        }
        // SAFETY: `Total == (F + S + T) * Unit`, preserving row-major cell order.
        let units = unsafe {
            joint
                .view()
                .reshape::<Chips, m![R, { U<Total, Unit> }, Unit]>()
        };
        let mut first: HbmTensor<bf16, Chips, m![R, First]> = HbmTensor::new();
        let mut second: HbmTensor<bf16, Chips, m![R, Second]> = HbmTensor::new();
        let mut third: HbmTensor<bf16, Chips, m![R, Third]> = HbmTensor::new();
        #[unroll]
        for i in 0..F {
            // SAFETY: `First == F * Unit`, matching the tiled unit slice.
            let dst = unsafe { first.view_mut().reshape::<Chips, m![R, { Cf<F> }, Unit]>() };
            units
                .tile::<m![{ U<Total, Unit> }], 1, m![
                    R,
                    { U<Total, Unit> } = 1 # ({ U<Total, Unit> }),
                    Unit
                ]>(i)
                .to_hbm_view(
                    &mut device.tdma,
                    dst.tile::<m![{ Cf<F> }], 1, m![R, { Cf<F> } = 1 #{!} ({ Cf<F> }), Unit]>(i),
                );
        }
        #[unroll]
        for i in 0..S {
            // SAFETY: `Second == S * Unit`, matching the tiled unit slice.
            let dst = unsafe { second.view_mut().reshape::<Chips, m![R, { Cf<S> }, Unit]>() };
            units
                .tile::<m![{ U<Total, Unit> }], 1, m![
                    R,
                    { U<Total, Unit> } = 1 # ({ U<Total, Unit> }),
                    Unit
                ]>(F + i)
                .to_hbm_view(
                    &mut device.tdma,
                    dst.tile::<m![{ Cf<S> }], 1, m![R, { Cf<S> } = 1 #{!} ({ Cf<S> }), Unit]>(i),
                );
        }
        #[unroll]
        for i in 0..T {
            // SAFETY: `Third == T * Unit`, matching the tiled unit slice.
            let dst = unsafe { third.view_mut().reshape::<Chips, m![R, { Cf<T> }, Unit]>() };
            units
                .tile::<m![{ U<Total, Unit> }], 1, m![
                    R,
                    { U<Total, Unit> } = 1 # ({ U<Total, Unit> }),
                    Unit
                ]>(F + S + i)
                .to_hbm_view(
                    &mut device.tdma,
                    dst.tile::<m![{ Cf<T> }], 1, m![R, { Cf<T> } = 1 #{!} ({ Cf<T> }), Unit]>(i),
                );
        }
        (first, second, third)
    }
}

/// Rows a projection reads: row-major, or head-major as heads of `H` features.
pub(crate) trait Source<I: AxisName, O: AxisName, R: AxisName, Chips: M> {
    /// The order a block's rows are written in: the order they arrive in.
    type Order: M;

    /// Block `block`'s rows into `in_dm`.
    fn to_dm(
        &self,
        device: &mut Device,
        block: usize,
        in_dm: &mut InDm<I, O, R, Chips, Self::Order>,
    );
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Source<I, O, R, Chips>
    for HbmTensor<bf16, Chips, m![R, I]>
{
    type Order = Lines<I, O, R>;

    fn to_dm(
        &self,
        device: &mut Device,
        block: usize,
        in_dm: &mut InDm<I, O, R, Chips, Self::Order>,
    ) {
        // SAFETY: the blocks split the rows in order; every cell keeps its address.
        unsafe { self.view().reshape::<Chips, Blocked<R, I>>() }
            .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 # ({ Bs<R> }), { B<R> }, I]>(block)
            .to_dm_view(&mut device.tdma, in_dm.view_mut());
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Source<I, O, R, Chips>
    for RowDm<bf16, R, I, Chips>
{
    type Order = Lines<I, O, R>;

    fn to_dm(
        &self,
        device: &mut Device,
        _block: usize,
        in_dm: &mut InDm<I, O, R, Chips, Self::Order>,
    ) {
        const { assert!(<Bs<R> as M>::SIZE == 1, "RowDm holds a single row block") };
        // SAFETY: single block `R == B<R>`, so cluster and row axes match identically.
        unsafe {
            self.view().reshape::<Chips, Cluster<R>, m![
                { B<R> } % ({ Hr<R> }),
                I / (I / 2)
            ], m![I % (I / 2)]>()
        }
        .to_dm_view(&mut device.tdma, in_dm.view_mut());
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, H: AxisName> Source<I, O, R, Chips>
    for HbmTensor<bf16, Chips, m![I / ({ Symbol<H> }), R, I % ({ Symbol<H> })]>
{
    type Order = Columns<I, O, R, H>;

    fn to_dm(
        &self,
        device: &mut Device,
        block: usize,
        in_dm: &mut InDm<I, O, R, Chips, Self::Order>,
    ) {
        // SAFETY: within each head, the blocks split the rows in order; every cell keeps its
        // address.
        unsafe {
            self.view().reshape::<Chips, m![
                I / ({ Symbol<H> }),
                { Bs<R> },
                { B<R> },
                I % ({ Symbol<H> })
            ]>()
        }
        .tile::<m![{ Bs<R> }], 1, m![
            I / ({ Symbol<H> }),
            { Bs<R> } = 1 # ({ Bs<R> }),
            { B<R> },
            I % ({ Symbol<H> })
        ]>(block)
        .to_dm_view(&mut device.tdma, in_dm.view_mut());
    }
}

/// What a pass adds to its FP32 sums before they round: nothing, or every output's bias.
pub(crate) trait Offset<I: AxisName, O: AxisName, R: AxisName, Chips: M> {
    /// The operand a pass reads.
    type Pass;

    /// The operand of pass `pass`.
    fn pass(&self, device: &mut Device, pass: usize) -> Self::Pass;

    /// One block's rows by the pass's weight: every output of the pass for the cluster's rows.
    fn contract<D: Rounding, E: M>(
        device: &mut Device,
        pass: (&Weight<I, O, R, Chips>, &Self::Pass),
        register: &Register<I, O, R, Chips>,
        kept: &mut Result<D, I, O, R, Chips, E>,
    );
}

/// The reduced FP32 sums of a block, one stream a slice of eight rows by its kept outputs.
type Reduced<'l, I, O, R, C> = VectorFinalTensor<
    'l,
    { Tu::Main },
    f32,
    C,
    Cluster<R>,
    Kept<I, O, R>,
    m![O % ({ Nr<I, O, R> }) / 8, O % 8],
    m![{ B<R> } % 8],
>;

/// How a block's FP32 sums are stored: rounded once to BF16, or as they are.
pub(crate) trait Rounding: MaterializableScalar {
    fn to_dm<I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M>(
        sums: Reduced<'_, I, O, R, Chips>,
        kept: &mut Result<Self, I, O, R, Chips, E>,
    ) {
        Self::to_dm_view(sums, kept.view_mut());
    }

    fn to_dm_view<I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M>(
        sums: Reduced<'_, I, O, R, Chips>,
        kept: DmTensorViewMut<'_, Self, Chips, Cluster<R>, Kept<I, O, R>, E>,
    );
}

impl Rounding for bf16 {
    fn to_dm_view<I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M>(
        sums: Reduced<'_, I, O, R, Chips>,
        kept: DmTensorViewMut<'_, bf16, Chips, Cluster<R>, Kept<I, O, R>, E>,
    ) {
        Rounded::tail::<
            _,
            _,
            _,
            _,
            m![{ B<R> } % 8],
            m![O % ({ Nr<I, O, R> }) / 4, { B<R> } % 8],
            m![O % 4],
            _,
            _,
        >(sums, kept);
    }
}

impl Rounding for f32 {
    fn to_dm_view<I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M>(
        sums: Reduced<'_, I, O, R, Chips>,
        kept: DmTensorViewMut<'_, f32, Chips, Cluster<R>, Kept<I, O, R>, E>,
    ) {
        Unrounded::tail::<_, _, _, _, m![O % ({ Nr<I, O, R> }) / 2, { B<R> } % 8], m![O % 2], _>(
            sums,
        )
        .commit_view(kept);
    }
}

// The outputs stay one stream digit until the lane fold: the accumulator check reads a split
// digit outside the reduced one as reduced, and counts every output as a slot.
type Folded<I, O, R> = m![
    O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }),
    O % ({ Nr<I, O, R> }) / 8,
    { B<R> } % ({ Hr<R> }) / 8,
    O % 8
];

impl<I: AxisName, O: AxisName, R: AxisName> Chunked<I, O, R> {
    /// A pass's weight against one block's register: every output of each slice for the
    /// cluster's rows, eight outputs by four features a packet, before the K groups meet.
    fn packets<'l, Chips: M>(
        device: &'l mut Device,
        weight: &'l Weight<I, O, R, Chips>,
        register: &'l Register<I, O, R, Chips>,
    ) -> ContractTensor<
        'l,
        { Tu::Main },
        f32,
        Chips,
        Cluster<R>,
        Slices<I, O, R>,
        Folded<I, O, R>,
        m![{ B<R> } % 8],
    > {
        Contraction::<I, O>::packets::<
            m![O % ({ Ns<I, O, R> }) / 8],
            m![I % ({ Ks<I, O, R> }) / 4],
            m![O % 8],
            m![{ B<R> } % ({ Hr<R> }) / 8],
            Folded<I, O, R>,
            m![{ B<R> } % 8],
            4,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, weight, register)
    }

    pub(super) fn packets_fp8<'l, Chips: M, Tile: AxisName>(
        device: &'l mut Device,
        weight: &'l Fp8Weight<I, O, R, Chips, Tile>,
        register: &'l Register<I, O, R, Chips>,
    ) -> ContractTensor<
        'l,
        { Tu::Main },
        f32,
        Chips,
        Cluster<R>,
        Slices<I, O, R>,
        Folded<I, O, R>,
        m![{ B<R> } % 8],
    > {
        device
            .main
            .begin(weight.view())
            .fetch::<
                m![O % ({ Ns<I, O, R> }) / 8, I % ({ Ks<I, O, R> }) / 4, O % 8 / 4],
                m![O % 4, I % 4],
            >()
            .fetch_table_lookup::<bf16>()
            .collect::<
                m![(O % ({ Ns<I, O, R> }) / 8, I % ({ Ks<I, O, R> }) / 4), O % 8 / 4],
                m![O % 4, I % 4],
            >()
            .contract_outer::<
                m![
                    O % ({ Ns<I, O, R> }) / 8,
                    I % ({ Ks<I, O, R> }) / 4,
                    { B<R> } % ({ Hr<R> }) / 8
                ],
                m![O % 8, I % 4],
                _,
                _,
                _,
            >(register)
            .contract_packet::<m![O % 8]>()
            .contract_time::<m![O % ({ Ns<I, O, R> }) / 8, { B<R> } % ({ Hr<R> }) / 8]>()
            .contract_lane::<Folded<I, O, R>, m![{ B<R> } % 8]>(LaneMode::Interleaved)
    }

    pub(super) fn packets_w8a8<'l, Chips: M, Tile: AxisName>(
        device: &'l mut Device,
        weight: &'l Fp8Weight<I, O, R, Chips, Tile>,
        register: &'l Fp8Register<I, O, R, Chips, Tile>,
    ) -> ContractTensor<
        'l,
        { Tu::Main },
        f32,
        Chips,
        Cluster<R>,
        Slices<I, O, R>,
        FoldedFp8<I, O, R, Tile>,
        m![{ B<R> } % 8],
    > {
        type Pk<I, O, Tile> = Symbol<crate::tensor::form::grouped::PacketK<I, O, Tile>>;
        type Po<I, O, Tile> = Symbol<crate::tensor::form::grouped::PacketOut<I, O, Tile>>;
        type Wf<I, O, Tile> = Symbol<Fp8WeightFetchOut<I, O, Tile>>;
        type Cf<I, O, Tile> = Symbol<Fp8CollectOut<I, O, Tile>>;
        device
            .main
            .begin(weight.view())
            .fetch::<m![
                O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
                O % ({ Po<I, O, Tile> }) / ({ Wf<I, O, Tile> })
            ], m![O % ({ Wf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })]>()
            .collect::<m![
                (
                    O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
                    I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> })
                ),
                O % ({ Po<I, O, Tile> }) / ({ Cf<I, O, Tile> })
            ], m![O % ({ Cf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })]>()
            .contract_outer::<m![
                O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
                { B<R> } % ({ Hr<R> }) / 8
            ], m![O % ({ Po<I, O, Tile> }), I % ({ Pk<I, O, Tile> })], _, _, _>(register)
            .contract_packet::<m![O % ({ Po<I, O, Tile> })]>()
            .contract_time::<m![O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }), { B<R> } % ({ Hr<R> }) / 8]>()
            .contract_lane::<FoldedFp8<I, O, R, Tile>, m![{ B<R> } % 8]>(LaneMode::Interleaved)
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Offset<I, O, R, Chips> for () {
    type Pass = ();

    fn pass(&self, _: &mut Device, _: usize) {}

    fn contract<D: Rounding, E: M>(
        device: &mut Device,
        (weight, ()): (&Weight<I, O, R, Chips>, &()),
        register: &Register<I, O, R, Chips>,
        kept: &mut Result<D, I, O, R, Chips, E>,
    ) {
        let sums = Chunked::<I, O, R>::packets(device, weight, register)
            .vector_init()
            .vector_inter_slice_reduce::<Kept<I, O, R>, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final();
        D::to_dm(sums, kept);
    }
}

/// A pass's outputs' bias divided by the K groups, which is exact, in every K group's slices: the
/// groups' sums carry the whole bias once they are reduced.
type Offsets<I, O, R, Chips> = VrfTensor<
    f32,
    Chips,
    Cluster<R>,
    Slices<I, O, R>,
    m![O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }), O % ({ Nr<I, O, R> }) / 8, O % 8],
>;

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Offset<I, O, R, Chips>
    for HbmTensor<f32, Chips, m![O]>
{
    type Pass = Offsets<I, O, R, Chips>;

    fn pass(&self, device: &mut Device, pass: usize) -> Offsets<I, O, R, Chips> {
        type Group<I, O, R> =
            m![O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }), O % ({ Nr<I, O, R> }) / 8];
        let in_dm: DmTensor<f32, Chips, Cluster<R>, Slices<I, O, R>, m![O % ({ Ns<I, O, R> })]> =
            self.view()
                .tile::<m![O / ({ Np<I, O, R> })], 1, m![O % ({ Np<I, O, R> }) # O]>(pass)
                .to_dm(&mut device.tdma);
        device
            .main
            .begin(in_dm.view())
            .fetch::<Group<I, O, R>, m![O % 8]>()
            .collect::<Group<I, O, R>, m![O % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Group<I, O, R> }, O % 8 / 4 % 2], m![O % 4]>()
            .vector_fp_binary(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                const { 1.0 / RowConfig::new(I::SIZE, O::SIZE, R::SIZE).parts as f32 },
            )
            .vector_widen_concat::<Group<I, O, R>, m![O % 8]>()
            .vector_final()
            .to_vrf(&mut device.sub)
    }

    fn contract<D: Rounding, E: M>(
        device: &mut Device,
        (weight, offsets): (&Weight<I, O, R, Chips>, &Offsets<I, O, R, Chips>),
        register: &Register<I, O, R, Chips>,
        kept: &mut Result<D, I, O, R, Chips, E>,
    ) {
        let sums = Chunked::<I, O, R>::packets(device, weight, register)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, offsets)
            .vector_inter_slice_reduce::<Kept<I, O, R>, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final();
        D::to_dm(sums, kept);
    }
}

/// Rows a projection writes: row-major, or head-major as heads of `H` features.
pub(crate) trait Sink<D: MaterializableScalar, I: AxisName, O: AxisName, R: AxisName, Chips: M> {
    /// The order a block's projected rows wait in: the order they leave in.
    type Order: M;

    /// A block's projected rows into their pass's columns.
    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<D, I, O, R, Chips, Self::Order>,
        at: (usize, usize),
    );
}

pub(super) fn store_half_rows<
    D: MaterializableScalar,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    E: M,
>(
    dst: &mut HbmTensor<D, Chips, m![R, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
    device: &mut Device,
    kept: DmTensor<D, Chips, Cluster<R>, Kept<I, O, R>, E>,
    (block, local_pass): (usize, usize),
) {
    type HalfO<O> = crate::tensor::parallel::Part<O, 2>;
    const {
        assert!(Passes::<I, O, R>::SIZE >= 2 && Passes::<I, O, R>::SIZE.is_multiple_of(2));
        assert!(HalfO::<O>::SIZE == HalfPasses::<I, O, R>::SIZE * PassOutputs::<I, O, R>::SIZE);
    }
    // SAFETY: `HalfO` splits into `HalfPasses` contiguous `PassOutputs` tiles matching `O`'s pass stride.
    let blocked = unsafe {
        dst.view_mut().reshape::<Chips, m![
            { Bs<R> },
            { B<R> },
            { Symbol<HalfPasses<I, O, R>> },
            O % ({ Np<I, O, R> })
        ]>()
    };
    let tile = blocked
        .tile::<m![{ Bs<R> }], 1, m![
            { Bs<R> } = 1 #{!} ({ Bs<R> }),
            { B<R> },
            { Symbol<HalfPasses<I, O, R>> },
            O % ({ Np<I, O, R> })
        ]>(block)
        .tile::<m![{ Symbol<HalfPasses<I, O, R>> }], 1, m![
            { Bs<R> } = 1 #{!} ({ Bs<R> }),
            { B<R> },
            { Symbol<HalfPasses<I, O, R>> } = 1 #{!} ({ Symbol<HalfPasses<I, O, R>> }),
            O % ({ Np<I, O, R> })
        ]>(local_pass);
    if const {
        let bytes = D::BITS / 8;
        !(KeptOutputs::<I, O, R>::SIZE * bytes).is_multiple_of(HBM_UNIT)
            && (PassOutputs::<I, O, R>::SIZE * bytes).is_multiple_of(HBM_UNIT)
    } {
        let staged: BurstDm<D, R, O, PassOutputs<I, O, R>, Chips> = kept.to_dm(&mut device.tdma);
        staged.view().to_hbm_view(&mut device.tdma, tile);
    } else {
        kept.view().to_hbm_view(&mut device.tdma, tile);
    }
}

pub(super) fn store_half_shard_cluster<
    D: MaterializableScalar,
    I: AxisName,
    O: AxisName,
    S: AxisName,
    Chips: M,
    E: M,
>(
    (local, remote): (
        &mut HbmTensor<D, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
        &mut HbmTensor<D, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
    ),
    device: &mut Device,
    kept: DmTensor<
        D,
        Chips,
        Cluster<crate::ops::collective::Pieces<S, 2>>,
        Kept<I, O, crate::ops::collective::Pieces<S, 2>>,
        E,
    >,
    (_, local_pass): (usize, usize),
) {
    type R<S> = crate::ops::collective::Pieces<S, 2>;
    type HalfO<O> = crate::tensor::parallel::Part<O, 2>;
    assert!(S::SIZE == 128);
    assert!(<Hr<R<S>> as M>::SIZE == 128);
    assert!(<Bs<R<S>> as M>::SIZE == 1);
    const {
        assert!(Passes::<I, O, R<S>>::SIZE >= 2 && Passes::<I, O, R<S>>::SIZE.is_multiple_of(2));
        assert!(
            HalfO::<O>::SIZE == HalfPasses::<I, O, R<S>>::SIZE * PassOutputs::<I, O, R<S>>::SIZE
        );
    }
    let store_cluster =
        |device: &mut Device,
         dst: &mut HbmTensor<D, Chips, m![S, { Symbol<HalfO<O>> }]>,
         cluster: usize,
         src: &DmTensor<D, Chips, Cluster<R<S>>, Kept<I, O, R<S>>, E>| {
            // SAFETY: `S` splits into `S / 128` 128-row halves (`1` when `S == 128`) and `HalfO` splits into `HalfPasses`.
            let blocked = unsafe {
                dst.view_mut().reshape::<Chips, m![
                    S / 128,
                    { B<R<S>> } % ({ Hr<R<S>> }),
                    { Symbol<HalfPasses<I, O, R<S>>> },
                    O % ({ Np<I, O, R<S>> })
                ]>()
            };
            let tile = blocked
                .tile::<m![S / 128], 1, m![
                    S / 128 = 1 #{!} (S / 128),
                    { B<R<S>> } % ({ Hr<R<S>> }),
                    { Symbol<HalfPasses<I, O, R<S>>> },
                    O % ({ Np<I, O, R<S>> })
                ]>(0)
                .tile::<m![{ Symbol<HalfPasses<I, O, R<S>>> }], 1, m![
                    S / 128 = 1 #{!} (S / 128),
                    { B<R<S>> } % ({ Hr<R<S>> }),
                    { Symbol<HalfPasses<I, O, R<S>>> } = 1 #{!} ({ Symbol<HalfPasses<I, O, R<S>>> }),
                    O % ({ Np<I, O, R<S>> })
                ]>(local_pass);
            src.view()
                .cluster_tile::<Cluster<R<S>>, 1, m![{ B<R<S>> } / ({ Hr<R<S>> }) = 1 # 2]>(cluster)
                .to_hbm_view(&mut device.tdma, tile);
        };
    let store_burst_cluster =
        |device: &mut Device,
         dst: &mut HbmTensor<D, Chips, m![S, { Symbol<HalfO<O>> }]>,
         cluster: usize,
         src: &BurstDm<D, R<S>, O, PassOutputs<I, O, R<S>>, Chips>| {
            // SAFETY: `S` splits into `S / 128` 128-row halves (`1` when `S == 128`) and `HalfO` splits into `HalfPasses`.
            let blocked = unsafe {
                dst.view_mut().reshape::<Chips, m![
                    S / 128,
                    { B<R<S>> } % ({ Hr<R<S>> }),
                    { Symbol<HalfPasses<I, O, R<S>>> },
                    O % ({ Np<I, O, R<S>> })
                ]>()
            };
            let tile = blocked
                .tile::<m![S / 128], 1, m![
                    S / 128 = 1 #{!} (S / 128),
                    { B<R<S>> } % ({ Hr<R<S>> }),
                    { Symbol<HalfPasses<I, O, R<S>>> },
                    O % ({ Np<I, O, R<S>> })
                ]>(0)
                .tile::<m![{ Symbol<HalfPasses<I, O, R<S>>> }], 1, m![
                    S / 128 = 1 #{!} (S / 128),
                    { B<R<S>> } % ({ Hr<R<S>> }),
                    { Symbol<HalfPasses<I, O, R<S>>> } = 1 #{!} ({ Symbol<HalfPasses<I, O, R<S>>> }),
                    O % ({ Np<I, O, R<S>> })
                ]>(local_pass);
            src.view()
                .cluster_tile::<Cluster<R<S>>, 1, m![{ B<R<S>> } / ({ Hr<R<S>> }) = 1 # 2]>(cluster)
                .to_hbm_view(&mut device.tdma, tile);
        };
    let need_burst = const {
        let bytes = D::BITS / 8;
        !(KeptOutputs::<I, O, R<S>>::SIZE * bytes).is_multiple_of(HBM_UNIT)
            && (PassOutputs::<I, O, R<S>>::SIZE * bytes).is_multiple_of(HBM_UNIT)
    };
    if need_burst {
        let staged: BurstDm<D, R<S>, O, PassOutputs<I, O, R<S>>, Chips> =
            kept.to_dm(&mut device.tdma);
        store_burst_cluster(device, local, 0, &staged);
        store_burst_cluster(device, remote, 1, &staged);
    } else {
        store_cluster(device, local, 0, &kept);
        store_cluster(device, remote, 1, &kept);
    }
}

pub(super) fn store_half_shard_block<
    D: MaterializableScalar,
    I: AxisName,
    O: AxisName,
    S: AxisName,
    Chips: M,
    E: M,
>(
    (local, remote): (
        &mut HbmTensor<D, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
        &mut HbmTensor<D, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
    ),
    device: &mut Device,
    kept: DmTensor<
        D,
        Chips,
        Cluster<crate::ops::collective::Pieces<S, 2>>,
        Kept<I, O, crate::ops::collective::Pieces<S, 2>>,
        E,
    >,
    (block, local_pass): (usize, usize),
) {
    #[derive(Clone, Debug)]
    struct BlockCount256<S>(PhantomData<S>);
    impl<S: AxisName> AxisName for BlockCount256<S> {
        const NAME: Ident = Ident::new("BlockCount256");
        const SIZE: usize = if S::SIZE.is_multiple_of(256) {
            S::SIZE / 256
        } else {
            1
        };
    }
    #[derive(Clone, Debug)]
    struct BlockRows256<S>(PhantomData<S>);
    impl<S: AxisName> AxisName for BlockRows256<S> {
        const NAME: Ident = Ident::new("RowBlock");
        const SIZE: usize = if S::SIZE.is_multiple_of(256) {
            256
        } else {
            S::SIZE
        };
    }
    type Bc256<S> = Symbol<BlockCount256<S>>;
    type Br256<S> = Symbol<BlockRows256<S>>;
    type R<S> = crate::ops::collective::Pieces<S, 2>;
    type HalfO<O> = crate::tensor::parallel::Part<O, 2>;
    assert!(S::SIZE.is_multiple_of(256));
    assert!(<Hr<R<S>> as M>::SIZE == 128);
    assert!(<Bs<R<S>> as M>::SIZE >= 2 && <Bs<R<S>> as M>::SIZE.is_multiple_of(2));
    const {
        assert!(Passes::<I, O, R<S>>::SIZE >= 2 && Passes::<I, O, R<S>>::SIZE.is_multiple_of(2));
        assert!(
            HalfO::<O>::SIZE == HalfPasses::<I, O, R<S>>::SIZE * PassOutputs::<I, O, R<S>>::SIZE
        );
    }
    let store_block =
        |device: &mut Device,
         dst: &mut HbmTensor<D, Chips, m![S, { Symbol<HalfO<O>> }]>,
         dst_block: usize,
         src: &DmTensor<D, Chips, Cluster<R<S>>, Kept<I, O, R<S>>, E>| {
            // SAFETY: `S` splits into `Bc256` blocks of `Br256` rows (`256` when `S % 256 == 0`), and `HalfO` splits into `HalfPasses` passes.
            let blocked = unsafe {
                dst.view_mut().reshape::<Chips, m![
                    { Bc256<S> },
                    { Br256<S> },
                    { Symbol<HalfPasses<I, O, R<S>>> },
                    O % ({ Np<I, O, R<S>> })
                ]>()
            };
            let tile = blocked
            .tile::<m![{ Bc256<S> }], 1, m![
                { Bc256<S> } = 1 #{!} ({ Bc256<S> }),
                { Br256<S> },
                { Symbol<HalfPasses<I, O, R<S>>> },
                O % ({ Np<I, O, R<S>> })
            ]>(dst_block)
            .tile::<m![{ Symbol<HalfPasses<I, O, R<S>>> }], 1, m![
                { Bc256<S> } = 1 #{!} ({ Bc256<S> }),
                { Br256<S> },
                { Symbol<HalfPasses<I, O, R<S>>> } = 1 #{!} ({ Symbol<HalfPasses<I, O, R<S>>> }),
                O % ({ Np<I, O, R<S>> })
            ]>(local_pass);
            src.view().to_hbm_view(&mut device.tdma, tile);
        };
    let store_burst_block =
        |device: &mut Device,
         dst: &mut HbmTensor<D, Chips, m![S, { Symbol<HalfO<O>> }]>,
         dst_block: usize,
         src: &BurstDm<D, R<S>, O, PassOutputs<I, O, R<S>>, Chips>| {
            // SAFETY: `S` splits into `Bc256` blocks of `Br256` rows (`256` when `S % 256 == 0`), and `HalfO` splits into `HalfPasses` passes.
            let blocked = unsafe {
                dst.view_mut().reshape::<Chips, m![
                    { Bc256<S> },
                    { Br256<S> },
                    { Symbol<HalfPasses<I, O, R<S>>> },
                    O % ({ Np<I, O, R<S>> })
                ]>()
            };
            let tile = blocked
            .tile::<m![{ Bc256<S> }], 1, m![
                { Bc256<S> } = 1 #{!} ({ Bc256<S> }),
                { Br256<S> },
                { Symbol<HalfPasses<I, O, R<S>>> },
                O % ({ Np<I, O, R<S>> })
            ]>(dst_block)
            .tile::<m![{ Symbol<HalfPasses<I, O, R<S>>> }], 1, m![
                { Bc256<S> } = 1 #{!} ({ Bc256<S> }),
                { Br256<S> },
                { Symbol<HalfPasses<I, O, R<S>>> } = 1 #{!} ({ Symbol<HalfPasses<I, O, R<S>>> }),
                O % ({ Np<I, O, R<S>> })
            ]>(local_pass);
            src.view().to_hbm_view(&mut device.tdma, tile);
        };
    let need_burst = const {
        let bytes = D::BITS / 8;
        !(KeptOutputs::<I, O, R<S>>::SIZE * bytes).is_multiple_of(HBM_UNIT)
            && (PassOutputs::<I, O, R<S>>::SIZE * bytes).is_multiple_of(HBM_UNIT)
    };
    let half_blocks = <Bs<R<S>> as M>::SIZE / 2;
    if need_burst {
        let staged: BurstDm<D, R<S>, O, PassOutputs<I, O, R<S>>, Chips> =
            kept.to_dm(&mut device.tdma);
        if block < half_blocks {
            store_burst_block(device, local, block, &staged);
        } else {
            store_burst_block(device, remote, block - half_blocks, &staged);
        }
    } else if block < half_blocks {
        store_block(device, local, block, &kept);
    } else {
        store_block(device, remote, block - half_blocks, &kept);
    }
}

pub(super) fn store_chip_ordered_clusters<
    D: MaterializableScalar,
    I: AxisName,
    O: AxisName,
    S: AxisName,
    E: M,
>(
    dst: &mut HbmTensor<
        D,
        m![{ Symbol<crate::tensor::parallel::Shard<2>> }],
        m![{ Symbol<crate::ops::collective::Pieces<S, 2>> }, O],
    >,
    device: &mut Device,
    kept: DmTensorView<
        '_,
        D,
        m![{ Symbol<crate::tensor::parallel::Shard<2>> }],
        Cluster<crate::ops::collective::Pieces<S, 2>>,
        Kept<I, O, crate::ops::collective::Pieces<S, 2>>,
        E,
    >,
    pass: usize,
    split_clusters: bool,
    is_remote: bool,
) {
    type Sh = Symbol<crate::tensor::parallel::Shard<2>>;
    type TwoChips = m![{ Sh }];
    type R<S> = crate::ops::collective::Pieces<S, 2>;
    const {
        assert!(S::SIZE.is_multiple_of(128));
        assert!(<Hr<R<S>> as M>::SIZE == 128);
    }
    let store_pair = |device: &mut Device,
                      src: &DmTensorView<'_, D, TwoChips, Cluster<R<S>>, Kept<I, O, R<S>>, E>,
                      dst: &mut HbmTensor<D, TwoChips, m![{ Symbol<R<S>> }, O]>,
                      chip: usize,
                      cluster: usize,
                      shard: usize,
                      row_half: usize| {
        // SAFETY: `Pieces<S, 2>` splits into `[Shard<2>, S / 128, B<R> % Hr<R>, O]` with `Hr<R> == 128`.
        let blocked = unsafe {
            dst.view_mut()
                .reshape::<TwoChips, m![{ Sh }, S / 128, { B<R<S>> } % ({ Hr<R<S>> }), O]>()
        };
        let tile = blocked
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(chip)
            .tile::<m![{ Sh }], 1, m![{ Sh } = 1 #{!} 2, S / 128, { B<R<S>> } % ({ Hr<R<S>> }), O]>(
                shard,
            )
            .tile::<m![S / 128], 1, m![
                { Sh } = 1 #{!} 2,
                S / 128 = 1 #{!} (S / 128),
                { B<R<S>> } % ({ Hr<R<S>> }),
                O
            ]>(row_half)
            .tile::<m![O / ({ Np<I, O, R<S>> })], 1, m![
                { Sh } = 1 #{!} 2,
                S / 128 = 1 #{!} (S / 128),
                { B<R<S>> } % ({ Hr<R<S>> }),
                O / ({ Np<I, O, R<S>> }) = 1 #{!} (O / ({ Np<I, O, R<S>> })),
                O % ({ Np<I, O, R<S>> })
            ]>(pass);
        src.chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(chip)
            .cluster_tile::<Cluster<R<S>>, 1, m![{ B<R<S>> } / ({ Hr<R<S>> }) = 1 # 2]>(cluster)
            .to_hbm_view(&mut device.tdma, tile);
    };
    if const {
        let bytes = D::BITS / 8;
        !(KeptOutputs::<I, O, R<S>>::SIZE * bytes).is_multiple_of(HBM_UNIT)
            && (PassOutputs::<I, O, R<S>>::SIZE * bytes).is_multiple_of(HBM_UNIT)
    } {
        let mut staged: BurstDm<D, R<S>, O, PassOutputs<I, O, R<S>>, TwoChips> = DmTensor::new();
        kept.to_dm_view(&mut device.tdma, staged.view_mut());
        let store_burst = |device: &mut Device,
                           dst: &mut HbmTensor<D, TwoChips, m![{ Symbol<R<S>> }, O]>,
                           chip: usize,
                           cluster: usize,
                           shard: usize,
                           row_half: usize| {
            // SAFETY: `Pieces<S, 2>` splits into `[Shard<2>, S / 128, B<R> % Hr<R>, O]` with `Hr<R> == 128`.
            let blocked = unsafe {
                dst.view_mut()
                    .reshape::<TwoChips, m![{ Sh }, S / 128, { B<R<S>> } % ({ Hr<R<S>> }), O]>()
            };
            let tile = blocked
                .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(chip)
                .tile::<m![{ Sh }], 1, m![{ Sh } = 1 #{!} 2, S / 128, { B<R<S>> } % ({ Hr<R<S>> }), O]>(
                    shard,
                )
                .tile::<m![S / 128], 1, m![
                    { Sh } = 1 #{!} 2,
                    S / 128 = 1 #{!} (S / 128),
                    { B<R<S>> } % ({ Hr<R<S>> }),
                    O
                ]>(row_half)
                .tile::<m![O / ({ Np<I, O, R<S>> })], 1, m![
                    { Sh } = 1 #{!} 2,
                    S / 128 = 1 #{!} (S / 128),
                    { B<R<S>> } % ({ Hr<R<S>> }),
                    O / ({ Np<I, O, R<S>> }) = 1 #{!} (O / ({ Np<I, O, R<S>> })),
                    O % ({ Np<I, O, R<S>> })
                ]>(pass);
            staged
                .view()
                .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(chip)
                .cluster_tile::<Cluster<R<S>>, 1, m![{ B<R<S>> } / ({ Hr<R<S>> }) = 1 # 2]>(cluster)
                .to_hbm_view(&mut device.tdma, tile);
        };
        if split_clusters {
            store_burst(device, dst, 0, 0, 0, 0);
            store_burst(device, dst, 0, 1, 1, 0);
            store_burst(device, dst, 1, 0, 1, 0);
            store_burst(device, dst, 1, 1, 0, 0);
        } else {
            let (s0, s1) = if is_remote { (1, 0) } else { (0, 1) };
            store_burst(device, dst, 0, 0, s0, 0);
            store_burst(device, dst, 0, 1, s0, 1);
            store_burst(device, dst, 1, 0, s1, 0);
            store_burst(device, dst, 1, 1, s1, 1);
        }
    } else if split_clusters {
        store_pair(device, &kept, dst, 0, 0, 0, 0);
        store_pair(device, &kept, dst, 0, 1, 1, 0);
        store_pair(device, &kept, dst, 1, 0, 1, 0);
        store_pair(device, &kept, dst, 1, 1, 0, 0);
    } else {
        let (s0, s1) = if is_remote { (1, 0) } else { (0, 1) };
        store_pair(device, &kept, dst, 0, 0, s0, 0);
        store_pair(device, &kept, dst, 0, 1, s0, 1);
        store_pair(device, &kept, dst, 1, 0, s1, 0);
        store_pair(device, &kept, dst, 1, 1, s1, 1);
    }
}

pub(super) fn store_rows_view<
    D: MaterializableScalar,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    E: M,
>(
    dst: &mut HbmTensor<D, Chips, m![R, O]>,
    device: &mut Device,
    kept: DmTensorView<'_, D, Chips, Cluster<R>, Kept<I, O, R>, E>,
    (block, pass): (usize, usize),
) {
    // SAFETY: the blocks split the rows in order; every cell keeps its address.
    let blocked = unsafe { dst.view_mut().reshape::<Chips, Blocked<R, O>>() };
    let tile = blocked
        .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, O]>(block)
        .tile::<m![O / ({ Np<I, O, R> })], 1, m![
            { Bs<R> } = 1 #{!} ({ Bs<R> }),
            { B<R> },
            O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
            O % ({ Np<I, O, R> })
        ]>(pass);
    if const {
        let bytes = D::BITS / 8;
        !(KeptOutputs::<I, O, R>::SIZE * bytes).is_multiple_of(HBM_UNIT)
            && (PassOutputs::<I, O, R>::SIZE * bytes).is_multiple_of(HBM_UNIT)
    } {
        let mut staged: BurstDm<D, R, O, PassOutputs<I, O, R>, Chips> = DmTensor::new();
        kept.to_dm_view(&mut device.tdma, staged.view_mut());
        staged.view().to_hbm_view(&mut device.tdma, tile);
    } else {
        kept.to_hbm_view(&mut device.tdma, tile);
    }
}

pub(super) fn store_chip_ordered_rows<
    D: MaterializableScalar,
    I: AxisName,
    O: AxisName,
    S: AxisName,
    E: M,
>(
    dst: &mut HbmTensor<
        D,
        m![{ Symbol<crate::tensor::parallel::Shard<2>> }],
        m![{ Symbol<crate::ops::collective::Pieces<S, 2>> }, O],
    >,
    device: &mut Device,
    kept: DmTensorView<
        '_,
        D,
        m![{ Symbol<crate::tensor::parallel::Shard<2>> }],
        Cluster<S>,
        Kept<I, O, S>,
        E,
    >,
    (is_remote, block, pass): (bool, usize, usize),
) {
    type Sh = Symbol<crate::tensor::parallel::Shard<2>>;
    type TwoChips = m![{ Sh }];
    let (half_c0, half_c1) = if is_remote { (1, 0) } else { (0, 1) };
    let store_chip = |device: &mut Device,
                      src: &DmTensorView<'_, D, TwoChips, Cluster<S>, Kept<I, O, S>, E>,
                      dst: &mut HbmTensor<
        D,
        TwoChips,
        m![{ Symbol<crate::ops::collective::Pieces<S, 2>> }, O],
    >,
                      chip: usize,
                      half: usize| {
        // SAFETY: `Pieces<S, 2>` splits into two `S`-row shards, each `Bs<S>` blocks of `B<S>` rows.
        let blocked = unsafe {
            dst.view_mut()
                .reshape::<TwoChips, m![{ Sh }, { Bs<S> }, { B<S> }, O]>()
        };
        let tile = blocked
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(chip)
            .tile::<m![{ Sh }], 1, m![{ Sh } = 1 #{!} 2, { Bs<S> }, { B<S> }, O]>(half)
            .tile::<m![{ Bs<S> }], 1, m![
                { Sh } = 1 #{!} 2,
                { Bs<S> } = 1 #{!} ({ Bs<S> }),
                { B<S> },
                O
            ]>(block)
            .tile::<m![O / ({ Np<I, O, S> })], 1, m![
                { Sh } = 1 #{!} 2,
                { Bs<S> } = 1 #{!} ({ Bs<S> }),
                { B<S> },
                O / ({ Np<I, O, S> }) = 1 #{!} (O / ({ Np<I, O, S> })),
                O % ({ Np<I, O, S> })
            ]>(pass);
        src.chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(chip)
            .to_hbm_view(&mut device.tdma, tile);
    };
    if const {
        let bytes = D::BITS / 8;
        !(KeptOutputs::<I, O, S>::SIZE * bytes).is_multiple_of(HBM_UNIT)
            && (PassOutputs::<I, O, S>::SIZE * bytes).is_multiple_of(HBM_UNIT)
    } {
        let mut staged: BurstDm<D, S, O, PassOutputs<I, O, S>, TwoChips> = DmTensor::new();
        kept.to_dm_view(&mut device.tdma, staged.view_mut());
        // SAFETY: `Pieces<S, 2>` splits into two `S`-row shards, each `Bs<S>` blocks of `B<S>` rows.
        let store_burst = |device: &mut Device,
                           dst: &mut HbmTensor<
            D,
            TwoChips,
            m![{ Symbol<crate::ops::collective::Pieces<S, 2>> }, O],
        >,
                           chip: usize,
                           half: usize| {
            let blocked = unsafe {
                dst.view_mut()
                    .reshape::<TwoChips, m![{ Sh }, { Bs<S> }, { B<S> }, O]>()
            };
            let tile = blocked
                .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(chip)
                .tile::<m![{ Sh }], 1, m![{ Sh } = 1 #{!} 2, { Bs<S> }, { B<S> }, O]>(half)
                .tile::<m![{ Bs<S> }], 1, m![
                    { Sh } = 1 #{!} 2,
                    { Bs<S> } = 1 #{!} ({ Bs<S> }),
                    { B<S> },
                    O
                ]>(block)
                .tile::<m![O / ({ Np<I, O, S> })], 1, m![
                    { Sh } = 1 #{!} 2,
                    { Bs<S> } = 1 #{!} ({ Bs<S> }),
                    { B<S> },
                    O / ({ Np<I, O, S> }) = 1 #{!} (O / ({ Np<I, O, S> })),
                    O % ({ Np<I, O, S> })
                ]>(pass);
            staged
                .view()
                .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(chip)
                .to_hbm_view(&mut device.tdma, tile);
        };
        store_burst(device, dst, 0, half_c0);
        store_burst(device, dst, 1, half_c1);
    } else {
        store_chip(device, &kept, dst, 0, half_c0);
        store_chip(device, &kept, dst, 1, half_c1);
    }
}

pub(super) fn store_half_shard_rows<
    D: MaterializableScalar,
    I: AxisName,
    O: AxisName,
    S: AxisName,
    Chips: M,
    E: M,
>(
    (local, remote): (
        &mut HbmTensor<D, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
        &mut HbmTensor<D, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
    ),
    device: &mut Device,
    kept: DmTensor<
        D,
        Chips,
        Cluster<crate::ops::collective::Pieces<S, 2>>,
        Kept<I, O, crate::ops::collective::Pieces<S, 2>>,
        E,
    >,
    (block, local_pass): (usize, usize),
) {
    type R<S> = crate::ops::collective::Pieces<S, 2>;
    type HalfO<O> = crate::tensor::parallel::Part<O, 2>;
    const {
        assert!(S::SIZE.is_multiple_of(128));
        assert!(<Hr<R<S>> as M>::SIZE == 128);
        assert!(Passes::<I, O, R<S>>::SIZE >= 2 && Passes::<I, O, R<S>>::SIZE.is_multiple_of(2));
        assert!(
            HalfO::<O>::SIZE == HalfPasses::<I, O, R<S>>::SIZE * PassOutputs::<I, O, R<S>>::SIZE
        );
    }
    let store_cluster =
        |device: &mut Device,
         dst: &mut HbmTensor<D, Chips, m![S, { Symbol<HalfO<O>> }]>,
         row_half: usize,
         cluster: usize,
         src: &DmTensor<D, Chips, Cluster<R<S>>, Kept<I, O, R<S>>, E>| {
            let blocked = unsafe {
                dst.view_mut().reshape::<Chips, m![
                    S / 128,
                    { B<R<S>> } % ({ Hr<R<S>> }),
                    { Symbol<HalfPasses<I, O, R<S>>> },
                    O % ({ Np<I, O, R<S>> })
                ]>()
            };
            let tile = blocked
            .tile::<m![S / 128], 1, m![
                S / 128 = 1 #{!} (S / 128),
                { B<R<S>> } % ({ Hr<R<S>> }),
                { Symbol<HalfPasses<I, O, R<S>>> },
                O % ({ Np<I, O, R<S>> })
            ]>(row_half)
            .tile::<m![{ Symbol<HalfPasses<I, O, R<S>>> }], 1, m![
                S / 128 = 1 #{!} (S / 128),
                { B<R<S>> } % ({ Hr<R<S>> }),
                { Symbol<HalfPasses<I, O, R<S>>> } = 1 #{!} ({ Symbol<HalfPasses<I, O, R<S>>> }),
                O % ({ Np<I, O, R<S>> })
            ]>(local_pass);
            src.view()
                .cluster_tile::<Cluster<R<S>>, 1, m![{ B<R<S>> } / ({ Hr<R<S>> }) = 1 # 2]>(cluster)
                .to_hbm_view(&mut device.tdma, tile);
        };
    let store_burst_cluster =
        |device: &mut Device,
         dst: &mut HbmTensor<D, Chips, m![S, { Symbol<HalfO<O>> }]>,
         row_half: usize,
         cluster: usize,
         src: &BurstDm<D, R<S>, O, PassOutputs<I, O, R<S>>, Chips>| {
            let blocked = unsafe {
                dst.view_mut().reshape::<Chips, m![
                    S / 128,
                    { B<R<S>> } % ({ Hr<R<S>> }),
                    { Symbol<HalfPasses<I, O, R<S>>> },
                    O % ({ Np<I, O, R<S>> })
                ]>()
            };
            let tile = blocked
            .tile::<m![S / 128], 1, m![
                S / 128 = 1 #{!} (S / 128),
                { B<R<S>> } % ({ Hr<R<S>> }),
                { Symbol<HalfPasses<I, O, R<S>>> },
                O % ({ Np<I, O, R<S>> })
            ]>(row_half)
            .tile::<m![{ Symbol<HalfPasses<I, O, R<S>>> }], 1, m![
                S / 128 = 1 #{!} (S / 128),
                { B<R<S>> } % ({ Hr<R<S>> }),
                { Symbol<HalfPasses<I, O, R<S>>> } = 1 #{!} ({ Symbol<HalfPasses<I, O, R<S>>> }),
                O % ({ Np<I, O, R<S>> })
            ]>(local_pass);
            src.view()
                .cluster_tile::<Cluster<R<S>>, 1, m![{ B<R<S>> } / ({ Hr<R<S>> }) = 1 # 2]>(cluster)
                .to_hbm_view(&mut device.tdma, tile);
        };
    let need_burst = const {
        let bytes = D::BITS / 8;
        !(KeptOutputs::<I, O, R<S>>::SIZE * bytes).is_multiple_of(HBM_UNIT)
            && (PassOutputs::<I, O, R<S>>::SIZE * bytes).is_multiple_of(HBM_UNIT)
    };
    if need_burst {
        let staged: BurstDm<D, R<S>, O, PassOutputs<I, O, R<S>>, Chips> =
            kept.to_dm(&mut device.tdma);
        if const { <Bs<R<S>> as M>::SIZE == 1 } {
            store_burst_cluster(device, local, 0, 0, &staged);
            store_burst_cluster(device, remote, 0, 1, &staged);
        } else {
            let half_blocks = <Bs<R<S>> as M>::SIZE / 2;
            if block < half_blocks {
                store_burst_cluster(device, local, 2 * block, 0, &staged);
                store_burst_cluster(device, local, 2 * block + 1, 1, &staged);
            } else {
                let rb = block - half_blocks;
                store_burst_cluster(device, remote, 2 * rb, 0, &staged);
                store_burst_cluster(device, remote, 2 * rb + 1, 1, &staged);
            }
        }
    } else if const { <Bs<R<S>> as M>::SIZE == 1 } {
        store_cluster(device, local, 0, 0, &kept);
        store_cluster(device, remote, 0, 1, &kept);
    } else {
        let half_blocks = <Bs<R<S>> as M>::SIZE / 2;
        if block < half_blocks {
            store_cluster(device, local, 2 * block, 0, &kept);
            store_cluster(device, local, 2 * block + 1, 1, &kept);
        } else {
            let rb = block - half_blocks;
            store_cluster(device, remote, 2 * rb, 0, &kept);
            store_cluster(device, remote, 2 * rb + 1, 1, &kept);
        }
    }
}

pub(super) fn store_quarter_shard_rows<
    D: MaterializableScalar,
    I: AxisName,
    O: AxisName,
    S: AxisName,
    Chips: M,
    E: M,
>(
    (local, remote): (
        &mut HbmTensor<D, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 4>> }]>,
        &mut HbmTensor<D, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 4>> }]>,
    ),
    device: &mut Device,
    kept: DmTensor<
        D,
        Chips,
        Cluster<crate::ops::collective::Pieces<S, 2>>,
        Kept<I, O, crate::ops::collective::Pieces<S, 2>>,
        E,
    >,
    block: usize,
) {
    type R<S> = crate::ops::collective::Pieces<S, 2>;
    type QtrO<O> = crate::tensor::parallel::Part<O, 4>;
    const {
        assert!(S::SIZE.is_multiple_of(128));
        assert!(<Hr<R<S>> as M>::SIZE == 128);
        assert!(Passes::<I, O, R<S>>::SIZE == 4);
        assert!(QtrO::<O>::SIZE == PassOutputs::<I, O, R<S>>::SIZE);
    }
    let store_cluster =
        |device: &mut Device,
         dst: &mut HbmTensor<D, Chips, m![S, { Symbol<QtrO<O>> }]>,
         row_half: usize,
         cluster: usize,
         src: &DmTensor<D, Chips, Cluster<R<S>>, Kept<I, O, R<S>>, E>| {
            let blocked = unsafe {
                dst.view_mut()
                    .reshape::<Chips, m![S / 128, { B<R<S>> } % ({ Hr<R<S>> }), O % ({ Np<I, O, R<S>> })]>()
            };
            let tile = blocked.tile::<m![S / 128], 1, m![
                S / 128 = 1 #{!} (S / 128),
                { B<R<S>> } % ({ Hr<R<S>> }),
                O % ({ Np<I, O, R<S>> })
            ]>(row_half);
            src.view()
                .cluster_tile::<Cluster<R<S>>, 1, m![{ B<R<S>> } / ({ Hr<R<S>> }) = 1 # 2]>(cluster)
                .to_hbm_view(&mut device.tdma, tile);
        };
    let store_burst_cluster =
        |device: &mut Device,
         dst: &mut HbmTensor<D, Chips, m![S, { Symbol<QtrO<O>> }]>,
         row_half: usize,
         cluster: usize,
         src: &BurstDm<D, R<S>, O, PassOutputs<I, O, R<S>>, Chips>| {
            let blocked = unsafe {
                dst.view_mut()
                    .reshape::<Chips, m![S / 128, { B<R<S>> } % ({ Hr<R<S>> }), O % ({ Np<I, O, R<S>> })]>()
            };
            let tile = blocked.tile::<m![S / 128], 1, m![
                S / 128 = 1 #{!} (S / 128),
                { B<R<S>> } % ({ Hr<R<S>> }),
                O % ({ Np<I, O, R<S>> })
            ]>(row_half);
            src.view()
                .cluster_tile::<Cluster<R<S>>, 1, m![{ B<R<S>> } / ({ Hr<R<S>> }) = 1 # 2]>(cluster)
                .to_hbm_view(&mut device.tdma, tile);
        };
    let need_burst = const {
        let bytes = D::BITS / 8;
        !(KeptOutputs::<I, O, R<S>>::SIZE * bytes).is_multiple_of(HBM_UNIT)
            && (PassOutputs::<I, O, R<S>>::SIZE * bytes).is_multiple_of(HBM_UNIT)
    };
    if need_burst {
        let staged: BurstDm<D, R<S>, O, PassOutputs<I, O, R<S>>, Chips> =
            kept.to_dm(&mut device.tdma);
        if const { <Bs<R<S>> as M>::SIZE == 1 } {
            store_burst_cluster(device, local, 0, 0, &staged);
            store_burst_cluster(device, remote, 0, 1, &staged);
        } else {
            let half_blocks = <Bs<R<S>> as M>::SIZE / 2;
            if block < half_blocks {
                store_burst_cluster(device, local, 2 * block, 0, &staged);
                store_burst_cluster(device, local, 2 * block + 1, 1, &staged);
            } else {
                let rb = block - half_blocks;
                store_burst_cluster(device, remote, 2 * rb, 0, &staged);
                store_burst_cluster(device, remote, 2 * rb + 1, 1, &staged);
            }
        }
    } else if const { <Bs<R<S>> as M>::SIZE == 1 } {
        store_cluster(device, local, 0, 0, &kept);
        store_cluster(device, remote, 0, 1, &kept);
    } else {
        let half_blocks = <Bs<R<S>> as M>::SIZE / 2;
        if block < half_blocks {
            store_cluster(device, local, 2 * block, 0, &kept);
            store_cluster(device, local, 2 * block + 1, 1, &kept);
        } else {
            let rb = block - half_blocks;
            store_cluster(device, remote, 2 * rb, 0, &kept);
            store_cluster(device, remote, 2 * rb + 1, 1, &kept);
        }
    }
}

impl<D: MaterializableScalar, I: AxisName, O: AxisName, R: AxisName, Chips: M>
    Sink<D, I, O, R, Chips> for HbmTensor<D, Chips, m![R, O]>
{
    type Order = Rows<I, O, R>;

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<D, I, O, R, Chips, Self::Order>,
        at: (usize, usize),
    ) {
        store_rows_view::<D, I, O, R, Chips, _>(self, device, kept.view(), at);
    }
}

#[derive(Clone, Debug)]
pub(super) struct HalfPasses<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for HalfPasses<I, O, R> {
    const NAME: Ident = Ident::new("RowHalfPasses");
    const SIZE: usize = {
        let half = Passes::<I, O, R>::SIZE / 2;
        if half == 0 { 1 } else { half }
    };
}

#[derive(Clone, Debug)]
struct SubWidth<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for SubWidth<I, O, R> {
    const NAME: Ident = Ident::new("RowSubWidth");
    const SIZE: usize = (O::SIZE / 2) / HalfPasses::<I, O, R>::SIZE;
}

impl<D: MaterializableScalar, I: AxisName, O: AxisName, R: AxisName, Chips: M>
    Sink<D, I, O, R, Chips> for RowDm<D, R, O, Chips>
{
    type Order = Rows<I, O, R>;

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<D, I, O, R, Chips, Self::Order>,
        (_block, pass): (usize, usize),
    ) {
        const {
            assert!(<Bs<R> as M>::SIZE == 1, "RowDm holds a single row block");
            assert!(
                Passes::<I, O, R>::SIZE == 1
                    || (Passes::<I, O, R>::SIZE.is_multiple_of(2)
                        && SubWidth::<I, O, R>::SIZE == PassOutputs::<I, O, R>::SIZE)
            );
        };
        if const { Passes::<I, O, R>::SIZE == 1 } {
            // SAFETY: single block `R == B<R>` and single pass `Np == O`.
            let target = unsafe {
                self.view_mut().reshape::<
                    Chips,
                    Cluster<R>,
                    m![{ B<R> } % ({ Hr<R> }), O / (O / 2)],
                    m![O % (O / 2)],
                >()
            };
            kept.view().to_dm_view(&mut device.tdma, target);
        } else {
            let half_passes = HalfPasses::<I, O, R>::SIZE;
            let half = pass / half_passes;
            let sub = pass % half_passes;
            // SAFETY: single block `R == B<R>`; each half holds `HalfPasses` contiguous pass tiles.
            let target = unsafe {
                self.view_mut().reshape::<
                    Chips,
                    Cluster<R>,
                    m![{ B<R> } % ({ Hr<R> }), O / (O / 2)],
                    m![O % (O / 2)],
                >()
            }
            .slice_tile::<m![O / (O / 2)], 1, m![
                { B<R> } % ({ Hr<R> }),
                O / (O / 2) = 1 #{!} 2
            ]>(half)
            .tile::<m![O % (O / 2) / ({ Symbol<SubWidth<I, O, R>> })], 1, m![
                O % (O / 2) / ({ Symbol<SubWidth<I, O, R>> }) = 1 #{!} ({ Symbol<HalfPasses<I, O, R>> }),
                O % ({ Symbol<SubWidth<I, O, R>> })
            ]>(sub);
            kept.view().to_dm_view(&mut device.tdma, target);
        }
    }
}

impl<D, I, O, R, Chips, H> Sink<D, I, O, R, Chips>
    for HbmTensor<D, Chips, m![O / ({ Symbol<H> }), R, O % ({ Symbol<H> })]>
where
    D: MaterializableScalar,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    H: AxisName,
{
    type Order = Heads<I, O, R, H>;

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<D, I, O, R, Chips, Self::Order>,
        (block, pass): (usize, usize),
    ) {
        // SAFETY: within each head, the blocks split the rows in order, and a pass computes whole
        // heads.
        let blocked = unsafe {
            self.view_mut().reshape::<Chips, m![
                O / ({ Np<I, O, R> }),
                O % ({ Np<I, O, R> }) / ({ Symbol<H> }),
                { Bs<R> },
                { B<R> },
                O % ({ Symbol<H> })
            ]>()
        };
        let tile = blocked
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> }) / ({ Symbol<H> }),
                { Bs<R> },
                { B<R> },
                O % ({ Symbol<H> })
            ]>(pass)
            .tile::<m![{ Bs<R> }], 1, m![
                O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> }) / ({ Symbol<H> }),
                { Bs<R> } = 1 #{!} ({ Bs<R> }),
                { B<R> },
                O % ({ Symbol<H> })
            ]>(block);
        kept.view().to_hbm_view(&mut device.tdma, tile);
    }
}

pub(super) fn fill_view<I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M>(
    device: &mut Device,
    landed: DmTensorView<'_, bf16, Chips, Cluster<R>, Slices<I, O, R>, E>,
) -> Register<I, O, R, Chips> {
    device
        .sub
        .begin(landed)
        .fetch::<
            m![{ B<R> } % 8, I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32],
            m![{ B<R> } % 32 / 8, I % 4],
        >()
        .collect::<
            m![{ B<R> } % 8, I % ({ Ks<I, O, R> }) / 4, { B<R> } % ({ Hr<R> }) / 32],
            m![{ B<R> } % 32 / 8, I % 4],
        >()
        .to_trf()
}

/// Power-of-two column slices per row within 256 slices whose contiguous chunk stays a whole
/// [`HBM_UNIT`] burst.
const fn burst_cols(half: usize, width: usize, bytes: usize) -> usize {
    let mut cols = 256 / half;
    while cols > 1 {
        if width.is_multiple_of(cols) && (width / cols * bytes).is_multiple_of(HBM_UNIT) {
            return cols;
        }
        cols /= 2;
    }
    1
}

pub(crate) fn fill<I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M>(
    device: &mut Device,
    landed: &InDm<I, O, R, Chips, E>,
) -> Register<I, O, R, Chips> {
    fill_view::<I, O, R, Chips, E>(device, landed.view())
}

pub(crate) fn forward_gathered_bf16_pair<I: AxisName, O0: AxisName, O1: AxisName, S: AxisName>(
    device: &mut Device,
    rows: &HbmTensor<bf16, m![{ Symbol<crate::tensor::parallel::Shard<2>> }], m![S, I]>,
    w0: &HbmTensor<bf16, m![{ Symbol<crate::tensor::parallel::Shard<2>> }], m![O0, I]>,
    w1: &HbmTensor<bf16, m![{ Symbol<crate::tensor::parallel::Shard<2>> }], m![O1, I]>,
) -> (
    HbmTensor<
        bf16,
        m![{ Symbol<crate::tensor::parallel::Shard<2>> }],
        m![{ Symbol<crate::ops::collective::Pieces<S, 2>> }, I],
    >,
    HbmTensor<
        bf16,
        m![{ Symbol<crate::tensor::parallel::Shard<2>> }],
        m![{ Symbol<crate::ops::collective::Pieces<S, 2>> }, O0],
    >,
    HbmTensor<
        bf16,
        m![{ Symbol<crate::tensor::parallel::Shard<2>> }],
        m![{ Symbol<crate::ops::collective::Pieces<S, 2>> }, O1],
    >,
) {
    type Sh = Symbol<crate::tensor::parallel::Shard<2>>;
    type TwoChips = m![{ Sh }];
    type R<S> = crate::ops::collective::Pieces<S, 2>;
    const {
        assert!(S::SIZE == 128 || S::SIZE == 256);
        assert!(<Hr<R<S>> as M>::SIZE == 128);
        assert!(Passes::<I, O0, R<S>>::SIZE == 1);
        assert!(Passes::<I, O1, R<S>>::SIZE == 1);
        assert!(Chunked::<I, O0, R<S>>::SIZE == Chunked::<I, O1, R<S>>::SIZE);
    }
    let mut full: HbmTensor<bf16, TwoChips, m![{ Symbol<R<S>> }, I]> = HbmTensor::new();
    let mut out0: HbmTensor<bf16, TwoChips, m![{ Symbol<R<S>> }, O0]> = HbmTensor::new();
    let mut out1: HbmTensor<bf16, TwoChips, m![{ Symbol<R<S>> }, O1]> = HbmTensor::new();

    let copy_shard = |device: &mut Device,
                      src: &HbmTensor<bf16, TwoChips, m![S, I]>,
                      dst: &mut HbmTensor<bf16, TwoChips, m![{ Symbol<R<S>> }, I]>,
                      is_remote: bool| {
        let (s0, s1) = if is_remote { (1, 0) } else { (0, 1) };
        let copy_chip = |device: &mut Device,
                         dst: &mut HbmTensor<bf16, TwoChips, m![{ Symbol<R<S>> }, I]>,
                         chip: usize,
                         shard: usize| {
            // SAFETY: `Pieces<S, 2>` splits into `[Shard<2>, S]` in chip order.
            let blocked = unsafe { dst.view_mut().reshape::<TwoChips, m![{ Sh }, S, I]>() };
            let tile = blocked
                .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(chip)
                .tile::<m![{ Sh }], 1, m![{ Sh } = 1 #{!} 2, S, I]>(shard);
            src.view()
                .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(chip)
                .to_hbm_view(&mut device.tdma, tile);
        };
        copy_chip(device, dst, 0, s0);
        copy_chip(device, dst, 1, s1);
    };

    let load_half =
        |device: &mut Device,
         src: &HbmTensor<bf16, TwoChips, m![S, I]>,
         src_half: usize,
         dst_cluster: usize,
         dst: &mut InDm<I, O0, R<S>, TwoChips, Lines<I, O0, R<S>>>| {
            // SAFETY: `S` is a multiple of `128 == Hr<R>`.
            let blocked = unsafe {
                src.view()
                    .reshape::<TwoChips, m![S / 128, { B<R<S>> } % ({ Hr<R<S>> }), I]>()
            };
            let dst_c = dst
                .view_mut()
                .cluster_tile::<Cluster<R<S>>, 1, m![{ B<R<S>> } / ({ Hr<R<S>> }) = 1 #{!} 2]>(
                    dst_cluster,
                );
            blocked
                .tile::<m![S / 128], 1, m![
                    S / 128 = 1 # (S / 128),
                    { B<R<S>> } % ({ Hr<R<S>> }),
                    I
                ]>(src_half)
                .to_dm_view(&mut device.tdma, dst_c);
        };

    let mut in_dm: InDm<I, O0, R<S>, TwoChips, Lines<I, O0, R<S>>> = DmTensor::new();
    let slab0 =
        <HbmTensor<bf16, TwoChips, m![O0, I]> as Slab<I, O0, R<S>, TwoChips>>::slab(w0, device, 0);
    let slab1 =
        <HbmTensor<bf16, TwoChips, m![O1, I]> as Slab<I, O1, R<S>, TwoChips>>::slab(w1, device, 0);
    let mut kept0: Result<bf16, I, O0, R<S>, TwoChips, Rows<I, O0, R<S>>> = DmTensor::new();
    let mut kept1: Result<bf16, I, O1, R<S>, TwoChips, Rows<I, O1, R<S>>> = DmTensor::new();

    if const { S::SIZE == 128 } {
        load_half(device, rows, 0, 0, &mut in_dm);
        let remote = rows.hbm_chip_shuffle(&mut device.tdma, &[1, 0]);
        copy_shard(device, rows, &mut full, false);
        load_half(device, &remote, 0, 1, &mut in_dm);
        copy_shard(device, &remote, &mut full, true);
        let reg0 = fill::<I, O0, R<S>, TwoChips, _>(device, &in_dm);
        <() as Offset<I, O0, R<S>, TwoChips>>::contract::<bf16, Rows<I, O0, R<S>>>(
            device,
            (&slab0, &()),
            &reg0,
            &mut kept0,
        );
        // SAFETY: `O0` and `O1` share identical `parts` (`Chunked`), so `Slices` and `Lines` match.
        let in_dm1: DmTensorView<
            '_,
            bf16,
            TwoChips,
            Cluster<R<S>>,
            Slices<I, O1, R<S>>,
            Lines<I, O1, R<S>>,
        > = unsafe { in_dm.view().reshape() };
        let reg1 = fill_view::<I, O1, R<S>, TwoChips, _>(device, in_dm1);
        store_chip_ordered_clusters::<bf16, I, O0, S, _>(
            &mut out0,
            device,
            kept0.view(),
            0,
            true,
            false,
        );
        <() as Offset<I, O1, R<S>, TwoChips>>::contract::<bf16, Rows<I, O1, R<S>>>(
            device,
            (&slab1, &()),
            &reg1,
            &mut kept1,
        );
        store_chip_ordered_clusters::<bf16, I, O1, S, _>(
            &mut out1,
            device,
            kept1.view(),
            0,
            true,
            false,
        );
        return (full, out0, out1);
    }

    load_half(device, rows, 0, 0, &mut in_dm);
    load_half(device, rows, 1, 1, &mut in_dm);
    let remote = rows.hbm_chip_shuffle(&mut device.tdma, &[1, 0]);
    let reg0_l = fill::<I, O0, R<S>, TwoChips, _>(device, &in_dm);
    <() as Offset<I, O0, R<S>, TwoChips>>::contract::<bf16, Rows<I, O0, R<S>>>(
        device,
        (&slab0, &()),
        &reg0_l,
        &mut kept0,
    );
    // SAFETY: `O0` and `O1` share identical `parts` (`Chunked`), so `Slices` and `Lines` match.
    let in_dm1_l: DmTensorView<
        '_,
        bf16,
        TwoChips,
        Cluster<R<S>>,
        Slices<I, O1, R<S>>,
        Lines<I, O1, R<S>>,
    > = unsafe { in_dm.view().reshape() };
    let reg1_l = fill_view::<I, O1, R<S>, TwoChips, _>(device, in_dm1_l);
    <() as Offset<I, O1, R<S>, TwoChips>>::contract::<bf16, Rows<I, O1, R<S>>>(
        device,
        (&slab1, &()),
        &reg1_l,
        &mut kept1,
    );
    load_half(device, &remote, 0, 0, &mut in_dm);
    load_half(device, &remote, 1, 1, &mut in_dm);
    let reg0_r = fill::<I, O0, R<S>, TwoChips, _>(device, &in_dm);
    let mut kept0_r: Result<bf16, I, O0, R<S>, TwoChips, Rows<I, O0, R<S>>> = DmTensor::new();
    let mut kept1_r: Result<bf16, I, O1, R<S>, TwoChips, Rows<I, O1, R<S>>> = DmTensor::new();
    <() as Offset<I, O0, R<S>, TwoChips>>::contract::<bf16, Rows<I, O0, R<S>>>(
        device,
        (&slab0, &()),
        &reg0_r,
        &mut kept0_r,
    );
    copy_shard(device, rows, &mut full, false);
    store_chip_ordered_clusters::<bf16, I, O0, S, _>(
        &mut out0,
        device,
        kept0.view(),
        0,
        false,
        false,
    );
    // SAFETY: `O0` and `O1` share identical `parts` (`Chunked`), so `Slices` and `Lines` match.
    let in_dm1_r: DmTensorView<
        '_,
        bf16,
        TwoChips,
        Cluster<R<S>>,
        Slices<I, O1, R<S>>,
        Lines<I, O1, R<S>>,
    > = unsafe { in_dm.view().reshape() };
    let reg1_r = fill_view::<I, O1, R<S>, TwoChips, _>(device, in_dm1_r);
    store_chip_ordered_clusters::<bf16, I, O1, S, _>(
        &mut out1,
        device,
        kept1.view(),
        0,
        false,
        false,
    );
    <() as Offset<I, O1, R<S>, TwoChips>>::contract::<bf16, Rows<I, O1, R<S>>>(
        device,
        (&slab1, &()),
        &reg1_r,
        &mut kept1_r,
    );
    copy_shard(device, &remote, &mut full, true);
    store_chip_ordered_clusters::<bf16, I, O0, S, _>(
        &mut out0,
        device,
        kept0_r.view(),
        0,
        false,
        true,
    );
    store_chip_ordered_clusters::<bf16, I, O1, S, _>(
        &mut out1,
        device,
        kept1_r.view(),
        0,
        false,
        true,
    );

    (full, out0, out1)
}

/// Dequantizes K-blocked FP8 [`QuantizedRows`] (or pads [`Small`] BF16 rows) into BF16 HBM rows.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct DequantizeRows;

impl<S: AxisName, Width: AxisName, Chips: M, const K: usize>
    crate::Op<&QuantizedRows<S, Width, K, Chips>> for DequantizeRows
{
    type Output = HbmTensor<bf16, Chips, m![S, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &QuantizedRows<S, Width, K, Chips>,
    ) -> Self::Output {
        #[derive(Clone, Debug)]
        struct DequantRows<const K: usize>;
        impl<const K: usize> AxisName for DequantRows<K> {
            const NAME: Ident = Ident::new("DequantRows");
            const SIZE: usize = K / 4;
        }
        #[derive(Clone, Debug)]
        struct DequantScaleFetch<const K: usize>;
        impl<const K: usize> AxisName for DequantScaleFetch<K> {
            const NAME: Ident = Ident::new("DequantScaleFetch");
            const SIZE: usize = if K / 4 < 8 { K / 4 } else { 8 };
        }
        #[derive(Clone, Debug)]
        struct DequantGroups<const K: usize>;
        impl<const K: usize> AxisName for DequantGroups<K> {
            const NAME: Ident = Ident::new("DequantGroups");
            const SIZE: usize = K;
        }
        type Kc<W, const K: usize> = Symbol<KChunk<W, K>>;
        type Dr<const K: usize> = Symbol<DequantRows<K>>;
        type Df<const K: usize> = Symbol<DequantScaleFetch<K>>;
        type Dg<const K: usize> = Symbol<DequantGroups<K>>;
        const {
            assert!(S::SIZE.is_multiple_of(128));
            assert!(matches!(K, 16 | 32 | 64));
            assert!(Width::SIZE.is_multiple_of(K) && KChunk::<Width, K>::SIZE.is_multiple_of(16));
        }
        let mut out: HbmTensor<bf16, Chips, m![S, Width]> = HbmTensor::new();
        for blk in 0..S::SIZE / 128 {
            let mut c_dm: DmTensor<
                f8e4m3,
                Chips,
                m![S % 128 / 64],
                m![S % 64 / ({ Dr<K> }), Width / ({ Kc<Width, K> })],
                m![S % ({ Dr<K> }), Width % ({ Kc<Width, K> })],
            > = DmTensor::new();
            input
                .codes
                .view()
                .tile::<m![S / 128], 1, m![
                    S / 128 = 1 # (S / 128),
                    Width / ({ Kc<Width, K> }),
                    S % 128,
                    Width % ({ Kc<Width, K> })
                ]>(blk)
                .to_dm_view(&mut device.tdma, c_dm.view_mut());
            let s_raw: DmTensor<
                f32,
                Chips,
                m![S % 128 / 64],
                m![S % 64 / ({ Dr<K> }), { Dg<K> }],
                m![S % ({ Dr<K> })],
            > = input
                .scales
                .view()
                .tile::<m![S / 128], 1, m![S / 128 = 1 # (S / 128), S % 128]>(blk)
                .to_dm(&mut device.tdma);
            // SAFETY: Every K-chunk slice holds identical per-row scales.
            let s_dm: DmTensor<
                f32,
                Chips,
                m![S % 128 / 64],
                m![S % 64 / ({ Dr<K> }), Width / ({ Kc<Width, K> })],
                m![S % ({ Dr<K> })],
            > = unsafe { s_raw.reshape() };
            let s_t: DmTensor<
                f32,
                Chips,
                m![S % 128 / 64],
                m![S % 64 / ({ Dr<K> }), Width / ({ Kc<Width, K> })],
                m![S % ({ Dr<K> }), 1 # 8],
            > = device
                .main
                .begin(s_dm.view())
                .fetch::<m![S % ({ Dr<K> }) / ({ Df<K> })], m![S % ({ Df<K> })]>()
                .collect::<m![S % ({ Dr<K> }) / ({ Df<K> })], m![S % ({ Df<K> }) # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .transpose::<m![S % ({ Dr<K> })], m![1 # 8]>()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let s_vrf: VrfTensor<
                f32,
                Chips,
                m![S % 128 / 64],
                m![S % 64 / ({ Dr<K> }), Width / ({ Kc<Width, K> })],
                m![S % ({ Dr<K> }), 1 # 8],
            > = device
                .sub
                .begin(s_t.view())
                .fetch::<m![S % ({ Dr<K> })], m![1 # 8]>()
                .collect::<m![S % ({ Dr<K> })], m![1 # 8]>()
                .to_vrf();
            let bf_dm: DmTensor<
                bf16,
                Chips,
                m![S % 128 / 64],
                m![S % 64 / ({ Dr<K> }), Width / ({ Kc<Width, K> })],
                m![S % ({ Dr<K> }), Width % ({ Kc<Width, K> })],
            > = device
                .main
                .begin(c_dm.view())
                .fetch::<m![S % ({ Dr<K> }), Width % ({ Kc<Width, K> }) / 16], m![Width % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![S % ({ Dr<K> }), Width % ({ Kc<Width, K> }) / 8], m![Width % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![S % ({ Dr<K> }), Width % ({ Kc<Width, K> }) / 4],
                    m![Width % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &s_vrf)
                .vector_widen_concat::<
                    m![S % ({ Dr<K> }), Width % ({ Kc<Width, K> }) / 8],
                    m![Width % 8],
                >()
                .vector_final()
                .cast::<bf16, m![Width % 8 # 16]>()
                .commit_trim::<m![Width % 8]>()
                .commit();
            bf_dm.view().to_hbm_view(
                &mut device.tdma,
                out.view_mut()
                    .tile::<m![S / 128], 1, m![S / 128 = 1 #{!} (S / 128), S % 128, Width]>(blk),
            );
        }
        out
    }
}

pub(crate) fn forward_small_bf16_pair<
    I: AxisName,
    O0: AxisName,
    O1: AxisName,
    P: AxisName,
    Chips: M,
>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chips, m![P, I]>,
    w0: &HbmTensor<bf16, Chips, m![O0, I]>,
    w1: &HbmTensor<bf16, Chips, m![O1, I]>,
) -> (
    HbmTensor<bf16, Chips, m![P, O0]>,
    HbmTensor<bf16, Chips, m![P, O1]>,
) {
    type SingleCl = m![1 # 2];

    #[derive(Clone, Debug)]
    struct K16<I>(PhantomData<I>);
    impl<I: AxisName> AxisName for K16<I> {
        const NAME: Ident = Ident::new("SmallK16");
        const SIZE: usize = I::SIZE / 16;
    }
    #[derive(Clone, Debug)]
    struct OutSlice16<O>(PhantomData<O>);
    impl<O: AxisName> AxisName for OutSlice16<O> {
        const NAME: Ident = Ident::new("SmallOutSlice16");
        const SIZE: usize = O::SIZE / 16;
    }
    #[derive(Clone, Debug)]
    struct OutKept16<O>(PhantomData<O>);
    impl<O: AxisName> AxisName for OutKept16<O> {
        const NAME: Ident = Ident::new("SmallOutKept16");
        const SIZE: usize = O::SIZE / 32;
    }
    #[derive(Clone, Debug)]
    struct OutQuart<O>(PhantomData<O>);
    impl<O: AxisName> AxisName for OutQuart<O> {
        const NAME: Ident = Ident::new("SmallOutQuart");
        const SIZE: usize = O::SIZE / 4;
    }
    type Kc<I> = Symbol<K16<I>>;
    type Ns<O> = Symbol<OutSlice16<O>>;
    type Nr<O> = Symbol<OutKept16<O>>;
    type Oq<O> = Symbol<OutQuart<O>>;

    const {
        assert!(P::SIZE == 64);
        assert!(I::SIZE.is_multiple_of(16 * 8));
        assert!(P::SIZE * (I::SIZE / 16) * 2 <= crate::specialize::TRF);
        assert!(O0::SIZE.is_multiple_of(16 * 16) && O0::SIZE / 32 <= 16);
        assert!(O1::SIZE.is_multiple_of(16 * 16) && O1::SIZE / 32 <= 16);
    }

    fn contract_small<I: AxisName, O: AxisName, P: AxisName, Chips: M>(
        device: &mut Device,
        weight: &DmTensor<
            bf16,
            Chips,
            SingleCl,
            m![O / ({ Ns<O> }), I / ({ Kc<I> })],
            m![O % ({ Ns<O> }), I % ({ Kc<I> })],
        >,
        register: &TrfTensor<
            bf16,
            Chips,
            SingleCl,
            m![O / ({ Ns<O> }), I / ({ Kc<I> })],
            m![P % 8],
            m![I % ({ Kc<I> }) / 4, P / 32, P % 32 / 8, I % 4],
        >,
    ) -> DmTensor<
        bf16,
        Chips,
        SingleCl,
        m![O / ({ Ns<O> }), O % ({ Ns<O> }) / ({ Nr<O> }), P / 8],
        m![P % 8, O % ({ Nr<O> })],
    > {
        let mut kept: DmTensor<
            bf16,
            Chips,
            SingleCl,
            m![O / ({ Ns<O> }), O % ({ Ns<O> }) / ({ Nr<O> }), P / 8],
            m![P % 8, O % ({ Nr<O> })],
        > = DmTensor::new();
        let sums = device
            .main
            .begin(weight.view())
            .fetch::<m![O % ({ Ns<O> }) / 8, I % ({ Kc<I> }) / 4, O % 8 / 4], m![O % 4, I % 4]>()
            .collect::<m![(O % ({ Ns<O> }) / 8, I % ({ Kc<I> }) / 4), O % 8 / 4], m![O % 4, I % 4]>(
            )
            .contract_outer::<
                m![O % ({ Ns<O> }) / 8, I % ({ Kc<I> }) / 4, P / 8],
                m![O % 8, I % 4],
                _,
                _,
                _,
            >(register)
            .contract_packet::<m![O % 8]>()
            .contract_time::<m![O % ({ Ns<O> }) / 8, P / 8]>()
            .contract_lane::<m![O % ({ Ns<O> }) / 8, P / 8, O % 8], m![P % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_inter_slice_reduce::<
                m![O / ({ Ns<O> }), O % ({ Ns<O> }) / ({ Nr<O> }), P / 8],
                m![O % ({ Nr<O> }) / 8, O % 8],
            >(InterSliceReduceOpF32::Add)
            .vector_final();
        Rounded::tail::<_, _, _, _, m![P % 8], m![O % ({ Nr<O> }) / 4, P % 8], m![O % 4], _, _>(
            sums,
            kept.view_mut(),
        );
        kept
    }

    let in_dm: DmTensor<
        bf16,
        Chips,
        SingleCl,
        m![O0 / ({ Ns<O0> }), I / ({ Kc<I> })],
        m![P, I % ({ Kc<I> })],
    > = input.to_dm(&mut device.tdma);
    let w0_dm: DmTensor<
        bf16,
        Chips,
        SingleCl,
        m![O0 / ({ Ns<O0> }), I / ({ Kc<I> })],
        m![O0 % ({ Ns<O0> }), I % ({ Kc<I> })],
    > = w0.to_dm(&mut device.tdma);
    let reg0: TrfTensor<
        bf16,
        Chips,
        SingleCl,
        m![O0 / ({ Ns<O0> }), I / ({ Kc<I> })],
        m![P % 8],
        m![I % ({ Kc<I> }) / 4, P / 32, P % 32 / 8, I % 4],
    > = device
        .sub
        .begin(in_dm.view())
        .fetch::<m![P % 8, I % ({ Kc<I> }) / 4, P / 32], m![P % 32 / 8, I % 4]>()
        .collect::<m![P % 8, I % ({ Kc<I> }) / 4, P / 32], m![P % 32 / 8, I % 4]>()
        .to_trf();
    let w1_dm: DmTensor<
        bf16,
        Chips,
        SingleCl,
        m![O1 / ({ Ns<O1> }), I / ({ Kc<I> })],
        m![O1 % ({ Ns<O1> }), I % ({ Kc<I> })],
    > = w1.to_dm(&mut device.tdma);
    let kept0 = contract_small::<I, O0, P, Chips>(device, &w0_dm, &reg0);

    // SAFETY: `O0 / Ns<O0> == 16 == O1 / Ns<O1>`, so both share identical slice replicas.
    let in_dm1: DmTensorView<
        '_,
        bf16,
        Chips,
        SingleCl,
        m![O1 / ({ Ns<O1> }), I / ({ Kc<I> })],
        m![P, I % ({ Kc<I> })],
    > = unsafe { in_dm.view().reshape() };
    let reg1: TrfTensor<
        bf16,
        Chips,
        SingleCl,
        m![O1 / ({ Ns<O1> }), I / ({ Kc<I> })],
        m![P % 8],
        m![I % ({ Kc<I> }) / 4, P / 32, P % 32 / 8, I % 4],
    > = device
        .sub
        .begin(in_dm1)
        .fetch::<m![P % 8, I % ({ Kc<I> }) / 4, P / 32], m![P % 32 / 8, I % 4]>()
        .collect::<m![P % 8, I % ({ Kc<I> }) / 4, P / 32], m![P % 32 / 8, I % 4]>()
        .to_trf();

    fn transpose_small<O: AxisName, P: AxisName, Chips: M>(
        device: &mut Device,
        kept: &DmTensor<
            bf16,
            Chips,
            SingleCl,
            m![O / ({ Ns<O> }), O % ({ Ns<O> }) / ({ Nr<O> }), P / 8],
            m![P % 8, O % ({ Nr<O> })],
        >,
    ) -> DmTensor<bf16, Chips, SingleCl, m![O / ({ Oq<O> }), P % 8, P / 8], m![O % ({ Oq<O> })]>
    {
        // SAFETY: `(O / Ns, O % Ns / Nr)` and `(O / Oq, O % Oq / Nr)` both partition `O / Nr = 32`.
        let split: DmTensorView<
            '_,
            bf16,
            Chips,
            SingleCl,
            m![O / ({ Oq<O> }), O % ({ Oq<O> }) / ({ Nr<O> }), P / 8],
            m![P % 8, O % ({ Nr<O> })],
        > = unsafe { kept.view().reshape() };
        device
            .sub
            .begin(split)
            .fetch::<m![P % 8], m![O % ({ Nr<O> }) # 16]>()
            .switch::<m![O / ({ Oq<O> }), P % 8, P / 8], m![O % ({ Oq<O> }) / ({ Nr<O> })]>(
                SwitchConfig::InterTranspose {
                    slice1: 8,
                    slice0: 8,
                    time0: 1,
                },
            )
            .collect::<m![O % ({ Oq<O> }) / ({ Nr<O> })], m![O % ({ Nr<O> }) # 16]>()
            .commit_trim::<m![O % ({ Nr<O> })]>()
            .commit()
    }

    let o0_dm = transpose_small::<O0, P, Chips>(device, &kept0);
    let kept1 = contract_small::<I, O1, P, Chips>(device, &w1_dm, &reg1);
    let o0: HbmTensor<bf16, Chips, m![P, O0]> = o0_dm.to_hbm(&mut device.tdma);
    let o1_dm = transpose_small::<O1, P, Chips>(device, &kept1);
    let o1: HbmTensor<bf16, Chips, m![P, O1]> = o1_dm.to_hbm(&mut device.tdma);
    (o0, o1)
}

pub(crate) fn forward_small_bf16<I: AxisName, O: AxisName, P: AxisName, Chips: M>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chips, m![P, I]>,
    weight: &HbmTensor<bf16, Chips, m![O, I]>,
) -> HbmTensor<bf16, Chips, m![P, O]> {
    type SingleCl = m![1 # 2];

    #[derive(Clone, Debug)]
    struct K16<I>(PhantomData<I>);
    impl<I: AxisName> AxisName for K16<I> {
        const NAME: Ident = Ident::new("SmallBfK16");
        const SIZE: usize = I::SIZE / 16;
    }
    #[derive(Clone, Debug)]
    struct OutSlice16<O>(PhantomData<O>);
    impl<O: AxisName> AxisName for OutSlice16<O> {
        const NAME: Ident = Ident::new("SmallBfOutSlice16");
        const SIZE: usize = O::SIZE / 16;
    }
    #[derive(Clone, Debug)]
    struct OutKept16<O>(PhantomData<O>);
    impl<O: AxisName> AxisName for OutKept16<O> {
        const NAME: Ident = Ident::new("SmallBfOutKept16");
        const SIZE: usize = O::SIZE / 32;
    }
    #[derive(Clone, Debug)]
    struct OutQuart<O>(PhantomData<O>);
    impl<O: AxisName> AxisName for OutQuart<O> {
        const NAME: Ident = Ident::new("SmallBfOutQuart");
        const SIZE: usize = O::SIZE / 4;
    }
    type Kc<I> = Symbol<K16<I>>;
    type Ns<O> = Symbol<OutSlice16<O>>;
    type Nr<O> = Symbol<OutKept16<O>>;
    type Oq<O> = Symbol<OutQuart<O>>;

    const {
        assert!(P::SIZE == 32 || P::SIZE == 64);
        assert!(I::SIZE.is_multiple_of(16 * 8));
        assert!(P::SIZE * (I::SIZE / 16) * 2 <= crate::specialize::TRF);
        assert!(O::SIZE.is_multiple_of(16 * 16) && O::SIZE / 32 <= 16);
    }

    let in_dm: DmTensor<
        bf16,
        Chips,
        SingleCl,
        m![O / ({ Ns<O> }), I / ({ Kc<I> })],
        m![P, I % ({ Kc<I> })],
    > = input.to_dm(&mut device.tdma);
    let w_dm: DmTensor<
        bf16,
        Chips,
        SingleCl,
        m![O / ({ Ns<O> }), I / ({ Kc<I> })],
        m![O % ({ Ns<O> }), I % ({ Kc<I> })],
    > = weight.to_dm(&mut device.tdma);
    let reg: TrfTensor<
        bf16,
        Chips,
        SingleCl,
        m![O / ({ Ns<O> }), I / ({ Kc<I> })],
        m![P % 8],
        m![I % ({ Kc<I> }) / 4, P / 32, P % 32 / 8, I % 4],
    > = device
        .sub
        .begin(in_dm.view())
        .fetch::<m![P % 8, I % ({ Kc<I> }) / 4, P / 32], m![P % 32 / 8, I % 4]>()
        .collect::<m![P % 8, I % ({ Kc<I> }) / 4, P / 32], m![P % 32 / 8, I % 4]>()
        .to_trf();

    let mut kept: DmTensor<
        bf16,
        Chips,
        SingleCl,
        m![O / ({ Ns<O> }), O % ({ Ns<O> }) / ({ Nr<O> }), P / 8 # 8],
        m![P % 8, O % ({ Nr<O> })],
    > = DmTensor::new();
    let sums = device
        .main
        .begin(w_dm.view())
        .fetch::<m![O % ({ Ns<O> }) / 8, I % ({ Kc<I> }) / 4, O % 8 / 4], m![O % 4, I % 4]>()
        .collect::<m![(O % ({ Ns<O> }) / 8, I % ({ Kc<I> }) / 4), O % 8 / 4], m![O % 4, I % 4]>()
        .contract_outer::<
            m![O % ({ Ns<O> }) / 8, I % ({ Kc<I> }) / 4, P / 8],
            m![O % 8, I % 4],
            _,
            _,
            _,
        >(&reg)
        .contract_packet::<m![O % 8]>()
        .contract_time::<m![O % ({ Ns<O> }) / 8, P / 8]>()
        .contract_lane::<m![O % ({ Ns<O> }) / 8, P / 8, O % 8], m![P % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<
            m![O / ({ Ns<O> }), O % ({ Ns<O> }) / ({ Nr<O> }), P / 8 # 8],
            m![O % ({ Nr<O> }) / 8, O % 8],
        >(InterSliceReduceOpF32::Add)
        .vector_final();
    Rounded::tail::<_, _, _, _, m![P % 8], m![O % ({ Nr<O> }) / 4, P % 8], m![O % 4], _, _>(
        sums,
        kept.view_mut(),
    );

    // SAFETY: `(O / Ns, O % Ns / Nr)` and `(O / Oq, O % Oq / Nr)` both partition `O / Nr = 32`.
    let split: DmTensorView<
        '_,
        bf16,
        Chips,
        SingleCl,
        m![O / ({ Oq<O> }), O % ({ Oq<O> }) / ({ Nr<O> }), P / 8 # 8],
        m![P % 8, O % ({ Nr<O> })],
    > = unsafe { kept.view().reshape() };
    let out_dm: DmTensor<
        bf16,
        Chips,
        SingleCl,
        m![O / ({ Oq<O> }), P % 8, P / 8 # 8],
        m![O % ({ Oq<O> })],
    > = device
        .sub
        .begin(split)
        .fetch::<m![P % 8], m![O % ({ Nr<O> }) # 16]>()
        .switch::<m![O / ({ Oq<O> }), P % 8, P / 8 # 8], m![O % ({ Oq<O> }) / ({ Nr<O> })]>(
            SwitchConfig::InterTranspose {
                slice1: 8,
                slice0: 8,
                time0: 1,
            },
        )
        .collect::<m![O % ({ Oq<O> }) / ({ Nr<O> })], m![O % ({ Nr<O> }) # 16]>()
        .commit_trim::<m![O % ({ Nr<O> })]>()
        .commit();
    out_dm.to_hbm(&mut device.tdma)
}

impl<P: AxisName, S: AxisName, Width: AxisName, Chips: M>
    crate::Op<(
        &crate::tensor::live::Small<HbmTensor<bf16, Chips, m![P, Width]>>,
        PhantomData<S>,
    )> for DequantizeRows
{
    type Output = HbmTensor<bf16, Chips, m![S, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, _): (
            &crate::tensor::live::Small<HbmTensor<bf16, Chips, m![P, Width]>>,
            PhantomData<S>,
        ),
    ) -> Self::Output {
        const {
            assert!(S::SIZE >= P::SIZE && S::SIZE.is_multiple_of(P::SIZE));
        }
        let mut out: HbmTensor<bf16, Chips, m![S, Width]> = HbmTensor::new();
        for blk in 0..S::SIZE / P::SIZE {
            // SAFETY: `S` splits into `S / P` blocks of `P` rows; tile 0 holds the live small rows.
            let dst = unsafe { out.view_mut().reshape::<Chips, m![S / P, P, Width]>() }
                .tile::<m![S / P], 1, m![S / P = 1 #{!} (S / P), P, Width]>(blk);
            input.0.view().to_hbm_view(&mut device.tdma, dst);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::algebra::{fits_sram, is_legal_mapping};

    axes![Rows = 256, Input = 2048, Output = 6144];

    /// `RowTileMap` exposes a legal five-level `Mapping` and `Projection` executes on Main/TDMA.
    #[test]
    fn projection_exposes_row_tile_mapping_and_context() {
        type Map = RowTileMap<Input, Output, Rows, m![1]>;
        type Proj = Projection<'static, Input, Output, Rows, m![1], ()>;
        assert!(is_legal_mapping::<Map>());
        assert!(fits_sram::<bf16, Map>());
        assert_eq!(Proj::context(), Context::Main);
        assert_eq!(Proj::transfer(), Transfer::Tdma);
    }
}
