//! K-grouped BF16 and FP8 slabs for the register-resident row contraction.
//!
//! Coefficients use `[O / B, I / K, O % B, I % K]` (BF16) or 8x4 fetch packets (FP8), with `B`
//! dividing a slice's outputs and `K` chosen for the `Tile`-row projection.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::kernel::Rounded;
use super::{
    B, Blocked, Bs, BurstChunk, BurstPeRows, Chunked, Cluster, Fp8CollectOut, Fp8FetchRows,
    Fp8FillBlock, Fp8Register, Fp8Weight, Fp8WeightFetchOut, HBM_UNIT, Half, HalfPasses, Hr, InDm,
    Kept, KeptDm, KeptOutputs, Ks, Lines, Np, Nr, Ns, Offset, PassOutputs, Passes, QuantizedRows,
    Register, Result, Rounding, Rows, Sink, Slab, SliceOutputs, Slices, Source, Weight, fill,
    store_chip_ordered_clusters, store_chip_ordered_rows, store_half_rows, store_half_shard_block,
    store_half_shard_cluster, store_half_shard_rows, store_quarter_shard_rows, store_rows_view,
    tiled,
};
use crate::ops::collective::Pieces;
use crate::ops::swiglu::GateUp;
use crate::ops::vector::{Quantization, Silu as _, Zip as _};
use crate::specialize::contraction::RowConfig;
use crate::tensor::form::grouped::{
    Block, DefaultTile, Layout, PacketBlock, PacketK, PacketOut, Packets,
};
use crate::tensor::parallel::Shard;

type TwoChips = m![{ Symbol<Shard<2>> }];
pub(super) type ScaleDm<I, O, R, Chips> =
    DmTensor<f32, Chips, Cluster<R>, Kept<I, O, R>, m![O % ({ Nr<I, O, R> })]>;
pub(crate) type ActScaleDm<I, O, R, Chips> =
    DmTensor<f32, Chips, Cluster<R>, Kept<I, O, R>, m![{ B<R> } % 8]>;
pub(super) type AllCodedDm<I, O, R, Chips> = DmTensor<
    f8e4m3,
    Chips,
    Cluster<R>,
    Slices<I, O, R>,
    m![{ Bs<R> }, { B<R> } % ({ Hr<R> }), I % ({ Ks<I, O, R> })],
>;
pub(super) type AllActScaleDm<I, O, R, Chips> =
    DmTensor<f32, Chips, Cluster<R>, Kept<I, O, R>, m![{ Bs<R> }, { B<R> } % 8]>;
type WeightScaleVrf<I, O, R, Chips> =
    VrfTensor<f32, Chips, Cluster<R>, Kept<I, O, R>, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>;
type ActScaleVrf<I, O, R, Chips> =
    VrfTensor<f32, Chips, Cluster<R>, Kept<I, O, R>, m![{ B<R> } % 8]>;
pub(crate) type W8A8Operand<I, O, R, Chips, Tile = DefaultTile> = (
    Fp8Register<I, O, R, Chips, Tile>,
    ActScaleDm<I, O, R, Chips>,
);
type Kg<I, O, R> = Symbol<KGroup<I, O, R>>;
type Kb<I, O, R> = Symbol<KBurst<I, O, R>>;

#[derive(Clone, Debug)]
struct KGroup<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for KGroup<I, O, R> {
    const NAME: Ident = Ident::new("RowKGroup");
    const SIZE: usize = {
        let ks = Chunked::<I, O, R>::SIZE;
        let parts = I::SIZE / ks;
        if ks.is_multiple_of(HBM_UNIT) {
            1
        } else if (ks * 2).is_multiple_of(HBM_UNIT) && parts.is_multiple_of(2) {
            2
        } else if (ks * 4).is_multiple_of(HBM_UNIT) && parts.is_multiple_of(4) {
            4
        } else if (ks * 8).is_multiple_of(HBM_UNIT) && parts.is_multiple_of(8) {
            8
        } else {
            1
        }
    };
}

#[derive(Clone, Debug)]
struct KBurst<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for KBurst<I, O, R> {
    const NAME: Ident = Ident::new("RowKBurst");
    const SIZE: usize = Chunked::<I, O, R>::SIZE * KGroup::<I, O, R>::SIZE;
}

#[derive(Clone, Debug)]
struct KGroupRowTile<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for KGroupRowTile<I, O, R> {
    const NAME: Ident = Ident::new("RowKGroupTile");
    const SIZE: usize = {
        let kg = KGroup::<I, O, R>::SIZE;
        if Half::<R>::SIZE.is_multiple_of(kg) {
            Half::<R>::SIZE / kg
        } else {
            Half::<R>::SIZE
        }
    };
}

#[derive(Clone, Debug)]
struct KGroupC0RowTile<I, O, R, const C0: usize>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName, const C0: usize> AxisName
    for KGroupC0RowTile<I, O, R, C0>
{
    const NAME: Ident = Ident::new("RowKGroupC0Tile");
    const SIZE: usize = {
        let kg = KGroup::<I, O, R>::SIZE;
        if C0.is_multiple_of(kg) { C0 / kg } else { C0 }
    };
}
type Pb<I, O, Tile> = Symbol<PacketBlock<I, O, Tile>>;
type Pk<I, O, Tile> = Symbol<PacketK<I, O, Tile>>;
type Po<I, O, Tile> = Symbol<PacketOut<I, O, Tile>>;

#[derive(Clone, Debug)]
pub(crate) struct CopyParts<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for CopyParts<I, O, R> {
    const NAME: Ident = Ident::new("RowCopyParts");
    const SIZE: usize = RowConfig::new(I::SIZE, O::SIZE, R::SIZE).parts;
}

type Cp<I, O, R> = Symbol<CopyParts<I, O, R>>;
type RowQuant<I, O, R> = Quantization<
    m![{ B<R> } % ({ Hr<R> }), I % ({ Ks<I, O, R> }) / 8],
    m![{ B<R> } % ({ Hr<R> }), I % ({ Ks<I, O, R> }) / 4],
    I,
    m![{ B<R> } % ({ Hr<R> })],
    m![O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }), { Cp<I, O, R> }],
    m![{ B<R> } % ({ Hr<R> }) / 4],
    m![{ B<R> } % 4],
>;
type QuantScalesDm<I, O, R, Chips> = DmTensor<
    f32,
    Chips,
    Cluster<R>,
    m![O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }), { Cp<I, O, R> }],
    m![{ B<R> } % ({ Hr<R> })],
>;

/// A packed BF16 tensor borrowed for the duration of a projection.
pub(crate) struct Packed<'a, I: AxisName, O: AxisName, Chips: M, Tile: AxisName = DefaultTile>(
    pub(crate) &'a HbmTensor<bf16, Chips, Layout<I, O, Tile>>,
);

/// Packed FP8 coefficients and per-channel FP32 scales borrowed for a projection.
pub(crate) struct PackedFp8<'a, I: AxisName, O: AxisName, Chips: M, Tile: AxisName = DefaultTile> {
    pub(crate) codes: &'a HbmTensor<f8e4m3, Chips, Packets<I, O, Tile>>,
    pub(crate) scales: &'a HbmTensor<f32, Chips, m![O]>,
}

/// Row-major grouped outputs, staged into whole HBM write units when a slice's output run is
/// shorter than a unit. Ordinary projections retain their existing sink.
pub(crate) struct Output<'a, D: Scalar, Chips: M, R: AxisName, O: AxisName>(
    pub(crate) &'a mut HbmTensor<D, Chips, m![R, O]>,
);

#[derive(Clone, Debug)]
struct Quarter<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for Quarter<I, O, R> {
    const NAME: Ident = Ident::new("SlabQuarter");
    const SIZE: usize = <super::SliceOutputs<I, O, R> as AxisName>::SIZE / 4;
}

type Qs<I, O, R> = Symbol<Quarter<I, O, R>>;

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName> Slab<I, O, R, Chips>
    for Packed<'_, I, O, Chips, Tile>
{
    type Loaded = Weight<I, O, R, Chips>;
    const SLAB_BYTES: usize =
        <SliceOutputs<I, O, R> as AxisName>::SIZE * <Chunked<I, O, R> as AxisName>::SIZE * 2;

    fn slab(&self, device: &mut Device, pass: usize) -> Weight<I, O, R, Chips> {
        const {
            assert!(
                <Chunked<I, O, R> as AxisName>::SIZE == <Chunked<I, O, Tile> as AxisName>::SIZE,
                "the rows' K groups differ from the packed weight's"
            );
            assert!(
                <SliceOutputs<I, O, R> as AxisName>::SIZE
                    .is_multiple_of(<Block<I, O, Tile> as AxisName>::SIZE),
                "the rows' slice outputs are not whole packed blocks"
            );
            assert!(<Np<I, O, R> as M>::SIZE.is_multiple_of(<Block<I, O, Tile> as AxisName>::SIZE));
        };
        self.0
            .view()
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> }) / ({ Symbol<Block<I, O, Tile>> }),
                I / ({ Ks<I, O, Tile> }),
                O % ({ Symbol<Block<I, O, Tile>> }),
                I % ({ Ks<I, O, Tile> })
            ]>(pass)
            .to_dm(&mut device.tdma)
    }

    fn slab_quarter(
        &self,
        device: &mut Device,
        pass: usize,
        quarter: usize,
        dst: &mut Weight<I, O, R, Chips>,
    ) {
        const {
            assert!(
                <Chunked<I, O, R> as AxisName>::SIZE == <Chunked<I, O, Tile> as AxisName>::SIZE,
                "the rows' K groups differ from the packed weight's"
            );
            assert!(
                <SliceOutputs<I, O, R> as AxisName>::SIZE
                    .is_multiple_of(<Block<I, O, Tile> as AxisName>::SIZE),
                "the rows' slice outputs are not whole packed blocks"
            );
            assert!(<Np<I, O, R> as M>::SIZE.is_multiple_of(<Block<I, O, Tile> as AxisName>::SIZE));
        };
        if const {
            <super::Ns<I, O, R> as M>::SIZE
                .is_multiple_of(4 * <Block<I, O, Tile> as AxisName>::SIZE)
        } {
            let src = self
                .0
                .view()
                .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                    O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
                    O % ({ Np<I, O, R> }) / ({ Symbol<Block<I, O, Tile>> }),
                    I / ({ Ks<I, O, Tile> }),
                    O % ({ Symbol<Block<I, O, Tile>> }),
                    I % ({ Ks<I, O, Tile> })
                ]>(pass)
                .tile::<m![O % ({ super::Ns<I, O, R> }) / ({ Qs<I, O, R> })], 1, m![
                    O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
                    O % ({ Np<I, O, R> }) / ({ super::Ns<I, O, R> }),
                    O % ({ super::Ns<I, O, R> }) / ({ Qs<I, O, R> }) = 1 # 4,
                    O % ({ Qs<I, O, R> }) / ({ Symbol<Block<I, O, Tile>> }),
                    I / ({ Ks<I, O, Tile> }),
                    O % ({ Symbol<Block<I, O, Tile>> }),
                    I % ({ Ks<I, O, Tile> })
                ]>(quarter);
            let target = dst
                .view_mut()
                .tile::<m![O % ({ super::Ns<I, O, R> }) / ({ Qs<I, O, R> })], 1, m![
                    O % ({ super::Ns<I, O, R> }) / ({ Qs<I, O, R> }) = 1 #{!} 4,
                    O % ({ Qs<I, O, R> }),
                    I % ({ Ks<I, O, R> })
                ]>(quarter);
            src.to_dm_view(&mut device.tdma, target);
        } else if quarter == 0 {
            *dst = self.slab(device, pass);
        }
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
        let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        let mut second: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        rows.to_dm(device, 0, &mut first);
        let slab = self.slab(device, pass);
        if const { <Bs<R> as M>::SIZE > 1 } {
            rows.to_dm(device, 1, &mut second);
        }
        let offsets = bias.pass(device, pass);
        let (_, (last, block)) = tiled::trips(
            device,
            (rows, |block| block, PhantomData::<Bs<R>>),
            (first, second),
            (),
            |_: &mut Device, _, _: &mut InDm<I, O, R, Chips, SourceOrder>| {},
            |device, register, kept| Bias::contract(device, (&slab, &offsets), register, kept),
            &mut store,
        );
        store(device, &last, block);
    }
}

impl<I: AxisName, O: AxisName, Chips: M, Tile: AxisName> PackedFp8<'_, I, O, Chips, Tile> {
    fn tile_kept_dst<'a, R: AxisName>(
        out: &'a mut KeptDm<bf16, I, O, R, Chips>,
        block: usize,
        pass: usize,
    ) -> DmTensorViewMut<
        'a,
        bf16,
        Chips,
        Cluster<R>,
        Kept<I, O, R>,
        m![
            { Bs<R> } = 1 #{!} ({ Bs<R> }),
            O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
            { B<R> } % 8,
            O % ({ Nr<I, O, R> })
        ],
    > {
        out.view_mut()
            .tile::<m![{ Bs<R> }], 1, m![
                { Bs<R> } = 1 #{!} ({ Bs<R> }),
                O / ({ Np<I, O, R> }),
                { B<R> } % 8,
                O % ({ Nr<I, O, R> })
            ]>(block)
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                { Bs<R> } = 1 #{!} ({ Bs<R> }),
                O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                { B<R> } % 8,
                O % ({ Nr<I, O, R> })
            ]>(pass)
    }

    /// Commits every pass straight into a single DM-resident [`KeptDm`] with zero store DMA.
    pub(crate) fn forward_kept_dm<R: AxisName, S>(
        &self,
        device: &mut Device,
        rows: &S,
    ) -> KeptDm<bf16, I, O, R, Chips>
    where
        S: Source<I, O, R, Chips>,
    {
        const {
            assert!(<Bs<R> as M>::SIZE == 1, "KeptDm holds a single row block");
        }
        let passes = <Passes<I, O, R> as AxisName>::SIZE;
        let mut first: InDm<I, O, R, Chips, S::Order> = DmTensor::new();
        rows.to_dm(device, 0, &mut first);
        let mut output: KeptDm<bf16, I, O, R, Chips> = DmTensor::new();
        if const { PacketK::<I, O, Tile>::SIZE >= 8 } {
            let qscales = row_max_w8a8::<I, O, R, Chips, Tile, _>(device, &first);
            let mut slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
            let operand = finish_w8a8::<I, O, R, Chips, Tile, _>(device, &first, &qscales);
            if const { 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024 } {
                #[unroll]
                for pass in 0..passes - 1 {
                    let dst = Self::tile_kept_dst(&mut output, 0, pass);
                    contract_w8a8_view(device, &slab, (&operand.0, &operand.1), dst);
                    slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
                }
                let dst = Self::tile_kept_dst(&mut output, 0, passes - 1);
                contract_w8a8_view(device, &slab, (&operand.0, &operand.1), dst);
            } else {
                let dst = Self::tile_kept_dst(&mut output, 0, 0);
                contract_w8a8_view(device, &slab, (&operand.0, &operand.1), dst);
                #[unroll]
                for pass in 1..passes {
                    slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass);
                    let dst = Self::tile_kept_dst(&mut output, 0, pass);
                    contract_w8a8_view(device, &slab, (&operand.0, &operand.1), dst);
                }
            }
        } else {
            let mut slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
            let register = fill(device, &first);
            #[unroll]
            for pass in 0..passes - 1 {
                let dst = Self::tile_kept_dst(&mut output, 0, pass);
                contract_w8a16_view(device, &slab, &register, dst);
                slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
            }
            let dst = Self::tile_kept_dst(&mut output, 0, passes - 1);
            contract_w8a16_view(device, &slab, &register, dst);
        }
        output
    }

    pub(crate) fn forward_w8a8_kept_dm<R: AxisName>(
        &self,
        device: &mut Device,
        operand: &W8A8Operand<I, O, R, Chips, Tile>,
    ) -> KeptDm<bf16, I, O, R, Chips> {
        assert!(<Bs<R> as M>::SIZE == 1, "KeptDm holds a single row block");
        const {
            assert!(PacketK::<I, O, Tile>::SIZE >= 8);
            assert!(<Passes<I, O, R> as AxisName>::SIZE == 1);
        }
        let slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
        let mut output: KeptDm<bf16, I, O, R, Chips> = DmTensor::new();
        let dst = Self::tile_kept_dst(&mut output, 0, 0);
        contract_w8a8_view(device, &slab, (&operand.0, &operand.1), dst);
        output
    }

    pub(crate) fn forward_quantized_halves<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        mut on_half_ready: impl FnMut(
            &mut Device,
            usize,
            &HbmTensor<bf16, Chips, m![R, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
        ),
    ) -> (
        HbmTensor<bf16, Chips, m![R, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
        HbmTensor<bf16, Chips, m![R, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
    ) {
        type HalfO<O> = crate::tensor::parallel::Part<O, 2>;
        let mut state = (
            HbmTensor::<bf16, Chips, m![R, { Symbol<HalfO<O>> }]>::new(),
            HbmTensor::<bf16, Chips, m![R, { Symbol<HalfO<O>> }]>::new(),
        );
        self.forward_quantized_halves_with::<R, P, false, _>(
            device,
            rows,
            &mut state,
            |device, (h0, h1), half, kept, at| {
                let dst = if half == 0 { h0 } else { h1 };
                store_half_rows::<bf16, I, O, R, Chips, _>(dst, device, kept, at);
            },
            |device, (h0, h1), half| {
                let buf = if half == 0 { &*h0 } else { &*h1 };
                on_half_ready(device, half, buf);
            },
        );
        state
    }

    pub(crate) fn forward_quantized_halves_split<S: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<Pieces<S, 2>, I, P, Chips>,
        mut on_half_ready: impl FnMut(
            &mut Device,
            usize,
            &HbmTensor<bf16, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
        ),
    ) -> (
        HbmTensor<bf16, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
        HbmTensor<bf16, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
    ) {
        type HalfO<O> = crate::tensor::parallel::Part<O, 2>;
        let mut state = (
            HbmTensor::<bf16, Chips, m![S, { Symbol<HalfO<O>> }]>::new(),
            HbmTensor::<bf16, Chips, m![S, { Symbol<HalfO<O>> }]>::new(),
            HbmTensor::<bf16, Chips, m![S, { Symbol<HalfO<O>> }]>::new(),
            HbmTensor::<bf16, Chips, m![S, { Symbol<HalfO<O>> }]>::new(),
        );
        self.forward_quantized_halves_with::<Pieces<S, 2>, P, false, _>(
            device,
            rows,
            &mut state,
            |device, (l0, r0, l1, r1), half, kept, at| {
                let pair = if half == 0 { (l0, r0) } else { (l1, r1) };
                store_half_shard_rows::<bf16, I, O, S, Chips, _>(pair, device, kept, at);
            },
            |device, (_, r0, _, r1), half| {
                let buf = if half == 0 { &*r0 } else { &*r1 };
                on_half_ready(device, half, buf);
            },
        );
        (state.0, state.2)
    }

    pub(crate) fn forward_quantized_quarters_split<S: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<Pieces<S, 2>, I, P, Chips>,
        mut on_qtr_ready: impl FnMut(
            &mut Device,
            usize,
            &HbmTensor<bf16, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 4>> }]>,
        ),
    ) -> [HbmTensor<bf16, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 4>> }]>; 4] {
        type R<S> = Pieces<S, 2>;
        type QtrO<O> = crate::tensor::parallel::Part<O, 4>;
        const {
            assert!(PacketK::<I, O, Tile>::SIZE >= 8);
            assert!(
                <Bs<R<S>> as M>::SIZE == 1
                    || <Bs<R<S>> as M>::SIZE == 2
                    || <Bs<R<S>> as M>::SIZE == 4
                    || <Bs<R<S>> as M>::SIZE == 8
            );
            assert!(Passes::<I, O, R<S>>::SIZE == 4);
        }
        let mut l0 = HbmTensor::<bf16, Chips, m![S, { Symbol<QtrO<O>> }]>::new();
        let mut r0 = HbmTensor::<bf16, Chips, m![S, { Symbol<QtrO<O>> }]>::new();
        let mut l1 = HbmTensor::<bf16, Chips, m![S, { Symbol<QtrO<O>> }]>::new();
        let mut r1 = HbmTensor::<bf16, Chips, m![S, { Symbol<QtrO<O>> }]>::new();
        let mut l2 = HbmTensor::<bf16, Chips, m![S, { Symbol<QtrO<O>> }]>::new();
        let mut r2 = HbmTensor::<bf16, Chips, m![S, { Symbol<QtrO<O>> }]>::new();
        let mut l3 = HbmTensor::<bf16, Chips, m![S, { Symbol<QtrO<O>> }]>::new();
        let mut r3 = HbmTensor::<bf16, Chips, m![S, { Symbol<QtrO<O>> }]>::new();

        let mut all_coded: AllCodedDm<I, O, R<S>, Chips> = DmTensor::new();
        let mut all_scales: AllActScaleDm<I, O, R<S>, Chips> = DmTensor::new();
        load_quantized_block::<I, O, R<S>, P, Chips, Tile>(
            device,
            rows,
            0,
            &mut all_coded,
            &mut all_scales,
        );
        let fill_blk = |device: &mut Device, coded: &AllCodedDm<I, O, R<S>, Chips>, b: usize| {
            fill_fp8_trf_view::<I, O, R<S>, Chips, Tile, _>(
                device,
                coded.view().tile::<m![{ Bs<R<S>> }], 1, m![
                    { Bs<R<S>> } = 1 # ({ Bs<R<S>> }),
                    { B<R<S>> } % ({ Hr<R<S>> }),
                    I % ({ Ks<I, O, R<S>> })
                ]>(b),
            )
        };
        let scale_blk = |device: &mut Device,
                         scales: &AllActScaleDm<I, O, R<S>, Chips>,
                         b: usize| {
            load_act_scale_vrf_view::<I, O, R<S>, Chips, _>(
                device,
                scales
                    .view()
                    .tile::<m![{ Bs<R<S>> }], 1, m![{ Bs<R<S>> } = 1 # ({ Bs<R<S>> }), { B<R<S>> } % 8]>(b),
            )
        };
        let contract_blk = |device: &mut Device,
                            slab: &(
            Fp8Weight<I, O, R<S>, Chips, Tile>,
            ScaleDm<I, O, R<S>, Chips>,
        ),
                            ws: &WeightScaleVrf<I, O, R<S>, Chips>,
                            all_coded: &AllCodedDm<I, O, R<S>, Chips>,
                            all_scales: &AllActScaleDm<I, O, R<S>, Chips>,
                            b: usize|
         -> Result<bf16, I, O, R<S>, Chips, Rows<I, O, R<S>>> {
            let reg = fill_blk(device, all_coded, b);
            let act = scale_blk(device, all_scales, b);
            let mut out: Result<bf16, I, O, R<S>, Chips, Rows<I, O, R<S>>> = DmTensor::new();
            contract_w8a8_vrf_view(device, &slab.0, ws, &reg, &act, out.view_mut());
            out
        };

        let slab0 = <Self as Slab<I, O, R<S>, Chips>>::slab(self, device, 0);
        if const { <Bs<R<S>> as M>::SIZE == 1 } {
            let reg = fill_blk(device, &all_coded, 0);
            let act = scale_blk(device, &all_scales, 0);
            let ws0 = load_weight_scale_vrf::<I, O, R<S>, Chips>(device, &slab0.1);
            let slab1 = <Self as Slab<I, O, R<S>, Chips>>::slab(self, device, 1);
            let mut k0: Result<bf16, I, O, R<S>, Chips, Rows<I, O, R<S>>> = DmTensor::new();
            contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg, &act, k0.view_mut());
            store_quarter_shard_rows::<bf16, I, O, S, Chips, _>((&mut l0, &mut r0), device, k0, 0);
            on_qtr_ready(device, 0, &r0);
            let ws1 = load_weight_scale_vrf::<I, O, R<S>, Chips>(device, &slab1.1);
            let slab2 = <Self as Slab<I, O, R<S>, Chips>>::slab(self, device, 2);
            let mut k1: Result<bf16, I, O, R<S>, Chips, Rows<I, O, R<S>>> = DmTensor::new();
            contract_w8a8_vrf_view(device, &slab1.0, &ws1, &reg, &act, k1.view_mut());
            store_quarter_shard_rows::<bf16, I, O, S, Chips, _>((&mut l1, &mut r1), device, k1, 0);
            on_qtr_ready(device, 1, &r1);
            let ws2 = load_weight_scale_vrf::<I, O, R<S>, Chips>(device, &slab2.1);
            let slab3 = <Self as Slab<I, O, R<S>, Chips>>::slab(self, device, 3);
            let mut k2: Result<bf16, I, O, R<S>, Chips, Rows<I, O, R<S>>> = DmTensor::new();
            contract_w8a8_vrf_view(device, &slab2.0, &ws2, &reg, &act, k2.view_mut());
            store_quarter_shard_rows::<bf16, I, O, S, Chips, _>((&mut l2, &mut r2), device, k2, 0);
            on_qtr_ready(device, 2, &r2);
            let ws3 = load_weight_scale_vrf::<I, O, R<S>, Chips>(device, &slab3.1);
            let mut k3: Result<bf16, I, O, R<S>, Chips, Rows<I, O, R<S>>> = DmTensor::new();
            contract_w8a8_vrf_view(device, &slab3.0, &ws3, &reg, &act, k3.view_mut());
            store_quarter_shard_rows::<bf16, I, O, S, Chips, _>((&mut l3, &mut r3), device, k3, 0);
            on_qtr_ready(device, 3, &r3);
            return [l0, l1, l2, l3];
        }

        let blocks = <Bs<R<S>> as M>::SIZE;
        let ws0 = load_weight_scale_vrf::<I, O, R<S>, Chips>(device, &slab0.1);
        let mut prev = contract_blk(device, &slab0, &ws0, &all_coded, &all_scales, 0);
        #[unroll]
        for b in 1..blocks {
            load_quantized_block::<I, O, R<S>, P, Chips, Tile>(
                device,
                rows,
                b,
                &mut all_coded,
                &mut all_scales,
            );
            let cur = contract_blk(device, &slab0, &ws0, &all_coded, &all_scales, b);
            store_quarter_shard_rows::<bf16, I, O, S, Chips, _>(
                (&mut l0, &mut r0),
                device,
                prev,
                b - 1,
            );
            prev = cur;
        }
        let slab1 = <Self as Slab<I, O, R<S>, Chips>>::slab(self, device, 1);
        store_quarter_shard_rows::<bf16, I, O, S, Chips, _>(
            (&mut l0, &mut r0),
            device,
            prev,
            blocks - 1,
        );
        on_qtr_ready(device, 0, &r0);

        let run_qtr = |device: &mut Device,
                       slab: &(
            Fp8Weight<I, O, R<S>, Chips, Tile>,
            ScaleDm<I, O, R<S>, Chips>,
        ),
                       dst: (
            &mut HbmTensor<bf16, Chips, m![S, { Symbol<QtrO<O>> }]>,
            &mut HbmTensor<bf16, Chips, m![S, { Symbol<QtrO<O>> }]>,
        ),
                       next_slab: Option<usize>| {
            let ws = load_weight_scale_vrf::<I, O, R<S>, Chips>(device, &slab.1);
            let mut k_prev = contract_blk(device, slab, &ws, &all_coded, &all_scales, 0);
            let loaded_next =
                next_slab.map(|p| <Self as Slab<I, O, R<S>, Chips>>::slab(self, device, p));
            #[unroll]
            for b in 1..blocks {
                let k_cur = contract_blk(device, slab, &ws, &all_coded, &all_scales, b);
                store_quarter_shard_rows::<bf16, I, O, S, Chips, _>(
                    (&mut *dst.0, &mut *dst.1),
                    device,
                    k_prev,
                    b - 1,
                );
                k_prev = k_cur;
            }
            store_quarter_shard_rows::<bf16, I, O, S, Chips, _>(
                (&mut *dst.0, &mut *dst.1),
                device,
                k_prev,
                blocks - 1,
            );
            loaded_next
        };
        let slab2 = run_qtr(device, &slab1, (&mut l1, &mut r1), Some(2)).unwrap();
        on_qtr_ready(device, 1, &r1);
        let slab3 = run_qtr(device, &slab2, (&mut l2, &mut r2), Some(3)).unwrap();
        on_qtr_ready(device, 2, &r2);
        let _ = run_qtr(device, &slab3, (&mut l3, &mut r3), None);
        on_qtr_ready(device, 3, &r3);
        [l0, l1, l2, l3]
    }

    fn forward_quantized_halves_with<
        R: AxisName,
        const P: usize,
        const REMOTE_FIRST: bool,
        State,
    >(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        state: &mut State,
        mut store_half: impl FnMut(
            &mut Device,
            &mut State,
            usize,
            Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
            (usize, usize),
        ),
        mut on_half_ready: impl FnMut(&mut Device, &mut State, usize),
    ) {
        const {
            assert!(PacketK::<I, O, Tile>::SIZE >= 8);
            assert!(<Bs<R> as M>::SIZE == 1 || <Bs<R> as M>::SIZE.is_multiple_of(2));
            assert!(Passes::<I, O, R>::SIZE == 2 || Passes::<I, O, R>::SIZE == 4);
        }
        let blocks = <Bs<R> as M>::SIZE;
        let mut all_coded: AllCodedDm<I, O, R, Chips> = DmTensor::new();
        let mut all_scales: AllActScaleDm<I, O, R, Chips> = DmTensor::new();
        let first_block = if const { REMOTE_FIRST && <Bs<R> as M>::SIZE == 4 } {
            2
        } else {
            0
        };
        load_quantized_block::<I, O, R, P, Chips, Tile>(
            device,
            rows,
            first_block,
            &mut all_coded,
            &mut all_scales,
        );
        let fill_blk = |device: &mut Device, coded: &AllCodedDm<I, O, R, Chips>, b: usize| {
            fill_fp8_trf_view::<I, O, R, Chips, Tile, _>(
                device,
                coded.view().tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 # ({ Bs<R> }),
                    { B<R> } % ({ Hr<R> }),
                    I % ({ Ks<I, O, R> })
                ]>(b),
            )
        };
        let scale_blk = |device: &mut Device, scales: &AllActScaleDm<I, O, R, Chips>, b: usize| {
            load_act_scale_vrf_view::<I, O, R, Chips, _>(
                device,
                scales
                    .view()
                    .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 # ({ Bs<R> }), { B<R> } % 8]>(b),
            )
        };
        let slab0 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);

        if const { <Bs<R> as M>::SIZE == 1 } {
            let register = fill_blk(device, &all_coded, 0);
            let act_scale = scale_blk(device, &all_scales, 0);
            if const { Passes::<I, O, R>::SIZE == 2 } {
                let ws0 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab0.1);
                let slab1 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 1);
                let mut kept0: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
                contract_w8a8_vrf_view(
                    device,
                    &slab0.0,
                    &ws0,
                    &register,
                    &act_scale,
                    kept0.view_mut(),
                );
                store_half(device, state, 0, kept0, (0, 0));
                on_half_ready(device, state, 0);
                let ws1 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab1.1);
                let mut kept1: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
                contract_w8a8_vrf_view(
                    device,
                    &slab1.0,
                    &ws1,
                    &register,
                    &act_scale,
                    kept1.view_mut(),
                );
                store_half(device, state, 1, kept1, (0, 0));
                on_half_ready(device, state, 1);
            } else {
                let ws0 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab0.1);
                let slab1 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 1);
                let mut kept0: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
                contract_w8a8_vrf_view(
                    device,
                    &slab0.0,
                    &ws0,
                    &register,
                    &act_scale,
                    kept0.view_mut(),
                );
                let ws1 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab1.1);
                let slab2 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 2);
                let mut kept1: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
                contract_w8a8_vrf_view(
                    device,
                    &slab1.0,
                    &ws1,
                    &register,
                    &act_scale,
                    kept1.view_mut(),
                );
                let ws2 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab2.1);
                let slab3 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 3);
                let mut kept2: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
                contract_w8a8_vrf_view(
                    device,
                    &slab2.0,
                    &ws2,
                    &register,
                    &act_scale,
                    kept2.view_mut(),
                );
                store_half(device, state, 0, kept0, (0, 0));
                store_half(device, state, 0, kept1, (0, 1));
                on_half_ready(device, state, 0);
                let ws3 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab3.1);
                let mut kept3: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
                contract_w8a8_vrf_view(
                    device,
                    &slab3.0,
                    &ws3,
                    &register,
                    &act_scale,
                    kept3.view_mut(),
                );
                store_half(device, state, 1, kept2, (0, 0));
                store_half(device, state, 1, kept3, (0, 1));
                on_half_ready(device, state, 1);
            }
            return;
        }

        const {
            assert!(
                <Bs<R> as M>::SIZE == 1
                    || <Bs<R> as M>::SIZE == 2
                    || <Bs<R> as M>::SIZE == 4
                    || <Bs<R> as M>::SIZE == 8
            );
        }
        let contract_blk = |device: &mut Device,
                            slab: &(Fp8Weight<I, O, R, Chips, Tile>, ScaleDm<I, O, R, Chips>),
                            ws: &WeightScaleVrf<I, O, R, Chips>,
                            all_coded: &AllCodedDm<I, O, R, Chips>,
                            all_scales: &AllActScaleDm<I, O, R, Chips>,
                            b: usize|
         -> Result<bf16, I, O, R, Chips, Rows<I, O, R>> {
            let reg = fill_blk(device, all_coded, b);
            let act = scale_blk(device, all_scales, b);
            let mut out: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
            contract_w8a8_vrf_view(device, &slab.0, ws, &reg, &act, out.view_mut());
            out
        };

        if const { REMOTE_FIRST && <Bs<R> as M>::SIZE == 4 } {
            let ws0 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab0.1);
            let k0_2 = contract_blk(device, &slab0, &ws0, &all_coded, &all_scales, 2);
            load_quantized_block::<I, O, R, P, Chips, Tile>(
                device,
                rows,
                3,
                &mut all_coded,
                &mut all_scales,
            );
            let k0_3 = contract_blk(device, &slab0, &ws0, &all_coded, &all_scales, 3);
            load_quantized_block::<I, O, R, P, Chips, Tile>(
                device,
                rows,
                0,
                &mut all_coded,
                &mut all_scales,
            );
            store_half(device, state, 0, k0_2, (2, 0));
            load_quantized_block::<I, O, R, P, Chips, Tile>(
                device,
                rows,
                1,
                &mut all_coded,
                &mut all_scales,
            );
            let slab1 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 1);
            store_half(device, state, 0, k0_3, (3, 0));
            if const { Passes::<I, O, R>::SIZE == 2 } {
                on_half_ready(device, state, 0);
                let k0_0 = contract_blk(device, &slab0, &ws0, &all_coded, &all_scales, 0);
                let k0_1 = contract_blk(device, &slab0, &ws0, &all_coded, &all_scales, 1);
                drop(slab0);
                let ws1 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab1.1);
                let k1_2 = contract_blk(device, &slab1, &ws1, &all_coded, &all_scales, 2);
                let k1_3 = contract_blk(device, &slab1, &ws1, &all_coded, &all_scales, 3);
                store_half(device, state, 1, k1_2, (2, 0));
                store_half(device, state, 1, k1_3, (3, 0));
                on_half_ready(device, state, 1);
                let k1_0 = contract_blk(device, &slab1, &ws1, &all_coded, &all_scales, 0);
                let k1_1 = contract_blk(device, &slab1, &ws1, &all_coded, &all_scales, 1);
                drop(slab1);
                store_half(device, state, 0, k0_0, (0, 0));
                store_half(device, state, 0, k0_1, (1, 0));
                store_half(device, state, 1, k1_0, (0, 0));
                store_half(device, state, 1, k1_1, (1, 0));
            } else {
                let k0_0 = contract_blk(device, &slab0, &ws0, &all_coded, &all_scales, 0);
                let k0_1 = contract_blk(device, &slab0, &ws0, &all_coded, &all_scales, 1);
                drop(slab0);
                let slab2 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 2);
                store_half(device, state, 0, k0_0, (0, 0));
                store_half(device, state, 0, k0_1, (1, 0));
                let ws1 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab1.1);
                let k1_2 = contract_blk(device, &slab1, &ws1, &all_coded, &all_scales, 2);
                let k1_3 = contract_blk(device, &slab1, &ws1, &all_coded, &all_scales, 3);
                store_half(device, state, 0, k1_2, (2, 1));
                store_half(device, state, 0, k1_3, (3, 1));
                let k1_0 = contract_blk(device, &slab1, &ws1, &all_coded, &all_scales, 0);
                let k1_1 = contract_blk(device, &slab1, &ws1, &all_coded, &all_scales, 1);
                drop(slab1);
                let slab3 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 3);
                store_half(device, state, 0, k1_0, (0, 1));
                store_half(device, state, 0, k1_1, (1, 1));
                on_half_ready(device, state, 0);
                let ws2 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab2.1);
                let k2_2 = contract_blk(device, &slab2, &ws2, &all_coded, &all_scales, 2);
                let k2_3 = contract_blk(device, &slab2, &ws2, &all_coded, &all_scales, 3);
                let ws3 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab3.1);
                let k3_2 = contract_blk(device, &slab3, &ws3, &all_coded, &all_scales, 2);
                let k3_3 = contract_blk(device, &slab3, &ws3, &all_coded, &all_scales, 3);
                store_half(device, state, 1, k2_2, (2, 0));
                store_half(device, state, 1, k2_3, (3, 0));
                store_half(device, state, 1, k3_2, (2, 1));
                store_half(device, state, 1, k3_3, (3, 1));
                on_half_ready(device, state, 1);
                let k2_0 = contract_blk(device, &slab2, &ws2, &all_coded, &all_scales, 0);
                let k2_1 = contract_blk(device, &slab2, &ws2, &all_coded, &all_scales, 1);
                drop(slab2);
                let k3_0 = contract_blk(device, &slab3, &ws3, &all_coded, &all_scales, 0);
                let k3_1 = contract_blk(device, &slab3, &ws3, &all_coded, &all_scales, 1);
                drop(slab3);
                store_half(device, state, 1, k2_0, (0, 0));
                store_half(device, state, 1, k2_1, (1, 0));
                store_half(device, state, 1, k3_0, (0, 1));
                store_half(device, state, 1, k3_1, (1, 1));
            }
            return;
        }

        let (slab1, tail_p0) = {
            let ws0 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab0.1);
            let mut prev = contract_blk(device, &slab0, &ws0, &all_coded, &all_scales, 0);
            #[unroll]
            for b in 1..blocks - 1 {
                load_quantized_block::<I, O, R, P, Chips, Tile>(
                    device,
                    rows,
                    b,
                    &mut all_coded,
                    &mut all_scales,
                );
                let cur = contract_blk(device, &slab0, &ws0, &all_coded, &all_scales, b);
                store_half(device, state, 0, prev, (b - 1, 0));
                prev = cur;
            }
            load_quantized_block::<I, O, R, P, Chips, Tile>(
                device,
                rows,
                blocks - 1,
                &mut all_coded,
                &mut all_scales,
            );
            let s1 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 1);
            let last = contract_blk(device, &slab0, &ws0, &all_coded, &all_scales, blocks - 1);
            store_half(device, state, 0, prev, (blocks - 2, 0));
            (s1, last)
        };

        if const { Passes::<I, O, R>::SIZE == 2 } {
            store_half(device, state, 0, tail_p0, (blocks - 1, 0));
            on_half_ready(device, state, 0);
            let ws1 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab1.1);
            let mut prev = contract_blk(device, &slab1, &ws1, &all_coded, &all_scales, 0);
            #[unroll]
            for b in 1..blocks {
                let cur = contract_blk(device, &slab1, &ws1, &all_coded, &all_scales, b);
                store_half(device, state, 1, prev, (b - 1, 0));
                prev = cur;
            }
            store_half(device, state, 1, prev, (blocks - 1, 0));
            on_half_ready(device, state, 1);
        } else {
            let ws1 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab1.1);
            let slab2 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 2);
            let mut prev = contract_blk(device, &slab1, &ws1, &all_coded, &all_scales, 0);
            store_half(device, state, 0, tail_p0, (blocks - 1, 0));
            #[unroll]
            for b in 1..blocks - 1 {
                let cur = contract_blk(device, &slab1, &ws1, &all_coded, &all_scales, b);
                store_half(device, state, 0, prev, (b - 1, 1));
                prev = cur;
            }
            let slab3 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 3);
            let last = contract_blk(device, &slab1, &ws1, &all_coded, &all_scales, blocks - 1);
            store_half(device, state, 0, prev, (blocks - 2, 1));
            store_half(device, state, 0, last, (blocks - 1, 1));
            on_half_ready(device, state, 0);
            let ws2 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab2.1);
            let mut prev = contract_blk(device, &slab2, &ws2, &all_coded, &all_scales, 0);
            #[unroll]
            for b in 1..blocks {
                let cur = contract_blk(device, &slab2, &ws2, &all_coded, &all_scales, b);
                store_half(device, state, 1, prev, (b - 1, 0));
                prev = cur;
            }
            store_half(device, state, 1, prev, (blocks - 1, 0));
            let ws3 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab3.1);
            let mut prev = contract_blk(device, &slab3, &ws3, &all_coded, &all_scales, 0);
            #[unroll]
            for b in 1..blocks {
                let cur = contract_blk(device, &slab3, &ws3, &all_coded, &all_scales, b);
                store_half(device, state, 1, prev, (b - 1, 1));
                prev = cur;
            }
            store_half(device, state, 1, prev, (blocks - 1, 1));
            on_half_ready(device, state, 1);
        }
    }

    pub(crate) fn forward_quantized_kept_dm_single<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
    ) -> KeptDm<bf16, I, O, R, Chips> {
        const {
            assert!(PacketK::<I, O, Tile>::SIZE >= 8);
        }
        let passes = <Passes<I, O, R> as AxisName>::SIZE;
        let mut output: KeptDm<bf16, I, O, R, Chips> = DmTensor::new();
        let mut coded: DmTensor<f8e4m3, Chips, Cluster<R>, Slices<I, O, R>, Lines<I, O, R>> =
            DmTensor::new();
        let mut row_scales: ActScaleDm<I, O, R, Chips> = DmTensor::new();
        load_quantized_dm::<I, O, R, P, Chips, Tile>(device, rows, 0, &mut coded, &mut row_scales);
        let mut slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
        let register = fill_fp8_trf::<I, O, R, Chips, Tile>(device, &coded);
        let act_scale = load_act_scale_vrf::<I, O, R, Chips>(device, &row_scales);
        if const { 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024 } {
            #[unroll]
            for pass in 0..passes - 1 {
                let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                let next = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
                let dst = Self::tile_kept_dst(&mut output, 0, pass);
                contract_w8a8_vrf_view(device, &slab.0, &ws, &register, &act_scale, dst);
                slab = next;
            }
            let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
            let dst = Self::tile_kept_dst(&mut output, 0, passes - 1);
            contract_w8a8_vrf_view(device, &slab.0, &ws, &register, &act_scale, dst);
        } else {
            #[unroll]
            for pass in 0..passes {
                if pass > 0 {
                    slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass);
                }
                let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                let dst = Self::tile_kept_dst(&mut output, 0, pass);
                contract_w8a8_vrf_view(device, &slab.0, &ws, &register, &act_scale, dst);
            }
        }
        output
    }

    pub(crate) fn forward_quantized_kept_dm<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
    ) -> KeptDm<bf16, I, O, R, Chips> {
        self.forward_quantized_kept_dm_blocks(device, rows, None)
    }

    pub(crate) fn forward_quantized_kept_dm_live<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        count: &crate::tensor::scalar::Value<Chips>,
    ) -> KeptDm<bf16, I, O, R, Chips> {
        let raw_live = count.extent::<m![R]>();
        let blk = <super::RowBlock<R> as AxisName>::SIZE;
        let live_blocks = if raw_live == 0 {
            1
        } else {
            (raw_live + blk - 1) / blk
        };
        self.forward_quantized_kept_dm_blocks(device, rows, Some(live_blocks))
    }

    fn forward_quantized_kept_dm_blocks<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        live_blocks: Option<usize>,
    ) -> KeptDm<bf16, I, O, R, Chips> {
        const {
            assert!(PacketK::<I, O, Tile>::SIZE >= 8);
            assert!(<Bs<R> as M>::SIZE == 1 || <Bs<R> as M>::SIZE.is_multiple_of(2));
        }
        let passes = <Passes<I, O, R> as AxisName>::SIZE;
        let blocks = <Bs<R> as M>::SIZE;
        let mut output: KeptDm<bf16, I, O, R, Chips> = DmTensor::new();
        let mut all_coded: AllCodedDm<I, O, R, Chips> = DmTensor::new();
        let mut all_scales: AllActScaleDm<I, O, R, Chips> = DmTensor::new();
        load_quantized_block::<I, O, R, P, Chips, Tile>(
            device,
            rows,
            0,
            &mut all_coded,
            &mut all_scales,
        );
        let fill_blk = |device: &mut Device, coded: &AllCodedDm<I, O, R, Chips>, b: usize| {
            fill_fp8_trf_view::<I, O, R, Chips, Tile, _>(
                device,
                coded.view().tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 # ({ Bs<R> }),
                    { B<R> } % ({ Hr<R> }),
                    I % ({ Ks<I, O, R> })
                ]>(b),
            )
        };
        let scale_blk = |device: &mut Device, scales: &AllActScaleDm<I, O, R, Chips>, b: usize| {
            load_act_scale_vrf_view::<I, O, R, Chips, _>(
                device,
                scales
                    .view()
                    .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 # ({ Bs<R> }), { B<R> } % 8]>(b),
            )
        };
        let mut slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
        let active = live_blocks.unwrap_or(blocks);
        if const { <Bs<R> as M>::SIZE == 1 } {
            let register = fill_blk(device, &all_coded, 0);
            let act_scale = scale_blk(device, &all_scales, 0);
            if const { 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024 } {
                #[unroll]
                for pass in 0..passes - 1 {
                    let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                    let next = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
                    let dst = Self::tile_kept_dst(&mut output, 0, pass);
                    contract_w8a8_vrf_view(device, &slab.0, &ws, &register, &act_scale, dst);
                    slab = next;
                }
                let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                let dst = Self::tile_kept_dst(&mut output, 0, passes - 1);
                contract_w8a8_vrf_view(device, &slab.0, &ws, &register, &act_scale, dst);
            } else {
                #[unroll]
                for pass in 0..passes {
                    if pass > 0 {
                        slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass);
                    }
                    let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                    let dst = Self::tile_kept_dst(&mut output, 0, pass);
                    contract_w8a8_vrf_view(device, &slab.0, &ws, &register, &act_scale, dst);
                }
            }
            return output;
        }
        if active <= 1 {
            let register = fill_blk(device, &all_coded, 0);
            let act_scale = scale_blk(device, &all_scales, 0);
            if const { 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024 } {
                #[unroll]
                for pass in 0..passes - 1 {
                    let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                    let next = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
                    let dst = Self::tile_kept_dst(&mut output, 0, pass);
                    contract_w8a8_vrf_view(device, &slab.0, &ws, &register, &act_scale, dst);
                    slab = next;
                }
                let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                let dst = Self::tile_kept_dst(&mut output, 0, passes - 1);
                contract_w8a8_vrf_view(device, &slab.0, &ws, &register, &act_scale, dst);
            } else {
                #[unroll]
                for pass in 0..passes {
                    if pass > 0 {
                        slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass);
                    }
                    let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                    let dst = Self::tile_kept_dst(&mut output, 0, pass);
                    contract_w8a8_vrf_view(device, &slab.0, &ws, &register, &act_scale, dst);
                }
            }
        } else {
            {
                let ws0 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                let mut reg_cur = fill_blk(device, &all_coded, 0);
                let mut act_cur = scale_blk(device, &all_scales, 0);
                #[unroll]
                for b in 0..blocks - 1 {
                    load_quantized_block::<I, O, R, P, Chips, Tile>(
                        device,
                        rows,
                        b + 1,
                        &mut all_coded,
                        &mut all_scales,
                    );
                    let dst = Self::tile_kept_dst(&mut output, b, 0);
                    contract_w8a8_vrf_view(device, &slab.0, &ws0, &reg_cur, &act_cur, dst);
                    reg_cur = fill_blk(device, &all_coded, b + 1);
                    act_cur = scale_blk(device, &all_scales, b + 1);
                }
                let dst = Self::tile_kept_dst(&mut output, blocks - 1, 0);
                contract_w8a8_vrf_view(device, &slab.0, &ws0, &reg_cur, &act_cur, dst);
                if const { <Passes<I, O, R> as AxisName>::SIZE >= 2 } {
                    slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 1);
                }
            }
            if const { <Passes<I, O, R> as AxisName>::SIZE > 1 } {
                if const { 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024 } {
                    #[unroll]
                    for pass in 1..passes - 1 {
                        let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                        let next_slab =
                            <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
                        #[unroll]
                        for b in 0..blocks {
                            let reg = fill_blk(device, &all_coded, b);
                            let act = scale_blk(device, &all_scales, b);
                            let dst = Self::tile_kept_dst(&mut output, b, pass);
                            contract_w8a8_vrf_view(device, &slab.0, &ws, &reg, &act, dst);
                        }
                        slab = next_slab;
                    }
                    let last = passes - 1;
                    let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                    #[unroll]
                    for b in 0..blocks {
                        let reg = fill_blk(device, &all_coded, b);
                        let act = scale_blk(device, &all_scales, b);
                        let dst = Self::tile_kept_dst(&mut output, b, last);
                        contract_w8a8_vrf_view(device, &slab.0, &ws, &reg, &act, dst);
                    }
                } else {
                    #[unroll]
                    for pass in 1..passes {
                        if pass > 1 {
                            slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass);
                        }
                        let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                        #[unroll]
                        for b in 0..blocks {
                            let reg = fill_blk(device, &all_coded, b);
                            let act = scale_blk(device, &all_scales, b);
                            let dst = Self::tile_kept_dst(&mut output, b, pass);
                            contract_w8a8_vrf_view(device, &slab.0, &ws, &reg, &act, dst);
                        }
                    }
                }
            }
        }
        output
    }

    pub(crate) fn forward_quantized_live<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        count: &crate::tensor::scalar::Value<Chips>,
        output: &mut HbmTensor<bf16, Chips, m![R, O]>,
    ) {
        const {
            assert!(PacketK::<I, O, Tile>::SIZE >= 8);
        }
        let raw_live = count.extent::<m![R]>();
        if const {
            <Passes<I, O, R> as AxisName>::SIZE.is_multiple_of(2)
                && PacketK::<I, O, Tile>::SIZE >= 8
                && Half::<R>::SIZE == 128
                && <Bs<R> as M>::SIZE >= 2
        } {
            if raw_live <= 8 {
                self.forward_quantized_paired_c0::<R, P, 8>(device, rows, output);
            } else if raw_live <= 32 {
                self.forward_quantized_paired_c0::<R, P, 32>(device, rows, output);
            } else if raw_live <= 64 {
                self.forward_quantized_paired_c0::<R, P, 64>(device, rows, output);
            } else if raw_live <= 128 {
                self.forward_quantized_paired_c0::<R, P, 128>(device, rows, output);
            } else {
                self.forward_quantized_live_blocks(device, rows, raw_live, output);
            }
        } else {
            self.forward_quantized_live_blocks(device, rows, raw_live, output);
        }
    }

    fn forward_quantized_live_blocks<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        raw_live: usize,
        output: &mut HbmTensor<bf16, Chips, m![R, O]>,
    ) {
        let blk = <super::RowBlock<R> as AxisName>::SIZE;
        let live_blocks = if raw_live == 0 {
            1
        } else {
            (raw_live + blk - 1) / blk
        };
        let passes = <Passes<I, O, R> as AxisName>::SIZE;
        let blocks = <Bs<R> as M>::SIZE;
        let mut sink = Output(output);
        if const { <Bs<R> as M>::SIZE == 1 } {
            self.forward_quantized(device, rows, output);
            return;
        }
        if live_blocks <= 1 {
            let mut coded: DmTensor<f8e4m3, Chips, Cluster<R>, Slices<I, O, R>, Lines<I, O, R>> =
                DmTensor::new();
            let mut row_scales: ActScaleDm<I, O, R, Chips> = DmTensor::new();
            load_quantized_dm::<I, O, R, P, Chips, Tile>(
                device,
                rows,
                0,
                &mut coded,
                &mut row_scales,
            );
            let mut slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
            let register = fill_fp8_trf::<I, O, R, Chips, Tile>(device, &coded);
            let act_scale = load_act_scale_vrf::<I, O, R, Chips>(device, &row_scales);
            let mut kept: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
            let mut held: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
            if const { <Passes<I, O, R> as AxisName>::SIZE == 1 } {
                let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                contract_w8a8_vrf_view(
                    device,
                    &slab.0,
                    &ws,
                    &register,
                    &act_scale,
                    kept.view_mut(),
                );
                sink.store(device, &kept, (0, 0));
            } else if const { 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024 } {
                let ws0 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                let next = <Self as Slab<I, O, R, Chips>>::slab(self, device, 1);
                contract_w8a8_vrf_view(
                    device,
                    &slab.0,
                    &ws0,
                    &register,
                    &act_scale,
                    kept.view_mut(),
                );
                slab = next;
                #[unroll]
                for pass in 1..passes - 1 {
                    let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                    let next = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
                    if pass % 2 == 1 {
                        contract_w8a8_vrf_view(
                            device,
                            &slab.0,
                            &ws,
                            &register,
                            &act_scale,
                            held.view_mut(),
                        );
                        sink.store(device, &kept, (0, pass - 1));
                    } else {
                        contract_w8a8_vrf_view(
                            device,
                            &slab.0,
                            &ws,
                            &register,
                            &act_scale,
                            kept.view_mut(),
                        );
                        sink.store(device, &held, (0, pass - 1));
                    }
                    slab = next;
                }
                let last = passes - 1;
                let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                if const { <Passes<I, O, R> as AxisName>::SIZE % 2 == 0 } {
                    contract_w8a8_vrf_view(
                        device,
                        &slab.0,
                        &ws,
                        &register,
                        &act_scale,
                        held.view_mut(),
                    );
                    sink.store(device, &kept, (0, last - 1));
                    sink.store(device, &held, (0, last));
                } else {
                    contract_w8a8_vrf_view(
                        device,
                        &slab.0,
                        &ws,
                        &register,
                        &act_scale,
                        kept.view_mut(),
                    );
                    sink.store(device, &held, (0, last - 1));
                    sink.store(device, &kept, (0, last));
                }
            } else {
                #[unroll]
                for pass in 0..passes {
                    if pass > 0 {
                        slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass);
                    }
                    let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                    contract_w8a8_vrf_view(
                        device,
                        &slab.0,
                        &ws,
                        &register,
                        &act_scale,
                        kept.view_mut(),
                    );
                    sink.store(device, &kept, (0, pass));
                }
            }
            return;
        }
        if live_blocks == blocks {
            self.forward_quantized(device, rows, output);
            return;
        }
        let mut all_coded: AllCodedDm<I, O, R, Chips> = DmTensor::new();
        let mut all_scales: AllActScaleDm<I, O, R, Chips> = DmTensor::new();
        load_quantized_block::<I, O, R, P, Chips, Tile>(
            device,
            rows,
            0,
            &mut all_coded,
            &mut all_scales,
        );
        let fill_blk = |device: &mut Device, coded: &AllCodedDm<I, O, R, Chips>, b: usize| {
            fill_fp8_trf_view::<I, O, R, Chips, Tile, _>(
                device,
                coded.view().tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 # ({ Bs<R> }),
                    { B<R> } % ({ Hr<R> }),
                    I % ({ Ks<I, O, R> })
                ]>(b),
            )
        };
        let scale_blk = |device: &mut Device, scales: &AllActScaleDm<I, O, R, Chips>, b: usize| {
            load_act_scale_vrf_view::<I, O, R, Chips, _>(
                device,
                scales
                    .view()
                    .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 # ({ Bs<R> }), { B<R> } % 8]>(b),
            )
        };
        let mut kept: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
        let mut slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
        {
            let ws0 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
            for b in 0..live_blocks {
                load_quantized_block::<I, O, R, P, Chips, Tile>(
                    device,
                    rows,
                    b,
                    &mut all_coded,
                    &mut all_scales,
                );
                let reg = fill_blk(device, &all_coded, b);
                let act = scale_blk(device, &all_scales, b);
                contract_w8a8_vrf_view(device, &slab.0, &ws0, &reg, &act, kept.view_mut());
                sink.store(device, &kept, (b, 0));
            }
        }
        #[unroll]
        for pass in 1..passes {
            slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass);
            let ws = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
            for b in 0..live_blocks {
                let reg = fill_blk(device, &all_coded, b);
                let act = scale_blk(device, &all_scales, b);
                contract_w8a8_vrf_view(device, &slab.0, &ws, &reg, &act, kept.view_mut());
                sink.store(device, &kept, (b, pass));
            }
        }
    }

    pub(crate) fn forward_quantized<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        output: &mut HbmTensor<bf16, Chips, m![R, O]>,
    ) {
        const {
            assert!(PacketK::<I, O, Tile>::SIZE >= 8);
            assert!(<Bs<R> as M>::SIZE == 1 || <Bs<R> as M>::SIZE.is_multiple_of(2));
        }
        if const {
            R::SIZE == 256
                && Half::<R>::SIZE == 128
                && Passes::<I, O, R>::SIZE >= 2
                && Passes::<I, O, R>::SIZE.is_multiple_of(2)
                && (P == CopyParts::<I, O, R>::SIZE
                    || P * 2 == CopyParts::<I, O, R>::SIZE
                    || P == 1)
                && <Chunked<I, O, R> as AxisName>::SIZE == <Chunked<I, O, Tile> as AxisName>::SIZE
                && <SliceOutputs<I, O, R> as AxisName>::SIZE
                    .is_multiple_of(<PacketBlock<I, O, Tile> as AxisName>::SIZE)
                && <Np<I, O, R> as M>::SIZE
                    .is_multiple_of(<PacketBlock<I, O, Tile> as AxisName>::SIZE)
                && 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024
        } {
            self.forward_paired_256(device, rows, output);
            return;
        }
        let passes = <Passes<I, O, R> as AxisName>::SIZE;
        let blocks = <Bs<R> as M>::SIZE;
        let mut all_coded: AllCodedDm<I, O, R, Chips> = DmTensor::new();
        let mut all_scales: AllActScaleDm<I, O, R, Chips> = DmTensor::new();
        load_quantized_block::<I, O, R, P, Chips, Tile>(
            device,
            rows,
            0,
            &mut all_coded,
            &mut all_scales,
        );
        let fill_blk = |device: &mut Device, coded: &AllCodedDm<I, O, R, Chips>, b: usize| {
            fill_fp8_trf_view::<I, O, R, Chips, Tile, _>(
                device,
                coded.view().tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 # ({ Bs<R> }),
                    { B<R> } % ({ Hr<R> }),
                    I % ({ Ks<I, O, R> })
                ]>(b),
            )
        };
        let scale_blk = |device: &mut Device, scales: &AllActScaleDm<I, O, R, Chips>, b: usize| {
            load_act_scale_vrf_view::<I, O, R, Chips, _>(
                device,
                scales
                    .view()
                    .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 # ({ Bs<R> }), { B<R> } % 8]>(b),
            )
        };
        let mut slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
        if const { <Bs<R> as M>::SIZE == 1 } {
            let register = fill_blk(device, &all_coded, 0);
            let act_scale = scale_blk(device, &all_scales, 0);
            let defer_stores = const {
                <Passes<I, O, R> as AxisName>::SIZE >= 2
                    && 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024
                    && <Passes<I, O, R> as AxisName>::SIZE
                        * 8
                        * <KeptOutputs<I, O, R> as AxisName>::SIZE
                        * 2
                        <= 16 * 1024
            };
            if defer_stores {
                let mut kept_all: KeptDm<bf16, I, O, R, Chips> = DmTensor::new();
                #[unroll]
                for pass in 0..passes - 1 {
                    let weight_scale = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                    let next_slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
                    let dst = Self::tile_kept_dst(&mut kept_all, 0, pass);
                    contract_w8a8_vrf_view(
                        device,
                        &slab.0,
                        &weight_scale,
                        &register,
                        &act_scale,
                        dst,
                    );
                    slab = next_slab;
                }
                let weight_scale = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                let mut last_kept: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
                contract_w8a8_vrf_view(
                    device,
                    &slab.0,
                    &weight_scale,
                    &register,
                    &act_scale,
                    last_kept.view_mut(),
                );
                #[unroll]
                for pass in 0..passes - 1 {
                    let src = kept_all
                        .view()
                        .tile::<m![{ Bs<R> }], 1, m![
                            { Bs<R> } = 1 # ({ Bs<R> }),
                            O / ({ Np<I, O, R> }),
                            { B<R> } % 8,
                            O % ({ Nr<I, O, R> })
                        ]>(0)
                        .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                            { Bs<R> } = 1 # ({ Bs<R> }),
                            O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
                            { B<R> } % 8,
                            O % ({ Nr<I, O, R> })
                        ]>(pass);
                    store_rows_view::<bf16, I, O, R, Chips, _>(output, device, src, (0, pass));
                }
                store_rows_view::<bf16, I, O, R, Chips, _>(
                    output,
                    device,
                    last_kept.view(),
                    (0, passes - 1),
                );
            } else {
                let mut sink = Output(output);
                let mut kept: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
                #[unroll]
                for pass in 0..passes {
                    if pass > 0 {
                        slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass);
                    }
                    let weight_scale = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                    contract_w8a8_vrf_view(
                        device,
                        &slab.0,
                        &weight_scale,
                        &register,
                        &act_scale,
                        kept.view_mut(),
                    );
                    sink.store(device, &kept, (0, pass));
                }
            }
            return;
        }
        let mut sink = Output(output);
        let mut kept: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
        let mut held: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
        // Pass 0 streams blocks 1..blocks into DM behind Main so passes 1..passes reuse DM.
        {
            let weight_scale = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
            let reg_0 = fill_blk(device, &all_coded, 0);
            let act_0 = scale_blk(device, &all_scales, 0);
            contract_w8a8_vrf_view(
                device,
                &slab.0,
                &weight_scale,
                &reg_0,
                &act_0,
                kept.view_mut(),
            );
            load_quantized_block::<I, O, R, P, Chips, Tile>(
                device,
                rows,
                1,
                &mut all_coded,
                &mut all_scales,
            );
            let reg_1 = fill_blk(device, &all_coded, 1);
            let act_1 = scale_blk(device, &all_scales, 1);
            contract_w8a8_vrf_view(
                device,
                &slab.0,
                &weight_scale,
                &reg_1,
                &act_1,
                held.view_mut(),
            );
            sink.store(device, &kept, (0, 0));
            #[unroll]
            for pair in 1..blocks / 2 {
                let even = 2 * pair;
                load_quantized_block::<I, O, R, P, Chips, Tile>(
                    device,
                    rows,
                    even,
                    &mut all_coded,
                    &mut all_scales,
                );
                let reg_e = fill_blk(device, &all_coded, even);
                let act_e = scale_blk(device, &all_scales, even);
                contract_w8a8_vrf_view(
                    device,
                    &slab.0,
                    &weight_scale,
                    &reg_e,
                    &act_e,
                    kept.view_mut(),
                );
                sink.store(device, &held, (even - 1, 0));
                load_quantized_block::<I, O, R, P, Chips, Tile>(
                    device,
                    rows,
                    even + 1,
                    &mut all_coded,
                    &mut all_scales,
                );
                let reg_o = fill_blk(device, &all_coded, even + 1);
                let act_o = scale_blk(device, &all_scales, even + 1);
                contract_w8a8_vrf_view(
                    device,
                    &slab.0,
                    &weight_scale,
                    &reg_o,
                    &act_o,
                    held.view_mut(),
                );
                sink.store(device, &kept, (even, 0));
            }
            if const { <Passes<I, O, R> as AxisName>::SIZE == 1 } {
                sink.store(device, &held, (blocks - 1, 0));
                return;
            }
            slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 1);
        }
        let run_tail_store =
            |device: &mut Device,
             slab: &(Fp8Weight<I, O, R, Chips, Tile>, ScaleDm<I, O, R, Chips>),
             weight_scale: &WeightScaleVrf<I, O, R, Chips>,
             pass: usize,
             kept: &mut Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
             held: &mut Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
             sink: &mut Output<'_, bf16, Chips, R, O>| {
                #[unroll]
                for pair in 1..blocks / 2 {
                    let even = 2 * pair;
                    let reg_e = fill_blk(device, &all_coded, even);
                    let act_e = scale_blk(device, &all_scales, even);
                    contract_w8a8_vrf_view(
                        device,
                        &slab.0,
                        weight_scale,
                        &reg_e,
                        &act_e,
                        kept.view_mut(),
                    );
                    sink.store(device, held, (even - 1, pass));
                    let reg_o = fill_blk(device, &all_coded, even + 1);
                    let act_o = scale_blk(device, &all_scales, even + 1);
                    contract_w8a8_vrf_view(
                        device,
                        &slab.0,
                        weight_scale,
                        &reg_o,
                        &act_o,
                        held.view_mut(),
                    );
                    sink.store(device, kept, (even, pass));
                }
            };
        if const { 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024 } {
            #[unroll]
            for pass in 1..passes - 1 {
                let weight_scale = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                let reg_0 = fill_blk(device, &all_coded, 0);
                let act_0 = scale_blk(device, &all_scales, 0);
                contract_w8a8_vrf_view(
                    device,
                    &slab.0,
                    &weight_scale,
                    &reg_0,
                    &act_0,
                    kept.view_mut(),
                );
                sink.store(device, &held, (blocks - 1, pass - 1));
                let reg_1 = fill_blk(device, &all_coded, 1);
                let act_1 = scale_blk(device, &all_scales, 1);
                let next_slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
                contract_w8a8_vrf_view(
                    device,
                    &slab.0,
                    &weight_scale,
                    &reg_1,
                    &act_1,
                    held.view_mut(),
                );
                sink.store(device, &kept, (0, pass));
                run_tail_store(
                    device,
                    &slab,
                    &weight_scale,
                    pass,
                    &mut kept,
                    &mut held,
                    &mut sink,
                );
                slab = next_slab;
            }
        } else {
            #[unroll]
            for pass in 1..passes - 1 {
                let weight_scale = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                let reg_0 = fill_blk(device, &all_coded, 0);
                let act_0 = scale_blk(device, &all_scales, 0);
                contract_w8a8_vrf_view(
                    device,
                    &slab.0,
                    &weight_scale,
                    &reg_0,
                    &act_0,
                    kept.view_mut(),
                );
                sink.store(device, &held, (blocks - 1, pass - 1));
                let reg_1 = fill_blk(device, &all_coded, 1);
                let act_1 = scale_blk(device, &all_scales, 1);
                contract_w8a8_vrf_view(
                    device,
                    &slab.0,
                    &weight_scale,
                    &reg_1,
                    &act_1,
                    held.view_mut(),
                );
                sink.store(device, &kept, (0, pass));
                run_tail_store(
                    device,
                    &slab,
                    &weight_scale,
                    pass,
                    &mut kept,
                    &mut held,
                    &mut sink,
                );
                slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
            }
        }
        let last = passes - 1;
        let weight_scale = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
        let reg_0 = fill_blk(device, &all_coded, 0);
        let act_0 = scale_blk(device, &all_scales, 0);
        contract_w8a8_vrf_view(
            device,
            &slab.0,
            &weight_scale,
            &reg_0,
            &act_0,
            kept.view_mut(),
        );
        sink.store(device, &held, (blocks - 1, last - 1));
        let reg_1 = fill_blk(device, &all_coded, 1);
        let act_1 = scale_blk(device, &all_scales, 1);
        contract_w8a8_vrf_view(
            device,
            &slab.0,
            &weight_scale,
            &reg_1,
            &act_1,
            held.view_mut(),
        );
        sink.store(device, &kept, (0, last));
        run_tail_store(
            device,
            &slab,
            &weight_scale,
            last,
            &mut kept,
            &mut held,
            &mut sink,
        );
        sink.store(device, &held, (blocks - 1, last));
    }

    pub(crate) fn slab_c0<R: AxisName, const C0: usize>(
        &self,
        device: &mut Device,
    ) -> C0Slab<I, O, R, Chips, C0, Tile> {
        assert!(<Passes<I, O, R> as AxisName>::SIZE == 1);
        const {
            assert!(
                <Chunked<I, O, R> as AxisName>::SIZE == <Chunked<I, O, Tile> as AxisName>::SIZE
            );
            assert!(PacketK::<I, O, Tile>::SIZE >= 8);
        }
        let codes: C0Fp8Weight<I, O, R, Chips, Tile> = self
            .codes
            .view()
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> }) / ({ Pb<I, O, Tile> }),
                I / ({ Ks<I, O, Tile> }),
                O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                O % ({ Po<I, O, Tile> }),
                I % ({ Pk<I, O, Tile> })
            ]>(0)
            .to_dm(&mut device.tdma);
        let scales: C0ScaleDm<I, O, R, Chips, C0> = self
            .scales
            .view()
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![O % ({ Np<I, O, R> }) # O]>(0)
            .to_dm(&mut device.tdma);
        (codes, scales)
    }

    pub(crate) fn forward_w8a8_c0_kept_dm<R: AxisName, const C0: usize>(
        &self,
        device: &mut Device,
        operand: &C0W8A8Operand<I, O, R, Chips, C0>,
    ) -> C0KeptDm<I, O, R, Chips, C0> {
        let slab = self.slab_c0::<R, C0>(device);
        let mut kept: C0KeptDm<I, O, R, Chips, C0> = DmTensor::new();
        contract_w8a8_c0(device, &slab, operand, &mut kept);
        kept
    }

    pub(crate) fn forward_w8a8_c0_into_kept_dm<R: AxisName, const C0: usize>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![R, I]>,
    ) -> KeptDm<bf16, I, O, R, Chips> {
        let operand = load_w8a8_c0::<I, O, R, Chips, Tile, C0>(device, input);
        let small = self.forward_w8a8_c0_kept_dm::<R, C0>(device, &operand);
        let mut kept: KeptDm<bf16, I, O, R, Chips> = DmTensor::new();
        // SAFETY: Cluster 0's first `C0` rows of `KeptDm` match `C0KeptDm` with `O / Np == 1`.
        let dst = unsafe {
            kept.view_mut().reshape::<Chips, Cluster<R>, m![
                O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }),
                O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }),
                { Symbol<C0Rows<I, O, R, C0>> } / 8 # ({ Symbol<C0RowGroupsPad<R>> })
            ], m![{ Symbol<C0Rows<I, O, R, C0>> } % 8, O % ({ Nr<I, O, R> })]>(
            )
        }
        .cluster_tile::<m![{ B<R> } / ({ Hr<R> })], 1, m![
            { B<R> } / ({ Hr<R> }) = 1 #{!} 2
        ]>(0);
        small.view().to_dm_view(&mut device.tdma, dst);
        kept
    }

    pub(crate) fn store_c0_hbm<R: AxisName, const C0: usize>(
        device: &mut Device,
        kept: &C0KeptDm<I, O, R, Chips, C0>,
    ) -> HbmTensor<bf16, Chips, m![R, O]> {
        type Hbc<I, O, R> = Symbol<BurstChunk<bf16, R, HalfPassOutputs<I, O, R>>>;
        type Hbp<I, O, R> = Symbol<BurstPeRows<bf16, R, HalfPassOutputs<I, O, R>>>;
        let mut output: HbmTensor<bf16, Chips, m![R, O]> = HbmTensor::new();
        // SAFETY: padded outer `R` targets the first `C0` contiguous output rows.
        let dst = unsafe {
            output
                .view_mut()
                .reshape::<Chips, m![{ Symbol<C0Rows<I, O, R, C0>> } # R, O]>()
        };
        if const {
            !(KeptOutputs::<I, O, R>::SIZE * 2).is_multiple_of(HBM_UNIT)
                && (HalfPassOutputs::<I, O, R>::SIZE * 2).is_multiple_of(HBM_UNIT)
        } {
            let mut staged: DmTensor<
                bf16,
                Chips,
                C0Cluster<I, O, R>,
                m![
                    O % ({ Hnp<I, O, R> }) / ({ Hbc<I, O, R> }),
                    { Symbol<C0Rows<I, O, R, C0>> } % ({ Hbp<I, O, R> }),
                    { Symbol<C0Rows<I, O, R, C0>> } / ({ Hbp<I, O, R> }) # 64
                ],
                m![O % ({ Hbc<I, O, R> })],
            > = DmTensor::new();
            kept.view().to_dm_view(&mut device.tdma, staged.view_mut());
            staged.view().to_hbm_view(&mut device.tdma, dst);
        } else {
            kept.view().to_hbm_view(&mut device.tdma, dst);
        }
        output
    }

    pub(crate) fn forward_w8a8_c0<R: AxisName, const C0: usize>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![R, I]>,
    ) -> HbmTensor<bf16, Chips, m![R, O]> {
        let mut in_dm: C0InDm<I, O, R, Chips, C0> = DmTensor::new();
        // SAFETY: padded outer `R` selects the first `C0` contiguous rows and broadcasts to both clusters.
        unsafe {
            input
                .view()
                .reshape::<Chips, m![{ Symbol<C0Rows<I, O, R, C0>> } # R, I]>()
        }
        .to_dm_view(&mut device.tdma, unsafe {
            in_dm.view_mut().reshape::<
                Chips,
                m![2],
                m![4, { Pog<I, O, R> } # ({ Pgp<I, O, R> }), I / ({ Ks<I, O, R> })],
                m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ Ks<I, O, R> })],
            >()
        });
        let qscales = c0_row_max::<I, O, R, Chips, Tile, C0>(device, &in_dm);
        let slab = self.slab_c0::<R, C0>(device);
        let operand = c0_finish::<I, O, R, Chips, Tile, C0>(device, &in_dm, &qscales);
        let mut kept: C0KeptDm<I, O, R, Chips, C0> = DmTensor::new();
        contract_w8a8_c0(device, &slab, &operand, &mut kept);
        Self::store_c0_hbm::<R, C0>(device, &kept)
    }

    pub(crate) fn forward_w8a8_c0_heads<R: AxisName, H: AxisName, const C0: usize>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![R, I]>,
    ) -> HbmTensor<bf16, Chips, m![O / ({ Symbol<H> }), R, O % ({ Symbol<H> })]> {
        const {
            assert!(H::SIZE == KeptOutputs::<I, O, R>::SIZE);
        }
        let mut in_dm: C0InDm<I, O, R, Chips, C0> = DmTensor::new();
        // SAFETY: padded outer `R` selects the first `C0` contiguous rows and broadcasts to both clusters.
        unsafe {
            input
                .view()
                .reshape::<Chips, m![{ Symbol<C0Rows<I, O, R, C0>> } # R, I]>()
        }
        .to_dm_view(&mut device.tdma, unsafe {
            in_dm.view_mut().reshape::<
                Chips,
                m![2],
                m![4, { Pog<I, O, R> } # ({ Pgp<I, O, R> }), I / ({ Ks<I, O, R> })],
                m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ Ks<I, O, R> })],
            >()
        });
        let qscales = c0_row_max::<I, O, R, Chips, Tile, C0>(device, &in_dm);
        let slab = self.slab_c0::<R, C0>(device);
        let operand = c0_finish::<I, O, R, Chips, Tile, C0>(device, &in_dm, &qscales);
        let mut kept: C0KeptDm<I, O, R, Chips, C0> = DmTensor::new();
        contract_w8a8_c0(device, &slab, &operand, &mut kept);
        let mut output: HbmTensor<bf16, Chips, m![O / ({ Symbol<H> }), R, O % ({ Symbol<H> })]> =
            HbmTensor::new();
        // SAFETY: `H == KeptOutputs`; padded `C0 # R` targets each K-group's first `C0` contiguous rows.
        let dst = unsafe {
            output.view_mut().reshape::<Chips, m![
                O / ({ Symbol<H> }),
                { Symbol<C0Rows<I, O, R, C0>> } # R,
                O % ({ Symbol<H> })
            ]>()
        };
        kept.view().to_hbm_view(&mut device.tdma, dst);
        output
    }

    pub(crate) fn forward_w8a8_c0_grouped_kept_dm<R: AxisName, H: AxisName, const C0: usize>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![I / ({ Symbol<H> }), R, I % ({ Symbol<H> })]>,
    ) -> C0KeptDm<I, O, R, Chips, C0> {
        assert!(H::SIZE == Chunked::<I, O, R>::SIZE);
        let mut in_dm: C0InDm<I, O, R, Chips, C0> = DmTensor::new();
        // SAFETY: `H == Ks`; padded `C0 # R` selects each K-group's first `C0` contiguous rows and broadcasts to both clusters.
        unsafe {
            input.view().reshape::<Chips, m![
                I / ({ Symbol<H> }),
                { Symbol<C0Rows<I, O, R, C0>> } # R,
                I % ({ Symbol<H> })
            ]>()
        }
        .to_dm_view(&mut device.tdma, unsafe {
            in_dm.view_mut().reshape::<
                Chips,
                m![2],
                m![4, { Pog<I, O, R> } # ({ Pgp<I, O, R> }), I / ({ Ks<I, O, R> })],
                m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ Ks<I, O, R> })],
            >()
        });
        let qscales = c0_row_max::<I, O, R, Chips, Tile, C0>(device, &in_dm);
        let slab = self.slab_c0::<R, C0>(device);
        let operand = c0_finish::<I, O, R, Chips, Tile, C0>(device, &in_dm, &qscales);
        let mut kept: C0KeptDm<I, O, R, Chips, C0> = DmTensor::new();
        contract_w8a8_c0(device, &slab, &operand, &mut kept);
        kept
    }

    pub(crate) fn forward_w8a8_c0_grouped<R: AxisName, H: AxisName, const C0: usize>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![I / ({ Symbol<H> }), R, I % ({ Symbol<H> })]>,
    ) -> HbmTensor<bf16, Chips, m![R, O]> {
        let kept = self.forward_w8a8_c0_grouped_kept_dm::<R, H, C0>(device, input);
        Self::store_c0_hbm::<R, C0>(device, &kept)
    }

    pub(crate) fn forward_bf16_halves<R: AxisName>(
        &self,
        device: &mut Device,
        rows: &HbmTensor<bf16, Chips, m![R, I]>,
        mut on_half_ready: impl FnMut(
            &mut Device,
            usize,
            &HbmTensor<bf16, Chips, m![R, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
        ),
    ) {
        type HalfO<O> = crate::tensor::parallel::Part<O, 2>;
        const {
            assert!(PacketK::<I, O, Tile>::SIZE >= 8);
            assert!(<Bs<R> as M>::SIZE == 1 || <Bs<R> as M>::SIZE == 2);
            assert!(Passes::<I, O, R>::SIZE == 2);
        }
        let mut all_coded: AllCodedDm<I, O, R, Chips> = DmTensor::new();
        let mut all_scales: AllActScaleDm<I, O, R, Chips> = DmTensor::new();
        let quantize_blk = |device: &mut Device,
                            landed: &InDm<I, O, R, Chips, Lines<I, O, R>>,
                            qscales: &QuantScalesDm<I, O, R, Chips>,
                            all_coded: &mut AllCodedDm<I, O, R, Chips>,
                            all_scales: &mut AllActScaleDm<I, O, R, Chips>,
                            b: usize| {
            // SAFETY: every K-group slice holds the same reduced per-row dynamic scale.
            let broadcast = unsafe {
                qscales
                    .view()
                    .reshape::<Chips, Cluster<R>, Slices<I, O, R>, m![{ B<R> } % ({ Hr<R> })]>()
            };
            let factors: VrfTensor<
                f32,
                Chips,
                Cluster<R>,
                Slices<I, O, R>,
                m![{ B<R> } % ({ Hr<R> })],
            > = device
                .sub
                .begin(broadcast)
                .fetch::<m![{ B<R> } % ({ Hr<R> }) / 8], m![{ B<R> } % 8]>()
                .collect::<m![{ B<R> } % ({ Hr<R> }) / 8], m![{ B<R> } % 8]>()
                .to_vrf();
            RowQuant::<I, O, R>::rows(&mut device.main, landed.view(), &factors).commit_view(
                all_coded.view_mut().tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 #{!} ({ Bs<R> }),
                    { B<R> } % ({ Hr<R> }),
                    I % ({ Ks<I, O, R> })
                ]>(b),
            );
            qscales
                .view()
                .slice_tile::<m![{ Cp<I, O, R> }], 1, m![
                    O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }),
                    { Cp<I, O, R> } = 1 # ({ Cp<I, O, R> })
                ]>(0)
                .to_dm_view(
                    &mut device.tdma,
                    all_scales.view_mut().tile::<m![{ Bs<R> }], 1, m![
                        { Bs<R> } = 1 #{!} ({ Bs<R> }),
                        { B<R> } % 8
                    ]>(b),
                );
        };
        let fill_blk = |device: &mut Device, coded: &AllCodedDm<I, O, R, Chips>, b: usize| {
            fill_fp8_trf_view::<I, O, R, Chips, Tile, _>(
                device,
                coded.view().tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 # ({ Bs<R> }),
                    { B<R> } % ({ Hr<R> }),
                    I % ({ Ks<I, O, R> })
                ]>(b),
            )
        };
        let scale_blk = |device: &mut Device, scales: &AllActScaleDm<I, O, R, Chips>, b: usize| {
            load_act_scale_vrf_view::<I, O, R, Chips, _>(
                device,
                scales
                    .view()
                    .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 # ({ Bs<R> }), { B<R> } % 8]>(b),
            )
        };
        let mut first: InDm<I, O, R, Chips, Lines<I, O, R>> = DmTensor::new();
        <HbmTensor<bf16, Chips, m![R, I]> as Source<I, O, R, Chips>>::to_dm(
            rows, device, 0, &mut first,
        );
        let qscales0 = row_max_w8a8::<I, O, R, Chips, Tile, _>(device, &first);
        let slab0 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
        quantize_blk(
            device,
            &first,
            &qscales0,
            &mut all_coded,
            &mut all_scales,
            0,
        );
        let mut half0: HbmTensor<bf16, Chips, m![R, { Symbol<HalfO<O>> }]> = HbmTensor::new();
        let mut half1: HbmTensor<bf16, Chips, m![R, { Symbol<HalfO<O>> }]> = HbmTensor::new();
        let ws0 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab0.1);
        if const { <Bs<R> as M>::SIZE == 1 } {
            let reg0 = fill_blk(device, &all_coded, 0);
            let act0 = scale_blk(device, &all_scales, 0);
            let slab1 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 1);
            let mut k0: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
            contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg0, &act0, k0.view_mut());
            store_half_rows::<bf16, I, O, R, Chips, _>(&mut half0, device, k0, (0, 0));
            on_half_ready(device, 0, &half0);
            let ws1 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab1.1);
            let mut k1: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
            contract_w8a8_vrf_view(device, &slab1.0, &ws1, &reg0, &act0, k1.view_mut());
            store_half_rows::<bf16, I, O, R, Chips, _>(&mut half1, device, k1, (0, 0));
            on_half_ready(device, 1, &half1);
            return;
        }
        let mut second: InDm<I, O, R, Chips, Lines<I, O, R>> = DmTensor::new();
        <HbmTensor<bf16, Chips, m![R, I]> as Source<I, O, R, Chips>>::to_dm(
            rows,
            device,
            1,
            &mut second,
        );
        let reg0 = fill_blk(device, &all_coded, 0);
        let act0 = scale_blk(device, &all_scales, 0);
        let mut k0: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
        contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg0, &act0, k0.view_mut());
        let qscales1 = row_max_w8a8::<I, O, R, Chips, Tile, _>(device, &second);
        quantize_blk(
            device,
            &second,
            &qscales1,
            &mut all_coded,
            &mut all_scales,
            1,
        );
        store_half_rows::<bf16, I, O, R, Chips, _>(&mut half0, device, k0, (0, 0));
        let slab1 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 1);
        let reg1 = fill_blk(device, &all_coded, 1);
        let act1 = scale_blk(device, &all_scales, 1);
        let mut k1: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
        contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg1, &act1, k1.view_mut());
        store_half_rows::<bf16, I, O, R, Chips, _>(&mut half0, device, k1, (1, 0));
        on_half_ready(device, 0, &half0);
        let ws1 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab1.1);
        let mut m0: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
        contract_w8a8_vrf_view(device, &slab1.0, &ws1, &reg0, &act0, m0.view_mut());
        let mut m1: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
        contract_w8a8_vrf_view(device, &slab1.0, &ws1, &reg1, &act1, m1.view_mut());
        store_half_rows::<bf16, I, O, R, Chips, _>(&mut half1, device, m0, (0, 0));
        store_half_rows::<bf16, I, O, R, Chips, _>(&mut half1, device, m1, (1, 0));
        on_half_ready(device, 1, &half1);
    }

    pub(crate) fn forward_quantized_halves_split_cluster<S: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<Pieces<S, 2>, I, P, Chips>,
        mut on_half_ready: impl FnMut(
            &mut Device,
            usize,
            &HbmTensor<bf16, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
        ),
    ) -> (
        HbmTensor<bf16, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
        HbmTensor<bf16, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
    ) {
        type HalfO<O> = crate::tensor::parallel::Part<O, 2>;
        let mut state = (
            HbmTensor::<bf16, Chips, m![S, { Symbol<HalfO<O>> }]>::new(),
            HbmTensor::<bf16, Chips, m![S, { Symbol<HalfO<O>> }]>::new(),
            HbmTensor::<bf16, Chips, m![S, { Symbol<HalfO<O>> }]>::new(),
            HbmTensor::<bf16, Chips, m![S, { Symbol<HalfO<O>> }]>::new(),
        );
        self.forward_quantized_halves_with::<Pieces<S, 2>, P, false, _>(
            device,
            rows,
            &mut state,
            |device, (l0, r0, l1, r1), half, kept, at| {
                let pair = if half == 0 { (l0, r0) } else { (l1, r1) };
                store_half_shard_cluster::<bf16, I, O, S, Chips, _>(pair, device, kept, at);
            },
            |device, (_, r0, _, r1), half| {
                let buf = if half == 0 { &*r0 } else { &*r1 };
                on_half_ready(device, half, buf);
            },
        );
        (state.0, state.2)
    }

    pub(crate) fn forward_quantized_halves_split_block<S: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<Pieces<S, 2>, I, P, Chips>,
        mut on_half_ready: impl FnMut(
            &mut Device,
            usize,
            &HbmTensor<bf16, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
        ),
    ) -> (
        HbmTensor<bf16, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
        HbmTensor<bf16, Chips, m![S, { Symbol<crate::tensor::parallel::Part<O, 2>> }]>,
    ) {
        type HalfO<O> = crate::tensor::parallel::Part<O, 2>;
        let mut state = (
            HbmTensor::<bf16, Chips, m![S, { Symbol<HalfO<O>> }]>::new(),
            HbmTensor::<bf16, Chips, m![S, { Symbol<HalfO<O>> }]>::new(),
            HbmTensor::<bf16, Chips, m![S, { Symbol<HalfO<O>> }]>::new(),
            HbmTensor::<bf16, Chips, m![S, { Symbol<HalfO<O>> }]>::new(),
        );
        self.forward_quantized_halves_with::<Pieces<S, 2>, P, true, _>(
            device,
            rows,
            &mut state,
            |device, (l0, r0, l1, r1), half, kept, at| {
                let pair = if half == 0 { (l0, r0) } else { (l1, r1) };
                store_half_shard_block::<bf16, I, O, S, Chips, _>(pair, device, kept, at);
            },
            |device, (_, r0, _, r1), half| {
                let buf = if half == 0 { &*r0 } else { &*r1 };
                on_half_ready(device, half, buf);
            },
        );
        (state.0, state.2)
    }

    pub(crate) fn forward_quantized_pair<R: AxisName, const P: usize>(
        &self,
        second: &Self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        mut on_half_ready: impl FnMut(&mut Device, usize, &HbmTensor<bf16, Chips, m![R, O]>),
    ) {
        const {
            assert!(PacketK::<I, O, Tile>::SIZE >= 8);
            assert!(Passes::<I, O, R>::SIZE == 1);
            assert!(<Bs<R> as M>::SIZE == 1 || <Bs<R> as M>::SIZE == 2);
        }
        let mut all_coded: AllCodedDm<I, O, R, Chips> = DmTensor::new();
        let mut all_scales: AllActScaleDm<I, O, R, Chips> = DmTensor::new();
        load_quantized_block::<I, O, R, P, Chips, Tile>(
            device,
            rows,
            0,
            &mut all_coded,
            &mut all_scales,
        );
        let fill_blk = |device: &mut Device, coded: &AllCodedDm<I, O, R, Chips>, b: usize| {
            fill_fp8_trf_view::<I, O, R, Chips, Tile, _>(
                device,
                coded.view().tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 # ({ Bs<R> }),
                    { B<R> } % ({ Hr<R> }),
                    I % ({ Ks<I, O, R> })
                ]>(b),
            )
        };
        let scale_blk = |device: &mut Device, scales: &AllActScaleDm<I, O, R, Chips>, b: usize| {
            load_act_scale_vrf_view::<I, O, R, Chips, _>(
                device,
                scales
                    .view()
                    .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 # ({ Bs<R> }), { B<R> } % 8]>(b),
            )
        };
        let mut half0: HbmTensor<bf16, Chips, m![R, O]> = HbmTensor::new();
        let mut half1: HbmTensor<bf16, Chips, m![R, O]> = HbmTensor::new();
        let slab0 = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);

        if const { <Bs<R> as M>::SIZE == 1 } {
            let register = fill_blk(device, &all_coded, 0);
            let act_scale = scale_blk(device, &all_scales, 0);
            let ws0 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab0.1);
            let slab1 = <Self as Slab<I, O, R, Chips>>::slab(second, device, 0);
            let mut kept0: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
            contract_w8a8_vrf_view(
                device,
                &slab0.0,
                &ws0,
                &register,
                &act_scale,
                kept0.view_mut(),
            );
            store_rows_view::<bf16, I, O, R, Chips, _>(&mut half0, device, kept0.view(), (0, 0));
            on_half_ready(device, 0, &half0);
            let ws1 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab1.1);
            let mut kept1: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
            contract_w8a8_vrf_view(
                device,
                &slab1.0,
                &ws1,
                &register,
                &act_scale,
                kept1.view_mut(),
            );
            store_rows_view::<bf16, I, O, R, Chips, _>(&mut half1, device, kept1.view(), (0, 0));
            on_half_ready(device, 1, &half1);
        } else {
            let ws0 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab0.1);
            let reg0 = fill_blk(device, &all_coded, 0);
            let act0 = scale_blk(device, &all_scales, 0);
            let mut k0: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
            contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg0, &act0, k0.view_mut());
            load_quantized_block::<I, O, R, P, Chips, Tile>(
                device,
                rows,
                1,
                &mut all_coded,
                &mut all_scales,
            );
            let reg1 = fill_blk(device, &all_coded, 1);
            let act1 = scale_blk(device, &all_scales, 1);
            let mut k1: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
            contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg1, &act1, k1.view_mut());
            store_rows_view::<bf16, I, O, R, Chips, _>(&mut half0, device, k0.view(), (0, 0));
            let slab1 = <Self as Slab<I, O, R, Chips>>::slab(second, device, 0);
            store_rows_view::<bf16, I, O, R, Chips, _>(&mut half0, device, k1.view(), (1, 0));
            on_half_ready(device, 0, &half0);

            let ws1 = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab1.1);
            let r0 = fill_blk(device, &all_coded, 0);
            let a0 = scale_blk(device, &all_scales, 0);
            let mut j0: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
            contract_w8a8_vrf_view(device, &slab1.0, &ws1, &r0, &a0, j0.view_mut());
            let r1 = fill_blk(device, &all_coded, 1);
            let a1 = scale_blk(device, &all_scales, 1);
            let mut j1: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
            contract_w8a8_vrf_view(device, &slab1.0, &ws1, &r1, &a1, j1.view_mut());
            store_rows_view::<bf16, I, O, R, Chips, _>(&mut half1, device, j0.view(), (0, 0));
            store_rows_view::<bf16, I, O, R, Chips, _>(&mut half1, device, j1.view(), (1, 0));
            on_half_ready(device, 1, &half1);
        }
    }

    pub(crate) fn forward_w8a8_grouped_kept_dm<R: AxisName, H: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![I / ({ Symbol<H> }), R, I % ({ Symbol<H> })]>,
    ) -> KeptDm<bf16, I, O, R, Chips> {
        type GroupedInput<I, R, H, Chips> =
            HbmTensor<bf16, Chips, m![I / ({ Symbol<H> }), R, I % ({ Symbol<H> })]>;
        type GroupedOrder<I, O, R, H, Chips> =
            <GroupedInput<I, R, H, Chips> as Source<I, O, R, Chips>>::Order;
        assert!(<Bs<R> as M>::SIZE == 1, "KeptDm holds a single row block");
        const {
            assert!(<Passes<I, O, R> as AxisName>::SIZE == 1);
            assert!(PacketK::<I, O, R>::SIZE == 8);
        }
        let mut first: InDm<I, O, R, Chips, GroupedOrder<I, O, R, H, Chips>> = DmTensor::new();
        <GroupedInput<I, R, H, Chips> as Source<I, O, R, Chips>>::to_dm(
            input, device, 0, &mut first,
        );
        let qscales = row_max_w8a8::<I, O, R, Chips, Tile, _>(device, &first);
        let slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
        let operand = finish_w8a8(device, &first, &qscales);
        let mut output: KeptDm<bf16, I, O, R, Chips> = DmTensor::new();
        let dst = output.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
            O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
            { B<R> } % 8,
            O % ({ Nr<I, O, R> })
        ]>(0);
        contract_w8a8_view(device, &slab, (&operand.0, &operand.1), dst);
        output
    }

    pub(crate) fn store_kept_dm_hbm<R: AxisName>(
        device: &mut Device,
        kept: KeptDm<bf16, I, O, R, Chips>,
    ) -> HbmTensor<bf16, Chips, m![R, O]> {
        assert!(<Bs<R> as M>::SIZE == 1);
        const {
            assert!(<Passes<I, O, R> as AxisName>::SIZE == 1);
        }
        let mut output: HbmTensor<bf16, Chips, m![R, O]> = HbmTensor::new();
        // SAFETY: `Passes == 1` (`O / Np == 1`) makes `KeptDm` and `Result` layout-identical.
        let single: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = unsafe { kept.reshape() };
        Output(&mut output).store(device, &single, (0, 0));
        output
    }
}

fn load_shard_half<I: AxisName, O: AxisName, S: AxisName, const P: usize>(
    device: &mut Device,
    input: &QuantizedRows<S, I, P, TwoChips>,
    src_half: usize,
    dst_block: usize,
    dst_cluster: usize,
    all_coded: &mut AllCodedDm<I, O, Pieces<S, 2>, TwoChips>,
    all_scales: &mut AllActScaleDm<I, O, Pieces<S, 2>, TwoChips>,
) {
    type R<S> = Pieces<S, 2>;
    const {
        assert!(P == CopyParts::<I, O, R<S>>::SIZE);
        assert!(<Hr<R<S>> as M>::SIZE == 128);
        assert!(S::SIZE.is_multiple_of(128));
    }
    let dst_c = all_coded
        .view_mut()
        .cluster_tile::<Cluster<R<S>>, 1, m![{ B<R<S>> } / ({ Hr<R<S>> }) = 1 #{!} 2]>(dst_cluster)
        .tile::<m![{ Bs<R<S>> }], 1, m![
            { Bs<R<S>> } = 1 #{!} ({ Bs<R<S>> }),
            { B<R<S>> } % ({ Hr<R<S>> }),
            I % ({ Ks<I, O, R<S>> })
        ]>(dst_block);
    // SAFETY: `S % 128` has size `128 == Hr<R>` and `I / P == Chunked<I, O, R>`.
    let codes = unsafe {
        input.codes.view().reshape::<TwoChips, m![
            S / 128,
            I / ({ Ks<I, O, R<S>> }),
            { B<R<S>> } % ({ Hr<R<S>> }),
            I % ({ Ks<I, O, R<S>> })
        ]>()
    };
    codes
        .tile::<m![S / 128], 1, m![
            S / 128 = 1 # (S / 128),
            I / ({ Ks<I, O, R<S>> }),
            { B<R<S>> } % ({ Hr<R<S>> }),
            I % ({ Ks<I, O, R<S>> })
        ]>(src_half)
        .to_dm_view(&mut device.tdma, dst_c);
    let dst_s = all_scales
        .view_mut()
        .cluster_tile::<Cluster<R<S>>, 1, m![{ B<R<S>> } / ({ Hr<R<S>> }) = 1 #{!} 2]>(dst_cluster)
        .tile::<m![{ Bs<R<S>> }], 1, m![
            { Bs<R<S>> } = 1 #{!} ({ Bs<R<S>> }),
            { B<R<S>> } % 8
        ]>(dst_block);
    // SAFETY: `S % 128` has size `128 == Hr<R>`.
    let scales = unsafe {
        input
            .scales
            .view()
            .reshape::<TwoChips, m![S / 128, { B<R<S>> } % ({ Hr<R<S>> })]>()
    };
    scales
        .tile::<m![S / 128], 1, m![S / 128 = 1 # (S / 128), { B<R<S>> } % ({ Hr<R<S>> })]>(src_half)
        .to_dm_view(&mut device.tdma, dst_s);
}

fn load_shard_block<I: AxisName, O: AxisName, S: AxisName, const P: usize>(
    device: &mut Device,
    input: &QuantizedRows<S, I, P, TwoChips>,
    src_block: usize,
    dst_block: usize,
    all_coded: &mut AllCodedDm<I, O, Pieces<S, 2>, TwoChips>,
    all_scales: &mut AllActScaleDm<I, O, Pieces<S, 2>, TwoChips>,
) {
    load_shard_half::<I, O, S, P>(
        device,
        input,
        2 * src_block,
        dst_block,
        0,
        all_coded,
        all_scales,
    );
    load_shard_half::<I, O, S, P>(
        device,
        input,
        2 * src_block + 1,
        dst_block,
        1,
        all_coded,
        all_scales,
    );
}

impl<I: AxisName, O: AxisName> PackedFp8<'_, I, O, TwoChips> {
    pub(crate) fn forward_gathered_kept_dm<S: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<S, I, P, TwoChips>,
    ) -> KeptDm<bf16, I, O, Pieces<S, 2>, TwoChips> {
        if const { (S::SIZE == 128 || S::SIZE == 512) && Passes::<I, O, Pieces<S, 2>>::SIZE == 8 } {
            if const { S::SIZE == 128 } {
                self.forward_gathered_kept_dm_128(device, rows)
            } else {
                self.forward_gathered_kept_dm_512(device, rows)
            }
        } else {
            let gathered = crate::Module::forward(
                &crate::ops::collective::AllGather::<crate::tensor::parallel::Parallel<2>>::default(
                ),
                device,
                (),
                &mut (),
                rows,
            );
            self.forward_quantized_kept_dm(device, &gathered)
        }
    }

    fn forward_gathered_kept_dm_128<S: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<S, I, P, TwoChips>,
    ) -> KeptDm<bf16, I, O, Pieces<S, 2>, TwoChips> {
        type R<S> = Pieces<S, 2>;
        assert!(S::SIZE == 128);
        assert!(Passes::<I, O, R<S>>::SIZE == 8);
        const {
            assert!(PacketK::<I, O>::SIZE >= 8);
            assert!(P == CopyParts::<I, O, R<S>>::SIZE);
            assert!(Half::<R<S>>::SIZE == 128);
            assert!(PairedHalfPasses::<I, O, R<S>>::SIZE == 4);
            assert!(2 * <Self as Slab<I, O, R<S>, TwoChips>>::SLAB_BYTES <= 10 * 32 * 1024);
        }
        let load_shard_paired = |device: &mut Device,
                                 src: &QuantizedRows<S, I, P, TwoChips>|
         -> (
            PairedCodedDm<I, O, R<S>, TwoChips>,
            PairedActScaleDm<I, O, R<S>, TwoChips, 128>,
        ) {
            // SAFETY: tile 0 holds 128 rows (`C0Rows<128>`) with `I / P == Ks`, broadcast across both clusters.
            let coded_bcast: DmTensor<
                f8e4m3,
                TwoChips,
                m![2],
                Slices<I, O, R<S>>,
                m![{ Symbol<C0Rows<I, O, R<S>, 128>> }, I % ({ Ks<I, O, R<S>> })],
            > = unsafe {
                src.codes
                    .view()
                    .tile::<m![S / 128], 1, m![
                        S / 128 = 1 # (S / 128),
                        I / ({ Symbol<crate::ops::linear::rows::KChunk<I, P>> }),
                        S % 128,
                        I % ({ Symbol<crate::ops::linear::rows::KChunk<I, P>> })
                    ]>(0)
                    .reshape::<TwoChips, m![
                        S / 128 = 1 # (S / 128),
                        I / ({ Ks<I, O, R<S>> }),
                        { Symbol<C0Rows<I, O, R<S>, 128>> },
                        I % ({ Ks<I, O, R<S>> })
                    ]>()
            }
            .to_dm(&mut device.tdma);
            // SAFETY: broadcast cluster `2` matches `PairedCluster<O>`.
            let coded: PairedCodedDm<I, O, R<S>, TwoChips> = unsafe { coded_bcast.reshape() };
            // SAFETY: tile 0 holds 128 row scales (`C0Rows<128>`), broadcast across both clusters.
            let scales_bcast: DmTensor<
                f32,
                TwoChips,
                m![2],
                PairedKept<I, O, R<S>, 128>,
                m![{ Symbol<C0Rows<I, O, R<S>, 128>> } % 8],
            > = unsafe {
                src.scales
                    .view()
                    .reshape::<TwoChips, m![S / 128, { Symbol<C0Rows<I, O, R<S>, 128>> }]>()
            }
            .tile::<m![S / 128], 1, m![S / 128 = 1 # (S / 128), { Symbol<C0Rows<I, O, R<S>, 128>> }]>(0)
            .to_dm(&mut device.tdma);
            // SAFETY: broadcast cluster `2` matches `PairedCluster<O>`.
            let row_scales: PairedActScaleDm<I, O, R<S>, TwoChips, 128> =
                unsafe { scales_bcast.reshape() };
            (coded, row_scales)
        };

        let half_passes = PairedHalfPasses::<I, O, R<S>>::SIZE;
        let (ca, sa) = load_shard_paired(device, rows);
        let mut slab = self.slab_paired_c0::<R<S>, 128>(device, 0);
        let ra = fill_paired_trf::<I, O, R<S>, TwoChips, DefaultTile>(device, &ca);
        let aa = load_paired_act_scale_vrf::<I, O, R<S>, TwoChips>(device, &sa);
        drop(ca);
        drop(sa);

        let mut paired_out: DmTensor<
            bf16,
            TwoChips,
            PairedCluster<O>,
            PairedKept<I, O, R<S>, 128>,
            m![
                { Symbol<R<S>> } / 128,
                { Php<I, O, R<S>> },
                { Symbol<C0Rows<I, O, R<S>, 128>> } % 8,
                O % ({ Nr<I, O, R<S>> })
            ],
        > = DmTensor::new();
        let ws0 = load_paired_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab.1);
        let remote = QuantizedRows {
            codes: rows.codes.hbm_chip_shuffle(&mut device.tdma, &[1, 0]),
            scales: rows.scales.hbm_chip_shuffle(&mut device.tdma, &[1, 0]),
        };
        {
            let dst = paired_out
                .view_mut()
                .tile::<m![{ Symbol<R<S>> } / 128], 1, m![
                    { Symbol<R<S>> } / 128 = 1 #{!} ({ Symbol<R<S>> } / 128),
                    { Php<I, O, R<S>> },
                    { Symbol<C0Rows<I, O, R<S>, 128>> } % 8,
                    O % ({ Nr<I, O, R<S>> })
                ]>(0)
                .tile::<m![{ Php<I, O, R<S>> }], 1, m![
                    { Symbol<R<S>> } / 128 = 1 #{!} ({ Symbol<R<S>> } / 128),
                    { Php<I, O, R<S>> } = 1 #{!} ({ Php<I, O, R<S>> }),
                    { Symbol<C0Rows<I, O, R<S>, 128>> } % 8,
                    O % ({ Nr<I, O, R<S>> })
                ]>(0);
            contract_paired_vrf(device, &slab.0, &ws0, &ra, &aa, dst);
        }
        let (cb, sb) = load_shard_paired(device, &remote);
        let next_slab = self.slab_paired_c0::<R<S>, 128>(device, 1);
        let rb = fill_paired_trf::<I, O, R<S>, TwoChips, DefaultTile>(device, &cb);
        let ab = load_paired_act_scale_vrf::<I, O, R<S>, TwoChips>(device, &sb);
        drop(cb);
        drop(sb);
        {
            let dst = paired_out
                .view_mut()
                .tile::<m![{ Symbol<R<S>> } / 128], 1, m![
                    { Symbol<R<S>> } / 128 = 1 #{!} ({ Symbol<R<S>> } / 128),
                    { Php<I, O, R<S>> },
                    { Symbol<C0Rows<I, O, R<S>, 128>> } % 8,
                    O % ({ Nr<I, O, R<S>> })
                ]>(1)
                .tile::<m![{ Php<I, O, R<S>> }], 1, m![
                    { Symbol<R<S>> } / 128 = 1 #{!} ({ Symbol<R<S>> } / 128),
                    { Php<I, O, R<S>> } = 1 #{!} ({ Php<I, O, R<S>> }),
                    { Symbol<C0Rows<I, O, R<S>, 128>> } % 8,
                    O % ({ Nr<I, O, R<S>> })
                ]>(0);
            contract_paired_vrf(device, &slab.0, &ws0, &rb, &ab, dst);
        }
        slab = next_slab;
        #[unroll]
        for pass in 1..half_passes - 1 {
            let ws = load_paired_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab.1);
            let next_slab = self.slab_paired_c0::<R<S>, 128>(device, pass + 1);
            {
                let dst = paired_out
                    .view_mut()
                    .tile::<m![{ Symbol<R<S>> } / 128], 1, m![
                        { Symbol<R<S>> } / 128 = 1 #{!} ({ Symbol<R<S>> } / 128),
                        { Php<I, O, R<S>> },
                        { Symbol<C0Rows<I, O, R<S>, 128>> } % 8,
                        O % ({ Nr<I, O, R<S>> })
                    ]>(0)
                    .tile::<m![{ Php<I, O, R<S>> }], 1, m![
                        { Symbol<R<S>> } / 128 = 1 #{!} ({ Symbol<R<S>> } / 128),
                        { Php<I, O, R<S>> } = 1 #{!} ({ Php<I, O, R<S>> }),
                        { Symbol<C0Rows<I, O, R<S>, 128>> } % 8,
                        O % ({ Nr<I, O, R<S>> })
                    ]>(pass);
                contract_paired_vrf(device, &slab.0, &ws, &ra, &aa, dst);
            }
            {
                let dst = paired_out
                    .view_mut()
                    .tile::<m![{ Symbol<R<S>> } / 128], 1, m![
                        { Symbol<R<S>> } / 128 = 1 #{!} ({ Symbol<R<S>> } / 128),
                        { Php<I, O, R<S>> },
                        { Symbol<C0Rows<I, O, R<S>, 128>> } % 8,
                        O % ({ Nr<I, O, R<S>> })
                    ]>(1)
                    .tile::<m![{ Php<I, O, R<S>> }], 1, m![
                        { Symbol<R<S>> } / 128 = 1 #{!} ({ Symbol<R<S>> } / 128),
                        { Php<I, O, R<S>> } = 1 #{!} ({ Php<I, O, R<S>> }),
                        { Symbol<C0Rows<I, O, R<S>, 128>> } % 8,
                        O % ({ Nr<I, O, R<S>> })
                    ]>(pass);
                contract_paired_vrf(device, &slab.0, &ws, &rb, &ab, dst);
            }
            slab = next_slab;
        }
        let last = half_passes - 1;
        let ws = load_paired_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab.1);
        {
            let dst = paired_out
                .view_mut()
                .tile::<m![{ Symbol<R<S>> } / 128], 1, m![
                    { Symbol<R<S>> } / 128 = 1 #{!} ({ Symbol<R<S>> } / 128),
                    { Php<I, O, R<S>> },
                    { Symbol<C0Rows<I, O, R<S>, 128>> } % 8,
                    O % ({ Nr<I, O, R<S>> })
                ]>(0)
                .tile::<m![{ Php<I, O, R<S>> }], 1, m![
                    { Symbol<R<S>> } / 128 = 1 #{!} ({ Symbol<R<S>> } / 128),
                    { Php<I, O, R<S>> } = 1 #{!} ({ Php<I, O, R<S>> }),
                    { Symbol<C0Rows<I, O, R<S>, 128>> } % 8,
                    O % ({ Nr<I, O, R<S>> })
                ]>(last);
            contract_paired_vrf(device, &slab.0, &ws, &ra, &aa, dst);
        }
        {
            let dst = paired_out
                .view_mut()
                .tile::<m![{ Symbol<R<S>> } / 128], 1, m![
                    { Symbol<R<S>> } / 128 = 1 #{!} ({ Symbol<R<S>> } / 128),
                    { Php<I, O, R<S>> },
                    { Symbol<C0Rows<I, O, R<S>, 128>> } % 8,
                    O % ({ Nr<I, O, R<S>> })
                ]>(1)
                .tile::<m![{ Php<I, O, R<S>> }], 1, m![
                    { Symbol<R<S>> } / 128 = 1 #{!} ({ Symbol<R<S>> } / 128),
                    { Php<I, O, R<S>> } = 1 #{!} ({ Php<I, O, R<S>> }),
                    { Symbol<C0Rows<I, O, R<S>, 128>> } % 8,
                    O % ({ Nr<I, O, R<S>> })
                ]>(last);
            contract_paired_vrf(device, &slab.0, &ws, &rb, &ab, dst);
        }
        // SAFETY: `PairedKeptDm256` (`2 x 256 x [2, 4, 8, Nr]`) has identical DM shape to `KeptDm` (`2 x 256 x [1, 8, 8, Nr]`) and is unpacked by `GatheredKeptDm`.
        unsafe { paired_out.reshape() }
    }

    fn forward_gathered_kept_dm_512<S: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<S, I, P, TwoChips>,
    ) -> KeptDm<bf16, I, O, Pieces<S, 2>, TwoChips> {
        type R<S> = Pieces<S, 2>;
        assert!(S::SIZE == 512);
        assert!(Passes::<I, O, R<S>>::SIZE == 8);
        const {
            assert!(PacketK::<I, O>::SIZE >= 8);
        }
        let mut all_coded: AllCodedDm<I, O, R<S>, TwoChips> = DmTensor::new();
        let mut all_scales: AllActScaleDm<I, O, R<S>, TwoChips> = DmTensor::new();
        let mut output: KeptDm<bf16, I, O, R<S>, TwoChips> = DmTensor::new();

        load_shard_block::<I, O, S, P>(device, rows, 0, 0, &mut all_coded, &mut all_scales);
        let run_blk = |device: &mut Device,
                       slab: &(
            Fp8Weight<I, O, R<S>, TwoChips>,
            ScaleDm<I, O, R<S>, TwoChips>,
        ),
                       ws: &WeightScaleVrf<I, O, R<S>, TwoChips>,
                       coded: &AllCodedDm<I, O, R<S>, TwoChips>,
                       scales: &AllActScaleDm<I, O, R<S>, TwoChips>,
                       out: &mut KeptDm<bf16, I, O, R<S>, TwoChips>,
                       b: usize,
                       pass: usize| {
            let reg = fill_fp8_trf_view::<I, O, R<S>, TwoChips, DefaultTile, _>(
                device,
                coded.view().tile::<m![{ Bs<R<S>> }], 1, m![
                    { Bs<R<S>> } = 1 # ({ Bs<R<S>> }),
                    { B<R<S>> } % ({ Hr<R<S>> }),
                    I % ({ Ks<I, O, R<S>> })
                ]>(b),
            );
            let act = load_act_scale_vrf_view::<I, O, R<S>, TwoChips, _>(
                device,
                scales.view().tile::<m![{ Bs<R<S>> }], 1, m![
                    { Bs<R<S>> } = 1 # ({ Bs<R<S>> }),
                    { B<R<S>> } % 8
                ]>(b),
            );
            let dst = Self::tile_kept_dst(out, b, pass);
            contract_w8a8_vrf_view(device, &slab.0, ws, &reg, &act, dst);
        };
        let run_two = |device: &mut Device,
                       slab: &(
            Fp8Weight<I, O, R<S>, TwoChips>,
            ScaleDm<I, O, R<S>, TwoChips>,
        ),
                       ws: &WeightScaleVrf<I, O, R<S>, TwoChips>,
                       coded: &AllCodedDm<I, O, R<S>, TwoChips>,
                       scales: &AllActScaleDm<I, O, R<S>, TwoChips>,
                       out: &mut KeptDm<bf16, I, O, R<S>, TwoChips>,
                       base_b: usize,
                       pass: usize| {
            run_blk(device, slab, ws, coded, scales, out, base_b, pass);
            run_blk(device, slab, ws, coded, scales, out, base_b + 1, pass);
        };

        let slab0 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 0);
        let ws0 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab0.1);
        run_blk(
            device,
            &slab0,
            &ws0,
            &all_coded,
            &all_scales,
            &mut output,
            0,
            0,
        );
        load_shard_block::<I, O, S, P>(device, rows, 1, 1, &mut all_coded, &mut all_scales);
        let slab1 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 1);
        let slab2 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 2);
        run_blk(
            device,
            &slab0,
            &ws0,
            &all_coded,
            &all_scales,
            &mut output,
            1,
            0,
        );
        drop(slab0);
        let ws1 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab1.1);
        let slab3 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 3);
        run_two(
            device,
            &slab1,
            &ws1,
            &all_coded,
            &all_scales,
            &mut output,
            0,
            1,
        );
        drop(slab1);
        let ws2 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab2.1);
        let slab4 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 4);
        run_two(
            device,
            &slab2,
            &ws2,
            &all_coded,
            &all_scales,
            &mut output,
            0,
            2,
        );
        drop(slab2);
        let ws3 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab3.1);
        let slab5 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 5);
        run_two(
            device,
            &slab3,
            &ws3,
            &all_coded,
            &all_scales,
            &mut output,
            0,
            3,
        );
        drop(slab3);
        let ws4 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab4.1);
        let slab6 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 6);
        run_two(
            device,
            &slab4,
            &ws4,
            &all_coded,
            &all_scales,
            &mut output,
            0,
            4,
        );
        let ws5 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab5.1);
        let slab7 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 7);
        let remote = QuantizedRows {
            codes: rows.codes.hbm_chip_shuffle(&mut device.tdma, &[1, 0]),
            scales: rows.scales.hbm_chip_shuffle(&mut device.tdma, &[1, 0]),
        };
        run_two(
            device,
            &slab5,
            &ws5,
            &all_coded,
            &all_scales,
            &mut output,
            0,
            5,
        );
        let ws6 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab6.1);
        run_two(
            device,
            &slab6,
            &ws6,
            &all_coded,
            &all_scales,
            &mut output,
            0,
            6,
        );
        let ws7 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab7.1);
        run_two(
            device,
            &slab7,
            &ws7,
            &all_coded,
            &all_scales,
            &mut output,
            0,
            7,
        );

        load_shard_block::<I, O, S, P>(device, &remote, 0, 2, &mut all_coded, &mut all_scales);
        let r_ws4 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab4.1);
        run_blk(
            device,
            &slab4,
            &r_ws4,
            &all_coded,
            &all_scales,
            &mut output,
            2,
            4,
        );
        load_shard_block::<I, O, S, P>(device, &remote, 1, 3, &mut all_coded, &mut all_scales);
        let r_slab0 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 0);
        run_blk(
            device,
            &slab4,
            &r_ws4,
            &all_coded,
            &all_scales,
            &mut output,
            3,
            4,
        );
        drop(slab4);
        let r_ws5 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab5.1);
        let r_slab1 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 1);
        run_two(
            device,
            &slab5,
            &r_ws5,
            &all_coded,
            &all_scales,
            &mut output,
            2,
            5,
        );
        drop(slab5);
        let r_ws6 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab6.1);
        let r_slab2 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 2);
        run_two(
            device,
            &slab6,
            &r_ws6,
            &all_coded,
            &all_scales,
            &mut output,
            2,
            6,
        );
        drop(slab6);
        let r_ws7 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab7.1);
        let r_slab3 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 3);
        run_two(
            device,
            &slab7,
            &r_ws7,
            &all_coded,
            &all_scales,
            &mut output,
            2,
            7,
        );
        drop(slab7);
        let r_ws0 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &r_slab0.1);
        run_two(
            device,
            &r_slab0,
            &r_ws0,
            &all_coded,
            &all_scales,
            &mut output,
            2,
            0,
        );
        drop(r_slab0);
        let r_ws1 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &r_slab1.1);
        run_two(
            device,
            &r_slab1,
            &r_ws1,
            &all_coded,
            &all_scales,
            &mut output,
            2,
            1,
        );
        drop(r_slab1);
        let r_ws2 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &r_slab2.1);
        run_two(
            device,
            &r_slab2,
            &r_ws2,
            &all_coded,
            &all_scales,
            &mut output,
            2,
            2,
        );
        drop(r_slab2);
        let r_ws3 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &r_slab3.1);
        run_two(
            device,
            &r_slab3,
            &r_ws3,
            &all_coded,
            &all_scales,
            &mut output,
            2,
            3,
        );
        output
    }

    pub(crate) fn forward_gathered<S: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<S, I, P, TwoChips>,
        output: &mut HbmTensor<bf16, TwoChips, m![{ Symbol<Pieces<S, 2>> }, O]>,
    ) {
        if const {
            (S::SIZE == 128 || S::SIZE == 256)
                && (Passes::<I, O, Pieces<S, 2>>::SIZE == 2
                    || Passes::<I, O, Pieces<S, 2>>::SIZE == 3)
        } {
            self.forward_gathered_small(device, rows, output);
        } else if const {
            S::SIZE.is_multiple_of(256) && <Bs<S> as M>::SIZE == 2 && Passes::<I, O, S>::SIZE == 4
        } {
            self.forward_gathered_four_pass(device, rows, output);
        } else {
            let gathered = crate::Module::forward(
                &crate::ops::collective::AllGather::<crate::tensor::parallel::Parallel<2>>::default(
                ),
                device,
                (),
                &mut (),
                rows,
            );
            self.forward_quantized(device, &gathered, output);
        }
    }

    fn forward_gathered_small<S: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<S, I, P, TwoChips>,
        output: &mut HbmTensor<bf16, TwoChips, m![{ Symbol<Pieces<S, 2>> }, O]>,
    ) {
        {
            type R<S> = Pieces<S, 2>;
            assert!(S::SIZE == 128 || S::SIZE == 256);
            assert!(Passes::<I, O, R<S>>::SIZE == 2 || Passes::<I, O, R<S>>::SIZE == 3);
            const {
                assert!(PacketK::<I, O>::SIZE >= 8);
            }
            let mut all_coded: AllCodedDm<I, O, R<S>, TwoChips> = DmTensor::new();
            let mut all_scales: AllActScaleDm<I, O, R<S>, TwoChips> = DmTensor::new();
            let fill_blk = |device: &mut Device, c: &AllCodedDm<I, O, R<S>, TwoChips>, b: usize| {
                fill_fp8_trf_view::<I, O, R<S>, TwoChips, DefaultTile, _>(
                    device,
                    c.view().tile::<m![{ Bs<R<S>> }], 1, m![
                        { Bs<R<S>> } = 1 # ({ Bs<R<S>> }),
                        { B<R<S>> } % ({ Hr<R<S>> }),
                        I % ({ Ks<I, O, R<S>> })
                    ]>(b),
                )
            };
            let scale_blk =
                |device: &mut Device, s: &AllActScaleDm<I, O, R<S>, TwoChips>, b: usize| {
                    load_act_scale_vrf_view::<I, O, R<S>, TwoChips, _>(
                        device,
                        s.view().tile::<m![{ Bs<R<S>> }], 1, m![
                            { Bs<R<S>> } = 1 # ({ Bs<R<S>> }),
                            { B<R<S>> } % 8
                        ]>(b),
                    )
                };
            if const { S::SIZE == 128 } {
                load_shard_half::<I, O, S, P>(
                    device,
                    rows,
                    0,
                    0,
                    0,
                    &mut all_coded,
                    &mut all_scales,
                );
                let slab0 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 0);
                let remote = QuantizedRows {
                    codes: rows.codes.hbm_chip_shuffle(&mut device.tdma, &[1, 0]),
                    scales: rows.scales.hbm_chip_shuffle(&mut device.tdma, &[1, 0]),
                };
                load_shard_half::<I, O, S, P>(
                    device,
                    &remote,
                    0,
                    0,
                    1,
                    &mut all_coded,
                    &mut all_scales,
                );
                let reg = fill_blk(device, &all_coded, 0);
                let act = scale_blk(device, &all_scales, 0);
                let ws0 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab0.1);
                let slab1 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 1);
                let mut kept0: Result<bf16, I, O, R<S>, TwoChips, Rows<I, O, R<S>>> =
                    DmTensor::new();
                contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg, &act, kept0.view_mut());
                let ws1 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab1.1);
                if const { Passes::<I, O, R<S>>::SIZE == 3 } {
                    let slab2 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 2);
                    let mut kept1: Result<bf16, I, O, R<S>, TwoChips, Rows<I, O, R<S>>> =
                        DmTensor::new();
                    contract_w8a8_vrf_view(device, &slab1.0, &ws1, &reg, &act, kept1.view_mut());
                    store_chip_ordered_clusters::<bf16, I, O, S, _>(
                        output,
                        device,
                        kept0.view(),
                        0,
                        true,
                        false,
                    );
                    let ws2 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab2.1);
                    let mut kept2: Result<bf16, I, O, R<S>, TwoChips, Rows<I, O, R<S>>> =
                        DmTensor::new();
                    contract_w8a8_vrf_view(device, &slab2.0, &ws2, &reg, &act, kept2.view_mut());
                    store_chip_ordered_clusters::<bf16, I, O, S, _>(
                        output,
                        device,
                        kept1.view(),
                        1,
                        true,
                        false,
                    );
                    store_chip_ordered_clusters::<bf16, I, O, S, _>(
                        output,
                        device,
                        kept2.view(),
                        2,
                        true,
                        false,
                    );
                } else {
                    let mut kept1: Result<bf16, I, O, R<S>, TwoChips, Rows<I, O, R<S>>> =
                        DmTensor::new();
                    contract_w8a8_vrf_view(device, &slab1.0, &ws1, &reg, &act, kept1.view_mut());
                    store_chip_ordered_clusters::<bf16, I, O, S, _>(
                        output,
                        device,
                        kept0.view(),
                        0,
                        true,
                        false,
                    );
                    store_chip_ordered_clusters::<bf16, I, O, S, _>(
                        output,
                        device,
                        kept1.view(),
                        1,
                        true,
                        false,
                    );
                }
                return;
            }

            load_shard_half::<I, O, S, P>(device, rows, 0, 0, 0, &mut all_coded, &mut all_scales);
            load_shard_half::<I, O, S, P>(device, rows, 1, 0, 1, &mut all_coded, &mut all_scales);
            let slab0 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 0);
            let reg_l = fill_blk(device, &all_coded, 0);
            let act_l = scale_blk(device, &all_scales, 0);
            let slab1 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 1);
            let ws0 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab0.1);
            let mut kept0: Result<bf16, I, O, R<S>, TwoChips, Rows<I, O, R<S>>> = DmTensor::new();
            let mut kept1: Result<bf16, I, O, R<S>, TwoChips, Rows<I, O, R<S>>> = DmTensor::new();
            if const { Passes::<I, O, R<S>>::SIZE == 3 } {
                let slab2 = <Self as Slab<I, O, R<S>, TwoChips>>::slab(self, device, 2);
                let remote = QuantizedRows {
                    codes: rows.codes.hbm_chip_shuffle(&mut device.tdma, &[1, 0]),
                    scales: rows.scales.hbm_chip_shuffle(&mut device.tdma, &[1, 0]),
                };
                contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg_l, &act_l, kept0.view_mut());
                let ws1 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab1.1);
                contract_w8a8_vrf_view(device, &slab1.0, &ws1, &reg_l, &act_l, kept1.view_mut());
                let ws2 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab2.1);
                let mut kept2: Result<bf16, I, O, R<S>, TwoChips, Rows<I, O, R<S>>> =
                    DmTensor::new();
                contract_w8a8_vrf_view(device, &slab2.0, &ws2, &reg_l, &act_l, kept2.view_mut());
                load_shard_half::<I, O, S, P>(
                    device,
                    &remote,
                    0,
                    1,
                    0,
                    &mut all_coded,
                    &mut all_scales,
                );
                load_shard_half::<I, O, S, P>(
                    device,
                    &remote,
                    1,
                    1,
                    1,
                    &mut all_coded,
                    &mut all_scales,
                );
                let reg_r = fill_blk(device, &all_coded, 1);
                let act_r = scale_blk(device, &all_scales, 1);
                let mut r0: Result<bf16, I, O, R<S>, TwoChips, Rows<I, O, R<S>>> = DmTensor::new();
                let mut r1: Result<bf16, I, O, R<S>, TwoChips, Rows<I, O, R<S>>> = DmTensor::new();
                let mut r2: Result<bf16, I, O, R<S>, TwoChips, Rows<I, O, R<S>>> = DmTensor::new();
                contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg_r, &act_r, r0.view_mut());
                store_chip_ordered_clusters::<bf16, I, O, S, _>(
                    output,
                    device,
                    kept0.view(),
                    0,
                    false,
                    false,
                );
                contract_w8a8_vrf_view(device, &slab1.0, &ws1, &reg_r, &act_r, r1.view_mut());
                store_chip_ordered_clusters::<bf16, I, O, S, _>(
                    output,
                    device,
                    kept1.view(),
                    1,
                    false,
                    false,
                );
                store_chip_ordered_clusters::<bf16, I, O, S, _>(
                    output,
                    device,
                    r0.view(),
                    0,
                    false,
                    true,
                );
                contract_w8a8_vrf_view(device, &slab2.0, &ws2, &reg_r, &act_r, r2.view_mut());
                store_chip_ordered_clusters::<bf16, I, O, S, _>(
                    output,
                    device,
                    kept2.view(),
                    2,
                    false,
                    false,
                );
                store_chip_ordered_clusters::<bf16, I, O, S, _>(
                    output,
                    device,
                    r1.view(),
                    1,
                    false,
                    true,
                );
                store_chip_ordered_clusters::<bf16, I, O, S, _>(
                    output,
                    device,
                    r2.view(),
                    2,
                    false,
                    true,
                );
                return;
            }
            let remote = QuantizedRows {
                codes: rows.codes.hbm_chip_shuffle(&mut device.tdma, &[1, 0]),
                scales: rows.scales.hbm_chip_shuffle(&mut device.tdma, &[1, 0]),
            };
            contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg_l, &act_l, kept0.view_mut());
            let ws1 = load_weight_scale_vrf::<I, O, R<S>, TwoChips>(device, &slab1.1);
            contract_w8a8_vrf_view(device, &slab1.0, &ws1, &reg_l, &act_l, kept1.view_mut());
            load_shard_half::<I, O, S, P>(
                device,
                &remote,
                0,
                1,
                0,
                &mut all_coded,
                &mut all_scales,
            );
            load_shard_half::<I, O, S, P>(
                device,
                &remote,
                1,
                1,
                1,
                &mut all_coded,
                &mut all_scales,
            );
            let reg_r = fill_blk(device, &all_coded, 1);
            let act_r = scale_blk(device, &all_scales, 1);
            let mut r0: Result<bf16, I, O, R<S>, TwoChips, Rows<I, O, R<S>>> = DmTensor::new();
            let mut r1: Result<bf16, I, O, R<S>, TwoChips, Rows<I, O, R<S>>> = DmTensor::new();
            contract_w8a8_vrf_view(device, &slab0.0, &ws0, &reg_r, &act_r, r0.view_mut());
            store_chip_ordered_clusters::<bf16, I, O, S, _>(
                output,
                device,
                kept0.view(),
                0,
                false,
                false,
            );
            contract_w8a8_vrf_view(device, &slab1.0, &ws1, &reg_r, &act_r, r1.view_mut());
            store_chip_ordered_clusters::<bf16, I, O, S, _>(
                output,
                device,
                kept1.view(),
                1,
                false,
                false,
            );
            store_chip_ordered_clusters::<bf16, I, O, S, _>(
                output,
                device,
                r0.view(),
                0,
                false,
                true,
            );
            store_chip_ordered_clusters::<bf16, I, O, S, _>(
                output,
                device,
                r1.view(),
                1,
                false,
                true,
            );

            return;
        }
    }

    fn forward_gathered_four_pass<S: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<S, I, P, TwoChips>,
        output: &mut HbmTensor<bf16, TwoChips, m![{ Symbol<Pieces<S, 2>> }, O]>,
    ) {
        assert!(S::SIZE.is_multiple_of(256));
        assert!(<Bs<S> as M>::SIZE == 2);
        assert!(Passes::<I, O, S>::SIZE == 4);
        const {
            assert!(PacketK::<I, O>::SIZE >= 8);
        }
        let mut local_coded: AllCodedDm<I, O, S, TwoChips> = DmTensor::new();
        let mut local_scales: AllActScaleDm<I, O, S, TwoChips> = DmTensor::new();
        load_quantized_block::<I, O, S, P, TwoChips, DefaultTile>(
            device,
            rows,
            0,
            &mut local_coded,
            &mut local_scales,
        );
        let mut local_out: KeptDm<bf16, I, O, S, TwoChips> = DmTensor::new();
        let contract_blk = |device: &mut Device,
                            slab: &(Fp8Weight<I, O, S, TwoChips>, ScaleDm<I, O, S, TwoChips>),
                            ws: &WeightScaleVrf<I, O, S, TwoChips>,
                            coded: &AllCodedDm<I, O, S, TwoChips>,
                            scales: &AllActScaleDm<I, O, S, TwoChips>,
                            b: usize|
         -> Result<bf16, I, O, S, TwoChips, Rows<I, O, S>> {
            let reg = fill_fp8_trf_view::<I, O, S, TwoChips, DefaultTile, _>(
                device,
                coded.view().tile::<m![{ Bs<S> }], 1, m![
                    { Bs<S> } = 1 # ({ Bs<S> }),
                    { B<S> } % ({ Hr<S> }),
                    I % ({ Ks<I, O, S> })
                ]>(b),
            );
            let act = load_act_scale_vrf_view::<I, O, S, TwoChips, _>(
                device,
                scales
                    .view()
                    .tile::<m![{ Bs<S> }], 1, m![{ Bs<S> } = 1 # ({ Bs<S> }), { B<S> } % 8]>(b),
            );
            let mut out: Result<bf16, I, O, S, TwoChips, Rows<I, O, S>> = DmTensor::new();
            contract_w8a8_vrf_view(device, &slab.0, ws, &reg, &act, out.view_mut());
            out
        };
        let run_local = |device: &mut Device,
                         slab: &(Fp8Weight<I, O, S, TwoChips>, ScaleDm<I, O, S, TwoChips>),
                         ws: &WeightScaleVrf<I, O, S, TwoChips>,
                         coded: &AllCodedDm<I, O, S, TwoChips>,
                         scales: &AllActScaleDm<I, O, S, TwoChips>,
                         out: &mut KeptDm<bf16, I, O, S, TwoChips>,
                         b: usize,
                         pass: usize| {
            let reg = fill_fp8_trf_view::<I, O, S, TwoChips, DefaultTile, _>(
                device,
                coded.view().tile::<m![{ Bs<S> }], 1, m![
                    { Bs<S> } = 1 # ({ Bs<S> }),
                    { B<S> } % ({ Hr<S> }),
                    I % ({ Ks<I, O, S> })
                ]>(b),
            );
            let act = load_act_scale_vrf_view::<I, O, S, TwoChips, _>(
                device,
                scales
                    .view()
                    .tile::<m![{ Bs<S> }], 1, m![{ Bs<S> } = 1 # ({ Bs<S> }), { B<S> } % 8]>(b),
            );
            let dst = Self::tile_kept_dst(out, b, pass);
            contract_w8a8_vrf_view(device, &slab.0, ws, &reg, &act, dst);
        };
        let store_local_pass =
            |device: &mut Device,
             out: &mut HbmTensor<bf16, TwoChips, m![{ Symbol<Pieces<S, 2>> }, O]>,
             kept: &KeptDm<bf16, I, O, S, TwoChips>,
             pass: usize| {
                #[unroll]
                for b in 0..2 {
                    let src = kept
                        .view()
                        .tile::<m![{ Bs<S> }], 1, m![
                            { Bs<S> } = 1 # ({ Bs<S> }),
                            O / ({ Np<I, O, S> }),
                            { B<S> } % 8,
                            O % ({ Nr<I, O, S> })
                        ]>(b)
                        .tile::<m![O / ({ Np<I, O, S> })], 1, m![
                            { Bs<S> } = 1 # ({ Bs<S> }),
                            O / ({ Np<I, O, S> }) = 1 # (O / ({ Np<I, O, S> })),
                            { B<S> } % 8,
                            O % ({ Nr<I, O, S> })
                        ]>(pass);
                    store_chip_ordered_rows::<bf16, I, O, S, _>(out, device, src, (false, b, pass));
                }
            };

        let slab0 = <Self as Slab<I, O, S, TwoChips>>::slab(self, device, 0);
        let ws0 = load_weight_scale_vrf::<I, O, S, TwoChips>(device, &slab0.1);
        run_local(
            device,
            &slab0,
            &ws0,
            &local_coded,
            &local_scales,
            &mut local_out,
            0,
            0,
        );
        load_quantized_block::<I, O, S, P, TwoChips, DefaultTile>(
            device,
            rows,
            1,
            &mut local_coded,
            &mut local_scales,
        );
        let slab1 = <Self as Slab<I, O, S, TwoChips>>::slab(self, device, 1);
        let slab2 = <Self as Slab<I, O, S, TwoChips>>::slab(self, device, 2);
        run_local(
            device,
            &slab0,
            &ws0,
            &local_coded,
            &local_scales,
            &mut local_out,
            1,
            0,
        );
        let ws1 = load_weight_scale_vrf::<I, O, S, TwoChips>(device, &slab1.1);
        let slab3 = <Self as Slab<I, O, S, TwoChips>>::slab(self, device, 3);
        let remote = QuantizedRows {
            codes: rows.codes.hbm_chip_shuffle(&mut device.tdma, &[1, 0]),
            scales: rows.scales.hbm_chip_shuffle(&mut device.tdma, &[1, 0]),
        };
        run_local(
            device,
            &slab1,
            &ws1,
            &local_coded,
            &local_scales,
            &mut local_out,
            0,
            1,
        );
        run_local(
            device,
            &slab1,
            &ws1,
            &local_coded,
            &local_scales,
            &mut local_out,
            1,
            1,
        );
        let ws2 = load_weight_scale_vrf::<I, O, S, TwoChips>(device, &slab2.1);
        run_local(
            device,
            &slab2,
            &ws2,
            &local_coded,
            &local_scales,
            &mut local_out,
            0,
            2,
        );
        run_local(
            device,
            &slab2,
            &ws2,
            &local_coded,
            &local_scales,
            &mut local_out,
            1,
            2,
        );
        let ws3 = load_weight_scale_vrf::<I, O, S, TwoChips>(device, &slab3.1);
        run_local(
            device,
            &slab3,
            &ws3,
            &local_coded,
            &local_scales,
            &mut local_out,
            0,
            3,
        );
        run_local(
            device,
            &slab3,
            &ws3,
            &local_coded,
            &local_scales,
            &mut local_out,
            1,
            3,
        );
        drop(local_coded);
        drop(local_scales);

        let mut rem_coded: AllCodedDm<I, O, S, TwoChips> = DmTensor::new();
        let mut rem_scales: AllActScaleDm<I, O, S, TwoChips> = DmTensor::new();
        load_quantized_block::<I, O, S, P, TwoChips, DefaultTile>(
            device,
            &remote,
            0,
            &mut rem_coded,
            &mut rem_scales,
        );
        let r_ws0 = load_weight_scale_vrf::<I, O, S, TwoChips>(device, &slab0.1);
        let r0_0 = contract_blk(device, &slab0, &r_ws0, &rem_coded, &rem_scales, 0);
        load_quantized_block::<I, O, S, P, TwoChips, DefaultTile>(
            device,
            &remote,
            1,
            &mut rem_coded,
            &mut rem_scales,
        );
        let r0_1 = contract_blk(device, &slab0, &r_ws0, &rem_coded, &rem_scales, 1);
        drop(slab0);
        store_chip_ordered_rows::<bf16, I, O, S, _>(output, device, r0_0.view(), (true, 0, 0));
        store_local_pass(device, output, &local_out, 0);

        let r_ws1 = load_weight_scale_vrf::<I, O, S, TwoChips>(device, &slab1.1);
        let r1_0 = contract_blk(device, &slab1, &r_ws1, &rem_coded, &rem_scales, 0);
        store_chip_ordered_rows::<bf16, I, O, S, _>(output, device, r0_1.view(), (true, 1, 0));
        let r1_1 = contract_blk(device, &slab1, &r_ws1, &rem_coded, &rem_scales, 1);
        drop(slab1);
        store_chip_ordered_rows::<bf16, I, O, S, _>(output, device, r1_0.view(), (true, 0, 1));
        store_local_pass(device, output, &local_out, 1);

        let r_ws2 = load_weight_scale_vrf::<I, O, S, TwoChips>(device, &slab2.1);
        let r2_0 = contract_blk(device, &slab2, &r_ws2, &rem_coded, &rem_scales, 0);
        store_chip_ordered_rows::<bf16, I, O, S, _>(output, device, r1_1.view(), (true, 1, 1));
        let r2_1 = contract_blk(device, &slab2, &r_ws2, &rem_coded, &rem_scales, 1);
        drop(slab2);
        store_chip_ordered_rows::<bf16, I, O, S, _>(output, device, r2_0.view(), (true, 0, 2));
        store_local_pass(device, output, &local_out, 2);

        let r_ws3 = load_weight_scale_vrf::<I, O, S, TwoChips>(device, &slab3.1);
        let r3_0 = contract_blk(device, &slab3, &r_ws3, &rem_coded, &rem_scales, 0);
        store_chip_ordered_rows::<bf16, I, O, S, _>(output, device, r2_1.view(), (true, 1, 2));
        let r3_1 = contract_blk(device, &slab3, &r_ws3, &rem_coded, &rem_scales, 1);
        drop(slab3);
        store_chip_ordered_rows::<bf16, I, O, S, _>(output, device, r3_0.view(), (true, 0, 3));
        store_chip_ordered_rows::<bf16, I, O, S, _>(output, device, r3_1.view(), (true, 1, 3));
        store_local_pass(device, output, &local_out, 3);
    }
}

axes![DpPair = 2, DpPad8 = 8, DpPad16 = 16, DpPad32 = 32];

#[derive(Clone, Debug)]
pub(crate) struct DpPad<I, O, P>(PhantomData<(I, O, P)>);

impl<I: AxisName, O: AxisName, P: AxisName> AxisName for DpPad<I, O, P> {
    const NAME: Ident = Ident::new("DpPad");
    const SIZE: usize = if P::SIZE <= 16 && PacketK::<I, O>::SIZE >= 16 {
        16
    } else {
        32
    };
}

pub(crate) type SmallDpInDm<I, O, P, Chips> = DmTensor<
    bf16,
    Chips,
    DpCluster,
    Slices<I, O, DefaultTile>,
    m![{ Symbol<DpPad<I, O, P>> }, I % ({ Ks<I, O, DefaultTile> })],
>;

pub(crate) type SmallDpKeptDm<I, O, Chips, Pad = DpPad8> = DmTensor<
    bf16,
    Chips,
    DpCluster,
    DpKept<I, O, Pad>,
    m![{ Symbol<SafeDpHalfPasses<I, O>> }, Pad % 8, O % ({ Nr<I, O, DefaultTile> })],
>;

pub struct SmallDpKept<I: AxisName, O: AxisName, P: AxisName, Chips: M>(
    pub(crate) SmallDpKeptDm<I, O, Chips, DpPad8>,
    pub(crate) PhantomData<P>,
);

#[derive(Clone, Debug)]
struct DpTake<P>(PhantomData<P>);

impl<P: AxisName> AxisName for DpTake<P> {
    const NAME: Ident = Ident::new("DpTake");
    const SIZE: usize = if P::SIZE <= 32 { P::SIZE } else { 32 };
}

#[derive(Clone, Debug)]
struct SingleRows<P>(PhantomData<P>);

impl<P: AxisName> AxisName for SingleRows<P> {
    const NAME: Ident = Ident::new("SingleRows");
    const SIZE: usize = if P::SIZE < 32 { 32 } else { P::SIZE };
}

#[derive(Clone, Debug)]
struct SingleFillBlock<I, O, P>(PhantomData<(I, O, P)>);

impl<I: AxisName, O: AxisName, P: AxisName> AxisName for SingleFillBlock<I, O, P> {
    const NAME: Ident = Ident::new("SingleFillBlock");
    const SIZE: usize = {
        let base = Fp8FillBlock::<I, O>::SIZE;
        let max_by_flit = (32 / PacketK::<I, O>::SIZE) * 8;
        let capped = if base < max_by_flit {
            base
        } else if max_by_flit >= 8 {
            max_by_flit
        } else {
            8
        };
        if SingleRows::<P>::SIZE < capped {
            SingleRows::<P>::SIZE
        } else {
            capped
        }
    };
}

#[derive(Clone, Debug)]
pub(crate) struct SafeDpHalfPasses<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for SafeDpHalfPasses<I, O> {
    const NAME: Ident = Ident::new("SafeDpHalfPasses");
    const SIZE: usize = {
        let p = Passes::<I, O, DefaultTile>::SIZE;
        if p >= 2 && p.is_multiple_of(2) {
            p / 2
        } else {
            1
        }
    };
}

#[derive(Clone, Debug)]
struct SafeDpPair<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for SafeDpPair<I, O> {
    const NAME: Ident = DpPair::NAME;
    const SIZE: usize = {
        let p = Passes::<I, O, DefaultTile>::SIZE;
        if p >= 2 && p.is_multiple_of(2) { 2 } else { p }
    };
}

type Dpt<P> = Symbol<DpTake<P>>;

pub(crate) type DpCluster = m![DpPair];
type DpKept<I, O, P, Tile = DefaultTile> = m![
    O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }),
    O % ({ Ns<I, O, Tile> }) / ({ Nr<I, O, Tile> }),
    P / 8 # ({ Hr<Tile> } / 8)
];
type DpFolded<I, O, P, Tile = DefaultTile> = m![
    O % ({ Ns<I, O, Tile> }) / ({ Nr<I, O, Tile> }),
    O % ({ Nr<I, O, Tile> }) / ({ Po<I, O, Tile> }),
    P / 8,
    O % ({ Po<I, O, Tile> })
];

#[derive(Clone, Debug)]
struct PassChunk<I, O, Tile, const K: usize>(PhantomData<(I, O, Tile)>);

impl<I: AxisName, O: AxisName, Tile: AxisName, const K: usize> AxisName
    for PassChunk<I, O, Tile, K>
{
    const NAME: Ident = Ident::new("PassChunk");
    const SIZE: usize = {
        let pass = PassOutputs::<I, O, Tile>::SIZE;
        if pass.is_multiple_of(K) { pass / K } else { 1 }
    };
}

#[derive(Clone, Debug)]
struct EighthInput<I>(PhantomData<I>);

impl<I: AxisName> AxisName for EighthInput<I> {
    const NAME: Ident = Ident::new("EighthInput");
    const SIZE: usize = if I::SIZE.is_multiple_of(8) {
        I::SIZE / 8
    } else {
        1
    };
}

#[derive(Clone, Debug)]
pub(crate) struct QuarterWidth<W>(PhantomData<W>);

impl<W: AxisName> AxisName for QuarterWidth<W> {
    const NAME: Ident = Ident::new("QuarterWidth");
    const SIZE: usize = {
        assert!(W::SIZE.is_multiple_of(4));
        W::SIZE / 4
    };
}

axes![SmallRowSlots = 64, SmallQuarterParts = 4];

pub(crate) type SmallHalfR<R> = m![R / (R / 2)];
pub(crate) type SmallQuarterSlices<R, W> =
    m![R % (R / 2) # SmallRowSlots, W / ({ Symbol<QuarterWidth<W>> })];
pub(crate) type SmallQuarterDm<D, R, W, Chips> = DmTensor<
    D,
    Chips,
    SmallHalfR<R>,
    SmallQuarterSlices<R, W>,
    m![W % ({ Symbol<QuarterWidth<W>> })],
>;

impl<I: AxisName, O: AxisName, Chips: M, Tile: AxisName> PackedFp8<'_, I, O, Chips, Tile> {
    pub(crate) fn forward_c0_dp<P: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![P, I]>,
        output: &mut HbmTensor<bf16, Chips, m![P, O]>,
    ) {
        type Wf<I, O, Tile> = Symbol<Fp8WeightFetchOut<I, O, Tile>>;
        type Cf<I, O, Tile> = Symbol<Fp8CollectOut<I, O, Tile>>;
        type Hp<I, O, Tile> = Symbol<HalfPasses<I, O, Tile>>;
        type DpQuant<I, O, P, Tile> = Quantization<
            m![P, I % ({ Ks<I, O, Tile> }) / 8],
            m![P, I % ({ Ks<I, O, Tile> }) / 4],
            I,
            m![P],
            m![O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }), { Cp<I, O, Tile> }],
            m![P / 4],
            m![P % 4],
        >;
        const {
            assert!(P::SIZE == 32 || P::SIZE == 64);
            assert!(PacketK::<I, O, Tile>::SIZE >= 8);
            assert!(
                Passes::<I, O, Tile>::SIZE >= 2 && Passes::<I, O, Tile>::SIZE.is_multiple_of(2)
            );
            assert!(<Np<I, O, Tile> as M>::SIZE.is_multiple_of(PacketBlock::<I, O, Tile>::SIZE));
            assert!(
                <SliceOutputs<I, O, Tile> as AxisName>::SIZE
                    .is_multiple_of(PacketBlock::<I, O, Tile>::SIZE)
            );
            assert!(<KeptOutputs<I, O, Tile> as AxisName>::SIZE * 4 + 32 <= crate::specialize::VRF);
            assert!((PassOutputs::<I, O, Tile>::SIZE * 2).is_multiple_of(HBM_UNIT));
        }

        let slab_dp = |device: &mut Device,
                       dp: usize|
         -> (
            DmTensor<
                f8e4m3,
                Chips,
                DpCluster,
                Slices<I, O, Tile>,
                m![
                    O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                    I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                    O % ({ Po<I, O, Tile> }),
                    I % ({ Pk<I, O, Tile> })
                ],
            >,
            DmTensor<f32, Chips, DpCluster, DpKept<I, O, P, Tile>, m![O % ({ Nr<I, O, Tile> })]>,
        ) {
            let codes = unsafe {
                self.codes.view().reshape::<Chips, m![
                    { Hp<I, O, Tile> },
                    DpPair,
                    O % ({ Np<I, O, Tile> }) / ({ Pb<I, O, Tile> }),
                    I / ({ Ks<I, O, Tile> }),
                    O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                    I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                    O % ({ Po<I, O, Tile> }),
                    I % ({ Pk<I, O, Tile> })
                ]>()
            }
            .tile::<m![{ Hp<I, O, Tile> }], 1, m![
                { Hp<I, O, Tile> } = 1 # ({ Hp<I, O, Tile> }),
                DpPair,
                O % ({ Np<I, O, Tile> }) / ({ Pb<I, O, Tile> }),
                I / ({ Ks<I, O, Tile> }),
                O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                O % ({ Po<I, O, Tile> }),
                I % ({ Pk<I, O, Tile> })
            ]>(dp)
            .to_dm(&mut device.tdma);
            let scales = unsafe {
                self.scales
                    .view()
                    .reshape::<Chips, m![{ Hp<I, O, Tile> }, DpPair, O % ({ Np<I, O, Tile> })]>()
            }
            .tile::<m![{ Hp<I, O, Tile> }], 1, m![
                { Hp<I, O, Tile> } = 1 # ({ Hp<I, O, Tile> }),
                DpPair,
                O % ({ Np<I, O, Tile> })
            ]>(dp)
            .to_dm(&mut device.tdma);
            (codes, scales)
        };

        let (mut slab, register, act_scale) =
            if const {
                P::SIZE >= 32
                    && (<Np<I, O, Tile> as M>::SIZE / <Ns<I, O, Tile> as M>::SIZE).is_multiple_of(4)
                    && <Chunked<I, O, Tile> as AxisName>::SIZE.is_multiple_of(16)
            } {
                type SplitSlices<I, O, P, Tile> = m![
                    O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }) / 4,
                    P / (P / 4),
                    I / ({ Ks<I, O, Tile> })
                ];
                type SplitCopySlices<I, O, P, Tile> = m![
                    O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }) / 4,
                    P / (P / 4),
                    { Cp<I, O, Tile> }
                ];
                type SplitQuant<I, O, P, Tile> = Quantization<
                    m![P % (P / 4), I % ({ Ks<I, O, Tile> }) / 8],
                    m![P % (P / 4), I % ({ Ks<I, O, Tile> }) / 4],
                    I,
                    m![P % (P / 4)],
                    SplitCopySlices<I, O, P, Tile>,
                    m![P % (P / 4) / 4],
                    m![P % 4],
                >;
                let mut in_split: DmTensor<
                    bf16,
                    Chips,
                    DpCluster,
                    SplitSlices<I, O, P, Tile>,
                    m![P % (P / 4), I % ({ Ks<I, O, Tile> })],
                > = DmTensor::new();
                input
                    .view()
                    .to_dm_view(&mut device.tdma, in_split.view_mut());
                let slab = slab_dp(device, 0);
                let mut qscales_split: DmTensor<
                    f32,
                    Chips,
                    DpCluster,
                    SplitCopySlices<I, O, P, Tile>,
                    m![P % (P / 4)],
                > = DmTensor::new();
                SplitQuant::<I, O, P, Tile>::scales_f32(&mut device.main, in_split.view())
                    .commit_view(qscales_split.view_mut());
                let bcast_split = unsafe {
                    qscales_split
                        .view()
                        .reshape::<Chips, DpCluster, SplitSlices<I, O, P, Tile>, m![P % (P / 4)]>()
                };
                let factors: VrfTensor<
                    f32,
                    Chips,
                    DpCluster,
                    SplitSlices<I, O, P, Tile>,
                    m![P % (P / 4)],
                > = device
                    .sub
                    .begin(bcast_split)
                    .fetch::<m![P % (P / 4) / 8], m![P % 8]>()
                    .collect::<m![P % (P / 4) / 8], m![P % 8]>()
                    .to_vrf();
                let mut coded_split: DmTensor<
                    f8e4m3,
                    Chips,
                    DpCluster,
                    SplitSlices<I, O, P, Tile>,
                    m![P % (P / 4), I % ({ Ks<I, O, Tile> })],
                > = DmTensor::new();
                SplitQuant::<I, O, P, Tile>::rows(&mut device.main, in_split.view(), &factors)
                    .commit_view(coded_split.view_mut());
                let coded: DmTensor<
                f8e4m3,
                Chips,
                DpCluster,
                Slices<I, O, Tile>,
                m![P % (P / 4) / 2, I % ({ Ks<I, O, Tile> }) / 16, P / (P / 4), P % 2, I % 16],
            > = device
                .main
                .begin(coded_split.view())
                .fetch::<m![P % (P / 4) / 2, I % ({ Ks<I, O, Tile> }) / 16], m![P % 2, I % 16]>()
                .switch::<
                    Slices<I, O, Tile>,
                    m![P % (P / 4) / 2, I % ({ Ks<I, O, Tile> }) / 16, P / (P / 4)],
                >(SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: CopyParts::<I, O, Tile>::SIZE,
                })
                .collect::<
                    m![P % (P / 4) / 2, I % ({ Ks<I, O, Tile> }) / 16, P / (P / 4)],
                    m![P % 2, I % 16],
                >()
                .commit_trim::<m![P % 2, I % 16]>()
                .commit();
                let qscales_bcast: DmTensor<
                f32,
                Chips,
                DpCluster,
                m![O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }), { Cp<I, O, Tile> }],
                m![P % (P / 4) / 8, P / (P / 4), P % 8],
            > = device
                .main
                .begin(qscales_split.view())
                .fetch::<m![P % (P / 4) / 8], m![P % 8]>()
                .switch::<
                    m![O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }), { Cp<I, O, Tile> }],
                    m![P % (P / 4) / 8, P / (P / 4)],
                >(SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: CopyParts::<I, O, Tile>::SIZE,
                })
                .collect::<m![P % (P / 4) / 8, P / (P / 4)], m![P % 8]>()
                .commit_trim::<m![P % 8]>()
                .commit();
                let register: TrfTensor<
                f8e4m3,
                Chips,
                DpCluster,
                Slices<I, O, Tile>,
                m![P % 8],
                m![
                    I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                    P / ({ Symbol<Fp8FillBlock<I, O, Tile>> }),
                    P % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8,
                    I % ({ Pk<I, O, Tile> })
                ],
            > = device
                .sub
                .begin(coded.view())
                .fetch::<m![
                    P % 8,
                    I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                    P / ({ Symbol<Fp8FillBlock<I, O, Tile>> })
                ], m![P % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8, I % ({ Pk<I, O, Tile> })]>()
                .collect::<m![
                    P % 8,
                    I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                    P / ({ Symbol<Fp8FillBlock<I, O, Tile>> })
                ], m![P % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8, I % ({ Pk<I, O, Tile> })]>()
                .to_trf();
                let mut act_scales_dm: DmTensor<
                    f32,
                    Chips,
                    DpCluster,
                    DpKept<I, O, P, Tile>,
                    m![P % 8],
                > = DmTensor::new();
                qscales_bcast
                    .view()
                    .slice_tile::<m![{ Cp<I, O, Tile> }], 1, m![
                        O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }),
                        { Cp<I, O, Tile> } = 1 # ({ Cp<I, O, Tile> })
                    ]>(0)
                    .to_dm_view(&mut device.tdma, act_scales_dm.view_mut());
                let act_scale: VrfTensor<f32, Chips, DpCluster, DpKept<I, O, P, Tile>, m![P % 8]> =
                    device
                        .sub
                        .begin(act_scales_dm.view())
                        .fetch::<m![1], m![P % 8]>()
                        .collect::<m![1], m![P % 8]>()
                        .to_vrf();
                (slab, register, act_scale)
            } else {
                let mut in_dm: DmTensor<
                    bf16,
                    Chips,
                    DpCluster,
                    Slices<I, O, Tile>,
                    m![P, I % ({ Ks<I, O, Tile> })],
                > = DmTensor::new();
                input.view().to_dm_view(&mut device.tdma, in_dm.view_mut());
                let slab = slab_dp(device, 0);
                let mut qscales: DmTensor<
                    f32,
                    Chips,
                    DpCluster,
                    m![O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }), { Cp<I, O, Tile> }],
                    m![P],
                > = DmTensor::new();
                DpQuant::<I, O, P, Tile>::scales_f32(&mut device.main, in_dm.view())
                    .commit_view(qscales.view_mut());
                let broadcast = unsafe {
                    qscales
                        .view()
                        .reshape::<Chips, DpCluster, Slices<I, O, Tile>, m![P]>()
                };
                let factors: VrfTensor<f32, Chips, DpCluster, Slices<I, O, Tile>, m![P]> = device
                    .sub
                    .begin(broadcast)
                    .fetch::<m![P / 8], m![P % 8]>()
                    .collect::<m![P / 8], m![P % 8]>()
                    .to_vrf();
                let mut coded: DmTensor<
                    f8e4m3,
                    Chips,
                    DpCluster,
                    Slices<I, O, Tile>,
                    m![P, I % ({ Ks<I, O, Tile> })],
                > = DmTensor::new();
                DpQuant::<I, O, P, Tile>::rows(&mut device.main, in_dm.view(), &factors)
                    .commit_view(coded.view_mut());
                let register: TrfTensor<
                f8e4m3,
                Chips,
                DpCluster,
                Slices<I, O, Tile>,
                m![P % 8],
                m![
                    I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                    P / ({ Symbol<Fp8FillBlock<I, O, Tile>> }),
                    P % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8,
                    I % ({ Pk<I, O, Tile> })
                ],
            > = device
                .sub
                .begin(coded.view())
                .fetch::<m![
                    P % 8,
                    I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                    P / ({ Symbol<Fp8FillBlock<I, O, Tile>> })
                ], m![P % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8, I % ({ Pk<I, O, Tile> })]>()
                .collect::<m![
                    P % 8,
                    I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                    P / ({ Symbol<Fp8FillBlock<I, O, Tile>> })
                ], m![P % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8, I % ({ Pk<I, O, Tile> })]>()
                .to_trf();
                let mut act_scales_dm: DmTensor<
                    f32,
                    Chips,
                    DpCluster,
                    DpKept<I, O, P, Tile>,
                    m![P % 8],
                > = DmTensor::new();
                qscales
                    .view()
                    .slice_tile::<m![{ Cp<I, O, Tile> }], 1, m![
                        O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }),
                        { Cp<I, O, Tile> } = 1 # ({ Cp<I, O, Tile> })
                    ]>(0)
                    .to_dm_view(&mut device.tdma, act_scales_dm.view_mut());
                let act_scale: VrfTensor<f32, Chips, DpCluster, DpKept<I, O, P, Tile>, m![P % 8]> =
                    device
                        .sub
                        .begin(act_scales_dm.view())
                        .fetch::<m![1], m![P % 8]>()
                        .collect::<m![1], m![P % 8]>()
                        .to_vrf();
                (slab, register, act_scale)
            };

        let load_ws = |device: &mut Device,
                       scale_dm: &DmTensor<
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, P, Tile>,
            m![O % ({ Nr<I, O, Tile> })],
        >|
         -> VrfTensor<
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, P, Tile>,
            m![O % ({ Nr<I, O, Tile> }) / 8, O % 8],
        > {
            device
                .sub
                .begin(scale_dm.view())
                .fetch::<m![O % ({ Nr<I, O, Tile> }) / 8], m![O % 8]>()
                .collect::<m![O % ({ Nr<I, O, Tile> }) / 8], m![O % 8]>()
                .to_vrf()
        };

        let contract_dp = |device: &mut Device,
                           codes: &DmTensor<
            f8e4m3,
            Chips,
            DpCluster,
            Slices<I, O, Tile>,
            m![
                O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                O % ({ Po<I, O, Tile> }),
                I % ({ Pk<I, O, Tile> })
            ],
        >,
                           ws: &VrfTensor<
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, P, Tile>,
            m![O % ({ Nr<I, O, Tile> }) / 8, O % 8],
        >,
                           kept: &mut DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, P, Tile>,
            m![P % 8, O % ({ Nr<I, O, Tile> })],
        >| {
            let sums = device
                .main
                .begin(codes.view())
                .fetch::<
                    m![
                        O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                        I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                        O % ({ Po<I, O, Tile> }) / ({ Wf<I, O, Tile> })
                    ],
                    m![O % ({ Wf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
                >()
                .collect::<
                    m![
                        (O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }), I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> })),
                        O % ({ Po<I, O, Tile> }) / ({ Cf<I, O, Tile> })
                    ],
                    m![O % ({ Cf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
                >()
                .contract_outer::<
                    m![
                        O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                        I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                        P / 8
                    ],
                    m![O % ({ Po<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
                    _,
                    _,
                    _,
                >(&register)
                .contract_packet::<m![O % ({ Po<I, O, Tile> })]> ()
                .contract_time::<m![O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }), P / 8]>()
                .contract_lane::<DpFolded<I, O, P, Tile>, m![P % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    DpKept<I, O, P, Tile>,
                    m![O % ({ Nr<I, O, Tile> }) / 8, O % 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![O % ({ Nr<I, O, Tile> }) / 8, O % 8, P % 8 / 4],
                    m![P % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ws)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &act_scale)
                .vector_widen_concat::<m![O % ({ Nr<I, O, Tile> }) / 8, O % 8], m![P % 8]>()
                .vector_final();
            Rounded::tail::<
                _,
                _,
                _,
                _,
                m![P % 8],
                m![O % ({ Nr<I, O, Tile> }) / 4, P % 8],
                m![O % 4],
                _,
                _,
            >(sums, kept.view_mut());
        };

        let mut store_dp = |device: &mut Device,
                            kept: &DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, P, Tile>,
            m![P % 8, O % ({ Nr<I, O, Tile> })],
        >,
                            dp: usize| {
            let tile = unsafe {
                output
                    .view_mut()
                    .reshape::<Chips, m![P, { Hp<I, O, Tile> }, DpPair, O % ({ Np<I, O, Tile> })]>()
            }
            .tile::<m![{ Hp<I, O, Tile> }], 1, m![
                P,
                { Hp<I, O, Tile> } = 1 #{!} ({ Hp<I, O, Tile> }),
                DpPair,
                O % ({ Np<I, O, Tile> })
            ]>(dp);
            if const { !(KeptOutputs::<I, O, Tile>::SIZE * 2).is_multiple_of(HBM_UNIT) } {
                if const {
                    P::SIZE * 4 <= 256
                        && (PassOutputs::<I, O, Tile>::SIZE * 2).is_multiple_of(4 * HBM_UNIT)
                } {
                    let mut staged: DmTensor<
                        bf16,
                        Chips,
                        DpCluster,
                        m![P # 64, O % ({ Np<I, O, Tile> }) / ({ Symbol<PassChunk<I, O, Tile, 4>> })],
                        m![O % ({ Symbol<PassChunk<I, O, Tile, 4>> })],
                    > = DmTensor::new();
                    kept.view().to_dm_view(&mut device.tdma, staged.view_mut());
                    staged.view().to_hbm_view(&mut device.tdma, tile);
                } else if const {
                    P::SIZE * 2 <= 256
                        && (PassOutputs::<I, O, Tile>::SIZE * 2).is_multiple_of(2 * HBM_UNIT)
                } {
                    let mut staged: DmTensor<
                        bf16,
                        Chips,
                        DpCluster,
                        m![P # 128, O % ({ Np<I, O, Tile> }) / ({ Symbol<PassChunk<I, O, Tile, 2>> })],
                        m![O % ({ Symbol<PassChunk<I, O, Tile, 2>> })],
                    > = DmTensor::new();
                    kept.view().to_dm_view(&mut device.tdma, staged.view_mut());
                    staged.view().to_hbm_view(&mut device.tdma, tile);
                } else {
                    let mut staged: DmTensor<
                        bf16,
                        Chips,
                        DpCluster,
                        m![P # 256],
                        m![O % ({ Np<I, O, Tile> })],
                    > = DmTensor::new();
                    kept.view().to_dm_view(&mut device.tdma, staged.view_mut());
                    staged.view().to_hbm_view(&mut device.tdma, tile);
                }
            } else {
                kept.view().to_hbm_view(&mut device.tdma, tile);
            }
        };

        let half_passes = HalfPasses::<I, O, Tile>::SIZE;
        let mut kept_a: DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, P, Tile>,
            m![P % 8, O % ({ Nr<I, O, Tile> })],
        > = DmTensor::new();
        let mut kept_b: DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, P, Tile>,
            m![P % 8, O % ({ Nr<I, O, Tile> })],
        > = DmTensor::new();
        #[unroll]
        for dp in 0..half_passes - 1 {
            let ws = load_ws(device, &slab.1);
            let next_slab = slab_dp(device, dp + 1);
            if dp % 2 == 0 {
                contract_dp(device, &slab.0, &ws, &mut kept_a);
                store_dp(device, &kept_a, dp);
            } else {
                contract_dp(device, &slab.0, &ws, &mut kept_b);
                store_dp(device, &kept_b, dp);
            }
            slab = next_slab;
        }
        let ws = load_ws(device, &slab.1);
        if (half_passes - 1) % 2 == 0 {
            contract_dp(device, &slab.0, &ws, &mut kept_a);
            store_dp(device, &kept_a, half_passes - 1);
        } else {
            contract_dp(device, &slab.0, &ws, &mut kept_b);
            store_dp(device, &kept_b, half_passes - 1);
        }
    }

    pub(crate) fn forward_c0_dp_small(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![{ Symbol<crate::tensor::axis::Eight> }, I]>,
        output: &mut HbmTensor<bf16, Chips, m![{ Symbol<crate::tensor::axis::Eight> }, O]>,
    ) {
        type P8 = crate::tensor::axis::Eight;
        type P32 = crate::tensor::axis::Rows<32>;
        type Wf<I, O, Tile> = Symbol<Fp8WeightFetchOut<I, O, Tile>>;
        type Cf<I, O, Tile> = Symbol<Fp8CollectOut<I, O, Tile>>;
        type Hp<I, O, Tile> = Symbol<HalfPasses<I, O, Tile>>;
        type DpQuant8<I, O, Tile> = Quantization<
            m![P8, I % ({ Ks<I, O, Tile> }) / 8],
            m![P8, I % ({ Ks<I, O, Tile> }) / 4],
            I,
            m![P8],
            m![O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }), { Cp<I, O, Tile> }],
            m![P8 / 4],
            m![P8 % 4],
        >;
        const {
            assert!(PacketK::<I, O, Tile>::SIZE >= 8);
            assert!(
                Passes::<I, O, Tile>::SIZE >= 2 && Passes::<I, O, Tile>::SIZE.is_multiple_of(2)
            );
            assert!(<Np<I, O, Tile> as M>::SIZE.is_multiple_of(PacketBlock::<I, O, Tile>::SIZE));
            assert!(
                <SliceOutputs<I, O, Tile> as AxisName>::SIZE
                    .is_multiple_of(PacketBlock::<I, O, Tile>::SIZE)
            );
            assert!(<KeptOutputs<I, O, Tile> as AxisName>::SIZE * 4 + 32 <= crate::specialize::VRF);
            assert!((PassOutputs::<I, O, Tile>::SIZE * 2).is_multiple_of(HBM_UNIT));
        }

        let slab_dp = |device: &mut Device,
                       dp: usize|
         -> (
            DmTensor<
                f8e4m3,
                Chips,
                DpCluster,
                Slices<I, O, Tile>,
                m![
                    O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                    I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                    O % ({ Po<I, O, Tile> }),
                    I % ({ Pk<I, O, Tile> })
                ],
            >,
            DmTensor<f32, Chips, DpCluster, DpKept<I, O, P32, Tile>, m![O % ({ Nr<I, O, Tile> })]>,
        ) {
            let codes = unsafe {
                self.codes.view().reshape::<Chips, m![
                    { Hp<I, O, Tile> },
                    DpPair,
                    O % ({ Np<I, O, Tile> }) / ({ Pb<I, O, Tile> }),
                    I / ({ Ks<I, O, Tile> }),
                    O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                    I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                    O % ({ Po<I, O, Tile> }),
                    I % ({ Pk<I, O, Tile> })
                ]>()
            }
            .tile::<m![{ Hp<I, O, Tile> }], 1, m![
                { Hp<I, O, Tile> } = 1 # ({ Hp<I, O, Tile> }),
                DpPair,
                O % ({ Np<I, O, Tile> }) / ({ Pb<I, O, Tile> }),
                I / ({ Ks<I, O, Tile> }),
                O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                O % ({ Po<I, O, Tile> }),
                I % ({ Pk<I, O, Tile> })
            ]>(dp)
            .to_dm(&mut device.tdma);
            let scales = unsafe {
                self.scales
                    .view()
                    .reshape::<Chips, m![{ Hp<I, O, Tile> }, DpPair, O % ({ Np<I, O, Tile> })]>()
            }
            .tile::<m![{ Hp<I, O, Tile> }], 1, m![
                { Hp<I, O, Tile> } = 1 # ({ Hp<I, O, Tile> }),
                DpPair,
                O % ({ Np<I, O, Tile> })
            ]>(dp)
            .to_dm(&mut device.tdma);
            (codes, scales)
        };

        let mut in_dm: DmTensor<
            bf16,
            Chips,
            DpCluster,
            Slices<I, O, Tile>,
            m![P8, I % ({ Ks<I, O, Tile> })],
        > = DmTensor::new();
        input.view().to_dm_view(&mut device.tdma, in_dm.view_mut());
        let mut slab = slab_dp(device, 0);
        let mut qscales: DmTensor<
            f32,
            Chips,
            DpCluster,
            m![O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }), { Cp<I, O, Tile> }],
            m![P8],
        > = DmTensor::new();
        DpQuant8::<I, O, Tile>::scales_f32(&mut device.main, in_dm.view())
            .commit_view(qscales.view_mut());
        let broadcast = unsafe {
            qscales
                .view()
                .reshape::<Chips, DpCluster, Slices<I, O, Tile>, m![P8]>()
        };
        let factors: VrfTensor<f32, Chips, DpCluster, Slices<I, O, Tile>, m![P8]> = device
            .sub
            .begin(broadcast)
            .fetch::<m![1], m![P8]>()
            .collect::<m![1], m![P8]>()
            .to_vrf();
        let mut coded32: DmTensor<
            f8e4m3,
            Chips,
            DpCluster,
            Slices<I, O, Tile>,
            m![P32, I % ({ Ks<I, O, Tile> })],
        > = DmTensor::new();
        #[unroll]
        for t in 0..4 {
            let dst = unsafe {
                coded32
                    .view_mut()
                    .reshape::<Chips, DpCluster, Slices<I, O, Tile>, m![
                        P32 / 8,
                        P8,
                        I % ({ Ks<I, O, Tile> })
                    ]>()
            }
            .tile::<m![P32 / 8], 1, m![P32 / 8 = 1 #{!} 4, P8, I % ({ Ks<I, O, Tile> })]>(t);
            DpQuant8::<I, O, Tile>::rows(&mut device.main, in_dm.view(), &factors).commit_view(dst);
        }
        let register: TrfTensor<
            f8e4m3,
            Chips,
            DpCluster,
            Slices<I, O, Tile>,
            m![P32 % 8],
            m![
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                P32 / ({ Symbol<Fp8FillBlock<I, O, Tile>> }),
                P32 % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8,
                I % ({ Pk<I, O, Tile> })
            ],
        > = device
            .sub
            .begin(coded32.view())
            .fetch::<m![
                P32 % 8,
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                P32 / ({ Symbol<Fp8FillBlock<I, O, Tile>> })
            ], m![P32 % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8, I % ({ Pk<I, O, Tile> })]>(
            )
            .collect::<m![
                P32 % 8,
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                P32 / ({ Symbol<Fp8FillBlock<I, O, Tile>> })
            ], m![P32 % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8, I % ({ Pk<I, O, Tile> })]>(
            )
            .to_trf();
        let qscales_kept: DmTensorView<
            '_,
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, P32, Tile>,
            m![P32 % 8],
        > = unsafe { qscales.view().reshape() };
        let act_scale: VrfTensor<f32, Chips, DpCluster, DpKept<I, O, P32, Tile>, m![P32 % 8]> =
            device
                .sub
                .begin(qscales_kept)
                .fetch::<m![1], m![P32 % 8]>()
                .collect::<m![1], m![P32 % 8]>()
                .to_vrf();

        let load_ws = |device: &mut Device,
                       scale_dm: &DmTensor<
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, P32, Tile>,
            m![O % ({ Nr<I, O, Tile> })],
        >|
         -> VrfTensor<
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, P32, Tile>,
            m![O % ({ Nr<I, O, Tile> }) / 8, O % 8],
        > {
            device
                .sub
                .begin(scale_dm.view())
                .fetch::<m![O % ({ Nr<I, O, Tile> }) / 8], m![O % 8]>()
                .collect::<m![O % ({ Nr<I, O, Tile> }) / 8], m![O % 8]>()
                .to_vrf()
        };

        let contract_dp = |device: &mut Device,
                           codes: &DmTensor<
            f8e4m3,
            Chips,
            DpCluster,
            Slices<I, O, Tile>,
            m![
                O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                O % ({ Po<I, O, Tile> }),
                I % ({ Pk<I, O, Tile> })
            ],
        >,
                           ws: &VrfTensor<
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, P32, Tile>,
            m![O % ({ Nr<I, O, Tile> }) / 8, O % 8],
        >,
                           kept: &mut DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, P32, Tile>,
            m![P32 % 8, O % ({ Nr<I, O, Tile> })],
        >| {
            let sums = device
                .main
                .begin(codes.view())
                .fetch::<
                    m![
                        O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                        I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                        O % ({ Po<I, O, Tile> }) / ({ Wf<I, O, Tile> })
                    ],
                    m![O % ({ Wf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
                >()
                .collect::<
                    m![
                        (O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }), I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> })),
                        O % ({ Po<I, O, Tile> }) / ({ Cf<I, O, Tile> })
                    ],
                    m![O % ({ Cf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
                >()
                .contract_outer::<
                    m![
                        O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                        I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                        P32 / 8
                    ],
                    m![O % ({ Po<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
                    _,
                    _,
                    _,
                >(&register)
                .contract_packet::<m![O % ({ Po<I, O, Tile> })]> ()
                .contract_time::<m![O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }), P32 / 8]>()
                .contract_lane::<DpFolded<I, O, P32, Tile>, m![P32 % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    DpKept<I, O, P32, Tile>,
                    m![O % ({ Nr<I, O, Tile> }) / 8, O % 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![O % ({ Nr<I, O, Tile> }) / 8, O % 8, P32 % 8 / 4],
                    m![P32 % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ws)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &act_scale)
                .vector_widen_concat::<m![O % ({ Nr<I, O, Tile> }) / 8, O % 8], m![P32 % 8]>()
                .vector_final();
            Rounded::tail::<
                _,
                _,
                _,
                _,
                m![P32 % 8],
                m![O % ({ Nr<I, O, Tile> }) / 4, P32 % 8],
                m![O % 4],
                _,
                _,
            >(sums, kept.view_mut());
        };

        let mut store_dp8 = |device: &mut Device,
                             kept: &DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, P32, Tile>,
            m![P32 % 8, O % ({ Nr<I, O, Tile> })],
        >,
                             dp: usize| {
            let kept8 = kept.view().slice_tile::<m![P32 / 8], 1, m![
                O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }),
                O % ({ Ns<I, O, Tile> }) / ({ Nr<I, O, Tile> }),
                P32 / 8 = 1 # 4 # ({ Hr<Tile> } / 8)
            ]>(0);
            let tile = unsafe {
                output
                    .view_mut()
                    .reshape::<Chips, m![P8, { Hp<I, O, Tile> }, DpPair, O % ({ Np<I, O, Tile> })]>(
                    )
            }
            .tile::<m![{ Hp<I, O, Tile> }], 1, m![
                P8,
                { Hp<I, O, Tile> } = 1 #{!} ({ Hp<I, O, Tile> }),
                DpPair,
                O % ({ Np<I, O, Tile> })
            ]>(dp);
            let mut staged: DmTensor<
                bf16,
                Chips,
                DpCluster,
                m![P32 % 8 # 256],
                m![O % ({ Np<I, O, Tile> })],
            > = DmTensor::new();
            kept8.to_dm_view(&mut device.tdma, staged.view_mut());
            let staged8: DmTensorView<
                '_,
                bf16,
                Chips,
                DpCluster,
                m![P8 # 256],
                m![O % ({ Np<I, O, Tile> })],
            > = unsafe { staged.view().reshape() };
            staged8.to_hbm_view(&mut device.tdma, tile);
        };

        let half_passes = HalfPasses::<I, O, Tile>::SIZE;
        let mut kept_a: DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, P32, Tile>,
            m![P32 % 8, O % ({ Nr<I, O, Tile> })],
        > = DmTensor::new();
        let mut kept_b: DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, P32, Tile>,
            m![P32 % 8, O % ({ Nr<I, O, Tile> })],
        > = DmTensor::new();
        #[unroll]
        for dp in 0..half_passes - 1 {
            let ws = load_ws(device, &slab.1);
            let next_slab = slab_dp(device, dp + 1);
            if dp % 2 == 0 {
                contract_dp(device, &slab.0, &ws, &mut kept_a);
                store_dp8(device, &kept_a, dp);
            } else {
                contract_dp(device, &slab.0, &ws, &mut kept_b);
                store_dp8(device, &kept_b, dp);
            }
            slab = next_slab;
        }
        let ws = load_ws(device, &slab.1);
        if (half_passes - 1) % 2 == 0 {
            contract_dp(device, &slab.0, &ws, &mut kept_a);
            store_dp8(device, &kept_a, half_passes - 1);
        } else {
            contract_dp(device, &slab.0, &ws, &mut kept_b);
            store_dp8(device, &kept_b, half_passes - 1);
        }
    }

    pub(crate) fn forward_c0_dp_blocks<R: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![R, I]>,
        output: &mut HbmTensor<bf16, Chips, m![R, O]>,
    ) {
        type P64 = crate::tensor::axis::SixtyFour;
        type Wf<I, O, Tile> = Symbol<Fp8WeightFetchOut<I, O, Tile>>;
        type Cf<I, O, Tile> = Symbol<Fp8CollectOut<I, O, Tile>>;
        type Hp<I, O, Tile> = Symbol<HalfPasses<I, O, Tile>>;
        type DpQuant64<I, O, Tile> = Quantization<
            m![P64, I % ({ Ks<I, O, Tile> }) / 8],
            m![P64, I % ({ Ks<I, O, Tile> }) / 4],
            I,
            m![P64],
            m![O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }), { Cp<I, O, Tile> }],
            m![P64 / 4],
            m![P64 % 4],
        >;
        const {
            assert!(R::SIZE == 128 || R::SIZE == 256);
            assert!(PacketK::<I, O, Tile>::SIZE >= 8);
            assert!(
                Passes::<I, O, Tile>::SIZE >= 2 && Passes::<I, O, Tile>::SIZE.is_multiple_of(2)
            );
            assert!(<Np<I, O, Tile> as M>::SIZE.is_multiple_of(PacketBlock::<I, O, Tile>::SIZE));
            assert!(
                <SliceOutputs<I, O, Tile> as AxisName>::SIZE
                    .is_multiple_of(PacketBlock::<I, O, Tile>::SIZE)
            );
            assert!(<KeptOutputs<I, O, Tile> as AxisName>::SIZE * 4 + 32 <= crate::specialize::VRF);
            assert!((PassOutputs::<I, O, Tile>::SIZE * 2).is_multiple_of(HBM_UNIT));
        }

        let slab_dp = |device: &mut Device,
                       dp: usize|
         -> (
            DmTensor<
                f8e4m3,
                Chips,
                DpCluster,
                Slices<I, O, Tile>,
                m![
                    O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                    I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                    O % ({ Po<I, O, Tile> }),
                    I % ({ Pk<I, O, Tile> })
                ],
            >,
            DmTensor<f32, Chips, DpCluster, DpKept<I, O, P64, Tile>, m![O % ({ Nr<I, O, Tile> })]>,
        ) {
            let codes = unsafe {
                self.codes.view().reshape::<Chips, m![
                    { Hp<I, O, Tile> },
                    DpPair,
                    O % ({ Np<I, O, Tile> }) / ({ Pb<I, O, Tile> }),
                    I / ({ Ks<I, O, Tile> }),
                    O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                    I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                    O % ({ Po<I, O, Tile> }),
                    I % ({ Pk<I, O, Tile> })
                ]>()
            }
            .tile::<m![{ Hp<I, O, Tile> }], 1, m![
                { Hp<I, O, Tile> } = 1 # ({ Hp<I, O, Tile> }),
                DpPair,
                O % ({ Np<I, O, Tile> }) / ({ Pb<I, O, Tile> }),
                I / ({ Ks<I, O, Tile> }),
                O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                O % ({ Po<I, O, Tile> }),
                I % ({ Pk<I, O, Tile> })
            ]>(dp)
            .to_dm(&mut device.tdma);
            let scales = unsafe {
                self.scales
                    .view()
                    .reshape::<Chips, m![{ Hp<I, O, Tile> }, DpPair, O % ({ Np<I, O, Tile> })]>()
            }
            .tile::<m![{ Hp<I, O, Tile> }], 1, m![
                { Hp<I, O, Tile> } = 1 # ({ Hp<I, O, Tile> }),
                DpPair,
                O % ({ Np<I, O, Tile> })
            ]>(dp)
            .to_dm(&mut device.tdma);
            (codes, scales)
        };

        let blocks = R::SIZE / 64;
        let mut all_act: DmTensor<
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, P64, Tile>,
            m![R / 64, P64 % 8],
        > = DmTensor::new();

        let (mut slab, all_coded) = if const {
            (<Np<I, O, Tile> as M>::SIZE / <Ns<I, O, Tile> as M>::SIZE).is_multiple_of(4)
                && <Chunked<I, O, Tile> as AxisName>::SIZE.is_multiple_of(16)
        } {
            type SplitSlices<I, O, Tile> = m![
                O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }) / 4,
                P64 / 16,
                I / ({ Ks<I, O, Tile> })
            ];
            type SplitCopySlices<I, O, Tile> = m![
                O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }) / 4,
                P64 / 16,
                { Cp<I, O, Tile> }
            ];
            type SplitQuant64<I, O, Tile> = Quantization<
                m![P64 % 16, I % ({ Ks<I, O, Tile> }) / 8],
                m![P64 % 16, I % ({ Ks<I, O, Tile> }) / 4],
                I,
                m![P64 % 16],
                SplitCopySlices<I, O, Tile>,
                m![P64 % 16 / 4],
                m![P64 % 4],
            >;
            let mut all_coded: DmTensor<
                f8e4m3,
                Chips,
                DpCluster,
                Slices<I, O, Tile>,
                m![R / 64, P64 % 16 / 2, I % ({ Ks<I, O, Tile> }) / 16, P64 / 16, P64 % 2, I % 16],
            > = DmTensor::new();
            let mut in_split: DmTensor<
                bf16,
                Chips,
                DpCluster,
                SplitSlices<I, O, Tile>,
                m![R / 64, P64 % 16, I % ({ Ks<I, O, Tile> })],
            > = DmTensor::new();
            unsafe { input.view().reshape::<Chips, m![R / 64, P64, I]>() }
                .to_dm_view(&mut device.tdma, in_split.view_mut());
            let slab = slab_dp(device, 0);
            #[unroll]
            for b in 0..blocks {
                let blk_in = in_split.view().tile::<m![R / 64], 1, m![
                    R / 64 = 1 # (R / 64),
                    P64 % 16,
                    I % ({ Ks<I, O, Tile> })
                ]>(b);
                let mut qscales_split: DmTensor<
                    f32,
                    Chips,
                    DpCluster,
                    SplitCopySlices<I, O, Tile>,
                    m![P64 % 16],
                > = DmTensor::new();
                SplitQuant64::<I, O, Tile>::scales_f32(&mut device.main, blk_in.clone())
                    .commit_view(qscales_split.view_mut());
                let bcast_split = unsafe {
                    qscales_split
                        .view()
                        .reshape::<Chips, DpCluster, SplitSlices<I, O, Tile>, m![P64 % 16]>()
                };
                let factors: VrfTensor<
                    f32,
                    Chips,
                    DpCluster,
                    SplitSlices<I, O, Tile>,
                    m![P64 % 16],
                > = device
                    .sub
                    .begin(bcast_split)
                    .fetch::<m![P64 % 16 / 8], m![P64 % 8]>()
                    .collect::<m![P64 % 16 / 8], m![P64 % 8]>()
                    .to_vrf();
                let mut coded_split: DmTensor<
                    f8e4m3,
                    Chips,
                    DpCluster,
                    SplitSlices<I, O, Tile>,
                    m![P64 % 16, I % ({ Ks<I, O, Tile> })],
                > = DmTensor::new();
                SplitQuant64::<I, O, Tile>::rows(&mut device.main, blk_in, &factors)
                    .commit_view(coded_split.view_mut());
                device
                    .main
                    .begin(coded_split.view())
                    .fetch::<m![P64 % 16 / 2, I % ({ Ks<I, O, Tile> }) / 16], m![P64 % 2, I % 16]>()
                    .switch::<
                        Slices<I, O, Tile>,
                        m![P64 % 16 / 2, I % ({ Ks<I, O, Tile> }) / 16, P64 / 16],
                    >(SwitchConfig::Broadcast1 {
                        slice1: 4,
                        slice0: CopyParts::<I, O, Tile>::SIZE,
                    })
                    .collect::<
                        m![P64 % 16 / 2, I % ({ Ks<I, O, Tile> }) / 16, P64 / 16],
                        m![P64 % 2, I % 16],
                    >()
                    .commit_trim::<m![P64 % 2, I % 16]>()
                    .commit_view(all_coded.view_mut().tile::<m![R / 64], 1, m![
                        R / 64 = 1 #{!} (R / 64),
                        P64 % 16 / 2,
                        I % ({ Ks<I, O, Tile> }) / 16,
                        P64 / 16,
                        P64 % 2,
                        I % 16
                    ]>(b));
                let qscales_bcast: DmTensor<
                    f32,
                    Chips,
                    DpCluster,
                    m![O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }), { Cp<I, O, Tile> }],
                    m![P64 % 16 / 8, P64 / 16, P64 % 8],
                > = device
                    .main
                    .begin(qscales_split.view())
                    .fetch::<m![P64 % 16 / 8], m![P64 % 8]>()
                    .switch::<
                        m![O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }), { Cp<I, O, Tile> }],
                        m![P64 % 16 / 8, P64 / 16],
                    >(SwitchConfig::Broadcast1 {
                        slice1: 4,
                        slice0: CopyParts::<I, O, Tile>::SIZE,
                    })
                    .collect::<m![P64 % 16 / 8, P64 / 16], m![P64 % 8]>()
                    .commit_trim::<m![P64 % 8]>()
                    .commit();
                qscales_bcast
                    .view()
                    .slice_tile::<m![{ Cp<I, O, Tile> }], 1, m![
                        O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }),
                        { Cp<I, O, Tile> } = 1 # ({ Cp<I, O, Tile> })
                    ]>(0)
                    .to_dm_view(
                        &mut device.tdma,
                        all_act
                            .view_mut()
                            .tile::<m![R / 64], 1, m![R / 64 = 1 #{!} (R / 64), P64 % 8]>(b),
                    );
            }
            (slab, all_coded)
        } else {
            let mut all_coded_raw: DmTensor<
                f8e4m3,
                Chips,
                DpCluster,
                Slices<I, O, Tile>,
                m![R / 64, P64, I % ({ Ks<I, O, Tile> })],
            > = DmTensor::new();
            let mut in_dm: DmTensor<
                bf16,
                Chips,
                DpCluster,
                Slices<I, O, Tile>,
                m![P64, I % ({ Ks<I, O, Tile> })],
            > = DmTensor::new();
            let slab = slab_dp(device, 0);
            #[unroll]
            for b in 0..blocks {
                unsafe { input.view().reshape::<Chips, m![R / 64, P64, I]>() }
                    .tile::<m![R / 64], 1, m![R / 64 = 1 # (R / 64), P64, I]>(b)
                    .to_dm_view(&mut device.tdma, in_dm.view_mut());
                let mut qscales: DmTensor<
                    f32,
                    Chips,
                    DpCluster,
                    m![O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }), { Cp<I, O, Tile> }],
                    m![P64],
                > = DmTensor::new();
                DpQuant64::<I, O, Tile>::scales_f32(&mut device.main, in_dm.view())
                    .commit_view(qscales.view_mut());
                let broadcast = unsafe {
                    qscales
                        .view()
                        .reshape::<Chips, DpCluster, Slices<I, O, Tile>, m![P64]>()
                };
                let factors: VrfTensor<f32, Chips, DpCluster, Slices<I, O, Tile>, m![P64]> = device
                    .sub
                    .begin(broadcast)
                    .fetch::<m![P64 / 8], m![P64 % 8]>()
                    .collect::<m![P64 / 8], m![P64 % 8]>()
                    .to_vrf();
                DpQuant64::<I, O, Tile>::rows(&mut device.main, in_dm.view(), &factors)
                    .commit_view(all_coded_raw.view_mut().tile::<m![R / 64], 1, m![
                        R / 64 = 1 #{!} (R / 64),
                        P64,
                        I % ({ Ks<I, O, Tile> })
                    ]>(b));
                qscales
                    .view()
                    .slice_tile::<m![{ Cp<I, O, Tile> }], 1, m![
                        O % ({ Np<I, O, Tile> }) / ({ Ns<I, O, Tile> }),
                        { Cp<I, O, Tile> } = 1 # ({ Cp<I, O, Tile> })
                    ]>(0)
                    .to_dm_view(
                        &mut device.tdma,
                        all_act
                            .view_mut()
                            .tile::<m![R / 64], 1, m![R / 64 = 1 #{!} (R / 64), P64 % 8]>(b),
                    );
            }
            let all_coded: DmTensor<
                f8e4m3,
                Chips,
                DpCluster,
                Slices<I, O, Tile>,
                m![R / 64, P64 % 16 / 2, I % ({ Ks<I, O, Tile> }) / 16, P64 / 16, P64 % 2, I % 16],
            > = all_coded_raw.to_dm(&mut device.tdma);
            (slab, all_coded)
        };

        let load_ws = |device: &mut Device,
                       scale_dm: &DmTensor<
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, P64, Tile>,
            m![O % ({ Nr<I, O, Tile> })],
        >|
         -> VrfTensor<
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, P64, Tile>,
            m![O % ({ Nr<I, O, Tile> }) / 8, O % 8],
        > {
            device
                .sub
                .begin(scale_dm.view())
                .fetch::<m![O % ({ Nr<I, O, Tile> }) / 8], m![O % 8]>()
                .collect::<m![O % ({ Nr<I, O, Tile> }) / 8], m![O % 8]>()
                .to_vrf()
        };

        let mut store_blk = |device: &mut Device,
                             kept: &DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, P64, Tile>,
            m![P64 % 8, O % ({ Nr<I, O, Tile> })],
        >,
                             b: usize,
                             dp: usize| {
            let tile = unsafe {
                output.view_mut().reshape::<Chips, m![
                    R / 64,
                    P64,
                    { Hp<I, O, Tile> },
                    DpPair,
                    O % ({ Np<I, O, Tile> })
                ]>()
            }
            .tile::<m![R / 64], 1, m![
                R / 64 = 1 #{!} (R / 64),
                P64,
                { Hp<I, O, Tile> },
                DpPair,
                O % ({ Np<I, O, Tile> })
            ]>(b)
            .tile::<m![{ Hp<I, O, Tile> }], 1, m![
                R / 64 = 1 #{!} (R / 64),
                P64,
                { Hp<I, O, Tile> } = 1 #{!} ({ Hp<I, O, Tile> }),
                DpPair,
                O % ({ Np<I, O, Tile> })
            ]>(dp);
            if const { !(KeptOutputs::<I, O, Tile>::SIZE * 2).is_multiple_of(HBM_UNIT) } {
                if const { (PassOutputs::<I, O, Tile>::SIZE * 2).is_multiple_of(4 * HBM_UNIT) } {
                    let mut staged: DmTensor<
                        bf16,
                        Chips,
                        DpCluster,
                        m![P64 # 64, O % ({ Np<I, O, Tile> }) / ({ Symbol<PassChunk<I, O, Tile, 4>> })],
                        m![O % ({ Symbol<PassChunk<I, O, Tile, 4>> })],
                    > = DmTensor::new();
                    kept.view().to_dm_view(&mut device.tdma, staged.view_mut());
                    staged.view().to_hbm_view(&mut device.tdma, tile);
                } else if const { (PassOutputs::<I, O, Tile>::SIZE * 2).is_multiple_of(2 * HBM_UNIT) }
                {
                    let mut staged: DmTensor<
                        bf16,
                        Chips,
                        DpCluster,
                        m![P64 # 128, O % ({ Np<I, O, Tile> }) / ({ Symbol<PassChunk<I, O, Tile, 2>> })],
                        m![O % ({ Symbol<PassChunk<I, O, Tile, 2>> })],
                    > = DmTensor::new();
                    kept.view().to_dm_view(&mut device.tdma, staged.view_mut());
                    staged.view().to_hbm_view(&mut device.tdma, tile);
                } else {
                    let mut staged: DmTensor<
                        bf16,
                        Chips,
                        DpCluster,
                        m![P64 # 256],
                        m![O % ({ Np<I, O, Tile> })],
                    > = DmTensor::new();
                    kept.view().to_dm_view(&mut device.tdma, staged.view_mut());
                    staged.view().to_hbm_view(&mut device.tdma, tile);
                }
            } else {
                kept.view().to_hbm_view(&mut device.tdma, tile);
            }
        };

        let contract_blk = |device: &mut Device,
                            codes: &DmTensor<
            f8e4m3,
            Chips,
            DpCluster,
            Slices<I, O, Tile>,
            m![
                O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                O % ({ Po<I, O, Tile> }),
                I % ({ Pk<I, O, Tile> })
            ],
        >,
                            ws: &VrfTensor<
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, P64, Tile>,
            m![O % ({ Nr<I, O, Tile> }) / 8, O % 8],
        >,
                            b: usize,
                            kept: &mut DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, P64, Tile>,
            m![P64 % 8, O % ({ Nr<I, O, Tile> })],
        >| {
            let reg: TrfTensor<
                f8e4m3,
                Chips,
                DpCluster,
                Slices<I, O, Tile>,
                m![P64 % 8],
                m![
                    I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                    P64 / ({ Symbol<Fp8FillBlock<I, O, Tile>> }),
                    P64 % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8,
                    I % ({ Pk<I, O, Tile> })
                ],
            > = device
                .sub
                .begin(all_coded.view().tile::<m![R / 64], 1, m![
                    R / 64 = 1 # (R / 64),
                    P64 % 16 / 2,
                    I % ({ Ks<I, O, Tile> }) / 16,
                    P64 / 16,
                    P64 % 2,
                    I % 16
                ]>(b))
                .fetch::<m![
                    P64 % 8,
                    I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                    P64 / ({ Symbol<Fp8FillBlock<I, O, Tile>> })
                ], m![P64 % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8, I % ({ Pk<I, O, Tile> })]>(
                )
                .collect::<m![
                    P64 % 8,
                    I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                    P64 / ({ Symbol<Fp8FillBlock<I, O, Tile>> })
                ], m![P64 % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8, I % ({ Pk<I, O, Tile> })]>(
                )
                .to_trf();
            let act: VrfTensor<f32, Chips, DpCluster, DpKept<I, O, P64, Tile>, m![P64 % 8]> =
                device
                    .sub
                    .begin(
                        all_act
                            .view()
                            .tile::<m![R / 64], 1, m![R / 64 = 1 # (R / 64), P64 % 8]>(b),
                    )
                    .fetch::<m![1], m![P64 % 8]>()
                    .collect::<m![1], m![P64 % 8]>()
                    .to_vrf();
            let sums = device
                .main
                .begin(codes.view())
                .fetch::<
                    m![
                        O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                        I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                        O % ({ Po<I, O, Tile> }) / ({ Wf<I, O, Tile> })
                    ],
                    m![O % ({ Wf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
                >()
                .collect::<
                    m![
                        (O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }), I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> })),
                        O % ({ Po<I, O, Tile> }) / ({ Cf<I, O, Tile> })
                    ],
                    m![O % ({ Cf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
                >()
                .contract_outer::<
                    m![
                        O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                        I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                        P64 / 8
                    ],
                    m![O % ({ Po<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
                    _,
                    _,
                    _,
                >(&reg)
                .contract_packet::<m![O % ({ Po<I, O, Tile> })]> ()
                .contract_time::<m![O % ({ Ns<I, O, Tile> }) / ({ Po<I, O, Tile> }), P64 / 8]>()
                .contract_lane::<DpFolded<I, O, P64, Tile>, m![P64 % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    DpKept<I, O, P64, Tile>,
                    m![O % ({ Nr<I, O, Tile> }) / 8, O % 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![O % ({ Nr<I, O, Tile> }) / 8, O % 8, P64 % 8 / 4],
                    m![P64 % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ws)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &act)
                .vector_widen_concat::<m![O % ({ Nr<I, O, Tile> }) / 8, O % 8], m![P64 % 8]>()
                .vector_final();
            Rounded::tail::<
                _,
                _,
                _,
                _,
                m![P64 % 8],
                m![O % ({ Nr<I, O, Tile> }) / 4, P64 % 8],
                m![O % 4],
                _,
                _,
            >(sums, kept.view_mut());
        };

        let half_passes = HalfPasses::<I, O, Tile>::SIZE;
        let mut kept_a: DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, P64, Tile>,
            m![P64 % 8, O % ({ Nr<I, O, Tile> })],
        > = DmTensor::new();
        let mut kept_b: DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, P64, Tile>,
            m![P64 % 8, O % ({ Nr<I, O, Tile> })],
        > = DmTensor::new();
        #[unroll]
        for dp in 0..half_passes - 1 {
            let ws = load_ws(device, &slab.1);
            let next_slab = slab_dp(device, dp + 1);
            #[unroll]
            for b in 0..blocks {
                if b % 2 == 0 {
                    contract_blk(device, &slab.0, &ws, b, &mut kept_a);
                    store_blk(device, &kept_a, b, dp);
                } else {
                    contract_blk(device, &slab.0, &ws, b, &mut kept_b);
                    store_blk(device, &kept_b, b, dp);
                }
            }
            slab = next_slab;
        }
        let ws = load_ws(device, &slab.1);
        #[unroll]
        for b in 0..blocks {
            if b % 2 == 0 {
                contract_blk(device, &slab.0, &ws, b, &mut kept_a);
                store_blk(device, &kept_a, b, half_passes - 1);
            } else {
                contract_blk(device, &slab.0, &ws, b, &mut kept_b);
                store_blk(device, &kept_b, b, half_passes - 1);
            }
        }
    }
}

impl<I: AxisName, O: AxisName, Chips: M> PackedFp8<'_, I, O, Chips> {
    fn forward_c0_dp_pad_with<P: AxisName, Pad: AxisName>(
        &self,
        device: &mut Device,
        slab_first: bool,
        load_in_dm: impl FnOnce(
            &mut Device,
            &mut DmTensor<
                bf16,
                Chips,
                DpCluster,
                Slices<I, O, DefaultTile>,
                m![Pad, I % ({ Ks<I, O, DefaultTile> })],
            >,
        ),
        mut on_pass: impl FnMut(
            &mut Device,
            &DmTensor<
                bf16,
                Chips,
                DpCluster,
                DpKept<I, O, Pad>,
                m![Pad % 8, O % ({ Nr<I, O, DefaultTile> })],
            >,
            usize,
        ),
    ) {
        type Wf<I, O> = Symbol<Fp8WeightFetchOut<I, O, DefaultTile>>;
        type Cf<I, O> = Symbol<Fp8CollectOut<I, O, DefaultTile>>;
        type Hp<I, O> = Symbol<SafeDpHalfPasses<I, O>>;
        type Dpp<I, O> = Symbol<SafeDpPair<I, O>>;
        type Dfb<I, O> = Symbol<Fp8FillBlock<I, O>>;
        type DpQuant<I, O, Pad> = Quantization<
            m![Pad, I % ({ Ks<I, O, DefaultTile> }) / 8],
            m![Pad, I % ({ Ks<I, O, DefaultTile> }) / 4],
            I,
            m![Pad],
            m![O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }), { Cp<I, O, DefaultTile> }],
            m![Pad / 4],
            m![Pad % 4],
        >;
        assert!(P::SIZE == 8 || P::SIZE == 32);
        assert!(Pad::SIZE >= P::SIZE && Pad::SIZE.is_multiple_of(8));
        assert!(
            Passes::<I, O, DefaultTile>::SIZE >= 2
                && Passes::<I, O, DefaultTile>::SIZE.is_multiple_of(2)
        );
        const {
            assert!(PacketK::<I, O>::SIZE >= 8);
            assert!(<Np<I, O, DefaultTile> as M>::SIZE.is_multiple_of(PacketBlock::<I, O>::SIZE));
            assert!(
                <SliceOutputs<I, O, DefaultTile> as AxisName>::SIZE
                    .is_multiple_of(PacketBlock::<I, O>::SIZE)
            );
            assert!(
                <KeptOutputs<I, O, DefaultTile> as AxisName>::SIZE * 4 + 32
                    <= crate::specialize::VRF
            );
            assert!((PassOutputs::<I, O, DefaultTile>::SIZE * 2).is_multiple_of(HBM_UNIT));
        }

        let slab_dp = |device: &mut Device,
                       dp: usize|
         -> (
            DmTensor<
                f8e4m3,
                Chips,
                DpCluster,
                Slices<I, O, DefaultTile>,
                m![
                    O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                    I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                    O % ({ Po<I, O, DefaultTile> }),
                    I % ({ Pk<I, O, DefaultTile> })
                ],
            >,
            DmTensor<f32, Chips, DpCluster, DpKept<I, O, Pad>, m![O % ({ Nr<I, O, DefaultTile> })]>,
        ) {
            // SAFETY: `O == HalfPasses * 2 * Np`, matching the two-cluster weight pass order.
            let scales = unsafe {
                self.scales
                    .view()
                    .reshape::<Chips, m![{ Hp<I, O> }, { Dpp<I, O> }, O % ({ Np<I, O, DefaultTile> })]>()
            }
            .tile::<m![{ Hp<I, O> }], 1, m![
                { Hp<I, O> } = 1 # ({ Hp<I, O> }),
                { Dpp<I, O> },
                O % ({ Np<I, O, DefaultTile> })
            ]>(dp)
            .to_dm(&mut device.tdma);
            // SAFETY: `O / Np == HalfPasses * 2`, grouping two consecutive passes across the two clusters.
            let codes = unsafe {
                self.codes.view().reshape::<Chips, m![
                    { Hp<I, O> },
                    { Dpp<I, O> },
                    O % ({ Np<I, O, DefaultTile> }) / ({ Pb<I, O, DefaultTile> }),
                    I / ({ Ks<I, O, DefaultTile> }),
                    O % ({ Pb<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                    I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                    O % ({ Po<I, O, DefaultTile> }),
                    I % ({ Pk<I, O, DefaultTile> })
                ]>()
            }
            .tile::<m![{ Hp<I, O> }], 1, m![
                { Hp<I, O> } = 1 # ({ Hp<I, O> }),
                { Dpp<I, O> },
                O % ({ Np<I, O, DefaultTile> }) / ({ Pb<I, O, DefaultTile> }),
                I / ({ Ks<I, O, DefaultTile> }),
                O % ({ Pb<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                O % ({ Po<I, O, DefaultTile> }),
                I % ({ Pk<I, O, DefaultTile> })
            ]>(dp)
            .to_dm(&mut device.tdma);
            (codes, scales)
        };

        let mut in_dm: DmTensor<
            bf16,
            Chips,
            DpCluster,
            Slices<I, O, DefaultTile>,
            m![Pad, I % ({ Ks<I, O, DefaultTile> })],
        > = DmTensor::new();
        let mut slab = if slab_first {
            let s = slab_dp(device, 0);
            load_in_dm(device, &mut in_dm);
            s
        } else {
            load_in_dm(device, &mut in_dm);
            slab_dp(device, 0)
        };

        let mut qscales: DmTensor<
            f32,
            Chips,
            DpCluster,
            m![O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }), { Cp<I, O, DefaultTile> }],
            m![Pad],
        > = DmTensor::new();
        DpQuant::<I, O, Pad>::scales_f32(&mut device.main, in_dm.view())
            .commit_view(qscales.view_mut());

        // SAFETY: every K-group slice holds the same reduced per-row dynamic scale.
        let broadcast = unsafe {
            qscales
                .view()
                .reshape::<Chips, DpCluster, Slices<I, O, DefaultTile>, m![Pad]>()
        };
        let factors: VrfTensor<f32, Chips, DpCluster, Slices<I, O, DefaultTile>, m![Pad]> = device
            .sub
            .begin(broadcast)
            .fetch::<m![Pad / 8], m![Pad % 8]>()
            .collect::<m![Pad / 8], m![Pad % 8]>()
            .to_vrf();
        let mut coded: DmTensor<
            f8e4m3,
            Chips,
            DpCluster,
            Slices<I, O, DefaultTile>,
            m![Pad, I % ({ Ks<I, O, DefaultTile> })],
        > = DmTensor::new();
        DpQuant::<I, O, Pad>::rows(&mut device.main, in_dm.view(), &factors)
            .commit_view(coded.view_mut());
        let register: TrfTensor<
            f8e4m3,
            Chips,
            DpCluster,
            Slices<I, O, DefaultTile>,
            m![Pad % 8],
            m![
                I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                Pad / ({ Dfb<I, O> }),
                Pad % ({ Dfb<I, O> }) / 8,
                I % ({ Pk<I, O, DefaultTile> })
            ],
        > = device
            .sub
            .begin(coded.view())
            .fetch::<m![
                Pad % 8,
                I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                Pad / ({ Dfb<I, O> })
            ], m![Pad % ({ Dfb<I, O> }) / 8, I % ({ Pk<I, O, DefaultTile> })]>()
            .collect::<m![
                Pad % 8,
                I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                Pad / ({ Dfb<I, O> })
            ], m![Pad % ({ Dfb<I, O> }) / 8, I % ({ Pk<I, O, DefaultTile> })]>()
            .to_trf();
        let mut act_scales_dm: DmTensor<f32, Chips, DpCluster, DpKept<I, O, Pad>, m![Pad % 8]> =
            DmTensor::new();
        qscales
            .view()
            .slice_tile::<m![{ Cp<I, O, DefaultTile> }], 1, m![
                O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }),
                { Cp<I, O, DefaultTile> } = 1 # ({ Cp<I, O, DefaultTile> })
            ]>(0)
            .to_dm_view(&mut device.tdma, act_scales_dm.view_mut());
        let act_scale: VrfTensor<f32, Chips, DpCluster, DpKept<I, O, Pad>, m![Pad % 8]> = device
            .sub
            .begin(act_scales_dm.view())
            .fetch::<m![1], m![Pad % 8]>()
            .collect::<m![1], m![Pad % 8]>()
            .to_vrf();

        let load_ws = |device: &mut Device,
                       scale_dm: &DmTensor<
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, Pad>,
            m![O % ({ Nr<I, O, DefaultTile> })],
        >|
         -> VrfTensor<
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, Pad>,
            m![O % ({ Nr<I, O, DefaultTile> }) / 8, O % 8],
        > {
            device
                .sub
                .begin(scale_dm.view())
                .fetch::<m![O % ({ Nr<I, O, DefaultTile> }) / 8], m![O % 8]>()
                .collect::<m![O % ({ Nr<I, O, DefaultTile> }) / 8], m![O % 8]>()
                .to_vrf()
        };

        let contract_dp = |device: &mut Device,
                           codes: &DmTensor<
            f8e4m3,
            Chips,
            DpCluster,
            Slices<I, O, DefaultTile>,
            m![
                O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                O % ({ Po<I, O, DefaultTile> }),
                I % ({ Pk<I, O, DefaultTile> })
            ],
        >,
                           ws: &VrfTensor<
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, Pad>,
            m![O % ({ Nr<I, O, DefaultTile> }) / 8, O % 8],
        >,
                           kept: &mut DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, Pad>,
            m![Pad % 8, O % ({ Nr<I, O, DefaultTile> })],
        >| {
            let sums = device
                .main
                .begin(codes.view())
                .fetch::<
                    m![
                        O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                        I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                        O % ({ Po<I, O, DefaultTile> }) / ({ Wf<I, O> })
                    ],
                    m![O % ({ Wf<I, O> }), I % ({ Pk<I, O, DefaultTile> })],
                >()
                .collect::<
                    m![
                        (O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }), I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> })),
                        O % ({ Po<I, O, DefaultTile> }) / ({ Cf<I, O> })
                    ],
                    m![O % ({ Cf<I, O> }), I % ({ Pk<I, O, DefaultTile> })],
                >()
                .contract_outer::<
                    m![
                        O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                        I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                        Pad / 8
                    ],
                    m![O % ({ Po<I, O, DefaultTile> }), I % ({ Pk<I, O, DefaultTile> })],
                    _,
                    _,
                    _,
                >(&register)
                .contract_packet::<m![O % ({ Po<I, O, DefaultTile> })]>()
                .contract_time::<m![O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }), Pad / 8]>()
                .contract_lane::<DpFolded<I, O, Pad>, m![Pad % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    DpKept<I, O, Pad>,
                    m![O % ({ Nr<I, O, DefaultTile> }) / 8, O % 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![O % ({ Nr<I, O, DefaultTile> }) / 8, O % 8, Pad % 8 / 4],
                    m![Pad % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ws)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &act_scale)
                .vector_widen_concat::<m![O % ({ Nr<I, O, DefaultTile> }) / 8, O % 8], m![Pad % 8]>()
                .vector_final();
            Rounded::tail::<
                _,
                _,
                _,
                _,
                m![Pad % 8],
                m![O % ({ Nr<I, O, DefaultTile> }) / 4, Pad % 8],
                m![O % 4],
                _,
                _,
            >(sums, kept.view_mut());
        };

        let half_passes = HalfPasses::<I, O, DefaultTile>::SIZE;
        let mut kept_a: DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, Pad>,
            m![Pad % 8, O % ({ Nr<I, O, DefaultTile> })],
        > = DmTensor::new();
        let mut kept_b: DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, Pad>,
            m![Pad % 8, O % ({ Nr<I, O, DefaultTile> })],
        > = DmTensor::new();
        if const { HalfPasses::<I, O, DefaultTile>::SIZE == 1 } {
            let ws = load_ws(device, &slab.1);
            contract_dp(device, &slab.0, &ws, &mut kept_a);
            on_pass(device, &kept_a, 0);
        } else {
            let ws0 = load_ws(device, &slab.1);
            let mut next_slab = slab_dp(device, 1);
            contract_dp(device, &slab.0, &ws0, &mut kept_a);
            slab = next_slab;
            #[unroll]
            for dp in 1..half_passes - 1 {
                let ws = load_ws(device, &slab.1);
                next_slab = slab_dp(device, dp + 1);
                if dp % 2 == 1 {
                    contract_dp(device, &slab.0, &ws, &mut kept_b);
                    on_pass(device, &kept_a, dp - 1);
                } else {
                    contract_dp(device, &slab.0, &ws, &mut kept_a);
                    on_pass(device, &kept_b, dp - 1);
                }
                slab = next_slab;
            }
            let last = half_passes - 1;
            let ws = load_ws(device, &slab.1);
            if last % 2 == 1 {
                contract_dp(device, &slab.0, &ws, &mut kept_b);
                on_pass(device, &kept_a, last - 1);
                on_pass(device, &kept_b, last);
            } else {
                contract_dp(device, &slab.0, &ws, &mut kept_a);
                on_pass(device, &kept_b, last - 1);
                on_pass(device, &kept_a, last);
            }
        }
    }

    fn load_hbm_dp_in<P: AxisName, Pad: AxisName>(
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![P, I]>,
        in_dm: &mut DmTensor<
            bf16,
            Chips,
            DpCluster,
            Slices<I, O, DefaultTile>,
            m![Pad, I % ({ Ks<I, O, DefaultTile> })],
        >,
    ) {
        // SAFETY: `DpTake<P> # Pad` occupies `Pad` row slots matching `in_dm`; trailing slots are unused.
        let dst = unsafe {
            in_dm.view_mut().reshape::<
                Chips,
                DpCluster,
                Slices<I, O, DefaultTile>,
                m![{ Dpt<P> } # Pad, I % ({ Ks<I, O, DefaultTile> })],
            >()
        };
        // SAFETY: `P` splits into `P / DpTake<P>` tiles of `DpTake<P>` rows (`1` when `P <= 32`).
        unsafe {
            input
                .view()
                .reshape::<Chips, m![P / ({ Dpt<P> }), { Dpt<P> }, I]>()
        }
        .tile::<m![P / ({ Dpt<P> })], 1, m![
            P / ({ Dpt<P> }) = 1 # (P / ({ Dpt<P> })),
            { Dpt<P> },
            I
        ]>(0)
        .to_dm_view(&mut device.tdma, dst);
    }

    fn store_hbm_dp_pass<P: AxisName, Pad: AxisName>(
        device: &mut Device,
        kept: &DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, Pad>,
            m![Pad % 8, O % ({ Nr<I, O, DefaultTile> })],
        >,
        dp: usize,
        output: &mut HbmTensor<bf16, Chips, m![P, O]>,
    ) {
        type Hp<I, O> = Symbol<SafeDpHalfPasses<I, O>>;
        type Dpp<I, O> = Symbol<SafeDpPair<I, O>>;
        // SAFETY: `O == HalfPasses * 2 * Np`, matching the two-cluster pass tile order.
        let tile = unsafe {
            output.view_mut().reshape::<Chips, m![
                P / ({ Dpt<P> }),
                { Dpt<P> },
                { Hp<I, O> },
                { Dpp<I, O> },
                O % ({ Np<I, O, DefaultTile> })
            ]>()
        }
        .tile::<m![P / ({ Dpt<P> })], 1, m![
            P / ({ Dpt<P> }) = 1 #{!} (P / ({ Dpt<P> })),
            { Dpt<P> },
            { Hp<I, O> },
            { Dpp<I, O> },
            O % ({ Np<I, O, DefaultTile> })
        ]>(0)
        .tile::<m![{ Hp<I, O> }], 1, m![
            P / ({ Dpt<P> }) = 1 #{!} (P / ({ Dpt<P> })),
            { Dpt<P> },
            { Hp<I, O> } = 1 #{!} ({ Hp<I, O> }),
            { Dpp<I, O> },
            O % ({ Np<I, O, DefaultTile> })
        ]>(dp);
        // SAFETY: first `DpTake<P> / 8` slice groups of `Pad / 8` hold rows `0..DpTake<P>` in order.
        let kept_live = unsafe {
            kept.view().reshape::<Chips, DpCluster, m![
                O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }),
                O % ({ Ns<I, O, DefaultTile> }) / ({ Nr<I, O, DefaultTile> }),
                Pad / ({ Dpt<P> }),
                { Dpt<P> } / 8 # ({ Hr<DefaultTile> } / 8 / (Pad / ({ Dpt<P> })))
            ], m![{ Dpt<P> } % 8, O % ({ Nr<I, O, DefaultTile> })]>()
        }
        .slice_tile::<m![Pad / ({ Dpt<P> })], 1, m![
            O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }),
            O % ({ Ns<I, O, DefaultTile> }) / ({ Nr<I, O, DefaultTile> }),
            Pad / ({ Dpt<P> }) = 1 # (Pad / ({ Dpt<P> })),
            { Dpt<P> } / 8 # ({ Hr<DefaultTile> } / 8 / (Pad / ({ Dpt<P> })))
        ]>(0);
        if const { !(KeptOutputs::<I, O, DefaultTile>::SIZE * 2).is_multiple_of(HBM_UNIT) } {
            let mut staged: DmTensor<
                bf16,
                Chips,
                DpCluster,
                m![{ Dpt<P> } # 256],
                m![O % ({ Np<I, O, DefaultTile> })],
            > = DmTensor::new();
            kept_live.to_dm_view(&mut device.tdma, staged.view_mut());
            staged.view().to_hbm_view(&mut device.tdma, tile);
        } else {
            kept_live.to_hbm_view(&mut device.tdma, tile);
        }
    }

    pub(crate) fn forward_c0_dp_pad<P: AxisName, Pad: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![P, I]>,
        output: &mut HbmTensor<bf16, Chips, m![P, O]>,
    ) {
        self.forward_c0_dp_pad_with::<P, Pad>(
            device,
            false,
            |device, in_dm| Self::load_hbm_dp_in::<P, Pad>(device, input, in_dm),
            |device, kept, dp| Self::store_hbm_dp_pass::<P, Pad>(device, kept, dp, output),
        );
    }

    pub(crate) fn forward_small_kept_dm<P: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![P, I]>,
    ) -> SmallDpKept<I, O, P, Chips> {
        type Hp<I, O> = Symbol<SafeDpHalfPasses<I, O>>;
        type Pad<I, O, P> = DpPad<I, O, P>;
        assert!(P::SIZE == 8);
        let mut kept_all: SmallDpKeptDm<I, O, Chips, DpPad8> = DmTensor::new();
        self.forward_c0_dp_pad_with::<P, Pad<I, O, P>>(
            device,
            false,
            |device, in_dm| Self::load_hbm_dp_in::<P, Pad<I, O, P>>(device, input, in_dm),
            |device, kept, dp| {
                // SAFETY: first slice group of `DpPad<I, O, P> / 8` holds live rows `0..8`.
                let kept_live = unsafe {
                    kept.view().reshape::<Chips, DpCluster, m![
                        O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }),
                        O % ({ Ns<I, O, DefaultTile> }) / ({ Nr<I, O, DefaultTile> }),
                        { Symbol<Pad<I, O, P>> } / DpPad8,
                        DpPad8 / 8 # ({ Hr<DefaultTile> } / 8 / ({ Symbol<Pad<I, O, P>> } / DpPad8))
                    ], m![DpPad8 % 8, O % ({ Nr<I, O, DefaultTile> })]>(
                    )
                }
                .slice_tile::<m![{ Symbol<Pad<I, O, P>> } / DpPad8], 1, m![
                    O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }),
                    O % ({ Ns<I, O, DefaultTile> }) / ({ Nr<I, O, DefaultTile> }),
                    { Symbol<Pad<I, O, P>> } / DpPad8 = 1 # ({ Symbol<Pad<I, O, P>> } / DpPad8),
                    DpPad8 / 8 # ({ Hr<DefaultTile> } / 8 / ({ Symbol<Pad<I, O, P>> } / DpPad8))
                ]>(0);
                let dst = kept_all.view_mut().tile::<m![{ Hp<I, O> }], 1, m![
                    { Hp<I, O> } = 1 #{!} ({ Hp<I, O> }),
                    DpPad8 % 8,
                    O % ({ Nr<I, O, DefaultTile> })
                ]>(dp);
                kept_live.to_dm_view(&mut device.tdma, dst);
            },
        );
        SmallDpKept(kept_all, PhantomData)
    }

    pub(crate) fn forward_small_from_dm<P: AxisName>(
        &self,
        device: &mut Device,
        load_in_dm: impl FnOnce(&mut Device, &mut SmallDpInDm<I, O, P, Chips>),
        output: &mut HbmTensor<bf16, Chips, m![P, O]>,
    ) {
        type Pad<I, O, P> = DpPad<I, O, P>;
        assert!(P::SIZE == 8);
        self.forward_c0_dp_pad_with::<P, Pad<I, O, P>>(
            device,
            true,
            load_in_dm,
            |device, kept, dp| Self::store_hbm_dp_pass::<P, Pad<I, O, P>>(device, kept, dp, output),
        );
    }

    pub(crate) fn forward_small<P: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![P, I]>,
        output: &mut HbmTensor<bf16, Chips, m![P, O]>,
    ) {
        if const { P::SIZE == 64 } {
            self.forward_c0_single(device, input, output);
        } else if const {
            (P::SIZE == 8 || P::SIZE == 32)
                && Passes::<I, O, DefaultTile>::SIZE >= 2
                && Passes::<I, O, DefaultTile>::SIZE.is_multiple_of(2)
                && Passes::<I, O, DefaultTile>::SIZE <= 32
        } {
            self.forward_c0_dp_pad::<P, DpPad<I, O, P>>(device, input, output);
        } else {
            self.forward_c0_dp_rolled(device, input, output);
        }
    }
}

impl<I: AxisName, O: AxisName> PackedFp8<'_, I, O, TwoChips> {
    fn store_broadcast_dp_pass<P: AxisName, Pad: AxisName>(
        device: &mut Device,
        kept: &DmTensor<
            bf16,
            TwoChips,
            DpCluster,
            DpKept<I, O, Pad>,
            m![Pad % 8, O % ({ Nr<I, O, DefaultTile> })],
        >,
        dp: usize,
        gathered: &mut HbmTensor<bf16, Broadcast<2>, m![{ Symbol<Shard<2>> }, P, O]>,
    ) {
        type Hp<I, O> = Symbol<SafeDpHalfPasses<I, O>>;
        type Dpp<I, O> = Symbol<SafeDpPair<I, O>>;
        // SAFETY: `O == HalfPasses * 2 * Np` and each chip writes its shard directly into `Broadcast<2>`.
        let tile = unsafe {
            gathered.view_mut().reshape::<Broadcast<2>, m![
                { Symbol<Shard<2>> },
                P / ({ Dpt<P> }),
                { Dpt<P> },
                { Hp<I, O> },
                { Dpp<I, O> },
                O % ({ Np<I, O, DefaultTile> })
            ]>()
        }
        .tile::<m![P / ({ Dpt<P> })], 1, m![
            { Symbol<Shard<2>> },
            P / ({ Dpt<P> }) = 1 #{!} (P / ({ Dpt<P> })),
            { Dpt<P> },
            { Hp<I, O> },
            { Dpp<I, O> },
            O % ({ Np<I, O, DefaultTile> })
        ]>(0)
        .tile::<m![{ Hp<I, O> }], 1, m![
            { Symbol<Shard<2>> },
            P / ({ Dpt<P> }) = 1 #{!} (P / ({ Dpt<P> })),
            { Dpt<P> },
            { Hp<I, O> } = 1 #{!} ({ Hp<I, O> }),
            { Dpp<I, O> },
            O % ({ Np<I, O, DefaultTile> })
        ]>(dp);
        // SAFETY: first `DpTake<P> / 8` slice groups of `Pad / 8` hold rows `0..DpTake<P>` in order.
        let kept_live = unsafe {
            kept.view().reshape::<TwoChips, DpCluster, m![
                O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }),
                O % ({ Ns<I, O, DefaultTile> }) / ({ Nr<I, O, DefaultTile> }),
                Pad / ({ Dpt<P> }),
                { Dpt<P> } / 8 # ({ Hr<DefaultTile> } / 8 / (Pad / ({ Dpt<P> })))
            ], m![{ Dpt<P> } % 8, O % ({ Nr<I, O, DefaultTile> })]>()
        }
        .slice_tile::<m![Pad / ({ Dpt<P> })], 1, m![
            O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }),
            O % ({ Ns<I, O, DefaultTile> }) / ({ Nr<I, O, DefaultTile> }),
            Pad / ({ Dpt<P> }) = 1 # (Pad / ({ Dpt<P> })),
            { Dpt<P> } / 8 # ({ Hr<DefaultTile> } / 8 / (Pad / ({ Dpt<P> })))
        ]>(0);
        if const { !(KeptOutputs::<I, O, DefaultTile>::SIZE * 2).is_multiple_of(HBM_UNIT) } {
            let mut staged: DmTensor<
                bf16,
                TwoChips,
                DpCluster,
                m![{ Dpt<P> } # 256],
                m![O % ({ Np<I, O, DefaultTile> })],
            > = DmTensor::new();
            kept_live.to_dm_view(&mut device.tdma, staged.view_mut());
            staged.view().to_hbm_view(&mut device.tdma, tile);
        } else {
            kept_live.to_hbm_view(&mut device.tdma, tile);
        }
    }

    pub(crate) fn forward_small_broadcast<P: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, TwoChips, m![P, I]>,
    ) -> HbmTensor<bf16, Broadcast<2>, m![{ Symbol<Shard<2>> }, P, O]> {
        type Pad<I, O, P> = DpPad<I, O, P>;
        assert!(P::SIZE == 8);
        let mut gathered: HbmTensor<bf16, Broadcast<2>, m![{ Symbol<Shard<2>> }, P, O]> =
            HbmTensor::new();
        self.forward_c0_dp_pad_with::<P, Pad<I, O, P>>(
            device,
            false,
            |device, in_dm| Self::load_hbm_dp_in::<P, Pad<I, O, P>>(device, input, in_dm),
            |device, kept, dp| {
                Self::store_broadcast_dp_pass::<P, Pad<I, O, P>>(device, kept, dp, &mut gathered)
            },
        );
        gathered
    }

    pub(crate) fn forward_small_broadcast_from_dm<P: AxisName>(
        &self,
        device: &mut Device,
        load_in_dm: impl FnOnce(&mut Device, &mut SmallDpInDm<I, O, P, TwoChips>),
    ) -> HbmTensor<bf16, Broadcast<2>, m![{ Symbol<Shard<2>> }, P, O]> {
        type Pad<I, O, P> = DpPad<I, O, P>;
        assert!(P::SIZE == 8);
        let mut gathered: HbmTensor<bf16, Broadcast<2>, m![{ Symbol<Shard<2>> }, P, O]> =
            HbmTensor::new();
        self.forward_c0_dp_pad_with::<P, Pad<I, O, P>>(
            device,
            false,
            load_in_dm,
            |device, kept, dp| {
                Self::store_broadcast_dp_pass::<P, Pad<I, O, P>>(device, kept, dp, &mut gathered)
            },
        );
        gathered
    }
}

impl<I: AxisName, O: AxisName, Chips: M> PackedFp8<'_, I, O, Chips> {
    pub(crate) fn forward_c0_dp_rolled<P: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![P, I]>,
        output: &mut HbmTensor<bf16, Chips, m![P, O]>,
    ) {
        type Wf<I, O> = Symbol<Fp8WeightFetchOut<I, O, DefaultTile>>;
        type Cf<I, O> = Symbol<Fp8CollectOut<I, O, DefaultTile>>;
        type DpQuant<I, O> = Quantization<
            m![DpPad32, I % ({ Ks<I, O, DefaultTile> }) / 8],
            m![DpPad32, I % ({ Ks<I, O, DefaultTile> }) / 4],
            I,
            m![DpPad32],
            m![O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }), { Cp<I, O, DefaultTile> }],
            m![DpPad32 / 4],
            m![DpPad32 % 4],
        >;
        assert!(P::SIZE == 8 || P::SIZE == 32);
        const {
            assert!(PacketK::<I, O>::SIZE >= 8);
            assert!(Passes::<I, O, DefaultTile>::SIZE >= 1);
            assert!(<Np<I, O, DefaultTile> as M>::SIZE.is_multiple_of(PacketBlock::<I, O>::SIZE));
            assert!(
                <SliceOutputs<I, O, DefaultTile> as AxisName>::SIZE
                    .is_multiple_of(PacketBlock::<I, O>::SIZE)
            );
            assert!(
                <KeptOutputs<I, O, DefaultTile> as AxisName>::SIZE * 4 + 32
                    <= crate::specialize::VRF
            );
            assert!((PassOutputs::<I, O, DefaultTile>::SIZE * 2).is_multiple_of(HBM_UNIT));
        }

        let mut in_dm_pad: DmTensor<
            bf16,
            Chips,
            DpCluster,
            Slices<I, O, DefaultTile>,
            m![{ Dpt<P> } # 32, I % ({ Ks<I, O, DefaultTile> })],
        > = DmTensor::new();
        // SAFETY: `P` splits into `P / DpTake<P>` tiles of `DpTake<P>` rows (`1` when `P <= 32`).
        unsafe {
            input
                .view()
                .reshape::<Chips, m![P / ({ Dpt<P> }), { Dpt<P> }, I]>()
        }
        .tile::<m![P / ({ Dpt<P> })], 1, m![
            P / ({ Dpt<P> }) = 1 # (P / ({ Dpt<P> })),
            { Dpt<P> },
            I
        ]>(0)
        .to_dm_view(&mut device.tdma, in_dm_pad.view_mut());
        // SAFETY: `DpTake<P> # 32` occupies 32 row slots matching `DpPad32`; trailing slots are discarded.
        let in_dm: DmTensor<
            bf16,
            Chips,
            DpCluster,
            Slices<I, O, DefaultTile>,
            m![DpPad32, I % ({ Ks<I, O, DefaultTile> })],
        > = unsafe { in_dm_pad.reshape() };
        let mut qscales: DmTensor<
            f32,
            Chips,
            DpCluster,
            m![O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }), { Cp<I, O, DefaultTile> }],
            m![DpPad32],
        > = DmTensor::new();
        DpQuant::<I, O>::scales_f32(&mut device.main, in_dm.view()).commit_view(qscales.view_mut());
        // SAFETY: every K-group slice holds the same reduced per-row dynamic scale.
        let broadcast = unsafe {
            qscales
                .view()
                .reshape::<Chips, DpCluster, Slices<I, O, DefaultTile>, m![DpPad32]>()
        };
        let factors: VrfTensor<f32, Chips, DpCluster, Slices<I, O, DefaultTile>, m![DpPad32]> =
            device
                .sub
                .begin(broadcast)
                .fetch::<m![DpPad32 / 8], m![DpPad32 % 8]>()
                .collect::<m![DpPad32 / 8], m![DpPad32 % 8]>()
                .to_vrf();
        let mut coded: DmTensor<
            f8e4m3,
            Chips,
            DpCluster,
            Slices<I, O, DefaultTile>,
            m![DpPad32, I % ({ Ks<I, O, DefaultTile> })],
        > = DmTensor::new();
        DpQuant::<I, O>::rows(&mut device.main, in_dm.view(), &factors)
            .commit_view(coded.view_mut());
        let register: TrfTensor<
            f8e4m3,
            Chips,
            DpCluster,
            Slices<I, O, DefaultTile>,
            m![DpPad32 % 8],
            m![
                I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                DpPad32 / ({ Symbol<Fp8FillBlock<I, O>> }),
                DpPad32 % ({ Symbol<Fp8FillBlock<I, O>> }) / 8,
                I % ({ Pk<I, O, DefaultTile> })
            ],
        > = device
            .sub
            .begin(coded.view())
            .fetch::<m![
                DpPad32 % 8,
                I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                DpPad32 / ({ Symbol<Fp8FillBlock<I, O>> })
            ], m![DpPad32 % ({ Symbol<Fp8FillBlock<I, O>> }) / 8, I % ({ Pk<I, O, DefaultTile> })]>(
            )
            .collect::<m![
                DpPad32 % 8,
                I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                DpPad32 / ({ Symbol<Fp8FillBlock<I, O>> })
            ], m![DpPad32 % ({ Symbol<Fp8FillBlock<I, O>> }) / 8, I % ({ Pk<I, O, DefaultTile> })]>(
            )
            .to_trf();
        let mut act_scales_dm: DmTensor<
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, DpPad32>,
            m![DpPad32 % 8],
        > = DmTensor::new();
        qscales
            .view()
            .slice_tile::<m![{ Cp<I, O, DefaultTile> }], 1, m![
                O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }),
                { Cp<I, O, DefaultTile> } = 1 # ({ Cp<I, O, DefaultTile> })
            ]>(0)
            .to_dm_view(&mut device.tdma, act_scales_dm.view_mut());
        let act_scale: VrfTensor<f32, Chips, DpCluster, DpKept<I, O, DpPad32>, m![DpPad32 % 8]> =
            device
                .sub
                .begin(act_scales_dm.view())
                .fetch::<m![1], m![DpPad32 % 8]>()
                .collect::<m![1], m![DpPad32 % 8]>()
                .to_vrf();

        type CodesDm<I, O, Chips> = DmTensor<
            f8e4m3,
            Chips,
            DpCluster,
            Slices<I, O, DefaultTile>,
            m![
                O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                O % ({ Po<I, O, DefaultTile> }),
                I % ({ Pk<I, O, DefaultTile> })
            ],
        >;
        type ScalesDm<I, O, Chips> = DmTensor<
            f32,
            Chips,
            DpCluster,
            DpKept<I, O, DpPad32>,
            m![O % ({ Nr<I, O, DefaultTile> })],
        >;
        type KeptOut<I, O, Chips> = DmTensor<
            bf16,
            Chips,
            DpCluster,
            DpKept<I, O, DpPad32>,
            m![DpPad32 % 8, O % ({ Nr<I, O, DefaultTile> })],
        >;

        let load_into_cluster =
            |device: &mut Device,
             pass: usize,
             cluster: usize,
             codes: &mut CodesDm<I, O, Chips>,
             scales: &mut ScalesDm<I, O, Chips>| {
                self.codes
                    .view()
                    .tile::<m![O / ({ Np<I, O, DefaultTile> })], 1, m![
                        O / ({ Np<I, O, DefaultTile> }) = 1 # (O / ({ Np<I, O, DefaultTile> })),
                        O % ({ Np<I, O, DefaultTile> }) / ({ Pb<I, O, DefaultTile> }),
                        I / ({ Ks<I, O, DefaultTile> }),
                        O % ({ Pb<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                        I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                        O % ({ Po<I, O, DefaultTile> }),
                        I % ({ Pk<I, O, DefaultTile> })
                    ]>(pass)
                    .to_dm_view(
                        &mut device.tdma,
                        codes
                            .view_mut()
                            .cluster_tile::<DpCluster, 1, m![DpPair = 1 #{!} 2]>(cluster),
                    );
                self.scales
                    .view()
                    .tile::<m![O / ({ Np<I, O, DefaultTile> })], 1, m![O % ({ Np<I, O, DefaultTile> }) # O]>(pass)
                    .to_dm_view(
                        &mut device.tdma,
                        scales
                            .view_mut()
                            .cluster_tile::<DpCluster, 1, m![DpPair = 1 #{!} 2]>(cluster),
                    );
            };

        let load_pair =
            |device: &mut Device, dp: usize| -> (CodesDm<I, O, Chips>, ScalesDm<I, O, Chips>) {
                let mut codes: CodesDm<I, O, Chips> = DmTensor::new();
                let mut scales: ScalesDm<I, O, Chips> = DmTensor::new();
                load_into_cluster(device, 2 * dp, 0, &mut codes, &mut scales);
                load_into_cluster(device, 2 * dp + 1, 1, &mut codes, &mut scales);
                (codes, scales)
            };

        let load_single = |device: &mut Device,
                           pass: usize|
         -> (CodesDm<I, O, Chips>, ScalesDm<I, O, Chips>) {
            let codes: CodesDm<I, O, Chips> = self
                .codes
                .view()
                .tile::<m![O / ({ Np<I, O, DefaultTile> })], 1, m![
                    O / ({ Np<I, O, DefaultTile> }) = 1 # (O / ({ Np<I, O, DefaultTile> })),
                    O % ({ Np<I, O, DefaultTile> }) / ({ Pb<I, O, DefaultTile> }),
                    I / ({ Ks<I, O, DefaultTile> }),
                    O % ({ Pb<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                    I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                    O % ({ Po<I, O, DefaultTile> }),
                    I % ({ Pk<I, O, DefaultTile> })
                ]>(pass)
                .to_dm(&mut device.tdma);
            let scales: ScalesDm<I, O, Chips> = self
                    .scales
                    .view()
                    .tile::<m![O / ({ Np<I, O, DefaultTile> })], 1, m![O % ({ Np<I, O, DefaultTile> }) # O]>(pass)
                    .to_dm(&mut device.tdma);
            (codes, scales)
        };

        let contract_dp = |device: &mut Device,
                           codes: &CodesDm<I, O, Chips>,
                           scale_dm: &ScalesDm<I, O, Chips>,
                           kept: &mut KeptOut<I, O, Chips>| {
            let ws: VrfTensor<
                f32,
                Chips,
                DpCluster,
                DpKept<I, O, DpPad32>,
                m![O % ({ Nr<I, O, DefaultTile> }) / 8, O % 8],
            > = device
                .sub
                .begin(scale_dm.view())
                .fetch::<m![O % ({ Nr<I, O, DefaultTile> }) / 8], m![O % 8]>()
                .collect::<m![O % ({ Nr<I, O, DefaultTile> }) / 8], m![O % 8]>()
                .to_vrf();
            let sums = device
                .main
                .begin(codes.view())
                .fetch::<
                    m![
                        O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                        I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                        O % ({ Po<I, O, DefaultTile> }) / ({ Wf<I, O> })
                    ],
                    m![O % ({ Wf<I, O> }), I % ({ Pk<I, O, DefaultTile> })],
                >()
                .collect::<
                    m![
                        (O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }), I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> })),
                        O % ({ Po<I, O, DefaultTile> }) / ({ Cf<I, O> })
                    ],
                    m![O % ({ Cf<I, O> }), I % ({ Pk<I, O, DefaultTile> })],
                >()
                .contract_outer::<
                    m![
                        O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                        I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                        DpPad32 / 8
                    ],
                    m![O % ({ Po<I, O, DefaultTile> }), I % ({ Pk<I, O, DefaultTile> })],
                    _,
                    _,
                    _,
                >(&register)
                .contract_packet::<m![O % ({ Po<I, O, DefaultTile> })]> ()
                .contract_time::<m![O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }), DpPad32 / 8]>()
                .contract_lane::<DpFolded<I, O, DpPad32>, m![DpPad32 % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    DpKept<I, O, DpPad32>,
                    m![O % ({ Nr<I, O, DefaultTile> }) / 8, O % 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![O % ({ Nr<I, O, DefaultTile> }) / 8, O % 8, DpPad32 % 8 / 4],
                    m![DpPad32 % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &ws)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &act_scale)
                .vector_widen_concat::<m![O % ({ Nr<I, O, DefaultTile> }) / 8, O % 8], m![DpPad32 % 8]>()
                .vector_final();
            Rounded::tail::<
                _,
                _,
                _,
                _,
                m![DpPad32 % 8],
                m![O % ({ Nr<I, O, DefaultTile> }) / 4, DpPad32 % 8],
                m![O % 4],
                _,
                _,
            >(sums, kept.view_mut());
        };

        let store_cluster = |device: &mut Device,
                             output: &mut HbmTensor<bf16, Chips, m![P, O]>,
                             kept: &KeptOut<I, O, Chips>,
                             cluster: usize,
                             pass: usize| {
            // SAFETY: `O / Np` splits output columns into `Passes` contiguous slabs.
            let tile = unsafe {
                output.view_mut().reshape::<Chips, m![
                    P / ({ Dpt<P> }),
                    { Dpt<P> },
                    O / ({ Np<I, O, DefaultTile> }),
                    O % ({ Np<I, O, DefaultTile> })
                ]>()
            }
            .tile::<m![P / ({ Dpt<P> })], 1, m![
                P / ({ Dpt<P> }) = 1 #{!} (P / ({ Dpt<P> })),
                { Dpt<P> },
                O / ({ Np<I, O, DefaultTile> }),
                O % ({ Np<I, O, DefaultTile> })
            ]>(0)
            .tile::<m![O / ({ Np<I, O, DefaultTile> })], 1, m![
                P / ({ Dpt<P> }) = 1 #{!} (P / ({ Dpt<P> })),
                { Dpt<P> },
                O / ({ Np<I, O, DefaultTile> }) = 1 #{!} (O / ({ Np<I, O, DefaultTile> })),
                O % ({ Np<I, O, DefaultTile> })
            ]>(pass);
            // SAFETY: first `DpTake<P> / 8` slice groups hold rows `0..DpTake<P>`; `cluster` selects the cluster pass.
            let kept_live = unsafe {
                kept.view().reshape::<Chips, DpCluster, m![
                    O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }),
                    O % ({ Ns<I, O, DefaultTile> }) / ({ Nr<I, O, DefaultTile> }),
                    DpPad32 / ({ Dpt<P> }),
                    { Dpt<P> } / 8 # ({ Hr<DefaultTile> } / 8 / (DpPad32 / ({ Dpt<P> })))
                ], m![{ Dpt<P> } % 8, O % ({ Nr<I, O, DefaultTile> })]>()
            }
            .cluster_tile::<DpCluster, 1, m![DpPair = 1 # 2]>(cluster)
            .slice_tile::<m![DpPad32 / ({ Dpt<P> })], 1, m![
                O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }),
                O % ({ Ns<I, O, DefaultTile> }) / ({ Nr<I, O, DefaultTile> }),
                DpPad32 / ({ Dpt<P> }) = 1 # (DpPad32 / ({ Dpt<P> })),
                { Dpt<P> } / 8 # ({ Hr<DefaultTile> } / 8 / (DpPad32 / ({ Dpt<P> })))
            ]>(0);
            if const { !(KeptOutputs::<I, O, DefaultTile>::SIZE * 2).is_multiple_of(HBM_UNIT) } {
                let mut staged: DmTensor<
                    bf16,
                    Chips,
                    m![1 # 2],
                    m![{ Dpt<P> } # 256],
                    m![O % ({ Np<I, O, DefaultTile> })],
                > = DmTensor::new();
                kept_live.to_dm_view(&mut device.tdma, staged.view_mut());
                staged.view().to_hbm_view(&mut device.tdma, tile);
            } else {
                kept_live.to_hbm_view(&mut device.tdma, tile);
            }
        };

        let passes = Passes::<I, O, DefaultTile>::SIZE;
        let pairs = passes / 2;
        let mut kept_a: KeptOut<I, O, Chips> = DmTensor::new();
        let mut kept_b: KeptOut<I, O, Chips> = DmTensor::new();
        if const { Passes::<I, O, DefaultTile>::SIZE >= 2 } {
            let mut slab = load_pair(device, 0);
            if const { Passes::<I, O, DefaultTile>::SIZE / 2 == 1 } {
                contract_dp(device, &slab.0, &slab.1, &mut kept_a);
                store_cluster(device, output, &kept_a, 0, 0);
                store_cluster(device, output, &kept_a, 1, 1);
            } else {
                let mut next_slab = load_pair(device, 1);
                contract_dp(device, &slab.0, &slab.1, &mut kept_a);
                slab = next_slab;
                for pair in 0..(pairs - 2) / 2 {
                    let odd = 2 * pair + 1;
                    store_cluster(device, output, &kept_a, 0, 2 * (odd - 1));
                    store_cluster(device, output, &kept_a, 1, 2 * (odd - 1) + 1);
                    next_slab = load_pair(device, odd + 1);
                    contract_dp(device, &slab.0, &slab.1, &mut kept_b);
                    slab = next_slab;
                    let even = odd + 1;
                    store_cluster(device, output, &kept_b, 0, 2 * odd);
                    store_cluster(device, output, &kept_b, 1, 2 * odd + 1);
                    next_slab = load_pair(device, even + 1);
                    contract_dp(device, &slab.0, &slab.1, &mut kept_a);
                    slab = next_slab;
                }
                if const { (Passes::<I, O, DefaultTile>::SIZE / 2) % 2 == 0 } {
                    store_cluster(device, output, &kept_a, 0, 2 * (pairs - 2));
                    store_cluster(device, output, &kept_a, 1, 2 * (pairs - 2) + 1);
                    contract_dp(device, &slab.0, &slab.1, &mut kept_b);
                    store_cluster(device, output, &kept_b, 0, 2 * (pairs - 1));
                    store_cluster(device, output, &kept_b, 1, 2 * (pairs - 1) + 1);
                } else {
                    store_cluster(device, output, &kept_a, 0, 2 * (pairs - 3));
                    store_cluster(device, output, &kept_a, 1, 2 * (pairs - 3) + 1);
                    next_slab = load_pair(device, pairs - 1);
                    contract_dp(device, &slab.0, &slab.1, &mut kept_b);
                    slab = next_slab;
                    store_cluster(device, output, &kept_b, 0, 2 * (pairs - 2));
                    store_cluster(device, output, &kept_b, 1, 2 * (pairs - 2) + 1);
                    contract_dp(device, &slab.0, &slab.1, &mut kept_a);
                    store_cluster(device, output, &kept_a, 0, 2 * (pairs - 1));
                    store_cluster(device, output, &kept_a, 1, 2 * (pairs - 1) + 1);
                }
            }
        }
        if const { Passes::<I, O, DefaultTile>::SIZE % 2 == 1 } {
            let tail = load_single(device, passes - 1);
            contract_dp(device, &tail.0, &tail.1, &mut kept_a);
            store_cluster(device, output, &kept_a, 0, passes - 1);
        }
    }

    pub(crate) fn forward_c0_single<P: AxisName>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![P, I]>,
        output: &mut HbmTensor<bf16, Chips, m![P, O]>,
    ) {
        type SingleCl = m![1 # 2];
        type Sr<P> = SingleRows<P>;
        type Srs<P> = Symbol<Sr<P>>;
        type Wf<I, O> = Symbol<Fp8WeightFetchOut<I, O, DefaultTile>>;
        type Cf<I, O> = Symbol<Fp8CollectOut<I, O, DefaultTile>>;
        type Ps<I, O> = Symbol<Passes<I, O, DefaultTile>>;
        type SqQuant<I, O, P> = Quantization<
            m![{ Srs<P> }, I % ({ Ks<I, O, DefaultTile> }) / 8],
            m![{ Srs<P> }, I % ({ Ks<I, O, DefaultTile> }) / 4],
            I,
            m![{ Srs<P> }],
            m![O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }), { Cp<I, O, DefaultTile> }],
            m![{ Srs<P> } / 4],
            m![{ Srs<P> } % 4],
        >;
        assert!(P::SIZE == 32 || P::SIZE == 64);
        const {
            assert!(PacketK::<I, O>::SIZE >= 8);
            assert!(Passes::<I, O, DefaultTile>::SIZE >= 1);
            assert!(<Np<I, O, DefaultTile> as M>::SIZE.is_multiple_of(PacketBlock::<I, O>::SIZE));
            assert!(
                <SliceOutputs<I, O, DefaultTile> as AxisName>::SIZE
                    .is_multiple_of(PacketBlock::<I, O>::SIZE)
            );
            assert!(
                <KeptOutputs<I, O, DefaultTile> as AxisName>::SIZE * 4 + 32
                    <= crate::specialize::VRF
            );
            assert!((PassOutputs::<I, O, DefaultTile>::SIZE * 2).is_multiple_of(HBM_UNIT));
        }

        let mut in_dm_pad: DmTensor<
            bf16,
            Chips,
            SingleCl,
            Slices<I, O, DefaultTile>,
            m![P # ({ Srs<P> }), I % ({ Ks<I, O, DefaultTile> })],
        > = DmTensor::new();
        input
            .view()
            .to_dm_view(&mut device.tdma, in_dm_pad.view_mut());
        // SAFETY: `P == SingleRows<P>` on live paths (`P = 32 | 64`); padded to 32 on dead paths.
        let in_dm: DmTensor<
            bf16,
            Chips,
            SingleCl,
            Slices<I, O, DefaultTile>,
            m![{ Srs<P> }, I % ({ Ks<I, O, DefaultTile> })],
        > = unsafe { in_dm_pad.reshape() };

        type SingleCodesDm<I, O, Chips> = DmTensor<
            f8e4m3,
            Chips,
            SingleCl,
            Slices<I, O, DefaultTile>,
            m![
                O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                O % ({ Po<I, O, DefaultTile> }),
                I % ({ Pk<I, O, DefaultTile> })
            ],
        >;
        type SingleScalesDm<I, O, P, Chips> = DmTensor<
            f32,
            Chips,
            SingleCl,
            DpKept<I, O, Sr<P>>,
            m![O % ({ Nr<I, O, DefaultTile> })],
        >;
        type SingleKeptDm<I, O, P, Chips> = DmTensor<
            bf16,
            Chips,
            SingleCl,
            DpKept<I, O, Sr<P>>,
            m![{ Srs<P> } % 8, O % ({ Nr<I, O, DefaultTile> })],
        >;

        let load_pass = |device: &mut Device,
                         pass: usize|
         -> (SingleCodesDm<I, O, Chips>, SingleScalesDm<I, O, P, Chips>) {
            // SAFETY: `O == Passes * Np`.
            let scales: SingleScalesDm<I, O, P, Chips> = unsafe {
                self.scales
                    .view()
                    .reshape::<Chips, m![{ Ps<I, O> }, O % ({ Np<I, O, DefaultTile> })]>()
            }
            .tile::<m![{ Ps<I, O> }], 1, m![
                { Ps<I, O> } = 1 # ({ Ps<I, O> }),
                O % ({ Np<I, O, DefaultTile> })
            ]>(pass)
            .to_dm(&mut device.tdma);
            // SAFETY: `O == Passes * Np`.
            let codes: SingleCodesDm<I, O, Chips> = unsafe {
                self.codes.view().reshape::<Chips, m![
                    { Ps<I, O> },
                    O % ({ Np<I, O, DefaultTile> }) / ({ Pb<I, O, DefaultTile> }),
                    I / ({ Ks<I, O, DefaultTile> }),
                    O % ({ Pb<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                    I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                    O % ({ Po<I, O, DefaultTile> }),
                    I % ({ Pk<I, O, DefaultTile> })
                ]>()
            }
            .tile::<m![{ Ps<I, O> }], 1, m![
                { Ps<I, O> } = 1 # ({ Ps<I, O> }),
                O % ({ Np<I, O, DefaultTile> }) / ({ Pb<I, O, DefaultTile> }),
                I / ({ Ks<I, O, DefaultTile> }),
                O % ({ Pb<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                O % ({ Po<I, O, DefaultTile> }),
                I % ({ Pk<I, O, DefaultTile> })
            ]>(pass)
            .to_dm(&mut device.tdma);
            (codes, scales)
        };

        let mut slab = load_pass(device, 0);

        let mut qscales: DmTensor<
            f32,
            Chips,
            SingleCl,
            m![O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }), { Cp<I, O, DefaultTile> }],
            m![{ Srs<P> }],
        > = DmTensor::new();
        SqQuant::<I, O, P>::scales_f32(&mut device.main, in_dm.view())
            .commit_view(qscales.view_mut());

        // SAFETY: every K-group slice holds the same reduced per-row dynamic scale.
        let broadcast = unsafe {
            qscales
                .view()
                .reshape::<Chips, SingleCl, Slices<I, O, DefaultTile>, m![{ Srs<P> }]>()
        };
        let factors: VrfTensor<f32, Chips, SingleCl, Slices<I, O, DefaultTile>, m![{ Srs<P> }]> =
            device
                .sub
                .begin(broadcast)
                .fetch::<m![{ Srs<P> } / 8], m![{ Srs<P> } % 8]>()
                .collect::<m![{ Srs<P> } / 8], m![{ Srs<P> } % 8]>()
                .to_vrf();
        let mut coded: DmTensor<
            f8e4m3,
            Chips,
            SingleCl,
            Slices<I, O, DefaultTile>,
            m![{ Srs<P> }, I % ({ Ks<I, O, DefaultTile> })],
        > = DmTensor::new();
        SqQuant::<I, O, P>::rows(&mut device.main, in_dm.view(), &factors)
            .commit_view(coded.view_mut());
        let register: TrfTensor<
            f8e4m3,
            Chips,
            SingleCl,
            Slices<I, O, DefaultTile>,
            m![{ Srs<P> } % 8],
            m![
                I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                { Srs<P> } / ({ Symbol<SingleFillBlock<I, O, P>> }),
                { Srs<P> } % ({ Symbol<SingleFillBlock<I, O, P>> }) / 8,
                I % ({ Pk<I, O, DefaultTile> })
            ],
        > = device
            .sub
            .begin(coded.view())
            .fetch::<m![
                { Srs<P> } % 8,
                I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                { Srs<P> } / ({ Symbol<SingleFillBlock<I, O, P>> })
            ], m![
                { Srs<P> } % ({ Symbol<SingleFillBlock<I, O, P>> }) / 8,
                I % ({ Pk<I, O, DefaultTile> })
            ]>()
            .collect::<m![
                { Srs<P> } % 8,
                I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                { Srs<P> } / ({ Symbol<SingleFillBlock<I, O, P>> })
            ], m![
                { Srs<P> } % ({ Symbol<SingleFillBlock<I, O, P>> }) / 8,
                I % ({ Pk<I, O, DefaultTile> })
            ]>()
            .to_trf();
        let mut act_scales_dm: DmTensor<
            f32,
            Chips,
            SingleCl,
            DpKept<I, O, Sr<P>>,
            m![{ Srs<P> } % 8],
        > = DmTensor::new();
        qscales
            .view()
            .slice_tile::<m![{ Cp<I, O, DefaultTile> }], 1, m![
                O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }),
                { Cp<I, O, DefaultTile> } = 1 # ({ Cp<I, O, DefaultTile> })
            ]>(0)
            .to_dm_view(&mut device.tdma, act_scales_dm.view_mut());
        let act_scale: VrfTensor<f32, Chips, SingleCl, DpKept<I, O, Sr<P>>, m![{ Srs<P> } % 8]> =
            device
                .sub
                .begin(act_scales_dm.view())
                .fetch::<m![1], m![{ Srs<P> } % 8]>()
                .collect::<m![1], m![{ Srs<P> } % 8]>()
                .to_vrf();
        let contract_pass = |device: &mut Device,
                             codes: &SingleCodesDm<I, O, Chips>,
                             scales: &SingleScalesDm<I, O, P, Chips>,
                             kept: &mut SingleKeptDm<I, O, P, Chips>| {
            let ws: VrfTensor<
                f32,
                Chips,
                SingleCl,
                DpKept<I, O, Sr<P>>,
                m![O % ({ Nr<I, O, DefaultTile> }) / 8, O % 8],
            > = device
                .sub
                .begin(scales.view())
                .fetch::<m![O % ({ Nr<I, O, DefaultTile> }) / 8], m![O % 8]>()
                .collect::<m![O % ({ Nr<I, O, DefaultTile> }) / 8], m![O % 8]>()
                .to_vrf();
            let sums = device
                .main
                .begin(codes.view())
                .fetch::<
                    m![
                        O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                        I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                        O % ({ Po<I, O, DefaultTile> }) / ({ Wf<I, O> })
                    ],
                    m![O % ({ Wf<I, O> }), I % ({ Pk<I, O, DefaultTile> })],
                >()
                .collect::<
                    m![
                        (O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }), I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> })),
                        O % ({ Po<I, O, DefaultTile> }) / ({ Cf<I, O> })
                    ],
                    m![O % ({ Cf<I, O> }), I % ({ Pk<I, O, DefaultTile> })],
                >()
                .contract_outer::<
                    m![
                        O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }),
                        I % ({ Ks<I, O, DefaultTile> }) / ({ Pk<I, O, DefaultTile> }),
                        { Srs<P> } / 8
                    ],
                    m![O % ({ Po<I, O, DefaultTile> }), I % ({ Pk<I, O, DefaultTile> })],
                    _,
                    _,
                    _,
                >(&register)
                .contract_packet::<m![O % ({ Po<I, O, DefaultTile> })]>()
                .contract_time::<
                    m![O % ({ Ns<I, O, DefaultTile> }) / ({ Po<I, O, DefaultTile> }), { Srs<P> } / 8],
                >()
                .contract_lane::<DpFolded<I, O, Sr<P>>, m![{ Srs<P> } % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    DpKept<I, O, Sr<P>>,
                    m![O % ({ Nr<I, O, DefaultTile> }) / 8, O % 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![O % ({ Nr<I, O, DefaultTile> }) / 8, O % 8, { Srs<P> } % 8 / 4],
                    m![{ Srs<P> } % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &ws)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &act_scale)
                .vector_widen_concat::<
                    m![O % ({ Nr<I, O, DefaultTile> }) / 8, O % 8],
                    m![{ Srs<P> } % 8],
                >()
                .vector_final();
            Rounded::tail::<
                _,
                _,
                _,
                _,
                m![{ Srs<P> } % 8],
                m![O % ({ Nr<I, O, DefaultTile> }) / 4, { Srs<P> } % 8],
                m![O % 4],
                _,
                _,
            >(sums, kept.view_mut());
        };

        let store_pass = |device: &mut Device,
                          output: &mut HbmTensor<bf16, Chips, m![P, O]>,
                          kept: &SingleKeptDm<I, O, P, Chips>,
                          pass: usize| {
            // SAFETY: `O == Passes * Np`.
            let tile = unsafe {
                output
                    .view_mut()
                    .reshape::<Chips, m![P, { Ps<I, O> }, O % ({ Np<I, O, DefaultTile> })]>()
            }
            .tile::<m![{ Ps<I, O> }], 1, m![
                P,
                { Ps<I, O> } = 1 #{!} ({ Ps<I, O> }),
                O % ({ Np<I, O, DefaultTile> })
            ]>(pass);
            // SAFETY: first `P / 8` slice groups of `Sr<P> / 8` hold rows `0..P`.
            let kept_live = unsafe {
                kept.view().reshape::<Chips, SingleCl, m![
                    O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }),
                    O % ({ Ns<I, O, DefaultTile> }) / ({ Nr<I, O, DefaultTile> }),
                    { Srs<P> } / P,
                    P / 8 # ({ Hr<DefaultTile> } / 8 / ({ Srs<P> } / P))
                ], m![P % 8, O % ({ Nr<I, O, DefaultTile> })]>()
            }
            .slice_tile::<m![{ Srs<P> } / P], 1, m![
                O % ({ Np<I, O, DefaultTile> }) / ({ Ns<I, O, DefaultTile> }),
                O % ({ Ns<I, O, DefaultTile> }) / ({ Nr<I, O, DefaultTile> }),
                { Srs<P> } / P = 1 # ({ Srs<P> } / P),
                P / 8 # ({ Hr<DefaultTile> } / 8 / ({ Srs<P> } / P))
            ]>(0);
            if const { !(KeptOutputs::<I, O, DefaultTile>::SIZE * 2).is_multiple_of(HBM_UNIT) } {
                let mut staged: DmTensor<
                    bf16,
                    Chips,
                    SingleCl,
                    m![P # 256],
                    m![O % ({ Np<I, O, DefaultTile> })],
                > = DmTensor::new();
                kept_live.to_dm_view(&mut device.tdma, staged.view_mut());
                staged.view().to_hbm_view(&mut device.tdma, tile);
            } else {
                kept_live.to_hbm_view(&mut device.tdma, tile);
            }
        };

        let mut kept_a: SingleKeptDm<I, O, P, Chips> = DmTensor::new();
        let mut kept_b: SingleKeptDm<I, O, P, Chips> = DmTensor::new();
        let passes = Passes::<I, O, DefaultTile>::SIZE;
        if const { Passes::<I, O, DefaultTile>::SIZE == 1 } {
            contract_pass(device, &slab.0, &slab.1, &mut kept_a);
            store_pass(device, output, &kept_a, 0);
        } else {
            let mut next_slab = load_pass(device, 1);
            contract_pass(device, &slab.0, &slab.1, &mut kept_a);
            slab = next_slab;
            for pair in 0..(passes - 2) / 2 {
                let odd = 2 * pair + 1;
                store_pass(device, output, &kept_a, odd - 1);
                next_slab = load_pass(device, odd + 1);
                contract_pass(device, &slab.0, &slab.1, &mut kept_b);
                slab = next_slab;
                let even = odd + 1;
                store_pass(device, output, &kept_b, odd);
                next_slab = load_pass(device, even + 1);
                contract_pass(device, &slab.0, &slab.1, &mut kept_a);
                slab = next_slab;
            }
            if const { Passes::<I, O, DefaultTile>::SIZE % 2 == 0 } {
                store_pass(device, output, &kept_a, passes - 2);
                contract_pass(device, &slab.0, &slab.1, &mut kept_b);
                store_pass(device, output, &kept_b, passes - 1);
            } else {
                store_pass(device, output, &kept_a, passes - 3);
                next_slab = load_pass(device, passes - 1);
                contract_pass(device, &slab.0, &slab.1, &mut kept_b);
                slab = next_slab;
                store_pass(device, output, &kept_b, passes - 2);
                contract_pass(device, &slab.0, &slab.1, &mut kept_a);
                store_pass(device, output, &kept_a, passes - 1);
            }
        }
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName> Slab<I, O, R, Chips>
    for PackedFp8<'_, I, O, Chips, Tile>
{
    type Loaded = (Fp8Weight<I, O, R, Chips, Tile>, ScaleDm<I, O, R, Chips>);
    const SLAB_BYTES: usize = <SliceOutputs<I, O, R> as AxisName>::SIZE
        * <Chunked<I, O, R> as AxisName>::SIZE
        + 32 * 1024;

    fn slab(&self, device: &mut Device, pass: usize) -> Self::Loaded {
        assert!(
            <Chunked<I, O, R> as AxisName>::SIZE == <Chunked<I, O, Tile> as AxisName>::SIZE,
            "the rows' K groups differ from the packed weight's"
        );
        const {
            assert!(
                <SliceOutputs<I, O, R> as AxisName>::SIZE
                    .is_multiple_of(<PacketBlock<I, O, Tile> as AxisName>::SIZE),
                "the rows' slice outputs are not whole packed blocks"
            );
            assert!(
                <Np<I, O, R> as M>::SIZE
                    .is_multiple_of(<PacketBlock<I, O, Tile> as AxisName>::SIZE)
            );
            assert!(<KeptOutputs<I, O, R> as AxisName>::SIZE * 4 + 32 <= crate::specialize::VRF);
        };
        let codes = self
            .codes
            .view()
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> }) / ({ Pb<I, O, Tile> }),
                I / ({ Ks<I, O, Tile> }),
                O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                O % ({ Po<I, O, Tile> }),
                I % ({ Pk<I, O, Tile> })
            ]>(pass)
            .to_dm(&mut device.tdma);
        let scales = self
            .scales
            .view()
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![O % ({ Np<I, O, R> }) # O]>(pass)
            .to_dm(&mut device.tdma);
        (codes, scales)
    }

    fn contract<Bias, D, E>(
        device: &mut Device,
        slab: &Self::Loaded,
        _: &Bias::Pass,
        register: &Register<I, O, R, Chips>,
        kept: &mut Result<D, I, O, R, Chips, E>,
    ) where
        Bias: Offset<I, O, R, Chips>,
        D: Rounding,
        E: M,
    {
        const {
            assert!(
                core::mem::size_of::<Bias::Pass>() == 0,
                "FP8 grouped slab does not support bias"
            );
        }
        contract_w8a16_view(device, slab, register, kept.view_mut());
    }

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
        if const { PacketK::<I, O, Tile>::SIZE >= 8 } {
            const {
                assert!(
                    core::mem::size_of::<Bias::Pass>() == 0,
                    "FP8 grouped slab does not support bias"
                );
            }
            let passes = <Passes<I, O, R> as AxisName>::SIZE;
            let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
            rows.to_dm(device, 0, &mut first);
            let qscales = row_max_w8a8::<I, O, R, Chips, Tile, _>(device, &first);
            let mut slab = self.slab(device, 0);
            let operand = finish_w8a8::<I, O, R, Chips, Tile, _>(device, &first, &qscales);
            let mut kept: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
            if const { 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024 } {
                let mut held: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
                contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut kept);
                slab = self.slab(device, 1);
                #[unroll]
                for pair in 0..(passes - 2) / 2 {
                    let odd = 2 * pair + 1;
                    contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut held);
                    store(device, &kept, odd - 1);
                    slab = self.slab(device, odd + 1);
                    let even = odd + 1;
                    contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut kept);
                    store(device, &held, odd);
                    slab = self.slab(device, even + 1);
                }
                if const { <Passes<I, O, R> as AxisName>::SIZE % 2 == 0 } {
                    contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut held);
                    store(device, &kept, passes - 2);
                    store(device, &held, passes - 1);
                } else {
                    contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut held);
                    store(device, &kept, passes - 3);
                    slab = self.slab(device, passes - 1);
                    contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut kept);
                    store(device, &held, passes - 2);
                    store(device, &kept, passes - 1);
                }
            } else {
                contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut kept);
                store(device, &kept, 0);
                #[unroll]
                for pass in 1..passes {
                    slab = self.slab(device, pass);
                    contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut kept);
                    store(device, &kept, pass);
                }
            }
        } else {
            let passes = <Passes<I, O, R> as AxisName>::SIZE;
            let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
            rows.to_dm(device, 0, &mut first);
            let mut slab = self.slab(device, 0);
            let mut offsets = bias.pass(device, 0);
            let register = fill(device, &first);
            let mut kept: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
            if const { 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024 } {
                let mut held: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
                Self::contract::<Bias, D, SinkOrder>(device, &slab, &offsets, &register, &mut kept);
                slab = self.slab(device, 1);
                offsets = bias.pass(device, 1);
                #[unroll]
                for pair in 0..(passes - 2) / 2 {
                    let odd = 2 * pair + 1;
                    Self::contract::<Bias, D, SinkOrder>(
                        device, &slab, &offsets, &register, &mut held,
                    );
                    store(device, &kept, odd - 1);
                    slab = self.slab(device, odd + 1);
                    offsets = bias.pass(device, odd + 1);
                    let even = odd + 1;
                    Self::contract::<Bias, D, SinkOrder>(
                        device, &slab, &offsets, &register, &mut kept,
                    );
                    store(device, &held, odd);
                    slab = self.slab(device, even + 1);
                    offsets = bias.pass(device, even + 1);
                }
                if const { <Passes<I, O, R> as AxisName>::SIZE % 2 == 0 } {
                    Self::contract::<Bias, D, SinkOrder>(
                        device, &slab, &offsets, &register, &mut held,
                    );
                    store(device, &kept, passes - 2);
                    store(device, &held, passes - 1);
                } else {
                    Self::contract::<Bias, D, SinkOrder>(
                        device, &slab, &offsets, &register, &mut held,
                    );
                    store(device, &kept, passes - 3);
                    slab = self.slab(device, passes - 1);
                    offsets = bias.pass(device, passes - 1);
                    Self::contract::<Bias, D, SinkOrder>(
                        device, &slab, &offsets, &register, &mut kept,
                    );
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
                    Self::contract::<Bias, D, SinkOrder>(
                        device, &slab, &offsets, &register, &mut kept,
                    );
                    store(device, &kept, pass);
                }
            }
        }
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
        if const { PacketK::<I, O, Tile>::SIZE >= 8 } {
            const {
                assert!(
                    core::mem::size_of::<Bias::Pass>() == 0,
                    "FP8 grouped slab does not support bias"
                );
            }
            if const { <Bs<R> as M>::SIZE == 1 } {
                let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
                rows.to_dm(device, 0, &mut first);
                let qscales = row_max_w8a8::<I, O, R, Chips, Tile, _>(device, &first);
                let slab = self.slab(device, pass);
                let operand = finish_w8a8::<I, O, R, Chips, Tile, _>(device, &first, &qscales);
                let mut kept: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
                contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut kept);
                store(device, &kept, 0);
            } else {
                let blocks = <Bs<R> as M>::SIZE;
                let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
                let mut second: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
                let mut kept: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
                let mut held: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
                rows.to_dm(device, 0, &mut first);
                let slab = self.slab(device, pass);
                rows.to_dm(device, 1, &mut second);
                #[unroll]
                for pair in 0..blocks / 2 {
                    let block = 2 * pair;
                    let qs0 = row_max_w8a8::<I, O, R, Chips, Tile, _>(device, &first);
                    let op0 = finish_w8a8::<I, O, R, Chips, Tile, _>(device, &first, &qs0);
                    contract_w8a8(device, &slab, (&op0.0, &op0.1), &mut kept);
                    if block + 2 < blocks {
                        rows.to_dm(device, block + 2, &mut first);
                    }
                    store(device, &kept, block);
                    let qs1 = row_max_w8a8::<I, O, R, Chips, Tile, _>(device, &second);
                    let op1 = finish_w8a8::<I, O, R, Chips, Tile, _>(device, &second, &qs1);
                    contract_w8a8(device, &slab, (&op1.0, &op1.1), &mut held);
                    if block + 3 < blocks {
                        rows.to_dm(device, block + 3, &mut second);
                    }
                    store(device, &held, block + 1);
                }
                if const { <Bs<R> as M>::SIZE % 2 == 1 } {
                    let qs = row_max_w8a8::<I, O, R, Chips, Tile, _>(device, &first);
                    let op = finish_w8a8::<I, O, R, Chips, Tile, _>(device, &first, &qs);
                    contract_w8a8(device, &slab, (&op.0, &op.1), &mut kept);
                    store(device, &kept, blocks - 1);
                }
            }
        } else {
            let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
            let mut second: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
            rows.to_dm(device, 0, &mut first);
            let slab = self.slab(device, pass);
            if const { <Bs<R> as M>::SIZE > 1 } {
                rows.to_dm(device, 1, &mut second);
            }
            let offsets = bias.pass(device, pass);
            let (_, (last, block)) = tiled::trips(
                device,
                (rows, |block| block, PhantomData::<Bs<R>>),
                (first, second),
                (),
                |_: &mut Device, _, _: &mut InDm<I, O, R, Chips, SourceOrder>| {},
                |device, register, kept| {
                    Self::contract::<Bias, D, SinkOrder>(device, &slab, &offsets, register, kept)
                },
                &mut store,
            );
            store(device, &last, block);
        }
    }
}

impl<D: MaterializableScalar, I: AxisName, O: AxisName, R: AxisName, Chips: M>
    Sink<D, I, O, R, Chips> for Output<'_, D, Chips, R, O>
{
    type Order = Rows<I, O, R>;

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<D, I, O, R, Chips, Self::Order>,
        (block, pass): (usize, usize),
    ) {
        const {
            assert!(
                (<PassOutputs<I, O, R> as AxisName>::SIZE * D::BITS / 8).is_multiple_of(256),
                "a pass row ends inside an HBM write unit"
            )
        };
        self.0.store(device, kept, (block, pass));
    }
}

axes![Term = 2];

type Gu<F> = Symbol<GateUp<F>>;

#[derive(Clone, Debug)]
pub(crate) struct HalfPass<I, F, R>(PhantomData<(I, F, R)>);
impl<I: AxisName, F: AxisName, R: AxisName> AxisName for HalfPass<I, F, R> {
    const NAME: Ident = Ident::new("HalfPassOutputs");
    const SIZE: usize = <PassOutputs<I, GateUp<F>, R> as AxisName>::SIZE / 2;
}

#[derive(Clone, Debug)]
pub(crate) struct HalfSlice<I, F, R>(PhantomData<(I, F, R)>);
impl<I: AxisName, F: AxisName, R: AxisName> AxisName for HalfSlice<I, F, R> {
    const NAME: Ident = Ident::new("HalfSliceOutputs");
    const SIZE: usize = <SliceOutputs<I, GateUp<F>, R> as AxisName>::SIZE / 2;
}

#[derive(Clone, Debug)]
pub(crate) struct HalfKept<I, F, R>(PhantomData<(I, F, R)>);
impl<I: AxisName, F: AxisName, R: AxisName> AxisName for HalfKept<I, F, R> {
    const NAME: Ident = Ident::new("HalfKeptOutputs");
    const SIZE: usize = <KeptOutputs<I, GateUp<F>, R> as AxisName>::SIZE / 2;
}

type Hp<I, F, R> = Symbol<HalfPass<I, F, R>>;
type Hs<I, F, R> = Symbol<HalfSlice<I, F, R>>;
type Hk<I, F, R> = Symbol<HalfKept<I, F, R>>;

type KeptHalf<I, F, R> = m![
    F % ({ Hp<I, F, R> }) / ({ Hs<I, F, R> }),
    F % ({ Hs<I, F, R> }) / ({ Hk<I, F, R> }),
    { B<R> } % ({ Hr<R> }) / 8
];

type HalfTile<I, F, R, Chips> =
    DmTensor<bf16, Chips, Cluster<R>, KeptHalf<I, F, R>, m![{ B<R> } % 8, F % ({ Hk<I, F, R> })]>;

/// Gate/up grouped weight loaded with matching gate and up chunks paired inside each kept slice.
pub(crate) struct PairedGateUp<'a, I: AxisName, F: AxisName, Chips: M, Tile: AxisName = DefaultTile>(
    pub(crate) &'a HbmTensor<bf16, Chips, Layout<I, GateUp<F>, Tile>>,
);

impl<I: AxisName, F: AxisName, R: AxisName, Chips: M, Tile: AxisName> Slab<I, GateUp<F>, R, Chips>
    for PairedGateUp<'_, I, F, Chips, Tile>
{
    type Loaded = Weight<I, GateUp<F>, R, Chips>;
    const SLAB_BYTES: usize = <SliceOutputs<I, GateUp<F>, R> as AxisName>::SIZE
        * <Chunked<I, GateUp<F>, R> as AxisName>::SIZE
        * 2;

    fn slab(&self, device: &mut Device, pass: usize) -> Weight<I, GateUp<F>, R, Chips> {
        let mut dst: Weight<I, GateUp<F>, R, Chips> = DmTensor::new();
        #[unroll]
        for q in 0..4 {
            self.slab_quarter(device, pass, q, &mut dst);
        }
        dst
    }

    fn slab_quarter(
        &self,
        device: &mut Device,
        pass: usize,
        quarter: usize,
        dst: &mut Weight<I, GateUp<F>, R, Chips>,
    ) {
        const {
            assert!(
                <Chunked<I, GateUp<F>, R> as AxisName>::SIZE
                    == <Chunked<I, GateUp<F>, Tile> as AxisName>::SIZE,
                "the rows' K groups differ from the packed weight's"
            );
            assert!(can_fuse_swiglu::<I, F, R>());
            assert!(F::SIZE.is_multiple_of(<Block<I, GateUp<F>, Tile> as AxisName>::SIZE));
        };
        // SAFETY: `GateUp<F>` is `F` gate outputs followed by `F` up outputs, both block-aligned.
        let terms = unsafe {
            self.0.view().reshape::<Chips, m![
                Term,
                F / ({ Symbol<Block<I, GateUp<F>, Tile>> }),
                I / ({ Ks<I, GateUp<F>, Tile> }),
                F % ({ Symbol<Block<I, GateUp<F>, Tile>> }),
                I % ({ Ks<I, GateUp<F>, Tile> })
            ]>()
        };
        #[unroll]
        for term in 0..2 {
            // SAFETY: each quarter of `Ns` pairs `Term` (gate, up) over `Hk` contiguous features.
            let dst_view = unsafe {
                dst.view_mut().reshape::<
                    Chips,
                    Cluster<R>,
                    m![F % ({ Hp<I, F, R> }) / ({ Hs<I, F, R> }), I / ({ Ks<I, GateUp<F>, R> })],
                    m![F % ({ Hs<I, F, R> }) / ({ Hk<I, F, R> }), Term, F % ({ Hk<I, F, R> }), I % ({ Ks<I, GateUp<F>, R> })],
                >()
            };
            let src = terms
                .tile::<m![Term], 1, m![
                    Term = 1 # 2,
                    F / ({ Hp<I, F, R> }),
                    F % ({ Hp<I, F, R> }) / ({ Hs<I, F, R> }),
                    F % ({ Hs<I, F, R> }) / ({ Hk<I, F, R> }),
                    F % ({ Hk<I, F, R> }) / ({ Symbol<Block<I, GateUp<F>, Tile>> }),
                    I / ({ Ks<I, GateUp<F>, Tile> }),
                    F % ({ Symbol<Block<I, GateUp<F>, Tile>> }),
                    I % ({ Ks<I, GateUp<F>, Tile> })
                ]>(term)
                .tile::<m![F / ({ Hp<I, F, R> })], 1, m![
                    Term = 1 # 2,
                    F / ({ Hp<I, F, R> }) = 1 # (F / ({ Hp<I, F, R> })),
                    F % ({ Hp<I, F, R> }) / ({ Hs<I, F, R> }),
                    F % ({ Hs<I, F, R> }) / ({ Hk<I, F, R> }),
                    F % ({ Hk<I, F, R> }) / ({ Symbol<Block<I, GateUp<F>, Tile>> }),
                    I / ({ Ks<I, GateUp<F>, Tile> }),
                    F % ({ Symbol<Block<I, GateUp<F>, Tile>> }),
                    I % ({ Ks<I, GateUp<F>, Tile> })
                ]>(pass)
                .tile::<m![F % ({ Hs<I, F, R> }) / ({ Hk<I, F, R> })], 1, m![
                    Term = 1 # 2,
                    F / ({ Hp<I, F, R> }) = 1 # (F / ({ Hp<I, F, R> })),
                    F % ({ Hp<I, F, R> }) / ({ Hs<I, F, R> }),
                    F % ({ Hs<I, F, R> }) / ({ Hk<I, F, R> }) = 1 # 4,
                    F % ({ Hk<I, F, R> }) / ({ Symbol<Block<I, GateUp<F>, Tile>> }),
                    I / ({ Ks<I, GateUp<F>, Tile> }),
                    F % ({ Symbol<Block<I, GateUp<F>, Tile>> }),
                    I % ({ Ks<I, GateUp<F>, Tile> })
                ]>(quarter);
            let target = dst_view
                .tile::<m![F % ({ Hs<I, F, R> }) / ({ Hk<I, F, R> })], 1, m![
                    F % ({ Hs<I, F, R> }) / ({ Hk<I, F, R> }) = 1 #{!} 4,
                    Term,
                    F % ({ Hk<I, F, R> }),
                    I % ({ Ks<I, GateUp<F>, R> })
                ]>(quarter)
                .tile::<m![Term], 1, m![
                    F % ({ Hs<I, F, R> }) / ({ Hk<I, F, R> }) = 1 #{!} 4,
                    Term = 1 #{!} 2,
                    F % ({ Hk<I, F, R> }),
                    I % ({ Ks<I, GateUp<F>, R> })
                ]>(term);
            src.to_dm_view(&mut device.tdma, target);
        }
    }

    fn contract<Bias, D, E>(
        device: &mut Device,
        slab: &Weight<I, GateUp<F>, R, Chips>,
        offsets: &Bias::Pass,
        register: &Register<I, GateUp<F>, R, Chips>,
        kept: &mut Result<D, I, GateUp<F>, R, Chips, E>,
    ) where
        Bias: Offset<I, GateUp<F>, R, Chips>,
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
        Bias: Offset<I, GateUp<F>, R, Chips>,
        D: Rounding,
        SourceOrder: M,
        SinkOrder: M,
        S: Source<I, GateUp<F>, R, Chips, Order = SourceOrder>,
        Store: FnMut(&mut Device, &Result<D, I, GateUp<F>, R, Chips, SinkOrder>, usize),
    {
        let mut first: InDm<I, GateUp<F>, R, Chips, SourceOrder> = DmTensor::new();
        let mut second: InDm<I, GateUp<F>, R, Chips, SourceOrder> = DmTensor::new();
        rows.to_dm(device, 0, &mut first);
        let slab = self.slab(device, pass);
        if const { <Bs<R> as M>::SIZE > 1 } {
            rows.to_dm(device, 1, &mut second);
        }
        let offsets = bias.pass(device, pass);
        let (_, (last, block)) = tiled::trips(
            device,
            (rows, |block| block, PhantomData::<Bs<R>>),
            (first, second),
            (),
            |_: &mut Device, _, _: &mut InDm<I, GateUp<F>, R, Chips, SourceOrder>| {},
            |device, register, kept| Bias::contract(device, (&slab, &offsets), register, kept),
            &mut store,
        );
        store(device, &last, block);
    }
}

/// Fused in-DM SwiGLU sink staging `up` to VRF on `Sub` and writing `bf16(silu(gate) * up)` directly.
pub(crate) struct SwiGluOutput<'a, Chips: M, R: AxisName, F: AxisName>(
    pub(crate) &'a mut HbmTensor<bf16, Chips, m![R, F]>,
);

impl<I: AxisName, F: AxisName, R: AxisName, Chips: M> Sink<bf16, I, GateUp<F>, R, Chips>
    for SwiGluOutput<'_, Chips, R, F>
{
    type Order = m![
        { Gu<F> } % ({ Nr<I, GateUp<F>, R> }) / ({ Hk<I, F, R> }),
        { B<R> } % 8,
        { Gu<F> } % ({ Hk<I, F, R> })
    ];

    fn store(
        &mut self,
        device: &mut Device,
        kept: &Result<bf16, I, GateUp<F>, R, Chips, Self::Order>,
        (block, pass): (usize, usize),
    ) {
        const {
            assert!(can_fuse_swiglu::<I, F, R>());
        }
        // SAFETY: `Order` places `Term` (gate, up) outermost over contiguous `(B % 8, F % Hk)`.
        let paired = unsafe {
            kept.view().reshape::<
                Chips,
                Cluster<R>,
                KeptHalf<I, F, R>,
                m![Term, { B<R> } % 8, F % ({ Hk<I, F, R> })],
            >()
        };
        let gate =
            paired.tile::<m![Term], 1, m![Term = 1 # 2, { B<R> } % 8, F % ({ Hk<I, F, R> })]>(0);
        let up =
            paired.tile::<m![Term], 1, m![Term = 1 # 2, { B<R> } % 8, F % ({ Hk<I, F, R> })]>(1);
        // SAFETY: tiling `Term` to length 1 leaves contiguous `(B % 8, F % Hk)` in each half.
        let gate = unsafe {
            gate.reshape::<
                Chips,
                Cluster<R>,
                KeptHalf<I, F, R>,
                m![{ B<R> } % 8, F % ({ Hk<I, F, R> })],
            >()
        };
        let up = unsafe {
            up.reshape::<
                Chips,
                Cluster<R>,
                KeptHalf<I, F, R>,
                m![{ B<R> } % 8, F % ({ Hk<I, F, R> })],
            >()
        };
        let up_vrf: VrfTensor<
            f32,
            Chips,
            Cluster<R>,
            KeptHalf<I, F, R>,
            m![{ B<R> } % 8, F % ({ Hk<I, F, R> })],
        > = device
            .sub
            .begin(up)
            .fetch::<m![{ B<R> } % 8, F % ({ Hk<I, F, R> }) / 8], m![F % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ B<R> } % 8, F % ({ Hk<I, F, R> }) / 8], m![F % 8]>()
            .to_vrf();
        let mut product: HalfTile<I, F, R, Chips> = DmTensor::new();
        device
            .main
            .begin(gate)
            .fetch::<m![{ B<R> } % 8, F % ({ Hk<I, F, R> }) / 8], m![F % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ B<R> } % 8, F % ({ Hk<I, F, R> }) / 8], m![F % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ B<R> } % 8, F % ({ Hk<I, F, R> }) / 8, F % 8 / 4],
                m![F % 4],
            >()
            .vector_silu()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
            .vector_widen_concat::<m![{ B<R> } % 8, F % ({ Hk<I, F, R> }) / 8], m![F % 8]>()
            .vector_final()
            .cast::<bf16, m![F % 8 # 16]>()
            .commit_trim::<m![F % 8]>()
            .commit_view(product.view_mut());
        // SAFETY: the blocks split the rows in order; the pass selects its half-width columns.
        let blocked = unsafe { self.0.view_mut().reshape::<Chips, Blocked<R, F>>() };
        let tile = blocked
            .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, F]>(block)
            .tile::<m![F / ({ Hp<I, F, R> })], 1, m![
                { Bs<R> } = 1 #{!} ({ Bs<R> }),
                { B<R> },
                F / ({ Hp<I, F, R> }) = 1 #{!} (F / ({ Hp<I, F, R> })),
                F % ({ Hp<I, F, R> })
            ]>(pass);
        product.view().to_hbm_view(&mut device.tdma, tile);
    }
}

#[derive(Clone, Debug)]
pub(crate) struct C0Rows<I, O, R, const C0: usize>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName, const C0: usize> AxisName for C0Rows<I, O, R, C0> {
    const NAME: Ident = Ident::new("C0Rows");
    const SIZE: usize = if C0 < 32 && !Chunked::<I, O, R>::SIZE.is_multiple_of(32) {
        32
    } else {
        C0
    };
}

#[derive(Clone, Debug)]
pub(crate) struct C0RowGroupsPad<R>(PhantomData<R>);

impl<R: AxisName> AxisName for C0RowGroupsPad<R> {
    const NAME: Ident = Ident::new("C0RowGroupsPad");
    const SIZE: usize = Half::<R>::SIZE / 8;
}

#[derive(Clone, Debug)]
pub(crate) struct HalfPassOutputs<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for HalfPassOutputs<I, O, R> {
    const NAME: Ident = Ident::new("HalfPassOutputs");
    const SIZE: usize = PassOutputs::<I, O, R>::SIZE / 2;
}

#[derive(Clone, Debug)]
pub(crate) struct OutGroupsPad<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for OutGroupsPad<I, O, R> {
    const NAME: Ident = Ident::new("OutGroupsPad");
    const SIZE: usize = PassOutputs::<I, O, R>::SIZE / SliceOutputs::<I, O, R>::SIZE;
}

#[derive(Clone, Debug)]
struct HalfOutGroups<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for HalfOutGroups<I, O, R> {
    const NAME: Ident = Ident::new("HalfOutGroups");
    const SIZE: usize = OutGroupsPad::<I, O, R>::SIZE / 2;
}

#[derive(Clone, Debug)]
pub(crate) struct PeOutputs<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for PeOutputs<I, O, R> {
    const NAME: Ident = Ident::new("PeOutputs");
    const SIZE: usize = HalfPassOutputs::<I, O, R>::SIZE / 4;
}

#[derive(Clone, Debug)]
pub(crate) struct PeOutGroups<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for PeOutGroups<I, O, R> {
    const NAME: Ident = Ident::new("PeOutGroups");
    const SIZE: usize = HalfOutGroups::<I, O, R>::SIZE / 4;
}

#[derive(Clone, Debug)]
pub(crate) struct PeOutGroupsPad<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for PeOutGroupsPad<I, O, R> {
    const NAME: Ident = Ident::new("PeOutGroupsPad");
    const SIZE: usize = PeOutGroups::<I, O, R>::SIZE * 2;
}

#[derive(Clone, Debug)]
pub(crate) struct C0FillBlock<I, O, R, const C0: usize>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName, const C0: usize> AxisName for C0FillBlock<I, O, R, C0> {
    const NAME: Ident = Ident::new("C0FillBlock");
    const SIZE: usize =
        if C0Rows::<I, O, R, C0>::SIZE < 32 || Ks::<I, O, R>::SIZE.is_multiple_of(32) {
            8
        } else {
            32
        };
}

#[derive(Clone, Debug)]
pub(crate) struct C0FillK<I, O, R, const C0: usize>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName, const C0: usize> AxisName for C0FillK<I, O, R, C0> {
    const NAME: Ident = Ident::new("C0FillK");
    const SIZE: usize =
        if C0Rows::<I, O, R, C0>::SIZE < 32 || Ks::<I, O, R>::SIZE.is_multiple_of(32) {
            32
        } else {
            8
        };
}

type Hnp<I, O, R> = Symbol<HalfPassOutputs<I, O, R>>;
type Peo<I, O, R> = Symbol<PeOutputs<I, O, R>>;
type Pog<I, O, R> = Symbol<PeOutGroups<I, O, R>>;
type Pgp<I, O, R> = Symbol<PeOutGroupsPad<I, O, R>>;

pub(crate) type C0Cluster<I, O, R> = m![O % ({ Np<I, O, R> }) / ({ Hnp<I, O, R> })];
pub(crate) type C0Slices<I, O, R> = m![
    O % ({ Hnp<I, O, R> }) / ({ Peo<I, O, R> }),
    O % ({ Peo<I, O, R> }) / ({ Ns<I, O, R> }) # ({ Pgp<I, O, R> }),
    I / ({ Ks<I, O, R> })
];
pub(crate) type C0Kept<I, O, R, const C0: usize> = m![
    O % ({ Hnp<I, O, R> }) / ({ Peo<I, O, R> }),
    O % ({ Peo<I, O, R> }) / ({ Ns<I, O, R> }) # ({ Pgp<I, O, R> }),
    O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }),
    { Symbol<C0Rows<I, O, R, C0>> } / 8 # ({ Symbol<C0RowGroupsPad<R>> })
];
pub(crate) type C0KeptDm<I, O, R, Chips, const C0: usize, D = bf16> = DmTensor<
    D,
    Chips,
    C0Cluster<I, O, R>,
    C0Kept<I, O, R, C0>,
    m![{ Symbol<C0Rows<I, O, R, C0>> } % 8, O % ({ Nr<I, O, R> })],
>;
pub(crate) type C0Fp8Weight<I, O, R, Chips, Tile = DefaultTile> = DmTensor<
    f8e4m3,
    Chips,
    C0Cluster<I, O, R>,
    C0Slices<I, O, R>,
    m![
        O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
        I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
        O % ({ Po<I, O, Tile> }),
        I % ({ Pk<I, O, Tile> })
    ],
>;
pub(crate) type C0ScaleDm<I, O, R, Chips, const C0: usize> =
    DmTensor<f32, Chips, C0Cluster<I, O, R>, C0Kept<I, O, R, C0>, m![O % ({ Nr<I, O, R> })]>;
pub(crate) type C0Slab<I, O, R, Chips, const C0: usize, Tile = DefaultTile> = (
    C0Fp8Weight<I, O, R, Chips, Tile>,
    C0ScaleDm<I, O, R, Chips, C0>,
);
pub(crate) type C0ActScaleDm<I, O, R, Chips, const C0: usize> = DmTensor<
    f32,
    Chips,
    C0Cluster<I, O, R>,
    C0Kept<I, O, R, C0>,
    m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
>;
pub(crate) type C0Fp8Register<I, O, R, Chips, const C0: usize> = TrfTensor<
    f8e4m3,
    Chips,
    C0Cluster<I, O, R>,
    C0Slices<I, O, R>,
    m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
    m![
        { Symbol<C0Rows<I, O, R, C0>> } / ({ Symbol<C0FillBlock<I, O, R, C0>> }),
        I % ({ Ks<I, O, R> }) / ({ Symbol<C0FillK<I, O, R, C0>> }),
        { Symbol<C0Rows<I, O, R, C0>> } % ({ Symbol<C0FillBlock<I, O, R, C0>> }) / 8,
        I % ({ Symbol<C0FillK<I, O, R, C0>> })
    ],
>;
pub(crate) type C0W8A8Operand<I, O, R, Chips, const C0: usize> = (
    C0Fp8Register<I, O, R, Chips, C0>,
    C0ActScaleDm<I, O, R, Chips, C0>,
);
pub(crate) type C0InDm<I, O, R, Chips, const C0: usize> = DmTensor<
    bf16,
    Chips,
    C0Cluster<I, O, R>,
    C0Slices<I, O, R>,
    m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ Ks<I, O, R> })],
>;
type C0Quant<I, O, R, const C0: usize> = Quantization<
    m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ Ks<I, O, R> }) / 8],
    m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ Ks<I, O, R> }) / 4],
    I,
    m![{ Symbol<C0Rows<I, O, R, C0>> }],
    m![
        O % ({ Hnp<I, O, R> }) / ({ Peo<I, O, R> }),
        O % ({ Peo<I, O, R> }) / ({ Ns<I, O, R> }) # ({ Pgp<I, O, R> }),
        { Cp<I, O, R> }
    ],
    m![{ Symbol<C0Rows<I, O, R, C0>> } / 4],
    m![{ Symbol<C0Rows<I, O, R, C0>> } % 4],
>;
type C0QuantScalesDm<I, O, R, Chips, const C0: usize> = DmTensor<
    f32,
    Chips,
    C0Cluster<I, O, R>,
    m![
        O % ({ Hnp<I, O, R> }) / ({ Peo<I, O, R> }),
        O % ({ Peo<I, O, R> }) / ({ Ns<I, O, R> }) # ({ Pgp<I, O, R> }),
        { Cp<I, O, R> }
    ],
    m![{ Symbol<C0Rows<I, O, R, C0>> }],
>;
pub(super) type C0Folded<I, O, R, Tile, const C0: usize> = m![
    O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }),
    O % ({ Nr<I, O, R> }) / ({ Po<I, O, Tile> }),
    { Symbol<C0Rows<I, O, R, C0>> } / 8,
    O % ({ Po<I, O, Tile> })
];

pub(crate) const fn can_c0_wave<I: AxisName, O: AxisName, R: AxisName, Tile: AxisName>() -> bool {
    <Passes<I, O, R> as AxisName>::SIZE == 1
        && PacketK::<I, O, Tile>::SIZE >= 8
        && <Half<R> as AxisName>::SIZE >= 64
        && (PassOutputs::<I, O, R>::SIZE / SliceOutputs::<I, O, R>::SIZE).is_multiple_of(8)
}

pub(crate) const fn can_c0_shard<I: AxisName, O: AxisName, R: AxisName, Tile: AxisName>() -> bool {
    <super::RowBlocks<R> as AxisName>::SIZE == 1 && can_c0_wave::<I, O, R, Tile>()
}

/// Whether `(I, GateUp<F>, R)` supports in-DM paired gate/up loading and SwiGLU output fusion.
pub(crate) const fn can_fuse_swiglu<I: AxisName, F: AxisName, R: AxisName>() -> bool {
    let ns = <SliceOutputs<I, GateUp<F>, R> as AxisName>::SIZE;
    let nr = <KeptOutputs<I, GateUp<F>, R> as AxisName>::SIZE;
    let hk = nr / 2;
    ns == 4 * nr
        && nr.is_multiple_of(2)
        && hk.is_multiple_of(64)
        && (hk * 2).is_multiple_of(256)
        && <PassOutputs<I, GateUp<F>, R> as AxisName>::SIZE.is_multiple_of(2)
}

fn contract_w8a16_view<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName, D, E>(
    device: &mut Device,
    (codes, scale_dm): &(Fp8Weight<I, O, R, Chips, Tile>, ScaleDm<I, O, R, Chips>),
    register: &Register<I, O, R, Chips>,
    kept: DmTensorViewMut<'_, D, Chips, Cluster<R>, Kept<I, O, R>, E>,
) where
    D: Rounding,
    E: M,
{
    let scale: VrfTensor<
        f32,
        Chips,
        Cluster<R>,
        Kept<I, O, R>,
        m![O % ({ Nr<I, O, R> }) / 8, O % 8],
    > = device
        .sub
        .begin(scale_dm.view())
        .fetch::<m![O % ({ Nr<I, O, R> }) / 8], m![O % 8]>()
        .collect::<m![O % ({ Nr<I, O, R> }) / 8], m![O % 8]>()
        .to_vrf();
    let sums = Chunked::<I, O, R>::packets_fp8(device, codes, register)
        .vector_init()
        .vector_inter_slice_reduce::<Kept<I, O, R>, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![O % ({ Nr<I, O, R> }) / 8, O % 8, { B<R> } % 8 / 4],
            m![{ B<R> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale)
        .vector_widen_concat::<m![O % ({ Nr<I, O, R> }) / 8, O % 8], m![{ B<R> } % 8]>()
        .vector_final();
    D::to_dm_view(sums, kept);
}

pub(super) fn fill_fp8_trf_view<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    E: M,
>(
    device: &mut Device,
    coded: DmTensorView<'_, f8e4m3, Chips, Cluster<R>, Slices<I, O, R>, E>,
) -> Fp8Register<I, O, R, Chips, Tile> {
    device
        .sub
        .begin(coded)
        .fetch::<m![
            { B<R> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { B<R> } % ({ Hr<R> }) / ({ Symbol<Fp8FillBlock<I, O, Tile>> })
        ], m![
            { B<R> } % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8,
            I % ({ Pk<I, O, Tile> })
        ]>()
        .collect::<m![
            { B<R> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { B<R> } % ({ Hr<R> }) / ({ Symbol<Fp8FillBlock<I, O, Tile>> })
        ], m![
            { B<R> } % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8,
            I % ({ Pk<I, O, Tile> })
        ]>()
        .to_trf()
}

fn fill_fp8_trf<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName>(
    device: &mut Device,
    coded: &DmTensor<f8e4m3, Chips, Cluster<R>, Slices<I, O, R>, Lines<I, O, R>>,
) -> Fp8Register<I, O, R, Chips, Tile> {
    fill_fp8_trf_view::<I, O, R, Chips, Tile, _>(device, coded.view())
}

pub(super) fn load_quantized_block<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    Tile: AxisName,
>(
    device: &mut Device,
    input: &QuantizedRows<R, I, P, Chips>,
    block: usize,
    coded: &mut AllCodedDm<I, O, R, Chips>,
    row_scales: &mut AllActScaleDm<I, O, R, Chips>,
) {
    assert!(P == CopyParts::<I, O, R>::SIZE || P == 1);
    assert!(<Hr<R> as M>::SIZE == 128);
    const {
        assert!(PacketK::<I, O, Tile>::SIZE >= 8);
    }
    if const { P == 1 && KGroup::<I, O, R>::SIZE > 1 } {
        let mut burst_dm: DmTensor<
            f8e4m3,
            Chips,
            Cluster<R>,
            m![
                O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }),
                I / ({ Kb<I, O, R> }),
                1 # ({ Kg<I, O, R> })
            ],
            m![
                { B<R> } % ({ Hr<R> }),
                I % ({ Kb<I, O, R> }) / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ],
        > = DmTensor::new();
        // SAFETY: when `P == 1`, `codes` is row-major `[R, I]`; grouping `Kg` K-chunks yields 256-B bursts.
        let codes = unsafe {
            input.codes.view().reshape::<Chips, m![
                { Bs<R> },
                { B<R> } / ({ Hr<R> }),
                { B<R> } % ({ Hr<R> }),
                I / ({ Kb<I, O, R> }),
                I % ({ Kb<I, O, R> }) / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ]>()
        };
        codes
            .tile::<m![{ Bs<R> }], 1, m![
                { Bs<R> } = 1 # ({ Bs<R> }),
                { B<R> } / ({ Hr<R> }),
                { B<R> } % ({ Hr<R> }),
                I / ({ Kb<I, O, R> }),
                I % ({ Kb<I, O, R> }) / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ]>(block)
            .to_dm_view(&mut device.tdma, burst_dm.view_mut());
        burst_dm.view().to_dm_view(
            &mut device.tdma,
            coded.view_mut().tile::<m![{ Bs<R> }], 1, m![
                { Bs<R> } = 1 #{!} ({ Bs<R> }),
                { B<R> } % ({ Hr<R> }),
                I % ({ Ks<I, O, R> })
            ]>(block),
        );
    } else if const { P == 1 } {
        // SAFETY: when `P == 1`, `codes` is row-major `[R, I]` split across `[Bs, B/Hr, B%Hr, I/Ks, I%Ks]`.
        let codes = unsafe {
            input.codes.view().reshape::<Chips, m![
                { Bs<R> },
                { B<R> } / ({ Hr<R> }),
                { B<R> } % ({ Hr<R> }),
                I / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ]>()
        };
        codes
            .tile::<m![{ Bs<R> }], 1, m![
                { Bs<R> } = 1 # ({ Bs<R> }),
                { B<R> } / ({ Hr<R> }),
                { B<R> } % ({ Hr<R> }),
                I / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ]>(block)
            .to_dm_view(
                &mut device.tdma,
                coded.view_mut().tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 #{!} ({ Bs<R> }),
                    { B<R> } % ({ Hr<R> }),
                    I % ({ Ks<I, O, R> })
                ]>(block),
            );
    } else {
        // SAFETY: `R / 128 == Bs<R> * 2` and `I / P == Chunked<I, O, R>`.
        let codes = unsafe {
            input.codes.view().reshape::<Chips, m![
                { Bs<R> },
                { B<R> } / ({ Hr<R> }),
                I / ({ Ks<I, O, R> }),
                { B<R> } % ({ Hr<R> }),
                I % ({ Ks<I, O, R> })
            ]>()
        };
        codes
            .tile::<m![{ Bs<R> }], 1, m![
                { Bs<R> } = 1 # ({ Bs<R> }),
                { B<R> } / ({ Hr<R> }),
                I / ({ Ks<I, O, R> }),
                { B<R> } % ({ Hr<R> }),
                I % ({ Ks<I, O, R> })
            ]>(block)
            .to_dm_view(
                &mut device.tdma,
                coded.view_mut().tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 #{!} ({ Bs<R> }),
                    { B<R> } % ({ Hr<R> }),
                    I % ({ Ks<I, O, R> })
                ]>(block),
            );
    }
    // SAFETY: `R == Bs<R> * B<R>`.
    let scales = unsafe {
        input
            .scales
            .view()
            .reshape::<Chips, m![{ Bs<R> }, { B<R> }]>()
    };
    scales
        .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 # ({ Bs<R> }), { B<R> }]>(block)
        .to_dm_view(
            &mut device.tdma,
            row_scales
                .view_mut()
                .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> } % 8]>(block),
        );
}

pub(super) fn load_quantized_dm<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    Tile: AxisName,
>(
    device: &mut Device,
    input: &QuantizedRows<R, I, P, Chips>,
    block: usize,
    coded: &mut DmTensor<f8e4m3, Chips, Cluster<R>, Slices<I, O, R>, Lines<I, O, R>>,
    row_scales: &mut ActScaleDm<I, O, R, Chips>,
) {
    const {
        assert!(P == CopyParts::<I, O, R>::SIZE || P == 1);
        assert!(<Hr<R> as M>::SIZE == 128);
        assert!(PacketK::<I, O, Tile>::SIZE >= 8);
    }
    if const { P == 1 && KGroup::<I, O, R>::SIZE > 1 } {
        let mut burst_dm: DmTensor<
            f8e4m3,
            Chips,
            Cluster<R>,
            m![
                O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }),
                I / ({ Kb<I, O, R> }),
                1 # ({ Kg<I, O, R> })
            ],
            m![
                { B<R> } % ({ Hr<R> }),
                I % ({ Kb<I, O, R> }) / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ],
        > = DmTensor::new();
        // SAFETY: when `P == 1`, `codes` is row-major `[R, I]`; grouping `Kg` K-chunks yields 256-B bursts.
        let codes = unsafe {
            input.codes.view().reshape::<Chips, m![
                { Bs<R> },
                { B<R> } / ({ Hr<R> }),
                { B<R> } % ({ Hr<R> }),
                I / ({ Kb<I, O, R> }),
                I % ({ Kb<I, O, R> }) / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ]>()
        };
        codes
            .tile::<m![{ Bs<R> }], 1, m![
                { Bs<R> } = 1 # ({ Bs<R> }),
                { B<R> } / ({ Hr<R> }),
                { B<R> } % ({ Hr<R> }),
                I / ({ Kb<I, O, R> }),
                I % ({ Kb<I, O, R> }) / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ]>(block)
            .to_dm_view(&mut device.tdma, burst_dm.view_mut());
        burst_dm
            .view()
            .to_dm_view(&mut device.tdma, coded.view_mut());
    } else if const { P == 1 } {
        // SAFETY: when `P == 1`, `codes` is row-major `[R, I]` split across `[Bs, B/Hr, B%Hr, I/Ks, I%Ks]`.
        let codes = unsafe {
            input.codes.view().reshape::<Chips, m![
                { Bs<R> },
                { B<R> } / ({ Hr<R> }),
                { B<R> } % ({ Hr<R> }),
                I / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ]>()
        };
        codes
            .tile::<m![{ Bs<R> }], 1, m![
                { Bs<R> } = 1 # ({ Bs<R> }),
                { B<R> } / ({ Hr<R> }),
                { B<R> } % ({ Hr<R> }),
                I / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ]>(block)
            .to_dm_view(&mut device.tdma, coded.view_mut());
    } else {
        // SAFETY: `R / 128 == Bs<R> * 2` and `I / P == Chunked<I, O, R>`.
        let codes = unsafe {
            input.codes.view().reshape::<Chips, m![
                { Bs<R> },
                { B<R> } / ({ Hr<R> }),
                I / ({ Ks<I, O, R> }),
                { B<R> } % ({ Hr<R> }),
                I % ({ Ks<I, O, R> })
            ]>()
        };
        codes
            .tile::<m![{ Bs<R> }], 1, m![
                { Bs<R> } = 1 # ({ Bs<R> }),
                { B<R> } / ({ Hr<R> }),
                I / ({ Ks<I, O, R> }),
                { B<R> } % ({ Hr<R> }),
                I % ({ Ks<I, O, R> })
            ]>(block)
            .to_dm_view(&mut device.tdma, coded.view_mut());
    }
    // SAFETY: `R == Bs<R> * B<R>`.
    let scales = unsafe {
        input
            .scales
            .view()
            .reshape::<Chips, m![{ Bs<R> }, { B<R> }]>()
    };
    scales
        .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 # ({ Bs<R> }), { B<R> }]>(block)
        .to_dm_view(&mut device.tdma, row_scales.view_mut());
}

pub(super) fn load_quantized_dm_owned<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    Tile: AxisName,
>(
    device: &mut Device,
    input: &QuantizedRows<R, I, P, Chips>,
    block: usize,
) -> (
    DmTensor<f8e4m3, Chips, Cluster<R>, Slices<I, O, R>, Lines<I, O, R>>,
    ActScaleDm<I, O, R, Chips>,
) {
    assert!(P == CopyParts::<I, O, R>::SIZE || P == 1);
    assert!(<Hr<R> as M>::SIZE == 128);
    assert!(PacketK::<I, O, Tile>::SIZE >= 8);
    let coded: DmTensor<f8e4m3, Chips, Cluster<R>, Slices<I, O, R>, Lines<I, O, R>> = if const {
        P == 1
            && KGroup::<I, O, R>::SIZE > 1
            && Half::<R>::SIZE.is_multiple_of(KGroup::<I, O, R>::SIZE)
    } {
        type Krt<I0, O0, R0> = Symbol<KGroupRowTile<I0, O0, R0>>;
        // SAFETY: when `P == 1`, `codes` is row-major `[R, I]`; splitting rows across `Kg`
        // keeps 256-B bursts while activating all 256 slices for the `StoS` transpose.
        let burst_dm: DmTensor<
            f8e4m3,
            Chips,
            Cluster<R>,
            m![
                O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }),
                I / ({ Kb<I, O, R> }),
                { B<R> } % ({ Hr<R> }) / ({ Krt<I, O, R> })
            ],
            m![
                { B<R> } % ({ Krt<I, O, R> }),
                I % ({ Kb<I, O, R> }) / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ],
        > = unsafe {
            input.codes.view().reshape::<Chips, m![
                { Bs<R> },
                { B<R> } / ({ Hr<R> }),
                { B<R> } % ({ Hr<R> }),
                I / ({ Kb<I, O, R> }),
                I % ({ Kb<I, O, R> }) / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ]>()
        }
        .tile::<m![{ Bs<R> }], 1, m![
            { Bs<R> } = 1 # ({ Bs<R> }),
            { B<R> } / ({ Hr<R> }),
            { B<R> } % ({ Hr<R> }),
            I / ({ Kb<I, O, R> }),
            I % ({ Kb<I, O, R> }) / ({ Ks<I, O, R> }),
            I % ({ Ks<I, O, R> })
        ]>(block)
        .to_dm(&mut device.tdma);
        let mut out: DmTensor<f8e4m3, Chips, Cluster<R>, Slices<I, O, R>, Lines<I, O, R>> =
            DmTensor::new();
        burst_dm.view().to_dm_view(&mut device.tdma, out.view_mut());
        out
    } else if const { P == 1 && KGroup::<I, O, R>::SIZE > 1 } {
        // SAFETY: when `P == 1`, `codes` is row-major `[R, I]`; grouping `Kg` K-chunks yields 256-B bursts.
        let burst_dm: DmTensor<
            f8e4m3,
            Chips,
            Cluster<R>,
            m![
                O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }),
                I / ({ Kb<I, O, R> }),
                1 # ({ Kg<I, O, R> })
            ],
            m![
                { B<R> } % ({ Hr<R> }),
                I % ({ Kb<I, O, R> }) / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ],
        > = unsafe {
            input.codes.view().reshape::<Chips, m![
                { Bs<R> },
                { B<R> } / ({ Hr<R> }),
                { B<R> } % ({ Hr<R> }),
                I / ({ Kb<I, O, R> }),
                I % ({ Kb<I, O, R> }) / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ]>()
        }
        .tile::<m![{ Bs<R> }], 1, m![
            { Bs<R> } = 1 # ({ Bs<R> }),
            { B<R> } / ({ Hr<R> }),
            { B<R> } % ({ Hr<R> }),
            I / ({ Kb<I, O, R> }),
            I % ({ Kb<I, O, R> }) / ({ Ks<I, O, R> }),
            I % ({ Ks<I, O, R> })
        ]>(block)
        .to_dm(&mut device.tdma);
        let mut out: DmTensor<f8e4m3, Chips, Cluster<R>, Slices<I, O, R>, Lines<I, O, R>> =
            DmTensor::new();
        burst_dm.view().to_dm_view(&mut device.tdma, out.view_mut());
        out
    } else if const { P == 1 } {
        // SAFETY: when `P == 1`, `codes` is row-major `[R, I]` split across `[Bs, B/Hr, B%Hr, I/Ks, I%Ks]`.
        unsafe {
            input.codes.view().reshape::<Chips, m![
                { Bs<R> },
                { B<R> } / ({ Hr<R> }),
                { B<R> } % ({ Hr<R> }),
                I / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ]>()
        }
        .tile::<m![{ Bs<R> }], 1, m![
            { Bs<R> } = 1 # ({ Bs<R> }),
            { B<R> } / ({ Hr<R> }),
            { B<R> } % ({ Hr<R> }),
            I / ({ Ks<I, O, R> }),
            I % ({ Ks<I, O, R> })
        ]>(block)
        .to_dm(&mut device.tdma)
    } else {
        // SAFETY: `R / 128 == Bs<R> * 2` and `I / P == Chunked<I, O, R>`.
        unsafe {
            input.codes.view().reshape::<Chips, m![
                { Bs<R> },
                { B<R> } / ({ Hr<R> }),
                I / ({ Ks<I, O, R> }),
                { B<R> } % ({ Hr<R> }),
                I % ({ Ks<I, O, R> })
            ]>()
        }
        .tile::<m![{ Bs<R> }], 1, m![
            { Bs<R> } = 1 # ({ Bs<R> }),
            { B<R> } / ({ Hr<R> }),
            I / ({ Ks<I, O, R> }),
            { B<R> } % ({ Hr<R> }),
            I % ({ Ks<I, O, R> })
        ]>(block)
        .to_dm(&mut device.tdma)
    };
    // SAFETY: `R == Bs<R> * B<R>`.
    let row_scales: ActScaleDm<I, O, R, Chips> = unsafe {
        input
            .scales
            .view()
            .reshape::<Chips, m![{ Bs<R> }, { B<R> }]>()
    }
    .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 # ({ Bs<R> }), { B<R> }]>(block)
    .to_dm(&mut device.tdma);
    (coded, row_scales)
}

pub(super) fn load_weight_scale_vrf<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    scale_dm: &ScaleDm<I, O, R, Chips>,
) -> WeightScaleVrf<I, O, R, Chips> {
    device
        .sub
        .begin(scale_dm.view())
        .fetch::<m![O % ({ Nr<I, O, R> }) / 8], m![O % 8]>()
        .collect::<m![O % ({ Nr<I, O, R> }) / 8], m![O % 8]>()
        .to_vrf()
}

pub(super) fn load_act_scale_vrf_view<I: AxisName, O: AxisName, R: AxisName, Chips: M, E: M>(
    device: &mut Device,
    row_scales: DmTensorView<'_, f32, Chips, Cluster<R>, Kept<I, O, R>, E>,
) -> ActScaleVrf<I, O, R, Chips> {
    device
        .sub
        .begin(row_scales)
        .fetch::<m![1], m![{ B<R> } % 8]>()
        .collect::<m![1], m![{ B<R> } % 8]>()
        .to_vrf()
}

fn load_act_scale_vrf<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    row_scales: &ActScaleDm<I, O, R, Chips>,
) -> ActScaleVrf<I, O, R, Chips> {
    load_act_scale_vrf_view::<I, O, R, Chips, _>(device, row_scales.view())
}

pub(super) fn contract_w8a8_vrf_view<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    D,
    E,
>(
    device: &mut Device,
    codes: &Fp8Weight<I, O, R, Chips, Tile>,
    weight_scale: &WeightScaleVrf<I, O, R, Chips>,
    register: &Fp8Register<I, O, R, Chips, Tile>,
    act_scale: &ActScaleVrf<I, O, R, Chips>,
    kept: DmTensorViewMut<'_, D, Chips, Cluster<R>, Kept<I, O, R>, E>,
) where
    D: Rounding,
    E: M,
{
    let sums = Chunked::<I, O, R>::packets_w8a8(device, codes, register)
        .vector_init()
        .vector_inter_slice_reduce::<Kept<I, O, R>, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![O % ({ Nr<I, O, R> }) / 8, O % 8, { B<R> } % 8 / 4],
            m![{ B<R> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight_scale)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_scale)
        .vector_widen_concat::<m![O % ({ Nr<I, O, R> }) / 8, O % 8], m![{ B<R> } % 8]>()
        .vector_final();
    D::to_dm_view(sums, kept);
}

fn contract_w8a8<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName, D, E>(
    device: &mut Device,
    slab: &(Fp8Weight<I, O, R, Chips, Tile>, ScaleDm<I, O, R, Chips>),
    operand: (
        &Fp8Register<I, O, R, Chips, Tile>,
        &ActScaleDm<I, O, R, Chips>,
    ),
    kept: &mut Result<D, I, O, R, Chips, E>,
) where
    D: Rounding,
    E: M,
{
    contract_w8a8_view(device, slab, operand, kept.view_mut());
}

fn contract_w8a8_view<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName, D, E>(
    device: &mut Device,
    (codes, scale_dm): &(Fp8Weight<I, O, R, Chips, Tile>, ScaleDm<I, O, R, Chips>),
    (register, row_scales): (
        &Fp8Register<I, O, R, Chips, Tile>,
        &ActScaleDm<I, O, R, Chips>,
    ),
    kept: DmTensorViewMut<'_, D, Chips, Cluster<R>, Kept<I, O, R>, E>,
) where
    D: Rounding,
    E: M,
{
    let weight_scale = load_weight_scale_vrf::<I, O, R, Chips>(device, scale_dm);
    let act_scale = load_act_scale_vrf::<I, O, R, Chips>(device, row_scales);
    contract_w8a8_vrf_view(device, codes, &weight_scale, register, &act_scale, kept);
}

pub(crate) fn finish_w8a8<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    SourceOrder: M,
>(
    device: &mut Device,
    landed: &InDm<I, O, R, Chips, SourceOrder>,
    scales: &QuantScalesDm<I, O, R, Chips>,
) -> W8A8Operand<I, O, R, Chips, Tile> {
    // SAFETY: every K-group slice holds the same reduced per-row dynamic scale.
    let broadcast = unsafe {
        scales
            .view()
            .reshape::<Chips, Cluster<R>, Slices<I, O, R>, m![{ B<R> } % ({ Hr<R> })]>()
    };
    let factors: VrfTensor<f32, Chips, Cluster<R>, Slices<I, O, R>, m![{ B<R> } % ({ Hr<R> })]> =
        device
            .sub
            .begin(broadcast)
            .fetch::<m![{ B<R> } % ({ Hr<R> }) / 8], m![{ B<R> } % 8]>()
            .collect::<m![{ B<R> } % ({ Hr<R> }) / 8], m![{ B<R> } % 8]>()
            .to_vrf();
    let mut coded: DmTensor<f8e4m3, Chips, Cluster<R>, Slices<I, O, R>, Lines<I, O, R>> =
        DmTensor::new();
    RowQuant::<I, O, R>::rows(&mut device.main, landed.view(), &factors)
        .commit_view(coded.view_mut());
    let register = fill_fp8_trf::<I, O, R, Chips, Tile>(device, &coded);
    let mut row_scales: ActScaleDm<I, O, R, Chips> = DmTensor::new();
    scales
        .view()
        .slice_tile::<m![{ Cp<I, O, R> }], 1, m![
            O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }),
            { Cp<I, O, R> } = 1 # ({ Cp<I, O, R> })
        ]>(0)
        .to_dm_view(&mut device.tdma, row_scales.view_mut());
    (register, row_scales)
}

pub(crate) fn row_max_w8a8<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    SourceOrder: M,
>(
    device: &mut Device,
    landed: &InDm<I, O, R, Chips, SourceOrder>,
) -> QuantScalesDm<I, O, R, Chips> {
    let mut scales: QuantScalesDm<I, O, R, Chips> = DmTensor::new();
    RowQuant::<I, O, R>::scales_f32(&mut device.main, landed.view()).commit_view(scales.view_mut());
    scales
}

fn c0_row_max<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName, const C0: usize>(
    device: &mut Device,
    landed: &C0InDm<I, O, R, Chips, C0>,
) -> C0QuantScalesDm<I, O, R, Chips, C0> {
    let mut scales: C0QuantScalesDm<I, O, R, Chips, C0> = DmTensor::new();
    C0Quant::<I, O, R, C0>::scales_f32(&mut device.main, landed.view())
        .commit_view(scales.view_mut());
    scales
}

fn c0_finish<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName, const C0: usize>(
    device: &mut Device,
    landed: &C0InDm<I, O, R, Chips, C0>,
    scales: &C0QuantScalesDm<I, O, R, Chips, C0>,
) -> C0W8A8Operand<I, O, R, Chips, C0> {
    // SAFETY: every K-group slice holds the same reduced per-row dynamic scale.
    let broadcast = unsafe {
        scales
            .view()
            .reshape::<Chips, C0Cluster<I, O, R>, C0Slices<I, O, R>, m![{ Symbol<C0Rows<I, O, R, C0>> }]>()
    };
    let factors: VrfTensor<
        f32,
        Chips,
        C0Cluster<I, O, R>,
        C0Slices<I, O, R>,
        m![{ Symbol<C0Rows<I, O, R, C0>> }],
    > = device
        .sub
        .begin(broadcast)
        .fetch::<m![{ Symbol<C0Rows<I, O, R, C0>> } / 8], m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>()
        .collect::<m![{ Symbol<C0Rows<I, O, R, C0>> } / 8], m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>()
        .to_vrf();
    let mut coded: DmTensor<
        f8e4m3,
        Chips,
        C0Cluster<I, O, R>,
        C0Slices<I, O, R>,
        m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ Ks<I, O, R> })],
    > = DmTensor::new();
    C0Quant::<I, O, R, C0>::rows(&mut device.main, landed.view(), &factors)
        .commit_view(coded.view_mut());
    let register: C0Fp8Register<I, O, R, Chips, C0> = device
        .sub
        .begin(coded.view())
        .fetch::<m![
            { Symbol<C0Rows<I, O, R, C0>> } % 8,
            { Symbol<C0Rows<I, O, R, C0>> } / ({ Symbol<C0FillBlock<I, O, R, C0>> }),
            I % ({ Ks<I, O, R> }) / ({ Symbol<C0FillK<I, O, R, C0>> })
        ], m![
            { Symbol<C0Rows<I, O, R, C0>> } % ({ Symbol<C0FillBlock<I, O, R, C0>> }) / 8,
            I % ({ Symbol<C0FillK<I, O, R, C0>> })
        ]>()
        .collect::<m![
            { Symbol<C0Rows<I, O, R, C0>> } % 8,
            { Symbol<C0Rows<I, O, R, C0>> } / ({ Symbol<C0FillBlock<I, O, R, C0>> }),
            I % ({ Ks<I, O, R> }) / ({ Symbol<C0FillK<I, O, R, C0>> })
        ], m![
            { Symbol<C0Rows<I, O, R, C0>> } % ({ Symbol<C0FillBlock<I, O, R, C0>> }) / 8,
            I % ({ Symbol<C0FillK<I, O, R, C0>> })
        ]>()
        .to_trf();
    let mut row_scales: C0ActScaleDm<I, O, R, Chips, C0> = DmTensor::new();
    scales
        .view()
        .slice_tile::<m![{ Cp<I, O, R> }], 1, m![
            O % ({ Hnp<I, O, R> }) / ({ Peo<I, O, R> }),
            O % ({ Peo<I, O, R> }) / ({ Ns<I, O, R> }) # ({ Pgp<I, O, R> }),
            { Cp<I, O, R> } = 1 # ({ Cp<I, O, R> })
        ]>(0)
        .to_dm_view(&mut device.tdma, row_scales.view_mut());
    (register, row_scales)
}

pub(crate) fn load_w8a8_c0<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    const C0: usize,
>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chips, m![R, I]>,
) -> C0W8A8Operand<I, O, R, Chips, C0> {
    assert!(<Bs<R> as M>::SIZE == 1);
    const {
        assert!(PacketK::<I, O, Tile>::SIZE >= 8);
        assert!(C0 <= Half::<R>::SIZE && C0.is_multiple_of(8));
    }
    let mut in_dm: C0InDm<I, O, R, Chips, C0> = DmTensor::new();
    // SAFETY: padded outer `R` selects the first `C0` contiguous rows and broadcasts them to all 8 PEs.
    unsafe {
        input
            .view()
            .reshape::<Chips, m![{ Symbol<C0Rows<I, O, R, C0>> } # R, I]>()
    }
    .to_dm_view(&mut device.tdma, unsafe {
        in_dm.view_mut().reshape::<
            Chips,
            m![2],
            m![4, { Pog<I, O, R> } # ({ Pgp<I, O, R> }), I / ({ Ks<I, O, R> })],
            m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ Ks<I, O, R> })],
        >()
    });
    let qscales = c0_row_max::<I, O, R, Chips, Tile, C0>(device, &in_dm);
    c0_finish::<I, O, R, Chips, Tile, C0>(device, &in_dm, &qscales)
}

fn contract_w8a8_c0<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    const C0: usize,
>(
    device: &mut Device,
    (codes, scale_dm): &(
        C0Fp8Weight<I, O, R, Chips, Tile>,
        C0ScaleDm<I, O, R, Chips, C0>,
    ),
    (register, row_scales): &C0W8A8Operand<I, O, R, Chips, C0>,
    kept: &mut C0KeptDm<I, O, R, Chips, C0>,
) {
    type Wf<I, O, T> = Symbol<Fp8WeightFetchOut<I, O, T>>;
    type Cf<I, O, T> = Symbol<Fp8CollectOut<I, O, T>>;
    let weight_scale: VrfTensor<
        f32,
        Chips,
        C0Cluster<I, O, R>,
        C0Kept<I, O, R, C0>,
        m![O % ({ Nr<I, O, R> }) / 8, O % 8],
    > = device
        .sub
        .begin(scale_dm.view())
        .fetch::<m![O % ({ Nr<I, O, R> }) / 8], m![O % 8]>()
        .collect::<m![O % ({ Nr<I, O, R> }) / 8], m![O % 8]>()
        .to_vrf();
    let act_scale: VrfTensor<
        f32,
        Chips,
        C0Cluster<I, O, R>,
        C0Kept<I, O, R, C0>,
        m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
    > = device
        .sub
        .begin(row_scales.view())
        .fetch::<m![1], m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>()
        .collect::<m![1], m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>()
        .to_vrf();
    let sums = device
        .main
        .begin(codes.view())
        .fetch::<
            m![O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }), I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }), O % ({ Po<I, O, Tile> }) / ({ Wf<I, O, Tile> })],
            m![O % ({ Wf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
        >()
        .collect::<
            m![(O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }), I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> })), O % ({ Po<I, O, Tile> }) / ({ Cf<I, O, Tile> })],
            m![O % ({ Cf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
        >()
        .contract_outer::<
            m![
                O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
                { Symbol<C0Rows<I, O, R, C0>> } / 8
            ],
            m![O % ({ Po<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
            _,
            _,
            _,
        >(register)
        .contract_packet::<m![O % ({ Po<I, O, Tile> })]>()
        .contract_time::<m![O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }), { Symbol<C0Rows<I, O, R, C0>> } / 8]>()
        .contract_lane::<C0Folded<I, O, R, Tile, C0>, m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_inter_slice_reduce::<C0Kept<I, O, R, C0>, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![O % ({ Nr<I, O, R> }) / 8, O % 8, { Symbol<C0Rows<I, O, R, C0>> } % 8 / 4],
            m![{ Symbol<C0Rows<I, O, R, C0>> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &weight_scale)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &act_scale)
        .vector_widen_concat::<m![O % ({ Nr<I, O, R> }) / 8, O % 8], m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>()
        .vector_final();
    Rounded::tail::<
        _,
        _,
        _,
        _,
        m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
        m![O % ({ Nr<I, O, R> }) / 4, { Symbol<C0Rows<I, O, R, C0>> } % 8],
        m![O % 4],
        _,
        _,
    >(sums, kept.view_mut());
}

pub(crate) fn load_w8a8_c0_gathered<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    const C0: usize,
>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chips, m![R, I]>,
    offsets: &HbmTensor<i32, Chips, m![{ Symbol<C0Rows<I, O, R, C0>> }]>,
) -> C0W8A8Operand<I, O, R, Chips, C0> {
    const {
        assert!(PacketK::<I, O, Tile>::SIZE >= 8);
        assert!(C0 <= Half::<R>::SIZE && C0.is_multiple_of(8));
        assert!(I::SIZE.is_multiple_of(256));
    }
    let gathered: DmTensor<
        bf16,
        Chips,
        m![I / (I / 2)],
        m![I % (I / 2) / (I / 4), { Symbol<C0Rows<I, O, R, C0>> } # 128],
        m![I % (I / 4)],
    > = input
        .view()
        .gather::<m![R], m![I]>()
        .by_byte_offsets::<m![{ Symbol<C0Rows<I, O, R, C0>> }]>(offsets)
        .to_dm(&mut device.tdma);
    let gathered_hbm: HbmTensor<bf16, Chips, m![{ Symbol<C0Rows<I, O, R, C0>> }, I]> =
        gathered.to_hbm(&mut device.tdma);
    let mut in_dm: C0InDm<I, O, R, Chips, C0> = DmTensor::new();
    // SAFETY: `gathered_hbm` holds `C0` contiguous rows; anonymous `[2, 4, Pog # Pgp]` broadcasts them.
    let dst = unsafe {
        in_dm.view_mut().reshape::<
            Chips,
            m![2],
            m![4, { Pog<I, O, R> } # ({ Pgp<I, O, R> }), I / ({ Ks<I, O, R> })],
            m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ Ks<I, O, R> })],
        >()
    };
    gathered_hbm.view().to_dm_view(&mut device.tdma, dst);
    let qscales = c0_row_max::<I, O, R, Chips, Tile, C0>(device, &in_dm);
    c0_finish::<I, O, R, Chips, Tile, C0>(device, &in_dm, &qscales)
}

pub(crate) fn contract_w8a8_c0_slab<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    const C0: usize,
>(
    device: &mut Device,
    slab: &C0Slab<I, O, R, Chips, C0, Tile>,
    operand: &C0W8A8Operand<I, O, R, Chips, C0>,
) -> C0KeptDm<I, O, R, Chips, C0> {
    let mut kept: C0KeptDm<I, O, R, Chips, C0> = DmTensor::new();
    contract_w8a8_c0::<I, O, R, Chips, Tile, C0>(device, slab, operand, &mut kept);
    kept
}

pub(crate) fn down_w8a8_c0_from_dm_slab<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    const C0: usize,
>(
    device: &mut Device,
    slab: &C0Slab<I, O, R, Chips, C0, Tile>,
    in_dm: &C0InDm<I, O, R, Chips, C0>,
) -> C0KeptDm<I, O, R, Chips, C0> {
    let qscales = c0_row_max::<I, O, R, Chips, Tile, C0>(device, in_dm);
    let operand = c0_finish::<I, O, R, Chips, Tile, C0>(device, in_dm, &qscales);
    let mut kept: C0KeptDm<I, O, R, Chips, C0> = DmTensor::new();
    contract_w8a8_c0::<I, O, R, Chips, Tile, C0>(device, slab, &operand, &mut kept);
    kept
}

#[derive(Clone, Debug)]
pub(crate) struct PairedHalfOut<O>(PhantomData<O>);

impl<O: AxisName> AxisName for PairedHalfOut<O> {
    const NAME: Ident = Ident::new("PairedHalfOut");
    const SIZE: usize = O::SIZE / 2;
}

#[derive(Clone, Debug)]
pub(crate) struct PairedHalfPasses<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for PairedHalfPasses<I, O, R> {
    const NAME: Ident = Ident::new("PairedHalfPasses");
    const SIZE: usize = {
        let half = Passes::<I, O, R>::SIZE / 2;
        if half == 0 { 1 } else { half }
    };
}

#[derive(Clone, Debug)]
struct PairedBurstCols<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for PairedBurstCols<I, O, R> {
    const NAME: Ident = Ident::new("PairedBurstCols");
    const SIZE: usize = {
        let np = PassOutputs::<I, O, R>::SIZE;
        let mut s = 8usize;
        while s > 1 && !(np.is_multiple_of(s) && (np / s * 2).is_multiple_of(HBM_UNIT)) {
            s /= 2;
        }
        np / s
    };
}

#[derive(Clone, Debug)]
struct PairedBurstRowGroup<I, O, R, const C0: usize>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName, const C0: usize> AxisName
    for PairedBurstRowGroup<I, O, R, C0>
{
    const NAME: Ident = Ident::new("PairedBurstRowGroup");
    const SIZE: usize = {
        let col_slices = PassOutputs::<I, O, R>::SIZE / PairedBurstCols::<I, O, R>::SIZE;
        let row_slices = 256 / col_slices;
        if C0 >= row_slices { C0 / row_slices } else { 1 }
    };
}

#[derive(Clone, Debug)]
struct PairedBurstRowPad<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for PairedBurstRowPad<I, O, R> {
    const NAME: Ident = Ident::new("PairedBurstRowPad");
    const SIZE: usize = 256 / (PassOutputs::<I, O, R>::SIZE / PairedBurstCols::<I, O, R>::SIZE);
}

#[derive(Clone, Debug)]
pub(crate) struct PairedPassOutputs<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for PairedPassOutputs<I, O, R> {
    const NAME: Ident = Ident::new("PairedPassOutputs");
    const SIZE: usize = if Passes::<I, O, R>::SIZE.is_multiple_of(2) {
        PassOutputs::<I, O, R>::SIZE
    } else {
        O::SIZE / 2
    };
}

pub(super) type Pho<O> = Symbol<PairedHalfOut<O>>;
pub(super) type Php<I, O, R> = Symbol<PairedHalfPasses<I, O, R>>;
pub(super) type Pnp<I, O, R> = Symbol<PairedPassOutputs<I, O, R>>;
pub(crate) type PairedCluster<O> = m![O / ({ Pho<O> })];
pub(crate) type PairedKept<I, O, R, const C0: usize> = m![
    O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }),
    O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }),
    { Symbol<C0Rows<I, O, R, C0>> } / 8 # ({ Symbol<C0RowGroupsPad<R>> })
];
pub(super) type PairedFp8Weight<I, O, R, Chips, Tile> = DmTensor<
    f8e4m3,
    Chips,
    PairedCluster<O>,
    Slices<I, O, R>,
    m![
        O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
        I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
        O % ({ Po<I, O, Tile> }),
        I % ({ Pk<I, O, Tile> })
    ],
>;
pub(super) type PairedScaleDm<I, O, R, Chips, const C0: usize> =
    DmTensor<f32, Chips, PairedCluster<O>, PairedKept<I, O, R, C0>, m![O % ({ Nr<I, O, R> })]>;
pub(crate) type PairedActScaleDm<I, O, R, Chips, const C0: usize> = DmTensor<
    f32,
    Chips,
    PairedCluster<O>,
    PairedKept<I, O, R, C0>,
    m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
>;
#[derive(Clone, Debug)]
pub(crate) struct PairedFillBlock<I, O, R, Tile, const C0: usize>(PhantomData<(I, O, R, Tile)>);

impl<I: AxisName, O: AxisName, R: AxisName, Tile: AxisName, const C0: usize> AxisName
    for PairedFillBlock<I, O, R, Tile, C0>
{
    const NAME: Ident = Ident::new("PairedFillBlock");
    const SIZE: usize = {
        let max_by_flit = (32 / PacketK::<I, O, Tile>::SIZE) * 8;
        let base = C0FillBlock::<I, O, R, C0>::SIZE;
        if base < max_by_flit {
            base
        } else if max_by_flit >= 8 {
            max_by_flit
        } else {
            8
        }
    };
}

pub(crate) type PairedFp8Register<I, O, R, Chips, Tile, const C0: usize> = TrfTensor<
    f8e4m3,
    Chips,
    PairedCluster<O>,
    Slices<I, O, R>,
    m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
    m![
        I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
        { Symbol<C0Rows<I, O, R, C0>> } / ({ Symbol<PairedFillBlock<I, O, R, Tile, C0>> }),
        { Symbol<C0Rows<I, O, R, C0>> } % ({ Symbol<PairedFillBlock<I, O, R, Tile, C0>> }) / 8,
        I % ({ Pk<I, O, Tile> })
    ],
>;
pub(crate) type PairedPassOut<I, O, R, Chips, const C0: usize> = DmTensor<
    bf16,
    Chips,
    PairedCluster<O>,
    PairedKept<I, O, R, C0>,
    m![{ Symbol<C0Rows<I, O, R, C0>> } % 8, O % ({ Nr<I, O, R> })],
>;
pub(crate) type PairedKeptDm<I, O, R, Chips, const C0: usize> = DmTensor<
    bf16,
    Chips,
    PairedCluster<O>,
    PairedKept<I, O, R, C0>,
    m![{ Php<I, O, R> }, { Symbol<C0Rows<I, O, R, C0>> } % 8, O % ({ Nr<I, O, R> })],
>;

pub(super) fn load_quantized_paired_c0<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    Tile: AxisName,
    const C0: usize,
>(
    device: &mut Device,
    input: &QuantizedRows<R, I, P, Chips>,
) -> (
    PairedFp8Register<I, O, R, Chips, Tile, C0>,
    VrfTensor<
        f32,
        Chips,
        PairedCluster<O>,
        PairedKept<I, O, R, C0>,
        m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
    >,
) {
    const {
        assert!(P == CopyParts::<I, O, R>::SIZE || P * 2 == CopyParts::<I, O, R>::SIZE || P == 1);
        assert!(Half::<R>::SIZE == 128);
        assert!(C0 <= 128 && C0.is_multiple_of(8));
        assert!(PacketK::<I, O, Tile>::SIZE >= 8);
    }
    let mut coded_bcast: DmTensor<
        f8e4m3,
        Chips,
        m![2],
        Slices<I, O, R>,
        m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ Ks<I, O, R> })],
    > = DmTensor::new();
    if const { P * 2 == RowConfig::new(I::SIZE, O::SIZE, R::SIZE).parts } {
        type Pc<I0, O0, R0, const P0: usize> = Symbol<PairChunk<I0, O0, R0, P0>>;
        type Prt<I0, O0, R0, const P0: usize, const C: usize> =
            Symbol<PairRowTile<I0, O0, R0, P0, C>>;
        // SAFETY: `P * 2 == parts` so `Pc == 2 * Ks`; split `C0` into 2 halves (`C0/2` rows x `Pc` = 256-B bursts) across 256 slices.
        let pair_dm: DmTensor<
            f8e4m3,
            Chips,
            m![2],
            m![
                O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }),
                I / ({ Pc<I, O, R, P> }),
                { Symbol<C0Rows<I, O, R, C0>> } / ({ Prt<I, O, R, P, C0> })
            ],
            m![
                { Symbol<C0Rows<I, O, R, C0>> } % ({ Prt<I, O, R, P, C0> }),
                I % ({ Pc<I, O, R, P> }) / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ],
        > = unsafe {
            input
                .codes
                .view()
                .tile::<m![R / 128], 1, m![
                    R / 128 = 1 # (R / 128),
                    I / ({ Symbol<crate::ops::linear::rows::KChunk<I, P>> }),
                    R % 128,
                    I % ({ Symbol<crate::ops::linear::rows::KChunk<I, P>> })
                ]>(0)
                .reshape::<Chips, m![
                    R / 128 = 1 # (R / 128),
                    I / ({ Pc<I, O, R, P> }),
                    { Symbol<C0Rows<I, O, R, C0>> } # 128,
                    I % ({ Pc<I, O, R, P> }) / ({ Ks<I, O, R> }),
                    I % ({ Ks<I, O, R> })
                ]>()
        }
        .to_dm(&mut device.tdma);
        pair_dm
            .view()
            .to_dm_view(&mut device.tdma, coded_bcast.view_mut());
    } else if const { P == 1 } {
        // SAFETY: when `P == 1`, tile 0 is row-major `[128, I]` and `C0 # 128` selects `0..C0`.
        unsafe {
            input
                .codes
                .view()
                .tile::<m![R / 128], 1, m![
                    R / 128 = 1 # (R / 128),
                    I / ({ Symbol<crate::ops::linear::rows::KChunk<I, P>> }),
                    R % 128,
                    I % ({ Symbol<crate::ops::linear::rows::KChunk<I, P>> })
                ]>(0)
                .reshape::<Chips, m![
                    R / 128 = 1 # (R / 128),
                    { Symbol<C0Rows<I, O, R, C0>> } # 128,
                    I / ({ Ks<I, O, R> }),
                    I % ({ Ks<I, O, R> })
                ]>()
        }
        .to_dm_view(&mut device.tdma, coded_bcast.view_mut());
    } else {
        // SAFETY: tile 0 holds rows `0..128` contiguously per K chunk; `C0 # 128` selects `0..C0`.
        unsafe {
            input
                .codes
                .view()
                .tile::<m![R / 128], 1, m![
                    R / 128 = 1 # (R / 128),
                    I / ({ Symbol<crate::ops::linear::rows::KChunk<I, P>> }),
                    R % 128,
                    I % ({ Symbol<crate::ops::linear::rows::KChunk<I, P>> })
                ]>(0)
                .reshape::<Chips, m![
                    R / 128 = 1 # (R / 128),
                    I / ({ Ks<I, O, R> }),
                    { Symbol<C0Rows<I, O, R, C0>> } # 128,
                    I % ({ Ks<I, O, R> })
                ]>()
        }
        .to_dm_view(&mut device.tdma, coded_bcast.view_mut());
    }
    // SAFETY: broadcast cluster `2` matches `PairedCluster<O>` with identical data on both clusters.
    let coded: DmTensor<
        f8e4m3,
        Chips,
        PairedCluster<O>,
        Slices<I, O, R>,
        m![{ Symbol<C0Rows<I, O, R, C0>> }, I % ({ Ks<I, O, R> })],
    > = unsafe { coded_bcast.reshape() };
    let register: PairedFp8Register<I, O, R, Chips, Tile, C0> = device
        .sub
        .begin(coded.view())
        .fetch::<m![
            { Symbol<C0Rows<I, O, R, C0>> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<I, O, R, C0>> } / ({ Symbol<PairedFillBlock<I, O, R, Tile, C0>> })
        ], m![
            { Symbol<C0Rows<I, O, R, C0>> } % ({ Symbol<PairedFillBlock<I, O, R, Tile, C0>> }) / 8,
            I % ({ Pk<I, O, Tile> })
        ]>()
        .collect::<m![
            { Symbol<C0Rows<I, O, R, C0>> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<I, O, R, C0>> } / ({ Symbol<PairedFillBlock<I, O, R, Tile, C0>> })
        ], m![
            { Symbol<C0Rows<I, O, R, C0>> } % ({ Symbol<PairedFillBlock<I, O, R, Tile, C0>> }) / 8,
            I % ({ Pk<I, O, Tile> })
        ]>()
        .to_trf();

    let mut scales_bcast: DmTensor<
        f32,
        Chips,
        m![2],
        PairedKept<I, O, R, C0>,
        m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
    > = DmTensor::new();
    // SAFETY: `C0 # R` selects the first `C0` row scales and broadcasts them to both clusters.
    unsafe {
        input
            .scales
            .view()
            .reshape::<Chips, m![{ Symbol<C0Rows<I, O, R, C0>> } # R]>()
    }
    .to_dm_view(&mut device.tdma, scales_bcast.view_mut());
    // SAFETY: broadcast cluster `2` matches `PairedCluster<O>`.
    let row_scales: PairedActScaleDm<I, O, R, Chips, C0> = unsafe { scales_bcast.reshape() };
    let act_scale = device
        .sub
        .begin(row_scales.view())
        .fetch::<m![1], m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>()
        .collect::<m![1], m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>()
        .to_vrf();
    (register, act_scale)
}

pub(crate) type PairedCodedDm<I, O, R, Chips> = DmTensor<
    f8e4m3,
    Chips,
    PairedCluster<O>,
    Slices<I, O, R>,
    m![{ Symbol<C0Rows<I, O, R, 128>> }, I % ({ Ks<I, O, R> })],
>;

#[derive(Clone, Debug)]
struct PairFactor<I, O, R, const P: usize>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName, const P: usize> AxisName for PairFactor<I, O, R, P> {
    const NAME: Ident = Ident::new("RowPairFactor");
    const SIZE: usize = if P * 2 == RowConfig::new(I::SIZE, O::SIZE, R::SIZE).parts {
        2
    } else {
        1
    };
}

#[derive(Clone, Debug)]
struct PairChunk<I, O, R, const P: usize>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName, const P: usize> AxisName for PairChunk<I, O, R, P> {
    const NAME: Ident = Ident::new("RowPairChunk");
    const SIZE: usize = Chunked::<I, O, R>::SIZE * PairFactor::<I, O, R, P>::SIZE;
}

#[derive(Clone, Debug)]
struct PairRowTile<I, O, R, const P: usize, const C0: usize>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName, const P: usize, const C0: usize> AxisName
    for PairRowTile<I, O, R, P, C0>
{
    const NAME: Ident = Ident::new("RowPairTile");
    const SIZE: usize = C0Rows::<I, O, R, C0>::SIZE / PairFactor::<I, O, R, P>::SIZE;
}

pub(crate) fn load_quantized_paired_block<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    const P: usize,
    Chips: M,
    Tile: AxisName,
>(
    device: &mut Device,
    input: &QuantizedRows<R, I, P, Chips>,
    block128: usize,
) -> (
    PairedCodedDm<I, O, R, Chips>,
    PairedActScaleDm<I, O, R, Chips, 128>,
) {
    assert!(P == CopyParts::<I, O, R>::SIZE || P * 2 == CopyParts::<I, O, R>::SIZE || P == 1);
    assert!(Half::<R>::SIZE == 128);
    assert!(PacketK::<I, O, Tile>::SIZE >= 8);
    let coded_bcast: DmTensor<
        f8e4m3,
        Chips,
        m![2],
        Slices<I, O, R>,
        m![{ Symbol<C0Rows<I, O, R, 128>> }, I % ({ Ks<I, O, R> })],
    > = if const { P * 2 == CopyParts::<I, O, R>::SIZE } {
        type Pc<I0, O0, R0, const P0: usize> = Symbol<PairChunk<I0, O0, R0, P0>>;
        type Prt<I0, O0, R0, const P0: usize> = Symbol<PairRowTile<I0, O0, R0, P0, 128>>;
        // SAFETY: `P * 2 == parts` so `Pc == 2 * Ks`; 64 rows x `Pc` = 96 x 256-B bursts across 256 slices.
        let pair_dm: DmTensor<
            f8e4m3,
            Chips,
            m![2],
            m![
                O % ({ Np<I, O, R> }) / ({ Ns<I, O, R> }),
                I / ({ Pc<I, O, R, P> }),
                { Symbol<C0Rows<I, O, R, 128>> } / ({ Prt<I, O, R, P> })
            ],
            m![
                { Symbol<C0Rows<I, O, R, 128>> } % ({ Prt<I, O, R, P> }),
                I % ({ Pc<I, O, R, P> }) / ({ Ks<I, O, R> }),
                I % ({ Ks<I, O, R> })
            ],
        > = unsafe {
            input
                .codes
                .view()
                .tile::<m![R / 128], 1, m![
                    R / 128 = 1 # (R / 128),
                    I / ({ Symbol<crate::ops::linear::rows::KChunk<I, P>> }),
                    R % 128,
                    I % ({ Symbol<crate::ops::linear::rows::KChunk<I, P>> })
                ]>(block128)
                .reshape::<Chips, m![
                    R / 128 = 1 # (R / 128),
                    I / ({ Pc<I, O, R, P> }),
                    { Symbol<C0Rows<I, O, R, 128>> },
                    I % ({ Pc<I, O, R, P> }) / ({ Ks<I, O, R> }),
                    I % ({ Ks<I, O, R> })
                ]>()
        }
        .to_dm(&mut device.tdma);
        let mut out: DmTensor<
            f8e4m3,
            Chips,
            m![2],
            Slices<I, O, R>,
            m![{ Symbol<C0Rows<I, O, R, 128>> }, I % ({ Ks<I, O, R> })],
        > = DmTensor::new();
        pair_dm.view().to_dm_view(&mut device.tdma, out.view_mut());
        out
    } else if const { P == 1 } {
        // SAFETY: tile `block128` holds 128 row-major rows of `I`.
        unsafe {
            input
                .codes
                .view()
                .tile::<m![R / 128], 1, m![
                    R / 128 = 1 # (R / 128),
                    I / ({ Symbol<crate::ops::linear::rows::KChunk<I, P>> }),
                    R % 128,
                    I % ({ Symbol<crate::ops::linear::rows::KChunk<I, P>> })
                ]>(block128)
                .reshape::<Chips, m![
                    R / 128 = 1 # (R / 128),
                    { Symbol<C0Rows<I, O, R, 128>> },
                    I / ({ Ks<I, O, R> }),
                    I % ({ Ks<I, O, R> })
                ]>()
        }
        .to_dm(&mut device.tdma)
    } else {
        // SAFETY: tile `block128` holds 128 rows contiguously per K chunk (`I / P == Ks`).
        unsafe {
            input
                .codes
                .view()
                .tile::<m![R / 128], 1, m![
                    R / 128 = 1 # (R / 128),
                    I / ({ Symbol<crate::ops::linear::rows::KChunk<I, P>> }),
                    R % 128,
                    I % ({ Symbol<crate::ops::linear::rows::KChunk<I, P>> })
                ]>(block128)
                .reshape::<Chips, m![
                    R / 128 = 1 # (R / 128),
                    I / ({ Ks<I, O, R> }),
                    { Symbol<C0Rows<I, O, R, 128>> },
                    I % ({ Ks<I, O, R> })
                ]>()
        }
        .to_dm(&mut device.tdma)
    };
    // SAFETY: broadcast cluster `2` matches `PairedCluster<O>` with identical rows on both clusters.
    let coded: PairedCodedDm<I, O, R, Chips> = unsafe { coded_bcast.reshape() };
    // SAFETY: `R` splits into `R / 128` blocks of 128 row scales.
    let scales_bcast: DmTensor<
        f32,
        Chips,
        m![2],
        PairedKept<I, O, R, 128>,
        m![{ Symbol<C0Rows<I, O, R, 128>> } % 8],
    > = unsafe {
        input
            .scales
            .view()
            .reshape::<Chips, m![R / 128, { Symbol<C0Rows<I, O, R, 128>> }]>()
    }
    .tile::<m![R / 128], 1, m![R / 128 = 1 # (R / 128), { Symbol<C0Rows<I, O, R, 128>> }]>(block128)
    .to_dm(&mut device.tdma);
    // SAFETY: broadcast cluster `2` matches `PairedCluster<O>`.
    let row_scales: PairedActScaleDm<I, O, R, Chips, 128> = unsafe { scales_bcast.reshape() };
    (coded, row_scales)
}

pub(crate) fn fill_paired_trf<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName>(
    device: &mut Device,
    coded: &PairedCodedDm<I, O, R, Chips>,
) -> PairedFp8Register<I, O, R, Chips, Tile, 128> {
    device
        .sub
        .begin(coded.view())
        .fetch::<m![
            { Symbol<C0Rows<I, O, R, 128>> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<I, O, R, 128>> } / ({ Symbol<PairedFillBlock<I, O, R, Tile, 128>> })
        ], m![
            { Symbol<C0Rows<I, O, R, 128>> } % ({ Symbol<PairedFillBlock<I, O, R, Tile, 128>> }) / 8,
            I % ({ Pk<I, O, Tile> })
        ]>()
        .collect::<m![
            { Symbol<C0Rows<I, O, R, 128>> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<I, O, R, 128>> } / ({ Symbol<PairedFillBlock<I, O, R, Tile, 128>> })
        ], m![
            { Symbol<C0Rows<I, O, R, 128>> } % ({ Symbol<PairedFillBlock<I, O, R, Tile, 128>> }) / 8,
            I % ({ Pk<I, O, Tile> })
        ]>()
        .to_trf()
}

pub(crate) fn load_paired_act_scale_vrf<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    row_scales: &PairedActScaleDm<I, O, R, Chips, 128>,
) -> VrfTensor<
    f32,
    Chips,
    PairedCluster<O>,
    PairedKept<I, O, R, 128>,
    m![{ Symbol<C0Rows<I, O, R, 128>> } % 8],
> {
    device
        .sub
        .begin(row_scales.view())
        .fetch::<m![1], m![{ Symbol<C0Rows<I, O, R, 128>> } % 8]>()
        .collect::<m![1], m![{ Symbol<C0Rows<I, O, R, 128>> } % 8]>()
        .to_vrf()
}

pub(super) fn load_paired_weight_scale_vrf<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    scale_dm: &PairedScaleDm<I, O, R, Chips, 128>,
) -> VrfTensor<
    f32,
    Chips,
    PairedCluster<O>,
    PairedKept<I, O, R, 128>,
    m![O % ({ Nr<I, O, R> }) / 8, O % 8],
> {
    device
        .sub
        .begin(scale_dm.view())
        .fetch::<m![O % ({ Nr<I, O, R> }) / 8], m![O % 8]>()
        .collect::<m![O % ({ Nr<I, O, R> }) / 8], m![O % 8]>()
        .to_vrf()
}

pub(super) fn contract_paired_vrf_view<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    E: M,
>(
    device: &mut Device,
    codes: DmTensorView<
        '_,
        f8e4m3,
        Chips,
        PairedCluster<O>,
        Slices<I, O, R>,
        m![
            O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            O % ({ Po<I, O, Tile> }),
            I % ({ Pk<I, O, Tile> })
        ],
    >,
    weight_scale: &VrfTensor<
        f32,
        Chips,
        PairedCluster<O>,
        PairedKept<I, O, R, 128>,
        m![O % ({ Nr<I, O, R> }) / 8, O % 8],
    >,
    register: &PairedFp8Register<I, O, R, Chips, Tile, 128>,
    act_scale: &VrfTensor<
        f32,
        Chips,
        PairedCluster<O>,
        PairedKept<I, O, R, 128>,
        m![{ Symbol<C0Rows<I, O, R, 128>> } % 8],
    >,
    kept: DmTensorViewMut<'_, bf16, Chips, PairedCluster<O>, PairedKept<I, O, R, 128>, E>,
) {
    type Wf<I0, O0, T0> = Symbol<Fp8WeightFetchOut<I0, O0, T0>>;
    type Cf<I0, O0, T0> = Symbol<Fp8CollectOut<I0, O0, T0>>;
    let sums = device
        .main
        .begin(codes)
        .fetch::<
            m![O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }), I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }), O % ({ Po<I, O, Tile> }) / ({ Wf<I, O, Tile> })],
            m![O % ({ Wf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
        >()
        .collect::<
            m![(O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }), I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> })), O % ({ Po<I, O, Tile> }) / ({ Cf<I, O, Tile> })],
            m![O % ({ Cf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
        >()
        .contract_outer::<
            m![
                O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
                { Symbol<C0Rows<I, O, R, 128>> } / 8
            ],
            m![O % ({ Po<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
            _,
            _,
            _,
        >(register)
        .contract_packet::<m![O % ({ Po<I, O, Tile> })]>()
        .contract_time::<m![O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }), { Symbol<C0Rows<I, O, R, 128>> } / 8]>()
        .contract_lane::<C0Folded<I, O, R, Tile, 128>, m![{ Symbol<C0Rows<I, O, R, 128>> } % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_inter_slice_reduce::<PairedKept<I, O, R, 128>, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![O % ({ Nr<I, O, R> }) / 8, O % 8, { Symbol<C0Rows<I, O, R, 128>> } % 8 / 4],
            m![{ Symbol<C0Rows<I, O, R, 128>> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight_scale)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_scale)
        .vector_widen_concat::<m![O % ({ Nr<I, O, R> }) / 8, O % 8], m![{ Symbol<C0Rows<I, O, R, 128>> } % 8]>()
        .vector_final();
    Rounded::tail::<
        _,
        _,
        _,
        _,
        m![{ Symbol<C0Rows<I, O, R, 128>> } % 8],
        m![O % ({ Nr<I, O, R> }) / 4, { Symbol<C0Rows<I, O, R, 128>> } % 8],
        m![O % 4],
        _,
        _,
    >(sums, kept);
}

pub(super) fn contract_paired_vrf<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    E: M,
>(
    device: &mut Device,
    codes: &PairedFp8Weight<I, O, R, Chips, Tile>,
    weight_scale: &VrfTensor<
        f32,
        Chips,
        PairedCluster<O>,
        PairedKept<I, O, R, 128>,
        m![O % ({ Nr<I, O, R> }) / 8, O % 8],
    >,
    register: &PairedFp8Register<I, O, R, Chips, Tile, 128>,
    act_scale: &VrfTensor<
        f32,
        Chips,
        PairedCluster<O>,
        PairedKept<I, O, R, 128>,
        m![{ Symbol<C0Rows<I, O, R, 128>> } % 8],
    >,
    kept: DmTensorViewMut<'_, bf16, Chips, PairedCluster<O>, PairedKept<I, O, R, 128>, E>,
) {
    contract_paired_vrf_view(
        device,
        codes.view(),
        weight_scale,
        register,
        act_scale,
        kept,
    );
}

pub(super) fn store_paired_block<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    kept: &PairedPassOut<I, O, R, Chips, 128>,
    block128: usize,
    pair_pass: usize,
    output: &mut HbmTensor<bf16, Chips, m![R, O]>,
) {
    type Bc<I0, O0, R0> = Symbol<PairedBurstCols<I0, O0, R0>>;
    type Brg<I0, O0, R0> = Symbol<PairedBurstRowGroup<I0, O0, R0, 128>>;
    type Brp<I0, O0, R0> = Symbol<PairedBurstRowPad<I0, O0, R0>>;
    // SAFETY: `R` splits into `R / 128` blocks of 128 rows and `O` splits into `[2, HalfPasses, Np]`.
    let dst = unsafe {
        output.view_mut().reshape::<Chips, m![
            R / 128,
            { Symbol<C0Rows<I, O, R, 128>> },
            O / ({ Pho<O> }),
            { Php<I, O, R> },
            O % ({ Pnp<I, O, R> })
        ]>()
    }
    .tile::<m![R / 128], 1, m![
        R / 128 = 1 #{!} (R / 128),
        { Symbol<C0Rows<I, O, R, 128>> },
        O / ({ Pho<O> }),
        { Php<I, O, R> },
        O % ({ Pnp<I, O, R> })
    ]>(block128)
    .tile::<m![{ Php<I, O, R> }], 1, m![
        R / 128 = 1 #{!} (R / 128),
        { Symbol<C0Rows<I, O, R, 128>> },
        O / ({ Pho<O> }),
        { Php<I, O, R> } = 1 #{!} ({ Php<I, O, R> }),
        O % ({ Pnp<I, O, R> })
    ]>(pair_pass);
    if const {
        !(KeptOutputs::<I, O, R>::SIZE * 2).is_multiple_of(HBM_UNIT)
            && (PassOutputs::<I, O, R>::SIZE * 2).is_multiple_of(HBM_UNIT)
    } {
        let mut staged: DmTensor<
            bf16,
            Chips,
            PairedCluster<O>,
            m![
                O % ({ Np<I, O, R> }) / ({ Bc<I, O, R> }),
                { Symbol<C0Rows<I, O, R, 128>> } / ({ Brg<I, O, R> }) # ({ Brp<I, O, R> })
            ],
            m![{ Symbol<C0Rows<I, O, R, 128>> } % ({ Brg<I, O, R> }), O % ({ Bc<I, O, R> })],
        > = DmTensor::new();
        kept.view().to_dm_view(&mut device.tdma, staged.view_mut());
        staged.view().to_hbm_view(&mut device.tdma, dst);
    } else {
        kept.view().to_hbm_view(&mut device.tdma, dst);
    }
}

pub(super) fn contract_w8a8_paired_c0_view<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName,
    E: M,
    const C0: usize,
>(
    device: &mut Device,
    (codes, scale_dm): &(
        PairedFp8Weight<I, O, R, Chips, Tile>,
        PairedScaleDm<I, O, R, Chips, C0>,
    ),
    register: &PairedFp8Register<I, O, R, Chips, Tile, C0>,
    act_scale: &VrfTensor<
        f32,
        Chips,
        PairedCluster<O>,
        PairedKept<I, O, R, C0>,
        m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
    >,
    kept: DmTensorViewMut<'_, bf16, Chips, PairedCluster<O>, PairedKept<I, O, R, C0>, E>,
) {
    type Wf<I, O, T> = Symbol<Fp8WeightFetchOut<I, O, T>>;
    type Cf<I, O, T> = Symbol<Fp8CollectOut<I, O, T>>;
    let weight_scale: VrfTensor<
        f32,
        Chips,
        PairedCluster<O>,
        PairedKept<I, O, R, C0>,
        m![O % ({ Nr<I, O, R> }) / 8, O % 8],
    > = device
        .sub
        .begin(scale_dm.view())
        .fetch::<m![O % ({ Nr<I, O, R> }) / 8], m![O % 8]>()
        .collect::<m![O % ({ Nr<I, O, R> }) / 8], m![O % 8]>()
        .to_vrf();
    let sums = device
        .main
        .begin(codes.view())
        .fetch::<
            m![O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }), I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }), O % ({ Po<I, O, Tile> }) / ({ Wf<I, O, Tile> })],
            m![O % ({ Wf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
        >()
        .collect::<
            m![(O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }), I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> })), O % ({ Po<I, O, Tile> }) / ({ Cf<I, O, Tile> })],
            m![O % ({ Cf<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
        >()
        .contract_outer::<
            m![
                O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
                { Symbol<C0Rows<I, O, R, C0>> } / 8
            ],
            m![O % ({ Po<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
            _,
            _,
            _,
        >(register)
        .contract_packet::<m![O % ({ Po<I, O, Tile> })]>()
        .contract_time::<m![O % ({ Ns<I, O, R> }) / ({ Po<I, O, Tile> }), { Symbol<C0Rows<I, O, R, C0>> } / 8]>()
        .contract_lane::<C0Folded<I, O, R, Tile, C0>, m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_inter_slice_reduce::<PairedKept<I, O, R, C0>, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![O % ({ Nr<I, O, R> }) / 8, O % 8, { Symbol<C0Rows<I, O, R, C0>> } % 8 / 4],
            m![{ Symbol<C0Rows<I, O, R, C0>> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &weight_scale)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_scale)
        .vector_widen_concat::<m![O % ({ Nr<I, O, R> }) / 8, O % 8], m![{ Symbol<C0Rows<I, O, R, C0>> } % 8]>()
        .vector_final();
    Rounded::tail::<
        _,
        _,
        _,
        _,
        m![{ Symbol<C0Rows<I, O, R, C0>> } % 8],
        m![O % ({ Nr<I, O, R> }) / 4, { Symbol<C0Rows<I, O, R, C0>> } % 8],
        m![O % 4],
        _,
        _,
    >(sums, kept);
}

impl<I: AxisName, O: AxisName, Chips: M, Tile: AxisName> PackedFp8<'_, I, O, Chips, Tile> {
    pub(super) fn slab_paired_c0<R: AxisName, const C0: usize>(
        &self,
        device: &mut Device,
        pair_pass: usize,
    ) -> (
        PairedFp8Weight<I, O, R, Chips, Tile>,
        PairedScaleDm<I, O, R, Chips, C0>,
    ) {
        assert!(<Passes<I, O, R> as AxisName>::SIZE.is_multiple_of(2));
        assert!(<Chunked<I, O, R> as AxisName>::SIZE == <Chunked<I, O, Tile> as AxisName>::SIZE);
        assert!(
            <SliceOutputs<I, O, R> as AxisName>::SIZE
                .is_multiple_of(<PacketBlock<I, O, Tile> as AxisName>::SIZE)
        );
        assert!(
            <Np<I, O, R> as M>::SIZE.is_multiple_of(<PacketBlock<I, O, Tile> as AxisName>::SIZE)
        );
        assert!(PacketK::<I, O, Tile>::SIZE >= 8);
        // SAFETY: `O` splits identically into `[2, HalfPasses, Np]` for per-channel scales.
        let scales: PairedScaleDm<I, O, R, Chips, C0> = unsafe {
            self.scales
                .view()
                .reshape::<Chips, m![O / ({ Pho<O> }), { Php<I, O, R> }, O % ({ Pnp<I, O, R> })]>()
        }
        .tile::<m![{ Php<I, O, R> }], 1, m![
            O / ({ Pho<O> }),
            { Php<I, O, R> } = 1 # ({ Php<I, O, R> }),
            O % ({ Pnp<I, O, R> })
        ]>(pair_pass)
        .to_dm(&mut device.tdma);
        // SAFETY: `O` splits evenly into `2` cluster halves, each holding `HalfPasses` passes of `Np`.
        let codes: PairedFp8Weight<I, O, R, Chips, Tile> = unsafe {
            self.codes.view().reshape::<Chips, m![
                O / ({ Pho<O> }),
                { Php<I, O, R> },
                O % ({ Pnp<I, O, R> }) / ({ Pb<I, O, Tile> }),
                I / ({ Ks<I, O, Tile> }),
                O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                O % ({ Po<I, O, Tile> }),
                I % ({ Pk<I, O, Tile> })
            ]>()
        }
        .tile::<m![{ Php<I, O, R> }], 1, m![
            O / ({ Pho<O> }),
            { Php<I, O, R> } = 1 # ({ Php<I, O, R> }),
            O % ({ Pnp<I, O, R> }) / ({ Pb<I, O, Tile> }),
            I / ({ Ks<I, O, Tile> }),
            O % ({ Pb<I, O, Tile> }) / ({ Po<I, O, Tile> }),
            I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
            O % ({ Po<I, O, Tile> }),
            I % ({ Pk<I, O, Tile> })
        ]>(pair_pass)
        .to_dm(&mut device.tdma);
        (codes, scales)
    }

    pub(crate) fn forward_paired_256<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        output: &mut HbmTensor<bf16, Chips, m![R, O]>,
    ) {
        assert!(R::SIZE == 256);
        assert!(Half::<R>::SIZE == 128);
        assert!(Passes::<I, O, R>::SIZE.is_multiple_of(2));
        let half_passes = PairedHalfPasses::<I, O, R>::SIZE;
        let (ca, sa) = load_quantized_paired_block::<I, O, R, P, Chips, Tile>(device, rows, 0);
        let mut slab = self.slab_paired_c0::<R, 128>(device, 0);
        let ra = fill_paired_trf::<I, O, R, Chips, Tile>(device, &ca);
        let aa = load_paired_act_scale_vrf::<I, O, R, Chips>(device, &sa);
        drop(ca);
        drop(sa);
        let mut kept: PairedPassOut<I, O, R, Chips, 128> = DmTensor::new();
        let mut held: PairedPassOut<I, O, R, Chips, 128> = DmTensor::new();
        let ws0 = load_paired_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
        let (cb, sb) = load_quantized_paired_block::<I, O, R, P, Chips, Tile>(device, rows, 1);
        contract_paired_vrf(device, &slab.0, &ws0, &ra, &aa, kept.view_mut());
        let rb = fill_paired_trf::<I, O, R, Chips, Tile>(device, &cb);
        let ab = load_paired_act_scale_vrf::<I, O, R, Chips>(device, &sb);
        drop(cb);
        drop(sb);
        if const { PairedHalfPasses::<I, O, R>::SIZE == 1 } {
            store_paired_block(device, &kept, 0, 0, output);
            contract_paired_vrf(device, &slab.0, &ws0, &rb, &ab, held.view_mut());
            store_paired_block(device, &held, 1, 0, output);
            return;
        }
        let next_slab = self.slab_paired_c0::<R, 128>(device, 1);
        store_paired_block(device, &kept, 0, 0, output);
        contract_paired_vrf(device, &slab.0, &ws0, &rb, &ab, held.view_mut());
        store_paired_block(device, &held, 1, 0, output);
        slab = next_slab;
        #[unroll]
        for pass in 1..half_passes - 1 {
            let ws = load_paired_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
            let next_slab = self.slab_paired_c0::<R, 128>(device, pass + 1);
            contract_paired_vrf(device, &slab.0, &ws, &ra, &aa, kept.view_mut());
            store_paired_block(device, &kept, 0, pass, output);
            contract_paired_vrf(device, &slab.0, &ws, &rb, &ab, held.view_mut());
            store_paired_block(device, &held, 1, pass, output);
            slab = next_slab;
        }
        let last = half_passes - 1;
        let ws = load_paired_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
        contract_paired_vrf(device, &slab.0, &ws, &ra, &aa, kept.view_mut());
        store_paired_block(device, &kept, 0, last, output);
        contract_paired_vrf(device, &slab.0, &ws, &rb, &ab, held.view_mut());
        store_paired_block(device, &held, 1, last, output);
    }

    pub(super) fn store_paired_c0<R: AxisName, const C0: usize>(
        device: &mut Device,
        kept: &PairedPassOut<I, O, R, Chips, C0>,
        pair_pass: usize,
        output: &mut HbmTensor<bf16, Chips, m![R, O]>,
    ) {
        type Bc<I, O, R> = Symbol<PairedBurstCols<I, O, R>>;
        type Brg<I, O, R, const C0: usize> = Symbol<PairedBurstRowGroup<I, O, R, C0>>;
        type Brp<I, O, R> = Symbol<PairedBurstRowPad<I, O, R>>;
        // SAFETY: `C0 # R` targets rows `0..C0`, and `O` splits into `[2, HalfPasses, Np]`.
        let dst = unsafe {
            output.view_mut().reshape::<Chips, m![
                { Symbol<C0Rows<I, O, R, C0>> } # R,
                O / ({ Pho<O> }),
                { Php<I, O, R> },
                O % ({ Pnp<I, O, R> })
            ]>()
        }
        .tile::<m![{ Php<I, O, R> }], 1, m![
            { Symbol<C0Rows<I, O, R, C0>> } # R,
            O / ({ Pho<O> }),
            { Php<I, O, R> } = 1 #{!} ({ Php<I, O, R> }),
            O % ({ Pnp<I, O, R> })
        ]>(pair_pass);
        if const {
            !(KeptOutputs::<I, O, R>::SIZE * 2).is_multiple_of(HBM_UNIT)
                && (PassOutputs::<I, O, R>::SIZE * 2).is_multiple_of(HBM_UNIT)
        } {
            let mut staged: DmTensor<
                bf16,
                Chips,
                PairedCluster<O>,
                m![
                    O % ({ Np<I, O, R> }) / ({ Bc<I, O, R> }),
                    { Symbol<C0Rows<I, O, R, C0>> } / ({ Brg<I, O, R, C0> }) # ({ Brp<I, O, R> })
                ],
                m![{ Symbol<C0Rows<I, O, R, C0>> } % ({ Brg<I, O, R, C0> }), O % ({ Bc<I, O, R> })],
            > = DmTensor::new();
            kept.view().to_dm_view(&mut device.tdma, staged.view_mut());
            staged.view().to_hbm_view(&mut device.tdma, dst);
        } else {
            kept.view().to_hbm_view(&mut device.tdma, dst);
        }
    }

    pub(crate) fn forward_quantized_paired_c0<R: AxisName, const P: usize, const C0: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        output: &mut HbmTensor<bf16, Chips, m![R, O]>,
    ) {
        let half_passes = PairedHalfPasses::<I, O, R>::SIZE;
        let (register, act_scale) =
            load_quantized_paired_c0::<I, O, R, P, Chips, Tile, C0>(device, rows);
        let mut slab = self.slab_paired_c0::<R, C0>(device, 0);
        let mut kept: PairedPassOut<I, O, R, Chips, C0> = DmTensor::new();
        if const { PairedHalfPasses::<I, O, R>::SIZE == 1 } {
            contract_w8a8_paired_c0_view(device, &slab, &register, &act_scale, kept.view_mut());
            Self::store_paired_c0::<R, C0>(device, &kept, 0, output);
        } else if const { 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024 } {
            let mut held: PairedPassOut<I, O, R, Chips, C0> = DmTensor::new();
            let next = self.slab_paired_c0::<R, C0>(device, 1);
            contract_w8a8_paired_c0_view(device, &slab, &register, &act_scale, kept.view_mut());
            slab = next;
            #[unroll]
            for pass in 1..half_passes - 1 {
                let next = self.slab_paired_c0::<R, C0>(device, pass + 1);
                if pass % 2 == 1 {
                    contract_w8a8_paired_c0_view(
                        device,
                        &slab,
                        &register,
                        &act_scale,
                        held.view_mut(),
                    );
                    Self::store_paired_c0::<R, C0>(device, &kept, pass - 1, output);
                } else {
                    contract_w8a8_paired_c0_view(
                        device,
                        &slab,
                        &register,
                        &act_scale,
                        kept.view_mut(),
                    );
                    Self::store_paired_c0::<R, C0>(device, &held, pass - 1, output);
                }
                slab = next;
            }
            let last = half_passes - 1;
            if const { PairedHalfPasses::<I, O, R>::SIZE % 2 == 0 } {
                contract_w8a8_paired_c0_view(device, &slab, &register, &act_scale, held.view_mut());
                Self::store_paired_c0::<R, C0>(device, &kept, last - 1, output);
                Self::store_paired_c0::<R, C0>(device, &held, last, output);
            } else {
                contract_w8a8_paired_c0_view(device, &slab, &register, &act_scale, kept.view_mut());
                Self::store_paired_c0::<R, C0>(device, &held, last - 1, output);
                Self::store_paired_c0::<R, C0>(device, &kept, last, output);
            }
        } else {
            #[unroll]
            for pass in 0..half_passes {
                if pass > 0 {
                    slab = self.slab_paired_c0::<R, C0>(device, pass);
                }
                contract_w8a8_paired_c0_view(device, &slab, &register, &act_scale, kept.view_mut());
                Self::store_paired_c0::<R, C0>(device, &kept, pass, output);
            }
        }
    }

    pub(crate) fn forward_quantized_paired_c0_kept_dm<
        R: AxisName,
        const P: usize,
        const C0: usize,
    >(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
    ) -> PairedKeptDm<I, O, R, Chips, C0> {
        let half_passes = PairedHalfPasses::<I, O, R>::SIZE;
        let (register, act_scale) =
            load_quantized_paired_c0::<I, O, R, P, Chips, Tile, C0>(device, rows);
        let mut slab = self.slab_paired_c0::<R, C0>(device, 0);
        let mut output: PairedKeptDm<I, O, R, Chips, C0> = DmTensor::new();
        if const { 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024 } {
            #[unroll]
            for pass in 0..half_passes - 1 {
                let next = self.slab_paired_c0::<R, C0>(device, pass + 1);
                let dst = output.view_mut().tile::<m![{ Php<I, O, R> }], 1, m![
                    { Php<I, O, R> } = 1 #{!} ({ Php<I, O, R> }),
                    { Symbol<C0Rows<I, O, R, C0>> } % 8,
                    O % ({ Nr<I, O, R> })
                ]>(pass);
                contract_w8a8_paired_c0_view(device, &slab, &register, &act_scale, dst);
                slab = next;
            }
            let dst = output.view_mut().tile::<m![{ Php<I, O, R> }], 1, m![
                { Php<I, O, R> } = 1 #{!} ({ Php<I, O, R> }),
                { Symbol<C0Rows<I, O, R, C0>> } % 8,
                O % ({ Nr<I, O, R> })
            ]>(half_passes - 1);
            contract_w8a8_paired_c0_view(device, &slab, &register, &act_scale, dst);
        } else {
            #[unroll]
            for pass in 0..half_passes {
                if pass > 0 {
                    slab = self.slab_paired_c0::<R, C0>(device, pass);
                }
                let dst = output.view_mut().tile::<m![{ Php<I, O, R> }], 1, m![
                    { Php<I, O, R> } = 1 #{!} ({ Php<I, O, R> }),
                    { Symbol<C0Rows<I, O, R, C0>> } % 8,
                    O % ({ Nr<I, O, R> })
                ]>(pass);
                contract_w8a8_paired_c0_view(device, &slab, &register, &act_scale, dst);
            }
        }
        output
    }
}
