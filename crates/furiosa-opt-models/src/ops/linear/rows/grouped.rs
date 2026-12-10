//! K-grouped BF16 and FP8 slabs for the register-resident row contraction.
//!
//! Coefficients use `[O / B, I / K, O % B, I % K]` (BF16) or 8x4 fetch packets (FP8), with `B`
//! dividing a slice's outputs and `K` chosen for the `Tile`-row projection.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::kernel::Rounded;
use super::{
    B, Blocked, Bs, BurstChunk, BurstPeRows, Chunked, Cluster, Fp8FetchRows, Fp8FillBlock,
    Fp8Register, Fp8Weight, HBM_UNIT, Half, Hr, InDm, Kept, KeptDm, KeptOutputs, Ks, Lines, Np, Nr,
    Ns, Offset, PassOutputs, Passes, QuantizedRows, Register, Result, Rounding, Rows, Sink, Slab,
    SliceOutputs, Slices, Source, Weight, fill, tiled,
};
use crate::ops::swiglu::GateUp;
use crate::ops::vector::{Quantization, Silu as _, Zip as _};
use crate::specialize::contraction::RowConfig;
use crate::tensor::form::grouped::{Block, DefaultTile, Layout, PacketBlock, PacketK, Packets};

type ScaleDm<I, O, R, Chips> =
    DmTensor<f32, Chips, Cluster<R>, Kept<I, O, R>, m![O % ({ Nr<I, O, R> })]>;
pub(crate) type ActScaleDm<I, O, R, Chips> =
    DmTensor<f32, Chips, Cluster<R>, Kept<I, O, R>, m![{ B<R> } % 8]>;
type WeightScaleVrf<I, O, R, Chips> =
    VrfTensor<f32, Chips, Cluster<R>, Kept<I, O, R>, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>;
type ActScaleVrf<I, O, R, Chips> =
    VrfTensor<f32, Chips, Cluster<R>, Kept<I, O, R>, m![{ B<R> } % 8]>;
pub(crate) type W8A8Operand<I, O, R, Chips, Tile = DefaultTile> = (
    Fp8Register<I, O, R, Chips, Tile>,
    ActScaleDm<I, O, R, Chips>,
);
type Pb<I, O, Tile> = Symbol<PacketBlock<I, O, Tile>>;
type Pk<I, O, Tile> = Symbol<PacketK<I, O, Tile>>;

#[derive(Clone, Debug)]
pub(crate) struct CopyParts<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for CopyParts<I, O, R> {
    const NAME: Ident = Ident::new("RowCopyParts");
    const SIZE: usize = RowConfig::new(I::SIZE, O::SIZE, R::SIZE).parts;
}

type Cp<I, O, R> = Symbol<CopyParts<I, O, R>>;
type RowQuant<I, O, R, Tile> = Quantization<
    m![{ B<R> } % ({ Hr<R> }), I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> })],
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
        if const { PacketK::<I, O, Tile>::SIZE == 8 } {
            let qscales = row_max_w8a8::<I, O, R, Chips, Tile, _>(device, &first);
            let mut slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
            let operand = finish_w8a8::<I, O, R, Chips, Tile, _>(device, &first, &qscales);
            if const { 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024 } {
                #[unroll]
                for pass in 0..passes - 1 {
                    let dst = output.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                        O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                        { B<R> } % 8,
                        O % ({ Nr<I, O, R> })
                    ]>(pass);
                    contract_w8a8_view(device, &slab, (&operand.0, &operand.1), dst);
                    slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
                }
                let dst = output.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                    O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                    { B<R> } % 8,
                    O % ({ Nr<I, O, R> })
                ]>(passes - 1);
                contract_w8a8_view(device, &slab, (&operand.0, &operand.1), dst);
            } else {
                let dst = output.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                    O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                    { B<R> } % 8,
                    O % ({ Nr<I, O, R> })
                ]>(0);
                contract_w8a8_view(device, &slab, (&operand.0, &operand.1), dst);
                #[unroll]
                for pass in 1..passes {
                    slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass);
                    let dst = output.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                        O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                        { B<R> } % 8,
                        O % ({ Nr<I, O, R> })
                    ]>(pass);
                    contract_w8a8_view(device, &slab, (&operand.0, &operand.1), dst);
                }
            }
        } else {
            let mut slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
            let register = fill(device, &first);
            #[unroll]
            for pass in 0..passes - 1 {
                let dst = output.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                    O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                    { B<R> } % 8,
                    O % ({ Nr<I, O, R> })
                ]>(pass);
                contract_w8a16_view(device, &slab, &register, dst);
                slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
            }
            let dst = output.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                { B<R> } % 8,
                O % ({ Nr<I, O, R> })
            ]>(passes - 1);
            contract_w8a16_view(device, &slab, &register, dst);
        }
        output
    }

    pub(crate) fn forward_w8a8_kept_dm<R: AxisName>(
        &self,
        device: &mut Device,
        operand: &W8A8Operand<I, O, R, Chips, Tile>,
    ) -> KeptDm<bf16, I, O, R, Chips> {
        const {
            assert!(<Bs<R> as M>::SIZE == 1, "KeptDm holds a single row block");
            assert!(PacketK::<I, O, Tile>::SIZE == 8);
            assert!(<Passes<I, O, R> as AxisName>::SIZE == 1);
        }
        let slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
        let mut output: KeptDm<bf16, I, O, R, Chips> = DmTensor::new();
        let dst = output.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
            O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
            { B<R> } % 8,
            O % ({ Nr<I, O, R> })
        ]>(0);
        contract_w8a8_view(device, &slab, (&operand.0, &operand.1), dst);
        output
    }

    pub(crate) fn forward_quantized_kept_dm<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
    ) -> KeptDm<bf16, I, O, R, Chips> {
        const {
            assert!(<Bs<R> as M>::SIZE == 1, "KeptDm holds a single row block");
            assert!(PacketK::<I, O, Tile>::SIZE == 8);
        }
        let passes = <Passes<I, O, R> as AxisName>::SIZE;
        let mut coded: DmTensor<f8e4m3, Chips, Cluster<R>, Slices<I, O, R>, Lines<I, O, R>> =
            DmTensor::new();
        let mut row_scales: ActScaleDm<I, O, R, Chips> = DmTensor::new();
        load_quantized_dm::<I, O, R, P, Chips, Tile>(device, rows, 0, &mut coded, &mut row_scales);
        let mut slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
        let register = fill_fp8_trf::<I, O, R, Chips, Tile>(device, &coded);
        let operand = (register, row_scales);
        let mut output: KeptDm<bf16, I, O, R, Chips> = DmTensor::new();
        if const { 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024 } {
            #[unroll]
            for pass in 0..passes - 1 {
                let dst = output.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                    O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                    { B<R> } % 8,
                    O % ({ Nr<I, O, R> })
                ]>(pass);
                contract_w8a8_view(device, &slab, (&operand.0, &operand.1), dst);
                slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
            }
            let dst = output.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                { B<R> } % 8,
                O % ({ Nr<I, O, R> })
            ]>(passes - 1);
            contract_w8a8_view(device, &slab, (&operand.0, &operand.1), dst);
        } else {
            let dst = output.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                { B<R> } % 8,
                O % ({ Nr<I, O, R> })
            ]>(0);
            contract_w8a8_view(device, &slab, (&operand.0, &operand.1), dst);
            #[unroll]
            for pass in 1..passes {
                slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass);
                let dst = output.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                    O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                    { B<R> } % 8,
                    O % ({ Nr<I, O, R> })
                ]>(pass);
                contract_w8a8_view(device, &slab, (&operand.0, &operand.1), dst);
            }
        }
        output
    }

    pub(crate) fn forward_quantized<R: AxisName, const P: usize>(
        &self,
        device: &mut Device,
        rows: &QuantizedRows<R, I, P, Chips>,
        output: &mut HbmTensor<bf16, Chips, m![R, O]>,
    ) {
        const {
            assert!(PacketK::<I, O, Tile>::SIZE == 8);
        }
        let passes = <Passes<I, O, R> as AxisName>::SIZE;
        let blocks = <Bs<R> as M>::SIZE;
        let mut sink = Output(output);
        if const { <Bs<R> as M>::SIZE == 1 } {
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
            let operand = (register, row_scales);
            let mut kept: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
            if const { <Passes<I, O, R> as AxisName>::SIZE == 1 } {
                contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut kept);
                sink.store(device, &kept, (0, 0));
            } else if const { 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024 } {
                let mut held: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
                contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut kept);
                slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 1);
                #[unroll]
                for pair in 0..(passes - 2) / 2 {
                    let odd = 2 * pair + 1;
                    contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut held);
                    sink.store(device, &kept, (0, odd - 1));
                    slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, odd + 1);
                    let even = odd + 1;
                    contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut kept);
                    sink.store(device, &held, (0, odd));
                    slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, even + 1);
                }
                if const { <Passes<I, O, R> as AxisName>::SIZE % 2 == 0 } {
                    contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut held);
                    sink.store(device, &kept, (0, passes - 2));
                    sink.store(device, &held, (0, passes - 1));
                } else {
                    contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut held);
                    sink.store(device, &kept, (0, passes - 3));
                    slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, passes - 1);
                    contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut kept);
                    sink.store(device, &held, (0, passes - 2));
                    sink.store(device, &kept, (0, passes - 1));
                }
            } else {
                contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut kept);
                sink.store(device, &kept, (0, 0));
                #[unroll]
                for pass in 1..passes {
                    slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass);
                    contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut kept);
                    sink.store(device, &kept, (0, pass));
                }
            }
        } else {
            const {
                assert!(<Bs<R> as M>::SIZE == 1 || <Bs<R> as M>::SIZE.is_multiple_of(2));
            }
            let mut coded_a: DmTensor<f8e4m3, Chips, Cluster<R>, Slices<I, O, R>, Lines<I, O, R>> =
                DmTensor::new();
            let mut coded_b: DmTensor<f8e4m3, Chips, Cluster<R>, Slices<I, O, R>, Lines<I, O, R>> =
                DmTensor::new();
            let mut scales_a: ActScaleDm<I, O, R, Chips> = DmTensor::new();
            let mut scales_b: ActScaleDm<I, O, R, Chips> = DmTensor::new();
            let mut kept: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
            let mut held: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = DmTensor::new();
            let double_slab =
                const { 2 * <Self as Slab<I, O, R, Chips>>::SLAB_BYTES <= 10 * 32 * 1024 };
            let mut slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, 0);
            load_quantized_dm::<I, O, R, P, Chips, Tile>(
                device,
                rows,
                0,
                &mut coded_a,
                &mut scales_a,
            );
            let mut run_multi_pass = |device: &mut Device,
                                      slab: &(
                Fp8Weight<I, O, R, Chips, Tile>,
                ScaleDm<I, O, R, Chips>,
            ),
                                      pass: usize,
                                      prefetch_next: bool,
                                      coded_a: &mut DmTensor<
                f8e4m3,
                Chips,
                Cluster<R>,
                Slices<I, O, R>,
                Lines<I, O, R>,
            >,
                                      coded_b: &mut DmTensor<
                f8e4m3,
                Chips,
                Cluster<R>,
                Slices<I, O, R>,
                Lines<I, O, R>,
            >,
                                      scales_a: &mut ActScaleDm<I, O, R, Chips>,
                                      scales_b: &mut ActScaleDm<I, O, R, Chips>,
                                      kept: &mut Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
                                      held: &mut Result<bf16, I, O, R, Chips, Rows<I, O, R>>|
             -> Option<(
                Fp8Weight<I, O, R, Chips, Tile>,
                ScaleDm<I, O, R, Chips>,
            )> {
                let weight_scale = load_weight_scale_vrf::<I, O, R, Chips>(device, &slab.1);
                let mut reg_a = fill_fp8_trf::<I, O, R, Chips, Tile>(device, coded_a);
                let mut act_a = load_act_scale_vrf::<I, O, R, Chips>(device, scales_a);
                load_quantized_dm::<I, O, R, P, Chips, Tile>(device, rows, 1, coded_b, scales_b);
                #[unroll]
                for pair in 0..blocks / 2 - 1 {
                    let block = 2 * pair;
                    contract_w8a8_vrf_view(
                        device,
                        &slab.0,
                        &weight_scale,
                        &reg_a,
                        &act_a,
                        kept.view_mut(),
                    );
                    let reg_b = fill_fp8_trf::<I, O, R, Chips, Tile>(device, coded_b);
                    let act_b = load_act_scale_vrf::<I, O, R, Chips>(device, scales_b);
                    load_quantized_dm::<I, O, R, P, Chips, Tile>(
                        device,
                        rows,
                        block + 2,
                        coded_a,
                        scales_a,
                    );
                    sink.store(device, kept, (block, pass));
                    contract_w8a8_vrf_view(
                        device,
                        &slab.0,
                        &weight_scale,
                        &reg_b,
                        &act_b,
                        held.view_mut(),
                    );
                    reg_a = fill_fp8_trf::<I, O, R, Chips, Tile>(device, coded_a);
                    act_a = load_act_scale_vrf::<I, O, R, Chips>(device, scales_a);
                    load_quantized_dm::<I, O, R, P, Chips, Tile>(
                        device,
                        rows,
                        block + 3,
                        coded_b,
                        scales_b,
                    );
                    sink.store(device, held, (block + 1, pass));
                }
                let last_even = blocks - 2;
                contract_w8a8_vrf_view(
                    device,
                    &slab.0,
                    &weight_scale,
                    &reg_a,
                    &act_a,
                    kept.view_mut(),
                );
                let reg_b = fill_fp8_trf::<I, O, R, Chips, Tile>(device, coded_b);
                let act_b = load_act_scale_vrf::<I, O, R, Chips>(device, scales_b);
                sink.store(device, kept, (last_even, pass));
                let next_slab = if prefetch_next {
                    let ns = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
                    load_quantized_dm::<I, O, R, P, Chips, Tile>(
                        device, rows, 0, coded_a, scales_a,
                    );
                    Some(ns)
                } else {
                    None
                };
                contract_w8a8_vrf_view(
                    device,
                    &slab.0,
                    &weight_scale,
                    &reg_b,
                    &act_b,
                    held.view_mut(),
                );
                sink.store(device, held, (last_even + 1, pass));
                next_slab
            };
            #[unroll]
            for pass in 0..passes - 1 {
                let next_slab = run_multi_pass(
                    device,
                    &slab,
                    pass,
                    double_slab,
                    &mut coded_a,
                    &mut coded_b,
                    &mut scales_a,
                    &mut scales_b,
                    &mut kept,
                    &mut held,
                );
                slab = match next_slab {
                    Some(ns) => ns,
                    None => {
                        load_quantized_dm::<I, O, R, P, Chips, Tile>(
                            device,
                            rows,
                            0,
                            &mut coded_a,
                            &mut scales_a,
                        );
                        <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1)
                    }
                };
            }
            let _ = run_multi_pass(
                device,
                &slab,
                passes - 1,
                false,
                &mut coded_a,
                &mut coded_b,
                &mut scales_a,
                &mut scales_b,
                &mut kept,
                &mut held,
            );
        }
    }

    fn slab_c0<R: AxisName, const C0: usize>(
        &self,
        device: &mut Device,
    ) -> (
        C0Fp8Weight<I, O, R, Chips, Tile>,
        C0ScaleDm<I, O, R, Chips, C0>,
    ) {
        const {
            assert!(<Passes<I, O, R> as AxisName>::SIZE == 1);
            assert!(
                <Chunked<I, O, R> as AxisName>::SIZE == <Chunked<I, O, Tile> as AxisName>::SIZE
            );
            assert!(PacketK::<I, O, Tile>::SIZE == 8);
        }
        let codes: C0Fp8Weight<I, O, R, Chips, Tile> = self
            .codes
            .view()
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> }) / ({ Pb<I, O, Tile> }),
                I / ({ Ks<I, O, Tile> }),
                O % ({ Pb<I, O, Tile> }) / 8,
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                O % 8,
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
        operand: &C0W8A8Operand<I, O, R, Chips, Tile, C0>,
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
                { Symbol<C0Rows<C0>> } / 8 # ({ Symbol<C0RowGroupsPad<R>> })
            ], m![{ Symbol<C0Rows<C0>> } % 8, O % ({ Nr<I, O, R> })]>()
        }
        .cluster_tile::<m![{ B<R> } / ({ Hr<R> })], 1, m![
            { B<R> } / ({ Hr<R> }) = 1 #{!} 2
        ]>(0);
        small.view().to_dm_view(&mut device.tdma, dst);
        kept
    }

    fn store_c0_hbm<R: AxisName, const C0: usize>(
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
                .reshape::<Chips, m![{ Symbol<C0Rows<C0>> } # R, O]>()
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
                    { Symbol<C0Rows<C0>> } % ({ Hbp<I, O, R> }),
                    { Symbol<C0Rows<C0>> } / ({ Hbp<I, O, R> }) # 64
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
                .reshape::<Chips, m![{ Symbol<C0Rows<C0>> } # R, I]>()
        }
        .to_dm_view(&mut device.tdma, unsafe {
            in_dm.view_mut().reshape::<
                Chips,
                m![2],
                m![4, { Pog<I, O, R> } # ({ Pgp<I, O, R> }), I / ({ Ks<I, O, R> })],
                m![{ Symbol<C0Rows<C0>> }, I % ({ Ks<I, O, R> })],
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
                .reshape::<Chips, m![{ Symbol<C0Rows<C0>> } # R, I]>()
        }
        .to_dm_view(&mut device.tdma, unsafe {
            in_dm.view_mut().reshape::<
                Chips,
                m![2],
                m![4, { Pog<I, O, R> } # ({ Pgp<I, O, R> }), I / ({ Ks<I, O, R> })],
                m![{ Symbol<C0Rows<C0>> }, I % ({ Ks<I, O, R> })],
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
                { Symbol<C0Rows<C0>> } # R,
                O % ({ Symbol<H> })
            ]>()
        };
        kept.view().to_hbm_view(&mut device.tdma, dst);
        output
    }

    pub(crate) fn forward_w8a8_c0_grouped<R: AxisName, H: AxisName, const C0: usize>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![I / ({ Symbol<H> }), R, I % ({ Symbol<H> })]>,
    ) -> HbmTensor<bf16, Chips, m![R, O]> {
        const {
            assert!(H::SIZE == Chunked::<I, O, R>::SIZE);
        }
        let mut in_dm: C0InDm<I, O, R, Chips, C0> = DmTensor::new();
        // SAFETY: `H == Ks`; padded `C0 # R` selects each K-group's first `C0` contiguous rows and broadcasts to both clusters.
        unsafe {
            input.view().reshape::<Chips, m![
                I / ({ Symbol<H> }),
                { Symbol<C0Rows<C0>> } # R,
                I % ({ Symbol<H> })
            ]>()
        }
        .to_dm_view(&mut device.tdma, unsafe {
            in_dm.view_mut().reshape::<
                Chips,
                m![2],
                m![4, { Pog<I, O, R> } # ({ Pgp<I, O, R> }), I / ({ Ks<I, O, R> })],
                m![{ Symbol<C0Rows<C0>> }, I % ({ Ks<I, O, R> })],
            >()
        });
        let qscales = c0_row_max::<I, O, R, Chips, Tile, C0>(device, &in_dm);
        let slab = self.slab_c0::<R, C0>(device);
        let operand = c0_finish::<I, O, R, Chips, Tile, C0>(device, &in_dm, &qscales);
        let mut kept: C0KeptDm<I, O, R, Chips, C0> = DmTensor::new();
        contract_w8a8_c0(device, &slab, &operand, &mut kept);
        Self::store_c0_hbm::<R, C0>(device, &kept)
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
        const {
            assert!(
                <Chunked<I, O, R> as AxisName>::SIZE == <Chunked<I, O, Tile> as AxisName>::SIZE,
                "the rows' K groups differ from the packed weight's"
            );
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
                O % ({ Pb<I, O, Tile> }) / 8,
                I % ({ Ks<I, O, Tile> }) / ({ Pk<I, O, Tile> }),
                O % 8,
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
        if const { PacketK::<I, O, Tile>::SIZE == 8 } {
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
        if const { PacketK::<I, O, Tile>::SIZE == 8 && <Bs<R> as M>::SIZE == 1 } {
            const {
                assert!(
                    core::mem::size_of::<Bias::Pass>() == 0,
                    "FP8 grouped slab does not support bias"
                );
            }
            let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
            rows.to_dm(device, 0, &mut first);
            let qscales = row_max_w8a8::<I, O, R, Chips, Tile, _>(device, &first);
            let slab = self.slab(device, pass);
            let operand = finish_w8a8::<I, O, R, Chips, Tile, _>(device, &first, &qscales);
            let mut kept: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
            contract_w8a8(device, &slab, (&operand.0, &operand.1), &mut kept);
            store(device, &kept, 0);
        } else if const { PacketK::<I, O, Tile>::SIZE == 8 && <Bs<R> as M>::SIZE.is_multiple_of(2) }
        {
            const {
                assert!(
                    core::mem::size_of::<Bias::Pass>() == 0,
                    "FP8 grouped slab does not support bias"
                );
            }
            let blocks = <Bs<R> as M>::SIZE;
            let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
            let mut second: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
            rows.to_dm(device, 0, &mut first);
            let qscales_a = row_max_w8a8::<I, O, R, Chips, Tile, _>(device, &first);
            let slab = self.slab(device, pass);
            let mut op_a = finish_w8a8::<I, O, R, Chips, Tile, _>(device, &first, &qscales_a);
            rows.to_dm(device, 1, &mut second);
            let mut kept: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
            let mut held: Result<D, I, O, R, Chips, SinkOrder> = DmTensor::new();
            #[unroll]
            for pair in 0..blocks / 2 - 1 {
                let block = 2 * pair;
                contract_w8a8(device, &slab, (&op_a.0, &op_a.1), &mut kept);
                let qscales_b = row_max_w8a8::<I, O, R, Chips, Tile, _>(device, &second);
                let op_b = finish_w8a8::<I, O, R, Chips, Tile, _>(device, &second, &qscales_b);
                rows.to_dm(device, block + 2, &mut first);
                store(device, &kept, block);
                contract_w8a8(device, &slab, (&op_b.0, &op_b.1), &mut held);
                rows.to_dm(device, block + 3, &mut second);
                let qscales_n = row_max_w8a8::<I, O, R, Chips, Tile, _>(device, &first);
                op_a = finish_w8a8::<I, O, R, Chips, Tile, _>(device, &first, &qscales_n);
                store(device, &held, block + 1);
            }
            let last_even = blocks - 2;
            contract_w8a8(device, &slab, (&op_a.0, &op_a.1), &mut kept);
            let qscales_b = row_max_w8a8::<I, O, R, Chips, Tile, _>(device, &second);
            let op_b = finish_w8a8::<I, O, R, Chips, Tile, _>(device, &second, &qscales_b);
            store(device, &kept, last_even);
            contract_w8a8(device, &slab, (&op_b.0, &op_b.1), &mut held);
            store(device, &held, last_even + 1);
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

axes![Term = 2, Branch = 2];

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

/// Fused in-DM SwiGLU sink writing `bf16(bf16(silu(gate)) * up)` directly to `HbmTensor<bf16, Chips, m![R, F]>`.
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
        let activated: HalfTile<I, F, R, Chips> = device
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
            .vector_widen_concat::<m![{ B<R> } % 8, F % ({ Hk<I, F, R> }) / 8], m![F % 8]>()
            .vector_final()
            .cast::<bf16, m![F % 8 # 16]>()
            .commit_trim::<m![F % 8]>()
            .commit();
        let mut product: HalfTile<I, F, R, Chips> = DmTensor::new();
        device
            .main
            .begin_interleaved::<Branch, _, _, _, _, _>(activated.view(), up)
            .fetch::<
                m![{ B<R> } % 8, F % ({ Hk<I, F, R> }) / 64, Branch, F % 64 / 8],
                m![F % 8],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![{ B<R> } % 8, F % ({ Hk<I, F, R> }) / 64, Branch, F % 64 / 8],
                m![F % 8],
            >()
            .vector_init()
            .vector_zip::<
                Branch,
                m![{ B<R> } % 8, F % ({ Hk<I, F, R> }) / 64, F % 64 / 8],
                m![{ B<R> } % 8, F % ({ Hk<I, F, R> }) / 64, F % 64 / 4],
                m![F % 4],
            >(FpBinaryOp::MulF(FpMulAlu::Mul0))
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
pub(crate) struct C0Rows<const C0: usize>;

impl<const C0: usize> AxisName for C0Rows<C0> {
    const NAME: Ident = Ident::new("C0Rows");
    const SIZE: usize = C0;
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
struct PeOutGroups<I, O, R>(PhantomData<(I, O, R)>);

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
pub(crate) struct C0FillBlock<I, O, Tile, const C0: usize>(PhantomData<(I, O, Tile)>);

impl<I: AxisName, O: AxisName, Tile: AxisName, const C0: usize> AxisName
    for C0FillBlock<I, O, Tile, C0>
{
    const NAME: Ident = Ident::new("C0FillBlock");
    const SIZE: usize = {
        let fb = Fp8FillBlock::<I, O, Tile>::SIZE;
        if C0 < fb { C0 } else { fb }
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
    { Symbol<C0Rows<C0>> } / 8 # ({ Symbol<C0RowGroupsPad<R>> })
];
pub(crate) type C0KeptDm<I, O, R, Chips, const C0: usize> = DmTensor<
    bf16,
    Chips,
    C0Cluster<I, O, R>,
    C0Kept<I, O, R, C0>,
    m![{ Symbol<C0Rows<C0>> } % 8, O % ({ Nr<I, O, R> })],
>;
type C0Fp8Weight<I, O, R, Chips, Tile = DefaultTile> = DmTensor<
    f8e4m3,
    Chips,
    C0Cluster<I, O, R>,
    C0Slices<I, O, R>,
    m![
        O % ({ Ns<I, O, R> }) / 8,
        I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
        O % 8,
        I % ({ Pk<I, O, Tile> })
    ],
>;
type C0ScaleDm<I, O, R, Chips, const C0: usize> =
    DmTensor<f32, Chips, C0Cluster<I, O, R>, C0Kept<I, O, R, C0>, m![O % ({ Nr<I, O, R> })]>;
pub(crate) type C0ActScaleDm<I, O, R, Chips, const C0: usize> =
    DmTensor<f32, Chips, C0Cluster<I, O, R>, C0Kept<I, O, R, C0>, m![{ Symbol<C0Rows<C0>> } % 8]>;
pub(crate) type C0Fp8Register<I, O, R, Chips, Tile, const C0: usize> = TrfTensor<
    f8e4m3,
    Chips,
    C0Cluster<I, O, R>,
    C0Slices<I, O, R>,
    m![{ Symbol<C0Rows<C0>> } % 8],
    m![
        I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
        { Symbol<C0Rows<C0>> } / ({ Symbol<C0FillBlock<I, O, Tile, C0>> }),
        { Symbol<C0Rows<C0>> } % ({ Symbol<C0FillBlock<I, O, Tile, C0>> }) / 8,
        I % ({ Pk<I, O, Tile> })
    ],
>;
pub(crate) type C0W8A8Operand<I, O, R, Chips, Tile, const C0: usize> = (
    C0Fp8Register<I, O, R, Chips, Tile, C0>,
    C0ActScaleDm<I, O, R, Chips, C0>,
);
type C0InDm<I, O, R, Chips, const C0: usize> = DmTensor<
    bf16,
    Chips,
    C0Cluster<I, O, R>,
    C0Slices<I, O, R>,
    m![{ Symbol<C0Rows<C0>> }, I % ({ Ks<I, O, R> })],
>;
type C0Quant<I, O, R, Tile, const C0: usize> = Quantization<
    m![{ Symbol<C0Rows<C0>> }, I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> })],
    m![{ Symbol<C0Rows<C0>> }, I % ({ Ks<I, O, R> }) / 4],
    I,
    m![{ Symbol<C0Rows<C0>> }],
    m![
        O % ({ Hnp<I, O, R> }) / ({ Peo<I, O, R> }),
        O % ({ Peo<I, O, R> }) / ({ Ns<I, O, R> }) # ({ Pgp<I, O, R> }),
        { Cp<I, O, R> }
    ],
    m![{ Symbol<C0Rows<C0>> } / 4],
    m![{ Symbol<C0Rows<C0>> } % 4],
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
    m![{ Symbol<C0Rows<C0>> }],
>;
type C0Folded<I, O, R, const C0: usize> = m![
    O % ({ Ns<I, O, R> }) / ({ Nr<I, O, R> }),
    O % ({ Nr<I, O, R> }) / 8,
    { Symbol<C0Rows<C0>> } / 8,
    O % 8
];

pub(crate) const fn can_c0_shard<I: AxisName, O: AxisName, R: AxisName, Tile: AxisName>() -> bool {
    <super::RowBlocks<R> as AxisName>::SIZE == 1
        && <Passes<I, O, R> as AxisName>::SIZE == 1
        && PacketK::<I, O, Tile>::SIZE == 8
        && <Half<R> as AxisName>::SIZE >= 64
        && (PassOutputs::<I, O, R>::SIZE / SliceOutputs::<I, O, R>::SIZE).is_multiple_of(8)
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

fn fill_fp8_trf<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName>(
    device: &mut Device,
    coded: &DmTensor<f8e4m3, Chips, Cluster<R>, Slices<I, O, R>, Lines<I, O, R>>,
) -> Fp8Register<I, O, R, Chips, Tile> {
    device
        .sub
        .begin(coded.view())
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

fn load_quantized_dm<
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
        assert!(P == RowConfig::new(I::SIZE, O::SIZE, R::SIZE).parts);
        assert!(<Hr<R> as M>::SIZE == 128);
        assert!(PacketK::<I, O, Tile>::SIZE == 8);
    }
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

fn load_weight_scale_vrf<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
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

fn load_act_scale_vrf<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    row_scales: &ActScaleDm<I, O, R, Chips>,
) -> ActScaleVrf<I, O, R, Chips> {
    device
        .sub
        .begin(row_scales.view())
        .fetch::<m![1], m![{ B<R> } % 8]>()
        .collect::<m![1], m![{ B<R> } % 8]>()
        .to_vrf()
}

fn contract_w8a8_vrf_view<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName, D, E>(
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
    RowQuant::<I, O, R, Tile>::rows(&mut device.main, landed.view(), &factors)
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
    RowQuant::<I, O, R, Tile>::scales_f32(&mut device.main, landed.view())
        .commit_view(scales.view_mut());
    scales
}

fn c0_row_max<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName, const C0: usize>(
    device: &mut Device,
    landed: &C0InDm<I, O, R, Chips, C0>,
) -> C0QuantScalesDm<I, O, R, Chips, C0> {
    let mut scales: C0QuantScalesDm<I, O, R, Chips, C0> = DmTensor::new();
    C0Quant::<I, O, R, Tile, C0>::scales_f32(&mut device.main, landed.view())
        .commit_view(scales.view_mut());
    scales
}

fn c0_finish<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName, const C0: usize>(
    device: &mut Device,
    landed: &C0InDm<I, O, R, Chips, C0>,
    scales: &C0QuantScalesDm<I, O, R, Chips, C0>,
) -> C0W8A8Operand<I, O, R, Chips, Tile, C0> {
    // SAFETY: every K-group slice holds the same reduced per-row dynamic scale.
    let broadcast = unsafe {
        scales
            .view()
            .reshape::<Chips, C0Cluster<I, O, R>, C0Slices<I, O, R>, m![{ Symbol<C0Rows<C0>> }]>()
    };
    let factors: VrfTensor<
        f32,
        Chips,
        C0Cluster<I, O, R>,
        C0Slices<I, O, R>,
        m![{ Symbol<C0Rows<C0>> }],
    > = device
        .sub
        .begin(broadcast)
        .fetch::<m![{ Symbol<C0Rows<C0>> } / 8], m![{ Symbol<C0Rows<C0>> } % 8]>()
        .collect::<m![{ Symbol<C0Rows<C0>> } / 8], m![{ Symbol<C0Rows<C0>> } % 8]>()
        .to_vrf();
    let mut coded: DmTensor<
        f8e4m3,
        Chips,
        C0Cluster<I, O, R>,
        C0Slices<I, O, R>,
        m![{ Symbol<C0Rows<C0>> }, I % ({ Ks<I, O, R> })],
    > = DmTensor::new();
    C0Quant::<I, O, R, Tile, C0>::rows(&mut device.main, landed.view(), &factors)
        .commit_view(coded.view_mut());
    let register: C0Fp8Register<I, O, R, Chips, Tile, C0> = device
        .sub
        .begin(coded.view())
        .fetch::<m![
            { Symbol<C0Rows<C0>> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<C0>> } / ({ Symbol<C0FillBlock<I, O, Tile, C0>> })
        ], m![
            { Symbol<C0Rows<C0>> } % ({ Symbol<C0FillBlock<I, O, Tile, C0>> }) / 8,
            I % ({ Pk<I, O, Tile> })
        ]>()
        .collect::<m![
            { Symbol<C0Rows<C0>> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { Symbol<C0Rows<C0>> } / ({ Symbol<C0FillBlock<I, O, Tile, C0>> })
        ], m![
            { Symbol<C0Rows<C0>> } % ({ Symbol<C0FillBlock<I, O, Tile, C0>> }) / 8,
            I % ({ Pk<I, O, Tile> })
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
) -> C0W8A8Operand<I, O, R, Chips, Tile, C0> {
    const {
        assert!(<Bs<R> as M>::SIZE == 1);
        assert!(PacketK::<I, O, Tile>::SIZE == 8);
        assert!(C0 <= Half::<R>::SIZE && (C0 == 8 || C0.is_multiple_of(32)));
    }
    let mut in_dm: C0InDm<I, O, R, Chips, C0> = DmTensor::new();
    // SAFETY: padded outer `R` selects the first `C0` contiguous rows and broadcasts them to all 8 PEs.
    unsafe {
        input
            .view()
            .reshape::<Chips, m![{ Symbol<C0Rows<C0>> } # R, I]>()
    }
    .to_dm_view(&mut device.tdma, unsafe {
        in_dm.view_mut().reshape::<
            Chips,
            m![2],
            m![4, { Pog<I, O, R> } # ({ Pgp<I, O, R> }), I / ({ Ks<I, O, R> })],
            m![{ Symbol<C0Rows<C0>> }, I % ({ Ks<I, O, R> })],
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
    (register, row_scales): &C0W8A8Operand<I, O, R, Chips, Tile, C0>,
    kept: &mut C0KeptDm<I, O, R, Chips, C0>,
) {
    type Fr<I, O, T> = Symbol<Fp8FetchRows<I, O, T>>;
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
        m![{ Symbol<C0Rows<C0>> } % 8],
    > = device
        .sub
        .begin(row_scales.view())
        .fetch::<m![1], m![{ Symbol<C0Rows<C0>> } % 8]>()
        .collect::<m![1], m![{ Symbol<C0Rows<C0>> } % 8]>()
        .to_vrf();
    let sums = device
        .main
        .begin(codes.view())
        .fetch::<
            m![O % ({ Ns<I, O, R> }) / 8, I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }), O % 8 / ({ Fr<I, O, Tile> })],
            m![O % ({ Fr<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
        >()
        .collect::<
            m![(O % ({ Ns<I, O, R> }) / 8, I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> })), O % 8 / ({ Fr<I, O, Tile> })],
            m![O % ({ Fr<I, O, Tile> }), I % ({ Pk<I, O, Tile> })],
        >()
        .contract_outer::<
            m![
                O % ({ Ns<I, O, R> }) / 8,
                I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
                { Symbol<C0Rows<C0>> } / 8
            ],
            m![O % 8, I % ({ Pk<I, O, Tile> })],
            _,
            _,
            _,
        >(register)
        .contract_packet::<m![O % 8]>()
        .contract_time::<m![O % ({ Ns<I, O, R> }) / 8, { Symbol<C0Rows<C0>> } / 8]>()
        .contract_lane::<C0Folded<I, O, R, C0>, m![{ Symbol<C0Rows<C0>> } % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_inter_slice_reduce::<C0Kept<I, O, R, C0>, m![O % ({ Nr<I, O, R> }) / 8, O % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![O % ({ Nr<I, O, R> }) / 8, O % 8, { Symbol<C0Rows<C0>> } % 8 / 4],
            m![{ Symbol<C0Rows<C0>> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &weight_scale)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &act_scale)
        .vector_widen_concat::<m![O % ({ Nr<I, O, R> }) / 8, O % 8], m![{ Symbol<C0Rows<C0>> } % 8]>()
        .vector_final();
    Rounded::tail::<
        _,
        _,
        _,
        _,
        m![{ Symbol<C0Rows<C0>> } % 8],
        m![O % ({ Nr<I, O, R> }) / 4, { Symbol<C0Rows<C0>> } % 8],
        m![O % 4],
        _,
        _,
    >(sums, kept.view_mut());
}
