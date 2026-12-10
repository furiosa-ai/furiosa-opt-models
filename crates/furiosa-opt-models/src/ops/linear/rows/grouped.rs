//! K-grouped BF16 and FP8 slabs for the register-resident row contraction.
//!
//! Coefficients use `[O / B, I / K, O % B, I % K]` (BF16) or 8x4 fetch packets (FP8), with `B`
//! dividing a slice's outputs and `K` chosen for the `Tile`-row projection.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    B, Blocked, Bs, Chunked, Cluster, Fp8FillBlock, Fp8Register, Fp8Weight, Hr, InDm, Kept, KeptDm,
    KeptOutputs, Ks, Lines, Np, Nr, Ns, Offset, PassOutputs, Passes, Register, Result, Rounding,
    Rows, Sink, Slab, SliceOutputs, Slices, Source, Weight, fill, tiled,
};
use crate::ops::swiglu::GateUp;
use crate::ops::vector::{Quantization, Silu as _, Zip as _};
use crate::specialize::contraction::RowConfig;
use crate::tensor::form::grouped::{Block, DefaultTile, Layout, PacketBlock, PacketK, Packets};

type ScaleDm<I, O, R, Chips> =
    DmTensor<f32, Chips, Cluster<R>, Kept<I, O, R>, m![O % ({ Nr<I, O, R> })]>;
type ActScaleDm<I, O, R, Chips> = DmTensor<f32, Chips, Cluster<R>, Kept<I, O, R>, m![{ B<R> } % 8]>;
type Pb<I, O, Tile> = Symbol<PacketBlock<I, O, Tile>>;
type Pk<I, O, Tile> = Symbol<PacketK<I, O, Tile>>;

#[derive(Clone, Debug)]
struct CopyParts<I, O, R>(PhantomData<(I, O, R)>);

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
                    contract_w8a8_view(device, &slab, &operand, dst);
                    slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass + 1);
                }
                let dst = output.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                    O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                    { B<R> } % 8,
                    O % ({ Nr<I, O, R> })
                ]>(passes - 1);
                contract_w8a8_view(device, &slab, &operand, dst);
            } else {
                let dst = output.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                    O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                    { B<R> } % 8,
                    O % ({ Nr<I, O, R> })
                ]>(0);
                contract_w8a8_view(device, &slab, &operand, dst);
                #[unroll]
                for pass in 1..passes {
                    slab = <Self as Slab<I, O, R, Chips>>::slab(self, device, pass);
                    let dst = output.view_mut().tile::<m![O / ({ Np<I, O, R> })], 1, m![
                        O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                        { B<R> } % 8,
                        O % ({ Nr<I, O, R> })
                    ]>(pass);
                    contract_w8a8_view(device, &slab, &operand, dst);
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
                contract_w8a8(device, &slab, &operand, &mut kept);
                slab = self.slab(device, 1);
                #[unroll]
                for pair in 0..(passes - 2) / 2 {
                    let odd = 2 * pair + 1;
                    contract_w8a8(device, &slab, &operand, &mut held);
                    store(device, &kept, odd - 1);
                    slab = self.slab(device, odd + 1);
                    let even = odd + 1;
                    contract_w8a8(device, &slab, &operand, &mut kept);
                    store(device, &held, odd);
                    slab = self.slab(device, even + 1);
                }
                if const { <Passes<I, O, R> as AxisName>::SIZE % 2 == 0 } {
                    contract_w8a8(device, &slab, &operand, &mut held);
                    store(device, &kept, passes - 2);
                    store(device, &held, passes - 1);
                } else {
                    contract_w8a8(device, &slab, &operand, &mut held);
                    store(device, &kept, passes - 3);
                    slab = self.slab(device, passes - 1);
                    contract_w8a8(device, &slab, &operand, &mut kept);
                    store(device, &held, passes - 2);
                    store(device, &kept, passes - 1);
                }
            } else {
                contract_w8a8(device, &slab, &operand, &mut kept);
                store(device, &kept, 0);
                #[unroll]
                for pass in 1..passes {
                    slab = self.slab(device, pass);
                    contract_w8a8(device, &slab, &operand, &mut kept);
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
            contract_w8a8(device, &slab, &operand, &mut kept);
            store(device, &kept, 0);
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

fn contract_w8a8<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName, D, E>(
    device: &mut Device,
    slab: &(Fp8Weight<I, O, R, Chips, Tile>, ScaleDm<I, O, R, Chips>),
    operand: &(
        Fp8Register<I, O, R, Chips, Tile>,
        ActScaleDm<I, O, R, Chips>,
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
    (register, row_scales): &(
        Fp8Register<I, O, R, Chips, Tile>,
        ActScaleDm<I, O, R, Chips>,
    ),
    kept: DmTensorViewMut<'_, D, Chips, Cluster<R>, Kept<I, O, R>, E>,
) where
    D: Rounding,
    E: M,
{
    let weight_scale: VrfTensor<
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
    let act_scale: VrfTensor<f32, Chips, Cluster<R>, Kept<I, O, R>, m![{ B<R> } % 8]> = device
        .sub
        .begin(row_scales.view())
        .fetch::<m![1], m![{ B<R> } % 8]>()
        .collect::<m![1], m![{ B<R> } % 8]>()
        .to_vrf();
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
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &weight_scale)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &act_scale)
        .vector_widen_concat::<m![O % ({ Nr<I, O, R> }) / 8, O % 8], m![{ B<R> } % 8]>()
        .vector_final();
    D::to_dm_view(sums, kept);
}

fn finish_w8a8<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName, SourceOrder: M>(
    device: &mut Device,
    landed: &InDm<I, O, R, Chips, SourceOrder>,
    scales: &QuantScalesDm<I, O, R, Chips>,
) -> (
    Fp8Register<I, O, R, Chips, Tile>,
    ActScaleDm<I, O, R, Chips>,
) {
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
    let register: Fp8Register<I, O, R, Chips, Tile> = device
        .sub
        .begin(coded.view())
        .fetch::<m![
            { B<R> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { B<R> } % ({ Hr<R> }) / ({ Symbol<Fp8FillBlock<I, O, Tile>> })
        ], m![{ B<R> } % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8, I % ({ Pk<I, O, Tile> })]>(
        )
        .collect::<m![
            { B<R> } % 8,
            I % ({ Ks<I, O, R> }) / ({ Pk<I, O, Tile> }),
            { B<R> } % ({ Hr<R> }) / ({ Symbol<Fp8FillBlock<I, O, Tile>> })
        ], m![{ B<R> } % ({ Symbol<Fp8FillBlock<I, O, Tile>> }) / 8, I % ({ Pk<I, O, Tile> })]>(
        )
        .to_trf();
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

fn row_max_w8a8<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName, SourceOrder: M>(
    device: &mut Device,
    landed: &InDm<I, O, R, Chips, SourceOrder>,
) -> QuantScalesDm<I, O, R, Chips> {
    let mut scales: QuantScalesDm<I, O, R, Chips> = DmTensor::new();
    RowQuant::<I, O, R, Tile>::scales_f32(&mut device.main, landed.view())
        .commit_view(scales.view_mut());
    scales
}
