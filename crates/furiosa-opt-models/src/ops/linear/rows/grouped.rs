//! K-grouped BF16 and FP8 slabs for the register-resident row contraction.
//!
//! Coefficients use `[O / B, I / K, O % B, I % K]` (BF16) or 8x4 fetch packets (FP8), with `B`
//! dividing a slice's outputs and `K` chosen for the `Tile`-row projection.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    B, Bs, Chunked, Cluster, Fp8Weight, InDm, Kept, KeptOutputs, Ks, Np, Nr, Offset, PassOutputs,
    Register, Result, Rounding, Rows, Sink, Slab, SliceOutputs, Source, Weight, tiled,
};
use crate::tensor::form::grouped::{Block, DefaultTile, Layout, Packets};

type ScaleDm<I, O, R, Chips> =
    DmTensor<f32, Chips, Cluster<R>, Kept<I, O, R>, m![O % ({ Nr<I, O, R> })]>;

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

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, Tile: AxisName> Slab<I, O, R, Chips>
    for PackedFp8<'_, I, O, Chips, Tile>
{
    type Loaded = (Fp8Weight<I, O, R, Chips>, ScaleDm<I, O, R, Chips>);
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
                    .is_multiple_of(<Block<I, O, Tile> as AxisName>::SIZE),
                "the rows' slice outputs are not whole packed blocks"
            );
            assert!(<Np<I, O, R> as M>::SIZE.is_multiple_of(<Block<I, O, Tile> as AxisName>::SIZE));
            assert!(<KeptOutputs<I, O, R> as AxisName>::SIZE * 4 <= crate::specialize::VRF);
        };
        let codes = self
            .codes
            .view()
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> }) / ({ Symbol<Block<I, O, Tile>> }),
                I / ({ Ks<I, O, Tile> }),
                O % ({ Symbol<Block<I, O, Tile>> }) / 8,
                I % ({ Ks<I, O, Tile> }) / 4,
                O % 8,
                I % 4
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
        (codes, scale_dm): &Self::Loaded,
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
        D::to_dm(sums, kept);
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
            |device, register, kept| {
                Self::contract::<Bias, D, SinkOrder>(device, &slab, &offsets, register, kept)
            },
            &mut store,
        );
        store(device, &last, block);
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
