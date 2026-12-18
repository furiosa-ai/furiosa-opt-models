//! K-grouped BF16 slabs for the register-resident row contraction.
//!
//! Coefficients use `[O / 32, I / K, O % 32, I % K]`, with `K` chosen for a
//! 256-row projection. Each group holds 32 contiguous K-element output chunks;
//! each pass lands its output-column slab in DM through TDMA. The contraction
//! is shared with ordinary row projections.

use super::live::{Projection, Slab};
use super::{
    B, Blocked, Bs, Chunked, Cluster, Hr, InDm, KeptOutputs, Ks, Np, Nr, Offset, Parts, Pass,
    PassOutputs, Passes, Result, Rounding, Rows, Sink, Source, Weight, tiled,
};
use crate::Op;
use crate::ops::swiglu::GateUp;
use crate::ops::vector::Silu as _;
use crate::tensor::form::grouped::Layout;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

type Tile = crate::tensor::axis::Rows<256>;
type Qs<I, O, R> = Symbol<Quarter<I, O, R>>;

#[derive(Clone, Debug)]
struct Quarter<I, O, R>(PhantomData<(I, O, R)>);

impl<I: AxisName, O: AxisName, R: AxisName> AxisName for Quarter<I, O, R> {
    const NAME: Ident = Ident::new("SlabQuarter");
    const SIZE: usize = <super::SliceOutputs<I, O, R> as AxisName>::SIZE / 4;
}

/// A packed tensor borrowed for the duration of a projection.
pub(crate) struct Packed<'a, I: AxisName, O: AxisName, Chips: M>(
    pub(crate) &'a HbmTensor<bf16, Chips, Layout<I, O>>,
);

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Slab<I, O, R, Chips>
    for Packed<'_, I, O, Chips>
{
    const PACED_QUARTERS: bool = <super::Ns<I, O, R> as M>::SIZE.is_multiple_of(128);

    fn slab(&self, device: &mut Device, pass: usize) -> Weight<I, O, R, Chips> {
        const {
            assert!(
                <Chunked<I, O, R> as AxisName>::SIZE == <Chunked<I, O, Tile> as AxisName>::SIZE,
                "the rows' K groups differ from the packed weight's"
            );
            assert!(<Np<I, O, R> as M>::SIZE.is_multiple_of(32));
        };
        self.0
            .view()
            .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
                O % ({ Np<I, O, R> }) / 32,
                I / ({ Ks<I, O, Tile> }),
                O % 32,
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
            assert!(<Np<I, O, R> as M>::SIZE.is_multiple_of(32));
        };
        if const { <super::Ns<I, O, R> as M>::SIZE.is_multiple_of(128) } {
            let src = self
                .0
                .view()
                .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                    O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
                    O % ({ Np<I, O, R> }) / 32,
                    I / ({ Ks<I, O, Tile> }),
                    O % 32,
                    I % ({ Ks<I, O, Tile> })
                ]>(pass)
                .tile::<m![O % ({ super::Ns<I, O, R> }) / ({ Qs<I, O, R> })], 1, m![
                    O / ({ Np<I, O, R> }) = 1 # (O / ({ Np<I, O, R> })),
                    O % ({ Np<I, O, R> }) / ({ super::Ns<I, O, R> }),
                    O % ({ super::Ns<I, O, R> }) / ({ Qs<I, O, R> }) = 1 # 4,
                    O % ({ Qs<I, O, R> }) / 32,
                    I / ({ Ks<I, O, Tile> }),
                    O % 32,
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
        }
    }
}

/// Row-major grouped outputs, staged into whole HBM write units when a slice's output run is
/// shorter than a unit. Ordinary projections retain their existing sink.
pub(crate) struct Output<'a, D: Scalar, Chips: M, R: AxisName, O: AxisName>(
    pub(crate) &'a mut HbmTensor<D, Chips, m![R, O]>,
);

impl<D: MaterializableScalar, I: AxisName, O: AxisName, R: AxisName, Chips: M>
    Sink<D, I, O, R, Chips> for Output<'_, D, Chips, R, O>
{
    type Envelope = R;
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
        if const { (<KeptOutputs<I, O, R> as AxisName>::SIZE * D::BITS / 8).is_multiple_of(256) } {
            self.0.store(device, kept, (block, pass));
        } else {
            // SAFETY: the blocks partition the rows in order; the pass selects its output columns.
            let blocked = unsafe { self.0.view_mut().reshape::<Chips, Blocked<R, O>>() };
            let tile = blocked
                .tile::<m![{ Bs<R> }], 1, m![{ Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, O]>(block)
                .tile::<m![O / ({ Np<I, O, R> })], 1, m![
                    { Bs<R> } = 1 #{!} ({ Bs<R> }),
                    { B<R> },
                    O / ({ Np<I, O, R> }) = 1 #{!} (O / ({ Np<I, O, R> })),
                    O % ({ Np<I, O, R> })
                ]>(pass);
            let mut rows: DmTensor<
                D,
                Chips,
                Cluster<R>,
                m![{ B<R> } % 4, { B<R> } % ({ Hr<R> }) / 4 # 64],
                m![O % ({ Np<I, O, R> })],
            > = DmTensor::new();
            kept.view().to_dm_view(&mut device.tdma, rows.view_mut());
            rows.view().to_hbm_view(&mut device.tdma, tile);
        }
    }
}

impl<'s, 't, 'w, I, O, R, Chips, Bias, Out, SourceOrder, SinkOrder, S, T> Op<(&'s S, &'t mut T)>
    for Projection<'_, I, O, R, Chips, Bias, Out, Packed<'w, I, O, Chips>>
where
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Bias: Offset<I, O, R, Chips>,
    Out: Rounding,
    SourceOrder: M,
    SinkOrder: M,
    S: Source<I, O, R, Chips, Order = SourceOrder>,
    T: Sink<Out, I, O, R, Chips, Order = SinkOrder>,
{
    type Output = ();

    fn forward(&self, device: &mut Device, (rows, output): (&'s S, &'t mut T)) {
        for pass in 0..<Passes<I, O, R> as AxisName>::SIZE {
            Pass::<_, Out, SinkOrder>(self, PhantomData).forward(
                device,
                (
                    pass,
                    rows,
                    |device: &mut Device, kept: &Result<Out, I, O, R, Chips, SinkOrder>, block| {
                        output.store(device, kept, (block, pass))
                    },
                ),
            );
        }
    }
}

impl<'i, 'o, 'w, I: AxisName, O: AxisName, R: AxisName, Chips: M, W: AxisName>
    Op<(
        &'i HbmTensor<bf16, Chips, m![R, I]>,
        (
            &'o mut HbmTensor<bf16, Chips, m![R, W]>,
            &'o mut HbmTensor<bf16, Chips, m![R, W]>,
            &'o mut HbmTensor<bf16, Chips, m![R, W]>,
        ),
    )> for Projection<'_, I, O, R, Chips, (), bf16, Packed<'w, I, O, Chips>>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, (first, second, third)): (
            &'i HbmTensor<bf16, Chips, m![R, I]>,
            (
                &'o mut HbmTensor<bf16, Chips, m![R, W]>,
                &'o mut HbmTensor<bf16, Chips, m![R, W]>,
                &'o mut HbmTensor<bf16, Chips, m![R, W]>,
            ),
        ),
    ) {
        const { assert!(O::SIZE == 3 * W::SIZE) };
        if const {
            <Passes<I, O, R> as AxisName>::SIZE == 3
                && <PassOutputs<I, O, R> as AxisName>::SIZE == W::SIZE
        } {
            let store_part = |device: &mut Device,
                              kept: &Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
                              output: &mut HbmTensor<bf16, Chips, m![R, W]>,
                              block: usize| {
                // SAFETY: the blocks split the rows in order, and a part's columns are its pass's
                // outputs.
                let blocked = unsafe {
                    output
                        .view_mut()
                        .reshape::<Chips, m![{ Bs<R> }, { B<R> }, O % ({ Np<I, O, R> })]>()
                };
                let tile = blocked.tile::<m![{ Bs<R> }], 1, m![
                    { Bs<R> } = 1 #{!} ({ Bs<R> }), { B<R> }, O % ({ Np<I, O, R> })
                ]>(block);
                kept.view().to_hbm_view(&mut device.tdma, tile);
            };
            Pass::<_, bf16, Rows<I, O, R>>(self, PhantomData).forward(
                device,
                (
                    0,
                    input,
                    |device: &mut Device,
                     kept: &Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
                     block| store_part(device, kept, first, block),
                ),
            );
            Pass::<_, bf16, Rows<I, O, R>>(self, PhantomData).forward(
                device,
                (
                    1,
                    input,
                    |device: &mut Device,
                     kept: &Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
                     block| store_part(device, kept, second, block),
                ),
            );
            Pass::<_, bf16, Rows<I, O, R>>(self, PhantomData).forward(
                device,
                (
                    2,
                    input,
                    |device: &mut Device,
                     kept: &Result<bf16, I, O, R, Chips, Rows<I, O, R>>,
                     block| store_part(device, kept, third, block),
                ),
            );
        } else {
            let mut joint: HbmTensor<bf16, Chips, m![R, O]> = HbmTensor::new();
            self.forward(&mut *device, (input, &mut joint));
            // SAFETY: a row's outputs are its three parts in order.
            let parts = unsafe { joint.view().reshape::<Chips, m![R, Parts, W]>() };
            parts
                .tile::<m![Parts], 1, m![R, Parts = 1 # 3, W]>(0)
                .to_hbm_view(&mut device.tdma, first.view_mut());
            parts
                .tile::<m![Parts], 1, m![R, Parts = 1 # 3, W]>(1)
                .to_hbm_view(&mut device.tdma, second.view_mut());
            parts
                .tile::<m![Parts], 1, m![R, Parts = 1 # 3, W]>(2)
                .to_hbm_view(&mut device.tdma, third.view_mut());
        }
    }
}

impl<
    's,
    'w,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Bias: Offset<I, O, R, Chips>,
    Scalar,
    D,
    SourceOrder,
    SinkOrder,
    S,
    Store,
> Op<(usize, &'s S, Store)>
    for Pass<
        '_,
        Projection<'_, I, O, R, Chips, Bias, Scalar, Packed<'w, I, O, Chips>>,
        D,
        SinkOrder,
    >
where
    D: Rounding,
    SourceOrder: M,
    SinkOrder: M,
    S: Source<I, O, R, Chips, Order = SourceOrder>,
    Store: FnMut(&mut Device, &Result<D, I, O, R, Chips, SinkOrder>, usize),
{
    type Output = ();

    fn forward(&self, device: &mut Device, (pass, rows, mut store): (usize, &'s S, Store)) {
        let mut first: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        let mut second: InDm<I, O, R, Chips, SourceOrder> = DmTensor::new();
        rows.to_dm(device, 0, &mut first);
        let slab = self.0.weight.slab(device, pass);
        if const { <Bs<R> as M>::SIZE > 1 } {
            rows.to_dm(device, 1, &mut second);
        }
        let offsets = self.0.bias.pass(device, pass);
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

axes![Term = 2];

type Gu<F> = Symbol<GateUp<F>>;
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

type UpOperand<I, F, R, Chips> =
    VrfTensor<f32, Chips, Cluster<R>, KeptHalf<I, F, R>, m![{ B<R> } % 8, F % ({ Hk<I, F, R> })]>;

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
    const SIZE: usize = <super::SliceOutputs<I, GateUp<F>, R> as AxisName>::SIZE / 2;
}

#[derive(Clone, Debug)]
pub(crate) struct HalfKept<I, F, R>(PhantomData<(I, F, R)>);

impl<I: AxisName, F: AxisName, R: AxisName> AxisName for HalfKept<I, F, R> {
    const NAME: Ident = Ident::new("HalfKeptOutputs");
    const SIZE: usize = <KeptOutputs<I, GateUp<F>, R> as AxisName>::SIZE / 2;
}

/// Gate/up grouped weight loaded with matching gate and up chunks paired inside each kept slice.
pub(crate) struct PairedGateUp<'a, I: AxisName, F: AxisName, Chips: M>(
    pub(crate) &'a HbmTensor<bf16, Chips, Layout<I, GateUp<F>>>,
);

impl<I: AxisName, F: AxisName, R: AxisName, Chips: M> Slab<I, GateUp<F>, R, Chips>
    for PairedGateUp<'_, I, F, Chips>
{
    const PACED_QUARTERS: bool = true;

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
        };
        // SAFETY: `GateUp<F>` is `F` gate outputs followed by `F` up outputs, both 32-aligned.
        let terms = unsafe {
            self.0.view().reshape::<Chips, m![
                Term,
                F / 32,
                I / ({ Ks<I, GateUp<F>, Tile> }),
                F % 32,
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
                    F % ({ Hk<I, F, R> }) / 32,
                    I / ({ Ks<I, GateUp<F>, Tile> }),
                    F % 32,
                    I % ({ Ks<I, GateUp<F>, Tile> })
                ]>(term)
                .tile::<m![F / ({ Hp<I, F, R> })], 1, m![
                    Term = 1 # 2,
                    F / ({ Hp<I, F, R> }) = 1 # (F / ({ Hp<I, F, R> })),
                    F % ({ Hp<I, F, R> }) / ({ Hs<I, F, R> }),
                    F % ({ Hs<I, F, R> }) / ({ Hk<I, F, R> }),
                    F % ({ Hk<I, F, R> }) / 32,
                    I / ({ Ks<I, GateUp<F>, Tile> }),
                    F % 32,
                    I % ({ Ks<I, GateUp<F>, Tile> })
                ]>(pass)
                .tile::<m![F % ({ Hs<I, F, R> }) / ({ Hk<I, F, R> })], 1, m![
                    Term = 1 # 2,
                    F / ({ Hp<I, F, R> }) = 1 # (F / ({ Hp<I, F, R> })),
                    F % ({ Hp<I, F, R> }) / ({ Hs<I, F, R> }),
                    F % ({ Hs<I, F, R> }) / ({ Hk<I, F, R> }) = 1 # 4,
                    F % ({ Hk<I, F, R> }) / 32,
                    I / ({ Ks<I, GateUp<F>, Tile> }),
                    F % 32,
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
}

/// Fused in-DM SwiGLU sink staging `up` to VRF on `Sub` and writing `bf16(silu(gate) * up)`.
pub(crate) struct SwiGluOutput<'a, Chips: M, R: AxisName, F: AxisName>(
    pub(crate) &'a mut HbmTensor<bf16, Chips, m![R, F]>,
);

impl<I: AxisName, F: AxisName, R: AxisName, Chips: M> Sink<bf16, I, GateUp<F>, R, Chips>
    for SwiGluOutput<'_, Chips, R, F>
{
    type Envelope = R;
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
            gate.reshape::<Chips, Cluster<R>, KeptHalf<I, F, R>, m![{ B<R> } % 8, F % ({ Hk<I, F, R> })]>()
        };
        let up = unsafe {
            up.reshape::<Chips, Cluster<R>, KeptHalf<I, F, R>, m![{ B<R> } % 8, F % ({ Hk<I, F, R> })]>()
        };
        let up_vrf: UpOperand<I, F, R, Chips> = device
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
            .vector_narrow_split::<m![{ B<R> } % 8, F % ({ Hk<I, F, R> }) / 8, F % 8 / 4], m![F % 4]>()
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

/// Whether `(I, GateUp<F>, R)` supports in-DM paired gate/up loading and SwiGLU output fusion.
pub(crate) const fn can_fuse_swiglu<I: AxisName, F: AxisName, R: AxisName>() -> bool {
    let ns = <super::SliceOutputs<I, GateUp<F>, R> as AxisName>::SIZE;
    let nr = <KeptOutputs<I, GateUp<F>, R> as AxisName>::SIZE;
    let hk = nr / 2;
    F::SIZE.is_multiple_of(32)
        && ns == 4 * nr
        && nr.is_multiple_of(2)
        && hk.is_multiple_of(128)
        && 8 * hk * core::mem::size_of::<f32>() <= crate::specialize::VRF
        && <PassOutputs<I, GateUp<F>, R> as AxisName>::SIZE.is_multiple_of(2)
}

#[cfg(test)]
mod tests {
    use super::can_fuse_swiglu;
    use crate::Op;
    use crate::ops::linear::{FusedSwiGlu, Linear};
    use crate::ops::swiglu::GateUp;
    use crate::tensor::axis::Rows;
    use crate::tensor::form::Weight;
    use crate::tensor::form::grouped::{Grouped, Layout};
    use crate::tensor::live::BlockPrefix;
    use crate::tensor::parallel::Chip;
    use crate::tensor::scalar::Value;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    axes![H5376 = 5376, F14336 = 14336, F1024 = 1024, R10496 = 10496];
    type SmallRows = Rows<512>;
    type GateUpLinear = Linear<H5376, GateUp<F14336>, Chip, Grouped<H5376, GateUp<F14336>, Chip>>;

    /// `can_fuse_swiglu` accepts VRF-safe paired tilings and rejects shapes that cannot fuse.
    #[test]
    fn swiglu_fusion_guard_checks_alignment_and_vrf_budget() {
        assert!(can_fuse_swiglu::<H5376, F14336, R10496>());
        assert!(can_fuse_swiglu::<H5376, F14336, SmallRows>());
        assert!(!can_fuse_swiglu::<H5376, F1024, R10496>());
    }

    #[device(chip = 1)]
    fn run_fused_swiglu(
        device: &mut Device,
        linear: &GateUpLinear,
        input: &HbmTensor<bf16, Chip, m![SmallRows, H5376]>,
        blocks: &Value<Chip>,
    ) -> HbmTensor<bf16, Chip, m![SmallRows, F14336]> {
        let prefix = BlockPrefix::<(), SmallRows, Rows<256>>::read(blocks);
        linear
            .forward(device, FusedSwiGlu(&prefix.with(input)))
            .into_value()
    }

    /// FusedSwiGlu computes `bf16(silu(gate) * up)` in FP32 matching the FP64 reference and
    /// ignores poisoned rows outside the checked block prefix.
    #[tokio::test(flavor = "current_thread")]
    async fn fused_swiglu_matches_fp64_reference_and_ignores_tail() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let coeff =
            |out: usize, k: usize| bf16::from_f32((((out * 7 + k * 3) % 19) as f32 - 9.0) / 512.0);
        let elem =
            |row: usize, k: usize| bf16::from_f32((((row * 11 + k * 5) % 23) as f32 - 11.0) / 32.0);
        let canonical = Tensor::<bf16, m![{ Symbol<GateUp<F14336>> }, H5376]>::from_vec(
            (0..GateUp::<F14336>::SIZE * H5376::SIZE)
                .map(|at| coeff(at / H5376::SIZE, at % H5376::SIZE)),
        );
        let packed = canonical
            .transpose::<Layout<H5376, GateUp<F14336>>>(false)
            .into_vec();
        let linear = GateUpLinear::new(Weight::new(Grouped::new(Weight::new(
            HostTensor::<bf16, Layout<H5376, GateUp<F14336>>>::from_vec(packed)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        ))));
        let rows = 256usize;
        let input: HbmTensor<bf16, Chip, m![SmallRows, H5376]> =
            HostTensor::<bf16, m![SmallRows, H5376]>::from_vec(
                (0..SmallRows::SIZE * H5376::SIZE).map(|at| {
                    if at / H5376::SIZE < rows {
                        elem(at / H5376::SIZE, at % H5376::SIZE)
                    } else {
                        bf16::from_bits(0x7fc1)
                    }
                }),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let blocks: Value<Chip> = HostTensor::<i32, m![1]>::from_vec([1])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let got = launch(run_fused_swiglu, (&mut device, &linear, &input, &blocks))
            .await
            .unwrap()
            .to_host::<m![SmallRows, F14336]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for row in [0usize, 1, 127, 128, 255] {
            for col in [0usize, 1, 127, 128, 1024, 7168, F14336::SIZE - 1] {
                let gate: f64 = (0..H5376::SIZE)
                    .map(|k| f64::from(elem(row, k).to_f32()) * f64::from(coeff(col, k).to_f32()))
                    .sum();
                let up: f64 = (0..H5376::SIZE)
                    .map(|k| {
                        f64::from(elem(row, k).to_f32())
                            * f64::from(coeff(F14336::SIZE + col, k).to_f32())
                    })
                    .sum();
                let want = (gate / (1.0 + (-gate).exp())) * up;
                let actual = f64::from(got[row * F14336::SIZE + col].to_f32());
                let tol = 0.05 + 0.02 * want.abs();
                assert!(
                    (actual - want).abs() <= tol,
                    "row {row} col {col}: got {actual}, want {want}"
                );
            }
        }
    }
}
