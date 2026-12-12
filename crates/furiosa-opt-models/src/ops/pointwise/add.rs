//! Elementwise sums, in FP32 and rounded once.

use super::{Flat, Float, Registers, Rows, Segment, Width, Window};
use crate::load::Load;
use crate::ops::normalization::span::{self, Owned};
use crate::ops::normalization::{Chunk, Offset, Spread, Tile, TilePart, TileRows};
use crate::ops::pointwise::gated;
use crate::schedule::algebra::{Context, Method, Quant, Transfer, is_legal_mapping};
use crate::tensor::memory::residency::Residency;
use crate::tensor::{axis::Single, live::Live};
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;

/// Elementwise sum of two tensors in the same layout.
#[derive(Clone, Default, DeviceSend, Load, Residency)]
pub struct Add;

/// FP32 partial sums in any common DM layout, streamed together without a VRF-sized
/// operand or a BF16 rounding. Flattening changes only local axis names.
impl<'a, 'b, Chips: M, Cluster: M, Slice: M, E: M + 'static>
    Op<(
        DmTensorView<'a, f32, Chips, Cluster, Slice, E>,
        DmTensorView<'b, f32, Chips, Cluster, Slice, E>,
    )> for Add
{
    type Output = DmTensor<f32, Chips, Cluster, Slice, E>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (
            DmTensorView<'a, f32, Chips, Cluster, Slice, E>,
            DmTensorView<'b, f32, Chips, Cluster, Slice, E>,
        ),
    ) -> Self::Output {
        type Elements<E> = m![{ Symbol<Flat<E>> }];
        // SAFETY: preserve cluster/slice ownership and contiguous local element order.
        let left = unsafe { left.reshape::<Chips, Cluster, Slice, Elements<E>>() };
        let right = unsafe { right.reshape::<Chips, Cluster, Slice, Elements<E>>() };
        let output: DmTensor<f32, Chips, Cluster, Slice, Elements<E>> =
            Self::stream::<
                f32,
                m![{Elements<E>} / 8, Term],
                m![{Elements<E>} / 8],
                m![{Elements<E>} % 8],
                Term,
                _,
                _,
                _,
                _,
            >(device, (left, right))
            .commit_trim::<m![{Elements<E>} % 8]>()
            .commit();
        // SAFETY: inverse of the local flattening above.
        unsafe { output.reshape() }
    }
}

/// One ordinary pointwise window from each operand, preserving the HBM mapper's rounding.
impl<D: Float, S: M + 'static, Chips: M> Op<&(Rows<D, S, Chips>, Rows<D, S, Chips>)> for Add {
    type Output = Rows<D, S, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): &(Rows<D, S, Chips>, Rows<D, S, Chips>),
    ) -> Self::Output {
        let right: Registers<S, Chips> = device
            .sub
            .begin(right.view())
            .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .to_vrf();
        let sum: Rows<f32, S, Chips> = device
            .main
            .begin(left.view())
            .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Width<S> } % ({ Segment<S> }) / 4], m![{ Width<S> } % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &right)
            .vector_widen_concat::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .vector_final()
            .commit_trim::<m![{ Width<S> } % 8]>()
            .commit();
        D::narrow(device, sum)
    }
}

// --8<-- [start:add]
impl<D: Float, S: M + 'static, Chips: M> !Op<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)>
    for Add
{
}

/// HBM inputs and output retain their element type and physical layout under `Main` or `Sub`.
impl<
    D: Float,
    S: M + 'static,
    Chips: M,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Add
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (left, right): (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> Self::Output {
        const {
            assert!(
                matches!(
                    TRANSFER,
                    Transfer::Noop | Transfer::Tdma | Transfer::Pdma | Transfer::Hbm
                ),
                "Add on HBM requires Transfer::Noop, Transfer::Tdma, Transfer::Pdma, or Transfer::Hbm"
            );
        }
        Window::<S>::combine_on::<CONTEXT, _, false, Chips>(device, left, right)
    }
}

impl<D: Float, S: M + 'static, Chips: M, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>), PlainEnvArg, &mut ()>
    for Add
{
    type Output = HbmTensor<D, Chips, S>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> HbmTensor<D, Chips, S> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<'x, 'y, D: Float, Chips: M, Cluster: M, Slice: M, InSlice: M + 'static>
    !Op<(
        &'x DmTensor<D, Chips, Cluster, Slice, InSlice>,
        &'y DmTensor<D, Chips, Cluster, Slice, InSlice>,
    )> for Add
{
}

impl<D: Float, Chips: M, Cluster: M, Slice: M, InSlice: M + 'static>
    !Op<(
        DmTensor<D, Chips, Cluster, Slice, InSlice>,
        DmTensor<D, Chips, Cluster, Slice, InSlice>,
    )> for Add
{
}

/// Arbitrary matching DM layouts accumulate in FP32 and round once to `D` on `Main` or `Sub`.
impl<
    'x,
    'y,
    D: Float,
    Chips: M,
    Cluster: M,
    Slice: M,
    InSlice: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &'x DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'y DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Add
{
    type Output = DmTensor<D, Chips, Cluster, Slice, InSlice>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (lhs, rhs): (
            &'x DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'y DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "Add executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop),
                "Add on DM preserves mapping and requires Transfer::Noop"
            );
        }
        if const { matches!(CONTEXT, Context::Sub) } {
            Self::dm_on(&mut device.sub, (lhs.view(), rhs.view()))
        } else {
            Self::dm_on(&mut device.main, (lhs.view(), rhs.view()))
        }
    }
}

impl<
    D: Float,
    Chips: M,
    Cluster: M,
    Slice: M,
    InSlice: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Add
{
    type Output = DmTensor<D, Chips, Cluster, Slice, InSlice>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        (lhs, rhs): (
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> Self::Output {
        Module::forward(self, device, method, state, (&lhs, &rhs))
    }
}

impl<
    'x,
    'y,
    D: Float,
    Chips: M,
    Cluster: M,
    Slice: M,
    InSlice: M + 'static,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &'x DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'y DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
        PlainEnvArg,
        &mut (),
    > for Add
{
    type Output = DmTensor<D, Chips, Cluster, Slice, InSlice>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &'x DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'y DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> DmTensor<D, Chips, Cluster, Slice, InSlice> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<
    D: Float,
    Chips: M,
    Cluster: M,
    Slice: M,
    InSlice: M + 'static,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
        PlainEnvArg,
        &mut (),
    > for Add
{
    type Output = DmTensor<D, Chips, Cluster, Slice, InSlice>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> DmTensor<D, Chips, Cluster, Slice, InSlice> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

/// Both terms are the same rows of one launch, all of them or one span; the sum keeps their live
/// rows.
impl<'x, 'y, Hidden: AxisName, Rows: AxisName, Chips: M + 'static>
    Op<(
        &'x Live<Spread<Hidden, Rows, Chips>, Rows>,
        &'y Live<Spread<Hidden, Rows, Chips>, Rows>,
    )> for Add
{
    type Output = Live<Spread<Hidden, Rows, Chips>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'x Live<Spread<Hidden, Rows, Chips>, Rows>,
            &'y Live<Spread<Hidden, Rows, Chips>, Rows>,
        ),
    ) -> Self::Output {
        if const { Rows::SIZE.is_multiple_of(8) } {
            let mut sum = Spread::<Hidden, Rows, Chips>::new();
            Add::of::<
                m![Rows / 8],
                m![Rows % 8, Hidden % ({ Symbol<Chunk<Hidden>> }) / 8],
                m![Hidden % 8],
                Term,
                _,
                _,
                _,
                _,
            >(device, (lhs.value(), rhs.value()))
            .commit_prefix::<m![Rows / 8], _, _>(
                sum.view_mut(),
                lhs.count::<crate::tensor::axis::Lanes<Rows>>(),
            );
            return lhs.with(sum);
        }
        lhs.with(Module::forward(
            self,
            device,
            (),
            &mut (),
            (lhs.value(), rhs.value()),
        ))
    }
}

/// The live rows of each cluster's half, capped at the half; the sum keeps the terms' live rows.
impl<Width: AxisName, Rows: AxisName, R: AxisName, Chips: M + 'static>
    Op<(
        &Live<Owned<Width, Rows, Chips>, R>,
        &Live<Owned<Width, Rows, Chips>, R>,
    )> for Add
{
    type Output = Live<Owned<Width, Rows, Chips>, R>;

    fn forward(
        &self,
        context: &mut Device,
        (lhs, rhs): (
            &Live<Owned<Width, Rows, Chips>, R>,
            &Live<Owned<Width, Rows, Chips>, R>,
        ),
    ) -> Self::Output {
        let reach = span::reach::<Rows>(lhs.rows());
        let mut sum = Owned::<Width, Rows, Chips>::new();
        Add::of::<
            m![Rows % (Rows / 2) / 8],
            m![Rows % 8, { Offset<Width> } / 8],
            m![Width % 8],
            Term,
            _,
            _,
            _,
            _,
        >(context, (lhs.value(), rhs.value()))
        .commit_prefix::<m![Rows % (Rows / 2) / 8], _, _>(sum.view_mut(), reach.div_ceil(8));
        lhs.with(sum)
    }
}

// --8<-- [end:add]

/// The FP32 vectors of the features the add keeps in its registers: the gate and the residual.
const VECTORS: usize = 2;

/// `x + gate * branch` per row of an FP32 residual and a BF16 branch, FP32 inside and out, a tile
/// at a time: tile t computes while tile t + 1 arrives and tile t - 1 is stored.
impl<W: AxisName, R: AxisName, Chips: M>
    Op<(
        &HbmTensor<f32, Chips, m![R, W]>,
        &HbmTensor<bf16, Chips, m![R, W]>,
        &HbmTensor<f32, Chips, m![Single, W]>,
    )> for gated::Add
{
    type Output = HbmTensor<f32, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, branch, gate): (
            &HbmTensor<f32, Chips, m![R, W]>,
            &HbmTensor<bf16, Chips, m![R, W]>,
            &HbmTensor<f32, Chips, m![Single, W]>,
        ),
    ) -> Self::Output {
        type T<W> = Symbol<TileRows<W, VECTORS>>;
        let tiles = const {
            assert!(
                R::SIZE.is_multiple_of(TileRows::<W, VECTORS>::SIZE),
                "rows come in whole tiles"
            );
            R::SIZE / TileRows::<W, VECTORS>::SIZE
        };
        // SAFETY: a single row is its features.
        let in_dm: Tile<f32, R, W, VECTORS, Chips> =
            unsafe { gate.view().reshape::<Chips, m![W]>() }.to_dm(&mut device.tdma);
        let gate = device
            .sub
            .begin(in_dm.view())
            .fetch::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
            .collect::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
            .to_vrf::<TilePart<W, VECTORS>>();
        let input_tile = |at| {
            input
                .view()
                .tile::<m![R / ({ T<W> })], 1, m![R / ({ T<W> }) = 1 # (R / ({ T<W> })), R % ({ T<W> }), W]>(at)
        };
        let input_to_dm =
            |device: &mut Device, at: usize, tile: &mut Tile<f32, R, W, VECTORS, Chips>| {
                input_tile(at).to_dm_view(&mut device.tdma, tile.view_mut());
            };
        let branch_to_dm =
            |device: &mut Device, at: usize, tile: &mut Tile<bf16, R, W, VECTORS, Chips>| {
                branch
                    .view()
                    .tile::<m![R / ({ T<W> })], 1, m![R / ({ T<W> }) = 1 # (R / ({ T<W> })), R % ({ T<W> }), W]>(at)
                    .to_dm_view(&mut device.tdma, tile.view_mut());
            };
        let mut output = HbmTensor::new();
        let mut store = |device: &mut Device, tile: &Tile<f32, R, W, VECTORS, Chips>, at: usize| {
            tile.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<m![R / ({ T<W> })], 1, m![R / ({ T<W> }) = 1 #{!} (R / ({ T<W> })), R % ({ T<W> }), W]>(at),
            );
        };
        let add = |device: &mut Device,
                   (rows, update): (
            &Tile<f32, R, W, VECTORS, Chips>,
            &Tile<bf16, R, W, VECTORS, Chips>,
        ),
                   sum: &mut Tile<f32, R, W, VECTORS, Chips>| {
            let held = device
                .sub
                .begin(rows.view())
                .fetch::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                .collect::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                .to_vrf::<TilePart<W, VECTORS>>();
            device
                .main
                .begin(update.view())
                .fetch::<m![{ TilePart<W, VECTORS> } / 16], m![W % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ TilePart<W, VECTORS> } / 8, W % 8 / 4 % 2], m![W % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gate)
                .vector_fp_binary(FpBinaryOp::AddF, &held)
                .vector_widen_concat::<m![{ TilePart<W, VECTORS> } / 8], m![W % 8]>()
                .vector_final()
                .commit_trim::<m![W % 8]>()
                .commit_view(sum.view_mut());
        };
        let mut first: Tile<f32, R, W, VECTORS, Chips> = DmTensor::new();
        let (mut update, mut next): (
            Tile<bf16, R, W, VECTORS, Chips>,
            Tile<bf16, R, W, VECTORS, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        let (mut kept, mut held): (
            Tile<f32, R, W, VECTORS, Chips>,
            Tile<f32, R, W, VECTORS, Chips>,
        ) = (DmTensor::new(), DmTensor::new());
        input_to_dm(&mut *device, 0, &mut first);
        branch_to_dm(&mut *device, 0, &mut update);
        // The first DMA owns this slot so rolled layers can reuse its address on refill.
        let mut second: Tile<f32, R, W, VECTORS, Chips> =
            if const { R::SIZE / TileRows::<W, VECTORS>::SIZE > 1 } {
                let loaded = input_tile(1).to_dm(&mut device.tdma);
                branch_to_dm(&mut *device, 1, &mut next);
                loaded
            } else {
                DmTensor::new()
            };
        if const { R::SIZE / TileRows::<W, VECTORS>::SIZE == 2 } {
            add(&mut *device, (&first, &update), &mut kept);
            store(&mut *device, &kept, 0);
            add(&mut *device, (&second, &next), &mut held);
            store(&mut *device, &held, 1);
            return output;
        }
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            add(&mut *device, (&first, &update), &mut kept);
            input_to_dm(&mut *device, (at + 2).min(tiles - 1), &mut first);
            branch_to_dm(&mut *device, (at + 2).min(tiles - 1), &mut update);
            store(&mut *device, &kept, at);
            add(&mut *device, (&second, &next), &mut held);
            input_to_dm(&mut *device, (at + 3).min(tiles - 1), &mut second);
            branch_to_dm(&mut *device, (at + 3).min(tiles - 1), &mut next);
            store(&mut *device, &held, at + 1);
        }
        if const { R::SIZE / TileRows::<W, VECTORS>::SIZE % 2 == 1 } {
            add(&mut *device, (&first, &update), &mut kept);
            store(&mut *device, &kept, tiles - 1);
        }
        output
    }
}

/// The two terms of an add whose stream reads them interleaved.
#[derive(Debug, Clone)]
pub(crate) struct Term;

impl AxisName for Term {
    const NAME: Ident = Ident::new("Term");
    const SIZE: usize = 2;
}

impl Add {
    /// Sum two DM views in FP32 on `tu` (`Main` or `Sub`) without rounding or allocating.
    pub(crate) fn stream_on<
        'l,
        const U: Tu,
        D: MaterializableScalar + FetchCast<f32>,
        Fetched: M,
        Time: M,
        Packet: M,
        Inputs: AxisName,
        Chip: M,
        Cluster: M,
        Slice: M,
        Element: M,
    >(
        tu: &'l mut TuContext<U>,
        (left, right): (
            DmTensorView<'l, D, Chip, Cluster, Slice, Element>,
            DmTensorView<'l, D, Chip, Cluster, Slice, Element>,
        ),
    ) -> VectorFinalTensor<'l, U, f32, Chip, Cluster, Slice, Time, Packet> {
        tu.begin_interleaved::<Inputs, _, _, _, _, _>(left, right)
            .fetch::<Fetched, Packet>()
            .fetch_cast::<f32>()
            .collect::<Fetched, Packet>()
            .vector_init()
            .vector_intra_slice_unzip::<Inputs, Time>()
            .vector_clip_zip(ClipBinaryOpF32::Add)
            .vector_final()
    }

    /// Sum two matching DM views in FP32 and commit once to `D` on `tu`, for any legal DM mapping.
    pub(crate) fn dm_on<
        const U: Tu,
        D: Float,
        Chips: M,
        Cluster: M,
        Slice: M,
        InSlice: M + 'static,
    >(
        tu: &mut TuContext<U>,
        (left, right): (
            DmTensorView<'_, D, Chips, Cluster, Slice, InSlice>,
            DmTensorView<'_, D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> DmTensor<D, Chips, Cluster, Slice, InSlice> {
        const {
            assert!(
                is_legal_mapping::<DmTensor<D, Chips, Cluster, Slice, InSlice>>(),
                "Add DM input must satisfy five-level Mapping bounds"
            );
            assert!(
                InSlice::SIZE > 0 && InSlice::SIZE.is_multiple_of(8),
                "Add DM input requires an eight-element-aligned InSlice"
            );
        }
        type Elem<E> = Symbol<Flat<E>>;
        // SAFETY: flattening local elements preserves cluster/slice ownership and wire order.
        let left = unsafe { left.reshape::<Chips, Cluster, Slice, m![{ Elem<InSlice> }]>() };
        let right = unsafe { right.reshape::<Chips, Cluster, Slice, m![{ Elem<InSlice> }]>() };
        let stream = Self::stream_on::<
            U,
            D,
            m![{ Elem<InSlice> } / 8, Term],
            m![{ Elem<InSlice> } / 8],
            m![{ Elem<InSlice> } % 8],
            Term,
            _,
            _,
            _,
            _,
        >(tu, (left, right));
        let output = D::commit_dm::<U, Chips, Cluster, Slice, Flat<InSlice>>(stream);
        // SAFETY: inverse of the local flattening above.
        unsafe { output.reshape() }
    }

    /// Sum two DM views in FP32 without rounding or allocating. `Fetched` includes the
    /// two-term `Inputs` axis; `Time` omits it. The caller commits or rounds the stream,
    /// retaining its layout and any live-row prefix.
    pub(crate) fn stream<
        'l,
        D: MaterializableScalar + FetchCast<f32>,
        Fetched: M,
        Time: M,
        Packet: M,
        Inputs: AxisName,
        Chip: M,
        Cluster: M,
        Slice: M,
        Element: M,
    >(
        device: &'l mut Device,
        (left, right): (
            DmTensorView<'l, D, Chip, Cluster, Slice, Element>,
            DmTensorView<'l, D, Chip, Cluster, Slice, Element>,
        ),
    ) -> VectorFinalTensor<'l, { Tu::Main }, f32, Chip, Cluster, Slice, Time, Packet> {
        Self::stream_on::<
            { Tu::Main },
            D,
            Fetched,
            Time,
            Packet,
            Inputs,
            Chip,
            Cluster,
            Slice,
            Element,
        >(&mut device.main, (left, right))
    }

    /// `left + right` in FP32, rounded once to BF16, the terms read interleaved along `Inputs` in
    /// `Time` packets of `Run` runs of `Packet` values: the stream a caller commits.
    pub(crate) fn of<
        'l,
        Time: M,
        Run: M,
        Packet: M,
        Inputs: AxisName,
        Chip: M,
        Cluster: M,
        Slice: M,
        Element: M,
    >(
        device: &'l mut Device,
        (left, right): (
            &'l DmTensor<bf16, Chip, Cluster, Slice, Element>,
            &'l DmTensor<bf16, Chip, Cluster, Slice, Element>,
        ),
    ) -> CommitTrimTensor<'l, { Tu::Main }, bf16, Chip, Cluster, Slice, m![{ Time }, { Run }], Packet>
    {
        Self::stream::<
            bf16,
            m![{ Time }, Inputs, { Run }],
            m![{ Time }, { Run }],
            Packet,
            Inputs,
            _,
            _,
            _,
            _,
        >(device, (left.view(), right.view()))
        .cast::<bf16, m![{ Packet } # 16]>()
        .commit_trim::<Packet>()
    }
}

#[cfg(test)]
mod tests {
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    use crate::ops::normalization::{
        RowMajor, Spread,
        tests::{random, residual},
    };

    use super::Add;
    use crate::Op;
    use crate::ops::pointwise::gated;
    use crate::tensor::axis::{Eight, Single};
    use crate::tensor::parallel::Chip;
    use crate::tests::DEVICE;

    axes![Pinned = 1024];

    type Rows = HbmTensor<bf16, Chip, RowMajor<Pinned, Eight>>;

    fn terms(step: usize) -> Vec<bf16> {
        (0..Eight::SIZE * Pinned::SIZE)
            .map(|index| bf16::from_f32(((index * step) % 101) as f32 / 25.0 - 2.0))
            .collect()
    }

    // --8<-- [start:summed]
    /// The DM-resident add, round-tripped through HBM so the host can read it.
    #[device(chip = 1)]
    fn summed(device: &mut Device, lhs: &Rows, rhs: &Rows, output: &mut Rows) {
        let lhs: Spread<Pinned, Eight> = lhs.to_dm(&mut device.tdma);
        let rhs: Spread<Pinned, Eight> = rhs.to_dm(&mut device.tdma);
        crate::Module::forward(&Add, &mut *device, (), &mut (), (&lhs, &rhs))
            .view()
            .to_hbm_view(&mut device.tdma, output.view_mut());
    }
    // --8<-- [end:summed]

    #[tokio::test(flavor = "current_thread")]
    async fn adds_elementwise() {
        let mut device = crate::tests::open(summed.topology());
        let (lhs, rhs) = (terms(37), terms(53));
        let expected: Vec<f32> = lhs
            .iter()
            .zip(&rhs)
            .map(|(a, b)| a.to_f32() + b.to_f32())
            .collect();
        let lhs = HostTensor::<bf16, RowMajor<Pinned, Eight>>::from_vec(lhs)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let rhs = HostTensor::<bf16, RowMajor<Pinned, Eight>>::from_vec(rhs)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let mut output = HostTensor::<bf16, RowMajor<Pinned, Eight>>::zero()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        launch(summed, (&mut device, &lhs, &rhs, &mut output))
            .await
            .unwrap();
        let got = output
            .to_host::<RowMajor<Pinned, Eight>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();

        for (index, (got, expected)) in got.iter().zip(&expected).enumerate() {
            assert!(
                (got.to_f32() - expected).abs() <= 0.02,
                "index {index}: {} vs {expected}",
                got.to_f32()
            );
        }
    }

    axes![Quarters = 2048, Residual = 2048];

    #[device(chip = 1)]
    fn gated(
        device: &mut Device,
        input: &HbmTensor<f32, Chip, m![Residual, Quarters]>,
        branch: &HbmTensor<bf16, Chip, m![Residual, Quarters]>,
        gate: &HbmTensor<f32, Chip, m![Single, Quarters]>,
    ) -> HbmTensor<f32, Chip, m![Residual, Quarters]> {
        gated::Add.forward(device, (input, branch, gate))
    }

    /// A BF16 branch scaled by a per-feature gate adds to the FP32 residual in FP32, every row
    /// against the FP64 sum.
    #[tokio::test(flavor = "current_thread")]
    async fn adds_a_scaled_branch_in_fp32() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(gated.topology());
        let inputs = residual(Residual::SIZE, Quarters::SIZE);
        let branch = random(Residual::SIZE * Quarters::SIZE, 0x1405_7b7e_f767_814f);
        let gate: Vec<f32> = random(Quarters::SIZE, 0x9e37_79b9_7f4a_7c15)
            .iter()
            .map(|v| v.to_f32() / 8.0)
            .collect();
        let input = HostTensor::<f32, m![Residual, Quarters]>::from_vec(inputs.clone())
            .to_hbm::<Chip, m![Residual, Quarters]>(&mut device.pdma)
            .await
            .unwrap();
        let update = HostTensor::<bf16, m![Residual, Quarters]>::from_vec(branch.clone())
            .to_hbm::<Chip, m![Residual, Quarters]>(&mut device.pdma)
            .await
            .unwrap();
        let scale = HostTensor::<f32, m![Single, Quarters]>::from_vec(gate.clone())
            .to_hbm::<Chip, m![Single, Quarters]>(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(gated, (&mut device, &input, &update, &scale))
            .await
            .unwrap()
            .to_host::<m![Residual, Quarters]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (index, got) in output.iter().enumerate() {
            let column = index % Quarters::SIZE;
            let expected = f64::from(inputs[index])
                + f64::from(gate[column]) * f64::from(branch[index].to_f32());
            assert!(
                (f64::from(*got) - expected).abs() <= expected.abs() * 1e-6 + 1e-6,
                "row {} column {column}: {got} vs {expected}",
                index / Quarters::SIZE
            );
        }
    }

    /// `Add` honors `Method<{ Context::Main }>` and `Method<{ Context::Sub }>` over arbitrary DM
    /// and HBM mappings.
    #[test]
    fn add_honors_method_context_over_dm_and_hbm_mappings() {
        use crate::schedule::algebra::{Context, Method, Quant, Transfer};

        axes![TileRows = 8, TileWidth = 512];
        type DmA = DmTensor<
            bf16,
            m![1],
            m![TileWidth / 256],
            m![TileWidth % 256 / 16 # 64],
            m![TileRows, TileWidth % 16],
        >;
        type DmB =
            DmTensor<f32, m![1], m![1 # 2], m![TileWidth / 16 # 64], m![TileRows, TileWidth % 16]>;
        type Hbm = HbmTensor<bf16, m![1], m![TileRows, TileWidth]>;
        type MainBf16 = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
        type SubBf16 = Method<{ Context::Sub }, { Transfer::Noop }, { Quant::Bf16 }>;

        let _check: fn(&mut Device, (&DmA, &DmA), (DmB, DmB), (&Hbm, &Hbm)) -> (DmA, DmB, Hbm) =
            |device, a, b, hbm| {
                let a = crate::Module::forward(&Add, &mut *device, SubBf16::default(), &mut (), a);
                let b = crate::Module::forward(&Add, &mut *device, MainBf16::default(), &mut (), b);
                let h = crate::Module::forward(&Add, device, SubBf16::default(), &mut (), hbm);
                (a, b, h)
            };
    }
}
