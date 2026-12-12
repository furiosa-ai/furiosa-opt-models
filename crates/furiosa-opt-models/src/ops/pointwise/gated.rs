//! The gated residual: a branch, times a gate, added to the residual stream.

use super::{Flat, Float};
use crate::Op;
use crate::load::Load;
use crate::ops::index::packed::{self, Join, Packed, Table};
use crate::ops::linear::rows::{ColumnSlice, KChunk, Quantized, QuantizedRows};
use crate::ops::normalization::adaptive::blocks::{Block, Part};
use crate::ops::normalization::adaptive::{gated_pairs, rows, table_row};
use crate::ops::vector::Zip;
use crate::schedule::algebra::{Context, Method, Quant, Transfer, is_legal_mapping};
use crate::tensor::image::{Rows, Vector};
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;

/// Add a residual multiplied by a broadcast scalar or per-channel gate.
#[derive(Default, DeviceSend, Load, Residency)]
pub struct Add;

impl<W: AxisName, R: AxisName> Op<(&Rows<W, R>, &Rows<W, R>, &Vector<W>)> for Add {
    type Output = Rows<W, R>;

    fn forward(&self, _: &mut Device, _: (&Rows<W, R>, &Rows<W, R>, &Vector<W>)) -> Self::Output {
        todo!("NPU residual addition with a broadcast per-channel gate")
    }
}

impl<D: Scalar, W: AxisName, R: AxisName>
    Op<(
        &HbmTensor<D, m![1], m![R, W]>,
        &HbmTensor<D, m![1], m![R, W]>,
        &HbmTensor<f32, m![1], m![1]>,
    )> for Add
{
    type Output = HbmTensor<D, m![1], m![R, W]>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &HbmTensor<D, m![1], m![R, W]>,
            &HbmTensor<D, m![1], m![R, W]>,
            &HbmTensor<f32, m![1], m![1]>,
        ),
    ) -> Self::Output {
        todo!("NPU residual addition with a broadcast scalar gate")
    }
}

/// `bf16(x + gate * branch)` per row, FP32 inside, the gate the table row of the row's span.
impl<'x, 'b, 'g, T: AxisName, A: AxisName, V: AxisName, W: AxisName, Chips: M>
    Op<(
        &'x packed::Rows<Packed<T, A, V>, W, Chips>,
        &'b packed::Rows<Packed<T, A, V>, W, Chips>,
        &'g Table<W, Chips>,
    )> for Add
{
    type Output = packed::Rows<Packed<T, A, V>, W, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (input, branch, gate): (
            &'x packed::Rows<Packed<T, A, V>, W, Chips>,
            &'b packed::Rows<Packed<T, A, V>, W, Chips>,
            &'g Table<W, Chips>,
        ),
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        self.forward(device, (input, branch, &mut output, gate));
        output
    }
}

/// Every span of a packed sequence with its branch added under the span's gate row: its edge
/// strips as strips, its whole blocks as blocks.
impl<T: AxisName, A: AxisName, V: AxisName, W: AxisName, X: M>
    Op<(
        &packed::Rows<Packed<T, A, V>, W, X>,
        &packed::Rows<Packed<T, A, V>, W, X>,
        &mut packed::Rows<Packed<T, A, V>, W, X>,
        &Table<W, X>,
    )> for Add
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, branch, output, gate): (
            &packed::Rows<Packed<T, A, V>, W, X>,
            &packed::Rows<Packed<T, A, V>, W, X>,
            &mut packed::Rows<Packed<T, A, V>, W, X>,
            &Table<W, X>,
        ),
    ) {
        let plan = const {
            Block::<Packed<T, A, V>>::plan(Join::spans::<T, A, V>(), Packed::<T, A, V>::STRIP)
        };
        if const { Packed::<T, A, V>::STRIP == 64 } {
            self.apply_spans::<Packed<T, A, V>, W, X, 64>(
                device, input, branch, output, gate, plan,
            );
        } else {
            self.apply_spans::<Packed<T, A, V>, W, X, 16>(
                device, input, branch, output, gate, plan,
            );
        }
    }
}

impl Add {
    pub(crate) fn dm_on<
        const U: Tu,
        D: Float,
        Chips: M,
        Cluster: M,
        Slice: M,
        InSlice: M + 'static,
    >(
        tu: &mut TuContext<U>,
        (input, branch, gate): (
            DmTensorView<'_, D, Chips, Cluster, Slice, InSlice>,
            DmTensorView<'_, D, Chips, Cluster, Slice, InSlice>,
            DmTensorView<'_, D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> DmTensor<D, Chips, Cluster, Slice, InSlice> {
        const {
            assert!(
                is_legal_mapping::<DmTensor<D, Chips, Cluster, Slice, InSlice>>(),
                "gated::Add DM input must satisfy five-level Mapping bounds"
            );
            assert!(
                InSlice::SIZE > 0 && InSlice::SIZE.is_multiple_of(8),
                "gated::Add DM input requires an eight-element-aligned InSlice"
            );
        }
        type Elem<E> = Symbol<Flat<E>>;
        // SAFETY: flattening local elements preserves cluster/slice ownership and wire order.
        let input = unsafe { input.reshape::<Chips, Cluster, Slice, m![{ Elem<InSlice> }]>() };
        let branch = unsafe { branch.reshape::<Chips, Cluster, Slice, m![{ Elem<InSlice> }]>() };
        let gate = unsafe { gate.reshape::<Chips, Cluster, Slice, m![{ Elem<InSlice> }]>() };
        let scaled_f32: DmTensor<f32, Chips, Cluster, Slice, m![{ Elem<InSlice> }]> = tu
            .begin_interleaved::<SigPair, _, _, _, _, _>(branch, gate)
            .fetch::<m![{ Elem<InSlice> } / 8, SigPair], m![{ Elem<InSlice> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Elem<InSlice> } / 8, SigPair], m![{ Elem<InSlice> } % 8]>()
            .vector_init()
            .vector_zip::<
                SigPair,
                m![{ Elem<InSlice> } / 8],
                m![{ Elem<InSlice> } / 4],
                m![{ Elem<InSlice> } % 4],
            >(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_final()
            .commit_trim::<m![{ Elem<InSlice> } % 8]>()
            .commit();
        let input_f32: DmTensor<f32, Chips, Cluster, Slice, m![{ Elem<InSlice> }]> = tu
            .begin(input)
            .fetch::<m![{ Elem<InSlice> } / 8], m![{ Elem<InSlice> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Elem<InSlice> } / 8], m![{ Elem<InSlice> } % 8]>()
            .commit_trim::<m![{ Elem<InSlice> } % 8]>()
            .commit();
        let sum = tu
            .begin_interleaved::<SigPair, _, _, _, _, _>(input_f32.view(), scaled_f32.view())
            .fetch::<m![{ Elem<InSlice> } / 8, SigPair], m![{ Elem<InSlice> } % 8]>()
            .collect::<m![{ Elem<InSlice> } / 8, SigPair], m![{ Elem<InSlice> } % 8]>()
            .vector_init()
            .vector_zip::<
                SigPair,
                m![{ Elem<InSlice> } / 8],
                m![{ Elem<InSlice> } / 4],
                m![{ Elem<InSlice> } % 4],
            >(FpBinaryOp::AddF)
            .vector_final();
        let output = D::commit_dm::<U, Chips, Cluster, Slice, Flat<InSlice>>(sum);
        // SAFETY: inverse of the local flattening above.
        unsafe { output.reshape() }
    }

    pub(crate) fn apply_spans<R: AxisName, W: AxisName, X: M, const EDGE: usize>(
        &self,
        device: &mut Device,
        input: &packed::Rows<R, W, X>,
        branch: &packed::Rows<R, W, X>,
        output: &mut packed::Rows<R, W, X>,
        gate: &Table<W, X>,
        plan: [[(usize, usize, usize); 3]; 3],
    ) {
        const { assert!(EDGE == 16 || EDGE == 64) };
        let block = Block::<R>::new();
        #[unroll]
        for span in 0..3 {
            #[unroll]
            for region in 0..3 {
                let (first, count, index) = plan[span][region];
                if count > 0 {
                    if region == 1 {
                        let gate = block.forward(&mut *device, table_row(gate, index));
                        gated_pairs(
                            device,
                            &block,
                            (input, branch, output),
                            &gate,
                            (first, count),
                            || Part::<bf16, R, W, X>::new(),
                        );
                    } else if const { EDGE == 64 } {
                        rows::Wide::<W>::new().forward(
                            &mut *device,
                            (input, branch, &mut *output, gate, (first, count, index)),
                        );
                    } else {
                        rows::Narrow::<W>::new().forward(
                            &mut *device,
                            (input, branch, &mut *output, gate, (first, count, index)),
                        );
                    }
                }
            }
        }
    }
}

impl<'x, 'b, 'g, D: Float, Chips: M, Cluster: M, Slice: M, InSlice: M + 'static>
    !Op<(
        &'x DmTensor<D, Chips, Cluster, Slice, InSlice>,
        &'b DmTensor<D, Chips, Cluster, Slice, InSlice>,
        &'g DmTensor<D, Chips, Cluster, Slice, InSlice>,
    )> for Add
{
}

impl<D: Float, Chips: M, Cluster: M, Slice: M, InSlice: M + 'static>
    !Op<(
        DmTensor<D, Chips, Cluster, Slice, InSlice>,
        DmTensor<D, Chips, Cluster, Slice, InSlice>,
        DmTensor<D, Chips, Cluster, Slice, InSlice>,
    )> for Add
{
}

impl<
    'x,
    'b,
    'g,
    D: Float,
    Chips: M,
    Cluster: M,
    Slice: M,
    InSlice: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    crate::Module<
        (
            &'x DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'b DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'g DmTensor<D, Chips, Cluster, Slice, InSlice>,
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
        (input, branch, gate): (
            &'x DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'b DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'g DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "gated::Add executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop),
                "gated::Add on DM preserves mapping and requires Transfer::Noop"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "gated::Add requires Quant::Inherit or Quant::Bf16"
            );
        }
        if const { matches!(CONTEXT, Context::Sub) } {
            Self::dm_on(&mut device.sub, (input.view(), branch.view(), gate.view()))
        } else {
            Self::dm_on(&mut device.main, (input.view(), branch.view(), gate.view()))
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
    crate::Module<
        (
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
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
        (input, branch, gate): (
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> Self::Output {
        crate::Module::forward(self, device, method, state, (&input, &branch, &gate))
    }
}

impl<
    'x,
    'b,
    'g,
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
            &'b DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'g DmTensor<D, Chips, Cluster, Slice, InSlice>,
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
            &'b DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'g DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> DmTensor<D, Chips, Cluster, Slice, InSlice> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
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
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> DmTensor<D, Chips, Cluster, Slice, InSlice> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

#[derive(Clone, Debug)]
struct DualElems<R, W>(core::marker::PhantomData<(R, W)>);

impl<R: AxisName, W: AxisName> AxisName for DualElems<R, W> {
    const NAME: Ident = Ident::new("DualElems");
    const SIZE: usize = (R::SIZE * W::SIZE) / 512;
}

axes![SigPair = 2, GateSlots4 = 4];

/// Dual-cluster fused `out * sigmoid(gate)` in FP32, rounded once to BF16.
#[derive(Clone, Copy, Default, DeviceSend, Load, Residency)]
pub struct SigmoidMul;

impl SigmoidMul {
    pub(crate) fn dm_on<
        const U: Tu,
        D: Float,
        Chips: M,
        Cluster: M,
        Slice: M,
        InSlice: M + 'static,
    >(
        tu: &mut TuContext<U>,
        (value, gate): (
            DmTensorView<'_, D, Chips, Cluster, Slice, InSlice>,
            DmTensorView<'_, D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> DmTensor<D, Chips, Cluster, Slice, InSlice> {
        const {
            assert!(
                is_legal_mapping::<DmTensor<D, Chips, Cluster, Slice, InSlice>>(),
                "SigmoidMul DM input must satisfy five-level Mapping bounds"
            );
            assert!(
                InSlice::SIZE > 0 && InSlice::SIZE.is_multiple_of(8),
                "SigmoidMul DM input requires an eight-element-aligned InSlice"
            );
        }
        type Elem<E> = Symbol<Flat<E>>;
        // SAFETY: flattening local elements preserves cluster/slice ownership and wire order.
        let value = unsafe { value.reshape::<Chips, Cluster, Slice, m![{ Elem<InSlice> }]>() };
        let gate = unsafe { gate.reshape::<Chips, Cluster, Slice, m![{ Elem<InSlice> }]>() };
        let sig_dm: DmTensor<f32, Chips, Cluster, Slice, m![{ Elem<InSlice> }]> = tu
            .begin(gate)
            .fetch::<m![{ Elem<InSlice> } / 8], m![{ Elem<InSlice> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Elem<InSlice> } / 8], m![{ Elem<InSlice> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Elem<InSlice> } / 4], m![{ Elem<InSlice> } % 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_widen_concat::<m![{ Elem<InSlice> } / 8], m![{ Elem<InSlice> } % 8]>()
            .vector_final()
            .commit_trim::<m![{ Elem<InSlice> } % 8]>()
            .commit();
        let val_f32: DmTensor<f32, Chips, Cluster, Slice, m![{ Elem<InSlice> }]> = tu
            .begin(value)
            .fetch::<m![{ Elem<InSlice> } / 8], m![{ Elem<InSlice> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Elem<InSlice> } / 8], m![{ Elem<InSlice> } % 8]>()
            .commit_trim::<m![{ Elem<InSlice> } % 8]>()
            .commit();
        let prod = tu
            .begin_interleaved::<SigPair, _, _, _, _, _>(val_f32.view(), sig_dm.view())
            .fetch::<m![{ Elem<InSlice> } / 8, SigPair], m![{ Elem<InSlice> } % 8]>()
            .collect::<m![{ Elem<InSlice> } / 8, SigPair], m![{ Elem<InSlice> } % 8]>()
            .vector_init()
            .vector_zip::<
                SigPair,
                m![{ Elem<InSlice> } / 8],
                m![{ Elem<InSlice> } / 4],
                m![{ Elem<InSlice> } % 4],
            >(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_final();
        let output = D::commit_dm::<U, Chips, Cluster, Slice, Flat<InSlice>>(prod);
        // SAFETY: inverse of the local flattening above.
        unsafe { output.reshape() }
    }
}

impl<'v, 'g, D: Float, Chips: M, Cluster: M, Slice: M, InSlice: M + 'static>
    !Op<(
        &'v DmTensor<D, Chips, Cluster, Slice, InSlice>,
        &'g DmTensor<D, Chips, Cluster, Slice, InSlice>,
    )> for SigmoidMul
{
}

impl<D: Float, Chips: M, Cluster: M, Slice: M, InSlice: M + 'static>
    !Op<(
        DmTensor<D, Chips, Cluster, Slice, InSlice>,
        DmTensor<D, Chips, Cluster, Slice, InSlice>,
    )> for SigmoidMul
{
}

impl<
    'v,
    'g,
    D: Float,
    Chips: M,
    Cluster: M,
    Slice: M,
    InSlice: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    crate::Module<
        (
            &'v DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'g DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for SigmoidMul
{
    type Output = DmTensor<D, Chips, Cluster, Slice, InSlice>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (value, gate): (
            &'v DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'g DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "SigmoidMul executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop),
                "SigmoidMul on DM preserves mapping and requires Transfer::Noop"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "SigmoidMul requires Quant::Inherit or Quant::Bf16"
            );
        }
        if const { matches!(CONTEXT, Context::Sub) } {
            Self::dm_on(&mut device.sub, (value.view(), gate.view()))
        } else {
            Self::dm_on(&mut device.main, (value.view(), gate.view()))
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
    crate::Module<
        (
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for SigmoidMul
{
    type Output = DmTensor<D, Chips, Cluster, Slice, InSlice>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        (value, gate): (
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
            DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> Self::Output {
        crate::Module::forward(self, device, method, state, (&value, &gate))
    }
}

impl<
    'v,
    'g,
    D: Float,
    Chips: M,
    Cluster: M,
    Slice: M,
    InSlice: M + 'static,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &'v DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'g DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
        PlainEnvArg,
        &mut (),
    > for SigmoidMul
{
    type Output = DmTensor<D, Chips, Cluster, Slice, InSlice>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &'v DmTensor<D, Chips, Cluster, Slice, InSlice>,
            &'g DmTensor<D, Chips, Cluster, Slice, InSlice>,
        ),
    ) -> DmTensor<D, Chips, Cluster, Slice, InSlice> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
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
    > for SigmoidMul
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
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<R: AxisName, W: AxisName, Chips: M>
    !Op<(
        &HbmTensor<bf16, Chips, m![R, W]>,
        &HbmTensor<bf16, Chips, m![R, W]>,
    )> for SigmoidMul
{
}

impl<
    R: AxisName,
    W: AxisName,
    Chips: M,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![R, W]>,
            &HbmTensor<bf16, Chips, m![R, W]>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for SigmoidMul
{
    type Output = HbmTensor<bf16, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (value, gate): (
            &HbmTensor<bf16, Chips, m![R, W]>,
            &HbmTensor<bf16, Chips, m![R, W]>,
        ),
    ) -> Self::Output {
        type E<R, W> = Symbol<DualElems<R, W>>;
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "SigmoidMul executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "SigmoidMul on HBM requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "SigmoidMul requires Quant::Inherit or Quant::Bf16"
            );
            assert!((R::SIZE * W::SIZE).is_multiple_of(512 * 8));
        }
        let mut value_dm: DmTensor<bf16, Chips, m![2], m![256], m![{ E<R, W> }]> = DmTensor::new();
        let mut gate_dm: DmTensor<bf16, Chips, m![2], m![256], m![{ E<R, W> }]> = DmTensor::new();
        // SAFETY: flattening `[R, W]` into `[2, 256, E]` preserves contiguous cell order.
        unsafe { value.view().reshape::<Chips, m![2, 256, { E<R, W> }]>() }
            .to_dm_view(&mut device.tdma, value_dm.view_mut());
        // SAFETY: flattening `[R, W]` into `[2, 256, E]` preserves contiguous cell order.
        unsafe { gate.view().reshape::<Chips, m![2, 256, { E<R, W> }]>() }
            .to_dm_view(&mut device.tdma, gate_dm.view_mut());

        let prod_dm: DmTensor<bf16, Chips, m![2], m![256], m![{ E<R, W> }]> =
            if const { matches!(CONTEXT, Context::Sub) } {
                Self::dm_on(&mut device.sub, (value_dm.view(), gate_dm.view()))
            } else if const { DualElems::<R, W>::SIZE * 4 <= 6144 } {
                let value_vrf: VrfTensor<f32, Chips, m![2], m![256], m![{ E<R, W> }]> = device
                    .sub
                    .begin(value_dm.view())
                    .fetch::<m![{ E<R, W> } / 8], m![{ E<R, W> } % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ E<R, W> } / 8], m![{ E<R, W> } % 8]>()
                    .to_vrf();
                device
                    .main
                    .begin(gate_dm.view())
                    .fetch::<m![{ E<R, W> } / 8], m![{ E<R, W> } % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ E<R, W> } / 8], m![{ E<R, W> } % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ E<R, W> } / 4], m![{ E<R, W> } % 4]>()
                    .vector_fp_unary(FpUnaryOp::Sigmoid)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &value_vrf)
                    .vector_widen_concat::<m![{ E<R, W> } / 8], m![{ E<R, W> } % 8]>()
                    .vector_final()
                    .cast::<bf16, m![{ E<R, W> } % 8 # 16]>()
                    .commit_trim::<m![{ E<R, W> } % 8]>()
                    .commit()
            } else {
                Self::dm_on(&mut device.main, (value_dm.view(), gate_dm.view()))
            };

        let mut out: HbmTensor<bf16, Chips, m![R, W]> = HbmTensor::new();
        // SAFETY: inverse of the `[2, 256, E]` flattening above.
        prod_dm.view().to_hbm_view(&mut device.tdma, unsafe {
            out.view_mut().reshape::<Chips, m![2, 256, { E<R, W> }]>()
        });
        out
    }
}

impl<R: AxisName, W: AxisName, Chips: M, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![R, W]>,
            &HbmTensor<bf16, Chips, m![R, W]>,
        ),
        PlainEnvArg,
        &mut (),
    > for SigmoidMul
{
    type Output = HbmTensor<bf16, Chips, m![R, W]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &HbmTensor<bf16, Chips, m![R, W]>,
            &HbmTensor<bf16, Chips, m![R, W]>,
        ),
    ) -> HbmTensor<bf16, Chips, m![R, W]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

#[derive(Clone, Debug)]
struct GateTotalUnits<Total, const U: usize>(core::marker::PhantomData<Total>);

impl<Total: AxisName, const U: usize> AxisName for GateTotalUnits<Total, U> {
    const NAME: Ident = Ident::new("GateTotalUnits");
    const SIZE: usize = Total::SIZE / U;
}

#[derive(Clone, Debug)]
struct GateSliceUnits<W, const U: usize>(core::marker::PhantomData<W>);

impl<W: AxisName, const U: usize> AxisName for GateSliceUnits<W, U> {
    const NAME: Ident = Ident::new("GateSliceUnits");
    const SIZE: usize = W::SIZE / U;
}

#[derive(Clone, Debug)]
struct GateUnitWidth<const U: usize>;

impl<const U: usize> AxisName for GateUnitWidth<U> {
    const NAME: Ident = Ident::new("GateUnitWidth");
    const SIZE: usize = U;
}

#[derive(Clone, Debug)]
struct GateStageRows<const P: usize>;

impl<const P: usize> AxisName for GateStageRows<P> {
    const NAME: Ident = Ident::new("GateStageRows");
    const SIZE: usize = 64 / (256 / P);
}

impl<R: AxisName, W: AxisName, Total: AxisName, Chips: M, const OFFSET: usize, const COUNT: usize>
    Op<(
        &crate::tensor::live::Small<HbmTensor<bf16, Chips, m![R, W]>>,
        &crate::tensor::live::Small<HbmTensor<bf16, Chips, m![R, Total]>>,
    )> for ColumnSlice<SigmoidMul, W, OFFSET, COUNT>
{
    type Output = crate::tensor::live::Small<HbmTensor<bf16, Chips, m![R, W]>>;

    fn forward(
        &self,
        device: &mut Device,
        (value, joint_gate): (
            &crate::tensor::live::Small<HbmTensor<bf16, Chips, m![R, W]>>,
            &crate::tensor::live::Small<HbmTensor<bf16, Chips, m![R, Total]>>,
        ),
    ) -> Self::Output {
        const UNIT: usize = 1024;
        type Tu<Total> = Symbol<GateTotalUnits<Total, UNIT>>;
        type Su<W> = Symbol<GateSliceUnits<W, UNIT>>;
        type Uw = Symbol<GateUnitWidth<UNIT>>;
        type SmallTileDm<R, Chips> =
            DmTensor<bf16, Chips, m![R / (R / 2)], m![R % (R / 2) # 64, GateSlots4], m![{ Uw }]>;
        const {
            assert!(R::SIZE < 128 && R::SIZE.is_multiple_of(2) && R::SIZE / 2 <= 64);
            assert!(Total::SIZE.is_multiple_of(UNIT));
            assert!(W::SIZE == COUNT * UNIT);
            assert!(OFFSET.is_multiple_of(UNIT));
            assert!(COUNT <= 4);
            assert!(OFFSET + W::SIZE <= Total::SIZE);
        }
        let unit_offset = OFFSET / UNIT;
        // SAFETY: `[R, W]` splits into `[R, W / UNIT, UNIT]`.
        let val_u = unsafe { value.0.view().reshape::<Chips, m![R, { Su<W> }, { Uw }]>() };
        // SAFETY: `[R, Total]` splits into `[R, Total / UNIT, UNIT]`.
        let gate_u = unsafe {
            joint_gate
                .0
                .view()
                .reshape::<Chips, m![R, { Tu<Total> }, { Uw }]>()
        };
        let (mut v_dm, mut g_dm): (SmallTileDm<R, Chips>, SmallTileDm<R, Chips>) =
            (DmTensor::new(), DmTensor::new());
        val_u.to_dm_view(
            &mut device.tdma,
            // SAFETY: first `COUNT` of `GateSlots4` match `Su<W> # 4` with identical stride.
            unsafe {
                v_dm.view_mut()
                    .slice_tile::<m![GateSlots4], COUNT, m![
                        R % (R / 2) # 64,
                        GateSlots4 = { COUNT } #{!} 4
                    ]>(0)
                    .reshape::<Chips, m![R / (R / 2)], m![
                        R % (R / 2) # 64,
                        { Su<W> } #{!} 4
                    ], m![{ Uw }]>()
            },
        );
        #[unroll]
        for u in 0..COUNT {
            gate_u
                .tile::<m![{ Tu<Total> }], 1, m![
                    R,
                    { Tu<Total> } = 1 # ({ Tu<Total> }),
                    { Uw }
                ]>(unit_offset + u)
                .to_dm_view(
                    &mut device.tdma,
                    g_dm.view_mut().slice_tile::<m![GateSlots4], 1, m![
                        R % (R / 2) # 64,
                        GateSlots4 = 1 #{!} 4
                    ]>(u),
                );
        }
        let v_vrf: VrfTensor<
            f32,
            Chips,
            m![R / (R / 2)],
            m![R % (R / 2) # 64, GateSlots4],
            m![{ Uw }],
        > = device
            .sub
            .begin(v_dm.view())
            .fetch::<m![{ Uw } / 8], m![{ Uw } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Uw } / 8], m![{ Uw } % 8]>()
            .to_vrf();
        let prod_bf16: SmallTileDm<R, Chips> = device
            .main
            .begin(g_dm.view())
            .fetch::<m![{ Uw } / 8], m![{ Uw } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Uw } / 8], m![{ Uw } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Uw } / 4], m![{ Uw } % 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &v_vrf)
            .vector_widen_concat::<m![{ Uw } / 8], m![{ Uw } % 8]>()
            .vector_final()
            .cast::<bf16, m![{ Uw } % 8 # 16]>()
            .commit_trim::<m![{ Uw } % 8]>()
            .commit();
        let mut out: HbmTensor<bf16, Chips, m![R, W]> = HbmTensor::new();
        // SAFETY: `[R, W]` splits into `[R, Su<W>, Uw]`.
        let out_u = unsafe { out.view_mut().reshape::<Chips, m![R, { Su<W> }, { Uw }]>() };
        // SAFETY: first `COUNT` of `GateSlots4` match `Su<W> # 4` with identical stride.
        unsafe {
            prod_bf16
                .view()
                .slice_tile::<m![GateSlots4], COUNT, m![
                    R % (R / 2) # 64,
                    GateSlots4 = { COUNT } # 4
                ]>(0)
                .reshape::<Chips, m![R / (R / 2)], m![
                    R % (R / 2) # 64,
                    { Su<W> } # 4
                ], m![{ Uw }]>()
        }
        .to_hbm_view(&mut device.tdma, out_u);
        crate::tensor::live::Small(out)
    }
}

impl<R: AxisName, W: AxisName, Total: AxisName, Chips: M, const OFFSET: usize, const COUNT: usize>
    Op<(
        &HbmTensor<bf16, Chips, m![R, W]>,
        &HbmTensor<bf16, Chips, m![R, Total]>,
    )> for ColumnSlice<SigmoidMul, W, OFFSET, COUNT>
{
    type Output = HbmTensor<bf16, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (value, joint_gate): (
            &HbmTensor<bf16, Chips, m![R, W]>,
            &HbmTensor<bf16, Chips, m![R, Total]>,
        ),
    ) -> Self::Output {
        const UNIT: usize = 1024;
        type Tu<Total> = Symbol<GateTotalUnits<Total, UNIT>>;
        type Su<W> = Symbol<GateSliceUnits<W, UNIT>>;
        type Uw = Symbol<GateUnitWidth<UNIT>>;
        type TileDm<R, Chips> =
            DmTensor<bf16, Chips, m![R % 128 / 64], m![R % 64, GateSlots4], m![{ Uw }]>;
        const {
            assert!(R::SIZE.is_multiple_of(128));
            assert!(Total::SIZE.is_multiple_of(UNIT));
            assert!(W::SIZE == COUNT * UNIT);
            assert!(OFFSET.is_multiple_of(UNIT));
            assert!(COUNT <= 4);
            assert!(OFFSET + W::SIZE <= Total::SIZE);
        }
        let unit_offset = OFFSET / UNIT;
        let mut out: HbmTensor<bf16, Chips, m![R, W]> = HbmTensor::new();
        let tiles = R::SIZE / 128;
        // SAFETY: `[R, W]` splits into `[R / 128, R % 128, W / UNIT, UNIT]`.
        let val_tiled = unsafe {
            value
                .view()
                .reshape::<Chips, m![R / 128, R % 128, { Su<W> }, { Uw }]>()
        };
        // SAFETY: `[R, Total]` splits into `[R / 128, R % 128, Total / UNIT, UNIT]`.
        let gate_tiled = unsafe {
            joint_gate
                .view()
                .reshape::<Chips, m![R / 128, R % 128, { Tu<Total> }, { Uw }]>()
        };
        for at in 0..tiles {
            let (mut v_dm, mut g_dm): (TileDm<R, Chips>, TileDm<R, Chips>) =
                (DmTensor::new(), DmTensor::new());
            val_tiled
                .tile::<m![R / 128], 1, m![R / 128 = 1 # (R / 128), R % 128, { Su<W> }, { Uw }]>(at)
                .to_dm_view(
                    &mut device.tdma,
                    // SAFETY: first `COUNT` of `GateSlots4` match `Su<W> # 4` with identical stride.
                    unsafe {
                        v_dm.view_mut()
                            .slice_tile::<m![GateSlots4], COUNT, m![
                                R % 64,
                                GateSlots4 = { COUNT } #{!} 4
                            ]>(0)
                            .reshape::<Chips, m![R % 128 / 64], m![
                                R % 64,
                                { Su<W> } #{!} 4
                            ], m![{ Uw }]>()
                    },
                );
            let gate_block = gate_tiled.tile::<m![R / 128], 1, m![
                R / 128 = 1 # (R / 128),
                R % 128,
                { Tu<Total> },
                { Uw }
            ]>(at);
            #[unroll]
            for u in 0..COUNT {
                gate_block
                    .tile::<m![{ Tu<Total> }], 1, m![
                        R / 128 = 1 # (R / 128),
                        R % 128,
                        { Tu<Total> } = 1 # ({ Tu<Total> }),
                        { Uw }
                    ]>(unit_offset + u)
                    .to_dm_view(
                        &mut device.tdma,
                        g_dm.view_mut()
                            .slice_tile::<m![GateSlots4], 1, m![R % 64, GateSlots4 = 1 #{!} 4]>(u),
                    );
            }
            let v_vrf: VrfTensor<f32, Chips, m![R % 128 / 64], m![R % 64, GateSlots4], m![{ Uw }]> =
                device
                    .sub
                    .begin(v_dm.view())
                    .fetch::<m![{ Uw } / 8], m![{ Uw } % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ Uw } / 8], m![{ Uw } % 8]>()
                    .to_vrf();
            let prod_bf16: TileDm<R, Chips> = device
                .main
                .begin(g_dm.view())
                .fetch::<m![{ Uw } / 8], m![{ Uw } % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Uw } / 8], m![{ Uw } % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ Uw } / 4], m![{ Uw } % 4]>()
                .vector_fp_unary(FpUnaryOp::Sigmoid)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &v_vrf)
                .vector_widen_concat::<m![{ Uw } / 8], m![{ Uw } % 8]>()
                .vector_final()
                .cast::<bf16, m![{ Uw } % 8 # 16]>()
                .commit_trim::<m![{ Uw } % 8]>()
                .commit();
            // SAFETY: `[R, W]` splits into `[R / 128, R % 128, Su<W>, Uw]`.
            let out_tiled = unsafe {
                out.view_mut()
                    .reshape::<Chips, m![R / 128, R % 128, { Su<W> }, { Uw }]>()
            };
            // SAFETY: first `COUNT` slots of `GateSlots4` match `Su<W> # 4` with identical stride.
            unsafe {
                prod_bf16
                    .view()
                    .slice_tile::<m![GateSlots4], COUNT, m![R % 64, GateSlots4 = { COUNT } # 4]>(0)
                    .reshape::<Chips, m![R % 128 / 64], m![R % 64, { Su<W> } # 4], m![{ Uw }]>()
            }
            .to_hbm_view(
                &mut device.tdma,
                out_tiled.tile::<m![R / 128], 1, m![
                    R / 128 = 1 #{!} (R / 128),
                    R % 128,
                    { Su<W> },
                    { Uw }
                ]>(at),
            );
        }
        out
    }
}

impl<
    R: AxisName,
    W: AxisName,
    Total: AxisName,
    Chips: M,
    const OFFSET: usize,
    const COUNT: usize,
    const P: usize,
>
    Op<(
        &HbmTensor<bf16, Chips, m![R, W]>,
        &HbmTensor<bf16, Chips, m![R, Total]>,
    )> for Quantized<ColumnSlice<SigmoidMul, W, OFFSET, COUNT>, P>
{
    type Output = QuantizedRows<R, W, P, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (value, joint_gate): (
            &HbmTensor<bf16, Chips, m![R, W]>,
            &HbmTensor<bf16, Chips, m![R, Total]>,
        ),
    ) -> Self::Output {
        const UNIT: usize = 1024;
        type Tu<Total> = Symbol<GateTotalUnits<Total, UNIT>>;
        type Su<W> = Symbol<GateSliceUnits<W, UNIT>>;
        type Uw = Symbol<GateUnitWidth<UNIT>>;
        type Kc<W, const P: usize> = Symbol<KChunk<W, P>>;
        type Sr<const P: usize> = Symbol<GateStageRows<P>>;
        type TileDm<R, Chips> =
            DmTensor<bf16, Chips, m![R % 128 / 64], m![R % 64, GateSlots4], m![{ Uw }]>;
        type StagedDm<D, R, W, const P: usize, Chips> = DmTensor<
            D,
            Chips,
            m![R % 128 / 64],
            m![R % 64 / ({ Sr<P> }), W / ({ Kc<W, P> })],
            m![R % ({ Sr<P> }), W % ({ Kc<W, P> })],
        >;
        type PackedScales<R, Chips> =
            DmTensor<f32, Chips, m![R % 128 / 64], m![R % 64 / 8 # 256], m![R % 8]>;

        const {
            assert!(R::SIZE.is_multiple_of(128));
            assert!(Total::SIZE.is_multiple_of(UNIT));
            assert!(W::SIZE == COUNT * UNIT);
            assert!(OFFSET.is_multiple_of(UNIT));
            assert!(COUNT <= 4);
            assert!(OFFSET + W::SIZE <= Total::SIZE);
            assert!(W::SIZE.is_multiple_of(P));
            assert!(256usize.is_multiple_of(P));
            assert!(GateStageRows::<P>::SIZE == 8);
            assert!(KChunk::<W, P>::SIZE.is_multiple_of(8));
        }

        let tiles = R::SIZE / 128;
        let unit_offset = OFFSET / UNIT;
        // SAFETY: `[R, W]` splits into `[R / 128, R % 128, W / UNIT, UNIT]`.
        let val_tiled = unsafe {
            value
                .view()
                .reshape::<Chips, m![R / 128, R % 128, { Su<W> }, { Uw }]>()
        };
        // SAFETY: `[R, Total]` splits into `[R / 128, R % 128, Total / UNIT, UNIT]`.
        let gate_tiled = unsafe {
            joint_gate
                .view()
                .reshape::<Chips, m![R / 128, R % 128, { Tu<Total> }, { Uw }]>()
        };

        let mut codes: HbmTensor<
            f8e4m3,
            Chips,
            m![R / 128, W / ({ Kc<W, P> }), R % 128, W % ({ Kc<W, P> })],
        > = HbmTensor::new();
        let mut scales: HbmTensor<f32, Chips, m![R]> = HbmTensor::new();

        let load_pair = |device: &mut Device,
                         at: usize,
                         v_dm: &mut TileDm<R, Chips>,
                         g_dm: &mut TileDm<R, Chips>| {
            val_tiled
                .tile::<m![R / 128], 1, m![R / 128 = 1 # (R / 128), R % 128, { Su<W> }, { Uw }]>(at)
                .to_dm_view(
                    &mut device.tdma,
                    // SAFETY: first `COUNT` of `GateSlots4` match `Su<W> # 4` with identical stride.
                    unsafe {
                        v_dm.view_mut()
                            .slice_tile::<m![GateSlots4], COUNT, m![
                                R % 64,
                                GateSlots4 = { COUNT } #{!} 4
                            ]>(0)
                            .reshape::<Chips, m![R % 128 / 64], m![
                                R % 64,
                                { Su<W> } #{!} 4
                            ], m![{ Uw }]>()
                    },
                );
            let gate_block = gate_tiled.tile::<m![R / 128], 1, m![
                R / 128 = 1 # (R / 128),
                R % 128,
                { Tu<Total> },
                { Uw }
            ]>(at);
            #[unroll]
            for u in 0..COUNT {
                gate_block
                    .tile::<m![{ Tu<Total> }], 1, m![
                        R / 128 = 1 # (R / 128),
                        R % 128,
                        { Tu<Total> } = 1 # ({ Tu<Total> }),
                        { Uw }
                    ]>(unit_offset + u)
                    .to_dm_view(
                        &mut device.tdma,
                        g_dm.view_mut()
                            .slice_tile::<m![GateSlots4], 1, m![R % 64, GateSlots4 = 1 #{!} 4]>(u),
                    );
            }
        };

        let run_tile = |device: &mut Device,
                        v_dm: &TileDm<R, Chips>,
                        g_dm: &TileDm<R, Chips>,
                        staged_f8: &mut StagedDm<f8e4m3, R, W, P, Chips>,
                        packed_scales: &mut PackedScales<R, Chips>| {
            let v_vrf: VrfTensor<f32, Chips, m![R % 128 / 64], m![R % 64, GateSlots4], m![{ Uw }]> =
                device
                    .sub
                    .begin(v_dm.view())
                    .fetch::<m![{ Uw } / 8], m![{ Uw } % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![{ Uw } / 8], m![{ Uw } % 8]>()
                    .to_vrf();
            let prod_f32: DmTensor<
                f32,
                Chips,
                m![R % 128 / 64],
                m![R % 64, GateSlots4],
                m![{ Uw }],
            > = device
                .main
                .begin(g_dm.view())
                .fetch::<m![{ Uw } / 8], m![{ Uw } % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Uw } / 8], m![{ Uw } % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ Uw } / 4], m![{ Uw } % 4]>()
                .vector_fp_unary(FpUnaryOp::Sigmoid)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &v_vrf)
                .vector_widen_concat::<m![{ Uw } / 8], m![{ Uw } % 8]>()
                .vector_final()
                .commit_trim::<m![{ Uw } % 8]>()
                .commit();
            let mut local_max: DmTensor<
                f32,
                Chips,
                m![R % 128 / 64],
                m![R % 64, GateSlots4],
                m![1 # 8],
            > = device
                .main
                .begin(prod_f32.view())
                .fetch::<m![{ Uw } / 8], m![{ Uw } % 8]>()
                .collect::<m![{ Uw } / 8], m![{ Uw } % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
                .vector_narrow_split::<m![{ Uw } / 4], m![{ Uw } % 4]>()
                .vector_intra_slice_reduce::<GateUnitWidth<UNIT>, m![1], m![1 # 4]>(
                    IntraSliceReduceOpF32::Max,
                )
                .vector_fp_div(448.0_f32)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            if const { COUNT < 4 } {
                let mut slot0: DmTensor<
                    f32,
                    Chips,
                    m![R % 128 / 64],
                    m![R % 64, GateSlots4 = 1 # 4],
                    m![1 # 8],
                > = DmTensor::new();
                local_max
                    .view()
                    .slice_tile::<m![GateSlots4], 1, m![R % 64, GateSlots4 = 1 # 4]>(0)
                    .to_dm_view(&mut device.tdma, slot0.view_mut());
                slot0.view().to_dm_view(
                    &mut device.tdma,
                    local_max
                        .view_mut()
                        .slice_tile::<m![GateSlots4], 1, m![R % 64, GateSlots4 = 1 #{!} 4]>(3),
                );
            }
            let row_scale: DmTensor<
                f32,
                Chips,
                m![R % 128 / 64],
                m![R % 64, GateSlots4],
                m![1 # 8],
            > = device
                .main
                .begin(local_max.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_inter_slice_reduce::<m![R % 64, GateSlots4], m![1]>(
                    InterSliceReduceOpF32::Max,
                )
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let scale_vrf: VrfTensor<
                f32,
                Chips,
                m![R % 128 / 64],
                m![R % 64, GateSlots4],
                m![1 # 8],
            > = device
                .sub
                .begin(row_scale.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let prod_f8: DmTensor<
                f8e4m3,
                Chips,
                m![R % 128 / 64],
                m![R % 64, GateSlots4],
                m![{ Uw }],
            > = device
                .main
                .begin(prod_f32.view())
                .fetch::<m![{ Uw } / 8], m![{ Uw } % 8]>()
                .collect::<m![{ Uw } / 8], m![{ Uw } % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ Uw } / 4], m![{ Uw } % 4]>()
                .vector_fp_div(&scale_vrf)
                .vector_widen_concat::<m![{ Uw } / 8], m![{ Uw } % 8]>()
                .vector_final()
                .cast::<f8e4m3, m![{ Uw } % 8 # 32]>()
                .commit_trim::<m![{ Uw } % 8]>()
                .commit();
            // SAFETY: first `COUNT` slots of `GateSlots4` hold all `W = COUNT * Uw` quantized bytes.
            unsafe {
                prod_f8
                    .view()
                    .slice_tile::<m![GateSlots4], COUNT, m![R % 64, GateSlots4 = { COUNT } # 4]>(0)
                    .reshape::<Chips, m![R % 128 / 64], m![
                        R % 64,
                        W / ({ Uw }) # 4
                    ], m![W % ({ Uw })]>()
            }
            .to_dm_view(&mut device.tdma, staged_f8.view_mut());
            let mut gathered: DmTensor<
                f32,
                Chips,
                m![R % 128 / 64],
                m![R % 64 / 8 # 256],
                m![R % 8, 1 # 8],
            > = DmTensor::new();
            row_scale
                .view()
                .slice_tile::<m![GateSlots4], 1, m![R % 64, GateSlots4 = 1 # 4]>(0)
                .to_dm_view(&mut device.tdma, gathered.view_mut());
            device
                .main
                .begin(gathered.view())
                .fetch::<m![R % 8], m![1 # 8]>()
                .collect::<m![R % 8], m![1 # 8]>()
                .transpose::<m![R % 8 / 2], m![R % 2 # 8]>()
                .commit_trim::<m![R % 2]>()
                .commit_view(packed_scales.view_mut());
        };

        let mut store_tile = |device: &mut Device,
                              staged_f8: &StagedDm<f8e4m3, R, W, P, Chips>,
                              packed_scales: &PackedScales<R, Chips>,
                              at: usize| {
            staged_f8.view().to_hbm_view(
                &mut device.tdma,
                codes.view_mut().tile::<m![R / 128], 1, m![
                    R / 128 = 1 #{!} (R / 128),
                    W / ({ Kc<W, P> }),
                    R % 128,
                    W % ({ Kc<W, P> })
                ]>(at),
            );
            packed_scales.view().to_hbm_view(
                &mut device.tdma,
                scales
                    .view_mut()
                    .tile::<m![R / 128], 1, m![R / 128 = 1 #{!} (R / 128), R % 128]>(at),
            );
        };

        for at in 0..tiles {
            let (mut v_dm, mut g_dm): (TileDm<R, Chips>, TileDm<R, Chips>) =
                (DmTensor::new(), DmTensor::new());
            let mut f8_dm: StagedDm<f8e4m3, R, W, P, Chips> = DmTensor::new();
            let mut sc_dm: PackedScales<R, Chips> = DmTensor::new();
            load_pair(device, at, &mut v_dm, &mut g_dm);
            run_tile(device, &v_dm, &g_dm, &mut f8_dm, &mut sc_dm);
            store_tile(device, &f8_dm, &sc_dm, at);
        }
        QuantizedRows { codes, scales }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::index::packed::Group;
    use crate::ops::normalization::tests::random;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    struct Fixture;

    axes![Text = 64, Audio = 64, Video = 128, Hidden = 5376];

    impl Fixture {
        async fn span_rows_gate<T: AxisName, A: AxisName, V: AxisName>() {
            let _lease = DEVICE.lock().await;
            type Sequence<T, A, V> = Packed<T, A, V>;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let width = Hidden::SIZE;
            let inputs = random(Sequence::<T, A, V>::SIZE * width, 0x2545_f491_4f6c_dd1d);
            let branches = random(Sequence::<T, A, V>::SIZE * width, 0x0123_4567_89ab_cdef);
            let gates = random(Group::SIZE * width, 0x7f4a_7c15_9e37_79b9);
            let rows = async |device: &mut Device, values: &[bf16]| {
                HostTensor::<bf16, m![{ Symbol<Sequence<T, A, V>> }, Hidden]>::from_vec(
                    values.to_vec(),
                )
                .to_hbm::<m![1], m![{ Symbol<Sequence<T, A, V>> }, Hidden]>(&mut device.pdma)
                .await
                .unwrap()
            };
            let (input, branch) = (
                rows(&mut device, &inputs).await,
                rows(&mut device, &branches).await,
            );
            let gate = HostTensor::<bf16, m![Group, Hidden]>::from_vec(gates.clone())
                .to_hbm::<m![1], m![Group, Hidden]>(&mut device.pdma)
                .await
                .unwrap();
            let output = launch(gated_rows, (&mut device, &input, &branch, &gate))
                .await
                .unwrap()
                .to_host::<m![{ Symbol<Sequence<T, A, V>> }, Hidden]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (index, got) in output.iter().enumerate() {
                let (row, column) = (index / width, index % width);
                let table = match row {
                    row if row < T::SIZE => 1,
                    row if row < T::SIZE + A::SIZE => 5,
                    _ => 0,
                };
                let expected = f64::from(inputs[index].to_f32())
                    + f64::from(gates[table * width + column].to_f32())
                        * f64::from(branches[index].to_f32());
                let got = f64::from(got.to_f32());
                assert!(
                    (got - expected).abs() <= expected.abs() / 256.0 + 1e-4,
                    "row {row} column {column}: {got} vs {expected}"
                );
            }
        }
    }

    axes![
        TextEnvelope = 128,
        AudioEnvelope = 448,
        ShortVideo = 384,
        LongVideo = 960,
        MidVideo = 704
    ];

    #[device(chip = 1)]
    fn gated_rows<T: AxisName, A: AxisName, V: AxisName>(
        device: &mut Device,
        input: &packed::Rows<Packed<T, A, V>, Hidden>,
        branch: &packed::Rows<Packed<T, A, V>, Hidden>,
        gate: &Table<Hidden>,
    ) -> packed::Rows<Packed<T, A, V>, Hidden> {
        Add.forward(device, (input, branch, gate))
    }
    /// Every row adds its branch times its span's gate row, as the FP64 sum rounded once, over
    /// spans of strips only and of strips and whole blocks.
    #[tokio::test(flavor = "current_thread")]
    async fn spans_gate_their_branch() {
        Fixture::span_rows_gate::<Text, Audio, ShortVideo>().await;
        Fixture::span_rows_gate::<TextEnvelope, AudioEnvelope, LongVideo>().await;
        Fixture::span_rows_gate::<TextEnvelope, AudioEnvelope, MidVideo>().await;
    }

    /// `gated::Add` and `SigmoidMul` honor `Method<{ Context::Main|Sub }>` on DM and HBM inputs.
    #[test]
    fn gated_leaves_honor_method_main_and_sub() {
        axes![Chip = 1, Cl = 2, Sl = 16, Elem = 64, Rows = 64, Width = 64];
        type Dm = DmTensor<bf16, m![Chip], m![Cl], m![Sl], m![Elem]>;
        type Hbm = HbmTensor<bf16, m![Chip], m![Rows, Width]>;
        type MainNoop = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>;
        type SubInherit = Method<{ Context::Sub }, { Transfer::Noop }, { Quant::Inherit }>;
        type SubTdma = Method<{ Context::Sub }, { Transfer::Tdma }, { Quant::Bf16 }>;

        let _witness: fn(&mut Device, &Dm, &Dm, &Dm, &Hbm, &Hbm) -> (Dm, Dm, Hbm) =
            |device, x, b, g, hx, hg| {
                let added = crate::Module::forward(
                    &Add,
                    &mut *device,
                    SubInherit::default(),
                    &mut (),
                    (x, b, g),
                );
                let sig_dm = crate::Module::forward(
                    &SigmoidMul,
                    &mut *device,
                    MainNoop::default(),
                    &mut (),
                    (x, g),
                );
                let sig_hbm = crate::Module::forward(
                    &SigmoidMul,
                    &mut *device,
                    SubTdma::default(),
                    &mut (),
                    (hx, hg),
                );
                let _plain = crate::Module::forward(&Add, device, (), &mut (), (x, b, g));
                (added, sig_dm, sig_hbm)
            };
        let _ = _witness;
    }
}
