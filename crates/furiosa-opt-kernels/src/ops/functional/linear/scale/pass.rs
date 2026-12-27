//! Scaling's tensor unit passes.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Dm, QuantLaw, ScaleRule};
use crate::ops::functional::activation::elementwise::Flat;
use crate::tensor::map::{AxisFactor, ConstMapping};
use crate::tensor::quant::scaled::ScaleFormat;

/// Bitmask clearing the IEEE-754 FP32 sign bit.
pub(super) const MAGNITUDE: f32 = f32::from_bits(0x7fff_ffff);

pub(super) struct FetchWidth<E>(PhantomData<fn() -> E>);

impl<E> Clone for FetchWidth<E> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<E> core::fmt::Debug for FetchWidth<E> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str("FetchWidth")
    }
}

impl<E: M + 'static> AxisName for FetchWidth<E> {
    const NAME: Ident = Ident::new("FetchWidth");
    const SIZE: usize = if E::SIZE.is_multiple_of(16) { 16 } else { 8 };
}

pub(super) fn encode_bf16<
    const T: Tu,
    F: ScaleFormat<Code = f8e4m3>,
    X: M,
    C: M,
    S: M,
    Lead: M,
    Inner: M + 'static,
    V: M,
>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, bf16, X, C, S, Pair<Lead, Inner>>,
    scale: &VrfTensor<f32, X, C, S, V>,
) -> Dm<f8e4m3, X, C, S, Pair<Lead, Inner>> {
    const {
        assert!(Inner::SIZE >= 8 && Inner::SIZE.is_multiple_of(8));
    }
    let narrow = tu
        .begin(input)
        .fetch::<
            m![{ Lead }, { Inner } / ({ Symbol<FetchWidth<Inner>> })],
            m![{ Inner } % ({ Symbol<FetchWidth<Inner>> })],
        >()
        .fetch_cast::<f32>()
        .collect::<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Lead }, { Inner } / 4], m![{ Inner } % 4]>();
    if F::RECIPROCAL {
        narrow
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_widen_concat::<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>()
            .vector_final()
            .cast::<f8e4m3, m![{ Inner } % 8 # 32]>()
            .commit_trim::<m![{ Inner } % 8]>()
            .commit()
    } else {
        narrow
            .vector_fp_div(scale)
            .vector_widen_concat::<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>()
            .vector_final()
            .cast::<f8e4m3, m![{ Inner } % 8 # 32]>()
            .commit_trim::<m![{ Inner } % 8]>()
            .commit()
    }
}

pub(super) fn encode_f32<const T: Tu, X: M, C: M, S: M, Lead: M, Inner: M + 'static, V: M>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, f32, X, C, S, Pair<Lead, Inner>>,
    scale: &VrfTensor<f32, X, C, S, V>,
) -> Dm<f8e4m3, X, C, S, Pair<Lead, Inner>> {
    const {
        assert!(Inner::SIZE >= 8 && Inner::SIZE.is_multiple_of(8));
    }
    tu.begin(input)
        .fetch::<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>()
        .collect::<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Lead }, { Inner } / 4], m![{ Inner } % 4]>()
        .vector_fp_div(scale)
        .vector_widen_concat::<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![{ Inner } % 8 # 32]>()
        .commit_trim::<m![{ Inner } % 8]>()
        .commit()
}

/// Encodes rows of `Chunks * Chunk` elements chunk by chunk, so a chunk's rows end up adjacent.
pub(super) fn encode_chunks<
    const T: Tu,
    X: M,
    C: M,
    S: M,
    Lead: M,
    Elem: M,
    Chunks: M,
    Chunk: M + 'static,
    V: M,
>(
    tu: &mut TuContext<T>,
    input: &Dm<f32, X, C, S, Pair<Lead, Elem>>,
    scale: &VrfTensor<f32, X, C, S, V>,
) -> Dm<f8e4m3, X, C, S, Pair<Chunks, Pair<Lead, Chunk>>> {
    const {
        assert!(
            Chunks::SIZE * Chunk::SIZE == Elem::SIZE && Chunk::SIZE.is_multiple_of(8),
            "chunks must cover the elements in multiples of 8"
        );
    }
    // SAFETY: `Chunks * Chunk == Elem::SIZE` factors the innermost axis in place.
    let view = unsafe {
        input
            .view()
            .reshape::<X, C, S, m![{ Lead }, { Chunks }, { Chunk }]>()
    };
    tu.begin(view)
        .fetch::<m![{ Chunks }, { Lead }, { Chunk } / 8], m![{ Chunk } % 8]>()
        .collect::<m![{ Chunks }, { Lead }, { Chunk } / 8], m![{ Chunk } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Chunks }, { Lead }, { Chunk } / 4], m![{ Chunk } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_widen_concat::<m![{ Chunks }, { Lead }, { Chunk } / 8], m![{ Chunk } % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![{ Chunk } % 8 # 32]>()
        .commit_trim::<m![{ Chunk } % 8]>()
        .commit()
}

pub(super) fn magnitude_compact<const T: Tu, A: AxisName, X: M, C: M, S: M, Lead: M, K: M>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, bf16, X, C, S, Pair<Lead, K>>,
) -> Dm<f32, X, C, S, Lead> {
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
        assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(2));
    }
    tu.begin(input)
        .fetch::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![{ Lead }, { K } / 4], m![{ K } % 4]>()
        .vector_intra_slice_reduce::<A, Lead, m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![{ Lead } / 2], m![{ Lead } % 2 # 8]>()
        .commit_trim::<m![{ Lead } % 2]>()
        .commit()
}

pub(super) fn scale_amax<const T: Tu, F: QuantLaw, X: M, C: M, S: M, E: M + 'static>(
    tu: &mut TuContext<T>,
    amax: &Dm<f32, X, C, S, E>,
) -> Dm<f32, X, C, S, E> {
    const {
        assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
    }
    type FlatE<E> = m![{ Symbol<Flat<E>> }];
    // SAFETY: flattening preserves slice ownership and contiguous element order.
    let flat = unsafe { amax.view().reshape::<X, C, S, FlatE<E>>() };
    let narrow = tu
        .begin(flat)
        .fetch::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
        .collect::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ FlatE<E> } / 4], m![{ FlatE<E> } % 4]>();
    let scaled: Dm<f32, X, C, S, FlatE<E>> = match const { F::RULE } {
        ScaleRule::MulReciprocal(recip) => narrow
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), recip)
            .vector_widen_concat::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR)
            .vector_final()
            .commit_trim::<m![{ FlatE<E> } % 8]>()
            .commit(),
        ScaleRule::DivMax(max_val) => narrow
            .vector_fp_div(max_val)
            .vector_widen_concat::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR)
            .vector_final()
            .commit_trim::<m![{ FlatE<E> } % 8]>()
            .commit(),
    };
    // SAFETY: inverse of the local flattening above.
    unsafe { scaled.reshape() }
}

pub(super) fn scale_bf16<
    const T: Tu,
    F: QuantLaw,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    Lead: M,
    K: AxisFactor + 'static,
>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, bf16, X, C, SrcS, Pair<Lead, K>>,
) -> Dm<f32, X, C, DstS, Lead> {
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
        assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(2));
    }
    let narrow = tu
        .begin(input)
        .fetch::<
            m![{ Lead }, { K } / ({ Symbol<FetchWidth<K>> })],
            m![{ K } % ({ Symbol<FetchWidth<K>> })],
        >()
        .fetch_cast::<f32>()
        .collect::<m![{ Lead }, { K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![{ Lead }, { K } / 4], m![{ K } % 4]>();
    let reduced = match const { F::RULE } {
        ScaleRule::MulReciprocal(recip) => narrow
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), recip)
            .vector_intra_slice_reduce::<<K as AxisFactor>::Axis, Lead, m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR),
        ScaleRule::DivMax(max_val) => narrow
            .vector_intra_slice_reduce::<<K as AxisFactor>::Axis, Lead, m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_fp_div(max_val)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, F::FLOOR),
    };
    if const { SrcS::MAP.eq(DstS::MAP) } {
        let out: Dm<f32, X, C, SrcS, Lead> = reduced
            .vector_final()
            .transpose::<m![{ Lead } / 2], m![{ Lead } % 2 # 8]>()
            .commit_trim::<m![{ Lead } % 2]>()
            .commit();
        // SAFETY: SrcS and DstS are verified identical above.
        unsafe { out.reshape() }
    } else {
        reduced
            .vector_inter_slice_reduce::<DstS, Lead>(InterSliceReduceOpF32::Max)
            .vector_final()
            .transpose::<m![{ Lead } / 2], m![{ Lead } % 2 # 8]>()
            .commit_trim::<m![{ Lead } % 2]>()
            .commit()
    }
}
