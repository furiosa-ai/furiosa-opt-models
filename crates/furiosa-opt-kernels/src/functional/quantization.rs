//! FP8 codes and their FP32 scales: a row's largest magnitude, the scale that takes it to the largest
//! finite code, and the codes under it.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::functional::activation::elementwise::Flat;
use crate::functional::activation::elementwise::cast::Finite;
use crate::primitives::hardware::layout::{AxisFactor, same_mapping};
use crate::primitives::hardware::ve::{Dense, Packets};
use crate::primitives::reduce::{Along, Everywhere};
use crate::primitives::{
    Command, Contramap, Map, Reduce, Transport, ZipWith, contramap, map, reduce, zip_with,
};
use crate::tensor::quantization::{Quantization, Scaled};

pub(crate) mod nvfp4;

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

/// The least scale of a row, so that a row of zeros divides.
const FLOOR: f32 = 1.0 / (f8e4m3::LARGEST * 512.0);

struct FetchWidth<E>(PhantomData<fn() -> E>);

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

/// Each row's largest magnitude along axis `A`, in FP32.
pub(crate) fn magnitude<const T: Tu, A: AxisName, X: M, C: M, S: M, Lead: M, K: M>(
    device: &mut Device,
    input: &Dm<bf16, X, C, S, Pair<Lead, K>>,
) -> Dm<f32, X, C, S, Lead>
where
    Device: AsMut<TuContext<T>>,
{
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
        assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(2));
    }
    reduce(
        device,
        Reduce::<
            { ReduceOp::Max },
            Dm<f32, X, C, S, Lead>,
            Along<A, Packets<m![{ Lead }, { K } / 8], m![{ K } % 8]>, Lead, Dense>,
            T,
        >::on(|x| x.abs().narrow(), |largest| largest.pad()),
        input.view(),
    )
}

/// [`magnitude`] of rows whose features lie in `Parts`, each part's rows in one run.
pub(crate) fn magnitude_of_parts<
    A: AxisName,
    P: Count + 'static,
    X: M,
    C: M,
    S: M,
    Parts: M + 'static,
    Lead: M + 'static,
>(
    device: &mut Device,
    input: &Dm<bf16, X, C, S, Pair<Parts, Pair<Lead, Modulo<Symbol<A>, P>>>>,
) -> Dm<f32, X, C, S, Lead> {
    type Part<A, P> = Modulo<Symbol<A>, P>;
    const {
        assert!(Part::<A, P>::SIZE > 0 && Part::<A, P>::SIZE.is_multiple_of(8));
        assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(2));
    }
    type Order<A, P, Parts, Lead> =
        Packets<m![{ Lead }, { Parts }, { Part<A, P> } / 8], m![{ Part<A, P> } % 8]>;
    reduce(
        device,
        Reduce::<
            { ReduceOp::Max },
            Dm<f32, X, C, S, Lead>,
            Along<A, Order<A, P, Parts, Lead>, Lead, Dense>,
            { Tu::Sub },
        >::on(|x| x.abs().narrow(), |largest| largest.pad()),
        input.view(),
    )
}

/// The scale of each largest magnitude, which takes it to the largest finite code, floored.
pub(crate) fn scale_amax<const T: Tu, X: M, C: M, S: M, E: M + 'static>(
    device: &mut Device,
    amax: &Dm<f32, X, C, S, E>,
) -> Dm<f32, X, C, S, E>
where
    Device: AsMut<TuContext<T>>,
{
    const {
        assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
    }
    type FlatE<E> = m![{ Symbol<Flat<E>> }];
    // SAFETY: flattening preserves slice ownership and contiguous element order.
    let flat = unsafe { amax.view().reshape::<X, C, S, FlatE<E>>() };
    let scaled = map(device, Map::<
        Dm<f32, X, C, S, FlatE<E>>,
        Packets<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>,
        T,
    >::on(|amax| {
        amax.narrow().div(f8e4m3::LARGEST).widen().max(FLOOR)
    }), flat);
    // SAFETY: inverse of the local flattening above.
    unsafe { scaled.reshape() }
}

/// Each row's scale by its largest magnitude, reduced over the slices where `DstS` joins them.
pub(crate) fn scale_rows<
    const T: Tu,
    X: M,
    C: M,
    SrcS: M + 'static,
    DstS: M + 'static,
    Lead: M,
    K: AxisFactor + 'static,
>(
    device: &mut Device,
    input: &Dm<bf16, X, C, SrcS, Pair<Lead, K>>,
) -> Dm<f32, X, C, DstS, Lead>
where
    Device: AsMut<TuContext<T>>,
{
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
        assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(2));
    }
    type Order<Lead, K> = Packets<
        m![{ Lead }, { K } / 8],
        m![{ K } % 8],
        m![{ K } % 8],
        m![{ Lead }, { K } / ({ Symbol<FetchWidth<K>> })],
        m![{ K } % ({ Symbol<FetchWidth<K>> })],
    >;
    if const { same_mapping::<SrcS, DstS>() } {
        let scales = reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                Dm<f32, X, C, SrcS, Lead>,
                Along<K::Axis, Order<Lead, K>, Lead, Dense>,
                T,
            >::on(
                |x| x.abs().narrow(),
                |largest| largest.div(f8e4m3::LARGEST).pad().max(FLOOR),
            ),
            input.view(),
        );
        // SAFETY: SrcS and DstS are verified identical above.
        unsafe { scales.reshape() }
    } else {
        reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                Dm<f32, X, C, DstS, Lead>,
                Along<K::Axis, Order<Lead, K>, Lead, Dense, Everywhere>,
                T,
            >::on(
                |x| x.abs().narrow(),
                |largest| largest.div(f8e4m3::LARGEST).pad().max(FLOOR),
            ),
            input.view(),
        )
    }
}

/// Codes of the rows under a scale a register holds, or its reciprocal where `Q` is a tensor scale.
pub(crate) fn encode<
    const T: Tu,
    const Q: Quantization,
    X: M,
    C: M,
    S: M,
    Lead: M,
    Inner: M + 'static,
    V: M,
>(
    device: &mut Device,
    input: &Dm<bf16, X, C, S, Pair<Lead, Inner>>,
    scale: &VrfTensor<f32, X, C, S, V>,
) -> Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>
where
    Device: AsMut<TuContext<T>>,
{
    const {
        assert!(Inner::SIZE >= 8 && Inner::SIZE.is_multiple_of(8));
    }
    type Order<Lead, Inner> = Packets<
        m![{ Lead }, { Inner } / 8],
        m![{ Inner } % 8],
        m![{ Inner } % 8],
        m![{ Lead }, { Inner } / ({ Symbol<FetchWidth<Inner>> })],
        m![{ Inner } % ({ Symbol<FetchWidth<Inner>> })],
    >;
    map(
        device,
        Map::<Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>, Order<Lead, Inner>, T>::on(|x| {
            let x = x.narrow();
            if const { matches!(Q, Quantization::Fp8Tensor) } {
                x.mul(scale).widen()
            } else {
                x.div(scale).widen()
            }
        }),
        input.view(),
    )
}

/// [`encode`] under the product of two reciprocal scales.
pub(crate) fn encode_by_product<X: M, C: M, S: M, Lead: M, Inner: M + 'static, V0: M, V1: M>(
    device: &mut Device,
    input: &Dm<bf16, X, C, S, Pair<Lead, Inner>>,
    first: &VrfTensor<f32, X, C, S, V0>,
    second: &VrfTensor<f32, X, C, S, V1>,
) -> Dm<f8e4m3, X, C, S, Pair<Lead, Inner>> {
    const { assert!(Inner::SIZE >= 8 && Inner::SIZE.is_multiple_of(8)) };
    zip_with(
        device,
        ZipWith::<DmTensor<f8e4m3, _, _, _, _>>::eights(|x, (first, second)| {
            x.plain().narrow().mul(first).mul1(second).widen()
        }),
        (input.view(), (first, second)),
    )
}

/// Codes of rows of `Chunks * Chunk` elements under a reciprocal scale, chunk by chunk, so a chunk's rows end up adjacent.
pub(crate) fn encode_chunks<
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
    device: &mut Device,
    input: &Dm<f32, X, C, S, Pair<Lead, Elem>>,
    scale: &VrfTensor<f32, X, C, S, V>,
) -> Dm<f8e4m3, X, C, S, Pair<Chunks, Pair<Lead, Chunk>>>
where
    Device: AsMut<TuContext<T>>,
{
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
    map(
        device,
        Map::<
            Dm<f8e4m3, X, C, S, Pair<Chunks, Pair<Lead, Chunk>>>,
            Packets<m![{ Chunks }, { Lead }, { Chunk } / 8], m![{ Chunk } % 8]>,
            T,
        >::on(|x| x.narrow().mul(scale).widen()),
        view,
    )
}

/// Scales each row by its largest magnitude and encodes it.
#[inline]
pub(crate) fn quantize<const T: Tu, X, C, S, ScaleS, Lead, K>(
    device: &mut Device,
    rows: &Dm<bf16, X, C, S, Pair<Lead, K>>,
) -> Scaled<
    Dm<f8e4m3, X, C, S, Pair<Lead, K>>,
    Dm<f32, X, C, ScaleS, Lead>,
    { Quantization::Fp8Channel },
>
where
    Device: AsMut<TuContext<T>>,
    X: M,
    C: M,
    S: M + 'static,
    ScaleS: M + 'static,
    Lead: M,
    K: AxisFactor + 'static,
    Contramap<VrfTensor<f32, X, C, S, Lead>, { Transport::Direct(Tu::Sub) }>:
        for<'b> Command<&'b Dm<f32, X, C, ScaleS, Lead>, Output = VrfTensor<f32, X, C, S, Lead>>,
{
    let scales = scale_rows::<T, _, _, _, ScaleS, _, _>(device, rows);
    let register = contramap::<VrfTensor<f32, X, C, S, Lead>, { Transport::Direct(Tu::Sub) }, (), _>(
        device, &scales,
    );
    let codes =
        encode::<T, { Quantization::Fp8Channel }, _, _, _, _, _, _>(device, rows, &register);
    Scaled {
        codes,
        scales,
        extra: (),
    }
}
