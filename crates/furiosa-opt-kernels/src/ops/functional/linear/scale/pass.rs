//! Scaling's tensor unit passes.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Dm, QuantLaw, ScaleRule};
use crate::Module;
use crate::ops::functional::activation::elementwise::Flat;
use crate::ops::primitives::method::TensorUnit;
use crate::ops::primitives::{Along, Dense, Everywhere, Fold, Map, Monoid, Packets};
use crate::tensor::map::{AxisFactor, ConstMapping};
use crate::tensor::quant::scaled::ScaleFormat;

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
    Unit: TensorUnit<Context = TuContext<T>>,
    F: ScaleFormat<Code = f8e4m3>,
    X: M,
    C: M,
    S: M,
    Lead: M,
    Inner: M + 'static,
    V: M,
>(
    device: &mut Device,
    input: DmTensorView<'_, bf16, X, C, S, Pair<Lead, Inner>>,
    scale: &VrfTensor<f32, X, C, S, V>,
) -> Dm<f8e4m3, X, C, S, Pair<Lead, Inner>> {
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
    Map::<Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>, Order<Lead, Inner>>::on(Unit::default(), |x| {
        let x = x.narrow();
        if const { F::RECIPROCAL } {
            x.mul(scale).widen()
        } else {
            x.div(scale).widen()
        }
    })
    .forward(device, input)
}

pub(super) fn encode_f32<
    const T: Tu,
    Unit: TensorUnit<Context = TuContext<T>>,
    X: M,
    C: M,
    S: M,
    Lead: M,
    Inner: M + 'static,
    V: M,
>(
    device: &mut Device,
    input: DmTensorView<'_, f32, X, C, S, Pair<Lead, Inner>>,
    scale: &VrfTensor<f32, X, C, S, V>,
) -> Dm<f8e4m3, X, C, S, Pair<Lead, Inner>> {
    const {
        assert!(Inner::SIZE >= 8 && Inner::SIZE.is_multiple_of(8));
    }
    Map::<
        Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>,
        Packets<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>,
    >::on(Unit::default(), |x| x.narrow().div(scale).widen())
    .forward(device, input)
}

/// Encodes rows of `Chunks * Chunk` elements chunk by chunk, so a chunk's rows end up adjacent.
pub(super) fn encode_chunks<
    const T: Tu,
    Unit: TensorUnit<Context = TuContext<T>>,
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
    Map::<
        Dm<f8e4m3, X, C, S, Pair<Chunks, Pair<Lead, Chunk>>>,
        Packets<m![{ Chunks }, { Lead }, { Chunk } / 8], m![{ Chunk } % 8]>,
    >::on(Unit::default(), |x| x.narrow().mul(scale).widen())
    .forward(device, view)
}

pub(super) fn magnitude_compact<
    const T: Tu,
    Unit: TensorUnit<Context = TuContext<T>>,
    A: AxisName,
    X: M,
    C: M,
    S: M,
    Lead: M,
    K: M,
>(
    device: &mut Device,
    input: DmTensorView<'_, bf16, X, C, S, Pair<Lead, K>>,
) -> Dm<f32, X, C, S, Lead> {
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
        assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(2));
    }
    Fold::<
        { Monoid::Max },
        Dm<f32, X, C, S, Lead>,
        Along<A, Packets<m![{ Lead }, { K } / 8], m![{ K } % 8]>, Lead, Dense>,
    >::on(
        Unit::default(),
        |x| x.abs().narrow(),
        |largest| largest.pad(),
    )
    .forward(device, input)
}

pub(super) fn scale_amax<
    const T: Tu,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: QuantLaw,
    X: M,
    C: M,
    S: M,
    E: M + 'static,
>(
    device: &mut Device,
    amax: &Dm<f32, X, C, S, E>,
) -> Dm<f32, X, C, S, E> {
    const {
        assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
    }
    type FlatE<E> = m![{ Symbol<Flat<E>> }];
    // SAFETY: flattening preserves slice ownership and contiguous element order.
    let flat = unsafe { amax.view().reshape::<X, C, S, FlatE<E>>() };
    let scaled = Map::<
        Dm<f32, X, C, S, FlatE<E>>,
        Packets<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>,
    >::on(Unit::default(), |amax| {
        let amax = amax.narrow();
        let scale = match const { F::RULE } {
            ScaleRule::MulReciprocal(recip) => amax.mul(recip).widen(),
            ScaleRule::DivMax(max) => amax.div(max).widen(),
        };
        scale.max(F::FLOOR)
    })
    .forward(device, flat);
    // SAFETY: inverse of the local flattening above.
    unsafe { scaled.reshape() }
}

pub(super) fn scale_bf16<
    const T: Tu,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: QuantLaw,
    X: M,
    C: M,
    SrcS: ConstMapping,
    DstS: ConstMapping,
    Lead: M,
    K: AxisFactor + 'static,
>(
    device: &mut Device,
    input: DmTensorView<'_, bf16, X, C, SrcS, Pair<Lead, K>>,
) -> Dm<f32, X, C, DstS, Lead> {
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
    if const { SrcS::MAP.eq(DstS::MAP) } {
        let scales = match const { F::RULE } {
            ScaleRule::MulReciprocal(recip) => Fold::<
                { Monoid::Max },
                Dm<f32, X, C, SrcS, Lead>,
                Along<K::Axis, Order<Lead, K>, Lead, Dense>,
            >::on(
                Unit::default(),
                |x| x.abs().narrow().mul(recip),
                |largest| largest.pad().max(F::FLOOR),
            )
            .forward(device, input),
            ScaleRule::DivMax(max) => Fold::<
                { Monoid::Max },
                Dm<f32, X, C, SrcS, Lead>,
                Along<K::Axis, Order<Lead, K>, Lead, Dense>,
            >::on(
                Unit::default(),
                |x| x.abs().narrow(),
                |largest| largest.div(max).pad().max(F::FLOOR),
            )
            .forward(device, input),
        };
        // SAFETY: SrcS and DstS are verified identical above.
        unsafe { scales.reshape() }
    } else {
        match const { F::RULE } {
            ScaleRule::MulReciprocal(recip) => Fold::<
                { Monoid::Max },
                Dm<f32, X, C, DstS, Lead>,
                Along<K::Axis, Order<Lead, K>, Lead, Dense, Everywhere>,
            >::on(
                Unit::default(),
                |x| x.abs().narrow().mul(recip),
                |largest| largest.pad().max(F::FLOOR),
            )
            .forward(device, input),
            ScaleRule::DivMax(max) => Fold::<
                { Monoid::Max },
                Dm<f32, X, C, DstS, Lead>,
                Along<K::Axis, Order<Lead, K>, Lead, Dense, Everywhere>,
            >::on(
                Unit::default(),
                |x| x.abs().narrow(),
                |largest| largest.div(max).pad().max(F::FLOOR),
            )
            .forward(device, input),
        }
    }
}
