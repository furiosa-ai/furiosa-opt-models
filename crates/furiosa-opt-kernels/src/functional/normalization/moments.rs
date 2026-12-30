//! The moments of a norm: a sum of squares and its inverse root.

use furiosa_opt_std::prelude::*;

use crate::functional::activation::elementwise::Flat;
use crate::primitives::hardware::layout::same_mapping;
use crate::primitives::hardware::ve::Packets;
use crate::primitives::reduce::{Along, Everywhere};
use crate::primitives::{Map, Reduce, map, reduce};

/// Each of `Lead`'s parts `K` of an axis.
type Parts<Lead, K> = Packets<m![{ Lead }, { K } / 8], m![{ K } % 8]>;

/// The sum of squares over axis `A` in FP32, neither divided by its width nor given an epsilon.
/// Slices of `DstS` that hold every part of the axis take the sum of all.
pub fn square_sum<
    A: AxisName,
    P: Count,
    X: M,
    C: M,
    SrcS: M + 'static,
    DstS: M + 'static,
    Lead: M,
>(
    device: &mut Device,
    input: &DmTensor<bf16, X, C, SrcS, Pair<Lead, Modulo<Symbol<A>, P>>>,
) -> DmTensor<f32, X, C, DstS, m![{ Lead }, 1 # 8]> {
    const { assert!(P::SIZE > 0 && P::SIZE.is_multiple_of(8)) };
    type Sums<X, C, S, Lead> = DmTensor<f32, X, C, S, m![{ Lead }, 1 # 8]>;
    type Order<Lead, A, P> = Parts<Lead, Modulo<Symbol<A>, P>>;
    if const { same_mapping::<SrcS, DstS>() } {
        let sums =
            reduce(
                device,
                Reduce::<
                    { ReduceOp::Sum },
                    Sums<X, C, SrcS, Lead>,
                    Along<A, Order<Lead, A, P>, Lead>,
                >::on(|x| x.narrow().square(), |sum| sum.pad()),
                input.view(),
            );
        // SAFETY: both slices are one mapping, as checked above.
        unsafe { sums.reshape() }
    } else {
        reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                Sums<X, C, DstS, Lead>,
                Along<A, Order<Lead, A, P>, Lead, m![1 # 8], Everywhere>,
            >::on(|x| x.narrow().square(), |sum| sum.pad()),
            input.view(),
        )
    }
}

/// `scale / sqrt(sum / DIVISOR + epsilon)` in FP32. Slices of `DstS` that hold every part take the
/// one that a slice of `SrcS` has.
pub fn inv_norm<
    const DIVISOR: usize,
    X: M,
    C: M,
    SrcS: M + 'static,
    DstS: M + 'static,
    E: M + 'static,
    V: M,
>(
    device: &mut Device,
    sums: &DmTensor<f32, X, C, SrcS, E>,
    scale: &VrfTensor<f32, X, C, SrcS, V>,
    epsilon: f32,
) -> DmTensor<f32, X, C, DstS, E> {
    const {
        assert!(DIVISOR > 0, "a norm has a positive divisor");
        assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
    }
    type FlatE<E> = m![{ Symbol<Flat<E>> }];
    type Eights<E> = Packets<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>;
    // SAFETY: flattening preserves slice ownership and removes tail padding.
    let flat = unsafe { sums.view().reshape::<X, C, SrcS, FlatE<E>>() };
    let inv_div = const { 1.0_f32 / (DIVISOR as f32) };
    let out: DmTensor<f32, X, C, DstS, FlatE<E>> = if const { same_mapping::<SrcS, DstS>() } {
        let same = map(
            device,
            Map::<DmTensor<f32, X, C, SrcS, FlatE<E>>, Eights<E>>::on(|x| {
                x.narrow()
                    .mul(inv_div)
                    .add(epsilon)
                    .sqrt()
                    .rdiv(scale)
                    .widen()
            }),
            flat,
        );
        // SAFETY: both slices are one mapping, as checked above.
        unsafe { same.reshape() }
    } else {
        reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                DmTensor<f32, X, C, DstS, FlatE<E>>,
                reduce::Slices<Eights<E>>,
            >::on(|x| {
                x.narrow()
                    .mul(inv_div)
                    .add(epsilon)
                    .sqrt()
                    .rdiv(scale)
                    .widen()
            }),
            flat,
        )
    };
    // SAFETY: inverse of the local flattening above.
    unsafe { out.reshape() }
}
