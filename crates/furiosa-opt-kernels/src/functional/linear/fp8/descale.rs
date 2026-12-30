//! The scales that a contraction of FP8 codes leaves to a pass of its own.

use crate::primitives::hardware::layout::SizeOf;

use furiosa_opt_std::prelude::*;

use crate::primitives::hardware::ve::{Packets, Turned};
use crate::primitives::{Map, map};

/// A slice's sums, of `Lane` rows in each of `RowGroups`.
type Sums<X, C, S, Out, RowGroups, Lane> = DmTensor<f32, X, C, S, Pair<Out, Pair<RowGroups, Lane>>>;

/// Sums of codes as values, each times its row's and its output's scale, in place `slot`.
pub(crate) fn descale_part<
    X,
    C,
    S,
    ScaleC,
    ScaleS,
    RowScale,
    OutScale,
    Out,
    RowGroups,
    Lane,
    Slots,
    Elem,
>(
    device: &mut Device,
    mut dst: DmTensor<bf16, X, C, S, Pair<Slots, Elem>>,
    slot: usize,
    (sums, rows, outputs): (
        &Sums<X, C, S, Out, RowGroups, Lane>,
        &VrfTensor<f32, X, ScaleC, ScaleS, RowScale>,
        &VrfTensor<f32, X, ScaleC, ScaleS, OutScale>,
    ),
) -> DmTensor<bf16, X, C, S, Pair<Slots, Elem>>
where
    X: M,
    C: M,
    S: M,
    ScaleC: M,
    ScaleS: M,
    RowScale: M,
    OutScale: M,
    Out: M + 'static,
    RowGroups: M + 'static,
    Lane: M + 'static,
    Slots: M + 'static,
    Elem: M + 'static,
{
    const {
        assert!(
            C::SIZE == ScaleC::SIZE && S::SIZE == ScaleS::SIZE,
            "sums and their scales lie on the same slices"
        );
    }
    // SAFETY: as many clusters and slices, under the names the scales have.
    let (sums, places) = (
        unsafe { (sums.view()).reshape::<X, ScaleC, ScaleS, Pair<Out, Pair<RowGroups, Lane>>>() },
        unsafe { (dst.view_mut()).reshape::<X, ScaleC, ScaleS, Pair<Slots, Elem>>() },
    );
    let place = places.tile::<Slots, 1, m![1 #{!} ({ Symbol<SizeOf<Slots>> }), { Elem }]>(slot);
    map(
        device,
        Map::<
            DmTensor<bf16, X, ScaleC, ScaleS, m![1]>,
            Packets<
                m![{ Out }, { RowGroups }],
                Lane,
                Turned<m![{ Out } / 4, { RowGroups }, { Lane }], m![{ Out } % 4]>,
            >,
            { Tu::Sub },
        >::on(|x| x.narrow().mul(outputs).mul1(rows).widen()),
        (sums, place),
    );
    dst
}

/// Sums of codes as values, each times its row's and its output's scale, in place `slot`.
pub(crate) fn descale<X, C, S, ScaleC, ScaleS, RowScale, OutScale, Out, RowGroups, Lane, Elem>(
    device: &mut Device,
    scaled: (
        &Sums<X, C, S, Out, RowGroups, Lane>,
        &VrfTensor<f32, X, ScaleC, ScaleS, RowScale>,
        &VrfTensor<f32, X, ScaleC, ScaleS, OutScale>,
    ),
) -> DmTensor<bf16, X, C, S, Elem>
where
    X: M,
    C: M,
    S: M,
    ScaleC: M,
    ScaleS: M,
    RowScale: M,
    OutScale: M,
    Out: M + 'static,
    RowGroups: M + 'static,
    Lane: M + 'static,
    Elem: M + 'static,
{
    type Slot<X, C, S, E> = DmTensor<bf16, X, C, S, Pair<m![1], E>>;
    let values: Slot<X, C, S, Elem> = descale_part(device, Slot::<X, C, S, Elem>::new(), 0, scaled);
    // SAFETY: one slot is the whole.
    unsafe { values.reshape() }
}
