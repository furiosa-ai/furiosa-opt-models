//! The log-sum-exp merge: attentions over disjoint keys, each normalized over its own keys and
//! carrying its log-sum-exp `lse`, combined into the attention over all of their keys.
//!
//! - A row's summands `S` merge into `sum(e^(lse - top) o) / (sum(e^(lse - top)) + eps)`, `top`
//!   their largest `lse` and `eps` the regularizer, which keeps an empty row's divisor positive.
//! - The summand axis lies partly in a slice's time, `SliceTime`, the intra-slice reducer's part,
//!   and partly over the slices a row's group spans, the inter-slice reducer's part.
//! - A summand of log-sum-exp negative infinity has no keys and no share; its partial may be any
//!   bits, so a non-finite partial is cleared before it is weighted, as zero times NaN is NaN.

use crate::Module;
use crate::ops::primitives::method::Main;
use crate::ops::primitives::{Along, Down, Everywhere, Fold, Map, Monoid, Packets, ZipWith};
use furiosa_opt_std::prelude::*;

/// The tag of a stream whose first comparison failed.
const FIRST: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
/// The tag of a stream whose second comparison failed.
const SECOND: TagGuard =
    TagGuard::matches([BitReq::Ignore, BitReq::Zero, BitReq::Ignore, BitReq::Ignore]);

/// The summands `S` of each row, folded in a slice's time and then over its group's slices.
type Summands<S, SliceTime, R> =
    Along<S, Packets<m![{ R }, { SliceTime }], m![1 # 8]>, R, m![1 # 8], Everywhere>;

/// Each row `R` of `partials` merged over its summands `S` onto the `Merged` slices, statistics
/// agreed over a group's `Agreed` slices, each slice adding `regularizer` to its group's divisor.
pub(crate) fn merge<
    S: AxisName,
    SliceTime: M,
    R: M,
    Head: M,
    Agreed: M,
    Chip: M,
    Cluster: M,
    Slices: M,
    Merged: M,
    P: M,
    L: M,
    O: M,
>(
    device: &mut Device,
    (partials, lses): (
        DmTensorView<'_, f32, Chip, Cluster, Slices, P>,
        DmTensorView<'_, f32, Chip, Cluster, Slices, L>,
    ),
    regularizer: f32,
) -> DmTensor<bf16, Chip, Cluster, Merged, O> {
    let top: VrfTensor<f32, Chip, Cluster, Agreed, m![{ R }, 1 # 8]> =
        Fold::<{ Monoid::Max }, VrfTensor<f32, _, _, _, _>, Summands<S, SliceTime, R>>::on(
            Main,
            |x| x.first(),
            |largest| largest.pad(),
        )
        .forward(device, lses.clone());
    // SAFETY: the collective gives each of a group's slices the group's largest lse.
    let top: VrfTensor<f32, Chip, Cluster, Slices, m![{ R }, 1 # 8]> = unsafe { top.reshape() };
    let total: VrfTensor<f32, Chip, Cluster, Agreed, m![{ R }, 1 # 8]> =
        Fold::<{ Monoid::Sum }, VrfTensor<f32, _, _, _, _>, Summands<S, SliceTime, R>>::tagged(
            Main,
            [Cmp::Equal(f32::NEG_INFINITY); 4],
            |x| x.first().sub(Branched::rf(FIRST, &top)).exp(),
            |sum| sum.pad().plus(regularizer),
        )
        .forward(device, lses.clone());
    // SAFETY: the collective gives each of a group's slices the group's divisor.
    let total: VrfTensor<f32, Chip, Cluster, Slices, m![{ R }, 1 # 8]> = unsafe { total.reshape() };
    let shares: VrfTensor<f32, Chip, Cluster, Slices, m![{ SliceTime }, { R }, 1 # 8]> =
        Map::<VrfTensor<f32, _, _, _, _>, Packets<m![{ SliceTime }, { R }], m![1 # 8]>>::tagged(
            Main,
            [Cmp::Equal(f32::NEG_INFINITY); 4],
            |x| {
                x.first()
                    .sub(Branched::rf(FIRST, &top))
                    .exp()
                    .div(&total)
                    .pad()
            },
        )
        .forward(device, lses);
    let weighted: DmTensor<f32, Chip, Cluster, Slices, m![{ SliceTime }, { R }, { Head }]> =
        ZipWith::<DmTensor<f32, _, _, _, _>>::eights(Main, |x, shares| {
            x.compared([
                Cmp::Less(f32::INFINITY),
                Cmp::Greater(f32::NEG_INFINITY),
                Cmp::False,
                Cmp::False,
            ])
            .and(Branched::imm(FIRST, 0.0f32).imm(SECOND, 0.0f32))
            .narrow()
            .mul(shares)
            .widen()
        })
        .forward(device, (partials, &shares));
    Fold::<
        { Monoid::Sum },
        DmTensor<bf16, Chip, Cluster, Merged, O>,
        Down<
            S,
            Packets<m![{ R }, { Head } / 8, { SliceTime }], m![{ Head } % 8]>,
            m![{ R }, { Head } / 8],
            m![{ Head } % 8],
            Everywhere,
        >,
    >::on(Main, |x| x.narrow(), |sum| sum.widen())
    .forward(device, weighted.view())
}
