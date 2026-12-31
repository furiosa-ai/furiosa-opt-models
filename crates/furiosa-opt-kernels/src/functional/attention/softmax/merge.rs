//! The log-sum-exp merge: attentions over disjoint keys, each normalized over its own keys and
//! carrying its log-sum-exp `lse`, combined into the attention over all of their keys.
//!
//! - A row's summands `S` merge into `sum(e^(lse - top) o) / (sum(e^(lse - top)) + eps)`, `top`
//!   their largest `lse` and `eps` the regularizer, which keeps an empty row's divisor positive.
//! - The summand axis lies partly in a slice's time, `SliceTime`, the intra-slice reducer's part,
//!   and partly over the slices a row's group spans, the inter-slice reducer's part.
//! - A summand of log-sum-exp negative infinity has no keys and no share; its partial may be any
//!   bits, so a non-finite partial is cleared before it is weighted, as zero times NaN is NaN.

use std::marker::PhantomData;

use crate::primitives::order::{Lanes as _, Packets};
use crate::primitives::reduce::{Along, Down};
use crate::primitives::tag::{self, Guard};
use crate::primitives::{Map, Reduce, ZipWith, map, reduce, zip_with};
use crate::tensor::{prelude::*, view};

/// The tag of a stream whose first comparison failed.
const FIRST: Guard = Guard::clear(0);
/// The tag of a stream whose second comparison failed.
const SECOND: Guard = Guard::clear(1);

/// The summands `S` of each row, folded in a slice's time and then over its group's slices.
type Summands<S, SliceTime, R> =
    Along<S, Packets<m![{ R }, { SliceTime }], m![1 # 8]>, R, m![1 # 8], true>;

/// Each row `R` of partials merged over its summands `S`, their statistics agreed over a group's
/// `Agreed` slices.
pub(crate) struct LogSumExp<S, SliceTime, R, Head, Agreed>(
    PhantomData<(S, SliceTime, R, Head, Agreed)>,
);

impl<S: AxisName, SliceTime: M, R: Cells, Head: M, Agreed: Cells>
    LogSumExp<S, SliceTime, R, Head, Agreed>
{
    /// `partials` merged by their `lses` onto the `Merged` slices, each slice adding `regularizer` to
    /// its group's divisor.
    #[inline(always)]
    pub(crate) fn merge<Chip: M, Cluster: M, Slices: Cells, Merged: M, P: M, L: M, O: M>(
        device: &mut Device,
        (partials, lses): (
            DmTensorView<'_, f32, Chip, Cluster, Slices, P>,
            DmTensorView<'_, f32, Chip, Cluster, Slices, L>,
        ),
        regularizer: f32,
    ) -> DmTensor<bf16, Chip, Cluster, Merged, O> {
        let top: VrfTensor<f32, Chip, Cluster, Agreed, m![{ R }, 1 # 8]> = reduce(
            device,
            Reduce::<{ ReduceOp::Max }, VrfTensor<f32, _, _, _, _>, Summands<S, SliceTime, R>>::on(
                |x| x.first(),
                |largest| largest.pad(),
            ),
            lses.clone(),
        );
        let top: VrfTensor<f32, Chip, Cluster, Slices, m![{ R }, 1 # 8]> = view::relabel(top);
        let total: VrfTensor<f32, Chip, Cluster, Agreed, m![{ R }, 1 # 8]> = reduce(
            device,
            Reduce::<{ ReduceOp::Sum }, VrfTensor<f32, _, _, _, _>, Summands<S, SliceTime, R>>::on(
                |x| x.first().sub(tag::reg(FIRST, &top)).exp(),
                |sum| sum.pad().plus(regularizer),
            )
            .tagged([Cmp::Equal(f32::NEG_INFINITY); 4]),
            lses.clone(),
        );
        let total: VrfTensor<f32, Chip, Cluster, Slices, m![{ R }, 1 # 8]> = view::relabel(total);
        let shares: VrfTensor<f32, Chip, Cluster, Slices, m![{ SliceTime }, { R }, 1 # 8]> = map(
            device,
            Map::<VrfTensor<f32, _, _, _, _>, Packets<m![{ SliceTime }, { R }], m![1 # 8]>>::tagged(
                [Cmp::Equal(f32::NEG_INFINITY); 4],
                |x| x.first().sub(tag::reg(FIRST, &top)).exp().div(&total).pad(),
            ),
            lses,
        );
        let weighted: DmTensor<f32, Chip, Cluster, Slices, m![{ SliceTime }, { R }, { Head }]> =
            zip_with(
                device,
                ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, shares| {
                    x.compared([
                        Cmp::Less(f32::INFINITY),
                        Cmp::Greater(f32::NEG_INFINITY),
                        Cmp::False,
                        Cmp::False,
                    ])
                    .and(tag::two_imm((FIRST, 0.0f32), (SECOND, 0.0f32)))
                    .fp(|x| x.mul(shares))
                }),
                (partials, &shares),
            );
        reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                DmTensor<bf16, Chip, Cluster, Merged, O>,
                Down<
                    S,
                    Packets<m![{ R }, { Head } / 8, { SliceTime }], m![{ Head } % 8]>,
                    m![{ R }, { Head } / 8],
                    m![{ Head } % 8],
                    true,
                >,
            >::on(|x| x.fours(), |sum| sum.eights()),
            weighted.view(),
        )
    }
}
