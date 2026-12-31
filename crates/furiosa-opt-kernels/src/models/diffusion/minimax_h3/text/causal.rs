//! Causal grouped-query attention over prompt panels.

use crate::Module;
use crate::functional::attention::full::paged::chunks::Cache as Panel;
use crate::functional::attention::gqa::causal::{CausalShards, DiagonalMask, KvRows, QueryRows};
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Scaled dot-product attention for post-normalization, post-rotary Q/K and projected V.
/// Each panel uses `attend_precise` with FP32 logits, softmax statistics, and partial sums.
#[derive(DeviceSend, Transfer)]
pub struct Causal<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
>(pub PhantomData<fn() -> (Placement, Query, LocalKv, Groups, Head)>);

impl<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> Clone for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> Copy for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
}

impl<
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> Default for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// All operands must share the same prefix block count; `query` supplies it.
impl<
    'a,
    'm,
    Placement: M,
    Query: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
>
    Module<(
        &'a Live<QueryRows<Placement, Query, LocalKv, Groups, Head>, Query, Panel>,
        &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
        &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
        &'m DiagonalMask<Placement, Query>,
    )> for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    type Output = Live<QueryRows<Placement, Query, LocalKv, Groups, Head>, Query, Panel>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, mask): (
            &'a Live<QueryRows<Placement, Query, LocalKv, Groups, Head>, Query, Panel>,
            &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
            &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
            &'m DiagonalMask<Placement, Query>,
        ),
    ) -> Self::Output {
        query.with(
            CausalShards::<Placement, Query, LocalKv, Groups, Head, SCALE>::attend(
                device,
                query.value().view(),
                key.value(),
                value.value(),
                mask,
                &query.with(()),
            ),
        )
    }
}

/// All operands must share the same prefix block count; `query` supplies it.
impl<
    'a,
    'm,
    Placement: M,
    Query: AxisName,
    QHeads: AxisName,
    LocalKv: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
>
    Module<(
        &'a Live<HbmTensor<bf16, Placement, m![Query, QHeads, Head]>, Query, Panel>,
        &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
        &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
        &'m DiagonalMask<Placement, Query>,
    )> for Causal<Placement, Query, LocalKv, Groups, Head, SCALE>
{
    type Output = Live<HbmTensor<bf16, Placement, m![Query, QHeads, Head]>, Query, Panel>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, mask): (
            &'a Live<HbmTensor<bf16, Placement, m![Query, QHeads, Head]>, Query, Panel>,
            &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
            &'a Live<KvRows<Placement, Query, LocalKv, Head>, Query, Panel>,
            &'m DiagonalMask<Placement, Query>,
        ),
    ) -> Self::Output {
        const { assert!(QHeads::SIZE == LocalKv::SIZE * Groups::SIZE) };
        let grouped = query
            .value()
            .view()
            .relabel::<Placement, m![Query, LocalKv, Groups, Head]>();
        let attended = CausalShards::<Placement, Query, LocalKv, Groups, Head, SCALE>::attend(
            device,
            grouped,
            key.value(),
            value.value(),
            mask,
            &query.with(()),
        );
        query.with(attended.relabel())
    }
}
