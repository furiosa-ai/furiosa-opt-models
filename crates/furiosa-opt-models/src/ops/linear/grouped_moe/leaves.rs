//! Thin atomic grouped-MoE FFN leaf controlled by frozen [`Mapping`] and [`Method`].

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

pub use super::combine::{ExpertCombine, InFlightCombine};
use crate::load::Load;
use crate::schedule::algebra::{Context, Mapping, Method, Quant, Transfer, is_legal_mapping};
use crate::tensor::memory::residency::Residency;
use crate::{Module, Op};

const fn check_ffn<Map: Mapping>(context: Context, transfer: Transfer, quant: Quant) {
    assert!(is_legal_mapping::<Map>());
    assert!(matches!(context, Context::Main));
    assert!(matches!(transfer, Transfer::Noop | Transfer::Tdma));
    assert!(matches!(
        quant,
        Quant::Fp8 | Quant::Nvfp4 | Quant::Bf16 | Quant::Inherit
    ));
}

/// Atomic grouped expert FFN leaf parameterized by a frozen five-level [`Mapping`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
#[residency(children(Body))]
pub struct GroupedExpertFfn<Map: Mapping, Body> {
    #[load(rename = "")]
    pub body: Body,
    _map: PhantomData<fn() -> Map>,
}

impl<Map: Mapping, Body> GroupedExpertFfn<Map, Body> {
    /// Wraps an expert FFN `body` without coupling router or cross-chip combine stages.
    pub const fn new(body: Body) -> Self {
        const { assert!(is_legal_mapping::<Map>()) }
        Self {
            body,
            _map: PhantomData,
        }
    }
}

impl<Map: Mapping, Body, I> !Op<I> for GroupedExpertFfn<Map, Body> {}

impl<Map, Body, Act, Route, S, const CTX: Context, const TR: Transfer, const Q: Quant>
    Module<(Act, Route), Method<CTX, TR, Q>, S> for GroupedExpertFfn<Map, Body>
where
    Map: Mapping,
    Body: Module<(Act, Route), Method<CTX, TR, Q>, S>,
{
    type Output = Body::Output;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CTX, TR, Q>,
        state: S,
        input: (Act, Route),
    ) -> Self::Output {
        const { check_ffn::<Map>(CTX, TR, Q) }
        self.body.forward(device, method, state, input)
    }
}

impl<Map, Body, Act, Route, Live, S, const CTX: Context, const TR: Transfer, const Q: Quant>
    Module<(Act, Route, Live), Method<CTX, TR, Q>, S> for GroupedExpertFfn<Map, Body>
where
    Map: Mapping,
    Body: Module<(Act, Route, Live), Method<CTX, TR, Q>, S>,
{
    type Output = Body::Output;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CTX, TR, Q>,
        state: S,
        input: (Act, Route, Live),
    ) -> Self::Output {
        const { check_ffn::<Map>(CTX, TR, Q) }
        self.body.forward(device, method, state, input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;

    axes![Rows = 8, Width = 16, Sl = 64];

    struct StubBody;

    impl<const CTX: Context, const TR: Transfer, const Q: Quant>
        Module<(i32, i32), Method<CTX, TR, Q>, &mut ()> for StubBody
    {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            _: Method<CTX, TR, Q>,
            _: &mut (),
            (a, r): (i32, i32),
        ) -> i32 {
            a + r
        }
    }

    /// `GroupedExpertFfn` enforces its `Mapping` and `Method` contract and delegates cleanly.
    #[test]
    fn ffn_forwards_method() {
        type Map = DmTensor<bf16, m![1], m![2], m![Sl], m![Rows, Width]>;
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let leaf = GroupedExpertFfn::<Map, _>::new(StubBody);
        let out = leaf.forward(
            device,
            Method::<{ Context::Main }, { Transfer::Tdma }, { Quant::Fp8 }>,
            &mut (),
            (10, 5),
        );
        assert_eq!(out, 15);
    }
}
