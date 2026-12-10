//! Generic pre-norm and post-norm residual combinator: `combine(x, post(body(pre(x))))`.

use crate::Module;
use crate::load::Load;
use crate::schedule::algebra::Context;
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Residual combinator bracketing `body` with `pre` and `post` normalizations before `combine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
#[residency(children(Pre, Body, Post, Combine))]
pub struct Sandwich<Pre, Body, Post, Combine> {
    pub pre: Pre,
    pub body: Body,
    pub post: Post,
    pub combine: Combine,
}

impl<Pre, Body, Post, Combine> Sandwich<Pre, Body, Post, Combine> {
    /// Creates a sandwich-norm residual combinator.
    pub const fn new(pre: Pre, body: Body, post: Post, combine: Combine) -> Self {
        Self {
            pre,
            body,
            post,
            combine,
        }
    }
}

/// A composition, not an op.
impl<X, Pre, Body, Post, Combine> !crate::Op<X> for Sandwich<Pre, Body, Post, Combine> {}

impl<X, A, B, C, O, S, Pre, Body, Post, Combine, Env: Copy> Module<X, Env, S>
    for Sandwich<Pre, Body, Post, Combine>
where
    Pre: for<'d, 'x> Module<&'x X, Env, &'d mut (), Output = A>,
    Body: for<'a> Module<&'a A, Env, S, Output = B>,
    Post: for<'d, 'b> Module<&'b B, Env, &'d mut (), Output = C>,
    Combine: for<'d, 'x, 'c> Module<(&'x X, &'c C), Env, &'d mut (), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, env: Env, state: S, input: X) -> O {
        let pre = self.pre.forward(&mut *device, env, &mut (), &input);
        let body = self.body.forward(&mut *device, env, state, &pre);
        let post = self.post.forward(&mut *device, env, &mut (), &body);
        self.combine.forward(device, env, &mut (), (&input, &post))
    }
}

const _: () = {
    assert!(matches!(context(Context::Main), Context::Main));
    assert!(matches!(context(Context::Sub), Context::Sub));
};

/// Validates execution context for sandwich normalization on `Main` or `Sub`.
pub const fn context(context: Context) -> Context {
    super::context(context)
}

#[cfg(test)]
mod tests {
    use super::{Sandwich, context};
    use crate::Module;
    use crate::ops::linear::Affine;
    use crate::ops::normalization::RmsNorm;
    use crate::ops::pointwise::add::Add;
    use crate::schedule::algebra::{Context, Method};
    use crate::tensor::parallel::Chip;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use std::cell::RefCell;

    axes![Rows = 512, Hidden = 1024];

    type HbmRows = HbmTensor<bf16, Chip, m![Rows, Hidden]>;
    type WeightMatrix = HbmTensor<bf16, Chip, m![Hidden, Hidden]>;
    type LinearLayer = Affine<WeightMatrix, [HbmTensor<bf16, Chip, m![Hidden]>; 0]>;
    type CatalogSandwich = Sandwich<RmsNorm<Hidden>, LinearLayer, RmsNorm<Hidden>, Add>;

    struct Scale(i32);

    impl Module<&i32, &RefCell<Vec<i32>>, &mut ()> for Scale {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            trace: &RefCell<Vec<i32>>,
            _: &mut (),
            input: &i32,
        ) -> i32 {
            trace.borrow_mut().push(self.0);
            input * self.0
        }
    }

    impl<const CTX: Context> Module<&i32, Method<CTX>, &mut ()> for Scale {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: Method<CTX>, _: &mut (), input: &i32) -> i32 {
            input * self.0
        }
    }

    struct StatefulBody(i32);

    impl Module<&i32, &RefCell<Vec<i32>>, &mut i32> for StatefulBody {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            trace: &RefCell<Vec<i32>>,
            state: &mut i32,
            input: &i32,
        ) -> i32 {
            trace.borrow_mut().push(self.0);
            *state += *input;
            input + self.0
        }
    }

    struct Plus;

    impl Module<(&i32, &i32), &RefCell<Vec<i32>>, &mut ()> for Plus {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            trace: &RefCell<Vec<i32>>,
            _: &mut (),
            (input, branch): (&i32, &i32),
        ) -> i32 {
            trace.borrow_mut().push(0);
            input + branch
        }
    }

    impl<const CTX: Context> Module<(&i32, &i32), Method<CTX>, &mut ()> for Plus {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            _: Method<CTX>,
            _: &mut (),
            (input, branch): (&i32, &i32),
        ) -> i32 {
            input + branch
        }
    }

    /// Evaluates `pre -> body(state) -> post -> combine(input, post)` in exact order.
    #[test]
    fn preserves_sandwich_order_and_threads_body_state() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let mut state = 10;
        let graph = Sandwich::new(Scale(2), StatefulBody(5), Scale(3), Plus);
        let output = graph.forward(device, trace, &mut state, 7);
        assert_eq!(output, 64);
        assert_eq!(state, 24);
        assert_eq!(*trace.borrow(), [2, 5, 3, 0]);
    }

    /// `Sandwich` composes real catalog leaves directly under `Method` env.
    #[test]
    fn sandwich_runs_directly_under_method_env() {
        let _catalog_check: fn(&mut Device, HbmRows, &CatalogSandwich) -> HbmRows =
            |device, x, block| block.forward(device, Method::<{ Context::Main }>, &mut (), x);

        let block = Sandwich::new(Scale(2), Scale(3), Scale(5), Plus);
        let out = {
            let _lease = DEVICE.blocking_lock();
            let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
            block.forward(device, Method::<{ Context::Sub }>, &mut (), 4)
        };
        assert_eq!(out, 4 + ((4 * 2) * 3) * 5);
        assert_eq!(context(Context::Main), Context::Main);
        assert_eq!(context(Context::Sub), Context::Sub);
    }

    /// Sandwich normalization rejects DMA execution contexts.
    #[test]
    #[should_panic(expected = "normalization executes on Main or Sub")]
    fn context_rejects_dma() {
        let _ = context(Context::Tdma);
    }
}
