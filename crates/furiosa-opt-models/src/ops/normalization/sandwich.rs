//! Generic pre-norm and post-norm residual combinator: `combine(x, post(body(pre(x))))`.

use crate::Module;
use crate::load::Load;
use crate::schedule::algebra::{Engine, Mapping, MemoryLevel, Method, Quantization};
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
    assert!(mapping(64, MemoryLevel::Dm).is_legal());
    assert!(mapping(64, MemoryLevel::Hbm).is_legal());
    assert!(mapping(64, MemoryLevel::Trf).is_legal());
    assert!(mapping(64, MemoryLevel::Vrf).is_legal());
    assert!(!mapping(0, MemoryLevel::Dm).is_legal());
    assert!(mapping(64, MemoryLevel::Dm).sram_pages == 2);
    assert!(mapping(64, MemoryLevel::Hbm).sram_pages == 0);
    assert!(matches!(method(Engine::Main).engine, Engine::Main));
    assert!(matches!(method(Engine::Sub).engine, Engine::Sub));
    assert!(matches!(
        method(Engine::Main).quantization,
        Quantization::Bf16
    ));
};

/// Canonical hardware mapping for sandwich normalization over `tile_rows` in `memory`.
pub const fn mapping(tile_rows: u16, memory: MemoryLevel) -> Mapping {
    super::mapping(tile_rows, memory)
}

/// Canonical execution method for sandwich normalization on `Main` or `Sub`.
pub const fn method(engine: Engine) -> Method {
    super::method(engine)
}

#[cfg(test)]
mod tests {
    use super::{Sandwich, mapping, method};
    use crate::Module;
    use crate::ops::linear::Affine;
    use crate::ops::normalization::RmsNorm;
    use crate::ops::pointwise::add::Add;
    use crate::schedule::algebra::{Engine, Mapping, MemoryLevel, Method, Quantization};
    use crate::schedule::tagless::{Eval, Schedule, Scheduled, Trace, TraceStmt};
    use crate::tensor::parallel::Chip;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use std::cell::RefCell;

    axes![Rows = 512, Hidden = 1024];

    const SANDWICH_DM: Mapping = mapping(64, MemoryLevel::Dm);
    const SANDWICH_MAIN: Method = method(Engine::Main);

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

    impl Module<&i32, (), &mut ()> for Scale {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: (), _: &mut (), input: &i32) -> i32 {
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

    impl Module<(&i32, &i32), (), &mut ()> for Plus {
        type Output = i32;

        fn forward(&self, _: &mut Device, _: (), _: &mut (), (input, branch): (&i32, &i32)) -> i32 {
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

    /// Scheduled `Sandwich` executes under `Eval`, reifies under `Trace`, and composes catalog ops.
    #[test]
    fn scheduled_sandwich_runs_under_eval_and_trace() {
        let _catalog_check: fn(
            &mut Device,
            HbmRows,
            &Scheduled<CatalogSandwich, "sandwich_block", SANDWICH_DM, SANDWICH_MAIN>,
        ) -> HbmRows = |device, x, block| {
            let mut eval = Eval::new(device);
            eval.run(block, x)
        };

        let op = Scheduled::<_, "sandwich", SANDWICH_DM, SANDWICH_MAIN>::new(Sandwich::new(
            Scale(2),
            Scale(3),
            Scale(5),
            Plus,
        ));
        let out = {
            let _lease = DEVICE.blocking_lock();
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let mut eval = Eval::new(&mut device);
            eval.run(&op, 4)
        };
        assert_eq!(out, 124);

        let mut trace = Trace::new("sandwich_step");
        let x = trace.param::<i32>("x", mapping(64, MemoryLevel::Hbm));
        let y = trace.run(&op, x);
        trace.finish(y);
        assert_eq!(
            trace.block().stmts,
            vec![TraceStmt::Run {
                bind: "v0".into(),
                op: "sandwich".into(),
                args: vec!["x".into()],
                mapping: SANDWICH_DM,
                method: SANDWICH_MAIN,
            }]
        );
    }

    /// Mapping and method enforce normalization memory-tier bounds and Main/Sub engines.
    #[test]
    fn mapping_and_method_enforce_bounds() {
        for memory in MemoryLevel::ALL {
            let valid = mapping(64, memory);
            assert!(valid.is_legal());
            assert_eq!(valid.memory, memory);
            assert_eq!(valid.sequence.tile_rows, 64);
            assert!(!mapping(0, memory).is_legal());
        }
        assert_eq!(mapping(64, MemoryLevel::Dm).sram_pages, 2);
        assert_eq!(mapping(64, MemoryLevel::Hbm).sram_pages, 0);
        assert_eq!(
            method(Engine::Main),
            Method {
                engine: Engine::Main,
                quantization: Quantization::Bf16,
            }
        );
        assert_eq!(
            method(Engine::Sub),
            Method {
                engine: Engine::Sub,
                quantization: Quantization::Bf16,
            }
        );
    }

    /// Method rejects DMA engines.
    #[test]
    #[should_panic(expected = "normalization executes on Main or Sub")]
    fn method_rejects_dma_engine() {
        let _ = method(Engine::Tdma);
    }
}
