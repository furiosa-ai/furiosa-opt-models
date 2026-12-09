//! Zero-overhead bridge binding concrete [`crate::Module`] leaves and boundary transfers into the
//! tagless-final [`Schedule`] algebra.

use super::algebra::{Mapping, Method, Quantization, Transfer, is_legal_convert};
use super::generated::{M_DM_ACT, M_HBM_IO, M_TRF_PROJ, MAIN_BF16, MAIN_FP8};
use super::tagless::{LeafOp, Schedule, Trace};
use crate::ops::collective::AllReduce;
use crate::tensor::parallel::{Chip, Parallel};
use crate::{Identity, Module};
use furiosa_opt_std::prelude::{AxisName, Device, HbmTensor, Ident, Pair, Symbol, axes, bf16, m};

/// Real [`Module`] bound to a scheduled name, [`Mapping`], and [`Method`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scheduled<M, const NAME: &'static str, const MAPPING: Mapping, const METHOD: Method>(
    pub M,
);

impl<M, const NAME: &'static str, const MAPPING: Mapping, const METHOD: Method>
    Scheduled<M, NAME, MAPPING, METHOD>
{
    /// Wraps `module` as a scheduled leaf operation.
    pub const fn new(module: M) -> Self {
        Self(module)
    }
}

impl<M, In, Out, const NAME: &'static str, const MAPPING: Mapping, const METHOD: Method> LeafOp<In>
    for Scheduled<M, NAME, MAPPING, METHOD>
where
    M: for<'s> Module<In, (), &'s mut (), Output = Out>,
{
    type Out = Out;
    const NAME: &'static str = NAME;
    const MAPPING: Mapping = MAPPING;
    const METHOD: Method = METHOD;

    #[inline(always)]
    fn eval(&self, device: &mut Device, input: In) -> Out {
        self.0.forward(device, (), &mut (), input)
    }
}

/// Real boundary conversion [`Module`] transferring into `TO` over `TRANSFER`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransferStep<M, const TO: Mapping, const TRANSFER: Transfer>(pub M);

impl<M, const TO: Mapping, const TRANSFER: Transfer> TransferStep<M, TO, TRANSFER> {
    /// Wraps `module` as a scheduled boundary transfer.
    pub const fn new(module: M) -> Self {
        Self(module)
    }

    /// Returns whether converting from `from` into `TO` over `TRANSFER` is legal.
    pub const fn is_legal(from: Mapping) -> bool {
        is_legal_convert(from, TO, TRANSFER)
    }
}

impl<M, In, Out, const TO: Mapping, const TRANSFER: Transfer> LeafOp<In>
    for TransferStep<M, TO, TRANSFER>
where
    M: for<'s> Module<In, (), &'s mut (), Output = Out>,
{
    type Out = Out;
    const NAME: &'static str = "convert";
    const MAPPING: Mapping = TO;
    const METHOD: Method = Method {
        engine: TRANSFER.engine(),
        quantization: Quantization::Bf16,
    };
    const TRANSFER: Option<Transfer> = Some(TRANSFER);

    #[inline(always)]
    fn eval(&self, device: &mut Device, input: In) -> Out {
        self.0.forward(device, (), &mut (), input)
    }
}

/// Tagless-final block composing concrete [`Module`] leaves and a boundary [`TransferStep`].
pub fn catalog_bridge<S, H, ResidualStep, ProjStep, ReduceStep>(
    s: &mut S,
    x: S::Val<H>,
    residual: &Scheduled<ResidualStep, "rms_residual_proj", M_DM_ACT, MAIN_BF16>,
    proj: &Scheduled<ProjStep, "out_proj", M_TRF_PROJ, MAIN_FP8>,
    reduce: &TransferStep<ReduceStep, M_HBM_IO, { Transfer::Tdma }>,
) -> S::Val<H>
where
    S: Schedule,
    ResidualStep: for<'s> Module<H, (), &'s mut (), Output = H>,
    ProjStep: for<'s> Module<H, (), &'s mut (), Output = H>,
    ReduceStep: for<'s> Module<H, (), &'s mut (), Output = H>,
{
    s.each("layers", 2, x, |s, _idx, carry| {
        let h = s.run(residual, carry);
        let h = s.run(proj, h);
        s.run(reduce, h)
    })
}

axes![Rows = 512, Hidden = 1024];

/// Reifies [`catalog_bridge`] under [`Trace`] over real `HbmTensor` types and [`AllReduce`]
/// without touching a [`Device`] or allocating device memory.
pub fn trace_catalog_bridge() -> Trace {
    type HbmRows = HbmTensor<bf16, Chip, m![Rows, Hidden]>;

    let residual = Scheduled::new(Identity);
    let proj = Scheduled::new(Identity);
    let reduce = TransferStep::new(AllReduce::<Parallel<1>>::default());
    let mut trace = Trace::new("catalog_bridge");
    let x = trace.param::<HbmRows>("x", M_HBM_IO);
    let out = catalog_bridge(&mut trace, x, &residual, &proj, &reduce);
    trace.finish(out);
    trace
}

#[cfg(test)]
mod tests {
    use super::super::algebra::{Engine, Mapping, MemoryLevel, SequenceMapping};
    use super::super::tagless::{Eval, TraceBlock, TraceParam, TraceStmt};
    use super::*;
    use crate::Identity;
    use crate::modules::residual::Residual;
    use crate::ops::collective::AllGather;
    use crate::ops::linear::Affine;
    use crate::ops::normalization::RmsNorm;
    use crate::ops::pointwise::add::Add;
    use crate::ops::pointwise::cast;
    use crate::tensor::parallel::{Part, Shard};
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;

    axes![Wide = 4096];

    type HbmRows = HbmTensor<bf16, Chip, m![Rows, Hidden]>;
    type WeightMatrix = HbmTensor<bf16, Chip, m![Hidden, Hidden]>;
    type LinearLayer = Affine<WeightMatrix, [HbmTensor<bf16, Chip, m![Hidden]>; 0]>;
    type ResidualProj = Residual<RmsNorm<Hidden>, LinearLayer, Add>;
    type DmBf16 = DmTensor<bf16, Chip, m![2], m![64], m![64]>;
    type DmFp8 = DmTensor<f8e4m3, Chip, m![2], m![64], m![64]>;
    type Tp4Chips = m![{ Symbol<Shard<4>> }];
    type Tp4Rows = HbmTensor<bf16, Tp4Chips, m![Rows, Hidden]>;
    type Tp4Shard = HbmTensor<bf16, Tp4Chips, m![{ Symbol<Part<Wide, 4>> }]>;
    type Tp4Full = HbmTensor<bf16, Tp4Chips, m![Wide]>;

    const M_DM_FP8: Mapping = Mapping {
        memory: MemoryLevel::Dm,
        chip: 1,
        cluster: 2,
        pe: 4,
        slice_factor: 64,
        sequence: SequenceMapping {
            tile_rows: 64,
            depth: 2,
        },
        sram_pages: 8,
    };

    const M_HBM_TP4: Mapping = Mapping {
        memory: MemoryLevel::Hbm,
        chip: 4,
        cluster: 2,
        pe: 4,
        slice_factor: 32,
        sequence: SequenceMapping {
            tile_rows: 64,
            depth: 1,
        },
        sram_pages: 0,
    };

    const SUB_BF16: Method = Method {
        engine: Engine::Sub,
        quantization: Quantization::Bf16,
    };

    fn dm_cast_roundtrip<S: Schedule>(s: &mut S, x: S::Val<DmBf16>) -> S::Val<DmBf16> {
        let to_fp8 = TransferStep::<_, M_DM_FP8, { Transfer::Switch }>::new(
            cast::Convert::<f8e4m3>::default(),
        );
        let to_bf16 = TransferStep::<_, M_DM_ACT, { Transfer::Switch }>::new(
            cast::Convert::<bf16>::default(),
        );
        let quant: S::Val<DmFp8> = s.run(&to_fp8, x);
        s.run(&to_bf16, quant)
    }

    fn tp4_collective_steps<S: Schedule>(
        s: &mut S,
        shard: S::Val<Tp4Shard>,
        rows: S::Val<Tp4Rows>,
    ) -> (S::Val<Tp4Full>, S::Val<Tp4Rows>) {
        let gather = TransferStep::<_, M_HBM_TP4, { Transfer::Pdma }>::new(
            AllGather::<Parallel<4>>::default(),
        );
        let reduce = TransferStep::<_, M_HBM_TP4, { Transfer::Pdma }>::new(
            AllReduce::<Parallel<4>>::default(),
        );
        (s.run(&gather, shard), s.run(&reduce, rows))
    }

    struct Mul(i32);

    impl crate::Op<i32> for Mul {
        type Output = i32;

        fn forward(&self, _: &mut Device, input: i32) -> i32 {
            input * self.0
        }
    }

    struct Bias(i32);

    impl crate::Op<i32> for Bias {
        type Output = i32;

        fn forward(&self, _: &mut Device, input: i32) -> i32 {
            input + self.0
        }
    }

    struct Shift(i32);

    impl crate::Op<i32> for Shift {
        type Output = i32;

        fn forward(&self, _: &mut Device, input: i32) -> i32 {
            input - self.0
        }
    }

    /// Real catalog `Module` compositions (`RmsNorm`, `Affine`, `Add`, `Residual`, `AllReduce`,
    /// `AllGather`, and DM `cast::Convert`) compile under `Eval` over real `HbmTensor`/`DmTensor`
    /// types and reify identically under `Trace` without touching a device.
    #[test]
    fn real_catalog_modules_compile_under_eval_and_reify_under_trace() {
        let _eval_hbm: fn(
            &mut Device,
            HbmRows,
            &Scheduled<ResidualProj, "rms_residual_proj", M_DM_ACT, MAIN_BF16>,
            &Scheduled<LinearLayer, "out_proj", M_TRF_PROJ, MAIN_FP8>,
            &TransferStep<AllReduce<Parallel<1>>, M_HBM_IO, { Transfer::Tdma }>,
        ) -> HbmRows = |device, x, residual, proj, reduce| {
            let mut eval = Eval::new(device);
            catalog_bridge(&mut eval, x, residual, proj, reduce)
        };

        let _eval_dm: fn(&mut Device, DmBf16) -> DmBf16 = |device, x| {
            let mut eval = Eval::new(device);
            dm_cast_roundtrip(&mut eval, x)
        };

        let _eval_tp4: fn(&mut Device, Tp4Shard, Tp4Rows) -> (Tp4Full, Tp4Rows) =
            |device, shard, rows| {
                let mut eval = Eval::new(device);
                tp4_collective_steps(&mut eval, shard, rows)
            };

        let mut dm_trace = Trace::new("dm_cast_roundtrip");
        let dm_in = dm_trace.param::<DmBf16>("x", M_DM_ACT);
        let dm_out = dm_cast_roundtrip(&mut dm_trace, dm_in);
        dm_trace.finish(dm_out);
        assert_eq!(
            dm_trace.block().stmts,
            vec![
                TraceStmt::Convert {
                    bind: "v0".into(),
                    arg: "x".into(),
                    from: M_DM_ACT,
                    to_mapping: M_DM_FP8,
                    transfer: Transfer::Switch,
                },
                TraceStmt::Convert {
                    bind: "v1".into(),
                    arg: "v0".into(),
                    from: M_DM_FP8,
                    to_mapping: M_DM_ACT,
                    transfer: Transfer::Switch,
                },
            ]
        );

        let mut tp4_trace = Trace::new("tp4_collective_steps");
        let shard = tp4_trace.param::<Tp4Shard>("shard", M_HBM_IO);
        let rows = tp4_trace.param::<Tp4Rows>("rows", M_HBM_IO);
        let (_gathered, reduced) = tp4_collective_steps(&mut tp4_trace, shard, rows);
        tp4_trace.finish(reduced);
        assert_eq!(tp4_trace.block().stmts.len(), 2);
        assert!(matches!(
            tp4_trace.block().stmts[0],
            TraceStmt::Convert {
                transfer: Transfer::Pdma,
                to_mapping: M_HBM_TP4,
                ..
            }
        ));
        assert!(matches!(
            tp4_trace.block().stmts[1],
            TraceStmt::Convert {
                transfer: Transfer::Pdma,
                to_mapping: M_HBM_TP4,
                ..
            }
        ));

        let bridge = trace_catalog_bridge();
        let expected = TraceBlock {
            fn_name: "catalog_bridge".into(),
            params: vec![TraceParam {
                name: "x".into(),
                mapping: M_HBM_IO,
            }],
            stmts: vec![TraceStmt::Each {
                bind: "v5".into(),
                axis: "layers".into(),
                count: 2,
                init: "x".into(),
                index_var: "i0".into(),
                carry_var: "v1".into(),
                body: TraceBlock {
                    fn_name: "layers".into(),
                    params: Vec::new(),
                    stmts: vec![
                        TraceStmt::Run {
                            bind: "v2".into(),
                            op: "rms_residual_proj".into(),
                            args: vec!["v1".into()],
                            mapping: M_DM_ACT,
                            method: MAIN_BF16,
                        },
                        TraceStmt::Run {
                            bind: "v3".into(),
                            op: "out_proj".into(),
                            args: vec!["v2".into()],
                            mapping: M_TRF_PROJ,
                            method: MAIN_FP8,
                        },
                        TraceStmt::Convert {
                            bind: "v4".into(),
                            arg: "v3".into(),
                            from: M_TRF_PROJ,
                            to_mapping: M_HBM_IO,
                            transfer: Transfer::Tdma,
                        },
                    ],
                    result: Some("v4".into()),
                },
            }],
            result: Some("v5".into()),
        };
        assert_eq!(bridge.block(), &expected);
    }

    /// `Scheduled` and `TransferStep` execute `Module::forward` under `Eval` and match `Trace`.
    #[test]
    fn scheduled_and_transfer_step_execute_module_forward_under_eval() {
        let residual = Scheduled::<_, "rms_residual_proj", M_DM_ACT, MAIN_BF16>::new(Mul(3));
        let proj = Scheduled::<_, "out_proj", M_TRF_PROJ, MAIN_FP8>::new(Bias(2));
        let reduce = TransferStep::<_, M_HBM_IO, { Transfer::Tdma }>::new(Shift(1));

        let out = {
            let _lease = DEVICE.blocking_lock();
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let mut eval = Eval::new(&mut device);
            catalog_bridge(&mut eval, 4, &residual, &proj, &reduce)
        };
        let after_first = 4 * 3 + 2 - 1;
        assert_eq!(out, after_first * 3 + 2 - 1);

        let mut trace = Trace::new("catalog_bridge");
        let x = trace.param::<i32>("x", M_HBM_IO);
        let traced = catalog_bridge(&mut trace, x, &residual, &proj, &reduce);
        trace.finish(traced);
        assert_eq!(trace.block(), trace_catalog_bridge().block());

        const {
            assert!(TransferStep::<Identity, M_HBM_IO, { Transfer::Tdma }>::is_legal(M_TRF_PROJ));
            assert!(!TransferStep::<Identity, M_HBM_IO, { Transfer::Noop }>::is_legal(M_TRF_PROJ));
        }

        let mut single = Trace::new("single_leaf");
        let v = single.param::<i32>("x", M_HBM_IO);
        let op = Scheduled::<_, "norm", M_DM_ACT, SUB_BF16>::new(Bias(1));
        let y = single.run(&op, v);
        single.finish(y);
        assert_eq!(single.block().stmts.len(), 1);
    }

    /// `TransferStep` rejects an illegal `Transfer::Noop` across differing mappings under `Trace`.
    #[test]
    #[should_panic(expected = "illegal convert")]
    fn transfer_step_rejects_illegal_noop_under_trace() {
        let mut trace = Trace::new("illegal_transfer_step");
        let x = trace.param::<i32>("x", M_TRF_PROJ);
        let bad = TransferStep::<_, M_HBM_IO, { Transfer::Noop }>::new(Identity);
        let _ = trace.run(&bad, x);
    }
}
