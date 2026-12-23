//! [`DescribeOp`] reflection for pointwise, normalization, reduction, conv, recurrent, and
//! attention atomic leaves.

use furiosa_opt_std::prelude::*;

use super::reflect::{
    ComputeUnit, DescribeOp, ExecMethodSpec, OpDesc, Param, UnitTag, direct_desc,
};
use super::value::{ScalarTag, TensorDesc};
use crate::ops::attention::{Causal, ClearEmpty, ShiftExp};
use crate::ops::convolution::CausalConv1d;
use crate::ops::method::Direct;
use crate::ops::normalization::{InvNorm, SquareSum};
use crate::ops::pointwise::{Convert, Divide, Exp, Multiply, Sigmoid, Silu, Softplus, Subtract};
use crate::ops::recurrent::{Difference, Mask, Outer, StateDot};
use crate::ops::reduction::{Max, PrefixSum, Sum};

impl<Out: ScalarTag, A> DescribeOp<A> for Convert<Out> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Convert",
            params: vec![Param::Scalar { scalar: Out::TAG }],
            method: ExecMethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Silu<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Silu", Vec::new())
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Sigmoid<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Sigmoid", Vec::new())
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Exp<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Exp", Vec::new())
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Softplus<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Softplus", Vec::new())
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Multiply<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Multiply", Vec::new())
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Subtract<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Subtract", Vec::new())
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Divide<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Divide", Vec::new())
    }
}

impl<Ax: AxisName, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for SquareSum<Ax, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("SquareSum", vec![Param::axis::<Ax>()])
    }
}

impl<const DIVISOR: usize, const EPS: usize, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A>
    for InvNorm<DIVISOR, EPS, Dst, Direct<U>>
{
    fn describe(&self) -> OpDesc {
        let params = vec![Param::Int { value: DIVISOR }, Param::Int { value: EPS }];
        direct_desc::<Dst, U>("InvNorm", params)
    }
}

impl<Ax: AxisName, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Sum<Ax, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Sum", vec![Param::axis::<Ax>()])
    }
}

impl<Ax: AxisName, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Max<Ax, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Max", vec![Param::axis::<Ax>()])
    }
}

impl<Ax: AxisName, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for PrefixSum<Ax, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("PrefixSum", vec![Param::axis::<Ax>()])
    }
}

impl<Tap: AxisName, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A>
    for CausalConv1d<Tap, Dst, Direct<U>>
{
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("CausalConv1d", vec![Param::axis::<Tap>()])
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for StateDot<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("StateDot", Vec::new())
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Outer<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Outer", Vec::new())
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Difference<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Difference", Vec::new())
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Mask<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Mask", Vec::new())
    }
}

impl<const DIVISOR: usize, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A>
    for Causal<DIVISOR, Dst, Direct<U>>
{
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Causal", vec![Param::Int { value: DIVISOR }])
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for ShiftExp<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("ShiftExp", Vec::new())
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for ClearEmpty<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("ClearEmpty", Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::position::{CountProjection, IdxExpr, Range, StagedCount};
    use crate::schedule::quote::{Quote, ScheduleIr, Stmt};
    use crate::schedule::sequencer::{Row, Sequencer, ValId};

    axes![Rows = 8, Chan = 16, Tap = 4];

    /// Bounded count ranges serialize checked `StagedCount` projections cleanly across JSON.
    #[test]
    fn quotes_staged_count_projection_roundtrip() {
        type F32Buf = DmTensor<f32, m![1], m![1], m![1], m![Rows, Chan]>;
        type Bf16Buf = DmTensor<bf16, m![1], m![1], m![1], m![Rows, Chan]>;

        let mut q = Quote::new("test::staged_count", 1);
        let cnt = q.input::<StagedCount<m![Rows]>>();
        let x = q.input::<Bf16Buf>();
        let proj = CountProjection::ceil_div(0, 32);
        let range = Range::<Row>::from_count(&cnt, proj, 16);
        let out = q.fold(range, x, |s, _, acc| {
            let s1 = s.op(Silu::<F32Buf>::new(), &acc);
            let s2 = s.op(Softplus::<F32Buf>::new(), &s1);
            s.op(Convert::<bf16>::new(), &s2)
        });
        let ir = q.finish(out);
        let json = serde_json::to_string(&ir).expect("serialize");
        let parsed: ScheduleIr = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed, ir);
        let [Stmt::Fold { end, body, .. }] = ir.body.as_slice() else {
            panic!("expected Fold");
        };
        assert_eq!(
            *end,
            IdxExpr::Count {
                value: ValId(0),
                projection: proj,
                upper: 16,
                off: 0,
            }
        );
        assert_eq!(body.len(), 3);
        assert_eq!(
            Range::<Row>::bounded_count(512, ValId(0), proj, 16).len(),
            16
        );
        assert_eq!(Range::<Row>::bounded_count(65, ValId(0), proj, 16).len(), 3);
    }

    /// Atomic leaf `DescribeOp` impls preserve exact operator name and parameter ordering.
    #[test]
    fn reflects_atomic_leaf_params_in_order() {
        type F32Mat = DmTensor<f32, m![1], m![1], m![1], m![Rows, Chan]>;
        type Bf16Mat = DmTensor<bf16, m![1], m![1], m![1], m![Rows, Chan]>;
        type Stat = DmTensor<f32, m![1], m![1], m![1], m![Rows, 1 # 8]>;
        const EPS: usize = 1e-6_f32.to_bits() as usize;
        const DIV: usize = 16.0_f32.to_bits() as usize;
        let sq = <SquareSum<Chan, Stat> as DescribeOp<()>>::describe(&SquareSum::new());
        assert_eq!((sq.op, sq.params.len()), ("SquareSum", 2));
        let inv = <InvNorm<128, EPS, Stat> as DescribeOp<()>>::describe(&InvNorm::new());
        assert_eq!(inv.op, "InvNorm");
        assert_eq!(inv.params[0], Param::Int { value: 128 });
        assert_eq!(inv.params[1], Param::Int { value: EPS });
        let conv = <CausalConv1d<Tap, Bf16Mat> as DescribeOp<()>>::describe(&CausalConv1d::new());
        assert_eq!(conv.op, "CausalConv1d");
        let causal = <Causal<DIV, Bf16Mat> as DescribeOp<()>>::describe(&Causal::new());
        assert_eq!(causal.op, "Causal");
        assert_eq!(
            <ShiftExp<F32Mat> as DescribeOp<()>>::describe(&ShiftExp::new()).op,
            "ShiftExp"
        );
        let clr = <ClearEmpty<F32Mat> as DescribeOp<()>>::describe(&ClearEmpty::new());
        assert_eq!(clr.op, "ClearEmpty");
        assert_eq!(
            <StateDot<F32Mat> as DescribeOp<()>>::describe(&StateDot::new()).op,
            "StateDot"
        );
        assert_eq!(
            <Outer<F32Mat> as DescribeOp<()>>::describe(&Outer::new()).op,
            "Outer"
        );
        let diff = <Difference<F32Mat> as DescribeOp<()>>::describe(&Difference::new());
        assert_eq!(diff.op, "Difference");
        assert_eq!(
            <Mask<F32Mat> as DescribeOp<()>>::describe(&Mask::new()).op,
            "Mask"
        );
        assert_eq!(
            <Sum<Chan, Stat> as DescribeOp<()>>::describe(&Sum::new()).op,
            "Sum"
        );
        assert_eq!(
            <Max<Chan, Stat> as DescribeOp<()>>::describe(&Max::new()).op,
            "Max"
        );
        let pfx = <PrefixSum<Chan, F32Mat> as DescribeOp<()>>::describe(&PrefixSum::new());
        assert_eq!(pfx.op, "PrefixSum");
    }
}
