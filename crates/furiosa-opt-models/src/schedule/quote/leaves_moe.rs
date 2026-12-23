//! [`DescribeOp`] reflection for routing, indexed/peer transfer, and scale atomic leaves.

use furiosa_opt_std::prelude::*;

use super::reflect::{AxisSpec, DescribeOp, ExecMethodSpec, OpDesc, Param, UnitTag, direct_desc};
use super::value::TensorDesc;
use crate::ops::index::address::Offsets;
use crate::ops::linear::{Encode, Magnitude, Scale};
use crate::ops::method::{ChipSlice, Direct, Pdma, Tdma};
use crate::ops::routing::{
    BlockCount, Exclude, Filter, Histogram, MaskActive, Owners, Rank, Slots, Winner,
};
use crate::ops::scaled::ScaleFormat;
use crate::ops::transfer::{ChipPermutation, Gather, Peer, Scatter};

fn tdma_desc<Dst: TensorDesc>(op: &'static str, mut params: Vec<Param>) -> OpDesc {
    params.push(Param::Tensor {
        tensor: Dst::describe(),
    });
    OpDesc {
        op,
        params,
        method: ExecMethodSpec::Tdma,
    }
}

impl<Ax: AxisName, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Winner<Ax, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Winner", vec![Param::axis::<Ax>()])
    }
}

impl<Ax: AxisName, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Exclude<Ax, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Exclude", vec![Param::axis::<Ax>()])
    }
}

impl<E: AxisName, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Histogram<E, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Histogram", vec![Param::axis::<E>()])
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Rank<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Rank", Vec::new())
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for MaskActive<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("MaskActive", Vec::new())
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Filter<Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Filter", Vec::new())
    }
}

impl<const B: usize, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A>
    for BlockCount<B, Dst, Direct<U>>
{
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("BlockCount", vec![Param::Int { value: B }])
    }
}

impl<const B: usize, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Slots<B, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Slots", vec![Param::Int { value: B }])
    }
}

impl<const B: usize, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Owners<B, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Owners", vec![Param::Int { value: B }])
    }
}

impl<const STRIDE: usize, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A>
    for Offsets<STRIDE, Dst, Direct<U>>
{
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Offsets", vec![Param::Int { value: STRIDE }])
    }
}

impl<Dst: TensorDesc, A> DescribeOp<A> for Gather<Dst, Tdma> {
    fn describe(&self) -> OpDesc {
        tdma_desc::<Dst>("Gather", Vec::new())
    }
}

impl<Dst: TensorDesc, A> DescribeOp<A> for Scatter<Dst, Tdma> {
    fn describe(&self) -> OpDesc {
        tdma_desc::<Dst>("Scatter", Vec::new())
    }
}

impl<P: ChipPermutation, Dst: TensorDesc, A> DescribeOp<A> for Peer<P, Dst, Tdma> {
    fn describe(&self) -> OpDesc {
        let spec = P::spec();
        let perm = Param::Axis {
            axis: AxisSpec {
                symbol: spec.name.to_owned(),
                size: spec.chips,
            },
        };
        tdma_desc::<Dst>("Peer", vec![perm])
    }
}

impl<P: ChipPermutation, Dst: TensorDesc, A> DescribeOp<A> for Peer<P, Dst, Pdma> {
    fn describe(&self) -> OpDesc {
        let spec = P::spec();
        let perm = Param::Axis {
            axis: AxisSpec {
                symbol: spec.name.to_owned(),
                size: spec.chips,
            },
        };
        OpDesc {
            op: "Peer",
            params: vec![
                perm,
                Param::Tensor {
                    tensor: Dst::describe(),
                },
            ],
            method: ExecMethodSpec::Pdma,
        }
    }
}

impl<P: ChipPermutation, Dst: TensorDesc, A> DescribeOp<A> for Peer<P, Dst, ChipSlice> {
    fn describe(&self) -> OpDesc {
        let spec = P::spec();
        let perm = Param::Axis {
            axis: AxisSpec {
                symbol: spec.name.to_owned(),
                size: spec.chips,
            },
        };
        tdma_desc::<Dst>("Peer", vec![perm])
    }
}

impl<Ax: AxisName, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Magnitude<Ax, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Magnitude", vec![Param::axis::<Ax>()])
    }
}

impl<F: ScaleFormat, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Scale<F, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Scale", vec![Param::Format { format: F::KIND }])
    }
}

impl<F: ScaleFormat, Dst: TensorDesc, U: UnitTag, A> DescribeOp<A> for Encode<F, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        direct_desc::<Dst, U>("Encode", vec![Param::Format { format: F::KIND }])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::scaled::{Fp8Block, Fp8Channel};
    use crate::ops::transfer::Swap2;
    use crate::schedule::quote::{Quote, ScaleFormatKind, Stmt};
    use crate::schedule::sequencer::Sequencer;

    axes![Ch = 2, SlotsN = 16, Live = 8, Dim = 16, Exp = 16];

    /// `Peer<P, Dst, Tdma>` reflects exact `(P, Dst)` type params and `Scatter` aliases `[0, 0]`.
    #[test]
    fn reflects_peer_type_params_and_scale_formats() {
        type Table = HbmTensor<bf16, m![Ch], m![SlotsN, Dim]>;
        type Off = HbmTensor<i32, m![Ch], m![Live]>;
        type TileDm = DmTensor<bf16, m![Ch], m![1], m![1], m![Live, Dim]>;
        type ScDm = DmTensor<f32, m![Ch], m![1], m![1], m![Live, 1 # 8]>;

        let mut q = Quote::new("test::transfer_and_scale_reflect", 2);
        let tbl = q.input::<Table>();
        let off = q.input::<Off>();
        let g = q.op(Gather::<TileDm>::new(), (&tbl, &off));
        let p = q.op(Peer::<Swap2, TileDm>::new(), &g);
        let out = q.op(Scatter::<Table>::new(), (tbl, &p, &off));
        let ir = q.finish(out);

        let Stmt::Op {
            op, params, method, ..
        } = &ir.body[1]
        else {
            panic!("Peer");
        };
        assert_eq!(op, "Peer");
        assert_eq!(*method, ExecMethodSpec::Tdma);
        assert_eq!(params.len(), 2);
        assert_eq!(
            params[0],
            Param::Axis {
                axis: AxisSpec {
                    symbol: "Swap2".to_owned(),
                    size: 2,
                },
            }
        );
        assert_eq!(
            params[1],
            Param::Tensor {
                tensor: TileDm::describe()
            }
        );
        assert_eq!(Swap2::spec().order, &[1, 0]);

        let Stmt::Op { op, aliases, .. } = &ir.body[2] else {
            panic!("Scatter");
        };
        assert_eq!(op, "Scatter");
        assert_eq!(*aliases, vec![[0, 0]]);

        let sb = <Scale<Fp8Block, ScDm> as DescribeOp<()>>::describe(&Scale::new());
        let sc = <Scale<Fp8Channel, ScDm> as DescribeOp<()>>::describe(&Scale::new());
        assert_eq!(
            sb.params[0],
            Param::Format {
                format: ScaleFormatKind::Fp8Block
            }
        );
        assert_eq!(
            sc.params[0],
            Param::Format {
                format: ScaleFormatKind::Fp8Channel
            }
        );
        type HistDm = DmTensor<i32, m![Ch], m![1], m![1], m![Exp]>;
        let h = <Histogram<Exp, HistDm> as DescribeOp<()>>::describe(&Histogram::new());
        assert_eq!(h.op, "Histogram");
    }
}
