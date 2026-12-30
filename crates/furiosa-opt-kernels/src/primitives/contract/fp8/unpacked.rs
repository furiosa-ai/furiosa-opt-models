//! Unpacked FP8 contraction sums: scaling and layout scatter into the destination.

use super::commit::{commit_scaled, commit_scaled_transposed};
use super::lanes::{Feed, Operands, Scales};
use super::{OutSlice, Rows, Unpacked};
use crate::primitives::contract::layout::{DstOutCol, DstOutRow, DstTrfCol, DstTrfRow};
use crate::primitives::contract::sums::turn;
use crate::primitives::contract::{Operand, layout};
use crate::primitives::hardware::layout::ConstMapping;
use crate::primitives::hardware::ve::Stored;
use furiosa_opt_std::prelude::*;

pub(super) fn commit_unpacked<
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    Lane,
    TrfElem,
    WeightElem,
    DstElem,
    WeightScale,
    ActScale,
    const FEED: Feed,
>(
    device: &mut Device,
    operands: Operands<'_, FEED, Chips, Cluster, Slice, Lane, TrfElem, WeightElem>,
    scales: Scales<'_, Chips, Cluster, DstSlice, WeightScale, ActScale>,
    dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
    DstD: Stored<Lane = f32>,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfElem: Operand,
    WeightElem: Operand<true>,
    DstElem: ConstMapping + 'static,
    WeightScale: M,
    ActScale: M,
{
    type O<W> = OutSlice<W>;
    type RowPair<W, L, D> = m![{ DstOutRow<O<W>, L, D> }, { DstTrfRow<O<W>, L, D> }];
    type ColPair<W, L, D> = m![{ DstOutCol<O<W>, L, D> }, { DstTrfCol<O<W>, L, D> }];
    layout::check_scatter::<O<WeightElem>, Rows<TrfElem, Lane>, Lane, DstElem>();
    if const { layout::scatter_transpose::<DstD, O<WeightElem>, Lane, DstElem>(false) } {
        let mut tmp: DmTensor<
            DstD,
            Chips,
            Cluster,
            DstSlice,
            m![{ RowPair<WeightElem, Lane, DstElem> }, { Lane }],
        > = DmTensor::new();
        commit_scaled::<
            Unpacked<WeightElem, TrfElem>,
            RowPair<WeightElem, Lane, DstElem>,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, operands, scales, tmp.view_mut());
        turn::<
            _,
            _,
            _,
            _,
            DstOutRow<O<WeightElem>, Lane, DstElem>,
            DstTrfRow<O<WeightElem>, Lane, DstElem>,
            Lane,
            _,
            _,
        >(device, tmp.view(), dst);
    } else if const { layout::act_out_major::<Lane, DstElem>() } {
        if const { DstTrfCol::<O<WeightElem>, Lane, DstElem>::SIZE == 1 } {
            commit_scaled::<
                Unpacked<WeightElem, TrfElem>,
                DstOutCol<O<WeightElem>, Lane, DstElem>,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
            >(device, operands, scales, dst);
        } else {
            commit_scaled::<
                Unpacked<WeightElem, TrfElem>,
                ColPair<WeightElem, Lane, DstElem>,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
            >(device, operands, scales, dst);
        }
    } else if const { DstTrfRow::<O<WeightElem>, Lane, DstElem>::SIZE == 1 } {
        commit_scaled_transposed::<
            Unpacked<WeightElem, TrfElem>,
            DstOutRow<O<WeightElem>, Lane, DstElem>,
            DstOutRow<O<WeightElem>, Lane, DstElem>,
            m![1],
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, operands, scales, dst);
    } else {
        commit_scaled_transposed::<
            Unpacked<WeightElem, TrfElem>,
            RowPair<WeightElem, Lane, DstElem>,
            DstOutRow<O<WeightElem>, Lane, DstElem>,
            DstTrfRow<O<WeightElem>, Lane, DstElem>,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, operands, scales, dst);
    }
}
