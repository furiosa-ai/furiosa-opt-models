//! How an FP8 contraction's sums take their scales and lie in its destination.

use furiosa_opt_std::prelude::*;

use super::lanes::{Feed, Operands, Scales};
use super::{FP8_BYTES, OutSlice, PktTime, Po, Rows, TrfRows};
use crate::primitives::contract::Operand;
use crate::primitives::contract::layout::{
    self, DstOutCol, DstOutRow, DstTrfCol, DstTrfRow, Packet,
};
use crate::primitives::contract::sums::{reorder, store, store_turned, turn};
use crate::primitives::hardware::layout::{ConstMapping, SizeOf};
use crate::primitives::hardware::ve::Stored;

pub(super) fn commit_packed<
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
    let packed_dst = const {
        layout::packed_act::<O<WeightElem>, TrfRows<TrfElem>, Lane, DstElem>(
            Packet::<WeightElem, TrfElem, FP8_BYTES>::resolve().0,
        )
    };
    if !packed_dst {
        layout::check_scatter::<O<WeightElem>, Rows<TrfElem, Lane>, Lane, DstElem>();
    }
    let out_major = const { layout::act_out_major::<Lane, DstElem>() };
    if packed_dst {
        type PackedRed<D, L> = m![{ D } / ({ Symbol<SizeOf<L>> })];
        commit_scaled::<
            PktTime<WeightElem, TrfElem>,
            PackedRed<DstElem, Lane>,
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
    } else if out_major && const { DstTrfCol::<O<WeightElem>, Lane, DstElem>::SIZE == 1 } {
        type ColRed1<W, E, L, D> = m![
            { DstOutCol<O<W>, L, D> } / ({ Po<W, E> }),
            { DstOutCol<O<W>, L, D> } % ({ Po<W, E> })
        ];
        commit_scaled::<
            PktTime<WeightElem, TrfElem>,
            ColRed1<WeightElem, TrfElem, Lane, DstElem>,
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
    } else if out_major {
        type ColRed<W, E, L, D> = m![
            { DstOutCol<O<W>, L, D> } / ({ Po<W, E> }),
            { DstTrfCol<O<W>, L, D> },
            { DstOutCol<O<W>, L, D> } % ({ Po<W, E> })
        ];
        let mut tmp: DmTensor<
            DstD,
            Chips,
            Cluster,
            DstSlice,
            m![{ ColRed<WeightElem, TrfElem, Lane, DstElem> }, { Lane }],
        > = DmTensor::new();
        commit_scaled::<
            PktTime<WeightElem, TrfElem>,
            ColRed<WeightElem, TrfElem, Lane, DstElem>,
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
        reorder::<
            _,
            _,
            _,
            _,
            DstOutCol<O<WeightElem>, Lane, DstElem>,
            DstTrfCol<O<WeightElem>, Lane, DstElem>,
            Lane,
            _,
            _,
        >(device, tmp.view(), dst);
    } else if const { layout::scatter_transpose::<DstD, O<WeightElem>, Lane, DstElem>(true) } {
        type RowRed<W, E, L, D> = m![
            { DstOutRow<O<W>, L, D> } / ({ Po<W, E> }),
            { DstTrfRow<O<W>, L, D> },
            { DstOutRow<O<W>, L, D> } % ({ Po<W, E> })
        ];
        let mut tmp: DmTensor<
            DstD,
            Chips,
            Cluster,
            DstSlice,
            m![{ RowRed<WeightElem, TrfElem, Lane, DstElem> }, { Lane }],
        > = DmTensor::new();
        commit_scaled::<
            PktTime<WeightElem, TrfElem>,
            RowRed<WeightElem, TrfElem, Lane, DstElem>,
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
    } else {
        type RowRed1<W, E, L, D> = m![
            { DstOutRow<O<W>, L, D> } / ({ Po<W, E> }),
            { DstOutRow<O<W>, L, D> } % ({ Po<W, E> })
        ];
        commit_scaled_transposed::<
            PktTime<WeightElem, TrfElem>,
            RowRed1<WeightElem, TrfElem, Lane, DstElem>,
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
    }
}

pub(super) fn commit_scaled<
    Time,
    ReducedTime,
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    Lane,
    DstElem,
    E,
    W,
    WeightScale,
    ActScale,
    const FEED: Feed,
>(
    device: &mut Device,
    operands: Operands<'_, FEED, Chips, Cluster, Slice, Lane, E, W>,
    scales: Scales<'_, Chips, Cluster, DstSlice, WeightScale, ActScale>,
    dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
    DstD: Stored<Lane = f32>,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Time: M,
    ReducedTime: M,
    Lane: M,
    DstElem: M,
    E: Operand,
    W: Operand<true>,
    WeightScale: M,
    ActScale: M,
{
    if const { Slice::MAP.eq(DstSlice::MAP) } {
        let mut raw: DmTensor<f32, Chips, Cluster, DstSlice, m![{ Time }, { Lane }]> =
            DmTensor::new();
        store(operands.lane::<Time>(&mut device.main), raw.view_mut());
        store(scales.scale_raw(&mut device.main, raw.view()), dst);
    } else {
        store(
            scales.scale_reduced::<_, _, ReducedTime, _>(operands.lane::<Time>(&mut device.main)),
            dst,
        );
    }
}

pub(super) fn commit_scaled_transposed<
    Time,
    ReducedTime,
    Outer,
    Inner,
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    Lane,
    DstElem,
    E,
    W,
    WeightScale,
    ActScale,
    const FEED: Feed,
>(
    device: &mut Device,
    operands: Operands<'_, FEED, Chips, Cluster, Slice, Lane, E, W>,
    scales: Scales<'_, Chips, Cluster, DstSlice, WeightScale, ActScale>,
    dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
    DstD: Stored<Lane = f32>,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Time: M,
    ReducedTime: M,
    Lane: M,
    Outer: M,
    Inner: M,
    DstElem: M,
    E: Operand,
    W: Operand<true>,
    WeightScale: M,
    ActScale: M,
{
    if const { Slice::MAP.eq(DstSlice::MAP) } {
        let mut raw: DmTensor<f32, Chips, Cluster, DstSlice, m![{ Time }, { Lane }]> =
            DmTensor::new();
        store(operands.lane::<Time>(&mut device.main), raw.view_mut());
        store_turned::<_, _, _, _, _, _, _, _, Outer, Inner, _>(
            scales.scale_raw(&mut device.main, raw.view()),
            dst,
        );
    } else {
        store_turned::<_, _, _, _, _, _, _, _, Outer, Inner, _>(
            scales.scale_reduced::<_, _, ReducedTime, _>(operands.lane::<Time>(&mut device.main)),
            dst,
        );
    }
}
