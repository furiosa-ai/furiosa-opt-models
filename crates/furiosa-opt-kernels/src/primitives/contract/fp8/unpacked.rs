//! Where the scaled sums of an output at a time lie in the destination.

use furiosa_opt_std::prelude::*;

use super::scales::Scales;
use super::{OutSlice, Rows, TrfRows};
use crate::primitives::contract::Operand;
use crate::primitives::contract::layout::{
    ActDst, DstOutCol, DstOutRow, DstPart, DstTrfCol, DstTrfRow, OutsTurned,
};
use crate::primitives::hardware::ve::Turned;
use crate::primitives::{Transport, contramap};

impl<Chips: M, Cluster: M, DstSlice: M + 'static, WeightScale: M, ActScale: M>
    Scales<'_, Chips, Cluster, DstSlice, WeightScale, ActScale>
{
    /// The scaled sums of an output at a time, as `lane` makes them, laid in `dst`.
    pub(super) fn commit_unpacked<DstD, Slice, Lane, TrfElem, WeightElem, DstElem, Into: M>(
        self,
        device: &mut Device,
        operands: (
            &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
            DmTensorView<'_, f8e4m3, Chips, Cluster, Slice, WeightElem>,
        ),
        lane: impl for<'l> FnOnce(
            &'l mut TuContext<{ Tu::Main }>,
            &'l TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
            DmTensorView<'l, f8e4m3, Chips, Cluster, Slice, WeightElem>,
        ) -> ContractTensor<
            'l,
            { Tu::Main },
            f32,
            Chips,
            Cluster,
            Slice,
            m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }],
            Lane,
        >,
        dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, Into>,
    ) where
        DstD: CommitScalar<Lane = f32>,
        Slice: M + 'static,
        Lane: M + 'static,
        TrfElem: Operand,
        WeightElem: Operand<true>,
        DstElem: M + 'static,
    {
        type O<W> = OutSlice<W>;
        type RowPair<W, L, D> = m![{ DstOutRow<O<W>, L, D> }, { DstTrfRow<O<W>, L, D> }];
        type ColPair<W, L, D> = m![{ DstOutCol<O<W>, L, D> }, { DstTrfCol<O<W>, L, D> }];
        type Dst<W, L, D> = ActDst<{ DstPart::Rows }, O<W>, L, D>;
        type OutWord<D, W, L, E> = m![{ DstOutRow<O<W>, L, E> } % ({ <D as CommitScalar>::Word })];
        Dst::<WeightElem, Lane, DstElem>::check::<Rows<TrfElem, Lane>>();
        if const { Dst::<WeightElem, Lane, DstElem>::turns::<DstD>(false) } {
            let mut tmp: DmTensor<
                DstD,
                Chips,
                Cluster,
                DstSlice,
                m![{ RowPair<WeightElem, Lane, DstElem> }, { Lane }],
            > = DmTensor::new();
            self.commit::<Lane, _, RowPair<WeightElem, Lane, DstElem>, _, _, _, _, _, _>(
                device,
                operands,
                lane,
                tmp.view_mut(),
            );
            contramap::<
                DmTensor<_, _, _, _, DstElem>,
                { Transport::Te(Tu::Main) },
                OutsTurned<DstD, O<WeightElem>, Lane, DstElem>,
                _,
            >(device, (tmp.view(), dst));
        } else if const { Dst::<WeightElem, Lane, DstElem>::out_major() } {
            if const { DstTrfCol::<O<WeightElem>, Lane, DstElem>::SIZE == 1 } {
                self.commit::<Lane, _, DstOutCol<O<WeightElem>, Lane, DstElem>, _, _, _, _, _, _>(
                    device, operands, lane, dst,
                );
            } else {
                self.commit::<Lane, _, ColPair<WeightElem, Lane, DstElem>, _, _, _, _, _, _>(
                    device, operands, lane, dst,
                );
            }
        } else if const { DstTrfRow::<O<WeightElem>, Lane, DstElem>::SIZE == 1 } {
            type Laid<D, W, L, E> = Turned<
                m![{ DstOutRow<O<W>, L, E> } / ({ <D as CommitScalar>::Word }), 1, { L }],
                OutWord<D, W, L, E>,
            >;
            self.commit::<
                Laid<DstD, WeightElem, Lane, DstElem>,
                _,
                DstOutRow<O<WeightElem>, Lane, DstElem>,
                _, _, _, _, _, _,
            >(device, operands, lane, dst);
        } else {
            type Laid<D, W, L, E> = Turned<
                m![
                    { DstOutRow<O<W>, L, E> } / ({ <D as CommitScalar>::Word }),
                    { DstTrfRow<O<W>, L, E> },
                    { L }
                ],
                OutWord<D, W, L, E>,
            >;
            self.commit::<
                Laid<DstD, WeightElem, Lane, DstElem>,
                _,
                RowPair<WeightElem, Lane, DstElem>,
                _, _, _, _, _, _,
            >(device, operands, lane, dst);
        }
    }
}
