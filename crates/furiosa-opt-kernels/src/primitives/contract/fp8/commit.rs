//! Where the scaled sums of packets of several outputs lie in the destination.

use furiosa_opt_std::prelude::*;

use super::scales::Scales;
use super::{FP8_BYTES, OutSlice, PktTime, Po, Rows, TrfRows};
use crate::primitives::contract::Operand;
use crate::primitives::contract::layout::{
    ActDst, DstOutCol, DstOutRow, DstPart, DstTrfCol, DstTrfRow, OutsTurned, Split,
};
use crate::primitives::hardware::ve::{Packets, Turned};
use crate::primitives::{Transport, contramap};
use crate::tensor::layout::{Packet, SizeOf};

impl<Chips: M, Cluster: M, DstSlice: M + 'static, WeightScale: M, ActScale: M>
    Scales<'_, Chips, Cluster, DstSlice, WeightScale, ActScale>
{
    /// The scaled sums of packets, as `lane` makes them, laid in `dst` in one pass or staged first.
    pub(super) fn commit_packed<DstD, Slice, Lane, TrfElem, WeightElem, DstElem, Into: M>(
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
            PktTime<WeightElem, TrfElem>,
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
        type Dst<W, L, D> = ActDst<{ DstPart::Rows }, O<W>, L, D>;
        let packed_dst = const {
            Split::of::<WeightElem, TrfElem, FP8_BYTES>()
                .lands::<O<WeightElem>, TrfRows<TrfElem>, Lane, DstElem>()
        };
        if !packed_dst {
            Dst::<WeightElem, Lane, DstElem>::check::<Rows<TrfElem, Lane>>();
        }
        let out_major = const { Dst::<WeightElem, Lane, DstElem>::out_major() };
        if packed_dst {
            type PackedRed<D, L> = m![{ D } / ({ Symbol<SizeOf<L>> })];
            self.commit::<Lane, _, PackedRed<DstElem, Lane>, _, _, _, _, _, _>(
                device, operands, lane, dst,
            );
        } else if out_major && const { DstTrfCol::<O<WeightElem>, Lane, DstElem>::SIZE == 1 } {
            type ColRed1<W, E, L, D> = m![
                { DstOutCol<O<W>, L, D> } / ({ Po<W, E> }),
                { DstOutCol<O<W>, L, D> } % ({ Po<W, E> })
            ];
            self.commit::<Lane, _, ColRed1<WeightElem, TrfElem, Lane, DstElem>, _, _, _, _, _, _>(
                device, operands, lane, dst,
            );
        } else if out_major {
            type ColRed<W, E, L, D> = m![
                { DstOutCol<O<W>, L, D> } / ({ Po<W, E> }),
                { DstTrfCol<O<W>, L, D> },
                { DstOutCol<O<W>, L, D> } % ({ Po<W, E> })
            ];
            type Staged<D, O, L, E> = Packets<
                m![{ DstOutCol<O, L, E> }, { DstTrfCol<O, L, E> }],
                m![{ L } # ({ Symbol<Packet<D>> })],
                L,
                m![{ DstOutCol<O, L, E> }, { DstTrfCol<O, L, E> }],
                L,
            >;
            let mut tmp: DmTensor<
                DstD,
                Chips,
                Cluster,
                DstSlice,
                m![{ ColRed<WeightElem, TrfElem, Lane, DstElem> }, { Lane }],
            > = DmTensor::new();
            self.commit::<Lane, _, ColRed<WeightElem, TrfElem, Lane, DstElem>, _, _, _, _, _, _>(
                device,
                operands,
                lane,
                tmp.view_mut(),
            );
            contramap::<
                DmTensor<_, _, _, _, DstElem>,
                { Transport::Direct(Tu::Main) },
                Staged<DstD, O<WeightElem>, Lane, DstElem>,
                _,
            >(device, (tmp.view(), dst));
        } else if const { Dst::<WeightElem, Lane, DstElem>::turns::<DstD>(true) } {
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
            self.commit::<Lane, _, RowRed<WeightElem, TrfElem, Lane, DstElem>, _, _, _, _, _, _>(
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
        } else {
            type RowRed1<W, E, L, D> = m![
                { DstOutRow<O<W>, L, D> } / ({ Po<W, E> }),
                { DstOutRow<O<W>, L, D> } % ({ Po<W, E> })
            ];
            type Laid<D, W, L, E> = Turned<
                m![{ DstOutRow<O<W>, L, E> } / ({ <D as CommitScalar>::Word }), 1, { L }],
                m![{ DstOutRow<O<W>, L, E> } % ({ <D as CommitScalar>::Word })],
            >;
            self.commit::<
                Laid<DstD, WeightElem, Lane, DstElem>,
                _,
                RowRed1<WeightElem, TrfElem, Lane, DstElem>,
                _, _, _, _, _, _,
            >(device, operands, lane, dst);
        }
    }
}
