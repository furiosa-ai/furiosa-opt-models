//! Contractions of FP8 codes: a tensor or channel scale after the sums, and rows that stay while the
//! weights pass the switch, whose sums stay unscaled.

use furiosa_opt_std::prelude::*;

use super::layout::{PacketDim, PacketPart, Split};
use super::{Contract, Operand};
use crate::primitives::hardware::engine::Transport;

mod channel;
mod commit;
mod scales;
mod stationary;
mod tensor;
mod unpacked;

const FP8_BYTES: usize = 1;
const FP8_CHUNK: usize = 64;

type TrfRows<E> = <E as Operand>::Rows;
type K<E> = <E as Operand>::K;
type Rows<E, L> = m![{ TrfRows<E> }, { L }];
type OutSlice<W> = <W as Operand<true>>::Rows;
type Po<W, E> = Symbol<PacketDim<{ PacketPart::Po }, W, E, FP8_BYTES>>;
type Pk<W, E> = Symbol<PacketDim<{ PacketPart::Pk }, W, E, FP8_BYTES>>;
type FPo<W, E> = Symbol<PacketDim<{ PacketPart::FetchPo }, W, E, FP8_BYTES>>;

/// The sums of packets of several outputs, as they leave the lanes.
type PktTime<W, E> = m![
    { OutSlice<W> } / ({ Po<W, E> }),
    { TrfRows<E> },
    { OutSlice<W> } % ({ Po<W, E> })
];

impl<Dst, const BY: Transport> Contract<Dst, BY> {
    /// Refuses codes whose packets or steps the engine does not take.
    fn check_codes<
        Cluster: M,
        Slice: M + 'static,
        DstSlice: M + 'static,
        Lane: M + 'static,
        TrfElem: Operand,
        WeightElem: Operand<true>,
    >() {
        Split::check::<WeightElem, TrfElem, Lane, FP8_BYTES>();
        Self::check_step::<
            Cluster,
            Slice,
            DstSlice,
            Rows<TrfElem, Lane>,
            K<TrfElem>,
            OutSlice<WeightElem>,
            Lane,
            Rows<TrfElem, Lane>,
            Symbol<PacketDim<{ PacketPart::KStep }, WeightElem, TrfElem, FP8_BYTES>>,
            FP8_BYTES,
            FP8_CHUNK,
        >();
    }
}
