//! Broadcast scalar packets: one value repeated over a vector packet.

use furiosa_opt_std::prelude::*;

use crate::primitives::hardware::layout::{
    BroadcastClusters as Cluster, BroadcastSlices as Slices,
};
use crate::primitives::hardware::ve::Packets;
use crate::primitives::{Transport, contramap};
use crate::tensor::{Chip, scalar::Value};

/// Scalar repeated over the eight cells of a vector packet in both clusters and 256 slices.
pub(crate) type Packet<D = i32, Chips = Chip> = DmTensor<D, Chips, Cluster, Slices, m![1 # 8]>;

/// Stage a scalar as an eight-cell DM packet for vector arithmetic.
pub(crate) fn packet<Chips: M>(device: &mut Device, input: &Value<Chips>) -> Packet<i32, Chips> {
    let packed =
        contramap::<HbmTensor<i32, Chips, m![1 # 8]>, { Transport::Tdma }, (), _>(device, input);
    contramap::<Packet<i32, Chips>, { Transport::Tdma }, (), _>(device, &packed)
}

/// Load a broadcast packet into vector registers.
pub(crate) fn register<D: VeScalar, Chips: M, Cluster: M, S: M>(
    device: &mut Device,
    input: &DmTensor<D, Chips, Cluster, S, m![1 # 8]>,
) -> VrfTensor<D, Chips, Cluster, S, m![1 # 8]> {
    contramap::<
        VrfTensor<D, Chips, Cluster, S, m![1 # 8]>,
        { Transport::Direct(Tu::Sub) },
        Packets<m![1], m![1 # 8]>,
        _,
    >(device, input.view())
}
