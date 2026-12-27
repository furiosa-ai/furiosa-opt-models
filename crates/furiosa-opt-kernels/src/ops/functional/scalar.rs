//! Broadcast scalar packets: one value repeated over a vector packet.

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::primitives::method::Sub;
use crate::ops::primitives::{Contramap, Ordered, Packets};
use crate::tensor::{
    mapping::{BroadcastClusters as Cluster, BroadcastSlices as Slices},
    parallel::Chip,
    scalar::Value,
};

/// Scalar repeated over the eight cells of a vector packet in both clusters and 256 slices.
pub(crate) type Packet<D = i32, Chips = Chip> = DmTensor<D, Chips, Cluster, Slices, m![1 # 8]>;

/// Copy the one I32 element a view selects into a scalar of its own.
pub(crate) fn read<Chips: M, E: M>(
    device: &mut Device,
    input: HbmTensorView<'_, i32, Chips, E>,
) -> Value<Chips> {
    let mut output = Value::new();
    input.to_hbm_view(&mut device.tdma, output.view_mut());
    output
}

/// Stage a scalar as an eight-cell DM packet for vector arithmetic.
pub(crate) fn packet<Chips: M>(device: &mut Device, input: &Value<Chips>) -> Packet<i32, Chips> {
    let packed: HbmTensor<i32, Chips, m![1 # 8]> = input.to_hbm(&mut device.tdma);
    packed.to_dm(&mut device.tdma)
}

/// Load a broadcast packet into vector registers.
pub(crate) fn register<D: VeScalar, Chips: M, Cluster: M, S: M>(
    device: &mut Device,
    input: &DmTensor<D, Chips, Cluster, S, m![1 # 8]>,
) -> VrfTensor<D, Chips, Cluster, S, m![1 # 8]> {
    Contramap::<
        VrfTensor<D, Chips, Cluster, S, m![1 # 8]>,
        Ordered<Packets<m![1], m![1 # 8]>, Sub>,
    >::new()
    .forward(device, input.view())
}
