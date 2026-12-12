//! Lossless 4-chip EP4 / TP4 FP8 collectives and 512-slice slot combine leaves.
//!
//! - [`Ep4TokenDispatch`]: 1-shot prefix `Broadcast<4>` FP8 token gather (`128 / half / full`).
//! - [`FastEpSlotCombine`]: 512-slice double-buffered weighted slot combine to FP8.
//! - [`Ep4AllToAllReduce`]: 1-shot prefix `AllToAll` FP8 exchange + owner FP32 sum + residual add.
//! - [`FastAllReduceFp8`]: 1-shot prefix `Broadcast<4>` FP8 + 512-slice FP32 sum.

mod combine;
mod exchange;
mod reduce;

pub use combine::FastEpSlotCombine;
pub use exchange::Ep4AllToAllReduce;
pub use reduce::FastAllReduceFp8;

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{ChipMap, O, Pieces};
use crate::load::Load;
use crate::tensor::{memory::residency::Residency, parallel::Shard, scalar::Value};

axes![CombBlk = 128, Peers4 = 4, Pref128 = 128];

/// Half of `MaxLocal` (`MaxLocal / 2`), matching the 512-slice single-wave boundary.
#[derive(Clone, Copy, Debug)]
pub struct HalfLocal<MaxLocal>(PhantomData<MaxLocal>);

impl<MaxLocal: AxisName> AxisName for HalfLocal<MaxLocal> {
    const NAME: Ident = Ident::new("HalfLocal");
    const SIZE: usize = MaxLocal::SIZE / 2;
}

pub(super) type HalfPrefix<MaxLocal> = Symbol<HalfLocal<MaxLocal>>;
pub(super) type Cl = m![CombBlk / 64];
pub(super) type Sl<H> = m![CombBlk % 64, H / (H / 4)];

/// Exchanged 4-chip FP8 buffer owned by `O<4>` with peer shards `[Shard<4>, MaxLocal, Hidden]`.
pub type ExchangedFp8<MaxLocal, Hidden> =
    HbmTensor<f8e4m3, m![{ O<4> }], m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>;

/// Chip-owner axis `O<4>` re-exported for host tensor allocation of [`ExchangedFp8`].
pub type O4 = O<4>;

fn broadcast_prefix<S: AxisName, MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    local_x: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
    global_x: &mut HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>,
) {
    let padded: HbmTensor<f8e4m3, ChipMap<4>, m![S # MaxLocal, Hidden]> =
        unsafe { local_x.view().alias() };
    let compact: HbmTensor<f8e4m3, ChipMap<4>, m![S, Hidden]> = unsafe { padded.view().alias() };
    let dst = unsafe {
        global_x
            .view_mut()
            .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, S # MaxLocal, Hidden]>()
    };
    compact.view().to_hbm_view(&mut device.tdma, dst);
}

fn broadcast_pdma<S: AxisName, MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    local_x: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
    global_x: &mut HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>,
) {
    let padded: HbmTensor<f8e4m3, ChipMap<4>, m![S # MaxLocal, Hidden]> =
        unsafe { local_x.view().alias() };
    let compact: HbmTensor<f8e4m3, ChipMap<4>, m![S, Hidden]> = unsafe { padded.view().alias() };
    let dst = unsafe {
        global_x
            .view_mut()
            .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, S # MaxLocal, Hidden]>()
    };
    compact.view().to_hbm_view(&mut device.pdma, dst);
}

/// 1-shot prefix 4-chip `Broadcast<4>` FP8 token dispatch (`[MaxLocal, Hidden] -> [4*MaxLocal, Hidden]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct Ep4TokenDispatch<MaxLocal: AxisName, Hidden: AxisName>(
    PhantomData<fn() -> (MaxLocal, Hidden)>,
);

impl<MaxLocal: AxisName, Hidden: AxisName> Ep4TokenDispatch<MaxLocal, Hidden> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    pub fn dispatch_into(
        &self,
        device: &mut Device,
        local_x: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        global_x: &mut HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>,
    ) {
        const {
            assert!(MaxLocal::SIZE >= 256 && MaxLocal::SIZE.is_multiple_of(256));
            assert!(Hidden::SIZE.is_multiple_of(256));
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        if n_local == 0 {
            return;
        }
        if n_local <= Pref128::SIZE {
            broadcast_prefix::<Pref128, MaxLocal, Hidden>(device, local_x, global_x);
        } else if n_local <= HalfPrefix::<MaxLocal>::SIZE {
            broadcast_prefix::<HalfLocal<MaxLocal>, MaxLocal, Hidden>(device, local_x, global_x);
        } else {
            let dst = unsafe {
                global_x
                    .view_mut()
                    .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>()
            };
            local_x.view().to_hbm_view(&mut device.tdma, dst);
        }
    }

    /// Launches 1-shot prefix `Broadcast<4>` on `pdma` and runs `work` inside the same branch so
    /// PCIe flight overlaps both `Main` and `tdma`.
    pub fn dispatch_pdma_overlap(
        &self,
        device: &mut Device,
        local_x: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        global_x: &mut HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>,
        mut work: impl FnMut(&mut Device),
    ) {
        const {
            assert!(MaxLocal::SIZE >= 256 && MaxLocal::SIZE.is_multiple_of(256));
            assert!(Hidden::SIZE.is_multiple_of(256));
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        if n_local == 0 {
            return;
        }
        if n_local <= Pref128::SIZE {
            broadcast_pdma::<Pref128, MaxLocal, Hidden>(device, local_x, global_x);
            work(device);
        } else if n_local <= HalfPrefix::<MaxLocal>::SIZE {
            broadcast_pdma::<HalfLocal<MaxLocal>, MaxLocal, Hidden>(device, local_x, global_x);
            work(device);
        } else {
            let dst = unsafe {
                global_x
                    .view_mut()
                    .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>()
            };
            local_x.view().to_hbm_view(&mut device.pdma, dst);
            work(device);
        }
    }

    /// Launches 1-shot prefix `Broadcast<4>` on `tdma` and runs `work` inside the same branch.
    pub fn dispatch_overlap(
        &self,
        device: &mut Device,
        local_x: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        global_x: &mut HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>,
        mut work: impl FnMut(&mut Device),
    ) {
        const {
            assert!(MaxLocal::SIZE >= 256 && MaxLocal::SIZE.is_multiple_of(256));
            assert!(Hidden::SIZE.is_multiple_of(256));
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        if n_local == 0 {
            return;
        }
        if n_local <= Pref128::SIZE {
            broadcast_prefix::<Pref128, MaxLocal, Hidden>(device, local_x, global_x);
            work(device);
        } else if n_local <= HalfPrefix::<MaxLocal>::SIZE {
            broadcast_prefix::<HalfLocal<MaxLocal>, MaxLocal, Hidden>(device, local_x, global_x);
            work(device);
        } else {
            let dst = unsafe {
                global_x
                    .view_mut()
                    .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>()
            };
            local_x.view().to_hbm_view(&mut device.tdma, dst);
            work(device);
        }
    }
}
