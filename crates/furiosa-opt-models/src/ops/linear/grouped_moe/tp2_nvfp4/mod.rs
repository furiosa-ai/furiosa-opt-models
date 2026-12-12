//! Model-free atomic `TP2-local` `E4` (`4` experts/group = `2`/cluster x `128` slices/expert)
//! NVFP4 (`f4e2m1` + `f8e4m3`) batched SwiGLU MoE leaf (`Inter_local = 1,024`, `Q55` `55 KiB/slice`).

mod compute;
mod kernel;
mod pack;
mod restore;
mod step;

pub use kernel::run_tp2_layer;
pub use pack::{fold_eighth_e4m3, pack_tp2_expert, snake_e4_slot};

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::parallel::Chip;

axes![
    E4 = 4,
    Fw = 1024,
    Kh = 64,
    Kq = 64,
    Pr = 2,
    P3w = 3,
    P4w = 4,
    S8w = 8,
    B2048 = 2048,
    K16 = 16,
    Q55 = 55,
    B1 = 1024,
    Own = 8,
    Out = 512,
    Y512 = 512,
    L8 = 8,
    I2 = 2,
    Sq2 = 2,
    Sq4 = 4,
    Sq8 = 8
];

/// Bytes per `(expert, chip)` in [`LayeredTp2Nvfp4`] (`128 * 55 * 1024 = 6.875 MiB`).
pub const TP2_EXPERT_BYTES: usize = 128 * Q55::SIZE * B1::SIZE;

/// Flat 1-D axis of size `Layers * E4` for runtime-indexed `active_groups` extents.
#[derive(Clone, Copy, Debug)]
pub struct FlatLayersE4<Layers>(PhantomData<Layers>);

impl<Layers: AxisName> AxisName for FlatLayersE4<Layers> {
    const NAME: Ident = Ident::new("FlatLayersE4");
    const SIZE: usize = Layers::SIZE * E4::SIZE;
}

/// Flat 1-D axis of size `Layers * MaxGroups` for runtime-indexed per-group extents.
#[derive(Clone, Copy, Debug)]
pub struct LayerGroupsE4<Layers, MaxGroups>(PhantomData<(Layers, MaxGroups)>);

impl<Layers: AxisName, MaxGroups: AxisName> AxisName for LayerGroupsE4<Layers, MaxGroups> {
    const NAME: Ident = Ident::new("LayerGroupsE4");
    const SIZE: usize = Layers::SIZE * MaxGroups::SIZE;
}

/// Flat 1-D axis of size `Layers * MaxGroups * E4`.
#[derive(Clone, Copy, Debug)]
pub struct FlatGroupE4<Layers, MaxGroups>(PhantomData<(Layers, MaxGroups)>);

impl<Layers: AxisName, MaxGroups: AxisName> AxisName for FlatGroupE4<Layers, MaxGroups> {
    const NAME: Ident = Ident::new("FlatGroupE4");
    const SIZE: usize = Layers::SIZE * MaxGroups::SIZE * E4::SIZE;
}

pub(super) type C = m![E4 / 2];
pub(super) type Sl8 = m![E4 % 2, Fw / 32 % 2, Kh];
pub(super) type Land8<R> = m![E4 % 2, Fw / 32 % 2, Kh / 4, R / 8 % 4];
pub(super) type Red8<R> = m![E4 % 2, Fw / 32 % 2, R / 8 % 4, Fw / 64];
pub(super) type DSl = m![E4 % 2, Own, Fw / 64];
pub(super) type RedDown<R> = m![E4 % 2, Own, R / 8 % 4, Out / 128];

/// Unified per-layer `TP2` NVFP4 table (`55 KiB/slice`: `48 KiB` codes + `6 KiB` scales + `1 KiB` constants).
pub type LayeredTp2Nvfp4<Layers, Experts, Chips = Chip> =
    HbmTensor<i8, Chips, m![Layers, Experts, Fw / 32 % 2, Kh, Q55, B1]>;

/// Pair-local lossless `f8e4m3` activation rows `[PairRows, Kh(64), Kq(64)]` (`8 * x`, `256-B` gather atom).
pub type PairActFp8<PairRows, Chips = Chip> = HbmTensor<f8e4m3, Chips, m![PairRows, Kh, Kq]>;

/// BF16 output contribution slots `[Slots, Own(8), Out(512)]` (`256-B` scatter atom, padded with dummy tail slots).
pub type PairSlotTableBf16<Slots, Chips = Chip> = HbmTensor<bf16, Chips, m![Slots, Own, Out]>;

pub(super) type Cs8<Chips> = DmTensor<i8, Chips, C, Sl8, m![Q55 # 64, B1]>;
pub(super) type AllW<Chips> = DmTensor<f8e4m3, Chips, C, Sl8, m![P3w, B2048, K16]>;
pub(super) type ScaleAll<Chips> = TrfTensor<f8e4m3, Chips, C, Sl8, m![1], m![P3w, B2048]>;
pub(super) type ShiftDm<Chips> = DmTensor<i32, Chips, C, Sl8, m![P3w, K16 % 8]>;
pub(super) type ShiftVrf<Chips> = VrfTensor<i32, Chips, C, Sl8, m![P3w, K16 % 8]>;
pub(super) type RowsDm<R, Chips> =
    DmTensor<f8e4m3, Chips, C, Land8<R>, m![R % 8, R / 32, Kh % 4, Kq]>;
pub(super) type Held<R, Chips> = TrfTensor<f8e4m3, Chips, C, Sl8, m![R % 8], m![R / 8, Kq]>;
pub(super) type SumsDm<R, Chips> = DmTensor<f32, Chips, C, Red8<R>, m![R / 32, Pr, R % 8, Fw % 32]>;
pub(super) type ActDm<R, Chips> = DmTensor<f8e4m3, Chips, C, Red8<R>, m![R / 32, R % 8, Fw % 32]>;
pub(super) type DHeld<R, Chips> =
    TrfTensor<f8e4m3, Chips, C, DSl, m![R % 8], m![R / 32, Fw / 32 % 2, R / 8 % 4, Fw % 32]>;
pub(super) type ContribDm<R, Chips> =
    DmTensor<bf16, Chips, C, RedDown<R>, m![R / 32, R % 8, Out % 128]>;
pub(super) type GuVrf<R, Chips> = VrfTensor<f32, Chips, C, Red8<R>, m![Pr # 8]>;
pub(super) type ScalarVrf<R, Chips> = VrfTensor<f32, Chips, C, Red8<R>, m![1 # 8]>;

/// Per-layer dynamic dispatch tables for `TP2 E4` (`MaxRows = 512`, `32`-row quarter-major scatter).
#[derive(DeviceSend)]
pub struct DispatchPlanE4<
    Layers: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static = Chip,
> {
    pub active_groups: HbmTensor<i32, Chips, m![{ Symbol<FlatLayersE4<Layers>> }]>,
    pub exp_offsets: HbmTensor<i32, Chips, m![Layers, MaxGroups, E4]>,
    pub gather_offsets: HbmTensor<i32, Chips, m![Layers, MaxGroups, E4, MaxRows]>,
    pub scatter_offsets:
        HbmTensor<i32, Chips, m![Layers, MaxGroups, MaxRows / 32, E4, MaxRows % 32]>,
    pub row_lens: HbmTensor<i32, Chips, m![Layers, MaxGroups, E4]>,
    pub group_quarters: HbmTensor<i32, Chips, m![{ Symbol<FlatGroupE4<Layers, MaxGroups>> }]>,
}
