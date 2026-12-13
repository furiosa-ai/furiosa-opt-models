//! Cluster-parallel `E8` (`8` experts/group) NVFP4 (`f4e2m1` + `f8e4m3`) batched SwiGLU MoE leaf.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::load::Load;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;

mod exact;
mod exact_ops;
mod kernel;

axes![
    E8 = 8,
    Kh = 64,
    Kq = 64,
    Fh512 = 512,
    Pr = 2,
    P2u = 2,
    S8u = 8,
    Q37 = 37,
    Q18 = 18,
    B1 = 1024,
    Own = 8,
    Out = 512,
    Y1024 = 1024,
    L8 = 8,
    I2 = 2,
    Sb2 = 2,
    Sb4 = 4
];

#[derive(Clone, Copy, Debug)]
pub struct FlatLayersE8<Layers>(PhantomData<Layers>);

impl<Layers: AxisName> AxisName for FlatLayersE8<Layers> {
    const NAME: Ident = Ident::new("FlatLayersE8");
    const SIZE: usize = Layers::SIZE * E8::SIZE;
}

#[derive(Clone, Copy, Debug)]
pub struct LayerGroups<Layers, MaxGroups>(PhantomData<(Layers, MaxGroups)>);

impl<Layers: AxisName, MaxGroups: AxisName> AxisName for LayerGroups<Layers, MaxGroups> {
    const NAME: Ident = Ident::new("LayerGroups");
    const SIZE: usize = Layers::SIZE * MaxGroups::SIZE;
}

#[derive(Clone, Copy, Debug)]
pub struct GroupsPlus1<MaxGroups>(PhantomData<MaxGroups>);

impl<MaxGroups: AxisName> AxisName for GroupsPlus1<MaxGroups> {
    const NAME: Ident = Ident::new("GroupsPlus1");
    const SIZE: usize = MaxGroups::SIZE + 1;
}

#[derive(Clone, Copy, Debug)]
pub struct FlatGroupE8<Layers, MaxGroups>(PhantomData<(Layers, MaxGroups)>);

impl<Layers: AxisName, MaxGroups: AxisName> AxisName for FlatGroupE8<Layers, MaxGroups> {
    const NAME: Ident = Ident::new("FlatGroupE8");
    const SIZE: usize = Layers::SIZE * MaxGroups::SIZE * E8::SIZE;
}

pub(super) type C = m![E8 / 4];
pub(super) type Sl = m![E8 % 4, Kh];
pub(super) type LandSl4<R> = m![E8 % 4, Kh / 8, R / 8 % 8];
pub(super) type Red<R> = m![E8 % 4, R / 8 % 4, Fh512 % 64 / 32, Fh512 / 64];
pub(super) type DSl = m![E8 % 4, Own, Fh512 / 64];
pub(super) type DRed<R> = m![E8 % 4, Own, R / 8 % 4, Out / 256];

pub type LayeredGuE8<Layers, Experts, Chips = Chip> =
    HbmTensor<i8, Chips, m![Layers, Experts, Kh, Q37, B1]>;
pub type LayeredDnE8<Layers, Experts, Chips = Chip> =
    HbmTensor<i8, Chips, m![Layers, Experts, Own, Fh512 / 64, Q18, B1]>;
pub type ActRows8E8<GlobalRows, Chips = Chip> =
    HbmTensor<f8e4m3, Chips, m![GlobalRows, Kh / 8, Kh % 8, Kq]>;
pub type SlotTableBf16<Slots, Chips = Chip> = HbmTensor<bf16, Chips, m![Slots, Own, Out]>;
pub type SlotTableFp8<Slots, Chips = Chip> = HbmTensor<f8e4m3, Chips, m![Slots, Own, Out]>;

pub type CsGu<Chips> = DmTensor<i8, Chips, C, Sl, m![Q37 # 64, B1]>;
pub type CsDn<Chips> = DmTensor<i8, Chips, C, DSl, m![Q18 # 32, B1]>;
pub type GateUpF8<Chips> = DmTensor<f8e4m3, Chips, C, Sl, m![Pr, Fh512, Kq]>;
pub(super) type DownF8<Chips> =
    DmTensor<f8e4m3, Chips, C, DSl, m![Out / 2, Fh512 % 64 / 32, Out % 2, Fh512 % 32]>;
pub(super) type ScaleGuTrf<Chips> = TrfTensor<f8e4m3, Chips, C, Sl, m![1], m![Pr, Fh512, Kq / 16]>;
pub(super) type ScaleDnTrf<Chips> =
    TrfTensor<f8e4m3, Chips, C, DSl, m![1], m![Out / 2, Fh512 % 64 / 32, Out % 2, Fh512 % 32 / 16]>;
pub(super) type Rows8Dm<R, Chips> =
    DmTensor<f8e4m3, Chips, C, LandSl4<R>, m![R / 64, R % 8, Kh % 8, Kq]>;
pub(super) type Held<R, Chips> = TrfTensor<f8e4m3, Chips, C, Sl, m![R % 8], m![R / 8, Kq]>;
pub(super) type SumsDm<R, Chips> =
    DmTensor<f32, Chips, C, Red<R>, m![R / 32, Pr, R % 8, Fh512 % 32]>;
pub(super) type ActDm<R, Chips> = DmTensor<f8e4m3, Chips, C, Red<R>, m![R / 32, R % 8, Fh512 % 32]>;
pub(super) type DHeld<R, Chips> =
    TrfTensor<f8e4m3, Chips, C, DSl, m![R % 8], m![R / 8, Fh512 % 64 / 32, Fh512 % 32]>;
pub(super) type ContribFp8Dm<R, Chips> =
    DmTensor<f8e4m3, Chips, C, DRed<R>, m![R / 32, R % 8, Out % 256]>;
pub(super) type ScalarPairRedVrf<R, Chips> = VrfTensor<f32, Chips, C, Red<R>, m![Pr, 1 # 8]>;
pub(super) type ScalarDRedVrf<R, Chips> = VrfTensor<f32, Chips, C, DRed<R>, m![1 # 8]>;

#[derive(DeviceSend)]
pub struct DispatchPlanE8<
    Layers: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static = Chip,
> {
    pub active_groups: HbmTensor<i32, Chips, m![{ Symbol<FlatLayersE8<Layers>> }]>,
    pub gu_offsets: HbmTensor<i32, Chips, m![Layers, MaxGroups, E8]>,
    pub dn_offsets: HbmTensor<i32, Chips, m![Layers, MaxGroups, E8]>,
    pub gather_offsets:
        HbmTensor<i32, Chips, m![Layers, { Symbol<GroupsPlus1<MaxGroups>> }, E8, MaxRows]>,
    pub scatter_offsets:
        HbmTensor<i32, Chips, m![Layers, MaxGroups, MaxRows / 64, E8, MaxRows % 64]>,
    pub row_lens: HbmTensor<i32, Chips, m![Layers, MaxGroups, E8]>,
    pub group_quarters: HbmTensor<i32, Chips, m![{ Symbol<FlatGroupE8<Layers, MaxGroups>> }]>,
    pub group_blocks: HbmTensor<i32, Chips, m![{ Symbol<FlatGroupE8<Layers, MaxGroups>> }]>,
}

/// Cluster-parallel `E8` NVFP4 routed MoE executor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct ClusterE8;

impl ClusterE8 {
    pub const fn new() -> Self {
        Self
    }
}
