//! Compile-time `SwitchConfig` resolution and switch-routed `Dm -> Dm|Trf|Vrf` transfers.

use furiosa_opt_std::prelude::*;

use super::{Contramap, check_vrf};
use crate::Module;
use crate::ops::primitives::method::{Main, Sub, Switch};
use crate::tensor::map::{ConstMapping, SizeOf};
use crate::tensor::mapping::Packet;

pub use config::Route;
use permuted::{Extent, Part};
use register::switch_trf;
use stream::switch_dm;

mod broadcast;
mod config;
mod permuted;
mod register;
mod stream;

/// Relabels matching-size `Broadcast<N>` slice slots in `Self` to `Dst`'s axes before `.switch()`.
pub trait AlignSlice<Dst: M>: M {
    type Aligned: M;
}

impl<const SIZE: usize, Dst: M> AlignSlice<Dst> for Broadcast<SIZE> {
    type Aligned = Dst;
}

impl<A: AxisName, Dst: M> AlignSlice<Dst> for Symbol<A> {
    type Aligned = Self;
}

impl<L: M, F: Count, Dst: M> AlignSlice<Dst> for Stride<L, F> {
    type Aligned = Self;
}

impl<L: M, F: Count, Dst: M> AlignSlice<Dst> for Modulo<L, F> {
    type Aligned = Self;
}

impl<L: M, F: Count, const KIND: PaddingKind, Dst: M> AlignSlice<Dst> for Padding<L, F, KIND> {
    type Aligned = Self;
}

impl<SL, SR, Dst> AlignSlice<Dst> for Pair<SL, SR>
where
    SL: AlignSlice<Stride<Dst, Symbol<SizeOf<SR>>>>,
    SR: AlignSlice<Modulo<Dst, Symbol<SizeOf<SR>>>> + 'static,
    Dst: M,
{
    type Aligned = Pair<SL::Aligned, SR::Aligned>;
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, Switch<Main>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE,
                "Switch Dm -> Dm cluster count must match"
            );
        }
        // SAFETY: equivalent physical cluster count; preserves per-cluster data ownership.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, DstCluster, SrcSlice, SrcElem>()
        };
        switch_dm(&mut device.main, view)
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, Switch<Sub>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE,
                "Switch Dm -> Dm cluster count must match"
            );
        }
        // SAFETY: equivalent physical cluster count; preserves per-cluster data ownership.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, DstCluster, SrcSlice, SrcElem>()
        };
        switch_dm(&mut device.sub, view)
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, Lane, DstElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>, Switch<Sub>>
where
    D: MaterializableScalar + 'static,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = TrfTensor<D, Chips, DstCluster, DstSlice, Lane, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        switch_trf(&mut device.sub, input.view())
    }
}

impl<D, Chips, SrcCluster, DstCluster, SrcSlice, SrcElem, DstSlice, DstElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Contramap<VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>, Switch<Sub>>
where
    D: MaterializableScalar + VeScalar,
    Chips: M,
    SrcCluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<DstSlice> + 'static,
    SrcElem: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = VrfTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE
                    && SrcSlice::SIZE == <SrcSlice as AlignSlice<DstSlice>>::Aligned::SIZE,
                "Switch Dm -> Vrf cluster and aligned slice counts must match"
            );
        }
        check_vrf::<D, DstElem>();
        type SrcTime<D, E> = m![{ E } / ({ Symbol<Packet<D>> })];
        type SrcPkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
        type DstTime<D, E> = m![{ E } / ({ Symbol<Packet<D>> })];
        type DstPkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
        let config = Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::CONFIG;
        if const {
            matches!(
                Route::<SrcSlice, SrcElem, DstSlice, DstElem, Symbol<Packet<D>>>::CONFIG,
                SwitchConfig::Transpose { .. }
            )
        } {
            type Ring<SS, SE, DS, DE, D> =
                Symbol<Extent<{ Part::Ring }, false, SS, SE, DS, DE, Symbol<Packet<D>>>>;
            type S1<SS, SE, DS, DE, D> =
                Symbol<Extent<{ Part::RingOuter }, false, SS, SE, DS, DE, Symbol<Packet<D>>>>;
            type PreTrans<SS, SE, DS, DE, D> = m![
                { DS } / ({ Ring<SS, SE, DS, DE, D> }),
                { DS } % ({ S1<SS, SE, DS, DE, D> }),
                { DS } % ({ Ring<SS, SE, DS, DE, D> }) / ({ S1<SS, SE, DS, DE, D> })
            ];
            // SAFETY: Transpose swaps slice1/slice0 within ring; PreTrans matches physical layout.
            let view = unsafe {
                input.view().reshape::<
                    Chips,
                    DstCluster,
                    PreTrans<SrcSlice, SrcElem, DstSlice, DstElem, D>,
                    SrcElem,
                >()
            };
            return device
                .sub
                .begin(view)
                .fetch::<SrcTime<D, SrcElem>, SrcPkt<D, SrcElem>>()
                .switch::<DstSlice, DstTime<D, DstElem>>(config)
                .collect::<DstTime<D, DstElem>, DstPkt<D, DstElem>>()
                .to_vrf();
        }
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let view = unsafe {
            input
                .view()
                .reshape::<Chips, DstCluster, <SrcSlice as AlignSlice<DstSlice>>::Aligned, SrcElem>(
                )
        };
        device
            .sub
            .begin(view)
            .fetch::<SrcTime<D, SrcElem>, SrcPkt<D, SrcElem>>()
            .switch::<DstSlice, DstTime<D, DstElem>>(config)
            .collect::<DstTime<D, DstElem>, DstPkt<D, DstElem>>()
            .to_vrf()
    }
}

/// Resolves `SwitchConfig` from `(SrcSlice, SrcTime) -> (DstSlice, DstTime)` at compile time.
pub const fn switch_config<SrcSlice, SrcTime, DstSlice, DstTime>() -> SwitchConfig
where
    SrcSlice: ConstMapping,
    SrcTime: ConstMapping,
    DstSlice: ConstMapping,
    DstTime: ConstMapping,
{
    Route::resolve(SrcSlice::MAP, SrcTime::MAP, DstSlice::MAP, DstTime::MAP)
}

/// Resolves `SwitchConfig` from full in-slice `(SrcSlice, SrcElem) -> (DstSlice, DstElem)` split by
/// innermost packet `Packet`.
pub const fn route<SrcSlice, SrcElem, DstSlice, DstElem, Packet>() -> SwitchConfig
where
    SrcSlice: ConstMapping,
    SrcElem: ConstMapping,
    DstSlice: ConstMapping,
    DstElem: ConstMapping,
    Packet: Count,
{
    Route::<SrcSlice, SrcElem, DstSlice, DstElem, Packet>::CONFIG
}

#[cfg(test)]
mod tests {
    use super::*;

    axes![
        Hidden = 4096,
        QWidth = 4096,
        Cap = 512,
        OutGroups = 32,
        A = 16,
        B = 16,
        C = 256,
        D = 64,
        T = 8
    ];

    /// Identical slice and time mappings resolve to `Forwarding`.
    #[test]
    fn resolves_forwarding() {
        let cfg = const { switch_config::<m![C], m![T], m![C], m![T]>() };
        assert_eq!(cfg, SwitchConfig::Forwarding);
    }

    /// Pure slice swaps resolve to `Transpose`.
    #[test]
    fn resolves_transpose() {
        let single =
            const { switch_config::<m![C], m![T], m![C / 64, C % 2, C / 2 % 32], m![T]>() };
        assert_eq!(
            single,
            SwitchConfig::Transpose {
                slice1: 32,
                slice0: 2,
            }
        );

        let three = const {
            switch_config::<
                m![C / 128, C / 8 % 16, C % 8],
                m![T],
                m![C / 128, C % 8, C / 8 % 16],
                m![T],
            >()
        };
        assert_eq!(
            three,
            SwitchConfig::Transpose {
                slice1: 16,
                slice0: 8,
            }
        );

        let split = const {
            switch_config::<m![C / 16, C % 16], m![T], m![C / 16, C % 4, C / 4 % 4], m![T]>()
        };
        assert_eq!(
            split,
            SwitchConfig::Transpose {
                slice1: 4,
                slice0: 4,
            }
        );
    }

    /// Slice-time swaps resolve to `InterTranspose` for both general and degenerate cases.
    #[test]
    fn resolves_inter_transpose() {
        let general = const {
            switch_config::<m![C], m![T], m![C / 32, T / 2 % 2, C % 16], m![T / 4, T % 2, C / 16 % 2]>(
            )
        };
        assert_eq!(
            general,
            SwitchConfig::InterTranspose {
                slice1: 2,
                slice0: 16,
                time0: 2,
            }
        );

        type SrcSlice = m![Hidden / 16];
        type SrcElem = m![Cap % (Cap / 4), Cap % (Cap / 2) / (Cap / 4), Hidden % 16];
        type DstSlice = m![Hidden / 32, Cap % (Cap / 2) / (Cap / 4)];
        type DstElem = m![Cap % (Cap / 4), Hidden % 32];
        let from_route = Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::CONFIG;
        assert_eq!(
            from_route,
            SwitchConfig::InterTranspose {
                slice1: 2,
                slice0: 1,
                time0: 1,
            }
        );
    }

    /// Single-dimension slice-to-time broadcast resolves to `Broadcast1`.
    #[test]
    fn resolves_broadcast1() {
        type InSlice = m![Hidden / 1024, Cap / (Cap / 4), QWidth % 2048 / 128];
        type OutSlice = m![Hidden / 256, QWidth % 2048 / 128];
        type InTime = m![Cap % 8, QWidth % 128 / 64];
        type OutTime = m![Cap % 8, QWidth % 128 / 64, Cap / (Cap / 4)];
        let cfg = const { switch_config::<InSlice, InTime, OutSlice, OutTime>() };
        assert_eq!(
            cfg,
            SwitchConfig::Broadcast1 {
                slice1: 4,
                slice0: 16,
            }
        );
    }

    /// Interleaved slice0/slice1 broadcast with `time0` resolves to `Broadcast01`.
    #[test]
    fn resolves_broadcast01() {
        let cfg = const {
            switch_config::<m![C], m![T], m![C / 4, D % 4], m![T / 2, C / 2 % 2, T % 2, C % 2]>()
        };
        assert_eq!(
            cfg,
            SwitchConfig::Broadcast01 {
                slice1: 2,
                slice0: 2,
                time0: 2,
            }
        );

        let split_time =
            const { switch_config::<m![C], m![T], m![C / 4, D % 4], m![T / 2, C % 4, T % 2]>() };
        assert_eq!(
            split_time,
            SwitchConfig::Broadcast01 {
                slice1: 4,
                slice0: 1,
                time0: 2,
            }
        );
    }

    /// Swapped slice0-to-time broadcast resolves to `TransposedBroadcast1`.
    #[test]
    fn resolves_transposed_broadcast1() {
        type InSlice = m![Hidden % 1024 / 32, Cap / (Cap / 8)];
        type OutSlice = m![OutGroups, Hidden % 1024 / 128];
        type InTime = m![Cap % 8, Cap % 16 / 8];
        type OutTime = m![Cap % 8, Cap % 16 / 8, Hidden % 128 / 32, Cap / (Cap / 8)];
        let cfg = const { switch_config::<InSlice, InTime, OutSlice, OutTime>() };
        assert_eq!(
            cfg,
            SwitchConfig::TransposedBroadcast1 {
                slice1: 8,
                slice0: 32,
            }
        );
    }

    /// Multi-factor non-regular slice permutation resolves to `CustomBroadcast` with minimal ring.
    #[test]
    fn resolves_custom_broadcast() {
        let cfg =
            const { switch_config::<m![A, B], m![T], m![B % 4, B / 4, A % 4, A / 4], m![T]>() };
        assert_eq!(cfg, SwitchConfig::CustomBroadcast { ring_size: 256 });
    }

    /// Padded `1 # 8` slice axes resolve to `CustomBroadcast` while `Broadcast<8>` resolves to
    /// `Forwarding`.
    #[test]
    fn separates_padded_broadcast() {
        axes![ChoiceK = 8, ExpI = 256];
        let padded = const {
            switch_config::<
                m![ChoiceK # 16, 1 # 8, ExpI / 128],
                m![T],
                m![ChoiceK # 16, Hidden % 1024 / 128, ExpI / 128],
                m![T],
            >()
        };
        assert_eq!(padded, SwitchConfig::CustomBroadcast { ring_size: 16 });

        let bcast = const {
            switch_config::<
                m![ChoiceK # 16, 8, ExpI / 128],
                m![T],
                m![ChoiceK # 16, Hidden % 1024 / 128, ExpI / 128],
                m![T],
            >()
        };
        assert_eq!(bcast, SwitchConfig::Forwarding);
    }

    /// Contiguous-payload `InterTranspose` keeps `Hidden % 1024` contiguous in destination `Elem`.
    #[test]
    fn resolves_permuted_inter() {
        axes![Grp = 16, Blk = 32];
        type SrcSlice = m![Grp, Hidden % 1024 / 128, 1 # 2];
        type SrcElem = m![Blk / 4, Blk % 4, Hidden % 128];
        type DstSlice = m![Grp, Blk / 4, 1 # 2];
        type DstElem = m![Blk % 4, Hidden % 1024];
        let cfg = Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::CONFIG;
        assert_eq!(
            cfg,
            SwitchConfig::InterTranspose {
                slice1: 8,
                slice0: 2,
                time0: 1,
            }
        );
        let plan = const { Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::inter_plan() };
        assert!(plan.permute);
        assert_eq!(plan.slice1, 8);
        assert_eq!(plan.src_post, 32);
        assert_eq!(plan.dst_post, 8);
    }

    /// Permuted slice-to-time broadcast resolves to `Broadcast1` with `broadcast_plan.permute`.
    #[test]
    fn resolves_permuted_broadcast() {
        axes![M = 32, K = 64, N = 16];
        type SrcSlice = m![16, M / 8, N / 4];
        type SrcElem = m![K / 16, K % 16];
        type DstSlice = m![16, N % 4, N / 4];
        type DstElem = m![M / 8, K / 16, K % 16];
        let plan =
            const { Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::broadcast_plan() };
        assert!(plan.permute);
        assert_eq!(
            plan.config,
            SwitchConfig::Broadcast1 {
                slice1: 4,
                slice0: 4,
            }
        );
        assert_eq!(plan.slice1, 4);
        assert_eq!(plan.dst_post, 4);
        assert_eq!(
            Route::<SrcSlice, SrcElem, DstSlice, DstElem, m![16]>::CONFIG,
            plan.config
        );
    }
}
