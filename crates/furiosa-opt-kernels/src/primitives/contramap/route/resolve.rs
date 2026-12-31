//! The switch configuration between two mappings: the first of the engine's that moves every slice
//! where it goes, and a custom broadcast where none does.

use furiosa_opt_std::prelude::*;

use super::layout::Route;
use crate::primitives::hardware::engine::SLICES;
use crate::tensor::layout::matches_broadcast;

impl Route<(), (), (), (), ()> {
    pub(super) const fn resolve_flat(
        in_slice: ConstMapping,
        elem: ConstMapping,
        out_slice: ConstMapping,
    ) -> SwitchConfig {
        let slices = in_slice.size();
        assert!(
            slices == out_slice.size(),
            "Switch input and output slice sizes must match"
        );
        assert!(
            slices > 0 && slices <= SLICES,
            "Switch slice size must be in 1..=256"
        );
        if Self::matches_outer(in_slice, out_slice, in_slice, elem) {
            return SwitchConfig::Forwarding;
        }
        if let Some(cfg) = Self::transpose(in_slice, out_slice, elem) {
            return cfg;
        }
        Self::custom_broadcast(in_slice, elem, out_slice, elem)
    }

    pub(super) const fn resolve(
        in_slice: ConstMapping,
        in_time: ConstMapping,
        out_slice: ConstMapping,
        out_time: ConstMapping,
    ) -> SwitchConfig {
        let slices = in_slice.size();
        assert!(
            slices == out_slice.size(),
            "Switch input and output slice sizes must match"
        );
        assert!(
            slices > 0 && slices <= SLICES,
            "Switch slice size must be in 1..=256"
        );
        let (in_t, out_t) = (in_time.size(), out_time.size());
        assert!(
            in_t > 0 && out_t >= in_t,
            "Switch output time must be at least input time"
        );
        if Self::matches_outer(in_slice, out_slice, in_slice, in_time) && in_time.eq(out_time) {
            return SwitchConfig::Forwarding;
        }
        if out_t == in_t {
            if in_time.eq(out_time)
                && let Some(cfg) = Self::transpose(in_slice, out_slice, in_time)
            {
                return cfg;
            }
            if let Some(cfg) = Self::inter_transpose(in_slice, in_time, out_slice, out_time) {
                return cfg;
            }
            if let Some(layout) = Self::permuted_inter(in_slice, in_time, out_slice, out_time) {
                return layout.config;
            }
        }
        if out_t > in_t && out_t.is_multiple_of(in_t) {
            let ratio = out_t / in_t;
            if ratio.is_power_of_two() && slices.is_multiple_of(ratio) {
                if let Some(cfg) = Self::broadcast1(in_slice, in_time, out_slice, out_time, ratio) {
                    return cfg;
                }
                if let Some(cfg) =
                    Self::transposed_bcast1(in_slice, in_time, out_slice, out_time, ratio)
                {
                    return cfg;
                }
                if let Some(cfg) = Self::broadcast01(in_slice, in_time, out_slice, out_time, ratio)
                {
                    return cfg;
                }
                if let Some(layout) =
                    Self::permuted_bcast1(in_slice, in_time, out_slice, out_time, ratio)
                {
                    return layout.config;
                }
            }
        }
        Self::custom_broadcast(in_slice, in_time, out_slice, out_time)
    }

    /// The route between slices and packets named by types.
    pub(super) const fn between<SrcSlice, SrcTime, DstSlice, DstTime>() -> SwitchConfig
    where
        SrcSlice: M + 'static,
        SrcTime: M + 'static,
        DstSlice: M + 'static,
        DstTime: M + 'static,
    {
        Self::resolve(
            SrcSlice::CONST,
            SrcTime::CONST,
            DstSlice::CONST,
            DstTime::CONST,
        )
    }

    pub(super) const fn matches_outer(
        src: ConstMapping,
        dst: ConstMapping,
        in_slice: ConstMapping,
        in_time: ConstMapping,
    ) -> bool {
        src.eq(dst) || matches_broadcast(src, dst, in_slice, in_time)
    }

    pub(super) const fn transpose(
        in_slice: ConstMapping,
        out_slice: ConstMapping,
        in_time: ConstMapping,
    ) -> Option<SwitchConfig> {
        let slices = in_slice.size();
        let mut ring = 4;
        while ring <= slices {
            if slices.is_multiple_of(ring) {
                let mut slice0 = 2;
                while slice0 < ring {
                    let slice1 = ring / slice0;
                    if let Some((s21, s0)) = in_slice.try_split_tail(slice0)
                        && let Some((s2, s1)) = s21.try_split_tail(slice1)
                        && let Some((os20, os1)) = out_slice.try_split_tail(slice1)
                        && let Some((os2, os0)) = os20.try_split_tail(slice0)
                        && Self::matches_outer(s2, os2, in_slice, in_time)
                        && Self::matches_outer(s1, os1, in_slice, in_time)
                        && Self::matches_outer(s0, os0, in_slice, in_time)
                    {
                        return Some(SwitchConfig::Transpose { slice1, slice0 });
                    }
                    slice0 *= 2;
                }
            }
            ring *= 2;
        }
        None
    }

    pub(super) const fn inter_transpose(
        in_slice: ConstMapping,
        in_time: ConstMapping,
        out_slice: ConstMapping,
        out_time: ConstMapping,
    ) -> Option<SwitchConfig> {
        let (slices, in_t) = (in_slice.size(), in_time.size());
        let mut ring = 2;
        while ring <= slices {
            if slices.is_multiple_of(ring) {
                let mut slice0 = 1;
                while slice0 < ring {
                    let slice1 = ring / slice0;
                    if in_t.is_multiple_of(slice1)
                        && let Some((s21, s0)) = in_slice.try_split_tail(slice0)
                        && let Some((s2, s1)) = s21.try_split_tail(slice1)
                        && let Some((os21, os0)) = out_slice.try_split_tail(slice0)
                        && let Some((os2, os1)) = os21.try_split_tail(slice1)
                        && Self::matches_outer(s2, os2, in_slice, in_time)
                        && Self::matches_outer(s0, os0, in_slice, in_time)
                    {
                        let max_t0 = in_t / slice1;
                        let mut time0 = 1;
                        while time0 <= max_t0 {
                            if max_t0.is_multiple_of(time0)
                                && let Some((t21, t0)) = in_time.try_split_tail(time0)
                                && let Some((t2, t1)) = t21.try_split_tail(slice1)
                                && let Some((ot20, ot1)) = out_time.try_split_tail(slice1)
                                && let Some((ot2, ot0)) = ot20.try_split_tail(time0)
                                && Self::matches_outer(t1, os1, in_slice, in_time)
                                && Self::matches_outer(t2, ot2, in_slice, in_time)
                                && Self::matches_outer(t0, ot0, in_slice, in_time)
                                && Self::matches_outer(s1, ot1, in_slice, in_time)
                            {
                                return Some(SwitchConfig::InterTranspose {
                                    slice1,
                                    slice0,
                                    time0,
                                });
                            }
                            time0 += 1;
                        }
                    }
                    slice0 *= 2;
                }
            }
            ring *= 2;
        }
        None
    }

    const fn custom_broadcast(
        in_slice: ConstMapping,
        in_time: ConstMapping,
        out_slice: ConstMapping,
        out_time: ConstMapping,
    ) -> SwitchConfig {
        let (slices, in_t, out_t) = (in_slice.size(), in_time.size(), out_time.size());
        assert!(
            out_t.is_multiple_of(in_t),
            "Switch CustomBroadcast requires OutTime divisible by InTime"
        );
        let (ot_outer, _) = out_time.try_split_tail(out_t / in_t).expect("a whole tail");
        assert!(
            ot_outer.eq(in_time),
            "Switch CustomBroadcast must preserve InTime as OutTime outer prefix"
        );
        let mut ring = 1;
        while ring <= slices {
            if slices.is_multiple_of(ring)
                && let Some((is_outer, _)) = in_slice.try_split_tail(ring)
                && let Some((os_outer, _)) = out_slice.try_split_tail(ring)
                && Self::matches_outer(is_outer, os_outer, in_slice, in_time)
            {
                return SwitchConfig::CustomBroadcast { ring_size: ring };
            }
            ring *= 2;
        }
        assert!(
            slices.is_power_of_two(),
            "Switch CustomBroadcast ring_size must be a power of 2 dividing slices"
        );
        SwitchConfig::CustomBroadcast { ring_size: slices }
    }
}

#[cfg(test)]
mod tests {
    use super::Route;
    use furiosa_opt_std::prelude::*;

    axes![Hidden = 4096, Cap = 512, A = 16, B = 16, C = 256, T = 8];

    /// Identical slice and time mappings resolve to `Forwarding`.
    #[test]
    fn resolves_forwarding() {
        let cfg = const { Route::between::<m![C], m![T], m![C], m![T]>() };
        assert_eq!(cfg, SwitchConfig::Forwarding);
    }

    /// Pure slice swaps resolve to `Transpose`.
    #[test]
    fn resolves_transpose() {
        let single =
            const { Route::between::<m![C], m![T], m![C / 64, C % 2, C / 2 % 32], m![T]>() };
        assert_eq!(
            single,
            SwitchConfig::Transpose {
                slice1: 32,
                slice0: 2,
            }
        );

        let three = const {
            Route::between::<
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
            Route::between::<m![C / 16, C % 16], m![T], m![C / 16, C % 4, C / 4 % 4], m![T]>()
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
            Route::between::<
                m![C],
                m![T],
                m![C / 32, T / 2 % 2, C % 16],
                m![T / 4, T % 2, C / 16 % 2],
            >()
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

    /// Multi-factor non-regular slice permutation resolves to `CustomBroadcast` with minimal ring.
    #[test]
    fn resolves_custom_broadcast() {
        let cfg =
            const { Route::between::<m![A, B], m![T], m![B % 4, B / 4, A % 4, A / 4], m![T]>() };
        assert_eq!(cfg, SwitchConfig::CustomBroadcast { ring_size: 256 });
    }

    /// Padded `1 # 8` slice axes resolve to `CustomBroadcast` while `Broadcast<8>` resolves to
    /// `Forwarding`.
    #[test]
    fn separates_padded_broadcast() {
        axes![ChoiceK = 8, ExpI = 256];
        let padded = const {
            Route::between::<
                m![ChoiceK # 16, 1 # 8, ExpI / 128],
                m![T],
                m![ChoiceK # 16, Hidden % 1024 / 128, ExpI / 128],
                m![T],
            >()
        };
        assert_eq!(padded, SwitchConfig::CustomBroadcast { ring_size: 16 });

        let bcast = const {
            Route::between::<
                m![ChoiceK # 16, 8, ExpI / 128],
                m![T],
                m![ChoiceK # 16, Hidden % 1024 / 128, ExpI / 128],
                m![T],
            >()
        };
        assert_eq!(bcast, SwitchConfig::Forwarding);
    }
}
