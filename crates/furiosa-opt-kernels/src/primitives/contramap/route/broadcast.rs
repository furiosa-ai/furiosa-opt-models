//! The configurations by which a packet of one slice reaches several: the slices they differ in move to
//! time.

use furiosa_opt_std::prelude::*;

use super::layout::{Layout, Route};

impl Route<(), (), (), (), ()> {
    pub(super) const fn broadcast1(
        in_slice: ConstMapping,
        in_time: ConstMapping,
        out_slice: ConstMapping,
        out_time: ConstMapping,
        slice1: usize,
    ) -> Option<SwitchConfig> {
        let Some((ot_outer, ot_moved)) = out_time.try_split_tail(slice1) else {
            return None;
        };
        if !ot_outer.eq(in_time) {
            return None;
        }
        let max_s0 = in_slice.size() / slice1;
        let mut slice0 = 1;
        while slice0 <= max_s0 {
            if let Some((s21, s0)) = in_slice.try_split_tail(slice0)
                && let Some((s2, s1)) = s21.try_split_tail(slice1)
                && let Some((os21, os0)) = out_slice.try_split_tail(slice0)
                && let Some((os2, os1)) = os21.try_split_tail(slice1)
                && Self::matches_outer(s2, os2, in_slice, in_time)
                && s0.eq(os0)
                && s1.eq(ot_moved)
                && os1.disjoint(in_slice)
                && os1.disjoint(in_time)
            {
                return Some(SwitchConfig::Broadcast1 { slice1, slice0 });
            }
            slice0 *= 2;
        }
        None
    }

    pub(super) const fn transposed_bcast1(
        in_slice: ConstMapping,
        in_time: ConstMapping,
        out_slice: ConstMapping,
        out_time: ConstMapping,
        slice0: usize,
    ) -> Option<SwitchConfig> {
        let Some((ot_outer, ot_moved)) = out_time.try_split_tail(slice0) else {
            return None;
        };
        if !ot_outer.eq(in_time) {
            return None;
        }
        let max_s1 = in_slice.size() / slice0;
        let mut slice1 = 1;
        while slice1 <= max_s1 {
            if let Some((s21, s0)) = in_slice.try_split_tail(slice0)
                && let Some((s2, s1)) = s21.try_split_tail(slice1)
                && let Some((os2b, os1)) = out_slice.try_split_tail(slice1)
                && let Some((os2, obcast)) = os2b.try_split_tail(slice0)
                && s2.eq(os2)
                && s1.eq(os1)
                && s0.eq(ot_moved)
                && obcast.disjoint(in_slice)
                && obcast.disjoint(in_time)
            {
                return Some(SwitchConfig::TransposedBroadcast1 { slice1, slice0 });
            }
            slice1 *= 2;
        }
        None
    }

    pub(super) const fn broadcast01(
        in_slice: ConstMapping,
        in_time: ConstMapping,
        out_slice: ConstMapping,
        out_time: ConstMapping,
        ratio: usize,
    ) -> Option<SwitchConfig> {
        let Some((s2, s10)) = in_slice.try_split_tail(ratio) else {
            return None;
        };
        let Some((os2, otile)) = out_slice.try_split_tail(ratio) else {
            return None;
        };
        if !s2.eq(os2) || !otile.disjoint(in_slice) || !otile.disjoint(in_time) {
            return None;
        }
        let in_t = in_time.size();
        let mut slice0 = 1;
        while slice0 <= ratio {
            let slice1 = ratio / slice0;
            if let Some((s1, s0)) = s10.try_split_tail(slice0) {
                let mut time0 = 1;
                while time0 <= in_t {
                    if in_t.is_multiple_of(time0)
                        && let Some((t2, t0)) = in_time.try_split_tail(time0)
                        && let Some((rem1, ot_s0)) = out_time.try_split_tail(slice0)
                        && let Some((rem2, ot_t0)) = rem1.try_split_tail(time0)
                        && let Some((ot_t2, ot_s1)) = rem2.try_split_tail(slice1)
                        && ot_s0.eq(s0)
                        && ot_t0.eq(t0)
                        && ot_s1.eq(s1)
                        && ot_t2.eq(t2)
                    {
                        return Some(SwitchConfig::Broadcast01 {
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
        None
    }

    pub(super) const fn permuted_bcast1(
        in_slice: ConstMapping,
        in_time: ConstMapping,
        out_slice: ConstMapping,
        out_time: ConstMapping,
        slice1: usize,
    ) -> Option<Layout> {
        let rem = in_time.size();
        let max_s0 = in_slice.size() / slice1;
        let mut dst_post = 1;
        while dst_post <= rem {
            if rem.is_multiple_of(dst_post)
                && let Some((ot_outer, ot_post)) = out_time.try_split_tail(dst_post)
                && let Some((ot_pre, ot_moved)) = ot_outer.try_split_tail(slice1)
                && ot_pre.concat(ot_post).eq(in_time)
            {
                let mut slice0 = 1;
                while slice0 <= max_s0 {
                    if let Some((s21, s0)) = in_slice.try_split_tail(slice0)
                        && let Some((s2, s1)) = s21.try_split_tail(slice1)
                        && let Some((os21, os0)) = out_slice.try_split_tail(slice0)
                        && let Some((os2, os1)) = os21.try_split_tail(slice1)
                        && Self::matches_outer(s2, os2, in_slice, in_time)
                        && s0.eq(os0)
                        && s1.eq(ot_moved)
                        && os1.disjoint(in_slice)
                        && os1.disjoint(in_time)
                    {
                        return Some(Layout {
                            config: SwitchConfig::Broadcast1 { slice1, slice0 },
                            slice1,
                            src_post: 1,
                            dst_post,
                            permute: true,
                        });
                    }
                    slice0 *= 2;
                }
            }
            dst_post += 1;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::Route;
    use furiosa_opt_std::prelude::*;

    axes![
        Hidden = 4096,
        QWidth = 4096,
        Cap = 512,
        OutGroups = 32,
        C = 256,
        D = 64,
        T = 8
    ];

    /// Single-dimension slice-to-time broadcast resolves to `Broadcast1`.
    #[test]
    fn resolves_broadcast1() {
        type InSlice = m![Hidden / 1024, Cap / (Cap / 4), QWidth % 2048 / 128];
        type OutSlice = m![Hidden / 256, QWidth % 2048 / 128];
        type InTime = m![Cap % 8, QWidth % 128 / 64];
        type OutTime = m![Cap % 8, QWidth % 128 / 64, Cap / (Cap / 4)];
        let cfg = const { Route::between::<InSlice, InTime, OutSlice, OutTime>() };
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
            Route::between::<m![C], m![T], m![C / 4, D % 4], m![T / 2, C / 2 % 2, T % 2, C % 2]>()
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
            const { Route::between::<m![C], m![T], m![C / 4, D % 4], m![T / 2, C % 4, T % 2]>() };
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
        let cfg = const { Route::between::<InSlice, InTime, OutSlice, OutTime>() };
        assert_eq!(
            cfg,
            SwitchConfig::TransposedBroadcast1 {
                slice1: 8,
                slice0: 32,
            }
        );
    }
}
