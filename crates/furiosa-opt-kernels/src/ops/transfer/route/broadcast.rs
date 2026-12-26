//! The switch configurations that repeat a slice's rows on others.

use furiosa_opt_std::prelude::*;

use super::config::Route;
use crate::tensor::map::ConstMap;

impl Route<(), (), (), (), ()> {
    pub(super) const fn broadcast1(
        in_slice: ConstMap,
        in_time: ConstMap,
        out_slice: ConstMap,
        out_time: ConstMap,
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
        in_slice: ConstMap,
        in_time: ConstMap,
        out_slice: ConstMap,
        out_time: ConstMap,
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
        in_slice: ConstMap,
        in_time: ConstMap,
        out_slice: ConstMap,
        out_time: ConstMap,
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

    pub(super) const fn custom_broadcast(
        in_slice: ConstMap,
        in_time: ConstMap,
        out_slice: ConstMap,
        out_time: ConstMap,
    ) -> SwitchConfig {
        let (slices, in_t, out_t) = (in_slice.size(), in_time.size(), out_time.size());
        assert!(
            out_t.is_multiple_of(in_t),
            "Switch CustomBroadcast requires OutTime divisible by InTime"
        );
        let (ot_outer, _) = out_time.split_tail(out_t / in_t);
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
