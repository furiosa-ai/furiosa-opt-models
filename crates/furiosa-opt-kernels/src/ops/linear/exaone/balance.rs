//! Compact live groups into projection batches independent of expert IDs.
use super::{Chips, Cluster, E, NO, YES};
use furiosa_opt_std::prelude::*;

type V = m![1#8];
type W = m![1#2];
type S = m![E #256];
type One = m![1#256];
type Track = DmTensor<i32, Chips, Cluster, One, m![E,1#2]>;
type Lane = DmTensor<i32, Chips, Cluster, S, W>;

pub(super) type Pairs = HbmTensor<i32, Chips, m![1]>;

axes![Target = 128];
type Dest = m![Target #256];
type All = DmTensor<i32, Chips, Cluster, Dest, m![E]>;

axes![Side = 2];
type Ordered = DmTensor<i32, Chips, Cluster, One, m![Capacity,1#2]>;
// At most 128 experts plus a full group for every extra 16 rows routed.
// For up to 256 rows with eight slots each, the total is less than 256
// (every expert must use a row to claim its first group). Decode uses
// eight-row groups and has at most 128 + (64*8 - 128)/8 = 176 groups.
axes![Capacity = 256];
pub(super) type ByteTable = HbmTensor<i32, Chips, m![Capacity]>;
pub(super) struct Transfers {
    pub(super) codes: ByteTable,
    pub(super) scales: ByteTable,
    pub(super) factors: ByteTable,
}
type Plan = (Pairs, Transfers, Lane);

type Stream<'l, Stage = stage::Tag, Stash = Fresh> = VectorTensor<
    'l,
    { Tu::Main },
    Stage,
    i32,
    Chips,
    Cluster,
    S,
    m![1],
    V,
    Stash,
    { stage::VeOrder::IntraFirst },
>;

/// Send one padded word per expert through the ring. Every slice receives
/// all 128 words in sender order, then packs adjacent words locally.
fn distribute(device: &mut Device, src: &Lane) -> All {
    let received: DmTensor<i32, Chips, Cluster, m![256], m![E]> = device
        .main
        .begin(src.view())
        .fetch::<m![1], W>()
        .switch::<m![256], m![E]>(SwitchConfig::CustomBroadcast { ring_size: 256 })
        .collect::<m![E], V>()
        .transpose::<m![E / 2], m![E%2#8]>()
        .commit_trim::<m![E % 2]>()
        .commit();
    // SAFETY: keep the first 128 identical copies on each active cluster.
    unsafe { received.reshape() }
}

// Prefix[e] = sum(count[j] for j <= e). A separate slice computes each
// boundary. No lane carries state between expert positions.
fn prefix(device: &mut Device, counts: &Lane, rank: &Lane) -> Lane {
    let values = distribute(device, counts);
    let order = distribute(device, rank);
    // SAFETY: target i and expert i occupy the same slice.
    let rank: VrfTensor<i32, Chips, Cluster, Dest, V> = unsafe { lane(device, rank).reshape() };
    let diff: All = device
        .main
        .begin(order.view())
        .fetch::<m![E / 8], m![E % 8]>()
        .collect::<m![E / 8], m![E % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &rank)
        .vector_final()
        .commit_trim::<m![E % 8]>()
        .commit();
    let payload: VrfTensor<i32, Chips, Cluster, Dest, m![E]> = device
        .sub
        .begin(values.view())
        .fetch::<m![E / 8], m![E % 8]>()
        .collect::<m![E / 8], m![E % 8]>()
        .to_vrf();
    let limits: DmTensor<i32, Chips, Cluster, Dest, W> = device
        .main
        .begin(diff.view())
        .fetch::<m![E / 8], m![E % 8]>()
        .collect::<m![E / 8], m![E % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::rf(NO, &payload))
        .vector_narrow_split::<m![E / 4], m![E % 4]>()
        .vector_intra_slice_reduce::<E, m![1], m![1#4]>(IntraSliceReduceOpI32::AddSat)
        .vector_widen_pad::<V>()
        .vector_final()
        .commit_trim::<W>()
        .commit();
    // SAFETY: Target and E name the same 128 entries in the same order.
    unsafe { limits.reshape() }
}
fn iterations<const SHIFT: i32>(device: &mut Device, prefix: &Track) -> Pairs {
    let n: DmTensor<i32, Chips, Cluster, One, W> = device
        .main
        .begin(prefix.view().tile::<m![E], 1, m![E=1#E,1#2]>(E::SIZE - 1))
        .fetch::<m![1], W>()
        .collect::<m![1], V>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, const { (1 << SHIFT) - 1 })
        .vector_fxp(FxpBinaryOp::ArithRightShift, SHIFT)
        .vector_final()
        .commit_trim::<W>()
        .commit();
    n.to_hbm(&mut device.tdma)
}
pub(super) fn lane(device: &mut Device, values: &Lane) -> VrfTensor<i32, Chips, Cluster, S, V> {
    device
        .sub
        .begin(values.view())
        .fetch::<m![1], W>()
        .collect::<m![1], V>()
        .to_vrf()
}

/// For group g, count how many experts end at or before g. This gives
/// the owning expert directly, including when several experts are empty.
/// Slice i computes groups 2*i and 2*i+1 using rank[i] = 127-i.
/// Thus prefix[e] + 2*rank[i] < 255 + side iff prefix[e] <= 2*i + side.
fn inverse(device: &mut Device, values: All, rank: &Lane) -> Ordered {
    owners::<E>(device, values, rank)
}
fn owners<Width: AxisName>(
    device: &mut Device,
    values: DmTensor<i32, Chips, Cluster, Dest, m![Width]>,
    rank: &Lane,
) -> Ordered {
    let twice: Lane = device
        .main
        .begin(rank.view())
        .fetch::<m![1], W>()
        .collect::<m![1], V>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, 2)
        .vector_final()
        .commit_trim::<W>()
        .commit();
    // SAFETY: the 128 rank lanes correspond one-to-one to the targets.
    let r: VrfTensor<i32, Chips, Cluster, Dest, V> = unsafe { lane(device, &twice).reshape() };
    let diff: DmTensor<i32, Chips, Cluster, Dest, m![Width]> = device
        .main
        .begin(values.view())
        .fetch::<m![Width / 8], m![Width % 8]>()
        .collect::<m![Width / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, &r)
        .vector_final()
        .commit_trim::<m![Width % 8]>()
        .commit();
    let mut ids: DmTensor<i32, Chips, Cluster, Dest, m![Side,1#2]> = DmTensor::new();
    let mut bucket = |device: &mut Device, i: usize, threshold: i32| {
        device
            .main
            .begin(diff.view())
            .fetch::<m![Width / 8], m![Width % 8]>()
            .collect::<m![Width / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(threshold),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(YES, 1))
            .vector_narrow_split::<m![Width / 4], m![Width % 4]>()
            .vector_intra_slice_reduce::<Width, m![1], m![1#4]>(IntraSliceReduceOpI32::AddSat)
            .vector_widen_pad::<V>()
            .vector_final()
            .commit_trim::<W>()
            .commit_view(ids.view_mut().tile::<m![Side], 1, m![Side=1#{!}2,1#2]>(i));
    };
    bucket(device, 0, 255);
    bucket(device, 1, 256);
    let all: DmTensor<i32, Chips, Cluster, One, m![Target,Side,1#2]> = ids.to_dm(&mut device.tdma);
    // SAFETY: the two sides of each target occupy adjacent slots.
    let all: Ordered = unsafe { all.reshape() };
    // Each completed list contributes exactly 128. Mask it out,
    // mapping every unused slot to expert zero for safe lookahead.
    device
        .main
        .begin(all.view())
        .fetch::<m![Capacity], W>()
        .collect::<m![Capacity], V>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 127)
        .vector_final()
        .commit_trim::<W>()
        .commit()
}
fn bank<const WIDTH: i32>(device: &mut Device, ordered: &Ordered) -> ByteTable {
    let y: DmTensor<i32, Chips, Cluster, One, m![Capacity]> = device
        .main
        .begin(ordered.view())
        .fetch::<m![Capacity], W>()
        .collect::<m![Capacity], V>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, WIDTH)
        .vector_final()
        .transpose::<m![Capacity / 2], m![Capacity%2#8]>()
        .commit_trim::<m![Capacity % 2]>()
        .commit();
    y.to_hbm(&mut device.tdma)
}

/// Count compact work in units of eight or sixteen groups. Groups of eight
/// activation rows can execute an odd octet separately. Groups of
/// sixteen rows always run in full steps of sixteen experts.
/// The exclusive prefix in activation rows gives each expert a disjoint slab.
/// Counts and start offsets stay on the same slice as their expert.
pub(super) fn plan<const WIDTH: i32>(
    device: &mut Device,
    counts: &Lane,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> Plan {
    const {
        assert!(matches!(WIDTH, 4 | 8 | 16));
    }
    let rank: Lane = ranks.to_dm(&mut device.tdma);
    let total = prefix(device, counts, &rank);
    if const { WIDTH == 16 } {
        finish::<WIDTH, 4>(device, counts, &rank, &total)
    } else {
        finish::<WIDTH, 3>(device, counts, &rank, &total)
    }
}

fn transform<Stage: stage::Stage, Stash: StashState>(
    device: &mut Device,
    src: &Lane,
    f: impl for<'l> FnOnce(Stream<'l>) -> Stream<'l, Stage, Stash>,
) -> Lane {
    let input = device
        .main
        .begin(src.view())
        .fetch::<m![1], W>()
        .collect::<m![1], V>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero);
    f(input).vector_final().commit_trim::<W>().commit()
}
fn pairs(device: &mut Device, x: &Lane) -> Lane {
    transform(device, x, |v| {
        v.vector_fxp(FxpBinaryOp::ArithRightShift, 16)
    })
}
fn tails(device: &mut Device, x: &Lane) -> Lane {
    transform(device, x, |v| {
        v.vector_logic(LogicBinaryOpI32::BitAnd, 0xffff)
    })
}

// For 512 or 1,024 inputs, 64-row and 32-row packets both contain
// sixteen slots. With F pairs and T single tails, at least ceil((F+T)/16)
// packets and ceil((2F+T)/16) packets' worth of 32-row slots are needed.
// Their difference gives the number of large packets that attains both
// bounds. At 512 inputs, reserve a first large packet even if the difference
// is zero. This adds 16 units of row capacity but no extra weight packet.
// Fill large packets with pairs first, then tails. Any remaining pairs
// use two adjacent short slots apiece.
fn fit_long(device: &mut Device, counts: &Lane, totals: &Lane) -> (Lane, Lane) {
    // Broadcast F in the high word and T in the low word.
    let track: Track = totals.to_dm(&mut device.tdma);
    let all: DmTensor<i32, Chips, Cluster, One, W> = device
        .main
        .begin(track.view().tile::<m![E], 1, m![E=1#E,1#2]>(E::SIZE - 1))
        .fetch::<m![1], W>()
        .collect::<m![1], V>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<W>()
        .commit();
    let copies: DmTensor<i32, Chips, Cluster, m![1#2,128], W> = all
        .to_hbm::<m![1]>(&mut device.tdma)
        .to_dm(&mut device.tdma);
    // SAFETY: each of the 128 expert slices receives the same scalar.
    let copies: Lane = unsafe { copies.reshape() };
    // Before enforcing a nonempty first pass, the large capacity is
    // floor((F + ((F+T+15) mod 16))/16)*16.
    let full = pairs(device, &copies);
    let full = lane(device, &full);
    let sum = transform(device, &copies, |x| {
        x.vector_fxp(FxpBinaryOp::AddFxp, &full)
            .vector_clip(ClipBinaryOpI32::AddFxp, 15)
    });
    let spill = transform(device, &sum, |x| {
        x.vector_logic(LogicBinaryOpI32::BitAnd, 15)
    });
    // With 4,096 assignments, at least 64 slots are available to fill
    // the first 16. At 1,024 inputs there are already at least 64 pairs.
    let padded = transform(device, &spill, |x| {
        x.vector_fxp(FxpBinaryOp::AddFxp, &full)
            .vector_clip(ClipBinaryOpI32::Max, 16)
    });
    let cap = transform(device, &padded, |x| {
        x.vector_logic(LogicBinaryOpI32::BitAnd, -16)
    });
    let room = transform(device, &cap, |x| {
        x.vector_fxp(FxpBinaryOp::SubFxp, &full)
            .vector_clip(ClipBinaryOpI32::Max, 0)
    });
    let room = lane(device, &room);
    let cap = lane(device, &cap);
    let counts = lane(device, counts);
    let previous = transform(device, totals, |x| {
        x.vector_fxp(FxpBinaryOp::SubFxp, &counts)
    });

    // Apply the same rule to each inclusive and exclusive prefix. Moving
    // one tail to the pair field adds (2^16 - 1). Splitting one pair into
    // two tails subtracts (2^16 - 2). At most 15 pairs split, so the low
    // field is at most 128+2*15. All quantities fit in signed i32.
    let adjust = |device: &mut Device, packed: &Lane| {
        let large = pairs(device, packed);
        let small = tails(device, packed);
        let split = transform(device, &large, |x| {
            x.vector_fxp(FxpBinaryOp::SubFxp, &cap)
                .vector_clip(ClipBinaryOpI32::Max, 0)
        });
        let promoted = transform(device, &small, |x| {
            x.vector_clip(ClipBinaryOpI32::Min, &room)
        });
        let removed = transform(device, &split, |x| {
            x.vector_fxp(FxpBinaryOp::MulInt, (1 << 16) - 2)
        });
        let removed = lane(device, &removed);
        let change = transform(device, &promoted, |x| {
            x.vector_fxp(FxpBinaryOp::MulInt, (1 << 16) - 1)
                .vector_fxp(FxpBinaryOp::SubFxp, &removed)
        });
        let change = lane(device, &change);
        transform(device, packed, |x| {
            x.vector_fxp(FxpBinaryOp::AddFxp, &change)
        })
    };
    let next = adjust(device, totals);
    let previous = adjust(device, &previous);
    let previous = lane(device, &previous);
    let counts = transform(device, &next, |x| {
        x.vector_fxp(FxpBinaryOp::SubFxp, &previous)
    });
    (counts, next)
}

/// Count large groups and single tails in one prefix sum. The upper 16 bits
/// carry the number of large groups and the lower 16 bits carry the tails.
pub(super) fn split<const WIDTH: i32, const HALF: i32>(
    device: &mut Device,
    large: &Lane,
    singles: &Lane,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Plan, Plan, Lane) {
    const {
        assert!(WIDTH == 2 * HALF);
    }
    let rank: Lane = ranks.to_dm(&mut device.tdma);
    // Prefix sums cannot carry between fields. There are at most 128
    // single groups and at most 190 large groups across all experts.
    let lo = lane(device, singles);
    let counts = transform(device, large, |x| {
        x.vector_fxp(FxpBinaryOp::MulInt, 1 << 16)
            .vector_fxp(FxpBinaryOp::AddFxp, &lo)
    });
    let totals = prefix(device, &counts, &rank);
    if const { WIDTH == 64 } {
        let (counts, totals) = fit_long(device, &counts, &totals);
        let blocks = pairs(device, &totals);
        let small = tails(device, &totals);
        let large = pairs(device, &counts);
        let singles = tails(device, &counts);
        return (
            finish::<WIDTH, 4>(device, &large, &rank, &blocks),
            finish::<HALF, 4>(device, &singles, &rank, &small),
            large,
        );
    }
    // Retain the paired count at smaller widths. Only promote tails
    // that fit in vacant slots.
    let blocks = pairs(device, &totals);
    let tails = tails(device, &totals);
    // Space in the final step is (-large_count) mod 16, including zero when
    // there are no large groups. This cannot add a step.
    let track: Track = blocks.to_dm(&mut device.tdma);
    let free: DmTensor<i32, Chips, Cluster, One, W> = device
        .main
        .begin(track.view().tile::<m![E], 1, m![E=1#E,1#2]>(E::SIZE - 1))
        .fetch::<m![1], W>()
        .collect::<m![1], V>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, -1)
        .vector_final()
        .commit_trim::<W>()
        .commit();
    let free: DmTensor<i32, Chips, Cluster, One, W> = device
        .main
        .begin(free.view())
        .fetch::<m![1], W>()
        .collect::<m![1], V>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 15)
        .vector_final()
        .commit_trim::<W>()
        .commit();
    let copies: DmTensor<i32, Chips, Cluster, m![1#2,128], W> = free
        .to_hbm::<m![1]>(&mut device.tdma)
        .to_dm(&mut device.tdma);
    // SAFETY: each of the 128 expert slices receives the same scalar.
    let copies: Lane = unsafe { copies.reshape() };
    let room = lane(device, &copies);
    // Up to expert e, min(tail_prefix[e], space) tails move. For an
    // individual expert the increment is one exactly when it owns a
    // tail and its inclusive tail prefix does not exceed the space.
    let used = transform(device, &tails, |x| {
        x.vector_clip(ClipBinaryOpI32::Min, &room)
    });
    let excess = transform(device, &tails, |x| x.vector_fxp(FxpBinaryOp::SubFxp, &room));
    let promote: Lane = device
        .main
        .begin(excess.view())
        .fetch::<m![1], W>()
        .collect::<m![1], V>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(1),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::rf(YES, &lo))
        .vector_final()
        .commit_trim::<W>()
        .commit();
    let moved_prefix = lane(device, &used);
    let promoted = lane(device, &promote);
    // Keep both cumulative totals and per-expert counts consistent.
    let blocks = transform(device, &blocks, |x| {
        x.vector_fxp(FxpBinaryOp::AddFxp, &moved_prefix)
    });
    let tails = transform(device, &tails, |x| {
        x.vector_fxp(FxpBinaryOp::SubFxp, &moved_prefix)
    });
    let large = transform(device, large, |x| {
        x.vector_fxp(FxpBinaryOp::AddFxp, &promoted)
    });
    let singles = transform(device, singles, |x| {
        x.vector_fxp(FxpBinaryOp::SubFxp, &promoted)
    });
    (
        finish::<WIDTH, 4>(device, &large, &rank, &blocks),
        finish::<HALF, 4>(device, &singles, &rank, &tails),
        large,
    )
}

fn finish<const WIDTH: i32, const SHIFT: i32>(
    device: &mut Device,
    counts: &Lane,
    rank: &Lane,
    total: &Lane,
) -> Plan {
    let sums: Track = total.to_dm(&mut device.tdma);
    let n = iterations::<SHIFT>(device, &sums);
    let values = distribute(device, total);
    let ordered = inverse(device, values, rank);
    // Every projection has 6144 * 512 packed FP4 weights, one scale
    // per 16 weights, and a 32-byte reciprocal packet per expert.
    let transfers = transfers(device, &ordered);
    let count = lane(device, counts);
    let starts: Lane = device
        .main
        .begin(total.view())
        .fetch::<m![1], W>()
        .collect::<m![1], V>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &count)
        .vector_fxp(FxpBinaryOp::MulInt, WIDTH)
        .vector_final()
        .commit_trim::<W>()
        .commit();
    (n, transfers, starts)
}

// Concatenate three inclusive prefixes in decreasing width order. The
// offsets already include the lengths of the preceding lists, so owners()
// finds the expert within each list with one reduction modulo 128.
fn band_owners(device: &mut Device, values: All, rank: &Lane) -> Ordered {
    axes![Width = 384, Third = 3];
    type Full = DmTensor<i32, Chips, Cluster, Dest, m![Width]>;
    let mut fields = DmTensor::<i32, Chips, Cluster, Dest, m![Third, E]>::new();
    let mut unpack = |device: &mut Device, k: usize, offset: i32| {
        device
            .main
            .begin(values.view())
            .fetch::<m![E / 8], m![E % 8]>()
            .collect::<m![E / 8], m![E % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 1023 << offset)
            .vector_fxp(FxpBinaryOp::ArithRightShift, offset)
            .vector_final()
            .commit_trim::<m![E % 8]>()
            .commit_view(
                fields
                    .view_mut()
                    .tile::<m![Third], 1, m![Third=1#{!}3,E]>(k),
            );
    };
    unpack(device, 0, 0);
    unpack(device, 1, 10);
    unpack(device, 2, 20);
    // SAFETY: flatten the three consecutive lists of 128 ends.
    let all: Full = unsafe { fields.reshape() };
    owners::<Width>(device, all, rank)
}

/// Group 1,024 routed inputs in bands of 32. Count 96-row groups in
/// the low ten bits, 64-row groups in the next ten and 32-row groups
/// in the high field. Each expert has at most one shorter group.
/// Across 128 experts, at most (8192 + 128*95)/96 = 212 groups
/// are live, so each field holds its prefix without a carry.
pub(super) fn plan_bands(
    device: &mut Device,
    units: &Lane,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (Pairs, Transfers, Lane, Lane, Lane) {
    let rank: Lane = ranks.to_dm(&mut device.tdma);
    // floor(43*u/128) equals floor(u/3) for 0 <= u <= 32.
    let large = transform(device, units, |v| {
        v.vector_fxp(FxpBinaryOp::MulInt, 43)
            .vector_fxp(FxpBinaryOp::ArithRightShift, 7)
    });
    let used = transform(device, &large, |v| v.vector_fxp(FxpBinaryOp::MulInt, 3));
    let consumed = lane(device, &used);
    let rem = transform(device, units, |v| {
        v.vector_fxp(FxpBinaryOp::SubFxp, &consumed)
    });
    let mid = transform(device, &rem, |v| {
        v.vector_fxp(FxpBinaryOp::ArithRightShift, 1)
            .vector_fxp(FxpBinaryOp::MulInt, 1024)
    });
    let small = transform(device, &rem, |v| {
        v.vector_logic(LogicBinaryOpI32::BitAnd, 1)
            .vector_fxp(FxpBinaryOp::MulInt, 1 << 20)
    });
    let medium = lane(device, &mid);
    let little = lane(device, &small);
    let counts = transform(device, &large, |v| {
        v.vector_fxp(FxpBinaryOp::AddFxp, &medium)
            .vector_clip(ClipBinaryOpI32::AddFxp, &little)
    });
    let totals = prefix(device, &counts, &rank);
    let track: Track = totals.to_dm(&mut device.tdma);
    let count = iterations::<0>(device, &track);
    let copies = broadcast_count(device, &count);
    // In the upper fields add the total number of preceding groups.
    let base3 = transform(device, &copies, |v| {
        v.vector_logic(LogicBinaryOpI32::BitAnd, 1023)
            .vector_fxp(FxpBinaryOp::MulInt, (1 << 10) + (1 << 20))
    });
    let base2 = transform(device, &copies, |v| {
        v.vector_logic(LogicBinaryOpI32::BitAnd, 1023 << 10)
            .vector_fxp(FxpBinaryOp::MulInt, 1 << 10)
    });
    let base3 = lane(device, &base3);
    let base2 = lane(device, &base2);
    let ends = transform(device, &totals, |v| {
        v.vector_fxp(FxpBinaryOp::AddFxp, &base3)
            .vector_clip(ClipBinaryOpI32::AddFxp, &base2)
    });
    let values = distribute(device, &ends);
    let ordered = band_owners(device, values, &rank);
    let transfers = transfers(device, &ordered);
    // The input lookup uses a stride of 96 rows even for the short
    // groups. Subtracting span from a one-based rank makes it positive
    // precisely when it selects the short group at tail.
    let span = transform(device, &large, |v| v.vector_fxp(FxpBinaryOp::MulInt, 96));
    let end = transform(device, &ends, |v| {
        v.vector_logic(LogicBinaryOpI32::BitAnd, 1023)
            .vector_fxp(FxpBinaryOp::MulInt, 96)
    });
    let last = transform(device, &ends, |v| {
        v.vector_fxp(FxpBinaryOp::ArithRightShift, 20)
    });
    let med = transform(device, &ends, |v| {
        v.vector_fxp(FxpBinaryOp::ArithRightShift, 10)
    });
    let med = transform(device, &med, |v| {
        v.vector_logic(LogicBinaryOpI32::BitAnd, 1023)
    });
    let medium_end = lane(device, &med);
    let small_end = lane(device, &last);
    let tail: Lane = device
        .main
        .begin(mid.view())
        .fetch::<m![1], W>()
        .collect::<m![1], V>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::rf(YES, &medium_end))
        .vector_fxp(FxpBinaryOp::AddFxp, Branched::rf(NO, &small_end))
        .vector_fxp(FxpBinaryOp::MulInt, 96)
        .vector_clip(ClipBinaryOpI32::AddFxp, -96)
        .vector_final()
        .commit_trim::<W>()
        .commit();
    (count, transfers, span, end, tail)
}

// Number of slots in all packets with at least three or two bands,
// including every group promoted to fill a packet of sixteen.
pub(super) fn band_limits(device: &mut Device, count: &Pairs) -> (Lane, Lane) {
    let copies = broadcast_count(device, count);
    let f = transform(device, &copies, |v| {
        v.vector_logic(LogicBinaryOpI32::BitAnd, 1023)
            .vector_fxp(FxpBinaryOp::AddFxp, 15)
    });
    let first = transform(device, &f, |v| {
        v.vector_logic(LogicBinaryOpI32::BitAnd, -16)
    });
    let f = lane(device, &f);
    let x = transform(device, &copies, |v| {
        v.vector_fxp(FxpBinaryOp::ArithRightShift, 10)
    });
    let y = transform(device, &x, |v| {
        v.vector_logic(LogicBinaryOpI32::BitAnd, 1023)
            .vector_fxp(FxpBinaryOp::AddFxp, &f)
    });
    let second = transform(device, &y, |v| {
        v.vector_logic(LogicBinaryOpI32::BitAnd, -16)
    });
    (first, second)
}

fn transfers(device: &mut Device, ordered: &Ordered) -> Transfers {
    Transfers {
        codes: bank::<1572864>(device, ordered),
        scales: bank::<196608>(device, ordered),
        factors: bank::<32>(device, ordered),
    }
}

fn broadcast_count(device: &mut Device, count: &Pairs) -> Lane {
    let copies: DmTensor<i32, Chips, Cluster, m![1#2,128], W> = count.to_dm(&mut device.tdma);
    // SAFETY: every expert slice receives the same scalar.
    unsafe { copies.reshape() }
}
