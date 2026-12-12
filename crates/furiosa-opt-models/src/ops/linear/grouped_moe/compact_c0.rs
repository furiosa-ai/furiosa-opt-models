//! Token-compacted, pipelined 2-cluster `C0` wave engine for [`super::GroupedSwiGlu`].

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

use super::swiglu::{ExpertBatched, GroupedSwiGlu};
use crate::ops::linear::{
    KeptOutputs, Linear, PackedTile,
    rows::grouped::{C0Cluster, C0Kept, C0KeptDm, C0Rows, can_c0_wave},
};
use crate::ops::routing::Compaction;
use crate::ops::swiglu::{GateUp, rows::swiglu_c0_to_down_dm};
use crate::tensor::form::{fp8, grouped::Packets};

axes![Lane = 2];

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const NOT_MATCHED: TagGuard = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);

type CompactCl = m![1 # 2];
type CompactSl<E> = m![E # 256];
type PackedVec<D, E, N, C> = DmTensor<D, C, CompactCl, CompactSl<E>, m![N / 8, N % 8]>;
type PackedOp<D, E, N, C> = VrfTensor<D, C, CompactCl, CompactSl<E>, m![N / 8, N % 8]>;

#[derive(Clone, Debug)]
struct ConstLen<const K: usize>;

impl<const K: usize> AxisName for ConstLen<K> {
    const NAME: Ident = Ident::new("CompactConstLen");
    const SIZE: usize = K;
}

type Cl<const K: usize> = Symbol<ConstLen<K>>;

#[derive(Clone, Debug)]
struct RowsPlus<R, const W: usize>(PhantomData<R>);

impl<R: AxisName, const W: usize> AxisName for RowsPlus<R, W> {
    const NAME: Ident = Ident::new("CompactRowsPlus");
    const SIZE: usize = R::SIZE + W;
}

#[derive(Clone, Debug)]
struct MaxWaves<R, const W: usize>(PhantomData<R>);

impl<R: AxisName, const W: usize> AxisName for MaxWaves<R, W> {
    const NAME: Ident = Ident::new("CompactMaxWaves");
    const SIZE: usize = {
        assert!(W > 0 && W.is_power_of_two() && R::SIZE.is_multiple_of(W));
        R::SIZE / W
    };
}

#[derive(Clone, Debug)]
struct WaveAxis<const W: usize>;

impl<const W: usize> AxisName for WaveAxis<W> {
    const NAME: Ident = Ident::new("CompactWave");
    const SIZE: usize = W;
}

#[derive(Clone, Debug)]
struct AccRowsPerSlice<R>(PhantomData<R>);

impl<R: AxisName> AxisName for AccRowsPerSlice<R> {
    const NAME: Ident = Ident::new("CompactAccRowsPerSlice");
    const SIZE: usize = {
        assert!(R::SIZE >= 128 && R::SIZE.is_multiple_of(128));
        R::SIZE / 128
    };
}

#[derive(Clone, Debug)]
struct OneSlice;

impl AxisName for OneSlice {
    const NAME: Ident = Ident::new("CompactOneSlice");
    const SIZE: usize = 1;
}

type Rp<R, const W: usize> = Symbol<RowsPlus<R, W>>;
type Mw<R, const W: usize> = Symbol<MaxWaves<R, W>>;
type Wa<const W: usize> = Symbol<WaveAxis<W>>;
type Arps<R> = Symbol<AccRowsPerSlice<R>>;

pub(crate) const fn can_compact_c0<
    Hidden: AxisName,
    Intermediate: AxisName,
    Rows: AxisName,
    Tile: AxisName,
    const W: usize,
>() -> bool {
    can_c0_wave::<Hidden, GateUp<Intermediate>, Rows, Tile>()
        && can_c0_wave::<Intermediate, Hidden, Rows, Tile>()
        && Rows::SIZE >= 128
        && Rows::SIZE <= 512
        && Rows::SIZE.is_power_of_two()
        && W >= 8
        && W.is_power_of_two()
        && W <= 64
        && Rows::SIZE.is_multiple_of(W)
        && Hidden::SIZE.is_multiple_of(256)
        && (Hidden::SIZE / 4) * 4 + 256 <= crate::specialize::VRF
        && 8 * KeptOutputs::<Intermediate, Hidden, Rows>::SIZE * 4 + 256 <= crate::specialize::VRF
}

fn fill_packed<E: AxisName, N: AxisName, Chips: M>(
    device: &mut Device,
    src: &PackedVec<i32, E, N, Chips>,
    fill: i32,
) -> PackedVec<i32, E, N, Chips> {
    if fill == 0 {
        device
            .main
            .begin(src.view())
            .fetch::<m![N / 8], m![N % 8]>()
            .collect::<m![N / 8], m![N % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_final()
            .commit_trim::<m![N % 8]>()
            .commit()
    } else {
        device
            .main
            .begin(src.view())
            .fetch::<m![N / 8], m![N % 8]>()
            .collect::<m![N / 8], m![N % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(LogicBinaryOpI32::BitOr, fill)
            .vector_final()
            .commit_trim::<m![N % 8]>()
            .commit()
    }
}

fn copy_dm_pow2<
    D: MaterializableScalar,
    Chips: M,
    E: AxisName,
    Axis: M + Count,
    Inner: M,
    const K: usize,
>(
    device: &mut Device,
    src: &DmTensorView<'_, D, Chips, CompactCl, CompactSl<E>, m![{ Axis }, { Inner }]>,
    dst: &mut DmTensor<D, Chips, CompactCl, CompactSl<E>, m![{ Axis }, { Inner }]>,
    src_off: usize,
    dst_off: usize,
) {
    src.tile::<Axis, K, m![{ Axis } = ({ Cl<K> }) # ({ Axis }), { Inner }]>(src_off)
        .to_dm_view(
            &mut device.tdma,
            dst.view_mut()
                .tile::<Axis, K, m![{ Axis } = ({ Cl<K> }) #{!} ({ Axis }), { Inner }]>(dst_off),
        );
}

fn try_copy_dm_exact<
    D: MaterializableScalar,
    Chips: M,
    E: AxisName,
    Axis: M + Count,
    Inner: M,
    const AXIS: usize,
    const K: usize,
>(
    device: &mut Device,
    (src, dst): (
        &DmTensorView<'_, D, Chips, CompactCl, CompactSl<E>, m![{ Axis }, { Inner }]>,
        &mut DmTensor<D, Chips, CompactCl, CompactSl<E>, m![{ Axis }, { Inner }]>,
    ),
    (src_off, dst_off, rem): (usize, usize, usize),
) -> bool {
    if const { Axis::SIZE == AXIS } && rem == K {
        copy_dm_pow2::<D, Chips, E, Axis, Inner, K>(device, src, dst, src_off, dst_off);
        true
    } else {
        false
    }
}

fn step_copy_dm<
    D: MaterializableScalar,
    Chips: M,
    E: AxisName,
    Axis: M + Count,
    Inner: M,
    const K: usize,
>(
    device: &mut Device,
    (src, dst): (
        &DmTensorView<'_, D, Chips, CompactCl, CompactSl<E>, m![{ Axis }, { Inner }]>,
        &mut DmTensor<D, Chips, CompactCl, CompactSl<E>, m![{ Axis }, { Inner }]>,
    ),
    (src_off, dst_off, rem): (&mut usize, &mut usize, &mut usize),
) {
    if const { Axis::SIZE >= K } && *rem >= K {
        copy_dm_pow2::<D, Chips, E, Axis, Inner, K>(device, src, dst, *src_off, *dst_off);
        *src_off += K;
        *dst_off += K;
        *rem -= K;
    }
}

fn copy_dm_span<D: MaterializableScalar, Chips: M, E: AxisName, Axis: M + Count, Inner: M>(
    device: &mut Device,
    src: &DmTensorView<'_, D, Chips, CompactCl, CompactSl<E>, m![{ Axis }, { Inner }]>,
    dst: &mut DmTensor<D, Chips, CompactCl, CompactSl<E>, m![{ Axis }, { Inner }]>,
    mut src_off: usize,
    mut dst_off: usize,
    mut rem: usize,
) {
    let exact = try_copy_dm_exact::<D, Chips, E, Axis, Inner, 512, 511>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 256, 255>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 256, 254>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 128, 127>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 128, 126>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 64, 63>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 64, 62>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 64, 60>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 64, 56>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 64, 48>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 32, 31>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 32, 30>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 32, 28>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 32, 24>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 16, 15>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 16, 14>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, E, Axis, Inner, 16, 12>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    );
    if exact {
        return;
    }
    step_copy_dm::<D, Chips, E, Axis, Inner, 256>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    step_copy_dm::<D, Chips, E, Axis, Inner, 128>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    step_copy_dm::<D, Chips, E, Axis, Inner, 64>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    step_copy_dm::<D, Chips, E, Axis, Inner, 32>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    step_copy_dm::<D, Chips, E, Axis, Inner, 16>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    step_copy_dm::<D, Chips, E, Axis, Inner, 8>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    step_copy_dm::<D, Chips, E, Axis, Inner, 4>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    step_copy_dm::<D, Chips, E, Axis, Inner, 2>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    step_copy_dm::<D, Chips, E, Axis, Inner, 1>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    let _ = (src_off, dst_off, rem);
}

fn shift_packed<N: AxisName, E: AxisName, Chips: M, const STEP: usize>(
    device: &mut Device,
    src: &PackedVec<i32, E, N, Chips>,
    fill: i32,
    left: bool,
) -> PackedVec<i32, E, N, Chips> {
    if const { STEP >= N::SIZE } {
        return fill_packed(device, src, fill);
    }
    if const { STEP == 1 } {
        // SAFETY: `(N / 8, N % 8)` and `(N / 2, N % 2)` share identical contiguous i32 layout.
        let pairs_in: DmTensorView<'_, i32, Chips, CompactCl, CompactSl<E>, m![N / 2, N % 2]> =
            unsafe { src.view().reshape() };
        let unpacked: DmTensor<i32, Chips, CompactCl, CompactSl<E>, m![N / 2, N % 2, 1 # 2]> =
            device
                .main
                .begin(pairs_in)
                .fetch::<m![N / 2], m![N % 2]>()
                .collect::<m![N / 2], m![N % 2 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .transpose::<m![N / 2, N % 2], m![1 # 8]>()
                .commit_trim::<m![1 # 2]>()
                .commit();
        // SAFETY: `(N / 2, N % 2)` flattens directly to `N`.
        let flat_in: DmTensorView<'_, i32, Chips, CompactCl, CompactSl<E>, m![N, 1 # 2]> =
            unsafe { unpacked.view().reshape() };
        let mut flat_out: DmTensor<i32, Chips, CompactCl, CompactSl<E>, m![N, 1 # 2]> = if fill == 0
        {
            device
                .main
                .begin(flat_in.clone())
                .fetch::<m![N], m![1 # 2]>()
                .collect::<m![N], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit()
        } else {
            device
                .main
                .begin(flat_in.clone())
                .fetch::<m![N], m![1 # 2]>()
                .collect::<m![N], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, fill)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit()
        };
        let (src_start, dst_start) = if left { (1, 0) } else { (0, 1) };
        copy_dm_span::<i32, Chips, E, m![N], m![1 # 2]>(
            device,
            &flat_in,
            &mut flat_out,
            src_start,
            dst_start,
            N::SIZE - 1,
        );
        let repacked: DmTensor<i32, Chips, CompactCl, CompactSl<E>, m![N / 2, N % 2]> = device
            .main
            .begin(flat_out.view())
            .fetch::<m![N], m![1 # 2]>()
            .collect::<m![N], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .transpose::<m![N / 2], m![N % 2 # 8]>()
            .commit_trim::<m![N % 2]>()
            .commit();
        // SAFETY: `(N / 2, N % 2)` and `(N / 8, N % 8)` share identical contiguous i32 layout.
        unsafe { repacked.reshape() }
    } else if const { STEP < 8 } {
        let out = fill_packed(device, src, fill);
        // SAFETY: `(N / 8, N % 8)` and `(N / 2, N % 2)` share identical contiguous i32 layout.
        let src_p: DmTensorView<'_, i32, Chips, CompactCl, CompactSl<E>, m![N / 2, N % 2]> =
            unsafe { src.view().reshape() };
        // SAFETY: `(N / 8, N % 8)` and `(N / 2, N % 2)` share identical contiguous i32 layout.
        let mut out_p: DmTensor<i32, Chips, CompactCl, CompactSl<E>, m![N / 2, N % 2]> =
            unsafe { out.reshape() };
        let k = const { STEP / 2 };
        let (src_start, dst_start) = if left { (k, 0) } else { (0, k) };
        copy_dm_span::<i32, Chips, E, m![N / 2], m![N % 2]>(
            device,
            &src_p,
            &mut out_p,
            src_start,
            dst_start,
            N::SIZE / 2 - k,
        );
        // SAFETY: Inverse of the `(N / 2, N % 2)` reshape above.
        unsafe { out_p.reshape() }
    } else {
        let mut out = fill_packed(device, src, fill);
        let k = const { STEP / 8 };
        let (src_start, dst_start) = if left { (k, 0) } else { (0, k) };
        copy_dm_span::<i32, Chips, E, m![N / 8], m![N % 8]>(
            device,
            &src.view(),
            &mut out,
            src_start,
            dst_start,
            N::SIZE / 8 - k,
        );
        out
    }
}

fn prefix_scan_step<N: AxisName, E: AxisName, Chips: M, const STEP: usize>(
    device: &mut Device,
    s: PackedVec<i32, E, N, Chips>,
) -> PackedVec<i32, E, N, Chips> {
    if const { STEP < N::SIZE } {
        let shifted = shift_packed::<N, E, Chips, STEP>(device, &s, 0, false);
        let sh_vrf: PackedOp<i32, E, N, Chips> = device
            .sub
            .begin(shifted.view())
            .fetch::<m![N / 8], m![N % 8]>()
            .collect::<m![N / 8], m![N % 8]>()
            .to_vrf();
        device
            .main
            .begin(s.view())
            .fetch::<m![N / 8], m![N % 8]>()
            .collect::<m![N / 8], m![N % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, &sh_vrf)
            .vector_final()
            .commit_trim::<m![N % 8]>()
            .commit()
    } else {
        s
    }
}

fn exclusive_prefix_sum<N: AxisName, E: AxisName, Chips: M>(
    device: &mut Device,
    vals: &PackedVec<i32, E, N, Chips>,
) -> PackedVec<i32, E, N, Chips> {
    let s = shift_packed::<N, E, Chips, 1>(device, vals, 0, false);
    let s = prefix_scan_step::<N, E, Chips, 1>(device, s);
    let s = prefix_scan_step::<N, E, Chips, 2>(device, s);
    let s = prefix_scan_step::<N, E, Chips, 4>(device, s);
    let s = prefix_scan_step::<N, E, Chips, 8>(device, s);
    let s = prefix_scan_step::<N, E, Chips, 16>(device, s);
    let s = prefix_scan_step::<N, E, Chips, 32>(device, s);
    let s = prefix_scan_step::<N, E, Chips, 64>(device, s);
    let s = prefix_scan_step::<N, E, Chips, 128>(device, s);
    prefix_scan_step::<N, E, Chips, 256>(device, s)
}

fn butterfly_step_pair<N: AxisName, E: AxisName, Chips: M, const STEP: usize>(
    device: &mut Device,
    state: PackedVec<i32, E, N, Chips>,
    payload: Option<PackedVec<i32, E, N, Chips>>,
) -> (
    PackedVec<i32, E, N, Chips>,
    Option<PackedVec<i32, E, N, Chips>>,
) {
    if const { STEP >= N::SIZE } {
        return (state, payload);
    }
    let bit: PackedVec<i32, E, N, Chips> = device
        .main
        .begin(state.view())
        .fetch::<m![N / 8], m![N % 8]>()
        .collect::<m![N / 8], m![N % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(
            LogicBinaryOpI32::BitAnd,
            Branched::imm(MATCHED, 0).imm(NOT_MATCHED, STEP as i32),
        )
        .vector_final()
        .commit_trim::<m![N % 8]>()
        .commit();
    let state_vrf: PackedOp<i32, E, N, Chips> = device
        .sub
        .begin(state.view())
        .fetch::<m![N / 8], m![N % 8]>()
        .collect::<m![N / 8], m![N % 8]>()
        .to_vrf();
    let move_state: PackedVec<i32, E, N, Chips> = device
        .main
        .begin(bit.view())
        .fetch::<m![N / 8], m![N % 8]>()
        .collect::<m![N / 8], m![N % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(MATCHED, -1).rf(NOT_MATCHED, &state_vrf),
        )
        .vector_final()
        .commit_trim::<m![N % 8]>()
        .commit();
    let stay_state: PackedVec<i32, E, N, Chips> = device
        .main
        .begin(bit.view())
        .fetch::<m![N / 8], m![N % 8]>()
        .collect::<m![N / 8], m![N % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(NOT_MATCHED, -1).rf(MATCHED, &state_vrf),
        )
        .vector_final()
        .commit_trim::<m![N % 8]>()
        .commit();
    let moved_state = shift_packed::<N, E, Chips, STEP>(device, &move_state, -1, true);
    let mv_vrf: PackedOp<i32, E, N, Chips> = device
        .sub
        .begin(moved_state.view())
        .fetch::<m![N / 8], m![N % 8]>()
        .collect::<m![N / 8], m![N % 8]>()
        .to_vrf();
    let next_state: PackedVec<i32, E, N, Chips> = device
        .main
        .begin(stay_state.view())
        .fetch::<m![N / 8], m![N % 8]>()
        .collect::<m![N / 8], m![N % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpI32::Max, &mv_vrf)
        .vector_final()
        .commit_trim::<m![N % 8]>()
        .commit();

    let next_payload = payload.map(|pl| {
        let pl_vrf: PackedOp<i32, E, N, Chips> = device
            .sub
            .begin(pl.view())
            .fetch::<m![N / 8], m![N % 8]>()
            .collect::<m![N / 8], m![N % 8]>()
            .to_vrf();
        let move_pl: PackedVec<i32, E, N, Chips> = device
            .main
            .begin(bit.view())
            .fetch::<m![N / 8], m![N % 8]>()
            .collect::<m![N / 8], m![N % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(MATCHED, 0).rf(NOT_MATCHED, &pl_vrf),
            )
            .vector_final()
            .commit_trim::<m![N % 8]>()
            .commit();
        let stay_pl: PackedVec<i32, E, N, Chips> = device
            .main
            .begin(bit.view())
            .fetch::<m![N / 8], m![N % 8]>()
            .collect::<m![N / 8], m![N % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(NOT_MATCHED, 0).rf(MATCHED, &pl_vrf),
            )
            .vector_final()
            .commit_trim::<m![N % 8]>()
            .commit();
        let moved_pl = shift_packed::<N, E, Chips, STEP>(device, &move_pl, 0, true);
        let mv_pl_vrf: PackedOp<i32, E, N, Chips> = device
            .sub
            .begin(moved_pl.view())
            .fetch::<m![N / 8], m![N % 8]>()
            .collect::<m![N / 8], m![N % 8]>()
            .to_vrf();
        device
            .main
            .begin(stay_pl.view())
            .fetch::<m![N / 8], m![N % 8]>()
            .collect::<m![N / 8], m![N % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitOr, &mv_pl_vrf)
            .vector_final()
            .commit_trim::<m![N % 8]>()
            .commit()
    });
    (next_state, next_payload)
}

fn compact_butterfly<N: AxisName, E: AxisName, Chips: M>(
    device: &mut Device,
    mut state: PackedVec<i32, E, N, Chips>,
    mut payload: Option<PackedVec<i32, E, N, Chips>>,
) -> (
    PackedVec<i32, E, N, Chips>,
    Option<PackedVec<i32, E, N, Chips>>,
) {
    (state, payload) = butterfly_step_pair::<N, E, Chips, 1>(device, state, payload);
    (state, payload) = butterfly_step_pair::<N, E, Chips, 2>(device, state, payload);
    (state, payload) = butterfly_step_pair::<N, E, Chips, 4>(device, state, payload);
    (state, payload) = butterfly_step_pair::<N, E, Chips, 8>(device, state, payload);
    (state, payload) = butterfly_step_pair::<N, E, Chips, 16>(device, state, payload);
    (state, payload) = butterfly_step_pair::<N, E, Chips, 32>(device, state, payload);
    (state, payload) = butterfly_step_pair::<N, E, Chips, 64>(device, state, payload);
    (state, payload) = butterfly_step_pair::<N, E, Chips, 128>(device, state, payload);
    (state, payload) = butterfly_step_pair::<N, E, Chips, 256>(device, state, payload);
    (state, payload)
}

struct CompactedWaves<LocalExperts: AxisName, Rows: AxisName, Chips: M, const W: usize> {
    gather_x: HbmTensor<i32, Chips, m![LocalExperts, { Mw<Rows, W> }, { Wa<W> }]>,
    gather_acc: HbmTensor<i32, Chips, m![LocalExperts, { Mw<Rows, W> }, { Wa<W> }]>,
    scatter_acc: HbmTensor<i32, Chips, m![LocalExperts, { Mw<Rows, W> }, { Wa<W> }]>,
    wave_weights: HbmTensor<f32, Chips, m![LocalExperts, { Mw<Rows, W> }, { Wa<W> }, 1 # 2]>,
    active_meta: HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>,
}

fn compact_rows_to_waves<
    LocalExperts: AxisName,
    Rows: AxisName,
    Hidden: AxisName,
    Chips: M,
    const W: usize,
>(
    device: &mut Device,
    row_weights: &HbmTensor<f32, Chips, m![LocalExperts, Rows, 1 # 2]>,
    counts: &HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>,
) -> CompactedWaves<LocalExperts, Rows, Chips, W> {
    let rw_dm: DmTensor<f32, Chips, CompactCl, CompactSl<LocalExperts>, m![Rows, 1 # 2]> =
        row_weights.to_dm(&mut device.tdma);
    let wt_pk_2: DmTensor<f32, Chips, CompactCl, CompactSl<LocalExperts>, m![Rows / 2, Rows % 2]> =
        device
            .main
            .begin(rw_dm.view())
            .fetch::<m![Rows], m![1 # 2]>()
            .collect::<m![Rows], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .transpose::<m![Rows / 2], m![Rows % 2 # 8]>()
            .commit_trim::<m![Rows % 2]>()
            .commit();
    // SAFETY: `(Rows / 2, Rows % 2)` and `(Rows / 8, Rows % 8)` share identical contiguous f32 layout.
    let wt_pk: PackedVec<f32, LocalExperts, Rows, Chips> = unsafe { wt_pk_2.reshape() };
    let wt_bits: PackedVec<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(wt_pk.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_reinterpret::<i32>()
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();

    let abs_wt: PackedVec<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(wt_bits.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0x7FFF_FFFF)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();

    let act: PackedVec<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(abs_wt.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(MATCHED, 0).imm(NOT_MATCHED, 1),
        )
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();

    let dst = exclusive_prefix_sum::<Rows, LocalExperts, Chips>(device, &act);
    let ones = fill_packed(device, &act, 1);
    let row_ids = exclusive_prefix_sum::<Rows, LocalExperts, Chips>(device, &ones);

    let dst_vrf: PackedOp<i32, LocalExperts, Rows, Chips> = device
        .sub
        .begin(dst.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let delta: PackedVec<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(row_ids.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &dst_vrf)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let delta_vrf: PackedOp<i32, LocalExperts, Rows, Chips> = device
        .sub
        .begin(delta.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let packed_id: PackedVec<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(row_ids.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::LeftShift, 9)
        .vector_fxp(FxpBinaryOp::AddFxp, &delta_vrf)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let packed_id_vrf: PackedOp<i32, LocalExperts, Rows, Chips> = device
        .sub
        .begin(packed_id.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let state0: PackedVec<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(act.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(MATCHED, -1).rf(NOT_MATCHED, &packed_id_vrf),
        )
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let wt_vrf: PackedOp<i32, LocalExperts, Rows, Chips> = device
        .sub
        .begin(wt_bits.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let wt_clean0: PackedVec<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(act.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(MATCHED, 0).rf(NOT_MATCHED, &wt_vrf),
        )
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();

    let (state, wt_comp_opt) =
        compact_butterfly::<Rows, LocalExperts, Chips>(device, state0, Some(wt_clean0));
    let wt_comp = wt_comp_opt.unwrap();

    let x_row_bytes = const { (Hidden::SIZE * size_of::<bf16>()) as i32 };
    let acc_row_bytes = const { (Hidden::SIZE * size_of::<f32>()) as i32 };

    let raw_row: PackedVec<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(state.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::ArithRightShift, 9)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let raw_row_vrf: PackedOp<i32, LocalExperts, Rows, Chips> = device
        .sub
        .begin(raw_row.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let src_row: PackedVec<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(state.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(MATCHED, 0).rf(NOT_MATCHED, &raw_row_vrf),
        )
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();

    let gx_dm: PackedVec<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(src_row.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, x_row_bytes)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let ga_dm: PackedVec<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(src_row.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, acc_row_bytes)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let trash_off: PackedVec<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(row_ids.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, const { (W - 1) as i32 })
        .vector_fxp(FxpBinaryOp::AddFxp, const { Rows::SIZE as i32 })
        .vector_fxp(FxpBinaryOp::MulInt, acc_row_bytes)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let ga_vrf: PackedOp<i32, LocalExperts, Rows, Chips> = device
        .sub
        .begin(ga_dm.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let trash_vrf: PackedOp<i32, LocalExperts, Rows, Chips> = device
        .sub
        .begin(trash_off.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let sa_valid: PackedVec<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(state.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(MATCHED, 0).rf(NOT_MATCHED, &ga_vrf),
        )
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let sa_trash: PackedVec<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(state.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(NOT_MATCHED, 0).rf(MATCHED, &trash_vrf),
        )
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let sa_trash_vrf: PackedOp<i32, LocalExperts, Rows, Chips> = device
        .sub
        .begin(sa_trash.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let sa_dm: PackedVec<i32, LocalExperts, Rows, Chips> = device
        .main
        .begin(sa_valid.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitOr, &sa_trash_vrf)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();

    let mut gather_x: HbmTensor<i32, Chips, m![LocalExperts, { Mw<Rows, W> }, { Wa<W> }]> =
        HbmTensor::new();
    let mut gather_acc: HbmTensor<i32, Chips, m![LocalExperts, { Mw<Rows, W> }, { Wa<W> }]> =
        HbmTensor::new();
    let mut scatter_acc: HbmTensor<i32, Chips, m![LocalExperts, { Mw<Rows, W> }, { Wa<W> }]> =
        HbmTensor::new();
    // SAFETY: `(Rows / 8, Rows % 8)` reshapes identically to `(Rows / W, W)`.
    unsafe {
        gx_dm
            .view()
            .reshape::<Chips, CompactCl, CompactSl<LocalExperts>, m![{ Mw<Rows, W> }, { Wa<W> }]>()
            .to_hbm_view(&mut device.tdma, gather_x.view_mut());
        ga_dm
            .view()
            .reshape::<Chips, CompactCl, CompactSl<LocalExperts>, m![{ Mw<Rows, W> }, { Wa<W> }]>()
            .to_hbm_view(&mut device.tdma, gather_acc.view_mut());
        sa_dm
            .view()
            .reshape::<Chips, CompactCl, CompactSl<LocalExperts>, m![{ Mw<Rows, W> }, { Wa<W> }]>()
            .to_hbm_view(&mut device.tdma, scatter_acc.view_mut());
    }

    // SAFETY: `(Rows / 8, Rows % 8)` and `(Rows / 2, Rows % 2)` share identical contiguous i32 layout.
    let wt_comp_p: DmTensorView<
        '_,
        i32,
        Chips,
        CompactCl,
        CompactSl<LocalExperts>,
        m![Rows / 2, Rows % 2],
    > = unsafe { wt_comp.view().reshape() };
    let wt_unpacked: DmTensor<
        f32,
        Chips,
        CompactCl,
        CompactSl<LocalExperts>,
        m![Rows / 2, Rows % 2, 1 # 2],
    > = device
        .main
        .begin(wt_comp_p)
        .fetch::<m![Rows / 2], m![Rows % 2]>()
        .collect::<m![Rows / 2], m![Rows % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_reinterpret::<f32>()
        .vector_final()
        .transpose::<m![Rows / 2, Rows % 2], m![1 # 8]>()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let mut wave_weights: HbmTensor<
        f32,
        Chips,
        m![LocalExperts, { Mw<Rows, W> }, { Wa<W> }, 1 # 2],
    > = HbmTensor::new();
    // SAFETY: `(Rows / 2, Rows % 2, 1 # 2)` matches `(Rows / W, W, 1 # 2)`.
    unsafe {
        wt_unpacked
            .view()
            .reshape::<Chips, CompactCl, CompactSl<LocalExperts>, m![{ Mw<Rows, W> }, { Wa<W> }, 1 # 2]>()
            .to_hbm_view(&mut device.tdma, wave_weights.view_mut());
    }

    let cnt_1: DmTensor<i32, Chips, CompactCl, CompactSl<OneSlice>, m![LocalExperts, 1 # 2]> =
        counts.to_dm(&mut device.tdma);
    let cnt_p2: DmTensor<
        i32,
        Chips,
        CompactCl,
        CompactSl<OneSlice>,
        m![LocalExperts / 2, LocalExperts % 2],
    > = device
        .main
        .begin(cnt_1.view())
        .fetch::<m![LocalExperts], m![1 # 2]>()
        .collect::<m![LocalExperts], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .transpose::<m![LocalExperts / 2], m![LocalExperts % 2 # 8]>()
        .commit_trim::<m![LocalExperts % 2]>()
        .commit();
    // SAFETY: `(LocalExperts / 2, LocalExperts % 2)` matches `(LocalExperts / 8, LocalExperts % 8)`.
    let cnt_pk: PackedVec<i32, OneSlice, LocalExperts, Chips> = unsafe { cnt_p2.reshape() };
    let e_act: PackedVec<i32, OneSlice, LocalExperts, Chips> = device
        .main
        .begin(cnt_pk.view())
        .fetch::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .collect::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(MATCHED, 1).imm(NOT_MATCHED, 0),
        )
        .vector_final()
        .commit_trim::<m![LocalExperts % 8]>()
        .commit();
    let e_dst = exclusive_prefix_sum::<LocalExperts, OneSlice, Chips>(device, &e_act);
    let e_ones = fill_packed(device, &e_act, 1);
    let e_ids = exclusive_prefix_sum::<LocalExperts, OneSlice, Chips>(device, &e_ones);
    let e_dst_vrf: PackedOp<i32, OneSlice, LocalExperts, Chips> = device
        .sub
        .begin(e_dst.view())
        .fetch::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .collect::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .to_vrf();
    let e_delta: PackedVec<i32, OneSlice, LocalExperts, Chips> = device
        .main
        .begin(e_ids.view())
        .fetch::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .collect::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &e_dst_vrf)
        .vector_final()
        .commit_trim::<m![LocalExperts % 8]>()
        .commit();
    let e_delta_vrf: PackedOp<i32, OneSlice, LocalExperts, Chips> = device
        .sub
        .begin(e_delta.view())
        .fetch::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .collect::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .to_vrf();
    let e_state_id: PackedVec<i32, OneSlice, LocalExperts, Chips> = device
        .main
        .begin(e_ids.view())
        .fetch::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .collect::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::LeftShift, 9)
        .vector_fxp(FxpBinaryOp::AddFxp, &e_delta_vrf)
        .vector_final()
        .commit_trim::<m![LocalExperts % 8]>()
        .commit();
    let e_state_id_vrf: PackedOp<i32, OneSlice, LocalExperts, Chips> = device
        .sub
        .begin(e_state_id.view())
        .fetch::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .collect::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .to_vrf();
    let e_state0: PackedVec<i32, OneSlice, LocalExperts, Chips> = device
        .main
        .begin(e_act.view())
        .fetch::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .collect::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(MATCHED, -1).rf(NOT_MATCHED, &e_state_id_vrf),
        )
        .vector_final()
        .commit_trim::<m![LocalExperts % 8]>()
        .commit();
    let e_waves: PackedVec<i32, OneSlice, LocalExperts, Chips> = device
        .main
        .begin(cnt_pk.view())
        .fetch::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .collect::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, const { (W - 1) as i32 })
        .vector_fxp(
            FxpBinaryOp::ArithRightShift,
            const { W.trailing_zeros() as i32 },
        )
        .vector_final()
        .commit_trim::<m![LocalExperts % 8]>()
        .commit();
    let e_waves_vrf: PackedOp<i32, OneSlice, LocalExperts, Chips> = device
        .sub
        .begin(e_waves.view())
        .fetch::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .collect::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .to_vrf();
    let e_meta0: PackedVec<i32, OneSlice, LocalExperts, Chips> = device
        .main
        .begin(e_ids.view())
        .fetch::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .collect::<m![LocalExperts / 8], m![LocalExperts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::LeftShift, 16)
        .vector_fxp(FxpBinaryOp::AddFxp, &e_waves_vrf)
        .vector_final()
        .commit_trim::<m![LocalExperts % 8]>()
        .commit();
    let (_, e_meta_comp_opt) =
        compact_butterfly::<LocalExperts, OneSlice, Chips>(device, e_state0, Some(e_meta0));
    let e_meta_comp = e_meta_comp_opt.unwrap();
    // SAFETY: `(LocalExperts / 8, LocalExperts % 8)` matches `(LocalExperts / 2, LocalExperts % 2)`.
    let e_meta_p: DmTensorView<
        '_,
        i32,
        Chips,
        CompactCl,
        CompactSl<OneSlice>,
        m![LocalExperts / 2, LocalExperts % 2],
    > = unsafe { e_meta_comp.view().reshape() };
    let e_meta_unp: DmTensor<
        i32,
        Chips,
        CompactCl,
        CompactSl<OneSlice>,
        m![LocalExperts / 2, LocalExperts % 2, 1 # 2],
    > = device
        .main
        .begin(e_meta_p)
        .fetch::<m![LocalExperts / 2], m![LocalExperts % 2]>()
        .collect::<m![LocalExperts / 2], m![LocalExperts % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .transpose::<m![LocalExperts / 2, LocalExperts % 2], m![1 # 8]>()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let mut active_meta: HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]> = HbmTensor::new();
    // SAFETY: `(LocalExperts / 2, LocalExperts % 2)` flattens to `LocalExperts`.
    unsafe {
        e_meta_unp
            .view()
            .reshape::<Chips, CompactCl, CompactSl<OneSlice>, m![LocalExperts, 1 # 2]>()
            .to_hbm_view(&mut device.tdma, active_meta.view_mut());
    }

    CompactedWaves {
        gather_x,
        gather_acc,
        scatter_acc,
        wave_weights,
        active_meta,
    }
}

fn read_active_meta<LocalExperts: AxisName, Chips: M>(
    device: &mut Device,
    active_meta: &HbmTensor<i32, Chips, m![LocalExperts, 1 # 2]>,
    idx: usize,
) -> (usize, usize) {
    let mut m_hbm = HbmTensor::<i32, Chips, m![1]>::new();
    active_meta
        .view()
        .tile::<m![LocalExperts], 1, m![LocalExperts = 1 # (LocalExperts), 1 # 2]>(idx)
        .to_hbm_view(&mut device.tdma, m_hbm.view_mut());
    let packed = m_hbm.view().to_spm(&mut device.tdma) as usize;
    (packed / 65536, packed % 65536)
}

fn zero_accum_hbm<Rows: AxisName, Hidden: AxisName, Chips: M, const W: usize>(
    device: &mut Device,
    activations: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
) -> HbmTensor<f32, Chips, m![{ Rp<Rows, W> }, Hidden]> {
    let x_dm: DmTensor<
        bf16,
        Chips,
        m![Hidden / (Hidden / 2)],
        m![Hidden % (Hidden / 2) / (Hidden / 4), Rows / ({ Arps<Rows> })],
        m![Rows % ({ Arps<Rows> }), Hidden % (Hidden / 4)],
    > = activations.to_dm(&mut device.tdma);
    let mut z_dm: DmTensor<
        f32,
        Chips,
        m![Hidden / (Hidden / 2)],
        m![Hidden % (Hidden / 2) / (Hidden / 4), Rows / ({ Arps<Rows> })],
        m![Rows % ({ Arps<Rows> }), Hidden % (Hidden / 4)],
    > = DmTensor::new();
    #[unroll]
    for sub_r in 0..<AccRowsPerSlice<Rows> as AxisName>::SIZE {
        let src_row = x_dm.view().tile::<m![Rows % ({ Arps<Rows> })], 1, m![
            Rows % ({ Arps<Rows> }) = 1 # ({ Arps<Rows> }),
            Hidden % (Hidden / 4)
        ]>(sub_r);
        let dst_row = z_dm.view_mut().tile::<m![Rows % ({ Arps<Rows> })], 1, m![
            Rows % ({ Arps<Rows> }) = 1 #{!} ({ Arps<Rows> }),
            Hidden % (Hidden / 4)
        ]>(sub_r);
        device
            .main
            .begin(src_row)
            .fetch::<m![Hidden % (Hidden / 4) / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
            .vector_final()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(dst_row);
    }
    let mut accum: HbmTensor<f32, Chips, m![{ Rp<Rows, W> }, Hidden]> = HbmTensor::new();
    // SAFETY: `Rows # (Rows + W)` targets the contiguous first `Rows` rows of `accum`.
    let dst = unsafe {
        accum
            .view_mut()
            .reshape::<Chips, m![Rows # ({ Rp<Rows, W> }), Hidden]>()
    };
    z_dm.view().to_hbm_view(&mut device.tdma, dst);
    accum
}

fn round_accum_hbm_to_bf16<Rows: AxisName, Hidden: AxisName, Chips: M, const W: usize>(
    device: &mut Device,
    accum: &HbmTensor<f32, Chips, m![{ Rp<Rows, W> }, Hidden]>,
) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
    // SAFETY: `Rows # (Rows + W)` reads the contiguous first `Rows` rows of `accum`.
    let src = unsafe {
        accum
            .view()
            .reshape::<Chips, m![Rows # ({ Rp<Rows, W> }), Hidden]>()
    };
    let acc_dm: DmTensor<
        f32,
        Chips,
        m![Hidden / (Hidden / 2)],
        m![Hidden % (Hidden / 2) / (Hidden / 4), Rows / ({ Arps<Rows> })],
        m![Rows % ({ Arps<Rows> }), Hidden % (Hidden / 4)],
    > = src.to_dm(&mut device.tdma);
    let mut out_dm: DmTensor<
        bf16,
        Chips,
        m![Hidden / (Hidden / 2)],
        m![Hidden % (Hidden / 2) / (Hidden / 4), Rows / ({ Arps<Rows> })],
        m![Rows % ({ Arps<Rows> }), Hidden % (Hidden / 4)],
    > = DmTensor::new();
    #[unroll]
    for sub_r in 0..<AccRowsPerSlice<Rows> as AxisName>::SIZE {
        let src_row = acc_dm.view().tile::<m![Rows % ({ Arps<Rows> })], 1, m![
            Rows % ({ Arps<Rows> }) = 1 # ({ Arps<Rows> }),
            Hidden % (Hidden / 4)
        ]>(sub_r);
        let dst_row = out_dm.view_mut().tile::<m![Rows % ({ Arps<Rows> })], 1, m![
            Rows % ({ Arps<Rows> }) = 1 #{!} ({ Arps<Rows> }),
            Hidden % (Hidden / 4)
        ]>(sub_r);
        device
            .main
            .begin(src_row)
            .fetch::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
            .collect::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(dst_row);
    }
    out_dm.to_hbm(&mut device.tdma)
}

#[allow(clippy::too_many_arguments)]
fn wave_fma_scatter_accum<
    LocalExperts: AxisName,
    Intermediate: AxisName,
    Hidden: AxisName,
    Rows: AxisName,
    Chips: M,
    const W: usize,
>(
    device: &mut Device,
    out_dm: &C0KeptDm<Intermediate, Hidden, Rows, Chips, W>,
    waves: &CompactedWaves<LocalExperts, Rows, Chips, W>,
    expert: usize,
    wave: usize,
    accum: &mut HbmTensor<f32, Chips, m![{ Rp<Rows, W> }, Hidden]>,
) {
    type Cr<I, H, R, const W: usize> = Symbol<C0Rows<I, H, R, W>>;
    type Nr<I, H, R> = Symbol<KeptOutputs<I, H, R>>;

    let mut ga_wa = HbmTensor::<i32, Chips, m![{ Wa<W> }]>::new();
    let mut sa_wa = HbmTensor::<i32, Chips, m![{ Wa<W> }]>::new();
    waves
        .gather_acc
        .view()
        .tile::<m![LocalExperts], 1, m![LocalExperts = 1 # LocalExperts, { Mw<Rows, W> }, { Wa<W> }]>(expert)
        .tile::<m![{ Mw<Rows, W> }], 1, m![LocalExperts = 1 # LocalExperts, { Mw<Rows, W> } = 1 # ({ Mw<Rows, W> }), { Wa<W> }]>(wave)
        .to_hbm_view(&mut device.tdma, ga_wa.view_mut());
    waves
        .scatter_acc
        .view()
        .tile::<m![LocalExperts], 1, m![LocalExperts = 1 # LocalExperts, { Mw<Rows, W> }, { Wa<W> }]>(expert)
        .tile::<m![{ Mw<Rows, W> }], 1, m![LocalExperts = 1 # LocalExperts, { Mw<Rows, W> } = 1 # ({ Mw<Rows, W> }), { Wa<W> }]>(wave)
        .to_hbm_view(&mut device.tdma, sa_wa.view_mut());
    // SAFETY: `Wa<W>` and `C0Rows<..., W>` have identical extent `W`.
    let ga_buf: HbmTensor<i32, Chips, m![{ Cr<Intermediate, Hidden, Rows, W> }]> =
        unsafe { ga_wa.reshape() };
    // SAFETY: `Wa<W>` and `C0Rows<..., W>` have identical extent `W`.
    let sa_buf: HbmTensor<i32, Chips, m![{ Cr<Intermediate, Hidden, Rows, W> }]> =
        unsafe { sa_wa.reshape() };

    let mut prev_dm: C0KeptDm<Intermediate, Hidden, Rows, Chips, W, f32> = DmTensor::new();
    accum
        .view()
        .gather::<m![{ Rp<Rows, W> }], m![Hidden]>()
        .by_byte_offsets::<m![{ Cr<Intermediate, Hidden, Rows, W> }]>(&ga_buf)
        .to_dm_view(&mut device.tdma, prev_dm.view_mut());

    // SAFETY: `1 # 2` and `Lane` share 8-byte slots; `[W / 8, W % 8, Lane]` aligns with `C0Kept`.
    let wt_pair: DmTensor<
        f32,
        Chips,
        C0Cluster<Intermediate, Hidden, Rows>,
        C0Kept<Intermediate, Hidden, Rows, W>,
        m![{ Cr<Intermediate, Hidden, Rows, W> } % 8, Lane],
    > = unsafe {
        waves
            .wave_weights
            .view()
            .reshape::<Chips, m![
                LocalExperts,
                { Mw<Rows, W> },
                { Cr<Intermediate, Hidden, Rows, W> } / 8,
                { Cr<Intermediate, Hidden, Rows, W> } % 8,
                Lane
            ]>()
            .tile::<m![LocalExperts], 1, m![
                LocalExperts = 1 # LocalExperts,
                { Mw<Rows, W> },
                { Cr<Intermediate, Hidden, Rows, W> } / 8,
                { Cr<Intermediate, Hidden, Rows, W> } % 8,
                Lane
            ]>(expert)
            .tile::<m![{ Mw<Rows, W> }], 1, m![
                LocalExperts = 1 # LocalExperts,
                { Mw<Rows, W> } = 1 # ({ Mw<Rows, W> }),
                { Cr<Intermediate, Hidden, Rows, W> } / 8,
                { Cr<Intermediate, Hidden, Rows, W> } % 8,
                Lane
            ]>(wave)
            .to_dm(&mut device.tdma)
    };
    // SAFETY: Inverse of the contiguous pair reshape above; lane 0 holds each row's weight.
    let wt_dm: DmTensor<
        f32,
        Chips,
        C0Cluster<Intermediate, Hidden, Rows>,
        C0Kept<Intermediate, Hidden, Rows, W>,
        m![{ Cr<Intermediate, Hidden, Rows, W> } % 8, 1 # 2],
    > = unsafe { wt_pair.reshape() };
    let wt_vrf: VrfTensor<
        f32,
        Chips,
        C0Cluster<Intermediate, Hidden, Rows>,
        C0Kept<Intermediate, Hidden, Rows, W>,
        m![{ Cr<Intermediate, Hidden, Rows, W> } % 8, 1 # 8],
    > = device
        .sub
        .begin(wt_dm.view())
        .fetch::<m![{ Cr<Intermediate, Hidden, Rows, W> } % 8], m![1 # 2]>()
        .collect::<m![{ Cr<Intermediate, Hidden, Rows, W> } % 8], m![1 # 8]>()
        .to_vrf();
    let prev_vrf: VrfTensor<
        f32,
        Chips,
        C0Cluster<Intermediate, Hidden, Rows>,
        C0Kept<Intermediate, Hidden, Rows, W>,
        m![{ Cr<Intermediate, Hidden, Rows, W> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> })],
    > = device
        .sub
        .begin(prev_dm.view())
        .fetch::<
            m![{ Cr<Intermediate, Hidden, Rows, W> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .collect::<
            m![{ Cr<Intermediate, Hidden, Rows, W> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .to_vrf();
    let updated: C0KeptDm<Intermediate, Hidden, Rows, Chips, W, f32> = device
        .main
        .begin(out_dm.view())
        .fetch::<
            m![{ Cr<Intermediate, Hidden, Rows, W> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![{ Cr<Intermediate, Hidden, Rows, W> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Cr<Intermediate, Hidden, Rows, W> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 4],
            m![Hidden % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wt_vrf)
        .vector_fp_binary(FpBinaryOp::AddF, &prev_vrf)
        .vector_widen_concat::<
            m![{ Cr<Intermediate, Hidden, Rows, W> } % 8, Hidden % ({ Nr<Intermediate, Hidden, Rows> }) / 8],
            m![Hidden % 8],
        >()
        .vector_final()
        .commit_trim::<m![Hidden % 8]>()
        .commit();

    let mut staged: DmTensor<
        f32,
        Chips,
        m![Hidden / (Hidden / 2)],
        m![Hidden % (Hidden / 2) / (Hidden / 4), { Cr<Intermediate, Hidden, Rows, W> } # 128],
        m![Hidden % (Hidden / 4)],
    > = DmTensor::new();
    updated
        .view()
        .to_dm_view(&mut device.tdma, staged.view_mut());
    accum
        .view_mut()
        .scatter::<m![{ Rp<Rows, W> }], m![Hidden]>()
        .by_byte_offsets::<m![{ Cr<Intermediate, Hidden, Rows, W> }]>(sa_buf.view())
        .from_dm_view(&mut device.tdma, staged.view());
}

pub(crate) fn forward_compacted_c0<
    W,
    S,
    WD,
    SD,
    Tile: AxisName,
    LocalExperts: AxisName,
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    const LOCAL_EXPERTS: usize,
    TopK: AxisName,
    Chips: M,
    First,
    const SINGLE_BLOCK: bool,
    const WAVE: usize,
>(
    moe: &GroupedSwiGlu<
        ExpertBatched<
            Linear<
                Hidden,
                GateUp<Intermediate>,
                Chips,
                fp8::Rows<m![Hidden], m![{ Symbol<GateUp<Intermediate>> }], W, S, PackedTile<Tile>>,
            >,
            Linear<
                Intermediate,
                Hidden,
                Chips,
                fp8::Rows<m![Intermediate], m![Hidden], WD, SD, PackedTile<Tile>>,
            >,
            Hidden,
            Intermediate,
            Chips,
        >,
        Hidden,
        Intermediate,
        LOCAL_EXPERTS,
        TopK,
        Chips,
        First,
        SINGLE_BLOCK,
    >,
    device: &mut Device,
    activations: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
    compaction: &Compaction<LocalExperts, Rows, TopK, Chips>,
    active: usize,
) -> HbmTensor<bf16, Chips, m![Rows, Hidden]>
where
    W: Borrow<HbmTensor<f8e4m3, Chips, Packets<Hidden, GateUp<Intermediate>, Tile>>>,
    S: Borrow<HbmTensor<f32, Chips, m![{ Symbol<GateUp<Intermediate>> }]>>,
    WD: Borrow<HbmTensor<f8e4m3, Chips, Packets<Intermediate, Hidden, Tile>>>,
    SD: Borrow<HbmTensor<f32, Chips, m![Hidden]>>,
{
    type GuLinear<H, I, C, W, S, T> =
        Linear<H, GateUp<I>, C, fp8::Rows<m![H], m![{ Symbol<GateUp<I>> }], W, S, PackedTile<T>>>;
    type DownLinear<I, H, C, WD, SD, T> =
        Linear<I, H, C, fp8::Rows<m![I], m![H], WD, SD, PackedTile<T>>>;
    type GuCr<H, I, R, const WAVE: usize> = Symbol<C0Rows<H, GateUp<I>, R, WAVE>>;

    let waves = compact_rows_to_waves::<LocalExperts, Rows, Hidden, Chips, WAVE>(
        device,
        &compaction.row_weights,
        &compaction.counts,
    );
    let mut accum = zero_accum_hbm::<Rows, Hidden, Chips, WAVE>(device, activations);

    let load_gx = |device: &mut Device, e: usize, w: usize| {
        let mut gx_wa = HbmTensor::<i32, Chips, m![{ Wa<WAVE> }]>::new();
        waves
            .gather_x
            .view()
            .tile::<m![LocalExperts], 1, m![LocalExperts = 1 # LocalExperts, { Mw<Rows, WAVE> }, { Wa<WAVE> }]>(e)
            .tile::<m![{ Mw<Rows, WAVE> }], 1, m![LocalExperts = 1 # LocalExperts, { Mw<Rows, WAVE> } = 1 # ({ Mw<Rows, WAVE> }), { Wa<WAVE> }]>(w)
            .to_hbm_view(&mut device.tdma, gx_wa.view_mut());
        // SAFETY: `Wa<WAVE>` and `C0Rows<..., WAVE>` have identical extent `WAVE`.
        let gx_buf: HbmTensor<i32, Chips, m![{ GuCr<Hidden, Intermediate, Rows, WAVE> }]> =
            unsafe { gx_wa.reshape() };
        gx_buf
    };

    for idx in 0..active {
        let (e, waves_e) = read_active_meta::<LocalExperts, Chips>(device, &waves.active_meta, idx);
        let gu_slab = moe.experts[e].gate_up.slab_c0::<Rows, WAVE>(device);
        let down_slab = moe.experts[e].down.slab_c0::<Rows, WAVE>(device);
        for w in 0..waves_e.min(<MaxWaves<Rows, WAVE> as AxisName>::SIZE) {
            let gx = load_gx(device, e, w);
            let op = GuLinear::<Hidden, Intermediate, Chips, W, S, Tile>::load_w8a8_c0_gathered::<
                Rows,
                WAVE,
            >(device, activations, &gx);
            let gu = GuLinear::<Hidden, Intermediate, Chips, W, S, Tile>::contract_w8a8_c0_slab::<
                Rows,
                WAVE,
            >(device, &gu_slab, &op);
            let mid_dm = swiglu_c0_to_down_dm::<Hidden, Intermediate, Hidden, Rows, Chips, WAVE>(
                device, &gu,
            );
            let out =
                DownLinear::<Intermediate, Hidden, Chips, WD, SD, Tile>::down_w8a8_c0_from_dm_slab::<
                    Rows,
                    WAVE,
                >(device, &down_slab, &mid_dm);
            wave_fma_scatter_accum::<LocalExperts, Intermediate, Hidden, Rows, Chips, WAVE>(
                device, &out, &waves, e, w, &mut accum,
            );
        }
    }

    round_accum_hbm_to_bf16::<Rows, Hidden, Chips, WAVE>(device, &accum)
}
