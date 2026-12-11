//! Depthwise causal 1D convolution with per-stream ring state over [`Module`].

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::load::Load;
use crate::ops::convolution::windowed::PadMode;
use crate::tensor::live::Small;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;

/// Ring buffer holding the most recent `Taps` input rows (`Taps - 1` active history taps).
pub type ConvState<Taps, Channels, Chips = Chip> = HbmTensor<bf16, Chips, m![Taps, Channels]>;

axes![ConvHist = 3];

#[derive(Clone, Debug)]
struct GroupAxis<const GROUPS: usize>;

impl<const GROUPS: usize> AxisName for GroupAxis<GROUPS> {
    const NAME: Ident = Ident::new("ConvGroup");
    const SIZE: usize = GROUPS;
}

#[derive(Clone, Debug)]
struct RowAxis<const ROWS: usize>;

impl<const ROWS: usize> AxisName for RowAxis<ROWS> {
    const NAME: Ident = Ident::new("ConvRow");
    const SIZE: usize = ROWS;
}

#[derive(Clone, Debug)]
struct ExtAxis<const ROWS: usize>;

impl<const ROWS: usize> AxisName for ExtAxis<ROWS> {
    const NAME: Ident = Ident::new("ConvExt");
    const SIZE: usize = ROWS + 3;
}

#[derive(Clone, Debug)]
struct ChunkCount<R, const TILE: usize>(PhantomData<R>);

impl<R: AxisName, const TILE: usize> AxisName for ChunkCount<R, TILE> {
    const NAME: Ident = Ident::new("ConvChunkCount");
    const SIZE: usize = if R::SIZE >= TILE && R::SIZE.is_multiple_of(TILE) {
        R::SIZE / TILE
    } else {
        1
    };
}

#[derive(Clone, Debug)]
struct SafeGroup<R, const TILE: usize, const GROUPS: usize>(PhantomData<R>);

impl<R: AxisName, const TILE: usize, const GROUPS: usize> AxisName for SafeGroup<R, TILE, GROUPS> {
    const NAME: Ident = Ident::new("ConvSafeGroup");
    const SIZE: usize = if R::SIZE >= TILE && R::SIZE.is_multiple_of(TILE) {
        GROUPS
    } else {
        1
    };
}

#[derive(Clone, Debug)]
struct SafeRow<R, const TILE: usize, const ROWS: usize>(PhantomData<R>);

impl<R: AxisName, const TILE: usize, const ROWS: usize> AxisName for SafeRow<R, TILE, ROWS> {
    const NAME: Ident = Ident::new("ConvSafeRow");
    const SIZE: usize = if R::SIZE >= TILE && R::SIZE.is_multiple_of(TILE) {
        ROWS
    } else {
        R::SIZE
    };
}

type SGrp<R, const TILE: usize, const GROUPS: usize> = Symbol<SafeGroup<R, TILE, GROUPS>>;
type SRow<R, const TILE: usize, const ROWS: usize> = Symbol<SafeRow<R, TILE, ROWS>>;

type Cl<C> = m![C / (C / 2)];
type Grp<const GROUPS: usize> = Symbol<GroupAxis<GROUPS>>;
type Row<const ROWS: usize> = Symbol<RowAxis<ROWS>>;
type Ext<const ROWS: usize> = Symbol<ExtAxis<ROWS>>;
type Sl<C, const GROUPS: usize, const SLICE_GROUPS: usize> =
    m![{ Grp<GROUPS> } # { SLICE_GROUPS }, C % (C / 2) / 128 # 32];
type SingleSl<C, const SLICE_GROUPS: usize> = m![1 # { SLICE_GROUPS }, C % (C / 2) / 128 # 32];
type Chunks<R, const TILE: usize> = Symbol<ChunkCount<R, TILE>>;
type RowVrf<C, const GROUPS: usize, const SLICE_GROUPS: usize, Chips> =
    VrfTensor<f32, Chips, Cl<C>, Sl<C, GROUPS, SLICE_GROUPS>, m![C % 128]>;
type BlockDm<D, const GROUPS: usize, const SLICE_GROUPS: usize, const ROWS: usize, C, Chips> =
    DmTensor<D, Chips, Cl<C>, Sl<C, GROUPS, SLICE_GROUPS>, m![{ Row<ROWS> }, C % 128]>;
type TapsDm<Taps, const GROUPS: usize, const SLICE_GROUPS: usize, const ROWS: usize, C, Chips> =
    DmTensor<f32, Chips, Cl<C>, Sl<C, GROUPS, SLICE_GROUPS>, m![Taps, { Row<ROWS> }, C % 128]>;

/// Depthwise causal 1D convolution (`k = Taps`, default `4`) with mutable ring state.
#[derive(DeviceSend, Load, Residency)]
#[load(tree)]
#[residency(children(W))]
pub struct CausalConv1d<
    Taps: AxisName,
    Channels: AxisName,
    Chips: M = Chip,
    W = HbmTensor<bf16, Chips, m![Taps, Channels]>,
> {
    pub weight: W,
    shape: PhantomData<fn() -> (Taps, Channels, Chips)>,
}

impl<Taps: AxisName, Channels: AxisName, Chips: M, W> CausalConv1d<Taps, Channels, Chips, W> {
    pub const fn new(weight: W) -> Self {
        Self {
            weight,
            shape: PhantomData,
        }
    }
}

/// Stateful leaf, not a stateless op.
impl<X, Taps: AxisName, Channels: AxisName, Chips: M, W> !crate::Op<X>
    for CausalConv1d<Taps, Channels, Chips, W>
{
}

impl<Taps: AxisName, Channels: AxisName, Chips: M, W> CausalConv1d<Taps, Channels, Chips, W>
where
    W: Borrow<HbmTensor<bf16, Chips, m![Taps, Channels]>>,
{
    fn tap_vrf<const GROUPS: usize, const SLICE_GROUPS: usize>(
        device: &mut Device,
        all_taps: &DmTensor<
            bf16,
            Chips,
            Cl<Channels>,
            Sl<Channels, GROUPS, SLICE_GROUPS>,
            m![Taps, Channels % 128],
        >,
        tap: usize,
    ) -> RowVrf<Channels, GROUPS, SLICE_GROUPS, Chips> {
        let row = all_taps
            .view()
            .tile::<m![Taps], 1, m![Taps = 1 # Taps, Channels % 128]>(tap);
        device
            .sub
            .begin(row)
            .fetch::<m![Channels % 128 / 8], m![Channels % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Channels % 128 / 8], m![Channels % 8]>()
            .to_vrf()
    }

    fn mul_tap_into<const GROUPS: usize, const SLICE_GROUPS: usize, const ROWS: usize>(
        device: &mut Device,
        ext: &DmTensor<
            bf16,
            Chips,
            Cl<Channels>,
            Sl<Channels, GROUPS, SLICE_GROUPS>,
            m![{ Ext<ROWS> }, Channels % 128],
        >,
        tap: usize,
        weight: &RowVrf<Channels, GROUPS, SLICE_GROUPS, Chips>,
        taps: &mut TapsDm<Taps, GROUPS, SLICE_GROUPS, ROWS, Channels, Chips>,
    ) {
        let window = ext.view().tile::<m![{ Ext<ROWS> }], ROWS, m![
            { Ext<ROWS> } = { ROWS } # ({ Ext<ROWS> }),
            Channels % 128
        ]>(tap);
        // SAFETY: `Ext = ROWS + 3`; renaming preserves padded row count and 256B row stride.
        let window: DmTensorView<
            '_,
            bf16,
            Chips,
            Cl<Channels>,
            Sl<Channels, GROUPS, SLICE_GROUPS>,
            m![{ Row<ROWS> } # ({ Ext<ROWS> }), Channels % 128],
        > = unsafe { window.reshape() };
        device
            .main
            .begin(window)
            .fetch::<m![{ Row<ROWS> }, Channels % 128 / 8], m![Channels % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Row<ROWS> }, Channels % 128 / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Row<ROWS> }, Channels % 128 / 4], m![Channels % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight)
            .vector_widen_concat::<m![{ Row<ROWS> }, Channels % 128 / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit_view(taps.view_mut().tile::<m![Taps], 1, m![
                Taps = 1 #{!} Taps,
                { Row<ROWS> },
                Channels % 128
            ]>(tap));
    }

    fn sum_taps_bf16<const GROUPS: usize, const SLICE_GROUPS: usize, const ROWS: usize>(
        device: &mut Device,
        taps: &TapsDm<Taps, GROUPS, SLICE_GROUPS, ROWS, Channels, Chips>,
    ) -> BlockDm<bf16, GROUPS, SLICE_GROUPS, ROWS, Channels, Chips> {
        device
            .main
            .begin(taps.view())
            .fetch::<m![{ Row<ROWS> }, Channels % 128 / 8, Taps], m![Channels % 8]>()
            .collect::<m![{ Row<ROWS> }, Channels % 128 / 8, Taps], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Row<ROWS> }, Channels % 128 / 4, Taps], m![Channels % 4]>()
            .vector_intra_slice_reduce::<
                Taps,
                m![{ Row<ROWS> }, Channels % 128 / 4],
                m![Channels % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![{ Row<ROWS> }, Channels % 128 / 8], m![Channels % 8]>()
            .vector_final()
            .cast::<bf16, m![Channels % 8 # 16]>()
            .commit_trim::<m![Channels % 8]>()
            .commit()
    }

    fn convolve_tiled<
        R: AxisName,
        const TILE: usize,
        const GROUPS: usize,
        const SLICE_GROUPS: usize,
        const PREV: usize,
        const ROWS: usize,
        const LIVE: bool,
    >(
        &self,
        device: &mut Device,
        state: &mut ConvState<Taps, Channels, Chips>,
        input: &HbmTensor<bf16, Chips, m![R, Channels]>,
        live_rows: usize,
    ) -> HbmTensor<bf16, Chips, m![R, Channels]> {
        const {
            assert!(Taps::SIZE == 4, "causal conv1d ring expects 4 taps");
            assert!(PadMode::Causal.padding(Taps::SIZE).0 == 3);
            assert!(
                Channels::SIZE >= 256
                    && Channels::SIZE.is_multiple_of(256)
                    && Channels::SIZE <= 8192
            );
            assert!(
                GROUPS >= 1
                    && GROUPS <= SLICE_GROUPS
                    && SLICE_GROUPS <= 8
                    && ((GROUPS == 1 && PREV == 1) || (GROUPS > 1 && PREV == GROUPS - 1))
                    && ROWS >= 4
                    && TILE == GROUPS * ROWS
            );
        }
        assert!(R::SIZE >= TILE && R::SIZE.is_multiple_of(TILE));
        let weight = self.weight.borrow();
        let mut w_bcast: DmTensor<
            bf16,
            Chips,
            Cl<Channels>,
            m![({ Grp<GROUPS> }) # { SLICE_GROUPS }, Channels % (Channels / 2) / 128 # 32],
            m![Taps, Channels % 128],
        > = DmTensor::new();
        weight
            .view()
            .to_dm_view(&mut device.tdma, w_bcast.view_mut());
        // SAFETY: `GROUPS` broadcast slices match `Grp<GROUPS>` identically.
        let w_all: DmTensor<
            bf16,
            Chips,
            Cl<Channels>,
            Sl<Channels, GROUPS, SLICE_GROUPS>,
            m![Taps, Channels % 128],
        > = unsafe { w_bcast.reshape() };
        let w0 = Self::tap_vrf::<GROUPS, SLICE_GROUPS>(device, &w_all, 0);
        let w1 = Self::tap_vrf::<GROUPS, SLICE_GROUPS>(device, &w_all, 1);
        let w2 = Self::tap_vrf::<GROUPS, SLICE_GROUPS>(device, &w_all, 2);
        let w3 = Self::tap_vrf::<GROUPS, SLICE_GROUPS>(device, &w_all, 3);

        let mut output: HbmTensor<bf16, Chips, m![R, Channels]> = HbmTensor::new();
        let mut ext: DmTensor<
            bf16,
            Chips,
            Cl<Channels>,
            Sl<Channels, GROUPS, SLICE_GROUPS>,
            m![{ Ext<ROWS> }, Channels % 128],
        > = DmTensor::new();

        let run_chunk =
            |device: &mut Device,
             chunk: usize,
             rem: usize,
             state: &mut ConvState<Taps, Channels, Chips>,
             ext: &mut DmTensor<
                bf16,
                Chips,
                Cl<Channels>,
                Sl<Channels, GROUPS, SLICE_GROUPS>,
                m![{ Ext<ROWS> }, Channels % 128],
            >,
             output: &mut HbmTensor<bf16, Chips, m![R, Channels]>| {
                let done = chunk * TILE;
                let chunk_in = || {
                    // SAFETY: `R == Chunks * GROUPS * ROWS` on live paths; `SGrp * SRow` matches `R` otherwise.
                    unsafe {
                        input.view().reshape::<Chips, m![
                            { Chunks<R, TILE> },
                            { SGrp<R, TILE, GROUPS> },
                            { SRow<R, TILE, ROWS> },
                            Channels
                        ]>()
                    }
                    .tile::<m![{ Chunks<R, TILE> }], 1, m![
                        { Chunks<R, TILE> } = 1 # ({ Chunks<R, TILE> }),
                        { SGrp<R, TILE, GROUPS> },
                        { SRow<R, TILE, ROWS> },
                        Channels
                    ]>(chunk)
                };

                if const { GROUPS == 1 } {
                    // SAFETY: `GROUPS == 1`; `state[0..3]` fills `ext[0..3]` on slice group 0.
                    unsafe {
                        state
                            .view()
                            .tile::<m![Taps], 3, m![Taps = 3 # Taps, Channels]>(0)
                            .reshape::<Chips, m![ConvHist # Taps, Channels]>()
                    }
                    .to_dm_view(&mut device.tdma, unsafe {
                        ext.view_mut()
                            .tile::<m![{ Ext<ROWS> }], 3, m![
                                { Ext<ROWS> } = 3 #{!} ({ Ext<ROWS> }),
                                Channels % 128
                            ]>(0)
                            .reshape::<
                                Chips,
                                Cl<Channels>,
                                m![1 #{!} { SLICE_GROUPS }, Channels % (Channels / 2) / 128 # 32],
                                m![ConvHist #{!} ({ Ext<ROWS> }), Channels % 128],
                            >()
                    });
                } else {
                    let mut halo: HbmTensor<bf16, Chips, m![{ Grp<GROUPS> }, ConvHist, Channels]> =
                        HbmTensor::new();
                    // SAFETY: group 0 halo comes from `state[0..3]`.
                    unsafe {
                        state
                            .view()
                            .tile::<m![Taps], 3, m![Taps = 3 # Taps, Channels]>(0)
                            .reshape::<Chips, m![ConvHist # Taps, Channels]>()
                    }
                    .to_hbm_view(
                        &mut device.tdma,
                        halo.view_mut().tile::<m![{ Grp<GROUPS> }], 1, m![
                            { Grp<GROUPS> } = 1 #{!} ({ Grp<GROUPS> }),
                            ConvHist,
                            Channels
                        ]>(0),
                    );
                    let prev_tail = chunk_in()
                        .tile::<m![{ SGrp<R, TILE, GROUPS> }], PREV, m![
                            { Chunks<R, TILE> } = 1 # ({ Chunks<R, TILE> }),
                            { SGrp<R, TILE, GROUPS> } = { PREV } # ({ SGrp<R, TILE, GROUPS> }),
                            { SRow<R, TILE, ROWS> },
                            Channels
                        ]>(0)
                        .tile::<m![{ SRow<R, TILE, ROWS> }], 3, m![
                            { Chunks<R, TILE> } = 1 # ({ Chunks<R, TILE> }),
                            { SGrp<R, TILE, GROUPS> } = { PREV } # ({ SGrp<R, TILE, GROUPS> }),
                            { SRow<R, TILE, ROWS> } = 3 # ({ SRow<R, TILE, ROWS> }),
                            Channels
                        ]>(ROWS - 3);
                    // SAFETY: groups `1..GROUPS` receive the trailing 3 rows of groups `0..GROUPS-1`.
                    unsafe {
                        prev_tail.reshape::<Chips, m![
                            { Chunks<R, TILE> } = 1 # ({ Chunks<R, TILE> }),
                            { SGrp<R, TILE, GROUPS> } = { PREV } # ({ SGrp<R, TILE, GROUPS> }),
                            ConvHist # ({ SRow<R, TILE, ROWS> }),
                            Channels
                        ]>()
                    }
                    .to_hbm_view(
                        &mut device.tdma,
                        halo.view_mut().tile::<m![{ Grp<GROUPS> }], PREV, m![
                            { Grp<GROUPS> } = { PREV } #{!} ({ Grp<GROUPS> }),
                            ConvHist,
                            Channels
                        ]>(1),
                    );
                    // SAFETY: `ext[0..3]` holds the 3 halo rows for each slice group.
                    halo.view().to_dm_view(&mut device.tdma, unsafe {
                        ext.view_mut()
                            .tile::<m![{ Ext<ROWS> }], 3, m![
                                { Ext<ROWS> } = 3 #{!} ({ Ext<ROWS> }),
                                Channels % 128
                            ]>(0)
                            .reshape::<Chips, Cl<Channels>, Sl<Channels, GROUPS, SLICE_GROUPS>, m![
                                ConvHist #{!} ({ Ext<ROWS> }),
                                Channels % 128
                            ]>()
                    });
                }

                // SAFETY: `ext[3..ROWS+3]` matches `Row<ROWS>` with 256B per slice row.
                chunk_in().to_dm_view(&mut device.tdma, unsafe {
                    ext.view_mut()
                        .tile::<m![{ Ext<ROWS> }], ROWS, m![
                            { Ext<ROWS> } = { ROWS } #{!} ({ Ext<ROWS> }),
                            Channels % 128
                        ]>(3)
                        .reshape::<Chips, Cl<Channels>, Sl<Channels, GROUPS, SLICE_GROUPS>, m![
                            { Row<ROWS> } #{!} ({ Ext<ROWS> }),
                            Channels % 128
                        ]>()
                });

                let mut taps: TapsDm<Taps, GROUPS, SLICE_GROUPS, ROWS, Channels, Chips> =
                    DmTensor::new();
                Self::mul_tap_into::<GROUPS, SLICE_GROUPS, ROWS>(device, ext, 0, &w0, &mut taps);

                // SAFETY: `state[0..3]` stores the trailing 3 live rows for the next call.
                let state_dst = unsafe {
                    state
                        .view_mut()
                        .tile::<m![Taps], 3, m![Taps = 3 #{!} Taps, Channels]>(0)
                        .reshape::<Chips, m![ConvHist #{!} Taps, Channels]>()
                };
                if const { !LIVE } {
                    // SAFETY: last group `GROUPS - 1`, rows `ROWS - 3..ROWS` are the chunk's final 3 rows.
                    unsafe {
                        chunk_in()
                            .tile::<m![{ SGrp<R, TILE, GROUPS> }], 1, m![
                                { Chunks<R, TILE> } = 1 # ({ Chunks<R, TILE> }),
                                { SGrp<R, TILE, GROUPS> } = 1 # ({ SGrp<R, TILE, GROUPS> }),
                                { SRow<R, TILE, ROWS> },
                                Channels
                            ]>(GROUPS - 1)
                            .tile::<m![{ SRow<R, TILE, ROWS> }], 3, m![
                                { Chunks<R, TILE> } = 1 # ({ Chunks<R, TILE> }),
                                { SGrp<R, TILE, GROUPS> } = 1 # ({ SGrp<R, TILE, GROUPS> }),
                                { SRow<R, TILE, ROWS> } = 3 # ({ SRow<R, TILE, ROWS> }),
                                Channels
                            ]>(ROWS - 3)
                            .reshape::<Chips, m![
                                { Chunks<R, TILE> } = 1 # ({ Chunks<R, TILE> }),
                                { SGrp<R, TILE, GROUPS> } = 1 # ({ SGrp<R, TILE, GROUPS> }),
                                ConvHist # ({ SRow<R, TILE, ROWS> }),
                                Channels
                            ]>()
                    }
                    .to_hbm_view(&mut device.tdma, state_dst);
                } else if rem == TILE {
                    // SAFETY: full chunk's final 3 rows live in group `GROUPS - 1`, rows `ROWS - 3..ROWS`.
                    unsafe {
                        chunk_in()
                            .tile::<m![{ SGrp<R, TILE, GROUPS> }], 1, m![
                                { Chunks<R, TILE> } = 1 # ({ Chunks<R, TILE> }),
                                { SGrp<R, TILE, GROUPS> } = 1 # ({ SGrp<R, TILE, GROUPS> }),
                                { SRow<R, TILE, ROWS> },
                                Channels
                            ]>(GROUPS - 1)
                            .tile::<m![{ SRow<R, TILE, ROWS> }], 3, m![
                                { Chunks<R, TILE> } = 1 # ({ Chunks<R, TILE> }),
                                { SGrp<R, TILE, GROUPS> } = 1 # ({ SGrp<R, TILE, GROUPS> }),
                                { SRow<R, TILE, ROWS> } = 3 # ({ SRow<R, TILE, ROWS> }),
                                Channels
                            ]>(ROWS - 3)
                            .reshape::<Chips, m![
                                { Chunks<R, TILE> } = 1 # ({ Chunks<R, TILE> }),
                                { SGrp<R, TILE, GROUPS> } = 1 # ({ SGrp<R, TILE, GROUPS> }),
                                ConvHist # ({ SRow<R, TILE, ROWS> }),
                                Channels
                            ]>()
                    }
                    .to_hbm_view(&mut device.tdma, state_dst);
                } else if rem >= 3 {
                    // SAFETY: `done + rem - 3..done + rem` stays inside `0..R`.
                    unsafe {
                        input
                            .view()
                            .tile::<m![R], 3, m![R = 3 # R, Channels]>(done + rem - 3)
                            .reshape::<Chips, m![ConvHist # R, Channels]>()
                    }
                    .to_hbm_view(&mut device.tdma, state_dst);
                } else {
                    // SAFETY: `rem` is 1 or 2; group 0 `ext[rem..rem+3]` holds shifted history + live rows.
                    unsafe {
                        ext.view()
                            .slice_tile::<m![{ Grp<GROUPS> } # { SLICE_GROUPS }], 1, m![
                                1 # { SLICE_GROUPS },
                                Channels % (Channels / 2) / 128 # 32
                            ]>(0)
                            .tile::<m![{ Ext<ROWS> }], 3, m![
                                { Ext<ROWS> } = 3 # ({ Ext<ROWS> }),
                                Channels % 128
                            ]>(rem)
                            .reshape::<Chips, Cl<Channels>, SingleSl<Channels, SLICE_GROUPS>, m![
                                ConvHist # ({ Ext<ROWS> }),
                                Channels % 128
                            ]>()
                    }
                    .to_hbm_view(&mut device.tdma, state_dst);
                }

                Self::mul_tap_into::<GROUPS, SLICE_GROUPS, ROWS>(device, ext, 1, &w1, &mut taps);
                Self::mul_tap_into::<GROUPS, SLICE_GROUPS, ROWS>(device, ext, 2, &w2, &mut taps);
                Self::mul_tap_into::<GROUPS, SLICE_GROUPS, ROWS>(device, ext, 3, &w3, &mut taps);
                let y = Self::sum_taps_bf16::<GROUPS, SLICE_GROUPS, ROWS>(device, &taps);

                y.view().to_hbm_view(
                    &mut device.tdma,
                    // SAFETY: `R == Chunks * GROUPS * ROWS`; chunk writes `TILE` unpadded rows.
                    unsafe {
                        output.view_mut().reshape::<Chips, m![
                            { Chunks<R, TILE> },
                            { SGrp<R, TILE, GROUPS> },
                            { SRow<R, TILE, ROWS> },
                            Channels
                        ]>()
                    }
                    .tile::<m![{ Chunks<R, TILE> }], 1, m![
                        { Chunks<R, TILE> } = 1 #{!} ({ Chunks<R, TILE> }),
                        { SGrp<R, TILE, GROUPS> },
                        { SRow<R, TILE, ROWS> },
                        Channels
                    ]>(chunk),
                );

                if const { LIVE } && rem < TILE {
                    let mut zero_row: DmTensor<
                        bf16,
                        Chips,
                        Cl<Channels>,
                        SingleSl<Channels, SLICE_GROUPS>,
                        m![Channels % 128],
                    > = DmTensor::new();
                    zero_row
                        .view_mut()
                        .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
                    let tail = (TILE - rem).min(TILE);
                    for off in 0..tail {
                        zero_row.view().to_hbm_view(
                            &mut device.tdma,
                            output
                                .view_mut()
                                .tile::<m![R], 1, m![R = 1 #{!} R, Channels]>(done + rem + off),
                        );
                    }
                }
            };

        if const { !LIVE } {
            if const { R::SIZE == TILE } {
                run_chunk(device, 0, TILE, state, &mut ext, &mut output);
            } else {
                for chunk in 0..R::SIZE / TILE {
                    run_chunk(device, chunk, TILE, state, &mut ext, &mut output);
                }
            }
        } else {
            let total_chunks = R::SIZE / TILE;
            let active_chunks = live_rows.div_ceil(TILE).min(total_chunks);
            for chunk in 0..active_chunks {
                let rem = (live_rows - chunk * TILE).min(TILE);
                run_chunk(device, chunk, rem, state, &mut ext, &mut output);
            }
            if active_chunks < total_chunks {
                let mut zero_tile: BlockDm<bf16, GROUPS, SLICE_GROUPS, ROWS, Channels, Chips> =
                    DmTensor::new();
                zero_tile
                    .view_mut()
                    .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
                let rem_chunks = (total_chunks - active_chunks).min(total_chunks);
                for off in 0..rem_chunks {
                    zero_tile.view().to_hbm_view(
                        &mut device.tdma,
                        // SAFETY: `R == Chunks * GROUPS * ROWS`; zero inactive trailing chunks.
                        unsafe {
                            output.view_mut().reshape::<Chips, m![
                                { Chunks<R, TILE> },
                                { SGrp<R, TILE, GROUPS> },
                                { SRow<R, TILE, ROWS> },
                                Channels
                            ]>()
                        }
                        .tile::<m![{ Chunks<R, TILE> }], 1, m![
                            { Chunks<R, TILE> } = 1 #{!} ({ Chunks<R, TILE> }),
                            { SGrp<R, TILE, GROUPS> },
                            { SRow<R, TILE, ROWS> },
                            Channels
                        ]>(active_chunks + off),
                    );
                }
            }
        }
        output
    }
}

impl<'x, Taps, Channels, R, Chips, W, Env>
    Module<&'x HbmTensor<bf16, Chips, m![R, Channels]>, Env, &mut ConvState<Taps, Channels, Chips>>
    for CausalConv1d<Taps, Channels, Chips, W>
where
    Taps: AxisName,
    Channels: AxisName,
    R: AxisName,
    Chips: M,
    W: Borrow<HbmTensor<bf16, Chips, m![Taps, Channels]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Channels]>;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut ConvState<Taps, Channels, Chips>,
        input: &'x HbmTensor<bf16, Chips, m![R, Channels]>,
    ) -> Self::Output {
        if const { R::SIZE >= 256 && R::SIZE.is_multiple_of(256) } {
            self.convolve_tiled::<R, 256, 8, 8, 7, 32, false>(device, state, input, R::SIZE)
        } else if const { R::SIZE >= 32 && R::SIZE.is_multiple_of(32) } {
            self.convolve_tiled::<R, 32, 8, 8, 7, 4, false>(device, state, input, R::SIZE)
        } else {
            self.convolve_tiled::<R, 8, 1, 8, 1, 8, false>(device, state, input, R::SIZE)
        }
    }
}

impl<'x, 'l, Taps, Channels, R, Chips, W, Env>
    Module<
        (
            &'x HbmTensor<bf16, Chips, m![R, Channels]>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
        Env,
        &mut ConvState<Taps, Channels, Chips>,
    > for CausalConv1d<Taps, Channels, Chips, W>
where
    Taps: AxisName,
    Channels: AxisName,
    R: AxisName,
    Chips: M,
    W: Borrow<HbmTensor<bf16, Chips, m![Taps, Channels]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Channels]>;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut ConvState<Taps, Channels, Chips>,
        (input, live): (
            &'x HbmTensor<bf16, Chips, m![R, Channels]>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
    ) -> Self::Output {
        let count = live.extent::<m![R]>().clamp(1, R::SIZE);
        if const { R::SIZE >= 32 && R::SIZE.is_multiple_of(32) } {
            self.convolve_tiled::<R, 32, 8, 8, 7, 4, true>(device, state, input, count)
        } else {
            self.convolve_tiled::<R, 8, 1, 8, 1, 8, true>(device, state, input, count)
        }
    }
}

impl<'x, Taps, Channels, R, Chips, W, Env>
    Module<
        &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
        Env,
        &mut ConvState<Taps, Channels, Chips>,
    > for CausalConv1d<Taps, Channels, Chips, W>
where
    Taps: AxisName,
    Channels: AxisName,
    R: AxisName,
    Chips: M,
    W: Borrow<HbmTensor<bf16, Chips, m![Taps, Channels]>>,
{
    type Output = Small<HbmTensor<bf16, Chips, m![R, Channels]>>;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut ConvState<Taps, Channels, Chips>,
        input: &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
    ) -> Self::Output {
        let out = if const { R::SIZE >= 32 && R::SIZE.is_multiple_of(32) } {
            self.convolve_tiled::<R, 32, 8, 8, 7, 4, false>(device, state, &input.0, R::SIZE)
        } else {
            self.convolve_tiled::<R, 8, 1, 8, 1, 8, false>(device, state, &input.0, R::SIZE)
        };
        Small(out)
    }
}

impl<'x, 'l, Taps, Channels, R, Chips, W, Env>
    Module<
        (
            &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
        Env,
        &mut ConvState<Taps, Channels, Chips>,
    > for CausalConv1d<Taps, Channels, Chips, W>
where
    Taps: AxisName,
    Channels: AxisName,
    R: AxisName,
    Chips: M,
    W: Borrow<HbmTensor<bf16, Chips, m![Taps, Channels]>>,
{
    type Output = Small<HbmTensor<bf16, Chips, m![R, Channels]>>;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut ConvState<Taps, Channels, Chips>,
        (input, live): (
            &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
    ) -> Self::Output {
        let count = live.extent::<m![R]>().clamp(1, R::SIZE);
        let out = if const { R::SIZE >= 32 && R::SIZE.is_multiple_of(32) } {
            self.convolve_tiled::<R, 32, 8, 8, 7, 4, true>(device, state, &input.0, count)
        } else {
            self.convolve_tiled::<R, 8, 1, 8, 1, 8, true>(device, state, &input.0, count)
        };
        Small(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    axes![Taps = 4, Ch = 256, Rows8 = 8, Rows256 = 256, Rows512 = 512];

    #[device(chip = 1)]
    fn conv_small_r8(
        device: &mut Device,
        conv: &CausalConv1d<Taps, Ch, Chip>,
        state: &mut ConvState<Taps, Ch, Chip>,
        input: &HbmTensor<bf16, Chip, m![Rows8, Ch]>,
    ) -> HbmTensor<bf16, Chip, m![Rows8, Ch]> {
        let mut owned: HbmTensor<bf16, Chip, m![Rows8, Ch]> = HbmTensor::new();
        input.view().to_hbm_view(&mut device.tdma, owned.view_mut());
        conv.forward(device, (), state, &Small(owned)).0
    }

    #[device(chip = 1)]
    fn conv_full_r256(
        device: &mut Device,
        conv: &CausalConv1d<Taps, Ch, Chip>,
        state: &mut ConvState<Taps, Ch, Chip>,
        input: &HbmTensor<bf16, Chip, m![Rows256, Ch]>,
    ) -> HbmTensor<bf16, Chip, m![Rows256, Ch]> {
        conv.forward(device, (), state, input)
    }

    #[device(chip = 1)]
    fn conv_full_r512(
        device: &mut Device,
        conv: &CausalConv1d<Taps, Ch, Chip>,
        state: &mut ConvState<Taps, Ch, Chip>,
        input: &HbmTensor<bf16, Chip, m![Rows512, Ch]>,
    ) -> HbmTensor<bf16, Chip, m![Rows512, Ch]> {
        conv.forward(device, (), state, input)
    }

    fn assert_causal_step(
        step: usize,
        rows: usize,
        channels: usize,
        w_vals: &[f32],
        x_vals: &[f32],
        out: &[bf16],
        hist: &mut [Vec<f32>],
    ) {
        for r in 0..rows {
            let cur: Vec<f32> = (0..channels).map(|c| x_vals[r * channels + c]).collect();
            for c in 0..channels {
                let w0 = bf16::from_f32(w_vals[c]).to_f32();
                let w1 = bf16::from_f32(w_vals[channels + c]).to_f32();
                let w2 = bf16::from_f32(w_vals[2 * channels + c]).to_f32();
                let w3 = bf16::from_f32(w_vals[3 * channels + c]).to_f32();
                let expected = bf16::from_f32(
                    hist[0][c] * w0 + hist[1][c] * w1 + hist[2][c] * w2 + cur[c] * w3,
                )
                .to_f32();
                let got = out[r * channels + c].to_f32();
                assert!(
                    (got - expected).abs() <= 1e-2,
                    "step={step} r={r} c={c} got={got} expected={expected}"
                );
            }
            hist[0] = hist[1].clone();
            hist[1] = hist[2].clone();
            hist[2] = cur;
        }
    }

    /// Causal depthwise conv1d matches reference taps and carries 3-row ring state across calls.
    #[tokio::test(flavor = "current_thread")]
    async fn causal_conv1d_matches_reference_and_carries_state() {
        let mut device = crate::tests::open(conv_small_r8.topology());
        let w_vals: Vec<f32> = (0..Taps::SIZE * Ch::SIZE)
            .map(|i| {
                let tap = i / Ch::SIZE;
                let c = i % Ch::SIZE;
                (tap as f32 + 1.0) * 0.25 + (c % 4) as f32 * 0.0625
            })
            .collect();
        let weight =
            HostTensor::<bf16, m![Taps, Ch]>::from_vec(w_vals.iter().map(|&v| bf16::from_f32(v)))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let conv = CausalConv1d::<Taps, Ch, Chip>::new(weight);
        let mut state = HostTensor::<bf16, m![Taps, Ch]>::from_vec(vec![
            bf16::from_f32(0.0);
            Taps::SIZE * Ch::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

        let mut hist = vec![vec![0.0f32; Ch::SIZE]; 3];
        for step in 0..2 {
            let x_vals: Vec<f32> = (0..Rows8::SIZE * Ch::SIZE)
                .map(|i| {
                    let r = i / Ch::SIZE;
                    let c = i % Ch::SIZE;
                    bf16::from_f32(((step * 8 + r + 1) as f32) * 0.125 + (c % 8) as f32 * 0.0625)
                        .to_f32()
                })
                .collect();
            let input = HostTensor::<bf16, m![Rows8, Ch]>::from_vec(
                x_vals.iter().map(|&v| bf16::from_f32(v)),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let out = launch(conv_small_r8, (&mut device, &conv, &mut state, &input))
                .await
                .unwrap()
                .to_host::<m![Rows8, Ch]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            assert_causal_step(
                step,
                Rows8::SIZE,
                Ch::SIZE,
                &w_vals,
                &x_vals,
                &out,
                &mut hist,
            );
        }
    }

    /// Multi-chunk causal conv1d carries state across 256-row tiles and 512-row steps.
    #[tokio::test(flavor = "current_thread")]
    async fn causal_conv1d_r256_and_r512_match_reference() {
        let mut device = crate::tests::open(conv_full_r256.topology());
        let w_vals: Vec<f32> = (0..Taps::SIZE * Ch::SIZE)
            .map(|i| {
                let tap = i / Ch::SIZE;
                let c = i % Ch::SIZE;
                (tap as f32 + 1.0) * 0.25 + (c % 4) as f32 * 0.0625
            })
            .collect();
        let weight =
            HostTensor::<bf16, m![Taps, Ch]>::from_vec(w_vals.iter().map(|&v| bf16::from_f32(v)))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let conv = CausalConv1d::<Taps, Ch, Chip>::new(weight);

        let mut state256 = HostTensor::<bf16, m![Taps, Ch]>::from_vec(vec![
            bf16::from_f32(0.0);
            Taps::SIZE * Ch::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let mut hist256 = vec![vec![0.0f32; Ch::SIZE]; 3];
        for step in 0..2 {
            let x_vals: Vec<f32> = (0..Rows256::SIZE * Ch::SIZE)
                .map(|i| {
                    let r = i / Ch::SIZE;
                    let c = i % Ch::SIZE;
                    bf16::from_f32(
                        ((step * 256 + r + 1) % 31) as f32 * 0.0625 + (c % 8) as f32 * 0.03125,
                    )
                    .to_f32()
                })
                .collect();
            let input = HostTensor::<bf16, m![Rows256, Ch]>::from_vec(
                x_vals.iter().map(|&v| bf16::from_f32(v)),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let out = launch(conv_full_r256, (&mut device, &conv, &mut state256, &input))
                .await
                .unwrap()
                .to_host::<m![Rows256, Ch]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            assert_causal_step(
                step,
                Rows256::SIZE,
                Ch::SIZE,
                &w_vals,
                &x_vals,
                &out,
                &mut hist256,
            );
        }

        let mut state512 = HostTensor::<bf16, m![Taps, Ch]>::from_vec(vec![
            bf16::from_f32(0.0);
            Taps::SIZE * Ch::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let mut hist512 = vec![vec![0.0f32; Ch::SIZE]; 3];
        let x_vals: Vec<f32> = (0..Rows512::SIZE * Ch::SIZE)
            .map(|i| {
                let r = i / Ch::SIZE;
                let c = i % Ch::SIZE;
                bf16::from_f32(((r + 1) % 37) as f32 * 0.0625 + (c % 8) as f32 * 0.03125).to_f32()
            })
            .collect();
        let input = HostTensor::<bf16, m![Rows512, Ch]>::from_vec(
            x_vals.iter().map(|&v| bf16::from_f32(v)),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let out = launch(conv_full_r512, (&mut device, &conv, &mut state512, &input))
            .await
            .unwrap()
            .to_host::<m![Rows512, Ch]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        assert_causal_step(
            0,
            Rows512::SIZE,
            Ch::SIZE,
            &w_vals,
            &x_vals,
            &out,
            &mut hist512,
        );
    }

    axes![ChBlock = 2048, Rows64 = 64];

    #[device(chip = 1)]
    fn conv_block_r64(
        device: &mut Device,
        conv: &CausalConv1d<Taps, ChBlock, Chip>,
        state: &mut ConvState<Taps, ChBlock, Chip>,
        input: &HbmTensor<bf16, Chip, m![Rows64, ChBlock]>,
    ) -> HbmTensor<bf16, Chip, m![Rows64, ChBlock]> {
        conv.forward(device, (), state, input)
    }

    /// Block causal conv1d matches reference taps and carries 3-row ring state across steps.
    #[tokio::test(flavor = "current_thread")]
    async fn block_causal_conv1d_matches_reference_and_carries_state() {
        let mut device = crate::tests::open(conv_block_r64.topology());
        let w_vals: Vec<f32> = (0..Taps::SIZE * ChBlock::SIZE)
            .map(|i| {
                let tap = i / ChBlock::SIZE;
                let c = i % ChBlock::SIZE;
                (tap as f32 + 1.0) * 0.25 + (c % 4) as f32 * 0.0625
            })
            .collect();
        let weight = HostTensor::<bf16, m![Taps, ChBlock]>::from_vec(
            w_vals.iter().map(|&v| bf16::from_f32(v)),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let conv = CausalConv1d::<Taps, ChBlock, Chip>::new(weight);
        let mut state = HostTensor::<bf16, m![Taps, ChBlock]>::from_vec(vec![
            bf16::from_f32(0.0);
            Taps::SIZE
                * ChBlock::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

        let mut hist = vec![vec![0.0f32; ChBlock::SIZE]; 3];
        for step in 0..2 {
            let x_vals: Vec<f32> = (0..Rows64::SIZE * ChBlock::SIZE)
                .map(|i| {
                    let r = i / ChBlock::SIZE;
                    let c = i % ChBlock::SIZE;
                    bf16::from_f32(((step * 64 + r + 1) as f32) * 0.0625 + (c % 8) as f32 * 0.03125)
                        .to_f32()
                })
                .collect();
            let input = HostTensor::<bf16, m![Rows64, ChBlock]>::from_vec(
                x_vals.iter().map(|&v| bf16::from_f32(v)),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let out = launch(conv_block_r64, (&mut device, &conv, &mut state, &input))
                .await
                .unwrap()
                .to_host::<m![Rows64, ChBlock]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            assert_causal_step(
                step,
                Rows64::SIZE,
                ChBlock::SIZE,
                &w_vals,
                &x_vals,
                &out,
                &mut hist,
            );
        }
    }
}
