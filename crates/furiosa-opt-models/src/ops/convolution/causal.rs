//! Depthwise causal 1D convolution with per-stream ring state over [`Module`].

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::load::Load;
use crate::ops::convolution::windowed::PadMode;
use crate::schedule::algebra::{Context, Method, PlainEnv, Quant, Transfer};
use crate::tensor::live::Small;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;

/// Ring buffer holding the most recent `Taps` input rows (`Taps - 1` active history taps).
pub type ConvState<Taps, Channels, Chips = Chip> = HbmTensor<bf16, Chips, m![Taps, Channels]>;

axes![ConvHist = 3, ZeroSlab = 8];

#[derive(Clone, Debug)]
struct SlabCount<R, const TILE: usize>(PhantomData<R>);

impl<R: AxisName, const TILE: usize> AxisName for SlabCount<R, TILE> {
    const NAME: Ident = Ident::new("ConvSlabCount");
    const SIZE: usize = if TILE >= ZeroSlab::SIZE
        && R::SIZE >= ZeroSlab::SIZE
        && R::SIZE.is_multiple_of(ZeroSlab::SIZE)
    {
        R::SIZE / ZeroSlab::SIZE
    } else {
        1
    };
}

#[derive(Clone, Debug)]
struct SafeSlab<R, const TILE: usize>(PhantomData<R>);

impl<R: AxisName, const TILE: usize> AxisName for SafeSlab<R, TILE> {
    const NAME: Ident = Ident::new("ConvSlab");
    const SIZE: usize = if TILE >= ZeroSlab::SIZE
        && R::SIZE >= ZeroSlab::SIZE
        && R::SIZE.is_multiple_of(ZeroSlab::SIZE)
    {
        ZeroSlab::SIZE
    } else {
        R::SIZE
    };
}

#[derive(Clone, Debug)]
struct ConvLane<C>(PhantomData<C>);

impl<C: AxisName> AxisName for ConvLane<C> {
    const NAME: Ident = Ident::new("ConvLane");
    const SIZE: usize = {
        let half = C::SIZE / 2;
        let mut slices = 32;
        while slices > 1 && !(half.is_multiple_of(slices * 128)) {
            slices /= 2;
        }
        half / slices
    };
}

#[derive(Clone, Debug)]
struct SliceGroups<C>(PhantomData<C>);

impl<C: AxisName> AxisName for SliceGroups<C> {
    const NAME: Ident = Ident::new("ConvSliceGroups");
    const SIZE: usize = {
        let ch_slices = (C::SIZE / 2) / ConvLane::<C>::SIZE;
        256 / ch_slices
    };
}

#[derive(Clone, Debug)]
struct GroupAxis<C, const GROUPS: usize>(PhantomData<C>);

impl<C: AxisName, const GROUPS: usize> AxisName for GroupAxis<C, GROUPS> {
    const NAME: Ident = Ident::new("ConvGroup");
    const SIZE: usize = if GROUPS <= SliceGroups::<C>::SIZE {
        GROUPS
    } else {
        1
    };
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
    const SIZE: usize = (ROWS + 3).next_multiple_of(4);
}

#[derive(Clone, Debug)]
struct ChunkCount<R, C, const TILE: usize, const GROUPS: usize>(PhantomData<(R, C)>);

impl<R: AxisName, C: AxisName, const TILE: usize, const GROUPS: usize> AxisName
    for ChunkCount<R, C, TILE, GROUPS>
{
    const NAME: Ident = Ident::new("ConvChunkCount");
    const SIZE: usize =
        if R::SIZE >= TILE && R::SIZE.is_multiple_of(TILE) && GROUPS <= SliceGroups::<C>::SIZE {
            R::SIZE / TILE
        } else {
            1
        };
}

#[derive(Clone, Debug)]
struct SafeGroup<R, C, const TILE: usize, const GROUPS: usize>(PhantomData<(R, C)>);

impl<R: AxisName, C: AxisName, const TILE: usize, const GROUPS: usize> AxisName
    for SafeGroup<R, C, TILE, GROUPS>
{
    const NAME: Ident = Ident::new("ConvGroup");
    const SIZE: usize =
        if R::SIZE >= TILE && R::SIZE.is_multiple_of(TILE) && GROUPS <= SliceGroups::<C>::SIZE {
            GROUPS
        } else {
            1
        };
}

#[derive(Clone, Debug)]
struct SafeRow<R, C, const TILE: usize, const GROUPS: usize, const ROWS: usize>(
    PhantomData<(R, C)>,
);

impl<R: AxisName, C: AxisName, const TILE: usize, const GROUPS: usize, const ROWS: usize> AxisName
    for SafeRow<R, C, TILE, GROUPS, ROWS>
{
    const NAME: Ident = Ident::new("ConvRow");
    const SIZE: usize =
        if R::SIZE >= TILE && R::SIZE.is_multiple_of(TILE) && GROUPS <= SliceGroups::<C>::SIZE {
            ROWS
        } else {
            R::SIZE
        };
}

type Cln<C> = Symbol<ConvLane<C>>;
type Slg<C> = Symbol<SliceGroups<C>>;
type SGrp<R, C, const TILE: usize, const GROUPS: usize> = Symbol<SafeGroup<R, C, TILE, GROUPS>>;
type SRow<R, C, const TILE: usize, const GROUPS: usize, const ROWS: usize> =
    Symbol<SafeRow<R, C, TILE, GROUPS, ROWS>>;

type Cl<C> = m![C / (C / 2)];
type Grp<C, const GROUPS: usize> = Symbol<GroupAxis<C, GROUPS>>;
type Row<const ROWS: usize> = Symbol<RowAxis<ROWS>>;
type Ext<const ROWS: usize> = Symbol<ExtAxis<ROWS>>;
type Sl<C, const GROUPS: usize> = m![{ Grp<C, GROUPS> } # ({ Slg<C> }), C % (C / 2) / ({ Cln<C> })];
type SingleSl<C> = m![1 # ({ Slg<C> }), C % (C / 2) / ({ Cln<C> })];
type Chunks<R, C, const TILE: usize, const GROUPS: usize> = Symbol<ChunkCount<R, C, TILE, GROUPS>>;
type RowVrf<C, const GROUPS: usize, Chips> =
    VrfTensor<f32, Chips, Cl<C>, Sl<C, GROUPS>, m![C % ({ Cln<C> })]>;
type BlockDm<D, const GROUPS: usize, const ROWS: usize, C, Chips> =
    DmTensor<D, Chips, Cl<C>, Sl<C, GROUPS>, m![{ Row<ROWS> }, C % ({ Cln<C> })]>;
type TapsDm<Taps, const GROUPS: usize, const ROWS: usize, C, Chips> =
    DmTensor<f32, Chips, Cl<C>, Sl<C, GROUPS>, m![Taps, { Row<ROWS> }, C % ({ Cln<C> })]>;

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
    fn tap_vrf<const GROUPS: usize>(
        device: &mut Device,
        all_taps: &DmTensor<
            bf16,
            Chips,
            Cl<Channels>,
            Sl<Channels, GROUPS>,
            m![Taps, Channels % ({ Cln<Channels> })],
        >,
        tap: usize,
    ) -> RowVrf<Channels, GROUPS, Chips> {
        let row = all_taps
            .view()
            .tile::<m![Taps], 1, m![Taps = 1 # Taps, Channels % ({ Cln<Channels> })]>(tap);
        device
            .sub
            .begin(row)
            .fetch::<m![Channels % ({ Cln<Channels> }) / 8], m![Channels % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Channels % ({ Cln<Channels> }) / 8], m![Channels % 8]>()
            .to_vrf()
    }

    fn mul_tap_into<const GROUPS: usize, const ROWS: usize>(
        device: &mut Device,
        ext: &DmTensor<
            bf16,
            Chips,
            Cl<Channels>,
            Sl<Channels, GROUPS>,
            m![{ Ext<ROWS> }, Channels % ({ Cln<Channels> })],
        >,
        tap: usize,
        weight: &RowVrf<Channels, GROUPS, Chips>,
        taps: &mut TapsDm<Taps, GROUPS, ROWS, Channels, Chips>,
    ) {
        let window = ext.view().tile::<m![{ Ext<ROWS> }], ROWS, m![
            { Ext<ROWS> } = { ROWS } # ({ Ext<ROWS> }),
            Channels % ({ Cln<Channels> })
        ]>(tap);
        // SAFETY: `Ext = ROWS + 3`; renaming preserves padded row count and 256B row stride.
        let window: DmTensorView<
            '_,
            bf16,
            Chips,
            Cl<Channels>,
            Sl<Channels, GROUPS>,
            m![{ Row<ROWS> } # ({ Ext<ROWS> }), Channels % ({ Cln<Channels> })],
        > = unsafe { window.reshape() };
        device
            .main
            .begin(window)
            .fetch::<m![{ Row<ROWS> }, Channels % ({ Cln<Channels> }) / 8], m![Channels % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Row<ROWS> }, Channels % ({ Cln<Channels> }) / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Row<ROWS> }, Channels % ({ Cln<Channels> }) / 4],
                m![Channels % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight)
            .vector_widen_concat::<
                m![{ Row<ROWS> }, Channels % ({ Cln<Channels> }) / 8],
                m![Channels % 8],
            >()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit_view(taps.view_mut().tile::<m![Taps], 1, m![
                Taps = 1 #{!} Taps,
                { Row<ROWS> },
                Channels % ({ Cln<Channels> })
            ]>(tap));
    }

    fn sum_taps_bf16<const GROUPS: usize, const ROWS: usize>(
        device: &mut Device,
        taps: &TapsDm<Taps, GROUPS, ROWS, Channels, Chips>,
    ) -> BlockDm<bf16, GROUPS, ROWS, Channels, Chips> {
        device
            .main
            .begin(taps.view())
            .fetch::<m![{ Row<ROWS> }, Channels % ({ Cln<Channels> }) / 8, Taps], m![Channels % 8]>()
            .collect::<m![{ Row<ROWS> }, Channels % ({ Cln<Channels> }) / 8, Taps], m![Channels % 8]>(
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Row<ROWS> }, Channels % ({ Cln<Channels> }) / 4, Taps],
                m![Channels % 4],
            >()
            .vector_intra_slice_reduce::<
                Taps,
                m![{ Row<ROWS> }, Channels % ({ Cln<Channels> }) / 4],
                m![Channels % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<
                m![{ Row<ROWS> }, Channels % ({ Cln<Channels> }) / 8],
                m![Channels % 8],
            >()
            .vector_final()
            .cast::<bf16, m![Channels % 8 # 16]>()
            .commit_trim::<m![Channels % 8]>()
            .commit()
    }

    fn convolve_tiled<
        R: AxisName,
        const TILE: usize,
        const GROUPS: usize,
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
                    && Channels::SIZE <= 65536
            );
            assert!(
                GROUPS >= 1
                    && ((GROUPS == 1 && PREV == 1) || (GROUPS > 1 && PREV == GROUPS - 1))
                    && ROWS >= 4
                    && TILE == GROUPS * ROWS
            );
        }
        assert!(
            GROUPS <= SliceGroups::<Channels>::SIZE
                && R::SIZE >= TILE
                && R::SIZE.is_multiple_of(TILE)
        );
        let weight = self.weight.borrow();
        let mut w_bcast: DmTensor<
            bf16,
            Chips,
            Cl<Channels>,
            m![
                ({ Grp<Channels, GROUPS> }) # ({ Slg<Channels> }),
                Channels % (Channels / 2) / ({ Cln<Channels> })
            ],
            m![Taps, Channels % ({ Cln<Channels> })],
        > = DmTensor::new();
        weight
            .view()
            .to_dm_view(&mut device.tdma, w_bcast.view_mut());
        // SAFETY: `GROUPS` broadcast slices match `Grp<Channels, GROUPS>` identically.
        let w_all: DmTensor<
            bf16,
            Chips,
            Cl<Channels>,
            Sl<Channels, GROUPS>,
            m![Taps, Channels % ({ Cln<Channels> })],
        > = unsafe { w_bcast.reshape() };
        let w0 = Self::tap_vrf::<GROUPS>(device, &w_all, 0);
        let w1 = Self::tap_vrf::<GROUPS>(device, &w_all, 1);
        let w2 = Self::tap_vrf::<GROUPS>(device, &w_all, 2);
        let w3 = Self::tap_vrf::<GROUPS>(device, &w_all, 3);

        let mut output: HbmTensor<bf16, Chips, m![R, Channels]> = HbmTensor::new();
        let mut ext: DmTensor<
            bf16,
            Chips,
            Cl<Channels>,
            Sl<Channels, GROUPS>,
            m![{ Ext<ROWS> }, Channels % ({ Cln<Channels> })],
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
                Sl<Channels, GROUPS>,
                m![{ Ext<ROWS> }, Channels % ({ Cln<Channels> })],
            >,
             output: &mut HbmTensor<bf16, Chips, m![R, Channels]>| {
                let done = chunk * TILE;
                let chunk_in = || {
                    // SAFETY: `R == Chunks * GROUPS * ROWS` on live paths; `SGrp * SRow` matches `R` otherwise.
                    unsafe {
                    input.view().reshape::<Chips, m![
                        { Chunks<R, Channels, TILE, GROUPS> },
                        { SGrp<R, Channels, TILE, GROUPS> },
                        { SRow<R, Channels, TILE, GROUPS, ROWS> },
                        Channels
                    ]>()
                }
                .tile::<m![{ Chunks<R, Channels, TILE, GROUPS> }], 1, m![
                    { Chunks<R, Channels, TILE, GROUPS> } = 1 # ({ Chunks<R, Channels, TILE, GROUPS> }),
                    { SGrp<R, Channels, TILE, GROUPS> },
                    { SRow<R, Channels, TILE, GROUPS, ROWS> },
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
                            Channels % ({ Cln<Channels> })
                        ]>(0)
                        .reshape::<
                            Chips,
                            Cl<Channels>,
                            m![1 #{!} ({ Slg<Channels> }), Channels % (Channels / 2) / ({ Cln<Channels> })],
                            m![ConvHist #{!} ({ Ext<ROWS> }), Channels % ({ Cln<Channels> })],
                        >()
                });
                } else {
                    let mut halo: HbmTensor<
                        bf16,
                        Chips,
                        m![{ Grp<Channels, GROUPS> }, ConvHist, Channels],
                    > = HbmTensor::new();
                    // SAFETY: group 0 halo comes from `state[0..3]`.
                    unsafe {
                        state
                            .view()
                            .tile::<m![Taps], 3, m![Taps = 3 # Taps, Channels]>(0)
                            .reshape::<Chips, m![ConvHist # Taps, Channels]>()
                    }
                    .to_hbm_view(
                        &mut device.tdma,
                        halo.view_mut().tile::<m![{ Grp<Channels, GROUPS> }], 1, m![
                            { Grp<Channels, GROUPS> } = 1 #{!} ({ Grp<Channels, GROUPS> }),
                            ConvHist,
                            Channels
                        ]>(0),
                    );
                    let prev_tail = chunk_in()
                        .tile::<m![{ SGrp<R, Channels, TILE, GROUPS> }], PREV, m![
                            { Chunks<R, Channels, TILE, GROUPS> } = 1 # ({ Chunks<R, Channels, TILE, GROUPS> }),
                            { SGrp<R, Channels, TILE, GROUPS> } = { PREV } # ({ SGrp<R, Channels, TILE, GROUPS> }),
                            { SRow<R, Channels, TILE, GROUPS, ROWS> },
                            Channels
                        ]>(0)
                        .tile::<m![{ SRow<R, Channels, TILE, GROUPS, ROWS> }], 3, m![
                            { Chunks<R, Channels, TILE, GROUPS> } = 1 # ({ Chunks<R, Channels, TILE, GROUPS> }),
                            { SGrp<R, Channels, TILE, GROUPS> } = { PREV } # ({ SGrp<R, Channels, TILE, GROUPS> }),
                            { SRow<R, Channels, TILE, GROUPS, ROWS> } = 3 # ({ SRow<R, Channels, TILE, GROUPS, ROWS> }),
                            Channels
                        ]>(ROWS - 3);
                    // SAFETY: groups `1..GROUPS` receive the trailing 3 rows of groups `0..GROUPS-1`.
                    unsafe {
                        prev_tail.reshape::<Chips, m![
                            { Chunks<R, Channels, TILE, GROUPS> } = 1 # ({ Chunks<R, Channels, TILE, GROUPS> }),
                            { SGrp<R, Channels, TILE, GROUPS> } = { PREV } # ({ SGrp<R, Channels, TILE, GROUPS> }),
                            ConvHist # ({ SRow<R, Channels, TILE, GROUPS, ROWS> }),
                            Channels
                        ]>()
                    }
                    .to_hbm_view(
                        &mut device.tdma,
                        halo.view_mut().tile::<m![{ Grp<Channels, GROUPS> }], PREV, m![
                            { Grp<Channels, GROUPS> } = { PREV } #{!} ({ Grp<Channels, GROUPS> }),
                            ConvHist,
                            Channels
                        ]>(1),
                    );
                    // SAFETY: `ext[0..3]` holds the 3 halo rows for each slice group.
                    halo.view().to_dm_view(&mut device.tdma, unsafe {
                        ext.view_mut()
                            .tile::<m![{ Ext<ROWS> }], 3, m![
                                { Ext<ROWS> } = 3 #{!} ({ Ext<ROWS> }),
                                Channels % ({ Cln<Channels> })
                            ]>(0)
                            .reshape::<Chips, Cl<Channels>, Sl<Channels, GROUPS>, m![
                                ConvHist #{!} ({ Ext<ROWS> }),
                                Channels % ({ Cln<Channels> })
                            ]>()
                    });
                }

                // SAFETY: `ext[3..ROWS+3]` matches `Row<ROWS>` with 256B per slice row.
                chunk_in().to_dm_view(&mut device.tdma, unsafe {
                    ext.view_mut()
                        .tile::<m![{ Ext<ROWS> }], ROWS, m![
                            { Ext<ROWS> } = { ROWS } #{!} ({ Ext<ROWS> }),
                            Channels % ({ Cln<Channels> })
                        ]>(3)
                        .reshape::<Chips, Cl<Channels>, Sl<Channels, GROUPS>, m![
                            { Row<ROWS> } #{!} ({ Ext<ROWS> }),
                            Channels % ({ Cln<Channels> })
                        ]>()
                });

                let mut taps: TapsDm<Taps, GROUPS, ROWS, Channels, Chips> = DmTensor::new();
                Self::mul_tap_into::<GROUPS, ROWS>(device, ext, 0, &w0, &mut taps);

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
                        .tile::<m![{ SGrp<R, Channels, TILE, GROUPS> }], 1, m![
                            { Chunks<R, Channels, TILE, GROUPS> } = 1 # ({ Chunks<R, Channels, TILE, GROUPS> }),
                            { SGrp<R, Channels, TILE, GROUPS> } = 1 # ({ SGrp<R, Channels, TILE, GROUPS> }),
                            { SRow<R, Channels, TILE, GROUPS, ROWS> },
                            Channels
                        ]>(GROUPS - 1)
                        .tile::<m![{ SRow<R, Channels, TILE, GROUPS, ROWS> }], 3, m![
                            { Chunks<R, Channels, TILE, GROUPS> } = 1 # ({ Chunks<R, Channels, TILE, GROUPS> }),
                            { SGrp<R, Channels, TILE, GROUPS> } = 1 # ({ SGrp<R, Channels, TILE, GROUPS> }),
                            { SRow<R, Channels, TILE, GROUPS, ROWS> } = 3 # ({ SRow<R, Channels, TILE, GROUPS, ROWS> }),
                            Channels
                        ]>(ROWS - 3)
                        .reshape::<Chips, m![
                            { Chunks<R, Channels, TILE, GROUPS> } = 1 # ({ Chunks<R, Channels, TILE, GROUPS> }),
                            { SGrp<R, Channels, TILE, GROUPS> } = 1 # ({ SGrp<R, Channels, TILE, GROUPS> }),
                            ConvHist # ({ SRow<R, Channels, TILE, GROUPS, ROWS> }),
                            Channels
                        ]>()
                }
                .to_hbm_view(&mut device.tdma, state_dst);
                } else if rem == TILE {
                    // SAFETY: full chunk's final 3 rows live in group `GROUPS - 1`, rows `ROWS - 3..ROWS`.
                    unsafe {
                    chunk_in()
                        .tile::<m![{ SGrp<R, Channels, TILE, GROUPS> }], 1, m![
                            { Chunks<R, Channels, TILE, GROUPS> } = 1 # ({ Chunks<R, Channels, TILE, GROUPS> }),
                            { SGrp<R, Channels, TILE, GROUPS> } = 1 # ({ SGrp<R, Channels, TILE, GROUPS> }),
                            { SRow<R, Channels, TILE, GROUPS, ROWS> },
                            Channels
                        ]>(GROUPS - 1)
                        .tile::<m![{ SRow<R, Channels, TILE, GROUPS, ROWS> }], 3, m![
                            { Chunks<R, Channels, TILE, GROUPS> } = 1 # ({ Chunks<R, Channels, TILE, GROUPS> }),
                            { SGrp<R, Channels, TILE, GROUPS> } = 1 # ({ SGrp<R, Channels, TILE, GROUPS> }),
                            { SRow<R, Channels, TILE, GROUPS, ROWS> } = 3 # ({ SRow<R, Channels, TILE, GROUPS, ROWS> }),
                            Channels
                        ]>(ROWS - 3)
                        .reshape::<Chips, m![
                            { Chunks<R, Channels, TILE, GROUPS> } = 1 # ({ Chunks<R, Channels, TILE, GROUPS> }),
                            { SGrp<R, Channels, TILE, GROUPS> } = 1 # ({ SGrp<R, Channels, TILE, GROUPS> }),
                            ConvHist # ({ SRow<R, Channels, TILE, GROUPS, ROWS> }),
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
                        .slice_tile::<m![{ Grp<Channels, GROUPS> } # ({ Slg<Channels> })], 1, m![
                            1 # ({ Slg<Channels> }),
                            Channels % (Channels / 2) / ({ Cln<Channels> })
                        ]>(0)
                        .tile::<m![{ Ext<ROWS> }], 3, m![
                            { Ext<ROWS> } = 3 # ({ Ext<ROWS> }),
                            Channels % ({ Cln<Channels> })
                        ]>(rem)
                        .reshape::<Chips, Cl<Channels>, SingleSl<Channels>, m![
                            ConvHist # ({ Ext<ROWS> }),
                            Channels % ({ Cln<Channels> })
                        ]>()
                    }
                    .to_hbm_view(&mut device.tdma, state_dst);
                }

                Self::mul_tap_into::<GROUPS, ROWS>(device, ext, 1, &w1, &mut taps);
                Self::mul_tap_into::<GROUPS, ROWS>(device, ext, 2, &w2, &mut taps);
                Self::mul_tap_into::<GROUPS, ROWS>(device, ext, 3, &w3, &mut taps);
                let y = Self::sum_taps_bf16::<GROUPS, ROWS>(device, &taps);

                y.view().to_hbm_view(
                &mut device.tdma,
                // SAFETY: `R == Chunks * GROUPS * ROWS`; chunk writes `TILE` unpadded rows.
                unsafe {
                    output.view_mut().reshape::<Chips, m![
                        { Chunks<R, Channels, TILE, GROUPS> },
                        { SGrp<R, Channels, TILE, GROUPS> },
                        { SRow<R, Channels, TILE, GROUPS, ROWS> },
                        Channels
                    ]>()
                }
                .tile::<m![{ Chunks<R, Channels, TILE, GROUPS> }], 1, m![
                    { Chunks<R, Channels, TILE, GROUPS> } = 1 #{!} ({ Chunks<R, Channels, TILE, GROUPS> }),
                    { SGrp<R, Channels, TILE, GROUPS> },
                    { SRow<R, Channels, TILE, GROUPS, ROWS> },
                    Channels
                ]>(chunk),
            );

                if const { LIVE } && rem < TILE {
                    if const {
                        TILE >= ZeroSlab::SIZE
                            && R::SIZE >= ZeroSlab::SIZE
                            && R::SIZE.is_multiple_of(ZeroSlab::SIZE)
                    } {
                        let aligned = (rem.div_ceil(ZeroSlab::SIZE) * ZeroSlab::SIZE).min(TILE);
                        let lead = (aligned - rem).min(ZeroSlab::SIZE);
                        if lead > 0 {
                            let mut zero_row: DmTensor<
                                bf16,
                                Chips,
                                Cl<Channels>,
                                SingleSl<Channels>,
                                m![Channels % ({ Cln<Channels> })],
                            > = DmTensor::new();
                            zero_row
                                .view_mut()
                                .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
                            for off in 0..lead {
                                zero_row.view().to_hbm_view(
                                    &mut device.tdma,
                                    output
                                        .view_mut()
                                        .tile::<m![R], 1, m![R = 1 #{!} R, Channels]>(
                                            done + rem + off,
                                        ),
                                );
                            }
                        }
                        let slabs = ((TILE - aligned) / ZeroSlab::SIZE).min(TILE / ZeroSlab::SIZE);
                        if slabs > 0 {
                            type Sc<R, const T: usize> = Symbol<SlabCount<R, T>>;
                            type Ss<R, const T: usize> = Symbol<SafeSlab<R, T>>;
                            let mut zero_slab: DmTensor<
                                bf16,
                                Chips,
                                Cl<Channels>,
                                SingleSl<Channels>,
                                m![{ Ss<R, TILE> }, Channels % ({ Cln<Channels> })],
                            > = DmTensor::new();
                            zero_slab
                                .view_mut()
                                .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
                            let base_slab = (done + aligned) / ZeroSlab::SIZE;
                            for off in 0..slabs {
                                zero_slab.view().to_hbm_view(
                                    &mut device.tdma,
                                    // SAFETY: `R == SlabCount * SafeSlab`; zeros aligned trailing slabs.
                                    unsafe {
                                        output.view_mut().reshape::<Chips, m![
                                            { Sc<R, TILE> },
                                            { Ss<R, TILE> },
                                            Channels
                                        ]>(
                                        )
                                    }
                                    .tile::<m![{ Sc<R, TILE> }], 1, m![
                                        { Sc<R, TILE> } = 1 #{!} ({ Sc<R, TILE> }),
                                        { Ss<R, TILE> },
                                        Channels
                                    ]>(base_slab + off),
                                );
                            }
                        }
                    } else {
                        let mut zero_row: DmTensor<
                            bf16,
                            Chips,
                            Cl<Channels>,
                            SingleSl<Channels>,
                            m![Channels % ({ Cln<Channels> })],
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
                let mut zero_tile: BlockDm<bf16, GROUPS, ROWS, Channels, Chips> = DmTensor::new();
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
                                { Chunks<R, Channels, TILE, GROUPS> },
                                { SGrp<R, Channels, TILE, GROUPS> },
                                { SRow<R, Channels, TILE, GROUPS, ROWS> },
                                Channels
                            ]>()
                        }
                        .tile::<m![{ Chunks<R, Channels, TILE, GROUPS> }], 1, m![
                            { Chunks<R, Channels, TILE, GROUPS> } = 1 #{!} ({ Chunks<R, Channels, TILE, GROUPS> }),
                            { SGrp<R, Channels, TILE, GROUPS> },
                            { SRow<R, Channels, TILE, GROUPS, ROWS> },
                            Channels
                        ]>(active_chunks + off),
                    );
                }
            }
        }
        output
    }
}

impl<
    'x,
    Taps,
    Channels,
    R,
    Chips,
    W,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        &'x HbmTensor<bf16, Chips, m![R, Channels]>,
        Method<CONTEXT, TRANSFER, QUANT>,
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
        _: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut ConvState<Taps, Channels, Chips>,
        input: &'x HbmTensor<bf16, Chips, m![R, Channels]>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "CausalConv1d executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "CausalConv1d requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "CausalConv1d requires Quant::Inherit or Quant::Bf16"
            );
        }
        if const { R::SIZE >= 256 && R::SIZE.is_multiple_of(256) && SliceGroups::<Channels>::SIZE >= 32 }
        {
            self.convolve_tiled::<R, 256, 32, 31, 8, false>(device, state, input, R::SIZE)
        } else if const {
            R::SIZE >= 128 && R::SIZE.is_multiple_of(128) && SliceGroups::<Channels>::SIZE >= 32
        } {
            self.convolve_tiled::<R, 128, 32, 31, 4, false>(device, state, input, R::SIZE)
        } else if const { R::SIZE >= 256 && R::SIZE.is_multiple_of(256) } {
            self.convolve_tiled::<R, 256, 8, 7, 32, false>(device, state, input, R::SIZE)
        } else if const {
            R::SIZE >= 64 && R::SIZE.is_multiple_of(64) && SliceGroups::<Channels>::SIZE >= 16
        } {
            self.convolve_tiled::<R, 64, 16, 15, 4, false>(device, state, input, R::SIZE)
        } else if const { R::SIZE >= 64 && R::SIZE.is_multiple_of(64) } {
            self.convolve_tiled::<R, 64, 8, 7, 8, false>(device, state, input, R::SIZE)
        } else if const { R::SIZE >= 32 && R::SIZE.is_multiple_of(32) } {
            self.convolve_tiled::<R, 32, 8, 7, 4, false>(device, state, input, R::SIZE)
        } else {
            self.convolve_tiled::<R, 8, 1, 1, 8, false>(device, state, input, R::SIZE)
        }
    }
}

impl<'x, Taps, Channels, R, Chips, W, PlainEnvArg: PlainEnv>
    Module<
        &'x HbmTensor<bf16, Chips, m![R, Channels]>,
        PlainEnvArg,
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

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut ConvState<Taps, Channels, Chips>,
        input: &'x HbmTensor<bf16, Chips, m![R, Channels]>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<
    'x,
    'l,
    Taps,
    Channels,
    R,
    Chips,
    W,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &'x HbmTensor<bf16, Chips, m![R, Channels]>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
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
        _: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut ConvState<Taps, Channels, Chips>,
        (input, live): (
            &'x HbmTensor<bf16, Chips, m![R, Channels]>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "CausalConv1d executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "CausalConv1d requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "CausalConv1d requires Quant::Inherit or Quant::Bf16"
            );
        }
        let count = live.extent::<m![R]>().clamp(1, R::SIZE);
        if const { R::SIZE >= 512 && R::SIZE.is_multiple_of(256) && SliceGroups::<Channels>::SIZE >= 32 }
        {
            self.convolve_tiled::<R, 256, 32, 31, 8, true>(device, state, input, count)
        } else if const {
            R::SIZE >= 128 && R::SIZE.is_multiple_of(128) && SliceGroups::<Channels>::SIZE >= 32
        } {
            self.convolve_tiled::<R, 128, 32, 31, 4, true>(device, state, input, count)
        } else if const { R::SIZE >= 256 && R::SIZE.is_multiple_of(256) } {
            self.convolve_tiled::<R, 256, 8, 7, 32, true>(device, state, input, count)
        } else if const { R::SIZE >= 32 && R::SIZE.is_multiple_of(32) } {
            self.convolve_tiled::<R, 32, 8, 7, 4, true>(device, state, input, count)
        } else {
            self.convolve_tiled::<R, 8, 1, 1, 8, true>(device, state, input, count)
        }
    }
}

impl<'x, 'l, Taps, Channels, R, Chips, W, PlainEnvArg: PlainEnv>
    Module<
        (
            &'x HbmTensor<bf16, Chips, m![R, Channels]>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
        PlainEnvArg,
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

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut ConvState<Taps, Channels, Chips>,
        input: (
            &'x HbmTensor<bf16, Chips, m![R, Channels]>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<
    'x,
    Taps,
    Channels,
    R,
    Chips,
    W,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
        Method<CONTEXT, TRANSFER, QUANT>,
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
        _: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut ConvState<Taps, Channels, Chips>,
        input: &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "CausalConv1d executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "CausalConv1d requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "CausalConv1d requires Quant::Inherit or Quant::Bf16"
            );
        }
        let out = if const {
            R::SIZE >= 64 && R::SIZE.is_multiple_of(64) && SliceGroups::<Channels>::SIZE >= 16
        } {
            self.convolve_tiled::<R, 64, 16, 15, 4, false>(device, state, &input.0, R::SIZE)
        } else if const { R::SIZE >= 64 && R::SIZE.is_multiple_of(64) } {
            self.convolve_tiled::<R, 64, 8, 7, 8, false>(device, state, &input.0, R::SIZE)
        } else if const { R::SIZE >= 32 && R::SIZE.is_multiple_of(32) } {
            self.convolve_tiled::<R, 32, 8, 7, 4, false>(device, state, &input.0, R::SIZE)
        } else {
            self.convolve_tiled::<R, 8, 1, 1, 8, false>(device, state, &input.0, R::SIZE)
        };
        Small(out)
    }
}

impl<'x, Taps, Channels, R, Chips, W, PlainEnvArg: PlainEnv>
    Module<
        &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
        PlainEnvArg,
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

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut ConvState<Taps, Channels, Chips>,
        input: &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<
    'x,
    'l,
    Taps,
    Channels,
    R,
    Chips,
    W,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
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
        _: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut ConvState<Taps, Channels, Chips>,
        (input, live): (
            &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "CausalConv1d executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "CausalConv1d requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "CausalConv1d requires Quant::Inherit or Quant::Bf16"
            );
        }
        let count = live.extent::<m![R]>().clamp(1, R::SIZE);
        let out = if const {
            R::SIZE >= 64 && R::SIZE.is_multiple_of(64) && SliceGroups::<Channels>::SIZE >= 16
        } {
            self.convolve_tiled::<R, 64, 16, 15, 4, true>(device, state, &input.0, count)
        } else if const { R::SIZE >= 64 && R::SIZE.is_multiple_of(64) } {
            self.convolve_tiled::<R, 64, 8, 7, 8, true>(device, state, &input.0, count)
        } else if const { R::SIZE >= 32 && R::SIZE.is_multiple_of(32) } {
            self.convolve_tiled::<R, 32, 8, 7, 4, true>(device, state, &input.0, count)
        } else {
            self.convolve_tiled::<R, 8, 1, 1, 8, true>(device, state, &input.0, count)
        };
        Small(out)
    }
}

impl<'x, 'l, Taps, Channels, R, Chips, W, PlainEnvArg: PlainEnv>
    Module<
        (
            &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
        PlainEnvArg,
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

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut ConvState<Taps, Channels, Chips>,
        input: (
            &'x Small<HbmTensor<bf16, Chips, m![R, Channels]>>,
            &'l crate::tensor::scalar::Value<Chips>,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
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
