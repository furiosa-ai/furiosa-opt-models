//! Depthwise causal 1D convolution with per-stream ring state over [`Module`].

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::load::Load;
use crate::ops::convolution::windowed::PadMode;
use crate::ops::vector::Zip;
use crate::tensor::live::Small;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;

/// Ring buffer holding the most recent `Taps` input rows (`Taps - 1` active history taps).
pub type ConvState<Taps, Channels, Chips = Chip> = HbmTensor<bf16, Chips, m![Taps, Channels]>;

axes![ConvHist = 3, ConvPair = 2];

#[derive(Clone, Debug)]
struct TileAxis<const TILE: usize>;

impl<const TILE: usize> AxisName for TileAxis<TILE> {
    const NAME: Ident = Ident::new("ConvTile");
    const SIZE: usize = TILE;
}

#[derive(Clone, Debug)]
struct ExtAxis<const TILE: usize>;

impl<const TILE: usize> AxisName for ExtAxis<TILE> {
    const NAME: Ident = Ident::new("ConvExt");
    const SIZE: usize = (TILE + 3).next_multiple_of(12);
}

#[derive(Clone, Debug)]
struct ChunkCount<R, const TILE: usize>(PhantomData<R>);

impl<R: AxisName, const TILE: usize> AxisName for ChunkCount<R, TILE> {
    const NAME: Ident = Ident::new("ConvChunkCount");
    const SIZE: usize = R::SIZE / TILE;
}

type Cl<C> = m![C / (C / 2)];
type Sl<C> = m![C % (C / 2) / 16 # 256];
type B<const TILE: usize> = Symbol<TileAxis<TILE>>;
type Ext<const TILE: usize> = Symbol<ExtAxis<TILE>>;
type Chunks<R, const TILE: usize> = Symbol<ChunkCount<R, TILE>>;
type RowDm<D, C, Chips> = DmTensor<D, Chips, Cl<C>, Sl<C>, m![C % 16]>;
type RowVrf<C, Chips> = VrfTensor<f32, Chips, Cl<C>, Sl<C>, m![C % 16]>;
type BlockDm<D, const TILE: usize, C, Chips> =
    DmTensor<D, Chips, Cl<C>, Sl<C>, m![{ B<TILE> }, C % 16]>;
type BurstDm<const TILE: usize, C, Chips> = DmTensor<
    bf16,
    Chips,
    Cl<C>,
    m![{ B<TILE> } % 8, C % (C / 2) / 128 # 32],
    m![{ B<TILE> } / 8, C % 128],
>;
type HistBurstDm<C, Chips> =
    DmTensor<bf16, Chips, Cl<C>, m![ConvHist # 8, C % (C / 2) / 128 # 32], m![C % 128]>;
type TapBurstDm<Taps, C, Chips> =
    DmTensor<bf16, Chips, Cl<C>, m![Taps # 8, C % (C / 2) / 128 # 32], m![C % 128]>;

const fn can_burst_tile(rows: usize, channels: usize) -> bool {
    channels >= 256
        && channels.is_multiple_of(256)
        && channels <= 8192
        && rows >= 8
        && rows.is_multiple_of(8)
}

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
    fn load_row<Rows: AxisName>(
        device: &mut Device,
        tensor: &HbmTensor<bf16, Chips, m![Rows, Channels]>,
        row: usize,
    ) -> RowDm<bf16, Channels, Chips> {
        tensor
            .view()
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Channels]>(row)
            .to_dm(&mut device.tdma)
    }

    fn store_row<Rows: AxisName>(
        device: &mut Device,
        src: &RowDm<bf16, Channels, Chips>,
        dst: &mut HbmTensor<bf16, Chips, m![Rows, Channels]>,
        row: usize,
    ) {
        src.view().to_hbm_view(
            &mut device.tdma,
            dst.view_mut()
                .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, Channels]>(row),
        );
    }

    fn to_vrf(device: &mut Device, src: &RowDm<bf16, Channels, Chips>) -> RowVrf<Channels, Chips> {
        device
            .sub
            .begin(src.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .to_vrf()
    }

    fn tap_vrf(
        device: &mut Device,
        all_taps: &DmTensor<bf16, Chips, Cl<Channels>, Sl<Channels>, m![Taps, Channels % 16]>,
        tap: usize,
    ) -> RowVrf<Channels, Chips> {
        let row = all_taps
            .view()
            .tile::<m![Taps], 1, m![Taps = 1 # Taps, Channels % 16]>(tap);
        device
            .sub
            .begin(row)
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .to_vrf()
    }

    fn mul_tap_row(
        device: &mut Device,
        src: &RowDm<bf16, Channels, Chips>,
        weight: &RowVrf<Channels, Chips>,
    ) -> RowDm<f32, Channels, Chips> {
        device
            .main
            .begin(src.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight)
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit()
    }

    fn add_f32_row(
        device: &mut Device,
        left: &RowDm<f32, Channels, Chips>,
        right: &RowDm<f32, Channels, Chips>,
    ) -> RowDm<f32, Channels, Chips> {
        let rhs: RowVrf<Channels, Chips> = device
            .sub
            .begin(right.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .to_vrf();
        device
            .main
            .begin(left.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &rhs)
            .vector_widen_concat::<m![Channels % 16 / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit()
    }

    fn cast_bf16_row(
        device: &mut Device,
        src: &RowDm<f32, Channels, Chips>,
    ) -> RowDm<bf16, Channels, Chips> {
        device
            .main
            .begin(src.view())
            .fetch::<m![Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![Channels % 16 / 8], m![Channels % 8]>()
            .cast::<bf16, m![Channels % 8 # 16]>()
            .commit_trim::<m![Channels % 8]>()
            .commit()
    }

    fn mul_tap<const TILE: usize>(
        device: &mut Device,
        ext: &DmTensor<bf16, Chips, Cl<Channels>, Sl<Channels>, m![{ Ext<TILE> }, Channels % 16]>,
        tap: usize,
        weight: &RowVrf<Channels, Chips>,
    ) -> BlockDm<f32, TILE, Channels, Chips> {
        let window = ext.view().tile::<m![{ Ext<TILE> }], TILE, m![
            { Ext<TILE> } = { TILE } # ({ Ext<TILE> }),
            Channels % 16
        ]>(tap);
        // SAFETY: `Ext = (TILE + 3).next_multiple_of(12)`; renaming preserves padded element size.
        let window: DmTensorView<
            '_,
            bf16,
            Chips,
            Cl<Channels>,
            Sl<Channels>,
            m![{ B<TILE> } # ({ Ext<TILE> }), Channels % 16],
        > = unsafe { window.reshape() };
        device
            .main
            .begin(window)
            .fetch::<m![{ B<TILE> }, Channels % 16 / 8], m![Channels % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ B<TILE> }, Channels % 16 / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ B<TILE> }, Channels % 16 / 4], m![Channels % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight)
            .vector_widen_concat::<m![{ B<TILE> }, Channels % 16 / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit()
    }

    fn add_f32<const TILE: usize>(
        device: &mut Device,
        left: &BlockDm<f32, TILE, Channels, Chips>,
        right: &BlockDm<f32, TILE, Channels, Chips>,
    ) -> BlockDm<f32, TILE, Channels, Chips> {
        device
            .main
            .begin_interleaved::<ConvPair, _, _, _, _, _>(left.view(), right.view())
            .fetch::<m![{ B<TILE> }, Channels % 16 / 8, ConvPair], m![Channels % 8]>()
            .collect::<m![{ B<TILE> }, Channels % 16 / 8, ConvPair], m![Channels % 8]>()
            .vector_init()
            .vector_zip::<
                ConvPair,
                m![{ B<TILE> }, Channels % 16 / 8],
                m![{ B<TILE> }, Channels % 16 / 4],
                m![Channels % 4],
            >(FpBinaryOp::AddF)
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit()
    }

    fn cast_bf16<const TILE: usize>(
        device: &mut Device,
        src: &BlockDm<f32, TILE, Channels, Chips>,
    ) -> BlockDm<bf16, TILE, Channels, Chips> {
        device
            .main
            .begin(src.view())
            .fetch::<m![{ B<TILE> }, Channels % 16 / 8], m![Channels % 8]>()
            .collect::<m![{ B<TILE> }, Channels % 16 / 8], m![Channels % 8]>()
            .cast::<bf16, m![Channels % 8 # 16]>()
            .commit_trim::<m![Channels % 8]>()
            .commit()
    }

    fn convolve_rows<R: AxisName>(
        &self,
        device: &mut Device,
        state: &mut ConvState<Taps, Channels, Chips>,
        input: &HbmTensor<bf16, Chips, m![R, Channels]>,
        live_rows: usize,
    ) -> HbmTensor<bf16, Chips, m![R, Channels]> {
        const {
            assert!(Taps::SIZE == 4, "causal conv1d ring expects 4 taps");
            assert!(PadMode::Causal.padding(Taps::SIZE).0 == 3);
            assert!(Channels::SIZE.is_multiple_of(32) && Channels::SIZE <= 8192);
        }
        let weight = self.weight.borrow();
        let w0_dm = Self::load_row(device, weight, 0);
        let w1_dm = Self::load_row(device, weight, 1);
        let w2_dm = Self::load_row(device, weight, 2);
        let w3_dm = Self::load_row(device, weight, 3);
        let w0 = Self::to_vrf(device, &w0_dm);
        let w1 = Self::to_vrf(device, &w1_dm);
        let w2 = Self::to_vrf(device, &w2_dm);
        let w3 = Self::to_vrf(device, &w3_dm);

        let mut output: HbmTensor<bf16, Chips, m![R, Channels]> = HbmTensor::new();

        for row in 0..live_rows {
            let h0 = Self::load_row(device, state, 0);
            let h1 = Self::load_row(device, state, 1);
            let h2 = Self::load_row(device, state, 2);
            let cur = Self::load_row(device, input, row);
            let p0 = Self::mul_tap_row(device, &h0, &w0);
            let p1 = Self::mul_tap_row(device, &h1, &w1);
            let s01 = Self::add_f32_row(device, &p0, &p1);
            let p2 = Self::mul_tap_row(device, &h2, &w2);
            let s012 = Self::add_f32_row(device, &s01, &p2);
            let p3 = Self::mul_tap_row(device, &cur, &w3);
            let sum = Self::add_f32_row(device, &s012, &p3);
            let y = Self::cast_bf16_row(device, &sum);
            Self::store_row(device, &y, &mut output, row);
            Self::store_row(device, &h1, state, 0);
            Self::store_row(device, &h2, state, 1);
            Self::store_row(device, &cur, state, 2);
        }
        if live_rows < R::SIZE {
            let mut zero_row: RowDm<bf16, Channels, Chips> = DmTensor::new();
            zero_row
                .view_mut()
                .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
            let rem = R::SIZE - live_rows;
            for off in 0..rem {
                Self::store_row(device, &zero_row, &mut output, live_rows + off);
            }
        }
        output
    }

    fn convolve_tiled<R: AxisName, const TILE: usize>(
        &self,
        device: &mut Device,
        state: &mut ConvState<Taps, Channels, Chips>,
        input: &HbmTensor<bf16, Chips, m![R, Channels]>,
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
                TILE >= 8
                    && TILE.is_multiple_of(8)
                    && R::SIZE >= TILE
                    && R::SIZE.is_multiple_of(TILE)
            );
        }
        let weight = self.weight.borrow();
        let mut w_burst: TapBurstDm<Taps, Channels, Chips> = DmTensor::new();
        weight
            .view()
            .to_dm_view(&mut device.tdma, w_burst.view_mut());
        let mut w_all: DmTensor<bf16, Chips, Cl<Channels>, Sl<Channels>, m![Taps, Channels % 16]> =
            DmTensor::new();
        w_burst
            .view()
            .to_dm_view(&mut device.tdma, w_all.view_mut());
        let w0 = Self::tap_vrf(device, &w_all, 0);
        let w1 = Self::tap_vrf(device, &w_all, 1);
        let w2 = Self::tap_vrf(device, &w_all, 2);
        let w3 = Self::tap_vrf(device, &w_all, 3);

        let mut hist_burst: HistBurstDm<Channels, Chips> = DmTensor::new();
        // SAFETY: first 3 rows of `[Taps, Channels]` rename to `ConvHist # Taps` preserving padded size.
        unsafe {
            state
                .view()
                .tile::<m![Taps], 3, m![Taps = 3 # Taps, Channels]>(0)
                .reshape::<Chips, m![ConvHist # Taps, Channels]>()
        }
        .to_dm_view(&mut device.tdma, hist_burst.view_mut());
        let mut hist: DmTensor<
            bf16,
            Chips,
            Cl<Channels>,
            Sl<Channels>,
            m![ConvHist, Channels % 16],
        > = DmTensor::new();
        hist_burst
            .view()
            .to_dm_view(&mut device.tdma, hist.view_mut());

        let mut output: HbmTensor<bf16, Chips, m![R, Channels]> = HbmTensor::new();
        let mut ext: DmTensor<
            bf16,
            Chips,
            Cl<Channels>,
            Sl<Channels>,
            m![{ Ext<TILE> }, Channels % 16],
        > = DmTensor::new();

        let run_chunk =
            |device: &mut Device,
             chunk: usize,
             hist: &mut DmTensor<
                bf16,
                Chips,
                Cl<Channels>,
                Sl<Channels>,
                m![ConvHist, Channels % 16],
            >,
             ext: &mut DmTensor<
                bf16,
                Chips,
                Cl<Channels>,
                Sl<Channels>,
                m![{ Ext<TILE> }, Channels % 16],
            >,
             output: &mut HbmTensor<bf16, Chips, m![R, Channels]>| {
                // SAFETY: `ext[0..3]` holds the 3 history rows.
                hist.view().to_dm_view(&mut device.tdma, unsafe {
                    ext.view_mut()
                        .tile::<m![{ Ext<TILE> }], 3, m![
                            { Ext<TILE> } = 3 #{!} ({ Ext<TILE> }),
                            Channels % 16
                        ]>(0)
                        .reshape::<Chips, Cl<Channels>, Sl<Channels>, m![
                            ConvHist #{!} ({ Ext<TILE> }),
                            Channels % 16
                        ]>()
                });

                // Stage HBM reads through 256-byte-per-slice BurstDm to avoid 32B strided HBM stalls.
                let mut in_burst: BurstDm<TILE, Channels, Chips> = DmTensor::new();
                // SAFETY: `R == Chunks * TILE`; chunk `chunk` selects `TILE` unpadded rows.
                unsafe {
                    input
                        .view()
                        .reshape::<Chips, m![{ Chunks<R, TILE> }, { B<TILE> }, Channels]>()
                }
                .tile::<m![{ Chunks<R, TILE> }], 1, m![
                    { Chunks<R, TILE> } = 1 # ({ Chunks<R, TILE> }),
                    { B<TILE> },
                    Channels
                ]>(chunk)
                .to_dm_view(&mut device.tdma, in_burst.view_mut());

                let mut in_dm: BlockDm<bf16, TILE, Channels, Chips> = DmTensor::new();
                in_burst
                    .view()
                    .to_dm_view(&mut device.tdma, in_dm.view_mut());
                // SAFETY: `ext[3..TILE+3]` receives the `TILE` contiguous rows of `in_dm`.
                in_dm.view().to_dm_view(&mut device.tdma, unsafe {
                    ext.view_mut()
                        .tile::<m![{ Ext<TILE> }], TILE, m![
                            { Ext<TILE> } = { TILE } #{!} ({ Ext<TILE> }),
                            Channels % 16
                        ]>(3)
                        .reshape::<Chips, Cl<Channels>, Sl<Channels>, m![
                            { B<TILE> } #{!} ({ Ext<TILE> }),
                            Channels % 16
                        ]>()
                });

                // SAFETY: `ext[TILE..TILE+3]` carries the trailing 3 rows into the next chunk's history.
                unsafe {
                    ext.view()
                        .tile::<m![{ Ext<TILE> }], 3, m![
                            { Ext<TILE> } = 3 # ({ Ext<TILE> }),
                            Channels % 16
                        ]>(TILE)
                        .reshape::<Chips, Cl<Channels>, Sl<Channels>, m![
                            ConvHist # ({ Ext<TILE> }),
                            Channels % 16
                        ]>()
                }
                .to_dm_view(&mut device.tdma, hist.view_mut());

                let p0 = Self::mul_tap::<TILE>(device, ext, 0, &w0);
                let p1 = Self::mul_tap::<TILE>(device, ext, 1, &w1);
                let s01 = Self::add_f32::<TILE>(device, &p0, &p1);
                let p2 = Self::mul_tap::<TILE>(device, ext, 2, &w2);
                let s012 = Self::add_f32::<TILE>(device, &s01, &p2);
                let p3 = Self::mul_tap::<TILE>(device, ext, 3, &w3);
                let sum = Self::add_f32::<TILE>(device, &s012, &p3);
                let y = Self::cast_bf16::<TILE>(device, &sum);

                // Stage HBM stores through 256-byte-per-slice BurstDm to sustain full write bandwidth.
                let mut out_burst: BurstDm<TILE, Channels, Chips> = DmTensor::new();
                y.view().to_dm_view(&mut device.tdma, out_burst.view_mut());
                out_burst.view().to_hbm_view(
                    &mut device.tdma,
                    // SAFETY: `R == Chunks * TILE`; chunk `chunk` writes `TILE` unpadded rows.
                    unsafe {
                        output
                            .view_mut()
                            .reshape::<Chips, m![{ Chunks<R, TILE> }, { B<TILE> }, Channels]>()
                    }
                    .tile::<m![{ Chunks<R, TILE> }], 1, m![
                        { Chunks<R, TILE> } = 1 #{!} ({ Chunks<R, TILE> }),
                        { B<TILE> },
                        Channels
                    ]>(chunk),
                );
            };

        if const { R::SIZE == TILE } {
            run_chunk(device, 0, &mut hist, &mut ext, &mut output);
        } else {
            for chunk in 0..R::SIZE / TILE {
                run_chunk(device, chunk, &mut hist, &mut ext, &mut output);
            }
        }

        hist.view()
            .to_dm_view(&mut device.tdma, hist_burst.view_mut());
        // SAFETY: write back the updated 3 history rows to `state[0..3]` via 256B bursts.
        hist_burst.view().to_hbm_view(&mut device.tdma, unsafe {
            state
                .view_mut()
                .tile::<m![Taps], 3, m![Taps = 3 #{!} Taps, Channels]>(0)
                .reshape::<Chips, m![ConvHist #{!} Taps, Channels]>()
        });
        output
    }

    fn convolve_full<R: AxisName>(
        &self,
        device: &mut Device,
        state: &mut ConvState<Taps, Channels, Chips>,
        input: &HbmTensor<bf16, Chips, m![R, Channels]>,
    ) -> HbmTensor<bf16, Chips, m![R, Channels]> {
        if const { can_burst_tile(R::SIZE, Channels::SIZE) && R::SIZE.is_multiple_of(256) } {
            self.convolve_tiled::<R, 256>(device, state, input)
        } else if const { can_burst_tile(R::SIZE, Channels::SIZE) && R::SIZE.is_multiple_of(64) } {
            self.convolve_tiled::<R, 64>(device, state, input)
        } else if const { can_burst_tile(R::SIZE, Channels::SIZE) && R::SIZE.is_multiple_of(32) } {
            self.convolve_tiled::<R, 32>(device, state, input)
        } else if const { can_burst_tile(R::SIZE, Channels::SIZE) } {
            self.convolve_tiled::<R, 8>(device, state, input)
        } else {
            self.convolve_rows(device, state, input, R::SIZE)
        }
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
        self.convolve_full(device, state, input)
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
        self.convolve_rows(device, state, input, count)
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
        Small(self.convolve_full(device, state, &input.0))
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
        Small(self.convolve_rows(device, state, &input.0, count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    axes![Taps = 4, Ch = 256, Rows8 = 8, Rows256 = 256];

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

            for r in 0..Rows8::SIZE {
                let cur: Vec<f32> = (0..Ch::SIZE).map(|c| x_vals[r * Ch::SIZE + c]).collect();
                for c in 0..Ch::SIZE {
                    let w0 = bf16::from_f32(w_vals[c]).to_f32();
                    let w1 = bf16::from_f32(w_vals[Ch::SIZE + c]).to_f32();
                    let w2 = bf16::from_f32(w_vals[2 * Ch::SIZE + c]).to_f32();
                    let w3 = bf16::from_f32(w_vals[3 * Ch::SIZE + c]).to_f32();
                    let expected = bf16::from_f32(
                        hist[0][c] * w0 + hist[1][c] * w1 + hist[2][c] * w2 + cur[c] * w3,
                    )
                    .to_f32();
                    let got = out[r * Ch::SIZE + c].to_f32();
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
            Taps::SIZE * ChBlock::SIZE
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
                    bf16::from_f32(
                        ((step * 64 + r + 1) as f32) * 0.0625 + (c % 8) as f32 * 0.03125,
                    )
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

            for r in 0..Rows64::SIZE {
                let cur: Vec<f32> = (0..ChBlock::SIZE)
                    .map(|c| x_vals[r * ChBlock::SIZE + c])
                    .collect();
                for c in 0..ChBlock::SIZE {
                    let w0 = bf16::from_f32(w_vals[c]).to_f32();
                    let w1 = bf16::from_f32(w_vals[ChBlock::SIZE + c]).to_f32();
                    let w2 = bf16::from_f32(w_vals[2 * ChBlock::SIZE + c]).to_f32();
                    let w3 = bf16::from_f32(w_vals[3 * ChBlock::SIZE + c]).to_f32();
                    let expected = bf16::from_f32(
                        hist[0][c] * w0 + hist[1][c] * w1 + hist[2][c] * w2 + cur[c] * w3,
                    )
                    .to_f32();
                    let got = out[r * ChBlock::SIZE + c].to_f32();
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
    }
}
