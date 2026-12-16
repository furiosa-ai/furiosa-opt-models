//! Spatial shards and the static TDMA address lists for the 832 x 480 decoder.

use super::super::Chips;
use super::{Channels, Frame};
use crate::load::{Context, Load, LoadError};
use crate::ops::collective::Pieces;
use crate::tensor::{axis::Rows, parallel::Shard};
use furiosa_opt_std::prelude::*;
use std::{marker::PhantomData, mem::size_of};

pub(super) const CHIP_COUNT: usize = Chips::SIZE;
pub const LATENT_HEIGHT: usize = 60;
pub const LATENT_WIDTH: usize = 104;
pub const HEIGHT: usize = LATENT_HEIGHT * 8;
pub const WIDTH: usize = LATENT_WIDTH * 8;

pub(super) type Tile = Rows<256>;
#[derive(Clone, Debug)]
pub(super) struct Blocks<R>(PhantomData<R>);

impl<R: AxisName> AxisName for Blocks<R> {
    const NAME: Ident = Ident::new("VideoBlocks");
    const SIZE: usize = R::SIZE / Tile::SIZE;
}

pub(super) type Batch<R> = Symbol<Blocks<R>>;
pub(super) type TileRead<R> = m![{ Batch<R> } = 1 # ({ Batch<R> }), Tile];
pub(super) type TileWrite<R> = m![{ Batch<R> } = 1 #{!} ({ Batch<R> }), Tile];
pub(super) type Joined<R> = Pieces<R, CHIP_COUNT>;

/// One contiguous horizontal band per chip. A final whole tile is reserved for zero padding.
#[derive(Clone, Debug)]
pub struct Band<const H: usize, const W: usize>;

/// A decoder resolution divided into four horizontal bands.
pub trait Geometry: AxisName + Sized {
    const HEIGHT: usize;
    const WIDTH: usize;
    const LIVE: usize = Self::HEIGHT * Self::WIDTH / CHIP_COUNT;

    fn capture<C: Channels>(device: &mut Device, input: &Frame<Self, C>, dest: &mut Apron<Self, C>);
}

impl<const H: usize, const W: usize> AxisName for Band<H, W> {
    const NAME: Ident = Ident::new("VideoBand");
    const SIZE: usize = (H * W / CHIP_COUNT).div_ceil(Tile::SIZE) * Tile::SIZE + Tile::SIZE;
}

// The TDMA tile primitive needs literal lengths for both the band and a scanline.
macro_rules! band {
    ($name:ident, $height:expr, $width:expr) => {
        pub(super) type $name = Band<$height, $width>;
        impl Geometry for $name {
            const HEIGHT: usize = $height;
            const WIDTH: usize = $width;

            fn capture<C: Channels>(
                device: &mut Device,
                input: &Frame<Self, C>,
                dest: &mut Apron<Self, C>,
            ) {
                dest.capture_band::<{ Self::LIVE }, { Self::WIDTH }>(device, input)
            }
        }
    };
}

band!(Latent, LATENT_HEIGHT, LATENT_WIDTH);
band!(Up1, 120, 208);
band!(Up2, 240, 416);
band!(Output, HEIGHT, WIDTH);

axes![SpatialTaps = 9];

#[derive(Clone, Debug)]
struct Edge<R>(PhantomData<R>);

impl<R: Geometry> AxisName for Edge<R> {
    const NAME: Ident = Ident::new("VideoEdge");
    const SIZE: usize = R::WIDTH;
}

#[derive(Clone, Debug)]
struct BandPixels<R>(PhantomData<R>);

impl<R: Geometry> AxisName for BandPixels<R> {
    const NAME: Ident = Ident::new("LiveBand");
    const SIZE: usize = R::LIVE;
}

#[derive(Clone, Debug)]
struct ApronRows<R>(PhantomData<R>);

impl<R: Geometry> ApronRows<R> {
    const BAND_LINES: usize = R::HEIGHT / CHIP_COUNT;
    const EDGE_BANK: usize = CHIP_COUNT * R::WIDTH;
    const ZERO_LINE: usize = Self::BAND_LINES + 2 * CHIP_COUNT;
    const ZERO: usize = Self::ZERO_LINE * R::WIDTH;
}

impl<R: Geometry> AxisName for ApronRows<R> {
    const NAME: Ident = Ident::new("VideoApron");
    const SIZE: usize = Self::ZERO + R::WIDTH;
}

type Scanline<R> = Symbol<Edge<R>>;
type Interior<R> = Symbol<BandPixels<R>>;
type ApronAxis<R> = Symbol<ApronRows<R>>;
type Lines<R> = m![{ ApronAxis<R> } / ({ Scanline<R> })];
type ZeroLine<R, C> =
    DmTensor<bf16, Chips, m![1 # 2], m![{ Scanline<R> } / 8 # 256], m![{ Scanline<R> } % 8, C]>;

/// Each chip keeps its live band, a bank of the first scanline of every chip, a
/// bank of the last scanlines, and a zero scanline. Only the edge banks cross chips.
#[derive(DeviceSend)]
pub struct Apron<R: Geometry, C: Channels> {
    rows: Frame<ApronRows<R>, C>,
}

impl<R: Geometry, C: Channels> Apron<R, C> {
    const ROW_BYTES: usize = C::SIZE * size_of::<bf16>();

    pub(super) fn alloc(device: &Device) -> Result<Self, furiosa_opt_std::Error> {
        Ok(Self {
            rows: HbmBuffer::alloc_shared(device, ApronRows::<R>::SIZE * Self::ROW_BYTES)?
                .try_into()?,
        })
    }

    pub(super) fn clear(&mut self, device: &mut Device) {
        let zero = Self::zero_line(device);
        for line in 0..Lines::<R>::SIZE {
            self.clear_line(device, &zero, line);
        }
    }

    fn capture_band<const N: usize, const W: usize>(
        &mut self,
        device: &mut Device,
        input: &Frame<R, C>,
    ) {
        // SAFETY: each view names the contiguous live band at the start of its allocation.
        // Relabelling the selected rows keeps each view's physical padding and byte order.
        let interior = unsafe {
            input
                .view()
                .tile::<m![R], N, m![R = ({ Interior<R> }) # R, C]>(0)
                .reshape::<Chips, m![{ Interior<R> } # R, C]>()
        };
        let destination = unsafe {
            self.rows
                .view_mut()
                .tile::<ApronAxis<R>, N, m![
                    { ApronAxis<R> } = ({ Interior<R> }) #{!} ({ ApronAxis<R> }), C
                ]>(0)
                .reshape::<Chips, m![{ Interior<R> } #{!} ({ ApronAxis<R> }), C]>()
        };
        interior.to_hbm_view(&mut device.tdma, destination);

        let first_bank = ApronRows::<R>::BAND_LINES;
        self.exchange_edge::<W>(device, input, 0, first_bank);
        self.exchange_edge::<W>(device, input, R::LIVE - R::WIDTH, first_bank + CHIP_COUNT);
        let zero = Self::zero_line(device);
        self.clear_line(device, &zero, ApronRows::<R>::ZERO_LINE);
    }

    fn exchange_edge<const W: usize>(
        &mut self,
        device: &mut Device,
        input: &Frame<R, C>,
        from: usize,
        to: usize,
    ) {
        // SAFETY: the selected contiguous scanline retains its per-chip window and row order.
        let edge = unsafe {
            input
                .view()
                .tile::<m![R], W, m![R = ({ Scanline<R> }) # R, C]>(from)
                .reshape::<Chips, m![{ Scanline<R> } # R, C]>()
        };
        // SAFETY: the bank contains one scanline per source chip in chip order. Preserve
        // the destination's full physical line stride and change only its logical axes.
        let bank = unsafe {
            self.rows
                .view_mut()
                .tile::<Lines<R>, CHIP_COUNT, m![
                    { Lines<R> } = { CHIP_COUNT } #{!} ({ Lines<R> }),
                    { ApronAxis<R> } % ({ Scanline<R> }), C
                ]>(to)
                .reshape::<Broadcast<CHIP_COUNT>, m![
                    { Symbol<Shard<CHIP_COUNT>> } #{!} ({ Lines<R> }), { Scanline<R> }, C
                ]>()
        };
        edge.to_hbm_view(&mut device.tdma, bank);
    }

    fn zero_line(device: &mut Device) -> ZeroLine<R, C> {
        let mut zero = ZeroLine::<R, C>::new();
        zero.view_mut()
            .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
        zero
    }

    fn clear_line(&mut self, device: &mut Device, zero: &ZeroLine<R, C>, line: usize) {
        // SAFETY: the selected destination contains one contiguous scanline, relabelled
        // with the zero buffer's row axis and with the original writable padding.
        let destination = unsafe {
            self.rows
                .view_mut()
                .tile::<Lines<R>, 1, m![
                    { Lines<R> } = 1 #{!} ({ Lines<R> }),
                    { ApronAxis<R> } % ({ Scanline<R> }), C
                ]>(line)
                .reshape::<Chips, m![1 #{!} ({ Lines<R> }), { Scanline<R> }, C]>()
        };
        zero.view().to_hbm_view(&mut device.tdma, destination);
    }

    /// All nine taps for this temporal plane, stored in checkpoint tap order per pixel.
    pub(super) fn read(&self, device: &mut Device, offsets: &PatchOffsets) -> PlanePixels<C> {
        self.rows
            .gather::<m![{ ApronAxis<R> }], m![C]>()
            .by_byte_offsets::<m![Tile, SpatialTaps]>(offsets)
            .to_dm(&mut device.tdma)
    }
}

type OffsetLayout<R> = m![{ Batch<R> }, Tile, SpatialTaps];
pub(super) type PatchOffsets = HbmTensor<i32, Chips, m![Tile, SpatialTaps]>;
pub(super) type PlanePixels<C> = DmTensor<bf16, Chips, m![1 # 2], m![Tile], m![SpatialTaps, C]>;

#[derive(DeviceSend)]
pub(super) struct Neighborhood<R: Geometry, S: Geometry, C: Channels> {
    offsets: HbmTensor<i32, Chips, OffsetLayout<R>>,
    source: PhantomData<(S, C)>,
}

impl<R: Geometry, S: Geometry, C: Channels> Neighborhood<R, S, C> {
    pub(super) fn load(cx: &mut Context<'_>, spatial_scale: usize) -> Result<Self, LoadError> {
        assert!(matches!(spatial_scale, 1 | 2));
        assert_eq!(R::HEIGHT, spatial_scale * S::HEIGHT);
        assert_eq!(R::WIDTH, spatial_scale * S::WIDTH);
        assert_eq!(R::HEIGHT % CHIP_COUNT, 0);
        assert_eq!(S::HEIGHT % CHIP_COUNT, 0);

        let mut offsets = Vec::with_capacity(CHIP_COUNT * R::SIZE * SpatialTaps::SIZE);
        for chip in 0..CHIP_COUNT {
            for row in 0..R::SIZE {
                let pixel = chip * R::LIVE + row;
                for tap in 0..SpatialTaps::SIZE {
                    let h = (pixel / R::WIDTH + tap / 3) as isize - 1;
                    let w = (pixel % R::WIDTH + tap % 3) as isize - 1;
                    let address = if row < R::LIVE
                        && (0..R::HEIGHT as isize).contains(&h)
                        && (0..R::WIDTH as isize).contains(&w)
                    {
                        let source =
                            (h as usize / spatial_scale) * S::WIDTH + w as usize / spatial_scale;
                        let (band, local) = (source / S::LIVE, source % S::LIVE);
                        match band.cmp(&chip) {
                            std::cmp::Ordering::Equal => local,
                            std::cmp::Ordering::Less => {
                                assert_eq!(band + 1, chip);
                                assert!(local >= S::LIVE - S::WIDTH);
                                S::LIVE
                                    + ApronRows::<S>::EDGE_BANK
                                    + band * S::WIDTH
                                    + local % S::WIDTH
                            }
                            std::cmp::Ordering::Greater => {
                                assert_eq!(band, chip + 1);
                                assert!(local < S::WIDTH);
                                S::LIVE + band * S::WIDTH + local
                            }
                        }
                    } else {
                        ApronRows::<S>::ZERO
                    };
                    offsets.push(
                        i32::try_from(address * Apron::<S, C>::ROW_BYTES).expect("fixed geometry"),
                    );
                }
            }
        }
        Ok(Self {
            offsets: Load::load(
                cx,
                HostTensor::<i32, m![{ Chips }, { OffsetLayout<R> }]>::from_vec(offsets),
            )?,
            source: PhantomData,
        })
    }

    /// One contiguous offset list per output tile, reused by every temporal plane.
    pub(super) fn offsets(&self, block: usize) -> PatchOffsets {
        // SAFETY: the selected tile is contiguous and read-only. The loaded table remains live.
        unsafe {
            self.offsets
                .view()
                .tile::<Batch<R>, 1, m![
                    { Batch<R> } = 1 # ({ Batch<R> }), Tile, SpatialTaps
                ]>(block)
                .alias()
        }
    }
}

pub(super) type Pixels<C, D = bf16> = DmTensor<D, Chips, m![1 # 2], m![Tile], m![C]>;

/// Read one local tile with one pixel per slice.
pub(super) fn pixels<R: AxisName, C: AxisName, D: MaterializableScalar>(
    device: &mut Device,
    frame: &Frame<R, C, D>,
    block: usize,
) -> Pixels<C, D> {
    // SAFETY: the blocks partition consecutive rows without changing their addresses.
    unsafe { frame.view().reshape::<Chips, m![{ Batch<R> }, Tile, C]>() }
        .tile::<Batch<R>, 1, m![{ TileRead<R> }, C]>(block)
        .to_dm(&mut device.tdma)
}

pub(super) fn zero_pixels<C: AxisName>(device: &mut Device) -> Pixels<C> {
    let mut zero = Pixels::<C>::new();
    zero.view_mut()
        .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
    zero
}

pub(super) fn clear<R: Geometry, C: AxisName>(device: &mut Device, frame: &mut Frame<R, C>) {
    let zero = zero_pixels::<C>(device);
    for block in 0..R::SIZE / Tile::SIZE {
        zero.view()
            .to_hbm_view(&mut device.tdma, tile_mut(frame, block));
    }
}

/// Borrow one writable tile from a contiguous local band.
pub(super) fn tile_mut<R: AxisName, C: AxisName>(
    frame: &mut Frame<R, C>,
    block: usize,
) -> HbmTensorViewMut<'_, bf16, Chips, m![{ TileWrite<R> }, C]> {
    // SAFETY: the blocks partition the band's rows in order.
    let rows = unsafe {
        frame
            .view_mut()
            .reshape::<Chips, m![{ Batch<R> }, Tile, C]>()
    };
    rows.tile::<Batch<R>, 1, m![{ TileWrite<R> }, C]>(block)
}
