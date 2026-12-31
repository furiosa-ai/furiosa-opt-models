//! Time-major stereo signals: HBM frames with padding rows and the row blocks slices compute.
//!
//! - A frame holds `LEAD` padding rows, a span of rows and `LEAD` more. The span holds the live
//!   samples, rounded up to whole blocks. A row is one sample's channels, so a shift by whole rows
//!   keeps every transfer 8-byte aligned, which device reads require.
//! - A span splits into equal blocks of a multiple of eight rows, one block a slice; each stereo
//!   channel takes one cluster.
//! - A window is the span of rows that starts at an offset into the frame: the input of one tap.
//! - Only the `LEAD` rows on each side of the live samples are padding; a consumer reads no further
//!   for a live output, and rows of the span past the live samples hold whatever their producer
//!   computed.
//! - A span carries its rows, block and live samples as constants, so its window length is a
//!   constant parameter of the device program rather than an expression over one; a model names
//!   each span it computes, and how its spans relate (`Doubled`).

use crate::primitives::contramap::Fill;
use crate::primitives::{Transport, contramap};
use crate::tensor::{Chip, dm, prelude::*, view};

use core::marker::PhantomData;

axes![Stereo = 2, Phase = 2];

/// Padding rows before the live samples, and after them.
pub const LEAD: usize = 32;

/// `ROWS` rows in blocks of `BLOCK`, one block a slice, the first `LIVE` of them samples.
#[derive(Clone, Debug)]
pub struct Span<const ROWS: usize, const BLOCK: usize, const LIVE: usize>;

impl<const ROWS: usize, const BLOCK: usize, const LIVE: usize> AxisName
    for Span<ROWS, BLOCK, LIVE>
{
    const NAME: Ident = Ident::new("Span");
    const SIZE: usize = {
        assert!(
            BLOCK.is_multiple_of(8)
                && ROWS.is_multiple_of(BLOCK)
                && ROWS / BLOCK <= 256
                && LIVE <= ROWS
        );
        ROWS
    };
}

impl<const ROWS: usize, const BLOCK: usize, const LIVE: usize> Span<ROWS, BLOCK, LIVE> {
    /// Live samples of the span; the rows after them are padding.
    pub const SAMPLES: usize = LIVE;
}

/// A span the device programs window.
pub(crate) trait Extent: AxisName + Sized {
    /// Rows a slice holds.
    const BLOCK: usize;
    /// Live samples of the span; the rows after them are padding.
    const SAMPLES: usize;

    /// The span starting `offset` rows into each stereo channel's frame.
    #[inline(always)]
    fn window<D: MaterializableScalar, C: AxisName, X: M>(
        frames: &Frames<D, C, Self, X>,
        offset: usize,
    ) -> HbmTensorView<'_, D, X, Windowed<C, Self>> {
        Self::within(frames.view(), offset)
    }

    /// The span of rows starting `offset` rows into each stereo channel of `rows`.
    fn within<D: MaterializableScalar, Rows: AxisName, C: AxisName, X: M>(
        rows: HbmTensorView<'_, D, X, m![Stereo, Rows, C]>,
        offset: usize,
    ) -> HbmTensorView<'_, D, X, m![Stereo, { Symbol<Self> } # Rows, C]>;

    /// The span after each stereo channel's leading padding, to write.
    fn interior<D: MaterializableScalar, C: AxisName, X: M>(
        frames: &mut Frames<D, C, Self, X>,
    ) -> HbmTensorViewMut<'_, D, X, Written<C, Self>>;

    /// The span of rows starting `offset` rows into the frame, one block a slice.
    #[inline(always)]
    fn read<D: MaterializableScalar, C: AxisName, X: M>(
        device: &mut Device,
        frames: &Frames<D, C, Self, X>,
        offset: usize,
    ) -> Blocked<D, C, Self, X> {
        contramap::<Blocked<D, C, Self, X>, { Transport::Tdma }, (), _>(
            device,
            Self::window(frames, offset),
        )
    }

    /// Writes a frame's span; its padding rows stay as they are.
    #[inline(always)]
    fn store<D: MaterializableScalar, C: AxisName, X: M>(
        device: &mut Device,
        rows: &Blocked<D, C, Self, X>,
        frames: &mut Frames<D, C, Self, X>,
    ) {
        contramap::<_, { Transport::Tdma }, (), _>(device, (rows.view(), Self::interior(frames)));
    }

    /// Row `row` of each stereo channel.
    #[inline(always)]
    fn edge<D: MaterializableScalar, C: AxisName, X: M>(
        frames: &Frames<D, C, Self, X>,
        row: usize,
    ) -> HbmTensorView<'_, D, X, m![Stereo, 1 # ({ FrameRows<Self> }), C]> {
        view::tile::<m![{ FrameRows<Self> }], 1, m![Stereo, 1 # ({ FrameRows<Self> }), C], _>(
            frames.view(),
            row,
        )
    }

    /// The `LEAD` rows of each stereo channel from row `start` on.
    #[inline(always)]
    fn padding<D: MaterializableScalar, C: AxisName, X: M>(
        frames: &mut Frames<D, C, Self, X>,
        start: usize,
    ) -> HbmTensorViewMut<'_, D, X, m![Stereo, PadAxis #{!} ({ FrameRows<Self> }), C]> {
        let rows = view::tile::<
            m![{ FrameRows<Self> }],
            LEAD,
            m![ Stereo, { FrameRows<Self> } = { LEAD } #{!} ({ FrameRows<Self> }), C ],
            _,
        >(frames.view_mut(), start);
        view::relabel(rows)
    }
}

/// Transposed convolution stride factor from one span to another.
pub struct Factor<const N: usize>;

/// Anti-aliased doubling that keeps each slice's block count.
pub struct Doubled;

/// A span that scales by `By` into another [`Extent`].
pub(crate) trait Scaled<By>: Extent {
    type Output: Extent;
}

/// Every row of a frame.
#[derive(Debug)]
pub struct FrameAxis<S>(PhantomData<S>);

impl<S> Clone for FrameAxis<S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for FrameAxis<S> {}

impl<S: AxisName> AxisName for FrameAxis<S> {
    const NAME: Ident = Ident::new("Frame");
    const SIZE: usize = LEAD + S::SIZE + LEAD;
}

/// The rows of one slice's block.
#[derive(Clone, Debug)]
pub struct BlockAxis<S>(PhantomData<S>);

impl<S: Extent> AxisName for BlockAxis<S> {
    const NAME: Ident = Ident::new("Block");
    const SIZE: usize = S::BLOCK;
}

/// The rows of a padding.
#[derive(Clone, Debug)]
pub struct PadAxis;

impl AxisName for PadAxis {
    const NAME: Ident = Ident::new("Pad");
    const SIZE: usize = LEAD;
}

pub type FrameRows<S> = Symbol<FrameAxis<S>>;
pub type Block<S> = Symbol<BlockAxis<S>>;

/// A stereo signal in HBM, `LEAD` padding rows on each side of its span.
pub type Frames<D, C, S, X = Chip> = HbmTensor<D, X, m![Stereo, { FrameRows<S> }, C]>;

/// A frame's window: the span's rows inside the frame's extent.
pub type Windowed<C, S> = m![Stereo, { Symbol<S> } # ({ FrameRows<S> }), C];

/// The span of a frame to write.
pub type Written<C, S> = m![Stereo, { Symbol<S> } #{!} ({ FrameRows<S> }), C];

/// Slices of a cluster: one block of a span each.
pub type Blocks<S> = m![{ Symbol<S> } / ({ Block<S> }) # 256];

/// A row of a slice's block.
pub type Row<S> = m![{ Symbol<S> } % ({ Block<S> })];

/// Eight-row groups of a slice's block, named apart from the span's own digits so a banded
/// convolution's contraction reduces over the window rows alone.
#[derive(Clone, Debug)]
pub struct Groups<S>(PhantomData<S>);

impl<S: Extent> AxisName for Groups<S> {
    const NAME: Ident = Ident::new("Groups");
    const SIZE: usize = S::BLOCK / 8;
}

/// A span of rows on the slices, one block a slice and one stereo channel a cluster.
pub type Blocked<D, C, S, X = Chip> = DmTensor<D, X, m![Stereo], Blocks<S>, m![{ Row<S> }, C]>;

/// Up-sampled rows of a block: two phases for each input row.
pub type Upsampled<D, C, S, X = Chip> =
    DmTensor<D, X, m![Stereo], Blocks<S>, m![{ Row<S> }, Phase, C]>;

/// `LEAD` padding rows of each stereo channel, as one value for every row.
type PadRows<D, C, X> = DmTensor<D, X, m![1 # 2], m![1 # 256], m![Stereo, PadAxis, C]>;

/// What the padding rows of a frame hold, for the consumer of the frame.
pub(crate) trait Pads {
    /// Writes the `LEAD` rows on each side of the `samples` live samples.
    fn fill<D: MaterializableScalar, C: AxisName, S: Extent, X: M>(
        device: &mut Device,
        frames: &mut Frames<D, C, S, X>,
        samples: usize,
    );
}

/// Zeros, for a convolution.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Zero;

impl Pads for Zero {
    fn fill<D: MaterializableScalar, C: AxisName, S: Extent, X: M>(
        device: &mut Device,
        frames: &mut Frames<D, C, S, X>,
        samples: usize,
    ) {
        let zeros = contramap::<PadRows<D, C, X>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            Fill::<0>,
        );
        contramap::<_, { Transport::Tdma }, (), _>(device, (zeros.view(), S::padding(frames, 0)));
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (zeros.view(), S::padding(frames, LEAD + samples)),
        );
    }
}

/// The edge sample repeated, for a resampling filter.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Edge;

impl Pads for Edge {
    fn fill<D: MaterializableScalar, C: AxisName, S: Extent, X: M>(
        device: &mut Device,
        frames: &mut Frames<D, C, S, X>,
        samples: usize,
    ) {
        let first = contramap::<
            DmTensor<D, X, m![1 # 2], m![1 # 256], m![Stereo, C]>,
            { Transport::Tdma },
            (),
            _,
        >(device, S::edge(frames, LEAD));
        let last = contramap::<
            DmTensor<D, X, m![1 # 2], m![1 # 256], m![Stereo, C]>,
            { Transport::Tdma },
            (),
            _,
        >(device, S::edge(frames, LEAD + samples - 1));
        let mut head: PadRows<D, C, X> = dm();
        contramap::<_, { Transport::Tdma }, (), _>(device, (first.view(), head.view_mut()));
        let mut tail: PadRows<D, C, X> = dm();
        contramap::<_, { Transport::Tdma }, (), _>(device, (last.view(), tail.view_mut()));
        contramap::<_, { Transport::Tdma }, (), _>(device, (head.view(), S::padding(frames, 0)));
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (tail.view(), S::padding(frames, LEAD + samples)),
        );
    }
}

impl<const ROWS: usize, const BLOCK: usize, const LIVE: usize> Extent for Span<ROWS, BLOCK, LIVE> {
    const BLOCK: usize = BLOCK;
    const SAMPLES: usize = LIVE;

    fn within<D: MaterializableScalar, Rows: AxisName, C: AxisName, X: M>(
        rows: HbmTensorView<'_, D, X, m![Stereo, Rows, C]>,
        offset: usize,
    ) -> HbmTensorView<'_, D, X, m![Stereo, { Symbol<Self> } # Rows, C]> {
        view::relabel(view::tile::<
            m![Rows],
            ROWS,
            m![Stereo, Rows = { ROWS } # Rows, C],
            _,
        >(rows, offset))
    }

    fn interior<D: MaterializableScalar, C: AxisName, X: M>(
        frames: &mut Frames<D, C, Self, X>,
    ) -> HbmTensorViewMut<'_, D, X, Written<C, Self>> {
        let window = view::tile::<
            m![{ FrameRows<Self> }],
            ROWS,
            m![ Stereo, { FrameRows<Self> } = { ROWS } #{!} ({ FrameRows<Self> }), C ],
            _,
        >(frames.view_mut(), LEAD);
        view::relabel(window)
    }
}
