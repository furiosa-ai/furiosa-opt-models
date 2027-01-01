//! Rows stored into HBM: whole from their projection feature slices, or by index into slots.

use crate::functional::embedding::Scatter;
use crate::functional::linear::argmax::Selected;
use crate::functional::normalization::{Chunk, RowMajor, Spread};
pub use crate::functional::shape::Run;
use crate::primitives::contramap::SwitchConfig;
use crate::primitives::order::Packets;
use crate::primitives::{Entry, Keyed, Map, Transport, contramap, flat_map, map};
use crate::tensor::cache::{Block, Blocks, KeyValue, Layer, LayerPool};
use crate::tensor::layout::{Lanes, RowGroups as Layout, Tile};
use crate::tensor::{Chip, alloc, dm, hbm, live, live::Live, prelude::*, view};
use std::marker::PhantomData;
use std::ops::Range;

const KV_SCATTER_DM_LIMIT: usize = 32 * 1024;

pub(crate) type HiddenRows<Chips, Width, Rows> = HbmTensor<bf16, Chips, RowMajor<Width, Rows>>;

/// The feature slices whose features one stored slice holds: sixteen, or the greatest smaller power
/// of two that divides the feature slices.
#[derive(Clone, Debug)]
pub(crate) struct Joined<Width>(PhantomData<Width>);

impl<Width: AxisName> AxisName for Joined<Width> {
    const NAME: Ident = Ident::new("Joined");
    const SIZE: usize = {
        let slices = Width::SIZE / <Chunk<Width> as AxisName>::SIZE;
        let mut joined = 16;
        while !slices.is_multiple_of(joined) {
            joined /= 2;
        }
        joined
    };
}

/// The features of every row one stored slice holds: those of [`Joined`] feature slices.
#[derive(Clone, Debug)]
pub(crate) struct Span<Width>(PhantomData<Width>);

impl<Width: AxisName> AxisName for Span<Width> {
    const NAME: Ident = Ident::new("Span");
    const SIZE: usize = Joined::<Width>::SIZE * <Chunk<Width> as AxisName>::SIZE;
}

pub(crate) type Spanned<Width> = Symbol<Span<Width>>;

/// Rows in the slices a store transfers whole: each slice holds a span of every row.
pub(crate) type Stored<Chips, Width, Rows> = DmTensor<
    bf16,
    Chips,
    m![2],
    m![
        Width / ({ Spanned<Width> }) # (256 / ({ Symbol<Joined<Width>> })),
        1 # ({ Symbol<Joined<Width>> })
    ],
    m![Rows, Width % ({ Spanned<Width> })],
>;

/// The slots of an envelope's rows and its live rows: rows `0..rows.rows()` write their slots,
/// and a later row's entry is never read.
pub type Slots<'s, R, Chips = Chip> = (&'s HbmTensor<i32, Chips, m![R]>, Live<(), R>);

/// A store's `T` rows in DM, `P` a slice: each cluster copies and scatters its own four heads, so
/// no scatter reads the other cluster's copy.
type Token<Chips, T, const P: usize, Heads, Head> = DmTensor<
    bf16,
    Chips,
    m![Heads / 4],
    m![Heads % 4, T / { P } # 64],
    m![T % { P }, KeyValue, Head],
>;

/// Rows of a store, longest first: each store is the longest that the remaining live rows
/// fill, and the rows past the last full store write a packet, then a row, at a time.
const LENGTHS: [usize; 3] = [512, 128, 32];

/// Rows of a packet: the eight lanes of an index packet.
const PACKET: usize = 8;

#[derive(Clone, Debug)]
struct KvPerSlice<Rows, Heads>(PhantomData<(Rows, Heads)>);

impl<Rows: AxisName, Heads: AxisName> AxisName for KvPerSlice<Rows, Heads> {
    const NAME: Ident = Ident::new("KvPerSlice");
    const SIZE: usize = Rows::SIZE.div_ceil(256 / Heads::SIZE);
}

type KvRows<Chips, R, Heads, Head> = HbmTensor<bf16, Chips, m![R, Heads, Head]>;
type KvToken<Chips, T, Heads, Head> = DmTensor<
    bf16,
    Chips,
    m![1 # 2],
    m![Heads, T / ({ Symbol<KvPerSlice<T, Heads>> }) # (256 / Heads)],
    m![T % ({ Symbol<KvPerSlice<T, Heads>> }), KeyValue, Head],
>;

/// The rows of `input` stored contiguously in HBM.
impl<Width: AxisName, Rows: AxisName, Chips: M + 'static> Scatter for &Spread<Width, Rows, Chips> {
    type Output = HiddenRows<Chips, Width, Rows>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let input = self;
        let mut output = hbm();
        let rows = Span::<Width>::gather(device, input);
        contramap::<_, { Transport::Tdma }, (), _>(device, (rows.view(), output.view_mut()));
        output
    }
}

/// Only the live rows: every row in one transfer when all are live, else each whole packet in
/// one, then each row of a partial last packet alone; a later row of the output is left unwritten.
impl<Width: AxisName, Rows: AxisName, Chips: M + 'static> Scatter
    for (
        (&Spread<Width, Rows, Chips>, Live<(), Rows>),
        &mut HiddenRows<Chips, Width, Rows>,
    )
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        let ((input, live), output) = self;
        let rows = Span::<Width>::gather(device, input);
        live.cover::<Lanes<Rows>, _>(
            &mut (device, output),
            (
                |(device, output)| {
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (rows.view(), output.view_mut()),
                    );
                },
                |(device, output), packet| {
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            view::tile::<
                                Layout<Rows>::Groups,
                                1,
                                Layout<Rows>::Elements<m![Width % ({ Spanned<Width> })]>,
                                _,
                            >(rows.view(), packet),
                            view::tile::<
                                Layout<Rows>::Groups,
                                1,
                                Layout<Rows>::GroupMut<m![Width]>,
                                _,
                            >(output.view_mut(), packet),
                        ),
                    );
                },
                |(device, output), row| {
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            view::tile::<
                                m![Rows],
                                1,
                                m![Rows = 1 # Rows, Width % ({ Spanned<Width> })],
                                _,
                            >(rows.view(), row),
                            view::tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, Width], _>(
                                output.view_mut(),
                                row,
                            ),
                        ),
                    );
                },
            ),
        );
    }
}

/// An HBM tensor into storage its caller owns, element for element.
impl<D: MaterializableScalar, Chips: M, E: M> Scatter
    for (&HbmTensor<D, Chips, E>, &mut HbmTensor<D, Chips, E>)
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        let (input, output) = self;
        contramap::<_, { Transport::Tdma }, (), _>(device, (input.view(), output.view_mut()));
    }
}

/// Copy a checked initialized prefix into equal-capacity storage, leaving its suffix untouched.
impl<D: MaterializableScalar, R: AxisName, W: AxisName, C: M, B: AxisName> Scatter
    for (
        &Live<&HbmTensor<D, C, m![R, W]>, R, B>,
        &mut HbmTensor<D, C, m![R, W]>,
    )
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        let (input, output) = self;
        for index in 0..input.blocks() {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    view::tile::<m![R / B], 1, m![R / B = 1 # (R / B), R % B, W], _>(
                        input.value().view(),
                        index,
                    ),
                    view::tile::<m![R / B], 1, m![R / B = 1 #{!} (R / B), R % B, W], _>(
                        output.view_mut(),
                        index,
                    ),
                ),
            );
        }
    }
}

/// Tile `at` of an envelope's rows, `N` rows a tile, into storage its caller owns.
impl<D: MaterializableScalar, R: AxisName, S: AxisName, const N: usize, Chips: M + 'static> Scatter
    for (
        &HbmTensor<D, Chips, m![{ Symbol<Tile<R, N>> }, S]>,
        (&mut HbmTensor<D, Chips, m![R, S]>, usize),
    )
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        let (tile, (rows, at)) = self;
        type T<R, const N: usize> = Symbol<Tile<R, N>>;
        let tile =
            view::relabel::<HbmTensorView<_, Chips, m![R % ({ T<R, N> }), S]>, _>(tile.view());
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                tile,
                view::tile::<
                    m![R / ({ T<R, N> })],
                    1,
                    m![ R / ({ T<R, N> }) = 1 #{!} (R / ({ T<R, N> })), R % ({ T<R, N> }), S ],
                    _,
                >(rows.view_mut(), at),
            ),
        );
    }
}

/// Each row's token.
impl<R: AxisName, Chips: M + 'static> Scatter for &Selected<R, Chips> {
    type Output = HbmTensor<i32, Chips, m![R]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let tokens = self;
        contramap::<HbmTensor<i32, Chips, m![R]>, { Transport::Tdma }, (), _>(device, tokens)
    }
}

/// Tile `at` of a launch's tokens, `R` rows a tile, where its rows sit among the launch's.
impl<R: AxisName, Capacity: AxisName, Chips: M + 'static> Scatter
    for (
        &Selected<R, Chips>,
        (&mut HbmTensor<i32, Chips, m![Capacity]>, usize),
    )
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        let (tokens, (launch, at)) = self;
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                tokens.view(),
                view::tile::<
                    m![Capacity / R],
                    1,
                    m![ Capacity / R = 1 #{!} (Capacity / R), Capacity % R ],
                    _,
                >(launch.view_mut(), at),
            ),
        );
    }
}

/// Rows whose tokens each head's slices hold whole: each row's interleaved key and value is written
/// in the slot its byte offset names, so one call writes any number of rows as one-row calls would.
impl<
    R: M,
    Heads: AxisName,
    Head: AxisName,
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Spread: M,
> Scatter
    for (
        &mut Blocks<Heads, Head, Block, D, Chips>,
        &HbmTensor<i32, Chips, R>,
        &DmTensor<D, Chips, Cluster, m![Heads, { Spread }], m![{ R }, KeyValue, Head]>,
    )
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        let (layer, slot, token) = self;
        flat_map::<HbmTensor<_, _, _>, Keyed<m![Block], m![Heads, { Spread }, KeyValue, Head]>, _>(
            device,
            (&mut layer.tokens, slot, token.view()),
        );
    }
}

/// The live rows' interleaved keys and values written in the slots their byte offsets name, all in
/// one transfer when every row is live, else a packet at a time; no other slot changes.
impl<
    R: AxisName,
    Heads: AxisName,
    Head: AxisName,
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Spread: M,
> Scatter
    for (
        &mut Blocks<Heads, Head, Block, D, Chips>,
        Slots<'_, R, Chips>,
        &DmTensor<D, Chips, Cluster, m![Heads, { Spread }], m![R, KeyValue, Head]>,
    )
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        let (layer, (slot, rows), token) = self;
        type Payload<Heads, Spread, Head> = m![Heads, { Spread }, KeyValue, Head];
        rows.cover::<Lanes<R>, _>(
            &mut (device, layer),
            (
                |(device, layer)| {
                    flat_map::<HbmTensor<_, _, _>, Keyed<m![Block], Payload<Heads, Spread, Head>>, _>(
                        device,
                        (&mut layer.tokens, slot, token.view()),
                    );
                },
                |(device, layer), packet| {
                    // A scatter takes its offsets as a whole tensor.
                    let mut index: HbmTensor<i32, Chips, m![{ Layout<R>::Lanes }]> =
                        hbm();
                    contramap::<_, { Transport::Tdma }, (), _>(device, (view::tile::<Layout<R>::Groups, 1, m![{ Layout<R>::Selected }, { Layout<R>::Lanes }], _>(slot.view(), packet), index.view_mut()));
                    flat_map::<HbmTensor<_, _, _>, Keyed<m![Block], Payload<Heads, Spread, Head>>, _>(
                    device,
                    (
                        &mut layer.tokens,
                        &index,
                        view::tile::<Layout<R>::Groups, 1, Layout<R>::Elements<m![KeyValue, Head]>, _>(token
                            .view(), packet),
                    ),
                );
                },
                |(device, layer), row| {
                    let mut index: HbmTensor<i32, Chips, m![1]> = hbm();
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            view::tile::<m![R], 1, m![R = 1 # R], _>(slot.view(), row),
                            index.view_mut(),
                        ),
                    );
                    flat_map::<HbmTensor<_, _, _>, Keyed<m![Block], Payload<Heads, Spread, Head>>, _>(
                        device,
                        (
                            &mut layer.tokens,
                            &index,
                            view::tile::<m![R], 1, m![R = 1 # R, KeyValue, Head], _>(token
                                .view(), row),
                        ),
                    );
                },
            ),
        );
    }
}

/// Only the live rows write, each into its slot: stores of each of `LENGTHS`, longest
/// first, while the live rows fill one, then the rest a packet, then a row, at a time.
impl<Reach: AxisName, Heads: AxisName, Head: AxisName, R: AxisName, Chips: M + 'static> Scatter
    for (
        Layer<&mut Blocks<Heads, Head, Block, bf16, Chips>>,
        &HbmTensor<i32, Chips, m![Reach]>,
        Live<(), R>,
        (
            &KvRows<Chips, Reach, Heads, Head>,
            &KvRows<Chips, Reach, Heads, Head>,
        ),
    )
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        let (mut pool, slots, live, rows) = self;
        const LONG: usize = LENGTHS[0];
        const MEDIUM: usize = LENGTHS[1];
        const SHORT: usize = LENGTHS[2];
        const {
            assert!(
                LONG.is_multiple_of(MEDIUM)
                    && MEDIUM.is_multiple_of(SHORT)
                    && SHORT.is_multiple_of(PACKET)
            );
        };
        let (start, live) = (live.start(), live.rows());
        for tile in 0..live / LONG {
            live::Rows::<LONG>::store::<{ LONG.div_ceil(64) }, _, _, _, _>(
                device,
                &mut pool,
                slots,
                rows,
                start + tile * LONG,
            );
        }
        let first = start + live / LONG * LONG;
        for tile in 0..live % LONG / MEDIUM {
            live::Rows::<MEDIUM>::store::<{ MEDIUM.div_ceil(64) }, _, _, _, _>(
                device,
                &mut pool,
                slots,
                rows,
                first + tile * MEDIUM,
            );
        }
        let first = start + live / MEDIUM * MEDIUM;
        for tile in 0..live % MEDIUM / SHORT {
            live::Rows::<SHORT>::store::<{ SHORT.div_ceil(64) }, _, _, _, _>(
                device,
                &mut pool,
                slots,
                rows,
                first + tile * SHORT,
            );
        }
        let first = start + live / SHORT * SHORT;
        for packet in 0..live % SHORT / PACKET {
            live::Rows::<PACKET>::store::<{ PACKET.div_ceil(64) }, _, _, _, _>(
                device,
                &mut pool,
                slots,
                rows,
                first + packet * PACKET,
            );
        }
        let first = start + live / PACKET * PACKET;
        for row in 0..live % PACKET {
            live::Rows::<1>::store::<1, _, _, _, _>(device, &mut pool, slots, rows, first + row);
        }
    }
}

/// `rows` written over the `N` rows of `stream` from row `at`.
impl<W: AxisName, R: AxisName, const N: usize, Chips: M> Scatter
    for (
        HbmTensor<f32, Chips, m![R, W]>,
        &HbmTensor<f32, Chips, m![{ Symbol<Run<N>> }, W]>,
        usize,
    )
{
    type Output = HbmTensor<f32, Chips, m![R, W]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (mut stream, rows, at) = self;
        type L<const N: usize> = Symbol<Run<N>>;
        let target = view::tile::<m![R], N, m![R = ({ L<N> }) #{!} R, W], _>(stream.view_mut(), at);
        let target = view::relabel::<HbmTensorViewMut<_, Chips, m![{ L<N> } #{!} R, W]>, _>(target);
        let rows: &HbmTensor<f32, Chips, m![{ L<N> }, W]> = rows;
        contramap::<_, { Transport::Tdma }, (), _>(device, (rows.view(), target));
        stream
    }
}

/// The first `count` rows' keys and values written in the slots their byte offsets name.
impl<R: AxisName, Heads: AxisName, Head: AxisName, Chips: M + 'static> Scatter
    for (
        &mut Blocks<Heads, Head, Block, bf16, Chips>,
        &HbmTensor<i32, Chips, m![R]>,
        usize,
        (
            &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
        ),
    )
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        let (layer, slots, count, rows) = self;
        const {
            assert!(
                Heads::SIZE > 0 && 256_usize.is_multiple_of(Heads::SIZE),
                "Blocks KV Scatter requires Heads to divide 256"
            );
            assert!(
                R::SIZE > 0 && Head::SIZE > 0,
                "Blocks KV Scatter requires positive R and Head"
            );
        }
        let live = if count > R::SIZE { R::SIZE } else { count };
        let base = live::Rows::<256>::level::<0, R, Heads, Head>(device, 0, live, |d, row| {
            live::Rows::<256>::write(d, layer, slots, rows, row);
        });
        let base = live::Rows::<64>::level::<256, R, Heads, Head>(device, base, live, |d, row| {
            live::Rows::<64>::write(d, layer, slots, rows, row);
        });
        let base = live::Rows::<16>::level::<64, R, Heads, Head>(device, base, live, |d, row| {
            live::Rows::<16>::write(d, layer, slots, rows, row);
        });
        let base = live::Rows::<4>::level::<16, R, Heads, Head>(device, base, live, |d, row| {
            live::Rows::<4>::write(d, layer, slots, rows, row);
        });
        let _ = live::Rows::<1>::level::<4, R, Heads, Head>(device, base, live, |d, row| {
            live::Rows::<1>::write(d, layer, slots, rows, row);
        });
    }
}

/// Writes the live rows `.1` of layer `.0`.
impl<'a, R: AxisName, SlotsCap: AxisName, Heads: AxisName, Head: AxisName, Chips: M + 'static>
    Scatter
    for (
        LayerPool<'a, Heads, Head, f8e4m3, Chips>,
        &HbmTensor<i32, Chips, m![SlotsCap]>,
        (
            &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
        ),
        (usize, Range<usize>),
    )
{
    type Output = LayerPool<'a, Heads, Head, f8e4m3, Chips>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (mut pool, slots, rows, (layer, live)) = self;
        const {
            assert!(
                Heads::SIZE > 0 && 256_usize.is_multiple_of(Heads::SIZE),
                "Blocks KV Scatter requires Heads to divide 256"
            );
            assert!(
                R::SIZE > 0 && SlotsCap::SIZE >= R::SIZE && Head::SIZE > 0,
                "Blocks KV Scatter requires positive R <= SlotsCap and Head"
            );
        }
        let (start, live) = (live.start, live.end.min(R::SIZE));
        let base = live::Rows::<256>::level::<0, R, Heads, Head>(device, start, live, |d, row| {
            live::Rows::<256>::encode(d, &mut pool, layer, slots, rows, row);
        });
        let base = live::Rows::<64>::level::<256, R, Heads, Head>(device, base, live, |d, row| {
            live::Rows::<64>::encode(d, &mut pool, layer, slots, rows, row);
        });
        let base = live::Rows::<16>::level::<64, R, Heads, Head>(device, base, live, |d, row| {
            live::Rows::<16>::encode(d, &mut pool, layer, slots, rows, row);
        });
        let base = live::Rows::<4>::level::<16, R, Heads, Head>(device, base, live, |d, row| {
            live::Rows::<4>::encode(d, &mut pool, layer, slots, rows, row);
        });
        let _ = live::Rows::<1>::level::<4, R, Heads, Head>(device, base, live, |d, row| {
            live::Rows::<1>::encode(d, &mut pool, layer, slots, rows, row);
        });
        pool
    }
}

/// Writes the 256 rows of tile `.1` of layer `.0`, all of them live.
impl<'a, R: AxisName, SlotsCap: AxisName, Heads: AxisName, Head: AxisName, Chips: M + 'static>
    Scatter
    for (
        LayerPool<'a, Heads, Head, f8e4m3, Chips>,
        &HbmTensor<i32, Chips, m![SlotsCap]>,
        (
            &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
            &HbmTensor<bf16, Chips, m![R, Heads, Head]>,
        ),
        (usize, usize),
    )
{
    type Output = LayerPool<'a, Heads, Head, f8e4m3, Chips>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (mut pool, slots, rows, (layer, tile)) = self;
        live::Rows::<256>::encode(device, &mut pool, layer, slots, rows, tile * 256);
        pool
    }
}

/// A store's rows, `N` of them in turn.
impl<const N: usize> live::Rows<N> {
    /// Copies the `N` rows from `row` and writes each to its slot in `pool`, `P` of them a slice.
    fn store<
        'a,
        const P: usize,
        Reach: AxisName,
        Heads: AxisName,
        Head: AxisName,
        Chips: M + 'static,
    >(
        device: &mut Device,
        pool: &mut Layer<&mut Blocks<Heads, Head, Block, bf16, Chips>>,
        slots: &HbmTensor<i32, Chips, m![Reach]>,
        (key, value): (
            &'a KvRows<Chips, Reach, Heads, Head>,
            &'a KvRows<Chips, Reach, Heads, Head>,
        ),
        row: usize,
    ) {
        type T<const N: usize> = Symbol<live::Rows<N>>;
        const { assert!(P == N.div_ceil(64)) };
        let mut token = alloc::<Token<Chips, Self, P, Heads, Head>>();
        let window = |tensor: &'a KvRows<Chips, Reach, Heads, Head>| {
            view::relabel::<HbmTensorView<_, Chips, m![{ T<N> } # Reach, Heads, Head]>, _>(
                view::tile::<m![Reach], N, m![Reach = { N } # Reach, Heads, Head], _>(
                    tensor.view(),
                    row,
                ),
            )
        };
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                window(key),
                view::tile::<m![KeyValue], 1, m![{ T<N> } % { P }, KeyValue = 1 #{!} 2, Head], _>(
                    token.view_mut(),
                    0,
                ),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                window(value),
                view::tile::<m![KeyValue], 1, m![{ T<N> } % { P }, KeyValue = 1 #{!} 2, Head], _>(
                    token.view_mut(),
                    1,
                ),
            ),
        );
        let destination =
            view::alias_tile::<m![Reach], N, m![1], m![{ T<N> }], _, _, _>(slots, row);
        // The host reserves a distinct slot for every live row, past the committed history.
        flat_map::<HbmTensor<_, _, _>, Keyed<m![Block], m![KeyValue, Heads, Head]>, _>(
            device,
            (
                Entry::from_layer_mut(Layer {
                    blocks: &mut *pool.blocks,
                    entry: pool.entry,
                }),
                &*destination,
                token.view(),
            ),
        );
    }

    /// Whether a slice holds its share of `N` rows.
    const fn fits<Heads: AxisName, Head: AxisName>() -> bool {
        N.div_ceil(256 / Heads::SIZE) * 4 * Head::SIZE <= KV_SCATTER_DM_LIMIT
    }

    /// Writes the `N` rows from `row` to the slots their offsets name.
    #[inline(always)]
    fn write<R: AxisName, Heads: AxisName, Head: AxisName, Chips: M + 'static>(
        device: &mut Device,
        layer: &mut Blocks<Heads, Head, Block, bf16, Chips>,
        slots: &HbmTensor<i32, Chips, m![R]>,
        (keys, values): (
            &KvRows<Chips, R, Heads, Head>,
            &KvRows<Chips, R, Heads, Head>,
        ),
        row: usize,
    ) {
        type T<const N: usize> = Symbol<live::Rows<N>>;
        type RowsPerSlice<const N: usize, Heads> = Symbol<KvPerSlice<live::Rows<N>, Heads>>;
        let mut token: KvToken<Chips, Self, Heads, Head> = dm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::relabel::<HbmTensorView<_, Chips, m![{ T<N> } # R, Heads, Head]>, _>(
                    view::tile::<m![R], N, m![R = { N } # R, Heads, Head], _>(keys.view(), row),
                ),
                view::tile::<
                    m![KeyValue],
                    1,
                    m![{ T<N> } % ({ RowsPerSlice<N, Heads> }), KeyValue = 1 #{!} 2, Head],
                    _,
                >(token.view_mut(), 0),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::relabel::<HbmTensorView<_, Chips, m![{ T<N> } # R, Heads, Head]>, _>(
                    view::tile::<m![R], N, m![R = { N } # R, Heads, Head], _>(values.view(), row),
                ),
                view::tile::<
                    m![KeyValue],
                    1,
                    m![{ T<N> } % ({ RowsPerSlice<N, Heads> }), KeyValue = 1 #{!} 2, Head],
                    _,
                >(token.view_mut(), 1),
            ),
        );
        let destination = view::alias_tile::<m![R], N, m![1], m![{ T<N> }], _, _, _>(slots, row);
        flat_map::<HbmTensor<_, _, _>, Keyed<m![Block], m![KeyValue, Heads, Head]>, _>(
            device,
            (&mut layer.tokens, &*destination, token.view()),
        );
    }

    /// [`Self::write`] in layer `layer` of `pool`, the rows rounded to E4M3 codes on their way.
    #[inline(always)]
    fn encode<
        SlotsCap: AxisName,
        R: AxisName,
        Heads: AxisName,
        Head: AxisName,
        Chips: M + 'static,
    >(
        device: &mut Device,
        pool: &mut LayerPool<'_, Heads, Head, f8e4m3, Chips>,
        layer: usize,
        slots: &HbmTensor<i32, Chips, m![SlotsCap]>,
        (keys, values): (
            &KvRows<Chips, R, Heads, Head>,
            &KvRows<Chips, R, Heads, Head>,
        ),
        row: usize,
    ) {
        const {
            assert!(N <= 256);
            assert!(SlotsCap::SIZE >= R::SIZE);
            assert!(Head::SIZE > 0 && Head::SIZE.is_multiple_of(16));
        };
        type T<const N: usize> = Symbol<live::Rows<N>>;
        // A slice holds one row, whose heads are one run of the cache.
        let mut token: DmTensor<
            bf16,
            Chips,
            m![1 # 2],
            m![{ T<N> } # 256],
            m![KeyValue, Heads, Head],
        > = dm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::relabel::<HbmTensorView<_, Chips, m![{ T<N> } # R, Heads, Head]>, _>(
                    view::tile::<m![R], N, m![R = { N } # R, Heads, Head], _>(keys.view(), row),
                ),
                view::tile::<m![KeyValue], 1, m![KeyValue = 1 #{!} 2, Heads, Head], _>(
                    token.view_mut(),
                    0,
                ),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::relabel::<HbmTensorView<_, Chips, m![{ T<N> } # R, Heads, Head]>, _>(
                    view::tile::<m![R], N, m![R = { N } # R, Heads, Head], _>(values.view(), row),
                ),
                view::tile::<m![KeyValue], 1, m![KeyValue = 1 #{!} 2, Heads, Head], _>(
                    token.view_mut(),
                    1,
                ),
            ),
        );
        let cast = map(
            &mut *device,
            Map::<
                DmTensor<f8e4m3, Chips, m![1 # 2], m![{ T<N> } # 256], m![KeyValue, Heads, Head]>,
                Packets<
                    m![KeyValue, Heads, Head / 8],
                    m![Head % 8],
                    m![Head % 8],
                    m![KeyValue, Heads, Head / 16],
                    m![Head % 16],
                >,
            >::cast(),
            token.view(),
        );
        let destination =
            view::alias_tile::<m![SlotsCap], N, m![1], m![{ T<N> }], _, _, _>(slots, row);
        flat_map::<HbmTensor<_, _, _>, Keyed<m![Block], m![KeyValue, Heads, Head]>, _>(
            device,
            (
                Entry::from_layer_mut(Layer {
                    blocks: &mut *pool.blocks,
                    entry: layer * pool.stride,
                }),
                &*destination,
                cast.view(),
            ),
        );
    }

    /// The live rows from `base` in tiles of `N`, after those of `LARGER`; where the rest starts.
    #[inline(always)]
    fn level<const LARGER: usize, R: AxisName, Heads: AxisName, Head: AxisName>(
        device: &mut Device,
        base: usize,
        live: usize,
        mut emit: impl FnMut(&mut Device, usize),
    ) -> usize {
        if const { R::SIZE >= N && Self::fits::<Heads, Head>() } {
            let max_tiles = const {
                if LARGER > 0 && R::SIZE >= LARGER && live::Rows::<LARGER>::fits::<Heads, Head>() {
                    LARGER / N - 1
                } else {
                    R::SIZE / N
                }
            };
            for tile in 0..max_tiles {
                if base + (tile + 1) * N <= live {
                    emit(device, base + tile * N);
                }
            }
            base + ((live - base) / N) * N
        } else {
            base
        }
    }
}

impl<Width: AxisName> Span<Width> {
    /// The rows of `input` in the slices a store transfers whole.
    #[inline(always)]
    fn gather<Rows: AxisName, Chips: M + 'static>(
        device: &mut Device,
        input: &Spread<Width, Rows, Chips>,
    ) -> Stored<Chips, Width, Rows> {
        type Slice<Width> = Symbol<Chunk<Width>>;
        type Order<Time, Fetched, Width> =
            Packets<Time, m![Width % 16], m![Width % 16], Fetched, m![Width % 16]>;
        type Whole<Rows, Width> =
            Order<m![Rows, Width % ({ Spanned<Width> }) / 16], m![Rows], Width>;
        // The switch delivers the other slices' packets innermost.
        type Parts<Rows, Width> = Order<
            m![
                Rows,
                Width % ({ Slice<Width> }) / 16,
                Width % ({ Spanned<Width> }) / ({ Slice<Width> })
            ],
            m![Rows, Width % ({ Slice<Width> }) / 16],
            Width,
        >;
        let route = SwitchConfig::Broadcast1 {
            slice1: Joined::<Width>::SIZE,
            slice0: 1,
        };
        if const { <Chunk<Width> as AxisName>::SIZE == 16 } {
            return contramap::<
                Stored<Chips, Width, Rows>,
                { Transport::Switch(Tu::Main) },
                Whole<Rows, Width>,
                _,
            >(device, (input.view(), route));
        }
        contramap::<
            Stored<Chips, Width, Rows>,
            { Transport::Switch(Tu::Main) },
            Parts<Rows, Width>,
            _,
        >(device, (input.view(), route))
    }
}

impl<R: AxisName> Live<(), R> {
    /// Runs `every` when all rows are live, else `whole` for each whole tile of `T` rows and `row` for
    /// each live row outside one.
    #[inline(always)]
    fn cover<T: AxisName, D>(
        self,
        context: &mut D,
        (every, mut whole, mut row): (
            impl FnOnce(&mut D),
            impl FnMut(&mut D, usize),
            impl FnMut(&mut D, usize),
        ),
    ) {
        if self.rows() == R::SIZE {
            every(context);
        } else {
            let first = (T::SIZE - self.start() % T::SIZE) % T::SIZE;
            let first = first.min(self.rows());
            for lane in 0..first {
                row(context, self.start() + lane);
            }
            let tiles = (self.rows() - first) / T::SIZE;
            for tile in 0..tiles {
                whole(context, (self.start() + first) / T::SIZE + tile);
            }
            for lane in 0..(self.rows() - first) % T::SIZE {
                row(context, self.start() + first + tiles * T::SIZE + lane);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::attention::Heads;
    use crate::functional::attention::geometry::Hidden;
    use crate::functional::attention::tests::{Blocks, Head, KvHeads};
    use crate::functional::embedding::scatter;
    use crate::functional::normalization::tests::random;
    use crate::tensor::layout::{Eight, Single, Sixteen};
    use crate::tensor::{dm, hbm, live, live::tests::count, scalar::Index};
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    type Width = Hidden<1024>;

    /// Token slots of the pools the write tests fill.
    const TOKENS: usize = 4096;

    type Capacity = live::Rows<1024>;
    type Reach = live::Rows<2048>;
    type Projected = HbmTensor<bf16, Chip, m![Reach, KvHeads, Head]>;

    #[device(chip = 1)]
    fn store_live<R: AxisName>(
        device: &mut Device,
        rows: &Index,
        input: &HbmTensor<bf16, Chip, m![R, Width]>,
    ) -> HiddenRows<Chip, Width, R> {
        let input = contramap::<Spread<Width, R>, { Transport::Tdma }, (), _>(device, input);
        let mut out = hbm();
        scatter(device, ((&input, Live::<(), R>::read(rows)), &mut out));
        out
    }

    /// A store of `live` of `R` rows writes each live row as it is and leaves every later row of
    /// its output as it was.
    async fn stores_only_live_rows<R: AxisName>(device: &mut Device, live: usize) {
        let values = random(R::SIZE * Width::SIZE, 0x5851_f42d_4c95_7f2d);
        let input = HostTensor::<bf16, m![R, Width]>::from_vec(values.clone())
            .to_hbm::<Chip, m![R, Width]>(&mut device.pdma)
            .await
            .unwrap();
        let canary = bf16::from_f32(3.0);
        let mut output =
            HostTensor::<bf16, m![R, Width]>::from_vec(vec![canary; R::SIZE * Width::SIZE])
                .to_hbm::<Chip, m![R, Width]>(&mut device.pdma)
                .await
                .unwrap();
        let rows = count(live).to_hbm(&mut device.pdma).await.unwrap();
        launch(store_live, (&mut *device, &rows, &input))
            .output(&mut output)
            .await
            .unwrap();
        let output = output
            .to_host::<m![R, Width]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (at, got) in output.iter().enumerate() {
            let row = at / Width::SIZE;
            let want = if row < live { values[at] } else { canary };
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{live} of {} rows live: row {row} column {}",
                R::SIZE,
                at % Width::SIZE
            );
        }
    }

    /// Only live rows are stored, at no row, one, a partial and a whole first packet, a partial
    /// second packet, and one short of and at a whole 64-row envelope.
    #[tokio::test(flavor = "current_thread")]
    async fn stores_only_live_rows_at_every_count() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        for live in [0, 1, 7, 8] {
            stores_only_live_rows::<Eight>(&mut device, live).await;
        }
        stores_only_live_rows::<Sixteen>(&mut device, 9).await;
        for live in [63, 64] {
            stores_only_live_rows::<live::Rows<64>>(&mut device, live).await;
        }
    }

    #[device(chip = 1)]
    fn write_rows<R: AxisName>(
        device: &mut Device,
        blocks: &mut Blocks,
        slot: &HbmTensor<i32, Chip, m![R]>,
        rows: &Index,
        token: &HbmTensor<bf16, Chip, m![KvHeads, R, KeyValue, Head]>,
    ) {
        let token = contramap::<
            DmTensor<bf16, Chip, m![1 # 2], m![KvHeads, 1 # 32], m![R, KeyValue, Head]>,
            { Transport::Tdma },
            (),
            _,
        >(device, token);
        scatter(device, (blocks, (slot, Live::<(), R>::read(rows)), &token));
    }

    #[device(chip = 1)]
    fn write_lanes<R: AxisName>(
        device: &mut Device,
        blocks: &mut Blocks,
        slot: &HbmTensor<i32, Chip, m![R]>,
        rows: &Index,
        key: &HbmTensor<bf16, Chip, m![R, KvHeads, Head]>,
        value: &HbmTensor<bf16, Chip, m![R, KvHeads, Head]>,
    ) {
        let key =
            contramap::<Heads<R, KvHeads, Single, Head>, { Transport::Tdma }, (), _>(device, key);
        let value =
            contramap::<Heads<R, KvHeads, Single, Head>, { Transport::Tdma }, (), _>(device, value);
        let mut token: DmTensor<
            bf16,
            Chip,
            m![1 # 2],
            m![KvHeads, 1 # (256 / KvHeads)],
            m![R, KeyValue, Head],
        > = dm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                key.view(),
                view::tile::<m![KeyValue], 1, m![R, KeyValue = 1 #{!} 2, Head], _>(
                    token.view_mut(),
                    0,
                ),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                value.view(),
                view::tile::<m![KeyValue], 1, m![R, KeyValue = 1 #{!} 2, Head], _>(
                    token.view_mut(),
                    1,
                ),
            ),
        );
        scatter(device, (blocks, (slot, Live::<(), R>::read(rows)), &token));
    }

    #[device(chip = 1)]
    fn write_row(
        device: &mut Device,
        blocks: &mut Blocks,
        slot: &HbmTensor<i32, Chip, m![1]>,
        key: &HbmTensor<bf16, Chip, m![KvHeads, Head]>,
        value: &HbmTensor<bf16, Chip, m![KvHeads, Head]>,
    ) {
        type Slices = m![KvHeads, 1 # (256 / KvHeads)];
        let mut token: DmTensor<bf16, Chip, m![1 # 2], Slices, m![1, KeyValue, Head]> = dm();
        let key = contramap::<
            DmTensor<bf16, Chip, m![1 # 2], Slices, m![Head]>,
            { Transport::Tdma },
            (),
            _,
        >(device, key);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                key.view(),
                view::tile::<m![KeyValue], 1, m![1, KeyValue = 1 #{!} 2, Head], _>(
                    token.view_mut(),
                    0,
                ),
            ),
        );
        let value = contramap::<
            DmTensor<bf16, Chip, m![1 # 2], Slices, m![Head]>,
            { Transport::Tdma },
            (),
            _,
        >(device, value);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                value.view(),
                view::tile::<m![KeyValue], 1, m![1, KeyValue = 1 #{!} 2, Head], _>(
                    token.view_mut(),
                    1,
                ),
            ),
        );
        scatter(device, (blocks, slot, &token));
    }

    /// One call over an envelope of `R` rows, `live` of them live, leaves the pool one-row calls
    /// leave for its live rows, with its rows held whole by each head or spread over lanes. Each
    /// padding row's entry names a writable slot of its own, and that slot keeps its value.
    async fn writes_only_live_rows<R: AxisName>(device: &mut Device, live: usize) {
        let width = KeyValue::SIZE * KvHeads::SIZE * Head::SIZE;
        let values = random(R::SIZE * width, 0x3c6e_f372_fe94_f82b);
        let token = |row: usize, kv: usize, head: usize, channel: usize| {
            values[((row * KeyValue::SIZE + kv) * KvHeads::SIZE + head) * Head::SIZE + channel]
        };
        let slots: Vec<usize> = (0..R::SIZE)
            .map(|row| {
                if row < live {
                    (3 * row + 1) * Block::SIZE + row % Block::SIZE
                } else {
                    TOKENS - R::SIZE + row
                }
            })
            .collect();
        let offset = |slot: usize| slot as i32 * <Blocks>::ROW_BYTES as i32;
        let canary = || vec![bf16::from_f32(3.0); TOKENS * width];

        let mut sequential = Blocks::from_rows(device, canary()).await;
        for (row, &slot) in slots.iter().enumerate().take(live) {
            let half = |kv: usize| {
                HostTensor::<bf16, m![KvHeads, Head]>::from_vec(
                    (0..KvHeads::SIZE * Head::SIZE)
                        .map(|at| token(row, kv, at / Head::SIZE, at % Head::SIZE)),
                )
            };
            let key = half(0).to_hbm(&mut device.pdma).await.unwrap();
            let value = half(1).to_hbm(&mut device.pdma).await.unwrap();
            let slot = HostTensor::<i32, m![1]>::from_vec([offset(slot)])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            launch(
                write_row,
                (&mut *device, &mut sequential, &slot, &key, &value),
            )
            .await
            .unwrap();
        }

        let slot = HostTensor::<i32, m![R]>::from_vec(slots.iter().map(|&slot| offset(slot)))
            .to_hbm::<Chip, m![R]>(&mut device.pdma)
            .await
            .unwrap();
        let rows = count(live).to_hbm(&mut device.pdma).await.unwrap();
        let mut whole = Blocks::from_rows(device, canary()).await;
        let tokens = HostTensor::<bf16, m![KvHeads, R, KeyValue, Head]>::from_vec(
            (0..width * R::SIZE).map(|at| {
                let channel = at % Head::SIZE;
                let kv = at / Head::SIZE % KeyValue::SIZE;
                let row = at / (Head::SIZE * KeyValue::SIZE) % R::SIZE;
                token(
                    row,
                    kv,
                    at / (Head::SIZE * KeyValue::SIZE * R::SIZE),
                    channel,
                )
            }),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        launch(
            write_rows,
            (&mut *device, &mut whole, &slot, &rows, &tokens),
        )
        .await
        .unwrap();
        let mut lanes = Blocks::from_rows(device, canary()).await;
        let half = |kv: usize| {
            HostTensor::<bf16, m![R, KvHeads, Head]>::from_vec(
                (0..R::SIZE * KvHeads::SIZE * Head::SIZE).map(|at| {
                    let head = at / Head::SIZE % KvHeads::SIZE;
                    token(at / (Head::SIZE * KvHeads::SIZE), kv, head, at % Head::SIZE)
                }),
            )
        };
        let key = half(0).to_hbm(&mut device.pdma).await.unwrap();
        let value = half(1).to_hbm(&mut device.pdma).await.unwrap();
        launch(
            write_lanes,
            (&mut *device, &mut lanes, &slot, &rows, &key, &value),
        )
        .await
        .unwrap();

        let blocks = 0..TOKENS / Block::SIZE;
        let sequential = sequential.read(device, blocks.clone()).await.unwrap();
        for (form, pool) in [("whole", whole), ("lanes", lanes)] {
            let pool = pool.read(device, blocks.clone()).await.unwrap();
            for slot in 0..TOKENS {
                let range = slot * width..(slot + 1) * width;
                assert!(
                    pool[range.clone()]
                        .iter()
                        .zip(&sequential[range])
                        .all(|(got, want)| got.to_bits() == want.to_bits()),
                    "{form}, {live} of {} rows live: slot {slot} differs",
                    R::SIZE
                );
            }
        }
    }

    /// Only live rows write, at no row, one, a partial and a whole first packet, a partial second
    /// packet, and one short of and at a whole 64-row envelope.
    #[tokio::test(flavor = "current_thread")]
    async fn writes_only_live_rows_at_every_count() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        for live in [0, 1, 7, 8] {
            writes_only_live_rows::<Eight>(&mut device, live).await;
        }
        writes_only_live_rows::<Sixteen>(&mut device, 9).await;
        for live in [63, 64] {
            writes_only_live_rows::<live::Rows<64>>(&mut device, live).await;
        }
    }

    #[device(chip = 1)]
    fn write_projected(
        device: &mut Device,
        blocks: &mut Blocks,
        slot: &HbmTensor<i32, Chip, m![Reach]>,
        (live, first): (&Index, &Index),
        (key, value): (&Projected, &Projected),
    ) {
        let live = Live::<(), Capacity>::read(live);
        let rows = live.subrange(first.extent::<m![Capacity]>(), live.rows());
        scatter(
            device,
            (Layer { blocks, entry: 0 }, slot, rows, (key, value)),
        );
    }

    /// Each live row of HBM keys and values from the first live row writes its slot, and no other
    /// slot changes, though every row names a slot of its own. The live rows start at no row and
    /// mid-store, end mid-store and on a 512-row edge, and leave after their longest stores every
    /// kind of remainder: none, rows, a packet and rows, and 32-row and 128-row stores.
    #[tokio::test(flavor = "current_thread")]
    async fn writes_each_live_projected_row_to_its_slot() {
        const TOKENS: usize = 2 * Reach::SIZE;
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(write_projected.topology());
        let width = KeyValue::SIZE * KvHeads::SIZE * Head::SIZE;
        let half = KvHeads::SIZE * Head::SIZE;
        let keys = random(Reach::SIZE * half, 0x9e37_79b9_7f4a_7c15);
        let values = random(Reach::SIZE * half, 0x3c6e_f372_fe94_f82b);
        let upload = async |device: &mut Device, rows: &[bf16]| -> Projected {
            HostTensor::<bf16, m![Reach, KvHeads, Head]>::from_vec(rows.iter().copied())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap()
        };
        let key = upload(&mut device, &keys).await;
        let value = upload(&mut device, &values).await;
        let own = |row: usize| 2 * row + 1;
        let slots =
            (0..Reach::SIZE).map(|row| i32::try_from(own(row)).unwrap() * Blocks::ROW_BYTES as i32);
        let slot = HostTensor::<i32, m![Reach]>::from_vec(slots)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        for (first, live) in [
            (0, 0),
            (0, 1),
            (0, 7),
            (0, 8),
            (0, 31),
            (0, 32),
            (0, 45),
            (30, 58),
            (0, 128),
            (0, 300),
            (0, 512),
            (100, 613),
            (0, 1000),
            (384, 1024),
            (0, 1024),
        ] {
            let canary = bf16::from_f32(3.0);
            let mut pool = Blocks::from_rows(&mut device, vec![canary; TOKENS * width]).await;
            let counts = (
                count(live).to_hbm(&mut device.pdma).await.unwrap(),
                count(first).to_hbm(&mut device.pdma).await.unwrap(),
            );
            let arguments = (
                &mut device,
                &mut pool,
                &slot,
                (&counts.0, &counts.1),
                (&key, &value),
            );
            launch(write_projected, arguments).await.unwrap();
            let pool = pool
                .read(&mut device, 0..TOKENS / Block::SIZE)
                .await
                .unwrap();
            for token in 0..TOKENS {
                let got = &pool[token * width..(token + 1) * width];
                let row = (token % 2 == 1).then_some(token / 2);
                let want: Vec<bf16> = match row {
                    Some(row) if (first..live).contains(&row) => {
                        let row = |source: &[bf16]| source[row * half..(row + 1) * half].to_vec();
                        [row(&keys), row(&values)].concat()
                    }
                    _ => vec![canary; width],
                };
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "live rows {first}..{live}: slot {token} of row {row:?}"
                );
            }
        }
    }
}
