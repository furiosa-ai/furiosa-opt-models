//! Dense attention over caller-supplied visible keys.

use super::{Flash, Rows, Scale, Strategy, flash};
use crate::Module;
use crate::ops::functional::attention::packed;
use crate::ops::functional::attention::table::{KeyValue, Read};
use crate::ops::functional::embedding::gather::RowStorage;
use crate::ops::functional::linear::collective::Pieces;
use crate::ops::functional::linear::{self, Linear};
use crate::ops::functional::normalization;
use crate::ops::functional::rotary::{self, Rotary};
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::F32;
use core::borrow::Borrow;
use core::marker::{ConstParamTy, PhantomData};
use furiosa_opt_std::prelude::*;

/// The attention op, as the FP8 execution form's files implement it from here.
pub(crate) use super::Attention;

pub mod head;
pub mod paged;
mod text;

/// A row's query, key and value columns, `W` each, in that order.
#[derive(Clone, Debug)]
pub struct Joint<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Joint<W> {
    const NAME: Ident = Ident::new("Joint");
    const SIZE: usize = 3 * W::SIZE;
}

/// How the checkpoint stores Q/K/V heads for the projection's chips.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy)]
pub enum QkvSource {
    /// Accept either of the two stored layouts.
    Either,
    /// One chip's complete set of heads, replicated to each chip.
    Replicated,
    /// All chips' heads, split into consecutive shares.
    Sharded,
}

/// Rows projected once into query, key and value columns, each returned as rows; a load orders the
/// head-major `weight` by part, pairing query and key features by `Rotated`, each chip its heads.
#[derive(DeviceSend)]
pub struct Projection<L, Head, Rotated = Head, const SOURCE: QkvSource = { QkvSource::Either }>(
    pub L,
    pub PhantomData<fn() -> (Head, Rotated)>,
);

impl<L, Head, Rotated, const SOURCE: QkvSource> Projection<L, Head, Rotated, SOURCE> {
    pub const fn new(projection: L) -> Self {
        Self(projection, PhantomData)
    }
}

impl<
    'x,
    In: AxisName,
    W: AxisName,
    R: AxisName,
    Chips: M,
    T,
    Head,
    Rotated,
    const SOURCE: QkvSource,
> Module<&'x HbmTensor<bf16, Chips, m![R, In]>>
    for Projection<Linear<In, Joint<W>, Chips, T>, Head, Rotated, SOURCE>
where
    T: Borrow<HbmTensor<bf16, Chips, m![{ Symbol<Joint<W>> }, In]>>,
{
    type Output = (
        HbmTensor<bf16, Chips, m![R, W]>,
        HbmTensor<bf16, Chips, m![R, W]>,
        HbmTensor<bf16, Chips, m![R, W]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![R, In]>,
    ) -> Self::Output {
        let (mut query, mut key, mut value) =
            (HbmTensor::new(), HbmTensor::new(), HbmTensor::new());
        linear::Projection::<In, Joint<W>, R, Chips, ()>::new(self.0.tensor(), &())
            .forward(&mut *device, (input, (&mut query, &mut key, &mut value)));
        (query, key, value)
    }
}

#[derive(Clone, Debug)]
struct KeyRows<Spans>(PhantomData<Spans>);

impl<Spans: AxisName> AxisName for KeyRows<Spans> {
    const NAME: Ident = Ident::new("Keys");
    const SIZE: usize = Spans::SIZE * flash::Span::SIZE;
}

#[derive(Clone, Debug)]
struct Run<const N: usize>;

impl<const N: usize> AxisName for Run<N> {
    const NAME: Ident = Ident::new("Run");
    const SIZE: usize = N;
}

struct Copy<Spans, const N: usize>(PhantomData<Spans>);

impl<Spans: AxisName, const N: usize, R: AxisName, W: AxisName, Chips: M>
    Module<(
        (&HbmTensor<bf16, Chips, m![R, W]>, usize),
        (&mut flash::Tokens<Spans, flash::HeadPairs<W>, Chips>, usize),
    )> for Copy<Spans, N>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        ((rows, from), (tokens, to)): (
            (&HbmTensor<bf16, Chips, m![R, W]>, usize),
            (&mut flash::Tokens<Spans, flash::HeadPairs<W>, Chips>, usize),
        ),
    ) {
        use super::flash::{Duo, Head, HeadPairs};
        type P<W> = Symbol<HeadPairs<W>>;
        type K<Spans> = Symbol<KeyRows<Spans>>;
        type L<const N: usize> = Symbol<Run<N>>;
        // SAFETY: a row is its heads in order, two a pair.
        let source = unsafe { rows.view().reshape::<Chips, m![R, { P<W> }, Duo, Head]>() }
            .tile::<m![R], N, m![R = ({ L<N> }) # R, { P<W> }, Duo, Head]>(from);
        // SAFETY: the tile's rows are the run's in order; only the row axis is renamed.
        let source = unsafe { source.reshape::<Chips, m![{ L<N> } # R, { P<W> }, Duo, Head]>() };
        // SAFETY: a head's keys of every span are its keys in order.
        let target = unsafe {
            tokens
                .view_mut()
                .reshape::<Chips, m![{ P<W> }, Duo, { K<Spans> }, Head]>()
        }
        .tile::<m![{ K<Spans> }], N, m![
            { P<W> },
            Duo,
            { K<Spans> } = ({ L<N> }) #{!} ({ K<Spans> }),
            Head
        ]>(to);
        // SAFETY: the tile's keys are the run's in order; only the key axis is renamed.
        let target = unsafe {
            target.reshape::<Chips, m![{ P<W> }, Duo, { L<N> } #{!} ({ K<Spans> }), Head]>()
        };
        source.to_hbm_view(&mut device.tdma, target);
    }
}

/// One span's rows, as a text envelope holds them.
type Text<const LIVE: usize, const ROWS: usize> = packed::Span<LIVE, ROWS>;

/// Bidirectional attention of one span's rows over any visible keys: copies of the rows fill a
/// query tile and `K` key spans, so every row read is finite; the tile's first rows are the output.
impl<
    const LIVE: usize,
    const ROWS: usize,
    W: AxisName,
    Heads: AxisName,
    K: AxisName,
    Chips: M,
    const BITS: usize,
>
    Module<(
        &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        (&flash::Visible<K, Chips>, &flash::KeyCount<K, Chips>),
    )> for Attention<PhantomData<Heads>, F32<BITS>>
{
    type Output = Rows<bf16, Text<LIVE, ROWS>, W, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, (visible, live)): (
            &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
            &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
            &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
            (&flash::Visible<K, Chips>, &flash::KeyCount<K, Chips>),
        ),
    ) -> Self::Output {
        use super::flash::{self, HeadPairs, Rows as TileRows};
        use crate::ops::functional::attention::packed::Span;
        const {
            assert!(
                Heads::SIZE == 2 * HeadPairs::<W>::SIZE,
                "a chip attends its heads in pairs"
            );
            assert!(TileRows::SIZE.is_multiple_of(ROWS));
            assert!((K::SIZE * flash::Span::SIZE).is_multiple_of(ROWS));
        };
        let mut tile: Rows<bf16, TileRows, W, Chips> = HbmTensor::new();
        for copy in 0..TileRows::SIZE / ROWS {
            Span::<LIVE, ROWS>::new().forward(&mut *device, (query, (&mut tile, copy * ROWS)));
        }
        // SAFETY: a row is its heads in order, two a pair.
        let tile: flash::Queries<TileRows, HeadPairs<W>, Chips> = unsafe { tile.reshape() };
        let tokens = |device: &mut Device, rows: &Rows<bf16, Text<LIVE, ROWS>, W, Chips>| {
            let mut tokens = HbmTensor::new();
            for copy in 0..K::SIZE * flash::Span::SIZE / ROWS {
                Copy::<K, ROWS>(PhantomData)
                    .forward(device, ((rows, 0), (&mut tokens, copy * ROWS)));
            }
            tokens
        };
        let (keys, values) = (tokens(device, key), tokens(device, value));
        let output = self.forward(
            &mut *device,
            (&tile, &keys, &values, (&flash::Scattered(visible), live)),
        );
        // SAFETY: a row is its heads in order, two a pair.
        let output: Rows<bf16, TileRows, W, Chips> = unsafe { output.reshape() };
        Span::<LIVE, ROWS>::new().forward(device, (&output, 0))
    }
}

/// The same finite text-envelope preparation, with the single-pass flash strategy selected explicitly.
impl<
    const LIVE: usize,
    const ROWS: usize,
    W: AxisName,
    Heads: AxisName,
    K: AxisName,
    Chips: M,
    const BITS: usize,
>
    Module<(
        &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        (&flash::Visible<K, Chips>, &flash::KeyCount<K, Chips>),
    )> for Attention<PhantomData<Heads>, F32<BITS>, { Strategy::Items }, { Flash::SinglePass }>
{
    type Output = Rows<bf16, Text<LIVE, ROWS>, W, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, (visible, live)): (
            &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
            &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
            &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
            (&flash::Visible<K, Chips>, &flash::KeyCount<K, Chips>),
        ),
    ) -> Self::Output {
        text::attend::<LIVE, ROWS, W, Heads, K, Chips, _>(
            device,
            self,
            (query, key, value, (visible, live)),
        )
    }
}

/// The same attention with the context a layer of a collection lends it.
impl<
    'c,
    'v,
    'n,
    const LIVE: usize,
    const ROWS: usize,
    W: AxisName,
    Heads: AxisName,
    K: AxisName,
    Chips: M,
    const BITS: usize,
>
    Module<(
        &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
        &'c mut (&'v flash::Visible<K, Chips>, &'n flash::KeyCount<K, Chips>),
    )> for Attention<PhantomData<Heads>, F32<BITS>>
{
    type Output = Rows<bf16, Text<LIVE, ROWS>, W, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, context): (
            &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
            &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
            &Rows<bf16, Text<LIVE, ROWS>, W, Chips>,
            &'c mut (&'v flash::Visible<K, Chips>, &'n flash::KeyCount<K, Chips>),
        ),
    ) -> Self::Output {
        self.forward(device, (query, key, value, *context))
    }
}

/// Each head normalized alone over flattened feature columns, its `weight` gain in the order the
/// `Rotated` rotation pairs the features; `EPSILON` holds epsilon's FP32 bits, which a load places.
#[derive(DeviceSend)]
pub struct HeadNorm<
    Head: AxisName,
    Chips: M = m![1],
    Parameter = HbmTensor<f32, Chips, m![Head]>,
    Epsilon = HbmTensor<f32, Chips, m![1]>,
    const EPSILON: usize = { normalization::EPSILON },
    Rotated = Head,
> {
    pub weight: Parameter,
    pub epsilon: Epsilon,
    pub head: PhantomData<(Head, Chips, Rotated)>,
}

/// Head-major RMS normalization with a fixed epsilon and no stored gain.
#[derive(DeviceSend)]
pub struct UnitDivision<Head: AxisName, const EPSILON: usize>(pub PhantomData<fn() -> Head>);

impl<Head: AxisName, Width: AxisName, Count: AxisName> Module<&Rows<f32, Count, Width>>
    for HeadNorm<Head>
{
    type Output = Rows<f32, Count, Width>;

    fn forward(&self, _: &mut Device, _: &Rows<f32, Count, Width>) -> Self::Output {
        const { assert!(Head::SIZE > 0 && Width::SIZE % Head::SIZE == 0) };
        todo!("NPU per-head RMS normalization with shared head-width weight and FP32 statistics")
    }
}

/// [`HeadNorm`] over rows that come in no whole norm tile, such as one decoded row: a typed
/// contract without a kernel.
#[derive(DeviceSend)]
pub struct Untiled<Head: AxisName>(pub HeadNorm<Head>);

impl<D: Scalar, Head: AxisName, Width: AxisName, Count: AxisName> Module<&Rows<D, Count, Width>>
    for Untiled<Head>
{
    type Output = Rows<D, Count, Width>;

    fn forward(&self, _: &mut Device, _: &Rows<D, Count, Width>) -> Self::Output {
        const { assert!(Head::SIZE > 0 && Width::SIZE % Head::SIZE == 0) };
        todo!("NPU per-head RMS normalization of rows that come in no whole norm tile")
    }
}

/// Head rows of a row sequence in HBM.
pub(crate) mod heads {
    use crate::Module;
    use crate::ops::primitives::method::{Direct, Main, Sub};
    use crate::ops::primitives::{Along, Contramap, Fold, Map, Monoid, Packets};
    use crate::tensor::live::Live;
    use core::borrow::Borrow;
    use furiosa_opt_std::prelude::*;
    use std::marker::PhantomData;

    /// The heads of a row of `Width` features, `Head` features each.
    #[derive(Clone, Debug)]
    pub(crate) struct Heads<Width, Head>(PhantomData<(Width, Head)>);

    impl<Width: AxisName, Head: AxisName> AxisName for Heads<Width, Head> {
        const NAME: Ident = Ident::new("Heads");

        const SIZE: usize = {
            assert!(Head::SIZE > 0 && Width::SIZE % Head::SIZE == 0);
            assert!(Width::SIZE / Head::SIZE <= 64);
            Width::SIZE / Head::SIZE
        };
    }

    pub(crate) type H<Width, Head> = Symbol<Heads<Width, Head>>;

    /// Heads of a row padded to the power of two whose slices a row spans.
    #[derive(Clone, Debug)]
    pub(crate) struct Padded<Width, Head>(PhantomData<(Width, Head)>);

    impl<Width: AxisName, Head: AxisName> AxisName for Padded<Width, Head> {
        const NAME: Ident = Ident::new("Padded");
        const SIZE: usize = Heads::<Width, Head>::SIZE.next_power_of_two();
    }

    /// Rows one slice holds of a norm tile.
    #[derive(Clone, Debug)]
    pub(crate) struct Lanes<Count, Width, Head>(PhantomData<(Count, Width, Head)>);

    impl<Count: AxisName, Width: AxisName, Head: AxisName> AxisName for Lanes<Count, Width, Head> {
        const NAME: Ident = Ident::new("NormLanes");
        const SIZE: usize = {
            let groups = 2 * 256 / Padded::<Width, Head>::SIZE;
            let mut lanes = 32;
            while lanes > 1 && !Count::SIZE.is_multiple_of(groups * lanes) {
                lanes /= 2;
            }
            assert!(
                Count::SIZE.is_multiple_of(groups * lanes),
                "rows come in whole norm tiles"
            );
            lanes
        };
    }

    /// Rows a cluster holds of a norm tile.
    #[derive(Clone, Debug)]
    pub(crate) struct Halves<Count, Width, Head>(PhantomData<(Count, Width, Head)>);

    impl<Count: AxisName, Width: AxisName, Head: AxisName> AxisName for Halves<Count, Width, Head> {
        const NAME: Ident = Ident::new("NormHalves");
        const SIZE: usize = 256 / Padded::<Width, Head>::SIZE * Lanes::<Count, Width, Head>::SIZE;
    }

    /// Rows of a norm tile.
    #[derive(Clone, Debug)]
    pub(crate) struct Block<Count, Width, Head>(PhantomData<(Count, Width, Head)>);

    impl<Count: AxisName, Width: AxisName, Head: AxisName> AxisName for Block<Count, Width, Head> {
        const NAME: Ident = Ident::new("NormBlock");
        const SIZE: usize = 2 * Halves::<Count, Width, Head>::SIZE;
    }

    /// The norm tiles of the rows, in row order.
    #[derive(Clone, Debug)]
    pub(crate) struct Blocks<Count, Width, Head>(PhantomData<(Count, Width, Head)>);

    impl<Count: AxisName, Width: AxisName, Head: AxisName> AxisName for Blocks<Count, Width, Head> {
        const NAME: Ident = Ident::new("NormBlocks");
        const SIZE: usize = Count::SIZE / Block::<Count, Width, Head>::SIZE;
    }

    type P<W, Head> = Symbol<Padded<W, Head>>;
    type L<C, W, Head> = Symbol<Lanes<C, W, Head>>;
    type Hb<C, W, Head> = Symbol<Halves<C, W, Head>>;
    type B<C, W, Head> = Symbol<Block<C, W, Head>>;
    type Bs<C, W, Head> = Symbol<Blocks<C, W, Head>>;
    type Blocked<C, W, Head> = m![{ Bs<C, W, Head> }, { B<C, W, Head> }, { H<W, Head> }, Head];
    /// A slice's rows of a norm tile.
    type Rows<C, W, Head> = m![{ B<C, W, Head> } % ({ L<C, W, Head> })];
    /// How `Q` rows of heads move through a norm's passes.
    type Norm<Q, Head> = Packets<m![{ Q }, Head / 8], m![Head % 8]>;
    type Cluster<C, W, Head> = m![{ B<C, W, Head> } / ({ Hb<C, W, Head> })];
    /// Heads by row groups: a row's heads over the slices of its group.
    type Groups<C, W, Head> = m![
        { H<W, Head> } # ({ P<W, Head> }),
        { B<C, W, Head> } % ({ Hb<C, W, Head> }) / ({ L<C, W, Head> })
    ];
    type Part<C, W, Head, X = m![1]> = DmTensor<
        bf16,
        X,
        Cluster<C, W, Head>,
        Groups<C, W, Head>,
        m![{ B<C, W, Head> } % ({ L<C, W, Head> }), Head],
    >;
    type Statistic<C, W, Head, X = m![1]> = DmTensor<
        f32,
        X,
        Cluster<C, W, Head>,
        Groups<C, W, Head>,
        m![{ B<C, W, Head> } % ({ L<C, W, Head> }), 1 # 8],
    >;
    type Scalar<C, W, Head, X = m![1]> =
        VrfTensor<f32, X, Cluster<C, W, Head>, Groups<C, W, Head>, m![1 # 8]>;
    type RowOperand<C, W, Head, X = m![1]> = VrfTensor<
        f32,
        X,
        Cluster<C, W, Head>,
        Groups<C, W, Head>,
        m![{ B<C, W, Head> } % ({ L<C, W, Head> }), 1 # 8],
    >;

    impl<
        Head: AxisName,
        Width: AxisName,
        Count: AxisName,
        Chips: M,
        Parameter,
        Epsilon,
        const EPSILON: usize,
        Rotated,
    > crate::Module<&HbmTensor<bf16, Chips, m![Count, Width]>>
        for super::HeadNorm<Head, Chips, Parameter, Epsilon, EPSILON, Rotated>
    where
        Parameter: Borrow<HbmTensor<f32, Chips, m![Head]>>,
        Epsilon: Borrow<HbmTensor<f32, Chips, m![1]>>,
    {
        type Output = HbmTensor<bf16, Chips, m![Count, Width]>;

        fn forward(
            &self,
            device: &mut Device,
            input: &HbmTensor<bf16, Chips, m![Count, Width]>,
        ) -> Self::Output {
            let fill = |device: &mut Device,
                        rows: &HbmTensor<bf16, Chips, m![Count, Width]>,
                        at: usize,
                        part: &mut Part<Count, Width, Head, Chips>| {
                // SAFETY: the tiles split the rows in order and a row is its heads in order.
                unsafe { rows.view().reshape::<Chips, Blocked<Count, Width, Head>>() }
                    .tile::<m![{ Bs<Count, Width, Head> }], 1, m![
                        { Bs<Count, Width, Head> } = 1 # ({ Bs<Count, Width, Head> }),
                        { B<Count, Width, Head> },
                        { H<Width, Head> },
                        Head
                    ]>(at)
                    .to_dm_view(&mut device.tdma, part.view_mut());
            };

            let drain = |device: &mut Device,
                         part: &Part<Count, Width, Head, Chips>,
                         rows: &mut HbmTensor<bf16, Chips, m![Count, Width]>,
                         at: usize| {
                part.view().to_hbm_view(
                    &mut device.tdma,
                    // SAFETY: the tiles split the rows in order and a row is its heads in order.
                    unsafe {
                        rows.view_mut()
                            .reshape::<Chips, Blocked<Count, Width, Head>>()
                    }
                    .tile::<m![{ Bs<Count, Width, Head> }], 1, m![
                        { Bs<Count, Width, Head> } = 1 #{!} ({ Bs<Count, Width, Head> }),
                        { B<Count, Width, Head> },
                        { H<Width, Head> },
                        Head
                    ]>(at),
                );
            };

            let inverse = |device: &mut Device,
                           part: &Part<Count, Width, Head, Chips>,
                           epsilon: &Scalar<Count, Width, Head, Chips>|
             -> RowOperand<Count, Width, Head, Chips> {
                let mean: Statistic<Count, Width, Head, Chips> = Fold::<
                    { Monoid::Sum },
                    Statistic<Count, Width, Head, Chips>,
                    Along<Head, Norm<Rows<Count, Width, Head>, Head>, Rows<Count, Width, Head>>,
                >::on(
                    Main,
                    |x| x.narrow().square(),
                    |sum| sum.div(const { Head::SIZE as f32 }).pad().plus(0.0f32),
                )
                .forward(device, part.view());
                Map::<VrfTensor<f32, _, _, _, _>, Packets<Rows<Count, Width, Head>, m![1 # 8]>>::on(
                    Sub,
                    |x| x.first().add(epsilon).rsqrt().pad(),
                )
                .forward(&mut *device, mean.view())
            };

            let scale = |device: &mut Device,
                         part: &Part<Count, Width, Head, Chips>,
                         (weight, inverse): (
                &VrfTensor<
                    f32,
                    Chips,
                    Cluster<Count, Width, Head>,
                    Groups<Count, Width, Head>,
                    m![Head],
                >,
                &RowOperand<Count, Width, Head, Chips>,
            ),
                         output: &mut Part<Count, Width, Head, Chips>| {
                Map::<Part<Count, Width, Head, Chips>, Norm<Rows<Count, Width, Head>, Head>>::on(
                    Main,
                    |x| x.narrow().mul(inverse).mul1(weight).widen(),
                )
                .forward(device, (part.view(), output.view_mut()));
            };
            let (weight, epsilon): (
                &HbmTensor<f32, Chips, m![Head]>,
                &HbmTensor<f32, Chips, m![1]>,
            ) = (self.weight.borrow(), self.epsilon.borrow());
            let weight: DmTensor<
                f32,
                Chips,
                Cluster<Count, Width, Head>,
                Groups<Count, Width, Head>,
                m![Head],
            > = weight.to_dm(&mut device.tdma);
            let weight: VrfTensor<
                f32,
                Chips,
                Cluster<Count, Width, Head>,
                Groups<Count, Width, Head>,
                m![Head],
            > = Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new()
                .forward(device, weight.view());
            // One copy a slice, shared by its rows: a copy a row is written as one slow 32-byte
            // write each.
            let epsilon: DmTensor<
                f32,
                Chips,
                Cluster<Count, Width, Head>,
                Groups<Count, Width, Head>,
                m![1 # 8],
            > = epsilon.view().pad::<m![1 # 8]>().to_dm(&mut device.tdma);
            let epsilon: Scalar<Count, Width, Head, Chips> =
                Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new()
                    .forward(device, epsilon.view());
            let tiles = <Bs<Count, Width, Head> as M>::SIZE;
            let last = tiles - 1;
            let mut output = HbmTensor::new();
            let (mut current, mut next): (
                Part<Count, Width, Head, Chips>,
                Part<Count, Width, Head, Chips>,
            ) = (DmTensor::new(), DmTensor::new());
            let (mut kept, mut held): (
                Part<Count, Width, Head, Chips>,
                Part<Count, Width, Head, Chips>,
            ) = (DmTensor::new(), DmTensor::new());
            fill(device, input, 0, &mut current);
            fill(device, input, 1.min(last), &mut next);
            // An odd count's last pair normalizes the last tile twice.
            for pair in 0..(tiles + 1) / 2 {
                let at = 2 * pair;
                let first = inverse(device, &current, &epsilon);
                let second = inverse(device, &next, &epsilon);
                scale(device, &current, (&weight, &first), &mut kept);
                fill(device, input, (at + 2).min(last), &mut current);
                drain(device, &kept, &mut output, at);
                scale(device, &next, (&weight, &second), &mut held);
                fill(device, input, (at + 3).min(last), &mut next);
                drain(device, &held, &mut output, (at + 1).min(last));
            }
            output
        }
    }

    impl<
        Head: AxisName,
        Width: AxisName,
        Count: AxisName,
        Chips: M,
        Parameter,
        Epsilon,
        const EPSILON: usize,
        Rotated,
    > crate::Module<Live<&HbmTensor<bf16, Chips, m![Count, Width]>, Count>>
        for super::HeadNorm<Head, Chips, Parameter, Epsilon, EPSILON, Rotated>
    where
        Parameter: Borrow<HbmTensor<f32, Chips, m![Head]>>,
        Epsilon: Borrow<HbmTensor<f32, Chips, m![1]>>,
    {
        type Output = Live<HbmTensor<bf16, Chips, m![Count, Width]>, Count>;

        fn forward(
            &self,
            device: &mut Device,
            input: Live<&HbmTensor<bf16, Chips, m![Count, Width]>, Count>,
        ) -> Self::Output {
            let mut output = HbmTensor::new();
            self.write_live(device, input.with(*input.value()), &mut output);
            input.with(output)
        }
    }

    impl<Head: AxisName, Chips: M, Parameter, Epsilon, const EPSILON: usize, Rotated>
        super::HeadNorm<Head, Chips, Parameter, Epsilon, EPSILON, Rotated>
    where
        Parameter: Borrow<HbmTensor<f32, Chips, m![Head]>>,
        Epsilon: Borrow<HbmTensor<f32, Chips, m![1]>>,
    {
        /// Normalize the whole norm tiles intersecting `input`, preserving all other output rows.
        ///
        /// Each tile contains `2 * (256 / padded_heads) * lanes` rows, where `padded_heads` is
        /// the next power of two of `Width / Head`, and `lanes` starts at 32 and halves until
        /// the capacity is divisible by the tile size. Partial edge tiles must be initialized
        /// in the input too; the returned interval does not grant access to that padding.
        /// Aligned intervals read and write exactly their rows. Gains and epsilon stage once even
        /// for empty work, but empty work reads no input rows and writes no output rows.
        /// Allocation capacity never becomes initialized work.
        pub fn write_live<Count: AxisName, Width: AxisName>(
            &self,
            device: &mut Device,
            input: Live<&HbmTensor<bf16, Chips, m![Count, Width]>, Count>,
            output: &mut HbmTensor<bf16, Chips, m![Count, Width]>,
        ) -> Live<(), Count> {
            let (first_tile, tiles) = input.groups::<Block<Count, Width, Head>>();
            let input = input.with(*input.value());
            let fill = |device: &mut Device,
                        rows: &HbmTensor<bf16, Chips, m![Count, Width]>,
                        at: usize,
                        part: &mut Part<Count, Width, Head, Chips>| {
                // SAFETY: the tiles split the rows in order and a row is its heads in order.
                unsafe { rows.view().reshape::<Chips, Blocked<Count, Width, Head>>() }
                    .tile::<m![{ Bs<Count, Width, Head> }], 1, m![
                        { Bs<Count, Width, Head> } = 1 # ({ Bs<Count, Width, Head> }),
                        { B<Count, Width, Head> },
                        { H<Width, Head> },
                        Head
                    ]>(at)
                    .to_dm_view(&mut device.tdma, part.view_mut());
            };

            let drain = |device: &mut Device,
                         part: &Part<Count, Width, Head, Chips>,
                         rows: &mut HbmTensor<bf16, Chips, m![Count, Width]>,
                         at: usize| {
                part.view().to_hbm_view(
                    &mut device.tdma,
                    // SAFETY: the tiles split the rows in order and a row is its heads in order.
                    unsafe {
                        rows.view_mut()
                            .reshape::<Chips, Blocked<Count, Width, Head>>()
                    }
                    .tile::<m![{ Bs<Count, Width, Head> }], 1, m![
                        { Bs<Count, Width, Head> } = 1 #{!} ({ Bs<Count, Width, Head> }),
                        { B<Count, Width, Head> },
                        { H<Width, Head> },
                        Head
                    ]>(at),
                );
            };

            let inverse = |device: &mut Device,
                           part: &Part<Count, Width, Head, Chips>,
                           epsilon: &Scalar<Count, Width, Head, Chips>|
             -> RowOperand<Count, Width, Head, Chips> {
                let mean: Statistic<Count, Width, Head, Chips> = Fold::<
                    { Monoid::Sum },
                    Statistic<Count, Width, Head, Chips>,
                    Along<Head, Norm<Rows<Count, Width, Head>, Head>, Rows<Count, Width, Head>>,
                >::on(
                    Main,
                    |x| x.narrow().square(),
                    |sum| sum.div(const { Head::SIZE as f32 }).pad().plus(0.0f32),
                )
                .forward(device, part.view());
                Map::<VrfTensor<f32, _, _, _, _>, Packets<Rows<Count, Width, Head>, m![1 # 8]>>::on(
                    Sub,
                    |x| x.first().add(epsilon).rsqrt().pad(),
                )
                .forward(&mut *device, mean.view())
            };

            let scale = |device: &mut Device,
                         part: &Part<Count, Width, Head, Chips>,
                         (weight, inverse): (
                &VrfTensor<
                    f32,
                    Chips,
                    Cluster<Count, Width, Head>,
                    Groups<Count, Width, Head>,
                    m![Head],
                >,
                &RowOperand<Count, Width, Head, Chips>,
            ),
                         output: &mut Part<Count, Width, Head, Chips>| {
                Map::<Part<Count, Width, Head, Chips>, Norm<Rows<Count, Width, Head>, Head>>::on(
                    Main,
                    |x| x.narrow().mul(inverse).mul1(weight).widen(),
                )
                .forward(device, (part.view(), output.view_mut()));
            };
            let (weight, epsilon): (
                &HbmTensor<f32, Chips, m![Head]>,
                &HbmTensor<f32, Chips, m![1]>,
            ) = (self.weight.borrow(), self.epsilon.borrow());
            let weight: DmTensor<
                f32,
                Chips,
                Cluster<Count, Width, Head>,
                Groups<Count, Width, Head>,
                m![Head],
            > = weight.to_dm(&mut device.tdma);
            let weight: VrfTensor<
                f32,
                Chips,
                Cluster<Count, Width, Head>,
                Groups<Count, Width, Head>,
                m![Head],
            > = Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new()
                .forward(device, weight.view());
            // One copy a slice, shared by its rows: a copy a row is written as one slow 32-byte
            // write each.
            let epsilon: DmTensor<
                f32,
                Chips,
                Cluster<Count, Width, Head>,
                Groups<Count, Width, Head>,
                m![1 # 8],
            > = epsilon.view().pad::<m![1 # 8]>().to_dm(&mut device.tdma);
            let epsilon: Scalar<Count, Width, Head, Chips> =
                Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new()
                    .forward(device, epsilon.view());
            let last = tiles.max(1) - 1;
            let (mut current, mut next): (
                Part<Count, Width, Head, Chips>,
                Part<Count, Width, Head, Chips>,
            ) = (DmTensor::new(), DmTensor::new());
            let (mut kept, mut held): (
                Part<Count, Width, Head, Chips>,
                Part<Count, Width, Head, Chips>,
            ) = (DmTensor::new(), DmTensor::new());
            // Keep only row DMA conditional: staged VRF parameters remain outside runtime
            // control flow, including for empty work, as in the ordinary full-capacity path.
            for _ in 0..tiles.min(1) {
                fill(device, input.value(), first_tile, &mut current);
                fill(device, input.value(), first_tile + 1.min(last), &mut next);
            }
            // An odd count's last pair normalizes the last tile twice.
            for pair in 0..(tiles + 1) / 2 {
                let at = 2 * pair;
                let first = inverse(device, &current, &epsilon);
                let second = inverse(device, &next, &epsilon);
                scale(device, &current, (&weight, &first), &mut kept);
                fill(
                    device,
                    input.value(),
                    first_tile + (at + 2).min(last),
                    &mut current,
                );
                drain(device, &kept, output, first_tile + at);
                scale(device, &next, (&weight, &second), &mut held);
                fill(
                    device,
                    input.value(),
                    first_tile + (at + 3).min(last),
                    &mut next,
                );
                drain(device, &held, output, first_tile + (at + 1).min(last));
            }
            input.with(())
        }
    }

    /// Head rows a tile at a time, row-major or head-major, each slice 512 bytes of a row; the
    /// next tile arrives, and the last one stores, while the current one computes.
    pub(crate) mod tiles {
        use crate::Module as _;
        use crate::ops::primitives::method::{Direct, Main, Sub};
        use crate::ops::primitives::{Along, Contramap, Fold, Map, Monoid, Packets};
        use core::borrow::Borrow;
        use furiosa_opt_std::prelude::*;
        use std::marker::PhantomData;

        use super::super::{HeadNorm, UnitDivision};
        use super::H;
        use crate::tensor::live::Live;

        /// The heads a slice holds of a row.
        #[derive(Clone, Debug)]
        pub(crate) struct Kept<Width, Head>(PhantomData<(Width, Head)>);

        impl<Width: AxisName, Head: AxisName> AxisName for Kept<Width, Head> {
            const NAME: Ident = Ident::new("HeadsKept");
            const SIZE: usize = {
                let kept = if Head::SIZE >= 256 {
                    1
                } else {
                    256 / Head::SIZE
                };
                assert!((Width::SIZE / Head::SIZE) % kept == 0);
                kept
            };
        }

        /// The slices of a row group: its head groups, padded.
        #[derive(Clone, Debug)]
        pub(crate) struct Slots<Width, Head>(PhantomData<(Width, Head)>);

        impl<Width: AxisName, Head: AxisName> AxisName for Slots<Width, Head> {
            const NAME: Ident = Ident::new("HeadSlots");
            const SIZE: usize = {
                let groups = Width::SIZE / Head::SIZE / Kept::<Width, Head>::SIZE;
                assert!(groups > 0 && groups <= 64);
                groups.next_power_of_two()
            };
        }

        /// The rows a slice holds.
        #[derive(Clone, Debug)]
        pub(crate) struct Depth<Width, Head>(PhantomData<(Width, Head)>);

        impl<Width: AxisName, Head: AxisName> AxisName for Depth<Width, Head> {
            const NAME: Ident = Ident::new("HeadDepth");
            const SIZE: usize = if Head::SIZE <= 64 { 8 } else { 4 };
        }

        /// The rows of a tile.
        #[derive(Clone, Debug)]
        pub(crate) struct Strip<Width, Head>(PhantomData<(Width, Head)>);

        impl<Width: AxisName, Head: AxisName> AxisName for Strip<Width, Head> {
            const NAME: Ident = Ident::new("HeadStrip");
            const SIZE: usize = 2 * (256 / Slots::<Width, Head>::SIZE) * Depth::<Width, Head>::SIZE;
        }

        /// The rows of a tile one cluster holds.
        #[derive(Clone, Debug)]
        pub(crate) struct Group<Width, Head>(PhantomData<(Width, Head)>);

        impl<Width: AxisName, Head: AxisName> AxisName for Group<Width, Head> {
            const NAME: Ident = Ident::new("HeadGroup");
            const SIZE: usize = Strip::<Width, Head>::SIZE / 2;
        }

        /// The tiles of a row sequence.
        #[derive(Clone, Debug)]
        pub(crate) struct Strips<Count, Width, Head, P = (), Chips = m![1], Q = ()>(
            pub PhantomData<(Count, Width, Head, Chips, Q)>,
            pub P,
        );

        impl<Count: AxisName, Width: AxisName, Head: AxisName> AxisName for Strips<Count, Width, Head> {
            const NAME: Ident = Ident::new("HeadStrips");
            const SIZE: usize = {
                let strip = Strip::<Width, Head>::SIZE;
                assert!(Count::SIZE % strip == 0);
                Count::SIZE / strip
            };
        }
        pub(crate) type K<Width, Head> = Symbol<Kept<Width, Head>>;
        pub(crate) type P<Width, Head> = Symbol<Slots<Width, Head>>;
        pub(crate) type D<Width, Head> = Symbol<Depth<Width, Head>>;
        pub(crate) type T<Width, Head> = Symbol<Strip<Width, Head>>;
        pub(crate) type G<Width, Head> = Symbol<Group<Width, Head>>;
        pub(crate) type S<Count, Width, Head> = Symbol<Strips<Count, Width, Head>>;
        pub(crate) type Banded<Count, Width, Head> =
            m![{ S<Count, Width, Head> }, { T<Width, Head> }, { H<Width, Head> }, Head];
        pub(crate) type Half<Width, Head> = m![{ T<Width, Head> } / ({ G<Width, Head> })];
        pub(crate) type Slices<Width, Head> = m![
            { H<Width, Head> } / ({ K<Width, Head> }) # ({ P<Width, Head> }),
            { T<Width, Head> } % ({ G<Width, Head> }) / ({ D<Width, Head> })
        ];
        /// A slice's rows, then the heads it holds of each: the order row-major rows move in.
        pub(crate) type Rows<Width, Head> = m![
            { T<Width, Head> } % ({ D<Width, Head> }),
            { H<Width, Head> } % ({ K<Width, Head> })
        ];
        /// A slice's heads, then each head's rows: the order head-major rows move in.
        pub(crate) type Columns<Width, Head> = m![
            { H<Width, Head> } % ({ K<Width, Head> }),
            { T<Width, Head> } % ({ D<Width, Head> })
        ];
        /// A tile, its rows' heads in a slice in order `Q`.
        pub(crate) type Tile<E, Width, Head, Chips, Q> =
            DmTensor<E, Chips, Half<Width, Head>, Slices<Width, Head>, m![{ Q }, Head]>;
        type Statistic<Width, Head, Chips, Q> =
            DmTensor<f32, Chips, Half<Width, Head>, Slices<Width, Head>, m![{ Q }, 1 # 8]>;
        type RowOperand<Width, Head, Chips, Q> =
            VrfTensor<f32, Chips, Half<Width, Head>, Slices<Width, Head>, m![{ Q }, 1 # 8]>;

        /// Head rows in HBM: row-major, every row its heads in order, or head-major, every head
        /// its rows in order.
        pub(crate) trait Layout<Count: AxisName, Width: AxisName, Head: AxisName, Chips: M> {
            /// The order a slice holds its rows' heads in: the order they move in.
            type Order: M;

            fn new() -> Self;

            /// Tile `at`, written into `tile`.
            fn to_dm(
                &self,
                device: &mut Device,
                at: usize,
                tile: &mut Tile<bf16, Width, Head, Chips, Self::Order>,
            );

            /// `tile` stored as tile `at`.
            fn store(
                &mut self,
                device: &mut Device,
                tile: &Tile<bf16, Width, Head, Chips, Self::Order>,
                at: usize,
            );
        }

        /// Head-major rows of `Width` features, `Head` features a head.
        pub(crate) type Major<Count, Width, Head, Chips = m![1]> = HbmTensor<
            bf16,
            Chips,
            m![Width / ({ Symbol<Head> }), Count, Width % ({ Symbol<Head> })],
        >;
        type Headed<Count, Width, Head> =
            m![{ H<Width, Head> }, { S<Count, Width, Head> }, { T<Width, Head> }, Head];

        impl<Count: AxisName, Width: AxisName, Head: AxisName, Chips: M>
            Layout<Count, Width, Head, Chips> for HbmTensor<bf16, Chips, m![Count, Width]>
        {
            type Order = Rows<Width, Head>;

            fn new() -> Self {
                HbmTensor::new()
            }

            fn to_dm(
                &self,
                device: &mut Device,
                at: usize,
                tile: &mut Tile<bf16, Width, Head, Chips, Self::Order>,
            ) {
                // SAFETY: the tiles split the rows in order and a row is its heads in order.
                unsafe { self.view().reshape::<Chips, Banded<Count, Width, Head>>() }
                    .tile::<m![{ S<Count, Width, Head> }], 1, m![
                        { S<Count, Width, Head> } = 1 # ({ S<Count, Width, Head> }),
                        { T<Width, Head> },
                        { H<Width, Head> },
                        Head
                    ]>(at)
                    .to_dm_view(&mut device.tdma, tile.view_mut());
            }

            fn store(
                &mut self,
                device: &mut Device,
                tile: &Tile<bf16, Width, Head, Chips, Self::Order>,
                at: usize,
            ) {
                tile.view().to_hbm_view(
                    &mut device.tdma,
                    // SAFETY: the tiles split the rows in order and a row is its heads in order.
                    unsafe {
                        self.view_mut()
                            .reshape::<Chips, Banded<Count, Width, Head>>()
                    }
                    .tile::<m![{ S<Count, Width, Head> }], 1, m![
                        { S<Count, Width, Head> } = 1 #{!} ({ S<Count, Width, Head> }),
                        { T<Width, Head> },
                        { H<Width, Head> },
                        Head
                    ]>(at),
                );
            }
        }

        impl<Count: AxisName, Width: AxisName, Head: AxisName, Chips: M>
            Layout<Count, Width, Head, Chips> for Major<Count, Width, Head, Chips>
        {
            type Order = Columns<Width, Head>;

            fn new() -> Self {
                HbmTensor::new()
            }

            fn to_dm(
                &self,
                device: &mut Device,
                at: usize,
                tile: &mut Tile<bf16, Width, Head, Chips, Self::Order>,
            ) {
                // SAFETY: the tiles split each head's rows in order; a head is its features in
                // order.
                unsafe { self.view().reshape::<Chips, Headed<Count, Width, Head>>() }
                    .tile::<m![{ S<Count, Width, Head> }], 1, m![
                        { H<Width, Head> },
                        { S<Count, Width, Head> } = 1 # ({ S<Count, Width, Head> }),
                        { T<Width, Head> },
                        Head
                    ]>(at)
                    .to_dm_view(&mut device.tdma, tile.view_mut());
            }

            fn store(
                &mut self,
                device: &mut Device,
                tile: &Tile<bf16, Width, Head, Chips, Self::Order>,
                at: usize,
            ) {
                tile.view().to_hbm_view(
                    &mut device.tdma,
                    // SAFETY: the tiles split each head's rows in order; a head is its features in
                    // order.
                    unsafe {
                        self.view_mut()
                            .reshape::<Chips, Headed<Count, Width, Head>>()
                    }
                    .tile::<m![{ S<Count, Width, Head> }], 1, m![
                        { H<Width, Head> },
                        { S<Count, Width, Head> } = 1 #{!} ({ S<Count, Width, Head> }),
                        { T<Width, Head> },
                        Head
                    ]>(at),
                );
            }
        }

        /// One pass over a tile of head rows.
        pub(crate) trait Pass<Width: AxisName, Head: AxisName, Chips: M, Q: M> {
            /// Tile `at`, written, through the pass into `output`.
            fn apply(
                &self,
                device: &mut Device,
                tile: &Tile<bf16, Width, Head, Chips, Q>,
                at: usize,
                output: &mut Tile<bf16, Width, Head, Chips, Q>,
            );
        }

        /// Every tile of `input` through `pass` into `output`, the next tile arriving while one
        /// computes and the tile before it storing.
        impl<Count: AxisName, Width: AxisName, Head: AxisName, Chips: M, Q: M, L, P>
            crate::Module<(&L, &mut L)> for Strips<Count, Width, Head, P, Chips, Q>
        where
            L: Layout<Count, Width, Head, Chips, Order = Q>,
            P: Pass<Width, Head, Chips, Q>,
        {
            type Output = ();

            fn forward(&self, device: &mut Device, (input, output): (&L, &mut L)) {
                let pass = &self.1;
                let tiles = Strips::<Count, Width, Head>::SIZE;
                let (mut first, mut second): (
                    Tile<bf16, Width, Head, Chips, Q>,
                    Tile<bf16, Width, Head, Chips, Q>,
                ) = (DmTensor::new(), DmTensor::new());
                let (mut kept, mut held): (
                    Tile<bf16, Width, Head, Chips, Q>,
                    Tile<bf16, Width, Head, Chips, Q>,
                ) = (DmTensor::new(), DmTensor::new());
                input.to_dm(device, 0, &mut first);
                if const { Strips::<Count, Width, Head>::SIZE > 1 } {
                    input.to_dm(device, 1, &mut second);
                }
                for pair in 0..tiles / 2 {
                    let at = 2 * pair;
                    pass.apply(device, &first, at, &mut kept);
                    input.to_dm(device, (at + 2).min(tiles - 1), &mut first);
                    output.store(device, &kept, at);
                    pass.apply(device, &second, at + 1, &mut held);
                    input.to_dm(device, (at + 3).min(tiles - 1), &mut second);
                    output.store(device, &held, at + 1);
                }
                if const { Strips::<Count, Width, Head>::SIZE % 2 == 1 } {
                    pass.apply(device, &first, tiles - 1, &mut kept);
                    output.store(device, &kept, tiles - 1);
                }
            }
        }

        impl<Count: AxisName, Width: AxisName, Head: AxisName, Chips: M, Q: M, L, P>
            crate::Module<(Live<&L, Count>, &mut L)> for Strips<Count, Width, Head, P, Chips, Q>
        where
            L: Layout<Count, Width, Head, Chips, Order = Q>,
            P: Pass<Width, Head, Chips, Q>,
        {
            type Output = ();

            fn forward(&self, device: &mut Device, (input, output): (Live<&L, Count>, &mut L)) {
                let pass = &self.1;
                let (first_tile, tiles) = input.groups::<Strip<Width, Head>>();
                if tiles == 0 {
                    return;
                }
                let (mut first, mut second): (
                    Tile<bf16, Width, Head, Chips, Q>,
                    Tile<bf16, Width, Head, Chips, Q>,
                ) = (DmTensor::new(), DmTensor::new());
                let (mut kept, mut held): (
                    Tile<bf16, Width, Head, Chips, Q>,
                    Tile<bf16, Width, Head, Chips, Q>,
                ) = (DmTensor::new(), DmTensor::new());
                input.value().to_dm(device, first_tile, &mut first);
                if tiles > 1 {
                    input.value().to_dm(device, first_tile + 1, &mut second);
                }
                for pair in 0..tiles / 2 {
                    let at = 2 * pair;
                    pass.apply(device, &first, first_tile + at, &mut kept);
                    input
                        .value()
                        .to_dm(device, first_tile + (at + 2).min(tiles - 1), &mut first);
                    output.store(device, &kept, first_tile + at);
                    pass.apply(device, &second, first_tile + at + 1, &mut held);
                    input
                        .value()
                        .to_dm(device, first_tile + (at + 3).min(tiles - 1), &mut second);
                    output.store(device, &held, first_tile + at + 1);
                }
                if tiles % 2 == 1 {
                    pass.apply(device, &first, first_tile + tiles - 1, &mut kept);
                    output.store(device, &kept, first_tile + tiles - 1);
                }
            }
        }

        /// One pass over the same tile of two row sequences, so what the tile's rows share writes
        /// once for both.
        pub(crate) trait Both<Width: AxisName, Head: AxisName, Chips: M, Q: M> {
            /// Tile `at` of both sequences, written, through the pass into the outputs.
            fn apply(
                &self,
                device: &mut Device,
                tiles: (
                    &Tile<bf16, Width, Head, Chips, Q>,
                    &Tile<bf16, Width, Head, Chips, Q>,
                ),
                at: usize,
                outputs: (
                    &mut Tile<bf16, Width, Head, Chips, Q>,
                    &mut Tile<bf16, Width, Head, Chips, Q>,
                ),
            );
        }

        impl<Count: AxisName, Width: AxisName, Head: AxisName, Chips: M, Q: M, L, P>
            crate::Module<((&L, &L), (&mut L, &mut L))> for Strips<Count, Width, Head, P, Chips, Q>
        where
            L: Layout<Count, Width, Head, Chips, Order = Q>,
            P: Both<Width, Head, Chips, Q>,
        {
            type Output = ();

            fn forward(
                &self,
                device: &mut Device,
                (inputs, outputs): ((&L, &L), (&mut L, &mut L)),
            ) {
                let pass = &self.1;
                type Two<Width, Head, Chips, Q> = (
                    Tile<bf16, Width, Head, Chips, Q>,
                    Tile<bf16, Width, Head, Chips, Q>,
                );
                let tiles = Strips::<Count, Width, Head>::SIZE;
                let both_to_dm =
                    |device: &mut Device, at: usize, both: &mut Two<Width, Head, Chips, Q>| {
                        inputs.0.to_dm(device, at, &mut both.0);
                        inputs.1.to_dm(device, at, &mut both.1);
                    };
                let (first_out, second_out) = outputs;
                let mut store_both =
                    |device: &mut Device, both: &Two<Width, Head, Chips, Q>, at: usize| {
                        first_out.store(device, &both.0, at);
                        second_out.store(device, &both.1, at);
                    };
                let mut first: Two<Width, Head, Chips, Q> = (DmTensor::new(), DmTensor::new());
                let mut second: Two<Width, Head, Chips, Q> = (DmTensor::new(), DmTensor::new());
                let mut kept: Two<Width, Head, Chips, Q> = (DmTensor::new(), DmTensor::new());
                let mut held: Two<Width, Head, Chips, Q> = (DmTensor::new(), DmTensor::new());
                both_to_dm(device, 0, &mut first);
                if const { Strips::<Count, Width, Head>::SIZE > 1 } {
                    both_to_dm(device, 1, &mut second);
                }
                for pair in 0..tiles / 2 {
                    let at = 2 * pair;
                    pass.apply(device, (&first.0, &first.1), at, (&mut kept.0, &mut kept.1));
                    both_to_dm(device, (at + 2).min(tiles - 1), &mut first);
                    store_both(device, &kept, at);
                    pass.apply(
                        device,
                        (&second.0, &second.1),
                        at + 1,
                        (&mut held.0, &mut held.1),
                    );
                    both_to_dm(device, (at + 3).min(tiles - 1), &mut second);
                    store_both(device, &held, at + 1);
                }
                if const { Strips::<Count, Width, Head>::SIZE % 2 == 1 } {
                    pass.apply(
                        device,
                        (&first.0, &first.1),
                        tiles - 1,
                        (&mut kept.0, &mut kept.1),
                    );
                    store_both(device, &kept, tiles - 1);
                }
            }
        }

        impl<Count: AxisName, Width: AxisName, Head: AxisName, Chips: M, Q: M, L, P>
            crate::Module<(Live<(&L, &L), Count>, (&mut L, &mut L))>
            for Strips<Count, Width, Head, P, Chips, Q>
        where
            L: Layout<Count, Width, Head, Chips, Order = Q>,
            P: Both<Width, Head, Chips, Q>,
        {
            type Output = ();

            fn forward(
                &self,
                device: &mut Device,
                (inputs, outputs): (Live<(&L, &L), Count>, (&mut L, &mut L)),
            ) {
                let pass = &self.1;
                type Two<Width, Head, Chips, Q> = (
                    Tile<bf16, Width, Head, Chips, Q>,
                    Tile<bf16, Width, Head, Chips, Q>,
                );
                let (first_tile, tiles) = inputs.groups::<Strip<Width, Head>>();
                if tiles == 0 {
                    return;
                }
                let both_to_dm =
                    |device: &mut Device, at: usize, both: &mut Two<Width, Head, Chips, Q>| {
                        inputs.value().0.to_dm(device, first_tile + at, &mut both.0);
                        inputs.value().1.to_dm(device, first_tile + at, &mut both.1);
                    };
                let (first_out, second_out) = outputs;
                let mut store_both =
                    |device: &mut Device, both: &Two<Width, Head, Chips, Q>, at: usize| {
                        first_out.store(device, &both.0, first_tile + at);
                        second_out.store(device, &both.1, first_tile + at);
                    };
                let mut first: Two<Width, Head, Chips, Q> = (DmTensor::new(), DmTensor::new());
                let mut second: Two<Width, Head, Chips, Q> = (DmTensor::new(), DmTensor::new());
                let mut kept: Two<Width, Head, Chips, Q> = (DmTensor::new(), DmTensor::new());
                let mut held: Two<Width, Head, Chips, Q> = (DmTensor::new(), DmTensor::new());
                both_to_dm(device, 0, &mut first);
                if tiles > 1 {
                    both_to_dm(device, 1, &mut second);
                }
                for pair in 0..tiles / 2 {
                    let at = 2 * pair;
                    pass.apply(
                        device,
                        (&first.0, &first.1),
                        first_tile + at,
                        (&mut kept.0, &mut kept.1),
                    );
                    both_to_dm(device, (at + 2).min(tiles - 1), &mut first);
                    store_both(device, &kept, at);
                    pass.apply(
                        device,
                        (&second.0, &second.1),
                        first_tile + at + 1,
                        (&mut held.0, &mut held.1),
                    );
                    both_to_dm(device, (at + 3).min(tiles - 1), &mut second);
                    store_both(device, &held, at + 1);
                }
                if tiles % 2 == 1 {
                    pass.apply(
                        device,
                        (&first.0, &first.1),
                        first_tile + tiles - 1,
                        (&mut kept.0, &mut kept.1),
                    );
                    store_both(device, &kept, tiles - 1);
                }
            }
        }

        /// The head norm's operands.
        struct Normalize<Width: AxisName, Head: AxisName, Chips: M> {
            weight: VrfTensor<f32, Chips, Half<Width, Head>, Slices<Width, Head>, m![Head]>,
            epsilon: VrfTensor<f32, Chips, Half<Width, Head>, Slices<Width, Head>, m![1 # 8]>,
        }

        impl<Width: AxisName, Head: AxisName, Chips: M, Q: M> Pass<Width, Head, Chips, Q>
            for Normalize<Width, Head, Chips>
        {
            fn apply(
                &self,
                device: &mut Device,
                rows: &Tile<bf16, Width, Head, Chips, Q>,
                _: usize,
                normalized: &mut Tile<bf16, Width, Head, Chips, Q>,
            ) {
                let mean: Statistic<Width, Head, Chips, Q> = Fold::<
                    { Monoid::Sum },
                    Statistic<Width, Head, Chips, Q>,
                    Along<Head, super::Norm<Q, Head>, m![{ Q }]>,
                >::on(
                    Main,
                    |x| x.narrow().square(),
                    |sum| sum.div(const { Head::SIZE as f32 }).pad().plus(0.0f32),
                )
                .forward(device, rows.view());
                let inverse: RowOperand<Width, Head, Chips, Q> =
                    Map::<VrfTensor<f32, _, _, _, _>, Packets<m![{ Q }], m![1 # 8]>>::on(
                        Sub,
                        |x| x.first().add(&self.epsilon).rsqrt().pad(),
                    )
                    .forward(&mut *device, mean.view());
                Map::<Tile<bf16, Width, Head, Chips, Q>, super::Norm<Q, Head>>::on(Main, |x| {
                    x.narrow().mul(&inverse).mul1(&self.weight).widen()
                })
                .forward(device, (rows.view(), normalized.view_mut()));
            }
        }

        /// Every head row of `input` normalized by its RMS and the shared head weight.
        impl<
            Head: AxisName,
            Width: AxisName,
            Count: AxisName,
            Chips: M,
            Parameter,
            Epsilon,
            const EPSILON: usize,
            Rotated,
        > crate::Module<&Major<Count, Width, Head, Chips>>
            for HeadNorm<Head, Chips, Parameter, Epsilon, EPSILON, Rotated>
        where
            Parameter: Borrow<HbmTensor<f32, Chips, m![Head]>>,
            Epsilon: Borrow<HbmTensor<f32, Chips, m![1]>>,
        {
            type Output = Major<Count, Width, Head, Chips>;

            fn forward(
                &self,
                device: &mut Device,
                input: &Major<Count, Width, Head, Chips>,
            ) -> Self::Output {
                let (weight, epsilon): (
                    &HbmTensor<f32, Chips, m![Head]>,
                    &HbmTensor<f32, Chips, m![1]>,
                ) = (self.weight.borrow(), self.epsilon.borrow());
                let weight: DmTensor<f32, Chips, Half<Width, Head>, Slices<Width, Head>, m![Head]> =
                    weight.to_dm(&mut device.tdma);
                let weight = Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new()
                    .forward(device, weight.view());
                let epsilon: DmTensor<
                    f32,
                    Chips,
                    Half<Width, Head>,
                    Slices<Width, Head>,
                    m![1 # 8],
                > = epsilon.view().pad::<m![1 # 8]>().to_dm(&mut device.tdma);
                let epsilon = Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new()
                    .forward(device, epsilon.view());
                let mut output = HbmTensor::new();
                Strips::<Count, Width, Head, _, Chips, Columns<Width, Head>>(
                    PhantomData,
                    Normalize { weight, epsilon },
                )
                .forward(device, (input, &mut output));
                output
            }
        }

        /// Gain-then-divide normalization for head-major rows.
        struct Divide<Gain, Epsilon> {
            weight: Gain,
            epsilon: Epsilon,
        }

        impl<Width: AxisName, Head: AxisName, Chips: M, Q: M, Gain, Epsilon>
            Pass<Width, Head, Chips, Q> for Divide<Gain, Epsilon>
        where
            Gain: Copy
                + IntoBranchedOperand<
                    f32,
                    VeTensorShape<
                        Chips,
                        Half<Width, Head>,
                        Slices<Width, Head>,
                        m![{ m![{ Q }, Head / 8] }, { m![Head % 8] } / 4],
                        m![{ m![Head % 8] } % 4],
                    >,
                > + StashTransition<Fresh, f32, { stage::Way::Way4 }, Next = Fresh>,
            Epsilon: Copy
                + IntoBranchedOperand<
                    f32,
                    VeTensorShape<
                        Chips,
                        Half<Width, Head>,
                        Slices<Width, Head>,
                        m![{ Q }],
                        m![{ m![1 # 8] } % 4],
                    >,
                > + StashTransition<Fresh, f32, { stage::Way::Way4 }, Next = Fresh>,
        {
            fn apply(
                &self,
                device: &mut Device,
                rows: &Tile<bf16, Width, Head, Chips, Q>,
                _: usize,
                normalized: &mut Tile<bf16, Width, Head, Chips, Q>,
            ) {
                let mean: Statistic<Width, Head, Chips, Q> = Fold::<
                    { Monoid::Sum },
                    Statistic<Width, Head, Chips, Q>,
                    Along<Head, super::Norm<Q, Head>, m![{ Q }]>,
                >::on(
                    Main,
                    |x| x.narrow().square(),
                    |sum| sum.div(const { Head::SIZE as f32 }).pad().plus(0.0f32),
                )
                .forward(device, rows.view());
                let rms: RowOperand<Width, Head, Chips, Q> =
                    Map::<VrfTensor<f32, _, _, _, _>, Packets<m![{ Q }], m![1 # 8]>>::on(
                        Sub,
                        |x| x.first().add(self.epsilon).sqrt().pad(),
                    )
                    .forward(&mut *device, mean.view());
                Map::<
                    DmTensor<bf16, _, _, _, m![1]>,
                    Packets<m![{ Q }, Head / 8], m![Head % 8]>,
                >::on(Main, |x| x.narrow().mul(self.weight).div(&rms).widen())
                .forward(&mut *device, (rows.view(), normalized.view_mut()));
            }
        }

        impl<Head: AxisName, Width: AxisName, Count: AxisName, Chips: M, const EPSILON: usize>
            crate::Module<&Major<Count, Width, Head, Chips>> for UnitDivision<Head, EPSILON>
        {
            type Output = Major<Count, Width, Head, Chips>;

            fn forward(
                &self,
                device: &mut Device,
                input: &Major<Count, Width, Head, Chips>,
            ) -> Self::Output {
                let mut output = HbmTensor::new();
                Strips::<Count, Width, Head, _, Chips, Columns<Width, Head>>(
                    PhantomData,
                    Divide {
                        weight: 1.0_f32,
                        epsilon: f32::from(crate::tensor::scalar::F32::<EPSILON>),
                    },
                )
                .forward(device, (Live::<(), Count>::all().with(input), &mut output));
                output
            }
        }
    }
}

impl<D: Scalar, W: AxisName, R: AxisName, H: AxisName>
    Module<&(Rows<D, R, W>, Rows<D, R, W>, Rows<D, R, W>)> for Attention<PhantomData<H>, Scale>
{
    type Output = Rows<D, R, W>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value): &(Rows<D, R, W>, Rows<D, R, W>, Rows<D, R, W>),
    ) -> Self::Output {
        self.forward(device, (query, key, value))
    }
}

impl<'k, 'v, D: Scalar, W: AxisName, K: AxisName, Q: AxisName, H: AxisName>
    Module<(
        &Rows<D, Q, W>,
        &&'k RowStorage<K, D>,
        &&'v RowStorage<K, D>,
        &Read<'_>,
    )> for Attention<PhantomData<H>, Scale>
{
    type Output = Rows<D, Q, W>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &Rows<D, Q, W>,
            &&'k RowStorage<K, D>,
            &&'v RowStorage<K, D>,
            &Read<'_>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                H::SIZE > 0
                    && W::SIZE > 0
                    && W::SIZE % H::SIZE == 0
                    && K::SIZE > 0
                    && K::SIZE % (W::SIZE / H::SIZE) == 0
                    && W::SIZE % K::SIZE == 0
            );
        }
        todo!(
            "NPU indexed attention over the first count physical offsets; bias is query-major, empty/all-masked rows return zero, chunks share one softmax denominator"
        )
    }
}

impl<D: Scalar, W: AxisName, K: AxisName, Q: AxisName, H: AxisName>
    Module<(&Rows<D, Q, W>, &KeyValue<RowStorage<K, D>>, &Read<'_>)>
    for Attention<PhantomData<H>, Scale>
{
    type Output = Rows<D, Q, W>;

    fn forward(
        &self,
        device: &mut Device,
        (query, cache, read): (&Rows<D, Q, W>, &KeyValue<RowStorage<K, D>>, &Read<'_>),
    ) -> Self::Output {
        self.forward(device, (query, &&cache.0, &&cache.1, read))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::functional::attention::flash::{
        Head as Dims, KeyCount, Span as KeySpan, Visible,
    };
    use crate::ops::functional::linear::Linear;
    use crate::ops::functional::normalization::tests::random;
    use crate::tensor::Weight;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;
    use std::f32::consts::FRAC_1_SQRT_2;

    struct Fixture;

    axes![
        Head = 128,
        Width = 7168,
        Count = 512,
        Shard = 1792,
        Sharded = 2048,
        TileWidth = 2048,
        ShortHead = 64
    ];

    axes![
        Input = 5376,
        Bundle = 128,
        Double = 256,
        Query = 7168,
        Local = 1792
    ];

    impl Fixture {
        async fn fused_parts<R: AxisName, W: AxisName>() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(project_joint.topology());
            let weight = HostTensor::<bf16, m![{ Symbol<Joint<W>> }, Input]>::from_vec(random(
                Joint::<W>::SIZE * Input::SIZE,
                7,
            ))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let rows: Rows<bf16, R, Input> =
                HostTensor::<bf16, m![R, Input]>::from_vec(random(R::SIZE * Input::SIZE, 11))
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
            let projection = Projection::new(Linear::new(Weight::new(weight)));
            let whole: Vec<bf16> = launch(project_joint, (&mut device, &projection, &rows))
                .await
                .unwrap()
                .to_host::<m![R, { Symbol<Joint<W>> }]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let (query, key, value): (Rows<bf16, R, W>, Rows<bf16, R, W>, Rows<bf16, R, W>) =
                launch(project_parts, (&mut device, &projection, &rows))
                    .await
                    .unwrap();
            for (part, rows) in [query, key, value].into_iter().enumerate() {
                let got = rows
                    .to_host::<m![R, W]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                for (at, value) in got.iter().enumerate() {
                    let (row, column) = (at / W::SIZE, at % W::SIZE);
                    let want = whole[row * Joint::<W>::SIZE + part * W::SIZE + column];
                    assert_eq!(
                        value.to_bits(),
                        want.to_bits(),
                        "part {part} row {row} column {column}"
                    );
                }
            }
        }
    }

    impl Fixture {
        async fn heads_normalize_alone<Width: AxisName, Count: AxisName, Head: AxisName>() {
            let _lease = DEVICE.lock().await;
            let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
            let inputs: Vec<bf16> = random(Count::SIZE * Width::SIZE, 0x2545_f491_4f6c_dd1d)
                .iter()
                .enumerate()
                .map(|(index, v)| {
                    bf16::from_f32(v.to_f32() * (1 << (index / Head::SIZE % 10)) as f32)
                })
                .collect();
            let weight: Vec<f32> = random(Head::SIZE, 0x9e37_79b9_7f4a_7c15)
                .iter()
                .map(|v| v.to_f32())
                .collect();
            let norm = HeadNorm {
                weight: HostTensor::<f32, m![Head]>::from_vec(weight.clone())
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                epsilon: HostTensor::<f32, m![1]>::from_vec(vec![1e-5])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                head: PhantomData,
            };
            let input = HostTensor::<bf16, m![Count, Width]>::from_vec(inputs.clone())
                .to_hbm::<m![1], m![Count, Width]>(&mut device.pdma)
                .await
                .unwrap();
            let row_major = launch(normalized, (&mut device, &norm, &input))
                .await
                .unwrap()
                .to_host::<m![Count, Width]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let major = HostTensor::<bf16, m![Count, Width]>::from_vec(inputs.clone())
                .to_hbm::<m![1], m![Width / ({ Symbol<Head> }), Count, Width % ({ Symbol<Head> })]>(
                    &mut device.pdma,
                )
                .await
                .unwrap();
            let ordinary = launch(normalized_major, (&mut device, &norm, &major))
                .await
                .unwrap();
            let outputs = vec![
                row_major,
                ordinary
                    .to_host::<m![Count, Width]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec(),
            ];
            for (variant, output) in outputs.iter().enumerate() {
                for (head, values) in inputs.chunks_exact(Head::SIZE).enumerate() {
                    let mean = values
                        .iter()
                        .map(|v| f64::from(v.to_f32()).powi(2))
                        .sum::<f64>()
                        / Head::SIZE as f64;
                    let inverse = 1.0 / (mean + 1e-5).sqrt();
                    for (dim, value) in values.iter().enumerate() {
                        let expected = f64::from(value.to_f32()) * inverse * f64::from(weight[dim]);
                        let got = f64::from(output[head * Head::SIZE + dim].to_f32());
                        assert!(
                            (got - expected).abs() <= expected.abs() / 128.0 + 1e-3,
                            "variant {variant} row {} head {} dim {dim}: {got} vs {expected}",
                            head / (Width::SIZE / Head::SIZE),
                            head % (Width::SIZE / Head::SIZE),
                        );
                    }
                }
            }
        }
    }

    #[device(chip = 1)]
    fn project_joint<R: AxisName, W: AxisName>(
        device: &mut Device,
        projection: &Projection<Linear<Input, Joint<W>>, Head>,
        rows: &Rows<bf16, R, Input>,
    ) -> Rows<bf16, R, Joint<W>> {
        Module::forward(&projection.0, device, rows)
    }

    #[device(chip = 1)]
    fn project_parts<R: AxisName, W: AxisName>(
        device: &mut Device,
        projection: &Projection<Linear<Input, Joint<W>>, Head>,
        rows: &Rows<bf16, R, Input>,
    ) -> (Rows<bf16, R, W>, Rows<bf16, R, W>, Rows<bf16, R, W>) {
        Module::forward(projection, device, rows)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn fused_parts_are_the_joint_columns() {
        Fixture::fused_parts::<Bundle, Query>().await;
        Fixture::fused_parts::<Double, Local>().await;
    }

    #[device(chip = 1)]
    fn normalized<W: AxisName, C: AxisName, H: AxisName>(
        device: &mut Device,
        norm: &HeadNorm<H>,
        input: &Rows<bf16, C, W>,
    ) -> Rows<bf16, C, W> {
        Module::forward(norm, device, input)
    }

    #[device(chip = 1)]
    fn normalized_major<W: AxisName, C: AxisName, H: AxisName>(
        device: &mut Device,
        norm: &HeadNorm<H>,
        input: &heads::tiles::Major<C, W, H, m![1]>,
    ) -> heads::tiles::Major<C, W, H, m![1]> {
        Module::forward(norm, device, input)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn normalizes_each_head_alone() {
        Fixture::heads_normalize_alone::<Width, Count, Head>().await;
        Fixture::heads_normalize_alone::<Shard, Sharded, Head>().await;
        Fixture::heads_normalize_alone::<TileWidth, Sharded, ShortHead>().await;
    }
}
