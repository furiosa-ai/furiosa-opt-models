//! Head rows a tile at a time, row-major or head-major, each slice 512 bytes of a row; the
//! next tile arrives, and the last one stores, while the current one computes.

use super::H;

use crate::functional::normalization::RmsNorm;
use crate::primitives::order::{Lanes as _, Packets};
use crate::primitives::reduce::Along;
use crate::primitives::{Map, Reduce, Transport, contramap, map, reduce};
use crate::tensor::{dm, hbm, live::Live, prelude::*, scalar::F32, view};
use std::marker::PhantomData;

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

pub(crate) type K<Width, Head> = Symbol<Kept<Width, Head>>;
pub(crate) type P<Width, Head> = Symbol<Slots<Width, Head>>;
pub(crate) type D<Width, Head> = Symbol<Depth<Width, Head>>;
pub(crate) type T<Width, Head> = Symbol<Strip<Width, Head>>;
pub(crate) type G<Width, Head> = Symbol<Group<Width, Head>>;
/// The tiles of a row sequence.
pub(crate) type S<Count, Width, Head> = Symbol<super::super::Pieces<Count, Strip<Width, Head>>>;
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

/// A tile of row-major rows.
type Staged<Width, Head, Chips> = Tile<bf16, Width, Head, Chips, Rows<Width, Head>>;

/// Head rows in HBM: row-major, every row its heads in order, or head-major, every head its rows in
/// order.
impl<Width: AxisName, Head: AxisName> Strip<Width, Head> {
    /// Tile `at` of `rows`, written into `tile`.
    #[inline(always)]
    pub(crate) fn stage<Count: AxisName, Chips: M>(
        device: &mut Device,
        rows: &HbmTensor<bf16, Chips, m![Count, Width]>,
        at: usize,
        tile: &mut Staged<Width, Head, Chips>,
    ) {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<
                    m![{ S<Count, Width, Head> }],
                    1,
                    m![ { S<Count, Width, Head> } = 1 # ({ S<Count, Width, Head> }), { T<Width, Head> }, { H<Width, Head> }, Head ],
                    _,
                >(
                    view::relabel::<HbmTensorView<_, Chips, Banded<Count, Width, Head>>, _>(
                        rows.view(),
                    ),
                    at,
                ),
                tile.view_mut(),
            ),
        );
    }

    /// `tile` stored as tile `at` of `rows`.
    #[inline(always)]
    pub(crate) fn store<Count: AxisName, Chips: M>(
        device: &mut Device,
        tile: &Staged<Width, Head, Chips>,
        rows: &mut HbmTensor<bf16, Chips, m![Count, Width]>,
        at: usize,
    ) {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                tile.view(),
                view::tile::<
                    m![{ S<Count, Width, Head> }],
                    1,
                    m![ { S<Count, Width, Head> } = 1 #{!} ({ S<Count, Width, Head> }), { T<Width, Head> }, { H<Width, Head> }, Head ],
                    _,
                >(
                    view::relabel::<HbmTensorViewMut<_, Chips, Banded<Count, Width, Head>>, _>(
                        rows.view_mut(),
                    ),
                    at,
                ),
            ),
        );
    }

    /// Tile `at` of head-major `rows`, written into `tile`.
    #[inline(always)]
    pub(crate) fn stage_columns<Count: AxisName, Chips: M>(
        device: &mut Device,
        rows: &Major<Count, Width, Head, Chips>,
        at: usize,
        tile: &mut Tile<bf16, Width, Head, Chips, Columns<Width, Head>>,
    ) {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<
                    m![{ S<Count, Width, Head> }],
                    1,
                    m![ { H<Width, Head> }, { S<Count, Width, Head> } = 1 # ({ S<Count, Width, Head> }), { T<Width, Head> }, Head ],
                    _,
                >(
                    view::relabel::<HbmTensorView<_, Chips, Headed<Count, Width, Head>>, _>(
                        rows.view(),
                    ),
                    at,
                ),
                tile.view_mut(),
            ),
        );
    }

    /// `tile` stored as tile `at` of head-major `rows`.
    #[inline(always)]
    pub(crate) fn store_columns<Count: AxisName, Chips: M>(
        device: &mut Device,
        tile: &Tile<bf16, Width, Head, Chips, Columns<Width, Head>>,
        rows: &mut Major<Count, Width, Head, Chips>,
        at: usize,
    ) {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                tile.view(),
                view::tile::<
                    m![{ S<Count, Width, Head> }],
                    1,
                    m![ { H<Width, Head> }, { S<Count, Width, Head> } = 1 #{!} ({ S<Count, Width, Head> }), { T<Width, Head> }, Head ],
                    _,
                >(
                    view::relabel::<HbmTensorViewMut<_, Chips, Headed<Count, Width, Head>>, _>(
                        rows.view_mut(),
                    ),
                    at,
                ),
            ),
        );
    }

    /// Every live tile from `stage` through `pass` to `store`, the next tile arriving while one
    /// computes and the tile before it storing.
    #[inline(always)]
    pub(crate) fn sweep<Count: AxisName, Chips: M, Q: M>(
        device: &mut Device,
        stage: impl Fn(&mut Device, usize, &mut Tile<bf16, Width, Head, Chips, Q>),
        pass: impl Fn(
            &mut Device,
            &Tile<bf16, Width, Head, Chips, Q>,
            usize,
            &mut Tile<bf16, Width, Head, Chips, Q>,
        ),
        mut store: impl FnMut(&mut Device, &Tile<bf16, Width, Head, Chips, Q>, usize),
        live: Live<(), Count>,
    ) {
        let (first_tile, tiles) = live.groups::<Strip<Width, Head>>();
        if tiles == 0 {
            return;
        }
        let (mut first, mut second): (
            Tile<bf16, Width, Head, Chips, Q>,
            Tile<bf16, Width, Head, Chips, Q>,
        ) = (dm(), dm());
        let (mut kept, mut held): (
            Tile<bf16, Width, Head, Chips, Q>,
            Tile<bf16, Width, Head, Chips, Q>,
        ) = (dm(), dm());
        stage(device, first_tile, &mut first);
        if tiles > 1 {
            stage(device, first_tile + 1, &mut second);
        }
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            pass(device, &first, first_tile + at, &mut kept);
            stage(device, first_tile + (at + 2).min(tiles - 1), &mut first);
            store(device, &kept, first_tile + at);
            pass(device, &second, first_tile + at + 1, &mut held);
            stage(device, first_tile + (at + 3).min(tiles - 1), &mut second);
            store(device, &held, first_tile + at + 1);
        }
        if tiles % 2 == 1 {
            pass(device, &first, first_tile + tiles - 1, &mut kept);
            store(device, &kept, first_tile + tiles - 1);
        }
    }

    /// [`Strip::sweep`] over both row-major sequences, a tile of each in turn.
    #[inline(always)]
    pub(crate) fn sweep_pair<Count: AxisName, Chips: M>(
        device: &mut Device,
        pass: impl Fn(
            &mut Device,
            (&Staged<Width, Head, Chips>, &Staged<Width, Head, Chips>),
            usize,
            (
                &mut Staged<Width, Head, Chips>,
                &mut Staged<Width, Head, Chips>,
            ),
        ),
        inputs: Live<
            (
                &HbmTensor<bf16, Chips, m![Count, Width]>,
                &HbmTensor<bf16, Chips, m![Count, Width]>,
            ),
            Count,
        >,
        outputs: (
            &mut HbmTensor<bf16, Chips, m![Count, Width]>,
            &mut HbmTensor<bf16, Chips, m![Count, Width]>,
        ),
    ) {
        let (first_tile, tiles) = inputs.groups::<Strip<Width, Head>>();
        if tiles == 0 {
            return;
        }
        let both_to_dm = |device: &mut Device, at: usize, both: &mut Both<Width, Head, Chips>| {
            Self::stage(device, inputs.value().0, first_tile + at, &mut both.0);
            Self::stage(device, inputs.value().1, first_tile + at, &mut both.1);
        };
        let (first_out, second_out) = outputs;
        let mut store_both = |device: &mut Device, both: &Both<Width, Head, Chips>, at: usize| {
            Self::store(device, &both.0, first_out, first_tile + at);
            Self::store(device, &both.1, second_out, first_tile + at);
        };
        let mut first: Both<Width, Head, Chips> = (dm(), dm());
        let mut second: Both<Width, Head, Chips> = (dm(), dm());
        let mut kept: Both<Width, Head, Chips> = (dm(), dm());
        let mut held: Both<Width, Head, Chips> = (dm(), dm());
        both_to_dm(device, 0, &mut first);
        if tiles > 1 {
            both_to_dm(device, 1, &mut second);
        }
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            pass(
                device,
                (&first.0, &first.1),
                first_tile + at,
                (&mut kept.0, &mut kept.1),
            );
            both_to_dm(device, (at + 2).min(tiles - 1), &mut first);
            store_both(device, &kept, at);
            pass(
                device,
                (&second.0, &second.1),
                first_tile + at + 1,
                (&mut held.0, &mut held.1),
            );
            both_to_dm(device, (at + 3).min(tiles - 1), &mut second);
            store_both(device, &held, at + 1);
        }
        if tiles % 2 == 1 {
            pass(
                device,
                (&first.0, &first.1),
                first_tile + tiles - 1,
                (&mut kept.0, &mut kept.1),
            );
            store_both(device, &kept, tiles - 1);
        }
    }
}

/// A tile of each of two sequences.
type Both<Width, Head, Chips> = (Staged<Width, Head, Chips>, Staged<Width, Head, Chips>);

/// Head-major rows of `Width` features, `Head` features a head.
pub(crate) type Major<Count, Width, Head, Chips = m![1]> =
    HbmTensor<bf16, Chips, m![Width / ({ Symbol<Head> }), Count, Width % ({ Symbol<Head> })]>;
type Headed<Count, Width, Head> =
    m![{ H<Width, Head> }, { S<Count, Width, Head> }, { T<Width, Head> }, Head];

/// Every head row of `input` divided by its RMS, `EPSILON` the bits of the FP32 epsilon.
impl<Head: AxisName, Width: AxisName, Count: AxisName, Chips: M, const EPSILON: usize> RmsNorm
    for (&Major<Count, Width, Head, Chips>, F32<EPSILON>)
{
    type Output = Major<Count, Width, Head, Chips>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, epsilon) = self;
        let mut output = hbm();
        let epsilon = f32::from(epsilon);
        Strip::<Width, Head>::sweep(
            device,
            |device, at, tile| Strip::stage_columns(device, input, at, tile),
            |device, rows, _, normalized| {
                type Q<Width, Head> = Columns<Width, Head>;
                let mean: Statistic<Width, Head, Chips, Q<Width, Head>> = reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Sum },
                        Statistic<Width, Head, Chips, Q<Width, Head>>,
                        Along<Head, super::Norm<Q<Width, Head>, Head>, m![{ Q<Width, Head> }]>,
                    >::on(
                        |x| x.fours().square(),
                        |sum| sum.div(const { Head::SIZE as f32 }).pad().plus(0.0f32),
                    ),
                    rows.view(),
                );
                let rms: RowOperand<Width, Head, Chips, Q<Width, Head>> = map(
                    &mut *device,
                    Map::<
                        VrfTensor<f32, _, _, _, _>,
                        Packets<m![{ Q<Width, Head> }], m![1 # 8]>,
                        { Tu::Sub },
                    >::on(|x| x.first().add(epsilon).sqrt().pad()),
                    mean.view(),
                );
                map(
                    &mut *device,
                    Map::<
                        DmTensor<bf16, _, _, _, m![1]>,
                        Packets<m![{ Q<Width, Head> }, Head / 8], m![Head % 8]>,
                    >::fours(|x| x.mul(1.0_f32).div(&rms)),
                    (rows.view(), normalized.view_mut()),
                );
            },
            |device, tile, at| Strip::store_columns(device, tile, &mut output, at),
            Live::<(), Count>::all(),
        );
        output
    }
}
