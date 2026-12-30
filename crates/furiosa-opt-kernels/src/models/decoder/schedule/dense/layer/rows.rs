//! How a layer's rows lie over clusters, slices and a slice's memory, `R` rows a tile.

use super::*;

pub(super) type ActS<D, R> =
    m![R / 8 # ({ <D as Spec>::RowsPad }), { Symbol<Hidden<D>> } / ({ <D as Spec>::RowsIn })];
pub(super) type Act<D, R> = DmTensor<
    bf16,
    Chip,
    ClRep,
    ActS<D, R>,
    m![R % 8, { Symbol<Hidden<D>> } % ({ <D as Spec>::RowsIn })],
>;
/// The residual stream, which takes each branch without rounding.
pub(super) type Residual<D, R> = DmTensor<
    f32,
    Chip,
    ClRep,
    ActS<D, R>,
    m![R % 8, { Symbol<Hidden<D>> } % ({ <D as Spec>::RowsIn })],
>;
pub(super) type NormGain<D, R> =
    DmTensor<bf16, Chip, ClRep, ActS<D, R>, m![{ Symbol<Hidden<D>> } % ({ <D as Spec>::RowsIn })]>;

/// A tile's rows in every slice that multiplies `In` of their features, as its register holds them.
pub(super) type Spread<R, C, S, In> = DmTensor<bf16, Chip, C, S, m![R % 8, R / 8, { In }]>;
pub(super) type RowTrf<R, C, S, In> = TrfTensor<bf16, Chip, C, S, m![R % 8], m![R / 8, { In }]>;

/// The query heads as their projection leaves them.
pub(crate) type QProduct<D, R> = DmTensor<
    bf16,
    Chip,
    ClQ,
    m![
        1 # ({ <D as Spec>::HeadsPad }),
        { <D as Spec>::QuerySplit },
        R / 8 # ({ Symbol<Hidden<D>> } / ({ <D as Spec>::HeadsIn }))
    ],
    m![R % 8, { <D as Spec>::QueryOut }],
>;
pub(super) type QStoreS<D, R> = m![
    1 # ({ <D as Spec>::HeadsPad }),
    KvHeads % 4,
    { Symbol<Groups<D>> },
    R / 8 # ({ <D as Spec>::HeadRows })
];
pub(super) type KvStoreS<D, R> = m![
    1 # ({ <D as Spec>::KeysPad }),
    KvHeads % 4,
    R / 8 # ({ Symbol<Hidden<D>> } / ({ <D as Spec>::KeysIn }))
];
pub(super) type QStore<D, R> = DmTensor<bf16, Chip, ClQ, QStoreS<D, R>, m![R % 8, Head]>;
pub(crate) type KvStore<D, R> = DmTensor<bf16, Chip, ClQ, KvStoreS<D, R>, m![R % 8, Head]>;

/// Rows of the hidden width as the output projection leaves them.
pub(crate) type Projected<D, R> = DmTensor<
    bf16,
    Chip,
    ClO<D>,
    m![
        1 # ({ <D as Spec>::OutputPad }),
        { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::HiddenHalf> }) / ({ Symbol<<D as Spec>::OPart> }),
        R / 8 # ({ Symbol<QWidth<D>> } / ({ <D as Spec>::OutputIn }))
    ],
    m![R % 8, { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::OPart> })],
>;

type HeadsInput<D> = m![{ Symbol<Hidden<D>> } % ({ <D as Spec>::HeadsIn })];
type KeysInput<D> = m![{ Symbol<Hidden<D>> } % ({ <D as Spec>::KeysIn })];
type OutputInput<D> = m![{ Symbol<QWidth<D>> } % ({ <D as Spec>::OutputIn })];
type GateInput<D> = m![{ Symbol<Hidden<D>> } % ({ <D as Spec>::MlpIn })];
type DownInput<D> = m![{ Symbol<Intermediate<D>> } % ({ <D as Spec>::DownIn })];
pub(super) type QueryRows<D, R> = Spread<R, ClQ, QueryS<D>, HeadsInput<D>>;
pub(super) type KeyRows<D, R> = Spread<R, ClQ, KeyS<D>, KeysInput<D>>;
pub(super) type OutputRows<D, R> = Spread<R, ClO<D>, OutputS<D>, OutputInput<D>>;
pub(super) type GateRows<D, R> = Spread<R, ClInter<D>, GateS<D>, GateInput<D>>;
pub(super) type DownRows<D, R> = Spread<R, ClO<D>, DownWS<D>, DownInput<D>>;
pub(crate) type QueryTrf<D, R> = RowTrf<R, ClQ, QueryS<D>, HeadsInput<D>>;
pub(crate) type KeyTrf<D, R> = RowTrf<R, ClQ, KeyS<D>, KeysInput<D>>;
pub(crate) type OutputTrf<D, R> = RowTrf<R, ClO<D>, OutputS<D>, OutputInput<D>>;
pub(crate) type GateTrf<D, R> = RowTrf<R, ClInter<D>, GateS<D>, GateInput<D>>;
pub(crate) type DownTrf<D, R> = RowTrf<R, ClO<D>, DownWS<D>, DownInput<D>>;
/// `Tiles` row tiles of the gated product.
pub(super) type InterHbm<D, R, Tiles> =
    HbmTensor<bf16, Chip, m![{ Tiles }, R, { Symbol<Intermediate<D>> }]>;
/// A row tile of it to read, and one to write an output tile at a time.
pub(super) type InterRead<D, R, Tiles> =
    m![{ Tiles } = 1 # ({ Tiles }), R, { Symbol<Intermediate<D>> }];
pub(super) type InterRow<D, R, Tiles> =
    m![{ Tiles } = 1 #{!} ({ Tiles }), R, { Symbol<Intermediate<D>> }];
pub(super) type InterTiles<D> = m![
    { Symbol<Intermediate<D>> } % ({ Symbol<<D as Spec>::InterPart> })
        / ({ Symbol<<D as Spec>::InterTile> })
];
pub(super) type InterPlace<D, R, Tiles> = m![
    { Tiles } = 1 #{!} ({ Tiles }),
    R,
    { Symbol<Intermediate<D>> } / ({ Symbol<<D as Spec>::InterPart> }),
    { InterTiles<D> }
        = 1 #{!} ({ Symbol<<D as Spec>::InterPart> } / ({ Symbol<<D as Spec>::InterTile> })),
    { Symbol<Intermediate<D>> } % ({ Symbol<<D as Spec>::InterTile> })
];
/// One output tile of the gate, of the up projection, or of their gated product.
pub(crate) type MlpOut<D, R> = DmTensor<
    bf16,
    Chip,
    ClInter<D>,
    m![
        1 # ({ <D as Spec>::GatePad }),
        { Symbol<Intermediate<D>> } % ({ Symbol<<D as Spec>::InterHalf> }) / ({ Symbol<<D as Spec>::InterPart> }),
        R / 8 # ({ Symbol<Hidden<D>> } / ({ <D as Spec>::MlpIn }))
    ],
    m![R % 8, { Symbol<Intermediate<D>> } % ({ Symbol<<D as Spec>::InterTile> })],
>;

pub(super) type DownS<D, R> = m![
    { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::HiddenHalf> }) / ({ Symbol<<D as Spec>::DownPart> }),
    R / 8 # ({ Symbol<Intermediate<D>> } / ({ <D as Spec>::DownIn }))
];
/// The down projection's rows, `Tiles` of them, whole once each output tile wrote its share.
pub(super) type DownOut<D, R, Tiles> = DmTensor<
    bf16,
    Chip,
    ClO<D>,
    DownS<D, R>,
    m![
        { Tiles },
        { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::DownPart> }) / ({ Symbol<<D as Spec>::DownTile> }),
        R % 8,
        { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::DownTile> })
    ],
>;

/// A row tile of them to read, and one to write an output tile at a time.
pub(super) type LoweredRead<D, R, Tiles> = m![
    { Tiles } = 1 # ({ Tiles }),
    { DownTiles<D> },
    R % 8,
    { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::DownTile> })
];
pub(super) type LoweredRow<D, R, Tiles> = m![
    { Tiles } = 1 #{!} ({ Tiles }),
    { DownTiles<D> },
    R % 8,
    { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::DownTile> })
];
pub(super) type DownTiles<D> = m![
    { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::DownPart> })
        / ({ Symbol<<D as Spec>::DownTile> })
];
pub(super) type LoweredPlace<D, R, Tiles> = m![
    { Tiles } = 1 #{!} ({ Tiles }),
    { DownTiles<D> }
        = 1 #{!} ({ Symbol<<D as Spec>::DownPart> } / ({ Symbol<<D as Spec>::DownTile> })),
    R % 8,
    { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::DownTile> })
];

/// One output tile of the down projection's rows.
pub(crate) type Lowered<D, R> = DmTensor<
    bf16,
    Chip,
    ClO<D>,
    DownS<D, R>,
    m![R % 8, { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::DownTile> })],
>;
pub(super) type AddedRows<D, R> = VrfTensor<
    f32,
    Chip,
    ClRep,
    ActS<D, R>,
    m![R % 8, { Symbol<Hidden<D>> } % ({ <D as Spec>::RowsIn })],
>;

/// The rows a tile of a launch of more than 16 holds, and the tiles of the capacity.
pub(super) type Wide<D> = <D as Spec>::Wide;
pub(super) type WideTiles<D> = m![{ Symbol<Capacity> } / ({ Symbol<Wide<D>> })];

/// The row tiles and one more, which the last down projection's last trip loads ahead in vain.
#[derive(Clone, Debug)]
pub(super) struct Places<C, W>(PhantomData<fn() -> (C, W)>);

impl<C: AxisName, W: AxisName> AxisName for Places<C, W> {
    const NAME: Ident = Ident::new("Places");
    const SIZE: usize = C::SIZE / W::SIZE + 1;
}

pub(super) type WidePlaces<D> = m![{ Symbol<Places<Capacity, Wide<D>>> }];
