//! The steps of a layer over one tile of `R` rows.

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
pub type QProduct<D, R> = DmTensor<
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
pub type KvStore<D, R> = DmTensor<bf16, Chip, ClQ, KvStoreS<D, R>, m![R % 8, Head]>;

/// Rows of the hidden width as the output projection leaves them.
pub type Projected<D, R> = DmTensor<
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
pub type QueryTrf<D, R> = RowTrf<R, ClQ, QueryS<D>, HeadsInput<D>>;
pub type KeyTrf<D, R> = RowTrf<R, ClQ, KeyS<D>, KeysInput<D>>;
pub type OutputTrf<D, R> = RowTrf<R, ClO<D>, OutputS<D>, OutputInput<D>>;
pub type GateTrf<D, R> = RowTrf<R, ClInter<D>, GateS<D>, GateInput<D>>;
pub type DownTrf<D, R> = RowTrf<R, ClO<D>, DownWS<D>, DownInput<D>>;
/// `Tiles` row tiles of the gated product.
pub(super) type InterHbm<D, R, Tiles> =
    HbmTensor<bf16, Chip, m![{ Tiles }, R, { Symbol<Intermediate<D>> }]>;
/// One output tile of the gate, of the up projection, or of their gated product.
pub type MlpOut<D, R> = DmTensor<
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

type LoweredTile<D, R, Tiles> = m![
    { Tiles } = 1 #{!} ({ Tiles }),
    { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::DownPart> }) / ({ Symbol<<D as Spec>::DownTile> })
        = 1 #{!} ({ Symbol<<D as Spec>::DownPart> } / ({ Symbol<<D as Spec>::DownTile> })),
    R % 8,
    { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::DownTile> })
];

/// One output tile of the down projection's rows.
pub type Lowered<D, R> = DmTensor<
    bf16,
    Chip,
    ClO<D>,
    DownS<D, R>,
    m![R % 8, { Symbol<Hidden<D>> } % ({ Symbol<<D as Spec>::DownTile> })],
>;
type AddedRows<D, R> = VrfTensor<
    f32,
    Chip,
    ClRep,
    ActS<D, R>,
    m![R % 8, { Symbol<Hidden<D>> } % ({ <D as Spec>::RowsIn })],
>;

/// Layer `layer`'s steps over a tile of `R` rows, and the constants that restore its weights.
pub(super) struct Steps<'a, D: Spec, R, M, const DEPTH: usize, const EPSILON: usize> {
    constants: &'a D::Constants,
    layer: usize,
    marker: PhantomData<fn() -> (R, M)>,
}

impl<'a, D: Spec, R: AxisName, M: Mode<D>, const DEPTH: usize, const EPSILON: usize>
    Steps<'a, D, R, M, DEPTH, EPSILON>
{
    pub(super) const fn new(constants: &'a D::Constants, layer: usize) -> Self {
        Self {
            constants,
            layer,
            marker: PhantomData,
        }
    }

    /// Where the launch holds what restoring this layer's `kind` reads.
    #[inline]
    pub(super) fn entry(&self, kind: Kind) -> usize {
        kind as usize * DEPTH + self.layer
    }

    /// The registers of a tile's rows that the head projections multiply.
    #[inline]
    pub(super) fn fill_heads(
        &self,
        device: &mut Device,
        query: &QueryRows<D, R>,
        key: &D::Apart<KeyRows<D, R>>,
    ) -> (QueryTrf<D, R>, D::Apart<KeyTrf<D, R>>) {
        let query = Fill::<QueryTrf<D, R>>::new().forward(device, query);
        let key = D::apart_from(device, key, |device, rows| {
            Fill::<KeyTrf<D, R>>::new().forward(device, rows)
        });
        (query, key)
    }

    /// A tile's query, key and value heads, the first two normalized and rotated.
    #[inline]
    pub(super) fn heads(
        &self,
        device: &mut Device,
        (query, key): &(QueryTrf<D, R>, D::Apart<KeyTrf<D, R>>),
        (w_q, w_k, w_v): &(M::ReadyQuery, M::ReadyKey, M::ReadyKey),
        (gain_q, gain_k): &(D::HeadGain<QStoreS<D, R>>, D::HeadGain<KvStoreS<D, R>>),
        ((low, high), tile): ((&RotHbm<D::Size>, &RotHbm<D::Size>), usize),
    ) -> (QStore<D, R>, KvStore<D, R>, KvStore<D, R>) {
        let key = D::key_register(query, key);
        let q = M::mul_query(device, query, w_q, self.constants, self.entry(Kind::Query));
        let q: QStore<D, R> = D::split_heads(device, q);
        let k = M::mul_key(device, key, w_k, self.constants, self.entry(Kind::Key));
        let v = M::mul_key(device, key, w_v, self.constants, self.entry(Kind::Value));
        let q = D::normalize_head::<_, _, EPSILON>(device, q, gain_q);
        let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, tile));
        let k = D::normalize_head::<_, _, EPSILON>(device, k, gain_k);
        let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, tile));
        (q, k, v)
    }

    /// The attended rows projected to the hidden width.
    #[inline]
    pub(super) fn output(
        &self,
        device: &mut Device,
        rows: &OutputTrf<D, R>,
        weight: &M::ReadyOutput,
    ) -> Act<D, R> {
        let rows = M::mul_output(
            device,
            rows,
            weight,
            self.constants,
            self.entry(Kind::Output),
        );
        Move::<Act<D, R>>::new().forward(device, &rows)
    }

    /// `residual + rows`.
    #[inline]
    pub(super) fn add(
        &self,
        device: &mut Device,
        residual: &Residual<D, R>,
        rows: &Act<D, R>,
    ) -> Residual<D, R> {
        let rows = Fill::<AddedRows<D, R>>::new().forward(device, rows);
        Target::<Add, Residual<D, R>>::default().forward(device, (residual, &rows))
    }

    /// `silu(gate(rows)) * up(rows)` of one output tile.
    #[inline]
    pub(super) fn gated(
        &self,
        device: &mut Device,
        rows: &GateTrf<D, R>,
        (gate, up): &(M::ReadyGate, M::ReadyGate),
    ) -> MlpOut<D, R> {
        let gate = M::mul_gate(device, rows, gate, self.constants, self.entry(Kind::Gate));
        let up = M::mul_gate(device, rows, up, self.constants, self.entry(Kind::Up));
        SwiGlu.forward(device, (&gate, &up))
    }

    /// `down(rows)` of one output tile.
    #[inline]
    pub(super) fn down(
        &self,
        device: &mut Device,
        rows: &DownTrf<D, R>,
        weight: &M::ReadyDown,
    ) -> Lowered<D, R> {
        M::mul_down(device, rows, weight, self.constants, self.entry(Kind::Down))
    }

    /// Stores output tile `tile` of row tile `at` of the gated product.
    #[inline]
    pub(super) fn store_inter<Tiles: furiosa_opt_std::prelude::M + Count>(
        &self,
        device: &mut Device,
        into: &mut InterHbm<D, R, Tiles>,
        product: &MlpOut<D, R>,
        (at, tile): (usize, usize),
    ) {
        let place = into
            .view_mut()
            .tile::<Tiles, 1, m![{ Tiles } = 1 #{!} ({ Tiles }), R, { Symbol<Intermediate<D>> }]>(
                at,
            )
            .tile::<
                m![{ Symbol<Intermediate<D>> } % ({ Symbol<D::InterPart> }) / ({ Symbol<D::InterTile> })],
                1,
                m![
                    { Tiles } = 1 #{!} ({ Tiles }),
                    R,
                    { Symbol<Intermediate<D>> } / ({ Symbol<D::InterPart> }),
                    { Symbol<Intermediate<D>> } % ({ Symbol<D::InterPart> }) / ({ Symbol<D::InterTile> })
                        = 1 #{!} ({ Symbol<D::InterPart> } / ({ Symbol<D::InterTile> })),
                    { Symbol<Intermediate<D>> } % ({ Symbol<D::InterTile> })
                ],
            >(tile);
        product.view().to_hbm_view(&mut device.tdma, place);
    }

    /// Stores output tile `tile` of row tile `at` of the down projection.
    #[inline]
    pub(super) fn store_lowered<Tiles: furiosa_opt_std::prelude::M + Count>(
        &self,
        device: &mut Device,
        into: &mut DownOut<D, R, Tiles>,
        lowered: &Lowered<D, R>,
        (at, tile): (usize, usize),
    ) {
        let place = into
            .view_mut()
            .tile::<Tiles, 1, m![
                { Tiles } = 1 #{!} ({ Tiles }),
                { Symbol<Hidden<D>> } % ({ Symbol<D::DownPart> }) / ({ Symbol<D::DownTile> }),
                R % 8,
                { Symbol<Hidden<D>> } % ({ Symbol<D::DownTile> })
            ]>(at)
            .tile::<
                m![{ Symbol<Hidden<D>> } % ({ Symbol<D::DownPart> }) / ({ Symbol<D::DownTile> })],
                1,
                LoweredTile<D, R, Tiles>,
            >(tile);
        lowered.view().to_dm_view(&mut device.tdma, place);
    }
}
