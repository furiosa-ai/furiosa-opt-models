//! The steps of a layer over one tile of `R` rows.

use super::*;

pub(super) type ActS<R> = m![R / 8 # ({ RowsPad }), Hidden / ({ RowsIn })];
pub(super) type Act<R> = DmTensor<bf16, Chip, ClRep, ActS<R>, m![R % 8, Hidden % ({ RowsIn })]>;
/// The residual stream, which takes each branch without rounding.
pub(super) type Residual<R> = DmTensor<f32, Chip, ClRep, ActS<R>, m![R % 8, Hidden % ({ RowsIn })]>;
pub(super) type NormGain<R> = DmTensor<bf16, Chip, ClRep, ActS<R>, m![Hidden % ({ RowsIn })]>;

/// A tile's rows in every slice that multiplies `In` of their features, as its register holds them.
pub(super) type Spread<R, C, S, In> = DmTensor<bf16, Chip, C, S, m![R % 8, R / 8, { In }]>;
pub(super) type RowTrf<R, C, S, In> = TrfTensor<bf16, Chip, C, S, m![R % 8], m![R / 8, { In }]>;

/// The query heads as their projection leaves them.
pub(super) type QProduct<R> = DmTensor<
    bf16,
    Chip,
    ClQ,
    m![1 # ({ HeadsPad }), { QuerySplit }, R / 8 # (Hidden / ({ HeadsIn }))],
    m![R % 8, { QueryOut }],
>;
pub(super) type QStoreS<R> = m![1 # ({ HeadsPad }), KvHeads % 4, Groups, R / 8 # ({ HeadRows })];
pub(super) type KvStoreS<R> = m![1 # ({ KeysPad }), KvHeads % 4, R / 8 # (Hidden / ({ KeysIn }))];
pub(super) type QStore<R> = DmTensor<bf16, Chip, ClQ, QStoreS<R>, m![R % 8, Head]>;
pub(super) type KvStore<R> = DmTensor<bf16, Chip, ClQ, KvStoreS<R>, m![R % 8, Head]>;

/// Rows of the hidden width as the output projection leaves them.
pub(super) type Projected<R> = DmTensor<
    bf16,
    Chip,
    ClO,
    m![1 # ({ OutputPad }), Hidden % HiddenHalf / OPart, R / 8 # (QWidth / ({ OutputIn }))],
    m![R % 8, Hidden % OPart],
>;

type HeadsInput = m![Hidden % ({ HeadsIn })];
type KeysInput = m![Hidden % ({ KeysIn })];
type OutputInput = m![QWidth % ({ OutputIn })];
type GateInput = m![Hidden % ({ MlpIn })];
type DownInput = m![Intermediate % ({ DownIn })];
pub(super) type QueryRows<R> = Spread<R, ClQ, QueryS, HeadsInput>;
pub(super) type KeyRows<R> = Spread<R, ClQ, KeyS, KeysInput>;
pub(super) type OutputRows<R> = Spread<R, ClO, OutputS, OutputInput>;
pub(super) type GateRows<R> = Spread<R, ClInter, GateS, GateInput>;
pub(super) type DownRows<R> = Spread<R, ClO, DownWS, DownInput>;
pub(super) type QueryTrf<R> = RowTrf<R, ClQ, QueryS, HeadsInput>;
pub(super) type KeyTrf<R> = RowTrf<R, ClQ, KeyS, KeysInput>;
pub(super) type OutputTrf<R> = RowTrf<R, ClO, OutputS, OutputInput>;
pub(super) type GateTrf<R> = RowTrf<R, ClInter, GateS, GateInput>;
pub(super) type DownTrf<R> = RowTrf<R, ClO, DownWS, DownInput>;
/// `Tiles` row tiles of the gated product.
pub(super) type InterHbm<R, Tiles> = HbmTensor<bf16, Chip, m![{ Tiles }, R, Intermediate]>;
/// One output tile of the gate, of the up projection, or of their gated product.
pub(super) type MlpOut<R> = DmTensor<
    bf16,
    Chip,
    ClInter,
    m![1 # ({ GatePad }), Intermediate % InterHalf / InterPart, R / 8 # (Hidden / ({ MlpIn }))],
    m![R % 8, Intermediate % InterTile],
>;

pub(super) type DownS<R> =
    m![Hidden % HiddenHalf / DownPart, R / 8 # (Intermediate / ({ DownIn }))];
/// The down projection's rows, `Tiles` of them, whole once each output tile wrote its share.
pub(super) type DownOut<R, Tiles> = DmTensor<
    bf16,
    Chip,
    ClO,
    DownS<R>,
    m![
        { Tiles },
        Hidden % DownPart / DownTile,
        R % 8,
        Hidden % DownTile
    ],
>;

type LoweredTile<R, Tiles> = m![
    { Tiles } = 1 #{!} ({ Tiles }),
    Hidden % DownPart / DownTile = 1 #{!} (DownPart / DownTile),
    R % 8,
    Hidden % DownTile
];

/// One output tile of the down projection's rows.
pub(super) type Lowered<R> = DmTensor<bf16, Chip, ClO, DownS<R>, m![R % 8, Hidden % DownTile]>;
type AddedRows<R> = VrfTensor<f32, Chip, ClRep, ActS<R>, m![R % 8, Hidden % ({ RowsIn })]>;

/// Layer `layer`'s steps over a tile of `R` rows, and the constants that restore its weights.
pub(super) struct Steps<'a, R> {
    constants: &'a Constants,
    layer: usize,
    rows: PhantomData<fn() -> R>,
}

impl<'a, R: AxisName> Steps<'a, R> {
    pub(super) const fn new(constants: &'a Constants, layer: usize) -> Self {
        Self {
            constants,
            layer,
            rows: PhantomData,
        }
    }

    /// Where the launch holds what restoring this layer's `kind` reads.
    #[inline]
    pub(super) fn entry(&self, kind: Kind) -> usize {
        kind as usize * DEPTH + self.layer
    }

    /// `rows` by the weight of `kind`.
    #[inline]
    pub(super) fn multiply<Dst, Rows, W>(
        &self,
        device: &mut Device,
        rows: &Rows,
        weight: &W,
        kind: Kind,
    ) -> Dst
    where
        Multiply<Dst>: for<'w> Module<(&'w Rows, &'w W, &'w Constants, usize), Output = Dst>,
    {
        let args = (rows, weight, self.constants, self.entry(kind));
        Multiply::<Dst>::new().forward(device, args)
    }

    /// The registers of a tile's rows that the head projections multiply.
    #[inline]
    pub(super) fn fill_heads(
        &self,
        device: &mut Device,
        query: &QueryRows<R>,
        key: &Apart<KeyRows<R>>,
    ) -> (QueryTrf<R>, Apart<KeyTrf<R>>) {
        let query = Fill::<QueryTrf<R>>::new().forward(device, query);
        let key = apart_from(device, key, |device, rows| {
            Fill::<KeyTrf<R>>::new().forward(device, rows)
        });
        (query, key)
    }

    /// A tile's query, key and value heads, the first two normalized and rotated.
    #[inline]
    pub(super) fn heads<Q, K>(
        &self,
        device: &mut Device,
        (query, key): &(QueryTrf<R>, Apart<KeyTrf<R>>),
        (w_q, w_k, w_v): &(Q, K, K),
        (gain_q, gain_k): &(HeadGain<QStoreS<R>>, HeadGain<KvStoreS<R>>),
        ((low, high), tile): ((&RotHbm, &RotHbm), usize),
    ) -> (QStore<R>, KvStore<R>, KvStore<R>)
    where
        Multiply<QProduct<R>>:
            for<'w> Module<(&'w QueryTrf<R>, &'w Q, &'w Constants, usize), Output = QProduct<R>>,
        Multiply<KvStore<R>>:
            for<'w> Module<(&'w KeyTrf<R>, &'w K, &'w Constants, usize), Output = KvStore<R>>,
    {
        let key = key_register(query, key);
        let q: QProduct<R> = self.multiply(device, query, w_q, Kind::Query);
        let q: QStore<R> = split_heads(device, q);
        let k: KvStore<R> = self.multiply(device, key, w_k, Kind::Key);
        let v: KvStore<R> = self.multiply(device, key, w_v, Kind::Value);
        let q = normalize_head(device, q, gain_q);
        let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, tile));
        let k = normalize_head(device, k, gain_k);
        let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, tile));
        (q, k, v)
    }

    /// The attended rows projected to the hidden width.
    #[inline]
    pub(super) fn output<W>(&self, device: &mut Device, rows: &OutputTrf<R>, weight: &W) -> Act<R>
    where
        Multiply<Projected<R>>:
            for<'w> Module<(&'w OutputTrf<R>, &'w W, &'w Constants, usize), Output = Projected<R>>,
    {
        let rows: Projected<R> = self.multiply(device, rows, weight, Kind::Output);
        Move::<Act<R>>::new().forward(device, &rows)
    }

    /// `residual + rows`.
    #[inline]
    pub(super) fn add(
        &self,
        device: &mut Device,
        residual: &Residual<R>,
        rows: &Act<R>,
    ) -> Residual<R> {
        let rows = Fill::<AddedRows<R>>::new().forward(device, rows);
        Target::<Add, Residual<R>>::default().forward(device, (residual, &rows))
    }

    /// `silu(gate(rows)) * up(rows)` of one output tile.
    #[inline]
    pub(super) fn gated<W>(
        &self,
        device: &mut Device,
        rows: &GateTrf<R>,
        (gate, up): &(W, W),
    ) -> MlpOut<R>
    where
        Multiply<MlpOut<R>>:
            for<'w> Module<(&'w GateTrf<R>, &'w W, &'w Constants, usize), Output = MlpOut<R>>,
    {
        let gate: MlpOut<R> = self.multiply(device, rows, gate, Kind::Gate);
        let up: MlpOut<R> = self.multiply(device, rows, up, Kind::Up);
        SwiGlu.forward(device, (&gate, &up))
    }

    /// Stores output tile `tile` of row tile `at` of the gated product.
    #[inline]
    pub(super) fn store_inter<Tiles: M + Count>(
        &self,
        device: &mut Device,
        into: &mut InterHbm<R, Tiles>,
        product: &MlpOut<R>,
        (at, tile): (usize, usize),
    ) {
        let place = into
            .view_mut()
            .tile::<Tiles, 1, m![{ Tiles } = 1 #{!} ({ Tiles }), R, Intermediate]>(at)
            .tile::<m![Intermediate % InterPart / InterTile], 1, m![
                { Tiles } = 1 #{!} ({ Tiles }),
                R,
                Intermediate / InterPart,
                Intermediate % InterPart / InterTile = 1 #{!} (InterPart / InterTile),
                Intermediate % InterTile
            ]>(tile);
        product.view().to_hbm_view(&mut device.tdma, place);
    }

    /// Stores output tile `tile` of row tile `at` of the down projection.
    #[inline]
    pub(super) fn store_lowered<Tiles: M + Count>(
        &self,
        device: &mut Device,
        into: &mut DownOut<R, Tiles>,
        lowered: &Lowered<R>,
        (at, tile): (usize, usize),
    ) {
        let place = into
            .view_mut()
            .tile::<Tiles, 1, m![
                { Tiles } = 1 #{!} ({ Tiles }),
                Hidden % DownPart / DownTile,
                R % 8,
                Hidden % DownTile
            ]>(at)
            .tile::<m![Hidden % DownPart / DownTile], 1, LoweredTile<R, Tiles>>(tile);
        lowered.view().to_dm_view(&mut device.tdma, place);
    }
}
