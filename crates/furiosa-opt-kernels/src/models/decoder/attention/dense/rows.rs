//! The steps of a layer over one [`RowTile`] of rows.

use super::{
    super::*,
    RowTile,
    form::{self, Multiply},
};

pub(super) type ActS = m![RowTile / 8 # ({ RowsPad }), Hidden / ({ RowsIn })];
pub(super) type Act = DmTensor<bf16, Chip, ClRep, ActS, m![RowTile % 8, Hidden % ({ RowsIn })]>;
/// The residual stream, which takes each branch without rounding.
pub(super) type Residual = DmTensor<f32, Chip, ClRep, ActS, m![RowTile % 8, Hidden % ({ RowsIn })]>;
pub(super) type NormGain = DmTensor<bf16, Chip, ClRep, ActS, m![Hidden % ({ RowsIn })]>;

/// A tile's rows in every slice that multiplies `In` of their features, as its register holds them.
pub(super) type Spread<C, S, In> = DmTensor<bf16, Chip, C, S, m![RowTile % 8, RowTile / 8, { In }]>;
pub(super) type RowTrf<C, S, In> =
    TrfTensor<bf16, Chip, C, S, m![RowTile % 8], m![RowTile / 8, { In }]>;

/// The query heads as their projection leaves them.
pub(super) type QProduct = DmTensor<
    bf16,
    Chip,
    ClQ,
    m![1 # ({ HeadsPad }), { QuerySplit }, RowTile / 8 # (Hidden / ({ HeadsIn }))],
    m![RowTile % 8, { QueryOut }],
>;
pub(super) type QStoreS = m![1 # ({ HeadsPad }), KvHeads % 4, Groups, RowTile / 8 # ({ HeadRows })];
pub(super) type KvStoreS =
    m![1 # ({ KeysPad }), KvHeads % 4, RowTile / 8 # (Hidden / ({ KeysIn }))];
pub(super) type QStore = DmTensor<bf16, Chip, ClQ, QStoreS, m![RowTile % 8, Head]>;
pub(super) type KvStore = DmTensor<bf16, Chip, ClQ, KvStoreS, m![RowTile % 8, Head]>;

/// Rows of the hidden width as the output projection leaves them.
pub(super) type Projected = DmTensor<
    bf16,
    Chip,
    ClO,
    m![1 # ({ OutputPad }), Hidden % HiddenHalf / OPart, RowTile / 8 # (QWidth / ({ OutputIn }))],
    m![RowTile % 8, Hidden % OPart],
>;

type HeadsInput = m![Hidden % ({ HeadsIn })];
type KeysInput = m![Hidden % ({ KeysIn })];
type OutputInput = m![QWidth % ({ OutputIn })];
type GateInput = m![Hidden % ({ MlpIn })];
type DownInput = m![Intermediate % ({ DownIn })];
pub(super) type QueryRows = Spread<ClQ, QueryS, HeadsInput>;
pub(super) type KeyRows = Spread<ClQ, KeyS, KeysInput>;
pub(super) type OutputRows = Spread<ClO, OutputS, OutputInput>;
pub(super) type GateRows = Spread<ClInter, GateS, GateInput>;
pub(super) type DownRows = Spread<ClO, DownWS, DownInput>;
pub(super) type QueryTrf = RowTrf<ClQ, QueryS, HeadsInput>;
pub(super) type KeyTrf = RowTrf<ClQ, KeyS, KeysInput>;
pub(super) type OutputTrf = RowTrf<ClO, OutputS, OutputInput>;
pub(super) type GateTrf = RowTrf<ClInter, GateS, GateInput>;
pub(super) type DownTrf = RowTrf<ClO, DownWS, DownInput>;
/// `Tiles` row tiles of the gated product.
pub(super) type InterHbm<Tiles> = HbmTensor<bf16, Chip, m![{ Tiles }, RowTile, Intermediate]>;
/// One output tile of the gate, of the up projection, or of their gated product.
pub(super) type MlpOut = DmTensor<
    bf16,
    Chip,
    ClInter,
    m![1 # ({ GatePad }), Intermediate % InterHalf / InterPart, RowTile / 8 # (Hidden / ({ MlpIn }))],
    m![RowTile % 8, Intermediate % InterTile],
>;

pub(super) type DownS =
    m![Hidden % HiddenHalf / DownPart, RowTile / 8 # (Intermediate / ({ DownIn }))];
/// The down projection's rows, `Tiles` of them, whole once each output tile wrote its share.
pub(super) type DownOut<Tiles> = DmTensor<
    bf16,
    Chip,
    ClO,
    DownS,
    m![
        { Tiles },
        Hidden % DownPart / DownTile,
        RowTile % 8,
        Hidden % DownTile
    ],
>;

/// Stores output tile `tile` of row tile `rows` of the gated product.
#[inline]
pub(super) fn store_inter<Rows: M + Count>(
    device: &mut Device,
    into: &mut InterHbm<Rows>,
    product: &MlpOut,
    (rows, tile): (usize, usize),
) {
    product.view().to_hbm_view(
        &mut device.tdma,
        into.view_mut()
            .tile::<Rows, 1, m![{ Rows } = 1 #{!} ({ Rows }), RowTile, Intermediate]>(rows)
            .tile::<m![Intermediate % InterPart / InterTile], 1, m![
                { Rows } = 1 #{!} ({ Rows }),
                RowTile,
                Intermediate / InterPart,
                Intermediate % InterPart / InterTile = 1 #{!} (InterPart / InterTile),
                Intermediate % InterTile
            ]>(tile),
    );
}

/// `silu(gate(rows)) * up(rows)` of one output tile.
#[inline]
pub(super) fn gated(
    device: &mut Device,
    rows: &GateTrf,
    (gate, up): (&form::Gate, &form::Gate),
    entry: impl Fn(Kind) -> usize,
    constants: &Constants,
) -> MlpOut {
    let gate =
        Multiply::<MlpOut>::new().forward(device, (rows, gate, constants, entry(Kind::Gate)));
    let up = Multiply::<MlpOut>::new().forward(device, (rows, up, constants, entry(Kind::Up)));
    SwiGlu.forward(device, (&gate, &up))
}

type LoweredTile<Tiles> = m![
    { Tiles } = 1 #{!} ({ Tiles }),
    Hidden % DownPart / DownTile = 1 #{!} (DownPart / DownTile),
    RowTile % 8,
    Hidden % DownTile
];

/// One output tile of the down projection's rows.
pub(super) type Lowered = DmTensor<bf16, Chip, ClO, DownS, m![RowTile % 8, Hidden % DownTile]>;

/// Projects one output tile of the down projection into its place in `into`, whose row tile `at`
/// the rows are.
#[inline]
pub(super) fn lower<Tiles: M + Count>(
    device: &mut Device,
    rows: &DownTrf,
    (weight, constants, entry): (&form::Down, &Constants, usize),
    into: &mut DownOut<Tiles>,
    at: (usize, usize),
) {
    let lowered = Multiply::<Lowered>::new().forward(device, (rows, weight, constants, entry));
    store_lowered(device, into, &lowered, at);
}

/// Stores output tile `tile` of row tile `at` of the down projection.
#[inline]
pub(super) fn store_lowered<Tiles: M + Count>(
    device: &mut Device,
    into: &mut DownOut<Tiles>,
    lowered: &Lowered,
    (at, tile): (usize, usize),
) {
    let place = into
        .view_mut()
        .tile::<Tiles, 1, m![
            { Tiles } = 1 #{!} ({ Tiles }),
            Hidden % DownPart / DownTile,
            RowTile % 8,
            Hidden % DownTile
        ]>(at)
        .tile::<m![Hidden % DownPart / DownTile], 1, LoweredTile<Tiles>>(tile);
    lowered.view().to_dm_view(&mut device.tdma, place);
}

/// The registers of a tile's rows that the head projections multiply.
#[inline]
pub(super) fn fill_heads(
    device: &mut Device,
    query: &QueryRows,
    key: &Apart<KeyRows>,
) -> (QueryTrf, Apart<KeyTrf>) {
    let query = Transfer::<QueryTrf, Direct<Sub>>::new().forward(device, query);
    let key = apart_from(device, key, |device, rows| -> KeyTrf {
        Transfer::<KeyTrf, Direct<Sub>>::new().forward(device, rows)
    });
    (query, key)
}

/// A tile's query, key and value heads, the first two normalized and rotated.
#[inline]
pub(super) fn heads(
    device: &mut Device,
    (query, key): &(QueryTrf, Apart<KeyTrf>),
    (w_q, w_k, w_v): (&form::Query, &form::Key, &form::Key),
    entry: impl Fn(Kind) -> usize,
    constants: &Constants,
    (gain_q, gain_k): &(HeadGain<QStoreS>, HeadGain<KvStoreS>),
    (low, high, tile): (&RotHbm, &RotHbm, usize),
) -> (QStore, KvStore, KvStore) {
    let key = key_register(query, key);
    let q =
        Multiply::<QProduct>::new().forward(device, (query, w_q, constants, entry(Kind::Query)));
    let q: QStore = split_heads(device, q);
    let k = Multiply::<KvStore>::new().forward(device, (key, w_k, constants, entry(Kind::Key)));
    let v = Multiply::<KvStore>::new().forward(device, (key, w_v, constants, entry(Kind::Value)));
    let q = normalize_head(device, q, gain_q);
    let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, tile));
    let k = normalize_head(device, k, gain_k);
    let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, tile));
    (q, k, v)
}

/// The attended rows projected to the hidden width.
#[inline]
pub(super) fn output(
    device: &mut Device,
    rows: &OutputTrf,
    weight: (&form::Output, &Constants, usize),
) -> Act {
    let (weight, constants, entry) = weight;
    let rows = Multiply::<Projected>::new().forward(device, (rows, weight, constants, entry));
    Transfer::<Act, Tdma>::new().forward(device, &rows)
}

/// `residual + rows`.
#[inline]
pub(super) fn add(device: &mut Device, residual: &Residual, rows: &Act) -> Residual {
    type Rows = VrfTensor<f32, Chip, ClRep, ActS, m![RowTile % 8, Hidden % ({ RowsIn })]>;
    let rows = Transfer::<Rows, Direct<Sub>>::new().forward(device, rows);
    Target::<Add, Residual, Direct<Main>>::default().forward(device, (residual, &rows))
}
