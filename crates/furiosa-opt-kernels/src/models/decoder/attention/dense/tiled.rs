//! A launch of more rows than one [`RowTile`]: each stage of a layer runs over the live tiles, and
//! each weight tile meets all of them before the next takes its place.
//!
//! - More than one tile is live, so a tile's rows load while the tile before multiplies, once its
//!   register holds that tile's.

use super::{
    super::*,
    RowTile,
    form::{self, ready},
    rows::*,
};

type Tiles = m![Capacity / RowTile];
type Inter = InterHbm<Tiles>;

/// Projects every row tile by one output tile of the gate and the up projection.
#[inline]
fn widen(
    device: &mut Device,
    tiles: usize,
    spread: &HiddenHbm,
    weights: (&form::Gate, &form::Gate),
    entry: impl Fn(Kind) -> usize + Copy,
    constants: &Constants,
    into: &mut Inter,
    tile: usize,
) {
    let last = tiles - 1;
    let mut rows = Transfer::<GateRows, Tdma>::new().forward(device, (spread, 0));
    for t in 0..last {
        let register = Transfer::<GateTrf, Direct<Sub>>::new().forward(device, &rows);
        rows = Transfer::<GateRows, Tdma>::new().forward(device, (spread, t + 1));
        let product = gated(device, &register, weights, entry, constants);
        store_inter(device, into, &product, (t, tile));
    }
    let register = Transfer::<GateTrf, Direct<Sub>>::new().forward(device, &rows);
    let product = gated(device, &register, weights, entry, constants);
    store_inter(device, into, &product, (last, tile));
}

/// Row tile `t` of the gated product.
#[inline]
fn load_inter(device: &mut Device, inter: &Inter, t: usize) -> DownRows {
    inter
        .view()
        .tile::<Tiles, 1, m![{ Tiles } = 1 # ({ Tiles }), RowTile, Intermediate]>(t)
        .to_dm(&mut device.tdma)
}

/// Projects every row tile by one output tile of the down projection.
#[inline]
fn narrow(
    device: &mut Device,
    tiles: usize,
    inter: &Inter,
    weight: (&form::Down, &Constants, usize),
    into: &mut DownOut<Tiles>,
    tile: usize,
) {
    let last = tiles - 1;
    let mut rows = load_inter(device, inter, 0);
    for t in 0..last {
        let register = Transfer::<DownTrf, Direct<Sub>>::new().forward(device, &rows);
        rows = load_inter(device, inter, t + 1);
        lower(device, &register, weight, into, (t, tile));
    }
    let register = Transfer::<DownTrf, Direct<Sub>>::new().forward(device, &rows);
    lower(device, &register, weight, into, (last, tile));
}

/// Runs the stack's `L` layers over `rows` live rows.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn run<const L: usize>(
    device: &mut Device,
    rows: usize,
    stack: &Stack<L>,
    mut x_hbm: HiddenHbm,
    rot_low: &RotHbm,
    rot_high: &RotHbm,
    mut cache: LayerCache<'_>,
    work: &LayerWork<'_>,
) -> HiddenHbm {
    let tiles = rows.div_ceil(RowTile::SIZE);
    let constants = constants(device, stack);
    let first = layer(stack, 0);
    let mut ahead = stage_heads(device, &first);
    for l in 0..L {
        let this = layer(stack, l);
        let next = layer(stack, (l + 1) % L);
        let entry = |kind: Kind| kind as usize * L + l;
        let (w_q, w_k, w_v) = ahead;
        let gain =
            Transfer::<NormGain, Tdma>::new().forward(device, &this.input_layernorm.weight.tensor);
        let gains = head_gains::<QStoreS, KvStoreS>(device, &this);
        let w_o = stage_output(device, &this);
        let mut spread = HiddenHbm::new();
        for t in 0..tiles {
            let x = Transfer::<Act, Tdma>::new().forward(device, (&x_hbm, t));
            let x = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&x, &gain));
            spread = Transfer::<HiddenHbm, Tdma>::new().forward(device, (spread, t, &x));
        }
        let weights = (
            ready(device, &constants, entry(Kind::Query), w_q),
            ready(device, &constants, entry(Kind::Key), w_k),
            ready(device, &constants, entry(Kind::Value), w_v),
        );
        let weights = (&weights.0, &weights.1, &weights.2);
        let (mut q_all, mut k_all, mut v_all) =
            (QRowsHbm::new(), KvRowsHbm::new(), KvRowsHbm::new());
        let last_rows = tiles - 1;
        let mut in_q = Transfer::<QueryRows, Tdma>::new().forward(device, (&spread, 0));
        let mut in_k = Transfer::<KeyRows, Tdma>::new().forward(device, (&spread, 0));
        for t in 0..last_rows {
            let query = Transfer::<QueryTrf, Direct<Sub>>::new().forward(device, &in_q);
            let key = Transfer::<KeyTrf, Direct<Sub>>::new().forward(device, &in_k);
            in_q = Transfer::<QueryRows, Tdma>::new().forward(device, (&spread, t + 1));
            in_k = Transfer::<KeyRows, Tdma>::new().forward(device, (&spread, t + 1));
            let rotation = (rot_low, rot_high, t);
            let (q, k, v) = heads(
                device,
                (&query, &key),
                weights,
                entry,
                &constants,
                &gains,
                rotation,
            );
            q_all = Transfer::<QRowsHbm, Tdma>::new().forward(device, (q_all, t, &q));
            k_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (k_all, t, &k));
            v_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (v_all, t, &v));
        }
        let query = Transfer::<QueryTrf, Direct<Sub>>::new().forward(device, &in_q);
        let key = Transfer::<KeyTrf, Direct<Sub>>::new().forward(device, &in_k);
        let rotation = (rot_low, rot_high, last_rows);
        let (q, k, v) = heads(
            device,
            (&query, &key),
            weights,
            entry,
            &constants,
            &gains,
            rotation,
        );
        q_all = Transfer::<QRowsHbm, Tdma>::new().forward(device, (q_all, last_rows, &q));
        k_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (k_all, last_rows, &k));
        v_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (v_all, last_rows, &v));

        cache = Scatter.forward(device, (cache, (&k_all, &v_all), work, l));
        let att = PagedAttn::default().forward(device, (&cache, (&q_all, &k_all, &v_all), work, l));
        // SAFETY: a row's query heads in turn are its features.
        let att = unsafe { att.reshape::<Chip, m![Reach, QWidth]>() };

        let gain = Transfer::<NormGain, Tdma>::new()
            .forward(device, &this.post_attention_layernorm.weight.tensor);
        let mut pending = stage_gate_up(device, &this, 0);
        let w_o = ready(device, &constants, entry(Kind::Output), w_o);
        let mut mid = HiddenHbm::new();
        let mut rows = Transfer::<OutputRows, Tdma>::new().forward(device, (&att, 0));
        for t in 0..last_rows {
            let register = Transfer::<OutputTrf, Direct<Sub>>::new().forward(device, &rows);
            rows = Transfer::<OutputRows, Tdma>::new().forward(device, (&att, t + 1));
            let residual = Transfer::<Act, Tdma>::new().forward(device, (&x_hbm, t));
            let o = output(device, &register, (&w_o, &constants, entry(Kind::Output)));
            let m = add(device, &residual, &o);
            mid = Transfer::<HiddenHbm, Tdma>::new().forward(device, (mid, t, &m));
            let m = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&m, &gain));
            spread = Transfer::<HiddenHbm, Tdma>::new().forward(device, (spread, t, &m));
        }
        let register = Transfer::<OutputTrf, Direct<Sub>>::new().forward(device, &rows);
        let residual = Transfer::<Act, Tdma>::new().forward(device, (&x_hbm, last_rows));
        let o = output(device, &register, (&w_o, &constants, entry(Kind::Output)));
        let m = add(device, &residual, &o);
        mid = Transfer::<HiddenHbm, Tdma>::new().forward(device, (mid, last_rows, &m));
        let m = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&m, &gain));
        spread = Transfer::<HiddenHbm, Tdma>::new().forward(device, (spread, last_rows, &m));
        let mut inter = Inter::new();
        #[unroll]
        for tile in 0..const { InterPart::SIZE / InterTile::SIZE - 1 } {
            let following = stage_gate_up(device, &this, tile + 1);
            let held = (
                ready(device, &constants, entry(Kind::Gate), pending.0),
                ready(device, &constants, entry(Kind::Up), pending.1),
            );
            widen(
                device,
                tiles,
                &spread,
                (&held.0, &held.1),
                entry,
                &constants,
                &mut inter,
                tile,
            );
            pending = following;
        }
        let mut lowering = stage_down(device, &this, 0);
        let last = const { InterPart::SIZE / InterTile::SIZE - 1 };
        let held = (
            ready(device, &constants, entry(Kind::Gate), pending.0),
            ready(device, &constants, entry(Kind::Up), pending.1),
        );
        widen(
            device,
            tiles,
            &spread,
            (&held.0, &held.1),
            entry,
            &constants,
            &mut inter,
            last,
        );
        let mut lowered = DownOut::<Tiles>::new();
        #[unroll]
        for tile in 0..const { DownPart::SIZE / DownTile::SIZE - 1 } {
            let following = stage_down(device, &this, tile + 1);
            let held = ready(device, &constants, entry(Kind::Down), lowering);
            narrow(
                device,
                tiles,
                &inter,
                (&held, &constants, entry(Kind::Down)),
                &mut lowered,
                tile,
            );
            lowering = following;
        }
        ahead = stage_heads(device, &next);
        let last = const { DownPart::SIZE / DownTile::SIZE - 1 };
        let held = ready(device, &constants, entry(Kind::Down), lowering);
        narrow(
            device,
            tiles,
            &inter,
            (&held, &constants, entry(Kind::Down)),
            &mut lowered,
            last,
        );
        for t in 0..tiles {
            let residual = Transfer::<Act, Tdma>::new().forward(device, (&mid, t));
            let mut down = Act::new();
            lowered
                .view()
                .tile::<Tiles, 1, m![
                    { Tiles } = 1 # ({ Tiles }),
                    Hidden % DownPart / DownTile,
                    RowTile % 8,
                    Hidden % DownTile
                ]>(t)
                .to_dm_view(&mut device.tdma, down.view_mut());
            let sum = add(device, &residual, &down);
            x_hbm = Transfer::<HiddenHbm, Tdma>::new().forward(device, (x_hbm, t, &sum));
        }
    }
    x_hbm
}
