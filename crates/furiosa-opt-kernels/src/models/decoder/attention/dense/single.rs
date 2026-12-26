//! A launch of at most one [`RowTile`] of rows, its layers in one straight line.
//!
//! - Weights are most of a layer's transfer time, so the next weight tile is always queued before
//!   the tile in hand is multiplied.
//! - A projection's input reaches its register through HBM, which lands one copy in every output
//!   group's slices.

use super::{
    super::*,
    RowTile,
    form::{self, ready},
    rows::*,
};

/// Runs the stack's `L` layers over a launch whose live rows fill at most one tile.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn run<const L: usize>(
    device: &mut Device,
    stack: &Stack<L>,
    mut x_hbm: HiddenHbm,
    rot_low: &RotHbm,
    rot_high: &RotHbm,
    mut cache: LayerCache<'_>,
    work: &LayerWork<'_>,
) -> HiddenHbm {
    let t = 0;
    let constants = constants(device, stack);
    let first = layer(stack, 0);
    let mut ahead = stage_heads(device, &first);
    for l in 0..L {
        let this = layer(stack, l);
        let next = layer(stack, (l + 1) % L);
        let entry = |kind: Kind| kind as usize * L + l;
        let (w_q, w_k, w_v) = ahead;
        let mut spread = HiddenHbm::new();

        let x = Transfer::<Act, Tdma>::new().forward(device, (&x_hbm, t));
        let gain =
            Transfer::<NormGain, Tdma>::new().forward(device, &this.input_layernorm.weight.tensor);
        let gains = head_gains::<QStoreS, KvStoreS>(device, &this);
        let xn = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&x, &gain));
        spread = Transfer::<HiddenHbm, Tdma>::new().forward(device, (spread, t, &xn));
        let in_q = Transfer::<QueryRows, Tdma>::new().forward(device, (&spread, t));
        let in_k = Transfer::<KeyRows, Tdma>::new().forward(device, (&spread, t));
        let gain = Transfer::<NormGain, Tdma>::new()
            .forward(device, &this.post_attention_layernorm.weight.tensor);

        let weights = (
            ready(device, &constants, entry(Kind::Query), w_q),
            ready(device, &constants, entry(Kind::Key), w_k),
            ready(device, &constants, entry(Kind::Value), w_v),
        );
        let weights = (&weights.0, &weights.1, &weights.2);
        let rotation = (rot_low, rot_high, t);
        let query = Transfer::<QueryTrf, Direct<Sub>>::new().forward(device, &in_q);
        let key = Transfer::<KeyTrf, Direct<Sub>>::new().forward(device, &in_k);
        let (q, k, v) = heads(
            device,
            (&query, &key),
            weights,
            entry,
            &constants,
            &gains,
            rotation,
        );
        let q_all = Transfer::<QRowsHbm, Tdma>::new().forward(device, (QRowsHbm::new(), t, &q));
        let k_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (KvRowsHbm::new(), t, &k));
        let v_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (KvRowsHbm::new(), t, &v));

        cache = Scatter.forward(device, (cache, (&k_all, &v_all), work, l));
        let history = paged::Retained {
            pool: Slot {
                blocks: &*cache.blocks,
                entry: l * cache.stride,
            },
            key: &k_all,
            value: &v_all,
            read: &Gather,
        };
        let mut w_o = Guest::place();
        let mut att = QRowsHbm::new();
        PagedAttn::default().forward(
            device,
            (&q_all, &history, work, (&Guest(&this), &mut w_o), &mut att),
        );
        // SAFETY: a row's query heads in turn are its features.
        let att = unsafe { att.reshape::<Chip, m![Reach, QWidth]>() };

        let in_o = Transfer::<OutputRows, Tdma>::new().forward(device, (&att, t));
        let mut pending = stage_gate_up(device, &this, 0);
        let w_o = ready(device, &constants, entry(Kind::Output), w_o);
        let register = Transfer::<OutputTrf, Direct<Sub>>::new().forward(device, &in_o);
        let o = output(device, &register, (&w_o, &constants, entry(Kind::Output)));
        let m = add(device, &x, &o);
        let mn = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&m, &gain));
        spread = Transfer::<HiddenHbm, Tdma>::new().forward(device, (spread, t, &mn));
        let in_m = Transfer::<GateRows, Tdma>::new().forward(device, (&spread, t));
        let register = Transfer::<GateTrf, Direct<Sub>>::new().forward(device, &in_m);
        let mut inter = InterHbm::<m![1]>::new();
        #[unroll]
        for tile in 0..const { InterPart::SIZE / InterTile::SIZE - 1 } {
            let following = stage_gate_up(device, &this, tile + 1);
            let held = (
                ready(device, &constants, entry(Kind::Gate), pending.0),
                ready(device, &constants, entry(Kind::Up), pending.1),
            );
            let product = gated(device, &register, (&held.0, &held.1), entry, &constants);
            store_inter(device, &mut inter, &product, (0, tile));
            pending = following;
        }
        let mut lowering = stage_down(device, &this, 0);
        let held = (
            ready(device, &constants, entry(Kind::Gate), pending.0),
            ready(device, &constants, entry(Kind::Up), pending.1),
        );
        let product = gated(device, &register, (&held.0, &held.1), entry, &constants);
        let last = const { InterPart::SIZE / InterTile::SIZE - 1 };
        store_inter(device, &mut inter, &product, (0, last));
        let in_d: DownRows = inter.to_dm(&mut device.tdma);
        let register = Transfer::<DownTrf, Direct<Sub>>::new().forward(device, &in_d);
        let mut lowered = DownOut::<m![1]>::new();
        #[unroll]
        for tile in 0..const { DownPart::SIZE / DownTile::SIZE - 1 } {
            let following = stage_down(device, &this, tile + 1);
            let held = ready(device, &constants, entry(Kind::Down), lowering);
            lower(
                device,
                &register,
                (&held, &constants, entry(Kind::Down)),
                &mut lowered,
                (0, tile),
            );
            lowering = following;
        }
        ahead = stage_heads(device, &next);
        let last = const { DownPart::SIZE / DownTile::SIZE - 1 };
        let held = ready(device, &constants, entry(Kind::Down), lowering);
        lower(
            device,
            &register,
            (&held, &constants, entry(Kind::Down)),
            &mut lowered,
            (0, last),
        );
        let d = Transfer::<Act, Tdma>::new().forward(device, &lowered);
        let sum = add(device, &m, &d);
        x_hbm = Transfer::<HiddenHbm, Tdma>::new().forward(device, (x_hbm, t, &sum));
    }
    x_hbm
}
