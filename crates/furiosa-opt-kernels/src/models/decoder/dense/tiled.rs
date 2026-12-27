//! A launch of more than 16 rows: each stage of a layer runs over the live tiles of [`Wide`] rows,
//! and each weight tile meets all of them before the next takes its place.
//!
//! - With a slice's inputs [`Wide`] rows fill at most one register bank.
//! - A tile's rows load while the tile before multiplies, once its register holds that tile's.

use super::super::super::{Wide, weights::many::ready};
use super::{rows::*, *};

type R = Wide;
type Tiles = m![Capacity / Wide];

/// The row tiles and one more, which the last down projection's last trip loads ahead in vain.
#[derive(Clone, Debug)]
struct Places;

impl AxisName for Places {
    const NAME: Ident = Ident::new("Places");
    const SIZE: usize = <Tiles as M>::SIZE + 1;
}

type Inter = InterHbm<R, m![Places]>;

pub(super) struct Tiled;

impl Module<(&Stack<DEPTH>, HiddenHbm, Launch<'_>)> for Tiled {
    type Output = HiddenHbm;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (stack, input, launch): (&Stack<DEPTH>, HiddenHbm, Launch<'_>),
    ) -> HiddenHbm {
        let Launch {
            rows,
            rotation,
            mut cache,
            work,
        } = launch;
        let tiles = rows.div_ceil(R::SIZE);
        let last_rows = tiles - 1;
        let constants = constants(device, stack);
        let first = layer(stack, 0);
        let gain = Move::<NormGain<R>>::new().forward(device, &first.input_layernorm.weight.tensor);
        let (mut x_hbm, mut spread) = (ResidualHbm::new(), HiddenHbm::new());
        for t in 0..tiles {
            let x = Move::<Act<R>>::new().forward(device, (&input, t));
            let x: Residual<R> = Convert::<f32>::new().forward(device, &x);
            x_hbm = Move::<ResidualHbm>::new().forward(device, (x_hbm, t, &x));
            let x = HiddenNorm::new(()).forward(device, (&x, &gain));
            spread = Move::<HiddenHbm>::new().forward(device, (spread, t, &x));
        }
        let mut ahead = stage_heads(device, &first);
        for l in 0..DEPTH {
            let this = layer(stack, l);
            let next = layer(stack, (l + 1) % DEPTH);
            let steps = Steps::<R>::new(&constants, l);

            // # Heads
            let (w_q, w_k, w_v) = ahead;
            let gains = head_gains(device, &this);
            let w_o = stage_output(device, &this);
            let weights = (
                ready(device, &constants, steps.entry(Kind::Query), w_q),
                ready(device, &constants, steps.entry(Kind::Key), w_k),
                ready(device, &constants, steps.entry(Kind::Value), w_v),
            );
            let (mut q_hbm, mut k_hbm, mut v_hbm) =
                (QRowsHbm::new(), KvRowsHbm::new(), KvRowsHbm::new());
            let mut query = Move::<QueryRows<R>>::new().forward(device, (&spread, 0));
            let mut key = apart(device, |device| {
                Move::<KeyRows<R>>::new().forward(device, (&spread, 0))
            });
            for t in 0..last_rows {
                let registers = steps.fill_heads(device, &query, &key);
                query = Move::<QueryRows<R>>::new().forward(device, (&spread, t + 1));
                key = apart(device, |device| {
                    Move::<KeyRows<R>>::new().forward(device, (&spread, t + 1))
                });
                let (q, k, v) = steps.heads(device, &registers, &weights, &gains, (rotation, t));
                q_hbm = Move::<QRowsHbm>::new().forward(device, (q_hbm, t, &q));
                k_hbm = Move::<KvRowsHbm>::new().forward(device, (k_hbm, t, &k));
                v_hbm = Move::<KvRowsHbm>::new().forward(device, (v_hbm, t, &v));
            }
            let registers = steps.fill_heads(device, &query, &key);
            let (q, k, v) =
                steps.heads(device, &registers, &weights, &gains, (rotation, last_rows));
            q_hbm = Move::<QRowsHbm>::new().forward(device, (q_hbm, last_rows, &q));
            k_hbm = Move::<KvRowsHbm>::new().forward(device, (k_hbm, last_rows, &k));
            v_hbm = Move::<KvRowsHbm>::new().forward(device, (v_hbm, last_rows, &v));

            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended =
                PagedAttn::default().forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));
            // SAFETY: a row's query heads in turn are its features.
            let attended = unsafe { attended.reshape::<Chip, m![Reach, QWidth]>() };

            // # Output projection
            let gain = Move::<NormGain<R>>::new()
                .forward(device, &this.post_attention_layernorm.weight.tensor);
            let mut pending = stage_gate_up(device, &this, 0);
            let w_o = ready(device, &constants, steps.entry(Kind::Output), w_o);
            let mut middle = ResidualHbm::new();
            let mut rows = Move::<OutputRows<R>>::new().forward(device, (&attended, 0));
            for t in 0..last_rows {
                let register = Fill::<OutputTrf<R>>::new().forward(device, &rows);
                let residual = Move::<Residual<R>>::new().forward(device, (&x_hbm, t));
                rows = Move::<OutputRows<R>>::new().forward(device, (&attended, t + 1));
                let o = steps.output(device, &register, &w_o);
                let m = steps.add(device, &residual, &o);
                middle = Move::<ResidualHbm>::new().forward(device, (middle, t, &m));
                let m = HiddenNorm::new(()).forward(device, (&m, &gain));
                spread = Move::<HiddenHbm>::new().forward(device, (spread, t, &m));
            }
            let register = Fill::<OutputTrf<R>>::new().forward(device, &rows);
            let residual = Move::<Residual<R>>::new().forward(device, (&x_hbm, last_rows));
            let o = steps.output(device, &register, &w_o);
            let m = steps.add(device, &residual, &o);
            middle = Move::<ResidualHbm>::new().forward(device, (middle, last_rows, &m));
            let m = HiddenNorm::new(()).forward(device, (&m, &gain));
            spread = Move::<HiddenHbm>::new().forward(device, (spread, last_rows, &m));

            // # Gated feed-forward
            let mut inter = Inter::new();
            #[unroll]
            for tile in 0..const { InterPart::SIZE / InterTile::SIZE - 1 } {
                let following = stage_gate_up(device, &this, tile + 1);
                let weights = (
                    ready(device, &constants, steps.entry(Kind::Gate), pending.0),
                    ready(device, &constants, steps.entry(Kind::Up), pending.1),
                );
                widen(
                    device, &steps, last_rows, &spread, &weights, &mut inter, tile,
                );
                pending = following;
            }
            let mut lowering = stage_down(device, &this, 0);
            let last = const { InterPart::SIZE / InterTile::SIZE - 1 };
            let weights = (
                ready(device, &constants, steps.entry(Kind::Gate), pending.0),
                ready(device, &constants, steps.entry(Kind::Up), pending.1),
            );
            widen(
                device, &steps, last_rows, &spread, &weights, &mut inter, last,
            );

            // # Down projection
            let mut down = DownOut::<R, Tiles>::new();
            #[unroll]
            for tile in 0..const { DownPart::SIZE / DownTile::SIZE - 1 } {
                let following = stage_down(device, &this, tile + 1);
                let weight = ready(device, &constants, steps.entry(Kind::Down), lowering);
                let mut rows = load_inter(device, &inter, 0);
                for t in 0..last_rows {
                    let register = Fill::<DownTrf<R>>::new().forward(device, &rows);
                    rows = load_inter(device, &inter, t + 1);
                    let lowered: Lowered<R> =
                        steps.multiply(device, &register, &weight, Kind::Down);
                    steps.store_lowered(device, &mut down, &lowered, (t, tile));
                }
                let register = Fill::<DownTrf<R>>::new().forward(device, &rows);
                let lowered: Lowered<R> = steps.multiply(device, &register, &weight, Kind::Down);
                steps.store_lowered(device, &mut down, &lowered, (last_rows, tile));
                lowering = following;
            }
            ahead = stage_heads(device, &next);
            let gain =
                Move::<NormGain<R>>::new().forward(device, &next.input_layernorm.weight.tensor);
            let last = const { DownPart::SIZE / DownTile::SIZE - 1 };
            let weight = ready(device, &constants, steps.entry(Kind::Down), lowering);
            let mut rows = load_inter(device, &inter, 0);
            let mut register = Fill::<DownTrf<R>>::new().forward(device, &rows);
            rows = load_inter(device, &inter, 1);
            let lowered: Lowered<R> = steps.multiply(device, &register, &weight, Kind::Down);
            steps.store_lowered(device, &mut down, &lowered, (0, last));
            register = Fill::<DownTrf<R>>::new().forward(device, &rows);
            // The next layer's norm of a tile runs here too: its own loop would leave `Main` idle.
            for t in 0..last_rows {
                rows = load_inter(device, &inter, t + 2);
                let lowered: Lowered<R> = steps.multiply(device, &register, &weight, Kind::Down);
                let sum = sum_down(device, &steps, &middle, &down, t);
                register = Fill::<DownTrf<R>>::new().forward(device, &rows);
                let normed = HiddenNorm::new(()).forward(device, (&sum, &gain));
                x_hbm = Move::<ResidualHbm>::new().forward(device, (x_hbm, t, &sum));
                spread = Move::<HiddenHbm>::new().forward(device, (spread, t, &normed));
                steps.store_lowered(device, &mut down, &lowered, (t + 1, last));
            }
            let sum = sum_down(device, &steps, &middle, &down, last_rows);
            let normed = HiddenNorm::new(()).forward(device, (&sum, &gain));
            x_hbm = Move::<ResidualHbm>::new().forward(device, (x_hbm, last_rows, &sum));
            spread = Move::<HiddenHbm>::new().forward(device, (spread, last_rows, &normed));
        }
        let mut output = input;
        for t in 0..tiles {
            let x = Move::<Residual<R>>::new().forward(device, (&x_hbm, t));
            let x: Act<R> = Convert::<bf16>::new().forward(device, &x);
            output = Move::<HiddenHbm>::new().forward(device, (output, t, &x));
        }
        output
    }
}

/// Row tile `t` of the gated product.
#[inline]
fn load_inter(device: &mut Device, inter: &Inter, t: usize) -> DownRows<R> {
    inter
        .view()
        .tile::<m![Places], 1, m![Places = 1 # Places, R, Intermediate]>(t)
        .to_dm(&mut device.tdma)
}

/// Projects every row tile up to `last` by one output tile of the gate and the up projection.
#[inline]
fn widen<W>(
    device: &mut Device,
    steps: &Steps<R>,
    last: usize,
    spread: &HiddenHbm,
    weights: &(W, W),
    into: &mut Inter,
    tile: usize,
) where
    Multiply<MlpOut<R>>:
        for<'w> Module<(&'w GateTrf<R>, &'w W, &'w Constants, usize), Output = MlpOut<R>>,
{
    let mut rows = Move::<GateRows<R>>::new().forward(device, (spread, 0));
    for t in 0..last {
        let register = Fill::<GateTrf<R>>::new().forward(device, &rows);
        rows = Move::<GateRows<R>>::new().forward(device, (spread, t + 1));
        let product = steps.gated(device, &register, weights);
        steps.store_inter(device, into, &product, (t, tile));
    }
    let register = Fill::<GateTrf<R>>::new().forward(device, &rows);
    let product = steps.gated(device, &register, weights);
    steps.store_inter(device, into, &product, (last, tile));
}

/// Row tile `t` of the residual stream plus the down projection's.
#[inline]
fn sum_down(
    device: &mut Device,
    steps: &Steps<R>,
    middle: &ResidualHbm,
    down: &DownOut<R, Tiles>,
    t: usize,
) -> Residual<R> {
    let residual = Move::<Residual<R>>::new().forward(device, (middle, t));
    let mut rows = Act::<R>::new();
    down.view()
        .tile::<Tiles, 1, m![
            { Tiles } = 1 # ({ Tiles }),
            Hidden % DownPart / DownTile,
            R % 8,
            Hidden % DownTile
        ]>(t)
        .to_dm_view(&mut device.tdma, rows.view_mut());
    steps.add(device, &residual, &rows)
}
