//! A launch of more than 16 rows: each stage of a layer runs over the live tiles of `Wide` rows,
//! and each weight tile meets all of them before the next takes its place.
//!
//! - With a slice's inputs `Wide` rows fill at most one register bank.
//! - A tile's rows load while the tile before multiplies, once its register holds that tile's.

use super::{rows::*, *};

type R<D> = <D as Spec>::Wide;
type Tiles<D> = m![{ Symbol<Capacity<D>> } / ({ Symbol<R<D>> })];

/// The row tiles and one more, which the last down projection's last trip loads ahead in vain.
#[derive(Clone, Debug)]
struct Places<C, W>(PhantomData<fn() -> (C, W)>);

impl<C: AxisName, W: AxisName> AxisName for Places<C, W> {
    const NAME: Ident = Ident::new("Places");
    const SIZE: usize = C::SIZE / W::SIZE + 1;
}

type Inter<D> = InterHbm<D, R<D>, m![{ Symbol<Places<Capacity<D>, R<D>>> }]>;

pub(super) struct Tiled<D, const DEPTH: usize, const EPSILON: usize>(PhantomData<fn() -> D>);

impl<D, const DEPTH: usize, const EPSILON: usize> Tiled<D, DEPTH, EPSILON> {
    pub(super) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<D: Spec, const DEPTH: usize, const EPSILON: usize>
    Module<(&D::Stack<DEPTH>, HiddenHbm<D::Size>, Launch<'_, D::Size>)> for Tiled<D, DEPTH, EPSILON>
where
    Many: Mode<D>,
{
    type Output = HiddenHbm<D::Size>;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (stack, input, launch): (&D::Stack<DEPTH>, HiddenHbm<D::Size>, Launch<'_, D::Size>),
    ) -> HiddenHbm<D::Size> {
        let Launch {
            rows,
            rotation,
            mut cache,
            work,
        } = launch;
        let tiles = rows.div_ceil(R::<D>::SIZE);
        let last_rows = tiles - 1;
        let constants = D::constants(device, stack);
        let first = D::layer(stack, 0);
        let gain = Move::<NormGain<D, R<D>>>::new().forward(device, D::input_norm(&first));
        let (mut x_hbm, mut spread) = (ResidualHbm::<D>::new(), HiddenHbm::<D::Size>::new());
        for t in 0..tiles {
            let x = Move::<Act<D, R<D>>>::new().forward(device, (&input, t));
            let x: Residual<D, R<D>> = Convert::<f32>::new().forward(device, &x);
            x_hbm = Move::<ResidualHbm<D>>::new().forward(device, (x_hbm, t, &x));
            let x = HiddenNorm::<D, EPSILON>::new(()).forward(device, (&x, &gain));
            spread = Move::<HiddenHbm<D::Size>>::new().forward(device, (spread, t, &x));
        }
        let mut ahead = D::stage_heads(device, &first);
        for l in 0..DEPTH {
            let this = D::layer(stack, l);
            let next = D::layer(stack, (l + 1) % DEPTH);
            let steps = Steps::<D, R<D>, Many, DEPTH, EPSILON>::new(&constants, l);

            // # Heads
            let (w_q, w_k, w_v) = ahead;
            let gains = D::head_gains(device, &this);
            let w_o = D::stage_output(device, &this);
            let weights = (
                Many::ready_query(device, &constants, steps.entry(Kind::Query), w_q),
                Many::ready_key(device, &constants, steps.entry(Kind::Key), w_k),
                Many::ready_key(device, &constants, steps.entry(Kind::Value), w_v),
            );
            let (mut q_hbm, mut k_hbm, mut v_hbm) = (
                QRowsHbm::<D>::new(),
                KvRowsHbm::<D>::new(),
                KvRowsHbm::<D>::new(),
            );
            let mut query = Move::<QueryRows<D, R<D>>>::new().forward(device, (&spread, 0));
            let mut key = D::apart(device, |device| {
                Move::<KeyRows<D, R<D>>>::new().forward(device, (&spread, 0))
            });
            for t in 0..last_rows {
                let registers = steps.fill_heads(device, &query, &key);
                query = Move::<QueryRows<D, R<D>>>::new().forward(device, (&spread, t + 1));
                key = D::apart(device, |device| {
                    Move::<KeyRows<D, R<D>>>::new().forward(device, (&spread, t + 1))
                });
                let (q, k, v) = steps.heads(device, &registers, &weights, &gains, (rotation, t));
                q_hbm = Move::<QRowsHbm<D>>::new().forward(device, (q_hbm, t, &q));
                k_hbm = Move::<KvRowsHbm<D>>::new().forward(device, (k_hbm, t, &k));
                v_hbm = Move::<KvRowsHbm<D>>::new().forward(device, (v_hbm, t, &v));
            }
            let registers = steps.fill_heads(device, &query, &key);
            let (q, k, v) =
                steps.heads(device, &registers, &weights, &gains, (rotation, last_rows));
            q_hbm = Move::<QRowsHbm<D>>::new().forward(device, (q_hbm, last_rows, &q));
            k_hbm = Move::<KvRowsHbm<D>>::new().forward(device, (k_hbm, last_rows, &k));
            v_hbm = Move::<KvRowsHbm<D>>::new().forward(device, (v_hbm, last_rows, &v));

            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended = PagedAttn::<D>::default()
                .forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));
            // SAFETY: a row's query heads in turn are its features.
            let attended = unsafe {
                attended.reshape::<Chip, m![{ Symbol<Reach<D>> }, { Symbol<QWidth<D>> }]>()
            };

            // # Output projection
            let gain = Move::<NormGain<D, R<D>>>::new().forward(device, D::post_norm(&this));
            let mut pending = D::stage_gate_up(device, &this, 0);
            let w_o = Many::ready_output(device, &constants, steps.entry(Kind::Output), w_o);
            let mut middle = ResidualHbm::<D>::new();
            let mut rows = Move::<OutputRows<D, R<D>>>::new().forward(device, (&attended, 0));
            for t in 0..last_rows {
                let register = Fill::<OutputTrf<D, R<D>>>::new().forward(device, &rows);
                let residual = Move::<Residual<D, R<D>>>::new().forward(device, (&x_hbm, t));
                rows = Move::<OutputRows<D, R<D>>>::new().forward(device, (&attended, t + 1));
                let o = steps.output(device, &register, &w_o);
                let m = steps.add(device, &residual, &o);
                middle = Move::<ResidualHbm<D>>::new().forward(device, (middle, t, &m));
                let m = HiddenNorm::<D, EPSILON>::new(()).forward(device, (&m, &gain));
                spread = Move::<HiddenHbm<D::Size>>::new().forward(device, (spread, t, &m));
            }
            let register = Fill::<OutputTrf<D, R<D>>>::new().forward(device, &rows);
            let residual = Move::<Residual<D, R<D>>>::new().forward(device, (&x_hbm, last_rows));
            let o = steps.output(device, &register, &w_o);
            let m = steps.add(device, &residual, &o);
            middle = Move::<ResidualHbm<D>>::new().forward(device, (middle, last_rows, &m));
            let m = HiddenNorm::<D, EPSILON>::new(()).forward(device, (&m, &gain));
            spread = Move::<HiddenHbm<D::Size>>::new().forward(device, (spread, last_rows, &m));

            // # Gated feed-forward
            let mut inter = Inter::<D>::new();
            #[unroll]
            for tile in 0..const { D::InterPart::SIZE / D::InterTile::SIZE - 1 } {
                let following = D::stage_gate_up(device, &this, tile + 1);
                let weights = (
                    Many::ready_gate(device, &constants, steps.entry(Kind::Gate), pending.0),
                    Many::ready_gate(device, &constants, steps.entry(Kind::Up), pending.1),
                );
                widen(
                    device, &steps, last_rows, &spread, &weights, &mut inter, tile,
                );
                pending = following;
            }
            let mut lowering = D::stage_down(device, &this, 0);
            let last = const { D::InterPart::SIZE / D::InterTile::SIZE - 1 };
            let weights = (
                Many::ready_gate(device, &constants, steps.entry(Kind::Gate), pending.0),
                Many::ready_gate(device, &constants, steps.entry(Kind::Up), pending.1),
            );
            widen(
                device, &steps, last_rows, &spread, &weights, &mut inter, last,
            );

            // # Down projection
            let mut down = DownOut::<D, R<D>, Tiles<D>>::new();
            #[unroll]
            for tile in 0..const { D::DownPart::SIZE / D::DownTile::SIZE - 1 } {
                let following = D::stage_down(device, &this, tile + 1);
                let weight =
                    Many::ready_down(device, &constants, steps.entry(Kind::Down), lowering);
                let mut rows = load_inter::<D>(device, &inter, 0);
                for t in 0..last_rows {
                    let register = Fill::<DownTrf<D, R<D>>>::new().forward(device, &rows);
                    rows = load_inter::<D>(device, &inter, t + 1);
                    let lowered = steps.down(device, &register, &weight);
                    steps.store_lowered(device, &mut down, &lowered, (t, tile));
                }
                let register = Fill::<DownTrf<D, R<D>>>::new().forward(device, &rows);
                let lowered = steps.down(device, &register, &weight);
                steps.store_lowered(device, &mut down, &lowered, (last_rows, tile));
                lowering = following;
            }
            ahead = D::stage_heads(device, &next);
            let gain = Move::<NormGain<D, R<D>>>::new().forward(device, D::input_norm(&next));
            let last = const { D::DownPart::SIZE / D::DownTile::SIZE - 1 };
            let weight = Many::ready_down(device, &constants, steps.entry(Kind::Down), lowering);
            let mut rows = load_inter::<D>(device, &inter, 0);
            let mut register = Fill::<DownTrf<D, R<D>>>::new().forward(device, &rows);
            rows = load_inter::<D>(device, &inter, 1);
            let lowered = steps.down(device, &register, &weight);
            steps.store_lowered(device, &mut down, &lowered, (0, last));
            register = Fill::<DownTrf<D, R<D>>>::new().forward(device, &rows);
            // The next layer's norm of a tile runs here too: its own loop would leave `Main` idle.
            for t in 0..last_rows {
                rows = load_inter::<D>(device, &inter, t + 2);
                let lowered = steps.down(device, &register, &weight);
                let sum = sum_down(device, &steps, &middle, &down, t);
                register = Fill::<DownTrf<D, R<D>>>::new().forward(device, &rows);
                let normed = HiddenNorm::<D, EPSILON>::new(()).forward(device, (&sum, &gain));
                x_hbm = Move::<ResidualHbm<D>>::new().forward(device, (x_hbm, t, &sum));
                spread = Move::<HiddenHbm<D::Size>>::new().forward(device, (spread, t, &normed));
                steps.store_lowered(device, &mut down, &lowered, (t + 1, last));
            }
            let sum = sum_down(device, &steps, &middle, &down, last_rows);
            let normed = HiddenNorm::<D, EPSILON>::new(()).forward(device, (&sum, &gain));
            x_hbm = Move::<ResidualHbm<D>>::new().forward(device, (x_hbm, last_rows, &sum));
            spread =
                Move::<HiddenHbm<D::Size>>::new().forward(device, (spread, last_rows, &normed));
        }
        let mut output = input;
        for t in 0..tiles {
            let x = Move::<Residual<D, R<D>>>::new().forward(device, (&x_hbm, t));
            let x: Act<D, R<D>> = Convert::<bf16>::new().forward(device, &x);
            output = Move::<HiddenHbm<D::Size>>::new().forward(device, (output, t, &x));
        }
        output
    }
}

/// Row tile `t` of the gated product.
#[inline]
fn load_inter<D: Spec>(device: &mut Device, inter: &Inter<D>, t: usize) -> DownRows<D, R<D>> {
    type P<D> = Symbol<Places<Capacity<D>, R<D>>>;
    inter
        .view()
        .tile::<m![{ P<D> }], 1, m![{ P<D> } = 1 # ({ P<D> }), { Symbol<R<D>> }, { Symbol<Intermediate<D>> }]>(t)
        .to_dm(&mut device.tdma)
}

/// Projects every row tile up to `last` by one output tile of the gate and the up projection.
#[inline]
fn widen<D: Spec, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    steps: &Steps<D, R<D>, Many, DEPTH, EPSILON>,
    last: usize,
    spread: &HiddenHbm<D::Size>,
    weights: &(<Many as Mode<D>>::ReadyGate, <Many as Mode<D>>::ReadyGate),
    into: &mut Inter<D>,
    tile: usize,
) where
    Many: Mode<D>,
{
    let mut rows = Move::<GateRows<D, R<D>>>::new().forward(device, (spread, 0));
    for t in 0..last {
        let register = Fill::<GateTrf<D, R<D>>>::new().forward(device, &rows);
        rows = Move::<GateRows<D, R<D>>>::new().forward(device, (spread, t + 1));
        let product = steps.gated(device, &register, weights);
        steps.store_inter(device, into, &product, (t, tile));
    }
    let register = Fill::<GateTrf<D, R<D>>>::new().forward(device, &rows);
    let product = steps.gated(device, &register, weights);
    steps.store_inter(device, into, &product, (last, tile));
}

/// Row tile `t` of the residual stream plus the down projection's.
#[inline]
fn sum_down<D: Spec, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    steps: &Steps<D, R<D>, Many, DEPTH, EPSILON>,
    middle: &ResidualHbm<D>,
    down: &DownOut<D, R<D>, Tiles<D>>,
    t: usize,
) -> Residual<D, R<D>>
where
    Many: Mode<D>,
{
    let residual = Move::<Residual<D, R<D>>>::new().forward(device, (middle, t));
    let mut rows = Act::<D, R<D>>::new();
    down.view()
        .tile::<Tiles<D>, 1, m![
            { Tiles<D> } = 1 # ({ Tiles<D> }),
            { Symbol<Hidden<D>> } % ({ Symbol<D::DownPart> }) / ({ Symbol<D::DownTile> }),
            { Symbol<R<D>> } % 8,
            { Symbol<Hidden<D>> } % ({ Symbol<D::DownTile> })
        ]>(t)
        .to_dm_view(&mut device.tdma, rows.view_mut());
    steps.add(device, &residual, &rows)
}
