//! A launch of at most one tile of `R` rows, its layers in one straight line.
//!
//! - Weights are most of a layer's transfer time, so the next weight tile is always queued before
//!   the tile in hand is multiplied.
//! - A projection's input reaches its register through HBM, which lands one copy in every output
//!   group's slices.

use super::{rows::*, *};

pub(super) struct Single<D, R, M, const DEPTH: usize, const EPSILON: usize>(
    PhantomData<fn() -> (D, R, M)>,
);

impl<D, R, M, const DEPTH: usize, const EPSILON: usize> Single<D, R, M, DEPTH, EPSILON> {
    pub(super) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<D: Spec, R: AxisName, M: Mode<D>, const DEPTH: usize, const EPSILON: usize>
    Module<(&D::Stack<DEPTH>, HiddenHbm<D::Size>, Launch<'_, D::Size>)>
    for Single<D, R, M, DEPTH, EPSILON>
{
    type Output = HiddenHbm<D::Size>;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (stack, input, launch): (&D::Stack<DEPTH>, HiddenHbm<D::Size>, Launch<'_, D::Size>),
    ) -> HiddenHbm<D::Size> {
        let Launch {
            rotation,
            mut cache,
            work,
            ..
        } = launch;
        let t = 0;
        let constants = D::constants(device, stack);
        let x = Move::<Act<D, R>>::new().forward(device, (&input, t));
        let mut x: Residual<D, R> = Convert::<f32>::new().forward(device, &x);
        let mut ahead = D::stage_heads(device, &D::layer(stack, 0));
        for l in 0..DEPTH {
            let this = D::layer(stack, l);
            let next = D::layer(stack, (l + 1) % DEPTH);
            let steps = Steps::<D, R, M, DEPTH, EPSILON>::new(&constants, l);
            let (w_q, w_k, w_v) = ahead;
            let mut spread = HiddenHbm::<D::Size>::new();

            let gain = Move::<NormGain<D, R>>::new().forward(device, D::input_norm(&this));
            let gains = D::head_gains(device, &this);
            let rows = HiddenNorm::<D, EPSILON>::new(()).forward(device, (&x, &gain));
            spread = Move::<HiddenHbm<D::Size>>::new().forward(device, (spread, t, &rows));
            let query = Move::<QueryRows<D, R>>::new().forward(device, (&spread, t));
            let key = D::apart(device, |device| {
                Move::<KeyRows<D, R>>::new().forward(device, (&spread, t))
            });
            let gain = Move::<NormGain<D, R>>::new().forward(device, D::post_norm(&this));
            let weights = (
                M::ready_query(device, &constants, steps.entry(Kind::Query), w_q),
                M::ready_key(device, &constants, steps.entry(Kind::Key), w_k),
                M::ready_key(device, &constants, steps.entry(Kind::Value), w_v),
            );
            let rows = steps.fill_heads(device, &query, &key);
            let (q, k, v) = steps.heads(device, &rows, &weights, &gains, (rotation, t));
            let q_hbm = Move::<QRowsHbm<D>>::new().forward(device, (QRowsHbm::<D>::new(), t, &q));
            let k_hbm = Move::<KvRowsHbm<D>>::new().forward(device, (KvRowsHbm::<D>::new(), t, &k));
            let v_hbm = Move::<KvRowsHbm<D>>::new().forward(device, (KvRowsHbm::<D>::new(), t, &v));

            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let history = paged::Retained {
                pool: Slot {
                    blocks: &*cache.blocks,
                    entry: l * cache.stride,
                },
                key: &k_hbm,
                value: &v_hbm,
                read: &Gather,
            };
            let mut w_o = D::output_place();
            let mut attended = QRowsHbm::<D>::new();
            let guest = D::guest(&this);
            PagedAttn::<D>::default().forward(
                device,
                (&q_hbm, &history, work, (&guest, &mut w_o), &mut attended),
            );
            // SAFETY: a row's query heads in turn are its features.
            let attended = unsafe {
                attended.reshape::<Chip, m![{ Symbol<Reach<D>> }, { Symbol<QWidth<D>> }]>()
            };

            let rows = Move::<OutputRows<D, R>>::new().forward(device, (&attended, t));
            let mut pending = D::stage_gate_up(device, &this, 0);
            let w_o = M::ready_output(device, &constants, steps.entry(Kind::Output), w_o);
            let rows = Fill::<OutputTrf<D, R>>::new().forward(device, &rows);
            let o = steps.output(device, &rows, &w_o);
            let middle = steps.add(device, &x, &o);
            let rows = HiddenNorm::<D, EPSILON>::new(()).forward(device, (&middle, &gain));
            spread = Move::<HiddenHbm<D::Size>>::new().forward(device, (spread, t, &rows));
            let rows = Move::<GateRows<D, R>>::new().forward(device, (&spread, t));
            let rows = Fill::<GateTrf<D, R>>::new().forward(device, &rows);
            let mut inter = InterHbm::<D, R, m![1]>::new();
            let last = const { D::InterPart::SIZE / D::InterTile::SIZE - 1 };
            #[unroll]
            for tile in 0..const { D::InterPart::SIZE / D::InterTile::SIZE - 1 } {
                let following = D::stage_gate_up(device, &this, tile + 1);
                let weights = (
                    M::ready_gate(device, &constants, steps.entry(Kind::Gate), pending.0),
                    M::ready_gate(device, &constants, steps.entry(Kind::Up), pending.1),
                );
                let product = steps.gated(device, &rows, &weights);
                steps.store_inter(device, &mut inter, &product, (0, tile));
                pending = following;
            }
            let mut lowering = D::stage_down(device, &this, 0);
            let weights = (
                M::ready_gate(device, &constants, steps.entry(Kind::Gate), pending.0),
                M::ready_gate(device, &constants, steps.entry(Kind::Up), pending.1),
            );
            let product = steps.gated(device, &rows, &weights);
            steps.store_inter(device, &mut inter, &product, (0, last));

            let rows: DownRows<D, R> = inter
                .view()
                .tile::<m![1], 1, m![1 = 1 # 1, R, { Symbol<Intermediate<D>> }]>(t)
                .to_dm(&mut device.tdma);
            let rows = Fill::<DownTrf<D, R>>::new().forward(device, &rows);
            let mut down = DownOut::<D, R, m![1]>::new();
            let last = const { D::DownPart::SIZE / D::DownTile::SIZE - 1 };
            #[unroll]
            for tile in 0..const { D::DownPart::SIZE / D::DownTile::SIZE - 1 } {
                let following = D::stage_down(device, &this, tile + 1);
                let weight = M::ready_down(device, &constants, steps.entry(Kind::Down), lowering);
                let lowered = steps.down(device, &rows, &weight);
                steps.store_lowered(device, &mut down, &lowered, (0, tile));
                lowering = following;
            }
            ahead = D::stage_heads(device, &next);
            let weight = M::ready_down(device, &constants, steps.entry(Kind::Down), lowering);
            let lowered = steps.down(device, &rows, &weight);
            steps.store_lowered(device, &mut down, &lowered, (0, last));
            let down = Move::<Act<D, R>>::new().forward(device, &down);
            x = steps.add(device, &middle, &down);
        }
        let x: Act<D, R> = Convert::<bf16>::new().forward(device, &x);
        Move::<HiddenHbm<D::Size>>::new().forward(device, (input, t, &x))
    }
}
