//! A launch of at most one tile of `R` rows, its layers in one straight line.
//!
//! - Weights are most of a layer's transfer time, so the next weight tile is always queued before
//!   the tile in hand is multiplied.
//! - A projection's input reaches its register through HBM, which lands one copy in every output
//!   group's slices.

use super::{
    super::{rows::*, *},
    form::ready,
};

pub(crate) struct Single<R>(PhantomData<fn() -> R>);

impl<R> Single<R> {
    pub(crate) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<R: AxisName> Module<(&Stack<DEPTH>, HiddenHbm, Launch<'_>)> for Single<R> {
    type Output = HiddenHbm;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (stack, input, launch): (&Stack<DEPTH>, HiddenHbm, Launch<'_>),
    ) -> HiddenHbm {
        let Launch {
            rotation,
            mut cache,
            work,
            ..
        } = launch;
        let t = 0;
        let constants = constants(device, stack);
        let x = Move::<Act<R>>::new().forward(device, (&input, t));
        let mut x: Residual<R> = Convert::<f32>::new().forward(device, &x);
        let mut ahead = stage_heads(device, &layer(stack, 0));
        for l in 0..DEPTH {
            let this = layer(stack, l);
            let next = layer(stack, (l + 1) % DEPTH);
            let steps = Steps::<R>::new(&constants, l);
            let (w_q, w_k, w_v) = ahead;
            let mut spread = HiddenHbm::new();

            let gain =
                Move::<NormGain<R>>::new().forward(device, &this.input_layernorm.weight.tensor);
            let gains = head_gains(device, &this);
            let rows = HiddenNorm::new(()).forward(device, (&x, &gain));
            spread = Move::<HiddenHbm>::new().forward(device, (spread, t, &rows));
            let query = Move::<QueryRows<R>>::new().forward(device, (&spread, t));
            let key = apart(device, |device| {
                Move::<KeyRows<R>>::new().forward(device, (&spread, t))
            });
            let gain = Move::<NormGain<R>>::new()
                .forward(device, &this.post_attention_layernorm.weight.tensor);
            let weights = (
                ready(device, &constants, steps.entry(Kind::Query), w_q),
                ready(device, &constants, steps.entry(Kind::Key), w_k),
                ready(device, &constants, steps.entry(Kind::Value), w_v),
            );
            let rows = steps.fill_heads(device, &query, &key);
            let (q, k, v) = steps.heads(device, &rows, &weights, &gains, (rotation, t));
            let q_hbm = Move::<QRowsHbm>::new().forward(device, (QRowsHbm::new(), t, &q));
            let k_hbm = Move::<KvRowsHbm>::new().forward(device, (KvRowsHbm::new(), t, &k));
            let v_hbm = Move::<KvRowsHbm>::new().forward(device, (KvRowsHbm::new(), t, &v));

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
            let mut w_o = Guest::place();
            let mut attended = QRowsHbm::new();
            PagedAttn::default().forward(
                device,
                (
                    &q_hbm,
                    &history,
                    work,
                    (&Guest(&this), &mut w_o),
                    &mut attended,
                ),
            );
            // SAFETY: a row's query heads in turn are its features.
            let attended = unsafe { attended.reshape::<Chip, m![Reach, QWidth]>() };

            let rows = Move::<OutputRows<R>>::new().forward(device, (&attended, t));
            let mut pending = stage_gate_up(device, &this, 0);
            let w_o = ready(device, &constants, steps.entry(Kind::Output), w_o);
            let rows = Fill::<OutputTrf<R>>::new().forward(device, &rows);
            let o = steps.output(device, &rows, &w_o);
            let middle = steps.add(device, &x, &o);
            let rows = HiddenNorm::new(()).forward(device, (&middle, &gain));
            spread = Move::<HiddenHbm>::new().forward(device, (spread, t, &rows));
            let rows = Move::<GateRows<R>>::new().forward(device, (&spread, t));
            let rows = Fill::<GateTrf<R>>::new().forward(device, &rows);
            let mut inter = InterHbm::<R, m![1]>::new();
            let last = const { InterPart::SIZE / InterTile::SIZE - 1 };
            #[unroll]
            for tile in 0..const { InterPart::SIZE / InterTile::SIZE - 1 } {
                let following = stage_gate_up(device, &this, tile + 1);
                let weights = (
                    ready(device, &constants, steps.entry(Kind::Gate), pending.0),
                    ready(device, &constants, steps.entry(Kind::Up), pending.1),
                );
                let product = steps.gated(device, &rows, &weights);
                steps.store_inter(device, &mut inter, &product, (0, tile));
                pending = following;
            }
            let mut lowering = stage_down(device, &this, 0);
            let weights = (
                ready(device, &constants, steps.entry(Kind::Gate), pending.0),
                ready(device, &constants, steps.entry(Kind::Up), pending.1),
            );
            let product = steps.gated(device, &rows, &weights);
            steps.store_inter(device, &mut inter, &product, (0, last));

            let rows: DownRows<R> = inter.to_dm(&mut device.tdma);
            let rows = Fill::<DownTrf<R>>::new().forward(device, &rows);
            let mut down = DownOut::<R, m![1]>::new();
            let last = const { DownPart::SIZE / DownTile::SIZE - 1 };
            #[unroll]
            for tile in 0..const { DownPart::SIZE / DownTile::SIZE - 1 } {
                let following = stage_down(device, &this, tile + 1);
                let weight = ready(device, &constants, steps.entry(Kind::Down), lowering);
                let lowered: Lowered<R> = steps.multiply(device, &rows, &weight, Kind::Down);
                steps.store_lowered(device, &mut down, &lowered, (0, tile));
                lowering = following;
            }
            ahead = stage_heads(device, &next);
            let weight = ready(device, &constants, steps.entry(Kind::Down), lowering);
            let lowered: Lowered<R> = steps.multiply(device, &rows, &weight, Kind::Down);
            steps.store_lowered(device, &mut down, &lowered, (0, last));
            let down = Move::<Act<R>>::new().forward(device, &down);
            x = steps.add(device, &middle, &down);
        }
        let x: Act<R> = Convert::<bf16>::new().forward(device, &x);
        Move::<HiddenHbm>::new().forward(device, (input, t, &x))
    }
}
