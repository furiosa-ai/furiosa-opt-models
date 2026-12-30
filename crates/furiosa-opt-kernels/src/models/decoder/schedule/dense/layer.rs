//! The layer schedule of BF16 contractions over generic ops, by a launch's rows.
//!
//! - A tile's rows cost a contraction and the copies its registers take what the whole tile does. A
//!   launch's code is one task's at most, which holds two straight layers beside the tiled one; more
//!   than 16 rows take the tiled one, whose loops also run once.
//! - A layer's gate, up and down weights together do not fit DM, so each comes in output tiles.
//!   They are most of its transfer time, so the next tile is always queued before the one in hand
//!   is multiplied.
//! - A straight layer's rows reach a projection's register through HBM, which lands one copy in
//!   every output group's slices.
//! - A stage of the tiled layer runs over the live tiles of `Wide` rows, which fill at most one
//!   register bank, and each weight tile meets all of them before the next takes its place. A
//!   tile's rows load while the tile before multiplies, once its register holds that tile's.
//! - [`Spec`] and [`Mode`] say how a model's weights land and multiply; [`rows`] is how rows lie.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    Capacity, ClInter, ClO, ClQ, DownWS, Few, GateS, Groups, Hidden, Intermediate, KeyS, Many,
    Mode, OutputS, QWidth, QueryS, Reach, Spec,
};
use crate::Module;
use crate::functional::F32;
use crate::functional::activation::elementwise::Convert;
use crate::functional::activation::elementwise::add::add_held;
use crate::functional::activation::swiglu::swiglu;
use crate::functional::attention;
use crate::functional::attention::full::paged;
use crate::functional::embedding::gather::Gather;
use crate::functional::embedding::scatter::Scatter;
use crate::functional::normalization::norm_parts;
use crate::functional::rotary::Rotary;
use crate::models::decoder::schedule::serve::{HiddenHbm, Launch, SCALE};
use crate::models::decoder::{Head, KvHeads};
use crate::primitives::{Transport, contramap};
use crate::tensor::Chip;
use crate::tensor::cache::Layer as Slot;
use rows::*;

pub(super) mod rows;

axes![Rows8 = 8, Rows16 = 16];

/// A layer's projections, in the order a launch holds what restoring their weights reads.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Query,
    Key,
    Value,
    Output,
    Gate,
    Up,
    Down,
}

type ResidualHbm<D> = HbmTensor<f32, Chip, m![{ Symbol<Capacity> }, { Symbol<Hidden<D>> }]>;

type PagedAttn<D> = attention::Attention<PhantomData<(KvHeads, Groups<D>, Head)>, F32<SCALE>>;
type ClRep = m![2];
type QRowsHbm<D> =
    HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, { Symbol<Groups<D>> }, Head]>;
type KvRowsHbm = HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, Head]>;

/// Every layer of a dense stack over a launch's live rows: the last layer's rows.
#[inline]
pub(crate) fn forward<D: Spec, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    stack: &D::Stack<DEPTH>,
    input: HiddenHbm<D::Size>,
    launch: Launch<'_, D::Size>,
) -> HiddenHbm<D::Size>
where
    Few: Mode<D>,
    Many: Mode<D>,
{
    let Launch {
        rows,
        rotation: (low, high),
        mut cache,
        work,
    } = launch;
    if rows <= Rows8::SIZE {
        // # One tile of 8 rows, whose weights multiply as they are stored
        type R = Rows8;
        let constants = D::constants(device, stack);
        let t = 0;
        let x = contramap::<Act<D, R>, { Transport::Tdma }, (), _>(device, (&input, t));
        let mut x: Residual<D, R> = Convert::<f32>::new().forward(device, &x);
        let mut ahead = D::stage_heads(device, &D::layer(stack, 0));
        for l in 0..DEPTH {
            let this = D::layer(stack, l);
            let next = D::layer(stack, (l + 1) % DEPTH);
            // Where the launch holds what restoring this layer's weight of a kind reads.
            let entry = |kind: Kind| kind as usize * DEPTH + l;
            let (w_q, w_k, w_v) = ahead;
            let mut spread = HiddenHbm::<D::Size>::new();

            // # Query, key and value heads
            let gain = contramap::<NormGain<D, R>, { Transport::Tdma }, (), _>(
                device,
                D::input_norm(&this),
            );
            let (gain_q, gain_k) = D::head_gains(device, &this);
            let rows =
                norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            spread = contramap::<HiddenHbm<D::Size>, { Transport::Tdma }, (), _>(
                device,
                (spread, t, &rows),
            );
            let query =
                contramap::<QueryRows<D, R>, { Transport::Tdma }, (), _>(device, (&spread, t));
            let key = D::apart(device, |device| {
                contramap::<KeyRows<D, R>, { Transport::Tdma }, (), _>(device, (&spread, t))
            });
            let gain = contramap::<NormGain<D, R>, { Transport::Tdma }, (), _>(
                device,
                D::post_norm(&this),
            );
            let (w_q, w_k, w_v) = (
                Few::ready_query(device, &constants, entry(Kind::Query), w_q),
                Few::ready_key(device, &constants, entry(Kind::Key), w_k),
                Few::ready_key(device, &constants, entry(Kind::Value), w_v),
            );
            let query =
                contramap::<QueryTrf<D, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &query);
            let key = D::apart_from(device, &key, |device, rows| {
                contramap::<KeyTrf<D, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, rows)
            });
            let (q, k, v) = {
                let key = D::key_register(&query, &key);
                let q = Few::mul_query(device, &query, &w_q, &constants, entry(Kind::Query));
                let q: QStore<D, R> = D::split_heads(device, q);
                let k = Few::mul_key(device, key, &w_k, &constants, entry(Kind::Key));
                let v = Few::mul_key(device, key, &w_v, &constants, entry(Kind::Value));
                let q = D::normalize_head::<_, _, EPSILON>(device, q, &gain_q);
                let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
                let k = D::normalize_head::<_, _, EPSILON>(device, k, &gain_k);
                let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
                (q, k, v)
            };
            let q_hbm = contramap::<QRowsHbm<D>, { Transport::Tdma }, (), _>(
                device,
                (QRowsHbm::<D>::new(), t, &q),
            );
            let k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(
                device,
                (KvRowsHbm::new(), t, &k),
            );
            let v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(
                device,
                (KvRowsHbm::new(), t, &v),
            );

            // # Attention over the cache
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
            let attended =
                unsafe { attended.reshape::<Chip, m![{ Symbol<Reach> }, { Symbol<QWidth<D>> }]>() };

            // # Output projection
            let rows =
                contramap::<OutputRows<D, R>, { Transport::Tdma }, (), _>(device, (&attended, t));
            let mut pending = D::stage_gate_up(device, &this, 0);
            let w_o = Few::ready_output(device, &constants, entry(Kind::Output), w_o);
            let rows =
                contramap::<OutputTrf<D, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let o = {
                let o = Few::mul_output(device, &rows, &w_o, &constants, entry(Kind::Output));
                contramap::<Act<D, R>, { Transport::Tdma }, (), _>(device, &o)
            };
            let middle = {
                let added =
                    contramap::<AddedRows<D, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &o);
                add_held(device, &x, &added)
            };

            // # Gated feed-forward, an output tile at a time
            let rows =
                norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &middle, &gain);
            spread = contramap::<HiddenHbm<D::Size>, { Transport::Tdma }, (), _>(
                device,
                (spread, t, &rows),
            );
            let rows =
                contramap::<GateRows<D, R>, { Transport::Tdma }, (), _>(device, (&spread, t));
            let rows =
                contramap::<GateTrf<D, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let mut inter = InterHbm::<D, R, m![1]>::new();
            let last = const { D::InterPart::SIZE / D::InterTile::SIZE - 1 };
            #[unroll]
            for tile in 0..const { D::InterPart::SIZE / D::InterTile::SIZE - 1 } {
                let following = D::stage_gate_up(device, &this, tile + 1);
                let (w_gate, w_up) = (
                    Few::ready_gate(device, &constants, entry(Kind::Gate), pending.0),
                    Few::ready_gate(device, &constants, entry(Kind::Up), pending.1),
                );
                let product = {
                    let gate = Few::mul_gate(device, &rows, &w_gate, &constants, entry(Kind::Gate));
                    let up = Few::mul_gate(device, &rows, &w_up, &constants, entry(Kind::Up));
                    swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                };
                let place = inter
                    .view_mut()
                    .tile::<m![1], 1, InterRow<D, R, m![1]>>(0)
                    .tile::<InterTiles<D>, 1, InterPlace<D, R, m![1]>>(tile);
                contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
                pending = following;
            }
            let mut lowering = D::stage_down(device, &this, 0);
            let (w_gate, w_up) = (
                Few::ready_gate(device, &constants, entry(Kind::Gate), pending.0),
                Few::ready_gate(device, &constants, entry(Kind::Up), pending.1),
            );
            let product = {
                let gate = Few::mul_gate(device, &rows, &w_gate, &constants, entry(Kind::Gate));
                let up = Few::mul_gate(device, &rows, &w_up, &constants, entry(Kind::Up));
                swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
            };
            let place = inter
                .view_mut()
                .tile::<m![1], 1, InterRow<D, R, m![1]>>(0)
                .tile::<InterTiles<D>, 1, InterPlace<D, R, m![1]>>(last);
            contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));

            // # Down projection, an output tile at a time
            let rows = contramap::<DownRows<D, R>, { Transport::Tdma }, (), _>(
                device,
                inter.view().tile::<m![1], 1, InterRead<D, R, m![1]>>(t),
            );
            let rows =
                contramap::<DownTrf<D, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let mut down = DownOut::<D, R, m![1]>::new();
            let last = const { D::DownPart::SIZE / D::DownTile::SIZE - 1 };
            #[unroll]
            for tile in 0..const { D::DownPart::SIZE / D::DownTile::SIZE - 1 } {
                let following = D::stage_down(device, &this, tile + 1);
                let weight = Few::ready_down(device, &constants, entry(Kind::Down), lowering);
                let lowered = Few::mul_down(device, &rows, &weight, &constants, entry(Kind::Down));
                let place = down
                    .view_mut()
                    .tile::<m![1], 1, LoweredRow<D, R, m![1]>>(0)
                    .tile::<DownTiles<D>, 1, LoweredPlace<D, R, m![1]>>(tile);
                contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
                lowering = following;
            }
            ahead = D::stage_heads(device, &next);
            let weight = Few::ready_down(device, &constants, entry(Kind::Down), lowering);
            let lowered = Few::mul_down(device, &rows, &weight, &constants, entry(Kind::Down));
            let place = down
                .view_mut()
                .tile::<m![1], 1, LoweredRow<D, R, m![1]>>(0)
                .tile::<DownTiles<D>, 1, LoweredPlace<D, R, m![1]>>(last);
            contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
            let down = contramap::<Act<D, R>, { Transport::Tdma }, (), _>(device, &down);
            x = {
                let added = contramap::<AddedRows<D, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &down,
                );
                add_held(device, &middle, &added)
            };
        }
        let x: Act<D, R> = Convert::<bf16>::new().forward(device, &x);
        contramap::<HiddenHbm<D::Size>, { Transport::Tdma }, (), _>(device, (input, t, &x))
    } else if rows <= Rows16::SIZE {
        // # One tile of 16 rows
        type R = Rows16;
        let constants = D::constants(device, stack);
        let t = 0;
        let x = contramap::<Act<D, R>, { Transport::Tdma }, (), _>(device, (&input, t));
        let mut x: Residual<D, R> = Convert::<f32>::new().forward(device, &x);
        let mut ahead = D::stage_heads(device, &D::layer(stack, 0));
        for l in 0..DEPTH {
            let this = D::layer(stack, l);
            let next = D::layer(stack, (l + 1) % DEPTH);
            // Where the launch holds what restoring this layer's weight of a kind reads.
            let entry = |kind: Kind| kind as usize * DEPTH + l;
            let (w_q, w_k, w_v) = ahead;
            let mut spread = HiddenHbm::<D::Size>::new();

            // # Query, key and value heads
            let gain = contramap::<NormGain<D, R>, { Transport::Tdma }, (), _>(
                device,
                D::input_norm(&this),
            );
            let (gain_q, gain_k) = D::head_gains(device, &this);
            let rows =
                norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            spread = contramap::<HiddenHbm<D::Size>, { Transport::Tdma }, (), _>(
                device,
                (spread, t, &rows),
            );
            let query =
                contramap::<QueryRows<D, R>, { Transport::Tdma }, (), _>(device, (&spread, t));
            let key = D::apart(device, |device| {
                contramap::<KeyRows<D, R>, { Transport::Tdma }, (), _>(device, (&spread, t))
            });
            let gain = contramap::<NormGain<D, R>, { Transport::Tdma }, (), _>(
                device,
                D::post_norm(&this),
            );
            let (w_q, w_k, w_v) = (
                Many::ready_query(device, &constants, entry(Kind::Query), w_q),
                Many::ready_key(device, &constants, entry(Kind::Key), w_k),
                Many::ready_key(device, &constants, entry(Kind::Value), w_v),
            );
            let query =
                contramap::<QueryTrf<D, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &query);
            let key = D::apart_from(device, &key, |device, rows| {
                contramap::<KeyTrf<D, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, rows)
            });
            let (q, k, v) = {
                let key = D::key_register(&query, &key);
                let q = Many::mul_query(device, &query, &w_q, &constants, entry(Kind::Query));
                let q: QStore<D, R> = D::split_heads(device, q);
                let k = Many::mul_key(device, key, &w_k, &constants, entry(Kind::Key));
                let v = Many::mul_key(device, key, &w_v, &constants, entry(Kind::Value));
                let q = D::normalize_head::<_, _, EPSILON>(device, q, &gain_q);
                let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
                let k = D::normalize_head::<_, _, EPSILON>(device, k, &gain_k);
                let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
                (q, k, v)
            };
            let q_hbm = contramap::<QRowsHbm<D>, { Transport::Tdma }, (), _>(
                device,
                (QRowsHbm::<D>::new(), t, &q),
            );
            let k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(
                device,
                (KvRowsHbm::new(), t, &k),
            );
            let v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(
                device,
                (KvRowsHbm::new(), t, &v),
            );

            // # Attention over the cache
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
            let attended =
                unsafe { attended.reshape::<Chip, m![{ Symbol<Reach> }, { Symbol<QWidth<D>> }]>() };

            // # Output projection
            let rows =
                contramap::<OutputRows<D, R>, { Transport::Tdma }, (), _>(device, (&attended, t));
            let mut pending = D::stage_gate_up(device, &this, 0);
            let w_o = Many::ready_output(device, &constants, entry(Kind::Output), w_o);
            let rows =
                contramap::<OutputTrf<D, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let o = {
                let o = Many::mul_output(device, &rows, &w_o, &constants, entry(Kind::Output));
                contramap::<Act<D, R>, { Transport::Tdma }, (), _>(device, &o)
            };
            let middle = {
                let added =
                    contramap::<AddedRows<D, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &o);
                add_held(device, &x, &added)
            };

            // # Gated feed-forward, an output tile at a time
            let rows =
                norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &middle, &gain);
            spread = contramap::<HiddenHbm<D::Size>, { Transport::Tdma }, (), _>(
                device,
                (spread, t, &rows),
            );
            let rows =
                contramap::<GateRows<D, R>, { Transport::Tdma }, (), _>(device, (&spread, t));
            let rows =
                contramap::<GateTrf<D, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let mut inter = InterHbm::<D, R, m![1]>::new();
            let last = const { D::InterPart::SIZE / D::InterTile::SIZE - 1 };
            #[unroll]
            for tile in 0..const { D::InterPart::SIZE / D::InterTile::SIZE - 1 } {
                let following = D::stage_gate_up(device, &this, tile + 1);
                let (w_gate, w_up) = (
                    Many::ready_gate(device, &constants, entry(Kind::Gate), pending.0),
                    Many::ready_gate(device, &constants, entry(Kind::Up), pending.1),
                );
                let product = {
                    let gate =
                        Many::mul_gate(device, &rows, &w_gate, &constants, entry(Kind::Gate));
                    let up = Many::mul_gate(device, &rows, &w_up, &constants, entry(Kind::Up));
                    swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                };
                let place = inter
                    .view_mut()
                    .tile::<m![1], 1, InterRow<D, R, m![1]>>(0)
                    .tile::<InterTiles<D>, 1, InterPlace<D, R, m![1]>>(tile);
                contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
                pending = following;
            }
            let mut lowering = D::stage_down(device, &this, 0);
            let (w_gate, w_up) = (
                Many::ready_gate(device, &constants, entry(Kind::Gate), pending.0),
                Many::ready_gate(device, &constants, entry(Kind::Up), pending.1),
            );
            let product = {
                let gate = Many::mul_gate(device, &rows, &w_gate, &constants, entry(Kind::Gate));
                let up = Many::mul_gate(device, &rows, &w_up, &constants, entry(Kind::Up));
                swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
            };
            let place = inter
                .view_mut()
                .tile::<m![1], 1, InterRow<D, R, m![1]>>(0)
                .tile::<InterTiles<D>, 1, InterPlace<D, R, m![1]>>(last);
            contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));

            // # Down projection, an output tile at a time
            let rows = contramap::<DownRows<D, R>, { Transport::Tdma }, (), _>(
                device,
                inter.view().tile::<m![1], 1, InterRead<D, R, m![1]>>(t),
            );
            let rows =
                contramap::<DownTrf<D, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &rows);
            let mut down = DownOut::<D, R, m![1]>::new();
            let last = const { D::DownPart::SIZE / D::DownTile::SIZE - 1 };
            #[unroll]
            for tile in 0..const { D::DownPart::SIZE / D::DownTile::SIZE - 1 } {
                let following = D::stage_down(device, &this, tile + 1);
                let weight = Many::ready_down(device, &constants, entry(Kind::Down), lowering);
                let lowered = Many::mul_down(device, &rows, &weight, &constants, entry(Kind::Down));
                let place = down
                    .view_mut()
                    .tile::<m![1], 1, LoweredRow<D, R, m![1]>>(0)
                    .tile::<DownTiles<D>, 1, LoweredPlace<D, R, m![1]>>(tile);
                contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
                lowering = following;
            }
            ahead = D::stage_heads(device, &next);
            let weight = Many::ready_down(device, &constants, entry(Kind::Down), lowering);
            let lowered = Many::mul_down(device, &rows, &weight, &constants, entry(Kind::Down));
            let place = down
                .view_mut()
                .tile::<m![1], 1, LoweredRow<D, R, m![1]>>(0)
                .tile::<DownTiles<D>, 1, LoweredPlace<D, R, m![1]>>(last);
            contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
            let down = contramap::<Act<D, R>, { Transport::Tdma }, (), _>(device, &down);
            x = {
                let added = contramap::<AddedRows<D, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &down,
                );
                add_held(device, &middle, &added)
            };
        }
        let x: Act<D, R> = Convert::<bf16>::new().forward(device, &x);
        contramap::<HiddenHbm<D::Size>, { Transport::Tdma }, (), _>(device, (input, t, &x))
    } else {
        // # Tiles of `Wide` rows
        let constants = D::constants(device, stack);
        let tiles = rows.div_ceil(D::Wide::SIZE);
        let last_rows = tiles - 1;
        let first = D::layer(stack, 0);
        let gain = contramap::<NormGain<D, Wide<D>>, { Transport::Tdma }, (), _>(
            device,
            D::input_norm(&first),
        );
        let (mut x_hbm, mut spread) = (ResidualHbm::<D>::new(), HiddenHbm::<D::Size>::new());
        for t in 0..tiles {
            let x = contramap::<Act<D, Wide<D>>, { Transport::Tdma }, (), _>(device, (&input, t));
            let x: Residual<D, Wide<D>> = Convert::<f32>::new().forward(device, &x);
            x_hbm = contramap::<ResidualHbm<D>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &x));
            let x = norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            spread = contramap::<HiddenHbm<D::Size>, { Transport::Tdma }, (), _>(
                device,
                (spread, t, &x),
            );
        }
        let mut ahead = D::stage_heads(device, &first);
        for l in 0..DEPTH {
            let this = D::layer(stack, l);
            let next = D::layer(stack, (l + 1) % DEPTH);
            // Where the launch holds what restoring this layer's weight of a kind reads.
            let entry = |kind: Kind| kind as usize * DEPTH + l;

            // # Query, key and value heads
            let (w_q, w_k, w_v) = ahead;
            let (gain_q, gain_k) = D::head_gains(device, &this);
            let w_o = D::stage_output(device, &this);
            let (w_q, w_k, w_v) = (
                Many::ready_query(device, &constants, entry(Kind::Query), w_q),
                Many::ready_key(device, &constants, entry(Kind::Key), w_k),
                Many::ready_key(device, &constants, entry(Kind::Value), w_v),
            );
            let (mut q_hbm, mut k_hbm, mut v_hbm) =
                (QRowsHbm::<D>::new(), KvRowsHbm::new(), KvRowsHbm::new());
            let mut query = contramap::<QueryRows<D, Wide<D>>, { Transport::Tdma }, (), _>(
                device,
                (&spread, 0),
            );
            let mut key = D::apart(device, |device| {
                contramap::<KeyRows<D, Wide<D>>, { Transport::Tdma }, (), _>(device, (&spread, 0))
            });
            for t in 0..last_rows {
                let query_trf =
                    contramap::<QueryTrf<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &query,
                    );
                let key_trf = D::apart_from(device, &key, |device, rows| {
                    contramap::<KeyTrf<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, rows,
                    )
                });
                query = contramap::<QueryRows<D, Wide<D>>, { Transport::Tdma }, (), _>(
                    device,
                    (&spread, t + 1),
                );
                key = D::apart(device, |device| {
                    contramap::<KeyRows<D, Wide<D>>, { Transport::Tdma }, (), _>(
                        device,
                        (&spread, t + 1),
                    )
                });
                let (q, k, v) = {
                    let key = D::key_register(&query_trf, &key_trf);
                    let q =
                        Many::mul_query(device, &query_trf, &w_q, &constants, entry(Kind::Query));
                    let q: QStore<D, Wide<D>> = D::split_heads(device, q);
                    let k = Many::mul_key(device, key, &w_k, &constants, entry(Kind::Key));
                    let v = Many::mul_key(device, key, &w_v, &constants, entry(Kind::Value));
                    let q = D::normalize_head::<_, _, EPSILON>(device, q, &gain_q);
                    let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
                    let k = D::normalize_head::<_, _, EPSILON>(device, k, &gain_k);
                    let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
                    (q, k, v)
                };
                q_hbm =
                    contramap::<QRowsHbm<D>, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
                k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
                v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));
            }
            let query_trf = contramap::<QueryTrf<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &query,
            );
            let key_trf = D::apart_from(device, &key, |device, rows| {
                contramap::<KeyTrf<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(device, rows)
            });
            let (q, k, v) = {
                let key = D::key_register(&query_trf, &key_trf);
                let q = Many::mul_query(device, &query_trf, &w_q, &constants, entry(Kind::Query));
                let q: QStore<D, Wide<D>> = D::split_heads(device, q);
                let k = Many::mul_key(device, key, &w_k, &constants, entry(Kind::Key));
                let v = Many::mul_key(device, key, &w_v, &constants, entry(Kind::Value));
                let q = D::normalize_head::<_, _, EPSILON>(device, q, &gain_q);
                let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, last_rows));
                let k = D::normalize_head::<_, _, EPSILON>(device, k, &gain_k);
                let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, last_rows));
                (q, k, v)
            };
            q_hbm = contramap::<QRowsHbm<D>, { Transport::Tdma }, (), _>(
                device,
                (q_hbm, last_rows, &q),
            );
            k_hbm =
                contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, last_rows, &k));
            v_hbm =
                contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, last_rows, &v));

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended = PagedAttn::<D>::default()
                .forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));
            // SAFETY: a row's query heads in turn are its features.
            let attended =
                unsafe { attended.reshape::<Chip, m![{ Symbol<Reach> }, { Symbol<QWidth<D>> }]>() };

            // # Output projection
            let gain = contramap::<NormGain<D, Wide<D>>, { Transport::Tdma }, (), _>(
                device,
                D::post_norm(&this),
            );
            let mut pending = D::stage_gate_up(device, &this, 0);
            let w_o = Many::ready_output(device, &constants, entry(Kind::Output), w_o);
            let mut middle = ResidualHbm::<D>::new();
            let mut rows = contramap::<OutputRows<D, Wide<D>>, { Transport::Tdma }, (), _>(
                device,
                (&attended, 0),
            );
            for t in 0..last_rows {
                let register =
                    contramap::<OutputTrf<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &rows,
                    );
                let residual = contramap::<Residual<D, Wide<D>>, { Transport::Tdma }, (), _>(
                    device,
                    (&x_hbm, t),
                );
                rows = contramap::<OutputRows<D, Wide<D>>, { Transport::Tdma }, (), _>(
                    device,
                    (&attended, t + 1),
                );
                let o = {
                    let o =
                        Many::mul_output(device, &register, &w_o, &constants, entry(Kind::Output));
                    contramap::<Act<D, Wide<D>>, { Transport::Tdma }, (), _>(device, &o)
                };
                let m = {
                    let added =
                        contramap::<AddedRows<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                            device, &o,
                        );
                    add_held(device, &residual, &added)
                };
                middle = contramap::<ResidualHbm<D>, { Transport::Tdma }, (), _>(
                    device,
                    (middle, t, &m),
                );
                let m =
                    norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &m, &gain);
                spread = contramap::<HiddenHbm<D::Size>, { Transport::Tdma }, (), _>(
                    device,
                    (spread, t, &m),
                );
            }
            let register = contramap::<OutputTrf<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &rows,
            );
            let residual = contramap::<Residual<D, Wide<D>>, { Transport::Tdma }, (), _>(
                device,
                (&x_hbm, last_rows),
            );
            let o = {
                let o = Many::mul_output(device, &register, &w_o, &constants, entry(Kind::Output));
                contramap::<Act<D, Wide<D>>, { Transport::Tdma }, (), _>(device, &o)
            };
            let m = {
                let added = contramap::<AddedRows<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &o,
                );
                add_held(device, &residual, &added)
            };
            middle = contramap::<ResidualHbm<D>, { Transport::Tdma }, (), _>(
                device,
                (middle, last_rows, &m),
            );
            let m = norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &m, &gain);
            spread = contramap::<HiddenHbm<D::Size>, { Transport::Tdma }, (), _>(
                device,
                (spread, last_rows, &m),
            );

            // # Gated feed-forward
            let mut inter = InterHbm::<D, Wide<D>, WidePlaces<D>>::new();
            #[unroll]
            for tile in 0..const { D::InterPart::SIZE / D::InterTile::SIZE - 1 } {
                let following = D::stage_gate_up(device, &this, tile + 1);
                let (w_gate, w_up) = (
                    Many::ready_gate(device, &constants, entry(Kind::Gate), pending.0),
                    Many::ready_gate(device, &constants, entry(Kind::Up), pending.1),
                );
                {
                    let mut rows = contramap::<GateRows<D, Wide<D>>, { Transport::Tdma }, (), _>(
                        device,
                        (&spread, 0),
                    );
                    for t in 0..last_rows {
                        let register = contramap::<
                            GateTrf<D, Wide<D>>,
                            { Transport::Direct(Tu::Sub) },
                            (),
                            _,
                        >(device, &rows);
                        rows = contramap::<GateRows<D, Wide<D>>, { Transport::Tdma }, (), _>(
                            device,
                            (&spread, t + 1),
                        );
                        let product = {
                            let gate = Many::mul_gate(
                                device,
                                &register,
                                &w_gate,
                                &constants,
                                entry(Kind::Gate),
                            );
                            let up = Many::mul_gate(
                                device,
                                &register,
                                &w_up,
                                &constants,
                                entry(Kind::Up),
                            );
                            swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                        };
                        let place = inter
                            .view_mut()
                            .tile::<WidePlaces<D>, 1, InterRow<D, Wide<D>, WidePlaces<D>>>(t)
                            .tile::<InterTiles<D>, 1, InterPlace<D, Wide<D>, WidePlaces<D>>>(tile);
                        contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
                    }
                    let register =
                        contramap::<GateTrf<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                            device, &rows,
                        );
                    let product = {
                        let gate = Many::mul_gate(
                            device,
                            &register,
                            &w_gate,
                            &constants,
                            entry(Kind::Gate),
                        );
                        let up =
                            Many::mul_gate(device, &register, &w_up, &constants, entry(Kind::Up));
                        swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                    };
                    let place = inter
                        .view_mut()
                        .tile::<WidePlaces<D>, 1, InterRow<D, Wide<D>, WidePlaces<D>>>(last_rows)
                        .tile::<InterTiles<D>, 1, InterPlace<D, Wide<D>, WidePlaces<D>>>(tile);
                    contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
                }
                pending = following;
            }
            let mut lowering = D::stage_down(device, &this, 0);
            let last = const { D::InterPart::SIZE / D::InterTile::SIZE - 1 };
            let (w_gate, w_up) = (
                Many::ready_gate(device, &constants, entry(Kind::Gate), pending.0),
                Many::ready_gate(device, &constants, entry(Kind::Up), pending.1),
            );
            {
                let mut rows = contramap::<GateRows<D, Wide<D>>, { Transport::Tdma }, (), _>(
                    device,
                    (&spread, 0),
                );
                for t in 0..last_rows {
                    let register =
                        contramap::<GateTrf<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                            device, &rows,
                        );
                    rows = contramap::<GateRows<D, Wide<D>>, { Transport::Tdma }, (), _>(
                        device,
                        (&spread, t + 1),
                    );
                    let product = {
                        let gate = Many::mul_gate(
                            device,
                            &register,
                            &w_gate,
                            &constants,
                            entry(Kind::Gate),
                        );
                        let up =
                            Many::mul_gate(device, &register, &w_up, &constants, entry(Kind::Up));
                        swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                    };
                    let place = inter
                        .view_mut()
                        .tile::<WidePlaces<D>, 1, InterRow<D, Wide<D>, WidePlaces<D>>>(t)
                        .tile::<InterTiles<D>, 1, InterPlace<D, Wide<D>, WidePlaces<D>>>(last);
                    contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
                }
                let register =
                    contramap::<GateTrf<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &rows,
                    );
                let product = {
                    let gate =
                        Many::mul_gate(device, &register, &w_gate, &constants, entry(Kind::Gate));
                    let up = Many::mul_gate(device, &register, &w_up, &constants, entry(Kind::Up));
                    swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up)
                };
                let place = inter
                    .view_mut()
                    .tile::<WidePlaces<D>, 1, InterRow<D, Wide<D>, WidePlaces<D>>>(last_rows)
                    .tile::<InterTiles<D>, 1, InterPlace<D, Wide<D>, WidePlaces<D>>>(last);
                contramap::<_, { Transport::Tdma }, (), _>(device, (product.view(), place));
            }

            // # Down projection
            let mut down = DownOut::<D, Wide<D>, WideTiles<D>>::new();
            #[unroll]
            for tile in 0..const { D::DownPart::SIZE / D::DownTile::SIZE - 1 } {
                let following = D::stage_down(device, &this, tile + 1);
                let weight = Many::ready_down(device, &constants, entry(Kind::Down), lowering);
                let mut rows = contramap::<DownRows<D, Wide<D>>, { Transport::Tdma }, (), _>(
                    device,
                    inter
                        .view()
                        .tile::<WidePlaces<D>, 1, InterRead<D, Wide<D>, WidePlaces<D>>>(0),
                );
                for t in 0..last_rows {
                    let register =
                        contramap::<DownTrf<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                            device, &rows,
                        );
                    rows = contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                        device,
                        inter
                            .view()
                            .tile::<WidePlaces<D>, 1, InterRead<D, Wide<D>, WidePlaces<D>>>(t + 1),
                    );
                    let lowered =
                        Many::mul_down(device, &register, &weight, &constants, entry(Kind::Down));
                    let place = down
                        .view_mut()
                        .tile::<WideTiles<D>, 1, LoweredRow<D, Wide<D>, WideTiles<D>>>(t)
                        .tile::<DownTiles<D>, 1, LoweredPlace<D, Wide<D>, WideTiles<D>>>(tile);
                    contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
                }
                let register =
                    contramap::<DownTrf<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &rows,
                    );
                let lowered =
                    Many::mul_down(device, &register, &weight, &constants, entry(Kind::Down));
                let place = down
                    .view_mut()
                    .tile::<WideTiles<D>, 1, LoweredRow<D, Wide<D>, WideTiles<D>>>(last_rows)
                    .tile::<DownTiles<D>, 1, LoweredPlace<D, Wide<D>, WideTiles<D>>>(tile);
                contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
                lowering = following;
            }
            ahead = D::stage_heads(device, &next);
            let gain = contramap::<NormGain<D, Wide<D>>, { Transport::Tdma }, (), _>(
                device,
                D::input_norm(&next),
            );
            let last = const { D::DownPart::SIZE / D::DownTile::SIZE - 1 };
            let weight = Many::ready_down(device, &constants, entry(Kind::Down), lowering);
            let mut rows = contramap::<DownRows<D, Wide<D>>, { Transport::Tdma }, (), _>(
                device,
                inter
                    .view()
                    .tile::<WidePlaces<D>, 1, InterRead<D, Wide<D>, WidePlaces<D>>>(0),
            );
            let mut register =
                contramap::<DownTrf<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &rows,
                );
            rows = contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                inter
                    .view()
                    .tile::<WidePlaces<D>, 1, InterRead<D, Wide<D>, WidePlaces<D>>>(1),
            );
            let lowered = Many::mul_down(device, &register, &weight, &constants, entry(Kind::Down));
            let place = down
                .view_mut()
                .tile::<WideTiles<D>, 1, LoweredRow<D, Wide<D>, WideTiles<D>>>(0)
                .tile::<DownTiles<D>, 1, LoweredPlace<D, Wide<D>, WideTiles<D>>>(last);
            contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
            register = contramap::<DownTrf<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &rows,
            );
            // The next layer's norm of a tile runs here too: its own loop would leave `Main`
            // idle.
            for t in 0..last_rows {
                rows = contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                    device,
                    inter
                        .view()
                        .tile::<WidePlaces<D>, 1, InterRead<D, Wide<D>, WidePlaces<D>>>(t + 2),
                );
                let lowered =
                    Many::mul_down(device, &register, &weight, &constants, entry(Kind::Down));
                let sum = {
                    let residual = contramap::<Residual<D, Wide<D>>, { Transport::Tdma }, (), _>(
                        device,
                        (&middle, t),
                    );
                    let mut rows = Act::<D, Wide<D>>::new();
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            down.view()
                                .tile::<WideTiles<D>, 1, LoweredRead<D, Wide<D>, WideTiles<D>>>(t),
                            rows.view_mut(),
                        ),
                    );
                    let added =
                        contramap::<AddedRows<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                            device, &rows,
                        );
                    add_held(device, &residual, &added)
                };
                register = contramap::<DownTrf<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &rows,
                );
                let normed = norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                    device, &sum, &gain,
                );
                x_hbm = contramap::<ResidualHbm<D>, { Transport::Tdma }, (), _>(
                    device,
                    (x_hbm, t, &sum),
                );
                spread = contramap::<HiddenHbm<D::Size>, { Transport::Tdma }, (), _>(
                    device,
                    (spread, t, &normed),
                );
                let place = down
                    .view_mut()
                    .tile::<WideTiles<D>, 1, LoweredRow<D, Wide<D>, WideTiles<D>>>(t + 1)
                    .tile::<DownTiles<D>, 1, LoweredPlace<D, Wide<D>, WideTiles<D>>>(last);
                contramap::<_, { Transport::Tdma }, (), _>(device, (lowered.view(), place));
            }
            let sum = {
                let residual = contramap::<Residual<D, Wide<D>>, { Transport::Tdma }, (), _>(
                    device,
                    (&middle, last_rows),
                );
                let mut rows = Act::<D, Wide<D>>::new();
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        down.view()
                            .tile::<WideTiles<D>, 1, LoweredRead<D, Wide<D>, WideTiles<D>>>(
                                last_rows,
                            ),
                        rows.view_mut(),
                    ),
                );
                let added = contramap::<AddedRows<D, Wide<D>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &rows,
                );
                add_held(device, &residual, &added)
            };
            let normed =
                norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &sum, &gain);
            x_hbm = contramap::<ResidualHbm<D>, { Transport::Tdma }, (), _>(
                device,
                (x_hbm, last_rows, &sum),
            );
            spread = contramap::<HiddenHbm<D::Size>, { Transport::Tdma }, (), _>(
                device,
                (spread, last_rows, &normed),
            );
        }

        // # The last layer's rows without their extra precision
        let mut output = input;
        for t in 0..tiles {
            let x =
                contramap::<Residual<D, Wide<D>>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let x: Act<D, Wide<D>> = Convert::<bf16>::new().forward(device, &x);
            output = contramap::<HiddenHbm<D::Size>, { Transport::Tdma }, (), _>(
                device,
                (output, t, &x),
            );
        }
        output
    }
}
