//! Every row of a launch from its token to the next one, in one loop over the layers.
//!
//! - A launch holds up to 1024 rows: a token of each of its decoding requests, then a run of one
//!   request's prompt. Both chips hold them all, and each half of every head and expert.
//! - Branches lie where a register file or a slice sets the bound: [`pass`] multiplies up to 8, 16,
//!   64 or 128 rows at a time, and more rows are more passes of 128 at a runtime count.
//! - The rows that a mixture adds join the residual in the next layer's first pass.

use crate::tensor::hbm;
use crate::tensor::layout::Cells;
use crate::tensor::prelude::*;
use crate::tensor::view;

use self::attend::heads::HeadTurns;
pub use self::attend::places::{Block16, PromptTiles, Rows, Tokens, W16, Window, Windows};
use self::attend::places::{One, Two, Wave512};
use self::attend::prompt::PromptHeads;
use self::attend::rows::Reader;
use self::attend::{heads, places};
use self::moe::blocks::Weights;
use self::moe::route;
use self::moe::route::Live;
use self::moe::shared::SharedExpert;
use self::moe::waves::Mixture;
use self::moe::{Eight as Lane8, Group, MaxRows, Pe};
use self::passes::fanned;
pub use self::passes::fanned::Eight;
use self::passes::fanned::{Cl, FannedPass, Out1, PassesOf, R8, R16, R64, R128, Row2};
use self::passes::wide::WidePass;
use self::pooled::lots::Recurrence;
use self::pooled::{Entries, KeyRows, Masks, ValueRows, lots, prompt};
pub use self::pooled::{Lots, Mask9, T, U};
use self::rates::LandedRates;
use super::per_chip;
use super::per_chip::ChipRows;
use super::readout::ChipHead;
use super::recurrent::map::StateRow;
use super::score::Head as Scorer;
use super::{
    ATTN_LAYERS, Attention, AttnLayer, Chips, Convolved, DELTA_LAYERS, DeltaLayer, ForCausalLM,
    Head, Hidden, KHead, KvHead, Lane, Layers, QHead, QueryGate, Rep, Rotated, SparseMoe, VHead,
    Values, Vocabulary,
};
use crate::primitives::contramap::moves::put;
use crate::tensor::cache::{Block, Blocks};
use crate::tensor::layout::Switched;
use crate::tensor::memory::Depth;
use crate::tensor::scalar::Index;
use crate::{Module, Scheduled};

axes![
    // Rows of the head's inputs that a chip looks up: half of a launch's.
    HalfRows = 512,
    // The chip whose rows a table holds.
    Owner = 2,
    Positions = 32768,
    Zeros = 2097152,
];

pub type HiddenHbm = HbmTensor<bf16, Chips, m![Rows, Hidden]>;
pub type KvBlocks = Blocks<KvHead, Head, Block, bf16, Chips>;
/// A table of up to `R` rows for each chip in turn.
pub type PerChip<R> = per_chip::PerChip<Chips, Owner, R>;

/// The entries of a layer that the prompt's request, or the only request of a launch, reads and
/// writes.
#[derive(DeviceSend)]
pub struct Seat {
    pub read: Index<Chips>,
    pub write: Index<Chips>,
    /// One if the request caches nothing yet, so that what it reads is cleared first.
    pub fresh: Index<Chips>,
}

/// The recurrent caches, and where the decoding requests lie in them.
pub type States = pooled::States<Chips, KHead, Rep>;
pub type Slots = pooled::Slots<Chips>;
pub type Offsets<W> = pooled::Offsets<Chips, W>;
type KeysHbm = pooled::KeysHbm<Chips, KHead>;
type ValuesHbm = pooled::ValuesHbm<Chips, KHead, Rep>;
type GatesHbm = pooled::GatesHbm<Chips, KHead, Rep>;

/// Where the rows' blocks lie.
pub type Places = places::Places<Chips>;
/// Heads of every row.
type HeadsHbm<N> = places::HeadsHbm<Chips, N, Head>;

/// The rotated part of a head at every row's position.
pub type Turns = heads::Turns<Chips, Rotated>;

/// What the blocks of a mixture count by, as [`route::Numbers`] names it.
#[derive(DeviceSend)]
pub struct Numbers {
    pub counts: HbmTensor<i32, Chips, m![MaxRows]>,
    pub lanes: HbmTensor<i32, Chips, m![MaxRows, Lane8]>,
    pub starts: HbmTensor<i32, Chips, m![Group, Pe]>,
}

/// What every launch reads alike.
#[derive(DeviceSend)]
pub struct Constants {
    pub masks: Masks<Chips>,
    pub numbers: Numbers,
    /// Places of the tokens of a window.
    pub tokens: HbmTensor<i32, Chips, m![Tokens]>,
    pub epsilon: HbmTensor<f32, Chips, m![1 # 8]>,
    /// What no layer has added yet, and an entry that no row reached.
    pub zeros: HbmTensor<bf16, Chips, m![Zeros]>,
}

/// A launch's rows and where their requests lie: a token of each of `decode` requests, then a run
/// of one request's prompt.
#[derive(DeviceSend)]
pub struct Input {
    pub live: Index<Chips>,
    pub decode: Index<Chips>,
    /// Tokens cached before the prompt's rows.
    pub history: Index<Chips>,
    /// Windows that the longest decoding request fills.
    pub windows: Index<Chips>,
    /// `live` in every lane.
    pub lanes: HbmTensor<i32, Chips, m![Eight]>,
    /// The rows' tokens, the same for each chip.
    pub tokens: PerChip<Rows>,
    /// The most rows a chip selects, and each chip's selected rows.
    pub selected: (Index<Chips>, PerChip<HalfRows>),
    pub slots: Slots,
    pub seat: Seat,
    pub places: Places,
    /// One for each row of the prompt from its first on, then zeros.
    pub prompt: HbmTensor<f32, Chips, m![Rows, Eight]>,
    pub turns: (Turns, Turns),
}

impl<'a> Module<(&'a Input, &'a Constants, &'a mut KvBlocks, &'a mut States)>
    for Scheduled<ForCausalLM>
{
    /// The tokens that follow each chip's selected rows, chip by chip; the ones past them are
    /// unspecified.
    type Output = PerChip<HalfRows>;

    const TOPOLOGY: Topology = Topology { chips: 2, pes: 8 };

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, constants, kv, states): (
            &'a Input,
            &'a Constants,
            &'a mut KvBlocks,
            &'a mut States,
        ),
    ) -> PerChip<HalfRows> {
        let model = &self.0.model;
        let backbone = &model.0;
        let table = backbone.embed_tokens.weight.held();
        let live = input.live.extent::<m![Rows]>();
        let rows = ChipRows::embed::<2, _, _, _, _, _>(device, table, &input.tokens, live);
        let hidden = layers::<DELTA_LAYERS, ATTN_LAYERS>(
            device,
            &backbone.layers,
            (input, constants),
            (kv, states),
            rows,
        );
        let (count, selected) = &input.selected;
        let count = count.extent::<m![HalfRows]>();
        let (head, ranks) = (&model.1.0, &model.1.1);
        let head = Scorer {
            weight: &head.weight,
            bias: &head.bias,
            ranks,
            tokens: Vocabulary::SIZE,
        };
        ChipHead::read::<2, _, _, _, _, _, _, _>(
            device,
            (&hidden, selected),
            count,
            (backbone.norm.weight.held(), &constants.epsilon),
            head,
        )
    }
}

type WavesOf<W> = PassesOf<Rows, W>;
type PassHbm<P, E, D = bf16> = fanned::PassHbm<Chips, P, E, D>;

/// A step's rows in passes of `R`.
type Passes<R, In = Hidden> = PassHbm<WavesOf<R>, m![R, In]>;
type Pass<R, Rep, Copies, First, Fan> = fanned::Pass<Chips, R, Rep, Copies, First, Fan>;
type Pass8 = fanned::Pass8<Chips>;
type Pass16 = fanned::Pass16<Chips>;
type Pass64 = fanned::Pass64<Chips>;
type Pass128 = fanned::Pass128<Chips>;

/// What every layer of a launch takes alike.
struct Step<'a> {
    live: usize,
    decode: usize,
    history: usize,
    windows: usize,
    /// The entries of a layer that [`Seat`] names.
    seat: (usize, usize),
    input: &'a Input,
    constants: &'a Constants,
}

/// What a gated-delta mixer takes: queries and keys, values, output gates, and the two gates.
struct Entered {
    keys: KeysHbm,
    values: ValuesHbm,
    z: ValuesHbm,
    gates: (GatesHbm, GatesHbm),
}

/// Queries, their output gates, keys and values.
type Heads = (
    HeadsHbm<QHead>,
    HeadsHbm<QHead>,
    HeadsHbm<KvHead>,
    HeadsHbm<KvHead>,
);

impl Step<'_> {
    /// Clears the entry of a request that caches nothing yet, which it then reads, of the layer
    /// whose entries start at `first`.
    #[inline]
    fn clear(&self, device: &mut Device, states: &mut States, first: usize) {
        let (from, at) = (&self.constants.zeros, first + self.seat.1);
        put(
            device,
            zeros_of::<StateRow<KHead, Rep>>(from),
            states.matrix[at].view_mut(),
        );
        put(
            device,
            zeros_of::<KeyRows<KHead>>(from),
            states.keys[at].view_mut(),
        );
        put(
            device,
            zeros_of::<ValueRows<KHead, Rep>>(from),
            states.values[at].view_mut(),
        );
    }

    #[inline]
    fn delta(
        &self,
        device: &mut Device,
        layer: &DeltaLayer,
        rows: (HiddenHbm, HiddenHbm),
        states: &mut States,
        first: usize,
    ) -> (HiddenHbm, HiddenHbm) {
        let (rows, mut entered) = self.enter_delta(device, layer, rows);
        let mixer = &layer.self_attn;
        let mut mixed = ValuesHbm::new();
        if self.live == 1 && self.decode == 1 {
            Recurrence {
                keys: &entered.keys,
                values: &entered.values,
                gates: (&entered.gates.0, &entered.gates.1),
                filters: &mixer.conv1d,
                slots: &self.input.slots,
                first,
            }
            .run_one(
                device,
                states,
                self.seat,
                (&entered.z, &mixer.norm),
                &mut mixed,
            );
        } else {
            if self.decode > 0 {
                Recurrence {
                    keys: &entered.keys,
                    values: &entered.values,
                    gates: (&entered.gates.0, &entered.gates.1),
                    filters: &mixer.conv1d,
                    slots: &self.input.slots,
                    first,
                }
                .run(device, states, (0, self.decode), &mut mixed);
            }
            if self.decode < self.live {
                prompt::PooledPrompt::run(
                    device,
                    self.decode,
                    self.live - self.decode,
                    (&mut entered.keys, &mut entered.values),
                    (&mut entered.gates.0, &mut entered.gates.1),
                    (&mixer.conv1d, &self.constants.masks, &self.input.prompt),
                    (states, first, self.seat),
                    &mut mixed,
                );
            }
            lots::PooledLots::gate(device, self.live, &mut mixed, &entered.z, &mixer.norm);
        }
        drop(entered);
        let gain = layer.post_attention_layernorm.weight.held();
        self.leave(
            device,
            view::relabel(mixed),
            rows,
            &mixer.out_proj,
            gain,
            &layer.mlp,
        )
    }

    #[inline]
    fn attention(
        &self,
        device: &mut Device,
        layer: &AttnLayer,
        rows: (HiddenHbm, HiddenHbm),
        kv: &mut KvBlocks,
        entry: usize,
    ) -> (HiddenHbm, HiddenHbm) {
        let mixer: &Attention = &layer.self_attn;
        let (rows, (mut queries, gate, mut keys, values)) =
            self.enter_attention(device, layer, rows);
        let waves = FannedPass::passes::<512>(self.live, Rows::SIZE);
        let few = self.live <= const { W16::SIZE };
        let turns = &self.input.turns;
        if few {
            HeadTurns::turn::<_, W16, QHead, _, _, m![QHead, 1 # 8]>(
                device,
                1,
                &mut queries,
                &mixer.q_norm,
                turns,
            );
            HeadTurns::turn::<_, W16, KvHead, _, _, m![1 # 8]>(
                device,
                1,
                &mut keys,
                &mixer.k_norm,
                turns,
            );
        } else {
            HeadTurns::turn::<_, Wave512, QHead, _, _, m![QHead, 1 # 8]>(
                device,
                waves,
                &mut queries,
                &mixer.q_norm,
                turns,
            );
            HeadTurns::turn::<_, Wave512, KvHead, _, _, m![1 # 8]>(
                device,
                waves,
                &mut keys,
                &mixer.k_norm,
                turns,
            );
        }
        let places = &self.input.places;
        HeadTurns::keep(device, (&keys, &values), kv, entry, places, self.live);
        let reader = Reader {
            places,
            blocks: kv,
            entry,
            windows: self.windows,
            rows: Places::rows_of(self.live, self.decode),
            tokens: &self.constants.tokens,
        };
        let mut attended = HeadsHbm::<QHead>::new();
        if self.live == 1 && self.decode == 1 {
            reader.attend_one(device, &queries, &mut attended);
        } else {
            if self.decode > 0 {
                if self.decode <= const { W16::SIZE } {
                    reader.attend::<One, _>(device, &queries, (0, 1), &mut attended);
                } else {
                    let last = FannedPass::passes::<32>(self.decode, Rows::SIZE);
                    reader.attend::<Two, _>(device, &queries, (0, last), &mut attended);
                }
            }
            if self.decode < self.live {
                PromptHeads::attend_prompt(
                    device,
                    &queries,
                    kv,
                    entry,
                    places,
                    &self.constants.tokens,
                    self.decode,
                    self.live - self.decode,
                    self.history,
                    &mut attended,
                );
            }
        }
        if few {
            heads::HeadTurns::gate::<_, W16, _, _>(device, 1, &mut attended, &gate);
        } else {
            heads::HeadTurns::gate::<_, Wave512, _, _>(device, waves, &mut attended, &gate);
        }
        drop((queries, gate, keys, values));
        let gain = layer.post_attention_layernorm.weight.held();
        self.leave(
            device,
            view::relabel(attended),
            rows,
            &mixer.o_proj,
            gain,
            &layer.mlp,
        )
    }

    /// The residual with the pending rows in it, and every projection of a gated-delta layer.
    #[inline]
    fn enter_delta(
        &self,
        device: &mut Device,
        layer: &DeltaLayer,
        rows: (HiddenHbm, HiddenHbm),
    ) -> (HiddenHbm, Entered) {
        if self.live <= const { R8::SIZE } {
            return Pass8::enter_delta(device, layer, rows);
        }
        if self.live <= const { R16::SIZE } {
            return Pass16::enter_delta(device, layer, rows);
        }
        if self.live <= const { R64::SIZE } {
            return Pass64::enter_delta(device, layer, rows);
        }
        type P = WavesOf<R128>;
        let rows: (Passes<R128>, Passes<R128>) = (view::relabel(rows.0), view::relabel(rows.1));
        let mixer = &layer.self_attn;
        let gain = layer.input_layernorm.weight.held();
        let mut sum = Passes::<R128>::new();
        let mut keys = PassHbm::<P, m![Row2, R64, Values]>::new();
        let mut values = PassHbm::<P, m![Row2, R64, Values]>::new();
        let mut z = PassHbm::<P, m![Row2, R64, Values]>::new();
        let mut scalars = (
            PassHbm::<P, m![R128, VHead], f32>::new(),
            PassHbm::<P, m![R128, VHead], f32>::new(),
        );
        // The first pass's rows are quantized while the weights land.
        let normed = Pass128::enter(device, (&rows.0, &rows.1), gain, &mut sum, 0);
        let front =
            WidePass::load::<256, _, Convolved, Hidden, _, _>(device, blocks(&mixer.in_proj_qkv));
        let codes = Pass128::quantize(device, &normed);
        let held = WidePass::hold_halves(device, codes);
        let gates = LandedRates::<_, m![Out1], R128, VHead, _>::land(
            device,
            &mixer.in_proj_ba.0,
            &mixer.decay_consts,
        );
        let open = WidePass::load::<128, _, Values, Hidden, _, _>(device, blocks(&mixer.in_proj_z));
        WidePass::store_pair(device, &held, &front, &mut keys, &mut values, 0);
        WidePass::store(device, &held, &open, &mut z, 0);
        drop(held);
        let gates = gates.hold(device);
        gates.of::<_, m![1]>(device, normed, &mut scalars, 0);
        for at in 1..FannedPass::passes::<128>(self.live, Rows::SIZE) {
            let normed = Pass128::enter(device, (&rows.0, &rows.1), gain, &mut sum, at);
            let codes = Pass128::quantize(device, &normed);
            let held = WidePass::hold_halves(device, codes);
            gates.of::<_, m![1]>(device, normed, &mut scalars, at);
            WidePass::store_pair(device, &held, &front, &mut keys, &mut values, at);
            WidePass::store(device, &held, &open, &mut z, at);
        }
        let entered = Entered {
            keys: view::relabel(keys),
            values: view::relabel(values),
            z: view::relabel(z),
            gates: (view::relabel(scalars.0), view::relabel(scalars.1)),
        };
        (view::relabel(sum), entered)
    }

    /// The residual with the pending rows in it, and every projection of an attention layer.
    #[inline]
    fn enter_attention(
        &self,
        device: &mut Device,
        layer: &AttnLayer,
        rows: (HiddenHbm, HiddenHbm),
    ) -> (HiddenHbm, Heads) {
        if self.live <= const { R8::SIZE } {
            return Pass8::enter_attention(device, layer, rows);
        }
        if self.live <= const { R16::SIZE } {
            return Pass16::enter_attention(device, layer, rows);
        }
        if self.live <= const { R64::SIZE } {
            return Pass64::enter_attention(device, layer, rows);
        }
        type P = WavesOf<R128>;
        let rows: (Passes<R128>, Passes<R128>) = (view::relabel(rows.0), view::relabel(rows.1));
        let mixer = &layer.self_attn;
        let gain = layer.input_layernorm.weight.held();
        let mut sum = Passes::<R128>::new();
        let mut heads = (
            PassHbm::<P, m![Row2, R64, QHead, Head]>::new(),
            PassHbm::<P, m![Row2, R64, QHead, Head]>::new(),
            PassHbm::<P, m![Row2, R64, KvHead, Head]>::new(),
            PassHbm::<P, m![Row2, R64, KvHead, Head]>::new(),
        );
        let key_value = WidePass::load_keys(device, tiles(&mixer.kv_proj));
        let queries =
            WidePass::load::<256, _, QueryGate, Hidden, _, m![QueryGate % 256 / 128, 1 # 8]>(
                device,
                blocks(&mixer.q_gate_proj),
            );
        for at in 0..FannedPass::passes::<128>(self.live, Rows::SIZE) {
            let normed = Pass128::enter(device, (&rows.0, &rows.1), gain, &mut sum, at);
            let codes = Pass128::quantize(device, &normed);
            drop(normed);
            let held = WidePass::hold_halves(device, codes);
            type Named<S> = DmTensor<bf16, Chips, m![Cl], S, m![R64 % 8, Head]>;
            let rows = Pass64::project(device, &held, &queries);
            let rows: Named<m![Row2, QHead, 1 # 2, R64 / 8]> = view::relabel(rows);
            FannedPass::store(device, FannedPass::cluster(&rows, 0), &mut heads.0, at);
            FannedPass::store(device, FannedPass::cluster(&rows, 1), &mut heads.1, at);
            drop(rows);
            let rows = Pass64::project(device, &held, &key_value);
            let rows: Named<m![Row2, 1 # 8, 1 # 2, R64 / 8]> = view::relabel(rows);
            FannedPass::store(device, FannedPass::cluster(&rows, 0), &mut heads.2, at);
            FannedPass::store(device, FannedPass::cluster(&rows, 1), &mut heads.3, at);
        }
        (
            view::relabel(sum),
            (
                view::relabel(heads.0),
                view::relabel(heads.1),
                view::relabel(heads.2),
                view::relabel(heads.3),
            ),
        )
    }

    /// A mixer's rows back to the hidden size and through the mixture: the residual with the
    /// mixer's rows, and the mixture's. One branch covers both, because a branch waits for every
    /// unit.
    #[inline]
    fn leave(
        &self,
        device: &mut Device,
        mixed: HbmTensor<bf16, Chips, m![Rows, Values]>,
        rows: HiddenHbm,
        weight: &super::Blocked<Hidden, Values>,
        gain: &HbmTensor<bf16, Chips, m![Hidden]>,
        moe: &SparseMoe,
    ) -> (HiddenHbm, HiddenHbm) {
        if self.live <= 1 {
            let (rows, normed) = Pass8::leave(device, mixed, rows, weight, gain);
            return (rows, self.mix::<1>(device, &normed, moe));
        }
        if self.live <= const { R8::SIZE } {
            let (rows, normed) = Pass8::leave(device, mixed, rows, weight, gain);
            return (rows, self.mix::<16>(device, &normed, moe));
        }
        if self.live <= const { R16::SIZE } {
            let (rows, normed) = Pass16::leave(device, mixed, rows, weight, gain);
            return (rows, self.mix::<16>(device, &normed, moe));
        }
        if self.live <= const { R64::SIZE } {
            let (rows, normed) = Pass64::leave(device, mixed, rows, weight, gain);
            return (rows, self.mix::<64>(device, &normed, moe));
        }
        let count = FannedPass::passes::<128>(self.live, Rows::SIZE);
        let more: Passes<R128> = view::relabel(WidePass::back::<_, WavesOf<R128>, _, _, _>(
            device,
            count,
            &view::relabel(mixed),
            blocks(weight),
        ));
        let rows: Passes<R128> = view::relabel(rows);
        let (mut sum, mut out) = (Passes::<R128>::new(), Passes::<R128>::new());
        for at in 0..count {
            let normed = Pass128::enter(device, (&rows, &more), gain, &mut sum, at);
            Pass128::store(device, normed, &mut out, at);
        }
        (
            view::relabel(sum),
            self.mix::<{ Rows::SIZE }>(device, &view::relabel(out), moe),
        )
    }

    /// The mixture of a step of up to `MOST` rows.
    #[inline]
    fn mix<const MOST: usize>(
        &self,
        device: &mut Device,
        rows: &HiddenHbm,
        moe: &SparseMoe,
    ) -> HiddenHbm {
        let Numbers {
            counts,
            lanes,
            starts,
        } = &self.constants.numbers;
        let experts = &moe.experts;
        let shared = SharedExpert {
            mix: &moe.shared_expert_gate,
            gate: (&moe.shared_gate_proj, &moe.shared_gate_scale),
            up: (&moe.shared_up_proj, &moe.shared_up_scale),
            down: (&moe.shared_down_proj, &moe.shared_down_scale),
        };
        let weights = Weights {
            gate: (&experts.gate_proj, &experts.gate_scale),
            up: (&experts.up_proj, &experts.up_scale),
            down: (&experts.down_proj, &experts.down_scale),
        };
        let live = Live {
            count: &self.input.live,
            lanes: &view::alias(&self.input.lanes),
        };
        let numbers = route::Numbers {
            counts,
            lanes,
            starts,
        };
        let rows = view::alias(rows);
        let mixture = Mixture {
            live,
            rows: &rows,
            router: &experts.router,
            weights,
            shared,
            numbers,
        };
        let rows = if const { MOST == 1 } {
            mixture.lone(device)
        } else if const { MOST == R16::SIZE } {
            mixture.sixteen(device)
        } else if const { MOST == R64::SIZE } {
            mixture.few(device)
        } else {
            mixture.first(device, self.live)
        };
        view::relabel(rows)
    }
}

impl<R, Rep, Copies, First, Fan> Pass<R, Rep, Copies, First, Fan>
where
    R: AxisName,
    Rep: Cells,
    Copies: Cells,
    First: Cells,
    Fan: Cells,
    Pair<Rep, m![R / 8, Hidden / 128]>: Switched,
    Pair<Rep, m![R / 8, Values / 128]>: Switched,
{
    #[inline]
    fn enter_delta(
        device: &mut Device,
        layer: &DeltaLayer,
        rows: (HiddenHbm, HiddenHbm),
    ) -> (HiddenHbm, Entered) {
        type P<R> = WavesOf<R>;
        type Keys<R> =
            DmTensor<bf16, Chips, m![Cl], m![Values / 128, R / 8 # 16], m![R % 8, Values % 128]>;
        let rows: (Passes<R>, Passes<R>) = (view::relabel(rows.0), view::relabel(rows.1));
        let mixer = &layer.self_attn;
        let gain = layer.input_layernorm.weight.held();
        let mut sum = Passes::<R>::new();
        let normed = Self::enter(device, (&rows.0, &rows.1), gain, &mut sum, 0);
        // The longest load lands last, under the quantizing, `z` and the gates.
        let open = Self::land_64::<Values, Hidden, _>(device, blocks(&mixer.in_proj_z));
        let gates = LandedRates::<_, Rep, R, VHead, _>::land(
            device,
            &mixer.in_proj_ba.0,
            &mixer.decay_consts,
        );
        let front = Self::land_128::<Convolved, _, _>(device, blocks(&mixer.in_proj_qkv));
        let codes = Self::quantize(device, &normed);
        let held = Self::hold(device, &codes);
        let open = Self::ready(device, open);
        let mut z = Passes::<R, Values>::new();
        Self::values(device, &held, &open, &mut z, 0);
        let mut scalars = (hbm(), hbm());
        let gates = gates.hold(device);
        gates.of::<P<R>, First>(device, normed, &mut scalars, 0);
        drop(gates);
        let front = Self::ready(device, front);
        let front: Keys<R> = view::relabel(Self::project(device, &held, &front));
        let mut keys = PassHbm::<P<R>, m![R, Values]>::new();
        let mut values = PassHbm::<P<R>, m![R, Values]>::new();
        FannedPass::store(device, FannedPass::cluster(&front, 0), &mut keys, 0);
        FannedPass::store(device, FannedPass::cluster(&front, 1), &mut values, 0);
        let entered = Entered {
            keys: view::relabel(keys),
            values: view::relabel(values),
            z: view::relabel(z),
            gates: (view::relabel(scalars.0), view::relabel(scalars.1)),
        };
        (view::relabel(sum), entered)
    }

    #[inline]
    fn enter_attention(
        device: &mut Device,
        layer: &AttnLayer,
        rows: (HiddenHbm, HiddenHbm),
    ) -> (HiddenHbm, Heads) {
        type Named<S, R> = DmTensor<bf16, Chips, m![Cl], S, m![R % 8, Head % 128]>;
        type Of<H, R> = PassHbm<WavesOf<R>, m![R, H, Head]>;
        let rows: (Passes<R>, Passes<R>) = (view::relabel(rows.0), view::relabel(rows.1));
        let mixer = &layer.self_attn;
        let gain = layer.input_layernorm.weight.held();
        let mut sum = Passes::<R>::new();
        let normed = Self::enter(device, (&rows.0, &rows.1), gain, &mut sum, 0);
        let key_value = Self::land_keys(device, tiles(&mixer.kv_proj));
        let query = Self::land_128::<QueryGate, _, _>(device, blocks(&mixer.q_gate_proj));
        let query = Self::ready(device, query);
        let codes = Self::quantize(device, &normed);
        drop(normed);
        let held = Self::hold(device, &codes);
        let (mut queries, mut gate) = (Of::<QHead, R>::new(), Of::<QHead, R>::new());
        let (mut keys, mut values) = (Of::<KvHead, R>::new(), Of::<KvHead, R>::new());
        let rows: Named<m![QHead, Head / 128, R / 8 # 16], R> =
            view::relabel(Self::project(device, &held, &query));
        FannedPass::store(device, FannedPass::cluster(&rows, 0), &mut queries, 0);
        FannedPass::store(device, FannedPass::cluster(&rows, 1), &mut gate, 0);
        drop(rows);
        let rows: Named<m![1 # 8, Head / 128, R / 8 # 16], R> =
            view::relabel(Self::project(device, &held, &key_value));
        FannedPass::store(device, FannedPass::cluster(&rows, 0), &mut keys, 0);
        FannedPass::store(device, FannedPass::cluster(&rows, 1), &mut values, 0);
        (
            view::relabel(sum),
            (
                view::relabel(queries),
                view::relabel(gate),
                view::relabel(keys),
                view::relabel(values),
            ),
        )
    }

    #[inline]
    fn leave(
        device: &mut Device,
        mixed: HbmTensor<bf16, Chips, m![Rows, Values]>,
        rows: HiddenHbm,
        weight: &super::Blocked<Hidden, Values>,
        gain: &HbmTensor<bf16, Chips, m![Hidden]>,
    ) -> (HiddenHbm, HiddenHbm) {
        let mixed: Passes<R, Values> = view::relabel(mixed);
        // The weight lands behind the rows, under the quantizing.
        let mixed = Self::load(device, &mixed, 0);
        let weight = Self::land_64::<Hidden, Values, _>(device, blocks(weight));
        let codes = Self::quantize(device, &mixed);
        let held = Self::hold(device, &codes);
        let weight = Self::ready(device, weight);
        let mut more = Passes::<R>::new();
        Self::back(device, &held, &weight, &mut more, 0);
        drop((held, weight));
        let rows: Passes<R> = view::relabel(rows);
        let (mut sum, mut out) = (Passes::<R>::new(), Passes::<R>::new());
        let normed = Self::enter(device, (&rows, &more), gain, &mut sum, 0);
        Self::store(device, normed, &mut out, 0);
        (view::relabel(sum), view::relabel(out))
    }
}

pub mod attend {
    //! Attention over the cached blocks of a batch: its heads, where its rows lie, and its passes.

    pub mod heads {
        //! The heads of every row: their norms and turns, their place in the cache, and the gate of what
        //! they read.

        use crate::tensor::dm;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::super::arithmetic::Pointwise;
        use super::super::super::moments::Moments;
        use super::super::super::turn::HeldTurn;
        use super::super::passes::fanned::{PassesOf, R8, R128};
        use super::places::{HeadsHbm, One, Places, Rows, Wave512};
        use crate::functional::normalization::EPSILON;
        use crate::primitives::contramap::moves::{dma, fill, hold, put, switch_hold};
        use crate::primitives::{Entry, Keyed, Map, flat_map, map};
        use crate::tensor::cache::{Block, Blocks, KeyValue, Layer};

        axes![R32 = 32];

        /// The rotated part of a head at the position of every row.
        pub type Turns<X, Rotated> = HbmTensor<bf16, X, m![Rows, Rotated]>;
        type Waves<W> = Symbol<PassesOf<Rows, W>>;

        /// Half a wave a cluster, a row a slice.
        type RowsDm<D, X, W, E> = DmTensor<D, X, m![W / (W / 2)], m![W % (W / 2) # 256], E>;
        type RowsVrf<X, W, E> = VrfTensor<f32, X, m![W / (W / 2)], m![W % (W / 2) # 256], E>;

        /// Query and key heads turned and normalized where they lie.
        pub struct HeadTurns;

        impl HeadTurns {
            /// Wave `at` of `W` rows of heads.
            fn land<X: M, W: AxisName, N: AxisName, H: AxisName>(
                device: &mut Device,
                heads: &HeadsHbm<X, N, H>,
                at: usize,
            ) -> RowsDm<bf16, X, W, m![N, H]> {
                let heads = view::relabel::<HbmTensorView<_, X, m![{ Waves<W> }, W, N, H]>, _>(
                    heads.view(),
                );
                dma(
                    device,
                    view::tile::<Waves<W>, 1, m![1 # ({ Waves<W> }), W, N, H], _>(heads, at),
                )
            }

            fn store<X: M, W: AxisName, N: AxisName, H: AxisName>(
                device: &mut Device,
                rows: &RowsDm<bf16, X, W, m![N, H]>,
                heads: &mut HeadsHbm<X, N, H>,
                at: usize,
            ) {
                let heads = view::relabel::<HbmTensorViewMut<_, X, m![{ Waves<W> }, W, N, H]>, _>(
                    heads.view_mut(),
                );
                put(
                    device,
                    rows.view(),
                    view::tile::<Waves<W>, 1, m![1 #{!} ({ Waves<W> }), W, N, H], _>(heads, at),
                );
            }

            /// Normalizes every head by `gain`, which holds one more than the weight, and turns its first
            /// features by its row's position.
            ///
            /// `Each` is one value a head as registers hold it: they take no axis of one element beside
            /// padding.
            pub fn turn<X, W, N, H, Rotated, Each>(
                device: &mut Device,
                waves: usize,
                heads: &mut HeadsHbm<X, N, H>,
                gain: &HbmTensor<f32, X, m![H]>,
                turns: &(Turns<X, Rotated>, Turns<X, Rotated>),
            ) where
                X: M + 'static,
                W: AxisName,
                N: AxisName,
                H: AxisName,
                Rotated: AxisName,
                Each: M + 'static,
            {
                // A slice lands one piece of the gain and the switch spreads the pieces.
                type Pieces<X, H> = DmTensor<f32, X, m![2], m![16, H / 16], m![H % 16]>;
                type Whole<X, H> = DmTensor<f32, X, m![2], m![16, 16], m![H]>;
                let gain: Pieces<X, H> = dma(device, gain);
                let gain: Whole<X, H> = switch_hold(device, &gain);
                let gain: RowsDm<f32, X, W, m![H]> = view::relabel(gain);
                let gain: RowsVrf<X, W, m![H]> = hold(device, &gain);
                let angles = |device: &mut Device,
                              table: &Turns<X, Rotated>,
                              at: usize|
                 -> RowsVrf<X, W, m![Rotated]> {
                    let table = view::relabel::<HbmTensorView<_, X, m![{ Waves<W> }, W, Rotated]>, _>(
                        table.view(),
                    );
                    let table =
                        view::tile::<Waves<W>, 1, m![1 # ({ Waves<W> }), W, Rotated], _>(table, at);
                    let table: RowsDm<bf16, X, W, m![Rotated]> = dma(device, table);
                    hold(device, table.view())
                };
                for wave in 0..waves {
                    let low = angles(device, &turns.0, wave);
                    let high = angles(device, &turns.1, wave);
                    let rows = HeadTurns::land::<_, W, N, H>(device, heads, wave);
                    let squares = Moments::square_run(device, &rows);
                    let inverse = Moments::inv_rms::<m![H], EPSILON, _, _, _, _>(device, &squares);
                    let inverse: RowsVrf<X, W, Each> = hold(device, &inverse);
                    let normed = map(
                        device,
                        Map::<RowsDm<bf16, X, W, m![N, H]>>::on(|x| x.mul(&inverse).mul1(&gain)),
                        rows.view(),
                    );
                    drop((rows, squares, inverse));
                    let turned = HeldTurn::rotate::<H, Rotated, _, _, _, _, _>(
                        device,
                        normed.view(),
                        &low,
                        &high,
                    );
                    drop((normed, low, high));
                    HeadTurns::store(device, &turned, heads, wave);
                }
            }

            /// Writes the first `live` rows' keys and values to the rows of the cache that they fill, those
            /// of the layer at `entry`.
            pub fn keep<X: M + 'static, K: AxisName, H: AxisName>(
                device: &mut Device,
                (keys, values): (&HeadsHbm<X, K, H>, &HeadsHbm<X, K, H>),
                cache: &mut Blocks<K, H, Block, bf16, X>,
                entry: usize,
                places: &Places<X>,
                live: usize,
            ) {
                fn store_chunk<
                    X: M + 'static,
                    K: AxisName,
                    H: AxisName,
                    W: AxisName,
                    Cl: M + 'static,
                    Sl: M + 'static,
                    const N: usize,
                >(
                    device: &mut Device,
                    (keys, values): (&HeadsHbm<X, K, H>, &HeadsHbm<X, K, H>),
                    cache: &mut Blocks<K, H, Block, bf16, X>,
                    entry: usize,
                    places: &Places<X>,
                    row: usize,
                ) {
                    const { assert!(W::SIZE == N) };
                    let mut rows = dm::<bf16, X, Cl, Sl, m![KeyValue, K, H]>();
                    let copy_side = |device: &mut Device,
                                     from: &HeadsHbm<X, K, H>,
                                     rows: &mut DmTensor<bf16, X, Cl, Sl, m![KeyValue, K, H]>,
                                     side: usize| {
                        let tile = view::relabel::<HbmTensorView<_, X, m![W # Rows, K, H]>, _>(
                            view::tile::<m![Rows], N, m![Rows = { N } # Rows, K, H], _>(
                                from.view(),
                                row,
                            ),
                        );
                        fill(
                            device,
                            tile,
                            view::tile::<m![KeyValue], 1, m![KeyValue = 1 #{!} KeyValue, K, H], _>(
                                rows.view_mut(),
                                side,
                            ),
                        );
                    };
                    copy_side(device, keys, &mut rows, 0);
                    copy_side(device, values, &mut rows, 1);
                    let slots =
                        view::alias_tile::<m![Rows], N, m![1], m![W], _, _, _>(&places.rows, row);
                    let blocks = Entry::from_layer_mut(Layer {
                        blocks: &mut *cache,
                        entry,
                    });
                    flat_map::<
                        HbmTensor<bf16, X, m![Block, KeyValue, K, H]>,
                        Keyed<m![Block], m![KeyValue, K, H]>,
                        _,
                    >(device, (blocks, &*slots, rows.view()));
                }

                for tile in 0..live / 512 {
                    store_chunk::<_, _, _, Wave512, m![Wave512 / 256], m![Wave512 % 256], 512>(
                        device,
                        (keys, values),
                        cache,
                        entry,
                        places,
                        tile * 512,
                    );
                }
                let first = live / 512 * 512;
                for tile in 0..(live % 512) / 128 {
                    store_chunk::<_, _, _, R128, m![1 # 2], m![R128 # 256], 128>(
                        device,
                        (keys, values),
                        cache,
                        entry,
                        places,
                        first + tile * 128,
                    );
                }
                let first = live / 128 * 128;
                for tile in 0..(live % 128) / 32 {
                    store_chunk::<_, _, _, R32, m![1 # 2], m![R32 # 256], 32>(
                        device,
                        (keys, values),
                        cache,
                        entry,
                        places,
                        first + tile * 32,
                    );
                }
                let first = live / 32 * 32;
                for packet in 0..(live % 32) / 8 {
                    store_chunk::<_, _, _, R8, m![1 # 2], m![R8 # 256], 8>(
                        device,
                        (keys, values),
                        cache,
                        entry,
                        places,
                        first + packet * 8,
                    );
                }
                let first = live / 8 * 8;
                for row in 0..live % 8 {
                    store_chunk::<_, _, _, One, m![1 # 2], m![One # 256], 1>(
                        device,
                        (keys, values),
                        cache,
                        entry,
                        places,
                        first + row,
                    );
                }
            }

            /// `attended * Pointwise::sigmoid(gate)` of every row.
            pub fn gate<X: M + 'static, W: AxisName, G: AxisName, H: AxisName>(
                device: &mut Device,
                waves: usize,
                attended: &mut HeadsHbm<X, G, H>,
                gate: &HeadsHbm<X, G, H>,
            ) {
                for wave in 0..waves {
                    let rows = HeadTurns::land::<_, W, G, H>(device, attended, wave);
                    let gate = HeadTurns::land::<_, W, G, H>(device, gate, wave);
                    let open: RowsDm<f32, X, W, m![G, H]> = Pointwise::sigmoid(device, &gate);
                    drop(gate);
                    let gated: RowsDm<bf16, X, W, m![G, H]> =
                        Pointwise::mul(device, (&rows, &open));
                    drop((rows, open));
                    HeadTurns::store(device, &gated, attended, wave);
                }
            }
        }
    }

    pub mod places {
        //! Up to 1024 rows of many requests over one paged cache: where their blocks lie, and the constants
        //! that every leaf shares.

        use crate::primitives::tag::Guard;
        use crate::tensor::prelude::*;

        pub use super::super::passes::fanned::Eight;

        axes![
            Rows = 1024,
            One = 1,
            Two = 2,
            W16 = 16,
            Wave32 = 32,
            Wave512 = 512,
            // Tokens of a window of the cache, by blocks, and the windows of a request.
            Window = 128,
            Windows = 16,
            Tokens = 2048,
            // Key tiles that a prompt's rows share: 16 blocks, or 256 tokens, each up to 32K tokens.
            PromptTiles = 128,
            Block16 = 16,
        ];

        /// Heads of every row.
        pub type HeadsHbm<X, N, H> = HbmTensor<bf16, X, m![Rows, N, H]>;

        /// Byte offsets of cached rows from their layer's first, and what each row reads of them. A
        /// window's rows follow those of the window before it, [`rows_of`](Self::rows_of) apart.
        #[derive(DeviceSend)]
        pub struct Places<X: M> {
            /// The row that every row of the launch writes.
            pub rows: HbmTensor<i32, X, m![Rows]>,
            /// The blocks that each decoding row reads, those of a window at a time.
            pub blocks: HbmTensor<i32, X, m![Windows, Rows, Window]>,
            /// How many those are, at least one.
            pub lengths: HbmTensor<i32, X, m![Windows, Rows]>,
            /// Tokens that each row sees, in every lane.
            pub tokens: HbmTensor<i32, X, m![Rows, Eight]>,
            /// The blocks of the prompt's request.
            pub prompt_blocks: HbmTensor<i32, X, m![PromptTiles, Block16]>,
        }

        impl<X: M> Places<X> {
            /// The rows of a window for a launch of `live` rows whose first `decode` decode: whole waves of
            /// the rows that attend together.
            pub const fn rows_of(live: usize, decode: usize) -> usize {
                if live == 1 && decode == 1 {
                    1
                } else if decode <= W16::SIZE {
                    W16::SIZE
                } else {
                    decode.div_ceil(Wave32::SIZE) * Wave32::SIZE
                }
            }
        }

        /// Keeps the divisor of a row without weight positive.
        pub(super) const FLOOR: f32 = 1e-9;
        /// Below any logit, and what a hidden key's lies below.
        pub(super) const HIDDEN: f32 = -1e30;

        pub(super) const NOT_LESS: Guard = Guard::clear(0);
        pub(super) const NOT_GREATER: Guard = Guard::clear(1);
    }

    pub mod prompt {
        //! The consecutive tokens of one request, over a runtime number of key tiles.

        use crate::primitives::order::Lanes as _;
        use crate::primitives::tag;
        use crate::tensor::hbm;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::super::arithmetic::Pointwise;
        use super::super::super::axis::AxisSum;
        use super::super::super::gqa::GroupedQuery;
        use super::super::super::heads::KeyedHeads;
        use super::super::super::weighted::WeightedSum;
        use super::places::{
            Block16, Eight, FLOOR, HIDDEN, HeadsHbm, NOT_GREATER, NOT_LESS, One, Places,
            PromptTiles, Rows, Tokens, Two, W16, Wave32,
        };
        use crate::primitives::contramap::moves::{dma, hold, put};
        use crate::primitives::order::Packets;
        use crate::primitives::{Entry, Map, flat_map, map};
        use crate::tensor::cache::{Block, Blocks, KeyValue, Layer};

        axes![
            QTile2 = 2,
            Cluster2 = 2,
            QPack32 = 32,
            QRow8 = 8,
            Block8 = 8,
            // Key tiles of 1024 tokens: blocks and tokens a slice.
            FarTiles = 32,
            FarBlocks = 8,
            Far128 = 128,
        ];

        /// A query tile's rows by their slices, each eight of which share the keys of a tile.
        type PCl = m![Cluster2];
        type PSl = m![QPack32, Block8];
        type PAgreed = m![QPack32, 8];
        type PDm<D, X, E, S = PSl> = DmTensor<D, X, PCl, S, E>;
        type PVrf<X, E> = VrfTensor<f32, X, PCl, PSl, E>;
        type PNum<G> = Pair<m![QRow8, G], m![1 # 8]>;
        type PRights<X, G, E> = TrfTensor<bf16, X, PCl, PSl, m![G], Pair<m![QRow8], E>>;
        type PScores<D, X, G, S> = PDm<D, X, Pair<m![QRow8, G], Symbol<S>>>;
        type PRows<D, X, G, H> = PDm<D, X, Pair<m![QRow8, G], m![H]>>;
        type PLimit<X> = PDm<i32, X, m![QRow8, 1 # 8]>;
        /// `Per` blocks a slice of a key tile.
        type PCached<X, Per, H> = PDm<bf16, X, m![Per, Block, KeyValue, H]>;

        /// What the key tiles so far give: the largest logit, and the weights' sum and the rows relative to
        /// it.
        struct Attended<X: M, G: AxisName, H: AxisName> {
            peak: PDm<f32, X, PNum<G>>,
            total: PDm<f32, X, PNum<G>>,
            rows: PRows<f32, X, G, H>,
        }

        impl<X: M + 'static, G: AxisName, H: AxisName> Attended<X, G, H> {
            /// Of no key: any tile's logits lie above the peak.
            #[inline]
            fn none(device: &mut Device, queries: &PRows<bf16, X, G, H>) -> Self {
                let some = AxisSum::within::<{ ReduceOp::Max }, H, _, _, _, _, _, _>(
                    device,
                    queries.view(),
                );
                Self {
                    peak: map(
                        device,
                        Map::<PDm<f32, X, PNum<G>>>::on(|x| x.add(HIDDEN)),
                        some.view(),
                    ),
                    total: map(
                        device,
                        Map::<PDm<f32, X, PNum<G>>>::on(|x| x.mul(0.0_f32)),
                        some.view(),
                    ),
                    rows: map(
                        device,
                        Map::<PRows<f32, X, G, H>>::on(|x| x.mul(0.0_f32)),
                        queries.view(),
                    ),
                }
            }

            #[inline]
            fn with<Per: AxisName, S: AxisName>(
                self,
                device: &mut Device,
                logits: PScores<f32, X, G, S>,
                cached: PCached<X, Per, H>,
            ) -> Self {
                let own = AxisSum::within::<{ ReduceOp::Max }, S, _, _, _, _, _, _>(
                    device,
                    logits.view(),
                );
                let held: PVrf<X, PNum<G>> = hold(device, &self.peak);
                let peak = map(
                    device,
                    Map::<PDm<f32, X, PNum<G>>, Packets<m![QRow8, G], m![1 # 8]>>::on(|x| {
                        x.max(&held)
                    }),
                    own.view(),
                );
                let old = map(
                    device,
                    Map::<PDm<f32, X, PNum<G>>>::on(|x| x.rsub(&held).exp()),
                    peak.view(),
                );
                drop((held, own));
                let (total, rows) =
                    PromptHeads::weigh::<_, _, _, Per, S>(device, logits, &peak, &cached);
                drop(cached);
                let before: PDm<f32, X, PNum<G>> = Pointwise::mul(device, (&self.total, &old));
                let held: PVrf<X, PNum<G>> = hold(device, &old);
                let kept = map(
                    device,
                    Map::<PRows<f32, X, G, H>>::on(|x| x.mul(&held)),
                    self.rows.view(),
                );
                Self {
                    peak,
                    total: Pointwise::add(device, (&before, &total)),
                    rows: Pointwise::add(device, (&kept, &rows)),
                }
            }
        }

        /// The heads of a prompt chunk over its history.
        pub struct PromptHeads;

        impl PromptHeads {
            /// Shared-KV tiled causal attention for prompt rows (`decode..decode + prompt_len`) over up to
            /// 32K cached tokens (`PromptTiles = 128` tiles of 256 tokens each), with on-the-fly causal
            /// masking.
            #[allow(clippy::too_many_arguments)]
            pub fn attend_prompt<X: M + 'static, K: AxisName, G: AxisName, H: AxisName>(
                device: &mut Device,
                queries_all: &HeadsHbm<X, G, H>,
                blocks: &Blocks<K, H, Block, bf16, X>,
                entry: usize,
                places: &Places<X>,
                tokens: &HbmTensor<i32, X, m![Tokens]>,
                decode: usize,
                prompt_len: usize,
                history: usize,
                into_all: &mut HeadsHbm<X, G, H>,
            ) {
                if decode == 0 {
                    PromptHeads::attend_aligned(
                        device,
                        queries_all,
                        &places.tokens,
                        blocks,
                        entry,
                        places,
                        tokens,
                        prompt_len,
                        history,
                        into_all,
                    );
                } else {
                    let mut staged_q = HeadsHbm::<X, G, H>::new();
                    let mut staged_tok = hbm::<i32, X, m![Rows, Eight]>();
                    let src_tok = view::relabel::<HbmTensorView<_, X, m![Rows, Eight]>, _>(
                        places.tokens.view(),
                    );
                    let full = (prompt_len / 16).min(64);
                    for blk in 0..full {
                        let off = blk * 16;
                        let qs = view::relabel::<HbmTensorView<_, X, m![W16 # Rows, G, H]>, _>(
                            view::tile::<m![Rows], 16, m![Rows = 16 # Rows, G, H], _>(
                                queries_all.view(),
                                decode + off,
                            ),
                        );
                        let qdm: DmTensor<bf16, X, m![W16 / 8], m![W16 % 8, G # 32], m![H]> =
                            dma(device, qs);
                        let qd = view::relabel::<HbmTensorViewMut<_, X, m![W16 #{!} Rows, G, H]>, _>(
                            view::tile::<m![Rows], 16, m![Rows = 16 #{!} Rows, G, H], _>(
                                staged_q.view_mut(),
                                off,
                            ),
                        );
                        put(device, qdm.view(), qd);
                        let ts = view::relabel::<HbmTensorView<_, X, m![W16 # Rows, Eight]>, _>(
                            view::tile::<m![Rows], 16, m![Rows = 16 # Rows, Eight], _>(
                                src_tok.clone(),
                                decode + off,
                            ),
                        );
                        let tdm: DmTensor<i32, X, m![1 # 2], m![W16 # 256], m![Eight]> =
                            dma(device, ts);
                        let td = view::relabel::<HbmTensorViewMut<_, X, m![W16 #{!} Rows, Eight]>, _>(
                            view::tile::<m![Rows], 16, m![Rows = 16 #{!} Rows, Eight], _>(
                                staged_tok.view_mut(),
                                off,
                            ),
                        );
                        put(device, tdm.view(), td);
                    }
                    let tail_off = full * 16;
                    for r in 0..(prompt_len % 16) {
                        let row: DmTensor<bf16, X, m![1 # 2], m![G # 256], m![H]> = dma(
                            device,
                            view::tile::<m![Rows], 1, m![Rows = 1 # Rows, G, H], _>(
                                queries_all.view(),
                                decode + tail_off + r,
                            ),
                        );
                        put(
                            device,
                            row.view(),
                            view::tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, G, H], _>(
                                staged_q.view_mut(),
                                tail_off + r,
                            ),
                        );
                        let t_row: DmTensor<i32, X, m![1 # 2], m![1 # 256], m![Eight]> = dma(
                            device,
                            view::tile::<m![Rows], 1, m![Rows = 1 # Rows, Eight], _>(
                                src_tok.clone(),
                                decode + tail_off + r,
                            ),
                        );
                        put(
                            device,
                            t_row.view(),
                            view::tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, Eight], _>(
                                staged_tok.view_mut(),
                                tail_off + r,
                            ),
                        );
                    }
                    let mut out_buf = HeadsHbm::<X, G, H>::new();
                    PromptHeads::attend_aligned(
                        device,
                        &staged_q,
                        &staged_tok,
                        blocks,
                        entry,
                        places,
                        tokens,
                        prompt_len,
                        history,
                        &mut out_buf,
                    );
                    for blk in 0..full {
                        let off = blk * 16;
                        let os = view::relabel::<HbmTensorView<_, X, m![W16 # Rows, G, H]>, _>(
                            view::tile::<m![Rows], 16, m![Rows = 16 # Rows, G, H], _>(
                                out_buf.view(),
                                off,
                            ),
                        );
                        let odm: DmTensor<bf16, X, m![W16 / 8], m![W16 % 8, G # 32], m![H]> =
                            dma(device, os);
                        let od = view::relabel::<HbmTensorViewMut<_, X, m![W16 #{!} Rows, G, H]>, _>(
                            view::tile::<m![Rows], 16, m![Rows = 16 #{!} Rows, G, H], _>(
                                into_all.view_mut(),
                                decode + off,
                            ),
                        );
                        put(device, odm.view(), od);
                    }
                    for r in 0..(prompt_len % 16) {
                        let row: DmTensor<bf16, X, m![1 # 2], m![G # 256], m![H]> = dma(
                            device,
                            view::tile::<m![Rows], 1, m![Rows = 1 # Rows, G, H], _>(
                                out_buf.view(),
                                tail_off + r,
                            ),
                        );
                        put(
                            device,
                            row.view(),
                            view::tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, G, H], _>(
                                into_all.view_mut(),
                                decode + tail_off + r,
                            ),
                        );
                    }
                }
            }

            /// Key tile `at` of `Tiles`, eight slices of `Per` blocks.
            #[inline]
            fn read<X: M, K: AxisName, H: AxisName, Tiles: AxisName, Per: AxisName>(
                device: &mut Device,
                blocks: &Blocks<K, H, Block, bf16, X>,
                entry: usize,
                places: &Places<X>,
                at: usize,
            ) -> PCached<X, Per, H> {
                const {
                    assert!(
                        Tiles::SIZE * Block8::SIZE * Per::SIZE == PromptTiles::SIZE * Block16::SIZE
                    )
                };
                type Raw<X, Per, H> =
                    DmTensor<bf16, X, m![2], m![32, Block8], m![Per, Block, KeyValue, H]>;
                let list =
                    view::alias_tile::<m![Tiles], 1, m![Block8, Per], m![Block8, Per], _, _, _>(
                        &places.prompt_blocks,
                        at,
                    );
                let raw: Raw<X, Per, H> = flat_map::<_, (), _>(
                    device,
                    (Entry::from_layer(Layer { blocks, entry }), &*list),
                );
                view::relabel(raw)
            }

            #[inline]
            fn side_of<X: M, H: AxisName, Per: AxisName, S: AxisName>(
                cached: &PCached<X, Per, H>,
                side: usize,
            ) -> DmTensorView<'_, bf16, X, PCl, PSl, m![S, 1 # KeyValue, H]> {
                const { assert!(Per::SIZE * Block::SIZE == S::SIZE) };
                let cached = view::relabel::<DmTensorView<_, X, PCl, PSl, m![S, KeyValue, H]>, _>(
                    cached.view(),
                );
                view::tile::<m![KeyValue], 1, m![S, 1 # KeyValue, H], _>(cached, side)
            }

            #[inline]
            fn score<X: M + 'static, G: AxisName, H: AxisName, Per: AxisName, S: AxisName>(
                device: &mut Device,
                queries: &PRights<X, G, m![H]>,
                cached: &PCached<X, Per, H>,
            ) -> PScores<f32, X, G, S> {
                KeyedHeads::score_view::<_, _, _, m![G], m![QRow8], m![S], m![H], _, _>(
                    device,
                    queries,
                    PromptHeads::side_of::<_, _, Per, S>(cached, 0),
                )
            }

            /// The logits of the tokens that each row sees, `limits` of the tile's; far below any
            /// elsewhere.
            #[inline]
            fn mask<X: M, G: AxisName>(
                device: &mut Device,
                scores: PScores<f32, X, G, Wave32>,
                tokens: &PDm<i32, X, m![Wave32]>,
                limits: &PLimit<X>,
            ) -> PScores<f32, X, G, Wave32> {
                let limits: VrfTensor<i32, X, PCl, PSl, m![QRow8, 1 # 8]> = hold(device, limits);
                let bias = map(
                    device,
                    Map::<
                        VrfTensor<f32, X, PCl, PSl, m![QRow8, Wave32]>,
                        Packets<m![QRow8, Wave32 / 8], m![Wave32 % 8]>,
                    >::words(|at| {
                        at.rsub(&limits)
                            .from_fixed(31)
                            .fours()
                            .add(-0.5_f32)
                            .mul(-HIDDEN)
                            .eights()
                    }),
                    tokens.view(),
                );
                // A token not written yet may hold anything.
                map(
                    device,
                    Map::<
                        PScores<f32, X, G, Wave32>,
                        Packets<m![QRow8, G, Wave32 / 8], m![Wave32 % 8]>,
                    >::tagged(
                        [
                            Cmp::Less(f32::INFINITY),
                            Cmp::Greater(f32::NEG_INFINITY),
                            Cmp::False,
                            Cmp::False,
                        ],
                        |x| {
                            x.and(tag::two_imm((NOT_LESS, 0.0), (NOT_GREATER, 0.0)))
                                .min(&bias)
                        },
                    ),
                    scores.view(),
                )
            }

            /// The sum of the tile's weights relative to `peak`, and its values by them.
            #[inline]
            fn weigh<X: M + 'static, G: AxisName, H: AxisName, Per: AxisName, S: AxisName>(
                device: &mut Device,
                logits: PScores<f32, X, G, S>,
                peak: &PDm<f32, X, PNum<G>>,
                cached: &PCached<X, Per, H>,
            ) -> (PDm<f32, X, PNum<G>>, PRows<bf16, X, G, H>) {
                let held: PVrf<X, PNum<G>> = hold(device, peak);
                let weights = map(
                    device,
                    Map::<PScores<bf16, X, G, S>>::on(|x| x.sub(&held).exp()),
                    logits.view(),
                );
                drop((logits, held));
                let total = AxisSum::within::<{ ReduceOp::Sum }, S, _, _, _, _, _, _>(
                    device,
                    weights.view(),
                );
                let held: TrfTensor<bf16, X, PCl, PSl, m![G], Pair<m![QRow8, One], m![S]>> =
                    hold(device, &weights);
                drop(weights);
                let rows = KeyedHeads::pv_columns::<
                    _,
                    _,
                    _,
                    m![G],
                    m![QRow8],
                    m![One],
                    m![S],
                    m![H],
                    _,
                    _,
                >(
                    device,
                    &held,
                    PromptHeads::side_of::<_, _, Per, S>(cached, 1),
                );
                (total, rows)
            }

            /// Query tiles of 512 rows. Tiles of 1024 tokens cover the history that every row sees, and
            /// tiles of 256 the rest, masked. A tile lands while the one before it is attended.
            #[allow(clippy::too_many_arguments)]
            fn attend_aligned<X: M + 'static, K: AxisName, G: AxisName, H: AxisName>(
                device: &mut Device,
                q_src: &HeadsHbm<X, G, H>,
                seen_src: &HbmTensor<i32, X, m![Rows, Eight]>,
                blocks: &Blocks<K, H, Block, bf16, X>,
                entry: usize,
                places: &Places<X>,
                tokens: &HbmTensor<i32, X, m![Tokens]>,
                prompt_len: usize,
                history: usize,
                into_all: &mut HeadsHbm<X, G, H>,
            ) {
                const FAR: usize = Far128::SIZE * Block8::SIZE;
                const NEAR: usize = Wave32::SIZE * Block8::SIZE;
                const ROWS: usize = Rows::SIZE / QTile2::SIZE;
                let first_tokens =
                    view::tile::<m![Eight], 1, m![Eight = 1 # Eight, Block8, Wave32], _>(
                        view::relabel::<HbmTensorView<_, X, m![Eight, Block8, Wave32]>, _>(
                            tokens.view(),
                        ),
                        0,
                    );
                let at: PDm<i32, X, m![Wave32], m![32, Block8]> = dma(device, first_tokens);
                let at: PDm<i32, X, m![Wave32]> = view::relabel(at);
                let far_tiles = (history / FAR).min(FarTiles::SIZE - 1);
                let far = |device: &mut Device, tile: usize| {
                    PromptHeads::read::<_, _, _, FarTiles, FarBlocks>(
                        device, blocks, entry, places, tile,
                    )
                };
                let near = |device: &mut Device, tile: usize| {
                    let tile = (far_tiles * (FAR / NEAR) + tile).min(PromptTiles::SIZE - 1);
                    PromptHeads::read::<_, _, _, PromptTiles, Two>(
                        device, blocks, entry, places, tile,
                    )
                };

                for tile in 0..prompt_len.div_ceil(ROWS).min(QTile2::SIZE) {
                    type OfTile<E> = m![QTile2 = 1 # QTile2, Cluster2, QPack32, QRow8, { E }];
                    let (queries, seen) = (
                        view::relabel::<
                            HbmTensorView<_, X, m![QTile2, Cluster2, QPack32, QRow8, G, H]>,
                            _,
                        >(q_src.view()),
                        view::relabel::<
                            HbmTensorView<_, X, m![QTile2, Cluster2, QPack32, QRow8, Eight]>,
                            _,
                        >(seen_src.view()),
                    );
                    let queries: PDm<bf16, X, m![QRow8, G, H], PAgreed> = dma(
                        device,
                        view::tile::<m![QTile2], 1, OfTile<m![G, H]>, _>(queries, tile),
                    );
                    let seen: PDm<i32, X, m![QRow8, Eight], PAgreed> = dma(
                        device,
                        view::tile::<m![QTile2], 1, OfTile<m![Eight]>, _>(seen, tile),
                    );
                    let mut limits: PLimit<X> = view::relabel(seen);
                    let queries: PRows<bf16, X, G, H> = view::relabel(queries);
                    // The scale is a power of two, so the scores are the logits.
                    let queries = map(
                        device,
                        Map::<PRows<bf16, X, G, H>>::on(|x| {
                            x.mul(const { GroupedQuery::root::<H>() })
                        }),
                        queries.view(),
                    );
                    let held: PRights<X, G, m![H]> = hold(device, &queries);
                    let less = |device: &mut Device, limits: PLimit<X>| -> PLimit<X> {
                        map(
                            device,
                            Map::<PLimit<X>, Packets<m![QRow8], m![1 # 8]>>::words(|x| {
                                x.sub(const { NEAR as i32 / 2 })
                            }),
                            limits.view(),
                        )
                    };
                    let near_tiles = (history + ((tile + 1) * ROWS).min(prompt_len)
                        - far_tiles * FAR)
                        .div_ceil(NEAR)
                        .min(PromptTiles::SIZE);
                    let (peak, total, rows) = if far_tiles == 0 && near_tiles == 1 {
                        let cached = near(device, 0);
                        let scores =
                            PromptHeads::score::<_, G, _, Two, Wave32>(device, &held, &cached);
                        let logits = PromptHeads::mask(device, scores, &at, &limits);
                        let peak = AxisSum::within::<{ ReduceOp::Max }, Wave32, _, _, _, _, _, _>(
                            device,
                            logits.view(),
                        );
                        let (total, rows) = PromptHeads::weigh::<_, _, _, Two, Wave32>(
                            device, logits, &peak, &cached,
                        );
                        (peak, total, rows)
                    } else {
                        let mut done = Attended::none(device, &queries);
                        if far_tiles > 0 {
                            let mut landed = far(device, 0);
                            for at in 0..far_tiles.min(FarTiles::SIZE) {
                                let cached = landed;
                                landed = far(device, at + 1);
                                let logits = PromptHeads::score::<_, G, _, FarBlocks, Far128>(
                                    device, &held, &cached,
                                );
                                done = done.with(device, logits, cached);
                                #[unroll]
                                for _ in 0..FAR / NEAR {
                                    let half = less(device, limits);
                                    limits = less(device, half);
                                }
                            }
                        }
                        let mut landed = near(device, 0);
                        for tile in 0..(near_tiles - 1).min(PromptTiles::SIZE - 1) {
                            let cached = landed;
                            landed = near(device, tile + 1);
                            let scores =
                                PromptHeads::score::<_, G, _, Two, Wave32>(device, &held, &cached);
                            let logits = PromptHeads::mask(device, scores, &at, &limits);
                            done = done.with(device, logits, cached);
                            let half = less(device, limits);
                            limits = less(device, half);
                        }
                        let scores =
                            PromptHeads::score::<_, G, _, Two, Wave32>(device, &held, &landed);
                        let logits = PromptHeads::mask(device, scores, &at, &limits);
                        let Attended { peak, total, rows } = done.with(device, logits, landed);
                        (peak, total, Pointwise::cast(device, &rows))
                    };
                    drop((held, queries, limits));

                    let top: PDm<f32, X, PNum<G>, PAgreed> =
                        AxisSum::across::<{ ReduceOp::Max }, Block8, _, _, _, _, _, _>(
                            device, &peak,
                        );
                    let top: PDm<f32, X, PNum<G>> = view::relabel(top);
                    let top: PVrf<X, PNum<G>> = hold(device, &top);
                    let factor = map(
                        device,
                        Map::<PDm<f32, X, PNum<G>>>::on(|x| x.sub(&top).exp()),
                        peak.view(),
                    );
                    let held: PVrf<X, PNum<G>> = hold(device, &factor);
                    let scaled = map(
                        device,
                        Map::<PDm<f32, X, PNum<G>>>::on(|x| x.mul(&held).add(FLOOR)),
                        total.view(),
                    );
                    let all: PDm<f32, X, PNum<G>, PAgreed> =
                        AxisSum::across::<{ ReduceOp::Sum }, Block8, _, _, _, _, _, _>(
                            device, &scaled,
                        );
                    let all: PDm<f32, X, PNum<G>> = view::relabel(all);
                    let all: PVrf<X, PNum<G>> = hold(device, &all);
                    let share: PDm<f32, X, PNum<G>> = Pointwise::div(device, (&factor, &all));
                    let share: PVrf<X, PNum<G>> = hold(device, &share);
                    let rows: PDm<bf16, X, Pair<m![QRow8, G], m![H]>, PAgreed> =
                        WeightedSum::sum_slices::<Block8, _, _, _, _, _, _, _, _>(
                            device, &rows, &share,
                        );
                    let rows: PDm<bf16, X, m![QRow8, G, H], m![QPack32, 1 # 8]> =
                        view::relabel(rows);
                    let into = view::relabel::<
                        HbmTensorViewMut<_, X, m![QTile2, Cluster2, QPack32, QRow8, G, H]>,
                        _,
                    >(into_all.view_mut());
                    put(
                        device,
                        rows.view(),
                        view::tile::<
                            m![QTile2],
                            1,
                            m![QTile2 = 1 #{!} QTile2, Cluster2, QPack32, QRow8, G, H],
                            _,
                        >(into, tile),
                    );
                }
            }
        }
    }

    pub mod rows {
        //! One token of each of many requests: its attention over the windows of the paged cache that it
        //! reads, in waves of sixteen rows or a multiple of them.
        //!
        //! A row's window of 128 blocks lies over 32 slices. Each slice keeps its largest logit, the sum of
        //! its weights relative to that one, and their product with its values; a row's slices and windows
        //! are weighed against each other at the end.

        use crate::primitives::order::Lanes as _;
        use crate::primitives::tag;
        use crate::tensor::layout::Cells;
        use crate::tensor::view;
        use core::marker::PhantomData;

        use crate::tensor::prelude::*;

        use super::super::super::arithmetic::Pointwise;
        use super::super::super::axis::AxisSum;
        use super::super::super::gqa::GroupedQuery;
        use super::super::super::heads::KeyedHeads;
        use super::super::super::weighted::WeightedSum;
        use super::places::{
            Eight, FLOOR, HIDDEN, HeadsHbm, NOT_GREATER, NOT_LESS, One, Places, Rows, Tokens, Two,
            W16, Wave32, Window, Windows,
        };
        use crate::primitives::contramap::moves::{dma, hold, put, switch_hold};
        use crate::primitives::order::Packets;
        use crate::primitives::{Entry, Lengths, Map, flat_map, map};
        use crate::tensor::cache::{Block, Blocks, KeyValue, Layer};

        axes![Keys = 64];

        type Cl = m![W16 / 8];
        /// A slice reads 64 tokens of a window.
        type Sl = m![W16 % 8, Window / 4];
        type Agreed = m![W16 % 8, 32];
        type Dm<D, X, E, S = Sl> = DmTensor<D, X, Cl, S, E>;
        type Vrf<X, E> = VrfTensor<f32, X, Cl, Sl, E>;
        /// A number a row and query of its group.
        type Number<R, G> = Pair<m![R, G], m![1 # 8]>;
        type Rights<X, R, G, E> = TrfTensor<bf16, X, Cl, Sl, m![G], Pair<m![R], E>>;
        type Cached<X, R, H> = Dm<bf16, X, m![R, Window % 4, Block, KeyValue, H]>;

        /// A wave's row multiplier (`1` or `2` groups of 16) and how its per-row token limit fits
        /// registers.
        pub trait WaveRows: AxisName {
            type Limit: M + 'static;
            type LimitOuter: M + 'static;
        }

        impl WaveRows for One {
            type Limit = m![1 # 8];
            type LimitOuter = m![1];
        }

        impl WaveRows for Two {
            type Limit = m![Two, 1 # 8];
            type LimitOuter = m![Two];
        }

        /// What a wave's rows read, and its queries.
        pub struct Reader<'a, X: M, K: AxisName, H: AxisName> {
            pub places: &'a Places<X>,
            pub blocks: &'a Blocks<K, H, Block, bf16, X>,
            /// The layer's first entry of the cache.
            pub entry: usize,
            /// Windows that the longest request of the step fills.
            pub windows: usize,
            /// Rows of a window in the tables.
            pub rows: usize,
            /// The place of every token of a window.
            pub tokens: &'a HbmTensor<i32, X, m![Tokens]>,
        }

        /// Waves of `R` times sixteen rows.
        type Waved<R, E> = m![{ Symbol<WavesOf16<R>> }, R, W16, { E }];
        type OfWave<R, E> = m![1 # ({ Symbol<WavesOf16<R>> }), R, W16, { E }];

        #[derive(Clone, Debug)]
        struct WavesOf16<R>(PhantomData<fn() -> R>);

        impl<R: AxisName> AxisName for WavesOf16<R> {
            const NAME: Ident = Ident::new("WavesOf16");
            const SIZE: usize = Rows::SIZE / W16::SIZE / R::SIZE;
        }

        /// The tables of every window's rows by `Of` rows that attend together.
        #[derive(Clone, Debug)]
        struct Tables<Of>(PhantomData<fn() -> Of>);

        impl<Of: M + 'static> AxisName for Tables<Of> {
            const NAME: Ident = Ident::new("Tables");
            const SIZE: usize = Windows::SIZE * Rows::SIZE / Of::SIZE;
        }

        impl<X: M + 'static, K: AxisName, H: AxisName> Reader<'_, X, K, H> {
            /// The blocks that rows `Of` read, and how many, of table `at`.
            #[inline]
            fn lists<Of: M + 'static>(
                &self,
                at: usize,
            ) -> (
                view::Alias<'_, HbmTensor<i32, X, Pair<Of, m![Window]>>>,
                view::Alias<'_, HbmTensor<i32, X, Of>>,
            ) {
                type Every<Of> = Symbol<Tables<Of>>;
                type Row<Of> = Pair<Of, m![Window]>;
                (
                    view::alias_tile::<Every<Of>, 1, Row<Of>, Row<Of>, _, _, _>(
                        &self.places.blocks,
                        at,
                    ),
                    view::alias_tile::<Every<Of>, 1, Of, Of, _, _, _>(&self.places.lengths, at),
                )
            }

            /// Single-row paged attention over 64 slices (2 blocks = 32 tokens/slice), supporting 1..=16
            /// windows (`32K` KV).
            pub fn attend_one<G: AxisName>(
                &self,
                device: &mut Device,
                queries: &HeadsHbm<X, G, H>,
                into: &mut HeadsHbm<X, G, H>,
            ) {
                type Cl1 = m![1 # 2];
                type Far = m![Window / 32, 1 # 4, Window % 32 / 2];
                type Near = m![Window / 2 # 256];
                type Agreed1 = m![64 # 256];
                type Dm1<D, X, E, S = Far> = DmTensor<D, X, Cl1, S, E>;
                type Vrf1<X, E, S = Far> = VrfTensor<f32, X, Cl1, S, E>;
                type Num1<G> = Pair<m![One, G], m![1 # 8]>;
                type Rights1<X, G, E> = TrfTensor<bf16, X, Cl1, Far, m![G], Pair<m![One], E>>;
                type Cached1<X, H> = Dm1<bf16, X, m![One, Window % 2, Block, KeyValue, H]>;
                type Acc1<X, G, H> = Dm1<f32, X, Pair<m![One, G], m![H]>>;

                let tok_view = view::relabel::<
                    HbmTensorView<_, X, m![Window / 32, Window % 32 / 2, Wave32]>,
                    _,
                >(self.tokens.view());
                let tokens: Dm1<i32, X, m![Wave32]> = dma(device, tok_view);

                let q_row =
                    view::relabel::<HbmTensorView<_, X, m![One # Rows, G, H]>, _>(view::tile::<
                        m![Rows],
                        1,
                        m![Rows = 1 # Rows, G, H],
                        _,
                    >(
                        queries.view(),
                        0,
                    ));
                let q_dm: Dm1<bf16, X, m![One, G, H], m![4, 1 # 4, 16]> = dma(device, q_row);
                let q_dm: Dm1<bf16, X, m![One, G, H]> = view::relabel(q_dm);
                let held: Rights1<X, G, m![H]> = hold(device, &q_dm);
                drop(q_dm);

                let lim_row = view::tile::<m![Rows], 1, m![Rows = 1 # Rows, Eight], _>(
                    view::relabel::<HbmTensorView<_, X, m![Rows, Eight]>, _>(
                        self.places.tokens.view(),
                    ),
                    0,
                );
                let lim_dm: Dm1<i32, X, m![Eight], m![4, 1 # 4, 16]> = dma(device, lim_row);
                let lim_init: Dm1<i32, X, m![1 # 8]> = view::relabel(lim_dm);

                let read_win = |device: &mut Device, window: usize| -> Cached1<X, H> {
                    let (list, len) = self.lists::<m![One]>(window);
                    flat_map::<_, (), _>(
                        device,
                        (
                            Entry::from_layer(Layer {
                                blocks: self.blocks,
                                entry: self.entry,
                            }),
                            &*list,
                            Lengths::<m![Window], _, true>::new(&*len, 0),
                        ),
                    )
                };

                let weigh_one = |device: &mut Device,
                                 cached: Cached1<X, H>,
                                 lim: &VrfTensor<i32, X, Cl1, Far, m![1 # 8]>|
                 -> (
                    Dm1<f32, X, Num1<G>>,
                    Dm1<f32, X, Num1<G>>,
                    Dm1<bf16, X, Pair<m![One, G], m![H]>>,
                ) {
                    type Scores1<D, X, G> = Dm1<D, X, Pair<m![One, G], m![Wave32]>>;
                    let cached = view::relabel::<
                        DmTensorView<_, X, Cl1, Far, m![One, Wave32, KeyValue, H]>,
                        _,
                    >(cached.view());
                    let keys = view::tile::<m![KeyValue], 1, m![One, Wave32, 1 # KeyValue, H], _>(
                        cached.clone(),
                        0,
                    );
                    let scores: Scores1<f32, X, G> =
                        KeyedHeads::score_view::<_, _, _, m![G], m![One], m![Wave32], m![H], _, _>(
                            device, &held, keys,
                        );
                    let bias = map(
                        device,
                        Map::<
                            VrfTensor<f32, X, Cl1, Far, m![One, Wave32]>,
                            Packets<m![One, Wave32 / 8], m![Wave32 % 8]>,
                        >::words(|at| {
                            at.rsub(lim)
                                .from_fixed(31)
                                .fours()
                                .add(-0.5_f32)
                                .mul(-HIDDEN)
                                .eights()
                        }),
                        tokens.view(),
                    );
                    let logits =
                        map(
                            device,
                            Map::<
                                Scores1<f32, X, G>,
                                Packets<m![One, G, Wave32 / 8], m![Wave32 % 8]>,
                            >::tagged(
                                [
                                    Cmp::Less(f32::INFINITY),
                                    Cmp::Greater(f32::NEG_INFINITY),
                                    Cmp::False,
                                    Cmp::False,
                                ],
                                |x| {
                                    x.and(tag::two_imm((NOT_LESS, 0.0), (NOT_GREATER, 0.0)))
                                        .fours()
                                        .mul(const { GroupedQuery::root::<H>() })
                                        .eights()
                                        .min(&bias)
                                },
                            ),
                            scores.view(),
                        );
                    drop((scores, bias));
                    let peak = AxisSum::within::<{ ReduceOp::Max }, Wave32, _, _, _, _, _, _>(
                        device,
                        logits.view(),
                    );
                    let peak_v: Vrf1<X, Num1<G>> = hold(device, &peak);
                    let weights = map(
                        device,
                        Map::<Scores1<bf16, X, G>>::on(|x| x.sub(&peak_v).exp()),
                        logits.view(),
                    );
                    drop((logits, peak_v));
                    let total = AxisSum::within::<{ ReduceOp::Sum }, Wave32, _, _, _, _, _, _>(
                        device,
                        weights.view(),
                    );
                    let w_trf: TrfTensor<bf16, X, Cl1, Far, m![G], Pair<m![One, One], m![Wave32]>> =
                        hold(device, &weights);
                    drop(weights);
                    let values = view::tile::<m![KeyValue], 1, m![One, Wave32, 1 # KeyValue, H], _>(
                        cached.clone(),
                        1,
                    );
                    let part = KeyedHeads::pv_columns::<
                        _,
                        _,
                        _,
                        m![G],
                        m![One],
                        m![One],
                        m![Wave32],
                        m![H],
                        _,
                        _,
                    >(device, &w_trf, values);
                    (peak, total, part)
                };

                let cached0 = read_win(device, 0);
                let lim0 = hold(device, &lim_init);
                let (peak, total, part) = if self.windows == 1 {
                    let parts = weigh_one(device, cached0, &lim0);
                    drop((lim0, lim_init));
                    parts
                } else {
                    let (mut peak, mut total, part0) = weigh_one(device, cached0, &lim0);
                    drop(lim0);
                    let mut lim_cur = map(
                        device,
                        Map::<Dm1<i32, X, m![1 # 8]>, Packets<m![1], m![1 # 8]>>::words(|x| {
                            x.sub(const { Tokens::SIZE as i32 })
                        }),
                        lim_init.view(),
                    );
                    drop(lim_init);
                    let mut acc: Acc1<X, G, H> = Pointwise::cast(device, &part0);
                    drop(part0);
                    for i in 0..(self.windows - 1).min(Windows::SIZE - 1) {
                        let cached = read_win(device, i + 1);
                        let lim = hold(device, &lim_cur);
                        let lim_mid = map(
                            device,
                            Map::<Dm1<i32, X, m![1 # 8]>, Packets<m![1], m![1 # 8]>>::words(|x| {
                                x.sub(const { (Tokens::SIZE / 2) as i32 })
                            }),
                            lim_cur.view(),
                        );
                        drop(lim_cur);
                        lim_cur = map(
                            device,
                            Map::<Dm1<i32, X, m![1 # 8]>, Packets<m![1], m![1 # 8]>>::words(|x| {
                                x.sub(const { (Tokens::SIZE / 2) as i32 })
                            }),
                            lim_mid.view(),
                        );
                        drop(lim_mid);
                        let (p, t, part) = weigh_one(device, cached, &lim);
                        drop(lim);
                        let peak_v: Vrf1<X, Num1<G>> = hold(device, &peak);
                        drop(peak);
                        let top = map(
                            device,
                            Map::<Dm1<f32, X, Num1<G>>, Packets<m![One, G], m![1 # 8]>>::on(|x| {
                                x.max(&peak_v)
                            }),
                            p.view(),
                        );
                        let old_s = map(
                            device,
                            Map::<Dm1<f32, X, Num1<G>>>::on(|x| x.rsub(&peak_v).exp()),
                            top.view(),
                        );
                        drop(peak_v);
                        let top_v: Vrf1<X, Num1<G>> = hold(device, &top);
                        let new_s = map(
                            device,
                            Map::<Dm1<f32, X, Num1<G>>>::on(|x| x.sub(&top_v).exp()),
                            p.view(),
                        );
                        drop((top_v, p));
                        let t_old: Dm1<f32, X, Num1<G>> = Pointwise::mul(device, (&total, &old_s));
                        let t_new: Dm1<f32, X, Num1<G>> = Pointwise::mul(device, (&t, &new_s));
                        drop((total, t));
                        total = Pointwise::add(device, (&t_old, &t_new));
                        drop((t_old, t_new));
                        let old_v: Vrf1<X, Num1<G>> = hold(device, &old_s);
                        let new_v: Vrf1<X, Num1<G>> = hold(device, &new_s);
                        drop((old_s, new_s));
                        let acc_old = map(
                            device,
                            Map::<Acc1<X, G, H>>::on(|x| x.mul(&old_v)),
                            acc.view(),
                        );
                        let acc_new = map(
                            device,
                            Map::<Acc1<X, G, H>>::on(|x| x.mul(&new_v)),
                            part.view(),
                        );
                        drop((acc, part, old_v, new_v));
                        acc = Pointwise::add(device, (&acc_old, &acc_new));
                        peak = top;
                    }
                    drop(lim_cur);
                    let part: Dm1<bf16, X, Pair<m![One, G], m![H]>> = Pointwise::cast(device, &acc);
                    drop(acc);
                    (peak, total, part)
                };
                drop((held, tokens));

                let peak_n: Dm1<f32, X, Num1<G>, Near> = dma(device, &peak);
                let total_n: Dm1<f32, X, Num1<G>, Near> = dma(device, &total);
                let part_n: Dm1<bf16, X, Pair<m![One, G], m![H]>, Near> = dma(device, &part);
                drop((peak, total, part));
                let top: Dm1<f32, X, Num1<G>, Agreed1> =
                    AxisSum::across::<{ ReduceOp::Max }, Window, _, _, _, _, _, _>(device, &peak_n);
                let top: Dm1<f32, X, Num1<G>, Near> = view::relabel(top);
                let top_v: Vrf1<X, Num1<G>, Near> = hold(device, &top);
                let factor = map(
                    device,
                    Map::<Dm1<f32, X, Num1<G>, Near>>::on(|x| x.sub(&top_v).exp()),
                    peak_n.view(),
                );
                let factor_v: Vrf1<X, Num1<G>, Near> = hold(device, &factor);
                let scaled = map(
                    device,
                    Map::<Dm1<f32, X, Num1<G>, Near>>::on(|x| x.mul(&factor_v).add(FLOOR)),
                    total_n.view(),
                );
                let all: Dm1<f32, X, Num1<G>, Agreed1> =
                    AxisSum::across::<{ ReduceOp::Sum }, Window, _, _, _, _, _, _>(device, &scaled);
                let all: Dm1<f32, X, Num1<G>, Near> = view::relabel(all);
                let all_v: Vrf1<X, Num1<G>, Near> = hold(device, &all);
                let share: Dm1<f32, X, Num1<G>, Near> = Pointwise::div(device, (&factor, &all_v));
                let share_v: Vrf1<X, Num1<G>, Near> = hold(device, &share);
                let rows: Dm1<bf16, X, Pair<m![One, G], m![H]>, Agreed1> =
                    WeightedSum::sum_slices::<Window, _, _, _, _, _, _, _, _>(
                        device, &part_n, &share_v,
                    );
                let rows: Dm1<bf16, X, m![One, G, H], m![1 # 256]> = view::relabel(rows);
                let dst = view::relabel::<HbmTensorViewMut<_, X, m![One #{!} Rows, G, H]>, _>(
                    view::tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, G, H], _>(into.view_mut(), 0),
                );
                put(device, rows.view(), dst);
            }

            /// The rows that waves `first..last` of `queries` read.
            pub fn attend<R: WaveRows, G: AxisName>(
                &self,
                device: &mut Device,
                queries: &HeadsHbm<X, G, H>,
                (first, last): (usize, usize),
                into: &mut HeadsHbm<X, G, H>,
            ) where
                R::Limit: Cells,
            {
                let tokens: DmTensor<i32, X, m![2], m![8, Tokens / 64], m![Tokens % 64]> =
                    dma(device, self.tokens);
                let tokens: Dm<i32, X, m![Keys]> = view::relabel(tokens);
                if self.windows == 1 {
                    let mut landed = self.land::<R, G>(device, queries, first, 0);
                    for wave in first..last - 1 {
                        let next = self.land::<R, G>(device, queries, wave + 1, 0);
                        self.finish::<R, G>(device, landed, &tokens, into, wave);
                        landed = next;
                    }
                    self.finish::<R, G>(device, landed, &tokens, into, last - 1);
                } else {
                    for wave in first..last {
                        self.finish_many::<R, G>(device, queries, &tokens, into, wave);
                    }
                }
            }

            fn land<R: WaveRows, G: AxisName>(
                &self,
                device: &mut Device,
                queries: &HeadsHbm<X, G, H>,
                wave: usize,
                window: usize,
            ) -> Landed<X, R, G, H> {
                let (limits, queries) = (
                    view::relabel::<HbmTensorView<_, X, Waved<R, m![Eight]>>, _>(
                        self.places.tokens.view(),
                    ),
                    view::relabel::<HbmTensorView<_, X, Waved<R, m![G, H]>>, _>(queries.view()),
                );
                type W<R> = Symbol<WavesOf16<R>>;
                let limits: Dm<i32, X, m![R, Eight], Agreed> = dma(
                    device,
                    view::tile::<W<R>, 1, OfWave<R, m![Eight]>, _>(limits, wave),
                );
                let queries: Pieces<X, R, G, H> = dma(
                    device,
                    view::tile::<W<R>, 1, OfWave<R, m![G, H]>, _>(queries, wave),
                );
                // Last: a move that waits for one queued behind the read would hold the attention too.
                let cached = self.read::<R>(device, wave, window);
                (cached, limits, queries)
            }

            fn read<R: AxisName>(
                &self,
                device: &mut Device,
                wave: usize,
                window: usize,
            ) -> Cached<X, R, H> {
                let waves = self.rows / const { R::SIZE * W16::SIZE };
                let at = window * waves.min(WavesOf16::<R>::SIZE) + wave;
                let (lists, lengths) = self.lists::<m![R, W16]>(at);
                flat_map::<_, (), _>(
                    device,
                    (
                        Entry::from_layer(Layer {
                            blocks: self.blocks,
                            entry: self.entry,
                        }),
                        &*lists,
                        Lengths::<m![Window], _, true>::new(&*lengths, 0),
                    ),
                )
            }

            /// A wave of one window.
            fn finish<R: WaveRows, G: AxisName>(
                &self,
                device: &mut Device,
                (cached, limits, queries): Landed<X, R, G, H>,
                tokens: &Dm<i32, X, m![Keys]>,
                into: &mut HeadsHbm<X, G, H>,
                wave: usize,
            ) where
                R::Limit: Cells,
            {
                let held = RowHeads::hold_queries::<_, R, _, _>(device, queries);
                let limits: Dm<i32, X, R::Limit> = view::relabel(limits);
                let limits = hold(device, &limits);
                let parts = RowHeads::weigh::<_, R, _, _>(device, &held, cached, tokens, &limits);
                drop((held, limits));
                self.store_merged::<R, G>(device, parts, into, wave);
            }

            /// A wave across multiple windows of 128 blocks, merging online per slice.
            fn finish_many<R: WaveRows, G: AxisName>(
                &self,
                device: &mut Device,
                queries: &HeadsHbm<X, G, H>,
                tokens: &Dm<i32, X, m![Keys]>,
                into: &mut HeadsHbm<X, G, H>,
                wave: usize,
            ) where
                R::Limit: Cells,
            {
                type Row<R, G, E> = Pair<m![R, G], E>;
                type Acc<X, R, G, H> = Dm<f32, X, Row<R, G, m![H]>>;
                let (cached, limits, q_pieces) = self.land::<R, G>(device, queries, wave, 0);
                let lim_init: Dm<i32, X, R::Limit> = view::relabel(limits);
                let held = RowHeads::hold_queries::<_, R, _, _>(device, q_pieces);
                let lim0 = hold(device, &lim_init);
                let (mut peak, mut total, part0) =
                    RowHeads::weigh::<_, R, _, _>(device, &held, cached, tokens, &lim0);
                drop(lim0);
                let mut lim_dm = map(
                    device,
                    Map::<Dm<i32, X, R::Limit>, Packets<R::LimitOuter, m![1 # 8]>>::words(|x| {
                        x.sub(const { Tokens::SIZE as i32 })
                    }),
                    lim_init.view(),
                );
                drop(lim_init);
                let mut acc: Acc<X, R, G, H> = Pointwise::cast(device, &part0);
                drop(part0);
                for i in 0..(self.windows - 1).min(Windows::SIZE - 1) {
                    let cached = self.read::<R>(device, wave, i + 1);
                    let lim = hold(device, &lim_dm);
                    let lim_mid = map(
                        device,
                        Map::<Dm<i32, X, R::Limit>, Packets<R::LimitOuter, m![1 # 8]>>::words(
                            |x| x.sub(const { (Tokens::SIZE / 2) as i32 }),
                        ),
                        lim_dm.view(),
                    );
                    drop(lim_dm);
                    lim_dm = map(
                        device,
                        Map::<Dm<i32, X, R::Limit>, Packets<R::LimitOuter, m![1 # 8]>>::words(
                            |x| x.sub(const { (Tokens::SIZE / 2) as i32 }),
                        ),
                        lim_mid.view(),
                    );
                    drop(lim_mid);
                    let (p, t, part) =
                        RowHeads::weigh::<_, R, _, _>(device, &held, cached, tokens, &lim);
                    drop(lim);
                    let peak_v: Vrf<X, Number<R, G>> = hold(device, &peak);
                    drop(peak);
                    let top = map(
                        device,
                        Map::<Dm<f32, X, Number<R, G>>, Packets<m![R, G], m![1 # 8]>>::on(|x| {
                            x.max(&peak_v)
                        }),
                        p.view(),
                    );
                    let old_s = map(
                        device,
                        Map::<Dm<f32, X, Number<R, G>>>::on(|x| x.rsub(&peak_v).exp()),
                        top.view(),
                    );
                    drop(peak_v);
                    let top_vrf: Vrf<X, Number<R, G>> = hold(device, &top);
                    let new_s = map(
                        device,
                        Map::<Dm<f32, X, Number<R, G>>>::on(|x| x.sub(&top_vrf).exp()),
                        p.view(),
                    );
                    drop((top_vrf, p));
                    let t_old: Dm<f32, X, Number<R, G>> = Pointwise::mul(device, (&total, &old_s));
                    let t_new: Dm<f32, X, Number<R, G>> = Pointwise::mul(device, (&t, &new_s));
                    drop((total, t));
                    total = Pointwise::add(device, (&t_old, &t_new));
                    drop((t_old, t_new));
                    let old_vrf: Vrf<X, Row<R, G, m![1 # 8]>> = hold(
                        device,
                        view::relabel::<DmTensorView<_, X, Cl, Sl, Row<R, G, m![1 # 8]>>, _>(
                            old_s.view(),
                        ),
                    );
                    let new_vrf: Vrf<X, Row<R, G, m![1 # 8]>> = hold(
                        device,
                        view::relabel::<DmTensorView<_, X, Cl, Sl, Row<R, G, m![1 # 8]>>, _>(
                            new_s.view(),
                        ),
                    );
                    drop((old_s, new_s));
                    let acc_old = map(
                        device,
                        Map::<Acc<X, R, G, H>>::on(|x| x.mul(&old_vrf)),
                        acc.view(),
                    );
                    let acc_new = map(
                        device,
                        Map::<Acc<X, R, G, H>>::on(|x| x.mul(&new_vrf)),
                        part.view(),
                    );
                    drop((acc, part, old_vrf, new_vrf));
                    acc = Pointwise::add(device, (&acc_old, &acc_new));
                    peak = top;
                }
                drop((held, lim_dm));
                let part: Dm<bf16, X, Row<R, G, m![H]>> = Pointwise::cast(device, &acc);
                drop(acc);
                self.store_merged::<R, G>(device, (peak, total, part), into, wave);
            }

            fn store_merged<R: AxisName, G: AxisName>(
                &self,
                device: &mut Device,
                (peak, total, part): (
                    Dm<f32, X, Number<R, G>>,
                    Dm<f32, X, Number<R, G>>,
                    Dm<bf16, X, Pair<m![R, G], m![H]>>,
                ),
                into: &mut HeadsHbm<X, G, H>,
                wave: usize,
            ) {
                let top: Dm<f32, X, Number<R, G>, Agreed> =
                    AxisSum::across::<{ ReduceOp::Max }, Window, _, _, _, _, _, _>(device, &peak);
                let top: Dm<f32, X, Number<R, G>> = view::relabel(top);
                let top: Vrf<X, Number<R, G>> = hold(device, &top);
                let factor = map(
                    device,
                    Map::<Dm<f32, X, Number<R, G>>>::on(|x| x.sub(&top).exp()),
                    peak.view(),
                );
                let held: Vrf<X, Number<R, G>> = hold(device, &factor);
                let scaled = map(
                    device,
                    Map::<Dm<f32, X, Number<R, G>>>::on(|x| x.mul(&held).add(FLOOR)),
                    total.view(),
                );
                let all: Dm<f32, X, Number<R, G>, Agreed> =
                    AxisSum::across::<{ ReduceOp::Sum }, Window, _, _, _, _, _, _>(device, &scaled);
                let all: Dm<f32, X, Number<R, G>> = view::relabel(all);
                let all: Vrf<X, Number<R, G>> = hold(device, &all);
                let share: Dm<f32, X, Number<R, G>> = Pointwise::div(device, (&factor, &all));
                self.sum::<R, G>(device, &part, &share, into, wave);
            }

            /// Sums a wave's slices by their shares and stores its rows.
            fn sum<R: AxisName, G: AxisName>(
                &self,
                device: &mut Device,
                part: &Dm<bf16, X, Pair<m![R, G], m![H]>>,
                share: &Dm<f32, X, Number<R, G>>,
                into: &mut HeadsHbm<X, G, H>,
                wave: usize,
            ) {
                type Row<R, G, E> = Pair<m![R, G], E>;
                let share = view::relabel::<DmTensorView<_, X, Cl, Sl, Row<R, G, m![1 # 8]>>, _>(
                    share.view(),
                );
                let share: Vrf<X, Row<R, G, m![1 # 8]>> = hold(device, share);
                let rows: Dm<bf16, X, Row<R, G, m![H]>, Agreed> =
                    WeightedSum::sum_slices::<Window, _, _, _, _, _, _, _, _>(device, part, &share);
                let rows: Dm<bf16, X, m![R, G, H], m![W16 % 8, 1 # 32]> = view::relabel(rows);
                let into =
                    view::relabel::<HbmTensorViewMut<_, X, Waved<R, m![G, H]>>, _>(into.view_mut());
                put(
                    device,
                    rows.view(),
                    view::tile::<
                        Symbol<WavesOf16<R>>,
                        1,
                        m![1 #{!} ({ Symbol<WavesOf16<R>> }), R, W16, G, H],
                        _,
                    >(into, wave),
                );
            }
        }

        /// A wave's blocks, the tokens each row sees, and a piece of its row's queries a slice.
        type Landed<X, R, G, H> = (
            Cached<X, R, H>,
            Dm<i32, X, m![R, Eight], Agreed>,
            Pieces<X, R, G, H>,
        );
        type Pieces<X, R, G, H> = Dm<bf16, X, m![R, H % 64], m![W16 % 8, G, H / 64]>;

        /// The heads of rows that each see their own history.
        struct RowHeads;

        impl RowHeads {
            /// The switch spreads the pieces of the queries over the slices that score them.
            fn hold_queries<X: M, R: AxisName, G: AxisName, H: AxisName>(
                device: &mut Device,
                queries: Pieces<X, R, G, H>,
            ) -> Rights<X, R, G, m![H]> {
                let whole: Dm<bf16, X, m![R, G, H]> = switch_hold(device, &queries);
                hold(device, &whole)
            }

            /// The largest logit of each query of a slice, the sum of its weights relative to that one, and
            /// their product with the values.
            fn weigh<X: M + 'static, R: WaveRows, G: AxisName, H: AxisName>(
                device: &mut Device,
                queries: &Rights<X, R, G, m![H]>,
                cached: Cached<X, R, H>,
                tokens: &Dm<i32, X, m![Keys]>,
                limits: &VrfTensor<i32, X, Cl, Sl, R::Limit>,
            ) -> (
                Dm<f32, X, Number<R, G>>,
                Dm<f32, X, Number<R, G>>,
                Dm<bf16, X, Pair<m![R, G], m![H]>>,
            ) {
                type Scores<D, X, R, G> = Dm<D, X, Pair<m![R, G], m![Keys]>>;
                type Weights<X, R, G> =
                    TrfTensor<bf16, X, Cl, Sl, m![G], Pair<m![R, One], m![Keys]>>;
                let cached = view::relabel::<DmTensorView<_, X, Cl, Sl, m![R, Keys, KeyValue, H]>, _>(
                    cached.view(),
                );
                let keys = view::tile::<m![KeyValue], 1, m![R, Keys, 1 # KeyValue, H], _>(
                    cached.clone(),
                    0,
                );
                let scores: Scores<f32, X, R, G> =
                    KeyedHeads::score_view::<_, _, _, m![G], m![R], m![Keys], m![H], _, _>(
                        device, queries, keys,
                    );
                // Far above any logit where a row sees the token, and far below elsewhere.
                type Bias<X, R> = VrfTensor<f32, X, Cl, Sl, m![R, Keys]>;
                let bias = map(
                    device,
                    Map::<Bias<X, R>, Packets<m![R, Keys / 8], m![Keys % 8]>>::words(|at| {
                        at.rsub(limits)
                            .from_fixed(31)
                            .fours()
                            .add(-0.5_f32)
                            .mul(-HIDDEN)
                            .eights()
                    }),
                    tokens.view(),
                );
                // What a read past a row's blocks leaves counts as zero, for the bias hides it.
                let logits = map(
                    device,
                    Map::<Scores<f32, X, R, G>, Packets<m![R, G, Keys / 8], m![Keys % 8]>>::tagged(
                        [
                            Cmp::Less(f32::INFINITY),
                            Cmp::Greater(f32::NEG_INFINITY),
                            Cmp::False,
                            Cmp::False,
                        ],
                        |x| {
                            x.and(tag::two_imm((NOT_LESS, 0.0), (NOT_GREATER, 0.0)))
                                .fours()
                                .mul(const { GroupedQuery::root::<H>() })
                                .eights()
                                .min(&bias)
                        },
                    ),
                    scores.view(),
                );
                drop((scores, bias));
                let peak = AxisSum::within::<{ ReduceOp::Max }, Keys, _, _, _, _, _, _>(
                    device,
                    logits.view(),
                );
                let held: Vrf<X, Number<R, G>> = hold(device, &peak);
                let weights = map(
                    device,
                    Map::<Scores<bf16, X, R, G>>::on(|x| x.sub(&held).exp()),
                    logits.view(),
                );
                drop((logits, held));
                let total = AxisSum::within::<{ ReduceOp::Sum }, Keys, _, _, _, _, _, _>(
                    device,
                    weights.view(),
                );
                let held: Weights<X, R, G> = hold(device, &weights);
                drop(weights);
                let values = view::tile::<m![KeyValue], 1, m![R, Keys, 1 # KeyValue, H], _>(
                    cached.clone(),
                    1,
                );
                let part = KeyedHeads::pv_columns::<
                    _,
                    _,
                    _,
                    m![G],
                    m![R],
                    m![One],
                    m![Keys],
                    m![H],
                    _,
                    _,
                >(device, &held, values);
                (peak, total, part)
            }
        }
    }
}

pub mod pooled {
    //! The recurrence of up to 1024 rows over spread states: a token of each of many requests
    //! ([`lots`]), or a runtime number of one request's ([`prompt`]).
    //!
    //! It differs from the other forms in how requests are cached: queries and keys lie apart from
    //! values.

    use crate::tensor::prelude::*;

    use super::super::recurrent::map::{Dk, Dv, Pair2, Past, StateRow};
    use super::attend::places::{Rows, W16};
    use crate::primitives::{Entry, Keyed, flat_map};
    use crate::tensor::cache;

    axes![
        Lots = 64,
        // Requests whose states' byte offsets within a layer fit an index.
        Entries = 4096,
        // Tables of a block of 32 rows.
        Mask9 = 9,
        T = 32,
        U = 32,
    ];

    pub type Pool<X, E> = cache::Pool<bf16, X, E>;
    /// The three rows before a request's next one.
    pub type KeyRows<K> = m![Past, Pair2, K, Dk];
    pub type ValueRows<K, R> = m![Past, K, R, Dv];

    /// Rows of the mixer: queries then keys, values or outputs, and a gate a value head.
    pub type KeysHbm<X, K> = HbmTensor<bf16, X, m![Rows, Pair2, K, Dk]>;
    pub type ValuesHbm<X, K, R> = HbmTensor<bf16, X, m![Rows, K, R, Dv]>;
    pub type GatesHbm<X, K, R> = HbmTensor<f32, X, m![Rows, K, R]>;
    /// Of a block of 32 rows: lower, strictly lower, the identity, and the six steps of the solve.
    pub type Masks<X> = HbmTensor<bf16, X, m![Mask9, T, U]>;

    /// The recurrent caches: each request's matrix state, and the three rows before its next one. A
    /// layer's requests lie together, a runtime number of them. Queries and keys lie apart from values:
    /// transfers of one storage wait for each other.
    #[derive(DeviceSend)]
    pub struct States<X: M, K: AxisName, R: AxisName> {
        pub matrix: Pool<X, StateRow<K, R>>,
        pub keys: Pool<X, KeyRows<K>>,
        pub values: Pool<X, ValueRows<K, R>>,
    }

    impl<X: M, K: AxisName, R: AxisName> States<X, K, R> {
        /// Bytes of a request's state, and of its queries and keys or, as many, its values, in a layer
        /// on a chip.
        pub const MATRIX_BYTES: usize = <StateRow<K, R> as M>::SIZE * bf16::BITS / 8;
        pub const PAST_BYTES: usize = {
            assert!(<KeyRows<K> as M>::SIZE == <ValueRows<K, R> as M>::SIZE);
            <KeyRows<K> as M>::SIZE * bf16::BITS / 8
        };
        /// Bytes of all that a layer keeps of a request on a chip.
        pub const ENTRY_BYTES: usize = Self::MATRIX_BYTES + 2 * Self::PAST_BYTES;
    }

    /// Byte offsets, from their layer's first entry, of what requests `W` read and write.
    #[derive(DeviceSend)]
    pub struct Offsets<X: M, W: M> {
        pub read: HbmTensor<i32, X, W>,
        pub write: HbmTensor<i32, X, W>,
    }

    /// Where the decoding requests lie in the recurrent caches, by lots of sixteen. A lot is read
    /// whole, so its places past the last request name entries too; those are never written.
    #[derive(DeviceSend)]
    pub struct Slots<X: M> {
        pub matrix: Offsets<X, m![Lots, W16]>,
        pub past: Offsets<X, m![Lots, W16]>,
    }

    /// The states of requests in one pool.
    pub(crate) struct StatePool;

    impl StatePool {
        /// Lands the entries of a layer from entry `first` on that `at` names.
        #[inline]
        pub(super) fn recall<X: M, P: M, W: M, C: M, S: M, E: M>(
            device: &mut Device,
            (pool, first): (&Pool<X, P>, usize),
            at: &HbmTensor<i32, X, W>,
            into: DmTensorViewMut<'_, bf16, X, C, S, E>,
        ) {
            let entries = Entry::from_pool(pool, first);
            flat_map::<DmTensor<bf16, X, C, S, E>, (), _>(device, (entries, at, into));
        }

        /// Writes the entries of a layer from entry `first` on that `at` names.
        #[inline]
        pub(super) fn retain<X: M, P: M, W: M, C: M, S: M, E: M>(
            device: &mut Device,
            (pool, first): (&mut Pool<X, P>, usize),
            at: &HbmTensor<i32, X, W>,
            from: DmTensorView<'_, bf16, X, C, S, E>,
        ) {
            let entries = Entry::from_pool_mut(pool, first);
            flat_map::<HbmTensor<bf16, X, P>, Keyed<m![1], P>, _>(device, (entries, at, from));
        }
    }

    pub mod lots {
        //! Requests in lots of sixteen rows, each lot spread over every slice.
        //!
        //! A lot is prepared (window, convolution, norm, state) and then updated, so one lot is prepared
        //! while the lot before it is updated. Rows change slices through the switch only.

        use crate::primitives::contramap::SwitchConfig;
        use crate::primitives::order::Lanes as _;
        use crate::tensor::layout::Cells;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::super::arithmetic::Pointwise;
        use super::super::super::axis::AxisSum;
        use super::super::super::causal::Causal;
        use super::super::super::moments::Moments;
        use super::super::super::recurrent::map::{
            Cl, Dk, Dv, Exchange, Filters, Pair2, Part, Past, Spread, StateSl, Tap,
        };
        use super::super::super::recurrent::memory::Heads;
        use super::super::super::recurrent::{GatedDelta, OuterProduct, StateBlock};
        use super::super::super::transpose::Transpose;
        use super::super::attend::places::{One, Rows, W16};
        use super::super::passes::fanned::FannedPass;
        use super::{GatesHbm, KeysHbm, Lots, Slots, StatePool, States, ValuesHbm};
        use crate::functional::normalization::EPSILON;
        use crate::primitives::contramap::moves::{dma, fill, hold, put};
        use crate::primitives::order::{Own, Packets};
        use crate::primitives::{Map, Transport, contramap, map};

        axes![Chunks16 = 16, Chunk64 = 64,];

        type Clusters<K> = Cl<K>;
        type Dm<X, K, D, S, E> = DmTensor<D, X, Clusters<K>, S, E>;
        type Vrf<X, K, S, E> = VrfTensor<f32, X, Clusters<K>, S, E>;

        type OfLot<E> = m![Lots = 1 # Lots, { E }];

        /// Queries and keys of a row a slice, values of two rows.
        type KeySl<K> = m![K % (K / 2), Pair2, W16, 1 # 2];
        type ValueSl<K> = m![K % (K / 2), W16 % 8, W16 / 8, 1 # 4];
        type KeyWindow<X, K> = Dm<X, K, bf16, KeySl<K>, m![Tap, Dk]>;
        type ValueWindow<X, K, R> = Dm<X, K, bf16, ValueSl<K>, m![Tap, R, Dv]>;
        type State<X, K, R> = Dm<X, K, bf16, StateSl<K>, m![W16, R, Dv % 4, Dk % 64]>;
        type Vals<X, K, R, D> = Dm<X, K, D, StateSl<K>, m![W16, R, Dv % 4]>;
        /// Queries and keys on the state's slices.
        type Units<X, K> = Dm<X, K, bf16, StateSl<K>, m![Pair2, W16, Dk % 64]>;
        /// A number a row and value head there.
        type Factors<X, K, R> = Dm<X, K, f32, StateSl<K>, m![Chunks16, Chunk64, R, 1 # 8]>;

        /// A lot ready to update its states, and the window whose last rows it keeps.
        type Prepared<X, K, R> = (
            (Vals<X, K, R, bf16>, Units<X, K>),
            State<X, K, R>,
            (KeyWindow<X, K>, ValueWindow<X, K, R>),
        );

        /// The filters of every row group, kept in data memory so VRF stays free during `advance`.
        struct Taps<X: M + 'static, K: AxisName, R: AxisName> {
            keys: KeyWindow<X, K>,
            values: ValueWindow<X, K, R>,
        }

        impl<X: M + 'static, K: AxisName, R: AxisName> Taps<X, K, R> {
            fn load(device: &mut Device, filters: &Filters<X, K>) -> Self {
                type Keys<X, K> = Dm<X, K, bf16, m![K % (K / 2), Pair2, 16, 1 # 2], m![Tap, Dk]>;
                type Values<X, K, R> = Dm<X, K, bf16, m![K % (K / 2), 16, 1 # 4], m![Tap, R, Dv]>;
                let keys: Keys<X, K> = dma(device, &*PooledLots::keys_of(filters));
                let values: Values<X, K, R> =
                    dma(device, &*PooledLots::values_of::<_, _, R>(filters));
                Self {
                    keys: view::relabel(keys),
                    values: view::relabel(values),
                }
            }

            fn hold_keys(
                &self,
                device: &mut Device,
            ) -> Vrf<X, K, KeySl<K>, m![Dk / 8, Tap, Dk % 8]> {
                type Turned = Packets<m![Dk / 8, Tap], m![Dk % 8]>;
                contramap::<
                    Vrf<X, K, KeySl<K>, m![Dk / 8, Tap, Dk % 8]>,
                    { Transport::Direct(Tu::Sub) },
                    Turned,
                    _,
                >(device, self.keys.view())
            }

            fn hold_values(
                &self,
                device: &mut Device,
            ) -> Vrf<X, K, ValueSl<K>, m![(R, Dv) / 8, Tap, (R, Dv) % 8]> {
                type Turned<R> = Packets<m![(R, Dv) / 8, Tap], m![(R, Dv) % 8]>;
                contramap::<
                    Vrf<X, K, ValueSl<K>, m![(R, Dv) / 8, Tap, (R, Dv) % 8]>,
                    { Transport::Direct(Tu::Sub) },
                    Turned<R>,
                    _,
                >(device, self.values.view())
            }
        }

        /// The recurrence of one layer's rows of one token a request.
        pub struct Recurrence<'a, X: M + 'static, K: AxisName, R: AxisName> {
            pub keys: &'a KeysHbm<X, K>,
            pub values: &'a ValuesHbm<X, K, R>,
            pub gates: (&'a GatesHbm<X, K, R>, &'a GatesHbm<X, K, R>),
            pub filters: &'a Filters<X, K>,
            pub slots: &'a Slots<X>,
            /// The layer's first entry of the caches.
            pub first: usize,
        }

        /// A layer's operands of every lot.
        struct Layer<'a, X: M + 'static, K: AxisName, R: AxisName> {
            of: &'a Recurrence<'a, X, K, R>,
            taps: Taps<X, K, R>,
            strengths: Factors<X, K, R>,
            decays: Factors<X, K, R>,
        }

        impl<X: M + 'static, K: AxisName, R: AxisName> Recurrence<'_, X, K, R> {
            /// Fast single-row recurrence + gated RMSNorm for `live == 1`, avoiding 16-row and 64-row
            /// padding.
            pub fn run_one(
                &self,
                device: &mut Device,
                states: &mut States<X, K, R>,
                (read, write): (usize, usize),
                (z, gain): (&ValuesHbm<X, K, R>, &HbmTensor<bf16, X, m![Dv]>),
                out: &mut ValuesHbm<X, K, R>,
            ) {
                type KeySl1<K> = m![[K % (K / 2), Pair2] # 256];
                type ValSl1<K> = m![K % (K / 2) # 256];
                type State1<X, K, R> = Dm<X, K, bf16, StateSl<K>, m![One, R, Dv % 4, Dk % 64]>;
                type Vals1<X, K, R, D> = Dm<X, K, D, StateSl<K>, m![One, R, Dv % 4]>;

                let (read, write) = (self.first + read, self.first + write);
                let state: State1<X, K, R> = dma(device, &states.matrix[read]);
                let mut key_win = Dm::<X, K, bf16, KeySl1<K>, m![Tap, Dk]>::new();
                let mut val_win = Dm::<X, K, bf16, ValSl1<K>, m![Tap, R, Dv]>::new();
                // First three taps hold the request's past history.
                let (k_past_dst, v_past_dst): (
                    DmTensorViewMut<
                        '_,
                        bf16,
                        X,
                        m![K / (K / 2)],
                        m![[K % (K / 2), Pair2] # 256],
                        m![Past #{!} Tap, Dk],
                    >,
                    DmTensorViewMut<
                        '_,
                        bf16,
                        X,
                        m![K / (K / 2)],
                        m![K % (K / 2) # 256],
                        m![Past #{!} Tap, R, Dv],
                    >,
                ) = (
                    view::relabel(view::tile::<m![Tap], 3, m![Tap = 3 #{!} Tap, Dk], _>(
                        key_win.view_mut(),
                        0,
                    )),
                    view::relabel(view::tile::<m![Tap], 3, m![Tap = 3 #{!} Tap, R, Dv], _>(
                        val_win.view_mut(),
                        0,
                    )),
                );
                fill(device, states.keys[read].view(), k_past_dst);
                fill(device, states.values[read].view(), v_past_dst);
                fill(
                    device,
                    view::tile::<m![Rows], 1, m![Rows = 1 # Rows, Pair2, K, Dk], _>(
                        self.keys.view(),
                        0,
                    ),
                    view::tile::<m![Tap], 1, m![Tap = 1 #{!} Tap, Dk], _>(key_win.view_mut(), 3),
                );
                fill(
                    device,
                    view::tile::<m![Rows], 1, m![Rows = 1 # Rows, K, R, Dv], _>(
                        self.values.view(),
                        0,
                    ),
                    view::tile::<m![Tap], 1, m![Tap = 1 #{!} Tap, R, Dv], _>(val_win.view_mut(), 3),
                );
                let (k_next, v_next) = (
                    view::relabel::<
                        DmTensorView<
                            _,
                            X,
                            m![K / (K / 2)],
                            m![[K % (K / 2), Pair2] # 256],
                            m![Past # Tap, Dk],
                        >,
                        _,
                    >(view::tile::<m![Tap], 3, m![Tap = 3 # Tap, Dk], _>(
                        key_win.view(),
                        1,
                    )),
                    view::relabel::<
                        DmTensorView<
                            _,
                            X,
                            m![K / (K / 2)],
                            m![K % (K / 2) # 256],
                            m![Past # Tap, R, Dv],
                        >,
                        _,
                    >(view::tile::<m![Tap], 3, m![Tap = 3 # Tap, R, Dv], _>(
                        val_win.view(),
                        1,
                    )),
                );
                put(device, k_next, states.keys[write].view_mut());
                put(device, v_next, states.values[write].view_mut());

                type TurnedK = Packets<m![Dk / 8, Tap], m![Dk % 8]>;
                type TurnedV<R> = Packets<m![(R, Dv) / 8, Tap], m![(R, Dv) % 8]>;
                let kt_dm: Dm<X, K, bf16, KeySl1<K>, m![Tap, Dk]> =
                    dma(device, &*PooledLots::keys_of(self.filters));
                let vt_dm: Dm<X, K, bf16, ValSl1<K>, m![Tap, R, Dv]> =
                    dma(device, &*PooledLots::values_of::<_, _, R>(self.filters));
                let kt = contramap::<
                    Vrf<X, K, KeySl1<K>, m![Dk / 8, Tap, Dk % 8]>,
                    { Transport::Direct(Tu::Sub) },
                    TurnedK,
                    _,
                >(device, kt_dm.view());
                let x: Dm<X, K, bf16, KeySl1<K>, m![Dk]> =
                    Causal::convolve_one::<Tap, _, _, _, m![Dk]>(device, &key_win, &kt);
                drop((key_win, kt_dm, kt));
                let x: Dm<X, K, bf16, KeySl1<K>, m![Dk]> = Pointwise::silu(device, &x);
                let vt = contramap::<
                    Vrf<X, K, ValSl1<K>, m![(R, Dv) / 8, Tap, (R, Dv) % 8]>,
                    { Transport::Direct(Tu::Sub) },
                    TurnedV<R>,
                    _,
                >(device, vt_dm.view());
                let v: Dm<X, K, bf16, ValSl1<K>, m![R, Dv]> =
                    Causal::convolve_one::<Tap, _, _, _, m![(R, Dv)]>(device, &val_win, &vt);
                drop((val_win, vt_dm, vt));
                let v: Dm<X, K, bf16, ValSl1<K>, m![R, Dv]> = Pointwise::silu(device, &v);

                let sq = Moments::square_one(device, &x);
                let inv =
                    map(
                        device,
                        Map::<
                            Vrf<X, K, KeySl1<K>, m![1 # 8]>,
                            Packets<m![1], m![1 # 8]>,
                            { Tu::Sub },
                        >::on(|s| {
                            s.first()
                                .add(const { f32::from_bits(EPSILON as u32) })
                                .rsqrt()
                                .pad()
                        }),
                        sq.view(),
                    );
                let unit = map(
                    device,
                    Map::<Dm<X, K, bf16, KeySl1<K>, m![Dk]>>::on(|x| x.mul(&inv)),
                    x.view(),
                );
                drop((x, sq, inv));

                let units: Dm<X, K, bf16, m![K % (K / 2), 32, Dk / 64], m![Pair2, One, Dk % 64]> =
                    dma(device, &unit);
                let units: Dm<X, K, bf16, StateSl<K>, m![Pair2, One, Dk % 64]> =
                    view::relabel(units);
                drop(unit);
                let v_burst: Dm<X, K, bf16, m![K % (K / 2), Dv / 4, 2], m![One, R, Dv % 4]> =
                    dma(device, &v);
                let v_burst: Vals1<X, K, R, bf16> = view::relabel(v_burst);
                drop(v);

                type Row<X, K, E> = Dm<X, K, f32, m![K % (K / 2) # 256], E>;
                let load = |device: &mut Device,
                            rows: &GatesHbm<X, K, R>|
                 -> Row<X, K, m![One, R, 1 # 8]> {
                    let row =
                        view::tile::<m![Rows], 1, m![Rows = 1 # Rows, K, R], _>(rows.view(), 0);
                    let row: Row<X, K, m![One, R]> = dma(device, row);
                    view::relabel(Transpose::unpack::<8, _, _, _, _, m![One, R]>(device, &row))
                };
                let b_dm = load(device, self.gates.0);
                let d_dm = load(device, self.gates.1);
                let d_exp: Row<X, K, m![One, R, 1 # 8]> = Pointwise::exp(device, &d_dm);
                drop(d_dm);
                let b_all: Dm<X, K, f32, m![K % (K / 2), 64], m![One, R, 1 # 8]> =
                    dma(device, &b_dm);
                let d_all: Dm<X, K, f32, m![K % (K / 2), 64], m![One, R, 1 # 8]> =
                    dma(device, &d_exp);
                drop((b_dm, d_exp));
                let b_pad: Dm<X, K, f32, StateSl<K>, m![One, R, 1 # 8]> = view::relabel(b_all);
                let d_pad: Dm<X, K, f32, StateSl<K>, m![One, R, 1 # 8]> = view::relabel(d_all);
                let strength: Vrf<X, K, StateSl<K>, m![One, R, 1 # 8]> = hold(device, &b_pad);
                let decay: Vrf<X, K, StateSl<K>, m![One, R, 1 # 8]> = hold(device, &d_pad);
                drop((b_pad, d_pad));

                type OfKind1 = m![Pair2 = 1 # Pair2, One, Dk % 64];
                let key: TrfTensor<bf16, X, Clusters<K>, StateSl<K>, m![1], m![One, Dk % 64]> =
                    hold(
                        device,
                        view::tile::<m![Pair2], 1, OfKind1, _>(units.view(), 1),
                    );
                let value: Vrf<X, K, StateSl<K>, m![One, R, Dv % 4]> = hold(device, &v_burst);
                let part = StateBlock::state_dot::<_, _, _, m![One], m![R], m![Dv % 4], m![Dk % 64]>(
                    device, &state, &key,
                );
                drop(key);
                let recalled: Vals1<X, K, R, f32> =
                    AxisSum::sum_neighbors::<1, _, _, _, _, _>(device, &part);
                let delta = map(
                    device,
                    Map::<Vrf<X, K, StateSl<K>, m![One, R, Dv % 4]>, Own<m![One, R, Dv % 4]>>::on(
                        |x| x.fours().mul(&decay).rsub(&value).mul1(&strength).eights(),
                    ),
                    recalled.view(),
                );
                drop((part, recalled, v_burst, value, strength));
                let key_v: Vrf<X, K, StateSl<K>, m![One, Dk % 64]> = hold(
                    device,
                    view::tile::<m![Pair2], 1, OfKind1, _>(units.view(), 1),
                );
                let decayed: Dm<X, K, f32, StateSl<K>, m![One, R, Dv % 4, Dk % 64]> =
                    Pointwise::mul(device, (&state, &decay));
                drop((state, decay));
                let query: TrfTensor<bf16, X, Clusters<K>, StateSl<K>, m![1], m![One, Dk % 64]> =
                    hold(
                        device,
                        view::tile::<m![Pair2], 1, OfKind1, _>(units.view(), 0),
                    );
                drop(units);
                let state: State1<X, K, R> = OuterProduct::add(device, &decayed, &key_v, &delta);
                drop((decayed, key_v, delta));
                put(device, state.view(), states.matrix[write].view_mut());
                let part = StateBlock::state_dot::<_, _, _, m![One], m![R], m![Dv % 4], m![Dk % 64]>(
                    device, &state, &query,
                );
                drop((state, query));
                let sums: Vals1<X, K, R, bf16> =
                    AxisSum::sum_neighbors::<1, _, _, _, _, _>(device, &part);
                drop(part);
                type First1<X, K, R> =
                    Dm<X, K, bf16, m![K % (K / 2), Dv / 4, 1 # 2], m![One, R, Dv % 4]>;
                let sums: First1<X, K, R> = view::relabel(sums);
                type OutSl1<K, R> = m![[K % (K / 2), R] # 256];
                let row: Dm<X, K, bf16, OutSl1<K, R>, m![Dv]> = dma(device, &sums);
                drop(sums);

                let open: Dm<X, K, bf16, OutSl1<K, R>, m![Dv]> = dma(
                    device,
                    view::tile::<m![Rows], 1, m![Rows = 1 # Rows, K, R, Dv], _>(z.view(), 0),
                );
                const UNSCALED: usize =
                    (f32::from_bits(EPSILON as u32) * Dk::SIZE as f32).to_bits() as usize;
                let g_dm: DmTensor<bf16, X, m![2], m![8 # 256], m![Dv]> = dma(device, gain);
                let g_dm: Dm<X, K, bf16, OutSl1<K, R>, m![Dv]> = view::relabel(g_dm);
                let g_vrf: Vrf<X, K, OutSl1<K, R>, m![Dv]> = hold(device, &g_dm);
                drop(g_dm);
                let sq = Moments::square_one(device, &row);
                let inv =
                    map(
                        device,
                        Map::<
                            Vrf<X, K, OutSl1<K, R>, m![1 # 8]>,
                            Packets<m![1], m![1 # 8]>,
                            { Tu::Sub },
                        >::on(|s| {
                            s.first()
                                .mul(const { 1.0 / Dv::SIZE as f32 })
                                .add(const { f32::from_bits(UNSCALED as u32) })
                                .rsqrt()
                                .pad()
                        }),
                        sq.view(),
                    );
                let gated: Dm<X, K, bf16, OutSl1<K, R>, m![Dv]> =
                    GatedDelta::gated_norm::<true, _, _, _, _, _, _, _, _, _>(
                        device, &row, &open, &inv, &g_vrf,
                    );
                put(
                    device,
                    gated.view(),
                    view::tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, K, R, Dv], _>(
                        out.view_mut(),
                        0,
                    ),
                );
            }

            /// What the rows of lots `first..last` read, before the output gate.
            pub fn run(
                &self,
                device: &mut Device,
                states: &mut States<X, K, R>,
                (first, live): (usize, usize),
                out: &mut ValuesHbm<X, K, R>,
            ) {
                let last = FannedPass::passes::<16>(live, Rows::SIZE);
                let taps = Taps::<X, K, R>::load(device, self.filters);
                let (strengths, decays) = self.spread(device, first / 4, last.div_ceil(4));
                let layer = Layer {
                    of: self,
                    taps,
                    strengths,
                    decays,
                };
                let mut prepared = layer.prepare(device, states, first);
                for lot in first..last - 1 {
                    let (operands, state, window) = prepared;
                    layer.keep(device, states, window, lot, 16);
                    let next = layer.window(device, states, lot + 1);
                    let next_state = layer.gather(device, states, lot + 1);
                    let (query, state) = layer.advance(device, operands, state, lot);
                    layer.store(device, states, &state, lot, 16);
                    let next_operands = layer.operands(device, &next);
                    layer.read(device, state, query, out, lot);
                    prepared = (next_operands, next_state, next);
                }
                let rem = (live - (last - 1) * 16).min(16);
                let (operands, state, window) = prepared;
                layer.keep(device, states, window, last - 1, rem);
                let (query, state) = layer.advance(device, operands, state, last - 1);
                layer.store(device, states, &state, last - 1, rem);
                layer.read(device, state, query, out, last - 1);
            }

            /// The strengths and decays of chunks `first..last` of 64 rows on the states' slices.
            fn spread(
                &self,
                device: &mut Device,
                first: usize,
                last: usize,
            ) -> (Factors<X, K, R>, Factors<X, K, R>) {
                type Seed<X, K, E> = Dm<X, K, f32, m![K % (K / 2), Chunk64], E>;
                type Order<R> = Packets<m![R, Chunk64], m![1 # 8], m![1 # 8], m![R], m![1 # 8]>;
                const ROUTE: SwitchConfig = SwitchConfig::Broadcast1 {
                    slice1: 64,
                    slice0: 1,
                };
                let load = |device: &mut Device,
                            rows: &GatesHbm<X, K, R>,
                            at: usize|
                 -> Seed<X, K, m![R, 1 # 8]> {
                    let rows = view::relabel::<HbmTensorView<_, X, m![Chunks16, Chunk64, K, R]>, _>(
                        rows.view(),
                    );
                    let rows = view::tile::<m![Chunks16], 1, m![Chunks16 = 1 # 16, Chunk64, K, R], _>(
                        rows, at,
                    );
                    let rows: Seed<X, K, m![R]> = dma(device, rows);
                    view::relabel(Transpose::unpack::<8, _, _, _, _, m![R]>(device, &rows))
                };
                let place = |device: &mut Device,
                             seed: &Seed<X, K, m![R, 1 # 8]>,
                             all: &mut Factors<X, K, R>,
                             at: usize| {
                    let place = view::tile::<
                        m![Chunks16],
                        1,
                        m![Chunks16 = 1 #{!} 16, Chunk64, R, 1 # 8],
                        _,
                    >(all.view_mut(), at);
                    contramap::<Factors<X, K, R>, { Transport::Switch(Tu::Sub) }, Order<R>, _>(
                        device,
                        (seed.view(), ROUTE, place),
                    );
                };
                let (mut strengths, mut decays) =
                    (Factors::<X, K, R>::new(), Factors::<X, K, R>::new());
                for chunk in first..last {
                    let strength = load(device, self.gates.0, chunk);
                    let decay = load(device, self.gates.1, chunk);
                    place(device, &strength, &mut strengths, chunk);
                    let decay: Seed<X, K, m![R, 1 # 8]> = Pointwise::exp(device, &decay);
                    place(device, &decay, &mut decays, chunk);
                }
                (strengths, decays)
            }
        }

        impl<X: M + 'static, K: AxisName, R: AxisName> Layer<'_, X, K, R> {
            fn prepare(
                &self,
                device: &mut Device,
                states: &States<X, K, R>,
                lot: usize,
            ) -> Prepared<X, K, R> {
                let window = self.window(device, states, lot);
                let state = self.gather(device, states, lot);
                (self.operands(device, &window), state, window)
            }

            /// The three rows before each of the lot's, and the lot's in place behind them.
            fn window(
                &self,
                device: &mut Device,
                states: &States<X, K, R>,
                lot: usize,
            ) -> (KeyWindow<X, K>, ValueWindow<X, K, R>) {
                type Early<E> = m![Past #{!} Tap, { E }];
                let (mut keys, mut values) =
                    (KeyWindow::<X, K>::new(), ValueWindow::<X, K, R>::new());
                let (into_keys, into_values) = (
                    view::relabel::<
                        DmTensorViewMut<_, X, OfKeys<K>, m![{ KeysBefore<K> }], Early<m![Dk]>>,
                        _,
                    >(view::tile::<m![Tap], 3, m![Tap = 3 #{!} Tap, Dk], _>(
                        keys.view_mut(),
                        0,
                    )),
                    view::relabel::<
                        DmTensorViewMut<
                            _,
                            X,
                            OfValues<K>,
                            m![{ ValuesBefore<K> }],
                            Early<m![R, Dv]>,
                        >,
                        _,
                    >(view::tile::<m![Tap], 3, m![Tap = 3 #{!} Tap, R, Dv], _>(
                        values.view_mut(),
                        0,
                    )),
                );
                let past = PooledLots::lot_at(&self.of.slots.past.read, lot);
                StatePool::recall(device, (&states.keys, self.of.first), &past, into_keys);
                StatePool::recall(device, (&states.values, self.of.first), &past, into_values);
                type Last<E> = m![Tap = 1 #{!} Tap, { E }];
                let own = view::tile::<m![Tap], 1, Last<m![Dk]>, _>(keys.view_mut(), 3);
                fill(
                    device,
                    PooledLots::lot_of::<_, _, m![Pair2, K, Dk]>(self.of.keys, lot),
                    own,
                );
                let own = view::tile::<m![Tap], 1, Last<m![R, Dv]>, _>(values.view_mut(), 3);
                fill(
                    device,
                    PooledLots::lot_of::<_, _, m![K, R, Dv]>(self.of.values, lot),
                    own,
                );
                (keys, values)
            }

            /// The window's last three rows, which the requests' next tokens follow.
            fn keep(
                &self,
                device: &mut Device,
                states: &mut States<X, K, R>,
                (keys, values): (KeyWindow<X, K>, ValueWindow<X, K, R>),
                lot: usize,
                rem: usize,
            ) {
                type Next<E> = m![Past # Tap, { E }];
                let (keys, values) = (
                    view::relabel::<
                        DmTensorView<_, X, OfKeys<K>, m![{ KeysBefore<K> }], Next<m![Dk]>>,
                        _,
                    >(view::tile::<m![Tap], 3, m![Tap = 3 # Tap, Dk], _>(
                        keys.view(),
                        1,
                    )),
                    view::relabel::<
                        DmTensorView<_, X, OfValues<K>, m![{ ValuesBefore<K> }], Next<m![R, Dv]>>,
                        _,
                    >(view::tile::<m![Tap], 3, m![Tap = 3 # Tap, R, Dv], _>(
                        values.view(),
                        1,
                    )),
                );
                let slots = PooledLots::lot_at(&self.of.slots.past.write, lot);
                let first = self.of.first;
                if rem == 16 {
                    StatePool::retain(device, (&mut states.keys, first), &slots, keys);
                    StatePool::retain(device, (&mut states.values, first), &slots, values);
                } else {
                    #[unroll]
                    for at in 0..16 {
                        if at < rem {
                            let slot = view::alias_tile::<m![W16], 1, m![1], m![W16 = 1], _, _, _>(
                                &slots, at,
                            );
                            let key = keys
                                .slice_tile::<m![W16], 1, m![K % (K / 2), Pair2, W16 = 1 # W16, 1 # 2]>(at);
                            let val = values
                            .slice_tile::<
                                m![W16 % 8],
                                1,
                                m![K % (K / 2), W16 % 8 = 1 # 8, W16 / 8, 1 # 4],
                            >(at % 8)
                            .slice_tile::<
                                m![W16 / 8],
                                1,
                                m![K % (K / 2), W16 % 8 = 1 # 8, W16 / 8 = 1 # 2, 1 # 4],
                            >(at / 8);
                            StatePool::retain(device, (&mut states.keys, first), &slot, key);
                            StatePool::retain(device, (&mut states.values, first), &slot, val);
                        }
                    }
                }
            }

            fn gather(
                &self,
                device: &mut Device,
                states: &States<X, K, R>,
                lot: usize,
            ) -> State<X, K, R> {
                let at = PooledLots::lot_at(&self.of.slots.matrix.read, lot);
                let mut state = State::<X, K, R>::new();
                let into = state.view_mut();
                StatePool::recall(device, (&states.matrix, self.of.first), &at, into);
                state
            }

            fn store(
                &self,
                device: &mut Device,
                states: &mut States<X, K, R>,
                state: &State<X, K, R>,
                lot: usize,
                rem: usize,
            ) {
                let slots = PooledLots::lot_at(&self.of.slots.matrix.write, lot);
                let first = self.of.first;
                if rem == 16 {
                    StatePool::retain(device, (&mut states.matrix, first), &slots, state.view());
                } else {
                    for at in 0..rem {
                        let slot =
                            view::alias_tile::<m![W16], 1, m![1], m![W16 = 1], _, _, _>(&slots, at);
                        let one = view::tile::<m![W16], 1, m![W16 = 1 # W16, R, Dv % 4, Dk % 64], _>(
                            state.view(),
                            at,
                        );
                        StatePool::retain(device, (&mut states.matrix, first), &slot, one);
                    }
                }
            }

            /// The lot's rows filtered and activated: values, and unit queries and keys, on the states'
            /// slices.
            fn operands(
                &self,
                device: &mut Device,
                (keys, values): &(KeyWindow<X, K>, ValueWindow<X, K, R>),
            ) -> (Vals<X, K, R, bf16>, Units<X, K>) {
                type Rows1<X, K, D> = Dm<X, K, D, KeySl<K>, m![Dk]>;
                type Rows2<X, K, R> = Dm<X, K, bf16, ValueSl<K>, m![R, Dv]>;
                type Number = m![1 # 8];
                let key_taps = self.taps.hold_keys(device);
                let x: Rows1<X, K, bf16> =
                    Causal::convolve_one::<Tap, _, _, _, m![Dk]>(device, keys, &key_taps);
                drop(key_taps);
                let x: Rows1<X, K, bf16> = Pointwise::silu(device, &x);
                let val_taps = self.taps.hold_values(device);
                let v: Rows2<X, K, R> =
                    Causal::convolve_one::<Tap, _, _, _, m![(R, Dv)]>(device, values, &val_taps);
                drop(val_taps);
                let v: Rows2<X, K, R> = Pointwise::silu(device, &v);
                let squares = Moments::square_one(device, &x);
                let inverse = map(
                    device,
                    Map::<Vrf<X, K, KeySl<K>, Number>, Packets<m![1], Number>, { Tu::Sub }>::on(
                        |sum| {
                            sum.first()
                                .add(const { f32::from_bits(EPSILON as u32) })
                                .rsqrt()
                                .pad()
                        },
                    ),
                    squares.view(),
                );
                let unit = map(
                    device,
                    Map::<Rows1<X, K, bf16>>::on(|x| x.mul(&inverse)),
                    x.view(),
                );
                drop((x, squares, inverse));
                type Halves<X, K> = Dm<
                    X,
                    K,
                    bf16,
                    m![K % (K / 2), Pair2, W16, Dk / 64],
                    m![Dk % 64 / 16, 1 # 2, Dk % 16],
                >;
                let halves: Halves<X, K> = Exchange::<
                    m![Dk % 64 / 16],
                    m![1 # 2],
                    m![Dk / 64],
                    m![Dk % 16],
                    m![Dk % 16],
                    1,
                >::run(device, &unit);
                drop(unit);
                type Everywhere<X, K> =
                    Dm<X, K, bf16, m![K % (K / 2), 32, Dk / 64], m![Pair2, W16, Dk % 64]>;
                let units: Everywhere<X, K> =
                    Spread::<m![Dk % 64 / 16], m![Pair2, W16], m![Dk % 16], m![Dk % 16], 2>::run(
                        device, &halves,
                    );
                drop(halves);

                type By16<X, K, R> = Dm<
                    X,
                    K,
                    bf16,
                    m![K % (K / 2), Dv / 16, W16 / 8, 1 # 4],
                    m![W16 % 8, R, Dv % 16],
                >;
                type By8<X, K, R> =
                    Dm<X, K, bf16, m![K % (K / 2), Dv / 16, Dv / 8 % 2, 1 # 4], m![W16, R, Dv % 8]>;
                type By8Flat<X, K, R> =
                    Dm<X, K, bf16, m![K % (K / 2), Dv / 8, 1 # 4], m![W16, R, Dv / 4 % 2, Dv % 4]>;
                type By4<X, K, R> = Dm<
                    X,
                    K,
                    bf16,
                    m![K % (K / 2), Dv / 8, Dv / 4 % 2, W16 % 2],
                    m![W16 / 2, 1 # 4, R, Dv % 4],
                >;
                type Copied<X, K, R> =
                    Dm<X, K, bf16, m![K % (K / 2), Dv / 4, 2], m![W16, R, Dv % 4]>;
                type Four<R> = m![(R, Dv % 4) # 16];
                let v: By16<X, K, R> =
                    Exchange::<m![R], m![W16 % 8], m![Dv / 16], m![Dv % 16], m![Dv % 16], 8>::run(
                        device, &v,
                    );
                let v: By8<X, K, R> = Exchange::<
                    m![W16 % 8, R],
                    m![W16 / 8],
                    m![Dv / 8 % 2],
                    m![Dv % 8],
                    m![Dv % 8 # 16],
                    4,
                >::run(device, &v);
                let v: By8Flat<X, K, R> = view::relabel(v);
                let v: By4<X, K, R> = Exchange::<
                    m![W16 / 2],
                    m![1 # 4],
                    m![Dv / 4 % 2, W16 % 2],
                    m![R, Dv % 4],
                    Four<R>,
                    1,
                >::run(device, &v);
                let v: Copied<X, K, R> =
                    Spread::<m![W16 / 2], m![W16 % 2], m![R, Dv % 4], Four<R>, 1>::run(device, &v);
                (view::relabel(v), view::relabel(units))
            }

            /// The states after the lot, and the queries that read them.
            fn advance(
                &self,
                device: &mut Device,
                (values, units): (Vals<X, K, R, bf16>, Units<X, K>),
                state: State<X, K, R>,
                lot: usize,
            ) -> (
                TrfTensor<bf16, X, Clusters<K>, StateSl<K>, m![1], m![W16, Dk % 64]>,
                State<X, K, R>,
            ) {
                type OfKind = m![Pair2 = 1 # Pair2, W16, Dk % 64];
                let unit = |device: &mut Device, kind: usize| {
                    hold::<TrfTensor<bf16, X, Clusters<K>, StateSl<K>, m![1], m![W16, Dk % 64]>, _>(
                        device,
                        view::tile::<m![Pair2], 1, OfKind, _>(units.view(), kind),
                    )
                };
                let factor = |device: &mut Device, of: &Factors<X, K, R>| {
                    let of = view::relabel::<
                        DmTensorView<_, X, Clusters<K>, StateSl<K>, m![Lots, W16, R, 1 # 8]>,
                        _,
                    >(of.view());
                    let of = view::tile::<m![Lots], 1, OfLot<m![W16, R, 1 # 8]>, _>(of, lot);
                    hold::<Vrf<X, K, StateSl<K>, m![W16, R, 1 # 8]>, _>(device, of)
                };
                let key = unit(device, 1);
                let value: Vrf<X, K, StateSl<K>, m![W16, R, Dv % 4]> = hold(device, &values);
                let strength = factor(device, &self.strengths);
                let decay = factor(device, &self.decays);
                let part = StateBlock::state_dot::<_, _, _, m![W16], m![R], m![Dv % 4], m![Dk % 64]>(
                    device, &state, &key,
                );
                drop(key);
                let recalled: Vals<X, K, R, f32> =
                    AxisSum::sum_neighbors::<1, _, _, _, _, _>(device, &part);
                let delta = map(
                    device,
                    Map::<Vrf<X, K, StateSl<K>, m![W16, R, Dv % 4]>, Own<m![W16, R, Dv % 4]>>::on(
                        |x| x.fours().mul(&decay).rsub(&value).mul1(&strength).eights(),
                    ),
                    recalled.view(),
                );
                drop((part, recalled, values, value, strength));
                let key: Vrf<X, K, StateSl<K>, m![W16, Dk % 64]> = hold(
                    device,
                    view::tile::<m![Pair2], 1, OfKind, _>(units.view(), 1),
                );
                let decayed: Dm<X, K, f32, StateSl<K>, m![W16, R, Dv % 4, Dk % 64]> =
                    Pointwise::mul(device, (&state, &decay));
                drop((state, decay));
                let query = unit(device, 0);
                let state = OuterProduct::add(device, &decayed, &key, &delta);
                (query, state)
            }

            /// Stores what the lot's queries read of their states.
            fn read(
                &self,
                device: &mut Device,
                state: State<X, K, R>,
                query: TrfTensor<bf16, X, Clusters<K>, StateSl<K>, m![1], m![W16, Dk % 64]>,
                out: &mut ValuesHbm<X, K, R>,
                lot: usize,
            ) {
                let part = StateBlock::state_dot::<_, _, _, m![W16], m![R], m![Dv % 4], m![Dk % 64]>(
                    device, &state, &query,
                );
                drop((state, query));
                let sums: Vals<X, K, R, bf16> =
                    AxisSum::sum_neighbors::<1, _, _, _, _, _>(device, &part);
                type First<X, K, R> =
                    Dm<X, K, bf16, m![K % (K / 2), Dv / 4, 1 # 2], m![W16, R, Dv % 4]>;
                let sums: First<X, K, R> = view::relabel(sums);
                let rows: Dm<X, K, bf16, m![K % (K / 2), W16, R, 1 # 2], m![Dv]> =
                    Exchange::<m![1], m![Dv / 4], m![W16, R], m![Dv % 4], m![Dv % 4 # 16], 2>::run(
                        device, &sums,
                    );
                let out = view::relabel::<HbmTensorViewMut<_, X, m![Lots, W16, K, R, Dv]>, _>(
                    out.view_mut(),
                );
                put(
                    device,
                    rows.view(),
                    view::tile::<m![Lots], 1, m![Lots = 1 #{!} Lots, W16, K, R, Dv], _>(out, lot),
                );
            }
        }

        /// Clusters and slices of the rows before a window's, by the features of the cache.
        type OfKeys<K> = m![K / (K / 2)];
        type KeysBefore<K> = m![K % (K / 2), Pair2, W16, 1 # 2];
        type OfValues<K> = m![K / (K / 2)];
        type ValuesBefore<K> = m![K % (K / 2), W16 % 8, W16 / 8, 1 # 4];

        /// Rows of requests over pooled states.
        pub struct PooledLots;

        impl PooledLots {
            /// Row `lot` of a table of [`Slots`].
            fn lot_at<X: M + 'static>(
                of: &HbmTensor<i32, X, m![Lots, W16]>,
                lot: usize,
            ) -> view::Alias<'_, HbmTensor<i32, X, m![W16]>> {
                view::alias_tile::<m![Lots], 1, m![W16], m![W16], _, _, _>(of, lot)
            }

            /// The filters of the queries and keys.
            pub fn keys_of<X: M + 'static, K: AxisName>(
                filters: &Filters<X, K>,
            ) -> view::Alias<'_, HbmTensor<bf16, X, m![Pair2, Tap, K, Dk]>> {
                view::alias_tile::<m![Part], 2, m![Tap, K, Dk], m![Pair2, Tap, K, Dk], _, _, _>(
                    filters, 0,
                )
            }

            /// The filters of the values, whose heads lie by the first half of the key heads and then the
            /// other.
            pub fn values_of<X: M + 'static, K: AxisName, R: AxisName>(
                filters: &Filters<X, K>,
            ) -> view::Alias<'_, HbmTensor<bf16, X, m![(K, R) / 8, Tap, (K, R) % 8, Dv]>>
            {
                type ByHead<K, R> = m![(K, R) / 8, Tap, (K, R) % 8, Dv];
                type OfPart<K> = m![Tap, { Heads<K> }];
                view::alias_tile::<m![Part], 2, OfPart<K>, ByHead<K, R>, _, _, _>(filters, 2)
            }

            fn lot_of<X: M + 'static, E0: Cells, E: Cells>(
                rows: &HbmTensor<bf16, X, E0>,
                lot: usize,
            ) -> HbmTensorView<'_, bf16, X, m![Lots = 1 # Lots, W16, { E }]> {
                let rows =
                    view::relabel::<HbmTensorView<_, X, m![Lots, W16, { E }]>, _>(rows.view());
                view::tile::<m![Lots], 1, m![Lots = 1 # Lots, W16, { E }], _>(rows, lot)
            }

            /// Normalizes what 64 rows a chunk read, and gates it by `z`, a head a slice. The next chunk
            /// lands while one finishes.
            pub fn gate<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                live: usize,
                rows: &mut ValuesHbm<X, K, R>,
                z: &ValuesHbm<X, K, R>,
                gain: &HbmTensor<bf16, X, m![Dv]>,
            ) {
                type C = m![Chunk64 % 16 / 8];
                type S<K, R> = m![Chunk64 % 8, K, R, 1 # 2];
                type Waves = m![Chunk64 / 16];
                type Of<K, R, E> = m![Chunks16, Chunk64, K, R, { E }];
                type At<K, R, E> = m![Chunks16 = 1 # 16, Chunk64, K, R, { E }];
                type Part<X, K, R, D, E> = DmTensor<D, X, C, S<K, R>, m![{ Waves }, { E }]>;
                type Gain<X, S> = DmTensor<bf16, X, m![2], S, m![Dv]>;
                /// The outputs were not scaled by `1 / sqrt(128)`.
                const UNSCALED: usize =
                    (f32::from_bits(EPSILON as u32) * Dk::SIZE as f32).to_bits() as usize;
                let gain: Gain<X, m![1 # 256]> = dma(device, gain);
                let gain: Gain<X, m![8, 16, 1 # 2]> = dma(device, &gain);
                let gain: DmTensor<bf16, X, C, S<K, R>, m![Dv]> = view::relabel(gain);
                let gain: VrfTensor<f32, X, C, S<K, R>, m![Dv]> = hold(device, &gain);
                let load = |device: &mut Device,
                            rows: &ValuesHbm<X, K, R>,
                            at: usize|
                 -> Part<X, K, R, bf16, m![Dv]> {
                    let rows =
                        view::relabel::<HbmTensorView<_, X, Of<K, R, m![Dv]>>, _>(rows.view());
                    dma(
                        device,
                        view::tile::<m![Chunks16], 1, At<K, R, m![Dv]>, _>(rows, at),
                    )
                };
                let norm = |device: &mut Device, part: &Part<X, K, R, bf16, m![Dv]>| {
                    let squares = Moments::square_run(device, part);
                    Moments::inv_loaded::<m![Dv], UNSCALED, _, _, _, _>(device, &squares)
                };
                let last = FannedPass::passes::<64>(live, Rows::SIZE) - 1;
                let mut landed = (load(device, rows, 0), load(device, z, 0));
                for chunk in 0..last.min(Chunks16::SIZE - 1) {
                    let (part, open) = landed;
                    let inverse = norm(device, &part);
                    landed = (load(device, rows, chunk + 1), load(device, z, chunk + 1));
                    let gated: Part<X, K, R, bf16, m![Dv]> =
                        GatedDelta::gated_norm::<true, _, _, _, _, _, _, _, _, _>(
                            device, &part, &open, &inverse, &gain,
                        );
                    PooledLots::store_chunk(device, &gated, rows, chunk);
                }
                let (part, open) = landed;
                let inverse = norm(device, &part);
                let gated: Part<X, K, R, bf16, m![Dv]> =
                    GatedDelta::gated_norm::<true, _, _, _, _, _, _, _, _, _>(
                        device, &part, &open, &inverse, &gain,
                    );
                PooledLots::store_chunk(device, &gated, rows, last);
            }

            /// Stores the rows of a chunk of 64.
            fn store_chunk<X: M + 'static, K: AxisName, R: AxisName, C: M, S: M, E: M>(
                device: &mut Device,
                part: &DmTensor<bf16, X, C, S, E>,
                rows: &mut ValuesHbm<X, K, R>,
                chunk: usize,
            ) {
                let place = view::relabel::<
                    HbmTensorViewMut<_, X, m![Chunks16, Chunk64, K, R, Dv]>,
                    _,
                >(rows.view_mut());
                let place =
                    view::tile::<m![Chunks16], 1, m![Chunks16 = 1 #{!} 16, Chunk64, K, R, Dv], _>(
                        place, chunk,
                    );
                put(device, part.view(), place);
            }
        }
    }

    pub mod prompt {
        //! Prompt rows in waves of up to 512: sixteen lots of 32 rows whose updates are solved in one pass.

        use crate::primitives::contract::LaneMode;
        use crate::primitives::contramap::SwitchConfig;
        use crate::primitives::order::Lanes as _;
        use crate::tensor::hbm;
        use crate::tensor::layout::Cells;
        use crate::tensor::prelude::*;
        use crate::tensor::scalar::Float;
        use crate::tensor::view;

        use super::super::super::arithmetic::Pointwise;
        use super::super::super::axis::AxisSum;
        use super::super::super::causal::Causal;
        use super::super::super::moments::Moments;
        use super::super::super::recurrent::map::{
            Cl, Dk, Dv, Exchange, Filters, Pair2, Past, Spread, StateRow, StateSl as Burst, Tap,
        };
        use super::super::super::recurrent::{
            ByColumns, ByRows, Reads as StateReads, StateBlock, Writes as StateWrites,
        };
        use super::super::super::transpose::Transpose;
        use super::super::super::weighted::WeightedSum;
        use super::super::attend::places::{Eight, One, Rows};
        use super::super::moe::blocks::BlockExperts;
        use super::lots::PooledLots;
        use super::{GatesHbm, KeysHbm, Mask9, Masks, States, T, U, ValuesHbm};
        use crate::functional::normalization::EPSILON;
        use crate::primitives::contramap::Fill;
        use crate::primitives::contramap::moves::{dma, fill, hold, put, switch_hold};
        use crate::primitives::order::{Packets, Turned};
        use crate::primitives::{Contract, Map, Transport, contract, contramap, map};

        axes![
            Lot16 = 16,
            Wave2 = 2,
            Blk4 = 4,
            Blk64 = 64,
            Blk128 = 128,
            RowT = 8,
            Row11 = 11,
            // The rows before a short prompt, then its own.
            Seen6 = 6,
            Tq = 32,
            Mt = 32,
            Pad8 = 8,
            Chunk32 = 32,
        ];

        type GdnCl<K> = Cl<K>;
        type LotHead<K> = m![K % (K / 2), Lot16];
        type Sl<K, S> = m![{ LotHead<K> }, { S }];
        type Dm<X, K, D, S, E> = DmTensor<D, X, GdnCl<K>, Sl<K, S>, E>;
        type Vrf<X, K, S, E> = VrfTensor<f32, X, GdnCl<K>, Sl<K, S>, E>;
        type RowSl = m![T / 8];
        type Square<X, K, R, D> = Dm<X, K, D, RowSl, m![R, T % 8, U]>;
        type SquareVrf<X, K, R> = Vrf<X, K, RowSl, m![R, T % 8, U]>;
        type MaskVrf<X, K> = Vrf<X, K, RowSl, m![T % 8, U]>;
        type RowVrf<X, K, R> = Vrf<X, K, RowSl, m![R, T % 8]>;
        type RowsTrf<X, K, E> = TrfTensor<bf16, X, GdnCl<K>, Sl<K, RowSl>, m![T % 8], E>;
        type AllRows<X, K, R, S> = Dm<X, K, f32, S, m![R, U]>;

        type QkWaves<X, K, N> = HbmTensor<bf16, X, m![Wave2, Lot16, Blk4, N, Pair2, K, Dk]>;
        type VWaves<X, K, R, N> = HbmTensor<bf16, X, m![Wave2, Lot16, Blk4, N, K, R, Dv]>;
        type WaveGatesHbm<X, K, R> = HbmTensor<f32, X, m![Wave2, Lot16, U, K, R]>;
        type WaveMaskHbm<X> = HbmTensor<f32, X, m![Wave2, Lot16, U, Eight]>;

        type LoopHead<K, R> = m![K % (K / 2), R];
        type StateSl<K, R> = m![{ LoopHead<K, R> }, Dv / 16, Dk / 8 % 4];
        type TokenSl<K, R> = m![{ LoopHead<K, R> }, Dv / 16, T / 8];
        type StateBurstDm<X, K, R> =
            DmTensor<bf16, X, GdnCl<K>, Burst<K>, m![One, R, Dv % 4, Dk % 64]>;
        type StateMidB<X, K, R> = DmTensor<
            bf16,
            X,
            GdnCl<K>,
            m![{ LoopHead<K, R> }, Dv / 8, Dk / 64],
            m![Dk / 32 % 2, Dv % 8, Dk % 32],
        >;
        type StateRows = m![Dv % 16 / 8, Dk / 32, Dv % 8];
        type StateB<X, K, R> =
            DmTensor<bf16, X, GdnCl<K>, StateSl<K, R>, m![{ StateRows }, Dk % 8]>;
        type StateF<X, K, R> = DmTensor<f32, X, GdnCl<K>, StateSl<K, R>, m![{ StateRows }, Dk % 8]>;

        type Queries<X, K, R> = DmTensor<
            bf16,
            X,
            GdnCl<K>,
            m![{ LoopHead<K, R> }, Dk / 32 % 2, T / 8, Dk / 8 % 4],
            m![Pair2, Lot16, Dk / 64, T % 8, Dk % 8],
        >;
        type Keys<X, K, R> = DmTensor<
            bf16,
            X,
            GdnCl<K>,
            m![{ LoopHead<K, R> }, Dk / 8 % 4, T / 4 % 2, T / 8],
            m![Lot16, Dk / 32, Dk % 8, T % 4],
        >;
        type Reads<X, K, R> = DmTensor<
            bf16,
            X,
            GdnCl<K>,
            TokenSl<K, R>,
            m![Pair2, Lot16, Dv % 16 / 8, Dv % 8, T % 8],
        >;
        type Decays<X, K, R> = DmTensor<f32, X, GdnCl<K>, StateSl<K, R>, m![Lot16, 1 # 8]>;
        type QueryRows<X, K, R> =
            Dm<X, K, bf16, RowSl, m![R, Dk / 64, Dk / 32 % 2, Dk / 8 % 4, T % 8, Dk % 8]>;
        type Window<X, K, E> = Dm<X, K, bf16, m![Blk4], m![Row11, { E }]>;
        type Units<X, K> = Dm<X, K, bf16, RowSl, m![T % 8, Dk]>;
        type KeyColumns<X, K> = Dm<X, K, bf16, m![Dk / 32], m![Dk % 32, U]>;
        type ValueColumns<X, K, R> = Dm<X, K, bf16, m![Dv / 32], m![R, Dv % 32, U]>;

        struct Tables<X: M + 'static, K: AxisName, R: AxisName> {
            lower: Dm<X, K, bf16, RowSl, m![Tq, U]>,
            rows: Dm<X, K, bf16, RowSl, m![Mask9, T % 8, U]>,
            qk_taps: Dm<X, K, bf16, m![Blk4], m![Tap, Pair2, Dk]>,
            v_taps: Dm<X, K, bf16, m![Blk4], m![Tap, R, Dv]>,
        }

        impl<X: M + 'static, K: AxisName, R: AxisName> Tables<X, K, R> {
            fn land(device: &mut Device, masks: &Masks<X>, filters: &Filters<X, K>) -> Self {
                type Lower<X> = DmTensor<bf16, X, m![2], m![4, Tq / 2, 4], m![Tq % 2, U]>;
                type LowerCut<X, K> =
                    DmTensor<bf16, X, GdnCl<K>, m![K % (K / 2), Tq / 2, T / 8], m![Tq % 2, U]>;
                type Masks<X> = DmTensor<bf16, X, m![2], m![8, T % 8, T / 8], m![Mask9, U]>;
                type MasksCut<X, K> = DmTensor<
                    bf16,
                    X,
                    GdnCl<K>,
                    m![K % (K / 2), Lot16 / 8, T % 8, T / 8],
                    m![Mask9, U],
                >;
                type QkIn<X, K> = DmTensor<
                    bf16,
                    X,
                    GdnCl<K>,
                    m![K % (K / 2), Tap, Pair2, Dk / 64, 4],
                    m![Dk % 64],
                >;
                type QkCut<X, K> = DmTensor<
                    bf16,
                    X,
                    GdnCl<K>,
                    m![K % (K / 2), Tap, Pair2, Dk / 64, Blk4],
                    m![Dk % 64],
                >;
                type VIn<X, K, R> =
                    DmTensor<bf16, X, GdnCl<K>, m![K % (K / 2), Tap, R, Dv / 64, 4], m![Dv % 64]>;
                type VCut<X, K, R> = DmTensor<
                    bf16,
                    X,
                    GdnCl<K>,
                    m![K % (K / 2), Tap, R, Dv / 64, Blk4],
                    m![Dv % 64],
                >;

                let lower: Lower<X> =
                    dma(
                        device,
                        view::relabel::<HbmTensorView<_, X, m![1 # Mask9, Tq, U]>, _>(
                            view::tile::<m![Mask9], 1, m![1 # Mask9, T, U], _>(masks.view(), 0),
                        ),
                    );
                let rows: Masks<X> = dma(device, masks);
                let qk: QkIn<X, K> = dma(device, &*PooledLots::keys_of(filters));
                let v: VIn<X, K, R> = dma(device, &*PooledLots::values_of::<_, _, R>(filters));
                let lower: LowerCut<X, K> = view::relabel(lower);
                let rows: MasksCut<X, K> = view::relabel(rows);
                let qk: QkCut<X, K> = view::relabel(qk);
                let v: VCut<X, K, R> = view::relabel(v);
                Self {
                    lower: contramap::<
                        Dm<X, K, bf16, RowSl, m![Tq, U]>,
                        { Transport::Switch(Tu::Main) },
                        (),
                        _,
                    >(device, &lower),
                    rows: switch_hold(device, &rows),
                    qk_taps: contramap::<
                        Dm<X, K, bf16, m![Blk4], m![Tap, Pair2, Dk]>,
                        { Transport::Switch(Tu::Main) },
                        (),
                        _,
                    >(device, &qk),
                    v_taps: switch_hold(device, &v),
                }
            }

            fn mask(&self, device: &mut Device, at: usize) -> MaskVrf<X, K> {
                hold(
                    device,
                    view::tile::<m![Mask9], 1, m![Mask9 = 1 # Mask9, T % 8, U], _>(
                        self.rows.view(),
                        at,
                    ),
                )
            }

            fn solve(
                &self,
                device: &mut Device,
                l: Square<X, K, R, bf16>,
            ) -> Square<X, K, R, bf16> {
                type SqOrder<R> = ByRows<m![R], m![Mt % 8], m![Mt / 8], m![U], m![T % 8]>;
                let step = self.mask(device, 3);
                let eye = self.mask(device, 2);
                let mut w = map(
                    device,
                    Map::<Square<X, K, R, bf16>>::on(|x| x.mul(&step).add(&eye)),
                    l.view(),
                );
                drop((step, eye));
                let hold_left = |device: &mut Device,
                                 src: &Square<X, K, R, bf16>|
                 -> RowsTrf<X, K, m![R, Mt]> {
                    let src = view::relabel::<
                        DmTensorView<_, X, GdnCl<K>, Sl<K, RowSl>, m![R, T % 8, Mt]>,
                        _,
                    >(src.view());
                    hold(device, src)
                };
                fn as_right<X: M + 'static, K: AxisName, R: AxisName>(
                    src: &Square<X, K, R, bf16>,
                ) -> DmTensorView<'_, bf16, X, GdnCl<K>, Sl<K, m![Mt / 8]>, m![R, Mt % 8, U]>
                {
                    view::relabel::<
                        DmTensorView<_, X, GdnCl<K>, Sl<K, m![Mt / 8]>, m![R, Mt % 8, U]>,
                        _,
                    >(src.view())
                }
                #[unroll]
                for at in 0..2 {
                    let step = self.mask(device, 4 + at);
                    let held: SquareVrf<X, K, R> = hold(device, &w);
                    let left = hold_left(device, &l);
                    w = contract(
                        device,
                        Contract::<
                            Square<X, K, R, bf16>,
                            { Transport::Switch(Tu::Main) },
                            SqOrder<R>,
                        >::then(LaneMode::Sequential, |x| {
                            x.plain().fours().mul(&step).add(&held).eights()
                        }),
                        (
                            (
                                as_right(&w),
                                SwitchConfig::Broadcast1 {
                                    slice1: 4,
                                    slice0: 1,
                                },
                            ),
                            &left,
                            (),
                        ),
                    );
                }
                #[unroll]
                for at in 0..3 {
                    let step = self.mask(device, 6 + at);
                    let held: SquareVrf<X, K, R> = hold(device, &w);
                    let left = hold_left(device, &w);
                    let y = contract(
                        device,
                        Contract::<
                            Square<X, K, R, bf16>,
                            { Transport::Switch(Tu::Main) },
                            SqOrder<R>,
                        >::then(LaneMode::Sequential, |x| {
                            x.plain().fours().mul(&step).eights()
                        }),
                        (
                            (
                                as_right(&l),
                                SwitchConfig::Broadcast1 {
                                    slice1: 4,
                                    slice0: 1,
                                },
                            ),
                            &left,
                            (),
                        ),
                    );
                    drop(left);
                    let left = hold_left(device, &y);
                    w = contract(
                        device,
                        Contract::<
                            Square<X, K, R, bf16>,
                            { Transport::Switch(Tu::Main) },
                            SqOrder<R>,
                        >::then(LaneMode::Sequential, |x| {
                            x.plain().fours().add(&held).eights()
                        }),
                        (
                            (
                                as_right(&w),
                                SwitchConfig::Broadcast1 {
                                    slice1: 4,
                                    slice0: 1,
                                },
                            ),
                            &left,
                            (),
                        ),
                    );
                }
                w
            }

            fn normalized(
                &self,
                device: &mut Device,
                window: Window<X, K, m![Pair2, Dk]>,
            ) -> (Units<X, K>, Units<X, K>) {
                type Lead = m![RowT, Pair2];
                let act = PooledPrompt::convolve(device, window, &self.qk_taps);
                let act: Dm<X, K, bf16, m![Blk4], Pair<Lead, Symbol<Dk>>> = view::relabel(act);
                let squares = Moments::square_run(device, &act);
                let inverse = Moments::inv_loaded::<m![1], EPSILON, _, _, _, _>(device, &squares);
                let unit: Dm<X, K, bf16, m![Blk4], m![Pair2, RowT, Dk]> = PooledPrompt::scale::<
                    _,
                    _,
                    m![Pair2, RowT, Dk / 8],
                    m![Dk % 8],
                    _,
                    _,
                    _,
                    _,
                    _,
                >(
                    device, &act, &inverse
                );
                let unit: Dm<X, K, bf16, RowSl, m![Pair2, T % 8, Dk]> = view::relabel(unit);
                let half = |device: &mut Device, part: usize| -> Units<X, K> {
                    let tile = view::tile::<m![Pair2], 1, m![Pair2 = 1 # Pair2, T % 8, Dk], _>(
                        unit.view(),
                        part,
                    );
                    contramap::<Units<X, K>, { Transport::Direct(Tu::Sub) }, (), _>(device, tile)
                };
                (half(device, 0), half(device, 1))
            }

            fn value_columns(
                &self,
                device: &mut Device,
                window: Window<X, K, m![R, Dv]>,
            ) -> ValueColumns<X, K, R> {
                let act = PooledPrompt::convolve(device, window, &self.v_taps);
                let act: Dm<X, K, bf16, RowSl, m![T % 8, R, Dv]> = view::relabel(act);
                let columns: Dm<X, K, bf16, m![Dv / 32], m![R, T / 8, T % 8, Dv % 32]> =
                    Exchange::<
                        m![R, T % 8, Dv % 32 / 16],
                        m![T / 8],
                        m![Dv / 32],
                        m![Dv % 16],
                        m![Dv % 16],
                        1,
                    >::run(device, &act);
                let mut out = ValueColumns::<X, K, R>::new();
                #[unroll]
                for rep in 0..R::SIZE {
                    let tile = view::tile::<m![R], 1, m![R = 1 # R, T / 8, T % 8, Dv % 32], _>(
                        columns.view(),
                        rep,
                    );
                    let flat: Dm<X, K, bf16, m![Dv / 32], m![U, Dv % 32]> =
                        view::relabel(contramap::<
                            Dm<X, K, bf16, m![Dv / 32], m![T / 8, T % 8, Dv % 32]>,
                            { Transport::Direct(Tu::Sub) },
                            (),
                            _,
                        >(device, tile));
                    let t: Dm<X, K, bf16, m![Dv / 32], m![Dv % 32, U]> =
                        Transpose::transpose2d(device, &flat);
                    fill(
                        device,
                        t.view(),
                        view::tile::<m![R], 1, m![R = 1 #{!} R, Dv % 32, U], _>(
                            out.view_mut(),
                            rep,
                        ),
                    );
                }
                out
            }
        }

        struct Prompt<'a, X: M + 'static, K: AxisName, R: AxisName> {
            qk: view::Alias<'a, QkWaves<X, K, RowT>>,
            v: view::Alias<'a, VWaves<X, K, R, RowT>>,
            qk_before: QkWaves<X, K, Past>,
            v_before: VWaves<X, K, R, Past>,
            beta: view::Alias<'a, WaveGatesHbm<X, K, R>>,
            decay: view::Alias<'a, WaveGatesHbm<X, K, R>>,
            live_mask: view::Alias<'a, WaveMaskHbm<X>>,
        }

        struct Operands<X: M + 'static, K: AxisName, R: AxisName> {
            queries: Queries<X, K, R>,
            bias: Reads<X, K, R>,
            keys: Keys<X, K, R>,
            decays: Decays<X, K, R>,
            scores: Square<X, K, R, bf16>,
        }

        struct Between<X: M + 'static, K: AxisName, R: AxisName> {
            total: Dm<X, K, f32, RowSl, m![R, 1 # 8]>,
            growth: Dm<X, K, f32, RowSl, m![R, T % 8]>,
            tail: AllRows<X, K, R, RowSl>,
            strict: Square<X, K, R, f32>,
            lower: Square<X, K, R, f32>,
        }

        impl<X: M + 'static, K: AxisName, R: AxisName> Between<X, K, R> {
            fn of(
                device: &mut Device,
                tables: &Tables<X, K, R>,
                logs: AllRows<X, K, R, RowSl>,
            ) -> Self {
                type Total<X, K, R> = Dm<X, K, f32, RowSl, m![R, 1 # 8]>;
                type OwnRows<X, K, R> = Dm<X, K, f32, RowSl, m![R, T % 8]>;
                type OfRows<R> = m![R, T % 8, U / 8];
                let held: Vrf<X, K, RowSl, m![Tq, U]> = hold(device, &tables.lower);
                let sums =
                    WeightedSum::sum_within::<m![R], m![Tq], U, _, _, _>(device, &logs, &held);
                drop(held);
                let sums: AllRows<X, K, R, RowSl> = view::relabel(sums);
                let open = tables.mask(device, 0);
                let own_sums =
                    WeightedSum::sum_within::<m![R], m![T % 8], U, _, _, _>(device, &logs, &open);
                let growth: OwnRows<X, K, R> = Pointwise::exp(device, &own_sums);
                let sum =
                    AxisSum::within::<{ ReduceOp::Sum }, U, _, _, _, _, _, _>(device, logs.view());
                let total: Total<X, K, R> = Pointwise::exp(device, &sum);
                let last: Vrf<X, K, RowSl, m![R, 1 # 8]> = hold(device, &sum);
                let tail = map(
                    device,
                    Map::<AllRows<X, K, R, RowSl>>::on(|x| x.rsub(&last).exp()),
                    sums.view(),
                );
                let held_sums: RowVrf<X, K, R> = hold(device, &own_sums);
                let relative = |device: &mut Device, kept: MaskVrf<X, K>| {
                    map(
                        device,
                        Map::<Square<X, K, R, f32>, Packets<OfRows<R>, m![U % 8]>>::on(|x| {
                            x.fours()
                                .rsub(&held_sums)
                                .mul(&open)
                                .exp()
                                .mul1(&kept)
                                .eights()
                        }),
                        sums.view(),
                    )
                };
                let kept = tables.mask(device, 1);
                let strict = relative(device, kept);
                let kept = tables.mask(device, 0);
                let lower = relative(device, kept);
                Self {
                    total,
                    growth,
                    tail,
                    strict,
                    lower,
                }
            }
        }

        impl<X: M + 'static, K: AxisName, R: AxisName> Prompt<'_, X, K, R> {
            fn prepare(
                &self,
                device: &mut Device,
                tables: &Tables<X, K, R>,
                wave: usize,
            ) -> Operands<X, K, R> {
                type Half<X, K, S> = Dm<X, K, bf16, m![T / 8], S>;
                type SquareTime<R> = m![R, T % 8, U / 8];
                let mask_own = PooledPrompt::load_mask(device, &self.live_mask, wave);
                let (beta_own, beta) = PooledPrompt::gates(device, &self.beta, &mask_own, wave);
                let mut qk = Window::<X, K, m![Pair2, Dk]>::new();
                let mut v = Window::<X, K, m![R, Dv]>::new();
                {
                    fill(
                        device,
                        view::relabel::<
                            HbmTensorView<
                                _,
                                X,
                                m![Wave2 = 1 # Wave2, Lot16, Blk4, Row11 = 3, Pair2, K, Dk],
                            >,
                            _,
                        >(view::tile::<
                            m![Wave2],
                            1,
                            m![Wave2 = 1 # Wave2, Lot16, Blk4, Past, Pair2, K, Dk],
                            _,
                        >(
                            self.qk_before.view(), wave
                        )),
                        view::tile::<m![Row11], 3, m![Row11 = 3 #{!} Row11, Pair2, Dk], _>(
                            qk.view_mut(),
                            0,
                        ),
                    );
                    fill(
                        device,
                        view::relabel::<
                            HbmTensorView<
                                _,
                                X,
                                m![Wave2 = 1 # Wave2, Lot16, Blk4, Row11 = 8, Pair2, K, Dk],
                            >,
                            _,
                        >(view::tile::<
                            m![Wave2],
                            1,
                            m![Wave2 = 1 # Wave2, Lot16, Blk4, RowT, Pair2, K, Dk],
                            _,
                        >(self.qk.view(), wave)),
                        view::tile::<m![Row11], 8, m![Row11 = 8 #{!} Row11, Pair2, Dk], _>(
                            qk.view_mut(),
                            3,
                        ),
                    );
                }
                let (_, logs) = PooledPrompt::gates(device, &self.decay, &mask_own, wave);
                drop(mask_own);
                {
                    fill(
                        device,
                        view::relabel::<
                            HbmTensorView<
                                _,
                                X,
                                m![Wave2 = 1 # Wave2, Lot16, Blk4, Row11 = 3, K, R, Dv],
                            >,
                            _,
                        >(view::tile::<
                            m![Wave2],
                            1,
                            m![Wave2 = 1 # Wave2, Lot16, Blk4, Past, K, R, Dv],
                            _,
                        >(
                            self.v_before.view(), wave
                        )),
                        view::tile::<m![Row11], 3, m![Row11 = 3 #{!} Row11, R, Dv], _>(
                            v.view_mut(),
                            0,
                        ),
                    );
                    fill(
                        device,
                        view::relabel::<
                            HbmTensorView<
                                _,
                                X,
                                m![Wave2 = 1 # Wave2, Lot16, Blk4, Row11 = 8, K, R, Dv],
                            >,
                            _,
                        >(view::tile::<
                            m![Wave2],
                            1,
                            m![Wave2 = 1 # Wave2, Lot16, Blk4, RowT, K, R, Dv],
                            _,
                        >(self.v.view(), wave)),
                        view::tile::<m![Row11], 8, m![Row11 = 8 #{!} Row11, R, Dv], _>(
                            v.view_mut(),
                            3,
                        ),
                    );
                }

                let between = Between::<X, K, R>::of(device, tables, logs);
                let total: Dm<X, K, f32, m![Dk / 8 % 4], m![R, 1 # 8]> =
                    view::relabel(between.total);
                let decays: Decays<X, K, R> = dma(device, &total);
                let growth: RowVrf<X, K, R> = hold(device, &between.growth);
                let beta_own: Dm<X, K, f32, RowSl, m![R, T % 8]> = view::relabel(beta_own);
                let beta_own: RowVrf<X, K, R> = hold(device, &beta_own);

                let (q, k) = tables.normalized(device, qk);
                let values = tables.value_columns(device, v);

                let read: QueryRows<X, K, R> = PooledPrompt::scale::<
                    _,
                    _,
                    m![R, Dk / 64, Dk / 32 % 2, Dk / 8 % 4, T % 8],
                    m![Dk % 8],
                    _,
                    _,
                    _,
                    _,
                    _,
                >(device, &q, &growth);
                let mut queries = Queries::<X, K, R>::new();
                fill(
                    device,
                    read.view(),
                    view::tile::<
                        m![Pair2],
                        1,
                        m![Pair2 = 1 #{!} Pair2, Lot16, Dk / 64, T % 8, Dk % 8],
                        _,
                    >(queries.view_mut(), 1),
                );
                drop(read);

                let columns = PooledPrompt::key_columns(device, &k);
                let keys = PooledPrompt::write_keys(device, &columns, between.tail);

                type ScoreOrder = ByRows<m![1], m![Dk % 32], m![Dk / 32], m![U], m![T % 8]>;
                let held: RowsTrf<X, K, m![Dk]> = hold(device, &q);
                let products = contract(
                    device,
                    Contract::<
                        Dm<X, K, f32, RowSl, m![T % 8, U]>,
                        { Transport::Switch(Tu::Main) },
                        ScoreOrder,
                    >::then(LaneMode::Sequential, |x| x.plain()),
                    (
                        (
                            columns.view(),
                            SwitchConfig::Broadcast1 {
                                slice1: 4,
                                slice0: 1,
                            },
                        ),
                        &held,
                        (),
                    ),
                );
                drop(held);
                let held: SquareVrf<X, K, R> = hold(device, &between.lower);
                let scores: Square<X, K, R, bf16> =
                    PooledPrompt::scale::<_, _, SquareTime<R>, m![U % 8], _, _, _, _, _>(
                        device, &products, &held,
                    );
                drop((held, products, q));

                let held: RowsTrf<X, K, m![Dk]> = hold(device, &k);
                let products = contract(
                    device,
                    Contract::<
                        Dm<X, K, f32, RowSl, m![T % 8, U]>,
                        { Transport::Switch(Tu::Main) },
                        ScoreOrder,
                    >::then(LaneMode::Sequential, |x| x.plain()),
                    (
                        (
                            columns.view(),
                            SwitchConfig::Broadcast1 {
                                slice1: 4,
                                slice0: 1,
                            },
                        ),
                        &held,
                        (),
                    ),
                );
                drop((held, columns));
                let held: SquareVrf<X, K, R> = hold(device, &between.strict);
                let system: Square<X, K, R, bf16> =
                    PooledPrompt::negate::<_, _, SquareTime<R>, m![U % 8], _, _, _, _, _, _>(
                        device,
                        &products,
                        (&beta_own, &held),
                    );
                drop((held, products, between.lower, between.strict));

                let pushed: Half<X, K, m![R, T % 8, Dk]> = PooledPrompt::negate::<
                    _,
                    _,
                    m![R, T % 8, Dk / 8],
                    m![Dk % 8],
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                >(
                    device, &k, (&beta_own, &growth)
                );
                drop((k, growth, beta_own));

                let inverse = tables.solve(device, system);
                let inv_mt = view::relabel::<
                    DmTensorView<_, X, GdnCl<K>, Sl<K, RowSl>, m![R, T % 8, Mt]>,
                    _,
                >(inverse.view());
                let held: RowsTrf<X, K, m![R, Mt]> = hold(device, inv_mt);
                let pushed_mt = view::relabel::<
                    DmTensorView<_, X, GdnCl<K>, Sl<K, m![Mt / 8]>, m![R, Mt % 8, Dk]>,
                    _,
                >(pushed.view());
                type PushOrder<R> =
                    ByRows<m![R, Dk / 32], m![Mt % 8], m![Mt / 8], m![Dk % 32], m![T % 8]>;
                let push = contract(
                    device,
                    Contract::<QueryRows<X, K, R>, { Transport::Switch(Tu::Main) }, PushOrder<R>>::then(
                        LaneMode::Sequential,
                        |x| x.plain(),
                    ),
                    (
                        (
                            pushed_mt,
                            SwitchConfig::Broadcast1 {
                                slice1: 4,
                                slice0: 1,
                            },
                        ),
                        &held,
                        (),
                    ),
                );
                drop((held, pushed));
                fill(
                    device,
                    push.view(),
                    view::tile::<
                        m![Pair2],
                        1,
                        m![Pair2 = 1 #{!} Pair2, Lot16, Dk / 64, T % 8, Dk % 8],
                        _,
                    >(queries.view_mut(), 0),
                );
                drop(push);

                let beta: AllRows<X, K, R, m![Dv / 32]> = view::relabel(beta);
                let beta: Vrf<X, K, m![Dv / 32], m![R, U]> = hold(device, &beta);
                let targets: Dm<X, K, bf16, m![Dv / 32], m![R, Dv % 32, U]> =
                    PooledPrompt::scale::<_, _, m![R, Dv % 32, U / 8], m![U % 8], _, _, _, _, _>(
                        device, &values, &beta,
                    );
                drop((beta, values));

                let targets_all: Dm<X, K, bf16, RowSl, m![R, Dv, U]> =
                    Spread::<m![R, Dv % 32, U / 16], m![Dv / 32], m![U % 16], m![U % 16], 1>::run(
                        device, &targets,
                    );
                drop(targets);
                let held: TrfTensor<bf16, X, GdnCl<K>, Sl<K, RowSl>, m![Dv % 8], m![R, Dv / 8, U]> =
                    hold(device, &targets_all);
                drop(targets_all);
                type TargetOrder<R> = ByColumns<m![R, Dv / 8], m![T % 8], m![U], m![Dv % 8]>;
                let targets = contract(
                    device,
                    Contract::<
                        Half<X, K, m![R, Dv, T % 8]>,
                        { Transport::Direct(Tu::Main) },
                        TargetOrder<R>,
                    >::then(LaneMode::Sequential, |x| x.plain()),
                    (inverse.view(), &held, ()),
                );
                drop((held, inverse));

                let mut bias: Reads<X, K, R> =
                    contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, Fill::<0>,
                    );
                fill(
                    device,
                    targets.view(),
                    view::tile::<
                        m![Pair2],
                        1,
                        m![Pair2 = 1 #{!} Pair2, Lot16, Dv % 16 / 8, Dv % 8, T % 8],
                        _,
                    >(bias.view_mut(), 0),
                );
                Operands {
                    queries,
                    bias,
                    keys,
                    decays,
                    scores,
                }
            }
        }

        /// A prompt chunk over a pooled state.
        pub struct PooledPrompt;

        impl PooledPrompt {
            /// Chunked 32-row WY prefill for `prompt_len` consecutive tokens starting at row `decode`.
            #[allow(clippy::too_many_arguments)]
            pub fn run<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                decode: usize,
                prompt_len: usize,
                (keys_all, values_all): (&mut KeysHbm<X, K>, &mut ValuesHbm<X, K, R>),
                (beta_all, decay_all): (&mut GatesHbm<X, K, R>, &mut GatesHbm<X, K, R>),
                tables: (
                    &Filters<X, K>,
                    &Masks<X>,
                    &HbmTensor<f32, X, m![Rows, Eight]>,
                ),
                states: (&mut States<X, K, R>, usize, (usize, usize)),
                out_all: &mut ValuesHbm<X, K, R>,
            ) {
                if decode == 0 {
                    PooledPrompt::clear(
                        device,
                        prompt_len,
                        (keys_all, values_all),
                        (beta_all, decay_all),
                    );
                    let (keys, gates) = ((&*keys_all, &*values_all), (&*beta_all, &*decay_all));
                    PooledPrompt::run_aligned(
                        device, prompt_len, keys, gates, tables, states, out_all,
                    );
                } else {
                    let mut qk = PooledPrompt::copy_keys(device, keys_all, decode, prompt_len);
                    let mut v = PooledPrompt::copy_values(device, values_all, decode, prompt_len);
                    let mut beta = PooledPrompt::copy_gates(device, beta_all, decode, prompt_len);
                    let mut decay = PooledPrompt::copy_gates(device, decay_all, decode, prompt_len);
                    PooledPrompt::clear(
                        device,
                        prompt_len,
                        (&mut qk, &mut v),
                        (&mut beta, &mut decay),
                    );
                    let mut staged_out = ValuesHbm::<X, K, R>::new();
                    let (keys, gates) = ((&qk, &v), (&beta, &decay));
                    PooledPrompt::run_aligned(
                        device,
                        prompt_len,
                        keys,
                        gates,
                        tables,
                        states,
                        &mut staged_out,
                    );
                    PooledPrompt::store_out(device, &staged_out, out_all, decode, prompt_len);
                }
            }

            /// Zeroes the rows past the prompt's of its last block of 32, which the solve reads.
            fn clear<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                len: usize,
                (keys, values): (&mut KeysHbm<X, K>, &mut ValuesHbm<X, K, R>),
                (beta, decay): (&mut GatesHbm<X, K, R>, &mut GatesHbm<X, K, R>),
            ) {
                #[inline]
                fn past<X: M + 'static, D: Float, E: Cells>(
                    device: &mut Device,
                    len: usize,
                    rows: &mut HbmTensor<D, X, m![Rows, { E }]>,
                ) {
                    type Blank<X, D, E> = DmTensor<D, X, m![1 # 2], m![RowT # 256], E>;
                    let zeros: Blank<X, D, E> = contramap::<
                        DmTensor<_, _, _, _, _>,
                        { Transport::Direct(Tu::Sub) },
                        (),
                        _,
                    >(device, Fill::<0>);
                    let whole = len.div_ceil(RowT::SIZE);
                    for at in 0..(RowT::SIZE - len % RowT::SIZE) % RowT::SIZE {
                        put(
                            device,
                            zeros
                                .view()
                                .slice_tile::<m![RowT], 1, m![RowT = 1 # 256]>(0),
                            view::tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, { E }], _>(
                                rows.view_mut(),
                                len + at,
                            ),
                        );
                    }
                    const BLOCKS: usize = T::SIZE / RowT::SIZE;
                    for at in 0..(BLOCKS - whole % BLOCKS) % BLOCKS {
                        let rows = view::relabel::<
                            HbmTensorViewMut<_, X, m![Blk128, RowT, { E }]>,
                            _,
                        >(rows.view_mut());
                        put(
                            device,
                            zeros.view(),
                            view::tile::<m![Blk128], 1, m![Blk128 = 1 #{!} Blk128, RowT, { E }], _>(
                                rows,
                                whole + at,
                            ),
                        );
                    }
                }
                if !len.is_multiple_of(T::SIZE) {
                    past(device, len, keys);
                    past(device, len, values);
                    past(device, len, beta);
                    past(device, len, decay);
                }
            }

            #[allow(clippy::too_many_arguments)]
            fn run_aligned<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                prompt_len: usize,
                (qk, v): (&KeysHbm<X, K>, &ValuesHbm<X, K, R>),
                (beta, decay): (&GatesHbm<X, K, R>, &GatesHbm<X, K, R>),
                (filters, masks, live_mask): (
                    &Filters<X, K>,
                    &Masks<X>,
                    &HbmTensor<f32, X, m![Rows, Eight]>,
                ),
                (states, first, seat): (&mut States<X, K, R>, usize, (usize, usize)),
                out_all: &mut ValuesHbm<X, K, R>,
            ) {
                let (read, write) = (first + seat.0, first + seat.1);
                let blocks = prompt_len.div_ceil(RowT::SIZE).min(Blk128::SIZE);
                let (qk_before, v_before) = PooledPrompt::build_before(
                    device,
                    (qk, v),
                    blocks,
                    prompt_len,
                    states,
                    (read, write),
                );
                let prompt = Prompt {
                    qk: view::alias(qk),
                    v: view::alias(v),
                    qk_before: view::relabel(qk_before),
                    v_before: view::relabel(v_before),
                    beta: view::alias(beta),
                    decay: view::alias(decay),
                    live_mask: view::alias(live_mask),
                };
                let tables = Tables::<X, K, R>::land(device, masks, filters);
                let state = PooledPrompt::load_state(device, &states.matrix[read]);

                let total_lots = prompt_len.div_ceil(T::SIZE).min(32);
                let mut state = state;
                if total_lots <= Lot16::SIZE {
                    let operands = prompt.prepare(device, &tables, 0);
                    state =
                        PooledPrompt::run_lots(device, &operands, total_lots, 0, out_all, state);
                } else {
                    let operands0 = prompt.prepare(device, &tables, 0);
                    state =
                        PooledPrompt::run_lots(device, &operands0, Lot16::SIZE, 0, out_all, state);
                    let operands1 = prompt.prepare(device, &tables, 1);
                    state = PooledPrompt::run_lots(
                        device,
                        &operands1,
                        total_lots - Lot16::SIZE,
                        1,
                        out_all,
                        state,
                    );
                }
                drop((prompt, tables));
                PooledPrompt::store_state(device, states.matrix[write].view_mut(), state);
            }

            fn copy_keys<X: M + 'static, K: AxisName>(
                device: &mut Device,
                src: &KeysHbm<X, K>,
                start: usize,
                len: usize,
            ) -> KeysHbm<X, K> {
                let mut dst = KeysHbm::<X, K>::new();
                let full = (len / 16).min(64);
                for blk in 0..full {
                    let off = blk * 16;
                    let s = view::relabel::<HbmTensorView<_, X, m![Lot16 # Rows, Pair2, K, Dk]>, _>(
                        view::tile::<m![Rows], 16, m![Rows = 16 # Rows, Pair2, K, Dk], _>(
                            src.view(),
                            start + off,
                        ),
                    );
                    let tile: DmTensor<
                        bf16,
                        X,
                        m![K / (K / 2)],
                        m![K % (K / 2), Pair2, Lot16, 1 # 2],
                        m![Dk],
                    > = dma(device, s);
                    let d = view::relabel::<
                        HbmTensorViewMut<_, X, m![Lot16 #{!} Rows, Pair2, K, Dk]>,
                        _,
                    >(view::tile::<
                        m![Rows],
                        16,
                        m![Rows = 16 #{!} Rows, Pair2, K, Dk],
                        _,
                    >(dst.view_mut(), off));
                    put(device, tile.view(), d);
                }
                let tail_off = full * 16;
                for r in 0..(len % 16) {
                    let tile: DmTensor<
                        bf16,
                        X,
                        m![K / (K / 2)],
                        m![[K % (K / 2), Pair2] # 256],
                        m![Dk],
                    > = dma(
                        device,
                        view::tile::<m![Rows], 1, m![Rows = 1 # Rows, Pair2, K, Dk], _>(
                            src.view(),
                            start + tail_off + r,
                        ),
                    );
                    put(
                        device,
                        tile.view(),
                        view::tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, Pair2, K, Dk], _>(
                            dst.view_mut(),
                            tail_off + r,
                        ),
                    );
                }
                dst
            }

            fn copy_values<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                src: &ValuesHbm<X, K, R>,
                start: usize,
                len: usize,
            ) -> ValuesHbm<X, K, R> {
                let mut dst = ValuesHbm::<X, K, R>::new();
                let full = (len / 16).min(64);
                for blk in 0..full {
                    let off = blk * 16;
                    let s = view::relabel::<HbmTensorView<_, X, m![Lot16 # Rows, K, R, Dv]>, _>(
                        view::tile::<m![Rows], 16, m![Rows = 16 # Rows, K, R, Dv], _>(
                            src.view(),
                            start + off,
                        ),
                    );
                    let tile: DmTensor<
                        bf16,
                        X,
                        m![K / (K / 2)],
                        m![K % (K / 2), R, Lot16, 1 # 2],
                        m![Dv],
                    > = dma(device, s);
                    let d = view::relabel::<HbmTensorViewMut<_, X, m![Lot16 #{!} Rows, K, R, Dv]>, _>(
                        view::tile::<m![Rows], 16, m![Rows = 16 #{!} Rows, K, R, Dv], _>(
                            dst.view_mut(),
                            off,
                        ),
                    );
                    put(device, tile.view(), d);
                }
                let tail_off = full * 16;
                for r in 0..(len % 16) {
                    let tile: DmTensor<
                        bf16,
                        X,
                        m![K / (K / 2)],
                        m![[K % (K / 2), R] # 256],
                        m![Dv],
                    > = dma(
                        device,
                        view::tile::<m![Rows], 1, m![Rows = 1 # Rows, K, R, Dv], _>(
                            src.view(),
                            start + tail_off + r,
                        ),
                    );
                    put(
                        device,
                        tile.view(),
                        view::tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, K, R, Dv], _>(
                            dst.view_mut(),
                            tail_off + r,
                        ),
                    );
                }
                dst
            }

            fn copy_gates<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                src: &GatesHbm<X, K, R>,
                start: usize,
                len: usize,
            ) -> GatesHbm<X, K, R> {
                let mut dst = GatesHbm::<X, K, R>::new();
                let full = (len / 16).min(64);
                for blk in 0..full {
                    let off = blk * 16;
                    let s = view::relabel::<HbmTensorView<_, X, m![Lot16 # Rows, K, R]>, _>(
                        view::tile::<m![Rows], 16, m![Rows = 16 # Rows, K, R], _>(
                            src.view(),
                            start + off,
                        ),
                    );
                    let tile: DmTensor<
                        f32,
                        X,
                        m![K / (K / 2)],
                        m![K % (K / 2), Lot16, 1 # 4],
                        m![R],
                    > = dma(device, s);
                    let d = view::relabel::<HbmTensorViewMut<_, X, m![Lot16 #{!} Rows, K, R]>, _>(
                        view::tile::<m![Rows], 16, m![Rows = 16 #{!} Rows, K, R], _>(
                            dst.view_mut(),
                            off,
                        ),
                    );
                    put(device, tile.view(), d);
                }
                let tail_off = full * 16;
                for r in 0..(len % 16) {
                    let tile: DmTensor<f32, X, m![K / (K / 2)], m![K % (K / 2) # 256], m![R]> = dma(
                        device,
                        view::tile::<m![Rows], 1, m![Rows = 1 # Rows, K, R], _>(
                            src.view(),
                            start + tail_off + r,
                        ),
                    );
                    put(
                        device,
                        tile.view(),
                        view::tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, K, R], _>(
                            dst.view_mut(),
                            tail_off + r,
                        ),
                    );
                }
                dst
            }

            fn store_out<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                src: &ValuesHbm<X, K, R>,
                dst: &mut ValuesHbm<X, K, R>,
                start: usize,
                len: usize,
            ) {
                let full = (len / 16).min(64);
                for blk in 0..full {
                    let off = blk * 16;
                    let s = view::relabel::<HbmTensorView<_, X, m![Lot16 # Rows, K, R, Dv]>, _>(
                        view::tile::<m![Rows], 16, m![Rows = 16 # Rows, K, R, Dv], _>(
                            src.view(),
                            off,
                        ),
                    );
                    let tile: DmTensor<
                        bf16,
                        X,
                        m![K / (K / 2)],
                        m![K % (K / 2), R, Lot16, 1 # 2],
                        m![Dv],
                    > = dma(device, s);
                    let d = view::relabel::<HbmTensorViewMut<_, X, m![Lot16 #{!} Rows, K, R, Dv]>, _>(
                        view::tile::<m![Rows], 16, m![Rows = 16 #{!} Rows, K, R, Dv], _>(
                            dst.view_mut(),
                            start + off,
                        ),
                    );
                    put(device, tile.view(), d);
                }
                let tail_off = full * 16;
                for r in 0..(len % 16) {
                    let tile: DmTensor<
                        bf16,
                        X,
                        m![K / (K / 2)],
                        m![[K % (K / 2), R] # 256],
                        m![Dv],
                    > = dma(
                        device,
                        view::tile::<m![Rows], 1, m![Rows = 1 # Rows, K, R, Dv], _>(
                            src.view(),
                            tail_off + r,
                        ),
                    );
                    put(
                        device,
                        tile.view(),
                        view::tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, K, R, Dv], _>(
                            dst.view_mut(),
                            start + tail_off + r,
                        ),
                    );
                }
            }

            /// Builds the 3-row lag history for every 8-row block and saves the prompt's final 3 rows.
            fn build_before<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                (qk, v): (&KeysHbm<X, K>, &ValuesHbm<X, K, R>),
                blocks: usize,
                prompt_len: usize,
                states: &mut States<X, K, R>,
                (read, write): (usize, usize),
            ) -> (
                HbmTensor<bf16, X, m![Blk128, Past, Pair2, K, Dk]>,
                HbmTensor<bf16, X, m![Blk128, Past, K, R, Dv]>,
            ) {
                type QkPastDm<X, K> = DmTensor<
                    bf16,
                    X,
                    m![K / (K / 2)],
                    m![[K % (K / 2), Pair2] # 256],
                    m![Past, Dk],
                >;
                type VPastDm<X, K, R> =
                    DmTensor<bf16, X, m![K / (K / 2)], m![K % (K / 2) # 256], m![Past, R, Dv]>;
                let qk_first: QkPastDm<X, K> = dma(device, &states.keys[read]);
                let v_first: VPastDm<X, K, R> = dma(device, &states.values[read]);
                let mut qk_before = hbm::<bf16, X, m![Blk128, Past, Pair2, K, Dk]>();
                let mut v_before = hbm::<bf16, X, m![Blk128, Past, K, R, Dv]>();
                let qk_f: DmTensor<
                    bf16,
                    X,
                    m![K / (K / 2)],
                    m![[K % (K / 2), Pair2] # 256],
                    m![Past, Dk],
                > = view::relabel(qk_first);
                let v_f: DmTensor<
                    bf16,
                    X,
                    m![K / (K / 2)],
                    m![K % (K / 2) # 256],
                    m![Past, R, Dv],
                > = view::relabel(v_first);
                put(
                    device,
                    qk_f.view(),
                    view::tile::<m![Blk128], 1, m![Blk128 = 1 #{!} Blk128, Past, Pair2, K, Dk], _>(
                        qk_before.view_mut(),
                        0,
                    ),
                );
                put(
                    device,
                    v_f.view(),
                    view::tile::<m![Blk128], 1, m![Blk128 = 1 #{!} Blk128, Past, K, R, Dv], _>(
                        v_before.view_mut(),
                        0,
                    ),
                );

                let copy_lag64 =
                    |device: &mut Device,
                     src_at: usize,
                     dst_at: usize,
                     qk_before: &mut HbmTensor<bf16, X, m![Blk128, Past, Pair2, K, Dk]>,
                     v_before: &mut HbmTensor<bf16, X, m![Blk128, Past, K, R, Dv]>| {
                        let (qk_src, v_src) = (
                            view::relabel::<
                                HbmTensorView<_, X, m![Blk64 # Blk128, Past # RowT, Pair2, K, Dk]>,
                                _,
                            >(view::tile::<
                                m![RowT],
                                3,
                                m![Blk128 = 64 # Blk128, RowT = 3 # RowT, Pair2, K, Dk],
                                _,
                            >(
                                view::tile::<m![Blk128], 64, m![Blk128 = 64 # Blk128, RowT, Pair2, K, Dk], _>(
                                    view::relabel::<HbmTensorView<_, X, m![Blk128, RowT, Pair2, K, Dk]>, _>(
                                        qk.view(),
                                    ),
                                    src_at,
                                ),
                                5,
                            )),
                            view::relabel::<
                                HbmTensorView<_, X, m![Blk64 # Blk128, Past # RowT, K, R, Dv]>,
                                _,
                            >(view::tile::<
                                m![RowT],
                                3,
                                m![Blk128 = 64 # Blk128, RowT = 3 # RowT, K, R, Dv],
                                _,
                            >(
                                view::tile::<m![Blk128], 64, m![Blk128 = 64 # Blk128, RowT, K, R, Dv], _>(
                                    view::relabel::<HbmTensorView<_, X, m![Blk128, RowT, K, R, Dv]>, _>(
                                        v.view(),
                                    ),
                                    src_at,
                                ),
                                5,
                            )),
                        );
                        let qk_t: DmTensor<
                            bf16,
                            X,
                            m![K / (K / 2)],
                            m![K % (K / 2), Blk64],
                            m![Past, Pair2, Dk],
                        > = dma(device, qk_src);
                        let v_t: DmTensor<
                            bf16,
                            X,
                            m![K / (K / 2)],
                            m![K % (K / 2), Blk64],
                            m![Past, R, Dv],
                        > = dma(device, v_src);
                        {
                            put(
                                device,
                                qk_t.view(),
                                view::relabel::<
                                    HbmTensorViewMut<_, X, m![Blk64 #{!} Blk128, Past, Pair2, K, Dk]>,
                                    _,
                                >(view::tile::<
                                    m![Blk128],
                                    64,
                                    m![Blk128 = 64 #{!} Blk128, Past, Pair2, K, Dk],
                                    _,
                                >(
                                    qk_before.view_mut(), dst_at
                                )),
                            );
                            put(
                                device,
                                v_t.view(),
                                view::relabel::<
                                    HbmTensorViewMut<_, X, m![Blk64 #{!} Blk128, Past, K, R, Dv]>,
                                    _,
                                >(view::tile::<
                                    m![Blk128],
                                    64,
                                    m![Blk128 = 64 #{!} Blk128, Past, K, R, Dv],
                                    _,
                                >(
                                    v_before.view_mut(), dst_at
                                )),
                            );
                        }
                    };
                // Also for a prompt of one block, since the solve reads four at once and no mask hides a
                // NaN.
                copy_lag64(device, 0, 1, &mut qk_before, &mut v_before);
                if blocks > 64 {
                    copy_lag64(device, 63, 64, &mut qk_before, &mut v_before);
                }

                // The last three rows are the next launch's history.
                if prompt_len < Past::SIZE {
                    type Keys<X, K, P> = DmTensor<
                        bf16,
                        X,
                        m![K / (K / 2)],
                        m![[K % (K / 2), Pair2] # 256],
                        m![P, Dk],
                    >;
                    type Values<X, K, R, P> =
                        DmTensor<bf16, X, m![K / (K / 2)], m![K % (K / 2) # 256], m![P, R, Dv]>;
                    let (qk_own, v_own) = (
                        view::relabel::<HbmTensorView<_, X, m![Past # Rows, Pair2, K, Dk]>, _>(
                            view::tile::<m![Rows], 3, m![Rows = 3 # Rows, Pair2, K, Dk], _>(
                                qk.view(),
                                0,
                            ),
                        ),
                        view::relabel::<HbmTensorView<_, X, m![Past # Rows, K, R, Dv]>, _>(
                            view::tile::<m![Rows], 3, m![Rows = 3 # Rows, K, R, Dv], _>(
                                v.view(),
                                0,
                            ),
                        ),
                    );
                    let (qk_f, v_f): (Keys<X, K, Past>, Values<X, K, R, Past>) =
                        (view::relabel(qk_f), view::relabel(v_f));
                    let (mut qk_all, mut v_all) =
                        (Keys::<X, K, Seen6>::new(), Values::<X, K, R, Seen6>::new());
                    {
                        fill(
                            device,
                            qk_f.view(),
                            view::relabel::<
                                DmTensorViewMut<
                                    _,
                                    X,
                                    m![K / (K / 2)],
                                    m![[K % (K / 2), Pair2] # 256],
                                    m![Past #{!} Seen6, Dk],
                                >,
                                _,
                            >(view::tile::<
                                m![Seen6],
                                3,
                                m![Seen6 = 3 #{!} Seen6, Dk],
                                _,
                            >(
                                qk_all.view_mut(), 0
                            )),
                        );
                        fill(
                            device,
                            qk_own,
                            view::relabel::<
                                DmTensorViewMut<
                                    _,
                                    X,
                                    m![K / (K / 2)],
                                    m![[K % (K / 2), Pair2] # 256],
                                    m![Past #{!} Seen6, Dk],
                                >,
                                _,
                            >(view::tile::<
                                m![Seen6],
                                3,
                                m![Seen6 = 3 #{!} Seen6, Dk],
                                _,
                            >(
                                qk_all.view_mut(), 3
                            )),
                        );
                        fill(
                            device,
                            v_f.view(),
                            view::relabel::<
                                DmTensorViewMut<
                                    _,
                                    X,
                                    m![K / (K / 2)],
                                    m![K % (K / 2) # 256],
                                    m![Past #{!} Seen6, R, Dv],
                                >,
                                _,
                            >(view::tile::<
                                m![Seen6],
                                3,
                                m![Seen6 = 3 #{!} Seen6, R, Dv],
                                _,
                            >(
                                v_all.view_mut(), 0
                            )),
                        );
                        fill(
                            device,
                            v_own,
                            view::relabel::<
                                DmTensorViewMut<
                                    _,
                                    X,
                                    m![K / (K / 2)],
                                    m![K % (K / 2) # 256],
                                    m![Past #{!} Seen6, R, Dv],
                                >,
                                _,
                            >(view::tile::<
                                m![Seen6],
                                3,
                                m![Seen6 = 3 #{!} Seen6, R, Dv],
                                _,
                            >(
                                v_all.view_mut(), 3
                            )),
                        );
                        put(
                            device,
                            view::relabel::<
                                DmTensorView<
                                    _,
                                    X,
                                    m![K / (K / 2)],
                                    m![[K % (K / 2), Pair2] # 256],
                                    m![Past # Seen6, Dk],
                                >,
                                _,
                            >(view::tile::<
                                m![Seen6],
                                3,
                                m![Seen6 = 3 # Seen6, Dk],
                                _,
                            >(
                                qk_all.view(), prompt_len
                            )),
                            states.keys[write].view_mut(),
                        );
                        put(
                            device,
                            view::relabel::<
                                DmTensorView<
                                    _,
                                    X,
                                    m![K / (K / 2)],
                                    m![K % (K / 2) # 256],
                                    m![Past # Seen6, R, Dv],
                                >,
                                _,
                            >(view::tile::<
                                m![Seen6],
                                3,
                                m![Seen6 = 3 # Seen6, R, Dv],
                                _,
                            >(
                                v_all.view(), prompt_len
                            )),
                            states.values[write].view_mut(),
                        );
                    }
                    return (qk_before, v_before);
                }
                let tail_at = prompt_len - Past::SIZE;
                let qk_tail = view::relabel::<HbmTensorView<_, X, m![Past # Rows, Pair2, K, Dk]>, _>(
                    view::tile::<m![Rows], 3, m![Rows = 3 # Rows, Pair2, K, Dk], _>(
                        qk.view(),
                        tail_at,
                    ),
                );
                let v_tail = view::relabel::<HbmTensorView<_, X, m![Past # Rows, K, R, Dv]>, _>(
                    view::tile::<m![Rows], 3, m![Rows = 3 # Rows, K, R, Dv], _>(v.view(), tail_at),
                );
                let qk_d: DmTensor<
                    bf16,
                    X,
                    m![K / (K / 2)],
                    m![[K % (K / 2), Pair2] # 256],
                    m![Past, Dk],
                > = dma(device, qk_tail);
                let v_d: DmTensor<
                    bf16,
                    X,
                    m![K / (K / 2)],
                    m![K % (K / 2) # 256],
                    m![Past, R, Dv],
                > = dma(device, v_tail);
                let qk_out: QkPastDm<X, K> = view::relabel(qk_d);
                let v_out: VPastDm<X, K, R> = view::relabel(v_d);
                put(device, qk_out.view(), states.keys[write].view_mut());
                put(device, v_out.view(), states.values[write].view_mut());
                (qk_before, v_before)
            }

            fn load_state<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                entry: &HbmTensor<bf16, X, StateRow<K, R>>,
            ) -> StateF<X, K, R> {
                let burst: StateBurstDm<X, K, R> = dma(device, entry);
                let mid: StateMidB<X, K, R> = dma(device, &burst);
                drop(burst);
                let state_b: StateB<X, K, R> = Exchange::<
                    m![Dk / 32 % 2, Dv % 8],
                    m![Dv / 8 % 2, Dk / 64],
                    m![Dk / 8 % 4],
                    m![Dk % 8],
                    m![Dk % 8 # 16],
                    1,
                >::run(device, &mid);
                drop(mid);
                Pointwise::cast(device, &state_b)
            }

            fn store_state<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                entry: HbmTensorViewMut<'_, bf16, X, StateRow<K, R>>,
                state: StateF<X, K, R>,
            ) {
                let state_b: StateB<X, K, R> = Pointwise::cast(device, &state);
                drop(state);
                let mid: StateMidB<X, K, R> = Exchange::<
                    m![Dk / 32 % 2, Dv % 8],
                    m![Dk / 8 % 4],
                    m![Dv / 8 % 2, Dk / 64],
                    m![Dk % 8],
                    m![Dk % 8 # 16],
                    1,
                >::run(device, &state_b);
                drop(state_b);
                let burst: StateBurstDm<X, K, R> = dma(device, &mid);
                drop(mid);
                put(device, burst.view(), entry);
            }

            fn convolve<X: M + 'static, K: AxisName, E: Cells>(
                device: &mut Device,
                window: Window<X, K, E>,
                taps: &Dm<X, K, bf16, m![Blk4], m![Tap, { E }]>,
            ) -> Dm<X, K, bf16, m![Blk4], m![RowT, { E }]> {
                let tap = |device: &mut Device, at: usize| -> Vrf<X, K, m![Blk4], E> {
                    hold(
                        device,
                        view::tile::<m![Tap], 1, m![Tap = 1 # Tap, { E }], _>(taps.view(), at),
                    )
                };
                let [a, b, c, d] = [0, 1, 2, 3].map(|i| tap(device, i));
                let far =
                    Causal::taps::<Tap, Row11, RowT, E, _, _, _, 8>(device, &window, 0, (&a, &b));
                let near =
                    Causal::taps::<Tap, Row11, RowT, E, _, _, _, 8>(device, &window, 2, (&c, &d));
                drop((a, b, c, d, window));
                let sum: Dm<X, K, f32, m![Blk4], m![RowT, { E }]> =
                    Pointwise::add(device, (&far, &near));
                drop((far, near));
                Pointwise::silu(device, &sum)
            }

            fn scale<
                X: M + 'static,
                K: AxisName,
                Time: M,
                Kept: M,
                D: Float,
                S: M,
                From: M,
                To: M,
                By: M,
            >(
                device: &mut Device,
                x: &Dm<X, K, D, S, From>,
                factor: &Vrf<X, K, S, By>,
            ) -> Dm<X, K, bf16, S, To> {
                map(
                    device,
                    Map::<Dm<X, K, bf16, S, To>, Packets<Time, m![{ Kept } # 8], Kept>>::on(|x| {
                        x.fours().mul(factor).eights()
                    }),
                    x.view(),
                )
            }

            fn negate<
                X: M + 'static,
                K: AxisName,
                Time: M,
                Kept: M,
                D: Float,
                S: M,
                From: M,
                To: M,
                A: M,
                B: M,
            >(
                device: &mut Device,
                x: &Dm<X, K, D, S, From>,
                (first, second): (&Vrf<X, K, S, A>, &Vrf<X, K, S, B>),
            ) -> Dm<X, K, bf16, S, To> {
                map(
                    device,
                    Map::<Dm<X, K, bf16, S, To>, Packets<Time, m![{ Kept } # 8], Kept>>::on(|x| {
                        x.fours().mul(first).mul1(second).rsub(0.0f32).eights()
                    }),
                    x.view(),
                )
            }

            fn load_mask<X: M + 'static, K: AxisName>(
                device: &mut Device,
                from: &WaveMaskHbm<X>,
                wave: usize,
            ) -> Vrf<X, K, m![U / 8], m![U % 8]> {
                type Raw<X> = DmTensor<f32, X, m![2], m![4, Lot16, U / 8], m![U % 8, Eight]>;
                let raw: Raw<X> = dma(
                    device,
                    view::tile::<m![Wave2], 1, m![Wave2 = 1 # Wave2, Lot16, U, Eight], _>(
                        from.view(),
                        wave,
                    ),
                );
                let raw: Dm<X, K, f32, m![U / 8], m![U % 8, Pad8]> = view::relabel(raw);
                let turned: Dm<X, K, f32, m![U / 8], m![Pad8, U % 8]> =
                    Transpose::transpose2d(device, &raw);
                let own: Dm<X, K, f32, m![U / 8], m![U % 8]> = contramap::<
                    Dm<X, K, f32, m![U / 8], m![U % 8]>,
                    { Transport::Direct(Tu::Main) },
                    (),
                    _,
                >(
                    device,
                    view::tile::<m![Pad8], 1, m![Pad8 = 1 # Pad8, U % 8], _>(turned.view(), 0),
                );
                hold(device, &own)
            }

            fn gates<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                from: &WaveGatesHbm<X, K, R>,
                mask: &Vrf<X, K, m![U / 8], m![U % 8]>,
                wave: usize,
            ) -> (
                Dm<X, K, f32, m![U / 8], m![R, U % 8]>,
                AllRows<X, K, R, RowSl>,
            ) {
                type Own<X, K, E> = Dm<X, K, f32, m![U / 8], E>;
                type ByHead<R> = Packets<
                    m![U % 8],
                    m![R # 8],
                    Turned<m![U % 8 / 2, R], m![U % 2]>,
                    m![U % 8],
                    m![R],
                >;
                let rows: Own<X, K, m![U % 8, R]> = dma(
                    device,
                    view::tile::<m![Wave2], 1, m![Wave2 = 1 # Wave2, Lot16, U, K, R], _>(
                        from.view(),
                        wave,
                    ),
                );
                let heads = contramap::<
                    Own<X, K, m![R, U % 8]>,
                    { Transport::Te(Tu::Main) },
                    ByHead<R>,
                    _,
                >(device, rows.view());
                let own: Own<X, K, m![R, U % 8]> = map(
                    device,
                    Map::<Own<X, K, m![R, U % 8]>>::on(|x| x.mul(mask)),
                    heads.view(),
                );
                let all: AllRows<X, K, R, RowSl> =
                    Spread::<m![R], m![U / 8], m![U % 8], m![U % 8], 1>::run(device, &own);
                (own, all)
            }

            fn key_columns<X: M + 'static, K: AxisName>(
                device: &mut Device,
                keys: &Units<X, K>,
            ) -> KeyColumns<X, K> {
                let columns: Dm<X, K, bf16, m![Dk / 32], m![T / 8, T % 8, Dk % 32]> =
                    Exchange::<
                        m![T % 8, Dk % 32 / 16],
                        m![T / 8],
                        m![Dk / 32],
                        m![Dk % 16],
                        m![Dk % 16],
                        1,
                    >::run(device, keys);
                let columns: Dm<X, K, bf16, m![Dk / 32], m![U, Dk % 32]> = view::relabel(columns);
                Transpose::transpose2d(device, &columns)
            }

            fn write_keys<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                columns: &KeyColumns<X, K>,
                tail: AllRows<X, K, R, RowSl>,
            ) -> Keys<X, K, R> {
                type Time<R> = m![R, Dk / 8 % 4, U / 4 % 2, U / 8, Dk % 8];
                let tail: AllRows<X, K, R, m![Dk / 32]> = view::relabel(tail);
                let tail: Vrf<X, K, m![Dk / 32], m![R, U]> = hold(device, &tail);
                let keys = map(
                    device,
                    Map::<
                        Dm<X, K, bf16, m![Dk / 32], m![{ Time<R> }, U % 4]>,
                        Packets<Time<R>, m![U % 4 # 8], m![U % 4]>,
                    >::on(|x| x.first().mul(&tail).pad()),
                    columns.view(),
                );
                drop(tail);
                let keys: Dm<
                    X,
                    K,
                    bf16,
                    m![Dk / 32],
                    m![R, Dk / 8 % 4, T / 4 % 2, T / 8, Dk % 8, T % 4],
                > = view::relabel(keys);
                dma(device, &keys)
            }

            fn run_lots<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                operands: &Operands<X, K, R>,
                lots: usize,
                wave: usize,
                out: &mut ValuesHbm<X, K, R>,
                mut state: StateF<X, K, R>,
            ) -> StateF<X, K, R> {
                type ByLot<X, K, R> = Dm<X, K, bf16, RowSl, m![Pair2, R, Dv, T % 8]>;
                type RowsOut<X, K, R> = Dm<X, K, bf16, RowSl, m![T % 8, R, Dv]>;
                let mut reads = Reads::<X, K, R>::new();
                type WalkR = StateReads<
                    Dv,
                    Dk,
                    T,
                    m![Pair2],
                    m![Dv % 16 / 8],
                    m![Dk / 64],
                    m![Dk / 32 % 2, T / 8],
                >;
                type WalkW = StateWrites<Dv, Dk, T, m![Dv % 16 / 8], m![Dk / 32], m![Dk / 8 % 4]>;

                for lot in 0..lots.min(Lot16::SIZE) {
                    let q = view::tile::<
                        m![Lot16],
                        1,
                        m![Pair2, Lot16 = 1 # Lot16, Dk / 64, T % 8, Dk % 8],
                        _,
                    >(operands.queries.view(), lot);
                    let b = view::tile::<
                        m![Lot16],
                        1,
                        m![Pair2, Lot16 = 1 # Lot16, Dv % 16 / 8, Dv % 8, T % 8],
                        _,
                    >(operands.bias.view(), lot);
                    let place = view::tile::<
                        m![Lot16],
                        1,
                        m![Pair2, Lot16 = 1 #{!} Lot16, Dv % 16 / 8, Dv % 8, T % 8],
                        _,
                    >(reads.view_mut(), lot);
                    StateBlock::state_read::<
                        false,
                        _,
                        bf16,
                        _,
                        _,
                        LoopHead<K, R>,
                        m![Dv / 16],
                        _,
                        _,
                        _,
                        _,
                        _,
                        _,
                        _,
                        _,
                        _,
                        _,
                        _,
                        m![Pair2, Lot16 = 1 #{!} Lot16, Dv % 16 / 8, Dv % 8, T % 8],
                        _,
                        _,
                    >(device, WalkR::default(), state.view(), q, b, place);

                    let decay: VrfTensor<f32, X, GdnCl<K>, StateSl<K, R>, m![1 # 8]> = hold(
                        device,
                        view::tile::<m![Lot16], 1, m![Lot16 = 1 # Lot16, 1 # 8], _>(
                            operands.decays.view(),
                            lot,
                        ),
                    );
                    let k = view::tile::<
                        m![Lot16],
                        1,
                        m![Lot16 = 1 # Lot16, Dk / 32, Dk % 8, T % 4],
                        _,
                    >(operands.keys.view(), lot);
                    let res = view::tile::<
                        m![Lot16],
                        1,
                        m![Pair2 = 1 # Pair2, Lot16 = 1 # Lot16, Dv % 16 / 8, Dv % 8, T % 8],
                        _,
                    >(
                        view::tile::<
                            m![Pair2],
                            1,
                            m![Pair2 = 1 # Pair2, Lot16, Dv % 16 / 8, Dv % 8, T % 8],
                            _,
                        >(reads.view(), 0),
                        lot,
                    );
                    state = StateBlock::state_write(
                        device,
                        WalkW::default(),
                        state.view(),
                        &decay,
                        k,
                        res,
                    );
                }

                let by_lot: ByLot<X, K, R> = dma(device, &reads);
                drop(reads);
                let mut rows = RowsOut::<X, K, R>::new();
                type IntraOrder =
                    ByRows<m![Dv / 32], m![Mt % 8], m![Mt / 8], m![Dv % 32], m![T % 8]>;
                #[unroll]
                for rep in 0..R::SIZE {
                    let scores = view::tile::<m![R], 1, m![R = 1 # R, T % 8, U], _>(
                        operands.scores.view(),
                        rep,
                    );
                    // Renames `U` to summed axis `Mt`, keeping the outer tile padding.
                    let scores_mt = view::relabel::<
                        DmTensorView<_, X, GdnCl<K>, Sl<K, RowSl>, m![R = 1 # R, T % 8, Mt]>,
                        _,
                    >(scores);
                    let scores_trf: RowsTrf<X, K, m![Mt]> = hold(device, scores_mt);
                    let res = view::tile::<m![R], 1, m![Pair2 = 1 # Pair2, R = 1 # R, Dv, T % 8], _>(
                        view::tile::<m![Pair2], 1, m![Pair2 = 1 # Pair2, R, Dv, T % 8], _>(
                            by_lot.view(),
                            0,
                        ),
                        rep,
                    );
                    let res_dm: Dm<X, K, bf16, RowSl, m![Dv, RowT]> =
                        view::relabel(contramap::<
                            Dm<X, K, bf16, RowSl, m![Dv, T % 8]>,
                            { Transport::Direct(Tu::Sub) },
                            (),
                            _,
                        >(device, res));
                    let res_t: Dm<X, K, bf16, RowSl, m![RowT, Dv]> =
                        BlockExperts::turn::<X, _, _, m![Dv], RowT>(device, &res_dm);
                    drop(res_dm);
                    let res_t: Dm<X, K, bf16, RowSl, m![T % 8, Dv]> = view::relabel(res_t);
                    let res_mt = view::relabel::<
                        DmTensorView<_, X, GdnCl<K>, Sl<K, m![Mt / 8]>, m![Mt % 8, Dv]>,
                        _,
                    >(res_t.view());
                    let inter =
                        view::tile::<m![R], 1, m![Pair2 = 1 # Pair2, R = 1 # R, Dv, T % 8], _>(
                            view::tile::<m![Pair2], 1, m![Pair2 = 1 # Pair2, R, Dv, T % 8], _>(
                                by_lot.view(),
                                1,
                            ),
                            rep,
                        );
                    let inter_dm: Dm<X, K, bf16, RowSl, m![Dv, RowT]> =
                        view::relabel(contramap::<
                            Dm<X, K, bf16, RowSl, m![Dv, T % 8]>,
                            { Transport::Direct(Tu::Sub) },
                            (),
                            _,
                        >(device, inter));
                    let inter_t: Dm<X, K, bf16, RowSl, m![RowT, Dv]> =
                        BlockExperts::turn::<X, _, _, m![Dv], RowT>(device, &inter_dm);
                    drop(inter_dm);
                    let inter_t: Dm<X, K, bf16, RowSl, m![T % 8, Dv]> = view::relabel(inter_t);
                    let inter_vrf: Vrf<X, K, RowSl, m![T % 8, Dv]> = hold(device, &inter_t);
                    let dest = view::tile::<m![R], 1, m![T % 8, R = 1 #{!} R, Dv], _>(
                        rows.view_mut(),
                        rep,
                    );
                    contract(
                        device,
                        Contract::<
                            Dm<X, K, bf16, RowSl, m![T % 8, R = 1 #{!} R, Dv]>,
                            { Transport::Switch(Tu::Main) },
                            IntraOrder,
                        >::then(LaneMode::Sequential, |x| {
                            x.plain().fours().add(&inter_vrf).eights()
                        }),
                        (
                            (
                                res_mt,
                                SwitchConfig::Broadcast1 {
                                    slice1: 4,
                                    slice0: 1,
                                },
                            ),
                            &scores_trf,
                            dest,
                        ),
                    );
                }
                let out_view = view::relabel::<
                    HbmTensorViewMut<_, X, m![Wave2, Lot16, T, K, R, Dv]>,
                    _,
                >(out.view_mut());
                put(
                    device,
                    rows.view(),
                    view::tile::<m![Wave2], 1, m![Wave2 = 1 #{!} Wave2, Lot16, T, K, R, Dv], _>(
                        out_view, wave,
                    ),
                );
                state
            }
        }
    }
}

pub mod rates {
    //! How strongly the rows of a [`Pass`](super::passes::fanned::Pass) write the
    //! states of their value heads, and how fast those decay.

    use crate::tensor::layout::Cells;
    use crate::tensor::prelude::*;
    use crate::tensor::view;

    use super::super::recurrent::DecayRates;
    use super::super::recurrent::strengths::{Gates, Kind};
    use super::passes::fanned::{Act, Cl, Dm, FannedPass, PassHbm, Vrf};
    use crate::primitives::contract::product;
    use crate::primitives::contramap::moves::{dma, hold};

    /// The projections of `V` value heads' decays and write strengths, on every copy of a pass:
    /// matrices by cluster, the decays' on the first, and the time step's bias and rate.
    pub struct Rates<X: M + 'static, Rep: M + 'static, R: AxisName, V: AxisName, H: AxisName> {
        matrices: TrfTensor<
            bf16,
            X,
            m![Cl],
            Pair<Rep, m![R / 8, H / 128]>,
            m![V % 8],
            m![V / 8, H % 128],
        >,
        bias: Vrf<X, Pair<Rep, m![R / 8, 1 # 16]>, m![V]>,
        rate: Vrf<X, Pair<Rep, m![R / 8, 1 # 16]>, m![V]>,
    }

    /// [`Rates`] as they land.
    pub struct LandedRates<X: M + 'static, Rep: M + 'static, R: AxisName, V: AxisName, H: AxisName> {
        matrices: Dm<bf16, X, Pair<Rep, m![R / 8, H / 128]>, Matrix<V, H>>,
        bias: Dm<f32, X, Pair<Rep, m![R / 8, 1 # 16]>, m![V]>,
        rate: Dm<f32, X, Pair<Rep, m![R / 8, 1 # 16]>, m![V]>,
    }

    type Matrix<V, H> = m![V % 8, V / 8, H % 128];

    impl<X: M + 'static, Rep: Cells, R: AxisName, V: AxisName, H: AxisName>
        LandedRates<X, Rep, R, V, H>
    {
        /// Lands `matrices`, the decays' and then the strengths' by blocks of inputs, and the bias and
        /// then the negated rate of each time step.
        pub fn land<S: AxisName>(
            device: &mut Device,
            matrices: &HbmTensor<bf16, X, m![S, H / 128, V % 8, V / 8, H % 128]>,
            steps: &HbmTensor<f32, X, m![Kind, Gates / 2]>,
        ) -> Self {
            type Both<X, S, V, H> = DmTensor<bf16, X, m![S], m![16, H / 128], Matrix<V, H>>;
            type Param<X, V> = DmTensor<f32, X, m![2], m![16, 1 # 16], m![V]>;
            let param = |device: &mut Device, at: usize| {
                let param = view::tile::<m![Kind], 1, m![1 # Kind, Gates / 2], _>(steps.view(), at);
                let param = view::relabel::<HbmTensorView<_, X, m![1 # Kind, V]>, _>(param);
                view::relabel(dma::<Param<X, V>, _>(device, param))
            };
            let (bias, rate) = (param(device, 0), param(device, 1));
            let matrices: Both<X, S, V, H> = dma(device, matrices);
            Self {
                matrices: view::relabel(matrices),
                bias,
                rate,
            }
        }

        /// Fills the registers, which hold up any other fill behind it until the gates have landed.
        pub fn hold(self, device: &mut Device) -> Rates<X, Rep, R, V, H> {
            Rates {
                bias: hold(device, &self.bias),
                rate: hold(device, &self.rate),
                matrices: hold(device, &self.matrices),
            }
        }
    }

    impl<X, Rep, R, V, H> Rates<X, Rep, R, V, H>
    where
        X: M + 'static,
        Rep: Cells,
        R: AxisName,
        V: AxisName,
        H: AxisName,
    {
        /// The update strengths and the logarithms of the decays of a pass's rows.
        pub fn of<P: AxisName, First: Cells>(
            &self,
            device: &mut Device,
            rows: Act<X, Rep, R, H>,
            into: &mut (PassHbm<X, P, m![R, V], f32>, PassHbm<X, P, m![R, V], f32>),
            at: usize,
        ) {
            type Sl<Rep, R> = Pair<Rep, m![R / 8, 1 # 16]>;
            type Both<X, Rep, R, V> = Dm<f32, X, Sl<Rep, R>, m![R % 8, V]>;
            type Copy<X, First, R, V> =
                DmTensor<f32, X, m![Cl], Pair<First, m![R / 8, 1 # 16]>, m![R % 8, V]>;
            let raw: Both<X, Rep, R, V> = product(device, (&self.matrices, &rows));
            drop(rows);
            let (strength, decay): (Both<X, Rep, R, V>, Both<X, Rep, R, V>) =
                DecayRates::beta_decay::<false, _, _, _, _, _, _, _, _, _>(
                    device, &raw, &raw, &self.bias, &self.rate,
                );
            let strength: Copy<X, First, R, V> = view::relabel(strength);
            let decay: Copy<X, First, R, V> = view::relabel(decay);
            FannedPass::store(device, FannedPass::cluster(&strength, 1), &mut into.0, at);
            FannedPass::store(device, FannedPass::cluster(&decay, 0), &mut into.1, at);
        }
    }
}

pub mod moe {
    //! The sparse mixture: the experts a router picks for each row, run by blocks of rows that share
    //! one.

    use crate::tensor::prelude::*;

    axes![
        Eight = 8,
        Group = 16,
        Pe = 4,
        Slot = 8,
        Block = 512,
        MaxRows = 1024
    ];

    pub use super::super::{Expert, Hidden, Inter, TopK};

    pub(crate) type OnChips<X, D, E> = HbmTensor<D, X, E>;
    /// A stored tensor, or the part of one that a wave takes.
    pub(crate) type Stored<'a, X, D, E> = HbmTensorView<'a, D, X, E>;
    /// Both clusters alike.
    pub(crate) type Dm<X, D, Sl, E> = DmTensor<D, X, m![2], Sl, E>;
    /// An expert a slice.
    pub(crate) type OnExperts<X, D, E> = Dm<X, D, m![Expert], E>;
    /// The first slice of each cluster.
    pub(crate) type Lone<X, D, E> = Dm<X, D, m![1 # 256], E>;

    pub mod blocks {
        //! Experts by groups of 32 blocks, eight a PE, each block `B` rows of one expert.
        //!
        //! Eight slices share a block. For the gate and up projections each holds 256 of its inputs, and
        //! for the down projection 256 of its outputs and half of its inputs.

        use crate::primitives::contract::LaneMode;
        use crate::primitives::contramap::SwitchConfig;
        use crate::primitives::order::Lanes as _;
        use crate::tensor::layout::Cells;
        use crate::tensor::view;
        use core::marker::PhantomData;

        use crate::tensor::prelude::*;

        use super::super::super::transpose::Transpose;
        use super::route::EighthOf;
        use super::{Eight, Group, Hidden, Inter, OnChips, Pe, Slot};
        use crate::functional::activation::swiglu;
        use crate::primitives;
        use crate::primitives::contract::Nest;
        use crate::primitives::order::{Packets, Turned as Flip};
        use crate::primitives::reduce::Along;
        use crate::primitives::{Contract, Map, Reduce, Transport, contract, contramap, map};
        use crate::tensor::scalar::Finite;

        axes![Quad = 4];

        /// Eights of a block's rows that one pass of the contraction sums.
        #[derive(Clone, Debug)]
        pub(crate) struct PassOf<B>(PhantomData<fn() -> B>);

        impl<B: AxisName> AxisName for PassOf<B> {
            const NAME: Ident = Ident::new("PassOf");
            const SIZE: usize = if B::SIZE < 32 { B::SIZE / 8 } else { 4 };
        }

        /// Rows of a block that one slice sums. Those of 64 fill the eight slices that hold their inputs,
        /// so that their activations take one pass, rounded once.
        #[derive(Clone, Debug)]
        pub struct RowsOf<B>(PhantomData<fn() -> B>);

        impl<B: AxisName> AxisName for RowsOf<B> {
            const NAME: Ident = Ident::new("RowsOf");
            const SIZE: usize = if B::SIZE < 64 { B::SIZE } else { 8 };
        }

        /// Rows that turn together.
        #[derive(Clone, Debug)]
        struct TurnOf<B>(PhantomData<fn() -> B>);

        impl<B: AxisName> AxisName for TurnOf<B> {
            const NAME: Ident = Ident::new("TurnOf");
            const SIZE: usize = if B::SIZE < 16 { B::SIZE } else { 16 };
        }

        pub(super) type Lane = m![1 # 8];
        pub(super) type ClWide = m![Inter / 128];
        pub(super) type SlWide = m![Pe, Slot, Hidden / 256];
        pub(super) type SlSum<B> = m![Pe, Slot, B / ({ Symbol<RowsOf<B>> }) # 8];
        pub(super) type ClDown = m![Hidden / 1024];
        pub(super) type SlDown = m![Pe, Slot, Hidden % 1024 / 256, Inter / 128];
        pub(super) type SlOut = m![Pe, Slot, Hidden % 1024 / 256, 1 # 2];
        type Dm<X, D, C, Sl, E> = DmTensor<D, X, C, Sl, E>;
        pub(super) type Vrf<X, C, Sl, E> = VrfTensor<f32, X, C, Sl, E>;
        type Codes<X, C, Sl, L, E> = TrfTensor<f8e4m3, X, C, Sl, L, E>;

        /// Activations by output.
        pub(super) type Sums<X, B> =
            Dm<X, bf16, ClWide, SlSum<B>, m![Inter % 128, { Symbol<RowsOf<B>> }]>;
        /// Rows that leave a group.
        pub(super) type Outs<X, B> = Dm<X, bf16, ClDown, SlOut, m![B, Hidden % 256]>;

        /// Codes and scales of an expert's gate or up projection.
        pub type WideCodes = m![Inter, Hidden];
        pub type WideScales = m![Inter / 128, Hidden / 128, Eight];
        /// Codes of its down projection: a cluster's slices take turns every 256 bytes.
        pub type DownCodes = m![
            Hidden / 1024,
            Hidden % 256 / 2,
            Hidden % 1024 / 256,
            Inter / 128,
            Hidden % 2,
            Inter % 128
        ];
        pub type DownScales = m![Hidden / 128, Inter / 128, Eight];

        /// Codes and scales of a projection of `N` experts, a scale a block of 128 by 128.
        pub type WideTable<'a, X, N> = (
            &'a OnChips<X, f8e4m3, Pair<N, WideCodes>>,
            &'a OnChips<X, f32, Pair<N, WideScales>>,
        );
        pub type DownTable<'a, X, N> = (
            &'a OnChips<X, f8e4m3, Pair<N, DownCodes>>,
            &'a OnChips<X, f32, Pair<N, DownScales>>,
        );

        /// The weights of `N` experts.
        pub struct Weights<'a, X: M + 'static, N: M> {
            pub gate: WideTable<'a, X, N>,
            pub up: WideTable<'a, X, N>,
            pub down: DownTable<'a, X, N>,
        }

        /// A gate or up weight of every block, and its scales in every group.
        pub(super) type WideCodesDm<X> =
            Dm<X, f8e4m3, ClWide, SlWide, m![Inter % 128, Hidden % 256]>;
        pub(super) type WideScalesDm<X> =
            Dm<X, f32, ClWide, SlWide, m![Group, Hidden % 256 / 128, Eight]>;
        pub(super) type DownCodesDm<X> =
            Dm<X, f8e4m3, ClDown, SlDown, m![Hidden % 256, Inter % 128]>;
        pub(super) type DownScalesDm<X> =
            Dm<X, f32, ClDown, SlDown, m![Group, Hidden % 256 / 128, Eight]>;
        /// A scale for each of a slice's two blocks of features.
        pub(super) type ByBlock<X, C, Sl> = Vrf<X, C, Sl, m![Hidden % 256 / 128, 1 # 8]>;

        /// The products of codes `[Out, K]` and `B` rows in registers, eight a lane: a sum for every 128
        /// inputs.
        pub(crate) type ByOutput<Out, K, B> = Nest<
            Packets<m![{ Out }, B / 8 / ({ Symbol<PassOf<B>> }), { K } / 32], m![{ K } % 32]>,
            Packets<
                m![
                    { Out },
                    B / 8 / ({ Symbol<PassOf<B>> }),
                    { K } / 128,
                    { K } % 128 / 64,
                    B / 8 % ({ Symbol<PassOf<B>> })
                ],
                m![{ K } % 64],
            >,
            Packets<
                m![
                    { Out },
                    B / 8 / ({ Symbol<PassOf<B>> }),
                    { K } / 128,
                    B / 8 % ({ Symbol<PassOf<B>> })
                ],
                m![1],
            >,
            Packets<
                m![
                    { Out },
                    B / 8 / ({ Symbol<PassOf<B>> }),
                    { K } / 128,
                    B / 8 % ({ Symbol<PassOf<B>> })
                ],
                m![B % 8],
            >,
        >;

        /// A group's rows in FP8 as they land, and their scales: those of a row stay together, so an eighth
        /// of a block's rows lands a slice.
        pub(super) struct Landed<X: M + 'static, B: AxisName> {
            pub codes: Dm<X, f8e4m3, ClWide, SlWide, m![B, Hidden % 256]>,
            pub scales: Dm<X, f32, ClWide, m![Pe, Slot, { Far<B> }], m![{ Near<B> }, { ScaleRow }]>,
        }

        /// A row's scales, padded to the shortest run that a transfer moves at full rate.
        pub(super) type ScaleRow = m![Hidden / 256, Quad, Hidden % 256 / 128];
        type Far<B> = m![B / ({ Symbol<EighthOf<B>> })];
        type Near<B> = m![B % ({ Symbol<EighthOf<B>> })];

        /// A group's rows in registers, with a scale for each row and input block.
        pub struct Held<X: M + 'static, B: AxisName> {
            codes: Codes<X, ClWide, SlWide, m![B % 8], m![Hidden % 256 / 64, B / 8, Hidden % 64]>,
            scales: Vrf<X, ClWide, SlWide, m![Hidden % 256 / 128, B]>,
        }

        impl<X: M + 'static, B: AxisName> Held<X, B> {
            pub(super) fn new(device: &mut Device, rows: &Landed<X, B>) -> Self {
                type Lanes<B> =
                    Packets<m![B % 8, Hidden % 256 / 64, B / 8, Hidden % 64 / 32], m![Hidden % 32]>;
                let codes = contramap::<
                    Codes<X, ClWide, SlWide, m![B % 8], m![Hidden % 256 / 64, B / 8, Hidden % 64]>,
                    { Transport::Direct(Tu::Sub) },
                    Lanes<B>,
                    _,
                >(device, rows.codes.view());
                // The slices of a block trade its rows for their inputs.
                type Kept = m![Quad, Hidden % 256 / 128];
                type InTurn<B> = Packets<
                    m![{ Near<B> }, { Far<B> }],
                    Kept,
                    Kept,
                    m![{ Near<B> }, Hidden / 256],
                    Kept,
                >;
                let route = SwitchConfig::InterTranspose {
                    slice1: 8,
                    slice0: 1,
                    time0: 1,
                };
                let scales = contramap::<
                    Dm<X, f32, ClWide, SlWide, m![{ Near<B> }, { Far<B> }, { Kept }]>,
                    { Transport::Switch(Tu::Sub) },
                    InTurn<B>,
                    _,
                >(device, (rows.scales.view(), route));
                type First<B> = m![{ Near<B> }, { Far<B> }, Quad = 1 # Quad, Hidden % 256 / 128];
                type Side = m![Hidden % 256 / 128];
                type ByInput<B> = Packets<
                    m![B],
                    m![{ Side } # 8],
                    Flip<m![B / 2, { Side }], m![B % 2]>,
                    m![B],
                    Side,
                >;
                let scales = contramap::<
                    Dm<X, f32, ClWide, SlWide, m![Hidden % 256 / 128, B]>,
                    { Transport::Te(Tu::Main) },
                    ByInput<B>,
                    _,
                >(
                    device,
                    view::tile::<m![Quad], 1, First<B>, _>(scales.view(), 0),
                );
                Self {
                    codes,
                    scales: BlockExperts::hold::<X, _, _, _>(device, &scales),
                }
            }

            /// The gate or up projection.
            pub(super) fn expand(
                &self,
                device: &mut Device,
                weight: &WideCodesDm<X>,
                scales: &ByBlock<X, ClWide, SlWide>,
            ) -> Sums<X, B> {
                type Kept<B> = m![B % ({ Symbol<RowsOf<B>> })];
                let sums = contract(
                    device,
                    Contract::<
                        Dm<X, bf16, ClWide, SlSum<B>, m![Inter % 128, { Kept<B> }]>,
                        { Transport::Direct(Tu::Main) },
                        ByOutput<m![Inter % 128], m![Hidden % 256], B>,
                    >::then(LaneMode::Interleaved, |x| {
                        x.plain().fours().mul(&self.scales).mul1(scales).reduce::<{ ReduceOp::Sum }, Hidden, m![{ m![Inter % 128, B / 8] }, { m![B % 8] } / 4], m![{ m![B % 8] } % 4]>().eights().reduce_slices::<{ ReduceOp::Sum }, _, m![Inter % 128, { Kept<B> } / 8]>()
                    }),
                    (weight.view(), &self.codes, ()),
                );
                view::relabel(sums)
            }
        }

        /// Activations in FP8 on the slices of the down projection.
        pub(super) type Moved<X, B> = (
            Dm<X, f8e4m3, ClDown, SlDown, m![B, Inter % 128]>,
            Dm<X, f32, ClDown, SlDown, m![B]>,
        );

        /// The experts of a block of rows.
        pub(crate) struct BlockExperts;

        impl BlockExperts {
            /// `silu(gate) * up`, moved as codes.
            pub(super) fn activate<X: M + 'static, B: AxisName>(
                device: &mut Device,
                gate: Sums<X, B>,
                up: Sums<X, B>,
            ) -> Moved<X, B> {
                let act = swiglu(device, (&gate, &up));
                drop((gate, up));
                let act = BlockExperts::turn::<X, _, _, m![Inter % 128], RowsOf<B>>(device, &act);
                let (codes, scales) =
                    BlockExperts::quantize::<X, _, _, Symbol<RowsOf<B>>, Inter>(device, act.view());
                let (codes, scales) = (
                    view::relabel::<
                        DmTensor<
                            _,
                            X,
                            ClWide,
                            SlSum<B>,
                            m![B % ({ Symbol<RowsOf<B>> }), Inter % 128],
                        >,
                        _,
                    >(codes),
                    view::relabel::<
                        DmTensor<_, X, ClWide, SlSum<B>, m![B % ({ Symbol<RowsOf<B>> })]>,
                        _,
                    >(scales),
                );
                type Copied = m![Pe, Slot, 4, Inter / 128];
                let codes = contramap::<
                    Dm<X, f8e4m3, m![2], Copied, m![B, Inter % 128]>,
                    { Transport::Tdma },
                    (),
                    _,
                >(device, codes.view());
                let scales =
                    contramap::<Dm<X, f32, m![2], Copied, m![B]>, { Transport::Tdma }, (), _>(
                        device,
                        scales.view(),
                    );
                (view::relabel(codes), view::relabel(scales))
            }

            /// The down projection.
            pub(super) fn reduce<X: M + 'static, B: AxisName>(
                device: &mut Device,
                (codes, scales): Moved<X, B>,
                weight: &DownCodesDm<X>,
                by_out: &ByBlock<X, ClDown, SlDown>,
            ) -> Outs<X, B> {
                type Lanes<B> = Packets<m![B % 8, B / 8, Inter % 128 / 32], m![Inter % 32]>;
                let codes = contramap::<
                    Codes<X, ClDown, SlDown, m![B % 8], m![B / 8, Inter % 128]>,
                    { Transport::Direct(Tu::Sub) },
                    Lanes<B>,
                    _,
                >(device, codes.view());
                let scales = BlockExperts::hold::<X, _, _, _>(device, &scales);
                let sums = contract(
                    device,
                    Contract::<
                        Dm<X, bf16, ClDown, SlOut, m![Hidden % 256, B]>,
                        { Transport::Direct(Tu::Main) },
                        ByOutput<m![Hidden % 256], m![Inter % 128], B>,
                    >::then(LaneMode::Interleaved, |x| {
                        x.plain()
                            .fours()
                            .mul(&scales)
                            .mul1(by_out)
                            .eights()
                            .reduce_slices::<{ ReduceOp::Sum }, _, m![Hidden % 256, B / 8]>()
                    }),
                    (weight.view(), &codes, ()),
                );
                BlockExperts::turn::<X, _, _, m![Hidden % 256], B>(device, &sums)
            }

            /// Codes and scales of rows `Lead` of 128 values.
            #[allow(clippy::type_complexity)]
            pub(crate) fn quantize<X: M, C: M, Sl: M, Lead: M, K: AxisName>(
                device: &mut Device,
                rows: DmTensorView<'_, bf16, X, C, Sl, m![{ Lead }, K % 128]>,
            ) -> (
                DmTensor<f8e4m3, X, C, Sl, m![{ Lead }, K % 128]>,
                DmTensor<f32, X, C, Sl, Lead>,
            ) {
                const FLOOR: f32 = 1e-10 * (1.0 / <f8e4m3 as Finite>::LARGEST);
                type OfRow<Lead, K> = Packets<m![{ Lead }, K % 128 / 8], m![K % 8]>;
                let scales = primitives::reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Max },
                        DmTensor<f32, X, C, Sl, m![{ Lead }, 1 # 8]>,
                        Along<K, OfRow<Lead, K>, Lead>,
                    >::on(
                        |x| {
                            x.abs()
                                .fours()
                                .mul(const { 1.0 / <f8e4m3 as Finite>::LARGEST })
                        },
                        |most| most.pad().max(FLOOR),
                    ),
                    rows.clone(),
                );
                let held = contramap::<
                    VrfTensor<f32, X, C, Sl, m![{ Lead }, 1 # 8]>,
                    { Transport::Direct(Tu::Sub) },
                    Packets<Lead, Lane>,
                    _,
                >(device, scales.view());
                let codes = map(
                    device,
                    Map::<DmTensor<f8e4m3, X, C, Sl, m![{ Lead }, K % 128]>, OfRow<Lead, K>>::on(
                        |x| x.fours().div(&held).eights(),
                    ),
                    rows,
                );
                (codes, Transpose::gather(device, &scales))
            }

            pub(crate) fn hold<X: M, C: M, Sl: M, E: M>(
                device: &mut Device,
                values: &DmTensor<f32, X, C, Sl, E>,
            ) -> VrfTensor<f32, X, C, Sl, E> {
                contramap::<VrfTensor<f32, X, C, Sl, E>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    values.view(),
                )
            }

            /// The scales of a group's weights in registers.
            pub(super) fn by_block<X: M + 'static, C: M, Sl: Cells>(
                device: &mut Device,
                scales: &Dm<X, f32, C, Sl, m![Group, Hidden % 256 / 128, Eight]>,
                group: usize,
            ) -> ByBlock<X, C, Sl> {
                let scales = view::relabel::<
                    DmTensorView<_, X, C, Sl, m![Group, Hidden % 256 / 128, 1 # 8]>,
                    _,
                >(scales.view());
                let scales = view::tile::<
                    m![Group],
                    1,
                    m![Group = 1 # Group, Hidden % 256 / 128, 1 # 8],
                    _,
                >(scales, group);
                contramap::<
                    ByBlock<X, C, Sl>,
                    { Transport::Direct(Tu::Sub) },
                    Packets<m![Hidden % 256 / 128], Lane>,
                    _,
                >(device, scales)
            }

            /// Rows by output, as outputs by row.
            pub(crate) fn turn<X: M, C: M, Sl: M, Out: M, B: AxisName>(
                device: &mut Device,
                sums: &DmTensor<bf16, X, C, Sl, m![{ Out }, B]>,
            ) -> DmTensor<bf16, X, C, Sl, m![B, { Out }]> {
                type Far<B> = m![B / ({ Symbol<TurnOf<B>> })];
                type Near<B> = m![B % ({ Symbol<TurnOf<B>> })];
                type Order<Out, B> = Packets<
                    m![{ Far<B> }, { Out }],
                    m![{ Near<B> } # 16],
                    Flip<m![{ Far<B> }, { Out } / 4, { Near<B> }], m![{ Out } % 4]>,
                    m![{ Far<B> }, { Out }],
                    Near<B>,
                >;
                contramap::<
                    DmTensor<bf16, X, C, Sl, m![B, { Out }]>,
                    { Transport::Te(Tu::Main) },
                    Order<Out, B>,
                    _,
                >(device, sums.view())
            }
        }
    }

    pub mod groups {
        //! Blocks of rows by groups of 32: whose weights they take, their rows, and the loop over the
        //! groups.
        //!
        //! - A row is put in FP8 once and copied to the block of each of its choices, codes and scales
        //!   apart.
        //! - A group's weights land while the group before it runs. The scales of all groups land once.

        use crate::tensor::hbm;
        use crate::tensor::layout::Cells;
        use crate::tensor::layout::SizeOf;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::blocks::{
            BlockExperts, ClDown, ClWide, DownCodesDm, DownScales, DownScalesDm, Held, Landed,
            Moved, Outs, Quad, ScaleRow, SlDown, SlWide, Sums, Weights, WideCodesDm, WideScales,
            WideScalesDm,
        };
        use super::plan::RowPlan;
        use super::route::{Places, Plan, Routed};
        use super::{Block, Expert, Group, Hidden, Lone, OnChips, Pe, Slot, Stored, TopK};
        use crate::primitives::contramap::moves::{dma, put};
        use crate::primitives::order::Packets;
        use crate::primitives::{Keyed, Map, Transport, contramap, flat_map, map};

        axes![Span = 16];

        /// Blocks of a group.
        const LANES: usize = Pe::SIZE * Slot::SIZE;

        /// The rows of every block, in `G` groups.
        pub(super) type Arena<X, G, B> = OnChips<X, bf16, Pair<m![G, Pe, Slot, B], m![Hidden]>>;

        /// The same in FP8, and their scales.
        pub(super) struct Filled<X: M + 'static, G: AxisName, B: AxisName> {
            pub codes: OnChips<X, f8e4m3, Pair<m![G, Pe, Slot, B], m![Hidden]>>,
            pub scales: OnChips<X, f32, Pair<m![G, Pe, Slot, B], ScaleRow>>,
        }

        /// The byte offsets of every choice's row in each arena.
        pub(super) struct Offsets<X: M + 'static, R: AxisName> {
            pub rows: OnChips<X, i32, m![R, TopK]>,
            pub codes: OnChips<X, i32, m![R, TopK]>,
            pub scales: OnChips<X, i32, m![R, TopK]>,
        }

        impl<X: M + 'static, R: AxisName> Offsets<X, R> {
            /// Of places in an arena of 16 groups, `ROWS` rows a block. That of no place, -1, is its last
            /// row.
            pub(super) fn new<const ROWS: usize>(
                device: &mut Device,
                places: &Places<X, R>,
            ) -> Self {
                const { assert!(ROWS.is_power_of_two()) };
                let of = |device: &mut Device, bytes: usize| {
                    let bytes = map(
                        device,
                        Map::<Places<X, R>>::words(|x| {
                            x.and(const { (Block::SIZE * ROWS) as i32 - 1 })
                                .mul(bytes as i32)
                        }),
                        places.view(),
                    );
                    dma(device, &bytes)
                };
                Self {
                    codes: of(device, Hidden::SIZE),
                    scales: of(device, <ScaleRow as M>::SIZE * 4),
                    rows: of(device, Hidden::SIZE * 2),
                }
            }
        }

        /// A wave's rows in FP8, a scale for every 128 features.
        pub(super) type RowCodes<X, R> = (
            Routed<X, R, f8e4m3, m![Hidden]>,
            Routed<X, R, f32, m![Hidden / 128]>,
        );

        impl<X: M + 'static, G: AxisName, B: AxisName> Filled<X, G, B> {
            /// An arena's rows in other groups and blocks: a row's number is its digits in either.
            pub(super) fn regroup<D: Scalar, E: Cells, G2: AxisName, B2: AxisName>(
                arena: OnChips<X, D, Pair<m![G, Pe, Slot, B], E>>,
            ) -> OnChips<X, D, Pair<m![G2, Pe, Slot, B2], E>> {
                type Numbers<G, B> = Symbol<SizeOf<m![G, Pe, Slot, B]>>;
                let rows: OnChips<X, D, Pair<Numbers<G, B>, E>> = view::relabel(arena);
                view::relabel(rows)
            }

            pub(super) fn new() -> Self {
                Self {
                    codes: hbm(),
                    scales: hbm(),
                }
            }

            /// Copies every row to its place in the block of each of its choices.
            pub(super) fn place<R: AxisName, L: M>(
                &mut self,
                device: &mut Device,
                (codes, scales): &RowCodes<X, R>,
                at: (Stored<'_, X, i32, L>, Stored<'_, X, i32, L>),
            ) {
                type Copied = Packets<m![TopK, Hidden / 32], m![Hidden % 32]>;
                let copies = contramap::<
                    Routed<X, R, f8e4m3, m![TopK, Hidden]>,
                    { Transport::Direct(Tu::Main) },
                    Copied,
                    _,
                >(device, codes.view());
                flat_map::<
                    OnChips<X, f8e4m3, Pair<m![G, Pe, Slot, B], m![Hidden]>>,
                    Keyed<m![G, Pe, Slot, B], m![Hidden]>,
                    _,
                >(device, (self.codes.view_mut(), at.0, copies.view()));
                let copies = GroupScales::stamp::<X, R>(device, scales);
                flat_map::<
                    OnChips<X, f32, Pair<m![G, Pe, Slot, B], ScaleRow>>,
                    Keyed<m![G, Pe, Slot, B], ScaleRow>,
                    _,
                >(device, (self.scales.view_mut(), at.1, copies.view()));
            }
        }

        /// The experts of one group's blocks.
        pub(super) struct Members<'a, X: M + 'static> {
            weights: &'a Weights<'a, X, m![Expert]>,
            lives: &'a OnChips<X, i32, m![Group, Pe]>,
            group: usize,
            owners: SpmTensor<i32, X, m![2], m![1 # 4], m![Pe, Slot]>,
        }

        impl<'a, X: M + 'static> Members<'a, X> {
            pub(super) fn new(
                device: &mut Device,
                weights: &'a Weights<'a, X, m![Expert]>,
                plan: &'a Plan<X>,
                group: usize,
            ) -> Self {
                let owners = view::tile::<m![Group], 1, m![Group = 1 # Group, Pe, Slot], _>(
                    plan.owners.view(),
                    group,
                );
                let owners = contramap::<
                    SpmTensor<i32, X, m![2], m![1 # 4], m![Pe, Slot]>,
                    { Transport::Tdma },
                    (),
                    _,
                >(device, owners);
                Self {
                    weights,
                    lives: &plan.lives,
                    group,
                    owners,
                }
            }

            fn gather<Payload: M, C: M, Sl: M, E: M>(
                &self,
                device: &mut Device,
                table: &OnChips<X, f8e4m3, Pair<m![Expert], Payload>>,
            ) -> DmTensor<f8e4m3, X, C, Sl, E> {
                let live = view::tile::<m![Group], 1, m![Group = 1 # Group, Pe], _>(
                    self.lives.view(),
                    self.group,
                );
                flat_map::<DmTensor<f8e4m3, X, C, Sl, E>, Keyed<m![Expert], Payload>, _>(
                    device,
                    (table, &self.owners, live),
                )
            }

            pub(super) fn gate(&self, device: &mut Device) -> WideCodesDm<X> {
                self.gather(device, self.weights.gate.0)
            }

            pub(super) fn up(&self, device: &mut Device) -> WideCodesDm<X> {
                self.gather(device, self.weights.up.0)
            }

            pub(super) fn down(&self, device: &mut Device) -> DownCodesDm<X> {
                self.gather(device, self.weights.down.0)
            }
        }

        /// The weights' scales of every block, by group.
        pub(super) struct Scales<X: M + 'static> {
            gate: WideScalesDm<X>,
            up: WideScalesDm<X>,
            down: DownScalesDm<X>,
        }

        impl<X: M + 'static> Scales<X> {
            /// Lands those of all groups at once: a PE's live blocks are the first of its own.
            pub(super) fn new(
                device: &mut Device,
                weights: &Weights<'_, X, m![Expert]>,
                plan: &Plan<X>,
            ) -> Self {
                const { assert!(<WideScales as M>::SIZE == <DownScales as M>::SIZE) };
                type At = Pair<m![Pe], m![Group, Slot]>;
                let at: OnChips<X, i32, At> = {
                    let bytes = map(
                        device,
                        Map::<Lone<X, i32, m![Group, Pe, Slot]>>::words(|x| {
                            x.mul(const { (<WideScales as M>::SIZE * 4) as i32 })
                        }),
                        plan.owners.view(),
                    );
                    dma(device, &bytes)
                };
                Self {
                    gate: flat_map::<
                        DmTensor<f32, X, ClWide, SlWide, _>,
                        Keyed<m![Expert], WideScales>,
                        _,
                    >(
                        device, (weights.gate.1.view(), at.view(), plan.all.view())
                    ),
                    up: flat_map::<
                        DmTensor<f32, X, ClWide, SlWide, _>,
                        Keyed<m![Expert], WideScales>,
                        _,
                    >(
                        device, (weights.up.1.view(), at.view(), plan.all.view())
                    ),
                    down: flat_map::<
                        DmTensor<f32, X, ClDown, SlDown, _>,
                        Keyed<m![Expert], DownScales>,
                        _,
                    >(
                        device, (weights.down.1.view(), at.view(), plan.all.view())
                    ),
                }
            }
        }

        /// A group's rows, and its gate, up and down weights.
        pub(super) type Operands<X, B> =
            (Landed<X, B>, WideCodesDm<X>, WideCodesDm<X>, DownCodesDm<X>);

        /// Blocks of one size: their plan, and the arena that holds their rows from group `AT` on.
        pub(super) struct Groups<'a, X: M + 'static, G: AxisName, B: AxisName, const AT: usize> {
            pub weights: &'a Weights<'a, X, m![Expert]>,
            pub plan: &'a Plan<X>,
            pub scales: &'a Scales<X>,
            pub filled: &'a Filled<X, G, B>,
        }

        /// A group whose down projection is left, and what the next one has landed.
        pub(super) struct Turn<'a, X: M + 'static, B: AxisName> {
            act: Moved<X, B>,
            down: DownCodesDm<X>,
            next: Landed<X, B>,
            next_gate: WideCodesDm<X>,
            members: Members<'a, X>,
        }

        impl<'a, X: M + 'static, G: AxisName, B: AxisName, const AT: usize> Groups<'a, X, G, B, AT> {
            /// The groups that hold a block past the first `FEW`.
            pub(super) fn past<const FEW: usize>(&self) -> usize {
                const {
                    assert!(
                        (FEW == 1 || FEW == 2) && G::SIZE > AT + FEW && G::SIZE - AT <= Group::SIZE
                    )
                };
                let left = match FEW {
                    1 => RowPlan::extent::<m![Block], 1, _>(&self.plan.total),
                    _ => RowPlan::extent::<m![Block], { LANES + 1 }, _>(&self.plan.total),
                };
                (left / LANES).min(const { G::SIZE - AT - FEW })
            }

            pub(super) fn members(&self, device: &mut Device, group: usize) -> Members<'a, X> {
                Members::new(device, self.weights, self.plan, group)
            }

            /// Lands a group's rows.
            pub(super) fn rows(&self, device: &mut Device, group: usize) -> Landed<X, B> {
                type One<G, B, E> = m![G = 1 # ({ Symbol<G> }), Pe, Slot, B, { E }];
                Landed {
                    codes: dma(
                        device,
                        view::tile::<m![G], 1, One<G, B, m![Hidden]>, _>(
                            self.filled.codes.view(),
                            group + AT,
                        ),
                    ),
                    scales: dma(
                        device,
                        view::tile::<m![G], 1, One<G, B, ScaleRow>, _>(
                            self.filled.scales.view(),
                            group + AT,
                        ),
                    ),
                }
            }

            fn project(
                &self,
                device: &mut Device,
                held: &Held<X, B>,
                codes: WideCodesDm<X>,
                (scales, group): (&WideScalesDm<X>, usize),
            ) -> Sums<X, B> {
                let scales = BlockExperts::by_block::<X, _, _>(device, scales, group);
                held.expand(device, &codes, &scales)
            }

            /// Runs `group` up to the move of its activations, while the next one's rows and gate land.
            pub(super) fn open(
                &self,
                device: &mut Device,
                group: usize,
                (rows, gate, up, down): Operands<X, B>,
            ) -> Turn<'a, X, B> {
                let held = Held::<X, B>::new(device, &rows);
                drop(rows);
                let gated = self.project(device, &held, gate, (&self.scales.gate, group));
                let members = self.members(device, group + 1);
                let next = self.rows(device, group + 1);
                let next_gate = members.gate(device);
                let upped = self.project(device, &held, up, (&self.scales.up, group));
                drop(held);
                Turn {
                    act: BlockExperts::activate::<X, B>(device, gated, upped),
                    down,
                    next,
                    next_gate,
                    members,
                }
            }

            /// Finishes `group`, and gives the next one's operands.
            pub(super) fn close(
                &self,
                device: &mut Device,
                group: usize,
                turn: Turn<'_, X, B>,
                out: &mut Arena<X, G, B>,
            ) -> Operands<X, B> {
                let next_up = turn.members.up(device);
                self.store(device, group, turn.act, turn.down, out);
                (
                    turn.next,
                    turn.next_gate,
                    next_up,
                    turn.members.down(device),
                )
            }

            /// Runs the last group.
            pub(super) fn finish(
                &self,
                device: &mut Device,
                group: usize,
                (rows, gate, up, down): Operands<X, B>,
                out: &mut Arena<X, G, B>,
            ) {
                let held = Held::<X, B>::new(device, &rows);
                drop(rows);
                let gated = self.project(device, &held, gate, (&self.scales.gate, group));
                let upped = self.project(device, &held, up, (&self.scales.up, group));
                drop(held);
                let act = BlockExperts::activate::<X, B>(device, gated, upped);
                self.store(device, group, act, down, out);
            }

            /// Projects a group's activations back and stores its rows.
            fn store(
                &self,
                device: &mut Device,
                group: usize,
                act: Moved<X, B>,
                down: DownCodesDm<X>,
                out: &mut Arena<X, G, B>,
            ) {
                let scales = BlockExperts::by_block::<X, _, _>(device, &self.scales.down, group);
                let rows: Outs<X, B> = BlockExperts::reduce::<X, B>(device, act, &down, &scales);
                let place =
                    view::tile::<m![G], 1, m![G = 1 #{!} ({ Symbol<G> }), Pe, Slot, B, Hidden], _>(
                        out.view_mut(),
                        group + AT,
                    );
                put(device, rows.view(), place);
            }
        }

        /// Rows quantized in groups under a scale each.
        pub(crate) struct GroupScales;

        impl GroupScales {
            pub(super) fn encode<X: M + 'static, R: AxisName>(
                device: &mut Device,
                rows: Routed<X, R, bf16, m![Hidden]>,
            ) -> RowCodes<X, R> {
                let rows: Routed<X, R, bf16, m![Span, Hidden % 128]> = view::relabel(rows);
                let (codes, scales) =
                    BlockExperts::quantize::<X, _, _, m![Span], Hidden>(device, rows.view());
                (view::relabel(codes), view::relabel(scales))
            }

            /// A row's scales for each of its choices.
            fn stamp<X: M + 'static, R: AxisName>(
                device: &mut Device,
                scales: &Routed<X, R, f32, m![Hidden / 128]>,
            ) -> Routed<X, R, f32, Pair<m![TopK], ScaleRow>> {
                type Side = m![Hidden % 256 / 128];
                type Each = m![TopK, Hidden / 256, Quad];
                type Copied = Packets<Each, m![{ Side } # 8], Side, Each, Side>;
                contramap::<
                    Routed<X, R, f32, Pair<m![TopK], ScaleRow>>,
                    { Transport::Direct(Tu::Main) },
                    Copied,
                    _,
                >(device, scales.view())
            }
        }
    }

    pub mod mixture {
        //! A wave of rows through its experts, on two chips that hold half of every expert's width each.

        use crate::tensor::hbm;
        use crate::tensor::view;
        use core::marker::PhantomData;

        use crate::tensor::prelude::*;

        use super::super::super::arithmetic::Pointwise;
        use super::super::super::transpose::Transpose;
        use super::super::super::weighted::WeightedSum;
        use super::blocks::Weights;
        use super::groups::{Arena, Filled, GroupScales, Groups, Members, Offsets, Scales};
        use super::route::{Chosen, HalfOf, Live, Numbers, Ranked, Routed, Router, Routing};
        use super::shared::{Fp8Wide, Landed, SharedExpert};
        use super::{Eight, Expert, Group, Hidden, MaxRows, OnChips, Pe, Slot, Stored, TopK};
        use crate::primitives::contramap::Permute;
        use crate::primitives::contramap::moves::dma;
        use crate::primitives::order::Packets;
        use crate::primitives::{Keyed, Transport, contramap, flat_map};

        /// Features of a slice that sums a wave's choices: the rows of a cluster fill its slices.
        #[derive(Clone, Debug)]
        pub(super) struct WidthOf<R>(PhantomData<fn() -> R>);

        impl<R: AxisName> AxisName for WidthOf<R> {
            const NAME: Ident = Ident::new("WidthOf");
            const SIZE: usize = if R::SIZE < 128 { 256 } else { R::SIZE * 4 };
        }

        /// The slices of a row there.
        #[derive(Clone, Debug)]
        struct PartsOf<X, R>(PhantomData<fn() -> (X, R)>);

        impl<X: M + 'static, R: AxisName> AxisName for PartsOf<X, R> {
            const NAME: Ident = Ident::new("PartsOf");
            const SIZE: usize = Hidden::SIZE / WidthOf::<R>::SIZE;
        }

        type SumCluster<R> = m![R / ({ Symbol<HalfOf<R>> })];
        type SumSlice<R, Part> = m![[R % ({ Symbol<HalfOf<R>> }), { Part }] # 256];
        type OfRow<R> = m![Hidden / ({ Symbol<WidthOf<R>> })];
        pub(super) type InSlice<R> = m![Hidden % ({ Symbol<WidthOf<R>> })];
        type Sums<X, R, D, E> = DmTensor<D, X, SumCluster<R>, SumSlice<R, OfRow<R>>, E>;
        pub(super) type SumsVrf<X, R, E> =
            VrfTensor<f32, X, SumCluster<R>, SumSlice<R, OfRow<R>>, E>;
        /// Rows by the slices that sum them.
        pub(super) type Rows<X, R> = Sums<X, R, bf16, InSlice<R>>;
        /// What each of a row's choices gave it.
        pub(super) type Shares<X, R> = Sums<X, R, bf16, m![TopK, { InSlice<R> }]>;
        /// The experts of a wave of rows, by blocks of rows that share one.
        pub struct BlockwiseMoe<X>(PhantomData<fn() -> X>);

        impl<X: M + 'static> BlockwiseMoe<X> {
            /// The weighted experts of a wave's live rows, in blocks of `ROWS` rows, `B`, and the shared
            /// one added to them, which holds `Own` rows a group of slices.
            pub(super) fn wave<
                R: AxisName,
                Own: AxisName,
                B: AxisName,
                Ranks: Ranked<X, R>,
                E: M,
                const ROWS: usize,
            >(
                device: &mut Device,
                (rows, live): (Stored<'_, X, bf16, E>, &Live<'_, X>),
                router: &OnChips<X, bf16, m![Expert, Hidden]>,
                weights: &Weights<'_, X, m![Expert]>,
                shared: &SharedExpert<'_, X>,
                numbers: &Numbers<'_, X>,
            ) -> Rows<X, R> {
                const { assert!(B::SIZE == ROWS) };
                type First<R> = m![MaxRows / ({ Symbol<R> })];
                let logits = if const { R::SIZE >= 64 } {
                    let router = Router::<X, R>::new(device, router);
                    let rows = Router::<X, R>::land(device, rows.clone());
                    router.score(device, &rows)
                } else {
                    Routing::score::<X, R, _>(device, rows.clone(), router)
                };
                let experts = Routing::count_experts::<X, R, Expert>(device, numbers.counts);
                // The picks leave the transfers idle for about as long as these take.
                let mix = shared.land_mix::<R, Own>(device);
                let gate_own = Fp8Wide::land::<X, R, Own>(device, shared.gate);
                let (ids, choices) =
                    Routing::pick_of::<X, R, Expert, TopK, TopK>(device, &logits, &experts);
                drop((logits, experts));
                let own = view::tile::<
                    First<R>,
                    1,
                    m![{ First<R> } = 1 # ({ First<R> }), MaxRows % ({ Symbol<R> }), Eight],
                    _,
                >(numbers.lanes.view(), 0);
                let own =
                    view::relabel::<HbmTensorView<_, X, m![1 # ({ First<R> }), R, Eight]>, _>(own);
                let ids = Routing::mask_past::<X, R, _>(device, &ids, own, live);
                let ids: OnChips<X, i32, m![R, TopK]> = dma(device, &ids);
                let choices: OnChips<X, f32, m![R, TopK]> = dma(device, &choices);
                let chosen = Chosen::new(device, &ids, numbers);
                // The rows land while the plan computes, and are put in FP8 beside the first weights.
                let routed: Routed<X, R, bf16, m![Hidden]> = dma(device, rows.clone());
                let own_rows = SharedExpert::<X>::rows::<R, Own, _>(device, rows);
                let up_own = Fp8Wide::land::<X, R, Own>(device, shared.up);
                let down_own = shared.land_down::<R, Own>(device);
                let (plan, base) = chosen.plan_blocks::<ROWS>(device);

                let members = Members::new(device, weights, &plan, 0);
                let gate = members.gate(device);
                let up = members.up(device);
                let codes = GroupScales::encode::<X, R>(device, routed);
                let own = Landed::<X, R, Own> {
                    mix,
                    gate: gate_own,
                    up: up_own,
                    down: down_own,
                };
                let places = chosen.places::<Ranks>(device, &base);
                drop((chosen, base));
                let at = Offsets::<X, R>::new::<ROWS>(device, &places);
                drop(places);
                let scales = Scales::new(device, weights, &plan);
                let mut filled = Filled::<X, Group, B>::new();
                filled.place::<R, _>(device, &codes, (at.codes.view(), at.scales.view()));
                drop(codes);

                let groups = Groups::<X, Group, B, 0> {
                    weights,
                    plan: &plan,
                    scales: &scales,
                    filled: &filled,
                };
                let first = groups.rows(device, 0);
                let mut operands = (first, gate, up, members.down(device));
                let mut out: Arena<X, Group, B> = hbm();
                let last = groups.past::<1>();
                // The shared expert runs while the second group's weights land, if there is one.
                let moved = own.open(device, own_rows);
                let shared = if last == 0 {
                    let shared = own.close(device, moved);
                    groups.finish(device, 0, operands, &mut out);
                    shared
                } else {
                    let turn = groups.open(device, 0, operands);
                    let shared = own.close(device, moved);
                    operands = groups.close(device, 0, turn, &mut out);
                    for group in 0..groups.past::<2>() {
                        let turn = groups.open(device, group + 1, operands);
                        operands = groups.close(device, group + 1, turn, &mut out);
                    }
                    groups.finish(device, last, operands, &mut out);
                    shared
                };
                let shared = MixtureSum::term::<X, R, _>(device, shared.view());
                let shares = flat_map::<Shares<X, R>, Keyed<m![Group, Pe, Slot, B], m![Hidden]>, _>(
                    device,
                    (&out, &at.rows),
                );
                MixtureSum::combine::<X, R, _>(device, &shares, choices.view(), &shared)
            }
        }

        /// The weighted sum of a row's experts.
        pub(crate) struct MixtureSum;

        impl MixtureSum {
            /// The shared expert's rows in the registers of [`combine`].
            pub(super) fn term<X: M + 'static, R: AxisName, E: M>(
                device: &mut Device,
                shared: Stored<'_, X, bf16, E>,
            ) -> SumsVrf<X, R, InSlice<R>> {
                let shared: Rows<X, R> = dma(device, shared);
                contramap::<SumsVrf<X, R, InSlice<R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    shared.view(),
                )
            }

            /// Each row's weighted sum of its choices and the shared rows (chip-local half, before
            /// all-reduce).
            pub(super) fn combine_local<X: M + 'static, R: AxisName, E: M>(
                device: &mut Device,
                shares: &Shares<X, R>,
                choices: Stored<'_, X, f32, E>,
                shared: &SumsVrf<X, R, InSlice<R>>,
            ) -> Rows<X, R> {
                type Alike<X, R> = SumSlice<R, m![8 = ({ Symbol<PartsOf<X, R>> })]>;
                let choices: DmTensor<f32, X, SumCluster<R>, Alike<X, R>, m![TopK]> =
                    dma(device, choices);
                let choices: Sums<X, R, f32, m![TopK]> = view::relabel(choices);
                let choices = Transpose::unpack::<8, _, _, _, _, m![TopK]>(device, &choices);
                type Each = Packets<m![TopK], m![1 # 8]>;
                let choices = contramap::<
                    SumsVrf<X, R, m![TopK, 1 # 8]>,
                    { Transport::Direct(Tu::Sub) },
                    Each,
                    _,
                >(device, choices.view());
                WeightedSum::sum_choices(device, shares, &choices, shared)
            }

            /// Each row's weighted sum of its choices, the shared rows and the other chip's half.
            pub(super) fn combine<X: M + 'static, R: AxisName, E: M>(
                device: &mut Device,
                shares: &Shares<X, R>,
                choices: Stored<'_, X, f32, E>,
                shared: &SumsVrf<X, R, InSlice<R>>,
            ) -> Rows<X, R> {
                let own: Rows<X, R> =
                    MixtureSum::combine_local::<X, R, E>(device, shares, choices, shared);
                let peer = if const { R::SIZE >= 256 } {
                    let sent: OnChips<X, bf16, m![R, Hidden]> = dma(device, &own);
                    let crossed = contramap::<
                        OnChips<X, bf16, m![R, Hidden]>,
                        { Transport::Pdma },
                        Permute<{ &[1, 0] }>,
                        _,
                    >(device, &sent);
                    dma(device, &crossed)
                } else {
                    contramap::<Rows<X, R>, { Transport::Tdma }, Permute<{ &[1, 0] }>, _>(
                        device, &own,
                    )
                };
                Pointwise::add(device, (&own, &peer))
            }
        }
    }

    pub mod plan {
        //! Where routed rows go, computed on the device: how many rows each target gets, the blocks of rows
        //! they fill, and each row's place in them. Slice `e` holds the counts of target `e`.

        use crate::primitives::contract::LaneMode;
        use crate::primitives::order::Lanes as _;
        use crate::primitives::tag;
        use crate::primitives::tag::Guard;
        use crate::tensor::dm;
        use crate::tensor::layout::Cells;
        use crate::tensor::view;
        use core::marker::PhantomData;

        use crate::tensor::prelude::*;

        use super::super::super::recurrent::Repeated;
        use super::super::super::transpose::Transpose;
        use crate::primitives::order::{Dense, Packets, Turned};
        use crate::primitives::reduce::{Along, Dealt, Slices};
        use crate::primitives::{
            Contract, Map, Reduce, Transport, contract, contramap, map, reduce,
        };
        use crate::tensor::layout::Flat;

        axes![In16 = 16, In32 = 32, Out32 = 32];

        /// The blocks of `N` rows of `R`.
        #[derive(Clone, Debug)]
        pub(crate) struct Blocks<R, const N: usize = 32>(PhantomData<fn() -> R>);

        impl<R: AxisName, const N: usize> AxisName for Blocks<R, N> {
            const NAME: Ident = Ident::new("Blocks");
            const SIZE: usize = R::SIZE / N;
        }

        /// The rows `R` that count the picks of those before them.
        #[derive(Clone, Debug)]
        pub(crate) struct Later<R>(PhantomData<fn() -> R>);

        impl<R: AxisName> AxisName for Later<R> {
            const NAME: Ident = Ident::new("Later");
            const SIZE: usize = R::SIZE;
        }

        /// `N` of the rows `R`, or all of fewer.
        #[derive(Clone, Debug)]
        struct AtMost<R, const N: usize>(PhantomData<fn() -> R>);

        impl<R: AxisName, const N: usize> AxisName for AtMost<R, N> {
            const NAME: Ident = Ident::new("AtMost");
            const SIZE: usize = if R::SIZE < N { R::SIZE } else { N };
        }

        type OfBlocks<R> = m![{ Symbol<Blocks<R>> }];
        /// A [`triangle`] in registers.
        pub(crate) type Triangle<X, C, S, I, J> = TrfTensor<bf16, X, C, S, m![I % 8], m![I / 8, J]>;

        pub(crate) type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;
        /// One value a slice, in data memory and in registers.
        pub(crate) type One<X, C, S> = DmTensor<i32, X, C, S, m![1 # 8]>;
        pub(crate) type Held<X, C, S> = VrfTensor<i32, X, C, S, m![1 # 8]>;

        pub(crate) type FlatE<E> = m![{ Symbol<Flat<E>> }];
        pub(crate) type Eights<E> = Packets<m![{ E } / 8], m![{ E } % 8]>;
        pub(crate) type Alone<R> = Packets<R, m![1 # 8]>;
        /// The first `N` of the positions `P`.
        type Head<P, N> = m![P / ({ Symbol<N> }) = 1 # (P / ({ Symbol<N> })), P % ({ Symbol<N> })];

        /// The values that pass the first comparison of a pass, and those that do not.
        pub(crate) const HIT: Guard = Guard::set(0);
        pub(crate) const MISS: Guard = Guard::clear(0);

        /// The values that pass the second comparison.
        pub(super) const SECOND: Guard = Guard::set(1);

        /// Counts and places of the rows that chose an expert.
        pub(crate) struct RowPlan;

        impl RowPlan {
            /// How many of a slice's choices are its `target`.
            pub(crate) fn histogram<X: M, C: M, S: M, E: Cells>(
                device: &mut Device,
                choices: &Dm<i32, X, C, S, E>,
                target: &Held<X, C, S>,
            ) -> One<X, C, S> {
                let choices = view::flatten(choices.view());
                let distance =
                    RowPlan::apart::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8], _, _, _, _>(
                        device, choices, target,
                    );
                reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Sum },
                        One<X, C, S>,
                        Along<Flat<E>, Eights<FlatE<E>>, m![1]>,
                    >::words(
                        |x| x.and(0).or(tag::imm(HIT, 1)).fours(), |sum| sum.pad()
                    )
                    .tagged(tag::only(Cmp::Equal(0))),
                    distance.view(),
                )
            }

            /// The blocks of `B` rows that a count above `MIN` fills, none for any other.
            pub(crate) fn block_count<const B: usize, const MIN: usize, X: M, C: M, S: M, E: M>(
                device: &mut Device,
                counts: &Dm<i32, X, C, S, E>,
            ) -> Dm<i32, X, C, S, E> {
                const { assert!(B.is_power_of_two()) };
                map(
                    device,
                    Map::<Dm<i32, X, C, S, E>>::tagged(tag::only(Cmp::Greater(MIN as i32)), |x| {
                        x.and(tag::imm(MISS, 0))
                            .add(tag::imm(HIT, B as i32 - 1))
                            .sar(const { B.trailing_zeros() as i32 })
                    }),
                    counts.view(),
                )
            }

            /// One block of `MAX` rows for a count of one to `MAX`, none for any other.
            pub(crate) fn block_within<const MAX: usize, X: M, C: M, S: M, E: M>(
                device: &mut Device,
                counts: &Dm<i32, X, C, S, E>,
            ) -> Dm<i32, X, C, S, E> {
                map(
                    device,
                    Map::<Dm<i32, X, C, S, E>>::tagged(tag::only(Cmp::Greater(MAX as i32)), |x| {
                        x.min(tag::two_imm((HIT, 0), (MISS, 1)))
                    }),
                    counts.view(),
                )
            }

            /// The sum of the counts of the targets before each slice's: `ids` counts up on every slice,
            /// under a name that is not the slices', and `own` is the slice's.
            pub(crate) fn bases<A: AxisName, X: M, C: M>(
                device: &mut Device,
                ids: &Dm<i32, X, C, m![A], FlatE<m![A]>>,
                own: &Held<X, C, m![A]>,
                counts: &Held<X, C, m![A]>,
            ) -> One<X, C, m![A]> {
                type Later<A> = FlatE<m![A]>;
                let bases = reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Sum },
                        One<X, C, Later<A>>,
                        Slices<Alone<Later<A>>, Dealt<m![1]>>,
                    >::dealt::<i32, _, _, _, _, _, _>(|x| {
                        x.rsub(own).shr1(31).mul(counts)
                    }),
                    ids.view(),
                );
                view::relabel(bases)
            }

            /// The first row of a count's blocks of two sizes, of `[MIN, WIDE, NARROW, AT]`: `WIDE` rows a
            /// block from `wide` on above `MIN`, else `NARROW` rows a block from `narrow` on, behind row
            /// `AT`.
            pub(crate) fn two_bases<const OF: [usize; 4], X: M, C: M, S: M>(
                device: &mut Device,
                count: &One<X, C, S>,
                (wide, narrow): (&Held<X, C, S>, &Held<X, C, S>),
            ) -> One<X, C, S> {
                map(
                    device,
                    Map::<One<X, C, S>, Alone<m![1]>>::tagged(
                        tag::only(Cmp::Greater(OF[0] as i32)),
                        |x| {
                            x.and(0)
                                .or(tag::reg(HIT, wide))
                                .add(tag::reg(MISS, narrow))
                                .mul(tag::two_imm((HIT, OF[1] as i32), (MISS, OF[2] as i32)))
                                .plus(tag::two_imm((HIT, 0), (MISS, OF[3] as i32)))
                        },
                    ),
                    count.view(),
                )
            }

            /// The live rows of each run of `N` that begins at `starts`, of `total`.
            pub(crate) fn run_lengths<const N: usize, X: M, C: M, S: M, E: M>(
                device: &mut Device,
                starts: &Dm<i32, X, C, S, E>,
                total: &Held<X, C, S>,
            ) -> Dm<i32, X, C, S, E> {
                map(
                    device,
                    Map::<Dm<i32, X, C, S, E>>::words(|x| {
                        x.rsub(total).max(0).min(const { N as i32 })
                    }),
                    starts.view(),
                )
            }

            /// The target of every block: how many targets' blocks end at or before it.
            pub(crate) fn owners<X: M, C: M, S: M, To: M, G: AxisName>(
                device: &mut Device,
                blocks: &Dm<i32, X, C, S, m![G]>,
                end: &Held<X, C, S>,
            ) -> Dm<i32, X, C, To, m![G]> {
                let later = reduce(
                    device,
                    Reduce::<{ ReduceOp::Sum }, Dm<i32, X, C, To, m![G]>, Slices<Eights<m![G]>>>::dealt::<
                        i32,
                        _,
                        _,
                        _,
                        _,
                        _,
                        _,
                    >(|x| x.sub(end).shr1(31)),
                    blocks.view(),
                );
                map(
                    device,
                    Map::<Dm<i32, X, C, To, m![G]>>::words(|x| {
                        x.rsub(const { S::SIZE as i32 })
                            .min(const { S::SIZE as i32 - 1 })
                    }),
                    later.view(),
                )
            }

            /// The rows ahead of each row that also chose a slice's `target`, at most 128 of them: the
            /// product of the rows' picks and a [`triangle`] of `STEP` 1. The engine's running sum does not
            /// end on a chip.
            pub(crate) fn rank<R: AxisName, K: AxisName, X: M, C: M, S: Cells>(
                device: &mut Device,
                choices: &Dm<i32, X, C, S, m![R, K]>,
                target: &Held<X, C, S>,
                before: &Triangle<X, C, S, Later<R>, R>,
            ) -> Dm<i32, X, C, S, m![R]> {
                const { assert!(R::SIZE <= 128) };
                let picks = RowPlan::picks(device, choices, target);
                let ahead = RowPlan::ahead(device, &picks, before);
                let ahead = view::relabel::<DmTensorView<_, X, C, S, m![R]>, _>(ahead.view());
                map(
                    device,
                    Map::<Dm<i32, X, C, S, m![R]>, Eights<m![R]>>::on(|x| x.to_fixed(31)),
                    ahead,
                )
            }

            /// `[I, J]` ones where `j < i * STEP`, zeros elsewhere, from positions that count up from zero.
            pub(crate) fn triangle<
                const STEP: usize,
                X: M,
                C: M,
                S: Cells,
                P: AxisName,
                I: AxisName,
                J: AxisName,
            >(
                device: &mut Device,
                positions: &Dm<i32, X, C, S, m![P]>,
            ) -> Dm<bf16, X, C, S, m![I, J]> {
                const {
                    assert!(I::SIZE.is_multiple_of(8) && J::SIZE.is_multiple_of(8));
                    assert!(P::SIZE.is_multiple_of(I::SIZE) && P::SIZE.is_multiple_of(J::SIZE));
                }
                type Within<P, N> = m![P % ({ Symbol<N> })];
                type Starts<P, I> = Packets<
                    m![{ Within<P, I> } / 8],
                    m![{ Within<P, I> } % 8],
                    Turned<Within<P, I>, m![1 # 8]>,
                >;
                type Entries<P, I, J> =
                    Packets<m![I, { Within<P, J> } / 8], m![{ Within<P, J> } % 8]>;
                let starts = map(
                    device,
                    Map::<Dm<i32, X, C, S, m![{ Within<P, I> }, 1 # 8]>, Starts<P, I>>::words(
                        |x| x.mul(STEP as i32),
                    ),
                    view::tile::<m![P / ({ Symbol<I> })], 1, Head<P, I>, _>(positions.view(), 0),
                );
                let starts: Dm<i32, X, C, S, m![I, 1 # 8]> = view::relabel(starts);
                let starts = contramap::<
                    VrfTensor<i32, X, C, S, m![I, 1 # 8]>,
                    { Transport::Direct(Tu::Sub) },
                    Alone<m![I]>,
                    _,
                >(device, starts.view());
                // The sign bit of `j - start` is the entry.
                let ones = map(
                    device,
                    Map::<Dm<bf16, X, C, S, m![I, { Within<P, J> }]>, Entries<P, I, J>>::words(
                        |x| x.sub(&starts).shr1(31).from_fixed(31),
                    ),
                    view::tile::<m![P / ({ Symbol<J> })], 1, Head<P, J>, _>(positions.view(), 0),
                );
                view::relabel(ones)
            }

            /// [`rank`] of more rows by two smaller products: the picks before a row in its block of 32
            /// rows, and those of the blocks before, counted by 16 rows: a [`triangle`] of `STEP` 2.
            pub(crate) fn rank_blocks<
                R: AxisName,
                K: AxisName,
                X: M + 'static,
                C: M + 'static,
                S: Cells,
            >(
                device: &mut Device,
                choices: &Dm<i32, X, C, S, m![R, K]>,
                target: &Held<X, C, S>,
                (in_block, by_block): (
                    &Triangle<X, C, S, Out32, In32>,
                    &Triangle<X, C, S, Later<Blocks<R>>, Blocks<R, 16>>,
                ),
            ) -> Dm<i32, X, C, S, m![R]> {
                const { assert!(R::SIZE.is_multiple_of(256)) };
                type Grid<D, X, C, S, R, L> = Dm<D, X, C, S, m![{ OfBlocks<R> }, { L }]>;
                let picks = RowPlan::picks(device, choices, target);
                type Halves<R> = m![{ Symbol<Blocks<R, 16>> }];
                type InHalf<R> = Packets<m![{ Halves<R> }, In16 / 8], m![In16 % 8]>;
                let halves = view::relabel::<DmTensorView<_, X, C, S, m![{ Halves<R> }, In16]>, _>(
                    picks.view(),
                );
                // At most 16: exact in BF16.
                let counts = reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Sum },
                        Dm<bf16, X, C, S, Halves<R>>,
                        Along<In16, InHalf<R>, Halves<R>, Dense>,
                    >::on(|x| x.fours(), |sum| sum.pad()),
                    halves,
                );
                let ahead = RowPlan::ahead(device, &counts, by_block);
                let ahead: Dm<f32, X, C, S, OfBlocks<R>> = view::relabel(ahead);
                let picks: Grid<bf16, X, C, S, R, m![In32]> = view::relabel(picks);
                let within = contract(
                    device,
                    Contract::<Grid<f32, X, C, S, R, m![Out32]>>::new(),
                    (in_block, &picks),
                );
                let ahead = Transpose::unpack::<8, _, _, _, _, OfBlocks<R>>(device, &ahead);
                let ahead = contramap::<
                    VrfTensor<f32, X, C, S, m![{ OfBlocks<R> }, 1 # 8]>,
                    { Transport::Direct(Tu::Sub) },
                    Alone<OfBlocks<R>>,
                    _,
                >(device, ahead.view());
                type OfBlock<R> = Packets<m![{ OfBlocks<R> }, Out32 / 8], m![Out32 % 8]>;
                let rank = map(
                    device,
                    Map::<Grid<i32, X, C, S, R, m![Out32]>, OfBlock<R>>::on(|x| {
                        x.fours().add(&ahead).eights().to_fixed(31)
                    }),
                    within.view(),
                );
                view::relabel(rank)
            }

            /// As [`slots`] of blocks of one row, by row: `base + rank` of each of a row's choices, and -1
            /// for a choice of none.
            pub(crate) fn row_slots<R: AxisName, K: AxisName, X: M, C: M, S: M, To: M>(
                device: &mut Device,
                choices: &Dm<i32, X, C, S, m![R, K]>,
                target: &Held<X, C, S>,
                rank: &Dm<i32, X, C, S, m![R]>,
                base: &Held<X, C, S>,
            ) -> Dm<i32, X, C, To, m![R, K]> {
                type Loads<R> = m![R / ({ Symbol<AtMost<R, 128>> })];
                type Rows<R> = m![R % ({ Symbol<AtMost<R, 128>> })];
                type Part<R, E> = m![{ Loads<R> } = 1 # ({ Loads<R> }), { Rows<R> }, { E }];
                type Place<R, E> = m![{ Loads<R> } = 1 #{!} ({ Loads<R> }), { Rows<R> }, { E }];
                type OfRow<R, K> = Packets<m![{ R }, K / 8], m![K % 8]>;
                type Spread<R> = Packets<m![R / 8], m![R % 8], Turned<m![R], m![1 # 8]>>;
                let slot = map(
                    device,
                    Map::<Dm<i32, X, C, S, m![R, 1 # 8]>, Spread<R>>::words(|x| x.add(base)),
                    rank.view(),
                );
                let distance = RowPlan::apart::<m![R, K / 8], m![K % 8], _, _, _, _>(
                    device,
                    choices.view(),
                    target,
                );
                // One reduction covers every load: its latency over the slices is far above a load's pass.
                let mut own: Dm<i32, X, C, S, m![R, K]> = dm();
                #[unroll]
                for at in 0..const { R::SIZE / AtMost::<R, 128>::SIZE } {
                    let slot = contramap::<
                        VrfTensor<i32, X, C, S, m![{ Rows<R> }, 1 # 8]>,
                        { Transport::Direct(Tu::Sub) },
                        Alone<Rows<R>>,
                        _,
                    >(
                        device,
                        view::tile::<Loads<R>, 1, Part<R, m![1 # 8]>, _>(slot.view(), at),
                    );
                    map(
                        device,
                        Map::<Dm<i32, X, C, S, Place<R, m![K]>>, OfRow<Rows<R>, K>>::tagged(
                            tag::only(Cmp::Equal(0)),
                            |x| {
                                x.and(tag::two_imm((HIT, 0), (MISS, -1)))
                                    .or(tag::reg(HIT, &slot))
                                    .min(tag::two_imm((MISS, -1), (HIT, i32::MAX)))
                            },
                        ),
                        (
                            view::tile::<Loads<R>, 1, Part<R, m![K]>, _>(distance.view(), at),
                            view::tile::<Loads<R>, 1, Place<R, m![K]>, _>(own.view_mut(), at),
                        ),
                    );
                }
                reduce(
                    device,
                    Reduce::<{ ReduceOp::Max }, Dm<i32, X, C, To, m![R, K]>, Slices<OfRow<m![R], K>>>::new(
                    ),
                    own.view(),
                )
            }

            /// What a stored count, at most `Max::SIZE`, holds past its first `SKIP`, as a loop bound.
            pub(crate) fn extent<Max: M, const SKIP: usize, X: M>(
                count: &HbmTensor<i32, X, m![1]>,
            ) -> usize {
                // Signed: a count may be under `SKIP`.
                let left = count.extent::<Max>() as i32 - SKIP as i32;
                if left > 0 { left as usize } else { 0 }
            }

            /// One for each row that chose a slice's `target`, else zero.
            fn picks<R: AxisName, K: AxisName, X: M, C: M, S: M>(
                device: &mut Device,
                choices: &Dm<i32, X, C, S, m![R, K]>,
                target: &Held<X, C, S>,
            ) -> Dm<bf16, X, C, S, m![R]> {
                type OfRow<R, K> = Packets<m![R, K / 8], m![K % 8]>;
                let distance = RowPlan::apart::<m![R, K / 8], m![K % 8], _, _, _, _>(
                    device,
                    choices.view(),
                    target,
                );
                type Whole<R, K> = Along<K, OfRow<R, K>, m![R], Dense>;
                let picks = reduce(
                    device,
                    Reduce::<{ ReduceOp::Sum }, Dm<i32, X, C, S, m![R]>, Whole<R, K>>::words(
                        |x| x.and(0).or(tag::imm(HIT, 1)).fours(),
                        |sum| sum.pad(),
                    )
                    .tagged(tag::only(Cmp::Equal(0))),
                    distance.view(),
                );
                map(
                    device,
                    Map::<Dm<bf16, X, C, S, m![R]>, Eights<m![R]>>::words(|x| x.from_fixed(31)),
                    picks.view(),
                )
            }

            /// The picks of the rows `R` that a [`triangle`] counts for each of `L`.
            fn ahead<R: AxisName, L: AxisName, X: M, C: M, S: M>(
                device: &mut Device,
                picks: &Dm<bf16, X, C, S, m![R]>,
                before: &Triangle<X, C, S, L, R>,
            ) -> Dm<f32, X, C, S, m![L]> {
                // A fetched packet of rows meets every eight of `L`, so the steps repeat what the fetch
                // reads.
                type Before<R, L> = Repeated<
                    m![R / 16],
                    m![R % 16],
                    m![R / ({ Symbol<AtMost<R, 32>> }), L / 8],
                    m![R % ({ Symbol<AtMost<R, 32>> })],
                    m![1],
                    m![L / 8],
                    m![L / 8],
                    m![L % 8],
                >;
                let all = LaneMode::Interleaved;
                contract(
                    device,
                    Contract::<
                        Dm<f32, X, C, S, m![L]>,
                        { Transport::Direct(Tu::Main) },
                        Before<R, L>,
                    >::then(all, |sums| sums.plain()),
                    (picks.view(), before, ()),
                )
            }

            /// How far each value is past `from`, held at the bounds of an I32.
            fn apart<Time: M, Packet: M, X: M, C: M, S: M, E: M>(
                device: &mut Device,
                values: DmTensorView<'_, i32, X, C, S, E>,
                from: &Held<X, C, S>,
            ) -> Dm<i32, X, C, S, E> {
                map(
                    device,
                    Map::<Dm<i32, X, C, S, E>, Packets<Time, Packet>>::words(|x| x.sub_sat(from)),
                    values,
                )
            }
        }
    }

    pub mod route {
        //! A row's router logits, the eight experts it picks with their weights, and the plan of the blocks
        //! that the rows of every expert fill.

        use crate::primitives::contract::LaneMode;
        use crate::primitives::order::Lanes as _;
        use crate::tensor::layout::Cells;
        use crate::tensor::layout::Flat;
        use crate::tensor::view;
        use core::marker::PhantomData;

        use crate::tensor::prelude::*;

        use super::super::super::axis::AxisSum;
        use super::super::super::recurrent::Repeated;
        use super::select::SpanSelect;
        use super::{
            Block, Dm, Eight, Expert, Group, Hidden, Lone, MaxRows, OnChips, OnExperts, Pe, Slot,
            Stored, TopK, plan as blocks,
        };
        use crate::primitives::contramap::moves::dma;
        use crate::primitives::order::Packets;
        use crate::primitives::reduce::{Along, Down};
        use crate::primitives::{
            Contract, Map, Reduce, Transport, contract, contramap, map, reduce,
        };

        /// Rows of a block of each size where a plan has two, and the first row of the narrow ones.
        pub const NARROW: usize = 32;
        pub const WIDE: usize = 64;
        pub const NARROW_AT: usize = 24576;

        /// Half of a wave's rows, one cluster's share.
        #[derive(Clone, Debug)]
        pub struct HalfOf<R>(PhantomData<fn() -> R>);

        impl<R: AxisName> AxisName for HalfOf<R> {
            const NAME: Ident = Ident::new("HalfOf");
            const SIZE: usize = R::SIZE / 2;
        }

        /// An eighth of a wave's rows.
        #[derive(Clone, Debug)]
        pub(crate) struct EighthOf<R>(PhantomData<fn() -> R>);

        impl<R: AxisName> AxisName for EighthOf<R> {
            const NAME: Ident = Ident::new("EighthOf");
            const SIZE: usize = R::SIZE / 8;
        }

        pub(crate) type Lane = m![1 # 8];
        pub(crate) type OfExpert = Packets<m![1], Lane>;
        pub(crate) type Cluster<R> = m![R / ({ Symbol<HalfOf<R>> })];
        pub(crate) type OfWave<R> = m![R % ({ Symbol<HalfOf<R>> }) # 256];
        /// Half a wave a cluster, a row a slice.
        pub(crate) type Routed<X, R, D, E> = DmTensor<D, X, Cluster<R>, OfWave<R>, E>;
        pub(crate) type RoutedVrf<X, R, E> = VrfTensor<f32, X, Cluster<R>, OfWave<R>, E>;
        pub(crate) type Held<X, Sl> = VrfTensor<i32, X, m![2], Sl, Lane>;

        /// Numbers that count up from zero, and the first block of each group on each PE.
        pub struct Numbers<'a, X: M + 'static> {
            pub counts: &'a OnChips<X, i32, m![MaxRows]>,
            /// The same, each in every lane.
            pub lanes: &'a OnChips<X, i32, m![MaxRows, Eight]>,
            pub starts: &'a OnChips<X, i32, m![Group, Pe]>,
        }

        /// How the rows of a wave count those ahead of them with the same expert.
        pub trait Ranked<X: M + 'static, R: AxisName> {
            fn rank(
                device: &mut Device,
                chosen: &OnExperts<X, i32, m![R, TopK]>,
                own: &Held<X, m![Expert]>,
                rows: &OnExperts<X, i32, m![R]>,
            ) -> OnExperts<X, i32, m![R]>;
        }

        /// By one triangle: up to 128 rows.
        pub struct Whole;
        /// By blocks of 32 rows: 256 rows or a multiple.
        pub struct ByBlocks;

        type Triangle<X, I, J> = blocks::Triangle<X, m![2], m![Expert], I, J>;

        impl<X: M + 'static, R: AxisName> Ranked<X, R> for Whole {
            fn rank(
                device: &mut Device,
                chosen: &OnExperts<X, i32, m![R, TopK]>,
                own: &Held<X, m![Expert]>,
                rows: &OnExperts<X, i32, m![R]>,
            ) -> OnExperts<X, i32, m![R]> {
                let before = Routing::triangle::<1, X, R, blocks::Later<R>, R>(device, rows);
                blocks::RowPlan::rank(device, chosen, own, &before)
            }
        }

        impl<X: M + 'static, R: AxisName> Ranked<X, R> for ByBlocks {
            fn rank(
                device: &mut Device,
                chosen: &OnExperts<X, i32, m![R, TopK]>,
                own: &Held<X, m![Expert]>,
                rows: &OnExperts<X, i32, m![R]>,
            ) -> OnExperts<X, i32, m![R]> {
                let within =
                    Routing::triangle::<1, X, R, blocks::Out32, blocks::In32>(device, rows);
                let before = Routing::triangle::<
                    2,
                    X,
                    R,
                    blocks::Later<blocks::Blocks<R>>,
                    blocks::Blocks<R, 16>,
                >(device, rows);
                blocks::RowPlan::rank_blocks(device, chosen, own, (&within, &before))
            }
        }

        /// The blocks that the rows of every expert fill, one expert after another.
        pub struct Plan<X: M + 'static> {
            /// Every block's expert, by group, PE and slot.
            pub owners: Lone<X, i32, m![Group, Pe, Slot]>,
            /// Live blocks of each PE in every group, and in all of them.
            pub lives: OnChips<X, i32, m![Group, Pe]>,
            pub all: OnChips<X, i32, m![Pe]>,
            pub total: OnChips<X, i32, m![1]>,
        }

        /// The row of the blocks that each choice fills.
        pub type Places<X, R> = Lone<X, i32, m![R, TopK]>;

        /// Every row's choices beside the expert of each slice.
        pub(super) struct Chosen<X: M + 'static, R: AxisName> {
            pub(super) chosen: OnExperts<X, i32, m![R, TopK]>,
            pub(super) own: Held<X, m![Expert]>,
            count_up: OnExperts<X, i32, m![MaxRows]>,
            /// The first block of each group on each PE.
            starts: Lone<X, i32, m![Group, Pe]>,
        }

        impl<X: M + 'static, R: AxisName> Chosen<X, R> {
            pub(super) fn new(
                device: &mut Device,
                ids: &OnChips<X, i32, m![R, TopK]>,
                numbers: &Numbers<'_, X>,
            ) -> Self {
                type Part<R> = m![R / ({ Symbol<EighthOf<R>> })];
                type InPart<R> = m![R % ({ Symbol<EighthOf<R>> }), TopK];
                // An eighth of the choices lands a slice; the switch completes each group of eight.
                let part: Dm<X, i32, m![32, { Part<R> }], InPart<R>> = dma(device, ids);
                let chosen = contramap::<
                    OnExperts<X, i32, m![R, TopK]>,
                    { Transport::Switch(Tu::Sub) },
                    (),
                    _,
                >(device, &part);
                let count_part: Dm<X, i32, m![16, MaxRows / 64], m![MaxRows % 64]> =
                    dma(device, numbers.counts);
                let count_up = contramap::<
                    Dm<X, i32, m![16, 16], m![MaxRows]>,
                    { Transport::Switch(Tu::Sub) },
                    (),
                    _,
                >(device, &count_part);
                let count_up: OnExperts<X, i32, m![MaxRows]> = view::relabel(count_up);
                type First<E> = m![MaxRows / 256 = 1 # 4, MaxRows % 256, { E }];
                let own: Dm<X, i32, m![MaxRows % 256], m![Eight]> = dma(
                    device,
                    view::tile::<m![MaxRows / 256], 1, First<m![Eight]>, _>(
                        numbers.lanes.view(),
                        0,
                    ),
                );
                let own: OnExperts<X, i32, Lane> = view::relabel(own);
                let own = Routing::hold::<X, m![Expert]>(device, &own);
                Self {
                    chosen,
                    own,
                    count_up,
                    starts: dma(device, numbers.starts),
                }
            }

            /// Numbers the `counts` blocks of every expert, and gives the first of each.
            fn plan(
                &self,
                device: &mut Device,
                counts: &OnExperts<X, i32, Lane>,
            ) -> (Plan<X>, OnExperts<X, i32, Lane>) {
                let held = Routing::hold::<X, m![Expert]>(device, counts);
                let ids = Routing::head::<X, _, Flat<m![Expert]>>(device, &self.count_up);
                let first = blocks::RowPlan::bases::<Expert, _, _>(device, &ids, &self.own, &held);
                let end = map(
                    device,
                    Map::<OnExperts<X, i32, Lane>, OfExpert>::words(|x| x.add(&held)),
                    first.view(),
                );
                let total: Lone<X, i32, Lane> =
                    AxisSum::across_words::<Expert, _, _, _, _, _>(device, &end);
                let end = Routing::hold::<X, m![Expert]>(device, &end);
                let numbers = Routing::head::<X, _, Block>(device, &self.count_up);
                let owners: Lone<X, i32, m![Block]> =
                    blocks::RowPlan::owners(device, &numbers, &end);
                let held = Routing::hold::<X, m![1 # 256]>(device, &total);
                let lives = blocks::RowPlan::run_lengths::<{ Slot::SIZE }, _, _, _, _>(
                    device,
                    &self.starts,
                    &held,
                );
                type OfPe = Packets<m![Group], m![Pe # 8], m![Pe], m![Group], m![Pe]>;
                let all = reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Sum },
                        Lone<X, i32, m![Pe # 8]>,
                        Down<Group, OfPe, m![1], m![Pe # 8]>,
                    >::words(|x| x.fours(), |sum| sum.eights()),
                    lives.view(),
                );
                let plan = Plan {
                    owners: view::relabel(owners),
                    lives: dma(device, &lives),
                    all: dma(device, &all),
                    total: dma(device, &total),
                };
                (plan, first)
            }

            /// Places every choice behind the rows ahead of it, from its expert's `base` on.
            pub(super) fn places<Ranks: Ranked<X, R>>(
                &self,
                device: &mut Device,
                base: &OnExperts<X, i32, Lane>,
            ) -> Places<X, R> {
                let rows = Routing::head::<X, _, R>(device, &self.count_up);
                let ranks = Ranks::rank(device, &self.chosen, &self.own, &rows);
                let base = Routing::hold::<X, m![Expert]>(device, base);
                blocks::RowPlan::row_slots(device, &self.chosen, &self.own, &ranks, &base)
            }

            /// Plans blocks of `B` rows without yet ranking individual choices, so Group 0 weights can land
            /// while [`places`](Self::places) runs on Main/Sub.
            pub(super) fn plan_blocks<const B: usize>(
                &self,
                device: &mut Device,
            ) -> (Plan<X>, OnExperts<X, i32, Lane>) {
                const {
                    assert!(
                        R::SIZE * TopK::SIZE / B + Expert::SIZE <= Block::SIZE
                            || R::SIZE * TopK::SIZE <= Block::SIZE
                    )
                };
                let counts = blocks::RowPlan::histogram(device, &self.chosen, &self.own);
                let counts = blocks::RowPlan::block_count::<B, 0, _, _, _, _>(device, &counts);
                let (plan, first) = self.plan(device, &counts);
                let base = map(
                    device,
                    Map::<OnExperts<X, i32, Lane>, OfExpert>::words(|x| x.mul(B as i32)),
                    first.view(),
                );
                (plan, base)
            }

            /// Plans blocks of two sizes (`WIDE` and `NARROW`) without yet ranking individual choices.
            pub(super) fn plan_pairs(
                &self,
                device: &mut Device,
            ) -> ((Plan<X>, Plan<X>), OnExperts<X, i32, Lane>) {
                const { assert!(R::SIZE * TopK::SIZE / WIDE + Expert::SIZE <= NARROW_AT / WIDE) };
                let counts = blocks::RowPlan::histogram(device, &self.chosen, &self.own);
                let wide =
                    blocks::RowPlan::block_count::<WIDE, NARROW, _, _, _, _>(device, &counts);
                let narrow = blocks::RowPlan::block_within::<NARROW, _, _, _, _>(device, &counts);
                let (wide, first_wide) = self.plan(device, &wide);
                let (narrow, first_narrow) = self.plan(device, &narrow);
                let first_wide = Routing::hold::<X, m![Expert]>(device, &first_wide);
                let first_narrow = Routing::hold::<X, m![Expert]>(device, &first_narrow);
                let base = blocks::RowPlan::two_bases::<
                    { [NARROW, WIDE, NARROW, NARROW_AT] },
                    _,
                    _,
                    _,
                >(device, &counts, (&first_wide, &first_narrow));
                ((wide, narrow), base)
            }
        }

        /// The rows of a step that ask for anything.
        pub struct Live<'a, X: M + 'static> {
            pub count: &'a OnChips<X, i32, m![1]>,
            /// The count in every lane.
            pub lanes: &'a OnChips<X, i32, m![Eight]>,
        }

        /// A quarter of a router on every group of slices that scores rows with it, for waves of 64 rows
        /// and more: sixteen rows a group.
        pub(super) struct Router<X: M + 'static, R: AxisName> {
            codes: TrfTensor<
                bf16,
                X,
                Cluster<R>,
                Shard<R, m![Hidden / 128]>,
                m![Expert % 8],
                m![Hidden % 128 / 32, Expert % 64 / 8, Hidden % 32],
            >,
        }

        type Shard<R, E> = m![Expert / 64, { InHalf<R> } % 32 / 16, 1 # 2, { E }];
        type InHalf<R> = m![R % ({ Symbol<HalfOf<R>> })];
        type Far<R> = m![{ InHalf<R> } / 32];
        type Near<R> = m![{ InHalf<R> } % 16];

        /// A wave's rows beside every quarter of the router.
        pub(super) type Scored<X, R> = DmTensor<
            bf16,
            X,
            Cluster<R>,
            Shard<R, m![Hidden / 128]>,
            m![{ Far<R> }, { Near<R> }, Hidden % 128],
        >;

        impl<X: M + 'static, R: AxisName> Router<X, R> {
            pub(super) fn new(
                device: &mut Device,
                router: &OnChips<X, bf16, m![Expert, Hidden]>,
            ) -> Self {
                const { assert!(R::SIZE >= 64) };
                type E = m![Expert % 64, Hidden % 128];
                let codes: Dm<X, bf16, m![Expert / 64, 2, 1 # 2, Hidden / 128], E> =
                    dma(device, router);
                // Every group of slices that differs in its rows holds the same weights.
                let codes: DmTensor<bf16, X, Cluster<R>, Shard<R, m![Hidden / 128]>, E> =
                    view::relabel(codes);
                type Lanes = Packets<
                    m![
                        Expert % 8,
                        Hidden % 128 / 32,
                        Expert % 64 / 8,
                        Hidden % 32 / 16
                    ],
                    m![Hidden % 16],
                >;
                Self {
                    codes: contramap::<
                        TrfTensor<
                            bf16,
                            X,
                            Cluster<R>,
                            Shard<R, m![Hidden / 128]>,
                            m![Expert % 8],
                            m![Hidden % 128 / 32, Expert % 64 / 8, Hidden % 32],
                        >,
                        { Transport::Direct(Tu::Sub) },
                        Lanes,
                        _,
                    >(device, codes.view()),
                }
            }

            /// Lands a wave's rows to be scored.
            pub(super) fn land<E: M>(
                device: &mut Device,
                rows: Stored<'_, X, bf16, E>,
            ) -> Scored<X, R> {
                type Own<R> = m![{ Far<R> }, { Near<R> }, Hidden % 128];
                type Landed<R> = m![4, { InHalf<R> } % 32 / 16, 1 # 2, Hidden / 128];
                let rows: DmTensor<bf16, X, Cluster<R>, Landed<R>, Own<R>> = dma(device, rows);
                view::relabel(rows)
            }

            /// The logits of a wave's rows: the slices of an input block each keep one row of their
            /// sixteen.
            pub(super) fn score(
                &self,
                device: &mut Device,
                rows: &Scored<X, R>,
            ) -> Routed<X, R, f32, m![Expert]> {
                type ByRow<R> = Repeated<
                    m![{ Far<R> }, { Near<R> }, Hidden % 128 / 16],
                    m![Hidden % 16],
                    m![{ Far<R> }, { Near<R> }, Hidden % 128 / 32, Expert % 64 / 8],
                    m![Hidden % 32],
                    m![1],
                    m![{ Far<R> }, { Near<R> }, Expert % 64 / 8],
                    m![{ Far<R> }, { Near<R> }, Expert % 64 / 8],
                    m![Expert % 8],
                >;
                let part = contract(
                    device,
                    Contract::<
                        DmTensor<
                            f32,
                            X,
                            Cluster<R>,
                            Shard<R, Near<R>>,
                            m![{ Far<R> }, Expert % 64],
                        >,
                        { Transport::Direct(Tu::Main) },
                        ByRow<R>,
                    >::then(LaneMode::Interleaved, |x| {
                        x.reduce_slices::<{ ReduceOp::Sum }, _, m![{ Far<R> }, Expert % 64 / 8]>()
                    }),
                    (rows.view(), &self.codes, ()),
                );
                contramap::<Routed<X, R, f32, m![Expert]>, { Transport::Tdma }, (), _>(
                    device,
                    part.view(),
                )
            }
        }

        /// The experts that each row chooses, and their weights.
        pub struct Routing;

        impl Routing {
            /// Plans blocks of `B` rows, and places every choice in them.
            pub fn plan<const B: usize, X: M + 'static, R: AxisName, Ranks: Ranked<X, R>>(
                device: &mut Device,
                ids: &OnChips<X, i32, m![R, TopK]>,
                numbers: &Numbers<'_, X>,
            ) -> (Plan<X>, Places<X, R>) {
                let chosen = Chosen::new(device, ids, numbers);
                let (plan, base) = chosen.plan_blocks::<B>(device);
                let places = chosen.places::<Ranks>(device, &base);
                (plan, places)
            }

            /// Router logits: a slice of an input block holds eight experts' weights and streams every row.
            pub fn score<X: M + 'static, R: AxisName, E: M>(
                device: &mut Device,
                rows: Stored<'_, X, bf16, E>,
                router: &OnChips<X, bf16, m![Expert, Hidden]>,
            ) -> Routed<X, R, f32, m![Expert]> {
                type Half = m![Expert / 128];
                type In = m![Expert % 128 / 8, Hidden / 128];
                type Out = m![Expert % 128 / 8, 1 # 16];
                type ByRow<R> = Repeated<
                    m![R, Hidden % 128 / 16],
                    m![Hidden % 16],
                    m![R, Hidden % 128 / 32],
                    m![Hidden % 32],
                    m![1],
                    m![R],
                    m![R],
                    m![Expert % 8],
                >;
                let router: DmTensor<bf16, X, Half, In, m![Expert % 8, Hidden % 128]> =
                    dma(device, router);
                let router = contramap::<
                    TrfTensor<bf16, X, Half, In, m![Expert % 8], m![Hidden % 128]>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, router.view());
                let rows: Dm<X, bf16, m![16, Hidden / 128], m![R, Hidden % 128]> =
                    dma(device, rows);
                // Every group of slices holds the same rows.
                let rows: DmTensor<bf16, X, Half, In, m![R, Hidden % 128]> = view::relabel(rows);
                let part = contract(
                    device,
                    Contract::<
                        DmTensor<f32, X, Half, Out, m![R, Expert % 8]>,
                        { Transport::Direct(Tu::Main) },
                        ByRow<R>,
                    >::then(LaneMode::Interleaved, |x| {
                        x.reduce_slices::<{ ReduceOp::Sum }, _, m![R]>()
                    }),
                    (rows.view(), &router, ()),
                );
                contramap::<Routed<X, R, f32, m![Expert]>, { Transport::Tdma }, (), _>(
                    device,
                    part.view(),
                )
            }

            /// The numbers of `E` experts beside every row of a wave.
            pub(crate) fn count_experts<X: M + 'static, R: AxisName, E: AxisName>(
                device: &mut Device,
                counts: &OnChips<X, i32, m![MaxRows]>,
            ) -> Routed<X, R, i32, m![E]> {
                type Few<E> = m![MaxRows / ({ Symbol<E> })];
                let first = view::tile::<
                    Few<E>,
                    1,
                    m![{ Few<E> } = 1 # ({ Few<E> }), MaxRows % ({ Symbol<E> })],
                    _,
                >(counts.view(), 0);
                if const { E::SIZE.is_multiple_of(16) } {
                    type Part<E> = m![MaxRows % ({ Symbol<E> }) / (({ Symbol<E> }) / 16)];
                    type InPart<E> = m![MaxRows % ({ Symbol<E> }) % (({ Symbol<E> }) / 16)];
                    let part: Dm<X, i32, m![16, { Part<E> }], InPart<E>> = dma(device, first);
                    let all = contramap::<
                        Dm<X, i32, m![16, 16], m![MaxRows % ({ Symbol<E> })]>,
                        { Transport::Switch(Tu::Sub) },
                        (),
                        _,
                    >(device, &part);
                    view::relabel(all)
                } else {
                    type Active<R> = m![256 = ({ Symbol<HalfOf<R>> }) # 256];
                    let ids: Dm<X, i32, Active<R>, m![MaxRows % ({ Symbol<E> })]> =
                        dma(device, first);
                    view::relabel(ids)
                }
            }

            /// The `Picked` of `E` experts of every row, best first, and a softmax over their logits. `K`
            /// rounds `Picked` up to whole packets, whose other weights are zero.
            pub fn pick<X: M + 'static, R: AxisName, E: AxisName, Picked: AxisName, K: AxisName>(
                device: &mut Device,
                logits: &Routed<X, R, f32, m![E]>,
                counts: &OnChips<X, i32, m![MaxRows]>,
            ) -> (Routed<X, R, i32, m![K]>, Routed<X, R, f32, m![K]>) {
                let ids = Routing::count_experts::<X, R, E>(device, counts);
                Routing::pick_of::<X, R, E, Picked, K>(device, logits, &ids)
            }

            /// [`pick`], of experts that `ids` numbers.
            pub(crate) fn pick_of<
                X: M + 'static,
                R: AxisName,
                E: AxisName,
                Picked: AxisName,
                K: AxisName,
            >(
                device: &mut Device,
                logits: &Routed<X, R, f32, m![E]>,
                ids: &Routed<X, R, i32, m![E]>,
            ) -> (Routed<X, R, i32, m![K]>, Routed<X, R, f32, m![K]>) {
                type Row<K> = Packets<m![K / 8], m![K % 8]>;
                let (ids, scores) = SpanSelect::top_k::<E, Picked, K, _, _, _>(device, logits, ids);
                let hold = |device: &mut Device, x: Routed<X, R, f32, Lane>| {
                    contramap::<
                        RoutedVrf<X, R, Lane>,
                        { Transport::Direct(Tu::Sub) },
                        Packets<m![1], Lane>,
                        _,
                    >(device, x.view())
                };
                let peak = reduce(
                    device,
                    Reduce::<{ ReduceOp::Max }, Routed<X, R, f32, Lane>, Along<K, Row<K>, m![1]>>::on(
                        |x| x.fours(),
                        |most| most.pad(),
                    ),
                    scores.view(),
                );
                let peak = hold(device, peak);
                let total = reduce(
                    device,
                    Reduce::<{ ReduceOp::Sum }, Routed<X, R, f32, Lane>, Along<K, Row<K>, m![1]>>::on(
                        |x| x.fours().sub(&peak).exp(),
                        |sum| sum.pad(),
                    ),
                    scores.view(),
                );
                let total = hold(device, total);
                let weights = map(
                    device,
                    Map::<Routed<X, R, f32, m![K]>, Row<K>>::on(|x| {
                        x.fours().sub(&peak).exp().div(&total).eights()
                    }),
                    scores.view(),
                );
                (ids, weights)
            }

            /// `ids`, with -1, no expert, for the choices of rows past the live ones. `rows` numbers the
            /// wave's.
            pub fn mask_past<X: M + 'static, R: AxisName, E: M>(
                device: &mut Device,
                ids: &Routed<X, R, i32, m![TopK]>,
                rows: Stored<'_, X, i32, E>,
                live: &Live<'_, X>,
            ) -> Routed<X, R, i32, m![TopK]> {
                type Lanes<X, R> = VrfTensor<i32, X, Cluster<R>, OfWave<R>, m![TopK]>;
                type Active<R> = m![256 = ({ Symbol<HalfOf<R>> }) # 256];
                let live: Dm<X, i32, Active<R>, m![Eight]> = dma(device, live.lanes);
                let live: Routed<X, R, i32, m![TopK]> = view::relabel(live);
                let live = contramap::<Lanes<X, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    live.view(),
                );
                let rows: Routed<X, R, i32, m![Eight]> = dma(device, rows);
                let rows: Routed<X, R, i32, m![TopK]> = view::relabel(rows);
                let dead = map(
                    device,
                    Map::<Lanes<X, R>, Packets<m![1], m![TopK]>>::words(|x| {
                        x.xor(-1).add(&live).sar(31)
                    }),
                    rows.view(),
                );
                map(
                    device,
                    Map::<Routed<X, R, i32, m![TopK]>, Packets<m![1], m![TopK]>>::words(|x| {
                        x.or(&dead)
                    }),
                    ids.view(),
                )
            }

            pub(crate) fn hold<X: M + 'static, Sl: M>(
                device: &mut Device,
                cells: &Dm<X, i32, Sl, Lane>,
            ) -> Held<X, Sl> {
                contramap::<Held<X, Sl>, { Transport::Direct(Tu::Sub) }, Packets<m![1], Lane>, _>(
                    device,
                    cells.view(),
                )
            }

            /// The first `N` of the numbers.
            pub(crate) fn head<X: M + 'static, Sl: Cells, N: AxisName>(
                device: &mut Device,
                numbers: &Dm<X, i32, Sl, m![MaxRows]>,
            ) -> Dm<X, i32, Sl, m![N]> {
                type Parts<N> = m![MaxRows / ({ Symbol<N> })];
                type Head<N> = m![{ Parts<N> } = 1 # ({ Parts<N> }), MaxRows % ({ Symbol<N> })];
                let part = view::tile::<Parts<N>, 1, Head<N>, _>(numbers.view(), 0);
                let head = contramap::<
                    Dm<X, i32, Sl, m![MaxRows % ({ Symbol<N> })]>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, part);
                view::relabel(head)
            }

            /// [`blocks::triangle`] in registers.
            fn triangle<
                const STEP: usize,
                X: M + 'static,
                R: AxisName,
                I: AxisName,
                J: AxisName,
            >(
                device: &mut Device,
                rows: &OnExperts<X, i32, m![R]>,
            ) -> Triangle<X, I, J> {
                let ones = blocks::RowPlan::triangle::<STEP, _, _, _, R, I, J>(device, rows);
                type Lanes<I, J> = Packets<m![I % 8, I / 8, J / 16], m![J % 16]>;
                contramap::<Triangle<X, I, J>, { Transport::Direct(Tu::Sub) }, Lanes<I, J>, _>(
                    device,
                    ones.view(),
                )
            }
        }
    }

    pub mod select {
        //! The best scores of a row, picked one after another in every slice, and the keys of a span.

        use crate::primitives::order::Lanes as _;
        use crate::primitives::stage::Stash;
        use crate::primitives::tag;
        use crate::primitives::tag::Guard;
        use crate::tensor::dm;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::plan::{Dm, Eights, FlatE, HIT, Held, MISS, One, SECOND};
        use crate::primitives::contramap::moves::set;
        use crate::primitives::order::{Packets, Turned};
        use crate::primitives::reduce::Along;
        use crate::primitives::{
            Map, Passing, Reduce, Transport, contramap, flat_map, map, reduce,
        };
        use crate::tensor::layout::Flat;

        type OfExperts<E> = Packets<m![E / 8], m![E % 8]>;

        /// The largest scores of spans of experts.
        pub(crate) struct SpanSelect;

        impl SpanSelect {
            /// The `Selected` highest of each slice's FP32 `scores` and their entries in `ids`, best first
            /// and the lower entry first of equal ones, in data memory. `ids` counts up from zero.
            ///
            /// - `Kept` rounds `Selected` up to whole packets: what is past the last score is `-2^100`.
            /// - APPROX: a score is compared without its lowest 8 bits, 9 of more than 256 `Experts`, which
            ///   hold the entry. It is returned without them too.
            pub(crate) fn top_k<
                Experts: AxisName,
                Selected: AxisName,
                Kept: AxisName,
                X: M,
                C: M,
                S: M,
            >(
                device: &mut Device,
                scores: &DmTensor<f32, X, C, S, m![Experts]>,
                ids: &DmTensor<i32, X, C, S, m![Experts]>,
            ) -> (
                DmTensor<i32, X, C, S, m![Kept]>,
                DmTensor<f32, X, C, S, m![Kept]>,
            ) {
                /// The key of `-2^100`: below every logit, and its softmax weight is zero.
                const UNPICKED: i32 =
                    (((-1.267_650_6e30_f32).to_bits() as i32 ^ i32::MAX) >> 9) << 9;
                const {
                    assert!(Selected::SIZE <= Kept::SIZE && Kept::SIZE.is_multiple_of(2));
                    assert!(Experts::SIZE <= 512 && Selected::SIZE <= Experts::SIZE);
                }
                type Keys<X, C, S, E> = DmTensor<i32, X, C, S, m![E]>;
                type Place<A> = m![A = 1 #{!} A, 1 # 8];
                type Pairs<A> = Packets<m![A], m![1 # 8], Turned<m![A / 2], m![A % 2]>>;
                let last = const { Experts::SIZE as i32 - 1 };
                // The bits of a key below its score.
                let bits = const { if Experts::SIZE <= 256 { 8 } else { 9 } };
                let ranks = map(
                    device,
                    Map::<VrfTensor<i32, X, C, S, m![Experts]>, OfExperts<Experts>, { Tu::Sub }>::words(
                        |id| id.rsub(last),
                    ),
                    ids.view(),
                );
                let mut keys = map(
                    device,
                    Map::<Keys<X, C, S, Experts>, OfExperts<Experts>>::tagged(
                        tag::two(Cmp::Less(0.0f32), Cmp::Equal(0.0)),
                        |x| {
                            x.bits()
                                .xor(tag::imm(HIT, i32::MAX))
                                .and(tag::imm(SECOND, 0))
                                .sar(bits)
                                .shl1(bits)
                                .add(&ranks)
                        },
                    ),
                    scores.view(),
                );
                drop(ranks);
                // Two buffers take turns: a rebound tensor would cost a copy every round.
                let mut spare: Keys<X, C, S, Experts> = dm();
                let mut picked: DmTensor<i32, X, C, S, m![Kept, 1 # 8]> = dm();
                if const { Kept::SIZE > Selected::SIZE } {
                    set(
                        device,
                        crate::primitives::contramap::Fill::<{ UNPICKED as u32 }>,
                        picked.view_mut(),
                    );
                }
                #[unroll]
                for at in 0..Selected::SIZE {
                    let (from, to) = if at % 2 == 0 {
                        (&keys, &mut spare)
                    } else {
                        (&spare, &mut keys)
                    };
                    reduce(
                        device,
                        Reduce::<
                            { ReduceOp::Max },
                            DmTensor<i32, X, C, S, Place<Kept>>,
                            Along<Experts, OfExperts<Experts>, m![1]>,
                        >::words(|key| key.fours(), |best| best.pad()),
                        (
                            from.view(),
                            view::tile::<m![Kept], 1, Place<Kept>, _>(picked.view_mut(), at),
                        ),
                    );
                    if at + 1 < Selected::SIZE {
                        let best = contramap::<
                            VrfTensor<i32, X, C, S, m![1 # 8]>,
                            { Transport::Direct(Tu::Sub) },
                            Packets<m![1], m![1 # 8]>,
                            _,
                        >(
                            device,
                            view::tile::<m![Kept], 1, m![Kept = 1 # Kept, 1 # 8], _>(
                                picked.view(),
                                at,
                            ),
                        );
                        // A key at or above the best becomes the least I32.
                        map(
                            device,
                            Map::<Keys<X, C, S, Experts>, OfExperts<Experts>>::words(|key| {
                                key.stash().sub_sat(&best).sar(31).plus(i32::MIN).min(Stash)
                            }),
                            (from.view(), to.view_mut()),
                        );
                    }
                }
                let entries = map(
                    device,
                    Map::<DmTensor<i32, X, C, S, m![Kept]>, Pairs<Kept>>::words(|key| {
                        key.and((1 << bits) - 1).rsub(last)
                    }),
                    picked.view(),
                );
                let scores = map(
                    device,
                    Map::<DmTensor<f32, X, C, S, m![Kept]>, Pairs<Kept>>::tagged(
                        tag::only(Cmp::Less(0)),
                        |key| {
                            key.xor(tag::imm(HIT, i32::MAX))
                                .sar(bits)
                                .shl1(bits)
                                .floats()
                        },
                    ),
                    picked.view(),
                );
                (entries, scores)
            }

            /// Of `[SPAN, MASK, STRIDE]`: bits `MASK` of each key less than `SPAN` past `i32::MIN`, times
            /// `STRIDE`, and the entry of `others` for any other key.
            pub(crate) fn key_offsets<X: M, C: M, S: M, E: M>(
                device: &mut Device,
                keys: &Dm<i32, X, C, S, E>,
                others: &VrfTensor<i32, X, C, S, E>,
                of: [usize; 3],
            ) -> Dm<i32, X, C, S, E> {
                map(
                    device,
                    Map::<Dm<i32, X, C, S, E>>::tagged(
                        tag::only(Cmp::Less(i32::MIN + of[0] as i32)),
                        |x| {
                            x.and(tag::two_imm((HIT, of[1] as i32), (MISS, 0)))
                                .mul(of[2] as i32)
                                .add(tag::reg(MISS, others))
                        },
                    ),
                    keys.view(),
                )
            }

            /// How many keys are less than `SPAN` past `i32::MIN`.
            pub(crate) fn count_span<const SPAN: usize, X: M, C: M, S: M, E: Cells>(
                device: &mut Device,
                keys: &Dm<i32, X, C, S, E>,
            ) -> One<X, C, S> {
                let keys = view::flatten(keys.view());
                reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Sum },
                        One<X, C, S>,
                        Along<Flat<E>, Eights<FlatE<E>>, m![1]>,
                    >::words(
                        |x| x.and(0).or(tag::imm(HIT, 1)).fours(), |sum| sum.pad()
                    )
                    .tagged(tag::only(Cmp::Less(const { i32::MIN + SPAN as i32 }))),
                    keys,
                )
            }

            /// Writes to the front of `list` the keys less than `SPAN` past `i32::MIN` once a slice has
            /// taken `own` off, in their order. The rest of the list stays.
            pub(crate) fn filter_span<
                const SPAN: usize,
                X: M,
                C: M,
                S: M,
                E: Cells,
                R: AxisName,
                List: M,
            >(
                device: &mut Device,
                keys: &Dm<i32, X, C, S, E>,
                own: &Held<X, C, S>,
                list: DmTensorViewMut<'_, i32, X, C, S, List>,
            ) {
                let keys = view::flatten(keys.view());
                let left = map(
                    device,
                    Map::<Dm<i32, X, C, S, FlatE<E>>>::words(|x| x.sub(own)),
                    keys,
                );
                let first = Cmp::Less(const { i32::MIN + SPAN as i32 });
                SpanSelect::front::<_, _, _, _, _, R>(device, left.view(), (first, HIT), list);
            }

            /// Writes the values that pass to the front of `place`, `R` at most.
            fn front<X: M, C: M, S: M, E: M, List: M, R: AxisName>(
                device: &mut Device,
                values: DmTensorView<'_, i32, X, C, S, E>,
                (comparison, guard): (Cmp<i32>, Guard),
                place: DmTensorViewMut<'_, i32, X, C, S, List>,
            ) {
                type Front<E, R> = Passing<Eights<E>, m![R / 8], m![R % 8]>;
                flat_map::<Dm<i32, X, C, S, List>, Front<E, R>, _>(
                    device,
                    (values, (tag::only(comparison), guard.into()), place),
                );
            }
        }
    }

    pub mod shared {
        //! The expert that every row uses, under a gate of its own.
        //!
        //! - A wave's rows fill groups of sixteen slices, `B` rows each. A lone row's groups split the
        //!   outputs instead, so that a projection and the transfer of its weights take a part of the time.
        //! - Its weights land and its rows run apart, so that a mixture hides either behind its own work.

        use crate::primitives::contract::LaneMode;
        use crate::primitives::order::Lanes as _;
        use crate::tensor::dm;
        use crate::tensor::view;
        use core::marker::PhantomData;

        use crate::tensor::prelude::*;

        use super::super::super::transpose::Transpose;
        use super::blocks::{BlockExperts, ByOutput, ClDown, ClWide, DownScales, Lane, WideScales};
        use super::{Eight, Hidden, Inter, OnChips, Stored};
        use crate::functional::activation::swiglu;
        use crate::primitives::contramap::moves::dma;
        use crate::primitives::order::Packets;
        use crate::primitives::reduce::{Along, Dealt, Slices};
        use crate::primitives::{
            Contract, Map, Reduce, Transport, contract, contramap, map, reduce,
        };

        /// Parts of the outputs, a group of slices each: one a PE for a lone row, first of eight. More rows
        /// take the outputs whole: a slice then puts their activations in FP8 before they move.
        #[derive(Clone, Debug)]
        pub struct PartsOf<R>(PhantomData<fn() -> R>);

        impl<R: AxisName> AxisName for PartsOf<R> {
            const NAME: Ident = Ident::new("PartsOf");
            const SIZE: usize = if R::SIZE > 8 { 1 } else { 4 };
        }

        /// Outputs of a part, of every 128.
        #[derive(Clone, Debug)]
        pub struct InPart<R>(PhantomData<fn() -> R>);

        impl<R: AxisName> AxisName for InPart<R> {
            const NAME: Ident = Ident::new("InPart");
            const SIZE: usize = 128 / PartsOf::<R>::SIZE;
        }

        /// The groups of slices for each part, and those of them that hold rows.
        #[derive(Clone, Debug)]
        pub struct GroupsOf<R>(PhantomData<fn() -> R>);

        impl<R: AxisName> AxisName for GroupsOf<R> {
            const NAME: Ident = Ident::new("GroupsOf");
            const SIZE: usize = 16 / PartsOf::<R>::SIZE;
        }

        #[derive(Clone, Debug)]
        pub struct UsedOf<R, B>(PhantomData<fn() -> (R, B)>);

        impl<R: AxisName, B: AxisName> AxisName for UsedOf<R, B> {
            const NAME: Ident = Ident::new("UsedOf");
            const SIZE: usize = R::SIZE / B::SIZE;
        }

        type Used<R, B> = m![({ Symbol<UsedOf<R, B>> }) # ({ Symbol<GroupsOf<R>> })];
        type Copies<R, B> = m![16 = ({ Symbol<UsedOf<R, B>> }) # ({ Symbol<GroupsOf<R>> })];
        type EveryPart<R> = m![16 = ({ Symbol<PartsOf<R>> })];
        type PartOf<E, R> = m![{ E } % 128 / ({ Symbol<InPart<R>> })];
        type Of<E, R, B> = m![{ PartOf<E, R> }, { Used<R, B> }];
        /// The slices of a gate or up projection: an eighth of eight features each.
        pub(super) type SlIn<R, B> = m![{ Of<m![Inter], R, B> }, Hidden / 128];
        /// Those that sum it: eight rows each.
        type SlMid<R, B> = m![{ Of<m![Inter], R, B> }, B / 8 # 16];
        type SlDown<R, B> = m![{ Of<m![Hidden], R, B> }, Hidden % 1024 / 128, Inter / 128];
        pub(super) type SlOut<R, B> = m![{ Of<m![Hidden], R, B> }, Hidden % 1024 / 128, 1 # 2];
        type OutIn<R> = m![Inter % ({ Symbol<InPart<R>> })];
        pub(super) type OutDown<R> = m![Hidden % ({ Symbol<InPart<R>> })];

        type Dm<X, D, C, Sl, E> = DmTensor<D, X, C, Sl, E>;
        type Vrf<X, C, Sl, E> = VrfTensor<f32, X, C, Sl, E>;
        type Trf<X, D, C, Sl, Row, E> = TrfTensor<D, X, C, Sl, Row, E>;
        /// A wave's rows on the slices of every group.
        pub(super) type Rows<X, R, B> = Dm<X, bf16, ClWide, SlIn<R, B>, m![B, Hidden % 128]>;
        /// A gate or up projection of them.
        pub(super) type Mid<X, R, B> = Dm<X, bf16, ClWide, SlMid<R, B>, m![{ OutIn<R> }, B % 8]>;
        type DownWeight<X, R, B> = (
            Dm<X, f8e4m3, ClDown, SlDown<R, B>, m![{ OutDown<R> }, Inter % 128]>,
            Dm<X, f32, ClDown, SlDown<R, B>, Lane>,
        );

        /// Codes in blocks of 128 by 128, so that what a slice takes lies together.
        pub type WideBlocks = m![Inter / 128, Hidden / 128, Inter % 128, Hidden % 128];
        pub type DownBlocks = m![Hidden / 128, Inter / 128, Hidden % 128, Inter % 128];

        /// In FP8, a scale a block of 128 by 128.
        pub struct Fp8Wide;

        /// The shared expert's weights, a chip's half of its width; its gate has the whole of every input.
        pub struct SharedExpert<'a, X: M + 'static> {
            pub mix: &'a OnChips<X, bf16, m![Hidden]>,
            pub gate: WideStored<'a, X>,
            pub up: WideStored<'a, X>,
            pub down: (
                &'a OnChips<X, f8e4m3, DownBlocks>,
                &'a OnChips<X, f32, DownScales>,
            ),
        }

        /// The weights in every group of slices that holds rows.
        pub(super) struct Landed<X: M + 'static, R: AxisName, B: AxisName> {
            pub mix: Dm<X, bf16, ClWide, SlIn<R, B>, m![Hidden % 128]>,
            pub gate: WideWeight<X, R, B>,
            pub up: WideWeight<X, R, B>,
            pub down: DownWeight<X, R, B>,
        }

        /// Activations in FP8 on the slices of the down projection, a row's factor in its scale.
        pub(super) struct Moved<X: M + 'static, R: AxisName, B: AxisName> {
            codes: Dm<X, f8e4m3, ClDown, SlDown<R, B>, m![B, Inter % 128]>,
            scales: Dm<X, f32, ClDown, SlDown<R, B>, m![B]>,
        }

        impl<X: M + 'static> SharedExpert<'_, X> {
            pub(super) fn land_mix<R: AxisName, B: AxisName>(
                &self,
                device: &mut Device,
            ) -> Dm<X, bf16, ClWide, SlIn<R, B>, m![Hidden % 128]> {
                let mix: Dm<
                    X,
                    bf16,
                    m![2],
                    m![{ EveryPart<R> }, { Copies<R, B> }, Hidden / 128],
                    m![Hidden % 128],
                > = dma(device, self.mix);
                view::relabel(mix)
            }

            pub(super) fn land_down<R: AxisName, B: AxisName>(
                &self,
                device: &mut Device,
            ) -> DownWeight<X, R, B> {
                type Copied<R, B> = m![{ PartOf<m![Hidden], R> }, { Copies<R, B> }, Hidden % 1024 / 128, Inter / 128];
                type Alike<R, B> =
                    m![{ EveryPart<R> }, { Copies<R, B> }, Hidden % 1024 / 128, Inter / 128];
                let codes: Dm<X, f8e4m3, ClDown, Copied<R, B>, m![{ OutDown<R> }, Inter % 128]> =
                    dma(device, self.down.0);
                let scales: Dm<X, f32, ClDown, Alike<R, B>, m![Eight]> = dma(device, self.down.1);
                (view::relabel(codes), view::relabel(scales))
            }

            /// Lands a wave's rows, `B` a group.
            pub(super) fn rows<R: AxisName, B: AxisName, E: M>(
                device: &mut Device,
                rows: Stored<'_, X, bf16, E>,
            ) -> Rows<X, R, B> {
                const {
                    assert!(
                        R::SIZE >= B::SIZE && R::SIZE <= 16 * B::SIZE && B::SIZE.is_multiple_of(8)
                    )
                };
                type Own<R, B> = m![{ EveryPart<R> }, R / ({ Symbol<B> }) # ({ Symbol<GroupsOf<R>> }), Hidden / 128];
                let rows: Dm<X, bf16, m![2], Own<R, B>, m![R % ({ Symbol<B> }), Hidden % 128]> =
                    dma(device, rows);
                view::relabel(rows)
            }
        }

        /// The codes and scales of the gate or the up projection.
        type WideStored<'a, X> = (
            &'a OnChips<X, f8e4m3, WideBlocks>,
            &'a OnChips<X, f32, WideScales>,
        );
        /// The same in every group of slices that holds rows.
        type WideWeight<X, R, B> = (
            Dm<X, f8e4m3, ClWide, SlIn<R, B>, m![{ OutIn<R> }, Hidden % 128]>,
            Dm<X, f32, ClWide, SlIn<R, B>, Lane>,
        );
        /// Rows in registers.
        type WideRows<X, R, B> = (
            Trf<X, f8e4m3, ClWide, SlIn<R, B>, m![B % 8], m![B / 8, Hidden % 128]>,
            Vrf<X, ClWide, SlIn<R, B>, m![B]>,
        );

        impl Fp8Wide {
            pub(super) fn land<X: M + 'static, R: AxisName, B: AxisName>(
                device: &mut Device,
                (codes, scales): WideStored<'_, X>,
            ) -> WideWeight<X, R, B> {
                type Copied<R, B> = m![{ PartOf<m![Inter], R> }, { Copies<R, B> }, Hidden / 128];
                type Alike<R, B> = m![{ EveryPart<R> }, { Copies<R, B> }, Hidden / 128];
                let codes: Dm<X, f8e4m3, ClWide, Copied<R, B>, m![{ OutIn<R> }, Hidden % 128]> =
                    dma(device, codes);
                let scales: Dm<X, f32, ClWide, Alike<R, B>, m![Eight]> = dma(device, scales);
                (view::relabel(codes), view::relabel(scales))
            }

            pub(super) fn hold<X: M + 'static, R: AxisName, B: AxisName>(
                device: &mut Device,
                rows: &Rows<X, R, B>,
            ) -> WideRows<X, R, B> {
                let (codes, scales) =
                    BlockExperts::quantize::<X, _, _, m![B], Hidden>(device, rows.view());
                type Lanes<B> = Packets<m![B % 8, B / 8, Hidden % 128 / 32], m![Hidden % 32]>;
                let codes = contramap::<
                    Trf<X, f8e4m3, ClWide, SlIn<R, B>, m![B % 8], m![B / 8, Hidden % 128]>,
                    { Transport::Direct(Tu::Sub) },
                    Lanes<B>,
                    _,
                >(device, codes.view());
                (codes, BlockExperts::hold::<X, _, _, _>(device, &scales))
            }

            pub(super) fn expand<X: M + 'static, R: AxisName, B: AxisName>(
                device: &mut Device,
                (codes, scales): &WideRows<X, R, B>,
                weight: &WideWeight<X, R, B>,
            ) -> Mid<X, R, B> {
                let by_out = BlockExperts::hold::<X, _, _, _>(device, &weight.1);
                contract(
                    device,
                    Contract::<
                        Mid<X, R, B>,
                        { Transport::Direct(Tu::Main) },
                        ByOutput<OutIn<R>, m![Hidden % 128], B>,
                    >::then(LaneMode::Interleaved, |x| {
                        x.plain()
                            .fours()
                            .mul(scales)
                            .mul1(&by_out)
                            .eights()
                            .reduce_slices::<{ ReduceOp::Sum }, _, OutIn<R>>()
                    }),
                    (weight.0.view(), codes, ()),
                )
            }
        }

        impl<X: M + 'static, R: AxisName, B: AxisName> Landed<X, R, B> {
            /// Runs the gate and up projections of a wave's rows.
            pub(super) fn open(&self, device: &mut Device, rows: Rows<X, R, B>) -> Moved<X, R, B> {
                let factor = self.factor(device, &rows);
                let held = Fp8Wide::hold::<X, R, B>(device, &rows);
                drop(rows);
                let gate = Fp8Wide::expand::<X, R, B>(device, &held, &self.gate);
                let up = Fp8Wide::expand::<X, R, B>(device, &held, &self.up);
                drop(held);
                let act = swiglu(device, (&gate, &up));
                drop((gate, up));
                // Names a slice's eight rows.
                let act: Dm<X, bf16, ClWide, SlMid<R, B>, m![{ OutIn<R> }, Eight]> =
                    view::relabel(act);
                let act = BlockExperts::turn::<X, _, _, OutIn<R>, Eight>(device, &act);
                type Copied<R, B> = m![{ EveryPart<R> }, { Used<R, B> }, 8, Inter / 128];
                // The down projection is linear: a factor on a row's scale is one on its output. On the row
                // itself it would move the rounding to FP8.
                if const { PartsOf::<R>::SIZE > 1 } {
                    let factor = Transpose::gather(device, &factor);
                    let factor = view::relabel::<
                        DmTensorView<_, X, m![1 # 2], m![1 # 256], m![Eight]>,
                        _,
                    >(factor.view());
                    let factor = contramap::<
                        Dm<X, f32, m![2], m![256], m![Eight]>,
                        { Transport::Tdma },
                        (),
                        _,
                    >(device, factor);
                    // As above.
                    let factor: Dm<X, f32, ClDown, SlDown<R, B>, m![Eight]> = view::relabel(factor);
                    type First<E> = m![Eight = 1 # Eight, { E }];
                    let first = view::tile::<m![Eight], 1, First<OutIn<R>>, _>(act.view(), 0);
                    // Every slice of an output part takes the row's activations; its other rows stay
                    // undefined.
                    let mut rows: Dm<X, bf16, m![2], Copied<R, B>, m![B, Inter % 128]> = dm();
                    let place = view::tile::<m![B], 1, m![B = 1 #{!} B, Inter % 128], _>(
                        rows.view_mut(),
                        0,
                    );
                    contramap::<_, { Transport::Tdma }, (), _>(device, (first, place));
                    let act: Dm<X, bf16, ClDown, SlDown<R, B>, m![B, Inter % 128]> =
                        view::relabel(rows);
                    let (codes, scales) =
                        BlockExperts::quantize::<X, _, _, m![B], Inter>(device, act.view());
                    type Row = Packets<m![1], m![Eight]>;
                    let factor = map(
                        device,
                        Map::<Vrf<X, ClDown, SlDown<R, B>, m![Eight]>, Row, { Tu::Sub }>::on(|x| {
                            x.fours().sigmoid().eights()
                        }),
                        factor.view(),
                    );
                    // A lone row's group holds eight.
                    let scales: Dm<X, f32, ClDown, SlDown<R, B>, m![Eight]> = view::relabel(scales);
                    let scales = map(
                        device,
                        Map::<Dm<X, f32, ClDown, SlDown<R, B>, m![Eight]>, Row>::on(|x| {
                            x.fours().mul(&factor).eights()
                        }),
                        scales.view(),
                    );
                    let scales = view::relabel(scales);
                    return Moved { codes, scales };
                }
                // The outputs are whole.
                let act: Dm<X, bf16, ClWide, SlMid<R, B>, m![Eight, Inter % 128]> =
                    view::relabel(act);
                let (codes, scales) =
                    BlockExperts::quantize::<X, _, _, m![Eight], Inter>(device, act.view());
                drop(act);
                let factor = Transpose::gather(device, &factor);
                let factor = map(
                    device,
                    Map::<
                        Vrf<X, ClWide, SlMid<R, B>, m![Eight]>,
                        Packets<m![1], m![Eight]>,
                        { Tu::Sub },
                    >::on(|x| x.fours().sigmoid().eights()),
                    factor.view(),
                );
                let scales = map(
                    device,
                    Map::<Dm<X, f32, ClWide, SlMid<R, B>, m![Eight]>, Packets<m![1], m![Eight]>>::on(
                        |x| x.fours().mul(&factor).eights(),
                    ),
                    scales.view(),
                );
                let (codes, scales) = (
                    view::relabel::<DmTensor<_, X, ClWide, SlMid<R, B>, m![B % 8, Inter % 128]>, _>(
                        codes,
                    ),
                    view::relabel::<DmTensor<_, X, ClWide, SlMid<R, B>, m![B % 8]>, _>(scales),
                );
                let codes = contramap::<
                    Dm<X, f8e4m3, m![2], Copied<R, B>, m![B, Inter % 128]>,
                    { Transport::Tdma },
                    (),
                    _,
                >(device, codes.view());
                let scales = contramap::<
                    Dm<X, f32, m![2], Copied<R, B>, m![B]>,
                    { Transport::Tdma },
                    (),
                    _,
                >(device, scales.view());
                Moved {
                    codes: view::relabel(codes),
                    scales: view::relabel(scales),
                }
            }

            /// The down projection of what [`open`](Self::open) left: a chip's half of the expert's output.
            pub(super) fn close(
                &self,
                device: &mut Device,
                moved: Moved<X, R, B>,
            ) -> OnChips<X, bf16, m![R, Hidden]> {
                let rows = self.reduce(device, moved);
                type Own<R, B> = m![
                    { PartOf<m![Hidden], R> },
                    R / ({ Symbol<B> }) # ({ Symbol<GroupsOf<R>> }),
                    Hidden % 1024 / 128,
                    1 # 2
                ];
                // A row is its group and its place there.
                let rows: Dm<X, bf16, ClDown, Own<R, B>, m![R % ({ Symbol<B> }), { OutDown<R> }]> =
                    view::relabel(rows);
                dma(device, &rows)
            }

            /// [`close`](Self::close), where the sums lie.
            pub(super) fn reduce(
                &self,
                device: &mut Device,
                moved: Moved<X, R, B>,
            ) -> Dm<X, bf16, ClDown, SlOut<R, B>, m![B, { OutDown<R> }]> {
                type Lanes<B> = Packets<m![B % 8, B / 8, Inter % 128 / 32], m![Inter % 32]>;
                let codes = contramap::<
                    Trf<X, f8e4m3, ClDown, SlDown<R, B>, m![B % 8], m![B / 8, Inter % 128]>,
                    { Transport::Direct(Tu::Sub) },
                    Lanes<B>,
                    _,
                >(device, moved.codes.view());
                let scales = BlockExperts::hold::<X, _, _, _>(device, &moved.scales);
                drop(moved);
                let by_out = BlockExperts::hold::<X, _, _, _>(device, &self.down.1);
                let sums = contract(
                    device,
                    Contract::<
                        Dm<X, bf16, ClDown, SlOut<R, B>, m![{ OutDown<R> }, B]>,
                        { Transport::Direct(Tu::Main) },
                        ByOutput<OutDown<R>, m![Inter % 128], B>,
                    >::then(LaneMode::Interleaved, |x| {
                        x.plain()
                            .fours()
                            .mul(&scales)
                            .mul1(&by_out)
                            .eights()
                            .reduce_slices::<{ ReduceOp::Sum }, _, m![{ OutDown<R> }, B / 8]>()
                    }),
                    (self.down.0.view(), &codes, ()),
                );
                BlockExperts::turn::<X, _, _, OutDown<R>, B>(device, &sums)
            }

            /// Each row's product with the expert's gate, on the slice that sums the row.
            fn factor(
                &self,
                device: &mut Device,
                rows: &Rows<X, R, B>,
            ) -> Dm<X, f32, ClWide, SlMid<R, B>, m![Eight, 1 # 8]> {
                type OfRow<B> = Packets<m![B, Hidden % 128 / 8], m![Hidden % 8]>;
                type Alone<B> = Packets<m![B], Lane>;
                let mix = contramap::<
                    Vrf<X, ClWide, SlIn<R, B>, m![Hidden % 128]>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, self.mix.view());
                let part = reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Sum },
                        Dm<X, f32, ClWide, SlIn<R, B>, m![B, 1 # 8]>,
                        Along<Hidden, OfRow<B>, m![B]>,
                    >::on(|x| x.fours().mul(&mix), |sum| sum.pad()),
                    rows.view(),
                );
                let sums = reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Sum },
                        Dm<X, f32, ClWide, SlMid<R, B>, m![B % 8, 1 # 8]>,
                        Slices<Alone<B>, Dealt<m![B % 8]>>,
                    >::dealt::<f32, _, _, _, _, _, _>(|x| x.fours().eights()),
                    part.view(),
                );
                view::relabel(sums)
            }
        }
    }

    pub mod waves {
        //! Waves of 512 rows planned together, in blocks of two sizes.

        use crate::tensor::hbm;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::super::arithmetic::Pointwise;
        use super::blocks::Weights;
        use super::groups::{Arena, Filled, GroupScales, Groups, Members, Offsets, Scales};
        use super::mixture::{BlockwiseMoe, MixtureSum, Rows, Shares};
        use super::route::{
            ByBlocks, Chosen, Live, NARROW, NARROW_AT, Numbers, Ranked, Routed, Router, Routing,
            WIDE, Whole,
        };
        use super::shared::{Fp8Wide, Landed, SharedExpert};
        use super::{Dm, Eight, Expert, Hidden, MaxRows, OnChips, Pe, Slot, TopK};
        use crate::primitives::contramap::Permute;
        use crate::primitives::contramap::moves::{dma, put};
        use crate::primitives::{Keyed, Map, Transport, contramap, flat_map, map};

        axes![
            Wave = 2,
            InWave = 512,
            Half = 4,
            InHalf = 256,
            Parts8 = 8,
            Parts64 = 64,
            Parts128 = 128,
            Groups16 = 16,
            Groups32 = 32,
            B64 = 64,
            B32 = 32,
            B16 = 16,
            B8 = 8,
            R8 = 8,
            R16 = 16,
            Few = 64,
            R128 = 128,
        ];

        /// The first group of narrow blocks.
        const NARROW_GROUP: usize = NARROW_AT / (Pe::SIZE * Slot::SIZE * NARROW);
        const _: () = {
            assert!(
                Wave::SIZE * InWave::SIZE == MaxRows::SIZE
                    && Half::SIZE * InHalf::SIZE == MaxRows::SIZE
            );
            assert!(B64::SIZE == WIDE && B32::SIZE == NARROW);
        };

        type OfWave<E> = m![Wave = 1 # Wave, InWave, { E }];
        type OfHalf<E> = m![Half = 1 # Half, InHalf, { E }];

        /// A step's normalized rows, those of them that are live, and the weights they meet.
        pub struct Mixture<'a, X: M + 'static> {
            pub live: Live<'a, X>,
            pub rows: &'a OnChips<X, bf16, m![MaxRows, Hidden]>,
            pub router: &'a OnChips<X, bf16, m![Expert, Hidden]>,
            pub weights: Weights<'a, X, m![Expert]>,
            pub shared: SharedExpert<'a, X>,
            pub numbers: Numbers<'a, X>,
        }

        /// The mixture's output of the live rows; the others are undefined.
        type Out<X> = OnChips<X, bf16, m![MaxRows, Hidden]>;

        /// A step of few rows is planned as one wave with blocks of its own, so that it does not pay for
        /// the tables and groups of a large one. The caller, which knows its row count, names the bound.
        impl<X: M + 'static> Mixture<'_, X> {
            /// Of one row.
            pub fn lone(&self, device: &mut Device) -> Out<X> {
                let first =
                    view::alias_tile::<m![Parts128], 1, m![R8, Hidden], m![R8, Hidden], _, _, _>(
                        self.rows, 0,
                    );
                let mut out: Out<X> = hbm();
                let place = view::tile::<m![MaxRows], 1, m![MaxRows = 1 #{!} MaxRows, Hidden], _>(
                    out.view_mut(),
                    0,
                );
                BlockwiseMoe::<X>::store_one::<R8, _>(
                    device,
                    &first,
                    self.router,
                    &self.weights,
                    &self.shared,
                    &self.numbers,
                    place,
                );
                out
            }

            /// Of up to 16 rows.
            pub fn sixteen(&self, device: &mut Device) -> Out<X> {
                self.wave::<R16, B8, B8, Whole, Parts64, 8>(device)
            }

            /// Of up to 64 rows.
            pub fn few(&self, device: &mut Device) -> Out<X> {
                self.wave::<Few, B16, B16, Whole, Groups16, 16>(device)
            }

            /// Of the first `count` rows.
            pub fn first(&self, device: &mut Device, count: usize) -> Out<X> {
                if count <= const { R128::SIZE } {
                    return self.wave::<R128, B16, B16, Whole, Parts8, 16>(device);
                }
                if count <= const { InHalf::SIZE } {
                    return self.wave::<InHalf, B32, B16, ByBlocks, Half, 16>(device);
                }
                self.waves(
                    device,
                    count
                        .div_ceil(const { InWave::SIZE })
                        .min(const { Wave::SIZE }),
                )
            }

            fn wave<
                R: AxisName,
                Own: AxisName,
                B: AxisName,
                Ranks: Ranked<X, R>,
                P: AxisName,
                const ROWS: usize,
            >(
                &self,
                device: &mut Device,
            ) -> Out<X> {
                const { assert!(P::SIZE * R::SIZE == MaxRows::SIZE) };
                let first =
                    view::relabel::<HbmTensorView<_, X, m![P, R, Hidden]>, _>(self.rows.view());
                let first =
                    view::tile::<m![P], 1, m![P = 1 # ({ Symbol<P> }), R, Hidden], _>(first, 0);
                let sums = BlockwiseMoe::<X>::wave::<R, Own, B, Ranks, _, ROWS>(
                    device,
                    (first, &self.live),
                    self.router,
                    &self.weights,
                    &self.shared,
                    &self.numbers,
                );
                let mut out: Out<X> = hbm();
                let place =
                    view::relabel::<HbmTensorViewMut<_, X, m![P, R, Hidden]>, _>(out.view_mut());
                let place =
                    view::tile::<m![P], 1, m![P = 1 #{!} ({ Symbol<P> }), R, Hidden], _>(place, 0);
                put(device, sums.view(), place);
                out
            }

            /// Of `waves` waves of 512 rows.
            fn waves(&self, device: &mut Device, waves: usize) -> Out<X> {
                let Self {
                    live,
                    rows,
                    router,
                    weights,
                    shared,
                    numbers,
                } = self;
                let mut out: Out<X> = hbm();
                let by_wave =
                    view::relabel::<HbmTensorView<_, X, m![Wave, InWave, Hidden]>, _>(rows.view());
                let mut ids: OnChips<X, i32, m![Wave, InWave, TopK]> = hbm();
                let mut choices: OnChips<X, f32, m![Wave, InWave, TopK]> = hbm();
                let land = |device: &mut Device, wave: usize| {
                    let rows = view::tile::<m![Wave], 1, OfWave<m![Hidden]>, _>(
                        by_wave.clone(),
                        wave % Wave::SIZE,
                    );
                    Router::<X, InWave>::land(device, rows)
                };
                let router = Router::<X, InWave>::new(device, router);
                // The numbers land behind the first rows, under their scoring.
                let mut landed = land(device, 0);
                let none = WaveCount::none::<X>(device, numbers);
                let experts = Routing::count_experts::<X, InWave, Expert>(device, numbers.counts);
                #[unroll]
                for wave in 0..Wave::SIZE {
                    let place = view::tile::<m![Wave], 1, m![Wave = 1 #{!} Wave, InWave, TopK], _>(
                        ids.view_mut(),
                        wave,
                    );
                    put(device, none.view(), place);
                }
                drop(none);
                for wave in 0..waves {
                    let logits = router.score(device, &landed);
                    landed = land(device, wave + 1);
                    let (id, choice) = Routing::pick_of::<X, InWave, Expert, TopK, TopK>(
                        device, &logits, &experts,
                    );
                    let own = view::relabel::<HbmTensorView<_, X, m![Wave, InWave, Eight]>, _>(
                        numbers.lanes.view(),
                    );
                    let own = view::tile::<m![Wave], 1, OfWave<m![Eight]>, _>(own, wave);
                    let id = Routing::mask_past::<X, InWave, _>(device, &id, own, live);
                    let place = view::tile::<m![Wave], 1, m![Wave = 1 #{!} Wave, InWave, TopK], _>(
                        ids.view_mut(),
                        wave,
                    );
                    put(device, id.view(), place);
                    let place = view::tile::<m![Wave], 1, m![Wave = 1 #{!} Wave, InWave, TopK], _>(
                        choices.view_mut(),
                        wave,
                    );
                    put(device, choice.view(), place);
                }
                drop((router, experts, landed));
                let ids: OnChips<X, i32, m![MaxRows, TopK]> = view::relabel(ids);
                let chosen = Chosen::new(device, &ids, numbers);
                // The shared expert's weights land while the plan computes.
                let mix = shared.land_mix::<InWave, B32>(device);
                let gate_own = Fp8Wide::land::<X, InWave, B32>(device, shared.gate);
                let up_own = Fp8Wide::land::<X, InWave, B32>(device, shared.up);
                let ((wide, narrow), base) = chosen.plan_pairs(device);

                let members = Members::new(device, weights, &wide, 0);
                let gate = members.gate(device);
                let up = members.up(device);
                let own = Landed::<X, InWave, B32> {
                    mix,
                    gate: gate_own,
                    up: up_own,
                    down: shared.land_down::<InWave, B32>(device),
                };
                let places = chosen.places::<ByBlocks>(device, &base);
                drop((chosen, base));
                let down = members.down(device);
                let at = Offsets::<X, MaxRows>::new::<WIDE>(device, &places);
                drop(places);
                let scales = (
                    Scales::new(device, weights, &wide),
                    Scales::new(device, weights, &narrow),
                );
                let mut filled = Filled::<X, Groups16, B64>::new();

                for wave in 0..waves {
                    let rows =
                        view::tile::<m![Wave], 1, OfWave<m![Hidden]>, _>(by_wave.clone(), wave);
                    let rows: Routed<X, InWave, bf16, m![Hidden]> = dma(device, rows);
                    let codes = GroupScales::encode::<X, InWave>(device, rows);
                    let at = [&at.codes, &at.scales].map(|list| {
                        type Rest = m![InWave, TopK];
                        view::alias_tile::<m![Wave], 1, Rest, Rest, _, _, _>(list, wave)
                    });
                    filled.place::<InWave, _>(device, &codes, (at[0].view(), at[1].view()));
                }

                let groups = Groups::<X, Groups16, B64, 0> {
                    weights,
                    plan: &wide,
                    scales: &scales.0,
                    filled: &filled,
                };
                let first = groups.rows(device, 0);
                let own_rows = SharedExpert::<X>::rows::<InWave, B32, _>(
                    device,
                    view::tile::<m![Wave], 1, OfWave<m![Hidden]>, _>(by_wave.clone(), 0),
                );
                let moved = own.open(device, own_rows);
                let mut operands = (first, gate, up, down);
                let mut done: Arena<X, Groups16, B64> = hbm();
                let last = groups.past::<1>();
                for group in 0..last {
                    let turn = groups.open(device, group, operands);
                    operands = groups.close(device, group, turn, &mut done);
                }
                // The last wide group runs while the first narrow one's weights land.
                let members = Members::new(device, weights, &narrow, 0);
                let gate = members.gate(device);
                groups.finish(device, last, operands, &mut done);
                let up = members.up(device);
                let mut shared_out = own.close(device, moved);
                let down = members.down(device);

                let filled = Filled::<X, Groups32, B32> {
                    codes: Filled::<X, Groups16, B64>::regroup(filled.codes),
                    scales: Filled::<X, Groups16, B64>::regroup(filled.scales),
                };
                let mut done: Arena<X, Groups32, B32> = Filled::<X, Groups16, B64>::regroup(done);
                let groups = Groups::<X, Groups32, B32, NARROW_GROUP> {
                    weights,
                    plan: &narrow,
                    scales: &scales.1,
                    filled: &filled,
                };
                let mut operands = (groups.rows(device, 0), gate, up, down);
                let last = groups.past::<1>();
                for group in 0..last {
                    let turn = groups.open(device, group, operands);
                    operands = groups.close(device, group, turn, &mut done);
                }
                groups.finish(device, last, operands, &mut done);

                let choices: OnChips<X, f32, m![Half, InHalf, TopK]> = view::relabel(choices);
                type OfTwo<E> = m![Wave = 1 # Wave, InHalf, { E }];
                let take = |device: &mut Device, half: usize| -> Shares<X, InHalf> {
                    type Rest = m![InHalf, TopK];
                    let places =
                        view::alias_tile::<m![Half], 1, Rest, Rest, _, _, _>(&at.rows, half);
                    flat_map::<Shares<X, InHalf>, Keyed<m![Groups32, Pe, Slot, B32], m![Hidden]>, _>(
                        device,
                        (&done, &*places),
                    )
                };
                let sum = |device: &mut Device,
                           shares: Shares<X, InHalf>,
                           shared: &OnChips<X, bf16, m![InWave, Hidden]>,
                           (half, at): (usize, usize)|
                 -> (Rows<X, InHalf>, OnChips<X, bf16, m![InHalf, Hidden]>) {
                    let shared = view::relabel::<
                        HbmTensorView<_, X, m![Wave, InHalf, Hidden]>,
                        _,
                    >(shared.view());
                    let shared = view::tile::<m![Wave], 1, OfTwo<m![Hidden]>, _>(shared, at);
                    let shared = MixtureSum::term::<X, InHalf, _>(device, shared);
                    let choices =
                        view::tile::<m![Half], 1, OfHalf<m![TopK]>, _>(choices.view(), half);
                    let own = MixtureSum::combine_local::<X, InHalf, _>(device, &shares, choices, &shared);
                    let sent: OnChips<X, bf16, m![InHalf, Hidden]> = dma(device, &own);
                    let peer = contramap::<
                        OnChips<X, bf16, m![InHalf, Hidden]>,
                        { Transport::Pdma },
                        Permute<{ &[1, 0] }>,
                        _,
                    >(device, &sent);
                    (own, peer)
                };
                let mut add = |device: &mut Device,
                               half: usize,
                               (own, peer): (
                    Rows<X, InHalf>,
                    OnChips<X, bf16, m![InHalf, Hidden]>,
                )| {
                    let peer: Rows<X, InHalf> = dma(device, &peer);
                    let sums: Rows<X, InHalf> = Pointwise::add(device, (&own, &peer));
                    let place = view::relabel::<HbmTensorViewMut<_, X, m![Half, InHalf, Hidden]>, _>(
                        out.view_mut(),
                    );
                    let place = view::tile::<m![Half], 1, m![Half = 1 #{!} Half, InHalf, Hidden], _>(
                        place, half,
                    );
                    put(device, sums.view(), place);
                };
                let mut shares = take(device, 0);
                let last = waves - 1;
                for wave in 0..last {
                    // The next wave's shared expert runs while this wave's halves cross.
                    let next = SharedExpert::<X>::rows::<InWave, B32, _>(
                        device,
                        view::tile::<m![Wave], 1, OfWave<m![Hidden]>, _>(by_wave.clone(), wave + 1),
                    );
                    let first = sum(device, shares, &shared_out, (2 * wave, 0));
                    let second = take(device, 2 * wave + 1);
                    let moved = own.open(device, next);
                    let second = sum(device, second, &shared_out, (2 * wave + 1, 1));
                    shares = take(device, 2 * wave + 2);
                    add(device, 2 * wave, first);
                    shared_out = own.close(device, moved);
                    add(device, 2 * wave + 1, second);
                }
                let first = sum(device, shares, &shared_out, (2 * last, 0));
                let second = take(device, 2 * last + 1);
                let second = sum(device, second, &shared_out, (2 * last + 1, 1));
                add(device, 2 * last, first);
                add(device, 2 * last + 1, second);
                out
            }
        }

        /// The waves that a mixture of a batch takes.
        struct WaveCount;

        impl WaveCount {
            /// The choices of a wave that holds no row: -1, below every number.
            fn none<X: M + 'static>(
                device: &mut Device,
                numbers: &Numbers<'_, X>,
            ) -> Routed<X, InWave, i32, m![TopK]> {
                let some: Dm<X, i32, m![256], m![MaxRows / 8 = 1, MaxRows % 8]> = dma(
                    device,
                    view::tile::<m![MaxRows / 8], 1, m![MaxRows / 8 = 1 # 128, MaxRows % 8], _>(
                        numbers.counts.view(),
                        0,
                    ),
                );
                let some: Routed<X, InWave, i32, m![TopK]> = view::relabel(some);
                map(
                    device,
                    Map::<Routed<X, InWave, i32, m![TopK]>>::words(|x| x.min(-1)),
                    some.view(),
                )
            }
        }
    }

    pub mod decode_one {
        //! One row through its eight experts and the shared one: the row's choices name the experts, so
        //! nothing is planned and no row is placed.
        //!
        //! - Each expert fills a sixteenth of the slices, an eighth of a chip's half of its outputs a
        //!   slice.
        //! - The shared expert runs while the experts' weights land.

        use crate::primitives::contract::LaneMode;
        use crate::primitives::order::Lanes as _;
        use crate::tensor::dm;
        use crate::tensor::hbm;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::super::arithmetic::Pointwise;
        use super::super::super::transpose::Transpose;
        use super::super::super::weighted::WeightedSum;
        use super::blocks::{
            BlockExperts, ByOutput, ClDown, ClWide, DownTable, Lane, Weights, WideTable,
        };
        use super::mixture::BlockwiseMoe;
        use super::route::{Numbers, Routing};
        use super::shared::{Fp8Wide, Landed, OutDown, SharedExpert, SlOut};
        use super::{Eight, Expert, Hidden, Inter, Lone, OnChips, Pe, TopK};
        use crate::functional::activation::swiglu;
        use crate::primitives::contramap::Permute;
        use crate::primitives::contramap::moves::{dma, put, to_hbm};
        use crate::primitives::order::Packets;
        use crate::primitives::{Contract, Keyed, Transport, contract, contramap, flat_map};

        axes![Duo = 2, Side = 2];

        type Dm<X, D, C, Sl, E> = DmTensor<D, X, C, Sl, E>;
        type Vrf<X, C, Sl, E> = VrfTensor<f32, X, C, Sl, E>;
        type Trf<X, C, Sl, E> = TrfTensor<f8e4m3, X, C, Sl, m![Eight], E>;
        /// The experts of a row, by PE and place.
        type Picked<X> = SpmTensor<i32, X, m![2], m![1 # 4], m![Pe, Duo]>;
        /// The slices of a picked expert's gate and up projections, and of its down projection.
        type SlWide = m![Pe, Duo, Inter % 128 / 32, Hidden / 256];
        type SlSum = m![Pe, Duo, Inter % 128 / 32, 1 # 8];
        type SlDown = m![Pe, Duo, Hidden % 1024 / 64, Inter / 128];
        type SlExpert = m![Pe, Duo, Hidden % 1024 / 64, 1 # 2];
        /// A gate or up weight of the picked experts, and its scales.
        type Wide<X> = (
            Dm<X, f8e4m3, ClWide, SlWide, m![Inter % 32, Hidden % 256]>,
            Dm<X, f32, ClWide, SlWide, m![Hidden % 256 / 128, 1 # 8]>,
        );
        /// The row in registers, first of eight.
        type Held<X> = (
            Trf<X, ClWide, SlWide, m![Hidden % 256]>,
            Vrf<X, ClWide, SlWide, m![Hidden % 256 / 128, Eight]>,
        );
        type Sums<X> = Dm<X, bf16, ClWide, SlSum, m![Inter % 32, Eight]>;

        /// A row's columns, 64 a slice.
        type SlRow = m![Hidden % 1024 / 64, 1 # 16];

        type DownWeight<X> = (
            Dm<X, f8e4m3, ClDown, SlDown, m![Hidden % 64, Inter % 128]>,
            Dm<X, f32, ClDown, SlDown, Lane>,
        );

        impl<X: M + 'static> BlockwiseMoe<X> {
            /// The mixture of the first of eight rows; the others that it returns are undefined.
            pub fn decode_one<R: AxisName>(
                device: &mut Device,
                rows: &OnChips<X, bf16, m![R, Hidden]>,
                router: &OnChips<X, bf16, m![Expert, Hidden]>,
                weights: &Weights<'_, X, m![Expert]>,
                shared: &SharedExpert<'_, X>,
                numbers: &Numbers<'_, X>,
            ) -> OnChips<X, bf16, m![R, Hidden]> {
                let mut out: OnChips<X, bf16, m![R, Hidden]> = hbm();
                let first = view::tile::<m![R], 1, m![R = 1 #{!} ({ Symbol<R> }), Hidden], _>(
                    out.view_mut(),
                    0,
                );
                Self::store_one(device, rows, router, weights, shared, numbers, first);
                out
            }

            /// [`decode_one`](Self::decode_one) into the place of its row.
            pub(super) fn store_one<R: AxisName, E: M>(
                device: &mut Device,
                rows: &OnChips<X, bf16, m![R, Hidden]>,
                router: &OnChips<X, bf16, m![Expert, Hidden]>,
                weights: &Weights<'_, X, m![Expert]>,
                shared: &SharedExpert<'_, X>,
                numbers: &Numbers<'_, X>,
                out: HbmTensorViewMut<'_, bf16, X, E>,
            ) {
                const { assert!(R::SIZE == Eight::SIZE) };
                type Row<X> = Dm<X, bf16, ClDown, SlRow, m![Hidden % 64]>;
                let logits = Routing::score::<X, R, _>(device, rows.view(), router);
                let experts = Routing::count_experts::<X, R, Expert>(device, numbers.counts);
                // These land under the selection.
                let own_rows = SharedExpert::<X>::rows::<R, R, _>(device, rows.view());
                let gate_own = Fp8Wide::land::<X, R, R>(device, shared.gate);
                let up_own = Fp8Wide::land::<X, R, R>(device, shared.up);
                let mix = shared.land_mix::<R, R>(device);
                let row: Dm<
                    X,
                    bf16,
                    m![2],
                    m![32, Hidden / 256],
                    m![Hidden % 256 / 128, R, Hidden % 128],
                > = dma(device, rows);
                let (ids, choices) =
                    Routing::pick_of::<X, R, Expert, TopK, TopK>(device, &logits, &experts);
                drop((logits, experts));
                let ids = view::relabel::<DmTensorView<_, X, m![1 # 2], m![1 # 256], m![Pe, Duo]>, _>(
                    ids.view(),
                );
                let picked =
                    contramap::<Lone<X, i32, m![Pe, Duo]>, { Transport::Tdma }, (), _>(device, ids);
                let picked =
                    contramap::<Picked<X>, { Transport::Tdma }, (), _>(device, picked.view());
                let gate = LoneRow::wide::<X>(device, weights.gate, &picked);
                // Behind the first gather: the experts' numbers wait for every transfer ahead of them.
                let own = Landed::<X, R, R> {
                    mix,
                    gate: gate_own,
                    up: up_own,
                    down: shared.land_down::<R, R>(device),
                };
                let choices = view::relabel::<
                    DmTensorView<_, X, m![1 # 2], m![1 # 256], m![TopK]>,
                    _,
                >(choices.view());
                let choices: OnChips<X, f32, m![TopK]> = to_hbm(device, choices);
                let up = LoneRow::wide::<X>(device, weights.up, &picked);
                let down = LoneRow::down::<X>(device, weights.down, &picked);
                drop(picked);
                let choices: Dm<X, f32, m![2], m![16, 1 # 16], m![TopK]> = dma(device, &choices);
                let moved = own.open(device, own_rows);
                let held = LoneRow::hold_row::<X, R>(device, row);
                let gated = LoneRow::expand::<X>(device, &held, &gate);
                drop(gate);
                let upped = LoneRow::expand::<X>(device, &held, &up);
                drop((held, up));
                let act = swiglu(device, (&gated, &upped));
                drop((gated, upped));
                let act = LoneRow::move_first::<X>(device, act);
                let own = own.reduce(device, moved);
                type First<E> = m![Eight = 1 # Eight, { E }];
                let own = view::relabel::<
                    DmTensorView<_, X, ClDown, SlOut<R, R>, m![Eight, { OutDown<R> }]>,
                    _,
                >(own.view());
                let own = view::tile::<m![Eight], 1, First<OutDown<R>>, _>(own, 0);
                let own = contramap::<Row<X>, { Transport::Tdma }, (), _>(device, own);
                let rows = LoneRow::reduce::<X>(device, act, &down);
                let shares = view::relabel::<
                    DmTensorView<
                        _,
                        X,
                        ClDown,
                        m![TopK, Hidden % 1024 / 64, 1 # 2],
                        m![Eight, Hidden % 64],
                    >,
                    _,
                >(rows.view());
                let shares = view::tile::<m![Eight], 1, First<m![Hidden % 64]>, _>(shares, 0);
                let shares = contramap::<
                    Dm<X, bf16, ClDown, SlRow, m![TopK, Hidden % 64]>,
                    { Transport::Tdma },
                    (),
                    _,
                >(device, shares);
                // Every slice holds the row's weights.
                let choices: Dm<X, f32, ClDown, SlRow, m![TopK]> = view::relabel(choices);
                let choices = Transpose::unpack::<8, _, _, _, _, m![TopK]>(device, &choices);
                type Each = Packets<m![TopK], Lane>;
                let choices = contramap::<
                    Vrf<X, ClDown, SlRow, m![TopK, 1 # 8]>,
                    { Transport::Direct(Tu::Sub) },
                    Each,
                    _,
                >(device, choices.view());
                let own = contramap::<
                    Vrf<X, ClDown, SlRow, m![Hidden % 64]>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, own.view());
                let half: Row<X> = WeightedSum::sum_choices(device, &shares, &choices, &own);
                let peer = contramap::<Row<X>, { Transport::Tdma }, Permute<{ &[1, 0] }>, _>(
                    device, &half,
                );
                let whole: Row<X> = Pointwise::add(device, (&half, &peer));
                put(device, whole.view(), out);
            }
        }

        /// The experts of one row.
        struct LoneRow;

        impl LoneRow {
            fn gather<X: M + 'static, D: MaterializableScalar, W: M, C: M, Sl: M, E: M>(
                device: &mut Device,
                table: &OnChips<X, D, Pair<m![Expert], W>>,
                picked: &Picked<X>,
            ) -> Dm<X, D, C, Sl, E> {
                flat_map::<Dm<X, D, C, Sl, E>, Keyed<m![Expert], W>, _>(device, (table, picked))
            }

            /// A gate or up weight of the picked experts.
            fn wide<X: M + 'static>(
                device: &mut Device,
                (codes, scales): WideTable<'_, X, m![Expert]>,
                picked: &Picked<X>,
            ) -> Wide<X> {
                let codes = LoneRow::gather::<X, _, _, _, _, _>(device, codes, picked);
                type Copied = m![Pe, Duo, 4, Hidden / 256];
                let scales: Dm<X, f32, ClWide, Copied, m![Hidden % 256 / 128, Eight]> =
                    LoneRow::gather::<X, _, _, _, _, _>(device, scales, picked);
                (codes, view::relabel(scales))
            }

            fn down<X: M + 'static>(
                device: &mut Device,
                (codes, scales): DownTable<'_, X, m![Expert]>,
                picked: &Picked<X>,
            ) -> DownWeight<X> {
                let codes = LoneRow::gather::<X, _, _, _, _, _>(device, codes, picked);
                type Copied = m![Pe, Duo, Hidden % 1024 / 128, 2, Inter / 128];
                let scales: Dm<X, f32, ClDown, Copied, m![Eight]> =
                    LoneRow::gather::<X, _, _, _, _, _>(device, scales, picked);
                (codes, view::relabel(scales))
            }

            fn hold_row<X: M + 'static, R: AxisName>(
                device: &mut Device,
                row: Dm<
                    X,
                    bf16,
                    m![2],
                    m![32, Hidden / 256],
                    m![Hidden % 256 / 128, R, Hidden % 128],
                >,
            ) -> Held<X> {
                // Every group of slices holds the same rows; the two input blocks take a second name, so
                // that a scale spans one of them.
                let row: Dm<X, bf16, ClWide, SlWide, m![{ m![Side, Eight] }, Hidden % 128]> =
                    view::relabel(row);
                let (codes, scales) =
                    BlockExperts::quantize::<X, _, _, m![Side, Eight], Hidden>(device, row.view());
                // Inverse of the naming above.
                let (codes, scales): (
                    Dm<X, f8e4m3, ClWide, SlWide, m![Hidden % 256 / 128, Eight, Hidden % 128]>,
                    Dm<X, f32, ClWide, SlWide, m![Hidden % 256 / 128, Eight]>,
                ) = (view::relabel(codes), view::relabel(scales));
                type Lanes = Packets<m![Eight, Hidden % 256 / 32], m![Hidden % 32]>;
                let codes = contramap::<
                    Trf<X, ClWide, SlWide, m![Hidden % 256]>,
                    { Transport::Direct(Tu::Sub) },
                    Lanes,
                    _,
                >(device, codes.view());
                (codes, BlockExperts::hold::<X, _, _, _>(device, &scales))
            }

            fn expand<X: M + 'static>(
                device: &mut Device,
                (codes, scales): &Held<X>,
                weight: &Wide<X>,
            ) -> Sums<X> {
                let by_out = BlockExperts::hold::<X, _, _, _>(device, &weight.1);
                contract(
                    device,
                    Contract::<
                        Sums<X>,
                        { Transport::Direct(Tu::Main) },
                        ByOutput<m![Inter % 32], m![Hidden % 256], Eight>,
                    >::then(LaneMode::Interleaved, |x| {
                        x.plain().fours().mul(scales).mul1(&by_out).reduce::<{ ReduceOp::Sum }, Hidden, m![{ m![Inter % 32, Eight / 8] }, { m![Eight % 8] } / 4], m![{ m![Eight % 8] } % 4]>().eights().reduce_slices::<{ ReduceOp::Sum }, _, m![Inter % 32]>()
                    }),
                    (weight.0.view(), codes, ()),
                )
            }

            /// The activations of the first of eight rows, on the slices of the down projection.
            fn move_first<X: M + 'static>(
                device: &mut Device,
                act: Sums<X>,
            ) -> Dm<X, bf16, ClDown, SlDown, m![Eight, Inter % 128]> {
                let act = BlockExperts::turn::<X, _, _, m![Inter % 32], Eight>(device, &act);
                type First<E> = m![Eight = 1 # Eight, { E }];
                type Copied = m![Pe, Duo, 16, Inter / 128];
                let first = view::tile::<m![Eight], 1, First<m![Inter % 32]>, _>(act.view(), 0);
                let mut rows: Dm<X, bf16, m![2], Copied, m![Eight, Inter % 128]> = dm();
                let place = view::tile::<m![Eight], 1, m![Eight = 1 #{!} Eight, Inter % 128], _>(
                    rows.view_mut(),
                    0,
                );
                contramap::<_, { Transport::Tdma }, (), _>(device, (first, place));
                view::relabel(rows)
            }

            /// The down projection of eight rows.
            fn reduce<X: M + 'static>(
                device: &mut Device,
                act: Dm<X, bf16, ClDown, SlDown, m![Eight, Inter % 128]>,
                weight: &DownWeight<X>,
            ) -> Dm<X, bf16, ClDown, SlExpert, m![Eight, Hidden % 64]> {
                let (codes, scales) =
                    BlockExperts::quantize::<X, _, _, m![Eight], Inter>(device, act.view());
                drop(act);
                type Lanes = Packets<m![Eight, Inter % 128 / 32], m![Inter % 32]>;
                let codes = contramap::<
                    Trf<X, ClDown, SlDown, m![Inter % 128]>,
                    { Transport::Direct(Tu::Sub) },
                    Lanes,
                    _,
                >(device, codes.view());
                let scales = BlockExperts::hold::<X, _, _, _>(device, &scales);
                let by_out = BlockExperts::hold::<X, _, _, _>(device, &weight.1);
                let sums = contract(
                    device,
                    Contract::<
                        Dm<X, bf16, ClDown, SlExpert, m![Hidden % 64, Eight]>,
                        { Transport::Direct(Tu::Main) },
                        ByOutput<m![Hidden % 64], m![Inter % 128], Eight>,
                    >::then(LaneMode::Interleaved, |x| {
                        x.plain()
                            .fours()
                            .mul(&scales)
                            .mul1(&by_out)
                            .eights()
                            .reduce_slices::<{ ReduceOp::Sum }, _, m![Hidden % 64]>()
                    }),
                    (weight.0.view(), &codes, ()),
                );
                BlockExperts::turn::<X, _, _, m![Hidden % 64], Eight>(device, &sums)
            }
        }
    }
}

pub mod passes {
    //! Projections whose passes the slices hold whole, by how many rows a pass takes.

    pub mod fanned {
        //! The passes around a mixer whose E4M3 weights carry a scale for every 128 outputs and 128 inputs:
        //! a pass's rows summed into the residual and normalized, their projections, and the mixer's rows
        //! back.
        //!
        //! - A pass holds 128 row places of a cluster. Fewer rows are copied, so that each copy multiplies
        //!   outputs of its own: [`Pass`] names the copies.
        //! - A weight lands once a layer and stays in place while the passes' rows change in registers.

        use crate::primitives::contract::LaneMode;
        use crate::primitives::order::Lanes as _;
        use crate::tensor::dm;
        use crate::tensor::layout::Cells;
        use crate::tensor::view;
        use core::marker::PhantomData;

        use crate::tensor::prelude::*;

        use super::super::super::arithmetic::Pointwise;
        use super::super::super::moments::Moments;
        use super::super::super::recurrent::map::Exchange;
        use super::super::moe::blocks::{BlockExperts, ByOutput};
        use crate::functional::normalization::EPSILON;
        use crate::primitives::contramap::Permute;
        use crate::primitives::contramap::moves::{dma, fill, hold, put, switch_hold};
        use crate::primitives::order::Packets;
        use crate::primitives::{Contract, Map, Transport, contract, contramap, map};
        use crate::tensor::layout::Switched;

        axes![
            Cl = 2,
            Row2 = 2,
            Eight = 8,
            R8 = 8,
            R16 = 16,
            R64 = 64,
            R128 = 128,
            Out1 = 1,
            Out2 = 2,
            Out8 = 8,
            Out16 = 16,
        ];

        /// The passes of `R` rows that hold `Rows`.
        #[derive(Clone, Debug)]
        pub struct PassesOf<Rows, R>(PhantomData<fn() -> (Rows, R)>);

        impl<Rows: AxisName, R: AxisName> AxisName for PassesOf<Rows, R> {
            const NAME: Ident = Ident::new("PassesOf");
            const SIZE: usize = Rows::SIZE / R::SIZE;
        }

        /// `P` passes of `E`.
        pub type PassHbm<X, P, E, D = bf16> = HbmTensor<D, X, Pair<Symbol<P>, E>>;
        pub type RowsHbm<X, P, R, In> = PassHbm<X, P, m![R, In]>;
        pub(crate) type Dm<D, X, S, E> = DmTensor<D, X, m![Cl], S, E>;
        pub(crate) type Vrf<X, S, E> = VrfTensor<f32, X, m![Cl], S, E>;

        // # Rows
        /// A pass's rows in every copy, a block of features a slice.
        pub type Act<X, Rep, R, In, D = bf16> =
            Dm<D, X, Pair<Rep, m![R / 8, In / 128]>, m![R % 8, In % 128]>;
        /// The slices of the outputs `Fan` in each copy.
        pub type Out<Rep, Fan, In> = Pair<Rep, Pair<Fan, m![In / 128]>>;
        /// A pass's rows in FP8, and a scale a row and block.
        pub type Codes<X, Rep, R, In> = (
            Act<X, Rep, R, In, f8e4m3>,
            Dm<f32, X, Pair<Rep, m![R / 8, In / 128]>, m![R % 8]>,
        );
        /// The same in the registers of every slice that multiplies them.
        pub type Held<X, Rep, Fan, R, In> = (
            TrfTensor<f8e4m3, X, m![Cl], Out<Rep, Fan, In>, m![R % 8], m![R / 8, In % 128]>,
            Vrf<X, Out<Rep, Fan, In>, m![R]>,
        );

        // # Weights
        /// The codes of a weight in blocks of 128 outputs by 128 inputs, and their scales, each in the
        /// lanes `L`.
        pub type Blocks<'a, X, O, I, L> = (
            &'a HbmTensor<f8e4m3, X, m![O / 128, I / 128, O % 128, I % 128]>,
            &'a HbmTensor<f32, X, m![O / 128, I / 128, L]>,
        );
        /// [`Blocks`] in tiles of 16 outputs, so that the few slices that hold a short projection take
        /// turns.
        pub type Tiles<'a, X, O, I, L> = (
            &'a HbmTensor<f8e4m3, X, m![O / 16, I / 128, O % 16, I % 128]>,
            &'a HbmTensor<f32, X, m![O / 16, I / 128, L]>,
        );
        /// A weight of outputs `E` a slice, with the scales `S` of its runs, each in the first of eight
        /// lanes. Registers take no axis of one element beside padding, so one scale is `1 # 8` alone.
        pub type Landed<X, Rep, Fan, E, S, In> = (
            Dm<f8e4m3, X, Out<Rep, Fan, In>, Pair<E, m![In % 128]>>,
            Dm<f32, X, Out<Rep, Fan, In>, S>,
        );
        pub type Loaded<X, Rep, Fan, E, S, In> = (
            Dm<f8e4m3, X, Out<Rep, Fan, In>, Pair<E, m![In % 128]>>,
            Vrf<X, Out<Rep, Fan, In>, S>,
        );

        // # Products
        /// Outputs `E` of the rows whose copy computes them.
        type Products<X, Rep, Fan, R, E> =
            Dm<bf16, X, Pair<Rep, Pair<Fan, m![R / 8 # 16]>>, m![R % 8, { E }]>;

        /// A pass of `R` rows. `Rep` names the slice groups that hold it, `Copies` its copies as they land
        /// and `First` the first of them; `Fan` names the copies of a row group in one.
        pub struct Pass<X, R, Rep, Copies, First, Fan>(
            PhantomData<(X, R, Rep, Copies, First, Fan)>,
        );

        pub type Pass8<X> = Pass<X, R8, m![Out16], m![16], m![1 # 16], m![Out1]>;
        pub type Pass16<X> = Pass<X, R16, m![Out8], m![8], m![1 # 8], m![Out2]>;
        pub type Pass64<X> = Pass<X, R64, m![Row2], m![2], m![1 # 2], m![Out8]>;
        pub type Pass128<X> = Pass<X, R128, m![Out1], m![1], m![1], m![Out1]>;

        impl<X, R, Rep, Copies, First, Fan> Pass<X, R, Rep, Copies, First, Fan>
        where
            X: M + 'static,
            R: AxisName,
            Rep: Cells,
            Copies: Cells,
            First: Cells,
            Fan: Cells,
        {
            /// Pass `at` of `rows`, in every copy.
            pub fn load<P: AxisName, In: AxisName>(
                device: &mut Device,
                rows: &RowsHbm<X, P, R, In>,
                at: usize,
            ) -> Act<X, Rep, R, In> {
                type Both<X, Copies, R, In> = DmTensor<
                    bf16,
                    X,
                    m![2],
                    Pair<Copies, m![R / 8, In / 128]>,
                    m![R % 8, In % 128],
                >;
                let rows =
                    view::tile::<m![P], 1, m![P = 1 # ({ Symbol<P> }), R, In], _>(rows.view(), at);
                view::relabel(dma::<Both<X, Copies, R, In>, _>(device, rows))
            }

            /// Stores the first copy of a pass.
            pub fn store<P: AxisName, H: AxisName>(
                device: &mut Device,
                rows: Act<X, Rep, R, H>,
                into: &mut RowsHbm<X, P, R, H>,
                at: usize,
            ) {
                type Copy<X, First, R, H> =
                    DmTensor<bf16, X, m![Cl], Pair<First, m![R / 8, H / 128]>, m![R % 8, H % 128]>;
                let rows: Copy<X, First, R, H> = view::relabel(rows);
                FannedPass::store(device, FannedPass::cluster(&rows, 0), into, at);
            }

            /// `rows + more` of a pass, and the same rows normalized by one more than `gain`.
            pub fn seam<P: AxisName, H: AxisName>(
                device: &mut Device,
                (rows, more): (&RowsHbm<X, P, R, H>, &RowsHbm<X, P, R, H>),
                gain: &HbmTensor<bf16, X, m![H]>,
                at: usize,
            ) -> (Act<X, Rep, R, H>, Act<X, Rep, R, H>) {
                type Sl<Rep, R, H> = Pair<Rep, m![R / 8, H / 128]>;
                type Stat<X, S> = Dm<f32, X, S, m![R8, 1 # 8]>;
                type Gain<X, H> = DmTensor<bf16, X, m![2], m![16, H / 128], m![H % 128]>;
                type Eights<H> = Packets<m![H % 128 / 8], m![H % 8]>;
                let rows = Self::load(device, rows, at);
                let more = Self::load(device, more, at);
                let gain: Gain<X, H> = dma(device, gain);
                let gain: Dm<bf16, X, Sl<Rep, R, H>, m![H % 128]> = view::relabel(gain);
                let sum: Act<X, Rep, R, H> = Pointwise::add(device, (&rows, &more));
                drop((rows, more));
                let named: Dm<bf16, X, Sl<Rep, R, H>, m![R8, H % 128]> = view::relabel(sum);
                let squares: Stat<X, Pair<Rep, m![R / 8, 16]>> =
                    Moments::square_sum::<H, _, _, _, _, _, _>(device, &named);
                let squares: Stat<X, Sl<Rep, R, H>> = view::relabel(squares);
                let inverse = Moments::inv_loaded::<m![H], EPSILON, _, _, _, _>(device, &squares);
                let gain = map(
                    device,
                    Map::<Vrf<X, Sl<Rep, R, H>, m![H % 128]>, Eights<H>, { Tu::Sub }>::on(|x| {
                        x.fours().add(1.0_f32).eights()
                    }),
                    gain.view(),
                );
                let normed = map(
                    device,
                    Map::<Dm<bf16, X, Sl<Rep, R, H>, m![R8, H % 128]>>::on(|x| {
                        x.mul(&inverse).mul1(&gain)
                    }),
                    named.view(),
                );
                (view::relabel(named), view::relabel(normed))
            }

            /// Stores `rows + more` of a pass.
            pub fn settle<P: AxisName, H: AxisName>(
                device: &mut Device,
                (rows, more): (&RowsHbm<X, P, R, H>, &RowsHbm<X, P, R, H>),
                into: &mut RowsHbm<X, P, R, H>,
                at: usize,
            ) {
                let rows = Self::load(device, rows, at);
                let more = Self::load(device, more, at);
                let sum: Act<X, Rep, R, H> = Pointwise::add(device, (&rows, &more));
                Self::store(device, sum, into, at);
            }

            /// [`Self::seam`] storing the summed rows; gives the normalized ones.
            pub fn enter<P: AxisName, H: AxisName>(
                device: &mut Device,
                rows: (&RowsHbm<X, P, R, H>, &RowsHbm<X, P, R, H>),
                gain: &HbmTensor<bf16, X, m![H]>,
                into: &mut RowsHbm<X, P, R, H>,
                at: usize,
            ) -> Act<X, Rep, R, H> {
                let (sum, normed) = Self::seam(device, rows, gain, at);
                Self::store(device, sum, into, at);
                normed
            }

            pub fn quantize<In: AxisName>(
                device: &mut Device,
                rows: &Act<X, Rep, R, In>,
            ) -> Codes<X, Rep, R, In> {
                BlockExperts::quantize::<X, _, _, m![R % 8], In>(device, rows.view())
            }

            /// Spreads each row group over the `Fan` slices that hold its outputs.
            pub fn hold<In: AxisName>(
                device: &mut Device,
                (codes, scales): &Codes<X, Rep, R, In>,
            ) -> Held<X, Rep, Fan, R, In>
            where
                Pair<Rep, m![R / 8, In / 128]>: Switched,
            {
                let scales = switch_hold(device, scales);
                (switch_hold(device, codes), scales)
            }

            /// A weight of 4096 outputs, 128 a slice.
            pub fn land_128<O: AxisName, H: AxisName, L: AxisName>(
                device: &mut Device,
                (codes, scales): Blocks<'_, X, O, H, L>,
            ) -> Landed<X, Rep, Fan, m![O % 128], m![1 # 8], H> {
                type Land<D, X, O, H, E> =
                    DmTensor<D, X, m![O / 2048], m![O % 2048 / 128, H / 128], E>;
                // The scales land first: a slice's codes take longer than what needs the scales.
                let scales: Land<f32, X, O, H, m![L]> = dma(device, scales);
                let codes: Land<f8e4m3, X, O, H, m![O % 128, H % 128]> = dma(device, codes);
                (view::relabel(codes), view::relabel(scales))
            }

            /// A weight of 2048 outputs, 64 a slice.
            pub fn land_64<O: AxisName, In: AxisName, L: AxisName>(
                device: &mut Device,
                (codes, scales): Blocks<'_, X, O, In, L>,
            ) -> Landed<X, Rep, Fan, m![O % 64], m![1 # 8], In> {
                type Land<D, X, O, Half, In, E> =
                    DmTensor<D, X, m![O / 1024], m![O % 1024 / 128, { Half }, In / 128], E>;
                let scales: Land<f32, X, O, m![2], In, m![L]> = dma(device, scales);
                let codes: Land<f8e4m3, X, O, m![O % 128 / 64], In, m![O % 64, In % 128]> =
                    dma(device, codes);
                (view::relabel(codes), view::relabel(scales))
            }

            /// Fills the scales' registers.
            pub fn ready<E: M, S: M, In: AxisName>(
                device: &mut Device,
                (codes, scales): Landed<X, Rep, Fan, E, S, In>,
            ) -> Loaded<X, Rep, Fan, E, S, In> {
                let scales = hold(device, &scales);
                (codes, scales)
            }

            /// The products of a pass's rows with outputs `E` of every copy.
            pub fn project<E: Cells, S: M, In: AxisName>(
                device: &mut Device,
                rows: &Held<X, Rep, Fan, R, In>,
                weight: &Loaded<X, Rep, Fan, E, S, In>,
            ) -> Products<X, Rep, Fan, R, E> {
                type Sl<Rep, Fan, R> = Pair<Rep, Pair<Fan, m![R / 8 # 16]>>;
                let sums = contract(
                    device,
                    Contract::<
                        Dm<bf16, X, Sl<Rep, Fan, R>, m![{ E }, R % 8]>,
                        { Transport::Direct(Tu::Main) },
                        ByOutput<E, m![In % 128], R>,
                    >::then(LaneMode::Interleaved, |x| {
                        x.plain()
                            .fours()
                            .mul(&rows.1)
                            .mul1(&weight.1)
                            .eights()
                            .reduce_slices::<{ ReduceOp::Sum }, _, E>()
                    }),
                    (weight.0.view(), &rows.0, ()),
                );
                let sums: Dm<bf16, X, Sl<Rep, Fan, R>, m![{ E }, Eight]> = view::relabel(sums);
                view::relabel(BlockExperts::turn::<X, _, _, E, Eight>(device, &sums))
            }

            /// The rows of 2048 outputs.
            pub fn values<P: AxisName, O: AxisName, H: AxisName>(
                device: &mut Device,
                rows: &Held<X, Rep, Fan, R, H>,
                weight: &Loaded<X, Rep, Fan, m![O % 64], m![1 # 8], H>,
                into: &mut RowsHbm<X, P, R, O>,
                at: usize,
            ) {
                let rows = Self::project(device, rows, weight);
                Self::store_64(device, rows, into, at);
            }

            /// A mixer's rows back to the hidden size, summed over the chips that split its inputs.
            pub fn back<P: AxisName, H: AxisName, V: AxisName>(
                device: &mut Device,
                rows: &Held<X, Rep, Fan, R, V>,
                weight: &Loaded<X, Rep, Fan, m![H % 64], m![1 # 8], V>,
                into: &mut RowsHbm<X, P, R, H>,
                at: usize,
            ) {
                const { assert!(X::SIZE == 2) };
                type Own<X, Rep, Fan, R, H> = Products<X, Rep, Fan, R, m![H % 64]>;
                let own: Own<X, Rep, Fan, R, H> = Self::project(device, rows, weight);
                let peer = contramap::<
                    Own<X, Rep, Fan, R, H>,
                    { Transport::Tdma },
                    Permute<{ &[1, 0] }>,
                    _,
                >(device, &own);
                let sum: Own<X, Rep, Fan, R, H> = Pointwise::add(device, (&own, &peer));
                Self::store_64(device, sum, into, at);
            }

            /// Neighbouring slices trade rows for columns, so a row stores in pieces of 128 columns.
            fn store_64<P: AxisName, O: AxisName>(
                device: &mut Device,
                rows: Products<X, Rep, Fan, R, m![O % 64]>,
                into: &mut RowsHbm<X, P, R, O>,
                at: usize,
            ) {
                type By64<X, R, O> = DmTensor<
                    bf16,
                    X,
                    m![O / 1024],
                    m![O % 1024 / 64, R / 8 # 16],
                    m![R % 8, O % 64],
                >;
                type By128<X, R, O> = DmTensor<
                    bf16,
                    X,
                    m![O / 1024],
                    m![O % 1024 / 128, R % 2, R / 8 # 16],
                    m![R % 8 / 2, O % 128],
                >;
                let rows: By64<X, R, O> = view::relabel(rows);
                let rows: By128<X, R, O> = Exchange::<
                    m![R % 8 / 2, O % 64 / 16],
                    m![O % 128 / 64],
                    m![R % 2],
                    m![O % 16],
                    m![O % 16],
                    16,
                >::run(device, &rows);
                FannedPass::store(device, rows.view(), into, at);
            }

            /// A weight of 512 outputs, 128 a slice on one of every eight that hold those of
            /// [`Self::land_128`].
            pub fn land_keys<O: AxisName, H: AxisName, L: AxisName>(
                device: &mut Device,
                (codes, scales): Tiles<'_, X, O, H, L>,
            ) -> Loaded<X, Rep, Fan, m![O % 128], m![O % 128 / 16, 1 # 8], H> {
                type Sl<O, H> = m![Eight, O % 256 / 128, H / 128];
                type First<O, H> = m![1 #{!} Eight, O % 256 / 128, H / 128];
                type Land<D, X, O, H, E> = DmTensor<D, X, m![O / 256], Sl<O, H>, E>;
                let mut landed: Land<f32, X, O, H, m![O % 128 / 16, L]> = dm();
                let into = (landed.view_mut()).slice_tile::<m![Eight], 1, First<O, H>>(0);
                fill(device, scales.view(), into);
                let scales = landed;
                let mut landed: Land<f8e4m3, X, O, H, m![O % 128, H % 128]> = dm();
                let into = (landed.view_mut()).slice_tile::<m![Eight], 1, First<O, H>>(0);
                fill(device, codes.view(), into);
                let codes = landed;
                let scales: Dm<f32, X, Out<Rep, Fan, H>, m![O % 128 / 16, 1 # 8]> =
                    view::relabel(scales);
                let scales = hold(device, &scales);
                (view::relabel(codes), scales)
            }
        }

        /// A pass whose rows fan out to every group of slices.
        pub struct FannedPass;

        impl FannedPass {
            /// Stores tile `at` of a tensor in HBM.
            pub fn store<X: M, P: AxisName, E: M, D: MaterializableScalar>(
                device: &mut Device,
                rows: DmTensorView<'_, D, X, impl M, impl M, impl M>,
                into: &mut PassHbm<X, P, E, D>,
                at: usize,
            ) {
                let place = view::tile::<m![P], 1, m![P = 1 #{!} ({ Symbol<P> }), { E }], _>(
                    into.view_mut(),
                    at,
                );
                put(device, rows, place);
            }

            /// What cluster `at` holds.
            pub fn cluster<D: Scalar, X: M, C: M + 'static, S: M, E: M>(
                rows: &DmTensor<D, X, C, S, E>,
                at: usize,
            ) -> DmTensorView<'_, D, X, m![{ C } = 1 # 2], S, E> {
                const { assert!(C::SIZE == 2) };
                rows.view().cluster_tile::<C, 1, m![{ C } = 1 # 2]>(at)
            }

            /// Passes of `ROWS` rows that hold `live` of `most`.
            #[inline]
            pub fn passes<const ROWS: usize>(live: usize, most: usize) -> usize {
                // The bound is stated because the compiler derives one more from the division.
                live.div_ceil(ROWS).min(most / ROWS)
            }
        }
    }

    pub mod wide {
        //! Whole passes of 128 rows, each half of them spread over the slices of eight runs of outputs.

        use crate::tensor::dm;
        use crate::tensor::layout::Cells;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::super::arithmetic::Pointwise;
        use super::fanned::{
            Act, Blocks, Cl, Codes, Dm, FannedPass, Held, Loaded, Out1, Out8, Pass64, PassHbm, R64,
            R128, Row2, Tiles,
        };
        use crate::primitives::contramap::Permute;
        use crate::primitives::contramap::moves::{dma, fill};
        use crate::primitives::{Transport, contramap};

        /// A pass of the most rows.
        pub struct WidePass;

        impl WidePass {
            /// A whole pass's codes as two halves, each spread over the slices of eight outputs.
            #[inline]
            pub fn hold_halves<X: M + 'static, H: AxisName>(
                device: &mut Device,
                (codes, scales): Codes<X, m![Out1], R128, H>,
            ) -> Held<X, m![Row2], m![Out8], R64, H> {
                Pass64::hold(device, &(view::relabel(codes), view::relabel(scales)))
            }

            /// A weight's outputs `E` a slice for both halves of a whole pass, `PER` of them.
            #[inline]
            pub fn load<
                const PER: usize,
                X: M + 'static,
                O: AxisName,
                In: AxisName,
                L: AxisName,
                S: Cells,
            >(
                device: &mut Device,
                (codes, scales): Blocks<'_, X, O, In, L>,
            ) -> Loaded<X, m![Row2], m![Out8], m![O % ({ Broadcast<PER> })], S, In> {
                const { assert!(O::SIZE == 16 * PER) };
                type Land<const PER: usize, D, X, O, In, E> = DmTensor<
                    D,
                    X,
                    m![O / (O / 2)],
                    m![2, O % (O / 2) / ({ Broadcast<PER> }), In / 128],
                    E,
                >;
                let scales: Land<PER, f32, X, O, In, m![O % ({ Broadcast<PER> }) / 128, L]> =
                    dma(device, scales);
                let codes: Land<PER, f8e4m3, X, O, In, m![O % ({ Broadcast<PER> }), In % 128]> =
                    dma(device, codes);
                Pass64::ready(device, (view::relabel(codes), view::relabel(scales)))
            }

            /// Every pass of a mixer's rows back to the hidden size. The next pass's share is computed
            /// while the chips exchange this one's.
            #[inline]
            pub fn back<X: M + 'static, P: AxisName, H: AxisName, V: AxisName, L: AxisName>(
                device: &mut Device,
                passes: usize,
                rows: &PassHbm<X, P, m![Row2, R64, V]>,
                weight: Blocks<'_, X, H, V, L>,
            ) -> PassHbm<X, P, m![Row2, R64, H]> {
                type Halves<X, V> = Act<X, m![Row2], R64, V>;
                type Share<X, H> = Dm<bf16, X, m![Row2, Out8, R64 / 8 # 16], m![R64 % 8, H % 128]>;
                let load = |device: &mut Device, at: usize| -> Halves<X, V> {
                    type Land<X, V> =
                        DmTensor<bf16, X, m![2], m![Row2, R64 / 8, V / 128], m![R64 % 8, V % 128]>;
                    let rows = view::tile::<m![P], 1, m![P = 1 # ({ Symbol<P> }), Row2, R64, V], _>(
                        rows.view(),
                        at % P::SIZE,
                    );
                    view::relabel(dma::<Land<X, V>, _>(device, rows))
                };
                let spread = |device: &mut Device, rows: Halves<X, V>| {
                    let codes = Pass64::quantize(device, &rows);
                    drop(rows);
                    Pass64::hold(device, &codes)
                };
                let first = load(device, 0);
                let weight = WidePass::load::<128, _, H, V, L, m![1 # 8]>(device, weight);
                let mut ahead = load(device, 1);
                let held = spread(device, first);
                let mut own: Share<X, H> = view::relabel(Pass64::project(device, &held, &weight));
                drop(held);
                let mut out = PassHbm::<X, P, m![Row2, R64, H]>::new();
                for at in 0..passes {
                    let peer = contramap::<Share<X, H>, { Transport::Tdma }, Permute<{ &[1, 0] }>, _>(
                        device, &own,
                    );
                    // The load queues behind the exchange, and the pass issued after it waits for both.
                    let held = spread(device, ahead);
                    ahead = load(device, at + 2);
                    let next: Share<X, H> = view::relabel(Pass64::project(device, &held, &weight));
                    drop(held);
                    let sum: Share<X, H> = Pointwise::add(device, (&own, &peer));
                    WidePass::store_run(device, sum, &mut out, at);
                    own = next;
                }
                out
            }

            /// Stores rows of 2048 outputs, 128 a slice.
            fn store_run<X: M, P: AxisName, O: AxisName>(
                device: &mut Device,
                rows: Dm<bf16, X, m![Row2, Out8, R64 / 8 # 16], m![R64 % 8, O % 128]>,
                into: &mut PassHbm<X, P, m![Row2, R64, O]>,
                at: usize,
            ) {
                type By<X, O> = DmTensor<
                    bf16,
                    X,
                    m![O / 1024],
                    m![Row2, O % 1024 / 128, 1 # 2, R64 / 8],
                    m![R64 % 8, O % 128],
                >;
                let rows: By<X, O> = view::relabel(rows);
                FannedPass::store(device, rows.view(), into, at);
            }

            /// The rows of 2048 outputs of a whole pass.
            pub fn store<X: M + 'static, P: AxisName, O: AxisName, H: AxisName>(
                device: &mut Device,
                rows: &Held<X, m![Row2], m![Out8], R64, H>,
                weight: &Loaded<X, m![Row2], m![Out8], m![O % ({ Broadcast<128> })], m![1 # 8], H>,
                into: &mut PassHbm<X, P, m![Row2, R64, O]>,
                at: usize,
            ) {
                let rows = Pass64::project(device, rows, weight);
                WidePass::store_run(device, view::relabel(rows), into, at);
            }

            /// Two halves of 4096 outputs, 256 a slice, which a cluster each computes.
            pub fn store_pair<
                X: M + 'static,
                P: AxisName,
                O: AxisName,
                V: AxisName,
                H: AxisName,
            >(
                device: &mut Device,
                rows: &Held<X, m![Row2], m![Out8], R64, H>,
                weight: &Loaded<
                    X,
                    m![Row2],
                    m![Out8],
                    m![O % ({ Broadcast<256> })],
                    m![O % ({ Broadcast<256> }) / 128, 1 # 8],
                    H,
                >,
                keys: &mut PassHbm<X, P, m![Row2, R64, V]>,
                values: &mut PassHbm<X, P, m![Row2, R64, V]>,
                at: usize,
            ) {
                type By<X, V> = DmTensor<
                    bf16,
                    X,
                    m![Cl],
                    m![Row2, V / 256, 1 # 2, R64 / 8],
                    m![R64 % 8, V % 256],
                >;
                let rows: By<X, V> = view::relabel(Pass64::project(device, rows, weight));
                FannedPass::store(device, FannedPass::cluster(&rows, 0), keys, at);
                FannedPass::store(device, FannedPass::cluster(&rows, 1), values, at);
            }

            /// [`Pass::land_keys`](super::fanned::Pass::land_keys) for a whole pass, 256 outputs a slice.
            #[inline]
            pub fn load_keys<X: M + 'static, O: AxisName, H: AxisName, L: AxisName>(
                device: &mut Device,
                (codes, scales): Tiles<'_, X, O, H, L>,
            ) -> Loaded<X, m![Row2], m![Out8], m![O % 256], m![O % 256 / 16, 1 # 8], H>
            {
                type First<H> = m![2, 1 #{!} Out8, H / 128];
                type Land<D, X, O, H, E> = DmTensor<D, X, m![O / 256], m![2, Out8, H / 128], E>;
                let mut landed: Land<f32, X, O, H, m![O % 256 / 16, L]> = dm();
                fill(
                    device,
                    scales.view(),
                    landed.view_mut().slice_tile::<m![Out8], 1, First<H>>(0),
                );
                let scales = landed;
                let mut landed: Land<f8e4m3, X, O, H, m![O % 256, H % 128]> = dm();
                fill(
                    device,
                    codes.view(),
                    landed.view_mut().slice_tile::<m![Out8], 1, First<H>>(0),
                );
                let codes = landed;
                Pass64::ready(device, (view::relabel(codes), view::relabel(scales)))
            }
        }
    }
}

/// The codes and the scales of a projection.
fn blocks<O: AxisName, I: AxisName>(
    weight: &super::Blocked<O, I>,
) -> fanned::Blocks<'_, Chips, O, I, Lane> {
    (&weight.codes, &weight.scales)
}

/// [`blocks`] of a short projection.
fn tiles<O: AxisName, I: AxisName>(
    weight: &super::Tiled<O, I>,
) -> fanned::Tiles<'_, Chips, O, I, Lane> {
    (&weight.codes, &weight.scales)
}

/// Runs the layers alone, from `rows` to the ones the last norm takes.
#[inline]
pub(crate) fn layers<const LG: usize, const LA: usize>(
    device: &mut Device,
    layers: &Layers<LG, LA>,
    (input, constants): (&Input, &Constants),
    (kv, states): (&mut KvBlocks, &mut States),
    rows: HiddenHbm,
) -> HiddenHbm {
    const { assert!(LG == 3 * LA) };
    let live = input.live.extent::<m![Rows]>();
    let entry = |value: &Index<Chips>| value.extent::<m![Entries]>();
    let step = Step {
        live,
        decode: input.decode.extent::<m![Rows]>().min(live),
        history: input.history.extent::<m![Positions]>(),
        windows: input.windows.extent::<m![Windows]>(),
        seat: (entry(&input.seat.read), entry(&input.seat.write)),
        input,
        constants,
    };
    let (requests, blocks) = (states.matrix.count() / LG, kv.tokens.len() / LA);
    if input.seat.fresh.extent::<m![Two]>() == 1 {
        for layer in 0..LG {
            step.clear(device, states, layer * requests);
        }
    }
    // A copy, for the layers write over the pending rows.
    let mut pending = Passes::<R128>::new();
    for at in 0..FannedPass::passes::<128>(live, Rows::SIZE) {
        type P = Symbol<WavesOf<R128>>;
        let into = pending.view_mut();
        put(
            device,
            zeros_of::<m![R128, Hidden]>(&constants.zeros),
            view::tile::<P, 1, m![1 #{!} ({ P }), R128, Hidden], _>(into, at),
        );
    }
    let mut rows = (rows, view::relabel(pending));
    for period in 0..LA {
        for at in 0..3 {
            let index = 3 * period + at;
            let layer = Depth::<LG>::tree::<DeltaLayer>(&layers.recurrent, index);
            rows = step.delta(device, &layer, rows, states, index * requests);
        }
        let layer = Depth::<LA>::tree::<AttnLayer>(&layers.attention, period);
        rows = step.attention(device, &layer, rows, kv, period * blocks);
    }
    let rows: (Passes<R128>, Passes<R128>) = (view::relabel(rows.0), view::relabel(rows.1));
    let mut out = Passes::<R128>::new();
    for at in 0..FannedPass::passes::<128>(live, Rows::SIZE) {
        Pass128::settle(device, (&rows.0, &rows.1), &mut out, at);
    }
    view::relabel(out)
}

/// As many of the `zeros` as `E` holds.
fn zeros_of<E: Cells>(
    zeros: &HbmTensor<bf16, Chips, m![Zeros]>,
) -> HbmTensorView<'_, bf16, Chips, m![{ E } # Zeros]> {
    view::relabel(zeros.view())
}
