//! The rows of a step through every layer: one token of each of up to 128 requests, or up to 1024
//! consecutive tokens of one, from their tokens to the next ones, over four chips.
//!
//! - One loop runs the periods for every count of rows. Rows wait in HBM between the leaves, and
//!   their residual streams in SRAM.
//! - A leaf takes the rows in passes: one of eight rows a slice group for a few, which would leave
//!   most of a wider pass empty, or as many of 128 as the step has.

use super::moe::{Eight, MaxRows};
use super::recurrent::map::StateRow;
use super::recurrent::memory::{self, PastRow};
use super::{
    ATTN_LAYERS, Attention, AttnLayer, Chips, DELTA_LAYERS, DeltaLayer, DeltaMixer, Feature,
    ForCausalLM, Hidden, HyperConnection, KHead, Layers, Lookup, Owner, PERIODS, Rank, Rep,
    SparseMoe, Vocabulary, per_chip, readout::ChipHead, score::Head as Scorer,
};
use crate::primitives::contramap::moves::put;
use crate::tensor::layout::Cells;
use crate::tensor::{hbm, memory::Depth, prelude::*, scalar::Index, view};
use crate::{Module, Scheduled};
use experts::{Choice, LandedSide, Own, SeatedExperts, near};
use hyper::{Gate, Lanes, OwnLane};
use lookup::Keys;
use lots::{Masks, T as Lot};
use per_chip::ChipRows;
use ple::{Past, PastPool, PleLookup, SharedProjection, Side, Wide};
pub use qsa::Kept;
use rows::{Count, Flow, PassOf, Passing};
pub use rows::{Row, Table};

axes![
    // Rows of the head's inputs that a chip looks up.
    Picked = 512,
    // Entries of a layer, and pages, that a number of the host's can name.
    Entries = 4096,
    Two = 2,
    // The most values that one request keeps in a leaf of a layer.
    Zeros = 393216,
    One = 1,
    // Half the features and twice the rows a slice: two slices then share the gates' tables of low
    // rank, which a step of few rows waits for.
    Narrow = 40,
    Rows16 = 16,
    Rows32 = 32,
    Rows64 = 64,
    Rows128 = 128,
    Rows256 = 256,
    Rows512 = 512,
    Rows1024 = 1024,
    Waves2 = 2,
    Waves4 = 4,
    Waves8 = 8,
    B16 = 16,
    B32 = 32,
];

/// Zero-based layer that adds the lookup.
const LOOKUP_LAYER: usize = 1;

/// A table of up to `R` rows for each chip in turn.
pub type PerChip<R> = per_chip::PerChip<Chips, Owner, R>;
/// The tokens that follow each chip's selected rows, chip by chip.
pub type Selected = PerChip<Picked>;
pub type Recurrent = memory::Memory<Chips, KHead, Rep>;

/// How many rows a step has, and in which passes its leaves take them.
#[derive(Clone, Copy)]
pub struct Lay {
    pub rows: usize,
    /// Whether one pass of few rows a slice group holds them all.
    pub few: bool,
    /// Passes of 128 rows.
    pub passes: usize,
    /// Whether the rows are consecutive tokens of one request.
    pub prompt: bool,
}

/// What requests keep between steps, each an entry of its own in every layer and one of gated
/// values.
#[derive(DeviceSend)]
pub struct State {
    pub recurrent: Recurrent,
    pub past: PastPool,
}

/// The entries that a prompt's request reads and writes, and whether they are new, and so cleared
/// first.
#[derive(DeviceSend)]
pub struct Places {
    pub read: Index<Chips>,
    pub write: Index<Chips>,
    pub fresh: Index<Chips>,
}

/// The rows of a step and where their requests lie. Every table is the same on each chip.
#[derive(DeviceSend)]
pub struct Input {
    pub live: Index<Chips>,
    /// `live` in every lane.
    pub lanes: HbmTensor<i32, Chips, m![Eight]>,
    /// Whether the rows are one request's.
    pub prompt: Index<Chips>,
    /// The rows' tokens, the same for each chip.
    pub tokens: PerChip<Row>,
    /// The rows' own embeddings, which the lookup adds.
    pub embedded: Table<m![Hidden]>,
    /// The most rows a chip selects, a count that every chip holds alike, and each chip's selected
    /// rows.
    pub selected: (Index<m![4]>, Selected),
    pub seat: Places,
    pub delta: delta::Input,
    pub sight: indexed::Input,
    pub past: lookup::Input,
}

/// What a chip finds its own experts by, as [`experts::Tables`] names it, with keys for the most
/// rows of a step. The keys alone differ between the chips.
#[derive(DeviceSend)]
pub struct KeyedNumbers {
    pub counts: HbmTensor<i32, Chips, m![MaxRows]>,
    pub lanes: HbmTensor<i32, Chips, m![Own, Eight]>,
    pub homes: HbmTensor<i32, Chips, m![Own, Eight]>,
    pub keys: Table<m![Choice], i32>,
}

/// The tables of every step.
#[derive(DeviceSend)]
pub struct Constants {
    /// For each stream and row of a pass, one in the stream's own lane.
    pub few_own: HbmTensor<f32, Chips, OwnLane<Rows16>>,
    pub many_own: HbmTensor<f32, Chips, OwnLane<Rows32>>,
    pub tile_own: HbmTensor<f32, Chips, OwnLane<Rows64>>,
    pub masks: Masks<Chips>,
    pub sight: indexed::Constants,
    pub numbers: KeyedNumbers,
    pub zeros: HbmTensor<bf16, Chips, m![Zeros]>,
}

impl<'a> Module<(&'a Input, &'a Constants, &'a mut Kept, &'a mut State)>
    for Scheduled<ForCausalLM>
{
    /// The tokens past the selected rows are unspecified.
    type Output = Selected;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, constants, kept, state): (&'a Input, &'a Constants, &'a mut Kept, &'a mut State),
    ) -> Selected {
        let model = &self.0.model;
        let backbone = &model.0;
        let table = backbone.embed_tokens.weight.held();
        let live = input.live.extent::<m![Row]>();
        // The recurrence of a prompt takes whole lots, whose rows past the live ones it weighs with
        // zero, which needs them finite.
        let held = if input.prompt.extent::<m![Two]>() == 1 {
            live.div_ceil(const { Lot::SIZE }) * const { Lot::SIZE }
        } else {
            live
        };
        let rows = ChipRows::embed::<4, _, _, _, _, _>(device, table, &input.tokens, held);
        let hidden = Seams::run(
            device,
            (&backbone.layers, &self.0.lookup, &backbone.norm),
            (input, constants),
            (kept, state),
            rows,
        );
        let (count, selected) = &input.selected;
        let count = count.extent::<m![Picked]>();
        let (head, ranks) = (&model.1.0, &model.1.1);
        let head = Scorer {
            weight: &head.weight,
            bias: &head.bias,
            ranks,
            tokens: Vocabulary::SIZE,
        };
        ChipHead::read::<4, _, _, _, _, _, _, _>(device, (&hidden, selected), count, (), head)
    }
}

impl<L: AxisName> HyperConnection<L> {
    /// The weights on chip, by the slices that hold `P` features of a stream.
    #[inline]
    fn land<P: AxisName>(&self, device: &mut Device) -> Gate<P, L> {
        Gate::load(
            device,
            &self.hc_norm,
            &self.input_mix_weight_down,
            &self.input_mix_weight_up,
        )
    }
}

/// What the chips trade of the lookup's projections ahead of the layer that adds it.
type Sent = HbmTensor<bf16, Chips, m![Hidden / 640, Waves8, Side, Rows128, Hidden % 640]>;

impl Lookup {
    /// Starts the trade that [`keys`](Self::keys) needs for a step of more than one pass.
    #[inline]
    fn send(&self, device: &mut Device, embedded: &Table<m![Hidden]>, lay: Lay) -> Sent {
        let rows = view::alias::<m![Waves8, Rows128, Hidden], _, _, _>(embedded);
        SharedProjection(&self.proj).forward::<Waves8, Rows128>(device, &rows, lay.passes)
    }

    /// The keys and values of every row's own embedding.
    #[inline]
    fn keys(
        &self,
        device: &mut Device,
        embedded: &Table<m![Hidden]>,
        sent: &Sent,
        lay: Lay,
    ) -> Keys {
        let mut out: Keys = hbm();
        macro_rules! alone {
            ($rows:ident) => {{
                type Wave = m![One, $rows, Hidden];
                let rows = view::alias_tile::<Count<$rows>, 1, Wave, Wave, _, _, _>(embedded, 0);
                let sides = SharedProjection(&self.proj).forward::<One, $rows>(device, &rows, 1);
                Self::place::<$rows, _>(device, sides.view(), &mut out, 0);
            }};
        }
        if !lay.prompt && lay.rows <= const { Rows16::SIZE } {
            alone!(Rows16);
        } else if lay.few {
            alone!(Rows32);
        } else if !lay.prompt && lay.rows <= const { Rows64::SIZE } {
            alone!(Rows64);
        } else if lay.passes == 1 {
            alone!(Rows128);
        } else {
            type Wave = m![Hidden / 640, Waves8 = 1 # Waves8, Side, Rows128, Hidden % 640];
            for at in 0..lay.passes {
                let sides = view::tile::<m![Waves8], 1, Wave, _>(sent.view(), at);
                Self::place::<Rows128, _>(device, sides, &mut out, at);
            }
        }
        out
    }

    /// Writes the projections of pass `at`.
    fn place<B: AxisName, From: M>(
        device: &mut Device,
        sides: HbmTensorView<'_, bf16, Chips, From>,
        out: &mut Keys,
        at: usize,
    ) {
        let all: HbmTensorViewMut<'_, _, Chips, m![Side, { Count<B> }, B, Hidden]> =
            view::relabel(out.view_mut());
        let place =
            view::tile::<Count<B>, 1, m![Side, 1 #{!} ({ Count<B> }), B, Hidden], _>(all, at);
        put(device, sides, place);
    }

    fn parts(&self) -> PleLookup<'_> {
        PleLookup {
            norm_key: &self.norm_key,
            norm_query: &self.norm_query,
            norm_conv: &self.norm_conv,
            conv1d: &self.conv1d,
        }
    }
}

/// An output projection of a mixer.
struct Back;

impl Back {
    /// The projection of every row, summed over the chips.
    #[inline]
    fn run<V: AxisName>(
        device: &mut Device,
        weight: &passes::Weight<V, Hidden>,
        values: &Table<m![V]>,
        lay: Lay,
    ) -> Table<m![Hidden]> {
        let landed = passes::Projection::land(device, weight);
        let held = passes::Projection::hold(device, &landed);
        let mut sums: Table<m![Hidden]> = hbm();
        macro_rules! alone {
            ($rows:ident) => {{
                let rows = Self::read::<$rows, V>(device, values, 0);
                let part = passes::Projection::pass::<$rows>(device, &held, &rows);
                Self::sum::<$rows>(device, &part, &mut sums, 0);
            }};
        }
        if !lay.prompt && lay.rows <= const { Rows16::SIZE } {
            alone!(Rows16);
        } else if lay.few {
            alone!(Rows32);
        } else if !lay.prompt && lay.rows <= const { Rows64::SIZE } {
            alone!(Rows64);
        } else if lay.passes == 1 {
            alone!(Rows128);
        } else {
            let last = lay.passes - 1;
            let mut rows = Self::read::<Rows128, V>(device, values, 0);
            for at in 0..last {
                let part = passes::Projection::pass::<Rows128>(device, &held, &rows);
                // The next rows land beside the sum.
                rows = Self::read::<Rows128, V>(device, values, at + 1);
                Self::sum::<Rows128>(device, &part, &mut sums, at);
            }
            let part = passes::Projection::pass::<Rows128>(device, &held, &rows);
            Self::sum::<Rows128>(device, &part, &mut sums, last);
        }
        sums
    }

    #[inline]
    fn read<B: AxisName, V: AxisName>(
        device: &mut Device,
        values: &Table<m![V]>,
        at: usize,
    ) -> passes::Alike<V, B> {
        let grouped =
            passes::CodeCopies::group::<V, B, _>(device, Passing::of::<B, _, _>(values, at));
        passes::CodeCopies::copy(device, &grouped)
    }

    /// Adds up what each chip computed of pass `at`.
    #[inline]
    fn sum<B: AxisName>(
        device: &mut Device,
        part: &passes::Projected<Hidden, B>,
        sums: &mut Table<m![Hidden]>,
        at: usize,
    ) {
        let mut own: HbmTensor<bf16, Chips, experts::ByQuarter<One, B>> = hbm();
        Passing::put(device, part, own.view_mut());
        let sum = SeatedExperts::sum_pass::<One, B>(device, &own);
        put(device, sum.view(), Passing::place::<B, _, _>(sums, at));
    }
}

impl DeltaMixer {
    #[inline]
    fn land(&self, device: &mut Device) -> delta::Landed {
        delta::Landed::land(device, &self.in_proj_ba, &self.in_proj_qkv, &self.in_proj_z)
    }

    #[inline]
    fn run(
        &self,
        device: &mut Device,
        landed: delta::Landed,
        input: &Table<m![Hidden]>,
        tables: (&delta::Input, &Masks<Chips>),
        lay: Lay,
        seat: memory::Seat<'_, Chips, KHead, Rep>,
    ) -> Table<m![Hidden]> {
        let weights = delta::Weights {
            rates: &self.decay_consts,
            conv1d: &self.conv1d,
            norm: &self.norm,
        };
        let values = delta::recur(device, (&weights, landed), input, tables, lay, seat);
        Back::run(device, &self.out_proj, &values, lay)
    }
}

impl Attention {
    #[inline]
    fn land(&self, device: &mut Device) -> indexed::Landed {
        indexed::Landed::land(device, &self.in_proj_qg, &self.in_proj_kv)
    }

    /// `kept` are the pages of every layer, and the first of this one.
    #[inline]
    fn run(
        &self,
        device: &mut Device,
        landed: indexed::Landed,
        input: &Table<m![Hidden]>,
        tables: (&indexed::Input, &indexed::Constants),
        lay: Lay,
        kept: (&mut Kept, usize),
    ) -> Table<m![Hidden]> {
        let weights = indexed::Weights {
            query: &self.q_norm,
            key: &self.k_norm,
            index_query: &self.index_q_norm,
            index_key: &self.index_k_norm,
        };
        let values = indexed::attend(device, (&weights, landed), input, tables, lay, kept);
        Back::run(device, &self.o_proj, &values, lay)
    }
}

impl SparseMoe {
    #[inline]
    fn land(&self, device: &mut Device) -> LandedSide {
        SeatedExperts::land_side(device, &self.side)
    }

    #[inline]
    fn run(
        &self,
        device: &mut Device,
        landed: LandedSide,
        input: &Table<m![Hidden]>,
        (numbers, live): (&KeyedNumbers, &HbmTensor<i32, Chips, m![Eight]>),
        lay: Lay,
    ) -> Table<m![Hidden]> {
        let own = experts::Experts {
            side: &self.side,
            shared_down: &self.shared_down,
            near: near::Codes {
                up: &self.up,
                down: &self.down,
                scales: &self.scales,
            },
        };
        let mut out: Table<m![Hidden]> = hbm();
        macro_rules! run {
            ($waves:ident, $rows:ident, $all:ident, $block:ty, $room:literal, $count:expr) => {{
                type Of<E> = m![$waves, $rows, E];
                let rows =
                    view::alias_tile::<Count<$all>, 1, Of<Hidden>, Of<Hidden>, _, _, _>(input, 0);
                let keys = view::alias_tile::<Count<$all>, 1, Of<Choice>, Of<Choice>, _, _, _>(
                    &numbers.keys,
                    0,
                );
                let tables = experts::Tables {
                    counts: &numbers.counts,
                    lanes: &numbers.lanes,
                    homes: &numbers.homes,
                    keys: &keys,
                    live,
                };
                let rows = experts::QuarterMoe::forward_landed::<$waves, $rows, $block, $room>(
                    device,
                    $count,
                    &rows,
                    (&own, landed),
                    &tables,
                );
                let rows: HbmTensor<bf16, Chips, m![Hidden / 640, $all, Hidden % 640]> =
                    view::relabel(rows);
                put(
                    device,
                    rows.view(),
                    Passing::place::<$all, _, _>(&mut out, 0),
                );
            }};
        }
        if !lay.prompt && lay.rows <= const { Rows16::SIZE } {
            run!(One, Rows16, Rows16, B16, 16, 1);
        } else if lay.few {
            run!(One, Rows32, Rows32, B16, 16, 1);
        } else if !lay.prompt && lay.rows <= const { Rows64::SIZE } {
            run!(One, Rows64, Rows64, B16, 16, 1);
        } else if lay.rows <= const { Rows128::SIZE } {
            run!(One, Rows128, Rows128, B16, 16, 1);
        } else if lay.rows <= const { Rows256::SIZE } {
            run!(One, Rows256, Rows256, B16, 16, 1);
        } else if lay.passes <= const { Waves4::SIZE } {
            run!(Waves2, Rows256, Rows512, B16, 16, lay.passes.div_ceil(2));
        } else {
            // The choices of 1024 rows are more blocks of sixteen than a plan numbers. In blocks of
            // 32 they are, and take half of the waves that two plans would.
            run!(Waves4, Rows256, Rows1024, B32, 32, lay.passes.div_ceil(2));
        }
        out
    }
}

/// The streams' own lanes for a pass of any width.
struct Seams {
    few: Lanes<Narrow, Rows16>,
    mid: Lanes<Feature, Rows16>,
    many: Lanes<Feature, Rows32>,
    lay: Lay,
}

impl Seams {
    #[inline]
    fn is_mid(&self) -> bool {
        !self.lay.prompt && !self.lay.few && self.lay.rows <= const { Rows64::SIZE }
    }

    #[inline]
    fn embed(&self, device: &mut Device, flow: &mut Flow, rows: &Table<m![Hidden]>) {
        if self.lay.few {
            flow.embed::<Narrow, Rows16>(device, rows, 1);
        } else if self.is_mid() {
            flow.embed::<Feature, Rows16>(device, rows, 1);
        } else {
            flow.embed::<Feature, Rows32>(device, rows, self.lay.passes);
        }
    }

    /// The rows a mixer reads, and what `ahead` lands behind the gate's weights: the first passes
    /// of the read leave the DMA queue idle.
    #[inline]
    fn enter<T>(
        &self,
        device: &mut Device,
        flow: &mut Flow,
        gate: &HyperConnection<super::Low>,
        ahead: impl Fn(&mut Device) -> T,
    ) -> (Table<m![Hidden]>, T) {
        let mut out = hbm();
        let landed;
        if self.lay.few {
            let gate = gate.land(device);
            landed = ahead(device);
            flow.enter::<Narrow, Rows16>(device, &gate, &self.few, &mut out, 1);
        } else if self.is_mid() {
            let gate = gate.land(device);
            landed = ahead(device);
            flow.enter::<Feature, Rows16>(device, &gate, &self.mid, &mut out, 1);
        } else {
            let gate = gate.land(device);
            landed = ahead(device);
            flow.enter::<Feature, Rows32>(device, &gate, &self.many, &mut out, self.lay.passes);
        }
        (out, landed)
    }

    #[inline]
    fn exit(&self, device: &mut Device, flow: &mut Flow, output: &Table<m![Hidden]>) {
        if self.lay.few {
            flow.exit::<Narrow, Rows16>(device, output, 1);
        } else if self.is_mid() {
            flow.exit::<Feature, Rows16>(device, output, 1);
        } else {
            flow.exit::<Feature, Rows32>(device, output, self.lay.passes);
        }
    }

    #[inline]
    fn collapse(
        &self,
        device: &mut Device,
        flow: &Flow,
        gate: &HyperConnection<Rank>,
    ) -> Table<m![Hidden]> {
        let mut out = hbm();
        if self.lay.few {
            let gate = gate.land(device);
            flow.collapse::<Narrow, Rows16, _>(device, &gate, &self.few, &mut out, 1);
        } else if self.is_mid() {
            let gate = gate.land(device);
            flow.collapse::<Feature, Rows16, _>(device, &gate, &self.mid, &mut out, 1);
        } else {
            let gate = gate.land(device);
            let passes = self.lay.passes;
            flow.collapse::<Feature, Rows32, _>(device, &gate, &self.many, &mut out, passes);
        }
        out
    }

    #[inline]
    fn look_up(
        &self,
        device: &mut Device,
        flow: &mut Flow,
        (lookup, sent): (&Lookup, &Sent),
        (past, seat): (&mut PastPool, usize),
        input: &Input,
        tile_own: &HbmTensor<f32, Chips, OwnLane<Rows64>>,
    ) {
        let keys = lookup.keys(device, &input.embedded, sent, self.lay);
        let (parts, tables) = (lookup.parts(), &input.past);
        if self.lay.prompt {
            lookup::prefill::<Feature, Rows32, Rows64>(
                device,
                &parts,
                &keys,
                flow,
                (past, seat, tables),
                tile_own,
                (self.lay.rows, self.lay.passes),
            );
        } else if self.lay.few {
            lookup::decode(device, &parts, &keys, flow, (past, tables), &self.few);
        } else if self.is_mid() {
            lookup::decode(device, &parts, &keys, flow, (past, tables), &self.mid);
        } else {
            lookup::decode(device, &parts, &keys, flow, (past, tables), &self.many);
        }
    }

    /// As many of the `zeros` as `E` holds.
    fn zeros_of<E: Cells>(
        zeros: &HbmTensor<bf16, Chips, m![Zeros]>,
    ) -> HbmTensorView<'_, bf16, Chips, m![{ E } # Zeros]> {
        view::relabel(zeros.view())
    }

    /// The rows of a step through every layer and the last gate.
    #[inline]
    fn run(
        device: &mut Device,
        (layers, lookup, norm): (
            &Layers<DELTA_LAYERS, ATTN_LAYERS>,
            &Lookup,
            &HyperConnection<Rank>,
        ),
        (input, constants): (&Input, &Constants),
        (kept, state): (&mut Kept, &mut State),
        rows: Table<m![Hidden]>,
    ) -> Table<m![Hidden]> {
        let live = input.live.extent::<m![Row]>();
        let prompt = input.prompt.extent::<m![Two]>() == 1;
        let lay = Lay {
            rows: live,
            few: !prompt && live <= const { few() },
            passes: live.div_ceil(128),
            prompt,
        };
        let (requests, pages) = (
            state.recurrent.states.count() / DELTA_LAYERS,
            kept.keys.count() / ATTN_LAYERS,
        );
        let (read, write) = (
            input.seat.read.extent::<m![Entries]>(),
            input.seat.write.extent::<m![Entries]>(),
        );
        let fresh = input.seat.fresh.extent::<m![Two]>() == 1;
        let zeros = &constants.zeros;
        if fresh {
            let none = Self::zeros_of::<Pair<m![Past], Wide>>(zeros);
            put(device, none, state.past[read].view_mut());
        }
        let seams = Self {
            few: Lanes::load(device, &constants.few_own),
            mid: Lanes::load(device, &constants.few_own),
            many: Lanes::load(device, &constants.many_own),
            lay,
        };
        let numbers = (&constants.numbers, &input.lanes);
        let mut flow = Flow::default();
        seams.embed(device, &mut flow, &rows);
        // The layer that runs under the lookup's trade, which is of all passes: a lone one trades
        // less later.
        let sender = if lay.passes > 1 {
            LOOKUP_LAYER - 1
        } else {
            DELTA_LAYERS
        };
        for period in 0..PERIODS {
            let mut sent: Sent = hbm();
            for step in 0..3 {
                let at = 3 * period + step;
                if at == LOOKUP_LAYER {
                    let past = (&mut state.past, read);
                    let own = &constants.tile_own;
                    seams.look_up(device, &mut flow, (lookup, &sent), past, input, own);
                }
                // Behind the read, so that the layer runs under the trade. One guard: the compiler
                // closes the trade inside a guard that nothing follows.
                if at == sender {
                    sent = lookup.send(device, &input.embedded, lay);
                }
                let layer = Depth::<DELTA_LAYERS>::tree::<DeltaLayer>(&layers.recurrent, at);
                let mixer = &layer.self_attn;
                let gate = &layer.input_layernorm;
                let (rows, landed) =
                    seams.enter(device, &mut flow, gate, |device| mixer.land(device));
                let first = at * requests;
                let memory = &mut state.recurrent;
                if fresh {
                    let none = Self::zeros_of::<StateRow<KHead, Rep>>(zeros);
                    put(device, none, memory.states[first + read].view_mut());
                    let none = Self::zeros_of::<PastRow<KHead>>(zeros);
                    put(device, none, memory.rows[first + read].view_mut());
                }
                let seat = memory::Seat {
                    memory,
                    first,
                    read,
                    write,
                };
                let tables = (&input.delta, &constants.masks);
                let out = mixer.run(device, landed, &rows, tables, lay, seat);
                seams.exit(device, &mut flow, &out);
                let gate = &layer.post_attention_layernorm;
                let (rows, landed) =
                    seams.enter(device, &mut flow, gate, |device| layer.mlp.land(device));
                let out = layer.mlp.run(device, landed, &rows, numbers, lay);
                seams.exit(device, &mut flow, &out);
            }
            let layer = Depth::<ATTN_LAYERS>::tree::<AttnLayer>(&layers.attention, period);
            let mixer = &layer.self_attn;
            let gate = &layer.input_layernorm;
            let (rows, landed) = seams.enter(device, &mut flow, gate, |device| mixer.land(device));
            let tables = (&input.sight, &constants.sight);
            let kept = (&mut *kept, period * pages);
            let out = mixer.run(device, landed, &rows, tables, lay, kept);
            seams.exit(device, &mut flow, &out);
            let gate = &layer.post_attention_layernorm;
            let (rows, landed) =
                seams.enter(device, &mut flow, gate, |device| layer.mlp.land(device));
            let out = layer.mlp.run(device, landed, &rows, numbers, lay);
            seams.exit(device, &mut flow, &out);
        }
        seams.collapse(device, &flow, norm)
    }
}

pub mod delta {
    //! The gated recurrence over the rows of a step: one token of each of up to 128 requests, or up
    //! to 1024 consecutive ones of one.

    use super::super::recurrent::lot::{Eight, Lot};
    use super::super::recurrent::many::{Each, Lots as Lots8};
    use super::super::recurrent::map::{Dk, Dv, Filters, Part, Past};
    use super::super::recurrent::memory::{Offsets, Seats};
    use super::super::recurrent::strengths::{Gates, Kind};
    use super::super::recurrent::{lot, many, memory};
    use super::super::{Chips, Convolved, Hidden, KHead, Recalled, Rep};
    use super::Lay;
    use super::gates::{Eight as Lane, GateRows, GateWeight, Sums};
    use super::lots::{Inputs as PromptInputs, Masks, PromptLots, RowTable, Seat, T};
    use super::passes::{CodeCopies, Projection, Weight};
    use super::rows::{Count, Passing, Row, Table};
    use crate::primitives::contramap::moves::put;
    use crate::tensor::layout::SizeOf;
    use crate::tensor::{hbm, prelude::*, view};

    axes![Rows16 = 16, Rows32 = 32, Rows64 = 64, Rows128 = 128];

    /// Byte offsets, within a layer's range of the pools, of the entries that each row's request
    /// reads and writes. A row past the live ones needs an entry that no request holds.
    #[derive(DeviceSend)]
    pub struct Places {
        pub rows: ReadWrite,
        pub states: ReadWrite,
    }

    /// The offsets that rows read, then those they write.
    type ReadWrite = (
        HbmTensor<i32, Chips, m![Rows128]>,
        HbmTensor<i32, Chips, m![Rows128]>,
    );

    /// What the rows of a step tell the recurrence.
    #[derive(DeviceSend)]
    pub struct Input {
        pub places: Places,
        /// One for each live row, and zero for the others.
        pub live: Table<m![Lane], f32>,
        /// Byte offsets of a prompt's last three rows in the table of its rows.
        pub last: HbmTensor<i32, Chips, m![Past]>,
    }

    /// The weights of a layer behind its [`Landed`] ones.
    pub struct Weights<'a> {
        pub rates: &'a HbmTensor<f32, Chips, m![Kind, Gates / 2]>,
        pub conv1d: &'a Filters<Chips, KHead>,
        pub norm: &'a HbmTensor<bf16, Chips, m![Dv]>,
    }

    /// The weights of a layer's first projections in SRAM: strengths and decays, then queries, keys
    /// and values, then their output gates.
    pub struct Landed {
        strengths: GateWeight,
        front: super::passes::Landed<Hidden, Convolved>,
        gate: super::passes::Landed<Hidden, Recalled>,
    }

    impl Landed {
        #[inline]
        pub fn land(
            device: &mut Device,
            strengths: &HbmTensor<bf16, Chips, m![Sums, Hidden]>,
            front: &Weight<Hidden, Convolved>,
            gate: &Weight<Hidden, Recalled>,
        ) -> Self {
            Self {
                strengths: GateRows::land_gates(device, strengths),
                front: Projection::land(device, front),
                gate: Projection::land(device, gate),
            }
        }
    }

    /// What the projections of a step's rows give.
    struct Inputs {
        rows: RowTable<Chips, KHead>,
        gate: Table<m![Recalled]>,
        beta: Table<m![KHead, Rep]>,
        decay: Table<m![KHead, Rep], f32>,
    }

    /// Rows ahead of the first one in a [`RowTable`].
    const AHEAD: usize = Seat::SIZE - Row::SIZE;

    type Values = m![KHead, Rep, Dv];

    impl Inputs {
        /// Projects `passes` passes of `B` rows. One projection at a time fills the registers, for
        /// all of them need not fit.
        #[inline]
        fn project<B: AxisName>(
            &mut self,
            device: &mut Device,
            rates: &HbmTensor<f32, Chips, m![Kind, Gates / 2]>,
            landed: &Landed,
            input: &Table<m![Hidden]>,
            live: &Table<m![Lane], f32>,
            passes: usize,
        ) {
            type Room = Symbol<SizeOf<m![Part, KHead, Dk]>>;
            type Tiles<B> = m![Seat / B];
            type Near<B> = m![B % (B / 16)];
            for at in 0..passes {
                let grouped =
                    CodeCopies::group::<Hidden, B, _>(device, Passing::of::<B, _, _>(input, at));
                let (beta, decay) = GateRows::strengths::<B, _>(
                    device,
                    &grouped,
                    &landed.strengths,
                    rates,
                    Passing::of::<B, _, _>(live, at),
                );
                put(
                    device,
                    view::front::<Near<B>, m![Gates / 2], m![KHead, Rep], m![1], _>(beta.view()),
                    Passing::place::<B, _, _>(&mut self.beta, at),
                );
                put(
                    device,
                    view::front::<Near<B>, m![Gates / 2], m![KHead, Rep], m![1], _>(decay.view()),
                    Passing::place::<B, _, _>(&mut self.decay, at),
                );
                let rows = CodeCopies::copy(device, &grouped);
                drop(grouped);
                let held = Projection::hold(device, &landed.front);
                let front = Projection::<_, Convolved>::pass::<B>(device, &held, &rows);
                drop(held);
                // A row's heads fill the first parts; the mixer reads no others.
                let place: HbmTensorViewMut<'_, _, Chips, m![{ Tiles<B> }, B, { Room }]> =
                    view::relabel(self.rows.view_mut());
                let place = view::tile::<Tiles<B>, 1, m![1 #{!} ({ Tiles<B> }), B, { Room }], _>(
                    place,
                    AHEAD / B::SIZE + at,
                );
                let place =
                    view::front::<m![1 #{!} ({ Tiles<B> }), B], Room, m![Convolved], m![1], _>(
                        place,
                    );
                Passing::put(device, &front, place);
                drop(front);
                let held = Projection::hold(device, &landed.gate);
                let gate = Projection::<_, Recalled>::pass::<B>(device, &held, &rows);
                Passing::store::<B, _>(device, &gate, &mut self.gate, at);
            }
        }

        /// One token of each request, sixteen requests at a time.
        #[inline]
        fn lots(
            &self,
            device: &mut Device,
            weights: &Weights<'_>,
            places: &Places,
            rows: usize,
            mut seats: Seats<'_, Chips, KHead, Rep>,
        ) -> Table<m![Recalled]> {
            type Tiles = m![Seat / 16];
            type Of<E> = m![1 # ({ Count<Lot> }), Lot, { E }];
            let mut out: Table<m![Recalled]> = hbm();
            for at in 0..rows.div_ceil(const { Lot::SIZE }) {
                let sixteen = |table| {
                    view::alias_tile::<m![Rows128 / 16], 1, m![Rows128 % 16], m![Lot], _, _, _>(
                        table, at,
                    )
                };
                let eight = |table, half: usize| {
                    view::alias_tile::<m![Rows128 / 8], 1, m![Rows128 % 8], m![Eight], _, _, _>(
                        table,
                        2 * at + half,
                    )
                };
                let rows_at = (sixteen(&places.rows.0), sixteen(&places.rows.1));
                let states_at = [0, 1]
                    .map(|half| (eight(&places.states.0, half), eight(&places.states.1, half)));
                let own: HbmTensorView<'_, _, Chips, m![{ Tiles }, Lot, Part, KHead, Dk]> =
                    view::relabel(self.rows.view());
                let inputs =
                    lot::Inputs {
                        rows: view::tile::<Tiles, 1, m![1 # ({ Tiles }), Lot, Part, KHead, Dk], _>(
                            own,
                            AHEAD / Lot::SIZE + at,
                        ),
                        gate: view::relabel::<HbmTensorView<_, Chips, Of<Values>>, _>(
                            Passing::of::<Lot, _, _>(&self.gate, at),
                        ),
                        beta: Passing::of::<Lot, _, _>(&self.beta, at),
                        decay: Passing::of::<Lot, _, _>(&self.decay, at),
                    };
                let moves = lot::Moves {
                    rows: Offsets {
                        read: &rows_at.0,
                        write: &rows_at.1,
                    },
                    states: states_at.each_ref().map(|at| Offsets {
                        read: &at.0,
                        write: &at.1,
                    }),
                };
                let read = lot::OneLot::lot::<false, _, KHead, Rep, _, _, _, _>(
                    device,
                    inputs,
                    weights.conv1d,
                    weights.norm,
                    &moves,
                    &mut seats,
                );
                type Place = m![1 #{!} ({ Count<Lot> }), Lot, KHead, Rep, Dv];
                let place = Passing::place::<Lot, _, _>(&mut out, at);
                let place: HbmTensorViewMut<'_, _, Chips, Place> = view::relabel(place);
                put(device, read.view(), place);
            }
            out
        }

        /// One token of each of up to 128 requests: what is small a row runs once for all of them.
        #[inline]
        fn wide(
            &self,
            device: &mut Device,
            weights: &Weights<'_>,
            places: &Places,
            rows: usize,
            mut seats: Seats<'_, Chips, KHead, Rep>,
        ) -> Table<m![Recalled]> {
            type Tiles = m![Seat / 128];
            type Of<E> = m![1 # ({ Count<Rows128> }), Lots8, Each, { E }];
            let own: HbmTensorView<'_, _, Chips, m![{ Tiles }, Lots8, Each, Part, KHead, Dk]> =
                view::relabel(self.rows.view());
            let inputs = lot::Inputs {
                rows: view::tile::<Tiles, 1, m![1 # ({ Tiles }), Lots8, Each, Part, KHead, Dk], _>(
                    own,
                    AHEAD / Rows128::SIZE,
                ),
                gate: view::relabel::<HbmTensorView<_, Chips, Of<Values>>, _>(Passing::of::<
                    Rows128,
                    _,
                    _,
                >(
                    &self.gate, 0
                )),
                beta: view::relabel::<HbmTensorView<_, Chips, Of<m![KHead, Rep]>>, _>(
                    Passing::of::<Rows128, _, _>(&self.beta, 0),
                ),
                decay: view::relabel::<HbmTensorView<_, Chips, Of<m![KHead, Rep]>>, _>(
                    Passing::of::<Rows128, _, _>(&self.decay, 0),
                ),
            };
            let each = |table| view::alias::<m![Lots8, Each], _, _, _>(table);
            let past_at = (each(&places.rows.0), each(&places.rows.1));
            let state_at = (each(&places.states.0), each(&places.states.1));
            let moves = many::Moves {
                rows: Offsets {
                    read: &past_at.0,
                    write: &past_at.1,
                },
                states: Offsets {
                    read: &state_at.0,
                    write: &state_at.1,
                },
            };
            let ahead = many::EveryLot::ahead(device, &moves, &seats);
            let read = many::EveryLot::many::<false, _, KHead, Rep, _, _, _, _>(
                device,
                inputs,
                weights.conv1d,
                weights.norm,
                &moves,
                &mut seats,
                ahead,
                rows.div_ceil(const { 2 * Each::SIZE }),
            );
            type Place = m![1 #{!} ({ Count<Rows128> }), Lots8, Each, KHead, Rep, Dv];
            let mut out: Table<m![Recalled]> = hbm();
            let place = Passing::place::<Rows128, _, _>(&mut out, 0);
            let place: HbmTensorViewMut<'_, _, Chips, Place> = view::relabel(place);
            put(device, read.view(), place);
            out
        }
    }

    /// The gated values of every row, before their projection.
    #[inline]
    pub fn recur(
        device: &mut Device,
        (weights, landed): (&Weights<'_>, Landed),
        input: &Table<m![Hidden]>,
        (step, masks): (&Input, &Masks<Chips>),
        lay: Lay,
        mut seat: memory::Seat<'_, Chips, KHead, Rep>,
    ) -> Table<m![Recalled]> {
        let mut inputs = Inputs {
            rows: hbm(),
            gate: hbm(),
            beta: hbm(),
            decay: hbm(),
        };
        let (rates, live) = (weights.rates, &step.live);
        if !lay.prompt && lay.rows <= const { Rows16::SIZE } {
            inputs.project::<Rows16>(device, rates, &landed, input, live, 1);
        } else if lay.few {
            inputs.project::<Rows32>(device, rates, &landed, input, live, 1);
        } else if !lay.prompt && lay.rows <= const { Rows64::SIZE } {
            inputs.project::<Rows64>(device, rates, &landed, input, live, 1);
        } else {
            inputs.project::<Rows128>(device, rates, &landed, input, live, lay.passes);
        }
        drop(landed);
        if lay.prompt {
            let gate = view::relabel(inputs.gate);
            let beta = view::relabel(inputs.beta);
            let decay = view::relabel(inputs.decay);
            let own = PromptInputs {
                gate: &gate,
                beta: &beta,
                decay: &decay,
                last: &step.last,
                masks,
            };
            let lots = lay.rows.div_ceil(const { T::SIZE });
            view::relabel(PromptLots::prompt::<false, _, _, _>(
                device,
                inputs.rows,
                &own,
                weights.conv1d,
                weights.norm,
                &mut seat,
                lots,
            ))
        } else {
            let seats = Seats {
                memory: seat.memory,
                first: seat.first,
            };
            if lay.few {
                inputs.lots(device, weights, &step.places, lay.rows, seats)
            } else {
                inputs.wide(device, weights, &step.places, lay.rows, seats)
            }
        }
    }
}

pub mod indexed {
    //! Attention over the tokens that an index keeps, for the rows of a step: one token of each of
    //! up to 128 requests, or up to 1024 consecutive ones of one.

    use super::super::{Chips, Hidden, Pages, Pairs, Values};
    use super::Lay;
    use super::passes::{self, CodeCopies, Projection, Weight};
    use super::qsa::prompt::{PromptBanks, PromptGains, R64};
    use super::qsa::{
        Banks, BlockRope, Blocks, Cluster, Eight, Gains, Halves, Head, IxDim, IxLane, Kept, Live,
        One, Part, Projected, QHead, QsaAttention, Rotated, Row as Row8, Seen, Token,
    };
    use super::rows::{Count, Passing, Row, Table};
    use crate::primitives::contramap::moves::put;
    use crate::tensor::layout::Cells;
    use crate::tensor::view::Alias;
    use crate::tensor::{hbm, prelude::*, view};

    axes![
        Rows128 = 128,
        Rows64 = 64,
        Rows32 = 32,
        Rows16 = 16,
        Waves = 8
    ];

    /// Blocks of its request that stay for a row.
    const KEPT: usize = 512;

    type Of<D, E> = HbmTensor<D, Chips, E>;

    /// Byte offsets, within a layer's range of the pools, of the rows' own tokens and of the pages
    /// of their requests: in the keys and values, then in the index. Up to sixteen rows have tables
    /// of their own.
    #[derive(DeviceSend)]
    pub struct Places {
        pub token: [Of<i32, m![Row, 1]>; 2],
        pub pages: [Of<i32, m![Pages, Rows128]>; 2],
        pub few_pages: [Of<i32, m![Pages, Rows16]>; 2],
        /// The pages of a prompt's request, by number.
        pub prompt: Of<i32, m![Pages]>,
    }

    /// What every row sees, as [`Seen`] names it, and how many pages the longest request has begun.
    #[derive(DeviceSend)]
    pub struct Input {
        pub places: Places,
        pub tokens: Table<m![Eight], i32>,
        pub blocks: Table<m![Eight], i32>,
        pub rope: Table<m![Halves, Rotated], f32>,
        pub pages: Of<i32, m![1]>,
    }

    /// The tables that say which token and block a slice's lanes hold, each block's rotation, and
    /// what a lane of the index queries adds to a score.
    #[derive(DeviceSend)]
    pub struct Constants {
        pub block_rope: BlockRope,
        pub positions: Of<i32, m![Pages, Token]>,
        pub block_ids: Of<i32, m![Pages, Token / 4]>,
        pub share: Of<f32, m![IxLane]>,
    }

    /// The gains of a layer, as [`Attention`](super::super::Attention) names them.
    pub struct Weights<'a> {
        pub query: &'a Of<f32, m![Head]>,
        pub key: &'a Of<f32, m![Head]>,
        pub index_query: &'a Of<f32, m![IxDim]>,
        pub index_key: &'a Of<f32, m![IxDim]>,
    }

    /// The weights of a layer's projections in SRAM.
    pub struct Landed {
        pairs: passes::Landed<Hidden, Pairs>,
        rest: passes::Landed<Hidden, Values>,
    }

    impl Landed {
        #[inline]
        pub fn land(
            device: &mut Device,
            pairs: &Weight<Hidden, Pairs>,
            rest: &Weight<Hidden, Values>,
        ) -> Self {
            Self {
                pairs: Projection::land(device, pairs),
                rest: Projection::land(device, rest),
            }
        }
    }

    /// Queries, then their output gates, and the rest of the projections of every row.
    struct Heads {
        pairs: Of<bf16, m![Pairs / 2048, Row, Pairs % 2048]>,
        rest: Table<m![Values]>,
    }

    impl Heads {
        /// One projection at a time fills the registers, for both need not fit.
        #[inline]
        fn project<B: AxisName>(
            &mut self,
            device: &mut Device,
            landed: &Landed,
            input: &Table<m![Hidden]>,
            passes: usize,
        ) {
            for at in 0..passes {
                let grouped =
                    CodeCopies::group::<Hidden, B, _>(device, Passing::of::<B, _, _>(input, at));
                let rows = CodeCopies::copy(device, &grouped);
                drop(grouped);
                let held = Projection::hold(device, &landed.pairs);
                let pairs = Projection::<_, Pairs>::pass::<B>(device, &held, &rows);
                drop(held);
                type All<B> = m![Pairs / 2048, { Count<B> }, B, Pairs % 2048];
                type Here<B> = m![Pairs / 2048, 1 #{!} ({ Count<B> }), B, Pairs % 2048];
                let place: HbmTensorViewMut<'_, _, Chips, All<B>> =
                    view::relabel(self.pairs.view_mut());
                put(
                    device,
                    pairs.view(),
                    view::tile::<Count<B>, 1, Here<B>, _>(place, at),
                );
                drop(pairs);
                let held = Projection::hold(device, &landed.rest);
                let rest = Projection::<_, Values>::pass::<B>(device, &held, &rows);
                Passing::store::<B, _>(device, &rest, &mut self.rest, at);
            }
        }

        fn half(&self, at: usize) -> Alias<'_, Table<m![Values]>> {
            type Half = m![Row, Pairs % 2048];
            view::alias_tile::<m![Pairs / 2048], 1, Half, m![Row, Values], _, _, _>(&self.pairs, at)
        }
    }

    /// The first `B` rows of a table, by the clusters and the `R` rows of each.
    fn first<B: AxisName, R: AxisName, D: MaterializableScalar, E: Cells, To: Cells>(
        table: &Table<E, D>,
    ) -> Alias<'_, HbmTensor<D, Chips, m![One, Cluster, R, { To }]>> {
        type Seated<R, To> = m![One, Cluster, R, { To }];
        view::alias_tile::<Count<B>, 1, Seated<R, To>, Seated<R, To>, _, _, _>(table, 0)
    }

    /// Every row's gated heads, before their projection.
    #[inline]
    pub fn attend(
        device: &mut Device,
        (weights, landed): (&Weights<'_>, Landed),
        input: &Table<m![Hidden]>,
        (sight, constants): (&Input, &Constants),
        lay: Lay,
        (kept, first_page): (&mut Kept, usize),
    ) -> Table<m![Values]> {
        let mut heads = Heads {
            pairs: hbm(),
            rest: hbm(),
        };
        let places = &sight.places;
        if !lay.prompt && lay.rows <= const { Rows16::SIZE } {
            heads.project::<Rows16>(device, &landed, input, 1);
        } else if lay.few {
            heads.project::<Rows32>(device, &landed, input, 1);
        } else if !lay.prompt && lay.rows <= const { Rows64::SIZE } {
            heads.project::<Rows64>(device, &landed, input, 1);
        } else {
            heads.project::<Rows128>(device, &landed, input, lay.passes);
        }
        drop(landed);
        let (queries, gates) = (heads.half(0), heads.half(1));
        let live = Live {
            rows: lay.rows,
            pages: sight.pages.extent::<m![Pages]>(),
        };
        let gains = Gains {
            query: weights.query,
            key: weights.key,
            index_query: weights.index_query,
        };
        macro_rules! wave {
            ($out:ident, $rows:ident, $seats:ident, $pages:ident) => {{
                type Paged = m![One, Pages, Cluster, $seats];
                let mut banks = Banks::<$seats, One> {
                    kept,
                    first: first_page,
                    token: &view::alias_tile::<
                        Count<$rows>,
                        1,
                        m![One, Cluster, $seats],
                        m![One, Cluster, $seats],
                        _,
                        _,
                        _,
                    >(&places.token[0], 0),
                    index_token: &view::alias_tile::<
                        Count<$rows>,
                        1,
                        m![One, Cluster, $seats],
                        m![One, Cluster, $seats],
                        _,
                        _,
                        _,
                    >(&places.token[1], 0),
                    pages: &view::alias::<Paged, _, _, _>(&places.$pages[0]),
                    index_pages: &view::alias::<Paged, _, _, _>(&places.$pages[1]),
                };
                let blocks = Blocks {
                    gain: weights.index_key,
                    rope: &constants.block_rope,
                };
                let seen = Seen::<$seats, One> {
                    tokens: &first::<$rows, $seats, _, _, m![Eight]>(&sight.tokens),
                    blocks: &first::<$rows, $seats, _, _, m![Eight]>(&sight.blocks),
                    rope: &first::<$rows, $seats, _, _, m![Halves, Rotated]>(&sight.rope),
                    positions: &constants.positions,
                    block_ids: &constants.block_ids,
                    share: &constants.share,
                };
                let rows = Projected::<$seats, One> {
                    queries: &first::<$rows, $seats, _, _, m![QHead, Head]>(&queries),
                    gates: &first::<$rows, $seats, _, _, m![QHead, Head]>(&gates),
                    rest: &first::<$rows, $seats, _, _, m![Part, Head]>(&heads.rest),
                };
                let heads = QsaAttention::<$seats, KEPT>::decode_waves(
                    device,
                    &rows,
                    &gains,
                    &mut banks,
                    &blocks,
                    (&seen, live),
                );
                let heads: Of<bf16, m![$rows, Values]> = view::relabel(heads);
                put(
                    device,
                    heads.view(),
                    Passing::place::<$rows, _, _>(&mut $out, 0),
                );
            }};
        }
        if lay.prompt {
            type Waved<E> = m![Waves, Cluster, R64, { E }];
            type At = m![Waves, Cluster, R64];
            let heads = QsaAttention::<R64, KEPT>::prefill::<Waves>(
                device,
                &Projected::<R64, Waves> {
                    queries: &view::alias::<Waved<m![QHead, Head]>, _, _, _>(&queries),
                    gates: &view::alias::<Waved<m![QHead, Head]>, _, _, _>(&gates),
                    rest: &view::alias::<Waved<m![Part, Head]>, _, _, _>(&heads.rest),
                },
                &PromptGains {
                    rows: gains,
                    index_key: weights.index_key,
                    rope: &constants.block_rope,
                },
                &mut PromptBanks::<Waves> {
                    kept,
                    first: first_page,
                    pages: &places.prompt,
                    token: &view::alias::<At, _, _, _>(&places.token[0]),
                    index_token: &view::alias::<At, _, _, _>(&places.token[1]),
                },
                (
                    &Seen::<R64, Waves> {
                        tokens: &view::alias::<Waved<m![Eight]>, _, _, _>(&sight.tokens),
                        blocks: &view::alias::<Waved<m![Eight]>, _, _, _>(&sight.blocks),
                        rope: &view::alias::<Waved<m![Halves, Rotated]>, _, _, _>(&sight.rope),
                        positions: &constants.positions,
                        block_ids: &constants.block_ids,
                        share: &constants.share,
                    },
                    live,
                ),
            );
            view::relabel(heads)
        } else {
            let mut out: Table<m![Values]> = hbm();
            if lay.rows <= const { Rows16::SIZE } {
                wave!(out, Rows16, Row8, few_pages);
            } else {
                wave!(out, Rows128, R64, pages);
            }
            out
        }
    }
}

pub mod lookup {
    //! The per-token embedding of the rows of a step: decode steps take a token of each request, a
    //! prompt 256 consecutive ones at a time.

    use super::super::{Chips, Hidden};
    use super::hyper::{
        Cluster, Group, Lanes, OnChips, OwnLane, Rows, Stream, StreamRows, Streams,
    };
    use super::ple::{PastPool, PleLookup, Side, Wide};
    use super::rows::{BySeat, Counts, Flow, PassOf, Row, Seated, SeatedMut, Table};
    use crate::primitives::contramap::moves::dma;
    use crate::tensor::{hbm, prelude::*, view};

    axes![Rows128 = 128, Tiles = 4, Past = 16];

    /// The keys of the four streams, then the value, of every row.
    pub type Keys = OnChips<bf16, m![Side, Row, Hidden]>;

    /// Where the rows' requests lie in the pool of gated values.
    #[derive(DeviceSend)]
    pub struct Input {
        /// Byte offsets of each row's past row nine, six and three tokens back, and of its own.
        pub ninth: OnChips<i32, m![Rows128]>,
        pub sixth: OnChips<i32, m![Rows128]>,
        pub third: OnChips<i32, m![Rows128]>,
        pub own: OnChips<i32, m![Rows128]>,
        /// [`Last`](super::ple::Last) of every 256 rows of a prompt.
        pub last: OnChips<i32, m![Tiles, Past]>,
    }

    /// The keys and the value of a pass, on the slices of their streams.
    fn keys_of<P: AxisName, R: AxisName>(
        device: &mut Device,
        keys: &Keys,
        at: usize,
    ) -> (Streams<P, R>, Rows<P, R>) {
        type Here<P, R> = Seated<P, R, m![Hidden]>;
        let all: HbmTensorView<'_, _, Chips, m![Side, { BySeat<P, R, m![Hidden]> }]> =
            view::relabel(keys.view());
        let own = view::tile::<Counts<P, R>, 1, m![Side, { Here<P, R> }], _>(all, at);
        let streams = view::front::<m![1], m![Side], m![Stream], Here<P, R>, _>(own.clone());
        let streams = dma(device, streams);
        let value =
            view::tile::<m![Side], 1, m![1 # Side, { Here<P, R> }], _>(own, const { Stream::SIZE });
        (streams, dma(device, value))
    }

    /// Adds the lookup of one token of each request of a pass.
    pub fn decode<P: AxisName, R: AxisName>(
        device: &mut Device,
        lookup: &PleLookup<'_>,
        keys: &Keys,
        flow: &mut Flow,
        (pool, tables): (&mut PastPool, &Input),
        own: &Lanes<P, R>,
    ) {
        type Tiles<P, R> = m![Rows128 / ({ Symbol<PassOf<P, R>> })];
        type Seats<P, R> = m![Cluster, { Group<P> }, R];
        let at =
            |table| view::alias_tile::<Tiles<P, R>, 1, Seats<P, R>, Seats<P, R>, _, _, _>(table, 0);
        let (ninth, sixth, third, last) = (
            at(&tables.ninth),
            at(&tables.sixth),
            at(&tables.third),
            at(&tables.own),
        );
        flow.each::<P, R>(device, 1, |device, _, streams| {
            let (keys, value) = keys_of::<P, R>(device, keys, 0);
            lookup.decode(
                device,
                &streams,
                (&keys, value),
                (&mut *pool, [&*ninth, &*sixth, &*third, &*last]),
                own,
            )
        });
    }

    /// Adds the lookup of every token of a prompt, 256 at a time in `T` rows a slice group; the
    /// passes of the streams are of `R` rows a slice group.
    pub fn prefill<P: AxisName, R: AxisName, T: AxisName>(
        device: &mut Device,
        lookup: &PleLookup<'_>,
        keys: &Keys,
        flow: &mut Flow,
        (past, seat, tables): (&mut PastPool, usize, &Input),
        own: &OnChips<f32, OwnLane<T>>,
        (rows, passes): (usize, usize),
    ) {
        let own = Lanes::<P, T>::load(device, own);
        let mut all: Table<Wide> = hbm();
        flow.each::<P, R>(device, passes, |device, at, streams| {
            let place: HbmTensorViewMut<'_, _, Chips, BySeat<P, R, Wide>> =
                view::relabel(all.view_mut());
            let place = view::tile::<Counts<P, R>, 1, SeatedMut<P, R, Wide>, _>(place, at);
            StreamRows::store_streams::<P, R, _>(device, &streams, place);
            streams
        });
        for tile in 0..rows.div_ceil(const { PassOf::<P, T>::SIZE }) {
            let streams: HbmTensorView<'_, _, Chips, BySeat<P, T, Wide>> =
                view::relabel(all.view());
            let streams = view::tile::<Counts<P, T>, 1, Seated<P, T, Wide>, _>(streams, tile);
            let streams = StreamRows::land_streams::<P, T, _>(device, streams);
            let (keys, value) = keys_of::<P, T>(device, keys, tile);
            let last = view::alias_tile::<m![Tiles], 1, m![Past], _, _, _, _>(&tables.last, tile);
            let added = lookup.prefill(
                device,
                &streams,
                (&keys, value),
                (&mut past[seat], &last),
                &own,
            );
            let place: HbmTensorViewMut<'_, _, Chips, BySeat<P, T, Wide>> =
                view::relabel(all.view_mut());
            let place = view::tile::<Counts<P, T>, 1, SeatedMut<P, T, Wide>, _>(place, tile);
            StreamRows::store_streams::<P, T, _>(device, &added, place);
        }
        flow.each::<P, R>(device, passes, |device, at, _| {
            let streams: HbmTensorView<'_, _, Chips, BySeat<P, R, Wide>> =
                view::relabel(all.view());
            let streams = view::tile::<Counts<P, R>, 1, Seated<P, R, Wide>, _>(streams, at);
            StreamRows::land_streams::<P, R, _>(device, streams)
        });
    }
}

pub mod rows {
    //! The rows of a step: up to 1024 in HBM, and their residual streams, which stay in SRAM for
    //! the whole step. A pass takes `R` rows a slice group of each cluster, where a slice holds `P`
    //! features of a stream.

    use super::super::recurrent::map::Exchange;
    use super::super::{Chips, Hidden};
    use super::hyper::{
        Cluster, Dm, Gate, Group, GroupOf, HyperConnections, Lanes, OfPiece, OnStreams, Own, Parts,
        Rows, Shares, Streams, Traded,
    };
    use super::passes::{CodeCopies, Projected};
    use crate::primitives::contramap::moves::{dma, put};
    use crate::primitives::order::Packets;
    use crate::primitives::{Transport, contramap};
    use crate::tensor::layout::Cells;
    use crate::tensor::{dm, prelude::*, view};
    use core::marker::PhantomData;

    axes![
        Row = 1024,
        // The slices of a cluster, and what each keeps of the streams and of the shares.
        Slice = 256,
        Kept = 20480,
        Shared = 512,
    ];

    /// `E` for every row of a step.
    pub type Table<E, D = bf16> = HbmTensor<D, Chips, m![Row, { E }]>;

    /// The rows of a pass.
    #[derive(Clone, Debug)]
    pub struct PassOf<P, R>(PhantomData<fn() -> (P, R)>);

    impl<P: AxisName, R: AxisName> AxisName for PassOf<P, R> {
        const NAME: Ident = Ident::new("PassOf");
        const SIZE: usize = Cluster::SIZE * GroupOf::<P>::SIZE * R::SIZE;
    }

    /// The passes of `B` rows in a step.
    #[derive(Clone, Debug)]
    pub struct CountOf<B>(PhantomData<fn() -> B>);

    impl<B: AxisName> AxisName for CountOf<B> {
        const NAME: Ident = Ident::new("CountOf");
        const SIZE: usize = Row::SIZE / B::SIZE;
    }

    pub type Count<B> = Symbol<CountOf<B>>;
    pub type Counts<P, R> = Count<PassOf<P, R>>;
    /// `E` of every row, by the clusters and slice groups that hold the rows.
    pub type BySeat<P, R, E> = m![{ Counts<P, R> }, Cluster, { Group<P> }, R, { E }];
    /// Those of one pass.
    pub type Seated<P, R, E> = m![1 # ({ Counts<P, R> }), Cluster, { Group<P> }, R, { E }];
    pub type SeatedMut<P, R, E> = m![1 #{!} ({ Counts<P, R> }), Cluster, { Group<P> }, R, { E }];

    /// The residual streams of every row, and the share of the running mixer's output that each
    /// takes. The storage names no row: a step's methods all take the same `P` and `R`, which do.
    pub struct Flow {
        streams: Dm<bf16, m![Slice], m![Kept]>,
        shares: Dm<f32, m![Slice], m![Shared, 1 # 8]>,
    }

    /// The rows of a pass in their own order, in packets that no row shares with the next.
    type InPieces<P, R> = Packets<
        m![R, { Own<P> } / ({ OfPiece<P> })],
        m![{ Own<P> } % ({ OfPiece<P> }) # 16],
        m![{ Own<P> } % ({ OfPiece<P> })],
    >;
    type AllRows<P, R> = m![{ Counts<P, R> }, R, { Own<P> }];
    type OfPasses<P, R> = m![{ Counts<P, R> }, R];

    impl Default for Flow {
        fn default() -> Self {
            Self {
                streams: dm(),
                shares: dm(),
            }
        }
    }

    impl Flow {
        fn take<P: AxisName, R: AxisName>(&self, device: &mut Device, at: usize) -> Streams<P, R> {
            let all: DmTensorView<'_, _, Chips, m![Cluster], OnStreams<P>, AllRows<P, R>> =
                view::relabel(self.streams.view());
            let own = view::tile::<Counts<P, R>, 1, m![1 # ({ Counts<P, R> }), R, { Own<P> }], _>(
                all, at,
            );
            contramap::<Streams<P, R>, { Transport::Direct(Tu::Main) }, InPieces<P, R>, _>(
                device, own,
            )
        }

        fn give<P: AxisName, R: AxisName>(
            &mut self,
            device: &mut Device,
            at: usize,
            rows: &Streams<P, R>,
        ) {
            let all: DmTensorViewMut<'_, _, Chips, m![Cluster], OnStreams<P>, AllRows<P, R>> =
                view::relabel(self.streams.view_mut());
            let own = view::tile::<Counts<P, R>, 1, m![1 #{!} ({ Counts<P, R> }), R, { Own<P> }], _>(
                all, at,
            );
            contramap::<Streams<P, R>, { Transport::Direct(Tu::Main) }, InPieces<P, R>, _>(
                device,
                (rows.view(), own),
            );
        }

        /// Every stream of the first `passes` passes starts as its embedded row.
        pub fn embed<P: AxisName, R: AxisName>(
            &mut self,
            device: &mut Device,
            rows: &Table<m![Hidden]>,
            passes: usize,
        ) {
            for at in 0..passes {
                let rows = Passing::land::<P, R>(device, rows, at);
                let rows = HyperConnections::<P>::expand(rows);
                self.give::<P, R>(device, at, &rows);
            }
        }

        /// Stores the rows that a mixer reads.
        pub fn enter<P: AxisName, R: AxisName>(
            &mut self,
            device: &mut Device,
            gate: &Gate<P, super::super::Low>,
            own: &Lanes<P, R>,
            out: &mut Table<m![Hidden]>,
            passes: usize,
        ) {
            let mut long = Long::<P, R>::new();
            for at in 0..passes {
                let streams = self.take::<P, R>(device, at);
                let (rows, shares) = HyperConnections::<P>::enter(device, &streams, gate, own);
                let all: DmTensorViewMut<
                    '_,
                    _,
                    Chips,
                    m![Cluster],
                    OnStreams<P>,
                    m![Shared, 1 # 8],
                > = view::relabel(self.shares.view_mut());
                let all = view::front::<m![1], m![Shared], OfPasses<P, R>, m![1 # 8], _>(all);
                let place = view::tile::<
                    Counts<P, R>,
                    1,
                    m![[1 #{!} ({ Counts<P, R> }), R] #{!} Shared, 1 # 8],
                    _,
                >(all, at);
                contramap::<Shares<P, R>, { Transport::Direct(Tu::Main) }, (), _>(
                    device,
                    (shares.view(), place),
                );
                Passing::leave::<P, R>(device, rows, &mut long, out, at);
            }
        }

        /// Adds a mixer's output to the streams.
        pub fn exit<P: AxisName, R: AxisName>(
            &mut self,
            device: &mut Device,
            output: &Table<m![Hidden]>,
            passes: usize,
        ) {
            for at in 0..passes {
                let output = Passing::land::<P, R>(device, output, at);
                let streams = self.take::<P, R>(device, at);
                let all: DmTensorView<'_, _, Chips, m![Cluster], OnStreams<P>, m![Shared, 1 # 8]> =
                    view::relabel(self.shares.view());
                let all = view::front::<m![1], m![Shared], OfPasses<P, R>, m![1 # 8], _>(all);
                let shares = view::tile::<
                    Counts<P, R>,
                    1,
                    m![[1 # ({ Counts<P, R> }), R] # Shared, 1 # 8],
                    _,
                >(all, at);
                let shares = contramap::<Shares<P, R>, { Transport::Direct(Tu::Main) }, (), _>(
                    device, shares,
                );
                let streams = HyperConnections::<P>::exit(device, &streams, output, &shares);
                self.give::<P, R>(device, at, &streams);
            }
        }

        /// The rows behind the last mixer.
        pub fn collapse<P: AxisName, R: AxisName, L: AxisName>(
            &self,
            device: &mut Device,
            gate: &Gate<P, L>,
            own: &Lanes<P, R>,
            out: &mut Table<m![Hidden]>,
            passes: usize,
        ) {
            let mut long = Long::<P, R>::new();
            for at in 0..passes {
                let streams = self.take::<P, R>(device, at);
                let rows = HyperConnections::<P>::collapse(device, &streams, gate, own);
                Passing::leave::<P, R>(device, rows, &mut long, out, at);
            }
        }

        /// Runs `step` over the streams of each of the first `passes` passes.
        pub fn each<P: AxisName, R: AxisName>(
            &mut self,
            device: &mut Device,
            passes: usize,
            mut step: impl FnMut(&mut Device, usize, Streams<P, R>) -> Streams<P, R>,
        ) {
            for at in 0..passes {
                let streams = self.take::<P, R>(device, at);
                let streams = step(device, at, streams);
                self.give::<P, R>(device, at, &streams);
            }
        }
    }

    /// The rows of a slice group that a slice keeps once parts of `P` features trade places with
    /// rows.
    #[derive(Clone, Debug)]
    struct LeftOf<P, R>(PhantomData<fn() -> (P, R)>);

    impl<P: AxisName, R: AxisName> AxisName for LeftOf<P, R> {
        const NAME: Ident = Ident::new("LeftOf");
        const SIZE: usize = R::SIZE / Traded::<P>::SIZE;
    }

    type Left<P, R> = Symbol<LeftOf<P, R>>;
    type Whole<P> = Symbol<Traded<P>>;
    /// The rows of a pass as they are stored. One lives through all passes: in a place that the
    /// next pass reuses, its streams would wait for the store.
    type Long<P, R> = DmTensor<
        bf16,
        Chips,
        m![Cluster],
        m![{ Group<P> }, { Parts<P> } / ({ Whole<P> }), R / ({ Left<P, R> }), 1 # 4],
        m![R % ({ Left<P, R> }), { Parts<P> } % ({ Whole<P> }), { Own<P> }],
    >;

    /// Rows on their way between a table and a pass.
    pub struct Passing;

    impl Passing {
        /// The rows of pass `at`, `B` a pass.
        pub fn of<B: AxisName, D: MaterializableScalar, E: Cells>(
            table: &Table<E, D>,
            at: usize,
        ) -> HbmTensorView<'_, D, Chips, m![1 # ({ Count<B> }), B, { E }]> {
            let all: HbmTensorView<'_, D, Chips, m![{ Count<B> }, B, { E }]> =
                view::relabel(table.view());
            view::tile::<Count<B>, 1, m![1 # ({ Count<B> }), B, { E }], _>(all, at)
        }

        /// [`of`](Self::of), to write.
        pub fn place<B: AxisName, D: MaterializableScalar, E: Cells>(
            table: &mut Table<E, D>,
            at: usize,
        ) -> HbmTensorViewMut<'_, D, Chips, m![1 #{!} ({ Count<B> }), B, { E }]> {
            let all: HbmTensorViewMut<'_, D, Chips, m![{ Count<B> }, B, { E }]> =
                view::relabel(table.view_mut());
            view::tile::<Count<B>, 1, m![1 #{!} ({ Count<B> }), B, { E }], _>(all, at)
        }

        /// Stores the outputs of a pass.
        pub fn store<B: AxisName, O: AxisName>(
            device: &mut Device,
            rows: &Projected<O, B>,
            table: &mut Table<m![O]>,
            at: usize,
        ) {
            Self::put(device, rows, Self::place::<B, _, _>(table, at));
        }

        /// Stores the outputs of a pass at `place`.
        pub fn put<B: AxisName, O: AxisName, E: M>(
            device: &mut Device,
            rows: &Projected<O, B>,
            place: HbmTensorViewMut<'_, bf16, Chips, E>,
        ) {
            if const { CodeCopies::breaks::<O, B>() } {
                let rows = CodeCopies::complete(device, rows);
                put(device, rows.view(), place);
            } else {
                put(device, rows.view(), place);
            }
        }

        /// Lands the rows of a pass on the slices of all their streams.
        fn land<P: AxisName, R: AxisName>(
            device: &mut Device,
            table: &Table<m![Hidden]>,
            at: usize,
        ) -> Rows<P, R> {
            let all: HbmTensorView<'_, _, Chips, BySeat<P, R, m![Hidden]>> =
                view::relabel(table.view());
            dma(
                device,
                view::tile::<Counts<P, R>, 1, Seated<P, R, m![Hidden]>, _>(all, at),
            )
        }

        /// Stores the rows of a pass. Slices first trade features for rows, so that each stores
        /// whole bursts: the memory would have to read back one that a run ends in.
        fn leave<P: AxisName, R: AxisName>(
            device: &mut Device,
            rows: Rows<P, R>,
            long: &mut Long<P, R>,
            out: &mut Table<m![Hidden]>,
            at: usize,
        ) {
            type Lone<P, R> = DmTensor<
                bf16,
                Chips,
                m![Cluster],
                m![{ Group<P> }, { Parts<P> }, 1 # 4],
                m![R, { Own<P> }],
            >;
            let rows: Lone<P, R> = view::relabel(rows);
            Exchange::<
                m![R % ({ Left<P, R> }), { Own<P> } / ({ OfPiece<P> })],
                m![{ Parts<P> } % ({ Whole<P> })],
                m![R / ({ Left<P, R> })],
                m![{ Own<P> } % ({ OfPiece<P> })],
                m![{ Own<P> } % ({ OfPiece<P> }) # 16],
                4,
            >::fill(device, &rows, long);
            let all: HbmTensorViewMut<'_, _, Chips, BySeat<P, R, m![Hidden]>> =
                view::relabel(out.view_mut());
            let place = view::tile::<Counts<P, R>, 1, SeatedMut<P, R, m![Hidden]>, _>(all, at);
            put(device, long.view(), place);
        }
    }
}

pub mod qsa {
    //! Gated attention over the tokens that an index keeps of each request.
    //!
    //! - A row's index queries score every whole block of four tokens by the block's pooled key. The
    //!   best blocks stay, and the row attends to their tokens and to those of its unfinished block.
    //! - The rows of a cluster share its slices, and each holds a part of a page's tokens for its row,
    //!   so scores and weighted values stay in place and only the output is reduced over the slices.

    use super::super::{Block, Chips, Pages};
    use crate::primitives::contract::LaneMode;
    use crate::primitives::order::Lanes as _;
    use crate::tensor::view;
    use core::marker::PhantomData;

    use crate::tensor::prelude::*;

    use self::index::PageIndex;
    use self::loads::Landing;
    use super::super::moments::Moments;
    use super::super::recurrent::Repeated;
    use super::super::transpose::Transpose;
    use super::super::turn::HeldTurn;
    use crate::primitives::contramap::moves::{dma, wave_of};
    use crate::primitives::order::{Dense, Packets, Turned};
    use crate::primitives::reduce::{Along, Dealt, Down, Slices};
    use crate::primitives::{Contract, Map, Reduce, Transport, contract, contramap, map, reduce};
    use crate::tensor::cache;

    pub use self::index::{BlockRope, Blocks};

    axes![
        Cluster = 2,
        Row = 8,
        One = 1,
        QHead = 8,
        Head = 256,
        IxLane = 8,
        IxPart = 16,
        IxDim = 128,
        Rotated = 64,
        Halves = 2,
        Token = 1024,
        Quad = 4,
        Eight = 8,
        Part = 8
    ];

    const EPSILON: f32 = 1e-6;
    /// The tokens of a page that a slice holds.
    #[derive(Clone, Debug)]
    pub struct CellOf<R>(PhantomData<fn() -> R>);

    impl<R: AxisName> AxisName for CellOf<R> {
        const NAME: Ident = Ident::new("CellOf");
        const SIZE: usize = 4 * R::SIZE;
    }

    /// The blocks of a page that a slice holds.
    #[derive(Clone, Debug)]
    pub struct NearOf<R>(PhantomData<fn() -> R>);

    impl<R: AxisName> AxisName for NearOf<R> {
        const NAME: Ident = Ident::new("NearOf");
        const SIZE: usize = R::SIZE;
    }

    /// The slices of a row.
    #[derive(Clone, Debug)]
    pub struct ShareOf<R>(PhantomData<fn() -> R>);

    impl<R: AxisName> AxisName for ShareOf<R> {
        const NAME: Ident = Ident::new("ShareOf");
        const SIZE: usize = 256 / R::SIZE;
    }

    /// The features of a row's output that a slice holds, where a group of slices has `N` rows.
    #[derive(Clone, Debug)]
    pub struct OwnOf<R, N>(PhantomData<fn() -> (R, N)>);

    impl<R: AxisName, N: AxisName> AxisName for OwnOf<R, N> {
        const NAME: Ident = Ident::new("OwnOf");
        const SIZE: usize = QHead::SIZE * Head::SIZE * R::SIZE * N::SIZE / 256;
    }

    type OnChips<D, E> = HbmTensor<D, Chips, E>;
    type Cell<R> = Symbol<CellOf<R>>;
    type Near<R> = Symbol<NearOf<R>>;
    type Share<R> = Symbol<ShareOf<R>>;
    /// A row's slices, by the tokens of a page that each holds.
    type OnTokens<R> = m![R, Token / ({ Cell<R> })];
    /// The tokens of a slice.
    type InCell<R> = m![Token % ({ Cell<R> })];
    /// A row's slices alike.
    type Every<R> = m![R, 32 = ({ Share<R> })];
    type Dm<R, D, E> = On<OnTokens<R>, D, E>;
    /// `E` of each slice `Sl` of both clusters.
    type On<Sl, D, E> = DmTensor<D, Chips, m![Cluster], Sl, E>;
    type Vrf<R, E, D = f32> = VrfTensor<D, Chips, m![Cluster], OnTokens<R>, E>;
    type Trf<R, L, E> = TrfTensor<bf16, Chips, m![Cluster], OnTokens<R>, L, E>;
    type Lone = m![1 # 8];

    /// A row's features in runs over its slices.
    pub type Outputs<R, N = One> = On<To<R, N>, bf16, m![{ Features } % ({ Own<R, N> })]>;
    type Features = m![QHead, Head];
    type Own<R, N> = Symbol<OwnOf<R, N>>;
    type To<R, N> = m![R, N, { Features } / ({ Own<R, N> })];
    /// `E` features of the tokens of a page.
    type PageOf<E> = HbmTensor<bf16, Chips, m![Token, E]>;
    /// A runtime number of pages, each layer's a range after the previous layer's.
    pub type Pool<E> = cache::Pool<bf16, Chips, m![Token, E]>;
    /// A byte offset of each row of `W` waves.
    pub type At<R, W = One> = OnChips<i32, m![W, Cluster, R]>;
    /// The byte offset, in a layer's range of a pool, of every page of each row's request.
    pub type PagesAt<R, W = One> = OnChips<i32, m![W, Pages, Cluster, R]>;
    /// `[cos | sin]`, then `[-sin | cos]`, of each row's position.
    pub type Rope<R, W = One> = OnChips<f32, m![W, Cluster, R, Halves, Rotated]>;
    /// A count of each row, in every lane.
    pub type Count8<R, W = One> = OnChips<i32, m![W, Cluster, R, Eight]>;

    /// Each row's projections: queries, their output gates, and its key, value, index queries and index
    /// key.
    pub struct Projected<'a, R: AxisName, W: AxisName = One> {
        pub queries: &'a OnChips<bf16, m![W, Cluster, R, QHead, Head]>,
        pub gates: &'a OnChips<bf16, m![W, Cluster, R, QHead, Head]>,
        pub rest: &'a OnChips<bf16, m![W, Cluster, R, Part, Head]>,
    }

    /// One plus the checkpoint's gains, the queries' over `sqrt(256)`.
    pub struct Gains<'a> {
        pub query: &'a OnChips<f32, m![Head]>,
        pub key: &'a OnChips<f32, m![Head]>,
        pub index_query: &'a OnChips<f32, m![IxDim]>,
    }

    /// The keys, values and index keys that requests keep. They hold finite values, also past the live
    /// tokens.
    #[derive(DeviceSend)]
    pub struct Kept {
        pub keys: Pool<Head>,
        pub values: Pool<Head>,
        pub index: Pool<IxDim>,
    }

    impl Kept {
        const HEAD_BYTES: usize = Token::SIZE * Head::SIZE * bf16::BITS / 8;
        const INDEX_BYTES: usize = Token::SIZE * IxDim::SIZE * bf16::BITS / 8;
        /// Bytes of a page's keys, values and index keys in a layer, on each chip.
        pub const PAGE_BYTES: usize = 2 * Self::HEAD_BYTES + Self::INDEX_BYTES;
    }

    /// A layer's range of the pools, from page `first`, and where the rows' own tokens and pages lie in
    /// it.
    pub struct Banks<'a, R: AxisName, W: AxisName = One> {
        pub kept: &'a mut Kept,
        pub first: usize,
        pub token: &'a At<R, W>,
        pub index_token: &'a At<R, W>,
        pub pages: &'a PagesAt<R, W>,
        pub index_pages: &'a PagesAt<R, W>,
    }

    /// What each row sees, and the tables that say which token and block a slice's lanes hold.
    pub struct Seen<'a, R: AxisName, W: AxisName = One> {
        /// Tokens, with its own.
        pub tokens: &'a Count8<R, W>,
        /// Whole blocks of four.
        pub blocks: &'a Count8<R, W>,
        pub rope: &'a Rope<R, W>,
        pub positions: &'a OnChips<i32, m![Pages, Token]>,
        pub block_ids: &'a OnChips<i32, m![Pages, Token / 4]>,
        /// What each lane of the index queries adds to a score: nothing, or one over `sqrt(128)`.
        pub share: &'a OnChips<f32, m![IxLane]>,
    }

    /// The rows of a step, or of one wave of it, that are live, and the pages that the longest of their
    /// requests has begun.
    #[derive(Clone, Copy)]
    pub struct Live {
        pub rows: usize,
        pub pages: usize,
    }

    /// Attention over the best `KEPT` blocks of each row's request.
    pub struct QsaAttention<R, const KEPT: usize>(PhantomData<fn() -> R>);

    impl<R: AxisName, const KEPT: usize> QsaAttention<R, KEPT> {
        /// Stores the tokens of the rows of wave `wave`, then attends each row to those that its
        /// request has kept, and to its own. The outputs of rows past the live ones are undefined.
        pub fn decode<W: AxisName>(
            device: &mut Device,
            rows: &Projected<'_, R, W>,
            gains: &Gains<'_>,
            banks: &mut Banks<'_, R, W>,
            blocks: &Blocks<'_>,
            (seen, wave, live): (&Seen<'_, R, W>, usize, Live),
        ) -> Outputs<R> {
            const { assert!(Block::SIZE == Pages::SIZE * Token::SIZE / 4) };
            let turn = Landing::turn_of::<R, W>(device, seen.rope, wave);
            let rest: Dm<R, bf16, m![Part, Head]> =
                Landing::every::<R, _, _, _>(device, wave_of(rows.rest, wave));
            let gain = Landing::constant::<R, _>(device, gains.key);
            let own = [banks.token, banks.index_token].map(|at| Landing::alike(at, wave));
            Landing::keep::<R>(
                device,
                &rest,
                (&gain, &turn),
                (banks.kept, banks.first),
                own.each_ref().map(|at| &**at),
            );

            let query: Dm<R, bf16, m![QHead, Head]> =
                Landing::every::<R, _, _, _>(device, wave_of(rows.queries, wave));
            let gain = Landing::constant::<R, _>(device, gains.query);
            let query = Banked::turned::<R, QHead, Head, _>(device, &query, &gain, &turn, EPSILON);

            // # The tokens its request has kept
            let kept = if live.pages * (const { Token::SIZE / 4 }) > KEPT {
                let gain = Landing::constant::<R, _>(device, gains.index_query);
                let ask = Landing::ask::<R>(device, rest, &gain, &turn);
                let keys = |device: &mut Device, page: usize| {
                    let index = (&banks.kept.index, banks.first);
                    blocks.page(device, index, banks.index_pages, (wave, page), live.rows)
                };
                let scores = PageIndex::scores::<R, _>(device, &ask, seen.share, keys, live.pages);
                let whole = Landing::lone::<R, W>(device, seen.blocks, wave);
                PageIndex::select::<R, KEPT>(device, &scores, seen.block_ids, &whole)
            } else {
                Landing::filled::<{ 1.0_f32.to_bits() }, R, _>(device)
            };
            // # Their values under the softmax of the scores
            let query: Dm<R, bf16, m![QHead, One, Head]> = view::relabel(query);
            let query = Landing::hold_lanes::<R, QHead, m![One, Head]>(device, &query);
            let tokens = Landing::lone::<R, W>(device, seen.tokens, wave);
            // A page's share lies in a place of its own: a running sum would be copied every page.
            let mut sums: Dm<R, f32, m![Pages, One, QHead, Head]> =
                Landing::filled::<0, R, _>(device);
            let mut totals: Dm<R, f32, m![Pages, One, QHead]> = Landing::filled::<0, R, _>(device);
            let (keys, values) = (&banks.kept.keys, &banks.kept.values);
            for page in 0..live.pages {
                let mask = Banked::mask::<R>(device, seen.positions, (&tokens, &kept), page);
                let mask: Dm<R, f32, m![One, { InCell<R> }]> = view::relabel(mask);
                let mask = contramap::<
                    Vrf<R, m![One, { InCell<R> }]>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, mask.view());
                let k: Dm<R, bf16, m![{ InCell<R> }, Head]> = Landing::recall::<R, W, Head, _>(
                    device,
                    (keys, banks.first),
                    banks.pages,
                    (wave, page),
                    live.rows,
                );
                let v: Dm<R, bf16, m![{ InCell<R> }, Head]> = Landing::recall::<R, W, Head, _>(
                    device,
                    (values, banks.first),
                    banks.pages,
                    (wave, page),
                    live.rows,
                );
                type Place<E> = m![Pages = 1 #{!} (Pages), { E }];
                Banked::attend::<R, One, _, _, _>(
                    device,
                    &query,
                    (k.view(), v.view()),
                    &mask,
                    (
                        view::tile::<m![Pages], 1, Place<m![One, QHead, Head]>, _>(
                            sums.view_mut(),
                            page,
                        ),
                        view::tile::<m![Pages], 1, Place<m![One, QHead]>, _>(
                            totals.view_mut(),
                            page,
                        ),
                    ),
                );
            }
            let sums = Banked::over_pages::<R, m![One, QHead, Head]>(device, &sums);
            let totals = Banked::over_pages::<R, m![One, QHead]>(device, &totals);
            Banked::gate_means::<R, One, _>(device, &sums, &totals, wave_of(rows.gates, wave))
        }
    }

    // # Heads

    /// Attention over the pages an index keeps.
    struct Banked;

    impl Banked {
        /// RMS norm and partial rotary of `H` heads of `D` features.
        fn turned<R: AxisName, H: AxisName, D: AxisName, E: M + 'static>(
            device: &mut Device,
            heads: &Dm<R, bf16, m![H, D]>,
            gain: &Vrf<R, m![D]>,
            (low, high): &(Vrf<R, E>, Vrf<R, E>),
            epsilon: f32,
        ) -> Dm<R, bf16, m![H, D]> {
            let square: Dm<R, f32, m![H, 1 # 8]> = Moments::square_run(device, heads);
            let root = map(
                device,
                Map::<Vrf<R, m![H, 1 # 8]>, Packets<m![H], Lone>, { Tu::Sub }>::on(|sum| {
                    let mean = sum.first().mul(const { 1.0 / D::SIZE as f32 });
                    mean.add(epsilon).rsqrt().pad()
                }),
                square.view(),
            );
            let normed = map(
                device,
                Map::<Dm<R, bf16, m![H, D]>, Packets<m![H, D / 8], m![D % 8]>>::on(|x| {
                    x.fours().mul(&root).mul1(gain).eights()
                }),
                heads.view(),
            );
            HeldTurn::rotate::<D, Rotated, _, _, _, _, _>(device, normed.view(), low, high)
        }

        /// One for each token of a page that a row sees and keeps, else zero.
        fn mask<R: AxisName>(
            device: &mut Device,
            positions: &OnChips<i32, m![Pages, Token]>,
            (tokens, kept): (&Vrf<R, Lone, i32>, &Dm<R, f32, m![Pages, { Near<R> }]>),
            page: usize,
        ) -> Dm<R, f32, InCell<R>> {
            let positions = view::tile::<m![Pages], 1, m![Pages = 1 # (Pages), Token], _>(
                positions.view(),
                page,
            );
            let positions = Landing::by_token::<R, _, _, InCell<R>, InCell<R>>(device, positions);
            let kept = contramap::<Dm<R, f32, Near<R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                view::tile::<m![Pages], 1, m![Pages = 1 # (Pages), { Near<R> }], _>(
                    kept.view(),
                    page,
                ),
            );
            let kept = Transpose::unpack::<8, _, _, _, _, Near<R>>(device, &kept);
            type OfBlock<R> = m![{ InCell<R> } / 4];
            let kept: Dm<R, f32, m![{ OfBlock<R> }, 1 # 8]> = view::relabel(kept);
            let kept = contramap::<
                Vrf<R, m![{ OfBlock<R> }, 1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                Packets<OfBlock<R>, Lone>,
                _,
            >(device, kept.view());
            map(
                device,
                Map::<Dm<R, f32, InCell<R>>, Packets<m![{ InCell<R> } / 8], m![Token % 8]>>::words(
                    |x| {
                        let live = x.sub(tokens).shr1(31).from_fixed(31);
                        live.fours().mul(&kept).eights()
                    },
                ),
                positions.view(),
            )
        }

        /// Each slice's share of the softmax numerator and denominator of `N` rows over the tokens it
        /// holds.
        ///
        /// Queries and keys are normalized, so a score is at most the product of their gains times 16
        /// and its exponential stays finite without subtracting the row's maximum.
        #[allow(clippy::type_complexity)]
        fn attend<R: AxisName, N: AxisName, Page: M, Sums: M, Totals: M>(
            device: &mut Device,
            query: &Trf<R, m![QHead], m![N, Head]>,
            (k, v): (
                DmTensorView<'_, bf16, Chips, m![Cluster], OnTokens<R>, Page>,
                DmTensorView<'_, bf16, Chips, m![Cluster], OnTokens<R>, Page>,
            ),
            mask: &Vrf<R, m![N, { InCell<R> }]>,
            (sums, totals): (
                DmTensorViewMut<'_, f32, Chips, m![Cluster], OnTokens<R>, Sums>,
                DmTensorViewMut<'_, f32, Chips, m![Cluster], OnTokens<R>, Totals>,
            ),
        ) {
            type ByToken<R, N> = Repeated<
                m![N, { InCell<R> }, Head / 16],
                m![Head % 16],
                m![N, { InCell<R> }, Head / 32],
                m![Head % 32],
                m![1],
                m![N, { InCell<R> }],
                m![N, { InCell<R> }],
                m![QHead],
                Turned<m![N, { InCell<R> } / 4, QHead], m![Token % 4]>,
            >;
            type ByFeature<R, N> = Repeated<
                m![N, Head / 32, { InCell<R> }, Head % 32 / 16],
                m![Head % 16],
                m![N, Head / 32, { InCell<R> }],
                m![Head % 32],
                m![Head % 32],
                m![N, Head / 32],
                m![N, Head / 32, QHead, Head % 32 / 8],
                m![Head % 8],
            >;
            type Weights<R, N> = m![N, QHead, { InCell<R> }];
            type InOrder<R, N> = Packets<m![N, QHead, { InCell<R> } / 8], m![Token % 8]>;
            let weights = contract(
                device,
                Contract::<
                    Dm<R, bf16, Weights<R, N>>,
                    { Transport::Direct(Tu::Main) },
                    ByToken<R, N>,
                >::then(LaneMode::Interleaved, |x| {
                    x.plain().fours().exp().eights()
                }),
                (k, query, ()),
            );
            let weights = map(
                device,
                Map::<Dm<R, bf16, Weights<R, N>>, InOrder<R, N>>::on(|x| {
                    x.fours().mul(mask).eights()
                }),
                weights.view(),
            );
            type OverTokens<R, N> = Along<Token, InOrder<R, N>, m![N, QHead], Dense>;
            reduce(
                device,
                Reduce::<{ ReduceOp::Sum }, Dm<R, f32, Totals>, OverTokens<R, N>>::on(
                    |x| x.fours(),
                    |sum| sum.pad(),
                ),
                (weights.view(), totals),
            );
            type Lanes<R, N> = Packets<m![QHead, N, { InCell<R> } / 16], m![Token % 16]>;
            let weights = contramap::<
                Trf<R, m![QHead], m![N, { InCell<R> }]>,
                { Transport::Direct(Tu::Sub) },
                Lanes<R, N>,
                _,
            >(device, weights.view());
            contract(
                device,
                Contract::<Dm<R, f32, Sums>, { Transport::Direct(Tu::Main) }, ByFeature<R, N>>::new(
                    LaneMode::Sequential,
                ),
                (v, &weights, sums),
            );
        }

        /// The sum over a request's pages.
        fn over_pages<R: AxisName, E: M>(
            device: &mut Device,
            parts: &Dm<R, f32, m![Pages, { E }]>,
        ) -> Dm<R, f32, E> {
            type OverPages<E> = Down<
                Pages,
                Packets<m![{ E } / 8, Pages], m![{ E } % 8]>,
                m![{ E } / 8],
                m![{ E } % 8],
            >;
            reduce(
                device,
                Reduce::<{ ReduceOp::Sum }, Dm<R, f32, E>, OverPages<E>>::on(
                    |x| x.fours(),
                    |sum| sum.eights(),
                ),
                parts.view(),
            )
        }

        /// The mean of `N` rows over their slices times the sigmoid of its gate.
        fn gate_means<R: AxisName, N: AxisName, E: M>(
            device: &mut Device,
            sums: &Dm<R, f32, m![N, QHead, Head]>,
            totals: &Dm<R, f32, m![N, QHead]>,
            gates: HbmTensorView<'_, bf16, Chips, E>,
        ) -> Outputs<R, N> {
            type InOwn<R, N> = m![{ Features } % ({ Own<R, N> })];
            type OfHeads<N> = Packets<m![N, QHead, Head / 8], m![Head % 8]>;
            let totals = reduce(
                device,
                Reduce::<
                    { ReduceOp::Sum },
                    On<Every<R>, f32, m![N, QHead]>,
                    Slices<Packets<m![N], m![QHead]>>,
                >::new(),
                totals.view(),
            );
            let totals: Dm<R, f32, m![N, QHead]> = view::relabel(totals);
            let totals = Transpose::unpack::<8, _, _, _, _, m![N, QHead]>(device, &totals);
            let totals = contramap::<
                Vrf<R, m![N, QHead, 1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                Packets<m![N, QHead], Lone>,
                _,
            >(device, totals.view());
            let means = reduce(
                device,
                Reduce::<
                    { ReduceOp::Sum },
                    On<To<R, N>, f32, InOwn<R, N>>,
                    Slices<OfHeads<N>, Dealt<m![{ InOwn<R, N> } / 8]>>,
                >::before(|x| x.fours().div(&totals).eights()),
                sums.view(),
            );
            let gates: Outputs<R, N> = dma(device, gates);
            type InTurn<R, N> = Packets<m![{ InOwn<R, N> } / 8], m![{ InOwn<R, N> } % 8]>;
            let gates = map(
                device,
                Map::<VrfTensor<f32, Chips, m![Cluster], To<R, N>, InOwn<R, N>>, InTurn<R, N>>::on(
                    |x| x.fours().sigmoid().eights(),
                ),
                gates.view(),
            );
            map(
                device,
                Map::<Outputs<R, N>, InTurn<R, N>>::on(|x| x.fours().mul(&gates).eights()),
                means.view(),
            )
        }
    }

    // # Attention

    pub mod index {
        //! The index of the tokens that a row attends to: a key for every block of four tokens, each row's
        //! scores of them, and the best blocks.

        use super::super::super::{Block, Chips, Pages};
        use crate::primitives::contract::LaneMode;
        use crate::primitives::contramap::SwitchConfig;
        use crate::primitives::order::Lanes as _;
        use crate::primitives::tag::Guard;
        use crate::tensor::dm;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::super::recurrent::Repeated;
        use super::On;
        use super::select::RankBits;
        use super::{
            Banked, Cell, Cluster, Dm, Every, Halves, InCell, IxDim, IxLane, Landing, Lone, Near,
            NearOf, OnChips, OnTokens, PagesAt, Pool, Quad, Rotated, ShareOf, Token, Vrf,
        };
        use crate::primitives::order::{Dense, Packets};
        use crate::primitives::reduce::{Along, Down};
        use crate::primitives::{
            Contract, Map, Reduce, Transport, contract, contramap, map, reduce,
        };

        /// The sum of four keys has the direction of their mean, and its epsilon grows by sixteen.
        const POOLED_EPSILON: f32 = 16e-6;

        /// The values that pass the first comparison of a pass.
        const HIT: Guard = Guard::set(0);

        /// [`Rope`](super::Rope) of each block's first position.
        pub type BlockRope = OnChips<f32, m![Pages, Halves, Token / 4, Rotated]>;

        /// What pools the keys of blocks from their tokens' at every read.
        pub struct Blocks<'a> {
            pub gain: &'a OnChips<f32, m![IxDim]>,
            pub rope: &'a BlockRope,
        }

        impl Blocks<'_> {
            /// The keys of page `at.1` of the request of each of the `live` rows of wave `at.0`.
            pub(super) fn page<R: AxisName, W: AxisName>(
                &self,
                device: &mut Device,
                index: (&Pool<IxDim>, usize),
                pages: &PagesAt<R, W>,
                at: (usize, usize),
                live: usize,
            ) -> Dm<R, bf16, m![{ Near<R> }, IxDim]> {
                let raw: Dm<R, bf16, m![Token % 4, { InCell<R> } / 4, IxDim]> =
                    Landing::recall::<R, W, IxDim, _>(device, index, pages, at, live);
                let gain = Landing::constant::<R, _>(device, self.gain);
                PageIndex::pool_page::<R>(device, raw, &gain, self.rope, at.1)
            }
        }

        axes![Few = 8];

        /// The index of the pages that a query keeps.
        pub(crate) struct PageIndex;

        impl PageIndex {
            /// The keys of the blocks of page `page`, whose tokens each slice holds: eight at a time, as
            /// many rotations as registers hold.
            pub(super) fn pool_page<R: AxisName>(
                device: &mut Device,
                raw: Dm<R, bf16, m![Token % 4, { InCell<R> } / 4, IxDim]>,
                gain: &Vrf<R, m![IxDim]>,
                rope: &BlockRope,
                page: usize,
            ) -> Dm<R, bf16, m![{ Near<R> }, IxDim]> {
                const { assert!(<NearOf<R> as AxisName>::SIZE.is_multiple_of(Few::SIZE)) };
                type Eights<R> = m![{ Near<R> } / 8];
                let raw: Dm<R, bf16, m![Quad, { Eights<R> }, Few, IxDim]> = view::relabel(raw);
                let rope = view::tile::<m![Pages], 1, m![1 # (Pages), Halves, Token / 4, Rotated], _>(
                    rope.view(),
                    page,
                );
                type Own<R> = m![Halves, { InCell<R> } / 4, Rotated];
                let rope: Dm<R, f32, m![Halves, { Eights<R> }, Few, Rotated]> =
                    Landing::by_token::<R, _, _, Own<R>, _>(device, rope);
                let mut keys: Dm<R, bf16, m![{ Eights<R> }, Few, IxDim]> = dm();
                for at in 0..const { <NearOf<R> as AxisName>::SIZE / Few::SIZE } {
                    let rope = view::tile::<
                        Eights<R>,
                        1,
                        m![Halves, 1 # ({ Eights<R> }), Few, Rotated],
                        _,
                    >(rope.view(), at);
                    let half = |device: &mut Device, half: usize| {
                        let own = view::tile::<
                            m![Halves],
                            1,
                            m![1 # Halves, 1 # ({ Eights<R> }), Few, Rotated],
                            _,
                        >(rope.clone(), half);
                        contramap::<Vrf<R, m![Few, Rotated]>, { Transport::Direct(Tu::Sub) }, (), _>(
                            device, own,
                        )
                    };
                    let turn = (half(device, 0), half(device, 1));
                    let own =
                        view::tile::<Eights<R>, 1, m![Quad, 1 # ({ Eights<R> }), Few, IxDim], _>(
                            raw.view(),
                            at,
                        );
                    let own = PageIndex::pool::<R, Few, _, _>(device, own, gain, &turn);
                    let place = view::tile::<Eights<R>, 1, m![1 #{!} ({ Eights<R> }), Few, IxDim], _>(
                        keys.view_mut(),
                        at,
                    );
                    contramap::<Dm<R, bf16, m![Few, IxDim]>, { Transport::Direct(Tu::Main) }, (), _>(
                        device,
                        (own.view(), place),
                    );
                }
                view::relabel(keys)
            }

            /// The key of each of `N` blocks: the normalized, rotated mean of its tokens' keys.
            fn pool<R: AxisName, N: AxisName, E: M + 'static, Raw: M>(
                device: &mut Device,
                raw: DmTensorView<'_, bf16, Chips, m![Cluster], OnTokens<R>, Raw>,
                gain: &Vrf<R, m![IxDim]>,
                turn: &(Vrf<R, E>, Vrf<R, E>),
            ) -> Dm<R, bf16, m![N, IxDim]> {
                type OverQuad<N> = Down<
                    Quad,
                    Packets<m![N, IxDim / 8, Quad], m![IxDim % 8]>,
                    m![N, IxDim / 8],
                    m![IxDim % 8],
                >;
                let sum = reduce(
                    device,
                    Reduce::<{ ReduceOp::Sum }, Dm<R, bf16, m![N, IxDim]>, OverQuad<N>>::on(
                        |x| x.fours(),
                        |sum| sum.eights(),
                    ),
                    raw,
                );
                Banked::turned::<R, N, IxDim, E>(device, &sum, gain, turn, POOLED_EPSILON)
            }

            /// Each block's score for a row: its positive products with the row's index queries, added.
            pub(super) fn scores<R: AxisName, Keys>(
                device: &mut Device,
                ask: &Dm<R, bf16, m![IxLane, IxDim]>,
                share: &OnChips<f32, m![IxLane]>,
                keys: Keys,
                pages: usize,
            ) -> Dm<R, f32, m![Pages, { Near<R> }]>
            where
                Keys: Fn(&mut Device, usize) -> Dm<R, bf16, m![{ Near<R> }, IxDim]>,
            {
                type ByBlock<R> = Repeated<
                    m![{ Near<R> }, IxDim / 16],
                    m![IxDim % 16],
                    m![{ Near<R> }, IxDim / 32],
                    m![IxDim % 32],
                    m![1],
                    Near<R>,
                    Near<R>,
                    m![IxLane],
                >;
                type Place<R> = m![Pages = 1 #{!} (Pages), { Near<R> }];
                let share = Landing::constant::<R, _>(device, share);
                let ask = Landing::hold_lanes::<R, IxLane, m![IxDim]>(device, ask);
                let mut scores: Dm<R, f32, m![Pages, { Near<R> }]> =
                    Landing::filled::<0, R, _>(device);
                for page in 0..pages {
                    let keys = keys(device, page);
                    let dots = contract(
                        device,
                        Contract::<
                            Dm<R, f32, m![{ Near<R> }, IxLane]>,
                            { Transport::Direct(Tu::Main) },
                            ByBlock<R>,
                        >::new(LaneMode::Interleaved),
                        (keys.view(), &ask, ()),
                    );
                    type OverLanes<R> = Along<IxLane, Packets<Near<R>, m![IxLane]>, Near<R>, Dense>;
                    reduce(
                        device,
                        Reduce::<{ ReduceOp::Sum }, Dm<R, f32, Place<R>>, OverLanes<R>>::on(
                            |x| x.select(HIT.into(), 0.0).fours().mul(&share),
                            |sum| sum.pad(),
                        )
                        .tagged([
                            Cmp::Less(0.0),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ]),
                        (
                            dots.view(),
                            view::tile::<m![Pages], 1, Place<R>, _>(scores.view_mut(), page),
                        ),
                    );
                }
                scores
            }

            /// One for each block among a row's best `KEPT` or not whole yet, else zero.
            ///
            /// APPROX: a key compares the upper sixteen bits of an FP32 score.
            pub(super) fn select<R: AxisName, const KEPT: usize>(
                device: &mut Device,
                scores: &Dm<R, f32, m![Pages, { Near<R> }]>,
                ids: &OnChips<i32, m![Pages, Token / 4]>,
                whole: &Vrf<R, Lone, i32>,
            ) -> Dm<R, f32, m![Pages, { Near<R> }]> {
                type Own<R> = m![Pages, { InCell<R> } / 4];
                let ids: Dm<R, i32, m![Pages, { Near<R> }]> =
                    Landing::by_token::<R, _, _, Own<R>, _>(device, ids.view());
                let keys = RankBits::order_key::<Block, _, _, _, _, _>(device, scores, &ids, whole);
                let own = view::relabel::<
                    DmTensorView<_, Chips, m![Cluster], OnTokens<R>, Own<R>>,
                    _,
                >(keys.view());
                type Shared<R> = Packets<
                    m![Pages, { InCell<R> } / 32, Token / ({ Cell<R> })],
                    m![Token % 32 / 4],
                    m![Token % 32 / 4],
                    m![Pages, { InCell<R> } / 32],
                    m![Token % 32 / 4],
                >;
                let route = SwitchConfig::Broadcast1 {
                    slice1: const { <ShareOf<R> as AxisName>::SIZE },
                    slice0: 1,
                };
                let all = contramap::<
                    On<Every<R>, i32, m![Pages, Token / 4]>,
                    { Transport::Switch(Tu::Main) },
                    Shared<R>,
                    _,
                >(&mut *device, (own, route));
                // Each slice holds every block now, so the slices are copies.
                let all: DmTensor<i32, Chips, m![Cluster], Every<R>, m![Block]> =
                    view::relabel(all);
                let all: Dm<R, i32, m![Block]> = view::relabel(all);
                let limit = RankBits::threshold_key::<KEPT, Block, _, _, _>(device, &all);
                let limit = contramap::<
                    Vrf<R, Lone, i32>,
                    { Transport::Direct(Tu::Sub) },
                    Packets<m![1], Lone>,
                    _,
                >(device, limit.view());
                // The score of a whole block is not negative, so only the others' keys are bare positions.
                type Blocks<R> = Packets<m![Pages, { Near<R> } / 8], m![{ Near<R> } % 8]>;
                map(
                    device,
                    Map::<Dm<R, f32, m![Pages, { Near<R> }]>, Blocks<R>>::tagged(
                        [
                            Cmp::Less(const { Block::SIZE as i32 }),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ],
                        |x| {
                            let dropped = x.select(HIT.into(), i32::MAX).sub(&limit).shr1(31);
                            dropped.from_fixed(31).fours().rsub(1.0f32).eights()
                        },
                    ),
                    keys.view(),
                )
            }
        }
    }

    pub mod loads {
        //! What the indexed attention moves: the tables and pages it loads, and the entries it stores.

        use super::super::super::Chips;
        use crate::tensor::dm;
        use crate::tensor::layout::Cells;
        use crate::tensor::view;

        use super::On;
        use super::{Cell, *};
        use crate::primitives::contramap::moves::{dma, set, wave_of};
        use crate::primitives::order::Packets;
        use crate::primitives::{Entry, Keyed, Prefix, Transport, contramap, flat_map};

        /// Tables landed for every slice, or for each its own.
        pub(crate) struct Landing;

        impl Landing {
            /// The offsets of wave `wave`, as a list without padding.
            pub(super) fn alike<X: M, W: AxisName, E: M + 'static>(
                table: &HbmTensor<i32, X, Pair<Symbol<W>, E>>,
                wave: usize,
            ) -> view::Alias<'_, HbmTensor<i32, X, E>> {
                view::alias_tile::<Symbol<W>, 1, E, E, _, _, _>(table, wave)
            }

            /// Each row's features on all of its slices.
            pub(super) fn every<R: AxisName, D: MaterializableScalar, Src: M, E: Cells>(
                device: &mut Device,
                rows: HbmTensorView<'_, D, Chips, Src>,
            ) -> Dm<R, D, E> {
                let rows: On<Every<R>, D, E> = dma(device, rows);
                view::relabel(rows)
            }

            /// The part of a table of tokens or blocks that each slice of every row holds.
            pub(super) fn by_token<
                R: AxisName,
                D: MaterializableScalar,
                Src: M,
                Own: Cells,
                E: Cells,
            >(
                device: &mut Device,
                table: HbmTensorView<'_, D, Chips, Src>,
            ) -> Dm<R, D, E> {
                let table: DmTensor<D, Chips, m![2], m![64 = (R), Token / ({ Cell<R> })], Own> =
                    dma(device, table);
                view::relabel(table)
            }

            pub(super) fn filled<const BITS: u32, R: AxisName, E: M>(
                device: &mut Device,
            ) -> Dm<R, f32, E> {
                let mut all: Dm<R, f32, E> = dm();
                set(
                    device,
                    crate::primitives::contramap::Fill::<BITS>,
                    all.view_mut(),
                );
                all
            }

            /// Part `at` of a slice's rows.
            pub(super) fn one<R: AxisName, P: AxisName, E: AxisName>(
                rows: &Dm<R, bf16, m![P, E]>,
                at: usize,
            ) -> DmTensorView<'_, bf16, Chips, m![Cluster], OnTokens<R>, m![P = 1, E]> {
                view::tile::<m![P], 1, m![P = 1 # P, E], _>(rows.view(), at).unpad()
            }

            /// A table that every slice holds, in registers.
            pub(super) fn constant<R: AxisName, E: Cells>(
                device: &mut Device,
                table: &OnChips<f32, E>,
            ) -> Vrf<R, E> {
                let table: DmTensor<f32, Chips, m![2], m![256], E> = dma(device, table);
                let table: Dm<R, f32, E> = view::relabel(table);
                contramap::<Vrf<R, E>, { Transport::Direct(Tu::Sub) }, (), _>(device, table.view())
            }

            /// A count of each row in the registers of all its slices.
            pub(super) fn lone<R: AxisName, W: AxisName>(
                device: &mut Device,
                count: &Count8<R, W>,
                wave: usize,
            ) -> Vrf<R, Lone, i32> {
                let count: Dm<R, i32, m![Eight]> =
                    Landing::every::<R, _, _, _>(device, wave_of(count, wave));
                let count: Dm<R, i32, Lone> = view::relabel(count);
                contramap::<
                    Vrf<R, Lone, i32>,
                    { Transport::Direct(Tu::Sub) },
                    Packets<m![1], Lone>,
                    _,
                >(device, count.view())
            }

            /// The rotation of each row's position.
            pub(super) fn turn_of<R: AxisName, W: AxisName>(
                device: &mut Device,
                rope: &Rope<R, W>,
                wave: usize,
            ) -> (Vrf<R, m![Rotated]>, Vrf<R, m![Rotated]>) {
                let rope: Dm<R, f32, m![Halves, Rotated]> =
                    Landing::every::<R, _, _, _>(device, wave_of(rope, wave));
                Landing::halves::<R, m![Rotated]>(device, &rope)
            }

            /// Both halves of a rotation in registers.
            pub(super) fn halves<R: AxisName, E: M>(
                device: &mut Device,
                rope: &Dm<R, f32, m![Halves, { E }]>,
            ) -> (Vrf<R, E>, Vrf<R, E>) {
                let mut half = |at: usize| {
                    let half = view::tile::<m![Halves], 1, m![Halves = 1 # Halves, { E }], _>(
                        rope.view(),
                        at,
                    );
                    contramap::<Vrf<R, E>, { Transport::Direct(Tu::Sub) }, (), _>(device, half)
                };
                (half(0), half(1))
            }

            /// The part of a page of each live row's request that a slice holds. Only those rows cost a
            /// load.
            pub(super) fn recall<R: AxisName, W: AxisName, F: AxisName, E: M>(
                device: &mut Device,
                (pool, first): (&Pool<F>, usize),
                pages: &PagesAt<R, W>,
                (wave, page): (usize, usize),
                live: usize,
            ) -> Dm<R, bf16, E> {
                type Row<R> = m![Cluster, R];
                let at = view::alias_tile::<m![W, Pages], 1, Row<R>, Row<R>, _, _, _>(
                    pages,
                    wave * Pages::SIZE + page,
                );
                let pages = Entry::from_pool(pool, first);
                flat_map::<Dm<R, bf16, E>, Keyed<m![1], m![Token, F]>, _>(
                    device,
                    (pages, &*at, Prefix::new(live)),
                )
            }

            /// Stores each row's rotated key, its value and its index key at their byte offsets, those of
            /// tokens and then those of the index.
            pub(super) fn keep<R: AxisName>(
                device: &mut Device,
                rest: &Dm<R, bf16, m![Part, Head]>,
                (gain, turn): (
                    &Vrf<R, m![Head]>,
                    &(Vrf<R, m![Rotated]>, Vrf<R, m![Rotated]>),
                ),
                (kept, first): (&mut Kept, usize),
                [token, index_token]: [&OnChips<i32, m![Cluster, R]>; 2],
            ) {
                let key = view::tile::<m![Part], 1, m![Part = 1 # Part, Head], _>(rest.view(), 0);
                let key = contramap::<Dm<R, bf16, m![Head]>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, key,
                );
                let key: Dm<R, bf16, m![One, Head]> = view::relabel(key);
                let key = Banked::turned::<R, One, Head, _>(device, &key, gain, turn, EPSILON);
                Landing::store::<R, Head>(device, key.view(), (&mut kept.keys, first), token);
                Landing::store::<R, Head>(
                    device,
                    Landing::one::<R, _, _>(rest, 1),
                    (&mut kept.values, first),
                    token,
                );
                let lanes = view::relabel::<
                    DmTensorView<_, Chips, m![Cluster], OnTokens<R>, m![IxPart, IxDim]>,
                    _,
                >(rest.view());
                let own = view::tile::<m![IxPart], 1, m![IxPart = 1 # IxPart, IxDim], _>(
                    lanes,
                    IxLane::SIZE,
                )
                .unpad::<m![IxPart = 1, IxDim]>();
                Landing::store::<R, IxDim>(device, own, (&mut kept.index, first), index_token);
            }

            /// Each row's index queries, normalized and rotated.
            pub(super) fn ask<R: AxisName>(
                device: &mut Device,
                rest: Dm<R, bf16, m![Part, Head]>,
                gain: &Vrf<R, m![IxDim]>,
                turn: &(Vrf<R, m![Rotated]>, Vrf<R, m![Rotated]>),
            ) -> Dm<R, bf16, m![IxLane, IxDim]> {
                let lanes: Dm<R, bf16, m![Halves, IxLane, IxDim]> = view::relabel(rest);
                let lanes = view::tile::<m![Halves], 1, m![Halves = 1 # Halves, IxLane, IxDim], _>(
                    lanes.view(),
                    0,
                );
                let ask = contramap::<
                    Dm<R, bf16, m![IxLane, IxDim]>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, lanes);
                Banked::turned::<R, IxLane, IxDim, _>(device, &ask, gain, turn, EPSILON)
            }

            /// Stores one entry of each row, which all of its slices hold, at its byte offset.
            fn store<R: AxisName, E: AxisName>(
                device: &mut Device,
                rows: DmTensorView<'_, bf16, Chips, m![Cluster], OnTokens<R>, impl Cells>,
                (pool, first): (&mut Pool<E>, usize),
                at: &OnChips<i32, m![Cluster, R]>,
            ) {
                let rows = view::relabel::<
                    DmTensorView<_, Chips, m![Cluster], m![R, 1 # ({ Share<R> })], m![E]>,
                    _,
                >(rows);
                let pages = Entry::from_pool_mut(pool, first);
                flat_map::<PageOf<E>, Keyed<m![Token], m![E]>, _>(device, (pages, at, rows));
            }

            /// Queries in contraction registers, one a lane.
            pub(super) fn hold_lanes<R: AxisName, H: AxisName, E: M>(
                device: &mut Device,
                rows: &Dm<R, bf16, m![H, { E }]>,
            ) -> Trf<R, m![H], E> {
                contramap::<Trf<R, m![H], E>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    rows.view(),
                )
            }
        }
    }

    pub mod prompt {
        //! More rows than a cluster runs at once: waves that take one token of as many requests, and passes
        //! over the tokens of one request.
        //!
        //! A pass of a prompt is 128 rows. Every row's token is stored before any row attends, so the
        //! request is read once and stays for all passes: sixteen slices hold its tokens and serve four
        //! rows, and each row's mask hides the tokens after it.

        use super::super::super::{Chips, Pages};
        use crate::primitives::contramap::SwitchConfig;
        use crate::tensor::dm;
        use crate::tensor::hbm;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::On;
        use super::index::PageIndex;
        use super::{
            At, Banked, Banks, BlockRope, Blocks, Cluster, Dm, EPSILON, Every, Gains, Head, InCell,
            IxDim, Kept, Landing, Live, Near, OnChips, OnTokens, Part, Projected, QHead,
            QsaAttention, Rotated, Row, Seen, Token, Trf, Vrf,
        };
        use crate::primitives::contramap::moves::{dma, fill, put, wave_of};
        use crate::primitives::order::Packets;
        use crate::primitives::{Transport, contramap};

        axes![R16 = 16, R64 = 64, Four = 4, Half = 2];

        /// The heads of every row of `W` passes, or waves.
        pub type Heads<R, W> = OnChips<bf16, m![W, Cluster, R, QHead, Head]>;

        /// A layer's range of the pools, from page `first`, the pages of a prompt's request in it, and
        /// where each row's own token lies.
        pub struct PromptBanks<'a, W: AxisName> {
            pub kept: &'a mut Kept,
            pub first: usize,
            pub pages: &'a OnChips<i32, m![Pages]>,
            pub token: &'a At<R64, W>,
            pub index_token: &'a At<R64, W>,
        }

        /// The gains of the queries and keys, and of the index's keys, and each block's rotation.
        pub struct PromptGains<'a> {
            pub rows: Gains<'a>,
            pub index_key: &'a OnChips<f32, m![IxDim]>,
            pub rope: &'a BlockRope,
        }

        impl<R: AxisName, const KEPT: usize> QsaAttention<R, KEPT> {
            /// [`decode`](Self::decode) of every live row, a wave at a time; the others that it returns are
            /// undefined.
            pub fn decode_waves<W: AxisName>(
                device: &mut Device,
                rows: &Projected<'_, R, W>,
                gains: &Gains<'_>,
                banks: &mut Banks<'_, R, W>,
                blocks: &Blocks<'_>,
                (seen, live): (&Seen<'_, R, W>, Live),
            ) -> Heads<R, W> {
                let mut out: Heads<R, W> = hbm();
                for wave in 0..live.rows.div_ceil(const { 2 * R::SIZE }) {
                    let here = Live {
                        rows: (live.rows - wave * const { 2 * R::SIZE }).min(const { 2 * R::SIZE }),
                        pages: live.pages,
                    };
                    let heads =
                        Self::decode(device, rows, gains, banks, blocks, (seen, wave, here));
                    let place = view::tile::<m![W], 1, m![W = 1 #{!} W, Cluster, R, QHead, Head], _>(
                        out.view_mut(),
                        wave,
                    );
                    put(device, heads.view(), place);
                }
                out
            }
        }

        impl<const KEPT: usize> QsaAttention<R64, KEPT> {
            /// Attends the live rows, consecutive tokens of one request, to those that it has kept;
            /// the other rows that it returns are undefined.
            pub fn prefill<W: AxisName>(
                device: &mut Device,
                rows: &Projected<'_, R64, W>,
                gains: &PromptGains<'_>,
                banks: &mut PromptBanks<'_, W>,
                (seen, live): (&Seen<'_, R64, W>, Live),
            ) -> Heads<R64, W> {
                let passes = live.rows.div_ceil(const { 2 * R64::SIZE });
                let pages = live.pages;
                // # The rows' own tokens
                let gain = Landing::constant::<R64, _>(device, gains.rows.key);
                for pass in 0..passes {
                    let turn = Landing::turn_of::<R64, W>(device, seen.rope, pass);
                    let rest: Dm<R64, bf16, m![Part, Head]> =
                        Landing::every::<R64, _, _, _>(device, wave_of(rows.rest, pass));
                    let own = [banks.token, banks.index_token].map(|at| Landing::alike(at, pass));
                    Landing::keep::<R64>(
                        device,
                        &rest,
                        (&gain, &turn),
                        (banks.kept, banks.first),
                        own.each_ref().map(|at| &**at),
                    );
                }
                drop(gain);

                // # The request, once for every pass
                type Of<E> = m![Pages, { E }];
                type OfPage<E> = m![Pages = 1 #{!} (Pages), { E }];
                type Quarters = m![Token % 64, Head];
                type Tokens = DmTensor<bf16, Chips, m![2], m![16, Token / 64], Of<Quarters>>;
                let mut pooled: OnChips<bf16, Of<m![Token / 4, IxDim]>> = hbm();
                let (mut keys, mut values): (Tokens, Tokens) = (dm(), dm());
                let gain = Landing::constant::<Row, _>(device, gains.index_key);
                for page in 0..pages {
                    let at = banks.pages.view();
                    let at = view::tile::<m![Pages], 1, m![Pages = 1 # (Pages)], _>(at, page);
                    let at = banks.first
                        + contramap::<i32, { Transport::Tdma }, (), _>(device, at) as usize;
                    type Raw = m![Token % 4, { InCell<Row> } / 4, IxDim];
                    let raw: DmTensor<bf16, Chips, m![2], m![8, Token / 32], Raw> =
                        dma(device, &banks.kept.index[at]);
                    let raw: Dm<Row, bf16, Raw> = view::relabel(raw);
                    let own = PageIndex::pool_page::<Row>(device, raw, &gain, gains.rope, page);
                    let own = view::relabel::<
                        DmTensorView<
                            _,
                            Chips,
                            m![1 # 2],
                            m![1 # 8, Token / 32],
                            m![Token % 32 / 4, IxDim],
                        >,
                        _,
                    >(own.view());
                    let place = pooled.view_mut();
                    let place =
                        view::tile::<m![Pages], 1, OfPage<m![Token / 4, IxDim]>, _>(place, page);
                    put(device, own, place);
                    let place =
                        view::tile::<m![Pages], 1, OfPage<Quarters>, _>(keys.view_mut(), page);
                    fill(device, banks.kept.keys[at].view(), place);
                    let place =
                        view::tile::<m![Pages], 1, OfPage<Quarters>, _>(values.view_mut(), page);
                    fill(device, banks.kept.values[at].view(), place);
                }
                drop(gain);
                type Held = Dm<R16, bf16, Of<m![{ InCell<R16> }, Head]>>;
                let (keys, values): (Held, Held) = (view::relabel(keys), view::relabel(values));

                // # The passes
                let query_gain = Landing::constant::<R64, _>(device, gains.rows.query);
                let ask_gain = Landing::constant::<R64, _>(device, gains.rows.index_query);
                let mut out: Heads<R64, W> = hbm();
                for pass in 0..passes {
                    let turn = Landing::turn_of::<R64, W>(device, seen.rope, pass);
                    let kept = if pages * (const { Token::SIZE / 4 }) > KEPT {
                        let rest = Landing::every::<R64, _, _, _>(device, wave_of(rows.rest, pass));
                        let ask = Landing::ask::<R64>(device, rest, &ask_gain, &turn);
                        // The blocks land a page at a time: the tokens leave no room for all of them.
                        let keys = |device: &mut Device, page: usize| {
                            type Blocks = m![{ InCell<R64> } / 4, IxDim];
                            let own = view::tile::<
                                m![Pages],
                                1,
                                m![Pages = 1 # (Pages), Token / 4, IxDim],
                                _,
                            >(pooled.view(), page);
                            Landing::by_token::<R64, _, _, Blocks, m![{ Near<R64> }, IxDim]>(
                                device, own,
                            )
                        };
                        let scores =
                            PageIndex::scores::<R64, _>(device, &ask, seen.share, keys, pages);
                        let whole = Landing::lone::<R64, W>(device, seen.blocks, pass);
                        PageIndex::select::<R64, KEPT>(device, &scores, seen.block_ids, &whole)
                    } else {
                        Landing::filled::<{ 1.0_f32.to_bits() }, R64, _>(device)
                    };
                    let query = BankedPrompt::queries::<W>(
                        device,
                        rows.queries,
                        (&query_gain, &turn),
                        pass,
                    );
                    let tokens = Landing::lone::<R64, W>(device, seen.tokens, pass);
                    type OneSum<E> = Dm<R16, f32, m![Four, { E }]>;
                    let (sums, totals) = if pages == 1 {
                        let mut sums: OneSum<m![QHead, Head]> = dm();
                        let mut totals: OneSum<m![QHead]> = dm();
                        let mask = Banked::mask::<R64>(device, seen.positions, (&tokens, &kept), 0);
                        let mask = BankedPrompt::by_quads(device, mask);
                        Banked::attend::<R16, Four, _, _, _>(
                            device,
                            &query,
                            (
                                BankedPrompt::held_page::<R16, m![{ InCell<R16> }, Head]>(&keys, 0),
                                BankedPrompt::held_page::<R16, m![{ InCell<R16> }, Head]>(
                                    &values, 0,
                                ),
                            ),
                            &mask,
                            (sums.view_mut(), totals.view_mut()),
                        );
                        (sums, totals)
                    } else {
                        type Sums<E> = Dm<R16, f32, Of<m![Four, { E }]>>;
                        let mut sums: Sums<m![QHead, Head]> = Landing::filled::<0, R16, _>(device);
                        let mut totals: Sums<m![QHead]> = Landing::filled::<0, R16, _>(device);
                        for page in 0..pages {
                            let mask =
                                Banked::mask::<R64>(device, seen.positions, (&tokens, &kept), page);
                            let mask = BankedPrompt::by_quads(device, mask);
                            Banked::attend::<R16, Four, _, _, _>(
                                device,
                                &query,
                                (
                                    BankedPrompt::held_page::<R16, m![{ InCell<R16> }, Head]>(
                                        &keys, page,
                                    ),
                                    BankedPrompt::held_page::<R16, m![{ InCell<R16> }, Head]>(
                                        &values, page,
                                    ),
                                ),
                                &mask,
                                (
                                    view::tile::<m![Pages], 1, OfPage<m![Four, QHead, Head]>, _>(
                                        sums.view_mut(),
                                        page,
                                    ),
                                    view::tile::<m![Pages], 1, OfPage<m![Four, QHead]>, _>(
                                        totals.view_mut(),
                                        page,
                                    ),
                                ),
                            );
                        }
                        (
                            Banked::over_pages::<R16, m![Four, QHead, Head]>(device, &sums),
                            Banked::over_pages::<R16, m![Four, QHead]>(device, &totals),
                        )
                    };
                    let gates = view::relabel::<
                        HbmTensorView<_, Chips, m![W = 1 # W, Cluster, R16, Four, QHead, Head]>,
                        _,
                    >(wave_of(rows.gates, pass));
                    let heads = Banked::gate_means::<R16, Four, _>(device, &sums, &totals, gates);
                    let place = view::relabel::<
                        HbmTensorViewMut<_, Chips, m![W, Cluster, R16, Four, QHead, Head]>,
                        _,
                    >(out.view_mut());
                    let place = view::tile::<
                        m![W],
                        1,
                        m![W = 1 #{!} W, Cluster, R16, Four, QHead, Head],
                        _,
                    >(place, pass);
                    put(device, heads.view(), place);
                }
                out
            }
        }

        /// A prompt chunk over the pages that an index keeps.
        struct BankedPrompt;

        impl BankedPrompt {
            /// Page `page` of what a slice holds of all.
            #[allow(clippy::type_complexity)]
            fn held_page<R: AxisName, E: M>(
                held: &Dm<R, bf16, m![Pages, { E }]>,
                page: usize,
            ) -> DmTensorView<
                '_,
                bf16,
                Chips,
                m![Cluster],
                OnTokens<R>,
                m![Pages = 1 # (Pages), { E }],
            > {
                view::tile::<m![Pages], 1, m![Pages = 1 # (Pages), { E }], _>(held.view(), page)
            }

            /// Normalized, rotated queries of a pass in the registers of all sixteen slices of each four
            /// rows: a slice turns two heads of one row, and the switch gives them to the others.
            #[allow(clippy::type_complexity)]
            fn queries<W: AxisName>(
                device: &mut Device,
                rows: &Heads<R64, W>,
                (gain, turn): (
                    &Vrf<R64, m![Head]>,
                    &(Vrf<R64, m![Rotated]>, Vrf<R64, m![Rotated]>),
                ),
                pass: usize,
            ) -> Trf<R16, m![QHead], m![Four, Head]> {
                type Pairs = On<m![R64, QHead / 2], bf16, m![QHead % 2, Head]>;
                let rows: Pairs = dma(device, wave_of(rows, pass));
                let rows: Dm<R64, bf16, m![Half, Head]> = view::relabel(rows);
                let rows = Banked::turned::<R64, Half, Head, _>(device, &rows, gain, turn, EPSILON);
                // As above; a row is its four and its place there.
                let rows: On<m![R16, Four, QHead / 2], bf16, m![QHead % 2, Head]> =
                    view::relabel(rows);
                type Shared = Packets<
                    m![QHead % 2, Head / 16, Four, QHead / 2],
                    m![Head % 16],
                    m![Head % 16],
                    m![QHead % 2, Head / 16],
                    m![Head % 16],
                >;
                let route = SwitchConfig::Broadcast1 {
                    slice1: 16,
                    slice0: 1,
                };
                let all = contramap::<
                    On<Every<R16>, bf16, m![QHead, Four, Head]>,
                    { Transport::Switch(Tu::Sub) },
                    Shared,
                    _,
                >(&mut *device, (rows.view(), route));
                let all: Dm<R16, bf16, m![QHead, Four, Head]> = view::relabel(all);
                Landing::hold_lanes::<R16, QHead, m![Four, Head]>(device, &all)
            }

            /// What each row sees, on the slices that hold the tokens.
            fn by_quads(
                device: &mut Device,
                mask: Dm<R64, f32, InCell<R64>>,
            ) -> Vrf<R16, m![Four, { InCell<R16> }]> {
                type OfQuad = Dm<R16, f32, m![Four, { InCell<R16> }]>;
                // A row is its four and its place there.
                let mask: On<m![R16, Four, Token / 256], f32, m![Token % 256]> =
                    view::relabel(mask);
                let mask = contramap::<OfQuad, { Transport::Tdma }, (), _>(device, mask.view());
                contramap::<
                    Vrf<R16, m![Four, { InCell<R16> }]>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, mask.view())
            }
        }
    }

    pub mod select {
        //! The scores of a list at or above its `K`-th largest, found on the device.

        use crate::primitives::order::Lanes as _;
        use crate::primitives::tag;
        use crate::tensor::dm;
        use crate::tensor::prelude::*;
        use crate::tensor::scalar::Float;

        use super::super::super::moe::plan::{Alone, Dm, Eights, HIT, Held, MISS, One};
        use crate::primitives::contramap::moves::set_word;
        use crate::primitives::reduce::Along;
        use crate::primitives::{Map, Reduce, Transport, contramap, map, reduce};

        /// Scores as integers that rank as they do.
        pub(crate) struct RankBits;

        impl RankBits {
            /// Keys that order `scores` as they rank, the earlier of equal ones first; a score whose
            /// position is `live` or later comes last. A key packs the upper 16 bits of an FP32 score above
            /// the position.
            pub(super) fn order_key<Cand: AxisName, In: Float, X: M, C: M, R: M, E: M>(
                device: &mut Device,
                scores: &Dm<In, X, C, R, E>,
                positions: &Dm<i32, X, C, R, E>,
                live: &Held<X, C, R>,
            ) -> Dm<i32, X, C, R, E> {
                const { assert!(Cand::SIZE >= 8 && Cand::SIZE <= 1024) };
                let rank = map(
                    device,
                    Map::<VrfTensor<i32, X, C, R, E>, Eights<E>>::words(|x| {
                        x.rsub(const { Cand::SIZE as i32 - 1 })
                    }),
                    positions.view(),
                );
                let valid = map(
                    device,
                    Map::<VrfTensor<i32, X, C, R, E>, Eights<E>>::words(|x| x.sub(live).sar(31)),
                    positions.view(),
                );
                let ordered = map(
                    device,
                    Map::<Dm<i32, X, C, R, E>, Eights<E>>::tagged(
                        tag::only(Cmp::Less(0.0f32)),
                        |x| {
                            x.bits()
                                .xor(tag::imm(HIT, -(1 << 16)))
                                .or(tag::imm(MISS, i32::MIN))
                                .shr1(16)
                                .shl1(const { RankBits::rank_bits(Cand::SIZE) })
                        },
                    ),
                    scores.view(),
                );
                map(
                    device,
                    Map::<Dm<i32, X, C, R, E>, Eights<E>>::words(|x| x.and(&valid).plus(&rank)),
                    ordered.view(),
                )
            }

            /// The `K`-th largest of a slice's [`order_key`]s, found one bit a pass.
            pub(super) fn threshold_key<const K: usize, Cand: AxisName, X: M, C: M, R: M>(
                device: &mut Device,
                keys: &Dm<i32, X, C, R, m![Cand]>,
            ) -> One<X, C, R> {
                const { assert!(K >= 1 && K <= Cand::SIZE && Cand::SIZE.is_multiple_of(8)) };
                let top = const { 1i32 << (15 + RankBits::rank_bits(Cand::SIZE)) };
                let mut start: One<X, C, R> = dm();
                set_word(device, top, start.view_mut());
                let mut bound =
                    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device,
                        start.view(),
                    );
                // Unsigned: a signed division checks for overflow, which no device function can.
                let mut step = top as usize;
                #[unroll]
                for _ in 0..const { 16 + RankBits::rank_bits(Cand::SIZE) as usize } {
                    // Minus the number of keys below the bound.
                    let below = reduce(
                        device,
                        Reduce::<
                            { ReduceOp::Sum },
                            One<X, C, R>,
                            Along<Cand, Eights<m![Cand]>, m![1]>,
                        >::words(
                            |x| x.sub_sat(&bound).sar(31).fours(), |sum| sum.pad()
                        ),
                        keys.view(),
                    );
                    let half = (step / 2) as i32;
                    bound = map(
                        device,
                        Map::<Held<X, C, R>, Alone<m![1]>>::tagged(
                            tag::only(Cmp::Less(const { K as i32 - Cand::SIZE as i32 })),
                            |x| {
                                x.and(0)
                                    .or(tag::two_imm((HIT, half - step as i32), (MISS, half)))
                                    .plus(&bound)
                            },
                        ),
                        below.view(),
                    );
                    step /= 2;
                }
                map(
                    device,
                    Map::<One<X, C, R>, Alone<m![1]>>::words(|x| x.and(0).plus(&bound)),
                    start.view(),
                )
            }

            /// Bits of a key that hold a position.
            const fn rank_bits(positions: usize) -> i32 {
                (positions - 1).ilog2() as i32 + 1
            }
        }
    }
}

pub mod lots {
    //! A prompt's rows in chunks of 256: eight lots of 32 rows are solved side by side, then each lot
    //! reads the state once and writes it once.

    use crate::primitives::contract::LaneMode;
    use crate::primitives::contramap::SwitchConfig;
    use crate::primitives::order::Lanes as _;
    use crate::tensor::dm;
    use crate::tensor::hbm;
    use crate::tensor::layout::Cells;
    use crate::tensor::view;
    use core::marker::PhantomData;

    use crate::tensor::prelude::*;

    use super::super::arithmetic::Pointwise;
    use super::super::axis::AxisSum;
    use super::super::causal::Causal;
    use super::super::moments::Moments;
    use super::super::recurrent::block::{ByColumns, ByRows};
    use super::super::recurrent::map::{
        Cl, Dk, Dv, Exchange, Filters, Part, Past, ROOT, Spread, StateRow, Tap,
    };
    use super::super::recurrent::memory;
    use super::super::recurrent::memory::Heads;
    use super::super::recurrent::wy::{BlockSolve, Col, Lot8, R8, StateBurst, T4, U};
    use super::super::recurrent::{GatedDelta, Reads, StateBlock, Writes};
    use super::super::transpose::Transpose;
    use super::super::weighted::WeightedSum;
    use crate::functional::normalization::EPSILON;
    use crate::primitives::contramap::moves::{dma, fill, hold, put, set};
    use crate::primitives::order::{Packets, Turned};
    use crate::primitives::{Contract, Keyed, Map, Transport, contract, contramap, flat_map, map};

    pub use super::super::recurrent::wy::T;

    axes![
        Lots = 32,
        Seat = 1152,
        Kind = 2,
        Ext11 = 11,
        Block = 144,
        Copies = 32,
        Mask5 = 5
    ];

    /// Queries, keys and values of every row, behind the blocks that end with the history.
    pub type RowTable<X, K> = HbmTensor<bf16, X, m![Seat, Part, K, Dk]>;

    /// Blocks of eight rows ahead of the first chunk in a [`RowTable`], and those of a chunk.
    const AHEAD: usize = 16;
    const BLOCKS: usize = 32;

    /// Slices for the value heads of a key head: a cluster has room for eight value heads.
    #[derive(Clone, Debug)]
    pub struct RoomOf<K>(PhantomData<fn() -> K>);

    impl<K: AxisName> AxisName for RoomOf<K> {
        const NAME: Ident = Ident::new("RoomOf");
        const SIZE: usize = 16 / K::SIZE;
    }

    pub type Room<K> = Symbol<RoomOf<K>>;
    type Dm<D, X, K, S, E> = DmTensor<D, X, Cl<K>, S, E>;
    type Vrf<X, K, S, E> = VrfTensor<f32, X, Cl<K>, S, E>;

    /// A value head's slices, under each the lots' blocks of eight rows.
    pub type Lead<K, R> = m![K % (K / 2), R # ({ Room<K> })];
    pub type BlockSl<K, R> = m![{ Lead<K, R> }, Lot8, T / 8];
    /// The same slices before queries and keys are copied to the value heads.
    type PartSl<K> = m![K % (K / 2), { Room<K> }, Lot8, T / 8];

    /// The state: sixteen value columns and eight keys a slice.
    type LoopSl<K, R> = m![{ Lead<K, R> }, Dv / 16, Dk / 8 % 4];
    type LoopRows = m![Dk / 32, Dv % 16];
    pub type State<D, X, K, R> = Dm<D, X, K, LoopSl<K, R>, m![{ LoopRows }, Dk % 8]>;
    /// As the state moves by DMA, one exchange away from [`State`].
    type Moved<X, K, R> =
        Dm<bf16, X, K, m![{ Lead<K, R> }, Dv / 8, Dk / 64], m![Dk / 32 % 2, Dv % 8, Dk % 32]>;

    /// What the lots take. Kind 0 updates the state, and kind 1 reads it.
    pub type Queries<X, K, R> = Dm<
        bf16,
        X,
        K,
        m![{ Lead<K, R> }, Dk / 32 % 2, T / 8, Dk / 8 % 4],
        m![Kind, Lot8, Dk / 64, T % 8, Dk % 8],
    >;
    pub type Keys<X, K, R> = Dm<
        bf16,
        X,
        K,
        m![{ Lead<K, R> }, Dk / 16 % 4, T / 4 % 2, T / 8],
        m![Lot8, Dk / 64, Dk / 8 % 2, Dk % 8, T % 4],
    >;
    type ReadSl<K, R> = m![{ Lead<K, R> }, Dv / 16, T / 8];
    pub type Read<X, K, R> = Dm<bf16, X, K, ReadSl<K, R>, m![Kind, Lot8, Dv % 16, T % 8]>;
    pub type Decays<X, K, R> = Dm<f32, X, K, LoopSl<K, R>, m![Lot8, 1 # 8]>;

    /// Eight rows of a lot.
    pub type Rows8<X, K, R, E> = Dm<bf16, X, K, BlockSl<K, R>, m![T % 8, { E }]>;

    type InTable<K> = m![Block, R8, Part, K, Dk];
    type InChunk<E> = m![Block = 32 # Block, { E }];

    /// Squares of a lot's rows for the solve: minus the strictly lower one, the lower one, rows 1, 2
    /// and 3 of each block of four, the lower-left quarters of blocks of 8, 16 and 32, the identity,
    /// and zeros.
    pub type Masks<X> = HbmTensor<bf16, X, m![Mask5, Kind, T, U]>;

    type OnBlocks<D, X, K, R, E> = Dm<D, X, K, BlockSl<K, R>, E>;
    type BlockVrf<X, K, R, E> = Vrf<X, K, BlockSl<K, R>, E>;
    type BlockTrf<X, K, R, L, E> = TrfTensor<bf16, X, Cl<K>, BlockSl<K, R>, L, E>;
    type Square<X, K, R> = OnBlocks<bf16, X, K, R, m![T % 8, U]>;
    type SquareVrf<X, K, R> = BlockVrf<X, K, R, m![T % 8, U]>;
    /// A square as the right operand of a product, whose rows the slices of a lot share out.
    type RightSl<K, R> = m![{ Lead<K, R> }, Lot8, Col / 8];
    type Right<X, K, R> = Dm<bf16, X, K, RightSl<K, R>, m![Col % 8, U]>;
    type RowValues<X, K, R> = OnBlocks<f32, X, K, R, m![T % 8]>;
    type RowVrf<X, K, R> = BlockVrf<X, K, R, m![T % 8]>;
    /// All of a lot's values on each of its slices.
    type Every<X, K, R, E> = Dm<f32, X, K, m![{ Lead<K, R> }, Lot8, T4], E>;
    /// Features `D` as columns, whose blocks of 32 the slices of a lot share out.
    type ColumnSl<K, R, D> = m![{ Lead<K, R> }, Lot8, D / 32];
    type ColumnsOf<X, K, R, D, Row> = Dm<bf16, X, K, ColumnSl<K, R, D>, m![D % 32, Row]>;
    type InMasks = m![Mask5, Kind, T % 8, U];

    /// Copies every slice's pieces to the slices along `Moved`, on their way to registers.
    type Copied<Outer, Moved, Kept, Flit> =
        Packets<m![{ Outer }, { Moved }], Flit, Kept, Outer, Kept>;
    /// The rows of a right operand reach every slice of their lot.
    const SHARED: SwitchConfig = SwitchConfig::Broadcast1 {
        slice1: 4,
        slice0: 1,
    };

    /// Decays summed over the rows of a lot.
    struct Decayed<X: M, K: AxisName, R: AxisName> {
        /// Of a whole lot, for every slice of the state.
        lots: Decays<X, K, R>,
        /// From each row to the lot's end.
        tail: RowValues<X, K, R>,
        /// From the lot's start to each row.
        grown: RowValues<X, K, R>,
        /// Between every two rows, for keys and for queries.
        between: OnBlocks<f32, X, K, R, m![Kind, T % 8, U]>,
    }

    /// The rows of a prompt.
    pub struct Inputs<'a, X: M, K: AxisName, R: AxisName> {
        pub gate: &'a HbmTensor<bf16, X, m![Lots, T, K, R, Dv]>,
        /// Write strengths and logarithms of decays, zero past the live rows.
        pub beta: &'a HbmTensor<bf16, X, m![Lots, T, K, R]>,
        pub decay: &'a HbmTensor<f32, X, m![Lots, T, K, R]>,
        /// Byte offsets of the last three live rows in the table.
        pub last: &'a HbmTensor<i32, X, m![Past]>,
        pub masks: &'a Masks<X>,
    }

    /// A prompt chunk in lots of rows.
    pub struct PromptLots;

    impl PromptLots {
        /// The unit queries and keys of a chunk's rows, on every value head that takes them.
        fn units<X: M + 'static, K: AxisName, R: AxisName>(
            device: &mut Device,
            table: &RowTable<X, K>,
            filters: &Filters<X, K>,
            chunk: usize,
        ) -> (Rows8<X, K, R, m![Dk]>, Rows8<X, K, R, m![Dk]>) {
            type Sl<K> = m![K % (K / 2), { Room<K> }, Block = 32];
            let table = view::relabel::<HbmTensorView<_, X, InTable<K>>, _>(table.view());
            let first = AHEAD + BLOCKS * chunk;
            type OfParts<K> = m![K % (K / 2), { Room<K> }, Copies];
            let mut window: Dm<bf16, X, K, Sl<K>, m![Ext11, Dk]> = dm();
            let mut taps: Dm<bf16, X, K, OfParts<K>, m![Tap, Dk]> = dm();
            // One part at a time: a transfer cannot name two of five.
            #[unroll]
            for part in 0..2 {
                let before = view::tile::<m![Part], 1, InChunk<m![R8 = 3 # R8, 1 # Part, K, Dk]>, _>(
                    view::tile::<m![R8], 3, InChunk<m![R8 = 3 # R8, Part, K, Dk]>, _>(
                        view::tile::<m![Block], 32, InChunk<m![R8, Part, K, Dk]>, _>(
                            table.clone(),
                            first - 1,
                        ),
                        5,
                    ),
                    part,
                );
                let before = view::relabel::<
                    HbmTensorView<_, X, InChunk<m![Past # R8, 1 # Part, K, Dk]>>,
                    _,
                >(before);
                let own = view::tile::<m![Part], 1, InChunk<m![R8, 1 # Part, K, Dk]>, _>(
                    view::tile::<m![Block], 32, InChunk<m![R8, Part, K, Dk]>, _>(
                        table.clone(),
                        first,
                    ),
                    part,
                );
                type One<K> = m![K % (K / 2), 1 #{!} ({ Room<K> }), Block = 32];
                let place = view::relabel::<
                    DmTensorViewMut<_, X, Cl<K>, One<K>, m![Past #{!} Ext11, Dk]>,
                    _,
                >(view::tile::<
                    m![Ext11],
                    3,
                    m![Ext11 = 3 #{!} Ext11, Dk],
                    _,
                >(
                    window
                        .view_mut()
                        .slice_tile::<m![{ Room<K> }], 1, One<K>>(part),
                    0,
                ));
                fill(device, before, place);
                let place = view::relabel::<
                    DmTensorViewMut<_, X, Cl<K>, One<K>, m![R8 #{!} Ext11, Dk]>,
                    _,
                >(view::tile::<
                    m![Ext11],
                    8,
                    m![Ext11 = 8 #{!} Ext11, Dk],
                    _,
                >(
                    window
                        .view_mut()
                        .slice_tile::<m![{ Room<K> }], 1, One<K>>(part),
                    3,
                ));
                fill(device, own, place);
                type OneTaps<K> = m![K % (K / 2), 1 #{!} ({ Room<K> }), Copies];
                fill(
                    device,
                    view::tile::<m![Part], 1, m![1 # Part, Tap, K, Dk], _>(filters.view(), part),
                    taps.view_mut()
                        .slice_tile::<m![{ Room<K> }], 1, OneTaps<K>>(part),
                );
            }
            let window: Dm<bf16, X, K, PartSl<K>, m![Ext11, Dk]> = view::relabel(window);
            let taps: Dm<bf16, X, K, PartSl<K>, m![Tap, Dk]> = view::relabel(taps);
            let rows = PromptLots::convolve::<X, K, PartSl<K>, m![Dk]>(device, &window, &taps);
            drop((window, taps));
            let rows = BlockSolve::unit_qk(device, &rows);
            let rows: Dm<bf16, X, K, BlockSl<K, R>, m![{ Room<K> }, T % 8, Dk]> =
                Spread::<m![T % 8, Dk / 16], m![{ Room<K> }], m![Dk % 16], m![Dk % 16], 32>::run(
                    device, &rows,
                );
            let half = |device: &mut Device, at: usize| -> Rows8<X, K, R, m![Dk]> {
                let half = view::tile::<m![{ Room<K> }], 1, m![1 # ({ Room<K> }), T % 8, Dk], _>(
                    rows.view(),
                    at,
                );
                hold(device, half)
            };
            (half(device, 0), half(device, 1))
        }

        /// The convolved values of a chunk's rows.
        fn values<X: M + 'static, K: AxisName, R: AxisName>(
            device: &mut Device,
            table: &RowTable<X, K>,
            taps: &Dm<bf16, X, K, BlockSl<K, R>, m![Tap, Dv]>,
            chunk: usize,
        ) -> Rows8<X, K, R, m![Dv]> {
            type Sl<K, R> = m![{ Lead<K, R> }, Block = 32];
            let table = view::relabel::<HbmTensorView<_, X, InTable<K>>, _>(table.view());
            let first = AHEAD + BLOCKS * chunk;
            let before = view::tile::<m![R8], 3, InChunk<m![R8 = 3 # R8, Part, K, Dk]>, _>(
                view::tile::<m![Block], 32, InChunk<m![R8, Part, K, Dk]>, _>(
                    table.clone(),
                    first - 1,
                ),
                5,
            );
            let before =
                view::tile_as::<InChunk<m![Past # R8]>, m![Part], 3, Heads<K>, m![K, R, Dv], _>(
                    before, 2,
                );
            let own = view::tile_as::<InChunk<m![R8]>, m![Part], 3, Heads<K>, m![K, R, Dv], _>(
                view::tile::<m![Block], 32, InChunk<m![R8, Part, K, Dk]>, _>(table, first),
                2,
            );
            let mut window: Dm<bf16, X, K, Sl<K, R>, m![Ext11, Dv]> = dm();
            PromptLots::lay::<X, K, Sl<K, R>, m![Dv], _, _>(device, before, own, &mut window);
            let window: Dm<bf16, X, K, BlockSl<K, R>, m![Ext11, Dv]> = view::relabel(window);
            PromptLots::convolve::<X, K, BlockSl<K, R>, m![Dv]>(device, &window, taps)
        }

        /// The rows of every block behind the three ahead of it.
        fn lay<X: M, K: AxisName, S: Cells, Chan: Cells, A: M, B: M>(
            device: &mut Device,
            before: HbmTensorView<'_, bf16, X, A>,
            own: HbmTensorView<'_, bf16, X, B>,
            window: &mut Dm<bf16, X, K, S, m![Ext11, { Chan }]>,
        ) {
            let place =
                view::relabel::<DmTensorViewMut<_, X, Cl<K>, S, m![Past #{!} Ext11, { Chan }]>, _>(
                    view::tile::<m![Ext11], 3, m![Ext11 = 3 #{!} Ext11, { Chan }], _>(
                        window.view_mut(),
                        0,
                    ),
                );
            fill(device, before, place);
            let place =
                view::relabel::<DmTensorViewMut<_, X, Cl<K>, S, m![R8 #{!} Ext11, { Chan }]>, _>(
                    view::tile::<m![Ext11], 8, m![Ext11 = 8 #{!} Ext11, { Chan }], _>(
                        window.view_mut(),
                        3,
                    ),
                );
            fill(device, own, place);
        }

        fn convolve<
            X: M + 'static,
            K: AxisName,
            S: M + 'static + Cells,
            Chan: M + 'static + Cells,
        >(
            device: &mut Device,
            window: &Dm<bf16, X, K, S, m![Ext11, { Chan }]>,
            taps: &Dm<bf16, X, K, S, m![Tap, { Chan }]>,
        ) -> Dm<bf16, X, K, S, m![T % 8, { Chan }]> {
            let tap = |device: &mut Device, at: usize| -> Vrf<X, K, S, Chan> {
                let tap = view::tile::<m![Tap], 1, m![1 # Tap, { Chan }], _>(taps.view(), at)
                    .unpad::<Chan>();
                hold(device, tap)
            };
            let taps = [
                tap(device, 0),
                tap(device, 1),
                tap(device, 2),
                tap(device, 3),
            ];
            let rows = Causal::convolve_run::<Tap, Ext11, R8, Chan, _, _, _, 8>(
                device,
                window,
                [&taps[0], &taps[1], &taps[2], &taps[3]],
            );
            let rows: Dm<bf16, X, K, S, m![R8, { Chan }]> = Pointwise::silu(device, &rows);
            view::relabel(rows)
        }

        /// The request's state on the slices of the loop.
        fn land_state<X: M + 'static, K: AxisName, R: AxisName>(
            device: &mut Device,
            state: &HbmTensor<bf16, X, StateRow<K, R>>,
        ) -> State<f32, X, K, R> {
            let moved: Moved<X, K, R> = dma(device, state);
            let state: State<bf16, X, K, R> = Exchange::<
                m![Dk / 32 % 2, Dv % 8],
                m![Dv / 8 % 2, Dk / 64],
                m![Dk / 8 % 4],
                m![Dk % 8],
                m![Dk % 8 # 16],
                1,
            >::run(device, &moved);
            Pointwise::cast::<_, f32, _, _, _, _>(device, &state)
        }

        fn store_state<X: M + 'static, K: AxisName, R: AxisName>(
            device: &mut Device,
            state: &State<f32, X, K, R>,
            place: HbmTensorViewMut<'_, bf16, X, StateRow<K, R>>,
        ) {
            let state: State<bf16, X, K, R> = Pointwise::cast::<_, bf16, _, _, _, _>(device, state);
            let moved: Moved<X, K, R> = Exchange::<
                m![Dk / 32 % 2, Dv % 8],
                m![Dk / 8 % 4],
                m![Dv / 8 % 2, Dk / 64],
                m![Dk % 8],
                m![Dk % 8 # 16],
                1,
            >::run(device, &state);
            // In the bank's order first: HBM takes it in long runs.
            let stored: StateBurst<X, K, R> = dma(device, &moved);
            put(device, stored.view(), place);
        }

        /// Every lot in turn: its rows read the state, `bias` added, and what kind 0 read moves the
        /// state on.
        fn turn_lots<X: M + 'static, K: AxisName, R: AxisName>(
            device: &mut Device,
            mut state: State<f32, X, K, R>,
            (queries, bias): (&Queries<X, K, R>, &Read<X, K, R>),
            (keys, decays): (&Keys<X, K, R>, &Decays<X, K, R>),
            live: usize,
        ) -> (Read<X, K, R>, State<f32, X, K, R>) {
            type Near = m![Dv % 16 / 8];
            type OfRead<Lot> = m![Kind, { Lot }, Dv % 16, T % 8];
            type Asked = ReadsOf;
            type Handed = Writes<Dv, Dk, T, Near, m![Dk / 64, Dk / 8 % 2], m![Dk / 16 % 4]>;
            type ReadsOf = Reads<Dv, Dk, T, m![Kind], Near, m![Dk / 64], m![Dk / 32 % 2, T / 8]>;
            let mut read = Read::<X, K, R>::new();
            // Rows of lots that do not run read nothing: a pass behind this one still takes them.
            set(
                device,
                crate::primitives::contramap::Fill::<0>,
                read.view_mut(),
            );
            for lot in 0..live {
                StateBlock::state_read::<
                    false,
                    _,
                    bf16,
                    _,
                    _,
                    Lead<K, R>,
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
                    OfRead<m![1 #{!} Lot8]>,
                    _,
                    _,
                >(
                    device,
                    Asked::default(),
                    state.view(),
                    view::tile::<m![Lot8], 1, m![Kind, 1 # Lot8, Dk / 64, T % 8, Dk % 8], _>(
                        queries.view(),
                        lot,
                    ),
                    view::tile::<m![Lot8], 1, OfRead<m![1 # Lot8]>, _>(bias.view(), lot),
                    view::tile::<m![Lot8], 1, OfRead<m![1 #{!} Lot8]>, _>(read.view_mut(), lot),
                );
                let decay: Vrf<X, K, LoopSl<K, R>, m![1 # 8]> = hold(
                    device,
                    view::tile::<m![Lot8], 1, m![1 # Lot8, 1 # 8], _>(decays.view(), lot),
                );
                state = StateBlock::state_write::<
                    _,
                    _,
                    _,
                    Lead<K, R>,
                    m![Dv / 16],
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    LoopRows,
                    _,
                    _,
                    _,
                    _,
                >(
                    device,
                    Handed::default(),
                    state.view(),
                    &decay,
                    view::tile::<m![Lot8], 1, m![1 # Lot8, Dk / 64, Dk / 8 % 2, Dk % 8, T % 4], _>(
                        keys.view(),
                        lot,
                    ),
                    view::tile::<m![Lot8], 1, m![1 # Kind, 1 # Lot8, Dv % 16, T % 8], _>(
                        view::tile::<m![Kind], 1, m![1 # Kind, Lot8, Dv % 16, T % 8], _>(
                            read.view(),
                            0,
                        ),
                        lot,
                    ),
                );
            }
            (read, state)
        }

        fn mask<X: M, K: AxisName, R: AxisName>(
            device: &mut Device,
            masks: &OnBlocks<bf16, X, K, R, InMasks>,
            at: usize,
        ) -> SquareVrf<X, K, R> {
            let mask = view::tile::<m![Kind], 1, m![1 # Mask5, 1 # Kind, T % 8, U], _>(
                view::tile::<m![Mask5], 1, m![1 # Mask5, Kind, T % 8, U], _>(masks.view(), at / 2),
                at % 2,
            );
            hold(device, mask)
        }

        /// A square as the left and as the right operand of a product.
        fn operands<X: M + 'static, K: AxisName, R: AxisName>(
            device: &mut Device,
            square: Square<X, K, R>,
        ) -> (BlockTrf<X, K, R, m![T % 8], m![Col]>, Right<X, K, R>) {
            let rows = view::relabel::<DmTensorView<_, X, Cl<K>, BlockSl<K, R>, m![T % 8, Col]>, _>(
                square.view(),
            );
            (hold(device, rows), view::relabel(square))
        }

        /// The inverse of `1 - lower` for a strictly lower `lower`: rows inside blocks of four, then
        /// blocks of 8, 16 and 32.
        fn solve<X: M + 'static, K: AxisName, R: AxisName>(
            device: &mut Device,
            lower: Square<X, K, R>,
            masks: &OnBlocks<bf16, X, K, R, InMasks>,
        ) -> Square<X, K, R> {
            type Walk = ByRows<m![1], m![Col % 8], m![Col / 8], m![U], m![T % 8]>;
            let (first, eye) = (
                PromptLots::mask(device, masks, 2),
                PromptLots::mask(device, masks, 8),
            );
            let mut inverse: Square<X, K, R> = map(
                device,
                Map::<Square<X, K, R>, Packets<m![T % 8, U / 8], m![U % 8]>>::on(|x| {
                    x.fours().mul(&first).add(&eye).eights()
                }),
                lower.view(),
            );
            drop((first, eye));
            let (rows, lower) = PromptLots::operands(device, lower);
            #[unroll]
            for step in 3..5 {
                let mask = PromptLots::mask(device, masks, step);
                let term: SquareVrf<X, K, R> = hold(device, &inverse);
                let right: Right<X, K, R> = view::relabel(inverse);
                inverse = contract(
                    device,
                    Contract::<Square<X, K, R>, { Transport::Switch(Tu::Main) }, Walk>::then(
                        LaneMode::Sequential,
                        |sums| sums.plain().fours().mul(&mask).add(&term).eights(),
                    ),
                    ((right.view(), SHARED), &rows, ()),
                );
            }
            drop(rows);
            #[unroll]
            for step in 5..8 {
                let mask = PromptLots::mask(device, masks, step);
                let term: SquareVrf<X, K, R> = hold(device, &inverse);
                let (rows, right) = PromptLots::operands(device, inverse);
                let corner = contract(
                    device,
                    Contract::<Square<X, K, R>, { Transport::Switch(Tu::Main) }, Walk>::then(
                        LaneMode::Sequential,
                        |sums| sums.plain().fours().mul(&mask).eights(),
                    ),
                    ((lower.view(), SHARED), &rows, ()),
                );
                drop((rows, mask));
                let (corner, _) = PromptLots::operands(device, corner);
                inverse = contract(
                    device,
                    Contract::<Square<X, K, R>, { Transport::Switch(Tu::Main) }, Walk>::then(
                        LaneMode::Sequential,
                        |sums| sums.plain().fours().add(&term).eights(),
                    ),
                    ((right.view(), SHARED), &corner, ()),
                );
            }
            inverse
        }

        /// Rows as columns, on the slices that hold those columns.
        fn columns<X: M + 'static, K: AxisName, R: AxisName, D: AxisName>(
            device: &mut Device,
            rows: &Rows8<X, K, R, m![D]>,
        ) -> ColumnsOf<X, K, R, D, T> {
            let turned: Dm<bf16, X, K, ColumnSl<K, R, D>, Pair<m![T], m![D % 32]>> = Exchange::<
                m![T % 8, D % 32 / 16],
                m![T / 8],
                m![D / 32],
                m![D % 16],
                m![D % 16],
                1,
            >::run(
                device, rows
            );
            let turned = Transpose::transpose2d(device, &turned);
            view::relabel(turned)
        }

        fn sum_decays<X: M + 'static, K: AxisName, R: AxisName>(
            device: &mut Device,
            decay: Every<X, K, R, m![T]>,
            masks: &OnBlocks<bf16, X, K, R, InMasks>,
        ) -> Decayed<X, K, R> {
            let total = AxisSum::within_row::<{ ReduceOp::Sum }, T, _, _, _, _>(device, &decay);
            let every: Every<X, K, R, m![U]> = view::relabel(decay);
            let every: OnBlocks<f32, X, K, R, m![{ m![1] }, U]> = view::relabel(every);
            let lower = PromptLots::mask(device, masks, 1);
            let sums =
                WeightedSum::sum_within::<m![1], m![T % 8], U, _, _, _>(device, &every, &lower);
            let sums: RowValues<X, K, R> = view::relabel(sums);
            drop(every);
            let every: Every<X, K, R, m![T]> =
                Spread::<m![1], m![T / 8], m![T % 8], m![T % 8], 1>::run(device, &sums);
            let every: Every<X, K, R, m![U]> = view::relabel(every);
            let every: OnBlocks<f32, X, K, R, m![U]> = view::relabel(every);
            let factor: Every<X, K, R, m![1 # 8]> = Pointwise::exp(device, &total);
            let factor: Dm<f32, X, K, m![{ Lead<K, R> }, Lot8, Dk / 8 % 4], m![1 # 8]> =
                view::relabel(factor);
            let lots = dma(device, &factor);
            drop(factor);

            let total: OnBlocks<f32, X, K, R, m![1 # 8]> = view::relabel(total);
            let end: BlockVrf<X, K, R, m![1 # 8]> = hold(device, &total);
            let tail = map(
                device,
                Map::<RowValues<X, K, R>, Packets<m![1], m![T % 8]>>::on(|sum| {
                    sum.fours().rsub(&end).exp().eights()
                }),
                sums.view(),
            );
            drop((total, end));
            let grown = Pointwise::exp(device, &sums);
            let at: RowVrf<X, K, R> = hold(device, &sums);
            let signs: BlockVrf<X, K, R, m![Kind, T % 8, U]> = hold(
                device,
                view::tile::<m![Mask5], 1, m![1 # Mask5, Kind, T % 8, U], _>(masks.view(), 0),
            );
            // The rows behind each one stay finite under `lower`.
            let between = map(
                device,
                Map::<
                    OnBlocks<f32, X, K, R, m![Kind, T % 8, U]>,
                    Packets<m![Kind, T % 8, U / 8], m![U % 8]>,
                >::on(|every| {
                    let gap = every.fours().rsub(&at).mul(&lower);
                    gap.exp().mul1(&signs).eights()
                }),
                every.view(),
            );
            Decayed {
                lots,
                tail,
                grown,
                between,
            }
        }

        /// The gated values of `lots` lots of rows of the request whose entries `seat` names. With
        /// `SILU` a gate is `silu`, else `sigmoid`.
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub fn prompt<const SILU: bool, X: M + 'static, K: AxisName, R: AxisName>(
            device: &mut Device,
            mut table: RowTable<X, K>,
            inputs: &Inputs<'_, X, K, R>,
            filters: &Filters<X, K>,
            gain: &HbmTensor<bf16, X, m![Dv]>,
            seat: &mut memory::Seat<'_, X, K, R>,
            lots: usize,
        ) -> HbmTensor<bf16, X, m![Lots, T, K, R, Dv]> {
            {
                let place =
                    view::relabel::<HbmTensorViewMut<_, X, InTable<K>>, _>(table.view_mut());
                let place = view::tile::<m![R8], 3, m![1 #{!} Block, R8 = 3 #{!} R8, Part, K, Dk], _>(
                    view::tile::<m![Block], 1, m![1 #{!} Block, R8, Part, K, Dk], _>(
                        place,
                        const { AHEAD - 1 },
                    ),
                    5,
                );
                let place = view::relabel::<
                    HbmTensorViewMut<_, X, m![1 #{!} Block, Past #{!} R8, Part, K, Dk]>,
                    _,
                >(place);
                put(device, seat.rows(), place);
            }
            let masks: OnBlocks<bf16, X, K, R, InMasks> = {
                type Seed = m![16, T % 8 / 2, T / 8];
                let seed: DmTensor<bf16, X, m![2], Seed, m![Mask5, Kind, T % 2, U]> =
                    dma(device, inputs.masks);
                let masks: DmTensor<bf16, X, m![2], m![64, T / 8], InMasks> =
                    Spread::<
                        m![Mask5, Kind, T % 2, U / 16],
                        m![T % 8 / 2],
                        m![U % 16],
                        m![U % 16],
                        4,
                    >::run(device, &seed);
                view::relabel(masks)
            };
            let gain: DmTensor<bf16, X, m![2], m![256], m![Dv]> = dma(device, gain);
            let gain: OnBlocks<bf16, X, K, R, m![Dv]> = view::relabel(gain);
            let taps = PromptLots::value_taps::<X, K, R>(device, filters);
            let mut state = PromptLots::land_state(device, seat.state());
            let mut out = hbm::<bf16, X, m![Lots, T, K, R, Dv]>();
            for chunk in 0..lots.div_ceil(const { Lot8::SIZE }) {
                type OfChunk<E> = m![Lots / 8 = 1 # 4, Lots % 8, { E }];
                let (beta, decay, gate) = (
                    view::relabel::<HbmTensorView<_, X, m![1 # 4, Lot8, T, K, R]>, _>(
                        view::tile::<m![Lots / 8], 1, OfChunk<m![T, K, R]>, _>(
                            inputs.beta.view(),
                            chunk,
                        ),
                    ),
                    view::relabel::<HbmTensorView<_, X, m![1 # 4, Lot8, T, K, R]>, _>(
                        view::tile::<m![Lots / 8], 1, OfChunk<m![T, K, R]>, _>(
                            inputs.decay.view(),
                            chunk,
                        ),
                    ),
                    view::relabel::<HbmTensorView<_, X, m![1 # 4, Lot8, T, K, R, Dv]>, _>(
                        view::tile::<m![Lots / 8], 1, OfChunk<m![T, K, R, Dv]>, _>(
                            inputs.gate.view(),
                            chunk,
                        ),
                    ),
                );
                let (q, k) = PromptLots::units::<X, K, R>(device, &table, filters, chunk);
                let (every_beta, decay): (Every<X, K, R, m![T]>, Every<X, K, R, m![T]>) =
                    BlockSolve::prep_ba::<X, K, R, Lot8, m![{ Lead<K, R> }, Lot8, T4]>(
                        device,
                        beta,
                        decay,
                        None::<HbmTensorView<'_, f32, X, m![T]>>,
                    );
                let beta: RowValues<X, K, R> = dma(
                    device,
                    every_beta
                        .view()
                        .slice_tile::<m![T4], 1, m![{ Lead<K, R> }, Lot8, 1 # T4]>(0),
                );
                let decayed = PromptLots::sum_decays(device, decay, &masks);
                let beta_at: RowVrf<X, K, R> = hold(device, &beta);
                let grown_at: RowVrf<X, K, R> = hold(device, &decayed.grown);

                // # What the lots take, in the orders that move in runs of 64 bytes and up
                type QueryE = m![Dk / 32, Dk / 8 % 4, T % 8, Dk % 8];
                type QueryPlace = m![1 #{!} Kind, Lot8, Dk / 64, T % 8, Dk % 8];
                let mut queries = Queries::<X, K, R>::new();
                let reads = map(
                    device,
                    Map::<
                        OnBlocks<bf16, X, K, R, QueryE>,
                        Packets<
                            m![Dk / 32, Dk / 8 % 4, T % 8, Dk % 8 / 4],
                            m![Dk % 4 # 8],
                            m![Dk % 4],
                        >,
                    >::on(|x| {
                        x.first().mul(&grown_at).mul1(const { ROOT }).pad()
                    }),
                    q.view(),
                );
                fill(
                    device,
                    reads.view(),
                    view::tile::<m![Kind], 1, QueryPlace, _>(queries.view_mut(), 1),
                );
                drop(reads);
                let key_columns = PromptLots::columns::<X, K, R, Dk>(device, &k);
                type Tail<X, K, R> = Vrf<X, K, ColumnSl<K, R, Dk>, m![T]>;
                let tail = contramap::<
                    Tail<X, K, R>,
                    { Transport::Switch(Tu::Sub) },
                    Copied<m![1], m![T / 8], m![T % 8], m![T % 8]>,
                    _,
                >(device, (decayed.tail.view(), SHARED));
                type KeyE = m![Dk / 16 % 2, Dk / 8 % 2, T / 4 % 2, T / 8, Dk % 8, T % 4];
                let keys = map(
                    device,
                    Map::<
                        Dm<bf16, X, K, ColumnSl<K, R, Dk>, KeyE>,
                        Packets<
                            m![Dk / 16 % 2, Dk / 8 % 2, T / 4 % 2, T / 8, Dk % 8],
                            m![T % 4 # 8],
                            m![T % 4],
                        >,
                    >::on(|x| x.first().mul(&tail).pad()),
                    key_columns.view(),
                );
                drop(tail);
                let keys: Keys<X, K, R> = dma(device, &keys);

                // # Decayed products of queries and of keys with every key
                type KeyWalk = ByRows<m![1], m![Dk % 32], m![Dk / 32], m![U], m![T % 8]>;
                let key_columns: ColumnsOf<X, K, R, Dk, U> = view::relabel(key_columns);
                let kind = |device: &mut Device, at: usize| -> SquareVrf<X, K, R> {
                    hold(
                        device,
                        view::tile::<m![Kind], 1, m![1 # Kind, T % 8, U], _>(
                            decayed.between.view(),
                            at,
                        ),
                    )
                };
                let between = kind(device, 1);
                let rows: BlockTrf<X, K, R, m![T % 8], m![Dk]> = hold(device, &q);
                drop(q);
                let own = contract(
                    device,
                    Contract::<Square<X, K, R>, { Transport::Switch(Tu::Main) }, KeyWalk>::then(
                        LaneMode::Sequential,
                        |sums| {
                            sums.plain()
                                .fours()
                                .mul(&between)
                                .mul1(const { ROOT })
                                .eights()
                        },
                    ),
                    ((key_columns.view(), SHARED), &rows, ()),
                );
                drop((rows, between));
                let between = kind(device, 0);
                let rows: BlockTrf<X, K, R, m![T % 8], m![Dk]> = hold(device, &k);
                let coupling = contract(
                    device,
                    Contract::<Square<X, K, R>, { Transport::Switch(Tu::Main) }, KeyWalk>::then(
                        LaneMode::Sequential,
                        |sums| sums.plain().fours().mul(&beta_at).mul1(&between).eights(),
                    ),
                    ((key_columns.view(), SHARED), &rows, ()),
                );
                drop((rows, between, key_columns));
                let scaled = map(
                    device,
                    Map::<
                        Rows8<X, K, R, m![Dk]>,
                        Packets<m![T % 8, Dk / 4], m![Dk % 4 # 8], m![Dk % 4]>,
                    >::on(|x| x.first().mul(&beta_at).mul1(&grown_at).pad()),
                    k.view(),
                );
                drop((k, beta_at, grown_at));
                let inverse = PromptLots::solve(device, coupling, &masks);
                let inverse: OnBlocks<bf16, X, K, R, m![T % 8, Col]> = view::relabel(inverse);
                let rows: BlockTrf<X, K, R, m![T % 8], m![Col]> = hold(device, &inverse);
                let inverse: Square<X, K, R> = view::relabel(inverse);
                let scaled: Dm<bf16, X, K, RightSl<K, R>, m![Col % 8, Dk]> = view::relabel(scaled);
                type UpdateWalk =
                    ByRows<m![Dk / 32], m![Col % 8], m![Col / 8], m![Dk % 32], m![T % 8]>;
                let updates = contract(
                    device,
                    Contract::<
                        OnBlocks<bf16, X, K, R, QueryE>,
                        { Transport::Switch(Tu::Main) },
                        UpdateWalk,
                    >::then(LaneMode::Sequential, |sums| {
                        sums.plain().fours().mul(-1.0).eights()
                    }),
                    ((scaled.view(), SHARED), &rows, ()),
                );
                drop((rows, scaled));
                fill(
                    device,
                    updates.view(),
                    view::tile::<m![Kind], 1, QueryPlace, _>(queries.view_mut(), 0),
                );
                drop(updates);

                // # The values' part of the updates
                let values = PromptLots::values::<X, K, R>(device, &table, &taps, chunk);
                let value_columns = PromptLots::columns::<X, K, R, Dv>(device, &values);
                drop(values);
                let strength: Dm<f32, X, K, ColumnSl<K, R, Dv>, m![T]> = view::relabel(every_beta);
                let strength: Vrf<X, K, ColumnSl<K, R, Dv>, m![T]> = hold(device, &strength);
                let scaled: ColumnsOf<X, K, R, Dv, T> =
                    Pointwise::mul(device, (&value_columns, &strength));
                drop((value_columns, strength));
                let scaled: ColumnsOf<X, K, R, Dv, U> = view::relabel(scaled);
                type Scaled<X, K, R> =
                    BlockTrf<X, K, R, m![Dv % 8], m![Dv % 32 / 8, U / 16, Dv / 32, U % 16]>;
                let scaled = contramap::<
                    Scaled<X, K, R>,
                    { Transport::Switch(Tu::Sub) },
                    Copied<m![Dv % 8, Dv % 32 / 8, U / 16], m![Dv / 32], m![U % 16], m![U % 16]>,
                    _,
                >(device, (scaled.view(), SHARED));
                let solved = contract(
                    device,
                    Contract::<
                        OnBlocks<bf16, X, K, R, m![Dv, T % 8]>,
                        { Transport::Direct(Tu::Main) },
                        ByColumns<m![Dv / 8], m![T % 8], m![U], m![Dv % 8]>,
                    >::then(LaneMode::Sequential, |sums| sums.plain()),
                    (inverse.view(), &scaled, ()),
                );
                drop((inverse, scaled));
                let mut bias = Read::<X, K, R>::new();
                set(
                    device,
                    crate::primitives::contramap::Fill::<0>,
                    bias.view_mut(),
                );
                fill(
                    device,
                    solved.view(),
                    view::tile::<m![Kind], 1, m![1 #{!} Kind, Lot8, Dv % 16, T % 8], _>(
                        bias.view_mut(),
                        0,
                    ),
                );
                drop(solved);

                let live = (lots - 8 * chunk).min(const { Lot8::SIZE });
                let read;
                (read, state) = PromptLots::turn_lots(
                    device,
                    state,
                    (&queries, &bias),
                    (&keys, &decayed.lots),
                    live,
                );
                drop((queries, bias, keys, decayed));

                // # What each row reads, of its own lot too, normalized and gated
                let read: OnBlocks<bf16, X, K, R, m![Kind, Dv, T % 8]> = dma(device, &read);
                let gate: Rows8<X, K, R, m![Dv]> = dma(device, gate);
                let updates = view::tile::<m![Kind], 1, m![1 # Kind, Dv, T % 8], _>(read.view(), 0);
                let updates = view::relabel::<
                    DmTensorView<
                        _,
                        X,
                        Cl<K>,
                        m![{ Lead<K, R> }, Lot8, U / 8],
                        m![1 # Kind, Dv, U % 8],
                    >,
                    _,
                >(updates);
                type Updates<X, K, R> =
                    BlockTrf<X, K, R, m![Dv % 8], m![Dv / 8, U / 8, U % 8 # 16]>;
                let updates = contramap::<
                    Updates<X, K, R>,
                    { Transport::Switch(Tu::Sub) },
                    Copied<m![Dv % 8, Dv / 8], m![U / 8], m![U % 8], m![U % 8 # 16]>,
                    _,
                >(device, (updates, SHARED));
                let before: BlockVrf<X, K, R, m![Dv, T % 8]> = hold(
                    device,
                    view::tile::<m![Kind], 1, m![1 # Kind, Dv, T % 8], _>(read.view(), 1),
                );
                drop(read);
                type Together = Turned<m![Dv / 8, Dv % 8 / 4, T % 8], m![Dv % 4]>;
                let values = contract(
                    device,
                    Contract::<
                        Rows8<X, K, R, m![Dv]>,
                        { Transport::Direct(Tu::Main) },
                        ByColumns<m![Dv / 8], m![T % 8], m![U], m![Dv % 8], Together>,
                    >::then(LaneMode::Sequential, |sums| {
                        sums.plain().fours().add(&before).eights()
                    }),
                    (own.view(), &updates, ()),
                );
                drop((own, updates, before));
                let squares: OnBlocks<f32, X, K, R, m![T % 8, 1 # 8]> =
                    Moments::square_run(device, &values);
                let inverse: BlockVrf<X, K, R, m![T % 8, 1 # 8]> =
                    Moments::inv_loaded::<m![Dv], EPSILON, _, _, _, _>(device, &squares);
                let held: BlockVrf<X, K, R, m![Dv]> = hold(device, &gain);
                let gated: Rows8<X, K, R, m![Dv]> =
                    GatedDelta::gated_norm::<SILU, _, _, _, _, _, _, _, _, _>(
                        device, &values, &gate, &inverse, &held,
                    );
                let place = view::tile::<
                    m![Lots / 8],
                    1,
                    m![Lots / 8 = 1 #{!} 4, Lots % 8, T, K, R, Dv],
                    _,
                >(out.view_mut(), chunk);
                let place = view::relabel::<
                    HbmTensorViewMut<_, X, m![1 #{!} 4, Lot8, T, K, R, Dv]>,
                    _,
                >(place);
                put(device, gated.view(), place);
            }
            PromptLots::store_state(device, &state, seat.state_mut());
            type Last<X, K> = Dm<bf16, X, K, m![Part # 8, 1 # 32], m![Past, K % (K / 2), Dk]>;
            let last = flat_map::<Last<X, K>, Keyed<m![Seat], m![Part, K, Dk]>, _>(
                device,
                (&table, inputs.last),
            );
            put(device, last.view(), seat.rows_mut());
            out
        }

        /// The taps of the value heads, on every slice of theirs.
        fn value_taps<X: M + 'static, K: AxisName, R: AxisName>(
            device: &mut Device,
            filters: &Filters<X, K>,
        ) -> Dm<bf16, X, K, BlockSl<K, R>, m![Tap, Dv]> {
            let mut parts = hbm::<bf16, X, m![Tap, Part = 3, K, Dk]>();
            put(
                device,
                view::tile::<m![Part], 3, m![Part = 3 # Part, Tap, K, Dk], _>(filters.view(), 2),
                parts.view_mut(),
            );
            let heads = view::tile_as::<m![Tap], m![Part = 3], 3, Heads<K>, m![K, R, Dv], _>(
                parts.view(),
                0,
            );
            let taps: Dm<bf16, X, K, m![{ Lead<K, R> }, Copies], m![Tap, Dv]> = dma(device, heads);
            view::relabel(taps)
        }
    }
}

pub mod gates {
    //! How strongly one row writes the states of its value heads, and how fast they decay.

    use crate::primitives::contract::LaneMode;
    use crate::primitives::order::Lanes as _;
    use crate::tensor::prelude::*;
    use crate::tensor::view;

    use super::super::recurrent::DecayRates;
    use super::super::recurrent::Repeated;
    use super::super::recurrent::strengths::{Gates, Kind};
    use super::super::{Chips, Hidden};
    use super::passes::Grouped;
    use crate::primitives::contramap::moves::{dma, hold};
    use crate::primitives::order::Packets;
    use crate::primitives::{Contract, Map, Transport, contract, contramap, map};

    axes![Sums = 256, Eight = 8, Sixteen = 16];

    /// A pass of `B` rows, a sixteenth of them on the first slice of each group.
    type OfPass<D, B, E> =
        DmTensor<D, Chips, m![1 # 2], m![B / (B / 16), 1 # 16], m![B % (B / 16), { E }]>;

    /// The first projections of a [`Sums`] weight, on every group of slices.
    pub(crate) type GateWeight = DmTensor<
        bf16,
        Chips,
        m![2],
        m![16, Hidden / (Hidden / 16)],
        m![Gates, Hidden % (Hidden / 16)],
    >;

    /// The gates of rows as the recurrence reads them.
    pub(crate) struct GateRows;

    impl GateRows {
        /// Lands the projections of [`strengths`].
        pub(crate) fn land_gates(
            device: &mut Device,
            weight: &HbmTensor<bf16, Chips, m![Sums, Hidden]>,
        ) -> GateWeight {
            let live = view::tile::<m![Sums / 32], 1, m![1 # (Sums / 32), Sums % 32, Hidden], _>(
                weight.view(),
                0,
            );
            dma(
                device,
                view::relabel::<HbmTensorView<_, Chips, m![1 # (Sums / 32), Gates, Hidden]>, _>(
                    live,
                ),
            )
        }

        /// The write strengths and the logarithms of the decays of a pass of rows, of the value heads
        /// that come first of sixteen: times one for each live row and zero for the others.
        #[allow(clippy::type_complexity)]
        pub(crate) fn strengths<B: AxisName, E: M>(
            device: &mut Device,
            rows: &Grouped<Hidden, B>,
            weight: &GateWeight,
            rates: &HbmTensor<f32, Chips, m![Kind, Gates / 2]>,
            live: HbmTensorView<'_, f32, Chips, E>,
        ) -> (
            OfPass<bf16, B, m![Gates / 2]>,
            OfPass<f32, B, m![Gates / 2]>,
        ) {
            type Ins = m![Hidden % (Hidden / 16)];
            type Near<B> = m![B % (B / 16)];
            type Each<B> = Packets<m![{ Near<B> }, Gates / 2 / 8], m![Gates / 2 % 8]>;
            type ByRow<B> = Repeated<
                m![{ Near<B> }, { Ins } / 16],
                m![{ Ins } % 16],
                m![{ Near<B> }, { Ins } / 32, Gates / 8],
                m![{ Ins } % 32],
                m![1],
                m![{ Near<B> }, Gates / 8],
                m![{ Near<B> }, Gates / 8],
                m![Gates % 8],
            >;
            let weight: TrfTensor<
                bf16,
                Chips,
                m![2],
                m![B / (B / 16), Hidden / (Hidden / 16)],
                m![Gates % 8],
                m![Gates / 8, { Ins }],
            > = {
                let weight = view::relabel::<
                    DmTensorView<
                        _,
                        Chips,
                        m![2],
                        m![B / (B / 16), Hidden / (Hidden / 16)],
                        m![Gates, { Ins }],
                    >,
                    _,
                >(weight.view());
                hold(device, weight)
            };
            let sums = contract(
                device,
                Contract::<
                    DmTensor<bf16, Chips, m![2], m![B / (B / 16), 1 # 16], m![{ Near<B> }, Gates]>,
                    { Transport::Direct(Tu::Main) },
                    ByRow<B>,
                >::then(LaneMode::Interleaved, |x| {
                    x.reduce_slices::<{ ReduceOp::Sum }, _, m![{ Near<B> }, Gates / 8]>()
                }),
                (rows.view(), &weight, ()),
            );
            drop(weight);
            let sums = view::relabel::<
                DmTensorView<
                    _,
                    Chips,
                    m![1 # 2],
                    m![B / (B / 16), 1 # 16],
                    m![{ Near<B> }, Kind, Sixteen],
                >,
                _,
            >(sums.view());
            // The decays' projections come first, then the strengths'.
            let part = |device: &mut Device, at: usize| -> OfPass<bf16, B, m![Gates / 2]> {
                let part = view::tile::<m![Kind], 1, m![{ Near<B> }, 1 # Kind, Sixteen], _>(
                    sums.clone(),
                    at,
                );
                dma(
                    device,
                    view::relabel::<
                        DmTensorView<
                            _,
                            Chips,
                            m![1 # 2],
                            m![B / (B / 16), 1 # 16],
                            m![{ Near<B> }, 1 # Kind, Gates / 2],
                        >,
                        _,
                    >(part),
                )
            };
            let (a, b) = (part(device, 0), part(device, 1));
            let rate = |device: &mut Device, at: usize| {
                let rate = view::tile::<m![Kind], 1, m![1 # Kind, Gates / 2], _>(rates.view(), at);
                let rate: DmTensor<f32, Chips, m![1 # 2], m![16, 1 # 16], m![Gates / 2]> =
                    dma(device, rate);
                // Every group of slices holds the same rates.
                let rate: DmTensor<f32, Chips, m![1 # 2], m![B / (B / 16), 1 # 16], m![Gates / 2]> =
                    view::relabel(rate);
                hold::<VrfTensor<f32, Chips, m![1 # 2], m![B / (B / 16), 1 # 16], m![Gates / 2]>, _>(
                    device, &rate,
                )
            };
            let (bias, scale) = (rate(device, 0), rate(device, 1));
            let (beta, decay): (OfPass<bf16, B, _>, OfPass<f32, B, _>) =
                DecayRates::beta_decay::<false, bf16, bf16, f32, _, _, _, _, _, _>(
                    device, &a, &b, &bias, &scale,
                );
            drop((bias, scale));
            let live: OfPass<f32, B, m![Eight]> = dma(device, live);
            let live: OfPass<f32, B, m![1 # 8]> = view::relabel(live);
            let live = contramap::<
                VrfTensor<f32, Chips, m![1 # 2], m![B / (B / 16), 1 # 16], m![{ Near<B> }, 1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                Packets<Near<B>, m![1 # 8]>,
                _,
            >(device, live.view());
            let beta = map(
                device,
                Map::<OfPass<bf16, B, m![Gates / 2]>, Each<B>>::on(|x| {
                    x.fours().mul(&live).eights()
                }),
                beta.view(),
            );
            let decay = map(
                device,
                Map::<OfPass<f32, B, m![Gates / 2]>, Each<B>>::on(|x| {
                    x.fours().mul(&live).eights()
                }),
                decay.view(),
            );
            (beta, decay)
        }
    }
}

pub mod passes {
    //! Passes of `B` rows through a projection whose weights stay in SRAM or registers between them.
    //!
    //! A slice holds a 32nd of a cluster's half of the outputs over a sixteenth of the inputs, and the
    //! sixteen slices of an output add up in one ring, so every row meets each weight once.

    use crate::primitives::contract::LaneMode;
    use crate::tensor::view;
    use core::marker::PhantomData;

    use crate::tensor::prelude::*;

    use super::super::Chips;
    use super::super::recurrent::Repeated;
    use super::super::recurrent::map::{Exchange, Spread};
    use crate::primitives::contramap::moves::dma;
    use crate::primitives::{Contract, Transport, contract, contramap};

    /// BF16 values of a burst of HBM.
    const BURST: usize = 128;

    /// Rows of a pass that one slice sums: eight, so that as many slices as can take part in their
    /// store.
    #[derive(Clone, Debug)]
    pub struct KeptOf<B>(PhantomData<fn() -> B>);

    impl<B: AxisName> AxisName for KeptOf<B> {
        const NAME: Ident = Ident::new("KeptOf");
        const SIZE: usize = if B::SIZE < 8 { B::SIZE } else { 8 };
    }

    type Kept<B> = m![B % ({ Symbol<KeptOf<B>> })];
    type Spot<B> = m![B / ({ Symbol<KeptOf<B>> }) # 16];
    type Cl<O> = m![O / (O / 2)];
    type Sl<O, I> = m![O % (O / 2) / (O / 32), I / (I / 16)];
    type Outs<O> = m![O % (O / 32)];
    type Ins<I> = m![I % (I / 16)];
    /// The outputs of a pass, the rows of each run of them on its sixteen slices.
    pub type Projected<O, B> = DmTensor<
        bf16,
        Chips,
        Cl<O>,
        m![O % (O / 2) / (O / 32), { Spot<B> }],
        m![{ Kept<B> }, { Outs<O> }],
    >;

    /// The outputs of a slice once neighbors have traded.
    #[derive(Clone, Debug)]
    pub struct WholeOf<O>(PhantomData<fn() -> O>);

    impl<O: AxisName> AxisName for WholeOf<O> {
        const NAME: Ident = Ident::new("WholeOf");
        const SIZE: usize = O::SIZE / 32 * CodeCopies::neighbors(O::SIZE);
    }

    /// The rows of a slice then, of eight.
    #[derive(Clone, Debug)]
    pub struct LeftOf<O>(PhantomData<fn() -> O>);

    impl<O: AxisName> AxisName for LeftOf<O> {
        const NAME: Ident = Ident::new("LeftOf");
        const SIZE: usize = 8 / CodeCopies::neighbors(O::SIZE);
    }

    /// [`Projected`] with more outputs and fewer rows on a slice, where [`CodeCopies::breaks`].
    pub type Whole<O, B> = DmTensor<
        bf16,
        Chips,
        Cl<O>,
        m![O % (O / 2) / ({ Symbol<WholeOf<O>> }), B % 8 / ({ Symbol<LeftOf<O>> }), B / 8 # 16],
        m![B % ({ Symbol<LeftOf<O>> }), O % ({ Symbol<WholeOf<O>> })],
    >;

    type Share<B> = m![B / (B / 16)];
    type Group<B> = m![B % (B / 16)];
    /// The rows of a pass, a sixteenth of them on each group of slices.
    pub type Grouped<I, B> =
        DmTensor<bf16, Chips, m![2], m![{ Share<B> }, I / (I / 16)], m![{ Group<B> }, { Ins<I> }]>;

    /// The rows of a pass, the same for every run of outputs of any projection.
    pub type Alike<I, B> = DmTensor<bf16, Chips, m![2], m![16, I / (I / 16)], m![B, { Ins<I> }]>;

    /// A projection of `I` inputs to `O` outputs, whose weights in BF16 stay in SRAM between passes.
    pub struct Projection<I, O>(PhantomData<fn() -> (I, O)>);

    /// The weights of a projection in HBM, in SRAM and in the registers of a pass.
    pub type Weight<I, O> = HbmTensor<bf16, Chips, m![O, I]>;
    pub type Landed<I, O> = DmTensor<bf16, Chips, Cl<O>, Sl<O, I>, m![{ Outs<O> }, { Ins<I> }]>;
    pub type Held<I, O> =
        TrfTensor<bf16, Chips, Cl<O>, Sl<O, I>, m![O % 8], m![{ Outs<O> } / 8, { Ins<I> }]>;

    impl<I: AxisName, O: AxisName> Projection<I, O> {
        pub fn land(device: &mut Device, weight: &Weight<I, O>) -> Landed<I, O> {
            const { assert!(O::SIZE.is_multiple_of(256) && I::SIZE.is_multiple_of(512)) };
            dma(device, weight)
        }

        /// Fills the registers, which need not hold two projections.
        pub fn hold(device: &mut Device, landed: &Landed<I, O>) -> Held<I, O> {
            contramap::<Held<I, O>, { Transport::Direct(Tu::Sub) }, (), _>(device, landed.view())
        }

        pub fn pass<B: AxisName>(
            device: &mut Device,
            weight: &Held<I, O>,
            rows: &Alike<I, B>,
        ) -> Projected<O, B> {
            type Runs<O> = m![{ Outs<O> } / 8];
            type ByRow<B, I, O> = Repeated<
                m![B, { Ins<I> } / 16],
                m![{ Ins<I> } % 16],
                m![B, { Ins<I> } / 32, { Runs<O> }],
                m![{ Ins<I> } % 32],
                m![1],
                m![B, { Runs<O> }],
                m![B, { Runs<O> }],
                m![O % 8],
            >;
            let rows = view::relabel::<DmTensorView<_, Chips, Cl<O>, Sl<O, I>, m![B, { Ins<I> }]>, _>(
                rows.view(),
            );
            contract(
                device,
                Contract::<Projected<O, B>, { Transport::Direct(Tu::Main) }, ByRow<B, I, O>>::then(
                    LaneMode::Interleaved,
                    |x| x.reduce_slices::<{ ReduceOp::Sum }, _, m![{ Kept<B> }, { Runs<O> }]>(),
                ),
                (rows, weight, ()),
            )
        }
    }

    /// Rows quantized and copied to the slices of a pass.
    pub struct CodeCopies;

    impl CodeCopies {
        /// Neighboring runs of outputs that together end where a burst of HBM does.
        const fn neighbors(outputs: usize) -> usize {
            let mut runs = 1;
            while !(outputs / 32 * runs).is_multiple_of(BURST) {
                runs *= 2;
            }
            runs
        }

        /// Whether the outputs of a slice end inside a burst, which HBM has to read back: such stores
        /// take many times as long as those of whole bursts.
        pub const fn breaks<O: AxisName, B: AxisName>() -> bool {
            CodeCopies::neighbors(O::SIZE) > 1 && B::SIZE.is_multiple_of(8)
        }

        /// Neighboring runs of outputs trade rows, so that each slice holds whole bursts.
        pub fn complete<O: AxisName, B: AxisName>(
            device: &mut Device,
            rows: &Projected<O, B>,
        ) -> Whole<O, B> {
            const { assert!(CodeCopies::breaks::<O, B>() && CodeCopies::neighbors(O::SIZE) <= 8) };
            Exchange::<
                m![B % ({ Symbol<LeftOf<O>> }), O % (O / 32) / 16],
                m![O % ({ Symbol<WholeOf<O>> }) / (O / 32)],
                m![B % 8 / ({ Symbol<LeftOf<O>> })],
                m![O % 16],
                m![O % 16],
                16,
            >::run(device, rows)
        }

        /// Lands the rows of a pass.
        pub fn group<I: AxisName, B: AxisName, E: M>(
            device: &mut Device,
            rows: HbmTensorView<'_, bf16, Chips, E>,
        ) -> Grouped<I, B> {
            const { assert!(B::SIZE.is_multiple_of(16)) };
            dma(device, rows)
        }

        /// Copies the rows to the slices of every run of outputs.
        pub fn copy<I: AxisName, B: AxisName>(
            device: &mut Device,
            rows: &Grouped<I, B>,
        ) -> Alike<I, B> {
            Spread::<
                m![{ Group<B> }, { Ins<I> } / 16],
                Share<B>,
                m![{ Ins<I> } % 16],
                m![{ Ins<I> } % 16],
                16,
            >::run(device, rows)
        }
    }
}

pub mod experts {
    //! The mixture on four chips that hold a quarter of the experts each, whole.
    //!
    //! - Every chip picks the experts of all rows and serves those it holds; an expert's output goes to
    //!   the place of its row and choice. The chips add their rows once, with the shared expert in
    //!   them.
    //! - A step sorts its choices into blocks of rows that share an expert, two experts a PE: [`near`].
    //!   A chip's memory holds the experts of all layers in one order alone.
    //! - A chosen expert and its place make one word, a key: the chip's first expert is 0 and the words
    //!   of others lie past its last, so what a table compares is one number.

    use crate::primitives::contract::LaneMode;
    use crate::primitives::order::Lanes as _;
    use crate::primitives::stage::Stash;
    use crate::tensor::hbm;
    use crate::tensor::layout::Cells;
    use crate::tensor::view;
    use core::marker::PhantomData;

    use crate::tensor::prelude::*;

    use self::near::Near;
    use self::sum::{OfHalf, SeatSum, WholeDown};
    use crate::primitives::contramap::AllToAll;

    use super::super::moe::route::{Cluster, HalfOf, Lane, OfWave, Routed, RoutedVrf, Routing};
    use super::super::moe::select::SpanSelect;
    use super::super::moe::{Dm, Eight, MaxRows, OnChips, Stored};
    use super::super::recurrent::Repeated;
    use super::super::transpose::Transpose;
    use super::super::{Chips, Expert, Hidden, TopK};
    use crate::primitives::contramap::moves::{dma, put, wave_of};
    use crate::primitives::order::Packets;
    use crate::primitives::{Contract, Map, Transport, contract, contramap, map};
    use crate::tensor::layout::Flat;

    axes![
        One = 1,
        // The slices of a cluster.
        Own = 256,
        Output = 1024,
        Mid = 160,
        Choice = 16,
        Chip = 4
    ];

    /// The experts of a chip.
    pub const LOCAL: usize = 128;
    /// Above a choice's place in its key: 16 places a row, so of 1024 rows.
    pub const KEYED: usize = 1 << 16;
    /// The keys of a chip's own experts, past `i32::MIN`.
    const SPAN: usize = LOCAL * KEYED;
    const PLACE: usize = (1 << 14) - 1;
    /// How far past its place the key of a dead row's choice lies, where no expert's reaches.
    pub const DEAD: usize = 1 << 30;
    /// Places that no choice has, as a row has ten: one of zeros, for the choices that other chips
    /// serve, and one that takes what nobody reads.
    const ZERO: usize = 14;
    const SPARE: usize = 15;

    /// The BF16 products of every row: router logits, then the shared expert's gate from 512 and its up
    /// projection from 768 on, 160 each, and its own gate eight times at 1016. The rest is zero.
    pub type SideCodes = m![Output, Hidden];

    /// One layer's weights on a chip.
    pub struct Experts<'a> {
        pub side: &'a OnChips<Chips, bf16, SideCodes>,
        /// The shared expert's down projection of a quarter of its width.
        pub shared_down: &'a OnChips<Chips, bf16, m![Hidden, Mid]>,
        pub near: near::Codes<'a>,
    }

    /// Constants of a chip, and what tells a step's live choices from the others.
    pub struct Tables<'a, W: AxisName, U: AxisName> {
        /// Numbers that count up from zero, alone and in every lane.
        pub counts: &'a OnChips<Chips, i32, m![MaxRows]>,
        pub lanes: &'a OnChips<Chips, i32, m![Own, Eight]>,
        /// The first key of the expert of each slice, past `i32::MIN`, and `-(1 << 30)` for a slice of
        /// none, which no key reaches.
        pub homes: &'a OnChips<Chips, i32, m![Own, Eight]>,
        /// Each choice's place, less the key of the chip's first expert, past `i32::MIN` by [`DEAD`],
        /// and by half of that more for those past the tenth.
        pub keys: &'a OnChips<Chips, i32, m![W, U, Choice]>,
        /// How many rows of the step are live, in every lane.
        pub live: &'a OnChips<Chips, i32, m![Eight]>,
    }

    /// Every place of `N` rows.
    #[derive(Clone, Debug)]
    pub struct PlacesOf<N>(PhantomData<fn() -> N>);

    impl<N: AxisName> AxisName for PlacesOf<N> {
        const NAME: Ident = Ident::new("PlacesOf");
        const SIZE: usize = N::SIZE * Choice::SIZE;
    }

    /// The rows of `W` waves of `U`.
    #[derive(Clone, Debug)]
    pub struct RowsOf<W, U>(PhantomData<fn() -> (W, U)>);

    impl<W: AxisName, U: AxisName> AxisName for RowsOf<W, U> {
        const NAME: Ident = Ident::new("RowsOf");
        const SIZE: usize = W::SIZE * U::SIZE;
    }

    /// What each choice of `N` rows gave.
    type Results<N> = OnChips<Chips, bf16, m![{ Symbol<PlacesOf<N>> }, Hidden]>;

    /// The experts of a step of rows, on four chips.
    pub struct QuarterMoe;

    impl QuarterMoe {
        /// The rows' weighted experts with the shared one, the same on every chip, of the first `waves`
        /// waves of `U` rows; the others are undefined.
        #[allow(clippy::type_complexity)]
        pub fn forward<W: AxisName, U: AxisName, B: AxisName, const ROOM: usize>(
            device: &mut Device,
            waves: usize,
            rows: &OnChips<Chips, bf16, m![W, U, Hidden]>,
            experts: &Experts<'_>,
            tables: &Tables<'_, W, U>,
        ) -> OnChips<Chips, bf16, ByQuarter<W, U>> {
            let landed = SeatedExperts::land_side(device, experts.side);
            Self::forward_landed::<W, U, B, ROOM>(device, waves, rows, (experts, landed), tables)
        }

        /// [`Self::forward`], with [`Experts::side`] already landed in data memory.
        #[allow(clippy::type_complexity)]
        pub fn forward_landed<W: AxisName, U: AxisName, B: AxisName, const ROOM: usize>(
            device: &mut Device,
            waves: usize,
            rows: &OnChips<Chips, bf16, m![W, U, Hidden]>,
            (experts, landed_side): (&Experts<'_>, LandedSide),
            tables: &Tables<'_, W, U>,
        ) -> OnChips<Chips, bf16, ByQuarter<W, U>> {
            const { assert!(Chips::SIZE == Chip::SIZE && W::SIZE * U::SIZE <= MaxRows::SIZE) };
            let mut results: Results<RowsOf<W, U>> = hbm();
            SeatSum::clear::<RowsOf<W, U>>(device, &mut results);
            let side = SeatedExperts::hold_side::<U>(device, landed_side);
            let expert_ids = Routing::count_experts::<Chips, U, Expert>(device, tables.counts);
            let live_end = SeatedExperts::live_limit::<U>(device, tables.live);
            // The keys of waves that do not run are none.
            let mut keys: OnChips<Chips, i32, m![W, U, Choice]> = hbm();
            if const { W::SIZE > 1 } && waves < const { W::SIZE } {
                put(device, tables.keys.view(), keys.view_mut());
            }
            let mut slots: OnChips<Chips, i32, m![W, U, TopK]> = hbm();
            let mut weights: OnChips<Chips, f32, m![W, U, Choice]> = hbm();
            let mut acts: OnChips<Chips, bf16, m![W, U, Mid]> = hbm();
            let mut route_wave =
                |device: &mut Device, wave: usize, products: Routed<Chips, U, f32, m![Output]>| {
                    let logits = SeatedExperts::part::<U, Expert, m![Output / 512], m![Output % 512]>(
                        device, &products, 0,
                    );
                    let (ids, odds) = Routing::pick_of::<Chips, U, Expert, TopK, Choice>(
                        device,
                        &logits,
                        &expert_ids,
                    );
                    let places: Routed<Chips, U, i32, m![Choice]> =
                        dma(device, wave_of(tables.keys, wave));
                    let key = SeatedExperts::keys_of::<U>(device, &ids, &places, &live_end);
                    // One of sixteen rows of zeros: a single one would take most reads of a gather.
                    let zeros = SeatedExperts::field(
                        device,
                        &key,
                        [15 * Choice::SIZE, 0, Hidden::SIZE * 2],
                    );
                    let zeros = map(
                        device,
                        Map::<
                            VrfTensor<i32, Chips, Cluster<U>, OfWave<U>, m![Choice]>,
                            Packets<m![Choice / 8], m![Choice % 8]>,
                        >::words(|x| {
                            x.add(const { (ZERO * Hidden::SIZE * 2) as i32 })
                        }),
                        zeros.view(),
                    );
                    let slot = SpanSelect::key_offsets(
                        device,
                        &key,
                        &zeros,
                        [SPAN, PLACE, Hidden::SIZE * 2],
                    );
                    let act = SeatedExperts::act::<U>(device, &products);
                    put(device, key.view(), SeatedExperts::wave_mut(&mut keys, wave));
                    let slot =
                        view::tile::<m![Choice], 10, m![Choice = 10 # 16], _>(slot.view(), 0);
                    let slot = view::relabel::<
                        DmTensorView<_, Chips, Cluster<U>, OfWave<U>, m![TopK # 16]>,
                        _,
                    >(slot);
                    put(device, slot, SeatedExperts::wave_mut(&mut slots, wave));
                    put(
                        device,
                        odds.view(),
                        SeatedExperts::wave_mut(&mut weights, wave),
                    );
                    // The first 160 products are the expert's.
                    let act = view::tile_as::<
                        m![1],
                        m![Output % 256 / 32],
                        5,
                        m![Output % 32],
                        m![Mid],
                        _,
                    >(act.view(), 0);
                    put(device, act, SeatedExperts::wave_mut(&mut acts, wave));
                };
            if const { W::SIZE == 1 } {
                let landed = SeatedExperts::land::<U, _>(device, wave_of(rows, 0));
                let products = SeatedExperts::products_of::<U>(device, landed, &side);
                route_wave(device, 0, products);
            } else {
                for wave in 0..waves {
                    let landed = SeatedExperts::land::<U, _>(device, wave_of(rows, wave));
                    let products = SeatedExperts::products_of::<U>(device, landed, &side);
                    route_wave(device, wave, products);
                }
            }
            drop((side, expert_ids, live_end));
            let keys: OnChips<Chips, i32, m![{ Symbol<RowsOf<W, U>> }, Choice]> =
                view::relabel(keys);
            let all = view::alias::<m![{ Symbol<RowsOf<W, U>> }, Hidden], _, _, _>(rows);
            let down = Near::<B, ROOM>::run(device, experts, tables, &all, &keys, &mut results);

            let down = SeatSum::shared_down::<U>(device, down);
            let mut own: OnChips<Chips, bf16, ByQuarter<W, U>> = hbm();
            if const { W::SIZE == 1 } {
                let term = SeatSum::shared::<U>(device, wave_of(&acts, 0), &down);
                let odds = wave_of(&weights, 0);
                let sums = SeatSum::combine::<U, RowsOf<W, U>>(
                    device,
                    &results,
                    &*view::alias_tile::<m![W], 1, m![U, TopK], m![U, TopK], _, _, _>(&slots, 0),
                    odds,
                    &term,
                );
                let place =
                    view::tile::<m![W], 1, m![Hidden / 640, W = 1 #{!} W, U, Hidden % 640], _>(
                        own.view_mut(),
                        0,
                    );
                put(device, sums.view(), place);
                SeatSum::over_chips::<W, U>(device, &own, 1)
            } else if const { U::SIZE >= 256 } {
                let mut parts: HbmTensor<
                    bf16,
                    m![Hidden / 640],
                    Pair<Chips, m![W, U, Hidden % 640]>,
                > = hbm();
                for wave in 0..waves {
                    let term = SeatSum::shared::<U>(device, wave_of(&acts, wave), &down);
                    let odds = wave_of(&weights, wave);
                    let sums = SeatSum::combine::<U, RowsOf<W, U>>(
                        device,
                        &results,
                        &*view::alias_tile::<m![W], 1, m![U, TopK], m![U, TopK], _, _, _>(
                            &slots, wave,
                        ),
                        odds,
                        &term,
                    );
                    let place =
                        view::tile::<m![W], 1, m![Hidden / 640, W = 1 #{!} W, U, Hidden % 640], _>(
                            own.view_mut(),
                            wave,
                        );
                    put(device, sums.view(), place);
                    parts = contramap::<_, { Transport::Pdma }, AllToAll, _>(
                        device,
                        (parts, wave, &own),
                    );
                }
                SeatSum::finish_chips::<W, U>(device, parts, waves)
            } else {
                for wave in 0..waves {
                    let term = SeatSum::shared::<U>(device, wave_of(&acts, wave), &down);
                    let odds = wave_of(&weights, wave);
                    let sums = SeatSum::combine::<U, RowsOf<W, U>>(
                        device,
                        &results,
                        &*view::alias_tile::<m![W], 1, m![U, TopK], m![U, TopK], _, _, _>(
                            &slots, wave,
                        ),
                        odds,
                        &term,
                    );
                    let place =
                        view::tile::<m![W], 1, m![Hidden / 640, W = 1 #{!} W, U, Hidden % 640], _>(
                            own.view_mut(),
                            wave,
                        );
                    put(device, sums.view(), place);
                }
                SeatSum::over_chips::<W, U>(device, &own, waves)
            }
        }
    }

    type OnSide = m![Output / 64, Hidden / 160];
    /// [`Experts::side`] landed in data memory ahead of routing.
    pub type LandedSide = Dm<Chips, bf16, OnSide, m![Output % 64, Hidden % 160]>;
    /// The side weights in registers, 64 outputs of 160 inputs a slice.
    type Side<U> = TrfTensor<
        bf16,
        Chips,
        Cluster<U>,
        OnSide,
        m![Output % 8],
        m![Output % 64 / 8, Hidden % 160],
    >;

    /// A row of every chip, as [`QuarterMoe::forward`] returns them.
    pub type ByQuarter<W, U> = m![Hidden / 640, W, U, Hidden % 640];

    type SideRows<U> = DmTensor<bf16, Chips, Cluster<U>, OnSide, m![{ OfHalf<U> }, Hidden % 160]>;
    type LiveLimit<U> = VrfTensor<i32, Chips, Cluster<U>, OfWave<U>, m![Choice % 8]>;

    /// Experts that each live on one of four chips.
    pub struct SeatedExperts;

    impl SeatedExperts {
        /// Loads [`Experts::side`] into data memory.
        pub fn land_side(
            device: &mut Device,
            codes: &OnChips<Chips, bf16, SideCodes>,
        ) -> LandedSide {
            dma(device, codes)
        }

        /// The sums of what each of four chips computed of a pass of rows.
        pub fn sum_pass<W: AxisName, U: AxisName>(
            device: &mut Device,
            parts: &OnChips<Chips, bf16, ByQuarter<W, U>>,
        ) -> OnChips<Chips, bf16, ByQuarter<W, U>> {
            SeatSum::over_chips::<W, U>(device, parts, W::SIZE)
        }

        fn wave_mut<D: MaterializableScalar, X: M, W: AxisName, E: M>(
            table: &mut HbmTensor<D, X, Pair<Symbol<W>, E>>,
            wave: usize,
        ) -> HbmTensorViewMut<'_, D, X, m![W = 1 #{!} W, { E }]> {
            view::tile::<m![W], 1, m![W = 1 #{!} W, { E }], _>(table.view_mut(), wave)
        }

        fn hold_side<U: AxisName>(device: &mut Device, codes: LandedSide) -> Side<U> {
            let codes = view::relabel::<
                DmTensorView<_, Chips, Cluster<U>, OnSide, m![Output % 64, Hidden % 160]>,
                _,
            >(codes.view());
            type Lanes =
                Packets<m![Output % 8, Output % 64 / 8, Hidden % 160 / 16], m![Hidden % 16]>;
            contramap::<Side<U>, { Transport::Direct(Tu::Sub) }, Lanes, _>(device, codes)
        }

        fn land<U: AxisName, E: M>(
            device: &mut Device,
            rows: Stored<'_, Chips, bf16, E>,
        ) -> SideRows<U> {
            let rows: DmTensor<
                bf16,
                Chips,
                Cluster<U>,
                m![16, Hidden / 160],
                m![{ OfHalf<U> }, Hidden % 160],
            > = dma(device, rows);
            view::relabel(rows)
        }

        /// Every row's products with the side weights, half of the rows a cluster.
        fn products_of<U: AxisName>(
            device: &mut Device,
            rows: SideRows<U>,
            side: &Side<U>,
        ) -> Routed<Chips, U, f32, m![Output]> {
            type Outs = m![Output % 64 / 8];
            type ByRow<U> = Repeated<
                m![{ OfHalf<U> }, Hidden % 160 / 16],
                m![Hidden % 16],
                m![{ OfHalf<U> }, Hidden % 160 / 16, { Outs }],
                m![Hidden % 16],
                m![1],
                m![{ OfHalf<U> }, { Outs }],
                m![{ OfHalf<U> }, { Outs }],
                m![Output % 8],
            >;
            if const { HalfOf::<U>::SIZE >= 16 } {
                type RowsPer<U> = m![{ OfHalf<U> } % (({ Symbol<HalfOf<U>> }) / 16)];
                type Spot<U> = m![{ OfHalf<U> } / (({ Symbol<HalfOf<U>> }) / 16)];
                let sums = contract(
                    device,
                    Contract::<
                        DmTensor<
                            f32,
                            Chips,
                            Cluster<U>,
                            m![Output / 64, { Spot<U> }],
                            m![{ RowsPer<U> }, Output % 64],
                        >,
                        { Transport::Direct(Tu::Main) },
                        ByRow<U>,
                    >::then(LaneMode::Interleaved, |x| {
                        x.reduce_slices::<{ ReduceOp::Sum }, _, m![{ RowsPer<U> }, { Outs }]>()
                    }),
                    (rows.view(), side, ()),
                );
                contramap::<Routed<Chips, U, f32, m![Output]>, { Transport::Tdma }, (), _>(
                    device,
                    sums.view(),
                )
            } else {
                let sums = contract(
                    device,
                    Contract::<
                        DmTensor<
                            f32,
                            Chips,
                            Cluster<U>,
                            m![Output / 64, 1 # 16],
                            m![{ OfHalf<U> }, Output % 64],
                        >,
                        { Transport::Direct(Tu::Main) },
                        ByRow<U>,
                    >::then(LaneMode::Interleaved, |x| {
                        x.reduce_slices::<{ ReduceOp::Sum }, _, m![{ OfHalf<U> }, { Outs }]>()
                    }),
                    (rows.view(), side, ()),
                );
                contramap::<Routed<Chips, U, f32, m![Output]>, { Transport::Tdma }, (), _>(
                    device,
                    sums.view(),
                )
            }
        }

        /// Part `at` of every row's products, named `P`.
        fn part<U: AxisName, P: AxisName, Parts: M + Count + Cells, In: Cells>(
            device: &mut Device,
            products: &Routed<Chips, U, f32, m![Output]>,
            at: usize,
        ) -> Routed<Chips, U, f32, m![P]> {
            let products = view::relabel::<
                DmTensorView<_, Chips, Cluster<U>, OfWave<U>, m![{ Parts }, { In }]>,
                _,
            >(products.view());
            let own =
                view::tile::<Parts, 1, m![{ Parts } = 1 # ({ Parts }), { In }], _>(products, at);
            let own = contramap::<Routed<Chips, U, f32, In>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, own,
            );
            view::relabel(own)
        }

        fn live_limit<U: AxisName>(
            device: &mut Device,
            live: &OnChips<Chips, i32, m![Eight]>,
        ) -> LiveLimit<U> {
            let one: Dm<Chips, i32, m![1 # 256], m![Eight]> = dma(device, live);
            let all = contramap::<
                Dm<Chips, i32, m![256], m![Eight]>,
                { Transport::Switch(Tu::Sub) },
                (),
                _,
            >(device, &one);
            let live: Routed<Chips, U, i32, m![Choice % 8]> = view::relabel(all);
            map(
                device,
                Map::<LiveLimit<U>, Packets<m![1], m![Choice % 8]>>::words(|x| {
                    x.mul(const { Choice::SIZE as i32 })
                }),
                live.view(),
            )
        }

        fn keys_of<U: AxisName>(
            device: &mut Device,
            ids: &Routed<Chips, U, i32, m![Choice]>,
            places: &Routed<Chips, U, i32, m![Choice]>,
            end: &LiveLimit<U>,
        ) -> Routed<Chips, U, i32, m![Choice]> {
            type Held<U> = VrfTensor<i32, Chips, Cluster<U>, OfWave<U>, m![Choice]>;
            type Row = Packets<m![Choice / 8], m![Choice % 8]>;
            // Of a live row's choices, what takes them back from the dead.
            let revived = map(
                device,
                Map::<Held<U>, Row>::words(|x| {
                    x.and(const { PLACE as i32 })
                        .sub(end)
                        .sar(31)
                        .mul(const { DEAD as i32 })
                }),
                places.view(),
            );
            let places =
                contramap::<Held<U>, { Transport::Direct(Tu::Sub) }, (), _>(device, places.view());
            let keys = map(
                device,
                Map::<Routed<Chips, U, i32, m![Choice]>, Row>::words(|x| {
                    x.mul(const { KEYED as i32 }).add(&places)
                }),
                ids.view(),
            );
            map(
                device,
                Map::<Routed<Chips, U, i32, m![Choice]>, Row>::words(|x| x.add(&revived)),
                keys.view(),
            )
        }

        /// Of `[MASK, SHIFT, STRIDE]`: bits `MASK` of every word, moved down by `SHIFT`, times
        /// `STRIDE`.
        fn field<X: M, C: M, Sl: M, E: M>(
            device: &mut Device,
            words: &DmTensor<i32, X, C, Sl, E>,
            of: [usize; 3],
        ) -> DmTensor<i32, X, C, Sl, E> {
            map(
                device,
                Map::<DmTensor<i32, X, C, Sl, E>>::words(|x| {
                    x.and(of[0] as i32).sar(of[1] as i32).mul(of[2] as i32)
                }),
                words.view(),
            )
        }

        /// Every scale in a packet of its own, named `To`.
        fn apart<X: M, C: M, Sl: Cells, E: M + 'static + Cells, To: Cells>(
            device: &mut Device,
            scales: DmTensor<f32, X, C, Sl, E>,
        ) -> DmTensor<f32, X, C, Sl, To> {
            type InOrder<E> = m![{ Symbol<Flat<E>> }];
            let scales: DmTensor<f32, X, C, Sl, InOrder<E>> = view::relabel(scales);
            let scales = Transpose::unpack::<8, _, _, _, _, InOrder<E>>(device, &scales);
            view::relabel(scales)
        }

        /// `silu(gate) * up` of the shared expert, under the sigmoid of its own gate.
        fn act<U: AxisName>(
            device: &mut Device,
            products: &Routed<Chips, U, f32, m![Output]>,
        ) -> Routed<Chips, U, bf16, m![Output % 256]> {
            type Each = Packets<m![Output % 256 / 8], m![Output % 8]>;
            type Quarter = m![Output / 256 = 1 # 4, Output % 256];
            let gate = view::tile::<m![Output / 256], 1, Quarter, _>(products.view(), 2);
            let gate = map(
                device,
                Map::<RoutedVrf<Chips, U, m![Output % 256]>, Each>::on(|x| {
                    x.fours().stash().sigmoid().mul(Stash).eights()
                }),
                gate,
            );
            let share = view::tile::<m![Output / 8], 1, m![Output / 8 = 1 # 128, Output % 8], _>(
                products.view(),
                127,
            );
            let share = map(
                device,
                Map::<RoutedVrf<Chips, U, m![Output % 8]>, Packets<m![1], m![Output % 8]>>::on(
                    |x| x.fours().sigmoid().eights(),
                ),
                share,
            );
            let share: RoutedVrf<Chips, U, Lane> = view::relabel(share);
            let up = view::tile::<m![Output / 256], 1, Quarter, _>(products.view(), 3);
            map(
                device,
                Map::<Routed<Chips, U, bf16, m![Output % 256]>, Each>::on(|x| {
                    x.fours().mul(&gate).mul1(&share).eights()
                }),
                up,
            )
        }
    }

    // # What a row asks

    pub mod codes {
        //! The orders in which BF16 rows in registers meet E4M3 codes that the fetch decodes, under scales
        //! of the codes alone.

        use crate::tensor::layout::Cells;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use crate::primitives::contract::Nest;
        use crate::primitives::order::{Looked, Packets};

        /// Codes of `Out` outputs: for every `Band` of them a run of all their inputs, one part of the
        /// inputs after the other.
        pub(super) type Banded<Out, Band, Run> = m![{ Out } / ({ Symbol<Band> }), Run];

        /// The order of one part of [`Banded`] codes, as [`part`] names it: a slice's `K` inputs are summed
        /// before their one scale, the `Lead` rows of its groups over the slices.
        pub(super) type BandedHeld<Lead, Out, K, Held, Lane> = Nest<
            Looked<
                bf16,
                Packets<
                    m![{ Lead }, { Out }, { K } / 16],
                    m![{ K } % 16],
                    m![{ K } % 16],
                    m![{ Lead }, { Out }, { K } / 32],
                    m![{ K } % 32],
                >,
            >,
            Packets<m![{ Lead }, { Out }, { K } / 32, { Held }], m![{ K } % 32]>,
            Packets<m![{ Lead }, { Out }, { Held }], m![1]>,
            Packets<m![{ Lead }, { Out }, { Held }], Lane>,
        >;

        /// A part of the codes of an expert.
        pub(crate) struct CodePart;

        impl CodePart {
            /// Packets `[START, START + COUNT)` of 32 codes of every run: `K` inputs of every output.
            #[allow(clippy::type_complexity)]
            pub(super) fn part<
                'a,
                const START: usize,
                const COUNT: usize,
                X: M,
                C: M,
                S: Cells,
                Lead: Cells,
                Out: M + 'static,
                Band: AxisName,
                Run: AxisName,
                K: AxisName,
            >(
                codes: DmTensorView<'a, f8e4m3, X, C, S, m![{ Lead }, { Banded<Out, Band, Run> }]>,
            ) -> DmTensorView<
                'a,
                f8e4m3,
                X,
                C,
                S,
                m![{ Lead }, { Out } / ({ Symbol<Band> }), [{ Out } % ({ Symbol<Band> }), K] # (Run)],
            > {
                const {
                    assert!(
                        COUNT * 32 == Band::SIZE * K::SIZE && (START + COUNT) * 32 <= Run::SIZE,
                        "a part of a run holds its inputs of every output of the band"
                    );
                }
                let part = view::tile_as::<
                    m![{ Lead }, { Out } / ({ Symbol<Band> })],
                    m![Run / 32],
                    COUNT,
                    m![Run % 32],
                    m![{ Out } % ({ Symbol<Band> }), K],
                    _,
                >(codes, START);
                view::relabel(part)
            }
        }
    }

    pub mod near {
        //! Waves of sixteen blocks of rows, each on the PE that holds its expert, two a PE.
        //!
        //! A block has sixteen rows or a multiple: the codes of an expert stream as long for 32 as for 16.
        //! A slice has 160 outputs by 160 inputs of a projection, whose codes keep the first 128 inputs
        //! apart from the last 32, each part under scales of its own.

        use super::super::super::{Chips, Hidden, Inter};
        use crate::primitives::contract::LaneMode;
        use crate::primitives::contramap::SwitchConfig;
        use crate::primitives::order::Lanes as _;
        use crate::tensor::layout::Cells;
        use crate::tensor::view;
        use core::marker::PhantomData;

        use crate::tensor::prelude::*;

        use super::super::super::moe::OnChips;
        use super::super::super::moe::blocks::BlockExperts;
        use super::codes::{Banded, BandedHeld, CodePart};
        use super::{Choice, Experts, PlacesOf, Results, SeatedExperts, Tables, WholeDown};
        use crate::functional::activation::swiglu;
        use crate::primitives::contramap::moves::{dma, wave_of};
        use crate::primitives::order::Packets;
        use crate::primitives::zip_with::Interleave;
        use crate::primitives::{
            Contract, Keyed, Transport, ZipWith, contract, contramap, flat_map, zip_with,
        };

        use self::plan::Plan;

        axes![
            Local = 128,
            Wave = 32,
            Seat = 16,
            Side = 2,
            Whole = 128,
            Rest = 32,
            Band = 40,
            Run = 6400,
            Share = 64,
            Quart = 4,
            Kind = 8,
            Five = 5,
            Row = 8
        ];

        type CodesOf<Out> = Banded<Out, Band, Run>;
        /// Codes of the gate, then the up projection of a slice.
        pub type UpCodes = m![Inter / 160, Hidden / 160, Side, { CodesOf<m![Inter % 160]> }];
        pub type DownCodes = m![Hidden / 160, Inter / 160, { CodesOf<m![Hidden % 160]> }];
        /// Scales of a slice, one for eight outputs by a part of the inputs: for every 40 outputs those of
        /// the gate, the up and the down projection by the first part, then the second, and two of padding.
        pub type Scales = m![Share, Quart, Kind, Five];

        /// The experts of a chip.
        pub struct Codes<'a> {
            pub up: &'a OnChips<Chips, f8e4m3, Pair<m![Local], UpCodes>>,
            pub down: &'a OnChips<Chips, f8e4m3, Pair<m![Local], DownCodes>>,
            pub scales: &'a OnChips<Chips, f32, Pair<m![Local], Scales>>,
        }

        type Lane = m![1 # 8];
        type Dm<D, Sl, E> = DmTensor<D, Chips, m![Seat % 2], Sl, E>;
        type SlUp = m![Seat / 2 % 4, Inter / 160, Hidden / 160];
        type SlDown = m![Seat / 2 % 4, Hidden / 160, Inter / 160];
        type SlScale = m![Seat / 2 % 4, Share];
        type Trf<Sl, B, K> =
            TrfTensor<bf16, Chips, m![Seat % 2], Sl, m![Row], m![Seat / 8, B / 8, K]>;
        /// The rows that a slice has of the products of a block, eight of every sixteen.
        #[derive(Clone, Debug)]
        struct OwnOf<B>(PhantomData<fn() -> B>);

        impl<B: AxisName> AxisName for OwnOf<B> {
            const NAME: Ident = Ident::new("OwnOf");
            const SIZE: usize = B::SIZE / 2;
        }

        /// Rows in registers by the parts of their features.
        type Held<Sl, B> = (Trf<Sl, B, Whole>, Trf<Sl, B, Rest>);
        type Apart = Dm<f32, SlScale, m![Seat / 8, Quart, Kind, Five, 1 # 8]>;

        /// Blocks of the `ROOM` rows `B`, a multiple of sixteen.
        pub struct Near<B, const ROOM: usize>(PhantomData<fn() -> B>);

        impl<B: AxisName, const ROOM: usize> Near<B, ROOM> {
            /// Runs a chip's experts over the choices of `N` rows. The shared expert's down projection
            /// lands under the last wave, which has no other to load.
            pub(super) fn run<N: AxisName, W: AxisName, U: AxisName>(
                device: &mut Device,
                experts: &Experts<'_>,
                tables: &Tables<'_, W, U>,
                rows: &OnChips<Chips, bf16, m![N, Hidden]>,
                keys: &OnChips<Chips, i32, m![N, Choice]>,
                results: &mut Results<N>,
            ) -> WholeDown {
                let plan = Plan::<B>::new::<ROOM, N, W, U>(device, keys, tables);
                let codes = &experts.near;
                let first = NearExperts::land::<N, B>(device, rows, codes, &plan, 0);
                let mut ready = (first, NearExperts::land_down::<B>(device, codes, &plan, 0));
                // Two waves a trip, and an odd one behind them: codes land beside those in use, not after
                // them.
                for pair in 0..plan.last / 2 {
                    ready = NearExperts::turn_wave::<N, B>(
                        device,
                        rows,
                        codes,
                        &plan,
                        2 * pair,
                        ready,
                        results,
                    );
                    ready = NearExperts::turn_wave::<N, B>(
                        device,
                        rows,
                        codes,
                        &plan,
                        2 * pair + 1,
                        ready,
                        results,
                    );
                }
                if plan.last.is_multiple_of(2) {
                    NearExperts::finish::<N, B>(device, experts, &plan, ready, results)
                } else {
                    let before = plan.last - 1;
                    let ready = NearExperts::turn_wave::<N, B>(
                        device, rows, codes, &plan, before, ready, results,
                    );
                    NearExperts::finish::<N, B>(device, experts, &plan, ready, results)
                }
            }
        }

        /// What a wave reads from SRAM.
        type Ready<B> = ((Dealt<B>, RawScales, Up), Down);
        /// Rows as the switch deals them, an eighth of eight a slice.
        type Dealt<B> = Dm<
            bf16,
            m![Seat / 2 % 4, Seat / 8, B % 16 / 8, Hidden / 160],
            m![B / 16, B % 8, Hidden % 160],
        >;
        type Landed<B> = Dm<bf16, SlUp, m![Seat / 8, B, Hidden % 160]>;
        type RawScales = Dm<f32, SlScale, m![Seat / 8, Quart, Kind, Five]>;
        type Up = Dm<f8e4m3, SlUp, m![Side, Seat / 8, { CodesOf<m![Inter % 160]> }]>;
        type Down = Dm<f8e4m3, SlDown, m![Seat / 8, { CodesOf<m![Hidden % 160]> }]>;
        /// Eight of every sixteen rows a slice.
        type OnMid<B> = m![Seat / 2 % 4, Inter / 160, Seat / 8, B % 16 / 8, 1 # 4];
        type Mid<B> = Dm<bf16, OnMid<B>, m![Inter % 160, B / 16, Row]>;
        type OnOut<B> = m![Seat / 2 % 4, Hidden / 160, Seat / 8, B % 16 / 8];

        /// The experts of a chip on the rows that chose them.
        struct NearExperts;

        impl NearExperts {
            /// Runs wave `wave` while the operands of the next one land.
            fn turn_wave<N: AxisName, B: AxisName>(
                device: &mut Device,
                rows: &OnChips<Chips, bf16, m![N, Hidden]>,
                codes: &Codes<'_>,
                plan: &Plan<B>,
                wave: usize,
                ((dealt, scales, up), down): Ready<B>,
                results: &mut Results<N>,
            ) -> Ready<B> {
                // Its transfers go ahead of `apart` and `copy`: behind the switch they would wait for it.
                let next = NearExperts::land::<N, B>(device, rows, codes, plan, wave + 1);
                let scales: Apart = SeatedExperts::apart(device, scales);
                let landed = NearExperts::copy::<B>(device, dealt);
                let held = NearExperts::held::<_, B, m![Hidden % 160]>(device, &landed);
                drop(landed);
                let gate = NearExperts::expand::<B>(device, &held, &up, &scales, 0);
                let upped = NearExperts::expand::<B>(device, &held, &up, &scales, 1);
                drop((held, up));
                let act = NearExperts::activate::<B>(device, gate, upped);
                let next_down = NearExperts::land_down::<B>(device, codes, plan, wave + 1);
                let out = NearExperts::reduce::<B>(device, act, &down, &scales);
                NearExperts::store::<N, B>(device, results, plan, wave, out);
                (next, next_down)
            }

            /// Runs the last wave.
            fn finish<N: AxisName, B: AxisName>(
                device: &mut Device,
                experts: &Experts<'_>,
                plan: &Plan<B>,
                ((dealt, scales, up), down): Ready<B>,
                results: &mut Results<N>,
            ) -> WholeDown {
                let shared = dma(device, experts.shared_down);
                let landed = NearExperts::copy::<B>(device, dealt);
                let held = NearExperts::held::<_, B, m![Hidden % 160]>(device, &landed);
                let scales: Apart = SeatedExperts::apart(device, scales);
                let gate = NearExperts::expand::<B>(device, &held, &up, &scales, 0);
                let upped = NearExperts::expand::<B>(device, &held, &up, &scales, 1);
                drop((held, up));
                let act = NearExperts::activate::<B>(device, gate, upped);
                let out = NearExperts::reduce::<B>(device, act, &down, &scales);
                NearExperts::store::<N, B>(device, results, plan, plan.last, out);
                shared
            }

            /// A wave's rows, scales and gate and up codes.
            fn land<N: AxisName, B: AxisName>(
                device: &mut Device,
                rows: &OnChips<Chips, bf16, m![N, Hidden]>,
                codes: &Codes<'_>,
                plan: &Plan<B>,
                wave: usize,
            ) -> (Dealt<B>, RawScales, Up) {
                // Half a row a slice, so that a run is long. The switch deals its eighths, as [`copy`]
                // copies them: a transfer would wait for those of the codes.
                type Half<B> = m![Seat / 2 % 4, Seat / 8, B % 16 / 8, Hidden / 1280, B % 8];
                type Deal<B> = Packets<
                    m![B / 16, Hidden % 160 / 16, B % 8],
                    m![Hidden % 16],
                    m![Hidden % 16],
                    m![B / 16, Hidden % 160 / 16, Hidden % 1280 / 160],
                    m![Hidden % 16],
                >;
                let rows = flat_map::<
                    Dm<bf16, Half<B>, m![B / 16, Hidden % 1280]>,
                    Keyed<m![N], m![Hidden]>,
                    _,
                >(device, (rows.view(), wave_of(&plan.rows, wave)));
                // The transfers go first: one behind the switch would wait for it.
                let scales = flat_map::<RawScales, Keyed<m![Local], Scales>, _>(
                    device,
                    (codes.scales.view(), wave_of(&plan.scales, wave)),
                );
                let up = flat_map::<Up, Keyed<m![Local], UpCodes>, _>(
                    device,
                    (codes.up.view(), wave_of(&plan.up, wave)),
                );
                let route = SwitchConfig::InterTranspose {
                    slice1: 8,
                    slice0: 1,
                    time0: 1,
                };
                let rows = contramap::<Dealt<B>, { Transport::Switch(Tu::Main) }, Deal<B>, _>(
                    device,
                    (rows.view(), route),
                );
                (rows, scales, up)
            }

            /// A wave's rows for every part of the outputs.
            fn copy<B: AxisName>(device: &mut Device, rows: Dealt<B>) -> Landed<B> {
                type Copy<B> = Packets<
                    m![B / 16, B % 8, Hidden % 160 / 16, Seat / 8, B % 16 / 8],
                    m![Hidden % 16],
                    m![Hidden % 16],
                    m![B / 16, B % 8, Hidden % 160 / 16],
                    m![Hidden % 16],
                >;
                type Copied = m![Seat / 2 % 4, 4, Hidden / 160];
                let route = SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: 16,
                };
                let rows = contramap::<
                    Dm<bf16, Copied, m![Seat / 8, B, Hidden % 160]>,
                    { Transport::Switch(Tu::Sub) },
                    Copy<B>,
                    _,
                >(device, (rows.view(), route));
                view::relabel(rows)
            }

            fn land_down<B: AxisName>(
                device: &mut Device,
                codes: &Codes<'_>,
                plan: &Plan<B>,
                wave: usize,
            ) -> Down {
                flat_map::<Down, Keyed<m![Local], DownCodes>, _>(
                    device,
                    (codes.down.view(), wave_of(&plan.down, wave)),
                )
            }

            /// Side `side` of the gate and up projections.
            fn expand<B: AxisName>(
                device: &mut Device,
                held: &Held<SlUp, B>,
                codes: &Up,
                scales: &Apart,
                side: usize,
            ) -> Mid<B> {
                type OfSide = m![Side = 1 # Side, Seat / 8];
                let codes =
                    view::tile::<m![Side], 1, m![{ OfSide }, { CodesOf<m![Inter % 160]> }], _>(
                        codes.view(),
                        side,
                    );
                NearExperts::multiply::<SlUp, OnMid<B>, OfSide, m![Inter % 160], B>(
                    device,
                    held,
                    codes,
                    scales,
                    2 * side,
                )
            }

            /// `silu(gate) * up` in the registers of the down projection.
            fn activate<B: AxisName>(
                device: &mut Device,
                gate: Mid<B>,
                up: Mid<B>,
            ) -> Held<SlDown, B> {
                let act: Mid<B> = swiglu(device, (&gate, &up));
                drop((gate, up));
                let act = NearExperts::by_row::<_, m![Inter % 160], B>(device, act);
                // As in `land`: two rows a slice, then a copy for every part of the outputs.
                type Pairs<B> = m![Seat / 2 % 4, Inter / 160, Seat / 8, B % 16 / 8, Row / 2];
                type OnDown = m![Seat / 2 % 4, 16, Inter / 160];
                type Deal<B> = Packets<
                    m![B / 16, Row % 2, Inter % 160 / 16, 1 # 4],
                    m![Inter % 16],
                    m![Inter % 16],
                    m![B / 16, Row % 2, Inter % 160 / 16, Row / 2],
                    m![Inter % 16],
                >;
                type Copy<B> = Packets<
                    m![
                        B / 16,
                        Row % 2,
                        Inter % 160 / 16,
                        Seat / 8,
                        B % 16 / 8,
                        Row / 2
                    ],
                    m![Inter % 16],
                    m![Inter % 16],
                    m![B / 16, Row % 2, Inter % 160 / 16],
                    m![Inter % 16],
                >;
                let route = SwitchConfig::InterTranspose {
                    slice1: 4,
                    slice0: 1,
                    time0: 1,
                };
                let act = contramap::<
                    Dm<bf16, Pairs<B>, m![B / 16, Row % 2, Inter % 160 / 16, 1 # 4, Inter % 16]>,
                    { Transport::Switch(Tu::Main) },
                    Deal<B>,
                    _,
                >(device, (act.view(), route));
                let route = SwitchConfig::TransposedBroadcast1 {
                    slice1: 4,
                    slice0: 16,
                };
                let act = contramap::<
                    Dm<bf16, OnDown, m![Seat / 8, B / 8, Row, Inter % 160]>,
                    { Transport::Switch(Tu::Main) },
                    Copy<B>,
                    _,
                >(device, (act.view(), route));
                let act: Dm<bf16, SlDown, m![Seat / 8, B, Inter % 160]> = view::relabel(act);
                NearExperts::held::<_, B, m![Inter % 160]>(device, &act)
            }

            /// The down projection, by row.
            fn reduce<B: AxisName>(
                device: &mut Device,
                held: Held<SlDown, B>,
                down: &Down,
                scales: &Apart,
            ) -> Dm<bf16, OnOut<B>, m![B / 16, Row, Hidden % 160]> {
                let out = NearExperts::multiply::<
                    SlDown,
                    OnOut<B>,
                    m![Seat / 8],
                    m![Hidden % 160],
                    B,
                >(device, &held, down.view(), scales, 4);
                NearExperts::by_row::<_, m![Hidden % 160], B>(device, out)
            }

            /// A slice's products, row after row.
            fn by_row<Sl: Cells, Out: Cells, B: AxisName>(
                device: &mut Device,
                products: Dm<bf16, Sl, m![{ Out }, B / 16, Row]>,
            ) -> Dm<bf16, Sl, m![B / 16, Row, { Out }]> {
                {
                    let products: Dm<bf16, Sl, m![{ Out }, { Symbol<OwnOf<B>> }]> =
                        view::relabel(products);
                    view::relabel(BlockExperts::turn::<Chips, _, _, Out, OwnOf<B>>(
                        device, &products,
                    ))
                }
            }

            fn store<N: AxisName, B: AxisName>(
                device: &mut Device,
                results: &mut Results<N>,
                plan: &Plan<B>,
                wave: usize,
                out: Dm<bf16, OnOut<B>, m![B / 16, Row, Hidden % 160]>,
            ) {
                // Through the switch, as in `land`: two rows a slice, 640 features each.
                type Runs<B> = m![Seat / 2 % 4, Hidden / 640, Row / 2, Seat / 8, B % 16 / 8];
                type Deal<B> = Packets<
                    m![B / 16, Row % 2, Hidden % 160 / 16, Hidden % 640 / 160],
                    m![Hidden % 16],
                    m![Hidden % 16],
                    m![B / 16, Row % 2, Hidden % 160 / 16, Row / 2],
                    m![Hidden % 16],
                >;
                let route = SwitchConfig::InterTranspose {
                    slice1: 4,
                    slice0: 4,
                    time0: 1,
                };
                let out = contramap::<
                    Dm<bf16, Runs<B>, m![B / 16, Row % 2, Hidden % 640]>,
                    { Transport::Switch(Tu::Main) },
                    Deal<B>,
                    _,
                >(device, (out.view(), route));
                // Names the eight rows of a slice's group.
                let out: Dm<
                    bf16,
                    m![Seat / 2 % 4, Hidden / 640, B % 8 / 2, Seat / 8, B % 16 / 8],
                    m![B / 16, B % 2, Hidden % 640],
                > = view::relabel(out);
                flat_map::<Results<N>, Keyed<m![{ Symbol<PlacesOf<N>> }], m![Hidden]>, _>(
                    device,
                    (results.view_mut(), wave_of(&plan.results, wave), out.view()),
                );
            }

            /// Rows of 160 features in registers, eight a lane.
            fn held<Sl: Cells, B: AxisName, K: M + 'static + Cells>(
                device: &mut Device,
                rows: &Dm<bf16, Sl, m![Seat / 8, B, { K }]>,
            ) -> Held<Sl, B> {
                type Lanes<B, K> = Packets<m![Row, Seat / 8, B / 8, K / 16], m![K % 16]>;
                type Eights<B> = m![Seat / 8, B / 8, Row];
                type Run<K> = m![{ K } % 32];
                let (wide, thin) = (
                    view::tile_as::<Eights<B>, m![{ K } / 32], 4, Run<K>, m![Whole], _>(
                        rows.view(),
                        0,
                    ),
                    view::tile_as::<Eights<B>, m![{ K } / 32], 1, Run<K>, m![Rest], _>(
                        rows.view(),
                        4,
                    ),
                );
                (
                    contramap::<
                        Trf<Sl, B, Whole>,
                        { Transport::Direct(Tu::Sub) },
                        Lanes<B, Whole>,
                        _,
                    >(device, wide),
                    contramap::<Trf<Sl, B, Rest>, { Transport::Direct(Tu::Sub) }, Lanes<B, Rest>, _>(
                        device, thin,
                    ),
                )
            }

            /// The products of both parts of the inputs, under scales `at` and the next, added over the
            /// slices. `Of` names the seats of a slice with whatever else its codes hold: padding must not
            /// reach the order of the pass, which would wait for its packets.
            fn multiply<Sl: Cells, To: M, Of: Cells, Out: M + 'static, B: AxisName>(
                device: &mut Device,
                (wide, thin): &Held<Sl, B>,
                codes: DmTensorView<
                    '_,
                    f8e4m3,
                    Chips,
                    m![Seat % 2],
                    Sl,
                    m![{ Of }, { CodesOf<Out> }],
                >,
                scales: &Apart,
                at: usize,
            ) -> Dm<bf16, To, m![{ Out }, B / 16, Row]> {
                type Sums<To, Out, B> = Dm<f32, To, m![{ Out }, B / 16, Row]>;
                let by = NearExperts::hold::<Sl, Out>(device, scales, at);
                let wide = contract(
                    device,
                    Contract::<
                        Sums<To, Out, B>,
                        { Transport::Direct(Tu::Main) },
                        BandedHeld<m![Seat / 8], Out, m![Whole], m![B / 8], m![Row]>,
                    >::then(LaneMode::Interleaved, |x| {
                        x.plain()
                            .fours()
                            .mul(&by)
                            .eights()
                            .reduce_slices::<{ ReduceOp::Sum }, _, m![{ Out }, B / 16]>()
                    }),
                    (
                        CodePart::part::<0, 160, _, _, _, Of, Out, Band, Run, Whole>(codes.clone()),
                        wide,
                        (),
                    ),
                );
                let by = NearExperts::hold::<Sl, Out>(device, scales, at + 1);
                let thin = contract(
                    device,
                    Contract::<
                        Sums<To, Out, B>,
                        { Transport::Direct(Tu::Main) },
                        BandedHeld<m![Seat / 8], Out, m![Rest], m![B / 8], m![Row]>,
                    >::then(LaneMode::Interleaved, |x| {
                        x.plain()
                            .fours()
                            .mul(&by)
                            .eights()
                            .reduce_slices::<{ ReduceOp::Sum }, _, m![{ Out }, B / 16]>()
                    }),
                    (
                        CodePart::part::<160, 40, _, _, _, Of, Out, Band, Run, Rest>(codes),
                        thin,
                        (),
                    ),
                );
                zip_with(
                    device,
                    ZipWith::<
                        Dm<bf16, To, m![{ Out }, B / 16, Row]>,
                        Interleave<m![{ Out }, B / 16]>,
                    >::eights(|pair| pair.fours().zip_add().eights()),
                    (wide.view(), thin.view()),
                )
            }

            /// Scales `at` of every 40 outputs in registers.
            fn hold<Sl: Cells, Out: M + 'static>(
                device: &mut Device,
                scales: &Apart,
                at: usize,
            ) -> VrfTensor<f32, Chips, m![Seat % 2], Sl, m![Seat / 8, { Out } / 8, 1 # 8]>
            {
                type Eights = m![Seat / 8, Quart, Kind = 1 # Kind, Five];
                let own = view::tile::<m![Kind], 1, m![{ Eights }, 1 # 8], _>(scales.view(), at);
                let own = view::relabel::<
                    DmTensorView<
                        _,
                        Chips,
                        m![Seat % 2],
                        Sl,
                        m![Seat / 8, { Out } / 40, 1 # 8, { Out } % 40 / 8, 1 # 8],
                    >,
                    _,
                >(own);
                contramap::<
                    VrfTensor<f32, Chips, m![Seat % 2], Sl, m![Seat / 8, { Out } / 8, 1 # 8]>,
                    { Transport::Direct(Tu::Sub) },
                    Packets<m![Seat / 8, { Out } / 8], Lane>,
                    _,
                >(device, own)
            }
        }

        pub mod plan {
            //! Which rows every wave of blocks takes, and where their results go.

            use crate::tensor::dm;
            use crate::tensor::layout::Flat;
            use crate::tensor::view;
            use core::marker::PhantomData;

            use crate::tensor::prelude::*;

            use super::super::super::super::axis::AxisSum;
            use super::super::super::super::moe::route::{
                EighthOf, Held as Cell, OfExpert, Routing,
            };
            use super::super::super::super::moe::select::SpanSelect;
            use super::super::super::super::moe::{
                Block, Dm as Both, Eight, Lone, MaxRows, OnChips,
            };
            use super::super::super::super::moe::{plan as blocks, select};
            use super::super::{
                Chips, Choice, Hidden, KEYED, LOCAL, Own, PLACE, SPARE, SeatedExperts, Tables,
            };
            use super::{DownCodes, Lane, Scales, Seat, UpCodes, Wave};
            use crate::primitives::contramap::moves::{dma, set, to_hbm};
            use crate::primitives::order::Packets;
            use crate::primitives::reduce::Slices;
            use crate::primitives::{
                Keyed, Map, Reduce, Transport, contramap, flat_map, map, reduce,
            };

            axes![
                // The slices of Cluster 0.
                HalfOwn = 256
            ];

            /// Of each slice of a cluster.
            type OnExperts<D, E> = Both<Chips, D, m![Own], E>;

            type Offsets = OnChips<Chips, i32, m![Wave, Seat]>;

            /// The lists of Cluster 0's slices (all `LOCAL` live experts plus 128 empty sentinel slices) by
            /// blocks of `B`.
            #[derive(Clone, Debug)]
            struct ListsOf<N, B>(PhantomData<fn() -> (N, B)>);

            impl<N: AxisName, B: AxisName> AxisName for ListsOf<N, B> {
                const NAME: Ident = Ident::new("ListsOf");
                const SIZE: usize = HalfOwn::SIZE * N::SIZE / B::SIZE;
            }

            /// Byte offsets of what each block of every wave reads and writes.
            pub(super) struct Plan<B: AxisName> {
                pub(super) up: Offsets,
                pub(super) down: Offsets,
                pub(super) scales: Offsets,
                pub(super) rows: OnChips<Chips, i32, m![Wave, Seat, B]>,
                pub(super) results: OnChips<Chips, i32, m![Wave, Seat, B]>,
                /// The last wave. A chip whose experts nobody chose runs one too, for nobody.
                pub(super) last: usize,
            }

            impl<B: AxisName> Plan<B> {
                pub(super) fn new<const ROOM: usize, N: AxisName, W: AxisName, U: AxisName>(
                    device: &mut Device,
                    keys: &OnChips<Chips, i32, m![N, Choice]>,
                    tables: &Tables<'_, W, U>,
                ) -> Self {
                    const {
                        assert!(ROOM == B::SIZE);
                        assert!(
                            N::SIZE * 10 / B::SIZE + LOCAL <= Block::SIZE
                                && N::SIZE.is_multiple_of(B::SIZE)
                        )
                    };
                    // Every slice lists the places that chose its expert.
                    type Eighth<N> = m![N / ({ Symbol<EighthOf<N>> })];
                    type InEighth<N> = m![N % ({ Symbol<EighthOf<N>> }), Choice];
                    let keys: Both<Chips, i32, m![32, { Eighth<N> }], InEighth<N>> =
                        dma(device, keys);
                    let keys = contramap::<
                        OnExperts<i32, m![N, Choice]>,
                        { Transport::Switch(Tu::Sub) },
                        (),
                        _,
                    >(device, &keys);
                    let home = NearPlan::word(device, tables.homes);
                    let mut list: OnExperts<i32, m![N]> = dm();
                    set(
                        device,
                        crate::primitives::contramap::Fill::<
                            { (i32::MIN + (KEYED + SPARE) as i32) as u32 },
                        >,
                        list.view_mut(),
                    );
                    select::SpanSelect::filter_span::<KEYED, _, _, _, _, N, _>(
                        device,
                        &keys,
                        &home,
                        list.view_mut(),
                    );
                    drop(keys);
                    let count = select::SpanSelect::count_span::<KEYED, _, _, _, _>(device, &list);

                    // The blocks of every expert follow those of the one before.
                    let filled =
                        blocks::RowPlan::block_count::<ROOM, 0, _, _, _, _>(device, &count);
                    let filled = Routing::hold::<Chips, m![Own]>(device, &filled);
                    let count_part: Both<Chips, i32, m![16, MaxRows / 64], m![MaxRows % 64]> =
                        dma(device, tables.counts);
                    let numbers = contramap::<
                        Both<Chips, i32, m![16, 16], m![MaxRows]>,
                        { Transport::Switch(Tu::Sub) },
                        (),
                        _,
                    >(device, &count_part);
                    let numbers: OnExperts<i32, m![MaxRows]> = view::relabel(numbers);
                    let ids = Routing::head::<Chips, _, Flat<m![Own]>>(device, &numbers);
                    let own_dm = NearPlan::own_words(device, tables.lanes);
                    let own_held = Routing::hold::<Chips, m![Own]>(device, &own_dm);
                    let base =
                        blocks::RowPlan::bases::<Own, _, _>(device, &ids, &own_held, &filled);
                    type Word = OnExperts<i32, Lane>;
                    let end = map(
                        device,
                        Map::<Word, OfExpert>::words(|x| x.add(&filled)),
                        base.view(),
                    );
                    let total: Lone<Chips, i32, Lane> =
                        AxisSum::across_words::<Own, _, _, _, _, _>(device, &end);
                    let total: OnChips<Chips, i32, m![1]> = dma(device, &total);

                    // A list is `N / B` blocks and an expert fills no more, so how far the blocks of an expert
                    // lie ahead of its list never falls from one to the next: the last one begun has the most.
                    let own = map(
                        device,
                        Map::<Word, OfExpert>::words(|x| {
                            x.mul(const { (N::SIZE / B::SIZE) as i32 })
                        }),
                        own_dm.view(),
                    );
                    let held = Routing::hold::<Chips, m![Own]>(device, &base);
                    let ahead = map(
                        device,
                        Map::<Word, OfExpert>::words(|x| x.sub(&held)),
                        own.view(),
                    );
                    let ahead = Routing::hold::<Chips, m![Own]>(device, &ahead);
                    let begun = map(
                        device,
                        Map::<Word, OfExpert>::words(|x| x.sub(1)),
                        base.view(),
                    );
                    let begun = Routing::hold::<Chips, m![Own]>(device, &begun);
                    let spare = Routing::head::<Chips, _, B>(device, &numbers);
                    let numbers = Routing::head::<Chips, _, Block>(device, &numbers);
                    type Alone<E> = Lone<Chips, i32, E>;
                    let lead = reduce(
                        device,
                        Reduce::<
                            { ReduceOp::Max },
                            Alone<m![Block]>,
                            Slices<Packets<m![Block / 8], m![Block % 8]>>,
                        >::dealt::<i32, _, _, _, _, _, _>(|x| {
                            x.rsub(&begun).shr1(31).mul(&ahead)
                        }),
                        numbers.view(),
                    );
                    let lead = contramap::<
                        VrfTensor<i32, Chips, m![2], m![1 # 256], m![Block]>,
                        { Transport::Direct(Tu::Sub) },
                        (),
                        _,
                    >(device, lead.view());
                    let first = view::relabel::<
                        DmTensorView<_, Chips, m![2], m![1 # 256], m![Block]>,
                        _,
                    >(numbers.view());
                    let first =
                        contramap::<Alone<m![Block]>, { Transport::Tdma }, (), _>(device, first);
                    // A block past the last takes an end of Cluster 0's lists (slices 128..256 are always
                    // empty).
                    let at = map(
                        device,
                        Map::<Alone<m![Block]>>::words(|x| {
                            x.add(&lead)
                                .min(const { (Own::SIZE / 2 * N::SIZE / B::SIZE) as i32 - 1 })
                        }),
                        first.view(),
                    );
                    let owner = map(
                        device,
                        Map::<Alone<m![Block]>>::words(|x| {
                            x.sar(const { (N::SIZE / B::SIZE).trailing_zeros() as i32 })
                                .min(const { LOCAL as i32 - 1 })
                        }),
                        at.view(),
                    );
                    let at = map(
                        device,
                        Map::<Alone<m![Block]>>::words(|x| x.mul(const { B::SIZE as i32 * 4 })),
                        at.view(),
                    );
                    let at: OnChips<Chips, i32, m![Block]> = dma(device, &at);
                    let list_c0 = list.view().cluster_tile::<m![2], 1, m![1 # 2]>(0);
                    let list_c0 = view::relabel::<
                        DmTensorView<_, Chips, m![1 # 2], m![HalfOwn], m![N]>,
                        _,
                    >(list_c0);
                    let list: OnChips<Chips, i32, m![HalfOwn, N]> = to_hbm(device, list_c0);
                    let list: OnChips<Chips, i32, m![{ Symbol<ListsOf<N, B>> }, B]> =
                        view::relabel(list);
                    let places = flat_map::<
                        DmTensor<i32, Chips, m![Block / 256], m![Block % 256], m![B]>,
                        Keyed<m![{ Symbol<ListsOf<N, B>> }], m![B]>,
                        _,
                    >(device, (list.view(), at.view()));
                    const ROW: usize = Choice::SIZE.trailing_zeros() as usize;
                    const ROWS: usize = PLACE - (Choice::SIZE - 1);
                    // The filter ends a list with words that are no key. Those take a spare place each of as
                    // many rows as a block has: one place for all of them would take most reads and writes of a
                    // wave.
                    let spare: Places<B> = view::relabel(spare);
                    let spare = map(
                        device,
                        Map::<
                            VrfTensor<i32, Chips, m![Block / 256], m![Block % 256], m![B]>,
                            Packets<m![B / 8], m![B % 8]>,
                        >::words(|x| {
                            x.mul(const { Choice::SIZE as i32 })
                                .add(const { SPARE as i32 })
                        }),
                        spare.view(),
                    );
                    let places =
                        SpanSelect::key_offsets(device, &places, &spare, [KEYED, PLACE, 1]);
                    let rows = SeatedExperts::field(device, &places, [ROWS, ROW, Hidden::SIZE * 2]);
                    let results =
                        SeatedExperts::field(device, &places, [PLACE, 0, Hidden::SIZE * 2]);
                    Self {
                        up: NearPlan::offsets(device, &owner, <UpCodes as M>::SIZE),
                        down: NearPlan::offsets(device, &owner, <DownCodes as M>::SIZE),
                        scales: NearPlan::offsets(device, &owner, <Scales as M>::SIZE * 4),
                        rows: NearPlan::by_seat::<B>(device, rows),
                        results: NearPlan::by_seat::<B>(device, results),
                        last: (blocks::RowPlan::extent::<m![Block], 1, _>(&total)
                            / const { Seat::SIZE })
                        .min(const { Wave::SIZE - 1 }),
                    }
                }
            }

            /// A word for each row of every block.
            type Places<B> = DmTensor<i32, Chips, m![Block / 256], m![Block % 256], m![B]>;

            /// Which rows each of a chip's experts takes.
            struct NearPlan;

            impl NearPlan {
                /// A table's word of each slice.
                fn own_words(
                    device: &mut Device,
                    table: &OnChips<Chips, i32, m![Own, Eight]>,
                ) -> OnExperts<i32, Lane> {
                    let words: OnExperts<i32, m![Eight]> = dma(device, table);
                    view::relabel(words)
                }

                fn word(
                    device: &mut Device,
                    table: &OnChips<Chips, i32, m![Own, Eight]>,
                ) -> Cell<Chips, m![Own]> {
                    let words = NearPlan::own_words(device, table);
                    Routing::hold::<Chips, m![Own]>(device, &words)
                }

                /// Every block's expert times `STRIDE`.
                fn offsets(
                    device: &mut Device,
                    owner: &Lone<Chips, i32, m![Block]>,
                    stride: usize,
                ) -> Offsets {
                    let at = map(
                        device,
                        Map::<Lone<Chips, i32, m![Block]>>::words(|x| x.mul(stride as i32)),
                        owner.view(),
                    );
                    let at: Lone<Chips, i32, m![Wave, Seat]> = view::relabel(at);
                    dma(device, &at)
                }

                fn by_seat<B: AxisName>(
                    device: &mut Device,
                    at: Places<B>,
                ) -> OnChips<Chips, i32, m![Wave, Seat, B]> {
                    let at: OnChips<Chips, i32, m![Block, B]> = dma(device, &at);
                    view::relabel(at)
                }
            }
        }
    }

    pub mod sum {
        //! What a row's experts add up to: the shared expert, the weighted sum of a chip and that of the
        //! chips.

        use super::super::super::{Chips, Hidden};
        use crate::primitives::contract::LaneMode;
        use crate::primitives::order::Lanes as _;
        use crate::tensor::dm;
        use crate::tensor::hbm;
        use crate::tensor::view;
        use core::marker::PhantomData;

        use crate::tensor::prelude::*;

        use super::super::super::moe::route::{Cluster, HalfOf, Lane};
        use super::super::super::moe::{Dm, OnChips, Stored};
        use super::super::super::recurrent::Repeated;
        use super::super::super::transpose::Transpose;
        use super::super::super::weighted::WeightedSum;
        use super::{ByQuarter, Chip, Choice, Mid, PlacesOf, Results, SeatedExperts, TopK, ZERO};
        use crate::primitives::contramap::moves::{dma, put, set};
        use crate::primitives::contramap::{AllGather, AllToAll};
        use crate::primitives::order::Packets;
        use crate::primitives::reduce::Down;
        use crate::primitives::{
            Contract, Keyed, Prefix, Reduce, Transport, contract, contramap, flat_map, reduce,
        };

        /// Features of a slice.
        #[derive(Clone, Debug)]
        pub(super) struct WidthOf<U>(PhantomData<fn() -> U>);

        impl<U: AxisName> AxisName for WidthOf<U> {
            const NAME: Ident = Ident::new("WidthOf");
            const SIZE: usize = if U::SIZE < 64 { 320 } else { U::SIZE * 5 };
        }

        type Width<U> = Symbol<WidthOf<U>>;
        pub(super) type OfHalf<U> = m![U % ({ Symbol<HalfOf<U>> })];
        type OnSums<U> = m![[{ OfHalf<U> }, Hidden / ({ Width<U> })] # 256];
        pub(super) type InSums<U> = m![Hidden % ({ Width<U> })];
        pub(super) type Sums<U, D, E> = DmTensor<D, Chips, Cluster<U>, OnSums<U>, E>;
        pub(super) type SumsVrf<U, E> = VrfTensor<f32, Chips, Cluster<U>, OnSums<U>, E>;

        /// Rows of a slice.
        #[derive(Clone, Debug)]
        pub(super) struct SliceRowsOf<U>(PhantomData<fn() -> U>);

        impl<U: AxisName> AxisName for SliceRowsOf<U> {
            const NAME: Ident = Ident::new("SliceRowsOf");
            const SIZE: usize = if U::SIZE < 16 { 1 } else { U::SIZE / 16 };
        }

        type SliceRows<U> = Symbol<SliceRowsOf<U>>;
        type InFew<U> = m![{ OfHalf<U> } % ({ SliceRows<U> })];
        type OnDown<U> = m![Hidden / 80, { OfHalf<U> } / ({ SliceRows<U> }) # 8];
        /// The shared expert's down projection, eight copies a cluster.
        pub(super) type WholeDown = Dm<Chips, bf16, m![Hidden / 80, 8], m![Hidden % 80, Mid]>;
        pub(super) type DownTrf<U> =
            TrfTensor<bf16, Chips, Cluster<U>, OnDown<U>, m![Hidden % 8], m![Hidden % 80 / 8, Mid]>;

        /// Slices of a row.
        #[derive(Clone, Debug)]
        pub(super) struct PartsOf<U>(PhantomData<fn() -> U>);

        impl<U: AxisName> AxisName for PartsOf<U> {
            const NAME: Ident = Ident::new("PartsOf");
            const SIZE: usize = Hidden::SIZE / WidthOf::<U>::SIZE;
        }

        /// Features of a slice that adds a quarter of them over the chips.
        #[derive(Clone, Debug)]
        pub(super) struct NarrowOf<U>(PhantomData<fn() -> U>);

        impl<U: AxisName> AxisName for NarrowOf<U> {
            const NAME: Ident = Ident::new("NarrowOf");
            const SIZE: usize = WidthOf::<U>::SIZE / 4;
        }

        /// The first rows, up to sixteen, whose places hold zeros.
        #[derive(Clone, Debug)]
        struct ZerosOf<N>(PhantomData<fn() -> N>);

        impl<N: AxisName> AxisName for ZerosOf<N> {
            const NAME: Ident = Ident::new("ZerosOf");
            const SIZE: usize = if N::SIZE < 16 { N::SIZE } else { 16 };
        }

        // # The shared expert

        /// The sum of what the experts of every chip return.
        pub(crate) struct SeatSum;

        impl SeatSum {
            /// The down projection for every group of rows: the switch gives each the eighths that they
            /// land.
            pub(super) fn shared_down<U: AxisName>(
                device: &mut Device,
                weight: WholeDown,
            ) -> DownTrf<U> {
                // Every group of rows takes the same weight.
                let weight: DmTensor<bf16, Chips, Cluster<U>, OnDown<U>, m![Hidden % 80, Mid]> =
                    view::relabel(weight);
                type Lanes = Packets<m![Hidden % 8, Hidden % 80 / 8, Mid / 16], m![Mid % 16]>;
                contramap::<DownTrf<U>, { Transport::Direct(Tu::Sub) }, Lanes, _>(
                    device,
                    weight.view(),
                )
            }

            /// What the shared expert gives every row, in the registers of the sum.
            pub(super) fn shared<U: AxisName>(
                device: &mut Device,
                acts: Stored<'_, Chips, bf16, impl M>,
                down: &DownTrf<U>,
            ) -> SumsVrf<U, InSums<U>> {
                type Outs = m![Hidden % 80 / 8];
                type ByRow<U> = Repeated<
                    m![{ InFew<U> }, Mid / 16],
                    m![Mid % 16],
                    m![{ InFew<U> }, Mid / 16, { Outs }],
                    m![Mid % 16],
                    m![1],
                    m![{ InFew<U> }, { Outs }],
                    m![{ InFew<U> }, { Outs }],
                    m![Hidden % 8],
                >;
                type OnActs<U> = m![32, { OfHalf<U> } / ({ SliceRows<U> }) # 8];
                let acts: DmTensor<bf16, Chips, Cluster<U>, OnActs<U>, m![{ InFew<U> }, Mid]> =
                    dma(device, acts);
                // Every part of the features takes the same rows.
                let acts: DmTensor<bf16, Chips, Cluster<U>, OnDown<U>, m![{ InFew<U> }, Mid]> =
                    view::relabel(acts);
                let sums = contract(
                    device,
                    Contract::<
                        DmTensor<bf16, Chips, Cluster<U>, OnDown<U>, m![{ InFew<U> }, Hidden % 80]>,
                        { Transport::Direct(Tu::Main) },
                        ByRow<U>,
                    >::new(LaneMode::Interleaved),
                    (acts.view(), down, ()),
                );
                let sums = contramap::<Sums<U, bf16, InSums<U>>, { Transport::Tdma }, (), _>(
                    device,
                    sums.view(),
                );
                contramap::<SumsVrf<U, InSums<U>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    sums.view(),
                )
            }

            /// Zeros in the first rows for the choices that other chips serve.
            pub(super) fn clear<N: AxisName>(device: &mut Device, results: &mut Results<N>) {
                type Zeros<N> = Symbol<ZerosOf<N>>;
                type Rest<N> = m![N / ({ Zeros<N> })];
                type First<N> =
                    m![{ Rest<N> } = 1 #{!} ({ Rest<N> }), N % ({ Zeros<N> }), Choice, Hidden];
                type Zero<N> =
                    m![1 #{!} ({ Rest<N> }), N % ({ Zeros<N> }), Choice = 1 #{!} Choice, Hidden];
                let mut zeros: DmTensor<
                    bf16,
                    Chips,
                    m![1 # 2],
                    m![Hidden / 640 # 256],
                    m![N % ({ Zeros<N> }), Hidden % 640],
                > = dm();
                set(
                    device,
                    crate::primitives::contramap::Fill::<0>,
                    zeros.view_mut(),
                );
                let places = view::relabel::<
                    HbmTensorViewMut<_, Chips, m![{ Rest<N> }, N % ({ Zeros<N> }), Choice, Hidden]>,
                    _,
                >(results.view_mut());
                let places = view::tile::<m![Choice], 1, Zero<N>, _>(
                    view::tile::<Rest<N>, 1, First<N>, _>(places, 0),
                    ZERO,
                );
                put(device, zeros.view(), places);
            }

            /// Each row's weighted sum of what its choices gave on this chip, and the shared expert's.
            pub(super) fn combine<U: AxisName, N: AxisName>(
                device: &mut Device,
                results: &Results<N>,
                slots: &OnChips<Chips, i32, m![U, TopK]>,
                odds: Stored<'_, Chips, f32, impl M>,
                term: &SumsVrf<U, InSums<U>>,
            ) -> Sums<U, bf16, InSums<U>> {
                let shares = flat_map::<
                    Sums<U, bf16, m![TopK, { InSums<U> }]>,
                    Keyed<m![{ Symbol<PlacesOf<N>> }], m![Hidden]>,
                    _,
                >(device, (results.view(), slots));

                type Alike<U> = m![[{ OfHalf<U> }, 8 = ({ Symbol<PartsOf<U>> })] # 256];
                let odds: DmTensor<f32, Chips, Cluster<U>, Alike<U>, m![Choice]> =
                    dma(device, odds);
                let odds: Sums<U, f32, m![Choice]> = view::relabel(odds);
                let odds = Transpose::unpack::<8, _, _, _, _, m![Choice]>(device, &odds);
                let odds =
                    view::tile::<m![Choice], 10, m![Choice = 10 # 16, 1 # 8], _>(odds.view(), 0);
                let odds = view::relabel::<
                    DmTensorView<_, Chips, Cluster<U>, OnSums<U>, m![TopK # 16, 1 # 8]>,
                    _,
                >(odds);
                let odds = contramap::<
                    SumsVrf<U, m![TopK, 1 # 8]>,
                    { Transport::Direct(Tu::Sub) },
                    Packets<m![TopK], Lane>,
                    _,
                >(device, odds);
                WeightedSum::sum_choices::<TopK, _, _, _, InSums<U>>(device, &shares, &odds, term)
            }

            /// The chips' sums of the first `waves` waves: each chip adds a quarter of the features, then
            /// all read every quarter.
            pub(super) fn over_chips<W: AxisName, U: AxisName>(
                device: &mut Device,
                own: &OnChips<Chips, bf16, ByQuarter<W, U>>,
                waves: usize,
            ) -> OnChips<Chips, bf16, ByQuarter<W, U>> {
                type Quarter = m![Hidden / 640];
                type Rows<W, U> = m![W, U, Hidden % 640];
                // Of several waves the live ones alone: nothing else runs while the chips trade.
                let parts: HbmTensor<bf16, Quarter, Pair<Chips, Rows<W, U>>> = if const { W::SIZE > 1 }
                {
                    let first = Prefix::<m![W]>::new(waves);
                    contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, AllToAll, _>(
                        device,
                        (own, first),
                    )
                } else {
                    contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, AllToAll, _>(device, own)
                };
                SeatSum::finish_chips::<W, U>(device, parts, waves)
            }

            pub(super) fn finish_chips<W: AxisName, U: AxisName>(
                device: &mut Device,
                parts: HbmTensor<bf16, m![Hidden / 640], Pair<Chips, m![W, U, Hidden % 640]>>,
                waves: usize,
            ) -> OnChips<Chips, bf16, ByQuarter<W, U>> {
                type Quarter = m![Hidden / 640];
                type Rows<W, U> = m![W, U, Hidden % 640];
                type Within<U> = m![Hidden % 640 % ({ Symbol<NarrowOf<U>> })];
                type On<U, E> = DmTensor<
                    bf16,
                    Quarter,
                    Cluster<U>,
                    m![[{ OfHalf<U> }, Hidden % 640 / ({ Symbol<NarrowOf<U>> })] # 256],
                    E,
                >;
                // A chip holds its quarter of all of them, in the chips' order.
                let parts: HbmTensor<bf16, Quarter, m![Chip, W, U, Hidden % 640]> =
                    view::relabel(parts);
                let mut sums: HbmTensor<bf16, Quarter, Rows<W, U>> = hbm();
                for wave in 0..waves {
                    let part = view::tile::<m![W], 1, m![Chip, W = 1 # W, U, Hidden % 640], _>(
                        parts.view(),
                        wave,
                    );
                    let part: On<U, m![Chip, { Within<U> }]> = dma(device, part);
                    type OverChips<U> = Down<
                        Chip,
                        Packets<m![{ Within<U> } / 8, Chip], m![{ Within<U> } % 8]>,
                        m![{ Within<U> } / 8],
                        m![{ Within<U> } % 8],
                    >;
                    let sum = reduce(
                        device,
                        Reduce::<{ ReduceOp::Sum }, On<U, Within<U>>, OverChips<U>>::on(
                            |x| x.fours(),
                            |sum| sum.eights(),
                        ),
                        part.view(),
                    );
                    put(device, sum.view(), SeatedExperts::wave_mut(&mut sums, wave));
                }
                let all: HbmTensor<bf16, m![4], Pair<Quarter, Rows<W, U>>> = if const { W::SIZE > 1 }
                {
                    let first = Prefix::<m![W]>::new(waves);
                    contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, AllGather, _>(
                        device,
                        (&sums, first),
                    )
                } else {
                    contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, AllGather, _>(
                        device,
                        sums.view(),
                    )
                };
                view::relabel(all)
            }
        }

        // # The sum
    }
}

pub mod ple {
    //! The per-token embedding that one layer adds to every residual stream.
    //!
    //! A key a stream scores the stream, the score gates the row's value, and a causal convolution over
    //! the gated values of tokens zero, three, six and nine back adds what the request looked up
    //! before.

    use super::super::{Chips, Feature, Hidden};
    use crate::primitives::contract::LaneMode;
    use crate::primitives::order::Lanes as _;
    use crate::primitives::stage::Stash;
    use crate::tensor::cache::Pool;
    use crate::tensor::hbm;
    use crate::tensor::layout::Cells;
    use crate::tensor::prelude::*;
    use crate::tensor::view;

    use super::super::arithmetic::Pointwise;
    use super::super::recurrent::Repeated;
    use super::super::recurrent::map::Exchange;
    use super::hyper::{
        Cluster, Dm, EPSILON, Each, Gain, Group, GroupOf, HyperConnections, Lanes, OnChips,
        OnStreams, Own, Parts, Rows, Shares, Stream, StreamRows, Streams, Vrf,
    };
    use crate::primitives::contramap::AllGather;
    use crate::primitives::contramap::moves::{dma, put};
    use crate::primitives::order::Packets;
    use crate::primitives::reduce::Along;
    use crate::primitives::zip_with::Interleave;
    use crate::primitives::{
        Contract, Entry, Keyed, Map, Reduce, Transport, ZipWith, contract, contramap, flat_map,
        map, reduce, zip_with,
    };

    axes![
        Past = 16,
        Tap = 4,
        Reach = 272,
        Side = 5,
        In = 2048,
        Eight = 8,
        Share = 640,
        Wave = 1
    ];

    /// A row of every stream.
    pub type Wide = m![Hidden / (Feature), Stream, Hidden % (Feature)];
    /// The last sixteen gated values of a request, a token at its position modulo sixteen.
    pub type PastValues = OnChips<bf16, Pair<m![Past], Wide>>;
    /// [`PastValues`] of a runtime number of requests.
    pub type PastPool = Pool<bf16, Chips, Pair<m![Past], Wide>>;
    /// Byte offsets in the pool of each row's past row nine, six and three tokens back, and of its own.
    pub type Offsets<'a, P, R> = [&'a At<P, R>; 4];
    type At<P, R> = OnChips<i32, m![Cluster, { Group<P> }, R]>;
    /// Byte offsets, in the sixteen tokens before a tile and then the tile's, of what an entry keeps:
    /// for each entry the latest live token whose position it is modulo sixteen.
    pub type Last = OnChips<i32, m![Past]>;
    /// The taps nine, six, three and zero tokens back.
    pub type Taps = m![Tap, Stream, Hidden];

    /// The norms and taps of the lookup.
    pub struct PleLookup<'a> {
        /// Over the root of the width, which scales the score.
        pub norm_key: &'a OnChips<f32, Gain>,
        pub norm_query: &'a OnChips<f32, Gain>,
        pub norm_conv: &'a OnChips<f32, Gain>,
        pub conv1d: &'a OnChips<f32, Taps>,
    }

    /// The projections of the embedding to the four streams' keys, then to the value, in BF16: each of
    /// four chips holds 640 outputs of every side.
    pub struct SharedProjection<'a>(pub &'a OnChips<bf16, m![Side, Share, Hidden]>);

    type Eights<P, R> = Packets<m![R, { Own<P> } / 8], m![{ Own<P> } % 8]>;
    type Pairs<P, R> = Interleave<m![R, { Own<P> } / 8]>;
    type Floats<P, R> = Dm<f32, OnStreams<P>, m![R, { Own<P> }]>;

    impl PleLookup<'_> {
        /// Adds the lookup of one token of each request; keeps the token's gated values in the pool.
        pub fn decode<P: AxisName, R: AxisName>(
            &self,
            device: &mut Device,
            streams: &Streams<P, R>,
            (keys, value): (&Streams<P, R>, Rows<P, R>),
            (pool, [ninth, sixth, third, last]): (&mut PastPool, Offsets<'_, P, R>),
            own: &Lanes<P, R>,
        ) -> Streams<P, R> {
            let (gated, normed) = self.values(device, streams, (keys, value), own);
            let past = [ninth, sixth, third].map(|at| {
                let past = Entry::from_pool(pool, 0);
                flat_map::<Streams<P, R>, Keyed<m![Past], Wide>, _>(device, (past, at))
            });
            let added = self.convolve(
                device,
                (streams, &gated),
                [&past[0], &past[1], &past[2], &normed],
            );
            let joined = StreamRows::join::<P, _, Group<P>, R>(device, &normed);
            let past = Entry::from_pool_mut(pool, 0);
            flat_map::<PastValues, Keyed<m![Past], Wide>, _>(device, (past, last, joined.view()));
            added
        }

        /// [`decode`](Self::decode) of 256 consecutive tokens of the request whose values are `past`,
        /// the first at a multiple of sixteen. The rows of a cluster, group and pass hold them in
        /// order.
        pub fn prefill<P: AxisName, R: AxisName>(
            &self,
            device: &mut Device,
            streams: &Streams<P, R>,
            (keys, value): (&Streams<P, R>, Rows<P, R>),
            (past, last): (&mut PastValues, &Last),
            own: &Lanes<P, R>,
        ) -> Streams<P, R> {
            const { assert!(Cluster::SIZE * GroupOf::<P>::SIZE * R::SIZE == Reach::SIZE - Past::SIZE) };
            type Tokens<P, R> = m![[Cluster, { Group<P> }, R] # Reach, { Wide }];
            let (gated, normed) = self.values(device, streams, (keys, value), own);
            let mut window: OnChips<bf16, Pair<m![Reach], Wide>> = hbm();
            let head = view::tile::<m![Reach], 16, m![Reach = 16 #{!} Reach, { Wide }], _>(
                window.view_mut(),
                0,
            );
            let head =
                view::relabel::<HbmTensorViewMut<_, Chips, m![Past #{!} Reach, { Wide }]>, _>(head);
            put(device, past.view(), head);
            let tile = view::tile::<m![Reach], 256, m![Reach = 256 #{!} Reach, { Wide }], _>(
                window.view_mut(),
                const { Past::SIZE },
            );
            let tile = view::relabel::<
                HbmTensorViewMut<_, Chips, m![[Cluster, { Group<P> }, R] #{!} Reach, { Wide }]>,
                _,
            >(tile);
            StreamRows::store_streams::<P, R, _>(device, &normed, tile);
            let rows = [7, 10, 13].map(|from| -> Streams<P, R> {
                let rows = view::tile::<m![Reach], 256, m![Reach = 256 # Reach, { Wide }], _>(
                    window.view(),
                    from,
                );
                let rows = view::relabel::<HbmTensorView<_, Chips, Tokens<P, R>>, _>(rows);
                StreamRows::land_streams::<P, R, _>(device, rows)
            });
            let added = self.convolve(
                device,
                (streams, &gated),
                [&rows[0], &rows[1], &rows[2], &normed],
            );
            type Kept<P> = DmTensor<
                bf16,
                Chips,
                m![1 # 2],
                m![1 # ({ Group<P> }), { Parts<P> }, Stream],
                m![Past, { Own<P> }],
            >;
            let kept = flat_map::<Kept<P>, Keyed<m![Reach], Wide>, _>(
                device,
                (window.view(), last.view()),
            );
            let kept = StreamRows::join::<P, _, m![1 # ({ Group<P> })], Past>(device, &kept);
            put(device, kept.view(), past.view_mut());
            added
        }

        /// The gated values of every stream, unnormalized and normalized.
        fn values<P: AxisName, R: AxisName>(
            &self,
            device: &mut Device,
            streams: &Streams<P, R>,
            (keys, value): (&Streams<P, R>, Rows<P, R>),
            own: &Lanes<P, R>,
        ) -> (Streams<P, R>, Streams<P, R>) {
            let keys = StreamNorm::norm(device, keys, self.norm_key, own);
            let queries = StreamNorm::norm(device, streams, self.norm_query, own);
            let products = zip_with(
                device,
                ZipWith::<Floats<P, R>, Pairs<P, R>>::eights(|pair| {
                    pair.fours().zip_mul().eights()
                }),
                (keys.view(), queries.view()),
            );
            let score = reduce(
                device,
                Reduce::<{ ReduceOp::Sum }, Shares<P, R>, Along<Hidden, Eights<P, R>, m![R]>>::on(
                    |x| x.fours(),
                    |sum| sum.pad(),
                ),
                products.view(),
            );
            let score = own.total(device, &score);
            // The gate is a sigmoid of `score / sqrt(|score|)`, the root with the score's sign.
            let root = map(
                device,
                Map::<Vrf<P, Each<R>>, Packets<m![R], m![1 # 8]>, { Tu::Sub }>::on(|x| {
                    x.abs().first().add(EPSILON).rsqrt().pad()
                }),
                score.view(),
            );
            let gate = map(
                device,
                Map::<Shares<P, R>, Packets<m![R], m![1 # 8]>>::on(|x| {
                    x.first().mul(&root).sigmoid().pad()
                }),
                score.view(),
            );
            let gate = StreamRows::hold_each::<P, R>(device, &gate);
            let gated = map(
                device,
                Map::<Streams<P, R>, Eights<P, R>>::on(|x| x.fours().mul(&gate).eights()),
                HyperConnections::<P>::expand(value).view(),
            );
            let normed = StreamNorm::norm(device, &gated, self.norm_conv, own);
            (gated, normed)
        }

        /// The streams plus the gated values and the taps over the rows nine, six and three tokens back
        /// and the newest, rounded once.
        fn convolve<P: AxisName, R: AxisName>(
            &self,
            device: &mut Device,
            (streams, gated): (&Streams<P, R>, &Streams<P, R>),
            [ninth, sixth, third, newest]: [&Streams<P, R>; 4],
        ) -> Streams<P, R> {
            let taps = StreamRows::land::<P, f32, _, m![Tap, { Own<P> }]>(device, self.conv1d);
            let taps = [0, 1, 2, 3].map(|at| {
                let tap =
                    view::tile::<m![Tap], 1, m![Tap = 1 # Tap, { Own<P> }], _>(taps.view(), at);
                contramap::<Vrf<P, Own<P>>, { Transport::Direct(Tu::Sub) }, (), _>(device, tap)
            });
            let mut pair = |older: &Streams<P, R>, newer: &Streams<P, R>, at: usize| {
                zip_with(
                    device,
                    ZipWith::<Floats<P, R>, Pairs<P, R>>::eights(|pair| {
                        let pair = pair.fours().mul(&taps[at], ()).mul1((), &taps[at + 1]);
                        pair.zip_add().eights()
                    }),
                    (older.view(), newer.view()),
                )
            };
            let (far, near) = (pair(ninth, sixth, 0), pair(third, newest, 2));
            let sum: Streams<P, R> = Pointwise::add(device, (&far, &near));
            let mixed = map(
                device,
                Map::<Streams<P, R>>::on(|x| x.stash().sigmoid().mul(Stash)),
                sum.view(),
            );
            let update: Floats<P, R> = Pointwise::add(device, (gated, &mixed));
            Pointwise::add(device, (streams, &update))
        }
    }

    impl SharedProjection<'_> {
        /// Projects the first `waves` waves of `B` embedded rows; the others are undefined. The chips
        /// trade every wave at once.
        pub fn forward<W: AxisName, B: AxisName>(
            &self,
            device: &mut Device,
            rows: &OnChips<bf16, m![W, B, Hidden]>,
            waves: usize,
        ) -> OnChips<bf16, m![Hidden / 640, W, Side, B, Hidden % 640]> {
            const { assert!(Chips::SIZE * Share::SIZE == Hidden::SIZE && Hidden::SIZE == 2560) };
            type Cl = m![Share / 320];
            type Sl = m![Share % 320 / 40, Hidden / 80];
            type On<E> = DmTensor<bf16, Chips, Cl, Sl, E>;
            type Outs = m![Side, Share % 40 / 8];
            let weight: On<m![Side, Share % 40, Hidden % 80]> = dma(device, self.0);
            let weight = contramap::<
                TrfTensor<bf16, Chips, Cl, Sl, m![Share % 8], m![{ Outs }, Hidden % 80]>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, weight.view());
            type ByRow<B> = Repeated<
                m![B, Hidden % 80 / 16],
                m![Hidden % 16],
                m![B, Hidden % 80 / 16, { Outs }],
                m![Hidden % 16],
                m![1],
                m![B, { Outs }],
                m![B, { Outs }],
                m![Share % 8],
            >;
            let mut parts: OnChips<bf16, m![W, Side, B, Share]> = hbm();
            for wave in 0..waves {
                let rows = view::tile::<m![W], 1, m![W = 1 # ({ Symbol<W> }), B, Hidden], _>(
                    rows.view(),
                    wave,
                );
                let rows: On<m![B, Hidden % 80]> =
                    StreamNorm::alike::<_, _, m![8, Hidden / 80], _, _, _>(device, rows);
                let part = contract(
                    device,
                    Contract::<
                        DmTensor<
                            bf16,
                            Chips,
                            Cl,
                            m![Share % 320 / 40, B / 4 # 32],
                            m![B % 4, Side, Share % 40],
                        >,
                        { Transport::Direct(Tu::Main) },
                        ByRow<B>,
                    >::then(LaneMode::Interleaved, |x| {
                        x.reduce_slices::<{ ReduceOp::Sum }, _, m![B % 4, { Outs }]>()
                    }),
                    (rows.view(), &weight, ()),
                );
                // Neighbors trade rows for outputs: HBM takes runs of 80 bytes many times slower than
                // of 320.
                let part: DmTensor<
                    bf16,
                    Chips,
                    Cl,
                    m![Share % 320 / 160, B % 4, B / 4 # 32],
                    m![Side, Share % 160],
                > = Exchange::<
                    m![Side, Share % 40 / 8],
                    m![Share % 160 / 40],
                    m![B % 4],
                    m![Share % 8],
                    m![Share % 8 # 16],
                    32,
                >::run(device, &part);
                let place = view::tile::<m![W], 1, m![W = 1 #{!} ({ Symbol<W> }), Side, B, Share], _>(
                    parts.view_mut(),
                    wave,
                );
                put(device, part.view(), place);
            }
            let all = contramap::<
                HbmTensor<bf16, m![4], m![{ Chips }, W, Side, B, Share]>,
                { Transport::Pdma },
                AllGather,
                _,
            >(device, parts.view());
            // Each chip holds what all of them made: the hidden dimension in parts of one chip each.
            let all: HbmTensor<bf16, m![4], m![Hidden / 640, W, Side, B, Hidden % 640]> =
                view::relabel(all);
            view::relabel(all)
        }
    }

    /// The norms of streams beside a looked-up embedding.
    struct StreamNorm;

    impl StreamNorm {
        /// Lands rows on `Copied` slices of both clusters, named as the slices `Sl` that project them.
        fn alike<X: M, Src: M, Copied: Cells, C: M, Sl: Cells, E: Cells>(
            device: &mut Device,
            rows: HbmTensorView<'_, bf16, X, Src>,
        ) -> DmTensor<bf16, X, C, Sl, E> {
            let rows: DmTensor<bf16, X, m![2], Copied, E> = dma(device, rows);
            view::relabel(rows)
        }

        /// Each row and stream over its RMS, times a gain.
        fn norm<P: AxisName, R: AxisName>(
            device: &mut Device,
            rows: &Streams<P, R>,
            gain: &OnChips<f32, Gain>,
            own: &Lanes<P, R>,
        ) -> Streams<P, R> {
            let gain = StreamRows::land::<P, f32, _, Own<P>>(device, gain);
            let gain = contramap::<Vrf<P, Own<P>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                gain.view(),
            );
            let root = own.root(device, rows);
            StreamRows::normalize::<P, R>(device, rows, &root, &gain)
        }
    }
}

pub mod hyper {
    //! Hyper-connections: four residual streams a row, and the gates that read and write them.
    //!
    //! A slice holds one part of one stream's features for the whole step, beside the same features of
    //! the gates' low-rank tables, so a gate moves no rows and changes no slices.

    use super::super::{Chips, Feature, Hidden, Low, Rank};
    use crate::primitives::contract::LaneMode;
    use crate::primitives::contramap::SwitchConfig;
    use crate::primitives::order::Lanes as _;
    use crate::primitives::stage::Stash;
    use crate::tensor::layout::Cells;
    use crate::tensor::view;
    use core::marker::PhantomData;

    use crate::tensor::prelude::*;

    use super::super::arithmetic::Pointwise;
    use super::super::moments::Moments;
    use super::super::recurrent::map::Spread;
    use super::super::recurrent::{GatedDelta, Repeated};
    use crate::primitives::contramap::moves::{dma, put};
    use crate::primitives::order::Packets;
    use crate::primitives::reduce::{Along, Slices};
    use crate::primitives::{Contract, Map, Reduce, Transport, contract, contramap, map, reduce};
    use crate::tensor::layout::SizeOf;

    axes![Stream = 4, Lane = 8];

    pub(crate) const EPSILON: f32 = 1e-6;

    /// Slice groups of a cluster, each with rows of its own, where a slice holds `P` features of one
    /// stream.
    #[derive(Clone, Debug)]
    pub struct GroupOf<P>(PhantomData<fn() -> P>);

    impl<P: AxisName> AxisName for GroupOf<P> {
        const NAME: Ident = Ident::new("GroupOf");
        const SIZE: usize = 256 * P::SIZE / (Hidden::SIZE * Stream::SIZE);
    }

    pub(crate) type Group<P> = Symbol<GroupOf<P>>;
    /// A slice's features.
    pub(crate) type Own<P> = m![Hidden % (P)];
    pub(crate) type Parts<P> = m![Hidden / (P)];

    /// The slices that share a block.
    #[derive(Clone, Debug)]
    pub(crate) struct SplitOf<P>(PhantomData<fn() -> P>);

    impl<P: AxisName> AxisName for SplitOf<P> {
        const NAME: Ident = Ident::new("SplitOf");
        const SIZE: usize = Feature::SIZE / P::SIZE;
    }

    type Split<P> = Symbol<SplitOf<P>>;

    /// The rows of the down projection that one of them holds.
    #[derive(Clone, Debug)]
    pub struct HeldOf<P, L>(PhantomData<fn() -> (P, L)>);

    impl<P: AxisName, L: AxisName> AxisName for HeldOf<P, L> {
        const NAME: Ident = Ident::new("HeldOf");
        const SIZE: usize = L::SIZE / SplitOf::<P>::SIZE;
    }

    type Held<P, L> = m![L % ({ Symbol<HeldOf<P, L>> })];
    type InBlock = m![Hidden % (Feature)];

    axes![Cluster = 2];
    /// Each slice one stream of its group's rows.
    pub(crate) type OnStreams<P> = m![{ Group<P> }, { Parts<P> }, Stream];
    /// The slices of a group alike.
    type Every<P> = m![{ Group<P> }, 256 = ({ Symbol<SizeOf<m![{ Parts<P> }, Stream]>> })];
    /// The slices of a part's streams alike.
    type OnParts<P> = m![{ Group<P> }, { Parts<P> }, 4];
    pub(crate) type Dm<D, Sl, E> = DmTensor<D, Chips, m![Cluster], Sl, E>;
    pub(crate) type Vrf<P, E> = VrfTensor<f32, Chips, m![Cluster], OnStreams<P>, E>;
    /// Each slice its rows of the down projection for one block and stream.
    type OnBlocks<P, L> =
        m![{ Group<P> }, Hidden / (Feature), L / ({ Symbol<HeldOf<P, L>> }), Stream];
    type Trf<P, L, E> = TrfTensor<bf16, Chips, m![Cluster], OnStreams<P>, L, E>;
    pub(crate) type OnChips<D, E> = HbmTensor<D, Chips, E>;
    pub(crate) type Each<R> = m![R, 1 # 8];

    /// `R` rows of each slice group in every stream.
    pub type Streams<P, R> = Dm<bf16, OnStreams<P>, m![R, { Own<P> }]>;
    /// `R` rows of each slice group, on the slices of all their streams.
    pub type Rows<P, R> = Dm<bf16, OnParts<P>, m![R, { Own<P> }]>;
    /// The share of a mixer's output that each stream takes.
    pub type Shares<P, R> = Dm<f32, OnStreams<P>, Each<R>>;

    /// A quarter of one plus the checkpoint's gain: the quarter averages the streams.
    pub type Gain = m![Stream, Hidden];
    /// The checkpoint's down projection by features, and its injection projection behind it.
    pub type Down<L> = m![Stream, Hidden / (Feature), L, { InBlock }];
    /// The checkpoint's up projection, zero past its rank.
    pub type Up<L> = m![Stream, Hidden, L];
    /// For each stream and row, one in the stream's own lane and zero in the others.
    pub type OwnLane<R> = m![Stream, R, Lane];

    /// Flit of a slice's features: 32 where they divide, else 16.
    #[derive(Clone, Debug)]
    struct Flit<A>(PhantomData<fn() -> A>);

    impl<A: AxisName> AxisName for Flit<A> {
        const NAME: Ident = Ident::new("Flit");
        const SIZE: usize = if A::SIZE.is_multiple_of(32) { 32 } else { 16 };
    }

    type Wide = Symbol<Flit<Feature>>;

    /// A stream's own lane among the lanes of all four, for the rows of a pass.
    pub struct Lanes<P: AxisName, R: AxisName> {
        rows: Dm<f32, OnStreams<P>, m![R, Lane]>,
        lane: Vrf<P, m![Lane]>,
    }

    impl<P: AxisName, R: AxisName> Lanes<P, R> {
        pub fn load(device: &mut Device, own: &OnChips<f32, OwnLane<R>>) -> Self {
            let rows: DmTensor<
                f32,
                Chips,
                m![2],
                m![8 = ({ Group<P> }), 256 = ({ Parts<P> }), Stream],
                m![R, Lane],
            > = dma(device, own);
            let rows: Dm<f32, OnStreams<P>, m![R, Lane]> = view::relabel(rows);
            let lane = contramap::<Vrf<P, m![Lane]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                view::tile::<m![R], 1, m![R = 1 # ({ Symbol<R> }), Lane], _>(rows.view(), 0),
            );
            Self { rows, lane }
        }

        /// The value of each stream's own lane.
        fn pick<Src: M>(
            &self,
            device: &mut Device,
            lanes: DmTensorView<'_, f32, Chips, m![Cluster], OnStreams<P>, Src>,
        ) -> Shares<P, R> {
            reduce(
                device,
                Reduce::<
                    { ReduceOp::Sum },
                    Shares<P, R>,
                    Along<Lane, Packets<m![R], m![Lane]>, m![R]>,
                >::on(|x| x.fours().mul(&self.lane), |sum| sum.pad()),
                lanes,
            )
        }

        /// The sum over a row's features of what each slice holds of one stream.
        pub(crate) fn total(&self, device: &mut Device, parts: &Shares<P, R>) -> Shares<P, R> {
            let parts = StreamRows::hold_each::<P, R>(device, parts);
            // Each stream's sum travels in its own lane, so one ring adds those of all four.
            let sums = reduce(
                device,
                Reduce::<
                    { ReduceOp::Sum },
                    Dm<f32, Every<P>, m![R, Lane]>,
                    Slices<Packets<m![R], m![Lane]>>,
                >::before(|x| x.fours().mul(&parts).eights()),
                self.rows.view(),
            );
            let sums: Dm<f32, OnStreams<P>, m![R, Lane]> = view::relabel(sums);
            self.pick(device, sums.view())
        }

        /// One over the RMS of each row and stream.
        pub(crate) fn root(&self, device: &mut Device, streams: &Streams<P, R>) -> Vrf<P, Each<R>> {
            let square: Shares<P, R> = Moments::square_run(device, streams);
            let square = self.total(device, &square);
            map(
                device,
                Map::<Vrf<P, Each<R>>, Packets<m![R], m![1 # 8]>, { Tu::Sub }>::on(|sum| {
                    let mean = sum.first().mul(const { 1.0 / Hidden::SIZE as f32 });
                    mean.add(EPSILON).rsqrt().pad()
                }),
                square.view(),
            )
        }
    }

    /// A gate's weights in data memory. `L` holds the rank, and the shares' rows behind it if any.
    pub struct Gate<P: AxisName, L: AxisName> {
        gain: Vrf<P, Own<P>>,
        down: Dm<bf16, OnBlocks<P, L>, m![{ Held<P, L> }, { InBlock }]>,
        up: Dm<bf16, OnStreams<P>, m![{ Own<P> }, L]>,
    }

    /// The down projection in registers.
    type DownHeld<P, L> = TrfTensor<
        bf16,
        Chips,
        m![Cluster],
        OnBlocks<P, L>,
        m![L % 8],
        m![{ Held<P, L> } / 8, { InBlock }],
    >;
    /// The products of normalized rows with it.
    type ByHeld<P, R, L> = Repeated<
        m![R, { InBlock } / 16],
        m![{ InBlock } % 16],
        m![R, { InBlock } / ({ Wide }), { Held<P, L> } / 8],
        m![{ InBlock } % ({ Wide })],
        m![1],
        m![R, { Held<P, L> } / 8],
        m![R, { Held<P, L> } / 8],
        m![L % 8],
    >;
    /// The up projection in registers.
    type UpHeld<P, L> = Trf<P, m![{ Own<P> } % 8], m![{ Own<P> } / 8, L]>;

    /// The low-rank projection of a pass and one over the RMS of each row and stream.
    struct Scored<P: AxisName, R: AxisName, L: AxisName> {
        low: Dm<f32, OnStreams<P>, m![R, L]>,
        root: Vrf<P, Each<R>>,
    }

    impl<P: AxisName, L: AxisName> Gate<P, L> {
        pub fn load(
            device: &mut Device,
            gain: &OnChips<f32, Gain>,
            down: &OnChips<bf16, Down<L>>,
            up: &OnChips<bf16, Up<L>>,
        ) -> Self {
            let gain = StreamRows::land::<P, f32, _, Own<P>>(device, gain);
            type Copied<P, L> = m![
                8 = ({ Group<P> }),
                Hidden / (Feature),
                L / ({ Symbol<HeldOf<P, L>> }),
                Stream
            ];
            Self {
                gain: contramap::<Vrf<P, Own<P>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    gain.view(),
                ),
                down: {
                    let down: DmTensor<
                        bf16,
                        Chips,
                        m![2],
                        Copied<P, L>,
                        m![{ Held<P, L> }, { InBlock }],
                    > = dma(device, down);
                    view::relabel(down)
                },
                up: StreamRows::land::<P, bf16, _, _>(device, up),
            }
        }

        fn score<R: AxisName>(
            &self,
            device: &mut Device,
            streams: &Streams<P, R>,
            own: &Lanes<P, R>,
        ) -> Scored<P, R, L> {
            // Ahead of the norms, which leave its unit idle.
            let down = contramap::<DownHeld<P, L>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                self.down.view(),
            );
            let root = own.root(device, streams);
            let normed = StreamRows::normalize::<P, R>(device, streams, &root, &self.gain);
            let low = if const { SplitOf::<P>::SIZE == 1 } {
                // A slice's block is its part.
                let normed: Dm<bf16, OnBlocks<P, L>, m![R, { InBlock }]> = view::relabel(normed);
                let low = contract(
                    device,
                    Contract::<
                        Dm<f32, Every<P>, m![R, { Held<P, L> }]>,
                        { Transport::Direct(Tu::Main) },
                        ByHeld<P, R, L>,
                    >::then(LaneMode::Interleaved, |x| {
                        x.reduce_slices::<{ ReduceOp::Sum }, _, m![R, { Held<P, L> } / 8]>()
                    }),
                    (normed.view(), &down, ()),
                );
                view::relabel(low)
            } else {
                Self::shared_low(device, &normed, &down)
            };
            let low = view::relabel(low);
            Scored { low, root }
        }

        /// The low-rank projection where two slices share a block: each takes the features of both,
        /// projects them to its half of the rank, and copies the other's half.
        fn shared_low<R: AxisName>(
            device: &mut Device,
            normed: &Streams<P, R>,
            down: &DownHeld<P, L>,
        ) -> Dm<f32, Every<P>, m![R, L]> {
            const { assert!(SplitOf::<P>::SIZE == 2) };
            type OnBoth<P> = m![{ Group<P> }, Hidden / (Feature), 2, Stream];
            let normed: Dm<bf16, OnBoth<P>, m![R, { InBlock }]> = Spread::<
                m![R, { Own<P> } / 8],
                m![{ Parts<P> } % ({ Split<P> })],
                m![{ Own<P> } % 8],
                m![{ Own<P> } % 8 # 16],
                4,
            >::run(device, normed);
            // Both slices of a block hold the same rows.
            let normed: Dm<bf16, OnBlocks<P, L>, m![R, { InBlock }]> = view::relabel(normed);
            let parts = contract(
                device,
                Contract::<
                    Dm<f32, OnBlocks<P, L>, m![R, { Held<P, L> }]>,
                    { Transport::Direct(Tu::Main) },
                    ByHeld<P, R, L>,
                >::new(LaneMode::Interleaved),
                (normed.view(), down, ()),
            );
            let parts: Dm<f32, OnBoth<P>, m![R, L]> = Spread::<
                m![R, { Held<P, L> } / 8],
                m![L / ({ Symbol<HeldOf<P, L>> })],
                m![L % 8],
                m![L % 8],
                4,
            >::run(device, &parts);
            // Both slices of a block now hold its sums, so the ring adds each twice.
            reduce(
                device,
                Reduce::<
                    { ReduceOp::Sum },
                    Dm<f32, Every<P>, m![R, L]>,
                    Slices<Packets<m![R, L / 8], m![L % 8]>>,
                >::before(|x| x.fours().mul(0.5f32).eights()),
                parts.view(),
            )
        }

        /// The gated mean of the streams.
        fn mean<R: AxisName>(
            &self,
            device: &mut Device,
            streams: &Streams<P, R>,
            scored: &Scored<P, R, L>,
        ) -> Rows<P, R> {
            let up = contramap::<UpHeld<P, L>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                self.up.view(),
            );
            let low = map(
                device,
                Map::<Dm<bf16, OnStreams<P>, m![R, L]>>::on(|x| x.stash().sigmoid().mul(Stash)),
                scored.low.view(),
            );
            type ByFeature<P, R, L> = Repeated<
                m![R, L / 16],
                m![L % 16],
                m![R, L / 32, { Own<P> } / 8],
                m![L % 32],
                m![1],
                m![R, { Own<P> } / 8],
                m![R, { Own<P> } / 8],
                m![{ Own<P> } % 8],
            >;
            let gates = contract(
                device,
                Contract::<
                    Dm<f32, OnStreams<P>, m![R, { Own<P> }]>,
                    { Transport::Direct(Tu::Main) },
                    ByFeature<P, R, L>,
                >::new(LaneMode::Interleaved),
                (low.view(), &up, ()),
            );
            let gated: Dm<f32, OnStreams<P>, m![R, { Own<P> }]> =
                GatedDelta::gated_norm::<false, _, _, _, _, _, _, _, _, _>(
                    device,
                    streams,
                    &gates,
                    &scored.root,
                    &self.gain,
                );
            reduce(
                device,
                Reduce::<
                    { ReduceOp::Sum },
                    Rows<P, R>,
                    Slices<Packets<m![R, { Own<P> } / 8], m![{ Own<P> } % 8]>>,
                >::new(),
                gated.view(),
            )
        }
    }

    /// The residual streams of a model.
    pub struct HyperConnections<P>(PhantomData<fn() -> P>);

    impl<P: AxisName> HyperConnections<P> {
        /// Every stream starts as the embedded rows.
        pub fn expand<R: AxisName>(rows: Rows<P, R>) -> Streams<P, R> {
            view::relabel(rows)
        }

        /// The rows a mixer reads, and the share of its output each stream takes: twice a sigmoid of
        /// the rows of the low-rank projection behind the rank.
        pub fn enter<R: AxisName>(
            device: &mut Device,
            streams: &Streams<P, R>,
            gate: &Gate<P, Low>,
            own: &Lanes<P, R>,
        ) -> (Rows<P, R>, Shares<P, R>) {
            let scored = gate.score(device, streams, own);
            let rows = gate.mean(device, streams, &scored);
            type Blocks = m![Low / 8];
            let share = view::tile::<Blocks, 1, m![R, { Blocks } = 1 # ({ Blocks }), Low % 8], _>(
                scored.low.view(),
                const { Rank::SIZE / 8 },
            );
            let share = view::relabel::<
                DmTensorView<_, Chips, m![Cluster], OnStreams<P>, m![R, 1 # ({ Blocks }), Lane]>,
                _,
            >(share);
            let share = own.pick(device, share);
            let share = map(
                device,
                Map::<Shares<P, R>, Packets<m![R], m![1 # 8]>>::on(|x| {
                    x.first().sigmoid().mul(2.0f32).pad()
                }),
                share.view(),
            );
            (rows, share)
        }

        /// The streams plus each one's share of the mixer's output.
        pub fn exit<R: AxisName>(
            device: &mut Device,
            streams: &Streams<P, R>,
            output: Rows<P, R>,
            shares: &Shares<P, R>,
        ) -> Streams<P, R> {
            let shares = StreamRows::hold_each::<P, R>(device, shares);
            Pointwise::scale_add(device, &Self::expand(output), &shares, streams)
        }

        /// The rows behind the last mixer.
        pub fn collapse<R: AxisName, L: AxisName>(
            device: &mut Device,
            streams: &Streams<P, R>,
            gate: &Gate<P, L>,
            own: &Lanes<P, R>,
        ) -> Rows<P, R> {
            let scored = gate.score(device, streams, own);
            gate.mean(device, streams, &scored)
        }
    }

    /// Parts of a row that a store keeps in one run: as many as end where a burst of 256 bytes does
    /// with their four streams, or the memory would have to read the burst back.
    #[derive(Clone, Debug)]
    pub(crate) struct Run<P>(PhantomData<fn() -> P>);

    impl<P: AxisName> AxisName for Run<P> {
        const NAME: Ident = Ident::new("Run");
        const SIZE: usize = {
            let mut parts = 1;
            while !(P::SIZE * 8 * parts).is_multiple_of(256) {
                parts *= 2;
            }
            parts
        };
    }

    /// The values of a part that travel together: a flit of sixteen where they divide.
    #[derive(Clone, Debug)]
    pub(crate) struct Piece<P>(PhantomData<fn() -> P>);

    impl<P: AxisName> AxisName for Piece<P> {
        const NAME: Ident = Ident::new("Piece");
        const SIZE: usize = if P::SIZE.is_multiple_of(16) { 16 } else { 8 };
    }

    pub(crate) type OfPiece<P> = Symbol<Piece<P>>;

    /// The rows that trade places with the streams of a [`Run`].
    #[derive(Clone, Debug)]
    pub(crate) struct Traded<P>(PhantomData<fn() -> P>);

    impl<P: AxisName> AxisName for Traded<P> {
        const NAME: Ident = Ident::new("Traded");
        const SIZE: usize = Stream::SIZE * Run::<P>::SIZE;
    }

    type OfRun<P> = Symbol<Run<P>>;
    type OfTrade<P> = Symbol<Traded<P>>;
    /// Rows whose slices hold whole runs.
    type Joined<P, C, G, R> = DmTensor<
        bf16,
        Chips,
        C,
        m![{ G }, { Parts<P> } / ({ OfRun<P> }), R % ({ OfTrade<P> })],
        m![
            R / ({ OfTrade<P> }),
            { Parts<P> } % ({ OfRun<P> }) / ({ Split<P> }),
            Stream,
            { InBlock }
        ],
    >;

    /// Rows of several residual streams.
    pub struct StreamRows;

    impl StreamRows {
        /// One value a row in registers.
        pub(crate) fn hold_each<P: AxisName, R: AxisName>(
            device: &mut Device,
            values: &Shares<P, R>,
        ) -> Vrf<P, Each<R>> {
            contramap::<Vrf<P, Each<R>>, { Transport::Direct(Tu::Sub) }, Packets<m![R], m![1 # 8]>, _>(
                device,
                values.view(),
            )
        }

        /// The streams over their RMS, times a gain.
        pub(crate) fn normalize<P: AxisName, R: AxisName>(
            device: &mut Device,
            streams: &Streams<P, R>,
            root: &Vrf<P, Each<R>>,
            gain: &Vrf<P, Own<P>>,
        ) -> Streams<P, R> {
            map(
                device,
                Map::<Streams<P, R>, Packets<m![R, { Own<P> } / 8], m![{ Own<P> } % 8]>>::on(|x| {
                    x.fours().mul(root).mul1(gain).eights()
                }),
                streams.view(),
            )
        }

        /// Rows trade places with the streams of a run, for a store: one in runs of a single stream is
        /// slow.
        #[allow(clippy::type_complexity)]
        pub(crate) fn join<P: AxisName, C: M, G: M, R: AxisName>(
            device: &mut Device,
            rows: &DmTensor<bf16, Chips, C, m![{ G }, { Parts<P> }, Stream], m![R, { Own<P> }]>,
        ) -> Joined<P, C, G, R> {
            type Trade<P, R> = Packets<
                m![R / ({ OfTrade<P> }), { Own<P> } / ({ OfPiece<P> }), { Parts<P> } % ({ OfRun<P> }), Stream],
                m![{ Own<P> } % ({ OfPiece<P> }) # 16],
                m![{ Own<P> } % ({ OfPiece<P> })],
                m![R, { Own<P> } / ({ OfPiece<P> })],
                m![{ Own<P> } % ({ OfPiece<P> }) # 16],
            >;
            let route = SwitchConfig::InterTranspose {
                slice1: const { Traded::<P>::SIZE },
                slice0: 1,
                time0: const { P::SIZE / Piece::<P>::SIZE },
            };
            contramap::<_, { Transport::Switch(Tu::Main) }, Trade<P, R>, _>(
                device,
                (rows.view(), route),
            )
        }

        /// Lands the rows of every stream from where runs hold a row's four streams, as `join` leaves
        /// them: runs of a single stream take twice as long, and the switch splits four rows beside
        /// another load.
        pub fn land_streams<P: AxisName, R: AxisName, E: M>(
            device: &mut Device,
            rows: HbmTensorView<'_, bf16, Chips, E>,
        ) -> Streams<P, R> {
            type Trade<P, R> = Packets<
                m![R / 4, { Own<P> } / 16, R % 4],
                m![{ Own<P> } % 16],
                m![{ Own<P> } % 16],
                m![R / 4, Stream, { Own<P> } / 16],
                m![{ Own<P> } % 16],
            >;
            let rows: Dm<
                bf16,
                m![{ Group<P> }, { Parts<P> }, R % 4],
                m![R / 4, Stream, { Own<P> }],
            > = dma(device, rows);
            let route = SwitchConfig::InterTranspose {
                slice1: Stream::SIZE,
                slice0: 1,
                time0: const { P::SIZE / 16 },
            };
            contramap::<Streams<P, R>, { Transport::Switch(Tu::Sub) }, Trade<P, R>, _>(
                device,
                (rows.view(), route),
            )
        }

        /// Stores the rows of every stream as [`land_streams`](Self::land_streams) reads them.
        pub fn store_streams<P: AxisName, R: AxisName, E: M>(
            device: &mut Device,
            rows: &Streams<P, R>,
            place: HbmTensorViewMut<'_, bf16, Chips, E>,
        ) {
            let joined = StreamRows::join::<P, _, Group<P>, R>(device, rows);
            put(device, joined.view(), place);
        }

        /// Lands a table on the slices of its features and stream, in every group of both clusters.
        pub(crate) fn land<P: AxisName, D: MaterializableScalar, Src: M, E: Cells>(
            device: &mut Device,
            table: &OnChips<D, Src>,
        ) -> Dm<D, OnStreams<P>, E> {
            let table: DmTensor<D, Chips, m![2], m![8 = ({ Group<P> }), { Parts<P> }, Stream], E> =
                dma(device, table);
            view::relabel(table)
        }
    }
}

/// The most rows of a step that decodes in one pass of a few rows a slice group.
pub const fn few() -> usize {
    PassOf::<Narrow, Rows16>::SIZE
}
