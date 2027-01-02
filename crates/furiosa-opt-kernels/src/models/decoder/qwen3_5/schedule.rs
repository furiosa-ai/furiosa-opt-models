//! A launch's rows from their tokens to the next ones, over two chips with channel-scaled FP8
//! weights.
//!
//! One loop runs the periods of the layers. Registers and SRAM bound the rows that a layer takes at
//! once, so inside it a period picks its mapping from the rows that live: one, 16 or 128 requests
//! of a decode, or 32, 256 or 1024 rows of a prompt.

#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use crate::tensor::hbm;
use crate::tensor::layout::Cells;
use crate::tensor::view;
use crate::tensor::view::Alias;
use core::marker::PhantomData;

use crate::tensor::prelude::*;

use self::arithmetic::Pointwise;
use self::ffn::few::{Ahead, NormRows, Partial, Reducing, Row};
use self::ffn::map::{HalfOut, Weights};
use self::ffn::paired::{Added, Half64, OutWeights, Rows as PairedRows};
use self::ffn::tile::RowTile;
use self::ffn::wide::{Four, Tile};
use self::ffn::{few, paired, wide};
use self::gqa::{
    B8Entries, B8LengthsHbm, B8SeenHbm, BatchReads, Cluster2, D128Entries, D128LengthsHbm,
    D128SeenHbm, GroupedQuery, Half128, One, OneRow, Pass16, Pf256BiasHbm, Pf256TilesHbm,
    PfBiasHbm, Prefill1k, Row8, Row16, RowCl, RowSl, Rows4, SeenHbm, Spans, SpansHbm, Wave8,
    Wave128, Wave256, Wave512,
};
use self::heads::{Gated, KeyedHeads, QueryKey, RotHbm};
use self::per_chip::ChipRows;
use self::readout::ChipHead;
use self::recurrent::BlockSolve;
use self::recurrent::decode::TokenStep;
use self::recurrent::entry::{H512, P4Res};
use self::recurrent::lot::{Eight, Inputs, Lot};
use self::recurrent::many::{Each, Lots};
use self::recurrent::map::{Dk, Dv, Part, StateRow};
use self::recurrent::memory::{PastRow, Seat, Seats};
use self::recurrent::prefill::{
    ChunkSolve, OneSetupSl, P1kInputs, P32Inputs, P256Inputs, SetupSl8, TailHbm, WaveSetupSl,
    WyMasks, WyMasksHbm, WyScalarDm,
};
use self::recurrent::proj::{
    BaActDm, Block256, DeltaProjection, Entry, Halfway128, Halfway256, OneGate, RowEntry, Rows128,
    SmallPass, WideProjection,
};
use self::recurrent::token::{Landed, OneToken};
use self::recurrent::{lot, many, memory};
use self::score::Head as Scorer;
use super::{
    ATTN_LAYERS, AttnLayer, Chips, DELTA_LAYERS, DeltaLayer, Expand, ForCausalLM, Groups, Head,
    Hidden, KHead, KvHead, Layers, Output, PERIODS, QHead, Qgkv, Qkvz, Reduce, Rep, Rotated,
    Vocabulary,
};
use crate::primitives::contramap::moves::{dma, put};
use crate::tensor::cache::{Block, Blocks, Layer};
use crate::tensor::memory::{Depth, Dram, Memory as Held};
use crate::tensor::quantization::{Quantization, Scaled};
use crate::tensor::scalar::Index;
use crate::{Module, Scheduled};

axes![
    MaxRows = 1024,
    SmallRows = 8,
    Pad16 = 16,
    Small32Rows = 32,
    Half64Ax = 64,
    ShardRows1k = 512,
    Blk1 = 1,
    Blk2 = 2,
    Blk8 = 8,
    Cap4 = 4,
    Cap16 = 16,
    Cap64 = 64,
    Entries = 65536,
    Owner = 2,
    Windows = 16,
    Blank = 1310720, // half a chip's rows
];

/// As many zeros as half of a chip's rows hold.
pub type Zeros = HbmTensor<bf16, C2, m![Blank]>;

pub(crate) type C2 = Chips;
pub(crate) type HalfHidden = HalfOut<Hidden>;
pub(crate) type Half256 = Block256;
pub(crate) type Blk4 = Four;
pub(crate) type ShardRows = Rows128;

pub type HiddenHbm = HbmTensor<bf16, C2, m![ShardRows1k, Hidden]>;
pub type KvBlocks = Blocks<KvHead, Head, Block, bf16, C2>;
/// What the recurrent layers keep of the requests.
pub type Memory = memory::Memory<C2, KHead, Rep>;
/// A table of each chip's rows in turn.
pub type PerChip = HbmTensor<i32, C2, m![Owner, ShardRows1k]>;

/// Byte offsets of the entries that requests `W` read and write.
#[derive(DeviceSend)]
pub struct Offsets<W: M> {
    pub read: HbmTensor<i32, C2, W>,
    pub write: HbmTensor<i32, C2, W>,
}

impl<W: M> Offsets<W> {
    pub(crate) fn lend(&self) -> memory::Offsets<'_, C2, W> {
        memory::Offsets {
            read: &self.read,
            write: &self.write,
        }
    }
}

/// Where the requests of a step lie in a recurrent layer's range. One table of each kind holds the
/// offsets of every form; a row without a request of its own repeats another one.
#[derive(DeviceSend)]
pub struct DeltaTables {
    /// The entry that a step of one request reads, and the one it writes.
    pub seat: (Index<C2>, Index<C2>),
    /// Whether the request's entry starts from zero.
    pub fresh: Index<C2>,
    pub rows_16: Offsets<m![Lot]>,
    pub rows_128: Offsets<m![Lots, Each]>,
    pub states_16: [Offsets<m![Eight]>; 2],
    pub states_128: Offsets<m![Lots, Each]>,
}

/// The block row each row fills, and the blocks each row or window of rows reads.
#[derive(DeviceSend)]
pub struct KvTables {
    pub slots_8: HbmTensor<i32, C2, m![Wave8]>,
    pub slots_16: HbmTensor<i32, C2, m![Row16]>,
    pub slots_32: HbmTensor<i32, C2, m![Small32Rows]>,
    pub slots_128: HbmTensor<i32, C2, m![Wave128]>,
    pub slots_256: HbmTensor<i32, C2, m![Wave256]>,
    pub slots_1k: HbmTensor<i32, C2, m![MaxRows]>,
    pub b16_entries: HbmTensor<i32, C2, B8Entries>,
    pub d128_entries: HbmTensor<i32, C2, D128Entries>,
    pub spans: SpansHbm<C2>,
}

/// What the rows' positions decide.
#[derive(DeviceSend)]
pub struct DeviceContext {
    /// One for each of a prompt's rows, and zero for each past its end.
    pub live: HbmTensor<f32, C2, m![MaxRows]>,
    pub tail_qk: TailHbm<C2>,
    pub tail_v: TailHbm<C2>,
    pub rot_8: Turns<One, Wave8>,
    pub rot_16: Turns<One, Row16>,
    pub rot_32: Turns<One, Small32Rows>,
    pub rot_128: Turns<One, Wave128>,
    pub rot_256: Turns<One, Wave256>,
    pub rot_1k: Turns<Cluster2, Wave512>,
    pub b16_lengths: B8LengthsHbm<C2>,
    pub b16_seen: B8SeenHbm<C2>,
    pub d128_lengths: D128LengthsHbm<C2>,
    pub d128_seen: D128SeenHbm<C2>,
    pub pf256_bias: Pf256BiasHbm<C2>,
    pub pf256_tiles: Pf256TilesHbm<C2>,
    pub pf1k_bias: PfBiasHbm<C2>,
}

/// The rotation of `Waves` waves of `Wave` rows, low then high.
pub(super) type Turns<Waves, Wave> = (
    RotHbm<C2, Waves, Wave, Rotated>,
    RotHbm<C2, Waves, Wave, Rotated>,
);

/// What every step reads alike.
#[derive(DeviceSend)]
pub struct Constants {
    pub inv_sqrt_dk: HbmTensor<f32, C2, m![1 # 8]>,
    pub neg_one: HbmTensor<f32, C2, m![1 # 8]>,
    pub epsilon: HbmTensor<f32, C2, m![1 # 8]>,
    pub masks: WyMasksHbm<C2>,
    pub biases: SeenHbm<C2>,
    /// What a layer has not added yet, and an entry that no row reached.
    pub zeros: Zeros,
}

/// A launch's rows and where their requests lie.
#[derive(DeviceSend)]
pub struct Input {
    /// Whether each row is a request's next token, or all are one request's prompt.
    pub decode: Index<C2>,
    /// The rows that the step runs, the first ones of what its mapping holds: 1, up to 16 or up to
    /// 128 of a decode, and up to 32, 256 or 1024 of a prompt.
    pub live: Index<C2>,
    /// Windows of positions that the rows of a decode, or of a short prompt, see; for one row,
    /// those of an eighth of its positions.
    pub windows: Index<C2>,
    /// Windows of 512 positions that 256 or 1024 rows of a prompt read, from its first position to
    /// the last one the launch has room for.
    pub spans: Index<C2>,
    /// Rows a chip holds, up to the last live one.
    pub held: Index<C2>,
    /// Each chip's rows' tokens.
    pub tokens: PerChip,
    /// The most rows a chip selects, and each chip's selected rows among its own.
    pub selected: (Index<C2>, PerChip),
    pub delta: DeltaTables,
    pub kv: KvTables,
    pub context: DeviceContext,
}

impl<'a> Module<(&'a Input, &'a Constants, &'a mut KvBlocks, &'a mut Memory)>
    for Scheduled<ForCausalLM>
{
    /// The tokens that follow each chip's selected rows, chip by chip; the ones past them are
    /// unspecified.
    type Output = PerChip;

    const TOPOLOGY: Topology = Topology { chips: 2, pes: 8 };

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, constants, kv, memory): (
            &'a Input,
            &'a Constants,
            &'a mut KvBlocks,
            &'a mut Memory,
        ),
    ) -> PerChip {
        let model = &self.0.model;
        let backbone = &model.0;
        let table = backbone.embed_tokens.weight.held();
        let held = input.held.extent::<m![{ Symbol<ShardRows1k> }]>();
        let rows = ChipRows::embed::<2, _, _, _, _, _>(device, table, &input.tokens, held);
        let caches = Caches { kv, memory };
        let hidden = Periods::run_layers(device, &backbone.layers, input, constants, caches, rows);
        let (count, selected) = &input.selected;
        let count = count.extent::<m![{ Symbol<ShardRows1k> }]>();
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

struct Env<'a> {
    d: &'a DeltaLayer<(Depth<DELTA_LAYERS>, Dram)>,
    a: &'a AttnLayer<(Depth<ATTN_LAYERS>, Dram)>,
    slots: &'a DeltaTables,
    tables: &'a KvTables,
    ctx: &'a DeviceContext,
    all: &'a Constants,
}

/// The caches a step reads and writes, each layer's range after the previous one's.
struct Caches<'a> {
    kv: &'a mut KvBlocks,
    memory: &'a mut Memory,
}

/// [`Caches`] with the entries of a layer's range in each, and those of a step's one request.
struct Pools<'a> {
    caches: Caches<'a>,
    blocks: usize,
    entries: usize,
    seat: (usize, usize),
}

impl Pools<'_> {
    #[inline]
    fn kv(&mut self, layer: usize) -> Layer<&mut KvBlocks> {
        Layer {
            blocks: &mut *self.caches.kv,
            entry: layer * self.blocks,
        }
    }

    #[inline]
    fn seat(&mut self, layer: usize) -> Seat<'_, C2, KHead, Rep> {
        Seat {
            memory: &mut *self.caches.memory,
            first: layer * self.entries,
            read: self.seat.0,
            write: self.seat.1,
        }
    }

    #[inline]
    fn seats(&mut self, layer: usize) -> Seats<'_, C2, KHead, Rep> {
        Seats {
            memory: &mut *self.caches.memory,
            first: layer * self.entries,
        }
    }

    /// Clears the entry of a request that caches nothing yet, which it then reads.
    fn clear(&mut self, dev: &mut Device, zeros: &Zeros, layers: usize) {
        for layer in 0..layers {
            let mut seat = self.seat(layer);
            put(
                dev,
                Periods::first_of::<StateRow<KHead, Rep>>(zeros),
                seat.state_mut(),
            );
            let at = seat.first + seat.write;
            let into = seat.memory.rows[at].view_mut();
            put(dev, Periods::first_of::<PastRow<KHead>>(zeros), into);
        }
    }
}

impl<'a> Env<'a> {
    #[inline]
    fn d_in(&self, i: usize) -> Alias<'_, HbmTensor<bf16, C2, m![Hidden]>> {
        Depth::layer(self.d.input_layernorm.weight.held(), i)
    }
    #[inline]
    fn a_in(&self, i: usize) -> Alias<'_, HbmTensor<bf16, C2, m![Hidden]>> {
        Depth::layer(self.a.input_layernorm.weight.held(), i)
    }
    /// What up to 32 rows read, or one row in eight parts.
    #[inline]
    fn reads_16(&self) -> BatchReads<'a, C2, Half128> {
        BatchReads {
            entries: &self.tables.b16_entries,
            lengths: &self.ctx.b16_lengths,
            seen: (&self.all.biases, &self.ctx.b16_seen),
        }
    }
    #[inline]
    fn qkv(&self, i: usize) -> Alias<'_, Weights<Qgkv, C2>> {
        Periods::lw(&self.a.self_attn.qkv, i)
    }
    #[inline]
    fn d_tail(&self, i: usize) -> Tail<'_> {
        Tail {
            output: Periods::lw(&self.d.self_attn.out_proj, i),
            gain: Depth::layer(self.d.post_attention_layernorm.weight.held(), i),
            expand: Periods::lw(&self.d.mlp.gate_proj, i),
            reduce: Periods::lw(&self.d.mlp.fc2, i),
        }
    }
    #[inline]
    fn a_tail(&self, i: usize) -> Tail<'_> {
        Tail {
            output: Periods::lw(&self.a.self_attn.o_proj, i),
            gain: Depth::layer(self.a.post_attention_layernorm.weight.held(), i),
            expand: Periods::lw(&self.a.mlp.gate_proj, i),
            reduce: Periods::lw(&self.a.mlp.fc2, i),
        }
    }
    #[inline]
    fn rot<W: AxisName, Tw: AxisName, Wave: AxisName, Half: AxisName>(
        &self,
        dev: &mut Device,
        p: usize,
        turns: &Turns<Tw, Wave>,
        q: HbmTensor<bf16, C2, impl Cells>,
        k: HbmTensor<bf16, C2, impl Cells>,
    ) -> Heads<Wave, Half> {
        let gains = (
            Depth::layer(self.a.self_attn.q_norm.weight.held(), p),
            Depth::layer(self.a.self_attn.k_norm.weight.held(), p),
        );
        Heads::<Wave, Half>::land::<W, Tw, Wave>(
            dev,
            (&gains.0, &gains.1),
            (&turns.0, &turns.1),
            (&view::relabel(q), &view::relabel(k)),
        )
    }
}

/// Queries and keys of a wave on their way to their turns.
type Heads<Wave, Half> =
    QueryKey<C2, QHead, KvHead, Head, Rotated, RowCl<Wave, Half>, RowSl<Wave, Half>>;
/// What a wave attended to, on its way through its gate.
type Gates<Wave, Half> = Gated<C2, QHead, Head, RowCl<Wave, Half>, RowSl<Wave, Half>>;

/// What follows the mixer of either kind of layer.
struct Tail<'a> {
    output: Alias<'a, Weights<Output, C2>>,
    gain: Alias<'a, HbmTensor<bf16, C2, m![Hidden]>>,
    expand: Alias<'a, Weights<Expand, C2>>,
    reduce: Alias<'a, Weights<Reduce, C2>>,
}

impl Tail<'_> {
    #[inline]
    fn few<R: AxisName, P: AxisName, T: AxisName>(
        &self,
        dev: &mut Device,
        x: HbmTensor<bf16, C2, impl Cells>,
        r: NormRows<R>,
        ahead: Option<Ahead<R>>,
        n: usize,
    ) -> Reducing<R, T> {
        let mlp = (&*self.gain, &*self.expand, &*self.reduce);
        few::ShortRows::back::<R, P, T>(dev, &view::relabel(x), r, &self.output, ahead, mlp, n)
    }
    #[inline]
    fn half(
        &self,
        dev: &mut Device,
        mixed: (paired::MixedCodes128, paired::MixedScales128),
        r: RowTile<Half64>,
        ow: OutWeights,
    ) -> (Row<Half64>, [Added<Half64>; 2], [Added<Half64>; 2]) {
        let mlp = (&*self.expand, &*self.reduce);
        paired::PairedRows::back128(dev, (&mixed.0, &mixed.1), r, ow, &self.gain, mlp)
    }
    #[inline]
    fn pair(
        &self,
        dev: &mut Device,
        mc: HbmTensor<f8e4m3, C2, impl Cells>,
        ms: HbmTensor<f32, C2, impl Cells>,
        r: RowTile<PairedRows>,
        ow: OutWeights,
    ) -> (
        Row<PairedRows>,
        [Added<PairedRows>; 2],
        [Added<PairedRows>; 2],
    ) {
        let mlp = (&*self.expand, &*self.reduce);
        paired::PairedRows::back(
            dev,
            (&view::relabel(mc), &view::relabel(ms)),
            r,
            ow,
            &self.gain,
            mlp,
        )
    }
    #[inline]
    fn wide(
        &self,
        dev: &mut Device,
        mc: HbmTensor<f8e4m3, C2, impl Cells>,
        ms: HbmTensor<f32, C2, impl Cells>,
        r: HbmTensor<bf16, C2, impl Cells>,
    ) -> (wide::Residual, [wide::Added; 2], [wide::Added; 2]) {
        let (out, mlp) = (&*self.output, (&*self.expand, &*self.reduce));
        wide::WideRows::back(
            dev,
            (&view::relabel(mc), &view::relabel(ms)),
            &view::relabel(r),
            out,
            &self.gain,
            mlp,
        )
    }
}

/// The first pass of a projection of one row.
type OnePass<P> = SmallPass<P, Pad16>;

type Few<R> = (Row<R>, Partial<R>);
type Halved<R> = (Row<R>, [Added<R>; 2], [Added<R>; 2]);
type Wide = (P4Res, [H512; 2], [H512; 2]);

/// The rows between two layers, in the one layout that a launch fills.
struct Carried {
    one: Few<SmallRows>,
    few: Few<Small32Rows>,
    short: Few<Small32Rows>,
    many: Halved<Half64>,
    block: Halved<PairedRows>,
    wide: Wide,
}

impl Carried {
    /// `hidden`, to which no layer has added yet.
    #[inline]
    fn open(dev: &mut Device, launch: &Launch, hidden: &HiddenHbm, zeros: &Zeros) -> Self {
        macro_rules! blanks {
            () => {
                (hbm(), [hbm(), hbm()], [hbm(), hbm()])
            };
        }
        macro_rules! halved {
            ($cap:ty) => {
                (
                    Periods::head::<$cap, _, _>(dev, hidden),
                    [Periods::blank(dev, zeros), Periods::blank(dev, zeros)],
                    [Periods::blank(dev, zeros), Periods::blank(dev, zeros)],
                )
            };
        }
        let mut c = Self {
            one: (hbm(), hbm()),
            few: (hbm(), hbm()),
            short: (hbm(), hbm()),
            many: blanks!(),
            block: blanks!(),
            wide: blanks!(),
        };
        let live = launch.live;
        if launch.decode {
            if live == 1 {
                c.one = (
                    Periods::head::<Cap64, _, _>(dev, hidden),
                    Periods::blank(dev, zeros),
                );
            } else if live <= Row16::SIZE {
                c.few = (
                    Periods::head::<Cap16, _, _>(dev, hidden),
                    Periods::blank(dev, zeros),
                );
            } else {
                c.many = halved!(Wave8);
            }
        } else if live <= Small32Rows::SIZE {
            c.short = (
                Periods::head::<Cap16, _, _>(dev, hidden),
                Periods::blank(dev, zeros),
            );
        } else if live <= Wave256::SIZE {
            c.block = halved!(Cap4);
        } else {
            c.wide = halved!(Blk1);
        }
        c
    }

    /// The rows with what the last layer adds to them.
    #[inline]
    fn close(self, dev: &mut Device, launch: &Launch) -> HiddenHbm {
        let live = launch.live;
        if launch.decode {
            if live == 1 {
                Periods::finish_pair::<SmallRows, Cap64>(dev, &self.one)
            } else if live <= Row16::SIZE {
                Periods::finish_pair::<Small32Rows, Cap16>(dev, &self.few)
            } else {
                Periods::finish_halves::<Half64, Wave8, Blk1>(dev, &self.many)
            }
        } else if live <= Small32Rows::SIZE {
            Periods::finish_pair::<Small32Rows, Cap16>(dev, &self.short)
        } else if live <= Wave256::SIZE {
            Periods::finish_halves::<PairedRows, Cap4, Blk1>(dev, &self.block)
        } else {
            Periods::finish_blocks_512(dev, &self.wide)
        }
    }
}

/// The rows of a launch and what they see.
struct Launch {
    decode: bool,
    live: usize,
    windows: usize,
    spans: usize,
}

/// E4M3 codes under a scale for every output channel, in the memory `X`.
type PerChannel<C, S, X> = Scaled<
    <X as Held>::Tensor<f8e4m3, C2, C>,
    <X as Held>::Tensor<f32, C2, S>,
    { Quantization::Fp8Channel },
>;

type OneSl = OneSetupSl<KHead, Rep>;
type EightSl = SetupSl8<KHead, Rep>;
type Masks<Sl> = WyMasks<C2, KHead, Sl>;
type WyScalar<Sl> = WyScalarDm<C2, KHead, Sl>;

/// The periods of the stack, and what a launch runs around them.
struct Periods;

impl Periods {
    /// Heads `H` normalized by `gain`, then turned by their rows' positions.
    #[inline]
    fn turned<H: AxisName, W: AxisName, Tw: AxisName, Wave: AxisName, Half: AxisName>(
        dev: &mut Device,
        gain: &HbmTensor<f32, C2, m![Head]>,
        (low, high): &Turns<Tw, Wave>,
        heads: HbmTensor<bf16, C2, impl Cells>,
    ) -> HbmTensor<bf16, C2, m![Tw, Wave, H, Head]> {
        type Cl<Wave, Half> = RowCl<Wave, Half>;
        type Sl<Wave, Half> = RowSl<Wave, Half>;
        KeyedHeads::norm_rotate::<C2, Head, Rotated, H, W, Tw, Wave, Cl<Wave, Half>, Sl<Wave, Half>>(
            dev,
            gain,
            low,
            high,
            &view::relabel(heads),
        )
    }

    #[inline]
    fn lw<C: M + 'static, S: M + 'static, const N: usize>(
        w: &PerChannel<C, S, (Depth<N>, Dram)>,
        i: usize,
    ) -> Alias<'_, PerChannel<C, S, Dram>> {
        Depth::tree::<PerChannel<C, S, Dram>>(w, i)
    }

    #[inline]
    fn head<Cap: AxisName, Dst: Cells, D: MaterializableScalar>(
        dev: &mut Device,
        src: &HbmTensor<D, C2, impl Cells>,
    ) -> HbmTensor<D, C2, Dst> {
        let parts: HbmTensorView<'_, D, C2, Pair<Symbol<Cap>, Dst>> = view::relabel(src.view());
        let mut out = hbm::<D, C2, Dst>();
        let first = view::tile::<m![Cap], 1, Pair<m![1 # Cap], Dst>, _>(parts, 0);
        put(dev, first, out.view_mut());
        out
    }

    /// The marks of the first `1 / Cap` of a launch's rows.
    fn first_rows<Cap: AxisName, E: M + 'static>(
        live: &HbmTensor<f32, C2, m![MaxRows]>,
    ) -> Alias<'_, HbmTensor<f32, C2, E>> {
        view::alias_tile::<m![Cap], 1, E, E, _, _, _>(live, 0)
    }

    #[inline]
    fn wy_scalars<Sl: Cells>(
        dev: &mut Device,
        ctx: &Constants,
    ) -> (WyScalarDm<C2, KHead, Sl>, WyScalarDm<C2, KHead, Sl>) {
        let inv_b: DmTensor<f32, C2, m![2], m![256], m![1 # 8]> = dma(dev, &ctx.inv_sqrt_dk);
        let neg_b: DmTensor<f32, C2, m![2], m![256], m![1 # 8]> = dma(dev, &ctx.neg_one);
        (view::relabel(inv_b), view::relabel(neg_b))
    }

    #[inline]
    fn finish_pair<R: AxisName, Cap: AxisName>(
        dev: &mut Device,
        (res, pair): &Few<R>,
    ) -> HiddenHbm {
        type Dm<R> = DmTensor<
            bf16,
            C2,
            m![Hidden / 2560],
            m![[R, Hidden % 2560 / 320] # 256],
            m![Hidden % 320],
        >;
        let own: Dm<R> = dma(dev, (pair, 0usize));
        let peer: Dm<R> = dma(dev, (pair, 1usize));
        let rows: Dm<R> = dma(dev, res);
        let sum = Pointwise::sum3(dev, &own, &peer, &rows);
        let mut out = hbm::<bf16, C2, Pair<Symbol<Cap>, m![R, Hidden]>>();
        let dst =
            view::tile::<m![Cap], 1, Pair<m![1 #{!} Cap], m![R, Hidden]>, _>(out.view_mut(), 0);
        put(dev, sum.view(), dst);
        view::relabel(out)
    }

    #[inline]
    fn finish_halves<R: AxisName, Cap: AxisName, E: AxisName>(
        dev: &mut Device,
        (res, [o0, o1], [p0, p1]): &Halved<R>,
    ) -> HiddenHbm {
        type Sl<R, E> = m![R % (R / 2) / ({ Symbol<E> }) # 64, HalfHidden / 640];
        type Dm<D, R, E> =
            DmTensor<D, C2, m![R / (R / 2)], Sl<R, E>, m![R % ({ Symbol<E> }), HalfHidden % 640]>;
        type Sp<R> = Pair<m![R], Pair<m![Blk2], m![HalfHidden]>>;
        type TIn<R> = Pair<m![R], Pair<m![1 # Blk2], m![HalfHidden]>>;
        type TOut<R> = Pair<m![R], Pair<m![1 #{!} Blk2], m![HalfHidden]>>;
        let mut out = hbm::<bf16, C2, Sp<R>>();
        let mut half = |dev: &mut Device, h: usize, own: &Added<R>, peer: &Added<R>| {
            let a: Dm<bf16, R, E> = dma(dev, own);
            let b: Dm<bf16, R, E> = dma(dev, peer);
            let rows: HbmTensorView<'_, bf16, C2, Sp<R>> = view::relabel(res.view());
            let r: Dm<bf16, R, E> = dma(dev, view::tile::<m![Blk2], 1, TIn<R>, _>(rows, h));
            let m: Dm<f32, R, E> = Pointwise::add(dev, (&a, &b));
            let sum: Dm<bf16, R, E> = Pointwise::add(dev, (&r, &m));
            put(
                dev,
                sum.view(),
                view::tile::<m![Blk2], 1, TOut<R>, _>(out.view_mut(), h),
            );
        };
        half(dev, 0, o0, p0);
        half(dev, 1, o1, p1);
        let out: HbmTensor<bf16, C2, m![R, Hidden]> = view::relabel(out);
        let mut full = hbm::<bf16, C2, Pair<Symbol<Cap>, m![R, Hidden]>>();
        let dst =
            view::tile::<m![Cap], 1, Pair<m![1 #{!} Cap], m![R, Hidden]>, _>(full.view_mut(), 0);
        put(dev, out.view(), dst);
        view::relabel(full)
    }

    #[inline]
    fn finish_blocks_512(dev: &mut Device, (res, [o0, o1], [p0, p1]): &Wide) -> HiddenHbm {
        type Dm =
            DmTensor<bf16, C2, m![Tile / 64], m![Tile % 64, Hidden / 1280], m![Hidden % 1280]>;
        type Halves<'a> = HbmTensorView<'a, bf16, C2, m![Blk2, Tile, Hidden]>;
        type Quarters<'a> = HbmTensorView<'a, bf16, C2, m![Blk4, Tile, Hidden]>;
        let mut out = hbm::<bf16, C2, m![Blk4, Tile, Hidden]>();
        let mut tile = |dev: &mut Device, n: &H512, f: &H512, s: usize, d: usize| {
            type Half = m![1 # Blk2, Tile, Hidden];
            type Quarter = m![1 # Blk4, Tile, Hidden];
            let (n, f): (Halves<'_>, Halves<'_>) =
                (view::relabel(n.view()), view::relabel(f.view()));
            let r: Quarters<'_> = view::relabel(res.view());
            let a: Dm = dma(dev, view::tile::<m![Blk2], 1, Half, _>(n, s));
            let b: Dm = dma(dev, view::tile::<m![Blk2], 1, Half, _>(f, s));
            let r: Dm = dma(dev, view::tile::<m![Blk4], 1, Quarter, _>(r, d));
            let sum = Pointwise::sum3(dev, &a, &b, &r);
            put(
                dev,
                sum.view(),
                view::tile::<m![Blk4], 1, m![1 #{!} Blk4, Tile, Hidden], _>(out.view_mut(), d),
            );
        };
        tile(dev, o0, p0, 0, 0);
        tile(dev, o0, p0, 1, 1);
        tile(dev, o1, p1, 0, 2);
        tile(dev, o1, p1, 1, 3);
        view::relabel(out)
    }

    /// One row of one request, which sees `windows` windows. A layer loads its successor's first
    /// pass behind its own last one.
    #[inline]
    fn one_period(
        dev: &mut Device,
        e: &Env<'_>,
        p: usize,
        windows: usize,
        carry: &mut Few<SmallRows>,
        pools: &mut Pools<'_>,
    ) {
        let (da, ctx) = (&e.d.self_attn, e.ctx);
        let root = TokenStep::everywhere::<C2, KHead>(dev, &e.all.inv_sqrt_dk);
        let mut recurrent = |dev: &mut Device,
                             at: usize,
                             (res, pair): (&Row<SmallRows>, &Partial<SmallRows>),
                             first: OnePass<Qkvz>| {
            let qv = Periods::lw(&da.in_proj_qkvz, at);
            let gate = OneGate::load(
                dev,
                &Depth::layer(&da.in_proj_ba, at),
                &Depth::layer(&da.decay_consts, at),
            );
            let (cw, nw) = (Depth::layer(&da.conv1d, at), Depth::layer(&da.norm, at));
            let entry = Entry::<_>::land(dev, pair, res, &e.d_in(at), 1);
            let fixed = OneToken::load_fixed(dev, &cw, &nw);
            let (r, norm) = entry.norm(dev, 1);
            let m = DeltaProjection::qkvz_one::<SmallRows, Pad16>(dev, first, &qv, gate, &norm);
            let tail = e.d_tail(at);
            let mut seat = pools.seat(at);
            let landed = Landed::<C2, KHead, Rep>::land::<SmallRows>(
                dev,
                &view::relabel(m.qkv),
                &view::relabel(m.rates),
                &seat,
            );
            let output = few::ShortRows::load_out::<SmallRows>(dev, &tail.output);
            let filtered = landed.filter(dev, fixed, &root, &mut seat);
            let gate = few::ShortRows::load_gate(dev, &tail.expand, 0);
            let recalled = filtered.recall(dev);
            let second = few::ShortRows::load_gate(dev, &tail.expand, 1);
            let out = recalled.respond::<SmallRows>(dev, &view::relabel(m.z), &mut seat);
            let ahead = Ahead {
                output,
                gates: [gate, second],
            };
            tail.few::<SmallRows, Pad16, Small32Rows>(dev, out, r, Some(ahead), 1)
        };
        let first = |dev: &mut Device, at: usize| -> OnePass<Qkvz> {
            DeltaProjection::load_small::<Qkvz, _>(dev, &Periods::lw(&da.in_proj_qkvz, at), 0)
        };
        let at = 3 * p;
        let held = first(dev, at);
        let last = recurrent(dev, at, (&carry.0, &carry.1), held);
        let held = first(dev, at + 1);
        let (res, pair) = last.finish(dev, 1);
        let last = recurrent(dev, at + 1, (&res, &pair), held);
        let held = first(dev, at + 2);
        let (res, pair) = last.finish(dev, 1);
        let qkv = e.qkv(p);
        let last = recurrent(dev, at + 2, (&res, &pair), held);
        let held = DeltaProjection::load_small::<Qgkv, _>(dev, &qkv, 0);
        let (res, pair) = last.finish(dev, 1);
        let (r, norm) = Entry::<_>::land(dev, &pair, &res, &e.a_in(p), 1).norm(dev, 1);
        let po = DeltaProjection::qgkv_small::<SmallRows, Pad16>(dev, &qkv, Some(held), &norm, 1);
        let tail = e.a_tail(p);
        let heads = e.rot::<One, One, Wave8, Blk4>(dev, p, &ctx.rot_8, po.q, po.k);
        let first = few::ShortRows::load_gate(dev, &tail.expand, 0);
        let (qr, kr) = heads.turn::<One, Wave8>(dev);
        KeyedHeads::store_kv(
            dev,
            pools.kv(p),
            &e.tables.slots_8,
            1,
            &view::relabel(kr),
            &view::relabel(po.v),
        );
        let (reads, kept) = (e.reads_16(), pools.kv(p));
        let blocks = kept.read();
        let row = OneRow::<_, KvHead, Groups, Head>::open(dev, &view::relabel(qr), &reads, blocks);
        let output = few::ShortRows::load_out::<SmallRows>(dev, &tail.output);
        let att = row.attend(dev, &reads, blocks, windows);
        let gated = Gates::<Wave8, Blk4>::land::<One, Wave8>(
            dev,
            &view::relabel(att),
            &view::relabel(po.gate),
        );
        let second = few::ShortRows::load_gate(dev, &tail.expand, 1);
        let g = gated.apply::<One, Wave8>(dev);
        let ahead = Ahead {
            output,
            gates: [first, second],
        };
        *carry =
            (tail.few::<SmallRows, Pad16, Small32Rows>(dev, g, r, Some(ahead), 1)).finish(dev, 1);
    }

    #[inline]
    fn few_recurrent(
        dev: &mut Device,
        e: &Env<'_>,
        dl: usize,
        carry: &mut Few<Small32Rows>,
        pools: &mut Pools<'_>,
    ) {
        let da = &e.d.self_attn;
        let slots = e.slots;
        let moves = lot::Moves {
            rows: slots.rows_16.lend(),
            states: [slots.states_16[0].lend(), slots.states_16[1].lend()],
        };
        let qv = Periods::lw(&da.in_proj_qkvz, dl);
        let (ba, dc) = (
            Depth::layer(&da.in_proj_ba, dl),
            Depth::layer(&da.decay_consts, dl),
        );
        let (r, norm) = Entry::<_>::land(dev, &carry.1, &carry.0, &e.d_in(dl), 16).norm(dev, 16);
        let m =
            DeltaProjection::qkvz_small::<Small32Rows, Small32Rows>(dev, &qv, &ba, &dc, &norm, 16);
        // Registers hold 32 rows, of which the first lot live.
        type Of<D, E> = HbmTensor<D, C2, m![Small32Rows, { E }]>;
        type Rows = m![Small32Rows];
        let rows: Of<bf16, m![Part, KHead, Dk]> = view::relabel(m.qkv);
        let gate: Of<bf16, m![KHead, Rep, Dv]> = view::relabel(m.z);
        let beta: Of<bf16, m![KHead, Rep]> = view::relabel(m.beta);
        let decay: Of<f32, m![KHead, Rep]> = view::relabel(m.decay);
        let inputs = Inputs {
            rows: view::front::<m![1], Rows, m![Lot], m![Part, KHead, Dk], _>(rows.view()),
            gate: view::front::<m![1], Rows, m![Lot], m![KHead, Rep, Dv], _>(gate.view()),
            beta: view::front::<m![1], Rows, m![Lot], m![KHead, Rep], _>(beta.view()),
            decay: view::front::<m![1], Rows, m![Lot], m![KHead, Rep], _>(decay.view()),
        };
        let (cw, nw) = (Depth::layer(&da.conv1d, dl), Depth::layer(&da.norm, dl));
        let seats = &mut pools.seats(dl);
        let read = lot::OneLot::lot::<true, _, KHead, Rep, _, _, _, _>(
            dev, inputs, &cw, &nw, &moves, seats,
        );
        let mut out = hbm::<bf16, C2, m![Small32Rows, KHead, Rep, Dv]>();
        let place = view::front::<m![1], Rows, m![Lot], m![KHead, Rep, Dv], _>(out.view_mut());
        put(dev, read.view(), place);
        let tail = e.d_tail(dl);
        *carry = (tail.few::<Small32Rows, Small32Rows, Small32Rows>(dev, out, r, None, 16))
            .finish(dev, 16);
    }

    #[inline]
    fn few_attention(
        dev: &mut Device,
        e: &Env<'_>,
        p: usize,
        windows: usize,
        carry: &mut Few<Small32Rows>,
        pools: &mut Pools<'_>,
    ) {
        let ctx = e.ctx;
        let qkv = e.qkv(p);
        let (r, norm) = Entry::<_>::land(dev, &carry.1, &carry.0, &e.a_in(p), 16).norm(dev, 16);
        let po =
            DeltaProjection::qgkv_small::<Small32Rows, Small32Rows>(dev, &qkv, None, &norm, 16);
        let (qr, kr) = e
            .rot::<Blk2, One, Row16, Wave8>(dev, p, &ctx.rot_16, po.q, po.k)
            .turn::<One, Row16>(dev);
        let vh: HbmTensor<bf16, C2, m![Row16, KvHead, Head]> =
            Periods::head::<Blk2, _, _>(dev, &po.v);
        KeyedHeads::store_kv(
            dev,
            pools.kv(p),
            &e.tables.slots_16,
            16,
            &view::relabel(kr),
            &vh,
        );
        let att = GroupedQuery::sdpa_batch::<2, C2, KvHead, Groups, Head, Blk2, Half128, Rows4>(
            dev,
            &view::relabel(qr),
            &e.reads_16(),
            pools.kv(p).read(),
            (1, windows),
        );
        let g = Gates::<Row16, Wave8>::land::<Blk2, Row16>(
            dev,
            &view::relabel(att),
            &view::relabel(po.gate),
        )
        .apply::<Blk2, Row16>(dev);
        let tail = e.a_tail(p);
        *carry = (tail.few::<Small32Rows, Small32Rows, Small32Rows>(dev, g, r, None, 16))
            .finish(dev, 16);
    }

    #[inline]
    fn short_recurrent(
        dev: &mut Device,
        e: &Env<'_>,
        dl: usize,
        live: usize,
        (masks, (inv_sc, neg_one)): &(Masks<OneSl>, (WyScalar<OneSl>, WyScalar<OneSl>)),
        carry: &mut Few<Small32Rows>,
        pools: &mut Pools<'_>,
    ) {
        let da = &e.d.self_attn;
        let ctx = e.ctx;
        let qv = Periods::lw(&da.in_proj_qkvz, dl);
        let (ba, dc) = (
            Depth::layer(&da.in_proj_ba, dl),
            Depth::layer(&da.decay_consts, dl),
        );
        let (r, norm) = Entry::<_>::land(dev, &carry.1, &carry.0, &e.d_in(dl), 32).norm(dev, 32);
        let m =
            DeltaProjection::qkvz_small::<Small32Rows, Small32Rows>(dev, &qv, &ba, &dc, &norm, 32);
        let nw = Depth::layer(&da.norm, dl);
        let inp = P32Inputs {
            qkv: view::relabel(m.qkv),
            z: &view::relabel(m.z),
            beta: &view::relabel(m.beta),
            decay: &view::relabel(m.decay),
            live: &Periods::first_rows::<Small32Rows, _>(&ctx.live),
            tail_qk: &ctx.tail_qk,
            tail_v: &ctx.tail_v,
            conv_w: &Depth::layer(&da.conv1d, dl),
            gate_w: &nw,
            inv_sqrt: inv_sc,
            neg_one,
            masks,
        };
        let out = ChunkSolve::solve_32::<C2, KHead, Rep>(dev, inp, &mut pools.seat(dl));
        let tail = e.d_tail(dl);
        *carry = (tail.few::<Small32Rows, Small32Rows, Small32Rows>(dev, out, r, None, live))
            .finish(dev, live);
    }

    #[inline]
    fn short_attention(
        dev: &mut Device,
        e: &Env<'_>,
        p: usize,
        (live, windows): (usize, usize),
        carry: &mut Few<Small32Rows>,
        pools: &mut Pools<'_>,
    ) {
        let ctx = e.ctx;
        let qkv = e.qkv(p);
        let (r, norm) = Entry::<_>::land(dev, &carry.1, &carry.0, &e.a_in(p), 32).norm(dev, 32);
        let po =
            DeltaProjection::qgkv_small::<Small32Rows, Small32Rows>(dev, &qkv, None, &norm, 32);
        let (qr, kr) = e
            .rot::<One, One, Small32Rows, Pad16>(dev, p, &ctx.rot_32, po.q, po.k)
            .turn::<One, Small32Rows>(dev);
        KeyedHeads::store_kv(
            dev,
            pools.kv(p),
            &e.tables.slots_32,
            live,
            &view::relabel(kr),
            &view::relabel(po.v),
        );
        let att = GroupedQuery::sdpa_batch::<4, C2, KvHead, Groups, Head, Rows4, Half128, Rows4>(
            dev,
            &view::relabel(qr),
            &e.reads_16(),
            pools.kv(p).read(),
            (2, windows),
        );
        let g = Gates::<Small32Rows, Pad16>::land::<One, Small32Rows>(
            dev,
            &view::relabel(att),
            &view::relabel(po.gate),
        )
        .apply::<One, Small32Rows>(dev);
        let tail = e.a_tail(p);
        *carry = (tail.few::<Small32Rows, Small32Rows, Small32Rows>(dev, g, r, None, live))
            .finish(dev, live);
    }

    #[inline]
    fn many_recurrent(
        dev: &mut Device,
        e: &Env<'_>,
        dl: usize,
        live: usize,
        carry: &mut Halved<Half64>,
        pools: &mut Pools<'_>,
    ) {
        let da = &e.d.self_attn;
        let slots = e.slots;
        let moves = many::Moves {
            rows: slots.rows_128.lend(),
            states: slots.states_128.lend(),
        };
        let ba = RowEntry::load_ba(
            dev,
            &Depth::layer(&da.in_proj_ba, dl),
            &Depth::layer(&da.decay_consts, dl),
        );
        let (r, c, sc, rows) = RowEntry::halves::<Half64>(
            dev,
            (&carry.1[0], &carry.1[1], &carry.2[0], &carry.2[1]),
            &carry.0,
            &e.d_in(dl),
        );
        let rs: BaActDm<m![Half64 / 32], m![Half64 % 32 / 8 # 32], m![Half64 % 8]> =
            dma(dev, &rows);
        drop(rows);
        let rdm: BaActDm<m![Blk2], m![Small32Rows / 8 # 32], m![Small32Rows % 8]> =
            view::relabel(rs);
        let qv_w = DeltaProjection::load_pair(dev, &Periods::lw(&da.in_proj_qkvz, dl));
        let (c, sc) = (view::relabel(c), view::relabel(sc));
        let gates = RowEntry::wide_ba::<_, _, _>(dev, rdm, ba);
        let all = DeltaProjection::gather(dev, &c, &sc);
        drop((c, sc));
        let (beta, decay) = RowEntry::exchange_gates::<_, _, _, m![Blk2, Small32Rows]>(dev, gates);
        let seats = &mut pools.seats(dl);
        let half = Halfway128::first(dev, qv_w, (&all.0, &all.1));
        let ahead = many::EveryLot::ahead(dev, &moves, seats);
        let (qh, zh) = half.second(dev);
        drop(all);
        let rows: HbmTensor<bf16, C2, m![Lots, Each, Part, KHead, Dk]> = view::relabel(qh);
        let gate: HbmTensor<bf16, C2, m![Lots, Each, KHead, Rep, Dv]> = view::relabel(zh);
        let beta: HbmTensor<bf16, C2, m![Lots, Each, KHead, Rep]> = view::relabel(beta);
        let decay: HbmTensor<f32, C2, m![Lots, Each, KHead, Rep]> = view::relabel(decay);
        let inputs = Inputs {
            rows: rows.view(),
            gate: gate.view(),
            beta: beta.view(),
            decay: decay.view(),
        };
        let (cw, nw) = (Depth::layer(&da.conv1d, dl), Depth::layer(&da.norm, dl));
        let pairs = live.div_ceil(2 * Each::SIZE);
        let out = many::EveryLot::many::<true, _, KHead, Rep, _, _, _, _>(
            dev, inputs, &cw, &nw, &moves, seats, ahead, pairs,
        );
        let g: DmTensor<
            bf16,
            C2,
            m![Lots / 4],
            m![Lots % 4, Each, KHead / 2],
            m![KHead % 2, Rep, Dv],
        > = dma(dev, &out);
        let g = view::relabel(g);
        let ow = paired::PairedRows::load_out(dev, &Periods::lw(&da.out_proj, dl));
        let (mc, ms) = DeltaProjection::quantize_gated(dev, &g);
        *carry = e.d_tail(dl).half(dev, (mc, ms), r, ow);
    }

    #[inline]
    fn many_attention(
        dev: &mut Device,
        e: &Env<'_>,
        p: usize,
        (live, windows): (usize, usize),
        carry: &mut Halved<Half64>,
        pools: &mut Pools<'_>,
    ) {
        let ctx = e.ctx;
        let (r, c, sc, rows) = RowEntry::halves::<Half64>(
            dev,
            (&carry.1[0], &carry.1[1], &carry.2[0], &carry.2[1]),
            &carry.0,
            &e.a_in(p),
        );
        drop(rows);
        let (c, sc) = (view::relabel(c), view::relabel(sc));
        let po = DeltaProjection::qgkv_128(dev, &e.qkv(p), (&c, &sc));
        drop((c, sc));
        let (qr, kr) = e
            .rot::<One, One, Wave128, Half64Ax>(dev, p, &ctx.rot_128, po.q, po.k)
            .turn::<One, Wave128>(dev);
        KeyedHeads::store_kv(
            dev,
            pools.kv(p),
            &e.tables.slots_128,
            live,
            &view::relabel(kr),
            &view::relabel(po.v),
        );
        let att = GroupedQuery::sdpa_batch::<16, C2, KvHead, Groups, Head, Pass16, Wave256, Pass16>(
            dev,
            &view::relabel(qr),
            &BatchReads {
                entries: &e.tables.d128_entries,
                lengths: &ctx.d128_lengths,
                seen: (&e.all.biases, &ctx.d128_seen),
            },
            pools.kv(p).read(),
            (live.div_ceil(2 * Row8::SIZE), windows),
        );
        let ow = paired::PairedRows::load_out(dev, &Periods::lw(&e.a.self_attn.o_proj, p));
        let (mc, ms) = DeltaProjection::gate_128(dev, &view::relabel(att), &view::relabel(po.gate));
        *carry = e.a_tail(p).half(dev, (mc, ms), r, ow);
    }

    #[inline]
    fn block_recurrent(
        dev: &mut Device,
        e: &Env<'_>,
        dl: usize,
        (masks, (inv_sc, neg_one)): &(Masks<EightSl>, (WyScalar<EightSl>, WyScalar<EightSl>)),
        carry: &mut Halved<PairedRows>,
        pools: &mut Pools<'_>,
    ) {
        let da = &e.d.self_attn;
        let ba = RowEntry::load_ba(
            dev,
            &Depth::layer(&da.in_proj_ba, dl),
            &Depth::layer(&da.decay_consts, dl),
        );
        let (r, c, sc, rows) = RowEntry::halves::<PairedRows>(
            dev,
            (&carry.1[0], &carry.1[1], &carry.2[0], &carry.2[1]),
            &carry.0,
            &e.d_in(dl),
        );
        let rs: BaActDm<m![PairedRows / 64], m![PairedRows % 64 / 8 # 32], m![PairedRows % 8]> =
            dma(dev, &rows);
        drop(rows);
        let rdm: BaActDm<m![Blk2], m![Half64Ax / 8 # 32], m![Half64Ax % 8]> = view::relabel(rs);
        let qv_w = DeltaProjection::load_pair(dev, &Periods::lw(&da.in_proj_qkvz, dl));
        let (c, sc) = (view::relabel(c), view::relabel(sc));
        let gates = RowEntry::wide_ba::<_, _, _>(dev, rdm, ba);
        let (rc, rs) = DeltaProjection::swap::<_>(dev, &c, &sc);
        let (beta, decay) = RowEntry::exchange_gates::<_, _, _, m![Blk2, Half64Ax]>(dev, gates);
        let mut seat = pools.seat(dl);
        let cw = Depth::layer(&da.conv1d, dl);
        let half = Halfway256::own(dev, qv_w, (&c, &sc), (&rc, &rs));
        let front = ChunkSolve::front_256::<KHead, Rep>(dev, &cw, &seat);
        let (qk_h, passes) = half.peer(dev);
        drop((c, sc, rc, rs));
        let (nw, ow) = (Depth::layer(&da.norm, dl), Periods::lw(&da.out_proj, dl));
        let inp = P256Inputs {
            qk: &view::relabel(qk_h),
            passes,
            beta: &view::relabel(beta),
            decay: &view::relabel(decay),
            live: &Periods::first_rows::<Cap4, _>(&e.ctx.live),
            tail_qk: &e.ctx.tail_qk,
            tail_v: &e.ctx.tail_v,
            conv_w: &cw,
            front,
            gate_w: &nw,
            inv_sqrt: inv_sc,
            neg_one,
            masks,
        };
        let (mc, ms, ow) = ChunkSolve::solve_256::<KHead, Rep>(dev, inp, &mut seat, &ow);
        *carry = e.d_tail(dl).pair(dev, mc, ms, r, ow);
    }

    #[inline]
    fn block_attention(
        dev: &mut Device,
        e: &Env<'_>,
        p: usize,
        spans: usize,
        carry: &mut Halved<PairedRows>,
        pools: &mut Pools<'_>,
    ) {
        let ctx = e.ctx;
        let ac = GroupedQuery::load_consts::<C2, KvHead, Groups>(dev, &ctx.pf256_bias);
        let (r, c, sc, rows) = RowEntry::halves::<PairedRows>(
            dev,
            (&carry.1[0], &carry.1[1], &carry.2[0], &carry.2[1]),
            &carry.0,
            &e.a_in(p),
        );
        drop(rows);
        let (c, sc) = (view::relabel(c), view::relabel(sc));
        let po = DeltaProjection::qgkv_256(dev, &e.qkv(p), (&c, &sc));
        drop((c, sc));
        let (qr, kr) = e
            .rot::<One, One, Wave256, ShardRows>(dev, p, &ctx.rot_256, po.q, po.k)
            .turn::<One, Wave256>(dev);
        KeyedHeads::store_kv(
            dev,
            pools.kv(p),
            &e.tables.slots_256,
            256,
            &view::relabel(kr),
            &view::relabel(po.v),
        );
        let ow = Periods::lw(&e.a.self_attn.o_proj, p);
        let (att, ow) = GroupedQuery::prefill_256::<KvHead, Groups, Head>(
            dev,
            &view::relabel(qr),
            (&e.tables.spans, &ctx.pf256_bias, &ctx.pf256_tiles, spans),
            &ac,
            pools.kv(p).read(),
            &ow,
        );
        let (mc, ms) =
            WideProjection::gate_k32::<Blk2>(dev, &view::relabel(att), &view::relabel(po.gate));
        *carry = e.a_tail(p).pair(dev, mc, ms, r, ow);
    }

    #[inline]
    fn wide_recurrent(
        dev: &mut Device,
        e: &Env<'_>,
        dl: usize,
        masks: &Masks<WaveSetupSl<KHead, Rep>>,
        carry: &mut Wide,
        pools: &mut Pools<'_>,
    ) {
        let da = &e.d.self_attn;
        let ba = RowEntry::load_ba(
            dev,
            &Depth::layer(&da.in_proj_ba, dl),
            &Depth::layer(&da.decay_consts, dl),
        );
        let (r, all, rows) = RowEntry::blocks_512::<true>(
            dev,
            (&carry.1[0], &carry.1[1], &carry.2[0], &carry.2[1]),
            &carry.0,
            &e.d_in(dl),
        );
        let rdm: BaActDm<m![Blk2], m![Small32Rows], m![SmallRows]> = view::relabel(rows.unwrap());
        let (beta, decay) =
            RowEntry::exchange_ba::<_, _, _, m![Blk2, Small32Rows, SmallRows]>(dev, rdm, ba);
        let (qh, kh, vh, zh) =
            WideProjection::qkvz_1k(dev, &Periods::lw(&da.in_proj_qkvz, dl), all);
        // The rows by number, for the lots take digits of their own.
        let beta: HbmTensor<bf16, C2, m![MaxRows, KHead, Rep]> = view::relabel(beta);
        let decay: HbmTensor<f32, C2, m![MaxRows, KHead, Rep]> = view::relabel(decay);
        let nw = Depth::layer(&da.norm, dl);
        let inp = P1kInputs {
            q: view::relabel(qh),
            k: view::relabel(kh),
            v: view::relabel(vh),
            z: view::relabel(zh),
            beta: view::relabel(beta),
            decay: view::relabel(decay),
            live: &Periods::first_rows::<Blk1, _>(&e.ctx.live),
            tail_qk: &e.ctx.tail_qk,
            tail_v: &e.ctx.tail_v,
            conv_w: &Depth::layer(&da.conv1d, dl),
            gate_w: &nw,
            inv_sqrt: &e.all.inv_sqrt_dk,
            neg_one: &e.all.neg_one,
            masks,
        };
        let (mc, ms) = ChunkSolve::solve_1k::<C2, KHead, Rep>(dev, inp, &mut pools.seat(dl));
        let (res, [l0, l1], [p0, p1]) = e.d_tail(dl).wide(dev, mc, ms, r);
        *carry = (
            view::relabel(res),
            [view::relabel(l0), view::relabel(l1)],
            [view::relabel(p0), view::relabel(p1)],
        );
    }

    #[inline]
    fn wide_attention(
        dev: &mut Device,
        e: &Env<'_>,
        p: usize,
        spans: usize,
        carry: &mut Wide,
        pools: &mut Pools<'_>,
    ) {
        let ctx = e.ctx;
        let (r, all, _) = RowEntry::blocks_512::<false>(
            dev,
            (&carry.1[0], &carry.1[1], &carry.2[0], &carry.2[1]),
            &carry.0,
            &e.a_in(p),
        );
        let (qh, gh, kh, vh) = WideProjection::qgkv_1k(dev, &e.qkv(p), all);
        // The keys go first: the first window loads behind the queries' norms.
        let (kn, qn) = (
            Depth::layer(e.a.self_attn.k_norm.weight.held(), p),
            Depth::layer(e.a.self_attn.q_norm.weight.held(), p),
        );
        let kr = Periods::turned::<KvHead, Cluster2, Cluster2, Wave512, Half256>(
            dev,
            &kn,
            &ctx.rot_1k,
            kh,
        );
        KeyedHeads::store_kv(
            dev,
            pools.kv(p),
            &e.tables.slots_1k,
            1024,
            &view::relabel(kr),
            &view::relabel(vh),
        );
        let turn = |dev: &mut Device| {
            let turned = Periods::turned::<QHead, Cluster2, Cluster2, Wave512, Half256>(
                dev,
                &qn,
                &ctx.rot_1k,
                qh,
            );
            let rows: HbmTensor<bf16, C2, m![MaxRows, QHead, Head]> = view::relabel(turned);
            view::relabel(rows)
        };
        let kept = pools.kv(p);
        let (table, bias, query, blocks) =
            (&e.tables.spans, &ctx.pf1k_bias, PhantomData, kept.read());
        let att = if spans <= 2 {
            let attend = Prefill1k::<1, C2, KvHead, Groups, Head> {
                table,
                bias,
                blocks,
                query,
            };
            let opened = attend.open(dev);
            let qr = turn(dev);
            attend.forward(dev, &qr, opened)
        } else {
            let attend = Prefill1k::<3, C2, KvHead, Groups, Head> {
                table,
                bias,
                blocks,
                query,
            };
            if spans <= 4 {
                let opened = attend.open(dev);
                let qr = turn(dev);
                attend.forward(dev, &qr, opened)
            } else {
                let qr = turn(dev);
                attend.forward_far(dev, &qr, spans)
            }
        };
        let gate: HbmTensor<bf16, C2, m![MaxRows, QHead, Head]> = view::relabel(gh);
        let (mc, ms) =
            WideProjection::gate_k32::<Blk8>(dev, &view::relabel(att), &view::relabel(gate));
        let (res, [l0, l1], [p0, p1]) = e.a_tail(p).wide(dev, mc, ms, r);
        *carry = (
            view::relabel(res),
            [view::relabel(l0), view::relabel(l1)],
            [view::relabel(p0), view::relabel(p1)],
        );
    }

    /// Three recurrent layers, then one of attention. SRAM ends with a branch, so a whole period
    /// runs in one, and the exchange in front of it drains once.
    #[inline]
    fn period(
        dev: &mut Device,
        e: &Env<'_>,
        p: usize,
        launch: &Launch,
        c: &mut Carried,
        pools: &mut Pools<'_>,
    ) {
        let (live, windows, spans) = (launch.live, launch.windows, launch.spans);
        if launch.decode {
            if live == 1 {
                Periods::one_period(dev, e, p, windows, &mut c.one, pools);
            } else if live <= Row16::SIZE {
                for step in 0..3 {
                    Periods::few_recurrent(dev, e, 3 * p + step, &mut c.few, pools);
                }
                Periods::few_attention(dev, e, p, windows, &mut c.few, pools);
            } else {
                for step in 0..3 {
                    Periods::many_recurrent(dev, e, 3 * p + step, live, &mut c.many, pools);
                }
                Periods::many_attention(dev, e, p, (live, windows), &mut c.many, pools);
            }
        } else if live <= Small32Rows::SIZE {
            let held = (
                BlockSolve::load_masks(dev, &e.all.masks),
                Periods::wy_scalars::<OneSl>(dev, e.all),
            );
            for step in 0..3 {
                Periods::short_recurrent(dev, e, 3 * p + step, live, &held, &mut c.short, pools);
            }
            Periods::short_attention(dev, e, p, (live, windows), &mut c.short, pools);
        } else if live <= Wave256::SIZE {
            let held = (
                BlockSolve::load_masks(dev, &e.all.masks),
                Periods::wy_scalars::<EightSl>(dev, e.all),
            );
            for step in 0..3 {
                Periods::block_recurrent(dev, e, 3 * p + step, &held, &mut c.block, pools);
            }
            Periods::block_attention(dev, e, p, spans, &mut c.block, pools);
        } else {
            let masks = BlockSolve::load_masks(dev, &e.all.masks);
            for step in 0..3 {
                Periods::wide_recurrent(dev, e, 3 * p + step, &masks, &mut c.wide, pools);
            }
            Periods::wide_attention(dev, e, p, spans, &mut c.wide, pools);
        }
    }

    /// As many of the `zeros` as `E` holds.
    fn first_of<E: Cells>(
        zeros: &Zeros,
    ) -> HbmTensorView<'_, bf16, C2, m![{ E } # ({ Symbol<Blank> })]> {
        view::relabel(zeros.view())
    }

    /// A copy of zeros that the layers may write over.
    #[inline]
    fn blank<E: Cells>(dev: &mut Device, zeros: &Zeros) -> HbmTensor<bf16, C2, E> {
        let mut out = hbm();
        put(dev, Periods::first_of::<E>(zeros), out.view_mut());
        out
    }

    /// The `hidden` rows of a launch through every layer.
    #[inline]
    fn run_layers(
        dev: &mut Device,
        layers: &Layers<DELTA_LAYERS, ATTN_LAYERS>,
        input: &Input,
        all: &Constants,
        caches: Caches<'_>,
        hidden: HiddenHbm,
    ) -> HiddenHbm {
        let e = Env {
            d: &layers.recurrent,
            a: &layers.attention,
            slots: &input.delta,
            tables: &input.kv,
            ctx: &input.context,
            all,
        };
        let launch = Launch {
            decode: input.decode.extent::<m![Blk1]>() == 1,
            live: input.live.extent::<m![MaxRows]>(),
            windows: input.windows.extent::<m![Windows]>(),
            spans: input.spans.extent::<m![Spans]>(),
        };
        let (read, write) = &input.delta.seat;
        let entry = |value: &Index<C2>| value.extent::<Symbol<Entries>>();
        let mut pools = Pools {
            blocks: caches.kv.tokens.len() / ATTN_LAYERS,
            entries: caches.memory.states.count() / DELTA_LAYERS,
            seat: (entry(read), entry(write)),
            caches,
        };
        let zeros = &all.zeros;
        if input.delta.fresh.extent::<m![Blk1]>() == 1 {
            pools.clear(dev, zeros, DELTA_LAYERS);
        }
        let mut c = Carried::open(dev, &launch, &hidden, zeros);
        for p in 0..PERIODS {
            Periods::period(dev, &e, p, &launch, &mut c, &mut pools);
        }
        c.close(dev, &launch)
    }
}

pub mod arithmetic {
    //! Arithmetic of tensors in data memory, each function one pass of `Main` in FP32 whose result is
    //! rounded once, and a pass more where the two tensors differ in their scalar.

    use crate::primitives::order::Lanes as _;
    use crate::primitives::stage::Stash;
    use crate::tensor::scalar::Float;
    use crate::tensor::scalar::Readable;
    use crate::tensor::view;
    use core::marker::ConstParamTy;

    use crate::tensor::prelude::*;

    use crate::primitives::contramap::moves::hold;
    use crate::primitives::order::{Own, Packets};
    use crate::primitives::zip_with::Interleave;
    use crate::primitives::{Map, ZipWith, map, zip_with};
    use crate::tensor::layout::Flat;
    use crate::tensor::layout::innermost_divisible;

    type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;
    /// A slice's elements in one axis, in their order.
    type FlatE<E> = m![{ Symbol<Flat<E>> }];

    #[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy)]
    pub(crate) enum Op {
        Add,
        Subtract,
        Multiply,
    }

    /// What stands beside a tensor of `D`: another tensor of data memory, registers, or a constant.
    pub(crate) trait Term<D: MaterializableScalar, X: M, C: M, S: M, E: M> {
        fn combine<const OP: Op, Out: Float>(
            self,
            device: &mut Device,
            left: &Dm<D, X, C, S, E>,
        ) -> Dm<Out, X, C, S, E>;
    }

    impl<X: M, C: M, S: M, E: Cells> Term<bf16, X, C, S, E> for &Dm<bf16, X, C, S, E> {
        fn combine<const OP: Op, Out: Float>(
            self,
            device: &mut Device,
            left: &Dm<bf16, X, C, S, E>,
        ) -> Dm<Out, X, C, S, E> {
            Pointwise::streamed::<OP, true, _, _, _, _, _, _>(device, left, self)
        }
    }

    impl<X: M, C: M, S: M, E: Cells> Term<f32, X, C, S, E> for &Dm<f32, X, C, S, E> {
        fn combine<const OP: Op, Out: Float>(
            self,
            device: &mut Device,
            left: &Dm<f32, X, C, S, E>,
        ) -> Dm<Out, X, C, S, E> {
            Pointwise::streamed::<OP, true, _, _, _, _, _, _>(device, left, self)
        }
    }

    impl<X: M, C: M, S: M, E: Cells> Term<bf16, X, C, S, E> for &Dm<f32, X, C, S, E> {
        fn combine<const OP: Op, Out: Float>(
            self,
            device: &mut Device,
            left: &Dm<bf16, X, C, S, E>,
        ) -> Dm<Out, X, C, S, E> {
            let left: Dm<f32, X, C, S, E> = Pointwise::cast(device, left);
            Pointwise::streamed::<OP, false, _, _, _, _, _, _>(device, &left, self)
        }
    }

    impl<X: M, C: M, S: M, E: Cells> Term<f32, X, C, S, E> for &Dm<bf16, X, C, S, E> {
        fn combine<const OP: Op, Out: Float>(
            self,
            device: &mut Device,
            left: &Dm<f32, X, C, S, E>,
        ) -> Dm<Out, X, C, S, E> {
            let right: Dm<f32, X, C, S, E> = Pointwise::cast(device, self);
            Pointwise::streamed::<OP, false, _, _, _, _, _, _>(device, left, &right)
        }
    }

    impl<D, X: M, C: M, S: M, E: M + 'static, Y: M> Term<D, X, C, S, E> for &VrfTensor<f32, X, C, S, Y>
    where
        D: Readable,
    {
        fn combine<const OP: Op, Out: Float>(
            self,
            device: &mut Device,
            left: &Dm<D, X, C, S, E>,
        ) -> Dm<Out, X, C, S, E> {
            const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
            map(
                device,
                Map::<Dm<Out, X, C, S, E>, Own<E>>::on(|x| {
                    let x = x.fours();
                    match OP {
                        Op::Add => x.add(self),
                        Op::Subtract => x.sub(self),
                        Op::Multiply => x.mul(self),
                    }
                    .eights()
                }),
                left.view(),
            )
        }
    }

    impl<D, X: M, C: M, S: M, E: M + 'static> Term<D, X, C, S, E> for f32
    where
        D: Readable,
    {
        fn combine<const OP: Op, Out: Float>(
            self,
            device: &mut Device,
            left: &Dm<D, X, C, S, E>,
        ) -> Dm<Out, X, C, S, E> {
            const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
            map(
                device,
                Map::<Dm<Out, X, C, S, E>, Own<E>>::on(|x| {
                    let x = x.fours();
                    match OP {
                        Op::Add => x.add(self),
                        Op::Subtract => x.sub(self),
                        Op::Multiply => x.mul(self),
                    }
                    .eights()
                }),
                left.view(),
            )
        }
    }

    /// Arithmetic of tensors that lie alike.
    pub(crate) struct Pointwise;

    impl Pointwise {
        /// `left + right`.
        #[inline]
        pub(crate) fn add<D, Out, X: M, C: M, S: M, E: M, By>(
            device: &mut Device,
            (left, right): (&Dm<D, X, C, S, E>, By),
        ) -> Dm<Out, X, C, S, E>
        where
            D: MaterializableScalar,
            Out: Float,
            By: Term<D, X, C, S, E>,
        {
            right.combine::<{ Op::Add }, Out>(device, left)
        }

        /// Each value rounded to `Out`.
        #[inline]
        pub(crate) fn cast<D, Out, X: M, C: M, S: M, E: Cells>(
            device: &mut Device,
            source: &Dm<D, X, C, S, E>,
        ) -> Dm<Out, X, C, S, E>
        where
            D: Readable,
            Out: Float,
        {
            const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
            let flat = view::flatten(source.view());
            let out: Dm<Out, X, C, S, FlatE<E>> = map(
                device,
                Map::<Dm<Out, X, C, S, FlatE<E>>, Own<FlatE<E>>>::on(|x| x),
                flat,
            );
            view::unflatten(out)
        }

        /// `value / by`.
        #[inline]
        pub(crate) fn div<D, Out, X: M, C: M, S: M, E: M, Y: M>(
            device: &mut Device,
            (value, by): (&Dm<D, X, C, S, E>, &VrfTensor<f32, X, C, S, Y>),
        ) -> Dm<Out, X, C, S, E>
        where
            D: Readable,
            Out: Float,
        {
            const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
            map(
                device,
                Map::<Dm<Out, X, C, S, E>, Packets<m![{ E } / 8], m![{ E } % 8]>>::on(|x| {
                    x.fours().div(by).eights()
                }),
                value.view(),
            )
        }

        /// `e` to each value.
        #[inline]
        pub(crate) fn exp<D, Out, X: M, C: M, S: M, E: Cells>(
            device: &mut Device,
            x: &Dm<D, X, C, S, E>,
        ) -> Dm<Out, X, C, S, E>
        where
            D: Readable,
            Out: Float,
        {
            const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
            let flat = view::flatten(x.view());
            let out: Dm<Out, X, C, S, FlatE<E>> = map(
                device,
                Map::<Dm<Out, X, C, S, FlatE<E>>>::on(|x| x.exp()),
                flat,
            );
            view::unflatten(out)
        }

        /// `left * right`.
        #[inline]
        pub(crate) fn mul<D, Out, X: M, C: M, S: M, E: M, By>(
            device: &mut Device,
            (left, right): (&Dm<D, X, C, S, E>, By),
        ) -> Dm<Out, X, C, S, E>
        where
            D: MaterializableScalar,
            Out: Float,
            By: Term<D, X, C, S, E>,
        {
            right.combine::<{ Op::Multiply }, Out>(device, left)
        }

        /// `left * scale + right`.
        pub(crate) fn scale_add<D, Out, X: M, C: M, S: M, E: M + 'static, Y: M>(
            device: &mut Device,
            left: &Dm<D, X, C, S, E>,
            scale: &VrfTensor<f32, X, C, S, Y>,
            right: &Dm<D, X, C, S, E>,
        ) -> Dm<Out, X, C, S, E>
        where
            D: Readable,
            Out: Float,
        {
            const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
            let terms = (left.view(), right.view());
            if const { D::BITS == 16 && innermost_divisible(E::CONST, 64) } {
                zip_with(
                    device,
                    ZipWith::<
                        Dm<Out, X, C, S, E>,
                        Interleave<m![{ E } / 64], m![{ E } % 64 / 16], 16>,
                    >::on(|pair| pair.mul(scale, ()).zip_add()),
                    terms,
                )
            } else if const { D::BITS == 16 && innermost_divisible(E::CONST, 16) } {
                zip_with(
                    device,
                    ZipWith::<Dm<Out, X, C, S, E>, Interleave<m![{ E } / 16], m![1], 16>>::on(
                        |pair| pair.mul(scale, ()).zip_add(),
                    ),
                    terms,
                )
            } else {
                zip_with(
                    device,
                    ZipWith::<Dm<Out, X, C, S, E>, Interleave<m![{ E } / 8]>>::on(|pair| {
                        pair.mul(scale, ()).zip_add()
                    }),
                    terms,
                )
            }
        }

        /// `1 / (1 + Pointwise::exp(-x))`.
        #[inline]
        pub(crate) fn sigmoid<D, Out, X: M, C: M, S: M, E: Cells>(
            device: &mut Device,
            x: &Dm<D, X, C, S, E>,
        ) -> Dm<Out, X, C, S, E>
        where
            D: Readable,
            Out: Float,
        {
            const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
            let flat = view::flatten(x.view());
            let out: Dm<Out, X, C, S, FlatE<E>> = map(
                device,
                Map::<Dm<Out, X, C, S, FlatE<E>>>::on(|x| x.sigmoid()),
                flat,
            );
            view::unflatten(out)
        }

        /// `x * Pointwise::sigmoid(x)`.
        #[inline]
        pub(crate) fn silu<D, Out, X: M, C: M, S: M, E: Cells>(
            device: &mut Device,
            x: &Dm<D, X, C, S, E>,
        ) -> Dm<Out, X, C, S, E>
        where
            D: Readable,
            Out: Float,
        {
            const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
            let flat = view::flatten(x.view());
            let out: Dm<Out, X, C, S, FlatE<E>> = map(
                device,
                Map::<Dm<Out, X, C, S, FlatE<E>>>::on(|x| x.stash().sigmoid().mul(Stash)),
                flat,
            );
            view::unflatten(out)
        }

        /// `OP` of two tensors that both stream from data memory. With `FULL`, a sum on the unit that
        /// takes eight lanes.
        pub(crate) fn streamed<const OP: Op, const FULL: bool, D, Out, X: M, C: M, S: M, E: Cells>(
            device: &mut Device,
            left: &Dm<D, X, C, S, E>,
            right: &Dm<D, X, C, S, E>,
        ) -> Dm<Out, X, C, S, E>
        where
            D: Readable,
            Out: Float,
        {
            const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
            let left = view::flatten(left.view());
            let right = view::flatten(right.view());
            type Outer<E> = m![{ FlatE<E> } / 64];
            // Each change of operand opens a new row of data memory, so runs are as long as they
            // divide.
            let out: Dm<Out, X, C, S, FlatE<E>> = if const { D::BITS == 16 && E::SIZE.is_multiple_of(64) }
            {
                Pointwise::rounds::<
                    OP,
                    FULL,
                    16,
                    Outer<E>,
                    m![{ FlatE<E> } % 64 / 16],
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                >(device, left, right)
            } else if const { E::SIZE.is_multiple_of(64) } {
                Pointwise::rounds::<
                    OP,
                    FULL,
                    8,
                    Outer<E>,
                    m![{ FlatE<E> } % 64 / 8],
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                >(device, left, right)
            } else {
                Pointwise::rounds::<OP, FULL, 8, m![{ FlatE<E> } / 8], m![1], _, _, _, _, _, _>(
                    device, left, right,
                )
            };
            view::unflatten(out)
        }

        /// `left - right`.
        #[inline]
        pub(crate) fn sub<D, Out, X: M, C: M, S: M, E: M, By>(
            device: &mut Device,
            (left, right): (&Dm<D, X, C, S, E>, By),
        ) -> Dm<Out, X, C, S, E>
        where
            D: MaterializableScalar,
            Out: Float,
            By: Term<D, X, C, S, E>,
        {
            right.combine::<{ Op::Subtract }, Out>(device, left)
        }

        /// `first + second + third`, rounded once: the third term waits in registers.
        #[inline]
        pub(crate) fn sum3<X: M, C: M, S: M, E: M + 'static>(
            device: &mut Device,
            first: &Dm<bf16, X, C, S, E>,
            second: &Dm<bf16, X, C, S, E>,
            third: &Dm<bf16, X, C, S, E>,
        ) -> Dm<bf16, X, C, S, E> {
            let third: VrfTensor<f32, X, C, S, E> = hold(device, third);
            let terms = (first.view(), second.view());
            if const { innermost_divisible(E::CONST, 64) } {
                zip_with(
                    device,
                    ZipWith::<
                        Dm<bf16, X, C, S, E>,
                        Interleave<m![{ E } / 64], m![{ E } % 64 / 16], 16>,
                    >::eights(|pair| {
                        pair.fours().zip_add().eights().plus(&third)
                    }),
                    terms,
                )
            } else {
                zip_with(
                    device,
                    ZipWith::<Dm<bf16, X, C, S, E>, Interleave<m![{ E } / 8]>>::eights(|pair| {
                        pair.fours().zip_add().eights().plus(&third)
                    }),
                    terms,
                )
            }
        }

        /// `OP` in `Outer` rounds of `Inner` packets, `WIDTH` values each, of either tensor.
        fn rounds<
            const OP: Op,
            const FULL: bool,
            const WIDTH: usize,
            Outer,
            Inner,
            D,
            Out,
            X,
            C,
            S,
            E,
        >(
            device: &mut Device,
            left: DmTensorView<'_, D, X, C, S, E>,
            right: DmTensorView<'_, D, X, C, S, E>,
        ) -> Dm<Out, X, C, S, E>
        where
            Outer: M,
            Inner: M,
            D: Readable,
            Out: Float,
            X: M,
            C: M,
            S: M,
            E: M,
        {
            if const { FULL && matches!(OP, Op::Add) } {
                zip_with(
                    device,
                    ZipWith::<Dm<Out, X, C, S, E>, Interleave<Outer, Inner, WIDTH>>::eights(
                        |pair| pair.zip_add(),
                    ),
                    (left, right),
                )
            } else {
                zip_with(
                    device,
                    ZipWith::<Dm<Out, X, C, S, E>, Interleave<Outer, Inner, WIDTH>>::eights(
                        |pair| {
                            let pair = pair.fours();
                            match OP {
                                Op::Add => pair.zip_add(),
                                Op::Subtract => pair.zip_sub(),
                                Op::Multiply => pair.zip_mul(),
                            }
                            .eights()
                        },
                    ),
                    (left, right),
                )
            }
        }
    }
}

pub mod transpose {
    //! The two axes of a slice's elements traded, `[A, B]` for `[B, A]`.

    use crate::tensor::layout::Cells;
    use crate::tensor::view;
    use core::marker::PhantomData;

    use crate::tensor::prelude::*;
    use crate::tensor::scalar::{Committable, Word};

    use crate::primitives::order::{Packets, Turned as Flip};
    use crate::primitives::{Transport, contramap};
    use crate::tensor::layout::Flat;
    use crate::tensor::layout::Packet;

    /// `B` as one axis, apart from [`Flat`] of `A`.
    #[derive(Clone, Debug)]
    struct Inner<B>(PhantomData<B>);

    impl<B: M + 'static> AxisName for Inner<B> {
        const NAME: Ident = Ident::new("Inner");
        const SIZE: usize = B::SIZE;
    }

    type Out<A> = m![{ Symbol<Flat<A>> }];
    type In<B> = m![{ Symbol<Inner<B>> }];
    /// Values of `D` in a packet of 32 bytes, and in the eight that data memory writes at least.
    type Wide<D> = Symbol<Packet<D>>;
    type Short<D> = Word<D>;

    /// A packet across `B` leaves as eight bytes of each of its columns.
    type Turn<D, A, B> = Packets<
        m![{ In<B> } / ({ Wide<D> }), { Out<A> } / ({ Short<D> }), { Out<A> } % ({ Short<D> })],
        m![{ In<B> } % ({ Wide<D> })],
        Flip<
            m![{ In<B> } / ({ Wide<D> }), { Out<A> } / ({ Short<D> }), { In<B> } % ({ Wide<D> })],
            m![{ Out<A> } % ({ Short<D> })],
        >,
    >;
    type Turned<D, A, B> = m![
        { In<B> } / ({ Wide<D> }),
        { Out<A> } / ({ Short<D> }),
        { In<B> } % ({ Wide<D> }),
        { Out<A> } % ({ Short<D> })
    ];

    /// The eight bytes of a column gathered from the packets that turned them.
    type Gather<D, A, B> = Packets<
        m![{ In<B> }, { Out<A> } / ({ Short<D> })],
        m![{ Out<A> } % ({ Short<D> }) # ({ Wide<D> })],
        m![{ Out<A> } % ({ Short<D> })],
        m![{ In<B> }, { Out<A> } / ({ Short<D> })],
        m![{ Out<A> } % ({ Short<D> })],
    >;

    /// Two axes of a slice exchanged.
    pub(crate) struct Transpose;

    impl Transpose {
        /// `[A, B]` of every slice as `[B, A]`, in two passes of `Main`.
        pub(crate) fn transpose2d<D: Committable, X: M, C: M, S: M + Cells, A: Cells, B: Cells>(
            device: &mut Device,
            input: &DmTensor<D, X, C, S, Pair<A, B>>,
        ) -> DmTensor<D, X, C, S, Pair<B, A>> {
            const {
                assert!(D::BITS == 16 || D::BITS == 32);
                assert!(
                    A::SIZE.is_multiple_of(<Word<D> as M>::SIZE)
                        && B::SIZE.is_multiple_of(Packet::<D>::SIZE),
                    "a turn takes whole packets of the inner axis by eight bytes of the outer"
                );
            }
            let input = view::relabel::<DmTensorView<_, X, C, S, m![{ Out<A> }, { In<B> }]>, _>(
                input.view(),
            );
            let turned = contramap::<
                DmTensor<D, X, C, S, Turned<D, A, B>>,
                { Transport::Te(Tu::Main) },
                Turn<D, A, B>,
                _,
            >(device, input);
            let gathered = contramap::<
                DmTensor<D, X, C, S, m![{ In<B> }, { Out<A> }]>,
                { Transport::Direct(Tu::Main) },
                Gather<D, A, B>,
                _,
            >(device, turned.view());
            view::relabel(gathered)
        }

        /// `[Rows, 1 # 8]`, a packet a value, as `Rows`.
        pub(crate) fn gather<D: MaterializableScalar, X: M, C: M, S: M, Rows: M>(
            device: &mut Device,
            input: &DmTensor<D, X, C, S, Pair<Rows, m![1 # 8]>>,
        ) -> DmTensor<D, X, C, S, Rows> {
            const { assert!(Rows::SIZE.is_multiple_of(2)) }
            type Pairs<R> = Packets<R, m![1 # 8], Flip<m![{ R } / 2], m![{ R } % 2]>>;
            contramap::<DmTensor<D, X, C, S, Rows>, { Transport::Te(Tu::Main) }, Pairs<Rows>, _>(
                device,
                input.view(),
            )
        }

        /// `Rows` as `[Rows, 1 # N]`.
        pub(crate) fn unpack<const N: usize, D: MaterializableScalar, X: M, C: M, S: M, Rows: M>(
            device: &mut Device,
            input: &DmTensor<D, X, C, S, Rows>,
        ) -> DmTensor<D, X, C, S, m![{ Rows }, 1 # ({ Broadcast<N> })]> {
            const { assert!(Rows::SIZE.is_multiple_of(2) && (N == 2 || N == 8)) }
            type Lone<const N: usize> = m![1 # ({ Broadcast<N> })];
            type Apart<D, X, C, S, R, const N: usize> =
                DmTensor<D, X, C, S, m![{ R }, { Lone<N> }]>;
            type Eights<R, const N: usize> =
                Packets<m![{ R } / 8], m![{ R } % 8], Flip<R, Lone<N>>>;
            type Twos<R, const N: usize> = Packets<
                m![{ R } / 2],
                m![{ R } % 2 # 8],
                Flip<R, Lone<N>>,
                m![{ R } / 2],
                m![{ R } % 2],
            >;
            if const { Rows::SIZE.is_multiple_of(8) } {
                contramap::<
                    Apart<D, X, C, S, Rows, N>,
                    { Transport::Te(Tu::Main) },
                    Eights<Rows, N>,
                    _,
                >(device, input.view())
            } else {
                contramap::<Apart<D, X, C, S, Rows, N>, { Transport::Te(Tu::Main) }, Twos<Rows, N>, _>(
                    device,
                    input.view(),
                )
            }
        }
    }
}

pub mod moments {
    //! The moments of a norm: a sum of squares and its inverse root.

    use crate::primitives::order::Lanes as _;
    use crate::tensor::layout::Cells;
    use crate::tensor::prelude::*;
    use crate::tensor::view;

    use crate::primitives::order::Packets;
    use crate::primitives::reduce::Along;
    use crate::primitives::{Map, Reduce, map, reduce};
    use crate::tensor::layout::{AxisFactor, Flat, same_mapping};

    /// Each of `Lead`'s parts `K` of an axis.
    type Parts<Lead, K> = Packets<m![{ Lead }, { K } / 8], m![{ K } % 8]>;

    /// The mean squares of rows.
    pub(crate) struct Moments;

    impl Moments {
        /// The sum of squares over axis `A` in FP32, neither divided by its width nor given an epsilon.
        /// Slices of `DstS` that hold every part of the axis take the sum of all.
        pub(crate) fn square_sum<
            A: AxisName,
            P: Count,
            X: M,
            C: M,
            SrcS: Cells,
            DstS: Cells,
            Lead: M + Cells,
        >(
            device: &mut Device,
            input: &DmTensor<bf16, X, C, SrcS, Pair<Lead, Modulo<Symbol<A>, P>>>,
        ) -> DmTensor<f32, X, C, DstS, m![{ Lead }, 1 # 8]> {
            const { assert!(P::SIZE > 0 && P::SIZE.is_multiple_of(8)) };
            type Sums<X, C, S, Lead> = DmTensor<f32, X, C, S, m![{ Lead }, 1 # 8]>;
            type Order<Lead, A, P> = Parts<Lead, Modulo<Symbol<A>, P>>;
            if const { same_mapping::<SrcS, DstS>() } {
                let sums = reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Sum },
                        Sums<X, C, SrcS, Lead>,
                        Along<A, Order<Lead, A, P>, Lead>,
                    >::on(|x| x.fours().square(), |sum| sum.pad()),
                    input.view(),
                );
                view::relabel(sums)
            } else {
                reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Sum },
                        Sums<X, C, DstS, Lead>,
                        Along<A, Order<Lead, A, P>, Lead, m![1 # 8], true>,
                    >::on(|x| x.fours().square(), |sum| sum.pad()),
                    input.view(),
                )
            }
        }

        /// The sum of squares of each row's part `K` of an axis, in FP32.
        pub(crate) fn square_run<K: AxisFactor, X: M, C: M, S: M, Lead: M>(
            device: &mut Device,
            input: &DmTensor<bf16, X, C, S, Pair<Lead, K>>,
        ) -> DmTensor<f32, X, C, S, m![{ Lead }, 1 # 8]> {
            const { assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8)) };
            reduce(
                device,
                Reduce::<
                    { ReduceOp::Sum },
                    DmTensor<f32, X, C, S, m![{ Lead }, 1 # 8]>,
                    Along<K::Axis, Parts<Lead, K>, Lead>,
                >::on(|x| x.fours().square(), |sum| sum.pad()),
                input.view(),
            )
        }

        /// [`square_sum_rows`] of one row.
        pub(crate) fn square_one<K: AxisFactor, X: M, C: M, S: M>(
            device: &mut Device,
            input: &DmTensor<bf16, X, C, S, K>,
        ) -> DmTensor<f32, X, C, S, m![1 # 8]> {
            const { assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8)) };
            reduce(
                device,
                Reduce::<
                    { ReduceOp::Sum },
                    DmTensor<f32, X, C, S, m![1 # 8]>,
                    Along<K::Axis, Packets<m![{ K } / 8], m![{ K } % 8]>, m![1]>,
                >::on(|x| x.fours().square(), |sum| sum.pad()),
                input.view(),
            )
        }

        /// `1 / sqrt(mean + EPSILON)` in FP32 for the mean of a sum over `Of`, `EPSILON` the bits of
        /// the epsilon.
        pub(crate) fn inv_rms<Of: M, const EPSILON: usize, X: M, C: M, S: M, E: Cells>(
            device: &mut Device,
            sums: &DmTensor<f32, X, C, S, E>,
        ) -> DmTensor<f32, X, C, S, E> {
            const {
                assert!(Of::SIZE > 0, "a norm has a positive divisor");
                assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
            }
            type FlatE<E> = m![{ Symbol<Flat<E>> }];
            let flat = view::flatten(sums.view());
            let out = map(
                device,
                Map::<DmTensor<f32, X, C, S, FlatE<E>>>::on(|x| {
                    x.mul(const { 1.0 / Of::SIZE as f32 })
                        .add(const { f32::from_bits(EPSILON as u32) })
                        .rsqrt()
                }),
                flat,
            );
            view::unflatten(out)
        }

        /// [`inv_rms`] into registers, a value a row, of the mean over `Of`.
        pub(crate) fn inv_loaded<Of: M, const EPSILON: usize, X: M, C: M, S: M, Lead: M>(
            device: &mut Device,
            sums: &DmTensor<f32, X, C, S, m![{ Lead }, 1 # 8]>,
        ) -> VrfTensor<f32, X, C, S, m![{ Lead }, 1 # 8]> {
            map(
                device,
                Map::<
                    VrfTensor<f32, X, C, S, m![{ Lead }, 1 # 8]>,
                    Packets<Lead, m![1 # 8]>,
                    { Tu::Sub },
                >::on(|sum| {
                    let mean = sum.first().mul(const { 1.0 / Of::SIZE as f32 });
                    mean.add(const { f32::from_bits(EPSILON as u32) })
                        .rsqrt()
                        .pad()
                }),
                sums.view(),
            )
        }
    }
}

pub mod weighted {
    //! Weighted sums over a named axis, across the slices that hold it or inside each of them.

    use crate::primitives::order::Lanes as _;
    use crate::primitives::tag;
    use crate::primitives::tag::Guard;
    use crate::tensor::prelude::*;
    use crate::tensor::scalar::Float;

    use crate::primitives::order::{Dense, Packets};
    use crate::primitives::reduce::{Along, Down, Slices};
    use crate::primitives::{Reduce, reduce};
    use crate::tensor::layout::only_axis;

    /// Weighted sums over slices.
    pub struct WeightedSum;

    impl WeightedSum {
        /// Sums the slices of `A`, each `Lead` row scaled by its slice's weight; non-finite elements
        /// count as zero, so a slice without data needs only a zero weight. A table of weights gives a
        /// sum for each of its rows.
        pub fn sum_slices<
            A: AxisName,
            D: Float,
            Out: Float,
            X: M,
            C: M,
            SrcS: M + 'static,
            DstS: M + 'static,
            Lead: M,
            Inner: M,
        >(
            device: &mut Device,
            parts: &DmTensor<D, X, C, SrcS, Pair<Lead, Inner>>,
            weights: &VrfTensor<f32, X, C, SrcS, Pair<Lead, m![1 # 8]>>,
        ) -> DmTensor<Out, X, C, DstS, Pair<Lead, Inner>> {
            const {
                assert!(Inner::SIZE.is_multiple_of(8));
                assert!(
                    only_axis::<A>(SrcS::CONST, DstS::CONST),
                    "a weighted sum must reduce only the named axis"
                );
            }
            const FINITE: [Guard; 2] = [Guard::clear(0), Guard::clear(1)];
            type OfRow<Lead, Inner> = Packets<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>;
            type Sums<Out, X, C, S, Lead, Inner> = DmTensor<Out, X, C, S, Pair<Lead, Inner>>;
            type Over<Lead, Inner> = Slices<OfRow<Lead, Inner>>;
            reduce(
                device,
                Reduce::<{ ReduceOp::Sum }, Sums<Out, X, C, DstS, Lead, Inner>, Over<Lead, Inner>>::dealt::<f32, _, _, _, _, _, _>(
                    |x| {
                        let finite = x.and(tag::two_imm((FINITE[0], 0.0), (FINITE[1], 0.0)));
                        finite.fours().mul(weights).eights()
                    },
                )
                .tagged([
                    Cmp::Less(f32::INFINITY),
                    Cmp::Greater(f32::NEG_INFINITY),
                    Cmp::False,
                    Cmp::False,
                ]),
                parts.view(),
            )
        }

        /// `sum_u x[u] * mask[row, u]`.
        pub fn sum_within<Lead: M, Row: M, U: AxisName, X: M, C: M, S: M>(
            device: &mut Device,
            x: &DmTensor<f32, X, C, S, m![{ Lead }, U]>,
            mask: &VrfTensor<f32, X, C, S, m![{ Row }, U]>,
        ) -> DmTensor<f32, X, C, S, m![{ Lead }, { Row }]> {
            type ByRow<Lead, Row, U> = Along<
                U,
                Packets<m![{ Lead }, { Row }, U / 8], m![U % 8]>,
                m![{ Lead }, { Row }],
                Dense,
            >;
            reduce(
                device,
                Reduce::<
                    { ReduceOp::Sum },
                    DmTensor<f32, X, C, S, m![{ Lead }, { Row }]>,
                    ByRow<Lead, Row, U>,
                >::on(|x| x.fours().mul(mask), |sum| sum.pad()),
                x.view(),
            )
        }

        /// `sum(shares[k] * weights[k]) + term` over the choices `K`, in one command.
        pub fn sum_choices<K: AxisName, X: M, C: M, S: M, E: M>(
            device: &mut Device,
            shares: &DmTensor<bf16, X, C, S, Pair<Symbol<K>, E>>,
            weights: &VrfTensor<f32, X, C, S, m![K, 1 # 8]>,
            term: &VrfTensor<f32, X, C, S, E>,
        ) -> DmTensor<bf16, X, C, S, E> {
            const { assert!(E::SIZE.is_multiple_of(16)) };
            type OverChoices<K, E> = Down<
                K,
                Packets<
                    m![{ E } / 16, K, { E } % 16 / 8],
                    m![{ E } % 8],
                    m![{ E } % 8],
                    m![{ E } / 16, K],
                    m![{ E } % 16],
                >,
                m![{ E } / 16, { E } % 16 / 8],
                m![{ E } % 8],
            >;
            reduce(
                device,
                Reduce::<{ ReduceOp::Sum }, DmTensor<bf16, X, C, S, E>, OverChoices<K, E>>::on(
                    |x| x.fours().mul(weights),
                    |sum| sum.eights().plus(term),
                ),
                shares.view(),
            )
        }
    }
}

pub mod axis {
    //! Reductions over a named axis: within a slice, over its slices, or of two operands.

    use crate::primitives::order::Lanes as _;
    use crate::tensor::layout::Cells;
    use crate::tensor::scalar::Float;
    use crate::tensor::view;
    use core::marker::PhantomData;

    use crate::tensor::prelude::*;

    use crate::primitives::order::Packets;
    use crate::primitives::reduce::{Along, Down, Slices, Within};
    use crate::primitives::zip_with::Interleave;
    use crate::primitives::{Reduce, ZipWith, reduce, zip_with};
    use crate::tensor::layout::{AxisFactor, Flat, only_axis};

    /// Most elements a slice sends through an inter-slice reduce: 4096 vectors, the most run on
    /// silicon.
    const INTER_SLICE_MAX_ELEMS: usize = 4096 * 8;

    type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

    /// Elements next to a reduced outer axis that accumulate together: the accumulator has eight
    /// 4-lane groups, and a flit of a wider `E` splits off whatever its axes are.
    #[derive(Clone, Debug)]
    struct OuterChunk<E>(PhantomData<E>);

    impl<E: M + 'static> AxisName for OuterChunk<E> {
        const NAME: Ident = Ident::new("OuterChunk");
        const SIZE: usize = if E::SIZE > 32 { 8 } else { E::SIZE };
    }

    /// `K` values of every `Lead`, eight a packet.
    type Eights<Lead, K> = Packets<m![{ Lead }, { K } / 8], m![{ K } % 8]>;

    /// Sums over one axis, wherever it lies.
    pub(crate) struct AxisSum;

    impl AxisSum {
        /// `BY` over the last axis `A` of a slice, for every `Lead`.
        pub(crate) fn within<
            const BY: ReduceOp,
            A: AxisName,
            D: Float,
            X: M,
            C: M,
            S: M,
            Lead: M,
            K: AxisFactor<Axis = A>,
        >(
            device: &mut Device,
            input: DmTensorView<'_, D, X, C, S, Pair<Lead, K>>,
        ) -> Dm<f32, X, C, S, m![{ Lead }, 1 # 8]> {
            const { assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8)) };
            reduce(
                device,
                Reduce::<BY, Dm<f32, X, C, S, m![{ Lead }, 1 # 8]>, Along<A, Eights<Lead, K>, Lead>>::on(
                    |x| x.fours(),
                    |folded| folded.pad(),
                ),
                input,
            )
        }

        /// [`within`] of one row.
        pub(crate) fn within_row<
            const BY: ReduceOp,
            A: AxisName,
            D: Float,
            X: M,
            C: M,
            S: M + Cells,
        >(
            device: &mut Device,
            input: &Dm<D, X, C, S, Symbol<A>>,
        ) -> Dm<f32, X, C, S, m![1 # 8]> {
            let view = view::relabel::<DmTensorView<_, X, C, S, m![1, A]>, _>(input.view());
            view::relabel(AxisSum::within::<BY, A, D, X, C, S, m![1], Symbol<A>>(
                device, view,
            ))
        }

        /// `BY` over the leading axis `A` of a slice.
        pub(crate) fn over_leading<
            const BY: ReduceOp,
            A: AxisName,
            D: Float,
            X: M,
            C: M,
            S: M,
            Inner: M + 'static,
        >(
            device: &mut Device,
            input: DmTensorView<'_, D, X, C, S, Pair<Symbol<A>, Inner>>,
        ) -> Dm<f32, X, C, S, Inner> {
            const {
                assert!(A::SIZE > 0);
                assert!(
                    Inner::SIZE >= 4 && Inner::SIZE.is_multiple_of(4),
                    "outer-axis intra-slice reduction requires Inner to be a positive multiple of 4"
                );
                assert!(
                    Inner::SIZE.is_multiple_of(8)
                        || (Inner::SIZE == 4 && A::SIZE.is_multiple_of(2)),
                    "outer-axis intra-slice reduction with Inner == 4 requires A % 2 == 0"
                );
            }
            if const { Inner::SIZE.is_multiple_of(8) } {
                type Out<E> = m![{ E } / ({ Symbol<OuterChunk<E>> })];
                type Flits<E> = m![{ E } % ({ Symbol<OuterChunk<E>> }) / 8];
                type Wide<A, E> = Down<
                    A,
                    Packets<m![{ Out<E> }, A, { Flits<E> }], m![{ E } % 8]>,
                    m![{ Out<E> }, { Flits<E> }],
                    m![{ E } % 8],
                >;
                reduce(
                    device,
                    Reduce::<BY, Dm<f32, X, C, S, Inner>, Wide<A, Inner>>::on(
                        |x| x.fours(),
                        |folded| folded.eights(),
                    ),
                    input,
                )
            } else {
                type Four<A, E> = Within<
                    A,
                    Packets<m![A / 2], m![A % 2, { E }]>,
                    m![1],
                    m![1],
                    m![{ E } # 8],
                    E,
                    false,
                >;
                reduce(
                    device,
                    Reduce::<BY, Dm<f32, X, C, S, Inner>, Four<A, Inner>>::on(
                        |x| x.fours(),
                        |folded| folded.pad(),
                    ),
                    input,
                )
            }
        }

        /// `BY` over the slices of `A`: the slices `DstS` hold what those of `SrcS` make together.
        pub(crate) fn across<
            const BY: ReduceOp,
            A: AxisName,
            D: Float,
            X: M,
            C: M,
            SrcS: M + 'static,
            DstS: M + 'static,
            E: M + 'static,
        >(
            device: &mut Device,
            input: &Dm<D, X, C, SrcS, E>,
        ) -> Dm<f32, X, C, DstS, E> {
            const {
                assert!(SrcS::SIZE > 0 && DstS::SIZE > 0);
                assert!(
                    E::SIZE > 0 && E::SIZE.is_multiple_of(8) && E::SIZE <= INTER_SLICE_MAX_ELEMS,
                    "inter-slice reduction requires 8-aligned elements, 32768 at most"
                );
                assert!(
                    only_axis::<A>(SrcS::CONST, DstS::CONST),
                    "inter-slice reduction must reduce only the named axis A"
                );
            }
            reduce(
                device,
                Reduce::<BY, Dm<f32, X, C, DstS, E>, Slices<Packets<m![{ E } / 8], m![{ E } % 8]>>>::new(),
                input.view(),
            )
        }

        /// `BY` of two values, element by element.
        pub(crate) fn pairwise<const BY: ReduceOp, X: M, C: M, S: M, E: Cells>(
            device: &mut Device,
            lhs: &Dm<f32, X, C, S, E>,
            rhs: &Dm<f32, X, C, S, E>,
        ) -> Dm<f32, X, C, S, E> {
            const {
                assert!(
                    E::SIZE > 0 && E::SIZE.is_multiple_of(8),
                    "binary reduction requires a positive multiple of 8 elements per slice"
                );
            }
            type Elements<E> = m![{ Symbol<Flat<E>> }];
            let left = view::flatten(lhs.view());
            let right = view::flatten(rhs.view());
            let out = zip_with(
                device,
                ZipWith::<Dm<f32, X, C, S, Elements<E>>, Interleave<m![{ Elements<E> } / 8]>>::eights(
                    |pair| {
                        if const { matches!(BY, ReduceOp::Max) } {
                            pair.zip_max()
                        } else {
                            pair.zip_add()
                        }
                    },
                ),
                (left, right),
            );
            view::unflatten(out)
        }

        /// The largest words over the slices of `A`.
        pub(crate) fn across_words<
            A: AxisName,
            X: M,
            C: M,
            SrcS: M + 'static,
            DstS: M + 'static,
            E: M + 'static,
        >(
            device: &mut Device,
            input: &Dm<i32, X, C, SrcS, E>,
        ) -> Dm<i32, X, C, DstS, E> {
            const {
                assert!(SrcS::SIZE > 0 && DstS::SIZE > 0);
                assert!(
                    E::SIZE > 0 && E::SIZE.is_multiple_of(8) && E::SIZE <= INTER_SLICE_MAX_ELEMS,
                    "inter-slice reduction requires 8-aligned elements, 32768 at most"
                );
                assert!(
                    only_axis::<A>(SrcS::CONST, DstS::CONST),
                    "inter-slice reduction must reduce only the named axis A"
                );
            }
            reduce(
                device,
                Reduce::<
                    { ReduceOp::Max },
                    Dm<i32, X, C, DstS, E>,
                    Slices<Packets<m![{ E } / 8], m![{ E } % 8]>>,
                >::new(),
                input.view(),
            )
        }

        /// The sum over each `2^DEPTH` neighboring slices, which all of them get.
        pub(crate) fn sum_neighbors<const DEPTH: usize, D: Float, X: M, C: M, S: M, E: M>(
            device: &mut Device,
            part: &Dm<f32, X, C, S, E>,
        ) -> Dm<D, X, C, S, E> {
            type Group<E> = Slices<Packets<m![{ E } / 8], m![{ E } % 8]>>;
            reduce(
                device,
                Reduce::<{ ReduceOp::Sum }, Dm<D, X, C, S, E>, Group<E>>::new().within(DEPTH),
                part.view(),
            )
        }
    }
}

pub mod causal {
    //! Depthwise causal filters of four taps, oldest first, over rows in data memory: products and
    //! pairs of them in FP32, one rounding.

    use crate::primitives::order::Lanes as _;
    use crate::tensor::dm;
    use crate::tensor::layout::Cells;
    use crate::tensor::prelude::*;
    use crate::tensor::view;

    use crate::primitives::order::Packets;
    use crate::primitives::reduce::Down;
    use crate::primitives::zip_with::Interleave;
    use crate::primitives::{Map, Reduce, Transport, ZipWith, contramap, map, reduce, zip_with};

    type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;
    type Vrf<X, C, S, E> = VrfTensor<f32, X, C, S, E>;

    /// The `LEAD` rows before a block.
    #[derive(Clone, Debug)]
    struct Before<const LEAD: usize>;

    impl<const LEAD: usize> AxisName for Before<LEAD> {
        const NAME: Ident = Ident::new("Before");
        const SIZE: usize = LEAD;
    }

    /// A causal convolution of each channel by itself.
    pub struct Causal;

    impl Causal {
        /// Row `t` is the sum over `Tap` of `x[t + tap] * w[tap]`, channel by channel, from a window
        /// that holds the taps of every row beside each other.
        pub fn convolve<Tap: AxisName, X: M, C: M, S: M, Lead: M, Chan: M>(
            device: &mut Device,
            window: &Dm<bf16, X, C, S, impl M>,
            weights: &Vrf<X, C, S, m![Tap, { Chan }]>,
        ) -> Dm<bf16, X, C, S, m![{ Lead }, { Chan }]> {
            const { assert!(Tap::SIZE == 4 && Chan::SIZE.is_multiple_of(8)) };
            // The products lie tap by tap, so a tap is one run of rows.
            let products = map(
                device,
                Map::<
                    Dm<f32, X, C, S, m![Tap, { Lead }, { Chan }]>,
                    Packets<m![Tap, { Lead }, { Chan } / 8], m![{ Chan } % 8]>,
                >::on(|x| x.fours().mul(weights).eights()),
                window.view(),
            );
            // Without its padding a tap's place is known at compile time.
            let tap = |at: usize| {
                view::tile::<m![Tap], 1, m![Tap = 1 # Tap, { Lead }, { Chan }], _>(
                    products.view(),
                    at,
                )
                .unpad::<m![Tap = 1, { Lead }, { Chan }]>()
            };
            type InTurn<Lead, Chan> = Interleave<m![{ Lead }, { Chan } / 8]>;
            type Wide<X, C, S, Lead, Chan> = Dm<f32, X, C, S, m![{ Lead }, { Chan }]>;
            let mut sum = |first: usize| -> Wide<X, C, S, Lead, Chan> {
                zip_with(
                    &mut *device,
                    ZipWith::<Wide<X, C, S, Lead, Chan>, InTurn<Lead, Chan>>::eights(|pair| {
                        pair.zip_add()
                    }),
                    (tap(first), tap(first + 1)),
                )
            };
            let (far, near) = (sum(0), sum(2));
            zip_with(
                device,
                ZipWith::<Dm<bf16, X, C, S, m![{ Lead }, { Chan }]>, InTurn<Lead, Chan>>::eights(
                    |pair| pair.zip_add(),
                ),
                (far.view(), near.view()),
            )
        }

        /// [`convolve`](Self::convolve) of one row, the weights of eight channels together: one pass.
        pub fn convolve_one<Tap: AxisName, X: M, C: M, S: M, Chan: M>(
            device: &mut Device,
            window: &Dm<bf16, X, C, S, m![Tap, { Chan }]>,
            weights: &Vrf<X, C, S, m![{ Chan } / 8, Tap, { Chan } % 8]>,
        ) -> Dm<bf16, X, C, S, Chan> {
            type ByChannels<Tap, Chan> = Down<
                Tap,
                Packets<m![{ Chan } / 8, Tap], m![{ Chan } % 8]>,
                m![{ Chan } / 8],
                m![{ Chan } % 8],
            >;
            reduce(
                device,
                Reduce::<{ ReduceOp::Sum }, Dm<bf16, X, C, S, Chan>, ByChannels<Tap, Chan>>::on(
                    |x| x.fours().mul(weights),
                    |sum| sum.eights(),
                ),
                window.view(),
            )
        }

        /// The part of every row that taps `lag` and `lag + 1` give, in FP32.
        pub fn taps<
            Tap: AxisName,
            Ext: AxisName,
            Row: AxisName,
            Chan: M + Cells,
            X: M,
            C: M,
            S: M + Cells,
            const ROWS: usize,
        >(
            device: &mut Device,
            window: &Dm<bf16, X, C, S, m![Ext, { Chan }]>,
            lag: usize,
            (first, second): (&Vrf<X, C, S, Chan>, &Vrf<X, C, S, Chan>),
        ) -> Dm<f32, X, C, S, m![Row, { Chan }]> {
            const {
                assert!(Row::SIZE == ROWS && Ext::SIZE >= ROWS + Tap::SIZE - 1);
                assert!(Chan::SIZE.is_multiple_of(8));
            }
            let rows = |at: usize| {
                let rows = view::tile::<m![Ext], ROWS, m![Ext = { ROWS } # Ext, { Chan }], _>(
                    window.view(),
                    at,
                );
                view::relabel::<DmTensorView<_, X, C, S, m![Row # Ext, { Chan }]>, _>(rows)
            };
            zip_with(
                device,
                ZipWith::<Dm<f32, X, C, S, m![Row, { Chan }]>, Interleave<m![Row, { Chan } / 8]>>::eights(
                    |pair| {
                        let pair = pair.fours().mul(first, ()).mul1((), second);
                        pair.zip_add().eights()
                    },
                ),
                (rows(lag), rows(lag + 1)),
            )
        }

        /// [`convolve`](Self::convolve) of the `ROWS` rows of a window that lie behind the three before
        /// them.
        pub fn convolve_run<
            Tap: AxisName,
            Ext: AxisName,
            Row: AxisName,
            Chan: M + Cells,
            X: M,
            C: M,
            S: M + Cells,
            const ROWS: usize,
        >(
            device: &mut Device,
            window: &Dm<bf16, X, C, S, m![Ext, { Chan }]>,
            [first, second, third, last]: [&Vrf<X, C, S, Chan>; 4],
        ) -> Dm<bf16, X, C, S, m![Row, { Chan }]> {
            const { assert!(Tap::SIZE == 4) };
            let far =
                Causal::taps::<Tap, Ext, Row, _, _, _, _, ROWS>(device, window, 0, (first, second));
            let near =
                Causal::taps::<Tap, Ext, Row, _, _, _, _, ROWS>(device, window, 2, (third, last));
            zip_with(
                device,
                ZipWith::<Dm<bf16, X, C, S, m![Row, { Chan }]>, Interleave<m![Row, { Chan } / 8]>>::eights(
                    |pair| pair.zip_add(),
                ),
                (far.view(), near.view()),
            )
        }

        /// The window that [`convolve_run`](Self::convolve_run) reads: `ROWS` new rows behind the last
        /// `LEAD` of those held. A slice's `Chan` moves in whole packets.
        pub fn window<
            Ext: AxisName,
            Held: AxisName,
            Row: AxisName,
            Chan: M + Cells,
            X: M,
            C: M,
            S: M + Cells,
            const LEAD: usize,
            const ROWS: usize,
        >(
            device: &mut Device,
            held: &Dm<bf16, X, C, S, m![Held, { Chan }]>,
            rows: &Dm<bf16, X, C, S, m![Row, { Chan }]>,
        ) -> Dm<bf16, X, C, S, m![Ext, { Chan }]> {
            const {
                assert!(Held::SIZE >= LEAD && Row::SIZE == ROWS && Ext::SIZE == LEAD + ROWS);
                assert!(Chan::SIZE.is_multiple_of(16));
            }
            type Copied<Rows, Chan> = Packets<m![{ Rows }, { Chan } / 16], m![{ Chan } % 16]>;
            type Kept<const LEAD: usize> = m![{ Symbol<Before<LEAD>> }];
            let mut out: Dm<bf16, X, C, S, m![Ext, { Chan }]> = dm();
            let before =
                view::relabel::<DmTensorView<_, X, C, S, m![{ Kept<LEAD> } # Held, { Chan }]>, _>(
                    view::tile::<m![Held], LEAD, m![Held = { LEAD } # Held, { Chan }], _>(
                        held.view(),
                        const { Held::SIZE - LEAD },
                    ),
                );
            let place = view::relabel::<
                DmTensorViewMut<_, X, C, S, m![{ Kept<LEAD> } #{!} Ext, { Chan }]>,
                _,
            >(view::tile::<
                m![Ext],
                LEAD,
                m![Ext = { LEAD } #{!} Ext, { Chan }],
                _,
            >(out.view_mut(), 0));
            contramap::<
                Dm<bf16, X, C, S, m![{ Kept<LEAD> } #{!} Ext, { Chan }]>,
                { Transport::Direct(Tu::Main) },
                Copied<Kept<LEAD>, Chan>,
                _,
            >(&mut *device, (before, place));
            let place = view::relabel::<DmTensorViewMut<_, X, C, S, m![Row #{!} Ext, { Chan }]>, _>(
                view::tile::<m![Ext], ROWS, m![Ext = { ROWS } #{!} Ext, { Chan }], _>(
                    out.view_mut(),
                    LEAD,
                ),
            );
            contramap::<
                Dm<bf16, X, C, S, m![Row #{!} Ext, { Chan }]>,
                { Transport::Direct(Tu::Main) },
                Copied<m![Row], Chan>,
                _,
            >(device, (rows.view(), place));
            out
        }
    }
}

pub mod per_chip {
    //! The token features of the rows each chip of `X` holds: all of a step's, or its part of them.
    //!
    //! The host names each chip's rows in the chip's own run of a table, which every chip holds whole.

    use crate::tensor::hbm;
    use crate::tensor::prelude::*;
    use crate::tensor::view;

    use crate::functional::embedding::{Vectors, embedding, scatter};
    use crate::functional::normalization::Spread;
    use crate::primitives::contramap::moves::dma;
    use crate::tensor::layout::Tile;
    use crate::tensor::live::Live;

    /// A chip's rows of one pass: a few, whose work hides behind the head's weights, or as many as the
    /// registers of the head hold of every chip.
    pub(crate) const FEW: usize = 8;
    pub(crate) const MANY: usize = 64;
    pub(crate) type Window<R, const W: usize> = Tile<R, W>;
    pub(crate) type At<R, const W: usize> = Symbol<Window<R, W>>;

    /// Rows of up to `R` on a chip, of each of the `P` chips in turn.
    pub type PerChip<X, P, R> = HbmTensor<i32, X, m![P, R]>;
    pub(crate) type Lone<X, E> = DmTensor<i32, X, m![1 # 2], m![1 # 256], E>;

    /// The rows that each chip looks up of its own.
    pub(crate) struct ChipRows;

    impl ChipRows {
        /// The chip that each chip's `round`th copy comes from.
        pub(crate) const fn rotations<const N: usize>() -> [[usize; N]; N] {
            let mut from = [[0; N]; N];
            let mut round = 0;
            while round < N {
                let mut chip = 0;
                while chip < N {
                    from[round][chip] = (chip + round) % N;
                    chip += 1;
                }
                round += 1;
            }
            from
        }

        /// The rows of `table` that window `at` of the chip's own run of `ids` names.
        #[inline]
        pub(crate) fn lookup<const N: usize, const W: usize, X, P, R, V, H>(
            device: &mut Device,
            table: &HbmTensor<bf16, X, m![V, H]>,
            ids: &PerChip<X, P, R>,
            at: usize,
        ) -> Spread<H, Window<R, W>, X>
        where
            X: M + 'static,
            P: AxisName,
            R: AxisName,
            V: AxisName,
            H: AxisName,
        {
            const { assert!(X::SIZE == N && P::SIZE == N) };
            let ids: Lone<X, m![P, R % ({ At<R, W> })]> = dma(
                device,
                view::tile::<
                    m![R / ({ At<R, W> })],
                    1,
                    m![P, 1 # (R / ({ At<R, W> })), R % ({ At<R, W> })],
                    _,
                >(ids.view(), at),
            );
            let own: Lone<X, m![R % ({ At<R, W> })]> = dma(
                device,
                ids.chip_slice::<m![P], m![R % ({ At<R, W> })]>(
                    const { ChipRows::rotations::<N>() }[0],
                ),
            );
            let own: HbmTensor<i32, X, m![R % ({ At<R, W> })]> = dma(device, &own);
            let own = view::relabel(own);
            let rows: Vectors<H, Window<R, W>, X> = embedding(device, (&own, table));
            let rows = Live::<(), Window<R, W>>::all().with(rows);
            rows.reorder(device).into_value()
        }

        #[inline]
        fn embed_part<const N: usize, const W: usize, X, P, R, V, H>(
            device: &mut Device,
            (table, tokens): (&HbmTensor<bf16, X, m![V, H]>, &PerChip<X, P, R>),
            rows: &mut HbmTensor<bf16, X, m![R, H]>,
            at: usize,
        ) where
            X: M + 'static,
            P: AxisName,
            R: AxisName,
            V: AxisName,
            H: AxisName,
        {
            let window = ChipRows::lookup::<N, W, X, P, R, V, H>(device, table, tokens, at);
            let window = scatter(device, &window);
            scatter(device, (&window, (rows, at)));
        }

        /// The first `live` rows of each chip, of its own run of `tokens`; the rows past them are
        /// unspecified.
        #[inline]
        pub(crate) fn embed<const N: usize, X, P, R, V, H>(
            device: &mut Device,
            table: &HbmTensor<bf16, X, m![V, H]>,
            tokens: &PerChip<X, P, R>,
            live: usize,
        ) -> HbmTensor<bf16, X, m![R, H]>
        where
            X: M + 'static,
            P: AxisName,
            R: AxisName,
            V: AxisName,
            H: AxisName,
        {
            let mut rows = hbm();
            if live <= FEW {
                ChipRows::embed_part::<N, FEW, _, _, _, _, _>(
                    device,
                    (table, tokens),
                    &mut rows,
                    0,
                );
            } else {
                for at in 0..live.div_ceil(MANY) {
                    ChipRows::embed_part::<N, MANY, _, _, _, _, _>(
                        device,
                        (table, tokens),
                        &mut rows,
                        at,
                    );
                }
            }
            rows
        }
    }
}

pub mod score {
    //! Greedy candidates of a projection onto a vocabulary, a part of it on each of several chips: a
    //! slice keeps one pass of its block of weight rows at a time, and each pass issues the next one's
    //! weights before its own contraction, so the weights stream under the compute.
    //!
    //! - A pass's logits, each plus its bias, fold to each row's maximum and the rank of its first
    //!   token while the pass is live; the passes' summaries then fold to the row's token, and the
    //!   chips' to the first among them.
    //! - The weights lie pass by pass ([`ByPass`]), which HBM streams faster than row by row.

    use crate::functional::linear::argmax::Selected;
    use crate::functional::normalization;
    use crate::functional::normalization::{FeatureSlices, Spread};
    use crate::primitives::contract::{LaneMode, Nest};
    use crate::primitives::contramap::{ClusterSwap, SwitchConfig};
    use crate::primitives::hardware::engine::{TRF, VRF};
    use crate::primitives::order::{Lanes as _, Packets};
    use crate::primitives::reduce::Down;
    use crate::primitives::{Contract, Map, Reduce, Transport, contract, contramap, map, reduce};
    use crate::tensor::layout::{Lanes as OfGroup, RowGroups as Layout};
    use crate::tensor::prelude::*;
    use crate::tensor::{Chip, alloc, dm, view};
    use core::marker::PhantomData;

    /// A slice's data memory is sixteen pages of 32 KiB.
    const PAGE: usize = 32 * 1024;

    /// Data memory two passes of BF16 weights may take: the rest holds a pass's FP32 logits, the
    /// resident per-vocabulary vectors and the staged rows.
    const WEIGHTS: usize = 9 * PAGE;

    /// The most vocabulary rows a pass holds.
    const ROWS: usize = 264;

    /// The most passes unrolled together: each keeps the address of its own slot in the scratchpad,
    /// which holds fewer than 64 of them.
    const RUN: usize = 48;

    /// A pass's rows come eight at a time, since a per-vocabulary vector holds eight rows a word.
    pub const STEP: usize = 8;

    /// Bytes that memory moves at once.
    const BURST: usize = 256;

    /// A slice's vocabulary rows one pass holds: the most rows, at most `ROWS`, whole multiples of
    /// `STEP` and two passes within `WEIGHTS`, that split the slice's block of rows into passes.
    #[derive(Clone, Debug)]
    pub struct Pass<Hidden, V>(PhantomData<(Hidden, V)>);

    impl<Hidden: AxisName, V: AxisName> AxisName for Pass<Hidden, V> {
        const NAME: Ident = Ident::new("Pass");

        const SIZE: usize = {
            let fit = WEIGHTS / (2 * 2 * <Chunk<Hidden> as M>::SIZE);
            let most = if fit < ROWS { fit } else { ROWS };
            let block = <Block<Hidden, V> as M>::SIZE;
            let mut rows = most - most % STEP;
            while rows > 0 && !block.is_multiple_of(rows) {
                rows -= STEP;
            }
            assert!(
                rows > 0,
                "no pass of whole steps splits the vocabulary block"
            );
            rows
        };
    }

    type PassRows<Hidden, V> = Symbol<Pass<Hidden, V>>;

    /// The hidden features each slice contracts, its block of every hidden row.
    #[derive(Clone, Debug)]
    pub struct StreamTile<Hidden>(PhantomData<Hidden>);

    impl<Hidden: AxisName> AxisName for StreamTile<Hidden> {
        const NAME: Ident = Ident::new("Contraction");

        const SIZE: usize = {
            let feature = <normalization::Chunk<Hidden> as AxisName>::SIZE;
            let mut chunk = match 2 * ROWS * (Hidden::SIZE / 16) * 2 <= WEIGHTS {
                true => Hidden::SIZE / 16,
                false => Hidden::SIZE / 32,
            };
            loop {
                // Slices share bursts evenly, or two bursts at least are a slice's own: of any other
                // share, memory reads the rest of a burst for no slice.
                let bytes = STEP * chunk * size_of::<bf16>();
                let whole =
                    bytes.is_multiple_of(BURST) || BURST.is_multiple_of(bytes) || bytes > 2 * BURST;
                if chunk.is_multiple_of(feature) && whole {
                    break chunk;
                }
                chunk *= 2;
            }
        };
    }

    type Chunk<Hidden> = Symbol<StreamTile<Hidden>>;

    /// The features of each input row that one slice of a [`Spread`] holds.
    type Feature<Hidden> = Symbol<normalization::Chunk<Hidden>>;

    /// The slices sharing one row's contraction, `Hidden / chunk`.
    type Parts<Hidden> = m![Hidden / ({ Chunk<Hidden> })];
    /// The vocabulary rows one slice writes over every pass, `V * parts / 512`: its block of the
    /// rows, `PassRows` a pass, since the blocks fill the `256 / parts` slots of both clusters.
    pub type Block<Hidden, V> = m![(V, { Parts<Hidden> }) / 512];
    /// The passes a slice's block takes.
    type Passes<Hidden, V> = m![{ Block<Hidden, V> } / ({ PassRows<Hidden, V> })];

    type Cluster<V> = m![V / (V / 2)];
    type Slice<Hidden, V> =
        m![V % (V / 2) / ({ Block<Hidden, V> }), 1 # ({ m![1] }), { Parts<Hidden> }];
    type Reduced<Hidden, V> = m![
        V % (V / 2) / ({ Block<Hidden, V> }),
        1 # ({ m![1] }),
        { m![1 # ({ Parts<Hidden> })] }
    ];

    /// A vocabulary row's row groups, padded by one: a 512-byte step would hit the same four of a
    /// slice's sixteen banks each cycle, which the emitter serializes against the weight stream.
    type PaddedGroups = m![17];

    /// The groups of rows that fill the lanes of a packet.
    type Groups<Rows> = m![Rows / ({ Symbol<OfGroup<Rows>> })];

    /// One pass's logits of every row, in its vocabulary block's reduced slice.
    type Logits<Hidden, V, Rows, Chips = Chip> = DmTensor<
        f32,
        Chips,
        Cluster<V>,
        Reduced<Hidden, V>,
        m![
            V % ({ PassRows<Hidden, V> }),
            { Groups<Rows> } # ({ PaddedGroups }),
            { Layout<Rows>::Lanes } # 8
        ],
    >;

    type Weights<Chips, Hidden, V> = DmTensor<
        bf16,
        Chips,
        Cluster<V>,
        Slice<Hidden, V>,
        m![
            V % ({ PassRows<Hidden, V> }),
            Hidden % ({ Chunk<Hidden> })
        ],
    >;

    /// The rows as the tensor-register lanes of every slice, each slice the rows' features in its chunk.
    type Register<Chips, Hidden, V, Rows> = TrfTensor<
        bf16,
        Chips,
        Cluster<V>,
        Slice<Hidden, V>,
        m![{ Layout<Rows>::Lanes }],
        m![{ Groups<Rows> }, Hidden % ({ Chunk<Hidden> })],
    >;

    /// One per-vocabulary vector, every pass of each slice's block resident at once.
    type Columns<Hidden, V, D, Chips = Chip> = DmTensor<
        D,
        Chips,
        Cluster<V>,
        Reduced<Hidden, V>,
        m![
            V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> }),
            V % ({ PassRows<Hidden, V> })
        ],
    >;
    /// One pass of a resident per-vocabulary vector.
    type Column<Hidden, V> = m![
        1 # (V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })),
        V % ({ PassRows<Hidden, V> })
    ];

    type P<Hidden, V> = m![V % ({ PassRows<Hidden, V> })];
    type Index<Hidden, V> = m![V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })];
    type Lanes<Rows> = m![{ Layout<Rows>::Lanes } # 8];

    /// The rows' lanes, a group a packet.
    type OfRows<Rows> = Packets<Groups<Rows>, Lanes<Rows>>;
    /// Each row's fold over its `Count` summaries, the rows of `Batch` at a time.
    type OverSummaries<V, Count, Batch, Rows> =
        Down<V, Packets<m![{ Batch }, { Count }], Lanes<Rows>>, Batch, Lanes<Rows>>;

    /// The row groups whose `Count` summaries a pass holds in registers: the most that divide the groups
    /// and leave the registers their cache.
    #[derive(Clone, Debug)]
    struct BatchSize<Rows, Count>(PhantomData<(Rows, Count)>);

    impl<Rows: AxisName, Count: M + 'static> AxisName for BatchSize<Rows, Count> {
        const NAME: Ident = Ident::new("BatchSize");

        const SIZE: usize = {
            let mut size = if Rows::SIZE <= 64 {
                <Groups<Rows> as M>::SIZE
            } else {
                8
            };
            while size > 1 && size * Count::SIZE * 32 > VRF - 1024 {
                size /= 2;
            }
            assert!(<Groups<Rows> as M>::SIZE.is_multiple_of(size));
            size
        };
    }

    type Batch<Rows, Count> = m![{ Groups<Rows> } % ({ Symbol<BatchSize<Rows, Count>> })];

    /// Takes every logit difference of at least 2^-100 in magnitude past -2^26, where the exponential
    /// is 0: a smaller nonzero difference needs logits below 2^-76.
    const SCALE: f32 = 1.0e38;
    type Batches<Rows, Count> = m![{ Groups<Rows> } / ({ Symbol<BatchSize<Rows, Count>> })];

    /// Each row's `Count` summaries in every slice of `Slices`.
    type Summaries<Chips, D, V, Count, Slices, Rows> =
        DmTensor<D, Chips, Cluster<V>, Slices, m![{ Count }, { Groups<Rows> }, { Lanes<Rows> }]>;
    /// Each row's one summary in every slice of `Slices`.
    type Summary<Chips, D, V, Slices, Rows> =
        DmTensor<D, Chips, Cluster<V>, Slices, m![{ Groups<Rows> }, { Lanes<Rows> }]>;
    type Stored<Chips, D, Hidden, V, Rows> =
        Summaries<Chips, D, V, Index<Hidden, V>, Reduced<Hidden, V>, Rows>;
    /// One cluster's vocabulary groups.
    type Blocks<Hidden, V> = m![V % (V / 2) / ({ Block<Hidden, V> })];

    /// Every group's row summaries, in one slice of each cluster.
    type Gathered<Chips, D, Hidden, V, Rows> =
        Summaries<Chips, D, V, Blocks<Hidden, V>, m![1 # 256], Rows>;
    type Global<Chips, D, V, Rows> = Summary<Chips, D, V, m![1 # 256], Rows>;

    /// The rows of a pass, each slice's part of eight of them after the other.
    type Runs<Hidden, V> = m![
        V % ({ PassRows<Hidden, V> }) / 8,
        V / ({ Block<Hidden, V> }),
        { Parts<Hidden> },
        V % 8,
        Hidden % ({ Chunk<Hidden> })
    ];

    /// A matrix pass by pass: a slice reads its part of eight rows at once, where a row leaves it less
    /// than a kilobyte.
    pub type ByPass<Hidden, V> = m![{ Index<Hidden, V> }, { Runs<Hidden, V> }];

    /// One pass of a matrix held [`ByPass`].
    type OnePass<Hidden, V> = m![1 # ({ Index<Hidden, V> }), { Runs<Hidden, V> }];

    impl<Hidden: AxisName, V: AxisName> Pass<Hidden, V> {
        /// Pass `at`'s maxima and the ranks of their first tokens, kept in the pass's slot.
        #[inline(always)]
        fn push<Rows: AxisName, Chips: M + 'static>(
            context: &mut Device,
            logits: &Logits<Hidden, V, Rows, Chips>,
            indices: &Columns<Hidden, V, i32, Chips>,
            (maximum, rank): (
                &mut Stored<Chips, f32, Hidden, V, Rows>,
                &mut Stored<Chips, i32, Hidden, V, Rows>,
            ),
            at: usize,
        ) {
            let iota = view::tile::<Index<Hidden, V>, 1, Column<Hidden, V>, _>(indices.view(), at);
            // Two lane halves remain in the reduction, of an eight-slot accumulator; the tensor unit
            // commits both summaries to their pass's slots, leaving DMA to the weight stream.
            type Slot<Hidden, V, Rows> =
                m![1 #{!} ({ Index<Hidden, V> }), { Groups<Rows> }, { Lanes<Rows> }];
            type Kept<Chips, D, Hidden, V, Rows> =
                DmTensor<D, Chips, Cluster<V>, Reduced<Hidden, V>, Slot<Hidden, V, Rows>>;
            type OverPass<Hidden, V, Rows> = OverSummaries<V, P<Hidden, V>, Groups<Rows>, Rows>;
            reduce(
                &mut *context,
                Reduce::<
                    { ReduceOp::Max },
                    Kept<Chips, f32, Hidden, V, Rows>,
                    OverPass<Hidden, V, Rows>,
                >::on(|logit| logit.fours(), |maximum| maximum.eights()),
                (
                    logits.view(),
                    view::tile::<Index<Hidden, V>, 1, Slot<Hidden, V, Rows>, _>(
                        maximum.view_mut(),
                        at,
                    ),
                ),
            );
            let largest = contramap::<
                VrfTensor<
                    f32,
                    Chips,
                    Cluster<V>,
                    Reduced<Hidden, V>,
                    m![{ Groups<Rows> }, { Lanes<Rows> }],
                >,
                { Transport::Direct(Tu::Sub) },
                OfRows<Rows>,
                _,
            >(
                &mut *context,
                view::tile::<
                    Index<Hidden, V>,
                    1,
                    m![1 # ({ Index<Hidden, V> }), { Groups<Rows> }, { Lanes<Rows> }],
                    _,
                >(maximum.view(), at),
            );
            // The token numbers as floats, the factor of a row's maxima below.
            type OfTokens<Hidden, V> = Packets<m![{ P<Hidden, V> } / 8], m![V % 8]>;
            let numbers = map(
                &mut *context,
                Map::<
                    DmTensor<f32, Chips, Cluster<V>, Reduced<Hidden, V>, P<Hidden, V>>,
                    OfTokens<Hidden, V>,
                >::words(|token| token.from_fixed(31)),
                iota,
            );
            let numbers = contramap::<
                VrfTensor<f32, Chips, Cluster<V>, Reduced<Hidden, V>, P<Hidden, V>>,
                { Transport::Direct(Tu::Sub) },
                OfTokens<Hidden, V>,
                _,
            >(&mut *context, numbers.view());
            // Only a maximum's difference is zero, the scale taking the rest past -2^26 or to -inf: exp
            // is 1 at the maxima, 0 elsewhere, and its largest token-number product is the first's.
            reduce(
                context,
                Reduce::<
                    { ReduceOp::Max },
                    Kept<Chips, i32, Hidden, V, Rows>,
                    OverPass<Hidden, V, Rows>,
                >::on(
                    |logit| logit.fours().sub(&largest).mul(SCALE).exp().mul1(&numbers),
                    |rank| rank.eights().to_fixed(31),
                ),
                (
                    logits.view(),
                    view::tile::<Index<Hidden, V>, 1, Slot<Hidden, V, Rows>, _>(
                        rank.view_mut(),
                        at,
                    ),
                ),
            );
        }
    }

    /// The ranks and maxima of each row's summaries, and the row's maximum.
    type Tied<'a, Chips, V, Count, Slices, Rows> = (
        &'a Summaries<Chips, i32, V, Count, Slices, Rows>,
        &'a Summaries<Chips, f32, V, Count, Slices, Rows>,
        &'a Summary<Chips, f32, V, Slices, Rows>,
    );

    impl<Hidden: AxisName, V: AxisName> Pass<Hidden, V> {
        /// The passes unrolled together: the most, at most [`RUN`], that split them evenly.
        const TOGETHER: usize = {
            let passes = <Passes<Hidden, V> as M>::SIZE;
            let mut run = if passes < RUN { passes } else { RUN };
            while !passes.is_multiple_of(run) {
                run -= 1;
            }
            run
        };

        /// Writes a per-vocabulary vector in DM as columns.
        #[inline(always)]
        fn land<D: MaterializableScalar, Chips: M + 'static>(
            device: &mut Device,
            vector: &HbmTensor<D, Chips, m![V]>,
        ) -> Columns<Hidden, V, D, Chips> {
            contramap::<Columns<Hidden, V, D, Chips>, { Transport::Tdma }, (), _>(
                device,
                vector.view(),
            )
        }

        /// Runs `pass` on each pass's written weights, pass `p + 1`'s weights issued before pass `p` runs.
        #[inline(always)]
        fn each<Chips: M + 'static>(
            device: &mut Device,
            weight: &HbmTensor<bf16, Chips, ByPass<Hidden, V>>,
            mut pass: impl FnMut(&mut Device, &Weights<Chips, Hidden, V>, usize),
        ) {
            let mut run = |device: &mut Device, start: usize| {
                let mut current = contramap::<Weights<Chips, Hidden, V>, { Transport::Tdma }, (), _>(
                    device,
                    view::tile::<Index<Hidden, V>, 1, OnePass<Hidden, V>, _>(weight.view(), start),
                );
                #[unroll]
                for step in 0..const { Self::TOGETHER } {
                    let mut next: Weights<Chips, Hidden, V> = dm();
                    if step + 1 < const { Self::TOGETHER } {
                        contramap::<_, { Transport::Tdma }, (), _>(
                            device,
                            (
                                view::tile::<Index<Hidden, V>, 1, OnePass<Hidden, V>, _>(
                                    weight.view(),
                                    start + step + 1,
                                ),
                                next.view_mut(),
                            ),
                        );
                    }
                    pass(&mut *device, &current, start + step);
                    current = next;
                }
            };
            if const { <Passes<Hidden, V> as M>::SIZE <= RUN } {
                run(device, 0);
            } else {
                for at in 0..const { <Passes<Hidden, V> as M>::SIZE / Self::TOGETHER } {
                    run(&mut *device, at * const { Self::TOGETHER });
                }
            }
        }

        /// The bias of pass `at`'s outputs.
        #[inline(always)]
        fn offsets<Chips: M + 'static>(
            device: &mut Device,
            bias: &Columns<Hidden, V, f32, Chips>,
            at: usize,
        ) -> VrfTensor<f32, Chips, Cluster<V>, Reduced<Hidden, V>, m![V % ({ PassRows<Hidden, V> })]>
        {
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                view::tile::<
                    m![V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })],
                    1,
                    Column<Hidden, V>,
                    _,
                >(bias.view(), at),
            )
        }

        /// The input rows as the tensor-register lanes of every slice, each slice the rows' features in
        /// its chunk.
        #[inline(always)]
        fn lanes<Rows: AxisName, Chips: M + 'static>(
            device: &mut Device,
            input: &Spread<Hidden, Rows, Chips>,
        ) -> Register<Chips, Hidden, V, Rows> {
            type Element<Hidden, Rows> = m![Rows, Hidden % ({ Feature<Hidden> })];
            type C<Hidden> = Chunk<Hidden>;
            type Slices<Hidden, V> = Slice<Hidden, V>;
            if const { Hidden::SIZE == 16 * 256 } {
                // Every slice holds sixteen features in both clusters, preserving the source addresses.
                let input: DmTensorView<
                    _,
                    _,
                    Cluster<V>,
                    m![Hidden / 16 # 256],
                    Element<Hidden, Rows>,
                > = view::relabel(input.view());
                contramap::<
                    TrfTensor<_, _, _, _, _, _>,
                    { Transport::Switch(Tu::Sub) },
                    Packets<
                        m![
                            { Layout<Rows>::Lanes },
                            { Groups<Rows> },
                            Hidden % ({ C<Hidden> }) / 16
                        ],
                        m![Hidden % 16],
                        m![Hidden % 16],
                        m![{ Layout<Rows>::Lanes }, { Groups<Rows> }],
                        m![Hidden % 16],
                    >,
                    _,
                >(
                    device,
                    (
                        input,
                        SwitchConfig::TransposedBroadcast1 {
                            slice1: Hidden::SIZE / <C<Hidden> as M>::SIZE,
                            slice0: <C<Hidden> as M>::SIZE / 16,
                        },
                    ),
                )
            } else if const { Hidden::SIZE > 16 * 256 } {
                // A slice holds several switch packets, delivered with other slices' parts innermost, so
                // the parts are written in DM before their lanes fill in feature order.
                let input = view::relabel::<
                    DmTensorView<
                        _,
                        Chips,
                        Cluster<V>,
                        FeatureSlices<Hidden>,
                        Element<Hidden, Rows>,
                    >,
                    _,
                >(input.view());
                let mut staged: DmTensor<
                    bf16,
                    Chips,
                    Cluster<V>,
                    Slices<Hidden, V>,
                    m![{ Groups<Rows> }, { Layout<Rows>::Lanes }, Hidden % ({ C<Hidden> })],
                > = dm();
                contramap::<
                    DmTensor<_, _, _, Slices<Hidden, V>, m![1]>,
                    { Transport::Switch(Tu::Sub) },
                    Packets<
                        m![
                            { Layout<Rows>::Lanes },
                            { Groups<Rows> },
                            Hidden % ({ Feature<Hidden> }) / 16,
                            Hidden % ({ C<Hidden> }) / ({ Feature<Hidden> })
                        ],
                        m![Hidden % 16],
                        m![Hidden % 16],
                        m![
                            { Layout<Rows>::Lanes },
                            { Groups<Rows> },
                            Hidden % ({ Feature<Hidden> }) / 16
                        ],
                        m![Hidden % 16],
                    >,
                    _,
                >(
                    &mut *device,
                    (
                        input,
                        SwitchConfig::CustomBroadcast { ring_size: 256 },
                        staged.view_mut(),
                    ),
                );
                contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    staged.view(),
                )
            } else {
                // Both physical clusters already hold every row; only the logical cluster axis changes.
                let input = view::relabel::<
                    DmTensorView<
                        _,
                        Chips,
                        Cluster<V>,
                        m![Hidden / 16 # 256],
                        Element<Hidden, Rows>,
                    >,
                    _,
                >(input.view());
                contramap::<
                    TrfTensor<_, _, _, _, _, _>,
                    { Transport::Switch(Tu::Sub) },
                    Packets<
                        m![
                            { Layout<Rows>::Lanes },
                            { Groups<Rows> },
                            Hidden % ({ C<Hidden> }) / 16
                        ],
                        m![Hidden % 16],
                        m![Hidden % 16],
                        m![{ Layout<Rows>::Lanes }, { Groups<Rows> }],
                        m![Hidden % 16],
                    >,
                    _,
                >(
                    device,
                    (input, SwitchConfig::CustomBroadcast { ring_size: 256 }),
                )
            }
        }
    }

    /// Each row's larger of two summaries in one slice of each cluster.
    macro_rules! larger {
        ($device:expr, $scalar:ty, $stages:ident, $values:expr, $other:expr) => {{
            let other = contramap::<
                VrfTensor<$scalar, Chips, Cluster<V>, m![1 # 256], m![{ Groups<Rows> }, { Lanes<Rows> }]>,
                { Transport::Direct(Tu::Sub) },
                OfRows<Rows>,
                _,
            >(&mut *$device, $other.view());
            map(
                &mut *$device,
                Map::<Global<Chips, $scalar, V, Rows>, OfRows<Rows>>::$stages(|x| x.max(&other)),
                $values.view(),
            )
        }};
    }

    /// The part of a greedy head that each chip of `Chips` holds: its rows of the vocabulary, their
    /// biases and the ranks of their tokens among all `tokens`, which count from the last.
    pub struct Head<'a, Chips: M, Hidden: AxisName, V: AxisName> {
        pub weight: &'a HbmTensor<bf16, Chips, ByPass<Hidden, V>>,
        pub bias: &'a HbmTensor<f32, Chips, m![V]>,
        pub ranks: &'a HbmTensor<i32, Chips, m![V]>,
        pub tokens: usize,
    }

    impl<Hidden: AxisName, V: AxisName, Chips: M + 'static> Head<'_, Chips, Hidden, V> {
        /// Each row's first maximum over the candidates of `N` chips that share the vocabulary.
        #[inline(always)]
        pub fn first<const N: usize, Rows: AxisName>(
            &self,
            device: &mut Device,
            input: &Spread<Hidden, Rows, Chips>,
        ) -> Selected<Rows, Chips> {
            /// One summary a row, as the lone one of its `Count`.
            type Lone<Chips, D, V, Rows> = Summaries<Chips, D, V, m![1], m![1 # 256], Rows>;
            let bias = Pass::<Hidden, V>::land(device, self.bias);
            let ranks = Pass::<Hidden, V>::land(device, self.ranks);
            let (own, rank) =
                Pass::<Hidden, V>::settle(device, input, self.weight, (&bias, &ranks));
            let swap =
                |device: &mut Device, maximum: &Global<Chips, f32, V, Rows>, round: usize| {
                    contramap::<Global<Chips, f32, V, Rows>, { Transport::Tdma }, (), _>(
                        device,
                        (maximum, const { partners::<N>() }[round]),
                    )
                };
            let other = swap(device, &own, 0);
            let mut maximum = larger!(device, f32, on, own, other);
            #[unroll]
            for round in 0..const { N.ilog2() as usize - 1 } {
                let other = swap(device, &maximum, round + 1);
                maximum = larger!(device, f32, on, maximum, other);
            }
            let rank: Lone<Chips, i32, V, Rows> = view::relabel(rank);
            let own: Lone<Chips, f32, V, Rows> = view::relabel(own);
            let mut rank = BatchSize::<Rows, m![1]>::rank::<V, m![1 # 256], _>(
                device,
                (&rank, &own, &maximum),
            );
            #[unroll]
            for round in 0..const { N.ilog2() as usize } {
                let other = contramap::<Global<Chips, i32, V, Rows>, { Transport::Tdma }, (), _>(
                    device,
                    (&rank, const { partners::<N>() }[round]),
                );
                rank = larger!(device, i32, words, rank, other);
            }
            let token = map(
                &mut *device,
                Map::<Global<Chips, i32, V, Rows>, OfRows<Rows>>::words(|rank| {
                    rank.rsub(self.tokens as i32 - 1)
                }),
                rank.view(),
            );
            if const { Rows::SIZE == 1 } {
                let token: DmTensor<
                    i32,
                    Chips,
                    m![1 # 2],
                    m![1 # 256],
                    m![{ Groups<Rows> }, { Lanes<Rows> }],
                > = view::relabel(token);
                let mut output = alloc::<Selected<Rows, Chips>>();
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (token.view(), output.view_mut()),
                );
                output
            } else {
                view::relabel(token)
            }
        }
    }

    impl<Hidden: AxisName, V: AxisName> Pass<Hidden, V> {
        /// Each row's maximum over every pass and the rank of its first token, on both clusters.
        #[inline(always)]
        fn settle<Rows: AxisName, Chips: M + 'static>(
            context: &mut Device,
            input: &Spread<Hidden, Rows, Chips>,
            weight: &HbmTensor<bf16, Chips, ByPass<Hidden, V>>,
            (bias, indices): (
                &Columns<Hidden, V, f32, Chips>,
                &Columns<Hidden, V, i32, Chips>,
            ),
        ) -> (Global<Chips, f32, V, Rows>, Global<Chips, i32, V, Rows>) {
            let mut maxima: Stored<Chips, f32, Hidden, V, Rows> = dm();
            let mut ranks: Stored<Chips, i32, Hidden, V, Rows> = dm();
            let lanes = Pass::<Hidden, V>::lanes(context, input);
            Pass::<Hidden, V>::each(context, weight, |device, weight, pass| {
                let bias = Pass::<Hidden, V>::offsets(device, bias, pass);
                let logits: Logits<Hidden, V, Rows, Chips> = contract(
                    &mut *device,
                    Contract::<
                        Logits<Hidden, V, Rows, Chips>,
                        { Transport::Direct(Tu::Main) },
                        Nest<
                            Packets<
                                m![{ P<Hidden, V> }, Hidden % ({ Chunk<Hidden> }) / 16],
                                m![Hidden % 16],
                            >,
                            Packets<
                                m![{ P<Hidden, V> }, Hidden % ({ Chunk<Hidden> }) / 32, { Groups<Rows> }],
                                m![Hidden % 32],
                            >,
                            Packets<m![{ P<Hidden, V> }, { Groups<Rows> }], m![1]>,
                            Packets<m![{ P<Hidden, V> }, { Groups<Rows> }], Lanes<Rows>>,
                        >,
                    >::then(LaneMode::Interleaved, |x| {
                        x.reduce_slices::<{ ReduceOp::Sum }, _, m![
                            V % ({ PassRows<Hidden, V> }),
                            { Groups<Rows> }
                        ]>()
                        .plain()
                        .fp(|x| x.add(&bias))
                    }),
                    (weight.view(), &lanes, ()),
                );
                Pass::push(device, &logits, indices, (&mut maxima, &mut ranks), pass);
            });
            // Tensor-unit operations run on one live slice per vocabulary group, where each group
            // settles its maximum and rank; tensor DMA gathers the summaries to fold per cluster.
            let local = reduce(
                &mut *context,
                Reduce::<
                    { ReduceOp::Max },
                    Summary<Chips, f32, V, Reduced<Hidden, V>, Rows>,
                    OverSummaries<V, Index<Hidden, V>, Groups<Rows>, Rows>,
                >::on(|maximum| maximum.fours(), |maximum| maximum.eights()),
                maxima.view(),
            );
            let rank = BatchSize::<Rows, Index<Hidden, V>>::rank::<V, Reduced<Hidden, V>, _>(
                context,
                (&ranks, &maxima, &local),
            );
            // The groups' maxima and ranks move to one slice of each cluster.
            let mut maxima: Gathered<Chips, f32, Hidden, V, Rows> = dm();
            contramap::<_, { Transport::Tdma }, (), _>(context, (local.view(), maxima.view_mut()));
            let mut ranks: Gathered<Chips, i32, Hidden, V, Rows> = dm();
            contramap::<_, { Transport::Tdma }, (), _>(context, (rank.view(), ranks.view_mut()));
            let maximum = reduce(
                &mut *context,
                Reduce::<
                    { ReduceOp::Max },
                    Global<Chips, f32, V, Rows>,
                    OverSummaries<V, Blocks<Hidden, V>, Groups<Rows>, Rows>,
                >::on(|maximum| maximum.fours(), |maximum| maximum.eights()),
                maxima.view(),
            );
            let other = contramap::<Global<Chips, f32, V, Rows>, { Transport::Tdma }, ClusterSwap, _>(
                context, &maximum,
            );
            let maximum = larger!(context, f32, on, maximum, other);
            let rank = BatchSize::<Rows, Blocks<Hidden, V>>::rank::<V, m![1 # 256], _>(
                context,
                (&ranks, &maxima, &maximum),
            );
            let other = contramap::<Global<Chips, i32, V, Rows>, { Transport::Tdma }, ClusterSwap, _>(
                context, &rank,
            );
            let rank = larger!(context, i32, words, rank, other);
            (maximum, rank)
        }

        /// Whether a slice's registers hold its features of `rows` BF16 rows.
        pub const fn holds(rows: usize) -> bool {
            rows * <Chunk<Hidden> as M>::SIZE * size_of::<bf16>() <= TRF
        }
    }

    impl<Count: M + 'static, Rows: AxisName> BatchSize<Rows, Count> {
        /// Each row's largest rank among its `Count` summaries that tie its maximum, in every slice of
        /// `Slices`.
        #[inline(always)]
        fn rank<V: AxisName, Slices: M, Chips: M + 'static>(
            context: &mut Device,
            (ranks, maxima, maximum): Tied<'_, Chips, V, Count, Slices, Rows>,
        ) -> Summary<Chips, i32, V, Slices, Rows> {
            let maximum = contramap::<
                VrfTensor<f32, Chips, Cluster<V>, Slices, m![{ Groups<Rows> }, { Lanes<Rows> }]>,
                { Transport::Direct(Tu::Sub) },
                OfRows<Rows>,
                _,
            >(&mut *context, maximum.view());
            let shifted = map(
                &mut *context,
                Map::<
                    Summaries<Chips, f32, V, Count, Slices, Rows>,
                    Packets<m![{ Count }, { Groups<Rows> }], Lanes<Rows>>,
                >::fours(|x| x.sub(&maximum)),
                maxima.view(),
            );
            type Tile<Count, Rows> = m![{ Count }, 1 # ({ Batches<Rows, Count> }), { Batch<Rows, Count> }, { Lanes<Rows> }];
            type Place<Count, Rows> =
                m![1 #{!} ({ Batches<Rows, Count> }), { Batch<Rows, Count> }, { Lanes<Rows> }];
            let mut rank: Summary<Chips, i32, V, Slices, Rows> = dm();
            #[unroll]
            for batch in 0..<Batches<Rows, Count> as M>::SIZE {
                let ranks = contramap::<
                    VrfTensor<
                        i32,
                        Chips,
                        Cluster<V>,
                        Slices,
                        m![{ Batch<Rows, Count> }, { Count }, { Lanes<Rows> }],
                    >,
                    { Transport::Direct(Tu::Sub) },
                    Packets<m![{ Batch<Rows, Count> }, { Count }], Lanes<Rows>>,
                    _,
                >(
                    &mut *context,
                    view::tile::<Batches<Rows, Count>, 1, Tile<Count, Rows>, _>(
                        ranks.view(),
                        batch,
                    ),
                );
                reduce(
                    &mut *context,
                    Reduce::<
                        { ReduceOp::Max },
                        DmTensor<i32, Chips, Cluster<V>, Slices, Place<Count, Rows>>,
                        OverSummaries<V, Count, Batch<Rows, Count>, Rows>,
                    >::on(
                        |difference| difference.bits().add_sat(&ranks).fours(),
                        |rank| rank.eights(),
                    ),
                    (
                        view::tile::<Batches<Rows, Count>, 1, Tile<Count, Rows>, _>(
                            shifted.view(),
                            batch,
                        ),
                        view::tile::<Batches<Rows, Count>, 1, Place<Count, Rows>, _>(
                            rank.view_mut(),
                            batch,
                        ),
                    ),
                );
            }
            rank
        }
    }

    /// Each chip's partner in each round: the chip whose index differs in the round's bit.
    const fn partners<const N: usize>() -> [[usize; N]; N] {
        assert!(N.is_power_of_two() && N > 1);
        let mut partners = [[0; N]; N];
        let (mut round, mut bit) = (0, 1);
        while bit < N {
            let mut chip = 0;
            while chip < N {
                partners[round][chip] = chip ^ bit;
                chip += 1;
            }
            (round, bit) = (round + 1, bit * 2);
        }
        partners
    }
}

pub mod readout {
    //! Greedy tokens of rows on several chips, each of which holds its part of the head.

    use crate::tensor::scalar::F32;
    use crate::tensor::view;
    use core::marker::PhantomData;

    use crate::tensor::prelude::*;

    use super::per_chip::{At, ChipRows, FEW, Lone, MANY, PerChip, Window};
    use super::score::{Head, Pass};
    use crate::functional::normalization::{Element, Epsilon, FeatureSlices, Spread, rms_norm};
    use crate::primitives::contramap::moves::{dma, fill, put};

    const ONE: usize = 1.0_f32.to_bits() as usize;

    /// A window's rows of each of the `P` chips in turn, which the head scores at once.
    #[derive(Clone, Debug)]
    struct Together<P, const W: usize>(PhantomData<P>);

    impl<P: AxisName, const W: usize> AxisName for Together<P, W> {
        const NAME: Ident = Ident::new("Together");
        const SIZE: usize = P::SIZE * W;
    }

    /// What the rows behind the last layer pass before the head.
    pub(crate) trait Settle<H: AxisName, X: M> {
        fn settle<Rows: AxisName>(
            &self,
            device: &mut Device,
            rows: Spread<H, Rows, X>,
        ) -> Spread<H, Rows, X>;
    }

    /// A norm of one plus this gain, and of this epsilon.
    impl<H: AxisName, X: M> Settle<H, X> for (&HbmTensor<bf16, X, m![H]>, &Epsilon<X>) {
        #[inline]
        fn settle<Rows: AxisName>(
            &self,
            device: &mut Device,
            rows: Spread<H, Rows, X>,
        ) -> Spread<H, Rows, X> {
            rms_norm(device, (&rows, &(self.0, F32::<ONE>), self.1))
        }
    }

    /// Nothing: the last layer already normalizes them.
    impl<H: AxisName, X: M> Settle<H, X> for () {
        #[inline]
        fn settle<Rows: AxisName>(
            &self,
            _: &mut Device,
            rows: Spread<H, Rows, X>,
        ) -> Spread<H, Rows, X> {
            rows
        }
    }

    /// A greedy head whose parts lie on several chips.
    pub(crate) struct ChipHead;

    impl ChipHead {
        /// The tokens that follow the first `count` of the rows `hidden` that each of the `P` chips of
        /// `X` selects: every chip scores all of them, by the greedy head of what `norm` makes of them.
        /// The tokens past them are unspecified.
        #[inline]
        pub(crate) fn read<const N: usize, X, P, R, Held, V, H, G>(
            device: &mut Device,
            (hidden, selected): (&HbmTensor<bf16, X, m![Held, H]>, &PerChip<X, P, R>),
            count: usize,
            norm: G,
            head: Head<'_, X, H, V>,
        ) -> PerChip<X, P, R>
        where
            X: M + 'static,
            P: AxisName,
            R: AxisName,
            Held: AxisName,
            V: AxisName,
            H: AxisName,
            G: Settle<H, X>,
        {
            let rows = (hidden, selected);
            let mut tokens = PerChip::<X, P, R>::new();
            // The tokens of every window of `$window` rows a chip, or of one half as large if it holds
            // all: the head takes as long for a window that is half empty.
            macro_rules! windows {
                ($window:expr) => {
                    if count <= $window / 2 {
                        ChipHead::window::<N, { $window / 2 }, _, _, _, _, _, _, _>(
                            device,
                            rows,
                            &norm,
                            &head,
                            (&mut tokens, 0),
                        );
                    } else {
                        for at in 0..count.div_ceil($window) {
                            ChipHead::window::<N, { $window }, _, _, _, _, _, _, _>(
                                device,
                                rows,
                                &norm,
                                &head,
                                (&mut tokens, at),
                            );
                        }
                    }
                };
            }
            // A window is the most rows that the registers hold of every chip.
            if count <= FEW {
                ChipHead::window::<N, FEW, _, _, _, _, _, _, _>(
                    device,
                    rows,
                    &norm,
                    &head,
                    (&mut tokens, 0),
                );
            } else if const { Pass::<H, V>::holds(N * MANY) } {
                windows!(MANY)
            } else if const { Pass::<H, V>::holds(N * MANY / 2) } {
                windows!(MANY / 2)
            } else {
                windows!(MANY / 4)
            }
            tokens
        }

        /// The tokens of window `at` of each chip's rows.
        #[inline]
        fn window<const N: usize, const W: usize, X, P, R, Held, V, H, G>(
            device: &mut Device,
            (hidden, selected): (&HbmTensor<bf16, X, m![Held, H]>, &PerChip<X, P, R>),
            norm: &G,
            head: &Head<'_, X, H, V>,
            (tokens, at): (&mut PerChip<X, P, R>, usize),
        ) where
            X: M + 'static,
            P: AxisName,
            R: AxisName,
            Held: AxisName,
            V: AxisName,
            H: AxisName,
            G: Settle<H, X>,
        {
            let rows = ChipRows::lookup::<N, W, X, P, R, Held, H>(device, hidden, selected, at);
            let rows = norm.settle(device, rows);
            let rows = ChipHead::exchange::<N, W, X, P, R, H>(device, &rows);
            let chosen = head.first::<N, Together<P, W>>(device, &rows);
            let chosen: Lone<X, m![P, R % ({ At<R, W> })]> = view::relabel(chosen);
            put(
                device,
                chosen.view(),
                view::tile::<
                    m![R / ({ At<R, W> })],
                    1,
                    m![P, 1 #{!} (R / ({ At<R, W> })), R % ({ At<R, W> })],
                    _,
                >(tokens.view_mut(), at),
            );
        }

        /// The round that brings each chip the part of chip `owner`.
        const fn rounds<const N: usize>() -> [[usize; N]; N] {
            let mut at = [[0; N]; N];
            let mut owner = 0;
            while owner < N {
                let mut chip = 0;
                while chip < N {
                    at[owner][chip] = (owner + N - chip) % N;
                    chip += 1;
                }
                owner += 1;
            }
            at
        }

        /// The `rows` of every chip, chip by chip, on each of them.
        #[inline]
        fn exchange<const N: usize, const W: usize, X, P, R, H>(
            device: &mut Device,
            rows: &Spread<H, Window<R, W>, X>,
        ) -> Spread<H, Together<P, W>, X>
        where
            X: M + 'static,
            P: AxisName,
            R: AxisName,
            H: AxisName,
        {
            type Every<X, P, R, H, const W: usize> =
                DmTensor<bf16, X, m![2], FeatureSlices<H>, m![P, { Element<H, Window<R, W>> }]>;
            let mut ring = Every::<X, P, R, H, W>::new();
            #[unroll]
            for round in 0..N {
                let part: Spread<H, Window<R, W>, X> =
                    dma(device, (rows, const { ChipRows::rotations::<N>() }[round]));
                fill(
                    device,
                    part.view(),
                    view::tile::<m![P], 1, m![1 #{!} P, { Element<H, Window<R, W>> }], _>(
                        ring.view_mut(),
                        round,
                    ),
                );
            }
            let mut every = Every::<X, P, R, H, W>::new();
            #[unroll]
            for owner in 0..N {
                let part: Spread<H, Window<R, W>, X> = dma(
                    device,
                    ring.chip_slice::<m![P], Element<H, Window<R, W>>>(
                        const { ChipHead::rounds::<N>() }[owner],
                    ),
                );
                fill(
                    device,
                    part.view(),
                    view::tile::<m![P], 1, m![1 #{!} P, { Element<H, Window<R, W>> }], _>(
                        every.view_mut(),
                        owner,
                    ),
                );
            }
            view::relabel(every)
        }
    }
}

pub mod turn {
    //! A rotation whose coefficients registers hold.

    use crate::primitives::order::Lanes as _;
    use crate::primitives::order::Packets;
    use crate::primitives::zip_with::Interleave;
    use crate::primitives::{Transport, ZipWith, contramap, zip_with};
    use crate::tensor::dm;
    use crate::tensor::layout::Cells;
    use crate::tensor::prelude::*;
    use crate::tensor::view;

    /// A rotation whose coefficients registers hold.
    pub(crate) struct HeldTurn;

    impl HeldTurn {
        /// Rows turned by coefficients already in the vector registers.
        pub(crate) fn rotate<
            Head: AxisName,
            Rotated: AxisName,
            Chips: M,
            C: M,
            S: M + Cells,
            RowElem: Cells,
            VrfE: M + 'static,
        >(
            device: &mut Device,
            input: DmTensorView<'_, bf16, Chips, C, S, m![{ RowElem }, Head]>,
            low: &VrfTensor<f32, Chips, C, S, VrfE>,
            high: &VrfTensor<f32, Chips, C, S, VrfE>,
        ) -> DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]> {
            HeldTurn::check::<Head, Rotated, RowElem, VrfE>();
            let half_chunks = const { Rotated::SIZE / 32 };
            let x_low =
                HeldTurn::dup_half::<Head, Rotated, _, _, _, _>(&mut *device, input.clone(), 0);
            let x_high = HeldTurn::dup_half::<Head, Rotated, _, _, _, _>(
                &mut *device,
                input.clone(),
                half_chunks,
            );
            type Whole<RowElem, Part> = Packets<m![{ RowElem }], m![{ Part } % 16]>;
            let rot_bf16 = zip_with(
                &mut *device,
                ZipWith::<
                    DmTensor<bf16, Chips, C, S, m![{ RowElem }, Rotated]>,
                    Interleave<m![{ RowElem }, Rotated / 8]>,
                >::eights(|halves| {
                    halves
                        .fours()
                        .mul(low, ())
                        .mul1((), high)
                        .zip_add()
                        .eights()
                }),
                (x_low.view(), x_high.view()),
            );
            let mut out = contramap::<
                DmTensor<bf16, Chips, C, S, m![{ RowElem }, Head]>,
                { Transport::Direct(Tu::Main) },
                Packets<m![{ RowElem }, Head / 16], m![Head % 16]>,
                _,
            >(&mut *device, input);
            for c in 0..const { Rotated::SIZE / 16 } {
                let src = view::tile::<
                    m![Rotated / 16],
                    1,
                    m![{ RowElem }, Rotated / 16 = 1 # (Rotated / 16), Rotated % 16],
                    _,
                >(rot_bf16.view(), c);
                let chunk = contramap::<
                    DmTensor<bf16, Chips, C, S, m![{ RowElem }, Rotated % 16]>,
                    { Transport::Direct(Tu::Main) },
                    Whole<RowElem, Symbol<Rotated>>,
                    _,
                >(&mut *device, src);
                let head_chunk = view::relabel::<
                    DmTensorView<_, Chips, C, S, m![{ RowElem }, Head % 16]>,
                    _,
                >(chunk.view());
                type Place<RowElem, Head> =
                    m![{ RowElem }, Head / 16 = 1 #{!} (Head / 16), Head % 16];
                contramap::<
                    DmTensor<bf16, Chips, C, S, Place<RowElem, Head>>,
                    { Transport::Direct(Tu::Main) },
                    Whole<RowElem, Symbol<Head>>,
                    _,
                >(
                    &mut *device,
                    (
                        head_chunk,
                        view::tile::<m![Head / 16], 1, Place<RowElem, Head>, _>(out.view_mut(), c),
                    ),
                );
            }
            out
        }

        fn check<Head: AxisName, Rotated: AxisName, RowElem: M + 'static, VrfE: M + 'static>() {
            const {
                assert!(
                    Rotated::SIZE >= 32 && Rotated::SIZE.is_multiple_of(32),
                    "VRF Rotary requires Rotated >= 32 and divisible by 32"
                );
                assert!(
                    Head::SIZE >= Rotated::SIZE && Head::SIZE.is_multiple_of(16),
                    "VRF Rotary requires Head >= Rotated and divisible by 16"
                );
                let (vrf_rows, vrf_tail) = VrfE::CONST
                    .try_split_tail(Rotated::SIZE)
                    .expect("a whole tail");
                assert!(
                    vrf_tail.eq(Symbol::<Rotated>::CONST),
                    "VRF Rotary coefficient table must end with Rotated axis"
                );
                assert!(
                    RowElem::CONST.contains_map(vrf_rows),
                    "VRF Rotary coefficient leading axes must be contained in input RowElem"
                );
            }
        }

        fn dup_half<
            Head: AxisName,
            Rotated: AxisName,
            Chips: M,
            C: M,
            S: M + Cells,
            RowElem: M + Cells,
        >(
            device: &mut Device,
            input: DmTensorView<'_, bf16, Chips, C, S, m![{ RowElem }, Head]>,
            src_base: usize,
        ) -> DmTensor<f32, Chips, C, S, m![{ RowElem }, Rotated]> {
            let half_chunks = const { Rotated::SIZE / 32 };
            let mut dup: DmTensor<f32, Chips, C, S, m![{ RowElem }, Rotated]> = dm();
            for c in 0..half_chunks {
                let src = view::tile::<
                    m![Head / 16],
                    1,
                    m![{ RowElem }, Head / 16 = 1 # (Head / 16), Head % 16],
                    _,
                >(input.clone(), src_base + c);
                type Eights<RowElem, Part> =
                    Packets<m![{ RowElem }, { Part } / 8], m![{ Part } % 8]>;
                let chunk = contramap::<
                    DmTensor<f32, Chips, C, S, m![{ RowElem }, Head % 16]>,
                    { Transport::Direct(Tu::Main) },
                    Eights<RowElem, m![Head % 16]>,
                    _,
                >(&mut *device, src);
                let rot_chunk = view::relabel::<
                    DmTensorView<_, Chips, C, S, m![{ RowElem }, Rotated % 16]>,
                    _,
                >(chunk.view());
                for rep in 0..2usize {
                    let dst_c = c + rep * half_chunks;
                    type Place<RowElem, Rotated> =
                        m![{ RowElem }, Rotated / 16 = 1 #{!} (Rotated / 16), Rotated % 16];
                    contramap::<
                        DmTensor<f32, Chips, C, S, Place<RowElem, Rotated>>,
                        { Transport::Direct(Tu::Main) },
                        Eights<RowElem, m![Rotated % 16]>,
                        _,
                    >(
                        &mut *device,
                        (
                            rot_chunk.clone(),
                            view::tile::<m![Rotated / 16], 1, Place<RowElem, Rotated>, _>(
                                dup.view_mut(),
                                dst_c,
                            ),
                        ),
                    );
                }
            }
            dup
        }
    }
}

pub mod quantized {
    //! FP8 codes of rows under scales that registers hold, and the scale of a row that several slices
    //! split.

    use crate::primitives::order::Lanes as _;
    use crate::tensor::layout::Cells;
    use crate::tensor::prelude::*;
    use crate::tensor::scalar::Readable;
    use crate::tensor::view;

    use crate::functional::quantization::FLOOR;
    use crate::primitives::hardware::ve::Lays;
    use crate::primitives::order::{Dense, Packets};
    use crate::primitives::reduce::Along;
    use crate::primitives::{Map, Reduce, map, reduce};
    use crate::tensor::layout::{AxisFactor, FetchWidth, same_mapping};
    use crate::tensor::scalar::Finite;

    type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

    /// Rows as FP8 codes under a scale each.
    pub(crate) struct RowsQuantized;

    impl RowsQuantized {
        /// Codes of `D` rows under one scale each that a register holds.
        pub(crate) fn encode_run<D, X: M, C: M, S: M, Lead: M, Inner: M + 'static, V: M>(
            device: &mut Device,
            input: &Dm<D, X, C, S, Pair<Lead, Inner>>,
            scale: &VrfTensor<f32, X, C, S, V>,
        ) -> Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>
        where
            D: Readable,
        {
            RowsQuantized::encode_view(device, input.view(), scale)
        }

        /// [`encode_rows`] of one row.
        pub(crate) fn encode_row<D, X: M, C: M, S: M + Cells, Inner: Cells, V: M>(
            device: &mut Device,
            input: &Dm<D, X, C, S, Inner>,
            scale: &VrfTensor<f32, X, C, S, V>,
        ) -> Dm<f8e4m3, X, C, S, Inner>
        where
            D: Readable,
        {
            let row =
                view::relabel::<DmTensorView<_, X, C, S, Pair<m![1], Inner>>, _>(input.view());
            view::relabel(RowsQuantized::encode_view(device, row, scale))
        }

        fn encode_view<D, X: M, C: M, S: M, Lead: M, Inner: M + 'static, V: M>(
            device: &mut Device,
            input: DmTensorView<'_, D, X, C, S, Pair<Lead, Inner>>,
            scale: &VrfTensor<f32, X, C, S, V>,
        ) -> Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>
        where
            D: Readable,
        {
            const { assert!(Inner::SIZE >= 8 && Inner::SIZE.is_multiple_of(8)) };
            type Order<Lead, Inner> = Packets<
                m![{ Lead }, { Inner } / 8],
                m![{ Inner } % 8],
                m![{ Inner } % 8],
                m![{ Lead }, { Inner } / ({ Symbol<FetchWidth<bf16, Inner>> })],
                m![{ Inner } % ({ Symbol<FetchWidth<bf16, Inner>> })],
            >;
            if const { D::BITS == 16 } {
                map(
                    device,
                    Map::<Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>, Order<Lead, Inner>>::on(|x| {
                        x.fours().div(scale).eights()
                    }),
                    input,
                )
            } else {
                map(
                    device,
                    Map::<
                        Dm<f8e4m3, X, C, S, Pair<Lead, Inner>>,
                        Packets<m![{ Lead }, { Inner } / 8], m![{ Inner } % 8]>,
                    >::on(|x| x.fours().div(scale).eights()),
                    input,
                )
            }
        }

        /// The scale of one row, `K` of whose elements lie in a slice, in a packet of its own: slices
        /// of `DstS` that hold every part take the scale of all.
        pub(crate) fn scale_row<
            X: M,
            C: M,
            SrcS: Cells,
            DstS: M + 'static + Cells,
            K: AxisFactor,
        >(
            device: &mut Device,
            input: &Dm<bf16, X, C, SrcS, K>,
        ) -> Dm<f32, X, C, DstS, m![1 # 8]> {
            const { assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8)) };
            type Wide<K> = m![{ K } / ({ Symbol<FetchWidth<bf16, K>> })];
            type Fetch<K> = m![{ K } % ({ Symbol<FetchWidth<bf16, K>> })];
            RowsQuantized::scale_along::<
                _,
                _,
                _,
                _,
                _,
                _,
                K::Axis,
                m![{ K } / 8],
                m![{ K } % 8],
                Wide<K>,
                Fetch<K>,
                m![1],
                _,
                m![1 # 8],
            >(device, input.view())
        }

        /// The scales of rows of `D` whose features have digits on both sides of them, as [`scale_row`]
        /// joins slices.
        pub(crate) fn scale_split<D, X, C, SrcS, DstS, OuterK, Lead, InnerK>(
            device: &mut Device,
            input: &Dm<D, X, C, SrcS, Pair<OuterK, Pair<Lead, InnerK>>>,
        ) -> Dm<f32, X, C, DstS, Lead>
        where
            D: Readable,
            X: M,
            C: M,
            SrcS: Cells,
            DstS: M + 'static + Cells,
            OuterK: AxisFactor,
            Lead: M + Cells,
            InnerK: AxisFactor<Axis = OuterK::Axis>,
        {
            const {
                assert!(InnerK::SIZE > 0 && InnerK::SIZE.is_multiple_of(8));
                assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(2));
            }
            type Time<O, L, I> = m![{ O }, { L }, { I } / 8];
            RowsQuantized::scale_along::<
                _,
                _,
                _,
                _,
                _,
                _,
                OuterK::Axis,
                Time<OuterK, Lead, InnerK>,
                m![{ InnerK } % 8],
                Time<OuterK, Lead, InnerK>,
                m![{ InnerK } % 8],
                Lead,
                _,
                Dense,
            >(device, input.view())
        }

        /// The scale of `Rows` rows read in `Time` packets of `Packet`: their largest magnitudes over
        /// `A`, and over the slices that `DstS` does not tell apart.
        fn scale_along<D, X, C, SrcS, DstS, In, A, Time, Packet, Wide, Fetch, Rows, Out, Kept>(
            device: &mut Device,
            input: DmTensorView<'_, D, X, C, SrcS, In>,
        ) -> Dm<f32, X, C, DstS, Out>
        where
            D: Readable,
            X: M,
            C: M,
            SrcS: Cells,
            DstS: Cells,
            In: M,
            A: AxisName,
            Time: M,
            Packet: M,
            Wide: M,
            Fetch: M,
            Rows: M,
            Out: M + Cells,
            Kept: Lays<f32, m![1 # 8]>,
        {
            if const { same_mapping::<SrcS, DstS>() } {
                let scales = reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Max },
                        Dm<f32, X, C, SrcS, Out>,
                        Along<A, Packets<Time, Packet, Packet, Wide, Fetch>, Rows, Kept>,
                    >::on(
                        |x| x.abs().fours(),
                        |largest| largest.div(f8e4m3::LARGEST).pad().max(FLOOR),
                    ),
                    input,
                );
                view::relabel(scales)
            } else {
                reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Max },
                        Dm<f32, X, C, DstS, Out>,
                        Along<A, Packets<Time, Packet, Packet, Wide, Fetch>, Rows, Kept, true>,
                    >::on(
                        |x| x.abs().fours(),
                        |largest| largest.div(f8e4m3::LARGEST).pad().max(FLOOR),
                    ),
                    input,
                )
            }
        }

        /// Each row's scale by its largest magnitude, reduced over the slices where `DstS` joins them.
        pub(crate) fn scale_run<
            const T: Tu,
            X: M,
            C: M,
            SrcS: Cells,
            DstS: Cells,
            Lead: M + Cells,
            K: AxisFactor + 'static,
        >(
            device: &mut Device,
            input: &Dm<bf16, X, C, SrcS, Pair<Lead, K>>,
        ) -> Dm<f32, X, C, DstS, Lead>
        where
            Device: AsMut<TuContext<T>>,
        {
            const {
                assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
                assert!(Lead::SIZE > 0 && Lead::SIZE.is_multiple_of(2));
            }
            type Order<Lead, K> = Packets<
                m![{ Lead }, { K } / 8],
                m![{ K } % 8],
                m![{ K } % 8],
                m![{ Lead }, { K } / ({ Symbol<FetchWidth<bf16, K>> })],
                m![{ K } % ({ Symbol<FetchWidth<bf16, K>> })],
            >;
            if const { same_mapping::<SrcS, DstS>() } {
                let scales = reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Max },
                        Dm<f32, X, C, SrcS, Lead>,
                        Along<K::Axis, Order<Lead, K>, Lead, Dense>,
                        T,
                    >::on(
                        |x| x.abs().fours(),
                        |largest| largest.div(f8e4m3::LARGEST).pad().max(FLOOR),
                    ),
                    input.view(),
                );
                view::relabel(scales)
            } else {
                reduce(
                    device,
                    Reduce::<
                        { ReduceOp::Max },
                        Dm<f32, X, C, DstS, Lead>,
                        Along<K::Axis, Order<Lead, K>, Lead, Dense, true>,
                        T,
                    >::on(
                        |x| x.abs().fours(),
                        |largest| largest.div(f8e4m3::LARGEST).pad().max(FLOOR),
                    ),
                    input.view(),
                )
            }
        }
    }
}

pub mod ffn {
    //! The output projection, norm and SwiGLU that end a layer, over two chips.

    use crate::tensor::prelude::*;

    use self::map::{HalfOut, Pass};

    // A chip has half of every width but the hidden one. A pass gives `OutPass`, `UpPass` or `DownPass`
    // outputs.
    axes![
        Hidden = 5120,
        Mixed = 3072,
        Inner = 8704,
        OutPass = 2560,
        UpPass = 2176,
        DownPass = 1280,
        OutPasses = 2,
        UpPasses = 8,
        DownPasses = 4,
        Part80 = 80,
        Part96 = 96,
        Part136 = 136,
        Part160 = 160,
        Part320 = 320,
        Part544 = 544,
        Two = 2,
        Eight = 8,
        Lane32 = 32,
    ];

    /// The mixer's output projection, half of the hidden width a pass.
    pub struct Output;
    /// The gate and up projections, a quarter of a chip's inner width a pass.
    pub struct Expand;
    /// The down projection, a quarter of the hidden width a pass.
    pub struct Reduce;

    impl Pass for Output {
        type Passes = OutPasses;
        type Out = OutPass;
        type In = Mixed;
        type OutPart = Part320;
        type InPart = Part96;
        type Kept = Part160;
        type OutPacket = Two;
        type InPacket = Lane32;
        type Copies = m![8];
        type Splits = m![2];
        type Inputs = m![32];
    }

    impl Pass for Expand {
        type Passes = UpPasses;
        type Out = UpPass;
        type In = Hidden;
        type OutPart = Part544;
        type InPart = Part80;
        type Kept = Part136;
        type OutPacket = Eight;
        type InPacket = Eight;
        type Copies = m![4];
        type Splits = m![4];
        type Inputs = m![64];
    }

    impl Pass for Reduce {
        type Passes = DownPasses;
        type Out = DownPass;
        type In = Inner;
        type OutPart = Part320;
        type InPart = Part136;
        type Kept = Part80;
        type OutPacket = Eight;
        type InPacket = Eight;
        type Copies = m![4];
        type Splits = m![4];
        type Inputs = m![64];
    }

    /// Half of the hidden width.
    pub(crate) type HalfH = Symbol<HalfOut<Hidden>>;

    pub mod few {
        //! The end of a layer of up to 32 rows: every slice group holds a copy of the rows.

        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::arithmetic::Pointwise;
        use super::map::{
            CodedRows, Codes, Neighbors, Pairs, Products, Rows, ScaleVrf, Scales, Tiled, Weights,
        };
        use super::{DownPass, Expand, Hidden, Inner, Mixed, OutPass, Output, Reduce, UpPass};
        use crate::functional::activation::swiglu;
        use crate::functional::normalization::{EPSILON, rms_norm};
        use crate::primitives::contramap::AllGather;
        use crate::primitives::contramap::moves::{dma, store_first};
        use crate::primitives::{Transport, contramap};
        use crate::tensor::layout::SizeOf;
        use crate::tensor::scalar::F32;

        const ONE: usize = 1.0_f32.to_bits() as usize;

        axes![Chip = 2, Side = 2, Half = 2];

        pub type Chips = m![Chip];
        pub type Row<R> = HbmTensor<bf16, Chips, m![R, Hidden]>;
        /// What each chip adds to the rows.
        pub type Partial<R> = HbmTensor<bf16, Chips, m![Side, R, Hidden]>;
        /// [`Partial`] as a gather leaves it: a copy on each chip, which names none of them.
        type Copied<R> = HbmTensor<bf16, m![2], m![Side, R, Hidden]>;

        /// Groups of eight of the rows a register holds, and as many copies of what they share.
        type Groups<R> = m![R / 8 # 16];
        type Copies<R> = m![{ Resize<Broadcast<16>, Symbol<SizeOf<m![R / 8]>>> } # 16];
        type NormCl<R> = m![R / (R / 2)];
        type NormSl<R> = m![1 # (32 / R), R % (R / 2), Hidden / 320];
        /// The rows of a layer over both clusters' slices.
        pub type NormRows<R> = DmTensor<bf16, Chips, NormCl<R>, NormSl<R>, m![1, Hidden % 320]>;
        type Gain<R> = DmTensor<bf16, Chips, NormCl<R>, NormSl<R>, m![Hidden % 320]>;
        /// Whole rows, one a slice, which HBM takes in long bursts.
        type Burst<R> = DmTensor<bf16, Chips, NormCl<R>, m![R % (R / 2) # 256], m![Hidden]>;
        type Staged<P, R, E> = DmTensor<bf16, Chips, Pairs<P>, m![R # 256], E>;
        type Gates<R> = Tiled<Expand, Chips, Pairs<Expand>, m![R], Groups<R>, m![Half]>;
        type Sums<R> = Tiled<Reduce, Chips, Pairs<Reduce>, m![R], Groups<R>, m![Half]>;

        pub type FewOutWeights<R> = (
            Codes<Output, Chips, Pairs<Output>>,
            Scales<Output, Chips, Pairs<Output>, Groups<R>>,
        );

        /// Codes of a pass of the gates.
        pub type GateCodes = Codes<Expand, Chips, Pairs<Expand>>;

        /// Weights of [`ShortRows::back`] that load before it, each behind work that moves nothing.
        pub struct Ahead<R: AxisName> {
            pub output: FewOutWeights<R>,
            pub gates: [GateCodes; 2],
        }

        /// A layer of up to 32 rows before the last pass of its reduction. Registers hold `D` rows, of
        /// which the first are `R`.
        pub struct Reducing<R: AxisName, D: AxisName> {
            residual: Row<R>,
            rows: Rows<Reduce, Chips, Pairs<Reduce>, m![D], Groups<D>>,
            kept: Sums<D>,
            codes: Codes<Reduce, Chips, Pairs<Reduce>>,
            scales: ScaleVrf<Reduce, Chips, Pairs<Reduce>, Groups<D>>,
        }

        impl<R: AxisName, D: AxisName> Reducing<R, D> {
            /// The new residual and what each chip adds to it.
            #[inline]
            pub fn finish(self, device: &mut Device, live: usize) -> (Row<R>, Partial<R>) {
                let Self {
                    residual,
                    rows,
                    kept,
                    codes,
                    scales,
                } = self;
                let kept = rows.by_into(device, kept, 1, &codes, &scales);
                drop((rows, codes, scales));
                let kept: Sums<R> = view::relabel(kept);
                let staged: Staged<Reduce, R, m![Half, DownPass]> = dma(device, &kept);
                drop(kept);
                type Reduced<R> =
                    HbmTensor<bf16, m![2], m![Chip, R, Half, { Pairs<Reduce> }, DownPass]>;
                let partial = contramap::<Reduced<R>, { Transport::Tdma }, AllGather, _>(
                    device,
                    (&staged, live),
                );
                let partial: Copied<R> = view::relabel(partial);
                (residual, view::relabel(partial))
            }
        }

        /// A feedforward of few rows.
        pub struct ShortRows;

        impl ShortRows {
            /// Codes of pass `at` of the gates.
            #[inline]
            pub fn load_gate(
                device: &mut Device,
                expand: &Weights<Expand, Chips>,
                at: usize,
            ) -> GateCodes {
                Neighbors::<Expand>::load_bytes::<_>(device, expand, at)
            }

            #[inline]
            pub fn load_out<R: AxisName>(
                device: &mut Device,
                output: &Weights<Output, Chips>,
            ) -> FewOutWeights<R> {
                Neighbors::<Output>::load_pass::<_, Copies<R>, Groups<R>>(device, output, 0)
            }

            /// The mixer's output projected and added to the rows `held`, then the SwiGLU of its norm up to
            /// the last pass. Registers hold `G` rows for the gates.
            #[inline]
            pub fn back<R: AxisName, G: AxisName, D: AxisName>(
                device: &mut Device,
                mixed: &HbmTensor<bf16, Chips, m![R, Mixed]>,
                held: NormRows<R>,
                output: &Weights<Output, Chips>,
                ahead: Option<Ahead<R>>,
                (gain, expand, reduce): (
                    &HbmTensor<bf16, Chips, m![Hidden]>,
                    &Weights<Expand, Chips>,
                    &Weights<Reduce, Chips>,
                ),
                live: usize,
            ) -> Reducing<R, D> {
                let rows =
                    CodedRows::land_packed::<Output, _, Pairs<Output>, R, R>(device, mixed, live);
                let ((codes, scales), gates) = match ahead {
                    Some(Ahead {
                        output,
                        gates: [first, second],
                    }) => {
                        let third = ShortRows::load_gate(device, expand, 2);
                        (output, Some((first, second, third)))
                    }
                    None => (ShortRows::load_out::<R>(device, output), None),
                };
                let rows = CodedRows::quantize_among::<Output, _, _, R, R, Groups<R>>(device, rows);
                let scales = CodedRows::channel::<Output, _, _, _>(device, &scales);
                let gain: Gain<R> = dma(device, gain);
                let kept: Products<Output, _, _, m![R], Groups<R>> =
                    rows.by(device, &codes, &scales);
                drop((rows, codes, scales));
                let staged: Staged<Output, R, m![OutPass]> = dma(device, &kept);
                drop(kept);
                type Gathered<R> = HbmTensor<bf16, m![2], m![Chip, R, { Pairs<Output> }, OutPass]>;
                let partial = contramap::<Gathered<R>, { Transport::Tdma }, AllGather, _>(
                    device,
                    (&staged, live),
                );
                let partial: Copied<R> = view::relabel(partial);
                let partial: Partial<R> = view::relabel(partial);
                let own: NormRows<R> = dma(device, (&partial, 0usize));
                let other: NormRows<R> = dma(device, (&partial, 1usize));
                drop(partial);
                let sum = Pointwise::sum3(device, &own, &other, &held);
                drop((own, other, held));

                // The scales load behind the norm, so that the codes follow each other without a gap.
                let [s0, s1, s2, s3] = [0, 1, 2, 3].map(|at| {
                    Neighbors::<Expand>::load_scales::<_, Copies<G>, Groups<G>>(device, expand, at)
                });
                let rows = rms_norm(device, (&sum, (gain.view(), F32::<ONE>), F32::<EPSILON>));
                let rows: Row<R> = if const { R::SIZE <= 8 } {
                    store_first::<_, m![R], _, _>(device, rows.view(), live)
                } else {
                    let rows: Burst<R> = dma(device, &rows);
                    store_first::<_, m![R], _, _>(device, rows.view(), live)
                };
                let rows =
                    CodedRows::land_packed::<Expand, _, Pairs<Expand>, R, G>(device, &rows, live);
                drop(gain);
                let last =
                    ShortRows::load_gate(device, expand, if gates.is_some() { 3 } else { 0 });
                let rows = CodedRows::quantize_among::<Expand, _, _, R, G, Groups<G>>(device, rows);
                type Tile<G> = Scales<Expand, Chips, Pairs<Expand>, Groups<G>>;
                // The next pass's codes load while this one runs.
                let step = |device: &mut Device,
                            kept: Gates<G>,
                            at: usize,
                            (codes, scales): (Codes<Expand, Chips, Pairs<Expand>>, Tile<G>),
                            next: Option<usize>| {
                    let scales = CodedRows::channel::<Expand, _, _, _>(device, &scales);
                    let next = next.map(|next| ShortRows::load_gate(device, expand, next));
                    let kept = rows.by_into(device, kept, at, &codes, &scales);
                    (kept, next)
                };
                let scales = |device: &mut Device| {
                    [0, 1].map(|at| {
                        Neighbors::<Reduce>::load_scales::<_, Copies<D>, Groups<D>>(
                            device, reduce, at,
                        )
                    })
                };
                let store = |device: &mut Device, sum: NormRows<R>| -> Row<R> {
                    if const { R::SIZE <= 8 } {
                        store_first::<_, m![R], _, _>(device, sum.view(), live)
                    } else {
                        let residual: Burst<R> = dma(device, &sum);
                        store_first::<_, m![R], _, _>(device, residual.view(), live)
                    }
                };
                let sums = |device: &mut Device, at: usize| {
                    Neighbors::<Reduce>::load_bytes::<_>(device, reduce, at)
                };
                let (gate, up, [d0, d1], residual, first) = if let Some((first, second, third)) =
                    gates
                {
                    // One load hides three passes, and the next one the last pass and the gating.
                    let downs = scales(device);
                    let residual = store(device, sum);
                    let down = sums(device, 0);
                    let (gate, _) = step(device, Gates::<G>::new(), 0, (first, s0), None);
                    let (gate, _) = step(device, gate, 1, (second, s1), None);
                    let (up, _) = step(device, Gates::<G>::new(), 0, (third, s2), None);
                    let (up, _) = step(device, up, 1, (last, s3), None);
                    (gate, up, downs, residual, Some(down))
                } else {
                    let (gate, second) = step(device, Gates::<G>::new(), 0, (last, s0), Some(1));
                    let (gate, third) = step(device, gate, 1, (second.unwrap(), s1), Some(2));
                    let (up, fourth) =
                        step(device, Gates::<G>::new(), 0, (third.unwrap(), s2), Some(3));
                    let downs = scales(device);
                    // No transfer waits behind the last codes.
                    let residual = store(device, sum);
                    let (up, _) = step(device, up, 1, (fourth.unwrap(), s3), None);
                    (gate, up, downs, residual, None)
                };
                drop(rows);

                let gate: Gates<R> = view::relabel(gate);
                let up: Gates<R> = view::relabel(up);
                let product = swiglu(device, (&gate, &up));
                drop((gate, up));
                let staged: Staged<Expand, R, m![Half, UpPass]> = dma(device, &product);
                drop(product);
                type Stored<R> = m![R, Half, { Pairs<Expand> }, UpPass];
                let rows = store_first::<Stored<R>, m![R], _, _>(device, staged.view(), live);
                drop(staged);
                let rows: HbmTensor<bf16, Chips, m![R, Inner]> = view::relabel(rows);

                let rows =
                    CodedRows::land_packed::<Reduce, _, Pairs<Reduce>, R, D>(device, &rows, live);
                let (first, early) = match first {
                    // Nothing moves until the first pass ends, so the last codes hide all of it.
                    Some(first) => (first, Some(sums(device, 1))),
                    None => (sums(device, 0), None),
                };
                let rows = CodedRows::quantize_among::<Reduce, _, _, R, D, Groups<D>>(device, rows);
                let scales = CodedRows::channel::<Reduce, _, _, _>(device, &d0);
                let second = early.unwrap_or_else(|| sums(device, 1));
                let kept = rows.by_into(device, Sums::<D>::new(), 0, &first, &scales);
                drop((first, scales, d0));
                let scales = CodedRows::channel::<Reduce, _, _, _>(device, &d1);
                Reducing {
                    residual,
                    rows,
                    kept,
                    codes: second,
                    scales,
                }
            }
        }
    }

    pub mod map {
        //! One pass of a channel-scaled E4M3 projection: rows in registers by weights streamed from SRAM.

        use crate::tensor::dm;
        use crate::tensor::layout::Cells;
        use crate::tensor::view;
        use core::marker::PhantomData;

        use crate::tensor::prelude::*;

        use super::super::quantized::RowsQuantized;
        use crate::primitives::contract::product;
        use crate::primitives::contramap::moves::{dma, fill_first, hold};
        use crate::tensor::layout::SizeOf;
        use crate::tensor::memory::{Dram, Memory};
        use crate::tensor::quantization::{Quantization, Scaled};

        /// How one pass of a projection lies over a cluster's slices: a slice holds `OutPart` outputs and
        /// `InPart` inputs, and keeps `Kept` outputs of eight rows once the inputs are summed.
        pub trait Pass: 'static {
            /// Passes of a chip's part of the matrix, `Out` outputs each.
            type Passes: AxisName;
            type Out: AxisName;
            type In: AxisName;
            type OutPart: AxisName;
            type InPart: AxisName;
            type Kept: AxisName;
            /// Outputs and inputs of a contraction packet.
            type OutPacket: AxisName;
            type InPacket: AxisName;
            /// Copies of the rows over the slices: one an output part, `Splits` of them kept apart.
            type Copies: Cells;
            type Splits: Cells;
            /// Slices that share a row's inputs.
            type Inputs: Cells;
        }

        type Passes<P> = Symbol<<P as Pass>::Passes>;
        type Out<P> = Symbol<<P as Pass>::Out>;
        type In<P> = Symbol<<P as Pass>::In>;
        type OutPart<P> = Symbol<<P as Pass>::OutPart>;
        type InPart<P> = Symbol<<P as Pass>::InPart>;
        type Kept<P> = Symbol<<P as Pass>::Kept>;
        type OutPacket<P> = Symbol<<P as Pass>::OutPacket>;
        type InPacket<P> = Symbol<<P as Pass>::InPacket>;

        /// The slices of the weights and of the rows they meet.
        pub type Wide<P> = m![{ Out<P> } / ({ OutPart<P> }), { In<P> } / ({ InPart<P> })];
        /// The slices of the products; `Blocks` are the rows' groups of eight.
        pub type Narrow<P, Blocks> = m![
            { Out<P> } / ({ OutPart<P> }),
            { Out<P> } % ({ OutPart<P> }) / ({ Kept<P> }),
            { Blocks }
        ];

        pub type RowCodes<P, X, C, R> =
            DmTensor<f8e4m3, X, C, Wide<P>, m![{ R }, { In<P> } % ({ InPart<P> })]>;
        pub type RowScales<P, X, C, R, Blocks> =
            DmTensor<f32, X, C, Narrow<P, Blocks>, m![{ R } % 8]>;
        pub type Codes<P, X, C> = DmTensor<
            f8e4m3,
            X,
            C,
            Wide<P>,
            m![
                { Out<P> } % ({ OutPart<P> }) / ({ OutPacket<P> }),
                { In<P> } % ({ InPart<P> }) / ({ InPacket<P> }),
                { Out<P> } % ({ OutPacket<P> }),
                { In<P> } % ({ InPacket<P> })
            ],
        >;
        pub type Scales<P, X, C, Blocks> =
            DmTensor<f32, X, C, Narrow<P, Blocks>, m![{ Out<P> } % ({ Kept<P> })]>;
        pub type Products<P, X, C, R, Blocks> =
            DmTensor<bf16, X, C, Narrow<P, Blocks>, m![{ R } % 8, { Out<P> } % ({ Kept<P> })]>;

        /// [`Products`] of the passes `Tile`, side by side in each slice.
        pub type Tiled<P, X, C, R, Blocks, Tile> = DmTensor<
            bf16,
            X,
            C,
            Narrow<P, Blocks>,
            Pair<Tile, m![{ R } % 8, { Out<P> } % ({ Kept<P> })]>,
        >;

        type RowTrf<P, X, C, R> = TrfTensor<
            f8e4m3,
            X,
            C,
            Wide<P>,
            m![{ R } % 8],
            m![
                { In<P> } % ({ InPart<P> }) / ({ InPacket<P> }),
                { R } / 8,
                { In<P> } % ({ InPacket<P> })
            ],
        >;
        type RowVrf<P, X, C, R, Blocks> = VrfTensor<f32, X, C, Narrow<P, Blocks>, m![{ R } % 8]>;
        pub type ScaleVrf<P, X, C, Blocks> =
            VrfTensor<f32, X, C, Narrow<P, Blocks>, m![{ Out<P> } % ({ Kept<P> })]>;

        /// The rows of a pass in registers.
        pub struct Rows<P: Pass, X: M, C: M, R: M, Blocks: M> {
            codes: RowTrf<P, X, C, R>,
            scales: RowVrf<P, X, C, R, Blocks>,
        }

        impl<P: Pass, X: M, C: M, R: M + 'static, Blocks: M + 'static> Rows<P, X, C, R, Blocks> {
            #[inline]
            pub fn finish_scales(
                device: &mut Device,
                codes: RowTrf<P, X, C, R>,
                scales: &RowScales<P, X, C, R, Blocks>,
            ) -> Self {
                Self {
                    codes,
                    scales: hold(device, scales),
                }
            }

            #[inline]
            pub fn hold(
                device: &mut Device,
                codes: &RowCodes<P, X, C, R>,
                scales: &RowScales<P, X, C, R, Blocks>,
            ) -> Self {
                Self {
                    codes: hold(device, codes),
                    scales: hold(device, scales),
                }
            }

            /// The products with the weights `codes`, whose scales [`CodedRows::channel`] holds.
            #[inline]
            pub fn by(
                &self,
                device: &mut Device,
                codes: &Codes<P, X, C>,
                scales: &ScaleVrf<P, X, C, Blocks>,
            ) -> Products<P, X, C, R, Blocks> {
                product(device, (&self.codes, &self.scales, codes, scales))
            }

            /// [`Rows::by`] into tile `at` of `kept`, whose other tiles stay.
            #[inline]
            pub fn by_into<Tile: M + 'static>(
                &self,
                device: &mut Device,
                kept: Tiled<P, X, C, R, Blocks, Tile>,
                at: usize,
                codes: &Codes<P, X, C>,
                scales: &ScaleVrf<P, X, C, Blocks>,
            ) -> Tiled<P, X, C, R, Blocks, Tile> {
                product(
                    device,
                    ((kept, at), (&self.codes, &self.scales), (codes, scales)),
                )
            }
        }

        /// The clusters of two passes side by side.
        pub type Pairs<P> = m![{ Passes<P> } % 2];
        /// The clusters of the halves of eight passes.
        pub type Sides<P> = m![{ Passes<P> } / 4];

        /// A chip's part of a projection in HBM.
        pub type Packed<P> = Pair<
            Passes<P>,
            m![
                { Out<P> } / 32,
                { In<P> } / ({ InPart<P> }),
                { Out<P> } % 32 / ({ OutPacket<P> }),
                { In<P> } % ({ InPart<P> }) / ({ InPacket<P> }),
                { Out<P> } % ({ OutPacket<P> }),
                { In<P> } % ({ InPacket<P> })
            ],
        >;
        pub type Channels<P> = Pair<Passes<P>, m![{ Out<P> }]>;
        /// The codes and channel scales of every pass, in the memory `Held`.
        pub type Stored<P, X, Held> = Scaled<
            <Held as Memory>::Tensor<f8e4m3, X, Packed<P>>,
            <Held as Memory>::Tensor<f32, X, Channels<P>>,
            { Quantization::Fp8Channel },
        >;
        pub type Weights<P, X> = Stored<P, X, Dram>;

        /// The passes of `P` that the clusters `Clusters` take together: pass `at` of the digit `Tile`
        /// of `[Before, Tile, After]`.
        pub struct Taken<P, Before, Tile, After, Clusters>(
            PhantomData<(P, Before, Tile, After, Clusters)>,
        );

        /// Passes `2 at` and `2 at + 1`.
        pub type Neighbors<P> = Taken<P, m![1], m![{ Passes<P> } / 2], Pairs<P>, Pairs<P>>;
        /// Pass `at` of each half of the passes.
        pub type Halves<P> = Taken<P, Sides<P>, m![{ Passes<P> } % 4], m![1], Sides<P>>;
        /// Pass `at` on both clusters.
        pub type Same<P> = Taken<P, m![1], Passes<P>, m![1], m![2]>;

        /// What one pass of the digit `Tile` leaves of `[Before, Tile, After]`.
        type Left<Before, Tile, After> =
            m![{ Before }, { Tile } = 1 # ({ Symbol<SizeOf<Tile>> }), { After }];

        /// Half of a pass's outputs `O`, what a slice holds of a row on its way to HBM.
        #[derive(Clone, Debug)]
        pub struct HalfOut<O>(PhantomData<O>);

        impl<O: AxisName> AxisName for HalfOut<O> {
            const NAME: Ident = Ident::new("HalfOut");
            const SIZE: usize = O::SIZE / 2;
        }

        /// `R` rows where a pass reads them.
        pub type RowParts<P, X, C, R> =
            DmTensor<bf16, X, C, Wide<P>, m![R, { In<P> } % ({ InPart<P> })]>;

        /// The scale of each of `R` rows, on every slice that holds a part of them.
        type ScalesOf<P, X, C, R> =
            DmTensor<f32, X, C, m![{ <P as Pass>::Copies }, { <P as Pass>::Inputs }], m![R]>;

        impl<P: Pass, Before, Tile, After, Clusters> Taken<P, Before, Tile, After, Clusters>
        where
            Before: M + 'static,
            Tile: M + 'static,
            After: M + 'static,
            Clusters: M + 'static,
        {
            /// The codes of pass `at`. They take their final names as they load: a relabel after it
            /// would make the next pass wait for the whole transfer.
            #[inline]
            pub fn load_bytes<X: M + 'static>(
                device: &mut Device,
                weights: &Weights<P, X>,
                at: usize,
            ) -> Codes<P, X, Clusters> {
                let codes = view::tile::<
                    Tile,
                    1,
                    m![
                        { Left<Before, Tile, After> },
                        { Out<P> } / 32,
                        { In<P> } / ({ InPart<P> }),
                        { Out<P> } % 32 / ({ OutPacket<P> }),
                        { In<P> } % ({ InPart<P> }) / ({ InPacket<P> }),
                        { Out<P> } % ({ OutPacket<P> }),
                        { In<P> } % ({ InPacket<P> })
                    ],
                    _,
                >(weights.codes.view(), at);
                dma(device, codes)
            }

            /// The channel scales of pass `at`, a slice a copy of `Copied`.
            #[inline]
            fn copy_scales<X: M + 'static, Copied: M + 'static>(
                device: &mut Device,
                weights: &Weights<P, X>,
                at: usize,
            ) -> Scales<P, X, Clusters, Copied> {
                let scales = view::tile::<Tile, 1, m![{ Left<Before, Tile, After> }, { Out<P> }], _>(
                    weights.scales.view(),
                    at,
                );
                dma(device, scales)
            }

            /// The channel scales of pass `at`; `Copied` are their copies over `Blocks`.
            #[inline]
            pub fn load_scales<X: M + 'static, Copied: Cells, Blocks: Cells>(
                device: &mut Device,
                weights: &Weights<P, X>,
                at: usize,
            ) -> Scales<P, X, Clusters, Blocks> {
                let scales = Self::copy_scales::<X, Copied>(device, weights, at);
                view::relabel(scales)
            }

            /// Pass `at`, codes and scales. The scales take their names once the codes are on their
            /// way, which would wait for them otherwise.
            #[inline]
            pub fn load_pass<X: M + 'static, Copied: Cells, Blocks: Cells>(
                device: &mut Device,
                weights: &Weights<P, X>,
                at: usize,
            ) -> (Codes<P, X, Clusters>, Scales<P, X, Clusters, Blocks>) {
                let scales = Self::copy_scales::<X, Copied>(device, weights, at);
                let codes = Self::load_bytes::<X>(device, weights, at);
                (codes, view::relabel(scales))
            }
        }

        /// FP8 weights and rows as the passes of a projection hold them.
        pub struct CodedRows;

        impl CodedRows {
            /// The channel scales of a pass in registers.
            #[inline]
            pub fn channel<P: Pass, X: M, C: M, Blocks: M>(
                device: &mut Device,
                scales: &Scales<P, X, C, Blocks>,
            ) -> ScaleVrf<P, X, C, Blocks> {
                hold(device, scales)
            }

            /// The first `live` rows of HBM where a pass reads them, in both clusters and among `Pad` rows.
            #[inline]
            pub fn land_packed<
                P: Pass,
                X: M + 'static,
                C: M + 'static,
                R: AxisName,
                Pad: AxisName,
            >(
                device: &mut Device,
                rows: &HbmTensor<bf16, X, m![R, { In<P> }]>,
                live: usize,
            ) -> RowParts<P, X, C, Pad> {
                type Copied<P, X, Pad> = DmTensor<
                    bf16,
                    X,
                    m![2],
                    m![{ <P as Pass>::Copies }, { In<P> } / ({ InPart<P> })],
                    m![Pad, { In<P> } % ({ InPart<P> })],
                >;
                let mut landed: Copied<P, X, Pad> = dm();
                let place = view::front::<
                    m![1],
                    Symbol<Pad>,
                    Symbol<R>,
                    m![{ In<P> } % ({ InPart<P> })],
                    _,
                >(landed.view_mut());
                fill_first::<_, _, _, _, _, m![R]>(device, rows.view(), live, place);
                view::relabel(landed)
            }

            /// The rows' codes in registers, and their scales.
            #[inline]
            fn encode<P, X, C, R>(
                device: &mut Device,
                rows: RowParts<P, X, C, R>,
            ) -> (RowTrf<P, X, C, m![R]>, ScalesOf<P, X, C, R>)
            where
                P: Pass,
                X: M + 'static,
                C: M + 'static,
                R: AxisName,
            {
                let scales: ScalesOf<P, X, C, R> =
                    RowsQuantized::scale_run::<{ Tu::Main }, _, _, _, _, _, _>(device, &rows);
                let held: VrfTensor<f32, X, C, Wide<P>, m![R]> = hold(device, &scales);
                let codes = RowsQuantized::encode_run(device, &rows, &held);
                drop(rows);
                (hold(device, &codes), scales)
            }

            #[inline]
            pub fn quantize_stage<P, X, C, R, Blocks>(
                device: &mut Device,
                rows: RowParts<P, X, C, R>,
            ) -> (RowTrf<P, X, C, m![R]>, RowScales<P, X, C, m![R], Blocks>)
            where
                P: Pass,
                X: M + 'static,
                C: M + 'static,
                R: AxisName,
                Blocks: M + 'static + Cells,
            {
                type Narrowed<P, X, C, R, Blocks> = DmTensor<
                    f32,
                    X,
                    C,
                    m![{ <P as Pass>::Copies }, { <P as Pass>::Splits }, { Blocks }],
                    m![R % 8],
                >;
                let (codes, scales) = CodedRows::encode::<P, X, C, R>(device, rows);
                let scales = dma::<Narrowed<P, X, C, R, Blocks>, _>(device, &scales);
                (codes, view::relabel(scales))
            }

            /// [`quantize`](Self::quantize) of rows of which only the first eight are read. Nothing moves:
            /// a slice reads the scales where it computed them, and those of the other groups of rows are
            /// never read.
            #[inline]
            pub fn quantize_first<P, X, C, R, Blocks>(
                device: &mut Device,
                rows: RowParts<P, X, C, R>,
            ) -> Rows<P, X, C, m![R], Blocks>
            where
                P: Pass,
                X: M + 'static,
                C: M + 'static,
                R: AxisName,
                Blocks: M + 'static + Cells,
            {
                let (codes, scales) = CodedRows::encode::<P, X, C, R>(device, rows);
                let first = view::tile::<m![R / 8], 1, m![1 # (R / 8), R % 8], _>(scales.view(), 0);
                let first = view::relabel::<
                    DmTensorView<_, X, C, Narrow<P, Blocks>, m![1 # (R / 8), R % 8]>,
                    _,
                >(first);
                Rows {
                    codes,
                    scales: hold(device, first),
                }
            }

            #[inline]
            pub fn quantize<P, X, C, R, Blocks>(
                device: &mut Device,
                rows: RowParts<P, X, C, R>,
            ) -> Rows<P, X, C, m![R], Blocks>
            where
                P: Pass,
                X: M + 'static,
                C: M + 'static,
                R: AxisName,
                Blocks: M + 'static + Cells,
            {
                let (trf, scales) = CodedRows::quantize_stage::<P, X, C, R, Blocks>(device, rows);
                Rows::finish_scales(device, trf, &scales)
            }

            /// [`quantize`](Self::quantize) of `R` rows among the `Pad` that registers hold.
            #[inline]
            pub fn quantize_among<P, X, C, R, Pad, Blocks>(
                device: &mut Device,
                rows: RowParts<P, X, C, Pad>,
            ) -> Rows<P, X, C, m![Pad], Blocks>
            where
                P: Pass,
                X: M + 'static,
                C: M + 'static,
                R: AxisName,
                Pad: AxisName,
                Blocks: M + 'static + Cells,
            {
                if const { R::SIZE <= 8 } {
                    CodedRows::quantize_first(device, rows)
                } else {
                    CodedRows::quantize(device, rows)
                }
            }

            /// Quantized rows in registers, the same on both clusters.
            #[inline]
            pub fn load_coded<P: Pass, X: M + 'static, C: M + 'static, R: AxisName>(
                device: &mut Device,
                codes: HbmTensorView<'_, f8e4m3, X, impl M>,
                scales: HbmTensorView<'_, f32, X, impl M>,
            ) -> Rows<P, X, C, m![R], m![R / 8]> {
                let codes = dma::<RowCodes<P, X, m![2], m![R]>, _>(device, codes);
                let scales = dma::<RowScales<P, X, m![2], m![R], m![R / 8]>, _>(device, scales);
                let codes: RowCodes<P, X, C, m![R]> = view::relabel(codes);
                let scales: RowScales<P, X, C, m![R], m![R / 8]> = view::relabel(scales);
                Rows::hold(device, &codes, &scales)
            }

            /// The products of `R` rows in HBM, in long bursts.
            #[inline]
            pub fn store<E: M + 'static, P: Pass, X: M + 'static, C: M + 'static, R: AxisName>(
                device: &mut Device,
                kept: Products<P, X, C, m![R], m![R / 8]>,
            ) -> HbmTensor<bf16, X, E> {
                type Burst<P, X, C, R> = DmTensor<
                    bf16,
                    X,
                    C,
                    m![{ Out<P> } / ({ Symbol<HalfOut<<P as Pass>::Out>> }), R],
                    m![{ Out<P> } % ({ Symbol<HalfOut<<P as Pass>::Out>> })],
                >;
                let burst: Burst<P, X, C, R> = dma(device, &kept);
                drop(kept);
                dma(device, &burst)
            }
        }
    }

    pub mod paired {
        //! The end of a layer of 256 rows, half of them a chip's own: a chip multiplies its part of the
        //! weights by every row and sends the other chip its rows' sums.

        use crate::tensor::dm;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::axis::AxisSum;
        use super::super::quantized::RowsQuantized;
        use super::few::{Chips, Row};
        use super::map::{
            CodedRows, Halves, Neighbors, Pairs, RowCodes as PassCodes, RowScales as PassScales,
            Rows as HeldRows, Sides, Tiled, Weights,
        };
        use super::tile::{GatedTile, Gates, Quarter, RowCodes, RowScales, RowTile};
        use super::{
            DownPass, Expand, HalfH, Hidden, Inner, Mixed, OutPass, Output, Reduce, UpPass,
        };
        use crate::functional::activation::swiglu;
        use crate::primitives::contramap::Permute;
        use crate::primitives::contramap::moves::{dma, fill, hold, to_hbm};
        use crate::primitives::{Transport, contramap};

        axes![
            Rows = 128,
            Half64 = 64,
            Both = 256,
            Block = 2,
            Slot = 8,
            Side = 2
        ];

        /// The mixer's rows, a chip's own and then its peer's, quantized.
        pub type MixedCodes = HbmTensor<f8e4m3, Chips, m![Block, Mixed / 96, Rows, Mixed % 96]>;
        pub type MixedScales = HbmTensor<f32, Chips, m![Block, Rows]>;
        /// The mixer's 128 rows (64 own, 64 peer), quantized.
        pub type MixedCodes128 = HbmTensor<f8e4m3, Chips, m![Mixed / 96, Rows, Mixed % 96]>;
        pub type MixedScales128 = HbmTensor<f32, Chips, m![Rows]>;
        /// Half of the hidden width of what one chip adds to a chip's rows.
        pub type Added<R = Rows> = HbmTensor<bf16, Chips, m![R, { HalfH }]>;
        pub type OutWeights = (
            super::map::Codes<Output, Chips, Pairs<Output>>,
            super::map::Scales<Output, Chips, Pairs<Output>, m![Rows / 8]>,
        );

        /// A feedforward whose clusters trade rows.
        pub struct PairedRows;

        impl PairedRows {
            /// `sent` of the other chip.
            #[inline]
            pub fn swap<D: MaterializableScalar, E: M + 'static>(
                device: &mut Device,
                sent: &HbmTensor<D, Chips, E>,
            ) -> HbmTensor<D, Chips, E> {
                contramap::<HbmTensor<D, Chips, E>, { Transport::Pdma }, Permute<{ &[1, 0] }>, _>(
                    device, sent,
                )
            }

            #[inline]
            pub fn load_out(device: &mut Device, output: &Weights<Output, Chips>) -> OutWeights {
                type Blocks = m![Rows / 8];
                Neighbors::<Output>::load_pass::<_, Blocks, Blocks>(device, output, 0)
            }

            /// As [`few::back`](super::few::ShortRows::back): the new residual, then the halves a chip adds
            /// to its own rows and those its peer adds.
            #[inline]
            // The kernel compiler takes no function as a value.
            #[expect(clippy::redundant_closure)]
            pub fn back(
                device: &mut Device,
                (codes, scales): (&MixedCodes, &MixedScales),
                held: RowTile<Rows>,
                weights: OutWeights,
                gain: &HbmTensor<bf16, Chips, m![Hidden]>,
                (expand, reduce): (&Weights<Expand, Chips>, &Weights<Reduce, Chips>),
            ) -> (Row<Rows>, [Added; 2], [Added; 2]) {
                type Blocks = m![Rows / 8];
                let mixed_dm = |device: &mut Device, at: usize| {
                    let c: PassCodes<Output, Chips, Pairs<Output>, m![Rows]> = dma(
                        device,
                        view::tile::<m![Block], 1, m![1 # Block, Mixed / 96, Rows, Mixed % 96], _>(
                            codes.view(),
                            at,
                        ),
                    );
                    let s: PassScales<Output, Chips, Pairs<Output>, m![Rows], Blocks> = dma(
                        device,
                        view::tile::<m![Block], 1, m![1 # Block, Rows], _>(scales.view(), at),
                    );
                    (c, s)
                };
                type Sums = m![Hidden / 2560, Rows, Hidden % 2560];
                let (other_c, other_s) = mixed_dm(device, 1);
                let other = HeldRows::<Output, Chips, Pairs<Output>, m![Rows], Blocks>::hold(
                    device, &other_c, &other_s,
                );
                drop((other_c, other_s));
                let lanes = CodedRows::channel::<Output, _, _, _>(device, &weights.1);
                let (own_c, own_s) = mixed_dm(device, 0);
                let sent = other.by(device, &weights.0, &lanes);
                drop(other);
                let own = HeldRows::<Output, Chips, Pairs<Output>, m![Rows], Blocks>::hold(
                    device, &own_c, &own_s,
                );
                drop((own_c, own_s));
                let sent = CodedRows::store::<m![{ Pairs<Output> }, Rows, OutPass], Output, _, _, _>(
                    device, sent,
                );
                let received = PairedRows::swap(device, &sent);
                drop(sent);
                let kept = own.by(device, &weights.0, &lanes);
                drop((own, weights, lanes));
                let kept = CodedRows::store::<m![{ Pairs<Output> }, Rows, OutPass], Output, _, _, _>(
                    device, kept,
                );

                let gain = dma(device, gain);
                let kept: HbmTensor<bf16, Chips, Sums> = view::relabel(kept);
                let kept = dma(device, &kept);
                let gates = |device: &mut Device, at: usize| {
                    Halves::<Expand>::load_pass::<_, Blocks, Blocks>(device, expand, at)
                };
                let first = gates(device, 0);
                let received: HbmTensor<bf16, Chips, Sums> = view::relabel(received);
                let received = dma(device, &received);
                let (sum, codes, scales) =
                    GatedTile::norm::<Rows>(device, (kept, received, held), &gain);
                let codes: RowCodes<Rows> = dma(device, &codes);
                let scales: RowScales<Rows> = dma(device, &scales);
                let residual: Row<Rows> = dma(device, &sum);
                drop((sum, gain));
                let (far_codes, far_scales) = (
                    PairedRows::swap(device, &codes),
                    PairedRows::swap(device, &scales),
                );
                let load_ex = |device: &mut Device, c: RowCodes<Rows>, s: RowScales<Rows>| {
                    let rc: PassCodes<Expand, Chips, Sides<Expand>, m![Rows]> = dma(device, &c);
                    let rs: PassScales<Expand, Chips, Sides<Expand>, m![Rows], Blocks> =
                        dma(device, &s);
                    (rc, rs)
                };
                let (own_c, own_s) = load_ex(device, codes, scales);
                let second = gates(device, 1);
                let own = HeldRows::<Expand, Chips, Sides<Expand>, m![Rows], Blocks>::hold(
                    device, &own_c, &own_s,
                );
                drop((own_c, own_s));
                type Kept = Tiled<Expand, Chips, Sides<Expand>, m![Rows], Blocks, m![Slot]>;
                let lanes = CodedRows::channel::<Expand, _, _, _>(device, &first.1);
                let kept = own.by_into(device, Kept::new(), 0, &first.0, &lanes);
                let (oth_c, oth_s) = load_ex(device, far_codes, far_scales);
                let next = CodedRows::channel::<Expand, _, _, _>(device, &second.1);
                let kept = own.by_into(device, kept, 1, &second.0, &next);
                let other = HeldRows::<Expand, Chips, Sides<Expand>, m![Rows], Blocks>::hold(
                    device, &oth_c, &oth_s,
                );
                drop((oth_c, oth_s));
                let kept = other.by_into(device, kept, 4, &first.0, &lanes);
                drop((first, lanes));
                let third = gates(device, 2);
                let kept = other.by_into(device, kept, 5, &second.0, &next);
                drop((second, next));
                let lanes = CodedRows::channel::<Expand, _, _, _>(device, &third.1);
                let fourth = gates(device, 3);
                let kept = own.by_into(device, kept, 2, &third.0, &lanes);
                let kept = other.by_into(device, kept, 6, &third.0, &lanes);
                drop((third, lanes));
                let sums = |device: &mut Device, at: usize| {
                    Neighbors::<Reduce>::load_pass::<_, Blocks, Blocks>(device, reduce, at)
                };
                let lanes = CodedRows::channel::<Expand, _, _, _>(device, &fourth.1);
                let first = sums(device, 0);
                let kept = own.by_into(device, kept, 3, &fourth.0, &lanes);
                let kept = other.by_into(device, kept, 7, &fourth.0, &lanes);
                drop((fourth, lanes, own, other));

                // The gates lie on one cluster and the ups on the other; a cluster takes both of a block.
                type Split = Tiled<
                    Expand,
                    Chips,
                    Sides<Expand>,
                    m![Both],
                    m![Both % 128 / 8],
                    m![Both / 128, Quarter],
                >;
                let kept: Split = view::relabel(kept);
                let half = |device: &mut Device, at: usize| -> Gates<Both> {
                    let half = kept
                        .view()
                        .cluster_tile::<Sides<Expand>, 1, m![{ Sides<Expand> } = 1 # 2]>(at);
                    dma(device, half)
                };
                let (gate, up) = (half(device, 0), half(device, 1));
                drop(kept);
                let (codes, scales) = GatedTile::gated::<Both>(device, gate, up);
                type Codes =
                    HbmTensor<f8e4m3, Chips, m![Both / 128, Inner / 136, Both % 128, Inner % 136]>;
                let codes: Codes = dma(device, &codes);
                let scales: HbmTensor<f32, Chips, m![Both]> = dma(device, &scales);
                let codes: HbmTensor<f8e4m3, Chips, m![Block, Inner / 136, Rows, Inner % 136]> =
                    view::relabel(codes);
                let scales: HbmTensor<f32, Chips, m![Block, Rows]> = view::relabel(scales);

                let inner_dm = |device: &mut Device, at: usize| {
                    let c: PassCodes<Reduce, Chips, Pairs<Reduce>, m![Rows]> = dma(
                        device,
                        view::tile::<m![Block], 1, m![1 # Block, Inner / 136, Rows, Inner % 136], _>(
                            codes.view(),
                            at,
                        ),
                    );
                    let s: PassScales<Reduce, Chips, Pairs<Reduce>, m![Rows], Blocks> = dma(
                        device,
                        view::tile::<m![Block], 1, m![1 # Block, Rows], _>(scales.view(), at),
                    );
                    (c, s)
                };
                let (other_c, other_s) = inner_dm(device, 1);
                let other = HeldRows::<Reduce, Chips, Pairs<Reduce>, m![Rows], Blocks>::hold(
                    device, &other_c, &other_s,
                );
                drop((other_c, other_s));
                let lanes = CodedRows::channel::<Reduce, _, _, _>(device, &first.1);
                let (own_c, own_s) = inner_dm(device, 0);
                drop((codes, scales));
                type Stored = m![Rows, { Pairs<Reduce> }, DownPass];
                let sent = other.by(device, &first.0, &lanes);
                let own = HeldRows::<Reduce, Chips, Pairs<Reduce>, m![Rows], Blocks>::hold(
                    device, &own_c, &own_s,
                );
                drop((own_c, own_s));
                let second = sums(device, 1);
                let kept = own.by(device, &first.0, &lanes);
                drop((first, lanes));
                let sent = CodedRows::store::<Stored, Reduce, _, _, _>(device, sent);
                let far = PairedRows::swap(device, &sent);
                drop(sent);
                let near = CodedRows::store::<Stored, Reduce, _, _, _>(device, kept);
                let lanes = CodedRows::channel::<Reduce, _, _, _>(device, &second.1);
                let sent = other.by(device, &second.0, &lanes);
                drop(other);
                let sent = CodedRows::store::<Stored, Reduce, _, _, _>(device, sent);
                let far = [far, PairedRows::swap(device, &sent)];
                drop(sent);
                let kept = own.by(device, &second.0, &lanes);
                drop((own, second, lanes));
                let near = [
                    near,
                    CodedRows::store::<Stored, Reduce, _, _, _>(device, kept),
                ];
                (
                    residual,
                    near.map(|half| view::relabel(half)),
                    far.map(|half| view::relabel(half)),
                )
            }

            /// As [`back`](Self::back), for 128 rows (64 per chip) so all rows fit in registers at once.
            #[inline]
            pub fn back128(
                device: &mut Device,
                (codes, scales): (&MixedCodes128, &MixedScales128),
                held: RowTile<Half64>,
                weights: OutWeights,
                gain: &HbmTensor<bf16, Chips, m![Hidden]>,
                (expand, reduce): (&Weights<Expand, Chips>, &Weights<Reduce, Chips>),
            ) -> (Row<Half64>, [Added<Half64>; 2], [Added<Half64>; 2]) {
                type Blocks = m![Rows / 8];
                let act_c: PassCodes<Output, Chips, Pairs<Output>, m![Rows]> = dma(device, codes);
                let act_s: PassScales<Output, Chips, Pairs<Output>, m![Rows], Blocks> =
                    dma(device, scales);
                let mixed = HeldRows::<Output, Chips, Pairs<Output>, m![Rows], Blocks>::hold(
                    device, &act_c, &act_s,
                );
                drop((act_c, act_s));
                let lanes = CodedRows::channel::<Output, _, _, _>(device, &weights.1);
                let gain = dma(device, gain);
                let kept = mixed.by(device, &weights.0, &lanes);
                drop((mixed, weights, lanes));

                type OutBurst = DmTensor<
                    bf16,
                    Chips,
                    Pairs<Output>,
                    m![OutPass / 1280, Rows],
                    m![OutPass % 1280],
                >;
                type OutSplit = DmTensor<
                    bf16,
                    Chips,
                    Pairs<Output>,
                    m![OutPass / 1280, Side, Half64],
                    m![OutPass % 1280],
                >;
                let staged: OutBurst = dma(device, &kept);
                drop(kept);
                let split: OutSplit = view::relabel(staged);
                let remote = split
                    .view()
                    .slice_tile::<m![Side], 1, m![OutPass / 1280, 1 # Side, Half64]>(1);
                let remote: HbmTensor<bf16, Chips, m![{ Pairs<Output> }, Half64, OutPass]> =
                    to_hbm(device, remote);
                let received = PairedRows::swap(device, &remote);
                drop(remote);
                let own = split
                    .view()
                    .slice_tile::<m![Side], 1, m![OutPass / 1280, 1 # Side, Half64]>(0);
                let own: DmTensor<
                    bf16,
                    Chips,
                    Pairs<Output>,
                    m![OutPass / 1280, Half64 # 128],
                    m![OutPass % 1280],
                > = dma(device, own);
                drop(split);
                let own: DmTensor<
                    bf16,
                    Chips,
                    m![Hidden / 2560],
                    m![Hidden % 2560 / 1280, Half64 / 32 # 4, Half64 % 32],
                    m![Hidden % 1280],
                > = view::relabel(own);
                type SplitTile = DmTensor<
                    bf16,
                    Chips,
                    m![Half64 / 32],
                    m![Half64 % 32, Hidden / 2560, Hidden % 2560 / 640],
                    m![1, Hidden % 640],
                >;
                let own: SplitTile = dma(device, &own);
                // Each stage's weights load behind the exchange or the products before it.
                let gates = |device: &mut Device, at: usize| {
                    Halves::<Expand>::load_pass::<_, Blocks, Blocks>(device, expand, at)
                };
                let first = gates(device, 0);
                let received: HbmTensor<bf16, Chips, m![Hidden / 2560, Half64, Hidden % 2560]> =
                    view::relabel(received);
                let received: SplitTile = dma(device, &received);
                let own = view::relabel(own);
                let received = view::relabel(received);
                let (sum, codes, scales) =
                    GatedTile::norm::<Half64>(device, (own, received, held), &gain);
                drop(gain);
                let codes: RowCodes<Half64> = dma(device, &codes);
                let scales: RowScales<Half64> = dma(device, &scales);
                let (far_codes, far_scales) = (
                    PairedRows::swap(device, &codes),
                    PairedRows::swap(device, &scales),
                );
                let residual: Row<Half64> = dma(device, &sum);
                drop(sum);
                let mut act_pair =
                    dm::<f8e4m3, Chips, m![2], m![4, Hidden / 80], m![Side, Half64, Hidden % 80]>();
                fill(
                    device,
                    codes.view(),
                    view::tile::<m![Side], 1, m![1 #{!} Side, Half64, Hidden % 80], _>(
                        act_pair.view_mut(),
                        0,
                    ),
                );
                let mut sc_pair = dm::<f32, Chips, m![2], m![4, 4, 1 # 16], m![Side, Half64]>();
                fill(
                    device,
                    scales.view(),
                    view::tile::<m![Side], 1, m![1 #{!} Side, Half64], _>(sc_pair.view_mut(), 0),
                );
                let second = gates(device, 1);
                fill(
                    device,
                    far_codes.view(),
                    view::tile::<m![Side], 1, m![1 #{!} Side, Half64, Hidden % 80], _>(
                        act_pair.view_mut(),
                        1,
                    ),
                );
                drop((codes, far_codes));
                fill(
                    device,
                    far_scales.view(),
                    view::tile::<m![Side], 1, m![1 #{!} Side, Half64], _>(sc_pair.view_mut(), 1),
                );
                drop((scales, far_scales));
                let sc_flat: DmTensor<f32, Chips, m![2], m![4, 4, 1 # 16], m![Rows]> =
                    view::relabel(sc_pair);
                let sc_dm: PassScales<Expand, Chips, m![2], m![Rows], Blocks> =
                    dma(device, &sc_flat);
                drop(sc_flat);
                let act_dm: PassCodes<Expand, Chips, Sides<Expand>, m![Rows]> =
                    view::relabel(act_pair);
                let sc_dm: PassScales<Expand, Chips, Sides<Expand>, m![Rows], Blocks> =
                    view::relabel(sc_dm);
                let rows = HeldRows::<Expand, _, _, _, _>::hold(device, &act_dm, &sc_dm);
                drop((act_dm, sc_dm));

                type Kept = Tiled<Expand, Chips, Sides<Expand>, m![Rows], Blocks, m![Quarter]>;
                let lanes = CodedRows::channel::<Expand, _, _, _>(device, &first.1);
                let third = gates(device, 2);
                let kept = rows.by_into(device, Kept::new(), 0, &first.0, &lanes);
                drop((first, lanes));
                let lanes = CodedRows::channel::<Expand, _, _, _>(device, &second.1);
                let fourth = gates(device, 3);
                let kept = rows.by_into(device, kept, 1, &second.0, &lanes);
                drop((second, lanes));
                let lanes = CodedRows::channel::<Expand, _, _, _>(device, &third.1);
                let sums = |device: &mut Device, at: usize| {
                    Neighbors::<Reduce>::load_pass::<_, Blocks, Blocks>(device, reduce, at)
                };
                let dn0 = sums(device, 0);
                let kept = rows.by_into(device, kept, 2, &third.0, &lanes);
                drop((third, lanes));
                let lanes = CodedRows::channel::<Expand, _, _, _>(device, &fourth.1);
                let kept = rows.by_into(device, kept, 3, &fourth.0, &lanes);
                drop((fourth, lanes, rows));

                type HalfSl = m![
                    Rows % 64 / 8,
                    Inner / 4352,
                    Inner % 2176 / 544,
                    Inner % 544 / 136
                ];
                type HalfE = m![Inner % 4352 / 2176, Rows % 8, Inner % 136];
                type HalfDm<D> = DmTensor<D, Chips, m![Rows / 64], HalfSl, HalfE>;
                type RawHalf = DmTensor<
                    bf16,
                    Chips,
                    m![Rows / 64],
                    m![Rows % 64 / 8, Quarter / 2, UpPass / 544, UpPass % 544 / 136],
                    m![Quarter % 2, Rows % 8, UpPass % 136],
                >;
                let half = |device: &mut Device, at: usize| -> HalfDm<bf16> {
                    let h = kept
                        .view()
                        .cluster_tile::<Sides<Expand>, 1, m![{ Sides<Expand> } = 1 # 2]>(at);
                    let raw: RawHalf = dma(device, h);
                    view::relabel(raw)
                };
                let (gate, up) = (half(device, 0), half(device, 1));
                drop(kept);
                let prod = swiglu(device, (&gate, &up));
                drop((gate, up));
                type LocSc = DmTensor<f32, Chips, m![Rows / 64], HalfSl, m![Rows % 8]>;
                type MaxSc =
                    DmTensor<f32, Chips, m![Rows / 64], m![Rows % 64 / 8, 32], m![Rows % 8]>;
                let loc: LocSc = RowsQuantized::scale_split(device, &prod);
                let max_sc: MaxSc =
                    AxisSum::across::<{ ReduceOp::Max }, Inner, _, _, _, _, _, _>(device, &loc);
                drop(loc);
                let every = view::relabel::<
                    DmTensorView<_, Chips, m![Rows / 64], HalfSl, m![Rows % 8]>,
                    _,
                >(max_sc.view());
                let sc_vrf: VrfTensor<f32, Chips, m![Rows / 64], HalfSl, m![Rows % 8]> =
                    hold(device, every);
                let mlp_scales: HbmTensor<f32, Chips, m![Rows]> = dma(device, &max_sc);
                drop(max_sc);
                let q_mlp = RowsQuantized::encode_run(device, &prod, &sc_vrf);
                drop((prod, sc_vrf));
                type Burst = DmTensor<
                    f8e4m3,
                    Chips,
                    m![Rows / 64],
                    m![Rows % 64 / 32 # 4, Inner / 136],
                    m![Rows % 32, Inner % 136],
                >;
                let burst: Burst = dma(device, &q_mlp);
                drop(q_mlp);
                let mlp_codes: HbmTensor<f8e4m3, Chips, m![Inner / 136, Rows, Inner % 136]> =
                    dma(device, &burst);
                drop(burst);

                let dn_rows = CodedRows::load_coded::<Reduce, _, Pairs<Reduce>, Rows>(
                    device,
                    mlp_codes.view(),
                    mlp_scales.view(),
                );
                drop((mlp_codes, mlp_scales));
                let finish_dn =
                    |device: &mut Device,
                     kept: super::map::Products<Reduce, Chips, Pairs<Reduce>, m![Rows], Blocks>|
                     -> (Added<Half64>, Added<Half64>) {
                        type Burst = DmTensor<
                            bf16,
                            Chips,
                            Pairs<Reduce>,
                            m![DownPass / 640, Rows],
                            m![DownPass % 640],
                        >;
                        type Split = DmTensor<
                            bf16,
                            Chips,
                            Pairs<Reduce>,
                            m![DownPass / 640, Side, Half64],
                            m![DownPass % 640],
                        >;
                        let staged: Burst = dma(device, &kept);
                        drop(kept);
                        let split: Split = view::relabel(staged);
                        let rem = split
                            .view()
                            .slice_tile::<m![Side], 1, m![DownPass / 640, 1 # Side, Half64]>(1);
                        let rem: HbmTensor<bf16, Chips, m![Half64, { Pairs<Reduce> }, DownPass]> =
                            to_hbm(device, rem);
                        let loc = split
                            .view()
                            .slice_tile::<m![Side], 1, m![DownPass / 640, 1 # Side, Half64]>(0);
                        let loc: HbmTensor<bf16, Chips, m![Half64, { Pairs<Reduce> }, DownPass]> =
                            to_hbm(device, loc);
                        drop(split);
                        let far = PairedRows::swap(device, &rem);
                        drop(rem);
                        (view::relabel(loc), view::relabel(far))
                    };
                let lanes = CodedRows::channel::<Reduce, _, _, _>(device, &dn0.1);
                let dn1 = sums(device, 1);
                let kept0 = dn_rows.by(device, &dn0.0, &lanes);
                drop((dn0, lanes));
                let (near0, far0) = finish_dn(device, kept0);
                let lanes = CodedRows::channel::<Reduce, _, _, _>(device, &dn1.1);
                let kept1 = dn_rows.by(device, &dn1.0, &lanes);
                drop((dn1, lanes, dn_rows));
                let (near1, far1) = finish_dn(device, kept1);
                (residual, [near0, near1], [far0, far1])
            }
        }
    }

    pub mod tile {
        //! What the ends of layers of 128 rows and more share: a tile of rows normalized or gated, then
        //! quantized for the next projection.

        use crate::tensor::view;
        use core::marker::PhantomData;

        use crate::tensor::prelude::*;

        use super::super::arithmetic::Pointwise;
        use super::super::axis::AxisSum;
        use super::super::quantized::RowsQuantized;
        use super::super::transpose::Transpose;
        use super::few::Chips;
        use super::map::Tiled;
        use super::{Expand, Hidden, Inner};
        use crate::functional::activation::swiglu;
        use crate::functional::normalization::{EPSILON, rms_norm};
        use crate::primitives::contramap::moves::{dma, hold};
        use crate::primitives::{Transport, contramap};
        use crate::tensor::scalar::F32;

        const ONE: usize = 1.0_f32.to_bits() as usize;

        axes![Quarter = 4];

        /// The gate or up products of `R` rows, 128 a cluster, for a chip's whole inner width.
        pub type Gates<R> = Tiled<Expand, Chips, m![R / 128], m![R], m![R % 128 / 8], m![Quarter]>;
        /// Quantized inner rows in long bursts, and the scale of each.
        pub type InnerCodes<R> = DmTensor<
            f8e4m3,
            Chips,
            m![R / 128],
            m![Inner / 136, R % 128 / 32],
            m![R % 32, Inner % 136],
        >;
        pub type InnerScales<R> = DmTensor<f32, Chips, m![R / 128], m![R % 128 / 8, 16], m![R % 8]>;

        /// The slices a row of a tile of `R` is split over, and the features each holds.
        #[derive(Clone, Debug)]
        pub struct Parts<R>(PhantomData<R>);
        #[derive(Clone, Debug)]
        pub struct Part<R>(PhantomData<R>);

        impl<R: AxisName> AxisName for Parts<R> {
            const NAME: Ident = Ident::new("Parts");
            const SIZE: usize = 512 / R::SIZE;
        }

        impl<R: AxisName> AxisName for Part<R> {
            const NAME: Ident = Ident::new("Part");
            const SIZE: usize = Hidden::SIZE / Parts::<R>::SIZE;
        }

        /// `R` rows over both clusters, each split evenly over its share of the slices.
        pub type RowCl<R> = m![R / (R / 2)];
        pub type RowSl<R> = m![R % (R / 2), Hidden / ({ Symbol<Part<R>> })];
        pub type RowTile<R> =
            DmTensor<bf16, Chips, RowCl<R>, RowSl<R>, m![1, Hidden % ({ Symbol<Part<R>> })]>;
        pub type GainTile<R> =
            DmTensor<bf16, Chips, RowCl<R>, RowSl<R>, m![Hidden % ({ Symbol<Part<R>> })]>;
        /// Quantized rows where a projection's register load reads them.
        pub type RowCodes<R> = HbmTensor<f8e4m3, Chips, m![Hidden / 80, R, Hidden % 80]>;
        pub type RowScales<R> = HbmTensor<f32, Chips, m![R]>;
        /// [`RowCodes`] and [`RowScales`] in SRAM, in the bursts that store them.
        pub type RowBurst<R> = DmTensor<
            f8e4m3,
            Chips,
            RowCl<R>,
            m![R % (R / 2) / 16 # 4, Hidden / 80],
            m![R % 16, Hidden % 80],
        >;
        pub type RowPack<R> = DmTensor<f32, Chips, RowCl<R>, m![1 # 256], m![R % (R / 2)]>;

        /// A tile of rows normalized and gated.
        pub struct GatedTile;

        impl GatedTile {
            /// The residual `held` plus both chips' partial sums, and its norm quantized by a scale a row.
            #[inline]
            pub fn norm<R: AxisName>(
                device: &mut Device,
                (own, other, held): (RowTile<R>, RowTile<R>, RowTile<R>),
                gain: &GainTile<R>,
            ) -> (RowTile<R>, RowBurst<R>, RowPack<R>) {
                type Flat<R> =
                    DmTensor<bf16, Chips, RowCl<R>, RowSl<R>, m![Hidden % ({ Symbol<Part<R>> })]>;
                type Lone<R, S> = DmTensor<f32, Chips, RowCl<R>, m![R % (R / 2), { S }], m![1 # 8]>;
                type Gathered<R> =
                    DmTensor<f32, Chips, RowCl<R>, m![1 # 256], m![R % (R / 2), 1 # 8]>;
                let sum = Pointwise::sum3(device, &own, &other, &held);
                drop((own, other, held));
                let normed = rms_norm(device, (&sum, (gain.view(), F32::<ONE>), F32::<EPSILON>));
                let normed: Flat<R> = view::relabel(normed);
                let scales: Lone<R, m![256 = ({ Symbol<Parts<R>> })]> =
                    RowsQuantized::scale_row(device, &normed);
                // Every slice of a row holds its scale; one of them is stored.
                let scales: Lone<R, m![Hidden / ({ Symbol<Part<R>> })]> = view::relabel(scales);
                let lanes: VrfTensor<f32, Chips, RowCl<R>, RowSl<R>, m![1 # 8]> =
                    hold(device, &scales);
                let normed: RowTile<R> = view::relabel(normed);
                let codes = RowsQuantized::encode_run(device, &normed, &lanes);
                drop((normed, lanes));
                let first = scales
                    .view()
                    .slice_tile::<m![Hidden / ({ Symbol<Part<R>> })], 1, m![R % (R / 2), 1 # ({ Symbol<Parts<R>> })]>(0);
                let gathered: Gathered<R> = dma(device, first);
                let packed = Transpose::gather(device, &gathered);
                (sum, dma(device, &codes), packed)
            }

            /// The SwiGLU of `R` rows, quantized by a scale a row.
            #[inline]
            pub fn gated<R: AxisName>(
                device: &mut Device,
                gate: Gates<R>,
                up: Gates<R>,
            ) -> (InnerCodes<R>, InnerScales<R>) {
                type Sl<R> = m![Inner % 2176 / 544, Inner % 544 / 136, R % 128 / 8];
                type Local<R> = DmTensor<f32, Chips, m![R / 128], Sl<R>, m![R % 8]>;
                type Inward<R> = DmTensor<
                    f32,
                    Chips,
                    m![R / 128],
                    m![R % 128 / 8, Inner % 2176 / 136],
                    m![R % 8],
                >;
                type Lanes<R> = VrfTensor<f32, Chips, m![R / 128], Sl<R>, m![R % 8]>;
                let gate: DmTensor<
                    bf16,
                    Chips,
                    m![R / 128],
                    Sl<R>,
                    m![Inner / 2176, R % 8, Inner % 136],
                > = view::relabel(gate);
                let up = view::relabel(up);
                let product = swiglu(device, (&gate, &up));
                drop((gate, up));
                let local: Local<R> = RowsQuantized::scale_split(device, &product);
                // A reduction over slices takes their innermost digits.
                let inward: Inward<R> = dma(device, &local);
                drop(local);
                let scales: InnerScales<R> =
                    AxisSum::across::<{ ReduceOp::Max }, Inner, _, _, _, _, _, _>(device, &inward);
                let lanes =
                    contramap::<Lanes<R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &scales);
                let codes = RowsQuantized::encode_run(device, &product, &lanes);
                (dma(device, &codes), scales)
            }
        }
    }

    pub mod wide {
        //! The end of a layer of 1024 rows, half of them a chip's own: a cluster holds 128 rows of each
        //! block of 256, and a pass of the weights meets all four blocks before the next one.

        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::few::Chips;
        use super::map::{
            CodedRows, Codes, HalfOut, Pass, Products, RowCodes, RowScales, Rows, Same, Scales,
            Tiled, Weights,
        };
        use super::paired::PairedRows;
        use super::tile::{GatedTile, Quarter, RowTile};
        use super::{DownPass, Expand, Hidden, Inner, Mixed, OutPass, Output, Reduce};
        use crate::primitives::contramap::moves::{dma, put};

        axes![Block = 256, Tile = 128, Two = 2, Four = 4];

        /// The mixer's rows, a chip's own two blocks and then its peer's, quantized.
        pub type MixedCodes =
            HbmTensor<f8e4m3, Chips, m![Four, Block / 128, Mixed / 96, Block % 128, Mixed % 96]>;
        pub type MixedScales = HbmTensor<f32, Chips, m![Four, Block]>;
        pub type Residual = HbmTensor<bf16, Chips, m![Four, Tile, Hidden]>;
        /// What one chip adds to a block of rows.
        pub type Added = HbmTensor<bf16, Chips, m![Block, Hidden]>;

        type Cl = m![Block / 128];
        type Lines = m![Block % 128];
        type Groups = m![Block % 128 / 8];
        type Held<P> = Rows<P, Chips, Cl, Lines, Groups>;

        /// A pass of the weights as it loads, the same on both clusters, and under the rows' names.
        type Loading<P> = (Codes<P, Chips, m![2]>, Scales<P, Chips, m![2], Groups>);
        type Loaded<P> = (Codes<P, Chips, Cl>, Scales<P, Chips, Cl, Groups>);
        /// A block's quantized rows in SRAM.
        type Staged<P> = (
            RowCodes<P, Chips, Cl, Lines>,
            RowScales<P, Chips, Cl, Lines, Groups>,
        );

        /// A feedforward of the most rows.
        pub struct WideRows;

        impl WideRows {
            /// `pass` under the rows' names.
            #[inline]
            fn named<P: Pass>((codes, scales): Loading<P>) -> Loaded<P> {
                (view::relabel(codes), view::relabel(scales))
            }

            #[inline]
            fn held<P: Pass>(device: &mut Device, rows: [Staged<P>; 2]) -> [Held<P>; 2] {
                rows.map(|(codes, scales)| Rows::hold(device, &codes, &scales))
            }

            /// The products of a block's rows into a part of HBM, in long bursts.
            #[inline]
            fn keep<P: Pass, E: M>(
                device: &mut Device,
                kept: Products<P, Chips, Cl, Lines, Groups>,
                into: HbmTensorViewMut<'_, bf16, Chips, E>,
            ) {
                type Out<P> = Symbol<<P as Pass>::Out>;
                type Part<P> = Symbol<HalfOut<<P as Pass>::Out>>;
                type Burst<P> = DmTensor<
                    bf16,
                    Chips,
                    Cl,
                    m![{ Out<P> } / ({ Part<P> }), Block % 128],
                    m![{ Out<P> } % ({ Part<P> })],
                >;
                let burst: Burst<P> = dma(device, &kept);
                drop(kept);
                put(device, burst.view(), into);
            }

            /// As [`paired::back`](super::paired::PairedRows::back): the new residual, then what a chip
            /// adds to its own blocks and what its peer adds.
            #[inline]
            // The kernel compiler takes no function as a value.
            #[expect(clippy::redundant_closure)]
            pub fn back(
                device: &mut Device,
                (codes, scales): (&MixedCodes, &MixedScales),
                residual: &Residual,
                output: &Weights<Output, Chips>,
                gain: &HbmTensor<bf16, Chips, m![Hidden]>,
                (expand, reduce): (&Weights<Expand, Chips>, &Weights<Reduce, Chips>),
            ) -> (Residual, [Added; 2], [Added; 2]) {
                let mixed = |device: &mut Device, at: usize| -> Staged<Output> {
                    let codes = view::tile::<
                        m![Four],
                        1,
                        m![
                            1 # Four, Block / 128, Mixed / 96, Block % 128, Mixed % 96
                        ],
                        _,
                    >(codes.view(), at);
                    let scales =
                        view::tile::<m![Four], 1, m![1 # Four, Block], _>(scales.view(), at);
                    (dma(device, codes), dma(device, scales))
                };
                // Each block's sums, a half of the hidden width a pass.
                type Sums = HbmTensor<bf16, Chips, m![Hidden / 2560, Block, OutPass]>;
                type Split = HbmTensor<bf16, Chips, m![Hidden / 2560, Two, Tile, Hidden % 2560]>;
                let project = |device: &mut Device,
                               rows: &[Held<Output>; 2],
                               [mut a, mut b]: [Sums; 2],
                               at: usize,
                               (codes, scales): &Loaded<Output>|
                 -> [Sums; 2] {
                    let lanes = CodedRows::channel::<Output, _, _, _>(device, scales);
                    let first = rows[0].by(device, codes, &lanes);
                    let second = rows[1].by(device, codes, &lanes);
                    type Half = m![1 #{!} (Hidden / 2560), Block, OutPass];
                    WideRows::keep::<Output, _>(
                        device,
                        first,
                        view::tile::<m![Hidden / 2560], 1, Half, _>(a.view_mut(), at),
                    );
                    WideRows::keep::<Output, _>(
                        device,
                        second,
                        view::tile::<m![Hidden / 2560], 1, Half, _>(b.view_mut(), at),
                    );
                    [a, b]
                };
                let load = |device: &mut Device, at: usize| {
                    Same::<Output>::load_pass::<_, Groups, Groups>(device, output, at)
                };
                let far = [mixed(device, 2), mixed(device, 3)];
                let first = load(device, 0);
                let far = WideRows::held::<Output>(device, far);
                let first = WideRows::named::<Output>(first);
                let second = load(device, 1);
                let near = [mixed(device, 0), mixed(device, 1)];
                let sent = project(device, &far, [Sums::new(), Sums::new()], 0, &first);
                let second = WideRows::named::<Output>(second);
                let [a, b] = project(device, &far, sent, 1, &second);
                drop(far);
                let received = [PairedRows::swap(device, &a), PairedRows::swap(device, &b)];
                drop((a, b));
                let near = WideRows::held::<Output>(device, near);
                let own = project(device, &near, [Sums::new(), Sums::new()], 0, &first);
                let own = project(device, &near, own, 1, &second);
                drop((near, first, second));

                let [own0, own1]: [Split; 2] = own.map(|half| view::relabel(half));
                let [recv0, recv1]: [Split; 2] = received.map(|half| view::relabel(half));
                let gain = dma(device, gain);
                let mut sums = Residual::new();
                type Coded = HbmTensor<f8e4m3, Chips, m![Two, Hidden / 80, Tile, Hidden % 80]>;
                type Scaled = HbmTensor<f32, Chips, m![Two, Tile]>;
                let load = |device: &mut Device,
                            own_b: &Split,
                            recv_b: &Split,
                            block: usize,
                            tile: usize|
                 -> (RowTile<Tile>, RowTile<Tile>, RowTile<Tile>) {
                    type One = m![Hidden / 2560, 1 # Two, Tile, Hidden % 2560];
                    let own = view::tile::<m![Two], 1, One, _>(own_b.view(), tile);
                    let received = view::tile::<m![Two], 1, One, _>(recv_b.view(), tile);
                    let held = view::tile::<m![Four], 1, m![1 # Four, Tile, Hidden], _>(
                        residual.view(),
                        2 * block + tile,
                    );
                    (dma(device, own), dma(device, received), dma(device, held))
                };
                let mut norm = |device: &mut Device,
                                own_b: &Split,
                                recv_b: &Split,
                                block: usize|
                 -> (Coded, Scaled) {
                    let (mut codes, mut scales) = (Coded::new(), Scaled::new());
                    let first = load(device, own_b, recv_b, block, 0);
                    let second = load(device, own_b, recv_b, block, 1);
                    let mut store = |device: &mut Device, tile: usize, rows| {
                        let (sum, burst, pack) = GatedTile::norm::<Tile>(device, rows, &gain);
                        put(
                            device,
                            sum.view(),
                            view::tile::<m![Four], 1, m![1 #{!} Four, Tile, Hidden], _>(
                                sums.view_mut(),
                                2 * block + tile,
                            ),
                        );
                        put(
                            device,
                            burst.view(),
                            view::tile::<
                                m![Two],
                                1,
                                m![1 #{!} Two, Hidden / 80, Tile, Hidden % 80],
                                _,
                            >(codes.view_mut(), tile),
                        );
                        put(
                            device,
                            pack.view(),
                            view::tile::<m![Two], 1, m![1 #{!} Two, Tile], _>(
                                scales.view_mut(),
                                tile,
                            ),
                        );
                    };
                    store(device, 0, first);
                    store(device, 1, second);
                    (codes, scales)
                };
                let gates = |device: &mut Device, at: usize| {
                    Same::<Expand>::load_pass::<_, Groups, Groups>(device, expand, at)
                };
                let first = norm(device, &own0, &recv0, 0);
                // The first expand pass's weights load while the peer's sums of the second block arrive.
                let w0 = gates(device, 0);
                let normed = [first, norm(device, &own1, &recv1, 1)];
                drop((own0, own1, recv0, recv1, gain));

                let expanded =
                    |device: &mut Device, (codes, scales): &(Coded, Scaled)| -> Staged<Expand> {
                        let codes: RowCodes<Expand, Chips, m![Two], m![Tile]> = dma(device, codes);
                        let scales: RowScales<Expand, Chips, m![Two], m![Tile], m![Tile / 8]> =
                            dma(device, scales);
                        (view::relabel(codes), view::relabel(scales))
                    };
                type Kept = Tiled<Expand, Chips, Cl, Lines, Groups, m![Quarter]>;
                let meet = |device: &mut Device,
                            rows: &[Held<Expand>; 2],
                            [a, b]: [Kept; 2],
                            at: usize,
                            gate: &Loaded<Expand>| {
                    let lanes = CodedRows::channel::<Expand, _, _, _>(device, &gate.1);
                    [
                        rows[0].by_into(device, a, at, &gate.0, &lanes),
                        rows[1].by_into(device, b, at, &gate.0, &lanes),
                    ]
                };
                let downs = |device: &mut Device, at: usize| {
                    Same::<Reduce>::load_pass::<_, Groups, Groups>(device, reduce, at)
                };
                // A pass's weights load while the one before it runs; the ups stay for the peer's rows.
                let near = [expanded(device, &normed[0]), expanded(device, &normed[1])];
                let near = WideRows::held::<Expand>(device, near);
                let w0 = WideRows::named::<Expand>(w0);
                let w1 = gates(device, 1);
                let gate = meet(device, &near, [Kept::new(), Kept::new()], 0, &w0);
                drop(w0);
                let far = normed.map(|(codes, scales)| {
                    (
                        PairedRows::swap(device, &codes),
                        PairedRows::swap(device, &scales),
                    )
                });
                let w1 = WideRows::named::<Expand>(w1);
                let w2 = gates(device, 2);
                let gate = meet(device, &near, gate, 1, &w1);
                drop(w1);
                let w2 = WideRows::named::<Expand>(w2);
                let w3 = gates(device, 3);
                let gate = meet(device, &near, gate, 2, &w2);
                drop(w2);
                let w3 = WideRows::named::<Expand>(w3);
                let u0 = gates(device, 4);
                let near_gate = meet(device, &near, gate, 3, &w3);
                drop(w3);
                let u0 = WideRows::named::<Expand>(u0);
                let u1 = gates(device, 5);
                let up = meet(device, &near, [Kept::new(), Kept::new()], 0, &u0);
                let u1 = WideRows::named::<Expand>(u1);
                let u2 = gates(device, 6);
                let up = meet(device, &near, up, 1, &u1);
                let u2 = WideRows::named::<Expand>(u2);
                let u3 = gates(device, 7);
                let up = meet(device, &near, up, 2, &u2);
                let u3 = WideRows::named::<Expand>(u3);
                let rows = [expanded(device, &far[0]), expanded(device, &far[1])];
                drop(far);
                let near_up = meet(device, &near, up, 3, &u3);
                drop(near);
                let rows = WideRows::held::<Expand>(device, rows);
                let w0 = gates(device, 0);
                let up = meet(device, &rows, [Kept::new(), Kept::new()], 0, &u0);
                drop(u0);
                let w1 = gates(device, 1);
                let up = meet(device, &rows, up, 1, &u1);
                drop(u1);
                let w2 = gates(device, 2);
                let up = meet(device, &rows, up, 2, &u2);
                drop(u2);
                let w3 = gates(device, 3);
                let far_up = meet(device, &rows, up, 3, &u3);
                drop(u3);
                let w0 = WideRows::named::<Expand>(w0);
                let gate = meet(device, &rows, [Kept::new(), Kept::new()], 0, &w0);
                drop(w0);
                let w1 = WideRows::named::<Expand>(w1);
                let gate = meet(device, &rows, gate, 1, &w1);
                drop(w1);
                let w2 = WideRows::named::<Expand>(w2);
                let gate = meet(device, &rows, gate, 2, &w2);
                drop(w2);
                let d0 = downs(device, 0);
                let w3 = WideRows::named::<Expand>(w3);
                let far_gate = meet(device, &rows, gate, 3, &w3);
                drop((rows, w3));

                type Codes136 = HbmTensor<
                    f8e4m3,
                    Chips,
                    m![Block / 128, Inner / 136, Block % 128, Inner % 136],
                >;
                type Line = HbmTensor<f32, Chips, m![Block]>;
                let glu = |device: &mut Device, gate: Kept, up: Kept| -> (Codes136, Line) {
                    let (gate, up) = (view::relabel(gate), view::relabel(up));
                    let (codes, scales) = GatedTile::gated::<Block>(device, gate, up);
                    (dma(device, &codes), dma(device, &scales))
                };
                let pair = |device: &mut Device, [g0, g1]: [Kept; 2], [u0, u1]: [Kept; 2]| {
                    [glu(device, g0, u0), glu(device, g1, u1)]
                };
                let near = pair(device, near_gate, near_up);
                let far = pair(device, far_gate, far_up);
                let reduced =
                    |device: &mut Device, (codes, scales): &(Codes136, Line)| -> Staged<Reduce> {
                        (dma(device, codes), dma(device, scales))
                    };
                type Parts = HbmTensor<bf16, Chips, m![Block, Four, DownPass]>;
                let shrink = |device: &mut Device,
                              rows: &[Held<Reduce>; 2],
                              [mut a, mut b]: [Parts; 2],
                              at: usize,
                              down: &Loaded<Reduce>| {
                    let lanes = CodedRows::channel::<Reduce, _, _, _>(device, &down.1);
                    let first = rows[0].by(device, &down.0, &lanes);
                    let second = rows[1].by(device, &down.0, &lanes);
                    WideRows::keep::<Reduce, _>(
                        device,
                        first,
                        view::tile::<m![Four], 1, m![Block, 1 #{!} Four, DownPass], _>(
                            a.view_mut(),
                            at,
                        ),
                    );
                    WideRows::keep::<Reduce, _>(
                        device,
                        second,
                        view::tile::<m![Four], 1, m![Block, 1 #{!} Four, DownPass], _>(
                            b.view_mut(),
                            at,
                        ),
                    );
                    [a, b]
                };
                let rows = [reduced(device, &far[0]), reduced(device, &far[1])];
                drop(far);
                let rows = WideRows::held::<Reduce>(device, rows);
                let d0 = WideRows::named::<Reduce>(d0);
                let d1 = downs(device, 1);
                let sent = shrink(device, &rows, [Parts::new(), Parts::new()], 0, &d0);
                let d1 = WideRows::named::<Reduce>(d1);
                let d2 = downs(device, 2);
                let sent = shrink(device, &rows, sent, 1, &d1);
                let d2 = WideRows::named::<Reduce>(d2);
                let d3 = downs(device, 3);
                let sent = shrink(device, &rows, sent, 2, &d2);
                let d3 = WideRows::named::<Reduce>(d3);
                let own = [reduced(device, &near[0]), reduced(device, &near[1])];
                drop(near);
                let [a, b] = shrink(device, &rows, sent, 3, &d3);
                drop(rows);
                let other = [PairedRows::swap(device, &a), PairedRows::swap(device, &b)];
                drop((a, b));
                let rows = WideRows::held::<Reduce>(device, own);
                let own = shrink(device, &rows, [Parts::new(), Parts::new()], 0, &d0);
                let own = shrink(device, &rows, own, 1, &d1);
                let own = shrink(device, &rows, own, 2, &d2);
                let own = shrink(device, &rows, own, 3, &d3);
                (
                    sums,
                    own.map(|half| view::relabel(half)),
                    other.map(|half| view::relabel(half)),
                )
            }
        }
    }
}

pub mod bias {
    //! What a query may not see, written over its scores (`mask_bias`), and values that are not
    //! finite, replaced (`finite_or`).

    use crate::primitives::tag;
    use crate::primitives::tag::Guard;
    use crate::tensor::prelude::*;
    use crate::tensor::scalar::Float;
    use crate::tensor::view;

    use crate::primitives::order::Packets;
    use crate::primitives::zip_with::Interleave;
    use crate::primitives::{Map, ZipWith, map, zip_with};
    use crate::tensor::layout::Flat;

    type Eights<E> = Packets<m![{ E } / 8], m![{ E } % 8]>;
    type FlatE<E> = m![{ Symbol<Flat<E>> }];

    const BIT0_ZERO: Guard = Guard::clear(0);

    const BIT1_ZERO: Guard = Guard::clear(1);

    /// The bias that hides scores, and what stays finite under it.
    pub(crate) struct BiasMask;

    impl BiasMask {
        /// Replaces masked score positions (`bias == -inf`) with `-inf` via hardware tag selection
        /// without executing `NaN + (-inf)`, making uninitialized DM tail slots NaN-safe.
        pub(crate) fn mask_bias<Out: Float, X: M, C: M, S: M, E: Cells>(
            device: &mut Device,
            scores: &DmTensor<f32, X, C, S, E>,
            bias: &DmTensor<f32, X, C, S, E>,
        ) -> DmTensor<Out, X, C, S, E> {
            const {
                assert!(
                    E::SIZE > 0 && E::SIZE.is_multiple_of(8),
                    "mask_bias requires a positive multiple of 8 elements per slice"
                );
            }
            let keep = map(
                device,
                Map::<DmTensor<f32, X, C, S, E>, Eights<E>>::tagged(
                    [Cmp::Equal(f32::NEG_INFINITY); 4],
                    |x| {
                        x.and(0.0)
                            .or(tag::imm(BIT0_ZERO, f32::from_bits(0xffff_ffff)))
                    },
                ),
                bias.view(),
            );
            let scores = view::flatten(scores.view());
            let keep = view::flatten(keep.view());
            let bias = view::flatten(bias.view());
            // Each change of operand opens a new row of data memory, so runs are as long as they
            // divide.
            let out: DmTensor<Out, X, C, S, FlatE<E>> = if const { E::SIZE.is_multiple_of(64) } {
                BiasMask::kept_or::<m![{ FlatE<E> } / 64], m![{ FlatE<E> } % 64 / 8], _, _, _, _, _>(
                    device, scores, keep, bias,
                )
            } else {
                BiasMask::kept_or::<m![{ FlatE<E> } / 8], m![1], _, _, _, _, _>(
                    device, scores, keep, bias,
                )
            };
            view::unflatten(out)
        }

        /// Clears `NaN` and `±Inf` elements in a DM tensor to `0.0` in a single tagged vector op while
        /// preserving all finite elements bitwise.
        pub(crate) fn finite_or<In: Float, Out: Float, X: M, C: M, S: M, E: M + 'static>(
            device: &mut Device,
            input: &DmTensor<In, X, C, S, E>,
        ) -> DmTensor<Out, X, C, S, E> {
            const {
                assert!(
                    E::SIZE > 0 && E::SIZE.is_multiple_of(8),
                    "sanitize_non_finite requires a positive multiple of 8 elements per slice"
                );
            }
            map(
                device,
                Map::<DmTensor<Out, X, C, S, E>, Eights<E>>::tagged(
                    [
                        Cmp::Less(f32::INFINITY),
                        Cmp::Greater(f32::NEG_INFINITY),
                        Cmp::False,
                        Cmp::False,
                    ],
                    |x| x.and(tag::two_imm((BIT0_ZERO, 0.0f32), (BIT1_ZERO, 0.0f32))),
                ),
                input.view(),
            )
        }

        /// `scores` where `keep` has all bits set, else `bias`, both streamed in runs of `Inner`
        /// packets.
        fn kept_or<Outer: M, Inner: M, Out: Float, X: M, C: M, S: M, E: M>(
            device: &mut Device,
            scores: DmTensorView<'_, f32, X, C, S, E>,
            keep: DmTensorView<'_, f32, X, C, S, E>,
            bias: DmTensorView<'_, f32, X, C, S, E>,
        ) -> DmTensor<Out, X, C, S, E> {
            let cleared = zip_with(
                device,
                ZipWith::<DmTensor<f32, X, C, S, E>, Interleave<Outer, Inner>>::eights(|pair| {
                    pair.bits().zip_and().floats()
                }),
                (scores, keep),
            );
            zip_with(
                device,
                ZipWith::<DmTensor<Out, X, C, S, E>, Interleave<Outer, Inner>>::eights(|pair| {
                    pair.bits().zip_or().floats()
                }),
                (cleared.view(), bias),
            )
        }
    }
}

pub mod heads {
    //! Shared attention building blocks: Q/K norm + partial RoPE, KV scatter, sigmoid gating,
    //! single-pass `P @ V` over `[K, Out]`, and cross-slice online-softmax merge.

    use crate::primitives::contract::LaneMode;
    use crate::primitives::order::Lanes as _;
    use crate::primitives::order::Packets;
    use crate::primitives::{Map, map};
    use crate::tensor::layout::Cells;
    use crate::tensor::prelude::*;
    use crate::tensor::view;

    use super::arithmetic::Pointwise;
    use super::axis::AxisSum;
    use super::bias::BiasMask;
    use super::moments::Moments;
    use super::recurrent::Repeated;
    use super::turn::HeldTurn;
    use super::weighted::WeightedSum;
    use crate::functional::embedding::scatter;
    use crate::functional::normalization::EPSILON;
    use crate::primitives::contramap::moves::{dma, hold, put};
    use crate::primitives::order::Turned;
    use crate::primitives::tag;
    use crate::primitives::tag::Guard;
    use crate::primitives::{Contract, Transport, ZipWith, contract, contramap, zip_with};
    use crate::tensor::cache::{Block, Blocks, Layer};
    use crate::tensor::scalar::Readable;

    /// What a sum of weights gains, so a row that sees nothing divides by no zero.
    const FLOOR: f32 = 1e-12;

    /// `Waves` waves of `Wave` rows of `H` heads of width `Head`.
    pub type HeadsHbm<X, Waves, Wave, H, Head> =
        HbmTensor<bf16, X, Pair<Symbol<Waves>, m![Wave, H, Head]>>;
    /// `R` rows' keys or values.
    pub type KeysHbm<X, R, KvHead, Head> = HbmTensor<bf16, X, m![R, KvHead, Head]>;
    /// Each row's rotary coefficients (`[cos | sin]` low, `[-sin | cos]` high).
    pub type RotHbm<X, Waves, Wave, Rotated> =
        HbmTensor<bf16, X, Pair<Symbol<Waves>, m![Wave, Rotated]>>;

    type RowsDm<D, X, H, Head, Cl, Sl> = DmTensor<D, X, Cl, Sl, m![H, Head]>;

    /// Queries and keys of one wave in SRAM, beside the gains of their norms and the turns of their
    /// rows.
    pub struct QueryKey<
        X: M,
        Q: AxisName,
        K: AxisName,
        Head: AxisName,
        Rotated: AxisName,
        Cl: M,
        Sl: M,
    > {
        gains: [DmTensor<f32, X, Cl, Sl, m![Head]>; 2],
        turns: [DmTensor<bf16, X, Cl, Sl, m![Rotated]>; 2],
        query: RowsDm<bf16, X, Q, Head, Cl, Sl>,
        key: RowsDm<bf16, X, K, Head, Cl, Sl>,
    }

    impl<X, Q, K, Head, Rotated, Cl, Sl> QueryKey<X, Q, K, Head, Rotated, Cl, Sl>
    where
        X: M + 'static,
        Q: AxisName,
        K: AxisName,
        Head: AxisName,
        Rotated: AxisName,
        Cl: M + 'static,
        Sl: Cells,
    {
        #[inline]
        pub fn land<In: AxisName, Out: AxisName, Wave: AxisName>(
            device: &mut Device,
            (query_gain, key_gain): (&HbmTensor<f32, X, m![Head]>, &HbmTensor<f32, X, m![Head]>),
            (low, high): (
                &RotHbm<X, Out, Wave, Rotated>,
                &RotHbm<X, Out, Wave, Rotated>,
            ),
            (query, key): (
                &HeadsHbm<X, In, Wave, Q, Head>,
                &HeadsHbm<X, In, Wave, K, Head>,
            ),
        ) -> Self {
            Self {
                gains: [dma(device, query_gain), dma(device, key_gain)],
                turns: [dma(device, (low, 0usize)), dma(device, (high, 0usize))],
                query: dma(device, (query, 0usize)),
                key: dma(device, (key, 0usize)),
            }
        }

        /// Both as [`KeyedHeads::norm_rotate`] gives them. Their norms move nothing, so what is landed
        /// before this one hides behind them.
        #[inline]
        pub fn turn<Out: AxisName, Wave: AxisName>(
            self,
            device: &mut Device,
        ) -> (
            HeadsHbm<X, Out, Wave, Q, Head>,
            HeadsHbm<X, Out, Wave, K, Head>,
        ) {
            const { assert!(Out::SIZE == 1) };
            let Self {
                gains: [query_gain, key_gain],
                turns: [low, high],
                query,
                key,
            } = self;
            let turn = |device: &mut Device, table: DmTensor<bf16, X, Cl, Sl, m![Rotated]>| {
                let wide: DmTensor<f32, X, Cl, Sl, m![Rotated]> =
                    Pointwise::cast::<_, f32, _, _, _, _>(device, &table);
                hold::<VrfTensor<f32, X, Cl, Sl, m![Rotated]>, _>(device, &wide)
            };
            let (low, high) = (turn(device, low), turn(device, high));
            let query_gain: VrfTensor<f32, X, Cl, Sl, m![Head]> = hold(device, &query_gain);
            let key_gain: VrfTensor<f32, X, Cl, Sl, m![Head]> = hold(device, &key_gain);
            let query = KeyedHeads::rotate::<_, _, _, Rotated, _, _, _>(
                device,
                query,
                &query_gain,
                (&low, &high),
            );
            let key = KeyedHeads::rotate::<_, _, _, Rotated, _, _, _>(
                device,
                key,
                &key_gain,
                (&low, &high),
            );
            let queries = HeadsHbm::<X, Out, Wave, Q, Head>::new();
            let queries =
                contramap::<_, { Transport::Tdma }, (), _>(device, (queries, 0usize, &query));
            let keys = HeadsHbm::<X, Out, Wave, K, Head>::new();
            let keys = contramap::<_, { Transport::Tdma }, (), _>(device, (keys, 0usize, &key));
            (queries, keys)
        }
    }

    /// What the first wave of rows attended to, and its gate, in SRAM.
    pub struct Gated<X: M, H: AxisName, Head: AxisName, Cl: M, Sl: M> {
        attended: RowsDm<bf16, X, H, Head, Cl, Sl>,
        gate: RowsDm<bf16, X, H, Head, Cl, Sl>,
    }

    impl<X, H, Head, Cl, Sl> Gated<X, H, Head, Cl, Sl>
    where
        X: M + 'static,
        H: AxisName,
        Head: AxisName,
        Cl: M + 'static,
        Sl: M + 'static,
    {
        #[inline]
        pub fn land<Waves: AxisName, Wave: AxisName>(
            device: &mut Device,
            attended: &HeadsHbm<X, Waves, Wave, H, Head>,
            gate: &HeadsHbm<X, Waves, Wave, H, Head>,
        ) -> Self {
            Self {
                attended: dma(device, (attended, 0usize)),
                gate: dma(device, (gate, 0usize)),
            }
        }

        /// `attended * Pointwise::sigmoid(gate)`.
        #[inline]
        pub fn apply<Waves: AxisName, Wave: AxisName>(
            self,
            device: &mut Device,
        ) -> HeadsHbm<X, Waves, Wave, H, Head> {
            let Self { attended, gate } = self;
            let open: RowsDm<f32, X, H, Head, Cl, Sl> = Pointwise::sigmoid(device, &gate);
            drop(gate);
            let gated: RowsDm<bf16, X, H, Head, Cl, Sl> =
                Pointwise::mul(device, (&attended, &open));
            drop((attended, open));
            let out = HeadsHbm::<X, Waves, Wave, H, Head>::new();
            contramap::<HeadsHbm<X, Waves, Wave, H, Head>, { Transport::Tdma }, (), _>(
                device,
                (out, 0usize, &gated),
            )
        }
    }

    /// Heads as attention scores and stores them.
    pub struct KeyedHeads;

    impl KeyedHeads {
        /// Single-pass `Trf[Lane, Outer, K] @ DmView[Out, K] -> Dm[Outer, Lane, Out]` (in-place view,
        /// zero DM copy).
        #[inline]
        pub fn score_view<X, C, S, Lane, Outer, Out, K, SrcE, DstE>(
            device: &mut Device,
            query: &TrfTensor<bf16, X, C, S, Lane, Pair<Outer, K>>,
            keys: DmTensorView<'_, bf16, X, C, S, SrcE>,
        ) -> DmTensor<f32, X, C, S, DstE>
        where
            X: M + 'static,
            C: M + 'static,
            S: M + 'static,
            Lane: M + 'static,
            Outer: M + 'static,
            Out: M + 'static,
            K: M + 'static,
            SrcE: M + 'static,
            DstE: M + 'static,
        {
            type Order<Outer, Lane, Out, K> = Repeated<
                m![{ Outer }, { Out }, { K } / 16],
                m![{ K } % 16],
                m![{ Outer }, { Out }, { K } / 32],
                m![{ K } % 32],
                m![1],
                m![{ Outer }, { Out }],
                m![{ Outer }, { Out }],
                Lane,
                Turned<m![{ Outer }, { Out } / 2, { Lane }], m![{ Out } % 2]>,
            >;
            contract(
                device,
                Contract::<
                    DmTensor<f32, X, C, S, DstE>,
                    { Transport::Direct(Tu::Main) },
                    Order<Outer, Lane, Out, K>,
                >::then(LaneMode::Interleaved, |s| s.plain()),
                (keys, query, ()),
            )
        }

        /// Single-pass `Trf[Lane, Outer * Inner, K] @ DmView[K, Out] -> Dm[Outer, Inner, Lane, Out]`
        /// (row-major).
        #[inline]
        pub fn pv_columns<X, C, S, Lane, Outer, Inner, K, Out, SrcE, DstE>(
            device: &mut Device,
            weights: &TrfTensor<bf16, X, C, S, Lane, Pair<m![{ Outer }, { Inner }], K>>,
            values: DmTensorView<'_, bf16, X, C, S, SrcE>,
        ) -> DmTensor<bf16, X, C, S, DstE>
        where
            X: M + 'static,
            C: M + 'static,
            S: M + 'static,
            Lane: M + 'static,
            Outer: M + 'static,
            Inner: M + 'static,
            K: M + 'static,
            Out: M + 'static,
            SrcE: M + 'static,
            DstE: M + 'static,
        {
            type Order<Outer, Inner, Lane, K, Out> = Repeated<
                m![{ Out } / 32, { Outer }, { K }, { Out } % 32 / 16],
                m![{ Out } % 16],
                m![{ Out } / 32, { Outer }, { K }, { Inner }],
                m![{ Out } % 32],
                m![{ Out } % 32],
                m![{ Out } / 32, { Outer }, { Inner }],
                m![
                    { Out } / 32,
                    { Outer },
                    { Inner },
                    { Lane },
                    { Out } % 32 / 8
                ],
                m![{ Out } % 8],
                m![{ Out } % 8],
            >;
            contract(
                device,
                Contract::<
                    DmTensor<bf16, X, C, S, DstE>,
                    { Transport::Direct(Tu::Main) },
                    Order<Outer, Inner, Lane, K, Out>,
                >::then(LaneMode::Sequential, |s| s.plain()),
                (values, weights, ()),
            )
        }

        /// Merges partial attention outputs `o_acc` with per-slice `(m_acc, l_acc)` over slice axis
        /// `Axis`.
        #[inline]
        pub fn merge_blocks<Axis, X, C, Sl, Agreed, Lead, Head>(
            device: &mut Device,
            o_acc: DmTensor<bf16, X, C, Sl, Pair<Lead, Head>>,
            m_acc: DmTensor<f32, X, C, Sl, Pair<Lead, m![1 # 8]>>,
            l_acc: DmTensor<f32, X, C, Sl, Pair<Lead, m![1 # 8]>>,
        ) -> DmTensor<bf16, X, C, Agreed, Pair<Lead, Head>>
        where
            Axis: AxisName,
            X: M + 'static,
            C: M + 'static,
            Sl: Cells,
            Agreed: Cells,
            Lead: Cells,
            Head: M + 'static,
        {
            type Stat<X, C, S, Lead> = DmTensor<f32, X, C, S, Pair<Lead, m![1 # 8]>>;
            type StatVrf<X, C, S, Lead> = VrfTensor<f32, X, C, S, Pair<Lead, m![1 # 8]>>;
            let m_global: Stat<X, C, Agreed, Lead> =
                AxisSum::across::<{ ReduceOp::Max }, Axis, _, _, _, _, _, _>(device, &m_acc);
            let m_global: Stat<X, C, Sl, Lead> = view::relabel(m_global);
            let m_global_vrf: StatVrf<X, C, Sl, Lead> = hold(device, &m_global);
            drop(m_global);
            let beta_raw = ShiftedExp::of(device, &m_acc, &m_global_vrf);
            drop((m_acc, m_global_vrf));
            let beta: Stat<X, C, Sl, Lead> = BiasMask::finite_or(device, &beta_raw);
            drop(beta_raw);
            let beta_vrf: StatVrf<X, C, Sl, Lead> = hold(device, &beta);
            let l_scaled: Stat<X, C, Sl, Lead> = Pointwise::mul(device, (&l_acc, &beta_vrf));
            drop((l_acc, beta_vrf));
            let l_reg: Stat<X, C, Sl, Lead> = Pointwise::add(device, (&l_scaled, FLOOR));
            drop(l_scaled);
            let l_global: Stat<X, C, Agreed, Lead> =
                AxisSum::across::<{ ReduceOp::Sum }, Axis, _, _, _, _, _, _>(device, &l_reg);
            drop(l_reg);
            let l_global: Stat<X, C, Sl, Lead> = view::relabel(l_global);
            let l_global_vrf: StatVrf<X, C, Sl, Lead> = hold(device, &l_global);
            drop(l_global);
            let share: Stat<X, C, Sl, Lead> = Pointwise::div(device, (&beta, &l_global_vrf));
            drop((beta, l_global_vrf));
            let share_vrf: StatVrf<X, C, Sl, Lead> = hold(device, &share);
            drop(share);
            WeightedSum::sum_slices::<Axis, bf16, bf16, _, _, _, _, _, _>(
                device, &o_acc, &share_vrf,
            )
        }

        /// RMS norm and leading-`Rotated` RoPE of `H` heads over `Out` of `In` waves of `Wave` rows.
        #[inline]
        pub fn norm_rotate<X, Head, Rotated, H, In, Out, Wave, Cl, Sl>(
            device: &mut Device,
            gain: &HbmTensor<f32, X, m![Head]>,
            rot_low: &RotHbm<X, Out, Wave, Rotated>,
            rot_high: &RotHbm<X, Out, Wave, Rotated>,
            heads: &HeadsHbm<X, In, Wave, H, Head>,
        ) -> HeadsHbm<X, Out, Wave, H, Head>
        where
            X: M + 'static,
            Head: AxisName,
            Rotated: AxisName,
            H: AxisName,
            In: AxisName,
            Out: AxisName,
            Wave: AxisName,
            Cl: M + 'static,
            Sl: Cells,
        {
            type HeadsDm<X, H, Head, Cl, Sl> = DmTensor<bf16, X, Cl, Sl, m![H, Head]>;
            let gain_dm: DmTensor<f32, X, Cl, Sl, m![Head]> = dma(device, gain);
            let gain_vrf: VrfTensor<f32, X, Cl, Sl, m![Head]> = hold(device, &gain_dm);
            drop(gain_dm);
            let load_rot =
                |device: &mut Device, table: &RotHbm<X, Out, Wave, Rotated>, w: usize| {
                    let raw: DmTensor<bf16, X, Cl, Sl, m![Rotated]> = dma(device, (table, w));
                    let wide: DmTensor<f32, X, Cl, Sl, m![Rotated]> =
                        Pointwise::cast::<_, f32, _, _, _, _>(device, &raw);
                    hold::<VrfTensor<f32, X, Cl, Sl, m![Rotated]>, _>(device, &wide)
                };
            let mut out = HeadsHbm::<X, Out, Wave, H, Head>::new();
            for w in 0..Out::SIZE {
                let low = load_rot(device, rot_low, w);
                let high = load_rot(device, rot_high, w);
                let rows: HeadsDm<X, H, Head, Cl, Sl> = dma(device, (heads, w));
                let rotated = KeyedHeads::rotate(device, rows, &gain_vrf, (&low, &high));
                drop((low, high));
                type At<Out, Wave, H, Head> = Pair<m![1 #{!} Out], m![Wave, H, Head]>;
                let at = view::tile::<m![Out], 1, At<Out, Wave, H, Head>, _>(out.view_mut(), w);
                put(device, rotated.view(), at);
                drop(rotated);
            }
            out
        }

        /// Writes the first `live` rows' keys and values into the paged KV pool.
        #[inline]
        pub fn store_kv<X: M + 'static, KvHead: AxisName, Head: AxisName, R: AxisName>(
            device: &mut Device,
            blocks: Layer<&mut Blocks<KvHead, Head, Block, bf16, X>>,
            slots: &HbmTensor<i32, X, m![R]>,
            live: usize,
            keys: &KeysHbm<X, R, KvHead, Head>,
            values: &KeysHbm<X, R, KvHead, Head>,
        ) {
            scatter(device, (blocks, slots, live, (keys, values)));
        }

        /// `rows` of heads over their root mean squares times `gain`, turned by their positions.
        #[inline]
        fn rotate<X, H, Head, Rotated, Cl, Sl, G>(
            device: &mut Device,
            rows: DmTensor<bf16, X, Cl, Sl, m![H, Head]>,
            gain: &VrfTensor<f32, X, Cl, Sl, G>,
            (low, high): (
                &VrfTensor<f32, X, Cl, Sl, m![Rotated]>,
                &VrfTensor<f32, X, Cl, Sl, m![Rotated]>,
            ),
        ) -> DmTensor<bf16, X, Cl, Sl, m![H, Head]>
        where
            X: M + 'static,
            H: AxisName,
            Head: AxisName,
            Rotated: AxisName,
            Cl: M + 'static,
            Sl: Cells,
            G: M,
        {
            let squares = Moments::square_run(device, &rows);
            let inverse = Moments::inv_rms::<m![Head], EPSILON, _, _, _, _>(device, &squares);
            let inverse_vrf: VrfTensor<f32, X, Cl, Sl, m![H, 1 # 8]> = hold(device, &inverse);
            drop((squares, inverse));
            let normed = zip_with(
                device,
                ZipWith::<DmTensor<bf16, X, Cl, Sl, m![H, Head]>>::on(|x, (inv, g)| {
                    x.mul(inv).mul1(g)
                }),
                (rows.view(), (&inverse_vrf, gain)),
            );
            drop((rows, inverse_vrf));
            HeldTurn::rotate::<Head, Rotated, _, _, _, _, _>(device, normed.view(), low, high)
        }
    }

    /// The tag of a stream whose first comparison failed.
    const FIRST: Guard = Guard::clear(0);

    /// Scores as shares of their largest, before they are normalized.
    pub(crate) struct ShiftedExp;

    impl ShiftedExp {
        /// `exp(score - max)` in FP32, zero for a score of negative infinity even where `max` is that
        /// too.
        pub(crate) fn of<D, X: M, C: M, S: M, E: M + 'static, Y: M>(
            device: &mut Device,
            scores: &DmTensor<D, X, C, S, E>,
            max: &VrfTensor<f32, X, C, S, Y>,
        ) -> DmTensor<f32, X, C, S, E>
        where
            D: Readable,
        {
            const {
                assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
            }
            map(
                device,
                Map::<DmTensor<f32, X, C, S, E>, Packets<m![{ E } / 8], m![{ E } % 8]>>::tagged(
                    [Cmp::Equal(f32::NEG_INFINITY); 4],
                    |x| x.fp(|x| x.sub(tag::reg(FIRST, max)).exp()),
                ),
                scores.view(),
            )
        }
    }
}

pub mod gqa {
    //! Full Gated GQA across all regimes: single-token `D1`, 8-row-per-pass waves (`D16`/`P32`/`D128`),
    //! and 256-row / 1024-row prefill.
    //!
    //! - Each form reads a first window in its own mapping. The others are a number known at run time,
    //!   each merged with those before it under the larger maximum.
    //! - A prompt's rows sit in its last windows, so [`Spans`] lists those first, and only those hide
    //!   positions from a row.

    use crate::primitives::contramap::SwitchConfig;
    use crate::tensor::hbm;
    use crate::tensor::layout::Cells;
    use crate::tensor::view;
    use core::marker::PhantomData;

    use crate::tensor::prelude::*;

    use super::arithmetic::Pointwise;
    use super::axis::AxisSum;
    use super::bias::BiasMask;
    use super::ffn::Output;
    use super::ffn::few::Chips;
    use super::ffn::map::Weights;
    use super::ffn::paired::{OutWeights, PairedRows};
    use super::heads::KeyedHeads;
    use super::heads::ShiftedExp;
    use crate::functional::attention::geometry::scale;
    use crate::primitives::contract::product;
    use crate::primitives::contramap::moves::{dma, hold, put};
    use crate::primitives::contramap::switch_config;
    use crate::primitives::order::{Packets, Routed};
    use crate::primitives::{Entry, Keyed, Lengths, Transport, contramap, flat_map};
    use crate::tensor::cache;
    use crate::tensor::cache::{Block, Blocks, KeyValue, Layer as Pool};

    axes![
        One = 1,
        Two = 2,
        Cluster2 = 2,
        Rows4 = 4,
        QPack4 = 4,
        Lane4 = 4,
        Wave8 = 8,
        Row8 = 8,
        QRow8 = 8,
        Pf256Tiles = 4,
        PfTiles = 10,
        Pass16 = 16,
        Row16 = 16,
        BlockIndex = 32,
        Wave32 = 32,
        Cache64 = 64,
        Half128 = 128,
        Spans = 72,
        Trip4Blocks = 128,
        Wave128 = 128,
        Wave256 = 256,
        Slices = 256,
        PfTile256 = 256,
        Wave512 = 512,
        Seen = 2049,
    ];

    pub type RowCl<Wave, Half> = m![Wave / Half];
    pub type RowSl<Wave, Half> = m![Wave % Half # 256];
    pub type B8Entries = Pair<Symbol<Half128>, m![Row8, One, Trip4Blocks]>;
    pub type B8LengthsHbm<X> = HbmTensor<i32, X, Pair<Symbol<Half128>, m![Row8, One]>>;
    /// The bias of a row for each count of positions it sees, from none.
    pub type SeenHbm<X> = HbmTensor<f32, X, m![Seen, Trip4Blocks / 4, Cache64]>;
    /// The byte offset in [`SeenHbm`] of each row's bias.
    pub type B8SeenHbm<X> = HbmTensor<i32, X, Pair<Symbol<Half128>, m![Row8]>>;
    pub type D128Entries = Pair<Symbol<Wave256>, m![Row8, One, Trip4Blocks]>;
    pub type D128LengthsHbm<X> = HbmTensor<i32, X, Pair<Symbol<Wave256>, m![Row8, One]>>;
    pub type D128SeenHbm<X> = HbmTensor<i32, X, Pair<Symbol<Wave256>, m![Row8]>>;
    /// The blocks of each window of a prompt's positions, the last windows first.
    pub type SpansHbm<X> = HbmTensor<i32, X, Pair<Symbol<Spans>, Symbol<BlockIndex>>>;
    type BiasTile = m![PfTile256, BlockIndex / 4, Cache64];
    /// The biases of four tiles of rows, each seeing a tile more positions than the one before: the
    /// rows read the last window but one through tile 2, the last through tile 0 and any other through
    /// tile 3.
    pub type Pf256BiasHbm<X> = HbmTensor<f32, X, Pair<Symbol<Pf256Tiles>, BiasTile>>;
    /// The byte offset of each window's tile in [`Pf256BiasHbm`], in the order of [`SpansHbm`].
    pub type Pf256TilesHbm<X> = HbmTensor<i32, X, Pair<Symbol<Spans>, m![Two]>>;
    /// The biases of ten tiles of rows, each seeing a tile more positions than the one before: quarter
    /// `q` of the rows reads window `w` through tile `q + 2 * (3 - w)`.
    pub type PfBiasHbm<X> = HbmTensor<f32, X, Pair<Symbol<PfTiles>, BiasTile>>;
    pub type PfQueryHbm<X, KvH, G, H> =
        HbmTensor<bf16, X, Pair<Symbol<Rows4>, m![Cluster2, QPack4, Lane4, QRow8, KvH, G, H]>>;
    pub type Pf256QueryHbm<X, KvH, G, H> =
        HbmTensor<bf16, X, m![Cluster2, QPack4, Lane4, QRow8, KvH, G, H]>;

    type PfOnlineSl<KvH> = m![KvH, QPack4, BlockIndex / 4, Lane4];
    type PfMergeSl<KvH> = m![KvH, QPack4, Lane4, BlockIndex / 4];
    type PfMergeAgreed<KvH> = m![KvH, QPack4, Lane4, 8];
    type PfMergeMerged<KvH> = m![KvH, QPack4, Lane4, 1 # 8];
    type PfKvGatherDm<X, KvH, H> = DmTensor<
        bf16,
        X,
        m![2],
        m![KvH, 4, BlockIndex / 4, 1 # 4],
        m![BlockIndex % 4, Block, KeyValue, H],
    >;
    type PfKeysValues<X, KvH, H> = [PfKvB<X, KvH, H>; 2];
    type PfKvB<X, KvH, H> =
        DmTensor<bf16, X, m![Cluster2], PfOnlineSl<KvH>, Pair<m![Cache64], m![H]>>;
    type PfLogitsDm<X, KvH, G> =
        DmTensor<f32, X, m![Cluster2], PfOnlineSl<KvH>, Pair<m![G, QRow8], m![Cache64]>>;
    type PfStatDm<X, KvH, G> =
        DmTensor<f32, X, m![Cluster2], PfOnlineSl<KvH>, Pair<m![G, QRow8], m![1 # 8]>>;
    type PfStatVrf<X, KvH, G> =
        VrfTensor<f32, X, m![Cluster2], PfOnlineSl<KvH>, Pair<m![G, QRow8], m![1 # 8]>>;
    type PfOutAccDm<X, KvH, G, H> =
        DmTensor<bf16, X, m![Cluster2], PfOnlineSl<KvH>, m![G, QRow8, H]>;
    type PfAcc<X, KvH, G, H> = (
        PfOutAccDm<X, KvH, G, H>,
        PfStatDm<X, KvH, G>,
        PfStatDm<X, KvH, G>,
    );
    type PfQTrf<X, KvH, G, H> =
        TrfTensor<bf16, X, m![Cluster2], PfOnlineSl<KvH>, m![QRow8], Pair<m![G], m![H]>>;
    type PfQRaw<X, KvH, G, H> =
        DmTensor<bf16, X, m![Cluster2], m![KvH, QPack4, 8, Lane4], m![QRow8, G, H]>;
    type PfBiasLoad<X> = DmTensor<
        f32,
        X,
        m![PfTile256 / 128],
        m![2, PfTile256 % 128 / 32, BlockIndex / 4, PfTile256 % 32 / 8],
        m![PfTile256 % 8, Cache64],
    >;

    type PfBiasDm<X, KvH> = DmTensor<f32, X, m![Cluster2], PfOnlineSl<KvH>, m![QRow8, Cache64]>;

    /// Preloaded constants for 256-row prefill attention.
    pub struct Prefill256Consts<X: M, KvH: AxisName, G: AxisName> {
        bias: PfLogitsDm<X, KvH, G>,
    }

    type BatchStat<X, C, Sl, G> = DmTensor<f32, X, C, Sl, Pair<m![One, G # 8], m![1 # 8]>>;
    type BatchStatVrf<X, C, Sl, G> = VrfTensor<f32, X, C, Sl, Pair<m![One, G # 8], m![1 # 8]>>;

    type BatchLogits<X, C, Sl, G> = DmTensor<f32, X, C, Sl, Pair<m![One, G # 8], m![Cache64]>>;
    type BatchQuery<X, C, Sl, G, H> = TrfTensor<bf16, X, C, Sl, m![G # 8], Pair<m![One], m![H]>>;
    /// A pass's keys and values, and its bias.
    type Loaded<X, C, Sl, G, H> = (BatchHeld<X, C, Sl, H>, BatchLogits<X, C, Sl, G>);
    type BatchHeld<X, C, Sl, H> = DmTensor<bf16, X, C, Sl, m![One, Cache64, KeyValue, H]>;
    /// Outputs, maxima and sums of the windows so far.
    type Partials<X, C, Sl, G, H> = (
        DmTensor<bf16, X, C, Sl, Pair<m![One, G # 8], m![H]>>,
        BatchStat<X, C, Sl, G>,
        BatchStat<X, C, Sl, G>,
    );
    type OneQueryHbm<X, KvH, G, H> = HbmTensor<bf16, X, Pair<Symbol<Wave8>, m![One, KvH, G, H]>>;
    type OneSl = m![Row8, Trip4Blocks / 4];
    type BatchCl = m![Row8 / 4];
    type BatchSl<KvH> = m![KvH, Row8 % 4, Trip4Blocks / 4];
    /// What eight rows a pass read: their blocks, how many of them each reads, and the bias of each.
    pub struct BatchReads<'a, X: M, T: AxisName> {
        pub entries: &'a HbmTensor<i32, X, Pair<Symbol<T>, m![Row8, One, Trip4Blocks]>>,
        pub lengths: &'a HbmTensor<i32, X, Pair<Symbol<T>, m![Row8, One]>>,
        /// A bias for each count of positions a row sees, and the byte offset of each row's.
        pub seen: (
            &'a SeenHbm<X>,
            &'a HbmTensor<i32, X, Pair<Symbol<T>, m![Row8]>>,
        ),
    }

    impl<X: M + 'static, T: AxisName> BatchReads<'_, X, T> {
        #[inline]
        fn blocks<KvH: AxisName, H: AxisName, C: M + 'static, Sl: Cells>(
            &self,
            device: &mut Device,
            blocks: Pool<&Blocks<KvH, H, cache::Block, bf16, X>>,
            pass: usize,
        ) -> BatchHeld<X, C, Sl, H> {
            type ByBlock<H> = m![One, Trip4Blocks % 4, Block, KeyValue, H];
            type Lists = m![Row8, One, Trip4Blocks];
            type Counts = m![Row8, One];
            let entries = view::alias_tile::<m![T], 1, Lists, Lists, _, _, _>(self.entries, pass);
            let lengths = view::alias_tile::<m![T], 1, Counts, Counts, _, _, _>(self.lengths, pass);
            let held = flat_map::<DmTensor<bf16, X, C, Sl, ByBlock<H>>, (), _>(
                device,
                (
                    Entry::from_layer(blocks),
                    &*entries,
                    Lengths::<m![Trip4Blocks], _, true>::new(&*lengths, 0),
                ),
            );
            view::relabel(held)
        }

        /// The biases of a pass on clusters `By` and slices `BySl`, one for each query head.
        #[inline]
        fn bias<C: M + 'static, By: M + 'static, BySl: Cells, G: AxisName>(
            &self,
            device: &mut Device,
            pass: usize,
        ) -> BatchLogits<X, C, BySl, G> {
            let (biases, seen) = self.seen;
            let seen = view::alias_tile::<m![T], 1, m![Row8], m![Row8], _, _, _>(seen, pass);
            type Bias<X, By, BySl> = DmTensor<f32, X, By, BySl, Pair<m![One, 8], m![Cache64]>>;
            let bias = flat_map::<
                Bias<X, By, BySl>,
                Keyed<m![Seen], m![Trip4Blocks / 4, Cache64]>,
                _,
            >(device, (biases, &*seen));
            view::relabel(bias)
        }
    }

    /// The merged outputs' transfer, under which the next rows are scored, then the merge.
    type PfMerging<X, KvH, G, H> = (
        DmTensor<bf16, X, m![Cluster2], PfMergeSl<KvH>, m![G, QRow8, H]>,
        [DmTensor<f32, X, m![Cluster2], PfMergeSl<KvH>, Pair<m![G, QRow8], m![1 # 8]>>; 2],
    );

    type PfTile<X, KvH, G, H> =
        DmTensor<bf16, X, m![Cluster2], PfMergeMerged<KvH>, m![QRow8, G, H]>;

    /// 1024-row prefill attention, 256 rows after the other: the first 512 rows see `SEEN` windows of
    /// positions, and the others one more. All of them read the same windows.
    pub struct Prefill1k<'a, const SEEN: usize, X: M, KvH: AxisName, G: AxisName, H: AxisName> {
        pub table: &'a SpansHbm<X>,
        pub bias: &'a PfBiasHbm<X>,
        pub blocks: Pool<&'a Blocks<KvH, H, cache::Block, bf16, X>>,
        pub query: PhantomData<G>,
    }

    /// What a prefill reads besides its queries, as it loads.
    pub struct PfOpened<const SEEN: usize, X: M, KvH: AxisName, H: AxisName> {
        windows: [PfKvGatherDm<X, KvH, H>; SEEN],
        last: PfKvGatherDm<X, KvH, H>,
        biases: [PfBiasDm<X, KvH>; SEEN],
    }

    impl<const SEEN: usize, X, KvH, G, H> Prefill1k<'_, SEEN, X, KvH, G, H>
    where
        X: M + 'static,
        KvH: AxisName,
        G: AxisName,
        H: AxisName,
    {
        #[inline]
        fn window(&self, device: &mut Device, at: usize) -> PfKvGatherDm<X, KvH, H> {
            GroupedQuery::windowed(device, self.blocks, self.table, at)
        }

        /// What `quarter` of the rows sees of `window`.
        #[inline]
        fn seen(&self, device: &mut Device, quarter: usize, window: usize) -> PfBiasDm<X, KvH> {
            let bias = view::tile::<m![PfTiles], 1, Pair<m![1 # PfTiles], BiasTile>, _>(
                self.bias.view(),
                quarter + 2 * (3 - window),
            );
            let bias: PfBiasLoad<X> = dma(device, bias);
            view::relabel(bias)
        }

        #[inline]
        fn all_seen(&self, device: &mut Device, quarter: usize) -> [PfBiasDm<X, KvH>; SEEN] {
            const { GroupedQuery::counted::<SEEN>() }
                .map(|window| self.seen(device, quarter, window))
        }

        #[inline]
        pub fn open(&self, device: &mut Device) -> PfOpened<SEEN, X, KvH, H> {
            PfOpened {
                windows: const { GroupedQuery::counted::<SEEN>() }
                    .map(|at| self.window(device, at)),
                last: self.window(device, SEEN),
                biases: self.all_seen(device, 0),
            }
        }

        #[inline]
        pub fn forward(
            &self,
            device: &mut Device,
            query: &PfQueryHbm<X, KvH, G, H>,
            opened: PfOpened<SEEN, X, KvH, H>,
        ) -> PfQueryHbm<X, KvH, G, H> {
            let PfOpened {
                windows,
                last,
                biases,
            } = opened;
            let load = |device: &mut Device, quarter: usize| -> PfQRaw<X, KvH, G, H> {
                dma(device, (query, quarter))
            };
            let rows = load(device, 0);
            let windows = windows.map(|window| GroupedQuery::pf_route(device, window));
            let spread = |device: &mut Device, bias: &PfBiasDm<X, KvH>| {
                GroupedQuery::spread_bias(device, bias)
            };
            // The scores of 256 rows, `first` the bias of their first window, over the first `SEEN`.
            // Each window's bias spreads behind the scores of the one before.
            let score = |device: &mut Device,
                         rows: &PfQTrf<X, KvH, G, H>,
                         first: PfLogitsDm<X, KvH, G>,
                         later: [&PfBiasDm<X, KvH>; 2]| {
                if const { SEEN == 3 } {
                    let second = spread(device, later[0]);
                    let acc = GroupedQuery::first_step(device, rows, &windows[0], Some(&first));
                    drop(first);
                    let third = spread(device, later[1]);
                    let acc =
                        GroupedQuery::next_step(device, rows, &windows[1], Some(&second), acc);
                    drop(second);
                    GroupedQuery::next_step(device, rows, &windows[2], Some(&third), acc)
                } else {
                    GroupedQuery::first_step(device, rows, &windows[0], Some(&first))
                }
            };
            let mut output = PfQueryHbm::<X, KvH, G, H>::new();
            let mut store = |device: &mut Device, quarter: usize, tile: PfTile<X, KvH, G, H>| {
                GroupedQuery::pf_store(device, &mut output, quarter, tile);
            };
            // The next rows load behind a quarter's scores, and its outputs gather behind the next
            // one's. A bias spreads right before its use: a transfer that reads the one before holds
            // the core. The second half sees each window but the first as the first half saw the one
            // before.
            const { assert!(SEEN == 1 || SEEN == 3) };
            let (mid, end) = const { (SEEN / 2, SEEN - 1) };
            let seen0 = biases;
            let first = spread(device, &seen0[0]);
            let held: PfQTrf<X, KvH, G, H> = hold(device, &rows);
            drop(rows);
            let (rows, seen1) = (load(device, 1), self.all_seen(device, 1));
            let acc = score(device, &held, first, [&seen0[mid], &seen0[end]]);
            drop(held);
            let last = GroupedQuery::pf_route(device, last);
            let first = spread(device, &seen1[0]);
            let m0 = GroupedQuery::pf_gather(device, acc);
            let held: PfQTrf<X, KvH, G, H> = hold(device, &rows);
            drop(rows);
            let (rows, seen2) = (load(device, 2), self.seen(device, 2, 0));
            let acc = score(device, &held, first, [&seen1[mid], &seen1[end]]);
            drop(held);
            let t0 = GroupedQuery::pf_merge(device, m0);
            let first = spread(device, &seen2);
            let m1 = GroupedQuery::pf_gather(device, acc);
            store(device, 0, t0);
            let held: PfQTrf<X, KvH, G, H> = hold(device, &rows);
            drop(rows);
            let (rows, seen3) = (load(device, 3), self.seen(device, 3, 0));
            let acc = score(device, &held, first, [&seen0[0], &seen0[mid]]);
            let bias = spread(device, &seen0[end]);
            let acc = GroupedQuery::next_step(device, &held, &last, Some(&bias), acc);
            drop((held, bias));
            let t1 = GroupedQuery::pf_merge(device, m1);
            let first = spread(device, &seen3);
            let m2 = GroupedQuery::pf_gather(device, acc);
            store(device, 1, t1);
            let held: PfQTrf<X, KvH, G, H> = hold(device, &rows);
            drop(rows);
            let acc = score(device, &held, first, [&seen1[0], &seen1[mid]]);
            let bias = spread(device, &seen1[end]);
            let acc = GroupedQuery::next_step(device, &held, &last, Some(&bias), acc);
            drop((held, bias, windows, last));
            let t2 = GroupedQuery::pf_merge(device, m2);
            let m3 = GroupedQuery::pf_gather(device, acc);
            store(device, 2, t2);
            let t3 = GroupedQuery::pf_merge(device, m3);
            store(device, 3, t3);
            output
        }
    }

    impl<X: M + 'static, KvH: AxisName, G: AxisName, H: AxisName> Prefill1k<'_, 3, X, KvH, G, H> {
        /// As [`Self::forward`] over the first `windows` of the table, more than four. SRAM holds a few
        /// of them, so each one serves every quarter of the rows before the next takes its place.
        #[inline]
        pub fn forward_far(
            &self,
            device: &mut Device,
            query: &PfQueryHbm<X, KvH, G, H>,
            windows: usize,
        ) -> PfQueryHbm<X, KvH, G, H> {
            type Quarter<X, KvH, G, H> = PfAcc<X, KvH, G, H>;
            let rows: [PfQRaw<X, KvH, G, H>; 4] =
                const { GroupedQuery::counted::<4>() }.map(|quarter| dma(device, (query, quarter)));
            let next = |device: &mut Device,
                        quarter: usize,
                        window: &PfKeysValues<X, KvH, H>,
                        bias: Option<&PfLogitsDm<X, KvH, G>>,
                        acc: Quarter<X, KvH, G, H>| {
                let query: PfQTrf<X, KvH, G, H> = hold(device, &rows[quarter]);
                GroupedQuery::next_step(device, &query, window, bias, acc)
            };
            // The rows start past the first of the last four windows, so they see it whole.
            let window = self.window(device, 0);
            let window = GroupedQuery::pf_route(device, window);
            let mut accs = const { GroupedQuery::counted::<4>() }.map(|quarter| {
                let query: PfQTrf<X, KvH, G, H> = hold(device, &rows[quarter]);
                GroupedQuery::first_step(device, &query, &window, None)
            });
            drop(window);
            let masked = |device: &mut Device, at: usize, accs: [Quarter<X, KvH, G, H>; 4]| {
                let window = self.window(device, at);
                let window = GroupedQuery::pf_route(device, window);
                let mut quarter = 0;
                accs.map(|acc| {
                    let own = quarter;
                    quarter += 1;
                    let bias = self.seen(device, own, at);
                    let bias = GroupedQuery::spread_bias(device, &bias);
                    next(device, own, &window, Some(&bias), acc)
                })
            };
            accs = masked(device, 1, accs);
            accs = masked(device, 2, accs);
            accs = masked(device, 3, accs);
            for at in 4..windows {
                let window = self.window(device, at);
                let window = GroupedQuery::pf_route(device, window);
                let [a0, a1, a2, a3] = accs;
                let step = |device: &mut Device, quarter: usize, acc: Quarter<X, KvH, G, H>| {
                    let (outputs, maxima, sums) = next(device, quarter, &window, None, acc);
                    let (outputs, maxima) = GroupedQuery::carried(device, &outputs, &maxima);
                    (outputs, maxima, sums)
                };
                accs = [
                    step(device, 0, a0),
                    step(device, 1, a1),
                    step(device, 2, a2),
                    step(device, 3, a3),
                ];
            }
            drop(rows);
            let mut output = PfQueryHbm::<X, KvH, G, H>::new();
            let mut finish = |device: &mut Device, quarter: usize, acc: Quarter<X, KvH, G, H>| {
                let merging = GroupedQuery::pf_gather(device, acc);
                let tile = GroupedQuery::pf_merge(device, merging);
                GroupedQuery::pf_store(device, &mut output, quarter, tile);
            };
            let [a0, a1, a2, a3] = accs;
            finish(device, 0, a0);
            finish(device, 1, a1);
            finish(device, 2, a2);
            finish(device, 3, a3);
            output
        }
    }

    /// One row's attention, its first window scored. The row's positions come in eight parts, each as a
    /// row of [`GroupedQuery::sdpa_batch`]: a transfer is as wide as the processing elements it fills,
    /// and each takes two.
    pub struct OneRow<X: M, KvH: AxisName, G: AxisName, H: AxisName> {
        query: BatchQuery<X, m![KvH], OneSl, G, H>,
        first: BatchHeld<X, m![KvH], OneSl, H>,
        scores: BatchLogits<X, m![KvH], OneSl, G>,
        bias: BatchLogits<X, m![KvH], OneSl, G>,
    }

    impl<X: M + 'static, KvH: AxisName, G: AxisName, H: AxisName> OneRow<X, KvH, G, H> {
        /// Scores the first window. Its bias still lands when this returns, and what is landed next
        /// follows it.
        #[inline]
        pub fn open<T: AxisName>(
            device: &mut Device,
            query8: &OneQueryHbm<X, KvH, G, H>,
            reads: &BatchReads<'_, X, T>,
            blocks: Pool<&Blocks<KvH, H, cache::Block, bf16, X>>,
        ) -> Self {
            // The query enters its register before the gather, whose writes would hold the read of it.
            type Query<X, KvH, Parts, G, H> =
                DmTensor<bf16, X, m![KvH], m![{ Parts }, G # 8, H / 64], m![One, H % 64]>;
            let query: Query<X, KvH, m![8], G, H> = dma(device, (query8, 0usize));
            let query: Query<X, KvH, m![Row8], G, H> = view::relabel(query);
            let query: BatchQuery<X, m![KvH], OneSl, G, H> =
                GroupedQuery::batch_query(device, query.view());
            let first = reads.blocks(device, blocks, 0);
            let scores = GroupedQuery::scores(device, &query, &first);
            let bias = reads.bias::<_, m![2], OneSl, _>(device, 0);
            Self {
                query,
                first,
                scores,
                bias,
            }
        }

        /// What the row reads of `windows` windows, as row 0 of its wave.
        #[inline]
        pub fn attend<T: AxisName>(
            self,
            device: &mut Device,
            reads: &BatchReads<'_, X, T>,
            blocks: Pool<&Blocks<KvH, H, cache::Block, bf16, X>>,
            windows: usize,
        ) -> OneQueryHbm<X, KvH, G, H> {
            type Agreed = m![256];
            let Self {
                query,
                first,
                scores,
                bias,
            } = self;
            let logits = GroupedQuery::scaled::<_, _, _, _, H>(device, scores, &bias);
            drop(bias);
            let mut partials = GroupedQuery::attend_first(device, logits, first);
            for window in 1..windows {
                let loaded: Loaded<X, m![KvH], OneSl, G, H> = (
                    reads.blocks(device, blocks, window),
                    reads.bias::<_, m![2], OneSl, _>(device, window),
                );
                partials = GroupedQuery::attend_next(device, &query, loaded, partials);
            }
            drop(query);
            let (outputs, maxima, sums) = partials;
            let merged = KeyedHeads::merge_blocks::<
                Slices,
                X,
                m![KvH],
                m![Slices],
                Agreed,
                m![One, G # 8],
                m![H],
            >(
                device,
                view::relabel(outputs),
                view::relabel(maxima),
                view::relabel(sums),
            );
            let merged: DmTensor<bf16, X, m![KvH], Agreed, m![One, G # 8, H]> =
                view::relabel(merged);
            let row: DmTensor<bf16, X, m![KvH], m![1 # 256], m![One, G, H]> = dma(device, &merged);
            drop(merged);
            let mut out = OneQueryHbm::<X, KvH, G, H>::new();
            put(
                device,
                row.view(),
                view::tile::<m![Wave8], 1, Pair<m![1 #{!} Wave8], m![One, KvH, G, H]>, _>(
                    out.view_mut(),
                    0,
                ),
            );
            out
        }
    }

    /// Grouped-query attention over whole histories.
    pub struct GroupedQuery;

    impl GroupedQuery {
        /// The blocks of window `at` of the table.
        #[inline]
        fn windowed<X: M + 'static, KvH: AxisName, H: AxisName>(
            device: &mut Device,
            pool: Pool<&Blocks<KvH, H, cache::Block, bf16, X>>,
            table: &SpansHbm<X>,
            at: usize,
        ) -> PfKvGatherDm<X, KvH, H> {
            type Row = Symbol<BlockIndex>;
            let entries = view::alias_tile::<m![Spans], 1, Row, Row, _, _, _>(table, at);
            flat_map::<_, (), _>(device, (Entry::from_layer(pool), &*entries))
        }

        #[inline]
        fn pf_store<X: M + 'static, KvH: AxisName, G: AxisName, H: AxisName>(
            device: &mut Device,
            output: &mut PfQueryHbm<X, KvH, G, H>,
            quarter: usize,
            tile: PfTile<X, KvH, G, H>,
        ) {
            put(
                device,
                tile.view(),
                view::tile::<
                    m![Rows4],
                    1,
                    Pair<m![1 #{!} Rows4], m![Cluster2, QPack4, Lane4, QRow8, KvH, G, H]>,
                    _,
                >(output.view_mut(), quarter),
            );
        }

        /// What scales the products of heads of width `H`: `1 / sqrt(H)`.
        pub(crate) const fn root<H: AxisName>() -> f32 {
            const { f32::from_bits(scale(H::SIZE) as u32) }
        }

        /// The values weighed by the exponentials of `logits` under the maximum `m_vrf`, and their sum.
        #[inline]
        fn weigh_decode<X: M + 'static, C: M + 'static, Sl: Cells, G: AxisName, H: AxisName>(
            device: &mut Device,
            logits: DmTensor<f32, X, C, Sl, Pair<m![One, G # 8], m![Cache64]>>,
            m_vrf: BatchStatVrf<X, C, Sl, G>,
            v_view: DmTensorView<'_, bf16, X, C, Sl, m![One, Cache64, 1 # KeyValue, H]>,
        ) -> (
            DmTensor<bf16, X, C, Sl, Pair<m![One, G # 8], m![H]>>,
            BatchStat<X, C, Sl, G>,
        ) {
            let w_raw = ShiftedExp::of(device, &logits, &m_vrf);
            drop((logits, m_vrf));
            let w_f32: DmTensor<f32, X, C, Sl, Pair<m![One, G # 8], m![Cache64]>> =
                BiasMask::finite_or(device, &w_raw);
            drop(w_raw);
            let l_acc = AxisSum::within::<{ ReduceOp::Sum }, Cache64, _, _, _, _, _, _>(
                device,
                w_f32.view(),
            );
            let w_b: DmTensor<bf16, X, C, Sl, Pair<m![One, G # 8], m![Cache64]>> =
                Pointwise::cast::<_, bf16, _, _, _, _>(device, &w_f32);
            drop(w_f32);
            let w_b2: DmTensor<bf16, X, C, Sl, m![One, One, G # 8, Cache64]> = view::relabel(w_b);
            let w_trf: TrfTensor<bf16, X, C, Sl, m![G # 8], Pair<m![One, One], m![Cache64]>> =
                hold(device, &w_b2);
            drop(w_b2);
            let o_acc = KeyedHeads::pv_columns::<
                _,
                _,
                _,
                m![G # 8],
                m![One],
                m![One],
                m![Cache64],
                m![H],
                _,
                _,
            >(device, &w_trf, v_view);
            (o_acc, l_acc)
        }

        /// A row's query in registers. Each of the 32 slices that hold a part of it gives that to all
        /// of them.
        #[inline]
        fn batch_query<X, C, From, Sl, G, H>(
            device: &mut Device,
            query: DmTensorView<'_, bf16, X, C, From, m![One, H % 64]>,
        ) -> BatchQuery<X, C, Sl, G, H>
        where
            X: M + 'static,
            C: M + 'static,
            From: M + 'static,
            Sl: M + 'static,
            G: AxisName,
            H: AxisName,
        {
            type Shared<G, H> = Routed<
                m![G # 8, H / 64],
                Packets<m![G # 8, H / 16], m![H % 16], m![H % 16], m![One], m![H % 64]>,
            >;
            let route = SwitchConfig::Broadcast1 {
                slice1: 32,
                slice0: 1,
            };
            contramap::<BatchQuery<X, C, Sl, G, H>, { Transport::Switch(Tu::Sub) }, Shared<G, H>, _>(
                device,
                (query, route),
            )
        }

        /// The products of each query and key of a window.
        #[inline]
        fn scores<X: M + 'static, C: M + 'static, Sl: M + 'static, G: AxisName, H: AxisName>(
            device: &mut Device,
            query: &BatchQuery<X, C, Sl, G, H>,
            held: &BatchHeld<X, C, Sl, H>,
        ) -> BatchLogits<X, C, Sl, G> {
            let keys =
                view::tile::<m![KeyValue], 1, m![One, Cache64, 1 # KeyValue, H], _>(held.view(), 0);
            KeyedHeads::score_view::<_, _, _, m![G # 8], m![One], m![Cache64], m![H], _, _>(
                device, query, keys,
            )
        }

        #[inline]
        fn scaled<X: M + 'static, C: M + 'static, Sl: M + 'static, G: AxisName, H: AxisName>(
            device: &mut Device,
            raw: BatchLogits<X, C, Sl, G>,
            bias: &BatchLogits<X, C, Sl, G>,
        ) -> BatchLogits<X, C, Sl, G> {
            let scaled: BatchLogits<X, C, Sl, G> =
                Pointwise::mul(device, (&raw, GroupedQuery::root::<H>()));
            drop(raw);
            BiasMask::mask_bias(device, &scaled, bias)
        }

        /// The attention over a first window.
        #[inline]
        fn attend_first<X: M + 'static, C: M + 'static, Sl: Cells, G: AxisName, H: AxisName>(
            device: &mut Device,
            logits: BatchLogits<X, C, Sl, G>,
            held: BatchHeld<X, C, Sl, H>,
        ) -> Partials<X, C, Sl, G, H> {
            let values =
                view::tile::<m![KeyValue], 1, m![One, Cache64, 1 # KeyValue, H], _>(held.view(), 1);
            let m_acc = AxisSum::within::<{ ReduceOp::Max }, Cache64, _, _, _, _, _, _>(
                device,
                logits.view(),
            );
            let m_vrf = hold(device, &m_acc);
            let (o_acc, l_acc) = GroupedQuery::weigh_decode(device, logits, m_vrf, values);
            (o_acc, m_acc, l_acc)
        }

        /// `partials` and one more window, under the larger maximum of both. Runs in a loop.
        #[inline]
        fn attend_next<X: M + 'static, C: M + 'static, Sl: Cells, G: AxisName, H: AxisName>(
            device: &mut Device,
            query: &BatchQuery<X, C, Sl, G, H>,
            loaded: Loaded<X, C, Sl, G, H>,
            (o_acc, m_acc, l_acc): Partials<X, C, Sl, G, H>,
        ) -> Partials<X, C, Sl, G, H> {
            let (held, bias) = loaded;
            let raw = GroupedQuery::scores(device, query, &held);
            let logits = GroupedQuery::scaled::<_, _, _, _, H>(device, raw, &bias);
            let m_win = AxisSum::within::<{ ReduceOp::Max }, Cache64, _, _, _, _, _, _>(
                device,
                logits.view(),
            );
            let m_new: BatchStat<X, C, Sl, G> =
                AxisSum::pairwise::<{ ReduceOp::Max }, _, _, _, _>(device, &m_acc, &m_win);
            drop(m_win);
            let m_vrf = hold(device, &m_new);
            let alpha = ShiftedExp::of(device, &m_acc, &m_vrf);
            drop(m_acc);
            let alpha: BatchStat<X, C, Sl, G> = BiasMask::finite_or(device, &alpha);
            let alpha: BatchStatVrf<X, C, Sl, G> = hold(device, &alpha);
            let values =
                view::tile::<m![KeyValue], 1, m![One, Cache64, 1 # KeyValue, H], _>(held.view(), 1);
            let (o_win, l_win) = GroupedQuery::weigh_decode(device, logits, m_vrf, values);
            drop((held, bias));
            let l_acc: BatchStat<X, C, Sl, G> = Pointwise::mul(device, (&l_acc, &alpha));
            let l_new: BatchStat<X, C, Sl, G> = Pointwise::add(device, (&l_acc, &l_win));
            let o_new: DmTensor<bf16, X, C, Sl, Pair<m![One, G # 8], m![H]>> =
                Pointwise::scale_add(device, &o_acc, &alpha, &o_win);
            let (o_acc, m_acc) = GroupedQuery::carried(device, &o_new, &m_new);
            (o_acc, m_acc, l_new)
        }

        /// Copies of a trip's results. Each trip fills the buffers the next one reads, so nothing is
        /// still read when written.
        #[inline]
        fn carried<X: M, C: M, Sl: M, O: M, S: M>(
            device: &mut Device,
            outputs: &DmTensor<bf16, X, C, Sl, O>,
            maxima: &DmTensor<f32, X, C, Sl, S>,
        ) -> (DmTensor<bf16, X, C, Sl, O>, DmTensor<f32, X, C, Sl, S>) {
            let outputs =
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Main) }, (), _>(
                    device,
                    outputs.view(),
                );
            let maxima = contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Main) }, (), _>(
                device,
                maxima.view(),
            );
            (outputs, maxima)
        }

        /// One row's attention of each of the rows of the first `pairs` pairs of passes, at least one,
        /// of eight rows each, over `windows` windows of positions: entry `window * PASSES + pass` of
        /// each table is a pass's rows in a window.
        #[inline]
        pub fn sdpa_batch<
            const PASSES: usize,
            X: M + 'static,
            KvH: AxisName,
            G: AxisName,
            H: AxisName,
            Q: AxisName,
            T: AxisName,
            O: AxisName,
        >(
            device: &mut Device,
            query: &HbmTensor<bf16, X, Pair<Symbol<Q>, m![Row8, KvH, G, H]>>,
            reads: &BatchReads<'_, X, T>,
            blocks: Pool<&Blocks<KvH, H, cache::Block, bf16, X>>,
            (pairs, windows): (usize, usize),
        ) -> HbmTensor<bf16, X, Pair<Symbol<O>, m![Row8, KvH, G, H]>> {
            type Cl = BatchCl;
            type Sl<KvH> = BatchSl<KvH>;
            type Merged<KvH> = m![KvH, Row8 % 4, 32];
            type First<KvH> = m![KvH, Row8 % 4, 1 # 32];
            type QueryDm<X, KvH, G, H, Q> = DmTensor<
                bf16,
                X,
                Cl,
                m![KvH, Row8 % 4, G # 8, H / 64],
                Pair<Symbol<Q>, m![One, H % 64]>,
            >;
            type QTrf<X, KvH, G, H> = BatchQuery<X, Cl, Sl<KvH>, G, H>;

            let q_dm: QueryDm<X, KvH, G, H, Q> = dma(device, query);
            let mut output = hbm::<bf16, X, Pair<Symbol<O>, m![Row8, KvH, G, H]>>();

            let load = |device: &mut Device, pass: usize| -> Loaded<X, Cl, Sl<KvH>, G, H> {
                // Both key and value heads read a row's bias.
                type BiasSl = m![2, Row8 % 4, Trip4Blocks / 4];
                let bias: BatchLogits<X, Cl, BiasSl, G> = reads.bias::<_, Cl, _, _>(device, pass);
                (reads.blocks(device, blocks, pass), view::relabel(bias))
            };
            let fill = |device: &mut Device, pass: usize| -> QTrf<X, KvH, G, H> {
                let query =
                    view::tile::<m![Q], 1, Pair<m![1 # Q], m![One, H % 64]>, _>(q_dm.view(), pass)
                        .unpad::<m![One, H % 64]>();
                GroupedQuery::batch_query(device, query)
            };
            // The first window, then each later one under the larger maximum of it and those before.
            let attend = |device: &mut Device,
                          pass: usize,
                          query: QTrf<X, KvH, G, H>,
                          first: Loaded<X, Cl, Sl<KvH>, G, H>|
             -> Partials<X, Cl, Sl<KvH>, G, H> {
                let raw = GroupedQuery::scores(device, &query, &first.0);
                let logits = GroupedQuery::scaled::<_, _, _, _, H>(device, raw, &first.1);
                let mut partials = GroupedQuery::attend_first(device, logits, first.0);
                for window in 1..windows {
                    let loaded = load(device, window * PASSES + pass);
                    partials = GroupedQuery::attend_next(device, &query, loaded, partials);
                }
                partials
            };
            let mut merge =
                |device: &mut Device,
                 pass: usize,
                 (o_acc, m_acc, l_acc): Partials<X, Cl, Sl<KvH>, G, H>| {
                    let tile = KeyedHeads::merge_blocks::<Trip4Blocks, _, _, _, Merged<KvH>, _, _>(
                        device, o_acc, m_acc, l_acc,
                    );
                    let first = view::relabel::<
                        DmTensorView<_, X, Cl, First<KvH>, m![One, G # 8, H]>,
                        _,
                    >(tile.view());
                    put(
                        device,
                        first,
                        view::tile::<m![O], 1, Pair<m![1 #{!} O], m![Row8, KvH, G, H]>, _>(
                            output.view_mut(),
                            pass,
                        ),
                    );
                };
            // Each pass's blocks load two passes ahead, behind the values of the pass before.
            let mut even = load(device, 0);
            let mut odd = load(device, 1);
            for pair in 0..pairs - 1 {
                let (first, second) = (2 * pair, 2 * pair + 1);
                let query = fill(device, first);
                let partials = attend(device, first, query, even);
                even = load(device, first + 2);
                let query = fill(device, second);
                merge(device, first, partials);
                let partials = attend(device, second, query, odd);
                odd = load(device, second + 2);
                merge(device, second, partials);
            }
            let last = 2 * (pairs - 1);
            let query = fill(device, last);
            let partials = attend(device, last, query, even);
            let query = fill(device, last + 1);
            merge(device, last, partials);
            let partials = attend(device, last + 1, query, odd);
            merge(device, last + 1, partials);
            output
        }

        /// A window's keys, then its values, on every slice that scores them.
        #[inline]
        fn pf_route<X: M + 'static, KvH: AxisName, H: AxisName>(
            device: &mut Device,
            raw: PfKvGatherDm<X, KvH, H>,
        ) -> PfKeysValues<X, KvH, H> {
            type KvPkt<H> = Packets<m![Cache64, H / 16], m![H % 16]>;
            let cfg = const {
                switch_config::<
                    m![KvH, QPack4, BlockIndex / 4, 1 # 4],
                    m![Cache64, H / 16],
                    PfOnlineSl<KvH>,
                    m![Cache64, H / 16],
                >()
            };
            let kv_flat = view::relabel::<
                DmTensorView<
                    _,
                    X,
                    m![Cluster2],
                    m![KvH, QPack4, BlockIndex / 4, 1 # 4],
                    m![Cache64, KeyValue, H],
                >,
                _,
            >(raw.view());
            [0, 1].map(|part| {
                let part = view::tile::<m![KeyValue], 1, m![Cache64, 1 # KeyValue, H], _>(
                    kv_flat.clone(),
                    part,
                );
                contramap::<PfKvB<X, KvH, H>, { Transport::Switch(Tu::Sub) }, KvPkt<H>, _>(
                    device,
                    (part, cfg),
                )
            })
        }

        #[inline]
        fn pf_score<X: M + 'static, KvH: AxisName, G: AxisName, H: AxisName>(
            device: &mut Device,
            q_trf: &PfQTrf<X, KvH, G, H>,
            keys: &PfKvB<X, KvH, H>,
            bias: Option<&PfLogitsDm<X, KvH, G>>,
        ) -> PfLogitsDm<X, KvH, G> {
            let raw: PfLogitsDm<X, KvH, G> = product(device, (q_trf, keys));
            let scaled: PfLogitsDm<X, KvH, G> =
                Pointwise::mul(device, (&raw, GroupedQuery::root::<H>()));
            drop(raw);
            match bias {
                Some(bias) => BiasMask::mask_bias(device, &scaled, bias),
                None => scaled,
            }
        }

        #[inline]
        fn weigh_prefill<X: M + 'static, KvH: AxisName, G: AxisName, H: AxisName>(
            device: &mut Device,
            logits: PfLogitsDm<X, KvH, G>,
            m_vrf: PfStatVrf<X, KvH, G>,
            v_b: &PfKvB<X, KvH, H>,
        ) -> (PfOutAccDm<X, KvH, G, H>, PfStatDm<X, KvH, G>) {
            let w_raw = ShiftedExp::of(device, &logits, &m_vrf);
            drop((logits, m_vrf));
            let w_f: PfLogitsDm<X, KvH, G> = BiasMask::finite_or(device, &w_raw);
            drop(w_raw);
            let l_win =
                AxisSum::within::<{ ReduceOp::Sum }, Cache64, _, _, _, _, _, _>(device, w_f.view());
            let w_b: DmTensor<
                bf16,
                X,
                m![Cluster2],
                PfOnlineSl<KvH>,
                Pair<m![G, QRow8], m![Cache64]>,
            > = Pointwise::cast::<_, bf16, _, _, _, _>(device, &w_f);
            drop(w_f);
            let w_b2: DmTensor<
                bf16,
                X,
                m![Cluster2],
                PfOnlineSl<KvH>,
                m![G / 3, G % 3, QRow8, Cache64],
            > = view::relabel(w_b);
            let w_trf: TrfTensor<
                bf16,
                X,
                m![Cluster2],
                PfOnlineSl<KvH>,
                m![QRow8],
                Pair<m![G / 3, G % 3], m![Cache64]>,
            > = hold(device, &w_b2);
            drop(w_b2);
            let pv = KeyedHeads::pv_columns::<
                _,
                _,
                _,
                m![QRow8],
                m![G / 3],
                m![G % 3],
                m![Cache64],
                m![H],
                _,
                _,
            >(device, &w_trf, v_b.view());
            (pv, l_win)
        }

        #[inline]
        fn first_step<X: M + 'static, KvH: AxisName, G: AxisName, H: AxisName>(
            device: &mut Device,
            q_trf: &PfQTrf<X, KvH, G, H>,
            [keys, values]: &PfKeysValues<X, KvH, H>,
            bias: Option<&PfLogitsDm<X, KvH, G>>,
        ) -> PfAcc<X, KvH, G, H> {
            let logits = GroupedQuery::pf_score(device, q_trf, keys, bias);
            let m_acc = AxisSum::within::<{ ReduceOp::Max }, Cache64, _, _, _, _, _, _>(
                device,
                logits.view(),
            );
            let m_vrf: PfStatVrf<X, KvH, G> = hold(device, &m_acc);
            let (o_acc, l_acc) = GroupedQuery::weigh_prefill(device, logits, m_vrf, values);
            (o_acc, m_acc, l_acc)
        }

        #[inline]
        fn next_step<X: M + 'static, KvH: AxisName, G: AxisName, H: AxisName>(
            device: &mut Device,
            q_trf: &PfQTrf<X, KvH, G, H>,
            [keys, values]: &PfKeysValues<X, KvH, H>,
            bias: Option<&PfLogitsDm<X, KvH, G>>,
            (o_acc, m_acc, l_acc): PfAcc<X, KvH, G, H>,
        ) -> PfAcc<X, KvH, G, H> {
            let logits = GroupedQuery::pf_score(device, q_trf, keys, bias);
            let m_win = AxisSum::within::<{ ReduceOp::Max }, Cache64, _, _, _, _, _, _>(
                device,
                logits.view(),
            );
            let m_new: PfStatDm<X, KvH, G> =
                AxisSum::pairwise::<{ ReduceOp::Max }, _, _, _, _>(device, &m_acc, &m_win);
            drop(m_win);
            let m_vrf: PfStatVrf<X, KvH, G> = hold(device, &m_new);
            let alpha_raw = ShiftedExp::of(device, &m_acc, &m_vrf);
            drop(m_acc);
            let alpha: PfStatDm<X, KvH, G> = BiasMask::finite_or(device, &alpha_raw);
            drop(alpha_raw);
            let alpha_vrf: PfStatVrf<X, KvH, G> = hold(device, &alpha);
            drop(alpha);
            let (pv, l_win) = GroupedQuery::weigh_prefill(device, logits, m_vrf, values);
            let l_sc: PfStatDm<X, KvH, G> = Pointwise::mul(device, (&l_acc, &alpha_vrf));
            drop(l_acc);
            let l_next: PfStatDm<X, KvH, G> = Pointwise::add(device, (&l_sc, &l_win));
            drop((l_sc, l_win));
            let o_next: PfOutAccDm<X, KvH, G, H> =
                Pointwise::scale_add(device, &o_acc, &alpha_vrf, &pv);
            drop((o_acc, alpha_vrf, pv));
            (o_next, m_new, l_next)
        }

        #[inline]
        fn pf_gather<X: M + 'static, KvH: AxisName, G: AxisName, H: AxisName>(
            device: &mut Device,
            (o_acc, m_acc, l_acc): PfAcc<X, KvH, G, H>,
        ) -> PfMerging<X, KvH, G, H> {
            let outputs = dma(device, &o_acc);
            drop(o_acc);
            let stats = [m_acc, l_acc]
                .map(|stat| contramap::<_, { Transport::Switch(Tu::Main) }, (), _>(device, &stat));
            (outputs, stats)
        }

        #[inline]
        fn pf_merge<X: M + 'static, KvH: AxisName, G: AxisName, H: AxisName>(
            device: &mut Device,
            (outputs, [maxima, sums]): PfMerging<X, KvH, G, H>,
        ) -> PfTile<X, KvH, G, H> {
            let o_rows: DmTensor<bf16, X, m![Cluster2], PfMergeSl<KvH>, Pair<m![G, QRow8], m![H]>> =
                view::relabel(outputs);
            let o_sum = KeyedHeads::merge_blocks::<BlockIndex, _, _, _, PfMergeAgreed<KvH>, _, _>(
                device, o_rows, maxima, sums,
            );
            let o_b: DmTensor<bf16, X, m![Cluster2], PfMergeAgreed<KvH>, m![G, QRow8, H]> =
                view::relabel(o_sum);
            dma(device, &o_b)
        }

        /// `bias` for every query of a key and value head.
        #[inline]
        fn spread_bias<X: M + 'static, KvH: AxisName, G: AxisName>(
            device: &mut Device,
            bias: &PfBiasDm<X, KvH>,
        ) -> PfLogitsDm<X, KvH, G> {
            let copies: DmTensor<f32, X, m![Cluster2], PfOnlineSl<KvH>, m![6, QRow8, Cache64]> =
                dma(device, bias);
            view::relabel(copies)
        }

        #[inline]
        pub fn load_consts<X: M + 'static, KvH: AxisName, G: AxisName>(
            device: &mut Device,
            bias: &Pf256BiasHbm<X>,
        ) -> Prefill256Consts<X, KvH, G> {
            let b_load: PfBiasLoad<X> = dma(
                device,
                view::tile::<m![Pf256Tiles], 1, Pair<m![1 # Pf256Tiles], BiasTile>, _>(
                    bias.view(),
                    2,
                ),
            );
            let bias = view::relabel(b_load);
            Prefill256Consts {
                bias: GroupedQuery::spread_bias(device, &bias),
            }
        }

        /// 256-row prefill attention over the first `windows` of `table`, overlapping `out_weights`
        /// behind the first one.
        #[inline]
        pub fn prefill_256<KvH: AxisName, G: AxisName, H: AxisName>(
            device: &mut Device,
            query: &Pf256QueryHbm<Chips, KvH, G, H>,
            (table, bias, tiles, windows): (
                &SpansHbm<Chips>,
                &Pf256BiasHbm<Chips>,
                &Pf256TilesHbm<Chips>,
                usize,
            ),
            consts: &Prefill256Consts<Chips, KvH, G>,
            blocks: Pool<&Blocks<KvH, H, cache::Block, bf16, Chips>>,
            output: &Weights<Output, Chips>,
        ) -> (Pf256QueryHbm<Chips, KvH, G, H>, OutWeights) {
            let q_raw: PfQRaw<Chips, KvH, G, H> = dma(device, query);
            let raw = GroupedQuery::windowed(device, blocks, table, 0);
            let q_trf: PfQTrf<Chips, KvH, G, H> = hold(device, &q_raw);
            drop(q_raw);
            let out_w = PairedRows::load_out(device, output);
            let window = GroupedQuery::pf_route(device, raw);
            let mut acc = GroupedQuery::first_step(device, &q_trf, &window, Some(&consts.bias));
            drop(window);
            for at in 1..windows {
                let window = GroupedQuery::windowed(device, blocks, table, at);
                let tile = view::alias_tile::<m![Spans, Two], 1, m![1], m![One], _, _, _>(
                    tiles,
                    at * Two::SIZE,
                );
                let bias = flat_map::<PfBiasLoad<Chips>, Keyed<m![Pf256Tiles], BiasTile>, _>(
                    device,
                    (bias, &*tile),
                );
                let bias: PfBiasDm<Chips, KvH> = view::relabel(bias);
                let bias = GroupedQuery::spread_bias(device, &bias);
                let window = GroupedQuery::pf_route(device, window);
                let (outputs, maxima, sums) =
                    GroupedQuery::next_step(device, &q_trf, &window, Some(&bias), acc);
                let (outputs, maxima) = GroupedQuery::carried(device, &outputs, &maxima);
                acc = (outputs, maxima, sums);
            }
            drop(q_trf);
            let merging = GroupedQuery::pf_gather(device, acc);
            let tile = GroupedQuery::pf_merge(device, merging);
            (dma(device, &tile), out_w)
        }

        const fn counted<const N: usize>() -> [usize; N] {
            let mut at = [0; N];
            let mut next = 0;
            while next < N {
                at[next] = next;
                next += 1;
            }
            at
        }
    }
}

pub mod recurrent {
    //! A gated recurrence over a matrix state: `[Rep, Dv, Dk]` for each key head, which a row reads by
    //! its query and moves toward its value along its key.
    //!
    //! - One token of one request ([`token`]), of up to sixteen ([`lot`]) or of up to 128 ([`many`]).
    //! - The consecutive tokens of one request: up to 32, 256 or 1024 of them ([`prefill`]).
    //!
    //! All run over the leaves: a row's gate and decay ([`DecayRates::beta_decay()`]), one token's read
    //! and update ([`StateBlock::state_dot`], [`OuterProduct::add`]), a block of tokens (`state_read`,
    //! [`StateBlock::state_write`]) and its gated output ([`GatedDelta::gated_norm`]).

    use crate::primitives::order::Lanes as _;
    use crate::primitives::stage::Stash;
    use crate::tensor::prelude::*;
    use crate::tensor::scalar::Float;
    use crate::tensor::view;

    pub use self::beta_decay::DecayRates;
    pub use self::block::{ByColumns, Reads, StateBlock, Writes};
    pub(crate) use self::block::{ByRows, Repeated};
    pub use self::outer::OuterProduct;
    pub(crate) use self::wy::BlockSolve;

    use super::arithmetic::{Op, Pointwise};
    use crate::primitives::order::Packets;
    use crate::primitives::{Map, map};
    use crate::tensor::layout::Flat;

    /// What a recurrence returns, normalized and gated.
    pub struct GatedDelta;

    impl GatedDelta {
        /// `u * inverse * gain * gate(z)` in FP32, rounded once: a root-mean-square norm whose inverse
        /// magnitudes and gain lie in registers, times `silu(z)` or, without `SILU`, `sigmoid(z)`.
        pub fn gated_norm<
            const SILU: bool,
            U: Float,
            Z: Float,
            Out: Float,
            X: M,
            C: M,
            S: M,
            E: Cells,
            N: M,
            G: M,
        >(
            device: &mut Device,
            u: &DmTensor<U, X, C, S, E>,
            z: &DmTensor<Z, X, C, S, E>,
            inverse: &VrfTensor<f32, X, C, S, N>,
            gain: &VrfTensor<f32, X, C, S, G>,
        ) -> DmTensor<Out, X, C, S, E> {
            const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
            type Eights<E> = Packets<m![{ E } / 8], m![{ E } % 8]>;
            let normed = map(
                device,
                Map::<DmTensor<f32, X, C, S, E>, Eights<E>>::on(|x| {
                    x.fours().mul(inverse).mul1(gain).eights()
                }),
                u.view(),
            );
            type Gate<X, C, S, E> = Map<DmTensor<f32, X, C, S, m![{ Symbol<Flat<E>> }]>>;
            let z = view::flatten(z.view());
            let gate = if const { SILU } {
                let silu = Gate::<X, C, S, E>::on(|x| x.stash().sigmoid().mul(Stash));
                map(&mut *device, silu, z)
            } else {
                map(&mut *device, Gate::<X, C, S, E>::on(|x| x.sigmoid()), z)
            };
            let gate: DmTensor<f32, X, C, S, E> = view::unflatten(gate);
            Pointwise::streamed::<{ Op::Multiply }, false, _, _, _, _, _, _>(device, &normed, &gate)
        }
    }

    pub mod beta_decay {
        //! The gate and the decay of a recurrence.

        use crate::primitives::order::Lanes as _;
        use crate::primitives::zip_with::least;
        use crate::tensor::prelude::*;
        use crate::tensor::scalar::Float;

        use crate::primitives::hardware::engine::VRF;
        use crate::primitives::order::Packets;
        use crate::primitives::zip_with::Interleave;
        use crate::primitives::{Map, ZipWith, map, zip_with};

        /// Above this a softplus is its argument in FP32.
        const THRESHOLD: f32 = 20.0;

        type Eights<E> = Packets<m![{ E } / 8], m![{ E } % 8]>;
        type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

        /// The write strength and decay of a row.
        pub struct DecayRates;

        impl DecayRates {
            /// `sigmoid(b)` and the decay `exp(scale * softplus(a + bias))`, computed in FP32. The bias and
            /// the negative scale lie in registers. Without `EXP` the decay stays the logarithm.
            pub fn beta_decay<
                const EXP: bool,
                In: Float,
                B: Float,
                D: Float,
                X: M,
                C: M,
                S: M,
                E: M,
                Y: M,
                Z: M,
            >(
                device: &mut Device,
                a: &Dm<In, X, C, S, E>,
                b: &Dm<In, X, C, S, E>,
                bias: &VrfTensor<f32, X, C, S, Y>,
                scale: &VrfTensor<f32, X, C, S, Z>,
            ) -> (Dm<B, X, C, S, E>, Dm<D, X, C, S, E>) {
                const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
                let beta = map(
                    device,
                    Map::<Dm<B, X, C, S, E>, Eights<E>>::on(|x| x.fours().sigmoid().eights()),
                    b.view(),
                );
                let bounded = map(
                    device,
                    Map::<Dm<f32, X, C, S, E>, Eights<E>>::on(|x| {
                        x.fours().add(bias).eights().min(THRESHOLD)
                    }),
                    a.view(),
                );
                let grown = map(
                    device,
                    Map::<Dm<f32, X, C, S, E>, Eights<E>>::on(|x| {
                        x.fours().exp().add(1.0_f32).eights()
                    }),
                    bounded.view(),
                );
                // The scale is negative, so the lesser is of the larger: the argument itself where above
                // 20.
                let log: Dm<f32, X, C, S, E> =
                    if const { (E::SIZE + Y::SIZE + Z::SIZE) * 4 <= VRF - 1024 } {
                        let linear = map(
                            device,
                            Map::<VrfTensor<f32, X, C, S, E>, Eights<E>, { Tu::Sub }>::on(|x| {
                                x.fours().add(bias).mul(scale).eights()
                            }),
                            a.view(),
                        );
                        if const { !EXP } {
                            let log = map(
                                device,
                                Map::<Dm<D, X, C, S, E>, Eights<E>>::on(|x| {
                                    x.fours().ln().mul(scale).eights().min(&linear)
                                }),
                                grown.view(),
                            );
                            return (beta, log);
                        }
                        map(
                            device,
                            Map::<Dm<f32, X, C, S, E>, Eights<E>>::on(|x| {
                                x.fours().ln().mul(scale).eights().min(&linear)
                            }),
                            grown.view(),
                        )
                    } else {
                        let linear = map(
                            device,
                            Map::<Dm<f32, X, C, S, E>, Eights<E>>::on(|x| {
                                x.fours().add(bias).mul(scale).eights()
                            }),
                            a.view(),
                        );
                        let scaled = map(
                            device,
                            Map::<Dm<f32, X, C, S, E>, Eights<E>>::on(|x| {
                                x.fours().ln().mul(scale).eights()
                            }),
                            grown.view(),
                        );
                        zip_with(
                            device,
                            ZipWith::<Dm<f32, X, C, S, E>, Interleave<m![{ E } / 8]>>::eights(
                                |pair| least(pair),
                            ),
                            (scaled.view(), linear.view()),
                        )
                    };
                let decay = map(
                    device,
                    Map::<Dm<D, X, C, S, E>, Eights<E>>::on(|x| {
                        if const { EXP } {
                            x.fours().exp().eights()
                        } else {
                            x.fours().eights()
                        }
                    }),
                    log.view(),
                );
                (beta, decay)
            }
        }
    }

    pub mod block {
        //! Products over a block of tokens: a recurrence's state read by every token's query and written by
        //! their keys, each a command, and the products of the block's own matrices.

        use crate::primitives::contract::LaneMode;
        use crate::primitives::contramap::SwitchConfig;
        use crate::primitives::order::Lanes as _;
        use crate::tensor::scalar::Bf16In;
        use crate::tensor::scalar::Float;
        use crate::tensor::scalar::Readable;
        use core::marker::PhantomData;

        use crate::tensor::prelude::*;

        use crate::primitives::contract::Nest;
        use crate::primitives::hardware::ve::Sink;
        use crate::primitives::order::{Packets, Routed, Turned};
        use crate::primitives::{Contract, Map, Transport, contract, contramap, map};

        /// Products of BF16 packets `Fetch` with registers that hold more rows of the other operand than
        /// one: `Time` packets of `Packet`, 32 values at most, may repeat a fetched one. The products of a
        /// packet sum to `Sum`, those of `Time` to `Groups`, and the lanes leave as `Rows` packets of
        /// `Lane`.
        pub(crate) type Repeated<
            FetchTime,
            Fetch,
            Time,
            Packet,
            Sum,
            Groups,
            Rows,
            Lane,
            Kept = Lane,
        > = Nest<
            Packets<
                m![{ FetchTime }, { Fetch } / 16],
                m![{ Fetch } % 16],
                m![{ Fetch } % 16],
                FetchTime,
                Fetch,
            >,
            Packets<Time, Packet>,
            Packets<Groups, Sum>,
            Packets<Rows, Lane, Kept>,
        >;

        /// As [`Repeated`], of packets that the switch brings, once each.
        pub(crate) type Brought<
            FetchTime,
            Fetch,
            Time,
            Packet,
            Sum,
            Groups,
            Rows,
            Lane,
            Kept = Lane,
        > = Nest<
            Routed<
                Time,
                Packets<
                    m![{ Time }, { Packet } / 16],
                    m![{ Packet } % 16],
                    m![{ Packet } % 16],
                    FetchTime,
                    Fetch,
                >,
            >,
            Packets<Time, Packet>,
            Packets<Groups, Sum>,
            Packets<Rows, Lane, Kept>,
        >;

        /// Eight rows in registers, `Lane`, by the rows of the other operand: a slice's own `Rows` and
        /// those that the switch brings from its `Moved` neighbours, `N` values each.
        pub(crate) type ByRows<Batch, Rows, Moved, N, Lane> = Brought<
            m![{ Batch }, { Rows }],
            N,
            m![{ Batch }, { Rows }, { Moved }],
            N,
            N,
            Batch,
            m![{ Batch }, { Lane }, { N } / 8],
            m![{ N } % 8],
        >;

        /// A slice's eight `Rows` by the columns in registers, over `U`.
        pub type ByColumns<Batch, Rows, U, Lane, Kept = Rows> = Repeated<
            m![{ Batch }, { U } / 4],
            m![{ Rows }, { U } % 4],
            m![{ Batch }, { U } / 4],
            m![{ Rows }, { U } % 4],
            Rows,
            Batch,
            m![{ Batch }, { Lane }],
            Rows,
            Kept,
        >;

        /// The digits by which `state_read` walks a state of `V` value columns by `K` keys, for tokens `T`:
        ///
        /// - `Near` are the rows of eight columns a slice holds: value heads, or a digit of `V`.
        /// - `Far` is the digit of `K` past 64 that a query's slice holds in time.
        /// - `Moved` are the digits of the slices whose queries the switch brings: the rest of `K / 32`,
        ///   and the tokens `T / 8`.
        pub struct Reads<V, K, T, Kind, Near, Far, Moved>(
            PhantomData<fn() -> (V, K, T, Kind, Near, Far, Moved)>,
        );

        impl<V, K, T, Kind, Near, Far, Moved> Default for Reads<V, K, T, Kind, Near, Far, Moved> {
            fn default() -> Self {
                Self(PhantomData)
            }
        }

        /// As [`Reads`], the digits of [`StateBlock::state_write`]: `Far` are those of `K / 8` that a key's
        /// slice holds in time, and `Moved` those that the switch brings with the tokens' `T / 4 % 2`.
        pub struct Writes<V, K, T, Near, Far, Moved>(
            PhantomData<fn() -> (V, K, T, Near, Far, Moved)>,
        );

        impl<V, K, T, Near, Far, Moved> Default for Writes<V, K, T, Near, Far, Moved> {
            fn default() -> Self {
                Self(PhantomData)
            }
        }

        /// A state read and written by a block of rows.
        pub struct StateBlock;

        impl StateBlock {
            /// `state[W, J, V, K] * key[W, K]` summed over the part `K` of a key that a slice holds, in
            /// FP32.
            pub fn state_dot<X: M, C: M, S: M, W: M, J: M, V: M, K: M>(
                device: &mut Device,
                state: &DmTensor<bf16, X, C, S, m![{ W }, { J }, { V }, { K }]>,
                key: &TrfTensor<bf16, X, C, S, m![1], m![{ W }, { K }]>,
            ) -> DmTensor<f32, X, C, S, m![{ W }, { J }, { V }]> {
                const { assert!(K::SIZE.is_multiple_of(32) && V::SIZE.is_multiple_of(2)) };
                type ByValue<W, J, V, K> = Repeated<
                    m![{ W }, { J }, { V }, { K } / 16],
                    m![{ K } % 16],
                    m![{ W }, { J }, { V }, { K } / 32],
                    m![{ K } % 32],
                    m![1],
                    m![{ W }, { J }, { V }],
                    m![{ W }, { J }, { V }],
                    m![1 # 8],
                    Turned<m![{ W }, { J }, { V } / 2], m![{ V } % 2]>,
                >;
                contract(
                    device,
                    Contract::<
                        DmTensor<f32, X, C, S, m![{ W }, { J }, { V }]>,
                        { Transport::Direct(Tu::Main) },
                        ByValue<W, J, V, K>,
                    >::then(LaneMode::Interleaved, |sums| sums.plain()),
                    (state.view(), key, ()),
                )
            }

            /// `bias + query * state` for every token of a block, `bias - query * state` with `LESS`.
            ///
            /// The parts of the queries, the biases and the reads that a block's views select.
            pub(crate) fn state_read<
                const LESS: bool,
                D,
                Out: Float,
                X: M,
                C: M,
                Lead: M,
                Values: M,
                V: AxisName,
                K: AxisName,
                T: AxisName,
                Kind: M,
                Near: M,
                Far: M,
                Moved: M,
                StateE: M,
                QueryS: M,
                QueryE: M,
                BiasE: M,
                Elem: M,
                Place,
                Stored,
            >(
                device: &mut Device,
                _: Reads<V, K, T, Kind, Near, Far, Moved>,
                state: DmTensorView<'_, f32, X, C, m![{ Lead }, { Values }, K / 8 % 4], StateE>,
                queries: DmTensorView<'_, bf16, X, C, QueryS, QueryE>,
                bias: DmTensorView<'_, D, X, C, m![{ Lead }, { Values }, T / 8], BiasE>,
                place: Place,
            ) -> Stored
            where
                D: Readable,
                Place: Sink<Out, X, C, m![{ Lead }, { Values }, T / 8], Elem, Output = Stored>,
            {
                const {
                    assert!(V::SIZE.is_multiple_of(8) && K::SIZE.is_multiple_of(64));
                    assert!(
                        Moved::SIZE == Values::SIZE,
                        "every slice of a value's group brings other queries"
                    );
                }
                type Rows<Kind, Near, V> = m![{ Kind }, { Near }, V % 8];
                type Steps<Kind, Near, Far, K> = m![{ Kind }, { Near }, { Far }, K / 4 % 2];
                type OfState<Near, V, K> =
                    Packets<m![V % 8, { Near }, K / 64], m![K / 32 % 2, K % 8]>;
                type Sums<V, K, T, Kind, Near, Far, Moved> = Brought<
                    Steps<Kind, Near, Far, K>,
                    m![T % 8, K % 4],
                    m![{ Steps<Kind, Near, Far, K> }, { Moved }],
                    m![T % 8, K % 4],
                    m![T % 8],
                    m![{ Kind }, { Near }, T / 8],
                    m![{ Kind }, { Near }, T / 8, V % 8],
                    m![T % 8],
                >;
                let bias = contramap::<
                    VrfTensor<f32, X, C, _, m![{ Rows<Kind, Near, V> }, T % 8]>,
                    { Transport::Direct(Tu::Sub) },
                    Packets<Rows<Kind, Near, V>, m![T % 8]>,
                    _,
                >(device, bias);
                let state = contramap::<
                    TrfTensor<bf16, X, C, _, m![V % 8], m![{ Near }, K / 64, K / 32 % 2, K % 8]>,
                    { Transport::Direct(Tu::Sub) },
                    OfState<Near, V, K>,
                    _,
                >(device, state);
                contract(
                    device,
                    Contract::<
                        DmTensor<Out, X, C, m![{ Lead }, { Values }, T / 8], Elem>,
                        { Transport::Switch(Tu::Main) },
                        Sums<V, K, T, Kind, Near, Far, Moved>,
                    >::then(LaneMode::Sequential, |sums| {
                        let sums = sums
                            .reduce_slices::<{ ReduceOp::Sum }, _, Rows<Kind, Near, V>>()
                            .plain()
                            .fours();
                        if const { LESS } {
                            sums.rsub(&bias).eights()
                        } else {
                            sums.add(&bias).eights()
                        }
                    }),
                    (
                        (
                            queries,
                            SwitchConfig::Broadcast1 {
                                slice1: Values::SIZE,
                                slice0: 4,
                            },
                        ),
                        &state,
                        place,
                    ),
                )
            }

            /// `state * decay + key * residual`, summed over a block's tokens.
            ///
            /// The decays in registers, and the parts of the keys and the residuals that a block's views
            /// select.
            pub fn state_write<
                D,
                X: M,
                C: M,
                Lead: M,
                Values: M,
                V: AxisName,
                K: AxisName,
                T: AxisName,
                Near: M,
                Far: M,
                Moved: M,
                Rows: M,
                KeyS: M,
                KeyE: M,
                RowE: M,
                Y: M,
            >(
                device: &mut Device,
                _: Writes<V, K, T, Near, Far, Moved>,
                state: DmTensorView<
                    '_,
                    f32,
                    X,
                    C,
                    m![{ Lead }, { Values }, K / 8 % 4],
                    m![{ Rows }, K % 8],
                >,
                decay: &VrfTensor<f32, X, C, m![{ Lead }, { Values }, K / 8 % 4], Y>,
                keys: DmTensorView<'_, bf16, X, C, KeyS, KeyE>,
                residuals: DmTensorView<'_, D, X, C, m![{ Lead }, { Values }, T / 8], RowE>,
            ) -> DmTensor<f32, X, C, m![{ Lead }, { Values }, K / 8 % 4], m![{ Rows }, K % 8]>
            where
                D: Bf16In,
            {
                const {
                    assert!(V::SIZE.is_multiple_of(8) && K::SIZE.is_multiple_of(64));
                    assert!(
                        Moved::SIZE * 2 == Values::SIZE,
                        "every slice of a value's group brings other keys"
                    );
                }
                type OfRows<Near, V, T> = Packets<
                    m![V % 8, { Near }],
                    m![T % 8 # 16],
                    m![T % 8],
                    m![V % 8, { Near }],
                    m![T % 8],
                >;
                type Sums<V, K, T, Near, Far, Moved> = Brought<
                    m![{ Near }, { Far }],
                    m![K % 8, T % 4],
                    m![{ Near }, { Far }, { Moved }, T / 4 % 2],
                    m![K % 8, T % 4],
                    m![K % 8],
                    m![{ Near }, { Far }, { Moved }],
                    m![{ Near }, { Far }, { Moved }, V % 8],
                    m![K % 8],
                >;
                let decayed = map(
                    device,
                    Map::<
                        VrfTensor<
                            f32,
                            X,
                            C,
                            m![{ Lead }, { Values }, K / 8 % 4],
                            m![{ Rows }, K % 8],
                        >,
                        Packets<Rows, m![K % 8]>,
                    >::on(|x| x.fours().mul(decay).eights()),
                    state,
                );
                let residuals = contramap::<
                    TrfTensor<bf16, X, C, _, m![V % 8], m![{ Near }, T % 8 # 16]>,
                    { Transport::Direct(Tu::Sub) },
                    OfRows<Near, V, T>,
                    _,
                >(device, residuals);
                contract(
                    device,
                    Contract::<
                        DmTensor<
                            f32,
                            X,
                            C,
                            m![{ Lead }, { Values }, K / 8 % 4],
                            m![{ Rows }, K % 8],
                        >,
                        { Transport::Switch(Tu::Main) },
                        Sums<V, K, T, Near, Far, Moved>,
                    >::then(LaneMode::Sequential, |sums| {
                        sums.reduce_slices::<{ ReduceOp::Sum }, _, Rows>()
                            .plain()
                            .fours()
                            .add(&decayed)
                            .eights()
                    }),
                    (
                        (
                            keys,
                            SwitchConfig::Broadcast1 {
                                slice1: Values::SIZE,
                                slice0: const { T::SIZE / 8 },
                            },
                        ),
                        &residuals,
                        (),
                    ),
                )
            }
        }
    }

    pub mod decode {
        //! One token of a request.

        use crate::tensor::hbm;
        use crate::tensor::layout::Cells;
        use crate::tensor::prelude::*;
        use crate::tensor::scalar::Float;
        use crate::tensor::view;

        use super::super::arithmetic::Pointwise;
        use super::super::axis::AxisSum;
        use super::super::causal::Causal;
        use super::super::moments::Moments;
        use super::map::{Cl, Dk, Dv, KeyRegs, Keys, StateSl, States, Tap, ValueRegs, Values};
        use super::{GatedDelta, OuterProduct, StateBlock};
        use crate::functional::normalization::EPSILON;
        use crate::primitives::contramap::moves::{dma, hold, put};
        use crate::primitives::{Transport, ZipWith, contramap, zip_with};

        axes![One = 1];

        /// A query's or a key's features and a value's, on their slices.
        type KeySl<K> = m![K % (K / 2) # 4, Dk / 64, 1 # 32];
        pub type KeyDm<X, K, E> = DmTensor<bf16, X, Cl<K>, KeySl<K>, E>;

        /// A value of each head on every slice of the states.
        pub(super) type Rates<X, K, R> = VrfTensor<f32, X, Cl<K>, StateSl<K>, m![One, R, 1 # 8]>;

        /// What one token brings to the states: unit query and key, its values, and how it moves them.
        pub(super) struct Token<X: M, K: AxisName, R: AxisName> {
            pub(super) query: Keys<X, K, One>,
            pub(super) key: Keys<X, K, One>,
            pub(super) value: Values<bf16, X, K, R, One, m![Dv % 4 # 8]>,
            pub(super) beta: Rates<X, K, R>,
            pub(super) decay: Rates<X, K, R>,
        }

        type HeadSl<K, R> = m![K % (K / 2) # 4, R # 64];

        /// Sums over a state's keys, whose halves two slices held.
        pub(super) type Summed<X, K, R, W, V> =
            DmTensor<f32, X, Cl<K>, m![K % (K / 2) # 4, Dv / 4, 1 # 2], m![W, R, { V }]>;

        /// The gain of the gated norm on every head.
        pub(super) type HeadGain<X, K, R> = VrfTensor<f32, X, Cl<K>, HeadSl<K, R>, m![Dv]>;

        /// One token through a recurrence.
        pub struct TokenStep;

        impl TokenStep {
            /// The gated sums of a filter's window under its taps.
            #[inline]
            pub(super) fn convolve<X: M + 'static, C: M + 'static, S: M + 'static, Chan: Cells>(
                device: &mut Device,
                window: &DmTensor<bf16, X, C, S, m![Tap, { Chan }]>,
                taps: &DmTensor<bf16, X, C, S, m![{ Chan } / 8, Tap, { Chan } % 8]>,
            ) -> DmTensor<bf16, X, C, S, Chan> {
                let taps: VrfTensor<f32, X, C, S, m![{ Chan } / 8, Tap, { Chan } % 8]> =
                    hold(device, taps);
                let sums = Causal::convolve_one::<Tap, _, _, _, Chan>(device, window, &taps);
                Pointwise::silu(device, &sums)
            }

            /// Sums over the keys of `part`, whose slices hold a half of them each.
            #[inline]
            fn both_halves<X, K, R, W, V>(
                device: &mut Device,
                part: DmTensor<f32, X, Cl<K>, StateSl<K>, m![W, R, Dv % 4]>,
            ) -> Summed<X, K, R, W, V>
            where
                X: M + 'static,
                K: AxisName,
                R: AxisName,
                W: AxisName,
                V: Cells,
            {
                let part: Values<f32, X, K, R, W, V> = if const { V::SIZE == 4 } {
                    view::relabel(part)
                } else {
                    dma(device, &part)
                };
                AxisSum::across::<{ ReduceOp::Sum }, Dk, _, _, _, _, _, _>(device, &part)
            }

            /// What the states hold under the keys: `S k`, on every slice.
            #[inline]
            pub(super) fn recall<X, K, R, W, V>(
                device: &mut Device,
                state: &States<bf16, X, K, R, W>,
                key: &Keys<X, K, W>,
            ) -> Values<f32, X, K, R, W, V>
            where
                X: M + 'static,
                K: AxisName,
                R: AxisName,
                W: AxisName,
                V: Cells,
            {
                let held: KeyRegs<X, K, W> = hold(device, key);
                let recalled =
                    StateBlock::state_dot::<_, _, _, m![W], m![R], m![Dv % 4], m![Dk % 64]>(
                        device, state, &held,
                    );
                let recalled = TokenStep::both_halves::<_, _, _, _, V>(device, recalled);
                dma(device, &recalled)
            }

            /// The states moved by what `recalled` misses, `S' = d S + k (b (v - d S k))^T`, then what the
            /// queries read of `S'`. `D` is the type the decayed states wait in.
            #[inline]
            pub(super) fn advance<D, X, K, R, W, V, G>(
                device: &mut Device,
                state: States<bf16, X, K, R, W>,
                recalled: Values<f32, X, K, R, W, V>,
                (query, key): (&Keys<X, K, W>, &Keys<X, K, W>),
                value: &Values<bf16, X, K, R, W, V>,
                (beta, decay): (
                    &VrfTensor<f32, X, Cl<K>, StateSl<K>, G>,
                    &VrfTensor<f32, X, Cl<K>, StateSl<K>, G>,
                ),
            ) -> (States<bf16, X, K, R, W>, Summed<X, K, R, W, V>)
            where
                D: Float,
                X: M + 'static,
                K: AxisName,
                R: AxisName,
                W: AxisName,
                V: Cells,
                G: M,
            {
                type Wide<X, K, R, W, V> = Values<f32, X, K, R, W, V>;
                let kept: Wide<X, K, R, W, V> = Pointwise::mul(device, (&recalled, decay));
                drop(recalled);
                let missed: Wide<X, K, R, W, V> = Pointwise::sub(device, (value, &kept));
                let moved: Wide<X, K, R, W, V> = Pointwise::mul(device, (&missed, beta));
                let moved: ValueRegs<X, K, R, W, V> = hold(device, &moved);
                let decayed = zip_with(
                    device,
                    ZipWith::<States<D, X, K, R, W>>::on(|x, by| x.mul(by)),
                    (state.view(), decay),
                );
                drop(state);
                let next: States<bf16, X, K, R, W> =
                    OuterProduct::add_loaded(device, &decayed, key, &moved);
                drop((decayed, moved));
                let held: KeyRegs<X, K, W> = hold(device, query);
                let read = StateBlock::state_dot::<_, _, _, m![W], m![R], m![Dv % 4], m![Dk % 64]>(
                    device, &next, &held,
                );
                (next, TokenStep::both_halves::<_, _, _, _, V>(device, read))
            }

            #[inline]
            pub(super) fn head_gain<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                gain: &DmTensor<bf16, X, Cl<K>, m![1 # 256], m![Dv]>,
            ) -> HeadGain<X, K, R> {
                let gain = Pointwise::cast::<_, f32, _, _, _, _>(device, gain);
                contramap::<HeadGain<X, K, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &gain)
            }

            /// The gated norm of what the token reads of the states.
            #[inline]
            pub(super) fn read_out<X: M + 'static, K: AxisName, R: AxisName, W: AxisName>(
                device: &mut Device,
                read: Summed<X, K, R, One, m![Dv % 4 # 8]>,
                (gate, gain): (&HbmTensor<bf16, X, m![W, K, R, Dv]>, &HeadGain<X, K, R>),
            ) -> HbmTensor<bf16, X, m![W, K, R, Dv]> {
                type HeadDm<D, X, K, R, E> = DmTensor<D, X, Cl<K>, HeadSl<K, R>, E>;
                let read = Pointwise::cast::<_, bf16, _, _, _, _>(device, &read);
                let read: HeadDm<bf16, X, K, R, m![Dv]> = dma(device, &read);
                let gate = view::tile::<m![W], 1, m![1 # W, K, R, Dv], _>(gate.view(), 0);
                let gate: HeadDm<bf16, X, K, R, m![Dv]> = dma(device, gate);
                let squares = Moments::square_one(device, &read);
                let inverse = Moments::inv_rms::<m![Dv], EPSILON, _, _, _, _>(device, &squares);
                let inverse: VrfTensor<f32, X, Cl<K>, HeadSl<K, R>, m![1 # 8]> =
                    hold(device, &inverse);
                let out: HeadDm<bf16, X, K, R, m![Dv]> =
                    GatedDelta::gated_norm::<true, _, _, _, _, _, _, _, _, _>(
                        device, &read, &gate, &inverse, gain,
                    );
                let mut rows = hbm::<bf16, X, m![W, K, R, Dv]>();
                put(
                    device,
                    out.view(),
                    view::tile::<m![W], 1, m![1 #{!} W, K, R, Dv], _>(rows.view_mut(), 0),
                );
                rows
            }

            /// A scalar on every slice of the states.
            #[inline]
            pub fn everywhere<X: M + 'static, K: AxisName>(
                device: &mut Device,
                scalar: &HbmTensor<f32, X, m![1 # 8]>,
            ) -> DmTensor<f32, X, Cl<K>, StateSl<K>, m![1 # 8]> {
                type Head<X, K> = DmTensor<f32, X, Cl<K>, m![K % (K / 2) # 4, 1 # 64], m![1 # 8]>;
                type Every<X, K> = DmTensor<f32, X, Cl<K>, StateSl<K>, m![1 # 8]>;
                let head: Head<X, K> = dma(device, scalar);
                contramap::<Every<X, K>, { Transport::Switch(Tu::Sub) }, (), _>(device, &head)
            }
        }
    }

    pub mod entry {
        //! Entry residual sum + centered RMS norm + FP8 quantization and GDN `ba` gate projection/exchange.

        use crate::tensor::layout::Cells;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::arithmetic::Pointwise;
        use super::super::ffn::few::{Chips, NormRows, Partial, Row};
        use super::super::ffn::tile::{Part, Parts, RowCodes, RowScales, RowTile};
        use super::super::ffn::{HalfH, Hidden};
        use super::super::quantized::RowsQuantized;
        use super::super::transpose::Transpose;
        use super::DecayRates;
        use super::proj::{BaSide, Blk2, Block256, Half2, P4, R8, Rg8, Rows128, VHead};
        use super::proj_1k::Gathered1k;
        use crate::functional::normalization::{EPSILON, rms_norm};
        use crate::primitives::contract::product;
        use crate::primitives::contramap::moves::{
            dma, fill, hold, load_first, put, store_first, switch_hold,
        };
        use crate::primitives::contramap::{AllGather, AllToAll, LocalFirst};
        use crate::primitives::{Transport, contramap};
        use crate::tensor::dm;
        use crate::tensor::scalar::F32;

        const ONE: usize = 1.0_f32.to_bits() as usize;

        axes![One = 1, OneRows = 64, OneTile = 8];

        type Dm<D, C, S, E> = DmTensor<D, Chips, C, S, E>;
        type OnChips<D, E> = HbmTensor<D, Chips, E>;
        type Vrf<C, S, E> = VrfTensor<f32, Chips, C, S, E>;
        type Trf<C, S, L, E> = TrfTensor<bf16, Chips, C, S, L, E>;
        type TileCl<R> = m![R / (R / 2)];
        type TileSl<R> = m![R % (R / 2), Hidden / ({ Symbol<Part<R>> })];
        type TileE<R> = m![Hidden % ({ Symbol<Part<R>> })];
        type BurstDm<R> =
            Dm<f8e4m3, TileCl<R>, m![R % (R / 2) / 16 # 4, Hidden / 80], m![R % 16, Hidden % 80]>;
        type PackDm<R> = Dm<f32, TileCl<R>, m![1 # 256], m![R % (R / 2)]>;
        pub type H512 = OnChips<bf16, m![Half2, Rows128, Hidden]>;
        pub type P4Res = OnChips<bf16, m![P4, Rows128, Hidden]>;
        type GatePair<C, G, R> = (GateDm<bf16, C, G, R>, GateDm<f32, C, G, R>);
        type ExchHbm<D, L> = OnChips<D, Pair<Symbol<Half2>, Pair<L, Symbol<VHead>>>>;

        /// The projections of each value head's decay and write strength.
        pub type BaCodes =
            Pair<Symbol<BaSide>, m![VHead % 8, Hidden / 640, VHead / 8, Hidden % 640]>;
        /// What a row adds to them and scales them by.
        pub type DecayCodes = Pair<Symbol<BaSide>, m![VHead # 32]>;
        pub type BaWtHbm = OnChips<bf16, BaCodes>;
        pub type DecayConstsHbm = OnChips<f32, DecayCodes>;
        pub type BaActDm<C, G, R> =
            Dm<bf16, C, Pair<G, m![Hidden / 640]>, Pair<R, m![Hidden % 640]>>;
        pub type GateDm<D, C, G, R> = Dm<D, C, Pair<G, m![1 # 8]>, Pair<R, Symbol<VHead>>>;
        pub type BaWtDm =
            Dm<bf16, m![2], m![4, VHead % 8, Hidden / 640], m![VHead / 8, Hidden % 640]>;
        pub type ParamDm = Dm<f32, m![2], m![32, 1 # 8], m![VHead # 32]>;
        pub type HalfRowsHbm<R> = OnChips<bf16, m![R, { HalfH }]>;
        pub type NormedTile<R> = Dm<bf16, TileCl<R>, TileSl<R>, TileE<R>>;
        pub type Ba512Dm = BaActDm<m![Half2], m![P4, Rg8], m![R8]>;

        /// The decay, then the write strength, of each value head of one row, a flit each.
        pub type OneRates = OnChips<f32, m![Half2, VHead, 1 # 8]>;

        /// Eight value heads and a part of a row's inputs on a slice; the sums mask no tile past the heads.
        type OneSl = m![OneTile, Hidden / 160];
        type OneHeads = m![OneTile, 1 # 32];
        type SideCl = m![BaSide = 2];
        type OneSide = Dm<f32, SideCl, OneHeads, m![Rg8, VHead % 8, 1 # 8]>;

        /// The weights of one row's rates, which stay on their slices: a cluster takes the decays and the
        /// other the write strengths.
        pub struct OneGate {
            weights: Dm<bf16, SideCl, OneSl, m![VHead % 8, Hidden % 160]>,
            consts: Dm<f32, m![2], OneHeads, m![BaSide = 2, VHead % 8]>,
        }

        pub type OneRow<R> = Dm<bf16, SideCl, OneSl, m![R, Hidden % 160]>;

        /// The decays and the write strengths, computed on both clusters and right on one of them.
        pub struct OneProjected {
            decay: OneSide,
            beta: OneSide,
        }

        impl OneGate {
            #[inline]
            pub fn load(device: &mut Device, ba: &BaWtHbm, consts: &DecayConstsHbm) -> Self {
                type Own = m![BaSide = 2 # BaSide];
                type Codes = Pair<Own, m![VHead % 8, Hidden / 640, VHead / 8, Hidden % 640]>;
                type Weights<'a> = DmTensorViewMut<
                    'a,
                    bf16,
                    Chips,
                    SideCl,
                    m![VHead / 8 #{!} OneTile, Hidden / 160],
                    m![VHead % 8, Hidden % 160],
                >;
                type Consts<'a> = DmTensorViewMut<
                    'a,
                    f32,
                    Chips,
                    m![2],
                    m![VHead / 8 #{!} OneTile, 1 # 32],
                    m![BaSide = 2, VHead % 8],
                >;
                let mut gate = Self {
                    weights: dm(),
                    consts: dm(),
                };
                let place: Weights = view::relabel(
                    gate.weights
                        .view_mut()
                        .slice_tile::<m![OneTile], 3, m![OneTile = 3 #{!} OneTile, Hidden / 160]>(
                            0,
                        ),
                );
                fill(
                    device,
                    view::tile::<Symbol<BaSide>, 2, Codes, _>(ba.view(), 0),
                    place,
                );
                let place: Consts = view::relabel(
                    gate.consts
                        .view_mut()
                        .slice_tile::<m![OneTile], 3, m![OneTile = 3 #{!} OneTile, 1 # 32]>(0),
                );
                fill(
                    device,
                    view::tile::<Symbol<BaSide>, 2, Pair<Own, m![VHead # 32]>, _>(consts.view(), 0),
                    place,
                );
                gate
            }

            /// The first row of `normed` where [`Self::project`] reads it.
            #[inline]
            pub fn row<R: AxisName>(device: &mut Device, normed: &Row<R>) -> OneRow<R> {
                type Copied<R> = Dm<bf16, m![2], m![8, Hidden / 160], m![R, Hidden % 160]>;
                let rows: Copied<R> = load_first::<_, _, _, _, _, m![R]>(device, normed.view(), 1);
                view::relabel(rows)
            }

            /// Moves nothing between slices but the sums.
            #[inline]
            pub fn project<R: AxisName>(
                self,
                device: &mut Device,
                rows: OneRow<R>,
            ) -> OneProjected {
                type Held<R> = Trf<SideCl, OneSl, m![R], Pair<m![1], m![Hidden % 160]>>;
                type Sums<R> = Dm<f32, SideCl, OneHeads, m![R, VHead % 8]>;
                type Side = m![1 # 2, VHead % 8];
                const { assert!(R::SIZE == Rg8::SIZE) };
                let rows: Held<R> = hold(device, &rows);
                let sums: Sums<R> = product(device, (&rows, &self.weights));
                let side = |device: &mut Device, at: usize| -> Vrf<SideCl, OneHeads, Side> {
                    let consts = view::tile::<m![BaSide = 2], 1, Side, _>(self.consts.view(), at);
                    let consts =
                        view::relabel::<DmTensorView<_, Chips, SideCl, OneHeads, Side>, _>(consts);
                    hold(device, consts)
                };
                let (bias, scale) = (side(device, 0), side(device, 1));
                let (beta, decay) = DecayRates::beta_decay::<true, f32, f32, f32, _, _, _, _, _, _>(
                    device, &sums, &sums, &bias, &scale,
                );
                // The pass turns one axis, so the rows and the heads take a single name through it.
                let apart = |device: &mut Device, x: Sums<R>| -> OneSide {
                    let x: Dm<f32, SideCl, OneHeads, m![OneRows]> = view::relabel(x);
                    let x = Transpose::unpack::<8, _, _, _, _, _>(device, &x);
                    view::relabel(x)
                };
                OneProjected {
                    decay: apart(device, decay),
                    beta: apart(device, beta),
                }
            }
        }

        impl OneProjected {
            /// The first row's.
            #[inline]
            pub fn store(self, device: &mut Device) -> OneRates {
                type One = m![{ SideCl } = 1 # 2];
                let mut out = OneRates::new();
                let mut put_side = |device: &mut Device, at: usize, side: &OneSide| {
                    type Live = m![OneTile = 3 # OneTile, 1 # 32];
                    type Heads = m![VHead / 8 # OneTile, 1 # 32];
                    type Rows = m![1 # Rg8, VHead % 8, 1 # 8];
                    let first = view::tile::<m![Rg8], 1, Rows, _>(
                        (side.view().cluster_tile::<SideCl, 1, One>(at))
                            .slice_tile::<m![OneTile], 3, Live>(0),
                        0,
                    );
                    let first = view::relabel::<DmTensorView<_, Chips, One, Heads, Rows>, _>(first);
                    let into = view::tile::<m![Half2], 1, m![1 #{!} Half2, VHead, 1 # 8], _>(
                        out.view_mut(),
                        at,
                    );
                    put(device, first, into);
                };
                put_side(device, 0, &self.decay);
                put_side(device, 1, &self.beta);
                out
            }
        }

        pub struct BaTiles {
            pub weights: [BaWtDm; 4],
            pub consts: [ParamDm; 4],
        }

        type EntrySl<R> = m![1 # (32 / R), R % (R / 2), Hidden / 320];

        /// The rows of a layer of up to 32 rows and what the two chips add to them, in SRAM.
        pub struct Entry<R: AxisName> {
            held: NormRows<R>,
            own: NormRows<R>,
            other: NormRows<R>,
            gain: Dm<bf16, TileCl<R>, EntrySl<R>, m![Hidden % 320]>,
        }

        impl<R: AxisName> Entry<R> {
            #[inline]
            pub fn land(
                device: &mut Device,
                pair: &Partial<R>,
                residual: &Row<R>,
                gain: &OnChips<bf16, m![Hidden]>,
                live: usize,
            ) -> Self {
                Self {
                    held: load_first::<_, _, _, _, _, m![R]>(device, residual.view(), live),
                    own: dma(device, (pair, 0usize)),
                    other: dma(device, (pair, 1usize)),
                    gain: dma(device, gain),
                }
            }

            /// The new residual, and its norm for the first projection.
            #[inline]
            pub fn norm(self, device: &mut Device, live: usize) -> (NormRows<R>, Row<R>) {
                type Burst<R> = Dm<bf16, TileCl<R>, m![R % (R / 2) # 256], m![Hidden]>;
                let Self {
                    held,
                    own,
                    other,
                    gain,
                } = self;
                let sum = Pointwise::sum3(device, &own, &other, &held);
                drop((own, other, held));
                let normed = rms_norm(device, (&sum, (gain.view(), F32::<ONE>), F32::<EPSILON>));
                drop(gain);
                let norm_b: Burst<R> = dma(device, &normed);
                drop(normed);
                let norm_h = store_first::<_, m![R], _, _>(device, norm_b.view(), live);
                drop(norm_b);
                (sum, norm_h)
            }
        }

        /// Rows normalized, quantized and projected as a mixer takes them.
        pub struct RowEntry;

        impl RowEntry {
            #[inline]
            fn norm_quantize<R: AxisName>(
                device: &mut Device,
                s0: RowTile<R>,
                s1: RowTile<R>,
                held: RowTile<R>,
                gain_dm: &NormedTile<R>,
            ) -> (RowTile<R>, NormedTile<R>, BurstDm<R>, PackDm<R>) {
                type Lone<R, S> = Dm<f32, TileCl<R>, m![R % (R / 2), { S }], m![1 # 8]>;
                type ScA<R> = m![256 = ({ Symbol<Parts<R>> })];
                type ScB<R> = m![Hidden / ({ Symbol<Part<R>> })];
                let sum = Pointwise::sum3(device, &s0, &s1, &held);
                drop((s0, s1, held));
                let normed = rms_norm(device, (&sum, (gain_dm.view(), F32::<ONE>), F32::<EPSILON>));
                let normed_f: NormedTile<R> = view::relabel(normed);
                let sc: Lone<R, ScA<R>> = RowsQuantized::scale_row(device, &normed_f);
                let sc: Lone<R, ScB<R>> = view::relabel(sc);
                let lanes: Vrf<TileCl<R>, TileSl<R>, m![1 # 8]> = hold(device, &sc);
                let normed_t: RowTile<R> = view::relabel(normed_f);
                let coded = RowsQuantized::encode_run(device, &normed_t, &lanes);
                drop(lanes);
                let burst = dma(device, &coded);
                drop(coded);
                let first = sc
                    .view()
                    .slice_tile::<ScB<R>, 1, m![R % (R / 2), 1 # ({ Symbol<Parts<R>> })]>(0);
                let gathered: Dm<f32, TileCl<R>, m![1 # 256], m![R % (R / 2), 1 # 8]> =
                    dma(device, first);
                let packed = Transpose::gather(device, &gathered);
                drop((sc, gathered));
                (sum, view::relabel(normed_t), burst, packed)
            }

            #[inline]
            pub fn halves<R: AxisName>(
                device: &mut Device,
                (l0, l1, p0, p1): (
                    &HalfRowsHbm<R>,
                    &HalfRowsHbm<R>,
                    &HalfRowsHbm<R>,
                    &HalfRowsHbm<R>,
                ),
                residual: &Row<R>,
                gain: &OnChips<bf16, m![Hidden]>,
            ) -> (RowTile<R>, RowCodes<R>, RowScales<R>, NormedTile<R>) {
                type HSl<R> = m![R % (R / 2), Half2, { HalfH } / ({ Symbol<Part<R>> })];
                type HSl1<R> = m![R % (R / 2), 1 #{!} Half2, { HalfH } / ({ Symbol<Part<R>> })];
                type HDm<R> = Dm<bf16, TileCl<R>, HSl<R>, m![1, { HalfH } % ({ Symbol<Part<R>> })]>;
                let gain_dm: NormedTile<R> = dma(device, gain);
                let load_half =
                    |device: &mut Device, a: &HalfRowsHbm<R>, b: &HalfRowsHbm<R>| -> RowTile<R> {
                        let mut h = HDm::<R>::new();
                        fill(
                            device,
                            a.view(),
                            h.view_mut().slice_tile::<m![Half2], 1, HSl1<R>>(0),
                        );
                        fill(
                            device,
                            b.view(),
                            h.view_mut().slice_tile::<m![Half2], 1, HSl1<R>>(1),
                        );
                        view::relabel(h)
                    };
                let s0 = load_half(device, l0, l1);
                let held: RowTile<R> = dma(device, residual);
                let s1 = load_half(device, p0, p1);
                let (sum, normed, burst, packed) =
                    RowEntry::norm_quantize::<R>(device, s0, s1, held, &gain_dm);
                (sum, dma(device, &burst), dma(device, &packed), normed)
            }

            /// The rows of a 1024-row launch, 512 a chip, for its first projection. Each half of them goes
            /// to the other chip as soon as it is normed.
            #[inline]
            // The kernel compiler takes no function as a value.
            #[expect(clippy::redundant_closure)]
            pub fn blocks_512<const KEEP_BA: bool>(
                device: &mut Device,
                (l0, l1, p0, p1): (&H512, &H512, &H512, &H512),
                residual: &P4Res,
                gain: &OnChips<bf16, m![Hidden]>,
            ) -> (P4Res, [Gathered1k; 2], Option<Ba512Dm>) {
                type BaS = m![Blk2, Rows128 / 8, Hidden / 640];
                type BaS1 = m![1 #{!} Blk2, Rows128 / 8, Hidden / 640];
                type BaE = m![Rows128 % 8, Hidden % 640];
                type BaQuad = Dm<bf16, m![Half2], BaS, BaE>;
                type BaOne = Dm<bf16, m![1 # 2], m![1 # 2, Rows128 / 8, Hidden / 640], BaE>;
                type H512T = m![1 # Half2, Rows128, Hidden];
                type P4RT = m![1 #{!} P4, Rows128, Hidden];
                type HalfCodes =
                    OnChips<f8e4m3, m![Block256 / 128, Hidden / 80, Rows128, Hidden % 80]>;
                type HalfScales = OnChips<f32, m![Block256 / 128, Rows128]>;
                type CodesT = m![1 #{!} (Block256 / 128), Hidden / 80, Rows128, Hidden % 80];
                type ScalesT = m![1 #{!} (Block256 / 128), Rows128];
                let gain_dm: NormedTile<Rows128> = dma(device, gain);
                let mut res_out = P4Res::new();
                let mut ba_quad = if const { KEEP_BA } {
                    Some(BaQuad::new())
                } else {
                    None
                };
                let load = |device: &mut Device,
                            nb: &H512,
                            fb: &H512,
                            dst: usize|
                 -> [RowTile<Rows128>; 3] {
                    let sub = dst % 2;
                    let s0: RowTile<Rows128> =
                        dma(device, view::tile::<m![Half2], 1, H512T, _>(nb.view(), sub));
                    let s1: RowTile<Rows128> =
                        dma(device, view::tile::<m![Half2], 1, H512T, _>(fb.view(), sub));
                    let held: RowTile<Rows128> = dma(
                        device,
                        view::tile::<m![P4], 1, m![1 # P4, Rows128, Hidden], _>(
                            residual.view(),
                            dst,
                        ),
                    );
                    [s0, s1, held]
                };
                let mut one =
                    |device: &mut Device,
                     [s0, s1, held]: [RowTile<Rows128>; 3],
                     dst: usize,
                     (codes, scales): &mut (HalfCodes, HalfScales)| {
                        let (sum, normed, burst, packed) =
                            RowEntry::norm_quantize::<Rows128>(device, s0, s1, held, &gain_dm);
                        if let Some(ref mut quad) = ba_quad {
                            let ba_t: BaOne = dma(device, &normed);
                            let qv = quad
                                .view_mut()
                                .cluster_tile::<m![Half2], 1, m![1 #{!} Half2]>(dst / 2);
                            fill(
                                device,
                                ba_t.view(),
                                qv.slice_tile::<m![Blk2], 1, BaS1>(dst % 2),
                            );
                        }
                        drop(normed);
                        put(
                            device,
                            sum.view(),
                            view::tile::<m![P4], 1, P4RT, _>(res_out.view_mut(), dst),
                        );
                        put(
                            device,
                            burst.view(),
                            view::tile::<m![Block256 / 128], 1, CodesT, _>(
                                codes.view_mut(),
                                dst % 2,
                            ),
                        );
                        put(
                            device,
                            packed.view(),
                            view::tile::<m![Block256 / 128], 1, ScalesT, _>(
                                scales.view_mut(),
                                dst % 2,
                            ),
                        );
                    };
                let gather = |device: &mut Device,
                              (codes, scales): (HalfCodes, HalfScales)|
                 -> Gathered1k {
                    (
                        contramap::<_, { Transport::Pdma }, AllGather, _>(device, codes.view()),
                        contramap::<_, { Transport::Tdma }, AllGather, _>(device, scales.view()),
                    )
                };
                // A tile loads while the one before it is normed.
                let mut half = (HalfCodes::new(), HalfScales::new());
                let t0 = load(device, l0, p0, 0);
                let t1 = load(device, l0, p0, 1);
                one(device, t0, 0, &mut half);
                let t2 = load(device, l1, p1, 2);
                one(device, t1, 1, &mut half);
                let first = gather(device, half);
                let mut half = (HalfCodes::new(), HalfScales::new());
                let t3 = load(device, l1, p1, 3);
                one(device, t2, 2, &mut half);
                one(device, t3, 3, &mut half);
                let second = gather(device, half);
                (
                    res_out,
                    [first, second],
                    ba_quad.map(|quad| view::relabel(quad)),
                )
            }

            #[inline]
            pub fn load_ba(device: &mut Device, ba: &BaWtHbm, consts: &DecayConstsHbm) -> BaTiles {
                BaTiles {
                    weights: [0, 1, 2, 3].map(|s| dma(device, (ba, s))),
                    consts: [0, 1, 2, 3].map(|s| dma(device, (consts, s))),
                }
            }

            #[inline]
            pub fn project_ba<C: M + 'static, G: Cells, R: M + 'static>(
                device: &mut Device,
                rows: &Trf<C, Pair<G, m![Hidden / 640]>, R, Pair<m![1], m![Hidden % 640]>>,
                (a_dm, b_dm): (BaWtDm, BaWtDm),
                (dt_dm, rate_dm): (ParamDm, ParamDm),
            ) -> GatePair<C, G, R> {
                type WtAll<C, G> = Dm<bf16, C, Pair<G, m![Hidden / 640]>, m![VHead, Hidden % 640]>;
                type PDm<C, G> = Dm<f32, C, Pair<G, m![1 # 8]>, m![VHead # 32]>;
                type PVrf<C, G> = Vrf<C, Pair<G, m![1 # 8]>, m![VHead # 32]>;
                let a_all: WtAll<m![2], G> = switch_hold(device, &a_dm);
                drop(a_dm);
                let b_all: WtAll<m![2], G> = switch_hold(device, &b_dm);
                drop(b_dm);
                let a_all: WtAll<C, G> = view::relabel(a_all);
                let b_all: WtAll<C, G> = view::relabel(b_all);
                let a: GateDm<f32, C, G, R> = product(device, (rows, &a_all));
                drop(a_all);
                let b: GateDm<f32, C, G, R> = product(device, (rows, &b_all));
                drop(b_all);
                let dt_n: PDm<C, G> = view::relabel(dt_dm);
                let rate_n: PDm<C, G> = view::relabel(rate_dm);
                let dt: PVrf<C, G> = hold(device, &dt_n);
                let rate: PVrf<C, G> = hold(device, &rate_n);
                drop((dt_n, rate_n));
                DecayRates::beta_decay::<false, f32, bf16, f32, _, _, _, _, _, _>(
                    device, &a, &b, &dt, &rate,
                )
            }

            #[inline]
            fn exch_gate<D, C, G, R, L>(
                device: &mut Device,
                own: GateDm<D, C, G, R>,
                peer: GateDm<D, C, G, R>,
            ) -> ExchHbm<D, L>
            where
                D: MaterializableScalar,
                C: M + 'static,
                G: M + 'static,
                R: M + 'static,
                L: Cells,
            {
                type St<D, L> =
                    OnChips<D, Pair<m![1], Pair<Symbol<Half2>, Pair<L, Symbol<VHead>>>>>;
                type Ex<D, L> =
                    OnChips<D, Pair<Symbol<Half2>, Pair<Symbol<One>, Pair<L, Symbol<VHead>>>>>;
                let mut sides = St::<D, L>::new();
                contramap::<St<D, L>, { Transport::Tdma }, (), _>(
                    device,
                    (own.view(), LocalFirst(0), &mut sides),
                );
                contramap::<St<D, L>, { Transport::Tdma }, (), _>(
                    device,
                    (peer.view(), LocalFirst(1), &mut sides),
                );
                drop((own, peer));
                let rows = contramap::<Ex<D, L>, { Transport::Tdma }, AllToAll, _>(
                    device,
                    (Ex::<D, L>::new(), 0usize, &sides),
                );
                view::relabel(rows)
            }

            #[inline]
            pub fn wide_ba<C: M + 'static, G: Cells, R: M + 'static>(
                device: &mut Device,
                rows: BaActDm<C, G, R>,
                tiles: BaTiles,
            ) -> (GatePair<C, G, R>, GatePair<C, G, R>) {
                let BaTiles {
                    weights: [a0, b0, a1, b1],
                    consts: [dt0, r0, dt1, r1],
                } = tiles;
                let trf: Trf<C, Pair<G, m![Hidden / 640]>, R, Pair<m![1], m![Hidden % 640]>> =
                    hold(device, &rows);
                drop(rows);
                (
                    RowEntry::project_ba::<_, _, _>(device, &trf, (a0, b0), (dt0, r0)),
                    RowEntry::project_ba::<_, _, _>(device, &trf, (a1, b1), (dt1, r1)),
                )
            }

            #[inline]
            pub fn exchange_gates<C, G, R, L>(
                device: &mut Device,
                ((b0, d0), (b1, d1)): (GatePair<C, G, R>, GatePair<C, G, R>),
            ) -> (ExchHbm<bf16, L>, ExchHbm<f32, L>)
            where
                C: M + 'static,
                G: M + 'static,
                R: M + 'static,
                L: Cells,
            {
                (
                    RowEntry::exch_gate::<bf16, C, G, R, L>(device, b0, b1),
                    RowEntry::exch_gate::<f32, C, G, R, L>(device, d0, d1),
                )
            }

            #[inline]
            pub fn exchange_ba<C, G, R, L>(
                device: &mut Device,
                rows: BaActDm<C, G, R>,
                tiles: BaTiles,
            ) -> (ExchHbm<bf16, L>, ExchHbm<f32, L>)
            where
                C: M + 'static,
                G: Cells,
                R: M + 'static,
                L: Cells,
            {
                let gates = RowEntry::wide_ba::<_, _, _>(device, rows, tiles);
                RowEntry::exchange_gates::<C, G, R, L>(device, gates)
            }
        }
    }

    pub mod lot {
        //! One token of up to 16 requests, whose states move eight at a time.

        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::arithmetic::Pointwise;
        use super::super::causal::Causal;
        use super::super::moments::Moments;
        use super::super::transpose::Transpose;
        use super::GatedDelta;
        use super::many::{EveryLot, Read, ReadSl, Rows, Scalars, State, StateSl, Targets, Units};
        use super::map::{Cl, Dk, Dv, Exchange, Filters, Part, Past, ROOT, Tap};
        use super::memory::{Offsets, Seats};
        use crate::functional::normalization::EPSILON;
        use crate::primitives::contramap::moves::{dma, fill, hold};
        use crate::primitives::{ZipWith, zip_with};
        use crate::tensor::layout::SizeOf;

        axes![Lot = 16, Eight = 8, Half = 2];

        /// What a step's projections give of its requests, wherever the caller keeps them.
        pub struct Inputs<'a, X: M, E: M, G: M, B: M, D: M> {
            /// Queries, keys, then the value heads as parts of `K`.
            pub rows: HbmTensorView<'a, bf16, X, E>,
            pub gate: HbmTensorView<'a, bf16, X, G>,
            /// Write strengths, and the logarithms of decays.
            pub beta: HbmTensorView<'a, bf16, X, B>,
            pub decay: HbmTensorView<'a, f32, X, D>,
        }

        /// Where the 16 requests' entries lie. A row without a request of its own repeats another one.
        pub struct Moves<'a, X: M> {
            pub rows: Offsets<'a, X, m![Lot]>,
            pub states: [Offsets<'a, X, m![Eight]>; 2],
        }

        type Dm<D, X, K, S, E> = DmTensor<D, X, Cl<K>, S, E>;
        /// A part of a head a slice.
        type Whole<D, X, K, E> = Dm<D, X, K, m![K % (K / 2) # 4, Part # 8, 1 # 8], E>;
        type RowSl<K> = m![K % (K / 2) # 4, Lot, 1 # 4];
        /// Each request and key head on a slice of its own.
        pub type RowDm<D, X, K, E> = Dm<D, X, K, RowSl<K>, E>;

        /// Rows of requests that one slice each holds.
        pub struct OneLot;

        impl OneLot {
            /// One token of up to 16 requests, whose states move as the first eight and the others: what
            /// each reads, under its gate. With `SILU` a gate is `silu`, else `sigmoid`.
            #[inline]
            pub fn lot<
                const SILU: bool,
                X: M + 'static,
                K: AxisName,
                R: AxisName,
                E: M,
                G: M,
                B: M,
                D: M,
            >(
                device: &mut Device,
                inputs: Inputs<'_, X, E, G, B, D>,
                filters: &Filters<X, K>,
                gain: &HbmTensor<bf16, X, m![Dv]>,
                moves: &Moves<'_, X>,
                seats: &mut Seats<'_, X, K, R>,
            ) -> RowDm<bf16, X, K, m![R, Dv]> {
                type Lone<D, X, E> = DmTensor<D, X, m![2], m![1 # 256], E>;
                let mut window = Whole::<bf16, X, K, m![Tap, Lot, Dk]>::new();
                let first = view::tile::<m![Tap], 3, m![Tap = 3 #{!} Tap, Lot, Dk], _>(
                    window.view_mut(),
                    0,
                );
                let first = view::relabel::<
                    DmTensorViewMut<
                        _,
                        X,
                        Cl<K>,
                        m![K % (K / 2) # 4, Part # 8, 1 # 8],
                        m![Past #{!} Tap, Lot, Dk],
                    >,
                    _,
                >(first);
                seats.load_past(device, moves.rows.read, first);
                fill(
                    device,
                    inputs.rows,
                    view::tile::<m![Tap], 1, m![1 #{!} Tap, Lot, Dk], _>(window.view_mut(), 3),
                );
                let taps: Whole<bf16, X, K, m![Tap, Dk]> = dma(device, filters);
                let beta: Lone<bf16, X, m![Lot, K, R]> = dma(device, inputs.beta);
                let decay: Lone<f32, X, m![Lot, K, R]> = dma(device, inputs.decay);
                let [near_at, far_at] = &moves.states;
                let near: State<X, K, R, Eight> = seats.read_states(device, near_at.read);

                let taps: VrfTensor<
                    f32,
                    X,
                    Cl<K>,
                    m![K % (K / 2) # 4, Part # 8, 1 # 8],
                    m![Tap, Dk],
                > = hold(device, &taps);
                let x = Causal::convolve::<Tap, _, _, _, m![Lot], m![Dk]>(device, &window, &taps);
                drop(taps);
                let x: Whole<bf16, X, K, m![Lot, Dk]> = Pointwise::silu(device, &x);

                // Every part's unit vectors, of which only the query's and the key's are read.
                let squares = Moments::square_run(device, &x);
                let inverse = Moments::inv_loaded::<m![1], EPSILON, _, _, _, _>(device, &squares);
                let unit: Whole<bf16, X, K, m![Lot, Dk]> = Pointwise::mul(device, (&x, &inverse));
                drop((squares, inverse));
                let units = unit
                    .view()
                    .slice_tile::<m![Part # 8], 2, m![K % (K / 2) # 4, Part = 2 # 8, 1 # 8]>(0);
                let units: Dm<bf16, X, K, StateSl<K>, m![Part = 2, Lot, Dk % 64]> =
                    dma(device, units);
                drop(unit);
                let units: Units<X, K, Half, Eight> = view::relabel(units);

                // The value heads lie as three parts of `K` heads, and are read as `R` for each key head.
                type Heads<K, R> = Symbol<SizeOf<m![K, R]>>;
                type Side<K, R> = Symbol<SizeOf<m![K / 2, R]>>;
                type HeadCl<K, R> = m![{ Heads<K, R> } % K / (K / 2)];
                type ByPart<K, R> =
                    m![{ Heads<K, R> } % (K / 2) # 4, { Heads<K, R> } / K # 8, 1 # 8];
                type ByFour<K, R> =
                    m![{ Heads<K, R> } % (K / 2) # 4, { Heads<K, R> } / K # 4, 1 # 16];
                type ByHead<X, K, R> = DmTensor<
                    bf16,
                    X,
                    m![{ Heads<K, R> } / ({ Side<K, R> })],
                    m![{ Heads<K, R> } % ({ Side<K, R> }) / R # 4, Lot, Dv / 64, 2],
                    m![{ Heads<K, R> } % R, Dv % 64],
                >;
                let values: ByHead<X, K, R> = if const { R::SIZE == 3 } {
                    let values = x
                        .view()
                        .slice_tile::<m![Part # 8], 3, m![K % (K / 2) # 4, Part = 3 # 8, 1 # 8]>(2);
                    dma(
                        device,
                        view::relabel::<
                            DmTensorView<_, X, HeadCl<K, R>, ByPart<K, R>, m![Lot, Dv]>,
                            _,
                        >(values),
                    )
                } else {
                    // The part without values lies between those of a head, where one transfer cannot skip
                    // it.
                    const { assert!(R::SIZE == 2) };
                    let values = x
                        .view()
                        .slice_tile::<m![Part # 8], 2, m![K % (K / 2) # 4, Part = 2 # 8, 1 # 8]>(2);
                    let close: Dm<
                        bf16,
                        X,
                        K,
                        m![K % (K / 2) # 4, Part = 2 # 4, 1 # 16],
                        m![Lot, Dk],
                    > = dma(device, values);
                    let close: DmTensor<bf16, X, HeadCl<K, R>, ByFour<K, R>, m![Lot, Dv]> =
                        view::relabel(close);
                    dma(device, &close)
                };
                drop(x);
                let values: Dm<bf16, X, K, m![K % (K / 2) # 4, Lot, Dv / 64, 2], m![R, Dv % 64]> =
                    view::relabel(values);
                // Rows trade places with values, four of which are a slice's.
                let values: Dm<bf16, X, K, ReadSl<K>, m![Lot, R, Dv % 4]> = Exchange::<
                    m![1],
                    m![Lot],
                    m![Dv % 64 / 4],
                    m![R, Dv % 4],
                    m![R # 4, Dv % 4],
                    4,
                >::run(
                    device, &values
                );
                let values: Targets<bf16, X, K, R, Half, Eight> = view::relabel(values);

                let scalars = |device: &mut Device, x: Lone<f32, X, m![Lot, K, R]>| {
                    type OfHead<X, K, R> =
                        Dm<f32, X, K, m![K % (K / 2) # 4, 1 # 64], m![Lot, R, 1 # 2]>;
                    let x: Lone<f32, X, Symbol<SizeOf<m![Lot, K, R]>>> = view::relabel(x);
                    let x = Transpose::unpack::<2, _, _, _, _, _>(device, &x);
                    let x: Lone<f32, X, m![Lot, K, R, 1 # 2]> = view::relabel(x);
                    let x: OfHead<X, K, R> = dma(device, &x);
                    let x: Dm<f32, X, K, StateSl<K>, m![Lot, R, 1 # 2]> = dma(device, &x);
                    let x: Scalars<X, K, R, Half, Eight> = view::relabel(x);
                    x
                };
                let beta = Pointwise::cast::<_, f32, _, _, _, _>(device, &beta);
                let beta = scalars(device, beta);
                let decay: Lone<f32, X, m![Lot, K, R]> = Pointwise::exp(device, &decay);
                let decay = scalars(device, decay);
                let far: State<X, K, R, Eight> = seats.read_states(device, far_at.read);
                let rows = Rows::new(device, units, values, beta, decay);

                let last =
                    view::tile::<m![Tap], 3, m![Tap = 3 # Tap, Lot, Dk], _>(window.view(), 1);
                let last = view::relabel::<
                    DmTensorView<
                        _,
                        X,
                        Cl<K>,
                        m![K % (K / 2) # 4, Part # 8, 1 # 8],
                        m![Past # Tap, Lot, Dk],
                    >,
                    _,
                >(last);
                seats.store_past(device, moves.rows.write, last);
                drop(window);
                let gate: RowDm<bf16, X, K, m![R, Dv]> = dma(device, inputs.gate);
                let gain: RowDm<bf16, X, K, m![Dv]> = dma(device, gain);

                type Halves<X, K, R> =
                    Dm<bf16, X, K, m![K % (K / 2) # 4, Half, Eight, 1 # 4], m![R, Dv]>;
                let mut read = Halves::<X, K, R>::new();
                let mut step = |device: &mut Device, state: State<X, K, R, Eight>, at: usize| {
                    let (state, cells) = EveryLot::update(device, &rows, &state, at);
                    let write = moves.states[at].write;
                    seats.write_states(device, write, state.view());
                    type Scaled<X, K, R> = Dm<bf16, X, K, ReadSl<K>, m![Eight, R, Dv % 4]>;
                    let cells: Read<X, K, R, Eight> = cells;
                    let cells = zip_with(
                        device,
                        ZipWith::<Scaled<X, K, R>>::on(|x, ()| x.mul(ROOT)),
                        (cells.view(), ()),
                    );
                    type OneCopy<X, K, R> = Dm<
                        bf16,
                        X,
                        K,
                        m![K % (K / 2) # 4, Dv % 64 / 4, Dv / 64, 1 # 2],
                        m![Eight, R, Dv % 4],
                    >;
                    let cells: OneCopy<X, K, R> = view::relabel(cells);
                    fill(
                        device,
                        cells.view(),
                        read.view_mut()
                            .slice_tile::<m![Half], 1, m![K % (K / 2) # 4, 1 #{!} Half, Eight, 1 # 4]>(at),
                    );
                };
                step(device, near, 0);
                step(device, far, 1);
                drop(rows);
                let read: RowDm<bf16, X, K, m![R, Dv]> = view::relabel(read);
                let gain: VrfTensor<f32, X, Cl<K>, RowSl<K>, m![Dv]> = hold(device, &gain);
                let squares = Moments::square_run(device, &read);
                let inverse = Moments::inv_rms::<m![Dv], EPSILON, _, _, _, _>(device, &squares);
                let inverse: VrfTensor<f32, X, Cl<K>, RowSl<K>, m![R, 1 # 8]> =
                    hold(device, &inverse);
                GatedDelta::gated_norm::<SILU, _, _, _, _, _, _, _, _, _>(
                    device, &read, &gate, &inverse, &gain,
                )
            }
        }
    }

    pub mod many {
        //! One token of up to 128 requests. What is small a row runs once for all rows; the lots of 16
        //! only move and update their states, the next one's loading ahead of its update.

        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::arithmetic::Pointwise;
        use super::super::axis::AxisSum;
        use super::super::causal::Causal;
        use super::super::moments::Moments;
        use super::super::transpose::Transpose;
        use super::lot::Inputs;
        use super::map::{Cl, Dk, Dv, Exchange, Filters, Pair2, Part, Past, ROOT, Spread, Tap};
        use super::memory::{Offsets, Seats};
        use super::{GatedDelta, OuterProduct, StateBlock};
        use crate::functional::normalization::EPSILON;
        use crate::primitives::contramap::moves::{dma, fill, hold};
        use crate::primitives::order::Packets;
        use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};
        use crate::tensor::layout::SizeOf;

        axes![Lots = 8, Each = 16];

        /// Where the requests' entries lie. A row without a request of its own repeats another one of its
        /// lot: a later lot may read what an earlier one wrote.
        pub struct Moves<'a, X: M> {
            pub rows: Offsets<'a, X, m![Lots, Each]>,
            pub states: Offsets<'a, X, m![Lots, Each]>,
        }

        type Dm<D, X, K, S, E> = DmTensor<D, X, Cl<K>, S, E>;
        type Regs<X, K, S, E> = VrfTensor<f32, X, Cl<K>, S, E>;

        type PartSl<K> = m![K % (K / 2) # 4, Part # 8, Lots];
        /// The queries' and keys' rows, then the values', by slice.
        type KeySl<K> = m![K % (K / 2) # 4, Pair2, Lots, Each / 8, Dk / 64];
        type ValueSl<K> = m![K % (K / 2) # 4, Lots, Each / 8, Dv / 64, 2];
        /// The slices of the output's rows.
        pub type OutSl<K> = m![K % (K / 2) # 4, Lots, Each / 8, Dv / 64, 1 # 2];
        pub type OutE<R> = m![{ RowE<R> }, Dv % 64];
        type RowE<R> = m![Each % 8, R];
        /// The states' slices: the value digit that rows trade places with comes before the rest.
        pub(super) type StateSl<K> = m![K % (K / 2) # 4, Dv % 64 / 4, Dv / 64, Dk / 64];
        pub(super) type ReadSl<K> = m![K % (K / 2) # 4, Dv % 64 / 4, Dv / 64, 2];

        /// The states of a lot of requests `E`.
        pub(super) type State<X, K, R, E> = Dm<bf16, X, K, StateSl<K>, m![E, R, Dv % 4, Dk % 64]>;
        /// The unit queries and keys of every request of lots `L`.
        pub(super) type Units<X, K, L, E> = Dm<bf16, X, K, StateSl<K>, m![Pair2, L, E, Dk % 64]>;
        pub(super) type Scalars<X, K, R, L, E> = Dm<f32, X, K, StateSl<K>, m![L, E, R, 1 # 2]>;
        pub(super) type Targets<D, X, K, R, L, E> = Dm<D, X, K, StateSl<K>, m![L, E, R, Dv % 4]>;
        /// What a lot's queries read of its states.
        pub(super) type Cells<R, E> = m![E, R, Dv % 4];
        pub(super) type Read<X, K, R, E> = Dm<f32, X, K, ReadSl<K>, Cells<R, E>>;

        /// What the states' updates read of every row: its unit query and key, `-k`, `b v`, `b d` and `d`.
        pub(super) struct Rows<X: M, K: AxisName, R: AxisName, L: AxisName, E: AxisName> {
            units: Units<X, K, L, E>,
            away: Dm<f32, X, K, StateSl<K>, m![L, E, Dk % 64]>,
            target: Targets<f32, X, K, R, L, E>,
            pull: Scalars<X, K, R, L, E>,
            decay: Scalars<X, K, R, L, E>,
        }

        impl<X: M + 'static, K: AxisName, R: AxisName, L: AxisName, E: AxisName> Rows<X, K, R, L, E> {
            #[inline]
            pub(super) fn new(
                device: &mut Device,
                units: Units<X, K, L, E>,
                values: Targets<bf16, X, K, R, L, E>,
                beta: Scalars<X, K, R, L, E>,
                decay: Scalars<X, K, R, L, E>,
            ) -> Self {
                let beta: Regs<X, K, StateSl<K>, m![L, E, R, 1 # 2]> = hold(device, &beta);
                let target = Pointwise::mul(device, (&values, &beta));
                let pull = Pointwise::mul(device, (&decay, &beta));
                let keys =
                    view::tile::<m![Pair2], 1, m![1 # Pair2, L, E, Dk % 64], _>(units.view(), 1);
                let away = map(
                    device,
                    Map::<Dm<f32, X, K, StateSl<K>, m![L, E, Dk % 64]>>::on(|x| x.mul(-1.0_f32)),
                    keys,
                );
                Self {
                    units,
                    away,
                    target,
                    pull,
                    decay,
                }
            }
        }

        /// The filters' window of every row, its last tap unwritten, and the states of the first lot.
        pub struct Ahead<X: M, K: AxisName, R: AxisName> {
            window: Dm<bf16, X, K, PartSl<K>, m![Tap, Each, Dk]>,
            states: State<X, K, R, Each>,
        }

        /// Rows of more requests than one pass holds.
        pub struct EveryLot;

        impl EveryLot {
            /// The offsets of lot `at`.
            fn lot<X: M>(
                offsets: &HbmTensor<i32, X, m![Lots, Each]>,
                at: usize,
            ) -> view::Alias<'_, HbmTensor<i32, X, m![Each]>> {
                view::alias_tile::<m![Lots], 1, m![Each], m![Each], _, _, _>(offsets, at)
            }

            /// A scalar a row and value head on every slice of its head's states.
            #[inline]
            fn scalars<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                x: DmTensor<f32, X, m![2], m![Lots # 256], m![Each, K, R]>,
            ) -> Scalars<X, K, R, Lots, Each> {
                type On<X, E> = DmTensor<f32, X, m![2], m![Lots # 256], E>;
                type Kept<R> = m![R, 1 # 2];
                type Flit<R> = m![R # 4, 1 # 2];
                let x: On<X, Symbol<SizeOf<m![Each, K, R]>>> = view::relabel(x);
                let x = Transpose::unpack::<2, _, _, _, _, _>(device, &x);
                let x: On<X, m![Each, K, R, 1 # 2]> = view::relabel(x);
                let x: Dm<
                    f32,
                    X,
                    K,
                    m![Each % 4, Lots, Each / 4, 2],
                    m![K % (K / 2) # 4, R, 1 # 2],
                > = dma(device, &x);
                let x: Dm<
                    f32,
                    X,
                    K,
                    m![K % (K / 2) # 4, Lots, Each / 4, 2],
                    m![Each % 4, R, 1 # 2],
                > = Exchange::<m![1], m![Each % 4], m![K % (K / 2) # 4], Kept<R>, Flit<R>, 64>::run(
                    device, &x,
                );
                // The switch copies to slices without a name of their own.
                let x: Dm<f32, X, K, m![K % (K / 2) # 4, 32, 2], m![Lots, Each, R, 1 # 2]> =
                    Spread::<m![Each % 4], m![Lots, Each / 4], Kept<R>, Flit<R>>::run(device, &x);
                view::relabel(x)
            }

            /// Unit queries and keys of every row on the states' slices.
            #[inline]
            fn units<X: M + 'static, K: AxisName>(
                device: &mut Device,
                x: Dm<bf16, X, K, KeySl<K>, m![Each % 8, Dk % 64]>,
            ) -> Units<X, K, Lots, Each> {
                type Stat<X, K, S> = Dm<f32, X, K, S, m![Each % 8, 1 # 8]>;
                type Agreed<K> = m![K % (K / 2) # 4, Pair2, Lots, Each / 8, 2];
                let half = Moments::square_run(device, &x);
                let whole: Stat<X, K, Agreed<K>> =
                    AxisSum::across::<{ ReduceOp::Sum }, Dk, _, _, _, _, _, _>(device, &half);
                drop(half);
                let whole: Stat<X, K, KeySl<K>> = view::relabel(whole);
                let inverse = Moments::inv_loaded::<m![1], EPSILON, _, _, _, _>(device, &whole);
                let unit: Dm<bf16, X, K, KeySl<K>, m![Each % 8, Dk % 64]> =
                    Pointwise::mul(device, (&x, &inverse));
                drop((x, inverse));
                Spread::<
                    m![Each % 8, Dk % 64 / 16],
                    m![Pair2, Lots, Each / 8],
                    m![Dk % 16],
                    m![Dk % 16],
                >::run(device, &unit)
            }

            /// One token of lot `at`: its next states, and what its queries read of them, unscaled.
            #[inline]
            pub(super) fn update<X, K, R, L, E>(
                device: &mut Device,
                rows: &Rows<X, K, R, L, E>,
                state: &State<X, K, R, E>,
                at: usize,
            ) -> (State<X, K, R, E>, Read<X, K, R, E>)
            where
                X: M + 'static,
                K: AxisName,
                R: AxisName,
                L: AxisName,
                E: AxisName,
            {
                type Lone<L, Of> = m![1 # L, { Of }];
                type Keys<X, K, E> = TrfTensor<bf16, X, Cl<K>, StateSl<K>, m![1], m![E, Dk % 64]>;
                type Sums<X, K, R, E> = Dm<f32, X, K, StateSl<K>, Cells<R, E>>;
                let unit = |device: &mut Device, of: usize| -> Keys<X, K, E> {
                    let of = view::tile::<m![Pair2], 1, m![1 # Pair2, L, E, Dk % 64], _>(
                        rows.units.view(),
                        of,
                    );
                    hold(
                        device,
                        view::tile::<m![L], 1, m![1 # Pair2, 1 # L, E, Dk % 64], _>(of, at),
                    )
                };
                let scalar = |device: &mut Device, of: &Scalars<X, K, R, L, E>| {
                    let of = view::tile::<m![L], 1, Lone<L, m![E, R, 1 # 2]>, _>(of.view(), at);
                    hold::<Regs<X, K, StateSl<K>, m![E, R, 1 # 2]>, _>(device, of)
                };
                let dot = |device: &mut Device, state: &State<X, K, R, E>, by: &Keys<X, K, E>| {
                    StateBlock::state_dot::<_, _, _, m![E], m![R], m![Dv % 4], m![Dk % 64]>(
                        device, state, by,
                    )
                };
                let key = unit(device, 1);
                let decay = scalar(device, &rows.decay);
                let recalled = dot(device, state, &key);
                drop(key);
                let decayed: State<X, K, R, E> = Pointwise::mul(device, (state, &decay));
                drop(decay);
                let pull = scalar(device, &rows.pull);
                let target =
                    view::tile::<m![L], 1, Lone<L, Cells<R, E>>, _>(rows.target.view(), at);
                let target: Regs<X, K, StateSl<K>, Cells<R, E>> = hold(device, target);
                let away = view::tile::<m![L], 1, Lone<L, m![E, Dk % 64]>, _>(rows.away.view(), at);
                let away: Regs<X, K, StateSl<K>, m![E, Dk % 64]> = hold(device, away);
                let recalled: Dm<f32, X, K, ReadSl<K>, Cells<R, E>> =
                    AxisSum::across::<{ ReduceOp::Sum }, Dk, _, _, _, _, _, _>(device, &recalled);
                let recalled: Sums<X, K, R, E> = view::relabel(recalled);
                let excess = zip_with(
                    device,
                    ZipWith::<Sums<X, K, R, E>>::on(|x, (pull, target)| x.mul(pull).sub(target)),
                    (recalled.view(), (&pull, &target)),
                );
                drop((recalled, pull, target));
                let excess: Regs<X, K, StateSl<K>, Cells<R, E>> = hold(device, &excess);
                let state: State<X, K, R, E> = OuterProduct::add(device, &decayed, &away, &excess);
                drop((decayed, away, excess));
                let query = unit(device, 0);
                let read = dot(device, &state, &query);
                drop(query);
                let read: Dm<f32, X, K, ReadSl<K>, Cells<R, E>> =
                    AxisSum::across::<{ ReduceOp::Sum }, Dk, _, _, _, _, _, _>(device, &read);
                (state, read)
            }

            /// The gated norm of what every row reads.
            #[inline]
            fn read_out<const SILU: bool, X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                reads: Dm<f32, X, K, ReadSl<K>, m![Lots, Each, R, Dv % 4]>,
                gate: Dm<bf16, X, K, OutSl<K>, OutE<R>>,
                gain: &Dm<bf16, X, K, OutSl<K>, m![Dv % 64]>,
            ) -> Dm<bf16, X, K, OutSl<K>, OutE<R>> {
                type Stat<X, K, R, S> = Dm<f32, X, K, S, m![{ RowE<R> }, 1 # 8]>;
                type Turned<K> = m![K % (K / 2) # 4, Lots, Each / 8, 2, Dv / 64];
                type Halves<K> = m![K % (K / 2) # 4, Lots, Each / 8, Pair2, Dv / 64];
                type Agreed<K> = m![K % (K / 2) # 4, Lots, Each / 8, Pair2, 2];
                type ByValue<R> = Packets<
                    m![Each % 8, R, Dv % 64 / 4],
                    m![Dv % 4 # 16],
                    m![Dv % 4],
                    m![Each % 8, R, Dv % 64 / 4],
                    m![Dv % 4],
                >;
                let scaled = zip_with(
                    device,
                    ZipWith::<Dm<bf16, X, K, ReadSl<K>, m![Lots, Each, R, Dv % 4]>>::on(|x, ()| {
                        x.mul(ROOT)
                    }),
                    (reads.view(), ()),
                );
                drop(reads);
                let read: Dm<bf16, X, K, ValueSl<K>, m![Each % 8, Dv % 64 / 4, R, Dv % 4]> =
                    Exchange::<
                        m![Each % 8],
                        m![Dv % 64 / 4],
                        m![Lots, Each / 8],
                        m![R, Dv % 4],
                        m![R # 4, Dv % 4],
                        4,
                    >::run(device, &scaled);
                drop(scaled);
                let read = contramap::<
                    Dm<bf16, X, K, ValueSl<K>, OutE<R>>,
                    { Transport::Direct(Tu::Main) },
                    ByValue<R>,
                    _,
                >(device, read.view());
                let half = Moments::square_run(device, &read);
                // A reduction takes the innermost slice digit.
                let half =
                    contramap::<Stat<X, K, R, Turned<K>>, { Transport::Switch(Tu::Sub) }, (), _>(
                        device, &half,
                    );
                let half: Stat<X, K, R, Halves<K>> = view::relabel(half);
                let whole: Stat<X, K, R, Agreed<K>> =
                    AxisSum::across::<{ ReduceOp::Sum }, Dv, _, _, _, _, _, _>(device, &half);
                drop(half);
                let whole: Stat<X, K, R, OutSl<K>> = view::relabel(whole);
                let inverse = Moments::inv_loaded::<m![Dv], EPSILON, _, _, _, _>(device, &whole);
                let gain: Regs<X, K, OutSl<K>, m![Dv % 64]> = hold(device, gain);
                let read: Dm<bf16, X, K, OutSl<K>, OutE<R>> = view::relabel(read);
                GatedDelta::gated_norm::<SILU, _, _, _, _, _, _, _, _, _>(
                    device, &read, &gate, &inverse, &gain,
                )
            }

            /// Loads what a step reads of the cache before its own rows are known.
            #[inline]
            pub fn ahead<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                moves: &Moves<'_, X>,
                seats: &Seats<'_, X, K, R>,
            ) -> Ahead<X, K, R> {
                let mut window = Dm::<bf16, X, K, PartSl<K>, m![Tap, Each, Dk]>::new();
                let first = view::tile::<m![Tap], 3, m![Tap = 3 #{!} Tap, Each, Dk], _>(
                    window.view_mut(),
                    0,
                );
                let first = view::relabel::<
                    DmTensorViewMut<_, X, Cl<K>, PartSl<K>, m![Past #{!} Tap, Each, Dk]>,
                    _,
                >(first);
                seats.load_past(device, moves.rows.read, first);
                let mut states = State::<X, K, R, Each>::new();
                seats.load_states(
                    device,
                    &EveryLot::lot(moves.states.read, 0),
                    states.view_mut(),
                );
                Ahead { window, states }
            }

            /// One token of the requests of the first `pairs` pairs of lots, at least one: what each reads,
            /// under its gate. With `SILU` a gate is `silu`, else `sigmoid`.
            #[inline]
            #[allow(clippy::too_many_arguments)]
            pub fn many<
                const SILU: bool,
                X: M + 'static,
                K: AxisName,
                R: AxisName,
                E: M,
                G: M,
                B: M,
                D: M,
            >(
                device: &mut Device,
                inputs: Inputs<'_, X, E, G, B, D>,
                filters: &Filters<X, K>,
                gain: &HbmTensor<bf16, X, m![Dv]>,
                moves: &Moves<'_, X>,
                seats: &mut Seats<'_, X, K, R>,
                Ahead {
                    mut window,
                    states: mut even,
                }: Ahead<X, K, R>,
                pairs: usize,
            ) -> Dm<bf16, X, K, OutSl<K>, OutE<R>> {
                type Conv<X, K> = Dm<bf16, X, K, PartSl<K>, m![Each, Dk]>;
                type Lone<D, X, K, R> = DmTensor<D, X, m![2], m![Lots # 256], m![Each, K, R]>;

                fill(
                    device,
                    inputs.rows,
                    view::tile::<m![Tap], 1, m![1 #{!} Tap, Each, Dk], _>(window.view_mut(), 3),
                );
                let taps: Dm<bf16, X, K, PartSl<K>, m![Tap, Dk]> = dma(device, filters);
                let beta: Lone<bf16, X, K, R> = dma(device, inputs.beta);
                let decay: Lone<f32, X, K, R> = dma(device, inputs.decay);

                let taps: Regs<X, K, PartSl<K>, m![Tap, Dk]> = hold(device, &taps);
                let x = Causal::convolve::<Tap, _, _, _, m![Each], m![Dk]>(device, &window, &taps);
                drop(taps);
                let x: Conv<X, K> = Pointwise::silu(device, &x);
                type KeyParts<K> = m![K % (K / 2) # 4, Part = 2, Lots, Each / 8, Dk / 64];
                let keys = x
                    .view()
                    .slice_tile::<m![Part # 8], 2, m![K % (K / 2) # 4, Part = 2 # 8, Lots]>(0);
                let keys: Dm<bf16, X, K, KeyParts<K>, m![Each % 8, Dk % 64]> = dma(device, keys);
                let keys = view::relabel(keys);
                // The value heads lie as three parts of `K` heads, and are read as `R` for each key head.
                type Heads<K, R> = Symbol<SizeOf<m![K, R]>>;
                type Half<K, R> = Symbol<SizeOf<m![K / 2, R]>>;
                type ByPart<X, K, R> = DmTensor<
                    bf16,
                    X,
                    m![{ Heads<K, R> } % K / (K / 2)],
                    m![{ Heads<K, R> } % (K / 2) # 4, { Heads<K, R> } / K # 4, Lots, 1 # 2],
                    m![Each, Dv],
                >;
                type ByHead<X, K, R> = DmTensor<
                    bf16,
                    X,
                    m![{ Heads<K, R> } / ({ Half<K, R> })],
                    m![{ Heads<K, R> } % ({ Half<K, R> }) / R # 4, Lots, Each / 8, Dv / 64, 2],
                    m![Each % 8, { Heads<K, R> } % R, Dv % 64],
                >;
                let values: ByPart<X, K, R> = if const { R::SIZE == 3 } {
                    let values = x
                        .view()
                        .slice_tile::<m![Part # 8], 3, m![K % (K / 2) # 4, Part = 3 # 8, Lots]>(2);
                    type Three<X, K> = Dm<
                        bf16,
                        X,
                        K,
                        m![K % (K / 2) # 4, Part = 3 # 4, Lots, 1 # 2],
                        m![Each, Dk],
                    >;
                    view::relabel(dma::<Three<X, K>, _>(device, values))
                } else {
                    const { assert!(R::SIZE == 2) };
                    let values = x
                        .view()
                        .slice_tile::<m![Part # 8], 2, m![K % (K / 2) # 4, Part = 2 # 8, Lots]>(2);
                    type Two<X, K> = Dm<
                        bf16,
                        X,
                        K,
                        m![K % (K / 2) # 4, Part = 2 # 4, Lots, 1 # 2],
                        m![Each, Dk],
                    >;
                    view::relabel(dma::<Two<X, K>, _>(device, values))
                };
                drop(x);
                let values: ByHead<X, K, R> = dma(device, &values);
                let values: Dm<bf16, X, K, ValueSl<K>, OutE<R>> = view::relabel(values);

                let gather = |device: &mut Device,
                              seats: &Seats<'_, X, K, R>,
                              states: &mut State<X, K, R, Each>,
                              at: usize| {
                    seats.load_states(
                        device,
                        &EveryLot::lot(moves.states.read, at),
                        states.view_mut(),
                    );
                };
                // The states of a pair's lots, one loading while the other's update.
                let mut odd = State::<X, K, R, Each>::new();
                let units = EveryLot::units(device, keys);
                let values: Dm<bf16, X, K, ReadSl<K>, m![Lots, Each, R, Dv % 4]> =
                    Exchange::<
                        m![Each % 8],
                        m![Lots, Each / 8],
                        m![Dv % 64 / 4],
                        m![R, Dv % 4],
                        m![R # 4, Dv % 4],
                        4,
                    >::run(device, &values);
                let values: Dm<bf16, X, K, StateSl<K>, m![Lots, Each, R, Dv % 4]> =
                    view::relabel(values);
                let beta = Pointwise::cast::<_, f32, _, _, _, _>(device, &beta);
                let beta = EveryLot::scalars(device, beta);
                let decay: Lone<f32, X, K, R> = Pointwise::exp(device, &decay);
                let decay = EveryLot::scalars(device, decay);
                let rows = Rows::new(device, units, values, beta, decay);
                gather(device, seats, &mut odd, 1);
                // The last three rows of the window are the pasts of the requests' next tokens.
                let next =
                    view::tile::<m![Tap], 3, m![Tap = 3 # Tap, Each, Dk], _>(window.view(), 1);
                let next = view::relabel::<
                    DmTensorView<_, X, Cl<K>, PartSl<K>, m![Past # Tap, Each, Dk]>,
                    _,
                >(next);
                seats.store_past(device, moves.rows.write, next);
                drop(window);

                // One axis a lot: a flit would straddle the value heads of a key head.
                type Read<R> = Symbol<SizeOf<Cells<R, Each>>>;
                let mut reads = Dm::<f32, X, K, ReadSl<K>, m![Lots, { Read<R> }]>::new();
                let mut step = |device: &mut Device,
                                seats: &mut Seats<'_, X, K, R>,
                                state: &State<X, K, R, Each>,
                                at: usize| {
                    let (state, read) = EveryLot::update(device, &rows, state, at);
                    seats.write_states(
                        device,
                        &EveryLot::lot(moves.states.write, at),
                        state.view(),
                    );
                    let read: Dm<f32, X, K, ReadSl<K>, Read<R>> = view::relabel(read);
                    contramap::<
                        Dm<f32, X, K, ReadSl<K>, Read<R>>,
                        { Transport::Direct(Tu::Main) },
                        (),
                        _,
                    >(
                        device,
                        (
                            read.view(),
                            view::tile::<m![Lots], 1, m![1 #{!} Lots, { Read<R> }], _>(
                                reads.view_mut(),
                                at,
                            ),
                        ),
                    );
                };
                for pair in 0..pairs - 1 {
                    step(device, seats, &even, 2 * pair);
                    gather(device, seats, &mut even, 2 * pair + 2);
                    step(device, seats, &odd, 2 * pair + 1);
                    gather(device, seats, &mut odd, 2 * pair + 3);
                }
                let last = 2 * (pairs - 1);
                step(device, seats, &even, last);
                let gate: Dm<bf16, X, K, OutSl<K>, OutE<R>> = dma(device, inputs.gate);
                let gain: Dm<bf16, X, K, OutSl<K>, m![Dv % 64]> = dma(device, gain);
                step(device, seats, &odd, last + 1);
                drop((even, odd));
                drop(rows);
                let reads = view::relabel(reads);
                EveryLot::read_out::<SILU, _, _, _>(device, reads, gate, &gain)
            }
        }
    }

    pub mod map {
        //! Where the recurrence holds rows, histories and states. `K` are a chip's key heads and `R` the
        //! value heads of each.

        use crate::primitives::contramap::SwitchConfig;
        use core::marker::PhantomData;

        use crate::tensor::prelude::*;
        use crate::tensor::scalar::Movable;

        use crate::primitives::order::Packets;
        use crate::primitives::{Transport, contramap};

        axes![Past = 3, Tap = 4, Part = 5, Dk = 128, Dv = 128, Pair2 = 2];

        /// Trades slice digit `Sliced` (with `POST` slices inside it) for time digit `Timed`.
        pub struct Exchange<Outer, Sliced, Timed, Kept, Flit, const POST: usize>(
            PhantomData<(Outer, Sliced, Timed, Kept, Flit)>,
        );

        /// The packets of an [`Exchange`].
        type Order<Outer, Sliced, Timed, Kept, Flit> =
            Packets<m![{ Outer }, { Sliced }], Flit, Kept, m![{ Outer }, { Timed }], Flit>;

        impl<Outer: M, Sliced: M, Timed: M, Kept: M, Flit: M, const POST: usize>
            Exchange<Outer, Sliced, Timed, Kept, Flit, POST>
        {
            const ROUTE: SwitchConfig = SwitchConfig::InterTranspose {
                slice1: Sliced::SIZE,
                slice0: POST,
                time0: 1,
            };

            #[inline]
            pub fn run<D, X, C, S, E, To, Into>(
                device: &mut Device,
                source: &DmTensor<D, X, C, S, E>,
            ) -> DmTensor<D, X, C, To, Into>
            where
                D: Movable,
                X: M,
                C: M,
                S: M,
                E: M,
                To: M,
                Into: M,
            {
                contramap::<
                    DmTensor<D, X, C, To, Into>,
                    { Transport::Switch(Tu::Main) },
                    Order<Outer, Sliced, Timed, Kept, Flit>,
                    _,
                >(device, (source.view(), Self::ROUTE))
            }

            /// [`run`](Self::run) into a tensor that the caller keeps.
            #[inline]
            pub fn fill<D, X, C, S, E, To, Into>(
                device: &mut Device,
                source: &DmTensor<D, X, C, S, E>,
                into: &mut DmTensor<D, X, C, To, Into>,
            ) where
                D: Movable,
                X: M,
                C: M,
                S: M,
                E: M,
                To: M,
                Into: M,
            {
                contramap::<
                    DmTensor<D, X, C, To, Into>,
                    { Transport::Switch(Tu::Main) },
                    Order<Outer, Sliced, Timed, Kept, Flit>,
                    _,
                >(device, (source.view(), Self::ROUTE, into.view_mut()));
            }
        }

        /// Broadcasts every slice's pieces along `Moved` (with `POST` slices inside it).
        pub struct Spread<Outer, Moved, Kept, Flit, const POST: usize = 2>(
            PhantomData<(Outer, Moved, Kept, Flit)>,
        );

        impl<Outer: M, Moved: M, Kept: M, Flit: M, const POST: usize>
            Spread<Outer, Moved, Kept, Flit, POST>
        {
            #[inline]
            pub fn run<D, X, C, S, E, To, Into>(
                device: &mut Device,
                source: &DmTensor<D, X, C, S, E>,
            ) -> DmTensor<D, X, C, To, Into>
            where
                D: Movable,
                X: M,
                C: M,
                S: M,
                E: M,
                To: M,
                Into: M,
            {
                type Order<Outer, Moved, Kept, Flit> =
                    Packets<m![{ Outer }, { Moved }], Flit, Kept, Outer, Kept>;
                let route = SwitchConfig::Broadcast1 {
                    slice1: Moved::SIZE,
                    slice0: POST,
                };
                contramap::<
                    DmTensor<D, X, C, To, Into>,
                    { Transport::Switch(Tu::Sub) },
                    Order<Outer, Moved, Kept, Flit>,
                    _,
                >(device, (source.view(), route))
            }
        }

        /// What scales a unit query: `1 / sqrt(Dk)`.
        pub const ROOT: f32 = std::f32::consts::FRAC_1_SQRT_2 / 8.0;

        /// The clusters and the first slice digit split the key heads.
        pub type Cl<K> = m![K / (K / 2)];
        /// A state's slices: two of its key halves for every four values.
        pub type StateSl<K> = m![K % (K / 2) # 4, Dv / 4, Dk / 64];
        pub type StateE<R> = m![R, Dv % 4, Dk % 64];
        /// The states of requests `W` in SRAM, and their queries or keys and values beside them. `V` is
        /// `Dv % 4`, padded where a slice would otherwise hold a part of a flit.
        pub type States<D, X, K, R, W> =
            DmTensor<D, X, Cl<K>, StateSl<K>, m![W, R, Dv % 4, Dk % 64]>;
        pub type Keys<X, K, W> = DmTensor<bf16, X, Cl<K>, StateSl<K>, m![W, Dk % 64]>;
        pub type KeyRegs<X, K, W> = TrfTensor<bf16, X, Cl<K>, StateSl<K>, m![1], m![W, Dk % 64]>;
        pub type Values<D, X, K, R, W, V> = DmTensor<D, X, Cl<K>, StateSl<K>, m![W, R, { V }]>;
        pub type ValueRegs<X, K, R, W, V> = VrfTensor<f32, X, Cl<K>, StateSl<K>, m![W, R, { V }]>;
        /// A state as HBM holds it, in the order its slices store it.
        pub type StateRow<K, R> = m![{ Cl<K> }, { StateSl<K> }, { StateE<R> }];

        pub type Bank<X, Slots, E> = HbmTensor<bf16, X, m![Slots, { E }]>;
        pub type KeyPast<K> = m![Past, K, Dk];
        pub type ValuePast<K, R> = m![Past, K, R, Dv];
        /// Byte offsets of requests' slots in a bank.
        pub type Offsets<X, W> = HbmTensor<i32, X, m![W]>;
        /// The filters of the query, the key and each value head of a key head.
        pub type Filters<X, K> = HbmTensor<bf16, X, m![Part, Tap, K, Dk]>;
    }

    pub mod memory {
        //! What requests keep between steps in every recurrent layer: pools of a runtime number of entries,
        //! an entry a request, each layer's a range after the previous layer's.
        //!
        //! - A pool of the last rows and one of the states, so an entry of each is one run of memory.
        //! - One request's step names its entries by number ([`Seat`]); a step of many moves each request's
        //!   by a byte offset within the layer's range ([`Seats`]).

        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::map::{Dk, Dv, Part, Past, StateRow};
        use crate::primitives::{Entry, Keyed, flat_map};
        use crate::tensor::cache::Pool;
        use crate::tensor::layout::SizeOf;

        /// A request's last rows of every filter: query, key, then the value heads as parts of `K`.
        pub type PastRow<K> = m![Past, Part, K, Dk];
        /// The elements of a part: a query's, a key's or some of the values'.
        pub(crate) type Heads<K> = Symbol<SizeOf<m![K, Dk]>>;
        type Values<K> = Symbol<SizeOf<m![Part, { Heads<K> }]>>;
        pub type States<X, K, R> = Pool<bf16, X, StateRow<K, R>>;
        pub type Rows<X, K> = Pool<bf16, X, PastRow<K>>;

        /// The entries of every recurrent layer on a chip of `K` key heads, each with `R` value heads.
        #[derive(DeviceSend)]
        pub struct Memory<X: M, K: AxisName, R: AxisName> {
            pub rows: Rows<X, K>,
            pub states: States<X, K, R>,
        }

        impl<X: M, K: AxisName, R: AxisName> Memory<X, K, R> {
            /// Bytes one request's recurrent state occupies in a layer, on each chip.
            pub const STATE_BYTES: usize = StateRow::<K, R>::SIZE * bf16::BITS / 8;

            /// Bytes one request's convolution history occupies in a layer, on each chip.
            pub const ROWS_BYTES: usize = PastRow::<K>::SIZE * bf16::BITS / 8;

            /// Bytes one request's entry (state and convolution history) occupies in a layer, on each chip.
            pub const ENTRY_BYTES: usize = Self::STATE_BYTES + Self::ROWS_BYTES;

            /// Maximum entries per layer whose state byte offsets fit the device's signed index range.
            pub const MAX_ENTRIES: usize = (i32::MAX as usize + 1) / Self::STATE_BYTES;
        }

        /// A layer's range of the pools, from entry `first`, and the entry of it that a request reads and
        /// the one it writes.
        pub struct Seat<'a, X: M, K: AxisName, R: AxisName> {
            pub memory: &'a mut Memory<X, K, R>,
            pub first: usize,
            pub read: usize,
            pub write: usize,
        }

        impl<X: M, K: AxisName, R: AxisName> Seat<'_, X, K, R> {
            pub fn state(&self) -> &HbmTensor<bf16, X, StateRow<K, R>> {
                &self.memory.states[self.first + self.read]
            }

            pub fn state_mut(&mut self) -> HbmTensorViewMut<'_, bf16, X, StateRow<K, R>> {
                self.memory.states[self.first + self.write].view_mut()
            }

            /// The last rows of every filter.
            pub fn rows(&self) -> HbmTensorView<'_, bf16, X, PastRow<K>> {
                self.memory.rows[self.first + self.read].view()
            }

            pub fn rows_mut(&mut self) -> HbmTensorViewMut<'_, bf16, X, PastRow<K>> {
                self.memory.rows[self.first + self.write].view_mut()
            }

            /// The last rows of part `part`: the query's or the key's.
            pub fn past(
                &self,
                part: usize,
            ) -> HbmTensorView<'_, bf16, X, m![Past, 1 # Part, K, Dk]> {
                view::tile::<m![Part], 1, _, _>(
                    self.memory.rows[self.first + self.read].view(),
                    part,
                )
            }

            pub fn past_mut(
                &mut self,
                part: usize,
            ) -> HbmTensorViewMut<'_, bf16, X, m![Past, 1 #{!} Part, K, Dk]> {
                view::tile::<m![Part], 1, _, _>(
                    self.memory.rows[self.first + self.write].view_mut(),
                    part,
                )
            }

            /// The last rows of the values, by key head.
            pub(crate) fn values(
                &self,
            ) -> HbmTensorView<'_, bf16, X, m![Past, [K, R, Dv] # ({ Values<K> })]> {
                let rows = self.memory.rows[self.first + self.read].view();
                view::tile_as::<m![Past], m![Part], 3, Heads<K>, m![K, R, Dv], _>(rows, 2)
            }

            pub(crate) fn values_mut(
                &mut self,
            ) -> HbmTensorViewMut<'_, bf16, X, m![Past, [K, R, Dv] #{!} ({ Values<K> })]>
            {
                let rows = self.memory.rows[self.first + self.write].view_mut();
                view::tile_as::<m![Past], m![Part], 3, Heads<K>, m![K, R, Dv], _>(rows, 2)
            }
        }

        /// Byte offsets, within a layer's range, of the entries that requests `W` read and write.
        pub struct Offsets<'a, X: M, W: M> {
            pub read: &'a HbmTensor<i32, X, W>,
            pub write: &'a HbmTensor<i32, X, W>,
        }

        /// A layer's range of the pools, from entry `first`, for a step of many requests.
        pub struct Seats<'a, X: M, K: AxisName, R: AxisName> {
            pub memory: &'a mut Memory<X, K, R>,
            pub first: usize,
        }

        impl<X: M, K: AxisName, R: AxisName> Seats<'_, X, K, R> {
            pub fn read_states<W: M, C: M, S: M, E: M>(
                &self,
                device: &mut Device,
                at: &HbmTensor<i32, X, W>,
            ) -> DmTensor<bf16, X, C, S, E> {
                let entry = Entry::from_pool(&self.memory.states, self.first);
                flat_map::<DmTensor<bf16, X, C, S, E>, (), _>(device, (entry, at))
            }

            /// [`Self::read_states`] into `states`.
            pub fn load_states<W: M, C: M, S: M, E: M>(
                &self,
                device: &mut Device,
                at: &HbmTensor<i32, X, W>,
                states: DmTensorViewMut<'_, bf16, X, C, S, E>,
            ) {
                let entry = Entry::from_pool(&self.memory.states, self.first);
                flat_map::<DmTensor<bf16, X, C, S, E>, (), _>(device, (entry, at, states));
            }

            /// Requests that name one entry write it alike.
            pub fn write_states<W: M, C: M, S: M, E: M>(
                &mut self,
                device: &mut Device,
                at: &HbmTensor<i32, X, W>,
                states: DmTensorView<'_, bf16, X, C, S, E>,
            ) {
                let entry = Entry::from_pool_mut(&mut self.memory.states, self.first);
                flat_map::<HbmTensor<bf16, X, StateRow<K, R>>, Keyed<m![1], StateRow<K, R>>, _>(
                    device,
                    (entry, at, states),
                );
            }

            pub fn load_past<W: M, C: M, S: M, E: M>(
                &self,
                device: &mut Device,
                at: &HbmTensor<i32, X, W>,
                rows: DmTensorViewMut<'_, bf16, X, C, S, E>,
            ) {
                let entry = Entry::from_pool(&self.memory.rows, self.first);
                flat_map::<DmTensor<bf16, X, C, S, E>, (), _>(device, (entry, at, rows));
            }

            /// As [`Self::write_states`].
            pub fn store_past<W: M, C: M, S: M, E: M>(
                &mut self,
                device: &mut Device,
                at: &HbmTensor<i32, X, W>,
                rows: DmTensorView<'_, bf16, X, C, S, E>,
            ) {
                let entry = Entry::from_pool_mut(&mut self.memory.rows, self.first);
                flat_map::<HbmTensor<bf16, X, PastRow<K>>, Keyed<m![1], PastRow<K>>, _>(
                    device,
                    (entry, at, rows),
                );
            }
        }
    }

    pub mod outer {
        //! One token's update of a matrix state: the outer product of its key and residual.

        use crate::primitives::order::Lanes as _;
        use crate::primitives::stage::Stash;
        use crate::tensor::prelude::*;
        use crate::tensor::scalar::Float;

        use crate::primitives::order::{Own, Packets};
        use crate::primitives::{Map, Transport, contramap, map};

        type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

        /// A state plus the outer product of its update.
        pub struct OuterProduct;

        impl OuterProduct {
            /// `state + key * residual` in FP32 in one pass, rounded once.
            pub fn add<In: Float, D: Float, X: M, C: M, S: M, E: M + 'static, K: M, Y: M>(
                device: &mut Device,
                state: &Dm<In, X, C, S, E>,
                key: &VrfTensor<f32, X, C, S, K>,
                residual: &VrfTensor<f32, X, C, S, Y>,
            ) -> Dm<D, X, C, S, E> {
                const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
                map(
                    device,
                    Map::<Dm<D, X, C, S, E>, Own<E>>::on(|x| {
                        // The state waits in the stash while its lanes make the product.
                        let zero = x.stash().and(0.0).fours();
                        zero.add(key).mul(residual).eights().plus(Stash)
                    }),
                    state.view(),
                )
            }

            /// [`add`](Self::add) with the key from data memory.
            pub fn add_loaded<
                In: Float,
                D: Float,
                X: M,
                C: M,
                S: M,
                E: M + 'static,
                K: M + 'static,
                Y: M,
            >(
                device: &mut Device,
                state: &Dm<In, X, C, S, E>,
                key: &Dm<bf16, X, C, S, K>,
                residual: &VrfTensor<f32, X, C, S, Y>,
            ) -> Dm<D, X, C, S, E> {
                let key = contramap::<
                    VrfTensor<f32, X, C, S, K>,
                    { Transport::Direct(Tu::Sub) },
                    Own<K>,
                    _,
                >(device, key.view());
                OuterProduct::add(device, state, &key, residual)
            }

            /// `key[W, K] * residual[W, J, V]`, the key shared over `J`.
            pub fn outer<X: M, C: M, S: M, W: M, J: M, V: M, K: M, Y: M>(
                device: &mut Device,
                key: &Dm<bf16, X, C, S, m![{ W }, { K }]>,
                residual: &VrfTensor<f32, X, C, S, Y>,
            ) -> Dm<f32, X, C, S, m![{ W }, { J }, { V }, { K }]> {
                const { assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8)) };
                type OfKeys<W, J, V, K> =
                    Packets<m![{ W }, { J }, { V }, { K } / 8], m![{ K } % 8]>;
                map(
                    device,
                    Map::<Dm<f32, X, C, S, m![{ W }, { J }, { V }, { K }]>, OfKeys<W, J, V, K>>::on(
                        |x| x.fours().mul(residual).eights(),
                    ),
                    key.view(),
                )
            }
        }
    }

    pub mod prefill {
        //! Chunked 32-row WY block-doubling prefill for 32, 256, and 1024 tokens.
        //!
        //! A prompt may end inside any of them. The rows past its end write nothing and decay nothing, so
        //! the state passes through them, and the filters' history is gathered from the rows before the
        //! end.

        use crate::tensor::dm;
        use crate::tensor::hbm;
        use crate::tensor::layout::Cells;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::arithmetic::Pointwise;
        use super::super::axis::AxisSum;
        use super::super::ffn::Output;
        use super::super::ffn::few::Chips;
        use super::super::ffn::map::Weights;
        use super::super::ffn::paired::{OutWeights, PairedRows};
        use super::super::quantized::RowsQuantized;
        use super::super::transpose::Transpose;
        use super::map::{Cl, Dk, Dv, Exchange, Filters, Part, Past, Spread, Tap};
        use super::memory::Seat;
        use super::proj::{DeltaProjection, ValueGate256, VzOut256};
        use super::wy::{
            Blk2, Blk4, Blk8, BlockSolve, Decaying, Ext35, F384, H8, HistQkDm, HistVDm, K4,
            KdSrcSl, KqSrcSl, Ks96, Lot1, Lot4, Lot8, Lot16, Lot32, Lot48, One, QkBlk, QkPrep, R8,
            Sq, StateBurst, StateLoop, Sub4, T4, Taps20, TileLoop, U,
        };
        pub use super::wy::{
            LoopSl, LoopSl8, OneSetupSl, SetupSl8, T, WaveSetupSl, WyMasks, WyMasksHbm, WyScalarDm,
        };
        use crate::primitives::contract::product;
        use crate::primitives::contramap::LocalFirst;
        use crate::primitives::contramap::moves::{dma, fill, hold, put, switch_hold};
        use crate::primitives::{Keyed, Transport, contramap, flat_map};

        /// The byte offsets of a prompt's last rows among those that a form keeps.
        pub type TailHbm<X> = HbmTensor<i32, X, m![Past]>;
        pub type WyCodes256<X, K> =
            HbmTensor<f8e4m3, X, m![Lot8 / 4, K, F384 / 96, Lot8 % 4, T, F384 % 96]>;
        pub type WyScales256<X> = HbmTensor<f32, X, m![Lot8, T]>;
        pub type WyCodes1k<X, K> = HbmTensor<
            f8e4m3,
            X,
            Pair<Symbol<Blk8>, m![{ Cl<K> }, K % (K / 2), K4, Sub4, T4, R8, Ks96]>,
        >;
        pub type WyScales1k<X> = HbmTensor<f32, X, Pair<Symbol<Blk2>, m![Lot16, T4, R8]>>;

        /// Inputs for 32-row chunked prefill (`live <= 32`).
        pub struct P32Inputs<'a, X: M, K: AxisName, R: AxisName> {
            pub qkv: HbmTensor<bf16, X, m![T, Part, K, Dk]>,
            pub z: &'a HbmTensor<bf16, X, m![T, K, R, Dv]>,
            pub beta: &'a HbmTensor<bf16, X, m![T, K, R]>,
            pub decay: &'a HbmTensor<f32, X, m![T, K, R]>,
            pub live: &'a HbmTensor<f32, X, m![T]>,
            pub tail_qk: &'a TailHbm<X>,
            pub tail_v: &'a TailHbm<X>,
            pub conv_w: &'a Filters<X, K>,
            pub gate_w: &'a HbmTensor<bf16, X, m![Dv]>,
            pub inv_sqrt: &'a WyScalarDm<X, K, OneSetupSl<K, R>>,
            pub neg_one: &'a WyScalarDm<X, K, OneSetupSl<K, R>>,
            pub masks: &'a WyMasks<X, K, OneSetupSl<K, R>>,
        }

        pub struct Front256<K: AxisName> {
            qk_w: DmTensor<
                f32,
                Chips,
                Cl<K>,
                m![K % (K / 2), Dk / 32, Lot8, QkBlk],
                m![Tap, Dk % 32],
            >,
            q_hist: HistQkDm<Chips, K>,
            k_hist: HistQkDm<Chips, K>,
        }

        /// Inputs for 256-row prefill (`8` lots of 32), at least three of them live.
        pub struct P256Inputs<'a, X: M, K: AxisName, R: AxisName> {
            pub qk: &'a HbmTensor<bf16, X, m![Lot8, T, QkBlk, K, Dk]>,
            pub passes: [ValueGate256; 2],
            pub beta: &'a HbmTensor<bf16, X, m![Lot8, T, K, R]>,
            pub decay: &'a HbmTensor<f32, X, m![Lot8, T, K, R]>,
            pub live: &'a HbmTensor<f32, X, m![Lot8, T]>,
            pub tail_qk: &'a TailHbm<X>,
            pub tail_v: &'a TailHbm<X>,
            pub conv_w: &'a Filters<X, K>,
            pub front: Front256<K>,
            pub gate_w: &'a HbmTensor<bf16, X, m![Dv]>,
            pub inv_sqrt: &'a WyScalarDm<X, K, SetupSl8<K, R>>,
            pub neg_one: &'a WyScalarDm<X, K, SetupSl8<K, R>>,
            pub masks: &'a WyMasks<X, K, SetupSl8<K, R>>,
        }

        /// Inputs for 1024-row prefill (`2` waves of `16` lots), at least three rows of them live.
        pub struct P1kInputs<'a, X: M, K: AxisName, R: AxisName> {
            pub q: HbmTensor<bf16, X, m![Blk4, Lot8, T, K, Dk]>,
            pub k: HbmTensor<bf16, X, m![Blk4, Lot8, T, K, Dk]>,
            pub v: HbmTensor<bf16, X, m![Blk4, Lot8, T, K, R, Dv]>,
            pub z: HbmTensor<bf16, X, m![Blk4, Lot8, T, K, R, Dv]>,
            pub beta: HbmTensor<bf16, X, m![Blk2, Lot16, T, K, R]>,
            pub decay: HbmTensor<f32, X, m![Blk2, Lot16, T, K, R]>,
            pub live: &'a HbmTensor<f32, X, m![Blk2, Lot16, T]>,
            pub tail_qk: &'a TailHbm<X>,
            pub tail_v: &'a TailHbm<X>,
            pub conv_w: &'a Filters<X, K>,
            pub gate_w: &'a HbmTensor<bf16, X, m![Dv]>,
            pub inv_sqrt: &'a HbmTensor<f32, X, m![1 # 8]>,
            pub neg_one: &'a HbmTensor<f32, X, m![1 # 8]>,
            pub masks: &'a WyMasks<X, K, WaveSetupSl<K, R>>,
        }

        /// A prompt chunk solved block by block.
        pub struct ChunkSolve;

        impl ChunkSolve {
            #[inline]
            pub fn front_256<K: AxisName, R: AxisName>(
                device: &mut Device,
                conv_w: &Filters<Chips, K>,
                seat: &Seat<'_, Chips, K, R>,
            ) -> Front256<K> {
                Front256 {
                    qk_w: BlockSolve::qk_taps::<Chips, K, m![K % (K / 2), Dk / 32, Lot8, QkBlk]>(
                        device, conv_w,
                    ),
                    q_hist: ChunkSolve::load_history(device, seat, 0),
                    k_hist: ChunkSolve::load_history(device, seat, 1),
                }
            }

            #[inline]
            fn load_history<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                seat: &Seat<'_, X, K, R>,
                part: usize,
            ) -> HistQkDm<X, K> {
                dma(device, seat.past(part))
            }

            #[inline]
            fn load_state<X: M + 'static, K: AxisName, R: AxisName, Sl: M + 'static>(
                device: &mut Device,
                seat: &Seat<'_, X, K, R>,
            ) -> StateLoop<bf16, X, K, Sl> {
                let burst: StateBurst<X, K, R> = dma(device, seat.state());
                dma(device, &burst)
            }

            #[inline]
            fn store_state<X: M + 'static, K: AxisName, R: AxisName, Sl: M + 'static>(
                device: &mut Device,
                seat: &mut Seat<'_, X, K, R>,
                state_f: StateLoop<f32, X, K, Sl>,
            ) {
                let b: StateLoop<bf16, X, K, Sl> =
                    Pointwise::cast::<_, bf16, _, _, _, _>(device, &state_f);
                drop(state_f);
                let burst: StateBurst<X, K, R> = dma(device, &b);
                drop(b);
                put(device, burst.view(), seat.state_mut());
            }

            #[inline]
            fn paste_ext<X: M + 'static, C: M + 'static, S: Cells, Chan: Cells>(
                device: &mut Device,
                prev: DmTensor<bf16, X, C, S, m![Past, { Chan }]>,
                cur: DmTensor<bf16, X, C, S, m![T, { Chan }]>,
            ) -> DmTensor<bf16, X, C, S, m![Ext35, { Chan }]> {
                let mut ext = dm::<bf16, X, C, S, m![Ext35, { Chan }]>();
                let prev: DmTensor<bf16, X, C, S, m![Ext35 = 3, { Chan }]> = view::relabel(prev);
                let cur: DmTensor<bf16, X, C, S, m![Ext35 = 32, { Chan }]> = view::relabel(cur);
                fill(
                    device,
                    prev.view(),
                    view::tile::<m![Ext35], 3, m![Ext35 = 3 #{!} Ext35, { Chan }], _>(
                        ext.view_mut(),
                        0,
                    ),
                );
                fill(
                    device,
                    cur.view(),
                    view::tile::<m![Ext35], 32, m![Ext35 = 32 #{!} Ext35, { Chan }], _>(
                        ext.view_mut(),
                        3,
                    ),
                );
                ext
            }

            /// Up to 32 tokens of one request (single lot), keeping `v3-r3` burst-gather before HBM store.
            #[inline]
            pub fn solve_32<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                inp: P32Inputs<'_, X, K, R>,
                seat: &mut Seat<'_, X, K, R>,
            ) -> HbmTensor<bf16, X, m![T, K, R, Dv]> {
                type QkConvSl<K> = m![K % (K / 2), QkBlk, Dk / 32, 1 # 8];
                type VConvSl<K> = m![K % (K / 2), Dv / 16, 1 # 8];
                type L2Sl<K> = m![K % (K / 2), QkBlk, Lot1 # 8, T / 8];
                type SetupSl<K, R> = OneSetupSl<K, R>;
                type GateSl<K> = m![K % (K / 2), T / 4, 1 # 8];

                let qk_w = BlockSolve::qk_taps::<X, K, QkConvSl<K>>(device, inp.conv_w);
                let inv_sc: VrfTensor<f32, X, Cl<K>, SetupSl<K, R>, m![1 # 8]> =
                    hold(device, inp.inv_sqrt);
                let neg_one: VrfTensor<f32, X, Cl<K>, SetupSl<K, R>, m![1 # 8]> =
                    hold(device, inp.neg_one);
                let qkv_20: HbmTensor<bf16, X, m![T, Taps20, Blk2, Dk]> = view::relabel(inp.qkv);
                let mut qk_h = hbm::<bf16, X, m![T, Taps20 = 8, Blk2, Dk]>();
                put(
                    device,
                    view::tile::<m![Taps20], 8, m![T, Taps20 = 8 # Taps20, Blk2, Dk], _>(
                        qkv_20.view(),
                        0,
                    ),
                    qk_h.view_mut(),
                );
                let qk_h: HbmTensor<bf16, X, m![T, QkBlk, K, Dk]> = view::relabel(qk_h);
                let qk_cur: DmTensor<bf16, X, Cl<K>, QkConvSl<K>, m![T, Dk % 32]> =
                    dma(device, &qk_h);
                drop(qk_h);
                let mut v_h = hbm::<bf16, X, m![T, Taps20 = 12, Blk2, Dk]>();
                put(
                    device,
                    view::tile::<m![Taps20], 12, m![T, Taps20 = 12 # Taps20, Blk2, Dk], _>(
                        qkv_20.view(),
                        8,
                    ),
                    v_h.view_mut(),
                );
                drop(qkv_20);
                let v_h: HbmTensor<bf16, X, m![T, K, R, Dv]> = view::relabel(v_h);
                let v_cur: DmTensor<bf16, X, Cl<K>, VConvSl<K>, m![T, R, Dv % 16]> =
                    dma(device, &v_h);
                drop(v_h);
                let (q_hist, k_hist) = (
                    ChunkSolve::load_history(device, seat, 0),
                    ChunkSolve::load_history(device, seat, 1),
                );
                let mut qk_prev = dm::<bf16, X, Cl<K>, QkConvSl<K>, m![Past, Dk % 32]>();
                fill(
                    device,
                    q_hist.view(),
                    qk_prev
                        .view_mut()
                        .slice_tile::<m![QkBlk], 1, m![K % (K / 2), 1 #{!} QkBlk, Dk / 32, 1 # 8]>(
                            0,
                        ),
                );
                fill(
                    device,
                    k_hist.view(),
                    qk_prev
                        .view_mut()
                        .slice_tile::<m![QkBlk], 1, m![K % (K / 2), 1 #{!} QkBlk, Dk / 32, 1 # 8]>(
                            1,
                        ),
                );
                drop((q_hist, k_hist));
                let qk_ext = ChunkSolve::paste_ext(device, qk_prev, qk_cur);
                // Burst-gather >= 64B before HBM write so writes do not trigger RMW bursts.
                type QkBurst<X, K> =
                    DmTensor<bf16, X, Cl<K>, m![Ext35 # 64, QkBlk, 1 # 2], m![K % (K / 2), Dk]>;
                let qk_burst: QkBurst<X, K> = dma(device, &qk_ext);
                let qk_ext_rows: HbmTensor<bf16, X, m![Ext35, QkBlk, K, Dk]> =
                    dma(device, &qk_burst);
                drop(qk_burst);
                let qk_silu = BlockSolve::conv_silu(device, &qk_ext, &qk_w);
                drop((qk_ext, qk_w));
                let qk_l2: DmTensor<bf16, X, Cl<K>, L2Sl<K>, m![T % 8, Dk]> = dma(device, &qk_silu);
                drop(qk_silu);
                let qk_norm = BlockSolve::unit_qk(device, &qk_l2);
                drop(qk_l2);

                let (beta_w, decay_w) = BlockSolve::prep_ba::<X, K, R, Lot1, SetupSl<K, R>>(
                    device,
                    inp.beta.view(),
                    inp.decay.view(),
                    Some(inp.live.view()),
                );
                let k_one: DmTensor<
                    bf16,
                    X,
                    Cl<K>,
                    m![K % (K / 2), 1 # 2, Lot1 # 8, T / 8],
                    m![T % 8, Dk],
                > = dma(
                    device,
                    qk_norm
                        .view()
                        .slice_tile::<m![QkBlk], 1, m![K % (K / 2), 1 # QkBlk, Lot1 # 8, T / 8]>(1),
                );
                let k_one: DmTensor<
                    bf16,
                    X,
                    Cl<K>,
                    m![K % (K / 2), 1 # 2, Lot1 # 8, U / 8],
                    m![U % 8, Dk],
                > = view::relabel(k_one);
                let k_bcast: DmTensor<
                    bf16,
                    X,
                    Cl<K>,
                    m![K % (K / 2), 2, Lot1 # 8, U / 8],
                    m![U % 8, Dk],
                > = dma(device, &k_one);
                drop(k_one);
                let k_bcast: DmTensor<
                    bf16,
                    X,
                    Cl<K>,
                    m![K % (K / 2), QkBlk, Lot1 # 8, U / 8],
                    m![U % 8, Dk],
                > = view::relabel(k_bcast);
                let k_trf: TrfTensor<bf16, X, Cl<K>, L2Sl<K>, m![U % 8], Pair<m![U / 8], m![Dk]>> =
                    switch_hold(device, &k_bcast);
                drop(k_bcast);
                let qk_scores: DmTensor<f32, X, Cl<K>, L2Sl<K>, m![T % 8, U]> =
                    product(device, (&k_trf, &qk_norm));
                drop(k_trf);
                let pick_sq = |device: &mut Device, idx: usize| -> Sq<f32, X, K, SetupSl<K, R>> {
                    let s: DmTensor<f32, X, Cl<K>, m![K % (K / 2), 4, Lot1 # 8, 1 # 2], m![T, U]> = dma(
                        device,
                        qk_scores
                            .view()
                            .slice_tile::<m![QkBlk], 1, m![K % (K / 2), 1 # QkBlk, Lot1 # 8, T / 8]>(idx),
                    );
                    view::relabel(s)
                };
                let (qkt_raw, kkt) = (pick_sq(device, 0), pick_sq(device, 1));
                drop(qk_scores);
                let qkt: Sq<f32, X, K, SetupSl<K, R>> = Pointwise::mul(device, (&qkt_raw, &inv_sc));
                drop(qkt_raw);
                let pick_qk =
                    |device: &mut Device,
                     idx: usize|
                     -> DmTensor<bf16, X, Cl<K>, SetupSl<K, R>, m![T, Dk]> {
                        let s: DmTensor<bf16, X, Cl<K>, m![K % (K / 2), 4, Lot1 # 8, 1 # 2], m![T, Dk]> = dma(
                        device,
                        qk_norm
                            .view()
                            .slice_tile::<m![QkBlk], 1, m![K % (K / 2), 1 # QkBlk, Lot1 # 8, T / 8]>(idx),
                    );
                        view::relabel(s)
                    };
                let (q_raw, k_setup) = (pick_qk(device, 0), pick_qk(device, 1));
                drop(qk_norm);

                let QkPrep {
                    eg,
                    ls_sq,
                    m_b,
                    kbg_b,
                    qg,
                    kd_b,
                    beta_w,
                } = Decaying::of(
                    device,
                    (qkt, kkt),
                    (q_raw, k_setup),
                    (beta_w, decay_w),
                    inp.masks,
                )
                .scale(device, (&inv_sc, &neg_one), inp.masks);
                let p_eg_b: DmTensor<f32, X, Cl<K>, m![K % (K / 2), R # 4, 16], m![1 # 8]> =
                    dma(device, &eg);
                let p_eg: DmTensor<f32, X, Cl<K>, LoopSl<K, R>, m![1 # 8]> = view::relabel(p_eg_b);
                drop(eg);
                let v_hist: HistVDm<X, K, R> = dma(device, seat.values());
                let v_prev: DmTensor<bf16, X, Cl<K>, VConvSl<K>, m![Past, R, Dv % 16]> =
                    dma(device, &v_hist);
                drop(v_hist);
                let blocks = BlockSolve::solve_blocks(device, &m_b, inp.masks);
                drop(m_b);
                let blocks = BlockSolve::merge_blocks(device, blocks, &inp.masks.merges[0]);
                let v_ext = ChunkSolve::paste_ext(device, v_prev, v_cur);
                // Burst-gather >= 64B before HBM write so writes do not trigger RMW bursts.
                type VBurst<X, K, R> =
                    DmTensor<bf16, X, Cl<K>, m![Ext35 # 64, K % (K / 2)], m![R, Dv]>;
                let v_burst: VBurst<X, K, R> = dma(device, &v_ext);
                let v_ext_rows: HbmTensor<bf16, X, m![Ext35, K, R, Dv]> = dma(device, &v_burst);
                drop(v_burst);
                let v_w_b: DmTensor<bf16, X, Cl<K>, VConvSl<K>, m![Tap, R, Dv % 16]> =
                    BlockSolve::value_taps::<_, _, R, _, _>(device, inp.conv_w);
                let v_w_f: DmTensor<f32, X, Cl<K>, VConvSl<K>, m![Tap, R, Dv % 16]> =
                    Pointwise::cast::<_, f32, _, _, _, _>(device, &v_w_b);
                drop(v_w_b);
                let blocks = BlockSolve::merge_blocks(device, blocks, &inp.masks.merges[1]);
                let p_qg: DmTensor<bf16, X, Cl<K>, KqSrcSl<K, R>, m![T % 8, One, Dk]> =
                    dma(device, &qg);
                drop(qg);
                let p_kd: DmTensor<bf16, X, Cl<K>, KdSrcSl<K, R>, m![Dk % 8, One, T]> =
                    dma(device, &kd_b);
                drop(kd_b);
                let w_mat = BlockSolve::merge_blocks(device, blocks, &inp.masks.merges[2]).w;

                let kbg_trf: TrfTensor<
                    bf16,
                    X,
                    Cl<K>,
                    SetupSl<K, R>,
                    m![Dk % 8],
                    Pair<m![Dk / 8], m![U]>,
                > = hold(device, &kbg_b);
                drop(kbg_b);
                let kcd_neg: DmTensor<bf16, X, Cl<K>, SetupSl<K, R>, m![T, Dk]> =
                    product(device, (&kbg_trf, &w_mat));
                drop(kbg_trf);
                let p_kcd: DmTensor<bf16, X, Cl<K>, KqSrcSl<K, R>, m![T % 8, One, Dk]> =
                    dma(device, &kcd_neg);
                drop(kcd_neg);
                let v_silu = BlockSolve::conv_silu(device, &v_ext, &v_w_f);
                drop((v_ext, v_w_f));
                let s_bf16 = ChunkSolve::load_state::<X, K, R, LoopSl<K, R>>(device, seat);
                let v_setup: DmTensor<bf16, X, Cl<K>, SetupSl<K, R>, m![T, Dv]> =
                    dma(device, &v_silu);
                drop(v_silu);
                let beta_vrf: VrfTensor<f32, X, Cl<K>, SetupSl<K, R>, m![T]> =
                    hold(device, &beta_w);
                drop(beta_w);
                let u_setup =
                    BlockSolve::project_u::<_, _, _, m![Dv]>(device, &v_setup, &beta_vrf, &w_mat);
                drop((v_setup, beta_vrf, w_mat));
                let p_u: TileLoop<f32, X, K, LoopSl<K, R>> = dma(device, &u_setup);
                drop(u_setup);

                let v_next = flat_map::<HistVDm<X, K, R>, Keyed<m![Ext35], m![K, R, Dv]>, _>(
                    device,
                    (&v_ext_rows, inp.tail_v),
                );
                drop(v_ext_rows);
                put(device, v_next.view(), seat.values_mut());
                drop(v_next);
                let state_f: StateLoop<f32, X, K, LoopSl<K, R>> =
                    Pointwise::cast::<_, f32, _, _, _, _>(device, &s_bf16);
                let u_vrf: VrfTensor<f32, X, Cl<K>, LoopSl<K, R>, m![One, Dv % 8, T]> =
                    hold(device, &p_u);
                let eg_vrf: VrfTensor<f32, X, Cl<K>, LoopSl<K, R>, m![1 # 8]> = hold(device, &p_eg);
                let (state_fin, w_b, go_b) = BlockSolve::step::<X, K, R, LoopSl<K, R>>(
                    device,
                    (state_f, s_bf16),
                    p_kcd.view(),
                    u_vrf,
                    p_qg.view(),
                    p_kd.view(),
                    eg_vrf,
                );
                drop((p_kcd, p_u, p_qg, p_kd, p_eg));

                let z_dm: DmTensor<bf16, X, Cl<K>, GateSl<K>, Pair<m![T % 4, R], m![Dv]>> =
                    dma(device, inp.z);
                let gain: DmTensor<bf16, X, Cl<K>, m![1 # 256], m![Dv]> = dma(device, inp.gate_w);
                let gain: DmTensor<f32, X, Cl<K>, m![1 # 256], m![Dv]> =
                    Pointwise::cast::<_, f32, _, _, _, _>(device, &gain);
                let gain: VrfTensor<f32, X, Cl<K>, GateSl<K>, m![Dv]> = switch_hold(device, &gain);
                let w_col: DmTensor<bf16, X, Cl<K>, SetupSl<K, R>, m![Dv, T]> = dma(device, &w_b);
                let go_col: DmTensor<bf16, X, Cl<K>, SetupSl<K, R>, m![Dv, T]> = dma(device, &go_b);
                drop((w_b, go_b));
                ChunkSolve::store_state(device, seat, state_fin);

                type QkTail<X, K> = DmTensor<bf16, X, Cl<K>, QkConvSl<K>, m![Past, Dk % 32]>;
                let qk_last = flat_map::<QkTail<X, K>, Keyed<m![Ext35], m![QkBlk, K, Dk]>, _>(
                    device,
                    (&qk_ext_rows, inp.tail_qk),
                );
                drop(qk_ext_rows);
                put(
                    device,
                    qk_last
                        .view()
                        .slice_tile::<m![QkBlk], 1, m![K % (K / 2), 1 # QkBlk, Dk / 32, 1 # 8]>(0),
                    seat.past_mut(0),
                );
                put(
                    device,
                    qk_last
                        .view()
                        .slice_tile::<m![QkBlk], 1, m![K % (K / 2), 1 # QkBlk, Dk / 32, 1 # 8]>(1),
                    seat.past_mut(1),
                );
                drop(qk_last);

                let o_b = BlockSolve::intra::<_, _, _, m![Dv]>(device, &ls_sq, w_col, go_col);
                drop(ls_sq);
                let h_dm: DmTensor<bf16, X, Cl<K>, GateSl<K>, Pair<m![T % 4, R], m![Dv]>> =
                    dma(device, &o_b);
                drop(o_b);
                let gated =
                    BlockSolve::gate_norm::<_, _, _, _, m![T % 4]>(device, &h_dm, &z_dm, &gain);
                drop((h_dm, z_dm, gain));
                dma(device, &gated)
            }

            /// 256 tokens of one request (`8` lots of 32), overlapping `v`/`z` flushes and `out_weights`.
            #[inline]
            pub fn solve_256<K: AxisName, R: AxisName>(
                device: &mut Device,
                inp: P256Inputs<'_, Chips, K, R>,
                seat: &mut Seat<'_, Chips, K, R>,
                output: &Weights<Output, Chips>,
            ) -> (WyCodes256<Chips, K>, WyScales256<Chips>, OutWeights) {
                type X = Chips;
                type QkConvSl<K> = m![K % (K / 2), Dk / 32, Lot8, QkBlk];
                type ScoreSl<K> = m![K % (K / 2), T / 8, Lot8, QkBlk];
                type VConvSl<K> = m![K % (K / 2), Dv % 64 / 16, Lot8, Dv / 64];
                type VSetupSl<K, R> = m![K % (K / 2), R # 4, Lot8, Dv / 64];
                type SetupSl<K, R> = SetupSl8<K, R>;
                type GateSl<K> = m![K % (K / 2), Lot8, T / 4];

                let Front256 {
                    qk_w,
                    q_hist,
                    k_hist,
                } = inp.front;
                let inv_sc: VrfTensor<f32, X, Cl<K>, SetupSl<K, R>, m![1 # 8]> =
                    hold(device, inp.inv_sqrt);
                let neg_one: VrfTensor<f32, X, Cl<K>, SetupSl<K, R>, m![1 # 8]> =
                    hold(device, inp.neg_one);
                let qk_cur: DmTensor<bf16, X, Cl<K>, QkConvSl<K>, m![T, Dk % 32]> =
                    dma(device, inp.qk);
                type QkHFlat<X, K> = DmTensor<
                    bf16,
                    X,
                    Cl<K>,
                    m![K % (K / 2), QkBlk, Dk / 32, 1 # 8],
                    m![Lot8, Past, Dk % 32],
                >;
                let qk_tails_t: DmTensor<bf16, X, Cl<K>, QkConvSl<K>, m![T = 3, Dk % 32]> = dma(
                    device,
                    view::tile::<m![T], 3, m![T = 3 # T, Dk % 32], _>(qk_cur.view(), 29),
                );
                let qk_tails: DmTensor<bf16, X, Cl<K>, QkConvSl<K>, m![Past, Dk % 32]> =
                    view::relabel(qk_tails_t);
                let qk_tails: QkHFlat<X, K> = dma(device, &qk_tails);
                type QkTail<X, K> = DmTensor<
                    bf16,
                    X,
                    Cl<K>,
                    m![K % (K / 2), QkBlk, Dk / 32, 1 # 8],
                    m![Past, Dk % 32],
                >;
                let qk_last = flat_map::<QkTail<X, K>, Keyed<m![Lot8, T], m![QkBlk, K, Dk]>, _>(
                    device,
                    (inp.qk, inp.tail_qk),
                );
                let mut qk_pf = QkHFlat::<X, K>::new();
                fill(
                    device,
                    q_hist.view(),
                    view::tile::<m![Lot8], 1, m![1 #{!} Lot8, Past, Dk % 32], _>(
                        qk_pf
                            .view_mut()
                            .slice_tile::<m![QkBlk], 1, m![K % (K / 2), 1 #{!} QkBlk, Dk / 32, 1 # 8]>(0),
                        0,
                    ),
                );
                fill(
                    device,
                    k_hist.view(),
                    view::tile::<m![Lot8], 1, m![1 #{!} Lot8, Past, Dk % 32], _>(
                        qk_pf
                            .view_mut()
                            .slice_tile::<m![QkBlk], 1, m![K % (K / 2), 1 #{!} QkBlk, Dk / 32, 1 # 8]>(1),
                        0,
                    ),
                );
                drop((q_hist, k_hist));
                let qp4: DmTensor<
                    bf16,
                    X,
                    Cl<K>,
                    m![K % (K / 2), QkBlk, Dk / 32, 1 # 8],
                    m![Lot8 = 4, Past, Dk % 32],
                > = dma(
                    device,
                    view::tile::<m![Lot8], 4, m![Lot8 = 4 # Lot8, Past, Dk % 32], _>(
                        qk_tails.view(),
                        0,
                    ),
                );
                fill(
                    device,
                    qp4.view(),
                    view::tile::<m![Lot8], 4, m![Lot8 = 4 #{!} Lot8, Past, Dk % 32], _>(
                        qk_pf.view_mut(),
                        1,
                    ),
                );
                drop(qp4);
                let mut cp_qk = |device: &mut Device, i: usize| {
                    fill(
                        device,
                        view::tile::<m![Lot8], 1, m![1 # Lot8, Past, Dk % 32], _>(
                            qk_tails.view(),
                            i,
                        ),
                        view::tile::<m![Lot8], 1, m![1 #{!} Lot8, Past, Dk % 32], _>(
                            qk_pf.view_mut(),
                            i + 1,
                        ),
                    );
                };
                cp_qk(device, 4);
                cp_qk(device, 5);
                cp_qk(device, 6);
                drop(qk_tails);
                let qk_prev: DmTensor<bf16, X, Cl<K>, QkConvSl<K>, m![Past, Dk % 32]> =
                    dma(device, &qk_pf);
                drop(qk_pf);
                let qk_ext = ChunkSolve::paste_ext(device, qk_prev, qk_cur);
                let qk_silu = BlockSolve::conv_silu(device, &qk_ext, &qk_w);
                drop((qk_ext, qk_w));
                let qk_l2: DmTensor<bf16, X, Cl<K>, ScoreSl<K>, m![T % 8, Dk]> =
                    dma(device, &qk_silu);
                drop(qk_silu);
                let qk_norm = BlockSolve::unit_qk(device, &qk_l2);
                drop(qk_l2);

                let [vg0, vg1] = inp.passes;
                let mut v_out = VzOut256::new();
                let (beta_w, decay_w) = BlockSolve::prep_ba::<X, K, R, Lot8, SetupSl<K, R>>(
                    device,
                    inp.beta.view(),
                    inp.decay.view(),
                    Some(inp.live.view()),
                );
                type ByRowsSl<K, R> = m![K % (K / 2), R # 4, Lot8, QkBlk];
                type LotQk<X, K, R> = DmTensor<bf16, X, Cl<K>, SetupSl<K, R>, m![QkBlk, T, Dk]>;
                type LotScores<X, K, R> = DmTensor<f32, X, Cl<K>, SetupSl<K, R>, m![QkBlk, T, U]>;
                let values = DeltaProjection::take_values(device, vg0);
                // Every four slices hold all rows of a lot, and then every two those of its queries and
                // keys.
                type Alike<K, Last> = Pair<m![K % (K / 2), 4, Lot8], Last>;
                let rows_mid: DmTensor<bf16, X, Cl<K>, Alike<K, m![QkBlk]>, m![T, Dk]> =
                    Spread::<m![T % 8, Dk / 16], m![T / 8], m![Dk % 16], m![Dk % 16], 16>::run(
                        device, &qk_norm,
                    );
                let rows_all: DmTensor<bf16, X, Cl<K>, Alike<K, m![2]>, m![QkBlk, T, Dk]> =
                    Spread::<m![T, Dk / 16], m![QkBlk], m![Dk % 16], m![Dk % 16], 1>::run(
                        device, &rows_mid,
                    );
                drop(rows_mid);
                let gp0 = DeltaProjection::flush_values(device, values, 0, &mut v_out);
                let keys = view::relabel::<
                    DmTensorView<_, X, Cl<K>, Alike<K, m![2]>, m![1 # QkBlk, U, Dk]>,
                    _,
                >(view::tile::<m![QkBlk], 1, m![1 # QkBlk, T, Dk], _>(
                    rows_all.view(),
                    1,
                ));
                let keys = view::relabel::<DmTensorView<_, X, Cl<K>, ScoreSl<K>, m![U, Dk]>, _>(
                    keys.unpad::<m![U, Dk]>(),
                );
                let k_trf: TrfTensor<
                    bf16,
                    X,
                    Cl<K>,
                    ScoreSl<K>,
                    m![U % 8],
                    Pair<m![U / 8], m![Dk]>,
                > = hold(device, keys);
                let qk_scores: DmTensor<f32, X, Cl<K>, ScoreSl<K>, m![T % 8, U]> =
                    product(device, (&k_trf, &qk_norm));
                drop((k_trf, qk_norm));
                let sc_mid: DmTensor<f32, X, Cl<K>, ByRowsSl<K, R>, m![T, U]> =
                    Spread::<m![T % 8, U / 8], m![T / 8], m![U % 8], m![U % 8], 16>::run(
                        device, &qk_scores,
                    );
                drop(qk_scores);
                let sc_all: LotScores<X, K, R> =
                    Spread::<m![T, U / 8], m![QkBlk], m![U % 8], m![U % 8], 1>::run(
                        device, &sc_mid,
                    );
                drop(sc_mid);
                let rows_all: LotQk<X, K, R> = view::relabel(rows_all);
                let pick_sq = |device: &mut Device, idx: usize| -> Sq<f32, X, K, SetupSl<K, R>> {
                    contramap::<Sq<f32, X, K, SetupSl<K, R>>, { Transport::Direct(Tu::Main) }, (), _>(
                        device,
                        view::tile::<m![QkBlk], 1, m![1 # QkBlk, T, U], _>(sc_all.view(), idx)
                            .unpad::<m![T, U]>(),
                    )
                };
                let pick_qk =
                    |device: &mut Device,
                     idx: usize|
                     -> DmTensor<bf16, X, Cl<K>, SetupSl<K, R>, m![T, Dk]> {
                        contramap::<
                            DmTensor<bf16, X, Cl<K>, SetupSl<K, R>, m![T, Dk]>,
                            { Transport::Direct(Tu::Main) },
                            (),
                            _,
                        >(
                            device,
                            view::tile::<m![QkBlk], 1, m![1 # QkBlk, T, Dk], _>(
                                rows_all.view(),
                                idx,
                            )
                            .unpad::<m![T, Dk]>(),
                        )
                    };
                let (qkt_raw, q_raw) = (pick_sq(device, 0), pick_qk(device, 0));
                let (kkt, k_setup) = (pick_sq(device, 1), pick_qk(device, 1));
                drop((sc_all, rows_all));
                let qkt: Sq<f32, X, K, SetupSl<K, R>> = Pointwise::mul(device, (&qkt_raw, &inv_sc));
                drop(qkt_raw);

                let decaying = Decaying::of(
                    device,
                    (qkt, kkt),
                    (q_raw, k_setup),
                    (beta_w, decay_w),
                    inp.masks,
                );
                // The other half's values move behind the exponentials.
                let values = DeltaProjection::take_values(device, vg1);
                let gp1 = DeltaProjection::flush_values(device, values, 1, &mut v_out);
                let v_h: HbmTensor<bf16, X, m![Lot8, T, K, R, Dv]> = view::relabel(v_out);
                let v_cur: DmTensor<bf16, X, Cl<K>, VConvSl<K>, m![T, R, Dv % 16]> =
                    dma(device, &v_h);
                let QkPrep {
                    eg,
                    ls_sq,
                    m_b,
                    kbg_b,
                    qg,
                    kd_b,
                    beta_w,
                } = decaying.scale(device, (&inv_sc, &neg_one), inp.masks);
                let p_eg_b: DmTensor<f32, X, Cl<K>, m![K % (K / 2), R # 4, 16], m![Lot8, 1 # 8]> =
                    dma(device, &eg);
                let p_eg: DmTensor<f32, X, Cl<K>, LoopSl8<K, R>, m![Lot8, 1 # 8]> =
                    view::relabel(p_eg_b);
                drop(eg);
                let p_qg: DmTensor<
                    bf16,
                    X,
                    Cl<K>,
                    KqSrcSl<K, R>,
                    Pair<m![Lot8], m![T % 8, One, Dk]>,
                > = dma(device, &qg);
                drop(qg);
                let blocks = BlockSolve::solve_blocks(device, &m_b, inp.masks);
                drop(m_b);
                let v_hist: HistVDm<X, K, R> = dma(device, seat.values());
                type VHFlat<X, K, R> = DmTensor<
                    bf16,
                    X,
                    Cl<K>,
                    m![K % (K / 2), Dv / 16, 1 # 8],
                    m![Lot8, Past, R, Dv % 16],
                >;
                let v_tails_t: DmTensor<bf16, X, Cl<K>, VConvSl<K>, m![T = 3, R, Dv % 16]> = dma(
                    device,
                    view::tile::<m![T], 3, m![T = 3 # T, R, Dv % 16], _>(v_cur.view(), 29),
                );
                let v_tails: DmTensor<bf16, X, Cl<K>, VConvSl<K>, m![Past, R, Dv % 16]> =
                    view::relabel(v_tails_t);
                let v_tails: VHFlat<X, K, R> = dma(device, &v_tails);
                let mut v_pf = VHFlat::<X, K, R>::new();
                let v_h0: DmTensor<
                    bf16,
                    X,
                    Cl<K>,
                    m![K % (K / 2), Dv / 16, 1 # 8],
                    m![One, Past, R, Dv % 16],
                > = dma(device, &v_hist);
                drop(v_hist);
                fill(
                    device,
                    v_h0.view(),
                    view::tile::<m![Lot8], 1, m![1 #{!} Lot8, Past, R, Dv % 16], _>(
                        v_pf.view_mut(),
                        0,
                    ),
                );
                drop(v_h0);
                let vp4: DmTensor<
                    bf16,
                    X,
                    Cl<K>,
                    m![K % (K / 2), Dv / 16, 1 # 8],
                    m![Lot8 = 4, Past, R, Dv % 16],
                > = dma(
                    device,
                    view::tile::<m![Lot8], 4, m![Lot8 = 4 # Lot8, Past, R, Dv % 16], _>(
                        v_tails.view(),
                        0,
                    ),
                );
                fill(
                    device,
                    vp4.view(),
                    view::tile::<m![Lot8], 4, m![Lot8 = 4 #{!} Lot8, Past, R, Dv % 16], _>(
                        v_pf.view_mut(),
                        1,
                    ),
                );
                drop(vp4);
                let mut cp_v = |device: &mut Device, i: usize| {
                    fill(
                        device,
                        view::tile::<m![Lot8], 1, m![1 # Lot8, Past, R, Dv % 16], _>(
                            v_tails.view(),
                            i,
                        ),
                        view::tile::<m![Lot8], 1, m![1 #{!} Lot8, Past, R, Dv % 16], _>(
                            v_pf.view_mut(),
                            i + 1,
                        ),
                    );
                };
                cp_v(device, 4);
                cp_v(device, 5);
                cp_v(device, 6);
                drop(v_tails);
                let blocks = BlockSolve::merge_blocks(device, blocks, &inp.masks.merges[0]);
                let v_prev: DmTensor<bf16, X, Cl<K>, VConvSl<K>, m![Past, R, Dv % 16]> =
                    dma(device, &v_pf);
                drop(v_pf);
                let v_ext = ChunkSolve::paste_ext(device, v_prev, v_cur);
                let v_w_b: DmTensor<bf16, X, Cl<K>, VConvSl<K>, m![Tap, R, Dv % 16]> =
                    BlockSolve::value_taps::<_, _, R, _, _>(device, inp.conv_w);
                let v_w_f: DmTensor<f32, X, Cl<K>, VConvSl<K>, m![Tap, R, Dv % 16]> =
                    Pointwise::cast::<_, f32, _, _, _, _>(device, &v_w_b);
                drop(v_w_b);
                let blocks = BlockSolve::merge_blocks(device, blocks, &inp.masks.merges[1]);
                let p_kd: DmTensor<
                    bf16,
                    X,
                    Cl<K>,
                    KdSrcSl<K, R>,
                    Pair<m![Lot8], m![Dk % 8, One, T]>,
                > = dma(device, &kd_b);
                drop(kd_b);
                let w_mat = BlockSolve::merge_blocks(device, blocks, &inp.masks.merges[2]).w;

                let kbg_trf: TrfTensor<
                    bf16,
                    X,
                    Cl<K>,
                    SetupSl<K, R>,
                    m![Dk % 8],
                    Pair<m![Dk / 8], m![U]>,
                > = hold(device, &kbg_b);
                drop(kbg_b);
                let kcd_neg: DmTensor<bf16, X, Cl<K>, SetupSl<K, R>, m![T, Dk]> =
                    product(device, (&kbg_trf, &w_mat));
                drop(kbg_trf);
                let p_kcd: DmTensor<
                    bf16,
                    X,
                    Cl<K>,
                    KqSrcSl<K, R>,
                    Pair<m![Lot8], m![T % 8, One, Dk]>,
                > = dma(device, &kcd_neg);
                drop(kcd_neg);
                let v_silu = BlockSolve::conv_silu(device, &v_ext, &v_w_f);
                drop((v_ext, v_w_f));
                let v_next = flat_map::<HistVDm<X, K, R>, Keyed<m![Lot8, T], m![K, R, Dv]>, _>(
                    device,
                    (&v_h, inp.tail_v),
                );
                drop(v_h);
                put(device, v_next.view(), seat.values_mut());
                drop(v_next);
                let s_bf16 = ChunkSolve::load_state::<X, K, R, LoopSl8<K, R>>(device, seat);
                let v_setup: DmTensor<bf16, X, Cl<K>, VSetupSl<K, R>, m![T, Dv % 64]> =
                    dma(device, &v_silu);
                drop(v_silu);
                let beta_v_dm: DmTensor<f32, X, Cl<K>, VSetupSl<K, R>, m![T]> =
                    view::relabel(beta_w);
                let beta_v: VrfTensor<f32, X, Cl<K>, VSetupSl<K, R>, m![T]> =
                    hold(device, &beta_v_dm);
                drop(beta_v_dm);
                let w_v: Sq<bf16, X, K, VSetupSl<K, R>> = view::relabel(w_mat);
                let u_setup =
                    BlockSolve::project_u::<_, _, _, m![Dv % 64]>(device, &v_setup, &beta_v, &w_v);
                drop((v_setup, beta_v, w_v));
                let p_u: DmTensor<f32, X, Cl<K>, LoopSl8<K, R>, m![Lot8, One, Dv % 8, T]> =
                    Exchange::<m![Dv % 8, T / 8], m![Lot8], m![Dv % 64 / 8], m![T % 8], m![T % 8], 2>::run(
                        device, &u_setup,
                    );
                drop(u_setup);

                let mut state_f: StateLoop<f32, X, K, LoopSl8<K, R>> =
                    Pointwise::cast::<_, f32, _, _, _, _>(device, &s_bf16);
                drop(s_bf16);
                let mut all_w = dm::<bf16, X, Cl<K>, LoopSl8<K, R>, m![Lot8, One, Dv % 8, T]>();
                let mut all_go = dm::<bf16, X, Cl<K>, LoopSl8<K, R>, m![Lot8, One, Dv % 8, T]>();
                let mut run_lot = |device: &mut Device,
                                   st: StateLoop<f32, X, K, LoopSl8<K, R>>,
                                   l: usize| {
                    let sb: StateLoop<bf16, X, K, LoopSl8<K, R>> =
                        Pointwise::cast::<_, bf16, _, _, _, _>(device, &st);
                    let kcd_v =
                        view::tile::<m![Lot8], 1, Pair<m![1 # Lot8], m![T % 8, One, Dk]>, _>(
                            p_kcd.view(),
                            l,
                        )
                        .unpad::<m![T % 8, One, Dk]>();
                    let qg_v =
                        view::tile::<m![Lot8], 1, Pair<m![1 # Lot8], m![T % 8, One, Dk]>, _>(
                            p_qg.view(),
                            l,
                        )
                        .unpad::<m![T % 8, One, Dk]>();
                    let kd_v =
                        view::tile::<m![Lot8], 1, Pair<m![1 # Lot8], m![Dk % 8, One, T]>, _>(
                            p_kd.view(),
                            l,
                        )
                        .unpad::<m![Dk % 8, One, T]>();
                    let u_vrf: VrfTensor<f32, X, Cl<K>, LoopSl8<K, R>, m![One, Dv % 8, T]> = hold(
                        device,
                        view::tile::<m![Lot8], 1, m![1 # Lot8, One, Dv % 8, T], _>(p_u.view(), l),
                    );
                    let eg_vrf: VrfTensor<f32, X, Cl<K>, LoopSl8<K, R>, m![1 # 8]> = hold(
                        device,
                        view::tile::<m![Lot8], 1, m![1 # Lot8, 1 # 8], _>(p_eg.view(), l),
                    );
                    let (next, w_b, go_b) = BlockSolve::step::<X, K, R, LoopSl8<K, R>>(
                        device,
                        (st, sb),
                        kcd_v,
                        u_vrf,
                        qg_v,
                        kd_v,
                        eg_vrf,
                    );
                    contramap::<
                        TileLoop<bf16, X, K, LoopSl8<K, R>>,
                        { Transport::Direct(Tu::Main) },
                        (),
                        _,
                    >(
                        device,
                        (
                            w_b.view(),
                            view::tile::<m![Lot8], 1, m![1 #{!} Lot8, One, Dv % 8, T], _>(
                                all_w.view_mut(),
                                l,
                            ),
                        ),
                    );
                    contramap::<
                        TileLoop<bf16, X, K, LoopSl8<K, R>>,
                        { Transport::Direct(Tu::Main) },
                        (),
                        _,
                    >(
                        device,
                        (
                            go_b.view(),
                            view::tile::<m![Lot8], 1, m![1 #{!} Lot8, One, Dv % 8, T], _>(
                                all_go.view_mut(),
                                l,
                            ),
                        ),
                    );
                    next
                };
                let mut z_out = VzOut256::new();
                DeltaProjection::flush_gates(device, gp0, 0, &mut z_out);
                state_f = run_lot(device, state_f, 0);
                let out_w = PairedRows::load_out(device, output);
                state_f = run_lot(device, state_f, 1);
                state_f = run_lot(device, state_f, 2);
                state_f = run_lot(device, state_f, 3);
                DeltaProjection::flush_gates(device, gp1, 1, &mut z_out);
                state_f = run_lot(device, state_f, 4);
                state_f = run_lot(device, state_f, 5);
                state_f = run_lot(device, state_f, 6);
                state_f = run_lot(device, state_f, 7);
                drop((p_kcd, p_qg, p_kd, p_u, p_eg));
                let z_h: HbmTensor<bf16, X, m![Lot8, T, K, R, Dv]> = view::relabel(z_out);
                let z_dm: DmTensor<bf16, X, Cl<K>, GateSl<K>, Pair<m![T % 4, R], m![Dv]>> =
                    dma(device, &z_h);
                drop(z_h);
                let gain: DmTensor<bf16, X, Cl<K>, m![1 # 256], m![Dv]> = dma(device, inp.gate_w);
                let gain: DmTensor<f32, X, Cl<K>, m![1 # 256], m![Dv]> =
                    Pointwise::cast::<_, f32, _, _, _, _>(device, &gain);
                let gain: VrfTensor<f32, X, Cl<K>, GateSl<K>, m![Dv]> = switch_hold(device, &gain);

                let w_col: DmTensor<bf16, X, Cl<K>, VSetupSl<K, R>, m![Dv % 64, T]> =
                    Exchange::<
                        m![Dv % 8, T / 16],
                        m![Dv % 64 / 8],
                        m![Lot8],
                        m![T % 16],
                        m![T % 16],
                        2,
                    >::run(device, &all_w);
                let go_col: DmTensor<bf16, X, Cl<K>, VSetupSl<K, R>, m![Dv % 64, T]> =
                    Exchange::<
                        m![Dv % 8, T / 16],
                        m![Dv % 64 / 8],
                        m![Lot8],
                        m![T % 16],
                        m![T % 16],
                        2,
                    >::run(device, &all_go);
                drop((all_w, all_go));
                ChunkSolve::store_state(device, seat, state_f);
                put(
                    device,
                    qk_last
                        .view()
                        .slice_tile::<m![QkBlk], 1, m![K % (K / 2), 1 # QkBlk, Dk / 32, 1 # 8]>(0),
                    seat.past_mut(0),
                );
                put(
                    device,
                    qk_last
                        .view()
                        .slice_tile::<m![QkBlk], 1, m![K % (K / 2), 1 # QkBlk, Dk / 32, 1 # 8]>(1),
                    seat.past_mut(1),
                );
                drop(qk_last);
                let ls_v: Sq<bf16, X, K, VSetupSl<K, R>> = view::relabel(ls_sq);
                let o_b = BlockSolve::intra::<_, _, _, m![Dv % 64]>(device, &ls_v, w_col, go_col);
                drop(ls_v);
                let h_dm: DmTensor<bf16, X, Cl<K>, GateSl<K>, Pair<m![T % 4, R], m![Dv]>> =
                    dma(device, &o_b);
                drop(o_b);
                let gated =
                    BlockSolve::gate_norm::<_, _, _, _, m![T % 4]>(device, &h_dm, &z_dm, &gain);
                drop((h_dm, z_dm, gain));

                type GatedF<X, K> = DmTensor<bf16, X, Cl<K>, GateSl<K>, m![T % 4, F384]>;
                let gated_f: GatedF<X, K> = view::relabel(gated);
                let pe_sc: DmTensor<f32, X, Cl<K>, GateSl<K>, m![T % 4]> =
                    RowsQuantized::scale_run::<{ Tu::Main }, _, _, _, _, _, _>(device, &gated_f);
                let pe_pad = Transpose::unpack::<2, _, _, _, _, _>(device, &pe_sc);
                let pe_pad: DmTensor<f32, X, Cl<K>, GateSl<K>, m![T % 4, 1 # 2]> =
                    view::relabel(pe_pad);
                drop(pe_sc);
                let all_max: DmTensor<f32, X, m![2], m![Lot8, T], m![K, 1 # 8]> =
                    dma(device, &pe_pad);
                drop(pe_pad);
                let row_sc_pad: DmTensor<f32, X, m![2], m![Lot8, T], m![1 # 8]> =
                    AxisSum::over_leading::<{ ReduceOp::Max }, K, _, _, _, _, _>(
                        device,
                        all_max.view(),
                    );
                drop(all_max);
                let row_sc_dm: DmTensor<f32, X, Cl<K>, GateSl<K>, m![T % 4, 1 # 8]> =
                    dma(device, &row_sc_pad);
                let row_sc_vrf: VrfTensor<f32, X, Cl<K>, GateSl<K>, m![T % 4, 1 # 8]> =
                    hold(device, &row_sc_dm);
                drop(row_sc_dm);
                let q_dm = RowsQuantized::encode_run(device, &gated_f, &row_sc_vrf);
                drop((gated_f, row_sc_vrf));

                let sc_pad: DmTensor<f32, X, m![2], m![Lot8, 1 # 32], m![T, 1 # 8]> =
                    dma(device, &row_sc_pad);
                drop(row_sc_pad);
                let sc_rows = Transpose::gather(device, &sc_pad);
                drop(sc_pad);
                type QHalves<X, K> = DmTensor<
                    f8e4m3,
                    X,
                    Cl<K>,
                    Pair<m![K % (K / 2)], Pair<m![Blk2], m![Lot4, T / 4]>>,
                    m![T % 4, K4, Ks96],
                >;
                type QHalf<X, K> =
                    DmTensor<f8e4m3, X, Cl<K>, m![K % (K / 2), K4, Lot4, T / 8], m![T % 8, Ks96]>;
                type CodesHalves<X, K> = HbmTensor<
                    f8e4m3,
                    X,
                    Pair<m![1], Pair<m![Blk2], m![{ Cl<K> }, K % (K / 2), K4, Lot4, T, Ks96]>>,
                >;
                type ScalesHalves<X> = HbmTensor<f32, X, Pair<m![1], Pair<m![Blk2], m![Lot4, T]>>>;
                let q_halves: QHalves<X, K> = view::relabel(q_dm);
                let sc_halves: DmTensor<
                    f32,
                    X,
                    m![2],
                    Pair<m![1], Pair<m![Blk2], m![Lot4, 1 # 32]>>,
                    m![T],
                > = view::relabel(sc_rows);
                let mut codes = CodesHalves::<X, K>::new();
                let mut scales = ScalesHalves::<X>::new();
                let mut put_half = |device: &mut Device, half: usize| {
                    let q_h: QHalf<X, K> = dma(
                        device,
                        q_halves
                            .view()
                            .slice_tile::<m![Blk2], 1, Pair<m![K % (K / 2)], Pair<m![1 # Blk2], m![Lot4, T / 4]>>>(half),
                    );
                    contramap::<CodesHalves<X, K>, { Transport::Tdma }, (), _>(
                        device,
                        (q_h.view(), LocalFirst(half), &mut codes),
                    );
                    let s_h: DmTensor<f32, X, m![2], m![1 # 2, Lot4, 1 # 32], m![T]> = dma(
                        device,
                        sc_halves
                            .view()
                            .slice_tile::<m![Blk2], 1, Pair<m![1], Pair<m![1 # Blk2], m![Lot4, 1 # 32]>>>(
                                half,
                            ),
                    );
                    contramap::<ScalesHalves<X>, { Transport::Tdma }, (), _>(
                        device,
                        (s_h.view(), LocalFirst(half), &mut scales),
                    );
                };
                put_half(device, 0);
                put_half(device, 1);
                (view::relabel(codes), view::relabel(scales), out_w)
            }

            /// 1024 tokens (`2 x 512`, 16 lots a wave), double-buffered across four 4-lot quarters.
            #[inline]
            pub fn solve_1k<X: M + 'static, K: AxisName, R: AxisName>(
                device: &mut Device,
                inp: P1kInputs<'_, X, K, R>,
                seat: &mut Seat<'_, X, K, R>,
            ) -> (WyCodes1k<X, K>, WyScales1k<X>) {
                type ConvSl<K> = m![K % (K / 2), Lot16, Dv / 32];
                type ScoreSl<K> = m![K % (K / 2), Lot16, T / 8];
                type SetupSl<K, R> = WaveSetupSl<K, R>;
                type GateSl<K> = m![K % (K / 2), Lot16, T4];
                type LotsHbm<X, K, RR> =
                    HbmTensor<bf16, X, Pair<m![Lot32], Pair<m![T], m![K, RR, Dv]>>>;
                type WaveHbm<X, K, RR> =
                    HbmTensor<bf16, X, Pair<Symbol<Blk2>, m![Lot16, T, K, RR, Dv]>>;
                type TailsHbm<X, K, RR> =
                    HbmTensor<bf16, X, Pair<m![1], Pair<m![Lot48], m![Past, K, RR, Dv]>>>;
                type HistAny<X, K, RR> =
                    DmTensor<bf16, X, Cl<K>, m![K % (K / 2), Dv / 32 # 64], m![Past, RR, Dv % 32]>;

                fn build_tails<X: M + 'static, K: AxisName, RR: AxisName>(
                    device: &mut Device,
                    rows: &LotsHbm<X, K, RR>,
                    history: HistAny<X, K, RR>,
                    tail: &TailHbm<X>,
                ) -> (TailsHbm<X, K, RR>, HistAny<X, K, RR>) {
                    let mut table = hbm::<bf16, X, m![Lot48, Past, K, RR, Dv]>();
                    let tails = view::tile::<
                        m![T],
                        3,
                        Pair<m![Lot32], Pair<m![T = 3 # T], m![K, RR, Dv]>>,
                        _,
                    >(rows.view(), 29);
                    let mut t32 = hbm::<bf16, X, m![Lot32, T = 3, K, RR, Dv]>();
                    put(device, tails, t32.view_mut());
                    let t32: HbmTensor<bf16, X, m![Lot32, Past, K, RR, Dv]> = view::relabel(t32);
                    let last = flat_map::<HistAny<X, K, RR>, Keyed<m![Lot32, T], m![K, RR, Dv]>, _>(
                        device,
                        (rows, tail),
                    );
                    let t32: HbmTensor<bf16, X, m![Lot48 = 32, Past, K, RR, Dv]> =
                        view::relabel(t32);
                    put(
                        device,
                        t32.view(),
                        view::tile::<m![Lot48], 32, m![Lot48 = 32 #{!} Lot48, Past, K, RR, Dv], _>(
                            table.view_mut(),
                            1,
                        ),
                    );
                    drop(t32);
                    put(
                        device,
                        history.view(),
                        view::tile::<m![Lot48], 1, m![1 #{!} Lot48, Past, K, RR, Dv], _>(
                            table.view_mut(),
                            0,
                        ),
                    );
                    drop(history);
                    (view::relabel(table), last)
                }

                let q_lots: LotsHbm<X, K, One> = view::relabel(inp.q);
                let k_lots: LotsHbm<X, K, One> = view::relabel(inp.k);
                let v_lots: LotsHbm<X, K, R> = view::relabel(inp.v);
                let q_h = ChunkSolve::load_history(device, seat, 0);
                let q_hist: HistAny<X, K, One> = view::relabel(q_h);
                let (q_tails, q_next) = build_tails(device, &q_lots, q_hist, inp.tail_qk);
                let q_next: HistQkDm<X, K> = view::relabel(q_next);
                put(device, q_next.view(), seat.past_mut(0));
                let k_h = ChunkSolve::load_history(device, seat, 1);
                let k_hist: HistAny<X, K, One> = view::relabel(k_h);
                let (k_tails, k_next) = build_tails(device, &k_lots, k_hist, inp.tail_qk);
                let k_next: HistQkDm<X, K> = view::relabel(k_next);
                put(device, k_next.view(), seat.past_mut(1));
                let v_hist: HistVDm<X, K, R> = dma(device, seat.values());
                let (v_tails, v_next) = build_tails(device, &v_lots, v_hist, inp.tail_v);
                put(device, v_next.view(), seat.values_mut());
                drop(v_next);
                let q_512: WaveHbm<X, K, One> = view::relabel(q_lots);
                let k_512: WaveHbm<X, K, One> = view::relabel(k_lots);
                let v_512: WaveHbm<X, K, R> = view::relabel(v_lots);
                let z_512: HbmTensor<bf16, X, Pair<Symbol<Blk2>, m![Lot16, T4, R8, K, R, Dv]>> =
                    view::relabel(inp.z);

                let tap_qk = |device: &mut Device,
                              group: usize|
                 -> DmTensor<f32, X, Cl<K>, ConvSl<K>, m![Tap, One, Dv % 32]> {
                    let raw: DmTensor<
                        bf16,
                        X,
                        Cl<K>,
                        m![K % (K / 2), Lot16, Dk / 32],
                        m![Tap, Part = 1, Dk % 32],
                    > = dma(
                        device,
                        view::tile::<m![Part], 1, m![1 # Part, Tap, K, Dk], _>(inp.conv_w.view(), group),
                    );
                    let raw: DmTensor<bf16, X, Cl<K>, ConvSl<K>, m![Tap, One, Dv % 32]> =
                        view::relabel(raw);
                    Pointwise::cast::<_, f32, _, _, _, _>(device, &raw)
                };
                let (q_taps, k_taps) = (tap_qk(device, 0), tap_qk(device, 1));
                let v_taps_b: DmTensor<bf16, X, Cl<K>, ConvSl<K>, m![Tap, R, Dv % 32]> =
                    BlockSolve::value_taps::<_, _, R, _, _>(device, inp.conv_w);
                let v_taps: DmTensor<f32, X, Cl<K>, ConvSl<K>, m![Tap, R, Dv % 32]> =
                    Pointwise::cast::<_, f32, _, _, _, _>(device, &v_taps_b);
                drop(v_taps_b);
                let inv_b: DmTensor<f32, X, m![2], m![256], m![1 # 8]> = dma(device, inp.inv_sqrt);
                let inv_sc_dm: DmTensor<f32, X, Cl<K>, SetupSl<K, R>, m![1 # 8]> =
                    view::relabel(inv_b);
                let inv_sc: VrfTensor<f32, X, Cl<K>, SetupSl<K, R>, m![1 # 8]> =
                    hold(device, &inv_sc_dm);
                drop(inv_sc_dm);
                let neg_b: DmTensor<f32, X, m![2], m![256], m![1 # 8]> = dma(device, inp.neg_one);
                let neg_one_dm: DmTensor<f32, X, Cl<K>, SetupSl<K, R>, m![1 # 8]> =
                    view::relabel(neg_b);
                let neg_one: VrfTensor<f32, X, Cl<K>, SetupSl<K, R>, m![1 # 8]> =
                    hold(device, &neg_one_dm);
                drop(neg_one_dm);
                let gain_0: DmTensor<bf16, X, m![2], m![256], m![Dv]> = dma(device, inp.gate_w);
                let gain_b: DmTensor<bf16, X, Cl<K>, GateSl<K>, m![Dv]> = view::relabel(gain_0);
                let gain_f: DmTensor<f32, X, Cl<K>, GateSl<K>, m![Dv]> =
                    Pointwise::cast::<_, f32, _, _, _, _>(device, &gain_b);
                drop(gain_b);

                let s0 = ChunkSolve::load_state::<X, K, R, LoopSl<K, R>>(device, seat);
                let state_f: StateLoop<f32, X, K, LoopSl<K, R>> =
                    Pointwise::cast::<_, f32, _, _, _, _>(device, &s0);
                drop(s0);
                type Codes512<X, K> = HbmTensor<
                    f8e4m3,
                    X,
                    Pair<
                        m![1],
                        Pair<Symbol<Blk8>, m![{ Cl<K> }, K % (K / 2), K4, Sub4, T4, R8, Ks96]>,
                    >,
                >;
                type Scales512<X> =
                    HbmTensor<f32, X, Pair<m![1], Pair<Symbol<Blk2>, m![Lot16, T4, R8]>>>;
                let mut codes = Codes512::<X, K>::new();
                let mut scales = Scales512::<X>::new();

                type QkWin<X, K> = DmTensor<bf16, X, Cl<K>, ConvSl<K>, m![Ext35, One, Dv % 32]>;
                type VWin<X, K, R> = DmTensor<bf16, X, Cl<K>, ConvSl<K>, m![Ext35, R, Dv % 32]>;
                type ZDm<X, K, R> = DmTensor<bf16, X, Cl<K>, GateSl<K>, Pair<m![R8, R], m![Dv]>>;
                type LiveDm<X> = DmTensor<f32, X, m![2], m![4, Lot16, 4], m![T]>;
                type WaveIn<X, K, R> = (
                    QkWin<X, K>,
                    QkWin<X, K>,
                    VWin<X, K, R>,
                    DmTensor<bf16, X, m![2], m![Lot16 # 256], m![T, K, R]>,
                    DmTensor<f32, X, m![2], m![Lot16 # 256], m![T, K, R]>,
                    LiveDm<X>,
                    ZDm<X, K, R>,
                );
                type QkRaw<X, K> = (
                    DmTensor<bf16, X, Cl<K>, ConvSl<K>, m![Past, One, Dv % 32]>,
                    DmTensor<bf16, X, Cl<K>, ConvSl<K>, m![T, One, Dv % 32]>,
                );
                type VRaw<X, K, R> = (
                    DmTensor<bf16, X, Cl<K>, ConvSl<K>, m![Past, R, Dv % 32]>,
                    DmTensor<bf16, X, Cl<K>, ConvSl<K>, m![T, R, Dv % 32]>,
                );
                type WaveRaw<X, K, R> = (
                    QkRaw<X, K>,
                    QkRaw<X, K>,
                    VRaw<X, K, R>,
                    DmTensor<bf16, X, m![2], m![Lot16 # 256], m![T, K, R]>,
                    DmTensor<f32, X, m![2], m![Lot16 # 256], m![T, K, R]>,
                    LiveDm<X>,
                    ZDm<X, K, R>,
                );
                let load_wave = |device: &mut Device, w: usize| -> WaveRaw<X, K, R> {
                    let win = |device: &mut Device,
                               rows: &WaveHbm<X, K, One>,
                               tails: &TailsHbm<X, K, One>|
                     -> QkRaw<X, K> {
                        let tail: DmTensor<
                            bf16,
                            X,
                            Cl<K>,
                            m![K % (K / 2), Lot48 = 16, Dv / 32],
                            m![Past, One, Dv % 32],
                        > = dma(
                            device,
                            view::tile::<
                                m![Lot48],
                                16,
                                Pair<m![1], Pair<m![Lot48 = 16 # Lot48], m![Past, K, One, Dv]>>,
                                _,
                            >(tails.view(), w * 16),
                        );
                        let tail: DmTensor<bf16, X, Cl<K>, ConvSl<K>, m![Past, One, Dv % 32]> =
                            view::relabel(tail);
                        let cur: DmTensor<bf16, X, Cl<K>, ConvSl<K>, m![T, One, Dv % 32]> = dma(
                            device,
                            view::tile::<
                                m![Blk2],
                                1,
                                Pair<m![1 # Blk2], m![Lot16, T, K, One, Dv]>,
                                _,
                            >(rows.view(), w),
                        );
                        (tail, cur)
                    };
                    let q_win = win(device, &q_512, &q_tails);
                    let k_win = win(device, &k_512, &k_tails);
                    let v_tail: DmTensor<
                        bf16,
                        X,
                        Cl<K>,
                        m![K % (K / 2), Lot48 = 16, Dv / 32],
                        m![Past, R, Dv % 32],
                    > = dma(
                        device,
                        view::tile::<
                            m![Lot48],
                            16,
                            Pair<m![1], Pair<m![Lot48 = 16 # Lot48], m![Past, K, R, Dv]>>,
                            _,
                        >(v_tails.view(), w * 16),
                    );
                    let v_tail: DmTensor<bf16, X, Cl<K>, ConvSl<K>, m![Past, R, Dv % 32]> =
                        view::relabel(v_tail);
                    let v_cur: DmTensor<bf16, X, Cl<K>, ConvSl<K>, m![T, R, Dv % 32]> = dma(
                        device,
                        view::tile::<m![Blk2], 1, Pair<m![1 # Blk2], m![Lot16, T, K, R, Dv]>, _>(
                            v_512.view(),
                            w,
                        ),
                    );
                    let beta_raw = dma(
                        device,
                        view::tile::<m![Blk2], 1, m![1 # Blk2, Lot16, T, K, R], _>(
                            inp.beta.view(),
                            w,
                        ),
                    );
                    let decay_raw = dma(
                        device,
                        view::tile::<m![Blk2], 1, m![1 # Blk2, Lot16, T, K, R], _>(
                            inp.decay.view(),
                            w,
                        ),
                    );
                    let live = dma(
                        device,
                        view::tile::<m![Blk2], 1, m![1 # Blk2, Lot16, T], _>(inp.live.view(), w),
                    );
                    let z_dm: ZDm<X, K, R> = dma(
                        device,
                        view::tile::<m![Blk2], 1, Pair<m![1 # Blk2], m![Lot16, T4, R8, K, R, Dv]>, _>(
                            z_512.view(),
                            w,
                        ),
                    );
                    (
                        q_win,
                        k_win,
                        (v_tail, v_cur),
                        beta_raw,
                        decay_raw,
                        live,
                        z_dm,
                    )
                };
                // The pastes wait for the loads they copy and hold every later command, so they come apart.
                let paste_wave = |device: &mut Device,
                                  (q, k, v, beta, decay, live, z): WaveRaw<X, K, R>|
                 -> WaveIn<X, K, R> {
                    (
                        ChunkSolve::paste_ext(device, q.0, q.1),
                        ChunkSolve::paste_ext(device, k.0, k.1),
                        ChunkSolve::paste_ext(device, v.0, v.1),
                        beta,
                        decay,
                        live,
                        z,
                    )
                };

                let mut run_wave =
                    |device: &mut Device,
                     w: usize,
                     (q_win, k_win, v_win, beta_raw, decay_raw, live, z_dm): WaveIn<X, K, R>,
                     mut state_f: StateLoop<f32, X, K, LoopSl<K, R>>|
                     -> (StateLoop<f32, X, K, LoopSl<K, R>>, Option<WaveIn<X, K, R>>) {
                        let q_s = BlockSolve::conv_silu(device, &q_win, &q_taps);
                        let k_s = BlockSolve::conv_silu(device, &k_win, &k_taps);
                        let v_s = BlockSolve::conv_silu(device, &v_win, &v_taps);
                        drop((q_win, k_win, v_win));
                        let q_s: DmTensor<bf16, X, Cl<K>, m![K % (K / 2), Lot16, Dk / 32], m![T, Dk % 32]> =
                            view::relabel(q_s);
                        let k_s: DmTensor<bf16, X, Cl<K>, m![K % (K / 2), Lot16, Dk / 32], m![T, Dk % 32]> =
                            view::relabel(k_s);
                        let q_l2: DmTensor<bf16, X, Cl<K>, ScoreSl<K>, m![T % 8, Dk]> = dma(device, &q_s);
                        let k_l2: DmTensor<bf16, X, Cl<K>, ScoreSl<K>, m![T % 8, Dk]> = dma(device, &k_s);
                        drop((q_s, k_s));
                        let q_norm = BlockSolve::unit_qk(device, &q_l2);
                        let k_norm = BlockSolve::unit_qk(device, &k_l2);
                        drop((q_l2, k_l2));

                        let by_head = |device: &mut Device,
                                       tokens: DmTensor<f32, X, m![2], m![Lot16 # 256], m![T, K, R]>|
                         -> DmTensor<f32, X, Cl<K>, SetupSl<K, R>, m![T]> {
                            let flat: DmTensor<f32, X, m![2], m![Lot16 # 256], Pair<m![T], m![K, R]>> =
                                view::relabel(tokens);
                            let vt: DmTensor<f32, X, m![2], m![Lot16 # 256], Pair<m![K, R], m![T]>> =
                                super::super::transpose::Transpose::transpose2d(
                                    device, &flat,
                                );
                            drop(flat);
                            let krt: DmTensor<f32, X, m![2], m![Lot16 # 256], m![K, R, T]> =
                                view::relabel(vt);
                            dma(device, &krt)
                        };
                        let beta_f: DmTensor<f32, X, m![2], m![Lot16 # 256], m![T, K, R]> =
                            Pointwise::cast::<_, f32, _, _, _, _>(device, &beta_raw);
                        drop(beta_raw);
                        let (beta_w, decay_w) = (by_head(device, beta_f), by_head(device, decay_raw));
                        let live: DmTensor<f32, X, Cl<K>, SetupSl<K, R>, m![T]> = view::relabel(live);
                        let live: VrfTensor<f32, X, Cl<K>, SetupSl<K, R>, m![T]> = hold(device, &live);
                        let beta_w = Pointwise::mul(device, (&beta_w, &live));
                        let decay_w = Pointwise::mul(device, (&decay_w, &live));
                        drop(live);
                        let k_copy: DmTensor<bf16, X, Cl<K>, ScoreSl<K>, m![T % 8, Dk]> =
                            dma(device, &k_norm);
                        let k_u: DmTensor<bf16, X, Cl<K>, m![K % (K / 2), Lot16, U / 8], m![U % 8, Dk]> =
                            view::relabel(k_copy);
                        let k_trf: TrfTensor<
                            bf16,
                            X,
                            Cl<K>,
                            ScoreSl<K>,
                            m![U % 8],
                            Pair<m![U / 8], m![Dk]>,
                        > = switch_hold(device, &k_u);
                        drop(k_u);
                        let qkt_s: DmTensor<f32, X, Cl<K>, ScoreSl<K>, m![T % 8, U]> =
                            product(device, (&k_trf, &q_norm));
                        let kkt_s: DmTensor<f32, X, Cl<K>, ScoreSl<K>, m![T % 8, U]> =
                            product(device, (&k_trf, &k_norm));
                        drop(k_trf);
                        let qkt_raw: Sq<f32, X, K, SetupSl<K, R>> = dma(device, &qkt_s);
                        let kkt: Sq<f32, X, K, SetupSl<K, R>> = dma(device, &kkt_s);
                        drop((qkt_s, kkt_s));
                        let qkt: Sq<f32, X, K, SetupSl<K, R>> = Pointwise::mul(device, (&qkt_raw, &inv_sc));
                        drop(qkt_raw);
                        let q_setup: DmTensor<bf16, X, Cl<K>, SetupSl<K, R>, m![T, Dk]> =
                            dma(device, &q_norm);
                        let k_setup: DmTensor<bf16, X, Cl<K>, SetupSl<K, R>, m![T, Dk]> =
                            dma(device, &k_norm);
                        drop((q_norm, k_norm));

                        let QkPrep {
                            eg,
                            ls_sq,
                            m_b,
                            kbg_b,
                            qg,
                            kd_b,
                            beta_w,
                        } = Decaying::of(
                            device,
                            (qkt, kkt),
                            (q_setup, k_setup),
                            (beta_w, decay_w),
                            inp.masks,
                        )
                        .scale(device, (&inv_sc, &neg_one), inp.masks);
                        let p_eg_b: DmTensor<f32, X, Cl<K>, m![K % (K / 2), R # 4, 16], m![Lot16, 1 # 8]> =
                            dma(device, &eg);
                        let p_eg: DmTensor<f32, X, Cl<K>, LoopSl<K, R>, m![Lot16, 1 # 8]> =
                            view::relabel(p_eg_b);
                        drop(eg);
                        // The next wave loads behind the solve, which moves nothing.
                        let next = (w == 0).then(|| load_wave(device, 1));
                        let blocks = BlockSolve::solve_blocks(device, &m_b, inp.masks);
                        drop(m_b);
                        let blocks = BlockSolve::merge_blocks(device, blocks, &inp.masks.merges[0]);
                        let blocks = BlockSolve::merge_blocks(device, blocks, &inp.masks.merges[1]);
                        let w_mat = BlockSolve::merge_blocks(device, blocks, &inp.masks.merges[2]).w;

                        let v_setup: DmTensor<bf16, X, Cl<K>, SetupSl<K, R>, m![T, Dv]> = dma(device, &v_s);
                        drop(v_s);
                        let beta_vrf: VrfTensor<f32, X, Cl<K>, SetupSl<K, R>, m![T]> =
                            hold(device, &beta_w);
                        drop(beta_w);
                        let u_setup =
                            BlockSolve::project_u::<_, _, _, m![Dv]>(device, &v_setup, &beta_vrf, &w_mat);
                        drop((v_setup, beta_vrf));
                        let kbg_trf: TrfTensor<
                            bf16,
                            X,
                            Cl<K>,
                            SetupSl<K, R>,
                            m![Dk % 8],
                            Pair<m![Dk / 8], m![U]>,
                        > = hold(device, &kbg_b);
                        drop(kbg_b);
                        let kcd_neg: DmTensor<bf16, X, Cl<K>, SetupSl<K, R>, m![T, Dk]> =
                            product(device, (&kbg_trf, &w_mat));
                        drop((kbg_trf, w_mat));

                        // Four quarters of four lots; `p_u` loads after `k_setup` drops so pages retire
                        // cleanly.
                        type PKq4<X, K, R> = DmTensor<
                            bf16,
                            X,
                            Cl<K>,
                            KqSrcSl<K, R>,
                            Pair<m![Lot16 % 4], m![T % 8, One, Dk]>,
                        >;
                        type PKd4<X, K, R> = DmTensor<
                            bf16,
                            X,
                            Cl<K>,
                            KdSrcSl<K, R>,
                            Pair<m![Lot16 % 4], m![Dk % 8, One, T]>,
                        >;
                        type PU4<X, K, R> =
                            DmTensor<f32, X, Cl<K>, LoopSl<K, R>, m![Lot16 % 4, One, Dv % 8, T]>;
                        let load_q = |device: &mut Device,
                                  q: usize|
                     -> (PKq4<X, K, R>, PU4<X, K, R>, PKq4<X, K, R>, PKd4<X, K, R>) {
                        type QSl<K, R> = m![K % (K / 2), 1 # 4, Lot16 % 4, R # 4];
                        (
                            dma(
                                device,
                                kcd_neg.view().slice_tile::<m![Lot16 / 4], 1, QSl<K, R>>(q),
                            ),
                            dma(
                                device,
                                u_setup.view().slice_tile::<m![Lot16 / 4], 1, QSl<K, R>>(q),
                            ),
                            dma(
                                device,
                                qg.view().slice_tile::<m![Lot16 / 4], 1, QSl<K, R>>(q),
                            ),
                            dma(
                                device,
                                kd_b.view().slice_tile::<m![Lot16 / 4], 1, QSl<K, R>>(q),
                            ),
                        )
                    };
                        type AllTile<X, K, R> =
                            DmTensor<bf16, X, Cl<K>, LoopSl<K, R>, m![Lot16, One, Dv % 8, T]>;
                        let exec_q = |device: &mut Device,
                                      q: usize,
                                      (p_kcd, p_u, p_qg, p_kd): (
                            PKq4<X, K, R>,
                            PU4<X, K, R>,
                            PKq4<X, K, R>,
                            PKd4<X, K, R>,
                        ),
                                      (st, mut all_w, mut all_go): (
                            StateLoop<f32, X, K, LoopSl<K, R>>,
                            AllTile<X, K, R>,
                            AllTile<X, K, R>,
                        )| {
                            let mut one_l = |device: &mut Device,
                                             st: StateLoop<f32, X, K, LoopSl<K, R>>,
                                             l: usize| {
                                let lot = q * 4 + l;
                                let sb: StateLoop<bf16, X, K, LoopSl<K, R>> =
                                    Pointwise::cast::<_, bf16, _, _, _, _>(device, &st);
                                let kcd_v =
                                    view::tile::<m![Lot16 % 4], 1, Pair<m![1 # 4], m![T % 8, One, Dk]>, _>(
                                        p_kcd.view(),
                                        l,
                                    )
                                    .unpad::<m![T % 8, One, Dk]>();
                                let qg_v =
                                    view::tile::<m![Lot16 % 4], 1, Pair<m![1 # 4], m![T % 8, One, Dk]>, _>(
                                        p_qg.view(),
                                        l,
                                    )
                                    .unpad::<m![T % 8, One, Dk]>();
                                let kd_v =
                                    view::tile::<m![Lot16 % 4], 1, Pair<m![1 # 4], m![Dk % 8, One, T]>, _>(
                                        p_kd.view(),
                                        l,
                                    )
                                    .unpad::<m![Dk % 8, One, T]>();
                                let u_vrf: VrfTensor<f32, X, Cl<K>, LoopSl<K, R>, m![One, Dv % 8, T]> =
                                    hold(
                                        device,
                                        view::tile::<m![Lot16 % 4], 1, m![1 # 4, One, Dv % 8, T], _>(
                                            p_u.view(),
                                            l,
                                        ),
                                    );
                                let eg_vrf: VrfTensor<f32, X, Cl<K>, LoopSl<K, R>, m![1 # 8]> = hold(
                                    device,
                                    view::tile::<m![Lot16], 1, m![1 # Lot16, 1 # 8], _>(p_eg.view(), lot),
                                );
                                let (next, w_b, go_b) = BlockSolve::step::<X, K, R, LoopSl<K, R>>(
                                    device,
                                    (st, sb),
                                    kcd_v,
                                    u_vrf,
                                    qg_v,
                                    kd_v,
                                    eg_vrf,
                                );
                                fill(
                                    device,
                                    w_b.view(),
                                    view::tile::<m![Lot16], 1, m![1 #{!} Lot16, One, Dv % 8, T], _>(
                                        all_w.view_mut(),
                                        lot,
                                    ),
                                );
                                fill(
                                    device,
                                    go_b.view(),
                                    view::tile::<m![Lot16], 1, m![1 #{!} Lot16, One, Dv % 8, T], _>(
                                        all_go.view_mut(),
                                        lot,
                                    ),
                                );
                                next
                            };
                            let st = one_l(device, st, 0);
                            let st = one_l(device, st, 1);
                            let st = one_l(device, st, 2);
                            let st = one_l(device, st, 3);
                            (st, all_w, all_go)
                        };
                        let q0 = load_q(device, 0);
                        let q1 = load_q(device, 1);
                        let carry = exec_q(
                            device,
                            0,
                            q0,
                            (
                                state_f,
                                AllTile::<X, K, R>::new(),
                                AllTile::<X, K, R>::new(),
                            ),
                        );
                        let q2 = load_q(device, 2);
                        let carry = exec_q(device, 1, q1, carry);
                        let q3 = load_q(device, 3);
                        drop((kcd_neg, u_setup, qg, kd_b));
                        let next = next.map(|raw| paste_wave(device, raw));
                        let carry = exec_q(device, 2, q2, carry);
                        let (state_next, all_w, all_go) = exec_q(device, 3, q3, carry);
                        state_f = state_next;
                        drop(p_eg);

                        let w_col: DmTensor<bf16, X, Cl<K>, SetupSl<K, R>, m![Dv, T]> = dma(device, &all_w);
                        let go_col: DmTensor<bf16, X, Cl<K>, SetupSl<K, R>, m![Dv, T]> =
                            dma(device, &all_go);
                        drop((all_w, all_go));
                        let o_b = BlockSolve::intra::<_, _, _, m![Dv]>(device, &ls_sq, w_col, go_col);
                        drop(ls_sq);
                        let out_wave: DmTensor<bf16, X, Cl<K>, ScoreSl<K>, m![T % 8, R, Dv]> =
                            dma(device, &o_b);
                        drop(o_b);
                        let h_dm: DmTensor<bf16, X, Cl<K>, GateSl<K>, Pair<m![R8, R], m![Dv]>> =
                            view::relabel(out_wave);
                        let w_vrf: VrfTensor<f32, X, Cl<K>, GateSl<K>, m![Dv]> = hold(device, &gain_f);
                        let gated =
                            BlockSolve::gate_norm::<_, _, _, _, m![R8]>(device, &h_dm, &z_dm, &w_vrf);
                        drop((h_dm, z_dm, w_vrf));

                        let gated_f: DmTensor<bf16, X, Cl<K>, GateSl<K>, m![R8, F384]> =
                            view::relabel(gated);
                        let pe_max: DmTensor<f32, X, Cl<K>, GateSl<K>, m![R8]> =
                            RowsQuantized::scale_run::<{ Tu::Main }, _, _, _, _, _, _>(device, &gated_f);
                        let pe_hbm: HbmTensor<f32, X, m![{ Cl<K> }, K % (K / 2), Lot16, T4, R8]> =
                            dma(device, &pe_max);
                        drop(pe_max);
                        let pe_h8: HbmTensor<f32, X, m![H8, Lot16, T4, R8]> = view::relabel(pe_hbm);
                        let all_max_b: DmTensor<f32, X, m![2], m![4, Lot16, T4], m![H8, R8]> =
                            dma(device, &pe_h8);
                        let all_max: DmTensor<f32, X, Cl<K>, GateSl<K>, m![H8, R8]> =
                            view::relabel(all_max_b);
                        drop(pe_h8);
                        let row_sc: DmTensor<f32, X, Cl<K>, GateSl<K>, m![R8]> =
                            AxisSum::over_leading::<{ ReduceOp::Max }, H8, _, _, _, _, _>(
                                device,
                                all_max.view(),
                            );
                        drop(all_max);
                        let row_sc_vrf: VrfTensor<f32, X, Cl<K>, GateSl<K>, m![R8]> = hold(device, &row_sc);
                        let q_dm = RowsQuantized::encode_run(device, &gated_f, &row_sc_vrf);
                        drop((gated_f, row_sc_vrf));
                        type QSplit<X, K> = DmTensor<
                            f8e4m3,
                            X,
                            Cl<K>,
                            Pair<m![K % (K / 2)], Pair<m![Blk4], m![Sub4, T4]>>,
                            m![R8, K4, Ks96],
                        >;
                        let q_split: QSplit<X, K> = view::relabel(q_dm);
                        let mut put_blk = |device: &mut Device, b: usize| {
                            let staged: DmTensor<f8e4m3, X, Cl<K>, m![K % (K / 2), K4, Sub4, T4], m![R8, Ks96]> =
                            dma(
                                device,
                                q_split
                                    .view()
                                    .slice_tile::<m![Blk4], 1, Pair<m![K % (K / 2)], Pair<m![1 # Blk4], m![Sub4, T4]>>>(b),
                            );
                            contramap::<Codes512<X, K>, { Transport::Tdma }, (), _>(
                                device,
                                (staged.view(), LocalFirst(w * 4 + b), &mut codes),
                            );
                        };
                        put_blk(device, 0);
                        put_blk(device, 1);
                        put_blk(device, 2);
                        put_blk(device, 3);
                        drop(q_split);
                        let sc_cl0: DmTensor<f32, X, m![1 # 2], m![1 # 4, Lot16, T4], m![R8]> = dma(
                            device,
                            row_sc
                                .view()
                                .cluster_tile::<Cl<K>, 1, m![{ Cl<K> } = 1 # 2]>(0)
                                .slice_tile::<m![K % (K / 2)], 1, m![1 # 4, Lot16, T4]>(0),
                        );
                        contramap::<Scales512<X>, { Transport::Tdma }, (), _>(
                            device,
                            (sc_cl0.view(), LocalFirst(w), &mut scales),
                        );
                        (state_f, next)
                    };
                let w0 = load_wave(device, 0);
                let w0 = paste_wave(device, w0);
                let (state_f, w1) = run_wave(device, 0, w0, state_f);
                let (state_f, _) = run_wave(device, 1, w1.unwrap(), state_f);
                ChunkSolve::store_state(device, seat, state_f);
                (view::relabel(codes), view::relabel(scales))
            }
        }
    }

    pub mod proj {
        //! GDN `qkvz`, attention `q_gate_kv`, and gated output quantization projections across all regimes.

        use crate::tensor::hbm;
        use crate::tensor::layout::Cells;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::arithmetic::Pointwise;
        use super::super::ffn::few::{Chips, Row};
        use super::super::ffn::map::{
            CodedRows, Codes, HalfOut, Neighbors, Pairs, Pass, Products, RowCodes as PassCodes,
            RowScales as PassScales, Rows as HeldRows, ScaleVrf, Scales, Weights,
        };
        use super::super::ffn::paired::{MixedCodes128, MixedScales128};
        use super::super::ffn::tile::{RowCodes, RowScales};
        use super::super::ffn::{Hidden, Mixed};
        use super::super::quantized::RowsQuantized;
        use super::super::transpose::Transpose;
        pub use super::entry::{
            Ba512Dm, BaActDm, BaCodes, BaTiles, BaWtDm, BaWtHbm, DecayCodes, DecayConstsHbm, Entry,
            GateDm, HalfRowsHbm, NormedTile, OneGate, OneRates, ParamDm, RowEntry,
        };
        pub use super::proj_1k::{HalfCodes1k, HalfScales1k, WideProjection};
        use crate::primitives::contramap::moves::{dma, fill, hold, put};
        use crate::primitives::contramap::{AllGather, LocalFirst, Permute};
        use crate::primitives::{Transport, contramap};
        use crate::tensor::layout::SizeOf;

        axes![
            P80 = 80,
            Eight = 8,
            Half2 = 2,
            Blk2 = 2,
            Qkv5 = 5,
            Z3 = 3,
            U14 = 14,
            Q24 = 24,
            Kv4 = 4,
            BaSide = 4,
            Rows64 = 64,
            Rows128 = 128,
            Block256 = 256,
            Blk4 = 4,
            P4 = 4,
            Rg8 = 8,
            R8 = 8,
            Cl2 = 2,
        ];

        type Dm<D, C, S, E> = DmTensor<D, Chips, C, S, E>;
        type OnChips<D, E> = HbmTensor<D, Chips, E>;
        type Vrf<C, S, E> = VrfTensor<f32, Chips, C, S, E>;
        type Blk128 = m![Rows128 / 8];
        type OneDm<R, E> = Dm<bf16, m![1 # 2], m![R # 256], E>;
        /// The halves of each cluster's part of every row.
        type HalfDm<R> = Dm<bf16, Pairs<Qkvz>, m![R # 128, Half2], m![{ U1024 }]>;
        type PairWt<P> = (
            Codes<P, Chips, Pairs<P>>,
            Scales<P, Chips, Pairs<P>, Blk128>,
        );

        pub type QkvzPairedWt = (PairWt<Qkvz>, PairWt<Qkvz>);
        /// Weights of a pass with their scales in registers.
        type HeldPass = (PairWt<Qkvz>, ScaleVrf<Qkvz, Chips, Pairs<Qkvz>, Blk128>);
        /// 128 rows of a pass in registers, and what it makes of them.
        type Held128 = HeldRows<Qkvz, Chips, Pairs<Qkvz>, m![Rows128], Blk128>;
        type Kept128 = Products<Qkvz, Chips, Pairs<Qkvz>, m![Rows128], Blk128>;
        pub type VzOut256 =
            OnChips<bf16, Pair<m![1], Pair<Symbol<Half2>, m![Rows128, Z3, { U1024 }]>>>;

        // Heads that a chip has: of attention its queries, and its keys or values; of the recurrence its
        // values.
        axes![
            QHead = 12,
            KvHead = 2,
            Head = 256,
            VHead = 24,
            QkvzPass = 2048,
            QgkvPass = 1792,
            Pass4 = 4,
            P112 = 112,
            P128 = 128,
            P448 = 448,
            P512 = 512,
        ];

        /// The recurrent layers' queries, keys, values and gates, and attention's.
        pub struct Qkvz;
        pub struct Qgkv;

        impl Pass for Qkvz {
            type Passes = Pass4;
            type Out = QkvzPass;
            type In = Hidden;
            type OutPart = P512;
            type InPart = P80;
            type Kept = P128;
            type OutPacket = Eight;
            type InPacket = Eight;
            type Copies = m![4];
            type Splits = m![4];
            type Inputs = m![64];
        }

        impl Pass for Qgkv {
            type Passes = Pass4;
            type Out = QgkvPass;
            type In = Hidden;
            type OutPart = P448;
            type InPart = P80;
            type Kept = P112;
            type OutPacket = Eight;
            type InPacket = Eight;
            type Copies = m![4];
            type Splits = m![4];
            type Inputs = m![64];
        }

        /// The outputs that lie together: half of a pass.
        pub(super) type U1024 = Symbol<HalfOut<<Qkvz as Pass>::Out>>;
        /// A quarter of the mixer's width.
        pub(super) type F768 = Symbol<HalfOut<HalfOut<Mixed>>>;

        pub struct SmallDelta<R: AxisName> {
            pub qkv: OnChips<bf16, m![R, Qkv5, { U1024 }]>,
            pub z: OnChips<bf16, m![R, Z3, { U1024 }]>,
            pub beta: OnChips<bf16, m![R, VHead]>,
            pub decay: OnChips<f32, m![R, VHead]>,
        }

        /// [`SmallDelta`] of one row. Its decay, then its write strength, of each value head, a flit each.
        pub struct OneDelta<R: AxisName> {
            pub qkv: OnChips<bf16, m![R, Qkv5, { U1024 }]>,
            pub z: OnChips<bf16, m![R, Z3, { U1024 }]>,
            pub rates: OneRates,
        }

        pub struct QgkvOut<R: AxisName> {
            pub q: OnChips<bf16, m![R, QHead, Head]>,
            pub gate: OnChips<bf16, m![R, QHead, Head]>,
            pub k: OnChips<bf16, m![R, KvHead, Head]>,
            pub v: OnChips<bf16, m![R, KvHead, Head]>,
        }

        pub struct ValueGate256 {
            pub first: Products<Qkvz, Chips, Pairs<Qkvz>, m![Rows128], Blk128>,
            pub second: Products<Qkvz, Chips, Pairs<Qkvz>, m![Rows128], Blk128>,
        }

        /// Half the rows' gates before they reach HBM: the pass that starts them, then the one with the
        /// rest.
        pub struct GatePass256 {
            first: OneDm<Rows128, m![Half2, { U1024 }]>,
            rest: Products<Qkvz, Chips, Pairs<Qkvz>, m![Rows128], Blk128>,
        }

        /// Half the rows' values, then their gates.
        pub struct ValueRows256 {
            values: OneDm<Rows128, m![Half2, { U1024 }]>,
            gates: GatePass256,
        }

        macro_rules! dm_copy {
            ($dev:expr, $src:expr, $dst:expr, $ax:ty, $n:expr, $t:ty, $off:expr) => {
                fill(
                    $dev,
                    $src.view(),
                    view::tile::<$ax, $n, $t, _>($dst.view_mut(), $off),
                )
            };
        }

        macro_rules! dm_cut {
            ($dev:expr, $src:expr, $ax:ty, $n:expr, $t:ty, $off:expr) => {
                dma($dev, view::tile::<$ax, $n, $t, _>($src.view(), $off))
            };
        }

        /// What two passes give of every row's queries, gates, keys and values, half a head at a time.
        type GqaPass<R> = Dm<bf16, Pairs<Qgkv>, m![R # 256], m![U14, P128]>;

        /// The codes and scales of both chips' 64 rows, chip by chip, on each of them.
        pub type AllCodes = OnChips<f8e4m3, m![Half2, Hidden / 80, Rows64, Hidden % 80]>;
        pub type AllScales = OnChips<f32, m![Half2, Rows64]>;

        /// The rows' queries, keys and values, and their gates, as the halves of the passes' clusters fill
        /// them: four parts of the first pass, then one and three of the second.
        struct PutQkvz<R: AxisName> {
            qkv: OnChips<bf16, m![R, Qkv5, { U1024 }]>,
            z: OnChips<bf16, m![R, Z3, { U1024 }]>,
        }

        impl<R: AxisName> PutQkvz<R> {
            #[inline]
            fn new() -> Self {
                Self {
                    qkv: hbm(),
                    z: hbm(),
                }
            }

            /// The first four parts.
            #[inline]
            fn head(&mut self, device: &mut Device, halves: HalfDm<R>) {
                type Four = m![Qkv5 = 4];
                type Named<R> =
                    Dm<bf16, m![{ Four } / 2], m![R # 128, { Four } % 2], m![{ U1024 }]>;
                let halves: Named<R> = view::relabel(halves);
                put(
                    device,
                    halves.view(),
                    view::tile::<m![Qkv5], 4, m![R, Qkv5 = 4 #{!} Qkv5, { U1024 }], _>(
                        self.qkv.view_mut(),
                        0,
                    ),
                );
            }

            #[inline]
            fn tail(&mut self, device: &mut Device, halves: HalfDm<R>) {
                type Lone = m![{ Pairs<Qkvz> } = 1 # 2];
                type Half<R> = m![R # 128, 1 # Half2];
                let first = |at: usize| {
                    halves
                        .view()
                        .cluster_tile::<Pairs<Qkvz>, 1, Lone>(0)
                        .slice_tile::<m![Half2], 1, Half<R>>(at)
                };
                put(
                    device,
                    first(0),
                    view::tile::<m![Qkv5], 1, m![R, 1 #{!} Qkv5, { U1024 }], _>(
                        self.qkv.view_mut(),
                        4,
                    ),
                );
                put(
                    device,
                    first(1),
                    view::tile::<m![Z3], 1, m![R, 1 #{!} Z3, { U1024 }], _>(self.z.view_mut(), 0),
                );
                type Named<R> = Dm<bf16, Pairs<Qkvz>, m![R # 128, Z3 = 2], m![{ U1024 }]>;
                let halves: Named<R> = view::relabel(halves);
                put(
                    device,
                    halves.view().cluster_tile::<Pairs<Qkvz>, 1, Lone>(1),
                    view::tile::<m![Z3], 2, m![R, Z3 = 2 #{!} Z3, { U1024 }], _>(
                        self.z.view_mut(),
                        1,
                    ),
                );
            }
        }

        type SmallGroups<Pad> = m![Pad / 8 # 16];

        type SmallCopies<Pad> = m![{ Resize<Broadcast<16>, Symbol<SizeOf<m![Pad / 8]>>> } # 16];

        /// The weights of a pass over few rows, `Pad` in registers.
        pub type SmallPass<P, Pad> = (
            Codes<P, Chips, Pairs<P>>,
            Scales<P, Chips, Pairs<P>, SmallGroups<Pad>>,
        );

        /// A pair of passes over every row, the first of them run.
        pub struct Halfway128 {
            rows: Held128,
            first: Kept128,
            second: HeldPass,
            out: PutQkvz<Rows128>,
        }

        impl Halfway128 {
            #[inline]
            pub fn first(
                device: &mut Device,
                (p0, p1): QkvzPairedWt,
                (codes, scales): (&AllCodes, &AllScales),
            ) -> Self {
                let act = dma(device, codes);
                let sc = dma(device, scales);
                let rows = DeltaProjection::finish_pair::<Qkvz>(device, act, sc);
                let l0 = CodedRows::channel::<Qkvz, _, _, _>(device, &p0.1);
                let first = rows.by(device, &p0.0, &l0);
                drop((p0, l0));
                let l1 = CodedRows::channel::<Qkvz, _, _, _>(device, &p1.1);
                Self {
                    rows,
                    first,
                    second: (p1, l1),
                    out: PutQkvz::<Rows128>::new(),
                }
            }

            /// Every row's queries, keys and values, and its gates.
            #[inline]
            pub fn second(
                self,
                device: &mut Device,
            ) -> (
                OnChips<bf16, m![Rows128, Qkv5, { U1024 }]>,
                OnChips<bf16, m![Rows128, Z3, { U1024 }]>,
            ) {
                let Self {
                    rows,
                    first,
                    second: (p1, l1),
                    mut out,
                } = self;
                let k0 = DeltaProjection::by_halves::<_, _>(device, first);
                let k1 = rows.by(device, &p1.0, &l1);
                drop((rows, p1, l1));
                out.head(device, k0);
                let k1 = DeltaProjection::by_halves::<_, _>(device, k1);
                out.tail(device, k1);
                (out.qkv, out.z)
            }
        }

        /// A pair of passes over 256 rows, run over a chip's own half of them.
        pub struct Halfway256 {
            weights: [HeldPass; 2],
            own: [Kept128; 2],
            peer: (
                PassCodes<Qkvz, Chips, Pairs<Qkvz>, m![Rows128]>,
                PassScales<Qkvz, Chips, Pairs<Qkvz>, m![Rows128], Blk128>,
            ),
        }

        impl Halfway256 {
            #[inline]
            pub fn own(
                device: &mut Device,
                (p0, p1): QkvzPairedWt,
                (codes, scales): (&RowCodes<Rows128>, &RowScales<Rows128>),
                (rem_c, rem_s): (&RowCodes<Rows128>, &RowScales<Rows128>),
            ) -> Self {
                let (ca, sa) = DeltaProjection::stage_256::<Qkvz>(device, codes, scales);
                let ra = Held128::hold(device, &ca, &sa);
                drop((ca, sa));
                let l0 = CodedRows::channel::<Qkvz, _, _, _>(device, &p0.1);
                let k0 = ra.by(device, &p0.0, &l0);
                let peer = DeltaProjection::stage_256::<Qkvz>(device, rem_c, rem_s);
                let l1 = CodedRows::channel::<Qkvz, _, _, _>(device, &p1.1);
                let k1 = ra.by(device, &p1.0, &l1);
                drop(ra);
                Self {
                    weights: [(p0, l0), (p1, l1)],
                    own: [k0, k1],
                    peer,
                }
            }

            /// The first pass's queries, keys and values of every row, and the values and gates still in
            /// SRAM.
            #[inline]
            pub fn peer(
                self,
                device: &mut Device,
            ) -> (
                OnChips<bf16, m![Half2, Rows128, QkvzPass]>,
                [ValueGate256; 2],
            ) {
                let Self {
                    weights: [(p0, l0), (p1, l1)],
                    own: [k0, k1],
                    peer: (cb, sb),
                } = self;
                let rb = Held128::hold(device, &cb, &sb);
                drop((cb, sb));
                let h0 = rb.by(device, &p0.0, &l0);
                drop((p0, l0));
                let mut qk_h =
                    OnChips::<bf16, Pair<m![1], Pair<Symbol<Half2>, m![Rows128, QkvzPass]>>>::new();
                let mut store_qk = |device: &mut Device, kept: &Kept128, lf: usize| {
                    let r: Dm<bf16, Pairs<Qkvz>, m![Rows128 # 256], m![QkvzPass]> =
                        dma(device, kept);
                    type C0 = m![{ Pairs<Qkvz> } = 1 # 2];
                    let qk_dm: OneDm<Rows128, m![QkvzPass]> =
                        dma(device, r.view().cluster_tile::<Pairs<Qkvz>, 1, C0>(0));
                    DeltaProjection::put_lf(device, qk_dm.view(), lf, &mut qk_h);
                };
                store_qk(device, &k0, 0);
                store_qk(device, &h0, 1);
                let h1 = rb.by(device, &p1.0, &l1);
                drop((p1, l1, rb));
                let vg = [
                    ValueGate256 {
                        first: k0,
                        second: k1,
                    },
                    ValueGate256 {
                        first: h0,
                        second: h1,
                    },
                ];
                (view::relabel(qk_h), vg)
            }
        }

        /// The projections of a mixer, in passes.
        pub struct DeltaProjection;

        impl DeltaProjection {
            #[inline]
            pub(super) fn put_lf<
                D: MaterializableScalar,
                E: M + 'static,
                B: AxisName,
                T: M + 'static,
            >(
                device: &mut Device,
                src: DmTensorView<'_, D, Chips, impl M, impl M, impl M>,
                lf: usize,
                dst: &mut OnChips<D, Pair<E, Pair<Symbol<B>, T>>>,
            ) {
                contramap::<OnChips<D, Pair<E, Pair<Symbol<B>, T>>>, { Transport::Tdma }, (), _>(
                    device,
                    (src, LocalFirst(lf), dst),
                );
            }

            #[inline]
            fn uncluster<P: Pass, R: AxisName, E: Cells, B: M + 'static>(
                device: &mut Device,
                kept: Products<P, Chips, Pairs<P>, m![R], B>,
            ) -> (OneDm<R, E>, OneDm<R, E>) {
                type OutE<P> = Symbol<<P as Pass>::Out>;
                let raw: Dm<bf16, Pairs<P>, m![R # 256], OutE<P>> = dma(device, &kept);
                drop(kept);
                let st: Dm<bf16, Pairs<P>, m![R # 256], E> = view::relabel(raw);
                type Cl1<P> = m![{ Pairs<P> } = 1 # 2];
                let c0 = dma(device, st.view().cluster_tile::<Pairs<P>, 1, Cl1<P>>(0));
                let c1 = dma(device, st.view().cluster_tile::<Pairs<P>, 1, Cl1<P>>(1));
                (c0, c1)
            }

            /// Cluster `at` of a pass, a row a slice.
            #[inline]
            fn one_cluster(
                device: &mut Device,
                kept: &Products<Qkvz, Chips, Pairs<Qkvz>, m![Rows128], Blk128>,
                at: usize,
            ) -> OneDm<Rows128, m![Half2, { U1024 }]> {
                type One = m![{ Pairs<Qkvz> } = 1 # 2];
                let rows: OneDm<Rows128, m![QkvzPass]> =
                    dma(device, kept.view().cluster_tile::<Pairs<Qkvz>, 1, One>(at));
                view::relabel(rows)
            }

            /// The clusters of a pass, half a row a slice, which leave the cluster in more bursts at a
            /// time.
            #[inline]
            fn by_halves<R: AxisName, B: M + 'static>(
                device: &mut Device,
                kept: Products<Qkvz, Chips, Pairs<Qkvz>, m![R], B>,
            ) -> HalfDm<R> {
                let rows: Dm<bf16, Pairs<Qkvz>, m![R # 128, QkvzPass / 1024], m![QkvzPass % 1024]> =
                    dma(device, &kept);
                drop(kept);
                view::relabel(rows)
            }

            /// `N` half heads from `from` of cluster `cluster`, as those from `to` of every row of `out`.
            #[inline]
            fn put_apart<R: AxisName, To: AxisName, const N: usize>(
                device: &mut Device,
                pass: &GqaPass<R>,
                (cluster, from): (usize, usize),
                out: &mut OnChips<bf16, m![R, To, P128]>,
                to: usize,
            ) {
                let heads = view::tile::<m![U14], N, m![U14 = { N } # U14, P128], _>(
                    pass.view()
                        .cluster_tile::<Pairs<Qgkv>, 1, m![{ Pairs<Qgkv> } = 1 # 2]>(cluster),
                    from,
                );
                let heads = view::relabel::<
                    DmTensorView<
                        _,
                        Chips,
                        m![{ Pairs<Qgkv> } = 1 # 2],
                        m![R # 256],
                        m![To = { N } # U14, P128],
                    >,
                    _,
                >(heads);
                put(
                    device,
                    heads,
                    view::tile::<m![To], N, m![R, To = { N } #{!} To, P128], _>(out.view_mut(), to),
                );
            }

            /// The rows of two passes in HBM.
            #[inline]
            fn put_qgkv<R: AxisName>(
                device: &mut Device,
                first: GqaPass<R>,
                second: GqaPass<R>,
            ) -> QgkvOut<R> {
                let mut query = OnChips::<bf16, m![R, Q24, P128]>::new();
                let mut gate = OnChips::<bf16, m![R, Q24, P128]>::new();
                let mut key = OnChips::<bf16, m![R, Kv4, P128]>::new();
                let mut value = OnChips::<bf16, m![R, Kv4, P128]>::new();
                DeltaProjection::put_apart::<R, Kv4, 4>(device, &second, (1, 6), &mut key, 0);
                DeltaProjection::put_apart::<R, Kv4, 4>(device, &second, (1, 10), &mut value, 0);
                DeltaProjection::put_apart::<R, Q24, 14>(device, &first, (0, 0), &mut query, 0);
                DeltaProjection::put_apart::<R, Q24, 10>(device, &first, (1, 0), &mut query, 14);
                DeltaProjection::put_apart::<R, Q24, 4>(device, &first, (1, 10), &mut gate, 0);
                DeltaProjection::put_apart::<R, Q24, 14>(device, &second, (0, 0), &mut gate, 4);
                DeltaProjection::put_apart::<R, Q24, 6>(device, &second, (1, 0), &mut gate, 18);
                QgkvOut {
                    q: view::relabel(query),
                    gate: view::relabel(gate),
                    k: view::relabel(key),
                    v: view::relabel(value),
                }
            }

            #[inline]
            pub(super) fn join_qgkv<C: M + 'static, R: AxisName>(
                device: &mut Device,
                [p0, p1, p2, p3]: [Dm<bf16, C, m![R # 256], m![U14, P128]>; 4],
            ) -> (
                Dm<bf16, C, m![R # 256], m![Q24, P128]>,
                Dm<bf16, C, m![R # 256], m![Q24, P128]>,
                Dm<bf16, C, m![R # 256], m![Kv4, P128]>,
                Dm<bf16, C, m![R # 256], m![Kv4, P128]>,
            ) {
                type Seg<C, R, E> = Dm<bf16, C, m![R # 256], E>;
                let (mut q, mut g) = (
                    Seg::<C, R, m![Q24, P128]>::new(),
                    Seg::<C, R, m![Q24, P128]>::new(),
                );
                let p0: Seg<C, R, m![Q24 = 14, P128]> = view::relabel(p0);
                dm_copy!(device, p0, q, m![Q24], 14, m![Q24 = 14 #{!} Q24, P128], 0);
                drop(p0);
                let s10: Seg<C, R, m![U14 = 10, P128]> =
                    dm_cut!(device, p1, m![U14], 10, m![U14 = 10 # U14, P128], 0);
                let s10: Seg<C, R, m![Q24 = 10, P128]> = view::relabel(s10);
                dm_copy!(device, s10, q, m![Q24], 10, m![Q24 = 10 #{!} Q24, P128], 14);
                drop(s10);
                let s4: Seg<C, R, m![U14 = 4, P128]> =
                    dm_cut!(device, p1, m![U14], 4, m![U14 = 4 # U14, P128], 10);
                drop(p1);
                let s4: Seg<C, R, m![Q24 = 4, P128]> = view::relabel(s4);
                dm_copy!(device, s4, g, m![Q24], 4, m![Q24 = 4 #{!} Q24, P128], 0);
                drop(s4);
                let p2: Seg<C, R, m![Q24 = 14, P128]> = view::relabel(p2);
                dm_copy!(device, p2, g, m![Q24], 14, m![Q24 = 14 #{!} Q24, P128], 4);
                drop(p2);
                let s6: Seg<C, R, m![U14 = 6, P128]> =
                    dm_cut!(device, p3, m![U14], 6, m![U14 = 6 # U14, P128], 0);
                let s6: Seg<C, R, m![Q24 = 6, P128]> = view::relabel(s6);
                dm_copy!(device, s6, g, m![Q24], 6, m![Q24 = 6 #{!} Q24, P128], 18);
                drop(s6);
                let pk: Seg<C, R, m![U14 = 4, P128]> =
                    dm_cut!(device, p3, m![U14], 4, m![U14 = 4 # U14, P128], 6);
                let pv: Seg<C, R, m![U14 = 4, P128]> =
                    dm_cut!(device, p3, m![U14], 4, m![U14 = 4 # U14, P128], 10);
                drop(p3);
                (q, g, view::relabel(pk), view::relabel(pv))
            }

            /// Pass `at` of a projection of few rows.
            #[inline]
            pub fn load_small<P: Pass, Pad: AxisName>(
                device: &mut Device,
                weights: &Weights<P, Chips>,
                at: usize,
            ) -> SmallPass<P, Pad> {
                Neighbors::<P>::load_pass::<_, SmallCopies<Pad>, SmallGroups<Pad>>(
                    device, weights, at,
                )
            }

            /// [`qkvz_small`](Self::qkvz_small) of one row among `R`, whose first pass `p0` is loaded. No
            /// weight of the second projection changes slices.
            #[inline]
            pub fn qkvz_one<R: AxisName, Pad: AxisName>(
                device: &mut Device,
                p0: SmallPass<Qkvz, Pad>,
                weights: &Weights<Qkvz, Chips>,
                gate: OneGate,
                normed: &Row<R>,
            ) -> OneDelta<R> {
                type G<P> = m![P / 8 # 16];
                let row = OneGate::row(device, normed);
                let rows =
                    CodedRows::land_packed::<Qkvz, _, Pairs<Qkvz>, R, Pad>(device, normed, 1);
                let p1 = DeltaProjection::load_small::<Qkvz, Pad>(device, weights, 1);
                let rows = CodedRows::quantize_first::<Qkvz, _, _, Pad, G<Pad>>(device, rows);
                let rates = gate.project(device, row);
                let l0 = CodedRows::channel::<Qkvz, _, _, _>(device, &p0.1);
                let k0 = rows.by(device, &p0.0, &l0);
                let l1 = CodedRows::channel::<Qkvz, _, _, _>(device, &p1.1);
                // The first pass leaves while the second runs.
                let k1 = rows.by(device, &p1.0, &l1);
                drop((rows, p0, l0, p1, l1));
                let rates = rates.store(device);
                let mut out = PutQkvz::<R>::new();
                let k0: Products<Qkvz, Chips, Pairs<Qkvz>, m![R], G<R>> = view::relabel(k0);
                let k0 = DeltaProjection::by_halves::<_, _>(device, k0);
                out.head(device, k0);
                let k1: Products<Qkvz, Chips, Pairs<Qkvz>, m![R], G<R>> = view::relabel(k1);
                let k1 = DeltaProjection::by_halves::<_, _>(device, k1);
                out.tail(device, k1);
                OneDelta {
                    qkv: out.qkv,
                    z: out.z,
                    rates,
                }
            }

            #[inline]
            pub fn qkvz_small<R: AxisName, Pad: AxisName>(
                device: &mut Device,
                weights: &Weights<Qkvz, Chips>,
                ba: &BaWtHbm,
                consts: &DecayConstsHbm,
                normed: &Row<R>,
                live: usize,
            ) -> SmallDelta<R> {
                type G<P> = m![P / 8 # 16];
                type BaTrf<R> = TrfTensor<
                    bf16,
                    Chips,
                    m![2],
                    Pair<m![R / 8 # 32], m![Hidden / 640]>,
                    m![R % 8],
                    Pair<m![1], m![Hidden % 640]>,
                >;
                type Gate1<D, R> = Dm<D, m![1 # 2], m![R / 8 # 32, 1 # 8], m![R % 8, VHead]>;
                let a: BaWtDm = dma(device, (ba, 0usize));
                let ba_rows: BaActDm<m![2], m![R / 8 # 32], m![R % 8]> = dma(device, normed);
                let b: BaWtDm = dma(device, (ba, 1usize));
                let (dt, rate): (ParamDm, ParamDm) =
                    (dma(device, (consts, 0usize)), dma(device, (consts, 1usize)));
                let rows =
                    CodedRows::land_packed::<Qkvz, _, Pairs<Qkvz>, R, Pad>(device, normed, live);
                let p0 = DeltaProjection::load_small::<Qkvz, Pad>(device, weights, 0);
                // The scales move to their rows' groups behind the weights, and enter registers once the
                // rows' other projection is through.
                let (codes, scales) =
                    CodedRows::quantize_stage::<Qkvz, _, _, Pad, G<Pad>>(device, rows);
                let p1 = DeltaProjection::load_small::<Qkvz, Pad>(device, weights, 1);
                let ba_trf: BaTrf<R> = hold(device, &ba_rows);
                drop(ba_rows);
                let (beta_dm, decay_dm) =
                    RowEntry::project_ba::<_, _, _>(device, &ba_trf, (a, b), (dt, rate));
                drop(ba_trf);
                let rows = HeldRows::<Qkvz, _, _, _, _>::finish_scales(device, codes, &scales);
                let l0 = CodedRows::channel::<Qkvz, _, _, _>(device, &p0.1);
                let k0 = rows.by(device, &p0.0, &l0);
                drop((p0, l0));
                let b1: Gate1<bf16, R> = dma(
                    device,
                    beta_dm.view().cluster_tile::<m![2], 1, m![1 # 2]>(0),
                );
                let beta = dma(device, &b1);
                let d1: Gate1<f32, R> = dma(
                    device,
                    decay_dm.view().cluster_tile::<m![2], 1, m![1 # 2]>(0),
                );
                let decay = dma(device, &d1);
                drop((beta_dm, decay_dm));
                let mut out = PutQkvz::<R>::new();
                let k0: Products<Qkvz, Chips, Pairs<Qkvz>, m![R], G<R>> = view::relabel(k0);
                let k0 = DeltaProjection::by_halves::<_, _>(device, k0);
                out.head(device, k0);
                let l1 = CodedRows::channel::<Qkvz, _, _, _>(device, &p1.1);
                let k1 = rows.by(device, &p1.0, &l1);
                drop((rows, p1, l1));
                let k1: Products<Qkvz, Chips, Pairs<Qkvz>, m![R], G<R>> = view::relabel(k1);
                let k1 = DeltaProjection::by_halves::<_, _>(device, k1);
                out.tail(device, k1);
                SmallDelta {
                    qkv: out.qkv,
                    z: out.z,
                    beta,
                    decay,
                }
            }

            #[inline]
            pub fn qgkv_small<R: AxisName, Pad: AxisName>(
                device: &mut Device,
                weights: &Weights<Qgkv, Chips>,
                first: Option<SmallPass<Qgkv, Pad>>,
                normed: &Row<R>,
                live: usize,
            ) -> QgkvOut<R> {
                type G<P> = m![P / 8 # 16];
                let rows =
                    CodedRows::land_packed::<Qgkv, _, Pairs<Qgkv>, R, Pad>(device, normed, live);
                let (p0, early) = match first {
                    Some(first) => (
                        first,
                        Some(DeltaProjection::load_small::<Qgkv, Pad>(device, weights, 1)),
                    ),
                    None => (
                        DeltaProjection::load_small::<Qgkv, Pad>(device, weights, 0),
                        None,
                    ),
                };
                let rows = CodedRows::quantize_among::<Qgkv, _, _, R, Pad, G<Pad>>(device, rows);
                let p1 = early.unwrap_or_else(|| {
                    DeltaProjection::load_small::<Qgkv, Pad>(device, weights, 1)
                });
                let l0 = CodedRows::channel::<Qgkv, _, _, _>(device, &p0.1);
                let k0 = rows.by(device, &p0.0, &l0);
                drop((p0, l0));
                let l1 = CodedRows::channel::<Qgkv, _, _, _>(device, &p1.1);
                let k1 = rows.by(device, &p1.0, &l1);
                drop((rows, p1, l1));
                let k0: Products<Qgkv, Chips, Pairs<Qgkv>, m![R], G<R>> = view::relabel(k0);
                let k1: Products<Qgkv, Chips, Pairs<Qgkv>, m![R], G<R>> = view::relabel(k1);
                let pass = |device: &mut Device, kept| -> GqaPass<R> {
                    let rows: Dm<bf16, Pairs<Qgkv>, m![R # 256], m![QgkvPass]> = dma(device, &kept);
                    view::relabel(rows)
                };
                let first = pass(device, k0);
                let second = pass(device, k1);
                DeltaProjection::put_qgkv::<_>(device, first, second)
            }

            #[inline]
            pub fn load_pair(device: &mut Device, weights: &Weights<Qkvz, Chips>) -> QkvzPairedWt {
                let p0 = Neighbors::<Qkvz>::load_pass::<_, Blk128, Blk128>(device, weights, 0);
                let p1 = Neighbors::<Qkvz>::load_pass::<_, Blk128, Blk128>(device, weights, 1);
                (p0, p1)
            }

            #[inline]
            pub fn swap<R: AxisName>(
                device: &mut Device,
                c: &RowCodes<R>,
                s: &RowScales<R>,
            ) -> (RowCodes<R>, RowScales<R>) {
                (
                    contramap::<RowCodes<R>, { Transport::Tdma }, Permute<{ &[1, 0] }>, _>(
                        device, c,
                    ),
                    contramap::<RowScales<R>, { Transport::Tdma }, Permute<{ &[1, 0] }>, _>(
                        device, s,
                    ),
                )
            }

            #[inline]
            fn finish_pair<
                P: Pass<In = Hidden, InPart = P80, OutPacket = Eight, InPacket = Eight>,
            >(
                device: &mut Device,
                act: Dm<f8e4m3, m![2], m![4, Hidden / 80], m![Half2, Rows64, Hidden % 80]>,
                sc: Dm<f32, m![2], m![4, 4, 1 # 16], m![Half2, Rows64]>,
            ) -> HeldRows<P, Chips, Pairs<P>, m![Rows128], Blk128> {
                let act: Dm<f8e4m3, Pairs<P>, m![4, Hidden / 80], m![Rows128, Hidden % 80]> =
                    view::relabel(act);
                let sc_flat: Dm<f32, m![2], m![4, 4, 1 # 16], m![Rows128]> = view::relabel(sc);
                let sc_dm: Dm<f32, Pairs<P>, m![4, 4, { Blk128 }], m![Rows128 % 8]> =
                    dma(device, &sc_flat);
                drop(sc_flat);
                let (ar, sr) = (view::relabel(act), view::relabel(sc_dm));
                HeldRows::<P, Chips, Pairs<P>, m![Rows128], Blk128>::hold(device, &ar, &sr)
            }

            /// Every row where a pair of passes reads it, in the order the chips hold them.
            #[inline]
            pub fn gather(
                device: &mut Device,
                codes: &RowCodes<Rows64>,
                scales: &RowScales<Rows64>,
            ) -> (AllCodes, AllScales) {
                // Each chip holds a copy, which names none of them.
                type Copied<D, E> = HbmTensor<D, m![2], E>;
                type Codes = Copied<f8e4m3, m![{ Chips }, Hidden / 80, Rows64, Hidden % 80]>;
                type Lanes = Copied<f32, m![{ Chips }, Rows64]>;
                let codes =
                    contramap::<Codes, { Transport::Tdma }, AllGather, _>(device, codes.view());
                let scales =
                    contramap::<Lanes, { Transport::Tdma }, AllGather, _>(device, scales.view());
                let codes: Copied<_, m![Half2, Hidden / 80, Rows64, Hidden % 80]> =
                    view::relabel(codes);
                let scales: Copied<_, m![Half2, Rows64]> = view::relabel(scales);
                (view::relabel(codes), view::relabel(scales))
            }

            #[inline]
            pub fn qgkv_128(
                device: &mut Device,
                weights: &Weights<Qgkv, Chips>,
                (c, s): (&RowCodes<Rows64>, &RowScales<Rows64>),
            ) -> QgkvOut<Rows128> {
                let (codes, scales) = DeltaProjection::gather(device, c, s);
                let p0 = Neighbors::<Qgkv>::load_pass::<_, Blk128, Blk128>(device, weights, 0);
                let (act, sc) = (dma(device, &codes), dma(device, &scales));
                drop((codes, scales));
                let rows = DeltaProjection::finish_pair::<Qgkv>(device, act, sc);
                let l0 = CodedRows::channel::<Qgkv, _, _, _>(device, &p0.1);
                let p1 = Neighbors::<Qgkv>::load_pass::<_, Blk128, Blk128>(device, weights, 1);
                let k0 = rows.by(device, &p0.0, &l0);
                drop((p0, l0));
                let l1 = CodedRows::channel::<Qgkv, _, _, _>(device, &p1.1);
                let pass = |device: &mut Device, kept| -> GqaPass<Rows128> {
                    let rows: Dm<bf16, Pairs<Qgkv>, m![Rows128 # 256], m![QgkvPass]> =
                        dma(device, &kept);
                    view::relabel(rows)
                };
                let first = pass(device, k0);
                let k1 = rows.by(device, &p1.0, &l1);
                drop((rows, p1, l1));
                let second = pass(device, k1);
                DeltaProjection::put_qgkv::<_>(device, first, second)
            }

            #[inline]
            pub fn quantize_gated(
                device: &mut Device,
                tile: &Dm<bf16, m![Cl2], m![Rows64, P4], m![{ F768 }]>,
            ) -> (MixedCodes128, MixedScales128) {
                type ScDm = Dm<f32, m![Cl2], m![Rows64, 1 # 4], m![1 # 8]>;
                let sc: ScDm = RowsQuantized::scale_row(device, tile);
                let sc_vrf: Vrf<m![Cl2], m![Rows64, P4], m![1 # 8]> = hold(device, &sc);
                let q = RowsQuantized::encode_row(device, tile, &sc_vrf);
                drop(sc_vrf);
                let q_sp: Dm<f8e4m3, m![Cl2], m![Rg8, R8, P4], m![{ F768 } / 96, { F768 } % 96]> =
                    view::relabel(q);
                let staged: Dm<f8e4m3, m![Cl2], m![Rg8, P4, { F768 } / 96], m![R8, { F768 } % 96]> =
                    dma(device, &q_sp);
                drop(q_sp);
                let one: Dm<f32, m![Cl2], m![Rg8, R8, 1 # 4], m![1 # 8]> = view::relabel(sc);
                let gath: Dm<f32, m![Cl2], m![Rg8, 1 # 32], m![R8, 1 # 8]> = dma(device, &one);
                let packed = Transpose::gather(device, &gath);
                drop((one, gath));
                let mut codes = OnChips::<
                    f8e4m3,
                    Pair<m![P4, { F768 } / 96], Pair<Symbol<Half2>, m![Rg8, R8, { F768 } % 96]>>,
                >::new();
                let mut scales =
                    OnChips::<f32, Pair<m![1], Pair<Symbol<Half2>, m![Rg8, R8]>>>::new();
                DeltaProjection::put_lf(
                    device,
                    staged.view().cluster_tile::<m![Cl2], 1, m![1 # Cl2]>(0),
                    0,
                    &mut codes,
                );
                DeltaProjection::put_lf(
                    device,
                    packed.view().cluster_tile::<m![Cl2], 1, m![1 # Cl2]>(0),
                    0,
                    &mut scales,
                );
                DeltaProjection::put_lf(
                    device,
                    staged.view().cluster_tile::<m![Cl2], 1, m![1 # Cl2]>(1),
                    1,
                    &mut codes,
                );
                DeltaProjection::put_lf(
                    device,
                    packed.view().cluster_tile::<m![Cl2], 1, m![1 # Cl2]>(1),
                    1,
                    &mut scales,
                );
                (view::relabel(codes), view::relabel(scales))
            }

            #[inline]
            pub fn gate_128(
                device: &mut Device,
                attended: &OnChips<bf16, m![Cl2, Rows64, P4, { F768 }]>,
                gate: &OnChips<bf16, m![Cl2, Rows64, P4, { F768 }]>,
            ) -> (MixedCodes128, MixedScales128) {
                type TileB = Dm<bf16, m![Cl2], m![Rows64, P4], m![{ F768 }]>;
                let a: TileB = dma(device, attended);
                let g: TileB = dma(device, gate);
                let sig: TileB = Pointwise::sigmoid(device, &g);
                let prod: TileB = Pointwise::mul(device, (&a, &sig));
                drop((a, g, sig));
                DeltaProjection::quantize_gated(device, &prod)
            }

            #[inline]
            fn stage_256<
                P: Pass<In = Hidden, InPart = P80, OutPacket = Eight, InPacket = Eight>,
            >(
                device: &mut Device,
                c: &RowCodes<Rows128>,
                s: &RowScales<Rows128>,
            ) -> (
                PassCodes<P, Chips, Pairs<P>, m![Rows128]>,
                PassScales<P, Chips, Pairs<P>, m![Rows128], Blk128>,
            ) {
                let rc: Dm<f8e4m3, Pairs<P>, m![4, Hidden / 80], m![Rows128, Hidden % 80]> =
                    dma(device, c);
                let rs: Dm<f32, Pairs<P>, m![4, 4, { Blk128 }], m![Rows128 % 8]> = dma(device, s);
                (view::relabel(rc), view::relabel(rs))
            }

            /// The values of half the rows as slices hold them, before the spreads that fill SRAM.
            #[inline]
            pub fn take_values(device: &mut Device, passes: ValueGate256) -> ValueRows256 {
                let values = DeltaProjection::one_cluster(device, &passes.first, 1);
                drop(passes.first);
                let mixed = DeltaProjection::one_cluster(device, &passes.second, 0);
                ValueRows256 {
                    values,
                    gates: GatePass256 {
                        first: mixed,
                        rest: passes.second,
                    },
                }
            }

            #[inline]
            pub fn flush_values(
                device: &mut Device,
                rows: ValueRows256,
                lf: usize,
                v_h: &mut VzOut256,
            ) -> GatePass256 {
                let mut v_dm = OneDm::<Rows128, m![Z3, { U1024 }]>::new();
                let c2_v: OneDm<Rows128, m![{ U1024 }]> = dm_cut!(
                    device,
                    rows.gates.first,
                    m![Half2],
                    1,
                    m![1 # Half2, { U1024 }],
                    0
                );
                let c1_v: OneDm<Rows128, m![Z3 = 2, { U1024 }]> = view::relabel(rows.values);
                dm_copy!(
                    device,
                    c1_v,
                    v_dm,
                    m![Z3],
                    2,
                    m![Z3 = 2 #{!} Z3, { U1024 }],
                    0
                );
                drop(c1_v);
                dm_copy!(device, c2_v, v_dm, m![Z3], 1, m![1 #{!} Z3, { U1024 }], 2);
                drop(c2_v);
                DeltaProjection::put_lf(device, v_dm.view(), lf, v_h);
                rows.gates
            }

            #[inline]
            pub fn flush_gates(device: &mut Device, g: GatePass256, lf: usize, z_h: &mut VzOut256) {
                let c2_z: OneDm<Rows128, m![{ U1024 }]> =
                    dm_cut!(device, g.first, m![Half2], 1, m![1 # Half2, { U1024 }], 1);
                drop(g.first);
                let rest: OneDm<Rows128, m![Half2, { U1024 }]> =
                    DeltaProjection::one_cluster(device, &g.rest, 1);
                drop(g.rest);
                let mut z_dm = OneDm::<Rows128, m![Z3, { U1024 }]>::new();
                dm_copy!(device, c2_z, z_dm, m![Z3], 1, m![1 #{!} Z3, { U1024 }], 0);
                drop(c2_z);
                let c3_z: OneDm<Rows128, m![Z3 = 2, { U1024 }]> = view::relabel(rest);
                dm_copy!(
                    device,
                    c3_z,
                    z_dm,
                    m![Z3],
                    2,
                    m![Z3 = 2 #{!} Z3, { U1024 }],
                    1
                );
                DeltaProjection::put_lf(device, z_dm.view(), lf, z_h);
            }

            #[inline]
            pub fn qgkv_256(
                device: &mut Device,
                weights: &Weights<Qgkv, Chips>,
                (codes, scales): (&RowCodes<Rows128>, &RowScales<Rows128>),
            ) -> QgkvOut<Block256> {
                let (ca, sa) = DeltaProjection::stage_256::<Qgkv>(device, codes, scales);
                let p0 = Neighbors::<Qgkv>::load_pass::<_, Blk128, Blk128>(device, weights, 0);
                let p1 = Neighbors::<Qgkv>::load_pass::<_, Blk128, Blk128>(device, weights, 1);
                let (rem_c, rem_s) = DeltaProjection::swap::<_>(device, codes, scales);
                let ra = HeldRows::<Qgkv, Chips, Pairs<Qgkv>, m![Rows128], Blk128>::hold(
                    device, &ca, &sa,
                );
                drop((ca, sa));
                let l0 = CodedRows::channel::<Qgkv, _, _, _>(device, &p0.1);
                let k0 = ra.by(device, &p0.0, &l0);
                let l1 = CodedRows::channel::<Qgkv, _, _, _>(device, &p1.1);
                let k1 = ra.by(device, &p1.0, &l1);
                drop(ra);
                let (cb, sb) = DeltaProjection::stage_256::<Qgkv>(device, &rem_c, &rem_s);
                drop((rem_c, rem_s));
                let rb = HeldRows::<Qgkv, Chips, Pairs<Qgkv>, m![Rows128], Blk128>::hold(
                    device, &cb, &sb,
                );
                drop((cb, sb));
                let h0 = rb.by(device, &p0.0, &l0);
                drop((p0, l0));
                type QH = OnChips<bf16, Pair<m![1], Pair<Symbol<Half2>, m![Rows128, Q24, P128]>>>;
                type KvH = OnChips<bf16, Pair<m![1], Pair<Symbol<Half2>, m![Rows128, Kv4, P128]>>>;
                let (mut q_h, mut g_h, mut k_h, mut v_h) =
                    (QH::new(), QH::new(), KvH::new(), KvH::new());
                let mut store_half = |device: &mut Device,
                                      a: Products<
                    Qgkv,
                    Chips,
                    Pairs<Qgkv>,
                    m![Rows128],
                    Blk128,
                >,
                                      b: Products<
                    Qgkv,
                    Chips,
                    Pairs<Qgkv>,
                    m![Rows128],
                    Blk128,
                >,
                                      lf: usize| {
                    let (c0, c1) =
                        DeltaProjection::uncluster::<Qgkv, Rows128, m![U14, P128], _>(device, a);
                    let (c2, c3) =
                        DeltaProjection::uncluster::<Qgkv, Rows128, m![U14, P128], _>(device, b);
                    let (qd, gd, kd, vd) =
                        DeltaProjection::join_qgkv::<m![1 # 2], Rows128>(device, [c0, c1, c2, c3]);
                    DeltaProjection::put_lf(device, qd.view(), lf, &mut q_h);
                    DeltaProjection::put_lf(device, gd.view(), lf, &mut g_h);
                    DeltaProjection::put_lf(device, kd.view(), lf, &mut k_h);
                    DeltaProjection::put_lf(device, vd.view(), lf, &mut v_h);
                };
                store_half(device, k0, k1, 0);
                let h1 = rb.by(device, &p1.0, &l1);
                drop((p1, l1, rb));
                store_half(device, h0, h1, 1);
                QgkvOut {
                    q: view::relabel(q_h),
                    gate: view::relabel(g_h),
                    k: view::relabel(k_h),
                    v: view::relabel(v_h),
                }
            }
        }
    }

    pub mod proj_1k {
        //! 1024-row 2-half `AllGather`-overlapped GDN/attention projections and `gate_quant_k32`.

        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::arithmetic::Pointwise;
        use super::super::ffn::Hidden;
        use super::super::ffn::few::Chips;
        use super::super::ffn::map::{
            CodedRows, Codes, Pass, Products, Rows as HeldRows, Same, Scales, Weights,
        };
        use super::super::quantized::RowsQuantized;
        use super::super::transpose::Transpose;
        use super::proj::{
            Block256, Cl2, DeltaProjection, Eight, F768, Half2, Head, Kv4, KvHead, P4, P80, P128,
            Q24, QHead, Qgkv, QgkvPass, Qkvz, QkvzPass, Rows64, Rows128, U14, U1024, Z3,
        };
        use crate::primitives::contramap::moves::{dma, hold, put};

        type Dm<D, C, S, E> = DmTensor<D, Chips, C, S, E>;
        type OnChips<D, E> = HbmTensor<D, Chips, E>;
        type Vrf<C, S, E> = VrfTensor<f32, Chips, C, S, E>;
        type Blk128 = m![Rows128 / 8];
        type Cl1k = m![Block256 / 128];
        type Pass1k<P> = (Codes<P, Chips, Cl1k>, Scales<P, Chips, Cl1k, Blk128>);
        type Prod1k<P> = Products<P, Chips, Cl1k, m![Rows128], Blk128>;
        type Qkvz1kOut = (
            OnChips<bf16, m![P4, Block256, { U1024 }]>,
            OnChips<bf16, m![P4, Block256, { U1024 }]>,
            OnChips<bf16, m![P4, Block256, Z3, { U1024 }]>,
            OnChips<bf16, m![P4, Block256, Z3, { U1024 }]>,
        );
        type Qgkv1kOut = (
            OnChips<bf16, m![P4, Block256, QHead, Head]>,
            OnChips<bf16, m![P4, Block256, QHead, Head]>,
            OnChips<bf16, m![P4, Block256, KvHead, Head]>,
            OnChips<bf16, m![P4, Block256, KvHead, Head]>,
        );

        pub type HalfCodes1k =
            OnChips<f8e4m3, m![{ Chips }, Block256 / 128, Hidden / 80, Rows128, Hidden % 80]>;
        pub type HalfScales1k = OnChips<f32, m![{ Chips }, Block256 / 128, Rows128]>;
        /// Half of each chip's quantized rows, on both chips.
        pub type Gathered1k = (HalfCodes1k, HalfScales1k);

        /// The projections of a mixer for the widest prompt chunk.
        pub struct WideProjection;

        impl WideProjection {
            #[inline]
            pub fn gate_k32<B: AxisName>(
                dev: &mut Device,
                attended: &OnChips<bf16, m![B, Cl2, Rows64, P4, { F768 }]>,
                gate: &OnChips<bf16, m![B, Cl2, Rows64, P4, { F768 }]>,
            ) -> (
                OnChips<
                    f8e4m3,
                    m![
                        B,
                        P4,
                        { F768 } / 96,
                        Cl2,
                        Rows64 / 8,
                        Rows64 % 8,
                        { F768 } % 96
                    ],
                >,
                OnChips<f32, m![B, Cl2, Rows64 / 8, Rows64 % 8]>,
            ) {
                type TileB = Dm<bf16, m![Cl2], m![Rows64, P4], m![{ F768 }]>;
                type ScDm = Dm<f32, m![Cl2], m![Rows64, 1 # 4], m![1 # 8]>;
                type StQ = Dm<
                    f8e4m3,
                    m![Cl2],
                    m![Rows64 / 8, P4, { F768 } / 96],
                    m![Rows64 % 8, { F768 } % 96],
                >;
                type StS = Dm<f32, m![Cl2], m![Rows64 / 8, 1 # 32], m![Rows64 % 8, 1 # 8]>;
                type CE = m![
                    P4,
                    { F768 } / 96,
                    Cl2,
                    Rows64 / 8,
                    Rows64 % 8,
                    { F768 } % 96
                ];
                type SE = m![Cl2, Rows64 / 8, Rows64 % 8];
                let mut codes = OnChips::<f8e4m3, Pair<m![1], Pair<Symbol<B>, CE>>>::new();
                let mut scales = OnChips::<f32, Pair<m![1], Pair<Symbol<B>, SE>>>::new();
                for b in 0..B::SIZE {
                    let a: TileB = dma(dev, (attended, b));
                    let g: TileB = dma(dev, (gate, b));
                    let sig: Dm<f32, m![Cl2], m![Rows64, P4], m![{ F768 }]> =
                        Pointwise::sigmoid(dev, &g);
                    let prod: TileB = Pointwise::mul(dev, (&a, &sig));
                    drop((a, g, sig));
                    let sc: ScDm = RowsQuantized::scale_row(dev, &prod);
                    let sc_vrf: Vrf<m![Cl2], m![Rows64, P4], m![1 # 8]> = hold(dev, &sc);
                    let q = RowsQuantized::encode_row(dev, &prod, &sc_vrf);
                    drop((prod, sc_vrf));
                    let staged: StQ = dma(dev, &q);
                    let gath: StS = dma(dev, &sc);
                    drop((q, sc));
                    let packed = Transpose::gather(dev, &gath);
                    DeltaProjection::put_lf(dev, staged.view(), b, &mut codes);
                    DeltaProjection::put_lf(dev, packed.view(), b, &mut scales);
                }
                (view::relabel(codes), view::relabel(scales))
            }

            #[inline]
            fn load_act<P: Pass<In = Hidden, InPart = P80, OutPacket = Eight, InPacket = Eight>>(
                dev: &mut Device,
                c_h: &HalfCodes1k,
                s_h: &HalfScales1k,
                idx: usize,
            ) -> HeldRows<P, Chips, Cl1k, m![Rows128], Blk128> {
                let rc: Dm<f8e4m3, Cl1k, m![4, Hidden / 80], m![Rows128, Hidden % 80]> =
                    dma(dev, (c_h, idx));
                let rs: Dm<f32, Cl1k, m![4, 4, { Blk128 }], m![Rows128 % 8]> = dma(dev, (s_h, idx));
                let (rc, rs) = (view::relabel(rc), view::relabel(rs));
                HeldRows::<P, Chips, Cl1k, m![Rows128], Blk128>::hold(dev, &rc, &rs)
            }

            #[inline]
            fn run_first<
                P: Pass<In = Hidden, InPart = P80, OutPacket = Eight, InPacket = Eight>,
            >(
                dev: &mut Device,
                weights: &Weights<P, Chips>,
                (a0c, a0s): &Gathered1k,
            ) -> ([Pass1k<P>; 4], [Prod1k<P>; 8]) {
                let load_w = |dev: &mut Device, pass: usize| {
                    let (wc, ws) = Same::<P>::load_pass::<_, Blk128, Blk128>(dev, weights, pass);
                    (view::relabel(wc), view::relabel(ws))
                };
                let ra0 = WideProjection::load_act::<P>(dev, a0c, a0s, 0);
                let (w0, ws0) = load_w(dev, 0);
                let l0 = CodedRows::channel::<P, _, _, _>(dev, &ws0);
                let o0_0 = ra0.by(dev, &w0, &l0);
                let rb0 = WideProjection::load_act::<P>(dev, a0c, a0s, 1);
                let (w1, ws1) = load_w(dev, 1);
                let o0_2 = rb0.by(dev, &w0, &l0);
                drop(l0);
                let l1 = CodedRows::channel::<P, _, _, _>(dev, &ws1);
                let (w2, ws2) = load_w(dev, 2);
                let (o1_0, o1_2) = (ra0.by(dev, &w1, &l1), rb0.by(dev, &w1, &l1));
                drop(l1);
                let l2 = CodedRows::channel::<P, _, _, _>(dev, &ws2);
                let (w3, ws3) = load_w(dev, 3);
                let (o2_0, o2_2) = (ra0.by(dev, &w2, &l2), rb0.by(dev, &w2, &l2));
                drop(l2);
                let l3 = CodedRows::channel::<P, _, _, _>(dev, &ws3);
                let (o3_0, o3_2) = (ra0.by(dev, &w3, &l3), rb0.by(dev, &w3, &l3));
                let ws = [(w0, ws0), (w1, ws1), (w2, ws2), (w3, ws3)];
                let os = [o0_0, o0_2, o1_0, o1_2, o2_0, o2_2, o3_0, o3_2];
                (ws, os)
            }

            #[inline]
            pub fn qkvz_1k(
                dev: &mut Device,
                weights: &Weights<Qkvz, Chips>,
                [all0, (a1c, a1s)]: [Gathered1k; 2],
            ) -> Qkvz1kOut {
                type QkH = OnChips<bf16, m![P4, { Cl1k }, Rows128, { U1024 }]>;
                type VzH = OnChips<bf16, m![P4, { Cl1k }, Rows128, Z3, { U1024 }]>;
                type QkT = m![1 #{!} P4, { Cl1k }, Rows128, { U1024 }];
                type VzT = m![1 #{!} P4, { Cl1k }, Rows128, Z3, { U1024 }];
                type Vz2 = m![1 #{!} P4, { Cl1k }, Rows128, Z3 = 2 #{!} Z3, { U1024 }];
                type Vz1 = m![1 #{!} P4, { Cl1k }, Rows128, 1 #{!} Z3, { U1024 }];
                type HalfDm = Dm<bf16, Cl1k, m![Rows128 # 256], m![{ U1024 }]>;
                let (ws, os) = WideProjection::run_first::<Qkvz>(dev, weights, &all0);
                drop(all0);
                let [(w0, ws0), (w1, ws1), (w2, ws2), (w3, ws3)] = ws;
                let [o0_0, o0_2, o1_0, o1_2, o2_0, o2_2, o3_0, o3_2] = os;
                let (mut q, mut k, mut v, mut z) = (QkH::new(), QkH::new(), VzH::new(), VzH::new());
                let split = |dev: &mut Device, kept: Prod1k<Qkvz>| -> (HalfDm, HalfDm) {
                    let r: Dm<bf16, Cl1k, m![Rows128 # 256], m![QkvzPass]> = dma(dev, &kept);
                    drop(kept);
                    let s: Dm<bf16, Cl1k, m![Rows128 # 256], m![Half2, { U1024 }]> =
                        view::relabel(r);
                    let a = dma(
                        dev,
                        view::tile::<m![Half2], 1, m![1 # Half2, { U1024 }], _>(s.view(), 0),
                    );
                    let b = dma(
                        dev,
                        view::tile::<m![Half2], 1, m![1 # Half2, { U1024 }], _>(s.view(), 1),
                    );
                    (a, b)
                };
                let put_qk = |dev: &mut Device, kept, q: &mut QkH, k: &mut QkH, t: usize| {
                    let (a, b) = split(dev, kept);
                    put(
                        dev,
                        a.view(),
                        view::tile::<m![P4], 1, QkT, _>(q.view_mut(), t),
                    );
                    put(
                        dev,
                        b.view(),
                        view::tile::<m![P4], 1, QkT, _>(k.view_mut(), t),
                    );
                };
                let put_vz2 =
                    |dev: &mut Device, kept: Prod1k<Qkvz>, dst: &mut VzH, t: usize, off: usize| {
                        let r: Dm<bf16, Cl1k, m![Rows128 # 256], m![QkvzPass]> = dma(dev, &kept);
                        drop(kept);
                        let s: Dm<bf16, Cl1k, m![Rows128 # 256], m![Z3 = 2, { U1024 }]> =
                            view::relabel(r);
                        let dv = view::tile::<m![Z3], 2, Vz2, _>(
                            view::tile::<m![P4], 1, VzT, _>(dst.view_mut(), t),
                            off,
                        );
                        put(dev, s.view(), dv);
                    };
                let put_vz1 = |dev: &mut Device, kept, v: &mut VzH, z: &mut VzH, t: usize| {
                    let (a, b) = split(dev, kept);
                    put(
                        dev,
                        a.view(),
                        view::tile::<m![Z3], 1, Vz1, _>(
                            view::tile::<m![P4], 1, VzT, _>(v.view_mut(), t),
                            2,
                        ),
                    );
                    put(
                        dev,
                        b.view(),
                        view::tile::<m![Z3], 1, Vz1, _>(
                            view::tile::<m![P4], 1, VzT, _>(z.view_mut(), t),
                            0,
                        ),
                    );
                };
                let ra1 = WideProjection::load_act::<Qkvz>(dev, &a1c, &a1s, 0);
                let l0 = CodedRows::channel::<Qkvz, _, _, _>(dev, &ws0);
                let o0_1 = ra1.by(dev, &w0, &l0);
                put_qk(dev, o0_0, &mut q, &mut k, 0);
                put_qk(dev, o0_2, &mut q, &mut k, 2);
                let rb1 = WideProjection::load_act::<Qkvz>(dev, &a1c, &a1s, 1);
                drop((a1c, a1s));
                let o0_3 = rb1.by(dev, &w0, &l0);
                drop((w0, ws0, l0));
                put_vz2(dev, o1_0, &mut v, 0, 0);
                put_vz2(dev, o1_2, &mut v, 2, 0);
                let l1 = CodedRows::channel::<Qkvz, _, _, _>(dev, &ws1);
                let o1_1 = ra1.by(dev, &w1, &l1);
                put_vz1(dev, o2_0, &mut v, &mut z, 0);
                put_vz1(dev, o2_2, &mut v, &mut z, 2);
                let o1_3 = rb1.by(dev, &w1, &l1);
                drop((w1, ws1, l1));
                put_vz2(dev, o3_0, &mut z, 0, 1);
                put_vz2(dev, o3_2, &mut z, 2, 1);
                let l2 = CodedRows::channel::<Qkvz, _, _, _>(dev, &ws2);
                let o2_1 = ra1.by(dev, &w2, &l2);
                put_qk(dev, o0_1, &mut q, &mut k, 1);
                put_qk(dev, o0_3, &mut q, &mut k, 3);
                let o2_3 = rb1.by(dev, &w2, &l2);
                drop((w2, ws2, l2));
                put_vz2(dev, o1_1, &mut v, 1, 0);
                put_vz2(dev, o1_3, &mut v, 3, 0);
                let l3 = CodedRows::channel::<Qkvz, _, _, _>(dev, &ws3);
                let o3_1 = ra1.by(dev, &w3, &l3);
                put_vz1(dev, o2_1, &mut v, &mut z, 1);
                put_vz1(dev, o2_3, &mut v, &mut z, 3);
                let o3_3 = rb1.by(dev, &w3, &l3);
                drop((w3, ws3, l3, ra1, rb1));
                put_vz2(dev, o3_1, &mut z, 1, 1);
                put_vz2(dev, o3_3, &mut z, 3, 1);
                (
                    view::relabel(q),
                    view::relabel(k),
                    view::relabel(v),
                    view::relabel(z),
                )
            }

            #[inline]
            pub fn qgkv_1k(
                dev: &mut Device,
                weights: &Weights<Qgkv, Chips>,
                [all0, (a1c, a1s)]: [Gathered1k; 2],
            ) -> Qgkv1kOut {
                type QH = OnChips<bf16, m![P4, { Cl1k }, Rows128, Q24, P128]>;
                type KvH = OnChips<bf16, m![P4, { Cl1k }, Rows128, Kv4, P128]>;
                type QT = m![1 #{!} P4, { Cl1k }, Rows128, Q24, P128];
                type KvT = m![1 #{!} P4, { Cl1k }, Rows128, Kv4, P128];
                let (ws, os) = WideProjection::run_first::<Qgkv>(dev, weights, &all0);
                drop(all0);
                let [(w0, ws0), (w1, ws1), (w2, ws2), (w3, ws3)] = ws;
                let [o0_0, o0_2, o1_0, o1_2, o2_0, o2_2, o3_0, o3_2] = os;
                let (mut q, mut g, mut k, mut v) = (QH::new(), QH::new(), KvH::new(), KvH::new());
                let mut store_tile = |dev: &mut Device,
                                      [a, b, c, d]: [Prod1k<Qgkv>; 4],
                                      t: usize| {
                    let to_st =
                        |dev: &mut Device, kept| -> Dm<bf16, Cl1k, m![Rows128 # 256], m![U14, P128]> {
                            let r: Dm<bf16, Cl1k, m![Rows128 # 256], m![QgkvPass]> = dma(dev, &kept);
                            drop(kept);
                            view::relabel(r)
                        };
                    let sts = [to_st(dev, a), to_st(dev, b), to_st(dev, c), to_st(dev, d)];
                    let (qd, gd, kd, vd) = DeltaProjection::join_qgkv::<Cl1k, Rows128>(dev, sts);
                    put(
                        dev,
                        qd.view(),
                        view::tile::<m![P4], 1, QT, _>(q.view_mut(), t),
                    );
                    put(
                        dev,
                        gd.view(),
                        view::tile::<m![P4], 1, QT, _>(g.view_mut(), t),
                    );
                    put(
                        dev,
                        kd.view(),
                        view::tile::<m![P4], 1, KvT, _>(k.view_mut(), t),
                    );
                    put(
                        dev,
                        vd.view(),
                        view::tile::<m![P4], 1, KvT, _>(v.view_mut(), t),
                    );
                };
                let ra1 = WideProjection::load_act::<Qgkv>(dev, &a1c, &a1s, 0);
                let l0 = CodedRows::channel::<Qgkv, _, _, _>(dev, &ws0);
                let o0_1 = ra1.by(dev, &w0, &l0);
                store_tile(dev, [o0_0, o1_0, o2_0, o3_0], 0);
                let rb1 = WideProjection::load_act::<Qgkv>(dev, &a1c, &a1s, 1);
                drop((a1c, a1s));
                let o0_3 = rb1.by(dev, &w0, &l0);
                drop((w0, ws0, l0));
                let l1 = CodedRows::channel::<Qgkv, _, _, _>(dev, &ws1);
                let o1_1 = ra1.by(dev, &w1, &l1);
                store_tile(dev, [o0_2, o1_2, o2_2, o3_2], 2);
                let o1_3 = rb1.by(dev, &w1, &l1);
                drop((w1, ws1, l1));
                let l2 = CodedRows::channel::<Qgkv, _, _, _>(dev, &ws2);
                let o2_1 = ra1.by(dev, &w2, &l2);
                let l3 = CodedRows::channel::<Qgkv, _, _, _>(dev, &ws3);
                let o3_1 = ra1.by(dev, &w3, &l3);
                drop(ra1);
                // A tile leaves behind the passes of the last one, which load nothing.
                store_tile(dev, [o0_1, o1_1, o2_1, o3_1], 1);
                let o2_3 = rb1.by(dev, &w2, &l2);
                drop((w2, ws2, l2));
                let o3_3 = rb1.by(dev, &w3, &l3);
                drop((w3, ws3, l3, rb1));
                store_tile(dev, [o0_3, o1_3, o2_3, o3_3], 3);
                (
                    view::relabel(q),
                    view::relabel(g),
                    view::relabel(k),
                    view::relabel(v),
                )
            }
        }
    }

    pub mod strengths {
        //! How strongly one row writes the states of its value heads, and how fast they decay.

        use crate::tensor::prelude::*;

        axes![Gates = 32, Kind = 2];
    }

    pub mod token {
        //! One token of one request whose last rows of every filter lie in one entry: every part goes
        //! through one filter, and what changes clusters goes through HBM.
        //!
        //! [`Landed`], [`Filtered`], [`Recalled`]: each step starts with passes that move nothing, so its
        //! caller lands what comes next right before it.

        use crate::tensor::hbm;
        use crate::tensor::layout::Cells;
        use crate::tensor::layout::SizeOf;
        use crate::tensor::prelude::*;
        use crate::tensor::view;

        use super::super::moments::Moments;
        use super::decode::{HeadGain, KeyDm, One, Rates, Token, TokenStep};
        use super::map::{Cl, Dk, Dv, Filters, Keys, Part, StateSl, States, Tap, Values};
        use super::memory::Seat;
        use crate::functional::normalization::EPSILON;
        use crate::primitives::contramap::moves::{dma, fill, hold, put, switch_hold};
        use crate::primitives::{ZipWith, zip_with};

        axes![Side = 2];

        /// Every part on every slice of the states.
        type Units<D, X, K, E> = DmTensor<D, X, Cl<K>, StateSl<K>, Pair<m![Part, One], E>>;

        /// A value of each head on the first slice of its states.
        type HeadRates<X, K, R> =
            DmTensor<f32, X, Cl<K>, m![K % (K / 2) # 4, 1 # 64], m![One, R, 1 # 8]>;

        type Chan = m![Part, Dk % 64];

        /// The taps of every filter and the gain of the gated norm.
        pub type Fixed<X, K> = (
            KeyDm<X, K, m![{ Chan } / 8, Tap, { Chan } % 8]>,
            DmTensor<bf16, X, Cl<K>, m![1 # 256], m![Dv]>,
        );

        type Whole<K> = m![K % (K / 2) # 4, Dv / 4, 2];
        type OneValue<X, K, R> = Values<bf16, X, K, R, One, m![Dv % 4 # 8]>;

        /// A token's rows behind the ones before them, how it moves the states, and the states.
        pub struct Landed<X: M, K: AxisName, R: AxisName> {
            decay: HeadRates<X, K, R>,
            beta: HeadRates<X, K, R>,
            state: States<bf16, X, K, R, One>,
            window: KeyDm<X, K, m![Tap, { Chan }]>,
        }

        impl<X: M + 'static, K: AxisName, R: AxisName> Landed<X, K, R> {
            /// Lands a token's features, and the decay and then the write strength of each of its value
            /// heads.
            #[inline]
            pub fn land<W: AxisName>(
                device: &mut Device,
                rows: &HbmTensor<bf16, X, m![W, Part, K, Dk]>,
                rates: &HbmTensor<f32, X, m![Side, K, R, 1 # 8]>,
                seat: &Seat<'_, X, K, R>,
            ) -> Self {
                let rate = |device: &mut Device, at: usize| -> HeadRates<X, K, R> {
                    let rate =
                        view::tile::<m![Side], 1, m![1 # Side, K, R, 1 # 8], _>(rates.view(), at);
                    dma(device, rate)
                };
                let (decay, beta) = (rate(device, 0), rate(device, 1));
                let state: States<bf16, X, K, R, One> = dma(device, seat.state());
                let mut window = KeyDm::<X, K, m![Tap, { Chan }]>::new();
                // Names the rows as the window does, in their places.
                let past: HbmTensorView<'_, bf16, X, m![Tap = 3, Part, K, Dk]> =
                    view::relabel(seat.rows());
                fill(
                    device,
                    past,
                    view::tile::<m![Tap], 3, m![Tap = 3 #{!} Tap, { Chan }], _>(
                        window.view_mut(),
                        0,
                    ),
                );
                fill(
                    device,
                    view::tile::<m![W], 1, m![1 # W, Part, K, Dk], _>(rows.view(), 0),
                    view::tile::<m![Tap], 1, m![Tap = 1 #{!} Tap, { Chan }], _>(
                        window.view_mut(),
                        3,
                    ),
                );
                Self {
                    decay,
                    beta,
                    state,
                    window,
                }
            }

            /// Filters the rows and stores the last of them. Registers fill and the filter runs before
            /// anything moves again.
            #[inline]
            pub fn filter(
                self,
                device: &mut Device,
                (taps, gain): Fixed<X, K>,
                root: &DmTensor<f32, X, Cl<K>, StateSl<K>, m![1 # 8]>,
                seat: &mut Seat<'_, X, K, R>,
            ) -> Filtered<X, K, R> {
                let Self {
                    decay,
                    beta,
                    state,
                    window,
                } = self;
                let gain = TokenStep::head_gain(device, &gain);
                let beta: Rates<X, K, R> = switch_hold(device, &beta);
                let decay: Rates<X, K, R> = switch_hold(device, &decay);
                let root: VrfTensor<f32, X, Cl<K>, StateSl<K>, m![1 # 8]> = hold(device, root);

                let rows = TokenStep::convolve::<_, _, _, Chan>(device, &window, &taps);
                drop(taps);
                let past =
                    view::tile::<m![Tap], 3, m![Tap = 3 # Tap, { Chan }], _>(window.view(), 1);
                // As in `land`.
                let kept: HbmTensorViewMut<'_, bf16, X, m![Tap = 3, Part, K, Dk]> =
                    view::relabel(seat.rows_mut());
                put(device, past, kept);
                drop(window);

                let values =
                    view::tile::<m![Part], 3, m![Part = 3 # Part, Dk % 64], _>(rows.view(), 2);
                let mut parts = hbm::<bf16, X, m![Part = 3, K, Dk]>();
                put(device, values, parts.view_mut());
                // Three parts of `K` heads are `R` heads of each of the `K`, in the same order.
                let values = view::front::<
                    m![1],
                    Symbol<SizeOf<m![Part = 3, K, Dk]>>,
                    m![K, R, Dv],
                    m![1],
                    _,
                >(parts.view());
                let value: DmTensor<bf16, X, Cl<K>, Whole<K>, m![One, R, Dv % 4 # 8]> =
                    dma(device, values);
                let value: OneValue<X, K, R> = view::relabel(value);
                let rows: KeyDm<X, K, Pair<m![Part, One], m![Dk % 64]>> = view::relabel(rows);
                let rows: Units<bf16, X, K, m![Dk % 64]> = dma(device, &rows);
                Filtered {
                    rows,
                    value,
                    rates: (beta, decay),
                    root,
                    state,
                    gain,
                }
            }
        }

        /// A token's filtered rows on the slices of the states.
        pub struct Filtered<X: M, K: AxisName, R: AxisName> {
            rows: Units<bf16, X, K, m![Dk % 64]>,
            value: OneValue<X, K, R>,
            rates: (Rates<X, K, R>, Rates<X, K, R>),
            root: VrfTensor<f32, X, Cl<K>, StateSl<K>, m![1 # 8]>,
            state: States<bf16, X, K, R, One>,
            gain: HeadGain<X, K, R>,
        }

        impl<X: M + 'static, K: AxisName, R: AxisName> Filtered<X, K, R> {
            /// What the states hold under the token's key.
            #[inline]
            pub fn recall(self, device: &mut Device) -> Recalled<X, K, R> {
                let Self {
                    rows,
                    value,
                    rates: (beta, decay),
                    root,
                    state,
                    gain,
                } = self;
                let inverse = OneToken::unit::<X, K, Whole<K>>(device, &rows);
                let head = |device: &mut Device, part: usize| {
                    let row = view::tile::<m![Part], 1, Pair<m![1 # Part, One], m![Dk % 64]>, _>(
                        rows.view(),
                        part,
                    )
                    .unpad::<m![One, Dk % 64]>();
                    type Of = Pair<m![1 # Part, One], m![1 # 8]>;
                    let inverse = view::tile::<m![Part], 1, Of, _>(inverse.view(), part);
                    let inverse: VrfTensor<f32, X, Cl<K>, StateSl<K>, Of> = hold(device, inverse);
                    if part == 0 {
                        zip_with(
                            device,
                            ZipWith::<Keys<X, K, One>>::on(|x, (by, root)| x.mul(by).mul1(root)),
                            (row, (&inverse, &root)),
                        )
                    } else {
                        zip_with(
                            device,
                            ZipWith::<Keys<X, K, One>>::on(|x, by| x.mul(by)),
                            (row, &inverse),
                        )
                    }
                };
                let query = head(device, 0);
                let key = head(device, 1);
                let recalled = TokenStep::recall(device, &state, &key);
                Recalled {
                    state,
                    recalled,
                    token: Token {
                        query,
                        key,
                        value,
                        beta,
                        decay,
                    },
                    gain,
                }
            }
        }

        /// A token, ready to move the states.
        pub struct Recalled<X: M, K: AxisName, R: AxisName> {
            state: States<bf16, X, K, R, One>,
            recalled: Values<f32, X, K, R, One, m![Dv % 4 # 8]>,
            token: Token<X, K, R>,
            gain: HeadGain<X, K, R>,
        }

        impl<X: M + 'static, K: AxisName, R: AxisName> Recalled<X, K, R> {
            /// Moves and stores the states, and gates what the token reads of them.
            #[inline]
            pub fn respond<W: AxisName>(
                self,
                device: &mut Device,
                gate: &HbmTensor<bf16, X, m![W, K, R, Dv]>,
                seat: &mut Seat<'_, X, K, R>,
            ) -> HbmTensor<bf16, X, m![W, K, R, Dv]> {
                let Self {
                    state,
                    recalled,
                    token,
                    gain,
                } = self;
                let (state, read) = TokenStep::advance::<f32, _, _, _, _, _, _>(
                    device,
                    state,
                    recalled,
                    (&token.query, &token.key),
                    &token.value,
                    (&token.beta, &token.decay),
                );
                drop(token);
                put(device, state.view(), seat.state_mut());
                TokenStep::read_out(device, read, (gate, &gain))
            }
        }

        /// The operands of one token.
        pub struct OneToken;

        impl OneToken {
            #[inline]
            pub fn load_fixed<X: M + 'static, K: AxisName>(
                device: &mut Device,
                filters: &Filters<X, K>,
                gain: &HbmTensor<bf16, X, m![Dv]>,
            ) -> Fixed<X, K> {
                (dma(device, filters), dma(device, gain))
            }

            /// `1 / |x|` of every part, whose halves lie on neighbour slices.
            #[inline]
            fn unit<X: M + 'static, K: AxisName, Whole: Cells>(
                device: &mut Device,
                x: &Units<bf16, X, K, m![Dk % 64]>,
            ) -> Units<f32, X, K, m![1 # 8]> {
                type Lone<X, K, S> = DmTensor<f32, X, Cl<K>, S, Pair<m![Part, One], m![1 # 8]>>;
                let squares: Lone<X, K, Whole> =
                    Moments::square_sum::<Dk, _, _, _, _, _, _>(device, x);
                let inverse = Moments::inv_rms::<m![1], EPSILON, _, _, _, _>(device, &squares);
                view::relabel(inverse)
            }
        }
    }

    pub mod wy {
        //! Shared 32-row WY block-doubling math for chunked gated-delta prefill.

        use crate::primitives::contract::LaneMode;
        use crate::primitives::contramap::SwitchConfig;
        use crate::primitives::order::Lanes as _;
        use crate::tensor::dm;
        use crate::tensor::hbm;
        use crate::tensor::layout::Cells;
        use crate::tensor::layout::Named;
        use crate::tensor::scalar::Float;
        use crate::tensor::view;
        use core::marker::PhantomData;

        use crate::tensor::prelude::*;

        use super::super::arithmetic::Pointwise;
        use super::super::axis::AxisSum;
        use super::super::causal::Causal;
        use super::super::moments::Moments;
        use super::super::transpose::Transpose;
        use super::GatedDelta;
        use super::block::Repeated;
        use super::map::{Cl, Dk, Dv, Filters, Part, Past, Tap};
        use crate::functional::normalization::EPSILON;
        use crate::primitives::contract::product;
        use crate::primitives::contramap::moves::{dma, fill, hold, put};
        use crate::primitives::order::Packets;
        use crate::primitives::{
            Contract, Map, Transport, ZipWith, contract, contramap, map, zip_with,
        };
        use crate::tensor::layout::{SizeOf, Switched};

        axes![
            One = 1,
            QkBlk = 2,
            Blk2 = 2,
            Blk4 = 4,
            Blk8 = 8,
            Sub4 = 4,
            T4 = 4,
            K4 = 4,
            R8 = 8,
            H8 = 8,
            Mask9 = 9,
            Lot1 = 1,
            Lot4 = 4,
            Lot8 = 8,
            Lot16 = 16,
            Lot32 = 32,
            Lot48 = 48,
            Copy32 = 32,
            T = 32,
            U = 32,
            Col = 32,
            Ext35 = 35,
            Ks96 = 96,
            F384 = 384,
            Taps20 = 20,
        ];

        pub type WyMasksHbm<X> = HbmTensor<f32, X, m![Copy32, Mask9, T, U]>;
        pub type OneSetupSl<K, R> = m![K % (K / 2), R # 4, Lot1 # 8, 1 # 2];
        pub type SetupSl8<K, R> = m![K % (K / 2), R # 4, Lot8, 2];
        pub type WaveSetupSl<K, R> = m![K % (K / 2), Lot16 / 4, Lot16 % 4, R # 4];
        pub type LoopSl<K, R> = m![K % (K / 2), R # 4, Dv / 8];
        pub type LoopSl8<K, R> = m![K % (K / 2), R # 4, Dv % 64 / 8, Dv / 64];
        pub type WyScalarDm<X, K, Sl> = DmTensor<f32, X, Cl<K>, Sl, m![1 # 8]>;
        pub(super) type Sq<D, X, K, Sl> = DmTensor<D, X, Cl<K>, Sl, m![T, U]>;
        pub(super) type SqC<D, X, K, Sl> = DmTensor<D, X, Cl<K>, Sl, m![Col, U]>;
        pub(super) type WyVec<X, K, Sl> = DmTensor<f32, X, Cl<K>, Sl, m![T]>;
        pub(super) type StateLoop<D, X, K, Sl> = DmTensor<D, X, Cl<K>, Sl, m![One, Dv % 8, Dk]>;
        pub(super) type TileLoop<D, X, K, Sl> = DmTensor<D, X, Cl<K>, Sl, m![One, Dv % 8, T]>;
        pub(super) type KqSrcSl<K, R> = m![K % (K / 2), R # 4, 4, T / 8];
        pub(super) type KdSrcSl<K, R> = m![K % (K / 2), R # 4, Dk / 8];
        pub(super) type KqTrf<X, K, Sl> =
            TrfTensor<bf16, X, Cl<K>, Sl, m![T % 8], m![One, Dk / 16, T / 8, Dk % 16]>;
        pub(super) type KdTrf<X, K, Sl> =
            TrfTensor<bf16, X, Cl<K>, Sl, m![Dk % 8], m![One, T / 16, Dk / 8, T % 16]>;
        pub(super) type HistQkDm<X, K> =
            DmTensor<bf16, X, Cl<K>, m![K % (K / 2), Dk / 32 # 64], m![Past, Dk % 32]>;
        pub(super) type HistVDm<X, K, R> =
            DmTensor<bf16, X, Cl<K>, m![K % (K / 2), Dv / 32 # 64], m![Past, R, Dv % 32]>;
        pub(crate) type StateBurst<X, K, R> =
            DmTensor<bf16, X, Cl<K>, m![K % (K / 2) # 4, Dv / 4, Dk / 64], m![R, Dv % 4, Dk % 64]>;
        type ColTrf<X, K, Sl> =
            TrfTensor<bf16, X, Cl<K>, Sl, m![Col % 8], Pair<m![Col / 8], m![U]>>;

        /// [`WyMasksHbm`] loaded into SRAM on slice layout `Sl`.
        pub struct WyMasks<X: M, K: AxisName, Sl: M + 'static> {
            pub(super) strict: Sq<f32, X, K, Sl>,
            pub(super) lower: Sq<f32, X, K, Sl>,
            pub(super) eye: SqC<f32, X, K, Sl>,
            pub(super) rows: [SqC<f32, X, K, Sl>; 3],
            pub merges: [Sq<f32, X, K, Sl>; 3],
        }

        /// Intermediate state of `(I - M)^{-1}` block-doubling solve.
        pub(super) struct TriSolve<X: M, K: AxisName, Sl: M + 'static> {
            pub w: Sq<bf16, X, K, Sl>,
            w_col: SqC<bf16, X, K, Sl>,
            m_trf: ColTrf<X, K, Sl>,
        }

        /// Precomputed per-chunk Q/K terms before triangular solve and value projection.
        pub(super) struct QkPrep<X: M, K: AxisName, Sl: M + 'static> {
            pub eg: WyScalarDm<X, K, Sl>,
            pub ls_sq: Sq<bf16, X, K, Sl>,
            pub m_b: Sq<bf16, X, K, Sl>,
            pub kbg_b: DmTensor<bf16, X, Cl<K>, Sl, m![Dk, U]>,
            pub qg: DmTensor<bf16, X, Cl<K>, Sl, m![T, Dk]>,
            pub kd_b: DmTensor<bf16, X, Cl<K>, Sl, m![Dk, T]>,
            pub beta_w: WyVec<X, K, Sl>,
        }

        /// The value heads of a chip, padded to the whole packets that a transposition turns.
        #[derive(Clone, Debug)]
        struct TurnedOf<K, R>(PhantomData<fn() -> (K, R)>);

        impl<K: AxisName, R: AxisName> AxisName for TurnedOf<K, R> {
            const NAME: Ident = Ident::new("TurnedOf");
            const SIZE: usize = (K::SIZE * R::SIZE).next_multiple_of(8);
        }

        /// The products of a chunk's rows with their keys, and how the state decays between the rows.
        pub(super) struct Decaying<X: M, K: AxisName, Sl: M + 'static> {
            products: (Sq<f32, X, K, Sl>, Sq<f32, X, K, Sl>),
            rows: (
                DmTensor<bf16, X, Cl<K>, Sl, m![T, Dk]>,
                DmTensor<bf16, X, Cl<K>, Sl, m![T, Dk]>,
            ),
            beta: WyVec<X, K, Sl>,
            /// Of the whole chunk, from each row to its end, and from its start to each row before `exp`.
            whole: WyScalarDm<X, K, Sl>,
            tail: WyVec<X, K, Sl>,
            grown: WyVec<X, K, Sl>,
            diff: Sq<f32, X, K, Sl>,
            strict: Sq<f32, X, K, Sl>,
        }

        impl<X: M + 'static, K: AxisName, Sl: Cells> Decaying<X, K, Sl> {
            #[inline]
            pub(super) fn of(
                device: &mut Device,
                products: (Sq<f32, X, K, Sl>, Sq<f32, X, K, Sl>),
                rows: (
                    DmTensor<bf16, X, Cl<K>, Sl, m![T, Dk]>,
                    DmTensor<bf16, X, Cl<K>, Sl, m![T, Dk]>,
                ),
                (beta, decay_w): (WyVec<X, K, Sl>, WyVec<X, K, Sl>),
                masks: &WyMasks<X, K, Sl>,
            ) -> Self {
                let decay_u: DmTensor<f32, X, Cl<K>, Sl, m![U]> = view::relabel(decay_w);
                let decay_u_vrf: VrfTensor<f32, X, Cl<K>, Sl, m![U]> = hold(device, &decay_u);
                let g_sum: WyScalarDm<X, K, Sl> =
                    AxisSum::within_row::<{ ReduceOp::Sum }, U, _, _, _, _>(device, &decay_u);
                drop(decay_u);
                let eg: WyScalarDm<X, K, Sl> = Pointwise::exp(device, &g_sum);
                drop(g_sum);
                let lower: Sq<f32, X, K, Sl> = Pointwise::mul(device, (&masks.lower, &decay_u_vrf));
                drop(decay_u_vrf);
                let sums =
                    AxisSum::within::<{ ReduceOp::Sum }, U, _, _, _, _, _, _>(device, lower.view());
                drop(lower);
                let gcum = Transpose::gather(device, &sums);
                drop(sums);
                let from: VrfTensor<f32, X, Cl<K>, Sl, m![T]> = hold(device, &gcum);
                let less = view::relabel::<DmTensorView<_, X, Cl<K>, Sl, m![U]>, _>(gcum.view());
                let diff = map(
                    device,
                    Map::<Sq<f32, X, K, Sl>, Packets<m![T, U / 8], m![U % 8]>>::on(|x| {
                        x.fours().rsub(&from).eights()
                    }),
                    less,
                );
                drop(from);
                let last_row = view::tile::<m![T], 1, m![T = 1 # T, U], _>(diff.view(), 31)
                    .unpad::<m![T = 1, U]>();
                let last_u: DmTensor<f32, X, Cl<K>, Sl, m![U]> = map(
                    device,
                    Map::<DmTensor<f32, X, Cl<K>, Sl, m![U]>, Packets<m![U / 8], m![U % 8]>>::on(
                        |x| x.fours().exp().eights(),
                    ),
                    last_row,
                );
                let tail_t: WyVec<X, K, Sl> = view::relabel(last_u);
                let strict = BlockSolve::between(device, &diff, &masks.strict);
                Self {
                    products,
                    rows,
                    beta,
                    whole: eg,
                    tail: tail_t,
                    grown: gcum,
                    diff,
                    strict,
                }
            }

            /// What the solve and the state take of the rows.
            #[inline]
            pub(super) fn scale(
                self,
                device: &mut Device,
                (inv_sc, neg_one): (
                    &VrfTensor<f32, X, Cl<K>, Sl, m![1 # 8]>,
                    &VrfTensor<f32, X, Cl<K>, Sl, m![1 # 8]>,
                ),
                masks: &WyMasks<X, K, Sl>,
            ) -> QkPrep<X, K, Sl> {
                let Self {
                    products: (qkt, kkt),
                    rows: (q_raw, k_setup),
                    beta: beta_w,
                    whole: eg,
                    tail: tail_t,
                    grown: gcum,
                    diff,
                    strict: dec_st,
                } = self;
                let dec_lo = BlockSolve::between(device, &diff, &masks.lower);
                drop(diff);
                let ls_sq: Sq<bf16, X, K, Sl> = Pointwise::mul(device, (&qkt, &dec_lo));
                drop((qkt, dec_lo));
                let beta_vrf: VrfTensor<f32, X, Cl<K>, Sl, m![T]> = hold(device, &beta_w);
                let l_0: Sq<f32, X, K, Sl> = Pointwise::mul(device, (&kkt, &dec_st));
                drop((kkt, dec_st));
                let l_1: Sq<f32, X, K, Sl> = Pointwise::mul(device, (&l_0, &beta_vrf));
                drop((l_0, beta_vrf));
                let m_b = BlockSolve::times(device, &l_1, neg_one);
                drop(l_1);
                let exp_g: WyVec<X, K, Sl> = Pointwise::exp(device, &gcum);
                drop(gcum);
                let exp_g_vrf: VrfTensor<f32, X, Cl<K>, Sl, m![T]> = hold(device, &exp_g);
                drop(exp_g);
                let beta_eg: WyVec<X, K, Sl> = Pointwise::mul(device, (&beta_w, &exp_g_vrf));
                let neg_beta_eg: WyVec<X, K, Sl> = Pointwise::mul(device, (&beta_eg, neg_one));
                drop(beta_eg);
                let beta_eg_vrf: VrfTensor<f32, X, Cl<K>, Sl, m![T]> = hold(device, &neg_beta_eg);
                drop(neg_beta_eg);
                let kbg_f: DmTensor<f32, X, Cl<K>, Sl, m![T, Dk]> =
                    Pointwise::mul(device, (&k_setup, &beta_eg_vrf));
                drop(beta_eg_vrf);
                let kbg_u: DmTensor<f32, X, Cl<K>, Sl, m![U, Dk]> = view::relabel(kbg_f);
                let kbg_b = BlockSolve::t_bf16(device, &kbg_u);
                drop(kbg_u);
                let q_setup = BlockSolve::times(device, &q_raw, inv_sc);
                drop(q_raw);
                let qg = BlockSolve::times(device, &q_setup, &exp_g_vrf);
                drop((q_setup, exp_g_vrf));
                let tail_vrf: VrfTensor<f32, X, Cl<K>, Sl, m![T]> = hold(device, &tail_t);
                drop(tail_t);
                let kd_f: DmTensor<f32, X, Cl<K>, Sl, m![T, Dk]> =
                    Pointwise::mul(device, (&k_setup, &tail_vrf));
                drop((k_setup, tail_vrf));
                let kd_b = BlockSolve::t_bf16(device, &kd_f);
                drop(kd_f);
                QkPrep {
                    eg,
                    ls_sq,
                    m_b,
                    kbg_b,
                    qg,
                    kd_b,
                    beta_w,
                }
            }
        }

        /// The triangular solve of a block of rows.
        pub(crate) struct BlockSolve;

        impl BlockSolve {
            #[inline]
            pub(crate) fn load_masks<X: M + 'static, K: AxisName, Sl: Named + Cells>(
                device: &mut Device,
                masks: &WyMasksHbm<X>,
            ) -> WyMasks<X, K, Sl> {
                let at = |device: &mut Device,
                          idx: usize|
                 -> DmTensor<f32, X, m![2], m![Copy32, 8], m![T, U]> {
                    dma(
                        device,
                        view::tile::<m![Mask9], 1, m![Copy32, 1 # Mask9, T, U], _>(
                            masks.view(),
                            idx,
                        ),
                    )
                };
                let row = |device: &mut Device, i: usize| -> Sq<f32, X, K, Sl> {
                    let m = at(device, i);
                    view::copies(m)
                };
                let col = |device: &mut Device, i: usize| -> SqC<f32, X, K, Sl> {
                    let m: Sq<f32, X, K, Sl> = row(device, i);
                    view::relabel(m)
                };
                WyMasks {
                    strict: row(device, 0),
                    lower: row(device, 1),
                    eye: col(device, 2),
                    rows: [col(device, 3), col(device, 4), col(device, 5)],
                    merges: [row(device, 6), row(device, 7), row(device, 8)],
                }
            }

            #[inline]
            pub(super) fn times<D: Float, X: M, C: M, S: M, E: M + 'static, By: M>(
                device: &mut Device,
                rows: &DmTensor<D, X, C, S, E>,
                by: &VrfTensor<f32, X, C, S, By>,
            ) -> DmTensor<bf16, X, C, S, E> {
                zip_with(
                    device,
                    ZipWith::<DmTensor<bf16, X, C, S, E>>::on(|x, by| x.mul(by)),
                    (rows.view(), by),
                )
            }

            #[inline]
            fn t_bf16<
                X: M + 'static,
                C: M + 'static,
                S: Cells,
                A: M + 'static + Cells,
                B: M + 'static + Cells,
            >(
                device: &mut Device,
                src: &DmTensor<f32, X, C, S, Pair<A, B>>,
            ) -> DmTensor<bf16, X, C, S, Pair<B, A>> {
                let t: DmTensor<f32, X, C, S, Pair<B, A>> = Transpose::transpose2d(device, src);
                Pointwise::cast::<_, bf16, _, _, _, _>(device, &t)
            }

            #[inline]
            pub(super) fn conv_silu<
                X: M + 'static,
                C: M + 'static,
                S: Cells,
                Chan: M + 'static + Cells,
            >(
                device: &mut Device,
                window: &DmTensor<bf16, X, C, S, m![Ext35, { Chan }]>,
                taps: &DmTensor<f32, X, C, S, m![Tap, { Chan }]>,
            ) -> DmTensor<bf16, X, C, S, m![T, { Chan }]> {
                let tap = |device: &mut Device, at: usize| -> VrfTensor<f32, X, C, S, Chan> {
                    let t =
                        view::tile::<m![Tap], 1, m![Tap = 1 # Tap, { Chan }], _>(taps.view(), at)
                            .unpad::<m![Tap = 1, { Chan }]>();
                    hold(device, t)
                };
                let [t0, t1, t2, t3] = [
                    tap(device, 0),
                    tap(device, 1),
                    tap(device, 2),
                    tap(device, 3),
                ];
                let conv = Causal::convolve_run::<Tap, Ext35, T, Chan, _, _, _, 32>(
                    device,
                    window,
                    [&t0, &t1, &t2, &t3],
                );
                Pointwise::silu(device, &conv)
            }

            #[inline]
            pub(super) fn value_taps<
                X: M + 'static,
                K: AxisName,
                R: AxisName,
                Sl: M + 'static,
                E: M + 'static,
            >(
                device: &mut Device,
                conv_w: &Filters<X, K>,
            ) -> DmTensor<bf16, X, Cl<K>, Sl, E> {
                let raw = view::alias::<m![Taps20, K, Dk], _, _, _>(conv_w);
                let mut sub = hbm::<bf16, X, m![Taps20 = 12, K, Dk]>();
                put(
                    device,
                    view::tile::<m![Taps20], 12, m![Taps20 = 12 # Taps20, K, Dk], _>(raw.view(), 8),
                    sub.view_mut(),
                );
                let sub: HbmTensor<bf16, X, m![Part = 3, Tap, K, Dk]> = view::relabel(sub);
                let groups: DmTensor<
                    bf16,
                    X,
                    m![2],
                    m![Dk / 16 # 256],
                    m![Part = 3, K, Tap, Dk % 16],
                > = dma(device, &sub);
                // Three parts of `K` heads are `R` of each of the `K`, in one order.
                type Heads<K, R> = Symbol<SizeOf<m![K, R]>>;
                let heads: DmTensor<
                    bf16,
                    X,
                    m![2],
                    m![Dv / 16 # 256],
                    m![{ Heads<K, R> }, Tap, Dv % 16],
                > = view::relabel(groups);
                let heads: DmTensor<bf16, X, m![2], m![Dv / 16 # 256], m![K, R, Tap, Dv % 16]> =
                    view::relabel(heads);
                dma(device, &heads)
            }

            #[inline]
            pub(super) fn qk_taps<X: M + 'static, K: AxisName, Sl: M + 'static>(
                device: &mut Device,
                conv_w: &Filters<X, K>,
            ) -> DmTensor<f32, X, Cl<K>, Sl, m![Tap, Dk % 32]> {
                let raw = view::alias::<m![Taps20, K, Dk], _, _, _>(conv_w);
                let mut sub = hbm::<bf16, X, m![Taps20 = 8, K, Dk]>();
                put(
                    device,
                    view::tile::<m![Taps20], 8, m![Taps20 = 8 # Taps20, K, Dk], _>(raw.view(), 0),
                    sub.view_mut(),
                );
                let sub: HbmTensor<bf16, X, m![QkBlk, Tap, K, Dk]> = view::relabel(sub);
                let taps: DmTensor<bf16, X, Cl<K>, Sl, m![Tap, Dk % 32]> = dma(device, &sub);
                Pointwise::cast::<_, f32, _, _, _, _>(device, &taps)
            }

            #[inline]
            pub(crate) fn unit_qk<X: M + 'static, K: AxisName, Sl: M + 'static>(
                device: &mut Device,
                rows: &DmTensor<bf16, X, Cl<K>, Sl, m![T % 8, Dk]>,
            ) -> DmTensor<bf16, X, Cl<K>, Sl, m![T % 8, Dk]> {
                let sq = Moments::square_run(device, rows);
                let inv = Moments::inv_rms::<m![1], EPSILON, _, _, _, _>(device, &sq);
                let inv: VrfTensor<f32, X, Cl<K>, Sl, m![T % 8, 1 # 8]> = hold(device, &inv);
                BlockSolve::times(device, rows, &inv)
            }

            #[inline]
            pub(super) fn solve_blocks<X: M + 'static, K: AxisName, Sl: Cells>(
                device: &mut Device,
                m_mat: &Sq<bf16, X, K, Sl>,
                masks: &WyMasks<X, K, Sl>,
            ) -> TriSolve<X, K, Sl> {
                let m_f: Sq<f32, X, K, Sl> = Pointwise::cast::<_, f32, _, _, _, _>(device, m_mat);
                let m_t: DmTensor<f32, X, Cl<K>, Sl, m![U, T]> =
                    Transpose::transpose2d(device, &m_f);
                drop(m_f);
                let m_cut: DmTensor<f32, X, Cl<K>, Sl, m![Col, T]> = view::relabel(m_t);
                let m_cuf: SqC<f32, X, K, Sl> = view::relabel(m_cut);
                let m_col: SqC<bf16, X, K, Sl> =
                    Pointwise::cast::<_, bf16, _, _, _, _>(device, &m_cuf);
                let m_trf = hold(device, &m_col);
                drop(m_col);
                let picked: SqC<f32, X, K, Sl> = Pointwise::mul(device, (&m_cuf, &masks.rows[0]));
                drop(m_cuf);
                let w_col: SqC<bf16, X, K, Sl> = Pointwise::add(device, (&masks.eye, &picked));
                drop(picked);
                let row_step =
                    |device: &mut Device, w_col: SqC<bf16, X, K, Sl>, mask: &SqC<f32, X, K, Sl>| {
                        let w_trf: ColTrf<X, K, Sl> = hold(device, &w_col);
                        let prod: DmTensor<f32, X, Cl<K>, Sl, m![Col, T]> =
                            product(device, (&w_trf, m_mat));
                        drop(w_trf);
                        let prod: SqC<f32, X, K, Sl> = view::relabel(prod);
                        let picked: SqC<f32, X, K, Sl> = Pointwise::mul(device, (&prod, mask));
                        drop(prod);
                        Pointwise::add(device, (&w_col, &picked))
                    };
                let w_col = row_step(device, w_col, &masks.rows[1]);
                let w_col = row_step(device, w_col, &masks.rows[2]);
                let w_f: SqC<f32, X, K, Sl> = Pointwise::cast::<_, f32, _, _, _, _>(device, &w_col);
                let w = BlockSolve::t_bf16(device, &w_f);
                drop(w_f);
                TriSolve {
                    w: view::relabel::<Sq<bf16, X, K, Sl>, DmTensor<_, X, Cl<K>, Sl, m![T, Col]>>(
                        view::relabel(w),
                    ),
                    w_col,
                    m_trf,
                }
            }

            #[inline]
            pub(super) fn merge_blocks<X: M + 'static, K: AxisName, Sl: Cells>(
                device: &mut Device,
                TriSolve { w, w_col, m_trf }: TriSolve<X, K, Sl>,
                mask: &Sq<f32, X, K, Sl>,
            ) -> TriSolve<X, K, Sl> {
                let prod: DmTensor<f32, X, Cl<K>, Sl, m![T, Col]> = product(device, (&m_trf, &w));
                let prod: Sq<f32, X, K, Sl> = view::relabel(prod);
                let picked: Sq<bf16, X, K, Sl> = Pointwise::mul(device, (&prod, mask));
                drop(prod);
                let w_trf: ColTrf<X, K, Sl> = hold(device, &w_col);
                let step: DmTensor<f32, X, Cl<K>, Sl, m![T, Col]> =
                    product(device, (&w_trf, &picked));
                let step_col: DmTensor<f32, X, Cl<K>, Sl, m![Col, T]> =
                    product(device, (&w_trf, &picked));
                drop((picked, w_trf));
                let (step, step_col): (Sq<f32, X, K, Sl>, SqC<f32, X, K, Sl>) =
                    (view::relabel(step), view::relabel(step_col));
                let w = Pointwise::add(device, (&w, &step));
                let w_col = Pointwise::add(device, (&w_col, &step_col));
                TriSolve { w, w_col, m_trf }
            }

            /// The decays between every two of `mask`'s rows.
            #[inline]
            fn between<X: M + 'static, K: AxisName, Sl: M + 'static>(
                device: &mut Device,
                diff: &Sq<f32, X, K, Sl>,
                mask: &Sq<f32, X, K, Sl>,
            ) -> Sq<f32, X, K, Sl> {
                let k: Sq<f32, X, K, Sl> = Pointwise::mul(device, (diff, mask));
                let e: Sq<f32, X, K, Sl> = Pointwise::exp(device, &k);
                drop(k);
                Pointwise::mul(device, (&e, mask))
            }

            #[inline]
            fn split_dot<
                DstD: Float + 'static,
                X: M + 'static,
                C: M + 'static,
                Sl: M + 'static,
                KAx: AxisName,
                OutAx: AxisName,
            >(
                device: &mut Device,
                trf: &TrfTensor<
                    bf16,
                    X,
                    C,
                    Sl,
                    m![OutAx % 8],
                    m![One, KAx / 16, OutAx / 8, KAx % 16],
                >,
                stream: &DmTensor<bf16, X, C, Sl, m![One, Dv % 8, KAx]>,
            ) -> DmTensor<DstD, X, C, Sl, m![One, Dv % 8, OutAx]> {
                type Order<KAx, OutAx> = Repeated<
                    m![One, Dv % 8, KAx / 16],
                    m![KAx % 16],
                    m![One, Dv % 8, KAx / 16, OutAx / 8],
                    m![KAx % 16],
                    m![1],
                    m![One, Dv % 8, OutAx / 8],
                    m![One, Dv % 8, OutAx / 8],
                    m![OutAx % 8],
                    m![OutAx % 8],
                >;
                contract(
                    device,
                    Contract::<
                        DmTensor<DstD, X, C, Sl, m![One, Dv % 8, OutAx]>,
                        { Transport::Direct(Tu::Main) },
                        Order<KAx, OutAx>,
                    >::then(LaneMode::Interleaved, |s| s.plain()),
                    (stream.view(), trf, ()),
                )
            }

            #[inline]
            pub(super) fn step<X: M + 'static, K: AxisName, R: AxisName, Sl: Cells>(
                device: &mut Device,
                (state_f, s_bf16): (StateLoop<f32, X, K, Sl>, StateLoop<bf16, X, K, Sl>),
                p_kcd: DmTensorView<'_, bf16, X, Cl<K>, KqSrcSl<K, R>, m![T % 8, One, Dk]>,
                u_vrf: VrfTensor<f32, X, Cl<K>, Sl, m![One, Dv % 8, T]>,
                p_qg: DmTensorView<'_, bf16, X, Cl<K>, KqSrcSl<K, R>, m![T % 8, One, Dk]>,
                p_kd: DmTensorView<'_, bf16, X, Cl<K>, KdSrcSl<K, R>, m![Dk % 8, One, T]>,
                eg_vrf: VrfTensor<f32, X, Cl<K>, Sl, m![1 # 8]>,
            ) -> (
                StateLoop<f32, X, K, Sl>,
                TileLoop<bf16, X, K, Sl>,
                TileLoop<bf16, X, K, Sl>,
            )
            where
                KqSrcSl<K, R>: Switched,
                KdSrcSl<K, R>: Switched,
            {
                // A slice holds four or sixteen parts of the keys' rows, each of which all of its group
                // reads. The routes are named, for a mapping of three heads padded to four compares equal
                // to none.
                type ByRow = Packets<
                    m![T % 8, One, Dk / 16, T / 8],
                    m![Dk % 16],
                    m![Dk % 16],
                    m![T % 8, One, Dk / 16],
                    m![Dk % 16],
                >;
                type ByColumn = Packets<
                    m![Dk % 8, One, T / 16, Dk / 8],
                    m![T % 16],
                    m![T % 16],
                    m![Dk % 8, One, T / 16],
                    m![T % 16],
                >;
                const ROWS: SwitchConfig = SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: 1,
                };
                const COLUMNS: SwitchConfig = SwitchConfig::Broadcast1 {
                    slice1: 16,
                    slice0: 1,
                };
                type Named<Sl, K, R> = <KqSrcSl<K, R> as Switched>::NamedBy<Sl>;
                let (p_kcd, p_qg) = (
                    view::relabel::<
                        DmTensorView<_, X, Cl<K>, Named<Sl, K, R>, m![T % 8, One, Dk]>,
                        _,
                    >(p_kcd),
                    view::relabel::<
                        DmTensorView<_, X, Cl<K>, Named<Sl, K, R>, m![T % 8, One, Dk]>,
                        _,
                    >(p_qg),
                );
                let kcd_trf = contramap::<KqTrf<X, K, Sl>, { Transport::Switch(Tu::Sub) }, ByRow, _>(
                    device,
                    (p_kcd, ROWS),
                );
                let w_part: TileLoop<f32, X, K, Sl> =
                    BlockSolve::split_dot::<f32, _, _, _, Dk, T>(device, &kcd_trf, &s_bf16);
                drop(kcd_trf);
                let w_b: TileLoop<bf16, X, K, Sl> = Pointwise::add(device, (&w_part, &u_vrf));
                drop((w_part, u_vrf));
                let qg_trf = contramap::<KqTrf<X, K, Sl>, { Transport::Switch(Tu::Sub) }, ByRow, _>(
                    device,
                    (p_qg, ROWS),
                );
                let go_b: TileLoop<bf16, X, K, Sl> =
                    BlockSolve::split_dot::<bf16, _, _, _, Dk, T>(device, &qg_trf, &s_bf16);
                drop((qg_trf, s_bf16));
                let kd_trf =
                    contramap::<KdTrf<X, K, Sl>, { Transport::Switch(Tu::Sub) }, ByColumn, _>(
                        device,
                        (p_kd, COLUMNS),
                    );
                let s_dec: StateLoop<f32, X, K, Sl> = Pointwise::mul(device, (&state_f, &eg_vrf));
                drop((state_f, eg_vrf));
                let ds: StateLoop<f32, X, K, Sl> =
                    BlockSolve::split_dot::<f32, _, _, _, T, Dk>(device, &kd_trf, &w_b);
                drop(kd_trf);
                let next: StateLoop<f32, X, K, Sl> = Pointwise::add(device, (&s_dec, &ds));
                (next, w_b, go_b)
            }

            #[inline]
            pub(super) fn project_u<X: M + 'static, K: AxisName, VSl: Cells, V: Cells>(
                device: &mut Device,
                v_setup: &DmTensor<bf16, X, Cl<K>, VSl, m![T, { V }]>,
                beta_vrf: &VrfTensor<f32, X, Cl<K>, VSl, m![T]>,
                w_mat: &Sq<bf16, X, K, VSl>,
            ) -> DmTensor<f32, X, Cl<K>, VSl, m![{ V }, T]> {
                let vb_f: DmTensor<f32, X, Cl<K>, VSl, m![T, { V }]> =
                    Pointwise::mul(device, (v_setup, beta_vrf));
                let vb_u: DmTensor<f32, X, Cl<K>, VSl, m![U, { V }]> = view::relabel(vb_f);
                let vb_b = BlockSolve::t_bf16(device, &vb_u);
                drop(vb_u);
                let vb_trf: TrfTensor<
                    bf16,
                    X,
                    Cl<K>,
                    VSl,
                    m![{ V } % 8],
                    Pair<m![{ V } / 8], m![U]>,
                > = hold(device, &vb_b);
                drop(vb_b);
                product(device, (&vb_trf, w_mat))
            }

            #[inline]
            pub(super) fn intra<X: M + 'static, K: AxisName, VSl: Cells, V: Cells>(
                device: &mut Device,
                ls_sq: &Sq<bf16, X, K, VSl>,
                w_col: DmTensor<bf16, X, Cl<K>, VSl, m![{ V }, T]>,
                go_col: DmTensor<bf16, X, Cl<K>, VSl, m![{ V }, T]>,
            ) -> DmTensor<bf16, X, Cl<K>, VSl, m![T, { V }]> {
                let w_u: DmTensor<bf16, X, Cl<K>, VSl, m![{ V }, U]> = view::relabel(w_col);
                let w_trf: TrfTensor<
                    bf16,
                    X,
                    Cl<K>,
                    VSl,
                    m![{ V } % 8],
                    Pair<m![{ V } / 8], m![U]>,
                > = hold(device, &w_u);
                drop(w_u);
                let intra: DmTensor<f32, X, Cl<K>, VSl, m![T, { V }]> =
                    product(device, (&w_trf, ls_sq));
                drop(w_trf);
                let go_f: DmTensor<f32, X, Cl<K>, VSl, m![{ V }, T]> =
                    Pointwise::cast::<_, f32, _, _, _, _>(device, &go_col);
                drop(go_col);
                let go_t: DmTensor<f32, X, Cl<K>, VSl, m![T, { V }]> =
                    Transpose::transpose2d(device, &go_f);
                drop(go_f);
                Pointwise::add(device, (&intra, &go_t))
            }

            #[inline]
            pub(super) fn gate_norm<
                X: M + 'static,
                K: AxisName,
                R: AxisName,
                Sl: M + 'static,
                Row: Cells,
            >(
                device: &mut Device,
                h: &DmTensor<bf16, X, Cl<K>, Sl, Pair<m![{ Row }, R], m![Dv]>>,
                z: &DmTensor<bf16, X, Cl<K>, Sl, Pair<m![{ Row }, R], m![Dv]>>,
                gain: &VrfTensor<f32, X, Cl<K>, Sl, m![Dv]>,
            ) -> DmTensor<bf16, X, Cl<K>, Sl, Pair<m![{ Row }, R], m![Dv]>> {
                let sq = Moments::square_run(device, h);
                let inv = Moments::inv_rms::<m![Dv], EPSILON, _, _, _, _>(device, &sq);
                let inv: VrfTensor<f32, X, Cl<K>, Sl, Pair<m![{ Row }, R], m![1 # 8]>> =
                    hold(device, &inv);
                GatedDelta::gated_norm::<true, _, _, _, _, _, _, _, _, _>(device, h, z, &inv, gain)
            }

            #[inline]
            pub(crate) fn prep_ba<
                X: M + 'static,
                K: AxisName,
                R: AxisName,
                Lots: AxisName,
                Sl: M + 'static,
            >(
                device: &mut Device,
                beta: HbmTensorView<'_, bf16, X, impl M>,
                decay: HbmTensorView<'_, f32, X, impl M>,
                live: Option<HbmTensorView<'_, f32, X, impl M>>,
            ) -> (WyVec<X, K, Sl>, WyVec<X, K, Sl>) {
                // The value heads in whole packets, which turn as one axis.
                type Vh<K, R> = Symbol<TurnedOf<K, R>>;
                type ByRow<D, X, Lots, K, R> =
                    DmTensor<D, X, m![2], m![Lots # 256], m![T, { Vh<K, R> }]>;
                type Vt<X, Lots, K, R> =
                    DmTensor<f32, X, m![2], m![Lots # 256], m![{ Vh<K, R> }, T]>;
                let mut b_raw: ByRow<bf16, X, Lots, K, R> = dm();
                fill(
                    device,
                    beta,
                    view::front::<m![T], Vh<K, R>, m![K, R], m![1], _>(b_raw.view_mut()),
                );
                let b_f: ByRow<f32, X, Lots, K, R> =
                    Pointwise::cast::<_, f32, _, _, _, _>(device, &b_raw);
                let mut b_vt: Vt<X, Lots, K, R> = Transpose::transpose2d(device, &b_f);
                drop(b_f);
                let mut d_raw: ByRow<f32, X, Lots, K, R> = dm();
                fill(
                    device,
                    decay,
                    view::front::<m![T], Vh<K, R>, m![K, R], m![1], _>(d_raw.view_mut()),
                );
                let mut d_vt: Vt<X, Lots, K, R> = Transpose::transpose2d(device, &d_raw);
                drop(d_raw);
                if let Some(live) = live {
                    let m: DmTensor<f32, X, m![2], m![Lots # 256], m![T]> = dma(device, live);
                    let m: VrfTensor<f32, X, m![2], m![Lots # 256], m![T]> = hold(device, &m);
                    b_vt = Pointwise::mul(device, (&b_vt, &m));
                    d_vt = Pointwise::mul(device, (&d_vt, &m));
                }
                let heads = |turned| view::front::<m![1], Vh<K, R>, m![K, R], m![T], _>(turned);
                (
                    dma(device, heads(b_vt.view())),
                    dma(device, heads(d_vt.view())),
                )
            }
        }
    }
}
