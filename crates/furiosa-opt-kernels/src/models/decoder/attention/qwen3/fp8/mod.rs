//! Qwen3-8B FP8 (`W8A8`) catalog tree and pure atomic `<S: Sequencer>` schedule (`Eval == Quote`).

pub mod schedule;

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{LmHead, QueryHeads};
use crate::models::decoder::{
    attention::{self, Geometry, Head, KvHeads, Qwen2Layer, extra_large::QWidth as ExtraQWidth},
    form::BlockScaled,
    launch,
};
use crate::modules::{
    attention::{Attention, KeyValue, NormalizedQkv, Positioned, Projection},
    feedforward::glu::Glu,
    language::{self, Backbone, Normalized},
    transformer::PreNorm,
};
use crate::ops::{
    attention::{
        full::{self, paged},
        geometry,
    },
    embedding::{self, Embedding},
    index::{gather::Gather, scatter::Scatter},
    normalization::{Blocked, Offset, Part, RmsNorm},
    pointwise::{activation::Silu, add::Add, multiply::Multiply},
    rotary::{
        self, Rotary,
        group::{InputHalf, OutputHalf},
    },
};
use crate::schedule::{Eval, Layer as LayerAxis, Quote, Range, Row, ScheduleIr};
use crate::specialize::attention::Decode;
use crate::tensor::{
    form::Weight,
    live::Live,
    memory::{Hbm, Layered, Memory, Symbolic, SymbolicStacked},
    parallel::Chip,
    scalar::F32,
    scaled::{Fp8Channel, Scaled},
};
use crate::{Module, Named};

pub type Size = super::Size<"8B">;
pub type Hidden = <Size as Geometry>::Hidden;
pub type Intermediate = <Size as Geometry>::Intermediate;
pub type Vocabulary = <Size as Geometry>::Vocabulary;
pub type Groups = <Size as Geometry>::Groups;
pub type QWidth = <Size as Geometry>::Queries;
pub type Capacity = launch::Capacity<Size>;
pub type Reach = <Size as Decode>::Reach;
pub type Sequences = <Size as Decode>::Sequences;
pub type Slots = <Size as Decode>::Slots;
pub type Windows = <Size as Decode>::Windows;
pub type Waves = launch::Waves<Size>;

pub const DEPTH: usize = <Size as Geometry>::LAYERS;
pub const EPSILON: usize = <Size as Geometry>::EPSILON;
pub const SCALE: usize = geometry::scale(Head::SIZE);

const _: () = assert!(QueryHeads::<Size>::SIZE * Head::SIZE == ExtraQWidth::SIZE);

pub type ClQ = m![KvHeads / 4];
pub type ClO = m![Hidden / 2048];
pub type ClInter = m![Intermediate / 6144];
pub type ClDown = m![Hidden / 2048];

pub type QS = m![KvHeads % 4, Groups / 2, Hidden / 128];
pub type QE = m![Groups % 2, Head, Hidden % 128];
pub type KvS = m![KvHeads % 4, Hidden / 128];
pub type OS = m![Hidden % 2048 / 256, QWidth / 128];
pub type OE = m![Hidden % 256, QWidth % 128];
pub type MlpS = m![Intermediate % 6144 / 768, Hidden / 128];
pub type MlpE = m![Intermediate % 768, Hidden % 128];
pub type DownS = m![Hidden % 2048 / 512, Intermediate / 192];
pub type DownE = m![Hidden % 512, Intermediate % 192];

pub type QCodes = m![{ ClQ }, { QS }, { QE }];
pub type KvCodes = m![{ ClQ }, { KvS }, Head, Hidden % 128];
pub type OCodes = m![{ ClO }, { OS }, { OE }];
pub type MlpCodes = m![{ ClInter }, { MlpS }, { MlpE }];
pub type DownCodes = m![{ ClDown }, { DownS }, { DownE }];

pub type QWeight<X = Hbm> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, QCodes>,
    <X as Memory>::Tensor<f32, Chip, m![KvHeads, Groups, Head]>,
    Fp8Channel,
>;
pub type KvWeight<X = Hbm> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, KvCodes>,
    <X as Memory>::Tensor<f32, Chip, m![KvHeads, Head]>,
    Fp8Channel,
>;
pub type OWeight<X = Hbm> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, OCodes>,
    <X as Memory>::Tensor<f32, Chip, m![Hidden]>,
    Fp8Channel,
>;
pub type MlpWeight<X = Hbm> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, MlpCodes>,
    <X as Memory>::Tensor<f32, Chip, m![Intermediate]>,
    Fp8Channel,
>;
pub type DownWeight<X = Hbm> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, DownCodes>,
    <X as Memory>::Tensor<f32, Chip, m![Hidden]>,
    Fp8Channel,
>;

pub type Norm<W, X = Hbm> =
    RmsNorm<W, EPSILON, Chip, Weight<m![W], Chip, <X as Memory>::Tensor<bf16, Chip, m![W]>>>;

pub type Qkv<X = Hbm> = NormalizedQkv<
    Projection<
        Named<"q_proj", QWeight<X>>,
        Named<"k_proj", KvWeight<X>>,
        Named<"v_proj", KvWeight<X>>,
    >,
    Named<"q_norm", Norm<Head, X>>,
    Named<"k_norm", Norm<Head, X>>,
>;

pub type Ffn<X = Hbm> = Glu<MlpWeight<X>, Silu, MlpWeight<X>, Multiply, DownWeight<X>>;

pub type Layer<X = Hbm> = Qwen2Layer<
    Qkv<X>,
    Rotary<Head, Head, bf16>,
    Scatter,
    Gather,
    full::Attention<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>,
    Named<"o_proj", OWeight<X>>,
    Ffn<X>,
    Norm<Hidden, X>,
    Add,
>;

pub type Catalog<X = Hbm> = language::Decoder<
    Named<
        "embed_tokens",
        Embedding<
            Vocabulary,
            Hidden,
            Chip,
            Weight<
                m![Vocabulary, Hidden],
                Chip,
                <X as Memory>::Tensor<bf16, Chip, m![Vocabulary, Hidden]>,
            >,
        >,
    >,
    Layer<Layered<DEPTH, X>>,
    Norm<Hidden, X>,
    LmHead<Size, X>,
>;

pub type Body<X = Hbm> = Catalog<X>::Body;

/// HF `Qwen3ForCausalLM` of a block-scaled E4M3 Qwen3-8B checkpoint scheduled with atomic ops.
#[derive(DeviceSend)]
pub struct ForCausalLM<X: Memory = Hbm> {
    pub model: attention::ForCausalLM<
        Size,
        launch::Over<Size, Body<X>, BlockScaled, X>,
        LmHead<Size, X>,
        BlockScaled,
    >,
}

/// Runs `L` layers of the atomic `<S: Sequencer>` schedule on device via `Eval`.
#[allow(clippy::too_many_arguments)]
pub fn run_layers<const L: usize>(
    device: &mut Device,
    stack: &Layer<Layered<L, Hbm>>,
    live_rows: usize,
    input: schedule::HiddenHbm,
    rot_low: schedule::RotHbm,
    rot_high: schedule::RotHbm,
    cache: schedule::LayerCache<'_>,
    work: schedule::LayerWork<'_>,
) -> schedule::HiddenHbm {
    let mut eval = Eval::new(device);
    let rot_low = Eval::wrap(rot_low);
    let rot_high = Eval::wrap(rot_high);
    let work = Eval::wrap(work);
    let out = schedule::run::<Eval<'_>, L>(
        &mut eval,
        Range::<LayerAxis>::new(L),
        Range::<Row>::new(live_rows),
        stack,
        Eval::wrap(input),
        &rot_low,
        &rot_high,
        Eval::wrap(cache),
        &work,
    );
    Eval::unwrap(out)
}

/// Extracts canonical v1 `ScheduleIr` from the same `<S: Sequencer>` schedule via `Quote`.
pub fn quote_layers<const L: usize>(family: impl Into<String>) -> ScheduleIr {
    let stack = symbolic_layers::<L>();
    let mut quote = Quote::new(family, 1);
    let input = quote.input::<schedule::HiddenHbm>();
    let rot_low = quote.input::<schedule::RotHbm>();
    let rot_high = quote.input::<schedule::RotHbm>();
    let cache = quote.input::<schedule::LayerCache<'static>>();
    let work = quote.input::<schedule::LayerWork<'static>>();
    let out = schedule::run::<Quote, L>(
        &mut quote,
        Range::<LayerAxis>::new(L),
        Range::<Row>::symbolic(),
        &stack,
        input,
        &rot_low,
        &rot_high,
        cache,
        &work,
    );
    quote.finish(out)
}

fn sym_norm<W: AxisName, const L: usize>() -> Norm<W, Layered<L, Symbolic>> {
    RmsNorm::new(Weight::new(SymbolicStacked::default()))
}

fn sym_scaled<CE: M + 'static, SE: M + 'static, const L: usize>()
-> Scaled<SymbolicStacked<f8e4m3, Chip, CE, L>, SymbolicStacked<f32, Chip, SE, L>, Fp8Channel> {
    Scaled::new(SymbolicStacked::default(), SymbolicStacked::default())
}

fn symbolic_layers<const L: usize>() -> Layer<Layered<L, Symbolic>> {
    PreNorm {
        input_layernorm: sym_norm::<Hidden, L>(),
        self_attn: Attention {
            qkv: Positioned {
                projection: NormalizedQkv {
                    projection: Projection {
                        query: Named(sym_scaled::<QCodes, m![KvHeads, Groups, Head], L>()),
                        key: Named(sym_scaled::<KvCodes, m![KvHeads, Head], L>()),
                        value: Named(sym_scaled::<KvCodes, m![KvHeads, Head], L>()),
                    },
                    query_norm: Named(sym_norm::<Head, L>()),
                    key_norm: Named(sym_norm::<Head, L>()),
                },
                positions: Rotary::new(),
            },
            cache: KeyValue {
                write: Scatter,
                read: Gather,
            },
            attend: full::Attention::default(),
            output: Named(sym_scaled::<OCodes, m![Hidden], L>()),
        },
        attention_add: Add,
        post_attention_layernorm: sym_norm::<Hidden, L>(),
        mlp: Glu {
            gate_proj: sym_scaled::<MlpCodes, m![Intermediate], L>(),
            activation: Silu,
            up_proj: sym_scaled::<MlpCodes, m![Intermediate], L>(),
            multiply: Multiply,
            down_proj: sym_scaled::<DownCodes, m![Hidden], L>(),
        },
        mlp_add: Add,
    }
}

fn split_rotary(
    device: &mut Device,
    grouped: &rotary::group::Rotation<Slots, rotary::Row<Head>>,
    live: Live<(), Capacity>,
) -> (schedule::RotHbm, schedule::RotHbm) {
    type Half = rotary::Row<Head>;
    type Tile = crate::ops::linear::query::Tile;
    type StageDm =
        DmTensor<bf16, Chip, m![Tile / 64], m![Tile % 64, OutputHalf, Half / 32], m![Half % 32]>;
    let mut low: HbmTensor<bf16, Chip, m![Slots, Tile, OutputHalf, Half]> = HbmTensor::new();
    let mut high: HbmTensor<bf16, Chip, m![Slots, Tile, OutputHalf, Half]> = HbmTensor::new();
    for slot in 0..live.count::<Tile>() {
        let lo_dm: StageDm = grouped
            .view()
            .tile::<m![Slots], 1, m![Slots = 1 # Slots, Tile, OutputHalf, InputHalf, Half]>(slot)
            .tile::<m![InputHalf], 1, m![
                Slots = 1 # Slots, Tile, OutputHalf, InputHalf = 1 # InputHalf, Half
            ]>(0)
            .to_dm(&mut device.tdma);
        lo_dm.view().to_hbm_view(
            &mut device.tdma,
            low.view_mut()
                .tile::<m![Slots], 1, m![Slots = 1 #{!} Slots, Tile, OutputHalf, Half]>(slot),
        );
        let hi_dm: StageDm = grouped
            .view()
            .tile::<m![Slots], 1, m![Slots = 1 # Slots, Tile, OutputHalf, InputHalf, Half]>(slot)
            .tile::<m![InputHalf], 1, m![
                Slots = 1 # Slots, Tile, OutputHalf, InputHalf = 1 # InputHalf, Half
            ]>(1)
            .to_dm(&mut device.tdma);
        hi_dm.view().to_hbm_view(
            &mut device.tdma,
            high.view_mut()
                .tile::<m![Slots], 1, m![Slots = 1 #{!} Slots, Tile, OutputHalf, Half]>(slot),
        );
    }
    // SAFETY: `Slots * Tile == Capacity` and `OutputHalf * Half == Head` in contiguous row order.
    unsafe { (low.reshape(), high.reshape()) }
}

fn blocked_to_rows(
    device: &mut Device,
    blocked: &HbmTensor<bf16, Chip, Blocked<Hidden, Capacity>>,
    live: Live<(), Capacity>,
) -> schedule::HiddenHbm {
    type RowTile = schedule::RowTile128;
    type StageDm = DmTensor<
        bf16,
        Chip,
        m![Capacity % RowTile / 64],
        Part<Hidden>,
        m![Capacity % RowTile % 64, { Offset<Hidden> }],
    >;
    let mut rows: schedule::HiddenHbm = HbmTensor::new();
    for tile in 0..live.count::<RowTile>() {
        let dm: StageDm = blocked
            .view()
            .tile::<
                m![Capacity / RowTile],
                1,
                m![{ Part<Hidden> }, Capacity / RowTile = 1 # (Capacity / RowTile), Capacity % RowTile, { Offset<Hidden> }],
            >(tile)
            .to_dm(&mut device.tdma);
        dm.view().to_hbm_view(
            &mut device.tdma,
            rows.view_mut().tile::<
                m![Capacity / RowTile],
                1,
                m![Capacity / RowTile = 1 #{!} (Capacity / RowTile), Capacity % RowTile, Hidden],
            >(tile),
        );
    }
    rows
}

fn normalize_to_blocked(
    device: &mut Device,
    norm: &Norm<Hidden>,
    rows: &schedule::HiddenHbm,
    live: Live<(), Capacity>,
) -> HbmTensor<bf16, Chip, Blocked<Hidden, Capacity>> {
    type RowTile = schedule::RowTile128;
    let gain: schedule::NormGainDm = norm.weight.tensor.to_dm(&mut device.tdma);
    let mut out: HbmTensor<bf16, Chip, Blocked<Hidden, Capacity>> = HbmTensor::new();
    for tile in 0..live.count::<RowTile>() {
        let x: schedule::ActInDm =
            crate::ops::transfer::Transfer::<schedule::ActInDm, crate::ops::method::Tdma>::new()
                .forward(device, (rows, tile));
        let y = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&x, &gain));
        let dst = out.view_mut().tile::<
            m![Capacity / RowTile],
            1,
            m![{ Part<Hidden> }, Capacity / RowTile = 1 #{!} (Capacity / RowTile), Capacity % RowTile, { Offset<Hidden> }],
        >(tile);
        // SAFETY: destination tile holds `RowTile` rows per feature chunk under the same outer stride.
        let dst = unsafe {
            dst.reshape::<
                Chip,
                m![{ Part<Hidden> }, 1 #{!} (Capacity / RowTile), RowTile, { Offset<Hidden> }],
            >()
        };
        y.view().to_hbm_view(&mut device.tdma, dst);
    }
    out
}

impl<'i, 'a, 's, 'b>
    Module<(
        &'i mut launch::Input<'a, Size>,
        launch::State<'s, Size, launch::Stack<'b, [launch::Layer; DEPTH]>>,
    )> for ForCausalLM
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, state): (
            &'i mut launch::Input<'a, Size>,
            launch::State<'s, Size, launch::Stack<'b, [launch::Layer; DEPTH]>>,
        ),
    ) {
        let (((embedded, (blocks, _slots)), ()), tokens) = state;
        let live = Live::<(), Capacity>::read(&input.count);
        let (
            crate::modules::attention::Context {
                positions: group_rot,
                write: slots,
                read: work_ctx,
            },
            selected,
        ) = self
            .model
            .model
            .rotary_emb
            .forward(&mut *device, (live, &mut input.cache));
        let (rot_low, rot_high) = split_rotary(&mut *device, &group_rot.frequency, live);
        let Normalized {
            body: Backbone { embedding, body },
            norm,
        } = &self.model.model.body;
        embedding.0.forward(
            &mut *device,
            embedding::Launch {
                ids: &input.tokens,
                count: live,
                output: embedded,
            },
        );
        let hidden = blocked_to_rows(&mut *device, embedded, live);
        let stride = blocks.tokens.len() / DEPTH;
        let cache = paged::Cache {
            blocks: &mut **blocks,
            slots,
            rows: live,
            stride,
        };
        let out = run_layers::<DEPTH>(
            &mut *device,
            &body.layers,
            live.rows(),
            hidden,
            rot_low,
            rot_high,
            cache,
            work_ctx,
        );
        let head = normalize_to_blocked(&mut *device, norm, &out, live);
        self.model.lm_head.read(device, &head, selected, tokens);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::schedule::Stmt;

    fn collect_ops(
        stmts: &[Stmt],
        ops: &mut BTreeSet<String>,
        folds: &mut usize,
        branches: &mut usize,
    ) {
        for stmt in stmts {
            match stmt {
                Stmt::Op { op, .. } => {
                    ops.insert(op.clone());
                }
                Stmt::Fold { body, .. } => {
                    *folds += 1;
                    collect_ops(body, ops, folds, branches);
                }
                Stmt::Branch {
                    then_body,
                    else_body,
                    ..
                }
                | Stmt::BranchIdx {
                    then_body,
                    else_body,
                    ..
                } => {
                    *branches += 1;
                    collect_ops(then_body, ops, folds, branches);
                    collect_ops(else_body, ops, folds, branches);
                }
                Stmt::Empty { .. } => {}
            }
        }
    }

    /// Quoting the atomic Qwen3-8B FP8 schedule produces valid roundtripping v1 `ScheduleIr`
    /// composed exclusively of unified generic ops.
    #[test]
    fn quotes_atomic_schedule_v1_roundtrip() {
        let ir = quote_layers::<DEPTH>("qwen3::8B::fp8");
        assert_eq!(ir.schema_version, 1);
        assert_eq!(ir.family, "qwen3::8B::fp8");
        assert_eq!(ir.chips, 1);
        assert!(!ir.inputs.is_empty());
        assert_eq!(ir.outputs.len(), 1);
        assert!(!ir.values.is_empty());

        let mut ops = BTreeSet::new();
        let (mut folds, mut branches) = (0, 0);
        collect_ops(&ir.body, &mut ops, &mut folds, &mut branches);
        assert!(
            folds >= 7,
            "expected layer + prefill tile folds, got {folds}"
        );
        assert!(
            branches >= 5,
            "expected row + prefetch branches, got {branches}"
        );

        let allowed: BTreeSet<&str> = [
            "Transfer",
            "Contract",
            "Encode",
            "Scale",
            "Magnitude",
            "RmsNorm",
            "Rotary",
            "SwiGlu",
            "Add",
            "Max",
            "Sum",
            "Scatter",
            "PagedAttend",
        ]
        .into_iter()
        .collect();
        for op in &ops {
            assert!(
                allowed.contains(op.as_str()),
                "unexpected non-atomic op: {op}"
            );
        }
        for required in allowed {
            assert!(
                ops.contains(required),
                "missing expected atomic op: {required}"
            );
        }

        let json = serde_json::to_string(&ir).expect("serialize ScheduleIr");
        let parsed: ScheduleIr = serde_json::from_str(&json).expect("deserialize ScheduleIr");
        assert_eq!(parsed, ir);
    }
}
