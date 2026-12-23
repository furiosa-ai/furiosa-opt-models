//! Qwen3-8B model tree, layouts, 4-method `Sequencer` recipe, and `L=5`/`L=36` entrypoints.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::modules::{
    attention::{Attention as AttnModule, NormalizedQkv, Projection},
    feedforward::GatedMlp,
    generic::{Layers, Rolled, Sequential},
    residual::Residual,
};
use crate::ops::{
    attention::{
        self,
        full::paged::{self, KvState, PagedAttend, Waves},
        geometry,
    },
    index::scatter::Scatter,
    linear::{Encode, Magnitude, Scale, contract::Contract},
    method::{ClusterSwap, Direct, Main, Sub, Switch, Tdma},
    normalization::{EPSILON, RmsNorm, rms_norm::Normalize},
    pointwise::{SwiGlu, add::Add},
    reduction::Max,
    rotary::{Rotary, Rotation},
    scaled::{Fp8Channel, Scaled},
    transfer::Transfer,
};
use crate::schedule::{
    eval::Eval,
    position::{Index, Range},
    quote::{Quote, ScheduleIr},
    sequencer::{Handle, Layer, LayerParam, LayerView, Row, Sequencer, Tile},
};
use crate::specialize::attention::WAVES;
use crate::tensor::{
    cache,
    form::Weight,
    parallel::Chip,
    scalar::{F32, Value},
};

pub type Hidden = geometry::Hidden<4096>;
pub type Inter = geometry::Intermediate<12288>;
pub type Intermediate = Inter;
pub type KvHeads = geometry::Heads<8>;
pub type Heads = KvHeads;
pub type Groups = geometry::QueryGroups<4>;
pub type Head = geometry::Head<128>;
pub type Queries = geometry::QueryWidth<4096>;
pub type QWidth = Queries;
pub type KvWidth = geometry::KvWidth<1024>;
pub type Windows = geometry::Windows<80>;

axes![
    RowCap = 1024,
    Reach = 1280,
    Sequences = 16,
    OutGroups = 8,
    RowTile = 64
];

pub const SCALE: usize = geometry::scale(Head::SIZE);

type Dm<C, S, E> = DmTensor<bf16, Chip, C, S, E>;
type Vrf<C, S, E> = VrfTensor<f32, Chip, C, S, E>;
type ClRep = m![2];
type ClQ = m![KvHeads / 4];
type ClKv = m![KvHeads / 4];
type ClO = m![Hidden / 2048];
type ClInter = m![Inter / 6144];
type ClDown = m![Hidden / 2048];
type ActS = m![OutGroups, Hidden / 128];
type QS = m![KvHeads % 4, Groups / 2, Hidden / 128];
type QStoreS = m![KvHeads % 4, Groups, RowTile / 8 # 16];
type QE = m![Groups % 2, Head, Hidden % 128];
type KvStoreS = m![1 # 2, KvHeads % 4, RowTile / 8 # 32];
type OS = m![Hidden % 2048 / 256, Queries / 128];
type OE = m![Hidden % 256, Queries % 128];
type MlpS = m![Inter % 6144 / 768, Hidden / 128];
type MlpE = m![Inter % 768, Hidden % 128];
type DownS = m![Hidden % 2048 / 512, Inter / 192];
type DownE = m![Hidden % 512, Inter % 192];

use crate::manual::qwen3::mapping as sched_hbm;

pub type HiddenHbm = HbmTensor<bf16, Chip, m![RowCap, Hidden]>;
pub type RotHbm = HbmTensor<bf16, Chip, m![RowCap, Head]>;
pub type QWeightHbm = sched_hbm::QWeightHbm;
pub type KvWeightHbm = sched_hbm::KvWeightHbm;
pub type OWeightHbm = sched_hbm::OWeightHbm;
pub type MlpWeightHbm = sched_hbm::MlpWeightHbm;
pub type DownWeightHbm = sched_hbm::DownWeightHbm;
pub type KvCache<const L: usize> = cache::Cache<KvHeads, Head, Reach, L>;
pub type PagedWork = paged::Work<Sequences, KvHeads, Groups, Head, Waves<{ WAVES }>, Windows>;
pub type PagedContext<'a> =
    paged::Context<'a, Sequences, KvHeads, Groups, Head, Waves<{ WAVES }>, Windows, RowCap>;
pub type LayerKv<'a, const L: usize> = KvState<'a, KvHeads, Head, Reach, L>;

pub type HiddenNorm = RmsNorm<Hidden, { EPSILON }, Chip, Weight<m![Hidden], Chip>>;
pub type HeadNorm = RmsNorm<Head, { EPSILON }, Chip, Weight<m![Head], Chip>>;
pub type PagedAttn = attention::Attention<PhantomData<(KvHeads, Groups, Head)>, F32<{ SCALE }>>;
pub type Qwen3Attn = AttnModule<
    NormalizedQkv<Projection<QWeightHbm, KvWeightHbm, KvWeightHbm>, HeadNorm, HeadNorm>,
    Rotary<Head, Head, bf16, Chip>,
    PagedAttn,
    OWeightHbm,
>;
pub type Qwen3Mlp = GatedMlp<MlpWeightHbm, MlpWeightHbm, SwiGlu, DownWeightHbm>;
pub type Qwen3Layer =
    Sequential<Residual<HiddenNorm, Qwen3Attn, Add>, Residual<HiddenNorm, Qwen3Mlp, Add>>;

type HiddenDm = Dm<ClRep, m![RowTile / 8, Hidden / 128], m![RowTile % 8, Hidden % 128]>;
type HiddenNormDm = Dm<ClRep, m![RowTile / 8, Hidden / 128], m![Hidden % 128]>;
type HiddenTrf = TrfTensor<
    f8e4m3,
    Chip,
    ClRep,
    ActS,
    m![RowTile % 8],
    m![Hidden % 128 / 32, RowTile / 8, Hidden % 32],
>;
type HiddenScDm = DmTensor<f32, Chip, ClRep, m![RowTile / 8, 32], m![RowTile % 8]>;
type OutHiddenS = m![Hidden % 2048 / 128, RowTile / 8 # 16];
type OutHiddenDm = Dm<ClO, OutHiddenS, m![RowTile % 8, Hidden % 128]>;
type QStoreDm = Dm<ClQ, QStoreS, m![RowTile % 8, Head]>;
type KvStoreDm = Dm<ClKv, KvStoreS, m![RowTile % 8, Head]>;
type MlpOutS = m![Inter % 6144 / 768, Inter % 768 / 384, RowTile / 8 # 16];
type MlpOutDm = Dm<ClInter, MlpOutS, m![RowTile % 8, Inter % 384]>;
type RowStep = Index<Tile<Row, { RowTile::SIZE }>>;

#[derive(DeviceSend)]
pub struct Qwen3<const L: usize> {
    pub layers: Layers<[Qwen3Layer; L], Rolled>,
}

impl<const L: usize> Qwen3<L> {
    pub fn new(layers: [Qwen3Layer; L]) -> Self {
        Self {
            layers: Layers {
                layers,
                kind: Rolled,
            },
        }
    }
}

macro_rules! layer_views {
    ($($tag:ident : $ty:ty => |$layer:ident| $expr:expr),* $(,)?) => {
        $(
            pub struct $tag;

            impl<const L: usize> LayerView<$tag> for Qwen3<L> {
                type Item = $ty;

                fn layer(&self, index: usize) -> &$ty {
                    let $layer = &self.layers.layers[index % L];
                    $expr
                }
            }
        )*
    };
}

layer_views! {
    InputNorm: HiddenNorm => |l| &l.0.0,
    QNorm: HeadNorm => |l| &l.0.1.qkv.query_norm,
    KNorm: HeadNorm => |l| &l.0.1.qkv.key_norm,
    QProj: QWeightHbm => |l| &l.0.1.qkv.projection.query,
    KProj: KvWeightHbm => |l| &l.0.1.qkv.projection.key,
    VProj: KvWeightHbm => |l| &l.0.1.qkv.projection.value,
    OProj: OWeightHbm => |l| &l.0.1.output,
    PostNorm: HiddenNorm => |l| &l.1.0,
    GateProj: MlpWeightHbm => |l| &l.1.1.gate,
    UpProj: MlpWeightHbm => |l| &l.1.1.up,
    DownProj: DownWeightHbm => |l| &l.1.1.down,
}

/// Typed per-layer weight handle bundle indexed by `(&w.field, l)`.
pub struct Weights<'m, S: Sequencer, const L: usize> {
    pub input_layernorm: Handle<S, LayerParam<'m, Qwen3<L>, InputNorm>>,
    pub q_norm: Handle<S, LayerParam<'m, Qwen3<L>, QNorm>>,
    pub k_norm: Handle<S, LayerParam<'m, Qwen3<L>, KNorm>>,
    pub q_proj: Handle<S, LayerParam<'m, Qwen3<L>, QProj>>,
    pub k_proj: Handle<S, LayerParam<'m, Qwen3<L>, KProj>>,
    pub v_proj: Handle<S, LayerParam<'m, Qwen3<L>, VProj>>,
    pub o_proj: Handle<S, LayerParam<'m, Qwen3<L>, OProj>>,
    pub post_attention_layernorm: Handle<S, LayerParam<'m, Qwen3<L>, PostNorm>>,
    pub gate_proj: Handle<S, LayerParam<'m, Qwen3<L>, GateProj>>,
    pub up_proj: Handle<S, LayerParam<'m, Qwen3<L>, UpProj>>,
    pub down_proj: Handle<S, LayerParam<'m, Qwen3<L>, DownProj>>,
}

impl<'m, const L: usize> Weights<'m, Eval<'_>, L> {
    fn eval(model: &'m Qwen3<L>) -> Self {
        Self {
            input_layernorm: Eval::wrap(LayerParam::new(model)),
            q_norm: Eval::wrap(LayerParam::new(model)),
            k_norm: Eval::wrap(LayerParam::new(model)),
            q_proj: Eval::wrap(LayerParam::new(model)),
            k_proj: Eval::wrap(LayerParam::new(model)),
            v_proj: Eval::wrap(LayerParam::new(model)),
            o_proj: Eval::wrap(LayerParam::new(model)),
            post_attention_layernorm: Eval::wrap(LayerParam::new(model)),
            gate_proj: Eval::wrap(LayerParam::new(model)),
            up_proj: Eval::wrap(LayerParam::new(model)),
            down_proj: Eval::wrap(LayerParam::new(model)),
        }
    }
}

impl<const L: usize> Weights<'static, Quote, L> {
    fn quote(q: &mut Quote) -> Self {
        Self {
            input_layernorm: q.input(),
            q_norm: q.input(),
            k_norm: q.input(),
            q_proj: q.input(),
            k_proj: q.input(),
            v_proj: q.input(),
            o_proj: q.input(),
            post_attention_layernorm: q.input(),
            gate_proj: q.input(),
            up_proj: q.input(),
            down_proj: q.input(),
        }
    }
}

pub fn run_qwen3<const L: usize>(
    device: &mut Device,
    model: &Qwen3<L>,
    rows: &Value,
    input: &HiddenHbm,
    rotation: &Rotation<Head, Chip, RowCap>,
    cache: &mut KvCache<L>,
    work: &PagedWork,
) -> HiddenHbm {
    let live_rows = rows.extent::<m![RowCap]>();
    let work_ctx = work.read::<RowCap>();
    let mut input_copy = HiddenHbm::new();
    input
        .view()
        .to_hbm_view(&mut device.tdma, input_copy.view_mut());
    let mut rot_low = RotHbm::new();
    rotation
        .low
        .view()
        .to_hbm_view(&mut device.tdma, rot_low.view_mut());
    let mut rot_high = RotHbm::new();
    rotation
        .high
        .view()
        .to_hbm_view(&mut device.tdma, rot_high.view_mut());
    let mut eval = Eval::new(device);
    let weights = Weights::eval(model);
    let out = forward(
        &mut eval,
        Range::new(L),
        Range::new(live_rows),
        weights,
        Eval::wrap(input_copy),
        Eval::wrap(rot_low),
        Eval::wrap(rot_high),
        Eval::wrap(KvState(cache)),
        Eval::wrap(work_ctx),
    );
    Eval::unwrap(out)
}

pub fn quote_qwen3_8b<const L: usize>() -> ScheduleIr {
    let mut quote = Quote::new("decoder::qwen3", 1);
    let weights = Weights::<Quote, L>::quote(&mut quote);
    let input = quote.input::<HiddenHbm>();
    let rot_low = quote.input::<RotHbm>();
    let rot_high = quote.input::<RotHbm>();
    let cache = quote.input::<LayerKv<'static, L>>();
    let work = quote.input::<PagedContext<'static>>();
    let out = template::<Quote, L>(
        &mut quote,
        Range::symbolic(),
        Range::symbolic(),
        &weights,
        input,
        &rot_low,
        &rot_high,
        cache,
        &work,
    );
    quote.finish(out)
}

pub fn quote_generated_qwen3_8b<const L: usize>() -> ScheduleIr {
    let mut quote = Quote::new("decoder::qwen3", 1);
    let weights = Weights::<Quote, L>::quote(&mut quote);
    let input = quote.input::<HiddenHbm>();
    let rot_low = quote.input::<RotHbm>();
    let rot_high = quote.input::<RotHbm>();
    let cache = quote.input::<LayerKv<'static, L>>();
    let work = quote.input::<PagedContext<'static>>();
    let out = crate::manual::qwen3::forward(
        &mut quote,
        Range::symbolic(),
        Range::symbolic(),
        weights.input_layernorm,
        weights.q_norm,
        weights.k_norm,
        weights.q_proj,
        weights.k_proj,
        weights.v_proj,
        weights.o_proj,
        weights.post_attention_layernorm,
        weights.gate_proj,
        weights.up_proj,
        weights.down_proj,
        input,
        rot_low,
        rot_high,
        cache,
        work,
    );
    quote.finish(out)
}

pub fn quote_manual_qwen3_8b<const L: usize>() -> ScheduleIr {
    let mut quote = Quote::new("decoder::qwen3", 1);
    let weights = Weights::<Quote, L>::quote(&mut quote);
    let input = quote.input::<HiddenHbm>();
    let rot_low = quote.input::<RotHbm>();
    let rot_high = quote.input::<RotHbm>();
    let cache = quote.input::<LayerKv<'static, L>>();
    let work = quote.input::<PagedContext<'static>>();
    let out = crate::manual::qwen3::forward(
        &mut quote,
        Range::symbolic(),
        Range::symbolic(),
        weights.input_layernorm,
        weights.q_norm,
        weights.k_norm,
        weights.q_proj,
        weights.k_proj,
        weights.v_proj,
        weights.o_proj,
        weights.post_attention_layernorm,
        weights.gate_proj,
        weights.up_proj,
        weights.down_proj,
        input,
        rot_low,
        rot_high,
        cache,
        work,
    );
    quote.finish(out)
}

#[allow(clippy::too_many_arguments)]
pub fn forward<'m, 's, 'w, S: Sequencer, const L: usize>(
    s: &mut S,
    layers: Range<Layer>,
    rows: Range<Row>,
    w: Weights<'m, S, L>,
    input: Handle<S, HiddenHbm>,
    rot_low: Handle<S, RotHbm>,
    rot_high: Handle<S, RotHbm>,
    cache: Handle<S, LayerKv<'s, L>>,
    work: Handle<S, PagedContext<'w>>,
) -> Handle<S, HiddenHbm> {
    crate::manual::qwen3::forward(
        s,
        layers,
        rows,
        w.input_layernorm,
        w.q_norm,
        w.k_norm,
        w.q_proj,
        w.k_proj,
        w.v_proj,
        w.o_proj,
        w.post_attention_layernorm,
        w.gate_proj,
        w.up_proj,
        w.down_proj,
        input,
        rot_low,
        rot_high,
        cache,
        work,
    )
}

#[allow(clippy::too_many_arguments)]
fn template<'m, 's, 'w, S: Sequencer, const L: usize>(
    s: &mut S,
    layers: Range<Layer>,
    rows: Range<Row>,
    w: &Weights<'m, S, L>,
    input: Handle<S, HiddenHbm>,
    rot_low: &Handle<S, RotHbm>,
    rot_high: &Handle<S, RotHbm>,
    cache: Handle<S, LayerKv<'s, L>>,
    work: &Handle<S, PagedContext<'w>>,
) -> Handle<S, HiddenHbm> {
    type QRows = HbmTensor<bf16, Chip, m![Reach, KvHeads, Groups, Head]>;
    type KvRows = HbmTensor<bf16, Chip, m![Reach, KvHeads, Head]>;
    type QScS = m![KvHeads % 4, Groups, 16];
    type KvScS = m![1 # 2, KvHeads % 4, 32];
    type OutScS = m![Hidden % 2048 / 128, 16];
    type MlpScS = m![Inter % 6144 / 768, Inter % 768 / 384, 16];
    type QDmW = Scaled<
        DmTensor<f8e4m3, Chip, ClQ, QS, QE>,
        DmTensor<f32, Chip, ClQ, QScS, m![Head]>,
        Fp8Channel,
    >;
    type KvDmS = m![1 # 2, KvHeads % 4, Hidden / 128];
    type KvDmW = Scaled<
        DmTensor<f8e4m3, Chip, ClKv, KvDmS, m![Head, Hidden % 128]>,
        DmTensor<f32, Chip, ClKv, KvScS, m![Head]>,
        Fp8Channel,
    >;
    type ODmW = Scaled<
        DmTensor<f8e4m3, Chip, ClO, OS, OE>,
        DmTensor<f32, Chip, ClO, OutScS, m![Hidden % 128]>,
        Fp8Channel,
    >;
    type MlpDmW = Scaled<
        DmTensor<f8e4m3, Chip, ClInter, MlpS, MlpE>,
        DmTensor<f32, Chip, ClInter, MlpScS, m![Inter % 384]>,
        Fp8Channel,
    >;
    type DownDmW = Scaled<
        DmTensor<f8e4m3, Chip, ClDown, DownS, DownE>,
        DmTensor<f32, Chip, ClDown, OutScS, m![Hidden % 128]>,
        Fp8Channel,
    >;

    let tiles = rows.tiled::<{ RowTile::SIZE }>();
    let (out, _cache) =
        s.fold(layers, (input, cache), |layer, l, (hidden, cache)| {
            let in_norm = layer.op(
                Transfer::<HiddenNormDm, Tdma>::new(),
                (&w.input_layernorm, l),
            );
            let q_norm = layer.op(
                Transfer::<Dm<ClQ, QStoreS, m![Head]>, Tdma>::new(),
                (&w.q_norm, l),
            );
            let k_norm = layer.op(
                Transfer::<Dm<ClKv, KvStoreS, m![Head]>, Tdma>::new(),
                (&w.k_norm, l),
            );
            let q_w = layer.op(Transfer::<QDmW, Tdma>::new(), (&w.q_proj, l));
            let k_w = layer.op(Transfer::<KvDmW, Tdma>::new(), (&w.k_proj, l));
            let v_w = layer.op(Transfer::<KvDmW, Tdma>::new(), (&w.v_proj, l));

            let q_init = layer.empty::<QRows>();
            let k_init = layer.empty::<KvRows>();
            let v_init = layer.empty::<KvRows>();
            let (q, k, v) = layer.fold(tiles, (q_init, k_init, v_init), |row, t, (q, k, v)| {
                type QScaleS = m![OutGroups, Groups % 2, RowTile / 8 # 16];
                type QActSc = Vrf<ClRep, QScaleS, m![RowTile % 8]>;
                type QWSc = Vrf<ClRep, QScaleS, m![Head]>;
                type KvScaleS = m![OutGroups, RowTile / 8 # 32];
                type KvActSc = Vrf<ClRep, KvScaleS, m![RowTile % 8]>;
                type KvWSc = Vrf<ClRep, KvScaleS, m![Head]>;
                let h = load_hidden(row, &hidden, t);
                let normed = row.op(Normalize::<Hidden>::new(), (&h, &in_norm));
                let (act_trf, act_sc_dm) = stage_hidden(row, &normed);

                let q_act_sc_dm = row.op(
                    Transfer::<
                        DmTensor<f32, Chip, ClRep, m![32, RowTile / 8], m![RowTile % 8]>,
                        Switch<Sub>,
                    >::new(),
                    &act_sc_dm,
                );
                let q_act_sc = row.op(Transfer::<QActSc, Direct<Sub>>::new(), &q_act_sc_dm);
                let q_w_sc = row.op(Transfer::<QWSc, Direct<Sub>>::new(), &q_w);
                let q_raw = row.op(
                    Contract::<QStoreDm, Direct<Main>>::new(),
                    (&act_trf, &q_act_sc, &q_w, &q_w_sc),
                );
                let q_n = row.op(Normalize::<Head>::new(), (&q_raw, &q_norm));
                let q_rot = row.op(Rotary::<Head>::new(), (&q_n, rot_low, rot_high, t));
                let q = row.op(Transfer::<QRows, Tdma>::new(), (q, t, &q_rot));

                let kv_act_sc_dm = row.op(
                    Transfer::<
                        DmTensor<f32, Chip, ClRep, m![32, RowTile / 8], m![RowTile % 8]>,
                        Switch<Sub>,
                    >::new(),
                    &act_sc_dm,
                );
                let kv_act_sc = row.op(Transfer::<KvActSc, Direct<Sub>>::new(), &kv_act_sc_dm);
                let k_w_sc = row.op(Transfer::<KvWSc, Direct<Sub>>::new(), &k_w);
                let k_raw = row.op(
                    Contract::<KvStoreDm, Direct<Main>>::new(),
                    (&act_trf, &kv_act_sc, &k_w, &k_w_sc),
                );
                let k_n = row.op(Normalize::<Head>::new(), (&k_raw, &k_norm));
                let k_rot = row.op(Rotary::<Head>::new(), (&k_n, rot_low, rot_high, t));
                let k = row.op(Transfer::<KvRows, Tdma>::new(), (k, t, &k_rot));

                let v_w_sc = row.op(Transfer::<KvWSc, Direct<Sub>>::new(), &v_w);
                let v_raw = row.op(
                    Contract::<KvStoreDm, Direct<Main>>::new(),
                    (&act_trf, &kv_act_sc, &v_w, &v_w_sc),
                );
                let v = row.op(Transfer::<KvRows, Tdma>::new(), (v, t, &v_raw));
                (q, k, v)
            });

            let cache = layer.op(Scatter, (cache, &k, &v, work, l));
            let attended = layer.op(
                PagedAttend::<KvHeads, Groups, Head, SCALE>::new(),
                (&cache, &q, &k, &v, work, l),
            );

            let o_w = layer.op(Transfer::<ODmW, Tdma>::new(), (&w.o_proj, l));
            let res_init = layer.empty::<HiddenHbm>();
            let residual = layer.fold(tiles, res_init, |row, t, res| {
                type OInS = m![RowTile / 8, Queries / 128];
                type OIn = Dm<ClO, OInS, m![RowTile % 8, Queries % 128]>;
                type OTrf = TrfTensor<
                    f8e4m3,
                    Chip,
                    ClO,
                    OS,
                    m![RowTile % 8],
                    m![Queries % 128 / 32, RowTile / 8, Queries % 32],
                >;
                type OActSc = Vrf<ClO, OutHiddenS, m![RowTile % 8]>;
                type OWSc = Vrf<ClO, OutHiddenS, m![Hidden % 128]>;
                let att = row.op(Transfer::<OIn, Tdma>::new(), (&attended, t));
                let o_sc_dm = row.op(
                    Scale::<
                        Fp8Channel,
                        DmTensor<f32, Chip, ClO, m![RowTile / 8, 32], m![RowTile % 8]>,
                    >::new(),
                    &att,
                );
                let o_sc_vrf = row.op(
                    Transfer::<Vrf<ClO, OInS, m![RowTile % 8]>, Direct<Sub>>::new(),
                    &o_sc_dm,
                );
                let o_codes = row.op(
                    Encode::<
                        Fp8Channel,
                        DmTensor<f8e4m3, Chip, ClO, OInS, m![RowTile % 8, Queries % 128]>,
                    >::new(),
                    (&att, &o_sc_vrf),
                );
                let o_trf = row.op(Transfer::<OTrf, Switch<Sub>>::new(), &o_codes);
                let o_act_sc_dm = row.op(
                    Transfer::<
                        DmTensor<f32, Chip, ClO, m![32, RowTile / 8], m![RowTile % 8]>,
                        Switch<Sub>,
                    >::new(),
                    &o_sc_dm,
                );
                let o_act_sc = row.op(Transfer::<OActSc, Direct<Sub>>::new(), &o_act_sc_dm);
                let o_w_sc = row.op(Transfer::<OWSc, Direct<Sub>>::new(), &o_w);
                let proj = row.op(
                    Contract::<OutHiddenDm, Direct<Main>>::new(),
                    (&o_trf, &o_act_sc, &o_w, &o_w_sc),
                );
                let base = row.op(Transfer::<OutHiddenDm, Tdma>::new(), (&hidden, t));
                let merged = row.op(Add::new(), (&base, &proj));
                row.op(Transfer::<HiddenHbm, Tdma>::new(), (res, t, &merged))
            });

            let post_norm = layer.op(
                Transfer::<HiddenNormDm, Tdma>::new(),
                (&w.post_attention_layernorm, l),
            );
            let gate_w = layer.op(Transfer::<MlpDmW, Tdma>::new(), (&w.gate_proj, l));
            let up_w = layer.op(Transfer::<MlpDmW, Tdma>::new(), (&w.up_proj, l));
            let down_w = layer.op(Transfer::<DownDmW, Tdma>::new(), (&w.down_proj, l));
            let hidden = layer.fold(tiles, hidden, |row, t, hidden| {
                type MlpScaleS = m![OutGroups, Inter % 768 / 384, RowTile / 8 # 16];
                type MlpActSc = Vrf<ClRep, MlpScaleS, m![RowTile % 8]>;
                type MlpWSc = Vrf<ClRep, MlpScaleS, m![Inter % 384]>;
                type DTrf = TrfTensor<
                    f8e4m3,
                    Chip,
                    ClDown,
                    DownS,
                    m![RowTile % 8],
                    m![RowTile / 8, Inter % 192],
                >;
                type DActSc = Vrf<ClDown, OutHiddenS, m![RowTile % 8]>;
                type DWSc = Vrf<ClDown, OutHiddenS, m![Hidden % 128]>;

                let res_in = load_hidden(row, &residual, t);
                let normed = row.op(Normalize::<Hidden>::new(), (&res_in, &post_norm));
                let (act_trf, act_sc_dm) = stage_hidden(row, &normed);

                let mlp_act_sc_dm = row.op(
                    Transfer::<
                        DmTensor<f32, Chip, ClRep, m![32, RowTile / 8], m![RowTile % 8]>,
                        Switch<Sub>,
                    >::new(),
                    &act_sc_dm,
                );
                let mlp_act_sc = row.op(Transfer::<MlpActSc, Direct<Sub>>::new(), &mlp_act_sc_dm);
                let gate_w_sc = row.op(Transfer::<MlpWSc, Direct<Sub>>::new(), &gate_w);
                let gate = row.op(
                    Contract::<MlpOutDm, Direct<Main>>::new(),
                    (&act_trf, &mlp_act_sc, &gate_w, &gate_w_sc),
                );
                let up_w_sc = row.op(Transfer::<MlpWSc, Direct<Sub>>::new(), &up_w);
                let up = row.op(
                    Contract::<MlpOutDm, Direct<Main>>::new(),
                    (&act_trf, &mlp_act_sc, &up_w, &up_w_sc),
                );
                let gated = row.op(SwiGlu::new(), (&gate, &up));

                let d_amax_loc = row.op(
                    Magnitude::<Inter, DmTensor<f32, Chip, ClInter, MlpOutS, m![RowTile % 8]>>::new(
                    ),
                    &gated,
                );
                let d_amax_tr = row.op(
                    Transfer::<
                        DmTensor<
                            f32,
                            Chip,
                            ClInter,
                            m![RowTile / 8 # 16, Inter % 6144 / 384],
                            m![RowTile % 8],
                        >,
                        Switch<Sub>,
                    >::new(),
                    &d_amax_loc,
                );
                let d_amax_cl = row.op(
                    Max::<
                        Inter,
                        DmTensor<f32, Chip, ClInter, m![RowTile / 8 # 16, 16], m![RowTile % 8]>,
                    >::new(),
                    &d_amax_tr,
                );
                let d_amax_peer = row.op(
                    Transfer::<
                        DmTensor<f32, Chip, ClInter, m![RowTile / 8 # 16, 16], m![RowTile % 8]>,
                        ClusterSwap,
                    >::new(),
                    &d_amax_cl,
                );
                let d_amax = row.op(
                    Max::<
                        Inter,
                        DmTensor<f32, Chip, ClRep, m![RowTile / 8 # 16, 16], m![RowTile % 8]>,
                    >::new(),
                    (&d_amax_cl, &d_amax_peer),
                );
                let d_sc_tr = row.op(
                    Scale::<
                        Fp8Channel,
                        DmTensor<f32, Chip, ClRep, m![RowTile / 8 # 16, 16], m![RowTile % 8]>,
                    >::new(),
                    &d_amax,
                );
                let d_sc_dm = row.op(
                    Transfer::<
                        DmTensor<f32, Chip, ClRep, m![16, RowTile / 8 # 16], m![RowTile % 8]>,
                        Switch<Sub>,
                    >::new(),
                    &d_sc_tr,
                );
                let d_sc_enc = row.op(
                    Transfer::<Vrf<ClInter, MlpOutS, m![RowTile % 8]>, Direct<Sub>>::new(),
                    &d_sc_dm,
                );
                let d_codes = row.op(
                    Encode::<
                        Fp8Channel,
                        DmTensor<f8e4m3, Chip, ClInter, MlpOutS, m![RowTile % 8, Inter % 384]>,
                    >::new(),
                    (&gated, &d_sc_enc),
                );
                let d_codes_routed = row.op(
                    Transfer::<
                        DmTensor<
                            f8e4m3,
                            Chip,
                            ClDown,
                            m![4, Inter / 192],
                            m![RowTile % 8, RowTile / 8, Inter % 192],
                        >,
                        Tdma,
                    >::new(),
                    &d_codes,
                );
                let d_trf = row.op(Transfer::<DTrf, Direct<Sub>>::new(), &d_codes_routed);
                let d_act_sc = row.op(Transfer::<DActSc, Direct<Sub>>::new(), &d_sc_dm);
                let d_w_sc = row.op(Transfer::<DWSc, Direct<Sub>>::new(), &down_w);
                let down = row.op(
                    Contract::<OutHiddenDm, Direct<Main>>::new(),
                    (&d_trf, &d_act_sc, &down_w, &d_w_sc),
                );
                let base = row.op(Transfer::<OutHiddenDm, Tdma>::new(), (&residual, t));
                let merged = row.op(Add::new(), (&base, &down));
                row.op(Transfer::<HiddenHbm, Tdma>::new(), (hidden, t, &merged))
            });
            (hidden, cache)
        });
    out
}

fn load_hidden<S: Sequencer>(
    s: &mut S,
    src: &Handle<S, HiddenHbm>,
    t: RowStep,
) -> Handle<S, HiddenDm> {
    s.op(Transfer::<HiddenDm, Tdma>::new(), (src, t))
}

fn stage_hidden<S: Sequencer>(
    s: &mut S,
    normed: &Handle<S, HiddenDm>,
) -> (Handle<S, HiddenTrf>, Handle<S, HiddenScDm>) {
    let sc_dm = s.op(Scale::<Fp8Channel, HiddenScDm>::new(), normed);
    let sc_vrf = s.op(
        Transfer::<Vrf<ClRep, m![RowTile / 8, Hidden / 128], m![RowTile % 8]>, Direct<Sub>>::new(),
        &sc_dm,
    );
    let codes = s.op(
        Encode::<
            Fp8Channel,
            DmTensor<
                f8e4m3,
                Chip,
                ClRep,
                m![RowTile / 8, Hidden / 128],
                m![RowTile % 8, Hidden % 128],
            >,
        >::new(),
        (normed, &sc_vrf),
    );
    let trf = s.op(Transfer::<HiddenTrf, Switch<Sub>>::new(), &codes);
    (trf, sc_dm)
}
