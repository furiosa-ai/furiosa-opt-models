//! A launch of at most one [`RowTile`] of rows, its layers in one straight line: every
//! operand of the tile stays in DM from its producer to its reader.

use super::{super::*, RowTile};

type NormGain = DmTensor<bf16, Chip, ClRep, m![RowTile / 8 # 8, Hidden / 128], m![Hidden % 128]>;
type QStoreS = m![KvHeads % 4, Groups, RowTile / 8 # 16];
type KvStoreS = m![1 # 2, KvHeads % 4, RowTile / 8 # 32];
type OutHiddenS = m![Hidden % 2048 / 128, RowTile / 8 # 16];
type DownOutS = m![Hidden / 256, RowTile / 8 # 16];
type MlpOutS = m![Intermediate % InterHalf / Inter16th, Intermediate % Inter16th / Inter32nd, RowTile / 8 # 16];
type QScaleS = m![OutGroups, Groups % 2, RowTile / 8 # 16];
type KvScaleS = m![OutGroups, RowTile / 8 # 32];
type MlpScaleS = m![OutGroups, Intermediate % Inter16th / Inter32nd, RowTile / 8 # 16];

type QNorm = HeadGain<QStoreS>;
type KNorm = HeadGain<KvStoreS>;
type QWSc = VrfTensor<f32, Chip, ClRep, QScaleS, m![Head]>;
type KvWSc = VrfTensor<f32, Chip, ClRep, KvScaleS, m![Head]>;
type OWSc = VrfTensor<f32, Chip, ClO, OutHiddenS, m![Hidden % 128]>;
type MlpWSc = VrfTensor<f32, Chip, ClRep, MlpScaleS, m![Intermediate % Inter32nd]>;
type DownWScI = VrfTensor<f32, Chip, ClInter, DownOutS, m![Hidden % 256]>;

type ActInS = m![RowTile / 8 # 8, Hidden / 128];
type ActIn = DmTensor<bf16, Chip, ClRep, ActInS, m![RowTile % 8, Hidden % 128]>;
type ActSc = DmTensor<f32, Chip, ClRep, m![RowTile / 8 # 8, 32], m![RowTile % 8]>;
type ActScVrf = VrfTensor<f32, Chip, ClRep, ActInS, m![RowTile % 8]>;
type ActCodes = DmTensor<f8e4m3, Chip, ClRep, ActInS, m![RowTile % 8, Hidden % 128]>;
type ActTrf = TrfTensor<
    f8e4m3,
    Chip,
    ClRep,
    m![OutGroups, Hidden / 128],
    m![RowTile % 8],
    m![Hidden % 128 / 32, RowTile / 8, Hidden % 32],
>;
type QActScDm = DmTensor<f32, Chip, ClRep, m![32, RowTile / 8 # 8], m![RowTile % 8]>;
type QActScVrf = VrfTensor<f32, Chip, ClRep, QScaleS, m![RowTile % 8]>;
type KvActScVrf = VrfTensor<f32, Chip, ClRep, KvScaleS, m![RowTile % 8]>;
type QStore = DmTensor<bf16, Chip, ClQ, QStoreS, m![RowTile % 8, Head]>;
type KvStore = DmTensor<bf16, Chip, ClQ, KvStoreS, m![RowTile % 8, Head]>;

type OInS = m![RowTile / 8 # 8, QWidth / 128];
type OIn = DmTensor<bf16, Chip, ClO, OInS, m![RowTile % 8, QWidth % 128]>;
type OSc = DmTensor<f32, Chip, ClO, m![RowTile / 8 # 8, 32], m![RowTile % 8]>;
type OScVrf = VrfTensor<f32, Chip, ClO, OInS, m![RowTile % 8]>;
type OCodes = DmTensor<f8e4m3, Chip, ClO, OInS, m![RowTile % 8, QWidth % 128]>;
type OTrf = TrfTensor<
    f8e4m3,
    Chip,
    ClO,
    OS,
    m![RowTile % 8],
    m![QWidth % 128 / 32, RowTile / 8, QWidth % 32],
>;
type OActScDm = DmTensor<f32, Chip, ClO, m![32, RowTile / 8 # 8], m![RowTile % 8]>;
type OActScVrf = VrfTensor<f32, Chip, ClO, OutHiddenS, m![RowTile % 8]>;
type OutHidden = DmTensor<bf16, Chip, ClO, OutHiddenS, m![RowTile % 8, Hidden % 128]>;

type MlpActScDm = DmTensor<f32, Chip, ClRep, m![32, RowTile / 8 # 8], m![RowTile % 8]>;
type MlpActScVrf = VrfTensor<f32, Chip, ClRep, MlpScaleS, m![RowTile % 8]>;
type MlpOut = DmTensor<bf16, Chip, ClInter, MlpOutS, m![RowTile % 8, Intermediate % Inter32nd]>;
type DAmaxLoc = DmTensor<f32, Chip, ClInter, MlpOutS, m![RowTile % 8]>;
type DAmaxTr = DmTensor<
    f32,
    Chip,
    ClInter,
    m![RowTile / 8 # 16, Intermediate % InterHalf / Inter32nd],
    m![RowTile % 8],
>;
type DAmaxCl = DmTensor<f32, Chip, ClInter, m![RowTile / 8 # 16, 16], m![RowTile % 8]>;
type DAmaxRep = DmTensor<f32, Chip, ClRep, m![RowTile / 8 # 16, 16], m![RowTile % 8]>;
type DScDm = DmTensor<f32, Chip, ClRep, m![16, RowTile / 8 # 16], m![RowTile % 8]>;
type DScEncVrf = VrfTensor<f32, Chip, ClInter, MlpOutS, m![RowTile % 8]>;
type DCodes = DmTensor<f8e4m3, Chip, ClInter, MlpOutS, m![RowTile % 8, Intermediate % Inter32nd]>;
type DRouteI = DmTensor<
    f8e4m3,
    Chip,
    ClInter,
    m![RowTile / 8 # 8, Intermediate % InterHalf / Inter64th],
    m![RowTile % 8, Intermediate % Inter64th],
>;
type DTrfI = TrfTensor<
    f8e4m3,
    Chip,
    ClInter,
    DownSI,
    m![RowTile % 8],
    m![
        Intermediate % Inter64th / 32,
        RowTile / 8,
        Intermediate % 32
    ],
>;
type DActScVrfI = VrfTensor<f32, Chip, ClInter, DownOutS, m![RowTile % 8]>;
type DownPart = DmTensor<bf16, Chip, ClInter, DownOutS, m![RowTile % 8, Hidden % 256]>;
type DownFull = DmTensor<bf16, Chip, ClRep, DownOutS, m![RowTile % 8, Hidden % 256]>;

/// The query weights `layer` finds loaded: left unwritten past the last layer, and where `plan`
/// loads them at the layer itself.
#[inline]
fn load_ahead<const L: usize>(
    device: &mut Device,
    weights: &LayeredQkv<L>,
    layer: usize,
    plan: Plan,
) -> QWeightDm {
    if plan.prefetch_weights && layer < L {
        load_scaled(device, &weights.query.0, layer)
    } else {
        unloaded()
    }
}

/// Rows' codes in every output group's slices, in the order their register holds them.
type ActRoute = DmTensor<
    f8e4m3,
    Chip,
    ClRep,
    m![OutGroups, Hidden / 128],
    m![RowTile % 8, Hidden % 128 / 32, RowTile / 8, Hidden % 32],
>;
type DRouteR = DmTensor<
    f8e4m3,
    Chip,
    ClInter,
    DownSI,
    m![
        RowTile % 8,
        Intermediate % Inter64th / 32,
        RowTile / 8,
        Intermediate % 32
    ],
>;

/// Whether DMA spreads a register's codes: it moves a flit of each row group at a time, so one
/// group is quicker so and more are quicker around the switch.
const ONE_GROUP: bool = RowTile::SIZE == 8;

/// The rows' codes in the register of every query, key and value slice.
#[inline]
fn register_heads(device: &mut Device, codes: &ActCodes) -> ActTrf {
    if const { ONE_GROUP } {
        let codes = Transfer::<ActRoute, Tdma>::new().forward(device, codes);
        Transfer::<ActTrf, Direct<Sub>>::new().forward(device, &codes)
    } else {
        Transfer::<ActTrf, Switch<Sub>>::new().forward(device, codes)
    }
}

/// The gated product's codes in the register of every down-projection slice.
#[inline]
fn register_down(device: &mut Device, codes: &DCodes) -> DTrfI {
    if const { ONE_GROUP } {
        let codes = Transfer::<DRouteR, Tdma>::new().forward(device, codes);
        Transfer::<DTrfI, Direct<Sub>>::new().forward(device, &codes)
    } else {
        let codes = Transfer::<DRouteI, Tdma>::new().forward(device, codes);
        Transfer::<DTrfI, Switch<Sub>>::new().forward(device, &codes)
    }
}

/// The output projection's weights, which a layer's attention loads once its last history read is
/// in flight: the scores that follow need no transfer.
struct Guest<'w, const L: usize> {
    weight: &'w OWeight<Layered<L, Hbm>>,
    layer: usize,
}

impl<const L: usize> Module<&mut OWeightDm> for Guest<'_, L> {
    type Output = ();

    #[inline]
    fn forward(&self, device: &mut Device, place: &mut OWeightDm) {
        let codes = self.weight.codes.layer(self.layer);
        codes
            .view()
            .to_dm_view(&mut device.tdma, place.codes.view_mut());
        let scales = self.weight.scales.layer(self.layer);
        scales
            .view()
            .to_dm_view(&mut device.tdma, place.scales.view_mut());
    }
}

/// Runs the stack's `L` layers over a launch whose live rows fill at most one tile.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn run<const L: usize>(
    device: &mut Device,
    stack: &Layer<Layered<L, Hbm>>,
    mut x_hbm: HiddenHbm,
    rot_low: &RotHbm,
    rot_high: &RotHbm,
    mut cache: LayerCache<'_>,
    work: &LayerWork<'_>,
    plan: Plan,
) -> HiddenHbm {
    let qkv = projections::<L>(&stack.self_attn.qkv.projection);
    let t = 0;
    let mut ahead: QWeightDm = load_ahead(device, qkv, 0, plan);
    for l in 0..L {
        let w_q = if plan.prefetch_weights {
            ahead
        } else {
            drop(ahead);
            load_scaled(device, &qkv.query.0, l)
        };
        let q_init = QRowsHbm::new();
        let k_init = KvRowsHbm::new();
        let v_init = KvRowsHbm::new();

        let x = Transfer::<ActIn, Tdma>::new().forward(device, (&x_hbm, t));
        let res0 = Transfer::<OutHidden, Tdma>::new().forward(device, (&x_hbm, t));
        let w_n: NormGain = load_norm(device, &stack.input_layernorm, l);
        let (w_nq, w_nk): (QNorm, KNorm) =
            head_gains::<_, _, L>(device, &stack.self_attn.qkv.projection, l);
        let w_nm: NormGain = load_norm(device, &stack.post_attention_layernorm, l);
        // Not with the query's, behind the last layer's down projection: its rows would wait for
        // them.
        let w_k: KvWeightDm = load_scaled(device, &qkv.key.0, l);
        let w_v: KvWeightDm = load_scaled(device, &qkv.value.0, l);

        let xn = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&x, &w_n));
        let xsc = Scale::<Fp8Channel, ActSc>::new().forward(device, &xn);
        let xsc_v = Transfer::<ActScVrf, Direct<Sub>>::new().forward(device, &xsc);
        let xc = Encode::<Fp8Channel, ActCodes>::new().forward(device, (&xn, &xsc_v));
        let xtrf = register_heads(device, &xc);
        let q_asc_dm = Transfer::<QActScDm, Switch<Sub>>::new().forward(device, &xsc);
        let q_asc = Transfer::<QActScVrf, Direct<Sub>>::new().forward(device, &q_asc_dm);
        let q_wsc = Transfer::<QWSc, Direct<Sub>>::new().forward(device, &w_q);
        let kv_asc = Transfer::<KvActScVrf, Direct<Sub>>::new().forward(device, &q_asc_dm);
        let k_wsc = Transfer::<KvWSc, Direct<Sub>>::new().forward(device, &w_k);
        let v_wsc = Transfer::<KvWSc, Direct<Sub>>::new().forward(device, &w_v);
        let q =
            Contract::<QStore, Direct<Main>>::new().forward(device, (&xtrf, &q_asc, &w_q, &q_wsc));
        let k = Contract::<KvStore, Direct<Main>>::new()
            .forward(device, (&xtrf, &kv_asc, &w_k, &k_wsc));
        let v = Contract::<KvStore, Direct<Main>>::new()
            .forward(device, (&xtrf, &kv_asc, &w_v, &v_wsc));
        let qn = normalize_head(device, q, &w_nq);
        let qr = Rotary::<Head, Head>::new().forward(device, (&qn, rot_low, rot_high, t));
        let q_all = Transfer::<QRowsHbm, Tdma>::new().forward(device, (q_init, t, &qr));
        let kn = normalize_head(device, k, &w_nk);
        let kr = Rotary::<Head, Head>::new().forward(device, (&kn, rot_low, rot_high, t));
        let k_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (k_init, t, &kr));
        let v_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (v_init, t, &v));

        cache = Scatter.forward(device, (cache, (&k_all, &v_all), work, l));
        let history = paged::Retained {
            pool: Slot {
                blocks: &*cache.blocks,
                entry: l * cache.stride,
            },
            key: &k_all,
            value: &v_all,
            read: &Gather,
        };
        let guest = Guest {
            weight: &stack.self_attn.output.0,
            layer: l,
        };
        let mut w_o: OWeightDm = unloaded();
        let mut att = QRowsHbm::new();
        PagedAttn::default().forward(
            device,
            (&q_all, &history, work, (&guest, &mut w_o), &mut att),
        );

        let a = Transfer::<OIn, Tdma>::new().forward(device, (&att, t));
        let w_gate: MlpWeightDm = load_scaled(device, &stack.mlp.gate_proj, l);
        let osc = Scale::<Fp8Channel, OSc>::new().forward(device, &a);
        let osc_v = Transfer::<OScVrf, Direct<Sub>>::new().forward(device, &osc);
        let oc = Encode::<Fp8Channel, OCodes>::new().forward(device, (&a, &osc_v));
        let otrf = Transfer::<OTrf, Switch<Sub>>::new().forward(device, &oc);
        let o_asc_dm = Transfer::<OActScDm, Switch<Sub>>::new().forward(device, &osc);
        let o_asc = Transfer::<OActScVrf, Direct<Sub>>::new().forward(device, &o_asc_dm);
        let o_wsc = Transfer::<OWSc, Direct<Sub>>::new().forward(device, &w_o);
        let o = Contract::<OutHidden, Direct<Main>>::new()
            .forward(device, (&otrf, &o_asc, &w_o, &o_wsc));
        let sum0 = Target::<Add, OutHidden, Direct<Sub>>::default().forward(device, (&res0, &o));
        let m = Transfer::<ActIn, Tdma>::new().forward(device, &sum0);
        let w_up: MlpWeightDm = load_scaled(device, &stack.mlp.up_proj, l);
        let w_down: DownWeightDmI = load_scaled(device, &stack.mlp.down_proj, l);
        let mn = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&m, &w_nm));
        let msc = Scale::<Fp8Channel, ActSc>::new().forward(device, &mn);
        let msc_v = Transfer::<ActScVrf, Direct<Sub>>::new().forward(device, &msc);
        let mc = Encode::<Fp8Channel, ActCodes>::new().forward(device, (&mn, &msc_v));
        let mtrf = Transfer::<ActTrf, Switch<Sub>>::new().forward(device, &mc);
        let g_asc_dm = Transfer::<MlpActScDm, Switch<Sub>>::new().forward(device, &msc);
        let g_asc = Transfer::<MlpActScVrf, Direct<Sub>>::new().forward(device, &g_asc_dm);
        let g_wsc = Transfer::<MlpWSc, Direct<Sub>>::new().forward(device, &w_gate);
        let g = Contract::<MlpOut, Direct<Main>>::new()
            .forward(device, (&mtrf, &g_asc, &w_gate, &g_wsc));
        let u_wsc = Transfer::<MlpWSc, Direct<Sub>>::new().forward(device, &w_up);
        let u =
            Contract::<MlpOut, Direct<Main>>::new().forward(device, (&mtrf, &g_asc, &w_up, &u_wsc));
        let sw = SwiGlu.forward(device, (&g, &u));

        let da_loc = Magnitude::<Intermediate, DAmaxLoc>::new().forward(device, &sw);
        let da_tr = Transfer::<DAmaxTr, Switch<Sub>>::new().forward(device, &da_loc);
        let da_cl = Max::<Intermediate, DAmaxCl>::new().forward(device, &da_tr);
        let da_peer = Transfer::<DAmaxCl, ClusterSwap>::new().forward(device, &da_cl);
        let da = Max::<Intermediate, DAmaxRep>::new().forward(device, (&da_cl, &da_peer));
        let dsc_tr = Scale::<Fp8Channel, DAmaxRep>::new().forward(device, &da);
        let dsc_dm = Transfer::<DScDm, Switch<Sub>>::new().forward(device, &dsc_tr);
        let dsc_v = Transfer::<DScEncVrf, Direct<Sub>>::new().forward(device, &dsc_dm);
        let dc = Encode::<Fp8Channel, DCodes>::new().forward(device, (&sw, &dsc_v));
        let d_trf = register_down(device, &dc);
        ahead = load_ahead(device, qkv, l + 1, plan);
        let d_asc = Transfer::<DActScVrfI, Direct<Sub>>::new().forward(device, &dsc_dm);
        let d_wsc = Transfer::<DownWScI, Direct<Sub>>::new().forward(device, &w_down);
        let d_part = Contract::<DownPart, Direct<Main>>::new()
            .forward(device, (&d_trf, &d_asc, &w_down, &d_wsc));
        let d_peer = Transfer::<DownPart, ClusterSwap>::new().forward(device, &d_part);
        let d_full =
            Sum::<Intermediate, DownFull, Direct<Main>>::new().forward(device, (&d_part, &d_peer));
        let d = Transfer::<OutHidden, Tdma>::new().forward(device, &d_full);
        let sum1 = Target::<Add, OutHidden, Direct<Sub>>::default().forward(device, (&sum0, &d));
        x_hbm = Transfer::<HiddenHbm, Tdma>::new().forward(device, (x_hbm, t, &sum1));
    }
    x_hbm
}
