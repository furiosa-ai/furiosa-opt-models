//! A launch of 65 to 128 rows as one tile, its layers in one straight line.

use super::super::super::{head_gains, normalize_head, projections};
use super::super::{ClDown, ClO, DEPTH, HiddenHbm, Launch, Stack};
use super::map::*;
use crate::Module;
use crate::models::decoder::catalog::Head;
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::rotary::Rotary;
use crate::ops::primitives::method::Sub;
use furiosa_opt_std::prelude::*;
use tile::*;

/// What a tile of 128 rows needs beside the shared [`map`](super::map), a slice holding 256
/// features of a row.
pub(super) mod tile {
    use furiosa_opt_std::prelude::*;

    use super::super::super::{
        super::{DownRegister, HeadGain},
        Capacity, ClDown, ClO, DownS, Hidden, Inter32nd, Inter64th, Intermediate, OS, QWidth,
    };
    pub(crate) use super::super::Rows128 as R;
    use super::super::map::*;
    use crate::tensor::parallel::Chip;

    axes![Tiles = 8];

    pub(crate) type NormGain =
        DmTensor<bf16, Chip, ClRep, m![R / 8, Hidden / 256], m![Hidden % 256]>;
    pub(crate) type QNorm = HeadGain<QStoreS<R>>;
    pub(crate) type KNorm = HeadGain<KvStoreS<R>>;

    // # Rows a projection multiplies
    type HiddenS = m![R / 8, Hidden / 256];
    type AttendedS = m![R / 8, QWidth / 256];
    pub(crate) type HiddenRows = Rows<bf16, ClRep, HiddenS, R, m![Hidden % 256]>;
    pub(crate) type HiddenCodes = Codes<
        Rows<f8e4m3, ClRep, HiddenS, R, m![Hidden % 256]>,
        RowScales<ClRep, m![R / 8, 16], R>,
    >;
    pub(crate) type AttendedRows = Rows<bf16, ClRep, AttendedS, R, m![QWidth % 256]>;
    pub(crate) type AttendedCodes = Codes<
        Rows<f8e4m3, ClRep, AttendedS, R, m![QWidth % 256]>,
        RowScales<ClRep, m![R / 8, 16], R>,
    >;
    /// A tile's scales in every slice.
    pub(crate) type Everywhere = RowScales<ClRep, m![16, R / 8], R>;

    // # Their registers
    pub(crate) type HiddenRoute =
        Rows<f8e4m3, ClRep, m![R / 8 % 8, Hidden / 128], R, m![R / 64, Hidden % 128]>;
    pub(crate) type HiddenTrf = RowCodes<
        ClRep,
        m![OutGroups, Hidden / 128],
        R,
        m![R / 64, Hidden % 128 / 32, R / 8 % 8, Hidden % 32],
    >;
    pub(crate) type AttendedRoute =
        Rows<f8e4m3, ClO, m![R / 8 % 8, QWidth / 128], R, m![R / 64, QWidth % 128]>;
    pub(crate) type AttendedTrf =
        RowCodes<ClO, OS, R, m![R / 64, QWidth % 128 / 32, R / 8 % 8, QWidth % 32]>;

    // # The down projection, split between the clusters by output, so its codes cross through HBM
    pub(crate) type InterCodesHbm = HbmTensor<
        f8e4m3,
        Chip,
        m![
            Tiles,
            Intermediate / Inter32nd,
            R / 8,
            R % 8,
            Intermediate % Inter32nd
        ],
    >;
    pub(crate) type RowScalesHbm = HbmTensor<f32, Chip, m![Capacity, 1]>;
    pub(crate) type StoredScales = RowScales<ClRep, m![R / 8, 1 # 16], R>;
    pub(crate) type DownRows = DmTensor<
        f8e4m3,
        Chip,
        ClDown,
        m![4, Intermediate / Inter64th],
        m![R / 8, R % 8, Intermediate % Inter64th],
    >;
    pub(crate) type DownScales = RowScales<ClDown, m![16, R / 8], R>;
    pub(crate) type DownTrf = RowCodes<ClDown, DownS, R, DownRegister<R>>;
}

pub(super) struct Whole;

impl Module<(&Stack<DEPTH>, HiddenHbm, Launch<'_>)> for Whole {
    type Output = HiddenHbm;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (stack, mut x_hbm, launch): (&Stack<DEPTH>, HiddenHbm, Launch<'_>),
    ) -> HiddenHbm {
        let Launch {
            rotation: (low, high),
            mut cache,
            work,
            ..
        } = launch;
        let qkv = &stack.self_attn.qkv.projection;
        let weights = projections(qkv);
        let t = 0;
        let mut ahead = (
            Move::<QWeightDm>::new().forward(device, (&weights.query.0, 0)),
            Move::<KvWeightDm>::new().forward(device, (&weights.key.0, 0)),
            Move::<KvWeightDm>::new().forward(device, (&weights.value.0, 0)),
        );
        for l in 0..DEPTH {
            let (w_q, w_k, w_v) = ahead;
            let q_hbm = QRowsHbm::new();
            let k_hbm = KvRowsHbm::new();
            let v_hbm = KvRowsHbm::new();

            let x = Move::<HiddenRows>::new().forward(device, (&x_hbm, t));
            let residual = Move::<OutHidden<R>>::new().forward(device, (&x_hbm, t));
            let gain =
                Move::<NormGain>::new().forward(device, (&stack.input_layernorm.weight.tensor, l));
            let (q_gain, k_gain): (QNorm, KNorm) = head_gains(device, qkv, l);

            let x = HiddenNorm::new(()).forward(device, (&x, &gain));
            let x = HiddenCodes::new().forward(device, &x);
            let codes = Move::<HiddenRoute>::new().forward(device, &x.codes);
            let w_o = Move::<OWeightDm>::new().forward(device, (&stack.self_attn.output.0, l));
            let gain = Move::<NormGain>::new()
                .forward(device, (&stack.post_attention_layernorm.weight.tensor, l));
            let rows = Spread::<HiddenTrf>::new().forward(device, &codes);
            let scales = Spread::<Everywhere>::new().forward(device, &x.scales);
            let by_q = Fill::<RowFactors<ClRep, QScaleS<R>, R>>::new().forward(device, &scales);
            let out_q = Fill::<QOutFactors<R>>::new().forward(device, &w_q);
            let by_kv = Fill::<RowFactors<ClRep, KvScaleS<R>, R>>::new().forward(device, &scales);
            let out_k = Fill::<KvOutFactors<R>>::new().forward(device, &w_k);
            let out_v = Fill::<KvOutFactors<R>>::new().forward(device, &w_v);
            let q = Project::<QStore<R>>::new().forward(device, (&rows, &by_q, &w_q, &out_q));
            let k = Project::<KvStore<R>>::new().forward(device, (&rows, &by_kv, &w_k, &out_k));
            let v = Project::<KvStore<R>>::new().forward(device, (&rows, &by_kv, &w_v, &out_v));
            let q = normalize_head(device, q, &q_gain);
            let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
            let q_hbm = Move::<QRowsHbm>::new().forward(device, (q_hbm, t, &q));
            let k = normalize_head(device, k, &k_gain);
            let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
            let k_hbm = Move::<KvRowsHbm>::new().forward(device, (k_hbm, t, &k));
            let v_hbm = Move::<KvRowsHbm>::new().forward(device, (v_hbm, t, &v));

            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended =
                PagedAttn::default().forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));

            let a = Move::<AttendedRows>::new().forward(device, (&attended, t));
            let a = AttendedCodes::new().forward(device, &a);
            let codes = Move::<AttendedRoute>::new().forward(device, &a.codes);
            let w_gate = Move::<InterWeightDm>::new().forward(device, (&stack.mlp.gate_proj, l));
            let rows = Spread::<AttendedTrf>::new().forward(device, &codes);
            let scales = Spread::<Everywhere>::new().forward(device, &a.scales);
            let by = Fill::<RowFactors<ClO, OutHiddenS<R>, R>>::new().forward(device, &scales);
            let out = Fill::<OOutFactors<R>>::new().forward(device, &w_o);
            let o = Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_o, &out));
            let residual =
                Residual::<OutHidden<R>, Sub>::default().forward(device, (&residual, &o));

            let m = Move::<HiddenRows>::new().forward(device, &residual);
            let m = HiddenNorm::new(()).forward(device, (&m, &gain));
            let m = HiddenCodes::new().forward(device, &m);
            let codes = Move::<HiddenRoute>::new().forward(device, &m.codes);
            let w_up = Move::<InterWeightDm>::new().forward(device, (&stack.mlp.up_proj, l));
            let w_down = Move::<DownWeightDm>::new().forward(device, (&stack.mlp.down_proj, l));
            let rows = Spread::<HiddenTrf>::new().forward(device, &codes);
            let scales = Spread::<Everywhere>::new().forward(device, &m.scales);
            let by = Fill::<RowFactors<ClRep, InterScalesS<R>, R>>::new().forward(device, &scales);
            let out = Fill::<InterOutFactors<R>>::new().forward(device, &w_gate);
            let gate = Project::<InterOut<R>>::new().forward(device, (&rows, &by, &w_gate, &out));
            let out = Fill::<InterOutFactors<R>>::new().forward(device, &w_up);
            let up = Project::<InterOut<R>>::new().forward(device, (&rows, &by, &w_up, &out));

            let (codes, scales, _) = Gated::<R>::new().forward(device, (&gate, &up));
            let scales = Spread::<StoredScales>::new().forward(device, &scales);
            let codes_hbm =
                Move::<InterCodesHbm>::new().forward(device, (InterCodesHbm::new(), t, &codes));
            let scales_hbm =
                Move::<RowScalesHbm>::new().forward(device, (RowScalesHbm::new(), t, &scales));
            let codes = Move::<DownRows>::new().forward(device, (&codes_hbm, t));
            let scales = Move::<DownScales>::new().forward(device, (&scales_hbm, t));
            ahead = if l + 1 < DEPTH {
                (
                    Move::<QWeightDm>::new().forward(device, (&weights.query.0, l + 1)),
                    Move::<KvWeightDm>::new().forward(device, (&weights.key.0, l + 1)),
                    Move::<KvWeightDm>::new().forward(device, (&weights.value.0, l + 1)),
                )
            } else {
                (
                    QWeightDm::unwritten(),
                    KvWeightDm::unwritten(),
                    KvWeightDm::unwritten(),
                )
            };
            let rows = Fill::<DownTrf>::new().forward(device, &codes);
            let by = Fill::<RowFactors<ClDown, OutHiddenS<R>, R>>::new().forward(device, &scales);
            let out = Fill::<OOutFactors<R>>::new().forward(device, &w_down);
            let down = Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
            let x = Residual::<OutHidden<R>, Sub>::default().forward(device, (&residual, &down));
            x_hbm = Move::<HiddenHbm>::new().forward(device, (x_hbm, t, &x));
        }
        x_hbm
    }
}
