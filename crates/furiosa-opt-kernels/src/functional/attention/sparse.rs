//! Latent sparse multi-query attention (`K == V`) with learned per-head attention sinks.

use crate::functional::attention::ScaledDotProductAttention;
use crate::primitives::order::{Dense, Lanes as _, Packets};
use crate::primitives::reduce::Along;
use crate::primitives::tag::{self, Guard};
use crate::primitives::{Map, Reduce, Transport, ZipWith, contramap, map, reduce, zip_with};
use crate::tensor::layout::BroadcastClusters as Cluster;
use crate::tensor::{dm, prelude::*, scalar::F32, view};

const SCORE_FLOOR: f32 = -1e30;
const NEG_INF_BITS: i32 = f32::NEG_INFINITY.to_bits() as i32;

type Scores<D, Heads, Selected, C> = DmTensor<D, C, Cluster, m![Heads # 256], m![Selected]>;
type PerHead<D, Heads, C> = DmTensor<D, C, Cluster, m![Heads # 256], m![1 # 8]>;
type OverSelected<Selected> =
    Along<Selected, Packets<m![Selected / 8], m![Selected % 8]>, m![1], m![1 # 8]>;
type SelectedOrder<Selected> = Packets<m![Selected / 8], m![Selected % 8]>;
type HeadOrder<Head> = Packets<m![Head / 8], m![Head % 8]>;
type HeadRows<D, Heads, Head, C> = DmTensor<D, C, Cluster, m![Heads # 256], m![Head]>;
type EightKv<D, Heads, Selected, Head, C> =
    DmTensor<D, C, Cluster, m![Heads # 256], m![Selected % 8, Head]>;
type EightKvOrder<Selected, Head> = Packets<m![Selected % 8, Head / 8], m![Head % 8]>;

impl<Heads: AxisName, Head: AxisName, Selected: AxisName, C: M, const SCALE: usize>
    ScaledDotProductAttention
    for (
        &HbmTensor<bf16, C, m![Heads, Head]>,
        &HbmTensor<bf16, C, m![Selected, Head]>,
        &HbmTensor<i32, C, m![Selected]>,
        &HbmTensor<f32, C, m![Heads, 1 # 8]>,
        F32<SCALE>,
    )
{
    type Output = HbmTensor<bf16, C, m![Heads, Head]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        const {
            assert!(Heads::SIZE <= 256 && Heads::SIZE.is_multiple_of(8));
            assert!(Head::SIZE > 0 && Head::SIZE.is_multiple_of(8));
            assert!(Selected::SIZE > 0 && Selected::SIZE.is_multiple_of(8));
        };
        let (query, kv, indices, sink, scale) = self;
        let factor = f32::from(scale);

        let q_dm = contramap::<HeadRows<bf16, Heads, Head, C>, { Transport::Tdma }, (), _>(
            &mut *device,
            query,
        );
        let q_vrf = contramap::<
            VrfTensor<f32, C, Cluster, m![Heads # 256], m![Head]>,
            { Transport::Direct(Tu::Sub) },
            HeadOrder<Head>,
            _,
        >(&mut *device, q_dm.view());
        let idx_dm = contramap::<
            DmTensor<i32, C, Cluster, m![256], m![Selected]>,
            { Transport::Tdma },
            (),
            _,
        >(&mut *device, indices);
        let idx_rows = view::relabel::<
            DmTensorView<'_, i32, C, Cluster, m![Heads # 256], m![Selected]>,
            _,
        >(idx_dm.view());
        let valid_mask: Scores<f32, Heads, Selected, C> = map(
            &mut *device,
            Map::<Scores<f32, Heads, Selected, C>, SelectedOrder<Selected>>::tagged(
                [Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False],
                |idx| {
                    idx.and(0)
                        .or(tag::imm(Guard::set(0), NEG_INF_BITS).imm(Guard::all().into(), 0))
                        .floats()
                },
            ),
            idx_rows.clone(),
        );
        let valid_zero: Scores<f32, Heads, Selected, C> = map(
            &mut *device,
            Map::<Scores<f32, Heads, Selected, C>, SelectedOrder<Selected>>::tagged(
                [Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False],
                |idx| {
                    idx.and(0)
                        .or(tag::imm(Guard::clear(0), 1.0f32.to_bits() as i32)
                            .imm(Guard::all().into(), 0))
                        .floats()
                },
            ),
            idx_rows,
        );

        let kv_blocks = view::relabel::<
            HbmTensorView<'_, bf16, C, m![Selected / 8, Selected % 8, Head]>,
            _,
        >(kv.view());
        let mut scores_blocks: DmTensor<
            f32,
            C,
            Cluster,
            m![Heads # 256],
            m![Selected / 8, Selected % 8],
        > = dm();
        for blk in 0..Selected::SIZE / 8 {
            let kv8_all = contramap::<
                DmTensor<bf16, C, Cluster, m![256], m![Selected % 8, Head]>,
                { Transport::Tdma },
                (),
                _,
            >(
                &mut *device,
                view::tile::<
                    m![Selected / 8],
                    1,
                    m![Selected / 8 = 1 # (Selected / 8), Selected % 8, Head],
                    _,
                >(kv_blocks.clone(), blk),
            );
            let kv8_view = view::relabel::<
                DmTensorView<'_, bf16, C, Cluster, m![Heads # 256], m![Selected % 8, Head]>,
                _,
            >(kv8_all.view());
            let prod: EightKv<f32, Heads, Selected, Head, C> = map(
                &mut *device,
                Map::<EightKv<f32, Heads, Selected, Head, C>, EightKvOrder<Selected, Head>>::on(
                    |k| k.fp(|k| k.mul(&q_vrf)),
                ),
                kv8_view,
            );
            reduce(
                &mut *device,
                Reduce::<
                    { ReduceOp::Sum },
                    DmTensor<
                        f32,
                        C,
                        Cluster,
                        m![Heads # 256],
                        m![Selected / 8 = 1 #{!} (Selected / 8), Selected % 8],
                    >,
                    Along<Head, EightKvOrder<Selected, Head>, m![Selected % 8], Dense>,
                >::on(|v| v.fours(), |s| s.pad()),
                (
                    prod.view(),
                    view::tile::<
                        m![Selected / 8],
                        1,
                        m![Selected / 8 = 1 #{!} (Selected / 8), Selected % 8],
                        _,
                    >(scores_blocks.view_mut(), blk),
                ),
            );
        }

        let raw_scores: Scores<f32, Heads, Selected, C> = view::relabel(scores_blocks);
        let scaled_scores: Scores<f32, Heads, Selected, C> = map(
            &mut *device,
            Map::<Scores<f32, Heads, Selected, C>, SelectedOrder<Selected>>::on(|s| {
                s.fp(|s| s.mul(factor))
            }),
            raw_scores.view(),
        );
        let valid_mask_vrf = contramap::<
            VrfTensor<f32, C, Cluster, m![Heads # 256], m![Selected]>,
            { Transport::Direct(Tu::Sub) },
            SelectedOrder<Selected>,
            _,
        >(&mut *device, valid_mask.view());
        let masked_scores = zip_with(
            &mut *device,
            ZipWith::<Scores<f32, Heads, Selected, C>>::on(|s, m| s.add(m)),
            (scaled_scores.view(), &valid_mask_vrf),
        );
        let row_max = reduce(
            &mut *device,
            Reduce::<{ ReduceOp::Max }, PerHead<f32, Heads, C>, OverSelected<Selected>>::on(
                |s| s.fours(),
                |m| m.pad().max(SCORE_FLOOR),
            ),
            masked_scores.view(),
        );
        let row_max_vrf = contramap::<
            VrfTensor<f32, C, Cluster, m![Heads # 256], m![1 # 8]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(&mut *device, row_max.view());
        let exp_raw: Scores<f32, Heads, Selected, C> = map(
            &mut *device,
            Map::<Scores<f32, Heads, Selected, C>, SelectedOrder<Selected>>::on(|s| {
                s.fp(|s| s.sub(&row_max_vrf).exp())
            }),
            masked_scores.view(),
        );
        let valid_zero_vrf = contramap::<
            VrfTensor<f32, C, Cluster, m![Heads # 256], m![Selected]>,
            { Transport::Direct(Tu::Sub) },
            SelectedOrder<Selected>,
            _,
        >(&mut *device, valid_zero.view());
        let exp_valid = zip_with(
            &mut *device,
            ZipWith::<Scores<f32, Heads, Selected, C>>::on(|e, z| e.mul(z)),
            (exp_raw.view(), &valid_zero_vrf),
        );
        let exp_sum = reduce(
            &mut *device,
            Reduce::<{ ReduceOp::Sum }, PerHead<f32, Heads, C>, OverSelected<Selected>>::on(
                |e| e.fours(),
                |s| s.pad(),
            ),
            exp_valid.view(),
        );
        let sink_dm =
            contramap::<PerHead<f32, Heads, C>, { Transport::Tdma }, (), _>(&mut *device, sink);
        let sink_exp: PerHead<f32, Heads, C> = map(
            &mut *device,
            Map::<PerHead<f32, Heads, C>, Packets<m![1], m![1 # 8]>>::on(|s| {
                s.fp(|s| s.sub(&row_max_vrf).exp())
            }),
            sink_dm.view(),
        );
        let sink_exp_vrf = contramap::<
            VrfTensor<f32, C, Cluster, m![Heads # 256], m![1 # 8]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(&mut *device, sink_exp.view());
        let denom = zip_with(
            &mut *device,
            ZipWith::<PerHead<f32, Heads, C>>::on(|a, b| a.add(b)),
            (exp_sum.view(), &sink_exp_vrf),
        );
        let denom_vrf = contramap::<
            VrfTensor<f32, C, Cluster, m![Heads # 256], m![1 # 8]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(&mut *device, denom.view());

        let exp_bf16: Scores<bf16, Heads, Selected, C> = map(
            &mut *device,
            Map::<Scores<bf16, Heads, Selected, C>, SelectedOrder<Selected>>::on(|e| e),
            exp_valid.view(),
        );
        let exp_hbm =
            contramap::<HbmTensor<bf16, C, m![Heads, Selected]>, { Transport::Tdma }, (), _>(
                &mut *device,
                &exp_bf16,
            );
        let mut acc: HeadRows<f32, Heads, Head, C> = map(
            &mut *device,
            Map::<HeadRows<f32, Heads, Head, C>, HeadOrder<Head>>::on(|q| q.fp(|q| q.mul(0.0f32))),
            q_dm.view(),
        );
        for pos in 0..Selected::SIZE {
            let p_col = contramap::<PerHead<bf16, Heads, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<m![Selected], 1, m![Heads, Selected = 1 # Selected], _>(
                    exp_hbm.view(),
                    pos,
                ),
            );
            let p_vrf = contramap::<
                VrfTensor<f32, C, Cluster, m![Heads # 256], m![1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(&mut *device, p_col.view());
            let kv_row = contramap::<
                DmTensor<bf16, C, Cluster, m![256], m![Head]>,
                { Transport::Tdma },
                (),
                _,
            >(
                &mut *device,
                view::tile::<m![Selected], 1, m![Selected = 1 # Selected, Head], _>(kv.view(), pos),
            );
            let kv_heads = view::relabel::<
                DmTensorView<'_, bf16, C, Cluster, m![Heads # 256], m![Head]>,
                _,
            >(kv_row.view());
            let contrib: HeadRows<f32, Heads, Head, C> = map(
                &mut *device,
                Map::<HeadRows<f32, Heads, Head, C>, HeadOrder<Head>>::on(|v| {
                    v.fp(|v| v.mul(&p_vrf))
                }),
                kv_heads,
            );
            let acc_vrf = contramap::<
                VrfTensor<f32, C, Cluster, m![Heads # 256], m![Head]>,
                { Transport::Direct(Tu::Sub) },
                HeadOrder<Head>,
                _,
            >(&mut *device, acc.view());
            zip_with(
                &mut *device,
                ZipWith::<HeadRows<f32, Heads, Head, C>>::on(|c, prev| c.add(prev)),
                (contrib.view(), &acc_vrf, acc.view_mut()),
            );
        }
        let out_dm: HeadRows<bf16, Heads, Head, C> = map(
            &mut *device,
            Map::<HeadRows<bf16, Heads, Head, C>, HeadOrder<Head>>::on(|a| {
                a.fp(|a| a.div(&denom_vrf))
            }),
            acc.view(),
        );
        contramap::<HbmTensor<bf16, C, m![Heads, Head]>, { Transport::Tdma }, (), _>(
            device, &out_dm,
        )
    }
}
