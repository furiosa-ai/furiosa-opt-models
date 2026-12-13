//! Two-cluster batched online compressor pooling (`C128` 4-term and `C4` 8-term) ([`PoolCompress`]).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Pair2, PoolHalf2, PoolTok4};
use crate::load::Load;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

axes![PoolTile32 = 32, PoolTerms8 = 8];

type PCl = m![PoolTile32 / 16];
type PSl = m![PoolTile32 % 16 # 256];

const POOL_EPS: f32 = 1e-6;

/// Batched softmax pool compressor folding 4-token blocks into RMS-normalized BF16 entries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct PoolCompress<const RATIO: usize, MaxRows: AxisName, Dim: AxisName, Chips: M = Chip>(
    PhantomData<fn() -> (MaxRows, Dim, Chips)>,
);

impl<const RATIO: usize, MaxRows: AxisName, Dim: AxisName, Chips: M>
    PoolCompress<RATIO, MaxRows, Dim, Chips>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    fn fold_terms<Terms: AxisName>(
        device: &mut Device,
        z_all: DmTensor<f32, Chips, PCl, PSl, m![Terms, Dim]>,
        a_all: DmTensor<f32, Chips, PCl, PSl, m![Terms, Dim]>,
        v_all: DmTensor<f32, Chips, PCl, PSl, m![Terms, Dim]>,
        g_vrf: &VrfTensor<f32, Chips, PCl, PSl, m![Dim]>,
    ) -> DmTensor<bf16, Chips, PCl, PSl, m![Dim]> {
        let g_all: DmTensor<f32, Chips, PCl, PSl, m![Terms, Dim]> = device
            .main
            .begin_interleaved::<Pair2, _, _, _, _, _>(z_all.view(), a_all.view())
            .fetch::<m![Terms, Dim / 256, Pair2, Dim % 256 / 8], m![Dim % 8]>()
            .collect::<m![Terms, Dim / 256, Pair2, Dim % 256 / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Pair2, m![Terms, Dim / 8]>()
            .vector_narrow_split::<m![Terms, Dim / 4], m![Dim % 4]>()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![Terms, Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit();
        drop(z_all);
        drop(a_all);

        let m_dm: DmTensor<f32, Chips, PCl, PSl, m![Dim]> = device
            .main
            .begin(g_all.view())
            .fetch::<m![Dim / 8, Terms], m![Dim % 8]>()
            .collect::<m![Dim / 8, Terms], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dim / 8, Terms, Dim % 8 / 4], m![Dim % 4]>()
            .vector_intra_slice_reduce::<Terms, m![Dim / 8, Dim % 8 / 4], m![Dim % 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit();
        let m_vrf: VrfTensor<f32, Chips, PCl, PSl, m![Dim]> = device
            .sub
            .begin(m_dm.view())
            .fetch::<m![Dim / 8], m![Dim % 8]>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .to_vrf();
        drop(m_dm);

        let w_all: DmTensor<f32, Chips, PCl, PSl, m![Terms, Dim]> = device
            .main
            .begin(g_all.view())
            .fetch::<m![Terms, Dim / 8], m![Dim % 8]>()
            .collect::<m![Terms, Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Terms, Dim / 4], m![Dim % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &m_vrf)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![Terms, Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit();
        drop(g_all);
        drop(m_vrf);

        let l_dm: DmTensor<f32, Chips, PCl, PSl, m![Dim]> = device
            .main
            .begin(w_all.view())
            .fetch::<m![Dim / 8, Terms], m![Dim % 8]>()
            .collect::<m![Dim / 8, Terms], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dim / 8, Terms, Dim % 8 / 4], m![Dim % 4]>()
            .vector_intra_slice_reduce::<Terms, m![Dim / 8, Dim % 8 / 4], m![Dim % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit();
        let l_vrf: VrfTensor<f32, Chips, PCl, PSl, m![Dim]> = device
            .sub
            .begin(l_dm.view())
            .fetch::<m![Dim / 8], m![Dim % 8]>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .to_vrf();
        drop(l_dm);

        let wv_all: DmTensor<f32, Chips, PCl, PSl, m![Terms, Dim]> = device
            .main
            .begin_interleaved::<Pair2, _, _, _, _, _>(w_all.view(), v_all.view())
            .fetch::<m![Terms, Dim / 256, Pair2, Dim % 256 / 8], m![Dim % 8]>()
            .collect::<m![Terms, Dim / 256, Pair2, Dim % 256 / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Pair2, m![Terms, Dim / 8]>()
            .vector_narrow_split::<m![Terms, Dim / 4], m![Dim % 4]>()
            .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_widen_concat::<m![Terms, Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit();
        drop(w_all);
        drop(v_all);
        let a_dm: DmTensor<f32, Chips, PCl, PSl, m![Dim]> = device
            .main
            .begin(wv_all.view())
            .fetch::<m![Dim / 8, Terms], m![Dim % 8]>()
            .collect::<m![Dim / 8, Terms], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dim / 8, Terms, Dim % 8 / 4], m![Dim % 4]>()
            .vector_intra_slice_reduce::<Terms, m![Dim / 8, Dim % 8 / 4], m![Dim % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit();
        drop(wv_all);

        let avg: DmTensor<bf16, Chips, PCl, PSl, m![Dim]> = device
            .main
            .begin(a_dm.view())
            .fetch::<m![Dim / 8], m![Dim % 8]>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
            .vector_fp_div(&l_vrf)
            .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
            .vector_final()
            .cast::<bf16, m![Dim % 8 # 16]>()
            .commit_trim::<m![Dim % 8]>()
            .commit();
        drop(a_dm);
        drop(l_vrf);

        let inv_d = const { 1.0_f32 / Dim::SIZE as f32 };
        let ms_dm: DmTensor<f32, Chips, PCl, PSl, m![1 # 8]> = device
            .main
            .begin(avg.view())
            .fetch::<m![Dim / 16], m![Dim % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                BinaryArgMode::Mode00,
                0.0_f32,
            )
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_d)
            .vector_intra_slice_reduce::<Dim, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let inv_rms_dm: DmTensor<f32, Chips, PCl, PSl, m![1 # 8]> = device
            .main
            .begin(ms_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, POOL_EPS)
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(ms_dm);
        let inv_vrf: VrfTensor<f32, Chips, PCl, PSl, m![1 # 8]> = device
            .sub
            .begin(inv_rms_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        drop(inv_rms_dm);

        let out: DmTensor<bf16, Chips, PCl, PSl, m![Dim]> = device
            .main
            .begin(avg.view())
            .fetch::<m![Dim / 16], m![Dim % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), g_vrf)
            .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
            .vector_final()
            .cast::<bf16, m![Dim % 8 # 16]>()
            .commit_trim::<m![Dim % 8]>()
            .commit();
        drop(avg);
        drop(inv_vrf);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn fold_tiled<Terms: AxisName>(
        device: &mut Device,
        z_g: HbmTensorView<'_, f32, Chips, m![MaxRows / 128, PoolTile32, Terms, Dim]>,
        v_g: HbmTensorView<'_, f32, Chips, m![MaxRows / 128, PoolTile32, Terms, Dim]>,
        a_g: HbmTensorView<'_, f32, Chips, m![MaxRows / 128, PoolTile32, Terms, Dim]>,
        norm_w: &HbmTensor<bf16, Chips, m![Dim]>,
        live: &Value<Chips>,
        out_entries: &mut HbmTensor<bf16, Chips, m![MaxRows / 4, Dim]>,
    ) {
        let n_rows = live.extent::<m![MaxRows]>();
        let tiles = (n_rows + 127) / 128;
        if tiles == 0 {
            return;
        }
        let g_dm: DmTensor<bf16, Chips, PCl, PSl, m![Dim]> = norm_w.to_dm(&mut device.tdma);
        let g_vrf: VrfTensor<f32, Chips, PCl, PSl, m![Dim]> = device
            .sub
            .begin(g_dm.view())
            .fetch::<m![Dim / 16], m![Dim % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .to_vrf();
        drop(g_dm);

        for t in 0..tiles {
            let z_all: DmTensor<f32, Chips, PCl, PSl, m![Terms, Dim]> = z_g
                .clone()
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 # (MaxRows / 128), PoolTile32, Terms, Dim],
                >(t)
                .to_dm(&mut device.tdma);
            let a_all: DmTensor<f32, Chips, PCl, PSl, m![Terms, Dim]> = a_g
                .clone()
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 # (MaxRows / 128), PoolTile32, Terms, Dim],
                >(t)
                .to_dm(&mut device.tdma);
            let v_all: DmTensor<f32, Chips, PCl, PSl, m![Terms, Dim]> = v_g
                .clone()
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 # (MaxRows / 128), PoolTile32, Terms, Dim],
                >(t)
                .to_dm(&mut device.tdma);

            let closed = Self::fold_terms::<Terms>(device, z_all, a_all, v_all, &g_vrf);
            closed.view().to_hbm_view(
                &mut device.tdma,
                unsafe {
                    out_entries
                        .view_mut()
                        .reshape::<Chips, m![MaxRows / 128, PoolTile32, Dim]>()
                }
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 #{!} (MaxRows / 128), PoolTile32, Dim],
                >(t),
            );
        }
        drop(g_vrf);
    }

    /// Folds 4-token single-half compressor outputs across `2` clusters in `32`-entry tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn fold_single(
        &self,
        device: &mut Device,
        z_in: &HbmTensor<f32, Chips, m![MaxRows, Dim]>,
        v_in: &HbmTensor<f32, Chips, m![MaxRows, Dim]>,
        ape_in: &HbmTensor<f32, Chips, m![MaxRows, Dim]>,
        norm_w: &HbmTensor<bf16, Chips, m![Dim]>,
        live: &Value<Chips>,
        out_entries: &mut HbmTensor<bf16, Chips, m![MaxRows / 4, Dim]>,
    ) {
        const {
            assert!(Dim::SIZE == 512 || Dim::SIZE == 1024);
            assert!(MaxRows::SIZE >= 128 && MaxRows::SIZE.is_multiple_of(128));
        }
        let z_g = unsafe {
            z_in.view()
                .reshape::<Chips, m![MaxRows / 128, PoolTile32, PoolTok4, Dim]>()
        };
        let v_g = unsafe {
            v_in.view()
                .reshape::<Chips, m![MaxRows / 128, PoolTile32, PoolTok4, Dim]>()
        };
        let a_g = unsafe {
            ape_in
                .view()
                .reshape::<Chips, m![MaxRows / 128, PoolTile32, PoolTok4, Dim]>()
        };
        Self::fold_tiled::<PoolTok4>(device, z_g, v_g, a_g, norm_w, live, out_entries);
    }

    /// Folds 4-token x 2-half compressor outputs across `2` clusters in `32`-entry tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn fold_halves(
        &self,
        device: &mut Device,
        z_in: &HbmTensor<f32, Chips, m![MaxRows, PoolHalf2, Dim]>,
        v_in: &HbmTensor<f32, Chips, m![MaxRows, PoolHalf2, Dim]>,
        ape_in: &HbmTensor<f32, Chips, m![MaxRows, PoolHalf2, Dim]>,
        norm_w: &HbmTensor<bf16, Chips, m![Dim]>,
        live: &Value<Chips>,
        out_entries: &mut HbmTensor<bf16, Chips, m![MaxRows / 4, Dim]>,
    ) {
        const {
            assert!(Dim::SIZE == 512 || Dim::SIZE == 128);
            assert!(MaxRows::SIZE >= 128 && MaxRows::SIZE.is_multiple_of(128));
        }
        let z_g = unsafe {
            z_in.view()
                .reshape::<Chips, m![MaxRows / 128, PoolTile32, PoolTerms8, Dim]>()
        };
        let v_g = unsafe {
            v_in.view()
                .reshape::<Chips, m![MaxRows / 128, PoolTile32, PoolTerms8, Dim]>()
        };
        let a_g = unsafe {
            ape_in
                .view()
                .reshape::<Chips, m![MaxRows / 128, PoolTile32, PoolTerms8, Dim]>()
        };
        Self::fold_tiled::<PoolTerms8>(device, z_g, v_g, a_g, norm_w, live, out_entries);
    }
}
