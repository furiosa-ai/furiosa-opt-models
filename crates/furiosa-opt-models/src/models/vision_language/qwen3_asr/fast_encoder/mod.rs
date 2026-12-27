//! Single-launch 8-PE (`#[device(chip = 1)]`, 2 clusters = 512 slices) fused Audio Encoder for
//! `Qwen/Qwen3-ASR-1.7B-hf`:
//! - [`FastAsrFrontendLaunch`]: 256-slice `p3` + double-buffered `conv2d1` + double-buffered
//!   4-time-parallel (`T4 x O2 x K32`) 64-byte-packet `conv2d2`/`conv2d3` + O-cluster-split
//!   `conv_out` + fused chunk compaction & sinusoidal positions -> `Hidden32<W>`.
//! - [`FastAsrTowerLaunch`]: all 24 bidirectional-attention transformer layers (in-DM `Hidden32`
//!   `LayerNorm`, O-cluster-split 1x-weight-traffic `KS=32` 64-byte-packet `qkv`/`out_proj+res`/
//!   `fc1+Gelu2x`/`fc2+res` with cross-op weight prefetch, 0-transpose 1-pass all-windows-parallel
//!   attention) + `ln_post` + `linear_1+Gelu2x` + `linear_2` -> row-major `[W::Rows, 2048]` BF16.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::attention::asr_window::{AttnCl, attend_all_windows_1pass};
use crate::ops::convolution::asr_conv::{
    add_vrf_bf16, fetch_vrf_f32, run_conv2d1_v6, run_conv2d2_v6, run_conv2d3_v6,
};
use crate::tensor::parallel::Chip;

pub use gemm_single::PackedLinear;
pub use layer_norm::FastLayerNorm;
use layer_norm::{LnAllDm, forward_hidden32_vrf, load_ln_layer_vrf};
pub use span::{
    Front8, Front16, Front32, Front64, FrontendSpan, Win1, Win2, Win4, Win8, WindowSpan,
};
pub use types::*;
pub use weights::{FastAsrEncoderWeights, FastAsrFrontendWeights, FastAsrLayerWeights};

#[macro_use]
mod gemm_pipelined;
mod gemm_proj;
mod gemm_res;
mod gemm_single;
mod layer_norm;
mod span;
mod types;
mod weights;

type AttnSl<W> = <W as WindowSpan>::AttnSl;

/// Single-launch 8-PE fused audio frontend (`p3` + `conv2d1..3` + `conv_out` + compaction/pos).
#[derive(DeviceSend)]
pub struct FastAsrFrontendLaunch<'a, S: FrontendSpan> {
    pub weights: &'a FastAsrFrontendWeights,
    pub _span: PhantomData<S>,
}

impl<'a, S: FrontendSpan, Env>
    Module<
        &HbmTensor<bf16, Chip, m![{ Symbol<S::Chunks> }, Mel / 16, Mel102, Mel % 16]>,
        Env,
        &mut (),
    > for FastAsrFrontendLaunch<'a, S>
{
    type Output = Hidden32<S::Window>;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        _: &mut (),
        mel: &HbmTensor<bf16, Chip, m![{ Symbol<S::Chunks> }, Mel / 16, Mel102, Mel % 16]>,
    ) -> Self::Output {
        let fw = self.weights;
        let (c1, c2_slab) = run_conv2d1_v6::<S::Chunks, _>(
            device,
            &fw.p3_weight,
            &fw.conv1_weight,
            &fw.conv1_bias,
            mel,
            |d| fw.conv2.weight.view().to_dm(&mut d.tdma),
        );
        let (c2, c3_slab) = run_conv2d2_v6::<S::Chunks, _>(device, &fw.conv2, c2_slab, &c1, |d| {
            fw.conv3.weight.view().to_dm(&mut d.tdma)
        });
        drop(c1);
        let (c3, conv_out_slab) =
            run_conv2d3_v6::<S::Chunks, _>(device, &fw.conv3, c3_slab, &c2, |d| {
                <S::Window as WindowSpan>::stage_conv_out(d, &fw.conv_out)
            });
        drop(c2);

        // SAFETY: `S::Chunks * T16 == S::Window::Rows`.
        let c3_2d: HbmTensor<bf16, Chip, m![{ Symbol<<S::Window as WindowSpan>::Rows> }, Flat]> =
            unsafe { c3.reshape() };
        let projected = <S::Window as WindowSpan>::run_conv_out(device, conv_out_slab, &c3_2d);
        drop(c3_2d);

        compact_and_add_positions_hidden32::<S::Window>(device, &projected, &fw.positions)
    }
}

/// Single-launch 8-PE fused 24-layer bidirectional transformer tower + post-norm + MLP projector.
#[derive(DeviceSend)]
pub struct FastAsrTowerLaunch<'a, W: WindowSpan> {
    pub weights: &'a FastAsrEncoderWeights,
    pub _span: PhantomData<W>,
}

macro_rules! run_encoder_layer {
    (
        device = $device:expr,
        layer = $layer:expr,
        layer_idx = $layer_idx:expr,
        input = $input:expr,
        drop_owned = ($($drop_owned:ident)?),
        hoisted = ($ln_all_dm:expr, $qkv_b_dm:expr, $out_b_dm:expr, $fc1_b_dm:expr, $fc2_b_dm:expr, $mask_dm:expr),
        stage_qkv = $ln1_prefetch:expr,
        next_prefetch = $next_prefetch:expr $(,)?
    ) => {{
        let (normed, qkv_slab_cur, qkv_pre) = forward_hidden32_vrf::<W, _, _>(
            $device,
            |d| {
                (
                    load_ln_layer_vrf(d, &$ln_all_dm, $layer_idx, 0),
                    load_ln_layer_vrf(d, &$ln_all_dm, $layer_idx, 1),
                )
            },
            $input,
            $ln1_prefetch,
            |d, out| W::preload_qkv_in0(d, out),
        );
        run_encoder_layer!(@body
            $device, $layer, $layer_idx, $input, ($($drop_owned)?),
            ($ln_all_dm, $qkv_b_dm, $out_b_dm, $fc1_b_dm, $fc2_b_dm, $mask_dm),
            normed, qkv_slab_cur, qkv_pre, $next_prefetch
        )
    }};
    (
        device = $device:expr,
        layer = $layer:expr,
        layer_idx = $layer_idx:expr,
        input = $input:expr,
        drop_owned = ($($drop_owned:ident)?),
        hoisted = ($ln_all_dm:expr, $qkv_b_dm:expr, $out_b_dm:expr, $fc1_b_dm:expr, $fc2_b_dm:expr, $mask_dm:expr),
        reuse_qkv = $qkv_slab_cur:expr,
        next_prefetch = $next_prefetch:expr $(,)?
    ) => {{
        let (normed, (), qkv_pre) = forward_hidden32_vrf::<W, _, _>(
            $device,
            |d| {
                (
                    load_ln_layer_vrf(d, &$ln_all_dm, $layer_idx, 0),
                    load_ln_layer_vrf(d, &$ln_all_dm, $layer_idx, 1),
                )
            },
            $input,
            |_| (),
            |d, out| W::preload_qkv_in0(d, out),
        );
        run_encoder_layer!(@body
            $device, $layer, $layer_idx, $input, ($($drop_owned)?),
            ($ln_all_dm, $qkv_b_dm, $out_b_dm, $fc1_b_dm, $fc2_b_dm, $mask_dm),
            normed, $qkv_slab_cur, qkv_pre, $next_prefetch
        )
    }};
    (@body
        $device:expr, $layer:expr, $layer_idx:expr, $input:expr, ($($drop_owned:ident)?),
        ($ln_all_dm:expr, $qkv_b_dm:expr, $out_b_dm:expr, $fc1_b_dm:expr, $fc2_b_dm:expr, $mask_dm:expr),
        $normed:ident, $qkv_slab_cur:expr, $qkv_pre:ident, $next_prefetch:expr
    ) => {{
        let (qkv, out_slab) = W::run_qkv(
            $device,
            $qkv_slab_cur,
            &$qkv_b_dm,
            $layer_idx,
            &$normed,
            $qkv_pre,
            |d| W::stage_out_proj(d, &$layer.out_proj),
        );
        drop($normed);
        let (ctx, attn_pre) =
            attend_all_windows_1pass::<W::Wins, W::AttnQGroups, W::AttnTile, AttnSl<W>, _>(
                $device,
                &qkv,
                &$mask_dm,
                |d| W::preload_after_attn_v(d, &$layer.fc1, $input),
            );
        drop(qkv);
        $(drop($drop_owned);)?
        let (after_attn, fc1_slab) = W::run_out_proj_res(
            $device,
            out_slab,
            &$out_b_dm,
            $layer_idx,
            &ctx,
            attn_pre,
            &$layer.fc1,
        );
        drop(ctx);

        let (normed2, (), fc1_pre) = forward_hidden32_vrf::<W, _, _>(
            $device,
            |d| {
                (
                    load_ln_layer_vrf(d, &$ln_all_dm, $layer_idx, 2),
                    load_ln_layer_vrf(d, &$ln_all_dm, $layer_idx, 3),
                )
            },
            &after_attn,
            |_| (),
            |d, out| W::preload_fc1_in0(d, out),
        );
        let (ffn, fc2_slab) = W::run_fc1_gelu(
            $device,
            fc1_slab,
            &$fc1_b_dm,
            $layer_idx,
            &normed2,
            fc1_pre,
            |d| W::stage_fc2(d, &$layer.fc2),
        );
        drop(normed2);
        W::run_fc2_res(
            $device,
            fc2_slab,
            &$fc2_b_dm,
            $layer_idx,
            &ffn,
            &after_attn,
            $next_prefetch,
        )
    }};
}

impl<'a, W: WindowSpan, Env>
    Module<
        (
            &Hidden32<W>,
            &HbmTensor<bf16, Chip, m![{ Symbol<W::Wins> }, WinKeys]>,
        ),
        Env,
        &mut (),
    > for FastAsrTowerLaunch<'a, W>
{
    type Output = HbmTensor<bf16, Chip, m![{ Symbol<W::Rows> }, Text]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        _: &mut (),
        (embedded, mask): (
            &Hidden32<W>,
            &HbmTensor<bf16, Chip, m![{ Symbol<W::Wins> }, WinKeys]>,
        ),
    ) -> Self::Output {
        // Hoist all 24 layers' packed LayerNorm params (`6 KB/slice`), block-contiguous BF16
        // linear biases (`~36 KB/slice`), and attention mask (`256 B/slice`) ONCE into DM.
        let ln_all_dm: LnAllDm = self.weights.ln_all.to_dm(&mut device.tdma);
        let qkv_b_dm = W::stage_qkv_biases(device, &self.weights.qkv_b_all);
        let out_b_dm = W::stage_out_biases(device, &self.weights.out_b_all);
        let fc1_b_dm = W::stage_fc1_biases(device, &self.weights.fc1_b_all);
        let fc2_b_dm = W::stage_fc2_biases(device, &self.weights.fc2_b_all);
        let mask_dm: DmTensor<bf16, Chip, AttnCl, AttnSl<W>, m![WinKeys]> =
            mask.to_dm(&mut device.tdma);

        let (mut hidden, mut qkv_slab): (Hidden32<W>, W::QkvSlab) = {
            let l0 = &self.weights.layers[0];
            let l1 = &self.weights.layers[1];
            run_encoder_layer!(
                device = device,
                layer = l0,
                layer_idx = 0,
                input = embedded,
                drop_owned = (),
                hoisted = (ln_all_dm, qkv_b_dm, out_b_dm, fc1_b_dm, fc2_b_dm, mask_dm),
                stage_qkv = |d| W::stage_qkv(d, &l0.qkv),
                next_prefetch = |d| W::stage_qkv(d, &l1.qkv),
            )
        };

        for layer_idx in 1..LAYERS - 1 {
            let l = &self.weights.layers[layer_idx];
            let l_next = &self.weights.layers[layer_idx + 1];
            let (next_hidden, next_qkv) = run_encoder_layer!(
                device = device,
                layer = l,
                layer_idx = layer_idx,
                input = &hidden,
                drop_owned = (hidden),
                hoisted = (ln_all_dm, qkv_b_dm, out_b_dm, fc1_b_dm, fc2_b_dm, mask_dm),
                reuse_qkv = qkv_slab,
                next_prefetch = |d| W::stage_qkv(d, &l_next.qkv),
            );
            hidden = next_hidden;
            qkv_slab = next_qkv;
        }

        let (hidden, l1_slab) = {
            let last_idx = LAYERS - 1;
            let l = &self.weights.layers[last_idx];
            run_encoder_layer!(
                device = device,
                layer = l,
                layer_idx = last_idx,
                input = &hidden,
                drop_owned = (hidden),
                hoisted = (ln_all_dm, qkv_b_dm, out_b_dm, fc1_b_dm, fc2_b_dm, mask_dm),
                reuse_qkv = qkv_slab,
                next_prefetch = |d| W::stage_linear1(d, &self.weights.linear_1),
            )
        };

        drop(mask_dm);
        drop(qkv_b_dm);
        drop(out_b_dm);
        drop(fc1_b_dm);
        drop(fc2_b_dm);
        drop(ln_all_dm);

        let (normed_post, ()) =
            self.weights
                .ln_post
                .forward_hidden32::<W, _>(device, &hidden, |_| ());
        drop(hidden);
        let (proj1, l2_slab) =
            W::run_linear1_gelu(device, &self.weights.linear_1, l1_slab, &normed_post, |d| {
                W::stage_linear2(d, &self.weights.linear_2)
            });
        drop(normed_post);
        W::run_linear2(device, &self.weights.linear_2, l2_slab, &proj1)
    }
}

/// Output rows produced by the 3 stride-2 conv2d stages for `frames` mel frames.
pub const fn audio_rows(frames: usize) -> usize {
    let full_chunks = frames / CHUNK_FRAMES;
    let rem = frames % CHUNK_FRAMES;
    let full_rows = full_chunks * CHUNK_OUT_ROWS;
    if rem == 0 {
        return full_rows;
    }
    let r1 = (rem - 1) / 2 + 1;
    let r2 = (r1 - 1) / 2 + 1;
    let r3 = (r2 - 1) / 2 + 1;
    full_rows + r3
}

/// Fused chunk compaction (`ci*16..ci*16+13 -> ci*13..ci*13+13`) + sinusoidal position addition
/// + zeroing of trailing rows `104..128` directly in `Hidden32<W>` (eliminates `Gather`).
fn compact_and_add_positions_hidden32<W: WindowSpan>(
    device: &mut Device,
    projected: &Hidden32<W>,
    positions: &HbmTensor<bf16, Chip, m![Phases16, Width]>,
) -> Hidden32<W> {
    type PosCl = m![Width / 512];
    type PosSl<W> = m![[Width % 512 / 32, { Symbol<<W as WindowSpan>::Wins> }] # 256];
    type ChunkDm<W> = DmTensor<bf16, Chip, PosCl, PosSl<W>, m![WinKeys = 13, Width % 32]>;

    let pos_dm: DmTensor<bf16, Chip, PosCl, PosSl<W>, m![Phases16, Width % 32]> =
        positions.to_dm(&mut device.tdma);
    let pos_vrf: VrfTensor<f32, Chip, PosCl, PosSl<W>, m![Phases16 = 13, Width % 32]> = fetch_vrf_f32!(
        device,
        pos_dm
            .view()
            .tile::<m![Phases16], 13, m![Phases16 = 13 # 16, Width % 32]>(0),
        fetch = m![Phases16 = 13, Width % 32 / 16],
        collect = m![Phases16 = 13, Width % 32 / 8],
        ax = Width,
    );
    drop(pos_dm);

    let mut tail_zero: DmTensor<bf16, Chip, PosCl, PosSl<W>, m![WinKeys = 24, Width % 32]> =
        DmTensor::new();
    tail_zero
        .view_mut()
        .memset(const { bf16::from_bits(0) }, &mut device.sub);

    let mut out: Hidden32<W> = HbmTensor::new();

    let load_ci = |device: &mut Device, ci: usize, dst: &mut ChunkDm<W>| {
        projected
            .view()
            .tile::<m![WinKeys], 13, m![
                { Symbol<W::Wins> },
                Width / 32,
                WinKeys = 13 # 128,
                Width % 32
            ]>(ci * T16::SIZE)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };
    let add_one = |device: &mut Device, x_dm: &ChunkDm<W>, y_dm: &mut ChunkDm<W>| {
        let x_p: DmTensorView<'_, bf16, Chip, PosCl, PosSl<W>, m![Phases16 = 13, Width % 32]> =
            unsafe { x_dm.view().reshape() };
        let y_p: DmTensorViewMut<'_, bf16, Chip, PosCl, PosSl<W>, m![Phases16 = 13, Width % 32]> =
            unsafe { y_dm.view_mut().reshape() };
        add_vrf_bf16!(
            device,
            x_p,
            &pos_vrf,
            y_p,
            fetch = m![Phases16 = 13, Width % 32 / 16],
            collect = m![Phases16 = 13, Width % 32 / 8],
            ax = Width,
        );
    };
    let store_ci = |device: &mut Device, y_dm: &ChunkDm<W>, out: &mut Hidden32<W>, ci: usize| {
        y_dm.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![WinKeys], 13, m![
                { Symbol<W::Wins> },
                Width / 32,
                WinKeys = 13 #{!} 128,
                Width % 32
            ]>(ci * CHUNK_OUT_ROWS),
        );
    };

    let mut x0: ChunkDm<W> = DmTensor::new();
    let mut x1: ChunkDm<W> = DmTensor::new();
    let mut y0: ChunkDm<W> = DmTensor::new();
    let mut y1: ChunkDm<W> = DmTensor::new();

    load_ci(device, 0, &mut x0);
    load_ci(device, 1, &mut x1);
    for pair in 0..WINDOW_CHUNKS / 2 {
        let ci = 2 * pair;
        add_one(device, &x0, &mut y0);
        store_ci(device, &y0, &mut out, ci);
        if ci + 2 < WINDOW_CHUNKS {
            load_ci(device, ci + 2, &mut x0);
        }
        add_one(device, &x1, &mut y1);
        store_ci(device, &y1, &mut out, ci + 1);
        if ci + 3 < WINDOW_CHUNKS {
            load_ci(device, ci + 3, &mut x1);
        }
    }

    tail_zero.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut().tile::<m![WinKeys], 24, m![
            { Symbol<W::Wins> },
            Width / 32,
            WinKeys = 24 #{!} 128,
            Width % 32
        ]>(104),
    );
    drop(pos_vrf);
    drop(tail_zero);
    out
}

#[cfg(test)]
mod tests {
    use super::layer_norm::LnGroupsAxis;
    use super::*;

    #[test]
    fn audio_rows_matches_three_stride2_conv2d_stages() {
        assert_eq!(audio_rows(0), 0);
        assert_eq!(audio_rows(1), 1);
        assert_eq!(audio_rows(8), 1);
        assert_eq!(audio_rows(9), 2);
        assert_eq!(audio_rows(CHUNK_FRAMES), CHUNK_OUT_ROWS);
        assert_eq!(audio_rows(CHUNK_FRAMES + 1), CHUNK_OUT_ROWS + 1);
        assert_eq!(audio_rows(WINDOW_FRAMES), WINDOW_CHUNKS * CHUNK_OUT_ROWS);
        assert_eq!(audio_rows(WINDOW_FRAMES), 104);
        assert_eq!(audio_rows(WINDOW_FRAMES * 2), 208);
        assert_eq!(audio_rows(3000), 30 * CHUNK_OUT_ROWS);
    }

    #[test]
    fn window_and_frontend_span_buckets_are_consistent() {
        assert_eq!(Win1::WINDOWS, 1);
        assert_eq!(<Win1 as WindowSpan>::Rows::SIZE, WINDOW_ROWS);
        assert_eq!(LnGroupsAxis::<Win1>::SIZE, 1);

        assert_eq!(Win2::WINDOWS, 2);
        assert_eq!(<Win2 as WindowSpan>::Rows::SIZE, 2 * WINDOW_ROWS);
        assert_eq!(LnGroupsAxis::<Win2>::SIZE, 1);

        assert_eq!(Win4::WINDOWS, 4);
        assert_eq!(<Win4 as WindowSpan>::Rows::SIZE, 4 * WINDOW_ROWS);
        assert_eq!(LnGroupsAxis::<Win4>::SIZE, 1);

        assert_eq!(Win8::WINDOWS, 8);
        assert_eq!(<Win8 as WindowSpan>::Rows::SIZE, 8 * WINDOW_ROWS);
        assert_eq!(LnGroupsAxis::<Win8>::SIZE, 2);

        // Every FrontendSpan chunk bucket maps 8 chunks -> 1 window (`128` padded rows).
        assert_eq!(
            <Front8 as FrontendSpan>::Chunks::SIZE * T16::SIZE,
            <<Front8 as FrontendSpan>::Window as WindowSpan>::Rows::SIZE
        );
        assert_eq!(
            <Front16 as FrontendSpan>::Chunks::SIZE * T16::SIZE,
            <<Front16 as FrontendSpan>::Window as WindowSpan>::Rows::SIZE
        );
        assert_eq!(
            <Front32 as FrontendSpan>::Chunks::SIZE * T16::SIZE,
            <<Front32 as FrontendSpan>::Window as WindowSpan>::Rows::SIZE
        );
        assert_eq!(
            <Front64 as FrontendSpan>::Chunks::SIZE * T16::SIZE,
            <<Front64 as FrontendSpan>::Window as WindowSpan>::Rows::SIZE
        );
        assert_eq!(WINDOW_CHUNKS * CHUNK_OUT_ROWS + 24, WINDOW_ROWS);
    }
}
