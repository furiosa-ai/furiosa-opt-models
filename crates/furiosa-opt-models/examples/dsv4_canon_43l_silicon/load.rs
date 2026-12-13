//! Parallel host loader for `43L` sites, DP-attention, `C128`/`C4` compressors, `embed`, and `tail`.

use furiosa_opt_models::{
    models::decoder::attention::deepseek_v4::{
        Chips,
        exact_43l::{
            C4Hidden, C4Streams, HashVocab, L43,
            types::{Exact43AttnWeights, Exact43CompWeights},
        },
    },
    ops::hyper::SiteWeightsFast,
};
use furiosa_opt_std::prelude::*;

use crate::pack::{
    HIDDEN, MmapCkpt, PAD_VOCAB, bytes_to_f32, bytes_to_u16, deinterleave_cols, deinterleave_rows,
    f32_to_bytes, hadamard_128, i32_to_bytes, pack_bf16_f32, pack_bf16_u16, pack_fp8_s, pack_fp8_w,
    par, raw, rrope_row, to_bf16, u16_to_bytes, upload_bytes_rep,
};

fn stack_par(layers: &[usize], f: impl Fn(usize) -> Vec<u8> + Sync) -> Vec<u8> {
    let items = par(layers.len(), |i| f(layers[i]));
    let total: usize = items.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for it in items {
        out.extend_from_slice(&it);
    }
    out
}

pub async fn load_embed_table(
    device: &mut Device,
    cp: &MmapCkpt,
) -> HbmTensor<bf16, Chips, m![HashVocab, C4Hidden]> {
    let emb = raw(cp, "embed.weight");
    let mut padded = vec![0u8; PAD_VOCAB * HIDDEN * 2];
    padded[..emb.len()].copy_from_slice(emb);
    upload_bytes_rep(device, &padded).await
}

pub async fn load_sites(
    device: &mut Device,
    cp: &MmapCkpt,
    site: &str,
    norm_name: &str,
) -> SiteWeightsFast<L43, C4Streams, C4Hidden, Chips> {
    let all: Vec<usize> = (0..43).collect();
    let hc_w = stack_par(&all, |l| {
        let fn_f32 = bytes_to_f32(raw(cp, &format!("layers.{l}.hc_{site}_fn")));
        let mut w = vec![0u16; 32 * 24 * 4 * 128];
        for blk in 0..32 {
            for g in 0..24 {
                for s in 0..4 {
                    for off in 0..128 {
                        let v = fn_f32[g * 16384 + s * 4096 + blk * 128 + off];
                        w[((blk * 24 + g) * 4 + s) * 128 + off] = to_bf16(v);
                    }
                }
            }
        }
        u16_to_bytes(&w)
    });
    let hc_scale = stack_par(&all, |l| {
        let sc = bytes_to_f32(raw(cp, &format!("layers.{l}.hc_{site}_scale")));
        let s24: Vec<f32> = (0..24).map(|i| sc[(i / 4).min(2)]).collect();
        f32_to_bytes(&s24)
    });
    let hc_base = stack_par(&all, |l| {
        raw(cp, &format!("layers.{l}.hc_{site}_base")).to_vec()
    });
    let norm = stack_par(&all, |l| {
        raw(cp, &format!("layers.{l}.{norm_name}")).to_vec()
    });
    SiteWeightsFast {
        hc_w: upload_bytes_rep(device, &hc_w).await,
        hc_scale: upload_bytes_rep(device, &hc_scale).await,
        hc_base: upload_bytes_rep(device, &hc_base).await,
        norm: upload_bytes_rep(device, &norm).await,
    }
}

pub async fn load_attn_43(device: &mut Device, cp: &MmapCkpt) -> Exact43AttnWeights {
    let all: Vec<usize> = (0..43).collect();
    let wq_a = stack_par(&all, |l| {
        pack_fp8_w(raw(cp, &format!("layers.{l}.attn.wq_a.weight")), 1024, 4096)
    });
    let wq_a_sc = stack_par(&all, |l| {
        pack_fp8_s(raw(cp, &format!("layers.{l}.attn.wq_a.scale")), 1024, 4096)
    });
    let q_norm = stack_par(&all, |l| {
        raw(cp, &format!("layers.{l}.attn.q_norm.weight")).to_vec()
    });
    let wkv = stack_par(&all, |l| {
        let di = deinterleave_rows(
            raw(cp, &format!("layers.{l}.attn.wkv.weight")),
            1,
            512,
            4096,
        );
        pack_fp8_w(&di, 512, 4096)
    });
    let wkv_sc = stack_par(&all, |l| {
        pack_fp8_s(raw(cp, &format!("layers.{l}.attn.wkv.scale")), 512, 4096)
    });
    let kv_norm = stack_par(&all, |l| {
        let r = bytes_to_u16(raw(cp, &format!("layers.{l}.attn.kv_norm.weight")));
        let p: Vec<u16> = (0..512).map(|c| r[rrope_row(512, c)]).collect();
        u16_to_bytes(&p)
    });
    let wq_b = stack_par(&all, |l| {
        let di = deinterleave_rows(
            raw(cp, &format!("layers.{l}.attn.wq_b.weight")),
            64,
            512,
            1024,
        );
        pack_fp8_w(&di, 32768, 1024)
    });
    let wq_b_sc = stack_par(&all, |l| {
        pack_fp8_s(raw(cp, &format!("layers.{l}.attn.wq_b.scale")), 32768, 1024)
    });
    let attn_sink = stack_par(&all, |l| {
        raw(cp, &format!("layers.{l}.attn.attn_sink")).to_vec()
    });
    let wo_a = stack_par(&all, |l| {
        let r = raw(cp, &format!("layers.{l}.attn.wo_a.weight"));
        let mut out = Vec::with_capacity(8 * 1024 * 4096);
        for g in 0..8 {
            let g_di = deinterleave_cols(&r[g * 1024 * 4096..(g + 1) * 1024 * 4096], 1024, 8, 512);
            out.extend_from_slice(&pack_fp8_w(&g_di, 1024, 4096));
        }
        out
    });
    let wo_a_sc = stack_par(&all, |l| {
        let s = raw(cp, &format!("layers.{l}.attn.wo_a.scale"));
        let mut out = Vec::with_capacity(8 * 8 * 32 * 8 * 4);
        for g in 0..8 {
            out.extend_from_slice(&pack_fp8_s(&s[g * 8 * 32..(g + 1) * 8 * 32], 1024, 4096));
        }
        out
    });
    let wo_b = stack_par(&all, |l| {
        pack_fp8_w(raw(cp, &format!("layers.{l}.attn.wo_b.weight")), 4096, 8192)
    });
    let wo_b_sc = stack_par(&all, |l| {
        pack_fp8_s(raw(cp, &format!("layers.{l}.attn.wo_b.scale")), 4096, 8192)
    });

    Exact43AttnWeights {
        wq_a: upload_bytes_rep(device, &wq_a).await,
        wq_a_sc: upload_bytes_rep(device, &wq_a_sc).await,
        q_norm: upload_bytes_rep(device, &q_norm).await,
        wkv: upload_bytes_rep(device, &wkv).await,
        wkv_sc: upload_bytes_rep(device, &wkv_sc).await,
        kv_norm: upload_bytes_rep(device, &kv_norm).await,
        wq_b: upload_bytes_rep(device, &wq_b).await,
        wq_b_sc: upload_bytes_rep(device, &wq_b_sc).await,
        attn_sink: upload_bytes_rep(device, &attn_sink).await,
        wo_a: upload_bytes_rep(device, &wo_a).await,
        wo_a_sc: upload_bytes_rep(device, &wo_a_sc).await,
        wo_b: upload_bytes_rep(device, &wo_b).await,
        wo_b_sc: upload_bytes_rep(device, &wo_b_sc).await,
    }
}

pub async fn load_comp_43(device: &mut Device, cp: &MmapCkpt) -> Exact43CompWeights {
    let c128_layers: Vec<usize> = (0..20).map(|p| 3 + p * 2).collect();
    let c4_layers: Vec<usize> = std::iter::once(2)
        .chain((0..20).map(|p| 4 + p * 2))
        .collect();

    let c128_wgate = stack_par(&c128_layers, |l| {
        pack_bf16_f32(
            &bytes_to_f32(raw(cp, &format!("layers.{l}.attn.compressor.wgate.weight"))),
            512,
            4096,
        )
    });
    let c128_wkv = stack_par(&c128_layers, |l| {
        pack_bf16_f32(
            &bytes_to_f32(raw(cp, &format!("layers.{l}.attn.compressor.wkv.weight"))),
            512,
            4096,
        )
    });
    let c128_norm = stack_par(&c128_layers, |l| {
        raw(cp, &format!("layers.{l}.attn.compressor.norm.weight")).to_vec()
    });

    let c4_wgate = stack_par(&c4_layers, |l| {
        pack_bf16_f32(
            &bytes_to_f32(raw(cp, &format!("layers.{l}.attn.compressor.wgate.weight"))),
            1024,
            4096,
        )
    });
    let c4_wkv = stack_par(&c4_layers, |l| {
        pack_bf16_f32(
            &bytes_to_f32(raw(cp, &format!("layers.{l}.attn.compressor.wkv.weight"))),
            1024,
            4096,
        )
    });
    let c4_norm = stack_par(&c4_layers, |l| {
        raw(cp, &format!("layers.{l}.attn.compressor.norm.weight")).to_vec()
    });
    let idx_wq_b = stack_par(&c4_layers, |l| {
        let di = deinterleave_rows(
            raw(cp, &format!("layers.{l}.attn.indexer.wq_b.weight")),
            64,
            128,
            1024,
        );
        pack_fp8_w(&di, 8192, 1024)
    });
    let idx_wq_b_sc = stack_par(&c4_layers, |l| {
        pack_fp8_s(
            raw(cp, &format!("layers.{l}.attn.indexer.wq_b.scale")),
            8192,
            1024,
        )
    });
    let idx_wp = stack_par(&c4_layers, |l| {
        pack_bf16_u16(
            &bytes_to_u16(raw(
                cp,
                &format!("layers.{l}.attn.indexer.weights_proj.weight"),
            )),
            64,
            4096,
        )
    });
    let cand_ranks: Vec<i32> = (0..24).map(|i| (23 - i) as i32).collect();

    Exact43CompWeights {
        c128_wgate: upload_bytes_rep(device, &c128_wgate).await,
        c128_wkv: upload_bytes_rep(device, &c128_wkv).await,
        c128_norm: upload_bytes_rep(device, &c128_norm).await,
        c4_wgate: upload_bytes_rep(device, &c4_wgate).await,
        c4_wkv: upload_bytes_rep(device, &c4_wkv).await,
        c4_norm: upload_bytes_rep(device, &c4_norm).await,
        idx_wq_b: upload_bytes_rep(device, &idx_wq_b).await,
        idx_wq_b_sc: upload_bytes_rep(device, &idx_wq_b_sc).await,
        idx_wp: upload_bytes_rep(device, &idx_wp).await,
        hadamard_128: upload_bytes_rep(device, &hadamard_128()).await,
        cand_ranks: upload_bytes_rep(device, &i32_to_bytes(&cand_ranks)).await,
    }
}
