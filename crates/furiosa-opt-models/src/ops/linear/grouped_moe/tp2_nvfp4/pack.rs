//! Host-side NVFP4 weight repacking and snake slot mapping for `TP2 E4` experts.

const DOWN_PRESCALE: f32 = (1u32 << 12) as f32;

/// Scales an `f8e4m3` code by `2^-3` when representable without rounding.
pub fn fold_eighth_e4m3(code: u8) -> Option<u8> {
    let (sign, exp, man) = (code & 0x80, (code >> 3) & 15, code & 7);
    match exp {
        15 if man == 7 => None,
        4.. => Some(sign | ((exp - 3) << 3) | man),
        0 => (man == 0).then_some(code),
        _ => {
            let (sig, shift) = (8 | man, 4 - exp);
            (sig & ((1 << shift) - 1) == 0).then_some(sign | (sig >> shift))
        }
    }
}

/// Packs one expert's `w1`/`w3`/`w2` NVFP4 shard (`half ∈ {0, 1}` -> `Inter_local = 1,024`)
/// into `128 * 55 * 1024` bytes (`[Fw / 32 % 2, Kh, Q55, B1]`) with `swiglu_limit` constants.
#[allow(clippy::too_many_arguments)]
pub fn pack_tp2_expert(
    dst: &mut [i8],
    gate_codes: &[u8],
    up_codes: &[u8],
    down_codes: &[u8],
    gate_scales: &[u8],
    up_scales: &[u8],
    down_scales: &[u8],
    (gate_s2, up_s2, down_s2): (f32, f32, f32),
    swiglu_limit: f32,
    half: usize,
    shift_down: bool,
) -> Result<(), String> {
    const SLICES: usize = 128;
    const FEATURES: usize = 1024;
    const RECORD: usize = 55 * 1024;
    if dst.len() != SLICES * RECORD || half >= 2 {
        return Err(format!(
            "invalid dst len {} (expected {}) or half {half}",
            dst.len(),
            SLICES * RECORD
        ));
    }
    let mut tail = [0u8; 1024];
    tail[0..4].copy_from_slice(&gate_s2.to_le_bytes());
    tail[4..8].copy_from_slice(&up_s2.to_le_bytes());
    let rows = [
        [swiglu_limit / gate_s2, swiglu_limit / up_s2],
        [down_s2 * up_s2 * DOWN_PRESCALE, 0.0],
        [gate_s2, 0.0],
        [-f32::MAX, -swiglu_limit / up_s2],
    ];
    for (r, vals) in rows.iter().enumerate() {
        for (l, v) in vals.iter().enumerate() {
            let at = 32 + 32 * r + 4 * l;
            tail[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    let copy_proj =
        |buf: &mut [u8], gate: &[u8], up: &[u8], down: &[u8], width: usize, k: usize| {
            let (gate_rows, rest) = buf.split_at_mut(FEATURES * width);
            let (up_rows, down_rows) = rest.split_at_mut(FEATURES * width);
            let (h, j) = (k / 64, k % 64);
            for run in 0..FEATURES / 2 {
                let feature = 64 * (run / 32) + 32 * h + (run % 32);
                let offset = ((half * FEATURES + feature) * SLICES + 2 * j) * width;
                let to = run * 2 * width..(run + 1) * 2 * width;
                gate_rows[to.clone()].copy_from_slice(&gate[offset..offset + 2 * width]);
                up_rows[to].copy_from_slice(&up[offset..offset + 2 * width]);
            }
            let quarter = 2 * half + (k % 16) / 8;
            for output in 0..512 {
                let from = (((k / 16 * 512 + output) * 4 + quarter) * 16 + 2 * (k % 8)) * width;
                down_rows[output * 2 * width..(output + 1) * 2 * width]
                    .copy_from_slice(&down[from..from + 2 * width]);
            }
        };

    let dst_u8: &mut [u8] =
        unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), dst.len()) };
    for (k, rec) in dst_u8.chunks_exact_mut(RECORD).enumerate() {
        let (codes, rest) = rec.split_at_mut(3 * FEATURES * 16);
        let (blocks, hdr) = rest.split_at_mut(3 * FEATURES * 2);
        copy_proj(codes, gate_codes, up_codes, down_codes, 16, k);
        copy_proj(blocks, gate_scales, up_scales, down_scales, 2, k);
        let fold_projs = if shift_down { 2 } else { 3 };
        for sc in &mut blocks[..fold_projs * FEATURES * 2] {
            *sc = fold_eighth_e4m3(*sc)
                .ok_or_else(|| format!("block scale {sc:#04x} * 2^-3 is not representable"))?;
        }
        hdr.copy_from_slice(&tail);
    }
    Ok(())
}

/// Applies snake cluster pairing (`s ^ ((s & 4) >> 1)`) so odd `E4` groups swap Cluster 0 <-> Cluster 1.
#[inline]
pub const fn snake_e4_slot(linear_slot: usize) -> usize {
    linear_slot ^ ((linear_slot & 4) >> 1)
}
