//! Canonical H3 media packing and unpacking between contiguous modality tensors and chip parts.

use crate::Error;
use furiosa_opt_kernels::models::diffusion::minimax_h3::host::filled;
use furiosa_opt_kernels::models::diffusion::minimax_h3::packing::{
    AUDIO_TOKENS, Modality, PARTS, Packing, VIDEO_TOKENS,
};
use furiosa_opt_std::prelude::AxisName;

/// Validate canonical position triples for `packing`. Every coordinate must be finite.
pub(super) fn positions(packing: Packing, source: &[[f64; 3]]) -> Result<Vec<[f64; 3]>, Error> {
    if source.len() != packing.key_count() {
        return Err(invalid(format!(
            "position triples must have {} rows, found {}",
            packing.key_count(),
            source.len()
        )));
    }
    if source.iter().flatten().any(|value| !value.is_finite()) {
        return Err(invalid("position triples must be finite"));
    }
    let mut out = filled(packing.key_count(), [0.0; 3])?;
    out.copy_from_slice(source);
    Ok(out)
}

/// Split unpacked FP32 `[count, width]` media rows into `[4, R, width]` chip parts, clearing all
/// padding and tail rows.
pub(super) fn split_into<R: AxisName>(
    packing: Packing,
    source: &[f32],
    modality: Modality,
    width: usize,
    parts: &mut [f32],
) -> Result<(), Error> {
    let (count, start) = media_geometry::<R>(packing, modality)?;
    let expected_source = elements(count, width)?;
    if source.len() != expected_source {
        return Err(invalid(format!(
            "media input: expected {expected_source} FP32 elements, found {}",
            source.len()
        )));
    }
    let expected_parts = media_elements::<R>(width)?;
    if parts.len() != expected_parts {
        return Err(invalid(
            "split destination must fill all chip media allocations",
        ));
    }
    parts.fill(0.0);
    for index in 0..count {
        let token = packing
            .locate(modality, index)
            .expect("canonical modality index is valid");
        let from = index * width;
        let to = (token.part() * R::SIZE + token.local_row() - start) * width;
        parts[to..to + width].copy_from_slice(&source[from..from + width]);
    }
    Ok(())
}

/// Gather downloaded FP32 `[4, R, width]` chip velocities into unpacked canonical `[count, width]`.
pub(super) fn gather<R: AxisName>(
    packing: Packing,
    parts: &[f32],
    modality: Modality,
    width: usize,
) -> Result<Vec<f32>, Error> {
    let (count, start) = media_geometry::<R>(packing, modality)?;
    let expected_parts = media_elements::<R>(width)?;
    if parts.len() != expected_parts {
        return Err(invalid(format!(
            "chip media: expected {expected_parts} FP32 elements, found {}",
            parts.len()
        )));
    }
    let mut gathered = filled(elements(count, width)?, 0.0)?;
    for index in 0..count {
        let token = packing
            .locate(modality, index)
            .expect("canonical modality index is valid");
        let from = (token.part() * R::SIZE + token.local_row() - start) * width;
        let to = index * width;
        gathered[to..to + width].copy_from_slice(&parts[from..from + width]);
    }
    Ok(gathered)
}

fn media_geometry<R: AxisName>(
    packing: Packing,
    modality: Modality,
) -> Result<(usize, usize), Error> {
    let count = match modality {
        Modality::Audio => AUDIO_TOKENS,
        Modality::Video => VIDEO_TOKENS,
        Modality::Text => return Err(invalid("FP32 media conversion requires Audio or Video")),
    };
    let rows = packing
        .part(0)
        .expect("a checked packing has four parts")
        .span(modality)
        .rows();
    if R::SIZE < rows.len() {
        return Err(invalid(format!(
            "{modality:?} allocation: {} rows cannot hold the {}-row logical span",
            R::SIZE,
            rows.len()
        )));
    }
    Ok((count, rows.start))
}

fn media_elements<R: AxisName>(width: usize) -> Result<usize, Error> {
    let rows = PARTS
        .checked_mul(R::SIZE)
        .ok_or_else(|| invalid("chip media row count overflows usize"))?;
    elements(rows, width)
}

fn elements(rows: usize, width: usize) -> Result<usize, Error> {
    if width == 0 {
        return Err(invalid("media width must be positive"));
    }
    rows.checked_mul(width)
        .ok_or_else(|| invalid("media element count overflows usize"))
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidInput(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_kernels::models::diffusion::minimax_h3::packing::Capacity;
    use furiosa_opt_kernels::tensor::live::Rows;

    /// Splitting unpacked media into chip parts and gathering them back preserves every value.
    #[test]
    fn round_trips_unpacked_media() {
        let packing = Capacity::default().pack(5).unwrap();
        let width = 2;
        let audio: Vec<f32> = (0..AUDIO_TOKENS * width).map(|v| v as f32 + 1.0).collect();
        let mut parts = vec![99.0_f32; PARTS * 128 * width];
        split_into::<Rows<128>>(packing, &audio, Modality::Audio, width, &mut parts).unwrap();
        let gathered = gather::<Rows<128>>(packing, &parts, Modality::Audio, width).unwrap();
        assert_eq!(gathered, audio);
    }

    /// Non-finite or wrong-length position arrays are refused as invalid input.
    #[test]
    fn validates_canonical_positions() {
        let packing = Capacity::default().pack(2).unwrap();
        let valid = vec![[1.0, 2.0, 3.0]; packing.key_count()];
        assert_eq!(positions(packing, &valid).unwrap(), valid);
        assert!(matches!(
            positions(packing, &valid[..valid.len() - 1]),
            Err(Error::InvalidInput(_))
        ));
        let mut nan = valid;
        nan[0][1] = f64::NAN;
        assert!(matches!(
            positions(packing, &nan),
            Err(Error::InvalidInput(_))
        ));
    }
}
