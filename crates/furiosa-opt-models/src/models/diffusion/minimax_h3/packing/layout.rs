//! Canonical H3 media packing and unpacking between contiguous modality tensors and chip parts.

use super::{AUDIO_TOKENS, Modality, PARTS, Packing, VIDEO_TOKENS, multiply};
use crate::Error;
use furiosa_opt_std::prelude::AxisName;

impl Packing {
    /// Validate canonical position triples. Every coordinate must be finite.
    pub(in super::super) fn check_positions(&self, source: &[[f64; 3]]) -> Result<(), Error> {
        if source.len() != self.key_count() {
            return Err(Error::invalid(format!(
                "position triples must have {} rows, found {}",
                self.key_count(),
                source.len()
            )));
        }
        if source.iter().flatten().any(|value| !value.is_finite()) {
            return Err(Error::invalid("position triples must be finite"));
        }
        Ok(())
    }

    /// Split unpacked FP32 `[count, width]` media rows into `[4, R, width]` chip parts, clearing all
    /// padding and tail rows.
    pub(in super::super) fn split_into<R: AxisName>(
        &self,
        source: &[f32],
        modality: Modality,
        width: usize,
        parts: &mut [f32],
    ) -> Result<(), Error> {
        let (count, start) = self.media_geometry::<R>(modality)?;
        let expected_source = Self::elements(count, width)?;
        if source.len() != expected_source {
            return Err(Error::invalid(format!(
                "media input: expected {expected_source} FP32 elements, found {}",
                source.len()
            )));
        }
        let expected_parts = Self::elements(multiply(PARTS, R::SIZE, "chip media rows")?, width)?;
        if parts.len() != expected_parts {
            return Err(Error::invalid(
                "split destination must fill all chip media allocations",
            ));
        }
        parts.fill(0.0);
        for index in 0..count {
            let token = self
                .locate(modality, index)
                .expect("canonical modality index is valid");
            let from = index * width;
            let to = (token.part() * R::SIZE + token.local_row() - start) * width;
            parts[to..to + width].copy_from_slice(&source[from..from + width]);
        }
        Ok(())
    }

    /// Gather downloaded FP32 `[4, R, width]` chip velocities into unpacked canonical `[count, width]`.
    pub(in super::super) fn gather<R: AxisName>(
        &self,
        parts: &[f32],
        modality: Modality,
        width: usize,
    ) -> Result<Vec<f32>, Error> {
        let (count, start) = self.media_geometry::<R>(modality)?;
        let expected_parts = Self::elements(multiply(PARTS, R::SIZE, "chip media rows")?, width)?;
        if parts.len() != expected_parts {
            return Err(Error::invalid(format!(
                "chip media: expected {expected_parts} FP32 elements, found {}",
                parts.len()
            )));
        }
        let mut gathered = vec![0.0; Self::elements(count, width)?];
        for index in 0..count {
            let token = self
                .locate(modality, index)
                .expect("canonical modality index is valid");
            let from = (token.part() * R::SIZE + token.local_row() - start) * width;
            let to = index * width;
            gathered[to..to + width].copy_from_slice(&parts[from..from + width]);
        }
        Ok(gathered)
    }

    fn media_geometry<R: AxisName>(&self, modality: Modality) -> Result<(usize, usize), Error> {
        let count = match modality {
            Modality::Audio => AUDIO_TOKENS,
            Modality::Video => VIDEO_TOKENS,
            Modality::Text => {
                return Err(Error::invalid(
                    "FP32 media conversion requires Audio or Video",
                ));
            }
        };
        let rows = self
            .part(0)
            .expect("a checked packing has four parts")
            .span(modality)
            .rows();
        if R::SIZE < rows.len() {
            return Err(Error::invalid(format!(
                "{modality:?} allocation: {} rows cannot hold the {}-row logical span",
                R::SIZE,
                rows.len()
            )));
        }
        Ok((count, rows.start))
    }

    fn elements(rows: usize, width: usize) -> Result<usize, Error> {
        if width == 0 {
            return Err(Error::invalid("media width must be positive"));
        }
        multiply(rows, width, "media elements")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::diffusion::minimax_h3::packing::Capacity;
    use furiosa_opt_kernels::tensor::live::Rows;

    /// Splitting media into chip parts and gathering them back preserves every value.
    #[test]
    fn round_trips_unpacked_media() {
        let packing = Capacity::default().pack(5).unwrap();
        let width = 2;
        let audio: Vec<f32> = (0..AUDIO_TOKENS * width).map(|v| v as f32 + 1.0).collect();
        let mut parts = vec![99.0_f32; PARTS * 128 * width];
        packing
            .split_into::<Rows<128>>(&audio, Modality::Audio, width, &mut parts)
            .unwrap();
        let gathered = packing
            .gather::<Rows<128>>(&parts, Modality::Audio, width)
            .unwrap();
        assert_eq!(gathered, audio);
    }

    /// Positions of another count or not finite are refused.
    #[test]
    fn validates_canonical_positions() {
        let packing = Capacity::default().pack(2).unwrap();
        let valid = vec![[1.0, 2.0, 3.0]; packing.key_count()];
        packing.check_positions(&valid).unwrap();
        assert!(matches!(
            packing.check_positions(&valid[..valid.len() - 1]),
            Err(Error::InvalidInput(_))
        ));
        let mut nan = valid;
        nan[0][1] = f64::NAN;
        assert!(matches!(
            packing.check_positions(&nan),
            Err(Error::InvalidInput(_))
        ));
    }
}
