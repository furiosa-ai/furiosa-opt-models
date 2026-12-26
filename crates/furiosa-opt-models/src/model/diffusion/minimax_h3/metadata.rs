//! Validate framework denoising metadata and normalize it to the engine's input contract.

use crate::Error;
use std::{
    collections::HashSet,
    io::{self, ErrorKind},
};

/// Framework-independent metadata needed to form one H3 denoising request.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameworkMetadata {
    pub sequence: usize,
    pub text_rows: Vec<usize>,
    pub audio_rows: Vec<usize>,
    pub video_rows: Vec<usize>,
    pub selected_video: Vec<usize>,
    pub bounds: Vec<usize>,
    pub max_seqlen_q: usize,
    pub requests: usize,
    pub refiner_bounds: Vec<usize>,
    pub refiner_max_seqlen_q: usize,
    pub unique_timesteps: Vec<f32>,
    pub inverse_indices: Vec<usize>,
    pub token_tags: Vec<i64>,
    pub video_update_mask: Vec<bool>,
    pub audio_update_mask: Option<Vec<bool>>,
    pub skip_mask_out_condition: bool,
    pub video_layout: Option<VideoLayout>,
    pub has_rope_table: bool,
}

/// The framework's optional compact video layout after extracting its Python container fields.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoLayout {
    pub grid: Vec<usize>,
    pub start: usize,
    pub spans: usize,
}

/// Metadata checked and reduced to the fields consumed by the H3 engine input.
#[derive(Clone, Debug, PartialEq)]
pub struct NormalizedMetadata {
    pub text_rows: Vec<usize>,
    pub audio_rows: Vec<usize>,
    pub video_rows: Vec<usize>,
    pub selected_video: Vec<usize>,
    pub bounds: Vec<usize>,
    pub times: [f32; 2],
    pub video_mask: Vec<bool>,
    pub audio_mask: Vec<bool>,
}

impl FrameworkMetadata {
    /// Validate the single-request FL2VA contract and derive effective times and output masks.
    pub fn normalize(self) -> Result<NormalizedMetadata, Error> {
        if self.requests != 1 {
            return Err(invalid("transformer accepts one request per call"));
        }
        if self.video_rows.is_empty() || self.audio_rows.is_empty() {
            return Err(invalid("video and audio row lists must be nonempty"));
        }
        let live_rows = self.text_rows.len() + self.audio_rows.len() + self.video_rows.len();
        if live_rows > self.sequence {
            return Err(invalid(format!(
                "packed bounds: live rows {live_rows} exceed upstream sequence {}",
                self.sequence
            )));
        }
        let expected_bounds = [0, live_rows, self.sequence];
        if self.bounds != expected_bounds {
            return Err(invalid(format!(
                "packed bounds: actual {:?}, expected {:?} for one request",
                self.bounds, expected_bounds
            )));
        }
        if self.max_seqlen_q != live_rows {
            return Err(invalid("packed max_seqlen_q must equal the live row count"));
        }
        let text = self.text_rows.len();
        if self.refiner_bounds != [0, text, text] || self.refiner_max_seqlen_q != text {
            return Err(invalid("refiner bounds must describe the single prompt"));
        }
        if self.inverse_indices.len() != self.sequence || self.token_tags.len() != self.sequence {
            return Err(invalid("inverse_indices and token_tags must cover S rows"));
        }
        if self.unique_timesteps.iter().any(|time| !time.is_finite())
            || self
                .inverse_indices
                .iter()
                .any(|&index| index >= self.unique_timesteps.len())
        {
            return Err(invalid(
                "inverse_indices must select finite unique_timesteps",
            ));
        }
        if self
            .text_rows
            .iter()
            .chain(&self.audio_rows)
            .chain(&self.video_rows)
            .any(|&row| row >= self.sequence)
        {
            return Err(invalid(
                "modality position_ids must index the upstream sequence",
            ));
        }
        let video_rows = self.video_rows.iter().copied().collect::<HashSet<_>>();
        if self
            .selected_video
            .iter()
            .any(|row| !video_rows.contains(row))
        {
            return Err(invalid("selected video output must index valid video rows"));
        }
        if self.has_rope_table {
            return Err(invalid(
                "prepared rope_table is unsupported; supply img_position_ids",
            ));
        }

        let video_start = self.video_rows[0];
        let video_time = self.unique_timesteps[self.inverse_indices[video_start]];
        let audio_time = self.unique_timesteps[self.inverse_indices[self.audio_rows[0]]];
        for (rows, time, tag) in [
            (&self.video_rows, video_time, 0_i64),
            (&self.audio_rows, audio_time, 2_i64),
        ] {
            if rows.iter().any(|&row| {
                self.token_tags[row] != tag
                    || self.unique_timesteps[self.inverse_indices[row]] != time
            }) {
                return Err(invalid(
                    "compiled transformer requires video/audio tags 0/2, encoder text tags 0 or 1, and one timestep per media modality",
                ));
            }
        }
        if self
            .text_rows
            .iter()
            .any(|&row| !matches!(self.token_tags[row], 0 | 1))
        {
            return Err(invalid(
                "compiled transformer requires video/audio tags 0/2, encoder text tags 0 or 1, and one timestep per media modality",
            ));
        }
        if let Some(layout) = self.video_layout {
            if layout.spans > 1 {
                return Err(invalid("reference video spans are unsupported"));
            }
            if layout.grid != [37, 24, 42] || layout.start != video_start {
                return Err(invalid(
                    "video layout must describe 1344x768, 124 frames with no reference spans",
                ));
            }
        }
        if self.video_update_mask.len() != self.selected_video.len() {
            return Err(invalid("update mask must cover selected rows"));
        }
        let audio_mask = match self.audio_update_mask {
            Some(mask) if mask.len() != self.audio_rows.len() => {
                return Err(invalid("update mask must cover selected rows"));
            }
            Some(mask) => mask,
            None => vec![true; self.audio_rows.len()],
        };

        Ok(NormalizedMetadata {
            text_rows: self.text_rows,
            audio_rows: self.audio_rows,
            video_rows: self.video_rows,
            selected_video: self.selected_video,
            bounds: self.bounds,
            times: [video_time, audio_time],
            video_mask: if self.skip_mask_out_condition {
                vec![true; self.video_update_mask.len()]
            } else {
                self.video_update_mask
            },
            audio_mask: if self.skip_mask_out_condition {
                vec![true; audio_mask.len()]
            } else {
                audio_mask
            },
        })
    }
}

fn invalid(message: impl Into<String>) -> Error {
    io::Error::new(ErrorKind::InvalidInput, message.into()).into()
}

#[cfg(test)]
mod tests {
    use super::FrameworkMetadata;
    use crate::Error;
    use std::io::ErrorKind;

    #[test]
    fn validates_bounds_and_selected_video_rows() {
        let metadata = |selected_video: Vec<usize>| FrameworkMetadata {
            sequence: 4,
            text_rows: vec![0],
            audio_rows: vec![1],
            video_rows: vec![2, 3],
            video_update_mask: vec![true; selected_video.len()],
            selected_video,
            bounds: vec![0, 4, 4],
            max_seqlen_q: 4,
            requests: 1,
            refiner_bounds: vec![0, 1, 1],
            refiner_max_seqlen_q: 1,
            unique_timesteps: vec![0.25, 0.75],
            inverse_indices: vec![0, 1, 0, 0],
            token_tags: vec![1, 2, 0, 0],
            audio_update_mask: None,
            skip_mask_out_condition: false,
            video_layout: None,
            has_rope_table: false,
        };
        let refusal = |metadata: FrameworkMetadata| match metadata.normalize() {
            Err(Error::Io(error)) => (error.kind(), error.to_string()),
            other => panic!("{other:?} is not refused input"),
        };
        let mut invalid_bounds = metadata(vec![2]);
        invalid_bounds.bounds = vec![0, 3, 4];
        assert_eq!(
            refusal(invalid_bounds),
            (
                ErrorKind::InvalidInput,
                "packed bounds: actual [0, 3, 4], expected [0, 4, 4] for one request".into()
            )
        );
        let mut descending = metadata(vec![0]);
        descending.sequence = 2;
        descending.video_rows = vec![0];
        descending.bounds = vec![0, 3, 2];
        descending.max_seqlen_q = 3;
        descending.inverse_indices = vec![0, 1];
        descending.token_tags = vec![0, 2];
        assert_eq!(
            refusal(descending),
            (
                ErrorKind::InvalidInput,
                "packed bounds: live rows 3 exceed upstream sequence 2".into()
            )
        );
        // Reject a row outside S and a valid sequence row belonging to another modality.
        for selected in [vec![4], vec![0]] {
            assert_eq!(
                refusal(metadata(selected)),
                (
                    ErrorKind::InvalidInput,
                    "selected video output must index valid video rows".into()
                )
            );
        }
        // Layout permits arbitrary selection order and repeated video rows.
        let selected = vec![3, 2, 3];
        let normalized = metadata(selected.clone()).normalize().unwrap();
        assert_eq!(normalized.selected_video, selected);
        assert_eq!(normalized.video_mask, [true, true, true]);
    }
}
