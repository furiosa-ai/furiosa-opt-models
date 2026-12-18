use crate::{
    ServeError,
    media::{
        encoding::{EncodedPromptMediaRows, encode_prepared_media_segment_rows_with_check},
        processor::PreparedMediaSegment,
    },
};

use super::instance::DecoderGroupInstance;

impl DecoderGroupInstance {
    /// Encode one prepared segment while checking cancellation or deadline between encoder chunks.
    pub async fn encode_prepared_media_segment_rows_with_check<F>(
        &mut self,
        segment: &PreparedMediaSegment,
        check: F,
    ) -> Result<EncodedPromptMediaRows, ServeError>
    where
        F: FnMut() -> Result<(), ServeError>,
    {
        let stage = self.stages.first_mut().ok_or_else(|| {
            ServeError::Internal("decoder group has no first pipeline stage".into())
        })?;
        let encoder = stage.media_encoder.as_deref().ok_or_else(|| {
            ServeError::Unsupported("decoder group has no co-loaded media encoder".into())
        })?;
        encode_prepared_media_segment_rows_with_check(&mut stage.device, encoder, segment, check)
            .await
    }
}
