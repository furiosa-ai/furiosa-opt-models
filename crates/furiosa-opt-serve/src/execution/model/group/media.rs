use crate::{
    ServeError, execution::model::media_encoding::EncodedPromptMediaRows,
    preprocessing::PreparedMediaSegment,
};

use super::instance::DecoderGroupInstance;

impl DecoderGroupInstance {
    /// Reject decoder feature overrides; standalone Gemma4 encoding has its own executor.
    pub async fn encode_prepared_media_segment_rows_with_check<F>(
        &mut self,
        segment: &PreparedMediaSegment,
        check: F,
    ) -> Result<EncodedPromptMediaRows, ServeError>
    where
        F: FnMut() -> Result<(), ServeError>,
    {
        let _ = (segment, check);
        Err(ServeError::Unsupported(
            "decoder media-feature overrides are unsupported".into(),
        ))
    }
}
