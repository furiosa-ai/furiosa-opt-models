//! Decode encoded image files into raw RGB pixels under the request pixel limit.

use std::io::Cursor;

use crate::{EngineError, MediaInput};
use image::ImageReader;

pub(crate) fn decode_image(
    input: &MediaInput,
    max_pixels: usize,
) -> Result<image::RgbImage, EngineError> {
    if !input.mime_type.starts_with("image/") {
        return Err(EngineError::InvalidRequest(format!(
            "image item has non-image MIME type {:?}",
            input.mime_type
        )));
    }
    let dimensions = ImageReader::new(Cursor::new(&input.bytes))
        .with_guessed_format()
        .map_err(|error| EngineError::InvalidRequest(format!("invalid image header: {error}")))?
        .into_dimensions()
        .map_err(|error| {
            EngineError::InvalidRequest(format!("invalid image dimensions: {error}"))
        })?;
    let pixels = (dimensions.0 as usize)
        .checked_mul(dimensions.1 as usize)
        .ok_or_else(|| EngineError::InvalidRequest("image pixel count overflows".into()))?;
    if pixels == 0 || pixels > max_pixels {
        return Err(EngineError::InvalidRequest(format!(
            "decoded image has {pixels} pixels; configured limit is {max_pixels}"
        )));
    }
    image::load_from_memory(&input.bytes)
        .map_err(|error| EngineError::InvalidRequest(format!("cannot decode image: {error}")))
        .map(image::DynamicImage::into_rgb8)
}
