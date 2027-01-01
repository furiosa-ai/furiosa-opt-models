//! Decode and resize checkpoint-native image inputs.

use std::{io::Cursor, time::Duration};

use image::ImageReader;

use super::{Gemma4MediaProfile, MediaInput, ProcessedMedia, ServeError};

// Keep Pillow's 8-bit fixed-point coefficient precision for each separable pass.
const RESAMPLE_COEFFICIENT_BITS: u32 = 22;
// Bound cached coefficients to 1 MiB; oversized axes generate one kernel at a time.
const MAX_CACHED_RESAMPLE_COEFFICIENTS: usize = 262_144;

struct ResampleKernel {
    first: usize,
    weights: Vec<i32>,
}

pub(super) fn process_image(
    input: &MediaInput,
    profile: Gemma4MediaProfile,
    max_tokens: usize,
    max_pixels: usize,
    timestamp: Option<Duration>,
) -> Result<ProcessedMedia, ServeError> {
    if !input.mime_type.starts_with("image/") {
        return Err(ServeError::InvalidRequest(format!(
            "image item has non-image MIME type {:?}",
            input.mime_type
        )));
    }
    let dimensions = ImageReader::new(Cursor::new(&input.bytes))
        .with_guessed_format()
        .map_err(|error| ServeError::InvalidRequest(format!("invalid image header: {error}")))?
        .into_dimensions()
        .map_err(|error| {
            ServeError::InvalidRequest(format!("invalid image dimensions: {error}"))
        })?;
    let (width, height) = dimensions;
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| ServeError::InvalidRequest("image pixel count overflows".into()))?;
    if pixels == 0 || pixels > max_pixels {
        return Err(ServeError::InvalidRequest(format!(
            "decoded image has {pixels} pixels; configured limit is {max_pixels}"
        )));
    }
    let image = image::load_from_memory(&input.bytes)
        .map_err(|error| ServeError::InvalidRequest(format!("cannot decode image: {error}")))?
        .into_rgb8();
    process_image_rgb(image, profile, max_tokens, max_pixels, timestamp)
}

pub(super) fn process_image_rgb(
    image: image::RgbImage,
    profile: Gemma4MediaProfile,
    max_tokens: usize,
    max_pixels: usize,
    timestamp: Option<Duration>,
) -> Result<ProcessedMedia, ServeError> {
    let (width, height) = image.dimensions();
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| ServeError::InvalidRequest("image pixel count overflows".into()))?;
    if pixels == 0 || pixels > max_pixels {
        return Err(ServeError::InvalidRequest(format!(
            "decoded image has {pixels} pixels; configured limit is {max_pixels}"
        )));
    }
    let (target_height, target_width) = aspect_ratio_size(
        height as usize,
        width as usize,
        profile.patch_size,
        max_tokens,
        profile.pooling_kernel,
    )?;
    let resized = if target_width == width as usize && target_height == height as usize {
        image
    } else {
        let target_width = u32::try_from(target_width)
            .map_err(|_| ServeError::InvalidRequest("resized image width overflows".into()))?;
        let target_height = u32::try_from(target_height)
            .map_err(|_| ServeError::InvalidRequest("resized image height overflows".into()))?;
        resize_gemma4_rgb_bicubic(&image, target_width, target_height)
    };
    let cell = profile
        .patch_size
        .checked_mul(profile.pooling_kernel)
        .ok_or_else(|| ServeError::Config("media patch geometry overflows".into()))?;
    let rows = target_height / cell;
    let columns = target_width / cell;
    let patch_values = cell
        .checked_mul(cell)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| ServeError::Config("media patch width overflows".into()))?;
    let count = rows
        .checked_mul(columns)
        .ok_or_else(|| ServeError::InvalidRequest("image patch count overflows".into()))?;
    if count == 0 || count > max_tokens {
        return Err(ServeError::InvalidRequest(format!(
            "processed image has {count} patches; profile limit is {max_tokens}"
        )));
    }
    let mut values = Vec::with_capacity(count * patch_values);
    let mut positions = Vec::with_capacity(count);
    for y in 0..rows {
        for x in 0..columns {
            positions.push([
                i32::try_from(x)
                    .map_err(|_| ServeError::InvalidRequest("image x position overflows".into()))?,
                i32::try_from(y)
                    .map_err(|_| ServeError::InvalidRequest("image y position overflows".into()))?,
            ]);
            for patch_y in 0..cell {
                for patch_x in 0..cell {
                    let pixel = resized.get_pixel(
                        u32::try_from(x * cell + patch_x).expect("bounded by decoded width"),
                        u32::try_from(y * cell + patch_y).expect("bounded by decoded height"),
                    );
                    values.extend(
                        pixel
                            .0
                            .into_iter()
                            .map(|channel| f32::from(channel) / 255.0),
                    );
                }
            }
        }
    }
    let shape = [positions.len(), patch_values];
    Ok(ProcessedMedia::Image {
        values,
        shape,
        positions,
        timestamp,
    })
}

pub(crate) fn resize_gemma4_rgb_bicubic(
    image: &image::RgbImage,
    width: u32,
    height: u32,
) -> image::RgbImage {
    let (source_width, source_height) = image.dimensions();
    if width == source_width && height == source_height {
        return image.clone();
    }

    let source_height_delta = i64::from(source_height) - i64::from(height);
    let source_width_delta = i64::from(source_width) - i64::from(width);
    let horizontal_first =
        !(source_height_delta > 0 && source_height_delta > 2 * source_width_delta);
    if horizontal_first {
        let image = if width == source_width {
            image.clone()
        } else {
            resample_rgb_axis(image, width, true)
        };
        if height == source_height {
            image
        } else {
            resample_rgb_axis(&image, height, false)
        }
    } else {
        let image = if height == source_height {
            image.clone()
        } else {
            resample_rgb_axis(image, height, false)
        };
        if width == source_width {
            image
        } else {
            resample_rgb_axis(&image, width, true)
        }
    }
}

fn resample_rgb_axis(
    image: &image::RgbImage,
    output_size: u32,
    horizontal: bool,
) -> image::RgbImage {
    let (input_width, input_height) = image.dimensions();
    let input_size = (if horizontal {
        input_width
    } else {
        input_height
    }) as usize;
    let output_size = output_size as usize;
    let output_width = if horizontal {
        output_size as u32
    } else {
        input_width
    };
    let output_height = if horizontal {
        input_height
    } else {
        output_size as u32
    };
    if input_size == output_size {
        return image.clone();
    }

    let kernels = cached_resample_kernels(input_size, output_size);
    let mut output = image::RgbImage::new(output_width, output_height);
    let source = image.as_raw();
    let destination = output.as_mut();
    let input_width = input_width as usize;
    let output_width = output_width as usize;

    match (horizontal, kernels) {
        (true, Some(kernels)) => {
            for y in 0..input_height as usize {
                let source_base = y * input_width * 3;
                for (x, kernel) in kernels.iter().enumerate() {
                    let destination_base = (y * output_width + x) * 3;
                    convolve_rgb_pixel(
                        source,
                        destination,
                        source_base,
                        3,
                        destination_base,
                        kernel,
                    );
                }
            }
        }
        (true, None) => {
            for x in 0..output_size {
                let kernel = bicubic_resample_kernel(input_size, output_size, x);
                for y in 0..input_height as usize {
                    let source_base = y * input_width * 3;
                    let destination_base = (y * output_width + x) * 3;
                    convolve_rgb_pixel(
                        source,
                        destination,
                        source_base,
                        3,
                        destination_base,
                        &kernel,
                    );
                }
            }
        }
        (false, kernels) => {
            for y in 0..output_size {
                let generated_kernel;
                let kernel = if let Some(kernels) = kernels.as_ref() {
                    &kernels[y]
                } else {
                    generated_kernel = bicubic_resample_kernel(input_size, output_size, y);
                    &generated_kernel
                };
                for x in 0..input_width {
                    let destination_base = (y * output_width + x) * 3;
                    convolve_rgb_pixel(
                        source,
                        destination,
                        x * 3,
                        input_width * 3,
                        destination_base,
                        kernel,
                    );
                }
            }
        }
    }
    output
}

fn cached_resample_kernels(input_size: usize, output_size: usize) -> Option<Vec<ResampleKernel>> {
    let mut kernels = Vec::with_capacity(output_size);
    let mut coefficient_count = 0usize;
    for output in 0..output_size {
        let kernel = bicubic_resample_kernel(input_size, output_size, output);
        coefficient_count = coefficient_count.checked_add(kernel.weights.len())?;
        if coefficient_count > MAX_CACHED_RESAMPLE_COEFFICIENTS {
            return None;
        }
        kernels.push(kernel);
    }
    Some(kernels)
}

fn bicubic_resample_kernel(input_size: usize, output_size: usize, output: usize) -> ResampleKernel {
    let scale = input_size as f64 / output_size as f64;
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    let center = (output as f64 + 0.5) * scale;
    let first = (center - support + 0.5).trunc().max(0.0) as usize;
    let end = (center + support + 0.5)
        .trunc()
        .clamp(first as f64, input_size as f64) as usize;
    let inverse_filter_scale = 1.0 / filter_scale;
    let mut weights = Vec::with_capacity(end - first);
    let mut weight_sum = 0.0;
    for source in first..end {
        let distance = (source as f64 - center + 0.5) * inverse_filter_scale;
        let weight = bicubic_filter(distance);
        weights.push(weight);
        weight_sum += weight;
    }
    if weight_sum != 0.0 {
        for weight in &mut weights {
            *weight /= weight_sum;
        }
    }
    let coefficient_scale = (1u64 << RESAMPLE_COEFFICIENT_BITS) as f64;
    let weights = weights
        .into_iter()
        .map(|weight| {
            let coefficient = weight * coefficient_scale;
            if coefficient < 0.0 {
                (coefficient - 0.5) as i32
            } else {
                (coefficient + 0.5) as i32
            }
        })
        .collect();
    ResampleKernel { first, weights }
}

fn bicubic_filter(value: f64) -> f64 {
    let value = value.abs();
    let a = -0.5;
    if value < 1.0 {
        (a + 2.0) * value.powi(3) - (a + 3.0) * value.powi(2) + 1.0
    } else if value < 2.0 {
        a * value.powi(3) - 5.0 * a * value.powi(2) + 8.0 * a * value - 4.0 * a
    } else {
        0.0
    }
}

fn convolve_rgb_pixel(
    source: &[u8],
    destination: &mut [u8],
    source_base: usize,
    source_step: usize,
    destination_base: usize,
    kernel: &ResampleKernel,
) {
    let mut sums = [1i64 << (RESAMPLE_COEFFICIENT_BITS - 1); 3];
    for (offset, weight) in kernel.weights.iter().copied().enumerate() {
        let source_pixel = source_base + (kernel.first + offset) * source_step;
        for channel in 0..3 {
            sums[channel] += i64::from(source[source_pixel + channel]) * i64::from(weight);
        }
    }
    for (channel, sum) in sums.into_iter().enumerate() {
        destination[destination_base + channel] =
            (sum >> RESAMPLE_COEFFICIENT_BITS).clamp(0, 255) as u8;
    }
}

fn aspect_ratio_size(
    height: usize,
    width: usize,
    patch_size: usize,
    max_tokens: usize,
    pooling: usize,
) -> Result<(usize, usize), ServeError> {
    if height == 0 || width == 0 || patch_size == 0 || pooling == 0 {
        return Err(ServeError::InvalidRequest(
            "image dimensions must be positive".into(),
        ));
    }
    let max_patches = max_tokens
        .checked_mul(pooling)
        .and_then(|value| value.checked_mul(pooling))
        .ok_or_else(|| ServeError::Config("image patch budget overflows".into()))?;
    let target_pixels = max_patches
        .checked_mul(patch_size)
        .and_then(|value| value.checked_mul(patch_size))
        .ok_or_else(|| ServeError::Config("image pixel budget overflows".into()))?;
    let side = patch_size
        .checked_mul(pooling)
        .ok_or_else(|| ServeError::Config("image resize side overflows".into()))?;
    let factor = (target_pixels as f64 / (height as f64 * width as f64)).sqrt();
    let floor_multiple = |value: f64| ((value / side as f64).floor() as usize) * side;
    let mut target_height = floor_multiple(factor * height as f64);
    let mut target_width = floor_multiple(factor * width as f64);
    let max_side = (max_patches / (pooling * pooling)) * side;
    if target_height == 0 && target_width == 0 {
        return Err(ServeError::InvalidRequest(
            "image is too small for Gemma4 Unified patch geometry".into(),
        ));
    }
    if target_height == 0 {
        target_height = side;
        target_width = ((width / height) * side).min(max_side);
    } else if target_width == 0 {
        target_width = side;
        target_height = ((height / width) * side).min(max_side);
    }
    if target_height == 0 || target_width == 0 || target_height * target_width > target_pixels {
        return Err(ServeError::InvalidRequest(
            "image cannot fit configured Gemma4 Unified patch budget".into(),
        ));
    }
    Ok((target_height, target_width))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn landscape_image_keeps_aspect_ratio_geometry_and_patch_budget() {
        let image = image::RgbImage::from_pixel(200, 100, image::Rgb([32, 64, 128]));
        let profile = Gemma4MediaProfile {
            patch_size: 16,
            pooling_kernel: 4,
            image_tokens: 280,
            video_tokens: 280,
            audio_samples_per_token: 1,
            audio_sampling_rate: 16_000,
        };

        let ProcessedMedia::Image {
            values,
            shape,
            positions,
            timestamp,
        } = process_image_rgb(image, profile, profile.image_tokens, 1_000_000, None).unwrap()
        else {
            panic!("image input did not produce image features");
        };

        assert_eq!(shape, [253, 64 * 64 * 3]);
        assert_eq!(positions.first(), Some(&[0, 0]));
        assert_eq!(positions.get(1), Some(&[1, 0]));
        assert_eq!(positions.last(), Some(&[22, 10]));
        assert!(positions.len() <= profile.image_tokens);
        assert_eq!(values.len(), shape[0] * shape[1]);
        assert!(values.iter().all(|value| (0.0..=1.0).contains(value)));
        assert_eq!(timestamp, None);
    }

    #[test]
    fn distinct_pixels_preserve_patch_order_and_channel_values() {
        let mut image = image::RgbImage::new(2, 2);
        image.put_pixel(0, 0, image::Rgb([0, 128, 255]));
        image.put_pixel(1, 0, image::Rgb([255, 0, 128]));
        image.put_pixel(0, 1, image::Rgb([64, 192, 0]));
        image.put_pixel(1, 1, image::Rgb([128, 64, 192]));
        let profile = Gemma4MediaProfile {
            patch_size: 1,
            pooling_kernel: 1,
            image_tokens: 4,
            video_tokens: 4,
            audio_samples_per_token: 1,
            audio_sampling_rate: 16_000,
        };

        let ProcessedMedia::Image {
            values,
            shape,
            positions,
            ..
        } = process_image_rgb(image, profile, 4, 4, None).unwrap()
        else {
            panic!("image input did not produce image features");
        };

        assert_eq!(shape, [4, 3]);
        assert_eq!(positions, [[0, 0], [1, 0], [0, 1], [1, 1]]);
        assert_eq!(
            values,
            [
                0.0,
                128.0 / 255.0,
                1.0,
                1.0,
                0.0,
                128.0 / 255.0,
                64.0 / 255.0,
                192.0 / 255.0,
                0.0,
                128.0 / 255.0,
                64.0 / 255.0,
                192.0 / 255.0,
            ]
        );
    }
}
