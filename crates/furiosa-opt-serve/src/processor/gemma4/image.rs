//! Process decoded RGB images into Gemma4 patch order and position values.

use std::time::Duration;

use super::{Gemma4MediaProfile, MediaInput};
use furiosa_opt_engine::{EngineError, ProcessedMedia};

// Keep Pillow's 8-bit fixed-point coefficient precision for each separable pass.
const RESAMPLE_COEFFICIENT_BITS: u32 = 22;
// Bound cached coefficients to 1 MiB; oversized axes generate one kernel at a time.
const MAX_CACHED_RESAMPLE_COEFFICIENTS: usize = 262_144;

struct ResampleKernel {
    first: usize,
    weights: Vec<i32>,
}

pub(super) fn process_image_with_check(
    input: &MediaInput,
    profile: Gemma4MediaProfile,
    max_tokens: usize,
    max_pixels: usize,
    timestamp: Option<Duration>,
    check: &mut impl FnMut() -> Result<(), EngineError>,
) -> Result<ProcessedMedia, EngineError> {
    check()?;
    let image = crate::codec::image::decode_image(input, max_pixels)?;
    check()?;
    process_image_rgb_with_check(image, profile, max_tokens, max_pixels, timestamp, check)
}

#[cfg(test)]
pub(super) fn process_image_rgb(
    image: image::RgbImage,
    profile: Gemma4MediaProfile,
    max_tokens: usize,
    max_pixels: usize,
    timestamp: Option<Duration>,
) -> Result<ProcessedMedia, EngineError> {
    process_image_rgb_with_check(
        image,
        profile,
        max_tokens,
        max_pixels,
        timestamp,
        &mut || Ok(()),
    )
}

fn process_image_rgb_with_check(
    image: image::RgbImage,
    profile: Gemma4MediaProfile,
    max_tokens: usize,
    max_pixels: usize,
    timestamp: Option<Duration>,
    check: &mut impl FnMut() -> Result<(), EngineError>,
) -> Result<ProcessedMedia, EngineError> {
    check()?;
    let (width, height) = image.dimensions();
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| EngineError::InvalidRequest("image pixel count overflows".into()))?;
    if pixels == 0 || pixels > max_pixels {
        return Err(EngineError::InvalidRequest(format!(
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
            .map_err(|_| EngineError::InvalidRequest("resized image width overflows".into()))?;
        let target_height = u32::try_from(target_height)
            .map_err(|_| EngineError::InvalidRequest("resized image height overflows".into()))?;
        resize_gemma4_rgb_bicubic_with_check(&image, target_width, target_height, check)?
    };
    let cell = profile
        .patch_size
        .checked_mul(profile.pooling_kernel)
        .ok_or_else(|| EngineError::Config("media patch geometry overflows".into()))?;
    let rows = target_height / cell;
    let columns = target_width / cell;
    let patch_values = cell
        .checked_mul(cell)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| EngineError::Config("media patch width overflows".into()))?;
    let count = rows
        .checked_mul(columns)
        .ok_or_else(|| EngineError::InvalidRequest("image patch count overflows".into()))?;
    if count == 0 || count > max_tokens {
        return Err(EngineError::InvalidRequest(format!(
            "processed image has {count} patches; profile limit is {max_tokens}"
        )));
    }
    let value_count = count
        .checked_mul(patch_values)
        .ok_or_else(|| EngineError::RequestTooLarge("image patch value count overflows".into()))?;
    let mut values = Vec::new();
    values.try_reserve_exact(value_count).map_err(|error| {
        EngineError::Capacity(format!("image patch allocation failed: {error}"))
    })?;
    let mut positions = Vec::new();
    positions.try_reserve_exact(count).map_err(|error| {
        EngineError::Capacity(format!("image patch-position allocation failed: {error}"))
    })?;
    for y in 0..rows {
        for x in 0..columns {
            check()?;
            positions.push([
                i32::try_from(x).map_err(|_| {
                    EngineError::InvalidRequest("image x position overflows".into())
                })?,
                i32::try_from(y).map_err(|_| {
                    EngineError::InvalidRequest("image y position overflows".into())
                })?,
            ]);
            for patch_y in 0..cell {
                for patch_x in 0..cell {
                    let pixel_x = x
                        .checked_mul(cell)
                        .and_then(|origin| origin.checked_add(patch_x))
                        .ok_or_else(|| {
                            EngineError::InvalidRequest("image patch x coordinate overflows".into())
                        })?;
                    let pixel_y = y
                        .checked_mul(cell)
                        .and_then(|origin| origin.checked_add(patch_y))
                        .ok_or_else(|| {
                            EngineError::InvalidRequest("image patch y coordinate overflows".into())
                        })?;
                    let pixel_x = u32::try_from(pixel_x).map_err(|_| {
                        EngineError::InvalidRequest("image patch x coordinate exceeds u32".into())
                    })?;
                    let pixel_y = u32::try_from(pixel_y).map_err(|_| {
                        EngineError::InvalidRequest("image patch y coordinate exceeds u32".into())
                    })?;
                    let pixel = resized.get_pixel_checked(pixel_x, pixel_y).ok_or_else(|| {
                        EngineError::Internal(
                            "computed Gemma4 image patch is outside the resized image".into(),
                        )
                    })?;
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
    Ok(match timestamp {
        Some(timestamp) => ProcessedMedia::VideoFrame {
            values,
            shape,
            positions,
            timestamp,
        },
        None => ProcessedMedia::Image {
            values,
            shape,
            positions,
        },
    })
}

pub(crate) fn resize_gemma4_rgb_bicubic(
    image: &image::RgbImage,
    width: u32,
    height: u32,
) -> image::RgbImage {
    resize_gemma4_rgb_bicubic_with_check(image, width, height, &mut || Ok(()))
        .expect("unchecked Gemma4 image resize cannot fail")
}

fn resize_gemma4_rgb_bicubic_with_check(
    image: &image::RgbImage,
    width: u32,
    height: u32,
    check: &mut impl FnMut() -> Result<(), EngineError>,
) -> Result<image::RgbImage, EngineError> {
    check()?;
    let (source_width, source_height) = image.dimensions();
    if width == source_width && height == source_height {
        return Ok(image.clone());
    }

    let source_height_delta = i64::from(source_height) - i64::from(height);
    let source_width_delta = i64::from(source_width) - i64::from(width);
    let horizontal_first =
        !(source_height_delta > 0 && source_height_delta > 2 * source_width_delta);
    if horizontal_first {
        let image = if width == source_width {
            image.clone()
        } else {
            resample_rgb_axis(image, width, true, check)?
        };
        if height == source_height {
            Ok(image)
        } else {
            resample_rgb_axis(&image, height, false, check)
        }
    } else {
        let image = if height == source_height {
            image.clone()
        } else {
            resample_rgb_axis(image, height, false, check)?
        };
        if width == source_width {
            Ok(image)
        } else {
            resample_rgb_axis(&image, width, true, check)
        }
    }
}

fn resample_rgb_axis(
    image: &image::RgbImage,
    output_size: u32,
    horizontal: bool,
    check: &mut impl FnMut() -> Result<(), EngineError>,
) -> Result<image::RgbImage, EngineError> {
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
        return Ok(image.clone());
    }

    let kernels = cached_resample_kernels(input_size, output_size);
    let output_bytes = (output_width as usize)
        .checked_mul(output_height as usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| EngineError::RequestTooLarge("resized image size overflows".into()))?;
    let mut output_raw = Vec::new();
    output_raw
        .try_reserve_exact(output_bytes)
        .map_err(|error| {
            EngineError::Capacity(format!("resized image allocation failed: {error}"))
        })?;
    output_raw.resize(output_bytes, 0);
    let mut output = image::RgbImage::from_raw(output_width, output_height, output_raw)
        .expect("resized RGB buffer was sized from checked dimensions");
    let source = image.as_raw();
    let destination = output.as_mut();
    let input_width = input_width as usize;
    let output_width = output_width as usize;

    match (horizontal, kernels) {
        (true, Some(kernels)) => {
            for y in 0..input_height as usize {
                if y % 16 == 0 {
                    check()?;
                }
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
                check()?;
                let kernel = bicubic_resample_kernel(input_size, output_size, x);
                for y in 0..input_height as usize {
                    if y % 16_384 == 0 {
                        check()?;
                    }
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
                if y % 16 == 0 {
                    check()?;
                }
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
    check()?;
    Ok(output)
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
        ((a + 2.0) * value - (a + 3.0)) * value * value + 1.0
    } else if value < 2.0 {
        (((value - 5.0) * value + 8.0) * value - 4.0) * a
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
) -> Result<(usize, usize), EngineError> {
    if height == 0 || width == 0 || patch_size == 0 || pooling == 0 {
        return Err(EngineError::InvalidRequest(
            "image dimensions must be positive".into(),
        ));
    }
    let max_patches = max_tokens
        .checked_mul(pooling)
        .and_then(|value| value.checked_mul(pooling))
        .ok_or_else(|| EngineError::Config("image patch budget overflows".into()))?;
    let target_pixels = max_patches
        .checked_mul(patch_size)
        .and_then(|value| value.checked_mul(patch_size))
        .ok_or_else(|| EngineError::Config("image pixel budget overflows".into()))?;
    let side = patch_size
        .checked_mul(pooling)
        .ok_or_else(|| EngineError::Config("image resize side overflows".into()))?;
    let factor = (target_pixels as f64 / (height as f64 * width as f64)).sqrt();
    let floor_multiple = |value: f64| {
        ((value / side as f64).floor() as usize)
            .checked_mul(side)
            .ok_or_else(|| EngineError::Config("image resize target overflows".into()))
    };
    let mut target_height = floor_multiple(factor * height as f64)?;
    let mut target_width = floor_multiple(factor * width as f64)?;
    let max_side = max_tokens
        .checked_mul(side)
        .ok_or_else(|| EngineError::Config("image resize side budget overflows".into()))?;
    if target_height == 0 && target_width == 0 {
        return Err(EngineError::InvalidRequest(
            "image is too small for Gemma4 Unified patch geometry".into(),
        ));
    }
    if target_height == 0 {
        target_height = side;
        target_width = (width / height)
            .checked_mul(side)
            .ok_or_else(|| EngineError::Config("image resize width overflows".into()))?
            .min(max_side);
    } else if target_width == 0 {
        target_width = side;
        target_height = (height / width)
            .checked_mul(side)
            .ok_or_else(|| EngineError::Config("image resize height overflows".into()))?
            .min(max_side);
    }
    let resized_pixels = target_height
        .checked_mul(target_width)
        .ok_or_else(|| EngineError::Config("resized image pixel count overflows".into()))?;
    if target_height == 0 || target_width == 0 || resized_pixels > target_pixels {
        return Err(EngineError::InvalidRequest(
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

    #[test]
    fn favicon_resize_matches_transformers_5_13_reference_pixels() {
        let source =
            image::load_from_memory(include_bytes!("../../../../../docs/assets/favicon-64.png"))
                .unwrap()
                .into_rgb8();
        let expected = image::load_from_memory(include_bytes!(
            "../../../tests/fixtures/gemma4/favicon-resized-transformers-5.13.0.png"
        ))
        .unwrap()
        .into_rgb8();

        let actual = resize_gemma4_rgb_bicubic(&source, 768, 768);

        assert_eq!(actual.dimensions(), expected.dimensions());
        assert_eq!(actual.as_raw(), expected.as_raw());
    }

    #[test]
    fn downscaled_aspect_ratio_matches_pillow_11_1_reference_pixels() {
        let mut image = image::RgbImage::new(7, 5);
        for y in 0..5 {
            for x in 0..7 {
                image.put_pixel(
                    x,
                    y,
                    image::Rgb([
                        ((x * 31 + y * 7) % 256) as u8,
                        ((x * 17 + y * 49) % 256) as u8,
                        ((x * 11 + y * 23) % 256) as u8,
                    ]),
                );
            }
        }
        let profile = Gemma4MediaProfile {
            patch_size: 1,
            pooling_kernel: 1,
            image_tokens: 7,
            video_tokens: 7,
            audio_samples_per_token: 1,
            audio_sampling_rate: 16_000,
        };

        let ProcessedMedia::Image {
            values,
            shape,
            positions,
        } = process_image_rgb(image, profile, 7, 35, None).unwrap()
        else {
            panic!("image input did not produce image features");
        };

        let expected_pixels: [[u8; 3]; 6] = [
            [28, 54, 28],
            [99, 95, 53],
            [170, 140, 78],
            [44, 169, 80],
            [115, 179, 105],
            [186, 152, 130],
        ];
        let expected = expected_pixels
            .into_iter()
            .flatten()
            .map(|channel| f32::from(channel) / 255.0)
            .collect::<Vec<_>>();
        assert_eq!(shape, [6, 3]);
        assert_eq!(positions, [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]]);
        assert_eq!(values, expected);
    }

    #[test]
    fn resize_stops_when_cancellation_is_observed_during_a_pass() {
        let image = image::RgbImage::from_pixel(100, 100, image::Rgb([32, 64, 128]));
        let mut checks = 0;
        let result = resize_gemma4_rgb_bicubic_with_check(&image, 768, 768, &mut || {
            checks += 1;
            if checks == 3 {
                Err(EngineError::Cancelled)
            } else {
                Ok(())
            }
        });

        assert!(matches!(result, Err(EngineError::Cancelled)));
        assert_eq!(checks, 3);
    }
}
