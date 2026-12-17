//! Shared postprocessing for token and sequence embeddings returned by decoder adapters.

use thiserror::Error;

/// Failure in validating or transforming embedding output.
#[derive(Debug, Error)]
pub enum EmbeddingError {
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    #[error("device output failed: {0}")]
    Device(String),
}

/// Validate pooled rows, apply each row's output width, and normalize rows selected by the flags.
pub fn finalize_embedding_rows(
    shape: &[usize],
    values: &[f32],
    dimensions: &[Option<usize>],
    normalize_rows: &[bool],
) -> Result<Vec<Vec<f32>>, EmbeddingError> {
    let expected_rows = dimensions.len();
    if normalize_rows.len() != expected_rows {
        return Err(EmbeddingError::InvalidRequest(format!(
            "embedding normalization has {} entries for {expected_rows} rows",
            normalize_rows.len()
        )));
    }
    let width = validate_matrix(shape, values, expected_rows)?;
    values
        .chunks_exact(width)
        .zip(dimensions)
        .zip(normalize_rows)
        .map(|((row, dimension), normalize)| {
            let dimensions = validate_dimension(dimension.unwrap_or(width), width)?;
            finalize_row(row, dimensions, *normalize)
        })
        .collect()
}

fn validate_matrix(
    shape: &[usize],
    values: &[f32],
    expected_rows: usize,
) -> Result<usize, EmbeddingError> {
    if shape.len() != 2 || expected_rows == 0 || shape[0] != expected_rows || shape[1] == 0 {
        return Err(EmbeddingError::Device(format!(
            "embedding output shape {shape:?} does not match {expected_rows} non-empty hidden rows"
        )));
    }
    let width = shape[1];
    let expected_values = expected_rows
        .checked_mul(width)
        .ok_or_else(|| EmbeddingError::Device("embedding output size overflows".into()))?;
    if values.len() != expected_values {
        return Err(EmbeddingError::Device(
            "embedding output element count does not match its shape".into(),
        ));
    }
    Ok(width)
}

fn validate_dimension(dimensions: usize, width: usize) -> Result<usize, EmbeddingError> {
    if dimensions == 0 || dimensions > width {
        return Err(EmbeddingError::InvalidRequest(format!(
            "requested embedding dimension {dimensions} exceeds hidden width {width}"
        )));
    }
    Ok(dimensions)
}

fn finalize_row(
    row: &[f32],
    dimensions: usize,
    normalize: bool,
) -> Result<Vec<f32>, EmbeddingError> {
    let mut embedding = row[..dimensions].to_vec();
    if embedding.iter().any(|value| !value.is_finite()) {
        return Err(EmbeddingError::Device(
            "embedding output contains non-finite values".into(),
        ));
    }
    if normalize {
        let norm = embedding
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            for value in &mut embedding {
                *value = (f64::from(*value) / norm) as f32;
            }
        }
    }
    Ok(embedding)
}
