//! Drain accepted decoder work, validate host output, and preserve failure certainty.

use super::super::batch::{DecoderOutput, DecoderProfile, DecoderRows, DecoderRowsData};
use super::super::{DecoderForwardError, DecoderInstance, record_decoder_phase};
use super::prepare::StepPlan;
use crate::EngineError;
use furiosa_opt_models::decoder;
use furiosa_opt_std::prelude::Device;
use std::time::Instant;

/// Submit without waiting; the pending step owns input and metadata through output completion.
pub(super) fn submit(
    instance: &mut DecoderInstance,
    device: &mut Device,
    input: &decoder::Input,
    metadata: &decoder::Metadata,
) -> Result<furiosa_opt_models::Tensor, DecoderForwardError> {
    let started = Instant::now();
    let result = instance.forward(device, input, metadata);
    record_decoder_phase(
        "opt_engine_decoder_submission_duration_seconds",
        instance.profile().output(),
        if result.is_ok() {
            "accepted"
        } else {
            "rejected"
        },
        started.elapsed().as_secs_f64(),
    );
    result
}

/// Transfer completed output to host and validate its typed shape and element count.
pub(super) async fn read_output(
    device: &mut Device,
    output: &furiosa_opt_models::Tensor,
    profile: DecoderProfile,
    plan: &StepPlan,
) -> Result<DecoderRows, EngineError> {
    let mut shape = output.shape().to_vec();
    // The native model represents one-element rows as [rows]. Floating task outputs keep a
    // column axis in the serving engine, using the loaded decoder's declared output width.
    if profile.output() != DecoderOutput::Tokens
        && profile.output_width() == Some(1)
        && shape == [plan.expected_output_rows]
    {
        shape.push(1);
    }
    match profile.output() {
        DecoderOutput::Tokens => {
            if shape != [plan.expected_output_rows] {
                return Err(EngineError::Device(format!(
                    "decoder returned token shape {shape:?}; expected [{}]",
                    plan.expected_output_rows
                )));
            }
            let transfer_started = Instant::now();
            let transfer_result = crate::execution::model::read_i32(output, device).await;
            record_output_transfer(profile, &transfer_result, transfer_started);
            let mut tokens = transfer_result
                .map_err(|error| EngineError::Device(format!("read decoder tokens: {error}")))?;
            if tokens.len() != plan.expected_output_rows {
                return Err(EngineError::Device(
                    "decoder token count differs from output shape".into(),
                ));
            }
            tokens.truncate(plan.logical_rows());
            shape = vec![tokens.len()];
            Ok(DecoderRows {
                data: DecoderRowsData::Tokens(tokens),
                shape,
                rows_per_call: plan.rows_per_call(),
            })
        }
        output_kind @ (DecoderOutput::Hidden | DecoderOutput::Scores) => {
            if shape.len() != 2 || shape[0] != plan.expected_output_rows || shape[1] == 0 {
                return Err(EngineError::Device(format!(
                    "decoder returned {output_kind:?} shape {shape:?}; expected [{}, width]",
                    plan.expected_output_rows
                )));
            }
            let transfer_started = Instant::now();
            let transfer_result = crate::execution::model::read_f32_values(output, device).await;
            record_output_transfer(profile, &transfer_result, transfer_started);
            let mut values = transfer_result
                .map_err(|error| EngineError::Device(format!("read decoder output: {error}")))?;
            let expected_values = plan
                .expected_output_rows
                .checked_mul(shape[1])
                .ok_or_else(|| EngineError::Device("decoder output size overflows".into()))?;
            if values.len() != expected_values {
                return Err(EngineError::Device(format!(
                    "decoder returned {} values; expected {expected_values}",
                    values.len()
                )));
            }
            if output_kind == DecoderOutput::Scores {
                let logical_width = profile
                    .output_width()
                    .filter(|width| *width > 0)
                    .ok_or_else(|| {
                        EngineError::Device("score decoder has no logical label width".into())
                    })?;
                let physical_width = shape[1];
                if logical_width > physical_width {
                    return Err(EngineError::Device(format!(
                        "score decoder returns {physical_width} columns for {logical_width} labels"
                    )));
                }
                if logical_width != physical_width {
                    // The native classifier root returns its compiled Columns capacity.
                    // Each row begins with the checkpoint's logical labels, followed by padding.
                    values = values
                        .chunks_exact(physical_width)
                        .flat_map(|row| row[..logical_width].iter().copied())
                        .collect();
                    shape[1] = logical_width;
                }
            }
            values.truncate(plan.logical_rows() * shape[1]);
            shape[0] = plan.logical_rows();
            let data = match output_kind {
                DecoderOutput::Hidden => DecoderRowsData::Hidden(values),
                DecoderOutput::Scores => DecoderRowsData::Scores(values),
                DecoderOutput::Tokens => unreachable!("token output handled above"),
            };
            Ok(DecoderRows {
                data,
                shape,
                rows_per_call: plan.rows_per_call(),
            })
        }
    }
}

fn record_output_transfer<T>(
    profile: DecoderProfile,
    result: &Result<T, impl std::fmt::Display>,
    started: Instant,
) {
    record_decoder_phase(
        "opt_engine_decoder_output_transfer_duration_seconds",
        profile.output(),
        if result.is_ok() { "success" } else { "failed" },
        started.elapsed().as_secs_f64(),
    );
}
