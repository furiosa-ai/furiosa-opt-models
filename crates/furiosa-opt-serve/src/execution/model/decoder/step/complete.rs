//! Drain accepted decoder work, validate host output, and preserve failure certainty.

use super::super::super::batch::{DecoderOutput, DecoderProfile, DecoderRows};
use super::super::{DecoderInstance, record_decoder_phase};
use super::prepare::StepPlan;
use crate::ServeError;
use furiosa_opt_engine::{Submission, decoder};
use furiosa_opt_std::prelude::Device;
use std::time::Instant;

/// Whether a failed device operation was accepted and therefore leaves cache state uncertain.
pub(super) enum TrackedStepError {
    NotSubmitted(ServeError),
    FailedAfterAccept(ServeError),
}

/// Submit one batch and retain all request operands until its tracked completion ends.
pub(super) async fn submit_and_wait(
    instance: &DecoderInstance,
    device: &mut Device,
    requests: &[decoder::Request],
) -> Result<Submission<decoder::HbmTensor>, TrackedStepError> {
    let launch_started = Instant::now();
    let submission_started = Instant::now();
    let submission_result = instance.forward_tracked(device, requests, &[]).await;
    record_decoder_phase(
        "opt_engine_decoder_submission_duration_seconds",
        instance.profile().output(),
        if submission_result.is_ok() {
            "accepted"
        } else {
            "rejected"
        },
        submission_started.elapsed().as_secs_f64(),
    );
    let submission = submission_result.map_err(|error| {
        TrackedStepError::NotSubmitted(ServeError::Device(format!("submit decoder batch: {error}")))
    })?;

    let completion_started = Instant::now();
    let completion_result = submission.completion.ended().await;
    metrics::histogram!(
        "opt_engine_decoder_launch_to_completion_duration_seconds",
        "output" => super::super::decoder_output_name(instance.profile().output()),
        "outcome" => if completion_result.is_ok() { "success" } else { "failed" },
    )
    .record(launch_started.elapsed().as_secs_f64());
    record_decoder_phase(
        "opt_engine_decoder_completion_wait_duration_seconds",
        instance.profile().output(),
        if completion_result.is_ok() {
            "success"
        } else {
            "failed"
        },
        completion_started.elapsed().as_secs_f64(),
    );
    completion_result.map_err(|error| {
        TrackedStepError::FailedAfterAccept(ServeError::Device(format!(
            "decoder completion failed: {error}"
        )))
    })?;

    Ok(submission)
}

/// Transfer completed output to host and validate its typed shape and element count.
pub(super) async fn read_output(
    device: &mut Device,
    output: &decoder::HbmTensor,
    profile: DecoderProfile,
    plan: &StepPlan,
) -> Result<DecoderRows, ServeError> {
    let mut shape = output.shape.clone();
    // The engine represents one-element rows as [rows]. Floating task outputs keep a
    // column axis in the frontend, using the loaded decoder's declared output width.
    if profile.output() != DecoderOutput::Tokens
        && profile.output_width() == Some(1)
        && shape == [plan.expected_output_rows]
    {
        shape.push(1);
    }
    match profile.output() {
        DecoderOutput::Tokens => {
            if shape != [plan.expected_output_rows] {
                return Err(ServeError::Device(format!(
                    "decoder returned token shape {shape:?}; expected [{}]",
                    plan.expected_output_rows
                )));
            }
            let transfer_started = Instant::now();
            let transfer_result =
                crate::execution::model::readback::read_i32(output, device, 0).await;
            record_output_transfer(profile, &transfer_result, transfer_started);
            let tokens = transfer_result
                .map_err(|error| ServeError::Device(format!("read decoder tokens: {error}")))?;
            Ok(DecoderRows {
                output: DecoderOutput::Tokens,
                shape,
                rows_per_call: plan.rows_per_call(),
                tokens: Some(tokens),
                values: None,
            })
        }
        output_kind @ (DecoderOutput::Hidden | DecoderOutput::Scores) => {
            if shape.len() != 2 || shape[0] != plan.expected_output_rows || shape[1] == 0 {
                return Err(ServeError::Device(format!(
                    "decoder returned {output_kind:?} shape {shape:?}; expected [{}, width]",
                    plan.expected_output_rows
                )));
            }
            let transfer_started = Instant::now();
            let transfer_result =
                crate::execution::model::readback::read_f32_values(output, device, 0).await;
            record_output_transfer(profile, &transfer_result, transfer_started);
            let mut values = transfer_result
                .map_err(|error| ServeError::Device(format!("read decoder output: {error}")))?;
            let expected_values = plan
                .expected_output_rows
                .checked_mul(shape[1])
                .ok_or_else(|| ServeError::Device("decoder output size overflows".into()))?;
            if values.len() != expected_values {
                return Err(ServeError::Device(format!(
                    "decoder returned {} values; expected {expected_values}",
                    values.len()
                )));
            }
            if output_kind == DecoderOutput::Scores {
                let logical_width = profile
                    .output_width()
                    .filter(|width| *width > 0)
                    .ok_or_else(|| {
                        ServeError::Device("score decoder has no logical label width".into())
                    })?;
                let physical_width = shape[1];
                if logical_width > physical_width {
                    return Err(ServeError::Device(format!(
                        "score decoder returns {physical_width} columns for {logical_width} labels"
                    )));
                }
                if logical_width != physical_width {
                    // The engine's classifier root returns its compiled Columns capacity.
                    // Each row begins with the checkpoint's logical labels, followed by padding.
                    values = values
                        .chunks_exact(physical_width)
                        .flat_map(|row| row[..logical_width].iter().copied())
                        .collect();
                    shape[1] = logical_width;
                }
            }
            Ok(DecoderRows {
                output: output_kind,
                shape,
                rows_per_call: plan.rows_per_call(),
                tokens: None,
                values: Some(values),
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
