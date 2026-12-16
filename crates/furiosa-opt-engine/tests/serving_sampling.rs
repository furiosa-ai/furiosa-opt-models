use furiosa_opt_engine::serving::{
    HostLogitsSampler, LogitsSamplerConfig, RequestId, SamplerContext, TokenConstraint,
};

fn sampler(config: LogitsSamplerConfig, request: &str, choice: usize) -> HostLogitsSampler {
    sampler_with_prompt(config, request, choice, &[])
}

fn sampler_with_prompt(
    config: LogitsSamplerConfig,
    request: &str,
    choice: usize,
    prompt: &[u32],
) -> HostLogitsSampler {
    HostLogitsSampler::new(
        config,
        &RequestId::parse(request).unwrap(),
        choice,
        prompt,
        &[],
    )
    .unwrap()
}

#[test]
fn penalties_match_vllm_prompt_and_output_scopes() {
    let config = LogitsSamplerConfig {
        temperature: 0.0,
        logprobs: Some(0),
        repetition_penalty: 2.0,
        presence_penalty: 0.5,
        frequency_penalty: 0.25,
        ..LogitsSamplerConfig::default()
    };
    let mut sampler = sampler_with_prompt(config, "penalty-fixture", 0, &[0, 1]);
    assert_eq!(
        sampler
            .sample(&[0.0, 10.0, 0.0, 0.0], SamplerContext::default())
            .unwrap()
            .token_id,
        1
    );
    assert_eq!(
        sampler
            .sample(&[0.0, 10.0, 0.0, 0.0], SamplerContext::default())
            .unwrap()
            .token_id,
        1
    );
    assert_eq!(
        sampler
            .sample(&[0.0, 0.0, 10.0, 0.0], SamplerContext::default())
            .unwrap()
            .token_id,
        2
    );
    let sample = sampler
        .sample(&[4.0, 4.0, 4.0, 4.0], SamplerContext::default())
        .unwrap();

    assert_eq!(sample.token_id, 3);
    let normalizer = [2.0f64, 1.0, 1.25, 4.0]
        .into_iter()
        .map(|score| (score - 4.0).exp())
        .sum::<f64>();
    let expected = -(normalizer.ln() as f32);
    assert!((sample.logprob.unwrap() - expected).abs() < 1e-6);
}

#[test]
fn sampler_snapshot_keeps_its_generated_penalty_history() {
    let config = LogitsSamplerConfig {
        temperature: 0.0,
        frequency_penalty: 2.0,
        ..LogitsSamplerConfig::default()
    };
    let mut sampler = sampler(config, "sampler-snapshot", 0);
    assert_eq!(
        sampler
            .sample(&[10.0, 9.0], SamplerContext::default())
            .unwrap()
            .token_id,
        0
    );
    let snapshot = sampler.snapshot();

    assert_eq!(
        sampler
            .sample(&[10.0, 9.0], SamplerContext::default())
            .unwrap()
            .token_id,
        1
    );
    assert_eq!(
        sampler
            .sample(&[10.0, 9.0], SamplerContext::default())
            .unwrap()
            .token_id,
        0
    );
    let mut restored = snapshot.restore(&[0]).unwrap();
    assert_eq!(
        restored
            .sample(&[10.0, 9.0], SamplerContext::default())
            .unwrap()
            .token_id,
        1
    );
}

#[test]
fn sampler_initializes_existing_generated_penalty_history() {
    let config = LogitsSamplerConfig {
        temperature: 0.0,
        frequency_penalty: 2.0,
        ..LogitsSamplerConfig::default()
    };
    let request = RequestId::parse("resumed-sampler").unwrap();
    let mut sampler = HostLogitsSampler::new(config, &request, 0, &[], &[0]).unwrap();

    assert_eq!(
        sampler
            .sample(&[10.0, 9.0], SamplerContext::default())
            .unwrap()
            .token_id,
        1
    );
}

#[test]
fn output_logprob_alternatives_use_raw_logits_after_top_k_filtering() {
    let config = LogitsSamplerConfig {
        temperature: 1.0,
        top_k: Some(1),
        logprobs: Some(2),
        ..LogitsSamplerConfig::default()
    };
    let logits = [3.0, 2.0, 1.0];
    let sample = sampler(config, "raw-logprob-fixture", 0)
        .sample(&logits, SamplerContext::default())
        .unwrap();

    assert_eq!(sample.token_id, 0);
    assert_eq!(sample.logprob, Some(0.0));
    assert_eq!(sample.top_logprobs.len(), 2);
    assert_eq!(sample.top_logprobs[0].0, 0);
    assert_eq!(sample.top_logprobs[1].0, 1);
    let raw_normalizer = 1.0 + (-1.0f32).exp() + (-2.0f32).exp();
    let raw_target = -1.0 - raw_normalizer.ln();
    assert!((sample.top_logprobs[1].1 - raw_target).abs() < 1e-6);
    assert!((sample.raw_logprob.unwrap() + raw_normalizer.ln()).abs() < 1e-6);
}

#[test]
fn logit_bias_and_allowed_tokens_both_constrain_the_selected_token() {
    let mut logit_bias = std::collections::HashMap::new();
    logit_bias.insert(0, 3.0);
    let config = LogitsSamplerConfig {
        temperature: 0.0,
        logit_bias,
        ..LogitsSamplerConfig::default()
    };
    let sample = sampler(config, "bias-mask-fixture", 0)
        .sample(
            &[0.0, 2.0, 100.0],
            SamplerContext {
                token_constraint: Some(TokenConstraint::Ids(&[0, 1])),
                ..SamplerContext::default()
            },
        )
        .unwrap();

    assert_eq!(sample.token_id, 0);
}

#[test]
fn top_p_keeps_the_token_that_crosses_the_probability_threshold() {
    let config = LogitsSamplerConfig {
        seed: Some(23),
        temperature: 1.0,
        top_p: 0.7,
        logprobs: Some(0),
        ..LogitsSamplerConfig::default()
    };
    let sample = sampler(config, "top-p-fixture", 0)
        .sample(
            &[0.6f32.ln(), 0.3f32.ln(), 0.1f32.ln()],
            SamplerContext::default(),
        )
        .unwrap();

    assert!(sample.token_id <= 1);
    let expected = if sample.token_id == 0 {
        (2.0f32 / 3.0).ln()
    } else {
        (1.0f32 / 3.0).ln()
    };
    assert!((sample.logprob.unwrap() - expected).abs() < 1e-5);
}

#[test]
fn min_p_filters_relative_to_the_highest_probability() {
    let config = LogitsSamplerConfig {
        seed: Some(29),
        temperature: 1.0,
        min_p: Some(0.49),
        logprobs: Some(0),
        ..LogitsSamplerConfig::default()
    };
    let sample = sampler(config, "min-p-fixture", 0)
        .sample(
            &[0.6f32.ln(), 0.3f32.ln(), 0.1f32.ln()],
            SamplerContext::default(),
        )
        .unwrap();

    assert!(sample.token_id <= 1);
    let expected = if sample.token_id == 0 {
        (2.0f32 / 3.0).ln()
    } else {
        (1.0f32 / 3.0).ln()
    };
    assert!((sample.logprob.unwrap() - expected).abs() < 1e-5);
}

#[test]
fn top_k_keeps_every_token_tied_at_the_cutoff() {
    let config = LogitsSamplerConfig {
        temperature: 1.0,
        top_k: Some(1),
        logprobs: Some(3),
        ..LogitsSamplerConfig::default()
    };
    let sample = sampler(config, "top-k-tie-fixture", 0)
        .sample(&[2.0, 2.0, 1.0], SamplerContext::default())
        .unwrap();

    assert!(sample.token_id <= 1);
    assert!((sample.logprob.unwrap() + 2.0f32.ln()).abs() < 1e-6);
}

#[test]
fn top_k_larger_than_the_allowed_set_keeps_the_full_allowed_distribution() {
    let config = LogitsSamplerConfig {
        seed: Some(31),
        temperature: 1.0,
        top_k: Some(4),
        logprobs: Some(0),
        ..LogitsSamplerConfig::default()
    };
    let sample = sampler(config, "top-k-short-mask-fixture", 0)
        .sample(
            &[0.6f32.ln(), 0.3f32.ln(), 0.1f32.ln(), 20.0],
            SamplerContext {
                token_constraint: Some(TokenConstraint::Ids(&[0, 1, 2])),
            },
        )
        .unwrap();

    assert!(sample.token_id < 3);
    let probability = [0.6f32, 0.3, 0.1][sample.token_id as usize];
    assert!((sample.logprob.unwrap() - probability.ln()).abs() < 1e-5);
}

#[test]
fn packed_token_mask_uses_lsb_first_bits_and_ignores_padding_bits() {
    let config = LogitsSamplerConfig {
        temperature: 0.0,
        ..LogitsSamplerConfig::default()
    };
    let sample = sampler(config, "packed-mask-fixture", 0)
        .sample(
            &[0.0, 1.0, 100.0, 3.0, 50.0],
            SamplerContext {
                token_constraint: Some(TokenConstraint::PackedMask(&[0b1110_1010])),
            },
        )
        .unwrap();

    assert_eq!(sample.token_id, 3);
}

#[test]
fn temperatures_below_vllm_threshold_use_greedy_argmax() {
    let config = LogitsSamplerConfig {
        seed: Some(17),
        temperature: 0.000001,
        ..LogitsSamplerConfig::default()
    };
    let sample = sampler(config, "greedy-threshold-fixture", 0)
        .sample(&[0.0, 0.000001], SamplerContext::default())
        .unwrap();

    assert_eq!(sample.token_id, 1);
}

#[test]
fn min_tokens_suppresses_stop_ids_until_minimum_is_met() {
    let config = LogitsSamplerConfig {
        temperature: 0.0,
        min_tokens: 2,
        stop_token_ids: vec![0],
        ..LogitsSamplerConfig::default()
    };
    let mut sampler = sampler(config, "min-token-fixture", 0);
    let logits = [10.0, 1.0];

    let before_minimum = sampler.sample(&logits, SamplerContext::default()).unwrap();
    let still_before_minimum = sampler.sample(&logits, SamplerContext::default()).unwrap();
    let at_minimum = sampler.sample(&logits, SamplerContext::default()).unwrap();

    assert_eq!(before_minimum.token_id, 1);
    assert_eq!(still_before_minimum.token_id, 1);
    assert_eq!(at_minimum.token_id, 0);
}

#[test]
fn explicit_seed_is_stable_per_choice_and_independent_across_choices() {
    let config = LogitsSamplerConfig {
        seed: Some(17),
        temperature: 1.0,
        ..LogitsSamplerConfig::default()
    };
    let logits = [0.0, 0.0, 0.0, 0.0];
    let mut first = sampler(config.clone(), "first-request", 0);
    let mut repeated = sampler(config.clone(), "different-request", 0);
    let mut other_choice = sampler(config, "first-request", 1);
    let sample_stream = |sampler: &mut HostLogitsSampler| {
        (0..16)
            .map(|_| {
                sampler
                    .sample(&logits, SamplerContext::default())
                    .unwrap()
                    .token_id
            })
            .collect::<Vec<_>>()
    };

    let first_stream = sample_stream(&mut first);
    assert_eq!(first_stream, sample_stream(&mut repeated));
    assert_ne!(first_stream, sample_stream(&mut other_choice));
}

#[test]
fn prompt_score_includes_target_when_outside_top_count() {
    let sample = HostLogitsSampler::score_token(&[3.0, 2.0, 1.0], 2, 1).unwrap();

    assert_eq!(sample.token_id, 2);
    assert_eq!(sample.top_logprobs.len(), 2);
    assert_eq!(sample.top_logprobs[0].0, 0);
    assert_eq!(sample.top_logprobs[1].0, 2);
    assert_eq!(sample.logprob, sample.raw_logprob);
}
