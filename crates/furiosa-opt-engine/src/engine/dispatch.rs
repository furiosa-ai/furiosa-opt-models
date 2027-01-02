//! Dispatch validated service requests to their model task executors.

use crate::metrics::{record_task_input_tokens, record_task_outcome};

use std::{collections::BTreeMap, time::Instant};

use futures_util::{FutureExt, StreamExt, stream::FuturesUnordered};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    RequestId,
    error::EngineError,
    request::{
        ClassificationInput, ClassificationResponse, EmbeddingInput, EmbeddingResponse,
        EncodeInput, EncodeResponse, GenerateInput, GenerationEvent, RequestMetadata, RerankInput,
        RerankResponse, ServiceRequest, ServiceResponse, VideoGenerationInput, VideoLatents,
    },
    scheduling::{
        preflight_classification, preflight_embedding, preflight_encode, preflight_generation,
        preflight_rerank, preflight_video_generation,
    },
};

use super::{ChoiceStream, Engine, GenerationStream, TaskExecutors};

struct ChoiceGenerationRequest {
    request: ServiceRequest<GenerateInput>,
    expected_choice: usize,
    output_choice: usize,
    prompt_group: usize,
}

impl Engine {
    pub async fn generate(
        &self,
        request: ServiceRequest<GenerateInput>,
        cancel: CancellationToken,
    ) -> Result<GenerationStream, EngineError> {
        self.check_admission()?;
        self.generate_inner(request, cancel).await
    }

    async fn generate_inner(
        &self,
        request: ServiceRequest<GenerateInput>,
        cancel: CancellationToken,
    ) -> Result<GenerationStream, EngineError> {
        let (alias, metadata, input) = request.into_parts();
        let model = alias.as_str();
        let executors = self.executors(&model)?;
        preflight_generation(&input, &self.config.limits().input)?;
        let executor = executors.generation().ok_or_else(|| {
            EngineError::Unsupported(format!("model {:?} does not support generation", model))
        })?;
        let stream = executor
            .generate(input, metadata.into_context(), cancel)
            .await?;
        Ok(stream)
    }

    /// Run one prompt as independent completions and merge their choice-indexed events.
    ///
    /// The returned coordinator borrows the Engine for its complete response lifetime. It polls
    /// sibling streams alongside lazy child admissions so a bounded executor can make progress
    /// while another child admission waits for output to be consumed.
    pub async fn generate_choices<'a>(
        &'a self,
        request: ServiceRequest<GenerateInput>,
        choices: usize,
        cancel: CancellationToken,
    ) -> Result<ChoiceStream<'a>, EngineError> {
        self.check_admission()?;
        self.generate_choices_inner(request, choices, cancel).await
    }

    async fn generate_choices_inner<'a>(
        &'a self,
        request: ServiceRequest<GenerateInput>,
        choices: usize,
        cancel: CancellationToken,
    ) -> Result<ChoiceStream<'a>, EngineError> {
        if choices == 1 {
            return self.generate_inner(request, cancel).await;
        }
        if choices == 0 {
            return Err(EngineError::InvalidRequest(
                "n must be greater than zero".into(),
            ));
        }
        if choices > self.config.limits().max_choices {
            return Err(EngineError::Capacity(format!(
                "n exceeds configured max_choices ({})",
                self.config.limits().max_choices
            )));
        }
        let (alias, mut metadata, input) = request.into_parts();
        let response_id = metadata.ensure_id().clone();
        let model = alias.as_str();
        let executors = self.executors(&model)?;
        preflight_generation(&input, &self.config.limits().input)?;
        let executor = executors.generation().ok_or_else(|| {
            EngineError::Unsupported(format!("model {model:?} does not support generation"))
        })?;
        if !executor.supports_choice_fanout() {
            return Err(EngineError::Unsupported(format!(
                "model {model:?} does not support independent choice fan-out"
            )));
        }

        let requests = build_choice_requests(alias.as_str(), input, metadata, choices)?;
        Ok(merge_choice_streams(self, requests, response_id, cancel))
    }

    pub fn validate_prompt_batch_bounds(
        &self,
        prompt_count: usize,
        choices_per_prompt: usize,
    ) -> Result<usize, EngineError> {
        if prompt_count == 0 {
            return Err(EngineError::InvalidRequest(
                "prompt batch must contain at least one prompt".into(),
            ));
        }
        if choices_per_prompt == 0 {
            return Err(EngineError::InvalidRequest(
                "n must be greater than zero".into(),
            ));
        }
        if prompt_count > self.config.limits().max_batch_items {
            return Err(EngineError::Capacity(format!(
                "prompt batch has {prompt_count} items; configured batch-item bound is {}",
                self.config.limits().max_batch_items
            )));
        }
        let output_count = prompt_count
            .checked_mul(choices_per_prompt)
            .ok_or_else(|| EngineError::Capacity("prompt batch choice count overflows".into()))?;
        if output_count > self.config.limits().max_choices {
            return Err(EngineError::Capacity(format!(
                "prompt batch produces {output_count} choices; configured max_choices is {}",
                self.config.limits().max_choices
            )));
        }
        Ok(output_count)
    }

    /// Run a bounded prompt batch as independent completions with flattened choice indexes.
    ///
    /// The coordinator lazily admits and polls child streams for the same backpressure reason as
    /// [`Self::generate_choices`].
    pub async fn generate_prompt_batch<'a>(
        &'a self,
        model: String,
        prompts: Vec<GenerateInput>,
        metadata: RequestMetadata,
        choices_per_prompt: usize,
        cancel: CancellationToken,
    ) -> Result<ChoiceStream<'a>, EngineError> {
        self.check_admission()?;
        self.generate_prompt_batch_inner(model, prompts, metadata, choices_per_prompt, cancel)
            .await
    }

    async fn generate_prompt_batch_inner<'a>(
        &'a self,
        model: String,
        prompts: Vec<GenerateInput>,
        metadata: RequestMetadata,
        choices_per_prompt: usize,
        cancel: CancellationToken,
    ) -> Result<ChoiceStream<'a>, EngineError> {
        let output_count = self.validate_prompt_batch_bounds(prompts.len(), choices_per_prompt)?;
        if prompts.len() == 1 {
            let prompt = prompts
                .into_iter()
                .next()
                .ok_or_else(|| EngineError::InvalidRequest("prompt batch is empty".into()))?;
            return self
                .generate_choices_inner(
                    ServiceRequest::new(model, prompt)?.with_metadata(metadata),
                    choices_per_prompt,
                    cancel,
                )
                .await;
        }
        let executors = self.executors(&model)?;
        for prompt in &prompts {
            preflight_generation(prompt, &self.config.limits().input)?;
        }
        let executor = executors.generation().ok_or_else(|| {
            EngineError::Unsupported(format!("model {model:?} does not support generation"))
        })?;
        if choices_per_prompt > 1 && !executor.supports_choice_fanout() {
            return Err(EngineError::Unsupported(format!(
                "model {model:?} does not support independent choice fan-out"
            )));
        }

        let mut metadata = metadata;
        let response_id = metadata.ensure_id().clone();
        let mut requests = Vec::with_capacity(output_count);
        for (prompt_index, input) in prompts.into_iter().enumerate() {
            let prompt_id = RequestId::new();
            for choice_index in 0..choices_per_prompt {
                let index = prompt_index * choices_per_prompt + choice_index;
                requests.push(ChoiceGenerationRequest {
                    request: ServiceRequest::new(model.clone(), input.clone())?.with_metadata(
                        metadata
                            .clone()
                            .with_id(prompt_id.clone())
                            .with_choice_index(choice_index),
                    ),
                    expected_choice: choice_index,
                    output_choice: index,
                    prompt_group: prompt_index,
                });
            }
        }

        Ok(merge_choice_streams(self, requests, response_id, cancel))
    }

    /// Pool validated native hidden rows into sequence or token embeddings.
    pub async fn embed(
        &self,
        request: ServiceRequest<EmbeddingInput>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<EmbeddingResponse>, EngineError> {
        self.check_admission()?;
        let started = Instant::now();
        let result = self.embed_inner(request, cancel).await;
        record_task_outcome("embedding", started, &result);
        if let Ok(response) = &result {
            record_task_input_tokens("embedding", response.output().prompt_tokens);
        }
        result
    }

    async fn embed_inner(
        &self,
        request: ServiceRequest<EmbeddingInput>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<EmbeddingResponse>, EngineError> {
        let (alias, metadata, input) = request.into_parts();
        let model = alias.as_str();
        preflight_embedding(&input, self.config.limits())?;
        let count = input.count();
        let executors = self.executors(model)?;
        let executor = executors.embedding().ok_or_else(|| {
            EngineError::Unsupported(format!("model {model:?} does not support embeddings"))
        })?;
        let response = executor
            .embed(input, metadata.into_context(), cancel)
            .await?;
        if response.embeddings.len() != count
            || response
                .embeddings
                .iter()
                .any(|row| row.is_empty() || row.iter().any(|value| !value.is_finite()))
        {
            return Err(EngineError::Device(
                "embedding output has invalid count, width or values".into(),
            ));
        }
        Ok(ServiceResponse::new(alias, response))
    }

    /// Score one query against its candidate documents without entering token scheduling.
    pub async fn rerank(
        &self,
        request: ServiceRequest<RerankInput>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<RerankResponse>, EngineError> {
        self.check_admission()?;
        let started = Instant::now();
        let result = self.rerank_inner(request, cancel).await;
        record_task_outcome("rerank", started, &result);
        if let Ok(response) = &result {
            record_task_input_tokens("rerank", response.output().prompt_tokens);
        }
        result
    }

    async fn rerank_inner(
        &self,
        request: ServiceRequest<RerankInput>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<RerankResponse>, EngineError> {
        let (alias, metadata, input) = request.into_parts();
        let model = alias.as_str();
        preflight_rerank(&input, self.config.limits())?;
        let document_count = input.pair_tokens().len();
        let top_n = input.top_n();
        let executors = self.executors(model)?;
        let executor = executors.reranking().ok_or_else(|| {
            EngineError::Unsupported(format!("model {model:?} does not support reranking"))
        })?;
        let response = executor
            .rerank(input, metadata.into_context(), cancel)
            .await?;
        response.validate_for(document_count, top_n)?;
        Ok(ServiceResponse::new(alias, response))
    }

    /// Score texts against the immutable label order registered with the model profile.
    pub async fn classify(
        &self,
        request: ServiceRequest<ClassificationInput>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<ClassificationResponse>, EngineError> {
        self.check_admission()?;
        let started = Instant::now();
        let result = self.classify_inner(request, cancel).await;
        record_task_outcome("classify", started, &result);
        if let Ok(response) = &result {
            record_task_input_tokens("classify", response.output().prompt_tokens);
        }
        result
    }

    async fn classify_inner(
        &self,
        request: ServiceRequest<ClassificationInput>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<ClassificationResponse>, EngineError> {
        let (alias, metadata, input) = request.into_parts();
        let model = alias.as_str();
        preflight_classification(&input, self.config.limits())?;
        let input_count = input.token_ids().len();
        let use_activation = input.use_activation();
        let executors = self.executors(model)?;
        let executor = executors.classification().ok_or_else(|| {
            EngineError::Unsupported(format!("model {model:?} does not support classification"))
        })?;
        let expected_labels = executor.labels().to_vec();
        let response = executor
            .classify(input, metadata.into_context(), cancel)
            .await?;
        response.validate_for(input_count, &expected_labels, use_activation)?;
        Ok(ServiceResponse::new(alias, response))
    }

    pub async fn encode(
        &self,
        request: ServiceRequest<EncodeInput>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<EncodeResponse>, EngineError> {
        self.check_admission()?;
        let started = Instant::now();
        let result = self.encode_inner(request, cancel).await;
        record_task_outcome("encode", started, &result);
        result
    }

    async fn encode_inner(
        &self,
        request: ServiceRequest<EncodeInput>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<EncodeResponse>, EngineError> {
        let (alias, metadata, input) = request.into_parts();
        let model = alias.as_str();
        preflight_encode(&input, self.config.limits())?;
        let executors = self.executors(model)?;
        let executor = executors.encoding().ok_or_else(|| {
            EngineError::Unsupported(format!("model {model:?} does not support media encoding"))
        })?;
        let response = executor
            .encode(input, metadata.into_context(), cancel)
            .await?;
        response.validate()?;
        Ok(ServiceResponse::new(alias, response))
    }

    /// Generate the fixed MP4 artifact through a pipeline executor, outside the token scheduler.
    pub async fn generate_video(
        &self,
        request: ServiceRequest<VideoGenerationInput>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<VideoLatents>, EngineError> {
        self.check_admission()?;
        let started = Instant::now();
        let result = self.generate_video_inner(request, cancel).await;
        record_task_outcome("video_generation", started, &result);
        result
    }

    async fn generate_video_inner(
        &self,
        request: ServiceRequest<VideoGenerationInput>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<VideoLatents>, EngineError> {
        let (alias, metadata, input) = request.into_parts();
        let model = alias.as_str();
        preflight_video_generation(&input, self.config.limits())?;
        let executors = self.executors(model)?;
        let executor = executors.video_generation().ok_or_else(|| {
            EngineError::Unsupported(format!("model {model:?} does not support video generation"))
        })?;
        let response = executor
            .generate_video(input, metadata.into_context(), cancel)
            .await?;
        Ok(ServiceResponse::new(alias, response))
    }

    /// Return aliases for the models with registered task executors.
    pub fn model_aliases(&self) -> impl Iterator<Item = &str> + '_ {
        self.config
            .models()
            .iter()
            .map(|model| model.alias.as_str())
    }

    /// Exclude new API calls and shut down each executor.
    ///
    /// Direct callers must stop submitting requests, cancel abandoned setup futures through their
    /// request tokens, and await or drop in-flight operations and streams before calling this
    /// method. The HTTP server in `furiosa-opt-serve` waits for Axum's graceful shutdown to drain
    /// requests and response streams before it calls this method. Callers may wrap the shutdown
    /// future in `tokio::time::timeout`; if the timeout expires, admission remains closed and a
    /// later call may continue executor shutdown.
    pub async fn shutdown(&self) -> Result<(), EngineError> {
        self.stop_admission.cancel();
        self.shutdown_cell
            .get_or_try_init(|| async {
                let results = futures_util::future::join_all(
                    self.executors.values().map(TaskExecutors::shutdown),
                )
                .await;
                crate::lifecycle::collect_shutdown_results(results)
            })
            .await
            .map(|_| ())
    }

    /// Report whether every configured model executor is ready to accept work.
    pub fn is_ready(&self) -> bool {
        if self.stop_admission.is_cancelled() {
            return false;
        }
        !self.config.models().is_empty()
            && self.config.models().iter().all(|model| {
                self.executors
                    .get(&model.alias)
                    .is_some_and(TaskExecutors::is_ready)
            })
    }
}

enum ChoiceStreamEvent {
    Started,
    Output(GenerationEvent),
}

type ChoiceUsage = (usize, usize, usize);
type ChoiceUsageEntry = (usize, ChoiceUsage);

/// Poll child admissions and streams together, with bounded event backpressure.
///
/// The coordinator borrows the Engine so the outer tracked response owns all lazy child work.
/// Keeping child admissions inside this poll-driven mux also lets sibling streams make progress
/// when one executor admission waits for their output to be consumed.
fn merge_choice_streams<'a>(
    engine: &'a Engine,
    requests: Vec<ChoiceGenerationRequest>,
    response_id: RequestId,
    cancel: CancellationToken,
) -> ChoiceStream<'a> {
    let cancel_on_drop = cancel.clone().drop_guard();
    let stream = async_stream::stream! {
        let _cancel_on_drop = cancel_on_drop;
        let coordinator_cancel = cancel.child_token();
        let (event_sender, mut event_receiver) = mpsc::channel(16);
        let request_count = requests.len();
        let mut tasks = FuturesUnordered::new();
        for (request_index, choice_request) in requests.into_iter().enumerate() {
            let engine = engine;
            let events = event_sender.clone();
            let child_cancel = coordinator_cancel.child_token();
            tasks.push(async move {
                let result = std::panic::AssertUnwindSafe(run_choice(
                    engine,
                    choice_request,
                    request_index,
                    child_cancel,
                    events,
                ))
                .catch_unwind()
                .await;
                match result {
                    Ok(result) => result.map(|usage| (request_index, usage)),
                    Err(payload) => Err(EngineError::Internal(format!(
                        "choice generation task failed: {}",
                        choice_panic_reason(payload.as_ref())
                    ))),
                }
            });
        }
        drop(event_sender);

        let mut usage_by_request = vec![None; request_count];
        let mut tasks_remaining = request_count;
        let mut events_open = true;
        let mut started = false;
        while tasks_remaining > 0 || events_open {
            tokio::select! {
                biased;
                event = event_receiver.recv(), if events_open => match event {
                    Some(ChoiceStreamEvent::Started) => {
                        if !started {
                            started = true;
                            yield Ok(GenerationEvent::Started { id: response_id.clone() });
                        }
                    }
                    Some(ChoiceStreamEvent::Output(event)) => yield Ok(event),
                    None => events_open = false,
                },
                _ = cancel.cancelled() => {
                    coordinator_cancel.cancel();
                    return;
                }
                result = tasks.next(), if tasks_remaining > 0 => {
                    let Some(result) = result else {
                        tasks_remaining = 0;
                        continue;
                    };
                    tasks_remaining -= 1;
                    match result {
                        Ok((request_index, usage)) => {
                            usage_by_request[request_index] = Some(usage);
                        }
                        Err(error) => {
                            coordinator_cancel.cancel();
                            let buffered_events = event_receiver.len();
                            for _ in 0..buffered_events {
                                match event_receiver.recv().await {
                                    Some(ChoiceStreamEvent::Started) if !started => {
                                        started = true;
                                        yield Ok(GenerationEvent::Started { id: response_id.clone() });
                                    }
                                    Some(ChoiceStreamEvent::Started) => {}
                                    Some(ChoiceStreamEvent::Output(event)) => yield Ok(event),
                                    None => break,
                                }
                            }
                            yield Err(error);
                            return;
                        }
                    }
                }
            }
        }

        match aggregate_choice_usage(usage_by_request) {
            Ok((prompt_tokens, cached_tokens, completion_tokens)) => {
                yield Ok(GenerationEvent::Usage {
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                });
            }
            Err(error) => yield Err(error),
        }
    };
    Box::pin(stream)
}

async fn run_choice(
    engine: &Engine,
    choice_request: ChoiceGenerationRequest,
    request_index: usize,
    cancel: CancellationToken,
    events: mpsc::Sender<ChoiceStreamEvent>,
) -> Result<ChoiceUsageEntry, EngineError> {
    let ChoiceGenerationRequest {
        request,
        expected_choice,
        output_choice,
        prompt_group,
    } = choice_request;
    // Keep each lazy child inside the parent stream so the transport owns the complete response
    // lifetime. Direct Engine callers must finish or drop that outer stream before shutdown.
    let mut stream = engine.generate_inner(request, cancel).await?;
    let mut child_started = false;
    let mut child_finished = false;
    let mut usage = None;
    while let Some(item) = stream.next().await {
        match item? {
            GenerationEvent::Started { .. } => {
                if std::mem::replace(&mut child_started, true) || child_finished || usage.is_some()
                {
                    return Err(EngineError::Internal(format!(
                        "request {request_index} emitted started out of order"
                    )));
                }
                events
                    .send(ChoiceStreamEvent::Started)
                    .await
                    .map_err(|_| EngineError::Cancelled)?;
            }
            GenerationEvent::Usage {
                prompt_tokens,
                cached_tokens,
                completion_tokens,
            } => {
                if !child_started
                    || !child_finished
                    || usage
                        .replace((prompt_tokens, cached_tokens, completion_tokens))
                        .is_some()
                {
                    return Err(EngineError::Internal(format!(
                        "request {request_index} emitted usage out of order or more than once"
                    )));
                }
            }
            GenerationEvent::Delta { choice, token_ids } => {
                if !child_started || child_finished || usage.is_some() {
                    return Err(EngineError::Internal(format!(
                        "request {request_index} emitted output out of order"
                    )));
                }
                if choice != expected_choice {
                    return Err(EngineError::Internal(format!(
                        "request {request_index} executor emitted choice {choice}; expected {expected_choice}"
                    )));
                }
                events
                    .send(ChoiceStreamEvent::Output(GenerationEvent::Delta {
                        choice: output_choice,
                        token_ids,
                    }))
                    .await
                    .map_err(|_| EngineError::Cancelled)?;
            }
            GenerationEvent::Finished { choice, reason } => {
                if !child_started || child_finished || usage.is_some() {
                    return Err(EngineError::Internal(format!(
                        "request {request_index} emitted output out of order"
                    )));
                }
                if choice != expected_choice {
                    return Err(EngineError::Internal(format!(
                        "request {request_index} executor emitted choice {choice}; expected {expected_choice}"
                    )));
                }
                child_finished = true;
                events
                    .send(ChoiceStreamEvent::Output(GenerationEvent::Finished {
                        choice: output_choice,
                        reason,
                    }))
                    .await
                    .map_err(|_| EngineError::Cancelled)?;
            }
        }
    }
    if !child_started || !child_finished {
        return Err(EngineError::Internal(format!(
            "request {request_index} ended without start and finish events"
        )));
    }
    let usage = usage.ok_or_else(|| {
        EngineError::Internal(format!("request {request_index} ended without usage"))
    })?;
    Ok((prompt_group, usage))
}

fn choice_panic_reason(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload")
}

fn aggregate_choice_usage(
    usage_by_request: Vec<Option<ChoiceUsageEntry>>,
) -> Result<ChoiceUsage, EngineError> {
    let mut usage_by_prompt = BTreeMap::<usize, (usize, usize)>::new();
    let mut prompt_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;
    for (request_index, usage) in usage_by_request.into_iter().enumerate() {
        let (prompt_group, (choice_prompt_tokens, choice_cached_tokens, choice_completion_tokens)) =
            usage.ok_or_else(|| {
                EngineError::Internal(format!("request {request_index} completed without usage"))
            })?;
        if let Some((group_prompt_tokens, _)) = usage_by_prompt.get(&prompt_group) {
            if *group_prompt_tokens != choice_prompt_tokens {
                return Err(EngineError::Internal(format!(
                    "choices for prompt {prompt_group} reported different prompt token counts"
                )));
            }
        } else {
            prompt_tokens = prompt_tokens
                .checked_add(choice_prompt_tokens)
                .ok_or_else(|| EngineError::Internal("prompt token total overflows".into()))?;
            cached_tokens = cached_tokens
                .checked_add(choice_cached_tokens)
                .ok_or_else(|| {
                    EngineError::Internal("cached prompt token total overflows".into())
                })?;
            usage_by_prompt.insert(prompt_group, (choice_prompt_tokens, choice_cached_tokens));
        }
        completion_tokens = completion_tokens
            .checked_add(choice_completion_tokens)
            .ok_or_else(|| EngineError::Internal("completion token total overflows".into()))?;
    }
    Ok((prompt_tokens, cached_tokens, completion_tokens))
}

fn build_choice_requests(
    model: &str,
    input: GenerateInput,
    metadata: crate::request::RequestMetadata,
    choices: usize,
) -> Result<Vec<ChoiceGenerationRequest>, EngineError> {
    (0..choices)
        .map(|choice| {
            Ok(ChoiceGenerationRequest {
                request: ServiceRequest::new(model.to_owned(), input.clone())?
                    .with_metadata(metadata.clone().with_choice_index(choice)),
                expected_choice: choice,
                output_choice: choice,
                prompt_group: 0,
            })
        })
        .collect()
}

#[cfg(test)]
mod choice_fanout_tests {
    use super::*;
    use crate::request::SamplingOptions;

    #[test]
    fn choice_requests_keep_parent_id_and_assign_stable_distinct_indices() {
        let request_id = RequestId::new();
        let expected_id = request_id.as_str().to_owned();
        let metadata = crate::request::RequestMetadata::default().with_id(request_id);
        let input =
            GenerateInput::new(vec![1, 2], 4, SamplingOptions::default(), Vec::new()).unwrap();

        let requests = build_choice_requests("model", input, metadata, 3).unwrap();
        assert_eq!(requests.len(), 3);

        for (expected_index, request) in requests.into_iter().enumerate() {
            assert_eq!(request.expected_choice, expected_index);
            assert_eq!(request.output_choice, expected_index);
            assert_eq!(request.prompt_group, 0);
            let (_, metadata, _) = request.request.into_parts();
            let context = metadata.into_context();
            assert_eq!(context.choice_index(), expected_index);
            assert_eq!(context.id().as_str(), expected_id);
        }
    }
}

#[cfg(test)]
mod cancellation_tests {
    use super::*;
    use crate::request::FinishReason;
    use futures_util::StreamExt;
    use std::sync::Arc;
    use tokio::sync::watch;

    struct Pending;
    #[async_trait::async_trait]
    impl crate::ports::Executor for Pending {
        fn is_ready(&self) -> bool {
            true
        }
        async fn shutdown(&self) -> Result<(), EngineError> {
            Ok(())
        }
    }
    #[async_trait::async_trait]
    impl crate::ports::GenerationExecutor for Pending {
        fn context_window(&self) -> usize {
            1024
        }
        fn supports_choice_fanout(&self) -> bool {
            true
        }
        async fn generate(
            &self,
            _: GenerateInput,
            _: crate::RequestContext,
            _: CancellationToken,
        ) -> Result<GenerationStream, EngineError> {
            std::future::pending().await
        }
    }
    #[tokio::test]
    async fn dropping_unpolled_choice_and_prompt_batch_streams_cancels_the_parent() {
        let engine = Arc::new(crate::engine::test_support::engine(
            crate::EngineConfig::default(),
            Arc::new(Pending),
        ));
        for batch in [false, true] {
            let cancel = CancellationToken::new();
            let input =
                GenerateInput::new(vec![1, 2], 1, crate::SamplingOptions::default(), Vec::new())
                    .unwrap();
            let stream = if batch {
                engine
                    .generate_prompt_batch(
                        "transport-fixture".into(),
                        vec![input],
                        RequestMetadata::default(),
                        2,
                        cancel.clone(),
                    )
                    .await
                    .unwrap()
            } else {
                engine
                    .generate_choices(
                        ServiceRequest::new("transport-fixture", input).unwrap(),
                        2,
                        cancel.clone(),
                    )
                    .await
                    .unwrap()
            };
            drop(stream);
            assert!(cancel.is_cancelled());
        }
    }

    struct FailingChoice {
        sibling_filled_buffer: watch::Sender<bool>,
    }

    #[async_trait::async_trait]
    impl crate::ports::Executor for FailingChoice {
        fn is_ready(&self) -> bool {
            true
        }

        async fn shutdown(&self) -> Result<(), EngineError> {
            Ok(())
        }
    }

    #[async_trait::async_trait]
    impl crate::ports::GenerationExecutor for FailingChoice {
        fn context_window(&self) -> usize {
            1024
        }

        fn supports_choice_fanout(&self) -> bool {
            true
        }

        async fn generate(
            &self,
            _: GenerateInput,
            context: crate::RequestContext,
            _: CancellationToken,
        ) -> Result<GenerationStream, EngineError> {
            if context.choice_index() == 0 {
                let mut sibling_filled_buffer = self.sibling_filled_buffer.subscribe();
                while !*sibling_filled_buffer.borrow() {
                    sibling_filled_buffer.changed().await.unwrap();
                }
                return Err(EngineError::Device("choice failed".into()));
            }

            let sibling_filled_buffer = self.sibling_filled_buffer.clone();
            let id = context.id().clone();
            let choice = context.choice_index();
            Ok(Box::pin(async_stream::stream! {
                yield Ok(GenerationEvent::Started { id });
                for token in 0..15 {
                    yield Ok(GenerationEvent::Delta {
                        choice,
                        token_ids: vec![token],
                    });
                }
                // Started plus these deltas fill the bounded event buffer before finish.
                sibling_filled_buffer.send_replace(true);
                yield Ok(GenerationEvent::Finished {
                    choice,
                    reason: FinishReason::Length,
                });
                yield Ok(GenerationEvent::Usage {
                    prompt_tokens: 1,
                    cached_tokens: 0,
                    completion_tokens: 15,
                });
            }))
        }
    }

    #[tokio::test]
    async fn choice_failure_reaches_response_after_sibling_fills_buffer() {
        let (sibling_filled_buffer, filled_buffer) = watch::channel(false);
        let executor = Arc::new(FailingChoice {
            sibling_filled_buffer,
        });
        let engine = Arc::new(crate::engine::test_support::engine(
            crate::EngineConfig::default(),
            executor.clone(),
        ));
        let input =
            GenerateInput::new(vec![1, 2], 1, crate::SamplingOptions::default(), Vec::new())
                .unwrap();
        let mut stream = engine
            .generate_choices(
                ServiceRequest::new("transport-fixture", input).unwrap(),
                2,
                CancellationToken::new(),
            )
            .await
            .unwrap();

        let mut emitted_before_failure = 0;
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            while !*filled_buffer.borrow() {
                match stream.next().await {
                    Some(Ok(_)) => emitted_before_failure += 1,
                    Some(Err(error)) => {
                        panic!("choice failed before sibling filled its buffer: {error}")
                    }
                    None => panic!("choice stream ended before sibling filled its buffer"),
                }
            }
        })
        .await
        .expect("polling the borrowed stream should let the sibling fill its bounded buffer");
        assert!(emitted_before_failure > 0);

        let mut error = None;
        while let Some(event) = stream.next().await {
            if let Err(next) = event {
                error = Some(next);
                break;
            }
        }
        assert!(matches!(error, Some(EngineError::Device(message)) if message == "choice failed"));
    }

    struct CancellationProbe {
        admission_started: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        child_cancelled: Arc<std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>>,
    }

    #[async_trait::async_trait]
    impl crate::ports::Executor for CancellationProbe {
        fn is_ready(&self) -> bool {
            true
        }

        async fn shutdown(&self) -> Result<(), EngineError> {
            Ok(())
        }
    }

    #[async_trait::async_trait]
    impl crate::ports::GenerationExecutor for CancellationProbe {
        fn context_window(&self) -> usize {
            1024
        }

        fn supports_choice_fanout(&self) -> bool {
            true
        }

        async fn generate(
            &self,
            _: GenerateInput,
            _: crate::RequestContext,
            cancel: CancellationToken,
        ) -> Result<GenerationStream, EngineError> {
            if let Some(started) = self.admission_started.lock().unwrap().take() {
                let _ = started.send(());
            }
            let child_cancelled = Arc::clone(&self.child_cancelled);
            tokio::spawn(async move {
                cancel.cancelled().await;
                if let Some(cancelled) = child_cancelled.lock().unwrap().take() {
                    let _ = cancelled.send(());
                }
            });
            std::future::pending().await
        }
    }

    #[tokio::test]
    async fn canceling_polled_borrowed_choice_stream_stops_pending_admissions() {
        let (admission_started, admission_started_rx) = tokio::sync::oneshot::channel();
        let (child_cancelled, child_cancelled_rx) = tokio::sync::oneshot::channel();
        let executor = Arc::new(CancellationProbe {
            admission_started: std::sync::Mutex::new(Some(admission_started)),
            child_cancelled: Arc::new(std::sync::Mutex::new(Some(child_cancelled))),
        });
        let engine = Arc::new(crate::engine::test_support::engine(
            crate::EngineConfig::default(),
            executor,
        ));
        let cancel = CancellationToken::new();
        let input =
            GenerateInput::new(vec![1, 2], 1, crate::SamplingOptions::default(), Vec::new())
                .unwrap();
        let mut stream = engine
            .generate_choices(
                ServiceRequest::new("transport-fixture", input).unwrap(),
                2,
                cancel.clone(),
            )
            .await
            .unwrap();

        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            tokio::select! {
                _ = admission_started_rx => {},
                item = stream.next() => panic!("pending admission unexpectedly produced {item:?}"),
            }
        })
        .await
        .expect("polling the choice stream should begin child admission");

        cancel.cancel();
        tokio::time::timeout(std::time::Duration::from_secs(1), child_cancelled_rx)
            .await
            .expect("parent cancellation should reach the pending child")
            .unwrap();
        assert!(
            tokio::time::timeout(std::time::Duration::from_secs(1), stream.next())
                .await
                .expect("the borrowed stream should stop after cancellation")
                .is_none()
        );
        engine.shutdown().await.unwrap();
    }
}

#[cfg(test)]
mod engine_shutdown_tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct FailShutdownOnce {
        calls: AtomicUsize,
        lifecycle: crate::lifecycle::Lifecycle,
    }

    #[async_trait::async_trait]
    impl crate::ports::Executor for FailShutdownOnce {
        fn is_ready(&self) -> bool {
            true
        }

        async fn shutdown(&self) -> Result<(), EngineError> {
            crate::lifecycle::shutdown_workers(
                &self.lifecycle,
                [async {
                    if self.calls.fetch_add(1, Ordering::AcqRel) == 0 {
                        Err(EngineError::Device("injected shutdown failure".into()))
                    } else {
                        Ok(())
                    }
                }],
            )
            .await
        }
    }

    #[async_trait::async_trait]
    impl crate::ports::GenerationExecutor for FailShutdownOnce {
        fn context_window(&self) -> usize {
            32
        }

        async fn generate(
            &self,
            _: crate::request::GenerateInput,
            _: crate::request::RequestContext,
            _: tokio_util::sync::CancellationToken,
        ) -> Result<GenerationStream, EngineError> {
            Err(EngineError::Unsupported("test executor".into()))
        }
    }

    #[tokio::test]
    async fn failed_engine_shutdown_remains_failed_without_retrying_executor() {
        let executor = Arc::new(FailShutdownOnce {
            calls: AtomicUsize::new(0),
            lifecycle: crate::lifecycle::Lifecycle::new(),
        });
        let engine =
            crate::engine::test_support::engine(crate::EngineConfig::default(), executor.clone());
        assert!(engine.is_ready());

        assert!(matches!(
            engine.shutdown().await,
            Err(EngineError::Device(message)) if message == "injected shutdown failure"
        ));
        assert!(!engine.is_ready());
        assert!(matches!(
            engine.shutdown().await,
            Err(EngineError::Internal(message)) if message.contains("previous shutdown failed")
        ));
        assert_eq!(executor.calls.load(Ordering::Acquire), 1);
    }

    struct BlockingShutdown {
        lifecycle: crate::lifecycle::Lifecycle,
        shutdown_calls: AtomicUsize,
        calls: AtomicUsize,
        entered: tokio::sync::Semaphore,
        release: tokio::sync::Semaphore,
    }

    #[async_trait::async_trait]
    impl crate::ports::Executor for BlockingShutdown {
        fn is_ready(&self) -> bool {
            true
        }

        async fn shutdown(&self) -> Result<(), EngineError> {
            self.shutdown_calls.fetch_add(1, Ordering::AcqRel);
            crate::lifecycle::shutdown_workers(
                &self.lifecycle,
                [async {
                    self.calls.fetch_add(1, Ordering::AcqRel);
                    self.entered.add_permits(1);
                    self.release
                        .acquire()
                        .await
                        .map_err(|error| EngineError::Internal(error.to_string()))?
                        .forget();
                    Ok(())
                }],
            )
            .await
        }
    }

    #[async_trait::async_trait]
    impl crate::ports::GenerationExecutor for BlockingShutdown {
        fn context_window(&self) -> usize {
            32
        }

        async fn generate(
            &self,
            _: crate::request::GenerateInput,
            _: crate::request::RequestContext,
            _: tokio_util::sync::CancellationToken,
        ) -> Result<GenerationStream, EngineError> {
            Err(EngineError::Unsupported("test executor".into()))
        }
    }

    #[tokio::test]
    async fn concurrent_shutdown_callers_wait_for_the_same_executor_drain() {
        let executor = Arc::new(BlockingShutdown {
            lifecycle: crate::lifecycle::Lifecycle::new(),
            shutdown_calls: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
            entered: tokio::sync::Semaphore::new(0),
            release: tokio::sync::Semaphore::new(0),
        });
        let engine = Arc::new(crate::engine::test_support::engine(
            crate::EngineConfig::default(),
            executor.clone(),
        ));

        let first_engine = Arc::clone(&engine);
        let first = tokio::spawn(async move { first_engine.shutdown().await });
        executor.entered.acquire().await.unwrap().forget();
        let second_engine = Arc::clone(&engine);
        let second = tokio::spawn(async move { second_engine.shutdown().await });
        tokio::task::yield_now().await;
        assert_eq!(executor.calls.load(Ordering::Acquire), 1);

        executor.release.add_permits(1);
        tokio::time::timeout(std::time::Duration::from_secs(5), first)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), second)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(executor.shutdown_calls.load(Ordering::Acquire), 1);
        assert_eq!(executor.calls.load(Ordering::Acquire), 1);

        engine.shutdown().await.unwrap();
        assert_eq!(executor.shutdown_calls.load(Ordering::Acquire), 1);
    }
}
