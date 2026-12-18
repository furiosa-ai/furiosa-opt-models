//! Dispatch validated service requests to their model task executors.

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use futures_util::StreamExt;
use tokio::{
    sync::{Semaphore, mpsc},
    task::JoinSet,
};
use tokio_util::sync::CancellationToken;

use crate::{
    RequestId,
    api::http,
    catalog::TaskKind,
    config::ChatToolParser,
    error::ServeError,
    lifecycle::join_shutdowns,
    media::MediaUrlFetcher,
    scheduling::admission::{
        preflight_classification, preflight_embedding, preflight_encode, preflight_generation,
        preflight_rerank, preflight_video_generation,
    },
    types::{
        ClassificationInput, ClassificationResponse, EmbeddingInput, EmbeddingResponse,
        EncodeInput, EncodeResponse, GenerateInput, GenerationEvent, RequestMetadata, RerankInput,
        RerankResponse, ServiceRequest, ServiceResponse, VideoGenerationInput,
        VideoGenerationResponse,
    },
};

use super::{GenerationStream, ServeEngine, TaskExecutors};

impl ServeEngine {
    pub async fn generate(
        &self,
        request: ServiceRequest<GenerateInput>,
        cancel: CancellationToken,
    ) -> Result<GenerationStream, ServeError> {
        self.ensure_accepting()?;
        let (alias, metadata, input) = request.into_parts();
        let model = alias.as_str();
        if !self
            .inner
            .config
            .models
            .iter()
            .any(|entry| entry.alias == model)
        {
            return Err(ServeError::NotFound(model.to_owned()));
        }
        preflight_generation(&input, &self.inner.config.limits)?;
        self.inner
            .catalog
            .require_task(&model, TaskKind::Generate)?;
        let executor = self.inner.executors.get(model).ok_or_else(|| {
            ServeError::ModelUnavailable(format!("model {:?} has no loaded execution group", model))
        })?;
        let executor = executor.generation().ok_or_else(|| {
            ServeError::ModelUnavailable(format!(
                "model {:?} has no loaded generation executor",
                model
            ))
        })?;
        executor
            .generate(input, metadata.into_context(), cancel)
            .await
    }

    /// Run one prompt as independent completions and merge their choice-indexed events.
    pub async fn generate_choices(
        &self,
        request: ServiceRequest<GenerateInput>,
        choices: usize,
        cancel: CancellationToken,
    ) -> Result<GenerationStream, ServeError> {
        self.ensure_accepting()?;
        if choices == 0 {
            return Err(ServeError::InvalidRequest(
                "n must be greater than zero".into(),
            ));
        }
        if choices > self.inner.config.limits.max_choices {
            return Err(ServeError::Capacity(format!(
                "n exceeds configured max_choices ({})",
                self.inner.config.limits.max_choices
            )));
        }
        if choices == 1 {
            return self.generate(request, cancel).await;
        }

        let (alias, mut metadata, input) = request.into_parts();
        let response_id = metadata.ensure_id().clone();
        let model = alias.as_str();
        if !self
            .inner
            .config
            .models
            .iter()
            .any(|entry| entry.alias == model)
        {
            return Err(ServeError::NotFound(model.to_owned()));
        }
        preflight_generation(&input, &self.inner.config.limits)?;
        self.inner.catalog.require_task(model, TaskKind::Generate)?;
        let executor = self
            .inner
            .executors
            .get(model)
            .and_then(TaskExecutors::generation)
            .ok_or_else(|| {
                ServeError::ModelUnavailable(format!(
                    "model {model:?} has no loaded generation executor"
                ))
            })?;
        if !executor.supports_choice_fanout() {
            return Err(ServeError::Unsupported(format!(
                "model {model:?} does not support independent choice fan-out"
            )));
        }

        let requests = build_choice_requests(alias.as_str(), input, metadata, choices)?;

        let (sender, receiver) = mpsc::channel(16);
        let engine = self.clone();
        let child_cancel = cancel.clone();
        tokio::spawn(async move {
            merge_choice_streams(
                engine,
                requests,
                (0..choices).collect(),
                (0..choices).collect(),
                vec![0; choices],
                response_id,
                child_cancel,
                sender,
            )
            .await;
        });
        let stream = async_stream::stream! {
            let _cancel_on_drop = cancel.drop_guard();
            let mut receiver = receiver;
            while let Some(event) = receiver.recv().await {
                yield event;
            }
        };
        Ok(Box::pin(stream))
    }

    pub(crate) fn validate_prompt_batch_bounds(
        &self,
        prompt_count: usize,
        choices_per_prompt: usize,
    ) -> Result<usize, ServeError> {
        if prompt_count == 0 {
            return Err(ServeError::InvalidRequest(
                "prompt batch must contain at least one prompt".into(),
            ));
        }
        if choices_per_prompt == 0 {
            return Err(ServeError::InvalidRequest(
                "n must be greater than zero".into(),
            ));
        }
        if prompt_count > self.inner.config.limits.max_batch_items {
            return Err(ServeError::Capacity(format!(
                "prompt batch has {prompt_count} items; configured batch-item bound is {}",
                self.inner.config.limits.max_batch_items
            )));
        }
        let output_count = prompt_count
            .checked_mul(choices_per_prompt)
            .ok_or_else(|| ServeError::Capacity("prompt batch choice count overflows".into()))?;
        if output_count > self.inner.config.limits.max_choices {
            return Err(ServeError::Capacity(format!(
                "prompt batch produces {output_count} choices; configured max_choices is {}",
                self.inner.config.limits.max_choices
            )));
        }
        Ok(output_count)
    }

    /// Run a bounded prompt batch as independent completions with flattened choice indexes.
    pub(crate) async fn generate_prompt_batch(
        &self,
        model: String,
        prompts: Vec<GenerateInput>,
        metadata: RequestMetadata,
        choices_per_prompt: usize,
        cancel: CancellationToken,
    ) -> Result<GenerationStream, ServeError> {
        self.ensure_accepting()?;
        let output_count = self.validate_prompt_batch_bounds(prompts.len(), choices_per_prompt)?;
        if prompts.len() == 1 {
            return self
                .generate_choices(
                    ServiceRequest::new(model, prompts.into_iter().next().unwrap())?
                        .with_metadata(metadata),
                    choices_per_prompt,
                    cancel,
                )
                .await;
        }

        if !self
            .inner
            .config
            .models
            .iter()
            .any(|entry| entry.alias == model)
        {
            return Err(ServeError::NotFound(model));
        }
        for prompt in &prompts {
            preflight_generation(prompt, &self.inner.config.limits)?;
        }
        self.inner
            .catalog
            .require_task(&model, TaskKind::Generate)?;
        let executor = self
            .inner
            .executors
            .get(&model)
            .and_then(TaskExecutors::generation)
            .ok_or_else(|| {
                ServeError::ModelUnavailable(format!(
                    "model {model:?} has no loaded generation executor"
                ))
            })?;
        if choices_per_prompt > 1 && !executor.supports_choice_fanout() {
            return Err(ServeError::Unsupported(format!(
                "model {model:?} does not support independent choice fan-out"
            )));
        }

        let mut metadata = metadata;
        let response_id = metadata.ensure_id().clone();
        let mut requests = Vec::with_capacity(output_count);
        let mut expected_choice_by_request = Vec::with_capacity(output_count);
        let mut output_choice_by_request = Vec::with_capacity(output_count);
        let mut prompt_group_by_request = Vec::with_capacity(output_count);
        for (prompt_index, input) in prompts.into_iter().enumerate() {
            let prompt_id = RequestId::new();
            for choice_index in 0..choices_per_prompt {
                let index = prompt_index * choices_per_prompt + choice_index;
                requests.push(
                    ServiceRequest::new(model.clone(), input.clone())?.with_metadata(
                        metadata
                            .clone()
                            .with_id(prompt_id.clone())
                            .with_choice_index(choice_index),
                    ),
                );
                expected_choice_by_request.push(choice_index);
                output_choice_by_request.push(index);
                prompt_group_by_request.push(prompt_index);
            }
        }

        let (sender, receiver) = mpsc::channel(16);
        let engine = self.clone();
        let child_cancel = cancel.clone();
        tokio::spawn(async move {
            merge_choice_streams(
                engine,
                requests,
                expected_choice_by_request,
                output_choice_by_request,
                prompt_group_by_request,
                response_id,
                child_cancel,
                sender,
            )
            .await;
        });
        let stream = async_stream::stream! {
            let _cancel_on_drop = cancel.drop_guard();
            let mut receiver = receiver;
            while let Some(event) = receiver.recv().await {
                yield event;
            }
        };
        Ok(Box::pin(stream))
    }

    pub async fn embed(
        &self,
        request: ServiceRequest<EmbeddingInput>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<EmbeddingResponse>, ServeError> {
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
    ) -> Result<ServiceResponse<EmbeddingResponse>, ServeError> {
        self.ensure_accepting()?;
        let (alias, metadata, input) = request.into_parts();
        let model = alias.as_str();
        preflight_embedding(&input, &self.inner.config.limits)?;
        self.inner.catalog.require_task(&model, TaskKind::Embed)?;
        let executors = self.inner.executors.get(model).ok_or_else(|| {
            ServeError::ModelUnavailable(format!("model {:?} has no loaded execution group", model))
        })?;
        let executor = executors.embedding().ok_or_else(|| {
            ServeError::ModelUnavailable(format!(
                "model {:?} has no loaded embedding executor",
                model
            ))
        })?;
        let response = executor
            .embed(input, metadata.into_context(), cancel)
            .await?;
        Ok(ServiceResponse::new(alias, response))
    }

    /// Score one query against its candidate documents without entering token scheduling.
    pub async fn rerank(
        &self,
        request: ServiceRequest<RerankInput>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<RerankResponse>, ServeError> {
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
    ) -> Result<ServiceResponse<RerankResponse>, ServeError> {
        self.ensure_accepting()?;
        let (alias, metadata, input) = request.into_parts();
        let model = alias.as_str();
        preflight_rerank(&input, &self.inner.config.limits)?;
        self.inner.catalog.require_task(&model, TaskKind::Rerank)?;
        let document_count = input.documents().len();
        let top_n = input.top_n();
        let executors = self.inner.executors.get(model).ok_or_else(|| {
            ServeError::ModelUnavailable(format!("model {model:?} has no loaded execution group"))
        })?;
        let executor = executors.reranking().ok_or_else(|| {
            ServeError::ModelUnavailable(format!("model {model:?} has no reranking executor"))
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
    ) -> Result<ServiceResponse<ClassificationResponse>, ServeError> {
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
    ) -> Result<ServiceResponse<ClassificationResponse>, ServeError> {
        self.ensure_accepting()?;
        let (alias, metadata, input) = request.into_parts();
        let model = alias.as_str();
        preflight_classification(&input, &self.inner.config.limits)?;
        self.inner
            .catalog
            .require_task(&model, TaskKind::Classify)?;
        let input_count = input.inputs().len();
        let use_activation = input.use_activation();
        let executors = self.inner.executors.get(model).ok_or_else(|| {
            ServeError::ModelUnavailable(format!("model {model:?} has no loaded execution group"))
        })?;
        let executor = executors.classification().ok_or_else(|| {
            ServeError::ModelUnavailable(format!("model {model:?} has no classifier executor"))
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
    ) -> Result<ServiceResponse<EncodeResponse>, ServeError> {
        let started = Instant::now();
        let result = self.encode_inner(request, cancel).await;
        record_task_outcome("encode", started, &result);
        result
    }

    async fn encode_inner(
        &self,
        request: ServiceRequest<EncodeInput>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<EncodeResponse>, ServeError> {
        self.ensure_accepting()?;
        let (alias, metadata, input) = request.into_parts();
        let model = alias.as_str();
        preflight_encode(&input, &self.inner.config.limits)?;
        self.inner.catalog.require_task(&model, TaskKind::Encode)?;
        let executors = self.inner.executors.get(model).ok_or_else(|| {
            ServeError::ModelUnavailable(format!("model {:?} has no loaded execution group", model))
        })?;
        let executor = executors.encoding().ok_or_else(|| {
            ServeError::ModelUnavailable(format!("model {:?} has no media encoder executor", model))
        })?;
        let response = executor
            .encode(input, metadata.into_context(), cancel)
            .await?;
        Ok(ServiceResponse::new(alias, response))
    }

    /// Generate the fixed MP4 artifact through a pipeline executor, outside the token scheduler.
    pub async fn generate_video(
        &self,
        request: ServiceRequest<VideoGenerationInput>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<VideoGenerationResponse>, ServeError> {
        let started = Instant::now();
        let result = self.generate_video_inner(request, cancel).await;
        record_task_outcome("video_generation", started, &result);
        result
    }

    async fn generate_video_inner(
        &self,
        request: ServiceRequest<VideoGenerationInput>,
        cancel: CancellationToken,
    ) -> Result<ServiceResponse<VideoGenerationResponse>, ServeError> {
        self.ensure_accepting()?;
        let (alias, metadata, input) = request.into_parts();
        let model = alias.as_str();
        preflight_video_generation(&input, &self.inner.config.limits)?;
        self.inner
            .catalog
            .require_task(&model, TaskKind::Pipeline)?;
        let executors = self.inner.executors.get(model).ok_or_else(|| {
            ServeError::ModelUnavailable(format!("model {model:?} has no loaded execution group"))
        })?;
        let executor = executors.video_generation().ok_or_else(|| {
            ServeError::ModelUnavailable(format!("model {model:?} has no pipeline executor"))
        })?;
        let response = executor
            .generate_video(input, metadata.into_context(), cancel)
            .await?;
        response.validate()?;
        Ok(ServiceResponse::new(alias, response))
    }

    pub(crate) fn model_aliases(&self) -> impl Iterator<Item = &str> + '_ {
        self.inner
            .catalog
            .manifests()
            .map(|manifest| manifest.alias.as_str())
    }

    pub(crate) fn max_media_bytes(&self) -> usize {
        self.inner.config.limits.input.max_media_bytes
    }

    pub(crate) fn media_url_fetcher(
        &self,
        alias: &str,
    ) -> Result<Option<MediaUrlFetcher>, ServeError> {
        if !self
            .inner
            .config
            .models
            .iter()
            .any(|model| model.alias == alias)
        {
            return Err(ServeError::NotFound(alias.to_owned()));
        }
        Ok(self.inner.media_url_fetchers.get(alias).cloned())
    }

    pub(crate) fn chat_tool_parser(
        &self,
        alias: &str,
    ) -> Result<Option<ChatToolParser>, ServeError> {
        self.inner
            .config
            .models
            .iter()
            .find(|model| model.alias == alias)
            .map(|model| model.tool_parser)
            .ok_or_else(|| ServeError::NotFound(alias.to_owned()))
    }

    pub async fn serve(self) -> Result<(), ServeError> {
        let config = http::HttpServerConfig {
            bind: self.inner.config.bind,
            max_request_bytes: self.inner.config.limits.max_request_bytes,
            api_key_env: self.inner.config.api_key_env.clone(),
        };
        let server_result = http::serve(self.clone(), config).await;
        let shutdown_result = self.shutdown().await;
        server_result?;
        shutdown_result
    }

    /// Stop new requests, then drain every registered executor before returning.
    pub async fn shutdown(&self) -> Result<(), ServeError> {
        let mut complete = self.inner.shutdown_complete.lock().await;
        if *complete {
            return Ok(());
        }
        self.inner.accepting.store(false, Ordering::Release);
        let results =
            join_shutdowns(self.inner.executors.values().map(TaskExecutors::shutdown)).await;
        results.into_iter().collect::<Result<(), _>>()?;
        *complete = true;
        Ok(())
    }

    fn ensure_accepting(&self) -> Result<(), ServeError> {
        if self.inner.accepting.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(ServeError::ModelUnavailable(
                "serving engine is shutting down".into(),
            ))
        }
    }

    pub(crate) fn is_ready(&self) -> bool {
        !self.inner.config.models.is_empty()
            && self.inner.config.models.iter().all(|model| {
                self.inner
                    .executors
                    .get(&model.alias)
                    .is_some_and(TaskExecutors::is_ready)
            })
    }
}

fn record_task_outcome<T>(task: &'static str, started: Instant, result: &Result<T, ServeError>) {
    let outcome = match result {
        Ok(_) => "success",
        Err(ServeError::InvalidRequest(_)) => "invalid_request",
        Err(ServeError::Unsupported(_)) => "unsupported",
        Err(ServeError::RequestTooLarge(_)) => "request_too_large",
        Err(ServeError::Capacity(_)) => "capacity",
        Err(ServeError::Timeout) => "timeout",
        Err(ServeError::Cancelled) => "cancelled",
        Err(ServeError::NotFound(_)) => "not_found",
        Err(ServeError::ModelUnavailable(_)) => "unavailable",
        Err(_) => "failed",
    };
    metrics::counter!("opt_serve_task_outcomes_total", "task" => task, "outcome" => outcome)
        .increment(1);
    metrics::histogram!(
        "opt_serve_non_stream_task_duration_seconds",
        "task" => task,
        "outcome" => outcome,
    )
    .record(started.elapsed().as_secs_f64());
}

pub(crate) fn record_task_input_tokens(task: &'static str, prompt_tokens: usize) {
    metrics::counter!("opt_serve_task_input_tokens_total", "task" => task)
        .increment(prompt_tokens as u64);
}

/// Merge child generations, remap local choice indexes, and count each prompt once.
async fn merge_choice_streams(
    engine: ServeEngine,
    requests: Vec<ServiceRequest<GenerateInput>>,
    expected_choice_by_request: Vec<usize>,
    output_choice_by_request: Vec<usize>,
    prompt_group_by_request: Vec<usize>,
    response_id: RequestId,
    cancel: CancellationToken,
    events: mpsc::Sender<Result<GenerationEvent, ServeError>>,
) {
    if requests.len() != expected_choice_by_request.len()
        || requests.len() != output_choice_by_request.len()
        || requests.len() != prompt_group_by_request.len()
    {
        let _ = events
            .send(Err(ServeError::Internal(
                "choice merge metadata does not match request count".into(),
            )))
            .await;
        return;
    }
    let mut tasks = JoinSet::new();
    let started = Arc::new(AtomicBool::new(false));
    let submit_slots = Arc::new(Semaphore::new(crate::execution::GROUP_QUEUE_CAP));
    let request_count = requests.len();
    for (request_index, request) in requests.into_iter().enumerate() {
        let engine = engine.clone();
        let cancel = cancel.clone();
        let events = events.clone();
        let started = started.clone();
        let submit_slots = submit_slots.clone();
        let response_id = response_id.clone();
        let expected_choice = expected_choice_by_request[request_index];
        let output_choice = output_choice_by_request[request_index];
        tasks.spawn(async move {
            let submit_permit = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(ServeError::Cancelled),
                permit = submit_slots.acquire_owned() => {
                    permit.map_err(|_| ServeError::Cancelled)?
                }
            };
            let mut stream = engine.generate(request, cancel.clone()).await?;
            drop(submit_permit);
            let mut child_started = false;
            let mut child_finished = false;
            let mut usage = None;
            while let Some(item) = stream.next().await {
                match item? {
                    GenerationEvent::Started { .. } => {
                        if std::mem::replace(&mut child_started, true)
                            || child_finished
                            || usage.is_some()
                        {
                            return Err(ServeError::Internal(format!(
                                "request {request_index} emitted started out of order"
                            )));
                        }
                        if !started.swap(true, Ordering::AcqRel) {
                            events
                                .send(Ok(GenerationEvent::Started {
                                    id: response_id.clone(),
                                }))
                                .await
                                .map_err(|_| ServeError::Cancelled)?;
                        }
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
                            return Err(ServeError::Internal(format!(
                                "request {request_index} emitted usage out of order or more than once"
                            )));
                        }
                    }
                    mut event => {
                        if !child_started || child_finished || usage.is_some() {
                            return Err(ServeError::Internal(format!(
                                "request {request_index} emitted output out of order"
                            )));
                        }
                        let event_choice = match &mut event {
                            GenerationEvent::Delta { choice, .. }
                            | GenerationEvent::PromptLogprobs { choice, .. }
                            | GenerationEvent::MediaDelta { choice, .. } => {
                                let event_choice = *choice;
                                *choice = output_choice;
                                event_choice
                            }
                            GenerationEvent::Finished { choice, .. } => {
                                child_finished = true;
                                let event_choice = *choice;
                                *choice = output_choice;
                                event_choice
                            }
                            GenerationEvent::Started { .. } | GenerationEvent::Usage { .. } => {
                                unreachable!("handled above")
                            }
                        };
                        if event_choice != expected_choice {
                            return Err(ServeError::Internal(format!(
                                "request {request_index} executor emitted choice {event_choice}; expected {expected_choice}"
                            )));
                        }
                        events
                            .send(Ok(event))
                            .await
                            .map_err(|_| ServeError::Cancelled)?;
                    }
                }
            }
            if !child_started || !child_finished {
                return Err(ServeError::Internal(format!(
                    "request {request_index} ended without start and finish events"
                )));
            }
            let usage = usage.ok_or_else(|| {
                ServeError::Internal(format!("request {request_index} ended without usage"))
            })?;
            Ok::<_, ServeError>((request_index, usage))
        });
    }

    let mut usage_by_request = vec![None; request_count];
    let mut failure = None;
    while let Some(result) = tasks.join_next().await {
        match result {
            Ok(Ok((request_index, usage))) => usage_by_request[request_index] = Some(usage),
            Ok(Err(error)) => {
                failure = Some(error);
                break;
            }
            Err(error) => {
                failure = Some(ServeError::Internal(format!(
                    "choice generation task failed: {error}"
                )));
                break;
            }
        }
    }
    if let Some(error) = failure {
        cancel.cancel();
        tasks.abort_all();
        while tasks.join_next().await.is_some() {}
        let _ = events.send(Err(error)).await;
        return;
    }

    let mut usage_by_prompt = BTreeMap::<usize, (usize, usize)>::new();
    let mut prompt_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;
    for (request_index, usage) in usage_by_request.into_iter().enumerate() {
        let Some((choice_prompt_tokens, choice_cached_tokens, choice_completion_tokens)) = usage
        else {
            let _ = events
                .send(Err(ServeError::Internal(format!(
                    "request {request_index} completed without usage"
                ))))
                .await;
            return;
        };
        let Some(&prompt_group) = prompt_group_by_request.get(request_index) else {
            let _ = events
                .send(Err(ServeError::Internal(
                    "request has no prompt usage group".into(),
                )))
                .await;
            return;
        };
        if let Some((group_prompt_tokens, _)) = usage_by_prompt.get(&prompt_group) {
            if *group_prompt_tokens != choice_prompt_tokens {
                let _ = events
                    .send(Err(ServeError::Internal(format!(
                        "choices for prompt {prompt_group} reported different prompt token counts"
                    ))))
                    .await;
                return;
            }
        } else {
            let Some(total) = prompt_tokens.checked_add(choice_prompt_tokens) else {
                let _ = events
                    .send(Err(ServeError::Internal(
                        "prompt token total overflows".into(),
                    )))
                    .await;
                return;
            };
            prompt_tokens = total;
            let Some(total) = cached_tokens.checked_add(choice_cached_tokens) else {
                let _ = events
                    .send(Err(ServeError::Internal(
                        "cached prompt token total overflows".into(),
                    )))
                    .await;
                return;
            };
            cached_tokens = total;
            usage_by_prompt.insert(prompt_group, (choice_prompt_tokens, choice_cached_tokens));
        }
        let Some(total) = completion_tokens.checked_add(choice_completion_tokens) else {
            let _ = events
                .send(Err(ServeError::Internal(
                    "completion token total overflows".into(),
                )))
                .await;
            return;
        };
        completion_tokens = total;
    }
    let _ = events
        .send(Ok(GenerationEvent::Usage {
            prompt_tokens,
            cached_tokens,
            completion_tokens,
        }))
        .await;
}

fn build_choice_requests(
    model: &str,
    input: GenerateInput,
    metadata: crate::types::RequestMetadata,
    choices: usize,
) -> Result<Vec<ServiceRequest<GenerateInput>>, ServeError> {
    (0..choices)
        .map(|choice| {
            Ok(ServiceRequest::new(model.to_owned(), input.clone())?
                .with_metadata(metadata.clone().with_choice_index(choice)))
        })
        .collect()
}

#[cfg(test)]
mod choice_fanout_tests {
    use super::*;
    use crate::types::{Prompt, SamplingConfig};

    #[test]
    fn choice_requests_keep_parent_id_and_assign_stable_distinct_indices() {
        let request_id = RequestId::new();
        let expected_id = request_id.as_str().to_owned();
        let metadata = crate::types::RequestMetadata::default().with_id(request_id);
        let input = GenerateInput::new(
            Prompt::Text("one shared prompt".into()),
            4,
            SamplingConfig::default(),
        )
        .unwrap();

        let requests = build_choice_requests("model", input, metadata, 3).unwrap();
        assert_eq!(requests.len(), 3);

        for (expected_index, request) in requests.into_iter().enumerate() {
            let (_, metadata, _) = request.into_parts();
            let context = metadata.into_context();
            assert_eq!(context.choice_index(), expected_index);
            assert_eq!(context.id().as_str(), expected_id);
        }
    }
}
