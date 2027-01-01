//! Dispatch validated service requests to their model task executors.

use crate::metrics::{record_task_input_tokens, record_task_outcome};

use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::Ordering},
    time::Instant,
};

use futures_util::StreamExt;
use tokio::{sync::mpsc, task::JoinSet};
use tokio_util::sync::CancellationToken;

use crate::{
    RequestId,
    config::ChatToolParser,
    error::ServeError,
    request::{
        ClassificationInput, ClassificationResponse, EmbeddingInput, EmbeddingResponse,
        EncodeInput, EncodeResponse, GenerateInput, GenerationEvent, RequestMetadata, RerankInput,
        RerankResponse, ServiceRequest, ServiceResponse, VideoGenerationInput,
        VideoGenerationResponse,
    },
    scheduling::{
        preflight_classification, preflight_embedding, preflight_encode, preflight_generation,
        preflight_rerank, preflight_video_generation,
    },
};

use super::{GenerationStream, ServingEngine, TaskExecutors};

struct ChoiceGenerationRequest {
    request: ServiceRequest<GenerateInput>,
    expected_choice: usize,
    output_choice: usize,
    prompt_group: usize,
}

impl ServingEngine {
    pub(super) fn executors(&self, alias: &str) -> Result<&TaskExecutors, ServeError> {
        self.executors
            .get(alias)
            .ok_or_else(|| ServeError::NotFound(alias.to_owned()))
    }

    pub async fn generate(
        &self,
        request: ServiceRequest<GenerateInput>,
        cancel: CancellationToken,
    ) -> Result<GenerationStream, ServeError> {
        self.ensure_accepting()?;
        let (alias, metadata, input) = request.into_parts();
        let model = alias.as_str();
        let executors = self.executors(&model)?;
        preflight_generation(&input, &self.config.limits().input)?;
        let executor = executors.generation().ok_or_else(|| {
            ServeError::Unsupported(format!("model {:?} does not support generation", model))
        })?;
        executor
            .generate(input, metadata.into_context(), cancel)
            .await
    }

    /// Run one prompt as independent completions and merge their choice-indexed events.
    pub async fn generate_choices(
        self: Arc<Self>,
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
        if choices > self.config.limits().max_choices {
            return Err(ServeError::Capacity(format!(
                "n exceeds configured max_choices ({})",
                self.config.limits().max_choices
            )));
        }
        if choices == 1 {
            return self.generate(request, cancel).await;
        }

        let (alias, mut metadata, input) = request.into_parts();
        let response_id = metadata.ensure_id().clone();
        let model = alias.as_str();
        let executors = self.executors(&model)?;
        preflight_generation(&input, &self.config.limits().input)?;
        let executor = executors.generation().ok_or_else(|| {
            ServeError::Unsupported(format!("model {model:?} does not support generation"))
        })?;
        if !executor.supports_choice_fanout() {
            return Err(ServeError::Unsupported(format!(
                "model {model:?} does not support independent choice fan-out"
            )));
        }

        let requests = build_choice_requests(alias.as_str(), input, metadata, choices)?;

        let engine = self;
        Ok(fanout_stream(cancel, move |child_cancel, sender| {
            merge_choice_streams(engine, requests, response_id, child_cancel, sender)
        }))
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
        if prompt_count > self.config.limits().max_batch_items {
            return Err(ServeError::Capacity(format!(
                "prompt batch has {prompt_count} items; configured batch-item bound is {}",
                self.config.limits().max_batch_items
            )));
        }
        let output_count = prompt_count
            .checked_mul(choices_per_prompt)
            .ok_or_else(|| ServeError::Capacity("prompt batch choice count overflows".into()))?;
        if output_count > self.config.limits().max_choices {
            return Err(ServeError::Capacity(format!(
                "prompt batch produces {output_count} choices; configured max_choices is {}",
                self.config.limits().max_choices
            )));
        }
        Ok(output_count)
    }

    /// Run a bounded prompt batch as independent completions with flattened choice indexes.
    pub(crate) async fn generate_prompt_batch(
        self: Arc<Self>,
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

        let executors = self.executors(&model)?;
        for prompt in &prompts {
            preflight_generation(prompt, &self.config.limits().input)?;
        }
        let executor = executors.generation().ok_or_else(|| {
            ServeError::Unsupported(format!("model {model:?} does not support generation"))
        })?;
        if choices_per_prompt > 1 && !executor.supports_choice_fanout() {
            return Err(ServeError::Unsupported(format!(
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

        let engine = self;
        Ok(fanout_stream(cancel, move |child_cancel, sender| {
            merge_choice_streams(engine, requests, response_id, child_cancel, sender)
        }))
    }

    /// Pool validated native hidden rows into sequence or token embeddings.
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
        preflight_embedding(&input, self.config.limits())?;
        let count = input.count();
        let executors = self.executors(model)?;
        let executor = executors.embedding().ok_or_else(|| {
            ServeError::Unsupported(format!("model {model:?} does not support embeddings"))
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
            return Err(ServeError::Device(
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
        preflight_rerank(&input, self.config.limits())?;
        let document_count = input.documents().len();
        let top_n = input.top_n();
        let executors = self.executors(model)?;
        let executor = executors.reranking().ok_or_else(|| {
            ServeError::Unsupported(format!("model {model:?} does not support reranking"))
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
        preflight_classification(&input, self.config.limits())?;
        let input_count = input.inputs().len();
        let use_activation = input.use_activation();
        let executors = self.executors(model)?;
        let executor = executors.classification().ok_or_else(|| {
            ServeError::Unsupported(format!("model {model:?} does not support classification"))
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
        preflight_encode(&input, self.config.limits())?;
        let executors = self.executors(model)?;
        let executor = executors.encoding().ok_or_else(|| {
            ServeError::Unsupported(format!("model {model:?} does not support media encoding"))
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
        preflight_video_generation(&input, self.config.limits())?;
        let executors = self.executors(model)?;
        let executor = executors.video_generation().ok_or_else(|| {
            ServeError::Unsupported(format!("model {model:?} does not support video generation"))
        })?;
        let response = executor
            .generate_video(input, metadata.into_context(), cancel)
            .await?;
        response.validate()?;
        Ok(ServiceResponse::new(alias, response))
    }

    pub(crate) fn model_aliases(&self) -> impl Iterator<Item = &str> + '_ {
        self.executors.keys().map(String::as_str)
    }

    pub(crate) fn chat_tool_parser(
        &self,
        alias: &str,
    ) -> Result<Option<ChatToolParser>, ServeError> {
        self.config
            .models()
            .iter()
            .find(|model| model.alias == alias)
            .map(|model| model.tool_parser)
            .ok_or_else(|| ServeError::NotFound(alias.to_owned()))
    }

    pub(crate) fn reasoning_parser(
        &self,
        alias: &str,
    ) -> Result<Option<crate::profiles::ReasoningParser>, ServeError> {
        self.config
            .models()
            .iter()
            .find(|model| model.alias == alias)
            .map(|model| model.reasoning_parser)
            .ok_or_else(|| ServeError::NotFound(alias.to_owned()))
    }
    /// Stop new requests, then drain every registered executor before returning.
    pub async fn shutdown(&self) -> Result<(), ServeError> {
        crate::lifecycle::shutdown_workers(
            &self.accepting,
            &self.shutdown_complete,
            self.executors.values().map(TaskExecutors::shutdown),
        )
        .await
    }

    fn ensure_accepting(&self) -> Result<(), ServeError> {
        if self.accepting.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(ServeError::ModelUnavailable(
                "serving engine is shutting down".into(),
            ))
        }
    }

    pub(crate) fn is_ready(&self) -> bool {
        self.accepting.load(Ordering::Acquire)
            && !self.config.models().is_empty()
            && self.config.models().iter().all(|model| {
                self.executors
                    .get(&model.alias)
                    .is_some_and(TaskExecutors::is_ready)
            })
    }
}

/// Give a fan-out coordinator an isolated child token and expose its bounded event buffer as a
/// caller-owned stream. Dropping the stream cancels the parent request; an internal child error
/// remains deliverable through the buffer instead of cancelling its own response path.
fn fanout_stream<F, Fut>(cancel: CancellationToken, run: F) -> GenerationStream
where
    F: FnOnce(CancellationToken, mpsc::Sender<Result<GenerationEvent, ServeError>>) -> Fut
        + Send
        + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let (sender, receiver) = mpsc::channel(16);
    let response_cancel = cancel;
    let child_cancel = response_cancel.child_token();
    let task_cancel = response_cancel.clone();
    tokio::spawn(async move {
        let coordinator = run(child_cancel.clone(), sender);
        tokio::select! {
            biased;
            _ = task_cancel.cancelled() => {},
            _ = coordinator => {},
        }
    });
    let cancel_on_drop = response_cancel.drop_guard();
    let stream = async_stream::stream! {
        let _cancel_on_drop = cancel_on_drop;
        let mut receiver = receiver;
        while let Some(event) = receiver.recv().await {
            yield event;
        }
    };
    Box::pin(stream)
}

/// Merge child generations, remap local choice indexes, and count each prompt once.
async fn merge_choice_streams(
    engine: Arc<ServingEngine>,
    requests: Vec<ChoiceGenerationRequest>,
    response_id: RequestId,
    cancel: CancellationToken,
    events: mpsc::Sender<Result<GenerationEvent, ServeError>>,
) {
    let mut tasks = JoinSet::new();
    let started = Arc::new(tokio::sync::OnceCell::new());
    let request_count = requests.len();
    for (request_index, choice_request) in requests.into_iter().enumerate() {
        let ChoiceGenerationRequest {
            request,
            expected_choice,
            output_choice,
            prompt_group,
        } = choice_request;
        let engine = Arc::clone(&engine);
        // A completed stream drops its cancellation guard. Isolate that from siblings,
        // while cancellation of the parent request still reaches every choice.
        let cancel = cancel.child_token();
        let events = events.clone();
        let started = started.clone();
        let response_id = response_id.clone();
        tasks.spawn(async move {
            let mut stream = engine.generate(request, cancel.clone()).await?;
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
                        started.get_or_try_init(|| async {
                            events.send(Ok(GenerationEvent::Started { id: response_id.clone() }))
                                .await.map_err(|_| ServeError::Cancelled)
                        }).await?;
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
            Ok::<_, ServeError>((request_index, prompt_group, usage))
        });
    }

    let mut usage_by_request = vec![None; request_count];
    let mut failure = None;
    while let Some(result) = tasks.join_next().await {
        match result {
            Ok(Ok((request_index, prompt_group, usage))) => {
                usage_by_request[request_index] = Some((prompt_group, usage));
            }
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
        let Some((
            prompt_group,
            (choice_prompt_tokens, choice_cached_tokens, choice_completion_tokens),
        )) = usage
        else {
            let _ = events
                .send(Err(ServeError::Internal(format!(
                    "request {request_index} completed without usage"
                ))))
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
    metadata: crate::request::RequestMetadata,
    choices: usize,
) -> Result<Vec<ChoiceGenerationRequest>, ServeError> {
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
    use crate::request::{Prompt, SamplingConfig};

    #[test]
    fn choice_requests_keep_parent_id_and_assign_stable_distinct_indices() {
        let request_id = RequestId::new();
        let expected_id = request_id.as_str().to_owned();
        let metadata = crate::request::RequestMetadata::default().with_id(request_id);
        let input = GenerateInput::new(
            Prompt::Text("one shared prompt".into()),
            4,
            SamplingConfig::default(),
        )
        .unwrap();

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
        async fn shutdown(&self) -> Result<(), ServeError> {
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
        ) -> Result<GenerationStream, ServeError> {
            std::future::pending().await
        }
    }
    #[tokio::test]
    async fn dropping_unpolled_choice_and_prompt_batch_streams_cancels_the_parent() {
        let engine = Arc::new(crate::engine::test_support::engine(
            crate::ServingEngineConfig::default(),
            Arc::new(Pending),
        ));
        for batch in [false, true] {
            let cancel = CancellationToken::new();
            let input = GenerateInput::new(
                crate::Prompt::Text("hello".into()),
                1,
                crate::SamplingConfig::default(),
            )
            .unwrap();
            let stream = if batch {
                Arc::clone(&engine)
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
                Arc::clone(&engine)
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

        async fn shutdown(&self) -> Result<(), ServeError> {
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
        ) -> Result<GenerationStream, ServeError> {
            if context.choice_index() == 0 {
                let mut sibling_filled_buffer = self.sibling_filled_buffer.subscribe();
                while !*sibling_filled_buffer.borrow() {
                    sibling_filled_buffer.changed().await.unwrap();
                }
                return Err(ServeError::Device("choice failed".into()));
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
                        text: token.to_string(),
                    });
                }
                // Started plus these deltas fill the bounded response channel.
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
        let (sibling_filled_buffer, mut filled_buffer) = watch::channel(false);
        let executor = Arc::new(FailingChoice {
            sibling_filled_buffer,
        });
        let engine = Arc::new(crate::engine::test_support::engine(
            crate::ServingEngineConfig::default(),
            executor.clone(),
        ));
        let input = GenerateInput::new(
            crate::Prompt::Text("hello".into()),
            1,
            crate::SamplingConfig::default(),
        )
        .unwrap();
        let mut stream = engine
            .generate_choices(
                ServiceRequest::new("transport-fixture", input).unwrap(),
                2,
                CancellationToken::new(),
            )
            .await
            .unwrap();

        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            while !*filled_buffer.borrow() {
                filled_buffer.changed().await.unwrap();
            }
        })
        .await
        .expect("sibling should fill the response buffer");

        let mut error = None;
        while let Some(event) = stream.next().await {
            if let Err(next) = event {
                error = Some(next);
                break;
            }
        }
        assert!(matches!(error, Some(ServeError::Device(message)) if message == "choice failed"));
    }
}
