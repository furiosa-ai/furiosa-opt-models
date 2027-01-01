//! H3 pipeline execution for one serialized request per DP group.

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use async_trait::async_trait;
use furiosa_opt_std::prelude::Placement;
use futures_util::FutureExt;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use super::artifact;
use super::schedule::H3DenoiseSchedule;
use crate::{
    ServeError,
    checkpoint::CheckpointSnapshot,
    config::{ModelConfig, RequestLimits},
    execution::model::H3PipelineInstance,
    execution::model::H3PipelineLoadPlan,
    lifecycle::{check_lifecycle, shutdown_workers, wait_with_lifecycle},
    ports::{Executor, VideoGenerationExecutor},
    preprocessing::Processor,
    request::{RequestContext, VideoGenerationInput, VideoGenerationResponse},
    scheduling::{round_robin_healthy, workers_ready},
};

const H3_MAX_PROMPT_TOKENS: usize = 2048;

/// H3's fixed four-chip pipelines, with one active request per pipeline group.
pub(crate) struct H3VideoExecutor {
    alias: String,
    tea_cache: Option<crate::profiles::TeaCacheConfig>,
    workers: Vec<VideoGroupHandle>,
    next_group: AtomicUsize,
    processor: Arc<Processor>,
    input_limits: crate::config::InputLimits,
    accepting: Arc<AtomicBool>,
    shutdown_lock: tokio::sync::Mutex<crate::lifecycle::ShutdownState>,
}

struct VideoGroupHandle {
    alias: String,
    pipeline: Mutex<H3PipelineInstance>,
    healthy: AtomicBool,
}

impl VideoGroupHandle {
    async fn generate(
        &self,
        accepting: &AtomicBool,
        tokens: Vec<i32>,
        input: VideoGenerationInput,
        tea_cache: Option<crate::profiles::TeaCacheConfig>,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<VideoGenerationResponse, ServeError> {
        let deadline = context.deadline();
        let mut pipeline = wait_with_lifecycle(self.pipeline.lock(), &cancel, deadline).await?;
        if !accepting.load(Ordering::Acquire) || !self.healthy.load(Ordering::Acquire) {
            return Err(ServeError::ModelUnavailable(format!(
                "video pipeline for model {:?} stopped before accepting work",
                self.alias
            )));
        }
        match std::panic::AssertUnwindSafe(run_video_request(
            &mut pipeline,
            &tokens,
            &input,
            tea_cache.as_ref(),
            &context,
            &cancel,
        ))
        .catch_unwind()
        .await
        {
            Ok(result) => {
                if matches!(result, Err(ServeError::Device(_))) {
                    self.healthy.store(false, Ordering::Release);
                }
                result
            }
            Err(payload) => {
                self.healthy.store(false, Ordering::Release);
                let reason = panic_reason(payload.as_ref());
                Err(ServeError::Internal(format!(
                    "model {:?} H3 pipeline panicked: {reason}",
                    self.alias
                )))
            }
        }
    }

    async fn shutdown(&self) -> Result<(), ServeError> {
        drop(self.pipeline.lock().await);
        self.healthy.store(false, Ordering::Release);
        Ok(())
    }
}

impl H3VideoExecutor {
    pub(crate) async fn load(
        model: ModelConfig,
        snapshot: CheckpointSnapshot,
        limits: RequestLimits,
        mut devices: crate::devices::Devices,
    ) -> Result<(Arc<Self>, crate::devices::Devices), ServeError> {
        let placement = model.resolve_placement()?;
        let processor_snapshot = snapshot.clone();
        let processor = tokio::task::spawn_blocking(move || Processor::load(&processor_snapshot))
            .await
            .map_err(|error| ServeError::Internal(format!("H3 processor startup: {error}")))??;
        let mut input_limits = limits.input.clone();
        input_limits.max_prompt_tokens = input_limits.max_prompt_tokens.min(H3_MAX_PROMPT_TOKENS);

        let accepting = Arc::new(AtomicBool::new(true));
        let mut workers = Vec::with_capacity(model.data_parallel);
        for group in 0..model.data_parallel {
            let group_chips = placement.group_chips(group)?.to_vec();
            let plan_snapshot = snapshot.clone();
            let plan_placement = Placement {
                chips: group_chips.clone(),
                pes: 0..8,
            };
            let plan = tokio::task::spawn_blocking(move || {
                H3PipelineLoadPlan::resolve(&plan_snapshot, plan_placement)
            })
            .await
            .map_err(|error| ServeError::Internal(format!("H3 plan task: {error}")))??;
            let (pipeline, remaining_devices) = match plan.load(devices).await {
                Ok(loaded) => loaded,
                Err(error) => {
                    let _ = futures_util::future::join_all(
                        workers.iter().map(VideoGroupHandle::shutdown),
                    )
                    .await;
                    return Err(ServeError::ModelUnavailable(format!(
                        "model {:?} H3 DP group {group}: {error}",
                        model.alias
                    )));
                }
            };
            devices = remaining_devices;
            workers.push(VideoGroupHandle {
                alias: model.alias.clone(),
                pipeline: Mutex::new(pipeline),
                healthy: AtomicBool::new(true),
            });
        }

        Ok((
            Arc::new(Self {
                alias: model.alias,
                tea_cache: model.tea_cache,
                workers,
                next_group: AtomicUsize::new(0),
                processor: Arc::new(processor),
                input_limits,
                accepting,
                shutdown_lock: tokio::sync::Mutex::new(crate::lifecycle::ShutdownState::Running),
            }),
            devices,
        ))
    }

    fn select_worker(&self) -> Result<&VideoGroupHandle, ServeError> {
        if !self.accepting.load(Ordering::Acquire) {
            return Err(ServeError::ModelUnavailable(format!(
                "video pipeline for model {:?} is shutting down",
                self.alias
            )));
        }
        round_robin_healthy(&self.next_group, &self.workers, |worker| {
            worker.healthy.load(Ordering::Acquire)
        })
        .map(|(_, worker)| worker)
        .ok_or_else(|| {
            ServeError::ModelUnavailable(if self.workers.is_empty() {
                format!("model {:?} has no video pipeline groups", self.alias)
            } else {
                format!(
                    "all H3 pipeline groups for model {:?} are unhealthy",
                    self.alias
                )
            })
        })
    }
}

#[async_trait]
impl Executor for H3VideoExecutor {
    fn is_ready(&self) -> bool {
        workers_ready(
            &self.accepting,
            self.workers.iter().map(|worker| &worker.healthy),
        )
    }
    async fn shutdown(&self) -> Result<(), ServeError> {
        shutdown_workers(
            &self.accepting,
            &self.shutdown_lock,
            self.workers.iter().map(VideoGroupHandle::shutdown),
        )
        .await
    }
}

#[async_trait]
impl VideoGenerationExecutor for H3VideoExecutor {
    async fn generate_video(
        &self,
        input: VideoGenerationInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<VideoGenerationResponse, ServeError> {
        if !self.accepting.load(Ordering::Acquire) {
            return Err(ServeError::ModelUnavailable(format!(
                "video pipeline for model {:?} is shutting down",
                self.alias
            )));
        }
        check_lifecycle(&cancel, context.deadline())?;
        let deadline = context.deadline();
        let processor = Arc::clone(&self.processor);
        let prompt = input.prompt().to_owned();
        let limits = self.input_limits.clone();
        let token_ids =
            if crate::execution::should_offload_tokenization(Some(prompt.len().saturating_add(32)))
            {
                crate::lifecycle::spawn_blocking(
                    &cancel,
                    deadline,
                    "H3 tokenization task",
                    move || processor.prepare_text_without_special_tokens(&prompt, &limits),
                )
                .await?
            } else {
                processor.prepare_text_without_special_tokens(&prompt, &limits)?
            };
        check_lifecycle(&cancel, context.deadline())?;
        let tokens = token_ids
            .into_iter()
            .map(|token| {
                i32::try_from(token).map_err(|_| {
                    ServeError::Unsupported(
                        "H3 tokenizer produced a token ID outside the native model's i32 range"
                            .into(),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let worker = self.select_worker()?;
        worker
            .generate(
                &self.accepting,
                tokens,
                input,
                self.tea_cache.clone(),
                context,
                cancel,
            )
            .await
    }
}

fn panic_reason(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload")
}

async fn run_video_request(
    pipeline: &mut H3PipelineInstance,
    tokens: &[i32],
    input: &VideoGenerationInput,
    tea_cache: Option<&crate::profiles::TeaCacheConfig>,
    context: &RequestContext,
    cancel: &CancellationToken,
) -> Result<VideoGenerationResponse, ServeError> {
    check_lifecycle(cancel, context.deadline())?;
    let mut schedule = H3DenoiseSchedule::new(
        pipeline,
        input.seed(),
        input.steps(),
        input.shifts(),
        tea_cache.cloned(),
        context,
        cancel,
    )
    .await?;
    check_lifecycle(cancel, context.deadline())?;
    let decoded = schedule
        .generate_latents(pipeline, tokens, context, cancel)
        .await?;
    check_lifecycle(cancel, context.deadline())?;
    let (video, audio) = decoded;
    let encode_cancel = cancel.clone();
    let deadline = context.deadline();
    let mp4 =
        crate::lifecycle::spawn_blocking(cancel, deadline, "H3 MP4 packaging task", move || {
            artifact::encode(video, audio, &encode_cancel, deadline)
        })
        .await?;
    check_lifecycle(cancel, context.deadline())?;
    crate::metrics::record_task_input_tokens("video_generation", tokens.len());
    Ok(VideoGenerationResponse { mp4 })
}
