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

use super::schedule::H3DenoiseSchedule;
use crate::{
    EngineError,
    checkpoint::CheckpointSnapshot,
    config::ModelConfig,
    execution::model::H3PipelineInstance,
    execution::model::H3PipelineLoadPlan,
    lifecycle::{check_lifecycle, shutdown_workers, wait_with_lifecycle},
    ports::{Executor, VideoGenerationExecutor},
    request::{RequestContext, VideoGenerationInput, VideoLatents},
    scheduling::{round_robin_healthy, workers_ready},
};

const H3_MAX_PROMPT_TOKENS: usize = 2048;

/// H3's fixed four-chip pipelines, with one active request per pipeline group.
pub(crate) struct H3VideoExecutor {
    alias: String,
    tea_cache: Option<crate::profiles::TeaCacheConfig>,
    workers: Vec<VideoGroupHandle>,
    next_group: AtomicUsize,
    lifecycle: crate::lifecycle::Lifecycle,
}

struct VideoGroupHandle {
    alias: String,
    pipeline: Mutex<VideoWorkerState>,
    healthy: AtomicBool,
}

struct VideoWorkerState {
    pipeline: H3PipelineInstance,
    needs_sync: bool,
}

impl VideoGroupHandle {
    async fn generate(
        &self,
        tokens: Vec<i32>,
        input: VideoGenerationInput,
        tea_cache: Option<crate::profiles::TeaCacheConfig>,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<VideoLatents, EngineError> {
        let deadline = context.deadline();
        let mut pipeline = wait_with_lifecycle(self.pipeline.lock(), &cancel, deadline).await?;
        if !self.healthy.load(Ordering::Acquire) {
            return Err(EngineError::ModelUnavailable(format!(
                "video pipeline for model {:?} stopped before accepting work",
                self.alias
            )));
        }
        let VideoWorkerState {
            pipeline: h3_pipeline,
            needs_sync,
        } = &mut *pipeline;
        let mut synchronize_on_drop = crate::lifecycle::SynchronizeOnDrop::new(needs_sync);
        if synchronize_on_drop.take_pending() {
            let synchronized =
                wait_with_lifecycle(h3_pipeline.synchronize(), &cancel, deadline).await?;
            if let Err(error) = synchronized {
                self.healthy.store(false, Ordering::Release);
                return Err(error);
            }
        }
        match std::panic::AssertUnwindSafe(run_video_request(
            h3_pipeline,
            &tokens,
            &input,
            tea_cache.as_ref(),
            &context,
            &cancel,
        ))
        .catch_unwind()
        .await
        {
            Ok(Ok(latents)) => {
                synchronize_on_drop.disarm();
                Ok(latents)
            }
            Ok(Err(error)) => {
                if matches!(&error, EngineError::Device(_)) {
                    self.healthy.store(false, Ordering::Release);
                }
                Err(error)
            }
            Err(payload) => {
                self.healthy.store(false, Ordering::Release);
                let reason = panic_reason(payload.as_ref());
                Err(EngineError::Internal(format!(
                    "model {:?} H3 pipeline panicked: {reason}",
                    self.alias
                )))
            }
        }
    }

    async fn shutdown(&self) -> Result<(), EngineError> {
        self.healthy.store(false, Ordering::Release);
        let mut worker = self.pipeline.lock().await;
        worker.needs_sync = true;
        worker.pipeline.synchronize().await?;
        worker.needs_sync = false;
        Ok(())
    }
}

impl H3VideoExecutor {
    pub(crate) async fn load(
        model: ModelConfig,
        snapshot: CheckpointSnapshot,
        mut devices: crate::devices::Devices,
    ) -> Result<(Arc<Self>, crate::devices::Devices), EngineError> {
        let placement = model.resolve_placement()?;
        let lifecycle = crate::lifecycle::Lifecycle::new();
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
            .map_err(|error| EngineError::Internal(format!("H3 plan task: {error}")))??;
            let (pipeline, remaining_devices) = match plan.load(devices).await {
                Ok(loaded) => loaded,
                Err(error) => {
                    let _ = futures_util::future::join_all(
                        workers.iter().map(VideoGroupHandle::shutdown),
                    )
                    .await;
                    return Err(EngineError::ModelUnavailable(format!(
                        "model {:?} H3 DP group {group}: {error}",
                        model.alias
                    )));
                }
            };
            devices = remaining_devices;
            workers.push(VideoGroupHandle {
                alias: model.alias.clone(),
                pipeline: Mutex::new(VideoWorkerState {
                    pipeline,
                    needs_sync: false,
                }),
                healthy: AtomicBool::new(true),
            });
        }

        Ok((
            Arc::new(Self {
                alias: model.alias,
                tea_cache: model.tea_cache,
                workers,
                next_group: AtomicUsize::new(0),
                lifecycle,
            }),
            devices,
        ))
    }

    fn select_worker(&self) -> Result<&VideoGroupHandle, EngineError> {
        round_robin_healthy(&self.next_group, &self.workers, |worker| {
            worker.healthy.load(Ordering::Acquire)
        })
        .map(|(_, worker)| worker)
        .ok_or_else(|| {
            EngineError::ModelUnavailable(if self.workers.is_empty() {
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
            &self.lifecycle,
            self.workers.iter().map(|worker| &worker.healthy),
        )
    }
    async fn shutdown(&self) -> Result<(), EngineError> {
        shutdown_workers(
            &self.lifecycle,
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
    ) -> Result<VideoLatents, EngineError> {
        check_lifecycle(&cancel, context.deadline())?;
        let token_ids = input.prompt_tokens();
        if token_ids.len() > H3_MAX_PROMPT_TOKENS {
            return Err(EngineError::InvalidRequest(format!(
                "H3 prompt exceeds {H3_MAX_PROMPT_TOKENS} tokens"
            )));
        }
        check_lifecycle(&cancel, context.deadline())?;
        let tokens = token_ids
            .iter()
            .copied()
            .into_iter()
            .map(|token| {
                i32::try_from(token).map_err(|_| {
                    EngineError::Unsupported(
                        "H3 prompt token ID exceeds the native model range".into(),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let worker = self.select_worker()?;
        worker
            .generate(tokens, input, self.tea_cache.clone(), context, cancel)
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
) -> Result<VideoLatents, EngineError> {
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
    crate::metrics::record_task_input_tokens("video_generation", tokens.len());
    Ok(VideoLatents { video, audio })
}
