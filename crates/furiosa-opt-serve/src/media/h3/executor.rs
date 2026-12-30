//! One-request H3 pipeline behind a bounded execution group.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc as std_mpsc,
    },
    thread,
};

use async_trait::async_trait;
use furiosa_opt_std::prelude::Placement;
use tokio::sync::{Semaphore, mpsc};
use tokio_util::sync::CancellationToken;

use super::artifact;
use super::schedule::H3DenoiseSchedule;
use crate::{
    ServeError,
    catalog::{TaskCapabilities, TaskCapabilitySpec, TaskKind},
    config::{ModelConfig, RequestLimits},
    execution::model::VideoPipelineInstance,
    execution::{CheckpointSnapshot, model::VideoPipelineLoadPlan},
    lifecycle::{
        check_lifecycle, join_shutdowns, shutdown_workers, wait_with_lifecycle, worker_runtime,
    },
    ports::VideoGenerationExecutor,
    preprocessing::Processor,
    request::{Modality, RequestContext, VideoGenerationInput, VideoGenerationResponse},
    scheduling::{round_robin_healthy, workers_ready},
};

const PIPELINE_QUEUE_CAP: usize = 1;
const H3_MAX_PROMPT_TOKENS: usize = 2048;

/// H3's fixed four-chip pipeline, with one active request per pipeline group.
pub(crate) struct H3VideoExecutor {
    alias: String,
    tea_cache: Option<crate::profiles::TeaCacheConfig>,
    workers: Vec<VideoGroupHandle>,
    next_group: AtomicUsize,
    processor: Arc<Processor>,
    input_limits: crate::config::InputLimits,
    preprocessing: Arc<Semaphore>,
    accepting: Arc<AtomicBool>,
    shutdown_lock: tokio::sync::Mutex<bool>,
}

struct VideoGroupHandle {
    alias: String,
    commands: mpsc::Sender<VideoCommand>,
    healthy: Arc<AtomicBool>,
    stopped: tokio::sync::watch::Receiver<bool>,
    failure: tokio::sync::watch::Receiver<Option<String>>,
}

enum VideoCommand {
    Generate(GenerateCommand),
    Shutdown,
}

struct GenerateCommand {
    tokens: Vec<i32>,
    input: VideoGenerationInput,
    tea_cache: Option<crate::profiles::TeaCacheConfig>,
    context: RequestContext,
    cancel: CancellationToken,
    reply: tokio::sync::oneshot::Sender<Result<VideoGenerationResponse, ServeError>>,
}

impl VideoGroupHandle {
    async fn generate(
        &self,
        tokens: Vec<i32>,
        input: VideoGenerationInput,
        tea_cache: Option<crate::profiles::TeaCacheConfig>,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<VideoGenerationResponse, ServeError> {
        let deadline = context.deadline();
        let (reply, receiver) = tokio::sync::oneshot::channel();
        let command = VideoCommand::Generate(GenerateCommand {
            tokens,
            input,
            tea_cache,
            context,
            cancel: cancel.clone(),
            reply,
        });
        if let Err(error) =
            wait_with_lifecycle(self.commands.send(command), &cancel, deadline).await?
        {
            self.healthy.store(false, Ordering::Release);
            let alias = match error.0 {
                VideoCommand::Generate(_) => self.alias.as_str(),
                VideoCommand::Shutdown => unreachable!("video sender only accepts work"),
            };
            return Err(ServeError::ModelUnavailable(format!(
                "video pipeline for model {alias:?} stopped before accepting work"
            )));
        }
        match wait_with_lifecycle(receiver, &cancel, deadline).await? {
            Ok(result) => result,
            Err(_) => {
                let mut stopped = self.stopped.clone();
                while !*stopped.borrow() && stopped.changed().await.is_ok() {}
                Err(ServeError::ModelUnavailable(
                    self.failure.borrow().clone().unwrap_or_else(|| {
                        format!(
                            "video pipeline for model {:?} dropped its reply",
                            self.alias
                        )
                    }),
                ))
            }
        }
    }

    async fn shutdown(&self) -> Result<(), ServeError> {
        let _ = self.commands.send(VideoCommand::Shutdown).await;
        let mut stopped = self.stopped.clone();
        while !*stopped.borrow() && stopped.changed().await.is_ok() {}
        Ok(())
    }
}

impl H3VideoExecutor {
    pub(crate) async fn load(
        model: ModelConfig,
        snapshot: CheckpointSnapshot,
        limits: RequestLimits,
        devices: crate::devices::Devices,
    ) -> Result<Arc<Self>, ServeError> {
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
            let (commands, receiver) = mpsc::channel(PIPELINE_QUEUE_CAP);
            let (ready_sender, ready_receiver) = std_mpsc::sync_channel(1);
            let (stopped_sender, stopped_receiver) = tokio::sync::watch::channel(false);
            let (failure_sender, failure_receiver) = tokio::sync::watch::channel(None);
            let healthy = Arc::new(AtomicBool::new(false));
            let thread_healthy = Arc::clone(&healthy);
            let thread_model = model.clone();
            let thread_snapshot = snapshot.clone();
            let thread_alias = model.alias.clone();
            let thread_model_alias = thread_alias.clone();
            let thread_chips_for_log = group_chips.clone();
            let thread_devices = devices.clone();
            let name = format!("opt-serve-{}-video-dp{group}", model.alias);
            let thread = thread::Builder::new().name(name).spawn(move || {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    run_video_group(
                        thread_model,
                        thread_snapshot,
                        group_chips,
                        receiver,
                        ready_sender,
                        Arc::clone(&thread_healthy),
                        thread_devices,
                    );
                }));
                if let Err(payload) = result {
                    let reason = panic_reason(payload.as_ref());
                    let failure = format!(
                        "model {thread_model_alias:?} video worker on chips {thread_chips_for_log:?} panicked: {reason}"
                    );
                    tracing::error!(
                        model = %thread_model_alias,
                        chips = ?thread_chips_for_log,
                        panic = reason,
                        "opt-serve video worker panicked"
                    );
                    failure_sender.send_replace(Some(failure));
                }
                thread_healthy.store(false, Ordering::Release);
                stopped_sender.send_replace(true);
            });
            if let Err(error) = thread {
                stop_video_groups(&workers).await;
                return Err(ServeError::Io(error));
            }

            let startup = match tokio::task::spawn_blocking(move || ready_receiver.recv()).await {
                Ok(Ok(startup)) => startup,
                Ok(Err(error)) => {
                    stop_video_groups(&workers).await;
                    return Err(ServeError::ModelUnavailable(format!(
                        "model {:?} H3 DP group {group} exited during startup: {error}",
                        model.alias
                    )));
                }
                Err(error) => {
                    stop_video_groups(&workers).await;
                    return Err(ServeError::Internal(format!("H3 startup join: {error}")));
                }
            };
            if let Err(error) = startup {
                stop_video_groups(&workers).await;
                return Err(ServeError::ModelUnavailable(format!(
                    "model {:?} H3 DP group {group}: {error}",
                    model.alias
                )));
            }
            workers.push(VideoGroupHandle {
                alias: thread_alias,
                commands,
                healthy,
                stopped: stopped_receiver,
                failure: failure_receiver,
            });
        }

        Ok(Arc::new(Self {
            alias: model.alias,
            tea_cache: model.tea_cache,
            workers,
            next_group: AtomicUsize::new(0),
            processor: Arc::new(processor),
            input_limits,
            preprocessing: Arc::new(Semaphore::new(limits.media_workers)),
            accepting,
            shutdown_lock: tokio::sync::Mutex::new(false),
        }))
    }

    async fn shutdown(&self) -> Result<(), ServeError> {
        shutdown_workers(
            &self.accepting,
            &self.shutdown_lock,
            self.workers.iter().map(VideoGroupHandle::shutdown),
        )
        .await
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
impl VideoGenerationExecutor for H3VideoExecutor {
    fn capability(&self) -> TaskCapabilities {
        TaskCapabilities::new(TaskCapabilitySpec {
            task: TaskKind::Pipeline,
            accepts: vec![Modality::Text],
            generates: vec![Modality::Video, Modality::Audio],
            context_window: H3_MAX_PROMPT_TOKENS,
            max_rows: 1,
            topologies: Vec::new(),
            fixed_chips: std::num::NonZeroUsize::new(4),
            sampler: Vec::new(),
        })
        .expect("H3 has a valid fixed-profile pipeline capability")
    }

    fn is_ready(&self) -> bool {
        workers_ready(
            &self.accepting,
            self.workers.iter().map(|worker| worker.healthy.as_ref()),
        )
    }

    async fn shutdown(&self) -> Result<(), ServeError> {
        H3VideoExecutor::shutdown(self).await
    }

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
        let permit = wait_with_lifecycle(
            Arc::clone(&self.preprocessing).acquire_owned(),
            &cancel,
            deadline,
        )
        .await?
        .map_err(|error| ServeError::Internal(format!("H3 preprocessing semaphore: {error}")))?;
        let processor = Arc::clone(&self.processor);
        let prompt = input.prompt().to_owned();
        let limits = self.input_limits.clone();
        let token_ids = wait_with_lifecycle(
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                processor.prepare_text_without_special_tokens(&prompt, &limits)
            }),
            &cancel,
            deadline,
        )
        .await?
        .map_err(|error| ServeError::Internal(format!("H3 tokenization task: {error}")))??;
        check_lifecycle(&cancel, context.deadline())?;
        let tokens = token_ids
            .into_iter()
            .map(|token| {
                i32::try_from(token).map_err(|_| {
                    ServeError::Unsupported(
                        "H3 tokenizer produced a token ID outside the engine's i32 range".into(),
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

fn run_video_group(
    model: ModelConfig,
    snapshot: CheckpointSnapshot,
    chips: Vec<u8>,
    mut commands: mpsc::Receiver<VideoCommand>,
    ready: std_mpsc::SyncSender<Result<(), String>>,
    healthy: Arc<AtomicBool>,
    devices: crate::devices::Devices,
) {
    let runtime = match worker_runtime() {
        Ok(runtime) => runtime,
        Err(error) => {
            let _ = ready.send(Err(format!("create H3 runtime: {error}")));
            return;
        }
    };
    runtime.block_on(async move {
        let plan = VideoPipelineLoadPlan::resolve(&snapshot, Placement { chips, pes: 0..8 })
            .map_err(|error| {
                ServeError::Unsupported(format!("model {:?} pipeline: {error}", model.alias))
            });
        let pipeline = match plan {
            Ok(plan) => match plan.load(devices).await {
                Ok(pipeline) => pipeline,
                Err(error) => {
                    let _ = ready.send(Err(format!("load H3 pipeline: {error}")));
                    return;
                }
            },
            Err(error) => {
                let _ = ready.send(Err(error.to_string()));
                return;
            }
        };
        healthy.store(true, Ordering::Release);
        if ready.send(Ok(())).is_err() {
            return;
        }
        while let Some(command) = commands.recv().await {
            match command {
                VideoCommand::Generate(command) => {
                    let result = run_video_request(&pipeline, &command).await;
                    let _ = command.reply.send(result);
                }
                VideoCommand::Shutdown => break,
            }
        }
    });
}

fn panic_reason(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload")
}

async fn run_video_request(
    pipeline: &VideoPipelineInstance,
    command: &GenerateCommand,
) -> Result<VideoGenerationResponse, ServeError> {
    check_lifecycle(&command.cancel, command.context.deadline())?;
    let mut schedule = if command.input.steps() == 50
        && command.input.shifts().is_none()
        && command.tea_cache.is_none()
    {
        H3DenoiseSchedule::new(pipeline, command.input.seed()).await?
    } else {
        H3DenoiseSchedule::with_options(
            pipeline,
            command.input.seed(),
            command.input.steps(),
            command.input.shifts(),
            command.tea_cache,
        )
        .await?
    };
    check_lifecycle(&command.cancel, command.context.deadline())?;
    let decoded = schedule
        .generate_latents(pipeline, &command.tokens, &command.context, &command.cancel)
        .await?;
    check_lifecycle(&command.cancel, command.context.deadline())?;
    let (video, audio) = decoded;
    let mp4 = tokio::task::spawn_blocking(move || artifact::encode(video, audio))
        .await
        .map_err(|error| ServeError::Internal(format!("H3 MP4 packaging task: {error}")))??;
    check_lifecycle(&command.cancel, command.context.deadline())?;
    crate::metrics::record_task_input_tokens("video_generation", command.tokens.len());
    Ok(VideoGenerationResponse { mp4 })
}

async fn stop_video_groups(groups: &[VideoGroupHandle]) {
    let _ = join_shutdowns(groups.iter().map(VideoGroupHandle::shutdown)).await;
}
