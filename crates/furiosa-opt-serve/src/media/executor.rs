use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc as std_mpsc,
    },
    thread,
    time::Instant,
};

use crate::execution::model::media_encoding::LoadedEncoder as Encoder;
use crate::topology::ModelTopology;
use async_trait::async_trait;
use furiosa_opt_std::prelude::{Device, Placement};
use tokio::sync::{Semaphore, mpsc};
use tokio_util::sync::CancellationToken;

use crate::{
    catalog::{TaskCapabilities, TaskCapabilitySpec, TaskKind},
    config::{ModelConfig, RequestLimits},
    error::ServeError,
    execution::CheckpointSnapshot,
    execution::model::media_encoding::{MediaEncoderLoadPlan, encode_processed_media_with_check},
    lifecycle::{check_lifecycle, shutdown_workers, wait_with_lifecycle, worker_runtime},
    ports::EncodeExecutor,
    preprocessing::{Gemma4MediaProcessor, ProcessedMedia},
    request::{EncodeInput, EncodeResponse, Modality, RequestContext},
    scheduling::router::{round_robin_healthy, workers_ready},
};

const ENCODE_QUEUE_CAP: usize = 16;
const PE_COUNT: u8 = 8;

/// Standalone media encoder executor. Each DP replica owns its Device and encoder on one thread.
pub(crate) struct MediaEncoderExecutor {
    alias: String,
    workers: Vec<MediaGroupHandle>,
    next_group: AtomicUsize,
    processor: Arc<Gemma4MediaProcessor>,
    topology: ModelTopology,
    max_rows: usize,
    limits: RequestLimits,
    preprocessing: Arc<Semaphore>,
    accepting: Arc<AtomicBool>,
    shutdown_lock: tokio::sync::Mutex<bool>,
}

struct MediaGroupHandle {
    commands: mpsc::Sender<MediaCommand>,
    healthy: Arc<AtomicBool>,
    stopped: tokio::sync::watch::Receiver<bool>,
}

enum MediaCommand {
    Encode(EncodeCommand),
    Shutdown,
}

struct EncodeCommand {
    alias: String,
    items: Vec<ProcessedMedia>,
    cancel: CancellationToken,
    deadline: Option<Instant>,
    reply: tokio::sync::oneshot::Sender<Result<EncodeResponse, ServeError>>,
}

struct MediaWorkerState {
    device: Device,
    encoder: Box<Encoder>,
}

impl MediaGroupHandle {
    /// Submit one typed media batch and await its completion-safe result.
    async fn encode(
        &self,
        alias: String,
        items: Vec<ProcessedMedia>,
        cancel: CancellationToken,
        deadline: Option<Instant>,
    ) -> Result<EncodeResponse, ServeError> {
        let (reply, receiver) = tokio::sync::oneshot::channel();
        let command = EncodeCommand {
            alias,
            items,
            cancel: cancel.clone(),
            deadline,
            reply,
        };
        if let Err(error) = wait_with_lifecycle(
            self.commands.send(MediaCommand::Encode(command)),
            &cancel,
            deadline,
        )
        .await?
        {
            self.healthy.store(false, Ordering::Release);
            let alias = match error.0 {
                MediaCommand::Encode(command) => command.alias,
                MediaCommand::Shutdown => unreachable!("encode sender only sends encode work"),
            };
            return Err(ServeError::ModelUnavailable(format!(
                "media encoder for model {:?} stopped before accepting work",
                alias
            )));
        }
        wait_with_lifecycle(receiver, &cancel, deadline)
            .await?
            .map_err(|_| ServeError::ModelUnavailable("media encoder dropped its reply".into()))?
    }

    async fn shutdown(&self) -> Result<(), ServeError> {
        let _ = self.commands.send(MediaCommand::Shutdown).await;
        let mut stopped = self.stopped.clone();
        while !*stopped.borrow() && stopped.changed().await.is_ok() {}
        Ok(())
    }
}

impl MediaEncoderExecutor {
    pub(crate) async fn load(
        model: ModelConfig,
        snapshot: CheckpointSnapshot,
        limits: RequestLimits,
        devices: crate::devices::Devices,
    ) -> Result<Arc<Self>, ServeError> {
        let placement = model.resolve_placement()?;
        let topology = placement.decoder_topology()?;
        let load_plan = MediaEncoderLoadPlan::resolve(&snapshot, topology)?;
        drop(load_plan);
        let processor = Arc::new(Gemma4MediaProcessor::load(&snapshot)?);
        let accepting = Arc::new(AtomicBool::new(true));
        let mut workers = Vec::with_capacity(model.data_parallel);
        let mut max_rows = None;
        for group in 0..model.data_parallel {
            let group_chips = placement.group_chips(group)?.to_vec();
            let (commands, receiver) = mpsc::channel(ENCODE_QUEUE_CAP);
            let (ready_sender, ready_receiver) = std_mpsc::sync_channel(1);
            let (stopped_sender, stopped_receiver) = tokio::sync::watch::channel(false);
            let healthy = Arc::new(AtomicBool::new(false));
            let thread_healthy = healthy.clone();
            let thread_model = model.clone();
            let thread_topology = topology;
            let thread_snapshot = snapshot.clone();
            let thread_devices = devices.clone();
            let name = format!("opt-serve-{}-media-dp{group}", model.alias);
            thread::Builder::new()
                .name(name)
                .spawn(move || {
                    run_media_group(
                        thread_model,
                        thread_topology,
                        thread_snapshot,
                        group_chips,
                        receiver,
                        ready_sender,
                        thread_healthy,
                        stopped_sender,
                        thread_devices,
                    );
                })
                .map_err(ServeError::Io)?;
            let startup = tokio::task::spawn_blocking(move || ready_receiver.recv())
                .await
                .map_err(|error| ServeError::Internal(format!("encoder startup join: {error}")))?
                .map_err(|error| {
                    ServeError::ModelUnavailable(format!(
                        "model {:?} encoder DP group {group} exited during startup: {error}",
                        model.alias
                    ))
                })?;
            let group_max_rows = startup.map_err(|error| {
                ServeError::ModelUnavailable(format!(
                    "model {:?} encoder DP group {group}: {error}",
                    model.alias
                ))
            })?;
            if group_max_rows == 0 {
                return Err(ServeError::ModelUnavailable(format!(
                    "model {:?} encoder DP group {group} declared a zero row limit",
                    model.alias
                )));
            }
            if max_rows.is_some_and(|limit| limit != group_max_rows) {
                return Err(ServeError::ModelUnavailable(format!(
                    "model {:?} encoder DP groups declared inconsistent row limits",
                    model.alias
                )));
            }
            max_rows = Some(group_max_rows);
            healthy.store(true, Ordering::Release);
            workers.push(MediaGroupHandle {
                commands,
                healthy,
                stopped: stopped_receiver,
            });
        }
        let max_rows = max_rows.ok_or_else(|| {
            ServeError::Config(format!(
                "model {:?} must load at least one media encoder group",
                model.alias
            ))
        })?;
        Ok(Arc::new(Self {
            alias: model.alias,
            workers,
            next_group: AtomicUsize::new(0),
            processor,
            topology,
            max_rows,
            limits: limits.clone(),
            preprocessing: Arc::new(Semaphore::new(limits.media_workers)),
            accepting,
            shutdown_lock: tokio::sync::Mutex::new(false),
        }))
    }

    async fn shutdown(&self) -> Result<(), ServeError> {
        shutdown_workers(
            &self.accepting,
            &self.shutdown_lock,
            self.workers.iter().map(MediaGroupHandle::shutdown),
        )
        .await
    }

    fn select_worker(&self) -> Result<(usize, &MediaGroupHandle), ServeError> {
        if !self.accepting.load(Ordering::Acquire) {
            return Err(ServeError::ModelUnavailable(format!(
                "media encoder for model {:?} is shutting down",
                self.alias
            )));
        }
        round_robin_healthy(&self.next_group, &self.workers, |worker| {
            worker.healthy.load(Ordering::Acquire)
        })
        .ok_or_else(|| {
            ServeError::ModelUnavailable(if self.workers.is_empty() {
                format!("model {:?} has no media encoder groups", self.alias)
            } else {
                format!(
                    "all media encoder groups for model {:?} are unhealthy",
                    self.alias
                )
            })
        })
    }
}

#[async_trait]
impl EncodeExecutor for MediaEncoderExecutor {
    fn capability(&self) -> TaskCapabilities {
        TaskCapabilities::new(TaskCapabilitySpec {
            task: TaskKind::Encode,
            accepts: vec![Modality::Image, Modality::Audio, Modality::Video],
            generates: Vec::new(),
            context_window: 0,
            max_rows: self.max_rows,
            topologies: vec![self.topology],
            fixed_chips: None,
            sampler: Vec::new(),
        })
        .expect("a media encoder has valid row and topology limits")
    }

    fn is_ready(&self) -> bool {
        workers_ready(
            &self.accepting,
            self.workers.iter().map(|worker| worker.healthy.as_ref()),
        )
    }

    async fn shutdown(&self) -> Result<(), ServeError> {
        MediaEncoderExecutor::shutdown(self).await
    }

    async fn encode(
        &self,
        request: EncodeInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<EncodeResponse, ServeError> {
        check_lifecycle(&cancel, context.deadline())?;
        if !self.accepting.load(Ordering::Acquire) {
            return Err(ServeError::ModelUnavailable(format!(
                "media encoder for model {:?} is shutting down",
                self.alias
            )));
        }
        let deadline = context.deadline();
        let alias = self.alias.clone();
        let processor = self.processor.clone();
        let limits = self.limits.input.clone();
        let permit = wait_with_lifecycle(
            self.preprocessing.clone().acquire_owned(),
            &cancel,
            deadline,
        )
        .await?
        .map_err(|_| ServeError::Internal("media preprocessing pool is closed".into()))?;
        let preprocess = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            processor.process(request, &limits)
        });
        let items = wait_with_lifecycle(preprocess, &cancel, deadline)
            .await?
            .map_err(|error| {
                ServeError::Internal(format!("media preprocessing task: {error}"))
            })??;
        check_lifecycle(&cancel, deadline)?;
        let (_, worker) = self.select_worker()?;
        worker.encode(alias, items, cancel, deadline).await
    }
}

fn run_media_group(
    model: ModelConfig,
    topology: ModelTopology,
    snapshot: CheckpointSnapshot,
    chips: Vec<u8>,
    commands: mpsc::Receiver<MediaCommand>,
    ready: std_mpsc::SyncSender<Result<usize, String>>,
    healthy: Arc<AtomicBool>,
    stopped: tokio::sync::watch::Sender<bool>,
    devices: crate::devices::Devices,
) {
    let runtime = match worker_runtime() {
        Ok(runtime) => runtime,
        Err(error) => {
            let _ = ready.send(Err(format!("create encoder runtime: {error}")));
            return;
        }
    };
    let state = runtime
        .block_on(async { initialize_media_group(topology, &snapshot, &chips, &devices).await });
    let mut state = match state {
        Ok(state) => state,
        Err(error) => {
            let _ = ready.send(Err(error.to_string()));
            return;
        }
    };
    let max_rows = state.encoder.max_rows();
    if max_rows == 0 {
        let _ = ready.send(Err("media encoder declared a zero row limit".into()));
        return;
    }
    if ready.send(Ok(max_rows)).is_err() {
        return;
    }
    healthy.store(true, Ordering::Release);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        runtime.block_on(run_media_worker(&mut state, commands, &healthy))
    }));
    if result.is_err() {
        healthy.store(false, Ordering::Release);
        tracing::error!(model = %model.alias, chips = ?chips, "opt-engine media encoder worker panicked");
    }
    drop(state);
    healthy.store(false, Ordering::Release);
    stopped.send_replace(true);
}

async fn initialize_media_group(
    topology: ModelTopology,
    snapshot: &CheckpointSnapshot,
    chips: &[u8],
    devices: &crate::devices::Devices,
) -> Result<MediaWorkerState, ServeError> {
    let load_plan = MediaEncoderLoadPlan::resolve(snapshot, topology)?;
    let mut device = devices
        .open(Placement {
            chips: chips.to_vec(),
            pes: 0..PE_COUNT,
        })
        .map_err(|error| ServeError::Device(error.to_string()))?;
    let encoder = load_plan.load(&mut device)?;
    Ok(MediaWorkerState { device, encoder })
}

async fn run_media_worker(
    state: &mut MediaWorkerState,
    mut commands: mpsc::Receiver<MediaCommand>,
    healthy: &AtomicBool,
) {
    while let Some(message) = commands.recv().await {
        match message {
            MediaCommand::Shutdown => {
                healthy.store(false, Ordering::Release);
                commands.close();
            }
            MediaCommand::Encode(command) => {
                let result = execute_encode(state, &command).await;
                let fatal = matches!(result, Err(ServeError::Device(_)));
                let _ = command.reply.send(result);
                if fatal {
                    healthy.store(false, Ordering::Release);
                    return;
                }
            }
        }
    }
}

async fn execute_encode(
    state: &mut MediaWorkerState,
    command: &EncodeCommand,
) -> Result<EncodeResponse, ServeError> {
    let mut output = Vec::with_capacity(command.items.len());
    for item in &command.items {
        check_lifecycle(&command.cancel, command.deadline)?;
        output.push(
            encode_processed_media_with_check(
                &mut state.device,
                state.encoder.as_ref(),
                item,
                || check_lifecycle(&command.cancel, command.deadline),
            )
            .await?,
        );
        check_lifecycle(&command.cancel, command.deadline)?;
    }
    Ok(EncodeResponse { items: output })
}
