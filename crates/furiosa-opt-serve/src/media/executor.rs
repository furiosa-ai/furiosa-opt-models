use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Instant,
};

use crate::execution::model::LoadedEncoder as Encoder;
use crate::topology::ModelTopology;
use async_trait::async_trait;
use furiosa_opt_std::prelude::{Device, Placement};
use futures_util::FutureExt;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use crate::{
    checkpoint::CheckpointSnapshot,
    config::{ModelConfig, RequestLimits},
    cpu::CpuWorkLimiter,
    error::ServeError,
    execution::model::{MediaEncoderLoadPlan, encode_processed_media_with_check},
    lifecycle::{check_lifecycle, shutdown_workers, wait_with_lifecycle},
    ports::{EncodeExecutor, Executor},
    preprocessing::{Gemma4MediaProcessor, ProcessedMedia},
    request::{EncodeInput, EncodeResponse, RequestContext},
    scheduling::{round_robin_healthy, workers_ready},
};

const PE_COUNT: u8 = 8;

/// Standalone media encoder executor. Each DP replica owns its Device and encoder.
pub(crate) struct MediaEncoderExecutor {
    alias: String,
    workers: Vec<MediaGroupHandle>,
    next_group: AtomicUsize,
    processor: Arc<Gemma4MediaProcessor>,
    limits: RequestLimits,
    cpu_workers: CpuWorkLimiter,
    accepting: Arc<AtomicBool>,
    shutdown_lock: tokio::sync::Mutex<crate::lifecycle::ShutdownState>,
}

struct MediaGroupHandle {
    state: Mutex<MediaWorkerState>,
    healthy: AtomicBool,
}

struct MediaWorkerState {
    encoder: Box<Encoder>,
    device: Device,
}

impl MediaGroupHandle {
    async fn encode(
        &self,
        accepting: &AtomicBool,
        items: Vec<ProcessedMedia>,
        cancel: CancellationToken,
        deadline: Option<Instant>,
        cpu_workers: CpuWorkLimiter,
    ) -> Result<EncodeResponse, ServeError> {
        let mut state = wait_with_lifecycle(self.state.lock(), &cancel, deadline).await?;
        if !accepting.load(Ordering::Acquire) || !self.healthy.load(Ordering::Acquire) {
            return Err(ServeError::ModelUnavailable(
                "media encoder stopped before accepting work".into(),
            ));
        }
        match std::panic::AssertUnwindSafe(execute_encode(
            &mut state,
            items,
            &cancel,
            deadline,
            cpu_workers,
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
                    "media encoder panicked: {reason}"
                )))
            }
        }
    }

    async fn shutdown(&self) -> Result<(), ServeError> {
        drop(self.state.lock().await);
        self.healthy.store(false, Ordering::Release);
        Ok(())
    }
}

impl MediaEncoderExecutor {
    pub(crate) async fn load(
        model: ModelConfig,
        snapshot: CheckpointSnapshot,
        limits: RequestLimits,
        cpu_workers: CpuWorkLimiter,
        devices: crate::devices::Devices,
    ) -> Result<Arc<Self>, ServeError> {
        let placement = model.resolve_placement()?;
        let topology = placement.decoder_topology()?;
        let load_model = model.clone();
        let load_snapshot = snapshot.clone();
        let load_devices = devices.clone();
        let (processor, states) = tokio::task::spawn_blocking(move || {
            let processor = Gemma4MediaProcessor::load(&load_snapshot)?;
            let mut states = Vec::with_capacity(load_model.data_parallel);
            for group in 0..load_model.data_parallel {
                let group_chips = placement.group_chips(group)?.to_vec();
                let state =
                    initialize_media_group(topology, &load_snapshot, &group_chips, &load_devices)
                        .map_err(|error| {
                        ServeError::ModelUnavailable(format!(
                            "model {:?} encoder DP group {group}: {error}",
                            load_model.alias
                        ))
                    })?;
                states.push(state);
            }
            Ok::<_, ServeError>((processor, states))
        })
        .await
        .map_err(|error| ServeError::Internal(format!("media encoder load task: {error}")))??;
        let processor = Arc::new(processor);
        let accepting = Arc::new(AtomicBool::new(true));
        let workers = states
            .into_iter()
            .map(|state| MediaGroupHandle {
                state: Mutex::new(state),
                healthy: AtomicBool::new(true),
            })
            .collect::<Vec<_>>();
        if workers.is_empty() {
            return Err(ServeError::Config(format!(
                "model {:?} must load at least one media encoder group",
                model.alias
            )));
        }
        Ok(Arc::new(Self {
            alias: model.alias,
            workers,
            next_group: AtomicUsize::new(0),
            processor,
            limits: limits.clone(),
            cpu_workers,
            accepting,
            shutdown_lock: tokio::sync::Mutex::new(crate::lifecycle::ShutdownState::Running),
        }))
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
impl Executor for MediaEncoderExecutor {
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
            self.workers.iter().map(MediaGroupHandle::shutdown),
        )
        .await
    }
}

#[async_trait]
impl EncodeExecutor for MediaEncoderExecutor {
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
        let processor = self.processor.clone();
        let limits = self.limits.input.clone();
        let preprocessing_cancel = cancel.clone();
        let items = self
            .cpu_workers
            .spawn_blocking(&cancel, deadline, "media preprocessing task", move || {
                processor.process_with_check(request, &limits, || {
                    check_lifecycle(&preprocessing_cancel, deadline)
                })
            })
            .await?;
        check_lifecycle(&cancel, deadline)?;
        let (_, worker) = self.select_worker()?;
        worker
            .encode(
                &self.accepting,
                items,
                cancel,
                deadline,
                self.cpu_workers.clone(),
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

fn initialize_media_group(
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

async fn execute_encode(
    state: &mut MediaWorkerState,
    items: Vec<ProcessedMedia>,
    cancel: &CancellationToken,
    deadline: Option<Instant>,
    cpu_workers: CpuWorkLimiter,
) -> Result<EncodeResponse, ServeError> {
    let mut output = Vec::with_capacity(items.len());
    for item in items {
        check_lifecycle(cancel, deadline)?;
        output.push(
            encode_processed_media_with_check(
                &mut state.device,
                state.encoder.as_ref(),
                item,
                cpu_workers.clone(),
                cancel,
                deadline,
                || check_lifecycle(cancel, deadline),
            )
            .await?,
        );
        check_lifecycle(cancel, deadline)?;
    }
    Ok(EncodeResponse { items: output })
}
