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
    config::ModelConfig,
    error::EngineError,
    execution::model::{MediaEncoderLoadPlan, encode_processed_media_with_check},
    lifecycle::{check_lifecycle, shutdown_workers, wait_with_lifecycle},
    ports::{EncodeExecutor, Executor},
    request::{EncodeInput, EncodeResponse, ProcessedMedia, RequestContext},
    scheduling::{round_robin_healthy, workers_ready},
};

const PE_COUNT: u8 = 8;

/// Standalone media encoder executor. Each DP replica owns its Device and encoder.
pub(crate) struct MediaEncoderExecutor {
    alias: String,
    workers: Vec<MediaGroupHandle>,
    next_group: AtomicUsize,
    lifecycle: crate::lifecycle::Lifecycle,
}

struct MediaGroupHandle {
    state: Mutex<MediaWorkerState>,
    healthy: AtomicBool,
}

struct MediaWorkerState {
    encoder: Box<Encoder>,
    device: Device,
    needs_sync: bool,
}

impl MediaGroupHandle {
    async fn encode(
        &self,
        items: Vec<ProcessedMedia>,
        cancel: CancellationToken,
        deadline: Option<Instant>,
    ) -> Result<EncodeResponse, EngineError> {
        let mut state = wait_with_lifecycle(self.state.lock(), &cancel, deadline).await?;
        if !self.healthy.load(Ordering::Acquire) {
            return Err(EngineError::ModelUnavailable(
                "media encoder stopped before accepting work".into(),
            ));
        }
        let MediaWorkerState {
            encoder,
            device,
            needs_sync,
        } = &mut *state;
        let mut synchronize_on_drop = crate::lifecycle::SynchronizeOnDrop::new(needs_sync);
        if synchronize_on_drop.take_pending() {
            let synchronized = wait_with_lifecycle(device.synchronize(), &cancel, deadline).await?;
            if let Err(error) = synchronized {
                self.healthy.store(false, Ordering::Release);
                return Err(EngineError::Device(format!(
                    "media encoder synchronization failed: {error}"
                )));
            }
        }
        match std::panic::AssertUnwindSafe(execute_encode(
            device,
            encoder.as_ref(),
            items,
            &cancel,
            deadline,
        ))
        .catch_unwind()
        .await
        {
            Ok(Ok(response)) => {
                synchronize_on_drop.disarm();
                Ok(response)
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
                    "media encoder panicked: {reason}"
                )))
            }
        }
    }

    async fn shutdown(&self) -> Result<(), EngineError> {
        self.healthy.store(false, Ordering::Release);
        let mut state = self.state.lock().await;
        state.needs_sync = true;
        match state.device.synchronize().await {
            Ok(()) => {
                state.needs_sync = false;
                Ok(())
            }
            Err(error) => Err(EngineError::Device(format!(
                "media encoder shutdown synchronization failed: {error}"
            ))),
        }
    }
}

impl MediaEncoderExecutor {
    pub(crate) async fn load(
        model: ModelConfig,
        snapshot: CheckpointSnapshot,
        devices: crate::devices::Devices,
    ) -> Result<(Arc<Self>, crate::devices::Devices), EngineError> {
        let placement = model.resolve_placement()?;
        let topology = placement.decoder_topology()?;
        let load_model = model.clone();
        let (states, devices) = tokio::task::spawn_blocking(move || {
            let mut devices = devices;
            let mut states = Vec::with_capacity(load_model.data_parallel);
            for group in 0..load_model.data_parallel {
                let group_chips = placement.group_chips(group)?.to_vec();
                let state = initialize_media_group(topology, &snapshot, &group_chips, &mut devices)
                    .map_err(|error| {
                        EngineError::ModelUnavailable(format!(
                            "model {:?} encoder DP group {group}: {error}",
                            load_model.alias
                        ))
                    })?;
                states.push(state);
            }
            Ok::<_, EngineError>((states, devices))
        })
        .await
        .map_err(|error| EngineError::Internal(format!("media encoder load task: {error}")))??;
        let lifecycle = crate::lifecycle::Lifecycle::new();
        let workers = states
            .into_iter()
            .map(|state| MediaGroupHandle {
                state: Mutex::new(state),
                healthy: AtomicBool::new(true),
            })
            .collect::<Vec<_>>();
        if workers.is_empty() {
            return Err(EngineError::Config(format!(
                "model {:?} must load at least one media encoder group",
                model.alias
            )));
        }
        Ok((
            Arc::new(Self {
                alias: model.alias,
                workers,
                next_group: AtomicUsize::new(0),
                lifecycle,
            }),
            devices,
        ))
    }

    fn select_worker(&self) -> Result<(usize, &MediaGroupHandle), EngineError> {
        round_robin_healthy(&self.next_group, &self.workers, |worker| {
            worker.healthy.load(Ordering::Acquire)
        })
        .ok_or_else(|| {
            EngineError::ModelUnavailable(if self.workers.is_empty() {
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
            &self.lifecycle,
            self.workers.iter().map(|worker| &worker.healthy),
        )
    }
    async fn shutdown(&self) -> Result<(), EngineError> {
        shutdown_workers(
            &self.lifecycle,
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
    ) -> Result<EncodeResponse, EngineError> {
        check_lifecycle(&cancel, context.deadline())?;
        let deadline = context.deadline();
        let items = request.into_items();
        let (_, worker) = self.select_worker()?;
        worker.encode(items, cancel, deadline).await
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
    devices: &mut crate::devices::Devices,
) -> Result<MediaWorkerState, EngineError> {
    let load_plan = MediaEncoderLoadPlan::resolve(snapshot, topology)?;
    let mut device = devices
        .open(Placement {
            chips: chips.to_vec(),
            pes: 0..PE_COUNT,
        })
        .map_err(|error| EngineError::Device(error.to_string()))?;
    let encoder = load_plan.load(&mut device)?;
    Ok(MediaWorkerState {
        encoder,
        device,
        needs_sync: false,
    })
}

async fn execute_encode(
    device: &mut Device,
    encoder: &Encoder,
    items: Vec<ProcessedMedia>,
    cancel: &CancellationToken,
    deadline: Option<Instant>,
) -> Result<EncodeResponse, EngineError> {
    let mut output = Vec::with_capacity(items.len());
    for item in items {
        check_lifecycle(cancel, deadline)?;
        output.push(
            encode_processed_media_with_check(device, encoder, item, cancel, deadline, || {
                check_lifecycle(cancel, deadline)
            })
            .await?,
        );
        check_lifecycle(cancel, deadline)?;
    }
    Ok(EncodeResponse { items: output })
}
