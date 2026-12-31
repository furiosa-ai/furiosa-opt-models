//! Per-decoder-group vLLM-compatible KV-event publisher.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use super::{
    PagedCache, PrefixCacheEvent, ServeError,
    events::PrefixEventBatch,
    llmd::{encode_empty_reset_snapshot, encode_live_message, encode_snapshot_reply},
};

pub(crate) struct LlmdEventPublisher {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    cache_updates: mpsc::Sender<PagedCache>,
}

impl LlmdEventPublisher {
    pub(crate) fn start(
        cache: PagedCache,
        pod_id: String,
        model_name: String,
        pub_bind_address: String,
        snapshot_bind_address: String,
    ) -> Result<Self, ServeError> {
        let initial = cache.prefix_event_snapshot()?;
        if initial.block_size.is_none() {
            return Err(ServeError::Unsupported(
                "KV event publishing requires an enabled native prefix index".into(),
            ));
        }

        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        let topic = format!("kv@{pod_id}@{model_name}");
        let (cache_update_sender, cache_update_receiver) = mpsc::channel();
        let (ready_sender, ready_receiver) = mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name(format!(
                "furiosa-opt-serve-kv-events-{pod_id}-{}",
                initial.data_parallel_rank
            ))
            .spawn(move || {
                Self::run_publisher(
                    cache,
                    topic,
                    model_name,
                    pub_bind_address,
                    snapshot_bind_address,
                    initial,
                    cache_update_receiver,
                    thread_stop,
                    ready_sender,
                );
            })
            .map_err(|error| {
                ServeError::Transport(format!("start KV event publisher thread: {error}"))
            })?;
        match ready_receiver.recv() {
            Ok(Ok(())) => Ok(Self {
                stop,
                thread: Some(thread),
                cache_updates: cache_update_sender,
            }),
            Ok(Err(error)) => {
                let _ = thread.join();
                Err(ServeError::Transport(format!(
                    "bind KV event publisher sockets: {error}"
                )))
            }
            Err(error) => {
                let _ = thread.join();
                Err(ServeError::Transport(format!(
                    "KV event publisher stopped before becoming ready: {error}"
                )))
            }
        }
    }

    pub(crate) fn replace_cache(&self, cache: PagedCache) {
        if self.cache_updates.send(cache).is_err() {
            tracing::error!("KV event publisher stopped before cache replacement");
        }
    }

    fn run_publisher(
        cache: PagedCache,
        topic: String,
        model_name: String,
        pub_bind_address: String,
        snapshot_bind_address: String,
        initial: super::PrefixEventSnapshot,
        cache_updates: mpsc::Receiver<PagedCache>,
        stop: Arc<AtomicBool>,
        ready_sender: mpsc::SyncSender<Result<(), String>>,
    ) {
        let mut cache = cache;
        let context = zmq::Context::new();
        let pub_socket = match context.socket(zmq::PUB) {
            Ok(socket) => socket,
            Err(error) => {
                let _ = ready_sender.send(Err(error.to_string()));
                return;
            }
        };
        let snapshot_socket = match context.socket(zmq::REP) {
            Ok(socket) => socket,
            Err(error) => {
                let _ = ready_sender.send(Err(error.to_string()));
                return;
            }
        };
        if let Err(error) = pub_socket
            .set_linger(0)
            .and_then(|()| pub_socket.bind(&pub_bind_address))
            .and_then(|()| snapshot_socket.set_linger(0))
            .and_then(|()| snapshot_socket.bind(&snapshot_bind_address))
        {
            let _ = ready_sender.send(Err(error.to_string()));
            return;
        }
        let mut cursor = initial.sequence_cut;
        let publisher_id = initial.publisher_id;
        let data_parallel_rank = initial.data_parallel_rank;
        if ready_sender.send(Ok(())).is_err() {
            return;
        }

        while !stop.load(Ordering::Acquire) {
            while let Ok(updated_cache) = cache_updates.try_recv() {
                cache = updated_cache;
            }
            if let Err(error) = Self::publish_available(
                &pub_socket,
                &cache,
                &topic,
                &model_name,
                data_parallel_rank,
                publisher_id,
                &mut cursor,
            ) {
                tracing::warn!(%error, %topic, "failed to publish KV-cache events");
            }

            let mut poll_items = [snapshot_socket.as_poll_item(zmq::POLLIN)];
            match zmq::poll(&mut poll_items, 10) {
                Ok(_) if poll_items[0].is_readable() => {
                    if let Err(error) = Self::answer_snapshot(
                        &snapshot_socket,
                        &cache,
                        &model_name,
                        publisher_id,
                        data_parallel_rank,
                    ) {
                        tracing::warn!(%error, %topic, "failed to answer KV-cache snapshot request");
                    }
                }
                Ok(_) => {}
                Err(zmq::Error::EINTR) => continue,
                Err(error) => {
                    tracing::error!(%error, %topic, "KV event poll failed");
                    thread::sleep(Duration::from_millis(100));
                }
            }
        }
    }

    fn publish_available(
        socket: &zmq::Socket,
        cache: &PagedCache,
        topic: &str,
        model_name: &str,
        data_parallel_rank: u32,
        publisher_id: [u8; 16],
        cursor: &mut Option<u64>,
    ) -> Result<(), ServeError> {
        match cache.prefix_events_after(*cursor)? {
            super::PrefixEventReplay::Available(batches) => {
                for batch in batches {
                    Self::send_batch(
                        socket,
                        topic,
                        &batch,
                        model_name,
                        data_parallel_rank,
                        publisher_id,
                    )?;
                    *cursor = Some(batch.sequence);
                }
            }
            super::PrefixEventReplay::SnapshotRequired {
                latest_sequence, ..
            } => {
                let snapshot = cache.prefix_event_snapshot()?;
                let sequence = snapshot.sequence_cut.or(latest_sequence);
                let Some(sequence) = sequence else {
                    return Ok(());
                };
                let mut events = Vec::with_capacity(snapshot.blocks.len() + 1);
                events.push(PrefixCacheEvent::AllBlocksCleared);
                events.extend(
                    snapshot
                        .blocks
                        .iter()
                        .cloned()
                        .map(PrefixCacheEvent::BlockStored),
                );
                let batch = PrefixEventBatch { sequence, events };
                Self::send_batch(
                    socket,
                    topic,
                    &batch,
                    model_name,
                    data_parallel_rank,
                    publisher_id,
                )?;
                *cursor = Some(sequence);
            }
        }
        Ok(())
    }

    fn send_batch(
        socket: &zmq::Socket,
        topic: &str,
        batch: &PrefixEventBatch,
        model_name: &str,
        data_parallel_rank: u32,
        publisher_id: [u8; 16],
    ) -> Result<(), ServeError> {
        if topic.rsplit('@').next() != Some(model_name) {
            return Err(ServeError::Internal(
                "KV event topic and model identity disagree".into(),
            ));
        }
        let frames = encode_live_message(topic, batch, data_parallel_rank, publisher_id)?;
        socket
            .send_multipart(frames.iter(), 0)
            .map_err(|error| ServeError::Transport(format!("publish KV event batch: {error}")))
    }

    fn answer_snapshot(
        socket: &zmq::Socket,
        cache: &PagedCache,
        model_name: &str,
        publisher_id: [u8; 16],
        data_parallel_rank: u32,
    ) -> Result<(), ServeError> {
        let request = socket.recv_bytes(0).map_err(|error| {
            ServeError::Transport(format!("receive KV snapshot request: {error}"))
        })?;
        let frames = if request == b"snapshot" {
            match cache
                .prefix_event_snapshot()
                .and_then(|snapshot| encode_snapshot_reply(&snapshot, model_name))
            {
                Ok(frames) => frames,
                Err(error) => {
                    tracing::warn!(%error, "native KV snapshot unavailable; replying with an empty reset");
                    encode_empty_reset_snapshot(publisher_id, data_parallel_rank)?
                }
            }
        } else {
            vec![(-2i64).to_be_bytes().to_vec(), publisher_id.to_vec()]
        };
        socket
            .send_multipart(frames.iter(), 0)
            .map_err(|error| ServeError::Transport(format!("send KV snapshot reply: {error}")))
    }
}

impl Drop for LlmdEventPublisher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{net::TcpListener, thread::sleep};

    use super::*;
    use crate::execution::cache::{
        CacheEventIdentity, CacheNamespace, PagedPoolConfig, PrefixEventJournal,
    };

    fn reserve_port() -> u16 {
        TcpListener::bind(("127.0.0.1", 0))
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    #[test]
    fn publisher_serves_live_vllm_frames_and_authoritative_snapshot() {
        let pub_address = format!("tcp://127.0.0.1:{}", reserve_port());
        let snapshot_address = format!("tcp://127.0.0.1:{}", reserve_port());
        let cache = PagedCache::new_with_event_journal(
            vec![PagedPoolConfig::new(2, 4).unwrap()],
            PrefixEventJournal::new(0),
        )
        .unwrap();
        let publisher = LlmdEventPublisher::start(
            cache.clone(),
            "pod-a".into(),
            "test-model".into(),
            pub_address.clone(),
            snapshot_address.clone(),
        )
        .unwrap();

        let context = zmq::Context::new();
        let subscriber = context.socket(zmq::SUB).unwrap();
        subscriber.set_rcvtimeo(3000).unwrap();
        subscriber.set_subscribe(b"kv@pod-a@test-model").unwrap();
        subscriber.connect(&pub_address).unwrap();
        sleep(Duration::from_millis(100));

        let namespace =
            CacheNamespace::new("native-scope").with_event_identity(CacheEventIdentity {
                model_name: "test-model".into(),
                llmd_cache_salt: "tenant".into(),
                llmd_lora_name: None,
            });
        let mut sequence = cache.reserve_sequence(namespace, vec![1, 2, 3, 4]).unwrap();
        sequence.reserve_append(0, &[1, 2, 3, 4]).unwrap();
        sequence.commit_append(0, 4).unwrap();
        drop(sequence);

        let live_frames = subscriber.recv_multipart(0).unwrap();
        assert_eq!(live_frames.len(), 3);
        assert_eq!(live_frames[0], b"kv@pod-a@test-model");
        assert_eq!(live_frames[1], 0u64.to_be_bytes());
        assert_eq!(live_frames[2][0], 0x94);
        assert!(
            live_frames[2]
                .windows(b"BlockStored".len())
                .any(|bytes| bytes == b"BlockStored")
        );
        assert!(
            live_frames[2]
                .windows(b"tenant".len())
                .any(|bytes| bytes == b"tenant")
        );

        let snapshot_request = context.socket(zmq::REQ).unwrap();
        snapshot_request.set_rcvtimeo(3000).unwrap();
        snapshot_request.connect(&snapshot_address).unwrap();
        snapshot_request.send(b"snapshot".as_slice(), 0).unwrap();
        let snapshot_frames = snapshot_request.recv_multipart(0).unwrap();
        assert_eq!(snapshot_frames.len(), 3);
        assert_eq!(
            i64::from_be_bytes(snapshot_frames[0].as_slice().try_into().unwrap()),
            0
        );
        assert_eq!(snapshot_frames[1].len(), 16);
        assert_eq!(snapshot_frames[2][0], 0x94);
        assert!(
            snapshot_frames[2]
                .windows(b"BlockStored".len())
                .any(|bytes| bytes == b"BlockStored")
        );

        drop(publisher);
    }
}
