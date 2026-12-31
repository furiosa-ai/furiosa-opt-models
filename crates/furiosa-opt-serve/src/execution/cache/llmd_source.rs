//! Per-decoder-group llm-d-compatible vLLM KV-event source.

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
    EventWireProfile, PagedCache, PrefixCacheEvent, PrefixEventReplay, ServeError,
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
        dynamo_pub_bind_address: Option<String>,
        replay_bind_address: Option<String>,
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
                run_publisher(
                    cache,
                    topic,
                    model_name,
                    pub_bind_address,
                    snapshot_bind_address,
                    dynamo_pub_bind_address,
                    replay_bind_address,
                    initial,
                    cache_update_receiver,
                    thread_stop,
                    ready_sender,
                );
            })
            .map_err(|error| {
                ServeError::Transport(format!("start llm-d KV event thread: {error}"))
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
                    "bind llm-d KV event sockets: {error}"
                )))
            }
            Err(error) => {
                let _ = thread.join();
                Err(ServeError::Transport(format!(
                    "llm-d KV event thread stopped before becoming ready: {error}"
                )))
            }
        }
    }

    pub(crate) fn replace_cache(&self, cache: PagedCache) {
        if self.cache_updates.send(cache).is_err() {
            tracing::error!("llm-d KV event source stopped before cache replacement");
        }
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

fn run_publisher(
    cache: PagedCache,
    topic: String,
    model_name: String,
    pub_bind_address: String,
    snapshot_bind_address: String,
    dynamo_pub_bind_address: Option<String>,
    replay_bind_address: Option<String>,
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
    let dynamo_pub_socket = match dynamo_pub_bind_address {
        Some(address) => match context.socket(zmq::PUB) {
            Ok(socket) => {
                if let Err(error) = socket.set_linger(0).and_then(|()| socket.bind(&address)) {
                    let _ = ready_sender.send(Err(error.to_string()));
                    return;
                }
                Some(socket)
            }
            Err(error) => {
                let _ = ready_sender.send(Err(error.to_string()));
                return;
            }
        },
        None => None,
    };
    let replay_socket = match replay_bind_address {
        Some(address) => match context.socket(zmq::ROUTER) {
            Ok(socket) => {
                if let Err(error) = socket.set_linger(0).and_then(|()| socket.bind(&address)) {
                    let _ = ready_sender.send(Err(error.to_string()));
                    return;
                }
                Some(socket)
            }
            Err(error) => {
                let _ = ready_sender.send(Err(error.to_string()));
                return;
            }
        },
        None => None,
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
    let mut llmd_cursor = initial.sequence_cut;
    let mut dynamo_cursor = initial.sequence_cut;
    let publisher_id = initial.publisher_id;
    let data_parallel_rank = initial.data_parallel_rank;
    if ready_sender.send(Ok(())).is_err() {
        return;
    }

    while !stop.load(Ordering::Acquire) {
        while let Ok(updated_cache) = cache_updates.try_recv() {
            cache = updated_cache;
        }
        if let Err(error) = publish_available(
            &pub_socket,
            &cache,
            &topic,
            &model_name,
            data_parallel_rank,
            publisher_id,
            EventWireProfile::Llmd,
            &mut llmd_cursor,
        ) {
            tracing::warn!(%error, %topic, "failed to publish llm-d KV-cache events");
        }
        if let Some(dynamo_pub_socket) = &dynamo_pub_socket {
            if let Err(error) = publish_available(
                dynamo_pub_socket,
                &cache,
                &topic,
                &model_name,
                data_parallel_rank,
                publisher_id,
                EventWireProfile::Dynamo,
                &mut dynamo_cursor,
            ) {
                tracing::warn!(%error, %topic, "failed to publish Ray SelectionService KV-cache events");
            }
        }

        let mut poll_items = vec![snapshot_socket.as_poll_item(zmq::POLLIN)];
        if let Some(replay_socket) = &replay_socket {
            poll_items.push(replay_socket.as_poll_item(zmq::POLLIN));
        }
        match zmq::poll(&mut poll_items, 10) {
            Ok(_) if poll_items[0].is_readable() => {
                if let Err(error) = answer_snapshot(
                    &snapshot_socket,
                    &cache,
                    &model_name,
                    publisher_id,
                    data_parallel_rank,
                ) {
                    tracing::warn!(%error, %topic, "failed to answer KV-cache snapshot request");
                }
            }
            Ok(_) if poll_items.get(1).is_some_and(zmq::PollItem::is_readable) => {
                if let Some(replay_socket) = &replay_socket {
                    if let Err(error) = answer_replay(
                        replay_socket,
                        &cache,
                        &topic,
                        &model_name,
                        publisher_id,
                        data_parallel_rank,
                        EventWireProfile::Dynamo,
                    ) {
                        tracing::warn!(%error, %topic, "failed to answer KV-cache replay request");
                    }
                }
            }
            Ok(_) => {}
            Err(zmq::Error::EINTR) => continue,
            Err(error) => {
                tracing::error!(%error, %topic, "llm-d KV event poll failed");
                thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

fn answer_replay(
    socket: &zmq::Socket,
    cache: &PagedCache,
    topic: &str,
    model_name: &str,
    publisher_id: [u8; 16],
    data_parallel_rank: u32,
    profile: EventWireProfile,
) -> Result<(), ServeError> {
    let request = socket
        .recv_multipart(0)
        .map_err(|error| ServeError::Transport(format!("receive KV replay request: {error}")))?;
    if request.len() != 3 || !request[1].is_empty() || request[2].len() != 8 {
        return Err(ServeError::InvalidRequest(
            "invalid Dynamo KV replay request frames".into(),
        ));
    }
    let identity = request[0].clone();
    let start_sequence = u64::from_be_bytes(
        request[2]
            .as_slice()
            .try_into()
            .expect("length checked above"),
    );
    let replay = cache.prefix_events_after(start_sequence.checked_sub(1))?;
    let batches = match replay {
        PrefixEventReplay::Available(batches) => batches,
        PrefixEventReplay::SnapshotRequired { .. } => {
            let snapshot = cache.prefix_event_snapshot()?;
            if let Some(sequence) = snapshot.sequence_cut {
                let mut events = Vec::with_capacity(snapshot.blocks.len() + 1);
                events.push(PrefixCacheEvent::AllBlocksCleared);
                events.extend(
                    snapshot
                        .blocks
                        .into_iter()
                        .map(PrefixCacheEvent::BlockStored),
                );
                vec![PrefixEventBatch { sequence, events }]
            } else {
                Vec::new()
            }
        }
    };

    for batch in batches {
        let frames = encode_live_message(profile, topic, &batch, data_parallel_rank, publisher_id)?;
        let mut response = vec![identity.clone(), Vec::new()];
        response.extend(frames);
        socket
            .send_multipart(response.iter(), 0)
            .map_err(|error| ServeError::Transport(format!("send KV replay batch: {error}")))?;
    }
    let mut done = vec![identity, Vec::new(), topic.as_bytes().to_vec()];
    done.push(u64::MAX.to_be_bytes().to_vec());
    done.push(Vec::new());
    socket
        .send_multipart(done.iter(), 0)
        .map_err(|error| ServeError::Transport(format!("finish KV replay response: {error}")))
}

fn publish_available(
    socket: &zmq::Socket,
    cache: &PagedCache,
    topic: &str,
    model_name: &str,
    data_parallel_rank: u32,
    publisher_id: [u8; 16],
    profile: EventWireProfile,
    cursor: &mut Option<u64>,
) -> Result<(), ServeError> {
    match cache.prefix_events_after(*cursor)? {
        PrefixEventReplay::Available(batches) => {
            for batch in batches {
                send_batch(
                    socket,
                    topic,
                    &batch,
                    model_name,
                    data_parallel_rank,
                    publisher_id,
                    profile,
                )?;
                *cursor = Some(batch.sequence);
            }
        }
        PrefixEventReplay::SnapshotRequired {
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
            send_batch(
                socket,
                topic,
                &batch,
                model_name,
                data_parallel_rank,
                publisher_id,
                profile,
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
    profile: EventWireProfile,
) -> Result<(), ServeError> {
    if topic.rsplit('@').next() != Some(model_name) {
        return Err(ServeError::Internal(
            "llm-d event topic and model identity disagree".into(),
        ));
    }
    let frames = encode_live_message(profile, topic, batch, data_parallel_rank, publisher_id)?;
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
    let request = socket
        .recv_bytes(0)
        .map_err(|error| ServeError::Transport(format!("receive KV snapshot request: {error}")))?;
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

    fn cache_with_events() -> PagedCache {
        let cache = PagedCache::new_with_event_journal(
            vec![PagedPoolConfig::new(2, 4).unwrap()],
            PrefixEventJournal::new(0),
        )
        .unwrap();
        let namespace =
            CacheNamespace::new("native-scope").with_event_identity(CacheEventIdentity {
                model_name: "test-model".into(),
                llmd_cache_salt: "tenant".into(),
                dynamo_cache_salt: "[\"revision\",\"tenant\"]".into(),
                llmd_lora_name: None,
            });
        let mut sequence = cache.reserve_sequence(namespace, vec![1, 2, 3, 4]).unwrap();
        sequence.reserve_append(0, &[1, 2, 3, 4]).unwrap();
        sequence.commit_append(0, 4).unwrap();
        drop(sequence);
        cache
    }

    #[test]
    fn publisher_serves_live_vllm_frames_and_authoritative_snapshot() {
        let pub_port = reserve_port();
        let snapshot_port = reserve_port();
        let dynamo_pub_port = reserve_port();
        let replay_port = reserve_port();
        let pub_address = format!("tcp://127.0.0.1:{pub_port}");
        let snapshot_address = format!("tcp://127.0.0.1:{snapshot_port}");
        let dynamo_pub_address = format!("tcp://127.0.0.1:{dynamo_pub_port}");
        let replay_address = format!("tcp://127.0.0.1:{replay_port}");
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
            Some(dynamo_pub_address.clone()),
            Some(replay_address.clone()),
        )
        .unwrap();

        let context = zmq::Context::new();
        let subscriber = context.socket(zmq::SUB).unwrap();
        subscriber.set_rcvtimeo(3000).unwrap();
        subscriber.set_subscribe(b"kv@pod-a@test-model").unwrap();
        subscriber.connect(&pub_address).unwrap();
        let dynamo_subscriber = context.socket(zmq::SUB).unwrap();
        dynamo_subscriber.set_rcvtimeo(3000).unwrap();
        dynamo_subscriber
            .set_subscribe(b"kv@pod-a@test-model")
            .unwrap();
        dynamo_subscriber.connect(&dynamo_pub_address).unwrap();
        sleep(Duration::from_millis(100));

        let namespace =
            CacheNamespace::new("native-scope").with_event_identity(CacheEventIdentity {
                model_name: "test-model".into(),
                llmd_cache_salt: "tenant".into(),
                dynamo_cache_salt: "[\"revision\",\"tenant\"]".into(),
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
        let dynamo_frames = dynamo_subscriber.recv_multipart(0).unwrap();
        assert_eq!(dynamo_frames.len(), 3);
        assert_eq!(dynamo_frames[0], b"kv@pod-a@test-model");
        assert_eq!(dynamo_frames[1], 0u64.to_be_bytes());
        assert!(
            dynamo_frames[2]
                .windows(b"dynamo-cache-salt:[\"revision\",\"tenant\"]".len())
                .any(|bytes| bytes == b"dynamo-cache-salt:[\"revision\",\"tenant\"]")
        );
        assert!(
            dynamo_frames[2]
                .windows(b"cache_salt".len())
                .any(|bytes| bytes == b"cache_salt")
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

        let replay_request = context.socket(zmq::DEALER).unwrap();
        replay_request.set_rcvtimeo(3000).unwrap();
        replay_request.connect(&replay_address).unwrap();
        replay_request
            .send_multipart([Vec::new(), 0u64.to_be_bytes().to_vec()], 0)
            .unwrap();
        let replay_frames = replay_request.recv_multipart(0).unwrap();
        assert_eq!(replay_frames.len(), 4);
        assert!(replay_frames[0].is_empty());
        assert_eq!(replay_frames[1], b"kv@pod-a@test-model");
        assert_eq!(replay_frames[2], 0u64.to_be_bytes());
        assert!(
            replay_frames[3]
                .windows(b"BlockStored".len())
                .any(|bytes| bytes == b"BlockStored")
        );
        assert!(
            replay_frames[3]
                .windows(b"dynamo-cache-salt:[\"revision\",\"tenant\"]".len())
                .any(|bytes| bytes == b"dynamo-cache-salt:[\"revision\",\"tenant\"]")
        );
        let replay_done = replay_request.recv_multipart(0).unwrap();
        assert_eq!(replay_done.len(), 4);
        assert!(replay_done[0].is_empty());
        assert_eq!(replay_done[1], b"kv@pod-a@test-model");
        assert_eq!(replay_done[2], u64::MAX.to_be_bytes());
        assert!(replay_done[3].is_empty());

        drop(publisher);
    }

    #[test]
    fn publisher_starts_with_the_original_llm_d_only_endpoint_config() {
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
            None,
            None,
        )
        .unwrap();

        let context = zmq::Context::new();
        let subscriber = context.socket(zmq::SUB).unwrap();
        subscriber.set_rcvtimeo(3000).unwrap();
        subscriber.set_subscribe(b"kv@pod-a@test-model").unwrap();
        subscriber.connect(&pub_address).unwrap();
        let snapshot_socket = context.socket(zmq::REQ).unwrap();
        snapshot_socket.set_rcvtimeo(3000).unwrap();
        snapshot_socket.connect(&snapshot_address).unwrap();
        sleep(Duration::from_millis(100));

        let namespace =
            CacheNamespace::new("native-scope").with_event_identity(CacheEventIdentity {
                model_name: "test-model".into(),
                llmd_cache_salt: "tenant".into(),
                dynamo_cache_salt: "[\"revision\",\"tenant\"]".into(),
                llmd_lora_name: None,
            });
        let mut sequence = cache.reserve_sequence(namespace, vec![1, 2, 3, 4]).unwrap();
        sequence.reserve_append(0, &[1, 2, 3, 4]).unwrap();
        sequence.commit_append(0, 4).unwrap();
        drop(sequence);

        let live = subscriber.recv_multipart(0).unwrap();
        assert_eq!(live.len(), 3);
        assert_eq!(live[0], b"kv@pod-a@test-model");

        snapshot_socket.send(b"snapshot".as_slice(), 0).unwrap();
        let snapshot = snapshot_socket.recv_multipart(0).unwrap();
        assert_eq!(snapshot.len(), 3);

        drop(publisher);
    }
}
