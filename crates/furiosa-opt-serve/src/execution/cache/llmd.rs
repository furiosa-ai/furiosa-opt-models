//! llm-d v1.1's vLLM MessagePack event wire format.
//!
//! This module encodes the established upstream event shapes. It does not own
//! cache residency or calculate request block hashes: llm-d computes those
//! from these token IDs and the request's model/cache-salt/LoRA fields.

use std::time::{SystemTime, UNIX_EPOCH};

use super::{
    CacheEventIdentity, EventWireProfile, PrefixCacheEvent, PrefixEventBlock, PrefixEventSnapshot,
    ServeError, events::PrefixEventBatch,
};

const EVENT_MEDIUM: &str = "GPU";
const CACHE_GROUP_INDEX: u64 = 0;

/// Encode one vLLM-compatible PUB multipart message for llm-d v1.1.
///
/// The caller must use a topic whose suffix is the configured llm-d target
/// model and whose prefix matches its `kv-events-source` topic filter.
pub(crate) fn encode_live_message(
    profile: EventWireProfile,
    topic: &str,
    batch: &PrefixEventBatch,
    data_parallel_rank: u32,
    publisher_id: [u8; 16],
) -> Result<[Vec<u8>; 3], ServeError> {
    let model_name = topic.rsplit('@').next().unwrap_or_default();
    validate_model_identity(&batch.events, model_name)?;
    let payload = encode_batch(
        timestamp(),
        &batch.events,
        data_parallel_rank,
        publisher_id,
        profile,
    )?;
    Ok([
        topic.as_bytes().to_vec(),
        batch.sequence.to_be_bytes().to_vec(),
        payload,
    ])
}

/// Encode llm-d's non-chunked vLLM REQ snapshot reply.
///
/// The first frame is the signed 64-bit live sequence cut (`-1` for an empty
/// journal), the second is this process epoch's publisher UUID, and remaining
/// frames are standard vLLM MessagePack batches. One block per stored event
/// preserves the native PrefixIndex's parent chain.
pub(crate) fn encode_snapshot_reply(
    snapshot: &PrefixEventSnapshot,
    model_name: &str,
) -> Result<Vec<Vec<u8>>, ServeError> {
    let snapshot_events = snapshot
        .blocks
        .iter()
        .cloned()
        .map(PrefixCacheEvent::BlockStored)
        .collect::<Vec<_>>();
    validate_model_identity(&snapshot_events, model_name)?;
    let cut = snapshot
        .sequence_cut
        .map_or(-1, |sequence| i64::try_from(sequence).unwrap_or(i64::MAX));
    if snapshot
        .sequence_cut
        .is_some_and(|sequence| i64::try_from(sequence).is_err())
    {
        return Err(ServeError::Internal(
            "llm-d sequence cursor exceeds signed 64-bit range".into(),
        ));
    }
    let mut frames = vec![cut.to_be_bytes().to_vec(), snapshot.publisher_id.to_vec()];
    if !snapshot.blocks.is_empty() {
        frames.push(encode_batch(
            timestamp(),
            &snapshot_events,
            snapshot.data_parallel_rank,
            snapshot.publisher_id,
            EventWireProfile::Llmd,
        )?);
    }
    Ok(frames)
}

/// Return an empty authoritative reset if the native cache snapshot cannot be read.
///
/// Reporting cut `-1` deliberately discards all routing hints. A later live
/// sequence will make any gap visible to the upstream event source.
pub(crate) fn encode_empty_reset_snapshot(
    publisher_id: [u8; 16],
    data_parallel_rank: u32,
) -> Result<Vec<Vec<u8>>, ServeError> {
    let events = [PrefixCacheEvent::AllBlocksCleared];
    Ok(vec![
        (-1i64).to_be_bytes().to_vec(),
        publisher_id.to_vec(),
        encode_batch(
            timestamp(),
            &events,
            data_parallel_rank,
            publisher_id,
            EventWireProfile::Llmd,
        )?,
    ])
}

fn validate_model_identity(
    events: &[PrefixCacheEvent],
    expected_model: &str,
) -> Result<(), ServeError> {
    for identity in events.iter().filter_map(|event| match event {
        PrefixCacheEvent::BlockStored(block) => block.namespace.event_identity(),
        PrefixCacheEvent::BlockRemoved { .. } | PrefixCacheEvent::AllBlocksCleared => None,
    }) {
        if identity.model_name != expected_model {
            return Err(ServeError::Unsupported(format!(
                "llm-d topic model {expected_model:?} does not match native cache model {:?}",
                identity.model_name
            )));
        }
    }
    Ok(())
}

fn timestamp() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

fn encode_batch(
    timestamp: f64,
    events: &[PrefixCacheEvent],
    data_parallel_rank: u32,
    publisher_id: [u8; 16],
    profile: EventWireProfile,
) -> Result<Vec<u8>, ServeError> {
    let mut output = Vec::new();
    // llm-d v1.1 detects the publisher epoch from the 4-item array's last bin.
    array(&mut output, 4)?;
    output.push(0xcb);
    output.extend_from_slice(&timestamp.to_be_bytes());
    array(&mut output, events.len())?;
    for event in events {
        encode_event(&mut output, event, profile)?;
    }
    uint(&mut output, u64::from(data_parallel_rank));
    binary(&mut output, &publisher_id)?;
    Ok(output)
}

fn encode_event(
    output: &mut Vec<u8>,
    event: &PrefixCacheEvent,
    profile: EventWireProfile,
) -> Result<(), ServeError> {
    match event {
        PrefixCacheEvent::BlockStored(block) => encode_block_stored(output, block, profile),
        PrefixCacheEvent::BlockRemoved { block_id, .. } => {
            map(output, 4)?;
            field_string(output, "type", "BlockRemoved")?;
            field_key(output, "block_hashes")?;
            array(output, 1)?;
            uint(output, *block_id);
            field_string(output, "medium", EVENT_MEDIUM)?;
            field_key(output, "group_idx")?;
            uint(output, CACHE_GROUP_INDEX);
            Ok(())
        }
        PrefixCacheEvent::AllBlocksCleared => {
            map(output, 1)?;
            field_string(output, "type", "AllBlocksCleared")
        }
    }
}

fn encode_block_stored(
    output: &mut Vec<u8>,
    block: &PrefixEventBlock,
    profile: EventWireProfile,
) -> Result<(), ServeError> {
    let identity = block.namespace.event_identity().ok_or_else(|| {
        ServeError::Unsupported(
            "external KV events require a canonical model/tenant cache identity".into(),
        )
    })?;

    // vLLM's tagged map schema. The first page of each native namespace carries
    // its cache salt; subsequent pages inherit it through the parent hash.
    let fields = match profile {
        EventWireProfile::Llmd => 11,
        EventWireProfile::Dynamo => 12,
    };
    map(output, fields)?;
    field_string(output, "type", "BlockStored")?;
    field_key(output, "block_hashes")?;
    array(output, 1)?;
    uint(output, block.block_id);
    field_key(output, "parent_block_hash")?;
    if let Some(parent) = block.parent_block_id {
        uint(output, parent);
    } else {
        output.push(0xc0);
    }
    field_key(output, "token_ids")?;
    array(output, block.token_ids.len())?;
    for token in &block.token_ids {
        uint(output, u64::from(*token));
    }
    field_key(output, "block_size")?;
    uint(
        output,
        u64::try_from(block.block_size)
            .map_err(|_| ServeError::Internal("cache block size exceeds u64".into()))?,
    );
    field_key(output, "lora_id")?;
    output.push(0xc0);
    field_string(output, "medium", EVENT_MEDIUM)?;
    field_key(output, "lora_name")?;
    optional_string(output, identity.llmd_lora_name.as_deref())?;
    field_key(output, "group_idx")?;
    uint(output, CACHE_GROUP_INDEX);
    field_string(output, "kv_cache_spec_kind", "full_attention")?;
    field_key(output, "extra_keys")?;
    encode_extra_keys(output, block, identity, profile)?;
    if matches!(profile, EventWireProfile::Dynamo) {
        field_string(output, "cache_salt", &identity.dynamo_cache_salt)?;
    }
    Ok(())
}

fn encode_extra_keys(
    output: &mut Vec<u8>,
    block: &PrefixEventBlock,
    identity: &CacheEventIdentity,
    profile: EventWireProfile,
) -> Result<(), ServeError> {
    let has_lora = identity.llmd_lora_name.is_some();
    let has_salt = block.parent_block_id.is_none();
    if !has_lora && !has_salt {
        output.push(0xc0);
        return Ok(());
    }
    array(output, 1)?;
    array(output, usize::from(has_lora) + usize::from(has_salt))?;
    if let Some(lora_name) = &identity.llmd_lora_name {
        string(output, lora_name)?;
    }
    if has_salt {
        match profile {
            EventWireProfile::Llmd => string(output, &identity.llmd_cache_salt)?,
            EventWireProfile::Dynamo => string(
                output,
                &format!("dynamo-cache-salt:{}", identity.dynamo_cache_salt),
            )?,
        }
    }
    Ok(())
}

fn field_string(output: &mut Vec<u8>, key: &str, value: &str) -> Result<(), ServeError> {
    string(output, key)?;
    string(output, value)
}

fn field_key(output: &mut Vec<u8>, key: &str) -> Result<(), ServeError> {
    string(output, key)
}

fn optional_string(output: &mut Vec<u8>, value: Option<&str>) -> Result<(), ServeError> {
    match value {
        Some(value) => string(output, value),
        None => {
            output.push(0xc0);
            Ok(())
        }
    }
}

fn array(output: &mut Vec<u8>, count: usize) -> Result<(), ServeError> {
    match count {
        0..=15 => output.push(0x90 | u8::try_from(count).expect("fixarray count")),
        16..=65_535 => {
            output.push(0xdc);
            output.extend_from_slice(&u16::try_from(count).expect("array16 count").to_be_bytes());
        }
        _ => {
            output.push(0xdd);
            output.extend_from_slice(
                &u32::try_from(count)
                    .map_err(|_| ServeError::Internal("MessagePack array exceeds u32".into()))?
                    .to_be_bytes(),
            );
        }
    }
    Ok(())
}

fn map(output: &mut Vec<u8>, count: usize) -> Result<(), ServeError> {
    match count {
        0..=15 => output.push(0x80 | u8::try_from(count).expect("fixmap count")),
        16..=65_535 => {
            output.push(0xde);
            output.extend_from_slice(&u16::try_from(count).expect("map16 count").to_be_bytes());
        }
        _ => {
            output.push(0xdf);
            output.extend_from_slice(
                &u32::try_from(count)
                    .map_err(|_| ServeError::Internal("MessagePack map exceeds u32".into()))?
                    .to_be_bytes(),
            );
        }
    }
    Ok(())
}

fn string(output: &mut Vec<u8>, value: &str) -> Result<(), ServeError> {
    let length = value.len();
    match length {
        0..=31 => output.push(0xa0 | u8::try_from(length).expect("fixstr length")),
        32..=255 => {
            output.push(0xd9);
            output.push(u8::try_from(length).expect("str8 length"));
        }
        256..=65_535 => {
            output.push(0xda);
            output.extend_from_slice(&u16::try_from(length).expect("str16 length").to_be_bytes());
        }
        _ => {
            output.push(0xdb);
            output.extend_from_slice(
                &u32::try_from(length)
                    .map_err(|_| ServeError::Internal("MessagePack string exceeds u32".into()))?
                    .to_be_bytes(),
            );
        }
    }
    output.extend_from_slice(value.as_bytes());
    Ok(())
}

fn binary(output: &mut Vec<u8>, value: &[u8]) -> Result<(), ServeError> {
    match value.len() {
        length @ 0..=255 => {
            output.push(0xc4);
            output.push(u8::try_from(length).expect("bin8 length"));
        }
        length @ 256..=65_535 => {
            output.push(0xc5);
            output.extend_from_slice(&u16::try_from(length).expect("bin16 length").to_be_bytes());
        }
        length => {
            output.push(0xc6);
            output.extend_from_slice(
                &u32::try_from(length)
                    .map_err(|_| ServeError::Internal("MessagePack binary exceeds u32".into()))?
                    .to_be_bytes(),
            );
        }
    }
    output.extend_from_slice(value);
    Ok(())
}

fn uint(output: &mut Vec<u8>, value: u64) {
    match value {
        0..=0x7f => output.push(value as u8),
        0x80..=255 => {
            output.push(0xcc);
            output.push(value as u8);
        }
        0x100..=65_535 => {
            output.push(0xcd);
            output.extend_from_slice(&(value as u16).to_be_bytes());
        }
        0x1_0000..=4_294_967_295 => {
            output.push(0xce);
            output.extend_from_slice(&(value as u32).to_be_bytes());
        }
        _ => {
            output.push(0xcf);
            output.extend_from_slice(&value.to_be_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::cache::{CacheEventIdentity, CacheNamespace};

    fn snapshot() -> PrefixEventSnapshot {
        PrefixEventSnapshot {
            publisher_id: [0x5a; 16],
            data_parallel_rank: 2,
            sequence_cut: Some(7),
            block_size: Some(2),
            blocks: vec![PrefixEventBlock {
                block_id: 41,
                parent_block_id: None,
                namespace: CacheNamespace::new("internal-scope").with_event_identity(
                    CacheEventIdentity {
                        model_name: "model-alias".into(),
                        llmd_cache_salt: "tenant-a".into(),
                        dynamo_cache_salt: "[\"rev-1\",\"tenant-a\"]".into(),
                        llmd_lora_name: Some("adapter-a".into()),
                    },
                ),
                token_ids: vec![1, 2],
                block_size: 2,
            }],
        }
    }

    #[test]
    fn snapshot_reply_has_llmd_cut_uuid_and_vllm_batch_frames() {
        let frames = encode_snapshot_reply(&snapshot(), "model-alias").unwrap();
        assert_eq!(frames[0], 7i64.to_be_bytes());
        assert_eq!(frames[1], [0x5a; 16]);
        assert_eq!(
            frames[2][0], 0x94,
            "batch is [timestamp, events, rank, uuid]"
        );
        assert!(
            frames[2].windows(18).any(|window| {
                window[0] == 0xc4 && window[1] == 16 && window[2..] == [0x5a; 16]
            })
        );
        assert!(
            frames[2]
                .windows(b"BlockStored".len())
                .any(|bytes| { bytes == b"BlockStored" })
        );
        assert!(
            frames[2]
                .windows(b"adapter-a".len())
                .any(|bytes| { bytes == b"adapter-a" })
        );
        assert!(
            frames[2]
                .windows(b"tenant-a".len())
                .any(|bytes| { bytes == b"tenant-a" })
        );
    }

    #[test]
    fn live_message_uses_topic_big_endian_cursor_and_vllm_payload() {
        let batch = PrefixEventBatch {
            sequence: 0x0102,
            events: vec![PrefixCacheEvent::AllBlocksCleared],
        };
        let frames = encode_live_message(
            EventWireProfile::Llmd,
            "kv@pod-a@model-alias",
            &batch,
            0,
            [0x11; 16],
        )
        .unwrap();
        assert_eq!(frames[0], b"kv@pod-a@model-alias");
        assert_eq!(frames[1], 0x0102u64.to_be_bytes());
        assert_eq!(frames[2][0], 0x94);
        assert!(
            frames[2]
                .windows(b"AllBlocksCleared".len())
                .any(|bytes| bytes == b"AllBlocksCleared")
        );
    }

    #[test]
    fn snapshot_uses_minus_one_cut_before_any_mutation() {
        let mut empty = snapshot();
        empty.sequence_cut = None;
        empty.blocks.clear();
        let frames = encode_snapshot_reply(&empty, "model-alias").unwrap();
        assert_eq!(frames, vec![(-1i64).to_be_bytes().to_vec(), vec![0x5a; 16]]);
    }

    #[test]
    fn vllm_event_matches_pinned_llmd_consumer_fixture() {
        let event = PrefixCacheEvent::BlockStored(PrefixEventBlock {
            block_id: 41,
            parent_block_id: None,
            namespace: CacheNamespace::new("native-scope").with_event_identity(
                CacheEventIdentity {
                    model_name: "model-alias".into(),
                    llmd_cache_salt: "tenant-a".into(),
                    dynamo_cache_salt: "[\"rev-1\",\"tenant-a\"]".into(),
                    llmd_lora_name: None,
                },
            ),
            token_ids: vec![1, 2],
            block_size: 2,
        });
        let encoded = encode_batch(1.5, &[event], 0, [0x5a; 16], EventWireProfile::Llmd).unwrap();
        let expected = decode_hex(include_str!(
            "../../../tests/fixtures/llmd-v1.1-vllm-event.hex"
        ));
        assert_eq!(encoded, expected);
    }

    #[test]
    fn dynamo_event_uses_its_tagged_salt_namespace_without_changing_llmd_wire() {
        let event = PrefixCacheEvent::BlockStored(PrefixEventBlock {
            block_id: 41,
            parent_block_id: None,
            namespace: CacheNamespace::new("native-scope").with_event_identity(
                CacheEventIdentity {
                    model_name: "model-alias".into(),
                    llmd_cache_salt: "tenant-a".into(),
                    dynamo_cache_salt: "[\"rev-1\",\"tenant-a\"]".into(),
                    llmd_lora_name: None,
                },
            ),
            token_ids: vec![1, 2],
            block_size: 2,
        });
        let batch = PrefixEventBatch {
            sequence: 1,
            events: vec![event],
        };
        let llmd = encode_live_message(
            EventWireProfile::Llmd,
            "kv@pod-a@model-alias",
            &batch,
            0,
            [0x5a; 16],
        )
        .unwrap();
        let dynamo = encode_live_message(
            EventWireProfile::Dynamo,
            "kv@pod-a@model-alias",
            &batch,
            0,
            [0x5a; 16],
        )
        .unwrap();
        assert!(
            llmd[2]
                .windows(b"dynamo-cache-salt:".len())
                .all(|window| window != b"dynamo-cache-salt:")
        );
        assert!(
            llmd[2]
                .windows(b"[\"rev-1\",\"tenant-a\"]".len())
                .all(|window| window != b"[\"rev-1\",\"tenant-a\"]")
        );
        assert!(
            dynamo[2]
                .windows(b"dynamo-cache-salt:[\"rev-1\",\"tenant-a\"]".len())
                .any(|window| window == b"dynamo-cache-salt:[\"rev-1\",\"tenant-a\"]")
        );
        assert!(
            dynamo[2]
                .windows(b"cache_salt".len())
                .any(|window| window == b"cache_salt")
        );
        assert!(
            dynamo[2]
                .windows(b"[\"rev-1\",\"tenant-a\"]".len())
                .any(|window| window == b"[\"rev-1\",\"tenant-a\"]")
        );
    }

    fn decode_hex(hex: &str) -> Vec<u8> {
        hex.trim()
            .as_bytes()
            .chunks_exact(2)
            .map(|pair| {
                let digit = |byte| match byte {
                    b'0'..=b'9' => byte - b'0',
                    b'a'..=b'f' => byte - b'a' + 10,
                    b'A'..=b'F' => byte - b'A' + 10,
                    _ => panic!("invalid hex byte {byte}"),
                };
                (digit(pair[0]) << 4) | digit(pair[1])
            })
            .collect()
    }
}
