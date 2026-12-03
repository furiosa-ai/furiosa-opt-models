use furiosa_opt_engine::decoder::{CacheSpec, Group, Kind, PageFormat, Pool};
use std::io;

fn pool(block: usize, bytes: usize) -> Pool {
    Pool {
        block,
        bytes,
        format: PageFormat::contiguous(vec![block, bytes / block], 1).unwrap(),
    }
}

fn spec() -> CacheSpec {
    CacheSpec {
        layer_count: 3,
        pools: vec![pool(16, 64), pool(16, 32)],
        groups: vec![
            Group {
                pool: 0,
                layers: vec![0, 2],
                logical_group: 0,
                kind: Kind::Paged { window: None },
            },
            Group {
                pool: 1,
                layers: vec![1],
                logical_group: 0,
                kind: Kind::Paged { window: None },
            },
        ],
    }
}

fn message(error: io::Error) -> String {
    assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    error.to_string()
}

#[test]
fn accepts_non_contiguous_layers_and_heterogeneous_engine_groups() {
    let cache = spec();
    cache.validate().unwrap();
    cache.validate_for_serving().unwrap();
}

#[test]
fn layer_storage_sizes_keep_the_signed_i32_boundary() {
    let cache = spec();
    assert_eq!(
        cache.layer_sizes(1 << 25).unwrap(),
        [1 << 31, 1 << 30, 1 << 31]
    );
    let error = cache.layer_sizes((1 << 25) + 1).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    assert_eq!(
        error.to_string(),
        "cache layer 0 allocation needs 2147483712 bytes for 33554433 blocks of 64 bytes; I32 offsets allow at most 2147483648 bytes"
    );
    let error = cache.layer_sizes(usize::MAX).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    assert_eq!(
        error.to_string(),
        "cache layer 0 allocation overflows usize for 18446744073709551615 blocks of 64 bytes; I32 offsets allow at most 2147483648 bytes"
    );
}

#[test]
fn rejects_duplicate_and_missing_layer_coverage() {
    let mut cache = spec();
    cache.groups[1].layers = vec![2];
    assert_eq!(
        message(cache.validate().unwrap_err()),
        "cache layer 2 is assigned to groups 0 and 1"
    );

    let mut cache = spec();
    cache.layer_count += 1;
    assert_eq!(
        message(cache.validate().unwrap_err()),
        "cache layer 3 has no group; layer_count is 4"
    );
}

#[test]
fn rejects_inconsistent_logical_group_metadata() {
    let mut cache = spec();
    cache.pools[1].block = 8;
    cache.pools[1].format = PageFormat::contiguous(vec![8, 4], 1).unwrap();
    assert_eq!(
        message(cache.validate().unwrap_err()),
        "logical cache group 0 disagrees between groups 0 and 1: (block=16, kind=Paged { window: None }) vs (block=8, kind=Paged { window: None })"
    );

    let mut cache = spec();
    cache.groups[1].logical_group = 2;
    assert_eq!(
        message(cache.validate().unwrap_err()),
        "logical cache group IDs must be contiguous from 0; expected 1, found 2"
    );
}

#[test]
fn sliding_window_is_part_of_logical_group_metadata() {
    let mut cache = spec();
    cache.groups[0].kind = Kind::Paged {
        window: std::num::NonZeroUsize::new(16),
    };
    assert_eq!(
        message(cache.validate().unwrap_err()),
        "logical cache group 0 disagrees between groups 0 and 1: (block=16, kind=Paged { window: Some(16) }) vs (block=16, kind=Paged { window: None })"
    );
}

#[test]
fn rejects_overlapping_or_mis_sized_page_formats() {
    let mut cache = spec();
    cache.pools[0].format.strides = vec![1, 1];
    assert_eq!(
        message(cache.validate().unwrap_err()),
        "cache pool 0: cache page axis 1 overlaps earlier elements: stride=1, occupied_extent=16"
    );

    let mut cache = spec();
    cache.pools[0].format.strides = vec![8, 1];
    assert_eq!(
        message(cache.validate().unwrap_err()),
        "cache pool 0: cache page format spans 124 bytes, but its pool page has 64 bytes"
    );
}

#[test]
fn refuses_recurrent_and_encoder_cache_kinds_for_serving() {
    for kind in [Kind::State, Kind::Cross { length: 32 }] {
        let mut cache = spec();
        for group in &mut cache.groups {
            group.kind = kind;
        }
        let error = cache.validate_for_serving().unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
        assert_eq!(
            error.to_string(),
            format!(
                "decoder serving supports paged cache groups only; group 0 (logical group 0) has kind {kind:?}"
            )
        );
    }
}
