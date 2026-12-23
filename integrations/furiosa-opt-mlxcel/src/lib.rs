//! The engine as mlxcel's RNGD plugin.
//!
//! `include/mlxcel_rngd.h` is the contract, and `ffi.rs` its declarations in Rust; both are
//! copies of mlxcel's, the only thing the two projects share. The host schedules requests,
//! assigns cache blocks and samples; this library opens chips, loads a checkpoint as the decoder
//! the registry serves it as, allocates its cache and submits its calls.
//!
//! - A device handle holds the opened `Device` and the runtime that drives its copies and calls.
//!   The host uses the handles of one device from one thread at a time; the lock here only makes
//!   that rule safe to break.
//! - A call returns once the device accepted its launches. Its handle holds the kept rows where
//!   they lie on the device, so a later request may take its tokens from them without a copy.
//! - This build serves decoders that return greedy token IDs, on one chip, without adapters.

mod ffi;

use furiosa_opt_engine::decoder::{self, Served};
use furiosa_opt_engine::{Checkpoint, LoadError, LoadOptions};
use furiosa_opt_models::tensor::memory::Dtype;
use furiosa_opt_std::prelude::{Device, HbmBuffer, HostBuffer};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, PoisonError};
use std::{ptr, slice};
use tokio::runtime::Runtime;

/// Why a call into the plugin failed: the status the host reads and the message it may ask for.
struct Failure(ffi::Status, String);

impl Failure {
    fn invalid(reason: impl Into<String>) -> Self {
        Self(ffi::INVALID, reason.into())
    }

    fn unsupported(reason: impl Into<String>) -> Self {
        Self(ffi::UNSUPPORTED, reason.into())
    }
}

impl From<LoadError> for Failure {
    fn from(error: LoadError) -> Self {
        let status = match error {
            LoadError::Unsupported { .. } => ffi::UNSUPPORTED,
            LoadError::Device { .. } => ffi::DEVICE,
            _ => ffi::INVALID,
        };
        Self(status, error.to_string())
    }
}

impl From<io::Error> for Failure {
    fn from(error: io::Error) -> Self {
        let status = match error.kind() {
            io::ErrorKind::InvalidInput | io::ErrorKind::InvalidData | io::ErrorKind::NotFound => {
                ffi::INVALID
            }
            io::ErrorKind::Unsupported => ffi::UNSUPPORTED,
            _ => ffi::DEVICE,
        };
        Self(status, error.to_string())
    }
}

impl From<furiosa_opt_std::Error> for Failure {
    fn from(error: furiosa_opt_std::Error) -> Self {
        Self(ffi::DEVICE, error.to_string())
    }
}

thread_local! {
    /// The calling thread's message for its last failed call.
    static MESSAGE: RefCell<CString> = RefCell::new(CString::default());
}

/// The status of `call`, whose failure or panic leaves its message for the calling thread.
fn guard(call: impl FnOnce() -> Result<(), Failure>) -> ffi::Status {
    let Failure(status, message) = match catch_unwind(AssertUnwindSafe(call)) {
        Ok(Ok(())) => return ffi::OK,
        Ok(Err(failure)) => failure,
        Err(_) => Failure(ffi::INTERNAL, "the plugin panicked".into()),
    };
    let message = CString::new(message.replace('\0', " ")).unwrap_or_default();
    MESSAGE.with(|slot| *slot.borrow_mut() = message);
    status
}

unsafe extern "C" fn last_error() -> *const c_char {
    MESSAGE.with(|slot| slot.borrow().as_ptr())
}

/// Refuses a struct of another size than this build declares.
fn sized<T>(size: u32, what: &str) -> Result<(), Failure> {
    if size as usize == size_of::<T>() {
        Ok(())
    } else {
        Err(Failure::invalid(format!(
            "{what} of {size} bytes, this plugin reads {}",
            size_of::<T>()
        )))
    }
}

/// The text `pointer` holds, if any.
unsafe fn text<'a>(pointer: *const c_char, what: &str) -> Result<Option<&'a str>, Failure> {
    if pointer.is_null() {
        return Ok(None);
    }
    // SAFETY: the host passes NUL-terminated strings that live across the call.
    let text = unsafe { CStr::from_ptr(pointer) }.to_str();
    text.map(Some)
        .map_err(|_| Failure::invalid(format!("{what} is not UTF-8")))
}

/// The opened chips and the runtime that drives their copies and calls.
struct State {
    device: Device,
    runtime: Runtime,
    /// The opened chips, as the driver numbers them.
    chips: Vec<u8>,
}

struct DeviceHandle(Mutex<State>);

impl DeviceHandle {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

struct ModelHandle {
    device: *const DeviceHandle,
    served: Box<dyn Served>,
    limits: decoder::Limits,
    /// Token IDs are below this; zero when the config names no vocabulary.
    vocabulary: u64,
}

struct CacheHandle {
    device: *const DeviceHandle,
    cache: decoder::Cache,
}

struct CallHandle {
    device: *const DeviceHandle,
    /// The kept rows' token IDs, where the call's launches write them.
    tokens: HbmBuffer,
    rows: usize,
}

unsafe extern "C" fn device_open(
    placement: *const ffi::Placement,
    device: *mut *mut ffi::Device,
) -> ffi::Status {
    guard(|| {
        // SAFETY: the host passes a live placement and an output slot.
        let placement = unsafe { &*placement };
        sized::<ffi::Placement>(placement.struct_size, "a placement")?;
        if placement.chip_count != 1 {
            return Err(Failure::unsupported("this plugin opens one chip a device"));
        }
        // SAFETY: `chips` holds `chip_count` indices.
        let chips =
            unsafe { slice::from_raw_parts(placement.chips, placement.chip_count as usize) };
        let chips = (chips.iter())
            .map(|&chip| u8::try_from(chip).map_err(|_| Failure::invalid("no such chip")))
            .collect::<Result<Vec<_>, _>>()?;
        let pes = match (placement.core_begin, placement.core_end) {
            (0, 0) => 0..8,
            (begin, end) => {
                let bound = |pe| u8::try_from(pe).map_err(|_| Failure::invalid("no such core"));
                bound(begin)?..bound(end)?
            }
        };
        let opened = Device::new(furiosa_opt_std::Placement {
            chips: chips.clone(),
            pes,
        })?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let handle = Box::new(DeviceHandle(Mutex::new(State {
            device: opened,
            runtime,
            chips,
        })));
        // SAFETY: the output slot is writable.
        unsafe { *device = Box::into_raw(handle).cast() };
        Ok(())
    })
}

unsafe extern "C" fn device_close(device: *mut ffi::Device) {
    if !device.is_null() {
        // SAFETY: the handle came from `device_open` and is closed once.
        drop(unsafe { Box::from_raw(device.cast::<DeviceHandle>()) });
    }
}

unsafe extern "C" fn device_synchronize(device: *mut ffi::Device) -> ffi::Status {
    guard(|| {
        // SAFETY: the handle is live.
        let handle = unsafe { &*device.cast::<DeviceHandle>() };
        let State {
            device, runtime, ..
        } = &mut *handle.state();
        Ok(runtime.block_on(device.synchronize())?)
    })
}

/// The checkpoint and load choices `options` names, checked as far as the config tells.
unsafe fn choices(
    options: *const ffi::LoadOptions,
) -> Result<(Checkpoint, LoadOptions, furiosa_opt_engine::Config), Failure> {
    // SAFETY: the host passes live options.
    let options = unsafe { &*options };
    sized::<ffi::LoadOptions>(options.struct_size, "load options")?;
    // SAFETY: the options' strings live across the call.
    let (path, config, architecture, quantization) = unsafe {
        (
            text(options.checkpoint, "the checkpoint path")?,
            text(options.config_json, "the config")?,
            text(options.architecture, "the architecture")?,
            text(options.quantization, "the quantization")?,
        )
    };
    let path = path.ok_or_else(|| Failure::invalid("load options name a checkpoint"))?;
    let config = config
        .map(|config| Checkpoint::parse_config(config.as_bytes()))
        .transpose()
        .map_err(|error| Failure::invalid(format!("config: {error}")))?;
    let checkpoint = Checkpoint::new(path, config)?;
    let mut load = LoadOptions::new();
    if options.chips != 0 {
        load = load.chips(options.chips as usize)?;
    }
    if let Some(name) = architecture {
        load = load.architecture(name)?;
    }
    if options.flags & ffi::LOAD_BATCH_INVARIANT != 0 {
        load = load.batch_invariant();
    }
    if options.flags & ffi::LOAD_ADAPTERS != 0 {
        return Err(Failure::unsupported("this plugin build runs no adapters"));
    }
    if quantization.is_some() {
        return Err(Failure::unsupported(
            "this plugin build applies no quantization at load",
        ));
    }
    if !matches!(options.cache_dtype, 0 | ffi::DTYPE_BF16) {
        return Err(Failure::unsupported("the cache stores BF16"));
    }
    if !matches!(options.output, ffi::OUTPUT_DEFAULT | ffi::OUTPUT_TOKENS) {
        return Err(Failure::unsupported(
            "this plugin build serves greedy token IDs",
        ));
    }
    let parsed = load.parse(&checkpoint)?;
    if parsed.chips() != 1 {
        return Err(Failure::unsupported(
            "this plugin build serves models of one chip",
        ));
    }
    Ok((checkpoint, load, parsed))
}

unsafe extern "C" fn model_inspect(
    options: *const ffi::LoadOptions,
    summary: *mut ffi::ModelSummary,
) -> ffi::Status {
    guard(|| {
        // SAFETY: the host passes a live summary to fill.
        let summary = unsafe { &mut *summary };
        sized::<ffi::ModelSummary>(summary.struct_size, "a model summary")?;
        // SAFETY: the host passes live options.
        let (_, _, parsed) = unsafe { choices(options)? };
        summary.chips = parsed.chips() as u32;
        // Whether a model returns tokens or hidden rows is the loaded decoder's to say.
        summary.output = ffi::OUTPUT_DEFAULT;
        summary.cache_dtype = ffi::DTYPE_BF16;
        Ok(())
    })
}

unsafe extern "C" fn model_load(
    device: *mut ffi::Device,
    options: *const ffi::LoadOptions,
    model: *mut *mut ffi::Model,
) -> ffi::Status {
    guard(|| {
        // SAFETY: the host passes live options.
        let (checkpoint, load, _) = unsafe { choices(options)? };
        // SAFETY: the device handle is live.
        let handle = unsafe { &*device.cast::<DeviceHandle>() };
        let loaded = load.load(&mut handle.state().device, &checkpoint)?;
        let served = loaded
            .decoder()
            .ok_or_else(|| Failure::unsupported("the checkpoint loads as a media encoder"))?;
        if served.output() != decoder::Output::Tokens {
            return Err(Failure::unsupported(
                "this plugin build serves greedy token IDs",
            ));
        }
        let limits = served.limits();
        let vocabulary = checkpoint.config().get("vocab_size");
        let vocabulary = vocabulary.and_then(serde_json::Value::as_u64).unwrap_or(0);
        let made = Box::new(ModelHandle {
            device: handle,
            served,
            limits,
            vocabulary,
        });
        // SAFETY: the output slot is writable.
        unsafe { *model = Box::into_raw(made).cast() };
        Ok(())
    })
}

unsafe extern "C" fn model_free(model: *mut ffi::Model) {
    if !model.is_null() {
        // SAFETY: the handle came from `model_load` and is freed once.
        drop(unsafe { Box::from_raw(model.cast::<ModelHandle>()) });
    }
}

unsafe extern "C" fn model_limits(
    model: *const ffi::Model,
    limits: *mut ffi::Limits,
) -> ffi::Status {
    guard(|| {
        // SAFETY: both are live.
        let (model, limits) = unsafe { (&*model.cast::<ModelHandle>(), &mut *limits) };
        sized::<ffi::Limits>(limits.struct_size, "limits")?;
        limits.chips = 1;
        limits.window = model.limits.window as u64;
        limits.rows = model.limits.rows as u64;
        limits.prompt_slots = model.limits.prompt_slots.unwrap_or(0) as u64;
        limits.output = ffi::OUTPUT_TOKENS;
        limits.output_dtype = ffi::DTYPE_I32;
        limits.output_width = 1;
        limits.vocabulary = model.vocabulary;
        limits.adapter_slots = 0;
        limits.adapter_rank = 0;
        limits.pools = model.limits.cache.pools.len() as u32;
        limits.groups = model.limits.cache.groups.len() as u32;
        Ok(())
    })
}

unsafe extern "C" fn cache_pool(
    model: *const ffi::Model,
    index: u32,
    pool: *mut ffi::CachePool,
) -> ffi::Status {
    guard(|| {
        // SAFETY: both are live.
        let (model, pool) = unsafe { (&*model.cast::<ModelHandle>(), &mut *pool) };
        sized::<ffi::CachePool>(pool.struct_size, "a cache pool")?;
        let found = (model.limits.cache.pools.get(index as usize))
            .ok_or_else(|| Failure::invalid("no such cache pool"))?;
        pool.block_tokens = found.block as u64;
        pool.block_bytes = found.bytes as u64;
        Ok(())
    })
}

unsafe extern "C" fn cache_group(
    model: *const ffi::Model,
    index: u32,
    group: *mut ffi::CacheGroup,
) -> ffi::Status {
    guard(|| {
        // SAFETY: both are live.
        let (model, group) = unsafe { (&*model.cast::<ModelHandle>(), &mut *group) };
        sized::<ffi::CacheGroup>(group.struct_size, "a cache group")?;
        let found = (model.limits.cache.groups.get(index as usize))
            .ok_or_else(|| Failure::invalid("no such cache group"))?;
        group.pool = found.pool as u32;
        group.dtype = ffi::DTYPE_BF16;
        group.layer_begin = found.layers.start as u64;
        group.layer_end = found.layers.end as u64;
        group.window = found.window.unwrap_or(0) as u64;
        (group.kind, group.cross_length) = match found.kind {
            decoder::Kind::Paged => (ffi::GROUP_PAGED, 0),
            decoder::Kind::State => (ffi::GROUP_STATE, 0),
            decoder::Kind::Cross { length } => (ffi::GROUP_CROSS, length as u64),
        };
        Ok(())
    })
}

unsafe extern "C" fn cache_capacity(model: *const ffi::Model, blocks: *mut u64) -> ffi::Status {
    guard(|| {
        // SAFETY: the model and its device are live.
        let model = unsafe { &*model.cast::<ModelHandle>() };
        let available = unsafe { &*model.device }
            .state()
            .device
            .memory()
            .usage()
            .available;
        let spec = &model.limits.cache;
        let page = |group: &decoder::Group| spec.pools.get(group.pool).map_or(0, |pool| pool.bytes);
        let block: usize = spec
            .groups
            .iter()
            .map(|group| group.layers.len() * page(group))
            .sum();
        // A layer's pages lie within I32 byte offsets.
        let reach = spec
            .groups
            .iter()
            .map(|group| (1usize << 31) / page(group).max(1))
            .min();
        let fit = available
            .checked_div(block)
            .unwrap_or(0)
            .min(reach.unwrap_or(0));
        // SAFETY: the output slot is writable.
        unsafe { *blocks = fit as u64 };
        Ok(())
    })
}

unsafe extern "C" fn cache_new(
    model: *const ffi::Model,
    blocks: u64,
    cache: *mut *mut ffi::Cache,
) -> ffi::Status {
    guard(|| {
        // SAFETY: the model and its device are live.
        let model = unsafe { &*model.cast::<ModelHandle>() };
        let state = unsafe { &*model.device }.state();
        let blocks = usize::try_from(blocks).map_err(|_| Failure::invalid("too many blocks"))?;
        let made = decoder::Cache::new(&state.device, &model.limits.cache, blocks)?;
        // SAFETY: the output slot is writable.
        unsafe {
            *cache = Box::into_raw(Box::new(CacheHandle {
                device: model.device,
                cache: made,
            }))
            .cast()
        };
        Ok(())
    })
}

unsafe extern "C" fn cache_free(cache: *mut ffi::Cache) {
    if !cache.is_null() {
        // SAFETY: the handle came from `cache_new` and is freed once.
        drop(unsafe { Box::from_raw(cache.cast::<CacheHandle>()) });
    }
}

/// Where one entry's positions lie in a cache: a layer's storage and the bytes of its pages.
struct Span<'a> {
    layer: &'a HbmBuffer,
    /// Bytes one block spans, and one position: its key and then its value.
    page: usize,
    row: usize,
    /// `(first position, block, blocks)` for each run of consecutive blocks.
    runs: Vec<(usize, usize, usize)>,
    positions: usize,
    block: usize,
    width: usize,
}

impl<'a> Span<'a> {
    fn new(cache: &'a decoder::Cache, entry: &ffi::CacheRows) -> Result<Self, Failure> {
        sized::<ffi::CacheRows>(entry.struct_size, "cache rows")?;
        let spec = cache.spec();
        let group = (spec.groups.get(entry.group as usize))
            .filter(|group| group.kind == decoder::Kind::Paged)
            .ok_or_else(|| Failure::invalid("no such paged cache group"))?;
        let pool = spec.pools[group.pool];
        let layer = usize::try_from(entry.layer)
            .ok()
            .filter(|&layer| layer < group.layers.len())
            .ok_or_else(|| Failure::invalid("the group caches no such layer"))?;
        let before: usize = (spec.groups[..entry.group as usize].iter())
            .map(|group| group.layers.len())
            .sum();
        let row = pool.bytes / pool.block;
        // A position is its key and its value, BF16 each.
        let width = row / (2 * size_of::<u16>());
        if entry.width != width as u64 {
            return Err(Failure::invalid(format!(
                "a key of {} elements; the group's has {width}",
                entry.width
            )));
        }
        if !row.is_multiple_of(8) {
            return Err(Failure::unsupported(
                "a position of this cache does not end on a device word",
            ));
        }
        let positions =
            usize::try_from(entry.positions).map_err(|_| Failure::invalid("too many positions"))?;
        let needed = positions.div_ceil(pool.block);
        if needed as u64 > entry.block_count {
            return Err(Failure::invalid("the blocks hold fewer positions"));
        }
        if !matches!(
            entry.dtype,
            ffi::DTYPE_BF16 | ffi::DTYPE_F16 | ffi::DTYPE_F32
        ) {
            return Err(Failure::unsupported("keys and values of this dtype"));
        }
        // SAFETY: `blocks` holds `block_count` IDs, of which `needed` are read.
        let blocks = unsafe { slice::from_raw_parts(entry.blocks, needed) };
        let mut seen = blocks.to_vec();
        seen.sort_unstable();
        if seen.windows(2).any(|pair| pair[0] == pair[1])
            || seen
                .last()
                .is_some_and(|&last| last as usize >= cache.blocks())
        {
            return Err(Failure::invalid(
                "a sequence's blocks are distinct blocks of the cache",
            ));
        }
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for (index, &block) in blocks.iter().enumerate() {
            match runs.last_mut() {
                Some((_, first, count)) if *first + *count == block as usize => *count += 1,
                _ => runs.push((index * pool.block, block as usize, 1)),
            }
        }
        Ok(Self {
            layer: &cache.layers()[before + layer],
            page: pool.bytes,
            row,
            runs,
            positions,
            block: pool.block,
            width,
        })
    }

    /// `(bytes of the staged positions, bytes of the layer)` for each run.
    fn copies(&self) -> impl Iterator<Item = (std::ops::Range<usize>, std::ops::Range<usize>)> {
        self.runs.iter().map(|&(first, block, count)| {
            let rows = (count * self.block).min(self.positions - first);
            let (source, target) = (first * self.row, block * self.page);
            (
                source..source + rows * self.row,
                target..target + rows * self.row,
            )
        })
    }
}

/// The BF16 nearest `value`, ties to even.
fn bf16_of(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return (bits >> 16) as u16 | 0x40;
    }
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn f32_of_half(half: u16) -> f32 {
    let sign = u32::from(half & 0x8000) << 16;
    let mantissa = u32::from(half & 0x3ff);
    let bits = match (half >> 10) & 0x1f {
        0 if mantissa == 0 => sign,
        0 => {
            let shift = mantissa.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | (((mantissa << shift) & 0x3ff) << 13)
        }
        31 => sign | 0x7f80_0000 | (mantissa << 13),
        exponent => sign | ((u32::from(exponent) + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(bits)
}

/// The half nearest `value`, ties to even.
fn half_of(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let (exponent, mantissa) = (((bits >> 23) & 0xff) as i32, bits & 0x7f_ffff);
    if exponent == 255 {
        return sign | 0x7c00 | if mantissa != 0 { 0x200 } else { 0 };
    }
    let nearest = |kept: u32, rest: u32, middle: u32| {
        kept + u32::from(rest > middle || (rest == middle && kept & 1 == 1))
    };
    let exponent = exponent - 127 + 15;
    if exponent >= 31 {
        sign | 0x7c00
    } else if exponent <= 0 {
        if exponent < -10 {
            return sign;
        }
        let (full, shift) = (mantissa | 0x80_0000, (14 - exponent) as u32);
        sign | nearest(full >> shift, full & ((1 << shift) - 1), 1 << (shift - 1)) as u16
    } else {
        // A carry out of the mantissa raises the exponent, to infinity from the largest.
        let kept = ((exponent as u32) << 10) | (mantissa >> 13);
        sign | nearest(kept, mantissa & 0x1fff, 0x1000) as u16
    }
}

/// Bytes of one element of the host's arrays.
fn element(dtype: u32) -> usize {
    if dtype == ffi::DTYPE_F32 { 4 } else { 2 }
}

unsafe extern "C" fn cache_import(
    cache: *mut ffi::Cache,
    rows: *const ffi::CacheRows,
    count: usize,
) -> ffi::Status {
    guard(|| {
        // SAFETY: the cache and its device are live, and `rows` holds `count` entries.
        let handle = unsafe { &*cache.cast::<CacheHandle>() };
        let rows = unsafe { slice::from_raw_parts(rows, count) };
        let spans = (rows.iter())
            .map(|entry| Span::new(&handle.cache, entry))
            .collect::<Result<Vec<_>, _>>()?;
        let State {
            device, runtime, ..
        } = &mut *unsafe { &*handle.device }.state();
        for (entry, span) in rows.iter().zip(&spans) {
            if span.positions == 0 {
                continue;
            }
            let size = element(entry.dtype);
            let bytes = span.positions * span.width * size;
            // SAFETY: each array holds `positions * width` elements.
            let (keys, values) = unsafe {
                (
                    slice::from_raw_parts(entry.keys.cast::<u8>().cast_const(), bytes),
                    slice::from_raw_parts(entry.values.cast::<u8>().cast_const(), bytes),
                )
            };
            // The positions as the cache holds them: each its key and then its value.
            let mut staged = Vec::with_capacity(span.positions * span.row);
            let line = span.width * size;
            for (key, value) in keys.chunks_exact(line).zip(values.chunks_exact(line)) {
                for half in [key, value] {
                    match entry.dtype {
                        ffi::DTYPE_BF16 => staged.extend_from_slice(half),
                        ffi::DTYPE_F16 => staged.extend(half.chunks_exact(2).flat_map(|raw| {
                            let raw = u16::from_ne_bytes([raw[0], raw[1]]);
                            bf16_of(f32_of_half(raw)).to_ne_bytes()
                        })),
                        _ => staged.extend(half.chunks_exact(4).flat_map(|raw| {
                            let raw = f32::from_ne_bytes([raw[0], raw[1], raw[2], raw[3]]);
                            bf16_of(raw).to_ne_bytes()
                        })),
                    }
                }
            }
            let host = HostBuffer::from(staged);
            for (source, target) in span.copies() {
                let mut target = span.layer.alias(target)?;
                runtime.block_on(async {
                    host.slice(source)?
                        .to_hbm(&mut device.pdma)
                        .output(&mut target)
                        .await
                })?;
            }
        }
        Ok(())
    })
}

unsafe extern "C" fn cache_read(
    cache: *mut ffi::Cache,
    rows: *const ffi::CacheRows,
    count: usize,
) -> ffi::Status {
    guard(|| {
        // SAFETY: the cache and its device are live, and `rows` holds `count` entries.
        let handle = unsafe { &*cache.cast::<CacheHandle>() };
        let rows = unsafe { slice::from_raw_parts(rows, count) };
        let spans = (rows.iter())
            .map(|entry| Span::new(&handle.cache, entry))
            .collect::<Result<Vec<_>, _>>()?;
        let State {
            device, runtime, ..
        } = &mut *unsafe { &*handle.device }.state();
        for (entry, span) in rows.iter().zip(&spans) {
            if span.positions == 0 {
                continue;
            }
            let mut staged = vec![0u8; span.positions * span.row];
            for (target, source) in span.copies() {
                let source = span.layer.alias(source)?;
                runtime.block_on(async {
                    source
                        .slice(0, ..)?
                        .to_host(&mut device.pdma)
                        .output(&mut staged[target])
                        .await
                })?;
            }
            let size = element(entry.dtype);
            let bytes = span.positions * span.width * size;
            // SAFETY: each array holds `positions * width` writable elements.
            let (keys, values) = unsafe {
                (
                    slice::from_raw_parts_mut(entry.keys.cast::<u8>(), bytes),
                    slice::from_raw_parts_mut(entry.values.cast::<u8>(), bytes),
                )
            };
            let line = span.width * size;
            let stored = staged.chunks_exact(span.row / 2);
            let arrays = (keys.chunks_exact_mut(line))
                .zip(values.chunks_exact_mut(line))
                .flat_map(|(key, value)| [key, value]);
            for (half, out) in stored.zip(arrays) {
                if entry.dtype == ffi::DTYPE_BF16 {
                    out.copy_from_slice(half);
                    continue;
                }
                for (raw, out) in half.chunks_exact(2).zip(out.chunks_exact_mut(size)) {
                    let value =
                        f32::from_bits(u32::from(u16::from_ne_bytes([raw[0], raw[1]])) << 16);
                    if entry.dtype == ffi::DTYPE_F16 {
                        out.copy_from_slice(&half_of(value).to_ne_bytes());
                    } else {
                        out.copy_from_slice(&value.to_ne_bytes());
                    }
                }
            }
        }
        Ok(())
    })
}

/// Where a chip's DRAM starts in its BAR4: the driver's own region precedes it.
const DRAM: u64 = 256 << 20;
const PAGE: u64 = 4096;

/// The driver's request to export a range of a chip's BAR4 as a dma-buf.
#[repr(C, packed)]
struct ExportRange {
    offset: u64,
    size: u64,
    dmabuf: i32,
}

/// `_IOWR('N', 1, struct ExportRange)`.
const EXPORT: libc::c_ulong = (3 << 30)
    | ((size_of::<ExportRange>() as libc::c_ulong) << 16)
    | ((b'N' as libc::c_ulong) << 8)
    | 1;

unsafe extern "C" fn cache_export(
    cache: *const ffi::Cache,
    group: u32,
    chip: u32,
    region: *mut ffi::CacheRegion,
) -> ffi::Status {
    guard(|| {
        // SAFETY: the cache and its device are live, and the region is writable.
        let (handle, region) = unsafe { (&*cache.cast::<CacheHandle>(), &mut *region) };
        sized::<ffi::CacheRegion>(region.struct_size, "a cache region")?;
        let spec = handle.cache.spec();
        let found = (spec.groups.get(group as usize))
            .filter(|group| group.kind == decoder::Kind::Paged)
            .ok_or_else(|| Failure::invalid("no such paged cache group"))?;
        let chip = *(unsafe { &*handle.device }.state().chips.get(chip as usize))
            .ok_or_else(|| Failure::invalid("the device opened no such chip"))?;
        let before: usize = (spec.groups[..group as usize].iter())
            .map(|group| group.layers.len())
            .sum();
        // The paged layers of a group lie back to back, a layer's blocks each.
        let layers = &handle.cache.layers()[before..before + found.layers.len()];
        let layer_bytes = (handle.cache.blocks() * spec.pools[found.pool].bytes) as u64;
        let address = layers[0].addr() as u64;
        let size = layer_bytes * layers.len() as u64;
        // A dma-buf spans whole pages.
        let start = address - address % PAGE;
        let end = (address + size).div_ceil(PAGE) * PAGE;
        let path = CString::new(format!("/dev/rngd/npu{chip}bar4")).unwrap_or_default();
        // SAFETY: the path is NUL-terminated; the descriptor is closed below.
        let bar = unsafe { libc::open(path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if bar < 0 {
            return Err(io::Error::last_os_error().into());
        }
        let mut range = ExportRange {
            offset: DRAM + start,
            size: end - start,
            dmabuf: -1,
        };
        // SAFETY: the driver reads and writes the request, which is live and of the size the
        // request code names.
        let status = unsafe { libc::ioctl(bar, EXPORT, &raw mut range) };
        let failure = io::Error::last_os_error();
        // SAFETY: `bar` is open and closed once.
        unsafe { libc::close(bar) };
        let dmabuf = range.dmabuf;
        if status < 0 || dmabuf < 0 {
            return Err(Failure(
                ffi::DEVICE,
                format!("the driver exported no dma-buf: {failure}"),
            ));
        }
        region.dmabuf = dmabuf;
        region.offset = address - start;
        region.length = end - start;
        region.layer_bytes = layer_bytes;
        region.layers = layers.len() as u64;
        Ok(())
    })
}

unsafe extern "C" fn forward(
    model: *mut ffi::Model,
    cache: *mut ffi::Cache,
    requests: *const ffi::Request,
    request_count: usize,
    _adapters: *const *const ffi::Adapter,
    adapter_count: usize,
    call: *mut *mut ffi::Call,
) -> ffi::Status {
    guard(|| {
        if adapter_count != 0 {
            return Err(Failure::unsupported("this plugin build runs no adapters"));
        }
        // SAFETY: the handles are live and the requests hold `request_count` entries.
        let (model, cache, requests) = unsafe {
            (
                &*model.cast::<ModelHandle>(),
                &*cache.cast::<CacheHandle>(),
                slice::from_raw_parts(requests, request_count),
            )
        };
        let groups = model.limits.cache.groups.len();
        // SAFETY: the model's device is live.
        let State {
            device, runtime, ..
        } = &mut *unsafe { &*model.device }.state();
        let mut planned = Vec::with_capacity(requests.len());
        let mut kept = 0usize;
        for request in requests {
            sized::<ffi::Request>(request.struct_size, "a request")?;
            let rows =
                usize::try_from(request.rows).map_err(|_| Failure::invalid("too many rows"))?;
            // SAFETY: a request names a block list and its length for each group.
            let lists = unsafe {
                let lists = slice::from_raw_parts(request.blocks, groups);
                let counts = slice::from_raw_parts(request.block_counts, groups);
                (lists.iter().zip(counts))
                    .map(|(&list, &count)| slice::from_raw_parts(list, count as usize).to_vec())
                    .collect::<Vec<_>>()
            };
            let tokens = if !request.tokens.is_null() {
                // SAFETY: `tokens` holds `rows` IDs.
                let ids = unsafe { slice::from_raw_parts(request.tokens, rows) };
                // The device reads other memory for an ID outside the vocabulary.
                let known = |id: &i32| {
                    *id >= 0 && (model.vocabulary == 0 || (*id as u64) < model.vocabulary)
                };
                if !ids.iter().all(known) {
                    return Err(Failure::invalid("a token ID lies outside the vocabulary"));
                }
                let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_ne_bytes()).collect();
                let host = HostBuffer::from(bytes);
                let uploaded = runtime.block_on(async { host.to_hbm(&mut device.pdma).await })?;
                decoder::Rows::new(&uploaded, 0..rows)?
            } else if !request.token_source.is_null() {
                // SAFETY: a token source is a live call of this plugin.
                let source = unsafe { &*request.token_source.cast::<CallHandle>() };
                let begin = request.token_offset as usize;
                if begin.checked_add(rows).is_none_or(|end| end > source.rows) {
                    return Err(Failure::invalid(
                        "a request takes tokens its source did not keep",
                    ));
                }
                decoder::Rows::new(&source.tokens.alias(..)?, begin..begin + rows)?
            } else {
                return Err(Failure::invalid(
                    "a request names tokens or a call that returned them",
                ));
            };
            let keep = match request.keep {
                ffi::KEEP_NONE => decoder::Keep::None,
                ffi::KEEP_LAST => decoder::Keep::Last,
                ffi::KEEP_ALL => decoder::Keep::All,
                ffi::KEEP_RANGE => {
                    decoder::Keep::Range(request.keep_begin as usize, request.keep_end as usize)
                }
                _ => {
                    return Err(Failure::invalid(
                        "a request keeps none, the last, all or a range",
                    ));
                }
            };
            kept += match keep {
                decoder::Keep::None => 0,
                decoder::Keep::Last => 1,
                decoder::Keep::All => rows,
                decoder::Keep::Range(begin, end) => end.saturating_sub(begin),
            };
            if request.adapter >= 0 {
                return Err(Failure::unsupported("this plugin build runs no adapters"));
            }
            planned.push(decoder::Request {
                rows: lists,
                cached: request.cached as usize,
                tokens,
                keep,
                adapter: None,
                positions: None,
                mask: None,
                overrides: Vec::new(),
            });
        }
        let output = runtime.block_on(model.served.forward(device, &cache.cache, &planned, &[]))?;
        if output.dtype != Dtype::I32 || output.shape != [kept] {
            return Err(Failure(
                ffi::INTERNAL,
                "the decoder returned other rows than it kept".into(),
            ));
        }
        let made = Box::new(CallHandle {
            device: model.device,
            tokens: output.buffer,
            rows: kept,
        });
        // SAFETY: the output slot is writable.
        unsafe { *call = Box::into_raw(made).cast() };
        Ok(())
    })
}

unsafe extern "C" fn call_info(call: *const ffi::Call, info: *mut ffi::CallInfo) -> ffi::Status {
    guard(|| {
        // SAFETY: both are live.
        let (call, info) = unsafe { (&*call.cast::<CallHandle>(), &mut *info) };
        sized::<ffi::CallInfo>(info.struct_size, "call info")?;
        info.output = ffi::OUTPUT_TOKENS;
        info.dtype = ffi::DTYPE_I32;
        info.rows = call.rows as u64;
        info.width = 1;
        Ok(())
    })
}

unsafe extern "C" fn call_wait(call: *mut ffi::Call) -> ffi::Status {
    guard(|| {
        // SAFETY: the call and its device are live.
        let call = unsafe { &*call.cast::<CallHandle>() };
        let state = unsafe { &*call.device }.state();
        Ok(state.runtime.block_on(call.tokens.ready())?)
    })
}

unsafe extern "C" fn call_read(
    call: *mut ffi::Call,
    row_begin: u64,
    row_count: u64,
    destination: *mut c_void,
    bytes: usize,
) -> ffi::Status {
    guard(|| {
        // SAFETY: the call and its device are live.
        let call = unsafe { &*call.cast::<CallHandle>() };
        let (begin, count) = (row_begin as usize, row_count as usize);
        if begin.checked_add(count).is_none_or(|end| end > call.rows) {
            return Err(Failure::invalid("the call kept no such rows"));
        }
        if bytes != count * size_of::<i32>() {
            return Err(Failure::invalid(
                "the destination holds other bytes than the rows",
            ));
        }
        if count == 0 {
            return Ok(());
        }
        let State {
            device, runtime, ..
        } = &mut *unsafe { &*call.device }.state();
        let source = call.tokens.alias(..)?;
        let mut host = vec![0u8; source.size()];
        runtime.block_on(async {
            source
                .slice(0, ..)?
                .to_host(&mut device.pdma)
                .output(&mut host)
                .await
        })?;
        let rows = (host.get(begin * size_of::<i32>()..(begin + count) * size_of::<i32>()))
            .ok_or_else(|| {
                Failure(
                    ffi::INTERNAL,
                    "the call's rows are shorter than it kept".into(),
                )
            })?;
        // SAFETY: the destination holds `bytes` writable bytes, the rows' length.
        unsafe { ptr::copy_nonoverlapping(rows.as_ptr(), destination.cast::<u8>(), bytes) };
        Ok(())
    })
}

unsafe extern "C" fn call_free(call: *mut ffi::Call) {
    if !call.is_null() {
        // SAFETY: the handle came from `forward` and is freed once.
        drop(unsafe { Box::from_raw(call.cast::<CallHandle>()) });
    }
}

/// The table the host reads, which lives as long as the library.
struct Table(ffi::Api);

// SAFETY: the table is read only, and its strings are static.
unsafe impl Sync for Table {}

static TABLE: Table = Table(ffi::Api {
    abi_version: ffi::ABI_VERSION,
    struct_size: size_of::<ffi::Api>() as u32,
    name: c"furiosa-opt".as_ptr(),
    version: concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast(),
    capabilities: ffi::CAP_DEVICE_TOKENS | ffi::CAP_CACHE_IMPORT | ffi::CAP_CACHE_EXPORT,
    last_error: Some(last_error),
    device_open: Some(device_open),
    device_close: Some(device_close),
    device_synchronize: Some(device_synchronize),
    model_inspect: Some(model_inspect),
    model_load: Some(model_load),
    model_free: Some(model_free),
    model_limits: Some(model_limits),
    cache_pool: Some(cache_pool),
    cache_group: Some(cache_group),
    cache_capacity: Some(cache_capacity),
    cache_new: Some(cache_new),
    cache_free: Some(cache_free),
    cache_export: Some(cache_export),
    cache_import: Some(cache_import),
    cache_read: Some(cache_read),
    adapter_load: None,
    adapter_free: None,
    forward: Some(forward),
    call_info: Some(call_info),
    call_wait: Some(call_wait),
    call_read: Some(call_read),
    call_free: Some(call_free),
});

/// The plugin's entry: its table for a host of this interface version, else none.
#[unsafe(no_mangle)]
pub extern "C" fn mlxr_plugin_entry(host_abi_version: u32) -> *const ffi::Api {
    if host_abi_version == ffi::ABI_VERSION {
        &TABLE.0
    } else {
        ptr::null()
    }
}
