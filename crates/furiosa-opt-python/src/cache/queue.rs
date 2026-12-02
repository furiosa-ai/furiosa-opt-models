//! DMA queue, pinned host-buffer access and transfer completion tracking.

use std::collections::{BTreeMap, HashSet};
use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc};
use std::time::{Duration, Instant};

use furiosa_opt_std::prelude::{self, HostBuffer};

use super::{
    layout::{LayerLayout, TransferLayout},
    staging,
};
use crate::tensor::HostBuffer as PyHostBuffer;
use crate::{Context, Shared};

const COPY_THREADS: usize = 6;
const COPY_CHUNK_BLOCKS: usize = 2;

pub(super) struct Core {
    pub(super) context: Shared,
    pub(super) layers: Vec<prelude::HbmBuffer>,
    pub(super) layout: Arc<TransferLayout>,
    pub(super) blocks: usize,
}

impl Core {
    /// Lock the model context only while submitting DMA, never while waiting for it to finish.
    fn lock_context(&self) -> MutexGuard<'_, Context> {
        self.context.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

pub(super) struct Queue {
    core: Arc<Core>,
    sender: Option<mpsc::Sender<Chunk>>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

pub(super) struct Chunk {
    pages: Vec<TransferPage>,
    loading: bool,
    coalesced: bool,
    layer_id: Option<usize>,
    job: Arc<Job>,
    // Drop reports a failure if a queued chunk is discarded before a worker runs it.
    finished: bool,
}

pub(super) struct TransferPage {
    pub(super) buffer_index: usize,
    pub(super) allocation_index: usize,
    pub(super) buffer: PyHostBuffer,
    pub(super) routes: Vec<(usize, u32)>,
}

#[derive(Debug, Eq, PartialEq)]
struct AllocationTransfer {
    layer: usize,
    host: Range<usize>,
    device: Range<usize>,
}

struct Job {
    left: AtomicUsize,
    failure: Mutex<Option<io::Error>>,
    completion: Arc<Completion>,
}

pub(super) struct Completion {
    result: Mutex<Option<Result<(), String>>>,
    changed: Condvar,
    status: AtomicU8,
    // This gate elects one start-time writer; `started_at` publishes its timestamp.
    started: AtomicBool,
    submitted: u64,
    started_at: AtomicU64,
    ended: AtomicU64,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Times {
    pub(super) submitted: u64,
    pub(super) started: u64,
    pub(super) ended: u64,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TransferStatus {
    Pending,
    Succeeded,
    Failed,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct LayerPage(pub(super) usize, pub(super) u32);

#[derive(Default)]
// Layer-page dependencies live for the whole Copy, across all its DMA chunks.
pub(super) struct Transfers(BTreeMap<LayerPage, Arc<Completion>>);

impl Queue {
    pub(super) fn start(core: Arc<Core>) -> io::Result<Self> {
        let (sender, receiver) = mpsc::channel::<Chunk>();
        let receiver = Arc::new(Mutex::new(receiver));
        let mut workers: Vec<std::thread::JoinHandle<()>> = Vec::with_capacity(COPY_THREADS);
        for _ in 0..COPY_THREADS {
            let executor = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(executor) => executor,
                Err(error) => {
                    drop(sender);
                    for worker in workers {
                        let _ = worker.join();
                    }
                    return Err(error);
                }
            };
            let (receiver, core) = (Arc::clone(&receiver), Arc::clone(&core));
            match std::thread::Builder::new()
                .name("kv-copy".into())
                .spawn(move || {
                    // A poisoned receiver means another copy thread panicked while holding it.
                    while let Some(chunk) = receiver.lock().ok().and_then(|next| next.recv().ok()) {
                        chunk.run(&executor, &core);
                    }
                }) {
                Ok(worker) => workers.push(worker),
                Err(error) => {
                    drop(sender);
                    for worker in workers {
                        let _ = worker.join();
                    }
                    return Err(error);
                }
            }
        }
        Ok(Self {
            core,
            sender: Some(sender),
            workers,
        })
    }

    pub(super) fn send(&self, chunk: Chunk) -> io::Result<()> {
        let Some(sender) = self.sender.as_ref() else {
            let error = io::Error::other("the cache copy queue is shut down");
            chunk.fail(io::Error::other(error.to_string()));
            return Err(error);
        };
        if chunk.coalesced {
            return self.send_coalesced(chunk);
        }
        sender.send(chunk).map_err(|send_error| {
            let error = io::Error::other("the cache copy workers stopped");
            send_error.0.fail(io::Error::other(error.to_string()));
            error
        })
    }

    fn send_coalesced(&self, chunk: Chunk) -> io::Result<()> {
        // Match the reference data path: coalesced copies stage and submit on their own thread,
        // outside the six-worker queue used for two-page copies.
        let core = Arc::clone(&self.core);
        let spawned = std::thread::Builder::new()
            .name("kv-copy-later".into())
            .spawn(
                move || match tokio::runtime::Builder::new_current_thread().build() {
                    Ok(executor) => chunk.run(&executor, &core),
                    Err(error) => chunk.fail(error),
                },
            );
        match spawned {
            Ok(_) => Ok(()),
            Err(error) => Err(error),
        }
    }

    pub(super) fn shutdown(&mut self) {
        drop(self.sender.take());
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        drop(self.sender.take());
        // Python may drop the queue while another thread needs the GIL to release a host-buffer view.
        // Closing the channel lets workers drain safely; dropping JoinHandles detaches them.
        self.workers.clear();
    }
}

impl Chunk {
    pub(super) fn split(
        pages: Vec<TransferPage>,
        loading: bool,
        coalesced: bool,
        layer_id: Option<usize>,
        completion: &Arc<Completion>,
    ) -> Vec<Self> {
        let chunks = Self::partition_pages(pages, coalesced);
        if chunks.is_empty() {
            completion.finish(Ok(()));
            return Vec::new();
        }
        let job = Arc::new(Job {
            left: AtomicUsize::new(chunks.len()),
            failure: Mutex::new(None),
            completion: Arc::clone(completion),
        });
        chunks
            .into_iter()
            .map(|pages| Self {
                pages,
                loading,
                coalesced,
                layer_id,
                job: Arc::clone(&job),
                finished: false,
            })
            .collect()
    }

    fn partition_pages(pages: Vec<TransferPage>, coalesced: bool) -> Vec<Vec<TransferPage>> {
        if coalesced {
            let mut pages = pages;
            pages.sort_unstable_by_key(|page| page.buffer_index);
            return if pages.is_empty() {
                Vec::new()
            } else {
                vec![pages]
            };
        }
        let mut allocations = HashSet::with_capacity(pages.len());
        let shared_allocation = pages
            .iter()
            .any(|page| !allocations.insert(page.allocation_index));
        if shared_allocation {
            let mut by_allocation = BTreeMap::<usize, Vec<TransferPage>>::new();
            for page in pages {
                by_allocation
                    .entry(page.allocation_index)
                    .or_default()
                    .push(page);
            }
            let mut chunks = Vec::new();
            for mut pages in by_allocation.into_values() {
                pages.sort_unstable_by_key(|page| page.buffer_index);
                let mut chunk = Vec::with_capacity(COPY_CHUNK_BLOCKS);
                let mut buffer_indices = HashSet::with_capacity(COPY_CHUNK_BLOCKS);
                for page in pages {
                    if chunk.len() == COPY_CHUNK_BLOCKS
                        || buffer_indices.contains(&page.buffer_index)
                    {
                        chunks.push(std::mem::replace(
                            &mut chunk,
                            Vec::with_capacity(COPY_CHUNK_BLOCKS),
                        ));
                        buffer_indices.clear();
                    }
                    buffer_indices.insert(page.buffer_index);
                    chunk.push(page);
                }
                if !chunk.is_empty() {
                    chunks.push(chunk);
                }
            }
            return chunks;
        }
        let mut chunks = Vec::<Vec<TransferPage>>::new();
        for page in pages {
            match chunks.last_mut() {
                Some(last) if last.len() < COPY_CHUNK_BLOCKS => {
                    last.push(page);
                }
                _ => chunks.push(vec![page]),
            }
        }
        // Lock multiple host allocations by index to prevent lock cycles.
        for chunk in &mut chunks {
            chunk.sort_unstable_by_key(|page| page.allocation_index);
        }
        chunks
    }

    fn run(mut self, executor: &tokio::runtime::Runtime, core: &Core) {
        self.job.completion.begin();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.transfer(executor, core)
        }))
        .unwrap_or_else(|_| Err(io::Error::other("cache copy worker panicked")));
        self.finish_part(result);
    }

    pub(super) fn fail(mut self, error: io::Error) {
        self.finish_part(Err(error));
    }

    fn finish_part(&mut self, result: io::Result<()>) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.job.finish(result);
    }

    fn transfer(&self, executor: &tokio::runtime::Runtime, core: &Core) -> io::Result<()> {
        if self.coalesced {
            return self.transfer_coalesced(executor, core);
        }
        // Use the shared-allocation path even for one page so its allocation mutex is released
        // after DMA submission; another page in the same allocation can then submit concurrently.
        if self.pages.first().is_some_and(|first| {
            self.pages
                .iter()
                .all(|page| page.allocation_index == first.allocation_index)
        }) {
            return self.transfer_shared_allocation(executor, core);
        }
        let _accesses = self
            .pages
            .iter()
            .map(|page| page.buffer.acquire_dma())
            .collect::<io::Result<Vec<_>>>()?;
        let mut hosts = self
            .pages
            .iter()
            .map(|page| {
                page.buffer
                    .memory
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
            })
            .collect::<Vec<_>>();
        let route_count = self
            .pages
            .iter()
            .flat_map(|page| &page.routes)
            .map(|(group, _)| {
                core.layout.groups[*group]
                    .clone()
                    .filter(|&index| self.includes_layer(core, index))
                    .count()
            })
            .sum();

        if self.loading {
            let mut pairs = Vec::with_capacity(route_count);
            // Each mutable slice borrows an alias; keep the owners alive through DMA completion.
            let mut aliases = Vec::with_capacity(route_count);
            for page in &self.pages {
                for &(group, _) in &page.routes {
                    for layer_id in core.layout.groups[group].clone() {
                        if !self.includes_layer(core, layer_id) {
                            continue;
                        }
                        aliases.push(core.layers[layer_id].alias(..).map_err(io::Error::other)?);
                    }
                }
            }
            let mut aliases = aliases.iter_mut();
            for (page_index, page) in self.pages.iter().enumerate() {
                for &(group, block) in &page.routes {
                    for layer_id in core.layout.groups[group].clone() {
                        if !self.includes_layer(core, layer_id) {
                            continue;
                        }
                        let layer_layout = &core.layout.layers[layer_id];
                        let (host_range, device_range) = transfer_ranges(layer_layout, block)?;
                        let range = buffer_range(page, host_range)?;
                        let source = hosts[page_index].slice(range).map_err(io::Error::other)?;
                        let destination = aliases
                            .next()
                            .expect("one alias per routed layer")
                            .slice_mut(.., device_range)
                            .map_err(io::Error::other)?;
                        pairs.push((source, destination));
                    }
                }
            }
            let submitted = {
                let mut context = core.lock_context();
                context.device.pdma.to_hbm(pairs).submit()
            };
            executor.block_on(submitted).map_err(io::Error::other)
        } else {
            let mut pairs = Vec::with_capacity(route_count);
            for (page, host) in self.pages.iter().zip(&mut hosts) {
                let mut rest = host
                    .slice_mut(page.buffer.bytes.clone())
                    .map_err(io::Error::other)?;
                let mut cursor = 0;
                for &(group, block) in &page.routes {
                    for layer_id in core.layout.groups[group].clone() {
                        if !self.includes_layer(core, layer_id) {
                            continue;
                        }
                        let layer_layout = &core.layout.layers[layer_id];
                        let (host_range, device_range) = transfer_ranges(layer_layout, block)?;
                        let gap = host_range
                            .start
                            .checked_sub(cursor)
                            .ok_or_else(|| io::Error::other("host layer ranges overlap"))?;
                        let (before, tail) = rest.split_at(gap).map_err(io::Error::other)?;
                        drop(before);
                        let (destination, tail) =
                            tail.split_at(host_range.len()).map_err(io::Error::other)?;
                        let source = core.layers[layer_id]
                            .slice(.., device_range)
                            .map_err(io::Error::other)?;
                        pairs.push((source, destination));
                        rest = tail;
                        cursor = host_range.end;
                    }
                }
            }
            let submitted = {
                let mut context = core.lock_context();
                context.device.pdma.to_host(pairs).submit()
            };
            executor.block_on(submitted).map_err(io::Error::other)
        }
    }

    /// Submit every disjoint page range in one pinned allocation as one scatter transfer.
    fn transfer_shared_allocation(
        &self,
        executor: &tokio::runtime::Runtime,
        core: &Core,
    ) -> io::Result<()> {
        let transfers = allocation_transfers(
            &self.pages,
            &core.layout.groups,
            &core.layout.layers,
            self.layer_id,
        )?;
        let mut buffer_indices = HashSet::with_capacity(self.pages.len());
        let _accesses = self
            .pages
            .iter()
            .filter(|page| buffer_indices.insert(page.buffer_index))
            .map(|page| page.buffer.acquire_dma())
            .collect::<io::Result<Vec<_>>>()?;

        // Keep the allocation mutex only through descriptor submission. These per-page DMA
        // guards remain live through `block_on`, so the same pages stay protected while disjoint
        // page ranges in this allocation can submit and complete concurrently.
        if self.loading {
            let submitted = {
                let host = self.pages[0]
                    .buffer
                    .memory
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let mut pairs = Vec::with_capacity(transfers.len());
                let mut aliases = transfers
                    .iter()
                    .map(|transfer| {
                        core.layers[transfer.layer]
                            .alias(..)
                            .map_err(io::Error::other)
                    })
                    .collect::<io::Result<Vec<_>>>()?;
                for (transfer, alias) in transfers.iter().zip(&mut aliases) {
                    let source = host
                        .slice(transfer.host.clone())
                        .map_err(io::Error::other)?;
                    let destination = alias
                        .slice_mut(.., transfer.device.clone())
                        .map_err(io::Error::other)?;
                    pairs.push((source, destination));
                }
                let mut context = core.lock_context();
                context.device.pdma.to_hbm(pairs).submit()
            };
            executor.block_on(submitted).map_err(io::Error::other)
        } else {
            let submitted = {
                let mut host = self.pages[0]
                    .buffer
                    .memory
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let mut pairs = Vec::with_capacity(transfers.len());
                let mut rest = host.slice_mut(..).map_err(io::Error::other)?;
                let mut allocation_cursor = 0;
                for transfer in &transfers {
                    let (destination, tail) = take_host_range(
                        rest,
                        &mut allocation_cursor,
                        &transfer.host,
                        |rest, bytes| rest.split_at(bytes).map_err(io::Error::other),
                    )?;
                    let source = core.layers[transfer.layer]
                        .slice(.., transfer.device.clone())
                        .map_err(io::Error::other)?;
                    pairs.push((source, destination));
                    rest = tail;
                }
                let mut context = core.lock_context();
                context.device.pdma.to_host(pairs).submit()
            };
            executor.block_on(submitted).map_err(io::Error::other)
        }
    }

    fn transfer_coalesced(
        &self,
        executor: &tokio::runtime::Runtime,
        core: &Core,
    ) -> io::Result<()> {
        let pages = &self.pages;
        let layout = staging::Layout::new(
            pages,
            &core.layout.groups,
            &core.layout.layers,
            self.loading,
            self.layer_id,
        )?;
        if layout.bytes == 0 {
            return Ok(());
        }
        let windows =
            layout.window_ranges(crate::host_buffer_pool::MAX_PACKED_ALLOCATION_LIMIT_BYTES)?;
        let stage_bytes = windows
            .iter()
            .map(|range| range.end - range.start)
            .max()
            .ok_or_else(|| io::Error::other("cache staging layout has no windows"))?;
        let mut stages = (0..core.layout.chips)
            .map(|_| HostBuffer::zero(stage_bytes))
            .collect::<Vec<_>>();
        if stages.iter().any(|stage| !stage.is_pinned()) {
            return Err(io::Error::other(
                "coalesced cache copies require pinned staging buffers",
            ));
        }

        for range in windows {
            let window = layout.window(range)?;
            if self.loading {
                Self::for_each_buffer_group(pages, &window.items, |page, items| {
                    let _access = page.buffer.acquire_dma()?;
                    let memory = page
                        .buffer
                        .memory
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    let source_view = memory
                        .slice(page.buffer.bytes.clone())
                        .map_err(io::Error::other)?;
                    let source = source_view.bytes().map_err(io::Error::other)?;
                    for item in items {
                        item.place(&mut stages, &source)?;
                    }
                    // Staging now owns the load snapshot; release the host buffer before DMA.
                    Ok(())
                })?;
            }

            if self.loading {
                let mut pairs = Vec::with_capacity(window.segments.len() * core.layout.chips);
                // Keep each HBM alias alive for the mutable slice submitted in its pair.
                let mut aliases = Vec::with_capacity(window.segments.len() * core.layout.chips);
                for _ in 0..core.layout.chips {
                    for segment in &window.segments {
                        aliases.push(
                            core.layers[segment.layer]
                                .alias(..)
                                .map_err(io::Error::other)?,
                        );
                    }
                }
                let mut aliases = aliases.iter_mut();
                for (chip, stage) in stages.iter().enumerate() {
                    for segment in &window.segments {
                        let source = stage
                            .slice(segment.stage.clone())
                            .map_err(io::Error::other)?;
                        let destination = aliases
                            .next()
                            .expect("one alias per segment and chip")
                            .slice_mut(chip, segment.device.clone())
                            .map_err(io::Error::other)?;
                        pairs.push((source, destination));
                    }
                }
                let submitted = {
                    let mut context = core.lock_context();
                    context.device.pdma.to_hbm(pairs).submit()
                };
                executor.block_on(submitted).map_err(io::Error::other)?;
            } else {
                let mut pairs = Vec::with_capacity(window.segments.len() * core.layout.chips);
                for (chip, stage) in stages.iter_mut().enumerate() {
                    let mut rest = stage.slice_mut(..).map_err(io::Error::other)?;
                    let mut cursor = 0;
                    for segment in &window.segments {
                        let source = core.layers[segment.layer]
                            .slice(chip, segment.device.clone())
                            .map_err(io::Error::other)?;
                        let gap =
                            segment.stage.start.checked_sub(cursor).ok_or_else(|| {
                                io::Error::other("cache staging segments overlap")
                            })?;
                        let (before, tail) = rest.split_at(gap).map_err(io::Error::other)?;
                        drop(before);
                        let size = segment.stage.len();
                        let (destination, tail) = tail.split_at(size).map_err(io::Error::other)?;
                        rest = tail;
                        cursor = segment.stage.end;
                        pairs.push((source, destination));
                    }
                    if cursor != window.bytes {
                        return Err(io::Error::other("cache staging has unrouted bytes"));
                    }
                }
                let submitted = {
                    let mut context = core.lock_context();
                    context.device.pdma.to_host(pairs).submit()
                };
                executor.block_on(submitted).map_err(io::Error::other)?;

                Self::for_each_buffer_group(pages, &window.items, |page, items| {
                    let _access = page.buffer.acquire_dma()?;
                    let mut memory = page
                        .buffer
                        .memory
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    let destination = memory
                        .slice_mut(page.buffer.bytes.clone())
                        .map_err(io::Error::other)?;
                    let mut destination = destination.into_bytes().map_err(io::Error::other)?;
                    for item in items {
                        item.take(&stages, &mut destination)?;
                    }
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    fn for_each_buffer_group(
        pages: &[TransferPage],
        items: &[staging::Item],
        mut f: impl FnMut(&TransferPage, &[staging::Item]) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut start = 0;
        while start < items.len() {
            let page_index = items[start].page;
            let buffer_index = pages[page_index].buffer_index;
            let mut end = start + 1;
            while end < items.len() && pages[items[end].page].buffer_index == buffer_index {
                end += 1;
            }
            f(&pages[page_index], &items[start..end])?;
            start = end;
        }
        Ok(())
    }

    fn includes_layer(&self, core: &Core, index: usize) -> bool {
        self.layer_id
            .is_none_or(|layer_id| core.layout.layers[index].id == layer_id)
    }
}

// A disconnected worker queue drops accepted chunks; settle their jobs rather than hang waiters.
impl Drop for Chunk {
    fn drop(&mut self) {
        if !self.finished {
            self.finish_part(Err(io::Error::other(
                "cache copy chunk was dropped before completion",
            )));
        }
    }
}

fn transfer_ranges(
    layer: &LayerLayout,
    block: u32,
) -> io::Result<(std::ops::Range<usize>, std::ops::Range<usize>)> {
    Ok((
        layer.host_range.clone(),
        layer_range(layer.page_bytes, block)?,
    ))
}

fn allocation_transfers(
    pages: &[TransferPage],
    groups: &[Range<usize>],
    layers: &[LayerLayout],
    layer_id: Option<usize>,
) -> io::Result<Vec<AllocationTransfer>> {
    let mut transfers = Vec::new();
    for page in pages {
        for &(group, block) in &page.routes {
            let group_layers = groups
                .get(group)
                .ok_or_else(|| io::Error::other("cache copy names an unknown group"))?;
            for layer_index in group_layers.clone() {
                let layer = layers
                    .get(layer_index)
                    .ok_or_else(|| io::Error::other("cache copy names an unknown layer"))?;
                if layer_id.is_some_and(|selected| selected != layer.id) {
                    continue;
                }
                let (relative_host, device) = transfer_ranges(layer, block)?;
                transfers.push(AllocationTransfer {
                    layer: layer_index,
                    host: buffer_range(page, relative_host)?,
                    device,
                });
            }
        }
    }
    transfers.sort_unstable_by_key(|transfer| transfer.host.start);
    if transfers
        .windows(2)
        .any(|pair| pair[0].host.end > pair[1].host.start)
    {
        return Err(io::Error::other("host allocation ranges overlap"));
    }
    Ok(transfers)
}

fn next_host_range(cursor: &mut usize, host: &Range<usize>) -> io::Result<(usize, usize)> {
    let gap = host
        .start
        .checked_sub(*cursor)
        .ok_or_else(|| io::Error::other("host allocation ranges overlap"))?;
    let bytes = host
        .end
        .checked_sub(host.start)
        .ok_or_else(|| io::Error::other("host allocation range is reversed"))?;
    *cursor = host.end;
    Ok((gap, bytes))
}

fn take_host_range<T>(
    rest: T,
    cursor: &mut usize,
    range: &Range<usize>,
    mut split_at: impl FnMut(T, usize) -> io::Result<(T, T)>,
) -> io::Result<(T, T)> {
    let (gap, bytes) = next_host_range(cursor, range)?;
    let (before, tail) = split_at(rest, gap)?;
    drop(before);
    split_at(tail, bytes)
}

fn layer_range(page_bytes: usize, block: u32) -> io::Result<std::ops::Range<usize>> {
    let start = usize::try_from(block)
        .map_err(io::Error::other)?
        .checked_mul(page_bytes)
        .ok_or_else(|| io::Error::other("device page offset overflows"))?;
    let end = start
        .checked_add(page_bytes)
        .ok_or_else(|| io::Error::other("device page end overflows"))?;
    Ok(start..end)
}

fn buffer_range(
    page: &TransferPage,
    relative: std::ops::Range<usize>,
) -> io::Result<std::ops::Range<usize>> {
    if relative.end > page.buffer.bytes.len() {
        return Err(io::Error::other("cache layer range exceeds host buffer"));
    }
    let start = page
        .buffer
        .bytes
        .start
        .checked_add(relative.start)
        .ok_or_else(|| io::Error::other("host buffer offset overflows"))?;
    let end = page
        .buffer
        .bytes
        .start
        .checked_add(relative.end)
        .ok_or_else(|| io::Error::other("host buffer end overflows"))?;
    Ok(start..end)
}

impl Job {
    fn finish(&self, result: io::Result<()>) {
        let mut failure = self
            .failure
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Err(error) = result {
            failure.get_or_insert(error);
        }
        if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.completion.finish(failure.take().map_or(Ok(()), Err));
        }
    }
}

impl Transfers {
    pub(super) fn insert(&mut self, pages: &[LayerPage], completion: Arc<Completion>) {
        for &page in pages {
            self.0.insert(page, Arc::clone(&completion));
        }
    }

    pub(super) fn conflicts(&mut self, pages: &[LayerPage]) -> io::Result<bool> {
        let mut conflict = false;
        let mut poisoned = false;
        for &page in pages {
            let Some(copy) = self.0.get(&page) else {
                continue;
            };
            match copy.status() {
                TransferStatus::Pending => conflict = true,
                TransferStatus::Succeeded => {
                    self.0.remove(&page);
                }
                TransferStatus::Failed => poisoned = true,
            }
        }
        if poisoned {
            return Err(io::Error::other(
                "a failed cache transfer left this layer page unavailable",
            ));
        }
        Ok(conflict)
    }

    pub(super) fn drain(&mut self) -> io::Result<()> {
        let mut first_error = None;
        let mut seen = HashSet::new();
        for copy in self.0.values() {
            if !seen.insert(Arc::as_ptr(copy) as usize) {
                continue;
            }
            if let Err(error) = copy.done(None) {
                first_error.get_or_insert(error);
            }
        }
        self.0.clear();
        first_error.map_or(Ok(()), Err)
    }
}

impl Completion {
    pub(super) fn submitted() -> Self {
        let mut completion = Self::default();
        completion.submitted = monotonic_ns();
        completion
    }

    pub(super) fn times(&self) -> Times {
        let ended = self.ended.load(Ordering::Acquire);
        Times {
            submitted: self.submitted,
            started: self.started_at.load(Ordering::Acquire),
            ended,
        }
    }

    fn begin(&self) {
        if !self.started.swap(true, Ordering::Relaxed) {
            self.started_at.store(monotonic_ns(), Ordering::Release);
        }
    }

    fn finish(&self, result: io::Result<()>) {
        self.ended.store(monotonic_ns(), Ordering::Release);
        let status = if result.is_ok() {
            TransferStatus::Succeeded
        } else {
            TransferStatus::Failed
        };
        self.status.store(status as u8, Ordering::Release);
        *self
            .result
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) =
            Some(result.map_err(|error| error.to_string()));
        self.changed.notify_all();
    }

    fn status(&self) -> TransferStatus {
        match self.status.load(Ordering::Acquire) {
            status if status == TransferStatus::Pending as u8 => TransferStatus::Pending,
            status if status == TransferStatus::Succeeded as u8 => TransferStatus::Succeeded,
            status if status == TransferStatus::Failed as u8 => TransferStatus::Failed,
            _ => unreachable!("invalid cache transfer status"),
        }
    }

    pub(super) fn done(&self, timeout: Option<Duration>) -> io::Result<bool> {
        let started = Instant::now();
        let mut result = self
            .result
            .lock()
            .map_err(|error| io::Error::other(error.to_string()))?;
        loop {
            if let Some(result) = &*result {
                return result
                    .as_ref()
                    .map(|()| true)
                    .map_err(|error| io::Error::other(error.clone()));
            }
            match timeout {
                Some(timeout) => {
                    let left = timeout.saturating_sub(started.elapsed());
                    if left.is_zero() {
                        return Ok(false);
                    }
                    result = self
                        .changed
                        .wait_timeout(result, left)
                        .map_err(|error| io::Error::other(error.to_string()))?
                        .0;
                }
                None => {
                    result = self
                        .changed
                        .wait(result)
                        .map_err(|error| io::Error::other(error.to_string()))?;
                }
            }
        }
    }
}

impl Default for Completion {
    fn default() -> Self {
        Self {
            result: Mutex::new(None),
            changed: Condvar::new(),
            status: AtomicU8::new(TransferStatus::Pending as u8),
            started: AtomicBool::new(false),
            submitted: 0,
            started_at: AtomicU64::new(0),
            ended: AtomicU64::new(0),
        }
    }
}

fn monotonic_ns() -> u64 {
    let mut timestamp = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `timestamp` is writable and `CLOCK_MONOTONIC` is a valid clock identifier.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut timestamp) } != 0 {
        return 0;
    }
    ((timestamp.tv_sec as u128) * 1_000_000_000 + timestamp.tv_nsec as u128).min(u64::MAX as u128)
        as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(buffer_index: usize, routes: Vec<(usize, u32)>) -> TransferPage {
        page_in_allocation(buffer_index, buffer_index, routes)
    }

    fn page_in_allocation(
        buffer_index: usize,
        allocation_index: usize,
        routes: Vec<(usize, u32)>,
    ) -> TransferPage {
        use crate::tensor::BufferAccess;

        TransferPage {
            buffer_index,
            allocation_index,
            buffer: PyHostBuffer::from_shared(
                Arc::new(Mutex::new(HostBuffer::from_vec(vec![0; 16]))),
                0..16,
                Some(Arc::new(BufferAccess::default())),
            ),
            routes,
        }
    }

    #[test]
    fn page_reservations_follow_the_whole_copy_completion() {
        let completion = Arc::new(Completion::default());
        let chunks = Chunk::split(
            vec![
                page(0, vec![(0, 4)]),
                page(1, vec![(0, 4)]),
                page(2, vec![(0, 4)]),
            ],
            false,
            false,
            None,
            &completion,
        );
        assert_eq!(chunks.len(), 2);

        let page = LayerPage(0, 4);
        let mut transfers = Transfers::default();
        transfers.insert(&[page], Arc::clone(&completion));

        assert!(transfers.conflicts(&[page]).unwrap());
        chunks[0].job.finish(Ok(()));
        assert!(transfers.conflicts(&[page]).unwrap());
        chunks[1].job.finish(Ok(()));
        assert!(!transfers.conflicts(&[page]).unwrap());
    }

    #[test]
    fn completion_tracks_success_without_locking_result() {
        let completion = Completion::default();

        assert_eq!(completion.status(), TransferStatus::Pending);
        completion.finish(Ok(()));
        assert_eq!(completion.status(), TransferStatus::Succeeded);
    }

    #[test]
    fn failed_copy_keeps_all_layer_page_reservations() {
        let pages = [LayerPage(0, 7), LayerPage(0, 8)];
        let completion = Arc::new(Completion::default());
        completion.finish(Err(io::Error::other("transfer failed")));
        let mut transfers = Transfers::default();
        transfers.insert(&pages, completion);

        let error = transfers.conflicts(&pages).unwrap_err();

        assert!(error.to_string().contains("device page unavailable"));
        assert!(pages.iter().all(|page| transfers.0.contains_key(page)));
    }

    #[test]
    fn layer_reservations_allow_disjoint_layers_of_the_same_block() {
        let layer_zero = LayerPage(0, 7);
        let layer_one = LayerPage(1, 7);
        let completion = Arc::new(Completion::submitted());
        let mut transfers = Transfers::default();
        transfers.insert(&[layer_zero], completion);

        assert!(transfers.conflicts(&[layer_zero]).unwrap());
        assert!(!transfers.conflicts(&[layer_one]).unwrap());
    }

    #[test]
    fn coalesced_copy_keeps_all_pages_in_one_worker_chunk() {
        let job = Arc::new(Completion::default());
        let chunks = Chunk::split(
            (0..7)
                .map(|index| page(index, vec![(0, index as u32)]))
                .collect(),
            true,
            true,
            None,
            &job,
        );
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].pages.len(), 7);
        assert!(chunks[0].coalesced);
    }

    #[test]
    fn page_batches_keep_distinct_allocations_together() {
        let pages = vec![
            page(9, vec![(0, 9)]),
            page(3, vec![(0, 3)]),
            page(1, vec![(0, 1)]),
            page(8, vec![(0, 8)]),
        ];
        let chunks = Chunk::partition_pages(pages, false);
        let pages: Vec<Vec<_>> = chunks
            .iter()
            .map(|chunk| {
                chunk
                    .iter()
                    .map(|page| (page.buffer_index, page.routes.clone()))
                    .collect()
            })
            .collect();

        assert_eq!(
            pages,
            [
                vec![(3, vec![(0, 3)]), (9, vec![(0, 9)])],
                vec![(1, vec![(0, 1)]), (8, vec![(0, 8)])]
            ]
        );
    }

    #[test]
    fn pages_in_one_allocation_share_bounded_scatter_chunks() {
        let chunks = Chunk::partition_pages(
            vec![
                page_in_allocation(0, 0, vec![(0, 0)]),
                page_in_allocation(1, 0, vec![(0, 1)]),
                page_in_allocation(2, 0, vec![(0, 2)]),
                page_in_allocation(3, 0, vec![(0, 3)]),
                page_in_allocation(4, 0, vec![(0, 4)]),
                page_in_allocation(5, 1, vec![(0, 5)]),
            ],
            false,
        );

        assert_eq!(chunks.len(), 4);
        assert_eq!(
            chunks.iter().map(Vec::len).collect::<Vec<_>>(),
            [2, 2, 1, 1]
        );
        for chunk in &chunks[..3] {
            assert!(chunk.iter().all(|page| page.allocation_index == 0));
        }
        assert_eq!(chunks[3][0].allocation_index, 1);
        assert_eq!(chunks[0][0].buffer_index, 0);
        assert_eq!(chunks[0][1].buffer_index, 1);
        assert_eq!(chunks[1][0].buffer_index, 2);
        assert_eq!(chunks[1][1].buffer_index, 3);
        assert_eq!(chunks[2][0].buffer_index, 4);
    }

    #[test]
    fn shared_allocation_chunks_never_repeat_a_buffer() {
        let chunks = Chunk::partition_pages(
            vec![
                page_in_allocation(1, 0, vec![(0, 1)]),
                page_in_allocation(1, 0, vec![(0, 10)]),
                page_in_allocation(2, 0, vec![(0, 2)]),
            ],
            false,
        );

        assert_eq!(chunks.len(), 2);
        for chunk in chunks {
            assert!(chunk.len() <= COPY_CHUNK_BLOCKS);
            assert!(chunk.iter().all(|page| page.allocation_index == 0));
            let indices = chunk
                .iter()
                .map(|page| page.buffer_index)
                .collect::<HashSet<_>>();
            assert_eq!(indices.len(), chunk.len());
        }
    }

    #[test]
    fn shared_allocation_pages_map_to_disjoint_host_ranges() {
        use crate::tensor::BufferAccess;

        let memory = Arc::new(Mutex::new(HostBuffer::from_vec(vec![0; 32])));
        let pages = [0, 1].map(|index| TransferPage {
            buffer_index: index,
            allocation_index: 0,
            buffer: PyHostBuffer::from_shared(
                Arc::clone(&memory),
                index * 16..(index + 1) * 16,
                Some(Arc::new(BufferAccess::default())),
            ),
            routes: vec![(0, index as u32)],
        });
        assert!(Arc::ptr_eq(
            &pages[0].buffer.memory,
            &pages[1].buffer.memory
        ));

        let layer = LayerLayout {
            id: 0,
            page_bytes: 4,
            host_range: 4..8,
        };
        let (host_range, device_range) = transfer_ranges(&layer, 3).unwrap();

        assert_eq!(buffer_range(&pages[0], host_range.clone()).unwrap(), 4..8);
        assert_eq!(buffer_range(&pages[1], host_range).unwrap(), 20..24);
        assert_eq!(device_range, 12..16);
    }

    #[test]
    fn shared_allocation_routes_map_each_page_and_layer_once() {
        use crate::tensor::BufferAccess;

        let memory = Arc::new(Mutex::new(HostBuffer::from_vec(vec![0; 16])));
        let page = |buffer_index, block| TransferPage {
            buffer_index,
            allocation_index: 0,
            buffer: PyHostBuffer::from_shared(
                Arc::clone(&memory),
                buffer_index * 8..(buffer_index + 1) * 8,
                Some(Arc::new(BufferAccess::default())),
            ),
            routes: vec![(0, block)],
        };
        let pages = [page(0, 1), page(1, 3)];
        let groups = [0..2];
        let layers = [
            LayerLayout {
                id: 0,
                page_bytes: 4,
                host_range: 0..4,
            },
            LayerLayout {
                id: 1,
                page_bytes: 4,
                host_range: 4..8,
            },
        ];

        let transfers = allocation_transfers(&pages, &groups, &layers, None).unwrap();

        assert_eq!(
            transfers,
            [
                AllocationTransfer {
                    layer: 0,
                    host: 0..4,
                    device: 4..8,
                },
                AllocationTransfer {
                    layer: 1,
                    host: 4..8,
                    device: 4..8,
                },
                AllocationTransfer {
                    layer: 0,
                    host: 8..12,
                    device: 12..16,
                },
                AllocationTransfer {
                    layer: 1,
                    host: 12..16,
                    device: 12..16,
                },
            ]
        );

        let layer_transfers = allocation_transfers(&pages, &groups, &layers, Some(1)).unwrap();
        assert_eq!(
            layer_transfers,
            [
                AllocationTransfer {
                    layer: 1,
                    host: 4..8,
                    device: 4..8,
                },
                AllocationTransfer {
                    layer: 1,
                    host: 12..16,
                    device: 12..16,
                },
            ]
        );
    }

    #[test]
    fn shared_allocation_ranges_consume_gaps_before_each_page() {
        use std::collections::VecDeque;

        let mut cursor = 0;
        let mut rest = VecDeque::from_iter(0..32);
        let mut destinations = Vec::new();
        for range in [4..8, 20..24] {
            let (destination, tail) =
                take_host_range(rest, &mut cursor, &range, |mut rest, bytes| {
                    if bytes > rest.len() {
                        return Err(io::Error::other("range exceeds test buffer"));
                    }
                    let tail = rest.split_off(bytes);
                    Ok((rest, tail))
                })
                .unwrap();
            destinations.push(destination.into_iter().collect::<Vec<_>>());
            rest = tail;
        }
        assert_eq!(destinations, [vec![4, 5, 6, 7], vec![20, 21, 22, 23]]);
        assert_eq!(cursor, 24);
        assert!(next_host_range(&mut cursor, &(16..20)).is_err());
    }

    #[test]
    fn block_index_changes_device_range_but_not_host_page_range() {
        let layer = LayerLayout {
            id: 0,
            page_bytes: 8,
            host_range: 24..40,
        };

        assert_eq!(transfer_ranges(&layer, 0).unwrap(), (24..40, 0..8));
        assert_eq!(transfer_ranges(&layer, 3).unwrap(), (24..40, 24..32));
    }
}
