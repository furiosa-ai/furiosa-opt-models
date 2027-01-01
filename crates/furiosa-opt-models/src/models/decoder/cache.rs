//! The caches a decoder's calls attend to: storage a framework allocates from a `Spec`, and the
//! views of it that the decoder's calls borrow.
//!
//! - A `Spec` is layers that share one entry format: an entry is a block of positions in a paged
//!   cache, and a state in a recurrent one. A decoder lists a spec for each cache its calls take.
//! - A `Cache` holds `count` entries of every layer of one spec, a U8 `[count, entry_bytes]` tensor
//!   each. The layers it allocates occupy
//!   consecutive memory, in spec order; a paged cache on the caller's storage requires the same.
//! - A `Table` names the entries of one cache that a sequence reads and writes.
//! - A decoder's first call builds its views of a cache's layers; every later call borrows them.
//! - `Pages` places each block of a table in device memory, for a framework that copies blocks to
//!   and from the host. A decoder that lists a partitioned cache lays out its records there.
//! - A `Layout` is those places alone: the bytes a block takes of a page of each layer, and the
//!   chips that hold it.

use super::deepseek_v4;
use crate::Error;
use crate::tensor::{Bounds, Dtype, Running, Tensor, accepted, device, share};
use furiosa_opt_kernels::tensor::cache::Block;
use furiosa_opt_std::prelude::{AxisName, Chips, Device, HbmBuffer, HostBufferSlice};
use furiosa_opt_std::runtime::{HbmBufferSlice, Submitted};
use std::any::Any;
use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// The bytes of a layer that a device table's I32 byte offsets reach.
const REACH: usize = 1 << 31;

/// The cached positions the layers of a paged cache attend to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Window {
    /// All of them.
    #[default]
    Full,
    /// This many of the most recent ones.
    Sliding(usize),
    /// Those of the row's own chunk, of this many positions each.
    Chunked(usize),
}

/// The layers and the entry format of one [`Cache`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Spec {
    /// Keys and values: an entry is a block of `block_size` positions, `block_bytes` in one layer.
    Paged {
        layers: Vec<usize>,
        block_size: usize,
        block_bytes: usize,
        window: Window,
    },
    /// Recurrent states: an entry is one state, `state_bytes` in one layer.
    Recurrent {
        layers: Vec<usize>,
        state_bytes: usize,
    },
    /// Records of several roles in one pool of pages: an entry is a page, `page_bytes` in one
    /// layer. Each chip holds the blocks of its own sequences.
    ///
    /// Block IDs start at one, for zero names no block, and block `id` lies on chip `id / blocks`.
    /// Of a chip's `blocks` IDs, the last `halves` name half a page each.
    Partitioned {
        layers: Vec<usize>,
        page_bytes: usize,
        /// Pages of a layer on each chip, those the decoder keeps for itself included.
        pages: usize,
        /// Block IDs of a chip.
        blocks: usize,
        /// Those of them that name half a page.
        halves: usize,
        chips: usize,
        roles: Vec<Role>,
    },
}

/// What one kind of block of a partitioned cache holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Role {
    /// Positions a block covers.
    pub block_size: usize,
    pub window: Window,
    /// Whether its blocks may be half a page.
    pub halves: bool,
}

/// The entries of one [`Cache`] that a sequence reads and writes.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Table {
    /// The blocks that hold the sequence's positions, in position order.
    Paged(Vec<u32>),
    /// The state the appended tokens start from, a zero state without one, and the states they
    /// write: one after the last token, or one after each token.
    Recurrent { read: Option<u32>, write: Vec<u32> },
    /// The blocks of each role of a partitioned cache, in the spec's order, each in position order;
    /// zero where the sequence holds none.
    Partitioned(Arc<[Vec<u32>]>),
}

impl Spec {
    /// Keys and values in blocks of [`Block`] positions, of `block_bytes` in each of `layers`.
    pub(super) fn paged(layers: Vec<usize>, block_bytes: usize, window: Window) -> Self {
        Self::Paged {
            layers,
            block_size: Block::SIZE,
            block_bytes,
            window,
        }
    }

    /// The model layers the cache holds, in storage order.
    pub fn layers(&self) -> &[usize] {
        match self {
            Self::Paged { layers, .. }
            | Self::Recurrent { layers, .. }
            | Self::Partitioned { layers, .. } => layers,
        }
    }

    /// Bytes one entry spans in one layer, on each chip.
    pub fn entry_bytes(&self) -> usize {
        match *self {
            Self::Paged { block_bytes, .. } => block_bytes,
            Self::Recurrent { state_bytes, .. } => state_bytes,
            Self::Partitioned { page_bytes, .. } => page_bytes,
        }
    }

    /// Bytes one entry spans across all layers, on each chip.
    pub fn total_entry_bytes(&self) -> usize {
        self.layers().len() * self.entry_bytes()
    }

    /// Maximum entries whose byte offsets within a layer fit I32; zero for a spec of no layer or of
    /// empty entries.
    pub fn capacity(&self) -> usize {
        self.check().map_or(0, |()| REACH / self.entry_bytes())
    }

    /// Maximum entries whose layers fit `bytes_per_chip` together, at most [`Self::capacity`].
    pub fn fit(&self, bytes_per_chip: usize) -> usize {
        match self.capacity() {
            0 => 0,
            capacity => (bytes_per_chip / self.total_entry_bytes()).min(capacity),
        }
    }

    /// Refuses a spec of no layer or of empty entries.
    fn check(&self) -> Result<(), Error> {
        let reason = match self {
            _ if self.layers().is_empty() => "cache spec lists no layer",
            _ if self.entry_bytes() == 0 => "cache entries hold no bytes",
            Self::Paged { block_size: 0, .. } => "cache blocks hold no position",
            _ => return Ok(()),
        };
        Err(Error::invalid(reason))
    }

    /// Refuses no entry a layer, and more than `capacity`.
    fn admit(&self, count: usize) -> Result<(), Error> {
        self.check()?;
        if count == 0 {
            return Err(Error::invalid("a cache holds at least one entry"));
        }
        if count > self.capacity() {
            return Err(Error::invalid("cache entries pass I32 byte offsets"));
        }
        if matches!(self, Self::Partitioned { pages, .. } if *pages != count) {
            return Err(Error::invalid(
                "a partitioned cache holds the pages its spec lists",
            ));
        }
        Ok(())
    }
}

/// The storage of one [`Spec`], with the views one decoder keeps of it.
pub struct Cache {
    /// Each layer's entries, in spec order.
    layers: Vec<Tensor>,
    /// Entries per layer.
    count: usize,
    spec: Spec,
    /// The decoder's own type of views; none before its first call.
    views: Option<Box<dyn Any + Send + Sync>>,
    /// The one allocation of the layers, unless the caller made them.
    whole: Option<Tensor>,
    /// The record that holds the latest sums of each open block.
    versions: Mutex<HashMap<u32, u8>>,
}

impl fmt::Debug for Cache {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Cache")
            .field("count", &self.count)
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl Cache {
    /// Allocate `count` entries of every layer `spec` lists on `device`; refuses none, and more
    /// than the spec's capacity.
    ///
    /// The layers are slices of one allocation in spec order, so each starts `count` entries after
    /// the one before it.
    pub fn new(device: &mut Device, spec: &Spec, count: usize) -> Result<Self, Error> {
        spec.admit(count)?;
        let entries = (count.checked_mul(spec.layers().len()))
            .ok_or_else(|| Error::invalid("cache size overflows usize"))?;
        let backing =
            Tensor::<device::Dram>::empty(device, vec![entries, spec.entry_bytes()], Dtype::U8)?;
        let layers = (0..entries)
            .step_by(count)
            .map(|start| backing.slice(start..start + count))
            .collect::<Result<Vec<_>, _>>()?;
        if matches!(spec, Spec::Partitioned { .. }) {
            deepseek_v4::initialize(device, spec, backing.buffer())?;
        }
        Ok(Self {
            whole: Some(backing),
            ..Self::build(spec, layers)?
        })
    }

    /// A cache on the caller's storage: `layers` holds a U8 `[count, entry_bytes]` tensor for each
    /// layer of `spec`, in its order, all of one `count`.
    ///
    /// A device addresses every layer of a paged cache from the first one, so they must follow one
    /// another in memory, as slices of one tensor do. A partitioned cache is one allocation, which
    /// only [`Self::new`] makes.
    pub fn from_layers(spec: &Spec, layers: Vec<Tensor>) -> Result<Self, Error> {
        if matches!(spec, Spec::Partitioned { .. }) {
            return Err(Error::invalid(
                "a partitioned cache allocates its own storage",
            ));
        }
        Self::build(spec, layers)
    }

    fn build(spec: &Spec, layers: Vec<Tensor>) -> Result<Self, Error> {
        spec.check()?;
        if layers.len() != spec.layers().len() {
            return Err(Error::invalid(
                "a cache holds a tensor for each layer of its spec",
            ));
        }
        let entries = |layer: &Tensor| match (layer.dtype(), layer.shape()) {
            (Dtype::U8, &[count, bytes]) if bytes == spec.entry_bytes() => Ok(count),
            _ => Err(Error::invalid(
                "a cache layer is a U8 tensor of whole entries",
            )),
        };
        let count = entries(&layers[0])?;
        for layer in &layers {
            if entries(layer)? != count {
                return Err(Error::invalid("cache layers have unequal sizes"));
            }
        }
        spec.admit(count)?;
        let apart = |pair: &[Tensor]| {
            pair[0].buffer().addr() + pair[0].buffer().size() != pair[1].buffer().addr()
        };
        if matches!(spec, Spec::Paged { .. }) && layers.windows(2).any(apart) {
            return Err(Error::invalid(
                "paged cache layers do not follow one another",
            ));
        }
        Ok(Self {
            layers,
            count,
            spec: spec.clone(),
            views: None,
            whole: None,
            versions: Mutex::default(),
        })
    }

    /// The spec the cache was built for.
    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    /// Entries per layer.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Device bytes of all layers together, on each chip.
    pub fn bytes(&self) -> usize {
        self.layers.len() * self.count * self.spec.entry_bytes()
    }

    /// Each layer's entries as U8 `[count, entry_bytes]`, in spec order.
    pub fn layers(&self) -> &[Tensor] {
        &self.layers
    }

    /// The entries of model layer `layer_id`, or `None` when the spec does not list it.
    pub fn layer(&self, layer_id: usize) -> Option<&Tensor> {
        let at = (self.spec.layers().iter()).position(|&layer| layer == layer_id)?;
        self.layers.get(at)
    }

    /// Block IDs each chip holds of its own in a partitioned cache; every chip holds all `count`
    /// entries of another one.
    pub fn run(&self) -> usize {
        match self.spec {
            Spec::Partitioned { blocks, .. } => blocks,
            Spec::Paged { .. } | Spec::Recurrent { .. } => self.count,
        }
    }

    /// Where the entries of table `group` lie: the one table of a paged or recurrent cache, or that
    /// of a role of a partitioned one. Roles of one block size and window share a table, so each of
    /// them names a layout that holds the records of all.
    pub fn page_layout(&self, group: usize) -> Result<Layout, Error> {
        match &self.spec {
            Spec::Partitioned { .. } => deepseek_v4::layout(&self.spec, group),
            Spec::Paged { .. } | Spec::Recurrent { .. } if group == 0 => {
                let lanes = self.layers.iter().map(|_| self.spec.entry_bytes());
                Ok(Layout::plain(lanes, self.count, Copies::All))
            }
            Spec::Paged { .. } | Spec::Recurrent { .. } => {
                Err(Error::invalid("the cache has one table"))
            }
        }
    }

    /// The entries of table `group` in device memory, placed as [`Self::page_layout`] says.
    pub fn pages(&self, group: usize) -> Result<Pages, Error> {
        Pages::laid(self.layers.iter(), self.page_layout(group)?)
    }

    /// Which of its two records each of `blocks` holds its latest sums in, for a partitioned cache
    /// that sums into open blocks: the one the last submitted call wrote or [`Self::commit`] named,
    /// none for a block neither did.
    pub fn committed(&self, blocks: &[u32]) -> Result<Vec<Option<u8>>, Error> {
        let versions = self.sums()?;
        Ok(blocks
            .iter()
            .map(|block| versions.get(block).copied())
            .collect())
    }

    /// Makes record `versions[i]`, 0 or 1, the one that holds the latest sums of `blocks[i]`, as
    /// after a copy of the block from another cache.
    pub fn commit(&self, blocks: &[u32], versions: &[u8]) -> Result<(), Error> {
        if blocks.len() != versions.len() {
            return Err(Error::invalid("blocks and versions differ in length"));
        }
        if versions.iter().any(|&version| version > 1) {
            return Err(Error::invalid("a block's version is 0 or 1"));
        }
        (self.sums()?).extend(blocks.iter().copied().zip(versions.iter().copied()));
        Ok(())
    }

    fn sums(&self) -> Result<MutexGuard<'_, HashMap<u32, u8>>, Error> {
        match self.spec {
            Spec::Partitioned { .. } => {
                Ok(self.versions.lock().unwrap_or_else(PoisonError::into_inner))
            }
            Spec::Paged { .. } | Spec::Recurrent { .. } => {
                Err(unsupported("the cache sums into no open block"))
            }
        }
    }

    /// The memory of every layer, one after another, if [`Self::new`] allocated it.
    pub(super) fn whole(&self) -> Option<&HbmBuffer> {
        self.whole.as_ref().map(Tensor::buffer)
    }

    /// The blocks that `bind` splits every layer's storage into: the first call that asks for blocks of
    /// type `V` binds them, and they stay until a call asks for another type.
    pub(super) fn blocks_mut<V: Send + Sync + 'static, E>(
        &mut self,
        bind: impl FnOnce(Vec<HbmBuffer>) -> Result<V, E>,
    ) -> Result<&mut V, Error>
    where
        Error: From<E>,
    {
        if !self.views.as_ref().is_some_and(|views| views.is::<V>()) {
            let layers = self.layers.iter().map(|layer| layer.clone().into_buffer());
            self.views = Some(Box::new(bind(layers.collect())?));
        }
        Ok((self.views.as_mut())
            .and_then(|views| views.downcast_mut::<V>())
            .unwrap_or_else(|| unreachable!("the cache holds views of the type just built")))
    }

    /// Refuses `caches` unless they hold one for each of `specs`, in order.
    pub(super) fn check_all(specs: &[Spec], caches: &[&Self]) -> Result<(), Error> {
        if caches.len() != specs.len() {
            return Err(Error::invalid("call holds a cache for each cache spec"));
        }
        if (caches.iter().zip(specs)).any(|(cache, spec)| cache.spec() != spec) {
            return Err(Error::invalid("cache was allocated for another model"));
        }
        Ok(())
    }
}

/// The chips that hold a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Copies {
    /// Every chip, each its own bytes at the same place.
    All,
    /// One chip: each holds `run` block IDs, one chip after another.
    One { run: usize },
}

/// Bytes of a block in its page of one lane, at byte `row` of all the block's bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub lane: usize,
    /// Bytes of a page of the lane.
    pub page: usize,
    pub offset: usize,
    pub bytes: usize,
    pub row: usize,
}

/// Blocks that share pages, one a slot, from page `first` of every lane on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packed {
    pub first: usize,
    /// What a block at each slot of a page holds.
    pub slots: Vec<Vec<Part>>,
}

/// Where the blocks of one table lie in the lanes of a cache, a lane for each of its layers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub copies: Copies,
    /// Pages before the first block's, which hold no block.
    pub first: usize,
    /// Leading block IDs of a chip that take a page each; those after them are `packed`.
    pub pages: usize,
    /// What a block with a page of its own holds.
    pub parts: Vec<Part>,
    /// None for a table whose blocks all take a page.
    pub packed: Option<Packed>,
}

impl Layout {
    /// Blocks of `pages` pages from the start of each lane, a page of `lanes[i]` bytes in lane `i`.
    fn plain(lanes: impl IntoIterator<Item = usize>, pages: usize, copies: Copies) -> Self {
        let mut row = 0;
        let parts = (lanes.into_iter().enumerate())
            .map(|(lane, page)| {
                let part = Part {
                    lane,
                    page,
                    offset: 0,
                    bytes: page,
                    row,
                };
                row += page;
                part
            })
            .collect();
        Self {
            copies,
            first: 0,
            pages,
            parts,
            packed: None,
        }
    }

    /// Bytes of a block on each chip that holds it, wherever the block lies.
    pub fn block_bytes(&self) -> usize {
        self.parts.iter().map(|part| part.bytes).sum()
    }

    /// The chip that holds `block`; none when every chip does.
    pub fn chip(&self, block: usize) -> Option<usize> {
        match self.copies {
            Copies::All => None,
            Copies::One { run } => Some(block / run),
        }
    }

    /// The parts of `block`, each with the byte of its lane it starts at; none for a block the
    /// table cannot hold.
    pub fn locate(&self, block: usize) -> Option<impl Iterator<Item = (Part, usize)>> {
        let local = match self.copies {
            Copies::All => block,
            Copies::One { run } => block % run,
        };
        let (page, parts) = match local.checked_sub(self.pages) {
            None => (self.first + local, &self.parts),
            Some(at) => {
                let Packed { first, slots } = self.packed.as_ref()?;
                (first + at / slots.len(), &slots[at % slots.len()])
            }
        };
        Some((parts.iter()).map(move |&part| (part, page * part.page + part.offset)))
    }
}

/// The blocks of one table in device memory, each a set of copies to or from one span of host
/// bytes. A block's host bytes are its parts in turn, each part's bytes chip after chip.
pub struct Pages {
    lanes: Vec<(HbmBuffer, Bounds)>,
    layout: Layout,
    /// Chips of the device.
    chips: usize,
}

impl Pages {
    /// Blocks that take one page of each of `layers`, given with the bytes of its page: block `j`
    /// at page `j`, on every chip, or with `run` at page `j % run` of chip `j / run`.
    pub fn new(layers: &[(&Tensor, usize)], run: Option<usize>) -> Result<Self, Error> {
        if (layers.iter()).any(|&(_, page)| page == 0 || !page.is_multiple_of(8)) {
            return Err(Error::invalid("a page is a positive multiple of 8 bytes"));
        }
        let held = (layers.iter())
            .map(|(layer, page)| layer.buffer().size() / page)
            .min()
            .ok_or_else(|| Error::invalid("pages span at least one layer"))?;
        let (pages, copies) = match run {
            None => (held, Copies::All),
            Some(run) if (1..=held).contains(&run) => (run, Copies::One { run }),
            Some(_) => {
                return Err(Error::invalid(
                    "a chip's run of blocks is empty or passes a layer",
                ));
            }
        };
        let layout = Layout::plain(layers.iter().map(|&(_, page)| page), pages, copies);
        Self::laid(layers.iter().map(|&(layer, _)| layer), layout)
    }

    /// The blocks `layout` places in `lanes`.
    fn laid<'a>(lanes: impl Iterator<Item = &'a Tensor>, layout: Layout) -> Result<Self, Error> {
        let (lanes, chips): (Vec<_>, Vec<_>) = lanes
            .map(|lane| {
                let chips = lane.mapping().0.size();
                ((share(lane.buffer()), lane.bounds()), chips)
            })
            .unzip();
        match chips[..] {
            [chips, ref rest @ ..] if rest.iter().all(|&other| other == chips) => Ok(Self {
                lanes,
                layout,
                chips,
            }),
            _ => Err(Error::invalid("the layers lie on devices of unequal chips")),
        }
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Host bytes a block takes: its bytes on each chip that holds it.
    pub fn size(&self) -> usize {
        self.layout.block_bytes() * self.copies()
    }

    /// The copies of `block`, on the chips that hold it alone; refuses a block the table lacks.
    pub fn pieces(&self, block: usize) -> Result<Vec<Piece>, Error> {
        let chip = self.layout.chip(block);
        let parts = (self.layout.locate(block)).filter(|_| chip.is_none_or(|at| at < self.chips));
        let parts =
            parts.ok_or_else(|| Error::invalid(format!("the table holds no block {block}")))?;
        let copies = self.copies();
        parts
            .map(|(part, start)| {
                let (lane, bounds) = &self.lanes[part.lane];
                Ok(Piece {
                    buffer: lane.alias(start..start + part.bytes)?,
                    chips: chip.map_or_else(|| (..).into(), Chips::from),
                    row: part.row * copies..(part.row + part.bytes) * copies,
                    bounds: bounds.clone(),
                    integers: false,
                })
            })
            .collect()
    }

    /// Chips that hold a block.
    fn copies(&self) -> usize {
        match self.layout.copies {
            Copies::All => self.chips,
            Copies::One { .. } => 1,
        }
    }
}

/// One copy between device bytes and `row` of a block's host bytes.
pub struct Piece {
    /// The bytes on each of `chips`.
    buffer: HbmBuffer,
    chips: Chips,
    row: Range<usize>,
    /// Where a copy into the bytes notes the range of the values it wrote.
    bounds: Bounds,
    /// Whether the bytes are I32 values, on every chip.
    integers: bool,
}

impl Piece {
    /// All of `tensor`, on every chip.
    pub fn whole(tensor: &Tensor) -> Self {
        let buffer = share(tensor.buffer());
        Self {
            chips: (..).into(),
            row: 0..buffer.size() * tensor.mapping().0.size(),
            buffer,
            bounds: tensor.bounds(),
            integers: tensor.dtype() == Dtype::I32,
        }
    }

    /// The place of its copy in the block's host bytes.
    pub fn row(&self) -> Range<usize> {
        self.row.clone()
    }

    /// The device bytes on its chips, to copy to the host.
    pub fn slice(&self) -> Result<HbmBufferSlice<'_>, Error> {
        Ok(self.buffer.slice(self.chips, ..)?)
    }
}

/// Fill each piece with the host bytes beside it, in one batch; return once the device accepted it.
pub fn fill<'a>(
    device: &mut Device,
    pairs: impl IntoIterator<Item = (HostBufferSlice<'a>, &'a mut Piece)>,
) -> Result<Submitted<Running<()>>, Error> {
    let (mut copies, mut written) = (Vec::new(), Vec::new());
    for (host, piece) in pairs {
        let end = match piece.integers {
            true => Some(Bounds::of(&host.bytes()?)),
            false => None,
        };
        let start = piece.buffer.addr();
        written.push((&piece.bounds, start..start + piece.buffer.size(), end));
        copies.push((host, piece.buffer.slice_mut(piece.chips, ..)?));
    }
    let copy = accepted(Box::pin(device.pdma.to_hbm(copies).submit()))?;
    for (bounds, span, end) in written {
        bounds.write(span, end);
    }
    Ok(Submitted::new(copy))
}

fn unsupported(reason: &str) -> Error {
    Error::Unsupported {
        name: "cache".into(),
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_std::prelude::{HostBuffer, Topology};

    /// Pages of 16 positions and `block_bytes` bytes, over `layers`.
    fn paged(block_bytes: usize, layers: Range<usize>) -> Spec {
        Spec::Paged {
            layers: layers.collect(),
            block_size: 16,
            block_bytes,
            window: Window::Full,
        }
    }

    /// States of `state_bytes` bytes, over `layers`.
    fn recurrent(state_bytes: usize, layers: Range<usize>) -> Spec {
        Spec::Recurrent {
            layers: layers.collect(),
            state_bytes,
        }
    }

    fn device() -> Device {
        furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 })
    }

    /// Layers of whole entries follow one another in memory, each found by its model index.
    #[test]
    fn allocates_every_layer() -> Result<(), Error> {
        let mut device = device();
        for spec in [paged(64, 2..5), recurrent(32, 2..5)] {
            let cache = Cache::new(&mut device, &spec, 3)?;
            let size = 3 * spec.entry_bytes();
            assert_eq!((cache.count(), cache.bytes()), (3, 3 * size));
            assert_eq!(cache.spec(), &spec);
            for (id, layer) in (2..5).zip(cache.layers()) {
                assert_eq!(layer.shape(), [3, spec.entry_bytes()]);
                assert_eq!(layer.dtype(), Dtype::U8);
                assert_eq!(
                    cache.layer(id).unwrap().buffer().addr(),
                    layer.buffer().addr()
                );
            }
            assert!(cache.layer(0).is_none() && cache.layer(5).is_none());
            for pair in cache.layers().windows(2) {
                assert_eq!(pair[0].buffer().addr() + size, pair[1].buffer().addr());
            }
        }
        Ok(())
    }

    /// Each rule refuses a cache that breaks only it, with its own message.
    #[test]
    fn refuses_unallocatable_caches() {
        let mut device = device();
        let tokenless = Spec::Paged {
            layers: vec![0],
            block_size: 0,
            block_bytes: 64,
            window: Window::Full,
        };
        let past = "cache entries pass I32 byte offsets";
        for (spec, count, message) in [
            (paged(64, 0..1), 0, "a cache holds at least one entry"),
            (paged(64, 0..0), 1, "cache spec lists no layer"),
            (recurrent(0, 0..1), 1, "cache entries hold no bytes"),
            (tokenless, 1, "cache blocks hold no position"),
            (paged(64, 0..1), (1 << 25) + 1, past),
            (recurrent(64, 0..1), usize::MAX, past),
        ] {
            let error = Cache::new(&mut device, &spec, count).expect_err(message);
            assert!(matches!(&error, Error::InvalidInput(reason) if reason == message));
        }
        assert!(paged(64, 0..1).admit(1 << 25).is_ok());
    }

    /// A cache on the caller's tensors shares them; tensors that are not its layers are refused.
    #[test]
    fn holds_the_callers_layers() -> Result<(), Error> {
        let device = device();
        let backing = Tensor::<device::Dram>::empty(&device, vec![8, 64], Dtype::U8)?;
        let slices = |rows: &[Range<usize>]| {
            (rows.iter())
                .map(|rows| backing.slice(rows.clone()))
                .collect::<Result<Vec<_>, _>>()
        };
        let cache = Cache::from_layers(&paged(64, 0..2), slices(&[2..4, 4..6])?)?;
        assert_eq!((cache.count(), cache.bytes()), (2, 256));
        let layer = cache.layer(1).unwrap().buffer();
        assert_eq!(layer.addr(), backing.buffer().addr() + 256);
        Cache::from_layers(&recurrent(64, 0..2), slices(&[4..6, 0..2])?)?;

        let words = Tensor::<device::Dram>::empty(&device, vec![2, 16], Dtype::I32)?;
        let partial = Tensor::<device::Dram>::empty(&device, vec![2, 96], Dtype::U8)?;
        let missing = "a cache holds a tensor for each layer of its spec";
        let whole = "a cache layer is a U8 tensor of whole entries";
        let apart = "paged cache layers do not follow one another";
        for (layers, message) in [
            (vec![], missing),
            (slices(&[Range { start: 0, end: 2 }])?, missing),
            (slices(&[0..2, 2..3])?, "cache layers have unequal sizes"),
            (vec![words.clone(), words], whole),
            (vec![partial.clone(), partial], whole),
            (slices(&[0..0, 0..0])?, "a cache holds at least one entry"),
            (slices(&[0..2, 4..6])?, apart),
            (slices(&[2..4, 0..2])?, apart),
        ] {
            let error = Cache::from_layers(&paged(64, 0..2), layers).expect_err(message);
            assert!(
                matches!(&error, Error::InvalidInput(reason) if reason == message),
                "{message}: {error}"
            );
        }
        Ok(())
    }

    /// A partitioned cache allocates exactly the pages its spec lists, on storage of its own.
    #[test]
    fn allocates_the_pages_of_a_partitioned_cache() -> Result<(), Error> {
        let mut device = device();
        let spec = Spec::Partitioned {
            layers: vec![0, 1],
            page_bytes: 64,
            pages: 4,
            blocks: 5,
            halves: 2,
            chips: 1,
            roles: vec![Role {
                block_size: 16,
                window: Window::Full,
                halves: true,
            }],
        };
        let cache = Cache::new(&mut device, &spec, 4)?;
        assert_eq!((cache.run(), cache.bytes()), (5, 2 * 4 * 64));
        assert!(matches!(cache.pages(0), Err(Error::Unsupported { .. })));
        for refused in [
            Cache::new(&mut device, &spec, 3),
            Cache::from_layers(&spec, cache.layers().to_vec()),
        ] {
            assert!(matches!(refused, Err(Error::InvalidInput(_))));
        }
        Ok(())
    }

    /// A paged cache's one table holds a page of every layer on every chip, and no versions.
    #[test]
    fn lays_out_a_paged_cache() -> Result<(), Error> {
        let cache = Cache::new(&mut device(), &paged(64, 2..5), 3)?;
        assert_eq!(cache.run(), 3);
        let layout = cache.page_layout(0)?;
        assert_eq!((layout.copies, layout.block_bytes()), (Copies::All, 3 * 64));
        assert!(cache.pages(0)?.pieces(2).is_ok() && cache.pages(0)?.pieces(3).is_err());
        assert!(cache.page_layout(1).is_err() && cache.committed(&[1]).is_err());
        for (blocks, versions) in [(&[1, 2][..], &[0][..]), (&[1], &[2])] {
            assert!(matches!(
                cache.commit(blocks, versions),
                Err(Error::InvalidInput(_))
            ));
        }
        Ok(())
    }

    /// A budget fits as many entries as it pays for, up to the I32 offset cap.
    #[test]
    fn fits_entries_into_a_budget() {
        for spec in [paged(64, 0..2), recurrent(32, 2..5)] {
            let bytes = spec.total_entry_bytes();
            assert_eq!(bytes, spec.layers().len() * spec.entry_bytes());
            for count in [1, 2, 7] {
                assert_eq!(spec.fit(count * bytes), count);
                assert_eq!(spec.fit(count * bytes - 1), count - 1);
            }
            assert_eq!(spec.capacity(), (1 << 31) / spec.entry_bytes());
            assert_eq!((spec.fit(0), spec.fit(usize::MAX)), (0, spec.capacity()));
        }
        for empty in [paged(64, 0..0), paged(0, 0..1), recurrent(0, 0..1)] {
            assert_eq!((empty.capacity(), empty.fit(4096)), (0, 0));
        }
    }

    /// A chip's first blocks take a page each past the head pages and its last ones a slot of a
    /// shared page; each chip repeats the places of the one before it, and a table without shared
    /// pages holds no block past its own.
    #[test]
    fn places_blocks_past_the_head_pages() {
        let part = |lane, offset| Part {
            lane,
            page: 64,
            offset,
            bytes: 16,
            row: 16 * lane,
        };
        let mut layout = Layout {
            copies: Copies::One { run: 7 },
            first: 4,
            pages: 3,
            parts: vec![part(0, 8), part(1, 0)],
            packed: Some(Packed {
                first: 5,
                slots: vec![vec![part(0, 0), part(1, 0)], vec![part(0, 32), part(1, 32)]],
            }),
        };
        let starts = |layout: &Layout, block| -> Option<Vec<usize>> {
            Some(layout.locate(block)?.map(|(_, start)| start).collect())
        };
        assert_eq!(layout.block_bytes(), 32);
        for chip in 0..4 {
            for (local, places) in [
                (0, [4 * 64 + 8, 4 * 64]),
                (2, [6 * 64 + 8, 6 * 64]),
                (3, [5 * 64, 5 * 64]),
                (4, [5 * 64 + 32, 5 * 64 + 32]),
                (6, [6 * 64 + 32, 6 * 64 + 32]),
            ] {
                let block = chip * 7 + local;
                assert_eq!(layout.chip(block), Some(chip));
                assert_eq!(starts(&layout, block), Some(places.into()));
            }
        }
        layout.packed = None;
        assert_eq!(starts(&layout, 2), Some(vec![6 * 64 + 8, 6 * 64]));
        assert_eq!(starts(&layout, 3), None);
    }

    /// A block of a chip's run is copied on that chip alone, with its own bytes; a block every chip
    /// holds takes host bytes for each. Blocks past the last chip or page are refused.
    #[test]
    fn copies_a_block_on_the_chips_that_hold_it() -> Result<(), Error> {
        let device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let layers = [8, 16]
            .map(|page| Tensor::<device::Dram>::empty(&device, vec![3, page], Dtype::U8).unwrap());
        let layers = [(&layers[0], 8), (&layers[1], 16)];
        let copied = |pages: &Pages, block| -> Result<Vec<_>, Error> {
            Ok((pages.pieces(block)?.into_iter().zip(layers))
                .map(|(piece, (layer, _))| {
                    let start = piece.buffer.addr() - layer.buffer().addr();
                    (piece.chips, start, piece.buffer.size(), piece.row)
                })
                .collect())
        };
        let own = Pages::new(&layers, Some(3))?;
        assert_eq!(own.size(), 24);
        for (block, chip, page) in [(0, 0, 0), (5, 1, 2), (10, 3, 1)] {
            let chip = Chips::from(chip);
            let expected = vec![(chip, 8 * page, 8, 0..8), (chip, 16 * page, 16, 8..24)];
            assert_eq!(copied(&own, block)?, expected);
        }
        let shared = Pages::new(&layers, None)?;
        assert_eq!(shared.size(), 4 * 24);
        let every = Chips::from(..);
        let expected = vec![(every, 16, 8, 0..32), (every, 32, 16, 32..96)];
        assert_eq!(copied(&shared, 2)?, expected);
        assert!(own.pieces(12).is_err() && shared.pieces(3).is_err());
        for (layers, run) in [
            (&layers[..0], None),
            (&layers, Some(0)),
            (&layers, Some(4)),
            (&[(layers[0].0, 0)], None),
            (&[(layers[0].0, 12)], None),
        ] {
            assert!(Pages::new(layers, run).is_err());
        }
        Ok(())
    }

    /// A batch into I32 tensors notes the range of their new values, and one into blocks of their
    /// memory forgets it, so no later call trusts the range of values it replaced.
    #[tokio::test]
    async fn notes_the_range_of_the_values_it_fills() -> Result<(), Error> {
        let mut device = device();
        let ids = Tensor::<device::Dram>::empty(&device, vec![2], Dtype::I32)?;
        let bytes = |values: [i32; 2]| -> HostBuffer {
            HostBuffer::from_vec(values.map(i32::to_le_bytes).concat())
        };
        let (small, large) = (bytes([1, 2]), bytes([3, 99]));
        let pages = Pages::new(&[(&ids, 8)], None)?;
        for (host, whole, outside) in [
            (&small, true, None),
            (&large, true, Some(99)),
            (&small, true, None),
            (&large, false, Some(99)),
            (&small, false, None),
        ] {
            let mut pieces = match whole {
                true => vec![Piece::whole(&ids)],
                false => pages.pieces(0)?,
            };
            fill(&mut device, [(host.into(), &mut pieces[0])])?.await?;
            assert_eq!(ids.outside(&mut device, 10)?, outside);
        }
        Ok(())
    }
}
