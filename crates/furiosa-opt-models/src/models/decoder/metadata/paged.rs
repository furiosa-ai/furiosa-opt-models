//! Paged-attention decoders (1-chip dense/adapted and 2-chip tensor-parallel): limits, host array
//! packing, device buffer binding, and batch submission.
//!
//! - [`Packing`] lays rows that each attend alone out as work items, and [`Plan`] the prompt
//!   chunks after them; [`Bind`] and [`Masks::bind`] take the arrays in the same order.
//! - A row of more than four query groups a KV head is its group tiles, each an item row over the
//!   row's history: tile `t` of row `r` is item row `r T + t` of `T` tiles a row.
//! - An item row of at most [`SHORT`] keys may be packed: an adaptive batch packs them all when
//!   that takes fewer waves in all than the wide domain alone would, and none otherwise; a fixed
//!   one packs them all. Each domain keeps its rows in row order and lays them out alone.
//! - The arrays are the batch's row count, then the packed domain's, the wide domain's and the
//!   slots' of records that take them.

use super::{Batch, Metadata, kept_range, merge_runs, paged_table};
use crate::Error;
use crate::models::arrays::{Array, Arrays};
use crate::models::decoder::adapters::{Adapter, SLOTS};
use crate::models::decoder::{AdapterLimits, Cache, Limits, Sequence, cache};
use crate::models::submit;
use crate::rotary::{PairFrequencies, turns};
use crate::tensor::{Tensor, alias};
pub(crate) use chunks::Masks;
use chunks::Plan;
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::paged::slots::{Run, Slot};
use furiosa_opt_kernels::models::decoder::paged::wide::Decodes;
use furiosa_opt_kernels::models::decoder::paged::{GroupTile, Items, Tiled, WideTime64};
use furiosa_opt_kernels::models::decoder::{self, Config, FIELDS, Head, KvHeads, RANK};
use furiosa_opt_kernels::modules::attention::key_value;
use furiosa_opt_kernels::modules::language::Selected;
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_kernels::tensor::cache::{Block, Blocks};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::marker::PhantomData;
use std::{iter, slice};

mod chunks;
mod packed;
mod slots;
mod wide;

/// Bytes between two rows of the blocked hidden state, which interleaves 16 features of each row.
const ROW_BYTES: usize = 16 * size_of::<bf16>();

/// Block IDs a work item reads in one run: an item row's table is padded to whole runs.
const RUN: usize = 16;

/// One 1-chip paged batch's arguments: its input, and its state of layers' slots `L` and outputs `O`.
type Args<'i, 'a, 's, 'b, const C: Config, L, O> = (
    &'i mut decoder::Input<&'a decoder::Operands<C>>,
    decoder::State<'s, C, decoder::Stack<'b, L>, O>,
);

/// What each layer's projections of dimensions `C` run with in a batch of adapters.
type Held<'t, const C: Config> = decoder::Adapted<'t, C, SLOTS>;

/// Limits of a 1-chip paged decoder over dimensions `C`, `LAYERS` layers, and `ADAPTERS` adapter
/// slots.
pub(crate) fn limits<const C: Config, const LAYERS: usize, const ADAPTERS: usize>(
    batch_invariant: bool,
) -> Limits {
    const { assert!(GroupTile::<decoder::Groups<C>>::TILES == 1) };
    Limits {
        window: decoder::Positions::<C>::SIZE,
        rows: match batch_invariant {
            true => decoder::rows::<decoder::Windows<C>>(),
            false => decoder::Capacity::SIZE,
        },
        prompt_slots: (!batch_invariant).then_some(decoder::Sequences::SIZE),
        waves: Some(decoder::Waves::<C>::SIZE),
        cache: vec![cache::Spec::paged(
            (0..LAYERS).collect(),
            Blocks::<KvHeads, Head>::BLOCK_BYTES,
            cache::Window::Full,
        )],
        adapters: (ADAPTERS > 0).then_some(AdapterLimits {
            slots: ADAPTERS,
            rank: RANK,
        }),
    }
}

/// Packs one validated, conflict-free part into one 1-chip paged batch over dimensions `C`.
pub(crate) fn pack<const C: Config>(
    part: &[Sequence],
    input: usize,
    returned: usize,
    batch_invariant: bool,
) -> Result<Vec<(Vec<Array>, Batch)>, Error> {
    let mut in_cursor = input;
    let mut in_start = Vec::with_capacity(part.len());
    let mut adapters = Vec::new();
    for seq in part {
        in_start.push(in_cursor);
        in_cursor += seq.len.get();
        if let Some(adapter) = &seq.adapter
            && !adapters.contains(adapter)
        {
            adapters.push(adapter.clone());
        }
    }
    // One-row sequences take the batch's rows from row 0, then the others, each in request order.
    let mut order: Vec<usize> = (0..part.len()).collect();
    order.sort_by_key(|&i| part[i].len.get() != 1);

    let mut batch_start = vec![0; part.len()];
    let mut live = 0usize;
    let mut raw_runs = Vec::with_capacity(part.len());
    let mut row_slots = Vec::new();
    for &i in &order {
        let len = part[i].len.get();
        batch_start[i] = live;
        raw_runs.push((in_start[i]..in_start[i] + len, live..live + len));
        let slot =
            (part[i].adapter.as_ref()).and_then(|own| adapters.iter().position(|held| held == own));
        row_slots.extend(iter::repeat_n(slot, len));
        live += len;
    }

    let selected: Vec<i32> = (0..part.len())
        .flat_map(|i| {
            let base = batch_start[i];
            kept_range(&part[i].keep, part[i].len.get())
                .map(move |r| ((base + r) * ROW_BYTES) as i32)
        })
        .collect();
    let kept_count = selected.len();

    let capacity = decoder::Capacity::SIZE;
    let mut arrays = vec![(vec![0; capacity], capacity), (vec![live as i32], 1)];
    arrays.extend(pack_operands::<
        decoder::Capacity,
        decoder::Reach,
        decoder::Sequences,
        KvHeads,
        decoder::Groups<C>,
        Head,
        decoder::Waves<C>,
        decoder::Windows<C>,
    >(
        (part, &order, &batch_start), selected, batch_invariant
    )?);
    if !adapters.is_empty() {
        arrays.push(Adapter::selection::<decoder::Capacity>(&row_slots));
    }

    let kept = (0..kept_count).map(|at| (at, returned + at)).collect();
    let batch = Batch {
        arrays: arrays.len(),
        rows: merge_runs(raw_runs),
        kept,
        adapters,
    };
    Ok(vec![(arrays, batch)])
}

/// Runs a 1-chip paged decoder without adapters over every batch of `metadata`.
pub(crate) fn forward<D, T, Row, Out, const C: Config, const N: usize>(
    decoder: &D,
    masks: &Masks<decoder::Windows<C>>,
    device: &mut Device,
    ids: &HbmBuffer,
    metadata: &Metadata,
    caches: &mut [&mut Cache],
) -> Result<Tensor, Error>
where
    D: DeviceSend,
    T: Scalar,
    Row: M,
    Out: M,
    HbmTensor<T, Chip, Out>: DeviceOutput,
    [(); N]: DeviceSend,
    for<'i, 'a, 's, 'b> D:
        Module<Args<'i, 'a, 's, 'b, C, [(); N], HbmTensor<T, Chip, Out>>, Output = ()>,
{
    run::<T, Row, Out, C>(
        masks,
        device,
        ids,
        metadata,
        caches,
        |device, input, blocks, _, _| {
            start::<D, T, Out, _, C, N>(decoder, device, input, blocks, |_| ())
        },
    )
}

/// Runs a 1-chip paged decoder over every batch of `metadata`, adding LoRA updates on batches with
/// adapters.
pub(crate) fn forward_adapted<D, T, Row, Out, const C: Config, const N: usize>(
    decoder: &D,
    masks: &Masks<decoder::Windows<C>>,
    device: &mut Device,
    ids: &HbmBuffer,
    metadata: &Metadata,
    caches: &mut [&mut Cache],
) -> Result<Tensor, Error>
where
    D: DeviceSend,
    T: Scalar,
    Row: M,
    Out: M,
    HbmTensor<T, Chip, Out>: DeviceOutput,
    [(); N]: DeviceSend,
    for<'i, 'a, 's, 'b> D:
        Module<Args<'i, 'a, 's, 'b, C, [(); N], HbmTensor<T, Chip, Out>>, Output = ()>,
    for<'t> [Held<'t, C>; N]: DeviceSend,
    for<'i, 'a, 's, 'b, 't> D:
        Module<Args<'i, 'a, 's, 'b, C, [Held<'t, C>; N], HbmTensor<T, Chip, Out>>, Output = ()>,
{
    run::<T, Row, Out, C>(
        masks,
        device,
        ids,
        metadata,
        caches,
        |device, input, blocks, adapters, mut views| {
            let Some(held) = Adapter::held::<decoder::Adapter<C, N, Dram>>(adapters)? else {
                return start::<D, T, Out, _, C, N>(decoder, device, input, blocks, |_| ());
            };
            // The selection follows every other array.
            let selection = Bind::bind(&mut views)?;
            start::<D, T, Out, _, C, N>(decoder, device, input, blocks, |layer| decoder::Adapted {
                terms: held.map(|adapter| &adapter[layer]),
                selection: &selection,
            })
        },
    )
}

/// Whether itemized rows of `keys` keys fit `waves` wide waves (and packed waves) under `fixed` or
/// adaptive tiling over `WideTime64`.
pub(super) fn fits_items(keys: &[usize], waves: usize, fixed: bool) -> bool {
    if keys.is_empty() {
        return true;
    }
    if keys.len() > Decodes::SIZE {
        return false;
    }
    let tiling = if fixed {
        Tiling::Fixed
    } else {
        Tiling::Adaptive
    };
    let (packed_keys, wide_keys): (Vec<usize>, Vec<usize>) =
        keys.iter().copied().partition(|&k| k <= SHORT);
    let as_i32 = |ks: &[usize]| -> Vec<i32> { ks.iter().map(|&k| k as i32).collect() };
    let pw = packed::Packing::waves_of(&packed_keys, tiling);
    if fixed {
        return pw <= packed::Packing::capacity()
            && wide::Packing::waves_fit::<WideTime64>(&as_i32(&wide_keys), waves, tiling).1;
    }
    let (alone_w, alone_ok) = wide::Packing::waves_fit::<WideTime64>(&as_i32(keys), waves, tiling);
    let (wide_w, wide_ok) =
        wide::Packing::waves_fit::<WideTime64>(&as_i32(&wide_keys), waves, tiling);
    match pw + wide_w < alone_w {
        true => pw <= packed::Packing::capacity() && wide_ok,
        false => alone_ok,
    }
}

fn run<T: Scalar, Row: M, Out: M, const C: Config>(
    masks: &Masks<decoder::Windows<C>>,
    device: &mut Device,
    ids: &HbmBuffer,
    metadata: &Metadata,
    caches: &mut [&mut Cache],
    mut call: impl FnMut(
        &mut Device,
        &mut decoder::Input<&'_ decoder::Operands<C>>,
        &mut Blocks<KvHeads, Head>,
        &[Adapter],
        &mut dyn Iterator<Item = HbmBuffer>,
    ) -> Result<HbmTensor<T, Chip, Out>, Error>,
) -> Result<Tensor, Error> {
    let [cache] = caches else {
        unreachable!("a packed call holds the caches its limits list")
    };
    // SAFETY: the metadata of a call holds no block ID outside its cache.
    let blocks =
        cache.blocks_mut(|layers| unsafe { Blocks::<KvHeads, Head>::from_buffers(layers) })?;
    metadata.run::<T, Row>(device, ids, |device, tokens, adapters, mut views| {
        let live = Bind::bind(&mut views)?;
        let operands = bind_operands::<C>(&mut views, masks)?;
        let mut input = decoder::Input {
            tokens: alias(tokens, ..)?,
            live,
            attention: &operands,
        };
        Ok(call(device, &mut input, blocks, adapters, views)?.into_buffer())
    })
}

fn start<D, T, Out, L, const C: Config, const N: usize>(
    decoder: &D,
    device: &mut Device,
    input: &mut decoder::Input<&'_ decoder::Operands<C>>,
    blocks: &mut Blocks<KvHeads, Head>,
    slot: impl FnMut(usize) -> L,
) -> Result<HbmTensor<T, Chip, Out>, Error>
where
    D: DeviceSend,
    T: Scalar,
    Out: M,
    HbmTensor<T, Chip, Out>: DeviceOutput,
    [L; N]: DeviceSend,
    for<'i, 'a, 's, 'b> D:
        Module<Args<'i, 'a, 's, 'b, C, [L; N], HbmTensor<T, Chip, Out>>, Output = ()>,
{
    let slots: [L; N] = std::array::from_fn(slot);
    let (hidden, kept) = (DeviceOutput::alloc(device)?, DeviceOutput::alloc(device)?);
    let mut places = (((hidden, (blocks, slots)), ()), kept);
    let state: decoder::State<'_, C, _, HbmTensor<T, Chip, Out>> = &mut places;
    submit(device, decoder, (input, state), &mut ())?;
    Ok(places.1)
}

fn bind_operands<const C: Config>(
    views: &mut impl Iterator<Item = HbmBuffer>,
    masks: &Masks<decoder::Windows<C>>,
) -> Result<decoder::Operands<C>, Error> {
    Ok(key_value::Operands {
        batch: key_value::Batch {
            positions: Bind::bind(views)?,
            slot: Bind::bind(views)?,
        },
        work: masks.bind(views)?,
        selected: Selected {
            live: Bind::bind(views)?,
            rows: Bind::bind(views)?,
        },
        slots: PhantomData,
    })
}

fn pack_operands<
    Capacity: AxisName,
    Reach: AxisName,
    Sequences: AxisName,
    KvHeads: AxisName,
    G: AxisName,
    Head: AxisName,
    Waves: AxisName,
    W: AxisName,
>(
    (part, order, batch_start): (&[Sequence], &[usize], &[usize]),
    mut selected: Vec<i32>,
    batch_invariant: bool,
) -> Result<Vec<Array>, Error> {
    let [positions, slots] =
        pack_writes::<Capacity, Reach, KvHeads, Head>(part, order, batch_start)?;
    let (segments, history) = pack_items(part, order, batch_start, batch_invariant);
    let chunks =
        pack_chunks::<Sequences, KvHeads, Head, W>(part, order, batch_start, batch_invariant)?;
    let tiling = match batch_invariant {
        true => Tiling::Fixed,
        false => Tiling::Adaptive,
    };
    let items = Packing::new::<KvHeads, G, Head, Waves, Reach, WideTime64, bf16>(
        &segments, &history, tiling,
    );
    let items = (items.reads()).map(|(values, words)| (values.to_vec(), words));
    let count = selected.len() as i32;
    selected.resize(Capacity::SIZE, 0);
    Ok([(positions, Capacity::SIZE), (slots, Reach::SIZE)]
        .into_iter()
        .chain(items)
        .chain(chunks.reads()?)
        .chain([(vec![count], 1), (selected, Capacity::SIZE)])
        .collect())
}

fn pack_writes<Capacity: AxisName, Reach: AxisName, KvHeads: AxisName, Head: AxisName>(
    part: &[Sequence],
    order: &[usize],
    batch_start: &[usize],
) -> Result<[Vec<i32>; 2], Error> {
    let live: usize = part.iter().map(|s| s.len.get()).sum();
    if live > Capacity::SIZE {
        return Err(Error::invalid("live rows exceed the compiled envelope"));
    }
    let stride = Blocks::<KvHeads, Head>::ROW_BYTES;
    let mut positions: Vec<i32> = (0..Capacity::SIZE as i32).collect();
    let mut slots = vec![0; Reach::SIZE];
    for &i in order {
        let blocks = paged_table(&part[i], 0);
        for (row, position) in
            (batch_start[i]..batch_start[i] + part[i].len.get()).zip(part[i].past..)
        {
            let block = blocks[position / Block::SIZE] as usize;
            positions[row] = position as i32;
            slots[row] = ((block * Block::SIZE + position % Block::SIZE) * stride) as i32;
        }
    }
    Ok([positions, slots])
}

fn pack_items(
    part: &[Sequence],
    order: &[usize],
    batch_start: &[usize],
    batch_invariant: bool,
) -> (Vec<[i32; FIELDS]>, Vec<i32>) {
    let (mut segments, mut history) = (Vec::new(), Vec::new());
    for &i in order {
        let len = part[i].len.get();
        if !(len == 1 || batch_invariant) {
            continue;
        }
        let blocks = paged_table(&part[i], 0);
        let start = history.len();
        for (row, position) in (batch_start[i]..batch_start[i] + len).zip(part[i].past..) {
            segments.push([
                row as i32,
                1,
                position as i32,
                start as i32,
                (position + 1).div_ceil(Block::SIZE) as i32,
            ]);
        }
        history.extend(blocks.iter().map(|&id| id as i32));
        let last = history[history.len() - 1];
        history.resize(start + blocks.len().next_multiple_of(RUN), last);
    }
    (segments, history)
}

fn pack_chunks<Sequences: AxisName, KvHeads: AxisName, Head: AxisName, W: AxisName>(
    part: &[Sequence],
    order: &[usize],
    batch_start: &[usize],
    batch_invariant: bool,
) -> Result<Plan<W>, Error> {
    let stride = Blocks::<KvHeads, Head>::BLOCK_BYTES;
    let mut plan = Plan::new::<Sequences>();
    let (tile, entries) = (
        plan.lanes.len() / Sequences::SIZE,
        plan.tables.len() / Sequences::SIZE,
    );
    for &i in order {
        let len = part[i].len.get();
        if len == 1 || batch_invariant {
            continue;
        }
        let blocks = paged_table(&part[i], 0);
        let at = plan.count;
        if at == Sequences::SIZE {
            return Err(Error::Unsupported {
                name: "sequences".into(),
                reason: "call has more prompt requests than compiled".into(),
            });
        }
        if blocks.len() > entries {
            return Err(Error::invalid(
                "a prompt request's blocks exceed a chunk's table",
            ));
        }
        plan.q[at] = len as i32;
        plan.h[at] = part[i].past as i32;
        plan.start[at] = batch_start[i] as i32;
        plan.lanes[at * tile..(at + 1) * tile].fill(part[i].past as i32);
        for (entry, &id) in (plan.tables[at * entries..].iter_mut()).zip(blocks) {
            *entry = (id as usize * stride) as i32;
        }
        plan.count += 1;
    }
    Ok(plan)
}

/// Two-chip tensor-parallel paged decoder (Mistral-NeMo): each batch runs either one causal prompt
/// chunk or rows attending alone over their history.
pub(crate) mod tp2 {
    use super::*;
    use furiosa_opt_kernels::models::decoder::Input;
    use furiosa_opt_kernels::models::decoder::mistral::nemo::{
        AttnBlocks, AttnPages, AttnWindows, Chips, DEPTH, LocalKvHeads, MaxRows, Operands, THETA,
        Tokens, Wide,
    };
    use furiosa_opt_kernels::models::decoder::mistral::{Groups, Head};
    use furiosa_opt_kernels::models::decoder::paged::{ReachRows, Waves, WideTime128};
    use std::ops::Range;

    /// Positions a prompt chunk reaches at most.
    pub(super) const REACH: usize = AttnWindows::SIZE * 512;

    /// Positions a row that attends alone reaches at most: a wave holds one row of as many keys.
    pub(super) const WINDOW: usize = 32768;

    pub(crate) fn limits(_: bool) -> Limits {
        Limits {
            window: WINDOW,
            rows: MaxRows::SIZE,
            prompt_slots: None,
            waves: None,
            cache: vec![cache::Spec::paged(
                (0..DEPTH).collect(),
                AttnBlocks::BLOCK_BYTES,
                cache::Window::Full,
            )],
            adapters: None,
        }
    }

    pub(crate) fn pack(
        part: &[Sequence],
        input: usize,
        returned: usize,
        batch_invariant: bool,
    ) -> Result<Vec<(Vec<Array>, Batch)>, Error> {
        let tiling = match batch_invariant {
            true => Tiling::Fixed,
            false => Tiling::Adaptive,
        };
        let mut in_cursor = input;
        let mut kept_cursor = returned;
        let mut seq_in = Vec::with_capacity(part.len());
        let mut seq_kept = Vec::with_capacity(part.len());
        for seq in part {
            seq_in.push(in_cursor);
            seq_kept.push(kept_cursor);
            in_cursor += seq.len.get();
            kept_cursor += kept_range(&seq.keep, seq.len.get()).len();
        }
        let (chunks, alone) = plan_runs(part.iter().map(|seq| (seq.len.get(), seq.past)), tiling);
        let mut out = Vec::with_capacity(chunks.len() + alone.len());
        for at in chunks {
            let runs = [(at, 0..part[at].len.get())];
            out.push(stage(part, &seq_in, &seq_kept, &runs, Some(at), tiling));
        }
        for runs in alone {
            out.push(stage(part, &seq_in, &seq_kept, &runs, None, tiling));
        }
        Ok(out)
    }

    pub(crate) fn forward<K>(
        kernel: &K,
        device: &mut Device,
        ids: &HbmBuffer,
        metadata: &Metadata,
        caches: &mut [&mut Cache],
    ) -> Result<Tensor, Error>
    where
        K: DeviceSend,
        for<'i, 'c> K:
            Module<(&'i Input<Operands, MaxRows, Chips>, &'c mut AttnBlocks), Output = Tokens>,
    {
        let [cache] = caches else {
            unreachable!("a packed call holds the caches its limits list")
        };
        // SAFETY: the metadata of a call holds no block ID outside its cache.
        let blocks = cache.blocks_mut(|layers| unsafe { AttnBlocks::from_buffers(layers) })?;
        metadata.run::<i32, m![1]>(device, ids, |device, tokens, _, mut views| {
            let views = &mut views;
            let input = Input {
                tokens: alias(tokens, ..)?,
                live: Bind::bind(views)?,
                attention: Operands {
                    selected: (Bind::bind(views)?, Bind::bind(views)?),
                    rotation: (Bind::bind(views)?, Bind::bind(views)?),
                    slots: Bind::bind(views)?,
                    pages: AttnPages {
                        rows: Bind::bind(views)?,
                        history: Bind::bind(views)?,
                        blocks: Bind::bind(views)?,
                        positions: Bind::bind(views)?,
                    },
                    items: Bind::bind(views)?,
                },
            };
            let mut chosen: Tokens = DeviceOutput::alloc(device)?;
            submit(device, kernel, (&input, &mut *blocks), &mut chosen)?;
            Ok(chosen.into_buffer())
        })
    }

    /// Rows of at most `keys` keys that a batch's 64 wide waves hold.
    pub(super) fn most(keys: usize) -> usize {
        Wide::SIZE * REACH / keys.next_power_of_two().max(REACH)
    }

    /// Splits requests `(len, cached)` into chunk indices and alone-row groups.
    pub(super) fn plan_runs(
        requests: impl IntoIterator<Item = (usize, usize)>,
        tiling: Tiling,
    ) -> (Vec<usize>, Vec<Vec<(usize, Range<usize>)>>) {
        let (mut chunks, mut alone) = (Vec::new(), Vec::new());
        let (mut group, mut rows, mut longest) = (Vec::new(), 0, 0);
        for (at, (len, cached)) in requests.into_iter().enumerate() {
            if len > 1 && cached + len <= REACH && tiling == Tiling::Adaptive {
                chunks.push(at);
                continue;
            }
            let mut start = 0;
            while start < len {
                longest = longest.max(cached + len);
                let room = most(longest).saturating_sub(rows);
                if room == 0 {
                    alone.push(std::mem::take(&mut group));
                    (rows, longest) = (0, 0);
                    continue;
                }
                let end = len.min(start + room);
                group.push((at, start..end));
                rows += end - start;
                start = end;
            }
        }
        if !group.is_empty() {
            alone.push(group);
        }
        (chunks, alone)
    }

    pub(super) fn items<'a>(
        rows: impl IntoIterator<Item = (usize, &'a [u32])>,
        tiling: Tiling,
    ) -> Packing {
        let (mut segments, mut ids) = (Vec::new(), Vec::<i32>::new());
        for (row, (cached, blocks)) in rows.into_iter().enumerate() {
            let blocks = &blocks[..(cached + 1).div_ceil(Block::SIZE)];
            segments.push([row, 1, cached, ids.len(), blocks.len()].map(|field| field as i32));
            ids.extend(blocks.iter().map(|&id| id as i32));
            ids.resize(ids.len().next_multiple_of(RUN), 0);
        }
        Packing::new::<LocalKvHeads, Groups, Head, Waves<64>, ReachRows<Wide>, WideTime128, f8e4m3>(
            &segments, &ids, tiling,
        )
    }

    fn stage(
        part: &[Sequence],
        seq_in: &[usize],
        seq_kept: &[usize],
        runs: &[(usize, Range<usize>)],
        chunk: Option<usize>,
        tiling: Tiling,
    ) -> (Vec<Array>, Batch) {
        let each = || {
            (runs.iter()).flat_map(|(at, range)| {
                let seq = &part[*at];
                let blocks = paged_table(seq, 0);
                range.clone().map(move |row| (*at, seq, blocks, row))
            })
        };
        let slots = each().map(|(_, seq, blocks, row)| {
            let position = seq.past + row;
            let block = blocks[position / Block::SIZE] as usize;
            (block * AttnBlocks::BLOCK_BYTES + position % Block::SIZE * AttnBlocks::ROW_BYTES)
                as i32
        });
        let pairs = PairFrequencies::<Head>::rounded(THETA);
        let (low, high): (Vec<_>, Vec<_>) = each()
            .map(|(_, seq, _, row)| <(_, _)>::from(turns(pairs.pairs(), seq.past + row)))
            .unzip();
        let kept_pairs: Vec<(usize, usize)> = (each().enumerate())
            .filter_map(|(launch_row, (at, seq, _, row))| {
                let kr = kept_range(&seq.keep, seq.len.get());
                kr.contains(&row)
                    .then_some((launch_row, seq_kept[at] + row - kr.start))
            })
            .collect();
        // A batch reads one valid work item even when its rows are a chunk.
        let packed_items = match chunk {
            Some(_) => items([(0, &[0][..])], tiling),
            None => items(
                each().map(|(_, seq, blocks, row)| (seq.past + row, blocks)),
                tiling,
            ),
        };
        let blocks = (chunk.iter())
            .flat_map(|&at| paged_table(&part[at], 0))
            .map(|&id| (id as usize * AttnBlocks::BLOCK_BYTES) as i32);
        let (causal, history) = chunk.map_or((0, 0), |at| (part[at].len.get(), part[at].past));
        let turns_words = MaxRows::SIZE * Head::SIZE / 2;
        let mut picked: Vec<_> = kept_pairs.iter().map(|&(at, _)| at as i32).collect();
        picked.resize(MaxRows::SIZE, 0);
        let arrays: Vec<Array> = [
            (vec![0; MaxRows::SIZE], MaxRows::SIZE),
            (vec![each().count() as i32], 1),
            (vec![kept_pairs.len() as i32], 1),
            (picked, MaxRows::SIZE),
            (
                bytemuck::pod_collect_to_vec(&bf16::to_buf(&low.concat())),
                turns_words,
            ),
            (
                bytemuck::pod_collect_to_vec(&bf16::to_buf(&high.concat())),
                turns_words,
            ),
            (slots.collect(), MaxRows::SIZE),
            (vec![causal as i32], 1),
            (vec![history as i32], 1),
            (blocks.collect(), REACH / Block::SIZE),
            ((0..REACH as i32).collect(), REACH),
        ]
        .into_iter()
        .chain((packed_items.reads()).map(|(values, capacity)| (values.to_vec(), capacity)))
        .collect();

        let mut cursor = 0usize;
        let rows = merge_runs(runs.iter().map(|(at, range)| {
            let start = cursor;
            cursor += range.len();
            (
                seq_in[*at] + range.start..seq_in[*at] + range.end,
                start..cursor,
            )
        }));
        let kept = kept_pairs
            .iter()
            .enumerate()
            .map(|(out, &(_, index))| (out, index))
            .collect();
        let batch = Batch {
            arrays: arrays.len(),
            rows,
            kept,
            adapters: Vec::new(),
        };
        (arrays, batch)
    }
}

/// The words of a segment, a row that attends alone: its row, its own keys, its cached ones and
/// where its block IDs start; the count of its blocks follows.
const START: usize = 0;
const LEN: usize = 1;
const CACHED: usize = 2;
const TABLE: usize = 3;

/// The longest history a packed row has.
const SHORT: usize = 256;
const _: () = assert!(SHORT <= packed::COLUMN, "a short row exceeds a column");

/// How a call's host tiles each row's history into items.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Tiling {
    /// The domains and item widths that take the fewest waves for the call's rows: a row's sums
    /// then depend on the rows beside it.
    #[default]
    Adaptive,
    /// Each row by its own history alone, every call the same way: a row's bits then do not
    /// change with the rows that share its calls.
    Fixed,
}

/// A carrier of arrays that a launch reads.
pub(super) trait Bind: Sized {
    /// The carrier of the next of `views`, one for each of its arrays in the order they are packed.
    fn bind(views: &mut impl Iterator<Item = HbmBuffer>) -> Result<Self, Error>;
}

impl<D: Scalar, Chips: M, E: M> Bind for HbmTensor<D, Chips, E> {
    fn bind(views: &mut impl Iterator<Item = HbmBuffer>) -> Result<Self, Error> {
        Ok(alias(&Arrays::next(views)?, ..)?)
    }
}

impl Bind for () {
    fn bind(_: &mut impl Iterator<Item = HbmBuffer>) -> Result<Self, Error> {
        Ok(())
    }
}

impl<KvHeads, G, Head, Waves, Chips, Time, S> Bind
    for Items<KvHeads, G, Head, Waves, Chips, Time, S>
where
    KvHeads: AxisName,
    G: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Chips: M + 'static,
    Time: AxisName,
    S: Bind,
{
    fn bind(views: &mut impl Iterator<Item = HbmBuffer>) -> Result<Self, Error> {
        Ok(Self {
            rows: Bind::bind(views)?,
            packed: Bind::bind(views)?,
            wide: Bind::bind(views)?,
            slots: Bind::bind(views)?,
            groups: PhantomData,
        })
    }
}

/// Cache records by whether the rows of a launch over them may take slots.
pub(super) trait Slotted: MaterializableScalar {
    /// Whether rows that see `keys` keys each take slots, within `Waves` waves.
    fn holds<KvHeads: AxisName, Waves: AxisName>(keys: &[i32]) -> bool;

    /// The slots of the rows `segments`, whose block IDs are among `ids`; `None` where no launch
    /// reads any.
    fn pack<KvHeads: AxisName, G: AxisName, Head: AxisName, Waves: AxisName, Reach: AxisName>(
        segments: &[&[i32; FIELDS]],
        ids: &[i32],
    ) -> Option<slots::Packing>;
}

impl Slotted for bf16 {
    fn holds<KvHeads: AxisName, Waves: AxisName>(_: &[i32]) -> bool {
        false
    }

    fn pack<KvHeads: AxisName, G: AxisName, Head: AxisName, Waves: AxisName, Reach: AxisName>(
        _: &[&[i32; FIELDS]],
        _: &[i32],
    ) -> Option<slots::Packing> {
        None
    }
}

impl Slotted for f8e4m3 {
    fn holds<KvHeads: AxisName, Waves: AxisName>(keys: &[i32]) -> bool {
        slots::Packing::holds::<Run<KvHeads, Self>, Slot<KvHeads, Self>, Waves>(keys)
    }

    fn pack<KvHeads: AxisName, G: AxisName, Head: AxisName, Waves: AxisName, Reach: AxisName>(
        segments: &[&[i32; FIELDS]],
        ids: &[i32],
    ) -> Option<slots::Packing> {
        Some(slots::Packing::new::<
            KvHeads,
            G,
            Head,
            Waves,
            Reach,
            Self,
            Run<KvHeads, Self>,
            Slot<KvHeads, Self>,
        >(segments, ids))
    }
}

/// A launch's items as the arrays the domains' bodies read, at the compiled capacities.
pub(super) struct Packing {
    rows: i32,
    packed: packed::Packing,
    wide: wide::Packing,
    slots: Option<slots::Packing>,
}

impl Packing {
    /// The items of the rows `segments`, block IDs `ids` padded to whole runs, over records `D`,
    /// tiled as `tiling` says in `Waves` wide waves of `Time` slots; `Reach` holds the rows, then
    /// the sinks.
    pub(super) fn new<KvHeads, G, Head, Waves, Reach, Time, D>(
        segments: &[[i32; FIELDS]],
        ids: &[i32],
        tiling: Tiling,
    ) -> Self
    where
        KvHeads: AxisName,
        G: AxisName,
        Head: AxisName,
        Waves: AxisName,
        Reach: AxisName,
        Time: AxisName,
        D: Slotted,
    {
        let tiles = GroupTile::<G>::TILES;
        let tiled: Vec<[i32; FIELDS]> = segments
            .iter()
            .flat_map(|row| {
                (0..tiles).map(move |tile| {
                    let mut row = *row;
                    row[START] = row[START] * tiles as i32 + tile as i32;
                    row
                })
            })
            .collect();
        assert!(
            tiled.len() <= Decodes::SIZE,
            "decode rows exceed the envelope"
        );
        let keys: Vec<i32> = tiled.iter().map(|row| row[LEN] + row[CACHED]).collect();
        let slotted = tiling == Tiling::Adaptive && D::holds::<KvHeads, Waves>(&keys);
        let (packed, wide, slots): (Vec<_>, Vec<_>, Vec<_>) = if slotted {
            (Vec::new(), Vec::new(), tiled.iter().collect())
        } else {
            let keys = |row: &[i32; FIELDS]| usize::try_from(row[LEN] + row[CACHED]);
            let (packed, wide): (Vec<_>, Vec<_>) = tiled
                .iter()
                .partition(|row| keys(row).is_ok_and(|keys| keys <= SHORT));
            let packs = tiling == Tiling::Fixed || {
                let alone = wide::Packing::waves::<Waves, Time>(&tiled.iter().collect::<Vec<_>>());
                packed::Packing::waves(&packed) + wide::Packing::waves::<Waves, Time>(&wide) < alone
            };
            match packs {
                true => (packed, wide, Vec::new()),
                false => (Vec::new(), tiled.iter().collect(), Vec::new()),
            }
        };
        Self {
            rows: i32::try_from(segments.len()).expect("the decode rows fit i32"),
            packed: packed::Packing::new::<KvHeads, GroupTile<G>, Head, Tiled<Reach, G>, D>(
                &packed, ids, tiling,
            ),
            wide: wide::Packing::new::<KvHeads, GroupTile<G>, Head, Waves, Tiled<Reach, G>, D, Time>(
                &wide, ids, tiling,
            ),
            slots: D::pack::<KvHeads, GroupTile<G>, Head, Waves, Tiled<Reach, G>>(&slots, ids),
        }
    }

    /// Each array in [`Items`] order: the leading words the launch uses, and all its words.
    pub(super) fn reads(&self) -> impl Iterator<Item = (&[i32], usize)> {
        iter::once((slice::from_ref(&self.rows), 1))
            .chain(self.packed.reads())
            .chain(self.wide.reads())
            .chain(self.slots.iter().flat_map(|slots| slots.reads()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_kernels::models::decoder::mistral::{self, nemo};
    use furiosa_opt_kernels::models::decoder::paged::{
        ItemsShape, ReachRows, Waves, WideTime64, WideTime128,
    };
    use furiosa_opt_kernels::models::decoder::qwen3::{QWEN3_0_6B, QWEN3_4B, QWEN3_8B};
    use furiosa_opt_kernels::models::decoder::{self, Config};
    use furiosa_opt_kernels::tensor::live::Rows;

    axes![
        KvHeads = 8,
        FourHeads = 4,
        Groups = 4,
        Pairs = 2,
        Single = 1,
        Eights = 8,
        Sixteens = 16,
        Head = 128,
        Windows = 80
    ];

    /// Wide waves of most launches, and of one whose 64 rows may each attend the whole history:
    /// three wide items of one wave a row.
    const WAVES: usize = 128;
    const HISTORY_WAVES: usize = 192;

    /// The segments of rows of `lengths` keys, row `r`'s block `b` of ID `block(r, b)`, and their
    /// block IDs, each row's padded to whole runs with its last.
    fn segments(
        lengths: &[usize],
        block: impl Fn(usize, usize) -> usize,
    ) -> (Vec<[i32; FIELDS]>, Vec<i32>) {
        let (mut segments, mut ids) = (Vec::new(), Vec::new());
        for (row, &length) in lengths.iter().enumerate() {
            let used = length.div_ceil(Block::SIZE);
            segments.push([row, 1, length - 1, ids.len(), used].map(|field| field as i32));
            ids.extend((0..used.next_multiple_of(16)).map(|b| block(row, b.min(used - 1)) as i32));
        }
        (segments, ids)
    }

    /// The waves a launch of rows of `lengths` keys, `G` query groups a KV head, tiled as `tiling`,
    /// gives each domain, `WAVES` wide waves at most, packed then wide.
    fn waves<G: AxisName, const WAVES: usize>(lengths: &[usize], tiling: Tiling) -> [i32; 2] {
        let (segments, ids) = segments(lengths, |_, _| 1);
        let packing = Packing::new::<KvHeads, G, Head, Waves<WAVES>, Rows<1280>, WideTime64, bf16>(
            &segments, &ids, tiling,
        );
        let leading = |at: usize| packing.reads().nth(at).map_or(0, |(read, _)| read[0]);
        [leading(1), leading(1 + packed::ARRAYS)]
    }

    /// A short row is packed only when that takes fewer waves in all than every row wide would;
    /// a row past the packed bound never is.
    #[test]
    fn packs_short_rows_only_when_it_saves_waves() {
        let domains = |lengths: &[usize]| {
            waves::<Groups, WAVES>(lengths, Tiling::Adaptive).map(|waves| waves > 0)
        };
        assert_eq!(domains(&[25]), [false, true]);
        assert_eq!(domains(&[25; 8]), [false, true]);
        assert_eq!(domains(&[25; 16]), [false, true]);
        assert_eq!(domains(&[25; 64]), [true, false]);
        assert_eq!(domains(&[25; 1024]), [true, false]);
        assert_eq!(domains(&[256; 64]), [true, false]);
        assert_eq!(domains(&[512; 64]), [false, true]);
        assert_eq!(domains(&[16384]), [false, true]);
        let mixed = [vec![25; 512], vec![4096; 32]].concat();
        assert_eq!(domains(&mixed), [true, true]);
    }

    /// Within [`HISTORY_WAVES`], 64 rows of the whole 40,960-key history take every wide wave, as
    /// fewer or shorter rows take fewer.
    #[test]
    fn holds_64_rows_of_the_whole_history_in_192_waves() {
        let adaptive =
            |lengths: &[usize]| waves::<Groups, HISTORY_WAVES>(lengths, Tiling::Adaptive);
        assert_eq!(adaptive(&[LONG; 64]), [0, 192]);
        assert_eq!(adaptive(&[LONG; 63]), [0, 189]);
        for rows in 1..=64 {
            let [_, wide] = adaptive(&vec![LONG; rows]);
            assert!(wide as usize <= 3 * rows, "{rows} rows take {wide} waves");
        }
        let mixed: Vec<usize> = (0..64).map(|row| [LONG, 1, 16385, 25][row % 4]).collect();
        assert!(adaptive(&mixed)[1] < 192);
    }

    /// 77 rows of the whole history take items of eight columns, 193 waves past
    /// [`HISTORY_WAVES`], so their packing is refused; 76 take 190.
    #[test]
    #[should_panic(expected = "items exceed the envelope")]
    fn refuses_77_rows_of_the_whole_history() {
        assert_eq!(
            waves::<Groups, HISTORY_WAVES>(&[LONG; 76], Tiling::Adaptive),
            [0, 190]
        );
        waves::<Groups, HISTORY_WAVES>(&[LONG; 77], Tiling::Adaptive);
    }

    /// The capacity [`ItemsShape::waves`] names holds a launch of odd waves: one row of a wave's
    /// 16,384 keys fills one, and a launch uses its waves rounded up to a pair.
    #[test]
    fn holds_a_launch_of_odd_waves() {
        const KEYS: usize = 16384;
        const CAPACITY: usize = ItemsShape::waves::<Pairs>(1, KEYS);
        assert_eq!(waves::<Pairs, CAPACITY>(&[KEYS], Tiling::Adaptive), [0, 1]);
    }

    /// A call of a model's rows, each attending its whole compiled context, plans within the waves
    /// the model's launch is compiled for, under either tiling.
    #[test]
    fn plans_every_row_over_the_whole_context() {
        fn plans<const C: Config>() {
            let rows = decoder::rows::<decoder::Windows<C>>();
            let (segments, ids) = segments(&vec![decoder::Positions::<C>::SIZE; rows], |_, _| 1);
            for tiling in [Tiling::Adaptive, Tiling::Fixed] {
                Packing::new::<
                    decoder::KvHeads,
                    decoder::Groups<C>,
                    decoder::Head,
                    decoder::Waves<C>,
                    decoder::Reach,
                    WideTime64,
                    bf16,
                >(&segments, &ids, tiling);
            }
        }
        plans::<QWEN3_0_6B>();
        plans::<QWEN3_4B>();
        plans::<QWEN3_8B>();
    }

    /// FNV-1a over each array's length and capacity, then its words.
    pub(super) fn digest<'a>(reads: impl IntoIterator<Item = (&'a [i32], usize)>) -> u64 {
        let words = reads.into_iter().flat_map(|(values, words)| {
            [values.len() as u64, words as u64]
                .into_iter()
                .chain(values.iter().map(|&value| u64::from(value as u32)))
        });
        words.fold(0xcbf2_9ce4_8422_2325, |hash, word| {
            (hash ^ word).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// The compiled kernels read these words: every array of launches of one to 1,024 rows, short
    /// and long, alike and mixed, under either tiling, for each form of heads, groups, waves and
    /// records a model compiles.
    #[test]
    fn packs_the_words_the_kernels_read() {
        fn packs<KvHeads, G, Head, Waves, Reach, Time, D>(most: usize) -> u64
        where
            KvHeads: AxisName,
            G: AxisName,
            Head: AxisName,
            Waves: AxisName,
            Reach: AxisName,
            Time: AxisName,
            D: Slotted,
        {
            let cycle = |lengths: &[usize], rows: usize| -> Vec<usize> {
                lengths.iter().copied().cycle().take(rows).collect()
            };
            let cases = [
                vec![],
                vec![1],
                vec![LONG],
                vec![25; 8],
                vec![2048; 16],
                vec![1024; 33],
                cycle(&MIXED, 64),
                cycle(&[LONG, 1, 16385, 25], 16),
                cycle(&[25], most),
                cycle(&[25, 300, 17], most),
            ];
            let tilings = [Tiling::Adaptive, Tiling::Fixed];
            let digests = cases.iter().flat_map(|lengths| {
                let block = |row: usize, b: usize| (row * 7919 + b * 17) % 60000;
                let (segments, ids) = segments(lengths, block);
                tilings.map(|tiling| {
                    let packing = Packing::new::<KvHeads, G, Head, Waves, Reach, Time, D>(
                        &segments, &ids, tiling,
                    );
                    digest(packing.reads())
                })
            });
            let digests: Vec<_> = digests
                .flat_map(|digest| [digest as i32, (digest >> 32) as i32])
                .collect();
            digest([(&digests[..], 0)])
        }
        type Full = Waves<WAVES>;
        type History = Waves<HISTORY_WAVES>;
        type Reach = Rows<1280>;
        type NemoReach = ReachRows<nemo::Wide>;
        let digests = [
            packs::<KvHeads, Groups, Head, Full, Reach, WideTime64, bf16>(1024),
            packs::<KvHeads, Groups, Head, History, Reach, WideTime64, bf16>(1024),
            packs::<KvHeads, Pairs, Head, Full, Reach, WideTime64, bf16>(1024),
            packs::<KvHeads, Single, Head, Full, Reach, WideTime128, bf16>(1024),
            packs::<KvHeads, Eights, Head, Full, Reach, WideTime64, bf16>(512),
            packs::<FourHeads, Sixteens, Head, Full, Reach, WideTime64, bf16>(256),
            packs::<KvHeads, Pairs, Head, Full, Reach, WideTime64, f8e4m3>(256),
            packs::<
                nemo::LocalKvHeads,
                mistral::Groups,
                mistral::Head,
                Full,
                NemoReach,
                WideTime128,
                f8e4m3,
            >(256),
        ];
        let frozen = [
            0xb13a_1e5d_31c1_29ab,
            0x98b1_490f_71fe_2edc,
            0x01af_1716_25b8_b695,
            0xb5b1_3e69_438a_7326,
            0xd5e8_90a5_1b12_843f,
            0x1c0b_1676_47b4_061a,
            0xf570_1468_917c_5330,
            0xc2f2_02ed_b414_2a5a,
        ];
        assert_eq!(digests, frozen, "{digests:#x?}");
    }

    /// Keys of a row of the whole history, and histories of many lengths, 1 to 1,089 keys, block and
    /// item edges among them.
    const LONG: usize = 40960;
    const MIXED: [usize; 16] = [
        1, 17, 65, 257, 1089, 16, 255, 1024, 64, 2, 1088, 31, 512, 129, 700, 48,
    ];

    fn part_of(requests: &[(usize, usize, &[u32])]) -> (Vec<Sequence>, Vec<usize>, Vec<usize>) {
        let mut start = 0;
        let mut batch_start = Vec::with_capacity(requests.len());
        let part: Vec<Sequence> = requests
            .iter()
            .map(|&(len, past, blocks)| {
                batch_start.push(start);
                start += len;
                Sequence {
                    len: std::num::NonZeroUsize::new(len).unwrap(),
                    past,
                    cache: vec![cache::Table::Paged(blocks.to_vec())],
                    position: crate::models::decoder::Position::Sequential,
                    mask: crate::models::decoder::Mask::Causal,
                    keep: crate::models::decoder::Keep::Last,
                    adapter: None,
                }
            })
            .collect();
        let order: Vec<usize> = (0..part.len()).collect();
        (part, order, batch_start)
    }

    /// The kernel reads one-row requests as items, and a longer one as a chunk after them.
    #[test]
    fn packs_items_then_chunks() -> Result<(), Error> {
        axes![Cap = 64, Re = 128, Seqs = 2];
        const SLOT: i32 = Blocks::<KvHeads, Head>::ROW_BYTES as i32;
        const BYTES: i32 = Blocks::<KvHeads, Head>::BLOCK_BYTES as i32;

        let (part, order, batch_start) =
            part_of(&[(1, 30, &[4, 5]), (1, 5, &[9]), (20, 40, &[1, 2, 3, 4])]);
        let [positions, slots] =
            pack_writes::<Cap, Re, KvHeads, Head>(&part, &order, &batch_start)?;
        assert_eq!(positions[..4], [30, 5, 40, 41]);
        assert_eq!(positions[22], 22);
        assert_eq!(slots[..2], [(5 * 16 + 14) * SLOT, (9 * 16 + 5) * SLOT]);
        assert_eq!(slots[2], (3 * 16 + 8) * SLOT);
        let (segments, history) = pack_items(&part, &order, &batch_start, false);
        assert_eq!(segments, [[0, 1, 30, 0, 2], [1, 1, 5, 16, 1]]);
        let padded = |ids: &[i32]| {
            let mut table = ids.to_vec();
            table.resize(RUN, ids[ids.len() - 1]);
            table
        };
        assert_eq!(history, [padded(&[4, 5]), padded(&[9])].concat());
        let chunks =
            pack_chunks::<Seqs, KvHeads, Head, Windows>(&part, &order, &batch_start, false)?;
        assert_eq!(chunks.count, 1);
        assert_eq!((chunks.q[0], chunks.h[0], chunks.start[0]), (20, 40, 2));
        assert_eq!(
            chunks.tables[..5],
            [BYTES, 2 * BYTES, 3 * BYTES, 4 * BYTES, 0]
        );
        assert!(
            chunks.lanes[..chunks.lanes.len() / 2]
                .iter()
                .all(|&h| h == 40)
        );
        Ok(())
    }

    /// The kernel reads every row of a batch-invariant call as an item.
    #[test]
    fn packs_every_row_an_item_when_batch_invariant() -> Result<(), Error> {
        axes![Cap = 64, Re = 128, Seqs = 2];
        let (part, order, batch_start) = part_of(&[(1, 30, &[4, 5]), (3, 15, &[1, 2])]);
        let rows = [
            [0, 1, 30, 0, 2],
            [1, 1, 15, 16, 1],
            [2, 1, 16, 16, 2],
            [3, 1, 17, 16, 2],
        ];
        assert_eq!(pack_items(&part, &order, &batch_start, true).0, rows);
        let chunks =
            pack_chunks::<Seqs, KvHeads, Head, Windows>(&part, &order, &batch_start, true)?;
        assert_eq!(chunks.count, 0);
        let [positions, _] = pack_writes::<Cap, Re, KvHeads, Head>(&part, &order, &batch_start)?;
        assert_eq!(positions[..4], [30, 15, 16, 17]);
        Ok(())
    }

    /// A call past the batch's rows or chunks is refused with the bound's own message.
    #[test]
    fn refuses_what_a_batch_cannot_hold() {
        axes![Cap = 64, Re = 128, Seqs = 2];
        let (long, order, batch_start) = part_of(&[(65, 0, &[1, 2, 3, 4, 5])]);
        let rows = pack_writes::<Cap, Re, KvHeads, Head>(&long, &order, &batch_start).unwrap_err();
        assert!(matches!(rows, Error::InvalidInput(_)));
        assert_eq!(rows.to_string(), "live rows exceed the compiled envelope");
        let (three, order, batch_start) = part_of(&[(2, 0, &[1]), (2, 0, &[2]), (2, 0, &[3])]);
        let chunks =
            pack_chunks::<Seqs, KvHeads, Head, Windows>(&three, &order, &batch_start, false)
                .unwrap_err();
        assert!(matches!(chunks, Error::Unsupported { .. }));
        assert_eq!(
            chunks.to_string(),
            "sequences: unsupported, call has more prompt requests than compiled"
        );
    }

    /// Every TP2 row runs once, a request's rows in order, within what a batch holds.
    #[test]
    fn splits_tp2_call_into_batches() {
        let plan = |requests: &[(usize, usize)]| {
            tp2::plan_runs(requests.iter().copied(), Tiling::Adaptive)
        };
        assert_eq!(
            plan(&[(1, 9), (1, 0), (2, 0)]),
            (vec![2], vec![vec![(0, 0..1), (1, 0..1)]])
        );
        assert_eq!(
            plan(&[(300, tp2::REACH)]),
            (
                vec![],
                vec![vec![(0, 0..128)], vec![(0, 128..256)], vec![(0, 256..300)]]
            )
        );
        assert_eq!(
            plan(&[(200, tp2::REACH - 200 + 1), (1, tp2::WINDOW - 1)]),
            (
                vec![],
                vec![vec![(0, 0..128)], vec![(0, 128..200)], vec![(1, 0..1)]]
            )
        );
    }

    /// The TP2 work items of any batch fit the compiled envelope.
    #[test]
    fn holds_the_rows_of_every_tp2_batch() {
        let blocks = vec![0; tp2::WINDOW / Block::SIZE];
        for keys in [
            1,
            16,
            256,
            257,
            1536,
            tp2::REACH,
            tp2::REACH + 1,
            2 * tp2::REACH,
            tp2::WINDOW,
        ] {
            for rows in [1, 7, 64, tp2::most(keys)] {
                let rows = rows.min(tp2::most(keys));
                for tiling in [Tiling::Adaptive, Tiling::Fixed] {
                    let packing = tp2::items((0..rows).map(|_| (keys - 1, &blocks[..])), tiling);
                    let held = packing.reads().all(|(values, words)| values.len() <= words);
                    assert!(held, "{rows} rows of {keys} keys, {tiling:?}");
                }
            }
        }
    }
}
