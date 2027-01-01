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
use furiosa_opt_kernels::models::decoder::paged::{GroupTile, Items, Records, Tiled, WideTime64};
use furiosa_opt_kernels::models::decoder::{self, Config, FIELDS, Head, KvHeads, RANK, Rank};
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
        arrays.extend(Adapter::selections::<decoder::Capacity, Rank<1>>(
            &row_slots,
        ));
        arrays.extend(Adapter::selections::<decoder::Capacity, Rank<2>>(
            &row_slots,
        ));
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
    [decoder::Layer<()>; N]: DeviceSend,
    for<'i, 'a, 's, 'b> D: Module<
            Args<'i, 'a, 's, 'b, C, [decoder::Layer<()>; N], HbmTensor<T, Chip, Out>>,
            Output = (),
        >,
{
    run::<T, Row, Out, C>(
        masks,
        device,
        ids,
        metadata,
        caches,
        |device, input, blocks, _, _| {
            start::<D, T, Out, _, C, N>(decoder, device, input, blocks, |_| Default::default())
        },
    )
}

/// Runs a 1-chip paged decoder that switches to `adapted` on batches carrying LoRA adapters.
pub(crate) fn forward_adapted<D, A, T, Row, Out, const C: Config, const N: usize>(
    (decoder, adapted): (&D, &A),
    masks: &Masks<decoder::Windows<C>>,
    device: &mut Device,
    ids: &HbmBuffer,
    metadata: &Metadata,
    caches: &mut [&mut Cache],
) -> Result<Tensor, Error>
where
    D: DeviceSend,
    A: DeviceSend,
    T: Scalar,
    Row: M,
    Out: M,
    HbmTensor<T, Chip, Out>: DeviceOutput,
    [decoder::Layer<()>; N]: DeviceSend,
    for<'i, 'a, 's, 'b> D: Module<
            Args<'i, 'a, 's, 'b, C, [decoder::Layer<()>; N], HbmTensor<T, Chip, Out>>,
            Output = (),
        >,
    for<'t> [decoder::Layer<Held<'t, C>>; N]: DeviceSend,
    for<'i, 'a, 's, 'b, 't> A: Module<
            Args<'i, 'a, 's, 'b, C, [decoder::Layer<Held<'t, C>>; N], HbmTensor<T, Chip, Out>>,
            Output = (),
        >,
{
    run::<T, Row, Out, C>(
        masks,
        device,
        ids,
        metadata,
        caches,
        |device, input, blocks, adapters, mut views| {
            let Some(held) = Adapter::held::<decoder::Adapter<C, N, Dram>>(adapters)? else {
                return start::<D, T, Out, _, C, N>(decoder, device, input, blocks, |_| {
                    Default::default()
                });
            };
            let selections = (
                Adapter::selected::<decoder::Capacity, Rank<1>>(&mut views)?,
                Adapter::selected::<decoder::Capacity, Rank<2>>(&mut views)?,
            );
            let slot = |at| -> decoder::Layer<Held<'_, C>> {
                let states = decoder::adapted::<C, N, SLOTS>(held, at, &selections);
                (Default::default(), states)
            };
            start::<A, T, Out, _, C, N>(adapted, device, input, blocks, slot)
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

impl<KvHeads, G, Head, Waves, Chips, Time, D> Bind
    for Items<KvHeads, G, Head, Waves, Chips, Time, D>
where
    KvHeads: AxisName,
    G: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Chips: M + 'static,
    Time: AxisName,
    D: Records<Slots<KvHeads, Head, Waves, Chips>: Bind>,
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
pub(super) trait Slotted: Records {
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
    use crate::models::Constants;
    use crate::models::arrays::{Array, Place};
    use furiosa_opt_kernels::Module;
    use furiosa_opt_kernels::models::decoder::gqa::{Cache, Pages};
    use furiosa_opt_kernels::models::decoder::mistral::{self, nemo};
    use furiosa_opt_kernels::models::decoder::paged::{
        Heads, ItemsShape, ReachRows, Retained, SINKS, Waves, WideTime64, WideTime128, Work,
    };
    use furiosa_opt_kernels::models::decoder::qwen3::{QWEN3_0_6B, QWEN3_4B, QWEN3_8B};
    use furiosa_opt_kernels::models::decoder::{self, BlockIndex, Config, PADDING_BIAS, Strategy};
    pub(super) use furiosa_opt_kernels::models::decoder::{Reach, Sequences};
    use furiosa_opt_kernels::modules::attention::dot_product::DotProduct;
    use furiosa_opt_kernels::tensor::Chip;
    use furiosa_opt_kernels::tensor::cache::{Block, Blocks, KeyValue, Layer};
    use furiosa_opt_kernels::tensor::live::{Live, Rows};
    use furiosa_opt_kernels::tensor::scalar::{F32, Index};
    use furiosa_opt_std::runtime::{HostBufferSlice, launch};
    use std::f32::consts::FRAC_1_SQRT_2;
    use std::vec::IntoIter;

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
    pub(super) fn segments(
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

    type Layout<R, G> = m![R, KvHeads, G, Head];
    type Queries<R, G> = HbmTensor<bf16, Chip, Layout<R, G>>;
    /// A step's own keys, or its values.
    pub(super) type Fresh = HbmTensor<bf16, Chip, m![Reach, KvHeads, Head]>;
    pub(super) type Pool<H = KvHeads> = Blocks<H, Head>;
    type StepWork<G, const WAVES: usize> = Work<Sequences, KvHeads, G, Head, Waves<WAVES>, Windows>;

    /// The score multiplier of 128-wide heads, `1 / sqrt(128)`, and its FP32 bits.
    pub(super) const SCALE: f32 = FRAC_1_SQRT_2 / 8.0;
    const BITS: usize = SCALE.to_bits() as usize;
    /// Keys of each of 32 short histories, 1,088 cached and the current one, and of the long one
    /// that rows past them read.
    const KEYS: usize = 1089;
    const LONG: usize = 40960;
    /// Histories of many lengths, 1 to 1,089 keys, block and item edges among them.
    const MIXED: [usize; 16] = [
        1, 17, 65, 257, 1089, 16, 255, 1024, 64, 2, 1088, 31, 512, 129, 700, 48,
    ];
    /// What every attended row holds before a step.
    const UNWRITTEN: f32 = 7.0;

    /// Channels of a row of every (KV head, group) of `H` heads of `G` groups.
    pub(super) const fn stride<H: AxisName, G: AxisName>() -> usize {
        <m![H, G, Head]>::SIZE
    }

    pub(super) fn device() -> Device {
        furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 })
    }

    /// A step's attention: its items, then its chunks, into the rows it is given.
    #[device(chip = 1)]
    fn attend_step<G: AxisName, const WAVES: usize>(
        device: &mut Device,
        query: &Queries<Reach, G>,
        key: &Fresh,
        value: &Fresh,
        work: &StepWork<G, WAVES>,
        pool: &mut Pool,
        attended: &mut Queries<Reach, G>,
    ) {
        let attention: DotProduct<_, _> = DotProduct {
            heads: PhantomData::<(KvHeads, G, Head)>,
            scale: SCALE,
        };
        let context = work.read::<Reach>();
        let history = Retained {
            pool: Layer {
                blocks: &*pool,
                entry: 0,
            },
            key,
            value,
        };
        Module::forward(
            &attention,
            device,
            (
                query,
                &history,
                &context,
                &mut |_: &mut Device| {},
                attended,
            ),
        );
    }

    /// A sequential layer's attention: its rows as items.
    #[device(chip = 1)]
    fn attend_rows<R: AxisName, G: AxisName, const WAVES: usize>(
        device: &mut Device,
        query: &Queries<R, G>,
        work: &StepWork<G, WAVES>,
        pool: &mut Pool,
        attended: &mut Queries<R, G>,
    ) {
        let context = work.read::<R>();
        let attention: DotProduct<_, _> = DotProduct {
            heads: PhantomData::<(KvHeads, G, Head)>,
            scale: SCALE,
        };
        let heads: Heads<R, KvHeads, G, Head> = query.to_dm(&mut device.tdma);
        let query = context.items().with(heads);
        let layer = Layer {
            blocks: &*pool,
            entry: 0,
        };
        let output = Module::forward(&attention, &mut *device, (&query, layer, &context));
        (output.value().view()).to_hbm_view(&mut device.tdma, attended.view_mut());
    }

    /// Every (KV head, group)'s channels of a row.
    #[derive(Clone, Debug)]
    pub(super) struct Channels<H, G>(PhantomData<(H, G)>);

    impl<H: AxisName, G: AxisName> AxisName for Channels<H, G> {
        const NAME: Ident = Ident::new("Channels");
        const SIZE: usize = stride::<H, G>();
    }

    pub(super) type Lanes<R, H, G> = m![R, { Symbol<Channels<H, G>> }];
    pub(super) type Attended<R, H, G> = HbmTensor<bf16, Chip, Lanes<R, H, G>>;
    pub(super) type Tiles<H, G, const WAVES: usize, D> =
        Items<H, G, Head, Waves<WAVES>, Chip, WideTime64, D>;

    /// The attention of items alone, over cache records of `D`.
    #[device(chip = 1)]
    pub(super) fn attend_items<R, H, G, const WAVES: usize, D>(
        device: &mut Device,
        query: &Attended<R, H, G>,
        cache: &Blocks<H, Head, Block, D>,
        items: &Tiles<H, G, WAVES, D>,
    ) -> Attended<R, H, G>
    where
        R: AxisName,
        H: AxisName,
        G: AxisName,
        D: Records,
    {
        DotProduct::<PhantomData<(H, G, Head)>, F32<BITS>>::default()
            .forward(device, (query, cache, items))
    }

    #[device(chip = 1)]
    fn attend_windows<R: AxisName, G: AxisName>(
        device: &mut Device,
        query: &Queries<R, G>,
        pages: &Pages<R, Windows>,
        live: &Index,
        pool: &mut Pool,
        attended: &mut Queries<R, G>,
    ) {
        let attention = DotProduct::<
            PhantomData<(KvHeads, G, Head)>,
            F32<BITS>,
            { Strategy::Windows },
        >::default();
        let heads: Heads<R, KvHeads, G, Head> = query.to_dm(&mut device.tdma);
        let query = Live::<(), R>::read(live).with(heads);
        let output = Module::forward(&attention, &mut *device, (&query, &*pool, pages));
        (output.value().view()).to_hbm_view(&mut device.tdma, attended.view_mut());
    }

    /// Row `row`'s query of KV head `head` and group `group` on every channel, exact in BF16; each
    /// tile of four groups differs from the others.
    fn query(row: usize, (head, group): (usize, usize)) -> f32 {
        let row = (row % 8) as f32 / 8.0 + (row / 32 % 4) as f32 / 32.0;
        let group = (group % 4) as f32 / 4.0 + (group / 4) as f32 / 8.0;
        0.5 + row + group - head as f32 / 8.0
    }

    /// `rows` query rows of `H` KV heads of `G` groups each.
    fn queries<H: AxisName, G: AxisName>(rows: usize) -> impl Iterator<Item = bf16> {
        (0..rows * stride::<H, G>()).map(|at| {
            let (row, at) = (at / stride::<H, G>(), at % stride::<H, G>() / Head::SIZE);
            bf16::from_f32(query(row, (at / G::SIZE, at % G::SIZE)))
        })
    }

    /// Token `token`'s key or value of KV head `head` in history `history`; channel `c` of a value
    /// holds it divided by `2^(c % 4)`, and every value is exact in BF16.
    fn key_value(history: usize, token: usize, (kind, head): (usize, usize)) -> f32 {
        match kind {
            0 => ((token * 3 + head + history) % 17) as f32 / 32.0 - 0.25,
            _ => (((token * 3 + head * 5 + history * 7) % 29) as f32 - 14.0) / 16.0,
        }
    }

    /// A view of each of `arrays` on `device`, as a call places them.
    pub(super) async fn place(device: &mut Device, arrays: &[Array]) -> IntoIter<HbmBuffer> {
        let arrays = Arrays::pack(arrays).unwrap();
        let placed = Place::to_device(&arrays, device).await.unwrap();
        placed.unpack().unwrap().into_iter()
    }

    /// The cache whose blocks hold `records`, one after another.
    pub(super) async fn cache<H: AxisName, D: MaterializableScalar>(
        device: &mut Device,
        records: &[D],
    ) -> Blocks<H, Head, Block, D> {
        let storage = HostBufferSlice::from(&D::to_buf(records))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        // SAFETY: a test names only the blocks it writes here.
        unsafe { Blocks::from_buffers([storage]) }.unwrap()
    }

    /// The keys of history `history`: 32 short ones, then the long one.
    fn keys(history: usize) -> usize {
        if history < 32 { KEYS } else { LONG }
    }

    /// The history row `row` reads when it sees `length` keys: the long one past `KEYS`.
    fn history(row: usize, length: usize) -> usize {
        if length > KEYS { 32 } else { row % 32 }
    }

    /// The f64 softmax of row `row` over its `length` keys, for KV head `head` and group `group`.
    fn expected(row: usize, length: usize, (head, group): (usize, usize)) -> f64 {
        let history = history(row, length);
        let score = |token| {
            let key = f64::from(key_value(history, token, (0, head)));
            f64::from(query(row, (head, group))) * key * 128.0 * f64::from(SCALE)
        };
        let top = (0..length).map(score).fold(f64::NEG_INFINITY, f64::max);
        let (total, mass) = (0..length).fold((0.0, 0.0), |(total, mass), token| {
            let weight = (score(token) - top).exp();
            (
                total + weight * f64::from(key_value(history, token, (1, head))),
                mass + weight,
            )
        });
        total / mass
    }

    /// The pool of 33 histories of `H` KV heads: 32 short ones, then the long one, each one's
    /// blocks in reverse order and holding NaN or infinities past its keys; and each history's
    /// first block.
    async fn pool<H: AxisName>(device: &mut Device) -> (Pool<H>, Vec<usize>) {
        let blocks = |history: usize| keys(history).div_ceil(Block::SIZE);
        let firsts: Vec<usize> = (0..33)
            .map(|history| (0..history).map(blocks).sum())
            .collect();
        let width = KeyValue::SIZE * H::SIZE * Head::SIZE;
        let records: Vec<_> = (0..33)
            .flat_map(|history| {
                (0..blocks(history)).rev().flat_map(move |block| {
                    (0..Block::SIZE * width).map(move |at| {
                        let token = block * Block::SIZE + at / width;
                        let kind = at / (width / 2) % 2;
                        let (head, channel) = (at / Head::SIZE % H::SIZE, at % Head::SIZE);
                        let poison = [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
                        bf16::from_f32(match token < keys(history) {
                            true => {
                                key_value(history, token, (kind, head))
                                    / (1 << (kind * (channel % 4))) as f32
                            }
                            false => poison[(token + channel + kind) % 4],
                        })
                    })
                })
            })
            .collect();
        (cache(device, &records).await, firsts)
    }

    /// The arrays of a launch within `WAVES` wide waves of rows of `H` KV heads of `G` groups of
    /// `firsts`' pool, in `R`'s rows, tiled as `tiling` says, and of no chunk: row `r` sees a
    /// prefix of `rows[r].1` keys of fixture row `rows[r].0`'s history.
    fn arrays<H: AxisName, G: AxisName, const WAVES: usize, R: AxisName>(
        rows: &[(usize, usize)],
        firsts: &[usize],
        tiling: Tiling,
    ) -> Vec<Array> {
        let lengths: Vec<_> = rows.iter().map(|&(_, length)| length).collect();
        let (segments, ids) = segments(&lengths, |row, b| {
            let (source, length) = rows[row];
            let history = history(source, length);
            firsts[history] + keys(history).div_ceil(Block::SIZE) - 1 - b
        });
        let packing =
            Packing::new::<H, G, Head, Waves<WAVES>, R, WideTime64, bf16>(&segments, &ids, tiling);
        (packing.reads())
            .map(|(values, words)| (values.to_vec(), words))
            .chain(Plan::<Windows>::new::<Sequences>().reads().unwrap())
            .collect()
    }

    /// The largest distance of row `row`'s attention over its `length` keys for `H` KV heads of `G`
    /// groups from the f64 softmax.
    fn error<H: AxisName, G: AxisName>(row: usize, length: usize, output: &[bf16]) -> f64 {
        let means: Vec<f64> = (0..H::SIZE * G::SIZE)
            .map(|at| expected(row, length, (at / G::SIZE, at % G::SIZE)))
            .collect();
        let distance = |(at, found): (usize, &bf16)| {
            let want = means[at / Head::SIZE] / f64::from(1u32 << (at % Head::SIZE % 4));
            match found.to_f32().is_finite() {
                true => (f64::from(found.to_f32()) - want).abs(),
                false => f64::INFINITY,
            }
        };
        output.iter().enumerate().map(distance).fold(0.0, f64::max)
    }

    /// Row `row`'s attention over its `length` keys for `H` KV heads of `G` groups, as a host
    /// softmax gives it.
    fn check<H: AxisName, G: AxisName>(row: usize, length: usize, output: &[bf16], live: usize) {
        let error = error::<H, G>(row, length, output);
        assert!(
            error <= 1.0 / 128.0,
            "{live} live rows of {} heads of {} groups: row {row} ({length} keys) errs {error}",
            H::SIZE,
            G::SIZE
        );
    }

    /// The rows of `Reach` after a step of `arrays` over `queries` and its own `rows`, keys then
    /// values.
    pub(super) async fn step<G: AxisName, const WAVES: usize>(
        device: &mut Device,
        (pool, masks): (&mut Pool, &Masks<Windows>),
        arrays: &[Array],
        queries: Vec<bf16>,
        [key, value]: [&Fresh; 2],
    ) -> Vec<bf16> {
        let queries: Queries<Reach, G> = HostTensor::<bf16, Layout<Reach, G>>::from_vec(queries)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let work: StepWork<G, WAVES> = masks.bind(&mut place(device, arrays).await).unwrap();
        let unwritten = vec![bf16::from_f32(UNWRITTEN); <Layout<Reach, G>>::SIZE];
        let mut attended: Queries<Reach, G> =
            HostTensor::<bf16, Layout<Reach, G>>::from_vec(unwritten)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let arguments = (
            &mut *device,
            &queries,
            key,
            value,
            &work,
            pool,
            &mut attended,
        );
        launch(attend_step, arguments).await.unwrap();
        attended
            .to_host::<Layout<Reach, G>>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec()
    }

    /// What every step of items alone runs over.
    struct Bench {
        pool: Pool,
        firsts: Vec<usize>,
        masks: Masks<Windows>,
        fresh: Fresh,
    }

    impl Bench {
        async fn new(device: &mut Device) -> Self {
            let (pool, firsts) = pool(device).await;
            let fresh = HostTensor::<bf16, m![Reach, KvHeads, Head]>::zero()
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            Self {
                pool,
                firsts,
                masks: Masks::place(device).unwrap(),
                fresh,
            }
        }

        /// The rows of `Reach` after a step whose row `r` sees `rows[r].1` keys of fixture row
        /// `rows[r].0`'s history, tiled as `tiling` says.
        async fn attend<G: AxisName, const WAVES: usize>(
            &mut self,
            device: &mut Device,
            (rows, tiling): (&[(usize, usize)], Tiling),
            queries: Vec<bf16>,
        ) -> Vec<bf16> {
            let arrays = arrays::<KvHeads, G, WAVES, Reach>(rows, &self.firsts, tiling);
            let shared = (&mut self.pool, &self.masks);
            let fresh = [&self.fresh; 2];
            step::<G, WAVES>(device, shared, &arrays, queries, fresh).await
        }

        /// Every case of `cases`: each live row attends as a host softmax does, and rows past them
        /// keep their bytes.
        async fn attends<G: AxisName, const WAVES: usize>(
            &mut self,
            device: &mut Device,
            (cases, tiling): (&[Vec<usize>], Tiling),
        ) {
            for lengths in cases {
                let rows: Vec<_> = lengths.iter().copied().enumerate().collect();
                let fixture = queries::<KvHeads, G>(Reach::SIZE).collect();
                let rows = (&rows[..], tiling);
                let output = self.attend::<G, WAVES>(device, rows, fixture).await;
                let rows = output.chunks_exact(stride::<KvHeads, G>()).enumerate();
                for (row, got) in rows.take(Reach::SIZE - SINKS) {
                    match lengths.get(row) {
                        Some(&length) => check::<KvHeads, G>(row, length, got, lengths.len()),
                        None => assert!(
                            got.iter().all(|value| value.to_f32() == UNWRITTEN),
                            "row {row} written"
                        ),
                    }
                }
            }
        }
    }

    /// Any number of live rows of four or two query groups a KV head, of one history length or
    /// many, short and long together, in any order, short of one item or many items long, each
    /// attend their own prefix of a paged history as a host softmax does under either tiling,
    /// though the cache holds NaN past it and its blocks lie in reverse order; rows past the live
    /// ones keep their bytes. Within [`HISTORY_WAVES`], 64 rows of the whole history fill every
    /// wide wave, an odd count of them leaves a last wave alone, and a long row beside short ones
    /// and every other row long take their own items.
    #[tokio::test(flavor = "current_thread")]
    async fn attends_each_live_row() {
        let device = &mut device();
        let mut bench = Bench::new(device).await;
        let short = [25; 512].into_iter();
        let cases: Vec<Vec<usize>> = [0, 1, 8, 16, 30, 32, 33, 64]
            .map(|live| vec![KEYS; live])
            .into_iter()
            .chain([1, 65, 129, 1024].map(|live| vec![25; live]))
            .chain([
                // Short rows beside long ones, and beside a row of many items.
                short.clone().chain([4096; 32]).collect(),
                short.chain([LONG; 2]).collect(),
                (0..64).map(|row| MIXED[row % 16]).collect(),
                (0..64).map(|row| MIXED[15 - row % 16]).collect(),
                vec![16384],
                [LONG].into_iter().chain([17; 199]).collect(),
                vec![16385, 1, 20000, 1089, LONG, 17, 2, 16384],
            ])
            .collect();
        let whole = [
            vec![LONG; 64],
            vec![LONG; 63],
            [LONG].into_iter().chain([25; 63]).collect(),
            (0..64).map(|row| [LONG, 1][row % 2]).collect(),
        ];
        for tiling in [Tiling::Adaptive, Tiling::Fixed] {
            let cases = (&cases[..], tiling);
            bench.attends::<Groups, WAVES>(device, cases).await;
            bench.attends::<Pairs, WAVES>(device, cases).await;
            let whole = (&whole[..], tiling);
            bench.attends::<Groups, HISTORY_WAVES>(device, whole).await;
        }
    }

    /// Under a fixed tiling a row attends to the same bits whatever rows share its launch and
    /// wherever it lies in it: row 0's query over prefixes of a short and of the long history on
    /// each side of the packed bound and of an item's edge, alone and at the first, a middle and
    /// the last row of 16 beside short and long rows and of 64 of the whole history; alone, it
    /// attends as a host softmax does.
    #[tokio::test(flavor = "current_thread")]
    async fn keeps_row_bits_under_fixed_tiling() {
        let device = &mut device();
        let mut bench = Bench::new(device).await;
        let beside = [25, LONG, 1, 4097, 2048, 300, 17, 16385];
        let stride = stride::<KvHeads, Groups>();
        let fixture: Vec<bf16> = queries::<KvHeads, Groups>(Reach::SIZE).collect();
        // Each launch row's query is the one of the fixture row whose history it sees.
        let carried = |rows: &[(usize, usize)]| {
            let mut queries = fixture.clone();
            for (row, &(source, _)) in rows.iter().enumerate() {
                queries[row * stride..][..stride]
                    .copy_from_slice(&fixture[source * stride..][..stride]);
            }
            queries
        };
        let bits = |output: &[bf16], row: usize| -> Vec<u16> {
            let values = &output[row * stride..][..stride];
            values.iter().map(|value| value.to_bits()).collect()
        };
        for length in [
            1, 17, 255, 256, 257, KEYS, 4095, 4096, 4097, 8193, 20481, LONG,
        ] {
            let rows = [(0, length)];
            let fixed = (&rows[..], Tiling::Fixed);
            let alone = (bench.attend::<Groups, WAVES>(device, fixed, carried(&rows))).await;
            check::<KvHeads, Groups>(0, length, &alone[..stride], 1);
            for at in [0, 7, 15] {
                let rows: Vec<_> = (0..16)
                    .map(|row| match row == at {
                        true => (0, length),
                        false => (row, beside[row % beside.len()]),
                    })
                    .collect();
                let fixed = (&rows[..], Tiling::Fixed);
                let shared = (bench.attend::<Groups, WAVES>(device, fixed, carried(&rows))).await;
                let row = format!("{length} keys at row {at} of 16");
                assert_eq!(bits(&shared, at), bits(&alone, 0), "{row}");
            }
            for at in [0, 33, 63] {
                let rows: Vec<_> = (0..64)
                    .map(|row| match row == at {
                        true => (0, length),
                        false => (row, LONG),
                    })
                    .collect();
                let (fixed, queries) = ((&rows[..], Tiling::Fixed), carried(&rows));
                let shared = (bench.attend::<Groups, HISTORY_WAVES>(device, fixed, queries)).await;
                let row = format!("{length} keys at row {at} of 64");
                assert_eq!(bits(&shared, at), bits(&alone, 0), "{row}");
            }
        }
    }

    /// Query rows of NaN or infinities past the live rows give the finite outputs zeroed rows give.
    #[tokio::test(flavor = "current_thread")]
    async fn ignores_query_rows_past_the_live_ones() {
        let device = &mut device();
        let mut bench = Bench::new(device).await;
        let cases: [Vec<usize>; 4] = [
            vec![KEYS; 1],
            vec![25; 65],
            (0..33).map(|row| MIXED[row % 16]).collect(),
            vec![16385, 1, LONG],
        ];
        for lengths in cases {
            let live = lengths.len() * stride::<KvHeads, Groups>();
            let seen: Vec<_> = lengths.iter().copied().enumerate().collect();
            let adaptive = (&seen[..], Tiling::Adaptive);
            let rows = |past: f32| -> Vec<bf16> {
                let mut rows: Vec<_> = queries::<KvHeads, Groups>(Reach::SIZE).collect();
                rows[live..].fill(bf16::from_f32(past));
                rows
            };
            let zeroed = (bench.attend::<Groups, WAVES>(device, adaptive, rows(0.0))).await;
            for past in [f32::NAN, f32::INFINITY] {
                let got = (bench.attend::<Groups, WAVES>(device, adaptive, rows(past))).await;
                for (at, (got, zeroed)) in got[..live].iter().zip(&zeroed[..live]).enumerate() {
                    let (got, zeroed) = (got.to_f32(), zeroed.to_f32());
                    assert!(
                        got.is_finite() && got == zeroed,
                        "{lengths:?} past={past} row={}: {got} != {zeroed}",
                        at / stride::<KvHeads, Groups>()
                    );
                }
            }
        }
    }

    /// The histories a sequential layer's launches read.
    struct Histories {
        pool: Pool,
        firsts: Vec<usize>,
        masks: Masks<Windows>,
    }

    impl Histories {
        async fn new(device: &mut Device) -> Self {
            let (pool, firsts) = pool(device).await;
            Self {
                pool,
                firsts,
                masks: Masks::place(device).unwrap(),
            }
        }

        /// The rows of `lengths` keys of a sequential layer's envelope `R`, tiled as `tiling` says.
        async fn attend<R: AxisName, G: AxisName, const WAVES: usize>(
            &mut self,
            device: &mut Device,
            (lengths, tiling): (&[usize], Tiling),
            queries: &Queries<R, G>,
        ) -> Vec<bf16> {
            let rows: Vec<_> = lengths.iter().copied().enumerate().collect();
            let arrays = arrays::<KvHeads, G, WAVES, ReachRows<R>>(&rows, &self.firsts, tiling);
            let mut views = place(device, &arrays).await;
            let work: StepWork<G, WAVES> = self.masks.bind(&mut views).unwrap();
            let mut attended: Queries<R, G> = HostTensor::<bf16, Layout<R, G>>::zero()
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let arguments = (&mut *device, queries, &work, &mut self.pool, &mut attended);
            launch(attend_rows, arguments).await.unwrap();
            let output = attended.to_host::<Layout<R, G>>(&mut device.pdma);
            output.await.unwrap().into_vec()
        }

        /// Each live row of the envelope `R` of `G` query groups a KV head attends its own prefix of
        /// the pool as a host softmax does, under either tiling.
        async fn check<R: AxisName, G: AxisName, const WAVES: usize>(
            &mut self,
            device: &mut Device,
            lengths: &[usize],
        ) {
            let queries = fixture::<R, G>(device).await;
            for tiling in [Tiling::Adaptive, Tiling::Fixed] {
                let output = self
                    .attend::<R, G, WAVES>(device, (lengths, tiling), &queries)
                    .await;
                let rows = output.chunks_exact(stride::<KvHeads, G>());
                for ((row, &length), got) in lengths.iter().enumerate().zip(rows) {
                    check::<KvHeads, G>(row, length, got, lengths.len());
                }
            }
        }
    }

    /// The query rows of the envelope `R`.
    async fn fixture<R: AxisName, G: AxisName>(device: &mut Device) -> Queries<R, G> {
        let rows = queries::<KvHeads, G>(R::SIZE);
        HostTensor::<bf16, Layout<R, G>>::from_vec(rows)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
    }

    /// Rows of four KV heads of four query groups each, short, long and mixed, attend as a host
    /// softmax does under either tiling.
    #[tokio::test(flavor = "current_thread")]
    async fn attends_rows_of_four_heads() {
        type R = Rows<1024>;
        type Rowed = Lanes<R, FourHeads, Groups>;
        let device = &mut device();
        let (pool, firsts) = pool::<FourHeads>(device).await;
        let queries = queries::<FourHeads, Groups>(R::SIZE);
        let queries = HostTensor::<bf16, Rowed>::from_vec(queries);
        let queries: Attended<R, FourHeads, Groups> =
            queries.to_hbm(&mut device.pdma).await.unwrap();
        let mixed = (0..64).map(|row| MIXED[row % 16]).collect();
        for lengths in [vec![25; 1024], mixed, vec![LONG, 17, 1, 16385]] {
            let rows: Vec<_> = lengths.iter().copied().enumerate().collect();
            for tiling in [Tiling::Adaptive, Tiling::Fixed] {
                let arrays =
                    arrays::<FourHeads, Groups, WAVES, ReachRows<R>>(&rows, &firsts, tiling);
                let items: Tiles<FourHeads, Groups, WAVES, bf16> =
                    Bind::bind(&mut place(device, &arrays).await).unwrap();
                let arguments = (&mut *device, &queries, &pool, &items);
                let output = launch(attend_items, arguments).await.unwrap();
                let output = output.to_host::<Rowed>(&mut device.pdma).await.unwrap();
                let output = output.into_vec();
                let attended = output.chunks_exact(stride::<FourHeads, Groups>());
                for (&(row, length), got) in rows.iter().zip(attended) {
                    check::<FourHeads, Groups>(row, length, got, rows.len());
                }
            }
        }
    }

    /// The 16- and 64-row envelopes of eight KV heads of four query groups each and the 16-row one
    /// of one, two, eight and sixteen, all rows live or some, of one history length or many; 64
    /// rows of the whole history within [`HISTORY_WAVES`].
    #[tokio::test(flavor = "current_thread")]
    async fn attends_every_live_row_of_a_sequential_layer() {
        let device = &mut device();
        let mut histories = Histories::new(device).await;
        let mixed: Vec<usize> = (0..64).map(|row| MIXED[row % 16]).collect();
        for lengths in [MIXED.to_vec(), vec![KEYS; 5], vec![LONG, 17, 1]] {
            histories
                .check::<Rows<16>, Groups, WAVES>(device, &lengths)
                .await;
            histories
                .check::<Rows<16>, Pairs, WAVES>(device, &lengths)
                .await;
            histories
                .check::<Rows<16>, Single, WAVES>(device, &lengths)
                .await;
            histories
                .check::<Rows<16>, Eights, WAVES>(device, &lengths)
                .await;
            histories
                .check::<Rows<16>, Sixteens, WAVES>(device, &lengths)
                .await;
        }
        for lengths in [mixed.clone(), vec![KEYS; 33]] {
            histories
                .check::<Rows<64>, Groups, WAVES>(device, &lengths)
                .await;
        }
        for lengths in [vec![LONG; 64], mixed] {
            histories
                .check::<Rows<64>, Groups, HISTORY_WAVES>(device, &lengths)
                .await;
        }
    }

    /// Rows of `lengths` keys of `firsts`' pool as the windowed leaf reads them, in `R`'s rows:
    /// each window's block offsets, block counts and mask, and the windows past the first.
    async fn pages<R: AxisName>(
        device: &mut Device,
        lengths: &[usize],
        firsts: &[usize],
    ) -> Pages<R, Windows> {
        let (rows, windows, slots) = (R::SIZE, Windows::SIZE, BlockIndex::SIZE);
        let window = Cache::SIZE;
        let length = |row: usize| lengths.get(row).copied().unwrap_or(0);
        // Every entry names a readable block: past a row's blocks, its last one.
        let block = |at: usize| {
            let (row, at) = (at / (windows * slots), at % (windows * slots));
            let history = history(row, length(row).max(1));
            let last = firsts[history] + keys(history).div_ceil(Block::SIZE) - 1;
            let used = length(row).div_ceil(Block::SIZE).max(1);
            (last - at.min(used - 1)) as i32 * Pool::<KvHeads>::BLOCK_BYTES as i32
        };
        let count = |at: usize| {
            let seen = length(at % rows).saturating_sub(at / rows * window);
            seen.min(window).div_ceil(Block::SIZE) as i32
        };
        let bias = |at: usize| match at % (windows * window) < length(at / (windows * window)) {
            true => 0.0,
            false => PADDING_BIAS,
        };
        let rest = lengths.iter().map(|keys| (keys - 1) / window).max();
        let table = (0..rows * windows * slots).map(block);
        let table = HostTensor::<i32, m![R, Windows, BlockIndex]>::from_vec(table);
        let counts = HostTensor::<i32, m![Windows, R]>::from_vec((0..windows * rows).map(count));
        let bias = (0..rows * windows * window).map(bias);
        let bias = HostTensor::<f32, m![R, Windows, Cache]>::from_vec(bias);
        let rest = HostTensor::<i32, m![1]>::from_vec([rest.unwrap_or(0) as i32]);
        Pages {
            table: table.to_hbm(&mut device.pdma).await.unwrap(),
            lengths: counts.to_hbm(&mut device.pdma).await.unwrap(),
            bias: bias.to_hbm(&mut device.pdma).await.unwrap(),
            rest: rest.to_hbm(&mut device.pdma).await.unwrap(),
        }
    }

    /// Attended as work items, the rows of the catalog's calls lie at most twice as far from the
    /// f64 softmax as the windowed leaf's do, at 25, 1,024, 4,096, 16,384 and 40,960 keys and
    /// mixed lengths: 64-row calls of four query groups a KV head within [`HISTORY_WAVES`], 16-row
    /// calls of two within [`WAVES`].
    #[tokio::test(flavor = "current_thread")]
    async fn errs_at_most_twice_the_windowed_leaf() {
        async fn bounds<R: AxisName, G: AxisName, const WAVES: usize>(
            device: &mut Device,
            histories: &mut Histories,
        ) {
            let queries = fixture::<R, G>(device).await;
            for lengths in [
                vec![25; 1],
                vec![25; R::SIZE],
                vec![1024; 8],
                vec![4096; R::SIZE / 2],
                vec![16384; 1],
                vec![LONG; R::SIZE],
                (0..R::SIZE).map(|row| MIXED[row % 16]).collect(),
            ] {
                let adaptive = (&lengths[..], Tiling::Adaptive);
                let items = histories.attend::<R, G, WAVES>(device, adaptive, &queries);
                let items = items.await;
                let pages = pages::<R>(device, &lengths, &histories.firsts).await;
                let live = HostTensor::<i32, m![1]>::from_vec([lengths.len() as i32]);
                let live: Index = live.to_hbm(&mut device.pdma).await.unwrap();
                let mut attended: Queries<R, G> = HostTensor::<bf16, Layout<R, G>>::zero()
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
                let arguments = (
                    &mut *device,
                    &queries,
                    &pages,
                    &live,
                    &mut histories.pool,
                    &mut attended,
                );
                launch(attend_windows, arguments).await.unwrap();
                let windows = attended.to_host::<Layout<R, G>>(&mut device.pdma);
                let windows = windows.await.unwrap().into_vec();
                let [items, windows] = [items, windows].map(|output| {
                    let rows = output.chunks_exact(stride::<KvHeads, G>());
                    (lengths.iter().enumerate().zip(rows))
                        .map(|((row, &length), got)| error::<KvHeads, G>(row, length, got))
                        .fold(0.0, f64::max)
                });
                assert!(
                    items <= 2.0 * windows,
                    "{} groups, {} rows of {} keys: items {items} > 2 x windows {windows}",
                    G::SIZE,
                    lengths.len(),
                    lengths[0]
                );
            }
        }
        let device = &mut device();
        let mut histories = Histories::new(device).await;
        bounds::<Rows<64>, Groups, HISTORY_WAVES>(device, &mut histories).await;
        bounds::<Rows<16>, Pairs, WAVES>(device, &mut histories).await;
    }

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
