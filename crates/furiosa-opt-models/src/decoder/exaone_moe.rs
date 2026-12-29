//! K-EXAONE on four chips. Each chip stores two KV heads. A call stages one set of
//! physical cache addresses for the full history and another for the sliding window.
//! Both attend through the current token, even in the middle of a prompt chunk.

use super::{Group, Kind, Limits, Model, Output, Plan as Batch, Pool, Rows, Spec as CacheSpec};
use crate::{Tiling, entry::four as forward_four};
pub(crate) mod config;
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::exaone_moe::{
    Cache, Chips, DEPTH, ForCausalLM, Hidden, Input, Segmented, Tokens, Windows,
};
use furiosa_opt_kernels::ops::attention::gqa::{Cache as Span, Pages};
use furiosa_opt_kernels::ops::index::copy_four;
use furiosa_opt_kernels::ops::rotary::Rotation;
use furiosa_opt_kernels::tensor::{axis::Rows as Count, cache::Block};
use furiosa_opt_std::prelude::*;
use std::{convert::Infallible, io, ops::Range};

use crate::tensor::alias;
mod dispatch;
mod plan;

use dispatch::{Dispatch, Launch};
use plan::{Layer, Plan, reads};

/// The engine dispatches the prompt and decode widths compiled for the four-chip tree.
/// A prompt normally keeps only its final row. Earlier chunks may return no rows.
impl<E, H> Model for ForCausalLM<E, H>
where
    Self: DeviceSend + Send + Sync,
    for<'a, 'b> Self: Module<(&'a Input<Count<1>>, &'b mut Cache), Output = Tokens<Count<1>>>
        + Module<(&'a Input<Count<2>>, &'b mut Cache), Output = Tokens<Count<2>>>
        + Module<(&'a Input<Count<4>>, &'b mut Cache), Output = Tokens<Count<4>>>
        + Module<(&'a Input<Count<8>>, &'b mut Cache), Output = Tokens<Count<8>>>
        + Module<(&'a Input<Count<16>>, &'b mut Cache), Output = Tokens<Count<16>>>
        + Module<(&'a Input<Count<32>>, &'b mut Cache), Output = Tokens<Count<32>>>
        + Module<(&'a Input<Count<64>>, &'b mut Cache), Output = Tokens<Count<64>>>
        + Module<(&'a Input<Count<256>, Count<1>>, &'b mut Cache), Output = Tokens<Count<1>>>
        + Module<(&'a Input<Count<256>, Count<64>>, &'b mut Cache), Output = Tokens<Count<64>>>
        + Module<(&'a Input<Count<128>>, &'b mut Cache), Output = Tokens<Count<128>>>
        + Module<(&'a Segmented<Count<64>, 4>, &'b mut Cache), Output = Tokens<Count<64>>>
        + Module<(&'a Segmented<Count<1>, 4>, &'b mut Cache), Output = Tokens<Count<1>>>
        + Module<(&'a Segmented<Count<64>>, &'b mut Cache), Output = Tokens<Count<64>>>
        + Module<(&'a Input<Count<128>, Count<1>>, &'b mut Cache), Output = Tokens<Count<1>>>,
{
    const CHIPS: usize = Chips::SIZE;
    const BATCH_INVARIANT: bool = false;
    const OUTPUT: Output = Output::Tokens;
    type Output = Rows<i32, m![1]>;
    type Layers = Cache;
    type Adapter = Infallible;

    fn limits(_: Tiling) -> Limits {
        Limits {
            window: Windows::SIZE * Span::SIZE,
            rows: 1024,
            prompt_slots: None,
            cache: CacheSpec {
                distribution: super::cache::Distribution::Shared,
                pools: vec![Pool {
                    block: Block::SIZE,
                    bytes: Layer::BLOCK_STRIDE as usize,
                }],
                groups: vec![Group {
                    pool: 0,
                    layers: 0..DEPTH,
                    // Each layer has its own KV base, so a full context can
                    // span more than one contiguous HBM allocation.
                    kind: Kind::LayerPaged,
                    window: super::cache::Window::Full,
                }],
            },
            adapters: 0,
        }
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Cache> {
        let layers = storage
            .iter()
            .map(|layer| Layer::from_buffers([layer.alias(..).map_err(io::Error::other)?]))
            .collect::<io::Result<Vec<_>>>()?;
        layers
            .try_into()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "expected 48 KV layers"))
    }

    async fn call(
        &self,
        device: &mut Device,
        layers: &mut Cache,
        batch: Batch<'_, Infallible>,
        tiling: Tiling,
    ) -> io::Result<Self::Output> {
        if tiling == Tiling::Fixed {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "K-EXAONE only serves adaptive tiling",
            ));
        }
        let (mut segments, blocks) = batch.row_segments(0);
        let live = segments.len();
        let dispatch = Dispatch::new(live, batch.kept(), layers[0].tokens.len());
        let last = dispatch
            .launches
            .last()
            .expect("a validated batch has rows");
        // Copy each padded row's history and ID together. The scatter
        // prefix excludes these rows even on a partial tile.
        let padding = last.padding(live);
        for &row in &padding {
            segments.push(segments[row]);
        }
        let mut arrays = Vec::new();
        for part in &dispatch.launches {
            let plan = (&segments[part.rows.clone()], blocks);
            arrays.extend(part.reads(plan, (live - part.rows.start).min(part.rows.len())));
        }
        let (ids, views) = batch
            .stage_reads::<Chips>(device, &padding, &arrays)
            .await?;
        let mut views = views.into_iter();
        let count = last.output.end;
        let storage =
            HbmBuffer::alloc(device, count * size_of::<i32>()).map_err(io::Error::other)?;
        for part in &dispatch.launches {
            let tokens = ids.alias(bytes(&part.rows)).map_err(io::Error::other)?;
            let output = storage
                .alias(bytes(&part.output))
                .map_err(io::Error::other)?;
            let args = (
                self,
                &mut *device,
                &mut *layers,
                &tokens,
                &output,
                &mut views,
            );
            match (part.rows.len(), part.output.len()) {
                (1, 1) => call::<1, 1, _>(args),
                (2, 2) => call::<2, 2, _>(args),
                (4, 4) => call::<4, 4, _>(args),
                (8, 8) => call::<8, 8, _>(args),
                (16, 16) => call::<16, 16, _>(args),
                (32, 32) => call::<32, 32, _>(args),
                (64, 64) => call::<64, 64, _>(args),
                (128, 1) => call::<128, 1, _>(args),
                (128, 128) => call::<128, 128, _>(args),
                (256, 1) => call::<256, 1, _>(args),
                (256, 64) => call::<256, 64, _>(args),
                (512, 64) => combined::<64, 2, _>(args),
                (1024, 1) => combined::<1, 4, _>(args),
                (1024, 64) => combined::<64, 4, _>(args),
                _ => unreachable!("dispatch emits only compiled forms"),
            }?;
        }
        select(device, &storage, &dispatch.selected)
    }
}

fn bytes(rows: &Range<usize>) -> Range<usize> {
    rows.start * size_of::<i32>()..rows.end * size_of::<i32>()
}

/// A single launch gathers in request order. Across launches, the one-row
/// requests may have moved ahead of earlier prompts, and head outputs can
/// have unused rows. Compact only when the IDs are not already contiguous.
fn select(
    device: &mut Device,
    storage: &HbmBuffer,
    selected: &[usize],
) -> io::Result<Rows<i32, m![1]>> {
    let first = selected.first().copied().unwrap_or(0);
    let range = first..first + selected.len();
    if selected.iter().copied().eq(range.clone()) {
        return Rows::new(storage, range);
    }
    let packed =
        HbmBuffer::alloc(device, selected.len() * size_of::<i32>()).map_err(io::Error::other)?;
    let view =
        |buffer: &HbmBuffer, i: usize| buffer.alias(bytes(&(i..i + 1))).map_err(io::Error::other);
    let sources = selected
        .iter()
        .map(|&i| view(storage, i))
        .collect::<io::Result<Vec<_>>>()?;
    let mut targets = (0..selected.len())
        .map(|i| view(&packed, i))
        .collect::<io::Result<Vec<_>>>()?;
    copy_four(device, sources.iter().zip(&mut targets))?;
    Rows::new(&packed, 0..selected.len())
}

impl Launch {
    /// Repeating one query can force another weight fetch for each
    /// eight padded rows that select its experts. Spread duplicates
    /// across the live queries of a grouped decode launch instead.
    fn padding(&self, live: usize) -> Vec<usize> {
        let source = if matches!(self.rows.len(), 16 | 32 | 64) {
            self.rows.start..live
        } else {
            live - 1..live
        };
        source.cycle().take(self.rows.end - live).collect()
    }

    fn reads(&self, plan: Plan<'_>, live: usize) -> Vec<(Vec<i32>, usize)> {
        let capacity = self.output.len();
        if self.rows.len() < 512 {
            let mut arrays = match capacity {
                1 => reads::<Count<1>>(plan, &self.kept),
                2 => reads::<Count<2>>(plan, &self.kept),
                4 => reads::<Count<4>>(plan, &self.kept),
                8 => reads::<Count<8>>(plan, &self.kept),
                16 => reads::<Count<16>>(plan, &self.kept),
                32 => reads::<Count<32>>(plan, &self.kept),
                64 => reads::<Count<64>>(plan, &self.kept),
                128 => reads::<Count<128>>(plan, &self.kept),
                _ => unreachable!("compiled output width"),
            };
            arrays.push((vec![live as i32], 1));
            return arrays;
        }
        // Attention is tiled, but the final gather addresses all hidden
        // rows of this launch in their original order.
        let (segments, blocks) = plan;
        let tile = 256;
        let mut arrays = Vec::new();
        for (i, chunk) in segments.chunks_exact(tile).enumerate() {
            let count = live.saturating_sub(i * tile).min(tile);
            arrays.extend(reads::<Count<1>>((chunk, blocks), &[]));
            arrays.push((vec![count as i32], 1));
        }
        let mut selected = vec![0; capacity];
        for (&index, offset) in self.kept.iter().zip(&mut selected) {
            *offset = (index * Hidden::SIZE * size_of::<bf16>()) as i32;
        }
        arrays.push((selected, capacity));
        arrays
    }
}

type Args<'a, M> = (
    &'a M,
    &'a mut Device,
    &'a mut Cache,
    &'a HbmBuffer,
    &'a HbmBuffer,
    &'a mut std::vec::IntoIter<HbmBuffer>,
);

fn call<const R: usize, const K: usize, M>(
    (model, device, cache, ids, storage, views): Args<'_, M>,
) -> io::Result<()>
where
    M: DeviceSend + Sync,
    for<'a, 'b> M:
        Module<(&'a Input<Count<R>, Count<K>>, &'b mut Cache), Output = Tokens<Count<K>>>,
{
    let input = operands::<Count<R>, Count<K>>(alias(ids, ..)?, views)?;
    let mut output = alias(storage, ..)?;
    launch(forward_four, (device, model, (&input, cache)))
        .output(&mut output)
        .submit()
        .accepted()
        .map(drop)
        .map_err(io::Error::other)
}

fn pages<R: AxisName, W: AxisName>(
    next: &mut impl FnMut() -> HbmBuffer,
) -> io::Result<Pages<R, W, Chips>> {
    Ok(Pages {
        table: alias(&next(), ..)?,
        lengths: alias(&next(), ..)?,
        bias: alias(&next(), ..)?,
        rest: alias(&next(), ..)?,
    })
}

fn operands<R: AxisName, K: AxisName>(
    ids: Tokens<R>,
    views: &mut impl Iterator<Item = HbmBuffer>,
) -> io::Result<Input<R, K>> {
    let mut next = || views.next().expect("one view per staged operand");
    Ok(Input {
        ids,
        rotation: Rotation {
            low: alias(&next(), ..)?,
            high: alias(&next(), ..)?,
        },
        slots: alias(&next(), ..)?,
        keep: alias(&next(), ..)?,
        sliding: pages(&mut next)?,
        full: plan::full(&mut next)?,
        shared_prefix: alias(&next(), ..)?,
        shared_local_prefix: alias(&next(), ..)?,
        grouped_offsets: alias(&next(), ..)?,
        live: alias(&next(), ..)?,
    })
}

fn combined<const K: usize, const N: usize, M>(
    (model, device, cache, ids, storage, views): Args<'_, M>,
) -> io::Result<()>
where
    M: DeviceSend + Sync,
    for<'a, 'b> M: Module<(&'a Segmented<Count<K>, N>, &'b mut Cache), Output = Tokens<Count<K>>>,
{
    let split = 256 * size_of::<i32>();
    let chunks = (0..N)
        .map(|index| operands(alias(ids, index * split..(index + 1) * split)?, views))
        .collect::<io::Result<Vec<_>>>()?;
    let input = Segmented::<Count<K>, N> {
        chunks: chunks.try_into().unwrap_or_else(|_| unreachable!()),
        keep: alias(&views.next().expect("one selection array"), ..)?,
    };
    let mut output = alias(storage, ..)?;
    launch(forward_four, (device, model, (&input, cache)))
        .output(&mut output)
        .submit()
        .accepted()
        .map(drop)
        .map_err(io::Error::other)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padding_stays_within_the_final_launch() {
        for (start, width, live, expected) in [
            (0, 32, 29, vec![0, 1, 2]),
            (64, 16, 77, vec![64, 65, 66]),
            (8, 64, 68, vec![8, 9, 10, 11]),
            (16, 16, 32, vec![]),
            (0, 256, 253, vec![252, 252, 252]),
        ] {
            let launch = Launch {
                rows: start..start + width,
                kept: vec![],
                output: 0..width,
            };
            assert_eq!(launch.padding(live), expected);
        }
    }

    #[test]
    fn padding_stops_cache_writes_at_the_final_live_row_of_each_tile() {
        // Start between both logical block and global partition boundaries.
        // Consecutive pages have descending physical IDs.
        let blocks: Vec<_> = (0..160).rev().collect();
        let cached = 1023;
        for (width, capacity, tile) in [
            (2, 2, 2),
            (4, 4, 4),
            (8, 8, 8),
            (16, 16, 16),
            (32, 32, 32),
            (64, 64, 64),
            (128, 1, 128),
            (128, 128, 128),
            (256, 64, 256),
            (512, 64, 256),
            (1024, 1, 256),
            (1024, 64, 256),
        ] {
            for padding in [0, 1, 127.min(tile - 1)] {
                let live = width - padding;
                let segments: Vec<_> = (0..width)
                    .map(|i| {
                        let p = cached + i.min(live - 1) as i32;
                        [i as i32, 1, p, 0, p / 16 + 1]
                    })
                    .collect();
                let launch = Launch {
                    rows: 0..width,
                    kept: (0..live).rev().take(capacity).collect(),
                    output: 0..capacity,
                };
                let views = launch.reads((&segments, &blocks), live);
                let operands = reads::<Count<1>>((&segments[..1], &blocks), &[]).len() + 1;
                let mut tiles = views.chunks_exact(operands);
                assert_eq!(tiles.len(), width / tile);
                let mut written = 0;
                for chunk in &mut tiles {
                    let count = chunk.last().unwrap().0[0] as usize;
                    assert_eq!(count, tile.min(live - written));
                    assert_ne!(count, 0);
                    let slots = &chunk[2].0;
                    assert_eq!(slots.len(), tile);
                    for (i, &offset) in slots.iter().enumerate() {
                        let p = cached + (written + i.min(count - 1)) as i32;
                        assert_eq!(offset, blocks[(p / 16) as usize] * 16384 + p % 16 * 1024);
                    }
                    written += count;
                }
                assert_eq!(written, live);
                let offsets = if tile == width {
                    &views[3].0
                } else {
                    &tiles.remainder()[0].0
                };
                for (&row, &offset) in launch.kept.iter().zip(offsets) {
                    assert_eq!(offset, row as i32 * 12288);
                }
            }
        }
    }
}
