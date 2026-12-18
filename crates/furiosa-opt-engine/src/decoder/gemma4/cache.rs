//! Host cache and rotary planning for Gemma 4 decoder calls.

use super::super::{Batch, CacheSpec, Group, Kind, Pool};
use super::geometry::{CacheWindow, Tables};
use super::{BatchRows, FullLayer, Gemma4Decoder, SlidingLayer, model};
use furiosa_opt_models::Branch;
use furiosa_opt_models::ops::index::table::BlockIndex;
use furiosa_opt_models::ops::rotary::PairFrequencies;
use furiosa_opt_models::tensor::cache::Block;
use furiosa_opt_std::prelude::*;
use std::collections::HashMap;
use std::convert::Infallible;
use std::io::{self, ErrorKind};

const BLOCKS_PER_WINDOW: usize = CacheWindow::SIZE / Block::SIZE;
const SLIDING_BLOCK_STRIDE: usize = SlidingLayer::BLOCK_STRIDE as usize;
const SLIDING_ROW_STRIDE: usize = SlidingLayer::ROW_STRIDE as usize;
const FULL_BLOCK_STRIDE: usize = FullLayer::BLOCK_STRIDE as usize;
const FULL_ROW_STRIDE: usize = FullLayer::ROW_STRIDE as usize;
const _: () = assert!(CacheWindow::SIZE % Block::SIZE == 0);
const _: () = assert!(BLOCKS_PER_WINDOW == BlockIndex::SIZE);
const _: () =
    assert!(Tables::SIZE == BatchRows::SIZE * model::full::Windows::SIZE * BlockIndex::SIZE);

/// Host-planned cache and rotary operands for one attention group.
struct CachePlan {
    windows: usize,
    rotated: usize,
    slots: Vec<i32>,
    blocks: Vec<i32>,
    lengths: Vec<i32>,
    rest: Vec<i32>,
    bias: Vec<f32>,
    rotation_low: Vec<bf16>,
    rotation_high: Vec<bf16>,
}

impl CachePlan {
    fn new(windows: usize, rotated: usize) -> Self {
        Self {
            windows,
            rotated,
            slots: Vec::new(),
            blocks: Vec::new(),
            lengths: Vec::new(),
            rest: Vec::new(),
            bias: Vec::new(),
            rotation_low: Vec::new(),
            rotation_high: Vec::new(),
        }
    }

    fn row<Rotated: AxisName>(
        &mut self,
        position: usize,
        history_start: usize,
        block_count: usize,
        history: &[i32],
        maximum: usize,
        attention_window: Option<usize>,
        block_stride: usize,
        row_stride: usize,
        frequencies: &PairFrequencies<Rotated>,
    ) -> io::Result<()> {
        let invalid = |message| io::Error::new(ErrorKind::InvalidInput, message);
        let end = position
            .checked_add(1)
            .ok_or_else(|| invalid("Gemma 4 token position overflows"))?;
        if position >= maximum {
            return Err(invalid("Gemma 4 row exceeds checkpoint positions"));
        }
        let required_blocks = end.div_ceil(Block::SIZE);
        let table_end = history_start
            .checked_add(block_count)
            .filter(|&end| end <= history.len())
            .ok_or_else(|| invalid("Gemma 4 cache history is incomplete"))?;
        let request_blocks = &history[history_start..table_end];
        if block_count < required_blocks {
            return Err(invalid("Gemma 4 cache history has too few blocks"));
        }

        let slot_block = usize::try_from(request_blocks[position / Block::SIZE])
            .map_err(|_| invalid("Gemma 4 cache block ID is negative"))?;
        let slot = slot_block
            .checked_mul(block_stride)
            .and_then(|start| start.checked_add((position % Block::SIZE).checked_mul(row_stride)?))
            .and_then(|slot| i32::try_from(slot).ok())
            .ok_or_else(|| invalid("Gemma 4 cache slot exceeds I32"))?;
        self.slots.push(slot);

        let visible_start = attention_window.map_or(0, |window| end.saturating_sub(window));
        let first_window = visible_start / CacheWindow::SIZE;
        let last_window = (end - 1) / CacheWindow::SIZE;
        let visible_windows = last_window - first_window + 1;
        if visible_windows > self.windows {
            return Err(invalid(
                "Gemma 4 history exceeds compiled attention windows",
            ));
        }
        self.rest.push(
            i32::try_from(visible_windows - 1)
                .map_err(|_| invalid("Gemma 4 attention window count exceeds I32"))?,
        );

        for local_window in 0..self.windows {
            let active = local_window < visible_windows;
            let logical_window = first_window + local_window;
            let window_start = logical_window
                .checked_mul(CacheWindow::SIZE)
                .ok_or_else(|| invalid("Gemma 4 attention window offset overflows"))?;
            let visible_tokens = if active {
                end.saturating_sub(window_start).min(CacheWindow::SIZE)
            } else {
                0
            };
            let visible_blocks = visible_tokens.div_ceil(Block::SIZE);
            let table_block = logical_window
                .checked_mul(BLOCKS_PER_WINDOW)
                .ok_or_else(|| invalid("Gemma 4 block-table offset overflows"))?;
            let padded_id =
                if visible_blocks == 0 {
                    0
                } else {
                    let index = table_block + visible_blocks - 1;
                    usize::try_from(*request_blocks.get(index).ok_or_else(|| {
                        invalid("Gemma 4 visible block is outside its cache history")
                    })?)
                    .map_err(|_| invalid("Gemma 4 cache block ID is negative"))?
                };
            for block in 0..BlockIndex::SIZE {
                let id = if block < visible_blocks {
                    usize::try_from(*request_blocks.get(table_block + block).ok_or_else(|| {
                        invalid("Gemma 4 visible block is outside its cache history")
                    })?)
                    .map_err(|_| invalid("Gemma 4 cache block ID is negative"))?
                } else {
                    padded_id
                };
                let offset = id
                    .checked_mul(block_stride)
                    .and_then(|offset| i32::try_from(offset).ok())
                    .ok_or_else(|| invalid("Gemma 4 cache block offset exceeds I32"))?;
                self.blocks.push(offset);
            }
            self.lengths.push(
                i32::try_from(visible_blocks)
                    .map_err(|_| invalid("Gemma 4 block count exceeds I32"))?,
            );
            for token in 0..CacheWindow::SIZE {
                let absolute = window_start + token;
                self.bias
                    .push(if active && absolute >= visible_start && absolute < end {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    });
            }
        }

        let (low, high) = rotary_coefficients(position, frequencies);
        self.rotation_low.extend(low);
        self.rotation_high.extend(high);
        Ok(())
    }

    fn pad(&mut self) {
        self.slots.resize(BatchRows::SIZE, 0);
        self.blocks
            .resize(BatchRows::SIZE * self.windows * BlockIndex::SIZE, 0);
        self.lengths.resize(BatchRows::SIZE * self.windows, 0);
        self.rest.resize(BatchRows::SIZE, 0);
        self.bias.resize(
            BatchRows::SIZE * self.windows * CacheWindow::SIZE,
            f32::NEG_INFINITY,
        );
        self.rotation_low
            .resize(BatchRows::SIZE * self.rotated, bf16::from_f32(0.0));
        self.rotation_high
            .resize(BatchRows::SIZE * self.rotated, bf16::from_f32(0.0));
    }

    fn staging_reads(&mut self) -> Vec<(Vec<i32>, usize)> {
        vec![
            (std::mem::take(&mut self.slots), BatchRows::SIZE),
            (
                std::mem::take(&mut self.blocks),
                BatchRows::SIZE * self.windows * BlockIndex::SIZE,
            ),
            (
                std::mem::take(&mut self.lengths),
                BatchRows::SIZE * self.windows,
            ),
            (std::mem::take(&mut self.rest), BatchRows::SIZE),
        ]
    }
}

/// One call's serial dependency waves and separate sliding/full cache plans.
pub(super) struct CallPlan {
    rows: usize,
    pub(super) waves: Vec<Vec<usize>>,
    sliding: CachePlan,
    full: CachePlan,
}

impl CallPlan {
    pub(super) fn new(decoder: &Gemma4Decoder, batch: &Batch<'_, Infallible>) -> io::Result<Self> {
        let (sliding_segments, sliding_history) = batch.row_segments(0);
        let (full_segments, full_history) = batch.row_segments(1);
        if sliding_segments.len() != full_segments.len() || sliding_segments.is_empty() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "Gemma 4 cache groups disagree about live rows",
            ));
        }
        let rows = sliding_segments.len();
        if rows > BatchRows::SIZE {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "Gemma 4 live rows exceed the compiled envelope",
            ));
        }
        let mut plan = Self {
            rows,
            waves: Vec::new(),
            sliding: CachePlan::new(model::sliding::Windows::SIZE, model::sliding::Head::SIZE),
            full: CachePlan::new(model::full::Windows::SIZE, model::full::Rotated::SIZE),
        };
        let mut depths = HashMap::<i32, usize>::new();
        for (row, (sliding, full)) in sliding_segments.iter().zip(&full_segments).enumerate() {
            if sliding[0] != i32::try_from(row).map_err(io::Error::other)?
                || full[0] != sliding[0]
                || sliding[1] != 1
                || full[1] != 1
                || sliding[2] != full[2]
            {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "Gemma 4 cache groups have misaligned token rows",
                ));
            }
            let position = usize::try_from(sliding[2]).map_err(io::Error::other)?;
            let depth = depths.entry(sliding[3]).or_default();
            if plan.waves.len() <= *depth {
                plan.waves.resize_with(*depth + 1, Vec::new);
            }
            plan.waves[*depth].push(row);
            *depth += 1;

            plan.sliding.row(
                position,
                usize::try_from(sliding[3]).map_err(io::Error::other)?,
                usize::try_from(sliding[4]).map_err(io::Error::other)?,
                sliding_history,
                decoder.positions,
                Some(decoder.window),
                SLIDING_BLOCK_STRIDE,
                SLIDING_ROW_STRIDE,
                &decoder.sliding_frequencies,
            )?;
            plan.full.row(
                position,
                usize::try_from(full[3]).map_err(io::Error::other)?,
                usize::try_from(full[4]).map_err(io::Error::other)?,
                full_history,
                decoder.positions,
                None,
                FULL_BLOCK_STRIDE,
                FULL_ROW_STRIDE,
                &decoder.full_frequencies,
            )?;
        }
        plan.sliding.pad();
        plan.full.pad();
        Ok(plan)
    }

    pub(super) fn take_host_operands(&mut self) -> HostOperands {
        HostOperands {
            rows: self.rows,
            sliding_reads: self.sliding.staging_reads(),
            full_reads: self.full.staging_reads(),
            sliding_bias: std::mem::take(&mut self.sliding.bias),
            sliding_low: std::mem::take(&mut self.sliding.rotation_low),
            sliding_high: std::mem::take(&mut self.sliding.rotation_high),
            full_bias: std::mem::take(&mut self.full.bias),
            full_low: std::mem::take(&mut self.full.rotation_low),
            full_high: std::mem::take(&mut self.full.rotation_high),
        }
    }
}

/// Host data consumed while staging one planned Gemma 4 call.
pub(super) struct HostOperands {
    pub(super) rows: usize,
    pub(super) sliding_reads: Vec<(Vec<i32>, usize)>,
    pub(super) full_reads: Vec<(Vec<i32>, usize)>,
    pub(super) sliding_bias: Vec<f32>,
    pub(super) sliding_low: Vec<bf16>,
    pub(super) sliding_high: Vec<bf16>,
    pub(super) full_bias: Vec<f32>,
    pub(super) full_low: Vec<bf16>,
    pub(super) full_high: Vec<bf16>,
}

fn rotary_coefficients<Rotated: AxisName>(
    position: usize,
    frequencies: &PairFrequencies<Rotated>,
) -> (Vec<bf16>, Vec<bf16>) {
    let half = Rotated::SIZE / 2;
    let position = position as f32;
    let amplitude = f64::from(frequencies.amplitude());
    let mut low = Vec::with_capacity(Rotated::SIZE);
    let mut high = Vec::with_capacity(Rotated::SIZE);
    for coordinate in 0..Rotated::SIZE {
        let angle = f64::from(position * frequencies.pairs()[coordinate % half]);
        let (sine, cosine) = angle.sin_cos();
        if coordinate < half {
            low.push(bf16::from_f32((cosine * amplitude) as f32));
            high.push(bf16::from_f32((-sine * amplitude) as f32));
        } else {
            low.push(bf16::from_f32((sine * amplitude) as f32));
            high.push(bf16::from_f32((cosine * amplitude) as f32));
        }
    }
    (low, high)
}

/// Build Gemma 4's paged cache groups for a checkpoint-validated sliding window.
pub(super) fn cache_spec(window: usize) -> io::Result<CacheSpec> {
    let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
    if window == 0 {
        return Err(invalid("Gemma 4 sliding window must be positive"));
    }

    let mut sliding = Vec::with_capacity(model::SLIDING);
    let mut full = Vec::with_capacity(model::FULL);
    for (layer, branch) in model::ORDER.iter().copied().enumerate() {
        match branch {
            Branch::First => sliding.push(layer),
            Branch::Second => full.push(layer),
            Branch::Third => return Err(invalid("Gemma 4 layer order has a third branch")),
        }
    }
    if sliding.len() != model::SLIDING || full.len() != model::FULL {
        return Err(invalid(
            "Gemma 4 layer order differs from compiled cache geometry",
        ));
    }

    Ok(CacheSpec {
        pools: vec![
            Pool {
                block: Block::SIZE,
                bytes: SlidingLayer::BLOCK_STRIDE as usize,
            },
            Pool {
                block: Block::SIZE,
                bytes: FullLayer::BLOCK_STRIDE as usize,
            },
        ],
        groups: vec![
            Group {
                pool: 0,
                // Cache slots are ordered by branch; the model's Interleave maps checkpoint
                // layer order to the sliding/full arrays used by the launch.
                layers: 0..model::SLIDING,
                kind: Kind::Paged {
                    window: Some(window),
                },
            },
            Group {
                pool: 1,
                layers: model::SLIDING..model::SLIDING + model::FULL,
                kind: Kind::Paged { window: None },
            },
        ],
    })
}
